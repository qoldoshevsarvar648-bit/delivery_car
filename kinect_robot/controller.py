# -*- coding: utf-8 -*-
"""Harakat qarori (qo'lda / avtonom) va kamerani avtomatik burish."""
import math
import time
from collections import deque

from perception import SECTORS, HALF_VFOV, sector_angle

STOP, MANUAL, AUTO = "stop", "manual", "auto"


class Controller(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.mode = STOP
        self.estop = False
        self.out_l = 0.0
        self.out_r = 0.0
        self.reason = "To'xtatilgan"
        self.manual = (0.0, 0.0)        # (oldinga, burilish) -1..1
        self.manual_time = 0.0
        self.fwd_blocked = False        # qo'lda rejim: oldinga yurish bloklangan
        self._near_n = 0
        self._near_frame = None
        self._clear_since = None
        # Manyovr holati (burchakda tebranib qolmaslik uchun)
        self.turn_commit = 0            # 0 = yo'q, +1 o'ngga, -1 chapga
        self.commit_since = 0.0
        self.backup_until = 0.0
        # Kamera burchagi
        self.tilt_setpoint = 0
        self.tilting_until = 0.0
        self.last_tilt = 0.0
        self.cond_dir = 0
        self.cond_since = 0.0
        self.tilt_history = deque()
        self.auto_tilt_info = "o'chiq"

    # ---------------- Harakat ----------------
    def set_manual(self, fwd, turn):
        self.manual = (max(-1, min(1, fwd)), max(-1, min(1, turn)))
        self.manual_time = time.time()

    def tilting(self, now=None):
        return (time.time() if now is None else now) < self.tilting_until

    def update(self, per, depth_age, sensor_ok, now=None):
        """Motor buyrug'ini qaytaradi: (chap, o'ng) -max..max."""
        now = time.time() if now is None else now
        l, r = self._compute(per, depth_age, sensor_ok, now)
        # Silliq tezlanish; to'xtash - darhol
        step = 25.0
        if l == 0 and r == 0:
            self.out_l = self.out_r = 0.0
        else:
            self.out_l += max(-step, min(step, l - self.out_l))
            self.out_r += max(-step, min(step, r - self.out_r))
        return int(round(self.out_l)), int(round(self.out_r))

    def _forward_blocked(self, per, stop_d, now):
        """Qo'lda rejim bloki tebranmasligi uchun: 2 ta kadr tasdiqlasa yopiladi,
        yo'l 0.2 m ortiq ochilib 0.5 s shunday tursa ochiladi."""
        def near(m):
            return per.front_dist < stop_d + m or per.cliff_dist < stop_d + 0.2 + m
        if per.frames != self._near_frame:
            self._near_frame = per.frames
            self._near_n = self._near_n + 1 if near(0.0) else 0
        if self._near_n >= 2:
            self.fwd_blocked, self._clear_since = True, None
        elif self.fwd_blocked:
            # Kinect ~0.8 m dan yaqinni ko'rmaydi: ko'r zona katta bo'lsa yo'l ochiq emas
            if near(0.2) or per.blind_ratio > 0.7:
                self._clear_since = None
            elif self._clear_since is None:
                self._clear_since = now
            elif now - self._clear_since >= 0.5:
                self.fwd_blocked = False
        return self.fwd_blocked

    def _compute(self, per, depth_age, sensor_ok, now):
        c = self.cfg
        mx = float(c["max_speed"])
        stop_d = c["stop_dist"]
        slow_d = max(stop_d + 0.1, c["slow_dist"])

        if self.estop:
            self.reason = "FAVQULODDA TO'XTASH"
            return 0, 0
        if self.mode == STOP:
            self.reason = "To'xtatilgan (rejim: stop)"
            return 0, 0
        if not sensor_ok:
            self.reason = "Kinect ulanmagan - xavfsizlik uchun to'xtadi"
            return 0, 0
        if depth_age > 0.5:
            self.reason = "Chuqurlik kadrlari kelmayapti - to'xtadi"
            return 0, 0
        if self.tilting(now):
            self.reason = "Kamera burilyapti - harakat vaqtincha to'xtatildi"
            return 0, 0
        tip = c["tip_limit"]
        if abs(per.roll) > tip or abs(per.pitch - self.tilt_setpoint) > tip:
            self.reason = "Robot qiyshaydi (pitch %.0f, roll %.0f) - to'xtadi" % (per.pitch - self.tilt_setpoint, per.roll)
            return 0, 0

        if self.mode == MANUAL:
            fwd, turn = self.manual
            if now - self.manual_time > 0.7:      # veb-sahifadan buyruq kelmay qolsa
                fwd, turn = 0.0, 0.0
            self.reason = "Qo'lda boshqaruv"
            if self._forward_blocked(per, stop_d, now) and fwd > 0:
                fwd = 0.0
                self.reason = "Oldinda to'siq - oldinga yurish bloklandi"
            l = mx * (fwd * 0.8 + turn * 0.5)
            r = mx * (fwd * 0.8 - turn * 0.5)
        else:
            l, r = self._auto(per, mx, stop_d, slow_d, now)
            # YOLO: yo'lda tirik mavjudot (odam, hayvon) - faqat tezlikni kamaytiradi, hech qachon oshirmaydi
            cau = getattr(self, "caution", None)
            if cau is not None and l + r > 0:
                name, dist = cau
                if dist < c.get("living_stop_dist", 1.2):
                    self.reason = "Oldinda %s (%.1f m) - o'tib ketishini kutyapti" % (name, dist)
                    return 0, 0
                if dist < c.get("living_slow_dist", 2.2):
                    l, r = l * 0.5, r * 0.5
                    self.reason = "Oldinda %s (%.1f m) - ehtiyotkor sekinlashdi" % (name, dist)
        if self.mode != AUTO:
            self.turn_commit = 0
        return max(-mx, min(mx, l)), max(-mx, min(mx, r))

    def _auto(self, per, mx, stop_d, slow_d, now):
        f = per.front_dist
        mid = SECTORS // 2
        left = sum(per.sector_dist[:mid])
        right = sum(per.sector_dist[mid + 1:])
        free_dir = 1 if right >= left else -1         # + = o'ngga

        # 1) Orqaga chiqish manyovri davom etyapti
        if now < self.backup_until:
            self.reason = "Orqaga chiqyapti, keyin %sga buriladi" % ("o'ng" if self.turn_commit > 0 else "chap")
            return -0.4 * mx, -0.4 * mx

        cliff = per.cliff_dist < stop_d + 0.2
        blind = per.blind_ratio > 0.55
        blocked = f < stop_d
        if cliff and self.turn_commit == 0:
            # Chuqurlik/zinapoya: avval orqaga, keyin burilish
            self.turn_commit, self.commit_since = free_dir, now + 1.0
            self.backup_until = now + 1.0
            self.reason = "Oldinda chuqurlik/zinapoya (%.2f m) - orqaga" % per.cliff_dist
            return -0.4 * mx, -0.4 * mx

        if cliff or blind or blocked or (self.turn_commit != 0 and f < slow_d):
            if blocked and not blind and all(d < stop_d for d in per.sector_dist) and self.turn_commit == 0:
                self.turn_commit, self.commit_since = free_dir, now + 1.0
                self.backup_until = now + 1.0
                self.reason = "Hamma tomon to'siq - orqaga"
                return -0.35 * mx, -0.35 * mx
            # Yo'nalishni BIR MARTA tanlab, yo'l ochilguncha o'sha tomonga burilamiz
            if self.turn_commit == 0:
                self.turn_commit, self.commit_since = free_dir, now
            if now - self.commit_since > 5.0:
                # Uzoq vaqt chiqa olmadi - orqaga chiqib, teskari tomonga
                self.turn_commit = -self.turn_commit
                self.commit_since = now + 1.0
                self.backup_until = now + 1.0
                self.reason = "Chiqa olmadi - orqaga, keyin teskari tomonga"
                return -0.4 * mx, -0.4 * mx
            side = "o'ng" if self.turn_commit > 0 else "chap"
            if blind:
                self.reason = "Ko'r zona (juda yaqin yoki ko'rinmas sirt) - %sga burilyapti" % side
            elif cliff:
                self.reason = "Chuqurlikdan uzoqlashyapti - %sga burilyapti" % side
            else:
                self.reason = "To'siq %.2f m - %sga burilyapti" % (f, side)
            v = 0.5 * mx * self.turn_commit
            return v, -v
        self.turn_commit = 0

        # Potensial maydon: yaqin to'siqlar robotni qarama-qarshi tomonga itaradi
        push = 0.0
        for i in range(SECTORS):
            a = sector_angle(i)
            w = max(0.0, (slow_d - per.sector_dist[i]) / slow_d) * math.cos(math.radians(a))
            push += -math.copysign(1.0, a) * w
        turn = max(-1.0, min(1.0, push * 0.8))
        speed = mx * (0.35 + 0.65 * (f - stop_d) / (slow_d - stop_d)) if f < slow_d else mx
        self.reason = ("Sekinlashdi: oldinda %.2f m" % f) if f < slow_d else "Yo'l ochiq - oldinga"
        if abs(turn) > 0.15:
            self.reason += ", o'ngga qochyapti" if turn > 0 else ", chapga qochyapti"
        return speed + turn * mx * 0.45, speed - turn * mx * 0.45

    # ---------------- Kamera burchagi ----------------
    def optimal_tilt(self):
        """Kadrning pastki chegarasi polni ~0.9 m da kesadigan burchak."""
        a = HALF_VFOV - math.degrees(math.atan(self.cfg["cam_height"] / 0.9))
        return int(round(max(-20, min(15, a))))

    def request_tilt(self, angle, now=None):
        """Yangi burchakni qaytaradi (yoki None). Chaqiruvchi uni Kinect'ga yuboradi."""
        now = time.time() if now is None else now
        if self.tilting(now):
            return None
        angle = int(max(-27, min(27, angle)))
        self.tilt_setpoint = angle
        self.tilting_until = now + 1.5
        self.last_tilt = now
        self.tilt_history.append(now)
        return angle

    def auto_tilt(self, per, depth_age, now=None):
        """Faqat zarur bo'lganda yangi burchakni qaytaradi, aks holda None."""
        now = time.time() if now is None else now
        if not self.cfg["auto_tilt"]:
            self.auto_tilt_info = "o'chiq"
            return None
        if self.tilting(now):
            self.auto_tilt_info = "kamera burilyapti..."
            return None
        if depth_age > 0.5:
            return None
        while self.tilt_history and now - self.tilt_history[0] > 60:
            self.tilt_history.popleft()

        d, why = 0, None
        hcam = self.cfg["cam_height"]
        # Geometriya (akselerometrdagi haqiqiy burchak bo'yicha): pol Kinect o'lchash oralig'idan
        # chiqib ketsa ham ishlaydi - sahnada hech narsa ko'rinmasa ham to'g'ri qaror qiladi.
        low = per.pitch - HALF_VFOV                 # kadr pastki chegarasi nuri (manfiy = pastga)
        geo_near = hcam / math.tan(math.radians(-low)) if low < -0.5 else float("inf")
        top_h = hcam + 2.0 * math.tan(math.radians(per.pitch + HALF_VFOV))   # yuqori nur 2 m da qancha balandda
        if per.top_floor_ratio > 0.5 or top_h < self.cfg["robot_height"]:
            d, why = +5, "juda pastga qarayapti - uzoqdagi yo'l va to'siqlar ko'rinmayapti"
        elif geo_near > 1.6 or (per.front_dist > self.cfg["slow_dist"] and per.near_floor > 1.6
                                and per.bottom_floor_ratio < 0.2 and per.bottom_unknown_ratio < 0.5):
            d, why = -5, "juda tepaga qarayapti - robot oldidagi pol ko'rinmayapti"

        # Burish kerak bo'lsa - iloji bo'lsa birdaniga optimal burchakka (motor kamroq ishlaydi),
        # optimalda turib ham muammo bo'lsa (masalan qiyalik) - 5° qadam bilan
        opt = self.optimal_tilt()
        if d != 0 and (opt - self.tilt_setpoint) * d > 0:
            target = opt
        else:
            target = max(-20, min(15, self.tilt_setpoint + d))
        if d == 0 or target == self.tilt_setpoint:
            self.cond_dir = 0
            self.auto_tilt_info = "%d°, o'zgartirish shart emas (pol %.1f m dan ko'rinyapti)" % (self.tilt_setpoint, per.near_floor)
            return None
        if d != self.cond_dir:
            self.cond_dir, self.cond_since = d, now
        self.auto_tilt_info = "kuzatilmoqda: " + why
        # Faqat zarur vaqtda: vaziyat 1 s davom etsin, burilishlar orasida >= 4 s, daqiqasiga <= 6 marta
        if now - self.cond_since < 1.0:
            return None
        if now - self.last_tilt < 4.0:
            self.auto_tilt_info = "kutilmoqda (motorni asrash): " + why
            return None
        if len(self.tilt_history) >= 6:
            self.auto_tilt_info = "daqiqalik limit - motor dam olyapti"
            return None
        self.cond_dir = 0
        self.auto_tilt_info = "%d° -> %d° (%s)" % (self.tilt_setpoint, target, why)
        return self.request_tilt(target, now)
