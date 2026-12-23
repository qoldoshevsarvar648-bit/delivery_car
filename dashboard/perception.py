# -*- coding: utf-8 -*-
"""Chuqurlik kadridan atrofni tushunish: pol / to'siq / chuqurlik (zinapoya).

Kamera burchagi va balandligi ma'lum bo'lsa, har bir nuqtaning poldan balandligi hisoblanadi:
pol atrofidagilari - pol, undan balandi - to'siq, pastdagisi - chuqurlik (zina).
Pi 3 uchun kadr ~160x120 nuqtagacha siyraklashtiriladi.
"""
import math

import numpy as np

try:
    import cv2
except ImportError:          # pragma: no cover
    cv2 = None

BIN = 0.05                   # gistogramma qadami (m)
BINS = 100                   # 0..5 m
SECTORS = 9
SCAN_RAYS = 25
HALF_FOV = 36.0              # gorizontal ko'rish burchagining yarmi (fx = 443 px, 640 px)
MAX_RANGE = 4.0              # m
ROBOT_WIDTH = 0.40
ROBOT_HEIGHT = 0.50
FLOOR_TOL = 0.06             # poldan shuncha baland nuqta hali pol
CLIFF_TOL = 0.10             # poldan shuncha past nuqta - chuqurlik
MIN_PIXELS = 7               # shundan kam nuqta - shovqin (160x120 to'rda)

UNKNOWN, FLOOR, OBSTACLE, CLIFF, HIGH = range(5)
LABEL_NAMES = ("unknown", "floor", "obstacle", "cliff", "high")
SCAN_ANGLES = np.linspace(-HALF_FOV, HALF_FOV, SCAN_RAYS)
SCAN_STEP_DEG = float(SCAN_ANGLES[1] - SCAN_ANGLES[0])


def _first_over(hist, threshold):
    """Yig'indi `threshold` ga yetgan birinchi masofa (yakka shovqin nuqtalariga chidamli)."""
    idx = np.nonzero(np.cumsum(hist) >= threshold)[0]
    return MAX_RANGE if idx.size == 0 else min(MAX_RANGE, float(idx[0] * BIN))


class Perception(object):
    def __init__(self, height=0.30, pitch=0.0, roll=0.0, target_w=160):
        self.set_mount(height, pitch, roll)
        self.target_w = max(80, int(target_w))
        self.front = self.cliff = MAX_RANGE
        self.sectors = [MAX_RANGE] * SECTORS
        self.scan = [MAX_RANGE] * SCAN_RAYS
        self.best_angle = 0.0
        self.best_dist = MAX_RANGE
        self.nav_action = "FORWARD"
        self.nav_hint = "Tayyor"
        self.blind = 1.0
        self.labels = np.zeros((120, 160), np.uint8)
        self.x = self.y = self.z = self.fwd = self.h = np.zeros((120, 160), np.float32)
        self._k = None
        self._k_vals = (443.6, 443.3, 321.8, 238.2)
        self._shape = (240, 320)
        self.reset_filters()

    def reset_filters(self):
        """Vaqt bo'yicha silliqlash va gisterezis xotirasini tozalaydi."""
        self._z_ema = None
        self._z_age = None
        self._scan_ema = None
        self._angle_ema = 0.0
        self._stable_action = None
        self._pending_action = None
        self._pending_cnt = 0

    def set_mount(self, height=0.30, pitch=0.0, roll=0.0):
        """height - kameraning poldan balandligi (m), pitch - tepaga (+) / pastga (-) burchagi (daraja)."""
        changed = (
            getattr(self, "height", None) != height
            or getattr(self, "pitch", None) != pitch
            or getattr(self, "roll", None) != roll
        )
        self.height, self.pitch, self.roll = height, pitch, roll
        if changed and hasattr(self, "_z_ema"):
            self.reset_filters()

    def _stabilize_depth(self, z_raw):
        """Chegarani saqlovchi EMA + 2-kadrli teshik to'ldirish (qaltirashni keskin kamaytiradi)."""
        if self._z_ema is None or self._z_ema.shape != z_raw.shape:
            self._z_ema = z_raw.copy()
            self._z_age = np.where(z_raw > 0, 0, 10).astype(np.uint8)
            return z_raw
        cur_valid = z_raw > 0
        prev_valid = self._z_ema > 0
        near = cur_valid & prev_valid & (np.abs(z_raw - self._z_ema) < 0.12)
        keep_hole = (~cur_valid) & prev_valid & (self._z_age < 2)

        z_out = np.where(cur_valid, z_raw, 0.0).astype(np.float32)
        if np.any(near):
            z_out[near] = np.float32(0.55) * z_raw[near] + np.float32(0.45) * self._z_ema[near]
        if np.any(keep_hole):
            z_out[keep_hole] = self._z_ema[keep_hole]

        self._z_age = np.where(cur_valid, 0, np.where(keep_hole, self._z_age + 1, 10)).astype(np.uint8)
        self._z_ema = z_out
        return z_out

    def _rays(self, shape, k, step):
        """Har piksel uchun (x/z, y/z). k - 640x480 uchun fx, fy, cx, cy."""
        if self._k != (shape, k, step):
            h, w = shape
            s = w / 640.0
            fx, fy, cx, cy = [v * s for v in k]
            u, v = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
            self._xr = ((u - cx) / fx).astype(np.float32)
            self._yr = ((cy - v) / fy).astype(np.float32)
            fu, fv = u / float(w), v / float(h)
            self._center = (fu >= 0.31) & (fu < 0.69) & (fv >= 0.42)
            self._k = (shape, k, step)

    def process(self, mm, k):
        """mm: uint16 (H, W), millimetr, 0 = o'lchanmagan."""
        step = max(1, mm.shape[1] // self.target_w)
        k_t = tuple(k)
        self._rays(mm.shape, k_t, step)
        self._k_vals = k_t
        self._shape = mm.shape

        z_raw = mm[::step, ::step] * np.float32(0.001)
        z = self._stabilize_depth(z_raw)
        scale_sq = (z.shape[1] / 160.0) ** 2
        min_px = max(MIN_PIXELS, int(round(MIN_PIXELS * scale_sq)))
        sec_px = max(2, min_px // 2)

        valid = z > 0
        x, y = self._xr * z, self._yr * z                 # x o'ngga, y tepaga
        p, r = math.radians(self.pitch), math.radians(self.roll)
        cp, sp, cr, sr = math.cos(p), math.sin(p), math.cos(r), math.sin(r)
        fwd = z * cp - y * sp                             # gorizontal oldinga masofa
        h = self.height + x * sr + (y * cp + z * sp) * cr   # poldan balandlik

        cliff = valid & (h < -CLIFF_TOL) & (fwd < 2.5)
        obst = valid & (h > FLOOR_TOL) & (h <= ROBOT_HEIGHT + 0.05)
        # Yakka 1-pikselli IR shovqinlarni tozalash (katta to'siq va jarliklarga tegmaydi)
        if cv2 is not None and z.shape[1] >= 160:
            k3 = np.ones((3, 3), np.uint8)
            obst = cv2.morphologyEx(obst.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
            cliff = cv2.morphologyEx(cliff.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        corr = np.abs(x) < ROBOT_WIDTH / 2.0 + 0.08       # robot o'tadigan yo'lak

        self.front = _first_over(self._hist(fwd[obst & corr]), min_px)
        # Kamera chuqurlikning CHETINI emas, TUBINI ko'radi - tub doim uzoqroq. Nur pol sathini
        # kesib o'tgan joyni olamiz: edge = fwd * H / (H - h), h < 0.
        c = cliff & corr
        edge = fwd[c] * (self.height / np.maximum(self.height - h[c], 1e-3))
        self.cliff = _first_over(self._hist(edge), min_px * 3)

        ox, of = x[obst], fwd[obst]
        ang_o = np.degrees(np.arctan2(ox, of))
        dist_o = np.hypot(ox, of)
        sec = ((ang_o + HALF_FOV) / (2 * HALF_FOV) * SECTORS).astype(np.int32)
        self.sectors = [_first_over(self._hist(dist_o[sec == i]), sec_px) for i in range(SECTORS)]
        self.blind = float(np.count_nonzero(~valid & self._center)) / max(1, np.count_nonzero(self._center))

        # Virtual 2D LiDAR skan (to'siqlar va jarlik chetlari birlashtirilgan)
        cx_all, cf_all = x[cliff], fwd[cliff]
        c_edge_all = cf_all * (self.height / np.maximum(self.height - h[cliff], 1e-3))
        ang_c = np.degrees(np.arctan2(cx_all, np.maximum(cf_all, 1e-3)))
        hx_all = np.concatenate([ox, cx_all]) if cx_all.size else ox
        ha_all = np.concatenate([ang_o, ang_c]) if ang_c.size else ang_o
        hd_all = np.concatenate([dist_o, np.hypot(cx_all * (c_edge_all / np.maximum(cf_all, 1e-3)), c_edge_all)]) if cx_all.size else dist_o
        ray_px = max(2, int(round(sec_px * 0.6)))
        if ha_all.size:
            ray_idx = np.clip(
                ((ha_all + HALF_FOV) / (2.0 * HALF_FOV) * (SCAN_RAYS - 1) + 0.5).astype(np.int32),
                0, SCAN_RAYS - 1,
            )
            self.scan = [_first_over(self._hist(hd_all[ray_idx == i]), ray_px) for i in range(SCAN_RAYS)]
        else:
            self.scan = [MAX_RANGE] * SCAN_RAYS
        self._compute_nav()

        lab = np.zeros(z.shape, np.uint8)
        lab[valid] = FLOOR
        lab[obst] = OBSTACLE
        lab[valid & (h > ROBOT_HEIGHT + 0.05)] = HIGH
        lab[cliff] = CLIFF
        self.labels, self.x, self.y, self.z, self.fwd, self.h = lab, x, y, z, fwd, h

    def _smooth_scan(self, raw_scan):
        """Asimmetrik silliqlash: yaqinlashgan to'siqqa tez (0.7), bo'shashga silliq (0.3)."""
        if self._scan_ema is None or len(self._scan_ema) != len(raw_scan):
            self._scan_ema = [float(v) for v in raw_scan]
        else:
            out = []
            for raw, prev in zip(raw_scan, self._scan_ema):
                raw = float(raw)
                alpha = 0.70 if raw < prev else 0.30
                out.append(alpha * raw + (1.0 - alpha) * prev)
            self._scan_ema = out
        return [round(v, 2) for v in self._scan_ema]

    def _apply_nav_hysteresis(self, cand_action, cand_angle, cand_dist, cand_hint):
        """Bir kadrdagi shovqin tufayli yo'nalish sakrashini oldini oladi; TURN_AROUND darhol ishlaydi."""
        if self._stable_action is None or cand_action == "TURN_AROUND":
            self._stable_action = cand_action
            self._pending_action = None
            self._pending_cnt = 0
            self._angle_ema = float(cand_angle)
        elif cand_action == self._stable_action:
            self._pending_action = None
            self._pending_cnt = 0
            self._angle_ema = 0.35 * float(cand_angle) + 0.65 * self._angle_ema
        else:
            if cand_action == self._pending_action:
                self._pending_cnt += 1
            else:
                self._pending_action = cand_action
                self._pending_cnt = 1
            if self._pending_cnt >= 3:
                self._stable_action = cand_action
                self._pending_action = None
                self._pending_cnt = 0
                self._angle_ema = float(cand_angle)

        self.nav_action = self._stable_action
        self.best_dist = round(min(MAX_RANGE, float(cand_dist)), 2)
        if self.nav_action == "TURN_AROUND":
            self.best_angle = 0.0
            self.nav_hint = "Oldi yopiq — joyida buriling"
        elif self.nav_action == "FORWARD":
            self.best_angle = round(self._angle_ema if abs(self._angle_ema) <= 10.0 else 0.0, 1)
            self.nav_hint = f"To'g'riga ochiq ({min(self.front, self.cliff):.1f} m)"
        else:
            self.best_angle = round(self._angle_ema, 1)
            side = "Chapdan" if self.nav_action == "LEFT" else "O'ngdan"
            self.nav_hint = f"{side} o'ting ({self.best_angle:+.0f}°, {self.best_dist:.1f} m)"

    def _compute_nav(self):
        """VFH-uslubidagi bo'sh yo'lak (gap) topuvchi + asimmetrik silliqlash va gisterezis."""
        self.scan = self._smooth_scan(self.scan)
        blocked_front = (self.front < 0.75) or (self.cliff < 0.90)
        # Oldinda keng ochiq joy bo'lsa to'g'riga yurish eng barqaror (devor burchagiga og'masin)
        if self.front >= 1.80 and self.cliff >= 1.50:
            d = min(MAX_RANGE, self.front, self.cliff)
            self._apply_nav_hysteresis("FORWARD", 0.0, d, f"To'g'riga ochiq ({d:.1f} m)")
            return

        need_w = ROBOT_WIDTH + 0.12
        best = None
        for thresh in (1.10, 0.75):
            i = 0
            while i < SCAN_RAYS:
                if self.scan[i] < thresh:
                    i += 1
                    continue
                j = i
                while j < SCAN_RAYS and self.scan[j] >= thresh:
                    j += 1
                seg = self.scan[i:j]
                gap_min = min(seg)
                span_rad = math.radians((j - i) * SCAN_STEP_DEG)
                width_m = 2.0 * gap_min * math.sin(span_rad / 2.0)
                if width_m >= need_w:
                    for k in range(i, j):
                        ang = float(SCAN_ANGLES[k])
                        edge_margin = min(k - i, j - 1 - k)
                        if (j - i) >= 3 and edge_margin == 0:
                            continue
                        dist = float(self.scan[k])
                        score = dist - 0.018 * abs(ang) + 0.03 * min(edge_margin, 3)
                        if best is None or score > best[0]:
                            best = (score, ang, dist)
                i = j
            if best is not None:
                break
        if best is None:
            self._apply_nav_hysteresis("TURN_AROUND", 0.0, min(self.front, self.cliff), "Oldi yopiq — joyida buriling")
            return

        _, ang, dist = best
        if blocked_front and abs(ang) <= 10.0:
            left_avg = sum(self.sectors[:4]) / 4.0
            right_avg = sum(self.sectors[5:]) / 4.0
            if max(left_avg, right_avg) < 0.90:
                self._apply_nav_hysteresis("TURN_AROUND", 0.0, min(self.front, self.cliff), "Oldi yopiq — joyida buriling")
                return
            ang = -24.0 if left_avg >= right_avg else 24.0

        if abs(ang) <= 10.0 and not blocked_front:
            self._apply_nav_hysteresis("FORWARD", ang, dist, f"To'g'riga ochiq ({min(self.front, self.cliff):.1f} m)")
        elif ang < 0:
            self._apply_nav_hysteresis("LEFT", ang, dist, f"Chapdan o'ting ({ang:+.0f}°, {dist:.1f} m)")
        else:
            self._apply_nav_hysteresis("RIGHT", ang, dist, f"O'ngdan o'ting ({ang:+.0f}°, {dist:.1f} m)")

    def probe(self, u_norm, v_norm):
        """Normallashtirilgan (u, v) in [0..1] nuqtadagi 3D masofa, balandlik va turini qaytaradi."""
        u = max(0.0, min(1.0, float(u_norm)))
        v = max(0.0, min(1.0, float(v_norm)))
        gh, gw = self.z.shape
        if gh == 0 or gw == 0:
            return {"valid": False, "u": round(u, 3), "v": round(v, 3), "label": "unknown"}
        c = min(gw - 1, int(round(u * (gw - 1))))
        r = min(gh - 1, int(round(v * (gh - 1))))
        r0, r1 = max(0, r - 2), min(gh, r + 3)
        c0, c1 = max(0, c - 2), min(gw, c + 3)
        pz = self.z[r0:r1, c0:c1]
        valid = pz > 0
        if not np.any(valid):
            return {"valid": False, "u": round(u, 3), "v": round(v, 3), "label": "unknown"}
        fwd_m = float(np.median(self.fwd[r0:r1, c0:c1][valid]))
        x_m = float(np.median(self.x[r0:r1, c0:c1][valid]))
        h_m = float(np.median(self.h[r0:r1, c0:c1][valid]))
        labs = self.labels[r0:r1, c0:c1][valid]
        vals, cnts = np.unique(labs, return_counts=True)
        lab_id = int(vals[int(np.argmax(cnts))])
        lab_name = LABEL_NAMES[lab_id] if 0 <= lab_id < len(LABEL_NAMES) else "unknown"
        return {
            "valid": True,
            "u": round(u, 3),
            "v": round(v, 3),
            "dist": round(float(math.hypot(x_m, fwd_m)), 2),
            "fwd": round(fwd_m, 2),
            "x": round(x_m, 2),
            "height": round(h_m, 2),
            "label": lab_name,
        }

    @staticmethod
    def _hist(d):
        return np.bincount(np.clip((d / BIN).astype(np.int32), 0, BINS - 1), minlength=BINS)

    def points(self):
        """O'lchangan nuqtalar kamera koordinatalarida: (N, 3) - o'ngga, tepaga, oldinga (m)."""
        m = (self.z > 0) & (self.z < 3.0)
        return np.stack([self.x[m], self.y[m], self.z[m]], 1).astype(np.float64)


def find_floor(pts, tries=200, tol=0.02, seed=0):
    """Nuqtalardan pol tekisligini topadi (RANSAC) -> (balandlik, pitch, roll) yoki None."""
    if len(pts) < 300:
        return None
    rng = np.random.RandomState(seed)
    sample = pts[rng.choice(len(pts), min(len(pts), 3000), replace=False)]
    best, best_n = None, 0
    for _ in range(tries):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n = n / ln * (1 if n[1] >= 0 else -1)
        height = -float(n @ a)
        # Pol: normali tepaga qaragan (kamera 45 darajadan ko'p egilmagan) va kameradan pastda
        if n[1] < 0.7 or not 0.03 <= height <= 1.5:
            continue
        cnt = int(np.count_nonzero(np.abs(sample @ n + height) < tol))
        if cnt > best_n:
            best, best_n = (n, height), cnt
    if best is None or best_n < 0.15 * len(sample):
        return None
    n, height = best
    inl = pts[np.abs(pts @ n + height) < tol * 1.5]        # eng kichik kvadratlar bilan aniqlashtirish
    mean = inl.mean(axis=0)
    n = np.linalg.svd(inl - mean, full_matrices=False)[2][2]
    n = n if n[1] >= 0 else -n
    pitch = math.degrees(math.atan2(n[2], n[1]))
    roll = math.degrees(math.asin(max(-1.0, min(1.0, n[0]))))
    # Stol yoki quti usti emas, pol bo'lishi uchun: undan ancha past nuqtalar ko'p bo'lmasin
    height = -float(n @ mean)
    if np.count_nonzero(pts @ n + height < -0.08) > 0.10 * len(pts):
        return None
    return height, pitch, roll


# ---------------------------------------------------------------- panel rasmlari (BGR)
_COLORS = np.array([[0, 0, 0], [60, 130, 30], [40, 60, 235], [230, 0, 200], [90, 70, 50]], np.uint8)


def _nav_color(action):
    if action == "FORWARD":
        return (80, 230, 100)
    if action in ("LEFT", "RIGHT"):
        return (40, 200, 250)
    return (55, 65, 245)


def _draw_steering_arrow(img, angle_deg, action, base_y=None):
    h, w = img.shape[:2]
    cx = w // 2
    by = (h - 20) if base_y is None else base_y
    length = int(min(w, h) * 0.16)
    col = _nav_color(action)
    if action == "TURN_AROUND":
        cv2.circle(img, (cx, by - 28), 22, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.circle(img, (cx, by - 28), 22, col, 3, cv2.LINE_AA)
        cv2.putText(img, "STOP", (cx - 21, by - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
        return
    rad = math.radians(angle_deg)
    tx = int(cx + length * math.sin(rad))
    ty = int(by - length * math.cos(rad))
    cv2.arrowedLine(img, (cx, by), (tx, ty), (0, 0, 0), 8, cv2.LINE_AA, tipLength=0.35)
    cv2.arrowedLine(img, (cx, by), (tx, ty), col, 4, cv2.LINE_AA, tipLength=0.35)


def render_labels(p):
    """Yashil - pol, qizil (yaqin) / sariq (uzoq) - to'siq, pushti - chuqurlik, qora - ko'rinmaydi."""
    img = _COLORS[p.labels].copy()
    img[(p.labels == OBSTACLE) & (p.fwd > 1.5)] = (0, 190, 240)
    out = cv2.resize(img, (640, 480), interpolation=cv2.INTER_NEAREST)
    # Yo'lak chiziqlari (taxminiy robot kengligi)
    cv2.line(out, (195, 479), (265, 250), (200, 210, 120), 1, cv2.LINE_AA)
    cv2.line(out, (445, 479), (375, 250), (200, 210, 120), 1, cv2.LINE_AA)
    _draw_steering_arrow(out, getattr(p, "best_angle", 0.0), getattr(p, "nav_action", "FORWARD"))
    # O'ng tepada HUD
    act = getattr(p, "nav_action", "FORWARD")
    col = _nav_color(act)
    txt = "%.2fm | %s" % (p.front, act)
    cv2.rectangle(out, (428, 10), (630, 40), (15, 20, 28), -1)
    cv2.rectangle(out, (428, 10), (630, 40), col, 1)
    cv2.putText(out, txt, (438, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
    return out


def render_map(p, size=480):
    """Yuqoridan ko'rinish (Virtual 2D LiDAR): bo'sh zona poligoni, to'siq, chuqurlik, tavsiya yo'nalishi."""
    img = np.full((size, size, 3), 16, np.uint8)
    s = size / (MAX_RANGE + 0.35)
    ox, oy = size // 2, size - 20

    # Virtual 2D LiDAR bo'sh zona poligoni
    scan = getattr(p, "scan", None)
    if scan and len(scan) == SCAN_RAYS:
        pts = [(ox, oy)]
        for ang_deg, d in zip(SCAN_ANGLES, scan):
            rad = math.radians(float(ang_deg))
            dm = max(0.0, min(MAX_RANGE, float(d)))
            px = int(ox + dm * math.sin(rad) * s)
            py = int(oy - dm * math.cos(rad) * s)
            pts.append((px, py))
        poly = np.array(pts, dtype=np.int32)
        ov = img.copy()
        cv2.fillPoly(ov, [poly], (68, 86, 38))
        cv2.addWeighted(ov, 0.42, img, 0.58, 0, img)
        cv2.polylines(img, [poly[1:]], False, (120, 215, 195), 2, cv2.LINE_AA)

    # 3D to'r nuqtalari
    for lab, col in ((FLOOR, (45, 78, 35)), (CLIFF, (230, 0, 210)), (OBSTACLE, (45, 65, 240))):
        m = p.labels == lab
        if not np.any(m):
            continue
        px = (ox + p.x[m] * s).astype(np.int32)
        py = (oy - p.fwd[m] * s).astype(np.int32)
        ok = (px >= 1) & (px < size) & (py >= 1) & (py < size)
        img[py[ok], px[ok]] = col
        if lab != FLOOR:
            img[py[ok] - 1, px[ok]] = img[py[ok], px[ok] - 1] = col

    # Masofa halqalari va burchak chiziqlari
    for a in (-30, 0, 30):
        rad = math.radians(a)
        ex = int(ox + MAX_RANGE * math.sin(rad) * s)
        ey = int(oy - MAX_RANGE * math.cos(rad) * s)
        cv2.line(img, (ox, oy), (ex, ey), (58, 66, 78), 1, cv2.LINE_AA)
    for m in range(1, int(MAX_RANGE) + 1):
        cv2.ellipse(img, (ox, oy), (int(m * s), int(m * s)), 0, 270 - HALF_FOV, 270 + HALF_FOV, (82, 92, 106), 1)
        cv2.putText(img, "%dm" % m, (ox + 5, oy - int(m * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 175, 190), 1)

    # Tavsiya etilgan yo'nalish strelkasi
    act = getattr(p, "nav_action", "FORWARD")
    ang = float(getattr(p, "best_angle", 0.0))
    bdist = min(MAX_RANGE, float(getattr(p, "best_dist", p.front)))
    col = _nav_color(act)
    if act != "TURN_AROUND" and bdist > 0.25:
        rad = math.radians(ang)
        ad = min(bdist, 2.2)
        tx = int(ox + ad * math.sin(rad) * s)
        ty = int(oy - ad * math.cos(rad) * s)
        cv2.arrowedLine(img, (ox, oy), (tx, ty), (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.18)
        cv2.arrowedLine(img, (ox, oy), (tx, ty), col, 3, cv2.LINE_AA, tipLength=0.18)

    # Robot tanasi
    hw = int(ROBOT_WIDTH / 2 * s)
    cv2.rectangle(img, (ox - hw, oy - 6), (ox + hw, oy + 10), (225, 200, 75), -1)
    cv2.rectangle(img, (ox - hw, oy - 6), (ox + hw, oy + 10), (255, 245, 190), 1)

    # Yuqori HUD matni (masofa halqasiga tegmasin)
    hud = "VIRTUAL 2D LIDAR | %s (%+.0f deg, %.1fm)" % (act, ang, bdist)
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (8, 6), (min(size - 8, 22 + tw), 28), (12, 18, 26), -1)
    cv2.putText(img, hud, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return img


def render_overlay(p, bgr, color_fx=590.0, markers=None):
    """HP60C rangli kadr ustiga 3D pol/to'siq/chuqurlik qatlami, yo'nalish strelkasi va AprilTaglar."""
    h, w = bgr.shape[:2]
    out = bgr.copy()
    # Chuqurlik va rangli kamera FOV larini markazdan moslashtirish
    depth_fx = float(getattr(p, "_k_vals", (443.6,))[0]) or 443.6
    scale = max(0.5, min(2.0, float(color_fx) / depth_fx))
    lab_full = cv2.resize(p.labels, (w, h), interpolation=cv2.INTER_NEAREST)
    if abs(scale - 1.0) > 0.03:
        nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
        scaled = cv2.resize(lab_full, (nw, nh), interpolation=cv2.INTER_NEAREST)
        aligned = np.zeros((h, w), np.uint8)
        if nw >= w and nh >= h:
            x0, y0 = (nw - w) // 2, (nh - h) // 2
            aligned = scaled[y0:y0 + h, x0:x0 + w]
        else:
            sx0 = max(0, (nw - w) // 2)
            sy0 = max(0, (nh - h) // 2)
            dx0 = max(0, (w - nw) // 2)
            dy0 = max(0, (h - nh) // 2)
            cw = min(w - dx0, nw - sx0)
            ch = min(h - dy0, nh - sy0)
            aligned[dy0:dy0 + ch, dx0:dx0 + cw] = scaled[sy0:sy0 + ch, sx0:sx0 + cw]
        lab_full = aligned

    # Yarim shaffof 3D rangli qatlam
    tint = out.copy()
    m_floor = lab_full == FLOOR
    m_obst = lab_full == OBSTACLE
    m_cliff = lab_full == CLIFF
    tint[m_floor] = (55, 165, 60)
    tint[m_obst] = (45, 55, 240)
    tint[m_cliff] = (230, 0, 220)
    # Kuchliroq to'siq/chuqurlik, mayinroq pol
    cv2.addWeighted(tint, 0.20, out, 0.80, 0, out)
    if np.any(m_obst):
        out[m_obst] = (0.48 * out[m_obst] + 0.52 * np.array([35, 50, 245])).astype(np.uint8)
    if np.any(m_cliff):
        out[m_cliff] = (0.35 * out[m_cliff] + 0.65 * np.array([235, 0, 225])).astype(np.uint8)

    # AprilTag markerlar
    if markers:
        f = float(color_fx) * (w / 640.0)
        for m in markers:
            dist = max(0.2, float(m.get("dist", 1.0)))
            x_off = float(m.get("x", 0.0))
            cx_m = int(w / 2.0 + x_off * f / dist)
            cy_m = h // 2
            bw = max(24, int(0.10 * f / dist))
            x0, y0 = max(2, cx_m - bw // 2), max(2, cy_m - bw // 2)
            x1, y1 = min(w - 2, cx_m + bw // 2), min(h - 2, cy_m + bw // 2)
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 235, 255), 2)
            label = "Tag #%d (%.2fm)" % (int(m["id"]), dist)
            cv2.putText(out, label, (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 235, 255), 2, cv2.LINE_AA)

    # Pastda tavsiya yo'nalishi strelkasi va yuqorida HUD
    act = getattr(p, "nav_action", "FORWARD")
    col = _nav_color(act)
    _draw_steering_arrow(out, getattr(p, "best_angle", 0.0), act)
    hud = "AR 3D | Old: %.2fm | %s" % (p.front, act)
    (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    cv2.rectangle(out, (10, 10), (min(w - 10, 32 + tw), 42), (10, 16, 24), -1)
    cv2.rectangle(out, (10, 10), (min(w - 10, 32 + tw), 42), col, 1)
    cv2.putText(out, hud, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
    return out
