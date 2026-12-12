# -*- coding: utf-8 -*-
"""Chuqurlik manbalari.

FreenectSource - haqiqiy Xbox 360 Kinect (libfreenect, Raspberry Pi / Linux)
ReplaySource   - oldindan yozib olingan kadrlar (.bin + .csv) - kompyuterda sinash uchun
SimSource      - 3D simulyator: xona, qutilar, chuqurlik; robot harakati ham simulyatsiya qilinadi

Hammasining interfeysi bir xil:
    start(), stop(), latest() -> (depth_mm uint16 480x640 | None, seq, timestamp)
    pitch, roll (daraja), ok (bool), set_tilt(deg), set_led(name), set_video(mode), video_frame()
"""
import math
import os
import threading
import time

import numpy as np

W, H = 640, 480
F = 571.26


class _Base(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.depth = None
        self.seq = 0
        self.ts = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.ok = False
        self.video = None
        self.video_mode = "off"
        self.error = None
        # xom sensor qiymatlari (panel "Sensorlar" kartasi uchun)
        self.accel = None              # (x, y, z) m/s^2
        self.tilt_raw = None           # motor xabar qilgan burchak
        self.tilt_status = None        # "to'xtagan" / "chegarada" / "harakatda"
        self.led = None
        self.audio_on = False
        self.audio_error = None
        self.depth_restarts = 0        # chuqurlik oqimi necha marta qayta tiklandi

    def latest(self):
        with self.lock:
            return self.depth, self.seq, self.ts

    def video_frame(self):
        static = getattr(self, "static_video", None)
        if static is not None and self.video_mode == "rgb":
            return static.copy()        # sinov: simulyator/replay uchun qo'zg'almas rasm
        with self.lock:
            return self.video

    def set_led(self, name):
        self.led = name

    def set_video(self, mode):
        self.video_mode = mode

    def start(self):
        pass

    def stop(self):
        pass


# ---------------------------------------------------------------------------
class FreenectSource(_Base):
    """Haqiqiy Kinect. libfreenect hodisalar sikli alohida oqimda ishlaydi;
    motor/LED/video buyruqlari shu oqim ichida bajariladi (libfreenect oqimga xavfsiz emas)."""

    def __init__(self, device_index=0, audio=None):
        _Base.__init__(self)
        self.index = device_index
        self.audio = audio             # audio.AudioAnalyzer yoki None (mikrofonlarsiz)
        self._running = False
        self._tilt_req = None
        self._led_req = None
        self._video_req = None
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name="freenect")
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(3)

    def set_tilt(self, deg):
        self._tilt_req = int(deg)

    def set_led(self, name):
        self._led_req = name

    def set_video(self, mode):
        self._video_req = mode

    def _on_audio(self, dev, mics, cancelled):
        try:
            self.audio.feed(mics)
        except Exception as e:                      # noqa - ovoz xatosi chuqurlikni to'xtatmasin
            self.audio_error = str(e)

    def _on_depth(self, dev, data, timestamp):
        arr = np.array(data, dtype=np.uint16, copy=True)
        self._depth_t = time.time()
        with self.lock:
            self.depth = arr
            self.seq += 1
            self.ts = time.time()

    def _on_video(self, dev, data, timestamp):
        # Rangli kadr 30 FPS keladi, YOLO va panelga 10 FPS yetadi. Har kadrni nusxalash
        # (900 KB) Pi 3'da chuqurlik tahlilidan vaqt oladi - ortiqchasini tashlab yuboramiz.
        now = time.time()
        if now - getattr(self, "_video_t", 0.0) < 0.1:
            return
        self._video_t = now
        arr = np.array(data, copy=True)
        if arr.ndim == 2:                       # IR 8-bit -> kulrang RGB
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        with self.lock:
            self.video = arr

    def _run(self):
        # Avval freenect_ctypes: u loyiha ichidagi tuzatilgan libfreenect'ni yuklaydi.
        # Bo'lmasa rasmiy python3-freenect (eski OS'larda).
        try:
            import freenect_ctypes as freenect
        except ImportError:
            import freenect
        ctx = dev = None
        try:
            # Kamera oldingi jarayon keskin to'xtatilgandan keyin bir necha soniya javob bermasligi
            # mumkin - darhol taslim bo'lmasdan bir necha marta urinib ko'ramiz.
            use_audio = self.audio is not None and hasattr(freenect, "set_audio_in_callback")
            if self.audio is not None and not use_audio:
                self.audio_error = "bu libfreenect bog'lamasida audio yo'q"
            for attempt in range(6):
                sub = freenect.DEVICE_MOTOR | freenect.DEVICE_CAMERA
                ctx = freenect.init(sub | freenect.DEVICE_AUDIO) if use_audio else freenect.init()
                if freenect.num_devices(ctx) < 1:
                    raise RuntimeError("Kinect topilmadi (quvvat adapteri va USB ni tekshiring)")
                try:
                    dev = freenect.open_device(ctx, self.index)
                    break
                except Exception as e:
                    freenect.shutdown(ctx)
                    ctx = None
                    if use_audio:
                        # firmware (audios.bin) yo'q yoki audio qurilma band - mikrofonlarsiz davom etamiz
                        use_audio = False
                        self.audio_error = "audio qurilma ochilmadi (%s) - ~/.libfreenect/audios.bin bormi?" % e
                        continue
                    if attempt == 5 or not self._running:
                        raise
                    time.sleep(1.5)
            if hasattr(freenect, "set_depth_mode"):
                freenect.set_depth_mode(dev, freenect.RESOLUTION_MEDIUM, freenect.DEPTH_MM)
            else:
                freenect.set_depth_format(dev, freenect.DEPTH_MM)
            freenect.set_depth_callback(dev, self._on_depth)
            freenect.set_video_callback(dev, self._on_video)
            freenect.start_depth(dev)
            if use_audio:
                try:
                    freenect.set_audio_in_callback(dev, self._on_audio)
                    freenect.start_audio(dev)
                    self.audio_on, self.audio_error = True, None
                except Exception as e:              # noqa
                    self.audio_error = "audio ishga tushmadi: %s" % e
            self.ok = True
            leds = {"off": freenect.LED_OFF, "green": freenect.LED_GREEN, "red": freenect.LED_RED,
                    "yellow": freenect.LED_YELLOW, "blink_green": freenect.LED_BLINK_GREEN,
                    "blink_red_yellow": freenect.LED_BLINK_RED_YELLOW}
            last_acc = 0.0
            video_on = False
            self._depth_t = t_kick = time.time()
            while self._running:
                if freenect.process_events(ctx) < 0:
                    raise RuntimeError("libfreenect process_events xatosi (USB uzildimi?)")
                if self._tilt_req is not None:
                    freenect.set_tilt_degs(dev, self._tilt_req)
                    self._tilt_req = None
                if self._led_req is not None:
                    freenect.set_led(dev, leds.get(self._led_req, freenect.LED_GREEN))
                    self.led, self._led_req = self._led_req, None
                if self._video_req is not None:
                    mode, self._video_req = self._video_req, None
                    if video_on:
                        freenect.stop_video(dev)
                        video_on = False
                    with self.lock:
                        self.video = None
                    if mode in ("rgb", "ir"):
                        fmt = freenect.VIDEO_RGB if mode == "rgb" else freenect.VIDEO_IR_8BIT
                        if hasattr(freenect, "set_video_mode"):
                            freenect.set_video_mode(dev, freenect.RESOLUTION_MEDIUM, fmt)
                        else:
                            freenect.set_video_format(dev, fmt)
                        freenect.start_video(dev)
                        video_on = True
                    self.video_mode = mode
                now = time.time()
                # Qo'riqchi: Pi 3 USB'si bir vaqtda chuqurlik + video + audio oqimlarini ko'tarolmasa
                # chuqurlik izoxron uzatmalari "o'lib" qoladi (LIBUSB_ERROR_IO). Kadr kelmasa - qayta boshlaymiz.
                if now - self._depth_t > 2.0 and now - t_kick > 3.0:
                    t_kick = now
                    self.depth_restarts += 1
                    try:
                        if video_on:
                            freenect.stop_video(dev)
                        freenect.stop_depth(dev)
                        freenect.start_depth(dev)
                        if video_on:
                            freenect.start_video(dev)
                    except Exception as e:              # noqa
                        self.error = "chuqurlik oqimini tiklab bo'lmadi: %s" % e
                if now - last_acc > 0.05:
                    last_acc = now
                    freenect.update_tilt_state(dev)
                    st = freenect.get_tilt_state(dev)
                    ax, ay, az = freenect.get_mks_accel(st)
                    self.accel = (ax, ay, az)
                    if hasattr(freenect, "get_tilt_status"):
                        ts = freenect.get_tilt_status(st)
                        self.tilt_status = {0: "to'xtagan", 1: "chegarada", 4: "harakatda"}.get(ts, str(ts))
                    # libfreenect belgisi Microsoft SDK nikidan teskari bo'lishi mumkin:
                    # gorizontal holatda Y o'qi pastga (manfiy) qaraydigan qilib normallashtiramiz
                    if ay > 0:
                        ax, ay, az = -ax, -ay, -az
                    acc_pitch = math.degrees(math.atan2(-az, -ay))
                    t = freenect.get_tilt_degs(st)
                    self.tilt_raw = t
                    # Motor harakatlanayotganda get_tilt_degs noto'g'ri qiymat berishi mumkin
                    self.pitch = t if -35 <= t <= 35 else acc_pitch
                    self.roll = math.degrees(math.atan2(ax, -ay))
        except Exception as e:                       # noqa
            self.error = str(e)
        finally:
            self.ok = False
            try:
                if dev is not None:
                    freenect.set_led(dev, freenect.LED_BLINK_RED_YELLOW)
                    freenect.stop_depth(dev)
                    freenect.stop_video(dev)
                    if self.audio_on:
                        freenect.stop_audio(dev)
                        self.audio_on = False
                    freenect.close_device(dev)
                if ctx is not None:
                    freenect.shutdown(ctx)
            except Exception:
                pass


# ---------------------------------------------------------------------------
class ReplaySource(_Base):
    """Windows'da yozib olingan haqiqiy Kinect kadrlarini o'ynatadi (30 FPS, aylanib)."""

    def __init__(self, path):
        _Base.__init__(self)
        self.frames = np.fromfile(path, dtype="<u2").reshape(-1, H, W)
        meta = os.path.splitext(path)[0] + ".csv"
        self.meta = []
        if os.path.exists(meta):
            with open(meta) as f:
                for line in f.read().splitlines()[1:]:
                    p = line.split(",")
                    self.meta.append((float(p[0]), float(p[1])))
        self._running = False

    def set_tilt(self, deg):
        pass   # yozuvda kamera burilmaydi

    def start(self):
        self._running = True
        self.ok = True
        t = threading.Thread(target=self._run, name="replay")
        t.daemon = True
        t.start()

    def stop(self):
        self._running = False

    def _run(self):
        i = 0
        while self._running:
            k = i % len(self.frames)
            with self.lock:
                self.depth = self.frames[k]
                self.seq += 1
                self.ts = time.time()
            if self.meta:
                self.pitch, self.roll = self.meta[k % len(self.meta)]
            i += 1
            time.sleep(1 / 30.0)


# ---------------------------------------------------------------------------
class SimSource(_Base):
    """Oddiy 3D simulyator: to'g'ri burchakli qutilar + pol + chuqurlik (zinapoya).
    Robot harakati differensial g'ildirak modeli bo'yicha hisoblanadi. step() bilan boshqariladi."""

    ROOM = [  # (cx, cz, yarim_en, yarim_chuqurlik, balandlik) - metr, dunyo koordinatalarida
        (0.0, 4.0, 3.0, 0.05, 1.0),    # old devor
        (0.0, -4.0, 3.0, 0.05, 1.0),   # orqa devor
        (-3.0, 0.0, 0.05, 4.0, 1.0),   # chap devor
        (3.0, 0.0, 0.05, 4.0, 1.0),    # o'ng devor
        (0.4, 1.8, 0.25, 0.25, 0.4),   # quti
        (-1.6, 0.3, 0.3, 0.3, 0.6),    # quti
        (1.6, -1.5, 0.2, 0.5, 0.3),    # quti
        (-0.8, -2.4, 0.4, 0.2, 0.8),   # quti
    ]
    PIT = (2.0, 2.8, 0.6, 0.6, 0.30)   # chuqurlik: (cx, cz, yarim_en, yarim_chuqurlik, chuqurligi)

    def __init__(self, cfg, boxes=None, pit=True, start_pose=(0.0, -0.5, 0.0), pitch=0.0, noise=True):
        _Base.__init__(self)
        self.cfg = cfg
        self.boxes = np.array(boxes if boxes is not None else self.ROOM, np.float64).reshape(-1, 5)
        self.pit = self.PIT if pit else None
        self.rx, self.rz, self.psi = start_pose
        self.pitch = float(pitch)
        self.tilt_target = float(pitch)
        self.noise = noise
        self.ok = True
        self.t = 0.0
        self.collisions = 0
        self.distance = 0.0
        self.fell = 0
        # Tezlik uchun yarim ruxsatda chiziladi (idrok baribir har 2-pikselni oladi)
        us, vs = np.meshgrid(np.arange(0, W, 2), np.arange(0, H, 2))
        self.xr = (us - W / 2.0) / F
        self.yr = (H / 2.0 - vs) / F
        self.rng = np.random.RandomState(1)
        self.render()

    def set_tilt(self, deg):
        self.tilt_target = float(max(-27, min(27, deg)))

    def step(self, dt, left, right):
        """Robotni dt soniya harakatlantiradi va yangi kadr chizadi."""
        # Kamera motori ~15 °/s
        d = self.tilt_target - self.pitch
        self.pitch += max(-15 * dt, min(15 * dt, d))
        vl = left / 255.0 * 0.6
        vr = right / 255.0 * 0.6
        v = (vl + vr) / 2.0
        wb = self.cfg["robot_width"]
        om = (vl - vr) / wb                          # + = o'ngga burilish
        npsi = self.psi + om * dt
        nx = self.rx + v * math.sin(npsi) * dt
        nz = self.rz + v * math.cos(npsi) * dt
        if self._collides(nx, nz):
            self.collisions += 1
        else:
            self.distance += abs(v) * dt
            self.rx, self.rz, self.psi = nx, nz, npsi
        if self.pit is not None and self._in_pit(self.rx, self.rz):
            self.fell += 1
        self.t += dt
        self.render()

    def _collides(self, x, z):
        r = self.cfg["robot_width"] / 2.0 + 0.02
        for cx, cz, hw, hd, hh in self.boxes:
            dx = max(abs(x - cx) - hw, 0.0)
            dz = max(abs(z - cz) - hd, 0.0)
            if dx * dx + dz * dz < r * r:
                return True
        return False

    def _in_pit(self, x, z):
        cx, cz, hw, hd, _ = self.pit
        return abs(x - cx) < hw and abs(z - cz) < hd

    def render(self):
        hcam = self.cfg["cam_height"]
        p = math.radians(self.pitch)
        cp, sp = math.cos(p), math.sin(p)
        # Kamera nuri -> robot koordinatalari -> dunyo koordinatalari
        dx = self.xr
        dy = self.yr * cp + sp
        dz = cp - self.yr * sp
        cs, sn = math.cos(self.psi), math.sin(self.psi)
        wx = dx * cs + dz * sn
        wz = -dx * sn + dz * cs
        ox, oy, oz = self.rx, hcam, self.rz
        t = np.full(self.xr.shape, np.inf)

        # Pol (y = 0) yoki chuqurlik tubi
        with np.errstate(divide="ignore", invalid="ignore"):
            tf = np.where(dy < -1e-6, -oy / dy, np.inf)
            if self.pit is not None:
                cx, cz, hw, hd, depth = self.pit
                hx, hz = ox + wx * tf, oz + wz * tf
                inpit = (np.abs(hx - cx) < hw) & (np.abs(hz - cz) < hd)
                tp = np.where(dy < -1e-6, (-depth - oy) / dy, np.inf)
                tf = np.where(inpit, tp, tf)
            t = np.minimum(t, tf)
            # Qutilar (slab usuli)
            for cx, cz, hw, hd, hh in self.boxes:
                t1x = (cx - hw - ox) / wx
                t2x = (cx + hw - ox) / wx
                t1y = (0.0 - oy) / dy
                t2y = (hh - oy) / dy
                t1z = (cz - hd - oz) / wz
                t2z = (cz + hd - oz) / wz
                tmin = np.maximum(np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y)), np.minimum(t1z, t2z))
                tmax = np.minimum(np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y)), np.maximum(t1z, t2z))
                hit = (tmax >= tmin) & (tmin > 0)
                t = np.where(hit & (tmin < t), tmin, t)
        if self.noise:
            t = t * (1 + self.rng.normal(0, 0.004, t.shape))
        depth = np.where((t >= 0.8) & (t <= 4.0), t * 1000.0, 0).astype(np.uint16)
        depth = np.repeat(np.repeat(depth, 2, axis=0), 2, axis=1)
        with self.lock:
            self.depth = depth
            self.seq += 1
            self.ts = self.t
