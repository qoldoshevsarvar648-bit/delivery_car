# -*- coding: utf-8 -*-
"""4K 30FPS USB kamera (6210:e807, XIFT 4K Camera) uchun yengil V4L2 MJPG drayveri.

Kadrlar apparat MJPG siqilgan holatida to'g'ridan-to'g'ri olinadi va qayta kodlanmaydi
(CPU yuklamasi minimal). HP60C (3482:6723) va tizim ISP/codec qurilmalari o'tkazib yuboriladi.
"""
import errno
import os
import platform
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

try:
    from depth_cam import VID as HP60C_VID, PID as HP60C_PID, V4l2Stream, _usb_ids
except ImportError:
    HP60C_VID, HP60C_PID = "3482", "6723"
    V4l2Stream = None
    _usb_ids = None

CAM4K_VID, CAM4K_PID = "6210", "e807"
SKIP_NAMES = ("znx_nvt", "hp60c", "bcm2835", "codec", "isp", "hevc", "rpivid", "pispbe", "rp1-cfe", "unicam")

# preset -> (width, height, fps)
PRESETS = {
    "720p": (1280, 720, 30),
    "1080p": (1920, 1080, 30),
    "4k": (3840, 2160, 30),
}
STREAM_FPS = {
    "720p": 20,
    "1080p": 12,
    "4k": 6,
}


def find_cam4k_devices(root="/sys/class/video4linux"):
    """4K USB kameraga tegishli /dev/videoN lar (avval 6210:e807, keyin boshqa oddiy USB kameralar)."""
    try:
        nodes = [n for n in os.listdir(root) if n.startswith("video") and n[5:].isdigit()]
    except OSError:
        return []
    nodes.sort(key=lambda n: int(n[5:]))

    exact, fallback = [], []
    for n in nodes:
        try:
            with open(os.path.join(root, n, "name"), encoding="utf-8", errors="ignore") as f:
                name = f.read().strip().lower()
        except OSError:
            name = ""
        if any(s in name for s in SKIP_NAMES):
            continue
        ids = _usb_ids(n, root) if _usb_ids is not None else ("", "")
        if ids == (HP60C_VID, HP60C_PID):
            continue
        path = "/dev/" + n
        if ids == (CAM4K_VID, CAM4K_PID):
            exact.append(path)
        elif ids[0]:
            fallback.append(path)
    return exact + fallback


class RgbCamera:
    """Alohida oqimda 4K/1080p/720p MJPG kadrlarini o'qiydi va keshda saqlaydi."""

    STALE = 1.5
    IDLE_CLOSE_S = 8.0

    def __init__(self, device="auto", preset="1080p", opener=None, on_demand=False):
        self.device = device or "auto"
        self._opener = opener if opener is not None else V4l2Stream
        self.on_demand = bool(on_demand)
        if preset not in PRESETS:
            preset = "1080p"
        self.preset = preset
        self.width, self.height, self.target_fps = PRESETS[preset]

        self.lock = threading.Lock()
        self.running = False
        self._thread = None
        self._reopen = threading.Event()
        self._wake = threading.Event()

        self._jpeg = None
        self._preview_cache = None
        self.seq = -1
        self.ts = 0.0
        self.fps = 0.0
        self.opened = None
        self.error = None
        self.standby = False
        self._last_view = 0.0

    def set_preset(self, preset):
        """Jonli o'lcham almashtirish: 720p / 1080p / 4k."""
        preset = str(preset or "").strip().lower()
        if preset not in PRESETS:
            raise ValueError("Preset faqat: " + ", ".join(PRESETS.keys()))
        with self.lock:
            if preset == self.preset:
                return
            self.preset = preset
            self.width, self.height, self.target_fps = PRESETS[preset]
        self._reopen.set()
        self._wake.set()

    def start(self):
        if self.device == "off":
            self.error = "o'chirilgan (--cam4k off)"
            return
        if platform.system() != "Linux" and self._opener is V4l2Stream:
            self.error = "4K V4L2 kamera faqat Raspberry Pi'da (Linux) o'qiladi"
            return
        if self._opener is None:
            self.error = "V4l2Stream mavjud emas"
            return
        self.running = True
        self._thread = threading.Thread(target=self._run, name="rgb-cam4k", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        self._reopen.set()
        self._wake.set()
        if self._thread:
            self._thread.join(3.0)

    @property
    def ok(self):
        return self.seq >= 0 and (time.time() - self.ts) < self.STALE

    @property
    def viewed(self):
        return (time.time() - self._last_view) < self.IDLE_CLOSE_S

    def touch(self):
        self._last_view = time.time()
        self._wake.set()

    def jpeg(self):
        """Eng so'nggi asl (to'liq 4K/1080p/720p) JPEG baytlari va seq raqami."""
        self.touch()
        with self.lock:
            if not self.ok:
                return None, self.seq
            return self._jpeg, self.seq

    def preview_jpeg(self, max_w=1280, quality=72):
        """Wi-Fi uchun yengil kichraytirilgan JPEG (MJPEG zaxira va H.264 kirish uchun)."""
        self.touch()
        with self.lock:
            if not self.ok or self._jpeg is None:
                return None, self.seq
            raw, seq, w = self._jpeg, self.seq, self.width
            hit = self._preview_cache
            if hit and hit[0] == seq and hit[1] == max_w and hit[2] == quality:
                return hit[3], seq
        if cv2 is None or np is None or (w <= max_w and len(raw) <= 180000):
            return raw, seq
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return raw, seq
        ih, iw = img.shape[:2]
        if iw > max_w:
            nh = max(2, int(round(ih * (max_w / float(iw)))))
            img = cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)
        okj, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        out = enc.tobytes() if okj else raw
        with self.lock:
            self._preview_cache = (seq, max_w, quality, out)
        return out, seq

    def _open(self):
        paths = find_cam4k_devices() if self.device in ("auto", "") else [self.device]
        if not paths:
            raise OSError("4K kamera topilmadi (USB %s:%s)" % (CAM4K_VID, CAM4K_PID))
        with self.lock:
            w, h, fps = self.width, self.height, self.target_fps
        modes = [(w, h, w, h)]
        for _, (pw, ph, _) in PRESETS.items():
            if (pw, ph) != (w, h):
                modes.append((pw, ph, pw, ph))

        err = None
        for path in paths:
            try:
                stream = self._opener(path, modes=modes, buffers=4, fps=fps)
                with self.lock:
                    self.opened = path
                    self.width, self.height = stream.mode[0], stream.mode[1]
                    self.error = None
                return stream
            except PermissionError:
                raise OSError("%s ga ruxsat yo'q (sudo usermod -aG video $USER)" % path)
            except OSError as e:
                if err is None or e.errno != errno.ENODEV:
                    err = e
        raise OSError("4K kamera ochilmadi: %s" % ((err.strerror if err else None) or err))

    def _run(self):
        stream = None
        while self.running:
            self._reopen.clear()
            if self.on_demand and not self.viewed:
                with self.lock:
                    self.standby = True
                    self.fps = 0.0
                    self.error = None
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            with self.lock:
                self.standby = False
            try:
                stream = self._open()
                self._loop(stream)
            except Exception as e:
                with self.lock:
                    self.error = str(e)
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                    stream = None
            if self.running and not self._reopen.is_set() and not (self.on_demand and not self.viewed):
                time.sleep(0.8)

    def _loop(self, stream):
        n, t_fps, last_good = 0, time.time(), time.time()
        while self.running and not self._reopen.is_set():
            if self.on_demand and not self.viewed:
                break
            t0 = time.time()
            buf = stream.read(1.0)
            if buf is not None and len(buf) > 100 and buf[:2] == b"\xff\xd8":
                with self.lock:
                    self._jpeg = bytes(buf)
                    self.seq += 1
                    self.ts = time.time()
                    self.error = None
                last_good = time.time()
                n += 1
            if time.time() - last_good > 3.5:
                raise OSError("4K kamera kadr bermayapti (USB ni tekshiring)")
            now = time.time()
            if now - t_fps >= 1.0:
                with self.lock:
                    self.fps = n / max(1e-6, now - t_fps)
                n, t_fps = 0, now
            # Hech kim ko'rmayotgan bo'lsa USB/CPU ni yengil ushlaymiz
            if not self.viewed:
                time.sleep(max(0.0, 0.25 - (time.time() - t0)))

    def status(self):
        ok = self.ok
        with self.lock:
            standby = self.standby and not ok
            err = None if (ok or standby) else (self.error or "kadr kutilmoqda")
            return {
                "ok": ok,
                "standby": standby,
                "on_demand": self.on_demand,
                "error": err,
                "device": self.opened,
                "preset": self.preset,
                "width": self.width,
                "height": self.height,
                "fps": round(self.fps, 1),
                "presets": list(PRESETS.keys()),
                "stream_fps": STREAM_FPS.get(self.preset, 12),
            }
