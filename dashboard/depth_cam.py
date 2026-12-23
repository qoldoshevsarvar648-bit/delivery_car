# -*- coding: utf-8 -*-
"""Angstrong Nuwa-HP60C (USB 3482:6723, "ASJ ZNX_NVT") chuqurlik + rangli kamerasi.

Zavod SDK'si ham, qo'shimcha drayver ham kerak emas: Linux kamerani oddiy UVC qurilma
(/dev/videoN) deb ko'radi. "MJPG" rejimida har bir bufer aslida uch qismdan iborat:

    2560 bayt   kalibrovka (fx, fy, cx, cy) va kadr ma'lumoti (JPEG uzunligi)
    ~17 KB      rangli rasm: 640x480 JPEG, qatorlari pastdan yuqoriga
    N bayt      chuqurlik: uint16, 1/16 mm, 90 gradusga burilgan; 0 = o'lchanmagan
    512 bayt    xizmat ma'lumoti

Format tavsifi: https://github.com/jcfurey/hp60c_driver (docs/FRAME_FORMAT.md).
Pi 3 uchun 320x564 rejimi (chuqurlik 320x240) tanlanadi: USB oqimi 640x642 dagidan ~3.5 marta kam.
"""
import ctypes
import errno
import json
import math
import mmap
import os
import platform
import select
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:          # pragma: no cover - Pi'da: sudo apt install python3-opencv
    cv2 = None

from perception import Perception, find_floor, render_labels, render_map, render_overlay

VID, PID = "3482", "6723"
PREFIX = 2560
# (UVC eni, UVC bo'yi, chuqurlik eni, chuqurlik bo'yi)
MODES = ((320, 564, 320, 240), (160, 768, 160, 120), (640, 642, 640, 480))
DEFAULT_K = (443.6, 443.3, 321.8, 238.2)     # 640x480 chuqurlik uchun, kadrda kalibrovka bo'lmasa
DEFAULT_COLOR_FX = 590.0
NO_CV2 = "OpenCV o'rnatilmagan (sudo apt install python3-opencv)"


# ---------------------------------------------------------------- kadr formati
def _intrinsics(words, default):
    ok = np.all(np.isfinite(words)) and 100 < words[0] < 3000 and 100 < words[1] < 3000
    return tuple(float(v) for v in words) if ok else default


def parse_frame(buf, dw, dh):
    """Bufer -> (jpeg baytlari, chuqurlik mm uint16 (dh, dw), chuqurlik K 640x480 uchun, rangli fx)."""
    if len(buf) < PREFIX:
        raise ValueError("kadr juda qisqa (%d bayt)" % len(buf))
    u32 = np.frombuffer(buf, "<u4", PREFIX // 4)
    f32 = np.frombuffer(buf, "<f4", 32)
    end = PREFIX + int(u32[268])
    if buf[PREFIX:PREFIX + 2] != b"\xff\xd8" or buf[end - 2:end] != b"\xff\xd9":
        raise ValueError("kadrda rangli rasm topilmadi")
    if len(buf) < end + dw * dh * 2:
        raise ValueError("chuqurlik qismi to'liq emas")
    raw = np.frombuffer(buf, "<u2", dw * dh, end).reshape(dw, dh)      # burilgan holda saqlanadi
    raw = np.rot90(raw, 3)
    mm = (raw >> 4) + ((raw >> 3) & 1)                                 # 1/16 mm -> mm, yaxlitlab
    k = _intrinsics(f32[2:6], DEFAULT_K)
    return buf[PREFIX:end], np.ascontiguousarray(mm), k, _intrinsics(f32[11:15], (DEFAULT_COLOR_FX,))[0]


# ---------------------------------------------------------------- V4L2 (Linux)
# ssize_t/size_t: C'dagi long bilan bir xil o'lcham (32-bit Pi OS'da 4, 64-bit'da 8 bayt)
class _Pix(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in
                ("width", "height", "pixelformat", "field", "bytesperline", "sizeimage",
                 "colorspace", "priv", "flags", "enc", "quantization", "xfer_func")]


class _FmtUnion(ctypes.Union):
    _fields_ = [("pix", _Pix), ("raw", ctypes.c_uint8 * 200), ("_align", ctypes.c_void_p)]


class _Format(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("fmt", _FmtUnion)]


class _ReqBufs(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint32), ("type", ctypes.c_uint32), ("memory", ctypes.c_uint32),
                ("capabilities", ctypes.c_uint32), ("flags", ctypes.c_uint8), ("reserved", ctypes.c_uint8 * 3)]


class _BufUnion(ctypes.Union):
    _fields_ = [("offset", ctypes.c_uint32), ("userptr", ctypes.c_size_t), ("planes", ctypes.c_void_p),
                ("fd", ctypes.c_int32)]


class _Buffer(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("type", ctypes.c_uint32), ("bytesused", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("field", ctypes.c_uint32),
                ("tv_sec", ctypes.c_ssize_t), ("tv_usec", ctypes.c_ssize_t),
                ("timecode", ctypes.c_uint8 * 16), ("sequence", ctypes.c_uint32), ("memory", ctypes.c_uint32),
                ("m", _BufUnion), ("length", ctypes.c_uint32), ("reserved2", ctypes.c_uint32),
                ("request_fd", ctypes.c_uint32)]


class _Capability(ctypes.Structure):
    _fields_ = [("driver", ctypes.c_uint8 * 16), ("card", ctypes.c_uint8 * 32), ("bus", ctypes.c_uint8 * 32),
                ("version", ctypes.c_uint32), ("capabilities", ctypes.c_uint32),
                ("device_caps", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 3)]


class _StreamParm(ctypes.Structure):
    """v4l2_streamparm (capture): 204 bayt."""
    _fields_ = [("type", ctypes.c_uint32), ("capability", ctypes.c_uint32), ("capturemode", ctypes.c_uint32),
                ("num", ctypes.c_uint32), ("den", ctypes.c_uint32), ("rest", ctypes.c_uint8 * 184)]


class _FrmIval(ctypes.Structure):
    """v4l2_frmivalenum: 52 bayt."""
    _fields_ = [("index", ctypes.c_uint32), ("pixelformat", ctypes.c_uint32), ("width", ctypes.c_uint32),
                ("height", ctypes.c_uint32), ("type", ctypes.c_uint32), ("num", ctypes.c_uint32),
                ("den", ctypes.c_uint32), ("rest", ctypes.c_uint32 * 6)]


def _ioc(direction, nr, size):
    return (direction << 30) | (size << 16) | (ord("V") << 8) | nr


_QUERYCAP = _ioc(2, 0, ctypes.sizeof(_Capability))
_S_FMT = _ioc(3, 5, ctypes.sizeof(_Format))
_REQBUFS = _ioc(3, 8, ctypes.sizeof(_ReqBufs))
_QUERYBUF = _ioc(3, 9, ctypes.sizeof(_Buffer))
_QBUF = _ioc(3, 15, ctypes.sizeof(_Buffer))
_DQBUF = _ioc(3, 17, ctypes.sizeof(_Buffer))
_STREAMON = _ioc(1, 18, 4)
_STREAMOFF = _ioc(1, 19, 4)
_S_PARM = _ioc(3, 22, ctypes.sizeof(_StreamParm))
_ENUM_IVAL = _ioc(3, 75, ctypes.sizeof(_FrmIval))
_CAPTURE, _MMAP = 1, 1
_MJPG = int.from_bytes(b"MJPG", "little")


def _ioctl(fd, req, arg):
    import fcntl
    while True:
        try:
            return fcntl.ioctl(fd, req, arg)
        except InterruptedError:
            continue


class V4l2Stream(object):
    """Xom V4L2 buferlarini o'qiydi (OpenCV bu kompozit kadrni oddiy JPEG deb buzib qo'yadi)."""

    def __init__(self, path, modes=MODES, buffers=4, fps=None):
        self.fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
        self.maps = []
        self.on = False
        try:
            cap = _Capability()
            _ioctl(self.fd, _QUERYCAP, cap)
            if not cap.device_caps & 1:
                raise OSError(errno.ENODEV, "tasvir qurilmasi emas (metadata)")
            self.mode = self._negotiate(modes)
            self.fps = self._set_fps(fps) if fps else None
            req = _ReqBufs(count=buffers, type=_CAPTURE, memory=_MMAP)
            _ioctl(self.fd, _REQBUFS, req)
            for i in range(req.count):
                b = _Buffer(index=i, type=_CAPTURE, memory=_MMAP)
                _ioctl(self.fd, _QUERYBUF, b)
                self.maps.append(mmap.mmap(self.fd, b.length, mmap.MAP_SHARED,
                                           mmap.PROT_READ | mmap.PROT_WRITE, offset=b.m.offset))
                _ioctl(self.fd, _QBUF, b)
            _ioctl(self.fd, _STREAMON, ctypes.c_int(_CAPTURE))
            self.on = True
        except Exception:
            self.close()
            raise

    def _negotiate(self, modes):
        for mode in modes:
            f = _Format(type=_CAPTURE)
            f.fmt.pix.width, f.fmt.pix.height, f.fmt.pix.pixelformat = mode[0], mode[1], _MJPG
            _ioctl(self.fd, _S_FMT, f)
            if (f.fmt.pix.width, f.fmt.pix.height, f.fmt.pix.pixelformat) == (mode[0], mode[1], _MJPG):
                return mode
        raise OSError(errno.EINVAL, "kamera chuqurlik rejimini qabul qilmadi")

    def _set_fps(self, fps):
        """Kamroq kadr so'raymiz: USB va quvvatga yuklama kamayadi. Kamera qabul qilmasa - o'z tezligida ishlaydi."""
        p = _StreamParm(type=_CAPTURE, num=1, den=fps)
        try:
            _ioctl(self.fd, _S_PARM, p)
        except OSError:
            return None
        return round(p.den / p.num, 1) if p.num else None

    def intervals(self):
        """Kamera shu rejimda taklif qiladigan kadr tezliklari."""
        out = []
        for i in range(32):
            v = _FrmIval(index=i, pixelformat=_MJPG, width=self.mode[0], height=self.mode[1])
            try:
                _ioctl(self.fd, _ENUM_IVAL, v)
            except OSError:
                break
            out.append(round(v.den / v.num, 1) if v.num else 0)
        return out

    def read(self, timeout=1.0):
        """Eng yangi bufer (bytes) yoki None (timeout). Navbatda qolgan eskilari tashlab yuboriladi."""
        if not select.select([self.fd], [], [], timeout)[0]:
            return None
        newest = None
        while True:
            b = _Buffer(type=_CAPTURE, memory=_MMAP)
            try:
                _ioctl(self.fd, _DQBUF, b)
            except BlockingIOError:
                break
            if newest is not None:
                _ioctl(self.fd, _QBUF, newest)
            newest = b
        if newest is None:
            return None
        data = self.maps[newest.index][:newest.bytesused]
        _ioctl(self.fd, _QBUF, newest)
        return data

    def close(self):
        if self.fd is None:
            return
        if self.on:
            try:
                _ioctl(self.fd, _STREAMOFF, ctypes.c_int(_CAPTURE))
            except OSError:
                pass
        for m in self.maps:
            m.close()
        self.maps = []
        os.close(self.fd)
        self.fd = None


def _usb_ids(node, root="/sys/class/video4linux"):
    usb = os.path.dirname(os.path.realpath(os.path.join(root, node, "device")))
    out = []
    for name in ("idVendor", "idProduct"):
        try:
            with open(os.path.join(usb, name)) as f:
                out.append(f.read().strip().lower())
        except OSError:
            out.append("")
    return tuple(out)


def find_devices(root="/sys/class/video4linux"):
    """HP60C ga tegishli /dev/videoN lar (biri tasvir, biri metadata bo'lishi mumkin)."""
    try:
        nodes = [n for n in os.listdir(root) if n.startswith("video") and n[5:].isdigit()]
    except OSError:
        return []
    return ["/dev/" + n for n in sorted(nodes, key=lambda n: int(n[5:])) if _usb_ids(n, root) == (VID, PID)]


# ---------------------------------------------------------------- asosiy klass
class DepthCamera(object):
    """Kamerani o'qiydi va masofalarni hisoblaydi (alohida oqimda)."""

    PERIOD = 0.05                # tahlil: ~20 marta/s (USB doim bo'shatiladi!)
    STALE = 1.0                  # s: shundan eski kadr - kamera ishlamayapti deb hisoblanadi

    def __init__(self, device="auto", settings_path=None, opener=V4l2Stream, width=320, target_w=160):
        self.device = device
        self.width = int(width) if int(width) in (160, 320, 640) else 320
        self.modes = sorted(MODES, key=lambda m: m[2] != self.width)     # tanlangani birinchi, qolganlari zaxira
        self.settings_path = settings_path
        self._opener = opener
        self.lock = threading.Lock()
        self.running = False
        self._thread = None
        self._reopen = threading.Event()
        self.per = Perception(target_w=target_w)
        self.error = None if cv2 is not None else NO_CV2
        self.opened = None
        self.fps = 0.0
        self.seq = -1
        self.ts = 0.0
        self.color_fx = DEFAULT_COLOR_FX
        self._jpeg = None
        self._last_view = 0.0
        self._last_proc = 0.0
        self._cache = {}
        self.calibrated = False
        self._load()

    def set_width(self, width):
        """Jonli HP60C o'lchamini almashtirish: 160 / 320 / 640."""
        w = int(width)
        if w not in (160, 320, 640):
            raise ValueError("HP60C eni faqat 160, 320 yoki 640 bo'lishi mumkin")
        with self.lock:
            if w == self.width:
                return
            self.width = w
            self.modes = sorted(MODES, key=lambda m: m[2] != w)
            self._cache.clear()
        self._reopen.set()

    # ---------------- o'rnatilish sozlamalari ----------------
    def _load(self):
        try:
            with open(self.settings_path, encoding="utf-8") as f:
                self.per.set_mount(**{k: float(v) for k, v in json.load(f).items()
                                      if k in ("height", "pitch", "roll")})
                self.calibrated = True
        except (OSError, TypeError, ValueError):
            self.calibrated = False   # fayl yo'q yoki buzilgan - standart qiymatlar

    def set_mount(self, height=None, pitch=None, roll=None):
        p = self.per
        height = p.height if height is None else float(height)
        pitch = p.pitch if pitch is None else float(pitch)
        roll = p.roll if roll is None else float(roll)
        if not (0.03 <= height <= 2.0 and -60 <= pitch <= 45 and -30 <= roll <= 30):
            raise ValueError("Balandlik 0.03-2 m, burchak -60..45°, og'ish -30..30° bo'lishi kerak")
        with self.lock:
            p.set_mount(height, pitch, roll)
            self.calibrated = True
        if self.settings_path:
            tmp = self.settings_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"height": round(height, 3), "pitch": round(pitch, 2), "roll": round(roll, 2)}, f)
            os.replace(tmp, self.settings_path)

    def level(self):
        """Pol tekisligidan kamera balandligi va burchagini o'lchaydi. Robot tekis, bo'sh polda tursin."""
        if not self.ok:
            raise ValueError("Kamera ishlamayapti")
        with self.lock:
            pts = self.per.points()
        res = find_floor(pts)
        if res is None:
            raise ValueError("Pol topilmadi: robot oldida 1-2 m bo'sh tekis pol bo'lsin")
        self.set_mount(*res)
        return res

    # ---------------- o'qish oqimi ----------------
    def start(self):
        if cv2 is None or self.device == "off":
            self.error = self.error or "o'chirilgan (--depth-cam off)"
            return
        if platform.system() != "Linux" and self._opener is V4l2Stream:
            self.error = "HP60C faqat Raspberry Pi'da (Linux) o'qiladi"
            return
        self.running = True
        self._thread = threading.Thread(target=self._run, name="depth-cam", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        self._reopen.set()
        if self._thread:
            self._thread.join(3.0)

    def _open(self):
        paths = find_devices() if self.device in ("auto", "") else [self.device]
        if not paths:
            raise OSError("HP60C ulanmagan (USB %s:%s topilmadi)" % (VID, PID))
        with self.lock:
            modes = list(self.modes)
        err = None
        for path in paths:
            try:
                s = self._opener(path, modes)
                self.opened = path
                return s
            except PermissionError:
                raise OSError("%s ga ruxsat yo'q (sudo usermod -aG video $USER)" % path)
            except OSError as e:
                if err is None or e.errno != errno.ENODEV:
                    err = e
        raise OSError("HP60C ochilmadi: %s" % (err.strerror or err))

    def _run(self):
        stream = None
        while self.running:
            self._reopen.clear()
            try:
                stream = self._open()
                self._loop(stream)
            except Exception as e:                # noqa - kamera xatosi panelni to'xtatmasin
                self.error = str(e)
            finally:
                if stream is not None:
                    stream.close()
                    stream = None
            if self.running and not self._reopen.is_set():
                time.sleep(0.4)

    def _loop(self, stream):
        n, t_fps, last_good = 0, time.time(), time.time()
        while self.running and not self._reopen.is_set():
            buf = stream.read(0.5)
            bad = None
            now = time.time()
            if buf is not None:
                if now - self._last_proc >= self.PERIOD:
                    try:
                        self.process(buf, stream.mode)
                        self._last_proc = now
                        last_good = now
                        n += 1
                    except ValueError as e:           # USB'da buzilgan bitta kadr
                        bad = str(e)
                else:
                    # USB oqimi uzilmasligi uchun buferni muntazam bo'shatib turamiz
                    last_good = now
            if now - last_good > 3.0:
                raise OSError(bad or "kamera kadr bermayapti (USB yoki quvvatni tekshiring)")
            if now - t_fps >= 1.0:
                self.fps, n, t_fps = n / max(1e-6, now - t_fps), 0, now

    def process(self, buf, mode):
        _, _, dw, dh = mode
        jpeg, mm, k, color_fx = parse_frame(buf, dw, dh)
        with self.lock:
            self.per.process(mm, k)
            self._jpeg, self.color_fx = jpeg, color_fx
            self.width = dw
            self.seq += 1
            self.ts = time.time()
            self.error = None

    def probe(self, u, v):
        """Normallashtirilgan (u, v) nuqtadagi 3D o'lchov."""
        if not self.ok:
            return {"valid": False, "u": round(float(u), 3), "v": round(float(v), 3), "label": "unknown"}
        with self.lock:
            return self.per.probe(u, v)

    # ---------------- natijalar ----------------
    @property
    def ok(self):
        return self.seq >= 0 and time.time() - self.ts < self.STALE

    @property
    def viewed(self):
        return time.time() - self._last_view < 3.0

    def color(self, reduced=False):
        """Rangli kadr, to'g'ri turgan holda: (BGR 640x480 yoki kulrang 320x240, seq)."""
        with self.lock:
            jpeg, seq = self._jpeg, self.seq
        if jpeg is None or not self.ok:
            return None, seq
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8),
                           cv2.IMREAD_REDUCED_GRAYSCALE_2 if reduced else cv2.IMREAD_COLOR)
        return (None if img is None else cv2.flip(img, 0)), seq

    def view(self, name, markers=None):
        """Panel uchun JPEG: camera / depth / map / overlay. Bir kadr hamma tomoshabinga bir marta chiziladi."""
        self._last_view = time.time()
        if not self.ok:
            return None, self.seq
        mkey = tuple((m.get("id"), m.get("dist"), m.get("x")) for m in (markers or ()))
        ckey = (name, mkey) if name == "overlay" else name
        hit = self._cache.get(ckey)
        if hit and hit[1] == self.seq:
            return hit
        if name == "camera":
            img, seq = self.color()
        elif name == "overlay":
            bgr, seq = self.color()
            if bgr is None:
                return None, seq
            with self.lock:
                img = render_overlay(self.per, bgr, self.color_fx, markers=markers)
        else:
            with self.lock:
                seq = self.seq
                img = render_map(self.per) if name == "map" else render_labels(self.per)
        if img is None:
            return None, seq
        okj, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 74 if name == "overlay" else 72])
        res = (data.tobytes() if okj else None, seq)
        if name == "overlay":
            self._cache[name] = res
            if mkey:
                self._cache[ckey] = res
        else:
            self._cache[ckey] = res
        return res

    def status(self):
        p = self.per
        ok = self.ok
        with self.lock:
            return {
                "ok": ok,
                "error": None if ok else (self.error or "kadr kutilmoqda"),
                "device": self.opened,
                "width": self.width,
                "seq": self.seq,
                "front": round(p.front, 2), "cliff": round(p.cliff, 2), "blind": round(p.blind, 3),
                "sectors": [round(v, 2) for v in p.sectors],
                "scan": [round(v, 2) for v in getattr(p, "scan", ())],
                "best_angle": round(float(getattr(p, "best_angle", 0.0)), 1),
                "best_dist": round(float(getattr(p, "best_dist", p.front)), 2),
                "nav_action": getattr(p, "nav_action", "FORWARD"),
                "nav_hint": getattr(p, "nav_hint", "Tayyor"),
                "height": round(p.height, 3), "pitch": round(p.pitch, 1), "roll": round(p.roll, 1),
                "calibrated": self.calibrated,
                "fps": round(self.fps, 1) if ok else 0.0,
            }


class ColorCapture(object):
    """HP60C rangli tasviri cv2.VideoCapture ko'rinishida (alohida chiziq kamerasi bo'lmasa)."""

    def __init__(self, cam):
        self.cam = cam
        self.seq = -1

    def read(self):
        end = time.time() + 1.0
        while time.time() < end:
            if self.cam.seq != self.seq:
                img, self.seq = self.cam.color(reduced=True)
                if img is not None:
                    return True, img
            time.sleep(0.02)
        return False, None

    def release(self):
        pass
