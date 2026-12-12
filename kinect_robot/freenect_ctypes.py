# -*- coding: utf-8 -*-
"""libfreenect uchun ctypes moslashtirgich.

Debian 13 (Trixie) va Raspberry Pi OS'ning yangi versiyalarida python3-freenect
paketi yo'q. Bu modul tizimdagi libfreenect.so ni to'g'ridan-to'g'ri chaqiradi va
rasmiy `freenect` Python modulining kinect_source.py ishlatadigan qismini takrorlaydi.
Kompilyatsiya shart emas, faqat `libfreenect0.5` paketi kerak (apt: freenect).
"""
import ctypes
import ctypes.util

import numpy as np

# --- enumlar (libfreenect.h) ---
RESOLUTION_LOW, RESOLUTION_MEDIUM, RESOLUTION_HIGH = 0, 1, 2
VIDEO_RGB, VIDEO_BAYER, VIDEO_IR_8BIT = 0, 1, 2
DEPTH_11BIT, DEPTH_10BIT, DEPTH_11BIT_PACKED, DEPTH_10BIT_PACKED, DEPTH_REGISTERED, DEPTH_MM = 0, 1, 2, 3, 4, 5
LED_OFF, LED_GREEN, LED_RED, LED_YELLOW, LED_BLINK_GREEN, LED_BLINK_RED_YELLOW = 0, 1, 2, 3, 4, 6
DEVICE_MOTOR, DEVICE_CAMERA, DEVICE_AUDIO = 1, 2, 4


def _load():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    # 1) FREENECT_LIB muhit o'zgaruvchisi; 2) loyiha ichida yig'ilgan, tuzatilgan libfreenect
    #    (Pi 3 + yangi yadro: kamera javobini kutish/qayta so'rash patchi bilan); 3) tizimdagisi
    names = [os.environ.get("FREENECT_LIB"),
             os.path.join(here, "..", "libfreenect", "lib", "libfreenect.so.0"),
             ctypes.util.find_library("freenect"), "libfreenect.so.0.5", "libfreenect.so"]
    err = None
    for n in names:
        if not n:
            continue
        if os.sep in n and not os.path.exists(n):
            continue
        try:
            lib = ctypes.CDLL(n)
            lib.path = n
            return lib
        except OSError as e:
            err = e
    raise ImportError("libfreenect topilmadi (sudo apt install freenect): %s" % err)


_lib = _load()


class _FrameMode(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_uint32),
                ("resolution", ctypes.c_int),
                ("format", ctypes.c_int32),          # union: video_format / depth_format
                ("bytes", ctypes.c_int32),
                ("width", ctypes.c_int16),
                ("height", ctypes.c_int16),
                ("data_bits_per_pixel", ctypes.c_int8),
                ("padding_bits_per_pixel", ctypes.c_int8),
                ("framerate", ctypes.c_int8),
                ("is_valid", ctypes.c_int8)]


_vp = ctypes.c_void_p
_CB = ctypes.CFUNCTYPE(None, _vp, _vp, ctypes.c_uint32)


def _f(name, res, *args):
    fn = getattr(_lib, name)
    fn.restype = res
    fn.argtypes = list(args)
    return fn


_init = _f("freenect_init", ctypes.c_int, ctypes.POINTER(_vp), _vp)
_shutdown = _f("freenect_shutdown", ctypes.c_int, _vp)
_select = _f("freenect_select_subdevices", None, _vp, ctypes.c_int)
_num = _f("freenect_num_devices", ctypes.c_int, _vp)
_open = _f("freenect_open_device", ctypes.c_int, _vp, ctypes.POINTER(_vp), ctypes.c_int)
_close = _f("freenect_close_device", ctypes.c_int, _vp)
_process = _f("freenect_process_events", ctypes.c_int, _vp)
_find_depth = _f("freenect_find_depth_mode", _FrameMode, ctypes.c_int, ctypes.c_int)
_find_video = _f("freenect_find_video_mode", _FrameMode, ctypes.c_int, ctypes.c_int)
_set_depth_mode = _f("freenect_set_depth_mode", ctypes.c_int, _vp, _FrameMode)
_set_video_mode = _f("freenect_set_video_mode", ctypes.c_int, _vp, _FrameMode)
_set_depth_cb = _f("freenect_set_depth_callback", None, _vp, _CB)
_set_video_cb = _f("freenect_set_video_callback", None, _vp, _CB)
_start_depth = _f("freenect_start_depth", ctypes.c_int, _vp)
_stop_depth = _f("freenect_stop_depth", ctypes.c_int, _vp)
_start_video = _f("freenect_start_video", ctypes.c_int, _vp)
_stop_video = _f("freenect_stop_video", ctypes.c_int, _vp)
_set_tilt = _f("freenect_set_tilt_degs", ctypes.c_int, _vp, ctypes.c_double)
_set_led = _f("freenect_set_led", ctypes.c_int, _vp, ctypes.c_int)
_update_tilt = _f("freenect_update_tilt_state", ctypes.c_int, _vp)
_get_tilt_state = _f("freenect_get_tilt_state", _vp, _vp)
_get_tilt_degs = _f("freenect_get_tilt_degs", ctypes.c_double, _vp)
_get_accel = _f("freenect_get_mks_accel", None, _vp,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double))
_get_tilt_status = _f("freenect_get_tilt_status", ctypes.c_int, _vp)

# --- audio (libfreenect_audio.h): 4 mikrofon, 32-bit PCM, 16 kHz ---
_i32p = ctypes.POINTER(ctypes.c_int32)
_ACB = ctypes.CFUNCTYPE(None, _vp, ctypes.c_int, _i32p, _i32p, _i32p, _i32p,
                        ctypes.POINTER(ctypes.c_int16), _vp)
_set_audio_cb = _f("freenect_set_audio_in_callback", None, _vp, _ACB)
_start_audio = _f("freenect_start_audio", ctypes.c_int, _vp)
_stop_audio = _f("freenect_stop_audio", ctypes.c_int, _vp)
AUDIO_RATE = 16000
TILT_STATUS_STOPPED, TILT_STATUS_LIMIT, TILT_STATUS_MOVING = 0, 1, 4


class _Dev(object):
    """Qurilma ko'rsatkichi va uning callback'lari (GC ularni o'chirib yubormasligi uchun shu yerda turadi)."""

    def __init__(self, ptr):
        self.ptr = ptr
        self.depth_cb = None
        self.video_cb = None
        self.video_fmt = VIDEO_RGB
        self.depth_mode = None
        self.video_mode = None
        self.audio_cb = None


def _check(rc, what):
    if rc < 0:
        raise RuntimeError("%s xatosi (%d)" % (what, rc))
    return rc


def init(subdevices=DEVICE_MOTOR | DEVICE_CAMERA):
    ctx = _vp()
    _check(_init(ctypes.byref(ctx), None), "freenect_init")
    _select(ctx, subdevices)
    return ctx


def shutdown(ctx):
    return _shutdown(ctx)


def num_devices(ctx):
    return _num(ctx)


def open_device(ctx, index=0):
    d = _vp()
    _check(_open(ctx, ctypes.byref(d), index), "freenect_open_device")
    return _Dev(d)


def close_device(dev):
    return _close(dev.ptr)


def process_events(ctx):
    return _process(ctx)


def set_depth_mode(dev, res, fmt):
    m = _find_depth(res, fmt)
    if not m.is_valid:
        raise RuntimeError("chuqurlik rejimi qo'llab-quvvatlanmaydi")
    dev.depth_mode = m
    return _check(_set_depth_mode(dev.ptr, m), "set_depth_mode")


def set_video_mode(dev, res, fmt):
    m = _find_video(res, fmt)
    if not m.is_valid:
        raise RuntimeError("video rejimi qo'llab-quvvatlanmaydi")
    dev.video_mode = m
    dev.video_fmt = fmt
    return _check(_set_video_mode(dev.ptr, m), "set_video_mode")


def set_depth_callback(dev, fn):
    def cb(_d, data, ts):
        m = dev.depth_mode
        w, h = (m.width, m.height) if m else (640, 480)
        buf = (ctypes.c_uint16 * (w * h)).from_address(data)
        fn(dev, np.ctypeslib.as_array(buf).reshape(h, w), ts)
    dev.depth_cb = _CB(cb)
    _set_depth_cb(dev.ptr, dev.depth_cb)


def set_video_callback(dev, fn):
    def cb(_d, data, ts):
        m = dev.video_mode
        w, h = (m.width, m.height) if m else (640, 480)
        if dev.video_fmt == VIDEO_RGB:
            buf = (ctypes.c_uint8 * (w * h * 3)).from_address(data)
            arr = np.ctypeslib.as_array(buf).reshape(h, w, 3)
        else:
            buf = (ctypes.c_uint8 * (w * h)).from_address(data)
            arr = np.ctypeslib.as_array(buf).reshape(h, w)
        fn(dev, arr, ts)
    dev.video_cb = _CB(cb)
    _set_video_cb(dev.ptr, dev.video_cb)


def start_depth(dev):
    return _check(_start_depth(dev.ptr), "start_depth")


def stop_depth(dev):
    return _stop_depth(dev.ptr)


def start_video(dev):
    return _check(_start_video(dev.ptr), "start_video")


def stop_video(dev):
    return _stop_video(dev.ptr)


def set_tilt_degs(dev, deg):
    return _set_tilt(dev.ptr, float(deg))


def set_led(dev, led):
    return _set_led(dev.ptr, int(led))


def update_tilt_state(dev):
    return _update_tilt(dev.ptr)


def get_tilt_state(dev):
    return _get_tilt_state(dev.ptr)


def get_tilt_degs(state):
    return _get_tilt_degs(state)


def get_mks_accel(state):
    x, y, z = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    _get_accel(state, ctypes.byref(x), ctypes.byref(y), ctypes.byref(z))
    return x.value, y.value, z.value


def get_tilt_status(state):
    return _get_tilt_status(state)


def set_audio_in_callback(dev, fn):
    """fn(dev, mics, cancelled): mics - (4, n) int32 (chapdan o'ngga), cancelled - (n,) int16.
    Massivlar nusxa - callback qaytgach ham ishlatsa bo'ladi."""
    def cb(_d, n, m1, m2, m3, m4, canc, _u):
        if n <= 0:
            return
        mics = np.empty((4, n), np.int32)
        for i, p in enumerate((m1, m2, m3, m4)):
            mics[i] = np.ctypeslib.as_array(p, shape=(n,))
        c = np.ctypeslib.as_array(canc, shape=(n,)).copy() if canc else None
        fn(dev, mics, c)
    dev.audio_cb = _ACB(cb)
    _set_audio_cb(dev.ptr, dev.audio_cb)


def start_audio(dev):
    return _check(_start_audio(dev.ptr), "start_audio")


def stop_audio(dev):
    return _stop_audio(dev.ptr)
