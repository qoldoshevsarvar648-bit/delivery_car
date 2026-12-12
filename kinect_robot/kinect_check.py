# -*- coding: utf-8 -*-
"""Haqiqiy Kinect'ni Pi'da tekshirish: ochilish, chuqurlik FPS, akselerometr, LED, motor.
    python3 kinect_check.py [soniya] [--tilt]
--tilt bo'lsa kamera 0° ga, keyin +10° ga burilib, akselerometr belgisi tekshiriladi."""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                   # noqa: E402
import freenect_ctypes as fn         # noqa: E402


def pitch_of(dev):
    fn.update_tilt_state(dev)
    ax, ay, az = fn.get_mks_accel(fn.get_tilt_state(dev))
    if ay > 0:
        ax, ay, az = -ax, -ay, -az
    return math.degrees(math.atan2(-az, -ay)), (ax, ay, az)


def pump(ctx, secs):
    t0 = time.time()
    while time.time() - t0 < secs:
        if fn.process_events(ctx) < 0:
            raise RuntimeError("process_events xatosi")


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 6.0
    print("kutubxona:", getattr(fn._lib, "path", "?"))
    ctx = fn.init()
    print("qurilmalar:", fn.num_devices(ctx))
    t = time.time()
    dev = fn.open_device(ctx, 0)
    print("ochildi: %.1f s" % (time.time() - t))
    fn.set_depth_mode(dev, fn.RESOLUTION_MEDIUM, fn.DEPTH_MM)
    frames = []
    fn.set_depth_callback(dev, lambda d, data, ts: frames.append(np.array(data, copy=True)))
    fn.start_depth(dev)
    fn.set_led(dev, fn.LED_GREEN)
    pump(ctx, 1.0)
    frames[:] = []
    t0 = time.time()
    pump(ctx, secs)
    dt = time.time() - t0
    print("chuqurlik: %d kadr, %.1f FPS" % (len(frames), len(frames) / dt))
    if frames:
        f = frames[-1]
        v = f[f > 0]
        print("ma'lum piksel: %.0f%%" % (100.0 * v.size / f.size))
        if v.size:
            print("masofa mm: min %d, median %d, max %d" % (v.min(), np.median(v), v.max()))
        c = f[200:280, 280:360]
        c = c[c > 0]
        print("markazdagi masofa: %s mm" % (int(np.median(c)) if c.size else "noma'lum"))
        np.save("/tmp/kinect_depth.npy", f)
    p, a = pitch_of(dev)
    print("akselerometr m/s2: x=%.2f y=%.2f z=%.2f  -> pitch %.1f°" % (a + (p,)))
    if "--tilt" in sys.argv:
        for target in (0, 10, 0):
            fn.set_tilt_degs(dev, target)
            pump(ctx, 2.5)
            print("motor %+d° -> pitch %.1f°" % (target, pitch_of(dev)[0]))
    fn.stop_depth(dev)
    fn.close_device(dev)
    fn.shutdown(ctx)
    return 0 if frames else 1


if __name__ == "__main__":
    sys.exit(main())
