# -*- coding: utf-8 -*-
"""Kinect mikrofonlarini tekshirish: python3 audio_check.py [soniya]

Kerak: ~/.libfreenect/audios.bin (Microsoft firmware'i, README'ga qarang).
Har soniyada 4 mikrofonning ovoz darajasi (dBFS) va namunalar soni chiqadi.
"""
import sys
import time

import numpy as np

import freenect_ctypes as fn


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    print("libfreenect:", fn._lib.path)
    ctx = fn.init(fn.DEVICE_AUDIO)
    if fn.num_devices(ctx) < 1:
        print("Kinect topilmadi")
        return 1
    dev = fn.open_device(ctx, 0)
    got = {"n": 0, "sq": np.zeros(4), "cnt": 0}

    def on_audio(_d, mics, canc):
        x = mics.astype(np.float64) / 2147483648.0
        got["sq"] += (x * x).sum(axis=1)
        got["n"] += mics.shape[1]
        got["cnt"] += 1

    fn.set_audio_in_callback(dev, on_audio)
    fn.start_audio(dev)
    t0 = last = time.time()
    while time.time() - t0 < secs:
        if fn.process_events(ctx) < 0:
            print("process_events xatosi")
            break
        if time.time() - last >= 1.0:
            last = time.time()
            n = max(got["n"], 1)
            db = 10 * np.log10(got["sq"] / n + 1e-12)
            print("namuna/s=%5d  paket=%3d  dBFS: %s" % (got["n"], got["cnt"],
                  "  ".join("%6.1f" % v for v in db)))
            got.update(n=0, sq=np.zeros(4), cnt=0)
    fn.stop_audio(dev)
    fn.close_device(dev)
    fn.shutdown(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
