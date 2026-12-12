# -*- coding: utf-8 -*-
"""Yopiq siklli simulyatsiya sinovi: robot turli joylardan avtonom yuradi.
To'qnashuv yoki chuqurlikka tushish bo'lsa - xato (exit code 1).
    python sim_check.py [soniya]"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robot import DEFAULTS                 # noqa: E402
from perception import Perception          # noqa: E402
from controller import Controller, AUTO    # noqa: E402
from kinect_source import SimSource        # noqa: E402

STARTS = [(0.0, -0.5, 0), (0.0, -0.5, 90), (-2.0, -3.0, 45), (2.2, -3.0, 0),
          (-2.0, 2.5, 180), (1.0, 0.5, 60), (2.0, 1.2, 0), (-0.5, 3.0, 270)]


def run(start, seconds, pitch=3.0):
    c = dict(DEFAULTS)
    c["mirror"] = False
    x, z, deg = start
    src = SimSource(c, start_pose=(x, z, math.radians(deg)), pitch=pitch)
    per = Perception(c, step=2)
    ctl = Controller(c)
    ctl.mode = AUTO
    ctl.tilt_setpoint = int(pitch)
    l = r = 0
    t = 0.0
    while t < seconds:
        src.step(0.1, l, r)
        t += 0.1
        per.process(src.latest()[0], src.pitch, 0.0)
        new = ctl.auto_tilt(per, 0.0, now=t)
        if new is not None:
            src.set_tilt(new)
        l, r = ctl.update(per, 0.0, True, now=t)
    return src


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    bad = 0
    total = 0.0
    for s in STARTS:
        src = run(s, secs)
        total += src.distance
        ok = src.collisions == 0 and src.fell == 0
        bad += 0 if ok else 1
        print("start %-18s masofa %5.1f m  to'qnashuv %3d  chuqurlik %3d  %s"
              % (str(s), src.distance, src.collisions, src.fell, "OK" if ok else "XATO"))
    print("JAMI: %d/%d muvaffaqiyatli, umumiy masofa %.0f m" % (len(STARTS) - bad, len(STARTS), total))
    sys.exit(1 if bad else 0)
