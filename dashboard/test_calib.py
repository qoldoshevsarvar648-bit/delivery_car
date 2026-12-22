# -*- coding: utf-8 -*-
"""Motor kalibrovkasi testlari.  python test_calib.py"""
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib import Calibrator, direction, fit   # noqa: E402


class FakeEsp(object):
    def __init__(self, block=False):
        self.connected = True
        self.sent = []
        self.block = block
        self.lock = threading.Lock()

    def _filtered(self, cmd):
        return "M,0,0" if self.block else cmd

    def send(self, cmd):
        with self.lock:
            self.sent.append((time.monotonic(), cmd))
        return True, "OK"


def wait_idle(cal, timeout=5.0):
    end = time.time() + timeout
    while cal.snapshot()["active"] is not None and time.time() < end:
        time.sleep(0.01)


class FitTest(unittest.TestCase):
    def test_direction(self):
        self.assertEqual([direction(1, 1), direction(-1, -1), direction(-1, 1), direction(1, -1), direction(0, 1)],
                         ["oldinga", "orqaga", "chapga", "o'ngga", None])

    def test_single_point(self):
        self.assertEqual(fit([(2.0, 80.0)]), (40.0, 0.0))

    def test_two_points_find_offset(self):
        speed, off = fit([(1.0, 30.0), (3.0, 110.0)])      # 40 sm/s, tezlanishda 10 sm yo'qotish
        self.assertAlmostEqual(speed, 40.0)
        self.assertAlmostEqual(off, -10.0)


class CalibratorTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "calib.json")
        self.esp = FakeEsp()
        self.cal = Calibrator(self.esp, self.path)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_run_repeats_command_and_stops_on_time(self):
        self.cal.run(120, 118, 0.5)
        wait_idle(self.cal)
        cmds = [c for _, c in self.esp.sent]
        self.assertEqual(cmds[-1], "S")
        self.assertTrue(all(c == "M,120,118" for c in cmds[:-1]))
        self.assertGreaterEqual(len(cmds) - 1, 8)              # har 50 ms (watchdog 500 ms)
        gaps = [b[0] - a[0] for a, b in zip(self.esp.sent, self.esp.sent[1:])]
        self.assertLess(max(gaps), 0.2)
        run = self.cal.snapshot()["runs"][0]
        self.assertAlmostEqual(run["seconds"], 0.5, delta=0.08)

    def test_record_fit_save_and_go(self):
        self.cal.run(120, 120, 0.3)
        wait_idle(self.cal)
        self.cal.record(12.0)
        self.cal.run(120, 120, 0.7)
        wait_idle(self.cal)
        self.cal.record(27.0)
        fits = self.cal.snapshot()["fits"]
        self.assertEqual(len(fits), 1)
        f = fits[0]
        self.assertEqual((f["dir"], f["unit"], f["n"]), ("oldinga", "sm", 2))
        # hisob rejadagi emas, haqiqiy o'tgan vaqt bilan
        t = sorted(r["seconds"] for r in self.cal.snapshot()["runs"])
        self.assertAlmostEqual(f["speed"], (27.0 - 12.0) / (t[1] - t[0]), delta=0.01)
        # qayta yuklanganda saqlangan
        again = Calibrator(FakeEsp(), self.path)
        self.assertEqual(again.snapshot()["fits"][0]["key"], f["key"])
        # 20 sm uchun vaqt = (20 - siljish) / tezlik
        self.esp.sent.clear()
        self.cal.go(f["key"], 20)
        wait_idle(self.cal)
        run = self.cal.snapshot()["runs"][0]
        self.assertEqual(run["target"], {"value": 20.0, "unit": "sm"})
        self.assertAlmostEqual(run["planned"], (20 - f["offset"]) / f["speed"], delta=0.01)

    def test_abort_stops_immediately_and_is_not_saved(self):
        self.cal.run(100, 100, 5)
        time.sleep(0.15)
        self.assertTrue(self.cal.abort())
        wait_idle(self.cal, 1.0)
        self.assertIsNone(self.cal.snapshot()["active"])
        self.assertEqual(self.esp.sent[-1][1], "S")
        self.assertEqual(self.cal.snapshot()["runs"], [])

    def test_spin_is_separate_calibration_in_degrees(self):
        self.cal.run(-110, 110, 0.2)
        wait_idle(self.cal)
        self.cal.record(45)
        f = self.cal.snapshot()["fits"][0]
        self.assertEqual((f["dir"], f["unit"]), ("chapga", "gradus"))

    def test_blocked_run_is_flagged_and_ignored(self):
        self.esp.block = True
        self.cal.run(120, 120, 0.2)
        wait_idle(self.cal)
        self.cal.record(30)
        snap = self.cal.snapshot()
        self.assertTrue(snap["runs"][0]["blocked"])
        self.assertEqual(snap["fits"], [])
        self.assertIn("M,0,0", [c for _, c in self.esp.sent])

    def test_validation(self):
        for args in ((0, 100, 1), (100, 100, 0), (100, 100, 99), (300, 100, 1)):
            with self.assertRaises(ValueError):
                self.cal.run(*args)
        self.esp.connected = False
        with self.assertRaises(ValueError):
            self.cal.run(100, 100, 1)
        self.esp.connected = True
        self.cal.run(100, 100, 0.3)
        with self.assertRaises(ValueError):            # bir vaqtda ikkita yurish yo'q
            self.cal.run(100, 100, 0.3)
        wait_idle(self.cal)
        with self.assertRaises(ValueError):
            self.cal.go("oldinga|1|1", 10)

    def test_delete(self):
        self.cal.run(100, 100, 0.1)
        wait_idle(self.cal)
        rid = self.cal.snapshot()["runs"][0]["id"]
        self.cal.delete(rid)
        self.assertEqual(self.cal.snapshot()["runs"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
