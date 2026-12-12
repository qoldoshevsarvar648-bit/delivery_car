# -*- coding: utf-8 -*-
"""Avtomatik testlar: sun'iy 3D sahnalar ustida idrok, qaror va kamera burish mantig'i.
Ishga tushirish:  python test_robot.py   (Kinect ham, Pi ham shart emas)"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robot import DEFAULTS                       # noqa: E402
from perception import Perception, SECTORS       # noqa: E402
from controller import Controller, AUTO           # noqa: E402
from kinect_source import SimSource              # noqa: E402


def cfg(**kw):
    c = dict(DEFAULTS)
    c["mirror"] = False
    c.update(kw)
    return c


def scene(c, boxes, pitch=0.0, pit=False):
    src = SimSource(c, boxes=boxes, pit=pit, start_pose=(0.0, 0.0, 0.0), pitch=pitch, noise=False)
    per = Perception(c, step=c["step"])
    depth, _, _ = src.latest()
    per.process(depth, src.pitch, 0.0)
    return per


class PerceptionTest(unittest.TestCase):
    def test_empty_floor_is_clear(self):
        c = cfg()
        per = scene(c, [], pitch=3)
        self.assertGreaterEqual(per.front_dist, 3.9)
        self.assertTrue(all(d >= 3.9 for d in per.sector_dist), per.sector_dist)
        self.assertGreaterEqual(per.cliff_dist, 3.9)
        self.assertLess(per.near_floor, 1.2)        # pol robot oldida ko'rinyapti

    def test_box_ahead_distance(self):
        c = cfg()
        per = scene(c, [(0.0, 1.5, 0.3, 0.1, 0.4)], pitch=3)   # old yuzasi 1.4 m da
        self.assertAlmostEqual(per.front_dist, 1.4, delta=0.1)

    def test_box_on_right_side(self):
        c = cfg()
        per = scene(c, [(0.9, 1.6, 0.2, 0.2, 0.4)], pitch=3)
        self.assertGreaterEqual(per.front_dist, 3.9)          # yo'lak ochiq
        right = min(per.sector_dist[SECTORS // 2 + 1:])
        left = min(per.sector_dist[:SECTORS // 2])
        self.assertLess(right, 2.0)
        self.assertGreaterEqual(left, 3.9)

    def test_mirror_flips_side(self):
        c = cfg(mirror=True)
        per = scene(c, [(0.9, 1.6, 0.2, 0.2, 0.4)], pitch=3)
        self.assertLess(min(per.sector_dist[:SECTORS // 2]), 2.0)

    def test_high_shelf_is_not_obstacle(self):
        c = cfg()
        # 0.7 m balandlikdagi "stol usti" (pastidan o'tsa bo'ladi): y 0.7..0.75 ni slab bilan berib bo'lmaydi,
        # shuning uchun past to'siq bilan solishtiramiz: robot balandligidan past quti - to'siq
        per = scene(c, [(0.0, 2.0, 0.3, 0.1, 0.03)], pitch=3)  # 3 sm - pol notekisligi
        self.assertGreaterEqual(per.front_dist, 3.9)

    def test_pit_detected(self):
        c = cfg()
        src = SimSource(c, boxes=[], pit=True, start_pose=(2.0, 1.4, 0.0), pitch=0, noise=False)
        per = Perception(c, step=c["step"])
        per.process(src.latest()[0], src.pitch, 0)
        self.assertLess(per.cliff_dist, 2.0)

    def test_pitch_compensation(self):
        # Kamera 15° pastga qaragan bo'lsa ham pol pol bo'lib qolishi kerak
        c = cfg()
        per = scene(c, [], pitch=-15)
        self.assertGreaterEqual(per.front_dist, 3.9)


class ControllerTest(unittest.TestCase):
    def run_ctl(self, per, ctl, t0=10.0):
        ctl.mode = AUTO
        out = None
        for i in range(30):
            out = ctl.update(per, 0.0, True, now=t0 + i * 0.1)
        return out

    def test_drives_forward_when_clear(self):
        c = cfg()
        per = scene(c, [], pitch=0)
        l, r = self.run_ctl(per, Controller(c))
        self.assertEqual((l, r), (150, 150))

    def test_turns_away_from_close_obstacle(self):
        c = cfg()
        per = scene(c, [(0.0, 0.85, 0.3, 0.05, 0.4), (-0.6, 1.0, 0.3, 0.3, 0.4)], pitch=0)
        ctl = Controller(c)
        l, r = self.run_ctl(per, ctl)
        self.assertGreater(l, 0)
        self.assertLess(r, 0)        # o'ngga (bo'sh tomonga) burilyapti
        self.assertIn("burilyapti", ctl.reason)

    def test_stops_on_estop_and_tilt(self):
        c = cfg()
        per = scene(c, [], pitch=0)
        ctl = Controller(c)
        ctl.estop = True
        self.assertEqual(self.run_ctl(per, ctl), (0, 0))
        ctl.estop = False
        ctl.request_tilt(5, now=12.0)
        ctl.mode = AUTO
        self.assertEqual(ctl.update(per, 0.0, True, now=12.5), (0, 0))

    def test_tip_over_stops(self):
        c = cfg()
        per = scene(c, [], pitch=0)
        per.roll = 30
        self.assertEqual(self.run_ctl(per, Controller(c)), (0, 0))


class AutoTiltTest(unittest.TestCase):
    def test_optimal_tilt(self):
        self.assertEqual(Controller(cfg(cam_height=0.30)).optimal_tilt(), 3)
        self.assertEqual(Controller(cfg(cam_height=0.60)).optimal_tilt(), -12)

    def settle(self, start_pitch, seconds=40):
        """Simulyatorda kamera burchagi barqarorlashguncha yurgizadi; burilishlar ro'yxatini qaytaradi."""
        c = cfg()
        src = SimSource(c, boxes=[], pit=False, start_pose=(0.0, 0.0, 0.0), pitch=start_pitch, noise=False)
        per = Perception(c, step=c["step"])
        ctl = Controller(c)
        ctl.tilt_setpoint = int(start_pitch)
        moves = []
        t = 0.0
        while t < seconds:
            src.step(0.1, 0, 0)
            t += 0.1
            per.process(src.latest()[0], src.pitch, 0)
            new = ctl.auto_tilt(per, 0.0, now=t)
            if new is not None:
                moves.append((round(t, 1), new))
                src.set_tilt(new)
        return moves, src.pitch

    def test_tilts_up_when_looking_at_floor(self):
        moves, final = self.settle(-25)
        self.assertTrue(moves and moves[0][1] > -25, moves)
        self.assertGreater(final, -16)

    def test_tilts_down_when_floor_not_visible(self):
        moves, final = self.settle(20)
        self.assertTrue(moves and moves[0][1] < 20, moves)
        self.assertLess(final, 20)

    def test_no_moves_when_angle_is_good(self):
        moves, _ = self.settle(3, seconds=30)
        self.assertEqual(moves, [])

    def test_rate_limit(self):
        moves, _ = self.settle(-25, seconds=40)
        times = [m[0] for m in moves]
        for a, b in zip(times, times[1:]):
            self.assertGreaterEqual(b - a, 4.0)
        self.assertLessEqual(len(moves), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
