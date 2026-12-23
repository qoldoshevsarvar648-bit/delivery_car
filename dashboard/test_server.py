# -*- coding: utf-8 -*-
"""Pi 4 chiziqsiz dashboard testlari (apparat shart emas)."""
import os
import random
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rgb_cam import PRESETS, RgbCamera            # noqa: E402
from server import EspBridge, LidarGuard, SafetyLoop  # noqa: E402

DT = 0.12


def frame(front=4.0, blind=0.4, cliff=4.0):
    return {"front": front, "blind": blind, "cliff": cliff}


class GuardTest(unittest.TestCase):
    def run_guard(self, frames, guard=None, t0=100.0):
        g = guard or LidarGuard()
        return [g.update(dict(f, seq=i), 0.85, 1.5, t0 + i * DT) for i, f in enumerate(frames)]

    def flips(self, scales):
        return sum(1 for a, b in zip(scales, scales[1:]) if a != b)

    def test_noise_at_threshold_does_not_oscillate(self):
        rnd = random.Random(1)
        s = self.run_guard([frame(0.85 + rnd.uniform(-0.03, 0.03)) for _ in range(100)])
        self.assertLessEqual(self.flips(s), 1)
        self.assertEqual(s[-1], 0.0)

    def test_single_bad_frames_do_not_stop(self):
        s = self.run_guard([frame(0.8 if i % 10 == 5 else 4.0) for i in range(60)])
        self.assertEqual(set(s), {1.0})

    def test_real_obstacle_stops_on_second_frame(self):
        s = self.run_guard([frame()] * 5 + [frame(0.7)] * 2)
        self.assertEqual(s[-1], 0.0)

    def test_resumes_after_path_clears(self):
        s = self.run_guard([frame()] * 5 + [frame(0.7)] * 5 + [frame()] * 12)
        self.assertEqual(s[9], 0.0)
        self.assertEqual(s[-1], 1.0)
        self.assertEqual(self.flips(s), 2)

    def test_obstacle_in_blind_zone_keeps_stopped(self):
        s = self.run_guard([frame()] * 5 + [frame(0.84)] * 4 + [frame(4.0, blind=0.8)] * 40)
        self.assertEqual(s[-1], 0.0)

    def test_camera_lost_blocks_forward(self):
        g = LidarGuard()
        g.camera_lost()
        self.assertEqual(g.scale, 0.0)

    def test_repeated_seq_is_ignored(self):
        g = LidarGuard()
        for i in range(3):
            g.update(dict(frame(), seq=i), 0.85, 1.5, i * DT)
        for i in range(5):
            g.update(dict(frame(0.5), seq=3), 0.85, 1.5, 1 + i * DT)
        self.assertEqual(g.scale, 1.0)


class SafetyManualTest(unittest.TestCase):
    def setUp(self):
        self.esp = EspBridge("", 115200)
        self.p = SafetyLoop(None, self.esp)
        self.p.last_ok_t = time.time()

    def test_blocks_forward_allows_reverse_and_turn(self):
        for _ in range(3):
            self.p._update_guard(frame(front=0.4))
        self.assertIsNotNone(self.p.manual_block("M,140,140"))
        self.assertIsNone(self.p.manual_block("M,-140,-140"))
        self.assertIsNone(self.p.manual_block("M,-120,120"))
        self.assertIsNone(self.p.manual_block("M,120,-120"))

    def test_guard_off_allows_forward(self):
        for _ in range(3):
            self.p._update_guard(frame(front=0.4))
        self.p.configure({"guard_enabled": False})
        self.assertIsNone(self.p.manual_block("M,140,140"))

    def test_auto_nav_steering_and_abort(self):
        self.p.set_auto_nav(True, speed=140)
        st = dict(frame(front=2.5), nav_action="FORWARD", best_angle=0.0, best_dist=2.5, sectors=[2.5] * 9)
        self.assertEqual(self.p.auto_step(st), "M,140,140")
        st_l = dict(frame(front=1.5), nav_action="LEFT", best_angle=-18.0, best_dist=2.2, sectors=[3.0] * 4 + [1.5] + [1.0] * 4)
        cmd_l = self.p.auto_step(st_l)
        self.assertTrue(cmd_l.startswith("M,"))
        l, r = [int(x) for x in cmd_l[2:].split(",")]
        self.assertLess(l, r)
        # Camera lost immediately disables auto_nav and stops
        self.assertEqual(self.p.auto_step(None), "S")
        self.assertFalse(self.p.auto_nav)
        # Manual abort also disables
        self.p.set_auto_nav(True, speed=140)
        self.p.abort_auto_nav()
        self.assertFalse(self.p.auto_nav)


class Fake4kStream:
    def __init__(self, path, modes, buffers=4, fps=30):
        self.mode = modes[0]
        self.closed = False

    def read(self, timeout=1.0):
        return b"\xff\xd8" + b"\x00" * 200 + b"\xff\xd9"

    def close(self):
        self.closed = True


class RgbCamTest(unittest.TestCase):
    def test_presets_and_capture(self):
        cam = RgbCamera(device="/dev/video2", preset="1080p", opener=Fake4kStream)
        cam.start()
        try:
            time.sleep(0.15)
            self.assertTrue(cam.ok)
            data, seq = cam.jpeg()
            self.assertTrue(data.startswith(b"\xff\xd8"))
            self.assertGreaterEqual(seq, 0)
            cam.set_preset("4k")
            time.sleep(0.15)
            st = cam.status()
            self.assertEqual((st["width"], st["height"]), PRESETS["4k"][:2])
            with self.assertRaises(ValueError):
                cam.set_preset("8k")
        finally:
            cam.stop()

    def test_preview_jpeg_downscales_oversized_frame(self):
        import cv2
        import numpy as np
        big = np.random.RandomState(0).randint(0, 255, (1080, 1920, 3), np.uint8)
        ok, raw = cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.assertTrue(ok)
        raw_b = raw.tobytes()

        class BigStream:
            def __init__(self, path, modes, buffers=4, fps=30):
                self.mode = (1920, 1080, 1920, 1080)
            def read(self, timeout=1.0):
                return raw_b
            def close(self):
                pass

        cam = RgbCamera(device="/dev/video2", preset="1080p", opener=BigStream)
        cam.start()
        try:
            time.sleep(0.15)
            orig, _ = cam.jpeg()
            prev, _ = cam.preview_jpeg(max_w=1280, quality=72)
            self.assertEqual(len(orig), len(raw_b))
            self.assertLess(len(prev), len(orig))
            dec = cv2.imdecode(np.frombuffer(prev, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(dec.shape[1], 1280)
        finally:
            cam.stop()


if __name__ == "__main__":
    unittest.main()
