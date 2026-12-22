# -*- coding: utf-8 -*-
"""Kamera orqali chiziq aniqlash testlari: sun'iy kadrlar (to'q pol, notekis yorug'lik, shovqin).
Ishga tushirish:  python test_line_cam.py   (kamera shart emas)"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2                                            # noqa: E402
from line_cam import JUNCTION, LINE, NONE, detect    # noqa: E402

FW, FH = 320, 240


def floor(seed=0, base=60, grad=0, noise=6, blotches=True):
    """To'q pol: asosiy yorqinlik, chapdan o'ngga gradient, shovqin, dog'lar."""
    rnd = np.random.RandomState(seed)
    img = np.full((FH, FW), float(base))
    img += np.linspace(-grad / 2.0, grad / 2.0, FW)[None, :]
    img += rnd.normal(0, noise, img.shape)
    if blotches:
        for _ in range(6):
            cx, cy, r = rnd.randint(0, FW), rnd.randint(0, FH), rnd.randint(20, 60)
            cv2.circle(img, (cx, cy), r, float(base + rnd.uniform(-12, 12)), -1)
        img = cv2.GaussianBlur(img, (0, 0), 6) + rnd.normal(0, noise / 2.0, img.shape)
    return img


def tape(img, p0, p1, width=18, delta=28):
    """Poldan delta ga qoraroq izolenta."""
    m = np.zeros(img.shape, np.uint8)
    cv2.line(m, p0, p1, 255, width)
    out = img.copy()
    out[m > 0] -= delta
    return out


def bgr(img):
    g = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def straight(x, **kw):
    return tape(floor(**kw.pop("floor", {})), (x, FH), (x, 0), **kw)


class LineCamTest(unittest.TestCase):
    def test_no_line_on_noisy_dark_floor(self):
        for seed in range(8):
            r = detect(bgr(floor(seed)))
            self.assertEqual(r["state"], NONE, (seed, r["contrast"], r["xs"]))

    def test_no_line_with_strong_light_gradient(self):
        for seed in range(4):
            r = detect(bgr(floor(seed, base=90, grad=80)))
            self.assertEqual(r["state"], NONE, (seed, r["contrast"]))

    def test_centered_line(self):
        r = detect(bgr(straight(FW // 2)))
        self.assertEqual(r["state"], LINE)
        self.assertLess(abs(r["err"]), 0.08)

    def test_line_offsets_have_right_sign_and_order(self):
        errs = [detect(bgr(straight(x)))["err"] for x in (40, 100, 160, 220, 280)]
        self.assertEqual(errs, sorted(errs), errs)
        self.assertLess(errs[0], -0.5)
        self.assertGreater(errs[-1], 0.5)

    def test_flip_mirrors_error(self):
        img = bgr(straight(230))
        self.assertAlmostEqual(detect(img)["err"], -detect(img, flip=True)["err"], delta=0.05)

    def test_black_tape_on_dark_floor_low_contrast(self):
        for seed in range(5):
            r = detect(bgr(straight(200, floor={"seed": seed, "base": 45}, delta=20)))
            self.assertEqual(r["state"], LINE, (seed, r["contrast"]))
            self.assertAlmostEqual(r["err"], (200 - FW / 2) / (FW / 2), delta=0.08)

    def test_line_under_uneven_light(self):
        r = detect(bgr(straight(100, floor={"base": 90, "grad": 80}, delta=25)))
        self.assertEqual(r["state"], LINE)
        self.assertLess(r["err"], -0.2)

    def test_curve_to_the_right_looks_ahead(self):
        r = detect(bgr(tape(floor(), (FW // 2, FH), (FW - 30, int(FH * 0.35)))))
        self.assertEqual(r["state"], LINE)
        self.assertGreater(r["err"], 0.1)

    def test_cross_line_is_junction(self):
        img = tape(straight(FW // 2), (0, int(FH * 0.8)), (FW, int(FH * 0.8)))
        self.assertEqual(detect(bgr(img))["state"], JUNCTION)

    def test_diagonal_line_is_not_junction(self):
        r = detect(bgr(tape(floor(), (40, FH), (FW - 40, int(FH * 0.35)))))
        self.assertEqual(r["state"], LINE)

    def test_tracking_prefers_previous_line(self):
        img = tape(straight(60), (250, FH), (250, 0))
        self.assertLess(detect(bgr(img), prev_x=30)["err"], -0.3)
        self.assertGreater(detect(bgr(img), prev_x=130)["err"], 0.3)

    def test_too_faint_tape_is_ignored(self):
        r = detect(bgr(straight(160, delta=6)))
        self.assertEqual(r["state"], NONE)


class FakeEsp(object):
    def __init__(self):
        self.sent = []

    def send(self, cmd):
        self.sent.append(cmd)
        return True, "OK"


class FakeCap(object):
    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        pass


class LineCameraLoopTest(unittest.TestCase):
    def run_cam(self, frames, **kw):
        import threading
        import time
        from line_cam import LineCamera
        esp = FakeEsp()
        cam = LineCamera(esp, device="0", fps=200, **kw)
        caps = [FakeCap(frames)]
        cam._open = lambda: caps.pop() if caps else None   # bir marta ochiladi, qayta ochilmaydi
        cam.jpeg()                                   # panel ochiq: rasm ham tayyorlansin
        cam.running = True
        t = threading.Thread(target=cam._run, daemon=True)
        t.start()
        deadline = time.time() + 5
        while len(esp.sent) < len(frames) and time.time() < deadline:
            time.sleep(0.01)
        cam.stop()
        t.join(2)
        return cam, esp

    def test_sends_v_messages_to_esp(self):
        frames = [bgr(straight(260)), bgr(floor(1)), bgr(tape(straight(160), (0, 200), (FW, 200)))]
        cam, esp = self.run_cam(frames)
        self.assertEqual(len(esp.sent), 3, esp.sent)
        parts = [m.split(",") for m in esp.sent]
        self.assertTrue(all(p[0] == "V" and len(p) == 3 for p in parts))
        self.assertGreater(float(parts[0][1]), 0.4)
        self.assertEqual([p[2] for p in parts], ["1", "0", "2"])
        self.assertTrue(cam.jpeg().startswith(b"\xff\xd8"))
        snap = cam.snapshot()
        self.assertEqual(snap["state"], "chorraha")

    def test_flip_setting_reverses_sign(self):
        cam, esp = self.run_cam([bgr(straight(260))], flip=True)
        self.assertLess(float(esp.sent[0].split(",")[1]), -0.4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
