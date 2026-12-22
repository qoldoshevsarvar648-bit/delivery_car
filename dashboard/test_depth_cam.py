# -*- coding: utf-8 -*-
"""HP60C kadr formati, masofa tahlili va kamera oqimi testlari (kamera shart emas).
Ishga tushirish:  python test_depth_cam.py"""
import ctypes
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2                                                   # noqa: E402
import numpy as np                                           # noqa: E402

import depth_cam                                             # noqa: E402
from depth_cam import DepthCamera, ColorCapture, MODES, PREFIX, parse_frame   # noqa: E402
from line_cam import LineCamera                              # noqa: E402
from markers import detect                                   # noqa: E402
from perception import Perception, find_floor                # noqa: E402

K = (443.635, 443.320, 321.799, 238.200)


def scene(w=320, h=240, height=0.25, pitch=-12.0, roll=0.0, wall=3.5, box=None, pit=None):
    """Pol + devor (+ quti, + chuqurlik) sahnasining chuqurlik kadri, mm. box: (masofa, x, eni, balandligi)."""
    s = w / 640.0
    fx, fy, cx, cy = [v * s for v in K]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    xr, yr = (u - cx) / fx, (cy - v) / fy
    p, r = math.radians(pitch), math.radians(roll)
    fwd = math.cos(p) - yr * math.sin(p)                     # z = 1 uchun
    up = xr * math.sin(r) + (yr * math.cos(p) + math.sin(p)) * math.cos(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(up < 0, -height / up, np.inf)           # pol
        if pit:                                              # pit: (chetigacha masofa, chuqurligi)
            z = np.where(z * fwd > pit[0], np.where(up < 0, -(height + pit[1]) / up, np.inf), z)
        z = np.minimum(z, wall / fwd)
        if box:
            zb = box[0] / fwd
            hit = (np.abs(xr * zb - box[1]) < box[2] / 2) & (height + up * zb < box[3]) & (height + up * zb >= 0)
            z = np.where(hit, np.minimum(z, zb), z)
    mm = z * 1000.0
    return np.where((mm > 250) & (mm < 4090), mm, 0).round().astype(np.uint16)


def composite(mm, color=None, k=K, colour_fx=590.2):
    """Chuqurlik va rangli rasmdan HP60C yuboradigan xom buferni yasaydi."""
    if color is None:
        color = np.full((480, 640, 3), 120, np.uint8)
    jpg = cv2.imencode(".jpg", cv2.flip(color, 0))[1].tobytes()
    pre = np.zeros(PREFIX // 4, "<u4")
    f = pre.view("<f4")
    f[2:6] = k
    f[11:15] = (colour_fx, colour_fx, 332.8, 232.3)
    pre[268] = len(jpg)
    stored = np.rot90(mm.astype("<u2") << 4, 1)              # rot90(..., 3) ning teskarisi
    return pre.tobytes() + jpg + np.ascontiguousarray(stored).tobytes() + bytes(512)


class FormatTest(unittest.TestCase):
    def test_v4l2_struct_sizes_match_kernel(self):
        want = (208, 88) if ctypes.sizeof(ctypes.c_void_p) == 8 else (204, 68)
        self.assertEqual((ctypes.sizeof(depth_cam._Format), ctypes.sizeof(depth_cam._Buffer)), want)
        self.assertEqual((ctypes.sizeof(depth_cam._Capability), ctypes.sizeof(depth_cam._ReqBufs)), (104, 20))
        if want[0] == 208:
            self.assertEqual((depth_cam._S_FMT, depth_cam._DQBUF), (0xC0D05605, 0xC0585611))

    def test_all_modes_roundtrip(self):
        for _, _, w, h in MODES:
            mm = np.arange(w * h).reshape(h, w) % 4000
            jpeg, got, k, cfx = parse_frame(composite(mm), w, h)
            np.testing.assert_array_equal(got, mm)
            self.assertEqual(jpeg[:2], b"\xff\xd8")
            self.assertAlmostEqual(k[0], 443.635, 2)
            self.assertAlmostEqual(cfx, 590.2, 1)

    def test_fraction_rounds_without_overflow(self):
        buf = bytearray(composite(np.zeros((240, 320), np.uint16)))
        buf[-512 - 4:-512] = (0xFFFF).to_bytes(2, "little") + (16 * 5 + 7).to_bytes(2, "little")
        _, mm, _, _ = parse_frame(bytes(buf), 320, 240)
        self.assertEqual(sorted(np.unique(mm)), [0, 5, 4096])

    def test_damaged_buffers_raise_value_error(self):
        good = composite(scene())
        for bad in (b"", good[:100], good[:-60000], bytes(len(good)), good[:PREFIX] + b"x" * 9999):
            with self.assertRaises(ValueError):
                parse_frame(bad, 320, 240)

    def test_missing_calibration_uses_defaults(self):
        _, _, k, cfx = parse_frame(composite(scene(), k=(0, 0, 0, 0), colour_fx=float("nan")), 320, 240)
        self.assertEqual((k, cfx), (depth_cam.DEFAULT_K, depth_cam.DEFAULT_COLOR_FX))


class PerceptionTest(unittest.TestCase):
    def run_on(self, height=0.25, pitch=-12.0, roll=0.0, size=(320, 240), noise=0.0, **kw):
        p = Perception(height, pitch, roll)
        mm = scene(size[0], size[1], height, pitch, roll, **kw)
        if noise:
            n = np.random.RandomState(0).normal(0, noise, mm.shape)
            mm = np.where(mm > 0, np.maximum(1, mm + n), 0).astype(np.uint16)
        p.process(mm, K)
        return p

    def test_open_floor_has_no_obstacle_or_cliff(self):
        p = self.run_on(noise=19)                            # kameraning haqiqiy shovqini ~19 mm
        self.assertGreater(p.front, 3.3)
        self.assertEqual(p.cliff, 4.0)

    def test_box_distance_in_both_modes(self):
        for size in ((160, 120), (320, 240), (640, 480)):
            p = self.run_on(size=size, box=(1.2, 0.0, 0.3, 0.3))
            self.assertAlmostEqual(p.front, 1.2, delta=0.06)

    def test_box_beside_the_path_only_in_sectors(self):
        p = self.run_on(box=(1.5, 0.75, 0.3, 0.3))           # o'ng tomonda
        self.assertGreater(p.front, 3.3)
        self.assertLess(min(p.sectors[6:]), 1.9)
        self.assertGreater(min(p.sectors[:4]), 3.0)

    def test_stairs_down_reported_not_further_than_edge(self):
        p = self.run_on(pitch=-25.0, pit=(0.9, 0.3))
        self.assertLessEqual(p.cliff, 1.0)
        self.assertGreater(p.cliff, 0.3)

    def test_floor_measurement_recovers_mount(self):
        for want in ((0.25, -12.0, 0.0), (0.40, -25.0, 4.0), (0.12, 0.0, -3.0)):
            p = self.run_on(*want, noise=10, box=(1.4, 0.3, 0.3, 0.4))
            got = find_floor(p.points())
            self.assertIsNotNone(got, want)
            self.assertAlmostEqual(got[0], want[0], delta=0.02)
            self.assertAlmostEqual(got[1], want[1], delta=1.5)
            self.assertAlmostEqual(got[2], want[2], delta=1.5)

    def test_floor_not_invented_when_only_wall_visible(self):
        p = self.run_on(pitch=20.0, wall=1.0)
        self.assertIsNone(find_floor(p.points()))


class FakeStream(object):
    mode = MODES[0]
    frames = []

    def __init__(self, path, modes):
        self.i = 0

    def read(self, timeout):
        if self.i >= len(self.frames):
            time.sleep(0.02)
            return None
        self.i += 1
        return self.frames[self.i - 1]

    def close(self):
        pass


def wait(cond, sec=5.0):
    end = time.time() + sec
    while time.time() < end and not cond():
        time.sleep(0.02)
    return cond()


class CameraTest(unittest.TestCase):
    def camera(self, frames, **kw):
        cls = type("S", (FakeStream,), {"frames": frames})
        cam = DepthCamera("/dev/fake", opener=cls, **kw)
        cam.set_mount(0.25, -12.0, 0.0)
        cam.start()
        self.addCleanup(cam.stop)
        return cam

    def test_bad_frame_is_skipped_and_stale_camera_reported(self):
        cam = self.camera([composite(scene(box=(1.0, 0, 0.3, 0.3))), b"buzilgan"])
        self.assertTrue(wait(lambda: cam.ok))
        st = cam.status()
        self.assertAlmostEqual(st["front"], 1.0, delta=0.06)
        json.dumps(st)
        self.assertTrue(wait(lambda: not cam.ok, 2.0))       # kadr kelmay qoldi
        self.assertFalse(cam.status()["ok"])

    def test_picture_is_upright_and_views_render(self):
        img = np.zeros((480, 640, 3), np.uint8)
        img[:240] = 255                                      # tepasi oq
        cam = self.camera([composite(scene(), img)] * 50)
        self.assertTrue(wait(lambda: cam.ok))
        got, _ = cam.color()
        self.assertGreater(got[50].mean(), 200)
        self.assertLess(got[430].mean(), 50)
        for v in ("camera", "depth", "map"):
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(cam.view(v)[0], np.uint8), 1))
        ok, gray = ColorCapture(cam).read()
        self.assertEqual((ok, gray.shape), (True, (240, 320)))

    def test_level_saves_and_reloads(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.json")
            cam = self.camera([composite(scene(height=0.33, pitch=-18.0))] * 50, settings_path=path)
            self.assertTrue(wait(lambda: cam.ok))
            cam.level()
            again = DepthCamera("off", settings_path=path)
            self.assertAlmostEqual(again.per.height, 0.33, delta=0.02)
            self.assertAlmostEqual(again.per.pitch, -18.0, delta=1.0)
            with self.assertRaises(ValueError):
                cam.set_mount(height=9)

    def test_kernel_struct_sizes(self):
        import ctypes
        import depth_cam
        self.assertEqual(ctypes.sizeof(depth_cam._StreamParm), 204)
        self.assertEqual(ctypes.sizeof(depth_cam._FrmIval), 52)
        self.assertEqual(depth_cam._S_PARM, 0xC0CC5616)
        self.assertEqual(depth_cam._ENUM_IVAL, 0xC034564B)

    def test_requested_width_is_tried_first(self):
        self.assertEqual([m[2] for m in DepthCamera("off", width=160).modes], [160, 320, 640])
        self.assertEqual([m[2] for m in DepthCamera("off").modes], [320, 160, 640])

    def test_missing_camera_gives_clear_error(self):
        cam = DepthCamera("auto", opener=FakeStream)
        cam.start()
        self.addCleanup(cam.stop)
        self.assertTrue(wait(lambda: cam.error))
        self.assertIn("3482:6723", cam.status()["error"])

    def test_line_camera_falls_back_to_hp60c(self):
        cap = object()
        lc = LineCamera(None, "auto", fallback=lambda: cap)
        lc._candidates = lambda: []
        self.assertIs(lc._open(), cap)
        lc.device = "7"                                      # aniq qurilma ko'rsatilgan - almashtirilmaydi
        self.assertIsNone(lc._open())


class MarkerTest(unittest.TestCase):
    def test_distance_from_half_size_frame(self):
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        img = np.full((240, 320), 255, np.uint8)
        img[80:140, 130:190] = cv2.aruco.generateImageMarker(d, 3, 60)
        m = detect(img, 590.0)
        self.assertEqual(m[0]["id"], 3)
        self.assertAlmostEqual(m[0]["dist"], 295 * 0.10 / 60, delta=0.03)


class HttpTest(unittest.TestCase):
    def test_state_stream_and_mount_api(self):
        from server import DashboardServer, EspBridge, SafetyLoop, make_handler
        cam = DepthCamera("x", opener=type("S", (FakeStream,), {"frames": [composite(scene())] * 80}))
        cam.start()
        self.addCleanup(cam.stop)
        self.assertTrue(wait(lambda: cam.ok))
        esp = EspBridge("", 115200)
        loop = SafetyLoop(cam, esp)
        loop.start()
        self.addCleanup(loop.stop)
        srv = DashboardServer(("127.0.0.1", 0), make_handler(loop, esp))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = "http://127.0.0.1:%d" % srv.server_address[1]

        def post(path, obj):
            req = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=5).read())

        self.assertTrue(post("/api/depth", {"height": 0.25, "pitch": -12})["ok"])
        self.assertFalse(post("/api/depth", {"height": "abc"})["ok"])
        self.assertTrue(post("/api/depth", {"action": "level"})["ok"])
        st = json.loads(urllib.request.urlopen(base + "/api/state", timeout=5).read())
        self.assertTrue(st["depth"]["ok"])
        self.assertAlmostEqual(st["depth"]["pitch"], -12, delta=1)
        with urllib.request.urlopen(base + "/api/depth/stream?v=map", timeout=5) as r:
            self.assertIn(b"image/jpeg", r.read(400))
        self.assertIn(b"</html>", urllib.request.urlopen(base + "/", timeout=5).read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
