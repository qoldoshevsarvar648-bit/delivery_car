# -*- coding: utf-8 -*-
"""AprilTag (tag36h11) belgilarini Kinect rangli kamerasida aniqlash.

Har bir chorraha va bekatda bitta belgi turadi; uning raqami dashboard/routes.json dagi
tugunning "tag" maydoni bilan mos keladi. Natija /status dagi "markers" ro'yxatiga tushadi:
    {"id": 3, "cx": 320, "cy": 210, "side": 64.0, "dist": 0.82, "x": -0.05, "age": 0.1}

Qo'shimcha kutubxona kerak emas: OpenCV 4.7+ ichidagi cv2.aruco (DICT_APRILTAG_36h11).
Pi 3'da kadr yarim o'lchamga (320x240) kichraytiriladi va alohida oqimda 3 kadr/s tekshiriladi.
"""
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:          # noqa - kompyuterda OpenCV bo'lmasa ham robot ishlayveradi
    cv2 = None

F_RGB = 525.0                # Kinect v1 rangli kamera fokus masofasi (px, 640x480)


def _make_detector():
    if cv2 is None or not hasattr(cv2, "aruco"):
        return None
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco, "ArucoDetector"):                 # OpenCV 4.7+
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        det = cv2.aruco.ArucoDetector(d, p)
        return lambda gray: det.detectMarkers(gray)
    p = cv2.aruco.DetectorParameters_create()               # eski OpenCV
    return lambda gray: cv2.aruco.detectMarkers(gray, d, parameters=p)


def detect(rgb, tag_size=0.10, mirror=False, detector=None, scale=1.0):
    """rgb: (H, W, 3) uint8. Qaytaradi: belgilar ro'yxati (eng yaqini birinchi)."""
    detector = detector or _make_detector()
    if detector is None or rgb is None:
        return []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h, w = gray.shape[:2]
    small = gray
    if scale != 1.0:          # Pi 3: yarim o'lchamda ~4 barobar tez, 10 sm belgi ~1.5 m gacha ko'rinadi
        small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    corners, ids, _ = detector(small)
    out = []
    if ids is None:
        return out
    f = F_RGB * (w / 640.0)
    for c, i in zip(corners, ids.reshape(-1)):
        pts = c.reshape(4, 2) / scale
        sides = [np.hypot(*(pts[k] - pts[(k + 1) % 4])) for k in range(4)]
        side = float(np.mean(sides))
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        dist = f * tag_size / side if side > 1 else None
        x = (cx - w / 2.0) / f * dist if dist else None
        if x is not None and mirror:
            x = -x
        out.append({"id": int(i), "cx": round(cx), "cy": round(cy), "side": round(side, 1),
                    "dist": round(dist, 2) if dist else None, "x": round(x, 2) if x is not None else None})
    out.sort(key=lambda m: m["dist"] if m["dist"] is not None else 99)
    return out


class MarkerDetector(object):
    """Fon oqimi: rangli kadrdan belgilarni topadi va natijani `current()` orqali beradi."""

    def __init__(self, app):
        self.app = app
        cfg = app.cfg
        self.enabled = bool(cfg.get("markers", True))
        self.tag_size = float(cfg.get("tag_size", 0.10))
        self.fps = float(cfg.get("markers_fps", 3))
        self.hold = float(cfg.get("markers_hold", 1.0))      # shuncha soniya ko'rinmasa ro'yxatdan chiqadi
        self.scale = float(cfg.get("markers_scale", 0.5))    # kadrni kichraytirish (1.0 = to'liq 640x480)
        self.state = "o'chiq"
        self.ms = 0.0
        self._seen = {}
        self._lock = threading.Lock()
        self._detector = _make_detector()
        if self._detector is None:
            self.state = "cv2.aruco topilmadi"
            self.enabled = False

    def start(self):
        t = threading.Thread(target=self._loop, name="markers", daemon=True)
        t.start()

    def _loop(self):
        last = None
        while self.app.running:
            if not self.enabled:
                time.sleep(0.5)
                continue
            src = self.app.src
            if src.video_mode != "rgb":
                self.state = "rangli kamera o'chiq"
                time.sleep(0.3)
                continue
            frame = src.video_frame()
            if frame is None or frame is last:
                time.sleep(0.05)
                continue
            last = frame
            t0 = time.time()
            try:
                found = detect(frame, self.tag_size, bool(self.app.cfg.get("mirror")), self._detector, self.scale)
            except Exception as e:                # noqa - bitta kadr xatosi oqimni to'xtatmasin
                self.state = "xato: %s" % e
                time.sleep(1.0)
                continue
            now = time.time()
            self.ms = self.ms * 0.8 + (now - t0) * 1000 * 0.2
            with self._lock:
                for m in found:
                    if m["id"] not in self._seen:
                        self.app.log("Belgi ko'rindi: #%d (%.1f m)" % (m["id"], m["dist"] or 0))
                    m["t"] = now
                    self._seen[m["id"]] = m
                for k in [k for k, v in self._seen.items() if now - v["t"] > self.hold]:
                    del self._seen[k]
            self.state = "ishlayapti, %.0f ms" % self.ms
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))

    def current(self):
        now = time.time()
        with self._lock:
            out = []
            for m in self._seen.values():
                d = {k: v for k, v in m.items() if k != "t"}
                d["age"] = round(now - m["t"], 2)
                out.append(d)
        out.sort(key=lambda m: m["dist"] if m["dist"] is not None else 99)
        return out

    def status(self):
        return {"enabled": self.enabled, "state": self.state, "tag_size": self.tag_size}
