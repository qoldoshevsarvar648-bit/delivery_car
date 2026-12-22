# -*- coding: utf-8 -*-
"""AprilTag (tag36h11) belgilarini HP60C rangli tasvirida aniqlash.

Har bir chorraha va bekatda bitta belgi turadi; uning raqami routes.json dagi tugunning "tag"
maydoni bilan mos keladi. Natija: {"id": 3, "dist": 0.82, "x": -0.05, "age": 0.1}
Qo'shimcha kutubxona kerak emas: OpenCV 4.7+ ichidagi cv2.aruco.
"""
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:          # pragma: no cover
    cv2 = None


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


def detect(gray, fx, tag_size=0.10, detector=None):
    """gray: kulrang kadr; fx: 640 px enli kadr uchun fokus masofasi. Eng yaqin belgi birinchi."""
    detector = detector or _make_detector()
    if detector is None or gray is None:
        return []
    w = gray.shape[1]
    f = fx * w / 640.0
    corners, ids, _ = detector(gray)
    out = []
    for c, i in zip(corners, [] if ids is None else ids.reshape(-1)):
        pts = c.reshape(4, 2)
        side = float(np.mean([np.hypot(*(pts[k] - pts[(k + 1) % 4])) for k in range(4)]))
        if side <= 1:
            continue
        dist = f * tag_size / side
        out.append({"id": int(i), "dist": round(dist, 2),
                    "x": round((float(pts[:, 0].mean()) - w / 2.0) / f * dist, 2)})
    out.sort(key=lambda m: m["dist"])
    return out


class MarkerDetector(object):
    """Fon oqimi. Pi'ni behuda yuklamaslik uchun faqat `active()` rost bo'lganda ishlaydi."""

    HOLD = 1.0                   # shuncha soniya ko'rinmasa ro'yxatdan chiqadi

    def __init__(self, cam, active, tag_size=0.10, fps=3):
        self.cam = cam
        self.active = active
        self.tag_size = tag_size
        self.period = 1.0 / fps
        self.running = False
        self._seen = {}
        self._lock = threading.Lock()
        self._detector = _make_detector()

    def start(self):
        if self._detector is None:
            return
        self.running = True
        threading.Thread(target=self._loop, name="markers", daemon=True).start()

    def stop(self):
        self.running = False

    def _loop(self):
        last = -1
        while self.running:
            time.sleep(self.period)
            if not self.cam.ok or self.cam.seq == last or not self.active():
                continue
            try:
                # 320x240: ~4 barobar tez, 10 sm belgi ~1.5 m gacha ko'rinadi
                gray, last = self.cam.color(reduced=True)
                found = detect(gray, self.cam.color_fx, self.tag_size, self._detector)
            except Exception:                     # noqa - bitta kadr xatosi oqimni to'xtatmasin
                continue
            now = time.time()
            with self._lock:
                for m in found:
                    self._seen[m["id"]] = (now, m)

    def current(self):
        now = time.time()
        with self._lock:
            self._seen = {k: v for k, v in self._seen.items() if now - v[0] <= self.HOLD}
            out = [dict(m, age=round(now - t, 2)) for t, m in self._seen.values()]
        return sorted(out, key=lambda m: m["dist"])
