# -*- coding: utf-8 -*-
"""Chuqurlik kadridan atrofni tushunish: pol / to'siq / chuqurlik (zinapoya).

Kamera burchagi va balandligi ma'lum bo'lsa, har bir nuqtaning poldan balandligi hisoblanadi:
pol atrofidagilari - pol, undan balandi - to'siq, pastdagisi - chuqurlik (zina).
Pi 3 uchun kadr ~160x120 nuqtagacha siyraklashtiriladi.
"""
import math

import numpy as np

try:
    import cv2
except ImportError:          # pragma: no cover
    cv2 = None

BIN = 0.05                   # gistogramma qadami (m)
BINS = 100                   # 0..5 m
SECTORS = 9
HALF_FOV = 36.0              # gorizontal ko'rish burchagining yarmi (fx = 443 px, 640 px)
MAX_RANGE = 4.0              # m
ROBOT_WIDTH = 0.40
ROBOT_HEIGHT = 0.50
FLOOR_TOL = 0.06             # poldan shuncha baland nuqta hali pol
CLIFF_TOL = 0.10             # poldan shuncha past nuqta - chuqurlik
MIN_PIXELS = 7               # shundan kam nuqta - shovqin (160x120 to'rda)

UNKNOWN, FLOOR, OBSTACLE, CLIFF, HIGH = range(5)


def _first_over(hist, threshold):
    """Yig'indi `threshold` ga yetgan birinchi masofa (yakka shovqin nuqtalariga chidamli)."""
    idx = np.nonzero(np.cumsum(hist) >= threshold)[0]
    return MAX_RANGE if idx.size == 0 else min(MAX_RANGE, float(idx[0] * BIN))


class Perception(object):
    def __init__(self, height=0.30, pitch=0.0, roll=0.0):
        self.set_mount(height, pitch, roll)
        self.front = self.cliff = MAX_RANGE
        self.sectors = [MAX_RANGE] * SECTORS
        self.blind = 1.0
        self.labels = np.zeros((120, 160), np.uint8)
        self.x = self.y = self.z = self.fwd = np.zeros((120, 160), np.float32)
        self._k = None

    def set_mount(self, height=0.30, pitch=0.0, roll=0.0):
        """height - kameraning poldan balandligi (m), pitch - tepaga (+) / pastga (-) burchagi (daraja)."""
        self.height, self.pitch, self.roll = height, pitch, roll

    def _rays(self, shape, k, step):
        """Har piksel uchun (x/z, y/z). k - 640x480 uchun fx, fy, cx, cy."""
        if self._k != (shape, k):
            h, w = shape
            s = w / 640.0
            fx, fy, cx, cy = [v * s for v in k]
            u, v = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
            self._xr = ((u - cx) / fx).astype(np.float32)
            self._yr = ((cy - v) / fy).astype(np.float32)
            fu, fv = u / float(w), v / float(h)
            self._center = (fu >= 0.31) & (fu < 0.69) & (fv >= 0.42)
            self._k = (shape, k)

    def process(self, mm, k):
        """mm: uint16 (H, W), millimetr, 0 = o'lchanmagan."""
        step = max(1, mm.shape[1] // 160)
        self._rays(mm.shape, tuple(k), step)
        z = mm[::step, ::step] * np.float32(0.001)
        valid = z > 0
        x, y = self._xr * z, self._yr * z                 # x o'ngga, y tepaga
        p, r = math.radians(self.pitch), math.radians(self.roll)
        cp, sp, cr, sr = math.cos(p), math.sin(p), math.cos(r), math.sin(r)
        fwd = z * cp - y * sp                             # gorizontal oldinga masofa
        h = self.height + x * sr + (y * cp + z * sp) * cr   # poldan balandlik

        cliff = valid & (h < -CLIFF_TOL) & (fwd < 2.5)
        obst = valid & (h > FLOOR_TOL) & (h <= ROBOT_HEIGHT + 0.05)
        corr = np.abs(x) < ROBOT_WIDTH / 2.0 + 0.08       # robot o'tadigan yo'lak

        self.front = _first_over(self._hist(fwd[obst & corr]), MIN_PIXELS)
        # Kamera chuqurlikning CHETINI emas, TUBINI ko'radi - tub doim uzoqroq. Nur pol sathini
        # kesib o'tgan joyni olamiz: edge = fwd * H / (H - h), h < 0.
        c = cliff & corr
        edge = fwd[c] * (self.height / np.maximum(self.height - h[c], 1e-3))
        self.cliff = _first_over(self._hist(edge), MIN_PIXELS * 3)

        ox, of = x[obst], fwd[obst]
        sec = ((np.degrees(np.arctan2(ox, of)) + HALF_FOV) / (2 * HALF_FOV) * SECTORS).astype(np.int32)
        dist = np.hypot(ox, of)
        self.sectors = [_first_over(self._hist(dist[sec == i]), MIN_PIXELS // 2) for i in range(SECTORS)]
        self.blind = float(np.count_nonzero(~valid & self._center)) / max(1, np.count_nonzero(self._center))

        lab = np.zeros(z.shape, np.uint8)
        lab[valid] = FLOOR
        lab[obst] = OBSTACLE
        lab[valid & (h > ROBOT_HEIGHT + 0.05)] = HIGH
        lab[cliff] = CLIFF
        self.labels, self.x, self.y, self.z, self.fwd = lab, x, y, z, fwd

    @staticmethod
    def _hist(d):
        return np.bincount(np.clip((d / BIN).astype(np.int32), 0, BINS - 1), minlength=BINS)

    def points(self):
        """O'lchangan nuqtalar kamera koordinatalarida: (N, 3) - o'ngga, tepaga, oldinga (m)."""
        m = (self.z > 0) & (self.z < 3.0)
        return np.stack([self.x[m], self.y[m], self.z[m]], 1).astype(np.float64)


def find_floor(pts, tries=200, tol=0.02, seed=0):
    """Nuqtalardan pol tekisligini topadi (RANSAC) -> (balandlik, pitch, roll) yoki None."""
    if len(pts) < 300:
        return None
    rng = np.random.RandomState(seed)
    sample = pts[rng.choice(len(pts), min(len(pts), 3000), replace=False)]
    best, best_n = None, 0
    for _ in range(tries):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n = n / ln * (1 if n[1] >= 0 else -1)
        height = -float(n @ a)
        # Pol: normali tepaga qaragan (kamera 45 darajadan ko'p egilmagan) va kameradan pastda
        if n[1] < 0.7 or not 0.03 <= height <= 1.5:
            continue
        cnt = int(np.count_nonzero(np.abs(sample @ n + height) < tol))
        if cnt > best_n:
            best, best_n = (n, height), cnt
    if best is None or best_n < 0.15 * len(sample):
        return None
    n, height = best
    inl = pts[np.abs(pts @ n + height) < tol * 1.5]        # eng kichik kvadratlar bilan aniqlashtirish
    mean = inl.mean(axis=0)
    n = np.linalg.svd(inl - mean, full_matrices=False)[2][2]
    n = n if n[1] >= 0 else -n
    pitch = math.degrees(math.atan2(n[2], n[1]))
    roll = math.degrees(math.asin(max(-1.0, min(1.0, n[0]))))
    # Stol yoki quti usti emas, pol bo'lishi uchun: undan ancha past nuqtalar ko'p bo'lmasin
    height = -float(n @ mean)
    if np.count_nonzero(pts @ n + height < -0.08) > 0.10 * len(pts):
        return None
    return height, pitch, roll


# ---------------------------------------------------------------- panel rasmlari (BGR)
_COLORS = np.array([[0, 0, 0], [60, 130, 30], [40, 60, 235], [230, 0, 200], [90, 70, 50]], np.uint8)


def render_labels(p):
    """Yashil - pol, qizil (yaqin) / sariq (uzoq) - to'siq, pushti - chuqurlik, qora - ko'rinmaydi."""
    img = _COLORS[p.labels]
    img[(p.labels == OBSTACLE) & (p.fwd > 1.5)] = (0, 190, 240)
    return cv2.resize(img, (480, 360), interpolation=cv2.INTER_NEAREST)


def render_map(p, size=400):
    """Yuqoridan ko'rinish: robot pastda markazda, har 1 m da yoy."""
    img = np.full((size, size, 3), 18, np.uint8)
    s = size / (MAX_RANGE + 0.3)
    ox, oy = size // 2, size - 12
    for lab, col in ((FLOOR, (45, 75, 35)), (CLIFF, (230, 0, 200)), (OBSTACLE, (40, 60, 235))):
        m = p.labels == lab
        px = (ox + p.x[m] * s).astype(np.int32)
        py = (oy - p.fwd[m] * s).astype(np.int32)
        ok = (px >= 1) & (px < size) & (py >= 1) & (py < size)
        img[py[ok], px[ok]] = col
        if lab != FLOOR:
            img[py[ok] - 1, px[ok]] = img[py[ok], px[ok] - 1] = col
    for m in range(1, int(MAX_RANGE) + 1):
        cv2.ellipse(img, (ox, oy), (int(m * s), int(m * s)), 0, 270 - HALF_FOV, 270 + HALF_FOV, (85, 85, 85), 1)
        cv2.putText(img, "%d m" % m, (ox + 4, oy - int(m * s) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    hw = int(ROBOT_WIDTH / 2 * s)
    cv2.rectangle(img, (ox - hw, oy - 4), (ox + hw, size - 1), (220, 200, 80), -1)
    return img
