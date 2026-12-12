# -*- coding: utf-8 -*-
"""Chuqurlik kadridan atrof-muhitni tushunish: pol / to'siq / chuqurlik (zinapoya).

Windows versiyasidagi (KinectRobot.cs) Perception klassining numpy'dagi nusxasi.
Pi 3 sekin bo'lgani uchun kadr `step` marta siyraklashtiriladi (standart: 2 -> 320x240).
"""
import math
import numpy as np

F = 571.26          # Kinect v1 chuqurlik kamerasi fokus masofasi (px, 640x480)
HALF_FOV = 28.5     # gorizontal ko'rish burchagining yarmi (daraja)
HALF_VFOV = 21.5    # vertikal ko'rish burchagining yarmi (daraja)
BIN = 0.05          # gistogramma qadami (m)
BINS = 100          # 0..5 m
SECTORS = 9
W, H = 640, 480


def sector_angle(s):
    return -HALF_FOV + (s + 0.5) * (2 * HALF_FOV / SECTORS)


def _first_over(hist, threshold, max_range):
    """Gistogrammada yig'indi `threshold` dan oshgan birinchi masofa (shovqinga chidamli)."""
    c = np.cumsum(hist)
    idx = np.nonzero(c >= threshold)[0]
    if idx.size == 0:
        return max_range
    return min(max_range, idx[0] * BIN)


class Perception(object):
    def __init__(self, cfg, step=2):
        self.cfg = cfg
        self.step = step
        us = np.arange(0, W, step)
        vs = np.arange(0, H, step)
        U, V = np.meshgrid(us, vs)
        self.xr = ((U - W / 2.0) / F).astype(np.float32)
        self.yr = ((H / 2.0 - V) / F).astype(np.float32)
        mid = (U >= 160) & (U < 480)
        self.mid_col = mid
        self.top_band = mid & (V < 72)
        self.bot_band = mid & (V >= 408)
        self.center = (U >= 200) & (U < 440) & (V >= 200)
        self.px_scale = step * step
        self.shape = U.shape
        self.reset()

    def reset(self):
        mr = self.cfg["max_range"]
        self.front_dist = mr
        self.cliff_dist = mr
        self.sector_dist = [mr] * SECTORS
        self.near_floor = mr
        self.top_floor_ratio = 0.0
        self.bottom_floor_ratio = 0.0
        self.bottom_unknown_ratio = 1.0
        self.blind_ratio = 1.0
        self.pitch = 0.0
        self.roll = 0.0
        self.obstacles = np.zeros((0, 2), np.float32)
        self.cliffs = np.zeros((0, 2), np.float32)
        self.floor_pts = np.zeros((0, 2), np.float32)
        self.labels = np.zeros(self.shape, np.uint8)   # 0 noma'lum, 1 pol, 2 to'siq, 3 chuqurlik, 4 baland
        self.fwd = np.zeros(self.shape, np.float32)
        self.frames = 0

    def process(self, depth_mm, pitch_deg, roll_deg):
        """depth_mm: uint16 (480, 640), millimetr, 0 = noma'lum."""
        c = self.cfg
        mr = c["max_range"]
        s = self.step
        d = depth_mm[::s, ::s].astype(np.float32)
        valid = (d > 0) & (d < 8000)
        z = d * 0.001

        p = math.radians(pitch_deg)
        cp, sp = math.cos(p), math.sin(p)
        mirror = -1.0 if c["mirror"] else 1.0
        x = mirror * self.xr * z                      # + = robotning o'ng tomoni
        y = self.yr * z
        fwd = z * cp - y * sp                         # gorizontal oldinga masofa
        h = c["cam_height"] + y * cp + z * sp         # poldan balandlik

        cliff = valid & (h < -c["cliff_tol"]) & (fwd < 2.5)
        floor = valid & ~cliff & (h <= c["floor_tol"])
        obst = valid & (h > c["floor_tol"]) & (h <= c["robot_height"] + 0.05)
        high = valid & (h > c["robot_height"] + 0.05)

        half = c["robot_width"] / 2.0 + 0.08
        corr = np.abs(x) < half
        binf = np.clip((fwd / BIN).astype(np.int32), 0, BINS - 1)
        thr = max(4, int(c["min_pixels"] / self.px_scale))

        self.front_dist = _first_over(np.bincount(binf[obst & corr], minlength=BINS), thr, mr)
        # Kinect chuqurlikning CHETINI emas, TUBINI ko'radi - tub doim chetdan uzoqroq.
        # Kamera nuri pol sathini kesib o'tgan joy: edge = fwd * H / (H - h)  (h < 0).
        # Chuqurlik cheti shu nuqtadan yaqinroq bo'lishi shart - xavfsiz baho sifatida shuni olamiz.
        hc = c["cam_height"]
        edge = fwd * (hc / np.maximum(hc - h, 1e-3))
        bine = np.clip((edge / BIN).astype(np.int32), 0, BINS - 1)
        self.cliff_dist = _first_over(np.bincount(bine[cliff & corr], minlength=BINS), thr * 3, mr)

        ox, of = x[obst], fwd[obst]
        if ox.size:
            ang = np.degrees(np.arctan2(ox, of))
            sec = ((ang + HALF_FOV) / (2 * HALF_FOV) * SECTORS).astype(np.int32)
            ok = (sec >= 0) & (sec < SECTORS)
            db = np.clip((np.hypot(ox, of) / BIN).astype(np.int32), 0, BINS - 1)
            hist = np.bincount(sec[ok] * BINS + db[ok], minlength=SECTORS * BINS).reshape(SECTORS, BINS)
            sthr = max(2, thr // 2)
            self.sector_dist = [_first_over(hist[i], sthr, mr) for i in range(SECTORS)]
        else:
            self.sector_dist = [mr] * SECTORS

        # Avtomatik kamera burchagi uchun pol ko'rinishi
        self.near_floor = _first_over(np.bincount(binf[floor & self.mid_col], minlength=BINS),
                                      max(4, int(300 / self.px_scale)), mr)
        tb, bb = self.top_band, self.bot_band
        self.top_floor_ratio = np.count_nonzero(floor & tb & (fwd < 2.5)) / float(max(1, np.count_nonzero(tb)))
        nb = float(max(1, np.count_nonzero(bb)))
        self.bottom_floor_ratio = np.count_nonzero(floor & bb) / nb
        self.bottom_unknown_ratio = np.count_nonzero(~valid & bb) / nb
        self.blind_ratio = np.count_nonzero(~valid & self.center) / float(max(1, np.count_nonzero(self.center)))

        # Xarita uchun nuqtalar (soni cheklangan - Pi sekin)
        self.obstacles = np.stack([x[obst], fwd[obst]], 1)[::6]
        self.cliffs = np.stack([x[cliff] * (edge[cliff] / np.maximum(fwd[cliff], 1e-3)), edge[cliff]], 1)[::6]
        self.floor_pts = np.stack([x[floor], fwd[floor]], 1)[::25]

        lab = np.zeros(self.shape, np.uint8)
        lab[floor] = 1
        lab[obst] = 2
        lab[cliff] = 3
        lab[high] = 4
        self.labels = lab
        self.fwd = fwd
        self.pitch, self.roll = pitch_deg, roll_deg
        self.frames += 1

    def overlay_rgb(self):
        """Tasniflangan kadr rangli rasm sifatida (H/step, W/step, 3)."""
        return overlay_image(self.labels, self.fwd)


def overlay_image(lab, fwd):
    """Tasnif (labels) + masofa (fwd) -> rangli rasm. Alohida funksiya: veb-panel uni
    boshqa jarayonda ham chaqira oladi. Palitra + np.where maskali indekslashdan tezroq."""
    img = _PALETTE[np.clip(lab, 0, 4)]
    is_floor, is_obst = lab == 1, lab == 2
    with np.errstate(invalid="ignore"):
        k = np.clip(140 - np.nan_to_num(fwd) * 25, 40, 140).astype(np.uint8)
        img[..., 1] = np.where(is_floor, k, np.where(is_obst, np.where(fwd > 1.5, 170, 60), img[..., 1]))
    img[..., 2] = np.where(is_floor, k // 3, img[..., 2])
    return img


# 0 noma'lum, 1 pol (yashil, masofaga qarab), 2 to'siq (qizil/sariq), 3 chuqurlik, 4 ko'r zona
_PALETTE = np.array([[0, 0, 0], [0, 0, 0], [255, 0, 0], [220, 0, 255], [40, 50, 80]], np.uint8)
