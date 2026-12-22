# -*- coding: utf-8 -*-
"""USB kamera orqali chiziqni aniqlash (IR datchik o'rniga).

Kamera robot oldida pastga qaratib o'rnatiladi. Har kadrda:
  - qora chiziq qidiriladi. Yorqinlik bo'yicha emas, KONTRAST bo'yicha (black-hat):
    to'q pol ustidagi undan ham qoraroq tor tasma topiladi, notekis yorug'lik xalaqit bermaydi;
  - kadrning pastki qismi 3 ta polosaga bo'linadi (yaqin / o'rta / uzoq), har birida chiziq markazi;
  - og'ish err = -1 (chiziq chapda) .. +1 (o'ngda), ko'ndalang chiziq bo'lsa - chorraha.
Natija ESP32 ga "V,<err>,<holat>" ko'rinishida yuboriladi (holat: 0 yo'q, 1 chiziq, 2 chorraha).
ESP32 kamera xabari 0.4 s kelmasa to'xtaydi - kamera uzilsa robot ko'r-ko'rona yurmaydi.
"""
import platform
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:          # pragma: no cover - Pi'da: sudo apt install python3-opencv
    cv2 = None

W, H = 160, 120              # ishlov berish o'lchami (Pi 3 uchun yengil)
ROI_TOP = 0.35               # kadrning yuqori 35% i (uzoq, ufq) hisobga olinmaydi
# (boshi, oxiri - kadr balandligining ulushi, vazni): yaqin -> uzoq
BANDS = ((0.80, 1.00, 0.5), (0.60, 0.80, 0.3), (0.35, 0.60, 0.2))
LINE_KERNEL = 31             # px: shundan tor qora tasmalar "chiziq" (chiziq kengligidan ~3 marta katta)
CROSS_KERNEL = 25            # px: ko'ndalang chiziq uchun vertikal yadro
MAX_LINE_FRAC = 0.35         # chiziq kadr enining 35% idan keng bo'lmaydi
CROSS_ROW_FRAC = 0.55        # qatorning 55% i qora bo'lsa - ko'ndalang chiziq (chorraha)
MAX_JUMP = 0.25              # qo'shni polosalardagi chiziq markazlari farqi (kadr eni ulushi)

NONE, LINE, JUNCTION = 0, 1, 2
# HP60C ("ASJ ZNX_NVT") - chuqurlik kamerasi, uni depth_cam.py o'qiydi
SKIP_DEVICES = ("znx_nvt", "hp60c", "bcm2835", "codec", "isp", "hevc", "rpivid", "pispbe", "rp1-cfe", "unicam")


def _runs(on):
    """Mantiqiy massivdagi ketma-ket True bo'laklari: [(boshi, oxiri), ...]."""
    d = np.diff(np.concatenate(([0], on.astype(np.int8), [0])))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def prepare(img, flip=False):
    """Kadr -> kichraytirilgan, silliqlangan kulrang tasvir (H, W)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    if flip:
        g = cv2.flip(g, 1)
    return cv2.GaussianBlur(g, (5, 5), 0)


def detect(img, prev_x=None, min_contrast=14.0, flip=False):
    """Bitta kadrda chiziqni topadi. Qaytaradi: dict(state, err, xs, contrast, ...)."""
    g = prepare(img, flip)
    y0 = int(H * ROI_TOP)
    # Black-hat: yadrodan tor qora tuzilmalarni ajratadi, sekin o'zgaruvchi fon (pol, soya) yo'qoladi
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_KERNEL, 1)))
    bhy = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, CROSS_KERNEL)))
    peak = float(np.percentile(bh[y0:], 99.5))
    thr = max(min_contrast, 0.45 * peak)
    mask = bh >= thr

    xs = []
    expect = prev_x if prev_x is not None else W / 2.0
    for f0, f1, wgt in BANDS:
        b0, b1 = int(H * f0), int(H * f1)
        frac = mask[b0:b1].mean(axis=0)
        best = None
        for a, b in _runs(frac >= 0.35):
            if b - a < 2 or b - a > MAX_LINE_FRAC * W:
                continue
            cols = np.arange(a, b)
            x = float(np.average(cols, weights=frac[a:b] + 1e-6))
            if best is None or abs(x - expect) < abs(best - expect):
                best = x
        xs.append(best)
        if best is not None:
            expect = best                    # keyingi (uzoqroq) polosa shu atrofda qidiriladi

    # Haqiqiy chiziq uzluksiz: kamida 2 ta qo'shni polosada bir-biriga yaqin joyda ko'rinadi.
    # Yolg'iz polosadagi "chiziq" - pol dog'i yoki soya chegarasi, tashlab yuboriladi.
    keep = [False] * len(xs)
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        if a is not None and b is not None and abs(a - b) <= MAX_JUMP * W:
            keep[i] = keep[i + 1] = True
    xs = [x if k else None for x, k in zip(xs, keep)]

    found = [(x, w) for x, (_, _, w) in zip(xs, BANDS) if x is not None]
    if found:
        err = sum((x - W / 2.0) / (W / 2.0) * w for x, w in found) / sum(w for _, w in found)
        err = max(-1.0, min(1.0, err))
    else:
        err = 0.0

    # Chorraha: yaqin/o'rta qismda kadr eni bo'ylab cho'zilgan qora qator
    peak_y = float(np.percentile(bhy[y0:], 99.5))
    thr_y = max(min_contrast, 0.45 * peak_y)
    rows = (bhy[int(H * 0.6):] >= thr_y).mean(axis=1)
    junction = bool(rows.size and rows.max() >= CROSS_ROW_FRAC)

    state = JUNCTION if junction else (LINE if found else NONE)
    near_x = next((x for x in xs if x is not None), None)
    return {"state": state, "err": round(err, 3), "xs": xs, "x": near_x,
            "contrast": round(peak, 1), "thr": round(thr, 1), "mask": mask, "gray": g}


def overlay(res):
    """Panel uchun tekshiruv rasmi: topilgan chiziq qizil, polosalar va markaz."""
    g, mask = res["gray"], res["mask"]
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    img[mask] = (0, 0, 230)
    y0 = int(H * ROI_TOP)
    cv2.line(img, (0, y0), (W, y0), (90, 90, 90), 1)
    for (f0, f1, _), x in zip(BANDS, res["xs"]):
        b0, b1 = int(H * f0), int(H * f1)
        if x is not None:
            cv2.line(img, (int(x), b0), (int(x), b1 - 1), (0, 255, 0), 2)
    cv2.line(img, (W // 2, H - 8), (W // 2, H), (255, 255, 255), 1)
    col = {NONE: (0, 0, 255), LINE: (0, 255, 0), JUNCTION: (0, 200, 255)}[res["state"]]
    txt = {NONE: "yo'q", LINE: "err %+.2f" % res["err"], JUNCTION: "CHORRAHA"}[res["state"]]
    img = cv2.resize(img, (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    cv2.putText(img, "kontrast %.0f" % res["contrast"], (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    return img


class LineCamera(object):
    """Kamerani o'qiydi, chiziqni aniqlaydi va natijani ESP32 ga yuboradi (alohida oqimda)."""

    def __init__(self, esp, device="auto", flip=False, min_contrast=14.0, fps=15, fallback=None):
        self.esp = esp
        self.fallback = fallback      # () -> VideoCapture'ga o'xshash obyekt: alohida kamera bo'lmasa
        self.device = device
        self.flip = flip
        self.min_contrast = float(min_contrast)
        self.period = 1.0 / max(1, fps)
        self.lock = threading.Lock()
        self.running = False
        self.ok = False
        self.error = None if cv2 is not None else "OpenCV o'rnatilmagan (sudo apt install python3-opencv)"
        self.opened = None
        self.res = None
        self.fps = 0.0
        self._last_view = 0.0
        self._jpg = None

    # ---------------- kamera ----------------
    def _candidates(self):
        if self.device not in ("auto", ""):
            d = str(self.device)
            return [int(d) if d.isdigit() else d]
        if platform.system() != "Linux":
            return []          # Windows/Mac: noutbuk kamerasi robotni boshqarib yubormasin
        out = []
        for i in range(0, 32):
            try:
                with open("/sys/class/video4linux/video%d/name" % i) as f:
                    name = f.read().strip().lower()
            except OSError:
                continue
            # Chuqurlik kamerasi va Pi'ning ichki kodek/ISP qurilmalari chiziq kamerasi emas
            if any(s in name for s in SKIP_DEVICES):
                continue
            out.append(i)
        return out

    def _open(self):
        for dev in self._candidates():
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2) if platform.system() == "Linux" else cv2.VideoCapture(dev)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None and frame.ndim >= 2 and frame.shape[0] >= 60:
                self.opened = dev
                return cap
            cap.release()             # masalan, Pi'ning ichki kodek qurilmalari kadr bermaydi
        cap = self.fallback() if self.fallback and self.device in ("auto", "") else None
        if cap is not None:
            self.opened = "HP60C"
        return cap

    def start(self):
        if cv2 is None or self.device == "off":
            if self.device == "off":
                self.error = "o'chirilgan (--line-cam off)"
            return
        self.running = True
        threading.Thread(target=self._run, name="line-cam", daemon=True).start()

    def stop(self):
        self.running = False

    def _run(self):
        cap, fails, n, t_fps = None, 0, 0, time.time()
        prev_x = None
        while self.running:
            if cap is None:
                cap = self._open()
                if cap is None:
                    with self.lock:
                        self.ok = False
                        if platform.system() != "Linux" and self.device in ("auto", ""):
                            self.error = "kamera ko'rsatilmagan (--line-cam 0)"
                        elif self._candidates():
                            self.error = "USB kamera ochilmadi (band yoki kadr bermayapti)"
                        else:
                            self.error = "USB kamera ulanmagan"
                    time.sleep(2.0)
                    continue
                with self.lock:
                    self.error = None
            t0 = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 15:
                    cap.release()
                    cap, fails = None, 0
                    with self.lock:
                        self.ok, self.error = False, "kamera kadr bermayapti (uzildimi?)"
                continue
            fails = 0
            res = detect(frame, prev_x, self.min_contrast, self.flip)
            prev_x = res["x"] if res["state"] != NONE else None
            self.esp.send("V,%.3f,%d" % (res["err"], res["state"]))
            n += 1
            if time.time() - t_fps >= 1.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()
            jpg = None
            if time.time() - self._last_view < 3.0:      # rasm faqat kimdir panelni ko'rayotganda
                okj, buf = cv2.imencode(".jpg", overlay(res), [cv2.IMWRITE_JPEG_QUALITY, 70])
                jpg = buf.tobytes() if okj else None
            with self.lock:
                self.ok, self.res = True, res
                if jpg is not None:
                    self._jpg = jpg
            time.sleep(max(0.0, self.period - (time.time() - t0)))
        if cap is not None:
            cap.release()

    # ---------------- panel uchun ----------------
    def jpeg(self):
        self._last_view = time.time()
        with self.lock:
            return self._jpg

    def snapshot(self):
        with self.lock:
            r = self.res or {}
            return {
                "ok": self.ok,
                "error": self.error,
                "device": self.opened if self.opened is not None else self.device,
                "state": {NONE: "yo'q", LINE: "chiziq", JUNCTION: "chorraha"}.get(r.get("state"), "--"),
                "err": r.get("err"),
                "contrast": r.get("contrast"),
                "min_contrast": self.min_contrast,
                "flip": self.flip,
                "fps": round(self.fps, 1),
            }
