# -*- coding: utf-8 -*-
"""Motor kalibrovkasi: motorlarga ma'lum PWM ni ma'lum vaqt berib, yurilgan masofani o'lchash.

Ish tartibi:
  1. run(chap, o'ng, soniya) - robot shuncha vaqt yuradi va to'xtaydi (ESP32 ga M,l,r takror yuboriladi).
  2. Foydalanuvchi lenta bilan o'lchaydi va record(qiymat) - sm (to'g'ri yurish) yoki gradus (joyida burilish).
  3. Bir xil PWM juftligi uchun bir nechta yurish: qiymat = tezlik * vaqt + siljish (eng kichik kvadratlar).
     Siljish - tezlanish/to'xtash paytidagi yo'qotish; 2 ta har xil vaqtli yurish bo'lsa aniqlanadi.
  4. go(kalit, qiymat) - kerakli masofa/burchak uchun vaqtni hisoblab, o'sha PWM bilan yuradi.
Natijalar calib.json ga yoziladi (Pi qayta yonganda ham saqlanadi).
"""
import json
import os
import threading
import time

MAX_SECONDS = 15.0
PERIOD = 0.05            # ESP32 qo'lda rejim watchdog'i 500 ms - har 50 ms da takrorlaymiz

DIRS = {
    "oldinga": ("sm", "Oldinga"),
    "orqaga": ("sm", "Orqaga"),
    "chapga": ("gradus", "Joyida chapga"),
    "o'ngga": ("gradus", "Joyida o'ngga"),
}


def direction(left, right):
    if left > 0 and right > 0:
        return "oldinga"
    if left < 0 and right < 0:
        return "orqaga"
    if left < 0 < right:
        return "chapga"
    if left > 0 > right:
        return "o'ngga"
    return None


def fit(points):
    """[(soniya, qiymat), ...] -> (tezlik birlik/s, siljish). 1 nuqta bo'lsa siljish 0."""
    pts = [(t, v) for t, v in points if t > 0]
    if not pts:
        return None
    if len(pts) == 1 or max(t for t, _ in pts) - min(t for t, _ in pts) < 0.2:
        speed = sum(v for _, v in pts) / sum(t for t, _ in pts)
        return speed, 0.0
    n = float(len(pts))
    mt = sum(t for t, _ in pts) / n
    mv = sum(v for _, v in pts) / n
    sxx = sum((t - mt) ** 2 for t, _ in pts)
    speed = sum((t - mt) * (v - mv) for t, v in pts) / sxx
    return speed, mv - speed * mt


class Calibrator(object):
    def __init__(self, esp, path):
        self.esp = esp
        self.path = path
        self.lock = threading.Lock()
        self.runs = []                 # {"id","left","right","dir","seconds","measured","blocked","ts"}
        self.active = None             # hozirgi yurish
        self._stop = threading.Event()
        self._next_id = 1
        self.error = None
        self._load()

    # ---------------- saqlash ----------------
    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.runs = [r for r in data.get("runs", []) if isinstance(r, dict)]
            self._next_id = max([r.get("id", 0) for r in self.runs] + [0]) + 1
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            self.error = "calib.json o'qilmadi: %s" % e

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"runs": self.runs}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    # ---------------- yurish ----------------
    def run(self, left, right, seconds, target=None):
        left, right = int(left), int(right)
        seconds = float(seconds)
        if not (-255 <= left <= 255 and -255 <= right <= 255):
            raise ValueError("PWM -255..255 oralig'ida bo'lsin")
        d = direction(left, right)
        if d is None:
            raise ValueError("Ikkala motor ham yurishi kerak (0 bo'lmasin)")
        if not (0.1 <= seconds <= MAX_SECONDS):
            raise ValueError("Vaqt 0.1 .. %.0f soniya bo'lsin" % MAX_SECONDS)
        if not self.esp.connected:
            raise ValueError("ESP32 ulanmagan")
        with self.lock:
            if self.active is not None:
                raise ValueError("Kalibrovka yurishi davom etyapti")
            run = {"id": self._next_id, "left": left, "right": right, "dir": d,
                   "planned": round(seconds, 3), "seconds": None, "measured": None,
                   "blocked": False, "aborted": False, "target": target, "ts": time.time()}
            self._next_id += 1
            self.active = run
            self._stop.clear()
        threading.Thread(target=self._drive, args=(run,), name="calib-run", daemon=True).start()
        return dict(run)

    def _drive(self, run):
        cmd = "M,%d,%d" % (run["left"], run["right"])
        t0 = time.monotonic()
        end = t0 + run["planned"]
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= end:
                    break
                sent = self.esp._filtered(cmd)      # LiDAR himoyasi: to'siq bo'lsa M,0,0
                if sent != cmd:
                    run["blocked"] = True
                self.esp.send(sent)
                self._stop.wait(min(PERIOD, end - now))
        finally:
            self.esp.send("S")
            run["seconds"] = round(time.monotonic() - t0, 3)
            run["aborted"] = self._stop.is_set()
            with self.lock:
                self.active = None
                if not run["aborted"]:
                    self.runs.append(run)
                    self.runs = self.runs[-200:]
                    try:
                        self._save()
                    except OSError as e:
                        self.error = "calib.json yozilmadi: %s" % e

    def abort(self):
        with self.lock:
            busy = self.active is not None
        if busy:
            self._stop.set()
        return busy

    # ---------------- o'lchov ----------------
    def record(self, measured, run_id=None):
        measured = float(measured)
        with self.lock:
            run = None
            if run_id is not None:
                run = next((r for r in self.runs if r["id"] == int(run_id)), None)
            elif self.runs:
                run = self.runs[-1]
            if run is None:
                raise ValueError("Yurish topilmadi")
            run["measured"] = measured
            self._save()
            return dict(run)

    def delete(self, run_id):
        with self.lock:
            n = len(self.runs)
            self.runs = [r for r in self.runs if r["id"] != int(run_id)]
            if len(self.runs) == n:
                raise ValueError("Yurish topilmadi")
            self._save()

    # ---------------- hisob ----------------
    def fits(self):
        groups = {}
        for r in self.runs:
            if r.get("measured") is None or r.get("blocked") or not r.get("seconds"):
                continue
            key = "%s|%d|%d" % (r["dir"], r["left"], r["right"])
            groups.setdefault(key, []).append((r["seconds"], abs(r["measured"])))
        out = []
        for key, pts in sorted(groups.items()):
            d, l, rr = key.split("|")
            f = fit(pts)
            if f is None or f[0] <= 0:
                continue
            unit, label = DIRS[d]
            out.append({"key": key, "dir": d, "label": label, "unit": unit, "left": int(l), "right": int(rr),
                        "speed": round(f[0], 3), "offset": round(f[1], 2), "n": len(pts)})
        return out

    def go(self, key, value):
        value = abs(float(value))
        f = next((x for x in self.fits() if x["key"] == key), None)
        if f is None:
            raise ValueError("Bu PWM uchun o'lchangan kalibrovka yo'q")
        seconds = (value - f["offset"]) / f["speed"]
        if seconds < 0.1:
            raise ValueError("Juda kichik qiymat (%.1f %s): vaqt 0.1 s dan kam chiqdi" % (value, f["unit"]))
        if seconds > MAX_SECONDS:
            raise ValueError("Juda katta qiymat: %.1f s kerak, ko'pi bilan %.0f s" % (seconds, MAX_SECONDS))
        return self.run(f["left"], f["right"], seconds, target={"value": value, "unit": f["unit"]})

    def snapshot(self):
        with self.lock:
            a = self.active
            active = None
            if a is not None:
                active = {"id": a["id"], "dir": a["dir"], "planned": a["planned"],
                          "elapsed": round(time.time() - a["ts"], 2), "target": a.get("target")}
            runs = [dict(r) for r in self.runs[-12:]][::-1]
        return {"active": active, "runs": runs, "fits": self.fits(), "error": self.error,
                "max_seconds": MAX_SECONDS}
