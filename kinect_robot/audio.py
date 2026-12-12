# -*- coding: utf-8 -*-
"""Kinect mikrofonlari: ovoz darajasi, ovoz yo'nalishi (4 mikrofon, GCC-PHAT) va baland ovoz hodisalari.

Kinect 1414 da 4 ta mikrofon gorizontal qatorda (chapdan o'ngga, markazdan metrda):
    -0.113, 0.036, 0.076, 0.113
Ovoz bir mikrofonga boshqasidan oldinroq yetib keladi; shu kechikishdan burchak topiladi:
    sin(burchak) = tovush_tezligi * kechikish / masofa
Burchak: 0 = to'g'ri oldinda, musbat = o'ngda, manfiy = chapda (kameraga qarab turgan robot nuqtai nazaridan).
Agar qarsak chapda chalinganda o'ng ko'rsatsa, config.json: "audio_flip": true.
"""
import math
import threading
import time

import numpy as np

RATE = 16000
SOUND = 343.0
MIC_X = np.array([-0.113, 0.036, 0.076, 0.113])
# juda yaqin juftliklar (2-3, 2-4 ... < 5 sm) aniqlik bermaydi - faqat uzun bazalar
PAIRS = [(0, 3), (0, 2), (0, 1), (1, 3)]
INTERP = 8                       # kross-korrelyatsiyani 8 barobar zichlashtirish (subnamuna aniqligi)


def gcc_phat(a, b, max_shift, nfft):
    """a va b orasidagi kechikish (namunada; musbat = b ga avval yetgan) va cho'qqi kuchi."""
    A = np.fft.rfft(a, n=nfft)
    B = np.fft.rfft(b, n=nfft)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    cc = np.fft.irfft(R, n=nfft * INTERP)
    m = int(max_shift * INTERP) + 1
    cc = np.concatenate((cc[-m:], cc[:m + 1]))
    i = int(np.argmax(cc))
    return (i - m) / float(INTERP), float(cc[i]) * INTERP


class AudioAnalyzer(object):
    def __init__(self, cfg=None, log=None):
        cfg = cfg or {}
        self.flip = bool(cfg.get("audio_flip", False))
        self.loud_margin = float(cfg.get("audio_loud_db", 18))     # shovqin sathidan shuncha dB baland = hodisa
        self.min_db = float(cfg.get("audio_min_db", -50))
        self.log = log
        self.lock = threading.Lock()
        self.ok = False                # paketlar kelyaptimi
        self.level_db = -90.0          # oxirgi ~0.25 s o'rtacha
        self.peak_db = -90.0
        self.noise_db = -60.0          # fon shovqini (sekin moslashadi)
        self.mic_db = [-90.0] * 4
        self.direction = None          # daraja, oxirgi aniq ovoz
        self.dir_conf = 0.0
        self.dir_t = 0.0
        self.rate = 0.0                # haqiqatda kelayotgan namuna/s (Pi 3 USB'da ~6000 / 16000)
        self.events = []               # [(vaqt, dB, burchak)] baland ovozlar
        self._n = 0
        self._t = time.time()
        self._last_pkt = 0.0
        self._last_event = 0.0
        self._sq = np.zeros(4)
        self._sq_n = 0

    # libfreenect oqimidan chaqiriladi (har ~16 ms, 256 namuna)
    def feed(self, mics):
        now = time.time()
        x = mics.astype(np.float32) * (1.0 / 2147483648.0)
        x -= x.mean(axis=1, keepdims=True)
        n = x.shape[1]
        sq = (x * x).sum(axis=1)
        db = 10.0 * math.log10(float(sq.mean()) / n + 1e-12)
        with self.lock:
            self._last_pkt = now
            self.ok = True
            self._n += n
            self._sq += sq
            self._sq_n += n
            self.peak_db = max(db, self.peak_db - 0.5)
            # fon shovqini: pastga tez, yuqoriga juda sekin
            if db < self.noise_db:
                self.noise_db = self.noise_db * 0.7 + db * 0.3
            else:
                self.noise_db += min(0.02, (db - self.noise_db) * 0.002)
            if now - self._t >= 0.25:
                dt = now - self._t
                self.rate = self.rate * 0.5 + (self._n / dt) * 0.5 if self.rate else self._n / dt
                m = self._sq / max(1, self._sq_n)
                self.mic_db = [10.0 * math.log10(float(v) + 1e-12) for v in m]
                self.level_db = 10.0 * math.log10(float(m.mean()) + 1e-12)
                self._n, self._sq_n, self._sq, self._t = 0, 0, np.zeros(4), now
            noise = self.noise_db
        if db < max(self.min_db, noise + 8):
            return
        ang, conf = self._doa(x)
        with self.lock:
            if ang is not None:
                self.direction = ang if self.direction is None or now - self.dir_t > 1.0 else \
                    self.direction * 0.5 + ang * 0.5
                self.dir_conf, self.dir_t = conf, now
            if db >= noise + self.loud_margin and now - self._last_event > 1.0:
                self._last_event = now
                self.events = (self.events + [(now, db, ang)])[-20:]
                ev = (db, ang)
            else:
                ev = None
        if ev and self.log:
            self.log("Baland ovoz: %.0f dBFS, %s" % (ev[0], describe(ev[1])))

    def _doa(self, x):
        nfft = 1 << int(math.ceil(math.log2(x.shape[1] * 2)))
        s, w = 0.0, 0.0
        for i, j in PAIRS:
            d = MIC_X[j] - MIC_X[i]
            lag, strength = gcc_phat(x[i], x[j], d / SOUND * RATE + 1, nfft)
            # lag > 0: o'ng mikrofon (j) ovozni oldin eshitdi -> manba o'ngda
            sv = max(-1.0, min(1.0, lag / RATE * SOUND / d))
            wt = d * max(strength, 0.0)
            s += sv * wt
            w += wt
        if w <= 0:
            return None, 0.0
        ang = math.degrees(math.asin(max(-1.0, min(1.0, s / w))))
        if self.flip:
            ang = -ang
        return ang, w / sum(MIC_X[j] - MIC_X[i] for i, j in PAIRS)

    def status(self):
        with self.lock:
            alive = self.ok and time.time() - self._last_pkt < 1.0
            recent = time.time() - self.dir_t < 3.0
            return {
                "ok": alive, "level": self.level_db, "peak": self.peak_db, "noise": self.noise_db,
                "mics": self.mic_db, "rate": self.rate if alive else 0.0,
                "dir": self.direction if recent else None, "dir_age": time.time() - self.dir_t,
                "events": [[round(time.time() - t, 1), round(d, 1), a] for t, d, a in self.events[-5:]],
            }


def describe(ang):
    if ang is None:
        return "yo'nalish noma'lum"
    if abs(ang) < 12:
        return "oldinda"
    return "%s %.0f°" % ("o'ngda" if ang > 0 else "chapda", abs(ang))
