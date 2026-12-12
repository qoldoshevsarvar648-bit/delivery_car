# -*- coding: utf-8 -*-
"""Ovozli xabarlar (o'zbekcha): espeak-ng -> Raspberry Pi 3.5 mm audio chiqishi.

Kinect'da dinamik yo'q - unga faqat eshitish (4 mikrofon) bor. Gapirish uchun Pi'ning
3.5 mm chiqishiga quvvatli (aktiv) kolonka yoki naushnik ulang va:
    sudo apt install espeak-ng
config.json: "speech": true, "speech_voice": "uz", "speech_device": "auto"
"auto": 3.5 mm chiqish (Pi 3/4) -> USB kolonka -> standart qurilma. Pi 5'da 3.5 mm chiqish yo'q:
USB kolonka, HDMI monitor yoki Bluetooth kolonka ishlating.
"""
import os
import queue
import shutil
import subprocess
import threading
import time


class Speaker(object):
    def __init__(self, cfg, log=None):
        self.cfg = cfg
        self.log = log
        self.cmd = shutil.which("espeak-ng") or shutil.which("espeak")
        self.player = shutil.which("aplay")
        self.available = bool(self.cmd)
        self.enabled = bool(cfg.get("speech", True)) and self.available
        self.voice = cfg.get("speech_voice", "uz")
        self.speed = int(cfg.get("speech_speed", 145))
        self.volume = int(cfg.get("speech_volume", 160))       # espeak -a: 0..200
        self.device = cfg.get("speech_device", "auto")
        if self.device == "auto":
            self.device = pick_device()
        self.speaking = False
        self.last = ""
        self.error = None
        self._recent = {}
        self._q = queue.Queue(maxsize=4)
        self._t = threading.Thread(target=self._run, name="speech")
        self._t.daemon = True
        self._t.start()

    def say(self, text, key=None, cooldown=0.0):
        """Navbatga qo'yadi. key + cooldown: bir xil xabarni tez-tez takrorlamaslik uchun."""
        if not self.enabled or not text:
            return False
        now = time.time()
        k = key or text
        if cooldown and now - self._recent.get(k, 0) < cooldown:
            return False
        self._recent[k] = now
        try:
            self._q.put_nowait(text)
        except queue.Full:
            return False
        return True

    def set_enabled(self, on):
        self.enabled = bool(on) and self.available

    def _run(self):
        while True:
            text = self._q.get()
            self.speaking, self.last = True, text
            try:
                args = [self.cmd, "-v", self.voice, "-s", str(self.speed), "-a", str(self.volume)]
                if self.player and self.device:
                    p1 = subprocess.Popen(args + ["--stdout", text], stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL)
                    p2 = subprocess.Popen([self.player, "-q", "-D", self.device], stdin=p1.stdout,
                                          stderr=subprocess.PIPE)
                    p1.stdout.close()
                    _, err = p2.communicate(timeout=30)
                    p1.wait(5)
                    if p2.returncode != 0:
                        # qurilma topilmasa - standart chiqishga
                        self.error = (err or b"").decode("utf-8", "replace").strip()[:200]
                        subprocess.run(args + [text], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=30)
                    else:
                        self.error = None
                else:
                    subprocess.run(args + [text], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=30)
            except Exception as e:                    # noqa
                self.error = str(e)
            finally:
                self.speaking = False

    def status(self):
        return {"available": self.available, "enabled": self.enabled, "speaking": self.speaking,
                "last": self.last, "voice": self.voice, "error": self.error, "device": self.device,
                "engine": (self.cmd or "").rsplit("/", 1)[-1] or None}


def pick_device():
    """ALSA qurilmasini tanlash: 3.5 mm (Headphones) -> USB audio -> HDMI -> standart."""
    try:
        with open("/proc/asound/cards") as f:
            txt = f.read()
    except OSError:
        return None
    ids = []
    for line in txt.splitlines():
        p = line.split()
        if len(p) > 1 and p[0].isdigit() and p[1].startswith("["):
            ids.append((p[1].strip("[]:").strip(), line))
    for want in ("Headphones", "USB", "vc4hdmi0", "vc4hdmi"):
        for cid, line in ids:
            if cid.startswith(want) or (want == "USB" and "USB" in line):
                return "plughw:CARD=%s,DEV=0" % cid
    return "default" if ids else None


def announcement(reason, mode):
    """Boshqaruvchi sababidan qisqa ovozli xabar: (kalit, matn, takrorlash_oralig'i) yoki None."""
    r = reason or ""
    if r.startswith("FAVQULODDA"):
        return "estop", "Favqulodda to'xtash", 0
    if r.startswith("Kinect ulanmagan"):
        return "kinect", "Kinect uzildi. To'xtadim", 15
    if r.startswith("Robot qiyshaydi"):
        return "tip", "Robot qiyshaydi. To'xtadim", 10
    if mode != "auto":
        return None
    if r.startswith("Oldinda chuqurlik"):
        return "cliff", "Ehtiyot bo'ling, oldinda chuqurlik. Orqaga qaytaman", 8
    if r.startswith("Oldinda") and "kutyapti" in r:
        name = r[len("Oldinda "):].split(" (")[0]
        return "living", "Oldinda %s. Kutyapman" % name, 10
    if r.startswith("Hamma tomon"):
        return "boxed", "Hamma tomon to'siq. Orqaga yuraman", 8
    if r.startswith("To'siq") and "burilyapti" in r:
        side = "o'ngga" if "o'ngga" in r else "chapga"
        return "obst", "To'siq. %s buraman" % side.capitalize(), 6
    return None
