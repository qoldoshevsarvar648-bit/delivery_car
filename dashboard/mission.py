# -*- coding: utf-8 -*-
"""Yetkazib berish missiyasi: robotni routes.json grafidagi bekatdan bekatga olib boradi.

Ishlash tartibi:
  1. Dashboard'dan: qayerda turibdi (start), qaysi qo'shniga qarab (facing), qayerga (goal).
  2. ESP32 ga "JNC,1" (chorrahada to'xtash) va "GO" yuboriladi.
  3. ESP32 har bir ko'ndalang chiziqda to'xtab "J,<n>" yuboradi -> bu yerda yo'lning keyingi
     tuguni deb hisoblanadi va "TURN,<L|R|S|B>" javob qaytariladi; manzilda "S" (to'xtash).
  4. Kinect AprilTag belgilari tekshiruv uchun: robot chorrahani o'tkazib yuborgan bo'lsa,
     yo'ldagi keyingi belgi ko'ringanda hisob tuzatiladi; yo'lda yo'q belgi - ogohlantirish.
"""
import threading
import time
from urllib.parse import urlencode
import urllib.request

from route import RouteError

IDLE, RUNNING, DONE, FAILED = "idle", "running", "done", "failed"
TURN_UZ = {"L": "chapga", "R": "o'ngga", "S": "to'g'riga", "B": "orqaga", "STOP": "to'xtash"}


class Mission(object):
    def __init__(self, esp, route_map, say_url=None, resync_dist=0.8, go=None):
        self.esp = esp
        # GO LiDAR himoyasi orqali yuborilishi kerak (aks holda proshivka SLOW ni 1.0 ga qaytaradi)
        self.go = go or (lambda: self.esp.send("GO"))
        self.map = route_map
        self.say_url = say_url            # funksiya: () -> "http://pi:8080" (ovozli xabar uchun)
        self.resync_dist = resync_dist
        self.lock = threading.Lock()
        self.state = IDLE
        self.path = []
        self.turns = []
        self.idx = 0
        self.last_j = None
        self.message = "Missiya yo'q"
        self.log = []
        self.started_t = 0.0
        self._warned_tags = set()

    # ------------------------------------------------------------------
    def _add_log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg
        self.log = (self.log + [line])[-30:]
        self.message = msg

    def _say(self, text):
        if not self.say_url:
            return

        def go():
            try:
                urllib.request.urlopen(self.say_url() + "/cmd?" + urlencode({"say": text}), timeout=2).read()
            except Exception:
                pass
        threading.Thread(target=go, daemon=True).start()

    def _name(self, nid):
        return self.map.nodes[nid]["name"]

    # ------------------------------------------------------------------
    def start(self, start, facing, goal):
        path, turns = self.map.plan(start, facing, goal)       # RouteError -> chaqiruvchiga
        if not self.esp.snapshot()["connected"]:
            raise RouteError("ESP32 ulanmagan")
        with self.lock:
            self.path, self.turns = path, turns
            self.idx = 0
            self.last_j = None
            self.state = RUNNING
            self.started_t = time.time()
            self._warned_tags = set()
            self._add_log("Yo'l: " + " > ".join(path) + " | burilishlar: " + ", ".join(turns))
        for cmd in ("JNC,1", "GO"):
            ok, msg = self.go() if cmd == "GO" else self.esp.send(cmd)
            if not ok:
                self._fail("ESP32 ga yuborib bo'lmadi: " + msg)
                raise RouteError(msg)
        self._say("Yo'lga chiqdim. Manzil: " + self._name(goal))
        return self.snapshot()

    def stop(self, reason="Foydalanuvchi to'xtatdi"):
        self.esp.send("S")
        self.esp.send("JNC,0")
        with self.lock:
            if self.state == RUNNING:
                self.state = FAILED
            self._add_log(reason)

    def _fail(self, reason):
        self.esp.send("S")
        self.esp.send("JNC,0")
        with self.lock:
            self.state = FAILED
            self._add_log("XATO: " + reason)
        self._say("To'xtadim. " + reason)

    # ------------------------------------------------------------------
    def on_esp_line(self, line):
        """EspBridge har bir qatorni shu yerga uzatadi (ESP o'qish oqimidan)."""
        with self.lock:
            running = self.state == RUNNING
        if not running:
            return
        if line.startswith("J,"):
            try:
                n = int(line.split(",")[1])
            except (IndexError, ValueError):
                return
            self._on_junction(n)
        elif line.startswith("ERR:TURN_TIMEOUT"):
            self._fail("Burilishda chiziq topilmadi")
        elif line == "OK:STOP":
            with self.lock:
                if self.state == RUNNING:
                    self.state = FAILED
                    self._add_log("ESP32 to'xtatildi (STOP), missiya bekor qilindi")
        elif line.startswith("READY:"):
            self._fail("ESP32 qayta ishga tushdi")

    def _on_junction(self, n):
        with self.lock:
            repeat = (n == self.last_j)
            if not repeat:
                self.last_j = n
                self.idx += 1
            if self.idx >= len(self.path):
                self.state = FAILED
                self._add_log("Yo'l tugagan, lekin yana chorraha keldi - to'xtadim")
                cmd, done_name = "S", None
            else:
                node = self.path[self.idx]
                turn = self.turns[self.idx - 1]
                if turn == "STOP":
                    self.state = DONE
                    self._add_log("Manzilga yetdi: %s (%.0f s)" % (self._name(node), time.time() - self.started_t))
                    cmd, done_name = "S", self._name(node)
                else:
                    if not repeat:
                        self._add_log("%s: %s" % (self._name(node), TURN_UZ[turn]))
                    cmd, done_name = "TURN," + turn, None
        self.esp.send(cmd)
        if cmd == "S":
            self.esp.send("JNC,0")
            if done_name:
                self._say("Yetib keldim: " + done_name)

    def on_markers(self, markers):
        """Kinect /status dagi "markers" ro'yxati (poller har 0.25 s chaqiradi)."""
        with self.lock:
            if self.state != RUNNING:
                return
            for m in markers or []:
                nid = self.map.by_tag.get(int(m.get("id", -1)))
                dist = m.get("dist")
                if dist is None or dist > self.resync_dist or (m.get("age") or 0) > 0.5:
                    continue
                if nid is None or nid not in self.path:
                    key = m.get("id")
                    if key not in self._warned_tags:
                        self._warned_tags.add(key)
                        self._add_log("Ogohlantirish: #%s belgi yo'lda yo'q (%s)" % (key, nid or "noma'lum"))
                    continue
                j = self.path.index(nid)
                if j > self.idx + 1:
                    # Chorraha(lar) sezilmay o'tib ketildi: keyingi J shu tugun bo'lishi uchun
                    self._add_log("Belgi #%s: hisob tuzatildi (%s)" % (m["id"], self._name(nid)))
                    self.idx = j - 1

    # ------------------------------------------------------------------
    def snapshot(self):
        with self.lock:
            nxt = self.path[self.idx + 1] if self.state == RUNNING and self.idx + 1 < len(self.path) else None
            return {
                "state": self.state,
                "path": list(self.path),
                "turns": list(self.turns),
                "idx": self.idx,
                "at": self.path[self.idx] if self.path else None,
                "next": nxt,
                "next_turn": self.turns[self.idx] if nxt else None,
                "message": self.message,
                "log": list(self.log[-10:]),
            }
