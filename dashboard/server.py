# -*- coding: utf-8 -*-
"""Unified Robot Dashboard Server (Kinect + ESP32 Line Follower).

Runs on either:
  - Raspberry Pi: python3 server.py --port 8090
    (talks to local kinect-robot.service on 127.0.0.1:8080 and ESP32 on /dev/ttyUSB0)
  - Windows PC:   python server.py --port 8090 --pi-host <PI_IP>
"""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import platform
import re
import signal
import sys
import threading
import time
from urllib.parse import parse_qs, urlencode, urlparse
import urllib.request

try:
    import serial
except ImportError:
    serial = None

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(HERE, "index.html")
ROUTES_PATH = os.path.join(HERE, "routes.json")
sys.path.insert(0, HERE)

from route import RouteError, RouteMap   # noqa: E402
from mission import Mission              # noqa: E402

SENS_RE = re.compile(
    r"SENS:([01]{8})\s+CNT:(\d+)\s+ERR:([+-]?\d+(?:\.\d+)?)\s+L:(-?\d+)\s+R:(-?\d+)\s+MODE:(\w+)"
    r"(?:\s+JN:(\d+))?(?:\s+YAW:([+-]?\d+(?:\.\d+)?))?(?:\s+POL:([01]))?(?:\s+SRC:(CAM|IR))?"
)

LINE_CAM_IMPORT_ERROR = None
try:                                     # Pi'da: sudo apt install python3-opencv
    from line_cam import LineCamera
except ImportError as _e:                # noqa - kamera kutubxonasi bo'lmasa panel ishlayveradi
    LineCamera = None
    LINE_CAM_IMPORT_ERROR = "OpenCV/numpy o'rnatilmagan (sudo apt install python3-opencv): %s" % _e


# Himoya SLOW yuboradigan rejimlar: chiziq kuzatish va chorrahadan o'tish/burilish
ACTIVE_MODES = ("LINE", "JUNCTION")


# ESP32 xabarlari uchun o'zbekcha tushuntirish (panel logida)
LINE_HINTS = {
    "ERR:ALL_LINE": "Hamma datchik 1.5 s dan ko'p qora ko'rdi - robot to'xtatildi. Oq pol ham chiziq "
                    "deb o'qilyapti: POL teskari bo'lishi mumkin (POL AUTO tugmasini sinang).",
    "ERR:POL_AUTO": "POL AUTO: chiziqni D4/D5 ostiga qo'ying, qolgan datchiklar oq polda tursin.",
    "READY:ESP32_LINE8": "ESP32 qayta ishga tushdi. Motor yurganda bo'lsa - quvvat (batareya/GND) "
                         "tushib ketyapti.",
    "ERR:NO_CAM": "GO bajarilmadi: chiziq kamerasidan ma'lumot kelmayapti. USB kamera ulanganini va "
                  "panelda 'Chiziq kamerasi' tasviri borligini tekshiring.",
    "ERR:CAM_LOST": "Chiziq kamerasi 0.4 s dan ko'p jim qoldi - robot xavfsizlik uchun to'xtatildi.",
}


class EspBridge:
    """Thread-safe background serial bridge to esp32_line_follower.ino."""

    DRIVE_PERIOD = 0.1
    DRIVE_LEASE = 0.7

    def __init__(self, port, baud=115200):
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.port = port or ""
        self.baud = int(baud)
        self.ser = None
        self.running = False
        self._thread = None

        self.connected = False
        self.error = None if serial is not None else "pyserial o'rnatilmagan"
        self.bits = "00000000"
        self.cnt = 0
        self.err = 0.0
        self.left = 0
        self.right = 0
        self.mode = "STOP"
        self.pol = 1
        self.src = None              # "CAM" yoki "IR" - chiziqni nima aniqlayapti (ESP32 aytadi)
        self.speed_scale = 1.0
        self.last_rx = 0.0
        self.log = []
        self.junctions = 0
        self.yaw = None
        self.listeners = []          # har bir qabul qilingan qator shu funksiyalarga uzatiladi

        # Qo'lda haydash: brauzer buyrug'i kechiksa ham ESP32 ga M,... bir tekis boradi
        self.drive_lock = threading.Lock()
        self.drive = None              # (id, "M,l,r", amal qilish muddati)
        self.drive_filter = None       # cmd -> True bo'lsa (to'siq) M,0,0 yuboriladi
        self._ended_drives = deque(maxlen=16)

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, name="esp-bridge", daemon=True)
        self._thread.start()
        threading.Thread(target=self._drive_loop, name="esp-drive", daemon=True).start()

    def stop(self):
        self.running = False
        self.end_drive()
        try:
            self.send("S")
        except Exception:
            pass
        with self.write_lock:
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
        if self._thread:
            self._thread.join(2.0)

    def set_port(self, new_port):
        new_port = (new_port or "").strip()
        with self.lock:
            if new_port == self.port:
                return
            self.port = new_port
            self.error = None
        with self.write_lock:
            if self.ser is not None:
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
        with self.lock:
            self.connected = False

    def set_drive(self, drive_id, cmd):
        """Bosib turilgan tugma: buyruq DRIVE_LEASE soniya amal qiladi va DRIVE_PERIOD da takrorlanadi."""
        with self.drive_lock:
            if drive_id in self._ended_drives:
                return True, "Eskirgan buyruq"     # STOP dan keyin yetib kelgan kechikkan M,...
            if self.drive is not None and self.drive[0] != drive_id:
                self._ended_drives.append(self.drive[0])   # yangi tugma eskisini bekor qiladi
            first = self.drive is None or self.drive[1] != cmd
            self.drive = (drive_id, cmd, time.monotonic() + self.DRIVE_LEASE)
            return self.send(self._filtered(cmd)) if first else (self.connected, "OK" if self.connected else "ESP32 ulanmagan")

    def end_drive(self, drive_id=None):
        with self.drive_lock:
            if drive_id:
                self._ended_drives.append(drive_id)
            if self.drive is not None:
                self._ended_drives.append(self.drive[0])
            self.drive = None

    def _drive_loop(self):
        while self.running:
            time.sleep(self.DRIVE_PERIOD)
            with self.drive_lock:
                if self.drive is None:
                    continue
                if time.monotonic() > self.drive[2]:
                    self.drive = None              # brauzer bilan aloqa uzildi
                    self.send("S")
                else:
                    self.send(self._filtered(self.drive[1]))

    def _filtered(self, cmd):
        try:
            if self.drive_filter is not None and self.drive_filter(cmd):
                return "M,0,0"
        except Exception:                   # noqa - filtr xatosi haydashni to'xtatmasin
            pass
        return cmd

    def _add_log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg
        with self.lock:
            self.log = (self.log + [line])[-40:]

    def send(self, cmd):
        cmd = (cmd or "").strip()
        if not cmd:
            return False, "Bo'sh buyruq"
        with self.write_lock:
            if self.ser is None or not self.ser.is_open:
                return False, "ESP32 ulanmagan"
            try:
                self.ser.write((cmd + "\n").encode("ascii"))
                self.ser.flush()
            except Exception as e:
                return False, str(e)
        if not cmd.startswith(("M,", "SLOW,", "V,")):          # tez-tez takrorlanadiganlar logga yozilmaydi
            self._add_log("ESP <- " + cmd)
        return True, "OK"

    def _parse_line(self, line):
        m = SENS_RE.search(line)
        if m:
            with self.lock:
                self.bits = m.group(1)
                self.cnt = int(m.group(2))
                self.err = float(m.group(3))
                self.left = int(m.group(4))
                self.right = int(m.group(5))
                self.mode = m.group(6)
                if m.group(7) is not None:
                    self.junctions = int(m.group(7))
                if m.group(8) is not None:
                    self.yaw = float(m.group(8))
                if m.group(9) is not None:
                    self.pol = int(m.group(9))
                if m.group(10) is not None:
                    self.src = m.group(10)
                self.last_rx = time.time()
            return
        for fn in list(self.listeners):
            try:
                fn(line)
            except Exception as e:          # noqa - tinglovchi xatosi ko'prikni to'xtatmasin
                self._add_log("Tinglovchi xatosi: %s" % e)
        with self.lock:
            self.last_rx = time.time()
            if line.startswith("OK:POL="):
                self.pol = int(line.split("=", 1)[1])
            elif line.startswith("READY:"):
                # ESP32 qayta yondi (ko'pincha motor yurganda quvvat tushib ketadi):
                # telemetriya o'chib qoladi - D1..D8 panelda "qotib" qolmasin
                self.mode, self.left, self.right = "STOP", 0, 0
                pm = re.search(r"POL:([01])", line)
                if pm:
                    self.pol = int(pm.group(1))
                sm = re.search(r"SRC:(CAM|IR)", line)
                self.src = sm.group(1) if sm else "IR"      # eski proshivka - faqat IR datchik
                threading.Thread(target=self._after_reset, daemon=True).start()
            elif line in ("ERR:ALL_LINE", "ERR:CAM_LOST"):
                self.mode = "STOP"
            elif line.startswith("OK:SRC="):
                self.src = line.split("=", 1)[1]
            elif line.startswith("OK:SLOW="):
                self.speed_scale = float(line.split("=", 1)[1])
            elif line == "OK:LINE":
                self.mode = "LINE"
                self.speed_scale = 1.0
            elif line == "OK:STOP":
                self.mode = "STOP"
                self.left = 0
                self.right = 0
        if line not in ("PONG", "OK:MON=1"):
            self._add_log("ESP -> " + line)
        key = re.match(r"[A-Z]+:[A-Z0-9_]+", line)
        hint = LINE_HINTS.get(key.group(0)) if key else None
        if hint:
            self._add_log(hint)

    def _after_reset(self):
        self.send("MON,1")

    def _run(self):
        while self.running:
            with self.lock:
                port = self.port
            if not port:
                with self.lock:
                    self.connected = False
                    self.error = "Serial port kiritilmagan"
                time.sleep(0.6)
                continue
            if serial is None:
                with self.lock:
                    self.connected = False
                    self.error = "pyserial o'rnatilmagan"
                time.sleep(1.5)
                continue

            ser = None
            try:
                # exclusive: portni kinect-robot ham ochsa, ikkisi bir-birining buyrug'ini buzadi
                ser = serial.Serial(port, self.baud, timeout=0.2, write_timeout=0.5, exclusive=True)
                time.sleep(1.6)
                ser.reset_input_buffer()
                with self.write_lock:
                    self.ser = ser
                with self.lock:
                    self.connected = True
                    self.error = None
                self._add_log(f"ESP32 ulandi ({port})")
                self.send("MON,1")
                self.send("READ")

                buf = b""
                while self.running:
                    with self.lock:
                        if self.port != port:
                            break
                    chunk = ser.read(ser.in_waiting or 1)
                    if not chunk:
                        continue
                    buf += chunk
                    while b"\n" in buf:
                        raw, buf = buf.split(b"\n", 1)
                        text = raw.decode("utf-8", "replace").strip()
                        if text:
                            self._parse_line(text)
            except Exception as e:
                with self.lock:
                    self.connected = False
                    self.error = str(e)
                time.sleep(1.5)
            finally:
                with self.write_lock:
                    if self.ser is ser:
                        self.ser = None
                if ser is not None:
                    try:
                        ser.close()
                    except Exception:
                        pass

    def snapshot(self):
        with self.lock:
            return {
                "connected": self.connected,
                "port": self.port,
                "bits": self.bits,
                "cnt": self.cnt,
                "err": self.err,
                "left": self.left,
                "right": self.right,
                "mode": self.mode,
                "pol": self.pol,
                "src": self.src,
                "speed_scale": self.speed_scale,
                "junctions": self.junctions,
                "yaw": self.yaw,
                "age": round(time.time() - self.last_rx, 2) if self.last_rx else None,
                "error": self.error,
                "log": list(self.log[-15:]),
            }


class LidarGuard:
    """LiDAR masofasi -> tezlik koeffitsiyenti (0 / 0.5 / 1), yur-to'xta tebranishisiz.

    - 3 kadr medianasi: bitta shovqinli kadr robotni to'xtatmaydi;
    - gisterezis: to'xtash darhol, qayta yurish esa yo'l chegaradan HYST metr ortiq
      ochilib, RELEASE_S soniya shunday tursa;
    - Kinect ~0.8 m dan yaqinni ko'rmaydi: yaqinlashgan to'siq kadrdan "yo'qolsa",
      bu yo'l ochildi degani emas (blind ulushi bo'yicha aniqlanadi).
    """

    HYST = 0.20
    RELEASE_S = 0.6
    FAR = 99.0

    def __init__(self):
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=3)
        self.scale = 1.0
        self.reason = "Tayyor"
        self.last_seq = None
        self._up_since = None
        self._near_t = -1e9
        self._base_blind = 0.40

    @staticmethod
    def _living(st):
        best = None
        for d in st.get("objects") or []:
            if d.get("group") not in ("tirik", "living"):
                continue
            ld = d.get("fwd") if d.get("fwd") is not None else d.get("dist")
            if ld is None or ld <= 0 or (d.get("x") is not None and abs(float(d["x"])) > 0.45):
                continue
            if best is None or float(ld) < best[1]:
                best = (d.get("uz") or d.get("name") or "odam", float(ld))
        return best

    def _level(self, front, cliff, living, hidden, stop_d, slow_d, margin):
        # max_range (4 m) dan oshib ketmasin, aks holda cheklov hech qachon bo'shamaydi
        def lim(v):
            return min(v + margin, 3.9)

        if front < lim(stop_d) or cliff < lim(stop_d + 0.15):
            return 0.0, f"TO'SIQ/CHUQURLIK ({min(front, cliff):.2f} m) — to'xtatildi"
        if hidden:
            return 0.0, "To'siq juda yaqin (Kinect ko'rmaydigan zona) — to'xtatildi"
        if living < lim(1.2):
            return 0.0, f"Oldinda {self.living_name} ({living:.2f} m) — kutyapti"
        if front < lim(slow_d):
            return 0.5, f"Oldinda to'siq ({front:.2f} m) — sekinlashdi"
        if living < lim(2.2):
            return 0.5, f"Oldinda {self.living_name} ({living:.2f} m) — sekinlashdi"
        return 1.0, f"Yo'l ochiq ({front:.2f} m)"

    living_name = "odam"

    def update(self, st, stop_d, slow_d, now):
        seq = st.get("seq")
        if seq is not None:
            if seq < 0 or seq == self.last_seq:     # yangi chuqurlik kadri yo'q
                return self.scale
            self.last_seq = seq

        def num(key, default):
            v = st.get(key)
            return default if v is None else float(v)

        liv = self._living(st)
        if liv:
            self.living_name = liv[0]
        self.hist.append((num("front", 4.0), num("cliff", 4.0), liv[1] if liv else self.FAR, num("blind", 0.0)))
        mid = (len(self.hist) - 1) // 2
        front, cliff, living, blind = [sorted(v)[mid] for v in zip(*self.hist)]

        if front < slow_d:
            self._near_t = now
        elif self.scale >= 1.0 and now - self._near_t > 2.0 and blind < 0.7:
            self._base_blind += 0.05 * (blind - self._base_blind)
        recently_near = self.scale < 1.0 or now - self._near_t < 2.0
        hidden = blind >= 0.85 or (recently_near and blind > max(0.70, self._base_blind + 0.10))

        args = (front, cliff, living, hidden, stop_d, slow_d)
        level, reason = self._level(*args, 0.0)
        if level < self.scale:
            self.scale, self.reason, self._up_since = level, reason, None
            return self.scale
        up, up_reason = self._level(*args, self.HYST)
        if up > self.scale:
            if self._up_since is None:
                self._up_since = now
            if now - self._up_since >= self.RELEASE_S:
                self.scale, self.reason, self._up_since = up, up_reason, None
            else:
                self.reason = "Yo'l bo'shayapti — tasdiqlanmoqda"
        else:
            self._up_since = None
            self.reason = reason if level == self.scale else up_reason
        return self.scale


class KinectPoller:
    """Polls KinectRobotPi /status and optionally guards ESP32 line mode."""

    def __init__(self, pi_host, pi_port, esp):
        self.lock = threading.Lock()
        self.pi_host = pi_host
        self.pi_port = int(pi_port)
        self.esp = esp
        self.running = False
        self._thread = None

        self.ok = False
        self.error = "Ulanmoqda..."
        self.status = {}
        self.last_ok_t = 0.0

        self.guard_enabled = True
        self.stop_dist = 0.85
        self.slow_dist = 1.50
        self.guard_scale = 1.0
        self.guard_reason = "Tayyor"
        self.guard = LidarGuard()
        self.user_scale = 1.0         # SEKIN 50% / TO'LIQ 100% tugmalari
        self._sync_lock = threading.RLock()
        self._last_sent_scale = None
        self._last_sent_t = 0.0
        self.auto_rgb = True
        self._last_rgb_req = 0.0
        self.mission = None          # main() da o'rnatiladi

    def base_url(self):
        with self.lock:
            return f"http://{self.pi_host}:{self.pi_port}"

    def configure(self, data):
        with self.lock:
            if "pi_host" in data and str(data["pi_host"]).strip():
                self.pi_host = str(data["pi_host"]).strip()
            if "pi_port" in data:
                self.pi_port = max(1, min(65535, int(data["pi_port"])))
            if "guard_enabled" in data:
                self.guard_enabled = bool(data["guard_enabled"])
            if "stop_dist" in data:
                self.stop_dist = max(0.3, min(3.0, float(data["stop_dist"])))
            if "slow_dist" in data:
                self.slow_dist = max(self.stop_dist + 0.1, min(4.0, float(data["slow_dist"])))
        self.sync_speed()

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, name="kinect-poller", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(2.0)

    def command(self, cmd):
        """Foydalanuvchi buyrug'i. Tezlikka oid buyruqlar LiDAR himoyasi bilan birlashtiriladi,
        shunda GO yoki SLOW himoyaning to'xtatishini bekor qilib yubormaydi."""
        cmd = (cmd or "").strip()
        with self._sync_lock:
            if cmd in ("GO", "LINE"):
                if time.time() - self.last_ok_t > 2.0:
                    self.guard.reset()          # Kinect yo'q: eski masofa bo'yicha bloklamaymiz
                self.user_scale = 1.0
                # Proshivka GO da tezlikni 1.0 ga qaytaradi - cheklovni shu zahoti birga yuboramiz
                scale = self._target_scale()
                res = self.esp.send("GO\nSLOW,%.2f" % scale)
                if res[0]:
                    self._last_sent_scale, self._last_sent_t = scale, time.time()
                return res
            if cmd.startswith("SLOW,"):
                try:
                    self.user_scale = max(0.0, min(1.0, float(cmd[5:])))
                except ValueError:
                    return False, "Noto'g'ri SLOW qiymati"
                scale = self._target_scale()
                res = self.esp.send("SLOW,%.2f" % scale)
                if res[0]:
                    self._last_sent_scale, self._last_sent_t = scale, time.time()
                return res
        return self.esp.send(cmd)

    def _target_scale(self):
        return min(self.user_scale, self.guard.scale if self.guard_enabled else 1.0)

    def sync_speed(self):
        """Yagona joy: foydalanuvchi tezligi va himoyadan eng kichigini ESP32 ga yuboradi."""
        with self._sync_lock:
            esp_snap = self.esp.snapshot()
            if not esp_snap["connected"] or esp_snap["mode"] not in ACTIVE_MODES:
                self._last_sent_scale = None
                return
            scale = self._target_scale()
            now = time.time()
            if self._last_sent_scale != scale or (scale < 1.0 and now - self._last_sent_t > 1.0):
                ok, _ = self.esp.send("SLOW,%.2f" % scale)
                if ok:
                    self._last_sent_scale, self._last_sent_t = scale, now

    def manual_block(self, cmd):
        """Qo'lda haydashda oldinga yurishni to'siq yaqin bo'lsa taqiqlaydi.
        Orqaga yurish va joyida burilishga ruxsat (to'siqdan chiqib ketish uchun).
        Bitta kadrga emas, LidarGuard qaroriga qaraydi (median + gisterezis) - tebranmaydi."""
        m = re.match(r"^[Mm][, ]\s*(-?\d+)\s*[, ]\s*(-?\d+)\s*$", cmd)
        if not m:
            return None
        l, r = int(m.group(1)), int(m.group(2))
        if l <= 0 or r <= 0:
            return None
        with self.lock:
            if not self.guard_enabled or not self.ok:
                return None
        if self.guard.scale > 0.0:
            return None
        return (f"{self.guard.reason}. Oldinga yurish bloklandi - "
                f"orqaga (S) yoki burilish (A/D) mumkin.")

    def _update_guard(self, st):
        with self.lock:
            enabled, stop_d, slow_d = self.guard_enabled, self.stop_dist, self.slow_dist
        if st:
            with self._sync_lock:
                self.guard.update(st, stop_d, slow_d, time.time())
        self.sync_speed()

        esp_snap = self.esp.snapshot()
        shown = 1.0
        if not enabled:
            reason = "Himoya o'chirilgan"
        elif not esp_snap["connected"]:
            reason = "Kinect yoki ESP32 kutilmoqda"
        elif esp_snap["mode"] not in ACTIVE_MODES:
            reason = f"Kutishda ({esp_snap['mode']})"
        else:
            shown = self.guard.scale
            reason = self.guard.reason if st else "Kinect javob bermayapti - oxirgi holat saqlanyapti"
        with self.lock:
            self.guard_scale = shown
            self.guard_reason = reason

    def _run(self):
        while self.running:
            url = self.base_url() + "/status"
            st = None
            try:
                with urllib.request.urlopen(url, timeout=1.2) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                with self.lock:
                    self.ok = True
                    self.error = None
                    self.status = st
                    self.last_ok_t = time.time()
                if self.auto_rgb and st.get("video") == "off" and (time.time() - self._last_rgb_req) > 5.0:
                    self._last_rgb_req = time.time()
                    try:
                        urllib.request.urlopen(self.base_url() + "/cmd?video=rgb", timeout=1.2).read()
                    except Exception:
                        pass
            except Exception as e:
                with self.lock:
                    self.ok = False
                    self.error = str(e)
            self._update_guard(st)
            if self.mission is not None and st:
                try:
                    self.mission.on_markers(st.get("markers", []))
                except Exception:
                    pass
            time.sleep(0.12)

    def snapshot(self):
        with self.lock:
            st = self.status
            return {
                "kinect": {
                    "ok": self.ok,
                    "pi_host": self.pi_host,
                    "pi_port": self.pi_port,
                    "error": self.error,
                    "sensor": st.get("sensor", "Ulanmagan"),
                    "front": st.get("front"),
                    "cliff": st.get("cliff"),
                    "blind": st.get("blind"),
                    "pitch": st.get("pitch"),
                    "roll": st.get("roll"),
                    "tilt": st.get("tilt"),
                    "auto_tilt": st.get("auto_tilt"),
                    "video": st.get("video"),
                    "fps": st.get("fps"),
                    "sectors": st.get("sectors", []),
                    "objects": st.get("objects", []),
                    "yolo": st.get("yolo", {}),
                    "speech": st.get("speech", {}),
                    "sensors": st.get("sensors", []),
                    "mode": st.get("mode"),
                    "markers": st.get("markers", []),
                    "markers_status": st.get("markers_status", {}),
                },
                "guard": {
                    "enabled": self.guard_enabled,
                    "stop_dist": self.stop_dist,
                    "slow_dist": self.slow_dist,
                    "scale": self.guard_scale,
                    "reason": self.guard_reason,
                },
                "config": {
                    "pi_host": self.pi_host,
                    "pi_port": self.pi_port,
                    "serial_port": self.esp.port,
                    "guard_enabled": self.guard_enabled,
                    "stop_dist": self.stop_dist,
                    "slow_dist": self.slow_dist,
                },
            }


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(poller, esp, linecam=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_bytes(self, code, data, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, body, "application/json; charset=utf-8")

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 65536))
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                with open(INDEX_PATH, "rb") as f:
                    self._send_bytes(200, f.read(), "text/html; charset=utf-8")
                return

            if u.path == "/api/state":
                snap = poller.snapshot()
                snap["esp"] = esp.snapshot()
                snap["mission"] = poller.mission.snapshot() if poller.mission else None
                snap["line_cam"] = (linecam.snapshot() if linecam is not None
                                    else {"ok": False, "error": LINE_CAM_IMPORT_ERROR})
                snap["ts"] = time.time()
                self._send_json(200, snap)
                return

            if u.path == "/api/route":
                m = poller.mission
                self._send_json(200, {"ok": m is not None, "map": m.map.as_dict() if m else None,
                                      "error": None if m else "routes.json yuklanmagan"})
                return

            if u.path == "/api/linecam.jpg":
                data = linecam.jpeg() if linecam is not None else None
                if data:
                    self._send_bytes(200, data, "image/jpeg")
                else:                                   # birinchi so'rov rasmni yoqadi, keyingisida keladi
                    self._send_json(503, {"ok": False, "error": "kadr yo'q"})
                return

            if u.path == "/api/kinect/frame.jpg":
                view = parse_qs(u.query).get("v", ["camera"])[0]
                if view not in ("camera", "depth", "map"):
                    view = "camera"
                url = f"{poller.base_url()}/frame.jpg?v={view}"
                try:
                    with urllib.request.urlopen(url, timeout=2.5) as resp:
                        data = resp.read()
                    self._send_bytes(200, data, "image/jpeg")
                except Exception as e:
                    self._send_json(503, {"ok": False, "error": str(e)})
                return

            if u.path == "/api/kinect/stream":
                view = parse_qs(u.query).get("v", ["camera"])[0]
                if view not in ("camera", "depth", "map"):
                    view = "camera"
                url = f"{poller.base_url()}/stream.mjpg?v={view}"
                try:
                    with urllib.request.urlopen(url, timeout=15.0) as resp:
                        ctype = resp.headers.get("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        while poller.running:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                except Exception:
                    try:
                        self.send_error(503, "Kinect stream mavjud emas")
                    except Exception:
                        pass
                return

            self._send_json(404, {"ok": False, "error": "Topilmadi"})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                data = self._read_json()
            except Exception as e:
                self._send_json(400, {"ok": False, "error": f"Noto'g'ri JSON: {e}"})
                return

            if u.path == "/api/esp/cmd":
                cmd = str(data.get("cmd", "")).strip()
                drive_id = str(data.get("drive") or "")
                block = poller.manual_block(cmd)
                if drive_id and cmd.startswith("M,"):
                    # set_drive himoyani har takrorlashda o'zi tekshiradi (esp.drive_filter)
                    ok, msg = esp.set_drive(drive_id, cmd)
                elif block:
                    ok, msg = esp.send("M,0,0")
                else:
                    if cmd in ("S", "STOP", "GO", "LINE"):
                        esp.end_drive(drive_id)
                    ok, msg = poller.command(cmd)
                if block:
                    self._send_json(200, {"ok": False, "message": block, "cmd": cmd, "blocked": True})
                    return
                self._send_json(200, {"ok": ok, "message": msg, "cmd": cmd})
                return

            if u.path == "/api/kinect/cmd":
                if data.get("video") in ("off", "ir"):
                    poller.auto_rgb = False
                elif data.get("video") == "rgb":
                    poller.auto_rgb = True
                qs = urlencode({k: str(v) for k, v in data.items()})
                url = f"{poller.base_url()}/cmd?{qs}"
                try:
                    with urllib.request.urlopen(url, timeout=2.5) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    self._send_json(200, {"ok": True, "reply": body})
                except Exception as e:
                    self._send_json(200, {"ok": False, "error": str(e)})
                return

            if u.path == "/api/mission":
                m = poller.mission
                if m is None:
                    self._send_json(200, {"ok": False, "error": "routes.json yuklanmagan"})
                    return
                action = data.get("action")
                try:
                    if action == "start":
                        snap = m.start(str(data.get("start", "")), str(data.get("facing", "")),
                                       str(data.get("goal", "")))
                    elif action == "stop":
                        m.stop()
                        snap = m.snapshot()
                    else:
                        raise RouteError("action: start yoki stop")
                    self._send_json(200, {"ok": True, "mission": snap})
                except RouteError as e:
                    self._send_json(200, {"ok": False, "error": str(e), "mission": m.snapshot()})
                return

            if u.path == "/api/linecam":
                if linecam is None:
                    self._send_json(200, {"ok": False, "error": LINE_CAM_IMPORT_ERROR})
                    return
                try:
                    if "min_contrast" in data:
                        linecam.min_contrast = max(4.0, min(80.0, float(data["min_contrast"])))
                    if "flip" in data:
                        linecam.flip = bool(data["flip"])
                except (TypeError, ValueError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                    return
                self._send_json(200, {"ok": True, "line_cam": linecam.snapshot()})
                return

            if u.path == "/api/config":
                if "serial_port" in data:
                    esp.set_port(str(data["serial_port"]))
                poller.configure(data)
                snap = poller.snapshot()
                snap["ok"] = True
                snap["esp"] = esp.snapshot()
                self._send_json(200, snap)
                return

            self._send_json(404, {"ok": False, "error": "Topilmadi"})

    return Handler


def parse_args():
    is_win = platform.system().lower().startswith("win")
    p = argparse.ArgumentParser(description="Kinect + ESP32 Line Robot Unified Dashboard")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--pi-host", default=os.environ.get("PI_HOST", "127.0.0.1"))
    p.add_argument("--pi-port", type=int, default=8080)
    p.add_argument("--serial-port", default=os.environ.get("ESP_SERIAL_PORT", "" if is_win else "/dev/ttyUSB0"))
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--routes", default=ROUTES_PATH, help="bekatlar va chorrahalar xaritasi (JSON)")
    p.add_argument("--line-cam", default=os.environ.get("LINE_CAM", "auto"),
                   help="chiziq kamerasi: auto (Linux'da birinchi USB kamera), 0/1/... yoki /dev/videoN, off")
    p.add_argument("--line-flip", action="store_true", help="kamera tasviri ko'zgudek teskari bo'lsa")
    p.add_argument("--line-contrast", type=float, default=14.0,
                   help="chiziq va pol orasidagi eng kam yorqinlik farqi (0-255)")
    return p.parse_args()


def main():
    args = parse_args()
    esp = EspBridge(args.serial_port, args.baud)
    poller = KinectPoller(args.pi_host, args.pi_port, esp)
    try:
        poller.mission = Mission(esp, RouteMap.load(args.routes), say_url=poller.base_url,
                                 go=lambda: poller.command("GO"))
        esp.listeners.append(poller.mission.on_esp_line)
        print("Xarita yuklandi: %s (%d tugun)" % (args.routes, len(poller.mission.map.nodes)), flush=True)
    except (OSError, ValueError, RouteError) as e:
        print("Xarita yuklanmadi (%s): %s - missiya o'chiq" % (args.routes, e), flush=True)
    esp.drive_filter = lambda cmd: poller.manual_block(cmd) is not None
    esp.start()
    poller.start()
    linecam = None
    if LineCamera is not None:
        linecam = LineCamera(esp, args.line_cam, flip=args.line_flip, min_contrast=args.line_contrast)
        linecam.start()
    else:
        print("Chiziq kamerasi o'chiq: " + LINE_CAM_IMPORT_ERROR, flush=True)

    srv = DashboardServer((args.host, args.port), make_handler(poller, esp, linecam))

    def _shutdown(signum, frame):
        poller.running = False
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(
        f"Dashboard tayyor: http://localhost:{args.port} "
        f"(Pi={args.pi_host}:{args.pi_port}, ESP={args.serial_port or 'ochiq'})",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        if linecam is not None:
            linecam.stop()
        poller.stop()
        esp.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
