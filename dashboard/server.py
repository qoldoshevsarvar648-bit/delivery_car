# -*- coding: utf-8 -*-
"""Raspberry Pi 4 Robot Boshqaruv Paneli (Chiziqsiz).

Apparatlar:
  - HP60C 3D chuqurlik + RGB kamera (to'siq/chuqurlik himoyasi va 2D xarita)
  - 4K 30FPS USB kamera (720p / 1080p / 4K MJPG oqim)
  - ESP32 (2x BTS7960 motor kontrolleri, USB Serial)
  - O'zbekcha ovoz (espeak-ng)

Ishga tushirish:
    python3 server.py --port 8090
"""
import argparse
from collections import deque
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import platform
import re
import signal
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

try:
    import serial
except ImportError:
    serial = None

HERE = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(HERE, "index.html")
DEPTH_PATH = os.path.join(HERE, "depth_cam.json")
CALIB_PATH = os.path.join(HERE, "calib.json")
sys.path.insert(0, HERE)

from calib import Calibrator   # noqa: E402
from speech import Speaker     # noqa: E402

DEPTH_IMPORT_ERROR = None
try:
    from depth_cam import DepthCamera
except ImportError as _e:      # noqa
    DepthCamera = None
    DEPTH_IMPORT_ERROR = "numpy/OpenCV o'rnatilmagan (sudo apt install python3-opencv): %s" % _e

CAM4K_IMPORT_ERROR = None
try:
    from rgb_cam import PRESETS as CAM4K_PRESETS, STREAM_FPS as CAM4K_STREAM_FPS, RgbCamera
except ImportError as _e:      # noqa
    CAM4K_PRESETS = {"720p": (1280, 720, 30), "1080p": (1920, 1080, 30), "4k": (3840, 2160, 30)}
    CAM4K_STREAM_FPS = {"720p": 20, "1080p": 12, "4k": 6}
    RgbCamera = None
    CAM4K_IMPORT_ERROR = "rgb_cam yuklanmadi: %s" % _e

try:
    from markers import MarkerDetector
except ImportError:
    MarkerDetector = None

try:
    from webrtc_pub import H264Publisher
except ImportError:
    H264Publisher = None


class EspBridge:
    """Thread-safe USB Serial bridge to ESP32 motor controller."""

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
        self.left = 0
        self.right = 0
        self.mode = "STOP"
        self.yaw = None
        self.last_rx = 0.0
        self.log = []

        self.drive_lock = threading.Lock()
        self.drive = None
        self.drive_filter = None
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
        """Bosib turilgan tugma: buyruq DRIVE_LEASE s amal qiladi va DRIVE_PERIOD da takrorlanadi."""
        with self.drive_lock:
            if drive_id in self._ended_drives:
                return True, "Eskirgan buyruq"
            if self.drive is not None and self.drive[0] != drive_id:
                self._ended_drives.append(self.drive[0])
            first = self.drive is None or self.drive[1] != cmd
            self.drive = (drive_id, cmd, time.monotonic() + self.DRIVE_LEASE)
            if first:
                return self.send(self._filtered(cmd))
            return self.connected, "OK" if self.connected else "ESP32 ulanmagan"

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
                    self.drive = None
                    self.send("S")
                else:
                    self.send(self._filtered(self.drive[1]))

    def _filtered(self, cmd):
        try:
            if self.drive_filter is not None and self.drive_filter(cmd):
                return "M,0,0"
        except Exception:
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
        if not cmd.startswith(("M,", "SLOW,", "V,")):
            self._add_log("ESP <- " + cmd)
        return True, "OK"

    def _parse_line(self, line):
        with self.lock:
            self.last_rx = time.time()
            lm = re.search(r"L:(-?\d+)\s+R:(-?\d+)", line)
            if lm:
                self.left = int(lm.group(1))
                self.right = int(lm.group(2))
            mm = re.search(r"MODE:(\w+)", line)
            if mm:
                self.mode = mm.group(1)
            ym = re.search(r"YAW:([+-]?\d+(?:\.\d+)?)", line)
            if ym:
                self.yaw = float(ym.group(1))
            if line.startswith("READY:"):
                self.mode, self.left, self.right = "STOP", 0, 0
            elif line == "OK:STOP":
                self.mode, self.left, self.right = "STOP", 0, 0
        if not line.startswith("SENS:") and line not in ("PONG", "OK:MON=1"):
            self._add_log("ESP -> " + line)

    @staticmethod
    def _find_port(port):
        if port.startswith("/dev/tty") and not os.path.exists(port):
            found = glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
            if len(found) == 1:
                return found[0]
        return port

    def _run(self):
        while self.running:
            with self.lock:
                port = wanted = self.port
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

            port = self._find_port(port)
            ser = None
            try:
                ser = serial.Serial(port, self.baud, timeout=0.2, write_timeout=0.5, exclusive=True)
                time.sleep(1.5)
                ser.reset_input_buffer()
                with self.write_lock:
                    self.ser = ser
                with self.lock:
                    self.connected = True
                    self.error = None
                self._add_log(f"ESP32 ulandi ({port})")
                self.send("PING")

                buf = b""
                while self.running:
                    with self.lock:
                        if self.port != wanted:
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
                "left": self.left,
                "right": self.right,
                "mode": self.mode,
                "yaw": self.yaw,
                "age": round(time.time() - self.last_rx, 2) if self.last_rx else None,
                "error": self.error,
                "log": list(self.log[-15:]),
            }


class LidarGuard:
    """3D chuqurlik masofasi -> xavfsiz tezlik koeffitsiyenti (0 / 0.5 / 1), median + gisterezis."""

    HYST = 0.20
    RELEASE_S = 0.6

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

    def _level(self, front, cliff, hidden, stop_d, slow_d, margin):
        def lim(v):
            return min(v + margin, 3.9)

        if front < lim(stop_d) or cliff < lim(stop_d + 0.15):
            return 0.0, f"TO'SIQ/CHUQURLIK ({min(front, cliff):.2f} m) — oldinga bloklandi"
        if hidden:
            return 0.0, "To'siq juda yaqin (ko'r zona) — oldinga bloklandi"
        if front < lim(slow_d):
            return 0.5, f"Oldinda to'siq ({front:.2f} m) — yaqin"
        return 1.0, f"Yo'l ochiq ({front:.2f} m)"

    def camera_lost(self):
        self.scale, self._up_since = 0.0, None
        self.reason = "HP60C uzildi — oldinga bloklandi"
        self.hist.clear()

    def update(self, st, stop_d, slow_d, now):
        seq = st.get("seq")
        if seq is not None:
            if seq < 0 or seq == self.last_seq:
                return self.scale
            self.last_seq = seq

        def num(key, default):
            v = st.get(key)
            return default if v is None else float(v)

        self.hist.append((num("front", 4.0), num("cliff", 4.0), num("blind", 0.0)))
        mid = (len(self.hist) - 1) // 2
        front, cliff, blind = [sorted(v)[mid] for v in zip(*self.hist)]

        if front < slow_d:
            self._near_t = now
        elif self.scale >= 1.0 and now - self._near_t > 2.0 and blind < 0.7:
            self._base_blind += 0.05 * (blind - self._base_blind)
        recently_near = self.scale < 1.0 or now - self._near_t < 2.0
        hidden = blind >= 0.85 or (recently_near and blind > max(0.70, self._base_blind + 0.10))

        args = (front, cliff, hidden, stop_d, slow_d)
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


class SafetyLoop:
    """HP60C 3D chuqurlik bo'yicha qo'lda haydashda oldinga to'qnashuvdan himoya."""

    def __init__(self, cam, esp):
        self.lock = threading.Lock()
        self.cam = cam
        self.esp = esp
        self.running = False
        self._thread = None

        self.ok = False
        self.last_ok_t = 0.0

        self.guard_enabled = True
        self.stop_dist = 0.75
        self.slow_dist = 1.40
        self.guard_scale = 1.0
        self.guard_reason = "Tayyor"
        self.guard = LidarGuard()
        self.auto_nav = False
        self.auto_speed = 140
        self.auto_action = "STOP"
        self.auto_hint = "O'chiq"
        self.auto_angle = 0.0
        self.auto_dist = 0.0
        self.auto_cmd = "S"
        self._sync_lock = threading.RLock()

    def set_auto_nav(self, enabled, speed=None):
        with self.lock:
            if speed is not None:
                self.auto_speed = max(115, min(200, int(speed)))
            en = bool(enabled)
            changed = en != self.auto_nav
            self.auto_nav = en
            if not en:
                self.auto_action = "STOP"
                self.auto_hint = "O'chiq"
                self.auto_cmd = "S"
        if not en and changed:
            self.esp.send("S")

    def abort_auto_nav(self, send_stop=False):
        with self.lock:
            was_on = self.auto_nav
            self.auto_nav = False
            self.auto_action = "STOP"
            self.auto_cmd = "S"
        if was_on and send_stop:
            self.esp.send("S")

    def auto_step(self, st):
        with self.lock:
            if not self.auto_nav:
                return None
            speed = self.auto_speed
            stop_d = self.stop_dist
            scale = self.guard.scale

        if st is None:
            self.abort_auto_nav(send_stop=True)
            with self.lock:
                self.auto_hint = "HP60C uzildi — avto to'xtatildi"
            return "S"

        front = float(st.get("front", 4.0))
        cliff = float(st.get("cliff", 4.0))
        action = str(st.get("nav_action", "FORWARD"))
        angle = float(st.get("best_angle", 0.0))
        bdist = float(st.get("best_dist", front))
        hint = str(st.get("nav_hint", ""))
        sectors = st.get("sectors") or [4.0] * 9
        left_avg = sum(sectors[:4]) / max(1, len(sectors[:4]))
        right_avg = sum(sectors[5:]) / max(1, len(sectors[5:]))

        t = max(115, int(round(speed * 0.85)))
        if scale == 0.0 or action == "TURN_AROUND" or cliff < stop_d + 0.15:
            cmd = f"M,{-t},{t}" if left_avg >= right_avg else f"M,{t},{-t}"
            act_out = "PIVOT_L" if left_avg >= right_avg else "PIVOT_R"
        elif action == "FORWARD":
            base = max(115, int(round(speed * (0.88 if scale < 1.0 else 1.0))))
            diff = int(round(angle * 1.4))
            l = max(115, min(200, base + diff))
            r = max(115, min(200, base - diff))
            cmd = f"M,{l},{r}"
            act_out = "FORWARD"
        else:
            turn_left = action == "LEFT"
            if front < stop_d + 0.20 or abs(angle) > 22.0:
                cmd = f"M,{-t},{t}" if turn_left else f"M,{t},{-t}"
                act_out = "PIVOT_L" if turn_left else "PIVOT_R"
            else:
                outer = min(200, speed + 20)
                inner = max(115, speed - 20)
                cmd = f"M,{inner},{outer}" if turn_left else f"M,{outer},{inner}"
                act_out = action

        with self.lock:
            self.auto_action = act_out
            self.auto_hint = hint
            self.auto_angle = round(angle, 1)
            self.auto_dist = round(bdist, 2)
            self.auto_cmd = cmd
        if self.esp.connected:
            self.esp.send(cmd)
        return cmd

    def configure(self, data):
        with self.lock:
            if "guard_enabled" in data:
                self.guard_enabled = bool(data["guard_enabled"])
            if "stop_dist" in data:
                self.stop_dist = max(0.3, min(3.0, float(data["stop_dist"])))
            if "slow_dist" in data:
                self.slow_dist = max(self.stop_dist + 0.1, min(4.0, float(data["slow_dist"])))

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, name="safety", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(2.0)

    def command(self, cmd):
        return self.esp.send(cmd)

    def manual_block(self, cmd):
        """Oldinga yurishni to'siq/chuqurlik yaqin bo'lsa bloklaydi; orqaga va burilish ochiq."""
        m = re.match(r"^[Mm][, ]\s*(-?\d+)\s*[, ]\s*(-?\d+)\s*$", cmd)
        if not m:
            return None
        l, r = int(m.group(1)), int(m.group(2))
        if l <= 0 or r <= 0:
            return None
        with self.lock:
            if not self.guard_enabled or not self.last_ok_t:
                return None
        if self.guard.scale > 0.0:
            return None
        return f"{self.guard.reason}. Orqaga (S) yoki burilish (A/D) mumkin."

    def _update_guard(self, st):
        with self.lock:
            enabled, stop_d, slow_d = self.guard_enabled, self.stop_dist, self.slow_dist
        if st:
            with self._sync_lock:
                self.guard.update(st, stop_d, slow_d, time.time())
        elif self.last_ok_t:
            with self._sync_lock:
                self.guard.camera_lost()

        if not enabled:
            shown, reason = 1.0, "Himoya o'chirilgan"
        elif not self.last_ok_t:
            shown, reason = 1.0, "HP60C kutilmoqda"
        else:
            shown, reason = self.guard.scale, self.guard.reason
        with self.lock:
            self.guard_scale = shown
            self.guard_reason = reason

    def _run(self):
        while self.running:
            st = self.cam.status() if self.cam is not None else None
            if st is not None and not st["ok"]:
                st = None
            with self.lock:
                self.ok = st is not None
                if self.ok:
                    self.last_ok_t = time.time()
                    self.auto_angle = round(float(st.get("best_angle", 0.0)), 1)
                    self.auto_dist = round(float(st.get("best_dist", st.get("front", 4.0))), 2)
                    if not self.auto_nav:
                        self.auto_hint = str(st.get("nav_hint", "Tayyor"))
            self._update_guard(st)
            self.auto_step(st)
            time.sleep(0.12)

    def snapshot(self):
        depth = self.cam.status() if self.cam is not None else {"ok": False, "error": DEPTH_IMPORT_ERROR}
        with self.lock:
            return {
                "depth": depth,
                "guard": {
                    "enabled": self.guard_enabled,
                    "stop_dist": self.stop_dist,
                    "slow_dist": self.slow_dist,
                    "scale": self.guard_scale,
                    "reason": self.guard_reason,
                },
                "auto_nav": {
                    "enabled": self.auto_nav,
                    "speed": self.auto_speed,
                    "action": self.auto_action,
                    "hint": self.auto_hint,
                    "best_angle": self.auto_angle,
                    "best_dist": self.auto_dist,
                    "cmd": self.auto_cmd,
                },
                "config": {
                    "serial_port": self.esp.port,
                    "guard_enabled": self.guard_enabled,
                    "stop_dist": self.stop_dist,
                    "slow_dist": self.slow_dist,
                },
            }


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(poller, esp, cam4k=None, calib=None, speaker=None, marker_det=None, webrtc_pub=None):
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
                c4 = cam4k.status() if cam4k is not None else {"ok": False, "error": CAM4K_IMPORT_ERROR}
                if webrtc_pub is not None:
                    c4["webrtc"] = webrtc_pub.status()
                else:
                    c4["webrtc"] = {"enabled": False, "available": False}
                snap["cam4k"] = c4
                snap["esp"] = esp.snapshot()
                snap["calib"] = calib.snapshot() if calib is not None else None
                snap["speech"] = speaker.status() if speaker is not None else None
                snap["markers"] = marker_det.current() if marker_det is not None else []
                snap["ts"] = time.time()
                self._send_json(200, snap)
                return

            if u.path == "/api/cam4k/frame.jpg":
                data = cam4k.jpeg()[0] if cam4k is not None else None
                if data:
                    self._send_bytes(200, data, "image/jpeg")
                else:
                    self._send_json(503, {"ok": False, "error": "4K kadr yo'q"})
                return

            if u.path == "/api/cam4k/snapshot.jpg":
                data = cam4k.jpeg()[0] if cam4k is not None else None
                if data:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Disposition", 'attachment; filename="robot_4k.jpg"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._send_json(503, {"ok": False, "error": "4K kadr yo'q"})
                return

            if u.path == "/api/cam4k/stream":
                self._stream_cam4k()
                return

            if u.path == "/api/depth/probe":
                qs = parse_qs(u.query)
                try:
                    pu = float(qs.get("u", ["0.5"])[0])
                    pv = float(qs.get("v", ["0.5"])[0])
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "u va v son bo'lishi kerak"})
                    return
                if poller.cam is None or not poller.cam.ok:
                    self._send_json(200, {"ok": False, "valid": False, "error": "HP60C ishlamayapti"})
                    return
                res = poller.cam.probe(pu, pv)
                res["ok"] = True
                self._send_json(200, res)
                return

            if u.path in ("/api/depth/frame.jpg", "/api/depth/stream"):
                view = parse_qs(u.query).get("v", ["depth"])[0]
                if view not in ("camera", "depth", "map", "overlay"):
                    view = "depth"
                if u.path.endswith("stream"):
                    self._stream_depth(view)
                    return
                markers = marker_det.current() if (marker_det is not None and view == "overlay") else None
                data = poller.cam.view(view, markers=markers)[0] if poller.cam is not None else None
                if data:
                    self._send_bytes(200, data, "image/jpeg")
                else:
                    self._send_json(503, {"ok": False, "error": "HP60C kadr yo'q"})
                return

            self._send_json(404, {"ok": False, "error": "Topilmadi"})

        def _stream_cam4k(self):
            if cam4k is None:
                self._send_json(503, {"ok": False, "error": "4K kamera mavjud emas"})
                return
            cam4k.touch()
            # On-demand rejimda birinchi kadrni kutamiz
            wait_end = time.time() + (4.5 if getattr(cam4k, "on_demand", False) else 0.0)
            while not cam4k.ok and time.time() < wait_end and poller.running:
                time.sleep(0.05)
            if not cam4k.ok:
                self._send_json(503, {"ok": False, "error": "4K kamera ishlamayapti"})
                return
            self.close_connection = True
            try:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                last_sent = 0.0
                miss_since = None
                while poller.running:
                    target_fps = CAM4K_STREAM_FPS.get(getattr(cam4k, "preset", "1080p"), 12)
                    min_dt = 1.0 / max(1, target_fps)
                    if hasattr(cam4k, "preview_jpeg"):
                        data, seq = cam4k.preview_jpeg(max_w=1280, quality=72)
                    else:
                        data, seq = cam4k.jpeg()
                    if data is None:
                        if miss_since is None:
                            miss_since = time.time()
                        elif time.time() - miss_since > 2.5:
                            break
                        time.sleep(0.04)
                        continue
                    miss_since = None
                    if seq == last:
                        time.sleep(0.015)
                        continue
                    now = time.time()
                    wait_s = min_dt - (now - last_sent)
                    if wait_s > 0.005:
                        time.sleep(wait_s)
                        continue
                    last = seq
                    last_sent = time.time()
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
                        + data + b"\r\n"
                    )
                    self.wfile.flush()
            except OSError:
                pass

        def _stream_depth(self, view):
            cam = poller.cam
            if cam is None or not cam.ok:
                self._send_json(503, {"ok": False, "error": "HP60C ishlamayapti"})
                return
            self.close_connection = True
            try:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                miss_since = None
                while poller.running:
                    if not cam.ok:
                        if miss_since is None:
                            miss_since = time.time()
                        elif time.time() - miss_since > 1.8:
                            break
                        time.sleep(0.06)
                        continue
                    miss_since = None
                    if cam.seq == last:
                        time.sleep(0.02)
                        continue
                    markers = marker_det.current() if (marker_det is not None and view == "overlay") else None
                    data, last = cam.view(view, markers=markers)
                    if data:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data)
                            + data + b"\r\n"
                        )
                        self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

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
                if cmd not in ("PING", "READ"):
                    poller.abort_auto_nav(send_stop=False)
                    if calib is not None:
                        calib.abort()
                block = poller.manual_block(cmd)
                if drive_id and cmd.startswith("M,"):
                    ok, msg = esp.set_drive(drive_id, cmd)
                elif block:
                    ok, msg = esp.send("M,0,0")
                else:
                    if cmd in ("S", "STOP"):
                        esp.end_drive(drive_id)
                    ok, msg = poller.command(cmd)
                if block:
                    self._send_json(200, {"ok": False, "message": block, "cmd": cmd, "blocked": True})
                    return
                self._send_json(200, {"ok": ok, "message": msg, "cmd": cmd})
                return

            if u.path == "/api/nav":
                try:
                    enabled = bool(data.get("enabled", False))
                    speed = data.get("speed")
                    if enabled:
                        esp.end_drive()
                        if calib is not None:
                            calib.abort()
                    poller.set_auto_nav(enabled, speed)
                    self._send_json(200, {"ok": True, "auto_nav": poller.snapshot()["auto_nav"]})
                except (TypeError, ValueError) as e:
                    self._send_json(200, {"ok": False, "error": str(e)})
                return

            if u.path == "/api/cam4k":
                if cam4k is None:
                    self._send_json(200, {"ok": False, "error": CAM4K_IMPORT_ERROR})
                    return
                try:
                    if "preset" in data:
                        cam4k.set_preset(data["preset"])
                    self._send_json(200, {"ok": True, "cam4k": cam4k.status()})
                except ValueError as e:
                    self._send_json(200, {"ok": False, "error": str(e)})
                return

            if u.path == "/api/depth":
                cam = poller.cam
                try:
                    if cam is None:
                        raise ValueError(DEPTH_IMPORT_ERROR)
                    if data.get("action") == "level":
                        cam.level()
                    elif "width" in data:
                        cam.set_width(data["width"])
                    else:
                        cam.set_mount(data.get("height"), data.get("pitch"), data.get("roll"))
                    self._send_json(200, {"ok": True, "depth": cam.status()})
                except (TypeError, ValueError, OSError) as e:
                    self._send_json(200, {"ok": False, "error": str(e)})
                return

            if u.path == "/api/speech":
                if speaker is None or not speaker.available:
                    self._send_json(200, {"ok": False, "error": "espeak-ng o'rnatilmagan"})
                    return
                if "enabled" in data:
                    speaker.set_enabled(data["enabled"])
                    self._send_json(200, {"ok": True})
                    return
                ok = speaker.say(str(data.get("say", "")))
                self._send_json(200, {"ok": ok, "error": None if ok else "ovoz o'chiq yoki navbat to'la"})
                return

            if u.path == "/api/calib":
                action = data.get("action")
                try:
                    if action == "run":
                        poller.abort_auto_nav(send_stop=False)
                        esp.end_drive()
                        calib.run(data.get("left"), data.get("right"), data.get("seconds"))
                    elif action == "go":
                        poller.abort_auto_nav(send_stop=False)
                        esp.end_drive()
                        calib.go(str(data.get("key", "")), data.get("value"))
                    elif action == "abort":
                        calib.abort()
                    elif action == "record":
                        calib.record(data.get("measured"), data.get("id"))
                    elif action == "delete":
                        calib.delete(data.get("id"))
                    else:
                        raise ValueError("action: run, go, abort, record yoki delete")
                    self._send_json(200, {"ok": True, "calib": calib.snapshot()})
                except (TypeError, ValueError) as e:
                    self._send_json(200, {"ok": False, "error": str(e), "calib": calib.snapshot()})
                return

            if u.path == "/api/config":
                if "serial_port" in data:
                    esp.set_port(str(data["serial_port"]))
                poller.configure(data)
                snap = poller.snapshot()
                snap["ok"] = True
                snap["cam4k"] = cam4k.status() if cam4k is not None else None
                snap["esp"] = esp.snapshot()
                self._send_json(200, snap)
                return

            self._send_json(404, {"ok": False, "error": "Topilmadi"})

    return Handler


def parse_args():
    is_win = platform.system().lower().startswith("win")
    p = argparse.ArgumentParser(description="Pi 4 Robot Panel: HP60C 3D + 4K USB + ESP32")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--depth-cam", default=os.environ.get("DEPTH_CAM", "auto"))
    p.add_argument("--depth-width", type=int, choices=(160, 320, 640),
                   default=int(os.environ.get("DEPTH_WIDTH", 640)))
    p.add_argument("--depth-grid", type=int, choices=(160, 240, 320),
                   default=int(os.environ.get("DEPTH_GRID", 240)))
    p.add_argument("--cam4k", default=os.environ.get("CAM4K", "auto"))
    p.add_argument("--cam4k-preset", choices=tuple(CAM4K_PRESETS.keys()),
                   default=os.environ.get("CAM4K_PRESET", "720p"))
    p.add_argument("--cam4k-ondemand", action="store_true",
                   default=os.environ.get("CAM4K_ONDEMAND", "") in ("1", "true", "yes"))
    p.add_argument("--webrtc-port", type=int, default=int(os.environ.get("WEBRTC_PORT", 8889)))
    p.add_argument("--no-webrtc", action="store_true")
    p.add_argument("--serial-port", default=os.environ.get("ESP_SERIAL_PORT", "" if is_win else "/dev/ttyUSB0"))
    p.add_argument("--baud", type=int, default=115200)
    return p.parse_args()


def main():
    args = parse_args()
    esp = EspBridge(args.serial_port, args.baud)
    speaker = Speaker()
    cam = DepthCamera(args.depth_cam, DEPTH_PATH, width=args.depth_width, target_w=args.depth_grid) if DepthCamera is not None else None
    cam4k = RgbCamera(args.cam4k, preset=args.cam4k_preset, on_demand=args.cam4k_ondemand) if RgbCamera is not None else None
    poller = SafetyLoop(cam, esp)
    esp.drive_filter = lambda cmd: poller.manual_block(cmd) is not None
    marker_det = None
    if cam is not None and MarkerDetector is not None:
        marker_det = MarkerDetector(cam, lambda: cam.viewed or poller.auto_nav, fps=3)
    webrtc_pub = None
    if cam4k is not None and H264Publisher is not None and not args.no_webrtc:
        webrtc_pub = H264Publisher(cam4k, webrtc_port=args.webrtc_port)

    esp.start()
    if cam is not None:
        cam.start()
    if marker_det is not None:
        marker_det.start()
    if cam4k is not None:
        cam4k.start()
    if webrtc_pub is not None:
        webrtc_pub.start()
    poller.start()

    calib = Calibrator(esp, CALIB_PATH)
    srv = DashboardServer((args.host, args.port), make_handler(poller, esp, cam4k, calib, speaker, marker_det, webrtc_pub))

    def _shutdown(signum, frame):
        poller.running = False
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(
        f"Dashboard tayyor: http://localhost:{args.port} "
        f"(HP60C={args.depth_cam}/{args.depth_width}/grid={args.depth_grid}, "
        f"4K={args.cam4k}/{args.cam4k_preset}{'/ondemand' if args.cam4k_ondemand else ''}, "
        f"WebRTC={'off' if args.no_webrtc else args.webrtc_port}, "
        f"ESP={args.serial_port or 'ochiq'})",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        poller.abort_auto_nav(send_stop=True)
        calib.abort()
        poller.stop()
        esp.stop()
        if webrtc_pub is not None:
            webrtc_pub.stop()
        if marker_det is not None:
            marker_det.stop()
        if cam4k is not None:
            cam4k.stop()
        if cam is not None:
            cam.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
