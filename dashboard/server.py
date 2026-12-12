# -*- coding: utf-8 -*-
"""Unified Robot Dashboard Server (Kinect + ESP32 Line Follower).

Runs on either:
  - Raspberry Pi: python3 server.py --port 8090
    (talks to local kinect-robot.service on 127.0.0.1:8080 and ESP32 on /dev/ttyUSB0)
  - Windows PC:   python server.py --port 8090 --pi-host <PI_IP>
"""
import argparse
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
    r"(?:\s+JN:(\d+))?(?:\s+YAW:([+-]?\d+(?:\.\d+)?))?"
)


class EspBridge:
    """Thread-safe background serial bridge to esp32_line_follower.ino."""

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
        self.speed_scale = 1.0
        self.last_rx = 0.0
        self.log = []
        self.junctions = 0
        self.yaw = None
        self.listeners = []          # har bir qabul qilingan qator shu funksiyalarga uzatiladi

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, name="esp-bridge", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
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
        if not cmd.startswith("M,") and not cmd.startswith("SLOW,"):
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
                ser = serial.Serial(port, self.baud, timeout=0.2, write_timeout=0.5)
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
                "speed_scale": self.speed_scale,
                "junctions": self.junctions,
                "yaw": self.yaw,
                "age": round(time.time() - self.last_rx, 2) if self.last_rx else None,
                "error": self.error,
                "log": list(self.log[-15:]),
            }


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
        self._last_sent_scale = None
        self._last_sent_t = 0.0
        self.auto_rgb = True
        self._last_rgb_req = 0.0
        self.mission = None          # main() da o'rnatiladi

    def base_url(self):
        with self.lock:
            return f"http://{self.pi_host}:{self.pi_port}"

    def configure(self, data):
        restore_full = False
        with self.lock:
            if "pi_host" in data and str(data["pi_host"]).strip():
                self.pi_host = str(data["pi_host"]).strip()
            if "pi_port" in data:
                self.pi_port = max(1, min(65535, int(data["pi_port"])))
            if "guard_enabled" in data:
                new_g = bool(data["guard_enabled"])
                if self.guard_enabled and not new_g and self.guard_scale < 0.99:
                    restore_full = True
                self.guard_enabled = new_g
                self._last_sent_scale = None
            if "stop_dist" in data:
                self.stop_dist = max(0.3, min(3.0, float(data["stop_dist"])))
            if "slow_dist" in data:
                self.slow_dist = max(self.stop_dist + 0.1, min(4.0, float(data["slow_dist"])))
        if restore_full:
            self.esp.send("SLOW,1.00")

    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._run, name="kinect-poller", daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(2.0)

    def manual_block(self, cmd):
        """Qo'lda haydashda oldinga yurishni to'siq yaqin bo'lsa taqiqlaydi.
        Orqaga yurish va joyida burilishga ruxsat (to'siqdan chiqib ketish uchun)."""
        m = re.match(r"^[Mm][, ]\s*(-?\d+)\s*[, ]\s*(-?\d+)\s*$", cmd)
        if not m:
            return None
        l, r = int(m.group(1)), int(m.group(2))
        if l <= 0 or r <= 0:
            return None
        with self.lock:
            if not self.guard_enabled or not self.ok:
                return None
            st = self.status or {}
            stop_d = self.stop_dist
        try:
            front = float(st.get("front", 4.0))
            cliff = float(st.get("cliff", 4.0))
        except (TypeError, ValueError):
            return None
        if front < stop_d or cliff < (stop_d + 0.15):
            return (f"Oldinda to'siq/chuqurlik ({min(front, cliff):.2f} m) - oldinga yurish "
                    f"bloklandi. Orqaga (S) yoki burilish (A/D) mumkin.")
        return None

    def _update_guard(self, st):
        with self.lock:
            enabled = self.guard_enabled
            stop_d = self.stop_dist
            slow_d = self.slow_dist
        esp_snap = self.esp.snapshot()

        if not enabled:
            with self.lock:
                self.guard_scale = 1.0
                self.guard_reason = "Himoya o'chirilgan"
            return

        if not st or not esp_snap["connected"]:
            with self.lock:
                self.guard_scale = 1.0
                self.guard_reason = "Kinect yoki ESP32 kutilmoqda"
            return

        if esp_snap["mode"] not in ("LINE", "JUNCTION"):
            with self.lock:
                self.guard_scale = 1.0
                self.guard_reason = f"Kutishda ({esp_snap['mode']})"
            self._last_sent_scale = None
            return

        front = float(st.get("front", 4.0))
        cliff = float(st.get("cliff", 4.0))
        living = None
        for d in st.get("objects", []):
            if d.get("group") in ("tirik", "living"):
                ld = d.get("fwd") if d.get("fwd") is not None else d.get("dist")
                if ld is not None and ld > 0 and (d.get("x") is None or abs(float(d["x"])) <= 0.45):
                    if living is None or float(ld) < living[1]:
                        living = (d.get("uz") or d.get("name") or "odam", float(ld))

        if front < stop_d or cliff < (stop_d + 0.15):
            scale = 0.0
            reason = f"TO'SIQ/CHUQURLIK ({min(front, cliff):.2f} m) — to'xtatildi"
        elif living is not None and living[1] < 1.2:
            scale = 0.0
            reason = f"Oldinda {living[0]} ({living[1]:.2f} m) — kutyapti"
        elif front < slow_d:
            scale = 0.5
            reason = f"Oldinda to'siq ({front:.2f} m) — 50% sekinlashdi"
        elif living is not None and living[1] < 2.2:
            scale = 0.5
            reason = f"Oldinda {living[0]} ({living[1]:.2f} m) — 50% sekinlashdi"
        else:
            scale = 1.0
            reason = f"Yo'l ochiq ({front:.2f} m)"

        with self.lock:
            self.guard_scale = scale
            self.guard_reason = reason

        now = time.time()
        should_send = (self._last_sent_scale != scale) or (scale < 1.0 and (now - self._last_sent_t) > 1.0)
        if should_send:
            ok, _ = self.esp.send(f"SLOW,{scale:.2f}")
            if ok:
                self._last_sent_scale = scale
                self._last_sent_t = now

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
            time.sleep(0.25)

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


def make_handler(poller, esp):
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
                snap["ts"] = time.time()
                self._send_json(200, snap)
                return

            if u.path == "/api/route":
                m = poller.mission
                self._send_json(200, {"ok": m is not None, "map": m.map.as_dict() if m else None,
                                      "error": None if m else "routes.json yuklanmagan"})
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
                block = poller.manual_block(cmd)
                if block:
                    esp.send("M,0,0")
                    self._send_json(200, {"ok": False, "message": block, "cmd": cmd, "blocked": True})
                    return
                ok, msg = esp.send(cmd)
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
    return p.parse_args()


def main():
    args = parse_args()
    esp = EspBridge(args.serial_port, args.baud)
    poller = KinectPoller(args.pi_host, args.pi_port, esp)
    try:
        poller.mission = Mission(esp, RouteMap.load(args.routes), say_url=poller.base_url)
        esp.listeners.append(poller.mission.on_esp_line)
        print("Xarita yuklandi: %s (%d tugun)" % (args.routes, len(poller.mission.map.nodes)), flush=True)
    except (OSError, ValueError, RouteError) as e:
        print("Xarita yuklanmadi (%s): %s - missiya o'chiq" % (args.routes, e), flush=True)
    esp.start()
    poller.start()

    srv = DashboardServer((args.host, args.port), make_handler(poller, esp))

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
        poller.stop()
        esp.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
