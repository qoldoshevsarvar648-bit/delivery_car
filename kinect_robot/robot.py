#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kinect Robot - Raspberry Pi 3 versiyasi (Xbox 360 Kinect + libfreenect).

Ishga tushirish (Pi'da):
    python3 robot.py                      # config.json dagi sozlamalar bilan
    python3 robot.py --motors none        # motorlarsiz sinash
Kompyuterda sinash:
    python robot.py --source sim          # 3D simulyator + veb-panel
    python robot.py --source replay yozuv.bin
    python robot.py --source sim --fast --seconds 120 --mode auto --no-web   # tezkor avtonom sinov
Veb-panel: http://<pi-ip>:8080
"""
import argparse
import json
import os
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from perception import Perception          # noqa: E402
from controller import Controller, STOP, MANUAL, AUTO   # noqa: E402
import kinect_source                       # noqa: E402
import motors as motors_mod                # noqa: E402

DEFAULTS = {
    "cam_height": 0.30, "robot_width": 0.40, "robot_height": 0.50,
    "floor_tol": 0.06, "cliff_tol": 0.10, "max_range": 4.0, "min_pixels": 120,
    "mirror": False, "stop_dist": 0.90, "slow_dist": 1.60, "max_speed": 150,
    "tip_limit": 20, "auto_tilt": True, "step": 2,
    "motors": "gpio", "serial_port": "/dev/ttyUSB0",
    "gpio_pins": {"ena": 12, "in1": 5, "in2": 6, "enb": 13, "in3": 20, "in4": 21},
    "invert_left": False, "invert_right": False,
    "web_host": "0.0.0.0", "web_port": 8080, "start_mode": "stop",
    "web_fps": 10, "web_render_process": True,
    # YOLOv8 (rangli kamera): predmetlarni tanish. Pi 3'da ~1 kadr/s, alohida jarayonda.
    "yolo": False, "yolo_model": "models/yolov8n.onnx", "yolo_size": [256, 320],
    "yolo_conf": 0.35, "yolo_threads": 2,
    # YOLO kompyuterda: "http://<kompyuter-ip>:8765" (pc/yolo_server.py). Bo'sh = Pi'ning o'zida.
    "yolo_server": "", "yolo_max_fps": 5,
    # Tirik mavjudot (odam, mushuk, it...) yo'lda bo'lsa avtonom rejimda: shu masofada kutadi / sekinlashadi
    "living_stop_dist": 1.2, "living_slow_dist": 2.2,
    # Kinect mikrofonlari (kerak: ~/.libfreenect/audios.bin). audio_flip: yo'nalish teskari chiqsa
    "audio": True, "audio_flip": False, "audio_loud_db": 18, "audio_min_db": -50,
    # Ovozli xabarlar: espeak-ng -> Pi 3.5 mm chiqish (Kinect'da dinamik yo'q)
    "speech": True, "speech_voice": "uz", "speech_speed": 145, "speech_volume": 160,
    "speech_device": "auto", "announce": True,
    # AprilTag (tag36h11) belgilari: chorraha va bekatlarni tanish. tag_size - chop etilgan
    # belgining qora kvadrati tomoni (metr), masofani hisoblash uchun.
    "markers": True, "tag_size": 0.10, "markers_fps": 3, "markers_hold": 1.0, "markers_scale": 0.5,
}

MODE_SPEECH = {STOP: "To'xtadim", MANUAL: "Qo'lda boshqaruv", AUTO: "Avtomatik rejim. Yo'lga chiqdim"}


def load_config(path):
    cfg = dict(DEFAULTS)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        cfg.update({k: v for k, v in user.items() if not k.startswith("_")})
    return cfg


class App(object):
    def __init__(self, cfg, src, motors, sim=False):
        self.cfg = cfg
        self.src = src
        self.motors = motors
        self.sim = sim
        self.per = Perception(cfg, step=int(cfg["step"]))
        self.ctl = Controller(cfg)
        self.lock = threading.Lock()
        self.running = True
        self.fps = 0.0
        self.proc_ms = 0.0
        self.left = self.right = 0
        self.last_seq = -1
        self.last_ts = 0.0
        self._fps_n = 0
        self._fps_t = 0.0
        self.log_lines = []
        self.detector = None          # main() da yaratiladi (YOLO)
        self.markers = None           # markers.MarkerDetector (AprilTag)
        self.audio = None             # audio.AudioAnalyzer (mikrofonlar)
        self.speaker = None           # speech.Speaker (ovozli xabarlar)
        self._last_reason = None

    def log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line)
        sys.stdout.flush()
        self.log_lines = (self.log_lines + [line])[-50:]

    # ---- bitta boshqaruv qadami ----
    def tick(self, now):
        depth, seq, ts = self.src.latest()
        if depth is not None and seq != self.last_seq:
            t0 = time.time()
            with self.lock:
                self.per.process(depth, self.src.pitch, self.src.roll)
            self.proc_ms = self.proc_ms * 0.8 + (time.time() - t0) * 1000 * 0.2
            self.last_seq, self.last_ts = seq, ts
            self._fps_n += 1
        if now - self._fps_t >= 1.0:
            self.fps = self._fps_n / max(1e-6, now - self._fps_t)
            self._fps_n, self._fps_t = 0, now
        age = (now - self.last_ts) if self.last_seq >= 0 else 99
        new_tilt = self.ctl.auto_tilt(self.per, age, now)
        if new_tilt is not None:
            self.log("Avto-burchak: " + self.ctl.auto_tilt_info)
            self.src.set_tilt(new_tilt)
        self.ctl.caution = self._living_ahead()
        l, r = self.ctl.update(self.per, age, self.src.ok, now)
        self.left, self.right = l, r
        self.motors.drive(l, r)
        led = "red" if self.ctl.estop else "yellow" if self.ctl.tilting(now) else \
              "green" if self.ctl.mode == AUTO else "blink_green" if self.ctl.mode == MANUAL else "off"
        if led != getattr(self, "_led", None):
            self._led = led
            self.src.set_led(led)
        if self.ctl.reason != self._last_reason:
            self._last_reason = self.ctl.reason
            self._announce(self.ctl.reason)

    def say(self, text, key=None, cooldown=0.0):
        if self.speaker and self.cfg.get("announce", True):
            self.speaker.say(text, key, cooldown)

    def _announce(self, reason):
        from speech import announcement
        a = announcement(reason, self.ctl.mode)
        if a:
            self.say(a[1], a[0], a[2])

    def objects(self):
        return self.detector.current() if self.detector else []

    def _living_ahead(self):
        """Robot yo'lidagi eng yaqin tirik mavjudot: (nomi, masofa) yoki None."""
        half = self.cfg["robot_width"] / 2.0 + 0.25
        best = None
        for d in self.objects():
            if d["group"] != "tirik" or d["fwd"] is None or d["fwd"] <= 0 or abs(d["x"]) > half:
                continue
            if best is None or d["fwd"] < best[1]:
                best = (d["uz"], d["fwd"])
        return best

    # ---- veb-panel uchun ----
    def status(self):
        p, c = self.per, self.ctl
        sensor = "Kinect: ishlayapti" if self.src.ok else "Kinect: ULANMAGAN" + (" (" + self.src.error + ")" if self.src.error else "")
        return {
            "seq": self.last_seq,
            "sensor": sensor, "mode": c.mode, "estop": c.estop, "reason": c.reason,
            "front": p.front_dist, "cliff": p.cliff_dist, "blind": p.blind_ratio,
            "pitch": p.pitch, "roll": p.roll, "tilt": c.tilt_setpoint, "tilt_info": c.auto_tilt_info,
            "auto_tilt": bool(self.cfg["auto_tilt"]), "video": self.src.video_mode,
            "fps": self.fps, "proc_ms": self.proc_ms, "left": self.left, "right": self.right,
            "web_ms": getattr(getattr(self, "renderer", None), "render_ms", 0.0),
            "max": self.cfg["max_speed"], "motors": getattr(self.motors, "name", "?"),
            "sectors": p.sector_dist, "log": self.log_lines[-10:],
            "yolo": self.detector.status() if self.detector else {"enabled": False, "state": "yo'q", "available": False},
            "objects": self.objects(), "stop_dist": self.cfg["stop_dist"], "slow_dist": self.cfg["slow_dist"],
            "audio": self.audio.status() if self.audio else None,
            "speech": self.speaker.status() if self.speaker else None,
            "sensors": self.sensors(),
            "markers": self.markers.current() if self.markers else [],
            "markers_status": self.markers.status() if self.markers else {"enabled": False, "state": "yo'q"},
        }

    def sensors(self):
        """Kinect'ning barcha sensorlari va chiqishlari - panel kartasi uchun."""
        s = self.src
        acc = getattr(s, "accel", None)
        au = self.audio.status() if self.audio else None
        sp = self.speaker.status() if self.speaker else None
        aerr = getattr(s, "audio_error", None)
        tilt_raw = getattr(s, "tilt_raw", None)
        return [
            {"id": "depth", "name": "Chuqurlik kamerasi (IR proyektor + sensor)", "ok": bool(s.ok),
             "value": (("%.0f kadr/s, 640x480, mm" % self.fps) +
                       (", oqim %d marta tiklandi" % s.depth_restarts if getattr(s, "depth_restarts", 0) else ""))
             if s.ok else "ulanmagan"},
            {"id": "rgb", "name": "Rangli kamera (RGB)", "ok": s.video_mode == "rgb",
             "value": "yoqilgan, 640x480" if s.video_mode == "rgb" else "o'chiq"},
            {"id": "ir", "name": "Infraqizil kamera (IR)", "ok": s.video_mode == "ir",
             "value": "yoqilgan" if s.video_mode == "ir" else "o'chiq (RGB bilan bir vaqtda ishlamaydi)"},
            {"id": "accel", "name": "Akselerometr (3 o'q)", "ok": acc is not None or self.sim,
             "value": ("x %.1f  y %.1f  z %.1f m/s² | pitch %.0f°, roll %.0f°" % (tuple(acc) + (s.pitch, s.roll)))
             if acc else "pitch %.0f°, roll %.0f°" % (s.pitch, s.roll)},
            {"id": "tilt", "name": "Burilish motori (tilt)", "ok": bool(s.ok),
             "value": "%s°, %s" % ("%.0f" % tilt_raw if tilt_raw is not None else self.ctl.tilt_setpoint,
                                   getattr(s, "tilt_status", None) or "-")},
            {"id": "led", "name": "LED chiroq", "ok": bool(s.ok), "value": getattr(s, "led", None) or "-"},
            {"id": "mic", "name": "4 mikrofon massivi", "ok": bool(au and au["ok"]),
             "value": ("%.0f dBFS, %d namuna/s%s" % (au["level"], au["rate"],
                       (", ovoz: " + _dir_text(au["dir"])) if au["dir"] is not None else ""))
             if au and au["ok"] else (aerr or ("o'chiq" if not self.sim else "simulyatorda yo'q"))},
            {"id": "speaker", "name": "Dinamik (gapirish)", "ok": bool(sp and sp["enabled"]),
             "value": "Kinect'da yo'q, Pi audio chiqishi: " +
                      (("yoqilgan (%s, %s, %s)" % (sp["engine"], sp["voice"], sp.get("device") or "standart"))
                       if sp and sp["enabled"] else
                       "o'chiq" if sp and sp["available"] else "espeak-ng o'rnatilmagan")},
        ]

    def command(self, q):
        c = self.ctl
        if "mode" in q and q["mode"] in (STOP, MANUAL, AUTO):
            if c.mode != q["mode"]:
                self.say(MODE_SPEECH[q["mode"]], "mode")
            c.mode = q["mode"]
            self.log("Rejim: " + c.mode)
        if q.get("estop") == "toggle":
            c.estop = not c.estop
            self.log("Favqulodda to'xtash: " + ("YOQILDI" if c.estop else "o'chirildi"))
            if not c.estop:
                self.say("Favqulodda to'xtash o'chirildi", "estop_off")
        elif q.get("estop") in ("1", "0"):
            c.estop = q["estop"] == "1"
        if "drive" in q:
            try:
                f, t = [float(v) for v in q["drive"].split(",")]
                c.set_manual(f, t)
            except ValueError:
                pass
        if "tilt" in q:
            v = q["tilt"]
            target = c.tilt_setpoint + 5 if v == "up" else c.tilt_setpoint - 5 if v == "down" else \
                c.optimal_tilt() if v == "opt" else int(float(v))
            got = c.request_tilt(target)
            if got is not None:
                self.src.set_tilt(got)
                self.log("Kamera burchagi: %d°" % got)
        if q.get("auto_tilt") == "toggle":
            self.cfg["auto_tilt"] = not self.cfg["auto_tilt"]
            self.log("Avto-burchak: " + ("yoqildi" if self.cfg["auto_tilt"] else "o'chirildi"))
        if q.get("video") in ("off", "rgb", "ir"):
            self.src.set_video(q["video"])
            if q["video"] != "rgb" and self.detector and self.detector.enabled:
                self.detector.set_enabled(False)
                self.log("YOLO o'chirildi (rangli kamera o'chirildi)")
        if "yolo" in q and self.detector:
            on = (not self.detector.enabled) if q["yolo"] == "toggle" else q["yolo"] == "1"
            self.detector.set_enabled(on)
            self.log("YOLO: " + ("yoqildi" if on else "o'chirildi"))
        if "say" in q and self.speaker:
            text = q["say"].strip()[:200]
            if text:
                ok = self.speaker.say(text)
                self.log("Gapir: " + text + ("" if ok else " (ovoz o'chiq yoki navbat to'la)"))
        if "speech" in q and self.speaker:
            on = (not self.speaker.enabled) if q["speech"] == "toggle" else q["speech"] == "1"
            self.speaker.set_enabled(on)
            self.log("Ovozli xabarlar: " + ("yoqildi" if self.speaker.enabled else "o'chirildi"))
        return {"ok": True}


def _dir_text(ang):
    from audio import describe
    return describe(ang)


def main():
    ap = argparse.ArgumentParser(description="Kinect Robot (Raspberry Pi)")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--source", default="freenect", choices=["freenect", "replay", "sim"])
    ap.add_argument("replay_file", nargs="?", help="--source replay uchun .bin fayl")
    ap.add_argument("--motors", choices=["gpio", "serial", "none"])
    ap.add_argument("--port", help="serial port (masalan /dev/ttyUSB0)")
    ap.add_argument("--mode", choices=[STOP, MANUAL, AUTO])
    ap.add_argument("--no-web", action="store_true")
    ap.add_argument("--fast", action="store_true", help="simulyatsiyani real vaqtdan tezroq yurgizish")
    ap.add_argument("--seconds", type=float, default=0, help="shuncha soniyadan keyin to'xtash (0 = cheksiz)")
    ap.add_argument("--start-pitch", type=float, default=0.0, help="simulyatorda kameraning boshlang'ich burchagi")
    ap.add_argument("--video-image", help="sim/replay: rangli kamera o'rniga shu rasm (YOLO'ni sinash uchun)")
    ap.add_argument("--yolo", action="store_true", help="YOLO'ni darhol yoqish")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sim = args.source == "sim"
    if args.source != "freenect":
        cfg["motors"] = "none"
    if args.source == "replay":
        cfg["mirror"] = True       # Windows (Microsoft SDK) yozuvlari ko'zgu tasvirda
    if args.motors:
        cfg["motors"] = args.motors

    logbox = []
    analyzer = None
    if args.source == "freenect" and cfg.get("audio", True):
        from audio import AudioAnalyzer
        analyzer = AudioAnalyzer(cfg, log=lambda m: logbox and logbox[0].log(m))
    if sim:
        src = kinect_source.SimSource(cfg, pitch=args.start_pitch)
    elif args.source == "replay":
        src = kinect_source.ReplaySource(args.replay_file)
    else:
        src = kinect_source.FreenectSource(audio=analyzer)
    motors = motors_mod.create(cfg, cfg["motors"], args.port)
    app = App(cfg, src, motors, sim)
    logbox.append(app)
    app.audio = analyzer
    from speech import Speaker
    app.speaker = Speaker(cfg, app.log)
    app.ctl.mode = args.mode or cfg.get("start_mode", STOP)

    exit_code = [0]

    def on_signal(*_):
        app.running = False

    def on_restart(*_):
        # SIGHUP: Kinect'ni to'g'ri yopib chiqadi, systemd (Restart=on-failure) qayta ishga tushiradi.
        # sudo'siz yangilash: pkill -HUP -f kinect_robot/robot.py
        exit_code[0] = 75
        app.running = False
    signal.signal(signal.SIGINT, on_signal)
    try:
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGHUP, on_restart)
    except (AttributeError, ValueError):
        pass

    if args.video_image:
        from PIL import Image
        import numpy as np
        src.static_video = np.asarray(Image.open(args.video_image).convert("RGB").resize((640, 480)))
    if args.yolo:
        cfg["yolo"] = True
    src.start()
    from detector import Detector
    app.detector = Detector(app)
    if app.detector.enabled:
        app.detector.set_enabled(True)
    from markers import MarkerDetector
    app.markers = MarkerDetector(app)
    app.markers.start()
    if app.markers.enabled:
        app.log("AprilTag belgilari: yoqilgan (%s, %.0f sm)" % ("tag36h11", app.markers.tag_size * 100))
    if not args.no_web:
        from web import serve
        serve(app, cfg["web_host"], int(cfg["web_port"]))
        app.log("Veb-panel: http://<ushbu-qurilma-ip>:%d" % cfg["web_port"])
    app.log("Manba: %s, motorlar: %s, rejim: %s" % (args.source, motors.name, app.ctl.mode))
    if not app.speaker.available:
        app.log("Ovozli xabarlar: espeak-ng topilmadi (sudo apt install espeak-ng)")

    # Kinect tayyor bo'lgach - boshlang'ich optimal burchak
    t_start = time.time()
    sim_t = 0.0
    dt = 0.1
    tilt_init = False
    last_print = 0.0
    try:
        while app.running:
            if sim:
                src.step(dt, app.left, app.right)
                sim_t += dt
                now = sim_t
            else:
                now = time.time()
            if not tilt_init and src.ok and src.seq > 0:
                tilt_init = True
                app.say("Robot tayyor", "ready")
                if getattr(src, "audio_error", None):
                    app.log("Mikrofonlar: " + src.audio_error)
                elif getattr(src, "audio_on", False):
                    app.log("Mikrofonlar: 4 kanal, 16 kHz ishga tushdi")
                if cfg["auto_tilt"]:
                    t = app.ctl.request_tilt(app.ctl.optimal_tilt(), now)
                    if t is not None:          # None: motor cheklovi (paneldan yaqinda burilgan)
                        src.set_tilt(t)
                        app.log("Boshlang'ich kamera burchagi: %d°" % t)
            app.tick(now)
            if now - last_print >= 2.0:
                last_print = now
                p = app.per
                app.log("oldinda %.2f m | ko'r %.0f%% | pitch %.0f | %s | L=%d R=%d | %.1f FPS, tahlil %.0f ms"
                        % (p.front_dist, p.blind_ratio * 100, p.pitch, app.ctl.reason, app.left, app.right, app.fps, app.proc_ms))
            elapsed = (now if sim else time.time() - t_start)
            if args.seconds and elapsed >= args.seconds:
                break
            if not (sim and args.fast):
                time.sleep(dt if sim else 0.02)
            if not sim and src.error and not src.ok:
                app.log("Kinect xatosi: " + src.error + " - dastur qayta ishga tushadi")
                exit_code[0] = 3          # nol emas: systemd qayta ishga tushiradi
                break
    finally:
        app.running = False
        motors.drive(0, 0)
        motors.close()
        src.stop()
        if sim:
            app.log("SIMULYATSIYA YAKUNI: vaqt %.0f s, yurilgan masofa %.1f m, to'qnashuvlar %d, chuqurlikka tushish %d"
                    % (src.t, src.distance, src.collisions, src.fell))
    return exit_code[0]


if __name__ == "__main__":
    sys.exit(main())
