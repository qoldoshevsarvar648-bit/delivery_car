# -*- coding: utf-8 -*-
"""YOLOv8 bilan predmetlarni tanish (rangli kamera) + Kinect chuqurligidan masofa.

- Model: yolov8n.onnx (COCO, 80 sinf), OpenCV DNN orqali - Pi'da PyTorch kerak emas.
- Alohida jarayonda ishlaydi: Pi 3 da ~1 s/kadr bo'lsa ham robotning to'siqdan qochishi
  (chuqurlik tahlili) sekinlashmaydi. Xavfsizlik baribir chuqurlik sensorida.
- Har bir topilgan predmetga chuqurlik kadridan masofa va yo'nalish qo'shiladi.
"""
import math
import os
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# COCO sinflari: (inglizcha, o'zbekcha)
COCO = [
    ("person", "odam"), ("bicycle", "velosiped"), ("car", "mashina"), ("motorcycle", "mototsikl"),
    ("airplane", "samolyot"), ("bus", "avtobus"), ("train", "poyezd"), ("truck", "yuk mashinasi"),
    ("boat", "qayiq"), ("traffic light", "svetofor"), ("fire hydrant", "o't o'chirish krani"),
    ("stop sign", "STOP belgisi"), ("parking meter", "parkovka hisoblagichi"), ("bench", "skameyka"),
    ("bird", "qush"), ("cat", "mushuk"), ("dog", "it"), ("horse", "ot"), ("sheep", "qo'y"),
    ("cow", "sigir"), ("elephant", "fil"), ("bear", "ayiq"), ("zebra", "zebra"), ("giraffe", "jirafa"),
    ("backpack", "ryukzak"), ("umbrella", "soyabon"), ("handbag", "sumka"), ("tie", "galstuk"),
    ("suitcase", "chamadon"), ("frisbee", "frisbi"), ("skis", "chang'i"), ("snowboard", "snoubord"),
    ("sports ball", "to'p"), ("kite", "varrak"), ("baseball bat", "beysbol tayoqchasi"),
    ("baseball glove", "beysbol qo'lqopi"), ("skateboard", "skeytbord"), ("surfboard", "surf taxtasi"),
    ("tennis racket", "tennis raketkasi"), ("bottle", "shisha"), ("wine glass", "qadah"), ("cup", "piyola"),
    ("fork", "sanchqi"), ("knife", "pichoq"), ("spoon", "qoshiq"), ("bowl", "kosa"), ("banana", "banan"),
    ("apple", "olma"), ("sandwich", "sendvich"), ("orange", "apelsin"), ("broccoli", "brokkoli"),
    ("carrot", "sabzi"), ("hot dog", "hot-dog"), ("pizza", "pitsa"), ("donut", "donut"), ("cake", "tort"),
    ("chair", "stul"), ("couch", "divan"), ("potted plant", "gul tuvak"), ("bed", "karavot"),
    ("dining table", "stol"), ("toilet", "unitaz"), ("tv", "televizor"), ("laptop", "noutbuk"),
    ("mouse", "sichqoncha"), ("remote", "pult"), ("keyboard", "klaviatura"), ("cell phone", "telefon"),
    ("microwave", "mikroto'lqinli pech"), ("oven", "pech"), ("toaster", "toster"), ("sink", "rakovina"),
    ("refrigerator", "muzlatkich"), ("book", "kitob"), ("clock", "soat"), ("vase", "vaza"),
    ("scissors", "qaychi"), ("teddy bear", "o'yinchoq ayiq"), ("hair drier", "fen"), ("toothbrush", "tish cho'tkasi"),
]

# Guruhlar: veb-panel ranglari va robot xatti-harakati uchun
LIVING = {"person", "cat", "dog", "bird", "horse", "sheep", "cow", "bear", "elephant", "zebra", "giraffe"}
VEHICLE = {"bicycle", "car", "motorcycle", "bus", "train", "truck", "boat", "airplane"}
FURNITURE = {"chair", "couch", "bed", "dining table", "bench", "toilet", "potted plant", "refrigerator", "oven", "sink", "tv"}


def group_of(name):
    if name in LIVING:
        return "tirik"
    if name in VEHICLE:
        return "transport"
    if name in FURNITURE:
        return "mebel"
    return "predmet"


# Kinect v1: rangli kamera fokusi ~525 px, chuqurlikniki ~571 px (640x480).
# Rangli kadrdagi nuqtani chuqurlik kadriga taxminan o'tkazish uchun markaz atrofida masshtab.
F_RGB = 525.0
F_DEPTH = 571.26


# ---------------------------------------------------------------------------
# Alohida jarayon: OpenCV DNN bilan YOLOv8 xulosasi
def _letterbox(frame, size):
    import cv2
    H, W = size
    h0, w0 = frame.shape[:2]
    s = min(W / float(w0), H / float(h0))
    nw, nh = int(round(w0 * s)), int(round(h0 * s))
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((H, W, 3), 114, np.uint8)
    px, py = (W - nw) // 2, (H - nh) // 2
    canvas[py:py + nh, px:px + nw] = img
    return canvas, s, px, py


def infer(net, frame, size, conf_thr=0.35, nms_thr=0.45):
    """frame: RGB uint8 (h, w, 3). Natija: [(sinf, ishonch, x, y, w, h)] asl kadr pikselida."""
    import cv2
    canvas, s, px, py = _letterbox(frame, size)
    H, W = size
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (W, H), swapRB=False, crop=False)
    net.setInput(blob)
    out = net.forward()
    o = np.squeeze(out, 0)
    if o.shape[0] < o.shape[1]:          # (84, N) -> (N, 84)
        o = o.T
    scores = o[:, 4:]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(cls)), cls]
    m = conf >= conf_thr
    if not m.any():
        return []
    o, cls, conf = o[m], cls[m], conf[m]
    w, h = o[:, 2] / s, o[:, 3] / s
    x = (o[:, 0] - px) / s - w / 2
    y = (o[:, 1] - py) / s - h / 2
    boxes = np.stack([x, y, w, h], 1)
    blist = boxes.round().astype(int).tolist()
    clist = conf.astype(float).tolist()
    if hasattr(cv2.dnn, "NMSBoxesBatched"):
        idx = cv2.dnn.NMSBoxesBatched(blist, clist, cls.astype(int).tolist(), conf_thr, nms_thr)
    else:
        idx = cv2.dnn.NMSBoxes(blist, clist, conf_thr, nms_thr)
    idx = np.array(idx).reshape(-1)
    fh, fw = frame.shape[:2]
    res = []
    for i in idx[:30]:
        bx, by, bw, bh = boxes[i]
        x0, y0 = max(0.0, bx), max(0.0, by)
        x1, y1 = min(float(fw), bx + bw), min(float(fh), by + bh)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        res.append((int(cls[i]), float(conf[i]), float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
    return res


def _worker(conn, model_path, size, conf_thr, nms_thr, threads):
    import signal
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (AttributeError, ValueError):
        pass
    try:
        os.nice(10)          # robotning xavfsizlik tahlili har doim ustun bo'lsin (Linux)
    except (AttributeError, OSError):
        pass
    try:
        import cv2
        cv2.setNumThreads(int(threads))
        net = cv2.dnn.readNetFromONNX(model_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        infer(net, np.zeros((480, 640, 3), np.uint8), size, conf_thr, nms_thr)   # isitish
        conn.send(("ready", None, 0.0))
    except Exception as e:                   # noqa
        conn.send(("error", "%s: %s" % (type(e).__name__, e), 0.0))
        return
    while True:
        try:
            frame = conn.recv()
        except (EOFError, OSError):
            break
        if frame is None:
            break
        t0 = time.time()
        try:
            dets = infer(net, frame, size, conf_thr, nms_thr)
            conn.send(("ok", dets, (time.time() - t0) * 1000))
        except (BrokenPipeError, OSError):
            break
        except Exception as e:               # noqa
            conn.send(("error", "%s: %s" % (type(e).__name__, e), 0.0))


# ---------------------------------------------------------------------------
def locate(box, depth_mm, pitch_deg, cfg):
    """Rangli kadrdagi ramka -> (masofa m, x m (+ o'ng), oldinga m). Chuqurlik yo'q bo'lsa None."""
    if depth_mm is None:
        return None
    x, y, w, h = box
    k = F_DEPTH / F_RGB
    # ramkaning markaziy qismi (chekkalarida fon bo'ladi)
    cx, cy = x + w / 2.0, y + h / 2.0
    hw, hh = w * 0.25, h * 0.25
    u0, u1 = 320 + (cx - hw - 320) * k, 320 + (cx + hw - 320) * k
    v0, v1 = 240 + (cy - hh - 240) * k, 240 + (cy + hh - 240) * k
    u0, u1 = int(max(0, min(639, u0))), int(max(1, min(640, u1)))
    v0, v1 = int(max(0, min(479, v0))), int(max(1, min(480, v1)))
    if u1 - u0 < 1 or v1 - v0 < 1:
        return None
    patch = depth_mm[v0:v1:2, u0:u1:2]
    vals = patch[(patch > 0) & (patch < 8000)]
    if vals.size < 8:
        return None
    z = float(np.percentile(vals, 30)) * 0.001     # predmetning yaqin qismi, shovqinga chidamli
    uc, vc = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    mirror = -1.0 if cfg.get("mirror") else 1.0
    xm = mirror * (uc - 320) / F_DEPTH * z
    ym = (240 - vc) / F_DEPTH * z
    p = math.radians(pitch_deg)
    fwd = z * math.cos(p) - ym * math.sin(p)
    return math.sqrt(xm * xm + fwd * fwd), xm, fwd


class Detector(object):
    """Asosiy jarayondagi mijoz: rangli kadrni ishchi jarayonga yuboradi, natijani masofa bilan saqlaydi."""

    def __init__(self, app):
        self.app = app
        cfg = app.cfg
        self.model = os.path.join(HERE, cfg.get("yolo_model", "models/yolov8n.onnx"))
        self.size = tuple(cfg.get("yolo_size", [256, 320]))
        self.conf = float(cfg.get("yolo_conf", 0.35))
        self.enabled = bool(cfg.get("yolo", False))
        # Masofaviy rejim: YOLO kompyuterda (pc/yolo_server.py). Bo'sh bo'lsa - Pi'ning o'zida.
        self.server = (cfg.get("yolo_server") or "").strip().rstrip("/")
        self.max_fps = float(cfg.get("yolo_max_fps", 5))
        self.rtt = 0.0
        self.state = "o'chiq"
        self.error = None
        self.detections = []
        self.ms = 0.0
        self.fps = 0.0
        self.updated = 0.0
        self._lock = threading.Lock()
        self.conn = self.proc = None
        t = threading.Thread(target=self._loop, name="yolo")
        t.daemon = True
        t.start()

    def available(self):
        return bool(self.server) or os.path.exists(self.model)

    def _remote(self, frame):
        """Kadrni kompyuterdagi serverga yuboradi. (natijalar, server_ms) qaytaradi."""
        import io
        import json
        from urllib.request import Request, urlopen
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, "JPEG", quality=80)
        req = Request(self.server + "/detect", data=buf.getvalue(), headers={"Content-Type": "image/jpeg"})
        t0 = time.time()
        with urlopen(req, timeout=2.0) as r:
            res = json.loads(r.read().decode("utf-8"))
        rtt = (time.time() - t0) * 1000
        self.rtt = rtt if self.rtt == 0 else self.rtt * 0.7 + rtt * 0.3
        return [tuple(d) for d in res.get("dets", [])], float(res.get("ms", 0.0))

    def _publish(self, payload, frame, depth, pitch):
        fh, fw = frame.shape[:2]
        dets = []
        for c, conf, x, y, w, h in payload:
            c = int(c)
            name, uz = COCO[c] if 0 <= c < len(COCO) else (str(c), str(c))
            loc = locate((x, y, w, h), depth, pitch, self.app.cfg)
            dets.append({
                "name": name, "uz": uz, "group": group_of(name), "conf": round(float(conf), 2),
                "box": [round(x / fw, 4), round(y / fh, 4), round(w / fw, 4), round(h / fh, 4)],
                "dist": round(loc[0], 2) if loc else None,
                "x": round(loc[1], 2) if loc else None,
                "fwd": round(loc[2], 2) if loc else None,
            })
        dets.sort(key=lambda d: d["dist"] if d["dist"] is not None else 99)
        with self._lock:
            self.detections = dets
            self.updated = time.time()

    def set_enabled(self, on):
        self.enabled = bool(on)
        if on and self.app.src.video_mode != "rgb":
            self.app.src.set_video("rgb")        # YOLO rangli kadrda ishlaydi
        if not on:
            with self._lock:
                self.detections = []
            self.state = "o'chiq"

    def _start(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, name="yolo",
                                args=(child, self.model, self.size, self.conf, 0.45,
                                      int(self.app.cfg.get("yolo_threads", 3))))
        self.proc.daemon = True
        self.proc.start()
        child.close()
        self.state = "model yuklanmoqda"
        kind, payload, _ = self.conn.recv()
        if kind != "ready":
            raise RuntimeError(payload)
        self.state = "ishlayapti"
        self.app.log("YOLO tayyor: %s, kirish %dx%d" % (os.path.basename(self.model), self.size[1], self.size[0]))

    def _stop(self):
        if self.conn is not None:
            try:
                self.conn.send(None)
            except Exception:                    # noqa
                pass
        if self.proc is not None:
            self.proc.join(2)
        self.conn = self.proc = None

    def _loop(self):
        last = None
        n, t_fps = 0, time.time()
        while self.app.running:
            if not self.enabled:
                if self.proc is not None:
                    self._stop()
                time.sleep(0.2)
                continue
            if not self.available():
                self.state = "model topilmadi: " + os.path.relpath(self.model, HERE)
                time.sleep(1.0)
                continue
            try:
                if self.proc is None and not self.server:
                    self._start()
                src = self.app.src
                if src.video_mode != "rgb":
                    self.state = "rangli kamera o'chiq"
                    time.sleep(0.2)
                    continue
                frame = src.video_frame()
                if frame is None or frame is last:
                    time.sleep(0.02)
                    continue
                last = frame
                depth, _, _ = src.latest()
                pitch = src.pitch
                t_start = time.time()
                if self.server:
                    try:
                        payload, ms = self._remote(frame)
                    except Exception as e:           # noqa - server o'chiq / tarmoq yo'q
                        if self.state != "kompyuter javob bermayapti":
                            self.app.log("YOLO serveri javob bermayapti (%s): %s" % (self.server, e))
                        self.state = "kompyuter javob bermayapti"
                        time.sleep(2.0)
                        continue
                else:
                    self.conn.send(frame)
                    kind, payload, ms = self.conn.recv()
                    if kind != "ok":
                        self.state = "xato: %s" % payload
                        continue
                if self.state != "ishlayapti" and self.server:
                    self.app.log("YOLO serveriga ulandi: %s" % self.server)
                self.state = "ishlayapti"
                self.ms = ms if self.ms == 0 else self.ms * 0.7 + ms * 0.3
                self._publish(payload, frame, depth, pitch)
                if self.server:                      # Pi protsessorini asrash: kadr/s cheklovi
                    time.sleep(max(0.0, 1.0 / max(0.5, self.max_fps) - (time.time() - t_start)))
                n += 1
                if time.time() - t_fps >= 2.0:
                    self.fps = n / (time.time() - t_fps)
                    n, t_fps = 0, time.time()
            except (EOFError, OSError, BrokenPipeError) as e:
                self.state = "jarayon to'xtadi, qayta ishga tushirilmoqda"
                self.app.log("YOLO jarayoni to'xtadi: %s" % e)
                self._stop()
                time.sleep(1.0)
            except Exception as e:               # noqa
                self.error = str(e)
                self.state = "xato: %s" % e
                self.app.log("YOLO xatosi: %s" % e)
                self._stop()
                time.sleep(3.0)
        self._stop()

    def current(self, max_age=None):
        """Yangi (eskirmagan) natijalar ro'yxati. YOLO sekin bo'lsa (Pi 3) natija keyingisigacha turadi."""
        if max_age is None:
            max_age = max(2.5, 2.0 * self.ms / 1000.0 + 0.5)
        with self._lock:
            if time.time() - self.updated > max_age:
                return []
            return list(self.detections)

    def status(self):
        return {"enabled": self.enabled, "state": self.state, "ms": round(self.ms), "fps": round(self.fps, 2),
                "available": self.available(), "where": "kompyuter" if self.server else "Pi",
                "rtt": round(self.rtt)}
