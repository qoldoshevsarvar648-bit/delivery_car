# -*- coding: utf-8 -*-
"""YOLO serveri - kompyuterda ishlaydi, Pi esa rangli kadrni shu yerga yuboradi.

Pi 3 (32-bit OS) da YOLO ~6 s/kadr ishlaydi; kompyuterda esa ~20-40 ms.
Robot xavfsizligi bunga bog'liq emas: server o'chsa, Pi chuqurlik sensori bilan ishlashda davom etadi.

Ishga tushirish (Windows):
    py yolo_server.py                 # 0.0.0.0:8765, models/yolo11n_640.onnx (yo'q bo'lsa yolov8n_640)
    py yolo_server.py --port 8765 --model models/yolov8n_640.onnx --size 480 640

YOLO11n modelini qayta eksport qilish (kompyuterda, bir marta):
    pip install ultralytics
    yolo export model=yolo11n.pt format=onnx imgsz=480,640 opset=12 simplify=True
    -> yolo11n.onnx ni models/yolo11n_640.onnx deb saqlang
Kerak: Python 3 + numpy + opencv-python (pip install numpy opencv-python)
Birinchi ishga tushganda Windows "Firewall" ruxsat so'raydi - "Private networks" (uy tarmog'i) ni tanlang.

API:
    GET  /            -> {"ok": true, "model": ..., "size": [h, w]}
    POST /detect      (tana: JPEG) -> {"dets": [[sinf, ishonch, x, y, w, h], ...], "ms": 23.1}
                      koordinatalar yuborilgan rasm pikselida
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "kinect_robot"))

import cv2                      # noqa: E402
import numpy as np              # noqa: E402
import detector as D            # noqa: E402  (infer() va COCO nomlari Pi bilan bir xil)

MAX_BODY = 4 * 1024 * 1024


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description="Kinect Robot uchun YOLO serveri")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    v11 = os.path.join(HERE, "models", "yolo11n_640.onnx")
    ap.add_argument("--model", default=v11 if os.path.exists(v11) else os.path.join(HERE, "models", "yolov8n_640.onnx"))
    ap.add_argument("--size", type=int, nargs=2, default=[480, 640], metavar=("H", "W"),
                    help="model kirish o'lchami (eksport qilinganidek)")
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    net = cv2.dnn.readNetFromONNX(args.model)
    size = tuple(args.size)
    lock = threading.Lock()
    D.infer(net, np.zeros((480, 640, 3), np.uint8), size)          # isitish
    stats = {"n": 0, "ms": 0.0, "last": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json(200, {"ok": True, "model": os.path.basename(args.model), "size": list(size),
                             "frames": stats["n"], "ms": round(stats["ms"], 1), "last_client": stats["last"]})

        def do_POST(self):
            if self.path.split("?")[0] != "/detect":
                return self._json(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json(400, {"error": "rasm yo'q yoki juda katta"})
            data = self.rfile.read(n)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return self._json(400, {"error": "JPEG o'qilmadi"})
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t0 = time.time()
            with lock:                          # cv2.dnn.Net bir vaqtda bitta so'rov
                dets = D.infer(net, rgb, size, args.conf)
            ms = (time.time() - t0) * 1000
            stats["n"] += 1
            stats["ms"] = ms if stats["n"] == 1 else stats["ms"] * 0.9 + ms * 0.1
            stats["last"] = self.client_address[0]
            self._json(200, {"dets": [[c, round(cf, 3), round(x, 1), round(y, 1), round(w, 1), round(h, 1)]
                                      for c, cf, x, y, w, h in dets], "ms": round(ms, 1)})

    srv = Server((args.host, args.port), Handler)
    print("YOLO serveri: http://%s:%d  (model %s, kirish %dx%d)" % (args.host, args.port,
          os.path.basename(args.model), size[1], size[0]))
    print("Pi'dagi config.json: \"yolo_server\": \"http://<shu-kompyuter-ip>:%d\"" % args.port)
    sys.stdout.flush()
    try:
        last = 0
        t = threading.Thread(target=srv.serve_forever)
        t.daemon = True
        t.start()
        while True:
            time.sleep(10)
            if stats["n"] != last:
                print(time.strftime("%H:%M:%S"), "kadrlar: %d, o'rtacha %.0f ms, mijoz %s" % (stats["n"], stats["ms"], stats["last"]))
                sys.stdout.flush()
                last = stats["n"]
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
