# -*- coding: utf-8 -*-
"""Veb boshqaruv paneli. Pi'da monitor yo'q - telefon yoki kompyuter brauzeridan
http://<pi-ip>:8080 orqali ochiladi. Faqat Python standart kutubxonasi + Pillow."""
import io
import json
import math
import threading
import time

try:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn
    from urllib.parse import urlparse, parse_qs
except ImportError:  # pragma: no cover
    raise

import numpy as np
from PIL import Image, ImageDraw

from perception import SECTORS, HALF_FOV, sector_angle, overlay_image

def _load_page():
    """Veb-panel sahifasi alohida faylda (panel.html) - tahrirlash oson."""
    import os
    with io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "panel.html"), encoding="utf-8") as f:
        return f.read()


PAGE = _load_page()


def _plot(arr, pts, col, r, ox, oy, sc):
    """(x, oldinga) nuqtalarini rasmga (2r+1)x(2r+1) kvadrat qilib qo'yadi."""
    if pts is None or len(pts) == 0:
        return
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    X = np.rint(ox + p[:, 0] * sc).astype(np.int32)
    Y = np.rint(oy - p[:, 1] * sc).astype(np.int32)
    h, w = arr.shape[:2]
    m = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    mask = np.zeros((h, w), bool)
    mask[Y[m], X[m]] = True
    if r:                                   # nuqtani kvadratga kengaytirish (siljitilgan nusxalar)
        big = mask.copy()
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                big[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] |= \
                    mask[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
        mask = big
    arr[mask] = col


_CFG_KEYS = ("stop_dist", "slow_dist", "robot_width", "max_range")


def snapshot(app):
    """Chizish uchun kerakli ma'lumotlarning nusxasi (asosiy jarayonda, ~1-2 ms)."""
    per = app.per
    with app.lock:
        s = {"labels": per.labels.copy(), "fwd": np.asarray(per.fwd, np.float32).copy(),
             "obst": np.asarray(per.obstacles, np.float32).copy(),
             "cliffs": np.asarray(per.cliffs, np.float32).copy(),
             "floor": np.asarray(per.floor_pts, np.float32).copy(),
             "sect": list(per.sector_dist), "front": float(per.front_dist)}
    s["cfg"] = dict((k, app.cfg[k]) for k in _CFG_KEYS)
    s["video_mode"] = app.src.video_mode
    s["video"] = app.src.video_frame() if app.src.video_mode in ("rgb", "ir") else None
    s["objects"] = app.objects() if hasattr(app, "objects") else []
    return s


def render_frame(app, view="depth"):
    """Bir jarayonda chizish (testlar va zaxira yo'l uchun)."""
    return render_snapshot(snapshot(app)).get(view)


def _render_worker(conn):
    """Alohida jarayon: snapshot qabul qiladi, JPEG qaytaradi. Python GIL'i bu jarayonda
    o'ziniki, shuning uchun chizish robotning tahliliga xalaqit bermaydi (Pi'ning boshqa yadrosida)."""
    import signal
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (AttributeError, ValueError):
        pass
    while True:
        try:
            s = conn.recv()
        except (EOFError, OSError):
            break
        if s is None:
            break
        try:
            conn.send(render_snapshot(s))
        except (BrokenPipeError, OSError):
            break
        except Exception:                  # noqa - chizish xatosi panelni to'xtatmasin
            conn.send(None)


class Renderer(object):
    """Veb-panel kadrlarini fonda tayyorlaydi. Kadr faqat kimdir panelni ko'rayotganda chiziladi;
    hamma brauzerlar bitta kadrni oladi; yangi kadr tayyor bo'lishi bilan oqimga yuboriladi."""

    def __init__(self, app, use_process=True):
        self.app = app
        self.fps = max(1.0, float(app.cfg.get("web_fps", 10)))
        self.cond = threading.Condition()
        self.frames, self.seq = {}, 0
        self.wanted = {}                       # ko'rinish -> oxirgi so'ralgan vaqt
        self.render_ms = 0.0
        self.proc = self.conn = None
        if use_process:
            self._start_process()
        t = threading.Thread(target=self._loop, name="web-render")
        t.daemon = True
        t.start()

    def _start_process(self):
        try:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")     # fork + ishlab turgan oqimlar xavfli
            self.conn, child = ctx.Pipe()
            self.proc = ctx.Process(target=_render_worker, args=(child,), name="web-render")
            self.proc.daemon = True
            self.proc.start()
            child.close()
        except Exception as e:                 # noqa
            self.app.log("Veb-panel: alohida jarayon ishga tushmadi (%s), shu jarayonda chiziladi" % e)
            self.proc = self.conn = None

    def _render(self, s):
        if self.conn is not None:
            try:
                self.conn.send(s)
                return self.conn.recv()        # kutish paytida GIL bo'shaydi
            except (EOFError, OSError, BrokenPipeError):
                self.app.log("Veb-panel: chizish jarayoni to'xtadi, qayta ishga tushirilmoqda")
                self._start_process()
                return None
        return render_snapshot(s)

    def _loop(self):
        period = 1.0 / self.fps
        last_app_seq = None
        while self.app.running:
            now = time.time()
            views = tuple(v for v, t in list(self.wanted.items()) if now - t < 3.0)
            if not views:                              # hech kim ko'rmayapti - chizmaymiz
                time.sleep(0.1)
                continue
            app_seq = getattr(self.app, "last_seq", None)
            video = self.app.src.video_mode in ("rgb", "ir")
            if app_seq == last_app_seq and not video:  # yangi chuqurlik kadri yo'q
                time.sleep(0.01)
                continue
            t0 = time.time()
            s = snapshot(self.app)
            s["views"] = views
            frames = self._render(s)
            self.render_ms = self.render_ms * 0.8 + (time.time() - t0) * 1000 * 0.2
            last_app_seq = app_seq
            if frames:
                with self.cond:
                    self.frames.update(frames)
                    if not video:
                        self.frames.pop("camera", None)
                    self.seq += 1
                    self.cond.notify_all()
            time.sleep(max(0.005, period - (time.time() - t0)))
        if self.conn is not None:
            try:
                self.conn.send(None)
            except Exception:                  # noqa
                pass

    def get(self, view="depth", after_seq=-1, timeout=1.0):
        """after_seq dan yangi kadrni kutadi. (seq, jpeg) qaytaradi.
        Rangli kamera o'chiq bo'lsa 'camera' o'rniga chuqurlik ko'rinishi beriladi."""
        self.wanted[view] = time.time()
        if view == "camera" and self.app.src.video_mode not in ("rgb", "ir"):
            self.wanted["depth"] = time.time()
        with self.cond:
            if self.seq <= after_seq or not self.frames:
                self.cond.wait(timeout)
            jpg = self.frames.get(view) or (self.frames.get("depth") if view == "camera" else None)
            return self.seq, jpg


# Guruh ranglari (UI bilan bir xil): tirik - qizil, transport - sariq, mebel - ko'k, predmet - binafsha
GROUP_COLORS = {"tirik": (255, 77, 94), "transport": (255, 196, 61), "mebel": (77, 166, 255), "predmet": (176, 128, 255)}
_fonts = {}


def _font(size):
    if size not in _fonts:
        f = None
        try:
            from PIL import ImageFont
            for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf"):
                try:
                    f = ImageFont.truetype(name, size)
                    break
                except (IOError, OSError):
                    continue
            if f is None:
                try:
                    f = ImageFont.load_default(size=size)
                except TypeError:
                    f = ImageFont.load_default()
        except Exception:                      # noqa
            f = None
        _fonts[size] = f
    return _fonts[size]


def _jpeg(img, q=72):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _label(d, xy, text, col, font, anchor_bottom=True):
    """Rangli fonli yozuv (ramka tepasida)."""
    x, y = xy
    try:
        l, t, r, b = d.textbbox((0, 0), text, font=font)
    except Exception:                          # noqa
        l, t, r, b = 0, 0, 6 * len(text), 11
    tw, th = r - l, b - t
    y0 = max(0, y - th - 6 if anchor_bottom else y)
    d.rectangle([x, y0, x + tw + 8, y0 + th + 6], fill=col)
    d.text((x + 4 - l, y0 + 3 - t), text, fill=(12, 14, 18), font=font)


def render_camera(vid, objects, mode):
    """Rangli (yoki IR) kadr + YOLO ramkalari va masofalar."""
    img = Image.fromarray(vid).resize((480, 360), Image.BILINEAR)
    if not objects:
        return img
    d = ImageDraw.Draw(img)
    font = _font(14)
    W, H = img.size
    for o in objects:
        x, y, w, h = o["box"]
        x0, y0, x1, y1 = x * W, y * H, (x + w) * W, (y + h) * H
        col = GROUP_COLORS.get(o["group"], (200, 200, 200))
        d.rectangle([x0, y0, x1, y1], outline=col, width=3)
        txt = o["uz"] + (" %.1f m" % o["dist"] if o.get("dist") is not None else "")
        _label(d, (x0, y0), txt, col, font)
    return img


def render_depth(s):
    return Image.fromarray(overlay_image(s["labels"], s["fwd"])).resize((480, 360), Image.NEAREST)


def render_map(s):
    obst, cliffs, floor, sect, front, cfg = (s["obst"], s["cliffs"], s["floor"], s["sect"], s["front"], s["cfg"])
    W, H = 480, 360
    mp = Image.new("RGB", (W, H), (17, 20, 27))
    d = ImageDraw.Draw(mp)
    rng, sc = 4.0, 82.0
    ox, oy = W // 2, H - 14

    def P(x, f):
        return ox + x * sc, oy - f * sc

    stop_d, slow_d = cfg["stop_dist"], cfg["slow_dist"]
    step = 2 * HALF_FOV / SECTORS
    for i, dist in enumerate(sect):
        rr = min(dist, rng) * sc
        if rr < 2:
            continue
        col = (92, 28, 38) if dist < stop_d else (88, 70, 22) if dist < slow_d else (20, 62, 44)
        a0 = -90 + sector_angle(i) - step / 2
        d.pieslice([ox - rr, oy - rr, ox + rr, oy + rr], a0, a0 + step, fill=col)
    for r in (1, 2, 3, 4):
        rr = r * sc
        d.arc([ox - rr, oy - rr, ox + rr, oy + rr], 180, 360, fill=(52, 58, 72))
    # Nuqtalar minglab bo'ladi - numpy bilan bir martada (PIL bilan bittalab Pi 3'da ~200 ms)
    arr = np.asarray(mp).copy()
    _plot(arr, floor, (40, 160, 90), 0, ox, oy, sc)
    _plot(arr, obst, (255, 120, 60), 1, ox, oy, sc)
    _plot(arr, cliffs, (220, 60, 255), 1, ox, oy, sc)
    mp = Image.fromarray(arr)
    d = ImageDraw.Draw(mp)
    small = _font(12)
    for r in (1, 2, 3):
        d.text((ox + 4, oy - r * sc - 14), "%d m" % r, fill=(110, 118, 135), font=small)
    a = math.radians(HALF_FOV)
    d.line([P(0, 0), P(math.sin(a) * rng, math.cos(a) * rng)], fill=(80, 88, 104))
    d.line([P(0, 0), P(-math.sin(a) * rng, math.cos(a) * rng)], fill=(80, 88, 104))
    hw = cfg["robot_width"] / 2.0
    if front < cfg["max_range"]:
        d.line([P(-hw - 0.1, front), P(hw + 0.1, front)], fill=(255, 70, 80), width=4)
    rr = 0.8 * sc
    d.arc([ox - rr, oy - rr, ox + rr, oy + rr], 180 + 61.5, 180 + 118.5, fill=(170, 160, 40))
    # YOLO predmetlari xaritada
    font = _font(13)
    placed = []                                 # yozuvlar bir-birining ustiga tushmasin
    for o in s.get("objects") or []:
        if o.get("x") is None or o.get("fwd") is None or o["fwd"] > rng + 0.3:
            continue
        X, Y = P(o["x"], o["fwd"])
        col = GROUP_COLORS.get(o["group"], (200, 200, 200))
        d.ellipse([X - 7, Y - 7, X + 7, Y + 7], fill=col, outline=(12, 14, 18), width=2)
        box = (X + 9, Y - 12, X + 9 + 9 * len(o["uz"]) + 8, Y + 8)
        if any(not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]) for b in placed):
            continue
        placed.append(box)
        _label(d, (X + 9, Y + 8), o["uz"], col, font)
    d.rounded_rectangle([ox - hw * sc, oy - 6, ox + hw * sc, oy + 10], radius=4, fill=(64, 156, 255)) \
        if hasattr(d, "rounded_rectangle") else d.rectangle([ox - hw * sc, oy - 6, ox + hw * sc, oy + 10], fill=(64, 156, 255))
    d.text((8, H - 20), "CHAP", fill=(120, 128, 145), font=small)
    d.text((W - 42, H - 20), "O'NG", fill=(120, 128, 145), font=small)
    return mp


def render_snapshot(s):
    """Ko'rinishlar alohida JPEG: {'depth', 'map', 'camera'}. Faqat so'ralganlari chiziladi."""
    views = s.get("views") or ("depth", "map", "camera")
    out = {}
    if "depth" in views:
        out["depth"] = _jpeg(render_depth(s))
    if "map" in views:
        out["map"] = _jpeg(render_map(s))
    if "camera" in views and s.get("video") is not None:
        out["camera"] = _jpeg(render_camera(s["video"], s.get("objects"), s.get("video_mode")))
    return out


def _view(u):
    v = parse_qs(u.query).get("v", ["depth"])[0]
    return v if v in ("depth", "map", "camera") else "depth"


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(app, host="0.0.0.0", port=8080):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/status":
                self._send(200, json.dumps(app.status()).encode("utf-8"), "application/json")
            elif u.path == "/cmd":
                q = dict((k, v[0]) for k, v in parse_qs(u.query).items())
                self._send(200, json.dumps(app.command(q)).encode("utf-8"), "application/json")
            elif u.path == "/frame.jpg":
                _, jpg = renderer.get(_view(u), -1, timeout=2.0)
                self._send(200 if jpg else 503, jpg or b"kadr hali yo'q", "image/jpeg" if jpg else "text/plain")
            elif u.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    seq = -1
                    view = _view(u)
                    while app.running:
                        # yangi kadr tayyor bo'lishi bilan yuboriladi - qo'shimcha kutish yo'q
                        new_seq, jpg = renderer.get(view, seq, timeout=1.0)
                        if jpg is None or new_seq == seq:
                            continue
                        seq = new_seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                         str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                self._send(404, b"not found", "text/plain")

    renderer = Renderer(app, use_process=bool(app.cfg.get("web_render_process", True)))
    app.renderer = renderer
    srv = _Server((host, port), Handler)
    t = threading.Thread(target=srv.serve_forever, name="web")
    t.daemon = True
    t.start()
    return srv
