# -*- coding: utf-8 -*-
"""4K kameradan MediaMTX RTSP/WebRTC ga yengil H.264 oqim uzatuvchi.

MediaMTX (127.0.0.1:8554) va ffmpeg mavjud bo'lsa ishlaydi; aks holda panel
avtomatik ravishda yengil MJPEG preview'ga o'tadi.
"""
import shutil
import socket
import subprocess
import threading
import time


def _tcp_open(host, port, timeout=0.6):
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


class H264Publisher:
    """ffmpeg orqali cam4k kadrlarini RTSP -> MediaMTX WebRTC ga yuboradi."""

    def __init__(self, cam, rtsp_host="127.0.0.1", rtsp_port=8554, webrtc_port=8889,
                 path="cam4k", fps=20, encoder="auto"):
        self.cam = cam
        self.rtsp_host = rtsp_host
        self.rtsp_port = int(rtsp_port)
        self.webrtc_port = int(webrtc_port)
        self.path = path
        self.fps = int(fps)
        self.preferred_encoder = encoder
        self.encoder = None
        self.available = False
        self.publishing = False
        self.error = None
        self.running = False
        self._thread = None
        self._proc = None
        self._lock = threading.Lock()

    def _pick_encoder(self):
        if self.preferred_encoder not in ("auto", "", None):
            return self.preferred_encoder
        if not shutil.which("ffmpeg"):
            return None
        try:
            out = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True,
                                          stderr=subprocess.DEVNULL, timeout=5)
        except Exception:
            return None
        if "h264_v4l2m2m" in out:
            return "h264_v4l2m2m"
        if "libx264" in out:
            return "libx264"
        return None

    def _ffmpeg_cmd(self, encoder):
        url = f"rtsp://{self.rtsp_host}:{self.rtsp_port}/{self.path}"
        base = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(self.fps), "-i", "-",
            "-an", "-vf", "scale='min(1280,iw)':-2", "-pix_fmt", "yuv420p",
            "-c:v", encoder,
        ]
        if encoder == "h264_v4l2m2m":
            enc_args = ["-b:v", "2200k", "-g", str(self.fps), "-bf", "0"]
        else:
            enc_args = [
                "-preset", "ultrafast", "-tune", "zerolatency",
                "-profile:v", "baseline", "-b:v", "1800k", "-maxrate", "2400k",
                "-bufsize", "1800k", "-g", str(self.fps),
            ]
        return base + enc_args + ["-f", "rtsp", "-rtsp_transport", "tcp", url]

    def start(self):
        self.encoder = self._pick_encoder()
        if not self.encoder:
            self.error = "ffmpeg/H.264 topilmadi"
            return False
        self.running = True
        self._thread = threading.Thread(target=self._run, name="h264-pub", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self.running = False
        self._kill_proc()
        if self._thread:
            self._thread.join(2.5)

    def _kill_proc(self):
        with self._lock:
            p = self._proc
            self._proc = None
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:
                pass
            try:
                p.terminate()
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self.publishing = False

    def _run(self):
        tried_fallback = False
        while self.running:
            if not _tcp_open(self.rtsp_host, self.rtsp_port):
                self.available = False
                self.publishing = False
                self.error = "MediaMTX RTSP ulanmadi"
                time.sleep(2.0)
                continue
            self.available = True
            if not self.cam or not self.cam.ok:
                time.sleep(0.3)
                continue
            cmd = self._ffmpeg_cmd(self.encoder)
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            except Exception as ex:
                self.error = str(ex)
                time.sleep(2.0)
                continue
            with self._lock:
                self._proc = proc
            self.publishing = True
            self.error = None

            last_seq = -1
            interval = 1.0 / max(1, self.fps)
            next_t = time.monotonic()
            sent = 0
            try:
                while self.running and proc.poll() is None and self.cam.ok:
                    data, seq = self.cam.preview_jpeg(max_w=1280, quality=76)
                    if data is None:
                        time.sleep(0.03)
                        continue
                    # Repeat latest frame at steady framerate so WebRTC never stalls
                    proc.stdin.write(data)
                    proc.stdin.flush()
                    if seq != last_seq:
                        last_seq = seq
                    sent += 1
                    next_t += interval
                    delay = next_t - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_t = time.monotonic()
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                rc = proc.poll()
                err_txt = ""
                try:
                    if proc.stderr:
                        err_txt = proc.stderr.read(400).decode("utf-8", "replace").strip()
                except Exception:
                    pass
                self._kill_proc()
                # If hardware encoder fails early, fall back automatically to libx264
                if rc not in (None, 0) and sent < 40 and self.encoder == "h264_v4l2m2m" and not tried_fallback:
                    tried_fallback = True
                    self.encoder = "libx264"
                    self.error = "h264_v4l2m2m ishlamadi — libx264 ga o'tildi"
                    continue
                if err_txt:
                    self.error = err_txt
            if self.running:
                time.sleep(1.0)

    def status(self):
        return {
            "enabled": bool(self.available and self.publishing),
            "available": bool(self.available),
            "port": self.webrtc_port,
            "path": self.path,
            "encoder": self.encoder,
            "error": self.error,
        }
