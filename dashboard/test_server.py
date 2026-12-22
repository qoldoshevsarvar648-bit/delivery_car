# -*- coding: utf-8 -*-
"""LiDAR himoyasi va yurish buyruqlari testlari (kamera ham, ESP32 ham shart emas).
Ishga tushirish:  python test_server.py"""
import os
import random
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server import EspBridge, LidarGuard, SafetyLoop   # noqa: E402
from mission import Mission                            # noqa: E402
from route import RouteMap                             # noqa: E402

DT = 0.12


def frame(front=4.0, blind=0.4, cliff=4.0):
    return {"front": front, "blind": blind, "cliff": cliff}


class GuardTest(unittest.TestCase):
    def run_guard(self, frames, guard=None, t0=100.0):
        g = guard or LidarGuard()
        return [g.update(dict(f, seq=i), 0.85, 1.5, t0 + i * DT) for i, f in enumerate(frames)]

    def flips(self, scales):
        return sum(1 for a, b in zip(scales, scales[1:]) if a != b)

    def test_noise_at_threshold_does_not_oscillate(self):
        rnd = random.Random(1)
        s = self.run_guard([frame(0.85 + rnd.uniform(-0.03, 0.03)) for _ in range(100)])
        self.assertLessEqual(self.flips(s), 1)
        self.assertEqual(s[-1], 0.0)

    def test_single_bad_frames_do_not_stop(self):
        s = self.run_guard([frame(0.8 if i % 10 == 5 else 4.0) for i in range(60)])
        self.assertEqual(set(s), {1.0})

    def test_real_obstacle_stops_on_second_frame(self):
        s = self.run_guard([frame()] * 5 + [frame(0.7)] * 2)
        self.assertEqual(s[-1], 0.0)

    def test_resumes_after_path_clears(self):
        s = self.run_guard([frame()] * 5 + [frame(0.7)] * 5 + [frame()] * 12)
        self.assertEqual(s[9], 0.0)
        self.assertEqual(s[-1], 1.0)
        self.assertEqual(self.flips(s), 2)

    def test_obstacle_in_blind_zone_keeps_stopped(self):
        s = self.run_guard([frame()] * 5 + [frame(0.84)] * 4 + [frame(4.0, blind=0.8)] * 40)
        self.assertEqual(s[-1], 0.0)

    def test_camera_tilted_up_still_releases(self):
        # Kamera 10 daraja tepaga qarasa ochiq yo'lda ham ko'r zona ~66%
        s = self.run_guard([frame(0.84)] * 5 + [frame(4.0, blind=0.66)] * 12)
        self.assertEqual((s[4], s[-1]), (0.0, 1.0))

    def test_large_slow_dist_still_releases(self):
        g = LidarGuard()
        for i in range(40):
            g.update(dict(frame(0.7 if i < 5 else 4.0), seq=i), 0.85, 4.0, i * DT)
        self.assertEqual(g.scale, 1.0)

    def test_repeated_seq_is_ignored(self):
        g = LidarGuard()
        for i in range(3):
            g.update(dict(frame(), seq=i), 0.85, 1.5, i * DT)
        for i in range(5):                       # bitta soxta kadr 5 marta o'qildi
            g.update(dict(frame(0.5), seq=3), 0.85, 1.5, 1 + i * DT)
        self.assertEqual(g.scale, 1.0)


class FakePort:
    """Proshivkaning GO / SLOW / M / S mantig'ini takrorlaydi."""
    is_open = True

    def __init__(self, esp):
        self.esp, self.scale, self.moved, self.log = esp, 1.0, False, []

    def write(self, data):
        for cmd in data.decode().split():
            self.log.append((time.monotonic(), cmd))
            if cmd == "GO":
                self.scale, self.esp.mode = 1.0, "LINE"
            elif cmd.startswith("SLOW,"):
                self.scale = float(cmd[5:])
            elif cmd.startswith("M,"):
                self.esp.mode = "MANUAL"
            elif cmd in ("S", "STOP"):
                self.esp.mode = "STOP"
        self.moved = self.moved or (self.esp.mode == "LINE" and self.scale > 0)

    def flush(self):
        pass

    def close(self):
        pass


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.esp = EspBridge("", 115200)
        self.port = self.esp.ser = FakePort(self.esp)
        self.esp.connected = True
        self.p = SafetyLoop(None, self.esp)
        self.p.last_ok_t = time.time()

    def feed(self, n, **kw):
        for _ in range(n):
            self.p._update_guard(frame(**kw))

    def test_go_does_not_override_guard(self):
        self.feed(3, front=0.6)
        self.p.command("GO")
        self.assertEqual(self.port.scale, 0.0)
        self.assertFalse(self.port.moved)

    def test_full_speed_button_does_not_override_guard(self):
        self.p.command("GO")
        self.feed(3, front=0.6)
        self.p.command("SLOW,1.0")
        self.assertEqual(self.port.scale, 0.0)

    def test_user_slow_survives_guard_release(self):
        self.p.command("GO")
        self.p.command("SLOW,0.5")
        self.feed(3, front=0.6)
        self.assertEqual(self.port.scale, 0.0)
        self.feed(3)
        time.sleep(LidarGuard.RELEASE_S + 0.05)
        self.feed(1)
        self.assertEqual(self.port.scale, 0.5)

    def test_disabling_guard_releases(self):
        self.p.command("GO")
        self.feed(3, front=0.6)
        self.p.configure({"guard_enabled": False})
        self.assertEqual(self.port.scale, 1.0)

    def test_go_without_camera_is_allowed(self):
        self.feed(3, front=0.6)
        self.p.last_ok_t = 0
        self.p.command("GO")
        self.assertEqual(self.port.scale, 1.0)


    def test_camera_lost_while_driving_stops_until_confirmed(self):
        self.p.command("GO")
        self.feed(3)
        self.assertEqual(self.port.scale, 1.0)
        self.p._update_guard(None)               # USB uzildi
        self.assertEqual(self.port.scale, 0.0)
        self.assertIsNotNone(self.p.manual_block("M,140,140"))
        self.assertIsNone(self.p.manual_block("M,-140,-140"))
        self.p.command("GO")                     # GO ham chetlab o'tolmaydi
        self.assertEqual(self.port.scale, 0.0)
        self.feed(1)                             # bitta kadr yetarli emas
        self.assertEqual(self.port.scale, 0.0)
        time.sleep(LidarGuard.RELEASE_S + 0.05)
        self.feed(1)
        self.assertEqual(self.port.scale, 1.0)
        self.p._update_guard(None)
        self.p.configure({"guard_enabled": False})   # foydalanuvchi himoyani ataylab o'chirsa
        self.assertEqual(self.port.scale, 1.0)


class MergeTest(CommandTest):
    """Bekatlar (missiya) va qo'lda haydash bloki himoya bilan birga ishlashi."""

    def test_guard_holds_robot_during_junction_turn(self):
        self.p.command("GO")
        self.esp.mode = "JUNCTION"               # chorrahada burilyapti
        self.feed(3, front=0.6)
        self.assertEqual(self.port.scale, 0.0)

    def test_mission_start_respects_guard(self):
        m = Mission(self.esp, RouteMap.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "routes.json")),
                    go=lambda: self.p.command("GO"))
        self.feed(3, front=0.6)
        m.start("OMBOR", "J1", "C")
        self.assertEqual(self.port.scale, 0.0)
        self.assertFalse(self.port.moved)

    def test_manual_forward_blocked_but_reverse_allowed(self):
        self.p.ok = True
        self.feed(3, front=0.6)
        self.assertIsNotNone(self.p.manual_block("M,140,140"))
        self.assertIsNone(self.p.manual_block("M,-140,-140"))
        self.assertIsNone(self.p.manual_block("M,-119,119"))

    def test_held_forward_is_cut_when_obstacle_appears(self):
        self.p.ok = True
        self.esp.drive_filter = lambda c: self.p.manual_block(c) is not None
        self.esp.running = True
        import threading
        threading.Thread(target=self.esp._drive_loop, daemon=True).start()
        self.esp.set_drive("a", "M,140,140")
        time.sleep(0.25)
        self.feed(3, front=0.6)                  # to'siq brauzerning keyingi buyrug'idan oldin paydo bo'ldi
        time.sleep(0.25)
        self.esp.running = False
        self.assertEqual(self.port.log[-1][1], "M,0,0")


class LineSensorTest(unittest.TestCase):
    """ESP32 telemetriyasi: POL, qayta yonish, "hamma datchik qora" xatosi."""

    def setUp(self):
        self.esp = EspBridge("", 115200)
        self.port = self.esp.ser = FakePort(self.esp)
        self.esp.connected = True

    def test_pol_comes_from_telemetry(self):
        self.esp.pol = 0                         # panel eski qiymatni eslab qolgan
        self.esp._parse_line("SENS:00011000 CNT:2 ERR:+0.00 L:0 R:0 MODE:STOP JN:0 POL:1")
        self.assertEqual((self.esp.pol, self.esp.bits, self.esp.cnt), (1, "00011000", 2))

    def test_old_firmware_telemetry_still_parses(self):
        self.esp._parse_line("SENS:01100000 CNT:2 ERR:-0.57 L:0 R:0 MODE:LINE")
        self.assertEqual((self.esp.bits, self.esp.err, self.esp.mode), ("01100000", -0.57, "LINE"))

    def test_reboot_restores_monitor_and_pol(self):
        self.esp.mode, self.esp.pol = "LINE", 0
        self.esp._parse_line("READY:ESP32_LINE8 POL:1")
        time.sleep(0.1)
        self.assertEqual((self.esp.mode, self.esp.pol), ("STOP", 1))
        self.assertIn("MON,1", [c for _, c in self.port.log])
        self.assertTrue(any("qayta ishga tushdi" in x for x in self.esp.log))

    def test_all_line_error_explained(self):
        self.esp.mode = "LINE"
        self.esp._parse_line("ERR:ALL_LINE")
        self.assertEqual(self.esp.mode, "STOP")
        self.assertTrue(any("POL teskari" in x for x in self.esp.log))

    def test_renamed_usb_port_is_found(self):
        from unittest import mock
        for found, want in ((["/dev/ttyUSB1"], "/dev/ttyUSB1"), ([], "/dev/ttyUSB0"),
                            (["/dev/ttyUSB1", "/dev/ttyUSB2"], "/dev/ttyUSB0")):
            with mock.patch("server.os.path.exists", return_value=False), \
                    mock.patch("server.glob.glob", side_effect=[found, []]):
                self.assertEqual(EspBridge._find_port("/dev/ttyUSB0"), want)
        self.assertEqual(EspBridge._find_port("COM9"), "COM9")

    def test_unknown_lines_do_not_crash(self):
        for line in ("J,3", "OK:TURN=L", "GYRO:OK bias=1.0", "::", "PONG", "ERR:POL_AUTO HIGH=8/8 - x"):
            self.esp._parse_line(line)

    def test_camera_source_from_telemetry_and_ready(self):
        self.esp._parse_line("SENS:00011000 CNT:2 ERR:+0.05 L:90 R:80 MODE:LINE JN:0 POL:1 SRC:CAM")
        self.assertEqual((self.esp.src, self.esp.mode), ("CAM", "LINE"))
        self.esp._parse_line("READY:ESP32_LINE8 POL:1")          # eski proshivka
        self.assertEqual(self.esp.src, "IR")
        self.esp._parse_line("OK:SRC=CAM")
        self.assertEqual(self.esp.snapshot()["src"], "CAM")

    def test_camera_lost_stops_and_explains(self):
        self.esp.mode = "LINE"
        self.esp._parse_line("ERR:CAM_LOST")
        self.assertEqual(self.esp.mode, "STOP")
        self.assertTrue(any("kamerasi" in x for x in self.esp.log))

    def test_camera_frames_are_not_logged(self):
        before = len(self.esp.log)
        for _ in range(30):
            self.esp.send("V,0.120,1")
        self.assertEqual(len(self.esp.log), before)
        self.assertEqual(self.port.log[-1][1], "V,0.120,1")


class DriveTest(unittest.TestCase):
    def setUp(self):
        self.esp = EspBridge("", 115200)
        self.port = self.esp.ser = FakePort(self.esp)
        self.esp.connected = True
        self.esp.start()
        self.esp.connected = True

    def tearDown(self):
        self.esp.stop()

    def test_late_browser_packet_does_not_interrupt(self):
        self.esp.set_drive("a", "M,140,140")
        time.sleep(0.6)                          # brauzer 0.6 s jim qoldi (proshivka watchdog'i 0.5 s)
        ts = [t for t, c in self.port.log if c == "M,140,140"]
        self.assertGreaterEqual(len(ts), 4)
        self.assertLess(max(b - a for a, b in zip(ts, ts[1:])), 0.4)
        self.assertNotIn("S", [c for _, c in self.port.log])

    def test_stops_when_browser_disappears(self):
        self.esp.set_drive("a", "M,140,140")
        time.sleep(1.1)
        self.assertEqual(self.port.log[-1][1], "S")

    def test_late_drive_after_stop_is_ignored(self):
        self.esp.set_drive("a", "M,140,140")
        self.esp.end_drive("a")
        self.esp.send("STOP")
        self.esp.set_drive("a", "M,140,140")
        time.sleep(0.25)
        self.assertEqual(self.port.log[-1][1], "STOP")

    def test_held_forward_stops_when_obstacle_appears(self):
        blocked = []
        self.esp.drive_filter = lambda cmd: "to'siq" if blocked else None
        self.esp.set_drive("a", "M,140,140")
        time.sleep(0.25)
        blocked.append(1)                        # tugma hali bosilgan, oldinda to'siq paydo bo'ldi
        time.sleep(0.25)
        self.assertEqual(self.port.log[-1][1], "M,0,0")
        blocked.clear()                          # yo'l ochildi - shu tugma bilan davom etadi
        self.esp.set_drive("a", "M,140,140")
        time.sleep(0.25)
        self.assertEqual(self.port.log[-1][1], "M,140,140")


if __name__ == "__main__":
    unittest.main(verbosity=2)
