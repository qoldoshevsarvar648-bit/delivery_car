# -*- coding: utf-8 -*-
"""route.py va mission.py sinovlari (apparatsiz). Ishga tushirish: python dashboard/test_route.py"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from route import RouteError, RouteMap      # noqa: E402
from mission import Mission, DONE, FAILED, RUNNING   # noqa: E402


class FakeEsp(object):
    def __init__(self):
        self.sent = []

    def send(self, cmd):
        self.sent.append(cmd)
        return True, "OK"

    def snapshot(self):
        return {"connected": True}


def sample_map():
    return RouteMap.load(os.path.join(HERE, "routes.json"))


class RouteTest(unittest.TestCase):
    def test_turns(self):
        m = sample_map()
        # Ombor -> J1 (sharqqa), J1 da shimolga A ga: chapga
        self.assertEqual(m.turn("OMBOR", "J1", "A"), "L")
        self.assertEqual(m.turn("OMBOR", "J1", "J2"), "S")
        self.assertEqual(m.turn("J1", "J2", "C"), "R")
        self.assertEqual(m.turn("J1", "J2", "J1"), "B")

    def test_plan(self):
        m = sample_map()
        path, turns = m.plan("OMBOR", "J1", "C")
        self.assertEqual(path, ["OMBOR", "J1", "J2", "C"])
        self.assertEqual(turns, ["S", "R", "STOP"])

    def test_plan_dead_end_uturn(self):
        m = sample_map()
        # C dan J2 ga qarab turibdi, manzil Ombor: J2 da chapga (g'arbga emas!) - tekshiramiz
        path, turns = m.plan("C", "J2", "OMBOR")
        self.assertEqual(path, ["C", "J2", "J1", "OMBOR"])
        self.assertEqual(turns, ["L", "S", "STOP"])

    def test_errors(self):
        m = sample_map()
        with self.assertRaises(RouteError):
            m.plan("OMBOR", "A", "B")           # qo'shni emas
        with self.assertRaises(RouteError):
            m.plan("OMBOR", "J1", "OMBOR")      # allaqachon manzilda


class MissionTest(unittest.TestCase):
    def test_full_run(self):
        esp = FakeEsp()
        ms = Mission(esp, sample_map())
        ms.start("OMBOR", "J1", "C")
        self.assertEqual(esp.sent, ["JNC,1", "GO"])
        ms.on_esp_line("J,1")                  # J1
        ms.on_esp_line("OK:TURN=S")
        ms.on_esp_line("TURN_DONE,S")
        ms.on_esp_line("J,2")                  # J2
        ms.on_esp_line("J,2")                  # takroriy xabar - qayta yuboriladi, hisob o'zgarmaydi
        ms.on_esp_line("J,3")                  # C - manzil
        self.assertEqual(esp.sent[2:], ["TURN,S", "TURN,R", "TURN,R", "S", "JNC,0"])
        self.assertEqual(ms.snapshot()["state"], DONE)

    def test_marker_resync(self):
        esp = FakeEsp()
        ms = Mission(esp, sample_map())
        ms.start("OMBOR", "J1", "C")
        # J1 sezilmay o'tib ketildi, lekin J2 belgisi (tag 3) yaqinda ko'rindi
        ms.on_markers([{"id": 3, "dist": 0.6, "age": 0.1}])
        ms.on_esp_line("J,1")
        self.assertEqual(esp.sent[-1], "TURN,R")
        self.assertEqual(ms.snapshot()["state"], RUNNING)

    def test_turn_timeout_fails(self):
        esp = FakeEsp()
        ms = Mission(esp, sample_map())
        ms.start("OMBOR", "J1", "A")
        ms.on_esp_line("J,1")
        ms.on_esp_line("ERR:TURN_TIMEOUT")
        self.assertEqual(ms.snapshot()["state"], FAILED)
        self.assertIn("S", esp.sent)


if __name__ == "__main__":
    unittest.main()
