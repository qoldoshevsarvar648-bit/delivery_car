# -*- coding: utf-8 -*-
"""Motor drayverlari.

GpioMotors   - L298N to'g'ridan-to'g'ri Raspberry Pi GPIO ga ulanadi (Arduino shart emas)
SerialMotors - Windows versiyasidagi Arduino kodi bilan bir xil protokol: "M,<chap>,<o'ng>\\n"
NullMotors   - motorsiz (sinov/simulyatsiya)

Hammasida watchdog bor: 0.5 s davomida drive() chaqirilmasa, motorlar to'xtaydi.
"""
import threading
import time


class _Watchdog(object):
    def __init__(self, timeout=0.5):
        self.timeout = timeout
        self.last = time.time()
        self._running = True
        self.tripped = False
        t = threading.Thread(target=self._run, name="motor-watchdog")
        t.daemon = True
        t.start()

    def feed(self):
        self.last = time.time()
        self.tripped = False

    def _run(self):
        while self._running:
            time.sleep(0.1)
            if not self.tripped and time.time() - self.last > self.timeout:
                self.tripped = True
                try:
                    self._hw_drive(0, 0)
                except Exception:
                    pass

    def close_watchdog(self):
        self._running = False


class NullMotors(object):
    name = "motorsiz (simulyatsiya)"
    left = right = 0

    def drive(self, l, r):
        self.left, self.right = l, r

    def close(self):
        pass


class GpioMotors(_Watchdog):
    """L298N: ENA/ENB - PWM, IN1..IN4 - yo'nalish. BCM raqamlash."""

    def __init__(self, pins, invert_left=False, invert_right=False, pwm_hz=1000):
        import RPi.GPIO as GPIO
        self.GPIO = GPIO
        self.p = pins
        self.inv_l, self.inv_r = invert_left, invert_right
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        for k in ("ena", "in1", "in2", "enb", "in3", "in4"):
            GPIO.setup(pins[k], GPIO.OUT, initial=GPIO.LOW)
        self.pwm_a = GPIO.PWM(pins["ena"], pwm_hz)
        self.pwm_b = GPIO.PWM(pins["enb"], pwm_hz)
        self.pwm_a.start(0)
        self.pwm_b.start(0)
        self.name = "GPIO (L298N)"
        self.left = self.right = 0
        _Watchdog.__init__(self)

    def _side(self, pwm, a, b, v):
        G = self.GPIO
        v = max(-255, min(255, int(v)))
        G.output(a, G.HIGH if v > 0 else G.LOW)
        G.output(b, G.HIGH if v < 0 else G.LOW)
        pwm.ChangeDutyCycle(abs(v) * 100.0 / 255.0)

    def _hw_drive(self, l, r):
        if self.inv_l:
            l = -l
        if self.inv_r:
            r = -r
        self._side(self.pwm_a, self.p["in1"], self.p["in2"], l)
        self._side(self.pwm_b, self.p["in3"], self.p["in4"], r)

    def drive(self, l, r):
        self.left, self.right = l, r
        self._hw_drive(l, r)
        self.feed()

    def close(self):
        self.close_watchdog()
        try:
            self._hw_drive(0, 0)
            self.pwm_a.stop()
            self.pwm_b.stop()
            self.GPIO.cleanup()
        except Exception:
            pass


class SerialMotors(_Watchdog):
    """Arduino (KinectRobot/arduino/robot_motor) ga USB orqali buyruq yuboradi."""

    def __init__(self, port, baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.1, write_timeout=0.2, exclusive=True)
        time.sleep(2.0)   # Arduino ulanganda qayta yuklanadi
        self.name = "serial %s" % port
        self.left = self.right = 0
        _Watchdog.__init__(self)

    def _hw_drive(self, l, r):
        self.ser.write(("M,%d,%d\n" % (int(l), int(r))).encode("ascii"))

    def drive(self, l, r):
        self.left, self.right = l, r
        self._hw_drive(l, r)
        self.feed()

    def close(self):
        self.close_watchdog()
        try:
            self._hw_drive(0, 0)
            self.ser.close()
        except Exception:
            pass


def create(cfg, kind=None, port=None):
    kind = kind or cfg.get("motors", "none")
    if kind == "gpio":
        return GpioMotors(cfg["gpio_pins"], cfg.get("invert_left", False), cfg.get("invert_right", False))
    if kind == "serial":
        try:
            return SerialMotors(port or cfg.get("serial_port", "/dev/ttyUSB0"))
        except Exception as e:             # port dashboard'da band bo'lsa ham Kinect/LiDAR ishlayversin
            m = NullMotors()
            m.name = "serial ochilmadi (%s) - motorsiz" % e
            return m
    return NullMotors()
