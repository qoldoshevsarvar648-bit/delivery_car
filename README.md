# Delivery Car — Kinect + ESP32 Avtonom Robot Platformasi

Ikki motorli (markaziy differensial haydovchi + 4 ta burchakda erkin caster g'ildirakchalar), 8-kanalli IR chiziq datchigi (`D1..D8`) va **Xbox 360 Kinect** (RGB kamera + 3D chuqurlik LiDAR + akselerometr) asosidagi avtonom yetkazib berish (delivery) roboti.

## Loyiha strukturasi

| Papka | Vazifasi |
|---|---|
| `esp32_line_follower/` | **Asosiy ESP32 proshivkasi:** 8-kanalli IR sensor (`D1..D8`) orqali 200 Hz PID chiziq kuzatish + 2× BTS7960 boshqaruvi + USB Serial (`GO`, `STOP`, `SLOW`, `M`, `PID`, `SPD`, `POL`, `MON`) |
| `esp32_motor_controller/` | Faqat 2× BTS7960 / L298N motor drayverlari uchun oddiy Serial kontroller (`M,<L>,<R>`) |
| `kinect_robot/` | **Raspberry Pi 3:** `libfreenect` orqali Kinect chuqurlik (LiDAR), RGB/IR kamera, tilt/akselerometr, o‘zbekcha `espeak-ng` ovoz va `http://<pi>:8080` API |
| `dashboard/` | **Yagona veb-interfeys (`:8090`):** RGB/Chuqurlik/2D Xarita/Yonma-yon oqim, jonli `D1..D8` monitor, `W/A/S/D` qo‘lda haydash, YOLOv8 obyektlar ro‘yxati, O‘zbekcha gapirish va **LiDAR + Odamdan Avto-Himoya** (`SafetyGuard`) |
| `pc_yolo/` | **Kompyuterdagi YOLOv8 serveri (`:8765`):** `yolov8n_640.onnx` (640×480) orqali tez obyekt aniqlash |

---

## Apparat ulanishi

### 1. ESP32 + 2× BTS7960 + 8-kanalli sensor (`D1..D8`)

> **Muhim:** 8-kanalli IR sensorning `VCC` pinini ESP32 ning **`3.3V`** chiqishiga ulang (`5V` bermang).

| Qurilma / Pin | ESP32 GPIO | Izoh |
|---|---|---|
| Chap BTS7960 `RPWM` / `LPWM` | `25` / `26` | `INVERT_LEFT = 1` |
| O'ng BTS7960 `RPWM` / `LPWM` | `27` / `14` | `INVERT_RIGHT = 0` |
| BTS7960 `R_EN`, `L_EN`, `VCC` | `3.3V` / `5V` | Ikkala drayver uchun |
| Sensor `D1..D8` (chapdan o'ngga) | `32, 33, 23, 22, 21, 19, 18, 4` | `VCC -> 3.3V`, umumiy `GND` |

### 2. Raspberry Pi 3 + Xbox 360 Kinect + ESP32
- **Kinect:** 12V quvvat adapteri + USB orqali Raspberry Pi 3 ga ulangan.
- **ESP32 ↔ Raspberry Pi:** oddiy data USB kabel orqali (`/dev/ttyUSB0`, `115200` baud).
- **Quvvat:** Raspberry Pi 3 uchun barqaror **5V 3A** DC-DC manba va umumiy `GND`.

---

## Ishga tushirish

### 1. ESP32 proshivkasini yuklash
`esp32_line_follower/esp32_line_follower.ino` faylini Arduino IDE (`ESP32 Dev Module`) orqali yuklang (`115200` baud).

### 2. Raspberry Pi (`kinect_robot` + `dashboard`)
```bash
# Kinect drayveri va servisini o'rnatish (bir marta):
cd ~/KinectRobotPi && bash setup_pi.sh

# Boshqaruv panelini ishga tushirish:
python3 dashboard/server.py --host 0.0.0.0 --port 8090 --pi-host 127.0.0.1 --pi-port 8080 --serial-port /dev/ttyUSB0
```
Brauzerda oching: `http://<raspberry-pi-ip>:8090` *(masofadan ishlash uchun Tailscale orqali Pi IP si)*

### 3. Kompyuterda YOLOv8 serveri (ixtiyoriy)
```powershell
cd pc_yolo
.\start_yolo_server.bat
```
Pi dagi `kinect_robot/config.json` da `"yolo": true` va `"yolo_server": "http://<kompyuter-ip>:8765"` ko‘rsatiladi.
