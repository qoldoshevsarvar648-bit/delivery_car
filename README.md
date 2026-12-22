# Delivery Car — HP60C + ESP32 Avtonom Robot Platformasi

Ikki motorli (markaziy differensial haydovchi + 4 ta burchakda erkin caster g'ildirakchalar), 8-kanalli IR chiziq datchigi (`D1..D8`) va **Angstrong Nuwa-HP60C** (rangli + 3D chuqurlik kamerasi) asosidagi avtonom yetkazib berish (delivery) roboti.

---

## Jamoaviy ishlash qoidalari (Git workflow)

1. **Ish boshlashdan oldin doim yangilang:**
   ```bash
   git pull --rebase origin main
   ```
2. **Yirik o'zgarishlar uchun alohida branch oching:**
   ```bash
   git checkout -b feature/mening-ozgarishim
   ```
3. **Maxfiy ma'lumotlarni commit qilmang:** Wi-Fi parollari, shaxsiy Tailscale IPlari, tokenlar va `config.local.json` GitHub'ga yuklanmaydi.

---

## Loyiha strukturasi

| Papka / Fayl | Vazifasi |
|---|---|
| `esp32_line_follower/` | **Asosiy ESP32 proshivkasi:** 8-kanalli IR sensor (`D1..D8`) orqali 200 Hz PID chiziq kuzatish + 2× BTS7960 boshqaruvi + USB Serial buyruqlari |
| `esp32_motor_controller/` | Faqat 2× BTS7960 / L298N motor drayverlari uchun oddiy Serial kontroller (`M,<L>,<R>`) |
| `dashboard/` | **Raspberry Pi 3 dagi yagona dastur (`:8090`):** kamera tasviri / chuqurlik / 2D xarita, `D1..D8` monitor, `W/A/S/D` haydash, o'zbekcha ovoz (`espeak-ng`), **LiDAR avto-himoya**, motor kalibrovkasi va **bekatlar bo'yicha yetkazib berish** (`routes.json`) |
| `dashboard/depth_cam.py` | HP60C drayveri: zavod SDK'sisiz, oddiy USB (UVC) kamera sifatida o'qiydi |
| `dashboard/perception.py` | Chuqurlik kadridan pol / to'siq / zina masofasini hisoblash |
| `requirements.txt` | Kompyuter uchun kerakli Python kutubxonalari |

---

## Tezkor ishga tushirish (yangi sherik uchun 5 daqiqada)

### 1. Loyihani ko'chirish
```bash
git clone https://github.com/qoldoshevsarvar648-bit/delivery_car.git
cd delivery_car
pip install -r requirements.txt
```

### 2. ESP32 ga proshivkani yuklash
1. Arduino IDE da `esp32_line_follower/esp32_line_follower.ino` ni oching.
2. Plata: **`ESP32 Dev Module`**, portni tanlab yuklang (`115200` baud).

### 3. Raspberry Pi ni sozlash
```bash
cd ~/delivery_car && bash dashboard/install_pi_service.sh
```
Brauzerda oching: `http://<raspberry-pi-ip>:8090` *(masofaviy ulanish uchun Tailscale orqali Pi IP si; sheriklarga ham Tailscale Admin Console → Share orqali ruxsat berish mumkin).*

### 4. Kamerani sozlash
HP60C ni Pi'ning USB portiga ulang (USB `3482:6723`; drayver kerak emas). Robotni tekis polga qo'yib, saytda **POLDAN AVTOMATIK O'LCHASH** ni bosing: kamera balandligi va burchagi o'lchanib, `dashboard/depth_cam.json` ga yoziladi. Kamera joyi o'zgarsa, qayta o'lchang.

Kamera ~0.3 m dan yaqin va ~4 m dan uzoq narsani, shuningdek oyna va juda qora/yaltiroq sirtlarni ko'rmasligi mumkin.

---

## Bekatlar bo'yicha yetkazib berish

Robot chiziqlar tarmog'i bo'yicha bekatdan bekatga boradi. Enkoder kerak emas.

1. **Polda:** har bir chorraha va bekatda ko'ndalang chiziq (8 ta datchikning hammasi qora ko'radigan) bo'ladi. Yoniga AprilTag `tag36h11` belgisi (standart: qora kvadrat 10 sm, `tag_size`) qo'yiladi.
2. **Xarita:** `dashboard/routes.json` da tugunlar (`x`, `y` metrda, `tag` raqami, `station`) va yo'llar yoziladi. Burilish yo'nalishi koordinatalardan hisoblanadi.
3. **Dashboard:** "Yetkazib berish" kartasida robot turgan joy, qaragan tomoni va manzil tanlanib, **YUBOR** bosiladi.
4. **ESP32:** `JNC,1` rejimida har bir ko'ndalang chiziqda to'xtab `J,<n>` yuboradi. Pi `TURN,<L|R|S|B>` bilan javob beradi, manzilda esa `S` yuboradi.
5. **Kamera:** AprilTag belgilarini 3 kadr/s tekshiradi. Chorraha sezilmay qolsa, keyingi belgi bo'yicha hisobni tuzatadi.

Giroskop (ixtiyoriy, MPU-6050): `SDA = GPIO 16`, `SCL = GPIO 17`, `VCC = 3.3V`, proshivkada `USE_MPU6050 1`. Giroskopsiz burilish vaqt va markaziy datchiklar (D4/D5) bo'yicha tugaydi.

Sinov (apparatsiz): `python dashboard/test_route.py`

---

## Apparat ulanishi va muhim eslatmalar

> **Muhim (3.3V):** 8-kanalli `D1..D8` sensorining **`VCC`** pinini faqat ESP32 ning **`3.3V`** chiqishiga ulang (**`5V` bermang**).

| Qurilma / Pin | ESP32 GPIO | Izoh |
|---|---|---|
| Chap BTS7960 `RPWM` / `LPWM` | `25` / `26` | `INVERT_LEFT = 1` |
| O'ng BTS7960 `RPWM` / `LPWM` | `27` / `14` | `INVERT_RIGHT = 0` |
| BTS7960 `R_EN`, `L_EN`, `VCC` | `3.3V` / `5V` | Ikkala drayverda ham yoqilgan bo'lsin |
| Sensor `D1..D8` (chapdan o'ngga) | `32, 33, 23, 22, 21, 19, 18, 4` | `VCC -> 3.3V`, umumiy `GND` |

- **Motor deadzone:** `minPwm = 115`, `baseSpeed = 135`, `maxSpeed = 200`.
- **Raspberry Pi 3B quvvati:** Barqaror **5V 3A** DC-DC manba va qalin quvvat kabeli ishlating (aks holda `throttled=0x50005` tufayli CPU sekinlashadi).
- **Raspberry Pi 3B Wi-Fi:** Faqat **2.4 GHz** va **`WPA2-Personal`** rejimida ishlaydi (`WPA2/WPA3` aralash rejimiga ulanmasligi mumkin).

---

## ESP32 USB Serial protokoli (`115200` baud, `\n`)

| Buyruq | Vazifasi |
|---|---|
| `GO` yoki `LINE` | 200 Hz PID chiziq bo'ylab yurishni boshlash |
| `S` yoki `STOP` | Darhol to'xtash (`MODE_STOP`) |
| `SLOW,<0.0..1.0>` | Tezlik koeffitsiyenti (`0.0` = to'xtatish, `0.5` = 50% sekinlashish, `1.0` = to'liq) |
| `M,<chap>,<o'ng>` | Qo'lda motor boshqaruvi (`-255..255`, 500 ms watchdog bilan) |
| `PID,<kp>,<ki>,<kd>` | Jonli PID sozlash (masalan `PID,95,0,18`) |
| `SPD,<base>,<min>,<max>` | Jonli tezlik sozlash (masalan `SPD,135,115,200`) |
| `POL,<0\|1>` | Chiziq qutbliligi (`1` = chiziqda `HIGH`, `0` = `LOW`) |
| `READ` / `MON,<0\|1>` | `D1..D8` holatini 1 marta yoki har `200 ms` da chiqarish |
| `PING` | Aloqa tekshiruvi (javob: `PONG`) |
