/*
 * KinectRobotPi - ESP32 8-Kanalli Line Follower (D1..D8) + 2x BTS7960 Kontroller
 *
 * Arxitektura:
 *   - ESP32: 8-kanalli raqamli IR datchik (D1..D8) orqali 200 Hz PID chiziq kuzatish
 *   - Raspberry Pi + Kinect: USB Serial (115200 bod) orqali GO / STOP / SLOW buyruqlari
 *
 * Motorlar (2x BTS7960, sinovda tasdiqlangan pinlar):
 *   - Chap motor : RPWM = GPIO 25, LPWM = GPIO 26 (INVERT_LEFT = 1)
 *   - O'ng motor : RPWM = GPIO 27, LPWM = GPIO 14 (INVERT_RIGHT = 0)
 *
 * 8-Kanalli Sensor (D1..D8 -> chapdan o'ngga):
 *   D1=32, D2=33, D3=23, D4=22, D5=21, D6=19, D7=18, D8=4
 *   MUHIM: Sensor VCC pinini ESP32 ning 3.3V chiqishiga ulang (5V bermang!).
 *
 * USB Serial Buyruqlari (115200 bod, Newline):
 *   GO / LINE            -> Avtonom chiziq bo'ylab yurishni boshlash
 *   S / STOP             -> Darhol to'xtash (MODE_STOP)
 *   SLOW,<0.0..1.0>      -> Tezlik koeffitsiyenti (masalan SLOW,0.5; SLOW,0 = to'xtash)
 *   M,<chap>,<o'ng>      -> Qo'lda motor buyrug'i (-255..255, 500 ms watchdog bilan)
 *   PID,<kp>,<ki>,<kd>   -> Jonli PID sozlash (masalan PID,95,0,18)
 *   SPD,<base>,<min>,<max> -> Tezlik sozlash (masalan SPD,135,115,200)
 *   POL,<0|1>            -> Chiziq qutbliligi: 1 = chiziq ustida HIGH, 0 = LOW (xotirada saqlanadi)
 *   POL,AUTO             -> Qutblilikni o'zi aniqlash: robotni chiziq D4/D5 ostida turadigan
 *                           qilib qo'ying (qolgan datchiklar oq polda), keyin yuboring
 *   READ                 -> D1..D8 holatini 1 marta chiqarish
 *   MON,<0|1>            -> Har 200 ms da telemetriya chiqarishni yoqish/o'chirish
 *   PING                 -> Javob: PONG
 *
 * Chorraha (bekat) rejimi - Raspberry Pi marshrut bo'yicha boshqaradi:
 *   JNC,<0|1>            -> 1 = ko'ndalang chiziqda (hamma datchik qora) to'xtab "J,<n>" yuborish
 *                           0 = eski xatti-harakat: chorrahadan to'g'riga o'tib ketish (standart)
 *   TURN,<L|R|S|B>       -> Chorrahada kutayotganda: chapga / o'ngga / to'g'riga / orqaga burilish
 *                           Tugagach: "TURN_DONE,<X>", keyin yana chiziq kuzatish davom etadi
 *   JCFG,<cross>,<spin>,<minspin> -> O'tish vaqti (ms), burilish PWM, minimal burilish vaqti (ms)
 *   GYRO                 -> Giroskop burchagi: "YAW:<daraja>" (USE_MPU6050 = 1 bo'lsa)
 *   GZERO                -> Giroskop burchagini nolga tushirish
 *
 * Giroskop (ixtiyoriy, MPU-6050, I2C): GPIO 21/22 IR datchikda band, shuning uchun
 *   SDA = GPIO 16, SCL = GPIO 17, VCC = 3.3V. Ulangandan keyin USE_MPU6050 ni 1 qiling.
 *   Giroskopsiz burilish vaqt + markaziy datchiklar (D4/D5) bo'yicha tugaydi.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <Preferences.h>   // POL ni o'chib-yonganda ham eslab qolish (NVS)

// ======================= GIROSKOP (IXTIYORIY) ====================
#define USE_MPU6050     0     // 1 = MPU-6050 ulangan
#define MPU_SDA_PIN     16
#define MPU_SCL_PIN     17
#define MPU_ADDR        0x68

#if USE_MPU6050
#include <Wire.h>
#endif

// ======================= MOTOR SOZLAMALARI =======================
#define SERIAL_BAUD     115200
#define PWM_FREQ        1000
#define PWM_BITS        8

#define L_RPWM_PIN      25
#define L_LPWM_PIN      26
#define R_RPWM_PIN      27
#define R_LPWM_PIN      14

#define INVERT_LEFT     1     // Chap motor teskari bo'lgani uchun 1
#define INVERT_RIGHT    0

#define STATUS_LED_PIN  2

// ======================= SENSOR SOZLAMALARI ======================
#define NUM_SENSORS     8
// D1 (eng chap) .. D8 (eng o'ng)
static const uint8_t SENSOR_PINS[NUM_SENSORS] = {32, 33, 23, 22, 21, 19, 18, 4};
// Simmetrik vaznlar: -35 .. +35 (normallashtirilganda -1.0 .. +1.0)
static const int8_t  SENSOR_WEIGHTS[NUM_SENSORS] = {-35, -25, -15, -5, 5, 15, 25, 35};

#define LINE_ACTIVE_HIGH  1   // Chiziq ustida D-pin HIGH chiqarsa 1, LOW chiqarsa 0
#define STOP_ON_ALL_LINE  0   // 1 = hamma 8 ta datchik chiziq ko'rsa to'xtash
// Ko'ndalang chiziq bir zumda o'tiladi. 7-8 datchik shundan uzoq "chiziq" ko'rsa - deyarli
// har doim POL teskari (oq pol chiziq deb o'qilyapti): ko'r-ko'rona to'g'riga ketmasdan to'xtaymiz.
#define ALL_LINE_MAX_MS   1500

// ======================= BOSHQARUV PARAMETRLARI ==================
#define LOOP_MS           5     // 200 Hz PID sikl
#define MANUAL_WDT_MS     500   // Qo'lda rejim (M,...) uchun watchdog
#define LOST_TIMEOUT_MS   800   // Chiziq yo'qolganda qidirish vaqti
#define TELEMETRY_MS      200
#define LINE_SOURCE_CAM   1     // 1 = chiziqni Pi'dagi USB kamera beradi ("V,err,holat"), 0 = IR datchik
#define CAM_TIMEOUT_MS    400   // kamera xabari shuncha vaqt kelmasa - to'xtash (ko'r-ko'rona yurmaslik)

static float kp = 95.0f;
static float ki = 0.0f;
static float kd = 18.0f;

static float baseSpeed   = 135.0f;
static int   minPwm      = 115;
static int   maxSpeed    = 200;
static float searchSpeed = 125.0f;
static float speedScale  = 1.0f;
static bool  lineActiveHigh = (LINE_ACTIVE_HIGH != 0);
static Preferences prefs;
static bool  allLineOn = false;
static bool  camSource = (LINE_SOURCE_CAM != 0);
static float camErr = 0.0f;
static int   camState = 0;            // 0 chiziq yo'q, 1 chiziq, 2 chorraha (ko'ndalang chiziq)
static unsigned long camMs = 0;       // oxirgi kamera xabari vaqti
static unsigned long camPrevMs = 0;   // oldingi kadr vaqti (hosila uchun)
static bool  camNew = false;          // yangi kadr keldi, PID hosilasi hali hisoblanmadi
static unsigned long allLineT0 = 0;

// ======================= ESP32 CORE 2.x / 3.x PWM ================
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  #define ESP32_CORE_V3 1
#else
  #define ESP32_CORE_V3 0
#endif

static void pwmSetupPin(uint8_t pin, uint8_t ch) {
#if ESP32_CORE_V3
  (void)ch;
  ledcAttach(pin, PWM_FREQ, PWM_BITS);
  ledcWrite(pin, 0);
#else
  ledcSetup(ch, PWM_FREQ, PWM_BITS);
  ledcAttachPin(pin, ch);
  ledcWrite(ch, 0);
#endif
}

static void pwmWritePin(uint8_t pin, uint8_t ch, uint8_t duty) {
#if ESP32_CORE_V3
  (void)ch;
  ledcWrite(pin, duty);
#else
  ledcWrite(ch, duty);
#endif
}

// ======================= HOLAT O'ZGARUVCHILARI ===================
enum RobotMode {
  MODE_STOP = 0,
  MODE_LINE = 1,
  MODE_MANUAL = 2,
  MODE_JUNCTION = 3
};

// ----- Chorraha holati -----
enum JunctionState {
  J_WAIT = 0,     // to'xtab, Pi'dan TURN buyrug'ini kutyapti
  J_CROSS = 1,    // g'ildirak o'qini chorraha markaziga olib chiqish uchun oldinga
  J_SPIN = 2      // joyida burilish
};

#define JNC_DEBOUNCE      3      // ketma-ket shuncha sikl (15 ms) hamma datchik qora bo'lsa - chorraha
#define JNC_COOLDOWN_MS   1200   // burilishdan keyin shu vaqt ichida yangi chorraha hisoblanmaydi
#define JNC_REPEAT_MS     1000   // kutish paytida "J" xabarini qayta yuborish oralig'i
#define TURN_TIMEOUT_MS   4000   // burilish shu vaqtda tugamasa - xavfsizlik uchun to'xtash
#define CENTER_MASK       0x18   // D4 va D5 bitlari (D1 = eng katta bit)

static bool junctionMode = false;
static JunctionState jState = J_WAIT;
static char turnDir = 'S';
static int  jSeen = 0;
static int  junctionCount = 0;
static unsigned long jT0 = 0;
static unsigned long jLastReport = 0;
static unsigned long jCooldownUntil = 0;
static int  crossMs = 250;
static int  spinPwm = 140;
static int  minSpinMs = 350;
static float yaw = 0.0f;          // daraja, chapga burilish = +
static float yawStart = 0.0f;
static bool gyroOk = false;

static RobotMode mode = MODE_STOP;
static bool monitorOn = false;

static float prevErr = 0.0f;
static float lastErr = 0.0f;
static float integ = 0.0f;
static float dFilt = 0.0f;
static float outL = 0.0f;
static float outR = 0.0f;
static bool  hadLine = false;
static unsigned long lastSeenMs = 0;
static unsigned long manualCmdMs = 0;
static unsigned long lastLoopMs = 0;
static unsigned long lastTelMs = 0;
static int appliedL = 0;
static int appliedR = 0;

static char rxBuf[80];
static uint8_t rxLen = 0;

// ======================= MOTOR FUNKSIYALARI ======================
static int clamp255(int v) {
  if (v > 255) return 255;
  if (v < -255) return -255;
  return v;
}

static void driveChannel(uint8_t rPin, uint8_t rCh, uint8_t lPin, uint8_t lCh, int spd) {
  spd = clamp255(spd);
  if (spd > 0) {
    pwmWritePin(lPin, lCh, 0);
    pwmWritePin(rPin, rCh, (uint8_t)spd);
  } else if (spd < 0) {
    pwmWritePin(rPin, rCh, 0);
    pwmWritePin(lPin, lCh, (uint8_t)(-spd));
  } else {
    pwmWritePin(rPin, rCh, 0);
    pwmWritePin(lPin, lCh, 0);
  }
}

static void setMotorsRaw(int leftSpd, int rightSpd) {
  leftSpd = clamp255(leftSpd);
  rightSpd = clamp255(rightSpd);
  appliedL = leftSpd;
  appliedR = rightSpd;
  if (INVERT_LEFT)  leftSpd = -leftSpd;
  if (INVERT_RIGHT) rightSpd = -rightSpd;
  driveChannel(L_RPWM_PIN, 0, L_LPWM_PIN, 1, leftSpd);
  driveChannel(R_RPWM_PIN, 2, R_LPWM_PIN, 3, rightSpd);
}

static int applyDeadzone(float val) {
  if (fabsf(val) < 15.0f) return 0;
  int mag = (int)roundf(fabsf(val));
  if (mag < minPwm) mag = minPwm;
  if (mag > maxSpeed) mag = maxSpeed;
  return (val >= 0.0f) ? mag : -mag;
}

static void resetPidState() {
  prevErr = 0.0f;
  integ = 0.0f;
  dFilt = 0.0f;
  outL = 0.0f;
  outR = 0.0f;
  hadLine = false;
}

static void stopAll() {
  mode = MODE_STOP;
  resetPidState();
  setMotorsRaw(0, 0);
  digitalWrite(STATUS_LED_PIN, LOW);
}

// ======================= SENSOR O'QISH ===========================
// Kamera natijasini IR datchik ko'rinishiga keltirish: qolgan mantiq (PID, chorraha, burilish) o'zgarmaydi
static uint8_t readCamera(float *errOut, int *countOut) {
  bool fresh = camMs != 0 && (millis() - camMs) < CAM_TIMEOUT_MS;
  if (!fresh || camState == 0) {
    *countOut = 0;
    *errOut = lastErr;
    return 0;
  }
  if (camState == 2) {
    *countOut = NUM_SENSORS;
    *errOut = 0.0f;
    return 0xFF;
  }
  float pos = (camErr + 1.0f) * 0.5f * (NUM_SENSORS - 1);   // 0 = D1 (chap) .. 7 = D8 (o'ng)
  int i0 = (int)floorf(pos);
  if (i0 < 0) i0 = 0;
  if (i0 > NUM_SENSORS - 2) i0 = NUM_SENSORS - 2;
  uint8_t bits = (uint8_t)((1u << (NUM_SENSORS - 1 - i0)) | (1u << (NUM_SENSORS - 2 - i0)));
  *countOut = 2;
  *errOut = camErr;
  return bits;
}

static uint8_t readLineSensor(float *errOut, int *countOut) {
  if (camSource) return readCamera(errOut, countOut);
  uint8_t bits = 0;
  int activeCount = 0;
  long weightedSum = 0;

  for (int i = 0; i < NUM_SENSORS; i++) {
    int raw = digitalRead(SENSOR_PINS[i]);
    bool onLine = lineActiveHigh ? (raw == HIGH) : (raw == LOW);
    if (onLine) {
      bits |= (1u << (NUM_SENSORS - 1 - i));
      weightedSum += SENSOR_WEIGHTS[i];
      activeCount++;
    }
  }

  *countOut = activeCount;
  if (activeCount > 0) {
    float avgWeight = (float)weightedSum / (float)activeCount;
    float normErr = avgWeight / 35.0f;
    if (normErr > 1.0f) normErr = 1.0f;
    if (normErr < -1.0f) normErr = -1.0f;
    *errOut = normErr;
  } else {
    *errOut = lastErr;
  }
  return bits;
}

static void printTelemetry(uint8_t bits, float err, int cnt) {
  char binStr[NUM_SENSORS + 1];
  for (int i = 0; i < NUM_SENSORS; i++) {
    binStr[i] = (bits & (1u << (NUM_SENSORS - 1 - i))) ? '1' : '0';
  }
  binStr[NUM_SENSORS] = '\0';
  const char *mStr = (mode == MODE_LINE) ? "LINE" :
                     (mode == MODE_MANUAL ? "MANUAL" : (mode == MODE_JUNCTION ? "JUNCTION" : "STOP"));
  Serial.printf("SENS:%s CNT:%d ERR:%+.2f L:%d R:%d MODE:%s JN:%d",
                binStr, cnt, err, appliedL, appliedR, mStr, junctionCount);
  if (gyroOk) Serial.printf(" YAW:%+.1f", yaw);
  Serial.printf(" POL:%d SRC:%s\n", lineActiveHigh ? 1 : 0, camSource ? "CAM" : "IR");
}

// ======================= GIROSKOP (MPU-6050) =====================
#if USE_MPU6050
static float gyroBias = 0.0f;

static void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static bool mpuReadGz(int16_t *gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x47);                       // GYRO_ZOUT_H
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)2) != 2) return false;
  *gz = (int16_t)((Wire.read() << 8) | Wire.read());
  return true;
}

static void gyroSetup() {
  Wire.begin(MPU_SDA_PIN, MPU_SCL_PIN);
  Wire.setClock(400000);
  mpuWrite(0x6B, 0x00);                   // uyg'otish
  mpuWrite(0x1A, 0x03);                   // DLPF ~44 Hz
  mpuWrite(0x1B, 0x00);                   // +-250 dps, 131 LSB/(daraja/s)
  delay(100);
  // Robot qimirlamay turganda 1 soniya davomida nol nuqtani o'lchash
  long sum = 0;
  int n = 0;
  for (int i = 0; i < 400; i++) {
    int16_t gz;
    if (mpuReadGz(&gz)) { sum += gz; n++; }
    delay(2);
  }
  gyroOk = (n > 300);
  gyroBias = gyroOk ? (float)sum / (float)n : 0.0f;
  if (gyroOk) Serial.printf("GYRO:OK bias=%.1f\n", gyroBias);
  else        Serial.printf("GYRO:ERR (%d/400 o'qildi)\n", n);
}

static void gyroUpdate(float dt) {
  if (!gyroOk) return;
  int16_t gz;
  if (!mpuReadGz(&gz)) return;
  float rate = ((float)gz - gyroBias) / 131.0f;
  if (fabsf(rate) < 0.4f) rate = 0.0f;    // kichik siljishni yo'qotish
  yaw += rate * dt;
}
#else
static void gyroSetup() {}
static void gyroUpdate(float) {}
#endif

// ======================= CHORRAHA BOSHQARUVI =====================
static void enterJunction(unsigned long now) {
  mode = MODE_JUNCTION;
  jState = J_WAIT;
  jSeen = 0;
  junctionCount++;
  outL = 0.0f;
  outR = 0.0f;
  setMotorsRaw(0, 0);
  jT0 = now;
  jLastReport = now;
  Serial.printf("J,%d\n", junctionCount);
}

static void startTurn(char dir, unsigned long now) {
  turnDir = dir;
  jState = J_CROSS;
  jT0 = now;
  Serial.printf("OK:TURN=%c\n", dir);
}

static void finishTurn(unsigned long now) {
  resetPidState();
  lastErr = 0.0f;
  lastSeenMs = now;
  jCooldownUntil = now + JNC_COOLDOWN_MS;
  mode = MODE_LINE;
  Serial.printf("TURN_DONE,%c\n", turnDir);
}

static void stepJunction(unsigned long now, uint8_t bits) {
  if (jState == J_WAIT) {
    setMotorsRaw(0, 0);
    digitalWrite(STATUS_LED_PIN, (now / 500) % 2);
    if (now - jLastReport >= JNC_REPEAT_MS) {
      jLastReport = now;
      Serial.printf("J,%d\n", junctionCount);
    }
    return;
  }

  // Himoya (SLOW,0) - harakatni to'xtatib turamiz, vaqtni ham "muzlatamiz"
  if (speedScale <= 0.01f) {
    setMotorsRaw(0, 0);
    jT0 += LOOP_MS;
    return;
  }

  if (jState == J_CROSS) {
    int v = (int)(baseSpeed * 0.75f * speedScale);
    setMotorsRaw(applyDeadzone((float)v), applyDeadzone((float)v));
    if (now - jT0 >= (unsigned long)crossMs) {
      if (turnDir == 'S') {
        finishTurn(now);
        return;
      }
      jState = J_SPIN;
      jT0 = now;
      yawStart = yaw;
    }
    return;
  }

  // J_SPIN: L = chapga (chap g'ildirak orqaga), R va B = o'ngga
  int s = applyDeadzone((float)spinPwm * (speedScale < 0.6f ? 0.6f : speedScale));
  if (turnDir == 'L') setMotorsRaw(-s, s);
  else                setMotorsRaw(s, -s);

  unsigned long el = now - jT0;
  bool center = (bits & CENTER_MASK) != 0;
  float target = (turnDir == 'B') ? 180.0f : 90.0f;
  bool done;
  if (gyroOk) {
    float turned = fabsf(yaw - yawStart);
    done = (turned >= target - 25.0f && center) || (turned >= target + 30.0f);
  } else {
    unsigned long minMs = (turnDir == 'B') ? (unsigned long)minSpinMs * 2UL + 200UL : (unsigned long)minSpinMs;
    done = (el >= minMs && center);
  }
  if (done) {
    finishTurn(now);
  } else if (el > TURN_TIMEOUT_MS) {
    stopAll();
    Serial.println("ERR:TURN_TIMEOUT");
  }
}

// ======================= SERIAL BUYRUQLAR ========================
static void handleLine(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  if (*line == '\0') return;

  if (line[0] == 'V' && line[1] == ',') {          // kamera: V,<err -1..1>,<holat 0/1/2> (javobsiz, ~15 Hz)
    float e = 0.0f;
    int st = 0;
    if (sscanf(line + 2, "%f,%d", &e, &st) == 2) {
      if (e > 1.0f) e = 1.0f;
      if (e < -1.0f) e = -1.0f;
      camPrevMs = camMs;
      camErr = e;
      camState = constrain(st, 0, 2);
      camMs = millis();
      camNew = true;
    }
    return;
  }
  if (strncmp(line, "SRC,", 4) == 0) {
    camSource = (strcasecmp(line + 4, "CAM") == 0);
    prefs.putBool("cam", camSource);
    stopAll();
    Serial.printf("OK:SRC=%s\n", camSource ? "CAM" : "IR");
    return;
  }
  if (strcmp(line, "PING") == 0) {
    Serial.println("PONG");
    return;
  }
  if (strcmp(line, "S") == 0 || strcmp(line, "STOP") == 0) {
    stopAll();
    Serial.println("OK:STOP");
    return;
  }
  if (strcmp(line, "GO") == 0 || strcmp(line, "LINE") == 0) {
    if (camSource && (camMs == 0 || millis() - camMs >= CAM_TIMEOUT_MS)) {
      Serial.println("ERR:NO_CAM");             // kamera ishlamasa yurmaymiz
      return;
    }
    resetPidState();
    lastErr = 0.0f;
    lastSeenMs = millis();
    speedScale = 1.0f;
    jSeen = 0;
    allLineOn = false;
    jCooldownUntil = millis() + JNC_COOLDOWN_MS;   // bekatdan chiqishda o'z chizig'ini sanamaslik
    mode = MODE_LINE;
    Serial.println("OK:LINE");
    return;
  }
  if (strncmp(line, "JNC,", 4) == 0) {
    junctionMode = (atoi(line + 4) != 0);
    jSeen = 0;
    Serial.printf("OK:JNC=%d\n", junctionMode ? 1 : 0);
    return;
  }
  if (strncmp(line, "TURN,", 5) == 0) {
    char d = line[5];
    if (d >= 'a' && d <= 'z') d = d - 'a' + 'A';
    if (d != 'L' && d != 'R' && d != 'S' && d != 'B') {
      Serial.println("ERR:TURN_DIR");
    } else if (mode != MODE_JUNCTION || jState != J_WAIT) {
      Serial.println("ERR:NOT_AT_JUNCTION");
    } else {
      startTurn(d, millis());
    }
    return;
  }
  if (strncmp(line, "JCFG,", 5) == 0) {
    int c = crossMs, s = spinPwm, m = minSpinMs;
    if (sscanf(line + 5, "%d,%d,%d", &c, &s, &m) == 3) {
      crossMs = constrain(c, 0, 2000);
      spinPwm = constrain(s, 0, 255);
      minSpinMs = constrain(m, 0, 3000);
      Serial.printf("OK:JCFG=%d,%d,%d\n", crossMs, spinPwm, minSpinMs);
    }
    return;
  }
  if (strcmp(line, "GYRO") == 0) {
    if (gyroOk) Serial.printf("YAW:%+.1f\n", yaw);
    else Serial.println("ERR:NO_GYRO");
    return;
  }
  if (strcmp(line, "GZERO") == 0) {
    yaw = 0.0f;
    Serial.println("OK:GZERO");
    return;
  }
  if (strcmp(line, "READ") == 0) {
    float err = 0.0f;
    int cnt = 0;
    uint8_t bits = readLineSensor(&err, &cnt);
    printTelemetry(bits, err, cnt);
    return;
  }
  if (strncmp(line, "MON,", 4) == 0) {
    monitorOn = (atoi(line + 4) != 0);
    Serial.printf("OK:MON=%d\n", monitorOn ? 1 : 0);
    return;
  }
  if (strcmp(line, "POL,AUTO") == 0) {
    // Chiziq ko'pi bilan 3 ta datchik ostida, qolganlari oq polda: ko'pchilik pol rangini beradi
    int highs = 0;
    for (int i = 0; i < NUM_SENSORS; i++) highs += (digitalRead(SENSOR_PINS[i]) == HIGH) ? 1 : 0;
    if (highs <= 3 && highs >= 1) {
      lineActiveHigh = true;           // pol LOW, chiziq HIGH
    } else if (highs >= 5 && highs <= 7) {
      lineActiveHigh = false;          // pol HIGH, chiziq LOW
    } else {
      Serial.printf("ERR:POL_AUTO HIGH=%d/8 - chiziqni D4/D5 ostiga qo'ying\n", highs);
      return;
    }
    prefs.putBool("pol", lineActiveHigh);
    Serial.printf("OK:POL=%d\n", lineActiveHigh ? 1 : 0);
    return;
  }
  if (strncmp(line, "POL,", 4) == 0) {
    lineActiveHigh = (atoi(line + 4) != 0);
    prefs.putBool("pol", lineActiveHigh);
    Serial.printf("OK:POL=%d\n", lineActiveHigh ? 1 : 0);
    return;
  }
  if (strncmp(line, "SLOW,", 5) == 0) {
    float s = (float)atof(line + 5);
    if (s < 0.0f) s = 0.0f;
    if (s > 1.0f) s = 1.0f;
    speedScale = s;
    if (speedScale <= 0.01f && mode == MODE_LINE) {
      setMotorsRaw(0, 0);
    }
    Serial.printf("OK:SLOW=%.2f\n", speedScale);
    return;
  }
  if (strncmp(line, "PID,", 4) == 0) {
    float p = kp, i = ki, d = kd;
    if (sscanf(line + 4, "%f,%f,%f", &p, &i, &d) == 3) {
      kp = p;
      ki = i;
      kd = d;
      Serial.printf("OK:PID=%.1f,%.2f,%.1f\n", kp, ki, kd);
    }
    return;
  }
  if (strncmp(line, "SPD,", 4) == 0) {
    int b = (int)baseSpeed, mn = minPwm, mx = maxSpeed;
    if (sscanf(line + 4, "%d,%d,%d", &b, &mn, &mx) == 3) {
      if (mx > 255) mx = 255;
      if (mx < 50) mx = 50;
      if (mn < 0) mn = 0;
      if (mn > mx) mn = mx;
      if (b < 0) b = 0;
      if (b > mx) b = mx;
      baseSpeed = (float)b;
      minPwm = mn;
      maxSpeed = mx;
      Serial.printf("OK:SPD=%d,%d,%d\n", (int)baseSpeed, minPwm, maxSpeed);
    }
    return;
  }
  if ((line[0] == 'M' || line[0] == 'm') && (line[1] == ',' || line[1] == ' ')) {
    int l = 0, r = 0;
    if (sscanf(line + 2, "%d,%d", &l, &r) == 2 || sscanf(line + 2, "%d %d", &l, &r) == 2) {
      mode = MODE_MANUAL;
      manualCmdMs = millis();
      setMotorsRaw(l, r);
      digitalWrite(STATUS_LED_PIN, (l != 0 || r != 0) ? HIGH : LOW);
    }
    return;
  }
}

// ======================= 200 HZ CHIZIQ KUZATISH ==================
static void stepLineFollower(unsigned long now, float err, int cnt) {
  if (speedScale <= 0.01f) {
    outL = 0.0f;
    outR = 0.0f;
    setMotorsRaw(0, 0);
    digitalWrite(STATUS_LED_PIN, LOW);
    return;
  }

  // SLOW faqat oldinga tezlikni kamaytiradi va minPwm dan pastga tushirmaydi. Burilish (PID)
  // kamaytirilmaydi: aks holda ikkala motor ham minPwm ga tenglashib, robot chiziqdan chiqib ketadi.
  float cruise = baseSpeed * speedScale;
  float cruiseMin = (baseSpeed < (float)minPwm) ? baseSpeed : (float)minPwm;
  if (cruise < cruiseMin) cruise = cruiseMin;

  float targetL = 0.0f;
  float targetR = 0.0f;

  if (cnt >= 7 && STOP_ON_ALL_LINE) {
    outL = 0.0f;
    outR = 0.0f;
    setMotorsRaw(0, 0);
    digitalWrite(STATUS_LED_PIN, (now / 150) % 2);
    return;
  }

  if (cnt >= 7) {
    if (!allLineOn) {
      allLineOn = true;
      allLineT0 = now;
    } else if (!junctionMode && now - allLineT0 > ALL_LINE_MAX_MS) {
      stopAll();
      Serial.println("ERR:ALL_LINE");
      return;
    }
  } else {
    allLineOn = false;
  }

  if (cnt < 7) jSeen = 0;
  if (cnt >= 7 && junctionMode && (long)(now - jCooldownUntil) >= 0) {
    if (++jSeen >= JNC_DEBOUNCE) {
      enterJunction(now);
      return;
    }
  }

  if (cnt > 0) {
    if (cnt >= 7) {
      // Chorraha / qalin ko'ndalang chiziq: to'g'riga o'tish
      targetL = cruise * 0.75f;
      targetR = cruise * 0.75f;
    } else {
      float dt = (float)LOOP_MS / 1000.0f;
      if (!camSource) {
        float rawD = hadLine ? ((err - prevErr) / dt) : 0.0f;
        if (rawD > 12.0f) rawD = 12.0f;
        if (rawD < -12.0f) rawD = -12.0f;
        dFilt = 0.65f * dFilt + 0.35f * rawD;
        prevErr = err;
      } else if (camNew) {
        // Kamera ~15 kadr/s: hosila faqat yangi kadrda, kadrlar orasidagi haqiqiy vaqt bilan.
        // Aks holda har 66 ms da bitta 5 ms lik "sakrash" hosilani buzadi.
        camNew = false;
        float fdt = (camPrevMs != 0) ? (float)(camMs - camPrevMs) / 1000.0f : 0.0f;
        float rawD = (hadLine && fdt > 0.01f && fdt < 0.3f) ? ((err - prevErr) / fdt) : 0.0f;
        if (rawD > 12.0f) rawD = 12.0f;
        if (rawD < -12.0f) rawD = -12.0f;
        dFilt = 0.5f * dFilt + 0.5f * rawD;
        prevErr = err;
      }

      integ += err * dt;
      if (integ > 0.5f) integ = 0.5f;
      if (integ < -0.5f) integ = -0.5f;

      lastErr = err;
      hadLine = true;
      lastSeenMs = now;

      float turn = kp * err + ki * integ + kd * dFilt;
      float curveFactor = 1.0f - 0.55f * fabsf(err);
      if (curveFactor < 0.35f) curveFactor = 0.35f;
      float fwd = cruise * curveFactor;

      targetL = fwd + turn;
      targetR = fwd - turn;
    }
    digitalWrite(STATUS_LED_PIN, HIGH);
  } else {
    hadLine = false;
    if ((now - lastSeenMs) < LOST_TIMEOUT_MS && fabsf(lastErr) > 0.05f) {
      float s = searchSpeed * speedScale;
      if (lastErr > 0.0f) {
        targetL = s;
        targetR = -s;
      } else {
        targetL = -s;
        targetR = s;
      }
      digitalWrite(STATUS_LED_PIN, (now / 120) % 2);
    } else {
      outL = 0.0f;
      outR = 0.0f;
      setMotorsRaw(0, 0);
      digitalWrite(STATUS_LED_PIN, (now / 350) % 2);
      return;
    }
  }

  float mx = (float)maxSpeed;
  if (targetL > mx) targetL = mx;
  if (targetL < -mx) targetL = -mx;
  if (targetR > mx) targetR = mx;
  if (targetR < -mx) targetR = -mx;

  // Silliq tezlanish (5 ms da max 20 PWM qadam)
  const float step = 20.0f;
  float dl = targetL - outL;
  float dr = targetR - outR;
  if (dl > step) dl = step;
  if (dl < -step) dl = -step;
  if (dr > step) dr = step;
  if (dr < -step) dr = -step;
  outL += dl;
  outR += dr;

  setMotorsRaw(applyDeadzone(outL), applyDeadzone(outR));
}

// ======================= SETUP & LOOP ============================
void setup() {
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, LOW);

  for (int i = 0; i < NUM_SENSORS; i++) {
    pinMode(SENSOR_PINS[i], INPUT);
  }

  pwmSetupPin(L_RPWM_PIN, 0);
  pwmSetupPin(L_LPWM_PIN, 1);
  pwmSetupPin(R_RPWM_PIN, 2);
  pwmSetupPin(R_LPWM_PIN, 3);

  stopAll();
  Serial.begin(SERIAL_BAUD);
  prefs.begin("line", false);
  lineActiveHigh = prefs.getBool("pol", LINE_ACTIVE_HIGH != 0);
  camSource = prefs.getBool("cam", LINE_SOURCE_CAM != 0);
  gyroSetup();
  lastLoopMs = millis();
  lastTelMs = millis();
  Serial.printf("READY:ESP32_LINE8 POL:%d SRC:%s\n", lineActiveHigh ? 1 : 0, camSource ? "CAM" : "IR");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      rxBuf[rxLen] = '\0';
      handleLine(rxBuf);
      rxLen = 0;
    } else if (rxLen < sizeof(rxBuf) - 1) {
      rxBuf[rxLen++] = c;
    } else {
      rxLen = 0;
    }
  }

  unsigned long now = millis();

  if (mode == MODE_MANUAL && (now - manualCmdMs > MANUAL_WDT_MS)) {
    stopAll();
  }
  // Kamera uzildi yoki Pi dasturi to'xtadi: avtomatik rejimda darhol to'xtash
  if (camSource && (mode == MODE_LINE || mode == MODE_JUNCTION) && (now - camMs >= CAM_TIMEOUT_MS)) {
    stopAll();
    Serial.println("ERR:CAM_LOST");
  }

  if (now - lastLoopMs >= LOOP_MS) {
    lastLoopMs = now;
    gyroUpdate((float)LOOP_MS / 1000.0f);
    float err = 0.0f;
    int cnt = 0;
    uint8_t bits = readLineSensor(&err, &cnt);

    if (mode == MODE_LINE) {
      stepLineFollower(now, err, cnt);
    } else if (mode == MODE_JUNCTION) {
      stepJunction(now, bits);
    }

    if (monitorOn && (now - lastTelMs >= TELEMETRY_MS)) {
      lastTelMs = now;
      printTelemetry(bits, err, cnt);
    }
  }
}
