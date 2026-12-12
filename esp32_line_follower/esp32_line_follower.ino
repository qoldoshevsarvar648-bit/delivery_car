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
 *   POL,<0|1>            -> Chiziq qutbliligi: 1 = chiziq ustida HIGH, 0 = LOW
 *   READ                 -> D1..D8 holatini 1 marta chiqarish
 *   MON,<0|1>            -> Har 200 ms da telemetriya chiqarishni yoqish/o'chirish
 *   PING                 -> Javob: PONG
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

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

// ======================= BOSHQARUV PARAMETRLARI ==================
#define LOOP_MS           5     // 200 Hz PID sikl
#define MANUAL_WDT_MS     500   // Qo'lda rejim (M,...) uchun watchdog
#define LOST_TIMEOUT_MS   800   // Chiziq yo'qolganda qidirish vaqti
#define TELEMETRY_MS      200

static float kp = 95.0f;
static float ki = 0.0f;
static float kd = 18.0f;

static float baseSpeed   = 135.0f;
static int   minPwm      = 115;
static int   maxSpeed    = 200;
static float searchSpeed = 125.0f;
static float speedScale  = 1.0f;
static bool  lineActiveHigh = (LINE_ACTIVE_HIGH != 0);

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
  MODE_MANUAL = 2
};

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
static uint8_t readLineSensor(float *errOut, int *countOut) {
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
  const char *mStr = (mode == MODE_LINE) ? "LINE" : (mode == MODE_MANUAL ? "MANUAL" : "STOP");
  Serial.printf("SENS:%s CNT:%d ERR:%+.2f L:%d R:%d MODE:%s\n",
                binStr, cnt, err, appliedL, appliedR, mStr);
}

// ======================= SERIAL BUYRUQLAR ========================
static void handleLine(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  if (*line == '\0') return;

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
    resetPidState();
    lastErr = 0.0f;
    lastSeenMs = millis();
    speedScale = 1.0f;
    mode = MODE_LINE;
    Serial.println("OK:LINE");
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
  if (strncmp(line, "POL,", 4) == 0) {
    lineActiveHigh = (atoi(line + 4) != 0);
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

  if (cnt > 0) {
    if (cnt >= 7) {
      // Chorraha / qalin ko'ndalang chiziq: to'g'riga o'tish
      targetL = cruise * 0.75f;
      targetR = cruise * 0.75f;
    } else {
      float dt = (float)LOOP_MS / 1000.0f;
      float rawD = hadLine ? ((err - prevErr) / dt) : 0.0f;
      if (rawD > 12.0f) rawD = 12.0f;
      if (rawD < -12.0f) rawD = -12.0f;
      dFilt = 0.65f * dFilt + 0.35f * rawD;

      integ += err * dt;
      if (integ > 0.5f) integ = 0.5f;
      if (integ < -0.5f) integ = -0.5f;

      prevErr = err;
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
  lastLoopMs = millis();
  lastTelMs = millis();
  Serial.println("READY:ESP32_LINE8");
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

  if (now - lastLoopMs >= LOOP_MS) {
    lastLoopMs = now;
    float err = 0.0f;
    int cnt = 0;
    uint8_t bits = readLineSensor(&err, &cnt);

    if (mode == MODE_LINE) {
      stepLineFollower(now, err, cnt);
    }

    if (monitorOn && (now - lastTelMs >= TELEMETRY_MS)) {
      lastTelMs = now;
      printTelemetry(bits, err, cnt);
    }
  }
}
