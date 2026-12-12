/*
 * KinectRobotPi - 2 Motorli ESP32 Kontroller (1-bosqich: Line Following)
 *
 * Raspberry Pi (motors.py -> SerialMotors) bilan USB Serial (115200 bod) orqali
 * ishlaydi. Protokol:
 *   Pi -> ESP32 : "M,<chap>,<o'ng>\n"  (-255 .. 255)
 *                 "S\n" yoki "STOP\n"   (darhol to'xtatish)
 *                 "PING\n"              (javob: "PONG\n")
 *
 * Motor drayver tanlash:
 *   USE_BTS7960 = 0  -> L298N (ENA/IN1/IN2 + ENB/IN3/IN4) [standart]
 *   USE_BTS7960 = 1  -> 2x BTS7960 / IBT-2 (RPWM/LPWM)
 *
 * Xavfsizlik:
 *   500 ms davomida "M,..." buyrug'i kelmasa motorlar avtomatik to'xtaydi (watchdog).
 *   Arduino-ESP32 Core 2.x va 3.x bilan mos.
 */

#define USE_BTS7960   1      // 0 = L298N, 1 = 2x BTS7960
#define SERIAL_BAUD   115200
#define WATCHDOG_MS   500
#define INVERT_LEFT   1      // Chap motor teskari aylansa 1 qiling
#define INVERT_RIGHT  0      // O'ng motor teskari aylansa 1 qiling

#define PWM_FREQ      1000
#define PWM_BITS      8

#define STATUS_LED    2

#if USE_BTS7960
  // 2x BTS7960 (IBT-2) pinlari (R_EN va L_EN ni 5V/3.3V ga ulang)
  #define L_RPWM_PIN  25
  #define L_LPWM_PIN  26
  #define R_RPWM_PIN  27
  #define R_LPWM_PIN  14
#else
  // L298N pinlari (ESP32 xavfsiz GPIOlar)
  #define ENA_PIN     25     // Chap motor tezlik (PWM)
  #define IN1_PIN     26     // Chap yo'nalish 1
  #define IN2_PIN     27     // Chap yo'nalish 2
  #define ENB_PIN     14     // O'ng motor tezlik (PWM)
  #define IN3_PIN     19     // O'ng yo'nalish 1
  #define IN4_PIN     21     // O'ng yo'nalish 2
#endif

#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  #define ESP32_CORE_V3 1
#else
  #define ESP32_CORE_V3 0
#endif

static unsigned long lastCmdMs = 0;
static bool watchdogTripped = true;
static char rxBuf[64];
static uint8_t rxLen = 0;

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

static int clampSpeed(int v) {
  if (v > 255) return 255;
  if (v < -255) return -255;
  return v;
}

#if USE_BTS7960
static void driveChannel(uint8_t rPin, uint8_t rCh, uint8_t lPin, uint8_t lCh, int spd) {
  spd = clampSpeed(spd);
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
#else
static void driveL298N(uint8_t enPin, uint8_t enCh, uint8_t inA, uint8_t inB, int spd) {
  spd = clampSpeed(spd);
  if (spd > 0) {
    digitalWrite(inA, HIGH);
    digitalWrite(inB, LOW);
    pwmWritePin(enPin, enCh, (uint8_t)spd);
  } else if (spd < 0) {
    digitalWrite(inA, LOW);
    digitalWrite(inB, HIGH);
    pwmWritePin(enPin, enCh, (uint8_t)(-spd));
  } else {
    digitalWrite(inA, LOW);
    digitalWrite(inB, LOW);
    pwmWritePin(enPin, enCh, 0);
  }
}
#endif

static void setMotors(int leftSpd, int rightSpd) {
  leftSpd = clampSpeed(leftSpd);
  rightSpd = clampSpeed(rightSpd);
  if (INVERT_LEFT)  leftSpd = -leftSpd;
  if (INVERT_RIGHT) rightSpd = -rightSpd;

#if USE_BTS7960
  driveChannel(L_RPWM_PIN, 0, L_LPWM_PIN, 1, leftSpd);
  driveChannel(R_RPWM_PIN, 2, R_LPWM_PIN, 3, rightSpd);
#else
  driveL298N(ENA_PIN, 0, IN1_PIN, IN2_PIN, leftSpd);
  driveL298N(ENB_PIN, 1, IN3_PIN, IN4_PIN, rightSpd);
#endif
}

static void stopMotors() {
  setMotors(0, 0);
  digitalWrite(STATUS_LED, LOW);
}

static void handleLine(char *line) {
  while (*line == ' ' || *line == '\t') line++;
  if (*line == '\0') return;

  if (strcmp(line, "PING") == 0) {
    Serial.println("PONG");
    return;
  }
  if (strcmp(line, "S") == 0 || strcmp(line, "STOP") == 0) {
    stopMotors();
    watchdogTripped = true;
    return;
  }
  if ((line[0] == 'M' || line[0] == 'm') && (line[1] == ',' || line[1] == ' ')) {
    int l = 0, r = 0;
    if (sscanf(line + 2, "%d,%d", &l, &r) == 2 || sscanf(line + 2, "%d %d", &l, &r) == 2) {
      setMotors(l, r);
      lastCmdMs = millis();
      watchdogTripped = false;
      digitalWrite(STATUS_LED, (l != 0 || r != 0) ? HIGH : LOW);
    }
  }
}

void setup() {
  pinMode(STATUS_LED, OUTPUT);
  digitalWrite(STATUS_LED, LOW);

#if USE_BTS7960
  pwmSetupPin(L_RPWM_PIN, 0);
  pwmSetupPin(L_LPWM_PIN, 1);
  pwmSetupPin(R_RPWM_PIN, 2);
  pwmSetupPin(R_LPWM_PIN, 3);
#else
  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  pinMode(IN3_PIN, OUTPUT);
  pinMode(IN4_PIN, OUTPUT);
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);
  digitalWrite(IN3_PIN, LOW);
  digitalWrite(IN4_PIN, LOW);
  pwmSetupPin(ENA_PIN, 0);
  pwmSetupPin(ENB_PIN, 1);
#endif

  stopMotors();
  Serial.begin(SERIAL_BAUD);
  lastCmdMs = millis();
  Serial.println("READY:KINECT_ESP32");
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
      // Buffer to'lib ketdi - xavfsiz reset
      rxLen = 0;
    }
  }

  if (!watchdogTripped && (millis() - lastCmdMs > WATCHDOG_MS)) {
    stopMotors();
    watchdogTripped = true;
  }
}
