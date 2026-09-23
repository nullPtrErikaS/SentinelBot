// SentinelBot motor controller (Arduino UNO)
//
// Serial protocol (115200 baud):
//   M<left>,<right>\n  signed wheel speeds, -255..255 (e.g. "M180,120")
//   F = forward, B = backward, L = spin left, R = spin right, S = stop
// The PC re-sends the current command every ~200ms as a heartbeat. If no valid
// command arrives for COMMAND_TIMEOUT_MS the robot stops (e.g. the Python script
// crashed or the USB cable came out). Any other characters are ignored.

// ---------------------------------------------------------------
// Motor driver selection
//   1 = Elegoo Smart Robot Car V4 shield (TB6612FNG)
//   0 = generic L298N wiring
// ---------------------------------------------------------------
#define USE_ELEGOO_V4_SHIELD 1

#if USE_ELEGOO_V4_SHIELD
// Elegoo V4 shield: one direction pin per side + standby pin
const int PWMA = 5;  // Right motor speed
const int AIN1 = 7;  // Right motor direction
const int PWMB = 6;  // Left motor speed
const int BIN1 = 8;  // Left motor direction
const int STBY = 3;  // Driver enable

// Ultrasonic Sensor Pins
const int TRIG_PIN = 13;
const int ECHO_PIN = 12;
#else
// Motor control pins (L298N)
const int ENA = 5; // Left motor speed
const int IN1 = 7; // Left motor forward
const int IN2 = 8; // Left motor backward
const int IN3 = 9; // Right motor forward
const int IN4 = 11; // Right motor backward
const int ENB = 6; // Right motor speed

// Ultrasonic Sensor Pins
const int TRIG_PIN = 12;
const int ECHO_PIN = 13;
#endif

// Control settings
const int MAX_SPEED = 200; // PWM [0, 255], used by the F/B letter commands
const int TURN_SPEED = 150; // used by the L/R letter commands
const int MIN_PWM = 60; // Below this the motors just hum; small speeds get boosted to it
const int SAFETY_DISTANCE_CM = 20;
const unsigned long COMMAND_TIMEOUT_MS = 1000;
const unsigned long DISTANCE_INTERVAL_MS = 60; // Don't ping faster than echoes can die out

int requestedLeft = 0, requestedRight = 0; // What the PC asked for
int appliedLeft = 0, appliedRight = 0;     // What the motors are actually doing
bool blocked = false;
unsigned long lastCommandTime = 0;
unsigned long lastDistanceTime = 0;
long lastDistance = 999;

// Buffer for "M<left>,<right>" commands
char lineBuf[16];
byte lineLen = 0;
bool readingSpeeds = false;

void setup() {
  Serial.begin(115200);

#if USE_ELEGOO_V4_SHIELD
  pinMode(PWMA, OUTPUT);
  pinMode(AIN1, OUTPUT);
  pinMode(PWMB, OUTPUT);
  pinMode(BIN1, OUTPUT);
  pinMode(STBY, OUTPUT);
#else
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENB, OUTPUT);
#endif

  // Ultrasonic setup
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  stopMotors();
  Serial.println("Robot Ready. Waiting for commands...");
}

void loop() {
  readCommands();

  // Watchdog: stop if the PC has gone quiet
  bool moving = requestedLeft != 0 || requestedRight != 0;
  if (moving && millis() - lastCommandTime > COMMAND_TIMEOUT_MS) {
    Serial.println("Command timeout. Stopping!");
    requestedLeft = requestedRight = 0;
  }

  if (millis() - lastDistanceTime >= DISTANCE_INTERVAL_MS) {
    lastDistanceTime = millis();
    lastDistance = measureDistance();
  }

  // Safety: refuse to drive forward into an obstacle, but resume on its own
  // once the path is clear (the PC keeps sending speeds via the heartbeat).
  // Spinning in place and reversing are still allowed so the robot can get out.
  int left = requestedLeft, right = requestedRight;
  bool drivingForward = (left + right) / 2 > 20;
  bool obstacle = lastDistance > 0 && lastDistance < SAFETY_DISTANCE_CM;
  if (drivingForward && obstacle) {
    left = right = 0;
    if (!blocked) {
      Serial.print("Obstacle detected at ");
      Serial.print(lastDistance);
      Serial.println(" cm. Stopping!");
    }
  } else if (blocked) {
    Serial.println("Path clear.");
  }
  blocked = drivingForward && obstacle;

  if (left != appliedLeft || right != appliedRight) {
    appliedLeft = left;
    appliedRight = right;
    setMotors(boostSpeed(left), boostSpeed(right));
  }
}

void readCommands() {
  while (Serial.available() > 0) {
    char c = Serial.read();

    if (readingSpeeds) {
      if (c == '\n' || c == '\r') {
        lineBuf[lineLen] = '\0';
        readingSpeeds = false;
        parseSpeeds();
      } else if (lineLen < sizeof(lineBuf) - 1) {
        lineBuf[lineLen++] = c;
      } else {
        readingSpeeds = false; // Too long, drop it
      }
      continue;
    }

    switch (toupper(c)) {
      case 'M': readingSpeeds = true; lineLen = 0; break;
      case 'F': setRequested(MAX_SPEED, MAX_SPEED); break;
      case 'B': setRequested(-MAX_SPEED, -MAX_SPEED); break;
      case 'L': setRequested(-TURN_SPEED, TURN_SPEED); break; // Left backward, Right forward (spin left)
      case 'R': setRequested(TURN_SPEED, -TURN_SPEED); break; // Left forward, Right backward (spin right)
      case 'S': setRequested(0, 0); break;
      default: break; // Ignore newlines and noise
    }
  }
}

void parseSpeeds() {
  char* comma = strchr(lineBuf, ',');
  if (comma == NULL) return;
  *comma = '\0';
  setRequested(atoi(lineBuf), atoi(comma + 1));
}

void setRequested(int left, int right) {
  requestedLeft = constrain(left, -255, 255);
  requestedRight = constrain(right, -255, 255);
  lastCommandTime = millis();
}

// Map 1..255 onto MIN_PWM..255 so gentle steering corrections still move the wheels
int boostSpeed(int speed) {
  if (abs(speed) < 8) return 0;
  int pwm = MIN_PWM + (long)abs(speed) * (255 - MIN_PWM) / 255;
  return speed > 0 ? pwm : -pwm;
}

// Distance measurement
long measureDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000); // 30ms timeout ~5m
  if (duration == 0) return 999; // Timeout (no object)

  long distance = duration * 0.034 / 2; // Speed of sound wave divided by 2
  return distance;
}

void stopMotors() {
  setMotors(0, 0);
}

// Speeds are signed PWM values: positive = forward, negative = backward
void setMotors(int left, int right) {
#if USE_ELEGOO_V4_SHIELD
  digitalWrite(STBY, (left != 0 || right != 0) ? HIGH : LOW);
  digitalWrite(BIN1, left >= 0 ? HIGH : LOW);
  analogWrite(PWMB, abs(left));
  digitalWrite(AIN1, right >= 0 ? HIGH : LOW);
  analogWrite(PWMA, abs(right));
#else
  digitalWrite(IN1, left > 0 ? HIGH : LOW);
  digitalWrite(IN2, left < 0 ? HIGH : LOW);
  analogWrite(ENA, abs(left));

  digitalWrite(IN3, right > 0 ? HIGH : LOW);
  digitalWrite(IN4, right < 0 ? HIGH : LOW);
  analogWrite(ENB, abs(right));
#endif
}
