// c:\Users\Owner\SentinelBot\arduino\motor_control\motor_control.ino

// Pin Definitions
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

// Control settings
const int MAX_SPEED = 200; // PWM [0, 255]
const int TURN_SPEED = 150;
const int SAFETY_DISTANCE_CM = 20;

char currentCommand = 'S';

void setup() {
  Serial.begin(115200);
  
  // Motor setup
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENB, OUTPUT);
  
  // Ultrasonic setup
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  
  stopMotors();
  Serial.println("Robot Ready. Waiting for commands...");
}

void loop() {
  // Check safety first
  long distance = measureDistance();
  
  if (distance > 0 && distance < SAFETY_DISTANCE_CM) {
    if (currentCommand == 'F') { // Only auto-stop if moving forward
      Serial.print("Obstacle detected at ");
      Serial.print(distance);
      Serial.println(" cm. Stopping!");
      currentCommand = 'S';
      stopMotors();
    }
  }

  // Read commands from serial
  if (Serial.available() > 0) {
    char newCmd = Serial.read();
    
    // Ignore newline chars
    if (newCmd == '\n' || newCmd == '\r') {
      return;
    }
    
    if(newCmd != currentCommand) {
        currentCommand = toupper(newCmd);
        executeCommand(currentCommand);
    }
  }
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

void executeCommand(char cmd) {
  Serial.print("Command received: ");
  Serial.println(cmd);

  switch(cmd) {
    case 'F':
      moveForward();
      break;
    case 'B':
      moveBackward();
      break;
    case 'L':
      turnLeft();
      break;
    case 'R':
      turnRight();
      break;
    case 'S':
      stopMotors();
      break;
    default:
      Serial.println("Invalid command.");
      stopMotors();
      break;
  }
}

void moveForward() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  analogWrite(ENA, MAX_SPEED);
  
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
  analogWrite(ENB, MAX_SPEED);
}

void moveBackward() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  analogWrite(ENA, MAX_SPEED);
  
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
  analogWrite(ENB, MAX_SPEED);
}

void turnLeft() {
  // Left backward, Right forward (spin left)
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  analogWrite(ENA, TURN_SPEED);
  
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
  analogWrite(ENB, TURN_SPEED);
}

void turnRight() {
  // Left forward, Right backward (spin right)
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  analogWrite(ENA, TURN_SPEED);
  
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
  analogWrite(ENB, TURN_SPEED);
}

void stopMotors() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  analogWrite(ENA, 0);
  
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
  analogWrite(ENB, 0);
}
