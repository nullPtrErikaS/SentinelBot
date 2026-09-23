# SentinelBot: Vision-Guided Autonomous Navigation

This repository contains the software and scaffolding for an autonomous mobile robot using an Elegoo Smart Robot Car V4 (Arduino UNO + ESP32-CAM).

## Architecture

1. **`arduino/motor_control/`**: 
   - The C++ code (`.ino`) for the Arduino UNO. 
   - Drives the motors (Elegoo V4 TB6612 shield or a generic L298N), reads the ultrasonic sensor for collision avoidance, and listens to serial wheel-speed commands (see [Serial Protocol](#serial-protocol)).
   - Includes a watchdog: if no command arrives for 1 second (script crashed, cable unplugged) the robot stops.
2. **`esp32_cam/stream_server/`**: 
   - The C++ code (`.ino`) for the ESP32-CAM module.
   - Spins up a minimal, low-latency MJPEG video server over WiFi (`http://<IP>:81/stream`). 
3. **`python_vision/`**:
   - `vision_controller.py`: captures the MJPEG stream, uses OpenCV HSV thresholding to track a red ball, and sends serial motor commands back to the Arduino.
   - `yolo_vision_controller.py`: same idea, but follows an object detected by YOLOv8 Nano (a person by default).
   - `simulator.py`: a virtual room with a simulated ESP32-CAM view, obstacles and ultrasonic sensor that runs the same vision + navigation logic. No hardware needed.
   - `robot_common.py`: the shared serial link, video reader, color tracker and navigation logic used by all three.

## Quick Start Setup

### 1. Arduino Setup
- Open `arduino/motor_control/motor_control.ino`.
- Pick your motor driver with `USE_ELEGOO_V4_SHIELD` at the top of the file:
  - `1` (default): Elegoo Smart Robot Car V4 shield (TB6612: PWMA=5, AIN1=7, PWMB=6, BIN1=8, STBY=3, ultrasonic TRIG=13/ECHO=12).
  - `0`: generic L298N wiring (IN1=7, IN2=8, IN3=9, IN4=11, ENA=5, ENB=6, ultrasonic TRIG=12/ECHO=13).
- Upload to the Arduino UNO. On the Elegoo shield, slide the serial switch away from the camera while uploading.
- If the robot turns the wrong way or drives backwards, swap the motor wires (or flip the direction logic in `setMotors`).

### 2. ESP32-CAM Setup
- Open `esp32_cam/stream_server/stream_server.ino` in the Arduino IDE.
- Update the `ssid` and `password` with your WiFi credentials.
- Select "AI Thinker ESP32-CAM" as your board and upload (you may need an FTDI programmer if not using the baseboard).
- Open the Serial Monitor at 115200 baud to get the IP address.

### 3. Python Setup
- Navigate to the `python_vision` directory in your terminal.
- Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
- Try the simulator first (no hardware needed):
   ```bash
   python simulator.py
   ```
  Click the window first, then: left-click the map to place the ball, right-click to move the robot, `M` makes the ball wander around, `L` toggles the simulated WiFi lag, `SPACE` pauses, `R` resets, `Q` quits.
- Plug the Arduino into your laptop via USB, then run the controller with your ESP32 IP and serial port:
   ```bash
   python vision_controller.py --stream http://192.168.1.100:81/stream --port COM3
   ```
- Useful options (same for `yolo_vision_controller.py`):
  - `--no-serial`: vision only, just print the commands.
  - `--stream 0`: use your laptop webcam instead of the ESP32-CAM.
  - `--stop-area 20000`: how big the target must look before the robot stops.
- Press `q` in the video window to quit. The robot is always sent a stop command on exit.

## How It Works
1. The PC grabs a frame from the ESP32-CAM and finds the target (the largest red blob, or the largest YOLO box).
2. **Steering is proportional:** the further the target is off-center, the harder the robot turns, so it drives smooth arcs instead of stop / spin / go. It slows down as the target gets bigger and stops once it looks big enough.
3. **Losing the target:** if it flickers out for a few frames the robot keeps going; after that it spins toward the side it was last seen on. If a full spin finds nothing (the ball is hidden behind something), it drives forward to get a new view and searches again.
4. **Obstacles:** the Arduino won't drive forward while something is closer than 20 cm. When it reports that, or when the target stops getting bigger while driving at it (stuck on something the sensor missed), the PC backs up, turns away and drives past the obstacle, trying the other side if it gets blocked again.
5. **Watchdog:** the PC re-sends the current command every 200 ms. If that stops for 1 second the Arduino stops the motors.

## Serial Protocol
115200 baud, one command per line:

| Command | Meaning |
|---|---|
| `M<left>,<right>` | Signed wheel speeds, -255 to 255 (e.g. `M180,120` curves right) |
| `S` | Stop |
| `F` / `B` / `L` / `R` | Forward / back / spin left / spin right, handy for testing from the Serial Monitor |

The Arduino replies with `Obstacle detected at N cm. Stopping!` and `Path clear.` so the PC knows when it's blocked. Small speeds are boosted to at least `MIN_PWM` so gentle corrections still turn the wheels; raise it if your motors hum without moving.

## Testing
Run the simulator's test scenarios (ball ahead, behind, beside obstacles, next to an orange decoy) without opening any windows:
```bash
python simulator.py --headless
```
For a tougher check, run random robot/ball placements (the robot often starts with the ball hidden behind a crate):
```bash
python simulator.py --headless --random 40
```
Tuning knobs for the driving behavior (`CRUISE_SPEED`, `TURN_GAIN`, `AVOID_STEPS`, ...) are at the top of `python_vision/robot_common.py`. Re-run the headless test after changing them.
