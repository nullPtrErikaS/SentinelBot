# SentinelBot: Vision-Guided Autonomous Navigation

This repository contains the software and scaffolding for an autonomous mobile robot using an Elegoo Smart Robot Car V4 (Arduino UNO + ESP32-CAM).

## Architecture

1. **`arduino/motor_control/`**: 
   - The C++ code (`.ino`) for the Arduino UNO. 
   - Handles the L298N motor driver, reads the ultrasonic sensor for collision avoidance, and listens to serial commands (`F`, `B`, `L`, `R`, `S`).
2. **`esp32_cam/stream_server/`**: 
   - The C++ code (`.ino`) for the ESP32-CAM module.
   - Spins up a minimal, low-latency MJPEG video server over WiFi (`http://<IP>:81/stream`). 
3. **`python_vision/`**:
   - The Python control station code (`vision_controller.py`).
   - Captures the MJPEG stream, uses OpenCV to apply HSV thresholding, tracks the target red ball, and sends serial motor commands back to the Arduino.

## Quick Start Setup

### 1. Arduino Setup
- Upload `arduino/motor_control/motor_control.ino` to the Arduino UNO.
- Verify motor pins match the Elegoo layout. We've used generic L298N pins (IN1=7, IN2=8, IN3=9, IN4=11, ENA=5, ENB=6). Make sure to adjust the constants if you are using the specific Elegoo motor shield headers.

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
- Open `vision_controller.py` and modify the following constants:
  - `STREAM_URL`: Update to the IP address outputted by the ESP32-CAM (e.g., `http://192.168.1.100:81/stream`).
  - `SERIAL_PORT`: Update to the COM port/TTY path of your Arduino UNO.
- Make sure the Arduino is plugged into your laptop via USB to enable the serial command flow!
- Run the controller:
   ```bash
   python vision_controller.py
   ```

## Development and Extension
- **Simulation**: Want to add simulation? Build a 2D kinematic model in Python that accepts the same serial commands.
- **Improved CV**: Upgrade from basic HSV color filtering to an object detection model like YOLOv8 Nano!
