"""Shared pieces for the SentinelBot control station.

Everything that the HSV controller, the YOLO controller and the simulator
have in common lives here so the three can't drift apart:

- command-line config (stream URL, serial port, ...)
- RobotLink: serial link to the Arduino with a heartbeat for its watchdog
- VideoSource: MJPEG stream reader that reconnects when WiFi hiccups
- detect_red_target: the HSV colour tracker
- Navigator: turns a target position/size into smooth wheel speeds

Serial protocol (see motor_control.ino):
  "M<left>,<right>\n"  signed wheel PWM, -255..255 (e.g. "M180,120\n")
  "S\n"                 stop
  F/B/L/R still work for manual testing from the Serial Monitor.
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np

# --- Defaults ---
DEFAULT_STREAM_URL = "http://192.168.1.100:81/stream"
DEFAULT_SERIAL_PORT = "COM3"  # e.g. 'COM3' on Windows or '/dev/ttyUSB0' on Linux
DEFAULT_BAUD_RATE = 115200

# Re-send the current command this often so the Arduino watchdog
# (COMMAND_TIMEOUT_MS in motor_control.ino) knows we're still alive.
HEARTBEAT_S = 0.2

# Color threshold for Red Ball (HSV)
# Note: Red wraps around in HSV (0-10 and 170-180 in OpenCV representation)
LOWER_COLOR = np.array([0, 120, 70])
UPPER_COLOR = np.array([10, 255, 255])
LOWER_COLOR_ALT = np.array([170, 120, 70])
UPPER_COLOR_ALT = np.array([180, 255, 255])

# Driving (PWM, 0-255, same scale as motor_control.ino)
CRUISE_SPEED = 190     # forward speed when the target is centered and far away
APPROACH_SPEED = 90    # forward speed right before stopping
TURN_GAIN = 150        # extra left/right speed at full steering error
SEARCH_SPEED = 130     # spin speed while looking for a lost target
LOST_GRACE_FRAMES = 8  # keep going for this many frames when the target flickers out
SEARCH_FRAMES = 90     # about one full spin; after that, go explore
EXPLORE_FRAMES = 45    # drive forward this long to get a new view
EXPLORE_SPEED = 170
STALL_FRAMES = 60      # ~2s of driving at the target...
STALL_GROWTH = 1.08    # ...without it getting 8% bigger means we're stuck

# Obstacle avoidance maneuver, in frames (~30 per second): back up, turn away, drive past
AVOID_STEPS = [
    ("back", 12, (-140, -140)),
    ("turn", 14, (150, -150)),   # (left, right) for turning right; mirrored for left
    ("pass", 30, (170, 170)),
]


def parse_args(description, stop_area):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--stream", default=DEFAULT_STREAM_URL,
                        help="ESP32-CAM stream URL, or a webcam index like 0 (default: %(default)s)")
    parser.add_argument("--port", default=DEFAULT_SERIAL_PORT,
                        help="Arduino serial port (default: %(default)s)")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD_RATE)
    parser.add_argument("--no-serial", action="store_true",
                        help="Don't connect to the Arduino (vision-only testing)")
    parser.add_argument("--stop-area", type=int, default=stop_area,
                        help="Target area in px^2 at which the robot stops (default: %(default)s)")
    return parser.parse_args()


class RobotLink:
    """Serial link to the Arduino. Works without hardware when port is None."""

    def __init__(self, port, baud=DEFAULT_BAUD_RATE):
        self.current_command = 'S'
        self.blocked = False  # Arduino says something is right in front of it
        self._last_sent = 0.0
        self._rx = ""
        self.arduino = None
        if port is None:
            print("Serial disabled (vision-only mode).")
            return
        try:
            import serial
            self.arduino = serial.Serial(port, baud, timeout=0)
            time.sleep(2)  # Wait for Arduino to reset
            print(f"Connected to Arduino on {port}")
        except Exception as e:
            print(f"Failed to connect to Serial: {e}")
            print("Continuing without serial (vision-only mode).")

    def drive(self, left, right):
        """Set signed wheel speeds (-255..255). (0, 0) sends a stop."""
        left = int(max(-255, min(255, round(left))))
        right = int(max(-255, min(255, round(right))))
        self.send('S' if left == 0 and right == 0 else f"M{left},{right}")

    def send(self, cmd):
        """Send a raw command ('S', 'F', 'M120,-80', ...)."""
        if cmd != self.current_command:
            self.current_command = cmd
            self._write(cmd)
        elif time.monotonic() - self._last_sent > HEARTBEAT_S:
            self._write(cmd)  # heartbeat
        self._drain()

    def _write(self, cmd):
        self._last_sent = time.monotonic()
        if self.arduino:
            try:
                self.arduino.write((cmd + "\n").encode('utf-8'))
            except Exception as e:
                print(f"Serial write failed: {e}")
                self.arduino = None

    def _drain(self):
        # Echo Arduino messages without blocking, and track its obstacle reports
        # so the Navigator can steer around things.
        if not self.arduino:
            return
        try:
            if self.arduino.in_waiting:
                self._rx += self.arduino.read(self.arduino.in_waiting).decode(errors='ignore')
        except Exception:
            return
        *lines, self._rx = self._rx.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("Obstacle"):
                self.blocked = True
            elif line.startswith("Path clear"):
                self.blocked = False
            print(f"[arduino] {line}")

    def close(self):
        self.send('S')
        if self.arduino:
            self.arduino.close()


class VideoSource:
    """Reads frames from the ESP32 stream (or a webcam), reconnecting on drops."""

    RECONNECT_DELAY_S = 1.0

    def __init__(self, source):
        self.source = int(source) if str(source).isdigit() else source
        self.cap = self._open()
        if not self.cap.isOpened() and not isinstance(self.source, int):
            print(f"Warning: Could not open video stream from {self.source}")
            print("Falling back to local webcam (0)")
            self.source = 0
            self.cap = self._open()
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source {self.source}")

    def _open(self):
        return cv2.VideoCapture(self.source)

    def read(self):
        """Returns a frame, or None if the frame was lost (caller should stop the robot)."""
        ret, frame = self.cap.read()
        if ret:
            return frame
        print("Failed to grab frame, reconnecting...")
        self.cap.release()
        time.sleep(self.RECONNECT_DELAY_S)
        self.cap = self._open()
        return None

    def release(self):
        self.cap.release()


def detect_red_target(frame, min_area, erode_iterations=2):
    """Find the largest red blob.

    Returns (target, mask) where target is (cx, cy, area, contour) or None.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)
    mask2 = cv2.inRange(hsv, LOWER_COLOR_ALT, UPPER_COLOR_ALT)
    mask = mask1 | mask2

    # Clean up mask
    mask = cv2.erode(mask, None, iterations=erode_iterations)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    M = cv2.moments(c)
    if area <= min_area or M["m00"] == 0:
        return None, mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy, area, c), mask


class Navigator:
    """Turns target observations into smooth differential-drive wheel speeds.

    - Steering is proportional: the further off-center, the harder it turns,
      so the robot drives in arcs instead of stop / spin / go.
    - It slows down as the target gets bigger (closer) and stops at stop_area.
    - If the target flickers out for a few frames it keeps its last speeds,
      then spins toward the side the target was last seen on.
    - If a full spin finds nothing (target hidden behind something), it drives
      forward for a bit to get a new view, then searches again.
    - If the Arduino reports an obstacle, or the target stops getting bigger
      while driving at it (stuck), it backs up, turns away and drives past,
      trying the other side if it gets blocked again.

    `state` is one of TRACKING, ARRIVED, COASTING, SEARCHING, EXPLORING, AVOIDING (for HUDs).
    """

    def __init__(self, stop_area):
        self.stop_area = stop_area
        self.state = "SEARCHING"
        self.last_side = 1  # +1 = last seen on the right, -1 = left
        self.lost_frames = LOST_GRACE_FRAMES
        self.last_speeds = (0, 0)
        self.avoid_step = None  # index into AVOID_STEPS while avoiding
        self.avoid_frames = 0
        self.avoid_side = 1
        self.search_frames = 0
        self.explore_frames = None  # counting while exploring
        self.area_history = deque(maxlen=STALL_FRAMES)

    def update(self, cx, frame_width, area, blocked=False):
        """cx/area of the target, or cx=None if nothing was found. Returns (left, right).

        blocked: the Arduino's ultrasonic sensor is stopping forward motion.
        """
        in_pass_phase = self.avoid_step is not None and AVOID_STEPS[self.avoid_step][0] == "pass"
        if blocked and (self.avoid_step is None or in_pass_phase):
            # Start (or restart, going the other way) the avoidance maneuver
            self.avoid_side = -self.avoid_side if in_pass_phase else self.last_side
            self.avoid_step, self.avoid_frames = 0, 0
        if self.avoid_step is not None:
            speeds = self._avoid()
            if speeds is not None:
                return speeds

        if cx is None:
            self.lost_frames += 1
            if self.lost_frames <= LOST_GRACE_FRAMES:
                self.state = "COASTING"
                return self.last_speeds
            self.area_history.clear()
            if self.explore_frames is not None:
                # Target is probably hidden behind something: drive somewhere new
                self.explore_frames += 1
                if self.explore_frames <= EXPLORE_FRAMES:
                    self.state = "EXPLORING"
                    return (EXPLORE_SPEED, EXPLORE_SPEED)
                self.explore_frames = None
                self.search_frames = 0
            self.search_frames += 1
            if self.search_frames > SEARCH_FRAMES:
                self.explore_frames = 0  # a full spin found nothing
            self.state = "SEARCHING"
            return (SEARCH_SPEED * self.last_side, -SEARCH_SPEED * self.last_side)

        self.lost_frames = 0
        self.search_frames = 0
        self.explore_frames = None
        # -1 (far left) .. +1 (far right)
        error = (cx - frame_width / 2) / (frame_width / 2)
        if abs(error) > 0.1:
            self.last_side = 1 if error > 0 else -1

        if area > self.stop_area:
            self.state = "ARRIVED"
            self.last_speeds = (0, 0)
            return self.last_speeds

        self.state = "TRACKING"
        # Slow down as the target fills more of the frame
        closeness = min(area / self.stop_area, 1.0)
        forward = CRUISE_SPEED - (CRUISE_SPEED - APPROACH_SPEED) * closeness
        # Don't charge forward while the target is way off to the side
        forward *= max(0.0, 1.0 - 1.6 * abs(error))
        turn = TURN_GAIN * error

        # Stall detection: driving forward but the target isn't getting any bigger
        # means we're stuck on something the ultrasonic beam missed.
        if forward > 60:
            self.area_history.append(area)
            if len(self.area_history) == STALL_FRAMES and area < self.area_history[0] * STALL_GROWTH:
                self.area_history.clear()
                self.avoid_side = self.last_side
                self.avoid_step, self.avoid_frames = 0, 0
                return self._avoid()
        else:
            self.area_history.clear()

        self.last_speeds = (forward + turn, forward - turn)
        return self.last_speeds

    def _avoid(self):
        """Next speeds of the avoidance maneuver, or None once it's finished."""
        name, frames, (left, right) = AVOID_STEPS[self.avoid_step]
        if self.avoid_frames >= frames:
            self.avoid_step += 1
            self.avoid_frames = 0
            if self.avoid_step >= len(AVOID_STEPS):
                self.avoid_step = None
                self.lost_frames = LOST_GRACE_FRAMES  # don't coast on pre-maneuver speeds
                return None
            name, frames, (left, right) = AVOID_STEPS[self.avoid_step]
        self.avoid_frames += 1
        self.state = "AVOIDING"
        if name == "turn" and self.avoid_side < 0:
            left, right = right, left
        return (left, right)
