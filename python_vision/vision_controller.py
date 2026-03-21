import cv2
import numpy as np
import serial
import time

# --- Configuration ---
# ESP32-CAM stream URL (replace with the ESP32 IP address on your network)
STREAM_URL = "http://192.168.1.100:81/stream" 

# USB Serial Port for Arduino (adjust for Windows/Linux)
# e.g., 'COM3' on Windows or '/dev/ttyUSB0' on Linux
SERIAL_PORT = "COM3"
BAUD_RATE = 115200

# Color threshold for Red Ball (HSV)
LOWER_COLOR = np.array([0, 120, 70])
UPPER_COLOR = np.array([10, 255, 255])

# Alternate Red HSV range (for wrapping around hue 180)
LOWER_COLOR_ALT = np.array([170, 120, 70])
UPPER_COLOR_ALT = np.array([180, 255, 255])

# Control thresholds
CENTER_TOLERANCE_PX = 40  # pixels left/right still considered "center"
MIN_AREA = 500  # Minimum contour area to avoid noise
TARGET_AREA = 15000  # Approximated target bounding box area to stop at

# Initialize Serial Connection
try:
    arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2) # Wait for Arduino to reset
    print(f"Connected to Arduino on {SERIAL_PORT}")
except Exception as e:
    print(f"Failed to connect to Serial: {e}")
    # We continue without serial if testing just vision
    arduino = None

# Open video stream
cap = cv2.VideoCapture(STREAM_URL)
if not cap.isOpened():
    print(f"Warning: Could not open video stream from {STREAM_URL}")
    print("Falling back to local webcam (0)")
    cap = cv2.VideoCapture(0)

current_command = 'S'

def send_command(cmd):
    global current_command
    if cmd != current_command:
        current_command = cmd
        print(f"Command -> {cmd}")
        if arduino:
            arduino.write(cmd.encode('utf-8'))

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Resize for faster processing (optional)
    frame = cv2.resize(frame, (320, 240))
    height, width, _ = frame.shape
    center_x = width // 2

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Threshold the image
    # Note: Red wraps around in HSV (0-10 and 170-180 in OpenCV representation)
    mask1 = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)
    mask2 = cv2.inRange(hsv, LOWER_COLOR_ALT, UPPER_COLOR_ALT)
    mask = mask1 | mask2

    # Clean up mask
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    target_found = False

    if len(contours) > 0:
        # Get the largest contour
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area > MIN_AREA:
            target_found = True
            
            # Compute centroid
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                # Draw bounding circle and centroid
                ((x, y), radius) = cv2.minEnclosingCircle(c)
                cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

                # Navigation Logic
                error = cx - center_x
                
                # Check if we are close enough (the ball takes up most of the view)
                if area > TARGET_AREA:
                    send_command('S') # Arrived
                else:
                    if abs(error) < CENTER_TOLERANCE_PX:
                        send_command('F') # Target is centered, move forward
                    elif error > 0:
                        send_command('R') # Target is to the right
                    else:
                        send_command('L') # Target is to the left
                        
    if not target_found:
        # Search behavior (spin in place)
        send_command('R') # Spin right to find target

    # Show masks & frames for debugging
    cv2.imshow("Original Frame", frame)
    cv2.imshow("Color Mask", mask)

    # Check for quit ('q')
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        send_command('S')
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
if arduino:
    arduino.close()
