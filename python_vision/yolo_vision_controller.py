import cv2
import serial
import time
from ultralytics import YOLO

# --- Configuration ---
# ESP32-CAM stream URL (replace with the ESP32 IP address on your network)
STREAM_URL = "http://192.168.1.100:81/stream" 

# USB Serial Port for Arduino (adjust for Windows/Linux)
# e.g., 'COM3' on Windows or '/dev/ttyUSB0' on Linux
SERIAL_PORT = "COM3"
BAUD_RATE = 115200

# Control thresholds
CENTER_TOLERANCE_PX = 40  # pixels left/right still considered "center"
TARGET_AREA = 40000  # Approximated target bounding box area to stop at

# YOLO configuration
# Class IDs to detect (0: Person, 11: Stop sign in COCO dataset)
TARGET_CLASS_ID = 0 

# Load the lightweight YOLOv8 nano model (will auto-download yolov8n.pt if missing)
print("Loading YOLOv8 Nano model...")
model = YOLO('yolov8n.pt')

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

    # We resize mostly to speed up the display and mimic the native ESP32 stream resolution
    frame = cv2.resize(frame, (640, 480))
    height, width, _ = frame.shape
    center_x = width // 2

    # Run YOLOv8 detection
    # `verbose=False` limits console spam for every frame
    results = model(frame, verbose=False)
    
    target_found = False
    largest_area = 0
    best_box = None
    target_cls_name = ""

    # Find the largest target object from the detections
    # By default, YOLOv8 returns a list of Results objects
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id == TARGET_CLASS_ID:
                # Bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)
                
                if area > largest_area:
                    largest_area = area
                    best_box = (x1, y1, x2, y2)
                    target_cls_name = model.names[cls_id]
                    target_found = True

    if target_found:
        x1, y1, x2, y2 = best_box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Draw bounding box and centroid
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
        cv2.putText(frame, f"{target_cls_name} (Area: {largest_area})", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Navigation Logic
        error = cx - center_x
        
        # Check if we are close enough
        if largest_area > TARGET_AREA:
            send_command('S') # Arrived
        else:
            if abs(error) < CENTER_TOLERANCE_PX:
                send_command('F') # Target is centered, move forward
            elif error > 0:
                send_command('R') # Target is to the right
            else:
                send_command('L') # Target is to the left
                        
    else:
        # Search behavior (spin in place)
        send_command('R') # Spin right to find target

    # Show frame for debugging
    cv2.imshow("YOLOv8 Vision Controller", frame)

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
