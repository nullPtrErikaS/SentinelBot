import cv2
import numpy as np
import math
import time

# --- Configuration ---
# Color threshold for Red Ball (HSV)
LOWER_COLOR = np.array([0, 120, 70])
UPPER_COLOR = np.array([10, 255, 255])
LOWER_COLOR_ALT = np.array([170, 120, 70])
UPPER_COLOR_ALT = np.array([180, 255, 255])

# Control logic thresholds
CENTER_TOLERANCE_PX = 40
MIN_AREA = 100
TARGET_AREA = 15000

# Simulated Camera Settings
FOV = math.radians(60) # 60 degrees Field of View
FRAME_W = 320
FRAME_H = 240

# Simulated Robot Settings
robot_x = 300.0
robot_y = 300.0
robot_theta = 0.0 # radians

# Simulated Target
target_x = 450.0
target_y = 150.0
target_radius_world = 15.0

# Movement specs
current_command = 'S'
move_speed = 3.0
turn_speed = 0.08

def send_command(cmd):
    global current_command
    if cmd != current_command:
        current_command = cmd
        print(f"Command -> {cmd}")

def update_physics():
    global robot_x, robot_y, robot_theta
    if current_command == 'F':
        robot_x += move_speed * math.cos(robot_theta)
        robot_y += move_speed * math.sin(robot_theta)
    elif current_command == 'B':
        robot_x -= move_speed * math.cos(robot_theta)
        robot_y -= move_speed * math.sin(robot_theta)
    elif current_command == 'L':
        robot_theta -= turn_speed # math canvas coordinates (y down) means left is negative theta
    elif current_command == 'R':
        robot_theta += turn_speed

def get_simulated_camera_frame():
    # 1. Create a gray "wall" background
    frame = np.ones((FRAME_H, FRAME_W, 3), dtype=np.uint8) * 180
    
    # 2. Draw a fake floor
    cv2.rectangle(frame, (0, FRAME_H//2), (FRAME_W, FRAME_H), (100, 100, 100), -1)
    
    # 3. Calculate distance and angle to target
    dx = target_x - robot_x
    dy = target_y - robot_y
    distance = math.sqrt(dx*dx + dy*dy)
    
    angle_to_target = math.atan2(dy, dx)
    
    # Relative angle to robot's current facing (normalized -pi to pi)
    rel_angle = (angle_to_target - robot_theta + math.pi) % (2 * math.pi) - math.pi
    
    # 4. If target is within FOV, render it as a 2D projection
    if abs(rel_angle) < FOV / 2:
        # Map relative angle to x-pixel from center 
        # Left of FOV is -FOV/2 (pixel 0), Right is FOV/2 (pixel width)
        px = int((rel_angle + FOV/2) / FOV * FRAME_W)
        
        # Estimate apparent size (simple perspective projection)
        if distance > 1:
            apparent_radius = int((200 * target_radius_world) / distance)
        else:
            apparent_radius = 500
            
        py = FRAME_H // 2
        # Draw target as slightly dark red BGR
        cv2.circle(frame, (px, py), apparent_radius, (20, 20, 200), -1)
        
    # 5. Add a little noise so the vision algorithm has to work for it
    noise = np.random.randint(0, 20, (FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame = cv2.add(frame, noise)
    
    return frame

def draw_overhead_view():
    view = np.ones((400, 600, 3), dtype=np.uint8) * 240
    
    # Draw floor grid
    for i in range(0, 600, 50):
        cv2.line(view, (i, 0), (i, 400), (200, 200, 200), 1)
    for i in range(0, 400, 50):
        cv2.line(view, (0, i), (600, i), (200, 200, 200), 1)

    # Draw target (Red)
    cv2.circle(view, (int(target_x), int(target_y)), int(target_radius_world), (0, 0, 255), -1)
    
    # Draw robot (Blue rectangle + circle)
    rx, ry = int(robot_x), int(robot_y)
    cv2.circle(view, (rx, ry), 15, (255, 0, 0), -1)
    
    # Draw robot direction
    end_x = int(rx + 25 * math.cos(robot_theta))
    end_y = int(ry + 25 * math.sin(robot_theta))
    cv2.line(view, (rx, ry), (end_x, end_y), (0, 255, 0), 3)
    
    # Draw FOV cone
    fov_left = robot_theta - FOV/2
    fov_right = robot_theta + FOV/2
    cv2.line(view, (rx, ry), (int(rx + 200*math.cos(fov_left)), int(ry + 200*math.sin(fov_left))), (180, 180, 255), 1)
    cv2.line(view, (rx, ry), (int(rx + 200*math.cos(fov_right)), int(ry + 200*math.sin(fov_right))), (180, 180, 255), 1)
    
    # Add controls text
    cv2.putText(view, "W/A/S/D: Move Target | Q: Quit", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)
    cv2.putText(view, f"Cmd: {current_command}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)

    return view

print("Starting Simulation Engine (Press 'Q' on any image window to exit)")

while True:
    # 1. Update kinematics based on current command
    update_physics()
    
    # 2. Get environment inputs
    frame = get_simulated_camera_frame()
    overhead = draw_overhead_view()
    
    # ----------------------------------------------------
    # 3. IDENTICAL Vision Algorithm from vision_controller.py
    # ----------------------------------------------------
    center_x = FRAME_W // 2
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    mask1 = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)
    mask2 = cv2.inRange(hsv, LOWER_COLOR_ALT, UPPER_COLOR_ALT)
    mask = mask1 | mask2

    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    target_found = False

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area > MIN_AREA:
            target_found = True
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                # Draw UI overlays over simulated view
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

                error = cx - center_x
                if area > TARGET_AREA:
                    send_command('S')
                else:
                    if abs(error) < CENTER_TOLERANCE_PX:
                        send_command('F')
                    elif error > 0:
                        send_command('R')
                    else:
                        send_command('L')

    if not target_found:
        send_command('R') # Search

    # 4. Render outputs
    cv2.imshow("1. Virtual Room Overhead View", overhead)
    cv2.imshow("2. Robot Camera Frame", frame)
    cv2.imshow("3. Computer Vision Mask", mask)

    # Keyboard Controls to move target around
    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('w'): # Target up
        target_y -= 10
    elif key == ord('s'): # Target down
        target_y += 10
    elif key == ord('a'): # Target left
        target_x -= 10
    elif key == ord('d'): # Target right
        target_x += 10

cv2.destroyAllWindows()
