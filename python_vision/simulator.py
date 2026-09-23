"""SentinelBot simulator.

A virtual room with walls, obstacles and a red ball, seen through a simulated
ESP32-CAM (pseudo-3D raycaster, JPEG artifacts, sensor noise, WiFi latency).
The robot runs the *same* vision + navigation code as vision_controller.py
(robot_common.py), and SimArduino mirrors the safety logic in motor_control.ino
(watchdog, ultrasonic forward-block, minimum-PWM boost).

Controls (click the window first):
  Left click (map)   place the ball          Right click (map)  move the robot
  W/A/S/D            nudge the ball          M                  ball wanders on its own
  L                  toggle WiFi latency     SPACE              pause
  R                  reset                   Q / ESC            quit

Headless test:  python simulator.py --headless
"""
import argparse
import math
from collections import deque

import cv2
import numpy as np

from robot_common import Navigator, detect_red_target

# --- Vision config ---
# Same detection + navigation as vision_controller.py; only the noise filtering
# is a bit lighter because the simulated frame is small.
MIN_AREA = 100
TARGET_AREA = 15000

# --- Simulated camera (ESP32-CAM, QVGA) ---
FRAME_W, FRAME_H = 320, 240
FOV = math.radians(60)
FOCAL = (FRAME_W / 2) / math.tan(FOV / 2)  # pinhole focal length in pixels
CAM_HEIGHT = 10.0  # cm above the floor
CAM_FORWARD = 10.0  # camera sits on the robot's nose, not its center
JPEG_QUALITY = 40
DEFAULT_LATENCY_FRAMES = 3  # ~100ms of WiFi lag at 30fps

# --- World (1 px on the map = 1 cm) ---
ROOM_W, ROOM_H = 600, 400
WALL_HEIGHT = 60.0
BALL_RADIUS = 12.0  # a 24cm playground ball
DT = 1 / 30

# --- Robot physics ---
ROBOT_RADIUS = 13.0
MAX_WHEEL_SPEED = 80.0     # cm/s at PWM 255
MOTOR_DEADBAND_PWM = 45    # the real motors don't turn below this
WHEEL_ACCEL = 250.0        # cm/s^2, motors don't change speed instantly
EFFECTIVE_WHEELBASE = 30.0  # wider than the real 15cm because skid-steer wheels slip when turning

# --- Mirrors motor_control.ino ---
MIN_PWM = 60
SAFETY_DISTANCE_CM = 20
COMMAND_TIMEOUT_S = 1.0

# Obstacles: (x1, y1, x2, y2, BGR color, height)
BOXES = [
    (90, 60, 160, 110, (200, 120, 40), 35),    # blue crate
    (250, 170, 290, 210, (70, 150, 60), 30),   # green crate
    (430, 270, 490, 330, (0, 150, 255), 30),   # orange crate: decoy for the red filter
]
WALL_COLOR = (170, 190, 205)

UI_BG = (32, 30, 28)
UI_TEXT = (230, 230, 230)
UI_DIM = (150, 150, 150)
STATE_COLORS = {
    "TRACKING": (80, 200, 80),
    "COASTING": (60, 200, 230),
    "SEARCHING": (60, 160, 255),
    "ARRIVED": (255, 200, 80),
    "AVOIDING": (200, 110, 230),
    "EXPLORING": (230, 160, 90),
}


def build_segments():
    """Walls and box edges as line segments for the raycaster."""
    segs, colors, heights = [], [], []

    def add_rect(x1, y1, x2, y2, color, height):
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            segs.append((*a, *b))
            # Vertical (N-S) faces are drawn a bit darker, like light from one side
            shade = 0.8 if a[0] == b[0] else 1.0
            colors.append(np.array(color, dtype=np.float32) * shade)
            heights.append(height)

    add_rect(0, 0, ROOM_W, ROOM_H, WALL_COLOR, WALL_HEIGHT)
    for x1, y1, x2, y2, color, h in BOXES:
        add_rect(x1, y1, x2, y2, color, h)
    return np.array(segs, dtype=np.float32), np.array(colors), np.array(heights, dtype=np.float32)


SEGMENTS, SEG_COLORS, SEG_HEIGHTS = build_segments()


def raycast(px, py, angles):
    """Distance along each ray to the nearest wall/box face, and which segment it hit."""
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    ax, ay, bx, by = SEGMENTS.T
    ex, ey = bx - ax, by - ay
    denom = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((ax - px) * ey - (ay - py) * ex) / denom
        u = ((ax - px) * dy - (ay - py) * dx) / denom
    valid = (np.abs(denom) > 1e-9) & (t > 1e-3) & (u >= 0) & (u <= 1)
    t = np.where(valid, t, np.inf)
    idx = np.argmin(t, axis=1)
    return t[np.arange(len(angles)), idx], idx


def ray_circle(px, py, angle, cx, cy, r):
    """Distance along a ray to a circle, or inf."""
    dx, dy = math.cos(angle), math.sin(angle)
    fx, fy = px - cx, py - cy
    b = fx * dx + fy * dy
    c = fx * fx + fy * fy - r * r
    disc = b * b - c
    if disc < 0:
        return math.inf
    t = -b - math.sqrt(disc)
    return t if t > 0 else math.inf


def circle_hits_world(x, y, r):
    if x < r or y < r or x > ROOM_W - r or y > ROOM_H - r:
        return True
    for x1, y1, x2, y2, *_ in BOXES:
        nx, ny = min(max(x, x1), x2), min(max(y, y1), y2)
        if (x - nx) ** 2 + (y - ny) ** 2 < r * r:
            return True
    return False


class SimArduino:
    """Python copy of motor_control.ino's command handling and safety logic."""

    def __init__(self):
        self.requested = (0, 0)
        self.applied = (0, 0)
        self.last_command_time = 0.0
        self.blocked = False
        self.distance = 999

    def receive(self, cmd, now):
        if cmd == 'S':
            self.requested = (0, 0)
        elif cmd.startswith('M'):
            left, right = cmd[1:].split(',')
            self.requested = (max(-255, min(255, int(left))), max(-255, min(255, int(right))))
        self.last_command_time = now

    def update(self, now, distance_cm):
        self.distance = distance_cm
        if self.requested != (0, 0) and now - self.last_command_time > COMMAND_TIMEOUT_S:
            self.requested = (0, 0)  # watchdog
        left, right = self.requested
        driving_forward = (left + right) // 2 > 20
        self.blocked = driving_forward and 0 < distance_cm < SAFETY_DISTANCE_CM
        if self.blocked:
            left = right = 0
        self.applied = (self.boost(left), self.boost(right))
        return self.applied

    @staticmethod
    def boost(speed):
        if abs(speed) < 8:
            return 0
        pwm = MIN_PWM + abs(speed) * (255 - MIN_PWM) // 255
        return pwm if speed > 0 else -pwm


class World:
    def __init__(self, latency_frames=DEFAULT_LATENCY_FRAMES, seed=None):
        self.rng = np.random.default_rng(seed)
        self.latency_frames = latency_frames
        self.reset()

    def reset(self, robot=(80.0, 330.0, -0.6), ball=(470.0, 140.0)):
        self.x, self.y, self.theta = robot
        self.vl = self.vr = 0.0
        self.ball_x, self.ball_y = ball
        self.ball_vx = self.ball_vy = 0.0
        self.wander = False
        self.time = 0.0
        self.collisions = 0
        self.bumped = False
        self.trail = deque(maxlen=600)
        self.frames = deque(maxlen=self.latency_frames + 1)
        self.arduino = SimArduino()
        self.nav = Navigator(TARGET_AREA)
        self.command = 'S'
        self.last_mask = np.zeros((FRAME_H, FRAME_W), np.uint8)
        self.last_view = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        self.target = None

    # --- Sensors ---
    def camera_pos(self):
        return (self.x + CAM_FORWARD * math.cos(self.theta), self.y + CAM_FORWARD * math.sin(self.theta))

    def ultrasonic(self):
        """HC-SR04 style: narrow cone straight ahead, distance from the robot's nose in cm."""
        best = math.inf
        for off in (-0.13, 0.0, 0.13):  # ~15 degree beam
            a = self.theta + off
            d, _ = raycast(self.x, self.y, np.array([a]))
            best = min(best, d[0], ray_circle(self.x, self.y, a, self.ball_x, self.ball_y, BALL_RADIUS))
        d = best - ROBOT_RADIUS
        return int(d) if d < 400 else 999

    def render_camera(self):
        rel = np.arctan((np.arange(FRAME_W) + 0.5 - FRAME_W / 2) / FOCAL)
        angles = self.theta + rel
        cx, cy = self.camera_pos()
        dist, seg = raycast(cx, cy, angles)
        perp = np.maximum(dist * np.cos(rel), 1.0)  # no fisheye
        horizon = FRAME_H / 2
        rows = np.arange(FRAME_H)[:, None].astype(np.float32)

        # Background: dim wall-coloured sky above, checkered floor below
        img = np.empty((FRAME_H, FRAME_W, 3), np.float32)
        img[:] = (95, 100, 105)
        floor_rows = rows[int(horizon) + 1:]
        floor_d = FOCAL * CAM_HEIGHT / (floor_rows - horizon)  # perpendicular distance per row
        ray_d = floor_d / np.cos(rel)[None, :]
        fx = cx + ray_d * np.cos(angles)[None, :]
        fy = cy + ray_d * np.sin(angles)[None, :]
        checker = ((np.floor(fx / 50) + np.floor(fy / 50)) % 2)[..., None]
        floor = np.where(checker > 0, (120, 118, 112), (100, 98, 94)).astype(np.float32)
        fade = np.clip(1.15 - floor_d / 700, 0.45, 1.0)[..., None]
        img[int(horizon) + 1:] = floor * fade

        # Walls and boxes
        top = horizon - FOCAL * (SEG_HEIGHTS[seg] - CAM_HEIGHT) / perp
        bottom = horizon + FOCAL * CAM_HEIGHT / perp
        col_mask = (rows >= top[None, :]) & (rows <= bottom[None, :])
        shade = np.clip(1.1 - dist / 900, 0.4, 1.0)
        col_color = SEG_COLORS[seg] * shade[:, None]
        img = np.where(col_mask[..., None], col_color[None, :, :], img)
        img = img.astype(np.uint8)

        # Ball (with floor shadow), hidden behind anything closer
        bx, by = self.ball_x - cx, self.ball_y - cy
        bd = math.hypot(bx, by)
        brel = (math.atan2(by, bx) - self.theta + math.pi) % (2 * math.pi) - math.pi
        if abs(brel) < FOV / 2 + 0.3 and bd > BALL_RADIUS + 1:
            bperp = bd * math.cos(brel)
            if bperp > 1:
                px = FRAME_W / 2 + FOCAL * math.tan(brel)
                pr = FOCAL * BALL_RADIUS / bd
                py = horizon + FOCAL * (CAM_HEIGHT - BALL_RADIUS) / bperp
                ground = horizon + FOCAL * CAM_HEIGHT / bperp
                layer = img.copy()
                cv2.ellipse(layer, (int(px), int(ground)), (int(pr * 1.1), max(int(pr * 0.25), 1)),
                            0, 0, 360, (45, 45, 45), -1, cv2.LINE_AA)
                cv2.circle(layer, (int(px), int(py)), max(int(pr), 1), (30, 30, 190), -1, cv2.LINE_AA)
                hl = max(int(pr * 0.35), 1)
                cv2.circle(layer, (int(px - pr * 0.3), int(py - pr * 0.35)), hl, (90, 90, 245), -1, cv2.LINE_AA)
                visible = dist > bd - BALL_RADIUS
                img[:, visible] = layer[:, visible]

        # Camera imperfections: sensor noise + JPEG compression like the ESP32
        noise = self.rng.normal(0, 5, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return cv2.imdecode(jpg, cv2.IMREAD_COLOR)

    # --- Simulation step ---
    def step(self):
        self.time += DT
        self.move_ball()

        # Camera -> (WiFi latency) -> vision -> navigation -> serial -> Arduino
        self.frames.append(self.render_camera())
        frame = self.frames[0].copy()
        target, mask = detect_red_target(frame, MIN_AREA, erode_iterations=1)
        if target:
            cx, cy, area, c = target
            left, right = self.nav.update(cx, FRAME_W, area, self.arduino.blocked)
            ((x, y), r) = cv2.minEnclosingCircle(c)
            cv2.circle(frame, (int(x), int(y)), int(r) + 2, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 10, 2)
        else:
            left, right = self.nav.update(None, FRAME_W, 0, self.arduino.blocked)
        left, right = int(round(left)), int(round(right))
        self.command = 'S' if left == 0 and right == 0 else f"M{left},{right}"
        self.arduino.receive(self.command, self.time)
        self.target = target
        self.last_view, self.last_mask = frame, mask

        pwm_l, pwm_r = self.arduino.update(self.time, self.ultrasonic())
        self.drive(pwm_l, pwm_r)

    def drive(self, pwm_l, pwm_r):
        def wheel_target(pwm):
            if abs(pwm) < MOTOR_DEADBAND_PWM:
                return 0.0
            v = (abs(pwm) - MOTOR_DEADBAND_PWM) / (255 - MOTOR_DEADBAND_PWM) * MAX_WHEEL_SPEED
            return math.copysign(v, pwm)

        step = WHEEL_ACCEL * DT
        self.vl += max(-step, min(step, wheel_target(pwm_l) - self.vl))
        self.vr += max(-step, min(step, wheel_target(pwm_r) - self.vr))

        # Differential drive. Screen y points down, so +theta turns right (clockwise).
        v = (self.vl + self.vr) / 2
        w = (self.vl - self.vr) / EFFECTIVE_WHEELBASE
        self.theta = (self.theta + w * DT + math.pi) % (2 * math.pi) - math.pi
        nx = self.x + v * math.cos(self.theta) * DT
        ny = self.y + v * math.sin(self.theta) * DT
        hits_ball = math.hypot(nx - self.ball_x, ny - self.ball_y) < ROBOT_RADIUS + BALL_RADIUS
        if circle_hits_world(nx, ny, ROBOT_RADIUS) or hits_ball:
            if not self.bumped:
                self.collisions += 1
            self.bumped = True
            self.vl = self.vr = 0.0
        else:
            self.bumped = False
            self.x, self.y = nx, ny
        self.trail.append((int(self.x), int(self.y)))

    def move_ball(self):
        if not self.wander:
            return
        self.ball_vx += self.rng.normal(0, 8)
        self.ball_vy += self.rng.normal(0, 8)
        speed = math.hypot(self.ball_vx, self.ball_vy)
        if speed > 35:
            self.ball_vx, self.ball_vy = self.ball_vx / speed * 35, self.ball_vy / speed * 35
        nx, ny = self.ball_x + self.ball_vx * DT, self.ball_y + self.ball_vy * DT
        if circle_hits_world(nx, ny, BALL_RADIUS) or \
                math.hypot(nx - self.x, ny - self.y) < ROBOT_RADIUS + BALL_RADIUS:
            self.ball_vx, self.ball_vy = -self.ball_vx, -self.ball_vy
        else:
            self.ball_x, self.ball_y = nx, ny

    def place_ball(self, x, y):
        if not circle_hits_world(x, y, BALL_RADIUS):
            self.ball_x, self.ball_y = float(x), float(y)

    def place_robot(self, x, y):
        if not circle_hits_world(x, y, ROBOT_RADIUS):
            self.x, self.y = float(x), float(y)
            self.trail.clear()

    def ball_distance(self):
        return math.hypot(self.ball_x - self.x, self.ball_y - self.y)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
PANEL_W = 480  # camera view is shown at 1.5x
DASH_W, DASH_H = ROOM_W + PANEL_W + 30, ROOM_H + 150


def draw_map(world):
    m = np.full((ROOM_H, ROOM_W, 3), (236, 233, 228), np.uint8)
    for i in range(0, ROOM_W, 50):
        cv2.line(m, (i, 0), (i, ROOM_H), (222, 218, 212), 1)
    for i in range(0, ROOM_H, 50):
        cv2.line(m, (0, i), (ROOM_W, i), (222, 218, 212), 1)

    # FOV cone, shaded where the camera can actually see
    angles = world.theta + np.linspace(-FOV / 2, FOV / 2, 40)
    d, _ = raycast(world.x, world.y, angles)
    pts = [(int(world.x), int(world.y))] + [
        (int(world.x + dd * math.cos(a)), int(world.y + dd * math.sin(a))) for a, dd in zip(angles, d)]
    overlay = m.copy()
    cv2.fillPoly(overlay, [np.array(pts)], (190, 225, 250))
    m = cv2.addWeighted(overlay, 0.55, m, 0.45, 0)

    for x1, y1, x2, y2, color, _ in BOXES:
        cv2.rectangle(m, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(m, (x1, y1), (x2, y2), (60, 60, 60), 1)
    cv2.rectangle(m, (0, 0), (ROOM_W - 1, ROOM_H - 1), (90, 90, 90), 3)

    if len(world.trail) > 1:
        cv2.polylines(m, [np.array(world.trail)], False, (200, 150, 110), 2, cv2.LINE_AA)

    # Ball
    cv2.circle(m, (int(world.ball_x), int(world.ball_y)), int(BALL_RADIUS), (30, 30, 200), -1, cv2.LINE_AA)
    cv2.circle(m, (int(world.ball_x), int(world.ball_y)), int(BALL_RADIUS), (20, 20, 120), 1, cv2.LINE_AA)

    # Ultrasonic beam
    us = world.arduino.distance
    beam = min(us, 150) + ROBOT_RADIUS
    us_color = (40, 40, 230) if world.arduino.blocked else (120, 170, 120)
    ex, ey = world.x + beam * math.cos(world.theta), world.y + beam * math.sin(world.theta)
    cv2.line(m, (int(world.x), int(world.y)), (int(ex), int(ey)), us_color, 1, cv2.LINE_AA)

    # Robot body (rotated rectangle) with wheels and heading
    c, s = math.cos(world.theta), math.sin(world.theta)

    def rot(lx, ly):
        return (int(world.x + lx * c - ly * s), int(world.y + lx * s + ly * c))

    body = np.array([rot(-13, -10), rot(13, -10), rot(13, 10), rot(-13, 10)])
    for side in (-1, 1):
        wheel = np.array([rot(-9, side * 10), rot(9, side * 10), rot(9, side * 13), rot(-9, side * 13)])
        cv2.fillPoly(m, [wheel], (40, 40, 40), cv2.LINE_AA)
    cv2.fillPoly(m, [body], (190, 110, 40), cv2.LINE_AA)
    cv2.polylines(m, [body], True, (110, 60, 20), 1, cv2.LINE_AA)
    cv2.circle(m, rot(10, 0), 3, (255, 255, 255), -1, cv2.LINE_AA)  # camera
    return m


def put(img, text, org, color=UI_TEXT, scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_bar(img, x, y, w, value, label):
    """Horizontal bar centered at zero for a signed PWM value."""
    cv2.rectangle(img, (x, y), (x + w, y + 12), (60, 58, 55), -1)
    mid = x + w // 2
    end = int(mid + value / 255 * (w // 2))
    color = (80, 200, 80) if value >= 0 else (60, 120, 230)
    cv2.rectangle(img, (min(mid, end), y), (max(mid, end), y + 12), color, -1)
    cv2.line(img, (mid, y - 2), (mid, y + 14), UI_DIM, 1)
    put(img, f"{label} {value:+4d}", (x + w + 10, y + 11), UI_TEXT, 0.45)


def draw_dashboard(world, paused, fps):
    dash = np.full((DASH_H, DASH_W, 3), UI_BG, np.uint8)
    put(dash, "SentinelBot Simulator", (10, 24), UI_TEXT, 0.7, 2)
    dash[35:35 + ROOM_H, 10:10 + ROOM_W] = draw_map(world)

    px = ROOM_W + 20
    put(dash, f"Robot camera ({world.latency_frames * 33} ms lag)", (px, 24), UI_DIM, 0.5)
    cam = cv2.resize(world.last_view, (PANEL_W, PANEL_W * 3 // 4), interpolation=cv2.INTER_NEAREST)
    dash[35:35 + cam.shape[0], px:px + PANEL_W] = cam

    # HUD under the camera
    y0 = 35 + cam.shape[0] + 15
    mask_small = cv2.cvtColor(cv2.resize(world.last_mask, (160, 120)), cv2.COLOR_GRAY2BGR)
    dash[y0:y0 + 120, px:px + 160] = mask_small
    put(dash, "vision mask", (px + 4, y0 + 114), (0, 200, 255), 0.4)

    hx = px + 175
    state = world.nav.state
    if world.arduino.blocked:
        state_text, state_color = "BLOCKED", (60, 60, 240)
    else:
        state_text, state_color = state, STATE_COLORS.get(state, UI_TEXT)
    cv2.rectangle(dash, (hx, y0), (hx + 140, y0 + 28), state_color, -1)
    put(dash, state_text, (hx + 10, y0 + 20), (20, 20, 20), 0.6, 2)
    put(dash, f"serial: {world.command}", (hx, y0 + 50), UI_TEXT, 0.45)
    pwm_l, pwm_r = world.arduino.applied
    draw_bar(dash, hx, y0 + 62, 150, pwm_l, "L")
    draw_bar(dash, hx, y0 + 82, 150, pwm_r, "R")
    us = world.arduino.distance
    put(dash, f"ultrasonic: {'--' if us >= 999 else f'{us} cm'}", (hx, y0 + 115), UI_TEXT, 0.45)
    area = int(world.target[2]) if world.target else 0
    put(dash, f"target area: {area}/{TARGET_AREA}", (hx, y0 + 133), UI_TEXT, 0.45)

    # Bottom strip under the map
    y1 = 35 + ROOM_H + 22
    put(dash, f"t={world.time:5.1f}s  ball dist={world.ball_distance():4.0f}cm  "
              f"bumps={world.collisions}  {fps:4.0f} fps" + ("   PAUSED" if paused else "") +
              ("   BALL WANDERING" if world.wander else ""), (10, y1), UI_TEXT, 0.48)
    put(dash, "L-click: place ball   R-click: move robot   W/A/S/D: nudge ball   M: wander",
        (10, y1 + 24), UI_DIM, 0.45)
    put(dash, "L: toggle lag   SPACE: pause   R: reset   Q: quit", (10, y1 + 44), UI_DIM, 0.45)
    return dash


def run_interactive(latency):
    world = World(latency)
    paused = False
    window = "SentinelBot Simulator"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        mx, my = x - 10, y - 35
        if not (0 <= mx < ROOM_W and 0 <= my < ROOM_H):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            world.place_ball(mx, my)
        elif event == cv2.EVENT_RBUTTONDOWN:
            world.place_robot(mx, my)

    cv2.setMouseCallback(window, on_mouse)
    fps, tick = 0.0, cv2.getTickCount()
    print("Simulator running. Click the window, then press Q to quit.")

    while True:
        if not paused:
            world.step()
        now = cv2.getTickCount()
        fps = 0.9 * fps + 0.1 * (cv2.getTickFrequency() / max(now - tick, 1))
        tick = now
        cv2.imshow(window, draw_dashboard(world, paused, fps))

        key = cv2.waitKey(max(1, int(DT * 1000) - 8)) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('r'):
            world.reset()
        elif key == ord('m'):
            world.wander = not world.wander
        elif key == ord('l'):
            world.latency_frames = 0 if world.latency_frames else DEFAULT_LATENCY_FRAMES
            world.frames = deque(maxlen=world.latency_frames + 1)
        elif key in (ord('w'), ord('a'), ord('s'), ord('d')):
            dx = {ord('a'): -10, ord('d'): 10}.get(key, 0)
            dy = {ord('w'): -10, ord('s'): 10}.get(key, 0)
            world.place_ball(world.ball_x + dx, world.ball_y + dy)
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


# (robot x, y, heading), ball (x, y), description
SCENARIOS = [
    ((80, 330, -0.6), (470, 140), "ball ahead across the room"),
    ((300, 330, -math.pi / 2), (80, 250), "ball off to the left"),
    ((500, 80, 0.0), (120, 180), "ball behind the robot"),
    ((200, 330, 0.0), (330, 190), "ball near the green crate"),
    ((560, 200, math.pi), (380, 300), "ball next to the orange decoy"),
]


def run_scenario(latency, robot, ball, max_seconds, seed=0):
    """Returns (arrived, world) once the robot has stayed ARRIVED for half a second."""
    world = World(latency, seed=seed)
    world.reset(robot=robot, ball=ball)
    arrived_frames = 0
    while world.time < max_seconds and arrived_frames < 15:
        world.step()
        arrived_frames = arrived_frames + 1 if world.nav.state == "ARRIVED" else 0
    return arrived_frames >= 15, world


def random_scenarios(count, seed):
    rng = np.random.default_rng(seed)

    def free_spot(r):
        while True:
            x, y = rng.uniform(20, ROOM_W - 20), rng.uniform(20, ROOM_H - 20)
            if not circle_hits_world(x, y, r + 15):
                return float(x), float(y)

    scenarios = []
    while len(scenarios) < count:
        (rx, ry), ball = free_spot(ROBOT_RADIUS), free_spot(BALL_RADIUS)
        if math.hypot(rx - ball[0], ry - ball[1]) > 90:
            scenarios.append(((rx, ry, float(rng.uniform(-math.pi, math.pi))), ball,
                              f"random #{len(scenarios) + 1}"))
    return scenarios


def run_headless(latency, max_seconds, random_count=0, seed=1):
    scenarios = random_scenarios(random_count, seed) if random_count else SCENARIOS
    failures, times = 0, []
    for i, (robot, ball, name) in enumerate(scenarios):
        ok, world = run_scenario(latency, robot, ball, max_seconds, seed=i)
        failures += not ok
        if ok:
            times.append(world.time)
        if not ok or not random_count:
            where = f"robot=({robot[0]:.0f},{robot[1]:.0f}) ball=({ball[0]:.0f},{ball[1]:.0f})" if random_count else ""
            print(f"{'PASS' if ok else 'FAIL'}  {name:32s} t={world.time:5.1f}s  "
                  f"final dist={world.ball_distance():5.1f}cm  bumps={world.collisions}  "
                  f"{'' if ok else world.nav.state} {where}", flush=True)
    avg = sum(times) / len(times) if times else 0
    print(f"{len(scenarios) - failures}/{len(scenarios)} reached the ball (average {avg:.1f}s)")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulator for the SentinelBot vision controller.")
    parser.add_argument("--headless", action="store_true",
                        help="Run test scenarios without windows and report whether the robot reaches the ball")
    parser.add_argument("--latency", type=int, default=DEFAULT_LATENCY_FRAMES,
                        help="Camera latency in frames (default: %(default)s, ~33ms each)")
    parser.add_argument("--timeout", type=float, default=40.0, help="Seconds per headless scenario")
    parser.add_argument("--random", type=int, default=0, metavar="N",
                        help="With --headless: run N random robot/ball placements instead of the fixed scenarios")
    parser.add_argument("--seed", type=int, default=1, help="Seed for --random")
    args = parser.parse_args()
    if args.headless:
        raise SystemExit(run_headless(args.latency, args.timeout, args.random, args.seed))
    run_interactive(args.latency)
