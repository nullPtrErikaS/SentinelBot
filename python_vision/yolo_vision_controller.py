import cv2
from ultralytics import YOLO

from robot_common import Navigator, RobotLink, VideoSource, parse_args

# --- Configuration ---
# Stream URL / serial port are command-line options, see `python yolo_vision_controller.py --help`
TARGET_AREA = 40000  # Approximated target bounding box area to stop at

# YOLO configuration
# Class IDs to detect (0: Person, 11: Stop sign in COCO dataset)
TARGET_CLASS_ID = 0
CONFIDENCE = 0.4


def find_largest_target(results, class_id):
    """Returns (x1, y1, x2, y2, area) of the largest box of class_id, or None."""
    best = None
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) != class_id:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            area = (x2 - x1) * (y2 - y1)
            if best is None or area > best[4]:
                best = (x1, y1, x2, y2, area)
    return best


def main():
    args = parse_args("Follow an object detected by YOLOv8 Nano.", TARGET_AREA)

    # Load the lightweight YOLOv8 nano model (will auto-download yolov8n.pt if missing)
    print("Loading YOLOv8 Nano model...")
    model = YOLO('yolov8n.pt')
    target_name = model.names[TARGET_CLASS_ID]

    robot = RobotLink(None if args.no_serial else args.port, args.baud)
    video = VideoSource(args.stream)
    nav = Navigator(args.stop_area)

    try:
        while True:
            frame = video.read()
            if frame is None:
                robot.send('S')  # Don't drive blind while the stream reconnects
                continue

            # We resize mostly to speed up the display and keep the stop area consistent
            frame = cv2.resize(frame, (640, 480))
            width = frame.shape[1]

            # `verbose=False` limits console spam for every frame
            results = model(frame, classes=[TARGET_CLASS_ID], conf=CONFIDENCE, verbose=False)
            target = find_largest_target(results, TARGET_CLASS_ID)

            if target:
                x1, y1, x2, y2, area = target
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Draw bounding box and centroid
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(frame, f"{target_name} (Area: {area})", (x1, max(y1 - 10, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                robot.drive(*nav.update(cx, width, area, robot.blocked))
            else:
                robot.drive(*nav.update(None, width, 0, robot.blocked))

            cv2.putText(frame, f"{nav.state}  {robot.current_command}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Show frame for debugging
            cv2.imshow("YOLOv8 Vision Controller", frame)

            # Check for quit ('q')
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Always stop the robot, even on Ctrl+C or a crash
        robot.close()
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
