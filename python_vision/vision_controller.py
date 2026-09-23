import cv2

from robot_common import Navigator, RobotLink, VideoSource, detect_red_target, parse_args

# --- Configuration ---
# Stream URL / serial port are command-line options, see `python vision_controller.py --help`
MIN_AREA = 500  # Minimum contour area to avoid noise
TARGET_AREA = 15000  # Approximated target area to stop at


def main():
    args = parse_args("Chase a red ball using HSV color tracking.", TARGET_AREA)
    robot = RobotLink(None if args.no_serial else args.port, args.baud)
    video = VideoSource(args.stream)
    nav = Navigator(args.stop_area)

    try:
        while True:
            frame = video.read()
            if frame is None:
                robot.send('S')  # Don't drive blind while the stream reconnects
                continue

            # Resize for faster processing
            frame = cv2.resize(frame, (320, 240))
            width = frame.shape[1]

            target, mask = detect_red_target(frame, MIN_AREA)

            if target:
                cx, cy, area, c = target
                # Draw bounding circle and centroid
                ((x, y), radius) = cv2.minEnclosingCircle(c)
                cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                robot.drive(*nav.update(cx, width, area, robot.blocked))
            else:
                robot.drive(*nav.update(None, width, 0, robot.blocked))

            cv2.putText(frame, f"{nav.state}  {robot.current_command}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Show masks & frames for debugging
            cv2.imshow("Original Frame", frame)
            cv2.imshow("Color Mask", mask)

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
