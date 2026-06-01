import argparse
import sys
import time

import cv2

from person_bbox_detector import PersonBBoxConfig, PersonBBoxDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time YOLO person bbox detection from a camera."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera device index.")
    parser.add_argument("--width", type=int, default=1280, help="Camera frame width.")
    parser.add_argument("--height", type=int, default=720, help="Camera frame height.")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path.")
    parser.add_argument("--conf", type=float, default=0.35, help="Person confidence.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size.")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, or GPU index such as 0.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print("Camera could not be opened: {}".format(args.camera), file=sys.stderr)
        return 1

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    try:
        detector = PersonBBoxDetector(
            PersonBBoxConfig(
                model_path=args.model,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
            )
        )
        print("YOLO device: {}".format(detector.device))

        window_name = "YOLO Person BBox"
        previous_time = time.perf_counter()

        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("Failed to read a frame from camera.", file=sys.stderr)
                return 1

            output = detector.process(frame)

            current_time = time.perf_counter()
            elapsed = current_time - previous_time
            previous_time = current_time
            fps = 1.0 / elapsed if elapsed > 0.0 else 0.0
            cv2.putText(
                output,
                "FPS: {:.1f}".format(fps),
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("Error: {}".format(exc), file=sys.stderr)
        return 1
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
