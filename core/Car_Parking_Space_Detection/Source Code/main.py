"""Car parking space detection.

Counts free/occupied bays in a parking-lot video by measuring how much
"texture" (edges from a car body) falls inside each annotated bay rectangle.
Bay rectangles come from CarParkPos, which is produced by ParkingSpacePicker.py.

Usage:
    python main.py                      # play the bundled Assets/carPark.mp4
    python main.py --source 0           # use webcam 0
    python main.py --image Assets/carParkImg.png
    python main.py --no-display --save-frame out.png
"""

import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_SOURCE = BASE_DIR / "Assets" / "carPark.mp4"
DEFAULT_POSITIONS = BASE_DIR / "CarParkPos"

WINDOW_NAME = "Parking Space Viewer"

COLOR_FREE = (0, 255, 0)
COLOR_TAKEN = (0, 0, 255)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Count free parking bays in a video or still image.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="Video file path, or a camera index such as 0.")
    parser.add_argument("--image", default=None,
                        help="Run on a single still image instead of a video.")
    parser.add_argument("--positions", default=str(DEFAULT_POSITIONS),
                        help="Pickle file holding the list of bay top-left corners.")
    parser.add_argument("--width", type=int, default=107, help="Bay width in pixels.")
    parser.add_argument("--height", type=int, default=48, help="Bay height in pixels.")
    parser.add_argument("--threshold", type=int, default=900,
                        help="Non-zero pixel count above which a bay counts as occupied.")
    parser.add_argument("--output", default=None,
                        help="Optional path to write the annotated video to.")
    parser.add_argument("--save-frame", default=None,
                        help="Write the first annotated frame to this path and exit.")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open a window (useful on headless machines).")
    parser.add_argument("--no-loop", action="store_true",
                        help="Stop at the end of the video instead of replaying it.")
    return parser.parse_args(argv)


def load_positions(path):
    """Load and validate the bay corner list written by ParkingSpacePicker.py."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            "Position file not found: {}\n"
            "Run ParkingSpacePicker.py first to mark the parking bays.".format(path))
    try:
        with open(path, "rb") as f:
            positions = pickle.load(f)
    except (pickle.UnpicklingError, EOFError, ValueError) as exc:
        raise SystemExit("Could not read position file {}: {}".format(path, exc))

    if not isinstance(positions, list) or not positions:
        raise SystemExit("Position file {} holds no parking bays.".format(path))

    cleaned = []
    for entry in positions:
        try:
            x, y = entry
            cleaned.append((int(x), int(y)))
        except (TypeError, ValueError):
            raise SystemExit("Malformed entry in {}: {!r}".format(path, entry))
    return cleaned


def open_capture(source):
    """Open a video file or a camera index, raising a clear error if it fails."""
    index = None
    if isinstance(source, str) and source.isdigit():
        index = int(source)

    if index is not None:
        cap = cv2.VideoCapture(index)
        label = "camera {}".format(index)
    else:
        path = Path(source)
        if not path.is_file():
            raise SystemExit("Video source not found: {}".format(path))
        cap = cv2.VideoCapture(str(path))
        label = str(path)

    if not cap.isOpened():
        cap.release()
        raise SystemExit("Could not open video source: {}".format(label))
    return cap


def preprocess(frame):
    """Turn a BGR frame into a binary mask where car texture shows up as white."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 1)
    thresholded = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY_INV, 25, 16)
    median = cv2.medianBlur(thresholded, 5)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(median, kernel, iterations=1)


def draw_label(frame, text, origin, scale=1.0, thickness=2, color=(0, 0, 0), padding=4):
    """Draw text on a filled backing rectangle so it stays readable over any frame."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    cv2.rectangle(frame,
                  (x - padding, y - text_h - padding),
                  (x + text_w + padding, y + baseline + padding),
                  color, cv2.FILLED)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness)


def check_parking_spaces(frame, mask, positions, width, height, threshold):
    """Annotate every bay on the frame and return how many are free."""
    frame_h, frame_w = mask.shape[:2]
    free = 0

    for x, y in positions:
        # Clamp to the frame so a bay near the border cannot produce an empty crop.
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + width, frame_w), min(y + height, frame_h)
        if x2 <= x1 or y2 <= y1:
            continue

        count = cv2.countNonZero(mask[y1:y2, x1:x2])
        is_free = count < threshold
        if is_free:
            free += 1
            color, thickness = COLOR_FREE, 5
        else:
            color, thickness = COLOR_TAKEN, 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        draw_label(frame, str(count), (x1 + 2, y2 - 4), scale=0.5, thickness=1, color=color)

    draw_label(frame, "Available: {}/{}".format(free, len(positions)), (60, 60),
               scale=1.4, thickness=3, color=(0, 0, 0), padding=12)
    return free


def annotate(frame, positions, args):
    return check_parking_spaces(frame, preprocess(frame), positions,
                                args.width, args.height, args.threshold)


def can_display(no_display):
    """Return True only if a GUI window can actually be created."""
    if no_display:
        return False
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        return True
    except cv2.error:
        print("No GUI backend available; running without a window.", file=sys.stderr)
        return False


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run_image(args, positions):
    path = Path(args.image)
    if not path.is_absolute() and not path.is_file():
        path = BASE_DIR / path
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit("Could not read image: {}".format(path))

    free = annotate(frame, positions, args)
    print("Available: {}/{}".format(free, len(positions)))

    target = args.save_frame or args.output
    if target:
        cv2.imwrite(target, frame)
        print("Wrote {}".format(target))

    if can_display(args.no_display):
        cv2.imshow(WINDOW_NAME, frame)
        while not window_closed():
            if cv2.waitKey(50) & 0xFF in (ord("q"), 27):
                break
        cv2.destroyAllWindows()


def run_video(args, positions):
    cap = open_capture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 24.0
    delay = max(1, int(round(1000.0 / fps)))

    writer = None
    display = can_display(args.no_display)

    try:
        while True:
            success, frame = cap.read()

            if not success:
                if args.no_loop or args.output or not display:
                    break
                # End of file (or a transient hiccup): rewind once and retry.
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = cap.read()
                if not success:
                    print("Video source stopped delivering frames.", file=sys.stderr)
                    break

            free = annotate(frame, positions, args)

            if args.save_frame:
                cv2.imwrite(args.save_frame, frame)
                print("Available: {}/{}".format(free, len(positions)))
                print("Wrote {}".format(args.save_frame))
                break

            if args.output and writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output,
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise SystemExit(
                        "Could not open output video for writing: {}".format(args.output))
            if writer is not None:
                writer.write(frame)

            if display:
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                    break
                if window_closed():
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print("Wrote {}".format(args.output))
        cv2.destroyAllWindows()


def main(argv=None):
    args = parse_args(argv)
    positions = load_positions(args.positions)
    print("Loaded {} parking bays from {}".format(len(positions), args.positions))

    if args.image:
        run_image(args, positions)
    else:
        run_video(args, positions)


if __name__ == "__main__":
    main()
