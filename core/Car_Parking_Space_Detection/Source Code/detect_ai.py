"""Car parking space detection using a neural network (Option A).

This is the "pure AI" counterpart to main.py. Instead of thresholding image
texture, it runs a COCO-pretrained YOLO detector, keeps the vehicle classes,
and marks a bay occupied when a detected vehicle overlaps it.

The key design decision: the network detects *cars*, not *empty spaces*.
Emptiness is inferred by subtracting detected vehicles from the known bay
layout in CarParkPos. Detectors learn objects, not absences, so asking a
network to spot "empty space" directly does not work.

Usage:
    python detect_ai.py --image Assets/carParkImg.png
    python detect_ai.py --model yolov8s.pt --no-display --save-frame out.png
    python detect_ai.py --compare          # AI vs classical, side by side
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from main import (BASE_DIR, DEFAULT_POSITIONS, DEFAULT_SOURCE, COLOR_FREE,
                  COLOR_TAKEN, draw_label, load_positions, open_capture,
                  preprocess)

WINDOW_NAME = "Parking Space Viewer (AI)"

# COCO class ids that count as a parked vehicle.
VEHICLE_CLASS_IDS = (2, 5, 7)  # car, bus, truck

COLOR_DETECTION = (255, 200, 0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Count free parking bays using a YOLO vehicle detector.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                        help="Video file path, or a camera index such as 0.")
    parser.add_argument("--image", default=None,
                        help="Run on a single still image instead of a video.")
    parser.add_argument("--positions", default=str(DEFAULT_POSITIONS),
                        help="Pickle file holding the bay corners.")
    parser.add_argument("--width", type=int, default=107, help="Bay width in pixels.")
    parser.add_argument("--height", type=int, default=48, help="Bay height in pixels.")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="Ultralytics model name or path. Larger models "
                             "(yolov8s.pt, yolov8m.pt) see small aerial cars better.")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.15,
                        help="Overlap of a vehicle with a bay needed to call it occupied.")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference resolution. Aerial cars are small, so a "
                             "larger size than the 640 default helps a lot.")
    parser.add_argument("--device", default="cpu", help="cpu, or a CUDA index such as 0.")
    parser.add_argument("--show-detections", action="store_true",
                        help="Also draw the raw vehicle boxes the network produced.")
    parser.add_argument("--compare", action="store_true",
                        help="Report AI vs classical agreement per frame.")
    parser.add_argument("--threshold", type=int, default=900,
                        help="Classical pixel threshold, used only with --compare.")
    parser.add_argument("--output", default=None, help="Write annotated video here.")
    parser.add_argument("--save-frame", default=None,
                        help="Write the first annotated frame here and exit.")
    parser.add_argument("--no-display", action="store_true",
                        help="Do not open a window.")
    return parser.parse_args(argv)


def load_model(name, device):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit(
            "ultralytics is not installed. Install it with:\n"
            "    pip install -r requirements-ai.txt")
    model = YOLO(name)
    model.to(device)
    return model


def detect_vehicles(model, frame, conf, imgsz, device):
    """Return vehicle boxes as an (N, 4) array of x1, y1, x2, y2."""
    results = model.predict(frame, conf=conf, imgsz=imgsz, device=device,
                            classes=list(VEHICLE_CLASS_IDS), verbose=False)
    boxes = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append((x1, y1, x2, y2))
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def overlap_ratios(bay, vehicles):
    """Fraction of the bay covered by each vehicle box.

    Intersection over *bay area* rather than IoU: a van spanning two bays should
    mark both occupied, which plain IoU would miss because the union is large.
    """
    if len(vehicles) == 0:
        return np.zeros(0, dtype=np.float32)

    bx1, by1, bx2, by2 = bay
    ix1 = np.maximum(bx1, vehicles[:, 0])
    iy1 = np.maximum(by1, vehicles[:, 1])
    ix2 = np.minimum(bx2, vehicles[:, 2])
    iy2 = np.minimum(by2, vehicles[:, 3])

    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    bay_area = max((bx2 - bx1) * (by2 - by1), 1.0)
    return inter / bay_area


def check_parking_spaces_ai(frame, vehicles, positions, width, height, iou_thresh):
    """Annotate every bay from the detector output and return occupancy flags."""
    frame_h, frame_w = frame.shape[:2]
    occupancy = []

    for x, y in positions:
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + width, frame_w), min(y + height, frame_h)
        if x2 <= x1 or y2 <= y1:
            occupancy.append(False)
            continue

        ratios = overlap_ratios((x1, y1, x2, y2), vehicles)
        best = float(ratios.max()) if len(ratios) else 0.0
        occupied = best >= iou_thresh
        occupancy.append(occupied)

        color, thickness = (COLOR_TAKEN, 2) if occupied else (COLOR_FREE, 5)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        draw_label(frame, "{:.2f}".format(best), (x1 + 2, y2 - 4),
                   scale=0.5, thickness=1, color=color)

    free = occupancy.count(False)
    draw_label(frame, "Available: {}/{}".format(free, len(positions)), (60, 60),
               scale=1.4, thickness=3, color=(0, 0, 0), padding=12)
    return occupancy


def classical_occupancy(frame, positions, width, height, threshold):
    """Occupancy flags from the classical pipeline, for --compare."""
    mask = preprocess(frame)
    frame_h, frame_w = mask.shape[:2]
    flags = []
    for x, y in positions:
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + width, frame_w), min(y + height, frame_h)
        if x2 <= x1 or y2 <= y1:
            flags.append(False)
            continue
        flags.append(cv2.countNonZero(mask[y1:y2, x1:x2]) >= threshold)
    return flags


def annotate(frame, model, positions, args):
    vehicles = detect_vehicles(model, frame, args.conf, args.imgsz, args.device)

    reference = None
    if args.compare:
        reference = classical_occupancy(frame, positions, args.width, args.height,
                                        args.threshold)

    if args.show_detections:
        for x1, y1, x2, y2 in vehicles.astype(int):
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_DETECTION, 1)

    occupancy = check_parking_spaces_ai(frame, vehicles, positions, args.width,
                                        args.height, args.iou)

    free = occupancy.count(False)
    if reference is not None:
        agree = sum(1 for a, b in zip(occupancy, reference) if a == b)
        classical_free = reference.count(False)
        print("AI free {:>2}/{} | classical free {:>2}/{} | agreement {}/{} ({:.1f}%)"
              .format(free, len(positions), classical_free, len(positions),
                      agree, len(positions), 100.0 * agree / len(positions)))
    return free, len(vehicles)


def can_display(no_display):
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


def run_image(args, model, positions):
    path = Path(args.image)
    if not path.is_absolute() and not path.is_file():
        path = BASE_DIR / path
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit("Could not read image: {}".format(path))

    free, n_vehicles = annotate(frame, model, positions, args)
    print("Detected {} vehicles. Available: {}/{}".format(n_vehicles, free, len(positions)))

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


def run_video(args, model, positions):
    cap = open_capture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 24.0

    writer = None
    display = can_display(args.no_display)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            free, n_vehicles = annotate(frame, model, positions, args)

            if args.save_frame:
                cv2.imwrite(args.save_frame, frame)
                print("Detected {} vehicles. Available: {}/{}"
                      .format(n_vehicles, free, len(positions)))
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
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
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
    print("Loaded {} parking bays.".format(len(positions)))

    model = load_model(args.model, args.device)
    print("Model {} ready on {}.".format(args.model, args.device))

    if args.image:
        run_image(args, model, positions)
    else:
        run_video(args, model, positions)


if __name__ == "__main__":
    main()
