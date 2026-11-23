"""Real-time parking occupancy using the trained per-bay CNN (Option B).

Drop-in replacement for main.py's classical decision rule. Every bay crop in a
frame is batched into one forward pass, so the cost is a single small-network
inference per frame rather than one per bay.

Usage:
    python detect_cnn.py
    python detect_cnn.py --image Assets/carParkImg.png
    python detect_cnn.py --compare --no-display --save-frame out.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from build_dataset import CROP_H, CROP_W
from main import (BASE_DIR, COLOR_FREE, COLOR_TAKEN, DEFAULT_POSITIONS,
                  DEFAULT_SOURCE, draw_label, load_positions, open_capture, preprocess)
from train_classifier import DEFAULT_MODEL, OccupancyCNN

WINDOW_NAME = "Parking Space Viewer (CNN)"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Count free parking bays with the trained occupancy CNN.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--image", default=None)
    parser.add_argument("--positions", default=str(DEFAULT_POSITIONS))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--width", type=int, default=107)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="Probability above which a bay counts as occupied.")
    parser.add_argument("--compare", action="store_true",
                        help="Also report the classical result for the same frame.")
    parser.add_argument("--threshold", type=int, default=900,
                        help="Classical pixel threshold, used only with --compare.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--save-frame", default=None)
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args(argv)


def load_model(path, device):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            "Model not found: {}\n"
            "Train it first:\n"
            "    python build_dataset.py\n"
            "    python train_classifier.py".format(path))
    model = OccupancyCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    model.eval()
    return model


def bay_boxes(positions, width, height, frame_w, frame_h):
    boxes = []
    for x, y in positions:
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + width, frame_w), min(y + height, frame_h)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


@torch.no_grad()
def predict(model, frame, boxes, device):
    """One batched forward pass for every bay in the frame."""
    batch = np.empty((len(boxes), CROP_H, CROP_W, 3), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        crop = cv2.resize(frame[y1:y2, x1:x2], (CROP_W, CROP_H),
                          interpolation=cv2.INTER_AREA)
        batch[i] = crop[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)
    probs = torch.softmax(model(tensor), dim=1)[:, 1]
    return probs.cpu().numpy()


def annotate(frame, model, positions, args, device):
    h, w = frame.shape[:2]
    boxes = bay_boxes(positions, args.width, args.height, w, h)
    probs = predict(model, frame, boxes, device)

    free = 0
    for (x1, y1, x2, y2), p in zip(boxes, probs):
        occupied = p >= args.min_confidence
        if not occupied:
            free += 1
        color, thickness = (COLOR_TAKEN, 2) if occupied else (COLOR_FREE, 5)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        draw_label(frame, "{:.2f}".format(p), (x1 + 2, y2 - 4),
                   scale=0.5, thickness=1, color=color)

    draw_label(frame, "Available: {}/{}".format(free, len(boxes)), (60, 60),
               scale=1.4, thickness=3, color=(0, 0, 0), padding=12)

    if args.compare:
        mask = preprocess(frame)
        classical = [cv2.countNonZero(mask[y1:y2, x1:x2]) >= args.threshold
                     for x1, y1, x2, y2 in boxes]
        cnn = [p >= args.min_confidence for p in probs]
        agree = sum(a == b for a, b in zip(cnn, classical))
        print("CNN free {:>2}/{} | classical free {:>2}/{} | agreement {}/{} ({:.1f}%)"
              .format(free, len(boxes), classical.count(False), len(boxes),
                      agree, len(boxes), 100.0 * agree / max(len(boxes), 1)))
    return free, len(boxes)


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


def run_image(args, model, positions, device):
    path = Path(args.image)
    if not path.is_absolute() and not path.is_file():
        path = BASE_DIR / path
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit("Could not read image: {}".format(path))

    free, total = annotate(frame, model, positions, args, device)
    print("Available: {}/{}".format(free, total))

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


def run_video(args, model, positions, device):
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

            free, total = annotate(frame, model, positions, args, device)

            if args.save_frame:
                cv2.imwrite(args.save_frame, frame)
                print("Available: {}/{}".format(free, total))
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
    device = torch.device(args.device)
    positions = load_positions(args.positions)
    model = load_model(args.model, device)
    print("Loaded {} bays and model {}.".format(len(positions), args.model))

    if args.image:
        run_image(args, model, positions, device)
    else:
        run_video(args, model, positions, device)


if __name__ == "__main__":
    main()
