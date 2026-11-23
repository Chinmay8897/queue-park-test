"""Compare the classical detector against the CNN under lighting change.

This is the experiment that justifies replacing a tuned threshold with a
learned model. Both methods are scored on the same frames and the same bays;
then the frames are photometrically degraded -- darkened, brightened, gamma
shifted, low contrast, noisy -- and both are scored again.

Ground truth is the classical detector's decision on the *clean* frame. That
is a deliberate choice and it favours the classical method: on clean frames it
scores 100% by construction. The question the benchmark answers is not "which
is better on a good day" but "which one holds up when conditions move", and
the baseline having a built-in home-field advantage makes the result harder to
argue with, not easier.

Usage:
    python benchmark_robustness.py
    python benchmark_robustness.py --stride 20 --model models/occupancy_cnn.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from build_dataset import CROP_H, CROP_W
from main import (BASE_DIR, DEFAULT_POSITIONS, DEFAULT_SOURCE, load_positions,
                  open_capture, preprocess)
from train_classifier import DEFAULT_MODEL, OccupancyCNN


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Classical vs CNN occupancy accuracy under lighting shift.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--positions", default=str(DEFAULT_POSITIONS))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--width", type=int, default=107)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--threshold", type=int, default=900)
    parser.add_argument("--stride", type=int, default=20,
                        help="Evaluate every Nth frame.")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def degradations():
    """Named frame transforms, from unchanged to badly degraded."""

    def scale(factor):
        return lambda f: np.clip(f.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def gamma(g):
        def apply(f):
            norm = f.astype(np.float32) / 255.0
            return np.clip(norm ** g * 255.0, 0, 255).astype(np.uint8)
        return apply

    def contrast(factor):
        def apply(f):
            mean = f.mean()
            return np.clip((f.astype(np.float32) - mean) * factor + mean,
                           0, 255).astype(np.uint8)
        return apply

    def noise(sigma):
        rng = np.random.default_rng(0)
        return lambda f: np.clip(f.astype(np.float32) + rng.normal(0, sigma, f.shape),
                                 0, 255).astype(np.uint8)

    def blur(ksize):
        return lambda f: cv2.GaussianBlur(f, (ksize, ksize), 0)

    def motion_blur(length):
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0 / length
        return lambda f: cv2.filter2D(f, -1, kernel)

    def jpeg(quality):
        def apply(f):
            ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else f
        return apply

    def hue_shift(degrees):
        def apply(f):
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[:, :, 0] = (hsv[:, :, 0] + degrees // 2) % 180
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return apply

    def shadow(strength):
        """Diagonal gradient, imitating a building shadow crossing the lot."""
        def apply(f):
            h, w = f.shape[:2]
            ramp = np.linspace(1.0, 1.0 - strength, w, dtype=np.float32)
            ramp = np.tile(ramp, (h, 1))[:, :, None]
            return np.clip(f.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
        return apply

    # The first group matches the photometric families used in training
    # augmentation. The second group does not -- those test real generalisation
    # rather than the network replaying what it was shown.
    seen = [
        ("dark x0.6", scale(0.6)),
        ("dark x0.4", scale(0.4)),
        ("bright x1.5", scale(1.5)),
        ("gamma 0.5", gamma(0.5)),
        ("gamma 1.8", gamma(1.8)),
        ("low contrast", contrast(0.5)),
        ("noise s=18", noise(18.0)),
    ]
    unseen = [
        ("blur k=5", blur(5)),
        ("motion blur", motion_blur(9)),
        ("jpeg q=15", jpeg(15)),
        ("hue +60", hue_shift(60)),
        ("shadow 0.7", shadow(0.7)),
    ]
    return [("clean", lambda f: f)] + seen + unseen, [n for n, _ in seen], [n for n, _ in unseen]


def bay_boxes(positions, width, height, frame_w, frame_h):
    boxes = []
    for x, y in positions:
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + width, frame_w), min(y + height, frame_h)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def classical_flags(frame, boxes, threshold):
    mask = preprocess(frame)
    return np.array([cv2.countNonZero(mask[y1:y2, x1:x2]) >= threshold
                     for x1, y1, x2, y2 in boxes], dtype=bool)


@torch.no_grad()
def cnn_flags(model, frame, boxes, device):
    batch = np.empty((len(boxes), CROP_H, CROP_W, 3), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        crop = cv2.resize(frame[y1:y2, x1:x2], (CROP_W, CROP_H),
                          interpolation=cv2.INTER_AREA)
        batch[i] = crop[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)
    return model(tensor).argmax(1).cpu().numpy().astype(bool)


def main(argv=None):
    args = parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(
            "Model not found: {}\nRun train_classifier.py first.".format(model_path))

    device = torch.device(args.device)
    model = OccupancyCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device)["state_dict"])
    model.eval()

    positions = load_positions(args.positions)
    cap = open_capture(args.source)

    variants, seen_names, unseen_names = degradations()
    correct = {name: 0 for name, _ in variants}
    cnn_correct = {name: 0 for name, _ in variants}
    total = 0
    frames = 0
    index = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            if index % args.stride != 0:
                index += 1
                continue
            index += 1

            h, w = frame.shape[:2]
            boxes = bay_boxes(positions, args.width, args.height, w, h)
            truth = classical_flags(frame, boxes, args.threshold)

            for name, transform in variants:
                degraded = transform(frame)
                correct[name] += int((classical_flags(degraded, boxes, args.threshold)
                                      == truth).sum())
                cnn_correct[name] += int((cnn_flags(model, degraded, boxes, device)
                                          == truth).sum())

            total += len(boxes)
            frames += 1
    finally:
        cap.release()

    print("Evaluated {} frames x {} bays = {} decisions per condition.\n".format(
        frames, total // max(frames, 1), total))
    def row(name, c, a):
        print("{:<14} {:>11.1%} {:>10.1%} {:>+9.1f}".format(name, c, a, 100 * (a - c)))

    def mean_of(names):
        return (np.mean([correct[n] / max(total, 1) for n in names]),
                np.mean([cnn_correct[n] / max(total, 1) for n in names]))

    print("{:<14} {:>12} {:>10} {:>9}".format("condition", "classical", "CNN", "delta"))
    print("-" * 48)
    row("clean", correct["clean"] / max(total, 1), cnn_correct["clean"] / max(total, 1))

    print("\n[families the CNN saw during training augmentation]")
    for name in seen_names:
        row(name, correct[name] / max(total, 1), cnn_correct[name] / max(total, 1))
    row("  subtotal", *mean_of(seen_names))

    print("\n[families held out of training -- true generalisation]")
    for name in unseen_names:
        row(name, correct[name] / max(total, 1), cnn_correct[name] / max(total, 1))
    row("  subtotal", *mean_of(unseen_names))

    print("-" * 48)
    row("degraded avg", *mean_of(seen_names + unseen_names))


if __name__ == "__main__":
    main()
