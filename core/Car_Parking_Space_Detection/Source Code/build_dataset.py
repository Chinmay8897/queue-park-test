"""Build a per-bay training dataset for the CNN occupancy classifier (Option B).

Every bay in every sampled frame becomes one labelled crop. Labels are
bootstrapped from the classical detector in main.py -- a weak-supervision
step, so no bay has to be labelled by hand.

Two choices here matter for the result being meaningful:

1. Ambiguous crops are dropped from the *training* split. A bay whose pixel
   count sits near the decision threshold is exactly where the classical
   labeller is least trustworthy, so training on those teaches the network the
   heuristic's mistakes.

2. The split is by *bay*, not by frame. Consecutive video frames are near
   duplicates, so a frame-wise split would put almost the same image in train
   and test and report an inflated score. Splitting by bay forces the network
   to generalise to parking positions it has never seen.

Usage:
    python build_dataset.py
    python build_dataset.py --stride 3 --out data/bays.npz
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from main import BASE_DIR, DEFAULT_POSITIONS, DEFAULT_SOURCE, open_capture, preprocess

CROP_W, CROP_H = 64, 32


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Create a labelled crop dataset from the parking video.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Video to sample.")
    parser.add_argument("--positions", default=str(DEFAULT_POSITIONS),
                        help="Pickle file holding the bay corners.")
    parser.add_argument("--width", type=int, default=107, help="Bay width in pixels.")
    parser.add_argument("--height", type=int, default=48, help="Bay height in pixels.")
    parser.add_argument("--stride", type=int, default=2,
                        help="Keep every Nth frame. Consecutive frames are near identical.")
    parser.add_argument("--threshold", type=int, default=900,
                        help="Classical pixel threshold used to label a crop.")
    parser.add_argument("--ambiguous", type=int, default=250,
                        help="Half-width of the band around the threshold that is "
                             "dropped from the training split.")
    parser.add_argument("--out", default=str(BASE_DIR / "data" / "bays.npz"),
                        help="Where to write the dataset.")
    return parser.parse_args(argv)


def load_positions_local(path):
    from main import load_positions
    return load_positions(path)


def build(args):
    positions = load_positions_local(args.positions)
    cap = open_capture(args.source)

    crops, labels, bay_ids, counts = [], [], [], []
    frame_index = 0
    kept_frames = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            if frame_index % args.stride != 0:
                frame_index += 1
                continue

            mask = preprocess(frame)
            frame_h, frame_w = mask.shape[:2]

            for bay_id, (x, y) in enumerate(positions):
                x1, y1 = max(x, 0), max(y, 0)
                x2, y2 = min(x + args.width, frame_w), min(y + args.height, frame_h)
                if x2 <= x1 or y2 <= y1:
                    continue

                count = cv2.countNonZero(mask[y1:y2, x1:x2])
                crop = cv2.resize(frame[y1:y2, x1:x2], (CROP_W, CROP_H),
                                  interpolation=cv2.INTER_AREA)

                crops.append(crop)
                labels.append(1 if count >= args.threshold else 0)
                bay_ids.append(bay_id)
                counts.append(count)

            kept_frames += 1
            frame_index += 1
    finally:
        cap.release()

    crops = np.asarray(crops, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.int64)
    bay_ids = np.asarray(bay_ids, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)

    n_bays = len(positions)
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(n_bays)
    n_train = int(n_bays * 0.70)
    n_val = int(n_bays * 0.15)
    train_bays = set(shuffled[:n_train].tolist())
    val_bays = set(shuffled[n_train:n_train + n_val].tolist())

    split = np.empty(len(crops), dtype="<U5")
    for i, bay in enumerate(bay_ids):
        if bay in train_bays:
            split[i] = "train"
        elif bay in val_bays:
            split[i] = "val"
        else:
            split[i] = "test"

    # Only the training split drops the band where the labeller is unreliable.
    lo = args.threshold - args.ambiguous
    hi = args.threshold + args.ambiguous
    ambiguous = (counts > lo) & (counts < hi)
    drop = ambiguous & (split == "train")
    keep = ~drop

    crops, labels, bay_ids, counts, split = (crops[keep], labels[keep], bay_ids[keep],
                                             counts[keep], split[keep])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, crops=crops, labels=labels, bay_ids=bay_ids,
                        counts=counts, split=split)

    print("Sampled {} frames (stride {}) from {} bays.".format(
        kept_frames, args.stride, n_bays))
    print("Dropped {} ambiguous training crops (count within +/-{} of {}).".format(
        int(drop.sum()), args.ambiguous, args.threshold))
    for name in ("train", "val", "test"):
        sel = split == name
        n = int(sel.sum())
        if n:
            occ = float(labels[sel].mean())
            n_b = len(set(bay_ids[sel].tolist()))
            print("  {:<5} {:>6} crops  {:>2} bays  {:.1%} occupied".format(
                name, n, n_b, occ))
    print("Wrote {} ({:.1f} MB)".format(out, out.stat().st_size / 1e6))


def main(argv=None):
    build(parse_args(argv))


if __name__ == "__main__":
    main()
