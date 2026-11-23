"""Interactive tool for marking parking bays.

Left-click adds a bay whose top-left corner is where you clicked.
Right-click inside a bay removes it.
Press q or Esc to quit (positions are saved after every change).

The marked positions are written to CarParkPos and consumed by main.py.
"""

import argparse
import os
import pickle
import sys
import tempfile
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_IMAGE = BASE_DIR / "Assets" / "carParkImg.png"
DEFAULT_POSITIONS = BASE_DIR / "CarParkPos"

WINDOW_NAME = "Parking Space Picker"
BOX_COLOR = (255, 0, 255)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Mark parking bays on a reference image.")
    parser.add_argument("--image", default=str(DEFAULT_IMAGE),
                        help="Reference image to mark bays on.")
    parser.add_argument("--positions", default=str(DEFAULT_POSITIONS),
                        help="Pickle file to read and write bay positions.")
    parser.add_argument("--width", type=int, default=107, help="Bay width in pixels.")
    parser.add_argument("--height", type=int, default=48, help="Bay height in pixels.")
    return parser.parse_args(argv)


def load_positions(path):
    """Load existing bays, or start empty if the file does not exist yet.

    A file that exists but cannot be parsed is a real error: overwriting it
    would silently throw away the bays already marked.
    """
    path = Path(path)
    if not path.is_file():
        return []
    try:
        with open(path, "rb") as f:
            positions = pickle.load(f)
    except (pickle.UnpicklingError, EOFError, ValueError) as exc:
        raise SystemExit(
            "Could not read {}: {}\n"
            "Move or delete the file to start marking bays from scratch.".format(path, exc))

    if not isinstance(positions, list):
        raise SystemExit("Unexpected contents in {}: expected a list.".format(path))
    return [(int(x), int(y)) for x, y in positions]


def save_positions(path, positions):
    """Write positions atomically so an interrupted save cannot corrupt the file."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(positions, f)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def make_mouse_handler(state, args):
    def on_mouse(event, x, y, flags, params):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["positions"].append((x, y))
            state["dirty"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Walk backwards so the most recently added (topmost) bay wins,
            # and stop after one removal instead of mutating mid-iteration.
            for i in range(len(state["positions"]) - 1, -1, -1):
                x1, y1 = state["positions"][i]
                if x1 < x < x1 + args.width and y1 < y < y1 + args.height:
                    state["positions"].pop(i)
                    state["dirty"] = True
                    break

    return on_mouse


def main(argv=None):
    args = parse_args(argv)

    image_path = Path(args.image)
    if not image_path.is_absolute() and not image_path.is_file():
        image_path = BASE_DIR / image_path

    # Read the image once; redrawing reuses a copy instead of decoding every frame.
    base_img = cv2.imread(str(image_path))
    if base_img is None:
        raise SystemExit("Could not read image: {}".format(image_path))

    state = {"positions": load_positions(args.positions), "dirty": False}
    print("Loaded {} parking bays.".format(len(state["positions"])))
    print("Left-click to add, right-click to remove, q or Esc to quit.")

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        raise SystemExit("This tool needs a GUI window, which is not available here.")

    cv2.setMouseCallback(WINDOW_NAME, make_mouse_handler(state, args))

    try:
        while True:
            img = base_img.copy()
            for x, y in state["positions"]:
                cv2.rectangle(img, (x, y), (x + args.width, y + args.height), BOX_COLOR, 2)
            cv2.imshow(WINDOW_NAME, img)

            if state["dirty"]:
                save_positions(args.positions, state["positions"])
                state["dirty"] = False

            if cv2.waitKey(20) & 0xFF in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        if state["dirty"]:
            save_positions(args.positions, state["positions"])
        cv2.destroyAllWindows()

    print("Saved {} parking bays to {}".format(len(state["positions"]), args.positions))


if __name__ == "__main__":
    main()
