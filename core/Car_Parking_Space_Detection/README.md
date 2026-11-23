# Car Parking Space Detection

A computer vision project that counts free and occupied parking bays in a
parking-lot video in real time.

## How it works

Rather than running an object detector, this project uses a fixed camera and a
one-time annotation of where the bays are. That makes it fast, dependency-light,
and reliable for a fixed-position feed:

1. **Annotate** — `ParkingSpacePicker.py` lets you click the bays on a reference
   frame. The bay corners are saved to `CarParkPos`.
2. **Preprocess** — each video frame is converted to grayscale, blurred, and run
   through an adaptive threshold, a median blur, and a dilation. The result is a
   binary mask where a car's edges and panel lines show up as white pixels and
   empty tarmac stays mostly black.
3. **Classify** — for each bay, the white pixels inside its rectangle are
   counted. A count below the threshold means the bay is empty (drawn green);
   at or above it, the bay is occupied (drawn red).
4. **Report** — the running `Available: n/total` tally is drawn on the frame.

## Installation

Requires Python 3.8+.

```bash
python -m venv .venv
```

Activate it — on Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the detector on the bundled sample video:

```bash
python "Source Code/main.py"
```

Press `q` or `Esc` to quit. Both scripts resolve their assets relative to the
script file, so they work from any working directory.

### Common options

Run against a live camera:

```bash
python "Source Code/main.py" --source 0
```

Run on a single still image:

```bash
python "Source Code/main.py" --image Assets/carParkImg.png
```

Write an annotated video instead of displaying one:

```bash
python "Source Code/main.py" --output annotated.mp4 --no-display
```

Full option list:

| Option | Default | Purpose |
| --- | --- | --- |
| `--source` | `Assets/carPark.mp4` | Video file path, or a camera index such as `0` |
| `--image` | – | Process a single still image instead of a video |
| `--positions` | `CarParkPos` | Pickle file holding the bay corners |
| `--width` / `--height` | `107` / `48` | Bay size in pixels |
| `--threshold` | `900` | Non-zero pixel count above which a bay counts as occupied |
| `--output` | – | Write the annotated video to this path |
| `--save-frame` | – | Write the first annotated frame to this path and exit |
| `--no-display` | off | Do not open a window (headless machines) |
| `--no-loop` | off | Stop at the end of the video instead of replaying it |

### Re-annotating the bays

The bundled `CarParkPos` matches the sample video. For your own camera, capture
a reference frame and mark the bays yourself:

```bash
python "Source Code/ParkingSpacePicker.py" --image path/to/your_frame.png
```

Left-click adds a bay, right-click inside a bay removes it, `q` or `Esc` quits.
Changes are saved to `CarParkPos` as you make them.

## Tuning

If bays are misclassified, adjust `--threshold`. A bay is `107x48` = 5136 pixels,
so the default of `900` treats a bay as occupied once roughly 18% of it is
textured. Lower the threshold if occupied bays are being reported as free; raise
it if shadows or road markings make empty bays read as occupied. If your camera
sits at a different height or angle, set `--width` and `--height` to match your
bay size before re-annotating.

## Project layout

```
Source Code/
  main.py                 Classical detection and counting
  ParkingSpacePicker.py   Interactive bay annotation tool
  detect_ai.py            Option A: pretrained YOLO vehicle detection
  build_dataset.py        Option B step 1: build labelled bay crops
  train_classifier.py     Option B step 2: train the occupancy CNN
  detect_cnn.py           Option B step 3: real-time CNN detection
  benchmark_robustness.py Classical vs CNN under degraded conditions
  CarParkPos              Saved bay positions (pickle)
  Assets/
    carPark.mp4           Sample parking-lot video
    carParkImg.png        Reference frame for annotation
Docs/
  Doc.pdf                 Project report
```

## AI-based detection

The classical detector above decides occupancy with one fixed pixel-count
threshold. Two learned alternatives were implemented and measured.

### Option A — pretrained YOLO vehicle detection (`detect_ai.py`)

Detect *cars* with a COCO-pretrained YOLO and mark a bay occupied when a
detection overlaps it. **This does not work on this footage**, and the reason
is worth recording.

At every model size, image size, and confidence threshold tried, the detector
found **zero** vehicles. It was not failing to localise — it put correctly
sized boxes in the right places — it was labelling them `bottle`, `cup`,
`bowl`, and `toaster`. From directly overhead a car is an elongated rounded
rectangle with a specular highlight, and COCO contains almost no top-down
vehicles, so the nearest class in its distribution is a bottle.

Ignoring the class labels and using the boxes alone reaches **68%** agreement
with the classical baseline — worse than the trivial "assume every bay is
occupied" rule, which scores 78%. The script is kept because it becomes useful
after fine-tuning on aerial imagery, which is what reference 10 of the project
report (ElMikaty & Stathaki, *Detection of Cars in High-Resolution Aerial
Images*) addresses.

```bash
python "Source Code/detect_ai.py" --image Assets/carParkImg.png --show-detections
```

### Option B — per-bay CNN occupancy classifier (recommended)

A 287k-parameter CNN classifies each bay crop as empty or occupied. Three steps:

```bash
python "Source Code/build_dataset.py"
```

```bash
python "Source Code/train_classifier.py"
```

```bash
python "Source Code/detect_cnn.py"
```

`build_dataset.py` labels crops using the classical detector, so **no bay is
labelled by hand**. Two details keep the result honest: crops whose pixel count
falls near the decision threshold are dropped from training (that is where the
labeller is least reliable), and the train/val/test split is **by bay, not by
frame** — consecutive frames are near-duplicates, so a frame-wise split would
put nearly the same image in train and test.

### Results

The CNN scores **100% on held-out bays**, but that number must be read
correctly. Its labels come from the classical detector, so this measures
*fidelity to the teacher*, not ground truth: the network has cloned the
heuristic almost exactly. The meaningful question is what happens when
conditions move away from the frames the threshold was tuned on.

Both methods scored on 34 frames × 69 bays, against the classical decision on
the clean frame. That baseline scores 100% on clean frames by construction —
the comparison is deliberately biased in its favour.

| Condition | Classical | CNN |
| --- | --- | --- |
| clean | 100.0% | 99.9% |
| **Families seen in training augmentation** | | |
| dark ×0.6 | 60.9% | 99.7% |
| dark ×0.4 | 21.8% | 98.7% |
| bright ×1.5 | 99.7% | 99.8% |
| gamma 0.5 / 1.8 | 99.7% / 95.9% | 99.7% / 99.9% |
| low contrast | 36.8% | 99.8% |
| noise σ=18 | 99.9% | 99.9% |
| *subtotal* | *73.5%* | *99.6%* |
| **Families held out of training** | | |
| blur k=5 | 99.6% | 99.9% |
| motion blur | 98.6% | 99.9% |
| jpeg q=15 | 99.8% | 99.9% |
| hue +60 | 100.0% | 99.9% |
| shadow gradient | 73.2% | 99.5% |
| *subtotal* | *94.2%* | *99.8%* |
| **degraded average** | **82.2%** | **99.7%** |

The held-out block is the one that counts, because the CNN was trained with
brightness/contrast/gamma/noise augmentation and testing on those families
alone would be teaching to the test. The **shadow gradient** row is the result
worth citing: a condition the network never saw, imitating a building shadow
crossing the lot, where the classical threshold drops to 73.2% and the CNN
holds 99.5%.

Reproduce with:

```bash
python "Source Code/benchmark_robustness.py"
```

### Cost

| | Classical | CNN (CPU) |
| --- | --- | --- |
| Throughput | 7.0 ms/frame (143 fps) | 57 ms/frame (18 fps) |
| Dependencies | OpenCV, NumPy | + PyTorch (~1 GB) |
| Robust to lighting | No | Yes |

The CNN costs ~8× more compute for all 69 bays and still runs faster than the
24 fps source video on a CPU alone.

### Honest limitations

- Ground truth is the classical detector, not human labels. Both methods
  inherit any bay it gets wrong on a clean frame. Hand-labelling a test set,
  or training on **PKLot** / **CNRPark-EXT** (public, human-labelled), would
  make the accuracy figures defensible in absolute terms rather than relative.
- The degradations are synthetic. They approximate dusk, glare, and shadow, but
  they are not footage actually shot in those conditions.
- All frames come from one video of one lot. Generalisation to a different
  camera is untested.

## Limitations

The approach assumes a **fixed camera**: the bay rectangles are in image
coordinates, so moving or re-aiming the camera requires re-annotating. Heavy
shadows, rain, and night-time lighting shift the texture counts and may need a
different `--threshold`.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
