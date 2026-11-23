"""bay_tools.py - parking track P1 on the repo's overhead clip (69 fixed bays)."""
import argparse, csv, json, shutil, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
from dwell_engine import DwellEngine, summary, timeseries

BW, BH, THR = 107, 48, 900


def load(repo, kind):
    src = Path(repo) / "Source Code"
    sys.path.insert(0, str(src))
    import main as repo_main
    pos = repo_main.load_positions(src / "CarParkPos")
    video = str(src / "Assets" / "carPark.mp4")
    if kind == "cnn":
        import torch
        from detect_cnn import load_model, predict
        net = load_model(src / "models" / "occupancy_cnn.pt", torch.device("cpu"))
        def flags(frame):
            h, w = frame.shape[:2]
            return predict(net, frame, boxes(pos, w, h), torch.device("cpu")) >= 0.5
    else:
        def flags(frame):
            m = repo_main.preprocess(frame); h, w = m.shape[:2]
            return np.array([cv2.countNonZero(m[y1:y2, x1:x2]) >= THR for x1, y1, x2, y2 in boxes(pos, w, h)])
    return pos, video, flags


def boxes(pos, w, h):
    return [(max(x, 0), max(y, 0), min(x + BW, w), min(y + BH, h)) for x, y in pos]


def sheet(a):
    pos, video, flags = load(a.repo, a.detector)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows = []
    for idx in np.linspace(0, n - 1, a.frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, frame = cap.read()
        g = flags(frame)
        for b, ((x1, y1, x2, y2), occ) in enumerate(zip(boxes(pos, *frame.shape[1::-1]), g)):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if occ else (0, 255, 0), 2)
            cv2.putText(frame, str(b), (x1 + 3, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            rows.append([int(idx), b, int(occ), int(occ)])
        cv2.imwrite(str(out / f"frame_{int(idx):04d}.png"), frame)
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "bay", "guess", "label"]); w.writerows(rows)
    print(f"wrote {len(rows)} rows + {a.frames} PNGs to {out}. Edit only the 'label' column (1 = car in bay).")


def score(a):
    pos, video, flags = load(a.repo, a.detector)
    cap = cv2.VideoCapture(video)
    truth = {}
    for r in csv.DictReader(open(a.labels)):
        truth.setdefault(int(r["frame"]), {})[int(r["bay"])] = int(r["label"])
    tp = fp = fn = tn = 0
    for idx, lab in sorted(truth.items()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, frame = cap.read()
        g = flags(frame)
        for b, y in lab.items():
            p = int(g[b]); tp += p and y; fp += p and not y; fn += (not p) and y; tn += (not p) and (not y)
    n = tp + fp + fn + tn
    res = dict(detector=a.detector, n=n, accuracy=(tp + tn) / n, precision=tp / max(tp + fp, 1),
               recall=tp / max(tp + fn, 1), tp=tp, fp=fp, fn=fn, tn=tn)
    print(json.dumps(res, indent=1))


def run(a):
    pos, video, flags = load(a.repo, a.detector)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4)); bx = boxes(pos, W, H)
    eng = DwellEngine(a.confirm, a.grace, a.initial)
    wr = cv2.VideoWriter(str(out / "demo_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        eng.update(t, {b: None for b, f in enumerate(flags(frame)) if f})
        state = {k for k, e in eng.live.items() if e["ok"]}
        for b, (x1, y1, x2, y2) in enumerate(bx):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if b in state else (0, 255, 0), 2)
        occ = len(state)
        cv2.rectangle(frame, (15, 10), (560, 50), (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, f"Occupied {occ}  Available {len(bx) - occ}  {100 * occ / len(bx):.1f}%", (25, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 180), 2)
        wr.write(frame); i += 1
    wr.release(); t_end = (i - 1) / fps
    events = eng.finish()
    series = timeseries(events, 0.0, t_end, step=1.0, window=a.window)
    with open(out / "series.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t_sec", "occupied", "available", "occupancy_pct", "arrivals_per_min", "departures_per_min"])
        for r in series:
            w.writerow([r["t"], r["count"], len(bx) - r["count"], round(100 * r["count"] / len(bx), 2),
                        r["arrivals_per_min"], r["departures_per_min"]])
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["bay", "t_arrive", "t_depart", "initial", "censored"])
        for e in sorted(events, key=lambda e: (e["t_arrive"], e["id"])):
            w.writerow([e["id"], round(e["t_arrive"], 2), "" if e["t_depart"] is None else round(e["t_depart"], 2), int(e["initial"]), int(e["censored"])])
    s = summary(events, t_end); s.update(frames=i, seconds=round(t_end, 1), bays=len(bx), detector=a.detector,
                                          confirm=a.confirm, grace=a.grace)
    s = {k: (None if isinstance(v, float) and v != v else v) for k, v in s.items()}
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out / "demo_raw.mp4"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(out / "demo.mp4")], check=True)
    print(json.dumps(s, indent=1, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("sheet", sheet), ("score", score), ("run", run)):
        s = sub.add_parser(name); s.set_defaults(fn=fn); s.add_argument("repo")
        s.add_argument("out" if name != "score" else "labels"); s.add_argument("--detector", default="classical", choices=["classical", "cnn"])
        if name == "sheet": s.add_argument("--frames", type=int, default=12)
        if name == "run":
            s.add_argument("--confirm", type=float, default=1.0); s.add_argument("--grace", type=float, default=2.0)
            s.add_argument("--initial", type=float, default=1.0); s.add_argument("--window", type=float, default=60.0)
    a = p.parse_args(); a.fn(a)
