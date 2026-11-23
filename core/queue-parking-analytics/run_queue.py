"""run_queue.py - queue track Q: YOLO11 + tracker + DwellEngine (Colab T4)."""
import argparse, csv, json, shutil, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
from dwell_engine import DwellEngine, summary, timeseries

TRACKER = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.25
track_buffer: {buf}
match_thresh: 0.8
fuse_score: True
"""


def to_np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def obs_from_result(res, poly):
    b = res.boxes
    if b is None or b.id is None:
        return {}
    out = {}
    for tid, (x1, y1, x2, y2) in zip(to_np(b.id).astype(int), to_np(b.xyxy)):
        foot = (float((x1 + x2) / 2), float(y2))
        if cv2.pointPolygonTest(poly, foot, False) >= 0:
            out[int(tid)] = foot
    return out


def main(a):
    from ultralytics import YOLO
    poly = np.array([[int(v) for v in p.split(",")] for p in a.roi.split(";")], np.int32)
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "tracker.yaml").write_text(TRACKER.format(buf=int(fps * a.track_buffer)))
    model = YOLO(a.weights)
    eng = DwellEngine(a.confirm, a.grace, a.initial, a.link)
    wr = None if a.no_video else cv2.VideoWriter(str(out / "demo_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i, dump = 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        res = model.track(frame, persist=True, classes=[0], tracker=str(out / "tracker.yaml"),
                          imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        obs = obs_from_result(res, poly)
        dump.append([round(t, 3), {str(k): list(v) for k, v in obs.items()}])
        eng.update(t, obs)
        if wr is not None:
            cv2.polylines(frame, [poly], True, (0, 255, 255), 2)
            for raw_id, foot in obs.items():
                key = eng.alias.get(raw_id, raw_id)
                if key in eng.live and eng.live[key]["ok"]:
                    w_sec = t - eng.live[key]["t0"]
                    fx, fy = int(foot[0]), int(foot[1])
                    cv2.circle(frame, (fx, fy), 5, (0, 255, 0), -1)
                    cv2.putText(frame, f"ID:{key} {w_sec:.1f}s", (fx - 20, max(25, fy - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            waits = [t - e["t0"] for e in eng.live.values() if e["ok"]]
            cv2.rectangle(frame, (15, 10), (720, 50), (20, 20, 20), cv2.FILLED)
            hud = (f"In queue {len(waits)} | avg wait {np.mean(waits):.1f}s | longest {max(waits):.0f}s"
                   if waits else "In queue 0 | avg wait 0.0s")
            cv2.putText(frame, hud, (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 180), 2)
            wr.write(frame)
        i += 1
    t_end = (i - 1) / fps
    events = eng.finish()
    json.dump(dump, open(out / "obs.json", "w"))
    if wr is not None:
        wr.release()
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out / "demo_raw.mp4"), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(out / "demo.mp4")], check=True)
    with open(out / "series.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t_sec", "in_queue", "joins_per_min", "leaves_per_min"])
        for r in timeseries(events, 0.0, t_end, step=1.0, window=a.window):
            w.writerow([r["t"], r["count"], r["arrivals_per_min"], r["departures_per_min"]])
    with open(out / "events.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["track", "t_join", "t_leave", "dwell_sec", "initial", "censored"])
        for e in sorted(events, key=lambda e: e["t_arrive"]):
            dw = "" if e["t_depart"] is None else round(e["t_depart"] - e["t_arrive"], 2)
            w.writerow([e["id"], round(e["t_arrive"], 2), "" if e["t_depart"] is None else round(e["t_depart"], 2),
                        dw, int(e["initial"]), int(e["censored"])])
    s = summary(events, t_end)
    json.dump({k: (None if isinstance(v, float) and v != v else v) for k, v in s.items()}, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1, default=str))


def selftest():
    class Box:
        def __init__(s, ids, xyxy): s.id, s.xyxy = ids, np.array(xyxy, float)
    class Res:
        def __init__(s, b): s.boxes = b
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.int32)
    inside, outside = [10, 10, 30, 90], [200, 10, 230, 90]
    o = obs_from_result(Res(Box(np.array([1, 2]), [inside, outside])), poly)
    assert o == {1: (20.0, 90.0)}, o
    assert obs_from_result(Res(Box(None, [inside])), poly) == {}
    assert obs_from_result(Res(None), poly) == {}
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest(); sys.exit()
    p = argparse.ArgumentParser()
    p.add_argument("video"); p.add_argument("out"); p.add_argument("--roi", required=True)
    p.add_argument("--weights", default="yolo11m.pt"); p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.25); p.add_argument("--no-video", action="store_true")
    p.add_argument("--confirm", type=float, default=5.0)
    p.add_argument("--grace", type=float, default=3.0)
    p.add_argument("--initial", type=float, default=2.0); p.add_argument("--link", type=float, default=80.0)
    p.add_argument("--track-buffer", type=float, default=3.0)
    p.add_argument("--window", type=float, default=60.0)
    main(p.parse_args())
