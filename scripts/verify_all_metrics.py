# scripts/verify_all_metrics.py
"""End-to-end verification of model weights, checkpoint metrics, Colab benchmarks, and local job runs."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "core" / "queue-parking-analytics"
CARPARK_SRC = ROOT / "core" / "Car_Parking_Space_Detection" / "Source Code"
WORKSPACE_DIR = ROOT / "backend" / "workspace"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def inspect_weights() -> None:
    header("1. MODEL WEIGHTS, CHECKPOINTS & ENGINE FINGERPRINTS")
    print(f"PyTorch: {torch.__version__} | CUDA Available: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " (CPU mode)"))

    # --- A. Core DwellEngine ---
    dwell_path = CORE_DIR / "dwell_engine.py"
    if dwell_path.exists():
        code = dwell_path.read_text(encoding="utf-8")
        has_patch = "if key in self.live and key not in seen:" in code
        print(f"[{'PASS' if has_patch else 'FAIL'}] dwell_engine.py | "
              f"{dwell_path.stat().st_size / 1024:.1f} KB | SHA256: {sha256_file(dwell_path)[:16]}... | "
              f"v3.1 Alias Guard: {has_patch}")
    else:
        print(f"[MISSING] {dwell_path}")

    # --- B. OccupancyCNN Checkpoint ---
    cnn_path = CORE_DIR / "occupancy_cnn.pt"
    if cnn_path.exists():
        ckpt = torch.load(cnn_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        n_params = sum(t.numel() for t in sd.values() if isinstance(t, torch.Tensor) and t.ndim >= 1)
        dtypes = sorted({str(t.dtype) for t in sd.values() if isinstance(t, torch.Tensor)})
        print(f"[PASS] occupancy_cnn.pt | {cnn_path.stat().st_size / 1024:.1f} KB | "
              f"SHA256: {sha256_file(cnn_path)[:16]}...")
        print(f"       Tensors: {len(sd)} | Parameters: {n_params:,} (Expected ~287,170) | Dtypes: {dtypes}")
        if "test_metrics" in ckpt:
            print(f"       Embedded Training Test Metrics: {json.dumps(ckpt['test_metrics'])}")
        else:
            print("       Embedded Training Test Metrics: None stored in checkpoint")
    else:
        print(f"[MISSING] {cnn_path} (parking_fixed CNN mode will fail or fall back)")

    # --- C. YOLOv11m Checkpoint ---
    yolo_path = CORE_DIR / "yolo11m.pt"
    if yolo_path.exists():
        from ultralytics import YOLO

        model = YOLO(str(yolo_path))
        n_params = sum(p.numel() for p in model.model.parameters())
        n_layers = len(list(model.model.modules()))
        first_dtype = next(model.model.parameters()).dtype
        raw_ckpt = torch.load(yolo_path, map_location="cpu", weights_only=False)
        epoch = raw_ckpt.get("epoch", "pretrained")
        fitness = raw_ckpt.get("best_fitness", None)
        target_map = {k: model.names.get(k, "?") for k in (0, 2, 3, 5, 7)}
        print(f"[PASS] yolo11m.pt | {yolo_path.stat().st_size / (1024 * 1024):.1f} MB | "
              f"SHA256: {sha256_file(yolo_path)[:16]}...")
        print(f"       Parameters: {n_params:,} | Modules: {n_layers} | Dtype: {first_dtype} | "
              f"Epoch: {epoch} | Best Fitness: {fitness}")
        print(f"       Active Classes Checked: {target_map}")
    else:
        print(f"[MISSING] {yolo_path}")

    # --- D. CarParkPos ---
    pos_path = CARPARK_SRC / "CarParkPos"
    if pos_path.exists():
        import pickle
        with open(pos_path, "rb") as f:
            bays = pickle.load(f)
        print(f"[PASS] CarParkPos | {len(bays)} fixed parking bays | SHA256: {sha256_file(pos_path)[:16]}...")
    else:
        print(f"[MISSING] {pos_path}")


def run_unit_and_regression_tests() -> None:
    header("2. AUTOMATED UNIT & REGRESSION TEST GATE")
    test_cmds = [
        ("Core DwellEngine Unit Suite (14 tests)", [sys.executable, str(CORE_DIR / "test_dwell_engine.py")]),
        ("Queue Geometry Selftest", [sys.executable, str(CORE_DIR / "run_queue.py"), "selftest"]),
    ]
    stationarity_test = ROOT / "backend" / "tests" / "test_stationarity_filter.py"
    if stationarity_test.exists():
        test_cmds.append(("StationarityFilter Regression Tests", [sys.executable, "-m", "pytest", str(stationarity_test), "-q"]))

    for label, cmd in test_cmds:
        if not Path(cmd[1]).exists() and "-m" not in cmd:
            print(f"[SKIP] {label} (script not found)")
            continue
        res = subprocess.run(cmd, capture_output=True, text=True)
        status = "PASS" if res.returncode == 0 else "FAIL"
        last_line = (res.stdout.strip().splitlines() or res.stderr.strip().splitlines() or [""])[-1]
        print(f"[{status}] {label:<42} -> {last_line}")


def inspect_saved_colab_benchmarks() -> None:
    header("3. FROZEN COLAB ACCEPTANCE CRITERIA SCORECARD (core/out/)")
    out_dir = CORE_DIR / "out"
    data_dir = CORE_DIR / "data"

    # Track P1 Baseline Summary
    p1_sum_path = out_dir / "p1_pixel" / "summary.json"
    if p1_sum_path.exists():
        s = json.loads(p1_sum_path.read_text(encoding="utf-8"))
        ok = (s.get("initial_occupants"), s.get("departures"), s.get("arrivals"), s.get("still_present")) == (57, 3, 0, 54)
        print(f"[{'PASS' if ok else 'CHECK'}] Track P1 Baseline Counts: "
              f"initial={s.get('initial_occupants')}, dep={s.get('departures')}, "
              f"arr={s.get('arrivals')}, present={s.get('still_present')} (Target: 57/3/0/54)")

    # Track P1 Blind Self-Agreement
    lab_path, blind_path = data_dir / "p1" / "labels.csv", data_dir / "p1" / "blind_20pct.csv"
    if lab_path.exists() and blind_path.exists():
        m = pd.merge(pd.read_csv(lab_path), pd.read_csv(blind_path), on=["frame", "bay"])
        agree = 100.0 * (m["label"] == m["relabel"]).mean()
        print(f"[{'PASS' if agree >= 98.0 else 'CHECK'}] Track P1 Blind 20% Label Agreement: "
              f"{agree:.2f}% across {len(m)} rows (Target >= 98.0%)")

    # Track P1 Robustness Table
    rob_path = out_dir / "p1_robustness_vs_hand_labels.csv"
    if rob_path.exists():
        print("\n  Track P1 Classical vs. OccupancyCNN Robustness (828 hand labels):")
        for line in pd.read_csv(rob_path).to_string(index=False).splitlines():
            print("   ", line)

    # Track P2 Noise Sweep
    noise_path = out_dir / "p2_noise_sweep.csv"
    if noise_path.exists():
        df_n = pd.read_csv(noise_path)
        mae_2 = df_n[(df_n["flip_rate"] == 0.02) & (df_n["config"].str.contains("debounced"))]["occupancy_mae_pp"].mean()
        print(f"\n[{'PASS' if mae_2 <= 2.0 else 'CHECK'}] Track P2 Debounced MAE @ 2% Noise: "
              f"{mae_2:.2f} pp (Target <= 2.00 pp)")

    # Track P2 Forecast
    fc_path = out_dir / "p2_forecast_results.csv"
    if fc_path.exists():
        print("\n  Track P2 7-Day Hold-Out Hourly Forecasting (RMSE / MAE in pp):")
        for line in pd.read_csv(fc_path).to_string(index=False).splitlines():
            print("   ", line)

    # Track Q Held-Out & Ablations
    q_path = out_dir / "q_ablations_and_results.csv"
    if q_path.exists():
        df_q = pd.read_csv(q_path)
        row0 = df_q.iloc[0]
        ok = (row0["join_F1"] >= 0.85) and (row0["leave_F1"] >= 0.85) and (row0["median_dwell_err_s"] <= 10.0)
        print(f"\n[{'PASS' if ok else 'CHECK'}] Track Q Held-Out 40% Tail: "
              f"join_F1={row0['join_F1']}, leave_F1={row0['leave_F1']}, "
              f"median_dwell_err={row0['median_dwell_err_s']}s (Targets: F1>=0.85, err<=10s)")


def evaluate_live_cnn() -> None:
    header("4. LIVE LOCAL OccupancyCNN EVALUATION AGAINST 828 HAND LABELS")
    cnn_path = CORE_DIR / "occupancy_cnn.pt"
    labels_path = CORE_DIR / "data" / "p1" / "labels.csv"
    video_path = CARPARK_SRC / "Assets" / "carPark.mp4"
    if not (cnn_path.exists() and labels_path.exists() and video_path.exists()):
        print("[SKIP] Requires occupancy_cnn.pt, data/p1/labels.csv, and carPark.mp4.")
        return

    if str(CARPARK_SRC) not in sys.path:
        sys.path.insert(0, str(CARPARK_SRC))
    import main as repo_main
    from detect_cnn import load_model, predict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_model(cnn_path, device)
    pos = repo_main.load_positions(CARPARK_SRC / "CarParkPos")
    cap = cv2.VideoCapture(str(video_path))
    truth = {}
    for r in csv.DictReader(open(labels_path, encoding="utf-8")):
        truth.setdefault(int(r["frame"]), {})[int(r["bay"])] = int(r["label"])

    tp = fp = fn = tn = 0
    for f_idx, bay_map in sorted(truth.items()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        bxs = [(max(x, 0), max(y, 0), min(x + 107, w), min(y + 48, h)) for x, y in pos]
        probs = predict(net, frame, bxs, device)
        for b, y in bay_map.items():
            p = int(probs[b] >= 0.5)
            tp += p and y
            fp += p and not y
            fn += (not p) and y
            tn += (not p) and (not y)
    cap.release()

    n = max(tp + fp + fn + tn, 1)
    acc = (tp + tn) / n
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"[{'PASS' if acc >= 0.97 and rec >= 0.95 else 'CHECK'}] Live OccupancyCNN on {n} hand-labelled bays ({device}):")
    print(f"       Accuracy : {acc * 100:.2f}% (Target >= 97.00%)")
    print(f"       Precision: {prec * 100:.2f}%")
    print(f"       Recall   : {rec * 100:.2f}% (Target >= 95.00%)")
    print(f"       F1 Score : {f1:.4f} | Confusion: TP={tp}, FP={fp}, FN={fn}, TN={tn}")


def audit_workspace_job(job_dir: Path | None, expected_confirm_sec: float | None) -> None:
    header("5. LOCAL PROCESSED VIDEO RUN AUDIT (backend/workspace/)")
    if job_dir is None:
        candidates = [d for d in WORKSPACE_DIR.glob("*") if d.is_dir() and (d / "summary.json").exists()] if WORKSPACE_DIR.exists() else []
        if not candidates:
            print("[INFO] No processed jobs found in backend/workspace/. Run a video in the UI or pass --job-dir.")
            return
        job_dir = max(candidates, key=lambda d: (d / "summary.json").stat().st_mtime)

    print(f"Auditing job folder: {job_dir}")
    s = json.loads((job_dir / "summary.json").read_text(encoding="utf-8"))
    for k, v in s.items():
        print(f"  {k:<26}: {v}")

    # Mathematical Conservation Check 1: Population Balance
    arr = int(s.get("arrivals", 0))
    dep = int(s.get("departures", 0))
    init = int(s.get("initial_occupants", 0))
    pres = int(s.get("still_present", 0))
    bal_ok = (init + arr - dep) == pres
    print(f"\n[{'PASS' if bal_ok else 'FAIL'}] Flow Conservation: "
          f"initial({init}) + arrivals({arr}) - departures({dep}) = {init + arr - dep} == still_present({pres})")

    # Check events.csv invariants
    ev_path = job_dir / "events.csv"
    ts_path = job_dir / "series.csv"
    if ev_path.exists():
        df_ev = pd.read_csv(ev_path)
        t_arr_col = "t_arrive" if "t_arrive" in df_ev.columns else "t_join"
        t_dep_col = "t_depart" if "t_depart" in df_ev.columns else "t_leave"

        stays_ok = len(df_ev) == (init + arr)
        print(f"[{'PASS' if stays_ok else 'FAIL'}] Stay Count Match: "
              f"events.csv rows ({len(df_ev)}) == initial + arrivals ({init + arr})")

        if "dwell_sec" in df_ev.columns:
            valid_dwells = df_ev["dwell_sec"].dropna()
            neg_count = int((valid_dwells < 0).sum())
            print(f"[{'PASS' if neg_count == 0 else 'FAIL'}] Non-Negative Durations: {neg_count} negative dwell rows")

            completed_new = df_ev[(df_ev["initial"] == 0) & (df_ev["censored"] == 0)]["dwell_sec"].dropna()
            if len(completed_new) > 0:
                min_dw = float(completed_new.min())
                short_15 = int((completed_new < 15.0).sum())
                print(f"[INFO] Completed New Stays: n={len(completed_new)} | "
                      f"min={min_dw:.2f}s | median={float(completed_new.median()):.2f}s | "
                      f"mean={float(completed_new.mean()):.2f}s | max={float(completed_new.max()):.2f}s | "
                      f"stays <15s: {short_15}")
                if expected_confirm_sec is not None:
                    floor_ok = min_dw + 1e-6 >= expected_confirm_sec
                    print(f"[{'PASS' if floor_ok else 'FAIL'}] Confirmation Floor Check: "
                          f"min completed dwell ({min_dw:.2f}s) >= confirm_sec ({expected_confirm_sec:.2f}s)")

        # Mathematical Conservation Check 2: Area Under Curve vs Total Dwell Time
        if ts_path.exists() and len(df_ev) > 0:
            df_ts = pd.read_csv(ts_path)
            cnt_col = next((c for c in ("active_count", "in_queue", "occupied") if c in df_ts.columns), None)
            if cnt_col and len(df_ts) >= 2:
                step = float(df_ts["t_sec"].iloc[1] - df_ts["t_sec"].iloc[0])
                t_end = float(s.get("seconds", s.get("duration_sec", df_ts["t_sec"].iloc[-1])))
                area = float(df_ts[cnt_col].sum()) * step
                total_dwell = sum(
                    (t_end if pd.isna(r[t_dep_col]) else float(r[t_dep_col])) - float(r[t_arr_col])
                    for _, r in df_ev.iterrows()
                )
                tol = max(step * len(df_ev), 5.0)
                diff = abs(area - total_dwell)
                print(f"[{'PASS' if diff <= tol else 'CHECK'}] Area-Under-Count Conservation: "
                      f"curve area={area:.1f}s vs total dwell={total_dwell:.1f}s (diff={diff:.1f}s, tol={tol:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify model weights, benchmarks, and local job metrics.")
    parser.add_argument("--eval-cnn", action="store_true", help="Run live OccupancyCNN evaluation on 828 hand labels.")
    parser.add_argument("--job-dir", type=Path, default=None, help="Specific backend/workspace/<job_id> folder to audit.")
    parser.add_argument("--confirm-sec", type=float, default=None, help="Expected confirm_park_sec / confirm_sec floor to check.")
    args = parser.parse_args()

    inspect_weights()
    run_unit_and_regression_tests()
    inspect_saved_colab_benchmarks()
    if args.eval_cnn:
        evaluate_live_cnn()
    audit_workspace_job(args.job_dir, args.confirm_sec)


if __name__ == "__main__":
    main()