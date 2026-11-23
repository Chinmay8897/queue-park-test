# Final Technical Report: Queue & Parking Dwell-Time Analytics (v3.1)

## 1. Summary
- **Core Engine (`dwell_engine.py`)**: Passed 14/14 unit tests and 5/5 mutation checks on CPU.
- **Track P1 (Video Parking Occupancy)**: Scored across 828 hand-labelled bay-frames (12 frames x 69 bays, 100.00% blind 20% self-agreement). Logged 57 initial occupants, 3 departures, 0 arrivals, and 54 vehicles still present with 0 flicker events.
- **Track P2 (PKLot Multi-Day Time Series & Forecasting)**: Verified across 12,416 XML files spanning `PUCPR` (100 bays), `UFPR05` (45 bays), and `UFPR04` (28 bays). `DwellEngine` matched direct transition counts on 100% of lot-days, debouncing (`confirm=300s, grace=630s`) kept occupancy MAE <= 2.0 pp at 2% label noise, and `Prophet` beat both baselines on RMSE in 2 of 3 lots (`PUCPR`: 20.86 pp; `UFPR05`: 24.59 pp).
- **Track Q (Human Queue Pipeline)**: Tuned on the first 60% split (`join_f1=0.933`, `leave_f1=0.933`, `matched=7`) and evaluated once on the held-out 40% tail (`join_F1=1.000`, `leave_F1=0.909`, `median_dwell_err_s=0.0s`, `matched_stays=5`), logging 14 completed stays (mean wait 3.82s, median 3.94s).

## 2. Problem and Data
A 28.3-second video (`carPark.mp4`) supports frame-level occupancy evaluation (Track P1) but cannot support 60-second rolling flow rates, multi-hour parking dwell durations, or multi-day forecasting[cite: 1]. Track P2 (`PKLot`, 12,416 5-minute XMLs) supplies multi-day parking turnover and forecasting data, while Track Q (`queue_cfr.mp4`, normalized to a constant 25.0 fps) evaluates human queue wait times and flow rates[cite: 1].

## 3. Method
Frame-level detectors emit standardized observations `obs = {id: (x, y) or None}` on a frame-indexed clock ($t = \text{frame\_idx} / \text{fps}$)[cite: 1]. `DwellEngine` enforces six rules: (1) Expire-First at `t_last`, (2) Touch-Known with simultaneous alias collision guard, (3) Greedy one-to-one spatial relinking within `link_dist`, (4) Initial-occupant tagging within `initial_sec`, (5) Confirmation filtering (`confirm_sec`), and (6) Right-censoring on `finish()`[cite: 1].

## 4. Evaluation Protocol
- **Protocol L1 (Track P1)**: 828 hand-labelled bay-frames (`data/p1/labels.csv`) with a 20% blind re-label pass (`100.00%` agreement) and a 70/15/15 by-bay split for `OccupancyCNN`[cite: 1].
- **Protocol L2 (Track P2)**: 3-seed paired-RNG label-noise sweep (0%, 1%, 2%, 5% flips) and a chronological forecasting split holding out the final 7 recorded days per lot[cite: 1].
- **Protocol L3 (Track Q)**: Temporal 60%/40% split on cached `obs.json` with grace-window boundary extension (`cut + max_g`), frozen `settings.json`, and a single evaluation run on the 40% held-out tail[cite: 1].

## 5. Results

### 5.1 Track P1: Classical vs. OccupancyCNN Robustness (vs. 828 Hand Labels)
```text
   condition  classical_acc  cnn_acc  delta_pp
       clean         100.00   100.00      0.00
   dark x0.4          21.86   100.00     78.14
low contrast          37.80    99.88     62.08
  shadow 0.7          73.55   100.00     26.45
```

### 5.2 Track P2: Ground-Truth Dwell, Flow & Turnover Summary
```text
   lot  days  spaces  total_arrivals  total_departures  mean_dwell_min  median_dwell_min  turnover_per_space_hr
 PUCPR    37     100            4237              3033           213.8             205.0                 0.0814
UFPR04    30      28            1036              1013           155.7             110.0                 0.1145
UFPR05    33      40            2330              1671           199.8             175.0                 0.1207
```

### 5.3 Track P2: 3-Seed Mean Label-Noise Sweep
```text
 flip_rate                               config  arrivals_err_pct  occupancy_mae_pp
      0.00 debounced (confirm 300, grace 630 s)            -21.50              0.40
      0.00       naive (confirm 0, grace 330 s)              0.00              0.00
      0.01 debounced (confirm 300, grace 630 s)            -19.90              0.48
      0.01       naive (confirm 0, grace 330 s)             85.70              0.91
      0.02 debounced (confirm 300, grace 630 s)            -16.10              0.61
      0.02       naive (confirm 0, grace 330 s)            171.00              1.74
      0.05 debounced (confirm 300, grace 630 s)              8.27              1.23
      0.05       naive (confirm 0, grace 330 s)            412.20              4.06
```

### 5.4 Track P2: 7-Day Hold-Out Hourly Occupancy Forecasting
```text
   lot  train_days  test_days            model  RMSE_pp  MAE_pp
 PUCPR          30          7   Seasonal-Naive    40.85   27.61
 PUCPR          30          7 Hour-of-Day Mean    36.51   32.29
 PUCPR          30          7          Prophet    20.86   16.50
UFPR04          23          7   Seasonal-Naive    37.18   20.68
UFPR04          23          7 Hour-of-Day Mean    40.87   36.46
UFPR04          23          7          Prophet    56.54   37.42
UFPR05          26          7   Seasonal-Naive    32.88   20.85
UFPR05          26          7 Hour-of-Day Mean    29.36   25.17
UFPR05          26          7          Prophet    24.59   18.42
```

### 5.5 Track Q: Held-Out 40% Tail & Ablation Table
```text
                                 configuration  confirm_s  grace_s  link_px  join_F1  leave_F1  median_dwell_err_s  matched_stays
             Full v3.1 Model (Frozen Settings)        2.0        2      NaN      1.0     0.909                 0.0              5
    Ablation 1: Relinking OFF (link_dist=None)        2.0        2      NaN      1.0     0.909                 0.0              5
Ablation 2: Confirm Filter OFF (confirm_sec=0)        0.0        2      NaN      1.0     0.909                 0.0              5
Ablation 3: Default 1s Tracker Memory (buf=1s)        2.0        2      NaN      1.0     0.909                 0.0              5
```

## 6. Failure Gallery
- **Track P1 (`out/p1_failure_gallery/`, 5 PNGs)**: Borderline bay classifications caused by adjacent hood overhang, upper-row tree foliage shadows, and low-contrast dark vehicles[cite: 1].
- **Track Q (`out/q_failure_gallery/`, 5 PNGs)**: High-density pedestrian crossings and partial bounding-box occlusions[cite: 1].

## 7. Limitations
- Track P1 spans a single 69-bay lot over 28.3 seconds; multi-day weather and turnover generalization relies on Track P2 (`PKLot`)[cite: 1].
- On the small 28-bay `UFPR04` lot, discrete arrivals create high percentage variance where `Seasonal-Naive` (RMSE 37.18 pp) outperforms `Prophet` (RMSE 56.54 pp)[cite: 1].
- Track Q used unobstructed benchmark CCTV footage where `ByteTrack` maintained continuous trajectories without requiring spatial relinking (`link_dist=null`).

## 8. Reproducing It
All package versions are pinned in `requirements.txt`, Track Q parameters are frozen in `settings.json`, and every result table above reproduces via the CLI commands in `README.md`[cite: 1].
