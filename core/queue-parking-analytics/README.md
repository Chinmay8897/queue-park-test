# Unified Queue Wait-Time & Parking Dwell-Time Analytics System (v3.1)

Decoupled computer vision and spatio-temporal state-machine pipeline for measuring human queue wait times, join/leave flow rates, and vehicle parking utilization, dwell durations, turnover, and hourly occupancy forecasts.

## Quick Start & Reproducibility Commands

```bash
# 1. Run the 14 automated unit tests (<0.2s on CPU) and Queue geometry selftest
python test_dwell_engine.py
python run_queue.py selftest

# 2. Track P1: Overhead Parking Video (69 fixed bays on carPark.mp4)
python bay_tools.py score /content/Car_Parking_Space_Detection data/p1/labels.csv --detector classical
python bay_tools.py score /content/Car_Parking_Space_Detection data/p1/labels.csv --detector cnn
python bay_tools.py run   /content/Car_Parking_Space_Detection out/p1_pixel --detector classical

# 3. Track P2: PKLot Multi-Day 5-Minute Time Series & Forecasting (12,416 XMLs)
python pklot_study.py /content/PKLot_xml out/
python forecast_pklot.py /content/PKLot_xml out/p2_forecast_results.csv

# 4. Track Q: Human Queue Pipeline (YOLO11m + ByteTrack + DwellEngine)
python tune_queue.py data/q/queue_events.csv out/out_buf1/obs.json out/out_buf3/obs.json out/out_buf5/obs.json --split 0.6
python tune_queue.py data/q/queue_events.csv out/out_buf1/obs.json --split 0.6 --final 2,2,none
```

## Architecture Overview
- **`dwell_engine.py`**: Dependency-free 6-rule state machine (Expire-First, Touch-Known with simultaneous alias guard, Greedy Spatial Relinking, Initial-Occupant Tagging, Confirmation Filtering, and Right-Censoring on Finish).
- **Track P1 (`bay_tools.py`)**: Evaluates classical adaptive thresholding vs. 287k-parameter `OccupancyCNN` across 828 hand-labelled bay-frames and 3 lighting degradations.
- **Track P2 (`pklot_study.py`, `forecast_pklot.py`)**: Validates multi-day arrivals, departures, dwell times, 3-seed label-noise tolerance, and 7-day hold-out hourly forecasting (`Seasonal-Naive`, `Hour-of-Day Mean`, `Prophet`).
- **Track Q (`run_queue.py`, `tune_queue.py`)**: Runs `yolo11m.pt` + `ByteTrack` on constant 25 fps video, caches `obs.json`, tunes on the first 60% split, and scores once on the held-out 40% tail.

See [REPORT.md](REPORT.md) for full results and [docs/decisions/](docs/decisions/) for Architecture Decision Records.
