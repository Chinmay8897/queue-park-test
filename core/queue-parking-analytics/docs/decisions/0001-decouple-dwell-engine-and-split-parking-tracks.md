# ADR-001: Decouple Spatio-Temporal Dwell Engine and Split Parking Evaluation into Video Occupancy (P1) and Multi-Day Time Series (P2)

## Status
Accepted (v3.1)

## Date
2026-11-12

## Context
The bundled `carPark.mp4` clip is 28.3 seconds long (679 frames at 24 fps) with 57 initial cars, 3 departures, and 0 arrivals, which cannot support 60-second rolling flow rates or multi-day forecasting. Additionally, stock COCO YOLO weights fail on top-down overhead cars[cite: 1].

## Decision
1. Isolate all confirmation, grace-period, spatial relinking, initial-occupant, and right-censoring rules in `dwell_engine.py`[cite: 1].
2. Split validation into Track P1 (`carPark.mp4` occupancy & degradation robustness), Track P2 (`PKLot` 12,416-XML multi-day series, noise sweep, and hourly forecasting), and Track Q (25 fps CFR queue video with cached `obs.json` and 60%/40% temporal split)[cite: 1].

## Consequences
- `dwell_engine.py` is 100% unit-testable on CPU in <0.2s (14 unit tests)[cite: 1].
- Hyperparameter tuning on Track Q replays cached `obs.json` files in <2s without re-running GPU inference[cite: 1].
