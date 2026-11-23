# ADR-0002: Decouple Next.js 16 Studio Frontend from Local FastAPI Vision Worker Wrapping Frozen v3.1 DwellEngine

## Status
Accepted

## Date
2026-11-18

## Context
We need a local web demo where a user uploads arbitrary video files of pedestrian queues or vehicle parking lots, interactively defines an ROI, and plays back the processed video with bounding boxes, dwell timers, and time-series charts. Our core ML models (`yolo11m.pt`, `occupancy_cnn.pt`) and state machine (`dwell_engine.py`) are implemented in Python and verified in Google Colab (commit `3e8539a`)[cite: 1, 2].

## Decision Drivers
* **Zero regression on verified ML logic**: `dwell_engine.py` must remain unmodified and pass all 14 unit tests[cite: 2].
* **Native PyTorch/OpenCV execution**: Video inference requires direct access to local CUDA GPU or multi-core CPU tensors without Node.js serialization bottlenecks.
* **Interactive browser UX**: Drawing polygon vertices over Frame 0 and charting time-series telemetry requires a stateful React/Next.js client.

## Considered Options
### Option 1: Next.js 16 Frontend + Local FastAPI Python Worker
- **Pros**: Clean REST/JSON contract; direct Python import of `dwell_engine.py`, `ultralytics`, and `torch`; native HTTP Range video streaming via `FileResponse`.
- **Cons**: Two local processes (`port 3000` and `port 8000`) managed via a single PowerShell launcher script (`start_demo.ps1`).

### Option 2: Next.js API Routes Spawning Python CLI Scripts
- **Pros**: Single server port.
- **Cons**: Reloads `yolo11m.pt` and PyTorch from disk on every request, lacks typed Pydantic validation, and risks zombie child processes on Windows.

## Decision
We will implement **Option 1**: a **Next.js 16 (App Router + Turbopack)** frontend communicating over typed JSON/HTTP endpoints with a persistent **FastAPI** backend service on `localhost:8000`.

## Consequences
### Positive
- `core/queue-parking-analytics/dwell_engine.py` is imported as an immutable module with zero edits[cite: 2].
- Models warm up cleanly and serve repeatable inference across multiple uploaded videos.
### Negative
- Requires CORS configuration between `localhost:3000` and `localhost:8000` and a unified startup script (`start_demo.ps1`).