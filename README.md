# Queue & Parking Analytics Studio

A local full-stack web studio that lets users upload arbitrary video formats (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) of pedestrian queues or vehicle parking lots, interactively calibrate Regions of Interest (ROI) over Frame 0, execute verified computer-vision and spatio-temporal dwell models locally, and inspect annotated H.264 video alongside real-time telemetry dashboards.

---

## Repository Structure

```
queue-park-test/
├── core/                               # Immutable frozen ML models & engines (commit 3e8539a)
│   ├── queue-parking-analytics/        # Frozen v3.1 DwellEngine, YOLOv11m weights, Colab benchmarks
│   │   ├── dwell_engine.py             # Spatio-temporal dwell engine (SHA256 verified)
│   │   ├── test_dwell_engine.py        # 14/14 unit test suite for DwellEngine
│   │   ├── run_queue.py                # Reference Colab runner with ByteTrack
│   │   ├── yolo11m.pt                  # Pre-trained YOLOv11 Medium weights (gitignored — auto-hydrated by scripts/verify_colab_core.py)
│   │   ├── occupancy_cnn.pt            # Pre-trained OccupancyCNN weights (gitignored — auto-hydrated by scripts/verify_colab_core.py)
│   │   ├── bay_tools.py                # Bay polygon and bounding-box spatial helpers
│   │   ├── pklot_study.py              # Cross-dataset generalization benchmark
│   │   ├── forecast_pklot.py           # Temporal forecasting evaluation script
│   │   └── data/ & out/                # Benchmark clips, ground truths & failure gallery assets
│   └── Car_Parking_Space_Detection/    # 69-bay lot assets, OccupancyCNN, and classical detector
│       ├── Source Code/
│       │   ├── CarParkPos              # Serialized pickle containing 69 bay coordinate tuples
│       │   ├── train_classifier.py     # OccupancyCNN PyTorch model architecture & training code
│       │   ├── ParkingSpacePicker.py   # Classical interactive coordinate selector GUI
│       │   ├── detect_cnn.py           # Standalone OccupancyCNN inference runner
│       │   ├── detect_ai.py            # AI classifier benchmark utility
│       │   └── Assets/carPark.mp4      # Benchmark 69-bay parking lot video
│       └── requirements.txt            # Upstream core dependencies reference
├── backend/                            # FastAPI REST & WebSocket Backend (Port 8000)
│   ├── app/
│   │   ├── config.py                   # Pydantic-settings configuration & model path resolution
│   │   ├── errors.py                   # Typed AppError hierarchy (NotFoundError, ValidationError, etc.)
│   │   ├── main.py                     # FastAPI application factory, CORS middleware & router registration
│   │   ├── routers/
│   │   │   ├── jobs.py                 # Batch processing endpoints (presets, upload, inference, H.264 video, CSVs)
│   │   │   └── streams.py              # Live streaming endpoints (RTSP snapshot, start, MJPEG feed, telemetry WS, stop)
│   │   ├── schemas/
│   │   │   ├── job.py                  # Pydantic v2 schemas for batch jobs, summary metrics & time-series
│   │   │   └── stream.py               # Pydantic v2 schemas for live RTSP, telemetry packets & stream controls
│   │   └── services/
│   │       ├── video_normalizer.py     # FFmpeg CFR (25/24 FPS) normalization & H.264 web transcoding
│   │       ├── inference_service.py    # YOLOv11m + ByteTrack + OccupancyCNN + DwellEngine batch engine
│   │       ├── frame_source.py         # Threaded LiveRTSPSource (TCP reconnect) & RecordedFileSource (zero-drop reader)
│   │       └── stream_worker.py        # StreamManager & StreamWorker for MJPEG broadcast & live WebSocket metrics
│   ├── tests/                          # Automated backend test suites
│   │   ├── conftest.py                 # Pytest test client fixtures & test isolation setup
│   │   ├── test_jobs_api.py            # Integration tests for upload, presets, validation & batch pipeline
│   │   ├── test_streams_api.py         # Live RTSP snapshot, MJPEG streaming & credential masking tests
│   │   └── test_regression_contracts.py# AI regression contracts (frozen DwellEngine SHA256 & codec parity)
│   ├── workspace/                      # Runtime job scratch directory (transcoded videos, events.csv, gitignored)
│   ├── requirements.txt                # Python backend dependencies (FastAPI, PyTorch, Ultralytics, OpenCV, etc.)
│   └── ruff.toml                       # Ruff linter and formatter configuration
├── frontend/                           # Next.js 16 Computer Vision Studio (Port 3000, App Router, Turbopack)
│   ├── public/                         # Static SVG assets & icons
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx              # Root HTML shell & dark-mode font configuration
│   │   │   ├── page.tsx                # Studio orchestrator (3-stage workflow: Source → Calibrate → Telemetry)
│   │   │   └── globals.css             # Tailwind CSS typography and studio theme rules
│   │   ├── components/
│   │   │   ├── VideoUploader.tsx       # Video drag-and-drop, Live RTSP/Webcam tab, benchmark presets & mode selectors
│   │   │   ├── InteractiveROICanvas.tsx# HTML5 responsive canvas for custom ROI polygon & 69-bay overlay
│   │   │   ├── ParameterControls.tsx   # Spatio-temporal sliders (confirm, grace, track_buffer, conf, imgsz, link_dist)
│   │   │   ├── BatchProcessingProgress.tsx# Real-time batch progress bar, elapsed timer & completion estimator
│   │   │   ├── LiveStreamPlayer.tsx    # Live MJPEG stream viewer, actual FPS readout & stop/export workflow
│   │   │   ├── AnnotatedVideoPlayer.tsx# HTML5 H.264 video player with HTTP Range scrubbing support
│   │   │   ├── TelemetryDashboard.tsx  # KPI cards, dual Recharts graphs (occupancy/rates) & live event ledger
│   │   │   ├── ErrorBanner.tsx         # User-facing error notifications with retry actions
│   │   │   └── ErrorBoundary.tsx       # React error boundary for unhandled client-side exceptions
│   │   └── lib/
│   │       ├── api.ts                  # REST API client & WebSocket URL generators
│   │       ├── types.ts                # TypeScript definitions mapped 1-to-1 to Pydantic v2 schemas
│   │       └── carParkBays.ts          # Static 69-bay coordinate definitions for canvas overlays
│   ├── next.config.ts                  # Next.js configuration (Turbopack, cache components & proxy routing)
│   ├── package.json                    # Frontend dependencies (Lucide icons, Recharts, Tailwind CSS)
│   ├── tsconfig.json                   # TypeScript strict compiler options
│   └── eslint.config.mjs               # ESLint configuration
├── docs/                               # Project architecture records & technical documentation
│   ├── adr/                            # Architecture Decision Records
│   │   ├── 0002-nextjs-fastapi-local-studio-architecture.md
│   │   ├── 0003-ffmpeg-cfr-and-h264-web-video-pipeline.md
│   │   ├── 0004-live-rtsp-and-streaming-long-video-architecture.md
│   │   └── README.md                   # ADR index table
│   └── PIPELINE-IMPROVEMENTS.md        # Technical guide for box-truck merging, SAHI slicing & domain fine-tuning
├── scripts/
│   └── verify_colab_core.py            # Automated integrity & SHA256 checksum verification for core models
├── start_demo.ps1                      # Windows 11 PowerShell 1-click launcher (starts backend & frontend)
├── start_demo.sh                       # Linux / macOS / Bash 1-click launcher
├── SPEC.md                             # Phase 1 & 2 functional specifications for batch analytics
├── SPEC-STREAMING.md                   # Phase 3 functional specifications for live RTSP & streaming feeds
├── PROJECT-CONTEXT.md                  # Project context, technical constraints & design guidelines
├── CLAUDE.md                           # AI engineer runbook & verification checklists
├── .gitignore                          # Git ignore rules (excludes models, workspace, node_modules, videos)
└── README.md                           # Main user and developer documentation
```

---

## Prerequisites

1. **Python 3.11+** (Tested on Python 3.13)
2. **Node.js 18+** & **npm** (Tested on Node v22.18.0)
3. **FFmpeg & FFprobe** with `libx264` support installed and accessible on system `PATH`:
   ```bash
   ffmpeg -version
   ffprobe -version
   ```

---

## Installation

### 1. Backend Dependencies

Install the required Python packages into your environment:
```bash
pip install -r backend/requirements.txt
```

### 2. Frontend Dependencies

Install the Next.js dependencies:
```bash
cd frontend
npm install
cd ..
```

---

## 1-Click Launch

### Windows 11 (PowerShell)

Run the root PowerShell launcher:
```powershell
.\start_demo.ps1
```
This script automatically:
1. Runs `scripts/verify_colab_core.py` to confirm `core/` model integrity.
2. Starts the FastAPI backend at `http://127.0.0.1:8000`.
3. Starts the Next.js frontend at `http://localhost:3000`.
4. Traps `Ctrl+C` to cleanly terminate both processes without leaving orphaned background tasks.

### Linux / macOS / Git Bash

Run the root shell launcher:
```bash
chmod +x start_demo.sh
./start_demo.sh
```

### Manual Launch (Separate Terminals)

**Terminal 1 — Backend (FastAPI)**:
```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Frontend (Next.js 16)**:
```bash
cd frontend
npm run dev -- --port 3000
```

Open your browser to:
- **Studio Interface**: [http://localhost:3000](http://localhost:3000)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## Verification & Test Suites

### 1. Verify Core ML Integrity
```bash
python scripts/verify_colab_core.py
```
*Expected: 14/14 unit tests pass, `run_queue.py selftest` passes, SHA256 hashes match.*

### 2. Run Backend API Integration Tests
```bash
python -m pytest backend/tests/test_jobs_api.py -v
```
*Verifies preset loading, invalid extension rejection, path traversal protection, and end-to-end processing of `carPark.mp4` (`initial_occupants == 57`, `departures == 3`, `arrivals == 0`, `still_present == 54`).*

### 3. Run AI Regression Contract Tests
```bash
python -m pytest backend/tests/test_regression_contracts.py -v
```
*Verifies `dwell_engine.py` is byte-identical to frozen v3.1, synthetic 5s queue clips transcode to valid H.264/yuv420p video (`ffprobe` verified), and `parking_fixed` with `OccupancyCNN` satisfies all metrics.*

### 4. Run Live RTSP & Streaming Tests
```bash
python -m pytest backend/tests/test_streams_api.py -v
```
*Verifies RTSP snapshot frame capture, credential masking in logs/errors, MJPEG broadcast delivery, zero-drop sequential recorded playback, and WebSocket live telemetry.*

### 5. Run Full Backend Test Suite
```bash
python -m pytest backend/tests/ -v
```
*Executes all 16 integration, regression, and streaming test suites.*

### 6. Run Frontend TypeScript & Production Build Checks
```bash
cd frontend
npx tsc --noEmit
npm run build
cd ..
```
*Confirms 0 TypeScript compiler errors and builds static pages via Turbopack.*

---

## Supported Vision Pipelines

1. **`queue` (Pedestrian Queue Wait-Time & Flow)**:
   - **Model**: `yolo11m.pt` (COCO class 0: `person`) + `ByteTrack` + `DwellEngine`.
   - **Geometry**: Bottom-center bounding-box foot anchor `(cx, y2)` tested via `cv2.pointPolygonTest` against user-drawn Polygon ROI.
   - **HUD & Overlay**: Yellow ROI polygon, confirmed green / confirming amber bounding boxes and foot circles, `ID:{key} {wait_s:.1f}s` timers, top HUD banner (`In queue: N | avg wait: X.Xs | longest: Y.Ys`).

2. **`parking_fixed` (Overhead 69-Bay Lot)**:
   - **Model**: `OccupancyCNN` (`occupancy_cnn.pt`, PyTorch ConvNet) or Classical OpenCV adaptive threshold (`threshold=900`) over 69 fixed bays from `CarParkPos`.
   - **HUD & Overlay**: Red (`occupied`) / Green (`available`) bay boxes, `#bay_id {dwell_s:.0f}s` timers, top HUD banner (`Occupied X  Available Y  (Z.Z%)`).

3. **`parking_dynamic` (Angled Parking Zone)**:
   - **Model**: `yolo11m.pt` (COCO classes 2, 3, 5, 7: `car, motorcycle, bus, truck`) + `ByteTrack` + `DwellEngine`.
   - **Geometry**: Bounding-box center anchor `(cx, cy)` in Polygon ROI.
   - **HUD & Overlay**: Vehicle boxes, center anchor dots, `ID:{key} {dwell_s:.1f}s` timers, top HUD banner (`Parked in zone: N | avg wait: X.Xs | longest: Y.Ys`).

---

## Mandatory Video Pipeline Rules

1. **Two-Pass FFmpeg Pipeline**:
   - **Pre-Inference CFR Normalization**: Converts arbitrary uploaded formats (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) to Constant Frame Rate (`25 fps` for queue/dynamic; `24 fps` for fixed bays) before running inference so frame-based math ($t = \text{frame\_idx} / \text{fps}$) is exact.
   - **Post-Inference Web Transcoding**: Transcodes OpenCV's raw annotated `demo_raw.mp4` output to browser-compatible H.264 `yuv420p` with `+faststart` (`demo_web.mp4`) for HTML5 `<video>` scrubbing with HTTP Range (206) support.
2. **Immutable Core Boundary**:
   - `core/queue-parking-analytics/` and `core/Car_Parking_Space_Detection/` are read-only production code frozen from Colab commit `3e8539a`. `DwellEngine`, `summary`, and `timeseries` are imported directly without modifications.
