# Technical Specification: Queue & Parking Analytics Studio

## 1. Supported Vision Pipelines (`backend/app/services/inference_service.py`)
1. **`queue` (Pedestrian Queue Wait-Time & Flow)**:
   - Model: `core/queue-parking-analytics/yolo11m.pt` (COCO class `[0]`: `person`) + `ByteTrack` + `DwellEngine`.
   - Geometry: Bottom-center bounding-box foot anchor `(cx, y2)` tested via `cv2.pointPolygonTest` against user-drawn Polygon ROI.
   - Overlay: Yellow ROI polygon, green bounding boxes + foot dots for confirmed tracks (`amber` while confirming), `ID:{key} {wait_s:.1f}s` labels, and top HUD bar (`In queue: N | avg wait: X.Xs | longest: Y.Ys`).
2. **`parking_fixed` (Overhead Fixed-Bay Parking — 69 Bays)**:
   - Model: `OccupancyCNN` (`core/queue-parking-analytics/occupancy_cnn.pt`) or Classical OpenCV adaptive threshold (`--threshold 900`) over `CarParkPos` (69 bays of `107x48 px`) + `DwellEngine`.
   - Overlay: Red (`occupied`) and green (`available`) bay rectangles, `#bay_id {dwell_s:.0f}s` labels, and top HUD bar (`Occupied X  Available Y  (Z.Z%)`).
3. **`parking_dynamic` (Angled CCTV Vehicle Parking Zone)**:
   - Model: `core/queue-parking-analytics/yolo11m.pt` (COCO classes `[2, 3, 5, 7]`: `car, motorcycle, bus, truck`) + `ByteTrack` + `DwellEngine`.
   - Geometry: Bounding-box center `(cx, cy)` inside user-drawn Polygon ROI.
   - Overlay: Vehicle bounding boxes, center anchor dots, `ID:{key} {dwell_s:.1f}s` parking duration labels, and top HUD bar (`Parked in zone: N | avg wait: X.Xs | longest: Y.Ys`).

## 2. REST API Endpoints (`http://localhost:8000`)
- `GET /api/jobs/presets`: Lists bundled local test videos (`carPark.mp4` from `core/Car_Parking_Space_Detection/Source Code/Assets/carPark.mp4` and `out/q_final/demo.mp4` if available) so the user can test with 1 click without searching for files.
- `POST /api/jobs/upload`: Accepts `multipart/form-data` (`file`) or JSON `{ "preset_id": "carpark" }`, saves `raw_input.<ext>`, extracts `frame_0.jpg` + metadata (`width`, `height`, `native_fps`, `duration_sec`), and returns `UploadResponse` (`201 Created`) with `default_roi`.
- `POST /api/jobs/{job_id}/process`: Accepts `ProcessRequest` (`mode`, `detector`, `roi_polygon`, `confirm_sec`, `grace_sec`, `initial_sec`, `link_dist_px`, `track_buffer_sec`, `window_sec`), runs CFR normalization + inference + H.264 web transcoding, saves `events.csv`, `series.csv`, `summary.json`, and `demo_web.mp4`, and returns `JobResultResponse`.
- `GET /api/jobs/{job_id}/frame0`: Streams `frame_0.jpg` (`image/jpeg`).
- `GET /api/jobs/{job_id}/video`: Streams `demo_web.mp4` (`video/mp4`) with HTTP Range support for smooth scrubbing.
- `GET /api/jobs/{job_id}/events.csv`: Downloads `events.csv` (`text/csv`).

## 3. Frontend Studio UX (`frontend/src/app/page.tsx`)
- **3-Stage Workflow**:
  1. **Source & Mode Selection (`VideoUploader.tsx`)**: Drag-and-drop any video file OR click a 1-click Benchmark Preset (`carPark.mp4` Overhead 69-Bay Lot), choose task mode (`queue`, `parking_fixed`, `parking_dynamic`), and upload.
  2. **ROI & Engine Calibration (`InteractiveROICanvas.tsx` + `ParameterControls.tsx`)**: Interactive HTML5 `<canvas>` over `frame_0.jpg` allowing point-and-click polygon editing (plus "Reset Default ROI" and "Load Frozen Colab Settings" buttons), paired with sliders for `confirm_sec`, `grace_sec`, `link_dist_px`, `track_buffer_sec`, and `window_sec`.
  3. **Annotated Playback & Telemetry (`AnnotatedVideoPlayer.tsx` + `TelemetryDashboard.tsx`)**: HTML5 `<video>` player with side-by-side Original vs. Processed toggle, 8 KPI summary cards, two Recharts time-series charts (`Active Count / Occupancy %` and `Arrival Rate vs. Departure Rate`), and a filterable Events table with CSV export.