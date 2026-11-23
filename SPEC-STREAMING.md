# Streaming Addendum Specification (`SPEC-STREAMING.md`)

## 1. New Backend Modules (`backend/app/`)
- `app/schemas/stream.py`: Pydantic v2 models (`StreamSnapshotRequest`, `StreamStartRequest`, `StreamStartResponse`, `LiveTelemetryPacket`, `StreamStopResponse`).
- `app/services/frame_source.py`:
  * `LiveRTSPSource(url)`: Background thread reading `cv2.VideoCapture(url, cv2.CAP_FFMPEG)` with `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"`, `CAP_PROP_BUFFERSIZE=1`, exponential-backoff reconnect (`1s..30s`), and credential masking in all logs.
  * `RecordedFileSource(path, target_fps=None)`: Sequential reader exposing `fps`, `total_frames`, `progress_pct`, and exact `t = frame_idx / fps`.
- `app/services/stream_worker.py`:
  * `StreamManager` (singleton registry of active `StreamWorker` instances) + `StreamWorker` background thread.
  * Imports `DwellEngine` unmodified from `core/queue-parking-analytics/dwell_engine.py`.
  * Supports all 3 modes (`queue`, `parking_fixed`, `parking_dynamic`) with identical model weights (`yolo11m.pt`, `occupancy_cnn.pt`) and HUD overlays as `inference_service.py`.
  * Maintains a `collections.deque` for live rolling `arrivals_per_min` / `departures_per_min` and flushes completed `eng.events` to `backend/workspace/{stream_id}/events.csv` every 60 seconds.
  * Encodes the latest annotated frame as JPEG (`quality=80`) in a thread-safe buffer for MJPEG subscribers.
- `app/routers/streams.py` (registered in `app/main.py` at prefix `/api/streams`):
  * `POST /api/streams/snapshot`: Grabs 1 frame from an `rtsp_url` (or webcam index `"0"`) and saves `frame_0.jpg` so the user can draw an ROI polygon in `InteractiveROICanvas.tsx`.
  * `POST /api/streams/start`: Starts a `StreamWorker` from either `source_type="rtsp"` (with `rtsp_url`) or `source_type="file"` (with an uploaded `job_id`) and returns `{ "stream_id", "mjpeg_url", "telemetry_ws_url" }`.
  * `GET /api/streams/{stream_id}/mjpeg`: Async `StreamingResponse` yielding `multipart/x-mixed-replace; boundary=frame`.
  * `WS /api/streams/{stream_id}/telemetry`: Pushes 1-second `LiveTelemetryPacket` JSON frames (`t_sec`, `progress_pct`, `fps_actual`, `active_count`, `avg_active_wait_sec`, `arrivals_per_min`, `departures_per_min`, `occupied_spaces`, `available_spaces`, `occupancy_pct`, `completed_total`, `recent_events`).
  * `POST /api/streams/{stream_id}/stop`: Stops worker cleanly, calls `eng.finish()`, flushes final `events.csv` and `summary.json`, and releases OpenCV captures.

## 2. Edits to Existing Frontend (`frontend/src/`)
- `src/lib/types.ts`: Add TypeScript interfaces matching `app/schemas/stream.py`.
- `src/components/VideoUploader.tsx`: Add a **Live CCTV / Webcam (RTSP)** tab alongside the existing file dropzone, with an RTSP URL input (or `"0"` for local webcam), a **"Grab Snapshot Frame"** button calling `POST /api/streams/snapshot`, and a toggle on uploaded files: **"Stream Live While Processing (Recommended for Long Videos)"** vs. **"Batch Process (Downloadable MP4)"**.
- `src/components/LiveStreamPlayer.tsx`: Renders `<img src={mjpegUrl} />` with a pulsing `LIVE` (or `STREAMING X%`) badge, actual inference FPS indicator, progress bar for recorded files, and a **"Stop & Export CSV"** button.
- `src/components/TelemetryDashboard.tsx` & `src/app/page.tsx`: Connect to `WS /api/streams/{stream_id}/telemetry` when in streaming mode, updating KPI cards and Recharts graphs in real time using a 120-point sliding window so browser rendering stays at 60 fps.