# ADR-0004: Add Non-Blocking MJPEG + WebSocket Streaming for Live RTSP CCTV and Long Recorded Videos

## Status
Accepted

## Date
2026-11-20

## Context
Our existing local web application (`backend/` + `frontend/`) processes uploaded videos in synchronous batch mode (`POST /api/jobs/{job_id}/process`), which works for short clips but blocks the UI on 60+ minute videos and cannot ingest 24/7 live RTSP CCTV streams.

## Decision
1. **Additive Streaming Layer (`/api/streams/*`)**: Keep existing `/api/jobs/*` batch endpoints and `core/queue-parking-analytics/` untouched.
2. **Unified Frame Ingestion (`frame_source.py`)**: Abstract frame reading behind `LiveRTSPSource` (threaded latest-frame producer with `rtsp_transport;tcp` and exponential-backoff reconnect, monotonic clock) and `RecordedFileSource` (sequential zero-drop reader, frame-indexed clock `t = frame_idx / fps`).
3. **Real-Time Browser Delivery**: Stream annotated frames over HTTP MJPEG (`GET /api/streams/{stream_id}/mjpeg`) and push 1-second telemetry snapshots over WebSockets (`WS /api/streams/{stream_id}/telemetry`).
4. **Bounded RAM**: Periodically flush completed events from `DwellEngine.events` to append-mode `events.csv` on disk so 60-minute videos and 24/7 streams maintain flat memory usage.

## Consequences
- Users see bounding boxes, ROI polygons, dwell timers, and live Recharts telemetry within ~1–2 seconds of starting a live RTSP stream or 60-minute video.
- Recorded videos retain 100% mathematical parity with the verified v3.1 `DwellEngine` batch pipeline.