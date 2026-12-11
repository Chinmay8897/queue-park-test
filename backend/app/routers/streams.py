"""FastAPI router for live RTSP CCTV streams, WebSocket telemetry, and video streaming."""
import asyncio
import logging
import os
import time
from pathlib import Path
from uuid import uuid4

import cv2
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, StreamingResponse

from app.config import settings
from app.dependencies import require_api_auth, verify_websocket_auth
from app.errors import NotFoundError, ValidationError
from app.schemas.stream import (
    CameraProfileCreate,
    CameraProfileResponse,
    LiveTelemetryPacket,
    StreamSnapshotRequest,
    StreamSnapshotResponse,
    StreamStartRequest,
    StreamStartResponse,
    StreamStopResponse,
    TelemetrySummaryRecord,
)
from app.services.camera_store import camera_store
from app.services.frame_source import (
    LiveRTSPSource,
    RecordedFileSource,
    mask_credentials,
)
from app.services.stream_worker import stream_manager

logger = logging.getLogger("queue_parking_studio.streams")

router = APIRouter(prefix="/api/streams", tags=["streams"])


@router.get(
    "/cameras",
    response_model=list[CameraProfileResponse],
    dependencies=[Depends(require_api_auth)],
)
def list_camera_profiles() -> list[CameraProfileResponse]:
    """List saved camera profiles with masked RTSP references."""
    return [CameraProfileResponse(**item) for item in camera_store.list_camera_profiles()]


@router.post(
    "/cameras",
    response_model=CameraProfileResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_auth)],
)
def create_camera_profile(req: CameraProfileCreate) -> CameraProfileResponse:
    """Save a camera profile with encrypted/masked RTSP URL and auto-resume setting."""
    thresholds = req.thresholds.model_dump() if req.thresholds else {}
    saved = camera_store.save_camera_profile(
        site_name=req.site_name,
        rtsp_url=req.rtsp_url.strip(),
        mode=req.mode,
        detector=req.detector,
        roi_polygon=req.roi_polygon,
        thresholds=thresholds,
        auto_resume=req.auto_resume,
    )
    return CameraProfileResponse(**saved)


@router.delete(
    "/cameras/{profile_id}",
    dependencies=[Depends(require_api_auth)],
)
def delete_camera_profile(profile_id: str) -> dict[str, bool]:
    """Delete a saved camera profile."""
    if not camera_store.delete_camera_profile(profile_id):
        raise NotFoundError(f"Camera profile not found: {profile_id}")
    return {"deleted": True}


@router.get(
    "/telemetry/history",
    response_model=list[TelemetrySummaryRecord],
    dependencies=[Depends(require_api_auth)],
)
def list_telemetry_history(limit: int = 50) -> list[TelemetrySummaryRecord]:
    """List persisted completed telemetry summaries."""
    return [
        TelemetrySummaryRecord(**item)
        for item in camera_store.list_telemetry_summaries(limit=limit)
    ]


@router.post(
    "/snapshot",
    response_model=StreamSnapshotResponse,
    dependencies=[Depends(require_api_auth)],
)
def grab_snapshot(req: StreamSnapshotRequest) -> StreamSnapshotResponse:
    """Grab a single snapshot frame from RTSP stream or local webcam for ROI canvas drawing."""
    url = req.rtsp_url.strip()
    if not url:
        raise ValidationError("rtsp_url cannot be empty")

    masked = mask_credentials(url)
    logger.info("Grabbing snapshot from %s", masked)

    device_id: int | str = int(url) if url.isdigit() else url
    if isinstance(device_id, str):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;2000000"
        cap = cv2.VideoCapture(device_id, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(device_id)

    if not cap.isOpened():
        cap.release()
        raise ValidationError(f"Could not connect to stream: {masked}")

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValidationError(f"Failed to capture frame from stream: {masked}")

    job_id = f"snap_{uuid4().hex[:8]}"
    job_dir = settings.workspace_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    frame0_path = job_dir / "frame_0.jpg"
    cv2.imwrite(str(frame0_path), frame)

    height, width = frame.shape[:2]
    default_roi = [
        [0, 0],
        [width, 0],
        [width, height],
        [0, height],
    ]

    return StreamSnapshotResponse(
        job_id=job_id,
        frame0_url=f"/api/streams/{job_id}/frame0",
        width=width,
        height=height,
        default_roi=default_roi,
    )


@router.post(
    "/start",
    response_model=StreamStartResponse,
    dependencies=[Depends(require_api_auth)],
)
def start_stream(req: StreamStartRequest) -> StreamStartResponse:
    """Start an asynchronous streaming worker from live RTSP or recorded video file."""
    if req.source_type == "rtsp":
        if not req.rtsp_url or not req.rtsp_url.strip():
            raise ValidationError("rtsp_url is required when source_type='rtsp'")
        source = LiveRTSPSource(url=req.rtsp_url.strip())
    elif req.source_type == "file":
        if not req.job_id or not req.job_id.strip():
            raise ValidationError("job_id is required when source_type='file'")

        raw_id = req.job_id.strip()
        job_dir = settings.workspace_dir / raw_id
        video_path: Path | None = None

        if job_dir.is_dir():
            cfr = job_dir / "cfr_video.mp4"
            if cfr.is_file():
                video_path = cfr
            else:
                candidates = (
                    list(job_dir.glob("raw_input.*"))
                    + list(job_dir.glob("raw_video.*"))
                )
                if not candidates:
                    for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
                        found = list(job_dir.glob(f"*{ext}"))
                        if found:
                            candidates = found
                            break
                if candidates:
                    video_path = candidates[0]
        elif Path(raw_id).is_file():
            video_path = Path(raw_id)
        elif (settings.car_parking_src_path / raw_id).is_file():
            video_path = settings.car_parking_src_path / raw_id
        elif (settings.car_parking_src_path / "Assets" / raw_id).is_file():
            video_path = settings.car_parking_src_path / "Assets" / raw_id
        elif raw_id == "carpark" and (settings.car_parking_src_path / "Assets" / "carPark.mp4").is_file():
            video_path = settings.car_parking_src_path / "Assets" / "carPark.mp4"
        elif raw_id == "queue_benchmark" and (settings.queue_analytics_path / "out" / "q_final" / "demo.mp4").is_file():
            video_path = settings.queue_analytics_path / "out" / "q_final" / "demo.mp4"

        if video_path is None or not video_path.is_file():
            raise NotFoundError(f"Video file not found for job_id/path: {raw_id}")

        source = RecordedFileSource(file_path=video_path, target_fps=req.target_fps)
    else:
        raise ValidationError(f"Unsupported source_type: {req.source_type}")

    stream_id = f"stream_{uuid4().hex[:8]}"
    stream_manager.start_stream(stream_id=stream_id, source=source, req=req)

    return StreamStartResponse(
        stream_id=stream_id,
        status="running",
        mjpeg_url=f"/api/streams/{stream_id}/mjpeg",
        telemetry_ws_url=f"/api/streams/{stream_id}/telemetry",
    )


@router.get("/{stream_id}/mjpeg", dependencies=[Depends(require_api_auth)])
async def get_stream_mjpeg(stream_id: str):
    """Stream live annotated video frames using HTTP multipart/x-mixed-replace (MJPEG)."""
    worker = stream_manager.get_stream(stream_id)
    if not worker:
        raise NotFoundError(f"Stream {stream_id} not found")

    async def frame_generator():
        last_frame_bytes = None
        # Allow worker up to 15s to load weights and produce its first frame
        wait_start = time.time()
        while worker.is_running and time.time() - wait_start < 15.0:
            if worker.get_latest_jpeg() is not None:
                break
            await asyncio.sleep(0.05)

        while worker.is_running or worker.get_latest_jpeg() is not None:
            frame_bytes = worker.get_latest_jpeg()
            if frame_bytes is not None and frame_bytes != last_frame_bytes:
                last_frame_bytes = frame_bytes
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            if not worker.is_running:
                break
            await asyncio.sleep(0.03)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.websocket("/{stream_id}/telemetry")
async def stream_telemetry_ws(websocket: WebSocket, stream_id: str):
    """Broadcast real-time 1-second telemetry packets via WebSocket."""
    if not verify_websocket_auth(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    worker = stream_manager.get_stream(stream_id)
    if not worker:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    last_sent_t = -1.0
    try:
        while worker.is_running:
            packet = worker.get_latest_telemetry()
            if packet is not None and packet.t_sec != last_sent_t:
                last_sent_t = packet.t_sec
                await websocket.send_text(packet.model_dump_json())
            await asyncio.sleep(0.5)

        # Emit final telemetry packet on stop
        packet = worker.get_latest_telemetry()
        if packet is not None and packet.t_sec != last_sent_t:
            await websocket.send_text(packet.model_dump_json())
    except (WebSocketDisconnect, ConnectionResetError):
        pass
    except Exception as exc:
        logger.debug("WebSocket error on stream %s: %s", stream_id, exc)
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@router.post(
    "/{stream_id}/stop",
    response_model=StreamStopResponse,
    dependencies=[Depends(require_api_auth)],
)
def stop_stream(stream_id: str) -> StreamStopResponse:
    """Stop active streaming worker, finalize DwellEngine, and flush final outputs."""
    worker = stream_manager.get_stream(stream_id)
    if not worker:
        raise NotFoundError(f"Stream {stream_id} not found")

    worker.stop()

    return StreamStopResponse(
        stream_id=stream_id,
        status="stopped",
        frames_processed=worker.frames_processed,
        total_seconds=round(worker.total_seconds, 2),
        summary=worker.get_summary(),
        events_csv_url=f"/api/streams/{stream_id}/events.csv",
    )


@router.get("/{stream_id}/events.csv", dependencies=[Depends(require_api_auth)])
def download_stream_events_csv(stream_id: str):
    """Download the generated events CSV for a streaming job."""
    csv_path = settings.workspace_dir / stream_id / "events.csv"
    if not csv_path.is_file():
        raise NotFoundError(f"events.csv not found for stream {stream_id}")
    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"stream_{stream_id}_events.csv",
    )


@router.get("/{stream_id}/frame0", dependencies=[Depends(require_api_auth)])
def get_stream_frame0(stream_id: str):
    """Retrieve frame_0.jpg for the snapshot or stream."""
    frame0_path = settings.workspace_dir / stream_id / "frame_0.jpg"
    if not frame0_path.is_file():
        raise NotFoundError(f"frame_0.jpg not found for stream {stream_id}")
    return FileResponse(frame0_path, media_type="image/jpeg")


@router.get(
    "/{stream_id}/status",
    response_model=LiveTelemetryPacket | None,
    dependencies=[Depends(require_api_auth)],
)
def get_stream_status(stream_id: str) -> LiveTelemetryPacket | None:
    """Retrieve the latest telemetry packet without establishing a WebSocket."""
    worker = stream_manager.get_stream(stream_id)
    if not worker:
        raise NotFoundError(f"Stream {stream_id} not found")
    return worker.get_latest_telemetry()
