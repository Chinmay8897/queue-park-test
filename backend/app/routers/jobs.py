"""FastAPI router for job management, presets, uploads, inference, and assets."""
import logging
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.config import settings
from app.dependencies import require_api_auth
from app.errors import NotFoundError, ValidationError
from app.schemas.job import (
    JobResultResponse,
    PresetItem,
    ProcessRequest,
    UploadResponse,
)
from app.services.camera_store import camera_store
from app.services.inference_service import InferenceService
from app.services.video_normalizer import extract_frame0_and_meta, normalize_to_cfr

logger = logging.getLogger("queue_parking_studio.jobs")

router = APIRouter(
    prefix="/api/jobs",
    tags=["jobs"],
    dependencies=[Depends(require_api_auth)],
)

_active_jobs_lock = threading.Lock()
_active_job_ids: set[str] = set()


def get_active_job_ids() -> set[str]:
    with _active_jobs_lock:
        return set(_active_job_ids)


def _validate_job_id(job_id: str) -> Path:
    """Validate job_id format and ensure no path traversal outside workspace."""
    if not job_id or not job_id.isalnum():
        raise ValidationError("Invalid job_id: must be alphanumeric")

    base_dir = settings.workspace_dir.resolve()
    job_dir = (base_dir / job_id).resolve()

    try:
        job_dir.relative_to(base_dir)
    except ValueError:
        raise ValidationError("Invalid job_id: path traversal detected") from None

    return job_dir


@router.get("/presets", response_model=list[PresetItem])
def get_presets() -> list[PresetItem]:
    """List available benchmark preset videos."""
    presets = []

    carpark_path = settings.car_parking_src_path / "Assets" / "carPark.mp4"
    if carpark_path.is_file():
        presets.append(
            PresetItem(
                id="carpark",
                name="Overhead 69-Bay Lot (carPark.mp4)",
                description="Fixed 69-bay overhead parking lot benchmark video",
                mode="parking_fixed",
                filename="carPark.mp4",
            )
        )

    queue_path = settings.queue_analytics_path / "out" / "q_final" / "demo.mp4"
    if queue_path.is_file():
        presets.append(
            PresetItem(
                id="queue_benchmark",
                name="Pedestrian Queue Benchmark (demo.mp4)",
                description="Pedestrian queue wait-time benchmark video",
                mode="queue",
                filename="demo.mp4",
            )
        )

    return presets


@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    response_model=UploadResponse,
)
async def upload_job(request: Request) -> UploadResponse:
    """Handle multipart file uploads or 1-click preset selections."""
    content_type = request.headers.get("content-type", "")
    preset_id: str | None = None
    upload_file: UploadFile | None = None

    if "application/json" in content_type:
        try:
            body = await request.json()
            preset_id = body.get("preset_id")
        except Exception:
            raise ValidationError("Malformed JSON payload in upload request") from None
    elif "multipart/form-data" in content_type:
        form = await request.form()
        file_field = form.get("file")
        if hasattr(file_field, "filename") and file_field.filename:
            upload_file = file_field
        elif form.get("preset_id"):
            preset_id = str(form.get("preset_id"))
    else:
        preset_id = request.query_params.get("preset_id")

    # Generate job ID and directory
    job_id = uuid.uuid4().hex[:12]
    job_dir = settings.workspace_dir / job_id
    with _active_jobs_lock:
        _active_job_ids.add(job_id)
    try:
        job_dir.mkdir(parents=True, exist_ok=True)

        mode_suggestion = "queue"
        input_filename = "raw_input.mp4"
        raw_input_path = job_dir / input_filename

        if preset_id:
            if preset_id == "carpark":
                src = settings.car_parking_src_path / "Assets" / "carPark.mp4"
                mode_suggestion = "parking_fixed"
                input_filename = "carPark.mp4"
            elif preset_id == "queue_benchmark":
                src = settings.queue_analytics_path / "out" / "q_final" / "demo.mp4"
                mode_suggestion = "queue"
                input_filename = "demo.mp4"
            else:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise NotFoundError(f"Unknown preset_id: {preset_id}")

            if not src.is_file():
                shutil.rmtree(job_dir, ignore_errors=True)
                raise NotFoundError(f"Preset source video not found at {src}")

            raw_input_path = job_dir / f"raw_input{src.suffix.lower()}"
            shutil.copy2(src, raw_input_path)

        elif upload_file:
            orig_name = Path(upload_file.filename or "upload.mp4").name
            ext = Path(orig_name).suffix.lower()

            if ext not in settings.allowed_extensions:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise ValidationError(
                    f"Invalid file extension '{ext}'. Allowed extensions: {sorted(settings.allowed_extensions)}"
                )

            input_filename = orig_name
            raw_input_path = job_dir / f"raw_input{ext}"

            # Write file with configured upload limit check
            size = 0
            with open(raw_input_path, "wb") as f_out:
                while chunk := await upload_file.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_size_bytes:
                        shutil.rmtree(job_dir, ignore_errors=True)
                        raise ValidationError(
                            f"File size exceeds {settings.max_upload_mb} MB upload limit"
                        )
                    f_out.write(chunk)

        else:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise ValidationError(
                "Upload request must contain a file upload or a valid preset_id"
            )

        # Extract frame 0 and metadata
        frame0_path = job_dir / "frame_0.jpg"
        try:
            meta = extract_frame0_and_meta(raw_input_path, frame0_path)
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise exc
    finally:
        with _active_jobs_lock:
            _active_job_ids.discard(job_id)

    w, h = meta["width"], meta["height"]
    default_roi = [
        [0, 0],
        [w, 0],
        [w, h],
        [0, h],
    ]

    return UploadResponse(
        job_id=job_id,
        filename=input_filename,
        width=w,
        height=h,
        native_fps=meta["native_fps"],
        duration_sec=meta["duration_sec"],
        default_roi=default_roi,
        mode_suggestion=mode_suggestion,
    )


@router.post("/{job_id}/process", response_model=JobResultResponse)
def process_job(job_id: str, req: ProcessRequest) -> JobResultResponse:
    """Run CFR normalization and ML computer-vision pipeline on uploaded job video."""
    job_dir = _validate_job_id(job_id)
    if not job_dir.is_dir():
        raise NotFoundError(f"Job not found: {job_id}")

    # Locate raw input file
    raw_files = list(job_dir.glob("raw_input.*"))
    if not raw_files:
        raise NotFoundError(f"Raw video not found for job: {job_id}")
    raw_input_path = raw_files[0]

    # Enforce CFR normalization target fps
    # 24 fps for overhead fixed-bay parking, 25 fps for queue / dynamic vehicle tracking
    target_fps = 24 if req.mode == "parking_fixed" else 25
    input_cfr_path = job_dir / "input_cfr.mp4"

    with _active_jobs_lock:
        _active_job_ids.add(job_id)
    try:
        normalize_to_cfr(
            raw_video_path=raw_input_path,
            output_cfr_path=input_cfr_path,
            target_fps=target_fps,
        )

        # Run inference and dwell engine
        result = InferenceService.run_inference(
            job_dir=job_dir,
            input_cfr_path=input_cfr_path,
            req=req,
        )
    finally:
        with _active_jobs_lock:
            _active_job_ids.discard(job_id)

    try:
        camera_store.save_telemetry_summary(
            run_id=job_id,
            run_type="batch",
            mode=req.mode,
            frames_processed=result.summary.frames or 0,
            total_seconds=result.summary.seconds or 0.0,
            summary=result.summary.model_dump(),
        )
    except Exception as exc:
        logger.warning(
            "Failed to persist batch telemetry summary: %s",
            exc,
            extra={"job_id": job_id},
        )

    return result


@router.get("/{job_id}/frame0")
def get_frame0(job_id: str) -> FileResponse:
    """Stream extracted frame_0.jpg for ROI canvas calibration."""
    job_dir = _validate_job_id(job_id)
    frame0_path = job_dir / "frame_0.jpg"
    if not frame0_path.is_file():
        raise NotFoundError(f"frame_0.jpg not found for job: {job_id}")

    return FileResponse(frame0_path, media_type="image/jpeg")


@router.get("/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    """Stream browser-compatible H.264 demo_web.mp4 with HTTP Range support."""
    job_dir = _validate_job_id(job_id)
    video_path = job_dir / "demo_web.mp4"
    if not video_path.is_file():
        raise NotFoundError(f"Processed video not found for job: {job_id}")

    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename="demo_web.mp4",
    )


@router.get("/{job_id}/events.csv")
def get_events_csv(job_id: str) -> FileResponse:
    """Download exportable dwell events CSV file."""
    job_dir = _validate_job_id(job_id)
    csv_path = job_dir / "events.csv"
    if not csv_path.is_file():
        raise NotFoundError(f"events.csv not found for job: {job_id}")

    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename="events.csv",
    )
