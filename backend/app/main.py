"""FastAPI application factory, lifespan management, middleware, and exception handlers."""
import asyncio
import logging
import shutil
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.errors import AppError
from app.logging_config import configure_logging
from app.routers import jobs, streams
from app.schemas.stream import StreamStartRequest
from app.services.camera_store import camera_store
from app.services.frame_source import LiveRTSPSource, mask_credentials
from app.services.stream_worker import stream_manager
from app.services.workspace_cleanup import workspace_cleanup_loop

logger = logging.getLogger("queue_parking_studio")


def _active_workspace_ids() -> set[str]:
    return stream_manager.active_stream_ids() | jobs.get_active_job_ids()


def _auto_resume_saved_cameras() -> None:
    """Resume any saved camera profiles marked with auto_resume=True."""
    try:
        profiles = camera_store.list_auto_resume_profiles()
    except Exception as exc:
        logger.warning("Unable to load auto-resume camera profiles: %s", exc)
        return

    for prof in profiles:
        rtsp_url = camera_store.get_decrypted_rtsp_url(prof["id"])
        if not rtsp_url:
            continue
        try:
            thresholds = prof.get("thresholds") or {}
            req = StreamStartRequest(
                source_type="rtsp",
                rtsp_url=rtsp_url,
                mode=prof["mode"],
                detector=prof.get("detector") or "classical",
                roi_polygon=prof.get("roi_polygon"),
                **thresholds,
            )
            source = LiveRTSPSource(url=rtsp_url, wait_for_first_frame=False)
            stream_id = f"cam_{prof['id']}"
            stream_manager.start_stream(stream_id=stream_id, source=source, req=req)
            logger.info(
                "Auto-resumed camera stream %s (%s)",
                mask_credentials(rtsp_url),
                prof["site_name"],
                extra={"stream_id": stream_id, "mode": prof["mode"]},
            )
        except Exception as exc:
            logger.warning(
                "Failed to auto-resume camera %s: %s",
                prof.get("id"),
                exc,
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup, background cleanup, auto-resume, and SIGTERM shutdown."""
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)
    logger.info("Starting up %s v%s...", settings.app_name, settings.app_version)
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)
    camera_store.init_db()
    _auto_resume_saved_cameras()

    cleanup_task = asyncio.create_task(
        workspace_cleanup_loop(
            workspace_dir=settings.workspace_dir,
            ttl_hours=settings.workspace_ttl_hours,
            interval_sec=settings.workspace_cleanup_interval_sec,
            get_active_ids=_active_workspace_ids,
        )
    )
    try:
        yield
    finally:
        logger.info("Shutting down %s...", settings.app_name)
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task
        stream_manager.shutdown_all()


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    # Configure CORS middleware from environment settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "Range"],
        expose_headers=["Accept-Ranges", "Content-Range", "Content-Length"],
    )

    # Global Exception Handlers returning { "error": { "code", "message" } }
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        msg = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": {"code": "VALIDATION_ERROR", "message": msg}},
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code_map = {
            401: "UNAUTHORIZED",
            404: "NOT_FOUND",
            422: "VALIDATION_ERROR",
            400: "BAD_REQUEST",
            403: "FORBIDDEN",
        }
        code = code_map.get(exc.status_code, "HTTP_ERROR")
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": str(exc.detail)}},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unexpected server error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected internal server error occurred.",
                }
            },
        )

    # Include routers
    app.include_router(jobs.router)
    app.include_router(streams.router)

    @app.get("/health", tags=["health"])
    def health_check():
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
        }

    @app.get("/ready", tags=["health"])
    def readiness_check():
        """Verify ffmpeg, frozen dwell_engine.py, model weights, and CUDA status."""
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        dwell_engine_ok = (settings.queue_analytics_path / "dwell_engine.py").is_file()
        yolo_ok = settings.yolo_model_path.is_file()
        cnn_ok = settings.occupancy_cnn_path.is_file()

        cuda_available = False
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

        checks = {
            "ffmpeg": ffmpeg_ok,
            "dwell_engine": dwell_engine_ok,
            "yolo_weights": yolo_ok,
            "occupancy_cnn_weights": cnn_ok,
            "cuda_available": cuda_available,
        }
        is_ready = ffmpeg_ok and dwell_engine_ok and yolo_ok and cnn_ok
        payload = {
            "status": "ready" if is_ready else "not_ready",
            "checks": checks,
            "device": "cuda" if cuda_available else "cpu",
        }
        return JSONResponse(
            status_code=status.HTTP_200_OK
            if is_ready
            else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )

    return app


app = create_app()
