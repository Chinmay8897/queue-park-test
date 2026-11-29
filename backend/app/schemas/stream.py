"""Pydantic v2 schemas for live RTSP CCTV streams and video streaming."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.job import SummaryMetrics, validate_parking_tracking_fields


class StreamSnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rtsp_url: str = Field(
        ...,
        description="RTSP stream URL (e.g. 'rtsp://camera-ip:554/live') or webcam index (e.g. '0')",
    )


class StreamSnapshotResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    frame0_url: str
    width: int
    height: int
    default_roi: list[list[int]]


class StreamStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: Literal["rtsp", "file"]
    rtsp_url: str | None = None
    job_id: str | None = None
    mode: Literal["queue", "parking_fixed", "parking_dynamic"]
    detector: Literal["classical", "cnn"] | None = "classical"
    roi_polygon: list[list[float]] | None = None
    confirm_sec: float = Field(default=1.0, ge=0.0)
    grace_sec: float = Field(default=2.0, ge=0.0)
    initial_sec: float = Field(default=1.0, ge=0.0)
    link_dist_px: float | None = Field(default=60.0, ge=0.0)
    track_buffer_sec: float = Field(default=2.5, ge=0.0)
    window_sec: float = Field(default=60.0, gt=0.0)
    conf: float = Field(default=0.15, ge=0.0, le=1.0)
    imgsz: Literal[640, 960, 1280] = 960
    confirm_warn_sec: float = 5.0
    confirm_park_sec: float = 15.0
    stationary_only: bool = True
    target_fps: float | None = None

    @model_validator(mode="after")
    def _validate_parking_thresholds(self) -> "StreamStartRequest":
        return validate_parking_tracking_fields(self)


class StreamStartResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_id: str
    status: str = "running"
    mjpeg_url: str
    telemetry_ws_url: str


class LiveTelemetryPacket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_sec: float
    progress_pct: float | None = None
    fps_actual: float
    active_count: int
    avg_active_wait_sec: float
    arrivals_per_min: float | None = None
    departures_per_min: float | None = None
    occupied_spaces: int | None = None
    available_spaces: int | None = None
    occupancy_pct: float | None = None
    completed_total: int
    recent_events: list[dict] = Field(default_factory=list)


class StreamStopResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_id: str
    status: str = "stopped"
    frames_processed: int
    total_seconds: float
    summary: SummaryMetrics
    events_csv_url: str
