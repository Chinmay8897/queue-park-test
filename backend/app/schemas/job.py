"""Pydantic v2 schemas for queue and parking analytics jobs."""
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MODE_DEFAULT_GRACE_SEC: dict[str, float] = {
    "queue": 3.0,
    "parking_fixed": 2.0,
    "parking_dynamic": 15.0,
}

MODE_DEFAULT_CONFIRM_SEC: dict[str, float] = {
    "queue": 2.0,
    "parking_fixed": 1.0,
    "parking_dynamic": 1.0,
}


def validate_parking_tracking_fields(req: Any) -> Any:
    """Enforce Phase A parking threshold bounds and mode-specific defaults."""
    if not (
        math.isfinite(req.confirm_warn_sec)
        and math.isfinite(req.confirm_park_sec)
        and 0.0 <= req.confirm_warn_sec < req.confirm_park_sec
    ):
        raise ValueError(
            "confirm_warn_sec must satisfy 0.0 <= confirm_warn_sec < confirm_park_sec"
        )
    if "imgsz" not in req.model_fields_set and req.mode == "parking_dynamic":
        req.imgsz = 1280
    if "grace_sec" not in req.model_fields_set and req.mode in MODE_DEFAULT_GRACE_SEC:
        req.grace_sec = MODE_DEFAULT_GRACE_SEC[req.mode]
    if "confirm_sec" not in req.model_fields_set and req.mode in MODE_DEFAULT_CONFIRM_SEC:
        req.confirm_sec = MODE_DEFAULT_CONFIRM_SEC[req.mode]
    return req


class PresetItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str
    mode: str
    filename: str


class UploadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    filename: str
    width: int
    height: int
    native_fps: float
    duration_sec: float
    default_roi: list[list[int]]
    mode_suggestion: str | None = None


class ProcessRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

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

    @model_validator(mode="after")
    def _validate_parking_thresholds(self) -> "ProcessRequest":
        return validate_parking_tracking_fields(self)


class SummaryMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arrivals: int
    departures: int
    initial_occupants: int
    still_present: int
    n_completed: int
    mean_dwell_completed: float | None = None
    median_dwell_completed: float | None = None
    mean_age_still_present: float | None = None
    frames: int | None = None
    seconds: float | None = None
    bays: int | None = None
    detector: str | None = None
    confirm: float | None = None
    grace: float | None = None


class DwellEventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int | str
    t_arrive: float
    t_depart: float | None = None
    dwell_sec: float | None = None
    initial: bool
    censored: bool


class TimeSeriesRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t: float
    count: int
    arrivals_per_min: float | None = None
    departures_per_min: float | None = None
    cum_arrivals: int | None = None
    cum_departures: int | None = None
    occupancy_pct: float | None = None


class JobResultResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    mode: str
    status: str = "completed"
    summary: SummaryMetrics
    time_series: list[TimeSeriesRecord]
    events: list[DwellEventRecord]
    video_url: str
    events_csv_url: str
    frame0_url: str

