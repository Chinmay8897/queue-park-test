"""Pydantic v2 schemas for queue and parking analytics jobs."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
    imgsz: int = Field(default=864, ge=320)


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

