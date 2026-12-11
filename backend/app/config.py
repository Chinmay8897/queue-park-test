import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Queue & Parking Analytics Studio API"
    app_version: str = "1.0.0"
    debug: bool = False
    port: int = 8000

    # Project root is two levels up from backend/app/
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )

    @property
    def queue_analytics_path(self) -> Path:
        return self.project_root / "core" / "queue-parking-analytics"

    @property
    def car_parking_repo_path(self) -> Path:
        return self.project_root / "core" / "Car_Parking_Space_Detection"

    @property
    def car_parking_src_path(self) -> Path:
        return self.car_parking_repo_path / "Source Code"

    @property
    def yolo_model_path(self) -> Path:
        return self.get_yolo_model_path()

    def get_yolo_model_path(self, imgsz: int | None = None) -> Path:
        """Select TensorRT FP16 engine for 1280px when enabled/available, else yolo11m.pt."""
        if self.yolo_model_override:
            override = Path(self.yolo_model_override)
            if override.is_file():
                if (
                    override == self.tensorrt_engine_path
                    and imgsz is not None
                    and imgsz != 1280
                ):
                    return self.queue_analytics_path / "yolo11m.pt"
                return override
        if self.enable_tensorrt and self.tensorrt_engine_path.is_file():
            if imgsz is None or imgsz == 1280:
                try:
                    import torch

                    if torch.cuda.is_available():
                        return self.tensorrt_engine_path
                except Exception:
                    pass
        return self.queue_analytics_path / "yolo11m.pt"

    @property
    def occupancy_cnn_path(self) -> Path:
        return self.queue_analytics_path / "occupancy_cnn.pt"

    @property
    def workspace_dir(self) -> Path:
        path = self.project_root / "backend" / "workspace"
        path.mkdir(parents=True, exist_ok=True)
        return path

    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )
    auth_enabled: bool = False
    api_access_token: str = ""
    camera_encryption_key: str = ""
    enable_tensorrt: bool = False
    yolo_model_override: str = Field(default="", validation_alias="YOLO_MODEL_PATH")
    tensorrt_engine_path: Path = Field(
        default=Path("/app/models/yolo11m_1280_fp16.engine")
    )
    max_upload_mb: int = Field(default=500, ge=1)
    workspace_ttl_hours: float = Field(default=24.0, ge=0.0)
    workspace_cleanup_interval_sec: int = Field(default=900, ge=10)
    db_path: Path = Field(default=Path("backend/data/studio.db"))
    log_format: str = "json"
    log_level: str = "INFO"
    allowed_extensions: set[str] = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _parse_allowed_origins(cls, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [part.strip() for part in raw.split(",") if part.strip()]
        raise ValueError("ALLOWED_ORIGINS must be a list or comma-separated string")

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_db_path(self) -> Path:
        return (
            self.db_path
            if self.db_path.is_absolute()
            else (self.project_root / self.db_path)
        )


settings = Settings()

