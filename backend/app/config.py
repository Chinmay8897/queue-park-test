from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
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
        return self.queue_analytics_path / "yolo11m.pt"

    @property
    def occupancy_cnn_path(self) -> Path:
        return self.queue_analytics_path / "occupancy_cnn.pt"

    @property
    def workspace_dir(self) -> Path:
        path = self.project_root / "backend" / "workspace"
        path.mkdir(parents=True, exist_ok=True)
        return path

    allowed_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    max_upload_size_bytes: int = 500 * 1024 * 1024  # 500 MB
    allowed_extensions: set[str] = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


settings = Settings()

