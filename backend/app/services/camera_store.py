"""Lightweight SQLite persistence for camera profiles (encrypted/masked RTSP) and telemetry summaries."""
import base64
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from app.config import settings
from app.services.frame_source import mask_credentials


class CameraStore:
    """Thread-safe SQLite store for camera configurations and completed telemetry summaries."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._explicit_db_path = db_path
        self._lock = threading.Lock()
        self._initialized_paths: set[Path] = set()

    @property
    def db_path(self) -> Path:
        if self._explicit_db_path is not None:
            return self._explicit_db_path
        return settings.resolved_db_path

    def _get_fernet(self) -> Fernet:
        """Derive a Fernet cipher key from configured secret or local key file."""
        secret = settings.camera_encryption_key or settings.api_access_token
        if secret:
            digest = hashlib.sha256(secret.encode("utf-8")).digest()
            return Fernet(base64.urlsafe_b64encode(digest))

        key_file = self.db_path.parent / ".studio_key"
        key_file.parent.mkdir(parents=True, exist_ok=True)
        if key_file.is_file():
            raw_key = key_file.read_bytes().strip()
        else:
            raw_key = Fernet.generate_key()
            key_file.write_bytes(raw_key)
            try:
                os.chmod(key_file, 0o600)
            except OSError:
                pass
        return Fernet(raw_key)

    def _encrypt_url(self, rtsp_url: str) -> str:
        return self._get_fernet().encrypt(rtsp_url.encode("utf-8")).decode("ascii")

    def _decrypt_url(self, token: str) -> str | None:
        try:
            return self._get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError):
            return None

    def _connect(self) -> sqlite3.Connection:
        path = self.db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create SQLite schema if it does not already exist."""
        with self._lock:
            self._init_db_locked()

    def _init_db_locked(self) -> None:
        path = self.db_path
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS camera_profiles (
                    id TEXT PRIMARY KEY,
                    site_name TEXT NOT NULL,
                    rtsp_url_encrypted TEXT NOT NULL,
                    rtsp_url_masked TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    detector TEXT,
                    roi_polygon_json TEXT,
                    thresholds_json TEXT NOT NULL,
                    auto_resume INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL UNIQUE,
                    run_type TEXT NOT NULL,
                    camera_id TEXT,
                    site_name TEXT,
                    mode TEXT NOT NULL,
                    frames_processed INTEGER NOT NULL DEFAULT 0,
                    total_seconds REAL NOT NULL DEFAULT 0.0,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
        self._initialized_paths.add(path)

    def _ensure_ready(self) -> None:
        if self.db_path not in self._initialized_paths:
            self._init_db_locked()

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> dict[str, Any]:
        roi_raw = row["roi_polygon_json"]
        thresholds_raw = row["thresholds_json"]
        return {
            "id": row["id"],
            "site_name": row["site_name"],
            "rtsp_url_masked": row["rtsp_url_masked"],
            "mode": row["mode"],
            "detector": row["detector"],
            "roi_polygon": json.loads(roi_raw) if roi_raw else None,
            "thresholds": json.loads(thresholds_raw) if thresholds_raw else {},
            "auto_resume": bool(row["auto_resume"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def save_camera_profile(
        self,
        *,
        site_name: str,
        rtsp_url: str,
        mode: str,
        detector: str | None = "classical",
        roi_polygon: list[list[float]] | None = None,
        thresholds: dict[str, Any] | None = None,
        auto_resume: bool = False,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update a camera profile with encrypted & masked RTSP reference."""
        pid = profile_id or f"cam_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now(UTC).isoformat()
        encrypted = self._encrypt_url(rtsp_url)
        masked = mask_credentials(rtsp_url)
        roi_json = json.dumps(roi_polygon) if roi_polygon is not None else None
        thresh_json = json.dumps(thresholds or {})

        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT created_at FROM camera_profiles WHERE id = ?",
                    (pid,),
                ).fetchone()
                created_at = existing["created_at"] if existing else now_iso
                conn.execute(
                    """
                    INSERT INTO camera_profiles (
                        id, site_name, rtsp_url_encrypted, rtsp_url_masked,
                        mode, detector, roi_polygon_json, thresholds_json,
                        auto_resume, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        site_name = excluded.site_name,
                        rtsp_url_encrypted = excluded.rtsp_url_encrypted,
                        rtsp_url_masked = excluded.rtsp_url_masked,
                        mode = excluded.mode,
                        detector = excluded.detector,
                        roi_polygon_json = excluded.roi_polygon_json,
                        thresholds_json = excluded.thresholds_json,
                        auto_resume = excluded.auto_resume,
                        updated_at = excluded.updated_at
                    """,
                    (
                        pid,
                        site_name,
                        encrypted,
                        masked,
                        mode,
                        detector,
                        roi_json,
                        thresh_json,
                        int(bool(auto_resume)),
                        created_at,
                        now_iso,
                    ),
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM camera_profiles WHERE id = ?",
                    (pid,),
                ).fetchone()
                assert row is not None
                return self._row_to_profile(row)

    def get_camera_profile(self, profile_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM camera_profiles WHERE id = ?",
                    (profile_id,),
                ).fetchone()
                return self._row_to_profile(row) if row else None

    def list_camera_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM camera_profiles ORDER BY updated_at DESC, id ASC"
                ).fetchall()
                return [self._row_to_profile(r) for r in rows]

    def list_auto_resume_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM camera_profiles WHERE auto_resume = 1 ORDER BY updated_at DESC"
                ).fetchall()
                return [self._row_to_profile(r) for r in rows]

    def get_decrypted_rtsp_url(self, profile_id: str) -> str | None:
        """Internal-only decryption helper for auto-resuming streams."""
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT rtsp_url_encrypted FROM camera_profiles WHERE id = ?",
                    (profile_id,),
                ).fetchone()
                if not row:
                    return None
                return self._decrypt_url(row["rtsp_url_encrypted"])

    def delete_camera_profile(self, profile_id: str) -> bool:
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM camera_profiles WHERE id = ?",
                    (profile_id,),
                )
                conn.commit()
                return cur.rowcount > 0

    def save_telemetry_summary(
        self,
        *,
        run_id: str,
        run_type: str,
        mode: str,
        frames_processed: int,
        total_seconds: float,
        summary: dict[str, Any],
        camera_id: str | None = None,
        site_name: str | None = None,
    ) -> None:
        """Persist a completed batch or stream telemetry summary."""
        now_iso = datetime.now(UTC).isoformat()
        summary_json = json.dumps(summary)
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO telemetry_summaries (
                        run_id, run_type, camera_id, site_name, mode,
                        frames_processed, total_seconds, summary_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        frames_processed = excluded.frames_processed,
                        total_seconds = excluded.total_seconds,
                        summary_json = excluded.summary_json
                    """,
                    (
                        run_id,
                        run_type,
                        camera_id,
                        site_name,
                        mode,
                        int(frames_processed),
                        float(total_seconds),
                        summary_json,
                        now_iso,
                    ),
                )
                conn.commit()

    def list_telemetry_summaries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_ready()
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM telemetry_summaries ORDER BY id DESC LIMIT ?",
                    (max(1, limit),),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "run_id": r["run_id"],
                        "run_type": r["run_type"],
                        "camera_id": r["camera_id"],
                        "site_name": r["site_name"],
                        "mode": r["mode"],
                        "frames_processed": r["frames_processed"],
                        "total_seconds": r["total_seconds"],
                        "summary": json.loads(r["summary_json"]),
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ]


camera_store = CameraStore()
