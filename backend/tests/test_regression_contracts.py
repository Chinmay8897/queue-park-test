"""AI Regression Testing suite verifying immutable core contracts and video pipeline encodings."""
import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.config import settings
from app.logging_config import CredentialMaskingFilter, JsonFormatter
from app.schemas.job import ProcessRequest
from app.schemas.stream import StreamStartRequest
from app.services.camera_store import CameraStore
from app.services.stationarity_filter import StationarityFilter
from app.services.workspace_cleanup import cleanup_expired_workspaces

sys.path.insert(0, str(settings.queue_analytics_path.resolve()))
from dwell_engine import DwellEngine  # noqa: E402
from dwell_engine import summary as dwell_summary  # noqa: E402

EXPECTED_DWELL_ENGINE_SHA256 = (
    "045bc14e07ff632b1bed4e6510c6d680f2380cd11f37ece87f8c1aa5cd5432a7"
)


def probe_video_format(path: Path) -> dict:
    """Use ffprobe to inspect video stream codec and pixel format."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert "streams" in data and len(data["streams"]) > 0, "No video stream found"
    return data["streams"][0]


def test_dwell_engine_byte_identical_contract():
    """Verify core/queue-parking-analytics/dwell_engine.py is byte-identical to frozen v3.1."""
    dwell_path = settings.queue_analytics_path / "dwell_engine.py"
    assert dwell_path.is_file(), f"dwell_engine.py not found at {dwell_path}"

    actual_hash = hashlib.sha256(dwell_path.read_bytes()).hexdigest()
    assert (
        actual_hash == EXPECTED_DWELL_ENGINE_SHA256
    ), f"Core contract violated! dwell_engine.py was modified (SHA256: {actual_hash})"

    # Verify all 14 unit tests pass
    test_script = settings.queue_analytics_path / "test_dwell_engine.py"
    res = subprocess.run(["python", str(test_script)], capture_output=True, text=True)
    assert res.returncode == 0
    assert "14 passed" in res.stdout


def test_queue_mode_synthetic_clip_regression(client: TestClient, tmp_path: Path):
    """Regression test: queue mode with a synthetic 5s clip generates valid H.264/yuv420p video and payloads."""
    synthetic_file = tmp_path / "synthetic_queue.mp4"
    # Generate 5-second 640x480 25fps test clip via FFmpeg
    gen_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=5:size=640x480:rate=25",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(synthetic_file),
    ]
    subprocess.run(gen_cmd, capture_output=True, check=True)

    # 1. Upload synthetic clip
    with open(synthetic_file, "rb") as f:
        upload_res = client.post(
            "/api/jobs/upload",
            files={"file": ("synthetic_queue.mp4", f, "video/mp4")},
        )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    job_id = upload_data["job_id"]
    assert upload_data["width"] == 640
    assert upload_data["height"] == 480
    assert upload_data["native_fps"] == 25.0

    # 2. Process with queue mode
    proc_res = client.post(
        f"/api/jobs/{job_id}/process",
        json={
            "mode": "queue",
            "confirm_sec": 1.0,
            "grace_sec": 2.0,
            "initial_sec": 1.0,
            "track_buffer_sec": 1.0,
            "window_sec": 60.0,
        },
    )
    assert proc_res.status_code == 200
    proc_data = proc_res.json()
    assert proc_data["mode"] == "queue"
    assert proc_data["status"] == "completed"

    # 3. Check summary, time_series, and events JSON payloads
    summary = proc_data["summary"]
    assert summary["frames"] == 125  # 5s * 25fps
    assert summary["seconds"] >= 4.9
    assert len(proc_data["time_series"]) > 0
    assert isinstance(proc_data["events"], list)

    # 4. ffprobe verification of demo_web.mp4
    job_dir = settings.workspace_dir / job_id
    demo_web_path = job_dir / "demo_web.mp4"
    assert demo_web_path.is_file()

    video_info = probe_video_format(demo_web_path)
    assert (
        video_info["codec_name"] == "h264"
    ), f"Expected h264 codec, got {video_info['codec_name']}"
    assert (
        video_info["pix_fmt"] == "yuv420p"
    ), f"Expected yuv420p pixel format, got {video_info['pix_fmt']}"

    # Verify series.csv and events.csv on disk
    assert (job_dir / "series.csv").is_file()
    assert (job_dir / "events.csv").is_file()
    assert (job_dir / "summary.json").is_file()


def test_parking_fixed_occupancy_cnn_regression(client: TestClient):
    """Regression test: parking_fixed mode with OccupancyCNN produces H.264/yuv420p video and exact metrics."""
    # 1. Upload carpark preset
    upload_res = client.post("/api/jobs/upload", json={"preset_id": "carpark"})
    assert upload_res.status_code == 201
    job_id = upload_res.json()["job_id"]

    # 2. Process with parking_fixed mode and detector="cnn"
    proc_res = client.post(
        f"/api/jobs/{job_id}/process",
        json={
            "mode": "parking_fixed",
            "detector": "cnn",
            "confirm_sec": 1.0,
            "grace_sec": 2.0,
            "initial_sec": 1.0,
            "window_sec": 60.0,
        },
    )
    assert proc_res.status_code == 200
    proc_data = proc_res.json()
    assert proc_data["mode"] == "parking_fixed"
    assert proc_data["status"] == "completed"

    # 3. Assert verified metrics under OccupancyCNN
    summary = proc_data["summary"]
    assert summary["initial_occupants"] == 57
    assert summary["departures"] == 3
    assert summary["arrivals"] == 0
    assert summary["still_present"] == 54
    assert summary["bays"] == 69
    assert summary["detector"] == "cnn"
    assert summary["frames"] == 679

    # Non-empty time_series and events
    assert len(proc_data["time_series"]) > 0
    assert len(proc_data["events"]) == 57  # 54 still present + 3 departures

    # 4. ffprobe verification of demo_web.mp4
    job_dir = settings.workspace_dir / job_id
    demo_web_path = job_dir / "demo_web.mp4"
    assert demo_web_path.is_file()

    video_info = probe_video_format(demo_web_path)
    assert (
        video_info["codec_name"] == "h264"
    ), f"Expected h264 codec, got {video_info['codec_name']}"
    assert (
        video_info["pix_fmt"] == "yuv420p"
    ), f"Expected yuv420p pixel format, got {video_info['pix_fmt']}"

    # Verify CSV files
    assert (job_dir / "series.csv").is_file()
    assert (job_dir / "events.csv").is_file()


def test_parking_dynamic_bridges_brief_occlusion_bug_r2():
    """BUG-R2 regression: 4s occlusion must not split a parked stay under parking_dynamic defaults."""
    req = ProcessRequest(mode="parking_dynamic")
    stream_req = StreamStartRequest(
        source_type="file", job_id="carpark", mode="parking_dynamic"
    )
    assert req.grace_sec == 15.0
    assert req.confirm_park_sec == 15.0
    assert req.confirm_warn_sec == 5.0
    assert stream_req.grace_sec == req.grace_sec
    assert stream_req.confirm_park_sec == req.confirm_park_sec

    sf = StationarityFilter(
        initial_sec=req.initial_sec,
        confirm_warn_sec=req.confirm_warn_sec,
        confirm_park_sec=req.confirm_park_sec,
        grace_sec=req.grace_sec,
    )
    eng = DwellEngine(
        confirm_sec=req.confirm_park_sec,
        grace_sec=req.grace_sec,
        initial_sec=req.initial_sec,
        link_dist=req.link_dist_px,
    )
    eng.update(0.0, {})

    box = (180.0, 270.0, 260.0, 330.0)  # 80x60 parked vehicle centered at (220, 300)
    fps = 10.0

    # Park continuously from t=2.0s to t=20.0s (stationary confirmed at t=4.0s, parked by t=19.0s)
    for step in range(20, 201):
        t = step / fps
        obs, _ = sf.update(t, {42: box})
        eng.update(t, obs)

    assert 42 in eng.live and eng.live[42]["ok"] is True

    # 4.0s full occlusion (t=20.1s .. 24.0s): no detections
    for step in range(201, 241):
        t = step / fps
        obs, _ = sf.update(t, {})
        eng.update(t, obs)

    # Vehicle reappears stationary from t=24.1s to t=30.0s
    for step in range(241, 301):
        t = step / fps
        obs, _ = sf.update(t, {42: box})
        eng.update(t, obs)

    events = eng.finish()
    s = dwell_summary(events, 30.0)
    assert len(events) == 1, f"4s occlusion split parked stay into {len(events)} events!"
    assert s["arrivals"] == 1
    assert s["departures"] == 0
    assert s["still_present"] == 1


def test_mode_defaults_schema_parity_bug_r3():
    """BUG-R3 regression: omitted grace_sec resolves to mode-specific defaults across both schemas."""
    # Omitted grace_sec / confirm_sec parity across batch & streaming schemas
    for req_cls, extra_kwargs in (
        (ProcessRequest, {}),
        (StreamStartRequest, {"source_type": "file", "job_id": "carpark"}),
    ):
        dyn = req_cls(mode="parking_dynamic", **extra_kwargs)
        assert dyn.grace_sec == 15.0
        assert dyn.imgsz == 1280
        assert dyn.confirm_warn_sec == 5.0
        assert dyn.confirm_park_sec == 15.0

        fixed = req_cls(mode="parking_fixed", **extra_kwargs)
        assert fixed.grace_sec == 2.0
        assert fixed.confirm_sec == 1.0
        assert fixed.imgsz == 960

        queue = req_cls(mode="queue", **extra_kwargs)
        assert queue.grace_sec == 3.0
        assert queue.confirm_sec == 2.0
        assert queue.imgsz == 960

        # Explicit overrides must never be clobbered
        custom = req_cls(
            mode="parking_dynamic", grace_sec=7.5, confirm_sec=4.0, imgsz=960, **extra_kwargs
        )
        assert custom.grace_sec == 7.5
        assert custom.confirm_sec == 4.0
        assert custom.imgsz == 960


def test_workspace_ttl_cleanup_bug_r4(tmp_path: Path):
    """BUG-R4 regression: old job folders deleted; active/recent folders and .gitkeep preserved."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    gitkeep = ws / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")

    now_ts = time.time()
    old_ts = now_ts - (25 * 3600)  # 25 hours ago (> 24h TTL)
    recent_ts = now_ts - (2 * 3600)  # 2 hours ago (< 24h TTL)

    old_dir = ws / "oldjob123456"
    old_dir.mkdir()
    (old_dir / "summary.json").write_text("{}", encoding="utf-8")
    os.utime(old_dir, (old_ts, old_ts))

    recent_dir = ws / "recentjob123"
    recent_dir.mkdir()
    (recent_dir / "summary.json").write_text("{}", encoding="utf-8")
    os.utime(recent_dir, (recent_ts, recent_ts))

    active_old_dir = ws / "stream_active99"
    active_old_dir.mkdir()
    (active_old_dir / "events.csv").write_text("track,t_join\n", encoding="utf-8")
    os.utime(active_old_dir, (old_ts, old_ts))

    removed = cleanup_expired_workspaces(
        workspace_dir=ws,
        ttl_hours=24.0,
        active_ids={"stream_active99"},
        now=now_ts,
    )

    assert removed == ["oldjob123456"]
    assert not old_dir.exists()
    assert recent_dir.is_dir()
    assert active_old_dir.is_dir()
    assert gitkeep.is_file()


def test_auth_enabled_vs_dev_mode_parity_bug_r5(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """BUG-R5 regression: AUTH_ENABLED=True rejects unauthenticated requests with 401 while /health is 200; authorized payloads match dev mode."""
    # 1. Local dev mode (AUTH_ENABLED=False)
    monkeypatch.setattr(settings, "auth_enabled", False)
    monkeypatch.setattr(settings, "api_access_token", "")
    dev_presets_res = client.get("/api/jobs/presets")
    assert dev_presets_res.status_code == 200
    dev_presets = dev_presets_res.json()

    dev_cameras_res = client.get("/api/streams/cameras")
    assert dev_cameras_res.status_code == 200

    # 2. Production mode (AUTH_ENABLED=True) with empty token fails closed
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "api_access_token", "")
    assert client.get("/api/jobs/presets").status_code == 401

    # 3. Production mode with configured token
    token = "super-secret-prod-token-123"
    monkeypatch.setattr(settings, "api_access_token", token)

    # Container probes remain accessible without auth
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    ready_res = client.get("/ready")
    assert ready_res.status_code == 200
    assert ready_res.json()["status"] == "ready"

    # Unauthenticated / invalid token calls rejected with 401
    unauth_jobs = client.get("/api/jobs/presets")
    assert unauth_jobs.status_code == 401
    assert unauth_jobs.json()["error"]["code"] == "UNAUTHORIZED"

    bad_auth = client.get(
        "/api/jobs/presets", headers={"Authorization": "Bearer wrong-token"}
    )
    assert bad_auth.status_code == 401

    unauth_stream = client.post(
        "/api/streams/start",
        json={"source_type": "file", "job_id": "carpark", "mode": "parking_fixed"},
    )
    assert unauth_stream.status_code == 401

    unauth_cams = client.get("/api/streams/cameras")
    assert unauth_cams.status_code == 401

    # WebSocket without token rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/streams/nonexistent_ws/telemetry"):
            pass

    # Authorized Bearer and X-API-Key requests succeed with identical shape/payload to dev mode
    auth_bearer_res = client.get(
        "/api/jobs/presets", headers={"Authorization": f"Bearer {token}"}
    )
    assert auth_bearer_res.status_code == 200
    assert auth_bearer_res.json() == dev_presets

    auth_apikey_res = client.get(
        "/api/jobs/presets", headers={"X-API-Key": token}
    )
    assert auth_apikey_res.status_code == 200
    assert auth_apikey_res.json() == dev_presets

    auth_cams_res = client.get(
        "/api/streams/cameras", headers={"Authorization": f"Bearer {token}"}
    )
    assert auth_cams_res.status_code == 200
    assert auth_cams_res.json() == dev_cameras_res.json()


def test_health_and_ready_endpoints(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Validate /health and /ready schemas without requiring GPU."""
    health_res = client.get("/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["status"] == "ok"

    # Force CUDA unavailable to verify CPU-only readiness returns 200
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ready_res = client.get("/ready")
    assert ready_res.status_code == 200
    ready = ready_res.json()
    assert ready["status"] == "ready"
    assert ready["device"] == "cpu"
    checks = ready["checks"]
    for key in (
        "ffmpeg",
        "dwell_engine",
        "yolo_weights",
        "occupancy_cnn_weights",
        "cuda_available",
    ):
        assert key in checks
        assert isinstance(checks[key], bool)
    assert checks["ffmpeg"] is True
    assert checks["dwell_engine"] is True
    assert checks["cuda_available"] is False

    # Missing ffmpeg causes 503 not_ready
    monkeypatch.setattr(shutil, "which", lambda _bin: None)
    not_ready_res = client.get("/ready")
    assert not_ready_res.status_code == 503
    assert not_ready_res.json()["status"] == "not_ready"
    assert not_ready_res.json()["checks"]["ffmpeg"] is False


def test_camera_store_encryption_masking_and_telemetry_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify SQLite camera_store encrypts RTSP secrets at rest, masks URLs on read, and saves telemetry."""
    monkeypatch.setattr(settings, "camera_encryption_key", "unit-test-encryption-secret")
    db_file = tmp_path / "studio.db"
    store = CameraStore(db_path=db_file)
    store.init_db()

    secret_rtsp = "rtsp://camadmin:MySuperSecret99@10.20.30.40:554/stream1"
    saved = store.save_camera_profile(
        site_name="North Gate Lot",
        rtsp_url=secret_rtsp,
        mode="parking_dynamic",
        detector="classical",
        roi_polygon=[[10.0, 10.0], [300.0, 10.0], [300.0, 300.0]],
        thresholds={"grace_sec": 15.0, "confirm_park_sec": 15.0},
        auto_resume=True,
    )

    assert saved["site_name"] == "North Gate Lot"
    assert saved["auto_resume"] is True
    assert saved["rtsp_url_masked"] == "rtsp://***:***@10.20.30.40:554/stream1"
    assert "MySuperSecret99" not in json.dumps(saved)

    # Inspect raw SQLite storage to confirm plaintext credentials are NOT stored
    with sqlite3.connect(str(db_file)) as conn:
        raw_row = conn.execute(
            "SELECT rtsp_url_encrypted, rtsp_url_masked FROM camera_profiles WHERE id = ?",
            (saved["id"],),
        ).fetchone()
    assert raw_row is not None
    assert "MySuperSecret99" not in raw_row[0]
    assert "MySuperSecret99" not in raw_row[1]

    # Auto-resume decryption works internally
    assert store.get_decrypted_rtsp_url(saved["id"]) == secret_rtsp
    assert len(store.list_auto_resume_profiles()) == 1

    store.save_telemetry_summary(
        run_id="stream_test01",
        run_type="stream",
        mode="parking_dynamic",
        frames_processed=250,
        total_seconds=10.0,
        summary={"arrivals": 2, "departures": 0, "still_present": 2},
        camera_id=saved["id"],
        site_name="North Gate Lot",
    )
    history = store.list_telemetry_summaries()
    assert len(history) == 1
    assert history[0]["run_id"] == "stream_test01"
    assert history[0]["summary"]["arrivals"] == 2


def test_structured_json_logging_masks_rtsp_credentials():
    """Verify structured JSON logs include stream_id, p95_ms, reconnect_count and mask RTSP credentials."""
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.addFilter(CredentialMaskingFilter())
    handler.setFormatter(JsonFormatter())

    test_logger = logging.getLogger("queue_parking_studio.test_json")
    test_logger.propagate = False
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)

    try:
        test_logger.info(
            "Stream heartbeat for rtsp://operator:TopSecretPass!@192.168.10.5:554/ch1",
            extra={
                "stream_id": "stream_abc123",
                "p95_ms": 18.42,
                "reconnect_count": 2,
            },
        )
    finally:
        test_logger.removeHandler(handler)

    line = buf.getvalue().strip()
    parsed = json.loads(line)
    assert parsed["stream_id"] == "stream_abc123"
    assert parsed["p95_ms"] == 18.42
    assert parsed["reconnect_count"] == 2
    assert "TopSecretPass!" not in line
    assert "rtsp://***:***@192.168.10.5:554/ch1" in parsed["message"]
