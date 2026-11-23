"""AI Regression Testing suite verifying immutable core contracts and video pipeline encodings."""
import hashlib
import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import settings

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
