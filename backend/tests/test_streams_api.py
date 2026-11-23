"""Unit and API tests for live RTSP streaming and long video streaming."""
import time

from fastapi.testclient import TestClient

from app.config import settings
from app.services.frame_source import mask_credentials
from app.services.stream_worker import stream_manager


def test_mask_credentials():
    """Verify that credentials in RTSP, HTTP, and plain URLs are securely masked."""
    # User and password
    assert (
        mask_credentials("rtsp://admin:secret123@192.168.1.100:554/ch0")
        == "rtsp://***:***@192.168.1.100:554/ch0"
    )
    assert (
        mask_credentials("http://user:pass@camera.local:8080/stream")
        == "http://***:***@camera.local:8080/stream"
    )
    # User without password
    assert (
        mask_credentials("rtsp://admin@192.168.1.100:554/live")
        == "rtsp://***@192.168.1.100:554/live"
    )
    # Plain URL without credentials
    assert (
        mask_credentials("rtsp://192.168.1.100:554/live")
        == "rtsp://192.168.1.100:554/live"
    )
    # Webcam integer string or file path
    assert mask_credentials("0") == "0"
    assert mask_credentials("C:/videos/test.mp4") == "C:/videos/test.mp4"


def test_snapshot_credentials_masked_in_errors(client: TestClient):
    """Verify that snapshot endpoint does not leak credentials in error responses."""
    secret_url = "rtsp://superadmin:supersecret999@127.0.0.1:9999/live"
    res = client.post("/api/streams/snapshot", json={"rtsp_url": secret_url})
    assert res.status_code == 422
    data = res.json()
    assert "error" in data
    assert "supersecret999" not in str(data)
    assert "***:***@" in data["error"]["message"]


def test_recorded_file_source_carpark_parity(client: TestClient):
    """Mathematical parity verification: RecordedFileSource streaming on carPark.mp4

    must produce the exact frozen benchmark numbers (57 initial, 3 departures, 0 arrivals, 54 still present).
    """
    carpark_path = settings.car_parking_src_path / "Assets" / "carPark.mp4"
    assert carpark_path.is_file(), f"carPark.mp4 not found at {carpark_path}"

    start_res = client.post(
        "/api/streams/start",
        json={
            "source_type": "file",
            "job_id": str(carpark_path),
            "mode": "parking_fixed",
            "detector": "cnn",
            "confirm_sec": 1.0,
            "grace_sec": 2.0,
            "initial_sec": 1.0,
            "window_sec": 60.0,
        },
    )
    assert start_res.status_code == 200
    start_data = start_res.json()
    stream_id = start_data["stream_id"]
    assert start_data["status"] == "running"
    assert start_data["mjpeg_url"] == f"/api/streams/{stream_id}/mjpeg"
    assert start_data["telemetry_ws_url"] == f"/api/streams/{stream_id}/telemetry"

    worker = stream_manager.get_stream(stream_id)
    assert worker is not None

    # Wait for the worker to finish processing the recorded file
    timeout = 200.0
    start_time = time.time()
    while worker.is_running and time.time() - start_time < timeout:
        time.sleep(0.2)

    assert not worker.is_running, "Worker timed out before finishing carPark.mp4"

    # Stop stream to collect final summary
    stop_res = client.post(f"/api/streams/{stream_id}/stop")
    assert stop_res.status_code == 200
    stop_data = stop_res.json()
    assert stop_data["status"] == "stopped"

    summary = stop_data["summary"]
    # Verify exact mathematical parity with batch mode and Colab benchmark
    assert summary["initial_occupants"] == 57
    assert summary["departures"] == 3
    assert summary["arrivals"] == 0
    assert summary["still_present"] == 54
    assert summary["bays"] == 69
    assert summary["detector"] == "cnn"
    assert summary["frames"] == 679

    # Verify events.csv was flushed to disk and contains all 57 events
    csv_res = client.get(f"/api/streams/{stream_id}/events.csv")
    assert csv_res.status_code == 200
    csv_lines = csv_res.text.strip().split("\n")
    # 1 header + 57 event rows = 58 lines
    assert len(csv_lines) == 58


def test_mjpeg_stream_delivery(client: TestClient):
    """Verify that GET /{stream_id}/mjpeg yields valid multipart JPEG chunks."""
    carpark_path = settings.car_parking_src_path / "Assets" / "carPark.mp4"
    start_res = client.post(
        "/api/streams/start",
        json={
            "source_type": "file",
            "job_id": str(carpark_path),
            "mode": "parking_fixed",
            "detector": "classical",
            "confirm_sec": 1.0,
            "grace_sec": 2.0,
            "initial_sec": 1.0,
        },
    )
    assert start_res.status_code == 200
    stream_id = start_res.json()["stream_id"]

    try:
        # Connect to MJPEG stream
        with client.stream("GET", f"/api/streams/{stream_id}/mjpeg") as response:
            assert response.status_code == 200
            assert "multipart/x-mixed-replace; boundary=frame" in response.headers.get(
                "content-type", ""
            )

            # Read first chunk
            chunk = b""
            for part in response.iter_bytes():
                chunk += part
                if b"\xff\xd8" in chunk and b"\xff\xd9" in chunk:
                    break

            # Verify SOI (Start of Image) and EOI (End of Image) markers in chunk
            assert b"--frame" in chunk
            assert b"Content-Type: image/jpeg" in chunk
            assert b"\xff\xd8" in chunk  # JPEG Start of Image
            assert b"\xff\xd9" in chunk  # JPEG End of Image
    finally:
        client.post(f"/api/streams/{stream_id}/stop")


def test_stream_lifecycle_and_error_handling(client: TestClient):
    """Test start, status, stop, and standard error handling on invalid streams."""
    # 1. 404 on nonexistent stream
    bad_res = client.get("/api/streams/nonexistent_stream_123/status")
    assert bad_res.status_code == 404
    assert bad_res.json()["error"]["code"] == "NOT_FOUND"

    # 2. Validation error on missing source params
    bad_start = client.post(
        "/api/streams/start",
        json={
            "source_type": "rtsp",
            "mode": "queue",
        },
    )
    assert bad_start.status_code == 422
    assert bad_start.json()["error"]["code"] == "VALIDATION_ERROR"

    # 3. Clean shutdown_all invocation
    stream_manager.shutdown_all()


def test_uploaded_file_stream_live_starts_successfully(client: TestClient):
    """Regression test: uploading a video file produces raw_input.* in workspace;

    Stream Live (/api/streams/start with source_type='file' and job_id) must successfully locate
    the raw input file and start the stream without throwing 404 Not Found.
    """
    carpark_path = settings.car_parking_src_path / "Assets" / "carPark.mp4"
    assert carpark_path.is_file()

    # 1. Simulate user uploading video file
    with open(carpark_path, "rb") as f:
        upload_res = client.post(
            "/api/jobs/upload",
            files={"file": ("my_custom_upload.mp4", f, "video/mp4")},
        )
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    job_id = upload_data["job_id"]
    assert job_id is not None

    # 2. User selects 'Stream Live' and clicks 'Start Live Stream & Analytics'
    start_res = client.post(
        "/api/streams/start",
        json={
            "source_type": "file",
            "job_id": job_id,
            "mode": "parking_fixed",
            "detector": "classical",
            "confirm_sec": 1.0,
            "grace_sec": 2.0,
            "initial_sec": 1.0,
            "window_sec": 60.0,
        },
    )
    # Must NOT return 404!
    assert start_res.status_code == 200, f"Expected 200, got {start_res.status_code}: {start_res.text}"
    start_data = start_res.json()
    stream_id = start_data["stream_id"]
    assert start_data["status"] == "running"
    assert f"/api/streams/{stream_id}/mjpeg" in start_data["mjpeg_url"]

    # 3. Allow brief initial execution then cleanly stop stream
    time.sleep(0.5)
    stop_res = client.post(f"/api/streams/{stream_id}/stop")
    assert stop_res.status_code == 200

