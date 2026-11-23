"""Comprehensive integration tests for Jobs API using pytest and httpx."""
import io

from fastapi.testclient import TestClient


def test_get_presets(client: TestClient):
    """Verify preset loading endpoint returns bundled benchmark presets."""
    response = client.get("/api/jobs/presets")
    assert response.status_code == 200
    presets = response.json()
    assert isinstance(presets, list)
    preset_ids = [p["id"] for p in presets]
    assert "carpark" in preset_ids
    carpark = next(p for p in presets if p["id"] == "carpark")
    assert carpark["mode"] == "parking_fixed"
    assert carpark["filename"] == "carPark.mp4"


def test_invalid_extension_rejected(client: TestClient):
    """Verify uploads with unauthorized file extensions are rejected with 422 VALIDATION_ERROR."""
    files = {
        "file": (
            "malicious.exe",
            io.BytesIO(b"MZfakeexecutablecontent"),
            "application/octet-stream",
        )
    }
    response = client.post("/api/jobs/upload", files=files)
    assert response.status_code == 422
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == "VALIDATION_ERROR"
    assert "Invalid file extension" in data["error"]["message"]


def test_invalid_text_extension_rejected(client: TestClient):
    """Verify .txt files are rejected."""
    files = {"file": ("notes.txt", io.BytesIO(b"just text"), "text/plain")}
    response = client.post("/api/jobs/upload", files=files)
    assert response.status_code == 422
    data = response.json()
    assert data["error"]["code"] == "VALIDATION_ERROR"


def test_path_traversal_prevention(client: TestClient):
    """Verify non-alphanumeric and directory-traversal job_ids are blocked."""
    bad_job_ids = [
        "..",
        "../etc",
        "..%2F..%2Fwindows",
        "job/../../secrets",
        "job;rm -rf",
        "invalid-id!",
    ]
    for bad_id in bad_job_ids:
        response = client.get(f"/api/jobs/{bad_id}/frame0")
        assert response.status_code in (404, 422)
        data = response.json()
        assert "error" in data


def test_unknown_preset_rejected(client: TestClient):
    """Verify requesting a non-existent preset returns 404 NOT_FOUND."""
    response = client.post(
        "/api/jobs/upload", json={"preset_id": "nonexistent_preset"}
    )
    assert response.status_code == 404
    data = response.json()
    assert data["error"]["code"] == "NOT_FOUND"


def test_unknown_job_id_returns_404(client: TestClient):
    """Verify querying an unknown alphanumeric job_id returns 404 NOT_FOUND."""
    response = client.get("/api/jobs/nonexistentjob123/frame0")
    assert response.status_code == 404
    data = response.json()
    assert data["error"]["code"] == "NOT_FOUND"


def test_end_to_end_carpark_processing(client: TestClient):
    """End-to-end integration test of carPark.mp4:

    1. POST /api/jobs/upload with preset 'carpark'
    2. GET /api/jobs/{job_id}/frame0 (verify 200 and image/jpeg)
    3. POST /api/jobs/{job_id}/process with mode 'parking_fixed' and detector 'classical'
    4. Assert summary metrics: initial_occupants == 57, departures == 3, arrivals == 0, still_present == 54
    5. GET /api/jobs/{job_id}/video (verify HTTP 200 and HTTP Range 206)
    6. GET /api/jobs/{job_id}/events.csv (verify 200 and text/csv)
    """
    # 1. Upload carpark preset
    upload_res = client.post("/api/jobs/upload", json={"preset_id": "carpark"})
    assert upload_res.status_code == 201
    upload_data = upload_res.json()
    job_id = upload_data["job_id"]
    assert upload_data["filename"] == "carPark.mp4"
    assert upload_data["width"] > 0
    assert upload_data["height"] > 0
    assert upload_data["native_fps"] > 0
    assert upload_data["mode_suggestion"] == "parking_fixed"

    # 2. Check frame_0.jpg
    frame0_res = client.get(f"/api/jobs/{job_id}/frame0")
    assert frame0_res.status_code == 200
    assert frame0_res.headers["content-type"].startswith("image/jpeg")
    assert len(frame0_res.content) > 1000

    # 3. Process video with parking_fixed classical detector
    process_payload = {
        "mode": "parking_fixed",
        "detector": "classical",
        "confirm_sec": 1.0,
        "grace_sec": 2.0,
        "initial_sec": 1.0,
        "window_sec": 60.0,
    }
    proc_res = client.post(f"/api/jobs/{job_id}/process", json=process_payload)
    assert proc_res.status_code == 200
    proc_data = proc_res.json()

    assert proc_data["job_id"] == job_id
    assert proc_data["mode"] == "parking_fixed"
    assert proc_data["status"] == "completed"

    # 4. Verify exact frozen Colab metrics for carPark.mp4
    summary = proc_data["summary"]
    assert summary["initial_occupants"] == 57
    assert summary["departures"] == 3
    assert summary["arrivals"] == 0
    assert summary["still_present"] == 54
    assert summary["bays"] == 69
    assert summary["detector"] == "classical"

    # Verify time series and events
    assert len(proc_data["time_series"]) > 0
    assert len(proc_data["events"]) > 0

    # 5. Check video streaming and HTTP Range support
    video_res = client.get(f"/api/jobs/{job_id}/video")
    assert video_res.status_code == 200
    assert "video/mp4" in video_res.headers.get("content-type", "")
    assert video_res.headers.get("accept-ranges") == "bytes"
    total_video_bytes = len(video_res.content)
    assert total_video_bytes > 1000

    # Test HTTP Range request (e.g. first 1024 bytes)
    range_res = client.get(
        f"/api/jobs/{job_id}/video",
        headers={"Range": "bytes=0-1023"},
    )
    assert range_res.status_code == 206
    assert "video/mp4" in range_res.headers.get("content-type", "")
    assert range_res.headers.get("content-range", "").startswith("bytes 0-1023/")
    assert len(range_res.content) == 1024

    # 6. Check events.csv download
    events_res = client.get(f"/api/jobs/{job_id}/events.csv")
    assert events_res.status_code == 200
    assert "text/csv" in events_res.headers.get("content-type", "")
    csv_text = events_res.text
    assert "bay,t_arrive,t_depart" in csv_text
    lines = csv_text.strip().splitlines()
    assert len(lines) >= 55  # 54 still present + 3 departures + header = 58 lines
