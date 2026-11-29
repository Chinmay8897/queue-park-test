"""Regression and unit tests for StationarityFilter and Phase A parking_dynamic contracts."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import settings
from app.schemas.job import ProcessRequest
from app.schemas.stream import StreamStartRequest
from app.services.stationarity_filter import StationarityFilter
from app.services.tracking_helpers import (
    COLOR_CONFIRMING,
    COLOR_INITIAL_PAUSE,
    COLOR_MOVING,
    COLOR_PARKED,
    box_roi_overlap_ratio,
    build_roi_mask,
    extract_roi_tracks,
    resolve_dynamic_visual_state,
    write_tracker_config,
)

sys.path.insert(0, str(settings.queue_analytics_path.resolve()))
from dwell_engine import DwellEngine, summary  # noqa: E402


def _make_box(cx: float, cy: float, w: float = 80.0, h: float = 60.0) -> tuple[float, float, float, float]:
    """Build (x1, y1, x2, y2) bbox around (cx, cy); default diag = 100.0 px."""
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def test_moving_aisle_car_produces_zero_parked_arrivals():
    """(a) A 12s moving aisle car never enters DwellEngine as parked -> 0 arrivals."""
    # Case 1: Enters after initial_sec (t = 2.0s .. 14.0s) moving at 40 px/s (diag = 100)
    sf = StationarityFilter(
        window_sec=2.0,
        enter_thresh=0.06,
        exit_thresh=0.14,
        exit_sustain_sec=2.0,
        initial_sec=1.0,
        confirm_warn_sec=5.0,
        confirm_park_sec=15.0,
        grace_sec=2.0,
    )
    eng = DwellEngine(confirm_sec=15.0, grace_sec=2.0, initial_sec=1.0, link_dist=60.0)
    eng.update(0.0, {})  # Anchor video start t0 = 0.0

    fps = 10.0
    for step in range(20, 141):  # 2.0s to 14.0s (12 seconds)
        t = step / fps
        cx = 100.0 + 40.0 * (t - 2.0)
        obs, info = sf.update(t, {1: _make_box(cx, 200.0)})
        assert info[1].status == "moving"
        assert obs == {}
        eng.update(t, obs)

    events = eng.finish()
    s = summary(events, 14.0)
    assert s["arrivals"] == 0
    assert s["initial_occupants"] == 0
    assert events == []

    # Case 2: Moving aisle car already present at Frame 0 (t = 0.0s .. 12.0s)
    sf2 = StationarityFilter(confirm_warn_sec=5.0, confirm_park_sec=15.0)
    eng2 = DwellEngine(confirm_sec=15.0, grace_sec=2.0, initial_sec=1.0, link_dist=60.0)
    exited_at = None
    for step in range(0, 121):
        t = step / fps
        cx = 100.0 + 40.0 * t
        obs, info = sf2.update(t, {7: _make_box(cx, 200.0)})
        if not info[7].is_stationary and exited_at is None:
            exited_at = t
        eng2.update(t, obs)

    assert exited_at is not None and exited_at < 5.0
    events2 = eng2.finish()
    s2 = summary(events2, 12.0)
    assert s2["arrivals"] == 0
    assert s2["initial_occupants"] == 0
    assert events2 == []


def test_parked_car_arrival_backdated_to_stop_start():
    """(b) A 20s parked car after driving produces 1 arrival backdated to t_stop_start."""
    sf = StationarityFilter(
        window_sec=2.0,
        enter_thresh=0.06,
        exit_thresh=0.14,
        exit_sustain_sec=2.0,
        initial_sec=1.0,
        confirm_warn_sec=5.0,
        confirm_park_sec=15.0,
        grace_sec=2.0,
    )
    eng = DwellEngine(confirm_sec=15.0, grace_sec=2.0, initial_sec=1.0, link_dist=60.0)
    eng.update(0.0, {})

    fps = 10.0
    t_stop_phys = 5.0
    t_stop_start = None
    seen_statuses = []

    for step in range(20, 261):  # 2.0s to 26.0s (parked 21s after t=5.0)
        t = step / fps
        if t <= t_stop_phys:
            cx = 100.0 + 40.0 * (t - 2.0)
        else:
            cx = 100.0 + 40.0 * (t_stop_phys - 2.0)  # Stopped at 220.0
        obs, info = sf.update(t, {12: _make_box(cx, 300.0)})
        st = info[12].status
        if not seen_statuses or seen_statuses[-1] != st:
            seen_statuses.append(st)
        if 12 in obs and t_stop_start is None:
            t_stop_start = t
        eng.update(t, obs)

    assert t_stop_start is not None
    assert abs(t_stop_start - 7.0) <= 0.15  # 5.0 stop + 2.0s sliding window
    assert seen_statuses == ["moving", "initial_pause", "confirming", "parked"]

    events = eng.finish()
    s = summary(events, 26.0)
    assert s["arrivals"] == 1
    assert s["initial_occupants"] == 0
    assert len(events) == 1
    assert events[0]["initial"] is False
    # Arrival time is backdated by 15s (to t_stop_start ~7.0s, NOT confirmation ~22.0s)
    assert abs(events[0]["t_arrive"] - t_stop_start) < 1e-6


def test_frame0_parked_car_tagged_initial_true():
    """(c) Frame-0 warm-start initializes parked cars stationary -> DwellEngine initial=True."""
    sf = StationarityFilter(
        window_sec=2.0,
        initial_sec=1.0,
        confirm_warn_sec=5.0,
        confirm_park_sec=15.0,
    )
    eng = DwellEngine(confirm_sec=15.0, grace_sec=2.0, initial_sec=1.0, link_dist=60.0)

    status_at_t0 = None
    status_at_t6 = None
    status_at_t16 = None

    fps = 10.0
    for step in range(0, 181):  # 0.0s to 18.0s
        t = step / fps
        obs, info = sf.update(t, {3: _make_box(400.0, 250.0)})
        assert 3 in obs, f"Frame-0 parked car dropped at t={t}"
        eng.update(t, obs)
        if abs(t - 0.0) < 1e-6:
            status_at_t0 = info[3].status
        elif abs(t - 6.0) < 1e-6:
            status_at_t6 = info[3].status
        elif abs(t - 16.0) < 1e-6:
            status_at_t16 = info[3].status

    assert status_at_t0 == "initial_pause"
    assert status_at_t6 == "confirming"
    assert status_at_t16 == "parked"

    events = eng.finish()
    s = summary(events, 18.0)
    assert s["initial_occupants"] == 1
    assert s["arrivals"] == 0
    assert len(events) == 1
    assert events[0]["initial"] is True
    assert events[0]["t_arrive"] == 0.0


def test_single_frame_jitter_hysteresis_and_sustained_exit():
    """(d) Single-frame spike >0.14 stays stationary; sustained 2.0s motion >0.14 exits."""
    sf = StationarityFilter(
        window_sec=2.0,
        enter_thresh=0.06,
        exit_thresh=0.14,
        exit_sustain_sec=2.0,
        initial_sec=1.0,
        confirm_warn_sec=5.0,
        confirm_park_sec=15.0,
    )

    fps = 25.0
    # 0.0s .. 12.0s parked at x=300, with huge +30px single-frame jitter at step=200 (t=8.0s)
    for step in range(0, 301):
        t = step / fps
        cx = 330.0 if step == 200 else 300.0
        obs, info = sf.update(t, {5: _make_box(cx, 300.0)})
        if step == 200:
            # Speed on jitter frame exceeds exit threshold 0.14
            assert info[5].speed == pytest.approx(0.30, rel=1e-3)
        assert info[5].is_stationary is True
        assert 5 in obs

    # Now drive away continuously starting at t=12.04s at 40 px/s -> must exit after ~2s sustain
    exited_t = None
    for step in range(301, 450):
        t = step / fps
        cx = 300.0 + 40.0 * (t - 12.0)
        obs, info = sf.update(t, {5: _make_box(cx, 300.0)})
        if not info[5].is_stationary:
            exited_t = t
            assert info[5].status == "moving"
            assert 5 not in obs
            break

    assert exited_t is not None
    # Speed crosses 0.14 around t=12.35s and must remain >0.14 for exit_sustain_sec=2.0s (~14.35s)
    assert exited_t >= 14.0


def test_zero_diagonal_box_safety():
    """(e) Zero-area and inverted bounding boxes never raise ZeroDivisionError."""
    sf = StationarityFilter(initial_sec=1.0)

    for idx, t in enumerate([0.0, 0.5, 1.0, 2.0, 3.0]):
        cx = 50.0 + idx * 10.0
        obs, info = sf.update(
            t,
            {
                99: (cx, 50.0, cx, 50.0),  # width=0, height=0 -> diag=0.0
                100: (60.0, 60.0, 50.0, 55.0),  # inverted box -> clamped diag=0.0
            },
        )
        assert math.isfinite(info[99].speed)
        assert math.isfinite(info[100].speed)

    # Binary ROI overlap ratio is also safe on zero-area boxes
    poly = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.int32)
    mask = build_roi_mask(poly, 200, 200)
    assert box_roi_overlap_ratio(50.0, 50.0, 50.0, 50.0, mask, 200, 200) == 0.0
    assert box_roi_overlap_ratio(60.0, 60.0, 50.0, 50.0, mask, 200, 200) == 0.0


@pytest.mark.parametrize(
    "warn_sec,park_sec",
    [
        (15.0, 15.0),
        (20.0, 15.0),
        (-1.0, 15.0),
    ],
)
def test_invalid_confirm_thresholds_rejected_with_422(
    client: TestClient, warn_sec: float, park_sec: float
):
    """(f) confirm_warn_sec >= confirm_park_sec or < 0 returns HTTP 422 VALIDATION_ERROR."""
    # Check both /api/jobs/{job_id}/process and /api/streams/start
    res_job = client.post(
        "/api/jobs/anyvalidjob1/process",
        json={
            "mode": "parking_dynamic",
            "confirm_warn_sec": warn_sec,
            "confirm_park_sec": park_sec,
            "imgsz": 1280,
        },
    )
    assert res_job.status_code == 422
    assert res_job.json()["error"]["code"] == "VALIDATION_ERROR"

    res_stream = client.post(
        "/api/streams/start",
        json={
            "source_type": "file",
            "job_id": "carpark",
            "mode": "parking_dynamic",
            "confirm_warn_sec": warn_sec,
            "confirm_park_sec": park_sec,
            "imgsz": 1280,
        },
    )
    assert res_stream.status_code == 422
    assert res_stream.json()["error"]["code"] == "VALIDATION_ERROR"


def test_schema_imgsz_restrictions_and_mode_defaults():
    """Verify imgsz Literal[640, 960, 1280] restriction and parking_dynamic default 1280."""
    req_queue = ProcessRequest(mode="queue")
    assert req_queue.imgsz == 960

    req_dyn = ProcessRequest(mode="parking_dynamic")
    assert req_dyn.imgsz == 1280
    assert req_dyn.confirm_warn_sec == 5.0
    assert req_dyn.confirm_park_sec == 15.0
    assert req_dyn.stationary_only is True

    req_dyn_960 = StreamStartRequest(
        source_type="file", job_id="carpark", mode="parking_dynamic", imgsz=960
    )
    assert req_dyn_960.imgsz == 960

    with pytest.raises(ValidationError):
        ProcessRequest(mode="parking_dynamic", imgsz=864)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        StreamStartRequest(
            source_type="file",
            job_id="carpark",
            mode="parking_dynamic",
            confirm_warn_sec=15.0,
            confirm_park_sec=15.0,
        )


def test_tracker_yaml_roi_overlap_and_4state_colors(tmp_path: Path):
    """Verify tracker.yaml sync, >=0.20 ROI mask overlap, and 4-state bounding box palette."""
    # 1. Tracker config sync for parking_dynamic vs queue
    dyn_cfg = tmp_path / "dyn_tracker.yaml"
    req_dyn = ProcessRequest(mode="parking_dynamic", conf=0.15)
    write_tracker_config(dyn_cfg, mode="parking_dynamic", fps=25.0, req=req_dyn)
    dyn_text = dyn_cfg.read_text(encoding="utf-8")
    assert "track_high_thresh: 0.15" in dyn_text
    assert "new_track_thresh: 0.15" in dyn_text
    assert "track_low_thresh: 0.05" in dyn_text
    assert "fuse_score: False" in dyn_text
    assert "track_buffer: 375" in dyn_text  # 25 * 15

    # Low conf clamp min 0.10
    dyn_low_cfg = tmp_path / "dyn_low.yaml"
    write_tracker_config(
        dyn_low_cfg,
        mode="parking_dynamic",
        fps=20.0,
        req=ProcessRequest(mode="parking_dynamic", conf=0.05),
    )
    assert "track_high_thresh: 0.1" in dyn_low_cfg.read_text(encoding="utf-8")

    # Queue tracker remains legacy untouched
    q_cfg = tmp_path / "q_tracker.yaml"
    write_tracker_config(q_cfg, mode="queue", fps=25.0, req=ProcessRequest(mode="queue"))
    q_text = q_cfg.read_text(encoding="utf-8")
    assert "track_high_thresh: 0.25" in q_text
    assert "fuse_score: True" in q_text
    assert "track_buffer: 62" in q_text  # int(25 * 2.5)

    # 2. Binary ROI overlap >= 0.20 captures straddling box whose center is outside
    class _DummyBoxes:
        def __init__(self, ids, xyxy):
            self.id = np.array(ids)
            self.xyxy = np.array(xyxy, dtype=float)

    poly = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.int32)
    mask = build_roi_mask(poly, 500, 500)

    # Box spanning x=[40..140], y=[150..250]: center is at x=90 (OUTSIDE ROI!),
    # yet x=[100..140] = 40% overlaps inside ROI (>= 20%) -> accepted!
    inside_straddle = [40.0, 150.0, 140.0, 250.0]
    # Box spanning x=[0..110], y=[150..250]: width=110, inside=11px (~10% < 20%) -> rejected!
    barely_touching = [0.0, 150.0, 110.0, 250.0]

    roi_obs, raw_tracks, _ = extract_roi_tracks(
        boxes_obj=_DummyBoxes([1, 2], [inside_straddle, barely_touching]),
        poly=poly,
        mode="parking_dynamic",
        roi_mask=mask,
        width=500,
        height=500,
    )
    assert 1 in roi_obs
    assert 2 not in roi_obs

    # 3. 4-state bounding box visual resolution
    sf = StationarityFilter(confirm_warn_sec=5.0, confirm_park_sec=15.0, initial_sec=1.0)
    eng = DwellEngine(confirm_sec=15.0, grace_sec=2.0, initial_sec=1.0)
    eng.update(0.0, {})

    # Moving track at t=2.0 -> Blue
    s_obs, t_info = sf.update(2.0, {10: _make_box(100, 100), 11: _make_box(200, 200)})
    eng.update(2.0, s_obs)
    st_mv, col_mv, lbl_mv = resolve_dynamic_visual_state(10, 2.0, eng, t_info[10], req_dyn)
    assert (st_mv, col_mv, lbl_mv) == ("moving", COLOR_MOVING, None)

    # Stationary track progressed at 1 FPS (< grace_sec):
    # 0..4s -> initial_pause (Grey), 5..14s -> confirming (Amber), >=15s -> parked (Green)
    sf_st = StationarityFilter(confirm_warn_sec=5.0, confirm_park_sec=15.0, initial_sec=1.0)
    eng_st = DwellEngine(confirm_sec=15.0, grace_sec=2.0, initial_sec=1.0)
    box_static = _make_box(200, 200)
    for sec in range(0, 17):
        t_cur = float(sec)
        s_o, info_map = sf_st.update(t_cur, {11: box_static})
        eng_st.update(t_cur, s_o)
        res_vis = resolve_dynamic_visual_state(11, t_cur, eng_st, info_map[11], req_dyn)
        if sec == 0:
            assert res_vis == ("initial_pause", COLOR_INITIAL_PAUSE, None)
        elif sec == 6:
            assert res_vis == ("confirming", COLOR_CONFIRMING, "Confirming")
        elif sec == 16:
            assert res_vis == ("parked", COLOR_PARKED, "ID:11 16.0s")
