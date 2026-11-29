"""Shared tracking, ROI polygon masking, tracker config sync, and rendering helpers."""
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.services.stationarity_filter import StationarityFilter, TrackStationarityInfo

QUEUE_TRACKER_TEMPLATE = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.25
track_buffer: {buf}
match_thresh: 0.8
fuse_score: True
"""

DYNAMIC_PARKING_TRACKER_TEMPLATE = """tracker_type: bytetrack
track_high_thresh: {high_thresh}
track_low_thresh: 0.05
new_track_thresh: {high_thresh}
track_buffer: {buf}
match_thresh: 0.8
fuse_score: False
"""

# OpenCV BGR palette for 4-state dynamic parking bounding boxes
COLOR_MOVING = (255, 144, 30)  # Blue
COLOR_INITIAL_PAUSE = (160, 160, 160)  # Grey (0-confirm_warn_sec)
COLOR_CONFIRMING = (0, 165, 255)  # Amber (confirm_warn_sec-confirm_park_sec)
COLOR_PARKED = (0, 255, 0)  # Green (>= confirm_park_sec)

STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "moving": COLOR_MOVING,
    "initial_pause": COLOR_INITIAL_PAUSE,
    "confirming": COLOR_CONFIRMING,
    "parked": COLOR_PARKED,
}

ROI_OVERLAP_MIN_RATIO = 0.20


def to_np(tensor_or_arr: Any) -> np.ndarray:
    """Convert a PyTorch tensor or array-like object into a NumPy array."""
    if hasattr(tensor_or_arr, "cpu"):
        return tensor_or_arr.cpu().numpy()
    return np.asarray(tensor_or_arr)


def write_tracker_config(
    tracker_cfg_path: Path,
    mode: str,
    fps: float,
    req: Any,
) -> None:
    """Write ByteTrack YAML config calibrated to queue or parking_dynamic mode."""
    if mode == "parking_dynamic":
        high_thresh = max(0.10, round(float(req.conf), 2))
        buf_frames = max(1, int(fps * 15))
        tracker_cfg_path.write_text(
            DYNAMIC_PARKING_TRACKER_TEMPLATE.format(
                high_thresh=high_thresh,
                buf=buf_frames,
            ),
            encoding="utf-8",
        )
    else:
        buf_frames = max(1, int(fps * req.track_buffer_sec))
        tracker_cfg_path.write_text(
            QUEUE_TRACKER_TEMPLATE.format(buf=buf_frames),
            encoding="utf-8",
        )


def build_roi_mask(poly: np.ndarray, width: int, height: int) -> np.ndarray:
    """Rasterize ROI polygon into a uint8 binary mask (1 inside polygon, 0 outside)."""
    mask = np.zeros((max(1, height), max(1, width)), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    return mask


def run_yolo_track(
    model: Any,
    frame: np.ndarray,
    target_classes: list[int],
    tracker_cfg_path: Path,
    req: Any,
    mode: str,
) -> Any:
    """Invoke YOLO tracker with mode-specific NMS/IoU parameters."""
    if mode == "parking_dynamic":
        return model.track(
            frame,
            persist=True,
            classes=target_classes,
            tracker=str(tracker_cfg_path),
            imgsz=req.imgsz,
            conf=req.conf,
            iou=0.55,
            agnostic_nms=True,
            verbose=False,
        )[0]

    return model.track(
        frame,
        persist=True,
        classes=target_classes,
        tracker=str(tracker_cfg_path),
        imgsz=req.imgsz,
        conf=req.conf,
        verbose=False,
    )[0]


def box_roi_overlap_ratio(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    roi_mask: np.ndarray,
    width: int,
    height: int,
) -> float:
    """Compute fraction of bounding box pixels overlapping the binary ROI mask."""
    ix1 = max(0, min(width, int(math.floor(x1))))
    iy1 = max(0, min(height, int(math.floor(y1))))
    ix2 = max(0, min(width, int(math.ceil(x2))))
    iy2 = max(0, min(height, int(math.ceil(y2))))
    box_w = ix2 - ix1
    box_h = iy2 - iy1
    if box_w <= 0 or box_h <= 0:
        return 0.0
    box_area = box_w * box_h
    inside_area = int(cv2.countNonZero(roi_mask[iy1:iy2, ix1:ix2]))
    return inside_area / box_area


def extract_roi_tracks(
    boxes_obj: Any,
    poly: np.ndarray,
    mode: str,
    roi_mask: np.ndarray | None,
    width: int,
    height: int,
) -> tuple[
    dict[int, tuple[float, float]],
    dict[int, tuple[float, float, float, float]],
    dict[int, tuple[int, int, int, int, tuple[float, float]]],
]:
    """Filter tracked YOLO detections against the ROI and return anchors, boxes, and coords."""
    roi_obs: dict[int, tuple[float, float]] = {}
    raw_tracks: dict[int, tuple[float, float, float, float]] = {}
    active_boxes: dict[int, tuple[int, int, int, int, tuple[float, float]]] = {}

    if boxes_obj is None or boxes_obj.id is None:
        return roi_obs, raw_tracks, active_boxes

    ids = to_np(boxes_obj.id).astype(int)
    coords = to_np(boxes_obj.xyxy)

    for tid_np, (x1, y1, x2, y2) in zip(ids, coords):
        tid = int(tid_np)
        fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
        if mode == "queue":
            anchor = ((fx1 + fx2) / 2.0, fy2)
            inside = cv2.pointPolygonTest(poly, anchor, False) >= 0
        else:
            anchor = ((fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0)
            if roi_mask is not None:
                inside = (
                    box_roi_overlap_ratio(fx1, fy1, fx2, fy2, roi_mask, width, height)
                    >= ROI_OVERLAP_MIN_RATIO
                )
            else:
                inside = cv2.pointPolygonTest(poly, anchor, False) >= 0

        if inside:
            roi_obs[tid] = anchor
            raw_tracks[tid] = (fx1, fy1, fx2, fy2)
            active_boxes[tid] = (int(x1), int(y1), int(x2), int(y2), anchor)

    return roi_obs, raw_tracks, active_boxes


def create_stationarity_filter(req: Any) -> StationarityFilter:
    """Create a configured StationarityFilter aligned with request parameters."""
    return StationarityFilter(
        window_sec=2.0,
        enter_thresh=0.06,
        exit_thresh=0.14,
        exit_sustain_sec=2.0,
        initial_sec=req.initial_sec,
        confirm_warn_sec=req.confirm_warn_sec,
        confirm_park_sec=req.confirm_park_sec,
        grace_sec=req.grace_sec,
    )


def resolve_dynamic_visual_state(
    raw_id: int,
    t: float,
    eng: Any,
    info: TrackStationarityInfo | None,
    req: Any,
) -> tuple[str, tuple[int, int, int], str | None]:
    """Determine (status, bgr_color, label) for a single vehicle box in parking_dynamic mode."""
    if req.stationary_only and info is not None and not info.is_stationary:
        return "moving", COLOR_MOVING, None

    key = eng.alias.get(raw_id, raw_id)
    if key in eng.live:
        entry = eng.live[key]
        w_sec = t - entry["t0"]
        if entry["ok"]:
            return "parked", COLOR_PARKED, f"ID:{key} {w_sec:.1f}s"
        if w_sec >= req.confirm_warn_sec:
            return "confirming", COLOR_CONFIRMING, "Confirming"
        return "initial_pause", COLOR_INITIAL_PAUSE, None

    if info is not None:
        label = "Confirming" if info.status == "confirming" else None
        return info.status, STATUS_COLORS[info.status], label

    return "initial_pause", COLOR_INITIAL_PAUSE, None


def draw_tracking_annotations(
    frame: np.ndarray,
    poly: np.ndarray,
    active_boxes: dict[int, tuple[int, int, int, int, tuple[float, float]]],
    eng: Any,
    track_info: dict[int, TrackStationarityInfo],
    t: float,
    req: Any,
    mode: str,
) -> None:
    """Draw ROI polygon, bounding boxes, anchor points, labels, and summary HUD onto frame."""
    cv2.polylines(frame, [poly], True, (0, 255, 255), 2)

    for raw_id, (bx1, by1, bx2, by2, anchor) in active_boxes.items():
        if mode == "parking_dynamic":
            _, box_color, label = resolve_dynamic_visual_state(
                raw_id=raw_id,
                t=t,
                eng=eng,
                info=track_info.get(raw_id),
                req=req,
            )
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)
            ax, ay = int(anchor[0]), int(anchor[1])
            cv2.circle(frame, (ax, ay), 5, box_color, -1)
            if label:
                cv2.putText(
                    frame,
                    label,
                    (bx1, max(25, by1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2,
                )
        else:
            key = eng.alias.get(raw_id, raw_id)
            if key in eng.live:
                is_confirmed = eng.live[key]["ok"]
                box_color = (0, 255, 0) if is_confirmed else (0, 165, 255)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)
                ax, ay = int(anchor[0]), int(anchor[1])
                cv2.circle(frame, (ax, ay), 5, box_color, -1)

                if is_confirmed:
                    w_sec = t - eng.live[key]["t0"]
                    label = f"ID:{key} {w_sec:.1f}s"
                    cv2.putText(
                        frame,
                        label,
                        (bx1, max(25, by1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

    confirmed_waits = [t - e["t0"] for e in eng.live.values() if e["ok"]]
    cv2.rectangle(frame, (15, 10), (740, 50), (20, 20, 20), cv2.FILLED)
    if mode == "queue":
        hud = (
            f"In queue {len(confirmed_waits)} | avg wait {np.mean(confirmed_waits):.1f}s | longest {max(confirmed_waits):.0f}s"
            if confirmed_waits
            else "In queue 0 | avg wait 0.0s"
        )
    else:
        hud = (
            f"Parked in zone: {len(confirmed_waits)} | avg wait: {np.mean(confirmed_waits):.1f}s | longest: {max(confirmed_waits):.0f}s"
            if confirmed_waits
            else "Parked in zone: 0 | avg wait: 0.0s"
        )
    cv2.putText(
        frame,
        hud,
        (25, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 180),
        2,
    )
