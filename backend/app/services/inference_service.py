"""Inference service integrating YOLO11, ByteTrack, OccupancyCNN, and DwellEngine."""
import csv
import json
import math
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.errors import InferenceExecutionError
from app.schemas.job import (
    DwellEventRecord,
    JobResultResponse,
    ProcessRequest,
    SummaryMetrics,
    TimeSeriesRecord,
)

# Immutable import: Import DwellEngine, summary, and timeseries directly from core
sys.path.insert(0, str(settings.queue_analytics_path.resolve()))
try:
    from dwell_engine import DwellEngine, summary, timeseries
except ImportError as err:
    raise ImportError(f"Failed to import dwell_engine from core: {err}") from err


TRACKER_TEMPLATE = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.1
new_track_thresh: 0.25
track_buffer: {buf}
match_thresh: 0.8
fuse_score: True
"""

BAY_WIDTH = 107
BAY_HEIGHT = 48
CLASSICAL_THRESHOLD = 900


def _preprocess_bay(frame: np.ndarray) -> np.ndarray:
    """Preprocess frame for classical thresholding."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 1)
    thresholded = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 16
    )
    median = cv2.medianBlur(thresholded, 5)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.dilate(median, kernel, iterations=1)


def _load_bay_positions() -> list[tuple[int, int]]:
    """Load the 69 bay corner positions from CarParkPos."""
    pos_file = settings.car_parking_src_path / "CarParkPos"
    if not pos_file.is_file():
        raise InferenceExecutionError(f"CarParkPos file not found at {pos_file}")
    try:
        with open(pos_file, "rb") as f:
            positions = pickle.load(f)
        return [(int(x), int(y)) for x, y in positions]
    except Exception as exc:
        raise InferenceExecutionError(f"Could not load CarParkPos: {exc}") from exc


def _bay_boxes(
    positions: list[tuple[int, int]], frame_w: int, frame_h: int
) -> list[tuple[int, int, int, int]]:
    """Convert (x, y) coordinates to clamped (x1, y1, x2, y2) bounding boxes."""
    return [
        (
            max(x, 0),
            max(y, 0),
            min(x + BAY_WIDTH, frame_w),
            min(y + BAY_HEIGHT, frame_h),
        )
        for x, y in positions
    ]


def _to_np(tensor_or_arr):
    if hasattr(tensor_or_arr, "cpu"):
        return tensor_or_arr.cpu().numpy()
    return np.asarray(tensor_or_arr)


class InferenceService:
    @staticmethod
    def run_inference(
        job_dir: Path,
        input_cfr_path: Path,
        req: ProcessRequest,
    ) -> JobResultResponse:
        """Run computer vision inference pipeline and spatio-temporal DwellEngine."""
        if not input_cfr_path.is_file():
            raise InferenceExecutionError(
                f"Normalized video not found: {input_cfr_path}"
            )

        cap = cv2.VideoCapture(str(input_cfr_path))
        if not cap.isOpened():
            cap.release()
            raise InferenceExecutionError(
                f"Could not open normalized video: {input_cfr_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        demo_raw_path = job_dir / "demo_raw.mp4"
        demo_web_path = job_dir / "demo_web.mp4"
        events_csv_path = job_dir / "events.csv"
        series_csv_path = job_dir / "series.csv"
        summary_json_path = job_dir / "summary.json"

        # Initialize VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(demo_raw_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise InferenceExecutionError(
                f"Could not open VideoWriter at {demo_raw_path}"
            )

        try:
            if req.mode == "parking_fixed":
                result = InferenceService._run_parking_fixed(
                    cap=cap,
                    writer=writer,
                    fps=fps,
                    width=width,
                    height=height,
                    req=req,
                )
            elif req.mode == "queue":
                result = InferenceService._run_tracking(
                    cap=cap,
                    writer=writer,
                    fps=fps,
                    width=width,
                    height=height,
                    job_dir=job_dir,
                    req=req,
                    mode="queue",
                )
            elif req.mode == "parking_dynamic":
                result = InferenceService._run_tracking(
                    cap=cap,
                    writer=writer,
                    fps=fps,
                    width=width,
                    height=height,
                    job_dir=job_dir,
                    req=req,
                    mode="parking_dynamic",
                )
            else:
                raise InferenceExecutionError(f"Unsupported mode: {req.mode}")
        finally:
            cap.release()
            writer.release()

        # Import video_normalizer to transcode raw OpenCV video to web-ready H.264
        from app.services.video_normalizer import transcode_to_web

        transcode_to_web(demo_raw_path, demo_web_path)

        # Write events.csv
        with open(events_csv_path, "w", newline="", encoding="utf-8") as f:
            csv_w = csv.writer(f)
            if req.mode == "parking_fixed":
                csv_w.writerow(
                    ["bay", "t_arrive", "t_depart", "dwell_sec", "initial", "censored"]
                )
            else:
                csv_w.writerow(
                    [
                        "track",
                        "t_join",
                        "t_leave",
                        "dwell_sec",
                        "initial",
                        "censored",
                    ]
                )
            for e in result["events"]:
                dwell = (
                    ""
                    if e["t_depart"] is None
                    else round(e["t_depart"] - e["t_arrive"], 2)
                )
                csv_w.writerow(
                    [
                        e["id"],
                        round(e["t_arrive"], 2),
                        "" if e["t_depart"] is None else round(e["t_depart"], 2),
                        dwell,
                        int(e["initial"]),
                        int(e["censored"]),
                    ]
                )

        # Write series.csv
        with open(series_csv_path, "w", newline="", encoding="utf-8") as f:
            csv_w = csv.writer(f)
            if req.mode == "parking_fixed":
                csv_w.writerow(
                    [
                        "t_sec",
                        "occupied",
                        "available",
                        "occupancy_pct",
                        "arrivals_per_min",
                        "departures_per_min",
                    ]
                )
                bays_count = result["summary"].get("bays", 69)
                for r in result["time_series"]:
                    occ = r["count"]
                    avail = bays_count - occ
                    pct = round(100.0 * occ / bays_count, 2) if bays_count > 0 else 0.0
                    csv_w.writerow(
                        [
                            r["t"],
                            occ,
                            avail,
                            pct,
                            r["arrivals_per_min"],
                            r["departures_per_min"],
                        ]
                    )
            else:
                csv_w.writerow(
                    [
                        "t_sec",
                        "in_queue",
                        "joins_per_min",
                        "leaves_per_min",
                        "cum_arrivals",
                        "cum_departures",
                    ]
                )
                for r in result["time_series"]:
                    csv_w.writerow(
                        [
                            r["t"],
                            r["count"],
                            r["arrivals_per_min"],
                            r["departures_per_min"],
                            r.get("cum_arrivals"),
                            r.get("cum_departures"),
                        ]
                    )

        # Write summary.json
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(result["summary"], f, indent=2)

        # Prepare typed response models
        job_id = job_dir.name
        summary_model = SummaryMetrics(**result["summary"])
        time_series_models = [
            TimeSeriesRecord(
                t=r["t"],
                count=r["count"],
                arrivals_per_min=(
                    None
                    if r["arrivals_per_min"] is None
                    or math.isnan(r["arrivals_per_min"])
                    else round(r["arrivals_per_min"], 2)
                ),
                departures_per_min=(
                    None
                    if r["departures_per_min"] is None
                    or math.isnan(r["departures_per_min"])
                    else round(r["departures_per_min"], 2)
                ),
                cum_arrivals=r.get("cum_arrivals"),
                cum_departures=r.get("cum_departures"),
                occupancy_pct=r.get("occupancy_pct"),
            )
            for r in result["time_series"]
        ]
        dwell_event_models = [
            DwellEventRecord(
                id=e["id"],
                t_arrive=round(e["t_arrive"], 2),
                t_depart=(
                    round(e["t_depart"], 2) if e["t_depart"] is not None else None
                ),
                dwell_sec=(
                    round(e["t_depart"] - e["t_arrive"], 2)
                    if e["t_depart"] is not None
                    else None
                ),
                initial=e["initial"],
                censored=e["censored"],
            )
            for e in result["events"]
        ]

        return JobResultResponse(
            job_id=job_id,
            mode=req.mode,
            status="completed",
            summary=summary_model,
            time_series=time_series_models,
            events=dwell_event_models,
            video_url=f"/api/jobs/{job_id}/video",
            events_csv_url=f"/api/jobs/{job_id}/events.csv",
            frame0_url=f"/api/jobs/{job_id}/frame0",
        )

    @staticmethod
    def _run_parking_fixed(
        cap: cv2.VideoCapture,
        writer: cv2.VideoWriter,
        fps: float,
        width: int,
        height: int,
        req: ProcessRequest,
    ) -> dict:
        """Pipeline for Fixed-Bay Parking (69 bays)."""
        pos = _load_bay_positions()
        bx = _bay_boxes(pos, width, height)

        # Configure detector
        if req.detector == "cnn":
            if not settings.occupancy_cnn_path.is_file():
                raise InferenceExecutionError(
                    f"Occupancy CNN model weights not found at {settings.occupancy_cnn_path}"
                )
            import torch

            sys.path.insert(0, str(settings.car_parking_src_path.resolve()))
            try:
                from train_classifier import OccupancyCNN
            except ImportError as err:
                raise InferenceExecutionError(
                    f"Could not import OccupancyCNN from {settings.car_parking_src_path}: {err}"
                ) from err

            device = torch.device("cpu")
            net = OccupancyCNN().to(device)
            try:
                checkpoint = torch.load(
                    settings.occupancy_cnn_path,
                    map_location=device,
                    weights_only=False,
                )
                net.load_state_dict(checkpoint["state_dict"])
                net.eval()
            except Exception as exc:
                raise InferenceExecutionError(
                    f"Failed to load occupancy_cnn.pt weights: {exc}"
                ) from exc

            crop_w, crop_h = 64, 32

            def detect_flags(frame: np.ndarray) -> np.ndarray:
                batch = np.empty((len(bx), crop_h, crop_w, 3), dtype=np.float32)
                for idx, (x1, y1, x2, y2) in enumerate(bx):
                    crop = cv2.resize(
                        frame[y1:y2, x1:x2],
                        (crop_w, crop_h),
                        interpolation=cv2.INTER_AREA,
                    )
                    batch[idx] = crop[:, :, ::-1].astype(np.float32) / 255.0
                tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)
                with torch.no_grad():
                    probs = torch.softmax(net(tensor), dim=1)[:, 1].numpy()
                return probs >= 0.5

        else:

            def detect_flags(frame: np.ndarray) -> np.ndarray:
                mask = _preprocess_bay(frame)
                return np.array(
                    [
                        cv2.countNonZero(mask[y1:y2, x1:x2]) >= CLASSICAL_THRESHOLD
                        for x1, y1, x2, y2 in bx
                    ]
                )

        eng = DwellEngine(
            confirm_sec=req.confirm_sec,
            grace_sec=req.grace_sec,
            initial_sec=req.initial_sec,
        )

        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = i / fps
            flags = detect_flags(frame)
            eng.update(t, {b: None for b, f in enumerate(flags) if f})
            state = {k for k, e in eng.live.items() if e["ok"]}

            # Draw bay boxes and dwell timers
            for b, (x1, y1, x2, y2) in enumerate(bx):
                is_occupied = b in state
                color = (0, 0, 255) if is_occupied else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if is_occupied:
                    dwell_s = t - eng.live[b]["t0"]
                    label = f"#{b} {dwell_s:.0f}s"
                else:
                    label = f"#{b}"
                cv2.putText(
                    frame,
                    label,
                    (x1 + 3, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                )

            # Top HUD bar
            occ = len(state)
            cv2.rectangle(frame, (15, 10), (560, 50), (20, 20, 20), cv2.FILLED)
            hud = f"Occupied {occ}  Available {len(bx) - occ}  ({100 * occ / len(bx):.1f}%)"
            cv2.putText(
                frame,
                hud,
                (25, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 180),
                2,
            )

            writer.write(frame)
            i += 1

        t_end = (i - 1) / fps if i > 0 else 0.0
        events = eng.finish()
        series_data = timeseries(events, 0.0, t_end, step=1.0, window=req.window_sec)

        # Summary
        raw_summary = summary(events, t_end)
        raw_summary.update(
            frames=i,
            seconds=round(t_end, 1),
            bays=len(bx),
            detector=req.detector,
            confirm=req.confirm_sec,
            grace=req.grace_sec,
        )
        clean_summary = {
            k: (
                None
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v))
                else v
            )
            for k, v in raw_summary.items()
        }

        # Format series records with occupancy pct
        for r in series_data:
            r["occupancy_pct"] = (
                round(100.0 * r["count"] / len(bx), 2) if len(bx) > 0 else 0.0
            )

        return {
            "events": events,
            "time_series": series_data,
            "summary": clean_summary,
        }

    @staticmethod
    def _run_tracking(
        cap: cv2.VideoCapture,
        writer: cv2.VideoWriter,
        fps: float,
        width: int,
        height: int,
        job_dir: Path,
        req: ProcessRequest,
        mode: str,
    ) -> dict:
        """Pipeline for Pedestrian Queue or Dynamic Vehicle Parking using YOLOv11m + ByteTrack."""
        if not settings.yolo_model_path.is_file():
            raise InferenceExecutionError(
                f"YOLO weights not found at {settings.yolo_model_path}"
            )

        from ultralytics import YOLO

        try:
            model = YOLO(str(settings.yolo_model_path))
        except Exception as exc:
            raise InferenceExecutionError(f"Failed to load YOLO model: {exc}") from exc

        # Set up ByteTrack tracker config
        tracker_cfg_path = job_dir / "tracker.yaml"
        buf_frames = max(1, int(fps * req.track_buffer_sec))
        tracker_cfg_path.write_text(TRACKER_TEMPLATE.format(buf=buf_frames))

        # Target classes
        if mode == "queue":
            target_classes = [0]  # person
        else:
            target_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck

        # Region of Interest
        if req.roi_polygon and len(req.roi_polygon) >= 3:
            poly = np.array(
                [[int(pt[0]), int(pt[1])] for pt in req.roi_polygon], np.int32
            )
        else:
            poly = np.array(
                [
                    [0, 0],
                    [width, 0],
                    [width, height],
                    [0, height],
                ],
                np.int32,
            )

        eng = DwellEngine(
            confirm_sec=req.confirm_sec,
            grace_sec=req.grace_sec,
            initial_sec=req.initial_sec,
            link_dist=req.link_dist_px,
        )

        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = i / fps

            results = model.track(
                frame,
                persist=True,
                classes=target_classes,
                tracker=str(tracker_cfg_path),
                imgsz=req.imgsz,
                conf=req.conf,
                verbose=False,
            )[0]

            boxes_obj = results.boxes
            obs = {}
            active_boxes = {}

            if boxes_obj is not None and boxes_obj.id is not None:
                ids = _to_np(boxes_obj.id).astype(int)
                coords = _to_np(boxes_obj.xyxy)

                for tid, (x1, y1, x2, y2) in zip(ids, coords):
                    if mode == "queue":
                        # Foot anchor (cx, y2)
                        anchor = (float((x1 + x2) / 2.0), float(y2))
                    else:
                        # Vehicle center anchor (cx, cy)
                        anchor = (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))

                    if cv2.pointPolygonTest(poly, anchor, False) >= 0:
                        obs[int(tid)] = anchor
                        active_boxes[int(tid)] = (
                            int(x1),
                            int(y1),
                            int(x2),
                            int(y2),
                            anchor,
                        )

            eng.update(t, obs)

            # Draw yellow ROI polygon
            cv2.polylines(frame, [poly], True, (0, 255, 255), 2)

            # Draw bounding boxes and timers
            for raw_id, (bx1, by1, bx2, by2, anchor) in active_boxes.items():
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

            # HUD bar
            confirmed_waits = [
                t - e["t0"] for e in eng.live.values() if e["ok"]
            ]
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

            writer.write(frame)
            i += 1

        t_end = (i - 1) / fps if i > 0 else 0.0
        events = eng.finish()
        series_data = timeseries(events, 0.0, t_end, step=1.0, window=req.window_sec)

        raw_summary = summary(events, t_end)
        raw_summary.update(
            frames=i,
            seconds=round(t_end, 1),
            confirm=req.confirm_sec,
            grace=req.grace_sec,
        )
        clean_summary = {
            k: (
                None
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v))
                else v
            )
            for k, v in raw_summary.items()
        }

        return {
            "events": events,
            "time_series": series_data,
            "summary": clean_summary,
        }
