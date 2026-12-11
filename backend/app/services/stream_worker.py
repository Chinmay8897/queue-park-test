"""Background stream worker and manager for live RTSP CCTV and long recorded video streaming."""
import csv
import json
import logging
import math
import pickle
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.errors import InferenceExecutionError, NotFoundError
from app.schemas.job import SummaryMetrics
from app.schemas.stream import LiveTelemetryPacket, StreamStartRequest
from app.services.camera_store import camera_store
from app.services.frame_source import BaseFrameSource
from app.services.tracking_helpers import (
    build_roi_mask,
    create_stationarity_filter,
    draw_tracking_annotations,
    extract_roi_tracks,
    run_yolo_track,
    write_tracker_config,
)

# Immutable import: Import DwellEngine, summary, and timeseries directly from core
sys.path.insert(0, str(settings.queue_analytics_path.resolve()))
try:
    from dwell_engine import DwellEngine, summary
except ImportError as err:
    raise ImportError(f"Failed to import dwell_engine from core: {err}") from err

logger = logging.getLogger("queue_parking_studio.stream_worker")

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


class StreamWorker(threading.Thread):
    """Background worker processing frames, updating DwellEngine, encoding MJPEG, and emitting telemetry."""

    def __init__(
        self,
        stream_id: str,
        source: BaseFrameSource,
        req: StreamStartRequest,
        workspace_dir: Path,
    ):
        super().__init__(name=f"StreamWorker-{stream_id}", daemon=True)
        self.stream_id = stream_id
        self.source = source
        self.req = req
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None

        self._telemetry_lock = threading.Lock()
        self._latest_telemetry: LiveTelemetryPacket | None = None

        self._frames_processed = 0
        self._total_seconds = 0.0
        self._is_running = True
        self._status = "running"
        self._summary: SummaryMetrics | None = None

        self.events_csv_path = self.workspace_dir / "events.csv"
        self.summary_json_path = self.workspace_dir / "summary.json"

        # Initialize events.csv with header
        with open(self.events_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if self.req.mode == "parking_fixed":
                writer.writerow(
                    ["bay", "t_arrive", "t_depart", "dwell_sec", "initial", "censored"]
                )
            else:
                writer.writerow(
                    ["track", "t_join", "t_leave", "dwell_sec", "initial", "censored"]
                )

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def status(self) -> str:
        return self._status

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    @property
    def total_seconds(self) -> float:
        return self._total_seconds

    def get_latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def get_latest_telemetry(self) -> LiveTelemetryPacket | None:
        with self._telemetry_lock:
            return self._latest_telemetry

    def get_summary(self) -> SummaryMetrics:
        if self._summary:
            return self._summary
        # Load summary from summary.json if available
        if self.summary_json_path.is_file():
            try:
                with open(self.summary_json_path, encoding="utf-8") as f:
                    data = json.load(f)
                return SummaryMetrics(**data)
            except Exception:
                pass
        return SummaryMetrics(
            arrivals=0,
            departures=0,
            initial_occupants=0,
            still_present=0,
            n_completed=0,
            frames=self._frames_processed,
            seconds=round(self._total_seconds, 1),
        )

    def stop(self) -> None:
        """Signal the worker thread to stop, allow finalization, and release capture."""
        self._stop_event.set()
        if hasattr(self.source, "_stop_event"):
            self.source._stop_event.set()
        if hasattr(self.source, "_cond"):
            with self.source._cond:
                self.source._cond.notify_all()
        if self.is_alive() and threading.current_thread() != self:
            self.join(timeout=10.0)
        self.source.release()

    def run(self) -> None:
        logger.info(
            "Starting stream worker",
            extra={"stream_id": self.stream_id, "mode": self.req.mode},
        )
        try:
            if self.req.mode == "parking_fixed":
                self._run_parking_fixed()
            else:
                self._run_tracking()
        except Exception as exc:
            logger.exception(
                "Error in stream worker: %s",
                exc,
                extra={"stream_id": self.stream_id, "mode": self.req.mode},
            )
            self._status = "error"
        finally:
            self._is_running = False
            self.source.release()
            logger.info(
                "Stream worker stopped",
                extra={
                    "stream_id": self.stream_id,
                    "mode": self.req.mode,
                    "frames_processed": self._frames_processed,
                    "reconnect_count": getattr(self.source, "reconnect_count", 0),
                },
            )

    def _flush_events_to_disk(self, events: list[dict]) -> None:
        """Append completed/censored events to CSV on disk."""
        if not events:
            return
        with open(self.events_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for e in events:
                dwell = (
                    ""
                    if e["t_depart"] is None
                    else round(e["t_depart"] - e["t_arrive"], 2)
                )
                writer.writerow(
                    [
                        e["id"],
                        round(e["t_arrive"], 2),
                        "" if e["t_depart"] is None else round(e["t_depart"], 2),
                        dwell,
                        int(e["initial"]),
                        int(e["censored"]),
                    ]
                )

    def _build_final_summary(self, t_end: float) -> SummaryMetrics:
        """Read back all events from CSV and compute final summary using core DwellEngine summary."""
        all_events = []
        if self.events_csv_path.is_file():
            with open(self.events_csv_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    id_raw = row.get("bay") if "bay" in row else row.get("track", "0")
                    id_val = int(id_raw) if id_raw and id_raw.isdigit() else id_raw
                    t_arr = float(row.get("t_arrive", row.get("t_join", 0.0)))
                    t_dep_str = row.get("t_depart", row.get("t_leave", ""))
                    t_dep = float(t_dep_str) if t_dep_str != "" else None
                    initial = bool(int(row["initial"]))
                    censored = bool(int(row["censored"]))
                    all_events.append(
                        dict(
                            id=id_val,
                            t_arrive=t_arr,
                            t_depart=t_dep,
                            initial=initial,
                            censored=censored,
                        )
                    )

        confirm_val = (
            self.req.confirm_park_sec
            if self.req.mode == "parking_dynamic"
            else self.req.confirm_sec
        )
        raw_summary = summary(all_events, t_end)
        raw_summary.update(
            frames=self._frames_processed,
            seconds=round(t_end, 1),
            confirm=confirm_val,
            grace=self.req.grace_sec,
        )
        if self.req.mode == "parking_fixed":
            raw_summary.update(bays=69, detector=self.req.detector)

        clean_summary = {
            k: (
                None
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v))
                else v
            )
            for k, v in raw_summary.items()
        }
        with open(self.summary_json_path, "w", encoding="utf-8") as f:
            json.dump(clean_summary, f, indent=2)

        self._summary = SummaryMetrics(**clean_summary)
        try:
            camera_store.save_telemetry_summary(
                run_id=self.stream_id,
                run_type="stream",
                mode=self.req.mode,
                frames_processed=self._frames_processed,
                total_seconds=round(t_end, 2),
                summary=clean_summary,
            )
        except Exception as exc:
            logger.warning(
                "Failed to persist stream telemetry summary: %s",
                exc,
                extra={"stream_id": self.stream_id},
            )
        return self._summary

    def _run_parking_fixed(self) -> None:
        """Fixed-bay parking pipeline for live RTSP or recorded file streaming."""
        width = self.source.width
        height = self.source.height
        pos = _load_bay_positions()
        bx = _bay_boxes(pos, width, height)

        if self.req.detector == "cnn":
            if not settings.occupancy_cnn_path.is_file():
                raise InferenceExecutionError(
                    f"Occupancy CNN weights not found: {settings.occupancy_cnn_path}"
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
            checkpoint = torch.load(
                settings.occupancy_cnn_path,
                map_location=device,
                weights_only=False,
            )
            net.load_state_dict(checkpoint["state_dict"])
            net.eval()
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
            confirm_sec=self.req.confirm_sec,
            grace_sec=self.req.grace_sec,
            initial_sec=self.req.initial_sec,
        )

        arrivals_deque: deque[float] = deque()
        departures_deque: deque[float] = deque()
        recent_events_deque: deque[dict] = deque(maxlen=10)
        frame_times: deque[float] = deque(maxlen=30)
        frame_proc_times_ms: deque[float] = deque(maxlen=100)

        prev_confirmed_ids: set[int] = set()
        flushed_completed_total = 0
        last_flush_t = 0.0
        last_telemetry_emit_wall = 0.0
        last_jpeg_encode = 0.0
        window_sec = self.req.window_sec

        try:
            while not self._stop_event.is_set():
                ok, frame, t = self.source.read()
                if not ok or frame is None:
                    if not self.source.is_alive:
                        break
                    time.sleep(0.01)
                    continue

                proc_start = time.perf_counter()
                wall_now = time.time()
                frame_times.append(wall_now)
                self._frames_processed += 1
                self._total_seconds = t

                flags = detect_flags(frame)
                eng.update(t, {b: None for b, f in enumerate(flags) if f})
                state = {k for k, e in eng.live.items() if e["ok"]}

                # Detect new arrivals
                new_confirmed = state - prev_confirmed_ids
                for k in new_confirmed:
                    if not eng.live[k]["initial"]:
                        arrivals_deque.append(t)
                prev_confirmed_ids = state

                # Detect new completed departures in eng.events
                if len(eng.events) > 0:
                    for e in eng.events:
                        departures_deque.append(e["t_depart"])
                        recent_events_deque.append(
                            {
                                "id": e["id"],
                                "t_arrive": round(e["t_arrive"], 2),
                                "t_depart": round(e["t_depart"], 2),
                                "dwell_sec": round(e["t_depart"] - e["t_arrive"], 2),
                                "type": "departure",
                            }
                        )

                # Periodic disk flush of completed events every 60s
                if t - last_flush_t >= 60.0:
                    self._flush_events_to_disk(eng.events)
                    flushed_completed_total += len(eng.events)
                    eng.events.clear()
                    last_flush_t = t

                # Draw annotations on frame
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

                # Encode annotated frame as JPEG (rate-limited to 30 fps to minimize CPU overhead)
                if wall_now - last_jpeg_encode >= 0.033 or self._stop_event.is_set():
                    encode_ok, jpeg = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                    )
                    if encode_ok:
                        with self._frame_lock:
                            self._latest_jpeg = jpeg.tobytes()
                    last_jpeg_encode = wall_now

                frame_proc_times_ms.append((time.perf_counter() - proc_start) * 1000.0)

                # Emit telemetry packet at least once per second (or on final frame)
                if wall_now - last_telemetry_emit_wall >= 0.95 or self._stop_event.is_set():
                    while arrivals_deque and arrivals_deque[0] < t - window_sec:
                        arrivals_deque.popleft()
                    while departures_deque and departures_deque[0] < t - window_sec:
                        departures_deque.popleft()

                    t0_eng = eng.t0 if eng.t0 is not None else 0.0
                    if t - t0_eng >= window_sec:
                        arr_rate = round(len(arrivals_deque) * (60.0 / window_sec), 2)
                        dep_rate = round(len(departures_deque) * (60.0 / window_sec), 2)
                    else:
                        arr_rate = None
                        dep_rate = None

                    confirmed_waits = [t - e["t0"] for e in eng.live.values() if e["ok"]]
                    avg_wait = (
                        round(float(np.mean(confirmed_waits)), 1)
                        if confirmed_waits
                        else 0.0
                    )
                    fps_actual = (
                        round((len(frame_times) - 1) / (frame_times[-1] - frame_times[0]), 1)
                        if len(frame_times) >= 2
                        else self.source.fps
                    )
                    p95_ms = (
                        round(float(np.percentile(frame_proc_times_ms, 95)), 2)
                        if frame_proc_times_ms
                        else 0.0
                    )
                    reconnect_count = getattr(self.source, "reconnect_count", 0)
                    logger.info(
                        "Stream telemetry heartbeat",
                        extra={
                            "stream_id": self.stream_id,
                            "mode": self.req.mode,
                            "p95_ms": p95_ms,
                            "reconnect_count": reconnect_count,
                            "fps_actual": fps_actual,
                            "frames_processed": self._frames_processed,
                        },
                    )

                    packet = LiveTelemetryPacket(
                        t_sec=round(t, 2),
                        progress_pct=(
                            round(self.source.progress_pct, 1)
                            if self.source.progress_pct is not None
                            else None
                        ),
                        fps_actual=fps_actual,
                        active_count=occ,
                        avg_active_wait_sec=avg_wait,
                        arrivals_per_min=arr_rate,
                        departures_per_min=dep_rate,
                        occupied_spaces=occ,
                        available_spaces=len(bx) - occ,
                        occupancy_pct=round(100.0 * occ / len(bx), 2) if len(bx) > 0 else 0.0,
                        completed_total=flushed_completed_total + len(eng.events),
                        recent_events=list(recent_events_deque),
                    )
                    with self._telemetry_lock:
                        self._latest_telemetry = packet
                    last_telemetry_emit_wall = wall_now
        finally:
            # Finalize DwellEngine and flush final stays even on SIGTERM/stop
            final_events = eng.finish()
            self._flush_events_to_disk(final_events)
            eng.events.clear()

            self._build_final_summary(t_end=self._total_seconds)
            self._status = "stopped"

    def _run_tracking(self) -> None:
        """Tracking pipeline for Pedestrian Queue or Dynamic Vehicle Parking."""
        model_path = settings.get_yolo_model_path(self.req.imgsz)
        if not model_path.is_file():
            raise InferenceExecutionError(
                f"YOLO weights not found: {model_path}"
            )

        from ultralytics import YOLO

        try:
            model = YOLO(str(model_path))
        except Exception as exc:
            raise InferenceExecutionError(f"Failed to load YOLO model: {exc}") from exc

        width = self.source.width
        height = self.source.height
        fps = self.source.fps

        tracker_cfg_path = self.workspace_dir / "tracker.yaml"
        write_tracker_config(
            tracker_cfg_path=tracker_cfg_path,
            mode=self.req.mode,
            fps=fps,
            req=self.req,
        )

        target_classes = [0] if self.req.mode == "queue" else [2, 3, 5, 7]

        if self.req.roi_polygon and len(self.req.roi_polygon) >= 3:
            poly = np.array(
                [[int(pt[0]), int(pt[1])] for pt in self.req.roi_polygon], np.int32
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

        roi_mask = (
            build_roi_mask(poly, width, height)
            if self.req.mode == "parking_dynamic"
            else None
        )
        stationarity_filter = (
            create_stationarity_filter(self.req)
            if self.req.mode == "parking_dynamic"
            else None
        )
        eng_confirm = (
            self.req.confirm_park_sec
            if self.req.mode == "parking_dynamic"
            else self.req.confirm_sec
        )

        eng = DwellEngine(
            confirm_sec=eng_confirm,
            grace_sec=self.req.grace_sec,
            initial_sec=self.req.initial_sec,
            link_dist=self.req.link_dist_px,
        )

        arrivals_deque: deque[float] = deque()
        departures_deque: deque[float] = deque()
        recent_events_deque: deque[dict] = deque(maxlen=10)
        frame_times: deque[float] = deque(maxlen=30)
        frame_proc_times_ms: deque[float] = deque(maxlen=100)

        prev_confirmed_ids: set[int] = set()
        flushed_completed_total = 0
        last_flush_t = 0.0
        last_telemetry_emit_wall = 0.0
        last_jpeg_encode = 0.0
        window_sec = self.req.window_sec

        try:
            while not self._stop_event.is_set():
                ok, frame, t = self.source.read()
                if not ok or frame is None:
                    if not self.source.is_alive:
                        break
                    time.sleep(0.01)
                    continue

                proc_start = time.perf_counter()
                wall_now = time.time()
                frame_times.append(wall_now)
                self._frames_processed += 1
                self._total_seconds = t

                results = run_yolo_track(
                    model=model,
                    frame=frame,
                    target_classes=target_classes,
                    tracker_cfg_path=tracker_cfg_path,
                    req=self.req,
                    mode=self.req.mode,
                )

                roi_obs, raw_tracks, active_boxes = extract_roi_tracks(
                    boxes_obj=results.boxes,
                    poly=poly,
                    mode=self.req.mode,
                    roi_mask=roi_mask,
                    width=width,
                    height=height,
                )

                if self.req.mode == "parking_dynamic" and stationarity_filter is not None:
                    stationary_obs, track_info = stationarity_filter.update(t, raw_tracks)
                    obs = stationary_obs if self.req.stationary_only else roi_obs
                else:
                    track_info = {}
                    obs = roi_obs

                eng.update(t, obs)
                curr_confirmed = {k for k, e in eng.live.items() if e["ok"]}

                # Detect new arrivals
                new_confirmed = curr_confirmed - prev_confirmed_ids
                for k in new_confirmed:
                    if not eng.live[k]["initial"]:
                        arrivals_deque.append(t)
                prev_confirmed_ids = curr_confirmed

                # Detect new completed departures in eng.events
                if len(eng.events) > 0:
                    for e in eng.events:
                        departures_deque.append(e["t_depart"])
                        recent_events_deque.append(
                            {
                                "id": e["id"],
                                "t_arrive": round(e["t_arrive"], 2),
                                "t_depart": round(e["t_depart"], 2),
                                "dwell_sec": round(e["t_depart"] - e["t_arrive"], 2),
                                "type": "departure",
                            }
                        )

                # Periodic disk flush of completed events every 60s
                if t - last_flush_t >= 60.0:
                    self._flush_events_to_disk(eng.events)
                    flushed_completed_total += len(eng.events)
                    eng.events.clear()
                    last_flush_t = t

                draw_tracking_annotations(
                    frame=frame,
                    poly=poly,
                    active_boxes=active_boxes,
                    eng=eng,
                    track_info=track_info,
                    t=t,
                    req=self.req,
                    mode=self.req.mode,
                )

                confirmed_waits = [t - e["t0"] for e in eng.live.values() if e["ok"]]

                # Encode annotated frame as JPEG (rate-limited to 30 fps to minimize CPU overhead)
                if wall_now - last_jpeg_encode >= 0.033 or self._stop_event.is_set():
                    encode_ok, jpeg = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                    )
                    if encode_ok:
                        with self._frame_lock:
                            self._latest_jpeg = jpeg.tobytes()
                    last_jpeg_encode = wall_now

                frame_proc_times_ms.append((time.perf_counter() - proc_start) * 1000.0)

                # Emit telemetry packet at least once per second (or on final frame)
                if wall_now - last_telemetry_emit_wall >= 0.95 or self._stop_event.is_set():
                    while arrivals_deque and arrivals_deque[0] < t - window_sec:
                        arrivals_deque.popleft()
                    while departures_deque and departures_deque[0] < t - window_sec:
                        departures_deque.popleft()

                    t0_eng = eng.t0 if eng.t0 is not None else 0.0
                    if t - t0_eng >= window_sec:
                        arr_rate = round(len(arrivals_deque) * (60.0 / window_sec), 2)
                        dep_rate = round(len(departures_deque) * (60.0 / window_sec), 2)
                    else:
                        arr_rate = None
                        dep_rate = None

                    avg_wait = (
                        round(float(np.mean(confirmed_waits)), 1)
                        if confirmed_waits
                        else 0.0
                    )
                    fps_actual = (
                        round((len(frame_times) - 1) / (frame_times[-1] - frame_times[0]), 1)
                        if len(frame_times) >= 2
                        else self.source.fps
                    )
                    p95_ms = (
                        round(float(np.percentile(frame_proc_times_ms, 95)), 2)
                        if frame_proc_times_ms
                        else 0.0
                    )
                    reconnect_count = getattr(self.source, "reconnect_count", 0)
                    logger.info(
                        "Stream telemetry heartbeat",
                        extra={
                            "stream_id": self.stream_id,
                            "mode": self.req.mode,
                            "p95_ms": p95_ms,
                            "reconnect_count": reconnect_count,
                            "fps_actual": fps_actual,
                            "frames_processed": self._frames_processed,
                        },
                    )

                    packet = LiveTelemetryPacket(
                        t_sec=round(t, 2),
                        progress_pct=(
                            round(self.source.progress_pct, 1)
                            if self.source.progress_pct is not None
                            else None
                        ),
                        fps_actual=fps_actual,
                        active_count=len(confirmed_waits),
                        avg_active_wait_sec=avg_wait,
                        arrivals_per_min=arr_rate,
                        departures_per_min=dep_rate,
                        occupied_spaces=None,
                        available_spaces=None,
                        occupancy_pct=None,
                        completed_total=flushed_completed_total + len(eng.events),
                        recent_events=list(recent_events_deque),
                    )
                    with self._telemetry_lock:
                        self._latest_telemetry = packet
                    last_telemetry_emit_wall = wall_now
        finally:
            # Finalize DwellEngine and flush final stays even on SIGTERM/stop
            final_events = eng.finish()
            self._flush_events_to_disk(final_events)
            eng.events.clear()

            self._build_final_summary(t_end=self._total_seconds)
            self._status = "stopped"


class StreamManager:
    """Thread-safe registry for managing active streaming workers."""

    def __init__(self):
        self._streams: dict[str, StreamWorker] = {}
        self._lock = threading.Lock()

    def start_stream(
        self, stream_id: str, source: BaseFrameSource, req: StreamStartRequest
    ) -> StreamWorker:
        with self._lock:
            # Stop existing worker if stream_id is active
            if stream_id in self._streams and self._streams[stream_id].is_running:
                self._streams[stream_id].stop()

            workspace_dir = settings.workspace_dir / stream_id
            worker = StreamWorker(
                stream_id=stream_id,
                source=source,
                req=req,
                workspace_dir=workspace_dir,
            )
            self._streams[stream_id] = worker
            worker.start()
            return worker

    def get_stream(self, stream_id: str) -> StreamWorker | None:
        with self._lock:
            return self._streams.get(stream_id)

    def active_stream_ids(self) -> set[str]:
        with self._lock:
            return {
                sid for sid, worker in self._streams.items() if worker.is_running
            }

    def stop_stream(self, stream_id: str) -> StreamWorker:
        with self._lock:
            worker = self._streams.get(stream_id)
            if not worker:
                raise NotFoundError(f"No stream found with id {stream_id}")
            worker.stop()
            return worker

    def shutdown_all(self) -> None:
        """Stop all running stream workers during application shutdown."""
        logger.info("Stopping all active stream workers...")
        with self._lock:
            workers = list(self._streams.values())
        for worker in workers:
            try:
                worker.stop()
            except Exception as exc:
                logger.warning("Error stopping worker %s: %s", worker.stream_id, exc)


stream_manager = StreamManager()
