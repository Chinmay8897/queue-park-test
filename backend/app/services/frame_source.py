"""Unified frame ingestion abstractions for live RTSP CCTV streams and recorded video files."""
import logging
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from app.errors import InferenceExecutionError

logger = logging.getLogger("queue_parking_studio.frame_source")


def mask_credentials(url: str) -> str:
    """Mask credentials in RTSP/HTTP URLs for secure logging."""
    if not isinstance(url, str):
        return str(url)
    # Mask user:pass@ without spanning across whitespace or path slashes
    masked = re.sub(r"://([^/:@\s]+):([^/@\s]+)@", r"://***:***@", url)
    # Mask user@
    masked = re.sub(r"://([^/:@\s]+)@", r"://***@", masked)
    return masked


class BaseFrameSource(ABC):
    """Abstract base class for video frame sources."""

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None, float]:
        """Read next frame. Returns (ok, frame, t_sec)."""
        pass

    @abstractmethod
    def release(self) -> None:
        """Release underlying video capture and background resources."""
        pass

    @property
    @abstractmethod
    def is_alive(self) -> bool:
        """Whether the source is actively producing frames."""
        pass

    @property
    @abstractmethod
    def width(self) -> int:
        pass

    @property
    @abstractmethod
    def height(self) -> int:
        pass

    @property
    @abstractmethod
    def fps(self) -> float:
        pass

    @property
    @abstractmethod
    def progress_pct(self) -> float | None:
        pass


class RecordedFileSource(BaseFrameSource):
    """Sequential zero-drop reader for recorded videos with exact mathematical timestamps."""

    def __init__(self, file_path: Path | str, target_fps: float | None = None):
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise InferenceExecutionError(
                f"Video file not found: {self.file_path}"
            )

        self.cap = cv2.VideoCapture(str(self.file_path))
        if not self.cap.isOpened():
            self.cap.release()
            raise InferenceExecutionError(
                f"Could not open video file: {self.file_path}"
            )

        native_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self._fps = native_fps if native_fps > 0 else 25.0
        self._width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._frame_idx = 0
        self._is_alive = True
        self._lock = threading.Lock()
        self.target_fps = target_fps
        self._last_read_wall_time: float | None = None

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        with self._lock:
            if not self._is_alive:
                t = (self._frame_idx - 1) / self._fps if self._frame_idx > 0 else 0.0
                return False, None, t

            # Optional pacing if target_fps is explicitly configured
            if self.target_fps and self.target_fps > 0:
                now = time.monotonic()
                if self._last_read_wall_time is not None:
                    elapsed = now - self._last_read_wall_time
                    target_interval = 1.0 / self.target_fps
                    if elapsed < target_interval:
                        time.sleep(target_interval - elapsed)
                self._last_read_wall_time = time.monotonic()

            ok, frame = self.cap.read()
            if not ok or frame is None:
                self._is_alive = False
                t_final = (self._frame_idx - 1) / self._fps if self._frame_idx > 0 else 0.0
                return False, None, t_final

            t = self._frame_idx / self._fps
            self._frame_idx += 1
            return True, frame, t

    def release(self) -> None:
        with self._lock:
            self._is_alive = False
            if self.cap.isOpened():
                self.cap.release()

    @property
    def is_alive(self) -> bool:
        return self._is_alive

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def progress_pct(self) -> float | None:
        if self._total_frames <= 0:
            return None
        return min(100.0, (self._frame_idx / self._total_frames) * 100.0)


class LiveRTSPSource(BaseFrameSource):
    """Threaded latest-frame producer with TCP transport, exponential reconnect, and bounded queue."""

    def __init__(self, url: str, wait_for_first_frame: bool = True):
        self.url = url
        self.masked_url = mask_credentials(url)
        self.device_id: int | str = (
            int(url.strip()) if url.strip().isdigit() else url.strip()
        )

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        self._latest_frame: np.ndarray | None = None
        self._has_new_frame = False
        self._is_alive = True
        self._width = 1280
        self._height = 720
        self._fps = 25.0
        self._t_start: float | None = None
        self._reconnect_count = 0

        # Start producer thread
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"RTSPCapture-{self.masked_url}",
            daemon=True,
        )
        self._thread.start()

        # Wait up to 5s for first frame to initialize width/height/fps unless disabled
        if wait_for_first_frame:
            timeout = 5.0
            start = time.time()
            while time.time() - start < timeout and self._latest_frame is None:
                if not self._is_alive or self._stop_event.is_set():
                    break
                time.sleep(0.05)

    def _open_capture(self) -> cv2.VideoCapture | None:
        """Attempt to open cv2.VideoCapture with TCP transport for RTSP."""
        if isinstance(self.device_id, str):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;2000000"
            cap = cv2.VideoCapture(self.device_id, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.device_id)

        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = cap.get(cv2.CAP_PROP_FPS)
        if w > 0:
            self._width = w
        if h > 0:
            self._height = h
        if f > 0:
            self._fps = f
        return cap

    def _capture_loop(self) -> None:
        """Producer loop keeping only the latest frame and handling reconnects."""
        retry_delay = 1.0
        max_delay = 30.0
        cap: cv2.VideoCapture | None = None

        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    cap = self._open_capture()
                    if cap is None:
                        self._reconnect_count += 1
                        logger.warning(
                            "Failed to connect to %s. Reconnecting in %.1fs...",
                            self.masked_url,
                            retry_delay,
                            extra={"reconnect_count": self._reconnect_count},
                        )
                        if self._stop_event.wait(retry_delay):
                            break
                        retry_delay = min(max_delay, retry_delay * 2.0)
                        continue
                    else:
                        logger.info(
                            "Connected to RTSP stream %s",
                            self.masked_url,
                            extra={"reconnect_count": self._reconnect_count},
                        )
                        retry_delay = 1.0

                ok, frame = cap.read()
                if not ok or frame is None:
                    self._reconnect_count += 1
                    logger.warning(
                        "Frame drop/EOF on %s. Reconnecting...",
                        self.masked_url,
                        extra={"reconnect_count": self._reconnect_count},
                    )
                    cap.release()
                    cap = None
                    if self._stop_event.wait(1.0):
                        break
                    continue

                with self._cond:
                    self._latest_frame = frame
                    self._has_new_frame = True
                    self._cond.notify_all()

        except Exception as exc:
            logger.error("Error in capture thread for %s: %s", self.masked_url, exc)
        finally:
            if cap and cap.isOpened():
                cap.release()
            self._is_alive = False
            with self._cond:
                self._cond.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        with self._cond:
            while not self._has_new_frame and not self._stop_event.is_set():
                if not self._is_alive:
                    return False, None, 0.0
                if not self._cond.wait(timeout=1.0):
                    if not self._is_alive:
                        return False, None, 0.0

            if self._stop_event.is_set() and self._latest_frame is None:
                return False, None, 0.0

            frame = self._latest_frame
            self._has_new_frame = False

        if self._t_start is None:
            self._t_start = time.monotonic()
        t = time.monotonic() - self._t_start
        return True, frame, t

    def release(self) -> None:
        self._stop_event.set()
        self._is_alive = False
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() != self._thread:
            self._thread.join(timeout=2.0)

    @property
    def is_alive(self) -> bool:
        return self._is_alive

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def progress_pct(self) -> float | None:
        return None

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count
