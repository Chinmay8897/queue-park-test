"""Scale-normalized temporal stationarity filter with hysteresis for dynamic parking zones."""
import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

TrackStatus = Literal["moving", "initial_pause", "confirming", "parked"]


@dataclass(frozen=True)
class TrackStationarityInfo:
    """Per-track stationarity evaluation snapshot for a single frame."""

    status: TrackStatus
    is_stationary: bool
    speed: float
    stationary_sec: float
    cx: float
    cy: float


@dataclass
class _TrackState:
    """Mutable sliding-window and hysteresis state for one track ID."""

    history: deque[tuple[float, float, float, float]]  # (t, cx, cy, box_diag)
    is_stationary: bool
    stationary_since: float | None
    high_speed_since: float | None
    last_seen: float


class StationarityFilter:
    """Filters moving vehicles from stationary vehicles using scale-normalized speed and hysteresis.

    - Maintains a sliding time window (`window_sec=2.0`) of `(t, cx, cy, box_diag)` per `track_id`.
    - Computes scale-normalized speed: `dist(p_now, p_old) / max(box_diag, 1.0)`.
    - Uses hysteresis: enters stationary below `enter_thresh` (`0.06`), exits only when speed
      stays above `exit_thresh` (`0.14`) sustained across `exit_sustain_sec` (`2.0s`).
    - Warm-starts tracks first seen at `t <= initial_sec` as stationary immediately so `DwellEngine`
      initial occupant tagging remains accurate.
    """

    def __init__(
        self,
        window_sec: float = 2.0,
        enter_thresh: float = 0.06,
        exit_thresh: float = 0.14,
        exit_sustain_sec: float = 2.0,
        initial_sec: float = 1.0,
        confirm_warn_sec: float = 5.0,
        confirm_park_sec: float = 15.0,
        grace_sec: float = 2.0,
    ) -> None:
        self.window_sec = float(window_sec)
        self.enter_thresh = float(enter_thresh)
        self.exit_thresh = float(exit_thresh)
        self.exit_sustain_sec = float(exit_sustain_sec)
        self.initial_sec = float(initial_sec)
        self.confirm_warn_sec = float(confirm_warn_sec)
        self.confirm_park_sec = float(confirm_park_sec)
        self.grace_sec = float(grace_sec)
        self._tracks: dict[int, _TrackState] = {}

    def reset(self) -> None:
        """Clear all tracked temporal state."""
        self._tracks.clear()

    def _status_for_state(self, state: _TrackState, t: float) -> tuple[TrackStatus, float]:
        if not state.is_stationary:
            return "moving", 0.0
        t_start = state.stationary_since if state.stationary_since is not None else t
        stationary_sec = max(0.0, t - t_start)
        if stationary_sec >= self.confirm_park_sec:
            return "parked", stationary_sec
        if stationary_sec >= self.confirm_warn_sec:
            return "confirming", stationary_sec
        return "initial_pause", stationary_sec

    def update(
        self,
        t: float,
        tracks: dict[int, tuple[float, float, float, float]],
    ) -> tuple[dict[int, tuple[float, float]], dict[int, TrackStationarityInfo]]:
        """Update filter state for frame at timestamp `t` (seconds).

        Args:
            t: Current frame timestamp in seconds.
            tracks: Mapping of `{track_id: (x1, y1, x2, y2)}` bounding boxes inside the ROI.

        Returns:
            Tuple of:
              - `stationary_obs`: `{track_id: (cx, cy)}` containing ONLY currently stationary tracks
                for `DwellEngine.update(t, obs)`.
              - `track_info`: `{track_id: TrackStationarityInfo}` for all tracks observed on this frame.
        """
        # Evict tracks absent beyond grace_sec so memory remains bounded on 24/7 streams
        stale_ids = [
            tid for tid, st in self._tracks.items() if t - st.last_seen > self.grace_sec
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        stationary_obs: dict[int, tuple[float, float]] = {}
        track_info: dict[int, TrackStationarityInfo] = {}

        for tid, bbox in tracks.items():
            x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            box_w = max(0.0, x2 - x1)
            box_h = max(0.0, y2 - y1)
            box_diag = math.hypot(box_w, box_h)

            state = self._tracks.get(tid)
            if state is None:
                warm_start = t <= self.initial_sec
                state = _TrackState(
                    history=deque([(t, cx, cy, box_diag)]),
                    is_stationary=warm_start,
                    stationary_since=t if warm_start else None,
                    high_speed_since=None,
                    last_seen=t,
                )
                self._tracks[tid] = state
                speed = 0.0
            else:
                state.last_seen = t
                # Append monotonically; if non-monotonic repeat occurs, keep latest sample aligned
                if not state.history or t >= state.history[-1][0]:
                    state.history.append((t, cx, cy, box_diag))
                else:
                    state.history[-1] = (t, cx, cy, box_diag)

                # Keep newest sample at index 0 that is at least window_sec old (within 1e-6 eps)
                while (
                    len(state.history) > 1
                    and (t - state.history[1][0]) >= self.window_sec - 1e-6
                ):
                    state.history.popleft()

                t_old, old_cx, old_cy, _ = state.history[0]
                disp = math.hypot(cx - old_cx, cy - old_cy)
                speed = disp / max(box_diag, 1.0)
                window_filled = (t - t_old) >= self.window_sec - 1e-6

                if state.is_stationary:
                    if speed > self.exit_thresh:
                        if state.high_speed_since is None:
                            state.high_speed_since = t
                        elif (t - state.high_speed_since) >= self.exit_sustain_sec - 1e-6:
                            state.is_stationary = False
                            state.stationary_since = None
                            state.high_speed_since = None
                    else:
                        state.high_speed_since = None
                else:
                    if window_filled and speed < self.enter_thresh:
                        state.is_stationary = True
                        state.stationary_since = t
                        state.high_speed_since = None

            status, stationary_sec = self._status_for_state(state, t)
            if state.is_stationary:
                stationary_obs[tid] = (cx, cy)

            track_info[tid] = TrackStationarityInfo(
                status=status,
                is_stationary=state.is_stationary,
                speed=speed,
                stationary_sec=stationary_sec,
                cx=cx,
                cy=cy,
            )

        return stationary_obs, track_info
