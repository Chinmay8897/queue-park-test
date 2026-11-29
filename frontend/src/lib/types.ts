/**
 * TypeScript definitions mapping 1-to-1 to FastAPI Pydantic v2 job & stream schemas.
 */

export type VisionMode = "queue" | "parking_fixed" | "parking_dynamic";
export type DetectorType = "classical" | "cnn";
export type SourceInputType = "file" | "rtsp";
export type ProcessingExecutionMode = "stream" | "batch";
export type InferenceImageSize = 640 | 960 | 1280;

export interface PresetItem {
  id: string;
  name: string;
  description: string;
  mode: string;
  filename: string;
}

export interface UploadResponse {
  job_id: string;
  filename: string;
  width: number;
  height: number;
  native_fps: number;
  duration_sec: number;
  default_roi: [number, number][];
  mode_suggestion?: string | null;
}

export interface ProcessRequest {
  mode: VisionMode;
  detector?: DetectorType | null;
  roi_polygon?: [number, number][] | null;
  confirm_sec: number;
  grace_sec: number;
  initial_sec: number;
  link_dist_px?: number | null;
  track_buffer_sec: number;
  window_sec: number;
  conf?: number;
  imgsz?: InferenceImageSize;
  confirm_warn_sec?: number;
  confirm_park_sec?: number;
  stationary_only?: boolean;
}

export interface SummaryMetrics {
  arrivals: number;
  departures: number;
  initial_occupants: number;
  still_present: number;
  n_completed: number;
  mean_dwell_completed?: number | null;
  median_dwell_completed?: number | null;
  mean_age_still_present?: number | null;
  frames?: number | null;
  seconds?: number | null;
  bays?: number | null;
  detector?: string | null;
  confirm?: number | null;
  grace?: number | null;
}

export interface DwellEventRecord {
  id: number | string;
  t_arrive: number;
  t_depart?: number | null;
  dwell_sec?: number | null;
  initial: boolean;
  censored: boolean;
}

export interface TimeSeriesRecord {
  t: number;
  count: number;
  arrivals_per_min?: number | null;
  departures_per_min?: number | null;
  cum_arrivals?: number | null;
  cum_departures?: number | null;
  occupancy_pct?: number | null;
}

export interface JobResultResponse {
  job_id: string;
  mode: string;
  status: string;
  summary: SummaryMetrics;
  time_series: TimeSeriesRecord[];
  events: DwellEventRecord[];
  video_url: string;
  events_csv_url: string;
  frame0_url: string;
}

// Streaming Addendum Schemas

export interface StreamSnapshotRequest {
  rtsp_url: string;
}

export interface StreamSnapshotResponse {
  job_id: string;
  frame0_url: string;
  width: number;
  height: number;
  default_roi: [number, number][];
}

export interface StreamStartRequest {
  source_type: "rtsp" | "file";
  rtsp_url?: string | null;
  job_id?: string | null;
  mode: VisionMode;
  detector?: DetectorType | null;
  roi_polygon?: [number, number][] | null;
  confirm_sec: number;
  grace_sec: number;
  initial_sec: number;
  link_dist_px?: number | null;
  track_buffer_sec: number;
  window_sec: number;
  conf?: number;
  imgsz?: InferenceImageSize;
  confirm_warn_sec?: number;
  confirm_park_sec?: number;
  stationary_only?: boolean;
  target_fps?: number | null;
}

export interface StreamStartResponse {
  stream_id: string;
  status: string;
  mjpeg_url: string;
  telemetry_ws_url: string;
}

export interface LiveEventItem {
  id: number | string;
  t_arrive: number;
  t_depart?: number | null;
  dwell_sec?: number | null;
  type?: string;
}

export interface LiveTelemetryPacket {
  t_sec: number;
  progress_pct?: number | null;
  fps_actual: number;
  active_count: number;
  avg_active_wait_sec: number;
  arrivals_per_min?: number | null;
  departures_per_min?: number | null;
  occupied_spaces?: number | null;
  available_spaces?: number | null;
  occupancy_pct?: number | null;
  completed_total: number;
  recent_events: LiveEventItem[];
}

export interface StreamStopResponse {
  stream_id: string;
  status: string;
  frames_processed: number;
  total_seconds: number;
  summary: SummaryMetrics;
  events_csv_url: string;
}

export interface ApiError {
  code: string;
  message: string;
  details?: unknown;
}

export interface ApiErrorResponse {
  error: ApiError;
}
