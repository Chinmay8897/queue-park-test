"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Layers,
  Sparkles,
  ArrowRight,
  RotateCcw,
  CheckCircle2,
} from "lucide-react";
import { AnnotatedVideoPlayer } from "@/components/AnnotatedVideoPlayer";
import { BatchProcessingProgress } from "@/components/BatchProcessingProgress";
import { ErrorBanner } from "@/components/ErrorBanner";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { InteractiveROICanvas } from "@/components/InteractiveROICanvas";
import { LiveStreamPlayer } from "@/components/LiveStreamPlayer";
import { ParameterControls } from "@/components/ParameterControls";
import { TelemetryDashboard } from "@/components/TelemetryDashboard";
import { VideoUploader } from "@/components/VideoUploader";
import {
  ApiRequestError,
  getEventsCsvUrl,
  getFrame0Url,
  getStreamEventsCsvUrl,
  getStreamFrame0Url,
  getStreamMjpegUrl,
  getStreamTelemetryWsUrl,
  getVideoUrl,
  grabStreamSnapshot,
  loadPresetJob,
  runProcessJob,
  startStream,
  stopStream,
  uploadVideoFile,
} from "@/lib/api";
import {
  ApiError,
  DetectorType,
  DwellEventRecord,
  JobResultResponse,
  LiveTelemetryPacket,
  ProcessRequest,
  ProcessingExecutionMode,
  SourceInputType,
  StreamStartResponse,
  StreamStopResponse,
  SummaryMetrics,
  TimeSeriesRecord,
  UploadResponse,
  VisionMode,
} from "@/lib/types";

export default function StudioPage() {
  // Source & Execution Modes
  const [sourceType, setSourceType] = useState<SourceInputType>("file");
  const [executionMode, setExecutionMode] =
    useState<ProcessingExecutionMode>("stream");
  const [rtspUrl, setRtspUrl] = useState<string>("");

  // Calibration & Job States
  const [activeJob, setActiveJob] = useState<UploadResponse | null>(null);
  const [activeResult, setActiveResult] = useState<JobResultResponse | null>(null);
  const [activeStream, setActiveStream] = useState<StreamStartResponse | null>(null);
  const [streamStopResult, setStreamStopResult] =
    useState<StreamStopResponse | null>(null);

  // Vision Pipeline Configuration
  const [mode, setMode] = useState<VisionMode>("queue");
  const [detector, setDetector] = useState<DetectorType>("classical");
  const [polygon, setPolygon] = useState<[number, number][]>([]);
  const [params, setParams] = useState<ProcessRequest>({
    mode: "queue",
    detector: "classical",
    confirm_sec: 2.0,
    grace_sec: 2.0,
    initial_sec: 1.0,
    track_buffer_sec: 2.5,
    window_sec: 60.0,
    link_dist_px: 60,
    conf: 0.15,
    imgsz: 960,
    confirm_warn_sec: 5.0,
    confirm_park_sec: 15.0,
    stationary_only: true,
  });

  // Streaming Live Telemetry States
  const [livePacket, setLivePacket] = useState<LiveTelemetryPacket | null>(null);
  const [liveTimeSeries, setLiveTimeSeries] = useState<TimeSeriesRecord[]>([]);
  const [liveEvents, setLiveEvents] = useState<DwellEventRecord[]>([]);
  const [liveSummary, setLiveSummary] = useState<SummaryMetrics>({
    arrivals: 0,
    departures: 0,
    initial_occupants: 0,
    still_present: 0,
    n_completed: 0,
    mean_dwell_completed: null,
    median_dwell_completed: null,
    mean_age_still_present: null,
    frames: 0,
    seconds: 0,
    bays: null,
  });

  // Loading & Error States
  const [isSnapshotLoading, setIsSnapshotLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isStopping, setIsStopping] = useState(false);
  const [batchStartedAt, setBatchStartedAt] = useState<number | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  // WebSocket ref for automatic cleanup
  const wsRef = useRef<WebSocket | null>(null);

  // Active stage: 1 = upload, 2 = calibrate, 3 = telemetry
  const currentStage = activeResult || activeStream ? 3 : activeJob ? 2 : 1;

  // Cleanup active WebSocket on component unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, []);

  // Handlers
  const handleFileUpload = async (file: File) => {
    setError(null);
    setIsUploading(true);
    try {
      const res = await uploadVideoFile(file);
      setActiveJob(res);
      setActiveResult(null);
      setActiveStream(null);
      setStreamStopResult(null);
      setPolygon(res.default_roi || []);

      if (res.mode_suggestion) {
        const suggested = res.mode_suggestion as VisionMode;
        setMode(suggested);
        setParams((prev) => ({
          ...prev,
          mode: suggested,
          confirm_sec: suggested === "parking_fixed" ? 1.0 : 2.0,
          imgsz: suggested === "parking_dynamic" ? 1280 : 960,
        }));
      }
    } catch (err: any) {
      if (err instanceof ApiRequestError) {
        setError({ code: err.code, message: err.message, details: err.details });
      } else {
        setError({
          code: "UPLOAD_FAILED",
          message: err?.message || "Failed to upload video file.",
        });
      }
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadPreset = async (presetId: string) => {
    setError(null);
    setIsUploading(true);
    try {
      const res = await loadPresetJob(presetId);
      setActiveJob(res);
      setActiveResult(null);
      setActiveStream(null);
      setStreamStopResult(null);
      setPolygon(res.default_roi || []);

      const targetMode: VisionMode =
        presetId === "carpark" ? "parking_fixed" : "queue";
      setMode(targetMode);
      setDetector("classical");
      setParams((prev) => ({
        ...prev,
        mode: targetMode,
        detector: "classical",
        confirm_sec: targetMode === "parking_fixed" ? 1.0 : 2.0,
        grace_sec: 2.0,
        initial_sec: 1.0,
        window_sec: 60.0,
        link_dist_px: targetMode === "parking_fixed" ? null : 60,
        track_buffer_sec: 2.5,
        conf: 0.15,
        imgsz: 960,
        confirm_warn_sec: 5.0,
        confirm_park_sec: 15.0,
        stationary_only: true,
      }));
    } catch (err: any) {
      if (err instanceof ApiRequestError) {
        setError({ code: err.code, message: err.message, details: err.details });
      } else {
        setError({
          code: "PRESET_LOAD_FAILED",
          message: err?.message || "Failed to load benchmark preset video.",
        });
      }
    } finally {
      setIsUploading(false);
    }
  };

  const handleGrabSnapshot = async () => {
    if (!rtspUrl.trim()) return;
    setError(null);
    setIsSnapshotLoading(true);
    try {
      const res = await grabStreamSnapshot(rtspUrl.trim());
      setActiveJob({
        job_id: res.job_id,
        filename: rtspUrl.trim() === "0" ? "Local Webcam (0)" : rtspUrl.trim(),
        width: res.width,
        height: res.height,
        native_fps: 25.0,
        duration_sec: 0,
        default_roi: res.default_roi,
      });
      setPolygon(res.default_roi || []);
      setActiveResult(null);
      setActiveStream(null);
      setStreamStopResult(null);
    } catch (err: any) {
      if (err instanceof ApiRequestError) {
        setError({ code: err.code, message: err.message, details: err.details });
      } else {
        setError({
          code: "SNAPSHOT_FAILED",
          message: err?.message || "Failed to grab snapshot frame from stream.",
        });
      }
    } finally {
      setIsSnapshotLoading(false);
    }
  };

  const handleModeChange = (newMode: VisionMode) => {
    setMode(newMode);
    setParams((prev) => ({
      ...prev,
      mode: newMode,
      confirm_sec: newMode === "parking_fixed" ? 1.0 : 2.0,
      confirm_warn_sec: prev.confirm_warn_sec ?? 5.0,
      confirm_park_sec: prev.confirm_park_sec ?? 15.0,
      stationary_only: prev.stationary_only ?? true,
      link_dist_px: newMode === "parking_fixed" ? null : (prev.link_dist_px ?? 60),
      track_buffer_sec: newMode === "parking_fixed" ? prev.track_buffer_sec : 2.5,
      conf: prev.conf ?? 0.15,
      imgsz: newMode === "parking_dynamic" ? 1280 : 960,
    }));
  };

  const handleRunBatchProcess = async () => {
    if (!activeJob) return;

    setError(null);
    setIsProcessing(true);
    setBatchStartedAt(Date.now());

    try {
      const payload: ProcessRequest = {
        ...params,
        mode: mode,
        detector: mode === "parking_fixed" ? detector : null,
        roi_polygon: polygon.length >= 3 ? polygon : null,
      };

      const result = await runProcessJob(activeJob.job_id, payload);
      setActiveResult(result);
      setActiveStream(null);
    } catch (err: any) {
      if (err instanceof ApiRequestError) {
        setError({ code: err.code, message: err.message, details: err.details });
      } else {
        setError({
          code: "INFERENCE_ERROR",
          message: err?.message || "Video inference pipeline encountered an error.",
        });
      }
    } finally {
      setIsProcessing(false);
      setBatchStartedAt(null);
    }
  };

  const handleStartStream = async () => {
    if (!activeJob) return;

    setError(null);
    setIsProcessing(true);

    // Close any previous WebSocket
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    try {
      const streamReq = {
        source_type: sourceType,
        rtsp_url: sourceType === "rtsp" ? rtspUrl.trim() : null,
        job_id: sourceType === "file" ? activeJob.job_id : null,
        mode: mode,
        detector: mode === "parking_fixed" ? detector : null,
        roi_polygon: polygon.length >= 3 ? polygon : null,
        confirm_sec: params.confirm_sec,
        grace_sec: params.grace_sec,
        initial_sec: params.initial_sec,
        track_buffer_sec: params.track_buffer_sec,
        window_sec: params.window_sec,
        link_dist_px: params.link_dist_px,
        conf: params.conf,
        imgsz: params.imgsz,
        confirm_warn_sec: params.confirm_warn_sec,
        confirm_park_sec: params.confirm_park_sec,
        stationary_only: params.stationary_only,
      };

      const streamRes = await startStream(streamReq);
      setActiveStream(streamRes);
      setActiveResult(null);
      setStreamStopResult(null);
      setLiveTimeSeries([]);
      setLiveEvents([]);
      setLiveSummary({
        arrivals: 0,
        departures: 0,
        initial_occupants: 0,
        still_present: 0,
        n_completed: 0,
        mean_dwell_completed: null,
        median_dwell_completed: null,
        mean_age_still_present: null,
        frames: 0,
        seconds: 0,
        bays: mode === "parking_fixed" ? 69 : null,
      });

      // Smoothly scroll to Stage 3 so user immediately sees live video player
      setTimeout(() => {
        document.getElementById("stage-3-telemetry")?.scrollIntoView({ behavior: "smooth" });
      }, 100);

      // Connect WebSocket telemetry
      const wsUrl = getStreamTelemetryWsUrl(streamRes.stream_id);
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onmessage = (event) => {
        try {
          const packet: LiveTelemetryPacket = JSON.parse(event.data);
          setLivePacket(packet);

          // Update rolling sliding-window time series (max 120 points)
          setLiveTimeSeries((prev) => {
            const newPoint: TimeSeriesRecord = {
              t: packet.t_sec,
              count:
                mode === "parking_fixed"
                  ? packet.occupied_spaces ?? packet.active_count
                  : packet.active_count,
              arrivals_per_min: packet.arrivals_per_min ?? null,
              departures_per_min: packet.departures_per_min ?? null,
              occupancy_pct: packet.occupancy_pct ?? null,
            };
            const next = [...prev, newPoint];
            return next.length > 120 ? next.slice(-120) : next;
          });

          // Update live events list
          if (packet.recent_events && packet.recent_events.length > 0) {
            setLiveEvents((prev) => {
              const map = new Map<string, DwellEventRecord>();
              for (const ev of prev) {
                map.set(`${ev.id}-${ev.t_arrive}`, ev);
              }
              for (const re of packet.recent_events) {
                const key = `${re.id}-${re.t_arrive}`;
                map.set(key, {
                  id: re.id,
                  t_arrive: re.t_arrive,
                  t_depart: re.t_depart ?? null,
                  dwell_sec: re.dwell_sec ?? null,
                  initial: re.t_arrive <= 0.05,
                  censored: re.t_depart === null,
                });
              }
              return Array.from(map.values()).sort(
                (a, b) => b.t_arrive - a.t_arrive
              );
            });
          }

          // Update live summary metrics
          setLiveSummary((prev) => ({
            ...prev,
            still_present:
              mode === "parking_fixed"
                ? packet.occupied_spaces ?? packet.active_count
                : packet.active_count,
            n_completed: packet.completed_total,
            mean_dwell_completed:
              packet.avg_active_wait_sec > 0
                ? packet.avg_active_wait_sec
                : prev.mean_dwell_completed,
            seconds: Math.round(packet.t_sec),
          }));
        } catch (e) {
          console.error("Failed to parse telemetry packet:", e);
        }
      };

      ws.onerror = (err) => {
        console.warn("WebSocket telemetry error:", err);
      };

      ws.onclose = () => {
        console.info("WebSocket telemetry closed.");
      };
    } catch (err: any) {
      if (err instanceof ApiRequestError) {
        setError({ code: err.code, message: err.message, details: err.details });
      } else {
        setError({
          code: "STREAM_START_FAILED",
          message: err?.message || "Failed to start live vision stream.",
        });
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
    } finally {
      setIsProcessing(false);
    }
  };

  const handleRunProcess = async () => {
    if (sourceType === "rtsp" || executionMode === "stream") {
      await handleStartStream();
    } else {
      await handleRunBatchProcess();
    }
  };

  const handleStopStream = async () => {
    if (!activeStream) return;
    setIsStopping(true);
    setError(null);
    try {
      const res = await stopStream(activeStream.stream_id);
      setStreamStopResult(res);
      setLiveSummary(res.summary);

      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }

      // Automatically trigger browser download of the finalized events.csv
      const csvUrl = getStreamEventsCsvUrl(activeStream.stream_id);
      const link = document.createElement("a");
      link.href = csvUrl;
      link.setAttribute("download", `stream_${activeStream.stream_id}_events.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);

      // Parse the complete events CSV to display the full historical ledger
      try {
        const csvRes = await fetch(csvUrl);
        if (csvRes.ok) {
          const csvText = await csvRes.text();
          const lines = csvText.trim().split("\n");
          if (lines.length > 1) {
            const rows: DwellEventRecord[] = [];
            for (let i = 1; i < lines.length; i++) {
              const parts = lines[i].split(",").map((p) => p.trim());
              if (parts.length >= 6) {
                rows.push({
                  id: isNaN(Number(parts[0])) ? parts[0] : Number(parts[0]),
                  t_arrive: parseFloat(parts[1]) || 0,
                  t_depart: parts[2] ? parseFloat(parts[2]) : null,
                  dwell_sec: parts[3] ? parseFloat(parts[3]) : null,
                  initial: parts[4] === "1",
                  censored: parts[5] === "1",
                });
              }
            }
            setLiveEvents(rows);
          }
        }
      } catch (csvFetchErr) {
        console.warn("Could not load events CSV for ledger:", csvFetchErr);
      }
    } catch (err: any) {
      if (err instanceof ApiRequestError) {
        setError({ code: err.code, message: err.message, details: err.details });
      } else {
        setError({
          code: "STREAM_STOP_FAILED",
          message: err?.message || "Failed to stop active vision stream.",
        });
      }
    } finally {
      setIsStopping(false);
    }
  };

  const handleResetWorkflow = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setActiveJob(null);
    setActiveResult(null);
    setActiveStream(null);
    setStreamStopResult(null);
    setLivePacket(null);
    setLiveTimeSeries([]);
    setLiveEvents([]);
    setBatchStartedAt(null);
    setError(null);
  };

  // Determine frame0 URL based on whether job is from snapshot or uploaded file
  const frame0Url = activeJob
    ? sourceType === "rtsp"
      ? getStreamFrame0Url(activeJob.job_id)
      : getFrame0Url(activeJob.job_id)
    : "";

  return (
    <ErrorBoundary>
      <main className="min-h-screen bg-slate-950 px-4 py-8 text-slate-100 sm:px-6 lg:px-12">
        <div className="mx-auto max-w-7xl space-y-8">
          {/* Top Header */}
          <header className="flex flex-col gap-4 border-b border-slate-800/80 pb-6 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="flex items-center gap-3">
                <div className="rounded-xl bg-teal-500/10 p-2.5 text-teal-400 ring-1 ring-teal-500/30">
                  <Activity className="h-6 w-6" />
                </div>
                <div>
                  <h1 className="text-xl font-bold tracking-tight text-slate-100 sm:text-2xl">
                    Queue & Parking Analytics Studio
                  </h1>
                  <p className="text-xs text-slate-400">
                    Real-time CCTV & video vision studio wrapping frozen v3.1 DwellEngine and YOLOv11m models
                  </p>
                </div>
              </div>
            </div>

            {/* Stage Progress Indicators */}
            <div className="flex items-center gap-2">
              <div
                className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-medium ${
                  currentStage === 1
                    ? "border-teal-500/50 bg-teal-950/30 text-teal-300"
                    : currentStage > 1
                    ? "border-emerald-500/30 bg-emerald-950/20 text-emerald-300"
                    : "border-slate-800 bg-slate-900/50 text-slate-500"
                }`}
              >
                {currentStage > 1 ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <span className="flex h-4 w-4 items-center justify-center rounded-full bg-teal-500/20 text-[10px]">
                    1
                  </span>
                )}
                <span>1. Source</span>
              </div>

              <ArrowRight className="h-3.5 w-3.5 text-slate-600" />

              <div
                className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-medium ${
                  currentStage === 2
                    ? "border-teal-500/50 bg-teal-950/30 text-teal-300"
                    : currentStage > 2
                    ? "border-emerald-500/30 bg-emerald-950/20 text-emerald-300"
                    : "border-slate-800 bg-slate-900/50 text-slate-500"
                }`}
              >
                {currentStage > 2 ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <span className="flex h-4 w-4 items-center justify-center rounded-full bg-teal-500/20 text-[10px]">
                    2
                  </span>
                )}
                <span>2. Calibrate ROI</span>
              </div>

              <ArrowRight className="h-3.5 w-3.5 text-slate-600" />

              <div
                className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-medium ${
                  currentStage === 3
                    ? "border-teal-500/50 bg-teal-950/30 text-teal-300"
                    : "border-slate-800 bg-slate-900/50 text-slate-500"
                }`}
              >
                <span className="flex h-4 w-4 items-center justify-center rounded-full bg-teal-500/20 text-[10px]">
                  3
                </span>
                <span>3. Live Telemetry</span>
              </div>

              {activeJob && (
                <button
                  onClick={handleResetWorkflow}
                  type="button"
                  title="Reset pipeline & start new source"
                  className="ml-2 rounded-lg border border-slate-800 bg-slate-900 p-2 text-slate-400 transition hover:border-slate-700 hover:text-slate-200"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </header>

          {/* Structured Error Banner */}
          <ErrorBanner
            error={error}
            onDismiss={() => setError(null)}
            onRetry={activeJob ? handleRunProcess : undefined}
          />

          {/* STAGE 1: Video Uploader / RTSP Setup & Configuration */}
          <section>
            <VideoUploader
              sourceType={sourceType}
              onSourceTypeChange={setSourceType}
              executionMode={executionMode}
              onExecutionModeChange={setExecutionMode}
              rtspUrl={rtspUrl}
              onRtspUrlChange={setRtspUrl}
              onGrabSnapshot={handleGrabSnapshot}
              isSnapshotLoading={isSnapshotLoading}
              onFileUpload={handleFileUpload}
              onLoadPreset={handleLoadPreset}
              mode={mode}
              onModeChange={handleModeChange}
              detector={detector}
              onDetectorChange={setDetector}
              isLoading={isUploading}
              activeFilename={activeJob?.filename}
            />
          </section>

          {/* STAGE 2: Interactive ROI Canvas & Parameter Sliders */}
          {activeJob && (
            <section className="space-y-6">
              <div className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-teal-400">
                <Layers className="h-4 w-4" />
                Step 2: Region of Interest & Engine Parameters
              </div>

              {error && (
                <ErrorBanner
                  error={error}
                  onDismiss={() => setError(null)}
                  onRetry={handleRunProcess}
                />
              )}

              <InteractiveROICanvas
                frame0Url={frame0Url}
                width={activeJob.width}
                height={activeJob.height}
                polygon={polygon}
                defaultRoi={activeJob.default_roi}
                onChangePolygon={setPolygon}
                mode={mode}
              />

              <ParameterControls
                params={params}
                onChangeParams={setParams}
                onRunProcess={handleRunProcess}
                isProcessing={isProcessing}
                mode={mode}
                executionMode={executionMode}
                sourceType={sourceType}
              />

              {/* Batch Processing Progress Bar & Timer */}
              {isProcessing && executionMode === "batch" && sourceType === "file" && (
                <BatchProcessingProgress
                  isProcessing={isProcessing}
                  durationSec={activeJob.duration_sec}
                  startedAt={batchStartedAt}
                />
              )}
            </section>
          )}

          {/* STAGE 3: Analytics Output & Verified Telemetry */}
          {(activeResult || activeStream) && activeJob && (
            <section id="stage-3-telemetry" className="space-y-6">
              <div className="flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-emerald-400">
                <Sparkles className="h-4 w-4" />
                Step 3: {activeStream ? "Live Analytics Telemetry Feed" : "Analytics Output & Verified Telemetry"}
              </div>

              {activeStream ? (
                <LiveStreamPlayer
                  streamId={activeStream.stream_id}
                  mjpegUrl={getStreamMjpegUrl(activeStream.stream_id)}
                  isRtsp={sourceType === "rtsp"}
                  fpsActual={livePacket?.fps_actual ?? 0}
                  progressPct={livePacket?.progress_pct ?? null}
                  tSec={livePacket?.t_sec ?? 0}
                  onStopStream={handleStopStream}
                  isStopping={isStopping}
                  isStopped={Boolean(streamStopResult)}
                  eventsCsvUrl={
                    streamStopResult
                      ? getStreamEventsCsvUrl(activeStream.stream_id)
                      : undefined
                  }
                  mode={mode}
                  confirmWarnSec={params.confirm_warn_sec}
                  confirmParkSec={params.confirm_park_sec}
                />
              ) : activeResult ? (
                <AnnotatedVideoPlayer
                  videoUrl={getVideoUrl(activeResult.job_id)}
                  filename={activeJob.filename}
                  durationSec={activeResult.summary.seconds}
                  fps={activeJob.native_fps}
                  mode={activeResult.mode}
                  confirmWarnSec={params.confirm_warn_sec}
                  confirmParkSec={params.confirm_park_sec}
                />
              ) : null}

              {activeStream ? (
                <TelemetryDashboard
                  summary={liveSummary}
                  timeSeries={liveTimeSeries}
                  events={liveEvents}
                  eventsCsvUrl={
                    streamStopResult
                      ? getStreamEventsCsvUrl(activeStream.stream_id)
                      : undefined
                  }
                  mode={mode}
                  isLive={!streamStopResult}
                  livePacket={livePacket}
                />
              ) : activeResult ? (
                <TelemetryDashboard
                  summary={activeResult.summary}
                  timeSeries={activeResult.time_series}
                  events={activeResult.events}
                  eventsCsvUrl={getEventsCsvUrl(activeResult.job_id)}
                  mode={mode}
                />
              ) : null}
            </section>
          )}
        </div>
      </main>
    </ErrorBoundary>
  );
}
