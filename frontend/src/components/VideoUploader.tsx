"use client";

import React, { useRef, useState } from "react";
import {
  UploadCloud,
  FileVideo,
  Sparkles,
  CheckCircle2,
  Loader2,
  Cpu,
  Radio,
  Camera,
  Zap,
  FileDown,
} from "lucide-react";
import {
  DetectorType,
  ProcessingExecutionMode,
  SourceInputType,
  VisionMode,
} from "@/lib/types";

interface VideoUploaderProps {
  sourceType: SourceInputType;
  onSourceTypeChange: (sourceType: SourceInputType) => void;
  executionMode: ProcessingExecutionMode;
  onExecutionModeChange: (mode: ProcessingExecutionMode) => void;
  rtspUrl: string;
  onRtspUrlChange: (url: string) => void;
  onGrabSnapshot: () => Promise<void>;
  isSnapshotLoading: boolean;
  onFileUpload: (file: File) => Promise<void>;
  onLoadPreset: (presetId: string) => Promise<void>;
  mode: VisionMode;
  onModeChange: (mode: VisionMode) => void;
  detector: DetectorType;
  onDetectorChange: (detector: DetectorType) => void;
  isLoading: boolean;
  activeFilename?: string;
}

const ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];

export function VideoUploader({
  sourceType,
  onSourceTypeChange,
  executionMode,
  onExecutionModeChange,
  rtspUrl,
  onRtspUrlChange,
  onGrabSnapshot,
  isSnapshotLoading,
  onFileUpload,
  onLoadPreset,
  mode,
  onModeChange,
  detector,
  onDetectorChange,
  isLoading,
  activeFilename,
}: VideoUploaderProps) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      await onFileUpload(file);
    }
  };

  const handleFileInputChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      await onFileUpload(file);
    }
  };

  return (
    <div className="space-y-6 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
      {/* Source Selection Tabs */}
      <div className="flex border-b border-slate-800 pb-4">
        <div className="flex rounded-xl bg-slate-950 p-1 border border-slate-800/80">
          <button
            type="button"
            onClick={() => onSourceTypeChange("file")}
            className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
              sourceType === "file"
                ? "bg-slate-800 text-teal-300 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <FileVideo className="h-4 w-4" />
            Upload Video File
          </button>

          <button
            type="button"
            onClick={() => onSourceTypeChange("rtsp")}
            className={`flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-semibold transition ${
              sourceType === "rtsp"
                ? "bg-slate-800 text-rose-300 shadow-sm"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Radio className="h-4 w-4" />
            Live CCTV / Webcam
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-rose-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-rose-500"></span>
            </span>
          </button>
        </div>
      </div>

      {/* Tab 1: Recorded Video File Workflow */}
      {sourceType === "file" && (
        <div className="space-y-4">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Video File Source & Processing Mode
              </h2>
              <p className="text-xs text-slate-400">
                Upload your video or run our verified benchmark, choosing instant live streaming or batch MP4 rendering.
              </p>
            </div>
            <button
              onClick={() => onLoadPreset("carpark")}
              disabled={isLoading}
              type="button"
              className="inline-flex items-center gap-2 rounded-xl border border-teal-500/30 bg-teal-500/10 px-3.5 py-2 text-xs font-medium text-teal-300 transition hover:bg-teal-500/20 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-teal-400" />
              ) : (
                <Sparkles className="h-3.5 w-3.5 text-teal-400" />
              )}
              Load carPark.mp4 benchmark
            </button>
          </div>

          {/* Mode Switch: Stream Live vs. Batch Process */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <button
              type="button"
              onClick={() => onExecutionModeChange("stream")}
              className={`flex flex-col gap-1 rounded-xl border p-3.5 text-left transition ${
                executionMode === "stream"
                  ? "border-teal-500 bg-teal-950/30 text-teal-200 shadow-sm"
                  : "border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700 hover:text-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Zap className="h-4 w-4 text-teal-400" />
                  <span className="text-sm font-semibold text-slate-100">
                    Stream Live (Instant Preview & Long Videos)
                  </span>
                </div>
                {executionMode === "stream" && (
                  <CheckCircle2 className="h-4 w-4 text-teal-400" />
                )}
              </div>
              <p className="text-xs text-slate-400">
                Low memory non-blocking worker with live MJPEG feed and real-time 1s WebSocket telemetry.
              </p>
            </button>

            <button
              type="button"
              onClick={() => onExecutionModeChange("batch")}
              className={`flex flex-col gap-1 rounded-xl border p-3.5 text-left transition ${
                executionMode === "batch"
                  ? "border-teal-500 bg-teal-950/30 text-teal-200 shadow-sm"
                  : "border-slate-800 bg-slate-950/40 text-slate-400 hover:border-slate-700 hover:text-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <FileDown className="h-4 w-4 text-teal-400" />
                  <span className="text-sm font-semibold text-slate-100">
                    Batch Process (Downloadable MP4)
                  </span>
                </div>
                {executionMode === "batch" && (
                  <CheckCircle2 className="h-4 w-4 text-teal-400" />
                )}
              </div>
              <p className="text-xs text-slate-400">
                Transcodes and renders full CFR H.264 video with complete post-processed events.
              </p>
            </button>
          </div>

          {/* Drag & Drop Upload Dropzone */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`group relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition ${
              isDragging
                ? "border-teal-400 bg-teal-950/30"
                : "border-slate-700/80 bg-slate-950/40 hover:border-slate-600 hover:bg-slate-950/60"
            } ${isLoading ? "pointer-events-none opacity-60" : ""}`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={ALLOWED_EXTENSIONS.join(",")}
              onChange={handleFileInputChange}
              className="hidden"
            />

            <div className="mb-2.5 rounded-full bg-slate-800/80 p-3 text-teal-400 transition group-hover:scale-105 group-hover:text-teal-300">
              {isLoading ? (
                <Loader2 className="h-5 w-5 animate-spin" />
              ) : (
                <UploadCloud className="h-5 w-5" />
              )}
            </div>

            {activeFilename ? (
              <div className="flex items-center gap-2 text-sm font-medium text-emerald-400">
                <FileVideo className="h-4 w-4 shrink-0" />
                <span>Loaded file: {activeFilename}</span>
              </div>
            ) : (
              <div>
                <p className="text-sm font-medium text-slate-200">
                  Drag video file here or click to browse
                </p>
                <p className="mt-0.5 text-xs text-slate-400">
                  Supports MP4, AVI, MOV, MKV, or WEBM up to 500 MB
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Tab 2: Live CCTV / Webcam (RTSP) Workflow */}
      {sourceType === "rtsp" && (
        <div className="space-y-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Live CCTV Stream & Webcam Calibration
            </h2>
            <p className="text-xs text-slate-400">
              Connect to an RTSP IP camera or local USB webcam. Grab a snapshot frame to calibrate your Region of Interest before launching live analytics.
            </p>
          </div>

          <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 p-4 space-y-4">
            <div className="space-y-2">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Stream Address or Camera ID
              </label>
              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  type="text"
                  placeholder="rtsp://admin:pass@192.168.1.100:554/stream1 or 0 for USB webcam"
                  value={rtspUrl}
                  onChange={(e) => onRtspUrlChange(e.target.value)}
                  className="flex-1 rounded-xl border border-slate-800 bg-slate-900/90 px-4 py-2.5 text-sm text-slate-100 placeholder-slate-500 focus:border-rose-500 focus:outline-none font-mono"
                />

                <button
                  onClick={onGrabSnapshot}
                  disabled={!rtspUrl.trim() || isSnapshotLoading}
                  type="button"
                  className="inline-flex items-center justify-center gap-2 rounded-xl bg-rose-500/20 border border-rose-500/40 px-5 py-2.5 text-xs font-semibold text-rose-300 transition hover:bg-rose-500/30 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isSnapshotLoading ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin text-rose-400" />
                      Grabbing Snapshot...
                    </>
                  ) : (
                    <>
                      <Camera className="h-4 w-4 text-rose-400" />
                      Grab Snapshot Frame
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Quick helper pills */}
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span>Presets:</span>
              <button
                type="button"
                onClick={() => onRtspUrlChange("0")}
                className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 text-slate-300 transition hover:border-slate-700 hover:text-teal-300"
              >
                Local Webcam (`0`)
              </button>
              <button
                type="button"
                onClick={() => onRtspUrlChange("")}
                className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 text-slate-400 transition hover:border-slate-700 hover:text-slate-200"
              >
                Clear
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Task Mode Selector */}
      <div className="space-y-2">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Analytics Task Mode
        </div>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <button
            type="button"
            onClick={() => {
              onModeChange("queue");
            }}
            className={`flex flex-col gap-1 rounded-xl border p-4 text-left transition ${
              mode === "queue"
                ? "border-teal-500 bg-teal-950/20 text-teal-300 shadow-sm"
                : "border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">Pedestrian Queue</span>
              {mode === "queue" && <CheckCircle2 className="h-4 w-4 text-teal-400" />}
            </div>
            <span className="text-xs text-slate-400">
              YOLOv11m + ByteTrack with foot-anchor polygon wait timing
            </span>
          </button>

          <button
            type="button"
            onClick={() => {
              onModeChange("parking_fixed");
            }}
            className={`flex flex-col gap-1 rounded-xl border p-4 text-left transition ${
              mode === "parking_fixed"
                ? "border-teal-500 bg-teal-950/20 text-teal-300 shadow-sm"
                : "border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">Overhead Fixed-Bay Parking</span>
              {mode === "parking_fixed" && (
                <CheckCircle2 className="h-4 w-4 text-teal-400" />
              )}
            </div>
            <span className="text-xs text-slate-400">
              69-bay lot using classical texture thresholding or OccupancyCNN
            </span>
          </button>

          <button
            type="button"
            onClick={() => {
              onModeChange("parking_dynamic");
            }}
            className={`flex flex-col gap-1 rounded-xl border p-4 text-left transition ${
              mode === "parking_dynamic"
                ? "border-teal-500 bg-teal-950/20 text-teal-300 shadow-sm"
                : "border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-700"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">Angled Parking Zone</span>
              {mode === "parking_dynamic" && (
                <CheckCircle2 className="h-4 w-4 text-teal-400" />
              )}
            </div>
            <span className="text-xs text-slate-400">
              YOLOv11m vehicle tracking with 1280px ROI overlap & stationarity filter
            </span>
          </button>
        </div>
      </div>

      {/* Detector Selection (for parking_fixed) */}
      {mode === "parking_fixed" && (
        <div className="flex flex-col gap-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Cpu className="h-3.5 w-3.5 text-teal-400" />
            Bay Classification Model
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label
              className={`flex cursor-pointer items-center justify-between rounded-lg border px-4 py-3 text-sm transition ${
                detector === "classical"
                  ? "border-teal-500 bg-teal-950/30 text-teal-200"
                  : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700"
              }`}
            >
              <div className="flex flex-col">
                <span className="font-medium text-slate-100">Classical Pixel Heuristic</span>
                <span className="text-xs text-slate-400">
                  Adaptive Gaussian threshold (900 non-zero px)
                </span>
              </div>
              <input
                type="radio"
                name="detector"
                value="classical"
                checked={detector === "classical"}
                onChange={() => onDetectorChange("classical")}
                className="text-teal-500 focus:ring-teal-400"
              />
            </label>

            <label
              className={`flex cursor-pointer items-center justify-between rounded-lg border px-4 py-3 text-sm transition ${
                detector === "cnn"
                  ? "border-teal-500 bg-teal-950/30 text-teal-200"
                  : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700"
              }`}
            >
              <div className="flex flex-col">
                <span className="font-medium text-slate-100">Trained OccupancyCNN</span>
                <span className="text-xs text-slate-400">
                  Batched PyTorch ConvNet (occupancy_cnn.pt)
                </span>
              </div>
              <input
                type="radio"
                name="detector"
                value="cnn"
                checked={detector === "cnn"}
                onChange={() => onDetectorChange("cnn")}
                className="text-teal-500 focus:ring-teal-400"
              />
            </label>
          </div>
        </div>
      )}
    </div>
  );
}
