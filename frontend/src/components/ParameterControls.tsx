"use client";

import React from "react";
import { Sliders, Sparkles, Play, Loader2, Info, Radio } from "lucide-react";
import {
  ProcessRequest,
  ProcessingExecutionMode,
  SourceInputType,
  VisionMode,
} from "@/lib/types";

interface ParameterControlsProps {
  params: ProcessRequest;
  onChangeParams: (updater: (prev: ProcessRequest) => ProcessRequest) => void;
  onRunProcess: () => Promise<void>;
  isProcessing: boolean;
  mode: VisionMode;
  executionMode?: ProcessingExecutionMode;
  sourceType?: SourceInputType;
}

export function ParameterControls({
  params,
  onChangeParams,
  onRunProcess,
  isProcessing,
  mode,
  executionMode = "stream",
  sourceType = "file",
}: ParameterControlsProps) {
  const loadColabDefaults = () => {
    onChangeParams((prev) => ({
      ...prev,
      confirm_sec: mode === "parking_fixed" ? 1.0 : 2.0,
      grace_sec: 2.0,
      initial_sec: 1.0,
      link_dist_px: mode === "parking_fixed" ? null : 60,
      track_buffer_sec: mode === "parking_fixed" ? 1.0 : 2.5,
      window_sec: 60.0,
      conf: 0.15,
      imgsz: 864,
    }));
  };

  return (
    <div className="space-y-6 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2">
          <Sliders className="h-5 w-5 text-teal-400" />
          <h3 className="font-semibold text-slate-100">
            Spatio-Temporal Engine Calibration
          </h3>
        </div>
        <button
          onClick={loadColabDefaults}
          type="button"
          disabled={isProcessing}
          className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/30 bg-teal-500/10 px-3 py-1.5 text-xs font-medium text-teal-300 transition hover:bg-teal-500/20 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Sparkles className="h-3.5 w-3.5 text-teal-400" />
          Load frozen Colab settings
        </button>
      </div>

      {/* Sliders Grid */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
        {/* Confirm Sec */}
        <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              Confirm Time ({params.confirm_sec.toFixed(1)}s)
            </span>
            <span className="text-slate-500">confirm_sec</span>
          </div>
          <input
            type="range"
            min="0"
            max="10"
            step="0.5"
            value={params.confirm_sec}
            onChange={(e) =>
              onChangeParams((prev) => ({
                ...prev,
                confirm_sec: parseFloat(e.target.value),
              }))
            }
            className="h-2 w-full cursor-pointer accent-teal-400"
          />
          <p className="text-[11px] text-slate-400">
            Observation time before an occupant is confirmed present.
          </p>
        </div>

        {/* Grace Sec */}
        <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              Grace Period ({params.grace_sec.toFixed(1)}s)
            </span>
            <span className="text-slate-500">grace_sec</span>
          </div>
          <input
            type="range"
            min="0"
            max="10"
            step="0.5"
            value={params.grace_sec}
            onChange={(e) =>
              onChangeParams((prev) => ({
                ...prev,
                grace_sec: parseFloat(e.target.value),
              }))
            }
            className="h-2 w-full cursor-pointer accent-teal-400"
          />
          <p className="text-[11px] text-slate-400">
            Tolerance before stamping departure on temporary disappearance.
          </p>
        </div>

        {/* Initial Sec (Cold Start) */}
        <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              Cold-Start Window ({params.initial_sec.toFixed(1)}s)
            </span>
            <span className="text-slate-500">initial_sec</span>
          </div>
          <input
            type="range"
            min="0"
            max="5"
            step="0.5"
            value={params.initial_sec}
            onChange={(e) =>
              onChangeParams((prev) => ({
                ...prev,
                initial_sec: parseFloat(e.target.value),
              }))
            }
            className="h-2 w-full cursor-pointer accent-teal-400"
          />
          <p className="text-[11px] text-slate-400">
            Initial seconds where occupants are marked present at clip start.
          </p>
        </div>

        {/* Track Buffer (Queue / Dynamic) */}
        {mode !== "parking_fixed" && (
          <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Track Buffer ({params.track_buffer_sec.toFixed(1)}s)
              </span>
              <span className="text-slate-500">track_buffer_sec</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="5"
              step="0.1"
              value={params.track_buffer_sec}
              onChange={(e) =>
                onChangeParams((prev) => ({
                  ...prev,
                  track_buffer_sec: parseFloat(e.target.value),
                }))
              }
              className="h-2 w-full cursor-pointer accent-teal-400"
            />
            <p className="text-[11px] text-slate-400">
              ByteTrack temporal buffer holding lost IDs across brief occlusions.
            </p>
          </div>
        )}

        {/* Window Sec (Rolling Rates) */}
        <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              Rate Window ({params.window_sec.toFixed(0)}s)
            </span>
            <span className="text-slate-500">window_sec</span>
          </div>
          <input
            type="range"
            min="10"
            max="180"
            step="10"
            value={params.window_sec}
            onChange={(e) =>
              onChangeParams((prev) => ({
                ...prev,
                window_sec: parseFloat(e.target.value),
              }))
            }
            className="h-2 w-full cursor-pointer accent-teal-400"
          />
          <p className="text-[11px] text-slate-400">
            Sliding window width for arrival and departure rates per minute.
          </p>
        </div>

        {/* Link Dist (Spatial Relinking) */}
        {mode !== "parking_fixed" && (
          <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Spatial Re-link (
                {params.link_dist_px === null
                  ? "Disabled"
                  : `${params.link_dist_px}px`}
                )
              </span>
              <span className="text-slate-500">link_dist_px</span>
            </div>
            <div className="flex items-center gap-3">
              <input
                type="range"
                min="0"
                max="150"
                step="10"
                value={params.link_dist_px ?? 0}
                onChange={(e) => {
                  const val = parseInt(e.target.value);
                  onChangeParams((prev) => ({
                    ...prev,
                    link_dist_px: val === 0 ? null : val,
                  }));
                }}
                className="h-2 flex-1 cursor-pointer accent-teal-400"
              />
              <button
                type="button"
                onClick={() =>
                  onChangeParams((prev) => ({
                    ...prev,
                    link_dist_px: prev.link_dist_px ? null : 60,
                  }))
                }
                className="rounded border border-slate-700 bg-slate-800 px-2 py-1 text-[10px] text-slate-300 transition hover:bg-slate-700"
              >
                {params.link_dist_px === null ? "Enable" : "Disable"}
              </button>
            </div>
            <p className="text-[11px] text-slate-400">
              Maximum pixel distance to re-associate lost tracker IDs after occlusions.
            </p>
          </div>
        )}

        {/* Confidence Threshold (Queue / Dynamic) */}
        {mode !== "parking_fixed" && (
          <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Confidence Threshold ({(((params.conf ?? 0.15)) * 100).toFixed(0)}%)
              </span>
              <span className="text-slate-500">conf</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.50"
              step="0.01"
              value={params.conf ?? 0.15}
              onChange={(e) =>
                onChangeParams((prev) => ({
                  ...prev,
                  conf: parseFloat(e.target.value),
                }))
              }
              className="h-2 w-full cursor-pointer accent-teal-400"
            />
            <p className="text-[11px] text-slate-400">
              Lower threshold (15%) detects distant, shadowed, or partially occluded vehicles.
            </p>
          </div>
        )}

        {/* Inference Resolution (Queue / Dynamic) */}
        {mode !== "parking_fixed" && (
          <div className="space-y-2 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Inference Size ({params.imgsz ?? 864}px)
              </span>
              <span className="text-slate-500">imgsz</span>
            </div>
            <input
              type="range"
              min="320"
              max="1280"
              step="32"
              value={params.imgsz ?? 864}
              onChange={(e) =>
                onChangeParams((prev) => ({
                  ...prev,
                  imgsz: parseInt(e.target.value),
                }))
              }
              className="h-2 w-full cursor-pointer accent-teal-400"
            />
            <p className="text-[11px] text-slate-400">
              Native/higher resolution prevents downsampling of small distant parked cars.
            </p>
          </div>
        )}
      </div>

      {/* Action CTA Bar */}
      <div className="flex flex-col gap-4 border-t border-slate-800/80 pt-6 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <Info className="h-4 w-4 text-teal-400 shrink-0" />
          <span>
            {sourceType === "rtsp" || executionMode === "stream"
              ? "Streaming worker runs asynchronously with live MJPEG feed and real-time WebSocket telemetry."
              : "Two-pass normalization converts input to CFR (Constant Frame Rate) before inference and exports web-ready H.264."}
          </span>
        </div>

        <button
          onClick={onRunProcess}
          disabled={isProcessing}
          type="button"
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-teal-400 px-6 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-teal-500/20 transition hover:bg-teal-300 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isProcessing ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin text-slate-950" />
              {sourceType === "rtsp" || executionMode === "stream"
                ? "Connecting Stream..."
                : "Executing ML Pipeline..."}
            </>
          ) : sourceType === "rtsp" || executionMode === "stream" ? (
            <>
              <Radio className="h-4 w-4 text-slate-950" />
              Start Live Stream & Analytics
            </>
          ) : (
            <>
              <Play className="h-4 w-4 fill-slate-950 text-slate-950" />
              Run Batch Processing
            </>
          )}
        </button>
      </div>
    </div>
  );
}
