"use client";

import React, { useEffect, useState } from "react";
import { Loader2, Clock, Cpu, CheckCircle2 } from "lucide-react";

interface BatchProcessingProgressProps {
  /** Whether the batch job is currently running. */
  isProcessing: boolean;
  /** Total video duration in seconds (from UploadResponse.duration_sec). */
  durationSec: number;
  /** Timestamp (Date.now()) when processing started, or null if not started. */
  startedAt: number | null;
}

/**
 * Heuristic multiplier: processing typically takes N× video duration.
 * Short clips (<30s) process faster; longer videos process slower per second
 * due to larger model overhead. We use a conservative range.
 */
function estimateProcessingTime(videoDurationSec: number): number {
  if (videoDurationSec <= 0) return 60; // unknown duration fallback: 60s
  // For a 28-min video (~1680s), estimate ~3× real-time (5040s).
  // For a short 5s clip, estimate ~5× real-time (25s).
  const multiplier = videoDurationSec < 30 ? 5.0 : videoDurationSec < 300 ? 3.5 : 3.0;
  return Math.max(10, videoDurationSec * multiplier);
}

function formatElapsed(totalSeconds: number): string {
  const hrs = Math.floor(totalSeconds / 3600);
  const mins = Math.floor((totalSeconds % 3600) / 60);
  const secs = totalSeconds % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function BatchProcessingProgress({
  isProcessing,
  durationSec,
  startedAt,
}: BatchProcessingProgressProps) {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!isProcessing || !startedAt) {
      setElapsedSec(0);
      return;
    }

    // Immediately compute initial elapsed (handles re-renders)
    setElapsedSec(Math.floor((Date.now() - startedAt) / 1000));

    const interval = setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);

    return () => clearInterval(interval);
  }, [isProcessing, startedAt]);

  if (!isProcessing || !startedAt) return null;

  const estimatedTotal = estimateProcessingTime(durationSec);
  const rawProgress = (elapsedSec / estimatedTotal) * 100;
  // Cap at 99% — only the backend response can make it 100%
  const progressPct = Math.min(99, rawProgress);
  const isFinalizing = progressPct >= 95;

  const estimatedRemaining = Math.max(0, Math.round(estimatedTotal - elapsedSec));

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-5 shadow-xl backdrop-blur-md">
      {/* Header Row */}
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="rounded-lg bg-teal-500/10 p-2 ring-1 ring-teal-500/30">
            <Cpu className="h-4 w-4 text-teal-400" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-slate-100">
              {isFinalizing ? "Finalizing Results..." : "Batch Processing in Progress"}
            </h4>
            <p className="text-[11px] text-slate-400">
              {isFinalizing
                ? "Transcoding output video and assembling telemetry payload"
                : "Normalizing video → running inference → encoding H.264 output"}
            </p>
          </div>
        </div>

        {/* Elapsed Timer */}
        <div className="flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-950/60 px-3 py-2">
          <Clock className="h-3.5 w-3.5 text-teal-400" />
          <span className="font-mono text-sm font-semibold tabular-nums text-slate-100">
            {formatElapsed(elapsedSec)}
          </span>
        </div>
      </div>

      {/* Progress Bar */}
      <div className="relative mb-3 h-3 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-teal-500 to-emerald-400 transition-all duration-700 ease-out"
          style={{ width: `${progressPct}%` }}
        />
        {/* Animated shimmer overlay */}
        <div
          className="absolute inset-y-0 left-0 animate-pulse rounded-full bg-gradient-to-r from-transparent via-white/10 to-transparent"
          style={{ width: `${progressPct}%` }}
        />
      </div>

      {/* Stats Row */}
      <div className="flex items-center justify-between text-xs text-slate-400">
        <div className="flex items-center gap-1.5">
          {isFinalizing ? (
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
          ) : (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-teal-400" />
          )}
          <span>
            ~{Math.round(progressPct)}% estimated
          </span>
        </div>

        {durationSec > 0 && (
          <span className="text-slate-500">
            Video: {Math.round(durationSec)}s
            {!isFinalizing && estimatedRemaining > 0 && (
              <> · ~{formatElapsed(estimatedRemaining)} remaining</>
            )}
          </span>
        )}
      </div>
    </div>
  );
}
