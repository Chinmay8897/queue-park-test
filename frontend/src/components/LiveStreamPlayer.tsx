"use client";

import React, { useEffect, useState } from "react";
import {
  Square,
  Loader2,
  Clock,
  Gauge,
  AlertTriangle,
  CheckCircle2,
  Download,
} from "lucide-react";
import { ParkingStatusLegend } from "@/components/ParkingStatusLegend";
import { VisionMode } from "@/lib/types";

interface LiveStreamPlayerProps {
  streamId: string;
  mjpegUrl: string;
  isRtsp: boolean;
  fpsActual?: number;
  progressPct?: number | null;
  tSec?: number;
  onStopStream: () => Promise<void>;
  isStopping?: boolean;
  isStopped?: boolean;
  eventsCsvUrl?: string;
  mode?: VisionMode;
  confirmWarnSec?: number;
  confirmParkSec?: number;
}

export function LiveStreamPlayer({
  streamId,
  mjpegUrl,
  isRtsp,
  fpsActual = 0,
  progressPct = null,
  tSec = 0,
  onStopStream,
  isStopping = false,
  isStopped = false,
  eventsCsvUrl,
  mode,
  confirmWarnSec = 5,
  confirmParkSec = 15,
}: LiveStreamPlayerProps) {
  const [hasError, setHasError] = useState(false);

  useEffect(() => {
    setHasError(false);
  }, [mjpegUrl]);

  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    const ms = Math.floor((seconds % 1) * 10);
    return `${mins.toString().padStart(2, "0")}:${secs
      .toString()
      .padStart(2, "0")}.${ms}`;
  };

  return (
    <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
      {/* Header with Live Indicator & Stop Action */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            {isStopped ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-teal-500/40 bg-teal-500/10 px-3 py-1 text-xs font-semibold text-teal-300">
                <CheckCircle2 className="h-3.5 w-3.5 text-teal-400" />
                STREAM FINALIZED
              </span>
            ) : isRtsp ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/10 px-3 py-1 text-xs font-semibold text-rose-400">
                <span className="h-2 w-2 animate-ping rounded-full bg-rose-400" />
                LIVE CCTV
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-3 py-1 text-xs font-semibold text-emerald-400">
                <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-400" />
                STREAMING VIDEO
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Gauge className="h-3.5 w-3.5 text-teal-400" />
            <span className="font-mono font-medium text-slate-200">
              {isStopped ? "0.0" : fpsActual > 0 ? fpsActual.toFixed(1) : "—"} FPS
            </span>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Clock className="h-3.5 w-3.5 text-teal-400" />
            <span className="font-mono font-medium text-slate-200">
              {formatTime(tSec)}
            </span>
          </div>
        </div>

        {/* Action Controls */}
        {isStopped ? (
          <div className="flex items-center gap-2">
            {eventsCsvUrl && (
              <a
                href={eventsCsvUrl}
                download={`stream_${streamId}_events.csv`}
                className="inline-flex items-center gap-2 rounded-xl border border-teal-500/40 bg-teal-500/20 px-4 py-2 text-xs font-semibold text-teal-200 shadow-sm transition hover:bg-teal-500/30"
              >
                <Download className="h-3.5 w-3.5 text-teal-400" />
                Download events.csv
              </a>
            )}
            <span className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800/80 px-3.5 py-2 text-xs font-medium text-slate-400">
              <CheckCircle2 className="h-3.5 w-3.5 text-teal-400" />
              Stream Completed
            </span>
          </div>
        ) : (
          <button
            onClick={onStopStream}
            disabled={isStopping}
            type="button"
            className="inline-flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-xs font-semibold text-rose-300 transition hover:bg-rose-500/25 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isStopping ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin text-rose-300" />
                Finalizing & Exporting...
              </>
            ) : (
              <>
                <Square className="h-3.5 w-3.5 fill-rose-300 text-rose-300" />
                Stop Stream & Export CSV
              </>
            )}
          </button>
        )}
      </div>

      {/* Progress Bar (if recorded file streaming) */}
      {!isRtsp && progressPct !== null && progressPct !== undefined && (
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Video Stream Progress</span>
            <span className="font-mono font-medium text-teal-300">
              {isStopped ? "100.0%" : `${progressPct.toFixed(1)}%`}
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full bg-teal-400 transition-all duration-300 ease-out"
              style={{
                width: isStopped
                  ? "100%"
                  : `${Math.min(100, Math.max(0, progressPct))}%`,
              }}
            />
          </div>
        </div>
      )}

      {/* Video Viewport Container */}
      <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-slate-800 bg-slate-950 flex items-center justify-center">
        {hasError && !isStopped ? (
          <div className="flex flex-col items-center gap-2 p-6 text-center text-rose-400">
            <AlertTriangle className="h-8 w-8 text-rose-400" />
            <p className="text-sm font-semibold">Video stream connection interrupted</p>
            <p className="text-xs text-slate-400 max-w-sm">
              The MJPEG stream endpoint may have stopped or the connection timed out.
            </p>
          </div>
        ) : hasError && isStopped ? (
          <div className="flex flex-col items-center gap-3 p-8 text-center text-teal-300">
            <div className="rounded-full bg-teal-500/10 p-4 border border-teal-500/30">
              <CheckCircle2 className="h-10 w-10 text-teal-400" />
            </div>
            <div>
              <p className="text-base font-semibold text-slate-100">
                Stream Finished & Analytics Finalized
              </p>
              <p className="mt-1 text-xs text-slate-400 max-w-md">
                DwellEngine has successfully computed dwell times and flushed the complete events ledger to CSV.
              </p>
            </div>
          </div>
        ) : (
          <>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={mjpegUrl}
              alt={`Live stream ${streamId}`}
              onError={() => setHasError(true)}
              className="h-full w-full object-contain"
            />
            {isStopped && (
              <div className="absolute top-3 right-3 flex items-center gap-2 rounded-lg border border-teal-500/40 bg-slate-900/90 px-3 py-1.5 text-xs font-semibold text-teal-300 backdrop-blur-md shadow-lg">
                <CheckCircle2 className="h-3.5 w-3.5 text-teal-400" />
                Finalized at {formatTime(tSec)}
              </div>
            )}
          </>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span>
          {isStopped
            ? "Stream processing concluded. Metrics and ledger finalized."
            : "Live annotated feed running via low-latency multipart/x-mixed-replace MJPEG."}
        </span>
        <span className="font-mono text-[11px] text-slate-500">
          Stream ID: {streamId}
        </span>
      </div>

      {mode === "parking_dynamic" && (
        <ParkingStatusLegend
          confirmWarnSec={confirmWarnSec}
          confirmParkSec={confirmParkSec}
        />
      )}
    </div>
  );
}
