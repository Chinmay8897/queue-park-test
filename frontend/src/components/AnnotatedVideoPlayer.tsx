"use client";

import React, { useRef } from "react";
import { Film, Download, CheckCircle2, Clock, Zap } from "lucide-react";
import { ParkingStatusLegend } from "@/components/ParkingStatusLegend";

interface AnnotatedVideoPlayerProps {
  videoUrl: string;
  filename: string;
  durationSec?: number | null;
  fps?: number | null;
  mode: string;
  confirmWarnSec?: number;
  confirmParkSec?: number;
}

export function AnnotatedVideoPlayer({
  videoUrl,
  filename,
  durationSec,
  fps,
  mode,
  confirmWarnSec = 5,
  confirmParkSec = 15,
}: AnnotatedVideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null);

  return (
    <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
      {/* Top Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Film className="h-4 w-4 text-teal-400" />
            <h3 className="font-semibold text-slate-100">
              Annotated Video Playback
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            H.264 browser-compatible stream with real-time bounding boxes, ID labels, and HUD overlays.
          </p>
        </div>

        <a
          href={videoUrl}
          download={`annotated_${filename}`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/30 bg-teal-500/10 px-3 py-1.5 text-xs font-medium text-teal-300 transition hover:bg-teal-500/20"
        >
          <Download className="h-3.5 w-3.5 text-teal-400" />
          Download Annotated MP4
        </a>
      </div>

      {/* Video Container */}
      <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-slate-950 shadow-inner">
        <video
          ref={videoRef}
          src={videoUrl}
          controls
          playsInline
          className="h-auto w-full object-contain"
          style={{ maxHeight: "560px" }}
        >
          Your browser does not support the video tag.
        </video>
      </div>

      {/* Video Badges & Metadata */}
      <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-950/40 px-2.5 py-1 text-emerald-300">
          <CheckCircle2 className="h-3 w-3 text-emerald-400" />
          H.264 yuv420p (+faststart)
        </span>
        <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-slate-300">
          <Zap className="h-3 w-3 text-teal-400" />
          {fps ? `${fps} FPS Constant Rate` : "Constant Frame Rate"}
        </span>
        {durationSec && (
          <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-slate-300">
            <Clock className="h-3 w-3 text-slate-400" />
            {durationSec}s duration
          </span>
        )}
        <span className="rounded-full border border-slate-800 bg-slate-950 px-2.5 py-1 uppercase text-slate-400">
          Mode: {mode.replace("_", " ")}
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
