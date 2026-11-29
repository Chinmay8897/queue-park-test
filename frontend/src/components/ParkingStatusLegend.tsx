"use client";

import React from "react";

interface ParkingStatusLegendProps {
  confirmWarnSec?: number;
  confirmParkSec?: number;
}

export function ParkingStatusLegend({
  confirmWarnSec = 5,
  confirmParkSec = 15,
}: ParkingStatusLegendProps) {
  const warnLabel = Number.isInteger(confirmWarnSec)
    ? `${confirmWarnSec}`
    : confirmWarnSec.toFixed(1);
  const parkLabel = Number.isInteger(confirmParkSec)
    ? `${confirmParkSec}`
    : confirmParkSec.toFixed(1);

  return (
    <div
      className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-xl border border-slate-800/90 bg-slate-950/70 px-3 py-2 text-[11px] font-medium text-slate-300"
      aria-label="Dynamic parking bounding box status color legend"
    >
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-blue-500 ring-2 ring-blue-500/30" />
        <span className="text-blue-300">Blue: Moving</span>
      </span>
      <span className="text-slate-600">|</span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-slate-400 ring-2 ring-slate-400/30" />
        <span className="text-slate-300">Grey: 0–{warnLabel}s Pause</span>
      </span>
      <span className="text-slate-600">|</span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-amber-400 ring-2 ring-amber-400/30" />
        <span className="text-amber-300">
          Amber: {warnLabel}–{parkLabel}s Confirming
        </span>
      </span>
      <span className="text-slate-600">|</span>
      <span className="inline-flex items-center gap-1.5">
        <span className="h-2.5 w-2.5 rounded-full bg-emerald-400 ring-2 ring-emerald-400/30" />
        <span className="text-emerald-300">Green: Parked (≥{parkLabel}s)</span>
      </span>
    </div>
  );
}
