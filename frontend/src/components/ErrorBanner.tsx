"use client";

import React from "react";
import { AlertTriangle, XCircle, RotateCcw } from "lucide-react";
import { ApiError } from "@/lib/types";

interface ErrorBannerProps {
  error: ApiError | null;
  onDismiss?: () => void;
  onRetry?: () => void;
}

export function ErrorBanner({ error, onDismiss, onRetry }: ErrorBannerProps) {
  if (!error) return null;

  return (
    <div
      role="alert"
      className="rounded-xl border border-rose-500/30 bg-rose-950/40 p-4 text-rose-200 shadow-lg backdrop-blur-sm transition-all"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
        <div className="flex-1 space-y-1">
          <div className="flex items-center gap-2">
            <span className="rounded bg-rose-900/60 px-2 py-0.5 font-mono text-xs font-semibold text-rose-300">
              {error.code || "REQUEST_FAILED"}
            </span>
            <span className="text-sm font-medium text-rose-100">
              Action could not be completed
            </span>
          </div>
          <p className="text-sm text-rose-200/90">{error.message}</p>
        </div>

        <div className="flex items-center gap-2">
          {onRetry && (
            <button
              onClick={onRetry}
              type="button"
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/40 bg-rose-900/40 px-3 py-1.5 text-xs font-medium text-rose-100 transition hover:bg-rose-900/70"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Try again
            </button>
          )}
          {onDismiss && (
            <button
              onClick={onDismiss}
              type="button"
              aria-label="Dismiss error"
              className="rounded-lg p-1 text-rose-400 transition hover:bg-rose-900/50 hover:text-rose-200"
            >
              <XCircle className="h-5 w-5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
