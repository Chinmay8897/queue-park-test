"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  RotateCcw,
  Eye,
  EyeOff,
  Crosshair,
  Maximize2,
  Trash2,
  Info,
} from "lucide-react";
import {
  BAY_HEIGHT,
  BAY_WIDTH,
  CAR_PARK_BAY_POSITIONS,
} from "@/lib/carParkBays";
import { VisionMode } from "@/lib/types";

interface InteractiveROICanvasProps {
  frame0Url: string;
  width: number;
  height: number;
  polygon: [number, number][];
  defaultRoi: [number, number][];
  onChangePolygon: (polygon: [number, number][]) => void;
  mode: VisionMode;
}

export function InteractiveROICanvas({
  frame0Url,
  width,
  height,
  polygon,
  defaultRoi,
  onChangePolygon,
  mode,
}: InteractiveROICanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);

  const [loadedUrl, setLoadedUrl] = useState<string | null>(null);
  const imageLoaded = Boolean(frame0Url) && loadedUrl === frame0Url;
  const [draggedIndex, setDraggedIndex] = useState<number | null>(null);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [cursorPos, setCursorPos] = useState<{ x: number; y: number } | null>(null);
  const [showBayGrid, setShowBayGrid] = useState(mode === "parking_fixed");

  // Load Frame 0 background image and clear stale pixels on URL change or error
  useEffect(() => {
    if (!frame0Url) {
      imageRef.current = null;
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      imageRef.current = img;
      setLoadedUrl(frame0Url);
    };
    img.onerror = () => {
      if (cancelled) return;
      imageRef.current = null;
      setLoadedUrl(null);
    };
    img.src = frame0Url;
    return () => {
      cancelled = true;
    };
  }, [frame0Url]);

  // Keep bay grid open if switching to parking_fixed
  useEffect(() => {
    if (mode === "parking_fixed") {
      setShowBayGrid(true);
    }
  }, [mode]);

  // Translate client coordinate to native video pixel coordinate
  const getNativeCoords = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>): [number, number] => {
      const canvas = canvasRef.current;
      if (!canvas) return [0, 0];
      const rect = canvas.getBoundingClientRect();
      const scaleX = width / rect.width;
      const scaleY = height / rect.height;
      const rawX = (e.clientX - rect.left) * scaleX;
      const rawY = (e.clientY - rect.top) * scaleY;
      const x = Math.max(0, Math.min(width, Math.round(rawX)));
      const y = Math.max(0, Math.min(height, Math.round(rawY)));
      return [x, y];
    },
    [width, height]
  );

  // Find index of vertex closest to (x, y) within tolerance
  const findClosestVertex = useCallback(
    (x: number, y: number, tolerancePx = 18): number | null => {
      let closestIdx: number | null = null;
      let minDistance = Infinity;

      polygon.forEach(([vx, vy], idx) => {
        const dist = Math.hypot(vx - x, vy - y);
        if (dist <= tolerancePx && dist < minDistance) {
          minDistance = dist;
          closestIdx = idx;
        }
      });

      return closestIdx;
    },
    [polygon]
  );

  // Redraw canvas
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);

    // Draw background video frame
    if (imageRef.current && imageLoaded) {
      ctx.drawImage(imageRef.current, 0, 0, width, height);
    } else {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, width, height);
    }

    // Optional 69-bay overlay for parking_fixed
    if (showBayGrid && mode === "parking_fixed") {
      ctx.lineWidth = 1.5;
      ctx.font = "bold 10px monospace";
      CAR_PARK_BAY_POSITIONS.forEach(([bx, by], bayIdx) => {
        ctx.strokeStyle = "rgba(52, 211, 153, 0.7)"; // emerald-400
        ctx.fillStyle = "rgba(52, 211, 153, 0.08)";
        ctx.strokeRect(bx, by, BAY_WIDTH, BAY_HEIGHT);
        ctx.fillRect(bx, by, BAY_WIDTH, BAY_HEIGHT);

        ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
        ctx.fillText(`#${bayIdx}`, bx + 3, by + 13);
      });
    }

    // Draw Polygon ROI
    if (polygon.length > 0) {
      ctx.beginPath();
      ctx.moveTo(polygon[0][0], polygon[0][1]);
      for (let i = 1; i < polygon.length; i++) {
        ctx.lineTo(polygon[i][0], polygon[i][1]);
      }
      ctx.closePath();

      // Translucent yellow fill
      ctx.fillStyle = "rgba(234, 179, 8, 0.16)";
      ctx.fill();

      // Yellow border
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.5;
      ctx.stroke();

      // Vertices
      polygon.forEach(([vx, vy], idx) => {
        const isHovered = idx === hoveredIndex;
        const isDragged = idx === draggedIndex;

        ctx.beginPath();
        ctx.arc(vx, vy, isHovered || isDragged ? 8 : 6, 0, Math.PI * 2);
        ctx.fillStyle = isDragged ? "#38bdf8" : isHovered ? "#fef08a" : "#ffffff";
        ctx.fill();
        ctx.strokeStyle = "#eab308";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Vertex index label
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 11px sans-serif";
        ctx.fillText(`${idx + 1}`, vx + 8, vy - 6);
      });
    }
  }, [
    width,
    height,
    imageLoaded,
    showBayGrid,
    mode,
    polygon,
    hoveredIndex,
    draggedIndex,
  ]);

  useEffect(() => {
    draw();
  }, [draw]);

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const [x, y] = getNativeCoords(e);
    const closest = findClosestVertex(x, y);

    if (closest !== null) {
      setDraggedIndex(closest);
    } else {
      // Add new vertex
      const newPolygon: [number, number][] = [...polygon, [x, y]];
      onChangePolygon(newPolygon);
      setDraggedIndex(newPolygon.length - 1);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const [x, y] = getNativeCoords(e);
    setCursorPos({ x, y });

    if (draggedIndex !== null) {
      const updated: [number, number][] = [...polygon];
      updated[draggedIndex] = [x, y];
      onChangePolygon(updated);
    } else {
      setHoveredIndex(findClosestVertex(x, y));
    }
  };

  const handleMouseUp = () => {
    setDraggedIndex(null);
  };

  const handleDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const [x, y] = getNativeCoords(e);
    const closest = findClosestVertex(x, y);

    // Delete vertex if more than 3 vertices exist
    if (closest !== null && polygon.length > 3) {
      const updated = polygon.filter((_, idx) => idx !== closest);
      onChangePolygon(updated);
      setHoveredIndex(null);
      setDraggedIndex(null);
    }
  };

  return (
    <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
      {/* Top Bar with Controls */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Crosshair className="h-4 w-4 text-teal-400" />
            <h3 className="font-semibold text-slate-100">
              Interactive ROI Calibration Canvas
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            Click to add vertices • Drag points to reposition • Double-click a point to delete
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {mode === "parking_fixed" && (
            <button
              onClick={() => setShowBayGrid((prev) => !prev)}
              type="button"
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                showBayGrid
                  ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-300"
                  : "border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-700"
              }`}
            >
              {showBayGrid ? (
                <Eye className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <EyeOff className="h-3.5 w-3.5 text-slate-400" />
              )}
              Preview 69-bay grid
            </button>
          )}

          <button
            onClick={() => onChangePolygon(defaultRoi)}
            type="button"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-700 hover:text-slate-100"
          >
            <RotateCcw className="h-3.5 w-3.5 text-slate-400" />
            Reset default ROI
          </button>

          <button
            onClick={() => onChangePolygon([])}
            type="button"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:border-rose-900/60 hover:bg-rose-950/20"
          >
            <Trash2 className="h-3.5 w-3.5 text-rose-400" />
            Clear
          </button>
        </div>
      </div>

      {/* Responsive Canvas Container */}
      <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-slate-950 shadow-inner">
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onDoubleClick={handleDoubleClick}
          className="h-auto w-full cursor-crosshair object-contain select-none"
          style={{ maxHeight: "560px" }}
        />

        {/* Floating Telemetry Badge on Frame */}
        <div className="pointer-events-none absolute bottom-3 left-3 flex items-center gap-3 rounded-lg bg-slate-950/80 px-3 py-1.5 font-mono text-xs text-slate-300 shadow backdrop-blur-md">
          <span className="flex items-center gap-1 text-teal-400">
            <Maximize2 className="h-3 w-3" />
            {width}x{height} px
          </span>
          <span className="text-slate-600">|</span>
          <span>Polygon: {polygon.length} vertices</span>
          {cursorPos && (
            <>
              <span className="text-slate-600">|</span>
              <span className="text-slate-400">
                X: {cursorPos.x} Y: {cursorPos.y}
              </span>
            </>
          )}
        </div>
      </div>

      {mode === "parking_fixed" && (
        <div className="flex items-start gap-2 rounded-xl border border-teal-500/20 bg-teal-950/10 p-3 text-xs text-teal-300/90">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" />
          <span>
            Fixed-bay parking uses the frozen 69-bay layout from <code className="rounded bg-teal-950/50 px-1 py-0.5 font-mono text-teal-200">CarParkPos</code>.
            Toggle the grid preview above to inspect bay boundaries against Frame 0.
          </span>
        </div>
      )}
    </div>
  );
}
