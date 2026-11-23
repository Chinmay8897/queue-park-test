"use client";

import React, { useMemo, useState } from "react";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  Clock,
  Download,
  Filter,
  Search,
  TrendingUp,
  Users,
  Car,
  CheckCircle,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  DwellEventRecord,
  LiveTelemetryPacket,
  SummaryMetrics,
  TimeSeriesRecord,
  VisionMode,
} from "@/lib/types";

interface TelemetryDashboardProps {
  summary: SummaryMetrics;
  timeSeries: TimeSeriesRecord[];
  events: DwellEventRecord[];
  eventsCsvUrl?: string;
  mode: VisionMode;
  isLive?: boolean;
  livePacket?: LiveTelemetryPacket | null;
}

export function TelemetryDashboard({
  summary,
  timeSeries,
  events,
  eventsCsvUrl,
  mode,
  isLive = false,
  livePacket = null,
}: TelemetryDashboardProps) {
  const [searchTerm, setSearchTerm] = useState("");
  const [filterType, setFilterType] = useState<"all" | "completed" | "censored" | "initial">("all");

  const isParking = mode === "parking_fixed" || mode === "parking_dynamic";

  // Filtered Events
  const filteredEvents = useMemo(() => {
    return events.filter((e) => {
      const matchSearch = String(e.id).toLowerCase().includes(searchTerm.toLowerCase());
      if (!matchSearch) return false;

      if (filterType === "completed") return !e.censored && e.t_depart !== null;
      if (filterType === "censored") return e.censored;
      if (filterType === "initial") return e.initial;
      return true;
    });
  }, [events, searchTerm, filterType]);

  // Clean Chart Data (filter null / NaN values)
  const chartData = useMemo(() => {
    return timeSeries.map((row) => ({
      t: Number(row.t.toFixed(1)),
      count: row.count,
      occupancy_pct: row.occupancy_pct ?? null,
      arrivals_per_min:
        row.arrivals_per_min !== null && !isNaN(row.arrivals_per_min!)
          ? Number(row.arrivals_per_min!.toFixed(1))
          : null,
      departures_per_min:
        row.departures_per_min !== null && !isNaN(row.departures_per_min!)
          ? Number(row.departures_per_min!.toFixed(1))
          : null,
    }));
  }, [timeSeries]);

  return (
    <div className="space-y-8">
      {/* 1. Summary KPI Cards */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 lg:grid-cols-8">
        {/* Arrivals */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Arrivals</span>
            <ArrowDownRight className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {summary.arrivals}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isLive ? "Cumulative arrivals" : "New arrivals joined"}
          </p>
        </div>

        {/* Departures */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Departures</span>
            <ArrowUpRight className="h-4 w-4 text-rose-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {summary.departures}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isLive ? "Cumulative departures" : "Occupants departed"}
          </p>
        </div>

        {/* Initial Occupants */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Initial Present</span>
            <Users className="h-4 w-4 text-teal-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {summary.initial_occupants}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">At cold start (t0)</p>
        </div>

        {/* Still Present / Active */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{isLive ? "Live Active" : "Still Present"}</span>
            <Activity className={`h-4 w-4 ${isLive ? "animate-pulse text-emerald-400" : "text-amber-400"}`} />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {isLive && livePacket
              ? isParking
                ? livePacket.occupied_spaces ?? livePacket.active_count
                : livePacket.active_count
              : summary.still_present}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isLive ? "Currently inside zone" : "Right-censored active"}
          </p>
        </div>

        {/* Completed Stays */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Completed</span>
            <CheckCircle className="h-4 w-4 text-blue-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {isLive && livePacket ? livePacket.completed_total : summary.n_completed}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">Full stay tracked</p>
        </div>

        {/* Mean Dwell / Active Wait */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{isLive && !summary.mean_dwell_completed ? "Active Wait" : "Mean Dwell"}</span>
            <Clock className="h-4 w-4 text-teal-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-teal-300">
            {summary.mean_dwell_completed !== null && summary.mean_dwell_completed !== undefined
              ? `${summary.mean_dwell_completed.toFixed(1)}s`
              : isLive && livePacket && livePacket.avg_active_wait_sec > 0
              ? `${livePacket.avg_active_wait_sec.toFixed(1)}s`
              : "—"}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isLive && !summary.mean_dwell_completed
              ? "Average elapsed wait"
              : "Completed stays"}
          </p>
        </div>

        {/* Flow Rate / Median Dwell */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{isLive ? "Arrival Rate" : "Median Dwell"}</span>
            <TrendingUp className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-300">
            {isLive && livePacket && livePacket.arrivals_per_min !== null && livePacket.arrivals_per_min !== undefined
              ? `${livePacket.arrivals_per_min.toFixed(1)}/m`
              : summary.median_dwell_completed !== null && summary.median_dwell_completed !== undefined
              ? `${summary.median_dwell_completed.toFixed(1)}s`
              : "—"}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isLive ? "Rolling arrivals/min" : "Median stay duration"}
          </p>
        </div>

        {/* Occupancy % or Bays */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 shadow backdrop-blur-sm">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>{isParking ? (isLive ? "Occupancy %" : "Total Bays") : "Frames"}</span>
            {isParking ? (
              <Car className="h-4 w-4 text-emerald-400" />
            ) : (
              <TrendingUp className="h-4 w-4 text-slate-400" />
            )}
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {isParking
              ? isLive && livePacket && livePacket.occupancy_pct !== null && livePacket.occupancy_pct !== undefined
                ? `${livePacket.occupancy_pct.toFixed(0)}%`
                : summary.bays ?? 69
              : isLive && livePacket
              ? Math.floor(livePacket.t_sec * 25)
              : summary.frames ?? 0}
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {isParking
              ? isLive && livePacket && livePacket.available_spaces !== null && livePacket.available_spaces !== undefined
                ? `${livePacket.available_spaces} spaces free`
                : "Overhead spaces"
              : isLive && livePacket
              ? `${livePacket.t_sec.toFixed(0)}s elapsed`
              : `${summary.seconds ?? 0}s duration`}
          </p>
        </div>
      </div>

      {/* 2. Responsive Recharts Telemetry */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Chart 1: Active Count / Occupancy over Time */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="font-semibold text-slate-100">
                {isParking ? "Occupancy Timeline" : "Active Queue Length"}
              </h3>
              <p className="text-xs text-slate-400">
                {isParking
                  ? "Occupied parking bays and percentage capacity over time"
                  : "Confirmed pedestrians in queue over time"}
              </p>
            </div>
            {isLive && (
              <span className="rounded-lg border border-teal-500/30 bg-teal-950/40 px-2 py-0.5 font-mono text-[10px] text-teal-300">
                120s sliding window
              </span>
            )}
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData}>
                <defs>
                  <linearGradient id="countGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#2dd4bf" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="#2dd4bf" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.5} />
                <XAxis
                  dataKey="t"
                  stroke="#94a3b8"
                  fontSize={12}
                  unit="s"
                />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "0.75rem",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                <Area
                  type="monotone"
                  dataKey="count"
                  name={isParking ? "Occupied Bays" : "People in Queue"}
                  stroke="#2dd4bf"
                  strokeWidth={2}
                  fillOpacity={1}
                  fill="url(#countGradient)"
                />
                {isParking && (
                  <Line
                    type="monotone"
                    dataKey="occupancy_pct"
                    name="Occupancy %"
                    stroke="#fbbf24"
                    strokeWidth={1.5}
                    dot={false}
                  />
                )}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Arrivals vs Departures Rate */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="font-semibold text-slate-100">
                Flow Dynamics (Arrival & Departure Rates)
              </h3>
              <p className="text-xs text-slate-400">
                Rolling arrival and departure rates per minute
              </p>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.5} />
                <XAxis
                  dataKey="t"
                  stroke="#94a3b8"
                  fontSize={12}
                  unit="s"
                />
                <YAxis stroke="#94a3b8" fontSize={12} unit="/min" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "0.75rem",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                <Line
                  type="monotone"
                  dataKey="arrivals_per_min"
                  name="Arrivals / min"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={false}
                  connectNulls={false}
                />
                <Line
                  type="monotone"
                  dataKey="departures_per_min"
                  name="Departures / min"
                  stroke="#f43f5e"
                  strokeWidth={2}
                  dot={false}
                  connectNulls={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 3. Searchable & Filterable Events Table */}
      <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 shadow-xl backdrop-blur-md">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h3 className="font-semibold text-slate-100">Dwell Events Ledger</h3>
            <p className="text-xs text-slate-400">
              Verified spatio-temporal arrival, departure, and dwell records stamped by DwellEngine.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Search Input */}
            <div className="relative">
              <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
              <input
                type="text"
                placeholder="Search ID or bay..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="rounded-lg border border-slate-800 bg-slate-950/80 py-1.5 pl-9 pr-3 text-xs text-slate-200 placeholder-slate-500 focus:border-teal-400 focus:outline-none"
              />
            </div>

            {/* Filter Dropdown */}
            <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950/80 p-1 text-xs text-slate-300">
              <Filter className="ml-1.5 h-3.5 w-3.5 text-slate-400" />
              <select
                value={filterType}
                onChange={(e) => setFilterType(e.target.value as any)}
                aria-label="Filter events by status"
                className="bg-transparent py-0.5 pl-1 pr-2 text-xs text-slate-200 focus:outline-none"
              >
                <option value="all" className="bg-slate-900">All events</option>
                <option value="completed" className="bg-slate-900">Completed stays</option>
                <option value="censored" className="bg-slate-900">Still present</option>
                <option value="initial" className="bg-slate-900">Initial occupants</option>
              </select>
            </div>

            {/* Download CSV */}
            {eventsCsvUrl && (
              <a
                href={eventsCsvUrl}
                download="events.csv"
                className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/30 bg-teal-500/10 px-3 py-1.5 text-xs font-medium text-teal-300 transition hover:bg-teal-500/20"
              >
                <Download className="h-3.5 w-3.5 text-teal-400" />
                Download events.csv
              </a>
            )}
          </div>
        </div>

        {/* Table Container */}
        <div className="max-h-80 overflow-y-auto rounded-xl border border-slate-800/80">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-950/90 text-slate-400 backdrop-blur-sm">
              <tr className="border-b border-slate-800">
                <th className="px-4 py-3 font-semibold">
                  {isParking ? "Bay ID" : "Track ID"}
                </th>
                <th className="px-4 py-3 font-semibold">Arrived at</th>
                <th className="px-4 py-3 font-semibold">Departed at</th>
                <th className="px-4 py-3 font-semibold">Dwell Duration</th>
                <th className="px-4 py-3 font-semibold">Initial Occupant</th>
                <th className="px-4 py-3 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50 bg-slate-900/30 text-slate-300">
              {filteredEvents.length > 0 ? (
                filteredEvents.map((e, idx) => (
                  <tr
                    key={`${e.id}-${idx}`}
                    className="transition hover:bg-slate-800/30"
                  >
                    <td className="px-4 py-2.5 font-mono font-medium text-slate-200">
                      {isParking ? `#${e.id}` : `ID:${e.id}`}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-400">
                      {e.t_arrive.toFixed(2)}s
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-400">
                      {e.t_depart !== null && e.t_depart !== undefined
                        ? `${e.t_depart.toFixed(2)}s`
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5 font-mono font-semibold text-teal-300">
                      {e.dwell_sec !== null && e.dwell_sec !== undefined
                        ? `${e.dwell_sec.toFixed(2)}s`
                        : "—"}
                    </td>
                    <td className="px-4 py-2.5">
                      {e.initial ? (
                        <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                          Initial
                        </span>
                      ) : (
                        <span className="text-slate-500">New arrival</span>
                      )}
                    </td>
                    <td className="px-4 py-2.5">
                      {e.censored ? (
                        <span className="rounded bg-amber-950/50 px-2 py-0.5 text-[10px] text-amber-300">
                          Still present
                        </span>
                      ) : (
                        <span className="rounded bg-emerald-950/50 px-2 py-0.5 text-[10px] text-emerald-300">
                          Completed
                        </span>
                      )}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td
                    colSpan={6}
                    className="px-4 py-8 text-center text-xs text-slate-500"
                  >
                    No matching events found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
