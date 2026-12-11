import {
  ApiError,
  JobResultResponse,
  PresetItem,
  ProcessRequest,
  StreamSnapshotResponse,
  StreamStartRequest,
  StreamStartResponse,
  StreamStopResponse,
  UploadResponse,
} from "./types";

const RAW_API_URL = process.env.NEXT_PUBLIC_API_URL?.trim().replace(/\/+$/, "");
const API_BASE = RAW_API_URL
  ? RAW_API_URL.endsWith("/api")
    ? RAW_API_URL
    : `${RAW_API_URL}/api`
  : "/api";
const API_TOKEN = process.env.NEXT_PUBLIC_API_TOKEN?.trim() || "";

function buildAuthHeaders(extraHeaders?: Record<string, string>): HeadersInit {
  const headers: Record<string, string> = { ...(extraHeaders ?? {}) };
  if (API_TOKEN) {
    headers.Authorization = `Bearer ${API_TOKEN}`;
  }
  return headers;
}

function appendMediaToken(url: string): string {
  if (!API_TOKEN) {
    return url;
  }
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(API_TOKEN)}`;
}

export class ApiRequestError extends Error {
  code: string;
  details?: unknown;

  constructor(error: ApiError) {
    super(error.message);
    this.name = "ApiRequestError";
    this.code = error.code;
    this.details = error.details;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let errorData: ApiError = {
      code: "UNKNOWN_ERROR",
      message: `Server returned HTTP status ${res.status}: ${res.statusText}`,
    };
    try {
      const json = await res.json();
      if (json && json.error && json.error.code) {
        errorData = json.error;
      }
    } catch {
      // Body not JSON
    }
    throw new ApiRequestError(errorData);
  }
  return res.json() as Promise<T>;
}

export async function fetchPresets(): Promise<PresetItem[]> {
  const res = await fetch(`${API_BASE}/jobs/presets`, {
    headers: buildAuthHeaders(),
  });
  return handleResponse<PresetItem[]>(res);
}

export async function uploadVideoFile(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/jobs/upload`, {
    method: "POST",
    headers: buildAuthHeaders(),
    body: formData,
  });
  return handleResponse<UploadResponse>(res);
}

export async function loadPresetJob(presetId: string): Promise<UploadResponse> {
  const res = await fetch(`${API_BASE}/jobs/upload`, {
    method: "POST",
    headers: buildAuthHeaders({
      "Content-Type": "application/json",
    }),
    body: JSON.stringify({ preset_id: presetId }),
  });
  return handleResponse<UploadResponse>(res);
}

export async function runProcessJob(
  jobId: string,
  req: ProcessRequest
): Promise<JobResultResponse> {
  const res = await fetch(`${API_BASE}/jobs/${jobId}/process`, {
    method: "POST",
    headers: buildAuthHeaders({
      "Content-Type": "application/json",
    }),
    body: JSON.stringify(req),
  });
  return handleResponse<JobResultResponse>(res);
}

export function getFrame0Url(jobId: string): string {
  return appendMediaToken(`${API_BASE}/jobs/${jobId}/frame0`);
}

export function getVideoUrl(jobId: string): string {
  return appendMediaToken(`${API_BASE}/jobs/${jobId}/video`);
}

export function getEventsCsvUrl(jobId: string): string {
  return appendMediaToken(`${API_BASE}/jobs/${jobId}/events.csv`);
}

export async function grabStreamSnapshot(
  rtspUrl: string
): Promise<StreamSnapshotResponse> {
  const res = await fetch(`${API_BASE}/streams/snapshot`, {
    method: "POST",
    headers: buildAuthHeaders({
      "Content-Type": "application/json",
    }),
    body: JSON.stringify({ rtsp_url: rtspUrl }),
  });
  return handleResponse<StreamSnapshotResponse>(res);
}

export async function startStream(
  req: StreamStartRequest
): Promise<StreamStartResponse> {
  const res = await fetch(`${API_BASE}/streams/start`, {
    method: "POST",
    headers: buildAuthHeaders({
      "Content-Type": "application/json",
    }),
    body: JSON.stringify(req),
  });
  return handleResponse<StreamStartResponse>(res);
}

export async function stopStream(streamId: string): Promise<StreamStopResponse> {
  const res = await fetch(`${API_BASE}/streams/${streamId}/stop`, {
    method: "POST",
    headers: buildAuthHeaders(),
  });
  return handleResponse<StreamStopResponse>(res);
}

export function getStreamMjpegUrl(streamId: string): string {
  return appendMediaToken(`${API_BASE}/streams/${streamId}/mjpeg`);
}

export function getStreamTelemetryWsUrl(streamId: string): string {
  let baseWsUrl: string;
  if (API_BASE.startsWith("http://")) {
    baseWsUrl = API_BASE.replace(/^http:\/\//, "ws://") + `/streams/${streamId}/telemetry`;
  } else if (API_BASE.startsWith("https://")) {
    baseWsUrl = API_BASE.replace(/^https:\/\//, "wss://") + `/streams/${streamId}/telemetry`;
  } else if (typeof window !== "undefined") {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.host;
    const cleanBase = API_BASE.startsWith("/") ? API_BASE : `/${API_BASE}`;
    baseWsUrl = `${proto}//${host}${cleanBase}/streams/${streamId}/telemetry`;
  } else {
    const cleanBase = API_BASE.startsWith("/") ? API_BASE : `/${API_BASE}`;
    baseWsUrl = `${cleanBase}/streams/${streamId}/telemetry`;
  }
  return appendMediaToken(baseWsUrl);
}

export function getStreamEventsCsvUrl(streamId: string): string {
  return appendMediaToken(`${API_BASE}/streams/${streamId}/events.csv`);
}

export function getStreamFrame0Url(streamIdOrJobId: string): string {
  return appendMediaToken(`${API_BASE}/streams/${streamIdOrJobId}/frame0`);
}

export async function fetchAuthorizedText(url: string): Promise<string | null> {
  const res = await fetch(url, { headers: buildAuthHeaders() });
  if (!res.ok) return null;
  return res.text();
}
