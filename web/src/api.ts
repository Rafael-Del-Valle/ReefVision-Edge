import type {
  Capabilities,
  CaptureDevice,
  FieldSwitchPreferences,
  MonitorStatus,
  ModelImportRecord,
  OnnxInspection,
  ModelRecord,
  PublicSettings,
  SessionRecord,
  SessionCreateOptions,
  SourceRecord,
} from "./types";

interface ApiErrorBody {
  error?: { code?: string; message?: string };
  detail?: unknown;
}

// FastAPI returns validation errors as a list. Only report the first field
// and its guidance. The rejected input can contain an entire private project.
function validationMessage(detail: unknown, projectSave: boolean) {
  if (!Array.isArray(detail)) return;
  const issue = detail.find((v) => typeof v?.msg === "string" && v.msg.trim());
  if (!issue) return;
  const location = Array.isArray(issue.loc) ? issue.loc : [];
  const last = location.at(-1);
  const field = typeof last === "string" && last !== "body"
    ? last.replaceAll("_", " ")
    : "";
  const camera = location[1] === "cameras" && Number.isInteger(location[2])
    ? `Camera ${location[2] + 1}, `
    : "";
  const label = camera + field;
  const reason: string = issue.msg.trim().replace(/^Value error, /, "");
  const guidance = label ? `${label} — ${reason}`.replace(" — Input should ", " must ") : reason;
  const sentence = guidance.replace(/^./, (letter) => letter.toUpperCase()).replace(/([^.!?])$/, "$1.");
  return projectSave
    ? `Project not saved. ${sentence} Correct the setting and try again.`
    : sentence;
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as ApiErrorBody;
      const detail = body.error?.message ?? body.detail;
      const projectSave =
        (path === "/api/projects" && init?.method === "POST") ||
        (/^\/api\/projects\/[^/]+$/.test(path) && init?.method === "PUT");
      message = typeof detail === "string" ? detail :
        validationMessage(detail, projectSave) ?? message;
    } catch {
      // Keep the status-derived fallback when the response is not JSON.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export const api = {
  models: () => request<ModelRecord[]>("/api/models"),
  importDeployment: (file: File) => {
    const body = new FormData();
    body.append("package", file);
    return request<ModelRecord>("/api/models/exchange", { method: "POST", body });
  },
  sources: () => request<SourceRecord[]>("/api/sources"),
  sessions: () => request<SessionRecord[]>("/api/sessions"),
  capabilities: () => request<Capabilities>("/api/capabilities"),
  settings: () => request<PublicSettings>("/api/settings"),
  fieldSwitchConfig: () =>
    request<FieldSwitchPreferences>("/api/field-switch/config"),
  saveFieldSwitchConfig: (preferences: FieldSwitchPreferences) =>
    request<FieldSwitchPreferences>("/api/field-switch/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(preferences),
    }),
  captureDevices: (probe = false) => request<CaptureDevice[]>("/api/capture-devices" + (probe ? "?probe=true" : "")),
  monitorStatus: () => request<MonitorStatus>("/api/monitor/status"),
  selectMonitor: (sourceId: string) =>
    request<MonitorStatus>("/api/monitor/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_id: sourceId }),
    }),
  session: (id: string) => request<SessionRecord>(`/api/sessions/${id}`),
  registerModel: async (model: File, metadata: File): Promise<ModelRecord> => {
    const body = new FormData();
    body.append("model", model);
    body.append("metadata_json", await metadata.text());
    return request<ModelRecord>("/api/models", { method: "POST", body });
  },
  inspectOnnx: async (model: File, metadata?: File) => {
    const body = new FormData();
    body.append("model", model);
    if (metadata) body.append("metadata_json", await metadata.text());
    return request<OnnxInspection>("/api/models/inspect", { method: "POST", body });
  },
  inspectModelImport: (
    checkpoint: File,
    configuration?: File,
  ): Promise<ModelImportRecord> => {
    const body = new FormData();
    body.append("checkpoint", checkpoint);
    body.append("trusted", "true");
    if (configuration) body.append("configuration", configuration);
    return request<ModelImportRecord>("/api/model-imports", {
      method: "POST",
      body,
    });
  },
  modelImport: (id: string) =>
    request<ModelImportRecord>(`/api/model-imports/${id}`),
  convertModelImport: (
    id: string,
    options: {
      modelName: string;
      confidenceThreshold: number;
      iouThreshold: number;
    },
  ) =>
    request<ModelImportRecord>(`/api/model-imports/${id}/convert`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_name: options.modelName,
        confidence_threshold: options.confidenceThreshold,
        iou_threshold: options.iouThreshold,
      }),
    }),
  importVideo: (video: File): Promise<SourceRecord> => {
    const body = new FormData();
    body.append("video", video);
    return request<SourceRecord>("/api/sources/video", {
      method: "POST",
      body,
    });
  },
  registerCamera: (device: string) =>
    request<SourceRecord>("/api/sources/camera", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device }),
    }),
  createSession: (options: SessionCreateOptions) =>
    request<SessionRecord>("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_id: options.modelId,
        source_id: options.sourceId,
        sample_every: options.sampleEvery,
        inference_profile: options.inferenceProfile,
        compute_device: options.computeDevice,
        record_data: options.recordData,
        record_monitor: options.recordMonitor,
        preview_overlays: options.previewOverlays,
        recording_overlays: options.recordingOverlays,
        enable_profiling: options.enableProfiling,
      }),
    }),
  startSession: (id: string) =>
    request<SessionRecord>(`/api/sessions/${id}/start`, { method: "POST" }),
  stopSession: (id: string) =>
    request<SessionRecord>(`/api/sessions/${id}/stop`, { method: "POST" }),
};
