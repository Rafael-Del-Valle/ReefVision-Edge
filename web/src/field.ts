import { request } from "./api";
export type Prefs = {
  raw: boolean;
  annotated: boolean;
  combined: boolean;
  spatial: boolean;
  excel: boolean;
  predictions: boolean;
  events: boolean;
  timelapse: boolean;
  fps: number;
  codec: string;
  quality: number;
  width: number;
  height: number;
  segment_seconds: number;
  pre_seconds: number;
  post_seconds: number;
  timelapse_seconds: number;
  mode: string;
  schedule_start: string;
  schedule_end: string;
};
export type Cam = {
  id: string;
  name: string;
  source_id: string;
  model_id: string | null;
  confidence_threshold: number;
  iou_threshold?: number;
  inference_interval_s: number;
  compute: string;
  roi: number[] | null;
  anomaly_class?: string | null;
  recording: Partial<Prefs>;
  loop: boolean;
  media_timeline?: string | null;
  profile?: string;
  tile_width?: number;
  tile_height?: number;
  tile_overlap?: number;
  tile_overlap_y?: number | null;
  optical_medium?: string | null;
  lens?: string | null;
  operating_profile?: string;
  width?: number;
  height?: number;
  fps?: number;
  pixel_format?: "auto" | "MJPG" | "YUY2" | "YUYV" | "NV12";
};
export type Rule = {
  name: string;
  condition: string;
  minimum_confidence?: number;
  target: string;
  threshold: number;
  persistence: number;
  cooldown: number;
  severity: string;
  region?: string;
  confirmations?: number;
};
export type Project = {
  id?: string;
  archived?: boolean;
  name: string;
  cameras: Cam[];
  project_dir?: string | null;
  video_dir: string;
  excel_dir: string;
  logging_seconds: number;
  sync_seconds: number;
  finalization_delay_seconds?: number;
  archive_review_days?: number;
  free_space_mb?: number;
  latency_warning_ms?: number;
  batch_compatible_cameras?: boolean;
  batch_wait_ms?: number;
  freshness_seconds: number;
  recording: Prefs;
  rules: Rule[];
  measurements?: {
    name: string;
    operation: string;
    first: string;
    second: string;
  }[];
  regions: { name: string; points: number[][]; camera?:string; exclude?:boolean }[];
  auto_resume: boolean;
  filename_prefix: string;
};
export interface RunSummary {
  id: string;
  project_id: string;
  status: string;
  started: number;
  ended?: number;
  sync_error?: string;
}
export interface Health {
  queue_depth?: number;
  inference_fps?: number;
  inference_p50_ms?: number;
  inference_p95_ms?: number;
  latency_samples?: number;
  inference_failures?: number;
  width?: number;
  height?: number;
  capture_mode?: { backend: string | null; driver_fps: number | null; pixel_format: string | null };
  state: string;
  detail?: string;
  fps: number;
  latency_ms: number;
  dropped_frames: number;
  batched_frames?: number;
  effective_inference_interval_s?: number;
  resource_warning?: string;
  storage_warning?: string;
  recording: boolean;
  recording_error?: string;
  counts?: Record<string, number>;
  provider: string;
}
export interface Run extends RunSummary {
  timing?: {clock_jumps:number;late_predictions:number;paused_intervals:number};
  config: Project;
  cameras?: Record<string, Health>;
  sync: { pending: number; workbooks: string[]; error?: string };
  outputs: { id: string; kind: string; path: string }[];
  error?: string;
  analytics?: Record<
    string,
    {
      observations: number;
      visible: number;
      unique_tracks: number;
      mean_speed_px_s: number;
      measurements?: Record<string, number | null>;
      region_occupancy?: Record<string, number>;
      scene_comparisons?: Record<string,{status:string; reason?:string;changed_percent?:number}>;
      pose?: {
        track_id:string|null;
        landmarks:{id:string;name:string;visible:boolean;x:number|null;y:number|null;confidence:number;visibility:number}[];
      };
      nearest_centroid_px?: number | null;
    }
  >;
}
export interface FieldEvent {
  id: string;
  run: string;
  camera: string;
  ts: number;
  kind: string;
  severity: string;
  review: string;
  image: boolean;
  reference_digest?: string | null;
}
export const field = <T>(path: string, method = "GET", body?: unknown) =>
  request<T>("/api/projects" + path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
export const makeCamera = (): Cam => ({
  id: "cam-" + crypto.randomUUID().slice(0, 8),
  name: "Camera",
  source_id: "",
  model_id: null,
  confidence_threshold: 0.25,
  inference_interval_s: 0,
  compute: "auto",
  roi: null,
  recording: {},
  loop: false,
});
export const newProject = (): Project => ({
  name: "",
  cameras: [makeCamera()],
  video_dir: "",
  excel_dir: "",
  logging_seconds: 1,
  sync_seconds: 15,
  freshness_seconds: 2,
  auto_resume: false,
  filename_prefix: "",
  regions: [],
  rules: [],
  recording: {
    raw: false,
    annotated: false,
    combined: false,
    spatial: false,
    excel: true,
    predictions: false,
    events: false,
    timelapse: false,
    fps: 10,
    width: 0,
    height: 0,
    quality: 85,
    codec: "mp4v",
    segment_seconds: 300,
    pre_seconds: 3,
    post_seconds: 5,
    timelapse_seconds: 10,
    mode: "continuous",
    schedule_start: "00:00",
    schedule_end: "23:59",
  },
});
export const errorText = (e: unknown) =>
  e instanceof Error ? e.message : String(e);
