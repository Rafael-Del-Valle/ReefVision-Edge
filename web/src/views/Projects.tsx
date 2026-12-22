import { useEffect, useState } from "react";
import { api, request } from "../api";
import { field, makeCamera, newProject, errorText } from "../field";
import { CameraCheck } from "./StationChecks";
import type { Cam, Prefs, Project, Rule, Run } from "../field";
import type { SourceRecord, ModelRecord, CaptureDevice } from "../types";

const outputs = {
  excel: "Excel class counts",
  raw: "Raw video",
  annotated: "Annotated video",
  combined: "Combined camera view",
  spatial: "Spatial visualization",
  predictions: "Detailed predictions",
  events: "Event clips",
  timelapse: "Time-lapse",
};
const conditions = [
  "appears",
  "disappears",
  "above",
  "below",
  "change",
  "enters",
  "leaves",
  "remains",
  "movement",
  "position_change",
  "confidence",
  "coverage",
  "baseline",
  "scene_change",
  "camera_disconnect",
  "recording_failure",
  "storage_warning",
  "inference_failure",
  "anomaly",
  "spatial_change",
];
function NumberField({
  label,
  value,
  set,
  min = 0,
  step = "any",
  max,
}: {
  label: string;
  value: number;
  set: (v: number) => void;
  min?: number;
  step?: string;
  max?: number;
}) {
  return (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => set(Number(e.target.value))}
      />
    </label>
  );
}
export function Projects({
  sources,
  models,
  devices,
  onSource,
  onModels,
  onStarted,
}: {
  sources: SourceRecord[];
  models: ModelRecord[];
  devices: CaptureDevice[];
  onSource: (v: SourceRecord) => void;
  onModels: () => void;
  onStarted: (id: string) => void;
}) {
  const [projects, setProjects] = useState<Project[]>([]),
    [draft, setDraft] = useState<Project>(() => {
      try {
        const v = sessionStorage.getItem("field-project-draft");
        if (v) return JSON.parse(v) as Project;
      } catch {}
      return newProject();
    });
  const [message, setMessage] = useState(""),
    [busy, setBusy] = useState(false),
    [advanced, setAdvanced] = useState(false);
  const [source, setSource] = useState(""),
    [custom, setCustom] = useState(false);
  useEffect(() => {
    try {
      sessionStorage.setItem("field-project-draft", JSON.stringify(draft));
    } catch {}
  }, [draft]);
  const refresh = () => field<Project[]>("").then(setProjects);
  useEffect(() => {
    void refresh().catch((e) => setMessage(errorText(e)));
  }, []);
  const run = async (op: () => Promise<void>) => {
    setBusy(true);
    setMessage("");
    try {
      await op();
    } catch (e) {
      setMessage(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const update = (v: Partial<Project>) => setDraft((d) => ({ ...d, ...v }));
  const camera = (i: number, v: Partial<Cam>) =>
    setDraft((d) => ({
      ...d,
      cameras: d.cameras.map((c, n) => (n === i ? { ...c, ...v } : c)),
    }));
  const rec = (v: Partial<Prefs>) =>
    update({ recording: { ...draft.recording, ...v } });
  const rule = (i: number, v: Partial<Rule>) =>
    update({
      rules: draft.rules.map((r, n) => (i === n ? { ...r, ...v } : r)),
    });
  const open = (p: Project) => {
    setDraft(p);
    setCustom(![0, 1, 5, 10, 30, 60, 300].includes(p.logging_seconds));
    setMessage("");
  };
  const save = async () => {
    const { id, archived, ...body } = draft;
    void archived;
    const value = await field<Project>(
      id ? "/" + id : "",
      id ? "PUT" : "POST",
      body,
    );
    setDraft(value);
    await refresh();
    return value;
  };
  const folder = (key: "excel_dir" | "video_dir" | "project_dir") =>
    run(async () => {
      const { path } = await request<{ path: string | null }>(
        "/api/recovery/directory",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            purpose:
              key === "project_dir"
                ? "project"
                : key === "excel_dir"
                  ? "excel"
                  : "video",
          }),
        },
      );
      if (path) update({ [key]: path });
    });
  return (
    <section className="field-workspace">
      <header>
        <h1>Projects</h1>
        <button onClick={() => open(newProject())}>New project</button>
      </header>
      <div className="field-layout">
        <aside className="panel field-list">
          <h2>Saved projects</h2>
          {projects.length === 0 ? (
            <p>No projects saved yet.</p>
          ) : (
            projects.map((p) => (
              <button
                key={p.id}
                aria-pressed={p.id === draft.id}
                onClick={() => open(p)}
              >
                {p.name}
                <small>
                  {p.archived ? "Archived" : p.cameras.length + " camera(s)"}
                </small>
              </button>
            ))
          )}
        </aside>
        <form
          className="panel field-editor"
          onSubmit={(e) => {
            e.preventDefault();
            void run(async () => {
              await save();
              setMessage("Project saved.");
            });
          }}
        >
          <label>
            Project name
            <input
              required
              maxLength={120}
              value={draft.name}
              onChange={(e) => update({ name: e.target.value })}
            />
          </label>
          <div className="section-heading">
            <h2>Cameras and models</h2>
            <button type="button" onClick={onModels}>
              Import model
            </button>
          </div>
          {draft.cameras.map((c, i) => (
            <fieldset key={c.id}>
              <legend>{c.name || "Camera"}</legend>
              <div className="field-grid">
                <label>
                  Camera name
                  <input
                    required
                    value={c.name}
                    onChange={(e) => camera(i, { name: e.target.value })}
                  />
                </label>
                <label>
                  Source
                  <select
                    required
                    value={c.source_id}
                    onChange={(e) => camera(i, { source_id: e.target.value })}
                  >
                    <option value="">Select source</option>
                    {sources.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Model
                  <select
                    value={c.model_id ?? ""}
                    onChange={(e) => {
                      const model = models.find((m) => m.id === e.target.value);
                      const policy = model?.deployment?.metadata;
                      camera(
                        i,
                        policy && model
                          ? {
                              model_id: model.id,
                              confidence_threshold: model.confidence_threshold,
                              iou_threshold: policy.merge.iou_threshold ?? model.iou_threshold,
                              profile: policy.tiling.profile,
                              tile_width:
                                policy.tiling.tile_width ?? c.tile_width,
                              tile_height:
                                policy.tiling.tile_height ?? c.tile_height,
                              tile_overlap:
                                policy.tiling.overlap ?? c.tile_overlap,
                            }
                          : model?.anatomy
                            ? {model_id:model.id,profile:"full_frame",confidence_threshold:model.confidence_threshold}
                            : { model_id: model?.id ?? null },
                      );
                    }}
                  >
                    <option value="">Preview only</option>
                    {models.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </label>
                {draft.id && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      if (
                        !window.confirm(
                          "Restore the previous saved model and its inference settings for the next run? Unsaved project edits will be discarded.",
                        )
                      )
                        return;
                      void run(async () => {
                        const value = await field<Project>(
                          "/" + draft.id + "/cameras/" + c.id + "/rollback",
                          "POST",
                          { expected_model_id: c.model_id },
                        );
                        open(value);
                        await refresh();
                        setMessage(
                          "Previous camera model and settings restored.",
                        );
                      });
                    }}
                  >
                    Restore previous model
                  </button>
                )}
                {c.model_id &&
                models.find((v) => v.id === c.model_id)?.countable === false ? (
                  <p>Class-count logging is unavailable for this task.</p>
                ) : null}
              </div>
              <details>
              <summary>Camera settings</summary>
                {models.find((v) => v.id === c.model_id)?.anatomy && (
                  <p>ReefPose uses full-frame inference. Enable detailed predictions to retain every landmark and its visibility. Mark a frame in Monitor to share its original pixels and predictions.</p>
                )}
                <div className="field-grid">
                  <NumberField
                    label="Confidence threshold"
                    value={c.confidence_threshold}
                    set={(v) => camera(i, { confidence_threshold: v })}
                  />
                  <NumberField
                    label="IoU merge threshold"
                    value={c.iou_threshold ?? 0.45}
                    set={(v) => camera(i, { iou_threshold: v })}
                  />
                  <NumberField
                    label="Inference interval (s)"
                    value={c.inference_interval_s}
                    set={(v) => camera(i, { inference_interval_s: v })}
                  />
                  <label>
                    Compute
                    <select
                      value={c.compute}
                      onChange={(e) => camera(i, { compute: e.target.value })}
                    >
                      {["auto", "cpu", "gpu", "tensorrt"].map((v) => (
                        <option key={v}>{v}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Inference layout
                    <select
                      value={c.profile ?? "full_frame"}
                      onChange={(e) => camera(i, { profile: e.target.value })}
                    >
                      <option value="full_frame">Full frame</option>
                      <option value="thesis_tiling">
                        1920 × 1344 tiles · 40% overlap
                      </option>
                      <option value="custom_tiling">Custom tiling</option>
                    </select>
                  </label>
                  {c.profile === "custom_tiling" &&
                    (
                      ["tile_width", "tile_height", "tile_overlap"] as const
                    ).map((k, iKey) => (
                      <NumberField
                        key={k}
                        label={k.replace("_", " ")}
                        value={c[k] ?? [1920, 1344, 0.4][iKey]}
                        set={(v) => camera(i, { [k]: v })}
                      />
                    ))}
                  {c.profile === "custom_tiling" && (
                    <label>
                      Vertical overlap (blank uses horizontal)
                      <input
                        type="number"
                        min={0}
                        max={0.9}
                        step="0.01"
                        value={c.tile_overlap_y ?? ""}
                        onChange={(e) =>
                          camera(i, {
                            tile_overlap_y:
                              e.target.value === ""
                                ? null
                                : Number(e.target.value),
                          })
                        }
                      />
                    </label>
                  )}
                  <label>
                    Operating profile
                    <select
                      value={c.operating_profile ?? "balanced"}
                      onChange={(e) =>
                        camera(i, { operating_profile: e.target.value })
                      }
                    >
                      {Object.entries({
                        balanced:"Balanced monitoring · adaptive, up to 20 FPS",
                        maximum_accuracy:"Maximum accuracy · every available frame",
                        maximum_speed:"High-speed detection · latest available frame",
                        low_power:"Low-power field deployment · up to 2 FPS",
                        multi_camera:"Multi-camera · up to 10 FPS",
                        long_duration:"Long-duration recording · adaptive, up to 5 FPS",
                      }).map(([v,label]) => (
                        <option key={v} value={v}>{label}</option>
                      ))}
                    </select>
                    <small>Profiles set inference cadence. The requested interval can limit it further. Video quality, resolution and observation timing follow your settings.</small>
                  </label>
                  <label>Requested camera pixel format
                    <select value={c.pixel_format ?? "auto"} onChange={e => camera(i, { pixel_format: e.target.value as typeof c.pixel_format })}>
                      {["auto", "MJPG", "YUY2", "YUYV", "NV12"].map(x => <option key={x} value={x}>{x === "auto" ? "Automatic" : x}</option>)}
                    </select>
                  </label>
                  {(["width", "height", "fps"] as const).map((k) => (
                    <NumberField
                      key={k}
                      label={"Capture " + k + " (0 = source default)"}
                      value={c[k] ?? 0}
                      set={(v) => camera(i, { [k]: v })}
                    />
                  ))}
                  <label>
                    ROI (left, top, right, bottom; 0–1)
                    <input
                      key={c.id + "roi"}
                      defaultValue={c.roi?.join(",") ?? ""}
                      onBlur={(e) =>
                        camera(i, {
                          roi: e.target.value
                            ? e.target.value.split(",").map(Number)
                            : null,
                        })
                      }
                    />
                  </label>
                  <label>
                    Anomaly class (for anomaly-triggered clips)
                    <input
                      list="project-classes"
                      value={c.anomaly_class ?? ""}
                      onChange={(e) =>
                        camera(i, { anomaly_class: e.target.value || null })
                      }
                    />
                  </label>
                  <label>
                    Stereo operating medium
                    <select
                      value={c.optical_medium ?? ""}
                      onChange={(e) =>
                        camera(i, { optical_medium: e.target.value || null })
                      }
                    >
                      <option value="">Unspecified</option>
                      <option value="air">Air</option>
                      <option value="in_situ_water">In situ water</option>
                      <option value="aquarium_through_wall">
                        Through aquarium wall
                      </option>
                    </select>
                  </label>
                  <label>
                    Stereo lens, focus and mounting configuration
                    <input
                      maxLength={150}
                      value={c.lens ?? ""}
                      onChange={(e) =>
                        camera(i, { lens: e.target.value || null })
                      }
                    />
                  </label>
                  <label>
                    Shared media timeline, if verified
                    <input
                      value={c.media_timeline ?? ""}
                      onChange={(e) =>
                        camera(i, { media_timeline: e.target.value || null })
                      }
                    />
                  </label>
                  <label>
                    <input
                      type="checkbox"
                      checked={c.loop}
                      onChange={(e) => camera(i, { loop: e.target.checked })}
                    />
                    Loop recorded source
                  </label>
                  {(["raw", "annotated", "excel"] as const).map((k) => (
                    <label key={k}>
                      {outputs[k]} override
                      <select
                        value={
                          c.recording[k] === undefined
                            ? "inherit"
                            : String(c.recording[k])
                        }
                        onChange={(e) => {
                          const r = { ...c.recording };
                          if (e.target.value === "inherit") delete r[k];
                          else r[k] = e.target.value === "true";
                          camera(i, { recording: r });
                        }}
                      >
                        <option value="inherit">Project setting</option>
                        <option value="true">On</option>
                        <option value="false">Off</option>
                      </select>
                    </label>
                  ))}
                </div>
              </details>
              {draft.cameras.length > 1 && (
                <button
                  type="button"
                  onClick={() =>
                    update({ cameras: draft.cameras.filter((_, n) => n !== i) })
                  }
                >
                  Remove camera
                </button>
              )}
              <CameraCheck key={JSON.stringify([c,draft.video_dir,draft.excel_dir])} camera={c} project={draft} source={sources.find(s=>s.id===c.source_id)} />
            </fieldset>
          ))}
          <div className="field-actions">
            <button
              type="button"
              onClick={() =>
                update({
                  cameras: [
                    ...draft.cameras,
                    {
                      ...makeCamera(),
                      name: "Camera " + (draft.cameras.length + 1),
                    },
                  ],
                })
              }
            >
              Add camera
            </button>
          </div>
          <details>
            <summary>Register a camera or import footage</summary>
            <div className="field-grid">
              <label>
                Discovered device
                <select
                  value=""
                  onChange={(e) => {
                    const value = e.target.value;
                    if (value)
                      void run(async () =>
                        onSource(await api.registerCamera(value)),
                      );
                  }}
                >
                  <option value="">Choose device</option>
                  {devices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Camera address
                <input
                  value={source}
                  onChange={(e) => setSource(e.target.value)}
                  placeholder="RTSP URL or device identifier"
                />
              </label>
              <button
                type="button"
                disabled={!source}
                onClick={() =>
                  void run(async () =>
                    onSource(await api.registerCamera(source)),
                  )
                }
              >
                Register source
              </button>
              <label>
                Recorded video
                <input
                  type="file"
                  accept="video/*,.avi,.mkv"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f)
                      void run(async () => onSource(await api.importVideo(f)));
                  }}
                />
              </label>
            </div>
          </details>
          <h2>Save locations</h2>
          {(["project_dir", "video_dir", "excel_dir"] as const).map((k) => (
            <div className="folder-field" key={k}>
              <label>
                {k === "project_dir"
                  ? "Project directory (optional)"
                  : k === "video_dir"
                    ? "Video directory"
                    : "Excel directory"}
                <input
                  required={k !== "project_dir"}
                  value={draft[k] ?? ""}
                  onChange={(e) =>
                    update({
                      [k]:
                        k === "project_dir"
                          ? e.target.value || null
                          : e.target.value,
                    })
                  }
                />
              </label>
              <button type="button" onClick={() => void folder(k)}>
                Browse
              </button>
            </div>
          ))}
          <h2>Recording and logging</h2>
          <div className="field-checks">
            {(Object.keys(outputs) as (keyof typeof outputs)[]).map((k) => (
              <label key={k}>
                <input
                  type="checkbox"
                  checked={draft.recording[k]}
                  onChange={(e) => rec({ [k]: e.target.checked })}
                />
                {outputs[k]}
              </label>
            ))}
          </div>
          <div className="field-grid">
            <label>
              Logging frequency
              <select
                value={custom ? "custom" : draft.logging_seconds}
                onChange={(e) => {
                  setCustom(e.target.value === "custom");
                  if (e.target.value !== "custom")
                    update({ logging_seconds: Number(e.target.value) });
                }}
              >
                {[0, 1, 5, 10, 30, 60, 300].map((v) => (
                  <option key={v} value={v}>
                    {v === 0 ? "Every inference" : "Every " + v + " s"}
                  </option>
                ))}
                <option value="custom">Custom interval</option>
              </select>
            </label>
            {custom && (
              <NumberField
                label="Custom interval (s)"
                min={0.001}
                value={draft.logging_seconds}
                set={(v) => update({ logging_seconds: v })}
              />
            )}
          </div>
          <details
            open={advanced}
            onToggle={(e) => setAdvanced(e.currentTarget.open)}
          >
            <summary>Advanced recording and event rules</summary>
            <div className="field-grid">
              <label>
                Mode
                <select
                  value={draft.recording.mode}
                  onChange={(e) => rec({ mode: e.target.value })}
                >
                  {[
                    "continuous",
                    "manual",
                    "scheduled",
                    "detection",
                    "uncertainty",
                    "anomaly",
                  ].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              <label>
                Codec
                <select
                  value={draft.recording.codec}
                  onChange={(e) => rec({ codec: e.target.value })}
                >
                  {["mp4v", "MJPG", "avc1"].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              {(
                [
                  "fps",
                  "width",
                  "height",
                  "quality",
                  "segment_seconds",
                  "pre_seconds",
                  "post_seconds",
                  "timelapse_seconds",
                ] as const
              ).map((k) => (
                <NumberField
                  key={k}
                  label={k.replaceAll("_", " ")}
                  value={draft.recording[k]}
                  set={(v) => rec({ [k]: v })}
                />
              ))}
              {draft.recording.mode === "scheduled" &&
                (["schedule_start", "schedule_end"] as const).map((k) => (
                  <label key={k}>
                    {k.replace("_", " ")}
                    <input
                      type="time"
                      value={draft.recording[k]}
                      onChange={(e) => rec({ [k]: e.target.value })}
                    />
                  </label>
                ))}
              <label>
                <input
                  type="checkbox"
                  checked={draft.batch_compatible_cameras ?? false}
                  onChange={(e) =>
                    update({ batch_compatible_cameras: e.target.checked })
                  }
                />
                Batch compatible camera pairs
              </label>
              {draft.batch_compatible_cameras && (
                <NumberField
                  label="Maximum batch wait (ms)"
                  value={draft.batch_wait_ms ?? 12}
                  min={1}
                  max={50}
                  set={(v) => update({ batch_wait_ms: v })}
                />
              )}
              <NumberField
                label="Workbook sync (s)"
                min={1}
                value={draft.sync_seconds}
                set={(v) => update({ sync_seconds: v })}
              />
              <NumberField label="Finalization delay (s)" min={0} max={5} step="0.05" value={draft.finalization_delay_seconds??0.25} set={v=>update({finalization_delay_seconds:v})}/>
              <NumberField label="Storage reserve (MiB)" min={1} max={1000000} value={draft.free_space_mb??64} set={v=>update({free_space_mb:v})}/>
              <NumberField label="Review recordings after days (0 disables reminder)" max={36500} min={0} value={draft.archive_review_days??0} set={v=>update({archive_review_days:v})}/>
              <NumberField label="Latency warning p95 (ms)" min={1} max={600000} value={draft.latency_warning_ms??500} set={v=>update({latency_warning_ms:v})}/>
              <NumberField
                label="Observation freshness (s)"
                min={0.001}
                value={draft.freshness_seconds}
                set={(v) => update({ freshness_seconds: v })}
              />
              <label>
                Filename prefix
                <input
                  value={draft.filename_prefix}
                  onChange={(e) => update({ filename_prefix: e.target.value })}
                />
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={draft.auto_resume}
                  onChange={(e) => update({ auto_resume: e.target.checked })}
                />
                Resume interrupted monitoring on startup
              </label>
            </div>
            <h3>Model-derived measurements</h3>
            {(draft.measurements ?? []).map((m, i) => (
              <fieldset key={i}>
                <div className="field-grid">
                  {(["name", "first", "second"] as const).map((k) => (
                    <label key={k}>
                      {k === "name" ? "Measurement name" : k + " class"}
                      <input
                        list={k === "name" ? undefined : "project-classes"}
                        value={m[k]}
                        onChange={(e) =>
                          update({
                            measurements: draft.measurements?.map((v, n) =>
                              i === n ? { ...v, [k]: e.target.value } : v,
                            ),
                          })
                        }
                      />
                    </label>
                  ))}
                  <label>
                    Calculation
                    <select
                      value={m.operation}
                      onChange={(e) =>
                        update({
                          measurements: draft.measurements?.map((v, n) =>
                            i === n ? { ...v, operation: e.target.value } : v,
                          ),
                        })
                      }
                    >
                      {["fraction", "ratio", "sum", "difference"].map((k) => (
                        <option key={k}>{k}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    update({
                      measurements: draft.measurements?.filter(
                        (_, n) => n !== i,
                      ),
                    })
                  }
                >
                  Remove measurement
                </button>
              </fieldset>
            ))}
            <button
              type="button"
              onClick={() =>
                update({
                  measurements: [
                    ...(draft.measurements ?? []),
                    { name: "", operation: "fraction", first: "", second: "" },
                  ],
                })
              }
            >
              Add measurement
            </button>
            <h3>Regions</h3>
            <p>Normalized coordinates follow the image. Review regions and register a fresh reference after camera repositioning.</p>
            {draft.regions.map((region, i) => (
              <div key={i} className="field-grid">
                <label>
                  Region name
                  <input
                    value={region.name}
                    onChange={(e) =>
                      update({
                        regions: draft.regions.map((r, n) =>
                          i === n ? { ...r, name: e.target.value } : r,
                        ),
                      })
                    }
                  />
                </label>
                <label>
                  Camera scope<select value={region.camera ?? ""} onChange={e=>update({regions:draft.regions.map((r,n)=>n===i?{...r,camera:e.target.value}:r)})}><option value="">All cameras</option>{draft.cameras.map(c=><option value={c.id} key={c.id}>{c.name}</option>)}</select>
                </label>
                <label>Region coverage<select value={region.exclude?"outside":"inside"} onChange={e=>update({regions:draft.regions.map((r,n)=>n===i?{...r,exclude:e.target.value==="outside"}:r)})}><option value="inside">Inside polygon</option><option value="outside">Outside polygon</option></select></label>
                <label>
                  Polygon points (normalized x,y pairs)
                  <input
                    defaultValue={region.points
                      .map((p) => p.join(","))
                      .join(" ")}
                    onBlur={(e) =>
                      update({
                        regions: draft.regions.map((r, n) =>
                          i === n
                            ? {
                                ...r,
                                points: e.target.value
                                  .trim()
                                  .split(/\s+/)
                                  .map((s) => s.split(",").map(Number)),
                              }
                            : r,
                        ),
                      })
                    }
                  />
                </label>
              </div>
            ))}
            <button
              type="button"
              onClick={() =>
                update({
                  regions: [
                    ...draft.regions,
                    {
                      name: "Region " + (draft.regions.length + 1),
                      points: [
                        [0, 0],
                        [1, 0],
                        [1, 1],
                        [0, 1],
                      ],
                    },
                  ],
                })
              }
            >
              Add region
            </button>
            <h3>Event rules</h3>
            {draft.rules.map((r, i) => (
              <fieldset key={i}>
                <div className="field-grid">
                  <label>
                    Rule name
                    <input
                      value={r.name}
                      onChange={(e) => rule(i, { name: e.target.value })}
                    />
                  </label>
                  <label>
                    Condition
                    <select
                      value={r.condition}
                      onChange={(e) => rule(i, e.target.value === "scene_change" ? {condition:"scene_change",threshold:2,persistence:2,confirmations:3,target:""} : { condition: e.target.value })}
                    >
                      {conditions.map((k) => (
                        <option key={k} value={k}>{k==="position_change" ? "Position change (pixels)" : k==="scene_change" ? "Reference scene change (experimental)" : k}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Model class
                    <input
                      list="project-classes"
                      value={r.target}
                      onChange={(e) => rule(i, { target: e.target.value })}
                    />
                  </label>
                  <label>
                    Region
                    <select
                      value={r.region ?? ""}
                      onChange={(e) => rule(i, { region: e.target.value })}
                    >
                      <option value="">All regions</option>
                      {draft.regions.map((v) => (
                        <option key={v.name}>{v.name}</option>
                      ))}
                    </select>
                  </label>
                  {r.condition !== "scene_change" && <NumberField label="Minimum object confidence (0 to 1)" value={r.minimum_confidence ?? 0} set={(v) => rule(i, { minimum_confidence: v })} />}
                  {(
                    [
                      "threshold",
                      "persistence",
                      "cooldown",
                      "confirmations",
                    ] as const
                  ).map((k) => (
                    <NumberField
                      key={k}
                      label={k==="threshold" && r.condition==="scene_change"?"Changed area (% of region)":k}
                      value={r[k] ?? 1}
                      set={(v) => rule(i, { [k]: v })}
                    />
                  ))}
                  <label>
                    Severity
                    <select
                      value={r.severity}
                      onChange={(e) => rule(i, { severity: e.target.value })}
                    >
                      {["info", "warning", "critical"].map((k) => (
                        <option key={k}>{k}</option>
                      ))}
                    </select>
                  </label>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    update({ rules: draft.rules.filter((_, n) => n !== i) })
                  }
                >
                  Remove rule
                </button>
              </fieldset>
            ))}
            <datalist id="project-classes">
              {Array.from(
                new Set(models.flatMap((m) => Object.values(m.classes))),
              ).map((n) => (
                <option key={n}>{n}</option>
              ))}
            </datalist>
            <button
              type="button"
              onClick={() =>
                update({
                  rules: [
                    ...draft.rules,
                    {
                      name: "New rule",
                      condition: "appears",
                      target: "",
                      threshold: 1,
                      persistence: 1,
                      cooldown: 30,
                      severity: "info",
                    },
                  ],
                })
              }
            >
              Add event rule
            </button>
          </details>
          {message && <p role="status">{message}</p>}
          <div className="field-actions">
            <button disabled={busy} type="submit">
              Save project
            </button>
            <button
              type="button"
              className="primary"
              disabled={
                busy ||
                draft.archived ||
                !draft.name ||
                draft.cameras.some((c) => !c.source_id) ||
                !draft.video_dir ||
                !draft.excel_dir
              }
              onClick={() =>
                void run(async () => {
                  const p = await save();
                  const r = await field<Run>("/" + p.id + "/start", "POST");
                  onStarted(r.id);
                })
              }
            >
              Start monitoring
            </button>
            {draft.id && (
              <>
                <button
                  type="button"
                  onClick={() =>
                    void run(async () => {
                      open(
                        await field<Project>(
                          "/" + draft.id + "/duplicate",
                          "POST",
                        ),
                      );
                      await refresh();
                    })
                  }
                >
                  Duplicate settings
                </button>
                <button
                  type="button"
                  onClick={() =>
                    void run(async () => {
                      open(
                        await field<Project>(
                          "/" +
                            draft.id +
                            "/archive?archived=" +
                            !draft.archived,
                          "POST",
                        ),
                      );
                      await refresh();
                    })
                  }
                >
                  {draft.archived ? "Restore project" : "Archive project"}
                </button>
              </>
            )}
          </div>
        </form>
      </div>
    </section>
  );
}
