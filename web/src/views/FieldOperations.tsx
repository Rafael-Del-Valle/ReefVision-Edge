import { FieldCameraView } from "./FieldCameraView";
import { RecordingReview } from "./RecordingReview";
import { useEffect, useState } from "react";
import { field, errorText } from "../field";
import type { FieldEvent, Run, RunSummary } from "../field";
import { LocalFieldAlerts } from "./LocalFieldAlerts";
import {OutputFiles,PartitionExport,ResourceStatus} from "./StationChecks";

function useRun(id: string | null, compact = false) {
  const [value, setValue] = useState<Run | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    let timer = 0;
    setValue(null);
    setError("");
    if (!id) return;
    const read = async () => {
      let repeat = true;
      try {
        const v = await field<Run>(
          "/runs/" + id + (compact ? "?compact=true" : ""),
        );
        repeat = v.status === "running" || Boolean(v.sync.pending);
        if (live) {
          setValue(v);
          setError("");
        }
      } catch (e) {
        if (live) setError(errorText(e));
      } finally {
        if (live && repeat) timer = window.setTimeout(read, 1500);
      }
    };
    void read();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [id, compact]);
  return { value, error, setError, setValue };
}
export function ProjectMonitor({
  id,
  onExit,
}: {
  id: string;
  onExit: () => void;
}) {
  const { value: r, error, setError, setValue } = useRun(id, true);
  const [focus, setFocus] = useState(""),
    [columns, setColumns] = useState("auto"),
    [message, setMessage] = useState(""),
    [raw, setRaw] = useState(false);
  const act = async (path: string, body?: unknown) => {
    try {
      await field(path, "POST", body);
      setValue(await field<Run>("/runs/" + id));
      setMessage("Saved.");
    } catch (e) {
      setError(errorText(e));
    }
  };
  if (!r) return <p role="status">{error || "Connecting to project…"}</p>;
  const isActive = r.status === "running";
  return (
    <section className="field-workspace">
      <header>
        <div>
          <p className="eyebrow">Project monitor</p>
          <h1>{r.config.name}</h1>
        </div>
        <strong>{r.status}</strong>
      </header>
      {isActive && <LocalFieldAlerts key={id} run={id} />}
      {isActive && <ResourceStatus key={id} id={id}/>}
      {r.timing && <p>Clock jumps {r.timing.clock_jumps} · Late predictions {r.timing.late_predictions} · Pauses {r.timing.paused_intervals}</p>}
      <div className="panel field-editor">
        <div className="field-actions">
          <label>
            View
            <select value={focus} onChange={(e) => setFocus(e.target.value)}>
              <option value="">All cameras</option>
              {r.config.cameras.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Grid columns
            <select
              value={columns}
              onChange={(e) => setColumns(e.target.value)}
            >
              {["auto", "1", "2", "3", "4"].map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </label>
          <label>
            <input
              type="checkbox"
              checked={raw}
              onChange={(e) => setRaw(e.target.checked)}
            />
            Raw preview
          </label>
          <button
            onClick={() =>
              void document
                .getElementById("field-grid")
                ?.requestFullscreen()
                .catch((e) => setError(errorText(e)))
            }
          >
            Full screen
          </button>
        </div>
        <div
          id="field-grid"
          className="camera-wall"
          style={{
            gridTemplateColumns:
              columns === "auto"
                ? "repeat(auto-fit,minmax(min(100%,360px),1fr))"
                : "repeat(" + columns + ",minmax(0,1fr))",
          }}
        >
          {r.config.cameras
            .filter((c) => !focus || focus === c.id)
            .map((c) => {
              const h = r.cameras?.[c.id];
              const analytics = r.analytics?.[c.id];
              return (
                <article key={c.id} className="camera-tile">
                  <header>
                    <strong>{c.name}</strong>
                    <span>
                      {h?.state ?? r.status} {h?.recording ? "· REC" : ""}
                    </span>
                  </header>
                  {(h?.inference_p95_ms??0)>(r.config.latency_warning_ms??500)&&<p role="alert">Recent inference latency exceeds the project threshold.</p>}
                  {isActive ? (
                    <FieldCameraView
                      endpoint={
                        "/api/projects/runs/" +
                        id +
                        "/preview/" +
                        c.id +
                        "?raw=" +
                        raw
                      }
                      streamKey={id + c.id + raw}
                      label={c.name + " live image"}
                      health={h}
                    />
                  ) : null}
                  <p>
                    {h?.fps?.toFixed(1) ?? "—"} fps · {h?.provider || "Preview"}{" "}
                    · {h?.latency_ms?.toFixed(1) ?? "—"} ms ·{" "}
                    {h?.dropped_frames ?? 0} dropped
                    {r.config.batch_compatible_cameras && (
                      <span> · {h?.batched_frames ?? 0} batched</span>
                    )}
                  </p>
                  {h?.capture_mode && (
                    <details>
                      <summary>Negotiated camera mode</summary>
                      <p>
                        Frame {h.width} × {h.height} | Driver{" "}
                        {h.capture_mode.backend ?? "unreported"} | Pixel format{" "}
                        {h.capture_mode.pixel_format ?? "unreported"} | Driver
                        rate{" "}
                        {h.capture_mode.driver_fps != null
                          ? h.capture_mode.driver_fps.toFixed(1) + " fps"
                          : "unreported"}
                      </p>
                    </details>
                  )}
                  {h?.resource_warning && <p>{h.resource_warning}</p>}
                  {h?.storage_warning && (
                    <p role="alert">{h.storage_warning}</p>
                  )}
                  {Boolean(h?.effective_inference_interval_s) && (
                    <p>
                      Effective inference interval ·{" "}
                      {h?.effective_inference_interval_s?.toFixed(3)} s
                    </p>
                  )}
                  {h?.counts && (
                    <p>
                      {Object.entries(h.counts)
                        .map(([n, v]) => n + " " + v)
                        .join(" · ")}
                    </p>
                  )}
                  {analytics && (
                    <p>
                      {analytics.visible} visible · {analytics.unique_tracks}{" "}
                      unique tracks · {analytics.observations} observations ·{" "}
                      {analytics.mean_speed_px_s.toFixed(1)} px/s
                    </p>
                  )}
                  {analytics?.pose && (
                    <details>
                      <summary>ReefPose landmarks · {analytics.pose.track_id ?? "No visible animal"}</summary>
                      {analytics.pose.landmarks.map(p=>(
                        <p key={p.id}>{p.name} ({p.id}) · {p.visible && p.x!==null && p.y!==null ? p.x.toFixed(1)+", "+p.y.toFixed(1)+" px" : "Missing"} · confidence {p.confidence.toFixed(3)} · visibility {p.visibility.toFixed(3)}</p>
                      ))}
                    </details>
                  )}
                  {analytics?.scene_comparisons &&
                    Object.entries(analytics.scene_comparisons).map(
                      ([name, v]) => (
                        <p key={"scene-" + name}>
                          {name} ·{" "}
                          {v.status === "compared"
                            ? v.changed_percent +
                              "% changed area (experimental)"
                            : v.reason || v.status}
                        </p>
                      ),
                    )}
                  {analytics?.measurements &&
                    Object.entries(analytics.measurements).map(([k, v]) => (
                      <p key={k}>
                        {k} · {v === null ? "Undefined" : v.toFixed(3)}
                      </p>
                    ))}
                  {analytics?.region_occupancy &&
                    Object.entries(analytics.region_occupancy).map(([k, v]) => (
                      <p key={k}>
                        {k} occupancy · {v}
                      </p>
                    ))}
                  {h?.detail && <p>{h.detail}</p>}
                  {h?.recording_error && (
                    <p role="alert">{h.recording_error}</p>
                  )}
                  {isActive && (
                    <>
                      <details>
                        <summary>Live overlays</summary>
                        <div className="field-checks">
                          {[
                            "boxes",
                            "labels",
                            "confidence",
                            "masks",
                            "landmarks",
                            "landmark_labels",
                            "skeleton",
                            "identities",
                            "trails",
                            "roi",
                            "counts",
                            "timer",
                            "recording",
                            "fps",
                            "latency",
                            "dropped",
                            "provider",
                          ].map((k) => (
                            <label key={k}>
                              <input
                                type="checkbox"
                                defaultChecked={[
                                  "boxes",
                                  "labels",
                                  "confidence",
                                  "masks",
                                  "landmarks",
                                  "landmark_labels",
                                  "identities",
                                  "skeleton",
                                  "roi",
                                  "timer",
                                ].includes(k)}
                                onChange={(e) =>
                                  void field(
                                    "/runs/" + id + "/overlays/" + c.id,
                                    "PUT",
                                    { [k]: e.target.checked },
                                  ).catch((x) => setError(errorText(x)))
                                }
                              />
                              {k.replace("_"," ")}
                            </label>
                          ))}
                          {(
                            ["opacity", "line_thickness", "label_size"] as const
                          ).map((k, i) => (
                            <label key={k}>
                              {k.replace("_", " ")}
                              <input
                                type="number"
                                step={i === 1 ? 1 : 0.05}
                                min={0}
                                max={[1, 12, 3][i]}
                                defaultValue={[0.4, 2, 0.5][i]}
                                onBlur={(e) =>
                                  void field(
                                    "/runs/" + id + "/overlays/" + c.id,
                                    "PUT",
                                    { [k]: Number(e.target.value) },
                                  ).catch((x) => setError(errorText(x)))
                                }
                              />
                            </label>
                          ))}
                          <label>
                            Color
                            <input
                              type="color"
                              defaultValue="#72dbc9"
                              onChange={(e) =>
                                void field(
                                  "/runs/" + id + "/overlays/" + c.id,
                                  "PUT",
                                  { color: e.target.value },
                                ).catch((x) => setError(errorText(x)))
                              }
                            />
                          </label>
                        </div>
                      </details>
                      <div className="field-actions">
                        <button
                          onClick={() =>
                            void act("/runs/" + id + "/events/mark", {
                              camera: c.id,
                              kind: "Research observation",
                            })
                          }
                        >
                          Mark observation
                        </button>
                        <button
                          onClick={() =>
                            void act("/runs/" + id + "/events/mark", {
                              camera: c.id,
                              kind: "Reviewed baseline",
                              baseline: true,
                            })
                          }
                        >
                          Register baseline
                        </button>
                      </div>
                    </>
                  )}
                </article>
              );
            })}
        </div>
        <a href={`/api/projects/runs/${id}/provenance.json`} download>
          Download session provenance
        </a>
        <p>
          Workbook synchronization · {r.sync.pending} pending{" "}
          {r.sync.error ? "· " + r.sync.error : ""}
        </p>
        <div className="field-actions">
          {isActive && (
            <>
              <button
                onClick={() => void act("/runs/" + id + "/start-recording")}
              >
                Start recording
              </button>
              <button
                onClick={() => void act("/runs/" + id + "/stop-recording")}
              >
                Stop recording
              </button>
              <button
                onClick={() => void act("/runs/" + id + "/stop-inference")}
              >
                Stop inference
              </button>
              <button onClick={() => void act("/runs/" + id + "/stop")}>
                End session
              </button>
            </>
          )}
          <button onClick={onExit}>Camera setup</button>
        </div>
        {(error || r.error || message) && (
          <p role="status">{error || r.error || message}</p>
        )}
      </div>
    </section>
  );
}

const eventsPerPage = 50;

export function Events() {
  const [history, setHistory] = useState<string[]>([]);
  const cursor = history[history.length - 1] ?? "";
  const [page, setPage] = useState<{ cursor: string; rows: FieldEvent[] }>();
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<Record<string, string>>({});
  const [revision, setRevision] = useState(0);
  const refresh = () => setRevision((value) => value + 1);
  const current = page?.cursor === cursor ? page : undefined;
  const events = current?.rows.slice(0, eventsPerPage) ?? [];
  useEffect(() => {
    let active = true;
    let timer: number;
    const poll = async () => {
      try {
        const query = new URLSearchParams({ limit: String(eventsPerPage + 1) });
        if (cursor) query.set("before", cursor);
        const rows = await field<FieldEvent[]>("/events?" + query);
        if (active) {
          setPage({ cursor, rows });
          setError("");
        }
      } catch (reason) {
        if (active) setError(errorText(reason));
      } finally {
        if (active) timer = window.setTimeout(() => void poll(), 2000);
      }
    };
    void poll();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [cursor, revision]);
  const exported = async (id: string) => {
    try {
      const ids = Object.keys(selected).filter((key) => selected[key] === id);
      const res = await fetch("/api/projects/runs/" + id + "/exports/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids }),
      });
      if (!res.ok) throw Error(await res.text());
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = "ReefVision-review.zip";
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      setError(errorText(e));
    }
  };
  return (
    <section className="field-workspace">
      <header>
        <h1>Events</h1>
        <button onClick={refresh}>Refresh</button>
      </header>
      {(history.length > 0 ||
        (current && current.rows.length > eventsPerPage)) && (
        <nav aria-label="Event history">
          <button
            disabled={!history.length}
            onClick={() => setHistory((pages) => pages.slice(0, -1))}
          >
            Newer events
          </button>
          <button
            disabled={!current || current.rows.length <= eventsPerPage}
            onClick={() =>
              setHistory((pages) => [...pages, events[events.length - 1].id])
            }
          >
            Older events
          </button>
        </nav>
      )}
      {error && <p role="alert">{error}</p>}
      {!current ? (
        <p role="status">Loading events…</p>
      ) : !events.length ? (
        <div className="panel field-editor">
          <p>
            Event rules and marked observations appear here when a project
            collects evidence.
          </p>
        </div>
      ) : (
        <div className="events-list">
          {events.map((e) => (
            <article className="panel event-card" key={e.id}>
              {e.image && (
                <img
                  loading="lazy"
                  alt={e.kind + " evidence"}
                  src={"/api/projects/events/" + e.id + "/image"}
                />
              )}
              <div>
                <h2>{e.kind}</h2>
                {e.reference_digest && (
                  <p>
                    Experimental scene change for review.{" "}
                    <a
                      href={"/api/projects/events/" + e.id + "/reference.png"}
                      download
                    >
                      Download reviewed reference frame
                    </a>
                  </p>
                )}
                <p>
                  {new Date(e.ts * 1000).toLocaleString()} · {e.camera} ·{" "}
                  {e.severity}
                </p>
                <label>
                  Review
                  <select
                    value={e.review}
                    onChange={(ev) =>
                      void field("/events/" + e.id, "PUT", {
                        status: ev.target.value,
                      })
                        .then(refresh)
                        .catch((x) => setError(errorText(x)))
                    }
                  >
                    {[
                      "unreviewed",
                      "acknowledged",
                      "confirmed",
                      "false-positive",
                      "rare class",
                      "low confidence",
                      "difficult conditions",
                    ].map((v) => (
                      <option key={v} disabled={v === "unreviewed"}>
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={selected[e.id] === e.run}
                    onChange={(ev) => {
                      const checked = ev.target.checked;
                      setSelected((previous) => {
                        const next = { ...previous };
                        if (checked) next[e.id] = e.run;
                        else delete next[e.id];
                        return next;
                      });
                    }}
                  />
                  Include in review package
                </label>
              </div>
            </article>
          ))}
        </div>
      )}
      {Array.from(new Set(Object.values(selected))).map((run) => (
        <button key={run} onClick={() => void exported(run)}>
          Export selected observations · {run.slice(0, 8)}
        </button>
      ))}
    </section>
  );
}

export function DataRuns({ open }: { open: (id: string) => void }) {
  const [runs, setRuns] = useState<RunSummary[]>([]),
    [id, setId] = useState<string | null>(null),
    [dir, setDir] = useState("");
  const { value: r, error, setError, setValue } = useRun(id,true);
  useEffect(() => {
    void field<RunSummary[]>("/runs")
      .then((v) => {
        setRuns(v);
        setId(v[0]?.id ?? null);
      })
      .catch((e) => setError(errorText(e)));
  }, [setError]);
  return (
    <section className="field-workspace">
      <header>
        <h1>Recordings and Data</h1>
      </header>
      {error && <p role="alert">{error}</p>}
      <div className="field-layout">
        <aside className="panel field-list">
          <h2>Project sessions</h2>
          {runs.length ? (
            runs.map((s) => (
              <button
                key={s.id}
                aria-pressed={id === s.id}
                onClick={() => setId(s.id)}
              >
                {new Date(s.started * 1000).toLocaleString()}
                <small>{s.status}</small>
              </button>
            ))
          ) : (
            <p>No project sessions yet.</p>
          )}
        </aside>
        {r && (
          <div className="panel field-editor">
            <h2>{r.config.name}</h2>
            {!!r.config.archive_review_days&&r.ended&&Date.now()/1000-r.ended>=r.config.archive_review_days*86400&&<p role="status">Recording review due. All files are retained.</p>}
            <p>
              {r.status} · {r.sync.pending} workbook rows pending {r.sync.pending===0&&!r.sync.error&&r.sync.workbooks.length>0?"· Workbook current":""}
            </p>
            {r.sync.error && <p role="alert">{r.sync.error}</p>}
            <div className="field-actions">
              <button onClick={() => open(r.id)}>Open monitor</button>
              <button
                onClick={() =>
                  void field("/runs/" + r.id + "/sync", "POST")
                    .then(() => field<Run>("/runs/" + r.id))
                    .then(setValue)
                    .catch((x) => setError(errorText(x)))
                }
              >
                Synchronize workbook
              </button>
              <a href={"/api/projects/runs/" + r.id + "/exports/predictions"}>
                Download predictions
              </a>
            </div>
            <RecordingReview key={r.id} run={r.id} />
            <PartitionExport key={"export-"+r.id} run={r}/>
            {r.timing&&<a href={"/api/projects/runs/"+r.id+"/timing.ndjson"} download>Download observation timing</a>}
            <h3>Workbooks</h3>
            {r.sync.workbooks.map((f, i) => (
              <p key={f}>
                <a href={"/api/projects/runs/" + r.id + "/files/workbook-" + i}>
                  {f}
                </a>
              </p>
            ))}
            <h3>Recordings and exports</h3>
            <OutputFiles key={"files-"+r.id} run={r}/>
            <details>
              <summary>Recover workbook to a selected directory</summary>
              <label>
                Recovery directory
                <input value={dir} onChange={(e) => setDir(e.target.value)} />
              </label>
              <button
                disabled={!dir}
                onClick={() =>
                  void field("/runs/" + r.id + "/storage/recover", "POST", {
                    excel_dir: dir,
                  })
                    .then(() => field<Run>("/runs/" + r.id))
                    .then(setValue)
                    .catch((x) => setError(errorText(x)))
                }
              >
                Rebuild from durable observations
              </button>
            </details>
          </div>
        )}
      </div>
    </section>
  );
}
