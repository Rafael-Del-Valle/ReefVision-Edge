import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { SourceRecord } from "../types";
import {
  SpatialScene,
  type Cloud,
  type RigCamera,
  type Scene,
} from "./SpatialScene";
import { SpatialReference } from "./SpatialReference";
import "./SpatialMonitor.css";

interface Board {
  kind: string;
  columns: number;
  rows: number;
  square_mm: number;
  marker_ratio: number;
}
interface Setup {
  name: string;
  left_id: string;
  right_id: string;
  left_lens: string;
  right_lens: string;
  medium: string;
  tolerance_ms: number;
  overlap_confirmed: boolean;
  disconnect_behavior: string;
  board: Board;
}
interface Profile extends Setup {
  id: string;
  date: string;
  size: number[];
  quality: string;
  baseline_m: number;
  rms_px: number;
  camera_rms_px: number[];
  cameras: RigCamera[];
}
interface Draft {
  id?: string;
  samples?: number;
  size?: number[];
  setup?: Setup;
}
interface State {
  profile: Profile | null;
  scene: Scene | null;
  synchronization?: {
    paired: number;
    discarded_frames: number;
    pending_frames: number;
    mean_right_minus_left_ms: number | null;
    max_abs_offset_ms: number | null;
  } | null;
  draft: Draft;
  run_id: string | null;
}
const prefix = "/api/spatial";
const request = async <T,>(path: string, options?: RequestInit): Promise<T> => {
  const r = await fetch(prefix + path, {
    signal: AbortSignal.timeout(options?.method === "POST" ? 90000 : 6500),
    ...options,
  });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(
      typeof detail.detail === "string"
        ? detail.detail
        : `Request failed (${r.status})`,
    );
  }
  return r.json();
};
const json = (value: unknown) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(value),
});
const post = { method: "POST" };
const empty: State = { profile: null, scene: null, draft: {}, run_id: null };
const noCameras: RigCamera[] = [];
const measured = (x: number | null | undefined, n = 3) =>
  x == null ? "—" : x.toFixed(n);

function Calibration({
  sources,
  draft,
  activeRunId,
  onChanged,
}: {
  sources: SourceRecord[];
  draft: Draft;
  activeRunId?: string | null;
  onChanged: () => Promise<void>;
}) {
  const [cfg, setCfg] = useState<Setup>({
    name: "",
    left_id: "",
    right_id: "",
    left_lens: "Fixed configuration",
    right_lens: "Fixed configuration",
    medium: "air",
    tolerance_ms: 35,
    overlap_confirmed: false,
    disconnect_behavior: "fallback_2d",
    board: {
      kind: "checkerboard",
      columns: 9,
      rows: 6,
      square_mm: 25,
      marker_ratio: 0.68,
    },
  });
  const [left, setLeft] = useState<File | null>(null),
    [right, setRight] = useState<File | null>(null);
  const [same, setSame] = useState(false),
    [busy, setBusy] = useState(false),
    [message, setMessage] = useState("");
  function change<K extends keyof Setup>(key: K, val: Setup[K]) {
    setCfg((s) => ({ ...s, [key]: val }));
  }
  const setBoard = <K extends keyof Board>(k: K, v: Board[K]) =>
    setCfg((s) => ({ ...s, board: { ...s.board, [k]: v } }));
  async function work(fn: () => Promise<unknown>, success: string) {
    setBusy(true);
    setMessage("");
    try {
      await fn();
      await onChanged();
      setMessage(success);
    } catch (e) {
      setMessage(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }
  function start(e: FormEvent) {
    e.preventDefault();
    void work(
      () => request("/calibration", json(cfg)),
      "Capture the first paired target pose.",
    );
  }
  return (
    <details className="sp-card sp-wizard">
      <summary>Calibration wizard</summary>
      <p>
        Use the deployment housings, focus, zoom and mounting positions.
        Calibrate in the operating medium and verify distances against an
        independent reference. Refraction through water and housing ports changes calibration. Recalibrate after changing medium, housing, zoom or focus. Test known lengths across working distances.
      </p>
      <form onSubmit={start}>
        <div className="sp-form-grid">
          <label>
            Profile name
            <input
              required
              maxLength={100}
              value={cfg.name}
              onChange={(e) => change("name", e.target.value)}
            />
          </label>
          {(["left", "right"] as const).map((s, i) => (
            <label key={s}>
              Camera {i ? "B" : "A"}
              <select
                required
                value={cfg[(s + "_id") as "left_id" | "right_id"]}
                onChange={(e) =>
                  change((s + "_id") as "left_id" | "right_id", e.target.value)
                }
              >
                <option value="">Select source</option>
                {sources.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label>
            Target
            <select
              value={cfg.board.kind}
              onChange={(e) => setBoard("kind", e.target.value)}
            >
              <option value="checkerboard">Checkerboard</option>
              <option value="charuco">ChArUco · 4×4 dictionary 250</option>
            </select>
          </label>
          <label>
            {cfg.board.kind === "checkerboard"
              ? "Inner columns"
              : "Board columns"}
            <input
              required
              type="number"
              min={3}
              max={24}
              value={cfg.board.columns}
              onChange={(e) => setBoard("columns", Number(e.target.value))}
            />
          </label>
          <label>
            {cfg.board.kind === "checkerboard" ? "Inner rows" : "Board rows"}
            <input
              required
              type="number"
              min={3}
              max={24}
              value={cfg.board.rows}
              onChange={(e) => setBoard("rows", Number(e.target.value))}
            />
          </label>
          <label>
            Measured square side (mm)
            <input
              required
              type="number"
              min={0.01}
              step="any"
              value={cfg.board.square_mm}
              onChange={(e) => setBoard("square_mm", Number(e.target.value))}
            />
          </label>
          {cfg.board.kind === "charuco" && (
            <label>
              Marker / square ratio
              <input
                required
                type="number"
                min={0.3}
                max={0.85}
                step=".01"
                value={cfg.board.marker_ratio}
                onChange={(e) =>
                  setBoard("marker_ratio", Number(e.target.value))
                }
              />
            </label>
          )}
          <label>
            Operating medium
            <select
              value={cfg.medium}
              onChange={(e) => change("medium", e.target.value)}
            >
              <option value="air">Air</option>
              <option value="in_situ_water">In situ, underwater</option>
              <option value="aquarium_through_wall">
                Through aquarium wall
              </option>
            </select>
          </label>
          <label>
            Pair tolerance (ms)
            <input
              required
              type="number"
              min={0.1}
              max={250}
              step="any"
              value={cfg.tolerance_ms}
              onChange={(e) => change("tolerance_ms", Number(e.target.value))}
            />
          </label>
          {(["left_lens", "right_lens"] as const).map((s, i) => (
            <label key={s}>
              Camera {i ? "B" : "A"} lens / housing
              <input
                required
                value={cfg[s]}
                onChange={(e) => change(s, e.target.value)}
              />
            </label>
          ))}
          <label>
            On camera loss
            <select
              value={cfg.disconnect_behavior}
              onChange={(e) => change("disconnect_behavior", e.target.value)}
            >
              <option value="fallback_2d">Continue available 2D views</option>
              <option value="pause_spatial">Pause spatial workspace</option>
            </select>
          </label>
        </div>
        <label className="sp-check">
          <input
            type="checkbox"
            required
            checked={cfg.overlap_confirmed}
            onChange={(e) => change("overlap_confirmed", e.target.checked)}
          />
          I confirmed both cameras see the same target in their overlapping
          fields.
        </label>
        <button disabled={busy || (Boolean(draft.id) && !cfg.name)}>
          {draft.id ? "Start a new calibration draft" : "Start calibration"}
        </button>
      </form>
      {draft.id && (
        <section className="sp-capture">
          <h4>
            {draft.setup?.name} · {draft.samples ?? 0} target poses
          </h4>
          <p>
            Capture at least eight sharp poses. Vary distance, tilt and position
            across the common field. For live capture, start both sources in one
            project.
          </p>
          <button
            disabled={busy}
            onClick={() =>
              void work(
                () =>
                  request(
                    `/calibration/${draft.id}/capture${activeRunId ? "?run_id=" + encodeURIComponent(activeRunId) : ""}`,
                    post,
                  ),
                "Captured target pose.",
              )
            }
          >
            Capture current paired frames
          </button>
          <details>
            <summary>Import target photographs</summary>
            <label>
              Camera A image
              <input
                type="file"
                accept="image/jpeg,image/png"
                onChange={(e) => setLeft(e.target.files?.[0] ?? null)}
              />
            </label>
            <label>
              Camera B image
              <input
                type="file"
                accept="image/jpeg,image/png"
                onChange={(e) => setRight(e.target.files?.[0] ?? null)}
              />
            </label>
            <label className="sp-check">
              <input
                type="checkbox"
                checked={same}
                onChange={(e) => setSame(e.target.checked)}
              />
              Both images show the same fixed target pose.
            </label>
            <button
              disabled={!left || !right || !same || busy}
              onClick={() => {
                if (!left || !right) return;
                const body = new FormData();
                body.append("left", left);
                body.append("right", right);
                body.append("same_target_pose", "true");
                void work(
                  () =>
                    request(`/calibration/${draft.id}/images`, {
                      method: "POST",
                      body,
                    }),
                  "Added target photographs.",
                );
              }}
            >
              Add paired photographs
            </button>
          </details>
          <button
            disabled={busy || (draft.samples ?? 0) < 8}
            onClick={() =>
              void work(
                () => request(`/calibration/${draft.id}/solve`, post),
                "Calibration solved, saved and activated.",
              )
            }
          >
            Solve and save calibration
          </button>
        </section>
      )}
      {message && <p role="status">{message}</p>}
    </details>
  );
}

export function SpatialMonitor({
  sources = [],
  activeRunId,
}: {
  sources?: SourceRecord[];
  activeRunId?: string | null;
}) {
  const [state, setState] = useState<State>(empty),
    [profiles, setProfiles] = useState<Profile[]>([]);
  const [runs, setRuns] = useState<{ run_id: string; pairs: number }[]>([]);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [selected, setSelected] = useState("");
  const [layout, setLayout] = useState("Scene"),
    [rectified, setRectified] = useState(false);
  const [captures, setCaptures] = useState<Cloud[]>([]);
  const [cloud, setCloud] = useState<(Cloud & { scene: Scene }) | null>(null),
    [mode, setMode] = useState("sparse");
  const [voxel, setVoxel] = useState(5),
    [depth, setDepth] = useState(20),
    [near, setNear] = useState(0),
    [layer, setLayer] = useState<
      "depth" | "disparity" | "relative_depth_sigma"
    >("depth"),
    [other, setOther] = useState("");
  const [historyId, setHistoryId] = useState(""),
    [refresh, setRefresh] = useState(0);
  const mounted = useRef(true);
  const query = activeRunId ? "?run_id=" + encodeURIComponent(activeRunId) : "";
  const refreshAll = useCallback(async () => {
    const [s, p, h, captures] = await Promise.all([
      request<State>("/state" + query),
      request<Profile[]>("/profiles"),
      request<{ run_id: string; pairs: number }[]>("/runs"),
      request<Cloud[]>("/clouds"),
    ]);
    if (mounted.current) {
      setState(s);
      setProfiles(p);
      setRuns(h);
      setCaptures(captures);
    }
  }, [query]);
  useEffect(() => {
    mounted.current = true;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async (first = false) => {
      try {
        if (first) {
          await refreshAll();
        } else {
          const s = await request<State>("/state" + query);
          if (!cancelled) {
            setState(s);
            setRefresh((x) => x + 1);
          }
        }
      } catch (e) {
        if (!cancelled) {
          setError(String(e instanceof Error ? e.message : e));
          setState((previous) => ({ ...previous, scene: null }));
        }
      } finally {
        if (!cancelled) timer = setTimeout(() => void poll(), 900);
      }
    };
    void poll(true);
    return () => {
      cancelled = true;
      mounted.current = false;
      clearTimeout(timer);
    };
  }, [query, refreshAll]);
  const profile = state.profile;
  const inspected =
    cloud?.profile_id === profile?.id && cloud?.run_id === state.run_id
      ? cloud
      : null;
  const scene = inspected?.scene ?? state.scene,
    tracks = scene?.objects ?? [];
  const current = tracks.find((o) => o.track_id === selected) ?? tracks[0];
  const comparison = tracks.find((o) => o.track_id === other);
  const distance =
    current && comparison && current !== comparison
      ? Math.hypot(...current.xyz_m.map((v, i) => v - comparison.xyz_m[i]))
      : null;
  const activeHistory = historyId || state.run_id || runs[0]?.run_id;
  const name = (id?: string) =>
    sources.find((s) => s.id === id)?.name || id || "Awaiting source";
  async function action(fn: () => Promise<unknown>) {
    setError("");
    setBusy(true);
    try {
      await fn();
      await refreshAll();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  }
  const showFeeds = layout !== "Scene",
    showScene = layout !== "Cameras";
  return (
    <section className="view sp-workspace" aria-label="Spatial Monitor">
      <header className="view-heading">
        <div>
          <h2>Spatial Monitor</h2>
          <p>Calibrated stereo measurements in camera A’s reference frame.</p>
        </div>
        <label className="sp-layout">
          Layout
          <select
            aria-label="Layout"
            value={layout}
            onChange={(e) => setLayout(e.target.value)}
          >
            {["Scene", "Cameras and scene", "Cameras"].map((i) => (
              <option key={i}>{i}</option>
            ))}
          </select>
        </label>
      </header>
      {error && (
        <div className="sp-error" role="alert">
          {error} <button onClick={() => setError("")}>Dismiss</button>
        </div>
      )}
      <div className="sp-profile">
        <div>
          <small>Calibration profile</small>
          <strong>{profile?.name ?? "Calibration required"}</strong>
        </div>
        <div>
          <small>Baseline</small>
          <strong>
            {profile ? measured(profile.baseline_m, 3) + " m" : "—"}
          </strong>
        </div>
        <div>
          <small>Reprojection RMS</small>
          <strong>{profile ? measured(profile.rms_px, 2) + " px" : "—"}</strong>
        </div>
        <div>
          <small>Frame pairing</small>
          <strong>
            {scene?.pair_id
              ? `${measured(scene.sync_error_ms, 1)} ms`
              : "Waiting"}
          </strong>
        </div>
        <div>
          <small>Association</small>
          <strong>
            {inspected
              ? "Captured cloud"
              : (scene?.status ?? "Awaiting observations")}
          </strong>
        </div>
      </div>
      {showFeeds && (
        <section className="sp-card">
          <div className="sp-line">
            <h3>Paired cameras</h3>
            <label className="sp-check">
              <input
                type="checkbox"
                checked={rectified}
                onChange={(e) => setRectified(e.target.checked)}
              />
              Rectify
            </label>
          </div>
          {state.scene?.pair_id && !state.draft.id && profile ? (
            <figure className="sp-feeds sp-paired">
              <figcaption>Camera A · {name(profile.left_id)}</figcaption>
              <figcaption>Camera B · {name(profile.right_id)}</figcaption>
              <img
                alt="Synchronized views from cameras A and B"
                src={`${prefix}/paired-preview?run_id=${encodeURIComponent(state.run_id ?? "")}&rectify=${rectified}&t=${refresh}`}
              />
            </figure>
          ) : (
            <div className="sp-feeds">
              {(["left", "right"] as const).map((side, i) => (
                <figure key={side}>
                  <figcaption>
                    Camera {i ? "B" : "A"} ·{" "}
                    {name(
                      (state.draft.setup ?? profile)?.[
                        i ? "right_id" : "left_id"
                      ],
                    )}
                  </figcaption>
                  {state.scene?.pair_id ||
                  state.draft.id ||
                  (profile?.disconnect_behavior === "fallback_2d" &&
                    state.run_id) ? (
                    <img
                      alt={`Camera ${i ? "B" : "A"} live preview`}
                      src={`${prefix}/preview/${side}?run_id=${encodeURIComponent(state.run_id ?? "")}&rectify=${rectified}&t=${refresh}`}
                      onError={(e) => {
                        e.currentTarget.style.visibility = "hidden";
                      }}
                      onLoad={(e) => {
                        e.currentTarget.style.visibility = "visible";
                      }}
                    />
                  ) : (
                    <p>Awaiting frames</p>
                  )}
                </figure>
              ))}
            </div>
          )}
        </section>
      )}
      {showScene && (
        <SpatialScene
          scene={scene}
          cameras={profile?.cameras ?? noCameras}
          cloud={inspected}
          selected={current?.track_id ?? ""}
          onSelect={setSelected}
        />
      )}
      <div className="sp-bottom">
        <section className="sp-card">
          <div className="sp-line">
            <h3>Object measurements</h3>
            <span>{tracks.length} measured</span>
          </div>
          {tracks.length ? (
            <div className="sp-table-scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "Object",
                      "X (m)",
                      "Y (m)",
                      "Z (m)",
                      "Range (m)",
                      "Depth σ (m)",
                      "Confidence",
                    ].map((i) => (
                      <th key={i}>{i}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tracks.map((o) => (
                    <tr key={o.track_id}>
                      <td>
                        <button
                          aria-pressed={o.track_id === current?.track_id}
                          onClick={() => setSelected(o.track_id)}
                        >
                          {o.track_id} · {o.class_name}
                        </button>
                      </td>
                      {o.xyz_m.map((x, i) => (
                        <td key={i}>{measured(x)}</td>
                      ))}
                      <td>{measured(o.distance_m)}</td>
                      <td>{measured(o.depth_sigma_m)}</td>
                      <td>{Math.round(o.confidence * 100)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p>
              Measurements appear when both cameras yield an accepted
              correspondence.
            </p>
          )}
          {current && (
            <details>
              <summary>{current.track_id} trajectory and geometry</summary>
              <dl className="sp-dl">
                <dt>Displacement</dt>
                <dd>{measured(current.displacement_m)} m</dd>
                <dt>Speed</dt>
                <dd>{measured(current.speed_m_s)} m/s</dd>
                <dt>Visible landmark span</dt>
                <dd>{measured(current.visible_landmark_span_m)} m</dd>
                <dt>Triangulated landmarks</dt>
                <dd>{current.landmarks.length}</dd>
              </dl>
              {tracks.length > 1 && (
                <div className="sp-line">
                  <label>
                    Distance to
                    <select
                      value={other}
                      onChange={(e) => setOther(e.target.value)}
                    >
                      <option value="">Select object</option>
                      {tracks
                        .filter((o) => o !== current)
                        .map((o) => (
                          <option key={o.track_id}>{o.track_id}</option>
                        ))}
                    </select>
                  </label>
                  <strong>
                    {distance === null ? "—" : measured(distance) + " m"}
                  </strong>
                </div>
              )}
            </details>
          )}
          <p className="sp-caption">
            Markers represent paired box centers. Landmark spans use visible
            matched points. Depth σ includes pixel localization and baseline fit
            variability. Check refraction and scale bias against a physical
            reference.
          </p>
        </section>
        <section className="sp-card">
          <h3>Calibration</h3>
          <label>
            Import Edge calibration JSON
            <input
              aria-label="Import Edge calibration JSON"
              type="file"
              accept=".json,application/json"
              disabled={busy}
              onChange={(e) => {
                const f = e.currentTarget.files?.[0];
                e.currentTarget.value = "";
                if (f)
                  void action(async () => {
                    const form = new FormData();
                    form.append("profile", f);
                    await request("/profiles/import", {
                      method: "POST",
                      body: form,
                    });
                  });
              }}
            />
          </label>
          <p>
            Import preserves camera bindings. Select the matching profile to
            activate it.
          </p>
          {profiles.length > 0 ? (
            <>
              <label>
                Active profile
                <select
                  value={profile?.id ?? ""}
                  disabled={busy}
                  onChange={(e) =>
                    void action(async () => {
                      setCloud(null);
                      await request(
                        e.target.value
                          ? `/profiles/${e.target.value}/activate`
                          : "/disable",
                        post,
                      );
                    })
                  }
                >
                  <option value="">Spatial processing disabled</option>
                  {profiles.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </label>
              {profile && (
                <>
                  <p>
                    {profile.size.join(" × ")} px ·{" "}
                    {profile.medium.replaceAll("_", " ")} · {profile.quality}{" "}
                    fit
                  </p>
                  <p>
                    {name(profile.left_id)} / {name(profile.right_id)}
                  </p>
                  <a download href={`${prefix}/profiles/${profile.id}`}>
                    Export calibration parameters
                  </a>
                </>
              )}
            </>
          ) : (
            <p>
              Select two registered sources and use the wizard below to capture
              the calibration target.
            </p>
          )}
        </section>
      </div>
      {state.synchronization && (
        <section
          className="sp-card"
          aria-label="Stereo synchronization diagnostics"
        >
          <h3>Synchronization</h3>
          <p>
            {state.synchronization.paired} paired ·{" "}
            {state.synchronization.discarded_frames} unpaired frames discarded ·{" "}
            {state.synchronization.pending_frames} waiting
          </p>
          <p>
            Mean camera B minus A{" "}
            {measured(state.synchronization.mean_right_minus_left_ms, 1)} ms ·
            maximum absolute offset{" "}
            {measured(state.synchronization.max_abs_offset_ms, 1)} ms.
          </p>
          {scene?.pair_id && (
            <p>
              {scene.synchronization_basis === "shared_media_presentation"
                ? "Shared media presentation times"
                : "Software capture timestamps"}{" "}
              · operating medium{" "}
              {scene.medium_confirmed
                ? "confirmed on both cameras"
                : "from calibration profile"}
              . Exposure synchronization requires separate hardware
              verification.
            </p>
          )}
        </section>
      )}
      {profile && (
        <SpatialReference
          key={profile.id}
          profileId={profile.id}
          size={profile.size}
        />
      )}
      <Calibration
        sources={sources}
        draft={state.draft}
        activeRunId={activeRunId}
        onChanged={refreshAll}
      />
      <details className="sp-card">
        <summary>Point clouds and spatial exports</summary>
        <div className="sp-form-grid">
          <label>
            Reconstruction
            <select
              aria-label="Reconstruction"
              value={mode}
              onChange={(e) => setMode(e.target.value)}
            >
              <option value="sparse">Sparse features</option>
              <option value="dense">Dense disparity</option>
            </select>
          </label>
          <label>
            Voxel filter (mm)
            <input
              type="number"
              min={0}
              max={1000}
              value={voxel}
              onChange={(e) => setVoxel(Number(e.target.value))}
            />
          </label>
          <label>
            Minimum range (m)
            <input
              type="number"
              min={0}
              max={1000}
              step="any"
              value={near}
              onChange={(e) => setNear(Number(e.target.value))}
            />
          </label>
          <label>
            Maximum range (m)
            <input
              type="number"
              min={0.01}
              max={1000}
              step="any"
              value={depth}
              onChange={(e) => setDepth(Number(e.target.value))}
            />
          </label>
        </div>
        <div className="sp-buttons">
          <button
            disabled={busy || !state.scene?.pair_id}
            onClick={() =>
              void action(async () => {
                const value = await request<Cloud & { scene: Scene }>(
                  "/cloud",
                  json({
                    mode,
                    run_id: state.run_id,
                    voxel_mm: voxel,
                    max_depth_m: depth,
                    min_range_m: near,
                  }),
                );
                setCloud(value);
              })
            }
          >
            Capture point cloud
          </button>
          {inspected && (
            <>
              <span>{inspected.retained_points} points · captured pair</span>
              <a href={`${prefix}/cloud/${inspected.cloud_id}.ply`} download>
                Export PLY
              </a>
              <button onClick={() => setCloud(null)}>
                Return to live scene
              </button>
            </>
          )}
        </div>
        {inspected?.diagnostic_maps && (
          <figure className="sp-depth-map">
            <label>
              Captured rectified map
              <select
                aria-label="Captured rectified map"
                value={layer}
                onChange={(e) => setLayer(e.target.value as typeof layer)}
              >
                <option value="depth">Optical-axis depth</option>
                <option value="disparity">Horizontal disparity</option>
                <option value="relative_depth_sigma">
                  Relative depth uncertainty
                </option>
              </select>
            </label>
            <img
              alt={layer + " at valid stereo correspondences"}
              style={{ width: "100%", maxWidth: 640, background: "#151a20" }}
              src={
                "data:image/png;base64," + inspected.diagnostic_maps[layer].png
              }
            />
            <figcaption>
              {measured(inspected.diagnostic_maps[layer].minimum, 1)}–
              {measured(inspected.diagnostic_maps[layer].maximum, 1)}{" "}
              {inspected.diagnostic_maps[layer].unit} · purple to yellow.{" "}
              {inspected.diagnostic_maps.valid_pixels.toLocaleString()} of{" "}
              {inspected.diagnostic_maps.total_pixels.toLocaleString()} pixels
              valid. Unmeasured pixels show the background.
            </figcaption>
          </figure>
        )}
        {captures.length > 0 && (
          <details>
            <summary>Saved point clouds ({captures.length})</summary>
            <ul>
              {captures.map((c) => (
                <li key={c.cloud_id}>
                  <a download href={prefix + "/cloud/" + c.cloud_id + ".ply"}>
                    {new Date(c.created_at).toLocaleString()} � {c.mode} �{" "}
                    {c.retained_points} points
                  </a>
                </li>
              ))}
            </ul>
          </details>
        )}
        <div className="sp-line">
          <label>
            Observation history
            <select
              value={activeHistory ?? ""}
              onFocus={() =>
                void request<typeof runs>("/runs")
                  .then(setRuns)
                  .catch(() => undefined)
              }
              onChange={(e) => setHistoryId(e.target.value)}
            >
              {activeHistory &&
                !runs.some((r) => r.run_id === activeHistory) && (
                  <option value={activeHistory}>{activeHistory}</option>
                )}
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} · {r.pairs} pairs
                </option>
              ))}
            </select>
          </label>
          {activeHistory && (
            <a
              href={
                prefix + "/history?run_id=" + encodeURIComponent(activeHistory)
              }
              download
            >
              Export spatial JSONL
            </a>
          )}
          {activeHistory && (
            <a
              download
              href={
                prefix +
                "/trajectory.csv?run_id=" +
                encodeURIComponent(activeHistory)
              }
            >
              Export metric trajectories CSV
            </a>
          )}
        </div>
      </details>
    </section>
  );
}
