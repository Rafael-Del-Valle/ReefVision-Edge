import { ApplianceOutages } from "./ApplianceOutages";
import { RecordedTrack } from "./RecordedTrack";
import { SurveyPlot } from "./SurveyPlot";
import { useEffect, useState } from "react";
import { request } from "../api";
import { field, errorText } from "../field";
import type { Project } from "../field";
import type { SourceRecord } from "../types";
type Peer = {
  id: string;
  name: string;
  online: boolean;
  received: number | null;
  status: {
    projects: {
      name: string;
      cameras: { name: string; state: string; recording: boolean }[];
    }[];
    resource: { ram_available_mb: number };
  } | null;
};
type Route = { id: string; name: string; kind: string; target: string };
type Queue = {
  id: number;
  state: string;
  tag: string;
  attempts: number;
  last_error?: string;
};
type Auto = {
  enabled: boolean;
  start_on_boot: boolean;
  switch_active_low: boolean;
  led_active_low: boolean;
  blink_hz: number;
  adapter: string;
  project_id: string | null;
  switch_pin: number | null;
  leds: Record<string, number>;
  schedule_start: string | null;
  schedule_end: string | null;
  timezone: string;
  thermal_stop_c: number | null;
  debounce_seconds: number;
  bus: number;
  address: number;
};
const send = <T,>(path: string, method: string, body?: unknown) =>
  request<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
export function StationSettings({ sources }: { sources: SourceRecord[] }) {
  const [id, setId] = useState(""),
    [routes, setRoutes] = useState<Route[]>([]),
    [peers, setPeers] = useState<Peer[]>([]),
    [queue, setQueue] = useState<Queue[]>([]),
    [projects, setProjects] = useState<Project[]>([]),
    [auto, setAuto] = useState<Auto | null>(null);
  const [name, setName] = useState(""),
    [peer, setPeer] = useState(""),
    [token, setToken] = useState(""),
    [route, setRoute] = useState({
      name: "",
      kind: "webhook",
      target: "",
      credential: "",
      user: "",
      destination: "",
      cooldown: 30,
      severity: "info",
    });
  const [offsetMs, setOffsetMs] = useState(0);
  const [trackRevision, setTrackRevision] = useState(0);
  const [telemetryFormat, setTelemetryFormat] = useState('srt');
  const [videoUtc, setVideoUtc] = useState('');
  const [source, setSource] = useState(""),
    [message, setMessage] = useState(""),
    [mode, setMode] = useState(""),
    [controllerError, setControllerError] = useState<string | null>(null);
  const refresh = async () => {
    const [s, r, p, q, a, ps] = await Promise.all([
      request<{ id: string }>("/api/station/status"),
      request<Route[]>("/api/station/routes"),
      request<Peer[]>("/api/station/peers"),
      request<Queue[]>("/api/station/queue"),
      request<{ config: Auto; led: string; error: string | null }>("/api/automation/status"),
      field<Project[]>(""),
    ]);
    setId(s.id);
    setRoutes(r);
    setPeers(p);
    setQueue(q);
    setAuto(a.config);
    setMode(a.led);
    setControllerError(a.error);
    setProjects(ps);
  };
  useEffect(() => {
    void refresh().catch((e) => setMessage(errorText(e)));
  }, []);
  const act = async (task: () => Promise<unknown>) => {
    try {
      await task();
      await refresh();
      setMessage("Saved.");
    } catch (e) {
      setMessage(errorText(e));
    }
  };
  return (
    <section className="field-workspace panel field-editor">
      <h2>Station and deployment</h2>
      {message && <p role="status">{message}</p>}
      <details>
        <summary>Remote stations and delivery</summary>
        <p>Station ID · {id}</p>
        <button
          onClick={() => void refresh().catch((e) => setMessage(errorText(e)))}
        >
          Refresh stations
        </button>
        {peers.map((p) => (
          <fieldset key={p.id}>
            <legend>{p.name}</legend>
            <p>
              {p.online ? "Online" : "Offline"} · {p.id}
            </p>
            {p.status?.projects?.map((v) => (
              <p key={v.name}>
                {v.name} ·{" "}
                {v.cameras
                  .map(
                    (c) =>
                      c.name +
                      " " +
                      c.state +
                      (c.recording ? " (recording)" : ""),
                  )
                  .join(", ")}
              </p>
            ))}
            {p.status?.resource && (
              <p>{p.status.resource.ram_available_mb} MB available</p>
            )}
            <button
              onClick={() =>
                void act(() => send("/api/station/peers/" + p.id, "DELETE"))
              }
            >
              Revoke enrollment
            </button>
          </fieldset>
        ))}
        <div className="field-grid">
          <label>
            Remote station ID
            <input value={peer} onChange={(e) => setPeer(e.target.value)} />
          </label>
          <label>
            Station name
            <input value={name} onChange={(e) => setName(e.target.value)} />
          </label>
        </div>
        <button
          disabled={!name || !peer}
          onClick={() =>
            void act(async () => {
              const res = await send<{ token: string }>(
                "/api/station/peers",
                "POST",
                { id: peer, name },
              );
              setToken(res.token);
            })
          }
        >
          Enroll station
        </button>
        {token && (
          <label>
            Enrollment token · copy to the reporting station
            <input readOnly value={token} />
            <button onClick={() => setToken("")}>Hide token</button>
          </label>
        )}
        <h3>Notification and reporting routes</h3>
        {routes.map((r) => (
          <p key={r.id}>
            {r.name} · {r.kind} · {r.target}{" "}
            <button
              onClick={() =>
                void act(() => send("/api/station/routes/" + r.id, "DELETE"))
              }
            >
              Remove
            </button>
          </p>
        ))}
        <div className="field-grid">
          <label>
            Route name
            <input
              value={route.name}
              onChange={(e) => setRoute({ ...route, name: e.target.value })}
            />
          </label>
          <label>
            Adapter
            <select
              value={route.kind}
              onChange={(e) => setRoute({ ...route, kind: e.target.value })}
            >
              {["webhook", "mqtt", "email", "lorawan", "central"].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label>
            Encrypted endpoint
            <input
              value={route.target}
              onChange={(e) => setRoute({ ...route, target: e.target.value })}
            />
          </label>
          <label>
            Credential environment variable
            <input
              placeholder="REEFVISION_EDGE_SECRET_…"
              value={route.credential}
              onChange={(e) =>
                setRoute({ ...route, credential: e.target.value })
              }
            />
          </label>
          <label>
            Minimum severity
            <select
              value={route.severity}
              onChange={(e) => setRoute({ ...route, severity: e.target.value })}
            >
              {["info", "warning", "critical"].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <label>
            Cooldown (s)
            <input
              type="number"
              min="0"
              value={route.cooldown}
              onChange={(e) =>
                setRoute({ ...route, cooldown: Number(e.target.value) })
              }
            />
          </label>
          {["mqtt", "email"].includes(route.kind) && (
            <>
              <label>
                Username or sender
                <input
                  value={route.user}
                  onChange={(e) => setRoute({ ...route, user: e.target.value })}
                />
              </label>
              <label>
                Topic or recipient
                <input
                  value={route.destination}
                  onChange={(e) =>
                    setRoute({ ...route, destination: e.target.value })
                  }
                />
              </label>
            </>
          )}
        </div>
        <button
          disabled={!route.name || !route.target}
          onClick={() =>
            void act(() => send("/api/station/routes", "POST", route))
          }
        >
          Save route
        </button>
        <h3>Delivery history</h3>
        {queue.slice(0, 20).map((q) => (
          <p key={q.id}>
            {q.tag} · {q.state} · {q.attempts} attempts {q.last_error}
          </p>
        ))}
      </details>
      {auto && (
        <details>
          <summary>Headless monitoring and physical controls</summary>
          {controllerError && <p role="alert">{controllerError}</p>}
          <p>Current indicator · {mode}</p>
          <div className="field-grid">
            <label>
              Project
              <select
                value={auto.project_id ?? ""}
                onChange={(e) =>
                  setAuto({ ...auto, project_id: e.target.value || null })
                }
              >
                <option value="">Select project</option>
                {projects
                  .filter((p) => !p.archived)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
              </select>
            </label>
            <label>
              <input type="checkbox" checked={auto.start_on_boot} onChange={e => setAuto({ ...auto, start_on_boot: e.target.checked })}/>
              Start the selected project when the service starts
            </label>
            <label>
              GPIO adapter
              <select
                value={auto.adapter}
                onChange={(e) => setAuto({ ...auto, adapter: e.target.value })}
              >
                {["off", "simulated", "mcp23017"].map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </label>
            {auto.adapter !== "off" && <>
              <label>
                Switch wiring
                <select value={auto.switch_active_low ? "low" : "high"} onChange={e => setAuto({ ...auto, switch_active_low: e.target.value === "low" })}>
                  <option value="low">Active low with internal pull-up</option><option value="high">Active high with external pull-down</option>
                </select>
              </label>
              <label>
                LED wiring
                <select value={auto.led_active_low ? "low" : "high"} onChange={e => setAuto({ ...auto, led_active_low: e.target.value === "low" })}>
                  <option value="high">Active high</option><option value="low">Active low</option>
                </select>
              </label>
              <label>
                Inference indicator frequency (Hz)
                <input type="number" min="0.1" max="2" step="0.1" value={auto.blink_hz} onChange={e => setAuto({ ...auto, blink_hz: Number(e.target.value) })}/>
              </label>
            </>}
            {(["schedule_start", "schedule_end"] as const).map((k) => (
              <label key={k}>
                {k.replace("_", " ")}
                <input
                  type="time"
                  value={auto[k] ?? ""}
                  onChange={(e) =>
                    setAuto({ ...auto, [k]: e.target.value || null })
                  }
                />
              </label>
            ))}
            <label>
              Timezone
              <input
                value={auto.timezone}
                onChange={(e) => setAuto({ ...auto, timezone: e.target.value })}
              />
            </label>
            {(
              [
                "bus",
                "address",
                "switch_pin",
                "debounce_seconds",
                "thermal_stop_c",
              ] as const
            ).map((k) => (
              <label key={k}>
                {k.replaceAll("_", " ")}
                <input
                  type="number"
                  step="any"
                  value={auto[k] ?? ""}
                  onChange={(e) =>
                    setAuto({
                      ...auto,
                      [k]: e.target.value ? Number(e.target.value) : null,
                    })
                  }
                />
              </label>
            ))}
            {["red", "yellow", "green", "blue"].map((k) => (
              <label key={k}>
                {k} LED pin
                <input
                  type="number"
                  min="0"
                  max="7"
                  value={auto.leds[k] ?? ""}
                  onChange={(e) => {
                    const leds = { ...auto.leds };
                    if (e.target.value === "") delete leds[k];
                    else leds[k] = Number(e.target.value);
                    setAuto({ ...auto, leds });
                  }}
                />
              </label>
            ))}
            <label>
              <input
                type="checkbox"
                checked={auto.enabled}
                onChange={(e) =>
                  setAuto({ ...auto, enabled: e.target.checked })
                }
              />
              Enable controller
            </label>
          </div>
          <button
            onClick={() =>
              void act(() => send("/api/automation/config", "PUT", auto))
            }
          >
            Save field controller
          </button>
          <ApplianceOutages />
        </details>
      )}
      <details>
        <summary>Import timed video telemetry</summary>
        <div className="field-grid">
          <label>
            Recorded source
            <select value={source} onChange={(e) => setSource(e.target.value)}>
              <option value="">Select footage</option>
              {sources
                .filter((s) => s.kind === "video")
                .map((v) => (
                  <option value={v.id} key={v.id}>
                    {v.name}
                  </option>
                ))}
            </select>
          </label>
          <label>
            Video time offset (ms)
            <input
              type="number"
              min={-86400000}
              max={86400000}
              step={1}
              value={offsetMs}
              onChange={(e) => setOffsetMs(Number(e.target.value))}
            />
          </label>
          <label>Telemetry format<select value={telemetryFormat} onChange={e=>setTelemetryFormat(e.target.value)}>{["srt","csv","json","gpx"].map(v=><option key={v} value={v}>{v.toUpperCase()}</option>)}</select></label>
          {telemetryFormat === "gpx" && <label>Video start with UTC offset<input value={videoUtc} placeholder="2026-01-01T12:00:00Z" onChange={e=>setVideoUtc(e.target.value)}/></label>}
          {(telemetryFormat === "csv" || telemetryFormat === "json") && <p>Use start_ms and end_ms on the video clock, latitude and longitude in WGS84 degrees. Leave both coordinates empty for a gap.</p>}
          <label>
            {telemetryFormat === "srt" ? "DJI-compatible SRT file" : telemetryFormat.toUpperCase()+" platform track file"}
            <input
              disabled={!source}
              type="file"
              accept={"."+telemetryFormat}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f)
                  void act(async () => {
                    await field("/telemetry", "PUT", {
                      source_id: source,
                      text: await f.text(),
                      provenance: f.name,
                      offset_ms: offsetMs,
                      format: telemetryFormat,
                      video_start_utc: videoUtc || null,
                    });
                    setTrackRevision((previous) => previous + 1);
                  });
              }}
            />
          </label>
        </div>
        {source && <><RecordedTrack source={source} revision={trackRevision} /><SurveyPlot key={source} source={source}/></>}
      </details>
    </section>
  );
}
