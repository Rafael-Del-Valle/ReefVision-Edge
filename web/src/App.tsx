import { version as dashboardVersion } from "../package.json";
import { useCallback, useEffect, useState } from "react";

import { api } from "./api";
import type {
  Capabilities,
  CaptureDevice,
  FieldSwitchPreferences,
  ModelRecord,
  MonitorStatus,
  PublicSettings,
  SessionRecord,
  SessionCreateOptions,
  SourceRecord,
} from "./types";
import { Monitor } from "./views/Monitor";
import { Models } from "./views/Models";
import { Sessions } from "./views/Sessions";
import { Appearance } from "./components/Appearance";
import { Settings } from "./views/Settings";

import { Projects } from "./views/Projects";
import { StationSettings } from "./views/StationSettings";
import { ProjectMonitor, DataRuns, Events } from "./views/FieldOperations";
import { SpatialMonitor } from "./views/SpatialMonitor";
import { field } from "./field";
import type { RunSummary } from "./field";
import "./field.css";

const tabs = {
  projects: "Projects",
  monitor: "Monitor",
  spatial: "Spatial Monitor",
  models: "Models",
  events: "Events",
  sessions: "Recordings and Data",
  settings: "Settings",
} as const;
type View = keyof typeof tabs;

interface StationData {
  models: ModelRecord[];
  sources: SourceRecord[];
  sessions: SessionRecord[];
  capabilities: Capabilities;
  settings: PublicSettings;
  fieldSwitch: FieldSwitchPreferences;
  captureDevices: CaptureDevice[];
  monitorStatus: MonitorStatus;
}

function upsertById<T extends { id: string }>(values: T[], value: T): T[] {
  return [value, ...values.filter((item) => item.id !== value.id)];
}

function captureIsOwned(
  sessions: SessionRecord[],
  sources: SourceRecord[],
  monitorStatus: MonitorStatus,
): boolean {
  if (["connecting", "receiving", "stalled"].includes(monitorStatus.state))
    return true;
  const cameraIds = new Set(
    sources
      .filter((source) => source.kind === "camera")
      .map((source) => source.id),
  );
  const activeCameraSessions = sessions.filter(
    (session) =>
      ["queued", "running"].includes(session.status) &&
      cameraIds.has(session.source_id),
  );
  if (monitorStatus.state === "disconnected")
    return activeCameraSessions.some(
      (session) => session.source_id !== monitorStatus.source_id,
    );
  return activeCameraSessions.length > 0;
}

export function App() {
  const [view, setView] = useState<View>("monitor");
  const [data, setData] = useState<StationData | null>(null);
  const [fieldRun, setFieldRun] = useState<string | null>(null);
  const openRun = (id: string) => {
    setFieldRun(id);
    setView("monitor");
  };
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const load = useCallback(async () => {
    const [
      models,
      sources,
      sessions,
      capabilities,
      settings,
      fieldSwitch,
      monitorStatus,
      activeProjects,
    ] = await Promise.all([
      api.models(),
      api.sources(),
      api.sessions(),
      api.capabilities(),
      api.settings(),
      api.fieldSwitchConfig(),
      api.monitorStatus(),
      field<RunSummary[]>("/runs/active").catch(() => []),
    ]);
    const activeProject = activeProjects?.[0]?.id;
    if (activeProject) setFieldRun(activeProject);
    setData({
      models,
      sources,
      sessions,
      capabilities,
      settings,
      fieldSwitch,
      captureDevices: [],
      monitorStatus,
    });
    setActiveSessionId((current) => current ?? sessions[0]?.id ?? null);
    setError(null);
    if (!activeProject && !captureIsOwned(sessions, sources, monitorStatus)) {
      void api
        .captureDevices()
        .then((devices) =>
          setData((current) =>
            current ? { ...current, captureDevices: devices } : current,
          ),
        )
        .catch(() => undefined);
    }
  }, []);

  const pollActiveState = useCallback(async () => {
    const [sessions, monitorStatus] = await Promise.all([
      api.sessions(),
      api.monitorStatus(),
    ]);
    setData((current) =>
      current ? { ...current, sessions, monitorStatus } : current,
    );
  }, []);

  const refreshCameras = useCallback(async () => {
    if (
      !data ||
      captureIsOwned(data.sessions, data.sources, data.monitorStatus)
    )
      return;
    const captureDevices = await api.captureDevices(true);
    setData((current) => (current ? { ...current, captureDevices } : current));
  }, [data]);

  useEffect(() => {
    let active = true;
    void load().catch((reason: unknown) => {
      if (active)
        setError(reason instanceof Error ? reason.message : "Unknown error");
    });
    return () => {
      active = false;
    };
  }, [load, retry]);

  useEffect(() => {
    if (
      !data?.sessions.some((session) =>
        ["queued", "running"].includes(session.status),
      ) &&
      !["connecting", "receiving", "replaying"].includes(
        data?.monitorStatus.state ?? "idle",
      )
    )
      return;
    const timer = window.setInterval(
      () => void pollActiveState().catch(() => undefined),
      500,
    );
    return () => window.clearInterval(timer);
  }, [data?.sessions, data?.monitorStatus.state, pollActiveState]);

  if (error || !data) {
    return (
      <main className="startup-shell">
        <div className="startup-card panel">
          <div className="brand-mark">RV</div>
          <p className="eyebrow">ReefVision-Edge</p>
          {error ? (
            <>
              <h1 role="alert">Could not load station data</h1>
              <p>{error}</p>
              <button
                className="primary"
                onClick={() => setRetry((value) => value + 1)}
              >
                Retry
              </button>
            </>
          ) : (
            <>
              <h1>Connecting to local service</h1>
              <p>No network connection is required.</p>
              <div className="loading-line" />
            </>
          )}
        </div>
      </main>
    );
  }

  const openSession = (id: string) => {
    setActiveSessionId(id);
    setFieldRun(null);
    setView("monitor");
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">RV</div>
          <div>
            <strong>ReefVision-Edge</strong>
            <span>Scientific field station</span>
          </div>
        </div>
        <nav role="tablist" aria-label="Primary views">
          {(Object.keys(tabs) as View[]).map((item) => (
            <button
              key={item}
              role="tab"
              aria-selected={view === item}
              onClick={() => setView(item)}
            >
              {tabs[item]}
            </button>
          ))}
        </nav>
        <div className="topbar-status">
          <span className="connection-light" />
          Offline ready
        </div>
      </header>
      <main>
        {view === "projects" && (
          <Projects
            sources={data.sources}
            models={data.models}
            devices={data.captureDevices}
            onModels={() => setView("models")}
            onStarted={openRun}
            onSource={(v) =>
              setData((d) =>
                d ? { ...d, sources: upsertById(d.sources, v) } : d,
              )
            }
          />
        )}
        {view === "spatial" && (
          <SpatialMonitor sources={data.sources} activeRunId={fieldRun} />
        )}
        {view === "events" && <Events />}
        {view === "sessions" && <DataRuns open={openRun} />}
        {view === "monitor" && fieldRun && (
          <ProjectMonitor id={fieldRun} onExit={() => setFieldRun(null)} />
        )}
        {view === "monitor" && !fieldRun ? (
          <Monitor
            models={data.models}
            sources={data.sources}
            sessions={data.sessions}
            captureDevices={data.captureDevices}
            monitorStatus={data.monitorStatus}
            captureOwned={captureIsOwned(
              data.sessions,
              data.sources,
              data.monitorStatus,
            )}
            overlayCapabilities={data.capabilities.overlay_capabilities}
            activeSessionId={activeSessionId}
            onActiveSession={setActiveSessionId}
            onStart={async (options: SessionCreateOptions) => {
              const created = await api.createSession(options);
              setActiveSessionId(created.id);
              await api.startSession(created.id);
              await pollActiveState();
            }}
            onStop={async (id) => {
              await api.stopSession(id);
              await pollActiveState();
            }}
            onVideoUpload={async (video) => {
              const imported = await api.importVideo(video);
              setData((current) =>
                current
                  ? {
                      ...current,
                      sources: upsertById(current.sources, imported),
                    }
                  : current,
              );
            }}
            onCamera={async (device) => {
              const registered = await api.registerCamera(device);
              setData((current) =>
                current
                  ? {
                      ...current,
                      sources: upsertById(current.sources, registered),
                    }
                  : current,
              );
            }}
            onRefreshCameras={refreshCameras}
            onPreview={async (sourceId) => {
              await api.selectMonitor(sourceId);
              await pollActiveState();
            }}
          />
        ) : null}
        {view === "sessions" ? (
          <Sessions
            sessions={data.sessions}
            models={data.models}
            sources={data.sources}
            onOpen={openSession}
          />
        ) : null}
        {view === "models" ? (
          <Models
            models={data.models}
            onModelRegistered={async (registered) => {
              const models = registered
                ? upsertById(data.models, registered)
                : await api.models();
              setData((current) =>
                current ? { ...current, models } : current,
              );
            }}
          />
        ) : null}
        {view === "settings" && (
          <>
            <Appearance />
            <StationSettings sources={data.sources} />
          </>
        )}
        {view === "settings" ? (
          <Settings
            capabilities={data.capabilities}
            settings={data.settings}
            fieldSwitch={data.fieldSwitch}
            onFieldSwitchChange={async (preferences) => {
              const saved = await api.saveFieldSwitchConfig(preferences);
              setData((current) =>
                current ? { ...current, fieldSwitch: saved } : current,
              );
            }}
          />
        ) : null}
      </main>
      <footer>
        <span>ReefVision Edge v{dashboardVersion} Field Optimization Edition</span>
        <span>Local-first · no cloud dependency</span>
      </footer>
    </div>
  );
}
