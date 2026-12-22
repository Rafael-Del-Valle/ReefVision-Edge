import { useEffect, useState } from "react";
import { field, errorText, type Cam, type Project, type Run } from "../field";
import type { SourceRecord } from "../types";

interface Witness {
  identity: { source_kind: string };
  observed: {
    capture_frames: number;
    inference_frames: number;
    fps: number;
    width: number;
    height: number;
    capture_mode?: { pixel_format: string };
    inference_error?: string;
    recording_error?: string;
  };
  sample?: { decoded_frames: number; held: number };
  verified_sample: boolean;
}
interface Report {
  run: string;
  cameras: Record<string, Witness>;
}

export function CameraCheck({
  camera,
  project,
  source,
}: {
  camera: Cam;
  project: Project;
  source?: SourceRecord;
}) {
  const [report, setReport] = useState<Report>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [download, setDownload] = useState("");
  const key = JSON.stringify([camera, project.video_dir, project.excel_dir]);
  useEffect(() => {
    setReport(undefined);
    setError("");
  }, [key]);
  useEffect(() => {
    if (!report) return;
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
    );
    setDownload(url);
    return () => URL.revokeObjectURL(url);
  }, [report]);
  const details = report?.cameras[camera.id];
  async function check() {
    setBusy(true);
    setReport(undefined);
    setError("");
    try {
      const { id, archived, ...rest } = project;
      void id;
      void archived;
      setReport(
        await field<Report>("/check-camera", "POST", {
          ...rest,
          name: "Camera check",
          cameras: [camera],
        }),
      );
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <details>
      <summary>Camera qualification</summary>
      <ol>
        <li>
          {source
            ? (source.kind === "video"
                ? "Recorded input · "
                : "Registered camera · ") + source.name
            : "Register a camera or import footage below, then select a source."}
        </li>
        <li>
          Choose a camera mode under Camera settings. Requested{" "}
          {camera.width || "native"} × {camera.height || "native"} at{" "}
          {camera.fps || "driver"} FPS.
        </li>
        <li>
          Select a model and both save folders. The check opens only this
          source, runs inference and saves a short raw MJPEG clip with a frame
          clock in a separate session.
        </li>
      </ol>
      <button
        type="button"
        disabled={
          busy ||
          !source ||
          !camera.model_id ||
          !project.video_dir ||
          !project.excel_dir
        }
        onClick={() => void check()}
      >
        {busy ? "Recording and checking sample…" : "Record 10-second sample"}
      </button>
      {error && <p role="alert">{error}</p>}
      {details && (
        <div aria-live="polite">
          <strong>
            {details.verified_sample
              ? "Sample and inference verified"
              : "Check source, driver, model or output"}
          </strong>
          <p>
            {details.identity.source_kind === "video"
              ? "Recorded input"
              : "Camera input"}{" "}
            · {details.observed.width ?? "—"} × {details.observed.height ?? "—"}{" "}
            · {details.observed.fps?.toFixed(2) ?? "—"} FPS ·{" "}
            {details.observed.capture_mode?.pixel_format ||
              "Format unavailable"}
          </p>
          <p>
            {details.observed.capture_frames ?? 0} captures ·{" "}
            {details.observed.inference_frames ?? 0} inferences ·{" "}
            {details.sample?.decoded_frames ?? 0} decoded frames ·{" "}
            {details.sample?.held ?? 0} held
          </p>
          <p>
            {details.observed.recording_error ||
              details.observed.inference_error}
          </p>
          <a href={download} download={"camera-check-" + report?.run + ".json"}>
            Save camera report
          </a>
        </div>
      )}
    </details>
  );
}

export function PartitionExport({ run }: { run: Run }) {
  const [unit, setUnit] = useState("day"),
    [fmt, setFmt] = useState("csv"),
    [busy, setBusy] = useState(false),
    [status, setStatus] = useState("");
  const save = async () => {
    setBusy(true);
    setStatus("");
    try {
      const out = await field<{
        manifest: string;
        rows: number;
        parts: number;
      }>(
        "/runs/" + run.id + "/exports/partitions?unit=" + unit + "&fmt=" + fmt,
        "POST",
      );
      setStatus(
        out.rows.toLocaleString() +
          " rows in " +
          out.parts +
          " files · " +
          out.manifest,
      );
    } catch (e) {
      setStatus(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <details>
      <summary>Partition observations</summary>
      <p>
        Export a stopped session into its workbook folder. Restarting verifies
        completed parts and restores missing parts. Each file contains up to
        10,000 observations.
      </p>
      <div className="field-actions">
        <label>
          Session interval
          <select value={unit} onChange={(e) => setUnit(e.target.value)}>
            <option value="day">Daily</option>
            <option value="hour">Hourly</option>
          </select>
        </label>
        <label>
          Format
          <select value={fmt} onChange={(e) => setFmt(e.target.value)}>
            <option value="csv">CSV</option>
            <option value="parquet">Parquet · requires PyArrow</option>
          </select>
        </label>
        <button
          disabled={busy || run.status === "running"}
          onClick={() => void save()}
        >
          {busy ? "Verifying and exporting…" : "Export or resume"}
        </button>
      </div>
      <p role="status" style={{ overflowWrap: "anywhere" }}>
        {status}
      </p>
    </details>
  );
}

export function OutputFiles({ run }: { run: Run }) {
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<{ items: Run["outputs"]; more: boolean }>();
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    setData(undefined);
    setError("");
    field<{ items: Run["outputs"]; more: boolean }>(
      "/runs/" + run.id + "/outputs?offset=" + offset,
    )
      .then((r) => {
        if (live) setData(r);
      })
      .catch((e) => {
        if (live) setError(errorText(e));
      });
    return () => {
      live = false;
    };
  }, [run.id, offset, run.status]);
  return (
    <>
      {error && <p role="alert">{error}</p>}
      {data?.items.map((o) => (
        <p key={o.id}>
          <a href={"/api/projects/runs/" + run.id + "/files/" + o.id}>
            {o.path.split(/[\\/]/).pop()}
          </a>{" "}
          · {o.kind}
        </p>
      ))}
      {(offset > 0 || data?.more) && (
        <div className="field-actions">
          <button disabled={!offset} onClick={() => setOffset(offset - 50)}>
            Newer files
          </button>
          <button disabled={!data?.more} onClick={() => setOffset(offset + 50)}>
            Older files
          </button>
        </div>
      )}
    </>
  );
}

interface Resources {
  cpu_pct: number;
  rss_mib: number;
  free_bytes: number | null;
  low_space: boolean;
  hottest_sensor_c: number | null;
  gpu: {
    utilization: number | null;
    memory_mib: number | null;
    temperature_c: number | null;
  }[];
}

export function ResourceStatus({ id }: { id: string }) {
  const [stats, setStats] = useState<Resources>();
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true,
      timer = 0;
    async function refresh() {
      try {
        const sample = await field<Resources>("/runs/" + id + "/resources");
        if (live) {
          setStats(sample);
          setError("");
        }
      } catch (e) {
        if (live) setError(errorText(e));
      } finally {
        if (live) timer = window.setTimeout(refresh, 15000);
      }
    }
    void refresh();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [id]);
  return (
    <>
      {stats?.low_space && (
        <p role="alert">
          Video storage is unavailable or within twice the configured reserve.
        </p>
      )}
      <details>
        <summary>Station resources</summary>
        {error && <p role="alert">{error}</p>}
        {stats && (
          <>
            <p>
              Host CPU {stats.cpu_pct.toFixed(1)}% · Edge{" "}
              {stats.rss_mib.toFixed()} MiB ·{" "}
              {stats.free_bytes === null
                ? "Disk unavailable"
                : (stats.free_bytes / 2 ** 30).toFixed(1) + " GiB free"}
            </p>
            {stats.gpu.map((g, i) => (
              <p key={i}>
                GPU {i} · {g.utilization ?? "—"}% · {g.memory_mib ?? "—"} MiB ·{" "}
                {g.temperature_c ?? "—"} °C
              </p>
            ))}
            {stats.hottest_sensor_c !== null && (
              <p>
                Hottest reported sensor {stats.hottest_sensor_c.toFixed(1)} °C
              </p>
            )}
          </>
        )}
      </details>
    </>
  );
}
