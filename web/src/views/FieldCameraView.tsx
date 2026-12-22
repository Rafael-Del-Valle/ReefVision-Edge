import { useState } from "react";
import { FrameSurface, type FrameTelemetry } from "../components/FrameSurface";
import type { Health } from "../field";

export function FieldCameraView({
  endpoint,
  streamKey,
  label,
  health,
}: {
  endpoint: string;
  streamKey: string;
  label: string;
  health?: Health;
}) {
  const [display, setDisplay] = useState<FrameTelemetry | null>(null);
  const [previewRate,setPreviewRate] = useState(8);
  const format = (n: number | null | undefined) =>
    n == null ? "—" : n.toFixed(1);
  return (
    <>
      <FrameSurface
        endpoint={endpoint}
        streamKey={streamKey}
        label={label}
        targetFps={previewRate}
        onTelemetry={setDisplay}
      />
      <details>
        <summary>Timing and queue</summary>
        <label>Preview rate (FPS)<select value={previewRate} onChange={e=>setPreviewRate(Number(e.target.value))}>{[1,2,4,8,12,15,20,30].map(v=><option key={v}>{v}</option>)}</select></label>
        <p>
          Capture {format(health?.fps)} FPS · inference{" "}
          {format(health?.inference_fps)} FPS · displayed{" "}
          {format(display?.displayedFps)} distinct FPS
        </p>
        <p>
          Model latency p50 {format(health?.inference_p50_ms)} ms · p95{" "}
          {format(health?.inference_p95_ms)} ms ({health?.latency_samples ?? 0}{" "}
          recent successful frames)
        </p>
        <p>
          Capture to browser {format(display?.frameAgeMs)} ms · queue{" "}
          {health?.queue_depth ?? "—"}/1 · inference failures{" "}
          {health?.inference_failures ?? "—"}
        </p>
        <small>
          Browser age uses the station and viewing device clocks. Remote devices
          require synchronized UTC.
        </small>
      </details>
    </>
  );
}
