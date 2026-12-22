import { useEffect, useState } from "react";
import { field } from "../field";

interface Totals {
  outcomes?: Record<string,number>;
  rows: number;
  valid: number;
  missing: number;
  zero: number;
  scheduled: number | null;
}
interface Summary {
  hours_left?: number|null;
  cameras: Record<string, Totals>;
  events: number;
  video_free_bytes: number | null;
  video_reserve_bytes: number;
  finalized_video_bytes_per_hour: number | null;
  unavailable_segments: number;
}
export function CollectionIntegrity({ run }: { run: string }) {
  const [open, setOpen] = useState(false);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState("");
  const [project,setProject]=useState<{finalized_project_video_bytes:number;available:number;unavailable:number}>();
  useEffect(() => {
    if (!open) return;
    let current = true;
    setSummary(null);
    setProject(undefined);
    field<{finalized_project_video_bytes:number;available:number;unavailable:number}>("/runs/"+run+"/project-storage").then(v=>{if(current)setProject(v)}).catch(e=>{if(current)setError(String(e))});
    setError("");
    field<Summary>("/runs/" + run + "/review/summary")
      .then((s) => {
        if (current) setSummary(s);
      })
      .catch((e) => {
        if (current) setError(String(e));
      });
    return () => {
      current = false;
    };
  }, [open, run]);
  return (
    <details onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Observation integrity and storage</summary>
      {error && <p role="alert">{error}</p>}
      {summary && (
        <>
          <div className="review-table-wrap">
            <table className="review-table">
              <thead>
                <tr>
                  {[
                    "Camera",
                    "Scheduled",
                    "Journal rows",
                    "Valid",
                    "Missing",
                    "Valid zeros",
                  ].map((s) => (
                    <th key={s}>{s}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(summary.cameras).map(([camera, s]) => (
                  <tr key={camera}>
                    <th>{camera}</th>
                    <td>{s.scheduled ?? "—"}</td>
                    <td>{s.rows}</td>
                    <td>{s.valid}</td>
                    <td>{s.missing}</td>
                    <td>{s.zero}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {Object.entries(summary.cameras).map(([camera,s])=>s.outcomes&&<p key={camera}>{camera} · {Object.entries(s.outcomes).map(([name,n])=>name.replaceAll("_"," ")+" "+n).join(" · ")}</p>)}
          {project&&<p>Project video {(project.finalized_project_video_bytes/2**30).toFixed(2)} GiB in {project.available} clips · {project.unavailable} unavailable</p>}
          {summary.hours_left!=null&&<p>Estimated {summary.hours_left.toFixed(1)} hours to reserve at this session’s video rate. Other disk activity can reduce this time.</p>}
          <p>
            {summary.events} recorded events ·{" "}
            {summary.video_free_bytes === null
              ? "Video destination unavailable"
              : (summary.video_free_bytes / 1073741824).toFixed(2) +
                " GiB currently free"}{" "}
            · {(summary.video_reserve_bytes / 1048576).toFixed(0)} MiB reserve
          </p>
          {summary.finalized_video_bytes_per_hour !== null && (
            <p>
              Finalized video averaged{" "}
              {(summary.finalized_video_bytes_per_hour / 1048576).toFixed(1)}{" "}
              MiB per session hour.
            </p>
          )}
          {summary.unavailable_segments > 0 && (
            <p role="alert">
              {summary.unavailable_segments} indexed segments are unavailable.
            </p>
          )}
          <a
            download={"session-integrity-" + run + ".json"}
            href={"/api/projects/runs/" + run + "/review/summary"}
          >
            Save collection summary
          </a>
        </>
      )}
    </details>
  );
}
