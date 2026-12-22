import { CollectionIntegrity } from "./CollectionIntegrity";
import { useEffect, useState } from "react";
import { field } from "../field";

interface Segment {
  id: string;
  name: string;
  kind: string;
}
interface Clip extends Segment {
  camera: string;
  frames: number;
  fps: number;
  capture_start: number;
  capture_end: number;
}
interface Entry {
  id: string;
  ts: number;
  kind: string;
  counts: number[] | null;
  frame: string | null;
  label: string;
}
interface Timeline {
  items: Entry[];
  classes: string[];
  more: boolean;
}
interface Match {
  frame: number;
  match: string;
  offset_seconds: number;
  held: boolean;
}
const utc = (t: number) =>
  new Date(t * 1000).toISOString().slice(0, 23).replace("T", " ");

function ClipViewer({ run, id }: { run: string; id: string }) {
  const path = "/runs/" + run + "/review/segments/" + id;
  const [clip, setClip] = useState<Clip | null>(null);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [number, setNumber] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [loaded, setLoaded] = useState(-1);
  const [match, setMatch] = useState<Match | null>(null);
  const [error, setError] = useState("");
  const [page, setPage] = useState(0);
  const [interval, setInterval] = useState({ from: "", to: "" });
  useEffect(() => {
    let current = true;
    field<Clip>(path)
      .then((v) => {
        if (current) setClip(v);
      })
      .catch((e) => {
        if (current) setError(String(e));
      });
    return () => {
      current = false;
    };
  }, [path]);
  useEffect(() => {
    if (!clip) return;
    let current = true;
    const query = new URLSearchParams({ offset: String(page * 50) });
    if (interval.from !== "")
      query.set("start", String(clip.capture_start + Number(interval.from)));
    if (interval.to !== "")
      query.set("end", String(clip.capture_start + Number(interval.to)));
    setTimeline(null);
    setError("");
    field<Timeline>(path + "/timeline?" + query)
      .then((v) => {
        if (current) setTimeline(v);
      })
      .catch((e) => {
        if (current) setError(String(e));
      });
    return () => {
      current = false;
    };
  }, [clip, interval, page, path]);
  useEffect(() => {
    if (!playing || !clip || loaded !== number) return;
    if (number + 1 >= clip.frames) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setNumber((n) => n + 1), 250);
    return () => clearTimeout(timer);
  }, [playing, loaded, number, clip]);
  async function seek(entry: Entry) {
    setPlaying(false);
    setError("");
    const query = new URLSearchParams({ ts: String(entry.ts) });
    if (entry.frame !== null) query.set("frame_id", entry.frame);
    try {
      const result = await field<Match>(path + "/locate?" + query);
      setNumber(result.frame);
      setMatch(result);
    } catch (e) {
      setError(String(e));
    }
  }
  return (
    <>
      {error && <p role="alert">{error}</p>}
      {clip && (
        <>
          <p>
            {clip.camera} · {clip.kind} · {utc(clip.capture_start)} to{" "}
            {utc(clip.capture_end)} UTC
          </p>
          <img
            className="recorded-review-image"
            key={number}
            alt={"Recorded frame " + (number + 1)}
            src={"/api/projects" + path + "/frame.jpg?number=" + number}
            onLoad={() => setLoaded(number)}
            onError={() => {
              setError("The selected recording frame could not be decoded.");
              setPlaying(false);
            }}
          />
          <label>
            Recorded frame {number + 1} of {clip.frames} ·{" "}
            {(number / clip.fps).toFixed(2)} s in clip
            <input
              type="range"
              min={0}
              max={clip.frames - 1}
              value={number}
              onChange={(e) => {
                setNumber(Number(e.target.value));
                setMatch(null);
                setPlaying(false);
              }}
            />
          </label>
          <div className="field-actions">
            <button
              type="button"
              onClick={() => {
                if (!playing && number === clip.frames - 1) setNumber(0);
                setPlaying(!playing);
                setMatch(null);
              }}
            >
              {playing ? "Pause review" : "Play frame review"}
            </button>
            <small>
              Up to 4 frames/s · recorded at {clip.fps.toFixed(2)} FPS
            </small>
            <a href={"/api/projects/runs/" + run + "/files/" + id}>
              Save original recording
            </a>
          </div>
          {match && (
            <p role="status">
              {match.match} · capture offset{" "}
              {Math.round(match.offset_seconds * 1000)} ms
              {match.held && " · repeated video frame"}
            </p>
          )}
          {clip.camera === "multiple" ? (
            <p>
              Select an individual camera recording to inspect its observations.
            </p>
          ) : (
            <>
              <h4>Observations and events</h4>
              <div className="field-grid">
                {(["from", "to"] as const).map((k) => (
                  <label key={k}>
                    {k === "from" ? "From" : "Through"} capture second
                    <input
                      type="number"
                      step="any"
                      min="0"
                      value={interval[k]}
                      onChange={(e) => {
                        setInterval({ ...interval, [k]: e.target.value });
                        setPage(0);
                      }}
                    />
                  </label>
                ))}
              </div>
              {timeline && (
                <>
                  <div className="review-table-wrap">
                    <table className="review-table">
                      <thead>
                        <tr>
                          <th>UTC</th>
                          <th>Record</th>
                          <th>Model counts / event</th>
                          <th>Frame</th>
                        </tr>
                      </thead>
                      <tbody>
                        {timeline.items.map((row) => (
                          <tr key={row.kind + row.id}>
                            <td>{utc(row.ts)}</td>
                            <td>{row.kind}</td>
                            <td>
                              {row.kind === "event"
                                ? row.label
                                : row.counts === null
                                  ? "Missing observation"
                                  : row.counts
                                      .map(
                                        (n, i) => timeline.classes[i] + " " + n,
                                      )
                                      .join(" · ")}
                            </td>
                            <td>
                              <button
                                type="button"
                                onClick={() => void seek(row)}
                              >
                                Locate
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {!timeline.items.length && (
                    <p>No observations or events in this capture interval.</p>
                  )}
                  {(page > 0 || timeline.more) && (
                    <div className="field-actions">
                      <button
                        disabled={page === 0}
                        onClick={() => setPage((p) => p - 1)}
                      >
                        Earlier records
                      </button>
                      <button
                        disabled={!timeline.more}
                        onClick={() => setPage((p) => p + 1)}
                      >
                        Later records
                      </button>
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </>
      )}
    </>
  );
}

function SegmentBrowser({ run }: { run: string }) {
  const [page, setPage] = useState(0);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [id, setId] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let current = true;
    setId("");
    setSegments([]);
    setError("");
    field<Segment[]>(
      "/runs/" + run + "/review/segments?limit=41&offset=" + page * 40,
    )
      .then((items) => {
        if (current) {
          setSegments(items);
          setId(items[0]?.id ?? "");
        }
      })
      .catch((e) => {
        if (current) setError(String(e));
      });
    return () => {
      current = false;
    };
  }, [run, page]);
  return (
    <div className="segment-browser">
      {error && <p role="alert">{error}</p>}
      {segments.length > 0 ? (
        <label>
          Recording segment
          <select value={id} onChange={(e) => setId(e.target.value)}>
            {segments.slice(0, 40).map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
      ) : (
        <p>No finalized segments on this page.</p>
      )}
      {(page > 0 || segments.length > 40) && (
        <div className="field-actions">
          <button disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
            Newer segments
          </button>
          <button
            disabled={segments.length <= 40}
            onClick={() => setPage((p) => p + 1)}
          >
            Older segments
          </button>
        </div>
      )}
      {id && <ClipViewer key={id} run={run} id={id} />}
    </div>
  );
}

export function RecordingReview({ run }: { run: string }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <CollectionIntegrity run={run} />
      <details onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary>Review recorded imagery and observations</summary>
        {open && <SegmentBrowser key={run} run={run} />}
      </details>
    </>
  );
}
