import { useState } from "react";
import { field, errorText } from "../field";

type Mark = {
  use: "control" | "check";
  x: string;
  y: string;
  latitude: string;
  longitude: string;
};
type Result = {
  type: "Feature";
  geometry: { coordinates: [number, number] };
  properties: {
    error_allowance_m: number;
    independent_check_residuals_m: number[];
  };
};
const empty = (use: Mark["use"]): Mark => ({
  use,
  x: "",
  y: "",
  latitude: "",
  longitude: "",
});

export function SurveyPlot({ source }: { source: string }) {
  const [frame, setFrame] = useState(0),
    [marks, setMarks] = useState<Mark[]>(() => [
      ...Array.from({ length: 4 }, () => empty("control")),
      ...Array.from({ length: 2 }, () => empty("check")),
    ]);
  const [selected, select] = useState(-1),
    [point, setPoint] = useState<number[] | null>(null),
    [open, setOpen] = useState(false);
  const [reference, setReference] = useState(""),
    [bound, setBound] = useState(""),
    [px, setPx] = useState(""),
    [tolerance, setTolerance] = useState("");
  const [fixed, setFixed] = useState(false),
    [result, setResult] = useState<Result | null>(null),
    [message, setMessage] = useState(""),
    [busy, setBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const path = "/survey-plot/" + encodeURIComponent(source) + "/" + frame;
  function changeMark(i: number, update: Partial<Mark>) {
    setMarks(marks.map((m, n) => (n === i ? { ...m, ...update } : m)));
    setResult(null);
  }
  async function calculate() {
    setResult(null);
    setMessage("");
    setBusy(true);
    try {
      if (
        !point ||
        !fixed ||
        !reference.trim() ||
        !bound ||
        !px ||
        !tolerance ||
        marks.some((m) =>
          [m.x, m.y, m.latitude, m.longitude].some((v) => !v.trim()),
        )
      )
        throw Error(
          "Complete all marks, survey details and the habitat point.",
        );
      const points = (role: Mark["use"]) =>
        marks
          .filter((m) => m.use === role)
          .map((m) => ({
            x: Number(m.x),
            y: Number(m.y),
            latitude: Number(m.latitude),
            longitude: Number(m.longitude),
          }));
      setResult(
        await field<Result>(path + "/point.geojson", "POST", {
          controls: points("control"),
          checks: points("check"),
          point,
          survey_reference: reference,
          survey_error_m: Number(bound),
          marking_error_px: Number(px),
          maximum_check_error_m: Number(tolerance),
          coplanar_fixed_plot: fixed,
        }),
      );
    } catch (e) {
      setMessage(errorText(e));
    } finally {
      setBusy(false);
    }
  }
  function download() {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(result, null, 2)], {
        type: "application/geo+json",
      }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "surveyed-habitat-point.geojson";
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return (
    <details onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Georeference a fixed habitat plot</summary>
      {open && (
        <fieldset
          disabled={busy}
          onChange={() => {
            setResult(null);
            setMessage("");
          }}
        >
          <p>
            Choose one recorded frame. Mark at least four surveyed positions and
            two separate check positions on the same flat surface. Supply WGS84
            latitude and longitude for each.
          </p>
          <label>
            Recorded frame index{" "}
            <input
              type="number"
              min={0}
              step={1}
              value={frame}
              onChange={(e) => {
                setFrame(Math.max(0, Math.trunc(Number(e.target.value))));
                setLoaded(false);
                setMarks(marks.map((m) => ({ ...m, x: "", y: "" })));
                setPoint(null);
                setResult(null);
              }}
            />
          </label>
          <img
            key={path}
            src={"/api/projects" + path + "/frame.png"}
            alt="Survey frame. Select a mark below, then click its position on this frame."
            style={{
              display: "block",
              maxWidth: "100%",
              maxHeight: "55vh",
              cursor: "crosshair",
              margin: "1rem 0",
            }}
            onLoad={() => setLoaded(true)}
            onError={() => {
              setLoaded(false);
              setMessage("Frame unavailable. Check the recorded frame index.");
            }}
            onClick={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              const v = [
                Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
                Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
              ];
              if (selected < 0) setPoint(v);
              else
                changeMark(selected, {
                  x: v[0].toFixed(6),
                  y: v[1].toFixed(6),
                });
              setResult(null);
            }}
          />
          {marks.map((m, i) => (
            <div className="field-grid" key={i}>
              <button
                type="button"
                aria-pressed={selected === i}
                onClick={() => select(i)}
              >
                Mark {i + 1} · {m.use}
              </button>
              {(["x", "y", "latitude", "longitude"] as const).map((k) => (
                <label key={k}>
                  {k} · mark {i + 1}
                  <input
                    type="number"
                    step="any"
                    value={m[k]}
                    onChange={(e) => changeMark(i, { [k]: e.target.value })}
                  />
                </label>
              ))}
              <button
                type="button"
                onClick={() => {
                  setMarks(marks.filter((_, n) => i !== n));
                  select(-1);
                  setResult(null);
                }}
              >
                Remove mark {i + 1}
              </button>
            </div>
          ))}
          <div className="field-actions">
            <button
              type="button"
              onClick={() => {
                setMarks([...marks, empty("control")]);
                setResult(null);
              }}
            >
              Add control
            </button>
            <button
              type="button"
              onClick={() => {
                setMarks([...marks, empty("check")]);
                setResult(null);
              }}
            >
              Add check
            </button>
            <button
              type="button"
              aria-pressed={selected === -1}
              onClick={() => select(-1)}
            >
              Mark habitat point on frame
            </button>
          </div>
          {point && (
            <p>
              Normalized habitat position{" "}
              {point.map((n) => n.toFixed(4)).join(", ")}
            </p>
          )}
          <div className="field-grid">
            <label>
              Survey reference{" "}
              <input
                value={reference}
                onChange={(e) => setReference(e.target.value)}
              />
            </label>
            <label>
              Survey position error (m){" "}
              <input
                type="number"
                min={0}
                step="any"
                value={bound}
                onChange={(e) => setBound(e.target.value)}
              />
            </label>
            <label>
              Marking error (source pixels){" "}
              <input
                type="number"
                min={0}
                step="any"
                value={px}
                onChange={(e) => setPx(e.target.value)}
              />
            </label>
            <label>
              Maximum acceptable check error (m){" "}
              <input
                type="number"
                min={0}
                step="any"
                value={tolerance}
                onChange={(e) => setTolerance(e.target.value)}
              />
            </label>
          </div>
          <label>
            <input
              type="checkbox"
              checked={fixed}
              onChange={(e) => setFixed(e.target.checked)}
            />
            The habitat point and surveyed marks lie on the same stationary
            plane.
          </label>
          <button
            type="button"
            disabled={!loaded || !fixed}
            onClick={() => void calculate()}
          >
            Estimate surveyed position
          </button>
          {message && <p role="status">{message}</p>}
          {result && (
            <div>
              <p>
                Estimated habitat longitude, latitude{" "}
                {result.geometry.coordinates
                  .map((n) => n.toFixed(7))
                  .join(", ")}
                . Empirical error allowance{" "}
                {result.properties.error_allowance_m.toFixed(3)} m. Independent
                check errors{" "}
                {result.properties.independent_check_residuals_m
                  .map((n) => n.toFixed(3))
                  .join(", ")}{" "}
                m.
              </p>
              <button type="button" onClick={download}>
                Download surveyed point and provenance
              </button>
            </div>
          )}
        </fieldset>
      )}
    </details>
  );
}
