import { useEffect, useState } from "react";
import { field } from "../field";

type Fix = {
  geometry: { coordinates: [number, number] };
  properties: { section: number; start_ms: number; event_kind?: string };
};
type Track = { total_fixes: number; features: Fix[] };

export function RecordedTrack({
  source,
  revision,
}: {
  source: string;
  revision: number;
}) {
  const [layer, setLayer] = useState("track"),
    [bounds, setBounds] = useState(""),
    [applied, setApplied] = useState("");
  return (
    <div>
      <details>
        <summary>Recorded map layers and geographic filter</summary>
        <label>
          Map layer
          <select value={layer} onChange={(e) => setLayer(e.target.value)}>
            <option value="track">Recorded platform track</option>
            <option value="events">
              Platform position at recorded field events
            </option>
          </select>
        </label>
        <label>
          Geographic bounds (west, south, east, north)
          <input
            value={bounds}
            onChange={(e) => setBounds(e.target.value)}
            placeholder="Decimal degrees"
          />
        </label>
        <button type="button" onClick={() => setApplied(bounds.trim())}>
          Apply map filter
        </button>
        <button
          type="button"
          onClick={() => {
            setBounds("");
            setApplied("");
          }}
        >
          Clear map filter
        </button>
      </details>
      <TrackView
        key={source + layer + applied}
        source={source}
        revision={revision}
        layer={layer}
        bbox={applied}
      />
    </div>
  );
}

function TrackView({
  source,
  revision,
  layer,
  bbox,
}: {
  layer: string;
  bbox: string;
  source: string;
  revision: number;
}) {
  const [track, setTrack] = useState<Track | null>(null);
  const [error, setError] = useState("");
  const [at, setAt] = useState(0);
  const params = new URLSearchParams({ layer });
  if (bbox) params.set("bbox", bbox);
  const path =
    "/telemetry/" + encodeURIComponent(source) + "/track.geojson?" + params;
  useEffect(() => {
    let active = true;
    setTrack(null);
    setAt(0);
    setError("");
    void field<Track>(path + "&limit=600").then(
      (data) => {
        if (active) setTrack(data);
      },
      (e: Error) => {
        if (active) setError(e.message);
      },
    );
    return () => {
      active = false;
    };
  }, [path, revision]);
  if (!track?.features.length) {
    return (
      <p role="status">
        {error ||
          (track
            ? layer === "events"
              ? "No field events with recorded platform positions in this selection."
              : "No geographic fixes in these cues."
            : "Loading recorded positions…")}
      </p>
    );
  }

  const origin = track.features[0].geometry.coordinates[0];
  const latitude =
    track.features.reduce((sum, f) => sum + f.geometry.coordinates[1], 0) /
    track.features.length;
  const points = track.features.map(({ geometry, properties }) => ({
    x:
      (((geometry.coordinates[0] - origin + 540) % 360) - 180) *
      Math.cos((latitude * Math.PI) / 180),
    y: geometry.coordinates[1],
    part: properties.section,
    lon: geometry.coordinates[0],
  }));
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const left = Math.min(...xs),
    right = Math.max(...xs),
    top = Math.max(...ys),
    bottom = Math.min(...ys);
  const scale = Math.min(
    568 / Math.max(right - left, 0.00001),
    182 / Math.max(top - bottom, 0.00001),
  );
  const plotX = (x: number) => 302 + (x - (right + left) / 2) * scale;
  const plotY = (y: number) => 105 - (y - (top + bottom) / 2) * scale;
  return (
    <figure
      aria-label="Recorded platform positions"
      style={{ margin: "1rem 0" }}
    >
      <svg
        viewBox="0 0 604 210"
        role="img"
        aria-label="Local longitude and latitude track. North is up."
        style={{
          display: "block",
          width: "100%",
          maxHeight: 245,
          border: "1px solid currentColor",
        }}
      >
        <title>Recorded platform positions, north up</title>
        {points.map((p, i) => (
          <g key={i}>
            {i > 0 && p.part === points[i - 1].part && (
              <line
                x1={plotX(points[i - 1].x)}
                y1={plotY(points[i - 1].y)}
                x2={plotX(p.x)}
                y2={plotY(p.y)}
                stroke="currentColor"
                strokeWidth="2"
              />
            )}
            <circle
              cx={plotX(p.x)}
              cy={plotY(p.y)}
              r={i === at ? 5.5 : 2.5}
              fill={i === at ? "#eea94a" : "currentColor"}
            >
              <title>
                {p.y.toFixed(6)}°, {p.lon.toFixed(6)}°
              </title>
            </circle>
          </g>
        ))}
      </svg>
      <label>
        Recorded position on video clock
        <input
          type="range"
          min={0}
          max={points.length - 1}
          value={at}
          onChange={(e) => setAt(Number(e.target.value))}
        />
      </label>
      <p>
        {(track.features[at].properties.start_ms / 1000).toFixed(3)} s ·{" "}
        {points[at].y.toFixed(6)}°, {points[at].lon.toFixed(6)}°{" "}
        {track.features[at].properties.event_kind}
      </p>
      <figcaption>
        {track.total_fixes} platform fixes · North up · Latitude{" "}
        {bottom.toFixed(5)}° to {top.toFixed(5)}°. Positions refer to the camera
        platform. Gaps are left open.
      </figcaption>
      <a
        href={"/api/projects" + path}
        download="recorded-platform-track.geojson"
      >
        {layer === "events"
          ? "Download event platform positions"
          : bbox
            ? "Download filtered GeoJSON track"
            : "Download full GeoJSON track"}
      </a>
    </figure>
  );
}
