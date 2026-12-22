import { useEffect, useRef, useState } from "react";

export type XYZ = [number, number, number];
export interface SpatialObject {
  class_id: number;
  track_id: string;
  class_name: string;
  xyz_m: XYZ;
  distance_m: number;
  depth_sigma_m: number;
  relative_depth_sigma: number;
  confidence: number;
  trail: XYZ[];
  displacement_m: number;
  speed_m_s: number | null;
  visible_landmark_span_m: number | null;
  orientation: XYZ | null;
  landmarks: { index: number; xyz_m: XYZ }[];
}
export interface RigCamera {
  origin_m: XYZ;
  directions: XYZ[];
}
export interface Scene {
  run_id: string;
  pair_id?: string;
  profile_id: string;
  status: string;
  left_frame_id: string;
  right_frame_id: string;
  timestamp_ms: number;
  sync_error_ms: number;
  right_minus_left_ms?: number;
  synchronization_basis?: string;
  medium_confirmed?: boolean;
  counts: number[] | null;
  classes: string[];
  objects: SpatialObject[];
  cameras: RigCamera[];
  clock: string;
}
export interface Cloud {
  cloud_id: string;
  created_at: string;
  pair_id: string;
  profile_id: string;
  run_id: string;
  timestamp_ms: number;
  mode: string;
  points: number[][];
  retained_points: number;
  valid_points: number;
  diagnostic_maps?: {
    valid_pixels: number;
    total_pixels: number;
    median_depth_m: number | null;
    median_disparity_px: number | null;
    depth: MapPreview;
    disparity: MapPreview;
    relative_depth_sigma: MapPreview;
  } | null;
}
type MapPreview = {
  png: string;
  minimum: number;
  maximum: number;
  unit: string;
};
const initialView = {
  yaw: -0.48,
  tilt: 0.5,
  zoom: 1,
  panX: 0,
  panY: 0,
  perspective: true,
};
const colors = ["#83e0bd", "#ffc778", "#9ec8ff", "#dfacff", "#ff9d98"];

const toggles = {
  frustums: true,
  labels: true,
  trails: true,
  uncertainty: false,
  boxes: false,
  cloud: true,
};
type Toggles = typeof toggles;
const toggleNames: Record<keyof Toggles, string> = {
  frustums: "Camera frustums",
  labels: "Labels",
  trails: "Trails",
  uncertainty: "Depth uncertainty",
  boxes: "Symbolic boxes",
  cloud: "Point cloud",
};
const delta = (p: XYZ, d: XYZ, scale: number): XYZ => [
  p[0] + d[0] * scale,
  p[1] + d[1] * scale,
  p[2] + d[2] * scale,
];

interface Props {
  scene?: Scene | null;
  cameras: RigCamera[];
  cloud?: Cloud | null;
  selected: string;
  onSelect: (id: string) => void;
}
export function SpatialScene({
  scene,
  cameras,
  cloud,
  selected,
  onSelect,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const container = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; pan: boolean } | null>(null);
  const hits = useRef<{ x: number; y: number; id: string }[]>([]);
  const [view, setView] = useState(initialView);
  const [viewpoint, setViewpoint] = useState("Perspective");
  const [options, setOptions] = useState<Toggles>(toggles);
  const [follow, setFollow] = useState(false);
  const [canvasFailed, setCanvasFailed] = useState(false);
  const [revision, setRevision] = useState(0);
  const [pan, setPan] = useState(false);
  const objects = scene?.objects ?? [];
  const target = objects.find((o) => o.track_id === selected);
  useEffect(() => {
    const element = container.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setRevision((x) => x + 1));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const el = canvas.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx) {
      setCanvasFailed(true);
      return;
    }
    const w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    el.width = Math.round(w * dpr);
    el.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, "#0a202a");
    bg.addColorStop(1, "#0b302e");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);
    const current = scene?.objects ?? [];
    const points = options.cloud ? cloud?.points : undefined;
    const zmax = Math.max(
      0.75,
      ...current.map((o) =>
        Math.max(
          o.xyz_m[2],
          Math.abs(o.xyz_m[1]) * 2,
          Math.abs(o.xyz_m[0]) * 2,
        ),
      ),
      ...(points?.filter((_, i) => i % 50 === 0).map((p) => p[2]) ?? []),
    );
    const scale = (Math.min(w * 0.55, h * 0.92) / zmax) * view.zoom;
    const center: XYZ = follow && target ? target.xyz_m : [0, 0, zmax * 0.45];
    function project(p: XYZ) {
      const dx = p[0] - center[0],
        dy = p[1] - center[1],
        dz = p[2] - center[2];
      const x = Math.cos(view.yaw) * dx - Math.sin(view.yaw) * dz;
      const z = Math.sin(view.yaw) * dx + Math.cos(view.yaw) * dz;
      const depth = z * Math.cos(view.tilt) + dy * Math.sin(view.tilt);
      const k = view.perspective
        ? 1 / Math.max(0.35, 1 + depth / (zmax * 2.8))
        : 1;
      return {
        x: w * 0.5 + view.panX + x * scale * k,
        y:
          h * 0.54 +
          view.panY +
          (dy * Math.cos(view.tilt) - z * Math.sin(view.tilt)) * scale * k,
      };
    }
    function line(a: XYZ, b: XYZ, color: string, width = 1) {
      const p = project(a),
        q = project(b);
      ctx!.beginPath();
      ctx!.moveTo(p.x, p.y);
      ctx!.lineTo(q.x, q.y);
      ctx!.strokeStyle = color;
      ctx!.lineWidth = width;
      ctx!.stroke();
    }
    function label(p: XYZ, text: string, color: string, offset = 5) {
      const pos = project(p);
      ctx!.fillStyle = color;
      ctx!.font = "11px system-ui";
      ctx!.fillText(text, pos.x + offset, pos.y - 5);
    }
    const step = Math.pow(10, Math.floor(Math.log10(zmax / 3)));
    const grid = step * ([1, 2, 5, 10].find((m) => m * step >= zmax / 6) ?? 10);
    for (let n = -6; n <= 6; n++) {
      line([n * grid, 0, -grid], [n * grid, 0, grid * 8], "#244942");
    }
    for (let n = -1; n <= 8; n++) {
      line([-6 * grid, 0, n * grid], [6 * grid, 0, n * grid], "#244942");
    }
    const origin: XYZ = [0, 0, 0];
    for (const [axis, v, color] of [
      ["X", [grid, 0, 0], "#ed9c8d"],
      ["Y", [0, grid, 0], "#9cce9a"],
      ["Z", [0, 0, grid], "#9dbfea"],
    ] as [string, XYZ, string][]) {
      line(origin, v, color, 2);
      label(v, axis, color);
    }
    if (points) {
      for (const p of points) {
        const xy = project([p[0], p[1], p[2]]);
        ctx.fillStyle = options.uncertainty
          ? `hsl(${130 - Math.min(1, p[6] / 0.2) * 100},65%,67%)`
          : `rgb(${p[3]} ${p[4]} ${p[5]})`;
        ctx.fillRect(xy.x, xy.y, 2, 2);
      }
    }
    cameras.forEach((c, i) => {
      const origin = c.origin_m,
        p = project(origin);
      ctx.fillStyle = "#b4d7e5";
      ctx.fillRect(p.x - 3, p.y - 3, 6, 6);
      if (options.frustums) {
        const corners = c.directions.map((v) =>
          delta(origin, v, Math.max(0.07, zmax * 0.14)),
        );
        for (let j = 0; j < 4; j++) {
          line(origin, corners[j], "#62919c");
          line(corners[j], corners[(j + 1) % 4], "#62919c");
        }
      }
      if (options.labels)
        label(origin, i === 0 ? "A" : "B", "#d5e7ee", i === 0 ? -12 : 8);
    });
    hits.current = [];
    current.forEach((o) => {
      const color = colors[o.class_id % colors.length],
        p = project(o.xyz_m);
      if (options.trails) {
        for (let i = 1; i < o.trail.length; i++)
          line(o.trail[i - 1], o.trail[i], color, 2);
      }
      if (options.uncertainty) {
        const d: XYZ = [0, 0, o.depth_sigma_m];
        ctx.setLineDash([3, 3]);
        line(delta(o.xyz_m, d, -1), delta(o.xyz_m, d, 1), color, 2);
        ctx.setLineDash([]);
      }
      if (options.boxes) {
        const points: XYZ[] = Array.from({ length: 8 }, (_, i) =>
          delta(
            o.xyz_m,
            [i & 1 ? 1 : -1, i & 2 ? 1 : -1, i & 4 ? 1 : -1],
            zmax * 0.019,
          ),
        );
        points.forEach((v, i) => {
          [1, 2, 4].forEach((k) => {
            if (!(i & k)) line(v, points[i | k], color);
          });
        });
      }
      if (o.orientation)
        line(o.xyz_m, delta(o.xyz_m, o.orientation, zmax * 0.06), color, 2);
      for (const k of o.landmarks) {
        const q = project(k.xyz_m);
        ctx.fillStyle = color;
        ctx.fillRect(q.x - 1.6, q.y - 1.6, 3.2, 3.2);
      }
      ctx.beginPath();
      ctx.ellipse(p.x, p.y, 7, 5, -0.22, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      if (o.track_id === selected) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 11, 0, Math.PI * 2);
        ctx.strokeStyle = "#f1fbf7";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      if (options.labels) {
        label(
          o.xyz_m,
          `${o.track_id} · ${o.class_name}   ${o.distance_m.toFixed(2)} m`,
          color,
          13,
        );
      }
      hits.current.push({ ...p, id: o.track_id });
    });
    ctx.fillStyle = "#b0c8c5";
    ctx.font = "11px system-ui";
    ctx.fillText(
      `Grid ${Number(grid.toPrecision(2))} m  ·  Origin at camera A`,
      16,
      h - 14,
    );
  }, [
    scene,
    cameras,
    cloud,
    selected,
    view,
    options,
    follow,
    target,
    revision,
  ]);
  const zoom = (f: number) =>
    setView((v) => ({ ...v, zoom: Math.max(0.25, Math.min(6, v.zoom * f)) }));
  function shift(dx: number, dy: number) {
    setView((v) =>
      pan
        ? { ...v, panX: v.panX + dx * 5, panY: v.panY + dy * 5 }
        : {
            ...v,
            yaw: v.yaw + dx * 0.07,
            tilt: Math.max(-1.55, Math.min(1.55, v.tilt + dy * 0.07)),
          },
    );
  }
  return (
    <div className="sp-scene" ref={container}>
      <div className="sp-scene-header">
        <h3>Spatial scene</h3>
        <div className="sp-buttons">
          <select
            aria-label="Viewpoint"
            value={viewpoint}
            onChange={(e) => {
              const name = e.target.value;
              setViewpoint(name);
              setView({
                ...initialView,
                ...(name === "Top-down"
                  ? { yaw: 0, tilt: Math.PI / 2, perspective: false }
                  : name === "Side"
                    ? { yaw: Math.PI / 2, tilt: 0, perspective: false }
                    : name === "Front"
                      ? { yaw: 0, tilt: 0, perspective: false }
                      : {}),
              });
            }}
          >
            {["Perspective", "Top-down", "Side", "Front"].map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
          <button
            onClick={() => {
              setView(initialView);
              setViewpoint("Perspective");
              setFollow(false);
            }}
          >
            Reset
          </button>
          <button
            onClick={() => {
              const el = container.current;
              if (document.fullscreenElement) void document.exitFullscreen();
              else if (el?.requestFullscreen)
                void el.requestFullscreen().catch(() => undefined);
            }}
          >
            Full screen
          </button>
        </div>
      </div>
      <div className="sp-canvas-wrap">
        <canvas
          aria-label="Interactive 3D spatial scene. Arrow keys rotate or pan, plus and minus zoom."
          tabIndex={0}
          ref={canvas}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            drag.current = {
              x: e.clientX,
              y: e.clientY,
              pan: pan || e.shiftKey,
            };
          }}
          onPointerUp={(e) => {
            drag.current = null;
            const box = e.currentTarget.getBoundingClientRect();
            const found = hits.current.find(
              (p) =>
                Math.hypot(
                  p.x - e.clientX + box.left,
                  p.y - e.clientY + box.top,
                ) < 14,
            );
            if (found) onSelect(found.id);
          }}
          onPointerCancel={() => {
            drag.current = null;
          }}
          onPointerMove={(e) => {
            const d = drag.current;
            if (!d) return;
            const dx = e.clientX - d.x,
              dy = e.clientY - d.y;
            d.x = e.clientX;
            d.y = e.clientY;
            setView((v) =>
              d.pan
                ? { ...v, panX: v.panX + dx, panY: v.panY + dy }
                : {
                    ...v,
                    yaw: v.yaw + dx * 0.008,
                    tilt: Math.max(-1.55, Math.min(1.55, v.tilt + dy * 0.008)),
                  },
            );
          }}
          onKeyDown={(e) => {
            const keys: Record<string, [number, number]> = {
              ArrowLeft: [-1, 0],
              ArrowRight: [1, 0],
              ArrowUp: [0, -1],
              ArrowDown: [0, 1],
            };
            if (keys[e.key]) {
              e.preventDefault();
              shift(...keys[e.key]);
            }
            if (e.key === "+" || e.key === "=") zoom(1.15);
            if (e.key === "-") zoom(1 / 1.15);
          }}
        />
        {canvasFailed && (
          <p className="sp-canvas-note">
            Canvas unavailable. Coordinates appear in the measurements table.
          </p>
        )}
        {!scene?.pair_id && (
          <span className="sp-wait">
            {scene?.status || "Awaiting a calibrated frame pair"}
          </span>
        )}
      </div>
      <div className="sp-scene-footer">
        <div className="sp-buttons">
          <button aria-pressed={!pan} onClick={() => setPan(false)}>
            Rotate
          </button>
          <button aria-pressed={pan} onClick={() => setPan(true)}>
            Pan
          </button>
          <button aria-label="Zoom out" onClick={() => zoom(1 / 1.2)}>
            −
          </button>
          <button aria-label="Zoom in" onClick={() => zoom(1.2)}>
            +
          </button>
          <button
            aria-pressed={follow}
            disabled={!target}
            onClick={() => setFollow((v) => !v)}
          >
            Follow object
          </button>
        </div>
        <details>
          <summary>Scene layers</summary>
          <div className="sp-checks">
            {(Object.keys(options) as (keyof Toggles)[]).map((k) => (
              <label key={k}>
                <input
                  type="checkbox"
                  checked={options[k]}
                  onChange={(e) =>
                    setOptions((old) => ({ ...old, [k]: e.target.checked }))
                  }
                />
                {toggleNames[k]}
              </label>
            ))}
          </div>
        </details>
      </div>
    </div>
  );
}
