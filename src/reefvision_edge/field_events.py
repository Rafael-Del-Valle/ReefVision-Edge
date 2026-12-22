"""Image-space tracking, configurable event rules, evidence and telemetry."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
import zipfile
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from .coco_geometry import polygon_mask_area
from .field_journal import Journal
from .instance_raster import coco_raster
from .reference_scene import SceneReference
from .tiling import mask_rank

Record = dict[str, Any]


class Tracker:
    def __init__(self, history: int) -> None:
        self.history = history
        self.active: dict[str | int, tuple[float, str, deque[tuple[float, float, float]]]] = {}
        self.serial = 0

    def update(self, objects: list[Record], ts: float) -> list[Record]:
        # A replay seek or repeated clock value starts a new track interval.
        self.active = {k: v for k, v in self.active.items() if 0 < ts - v[0] <= 2}
        # Do not let raw near-ties reorder masks or change their local track IDs.
        ordered = sorted(
            objects,
            key=lambda o: -(mask_rank(o["score"]) if o.get("raster") is not None else o["score"]),
        )
        supplied = Counter(o["track_id"] for o in ordered if o.get("track_id") is not None)
        centers = []
        options = []
        for obj in ordered:
            x, y, r, b = obj["box"]
            center = ((x + r) / 2, (y + b) / 2)
            centers.append(center)
            possible = []
            if obj.get("track_id") is None:
                for key, (_, cls, trail) in self.active.items():
                    if (
                        key not in supplied
                        and cls == obj["class_name"]
                        and math.dist(center, trail[-1][:2])
                        <= max(8, math.hypot(r - x, b - y) * 0.75)
                    ):
                        possible.append(key)
            options.append(possible)
        claims = Counter(key for possible in options for key in possible)
        output = []
        for obj, center, possible in zip(ordered, centers, options, strict=True):
            identifier = obj.get("track_id")
            # A one-to-many or many-to-one match cannot establish a velocity.
            if identifier is None or supplied[identifier] != 1:
                if len(possible) == 1 and claims[possible[0]] == 1:
                    identifier = possible[0]
                else:
                    self.serial += 1
                    identifier = f"local-{self.serial}"
                    while identifier in supplied or identifier in self.active:
                        self.serial += 1
                        identifier = f"local-{self.serial}"
            prior = self.active.get(identifier)
            trail = (
                prior[2] if prior and prior[1] == obj["class_name"] else deque(maxlen=self.history)
            )
            observed = bool(trail)
            speed = math.dist(center, trail[-1][:2]) / (ts - trail[-1][2]) if observed else 0.0
            trail.append((*center, ts))
            self.active[identifier] = ts, obj["class_name"], trail
            output.append(
                obj
                | {
                    "track_id": identifier,
                    "trail": [list(p[:2]) for p in trail],
                    "speed_px_s": speed,
                    "speed_observed": observed,
                }
            )
        return output


class Rule(BaseModel):
    name: str = Field(min_length=1, max_length=96)
    condition: Literal[
        "appears",
        "disappears",
        "above",
        "below",
        "change",
        "enters",
        "leaves",
        "remains",
        "movement",
        "position_change",
        "confidence",
        "coverage",
        "anomaly",
        "baseline",
        "spatial_change",
        "scene_change",
        "camera_disconnect",
        "recording_failure",
        "storage_warning",
        "inference_failure",
    ]
    target: str = ""
    region: str = ""
    threshold: float = Field(1, ge=0)
    minimum_confidence: float = Field(0, ge=0, le=1)
    persistence: float = Field(0, ge=0, le=86400)
    cooldown: float = Field(30, ge=0, le=86400)
    confirmations: int = Field(1, ge=1, le=1000)
    severity: Literal["info", "warning", "critical"] = "info"


class Region(BaseModel):
    camera: str = ""
    exclude: bool = False
    name: str = Field(min_length=1, max_length=96)
    points: list[tuple[float, float]] = Field(min_length=3, max_length=100)


class RuleEngine:
    def __init__(
        self, rules: list[Record], regions: list[Record], camera: str | None = None
    ) -> None:
        self.rules = [Rule.model_validate(r) for r in rules]
        definitions = [Region.model_validate(r) for r in regions]
        names = {r.name for r in definitions}
        if len(names) != len(definitions):
            raise ValueError("Region names must be unique.")
        if any(r.region and r.region not in names for r in self.rules):
            raise ValueError("Choose an existing region for this rule.")
        active = [r for r in definitions if not camera or not r.camera or r.camera == camera]
        self.regions = {r.name: np.asarray(r.points, dtype=np.float32) for r in active}
        self.exclusions = {r.name for r in active if r.exclude}
        self.rules = [r for r in self.rules if not r.region or r.region in self.regions]
        self.reference: SceneReference | None = None
        self.scene_results: dict[str, Record] = {}
        if any(
            not np.isfinite(poly).all()
            or np.min(poly) < 0
            or np.max(poly) > 1
            or cv2.contourArea(poly) < 1e-6
            for poly in self.regions.values()
        ):
            raise ValueError("Region coordinates must be normalized.")
        if any(
            r.condition in ("enters", "leaves", "remains") and r.region not in self.regions
            for r in self.rules
        ):
            raise ValueError("Choose an existing region for each region rule.")
        health_names = {
            "camera_disconnect",
            "recording_failure",
            "storage_warning",
            "inference_failure",
        }
        self.health_rules = [r for r in self.rules if r.condition in health_names]
        self.health_states: list[Record] = [{} for _ in self.health_rules]
        self.rules = [r for r in self.rules if r.condition not in health_names]
        self.states: list[Record] = [{} for _ in self.rules]
        self.baseline: tuple[NDArray[Any], Counter[str]] | None = None
        self.reference_objects: list[Record] = []

    def health(self, status: Record, now: float) -> list[Record]:
        conditions = {
            "camera_disconnect": status.get("state") in ("reconnecting", "disconnected"),
            "recording_failure": bool(status.get("recording_error")),
            "storage_warning": bool(status.get("storage_warning")),
            "inference_failure": bool(status.get("inference_error")),
        }
        events = []
        for rule, state in zip(self.health_rules, self.health_states, strict=True):
            if not conditions[rule.condition]:
                state.pop("since", None)
                state.update(fired=False, hits=0)
                continue
            state["hits"] = state.get("hits", 0) + 1
            since = state.setdefault("since", now)
            if (
                not state.get("fired")
                and now - since >= rule.persistence
                and state["hits"] >= rule.confirmations
                and now - state.get("last", -math.inf) >= rule.cooldown
            ):
                state.update(fired=True, last=now)
                events.append(
                    rule.model_dump() | {"time": now, "interpretation": "station equipment status"}
                )
        return events

    def reset_interval(self) -> None:
        self.states = [{} for _ in self.rules]
        self.scene_results.clear()

    def set_baseline(self, image: NDArray[np.uint8], objects: list[Record]) -> None:
        self.reference = SceneReference(image)
        self.reference_objects = list(objects)
        self.scene_results.clear()
        self.states = [{} for _ in self.rules]
        self.baseline = (
            cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 120)),
            Counter(o["class_name"] for o in objects),
        )

    def baseline_change(self, image: NDArray[np.uint8] | None, objects: list[Record]) -> int | None:
        if self.baseline is None or image is None:
            return None
        before, counts = self.baseline
        current = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 120))
        shift, quality = cv2.phaseCorrelate(before.astype("float32"), current.astype("float32"))
        if quality < 0.15 or math.hypot(*shift) > 16:
            return None
        delta = Counter(o["class_name"] for o in objects)
        return sum(abs(counts[k] - delta[k]) for k in counts.keys() | delta.keys())

    def evaluate(
        self,
        objects: list[Record],
        ts: float,
        w: int,
        h: int,
        details: Record | None = None,
        image: NDArray[np.uint8] | None = None,
    ) -> list[Record]:
        details = details or {}
        events = []
        for rule, state in zip(self.rules, self.states, strict=True):
            chosen = [
                o
                for o in objects
                if (not rule.target or o["class_name"] == rule.target)
                and (not rule.minimum_confidence or o.get("score", 0) >= rule.minimum_confidence)
            ]
            count = len(chosen)
            region = self.regions.get(rule.region)
            inside = set()
            if region is not None:
                for obj in chosen:
                    x, y, r, b = obj["box"]
                    if (
                        cv2.pointPolygonTest(region, ((x + r) / (2 * w), (y + b) / (2 * h)), False)
                        >= 0
                    ):
                        inside.add(obj["track_id"])
            if region is not None:
                if rule.region in self.exclusions:
                    inside = {o["track_id"] for o in chosen} - inside
                chosen = [o for o in chosen if o["track_id"] in inside]
                count = len(chosen)
            k = rule.condition
            context: Record = {}
            if k == "appears":
                condition = count > 0
            elif k == "disappears":
                if count:
                    state["seen"] = True
                condition = state.get("seen", False) and count == 0
            elif k == "above":
                condition = count > rule.threshold
            elif k == "below":
                condition = count < rule.threshold
            elif k == "change":
                if "reference" not in state:
                    state["reference"] = count
                condition = abs(count - state["reference"]) >= rule.threshold
            elif k in {"enters", "leaves", "remains"}:
                old = state.get("inside", set())
                if k == "enters" and inside - old:
                    state["transition"] = inside - old
                if k == "leaves" and old - inside:
                    state["transition"] = old - inside
                condition = bool(
                    inside
                    if k == "remains"
                    else (
                        state.get("transition", set()) & inside
                        if k == "enters"
                        else state.get("transition", set()) - inside
                    )
                )
                state["inside"] = inside
            elif k == "position_change":
                origins = state.get("origins", {})
                centers = {
                    o["track_id"]: ((x + x2) / 2, (y + y2) / 2)
                    for o in chosen
                    if o.get("track_id") is not None and o.get("box") is not None
                    for x, y, x2, y2 in [o["box"]]
                }
                state["origins"] = {i: origins.get(i, p) for i, p in centers.items()}
                distances = {i: math.dist(p, state["origins"][i]) for i, p in centers.items()}
                moved = {i for i, d in distances.items() if d > rule.threshold}
                retained = moved & state.get("moving", set())
                if not retained:
                    state.pop("since", None)
                    state.update(hits=0, fired=False)
                state["moving"] = retained or moved
                condition = bool(moved)
                context = {
                    "displacement_px": max((distances[i] for i in state["moving"]), default=0)
                }
            elif k == "movement":
                condition = any(o.get("speed_px_s", 0) > rule.threshold for o in chosen)
            elif k == "confidence":
                condition = any(o["score"] < rule.threshold for o in chosen)
            elif k == "scene_change":
                result: Record = {"status": "awaiting reviewed reference"}
                changed = None
                if self.reference is not None and image is not None:
                    result, changed = self.reference.compare(
                        image, region, rule.region in self.exclusions
                    )
                self.scene_results[rule.name] = result
                condition = bool(
                    changed is not None
                    and np.any(changed)
                    and result["changed_percent"] >= rule.threshold
                )
                if condition and changed is not None:
                    prior = state.get("first_mask")
                    if prior is not None:
                        intersection = np.count_nonzero(prior & changed)
                        if intersection < 0.25 * max(
                            np.count_nonzero(prior), np.count_nonzero(changed)
                        ):
                            state.pop("since", None)
                            state.update(hits=0, fired=False, first_mask=changed)
                    else:
                        state["first_mask"] = changed
                    context = {
                        "scene_comparison": result,
                        "interpretation": "visual change for review",
                    }
                else:
                    state.pop("first_mask", None)
            elif k == "baseline":
                difference = self.baseline_change(image, objects)
                if difference is not None and (rule.target or region is not None):
                    prior_counts: Counter[str] = Counter()
                    for obj in self.reference_objects:
                        if rule.target and rule.target != obj["class_name"]:
                            continue
                        if region is not None:
                            x, y, r, b = obj["box"]
                            is_inside = (
                                cv2.pointPolygonTest(
                                    region, ((x + r) / (2 * w), (y + b) / (2 * h)), False
                                )
                                >= 0
                            )
                            if is_inside == (rule.region in self.exclusions):
                                continue
                        prior_counts[obj["class_name"]] += 1
                    now_counts = Counter(o["class_name"] for o in chosen)
                    difference = sum(
                        abs(prior_counts[k] - now_counts[k])
                        for k in prior_counts.keys() | now_counts.keys()
                    )
                condition = difference is not None and difference >= rule.threshold
            elif k == "coverage":
                polygons = [
                    np.asarray(contour, dtype=np.float32)
                    for o in chosen
                    for contour in o.get("mask", ())
                    if len(contour) >= 3
                ]
                coverage = sum(abs(cv2.contourArea(p)) for p in polygons) / (w * h)
                condition = abs(coverage - state.setdefault("coverage", coverage)) >= rule.threshold
            elif k == "spatial_change":
                condition = details.get("spatial_displacement_m", 0) > rule.threshold
            else:
                condition = (
                    details.get("scores", {}).get(rule.target, 0)
                    if rule.target
                    else details.get("anomaly_score", 0)
                ) > rule.threshold
            if not condition:
                state.pop("since", None)
                state.update(fired=False, hits=0)
                continue
            since = state.setdefault("since", ts)
            state["hits"] = state.get("hits", 0) + 1
            if (
                not state.get("fired")
                and ts - since >= rule.persistence
                and ts - state.get("last", -math.inf) >= rule.cooldown
                and state["hits"] >= rule.confirmations
            ):
                events.append(rule.model_dump() | {"count": count, "time": ts} | context)
                state.update(fired=True, last=ts)
        return events


def parse_srt(text: str, provenance: str) -> list[Record]:
    def ms(value: str) -> int:
        h, m, s, frac = map(int, re.split(r"[:,.]", value))
        return ((h * 60 + m) * 60 + s) * 1000 + frac

    rows = []
    for chunk in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        match = re.search(r"(\d\d:\d\d:\d\d[,.]\d{3})\s*-->\s*(\d\d:\d\d:\d\d[,.]\d{3})", chunk)
        if not match:
            continue
        row: Record = {"start_ms": ms(match[1]), "end_ms": ms(match[2]), "provenance": provenance}
        for key, n in re.findall(
            r"\b(latitude|longitude|rel_alt|abs_alt|gb_yaw|gb_pitch|gb_roll)\s*:\s*(-?\d+(?:\.\d+)?)",
            chunk,
            re.I,
        ):
            row[key.lower()] = float(n)
        if (
            "latitude" in row
            and "longitude" in row
            and abs(row["latitude"]) <= 90
            and abs(row["longitude"]) <= 180
        ):
            row["crs"] = "EPSG:4326"
        elif "latitude" in row or "longitude" in row:
            raise ValueError("Invalid telemetry coordinates.")
        if row["end_ms"] < row["start_ms"]:
            raise ValueError("Invalid telemetry interval.")
        rows.append(row)
    if not rows:
        raise ValueError("No timed SRT observations found.")
    return sorted(rows, key=lambda r: r["start_ms"])


class Evidence:
    def __init__(self, journal: Journal) -> None:
        self.j = journal
        with journal.connection() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS field_events(id TEXT PRIMARY KEY, run TEXT, camera TEXT,
            ts REAL, kind TEXT, severity TEXT, review TEXT, metadata TEXT, jpeg BLOB);
            CREATE INDEX IF NOT EXISTS field_events_run ON field_events(run, ts);
            CREATE INDEX IF NOT EXISTS field_events_history ON field_events(ts DESC, id DESC);
            CREATE TABLE IF NOT EXISTS field_reference_images(digest TEXT PRIMARY KEY,
            png BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS field_baseline_identity(project TEXT, camera TEXT,
            source TEXT,
            model TEXT, PRIMARY KEY(project,camera));
            CREATE TABLE IF NOT EXISTS field_telemetry_alignment(source TEXT PRIMARY KEY,
            video_start_utc TEXT);
            CREATE TABLE IF NOT EXISTS field_telemetry_format(source TEXT,digest TEXT,format TEXT,
            PRIMARY KEY(source,digest));
            CREATE TABLE IF NOT EXISTS field_source_images(event TEXT PRIMARY KEY, png BLOB NOT
            NULL);
            CREATE TABLE IF NOT EXISTS field_predictions(run TEXT, camera TEXT, frame TEXT, ts
            REAL, data TEXT, PRIMARY KEY(run, camera, frame));
            CREATE TABLE IF NOT EXISTS field_telemetry(source TEXT PRIMARY KEY, rows_json TEXT);
            CREATE TABLE IF NOT EXISTS field_srt_text(source TEXT, digest TEXT,
            original TEXT NOT NULL, PRIMARY KEY(source,digest));
            CREATE TABLE IF NOT EXISTS field_srt_active(source TEXT PRIMARY KEY,
            digest TEXT NOT NULL, offset_ms INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS field_outputs(id TEXT PRIMARY KEY, run TEXT, kind TEXT,
            path TEXT, UNIQUE(run, path));
            CREATE TABLE IF NOT EXISTS field_segment_index(
                run TEXT, path TEXT, camera TEXT, capture_start REAL, capture_end REAL,
                frames INTEGER, fps REAL, PRIMARY KEY(run,path));
            CREATE TABLE IF NOT EXISTS field_baselines(project TEXT, camera TEXT, image BLOB,
            objects TEXT, PRIMARY KEY(project, camera));
            """)

    def add(
        self, rid: str, camera: str, packet: Record, rule: Record, objects: list[Record]
    ) -> str:
        frame = packet.get("frame")
        image = None
        if frame is not None:
            ok, b = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                image = b.tobytes()
            ok, raw = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 2])
            if not ok:
                raise ValueError("Unable to preserve original image pixels.")
        eid = uuid.uuid4().hex
        metadata = {
            k: packet.get(k)
            for k in (
                "frame_id",
                "capture_elapsed_s",
                "source_ms",
                "model_id",
                "width",
                "height",
                "telemetry",
                "task",
                "status",
                "details",
            )
        }
        metadata.update(rule=rule, objects=objects)
        with self.j.connection() as c:
            c.execute(
                "INSERT INTO field_events VALUES(?,?,?,?,?,?,'unreviewed',?,?)",
                (
                    eid,
                    rid,
                    camera,
                    packet["captured_at"],
                    rule["name"],
                    rule.get("severity", "info"),
                    json.dumps(metadata),
                    image,
                ),
            )
            if frame is not None:
                c.execute("INSERT INTO field_source_images VALUES(?,?)", (eid, raw.tobytes()))
        return eid

    def list(
        self, rid: str | None = None, *, before: str | None = None, limit: int = 500
    ) -> list[Record]:
        with self.j.connection() as c:
            conditions = []
            parameters: list[str | float | int] = []
            if rid:
                conditions.append("run = ?")
                parameters.append(rid)
            if before:
                anchor = c.execute(
                    "SELECT run, ts FROM field_events WHERE id = ?", (before,)
                ).fetchone()
                if anchor is None or (rid and anchor["run"] != rid):
                    raise KeyError(before)
                conditions.append("(ts, id) < (?, ?)")
                parameters.extend((anchor["ts"], before))
            query = """
                SELECT id, run, camera, ts, kind, severity, review, jpeg IS NOT NULL AS image,
                json_extract(metadata,
                '$.rule.scene_comparison.reference_pixels_sha256') AS reference_digest
                FROM field_events
            """
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            parameters.append(limit)
            return [
                dict(r) for r in c.execute(query + " ORDER BY ts DESC, id DESC LIMIT ?", parameters)
            ]

    def register_output(self, rid: str, kind: str, path: str | Path) -> None:
        with self.j.connection() as c:
            c.execute(
                "INSERT OR IGNORE INTO field_outputs VALUES(?,?,?,?)",
                (uuid.uuid4().hex, rid, kind, str(path)),
            )

    def register_segment(self, rid: str, camera: str, entry: Record) -> None:
        """Commit the finalized video, frame clock and searchable range together."""
        path = str(entry["path"])
        with self.j.connection() as c:
            c.executemany(
                "INSERT OR IGNORE INTO field_outputs VALUES(?,?,?,?)",
                [
                    (uuid.uuid4().hex, rid, entry["kind"], path),
                    (uuid.uuid4().hex, rid, "frame timestamps", str(entry["timestamps_path"])),
                ],
            )
            c.execute(
                "INSERT OR REPLACE INTO field_segment_index VALUES(?,?,?,?,?,?,?)",
                (
                    rid,
                    path,
                    camera,
                    entry["start"],
                    entry["end"],
                    entry["frame_count"],
                    entry["fps"],
                ),
            )

    def export(self, rid: str, selected: set[str] | None) -> Path:
        run = self.j.get_run(rid)
        root = Path(run["config"]["video_dir"])
        target = root / f"Review_{rid[:12]}_{uuid.uuid4().hex[:10]}.zip"
        selected_ids = json.dumps(sorted(selected)) if selected is not None else None
        event_filter = "e.run=? AND (? IS NULL OR e.id IN (SELECT value FROM json_each(?)))"
        parameters = (rid, selected_ids, selected_ids)
        with self.j.connection() as c:
            rows = c.execute(
                "SELECT e.*, i.png FROM field_events e LEFT JOIN field_source_images i "
                "ON i.event=e.id WHERE " + event_filter + " ORDER BY e.ts",
                parameters,
            )
            manifest = []
            images: list[Record] = []
            annotations: list[Record] = []
            pins = run["config"]["pins"]
            labels = list(
                dict.fromkeys(
                    name
                    for pin in pins.values()
                    for _, name in sorted(
                        pin.get("metadata", {}).get("classes", {}).items(),
                        key=lambda entry: int(entry[0]),
                    )
                )
            )
            station_row = c.execute("SELECT value FROM metadata WHERE key='station_id'").fetchone()
            station_id = station_row[0] if station_row else None
            provenance = []
            spatial: dict[tuple[str, str], list[Record]] = {}
            if c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='spatial_pairs'"
            ).fetchone():
                event_frames = {
                    (pins.get(event[0], {}).get("source_id"), str(event[1]))
                    for event in c.execute(
                        "SELECT camera,json_extract(metadata,'$.frame_id') "
                        "FROM field_events e WHERE " + event_filter,
                        parameters,
                    )
                }
                for entry in c.execute(
                    "SELECT payload FROM spatial_pairs WHERE run_id=? ORDER BY sequence", (rid,)
                ):
                    pair = json.loads(entry[0])
                    for side in ("left", "right"):
                        key = pair[side + "_id"], str(pair[side + "_frame_id"])
                        if key in event_frames:
                            spatial.setdefault(key, []).append(pair)
            files = {}
            counts: Counter[str] = Counter()
            with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                for r in rows:
                    data = json.loads(r["metadata"])
                    media = r["png"] or r["jpeg"]
                    name = f"images/{r['id']}." + ("png" if r["png"] else "jpg")
                    item = {
                        k: r[k] for k in ("id", "run", "camera", "ts", "kind", "severity", "review")
                    }
                    item.update(data)
                    if media:
                        archive.writestr(name, media)
                        files[name] = hashlib.sha256(media).hexdigest()
                        images.append(
                            dict(
                                id=len(images) + 1,
                                file_name=name,
                                width=data["width"],
                                height=data["height"],
                            )
                        )
                        pin = pins.get(r["camera"], {})
                        camera = next(
                            cam for cam in run["config"]["cameras"] if cam["id"] == r["camera"]
                        )
                        source = pin.get("source_id") or camera["source_id"]
                        group = pin.get("source_sha256") or f"{station_id}/{source}/{rid}"
                        provenance.append(
                            dict(
                                image_id=len(images),
                                file_name=name,
                                source_sha256=files[name],
                                source_media_sha256=pin.get("source_sha256"),
                                source_id=source,
                                source_group=group,
                                split="unassigned",
                                ground_truth=False,
                                station_id=station_id,
                                project_id=run["project_id"],
                                run_id=rid,
                                camera_id=r["camera"],
                                event_id=r["id"],
                                frame_id=data.get("frame_id"),
                                model_id=data.get("model_id"),
                                model_sha256=pin.get("model_sha256"),
                                class_mapping=pin.get("metadata", {}).get("classes", {}),
                                deployment_id=(pin.get("deployment") or {}).get("id"),
                                utc=datetime.fromtimestamp(r["ts"], UTC).isoformat(),
                                source_ms=data.get("source_ms"),
                                review_status=r["review"],
                                event_kind=r["kind"],
                                telemetry=data.get("telemetry"),
                                task=data.get("task"),
                                output_details=data.get("details"),
                                spatial_pairs=spatial.get((source, str(data.get("frame_id"))), []),
                            )
                        )
                        images[-1].update(
                            {
                                k: provenance[-1][k]
                                for k in (
                                    "source_sha256",
                                    "source_group",
                                    "model_id",
                                    "model_sha256",
                                    "station_id",
                                    "camera_id",
                                    "review_status",
                                    "utc",
                                )
                            }
                        )
                        for obj in data["objects"]:
                            cls = obj["class_name"]
                            if cls not in labels:
                                labels.append(cls)
                            x, y, b, d = obj["box"]
                            annotations.append(
                                dict(
                                    id=len(annotations) + 1,
                                    image_id=len(images),
                                    category_id=labels.index(cls) + 1,
                                    bbox=[x, y, b - x, d - y],
                                    area=(b - x) * (d - y),
                                    iscrowd=0,
                                    score=obj["score"],
                                    model_class_id=obj.get("class_id"),
                                    track_id=obj.get("track_id"),
                                )
                            )
                            if obj.get("mask"):
                                annotations[-1]["area"] = polygon_mask_area(
                                    obj["mask"], data["width"], data["height"]
                                )
                                annotations[-1]["segmentation"] = [
                                    [coord for point in ring for coord in point]
                                    for ring in obj["mask"]
                                    if len(ring) >= 3
                                ]
                            if raster := obj.pop("raster", None):
                                ann = annotations[-1]
                                ann["polygon_approximation"] = ann.get("segmentation", [])
                                ann["segmentation"] = coco_raster(
                                    raster, data["width"], data["height"]
                                )
                                ann["area"] = sum(ann["segmentation"]["counts"][1::2])
                            if obj.get("oriented_corners"):
                                annotations[-1]["oriented_corners"] = obj["oriented_corners"]
                            if obj.get("keypoints"):
                                annotations[-1]["keypoints"] = [
                                    value
                                    for x, y, score in obj["keypoints"]
                                    for value in (x, y, 2 if score > 0 else 0)
                                ]
                                annotations[-1]["num_keypoints"] = sum(
                                    k[2] > 0 for k in obj["keypoints"]
                                )
                                annotations[-1]["keypoint_scores"] = [
                                    k[2] for k in obj["keypoints"]
                                ]
                        item["image"] = name
                    manifest.append(item)
                    counts[r["review"] if r["review"] != "unreviewed" else r["kind"]] += 1

                def add(name: str, record: Any) -> None:
                    raw = json.dumps(record, ensure_ascii=False, indent=2).encode()
                    archive.writestr(name, raw)
                    files[name] = hashlib.sha256(raw).hexdigest()

                add(
                    "annotations.json",
                    dict(
                        images=images,
                        annotations=annotations,
                        categories=[dict(id=i + 1, name=n) for i, n in enumerate(labels)],
                    ),
                )
                add(
                    "edge-observations.json",
                    dict(
                        schema="reefvision-edge-review/1",
                        project=run["config"]["name"],
                        pins=run["config"]["pins"],
                        observations=manifest,
                    ),
                )
                add(
                    "synthesis-failure-summary.json",
                    dict(
                        schema="reefvision-edge-failure-summary/1",
                        review_counts=counts,
                        source_run=rid,
                        model_provenance=run["config"]["pins"],
                    ),
                )
                candidates = []
                for item in manifest:
                    predictions = []
                    for obj in item["objects"]:
                        x, y, b, d = obj["box"]
                        predictions.append(
                            dict(
                                class_name=obj["class_name"],
                                bbox=[x, y, b - x, d - y],
                                confidence=obj["score"],
                            )
                        )
                    candidates.append(
                        dict(
                            id=item["id"],
                            width=item["width"],
                            height=item["height"],
                            image_path=item.get("image"),
                            review=item["review"],
                            predictions=predictions,
                            source_run=rid,
                            model_id=item["model_id"],
                        )
                    )
                add("synthesis-review-candidates.json", candidates)
                add(
                    "provenance.json",
                    dict(
                        station_id=station_id,
                        project_id=run["project_id"],
                        run_id=rid,
                        images=provenance,
                        model_pins=pins,
                    ),
                )
                checksums = "".join(f"{v}  {k}\n" for k, v in files.items()).encode()
                archive.writestr("SHA256SUMS", checksums)
                files["SHA256SUMS"] = hashlib.sha256(checksums).hexdigest()
                add(
                    "exchange.json",
                    dict(
                        schema="reefvision-exchange/1",
                        kind="observations",
                        id=target.stem,
                        version="1",
                        files=[
                            dict(path=name, bytes=archive.getinfo(name).file_size, sha256=digest)
                            for name, digest in files.items()
                        ],
                        metadata=dict(
                            station_id=station_id,
                            project_id=run["project_id"],
                            run_id=rid,
                            coordinates="source-pixel-xywh",
                            ground_truth=False,
                        ),
                    ),
                )
        self.register_output(rid, "review export", target)
        return target
