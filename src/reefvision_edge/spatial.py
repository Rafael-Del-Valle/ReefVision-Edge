"""Live stereo acquisition, calibration profiles and measured spatial observations."""

from __future__ import annotations

import csv
import io
import json
import math
import threading
import time
import uuid
import zlib
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from sqlite3 import Connection
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from reefvision_edge.db import Database
from reefvision_edge.spatial_cloud import cloud, ply
from reefvision_edge.spatial_geometry import Board, Geometry, calibrate, detect_board, match_objects
from reefvision_edge.spatial_interchange import validate_profile


class ReferenceCheck(BaseModel):
    """Endpoints of an independent scale reference in the original camera pixels."""

    medium: Literal["air", "in_situ_water", "aquarium_through_wall"]
    evidence: Literal["controlled", "physical"]
    reference_m: float = Field(gt=0, le=10000, allow_inf_nan=False)
    tolerance_m: float = Field(gt=0, le=1000, allow_inf_nan=False)
    left_px: tuple[tuple[float, float], tuple[float, float]]
    right_px: tuple[tuple[float, float], tuple[float, float]]
    note: str = Field(min_length=1, max_length=300)


class Setup(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    left_id: str = Field(min_length=1, max_length=150)
    right_id: str = Field(min_length=1, max_length=150)
    left_lens: str = Field(default="Fixed configuration", min_length=1, max_length=150)
    right_lens: str = Field(default="Fixed configuration", min_length=1, max_length=150)
    medium: Literal["air", "in_situ_water", "aquarium_through_wall"] = "air"
    board: Board = Field(default_factory=lambda: Board.model_validate({}))
    overlap_confirmed: bool
    tolerance_ms: float = Field(default=35, ge=0.1, le=250)
    disconnect_behavior: Literal["fallback_2d", "pause_spatial"] = "fallback_2d"

    @model_validator(mode="after")
    def validate_pair(self) -> Setup:
        if self.left_id == self.right_id or not self.overlap_confirmed:
            raise ValueError("Select distinct cameras and confirm the overlapping field of view.")
        return self


@dataclass
class Frame:
    camera_id: str
    timestamp: float
    frame_id: str
    size: tuple[int, int]
    objects: list[Any]
    image: Any
    classes: tuple[str, ...]
    valid: bool
    lens: str | None
    clock: str
    model_id: str | None
    record: bool
    frame_utc_s: float | None = None
    medium: str | None = None
    arrived: float = field(default_factory=time.monotonic)


@dataclass
class Run:
    pending: dict[str, list[Frame]] = field(default_factory=dict)
    discarded: int = 0
    paired: int = 0
    offset_sum_ms: float = 0.0
    max_skew_ms: float = 0.0
    last: dict[str, float] = field(default_factory=dict)
    clocks: dict[str, str] = field(default_factory=dict)
    tracks: dict[str, dict[str, Any]] = field(default_factory=dict)
    track_number: int = 0
    snapshot: dict[str, Any] | None = None
    updated: float = field(default_factory=time.monotonic)


class SpatialService:
    @contextmanager
    def connection(self) -> Iterator[Connection]:
        with closing(self.database.connect()) as con, con:
            yield con

    def __init__(self, database: Database):
        self.database = database
        self.lock = threading.RLock()
        self.calibration_lock = threading.Lock()
        self.cloud_lock = threading.Lock()
        self.runs: dict[str, Run] = {}
        self.draft: dict[str, Any] | None = None
        self.recent: dict[tuple[str, str], Frame] = {}
        self.images: tuple[str, str, Frame, Frame] | None = None
        self.active: dict[str, Any] | None = None
        self.geometry: Geometry | None = None
        self.current_run: str | None = None
        with self.connection() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS spatial_profiles(
                    id TEXT PRIMARY KEY, profile TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS spatial_reference_checks(
                    sequence INTEGER PRIMARY KEY, profile_id TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS spatial_reference_profile
                ON spatial_reference_checks(profile_id,sequence);
                CREATE TABLE IF NOT EXISTS spatial_pairs(
                    sequence INTEGER PRIMARY KEY, run_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS spatial_history ON spatial_pairs(run_id,sequence);
                CREATE TABLE IF NOT EXISTS spatial_clouds(
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, summary TEXT NOT NULL,
                    payload BLOB NOT NULL);
            """)
            row = con.execute("SELECT profile FROM spatial_profiles WHERE active=1").fetchone()
        if row:
            self.active = json.loads(row[0])
            self.geometry = Geometry(json.loads(row[0]))

    def profiles(self) -> list[dict[str, Any]]:
        with self.connection() as con:
            return [
                json.loads(r[0])
                for r in con.execute("SELECT profile FROM spatial_profiles ORDER BY rowid DESC")
            ]

    def import_profile(self, supplied: dict[str, Any]) -> dict[str, Any]:
        profile = dict(supplied)
        references = profile.pop("reference_checks", [])
        Setup.model_validate(profile)
        if not isinstance(references, list) or len(references) > 256:
            raise ValueError("Too many reference checks or invalid reference history.")
        encoded = json.dumps(profile, allow_nan=False)
        pid = profile["id"]
        with self.lock, self.connection() as con:
            row = con.execute("SELECT profile FROM spatial_profiles WHERE id=?", (pid,)).fetchone()
            if row:
                stored = json.loads(row[0])
                if stored != profile:
                    raise ValueError("A different calibration already uses this profile ID.")
                # Match the parameter serialization already bound to observations and references.
                profile = stored
            g = validate_profile(profile)
            con.execute(
                "INSERT OR IGNORE INTO spatial_profiles(id,profile) VALUES(?,?)", (pid, encoded)
            )
            known = {
                r["id"]: r
                for (payload,) in con.execute(
                    "SELECT payload FROM spatial_reference_checks WHERE profile_id=?", (pid,)
                )
                for r in [json.loads(payload)]
            }
            for item in references:
                if not isinstance(item, dict):
                    raise ValueError("Invalid reference record.")
                check = ReferenceCheck.model_validate(item)
                ref_id = item.get("id")
                if (
                    not isinstance(ref_id, str)
                    or not 0 < len(ref_id) <= 100
                    or check.medium != profile["medium"]
                    or item.get("profile_sha256") != g.profile_sha256
                    or item.get("profile_id") != pid
                ):
                    raise ValueError("Reference evidence belongs to a different calibration.")
                first, second = (
                    g.measure(a, b) for a, b in zip(check.left_px, check.right_px, strict=True)
                )
                if first is None or second is None:
                    raise ValueError("Reference has invalid correspondences.")
                measured = math.dist(first["xyz_m"], second["xyz_m"])
                error = measured - check.reference_m
                if (
                    measured <= 1e-9
                    or not all(
                        isinstance(item.get(k), (float, int))
                        and math.isclose(item[k], v, rel_tol=1e-7, abs_tol=1e-9)
                        for k, v in (("measured_m", measured), ("error_m", error))
                    )
                    or item.get("within_tolerance") is not (abs(error) <= check.tolerance_m)
                ):
                    raise ValueError(
                        "Reference measurement is inconsistent with the supplied endpoints."
                    )
                record = dict(
                    check.model_dump(),
                    id=ref_id,
                    date=item.get("date"),
                    profile_id=pid,
                    profile_sha256=g.profile_sha256,
                    frame=profile["frame"],
                    measured_m=measured,
                    error_m=error,
                    within_tolerance=abs(error) <= check.tolerance_m,
                    measured_endpoints=[v["xyz_m"] for v in (first, second)],
                    endpoint_depth_sigma_m=[v["depth_sigma_m"] for v in (first, second)],
                    imported=True,
                )
                if not isinstance(record["date"], str):
                    raise ValueError("Missing reference date.")
                datetime.fromisoformat(record["date"])
                if ref_id in known:
                    old = known[ref_id]
                    if (
                        ReferenceCheck.model_validate(old) != check
                        or old.get("date") != record["date"]
                    ):
                        raise ValueError("Reference ID conflicts with an existing measurement.")
                    continue
                con.execute(
                    "INSERT INTO spatial_reference_checks(profile_id,payload) VALUES(?,?)",
                    (pid, json.dumps(record, allow_nan=False)),
                )
                known[ref_id] = record
        return {"id": pid, "profile_sha256": g.profile_sha256, "reference_checks": len(references)}

    def reference_checks(self, profile_id: str) -> list[dict[str, Any]]:
        with self.connection() as con:
            if not con.execute(
                "SELECT 1 FROM spatial_profiles WHERE id=?", (profile_id,)
            ).fetchone():
                raise ValueError("Unknown calibration profile.")
            return [
                json.loads(row[0])
                for row in con.execute(
                    "SELECT payload FROM spatial_reference_checks "
                    "WHERE profile_id=? ORDER BY sequence",
                    (profile_id,),
                )
            ]

    def check_reference(self, profile_id: str, supplied: ReferenceCheck) -> dict[str, Any]:
        with self.connection() as con:
            row = con.execute(
                "SELECT profile FROM spatial_profiles WHERE id=?", (profile_id,)
            ).fetchone()
            if not row:
                raise ValueError("Unknown calibration profile.")
            profile = json.loads(row[0])
            if profile.get("medium") != supplied.medium:
                raise ValueError("Use a reference from the calibration medium.")
            geometry = Geometry(profile)
            endpoints = [
                geometry.measure(a, b)
                for a, b in zip(supplied.left_px, supplied.right_px, strict=True)
            ]
            if any(point is None for point in endpoints):
                raise ValueError(
                    "Both reference endpoints need valid synchronized correspondences."
                )
            xyz = [point["xyz_m"] for point in endpoints if point is not None]
            measured = math.dist(xyz[0], xyz[1])
            if measured <= 1e-9 or not math.isfinite(measured):
                raise ValueError("The reference endpoints must be distinct.")
            error = measured - supplied.reference_m
            result = dict(
                **supplied.model_dump(),
                id=uuid.uuid4().hex,
                profile_id=profile_id,
                date=datetime.now(UTC).isoformat(),
                profile_sha256=geometry.profile_sha256,
                frame="left_camera_x_right_y_down_z_forward",
                measured_m=measured,
                error_m=error,
                within_tolerance=abs(error) <= supplied.tolerance_m,
                measured_endpoints=xyz,
                endpoint_depth_sigma_m=[
                    point["depth_sigma_m"] for point in endpoints if point is not None
                ],
            )
            con.execute(
                "INSERT INTO spatial_reference_checks(profile_id,payload) VALUES(?,?)",
                (profile_id, json.dumps(result, allow_nan=False)),
            )
            return result

    def activate(self, profile_id: str | None) -> None:
        with self.lock, self.connection() as con:
            p = None
            if profile_id:
                row = con.execute(
                    "SELECT profile FROM spatial_profiles WHERE id=?", (profile_id,)
                ).fetchone()
                if not row:
                    raise ValueError("Unknown calibration profile.")
                p = json.loads(row[0])
            con.execute("UPDATE spatial_profiles SET active=0 WHERE active=1")
            con.execute("UPDATE spatial_profiles SET active=1 WHERE id=?", (profile_id,))
            self.active = p
            self.geometry = Geometry(p) if p else None
            self.runs.clear()
            self.recent.clear()
            self.images = self.current_run = None

    def begin(self, setup: Setup) -> dict[str, Any]:
        with self.lock:
            self.draft = dict(
                id=uuid.uuid4().hex, setup=setup, size=None, pairs=[], sync=[], last_key=None
            )
            return self.draft_status()

    def draft_status(self) -> dict[str, Any]:
        with self.lock:
            if not self.draft:
                return {}
            d = self.draft
            return dict(
                id=d["id"], setup=d["setup"].model_dump(), size=d["size"], samples=len(d["pairs"])
            )

    def capture(
        self,
        draft_id: str,
        left: Any = None,
        right: Any = None,
        run_id: str | None = None,
        sync_ms: float | None = None,
    ) -> dict[str, Any]:
        with self.calibration_lock:
            with self.lock:
                d = self.draft
                if not d or d["id"] != draft_id:
                    raise ValueError("Start or re-open the current calibration.")
                setup = d["setup"]
                if len(d["pairs"]) >= 48:
                    raise ValueError("Solve these 48 samples or start another calibration.")
                key = None
                if left is None or right is None:
                    left_frame = self.recent.get((run_id or self.current_run or "", setup.left_id))
                    right_frame = self.recent.get(
                        (run_id or self.current_run or "", setup.right_id)
                    )
                    if not left_frame or not right_frame or left_frame.clock != right_frame.clock:
                        raise ValueError(
                            "Awaiting active, common-clock frames from both selected cameras."
                        )
                    if any(
                        f.medium is not None and f.medium != setup.medium
                        for f in (left_frame, right_frame)
                    ):
                        raise ValueError(
                            "Camera operating medium differs from the calibration setup."
                        )
                    if time.monotonic() - min(left_frame.arrived, right_frame.arrived) > 3:
                        raise ValueError("The last captured pair is stale.")
                    sync_ms = abs(left_frame.timestamp - right_frame.timestamp)
                    key = (left_frame.frame_id, right_frame.frame_id)
                    if key == d["last_key"]:
                        raise ValueError("This frame pair was already captured.")
                    left, right = left_frame.image, right_frame.image
                if left is None or right is None:
                    raise ValueError("Source images are unavailable.")
                if sync_ms is not None and (
                    not math.isfinite(sync_ms) or not 0 <= sync_ms <= setup.tolerance_ms
                ):
                    raise ValueError("Frame synchronization exceeds the calibration tolerance.")
            size = (left.shape[1], left.shape[0])
            if d["size"] is not None and d["size"] != size:
                raise ValueError("Calibration image resolution changed. Start a new calibration.")
            pair = detect_board(setup.board, left, right)
            for previous in d["pairs"]:
                if (
                    pair[1].shape == previous[1].shape
                    and np.allclose(pair[0], previous[0])
                    and np.linalg.norm(previous[1] - pair[1], axis=1).mean() < 6
                ):
                    raise ValueError("Move or tilt the target before capturing another pair.")
            with self.lock:
                if d is not self.draft:
                    raise ValueError("Calibration changed during target detection.")
                d["pairs"].append(pair)
                d["sync"].append(sync_ms)
                d["last_key"] = key
                d["size"] = size
                return self.draft_status()

    def solve(self, draft_id: str) -> dict[str, Any]:
        with self.calibration_lock:
            with self.lock:
                d = self.draft
                if not d or d["id"] != draft_id:
                    raise ValueError("Unknown calibration draft.")
                if not d["size"]:
                    raise ValueError("Capture target observations before solving.")
            result = calibrate(d["setup"].board, d["pairs"], d["size"])
            p: dict[str, Any] = d["setup"].model_dump()
            p.update(result)
            p.update(
                id=uuid.uuid4().hex,
                date=datetime.now(UTC).isoformat(),
                sync_errors_ms=d["sync"],
                frame="left_camera_x_right_y_down_z_forward",
                model="OpenCV pinhole + lens distortion",
                cameras=Geometry(p).cameras(),
            )
            with self.lock:
                if d is not self.draft:
                    raise ValueError("Calibration changed during optimization.")
                with self.connection() as con:
                    con.execute(
                        "INSERT INTO spatial_profiles(id,profile) VALUES(?,?)",
                        (p["id"], json.dumps(p, allow_nan=False)),
                    )
                self.draft = None
                self.activate(p["id"])
            return p

    def _unavailable(self, run_id: str, reason: str) -> None:
        r = self.runs[run_id]
        r.snapshot = dict(
            run_id=run_id,
            status=reason,
            objects=[],
            counts=None,
            classes=[],
            cameras=self.active["cameras"] if self.active else [],
            profile_id=self.active["id"] if self.active else None,
        )
        r.updated = time.monotonic()
        if self.images and self.images[0] == run_id:
            self.images = None

    def observe(
        self,
        run_id: str,
        camera_id: str,
        timestamp_ms: float,
        width: int,
        height: int,
        objects: Any,
        image: Any = None,
        *,
        classes: Any = (),
        frame_id: Any = None,
        lens: str | None = None,
        valid: bool = True,
        clock: str = "station",
        model_id: str | None = None,
        record: bool = True,
        frame_utc_s: float | None = None,
        medium: str | None = None,
    ) -> dict[str, Any] | None:
        with self.lock:
            p = self.active
            draft = self.draft["setup"] if self.draft else None
            active_member = bool(p and camera_id in (p["left_id"], p["right_id"]))
            draft_member = bool(draft and camera_id in (draft.left_id, draft.right_id))
            if not (active_member or draft_member) or not math.isfinite(timestamp_ms):
                return None
            f = Frame(
                camera_id,
                timestamp_ms,
                str(frame_id if frame_id is not None else timestamp_ms),
                (width, height),
                list(objects or ()),
                image,
                tuple(classes or ()),
                valid,
                lens,
                clock,
                model_id,
                record,
                frame_utc_s,
                medium,
            )
            if len(self.runs) >= 8 and run_id not in self.runs:
                self.end_run(min(self.runs, key=lambda k: self.runs[k].updated))
            r = self.runs.setdefault(run_id, Run())
            self.current_run = run_id
            self.recent[run_id, camera_id] = f
            if not active_member or p is None or self.geometry is None:
                return None
            if r.clocks.get(camera_id) != clock:
                r.last.pop(camera_id, None)
                if camera_id in r.clocks:
                    for key, frames in r.pending.items():
                        kept = [] if key == camera_id else [v for v in frames if v.clock == clock]
                        r.discarded += len(frames) - len(kept)
                        r.pending[key] = kept
                r.tracks.clear()
                r.clocks[camera_id] = clock
            if timestamp_ms <= r.last.get(camera_id, -math.inf):
                r.discarded += 1
                return None
            r.last[camera_id] = timestamp_ms
            left_id, right_id = p["left_id"], p["right_id"]
            side = "left" if camera_id == left_id else "right"
            if (medium is not None and medium != p["medium"]) or (
                p["medium"] != "air" and medium is None
            ):
                r.discarded += 1 + sum(len(frames) for frames in r.pending.values())
                r.pending.clear()
                r.tracks.clear()
                self._unavailable(
                    run_id, "Operating medium differs or is unconfirmed for a water calibration"
                )
                return None
            if (
                (not valid and image is None)
                or list(f.size) != p["size"]
                or (lens is not None and lens != p[side + "_lens"])
                or (lens is None and p[side + "_lens"] != "Fixed configuration")
            ):
                r.pending.clear()
                r.tracks.clear()
                self._unavailable(
                    run_id,
                    "Invalid observation or changed resolution/lens; spatial measurement paused",
                )
                return None
            peer = right_id if camera_id == left_id else left_id
            own = r.pending.setdefault(camera_id, [])
            own.append(f)
            # Keep latency and memory bounded even for full-resolution stereo images.
            limit = max(1, min(4, (32 * 1024**2) // max(1, getattr(image, "nbytes", 0))))
            if len(own) > limit:
                r.discarded += len(own) - limit
                del own[:-limit]
            other = r.pending.setdefault(peer, [])
            if not other:
                return None
            if not clock or other[-1].clock != clock:
                self._unavailable(run_id, "Unsynchronized frames: cameras use different clocks")
                return None
            nearest = min(
                range(len(other)), key=lambda index: abs(other[index].timestamp - timestamp_ms)
            )
            partner = other[nearest]
            sync = abs(partner.timestamp - timestamp_ms)
            if sync > p["tolerance_ms"]:
                # Only discard frames that cannot match any later arrival on the other stream.
                stale = sum(v.timestamp < timestamp_ms - p["tolerance_ms"] for v in other)
                del other[:stale]
                r.discarded += stale
                self._unavailable(run_id, "Unsynchronized frames")
                return None
            r.discarded += len(own) - 1 + nearest
            own.clear()
            del other[: nearest + 1]
            left, right = (f, partner) if side == "left" else (partner, f)
            signed_offset = right.timestamp - left.timestamp
            r.paired += 1
            r.offset_sum_ms += signed_offset
            r.max_skew_ms = max(r.max_skew_ms, sync)
            timestamp = (left.timestamp + right.timestamp) / 2
            entries: list[dict[str, Any]] = []
            complete = False
            status = "Paired imagery; inference unavailable"
            if left.valid and right.valid:
                entries, complete = match_objects(
                    self.geometry,
                    left.objects,
                    right.objects,
                    shared_pose=bool(left.model_id and left.model_id == right.model_id),
                    images=(left.image, right.image),
                )
                status = "Partial or ambiguous association"
            self._track(r, entries, timestamp)
            counts = None
            if complete and left.classes and left.classes == right.classes:
                counts = [0] * len(left.classes)
                for entry in entries:
                    i = entry["class_id"]
                    if not (0 <= i < len(counts)) or left.classes[i] != entry["class_name"]:
                        counts = None
                        break
                    counts[i] += 1
            pair_id = uuid.uuid4().hex
            result = dict(
                run_id=run_id,
                pair_id=pair_id,
                profile_id=p["id"],
                profile_sha256=self.geometry.profile_sha256,
                frame="left_camera_x_right_y_down_z_forward",
                units="m",
                left_frame_id=left.frame_id,
                right_frame_id=right.frame_id,
                timestamp_ms=timestamp,
                sync_error_ms=sync,
                right_minus_left_ms=signed_offset,
                synchronization_basis=(
                    "shared_media_presentation"
                    if clock.startswith("paired-media:")
                    else "software_capture_arrival"
                    if clock == "station-monotonic"
                    else "supplied_clock"
                ),
                capture_utc_s={"left": left.frame_utc_s, "right": right.frame_utc_s},
                tolerance_ms=p["tolerance_ms"],
                medium_confirmed=left.medium == right.medium == p["medium"],
                lens_confirmed=left.lens == p["left_lens"] and right.lens == p["right_lens"],
                clock=clock,
                classes=list(left.classes),
                counts=counts,
                objects=entries,
                cameras=p["cameras"],
                status="Paired" if counts is not None else status,
                medium=p["medium"],
                left_id=left_id,
                right_id=right_id,
                left_objects=len(left.objects),
                right_objects=len(right.objects),
                recorded=left.record and right.record,
            )
            # Each measured position is stored once. Trails are reconstructed from ordered pairs.
            if result["recorded"]:
                payload = {
                    **result,
                    "objects": [{k: v for k, v in e.items() if k != "trail"} for e in entries],
                }
                with self.connection() as con:
                    con.execute(
                        "INSERT INTO spatial_pairs(run_id,profile_id,payload) VALUES(?,?,?)",
                        (run_id, p["id"], json.dumps(payload, allow_nan=False)),
                    )
            r.snapshot = result
            r.updated = time.monotonic()
            self.images = (run_id, pair_id, left, right)
            return result

    @staticmethod
    def _track(r: Run, entries: list[dict[str, Any]], t: float) -> None:
        r.tracks = {k: v for k, v in r.tracks.items() if 0 < t - v["t"] <= 1500}
        links: list[list[str]] = []
        for e in entries:
            links.append(
                [
                    k
                    for k, v in r.tracks.items()
                    if e["class_name"] == v["class_name"]
                    and math.dist(e["xyz_m"], v["xyz_m"]) <= 0.05 + 0.6 * (t - v["t"]) / 1000
                ]
            )
        for e, options in zip(entries, links, strict=True):
            previous = None
            if len(options) == 1 and sum(options[0] in ids for ids in links) == 1:
                track = options[0]
                previous = r.tracks[track]
            else:
                r.track_number += 1
                track = f"S{r.track_number}"
            xyz = e["xyz_m"]
            trail = [*previous["trail"], xyz][-32:] if previous else [xyz]
            displacement = math.dist(xyz, previous["origin"]) if previous else 0.0
            e.update(
                track_id=track,
                trail=trail,
                displacement_m=displacement,
                speed_m_s=math.dist(xyz, previous["xyz_m"]) * 1000 / (t - previous["t"])
                if previous
                else None,
            )
            r.tracks[track] = dict(
                class_name=e["class_name"],
                xyz_m=xyz,
                t=t,
                trail=trail,
                origin=previous["origin"] if previous else xyz,
            )

    def disconnect(self, run_id: str, camera_id: str) -> None:
        with self.lock:
            self.recent.pop((run_id, camera_id), None)
            if (
                run_id in self.runs
                and self.active
                and camera_id in (self.active["left_id"], self.active["right_id"])
            ):
                self.runs[run_id].pending.clear()
                self.runs[run_id].tracks.clear()
                self.runs[run_id].last.pop(camera_id, None)
                self._unavailable(
                    run_id,
                    "Camera disconnected; "
                    + (
                        "2D monitoring available"
                        if self.active["disconnect_behavior"] == "fallback_2d"
                        else "spatial monitoring paused"
                    ),
                )

    def end_run(self, run_id: str) -> None:
        with self.lock:
            self.runs.pop(run_id, None)
            self.recent = {k: v for k, v in self.recent.items() if k[0] != run_id}
            if self.images and self.images[0] == run_id:
                self.images = None
            if self.current_run == run_id:
                self.current_run = None

    def state(self, run_id: str | None = None) -> dict[str, Any]:
        with self.lock:
            r = self.runs.get(run_id or self.current_run or "")
            scene = r.snapshot if r else None
            if r and scene and time.monotonic() - r.updated > 5:
                scene = {
                    **scene,
                    "status": "Stale pair; awaiting fresh observations",
                    "objects": [],
                    "counts": None,
                    "pair_id": None,
                }
            return dict(
                profile=self.active,
                draft=self.draft_status(),
                run_id=run_id or self.current_run,
                scene=scene,
                synchronization=(
                    {
                        "paired": r.paired,
                        "discarded_frames": r.discarded,
                        "pending_frames": sum(len(v) for v in r.pending.values()),
                        "mean_right_minus_left_ms": r.offset_sum_ms / r.paired
                        if r.paired
                        else None,
                        "max_abs_offset_ms": r.max_skew_ms if r.paired else None,
                    }
                    if r
                    else None
                ),
            )

    def paired_images(self, run_id: str | None = None) -> tuple[str, str, Frame, Frame]:
        with self.lock:
            if (
                not self.images
                or (run_id and self.images[0] != run_id)
                or time.monotonic() - min(f.arrived for f in self.images[2:]) > 5
            ):
                raise ValueError("A fresh synchronized image pair is required.")
            return self.images

    def compute_cloud(
        self,
        run_id: str | None,
        mode: str,
        voxel_mm: float,
        max_depth_m: float,
        min_range_m: float = 0,
    ) -> dict[str, Any]:
        if not self.cloud_lock.acquire(blocking=False):
            raise ValueError("Point-cloud reconstruction is busy.")
        try:
            with self.lock:
                rid, pair_id, a, b = self.paired_images(run_id)
                g = self.geometry
                scene = self.runs[rid].snapshot
                profile_id = self.active["id"] if self.active else None
            if g is None or a.image is None or b.image is None:
                raise ValueError("Synchronized calibrated source imagery is required.")
            result = cloud(
                g, a.image, b.image, mode, voxel_mm, max_depth_m, min_range_m=min_range_m
            )
            result.update(
                cloud_id=uuid.uuid4().hex,
                created_at=datetime.now(UTC).isoformat(),
                pair_id=pair_id,
                run_id=rid,
                profile_id=profile_id,
                medium=scene.get("medium") if scene else None,
                scene=scene,
                timestamp_ms=(a.timestamp + b.timestamp) / 2,
            )
            encoded = zlib.compress(ply(result).encode("ascii"), level=3)
            summary = {
                k: v for k, v in result.items() if k not in {"points", "scene", "diagnostic_maps"}
            }
            with self.lock:
                if self.geometry is not g or rid not in self.runs:
                    raise ValueError("The project or calibration changed during reconstruction.")
                with self.connection() as con:
                    con.execute(
                        "INSERT INTO spatial_clouds VALUES(?,?,?,?)",
                        (result["cloud_id"], rid, json.dumps(summary), encoded),
                    )
            return result
        finally:
            self.cloud_lock.release()

    def history(self, run_id: str) -> Iterator[str]:
        with self.connection() as con:
            for row in con.execute(
                "SELECT payload FROM spatial_pairs WHERE run_id=? ORDER BY sequence", (run_id,)
            ):
                yield row[0] + "\n"

    def trajectory_csv(self, run_id: str) -> Iterator[str]:
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(
            [
                "run_id",
                "pair_id",
                "profile_sha256",
                "medium",
                "clock",
                "timestamp_ms",
                "right_minus_left_ms",
                "counts",
                "track_id",
                "class_id",
                "class_name",
                "x_m",
                "y_m",
                "z_m",
                "depth_sigma_m",
                "speed_m_s",
            ]
        )
        yield output.getvalue()
        for line in self.history(run_id):
            pair = json.loads(line)
            for obj in pair["objects"] or [{}]:
                row = [
                    pair["run_id"],
                    pair["pair_id"],
                    pair.get("profile_sha256"),
                    pair.get("medium"),
                    pair.get("clock"),
                    pair["timestamp_ms"],
                    pair.get("right_minus_left_ms"),
                    json.dumps(pair["counts"]) if pair["counts"] is not None else None,
                    obj.get("track_id"),
                    obj.get("class_id"),
                    obj.get("class_name"),
                    *obj.get("xyz_m", [None, None, None]),
                    obj.get("depth_sigma_m"),
                    obj.get("speed_m_s"),
                ]
                output.seek(0)
                output.truncate()
                writer.writerow(
                    [
                        "'" + v
                        if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v
                        for v in row
                    ]
                )
                yield output.getvalue()

    def clouds(self) -> list[dict[str, Any]]:
        with self.connection() as con:
            return [
                json.loads(row[0])
                for row in con.execute(
                    "SELECT summary FROM spatial_clouds ORDER BY rowid DESC LIMIT 200"
                )
            ]

    def export_cloud(self, cloud_id: str) -> bytes | None:
        with self.connection() as con:
            row = con.execute(
                "SELECT payload FROM spatial_clouds WHERE id=?", (cloud_id,)
            ).fetchone()
        return zlib.decompress(row[0]) if row else None

    def recorded_runs(self) -> list[dict[str, Any]]:
        with self.connection() as con:
            return [
                dict(run_id=row[0], pairs=row[1])
                for row in con.execute(
                    "SELECT run_id,count(*) FROM spatial_pairs GROUP BY run_id "
                    "ORDER BY max(sequence) DESC LIMIT 200"
                )
            ]


def spatial_video_frame(snapshot: dict[str, Any] | None, width: int, height: int) -> Any:
    """Orthographic X/Z projection for the independently recorded scientific stream."""
    im = np.empty((height, width, 3), np.uint8)
    im[:] = (33, 29, 8)
    objects = (snapshot or {}).get("objects", [])
    limit = max([1.0] + [max(abs(e["xyz_m"][0]) * 2, e["xyz_m"][2]) * 1.15 for e in objects])
    scale = min(height * 0.75, width * 0.43) / limit

    def xy(p: list[float]) -> tuple[int, int]:
        return int(width / 2 + p[0] * scale), int(height * 0.87 - p[2] * scale)

    def label(
        value: str, pt: tuple[int, int], color: tuple[int, int, int] = (213, 225, 215)
    ) -> None:
        cv2.putText(
            im,
            value,
            pt,
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.35, min(width, height) / 900),
            color,
            1,
            cv2.LINE_AA,
        )

    for i in range(-4, 5):
        x = i * limit / 4
        cv2.line(im, xy([x, 0, 0]), xy([x, 0, limit]), (71, 64, 33))
    for i in range(5):
        z = i * limit / 4
        cv2.line(im, xy([-limit, 0, z]), xy([limit, 0, z]), (71, 64, 33))
    label("Spatial Monitor | X/Z top view (m)", (12, 22))
    label((snapshot or {}).get("status", "Awaiting calibrated pair"), (12, 45))
    if snapshot and snapshot.get("timestamp_ms") is not None:
        label(
            f"Pair {snapshot['timestamp_ms']:.1f} ms / sync {snapshot['sync_error_ms']:.1f} ms",
            (12, height - 9),
        )
    for e in objects:
        pos = xy(e["xyz_m"])
        trail = np.array([xy(v) for v in e["trail"]], np.int32)
        cv2.polylines(im, [trail], False, (120, 155, 79), 1)
        cv2.circle(im, pos, 5, (191, 227, 92), -1, cv2.LINE_AA)
        label(f"{e['track_id']} {e['class_name']} {e['distance_m']:.2f}m", (pos[0] + 7, pos[1] - 4))
    return im


def mount(app: FastAPI) -> SpatialService:
    from reefvision_edge.spatial_api import create_spatial_router

    service = SpatialService(app.state.database)
    app.state.spatial = service
    app.include_router(create_spatial_router(service))
    return service
