"""Project settings and durable, replayable field-observation workbooks."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import field_timing as timing
from . import session_manifest
from .db import Database
from .field_workbook import FieldSheet, save_workbook

Record = dict[str, Any]


class Recording(BaseModel):
    model_config = ConfigDict(extra="forbid")
    raw: bool = False
    annotated: bool = False
    combined: bool = False
    spatial: bool = False
    excel: bool = True
    predictions: bool = False
    events: bool = False
    timelapse: bool = False
    fps: float = Field(10, ge=0.1, le=120)
    width: int = Field(0, ge=0, le=8192)
    height: int = Field(0, ge=0, le=8192)
    quality: int = Field(85, ge=1, le=100)
    codec: Literal["mp4v", "MJPG", "avc1"] = "mp4v"
    segment_seconds: float = Field(300, ge=1, le=86400)
    pre_seconds: float = Field(3, ge=0, le=30)
    post_seconds: float = Field(5, ge=0, le=120)
    timelapse_seconds: float = Field(10, ge=1, le=86400)
    mode: Literal["continuous", "manual", "scheduled", "detection", "uncertainty", "anomaly"] = (
        "continuous"
    )
    schedule_start: str = Field("00:00", pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    schedule_end: str = Field("23:59", pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class Camera(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    name: str = Field(min_length=1, max_length=96)
    source_id: str = Field(min_length=1)
    model_id: str | None = None
    confidence_threshold: float = Field(0.25, ge=0, le=1)
    anomaly_class: str | None = Field(None, max_length=160)
    iou_threshold: float = Field(0.45, ge=0, le=1)
    inference_interval_s: float = Field(0, ge=0, le=86400)
    roi: list[float] | None = None
    overlays: dict[str, Any] = Field(default_factory=dict)
    recording: dict[str, Any] = Field(default_factory=dict)
    width: int = Field(0, ge=0, le=8192)
    height: int = Field(0, ge=0, le=8192)
    fps: float = Field(0, ge=0, le=240)
    pixel_format: Literal["auto", "MJPG", "YUY2", "YUYV", "NV12"] = "auto"
    loop: bool = False
    compute: Literal["cpu", "auto", "gpu", "tensorrt"] = "auto"
    operating_profile: Literal[
        "maximum_accuracy",
        "balanced",
        "maximum_speed",
        "low_power",
        "multi_camera",
        "long_duration",
    ] = "balanced"
    tile_width: int = Field(1920, ge=32, le=8192)
    tile_height: int = Field(1344, ge=32, le=8192)
    tile_overlap: float = Field(0.4, ge=0, le=0.9)
    tile_overlap_y: float | None = Field(None, ge=0, le=0.9)
    profile: str = "full_frame"
    media_timeline: str | None = Field(None, max_length=120)
    lens: str | None = None
    optical_medium: Literal["air", "in_situ_water", "aquarium_through_wall"] | None = None

    @field_validator("roi")
    @classmethod
    def validate_roi(cls, box: list[float] | None) -> list[float] | None:
        if box is not None and (
            len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)
        ):
            raise ValueError("ROI requires normalized left, top, right, bottom coordinates.")
        return box


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=120)
    cameras: list[Camera] = Field(min_length=1, max_length=32)
    project_dir: str | None = Field(default=None, min_length=1)
    video_dir: str = Field(min_length=1)
    excel_dir: str = Field(min_length=1)
    recording: Recording = Field(default_factory=lambda: Recording.model_validate({}))
    logging_seconds: float = Field(1, ge=0, le=86400)
    freshness_seconds: float = Field(2, gt=0, le=86400)
    finalization_delay_seconds: float = Field(0.25, ge=0, le=5)
    sync_seconds: float = Field(15, ge=1, le=86400)
    free_space_mb: int = Field(64, ge=1, le=1000000)
    archive_review_days: int = Field(0, ge=0, le=36500)
    latency_warning_ms: float = Field(500, gt=0, le=600000)
    auto_resume: bool = False
    tracking_history: int = Field(60, ge=1, le=1000)
    batch_compatible_cameras: bool = False
    batch_wait_ms: int = Field(12, ge=1, le=50)
    rules: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    measurements: list[dict[str, Any]] = Field(default_factory=list, max_length=32)
    regions: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    filename_prefix: str = Field("", max_length=80)

    @model_validator(mode="after")
    def distinct_cameras(self) -> Project:
        for key in ("id", "source_id"):
            if len({getattr(c, key) for c in self.cameras}) != len(self.cameras):
                raise ValueError("Each camera and source must be unique within the project.")
        if any(c.id == "__combined__" for c in self.cameras):
            raise ValueError("Reserved camera ID.")
        for cam in self.cameras:
            Recording.model_validate(self.recording.model_dump() | cam.recording)
        return self


MODEL_SETTINGS = (
    "model_id",
    "confidence_threshold",
    "iou_threshold",
    "profile",
    "tile_width",
    "tile_height",
    "tile_overlap",
    "tile_overlap_y",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS field_model_changes(sequence INTEGER PRIMARY KEY, project TEXT,
camera TEXT, source TEXT, selected TEXT, previous TEXT);
CREATE TABLE IF NOT EXISTS field_projects(id TEXT PRIMARY KEY, config TEXT NOT NULL, archived
INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS field_runs(id TEXT PRIMARY KEY, project_id TEXT REFERENCES
field_projects(id), started REAL NOT NULL, ended REAL, status TEXT NOT NULL, config TEXT NOT
NULL, mappings TEXT NOT NULL, workbook TEXT NOT NULL, synced INTEGER NOT NULL DEFAULT 0,
sync_error TEXT, tick INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS field_one_active ON field_runs(project_id) WHERE status=
'running' ;
CREATE TABLE IF NOT EXISTS field_frames(run TEXT NOT NULL, camera TEXT NOT NULL, frame TEXT NOT
NULL, ts REAL NOT NULL, counts TEXT, PRIMARY KEY(run, camera, frame));
CREATE INDEX IF NOT EXISTS field_frame_time ON field_frames(run, camera, ts);
CREATE TABLE IF NOT EXISTS field_observations(id INTEGER PRIMARY KEY, run TEXT NOT NULL
REFERENCES field_runs(id), camera TEXT NOT NULL, slot TEXT NOT NULL, ts REAL NOT NULL, frame
TEXT, counts TEXT, UNIQUE(run, camera, slot), UNIQUE(run, camera, frame));
CREATE INDEX IF NOT EXISTS field_observation_run ON field_observations(run, id);
CREATE TABLE IF NOT EXISTS field_log_windows(sequence INTEGER PRIMARY KEY, run TEXT NOT NULL,
opened REAL NOT NULL, closed REAL, first_slot INTEGER NOT NULL, last_slot INTEGER);
CREATE UNIQUE INDEX IF NOT EXISTS field_open_logging ON field_log_windows(run) WHERE closed IS NULL;
CREATE INDEX IF NOT EXISTS field_log_history ON field_log_windows(run,sequence);
CREATE INDEX IF NOT EXISTS field_obs_timeline ON field_observations(run,camera,ts,id);
CREATE TABLE IF NOT EXISTS field_parts(run TEXT NOT NULL, part INTEGER NOT NULL, path TEXT NOT
NULL, PRIMARY KEY(run, part));
"""


def safe_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE).strip("._")[:72] or "Project"


def destination(value: str | Path, minimum_mb: int) -> Path:
    path = Path(value)
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f"Selected directory unavailable: {value}")
    if shutil.disk_usage(path).free < minimum_mb * 1048576:
        raise ValueError(f"Insufficient free space in selected directory: {value}")
    try:
        with tempfile.TemporaryFile(dir=path) as probe:
            probe.write(b"edge")
            probe.flush()
            os.fsync(probe.fileno())
    except OSError as exc:
        raise ValueError(f"Selected directory cannot be written: {value}") from exc
    return path


def sheet_names(cameras: list[Record]) -> dict[str, str]:
    result = {}
    used = {"combined"}
    for cam in cameras:
        base = re.sub(r"[\x00-\x1f\\/*?:\[\]]", "_", cam["name"]).strip("'")[:31] or "Camera"
        name = base
        n = 1
        while name.casefold() in used:
            n += 1
            suffix = f" ({n})"
            name = base[: 31 - len(suffix)] + suffix
        result[cam["id"]] = name
        used.add(name.casefold())
    return result


class Journal:
    def __init__(
        self, db: Database, rows_per_sheet: int = 1048575, *, clock: timing.Clock | None = None
    ) -> None:
        self.db = db
        self.clock = clock or timing.SystemClock()
        self.probes: dict[str, timing.FrameDiagnostics] = {}
        self.rows_per_sheet = rows_per_sheet
        self._sync_lock = threading.RLock()
        with self.connection() as con:
            con.executescript(SCHEMA + timing.SCHEMA)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        con = self.db.connect()
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    def save(self, project: Project, identifier: str | None = None) -> Record:
        config = Project.model_validate(project).model_dump_json()
        with self.connection() as c:
            if identifier:
                c.execute("BEGIN IMMEDIATE")
                row = c.execute(
                    "SELECT config FROM field_projects WHERE id=?", (identifier,)
                ).fetchone()
                if row is None:
                    raise KeyError(identifier)
                previous = {
                    camera.id: camera for camera in Project.model_validate_json(row[0]).cameras
                }
                for camera in project.cameras:
                    before = previous.get(camera.id)
                    if (
                        before
                        and before.source_id == camera.source_id
                        and before.model_id != camera.model_id
                    ):
                        snapshot = {key: getattr(before, key) for key in MODEL_SETTINGS}
                        c.execute(
                            "INSERT INTO field_model_changes(project,camera,source,selected,"
                            "previous) VALUES(?,?,?,?,?)",
                            (
                                identifier,
                                camera.id,
                                camera.source_id,
                                camera.model_id,
                                json.dumps(snapshot),
                            ),
                        )
                if not c.execute(
                    "UPDATE field_projects SET config=?,updated=? WHERE id=?",
                    (config, time.time(), identifier),
                ).rowcount:
                    raise KeyError(identifier)
            else:
                identifier = uuid.uuid4().hex
                c.execute(
                    "INSERT INTO field_projects VALUES(?,?,0,?)", (identifier, config, time.time())
                )
        return self.get(identifier)

    def projects(self) -> list[Record]:
        with self.connection() as c:
            rows = c.execute("SELECT * FROM field_projects ORDER BY updated DESC").fetchall()
        return [
            Project.model_validate_json(r["config"]).model_dump()
            | {"id": r["id"], "archived": bool(r["archived"])}
            for r in rows
        ]

    def get(self, identifier: str) -> Record:
        with self.connection() as c:
            r = c.execute("SELECT * FROM field_projects WHERE id=?", (identifier,)).fetchone()
        if not r:
            raise KeyError(identifier)
        return Project.model_validate_json(r["config"]).model_dump() | {
            "id": identifier,
            "archived": bool(r["archived"]),
        }

    def rollback_model(self, identifier: str, camera_id: str, expected: str | None) -> Record:
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT config FROM field_projects WHERE id=?", (identifier,)
            ).fetchone()
            if row is None:
                raise KeyError(identifier)
            project = Project.model_validate_json(row[0])
            camera = next((cam for cam in project.cameras if cam.id == camera_id), None)
            if camera is None:
                raise KeyError(camera_id)
            change = c.execute(
                """SELECT sequence,selected,previous FROM field_model_changes
                   WHERE project=? AND camera=? AND source=? ORDER BY sequence DESC LIMIT 1""",
                (identifier, camera_id, camera.source_id),
            ).fetchone()
            if change is None or expected != camera.model_id or change["selected"] != expected:
                raise ValueError("There is no matching previous deployment for this saved camera.")
            restored = json.loads(change["previous"])
            for key in MODEL_SETTINGS:
                setattr(camera, key, restored[key])
            c.execute(
                "UPDATE field_projects SET config=?,updated=? WHERE id=?",
                (project.model_dump_json(), time.time(), identifier),
            )
            c.execute("DELETE FROM field_model_changes WHERE sequence=?", (change["sequence"],))
        return self.get(identifier)

    def duplicate(self, identifier: str) -> Record:
        cfg = self.get(identifier)
        cfg["name"] = cfg["name"][:111] + " (copy)"
        cfg.pop("id")
        cfg.pop("archived")
        return self.save(Project(**cfg))

    def archive(self, identifier: str, archived: bool) -> Record:
        with self.connection() as c:
            if not c.execute(
                "UPDATE field_projects SET archived=? WHERE id=?", (int(archived), identifier)
            ).rowcount:
                raise KeyError(identifier)
        return self.get(identifier)

    def begin(
        self,
        identifier: str,
        mappings: dict[str, list[str]],
        now: float | None = None,
        pins: Record | None = None,
        logging_enabled: bool = True,
    ) -> Record:
        cfg = self.get(identifier)
        if cfg["archived"]:
            raise ValueError("Project is archived.")
        cfg["volume_devices"] = {
            key: destination(cfg[key], cfg["free_space_mb"]).stat().st_dev
            for key in ("video_dir", "excel_dir", "project_dir")
            if cfg.get(key)
        }
        for mapping in mappings.values():
            if len(mapping) > 16383 or any(
                len(n) > 32767 or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", n) for n in mapping
            ):
                raise ValueError(
                    "The exact model class mapping cannot be represented in an Excel worksheet."
                )
        from . import __version__

        # An explicit historical UTC origin is the v1 replay API. New field runs
        # sample both clocks together, including when a deterministic clock is injected.
        cfg["schedule_version"] = 1 if now is not None else 2
        cfg["logging_enabled"] = logging_enabled
        cfg["workbook_schema"] = "utc-timestamp-v1"
        cfg["application_version"] = __version__
        cfg["runtime"] = session_manifest.environment()
        cfg["pins"] = pins or {}
        for cam in cfg["cameras"]:
            cam["recording"] = cfg["recording"] | cam["recording"]
        rid = uuid.uuid4().hex
        base = safe_name(cfg["filename_prefix"] or cfg["name"])
        anchor = self.clock.sample()
        if now is None:
            cfg["monotonic_start_s"] = anchor.mono
            cfg["timing_policy"] = timing.policy(cfg, self.clock)
        started = anchor.utc if now is None else now
        workbook = Path(cfg["excel_dir"]) / f"{base}_{rid[:12]}_Data.xlsx"
        with self.connection() as c:
            try:
                c.execute(
                    """
                    INSERT INTO field_runs(id, project_id, started, status, config, mappings,
                    workbook) VALUES(?, ?, ?, 'running', ?, ?, ?)
                    """,
                    (
                        rid,
                        identifier,
                        started,
                        json.dumps(cfg),
                        json.dumps(mappings),
                        str(workbook),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("This project already has an active run.") from exc
            if now is None:
                initial = dict(id=rid, config=cfg)
                timing.clock_sample(c, initial, anchor)
                timing.event(
                    c, initial, anchor, "recording" if logging_enabled else "recording_paused"
                )
                for cam in cfg["cameras"]:
                    timing.event(c, initial, anchor, "connecting", cam["id"])
            if logging_enabled:
                c.execute(
                    "INSERT INTO field_log_windows(run,opened,first_slot) VALUES(?,?,1)",
                    (rid, started),
                )
            if cfg.get("project_dir"):
                try:
                    session_manifest.write_start(
                        Path(cfg["project_dir"]),
                        {
                            "schema": "reefvision-edge-session/1",
                            "stage": "configured",
                            "project_id": identifier,
                            "run_id": rid,
                            "started_unix_utc": started,
                            "classes": mappings,
                            "settings": cfg,
                            "workbook": str(workbook),
                        },
                    )
                except OSError as exc:
                    raise ValueError(f"Could not write the session manifest: {exc}") from exc
        if now is None:
            self.probes[rid] = timing.FrameDiagnostics()
        return self.get_run(rid)

    def get_run(self, rid: str) -> Record:
        with self.connection() as c:
            row = c.execute("SELECT * FROM field_runs WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise KeyError(rid)
        return dict(row) | {
            "config": json.loads(row["config"]),
            "mappings": json.loads(row["mappings"]),
        }

    def runs(self, active: bool = False) -> list[Record]:
        with self.connection() as c:
            return [
                dict(r)
                for r in c.execute(
                    """
                    SELECT id, project_id, started, ended, status, workbook, sync_error, synced
                    FROM field_runs
                    """
                    + ("WHERE status='running' " if active else "")
                    + "ORDER BY started DESC"
                )
            ]

    def finish(self, rid: str, status: str) -> None:
        run = self.get_run(rid)
        if run["config"].get("schedule_version") == 2:
            self._advance(run, status=status)
            self.probes.pop(rid, None)
            return
        with self.connection() as c:
            ended = time.time()
            self._close_window(c, rid, ended)
            c.execute(
                "UPDATE field_runs SET status=?,ended=? WHERE id=? AND status='running'",
                (status, ended, rid),
            )

    def observe(
        self,
        rid: str,
        camera: str,
        frame: str | int,
        ts: float,
        counts: list[int] | None,
        run: Record | None = None,
        *,
        packet: Record | None = None,
    ) -> bool:
        """Return the admission decision for detailed prediction recording."""
        record = run or self.get_run(rid)
        mapping = record["mappings"].get(camera)
        if mapping is None:
            if packet is None or record["config"].get("schedule_version") != 2:
                return False
            # Preserve publication diagnostics for models with no countable output
            # or with Excel disabled. They must not create observation rows.
            mapping, counts = [], None
        if not math.isfinite(ts) or (
            counts is not None
            and (len(counts) != len(mapping) or any(type(n) is not int or n < 0 for n in counts))
        ):
            raise ValueError("Invalid observation timestamp or class counts.")
        data = None if counts is None else json.dumps(counts)
        if record["config"].get("schedule_version") == 2:
            payload = packet if packet is not None else {}
            start = self.clock.monotonic()
            with self.connection() as c:
                c.execute("BEGIN IMMEDIATE")
                stamp = self.clock.sample()
                admitted = timing.publish(
                    c,
                    record,
                    camera,
                    str(frame),
                    ts,
                    data,
                    payload,
                    stamp,
                    (stamp.mono - start) * 1000,
                )
            payload["prediction_db_ms"] = (self.clock.monotonic() - start) * 1000
            return admitted
        with self.connection() as c:
            if record["config"]["logging_seconds"] == 0:
                c.execute(
                    """
                    INSERT OR IGNORE INTO field_observations(run, camera, slot, ts, frame,
                    counts) VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (rid, camera, str(frame), ts, str(frame), data),
                )
            else:
                c.execute(
                    "INSERT OR IGNORE INTO field_frames VALUES(?,?,?,?,?)",
                    (rid, camera, str(frame), ts, data),
                )
        return True

    def combined(self, rid: str, mapping: list[str]) -> None:
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            mappings = json.loads(
                c.execute("SELECT mappings FROM field_runs WHERE id=?", (rid,)).fetchone()[0]
            )
            if mappings.get("__combined__", mapping) != mapping:
                raise ValueError("Combined class mapping changed.")
            mappings["__combined__"] = mapping
            c.execute("UPDATE field_runs SET mappings=? WHERE id=?", (json.dumps(mappings), rid))

    @staticmethod
    def _close_window(c: sqlite3.Connection, rid: str, now: float) -> None:
        c.execute(
            """UPDATE field_log_windows SET closed=?,
               last_slot=(SELECT tick FROM field_runs WHERE id=?)
               WHERE run=? AND closed IS NULL""",
            (now, rid, rid),
        )

    def logging(self, rid: str, enabled: bool, now: float | None = None) -> None:
        run = self.get_run(rid)
        if run["config"].get("schedule_version") == 2:
            self._advance(run, enabled=enabled)
            return
        if now is None:
            now = self.clock.sample().utc
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            if (
                c.execute("SELECT status FROM field_runs WHERE id=?", (rid,)).fetchone()[0]
                != "running"
            ):
                raise ValueError("Session has ended.")
            opened = c.execute(
                "SELECT 1 FROM field_log_windows WHERE run=? AND closed IS NULL", (rid,)
            ).fetchone()
            if bool(opened) == enabled:
                return
            interval = run["config"]["logging_seconds"]
            if enabled:
                current = int((now - run["started"]) / interval) if interval else 0
                c.execute("UPDATE field_runs SET tick=MAX(tick,?) WHERE id=?", (current, rid))
                c.execute(
                    """INSERT INTO field_log_windows(run,opened,first_slot)
                       SELECT id,?,tick+1 FROM field_runs WHERE id=?""",
                    (now, rid),
                )
            else:
                self._tick(c, run, now)
                self._close_window(c, rid, now)
            c.execute("DELETE FROM field_frames WHERE run=?", (rid,))

    def tick(self, rid: str, now: float | None = None) -> None:
        run = self.get_run(rid)
        if run["config"].get("schedule_version") == 2:
            self._advance(run)
            return
        if now is None:
            now = self.clock.sample().utc
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            self._tick(c, run, now)

    def camera_state(self, run: Record, camera: str, state: str, detail: str | None = None) -> None:
        if run["config"].get("schedule_version") == 2:
            with self.connection() as c:
                c.execute("BEGIN IMMEDIATE")
                stamp = self.clock.sample()
                timing.clock_sample(c, run, stamp)
                timing.event(c, run, stamp, state, camera, detail)

    def request_stop(
        self, run: Record, *, close_admission: Callable[[], None] | None = None
    ) -> None:
        """Freeze the acquisition horizon before waiting for encoders or the final workbook."""
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            # First secure the write transaction. Only signal producer events here.
            # Draining queues and joining happens after the boundary commits.
            if close_admission is not None:
                close_admission()
            if timing.stop_boundary(c, run["id"]) is None:
                stamp = self.clock.sample()
                timing.clock_sample(c, run, stamp, force=True)
                timing.event(c, run, stamp, "acquisition_stopped")

    def seal(self, run: Record) -> None:
        self._advance(run, seal=True)

    def _advance(
        self,
        run: Record,
        *,
        enabled: bool | None = None,
        status: str | None = None,
        seal: bool = False,
    ) -> None:
        rid = run["id"]
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            if not c.execute(
                "SELECT 1 FROM field_runs WHERE id=? AND status='running'", (rid,)
            ).fetchone():
                return
            cutoff = timing.stop_boundary(c, rid)
            if cutoff and not seal and not status:
                return
            if status == "interrupted" or (status and cutoff):
                # Never interpret a new boot's uptime or post-crash downtime as acquisition.
                stamp = timing.recovery_stamp(c, run, interrupted=status == "interrupted")
            else:
                stamp = self.clock.sample()
            closing = status is not None or enabled is False or seal
            elapsed = timing.clock_sample(c, run, stamp, force=True)
            probes = self.probes.get(rid) or timing.FrameDiagnostics()
            with probes.flush(c, run, stamp):
                opened = c.execute(
                    "SELECT 1 FROM field_log_windows WHERE run=? AND closed IS NULL", (rid,)
                ).fetchone()
                timing.finalize(
                    c, run, elapsed, closing=closing, horizon=cutoff[0] if cutoff else None
                )
                if closing:
                    self._close_window(c, rid, cutoff[1] if cutoff else stamp.utc)
                    c.execute(
                        "UPDATE field_timed_frames SET counts=NULL, eligibility='partial_interval' "
                        "WHERE run=? AND counts IS NOT NULL",
                        (rid,),
                    )
                if status:
                    timing.event(c, run, stamp, status)
                    c.execute(
                        "UPDATE field_runs SET status=?,ended=? WHERE id=?",
                        (status, cutoff[1] if cutoff else stamp.utc, rid),
                    )
                elif enabled is not None and enabled != bool(opened):
                    if enabled:
                        current = timing.due_slots(elapsed, run["config"]["logging_seconds"])
                        c.execute(
                            "UPDATE field_runs SET tick=MAX(tick,?) WHERE id=?", (current, rid)
                        )
                        c.execute(
                            """INSERT INTO field_log_windows(run,opened,first_slot)
                               SELECT id,?,tick+1 FROM field_runs WHERE id=?""",
                            (stamp.utc, rid),
                        )
                    timing.event(c, run, stamp, "recording" if enabled else "recording_paused")
                c.commit()

    def _tick(self, c: sqlite3.Connection, run: Record, now: float) -> None:
        interval = run["config"]["logging_seconds"]
        rid = run["id"]
        if not interval:
            return
        if (
            run["config"].get("schedule_version")
            and not c.execute(
                "SELECT 1 FROM field_log_windows WHERE run=? AND closed IS NULL", (rid,)
            ).fetchone()
        ):
            return
        due = int((now - run["started"]) / interval)
        last = c.execute("SELECT tick FROM field_runs WHERE id=?", (rid,)).fetchone()[0]
        for n in range(last + 1, min(due, last + 3600) + 1):
            ts = run["started"] + n * interval
            for camera in run["mappings"]:
                row = c.execute(
                    """
                    SELECT frame, counts FROM field_frames f WHERE run=? AND camera=? AND ts
                    BETWEEN ? AND ?
                    AND NOT EXISTS (SELECT 1 FROM field_observations o WHERE o.run=f.run
                    AND o.camera=f.camera AND o.frame=f.frame)
                    ORDER BY ts DESC, frame DESC LIMIT 1
                    """,
                    (rid, camera, ts - run["config"]["freshness_seconds"], ts),
                ).fetchone()
                c.execute(
                    """
                    INSERT OR IGNORE INTO field_observations(run, camera, slot, ts, frame,
                    counts) VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (rid, camera, str(n), ts, row[0] if row else None, row[1] if row else None),
                )
                c.execute(
                    "DELETE FROM field_frames WHERE run=? AND camera=? AND ts<=?",
                    (rid, camera, ts),
                )
        if due > last:
            c.execute("UPDATE field_runs SET tick=? WHERE id=?", (min(due, last + 3600), rid))

    def observations(self, rid: str, limit: int | None = None) -> list[Record]:
        with self.connection() as c:
            rows = c.execute(
                "SELECT * FROM field_observations WHERE run=? ORDER BY id "
                + ("LIMIT ?" if limit else ""),
                (rid, limit) if limit else (rid,),
            ).fetchall()
        return [
            dict(row) | {"counts": json.loads(row["counts"]) if row["counts"] else None}
            for row in rows
        ]

    def sync_status(self, rid: str) -> Record:
        with self.connection() as c:
            r = c.execute("SELECT synced,sync_error FROM field_runs WHERE id=?", (rid,)).fetchone()
            if r is None:
                raise KeyError(rid)
            pending = c.execute(
                "SELECT COUNT(*) FROM field_observations WHERE run=? AND id>?", (rid, r[0])
            ).fetchone()[0]
            books = [
                v[0]
                for v in c.execute("SELECT path FROM field_parts WHERE run=? ORDER BY part", (rid,))
            ]
        return {"pending": pending, "workbooks": books, "error": r[1]}

    def sync(self, rid: str) -> Record:
        with self._sync_lock:
            run = self.get_run(rid)
            try:
                self._write(run)
            except (OSError, ValueError, EOFError) as exc:
                with self.connection() as c:
                    c.execute("UPDATE field_runs SET sync_error=? WHERE id=?", (str(exc), rid))
            return self.sync_status(rid)

    def _write(self, run: Record) -> None:
        if not run["mappings"]:
            return
        rid = run["id"]
        if not self.sync_status(rid)["pending"] and self.sync_status(rid)["workbooks"]:
            return
        names = sheet_names(run["config"]["cameras"]) | {"__combined__": "Combined"}
        path = Path(run["workbook"])
        expected = run["config"].get("volume_devices", {}).get("excel_dir")
        if expected is not None and path.parent.stat().st_dev != expected:
            raise ValueError("Selected workbook volume changed. Choose a recovery directory.")
        destination(path.parent, run["config"]["free_space_mb"])
        with self.connection() as c:
            end = c.execute(
                "SELECT COALESCE(MAX(id),0) FROM field_observations WHERE run=?", (rid,)
            ).fetchone()[0]
            rows = c.execute(
                """
                SELECT camera, COUNT(*) FROM field_observations WHERE run=? AND id<=? GROUP BY
                camera
                """,
                (rid, end),
            ).fetchall()
            row_counts = dict(rows)
            maximum = max(row_counts.values(), default=0)
            parts = []
            for part in range(max(1, math.ceil(maximum / self.rows_per_sheet))):
                output = path if part == 0 else path.with_stem(f"{path.stem}_{part + 1:03d}")
                single_time = run["config"].get("workbook_schema") == "utc-timestamp-v1"
                sheets = []
                offset = part * self.rows_per_sheet
                for camera, classes in run["mappings"].items():
                    order = "id" if run["config"].get("schedule_version") == 2 else "ts,id"
                    records = c.execute(
                        f"""
                        SELECT ts, counts FROM field_observations WHERE run=? AND camera=? AND
                        id<=? ORDER BY {order} LIMIT ? OFFSET ?
                        """,
                        (rid, camera, end, self.rows_per_sheet, offset),
                    )
                    size = max(0, min(self.rows_per_sheet, row_counts.get(camera, 0) - offset))
                    sheets.append(FieldSheet(names[camera], classes, size, records))
                # A crash can leave a partial ZIP. Preserve it for diagnosis and retry from SQLite.
                stage = path.parent / f".reefvision-{rid}-{part}.partial"
                if stage.exists() or stage.is_symlink():
                    stage.rename(stage.with_suffix(f".{uuid.uuid4().hex}.interrupted"))
                fd = os.open(stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                temp = str(stage)
                reservation = stage.with_suffix(".reserved")
                try:
                    if run["config"].get("schedule_version") == 2:
                        save_workbook(
                            temp,
                            rid,
                            sheets,
                            single_time,
                            description=json.dumps(run["config"]["timing_policy"]),
                        )
                    else:
                        save_workbook(temp, rid, sheets, single_time)
                    with open(temp, "r+b") as f:
                        os.fsync(f.fileno())
                    if output.is_symlink() or reservation.is_symlink():
                        raise ValueError("Workbook paths must be regular files.")
                    # Two names for the same empty inode prove this session reserved the name.
                    # An unrelated empty workbook is never treated as an interrupted export.
                    owned = (
                        reservation.exists()
                        and output.exists()
                        and reservation.samefile(output)
                        and output.stat().st_size == 0
                    )
                    if output.exists() and not owned:
                        from zipfile import BadZipFile

                        try:
                            old = load_workbook(output, read_only=True)
                        except (BadZipFile, KeyError) as exc:
                            raise ValueError(
                                "Selected workbook was replaced or damaged. Recover it explicitly."
                            ) from exc
                        try:
                            if old.properties.identifier != rid:
                                raise ValueError(
                                    "Workbook belongs to another session. "
                                    "Choose a recovery destination."
                                )
                        finally:
                            old.close()
                        os.replace(temp, output)
                    else:
                        if not owned:
                            if reservation.exists():
                                reservation.rename(
                                    stage.with_suffix(f".{uuid.uuid4().hex}.interrupted")
                                )
                            with reservation.open("xb"):
                                pass
                            try:
                                os.link(reservation, output)
                            except FileExistsError:
                                raise
                            except OSError:
                                if os.name != "nt":
                                    raise
                                # Windows rename is exclusive even without hard links.
                                stage.rename(output)
                                parts.append((rid, part, str(output)))
                                continue
                        try:
                            os.replace(temp, output)
                        except Exception:
                            if (
                                output.exists()
                                and reservation.samefile(output)
                                and output.stat().st_size == 0
                            ):
                                output.unlink()
                            raise
                    parts.append((rid, part, str(output)))
                finally:
                    Path(temp).unlink(missing_ok=True)
                    if (
                        reservation.is_file()
                        and not reservation.is_symlink()
                        and reservation.stat().st_size == 0
                    ):
                        reservation.unlink(missing_ok=True)
            c.executemany("INSERT OR REPLACE INTO field_parts VALUES(?,?,?)", parts)
            c.execute("UPDATE field_runs SET synced=?,sync_error=NULL WHERE id=?", (end, rid))
