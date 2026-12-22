"""Field schedule v2. Durations are station-monotonic seconds. UTC is a measurement."""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

Record = dict[str, Any]
STEP_S = 0.025
CORRECTION_S = 0.00025
EPS = 1e-9

# Additive migration. Legacy sessions keep their original schedule, order and stored rows.
SCHEMA = """
CREATE TABLE IF NOT EXISTS field_clock_samples(
    id INTEGER PRIMARY KEY, run TEXT NOT NULL, elapsed_s REAL NOT NULL, utc REAL NOT NULL,
    local_offset_s INTEGER NOT NULL, prior_s REAL, prior_utc REAL, delta_s REAL,
    kind TEXT NOT NULL, zone_change INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS clock_history ON field_clock_samples(run,elapsed_s,id);
CREATE INDEX IF NOT EXISTS clock_events ON field_clock_samples(run,kind)
    WHERE kind NOT IN ('anchor','sample') OR zone_change=1;
CREATE TABLE IF NOT EXISTS field_timing_events(
    id INTEGER PRIMARY KEY, run TEXT NOT NULL, camera TEXT NOT NULL, elapsed_s REAL NOT NULL,
    utc REAL NOT NULL, state TEXT NOT NULL, detail TEXT);
CREATE INDEX IF NOT EXISTS timing_history ON field_timing_events(run,camera,elapsed_s,id);
CREATE TABLE IF NOT EXISTS field_timed_frames(
    run TEXT NOT NULL, camera TEXT NOT NULL, frame TEXT NOT NULL, slot INTEGER,
    captured_utc REAL NOT NULL, capture_elapsed_s REAL NOT NULL, published_s REAL NOT NULL,
    published_utc REAL NOT NULL, inference_start_s REAL, inference_end_s REAL, queue_ms REAL,
    provider TEXT, compute_wait_ms REAL, db_wait_ms REAL, outcome TEXT NOT NULL,
    eligibility TEXT NOT NULL, counts TEXT, PRIMARY KEY(run,camera,frame)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS timed_frame_slots ON field_timed_frames(run,camera,slot);
CREATE INDEX IF NOT EXISTS late_frames ON field_timed_frames(run) WHERE eligibility='late';
CREATE INDEX IF NOT EXISTS pending_counts ON field_timed_frames(run) WHERE counts IS NOT NULL;
CREATE TABLE IF NOT EXISTS field_observation_timing(
    observation_id INTEGER PRIMARY KEY REFERENCES field_observations(id), elapsed_s REAL NOT NULL,
    status TEXT NOT NULL, captured_utc REAL, capture_elapsed_s REAL, published_s REAL,
    finalized_s REAL NOT NULL, camera_skew_ms REAL, clock_uncertain INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS field_obs_sequence ON field_observations(run,camera,id);
CREATE TABLE IF NOT EXISTS field_frame_diagnostics(
    run TEXT NOT NULL, camera TEXT NOT NULL, frame TEXT NOT NULL, captured_utc REAL,
    capture_elapsed_s REAL, disposition TEXT, capture_output_ms REAL,
    prediction_db_ms REAL, annotation_output_ms REAL, PRIMARY KEY(run,camera,frame)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS capture_sequence
    ON field_frame_diagnostics(run,camera,capture_elapsed_s);
CREATE TABLE IF NOT EXISTS field_delay_events(
    run TEXT NOT NULL, camera TEXT NOT NULL, frame TEXT NOT NULL, phase TEXT NOT NULL,
    capture_elapsed_s REAL, flushed_s REAL NOT NULL, detail TEXT NOT NULL,
    PRIMARY KEY(run,camera,frame,phase)) WITHOUT ROWID;
-- A read-only explanation at query time. Late evidence can arrive after the
-- scientific row is frozen. Never update a past count or infer a camera fault.
CREATE VIEW IF NOT EXISTS field_gap_evidence AS
WITH missing AS (
    SELECT o.id AS observation_id,o.run,o.camera,o.slot,t.status,t.elapsed_s,t.finalized_s,
           t.elapsed_s-json_extract(r.config,'$.logging_seconds') AS prior_s
    FROM field_observations o JOIN field_observation_timing t ON t.observation_id=o.id
    JOIN field_runs r ON r.id=o.run
    WHERE o.counts IS NULL AND json_extract(r.config,'$.logging_seconds')>0
), inputs AS (
    SELECT m.observation_id, count(f.frame) AS captured,
           SUM(f.disposition='queue_dropped') AS dropped,
           SUM(f.disposition='scheduled_skip') AS skipped,
           SUM(f.disposition='inference_off') AS disabled,
           SUM(f.disposition='queued') AS queued
    FROM missing m LEFT JOIN field_frame_diagnostics f ON f.run=m.run AND f.camera=m.camera
        AND f.capture_elapsed_s>CASE WHEN m.slot='1' THEN -1e-9 ELSE m.prior_s+1e-9 END
        AND f.capture_elapsed_s<=m.elapsed_s+1e-9
    GROUP BY m.observation_id
), published AS (
    SELECT m.observation_id,count(p.frame) AS publications,
           SUM(p.eligibility='late') AS late,
           SUM(p.eligibility='expired') AS expired,
           SUM(p.eligibility='unavailable') AS unavailable
    FROM missing m LEFT JOIN field_timed_frames p ON p.run=m.run AND p.camera=m.camera
        AND p.slot=CAST(m.slot AS INTEGER) AND p.eligibility<>'partial_interval'
    GROUP BY m.observation_id
)
SELECT m.*,i.captured,coalesce(i.dropped,0) AS dropped,p.publications,
       CASE WHEN p.late=p.publications THEN 'late_publication'
            WHEN p.expired=p.publications THEN 'expired_capture'
            WHEN p.unavailable=p.publications THEN 'inference_unavailable'
            WHEN p.publications>0 THEN 'multiple_outcomes'
            WHEN m.camera='__combined__' THEN 'no_eligible_pair'
            WHEN i.dropped=i.captured THEN 'queue_dropped'
            WHEN i.skipped=i.captured THEN 'scheduled_skip'
            WHEN i.disabled=i.captured THEN 'inference_off'
            WHEN i.queued=i.captured THEN 'queued_without_publication'
            WHEN i.captured>0 THEN 'mixed_capture_dispositions'
            WHEN m.status='inference_unavailable' THEN 'inference_unavailable'
            ELSE 'no_capture_record' END AS reason
FROM missing m JOIN inputs i USING(observation_id) JOIN published p USING(observation_id);
"""


@dataclass(frozen=True)
class Stamp:
    mono: float
    utc: float
    offset: int = 0


class Clock(Protocol):
    def sample(self) -> Stamp: ...
    def monotonic(self) -> float: ...


if sys.platform == "win32":
    import ctypes

    _precise_time = ctypes.WinDLL("kernel32").GetSystemTimePreciseAsFileTime
    _precise_time.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    _precise_time.restype = None

    def _utc() -> float:
        # FILETIME ticks are 100 ns from 1601. Subtract the epoch before converting.
        ticks = ctypes.c_uint64()
        _precise_time(ctypes.byref(ticks))
        return (ticks.value - 116444736000000000) / 10_000_000

else:

    def _utc() -> float:
        return time.time()


class SystemClock:
    def monotonic(self) -> float:
        # On Python 3.11/3.12 Windows, monotonic() can be a 15.625 ms tick clock.
        # perf_counter() is monotonic and uses the performance counter.
        return time.perf_counter()

    def sample(self) -> Stamp:
        # Bracket the UTC read so a process preemption isn't mistaken for a UTC step.
        for _ in range(3):
            left = self.monotonic()
            utc = _utc()
            right = self.monotonic()
            if right - left < CORRECTION_S / 4:
                break
        zone = datetime.fromtimestamp(utc, UTC).astimezone().utcoffset()
        return Stamp((left + right) / 2, utc, int(zone.total_seconds()) if zone else 0)


def policy(config: Record, clock: Clock) -> Record:
    return {
        "schema": "reefvision-edge-timing/2",
        "monotonic_clock": (
            time.get_clock_info("perf_counter").implementation
            if isinstance(clock, SystemClock)
            else "injected"
        ),
        "wall_clock": (
            (
                "GetSystemTimePreciseAsFileTime()"
                if sys.platform == "win32"
                else time.get_clock_info("time").implementation
            )
            if isinstance(clock, SystemClock)
            else "injected"
        ),
        "interval_s": config["logging_seconds"],
        "freshness_s": config["freshness_seconds"],
        "delay_s": config["finalization_delay_seconds"],
        "clock_step_s": STEP_S,
        "clock_correction_s": CORRECTION_S,
        "utc": "Unix seconds. Project the last sampled UTC offset at or before the boundary.",
        "eligibility": (
            "Latest successful publication by capture time within (previous, boundary], "
            "including session origin. Age at boundary <= freshness. Publication deadline "
            "is boundary + delay. Pause and stop finalize immediately. Never reuse a frame."
            if config["logging_seconds"]
            else "One row per published result while recording."
        ),
        "publication": "Station monotonic time at admission to the SQLite write transaction.",
        "camera_skew": "Range of selected single-camera station capture times, not exposure sync.",
        "recording_paused": "Exclude boundaries during intentional pauses. See timing events.",
        "blank": "Unavailable or ineligible measurement. Only a valid numeric zero means zero.",
    }


def relative(run: Record, stamp: Stamp) -> float:
    return stamp.mono - float(run["config"]["monotonic_start_s"])


def clock_sample(c: sqlite3.Connection, run: Record, stamp: Stamp, *, force: bool = False) -> float:
    rid = run["id"]
    elapsed = relative(run, stamp)
    last = c.execute(
        "SELECT elapsed_s,utc,local_offset_s FROM field_clock_samples "
        "WHERE run=? ORDER BY elapsed_s DESC,id DESC LIMIT 1",
        (rid,),
    ).fetchone()
    prior_s = prior_utc = delta = None
    kind, zone_change = "anchor", False
    if last is not None:
        prior_s, prior_utc, zone = last
        if elapsed < prior_s:
            raise ValueError("Station monotonic time reversed. Recover as an interrupted run.")
        delta = (stamp.utc - prior_utc) - (elapsed - prior_s)
        zone_change = zone != stamp.offset
        if abs(delta) >= STEP_S:
            kind = "jump"
        elif abs(delta) >= CORRECTION_S:
            kind = "adjustment"
        elif zone_change or force or elapsed - prior_s >= 0.25:
            kind = "sample"
        else:
            return elapsed
    c.execute(
        """INSERT INTO field_clock_samples(run,elapsed_s,utc,local_offset_s,prior_s,prior_utc,
           delta_s,kind,zone_change) VALUES(?,?,?,?,?,?,?,?,?)""",
        (rid, elapsed, stamp.utc, stamp.offset, prior_s, prior_utc, delta, kind, zone_change),
    )
    return elapsed


def event(
    c: sqlite3.Connection,
    run: Record,
    stamp: Stamp,
    state: str,
    camera: str = "",
    detail: str | None = None,
) -> None:
    c.execute(
        """INSERT INTO field_timing_events(run,camera,elapsed_s,utc,state,detail)
           VALUES(?,?,?,?,?,?)""",
        (run["id"], camera, relative(run, stamp), stamp.utc, state, detail),
    )


def recovery_stamp(c: sqlite3.Connection, run: Record, *, interrupted: bool = True) -> Stamp:
    """Resume only through the last committed clock sample or publication."""
    rid = run["id"]
    elapsed, utc, offset = c.execute(
        "SELECT elapsed_s,utc,local_offset_s FROM field_clock_samples WHERE run=? "
        "ORDER BY elapsed_s DESC,id DESC LIMIT 1",
        (rid,),
    ).fetchone()
    last = (
        interrupted
        and c.execute(
            "SELECT published_s,published_utc FROM field_timed_frames WHERE run=? "
            "ORDER BY published_s DESC LIMIT 1",
            (rid,),
        ).fetchone()
    )
    if last and last[0] > elapsed:
        elapsed, utc = last
    return Stamp(run["config"]["monotonic_start_s"] + elapsed, utc, offset)


def stop_boundary(c: sqlite3.Connection, rid: str) -> sqlite3.Row | None:
    boundary: sqlite3.Row | None = c.execute(
        """SELECT elapsed_s,utc FROM field_timing_events WHERE run=? AND camera=''
           AND state='acquisition_stopped' ORDER BY elapsed_s,id LIMIT 1""",
        (rid,),
    ).fetchone()
    return boundary


def utc_at(c: sqlite3.Connection, rid: str, elapsed: float) -> tuple[float, bool]:
    anchor, utc = c.execute(
        "SELECT elapsed_s,utc FROM field_clock_samples WHERE run=? AND elapsed_s<=? "
        "ORDER BY elapsed_s DESC,id DESC LIMIT 1",
        (rid, elapsed),
    ).fetchone()
    uncertain = (
        anchor < elapsed
        and c.execute(
            "SELECT kind FROM field_clock_samples WHERE run=? AND elapsed_s>? "
            "ORDER BY elapsed_s,id LIMIT 1",
            (rid, elapsed),
        ).fetchone()
    )
    return float(utc + (elapsed - anchor)), bool(uncertain and uncertain[0] == "jump")


def due_slots(elapsed: float, interval: float) -> int:
    return max(0, math.floor((elapsed + EPS) / interval)) if interval else 0


def capture_slot(elapsed: float, interval: float) -> int:
    return max(1, math.ceil((elapsed - EPS) / interval))


def _outcome(counts: str | None) -> str:
    if counts is None:
        return "inference_unavailable"
    return "valid_nonzero" if any(json.loads(counts)) else "valid_zero"


def publish(
    c: sqlite3.Connection,
    run: Record,
    camera: str,
    frame: str,
    utc: float,
    counts: str | None,
    packet: Record,
    stamp: Stamp,
    db_wait_ms: float,
) -> bool:
    """The transaction owns the write lock before sampling publication time."""
    rid, config = run["id"], run["config"]
    live = c.execute(
        """SELECT tick FROM field_runs WHERE id=? AND status='running'""", (rid,)
    ).fetchone()
    if not live:
        return False
    elapsed = clock_sample(c, run, stamp)
    origin = config["monotonic_start_s"]
    capture = packet.get("captured_monotonic", stamp.mono) - origin
    if not math.isfinite(capture) or capture > elapsed + EPS:
        raise ValueError("Capture time is outside the current station clock.")
    interval = config["logging_seconds"]
    mapped = camera in run["mappings"]
    slot = capture_slot(capture, interval) if interval and mapped else None
    mode, opened = c.execute(
        "SELECT state,elapsed_s FROM field_timing_events WHERE run=? AND camera='' "
        "AND state IN ('recording','recording_paused') ORDER BY elapsed_s DESC,id DESC LIMIT 1",
        (rid,),
    ).fetchone()
    stopped = stop_boundary(c, rid)
    if mode == "recording_paused" or capture < opened:
        return False
    # The stop and publication timestamps are sampled under the same SQLite
    # writer lock. A capture already in inference cannot extend that horizon.
    if stopped is not None and (capture > stopped[0] or elapsed > stopped[0]):
        return False
    eligibility = "eligible"
    if slot is not None:
        end = slot * interval
        if slot <= live[0] or elapsed > end + config["finalization_delay_seconds"] + EPS:
            eligibility = "late"
        elif end - capture > config["freshness_seconds"] + EPS:
            eligibility = "expired"
    outcome = str(packet.get("status", "ok" if counts is not None else "unavailable"))
    if outcome != "ok":
        counts = None
    if not mapped:
        eligibility = "not_scheduled"
    elif counts is None and eligibility != "late":
        eligibility = "unavailable"
    inserted = c.execute(
        """INSERT INTO field_timed_frames(run,camera,frame,slot,captured_utc,capture_elapsed_s,
           published_s,published_utc,inference_start_s,inference_end_s,queue_ms,provider,
           compute_wait_ms,db_wait_ms,outcome,eligibility,counts)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run,camera,frame) DO NOTHING""",
        (
            rid,
            camera,
            frame,
            slot,
            utc,
            capture,
            elapsed,
            stamp.utc,
            packet.get("inference_start_s"),
            packet.get("inference_end_s"),
            packet.get("queue_ms"),
            packet.get("provider"),
            packet.get("compute_wait_ms"),
            db_wait_ms,
            outcome,
            eligibility,
            counts if interval and eligibility == "eligible" else None,
        ),
    ).rowcount
    if not inserted:
        return False
    packet.update(published_s=elapsed, published_utc=stamp.utc, eligibility=eligibility)
    if not interval and mapped:
        _observation(
            c,
            rid,
            camera,
            frame,
            utc,
            frame,
            counts,
            capture,
            _outcome(counts),
            utc,
            capture,
            elapsed,
            elapsed,
            None,
            False,
        )
    return True


def _observation(
    c: sqlite3.Connection,
    rid: str,
    camera: str,
    slot: str,
    utc: float,
    frame: str | None,
    counts: str | None,
    elapsed: float,
    status: str,
    captured: float | None,
    capture: float | None,
    published: float | None,
    finalized: float,
    skew: float | None,
    uncertain: bool,
) -> None:
    key = c.execute(
        """INSERT INTO field_observations(run,camera,slot,ts,frame,counts)
           VALUES(?,?,?,?,?,?)""",
        (rid, camera, slot, utc, frame, counts),
    ).lastrowid
    c.execute(
        """INSERT INTO field_observation_timing(observation_id,elapsed_s,status,captured_utc,
           capture_elapsed_s,published_s,finalized_s,camera_skew_ms,clock_uncertain)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        (key, elapsed, status, captured, capture, published, finalized, skew, uncertain),
    )


def _missing(c: sqlite3.Connection, run: Record, camera: str, boundary: float) -> str:
    if camera == "__combined__":
        return "no_eligible_prediction"
    row = c.execute(
        """SELECT state FROM field_timing_events WHERE run=? AND camera=? AND elapsed_s<=?
           AND state NOT IN ('recording_error','inference_stopped')
           ORDER BY elapsed_s DESC,id DESC LIMIT 1""",
        (run["id"], camera, boundary),
    ).fetchone()
    if row and row[0] in {
        "reconnecting",
        "disconnected",
        "error",
        "failed",
        "stopped",
        "completed",
    }:
        return "camera_unavailable"
    if c.execute(
        """SELECT 1 FROM field_timing_events WHERE run=? AND camera=? AND elapsed_s<=?
           AND state='inference_stopped' LIMIT 1""",
        (run["id"], camera, boundary),
    ).fetchone():
        return "inference_unavailable"
    # A delayed encoder can defer the diagnostic record. Only an explicit
    # state transition above establishes camera unavailability.
    return "no_eligible_prediction"


def finalize(
    c: sqlite3.Connection,
    run: Record,
    elapsed: float,
    *,
    closing: bool = False,
    horizon: float | None = None,
) -> None:
    """Finalize closed capture intervals exactly once, independently of UTC and polling cadence."""
    config, rid = run["config"], run["id"]
    interval = config["logging_seconds"]
    if not interval:
        return
    live = c.execute(
        """SELECT tick,mappings FROM field_runs WHERE id=? AND status='running'
           AND EXISTS(SELECT 1 FROM field_log_windows WHERE run=? AND closed IS NULL)""",
        (rid, rid),
    ).fetchone()
    if not live:
        return
    last, mapping = live
    due = due_slots(
        (horizon if horizon is not None else elapsed)
        - (0 if closing else config["finalization_delay_seconds"]),
        interval,
    )
    if due <= last:
        return
    # Limit periodic work in one transaction. Stop/pause must drain the full durable horizon.
    if not closing:
        due = min(due, last + 3600)
    cameras = list(json.loads(mapping))
    for slot in range(last + 1, due + 1):
        end = slot * interval
        utc, uncertain = utc_at(c, rid, end)
        selected = {}
        for camera in cameras:
            # The primary key covers run and camera but would visit every prior
            # frame while holding the write transaction on long recordings.
            row = c.execute(
                """SELECT frame,counts,captured_utc,capture_elapsed_s,published_s,eligibility
                   FROM field_timed_frames INDEXED BY timed_frame_slots
                   WHERE run=? AND camera=? AND slot=?
                   AND eligibility<>'partial_interval'
                   ORDER BY (eligibility='eligible') DESC,capture_elapsed_s DESC,
                   published_s DESC,frame DESC LIMIT 1""",
                (rid, camera, slot),
            ).fetchone()
            if row and row["eligibility"] == "eligible":
                selected[camera] = (_outcome(row["counts"]), row)
            elif row:
                selected[camera] = (
                    "inference_unavailable"
                    if row["eligibility"] == "unavailable"
                    else "prediction_expired",
                    None,
                )
            else:
                selected[camera] = (_missing(c, run, camera, end), None)
        times = [
            r["capture_elapsed_s"]
            for cam, (_, r) in selected.items()
            if r is not None and cam != "__combined__"
        ]
        skew = (max(times) - min(times)) * 1000 if len(times) > 1 else None
        for camera, (status, result) in selected.items():
            _observation(
                c,
                rid,
                camera,
                str(slot),
                utc,
                result["frame"] if result else None,
                result["counts"] if result else None,
                end,
                status,
                result["captured_utc"] if result else None,
                result["capture_elapsed_s"] if result else None,
                result["published_s"] if result else None,
                elapsed,
                skew,
                uncertain,
            )
            # Keep diagnostics, discard transient class payloads per the predictions opt-in.
            c.execute(
                """UPDATE field_timed_frames SET counts=NULL WHERE run=? AND camera=? AND slot=?
                   AND counts IS NOT NULL""",
                (rid, camera, slot),
            )
    c.execute("UPDATE field_runs SET tick=? WHERE id=?", (due, rid))


# A separate bounded slow-path trace complements the existing per-frame table.
_DELAY_FIELDS = (
    "capture_gap_ms",
    "capture_output_ms",
    "queue_ms",
    "compute_wait_ms",
    "prediction_db_ms",
    "annotation_output_ms",
    "callback_ms",
    "track_db_ms",
    "spatial_ms",
    "prediction_write_ms",
    "latency_ms",
    "queue_residence_ms",
)


def _delay(packet: Record) -> Record | None:
    dropped = packet.get("disposition") == "queue_dropped"
    if not dropped and not any((packet.get(k) or 0) >= 100 for k in _DELAY_FIELDS):
        return None
    keys = (
        *_DELAY_FIELDS,
        "inference_start_s",
        "inference_end_s",
        "published_s",
        "queue_depth",
        "queue_dropped_s",
        "callback_start_s",
        "callback_end_s",
        "enqueued_mono",
    )
    return {k: packet[k] for k in keys if packet.get(k) is not None}


class FrameDiagnostics:
    """Metadata only. Capture threads never wait for SQLite to write profiling data."""

    def __init__(self, capacity: int = 32768, *, delay_limit: int = 4096) -> None:
        self.delay_limit = delay_limit
        self.delay_count = 0
        self.delay_saturated = False
        self.lock = threading.Lock()
        self.rows: deque[tuple[Any, ...]] = deque(maxlen=capacity)
        self.lost = 0

    def record(self, camera: str, packet: Record) -> None:
        with self.lock:
            if len(self.rows) == self.rows.maxlen:
                self.lost += 1
            self.rows.append(
                (
                    camera,
                    str(packet["frame_id"]),
                    packet.get("captured_at"),
                    packet.get("capture_elapsed_s"),
                    packet.get("disposition"),
                    packet.get("capture_output_ms"),
                    packet.get("prediction_db_ms"),
                    packet.get("annotation_output_ms"),
                    _delay(packet) if not self.delay_saturated else None,
                )
            )

    @contextmanager
    def flush(self, c: sqlite3.Connection, run: Record, stamp: Stamp) -> Iterator[None]:
        with self.lock:
            batch, self.rows = self.rows, deque(maxlen=self.rows.maxlen)
            lost, self.lost = self.lost, 0
        saturated_before = self.delay_saturated
        try:
            if lost:
                event(c, run, stamp, "diagnostics_overflow", detail=str(lost))
            if batch:
                c.executemany(
                    """INSERT INTO field_frame_diagnostics VALUES(?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(run,camera,frame) DO UPDATE SET
                       disposition=CASE WHEN disposition='queue_dropped' THEN disposition
                                     ELSE COALESCE(excluded.disposition,disposition) END,
                       capture_output_ms=COALESCE(excluded.capture_output_ms,capture_output_ms),
                       prediction_db_ms=COALESCE(excluded.prediction_db_ms,prediction_db_ms),
                       annotation_output_ms=COALESCE(excluded.annotation_output_ms,annotation_output_ms)
                    """,
                    ((run["id"], *item[:8]) for item in batch),
                )
            delays: list[tuple[Any, ...]] = []
            for item in batch:
                slow = item[8]
                if slow is None:
                    continue
                if self.delay_count + len(delays) >= self.delay_limit:
                    if not self.delay_saturated:
                        event(c, run, stamp, "delay_trace_limit", detail=str(self.delay_limit))
                        self.delay_saturated = True
                    break
                fields = dict(slow)
                if "enqueued_mono" in fields:
                    fields["enqueued_s"] = (
                        fields.pop("enqueued_mono") - run["config"]["monotonic_start_s"]
                    )
                phase = (
                    "drop" if item[4] == "queue_dropped" else "capture" if item[4] else "inference"
                )
                delays.append(
                    (
                        run["id"],
                        item[0],
                        item[1],
                        phase,
                        item[3],
                        relative(run, stamp),
                        json.dumps(fields),
                    )
                )
            if delays:
                c.executemany(
                    "INSERT OR IGNORE INTO field_delay_events VALUES(?,?,?,?,?,?,?)", delays
                )
            yield
            self.delay_count += len(delays)
        except BaseException:
            self.delay_saturated = saturated_before
            with self.lock:
                self.lost += lost + max(0, len(self.rows) + len(batch) - (self.rows.maxlen or 0))
                batch.extend(self.rows)
                self.rows = batch
            raise
