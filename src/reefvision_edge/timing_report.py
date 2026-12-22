"""Read-only timing summaries, detailed scientific export and integrity checks."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from typing import Any

from .field_timing import EPS, capture_slot, due_slots, stop_boundary, utc_at

Record = dict[str, Any]


def summary(c: sqlite3.Connection, run: Record) -> Record:
    """Only indexed counts of exceptional events on the live polling path."""
    config, rid = run["config"], run["id"]
    if config.get("schedule_version") != 2:
        return {"schedule_version": config.get("schedule_version", 0)}
    last = (
        stop_boundary(c, rid)
        or c.execute(
            "SELECT elapsed_s FROM field_clock_samples "
            "WHERE run=? ORDER BY elapsed_s DESC,id DESC LIMIT 1",
            (rid,),
        ).fetchone()
    )
    jumps, adjustments, zones = c.execute(
        """SELECT COUNT(*) FILTER(WHERE kind='jump'), COUNT(*) FILTER(WHERE kind='adjustment'),
           COUNT(*) FILTER(WHERE zone_change=1) FROM field_clock_samples WHERE run=?
           AND (kind NOT IN ('anchor','sample') OR zone_change=1)""",
        (rid,),
    ).fetchone()
    pauses, lost = c.execute(
        """SELECT COUNT(*) FILTER(WHERE state='recording_paused'),
           COALESCE(SUM(CAST(detail AS INTEGER)) FILTER(WHERE state='diagnostics_overflow'),0)
           FROM field_timing_events WHERE run=? AND camera=''""",
        (rid,),
    ).fetchone()
    late = c.execute(
        "SELECT COUNT(*) FROM field_timed_frames WHERE run=? AND eligibility='late'", (rid,)
    ).fetchone()[0]
    return dict(
        schedule_version=2,
        policy=config["timing_policy"],
        elapsed_s=last[0] if last else None,
        clock_jumps=jumps,
        clock_adjustments=adjustments,
        timezone_changes=zones,
        paused_intervals=pauses,
        late_predictions=late,
        diagnostics_lost=lost,
    )


def records(c: sqlite3.Connection, run: Record, frames: bool) -> Iterator[Record]:
    rid = run["id"]
    timed = run["config"].get("schedule_version") == 2
    yield {
        "record": "session",
        "schema": "reefvision-edge-timing-export/1",
        "run": rid,
        "started_utc": run["started"],
        "ended_utc": run["ended"],
        "classes": run["mappings"],
        **summary(c, run),
    }
    if timed:
        for row in c.execute(
            """SELECT * FROM field_clock_samples WHERE run=? ORDER BY elapsed_s,id""", (rid,)
        ):
            yield {"record": "clock", **dict(row)}
        for row in c.execute("SELECT * FROM field_timing_events WHERE run=? ORDER BY id", (rid,)):
            yield {"record": "event", **dict(row)}
    query = (
        """SELECT o.*,t.* FROM field_observations o LEFT JOIN field_observation_timing t
           ON o.id=t.observation_id WHERE o.run=? ORDER BY o.id"""
        if timed
        else "SELECT * FROM field_observations WHERE run=? ORDER BY ts,id"
    )
    for row in c.execute(query, (rid,)):
        yield {
            "record": "observation",
            **dict(row),
            "counts": json.loads(row["counts"]) if row["counts"] else None,
        }
    if frames and timed:
        # Keep capture-only and prediction-only records. The two streams join on
        # (run,camera,frame), including diagnostics preceding a dropped frame.
        for row in c.execute("SELECT * FROM field_frame_diagnostics WHERE run=?", (rid,)):
            yield {"record": "capture", **dict(row)}
        for row in c.execute("SELECT * FROM field_timed_frames WHERE run=?", (rid,)):
            item = dict(row)
            item.pop("counts")
            yield {"record": "prediction", **item}


def audit_timing(c: sqlite3.Connection, run: Record, windows: list[Record]) -> list[str]:
    """Validate independently of wall-clock ordering and the run's cached tick cursor."""
    rid = run["id"]
    cfg = run["config"]
    if cfg.get("schedule_version") != 2:
        return []
    errors = []
    interval = cfg["logging_seconds"]
    if interval:
        first = None
        expected = []
        for event in c.execute(
            "SELECT state,elapsed_s FROM field_timing_events WHERE run=? AND camera='' ORDER BY id",
            (rid,),
        ):
            slot = due_slots(event["elapsed_s"], interval)
            if event["state"] == "recording":
                first = slot + 1
            elif first is not None and event["state"] in (
                "recording_paused",
                "acquisition_stopped",
                run["status"],
            ):
                expected.append((first, slot))
                first = None
        if first is not None or expected != [(w["first_slot"], w["last_slot"]) for w in windows]:
            errors.append("Monotonic recording boundaries disagree with the logging windows.")
    anchor = c.execute(
        "SELECT utc FROM field_clock_samples WHERE run=? AND elapsed_s=0 AND kind='anchor'", (rid,)
    ).fetchone()
    if not anchor or anchor[0] != run["started"]:
        return [*errors, "Missing or inconsistent monotonic clock anchor."]
    if c.execute(
        """SELECT 1 FROM field_clock_samples WHERE run=? AND kind<>'anchor'
           AND (ABS((utc-prior_utc)-(elapsed_s-prior_s)-delta_s)>1e-6 OR
           (ABS(delta_s)>=?)<>(kind='jump')) LIMIT 1""",
        (rid, cfg["timing_policy"]["clock_step_s"]),
    ).fetchone():
        errors.append("Inconsistent UTC clock correction.")
    for row in c.execute(
        """SELECT o.id,o.slot,o.ts,o.counts,o.frame,t.*,f.eligibility,
           f.captured_utc AS actual_utc,f.capture_elapsed_s AS actual_s,
           f.published_s AS admission
           FROM field_observations o LEFT JOIN field_observation_timing t ON o.id=t.observation_id
           LEFT JOIN field_timed_frames f ON f.run=o.run AND f.camera=o.camera AND f.frame=o.frame
           WHERE o.run=? ORDER BY o.id""",
        (rid,),
    ):
        elapsed = row["elapsed_s"]
        if elapsed is None or row["finalized_s"] + EPS < elapsed:
            errors.append(f"Observation {row['id']} has no valid timing record.")
            break
        if interval:
            slot = due_slots(elapsed, interval)
            utc, _ = utc_at(c, rid, elapsed)
            if (
                str(slot) != row["slot"]
                or abs(slot * interval - elapsed) > EPS
                or abs(row["ts"] - utc) > 1e-6
            ):
                errors.append(f"Observation {row['id']} differs from its slot or clock mapping.")
                break
        if row["counts"] is None:
            if row["status"] not in {
                "no_eligible_prediction",
                "camera_unavailable",
                "inference_unavailable",
                "prediction_expired",
            } or (interval and row["frame"] is not None):
                errors.append(f"Observation {row['id']} has an inconsistent missing status.")
                break
        else:
            status = "valid_nonzero" if any(json.loads(row["counts"])) else "valid_zero"
            capture = row["capture_elapsed_s"]
            if (
                row["status"] != status
                or row["eligibility"] != "eligible"
                or capture is None
                or row["actual_s"] != capture
                or row["actual_utc"] != row["captured_utc"]
                or row["admission"] != row["published_s"]
                or row["published_s"] is None
                or row["published_s"] > row["finalized_s"] + EPS
                or (
                    interval
                    and (
                        capture_slot(capture, interval) != int(row["slot"])
                        or elapsed - capture > cfg["freshness_seconds"] + EPS
                        or row["published_s"] > elapsed + cfg["finalization_delay_seconds"] + EPS
                    )
                )
            ):
                errors.append(f"Observation {row['id']} has an inconsistent eligible prediction.")
                break
    return errors
