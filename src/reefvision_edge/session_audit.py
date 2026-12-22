"""Reconcile a stopped field session against its original workbook, videos and clocks."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import cv2
from openpyxl import load_workbook

from .field_journal import sheet_names
from .recording_review import MAX_ROW, _stamp
from .timing_report import audit_timing
from .timing_report import summary as timing_summary

Record = dict[str, Any]


def summary(con: sqlite3.Connection, run: Record) -> Record:
    rid = run["id"]
    config = run["config"]
    scheduled = bool(config["logging_seconds"])
    windows = []
    if config.get("schedule_version"):
        windows = [
            dict(row)
            for row in con.execute(
                "SELECT opened,closed,first_slot,last_slot FROM field_log_windows "
                "WHERE run=? ORDER BY sequence",
                (rid,),
            )
        ]
    cameras = {}
    for camera, classes in run["mappings"].items():
        rows, valid, zero = con.execute(
            """SELECT COUNT(*),COUNT(counts),COALESCE(SUM(
                   counts IS NOT NULL AND NOT EXISTS(SELECT 1 FROM json_each(counts) WHERE value<>0)
               ),0) FROM field_observations WHERE run=? AND camera=?""",
            (rid, camera),
        ).fetchone()
        expected = None
        if config.get("schedule_version") and scheduled and camera != "__combined__":
            expected = sum(
                max(
                    0,
                    (run["tick"] if win["last_slot"] is None else win["last_slot"])
                    - win["first_slot"]
                    + 1,
                )
                for win in windows
            )
        cameras[camera] = {
            "classes": classes,
            "rows": rows,
            "valid": valid,
            "missing": rows - valid,
            "zero": zero,
            "scheduled": expected,
        }
        if config.get("schedule_version") == 2:
            cameras[camera]["outcomes"] = dict(
                con.execute(
                    """SELECT t.status,COUNT(*) FROM field_observations o
                   JOIN field_observation_timing t ON t.observation_id=o.id
                   WHERE o.run=? AND o.camera=? GROUP BY t.status""",
                    (rid, camera),
                )
            )
    return {
        "session": rid,
        "status": run["status"],
        "logging_seconds": config["logging_seconds"],
        "cameras": cameras,
        "logging_windows": windows,
        "timing": timing_summary(con, run),
        "events": con.execute("SELECT COUNT(*) FROM field_events WHERE run=?", (rid,)).fetchone()[
            0
        ],
    }


def _read_workbooks(con: sqlite3.Connection, run: Record) -> int:
    rid = run["id"]
    names = sheet_names(run["config"]["cameras"]) | {"__combined__": "Combined"}
    new_clock = run["config"].get("workbook_schema") == "utc-timestamp-v1"
    clocks = ["Timestamp"] if new_clock else ["Date", "Time"]
    timed = run["config"].get("schedule_version") == 2
    order = "id" if timed else "ts,id"
    expected = {
        cam: iter(
            con.execute(
                "SELECT ts,counts FROM field_observations "
                f"WHERE run=? AND camera=? ORDER BY {order}",
                (rid, cam),
            )
        )
        for cam in run["mappings"]
    }
    total = 0
    for part, name in con.execute(
        "SELECT part,path FROM field_parts WHERE run=? ORDER BY part", (rid,)
    ):
        path = Path(name).resolve()
        if path.parent != Path(run["config"]["excel_dir"]).resolve():
            raise ValueError("Registered workbook is outside the session's Excel directory.")
        wb = load_workbook(path, read_only=True, data_only=False)
        try:
            if (
                timed
                and json.loads(wb.properties.description or "{}") != run["config"]["timing_policy"]
            ):
                raise ValueError(f"Workbook {part + 1} timing policy is missing or changed.")
            if wb.properties.identifier != rid or set(wb.sheetnames) != {
                names[c] for c in expected
            }:
                raise ValueError(
                    f"Workbook {part + 1} has a different session identity or worksheets."
                )
            for camera, classes in run["mappings"].items():
                values = iter(wb[names[camera]].values)
                if list(next(values, ())) != clocks + classes:
                    raise ValueError(f"{camera} class order or timestamp header differs.")
                for row in values:
                    entry = next(expected[camera], None)
                    if entry is None:
                        raise ValueError(f"{camera} has an extra workbook row.")
                    if new_clock:
                        instant = row[0]
                    elif isinstance(row[0], date) and isinstance(row[1], time):
                        instant = datetime.combine(row[0], row[1])
                    else:
                        raise ValueError(f"{camera} has an unreadable date/time.")
                    if (
                        not isinstance(instant, datetime)
                        or abs(instant.replace(tzinfo=UTC).timestamp() - entry[0]) > 0.001
                    ):
                        raise ValueError(f"{camera} workbook timestamp differs at {entry[0]}.")
                    counts = json.loads(entry[1]) if entry[1] is not None else [None] * len(classes)
                    cells = list(row[len(clocks) :])
                    cells += [None] * (len(classes) - len(cells))
                    if cells != counts:
                        raise ValueError(f"{camera} workbook counts differ at {entry[0]}.")
                    total += 1
        finally:
            wb.close()
    if any(next(records, None) is not None for records in expected.values()):
        raise ValueError("The workbook is missing journaled observations.")
    return total


def _decode(path: Path, ledger: Path, rid: str) -> Record:
    capture = cv2.VideoCapture(str(path))
    frames = held = 0
    camera = None
    first = previous = last_capture = None
    previous_grid = None
    monotonic = False
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Recording cannot be opened.")
        with ledger.open("rb") as stream:
            while line := stream.readline(MAX_ROW + 1):
                row = _stamp(line)
                if frames == 0:
                    first = row["presentation_utc"]
                    camera = row.get("camera_id")
                    monotonic = "captured_monotonic" in row
                if monotonic != ("captured_monotonic" in row):
                    raise ValueError("Recording switched clock basis within one segment.")
                if row.get("run_id") != rid or not camera or row.get("camera_id") != camera:
                    raise ValueError("Frame-clock session or camera mismatch.")
                if row["frame"] != frames or not capture.read()[0]:
                    raise ValueError(f"Decoder and clock disagree at frame {frames}.")
                # Some containers round rational frame rates. Compare successive samples
                # rather than accumulating this rounding across the entire recording.
                grid = row["presentation_monotonic"] if monotonic else row["presentation_utc"]
                captured = row["captured_monotonic"] if monotonic else row["captured_at"]
                if previous is not None and (
                    abs((row["presentation_utc"] - previous) - 1 / fps) > max(0.002, 0.01 / fps)
                    or (
                        previous_grid is not None
                        and abs(grid - previous_grid - 1 / fps) > max(0.002, 0.01 / fps)
                    )
                    or (last_capture is not None and captured < last_capture)
                ):
                    raise ValueError(f"Invalid video clock at frame {frames}.")
                previous, previous_grid, last_capture = row["presentation_utc"], grid, captured
                frames += 1
                held += int(bool(row.get("held")))
            if not frames or capture.read()[0]:
                raise ValueError("Video frame count differs from its clock.")
    finally:
        capture.release()
    return {
        "name": path.name,
        "camera": camera,
        "decoded_frames": frames,
        "held": held,
        "first_presentation_utc": first,
        "last_presentation_utc": previous,
        "bytes": path.stat().st_size,
        "fps": fps,
        "interval_clock": "station-monotonic" if monotonic else "legacy-utc",
    }


def audit(database: Path, rid: str) -> Record:
    errors: list[str] = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only=ON")
        con.execute("BEGIN")
        row = con.execute("SELECT * FROM field_runs WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise ValueError("Unknown session.")
        run = dict(row) | {
            "config": json.loads(row["config"]),
            "mappings": json.loads(row["mappings"]),
        }
        if run["status"] == "running":
            raise ValueError("Stop the session before reconciling finalized files.")
        result = summary(con, run)
        errors.extend(audit_timing(con, run, result["logging_windows"]))
        for camera, stats in result["cameras"].items():
            if stats["scheduled"] is not None and stats["scheduled"] != stats["rows"]:
                errors.append(f"{camera} scheduled and journaled row counts differ.")
            if stats["scheduled"] is not None:
                outside = con.execute(
                    """SELECT COUNT(*) FROM field_observations o WHERE run=? AND camera=?
                       AND NOT EXISTS (SELECT 1 FROM field_log_windows w WHERE w.run=o.run AND
                       CAST(o.slot AS INTEGER) BETWEEN w.first_slot AND w.last_slot)""",
                    (rid, camera),
                ).fetchone()[0]
                if outside:
                    errors.append(
                        f"{camera} has {outside} observation slots outside logging windows."
                    )
        result["workbook_rows"] = None
        try:
            result["workbook_rows"] = _read_workbooks(con, run)
        except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile) as exc:
            errors.append(f"Workbook: {exc}")
        base = Path(run["config"]["video_dir"]).resolve()
        outputs = list(con.execute("SELECT path,kind FROM field_outputs WHERE run=?", (rid,)))
        saved = (
            con.execute("SELECT data FROM field_run_status WHERE run=?", (rid,)).fetchone()
            if (con.execute("SELECT 1 FROM sqlite_master WHERE name='field_run_status'").fetchone())
            else None
        )
        health = json.loads(saved[0]).get("cameras", {}) if saved else {}
        db_check = con.execute("PRAGMA quick_check").fetchone()[0]
        # A multi-hour recording can take minutes to decode. Release the database
        # snapshot now so a concurrent station can continue checkpointing its WAL.
        con.rollback()
        ledgers = {Path(p).resolve() for p, k in outputs if k == "frame timestamps"}
        paired = set()
        videos = []
        for name, kind in outputs:
            path = Path(name).resolve()
            if path.suffix.lower() not in (".mp4", ".avi"):
                continue
            ledger = path.with_suffix(".frames.jsonl").resolve()
            try:
                if path.parent != base or ledger.parent != base or ledger not in ledgers:
                    raise ValueError("Original registered clock or recording destination differs.")
                paired.add(ledger)
                videos.append({"kind": kind, **_decode(path, ledger, rid)})
            except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
                errors.append(f"{path.name}: {exc}")
        for orphan in sorted(ledgers - paired):
            errors.append(f"Unpaired frame clock: {orphan.name}")
        incomplete: list[str] = []
        unindexed = []
        if base.is_dir():
            for clock in base.glob("*.frames.jsonl"):
                if clock.resolve() in ledgers or clock.resolve().parent != base:
                    continue
                try:
                    with clock.open("rb") as stream:
                        if _stamp(stream.readline(MAX_ROW + 1)).get("run_id") != rid:
                            continue
                except (ValueError, OSError, KeyError):
                    continue
                stem = clock.name.removesuffix(".frames.jsonl")
                partial = [
                    name
                    for ext in (".avi", ".mp4")
                    if (name := base / (stem + ".partial" + ext)).is_file()
                ]
                if partial:
                    incomplete.extend(path.name for path in partial)
                else:
                    unindexed.append(clock.name)
        if db_check != "ok":
            errors.append("SQLite structural check failed.")
        return {
            **result,
            "schema": "reefvision-edge-session-integrity/1",
            "session_status": run["status"],
            "status": "failed" if errors else "incomplete" if incomplete or unindexed else "passed",
            "database_check": db_check,
            "errors": errors,
            "segments": videos,
            "partial_segments": sorted(incomplete),
            "unindexed_clocks": sorted(unindexed),
            "decoded_frames": sum(v["decoded_frames"] for v in videos),
            "camera_diagnostics": {
                cam: {
                    key: stats.get(key)
                    for key in (
                        "capture_frames",
                        "inference_frames",
                        "inference_failures",
                        "reconnects",
                        "scheduled_skips",
                        "dropped_frames",
                        "recording_error",
                        "provider",
                    )
                }
                for cam, stats in health.items()
            },
        }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("session")
    parser.add_argument(
        "--output", type=Path, help="Write a new JSON file. Existing files are preserved."
    )
    args = parser.parse_args(argv)
    report = audit(args.database, args.session)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
    else:
        print(payload)
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
