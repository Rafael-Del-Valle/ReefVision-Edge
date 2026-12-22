"""Chunked, restartable observation exports and explicit stopped-run camera checks."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import groupby, islice
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query

from .field_journal import Journal, destination

Record = dict[str, Any]
COLUMNS = (
    "id",
    "camera",
    "slot",
    "scheduled_utc",
    "frame",
    "counts_json",
    "elapsed_s",
    "status",
    "captured_utc",
    "capture_elapsed_s",
    "published_s",
    "finalized_s",
    "camera_skew_ms",
    "clock_uncertain",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(path: Path, data: bytes) -> str:
    """Publish only complete new files. Refuse foreign files or changed history."""
    expected = hashlib.sha256(data).hexdigest()
    if path.is_symlink():
        raise ValueError("An export path is a symbolic link.")
    if not path.exists():
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete=False, suffix=".partial"
        ) as stream:
            temp = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                stream.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            try:
                if os.name == "nt":
                    temp.rename(path)
                else:
                    os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    if path.is_symlink() or digest(path) != expected:
        raise ValueError(
            "Existing export and journal differ. Keep the original and choose a new directory."
        )
    return expected


def encode(rows: list[tuple[Any, ...]], fmt: str) -> bytes:
    if fmt == "csv":
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    "'" + x
                    if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@"))
                    else x
                    for x in row
                ]
            )
        return stream.getvalue().encode("utf-8")
    try:
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise ValueError(
            "Parquet requires the optional PyArrow package. CSV is available offline."
        ) from exc
    types = [
        pa.int64(),
        *[pa.string()] * 5,
        pa.float64(),
        pa.string(),
        *[pa.float64()] * 5,
        pa.int64(),
    ]
    table = pa.Table.from_arrays(
        [
            pa.array(values, type=kind)
            for values, kind in zip(zip(*rows, strict=True), types, strict=True)
        ],
        names=list(COLUMNS),
    )
    output = io.BytesIO()
    parquet.write_table(table, output, compression="snappy")
    return output.getvalue()


def observation_rows(journal: Journal, run: Record) -> Iterator[tuple[Any, ...]]:
    with journal.connection() as db:
        timed = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='field_observation_timing'"
        ).fetchone()
        timing = (
            "t.elapsed_s,t.status,t.captured_utc,t.capture_elapsed_s,t.published_s,t.finalized_s,"
            "t.camera_skew_ms,t.clock_uncertain"
            if timed
            else "NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL"
        )
        join = "LEFT JOIN field_observation_timing t ON t.observation_id=o.id" if timed else ""
        rows = db.execute(
            f"""SELECT o.id,o.camera,o.slot,o.ts,o.frame,o.counts,{timing}
                             FROM field_observations o {join} WHERE o.run=? ORDER BY o.id""",
            (run["id"],),
        )
        for row in rows:
            ts = datetime.fromtimestamp(row[3], UTC).isoformat()
            elapsed = row[6] if row[6] is not None else row[3] - run["started"]
            status = row[7]
            if not status:
                status = (
                    "unknown_missing"
                    if row[5] is None
                    else "valid_nonzero"
                    if any(json.loads(row[5]))
                    else "valid_zero"
                )
            yield (*row[:3], ts, row[4], row[5], elapsed, status, *row[8:])


def export_partitions(journal: Journal, rid: str, unit: str, fmt: str) -> Record:
    if (
        unit not in {"hour", "day"}
        or fmt not in {"csv", "parquet"}
        or not re.fullmatch("[0-9a-f]{32}", rid)
    ):
        raise ValueError("Unsupported session or observation partition format.")
    run = journal.get_run(rid)
    if run["status"] == "running":
        raise ValueError("Stop acquisition before exporting a fixed session.")
    cfg = run["config"]
    base = destination(cfg["excel_dir"], cfg["free_space_mb"])
    if base.stat().st_dev != cfg.get("volume_devices", {}).get("excel_dir", base.stat().st_dev):
        raise ValueError("The selected export volume has changed.")
    folder = base / f"observations-{rid}-{unit}-{fmt}"
    folder.mkdir(exist_ok=True)
    if folder.resolve().parent != base.resolve() or folder.resolve().name != folder.name:
        raise ValueError("Unsafe export destination.")
    seconds = 3600 if unit == "hour" else 86400
    parts = []
    for period, group in groupby(
        observation_rows(journal, run), key=lambda r: int(r[6] // seconds)
    ):
        while chunk := list(islice(group, 10000)):
            file = folder / f"{unit}-{period:05d}-from-{chunk[0][0]}.{fmt}"
            checksum = install(file, encode(chunk, fmt))
            parts.append(
                dict(
                    file=file.name,
                    rows=len(chunk),
                    sha256=checksum,
                    first_id=chunk[0][0],
                    last_id=chunk[-1][0],
                    period=period,
                )
            )
    rows = sum(p["rows"] for p in parts)
    manifest = folder / "manifest.json"
    record = dict(
        schema="reefvision-observations/2",
        run=rid,
        project=run["project_id"],
        started=run["started"],
        application=cfg.get("application_version"),
        schedule_version=cfg.get("schedule_version", 1),
        policy=cfg.get("timing_policy"),
        mapping=run["mappings"],
        unit=unit,
        format=fmt,
        config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        columns=COLUMNS,
        rows=rows,
        parts=parts,
    )
    checksum = install(
        manifest, json.dumps(record, indent=2, sort_keys=True, allow_nan=False).encode()
    )
    return dict(manifest=str(manifest), sha256=checksum, rows=rows, parts=len(parts))


def camera_report(journal: Journal, rid: str) -> Record:
    from .recording_review import describe
    from .session_audit import _decode

    run = journal.get_run(rid)
    if run["status"] == "running":
        raise ValueError("Stop the sample session first.")
    cameras = {}
    with journal.connection() as db:
        exists = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        saved = (
            db.execute("SELECT data FROM field_run_status WHERE run=?", (rid,)).fetchone()
            if "field_run_status" in exists
            else None
        )
        health = json.loads(saved[0]).get("cameras", {}) if saved else {}
        for cam in run["config"]["cameras"]:
            cid = cam["id"]
            stats = health.get(cid, {})
            sample = None
            if "field_segment_index" in exists:
                selected = db.execute(
                    """SELECT o.id FROM field_outputs o JOIN field_segment_index i
                    ON i.run=o.run AND i.path=o.path WHERE o.run=? AND i.camera=?
                    AND o.kind IN ('raw','annotated') ORDER BY o.rowid DESC LIMIT 1""",
                    (rid, cid),
                ).fetchone()
                if selected:
                    item = describe(db, run, selected[0])
                    sample = _decode(Path(item["path"]), Path(item["ledger"]), rid)
                    if sample["camera"] != cid or sample["decoded_frames"] != item["frames"]:
                        raise ValueError(
                            "Recorded camera identity or frame count differs from the index."
                        )
            measures = {
                k: stats.get(k)
                for k in (
                    "capture_frames",
                    "inference_frames",
                    "inference_failures",
                    "fps",
                    "inference_fps",
                    "width",
                    "height",
                    "capture_mode",
                    "dropped_frames",
                    "reconnects",
                    "recording_error",
                    "inference_error",
                    "provider",
                    "inference_p95_ms",
                )
            }
            pin = run["config"].get("pins", {}).get(cid, {})
            cameras[cid] = dict(
                identity={
                    k: pin.get(k)
                    for k in ("source_kind", "source_sha256", "model_sha256", "metadata_sha256")
                },
                requested={
                    k: cam.get(k)
                    for k in ("source_id", "model_id", "width", "height", "fps", "pixel_format")
                },
                observed=measures,
                sample=sample,
                verified_sample=bool(
                    sample
                    and stats.get("capture_frames")
                    and stats.get("inference_frames")
                    and not stats.get("inference_failures")
                    and not stats.get("recording_error")
                    and not stats.get("inference_error")
                ),
            )
    return dict(
        schema="reefvision-camera-sample/1", run=rid, hardware_approval=False, cameras=cameras
    )


def mount(router: APIRouter, journal: Journal) -> None:
    @router.post("/runs/{rid}/exports/partitions")
    def partition(
        rid: str, unit: Literal["hour", "day"] = "day", fmt: Literal["csv", "parquet"] = "csv"
    ) -> Record:
        try:
            return export_partitions(journal, rid, unit, fmt)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/runs/{rid}/camera-report")
    def report(rid: str) -> Record:
        try:
            return camera_report(journal, rid)
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/runs/{rid}/outputs")
    def outputs(rid: str, offset: int = Query(0, ge=0)) -> Record:
        with journal.connection() as db:
            items = [
                dict(row)
                for row in db.execute(
                    """SELECT id,kind,path FROM field_outputs
                WHERE run=? AND kind!='frame timestamps' ORDER BY rowid DESC LIMIT 51 OFFSET ?""",
                    (rid, offset),
                )
            ]
        return {"items": items[:50], "more": len(items) > 50}
