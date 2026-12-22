"""Read finalized station recordings against their frame clocks without modifying originals."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, BinaryIO

import cv2

Record = dict[str, Any]
MAX_ROW = 65536


def segment_page(con: sqlite3.Connection, rid: str, offset: int, limit: int) -> list[Record]:
    records = con.execute(
        """SELECT o.id,o.kind,o.path,i.camera,i.capture_start,i.capture_end,i.frames,i.fps
           FROM field_outputs o LEFT JOIN field_segment_index i ON i.run=o.run AND i.path=o.path
           WHERE o.run=? AND (lower(o.path) LIKE '%.avi' OR lower(o.path) LIKE '%.mp4')
           ORDER BY o.rowid DESC LIMIT ? OFFSET ?""",
        (rid, limit, offset),
    )
    return [
        {k: v for k, v in dict(row).items() if k != "path"} | {"name": Path(row["path"]).name}
        for row in records
    ]


def _stamp(line: bytes) -> Record:
    if len(line) > MAX_ROW or not line.endswith(b"\n"):
        raise ValueError("Incomplete or oversized frame-clock entry.")
    row: Record = json.loads(line)
    if not isinstance(row, dict) or type(row.get("frame")) is not int or row["frame"] < 0:
        raise ValueError("Invalid frame-clock index.")
    keys = ["captured_at", "presentation_utc"]
    if "captured_monotonic" in row or "presentation_monotonic" in row:
        keys.extend(["captured_monotonic", "presentation_monotonic"])
    if "capture_elapsed_s" in row:
        keys.append("capture_elapsed_s")
    for key in keys:
        if type(row.get(key)) not in (float, int) or not math.isfinite(row[key]):
            raise ValueError("Invalid frame-clock timestamp.")
    return row


def _ends(stream: BinaryIO) -> tuple[Record, Record]:
    first = _stamp(stream.readline(MAX_ROW + 1))
    size = stream.seek(0, 2)
    stream.seek(max(0, size - MAX_ROW - 1))
    tail = stream.read()
    if not tail.endswith(b"\n") or first["frame"] != 0:
        raise ValueError("Incomplete recording frame clock.")
    last = _stamp(tail[:-1].rsplit(b"\n", 1)[-1] + b"\n")
    return first, last


def describe(con: sqlite3.Connection, run: Record, fid: str) -> Record:
    row = con.execute(
        """SELECT o.path,o.kind,i.camera,i.frames,i.fps,i.capture_start,i.capture_end
           FROM field_outputs o
           LEFT JOIN field_segment_index i ON i.run=o.run AND i.path=o.path
           WHERE o.run=? AND o.id=?""",
        (run["id"], fid),
    ).fetchone()
    if not row:
        raise KeyError(fid)
    directory = Path(run["config"]["video_dir"]).resolve()
    path = Path(row["path"]).resolve()
    ledger = path.with_suffix(".frames.jsonl")
    if path.suffix.lower() not in (".avi", ".mp4") or path.parent != directory:
        raise ValueError("Select a finalized recording from this session.")
    if (
        ledger.resolve().parent != directory
        or not path.is_file()
        or not con.execute(
            "SELECT 1 FROM field_outputs WHERE run=? AND kind='frame timestamps' AND path=?",
            (run["id"], str(ledger)),
        ).fetchone()
    ):
        raise ValueError("Recording or registered frame clock is unavailable.")
    with ledger.open("rb") as stream:
        first, last = _ends(stream)
    camera = first.get("camera_id")
    if (
        first.get("run_id") != run["id"]
        or last.get("run_id") != run["id"]
        or (not camera or last.get("camera_id") != camera or row["camera"] not in (None, camera))
    ):
        raise ValueError("Frame clock has missing or inconsistent session and camera identity.")
    frames = last["frame"] + 1
    if row["frames"] not in (None, frames):
        raise ValueError("Frame clock disagrees with the finalized segment count.")
    fps = row["fps"]
    if fps is None:
        video = cv2.VideoCapture(str(path))
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
        finally:
            video.release()
    if not fps or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Recording playback rate is unavailable.")
    return dict(
        id=fid,
        run=run["id"],
        name=path.name,
        kind=row["kind"],
        path=str(path),
        ledger=str(ledger),
        camera=camera,
        frames=frames,
        fps=fps,
        capture_start=row["capture_start"]
        if row["capture_start"] is not None
        else first["captured_at"],
        capture_end=row["capture_end"] if row["capture_end"] is not None else last["captured_at"],
        elapsed_start_s=first.get("capture_elapsed_s"),
        elapsed_end_s=last.get("capture_elapsed_s"),
    )


def locate(item: Record, ts: float, frame_id: str | None = None) -> Record:
    if not item["capture_start"] <= ts <= item["capture_end"]:
        raise ValueError("Time is outside the selected recording.")
    best: Record | None = None
    exact = False
    with Path(item["ledger"]).open("rb") as stream:
        for index in range(item["frames"]):
            row = _stamp(stream.readline(MAX_ROW + 1))
            if (
                row["frame"] != index
                or row.get("run_id") != item["run"]
                or (row.get("camera_id") != item["camera"])
            ):
                raise ValueError("Frame-clock identity or sequence changed.")
            matches = frame_id is not None and str(row.get("frame_id")) == frame_id
            if matches and not row.get("held"):
                best, exact = row, True
                break
            if best is None or abs(row["captured_at"] - ts) < abs(best["captured_at"] - ts):
                best = row
            if "captured_monotonic" not in row and row["captured_at"] > ts and not frame_id:
                break
    if best is None:
        raise ValueError("No frame in the selected interval.")
    return {
        **best,
        "offset_seconds": best["captured_at"] - ts,
        "match": "source frame" if exact else "nearest capture",
    }


def read_jpeg(item: Record, number: int) -> bytes:
    if not 0 <= number < item["frames"]:
        raise ValueError("Frame is outside the selected recording.")
    video = cv2.VideoCapture(item["path"])
    try:
        if number and not video.set(cv2.CAP_PROP_POS_FRAMES, number):
            raise ValueError("Decoder could not seek to the requested frame.")
        ok, frame = video.read()
        if not ok or round(video.get(cv2.CAP_PROP_POS_FRAMES)) != number + 1:
            raise ValueError("Decoder could not verify the requested frame.")
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("Recording frame could not be displayed.")
        return jpeg.tobytes()
    finally:
        video.release()
