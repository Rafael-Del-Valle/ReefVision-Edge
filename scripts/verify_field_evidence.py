"""Compare exported workbooks, video streams and a backup copy to the durable source."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from openpyxl import load_workbook


def verify_recording_pixels(root, outputs):
    """Use recorded presentation times and the known source clips for this fixture."""
    source_frames = {}
    for name, index in (("Near", 0), ("Far", 1)):
        capture = cv2.VideoCapture(str(root / f"source{index}.avi"))
        frames = []
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            while True:
                ok, rgb = capture.read()
                if not ok:
                    break
                frames.append(rgb)
        finally:
            capture.release()
        assert frames and fps > 0
        source_frames[name] = (fps, frames)
    errors = []
    changes = []
    for item in outputs:
        if item["kind"] not in ("raw", "annotated"):
            continue
        path = Path(item["path"])
        cam = next(name for name in source_frames if f"_{name}_" in path.name)
        fps, refs = source_frames[cam]
        video = cv2.VideoCapture(str(path))
        try:
            with path.with_suffix(".frames.jsonl").open(encoding="utf-8") as stamps:
                for i, line in enumerate(stamps):
                    if i >= 32:
                        break
                    packet = json.loads(line)
                    ok, pixels = video.read()
                    assert ok and packet["source_ms"] is not None
                    expected = refs[round(packet["source_ms"] * fps / 1000) % len(refs)]
                    delta = cv2.absdiff(expected, pixels)
                    if item["kind"] == "raw":
                        errors.append(float(delta.mean()))
                    else:
                        changes.append(float((delta.max(axis=2) > 24).mean()))
        finally:
            video.release()
    assert errors and max(errors) < 5, errors[:4]
    assert changes and max(changes) > 0.003, changes[:4]
    return {
        "sampled_raw_frames": len(errors),
        "max_raw_rgb_mae_255": max(errors),
        "sampled_annotated_frames": len(changes),
        "median_changed_annotated_pixel_fraction": float(np.median(changes)),
        "changed_threshold_channel_levels": 24,
    }


def verify(root: Path, out: Path) -> None:
    report = json.loads((root / "result.json").read_text())
    rid = report["run"]
    db = root / "station" / "reefvision-edge.sqlite3"
    rows_by_camera = {}
    missing = {}
    times = {}
    max_time_error = 0.0
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as con:
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
        assert integrity == "ok"
        for camera in ("c0", "c1"):
            rows = con.execute(
                "SELECT counts,ts FROM field_observations WHERE run=? AND camera=? ORDER BY ts,id",
                (rid, camera),
            ).fetchall()
            rows_by_camera[camera] = [
                json.loads(r[0]) if r[0] is not None else [None, None] for r in rows
            ]
            times[camera] = [r[1] for r in rows]
            missing[camera] = sum(r[0] is None for r in rows)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            destination = sqlite3.connect(Path(tmp) / "restored.sqlite3")
            try:
                con.backup(destination)
                assert destination.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                assert (
                    destination.execute(
                        "SELECT COUNT(*) FROM field_observations WHERE run=?", (rid,)
                    ).fetchone()
                    == con.execute(
                        "SELECT COUNT(*) FROM field_observations WHERE run=?", (rid,)
                    ).fetchone()
                )
            finally:
                destination.close()
    book = load_workbook(report["sync"]["workbooks"][0], read_only=True)
    try:
        for camera, sheet in zip(("c0", "c1"), book, strict=True):
            rows = sheet.values
            header = list(next(rows))
            assert header in (
                ["Date", "Time", "negative", "positive"],
                ["Timestamp", "negative", "positive"],
            )
            offset = len(header) - 2
            actual = []
            for row, stamp in zip(rows, times[camera], strict=True):
                value = row[0] if offset == 1 else datetime.combine(row[0], row[1])
                delta = abs(value.replace(tzinfo=UTC).timestamp() - stamp)
                assert delta <= 0.001
                max_time_error = max(max_time_error, delta)
                actual.append([*row[offset:], None, None][:2])
            assert actual == rows_by_camera[camera]
    finally:
        book.close()
    videos = Counter()
    frames = Counter()
    for entry in report["outputs"]:
        path = Path(entry["path"])
        if path.suffix.lower() not in (".avi", ".mp4"):
            continue
        ledger = path.with_suffix(".frames.jsonl")
        expected = sum(1 for _ in ledger.open(encoding="utf8"))
        cap = cv2.VideoCapture(str(path))
        n = 0
        try:
            assert cap.isOpened()
            while cap.read()[0]:
                n += 1
        finally:
            cap.release()
        assert n == expected and n > 0, (path, n, expected)
        videos[entry["kind"]] += 1
        frames[entry["kind"]] += n
    samples = report["metrics"]
    warmed = [m["rss_mb"] for m in samples if m["elapsed"] >= 60]
    data = dict(
        run=rid,
        duration_seconds=samples[-1]["elapsed"],
        metrics_samples=len(samples),
        cameras=samples[-1]["cameras"],
        excel_rows={k: len(v) for k, v in rows_by_camera.items()},
        missing=missing,
        pending_after_stop=report["sync"]["pending"],
        decoded_segments=videos,
        decoded_frames=frames,
        sqlite_integrity=integrity,
        backup_verified=True,
        warm_rss_mb=dict(first=warmed[0], last=warmed[-1], min=min(warmed), max=max(warmed))
        if warmed
        else None,
        max_timestamp_error_seconds=max_time_error,
        recording_pixels=verify_recording_pixels(root, report["outputs"]),
        disk_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        events=report["events"],
        workbook_sha256=hashlib.sha256(
            Path(report["sync"]["workbooks"][0]).read_bytes()
        ).hexdigest(),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf8")
    print(json.dumps(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify(args.root.resolve(), args.out)
