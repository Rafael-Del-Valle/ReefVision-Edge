"""Export a read-only snapshot of one Edge project run to a new scientific workbook."""

import argparse
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

MILLION_ROWS = 1_048_576
GROUPS = ("observations", "counts", "tracks", "measurements", "events", "performance")


def utc(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat() if seconds is not None else None


def table(book, name, headers, rows):
    """Start a sheet only on the first row. Preserve cell types and split at Excel's limit."""
    sheet = None
    for n, values in enumerate(rows):
        part, offset = divmod(n, MILLION_ROWS - 1)
        if offset == 0:
            sheet = book.create_sheet(name if not part else f"{name} {part + 1}")
            sheet.freeze_panes = "A2"
            for i, title in enumerate(headers, 1):
                sheet.column_dimensions[get_column_letter(i)].width = min(
                    42, max(18, len(title) + 4)
                )
            header = [WriteOnlyCell(sheet, value=h) for h in headers]
            for cell in header:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="195260")
            sheet.append(header)
        cells = []
        for value in values:
            cell = WriteOnlyCell(sheet, value=value)
            if isinstance(value, str):
                # Class labels, project names and event text are literal data.
                cell.data_type = "s"
            cells.append(cell)
        sheet.append(cells)


def generate(db, rid, selected):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "field_runs" not in tables:
        raise ValueError("Select an Edge project station database.")
    run = db.execute("SELECT * FROM field_runs WHERE id=?", (rid,)).fetchone()
    if run is None:
        raise ValueError("Unknown project run.")
    config = json.loads(run["config"])
    timed = config.get("schedule_version") == 2
    order = "id" if timed else "ts,id"
    names = {c["id"]: c["name"] for c in config["cameras"]}
    mappings = json.loads(run["mappings"])
    book = Workbook(write_only=True)
    table(
        book,
        "Session Summary",
        ["Field", "Value"],
        [
            ("Project", config["name"]),
            ("Project ID", run["project_id"]),
            ("Run ID", rid),
            ("Run status at export", run["status"]),
            ("Started (UTC)", utc(run["started"])),
            ("Ended (UTC)", utc(run["ended"])),
            ("Exported (UTC)", datetime.now(UTC).isoformat()),
            *[
                (f"Timing / {field}", value)
                for field, value in config.get("timing_policy", {}).items()
            ],
        ],
    )

    def observations():
        for row in db.execute(
            "SELECT camera,slot,ts,frame,counts FROM field_observations "
            f"WHERE run=? ORDER BY {order}",
            (rid,),
        ):
            yield (
                row,
                (
                    row["camera"],
                    names.get(row["camera"], row["camera"]),
                    row["slot"],
                    utc(row["ts"]),
                ),
            )

    if "observations" in selected:
        table(
            book,
            "Observations",
            ["Camera ID", "Camera", "Slot", "Scheduled UTC", "Frame", "Status"],
            (
                (*base, row["frame"], "Observed" if row["counts"] is not None else "Missing")
                for row, base in observations()
            ),
        )
        if timed:
            table(
                book,
                "Observation Timing",
                [
                    "Camera ID",
                    "Slot",
                    "Elapsed (s)",
                    "Outcome",
                    "Captured UTC",
                    "Capture (s)",
                    "Published (s)",
                    "Finalized (s)",
                    "Camera skew (ms)",
                    "UTC step uncertainty",
                ],
                (
                    (*row[:4], utc(row[4]), *row[5:-1], bool(row[-1]))
                    for row in db.execute(
                        """SELECT o.camera,o.slot,t.elapsed_s,t.status,t.captured_utc,
                                  t.capture_elapsed_s,t.published_s,t.finalized_s,t.camera_skew_ms,
                                  t.clock_uncertain FROM field_observations o
                           JOIN field_observation_timing t ON t.observation_id=o.id
                           WHERE o.run=? ORDER BY o.id""",
                        (rid,),
                    )
                ),
            )
            table(
                book,
                "Clock Changes",
                [
                    "Elapsed (s)",
                    "UTC",
                    "Local UTC offset (s)",
                    "Kind",
                    "UTC correction (s)",
                    "Offset changed",
                    "Prior elapsed (s)",
                    "Prior UTC",
                ],
                (
                    (elapsed, utc(wall), offset, kind, delta, bool(zone), prior, utc(before))
                    for elapsed, wall, offset, kind, delta, zone, prior, before in db.execute(
                        """SELECT elapsed_s,utc,local_offset_s,kind,delta_s,zone_change,
                                  prior_s,prior_utc FROM field_clock_samples
                           WHERE run=? AND (kind<>'sample' OR zone_change=1)
                           ORDER BY elapsed_s,id""",
                        (rid,),
                    )
                ),
            )
            table(
                book,
                "Station Timing Events",
                ["Camera ID", "Elapsed (s)", "UTC", "State", "Detail"],
                (
                    (cam, elapsed, utc(wall), state, detail)
                    for cam, elapsed, wall, state, detail in db.execute(
                        """SELECT camera,elapsed_s,utc,state,detail FROM field_timing_events
                        WHERE run=? ORDER BY elapsed_s,id""",
                        (rid,),
                    )
                ),
            )
    if "counts" in selected:

        def counts():
            for row, base in observations():
                labels = mappings[row["camera"]] or []
                values = (
                    json.loads(row["counts"]) if row["counts"] is not None else [None] * len(labels)
                )
                for label, value in zip(labels, values, strict=True):
                    yield *base, label, value

        table(
            book,
            "Class Counts",
            ["Camera ID", "Camera", "Slot", "Scheduled UTC", "Class", "Count"],
            counts(),
        )
    if "tracks" in selected and "field_predictions" in tables:

        def tracks():
            query = (
                "SELECT camera,frame,ts,data FROM field_predictions "
                "WHERE run=? ORDER BY ts,camera,frame"
            )
            for row in db.execute(query, (rid,)):
                for obj in json.loads(row["data"]).get("objects", []):
                    if obj.get("track_id") is not None:
                        x, y, x2, y2 = obj["box"]
                        yield (
                            row["camera"],
                            row["frame"],
                            utc(row["ts"]),
                            str(obj["track_id"]),
                            obj["class_name"],
                            obj["score"],
                            (x + x2) / 2,
                            (y + y2) / 2,
                        )

        table(
            book,
            "Tracks",
            [
                "Camera ID",
                "Frame",
                "Frame UTC",
                "Track ID",
                "Class",
                "Confidence",
                "Box center X (px)",
                "Box center Y (px)",
            ],
            tracks(),
        )
    status = {}
    if "field_run_status" in tables:
        saved = db.execute("SELECT data FROM field_run_status WHERE run=?", (rid,)).fetchone()
        status = json.loads(saved[0]) if saved else {}
    if "measurements" in selected:

        def measures():
            for cam, analytics in status.get("analytics", {}).items():
                for name, value in (analytics.get("measurements") or {}).items():
                    yield ("Stored camera summary", cam, None, None, None, None, name, value, None)
                for obj in analytics.get("pose_distances", []):
                    yield (
                        "Stored camera summary",
                        cam,
                        None,
                        None,
                        None,
                        obj["track_id"],
                        "Visible landmark span",
                        obj["first_to_last_px"],
                        "px",
                    )
            if "spatial_pairs" in tables:
                for row in db.execute(
                    "SELECT payload FROM spatial_pairs WHERE run_id=? ORDER BY sequence", (rid,)
                ):
                    pair = json.loads(row[0])
                    for obj in pair.get("objects", []):
                        base = (
                            "Stereo pair",
                            None,
                            pair.get("pair_id"),
                            pair.get("profile_sha256"),
                            pair.get("timestamp_ms"),
                            obj.get("track_id"),
                        )
                        for axis, value in zip("XYZ", obj.get("xyz_m", []), strict=False):
                            yield *base, axis, value, "m"
                        for key, units in (
                            ("depth_sigma_m", "m"),
                            ("distance_m", "m"),
                            ("speed_m_s", "m/s"),
                        ):
                            if obj.get(key) is not None:
                                yield *base, key, obj[key], units

        table(
            book,
            "Measurements",
            [
                "Source",
                "Camera ID",
                "Pair ID",
                "Calibration SHA-256",
                "Pair time (ms)",
                "Track ID",
                "Measurement",
                "Value",
                "Unit",
            ],
            measures(),
        )
    if "events" in selected and "field_events" in tables:
        table(
            book,
            "Events",
            ["Event ID", "Camera ID", "Event UTC", "Event", "Severity", "Review"],
            (
                (r["id"], r["camera"], utc(r["ts"]), r["kind"], r["severity"], r["review"])
                for r in db.execute(
                    "SELECT id,camera,ts,kind,severity,review FROM field_events "
                    "WHERE run=? ORDER BY ts,id",
                    (rid,),
                )
            ),
        )
    if "performance" in selected:
        fields = (
            "provider",
            "capture_frames",
            "inference_frames",
            "dropped_frames",
            "scheduled_skips",
            "fps",
            "inference_fps",
            "inference_p50_ms",
            "inference_p95_ms",
        )
        table(
            book,
            "System Performance",
            [
                "Camera ID",
                "Provider",
                "Captured frames",
                "Inferred frames",
                "Queue drops",
                "Scheduled skips",
                "Capture FPS",
                "Inference FPS",
                "Median inference (ms)",
                "P95 inference (ms)",
            ],
            (
                (cam, *(info.get(k) for k in fields))
                for cam, info in status.get("cameras", {}).items()
            ),
        )
    return book


def export(database, rid, output, selected=GROUPS):
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != ".xlsx":
        raise ValueError("Choose a new .xlsx file.")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        book = generate(db, rid, selected)
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as handle:
            temp = Path(handle.name)
        try:
            book.save(temp)
            if os.name == "nt":
                temp.rename(output)  # Windows refuses an existing destination.
            else:
                os.link(temp, output)
        finally:
            temp.unlink(missing_ok=True)
            book.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--run", help="Project run ID. Omit to list available runs.")
    parser.add_argument("--output", type=Path, help="New .xlsx file")
    parser.add_argument("--sheets", choices=GROUPS, nargs="+", default=GROUPS)
    args = parser.parse_args()
    if args.run and args.output:
        export(args.database, args.run, args.output, args.sheets)
        print(args.output.resolve())
    elif args.run or args.output:
        parser.error("Supply both --run and --output to create a workbook.")
    else:
        with closing(
            sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            for rid, started, status, config in db.execute(
                "SELECT id,started,status,config FROM field_runs ORDER BY started DESC"
            ):
                print(rid, utc(started), status, json.loads(config)["name"], sep="\t")


if __name__ == "__main__":
    main()
