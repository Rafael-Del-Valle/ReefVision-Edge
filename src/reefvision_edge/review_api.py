"""Historical recording review. All inputs identify station-owned journal records."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, FastAPI, HTTPException, Query, Response

from . import recording_review
from .field_journal import Journal


def mount(app: FastAPI, journal: Journal) -> None:
    router = APIRouter(prefix="/api/projects/runs/{rid}/review")

    @contextmanager
    def available() -> Iterator[None]:
        try:
            yield
        except KeyError as exc:
            raise HTTPException(404, "Session or recording was not found.") from exc
        except (OSError, ValueError, cv2.error) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/summary")
    def integrity_summary(rid: str) -> Any:
        from .session_audit import summary

        with available(), journal.connection() as con:
            run = journal.get_run(rid)
            report = summary(con, run)
            video_dir = Path(run["config"]["video_dir"])
            try:
                free = shutil.disk_usage(video_dir).free
            except OSError:
                free = None
            # Use finalized media only. The rate is unavailable until a segment
            # closes and excludes the operating system and other station projects.
            elapsed = report["timing"].get("elapsed_s")
            if elapsed is None:
                elapsed = (run["ended"] or time.time()) - run["started"]
            sizes = []
            unavailable = 0
            for record in con.execute("SELECT path FROM field_segment_index WHERE run=?", (rid,)):
                try:
                    path = Path(record[0])
                    if path.parent != video_dir:
                        raise ValueError("Recording directory mismatch.")
                    sizes.append(path.stat().st_size)
                except (ValueError, OSError):
                    unavailable += 1
            rate = sum(sizes) / elapsed if sizes and elapsed > 0 and not unavailable else None
            from .station_checks import projection

            return {
                **projection(
                    rate * 3600 if rate else None,
                    free,
                    run["config"]["free_space_mb"] * 1048576,
                    (time.time() - (run["ended"] or time.time())) / 86400,
                    run["config"].get("archive_review_days", 0),
                ),
                **report,
                "finalized_bytes": sum(sizes),
                "unavailable_segments": unavailable,
                "video_free_bytes": free,
                "video_reserve_bytes": run["config"]["free_space_mb"] * 1048576,
                "finalized_video_bytes_per_hour": rate * 3600 if rate is not None else None,
            }

    @router.get("/segments")
    def segments(
        rid: str, offset: int = Query(0, ge=0), limit: int = Query(40, ge=1, le=100)
    ) -> Any:
        with available(), journal.connection() as con:
            journal.get_run(rid)
            return recording_review.segment_page(con, rid, offset, limit)

    def item(rid: str, fid: str) -> dict[str, Any]:
        with journal.connection() as con:
            return recording_review.describe(con, journal.get_run(rid), fid)

    @router.get("/segments/{fid}")
    def metadata(rid: str, fid: str) -> Any:
        with available():
            return {k: v for k, v in item(rid, fid).items() if k not in ("path", "ledger")}

    @router.get("/segments/{fid}/frame.jpg")
    def frame(rid: str, fid: str, number: int = Query(ge=0)) -> Response:
        with available():
            return Response(
                recording_review.read_jpeg(item(rid, fid), number), media_type="image/jpeg"
            )

    @router.get("/segments/{fid}/locate")
    def locate(
        rid: str,
        fid: str,
        ts: float = Query(allow_inf_nan=False),
        frame_id: str | None = Query(None, max_length=128),
    ) -> Any:
        with available():
            return recording_review.locate(item(rid, fid), ts, frame_id)

    @router.get("/segments/{fid}/timeline")
    def timeline(
        rid: str,
        fid: str,
        offset: int = Query(0, ge=0),
        start: float | None = Query(None, allow_inf_nan=False),
        end: float | None = Query(None, allow_inf_nan=False),
    ) -> Any:
        with available(), journal.connection() as con:
            run = journal.get_run(rid)
            clip = recording_review.describe(con, run, fid)
            lo, hi = clip["capture_start"], clip["capture_end"]
            if start is not None:
                lo = max(start, lo)
            if end is not None:
                hi = min(end, hi)
            if start is not None and end is not None and start > end:
                raise ValueError("The selected end precedes the start.")
            camera = clip["camera"]
            params = (rid, camera, lo, hi)
            # A combined or spatial mosaic has multiple camera clocks. Only a
            # single-camera segment carries an unambiguous per-camera timeline.
            if clip["elapsed_start_s"] is not None and clip["elapsed_end_s"] is not None:
                rows = con.execute(
                    """SELECT o.ts,'observation' AS kind,CAST(o.id AS TEXT) AS id,o.counts,
                              o.frame,'' AS label,t.status,t.elapsed_s
                       FROM field_observations o JOIN field_observation_timing t
                         ON t.observation_id=o.id
                       WHERE o.run=? AND o.camera=? AND o.ts BETWEEN ? AND ?
                         AND t.elapsed_s BETWEEN ? AND ?
                       UNION ALL SELECT ts,'event',id,NULL,NULL,kind,NULL,
                              json_extract(metadata,'$.capture_elapsed_s') FROM field_events
                       WHERE run=? AND camera=? AND ts BETWEEN ? AND ?
                         AND json_extract(metadata,'$.capture_elapsed_s') BETWEEN ? AND ?
                       ORDER BY elapsed_s,kind,id LIMIT 51 OFFSET ?""",
                    (
                        *params,
                        clip["elapsed_start_s"],
                        clip["elapsed_end_s"],
                        *params,
                        clip["elapsed_start_s"],
                        clip["elapsed_end_s"],
                        offset,
                    ),
                ).fetchall()
            else:
                rows = con.execute(
                    """SELECT ts, 'observation' AS kind, CAST(id AS TEXT) AS id, counts, frame,
                              '' AS label
                       FROM field_observations WHERE run=? AND camera=? AND ts BETWEEN ? AND ?
                       UNION ALL SELECT ts, 'event', id, NULL, NULL, kind FROM field_events
                       WHERE run=? AND camera=? AND ts BETWEEN ? AND ?
                       ORDER BY ts, kind, id LIMIT 51 OFFSET ?""",
                    (*params, *params, offset),
                ).fetchall()
            return {
                "classes": run["mappings"].get(camera, []),
                "more": len(rows) > 50,
                "items": [
                    dict(r) | {"counts": json.loads(r["counts"]) if r["counts"] else None}
                    for r in rows[:50]
                ],
            }

    app.include_router(router)
