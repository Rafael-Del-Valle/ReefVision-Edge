"""Field project, observation, review and data routes."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .field_events import RuleEngine
from .field_journal import Project, destination
from .field_service import FieldStation
from .geographic_track import feature_collection
from .recorded_telemetry import parse_recorded
from .sources import SourceError
from .survey_plot import mount_plot
from .timing_report import records

Record = dict[str, Any]


class Rename(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class EventAction(BaseModel):
    camera: str
    kind: str = Field("Manual observation", min_length=1, max_length=100)
    baseline: bool = False


class Rollback(BaseModel):
    expected_model_id: str | None


class Review(BaseModel):
    status: Literal[
        "acknowledged",
        "false-positive",
        "confirmed",
        "rare class",
        "low confidence",
        "difficult conditions",
    ]


class Selection(BaseModel):
    ids: list[str] | None = None


class Telemetry(BaseModel):
    format: Literal["srt", "csv", "json", "gpx"] = "srt"
    video_start_utc: str | None = Field(default=None, max_length=64)
    source_id: str
    text: str = Field(max_length=8_000_000)
    provenance: str = Field(min_length=1, max_length=250)
    offset_ms: int = Field(0, ge=-86400000, le=86400000)


def mount(app: FastAPI) -> FieldStation:
    s = FieldStation(app)
    app.state.field = s
    router = APIRouter(prefix="/api/projects")
    from . import field_archive, station_checks

    field_archive.mount(router, s.j)
    station_checks.mount(router, s)
    mount_plot(router, s.media)

    def fail(exc: Exception) -> HTTPException:
        if isinstance(exc, KeyError):
            return HTTPException(404, "Requested project, run or camera was not found.")
        return HTTPException(409, str(exc))

    def save(p: Project, identifier: str | None = None) -> Record:
        try:
            RuleEngine(p.rules, p.regions)
            if any(
                r.get("camera") and r["camera"] not in {c.id for c in p.cameras} for r in p.regions
            ):
                raise ValueError("Region refers to an unavailable camera.")
            from .field_metrics import Measurement

            for measurement in p.measurements:
                Measurement.model_validate(measurement)
            return s.j.save(p, identifier)
        except (ValueError, KeyError) as exc:
            raise fail(exc) from exc

    @router.get("")
    def projects() -> list[Record]:
        return s.j.projects()

    @router.post("")
    def create(p: Project) -> Record:
        return save(p)

    @router.get("/runs")
    def runs() -> list[Record]:
        return s.j.runs()

    @router.get("/runs/active")
    def active() -> list[Record]:
        return s.j.runs(True)

    @router.get("/runs/{rid}")
    def run(rid: str, compact: bool = False) -> Record:
        try:
            return s.summarize(rid, compact=compact)
        except KeyError as exc:
            raise fail(exc) from exc

    @router.get("/runs/{rid}/provenance.json")
    def provenance(rid: str) -> Response:
        try:
            summary = s.summarize(rid)
        except KeyError as exc:
            raise fail(exc) from exc
        return Response(
            content=json.dumps(
                {"schema": "reefvision-edge-session-report/1", "time_zone": "UTC", **summary},
                indent=2,
            ),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="session-{rid}.json"'},
        )

    @router.get("/runs/{rid}/timing.ndjson")
    def timing(rid: str, frames: bool = False) -> StreamingResponse:
        try:
            s.j.get_run(rid)
        except KeyError as exc:
            raise fail(exc) from exc

        def lines() -> Iterator[bytes]:
            # Starlette can resume successive chunks on different pool threads.
            # A dedicated read-only connection has a single serial iterator owner.
            uri = s.j.db.path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, check_same_thread=False)) as c:
                c.row_factory = sqlite3.Row
                c.execute("BEGIN")
                row = c.execute("SELECT * FROM field_runs WHERE id=?", (rid,)).fetchone()
                current = dict(row) | {
                    "config": json.loads(row["config"]),
                    "mappings": json.loads(row["mappings"]),
                }
                buffer = bytearray()
                for item in records(c, current, frames):
                    buffer.extend(json.dumps(item, allow_nan=False, separators=(",", ":")).encode())
                    buffer.extend(b"\n")
                    if len(buffer) >= 65536:
                        yield bytes(buffer)
                        buffer.clear()
                if buffer:
                    yield bytes(buffer)

        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="timing.ndjson"'},
        )

    @router.post("/runs/{rid}/{action}")
    def control(
        rid: str,
        action: Literal["stop", "start-recording", "stop-recording", "stop-inference", "sync"],
    ) -> Record:
        try:
            s.j.get_run(rid)
            if action == "sync":
                return s.j.sync(rid)
            if action == "stop":
                s.stop(rid)
            elif action == "stop-recording":
                s.stop_recording(rid)
            elif action == "start-recording":
                s.set_logging(rid, True)
            else:
                s.acq.stop_inference(rid)
            return s.summarize(rid)
        except (KeyError, ValueError, SourceError) as exc:
            raise fail(exc) from exc

    @router.post("/runs/{rid}/storage/recover")
    def recover(rid: str, body: Record) -> Record:
        try:
            run = s.j.get_run(rid)
            directory = destination(body.get("excel_dir", ""), run["config"]["free_space_mb"])
            with s.j._sync_lock, s.j.connection() as c:
                new = directory / (
                    Path(run["workbook"]).stem + "_" + uuid.uuid4().hex[:8] + ".xlsx"
                )
                c.execute("DELETE FROM field_parts WHERE run=?", (rid,))
                c.execute(
                    "UPDATE field_runs SET workbook=?,config=?,synced=0,sync_error=NULL WHERE id=?",
                    (
                        str(new),
                        json.dumps(
                            run["config"]
                            | {
                                "excel_dir": str(directory),
                                "volume_devices": run["config"].get("volume_devices", {})
                                | {"excel_dir": directory.stat().st_dev},
                            }
                        ),
                        rid,
                    ),
                )
            return s.j.sync(rid)
        except (KeyError, ValueError, OSError) as exc:
            raise fail(exc) from exc

    @router.get("/runs/{rid}/preview/{cam}")
    def preview(rid: str, cam: str, raw: bool = False) -> Response:
        try:
            jpeg, number, captured = s.acq.preview(rid, cam, raw)
            return Response(
                jpeg,
                media_type="image/jpeg",
                headers={
                    "Cache-Control": "no-store",
                    "X-Frame-Index": str(number),
                    "X-Frame-Captured-At": str(captured),
                    "X-Frame-Revision": hashlib.blake2s(jpeg, digest_size=8).hexdigest(),
                },
            )
        except (KeyError, ValueError) as exc:
            raise fail(exc) from exc

    @router.put("/runs/{rid}/overlays/{cam}")
    def overlays(rid: str, cam: str, settings: Record) -> Record:
        try:
            s.acq.overlays(rid, cam, settings)
        except KeyError as exc:
            raise fail(exc) from exc
        return {"saved": True}

    @router.post("/runs/{rid}/events/mark")
    def mark(rid: str, p: EventAction) -> Record:
        try:
            return {"id": s.mark(rid, p.camera, p.kind, p.baseline)}
        except (KeyError, ValueError) as exc:
            raise fail(exc) from exc

    @router.get("/events")
    def events(
        run_id: str | None = None,
        before: str | None = Query(default=None, min_length=1, max_length=128),
        limit: int = Query(default=500, ge=1, le=500),
    ) -> list[Record]:
        try:
            return s.evidence.list(run_id, before=before, limit=limit)
        except KeyError as exc:
            raise HTTPException(404, "Event page anchor was not found in this history.") from exc

    @router.get("/events/{eid}/reference.png")
    def reference_image(eid: str) -> Response:
        with s.j.connection() as c:
            row = c.execute(
                "SELECT r.png FROM field_events e JOIN field_reference_images r "
                "ON r.digest=json_extract(e.metadata,"
                "'$.rule.scene_comparison.reference_pixels_sha256') "
                "WHERE e.id=?",
                (eid,),
            ).fetchone()
        if row is None:
            raise HTTPException(404, "No reference associated with this event.")
        return Response(row[0], media_type="image/png")

    @router.get("/events/{eid}/image")
    def image(eid: str) -> Response:
        with s.j.connection() as c:
            row = c.execute("SELECT jpeg FROM field_events WHERE id=?", (eid,)).fetchone()
        if not row or not row[0]:
            raise HTTPException(404)
        return Response(row[0], media_type="image/jpeg")

    @router.put("/events/{eid}")
    def review(eid: str, p: Review) -> Record:
        with s.j.connection() as c:
            if not c.execute(
                "UPDATE field_events SET review=? WHERE id=?", (p.status, eid)
            ).rowcount:
                raise HTTPException(404)
        return {"status": p.status}

    @router.post("/runs/{rid}/exports/review")
    def export(rid: str, p: Selection) -> FileResponse:
        try:
            path = s.evidence.export(rid, None if p.ids is None else set(p.ids))
            return FileResponse(path, filename=path.name)
        except (KeyError, ValueError, OSError) as exc:
            raise fail(exc) from exc

    @router.get("/runs/{rid}/exports/predictions")
    def predictions(rid: str) -> StreamingResponse:
        def lines() -> Iterator[str]:
            with s.j.connection() as c:
                for row in c.execute(
                    "SELECT camera,frame,ts,data FROM field_predictions WHERE run=? ORDER BY ts",
                    (rid,),
                ):
                    yield (
                        json.dumps(
                            dict(
                                camera=row[0],
                                frame_id=row[1],
                                captured_at=row[2],
                                **json.loads(row[3]),
                            )
                        )
                        + "\n"
                    )

        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="predictions.jsonl"'},
        )

    @router.get("/runs/{rid}/files/{fid}")
    def download(rid: str, fid: str) -> FileResponse:
        with s.j.connection() as c:
            if fid.startswith("workbook-") and fid[9:].isdigit():
                row = c.execute(
                    "SELECT path FROM field_parts WHERE run=? AND part=?", (rid, int(fid[9:]))
                ).fetchone()
            else:
                row = c.execute(
                    "SELECT path FROM field_outputs WHERE run=? AND id=?", (rid, fid)
                ).fetchone()
        if not row or not Path(row[0]).is_file():
            raise HTTPException(404, "File unavailable in the selected destination.")
        return FileResponse(row[0], filename=Path(row[0]).name)

    @router.put("/telemetry")
    def telemetry(p: Telemetry) -> Record:
        try:
            if s.media.get_record(p.source_id)["kind"] != "video":
                raise ValueError("Select imported recorded footage for telemetry alignment.")
            rows = parse_recorded(p.text, p.format, p.provenance, p.video_start_utc)
            for row in rows:
                row["start_ms"] += p.offset_ms
                row["end_ms"] += p.offset_ms
            digest = hashlib.sha256(p.text.encode("utf-8")).hexdigest()
        except (ValueError, SourceError) as exc:
            raise fail(exc) from exc
        with s.j.connection() as c:
            c.execute(
                "INSERT OR REPLACE INTO field_telemetry VALUES(?,?)",
                (p.source_id, json.dumps(rows)),
            )
            c.execute(
                "INSERT OR IGNORE INTO field_srt_text VALUES(?,?,?)", (p.source_id, digest, p.text)
            )
            c.execute(
                "INSERT OR REPLACE INTO field_telemetry_alignment VALUES(?,?)",
                (p.source_id, p.video_start_utc if p.format == "gpx" else None),
            )
            c.execute(
                "INSERT OR REPLACE INTO field_telemetry_format VALUES(?,?,?)",
                (p.source_id, digest, p.format),
            )
            c.execute(
                "INSERT OR REPLACE INTO field_srt_active VALUES(?,?,?)",
                (p.source_id, digest, p.offset_ms),
            )
        return {
            "samples": len(rows),
            "source_id": p.source_id,
            "text_sha256": digest,
            "offset_ms": p.offset_ms,
        }

    @router.get("/telemetry/{source_id}/track.geojson")
    def geographic_track(
        source_id: str,
        limit: int | None = Query(None, ge=2, le=10000),
        layer: Literal["track", "events"] = "track",
        bbox: str | None = Query(None, max_length=128),
    ) -> Response:
        with s.j.connection() as c:
            record = c.execute(
                "SELECT rows_json FROM field_telemetry WHERE source=?", (source_id,)
            ).fetchone()
            if not record:
                raise HTTPException(404, "This source has no recorded telemetry.")
            rows = json.loads(record[0]) if layer == "track" else []
            if layer == "events":
                query = """
                    SELECT e.id,e.kind,e.run,e.camera,json_extract(e.metadata,'$.telemetry'),
                           json_extract(e.metadata,'$.source_ms'),p.value
                    FROM field_runs r JOIN json_each(r.config,'$.pins') p
                    JOIN field_events e ON e.run=r.id AND e.camera=p.key
                    WHERE json_extract(p.value,'$.source_id')=?
                    AND json_type(e.metadata,'$.telemetry.latitude') IN ('real','integer')
                    AND json_type(e.metadata,'$.telemetry.longitude') IN ('real','integer')
                    ORDER BY json_extract(e.metadata,'$.source_ms'),e.id
                """
                for eid, kind, rid, cid, telemetry, ms, pin in c.execute(query, (source_id,)):
                    if ms is not None:
                        pins = json.loads(pin)
                        rows.append(
                            json.loads(telemetry)
                            | dict(
                                segment=eid,
                                start_ms=ms,
                                end_ms=ms,
                                event_kind=kind,
                                run_id=rid,
                                camera_id=cid,
                                event_id=eid,
                                telemetry_pin=pins.get("recorded_telemetry", pins.get("srt")),
                            )
                        )
        try:
            data = feature_collection(rows, source_id, limit, bbox)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        data["layer"] = layer
        return Response(json.dumps(data, allow_nan=False), media_type="application/geo+json")

    @router.get("/telemetry/{source_id}/original/{digest}")
    def srt_original(source_id: str, digest: str) -> Response:
        with s.j.connection() as c:
            record = c.execute(
                "SELECT t.original,COALESCE(f.format,'srt') FROM field_srt_text t "
                "LEFT JOIN field_telemetry_format f ON f.source=t.source AND f.digest=t.digest "
                "WHERE t.source=? AND t.digest=?",
                (source_id, digest),
            ).fetchone()
        if not record:
            raise HTTPException(404, "No archived telemetry for this source and digest.")
        return Response(
            record[0],
            media_type="text/plain",
            headers={
                "Content-Disposition": f'attachment; filename="recorded-telemetry.{record[1]}"'
            },
        )

    @router.get("/{pid}")
    def project(pid: str) -> Record:
        try:
            return s.j.get(pid)
        except KeyError as exc:
            raise fail(exc) from exc

    @router.put("/{pid}")
    def update(pid: str, p: Project) -> Record:
        return save(p, pid)

    @router.post("/{pid}/cameras/{cid}/rollback")
    def rollback(pid: str, cid: str, body: Rollback) -> Record:
        try:
            return s.j.rollback_model(pid, cid, body.expected_model_id)
        except (KeyError, ValueError) as exc:
            raise fail(exc) from exc

    @router.post("/{pid}/rename")
    def rename(pid: str, p: Rename) -> Record:
        cfg = project(pid)
        cfg.pop("id")
        cfg.pop("archived")
        cfg["name"] = p.name
        return save(Project.model_validate(cfg), pid)

    @router.post("/{pid}/duplicate")
    def duplicate(pid: str) -> Record:
        try:
            return s.j.duplicate(pid)
        except KeyError as exc:
            raise fail(exc) from exc

    @router.post("/{pid}/archive")
    def archive(pid: str, archived: bool = True) -> Record:
        try:
            return s.j.archive(pid, archived)
        except KeyError as exc:
            raise fail(exc) from exc

    @router.post("/{pid}/start")
    def start(pid: str) -> Record:
        try:
            return s.start(pid)
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            raise fail(exc) from exc

    app.include_router(router)
    return s
