"""Coordinates independent camera workers and the scientific observation journal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI

if TYPE_CHECKING:
    from .jetson_controls import Controller
    from .station_network import Network

import bisect
import json
import logging
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

from .acquisition import AcquisitionService
from .field_events import Evidence, RuleEngine, Tracker
from .field_journal import Journal
from .field_metrics import Measurement, measure
from .field_outputs import ProjectOutputs
from .field_timing import Clock
from .reefpose import measure_pose
from .timing_report import summary as timing_summary

Record = dict[str, Any]

LOG = logging.getLogger(__name__)


class FieldStation:
    def __init__(self, app: FastAPI, *, clock: Clock | None = None) -> None:
        self.j = Journal(app.state.database, clock=clock)
        self.registry = app.state.model_registry
        self.media = app.state.media_store
        self.spatial = app.state.spatial
        self.evidence = Evidence(self.j)
        self.acq = AcquisitionService(
            self.j.db, self.registry, self.media, self.frame, self.state, clock=self.j.clock
        )
        self.acq.on_capture = self.capture
        self.acq.on_diagnostic = self.diagnostic
        self.acq.on_segment = self.segment
        self.active: dict[str, Record] = {}
        self.lock = threading.RLock()
        self.control = threading.RLock()
        self.shutdown_event = threading.Event()
        self.sync_pool = ThreadPoolExecutor(1, thread_name_prefix="workbooks")
        self.sync_jobs: dict[str, Future[Record]] = {}
        self.thread: threading.Thread | None = None
        self.network: Network | None = None
        self.automatic: Controller | None = None
        with self.j.connection() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS field_run_status(run TEXT PRIMARY KEY, data TEXT NOT
                NULL)
                """
            )
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS field_track_ids(run TEXT, camera TEXT, identity TEXT,
                PRIMARY KEY(run, camera, identity))
                """
            )

    def open(self) -> None:
        self.shutdown_event.clear()
        if self.network:
            self.network.open()
        interrupted = self.j.runs(True)
        for r in interrupted:
            if self.j.get_run(r["id"])["config"].get("schedule_version") == 2:
                self.j.finish(r["id"], "interrupted")
                continue
            with self.j.connection() as con:
                last = con.execute(
                    "SELECT MAX(ts) FROM field_frames WHERE run=?", (r["id"],)
                ).fetchone()[0]
            if last is not None:
                self.j.tick(r["id"], last)
            self.j.finish(r["id"], "interrupted")
        for r in self.j.runs():
            if self.j.sync_status(r["id"])["pending"]:
                self.schedule_sync(r["id"])
        for r in interrupted:
            if self.j.get_run(r["id"])["config"]["auto_resume"]:
                try:
                    self.start(r["project_id"])
                except Exception:
                    LOG.exception("Could not resume project %s", r["project_id"])
        self.thread = threading.Thread(target=self.maintain, daemon=True, name="field-maintenance")
        self.thread.start()

    def close(self) -> None:
        self.shutdown_event.set()
        if self.thread:
            self.thread.join(5)
        for rid in list(self.active):
            self.stop(rid)
        self.sync_pool.shutdown(wait=True)
        if self.network:
            self.network.close()
        if self.automatic:
            self.automatic.close()

    def schedule_sync(self, rid: str) -> None:
        if rid not in self.sync_jobs or self.sync_jobs[rid].done():
            self.sync_jobs[rid] = self.sync_pool.submit(self.j.sync, rid)

    def maintain(self) -> None:
        # Keep the WAL open without a read transaction. Closing the last SQLite
        # connection otherwise forces checkpoint and file teardown per frame.
        # Each writer keeps its own transaction, synchronous mode and autocheckpoint.
        try:
            keeper = self.j.db.connect()
        except Exception:
            LOG.exception("Could not retain journal connection")
            keeper = None
        try:
            self._maintain_loop()
        finally:
            if keeper is not None:
                keeper.close()

    def _maintain_loop(self) -> None:
        last_retry = -math.inf
        while not self.shutdown_event.wait(0.25):
            sample = self.j.clock.sample()
            now = sample.mono
            with self.lock:
                entries = list(self.active.items())
            for rid, rt in entries:
                try:
                    if rt.get("closing"):
                        continue
                    if rt["logging"] and any(e.health_rules for e in rt["engines"].values()):
                        for cid, status in self.acq.status(rid).items():
                            for rule in rt["engines"][cid].health(status, now):
                                packet = {
                                    "captured_at": sample.utc,
                                    "captured_monotonic": now,
                                    "capture_elapsed_s": now
                                    - rt["run"]["config"]["monotonic_start_s"],
                                    "status": status["state"],
                                    "frame": None,
                                }
                                self.add_event(rt, cid, packet, [], rule)
                    if rt["terminal"] == set(rt["cams"]):
                        self.stop(rid, "error" if rt["failed"] else "complete")
                        continue
                    # Sample even while paused to record clock steps and zone changes.
                    self.j.tick(rid)
                    if now >= rt["next_sync"]:
                        rt["next_sync"] = now + rt["run"]["config"]["sync_seconds"]
                        self.schedule_sync(rid)

                except Exception as exc:
                    rt["error"] = str(exc)
                    LOG.exception("Field maintenance %s", rid)
            if now - last_retry >= 30:
                last_retry = now
                for row in self.j.runs():
                    if row["sync_error"]:
                        self.schedule_sync(row["id"])
            if self.automatic:
                try:
                    self.automatic.poll(sample.utc)
                except Exception:
                    LOG.exception("Field controls")

    def start(self, pid: str, logging_enabled: bool = True) -> Record:
        with self.control:
            cfg = self.j.get(pid)
            mappings = {}
            pins = {}
            cams = {}
            trackers = {}
            engines = {}
            telemetry = {}
            for cam in cfg["cameras"]:
                cid = cam["id"]
                src = self.media.get_record(cam["source_id"])
                pin = {
                    "source_id": src["id"],
                    "source_kind": src["kind"],
                    "source_name": src["name"],
                    "source_sha256": src["sha256"],
                }
                if cam["model_id"]:
                    model = self.registry.get(cam["model_id"])
                    names = [model.metadata.classes[i] for i in range(len(model.metadata.classes))]
                    pin.update(
                        model_id=model.id,
                        model_sha256=model.model_sha256,
                        deployment=model.deployment,
                        metadata_sha256=model.metadata_sha256,
                        metadata=model.metadata.model_dump(mode="json"),
                        countable=model.metadata.countable,
                    )
                    if (cfg["recording"] | cam["recording"])["excel"] and model.metadata.countable:
                        mappings[cid] = names
                pins[cid] = pin
                trackers[cid] = Tracker(cfg["tracking_history"])
                engines[cid] = RuleEngine(cfg["rules"], cfg["regions"], cid)
                with self.j.connection() as c:
                    row = c.execute(
                        "SELECT t.rows_json,a.digest,a.offset_ms,"
                        "COALESCE(f.format,'srt'),g.video_start_utc "
                        "FROM field_telemetry t "
                        "LEFT JOIN field_telemetry_alignment g ON g.source=t.source "
                        "LEFT JOIN field_srt_active a ON t.source=a.source "
                        "LEFT JOIN field_telemetry_format f ON f.source=t.source "
                        "AND f.digest=a.digest WHERE t.source=?",
                        (src["id"],),
                    ).fetchone()
                    baseline = c.execute(
                        "SELECT b.image,b.objects FROM field_baselines b "
                        "JOIN field_baseline_identity i "
                        "ON i.project=b.project AND i.camera=b.camera "
                        "WHERE b.project=? AND b.camera=? AND i.source=? AND i.model IS ?",
                        (pid, cid, src["id"], cam["model_id"]),
                    ).fetchone()
                if baseline:
                    baseline_image = cv2.imdecode(
                        np.frombuffer(baseline[0], np.uint8), cv2.IMREAD_COLOR
                    )
                    if baseline_image is None:
                        raise ValueError("Stored baseline image cannot be decoded.")
                    engines[cid].set_baseline(
                        baseline_image.astype(np.uint8, copy=False),
                        json.loads(baseline[1]),
                    )
                if row:
                    rows = json.loads(row[0])
                    if row[1]:
                        pin["srt" if row[3] == "srt" else "recorded_telemetry"] = {
                            "format": row[3],
                            "video_start_utc": row[4],
                            "text_sha256": row[1],
                            "offset_ms": row[2],
                            "source_id": src["id"],
                        }
                    telemetry[cid] = ([v["start_ms"] for v in rows], rows)
            run = self.j.begin(pid, mappings, pins=pins, logging_enabled=logging_enabled)
            for cam in run["config"]["cameras"]:
                cams[cam["id"]] = cam
            rt: Record = dict(
                run=run,
                cams=cams,
                trackers=trackers,
                engines=engines,
                telemetry=telemetry,
                latest={},
                states={},
                terminal=set(),
                failed=False,
                logging=logging_enabled,
                output=ProjectOutputs(run, self.evidence),
                next_sync=0,
                next_report=0,
                error=None,
                stats={},
                last_spatial=None,
                measurements=[Measurement.model_validate(m) for m in cfg["measurements"]],
            )
            rt["output"].off = not logging_enabled
            with self.lock:
                self.active[run["id"]] = rt
            try:
                self.acq.start(run["id"], run["config"])
            except Exception:
                self.stop(run["id"], "error")
                raise
            return run

    def segment(self, rid: str, cid: str, entry: Record) -> None:
        self.evidence.register_segment(rid, cid, entry)

    def diagnostic(self, rid: str, cid: str, packet: Record) -> None:
        rt = self.active.get(rid)
        probes = self.j.probes.get(rid)
        if probes and rt and rt["logging"]:
            probes.record(cid, packet)

    def capture(self, rid: str, cid: str, packet: Record) -> None:
        rt = self.active.get(rid)
        if rt is None:
            return
        try:
            rt["output"].capture(cid, packet)
            if not rt["cams"][cid].get("model_id"):
                self.spatial_frame(rt, cid, packet, [], False)
        except (OSError, ValueError, cv2.error) as exc:
            rt["error"] = str(exc)
            rt["output"].off = True

    def spatial_frame(
        self, rt: Record, cid: str, p: Record, objects: list[Record], valid: bool
    ) -> Record | None:
        run = rt["run"]
        cam = rt["cams"][cid]
        pin = run["config"]["pins"][cid]
        monotonic = p.get("captured_monotonic")
        clock = "station-monotonic" if monotonic is not None else "station"
        ts = (monotonic if monotonic is not None else p["captured_at"]) * 1000
        if pin["source_kind"] == "video":
            timeline = cam["media_timeline"]
            clock = (
                f"paired-media:{timeline}:{p.get('epoch', 0)}"
                if timeline
                else "independent:" + cam["source_id"]
            )
            pts = p.get("source_ms")
            if pts is None or not math.isfinite(pts):
                self.spatial.disconnect(run["id"], cam["source_id"])
                return None
            ts = float(pts)
        meta = pin.get("metadata", {})
        classes = meta.get("classes", {})
        names = (
            [classes.get(str(i), classes.get(i)) for i in range(len(classes))]
            if pin.get("countable")
            else []
        )
        pair: Record | None = self.spatial.observe(
            run["id"],
            cam["source_id"],
            ts,
            p["width"],
            p["height"],
            objects,
            p["frame"],
            classes=names,
            frame_id=p["frame_id"],
            lens=cam.get("lens"),
            medium=cam.get("optical_medium"),
            frame_utc_s=p.get("captured_at"),
            valid=valid,
            clock=clock,
            model_id=p.get("model_id"),
            record=rt["logging"],
        )
        if pair is not None:
            rt["last_spatial"] = pair
            mapped = {c["source_id"]: c["id"] for c in rt["cams"].values()}
            eligible = all(mapped.get(pair[k]) in run["mappings"] for k in ("left_id", "right_id"))
            signature = (
                pair["profile_id"],
                pair["left_id"],
                pair["right_id"],
                tuple(pair["classes"]),
            )
            if eligible and pair["counts"] is not None:
                rt.setdefault("combined_signature", signature)
            eligible = eligible and pair["recorded"] and rt.get("combined_signature") == signature
            if (
                eligible
                and rt["logging"]
                and (pair["counts"] is not None or "__combined__" in run["mappings"])
            ):
                if "__combined__" not in run["mappings"]:
                    self.j.combined(run["id"], pair["classes"])
                    run["mappings"]["__combined__"] = pair["classes"]
                self.j.observe(
                    run["id"],
                    "__combined__",
                    pair["pair_id"],
                    p["captured_at"],
                    pair["counts"],
                    run,
                    packet=p.copy(),
                )
            if pair["recorded"]:
                rt["output"].spatial(
                    cid,
                    p
                    | {
                        k: pair[k]
                        for k in ("pair_id", "profile_id", "left_frame_id", "right_frame_id")
                    },
                    pair,
                )
        return pair

    def frame(self, rid: str, cid: str, p: Record) -> Record | None:
        rt = self.active.get(rid)
        if not rt:
            return None
        run = rt["run"]
        ts = p["captured_at"]
        mono = p.get("captured_monotonic", ts)
        cam = rt["cams"][cid]
        rec = cam["recording"]
        valid = p.get("status") == "ok"
        if not valid:
            rt["engines"][cid].reset_interval()
        objects = rt["trackers"][cid].update(p["objects"], mono) if valid else []
        if valid and p["details"].get("pose"):
            last = rt["latest"].get(cid)
            measure_pose(p, objects, last[0] if last else None)
        counts = p.get("counts") if valid else None
        classes = run["mappings"].get(cid, [])
        # A pause can race with tracking and analytics. The journal owns admission.
        # Do not sample the new logging state again for this frame's detail row.
        record_prediction = rt["logging"]
        if record_prediction:
            values = (
                [counts[n] for n in classes]
                if counts is not None and all(n in counts for n in classes)
                else None
            )
            admitted = self.j.observe(rid, cid, p["frame_id"], ts, values, run, packet=p)
            if run["config"].get("schedule_version") == 2:
                record_prediction = admitted
        if cid in rt["telemetry"] and p.get("source_ms") is not None:
            starts, rows = rt["telemetry"][cid]
            i = bisect.bisect_right(starts, p["source_ms"]) - 1
            if i >= 0 and p["source_ms"] <= rows[i]["end_ms"]:
                p["telemetry"] = rows[i]
        spatial_started = self.j.clock.monotonic()
        pair = self.spatial_frame(rt, cid, p, objects, valid)
        p["spatial_ms"] = (self.j.clock.monotonic() - spatial_started) * 1000
        p["track_db_ms"] = 0.0
        details = dict(p["details"])
        if p.get("task") == "anomaly" and cam.get("anomaly_class"):
            details["anomaly_score"] = details.get("scores", {}).get(cam["anomaly_class"], 0)
        if pair and pair["objects"]:
            details["spatial_displacement_m"] = max(
                obj.get("displacement_m", 0) for obj in pair["objects"]
            )
        if valid:
            rt["latest"][cid] = (p, objects)
            stats = rt["stats"].setdefault(
                cid,
                dict(
                    observations=0,
                    detections=0,
                    unique_tracks=0,
                    visible=0,
                    confidence_bins=[0] * 10,
                    counts={},
                    mean_speed_px_s=0,
                ),
            )
            if "pose" in details:
                stats["pose"] = details["pose"]
            # Keep the lifetime identity count in SQLite and only active tracks in memory.
            if objects and rt["logging"]:
                track_started = self.j.clock.monotonic()
                with self.j.connection() as c:
                    for o in objects:
                        inserted = c.execute(
                            "INSERT OR IGNORE INTO field_track_ids VALUES(?,?,?)",
                            (rid, cid, str(o["track_id"])),
                        ).rowcount
                        stats["unique_tracks"] += inserted
                p["track_db_ms"] = (self.j.clock.monotonic() - track_started) * 1000
            for o in objects:
                stats["confidence_bins"][min(9, max(0, int(o["score"] * 10)))] += 1
            stats.update(
                observations=stats["observations"] + 1,
                detections=stats["detections"] + len(objects),
                visible=len(objects),
                counts=counts,
                mean_speed_px_s=sum(o["speed_px_s"] for o in objects) / max(1, len(objects)),
            )
            stats.update(
                measure(
                    objects,
                    details,
                    p["width"],
                    p["height"],
                    rt["engines"][cid].regions,
                    rt["measurements"],
                    rt["engines"][cid].exclusions,
                )
            )
            for rule in (
                rt["engines"][cid].evaluate(
                    objects, mono, p["width"], p["height"], details, p["frame"]
                )
                if rt["logging"]
                else []
            ):
                self.add_event(rt, cid, p, objects, rule)
            if rt["engines"][cid].scene_results:
                stats["scene_comparisons"] = dict(rt["engines"][cid].scene_results)
            trigger = (
                (rec["mode"] == "detection" and bool(objects))
                or (
                    rec["mode"] == "uncertainty"
                    and any(
                        o["score"] < min(1, cam["confidence_threshold"] + 0.15) for o in objects
                    )
                )
                or (rec["mode"] == "anomaly" and details.get("anomaly_score", 0) > 0.5)
            )
            if trigger:
                rt["output"].trigger(cid, mono, rec["mode"])
        if record_prediction and rec["predictions"]:
            record = {
                k: p.get(k)
                for k in (
                    "source_ms",
                    "model_id",
                    "status",
                    "counts",
                    "details",
                    "width",
                    "height",
                    "telemetry",
                    "provider",
                    "latency_ms",
                    "capture_elapsed_s",
                    "inference_start_s",
                    "inference_end_s",
                    "queue_ms",
                    "compute_wait_ms",
                    "published_s",
                    "published_utc",
                    "eligibility",
                    "prediction_db_ms",
                )
            }
            record["objects"] = objects
            write_started = self.j.clock.monotonic()
            with self.j.connection() as c:
                c.execute(
                    "INSERT OR IGNORE INTO field_predictions VALUES(?,?,?,?,?)",
                    (rid, cid, str(p["frame_id"]), ts, json.dumps(record)),
                )
            p["prediction_write_ms"] = (self.j.clock.monotonic() - write_started) * 1000
        return {"objects": objects}

    def add_event(
        self, rt: Record, cid: str, p: Record, objects: list[Record], rule: Record
    ) -> str:
        rid = rt["run"]["id"]
        if "time" in rule:
            rule = rule | {"time": p["captured_at"]}
        eid = self.evidence.add(rid, cid, p, rule, objects)
        if rt["logging"]:
            rt["output"].trigger(
                cid, p.get("captured_monotonic", p["captured_at"]), str(rule["name"])
            )
        if self.network:
            self.network.event(eid, rule | {"captured_at": p["captured_at"]})
        return eid

    def mark(self, rid: str, cid: str, kind: str, baseline: bool = False) -> str:
        rt = self.active[rid]
        if cid not in rt["latest"]:
            raise ValueError("No valid inference image available.")
        packet, objects = rt["latest"][cid]
        if baseline:
            ok, b = cv2.imencode(".png", packet["frame"])
            if not ok:
                raise ValueError("Unable to store baseline.")
            with self.j.connection() as c:
                c.execute(
                    "INSERT OR REPLACE INTO field_baselines VALUES(?,?,?,?)",
                    (rt["run"]["project_id"], cid, b.tobytes(), json.dumps(objects)),
                )
                import hashlib

                digest = hashlib.sha256(packet["frame"].tobytes()).hexdigest()
                c.execute(
                    "INSERT OR IGNORE INTO field_reference_images VALUES(?,?)",
                    (digest, b.tobytes()),
                )
                cam = rt["cams"][cid]
                c.execute(
                    "INSERT OR REPLACE INTO field_baseline_identity VALUES(?,?,?,?)",
                    (rt["run"]["project_id"], cid, cam["source_id"], cam["model_id"]),
                )
            rt["engines"][cid].set_baseline(packet["frame"], objects)
        return self.add_event(rt, cid, packet, objects, {"name": kind, "severity": "info"})

    def state(self, rid: str, cid: str, state: str, detail: str | None) -> None:
        rt = self.active.get(rid)
        if not rt:
            return
        with self.lock:
            rt["states"][cid] = {"state": state, "detail": detail}
            self.j.camera_state(rt["run"], cid, state, detail)
            if state in ("reconnecting", "disconnected", "error", "failed", "stopped"):
                rt["latest"].pop(cid, None)
                rt["engines"][cid].reset_interval()
                self.spatial.disconnect(rid, rt["cams"][cid]["source_id"])
            if state in ("completed", "error", "failed", "stopped"):
                rt["failed"] |= state in ("error", "failed")
                rt["terminal"].add(cid)

    def summarize(self, rid: str, *, compact: bool = False) -> Record:
        run = self.j.get_run(rid)
        with self.j.connection() as c:
            row = c.execute("SELECT data FROM field_run_status WHERE run=?", (rid,)).fetchone()
            timing = timing_summary(c, run)
            outputs = (
                []
                if compact
                else [
                    dict(r)
                    for r in c.execute(
                        "SELECT * FROM field_outputs WHERE run=? ORDER BY rowid", (rid,)
                    )
                ]
            )
        rt = self.active.get(rid)
        data = json.loads(row[0]) if row else {}
        if rt:
            data.update(
                cameras=self.acq.status(rid, compact=compact),
                analytics=rt["stats"],
                error=rt["error"],
                logging=rt["logging"],
            )
        return run | data | {"sync": self.j.sync_status(rid), "outputs": outputs, "timing": timing}

    def set_logging(self, rid: str, enabled: bool) -> None:
        rt = self.active[rid]
        if enabled == rt["logging"]:
            if enabled:
                self.acq.resume_recording(rid)
            return
        if not enabled:
            self.stop_recording(rid)
            return
        self.j.logging(rid, True)
        self.acq.resume_recording(rid)
        rt["output"].off = False
        rt["logging"] = True

    def stop_recording(self, rid: str) -> None:
        rt = self.active[rid]
        rt["logging"] = False
        self.j.logging(rid, False)
        self.acq.stop_recording(rid)
        rt["output"].close()
        self.j.sync(rid)

    def stop(self, rid: str, status: str = "stopped") -> None:
        with self.control:
            rt = self.active.get(rid)
            if not rt:
                return
            rt["closing"] = True
            self.j.request_stop(rt["run"], close_admission=lambda: self.acq.close_admission(rid))
            try:
                self.acq.stop(rid)
                stats = self.acq.status(rid)
            except KeyError:
                stats = {}
            try:
                rt["output"].close()
            except (OSError, cv2.error) as exc:
                rt["error"] = str(exc)
            with self.j.connection() as c:
                c.execute(
                    "INSERT OR REPLACE INTO field_run_status VALUES(?,?)",
                    (
                        rid,
                        json.dumps(
                            dict(
                                cameras=stats,
                                analytics=rt["stats"],
                                error=rt["error"],
                                logging=False,
                            )
                        ),
                    ),
                )
            self.spatial.end_run(rid)
            self.j.seal(rt["run"])
            self.j.sync(rid)
            self.j.finish(rid, status)
            with self.lock:
                self.active.pop(rid, None)
