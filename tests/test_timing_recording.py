"""Exercise the station pipeline with controlled delivery and real local CPU inference."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from tests.fixtures.build_task_model import build_task_model
from tests.fixtures.build_video import build_mjpeg_video
from tests.test_field_timing import ORIGIN, SimulatedClock, publish, read, setup

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings
from reefvision_edge.field_events import Evidence
from reefvision_edge.field_outputs import ProjectOutputs
from reefvision_edge.recording_review import describe, locate, segment_page
from reefvision_edge.session_audit import audit
from reefvision_edge.sources import SourceFrame


def test_timed_recordings_keep_utc_across_steps_and_verify_workbooks(tmp_path):
    from scripts.export_scientific_workbook import export

    j, run, clock = setup(
        tmp_path,
        recording=dict(
            codec="MJPG",
            fps=4,
            timelapse=True,
            timelapse_seconds=1,
            combined=True,
            events=True,
            pre_seconds=1,
            post_seconds=1,
        ),
    )
    rid = run["id"]
    outputs = ProjectOutputs(run, Evidence(j))
    utc = []
    for n in range(21):
        clock.elapsed = n / 4
        if n == 6:
            clock.correction += 7.347034
        if n == 10:
            clock.correction -= 12
        utc.append(clock.utc(clock.elapsed))
        packet = dict(
            frame=np.full((48, 64, 3), n * 10, np.uint8),
            frame_id=n,
            captured_at=utc[n],
            capture_elapsed_s=clock.elapsed,
            captured_monotonic=clock.monotonic(),
        )
        outputs.capture("A", packet)
        if n == 8:
            outputs.trigger("A", clock.monotonic(), "controlled")
        publish(j, run, clock, n, clock.elapsed, [n])
        j.tick(rid)
    outputs.close()
    j.request_stop(run)
    clock.elapsed = 9
    j.seal(run)
    assert j.sync(rid)["pending"] == 0
    clock.elapsed = 25
    j.finish(rid, "complete")
    rows = read(j, run)
    assert [r["ts"] for r in rows] == utc[4::4]
    assert [json.loads(r["counts"])[0] for r in rows] == [4, 8, 12, 16, 20]
    with j.connection() as c:
        page = segment_page(c, rid, 0, 10)
        assert {v["kind"]: v["frames"] for v in page} == {
            "timelapse": 6,
            "combined": 21,
            "event_controlled": 9,
        }
        item = describe(c, run, next(v["id"] for v in page if v["kind"] == "combined"))
        assert item["capture_start"] == min(utc)
        assert item["capture_end"] == max(utc)
        assert locate(item, utc[15])["frame"] == 15
        assert locate(item, utc[15], "15")["match"] == "source frame"
        frames = [json.loads(line) for line in Path(item["ledger"]).read_text().splitlines()]
        assert [f["captured_at"] for f in frames] == utc
        assert [f["source_frames"]["A"]["captured_at"] for f in frames] == utc
        assert [f["presentation_monotonic"] for f in frames] == [ORIGIN + n / 4 for n in range(21)]
        assert not any(f["held"] for f in frames)
    book = load_workbook(run["workbook"], read_only=True)
    try:
        assert [r[1] for r in list(book.active.values)[1:]] == [4, 8, 12, 16, 20]
        assert json.loads(book.properties.description)["delay_s"] == 0.25
    finally:
        book.close()
    path = tmp_path / "report.xlsx"
    export(j.db.path, rid, path)
    book = load_workbook(path, read_only=True)
    try:
        assert [r[3] for r in list(book["Observation Timing"].values)[1:]] == ["valid_nonzero"] * 5
        assert [r[3] for r in list(book["Clock Changes"].values)[1:]] == ["anchor", "jump", "jump"]
    finally:
        book.close()
    report = audit(j.db.path, rid)
    assert report["status"] == "passed", report
    assert report["decoded_frames"] == 36
    assert report["timing"]["clock_jumps"] == 2
    assert report["timing"]["elapsed_s"] == 5
    assert report["cameras"]["A"]["outcomes"] == {"valid_nonzero": 5}
    with j.connection() as c:
        c.execute("UPDATE field_observation_timing SET status='valid_zero' WHERE observation_id=1")
    report = audit(j.db.path, rid)
    assert report["status"] == "failed" and "eligible prediction" in report["errors"][0]


def test_station_publishes_full_timing_through_http_and_decodable_clips(tmp_path, monkeypatch):
    app = create_app(Settings(data_dir=tmp_path / "station"))
    clock = SimulatedClock()
    station = app.state.field
    station.j.clock = station.acq.clock = clock
    complete = threading.Event()
    inferred = threading.Event()
    original = station.acq.on_diagnostic
    pipeline = []

    def diagnostic(rid, cid, packet):
        original(rid, cid, packet)
        if packet.get("annotation_output_ms") is not None:
            pipeline.append(packet)
            inferred.set()

    def simulated_frames(worker):
        for n in range(25):
            if n == 8:
                clock.correction = 7.347034
            elif n == 15:
                clock.correction = -4
            clock.elapsed = n / 8
            inferred.clear()
            yield SourceFrame(n, 125 * n, np.full((48, 64, 3), n, np.uint8))
            if not inferred.wait(4):
                raise RuntimeError(f"Frame {n} did not reach publication")
        complete.set()

    monkeypatch.setattr("reefvision_edge.acquisition.CameraWorker.source_frames", simulated_frames)
    monkeypatch.setattr(station.acq, "on_diagnostic", diagnostic)
    with TestClient(app, base_url="http://127.0.0.1") as api:
        model_file, meta = build_task_model(tmp_path, "detection")
        with model_file.open("rb") as stream:
            model = app.state.model_registry.register(stream, model_file.name, meta)
        path = build_mjpeg_video(tmp_path / "controlled.avi", frame_count=25, fps=8)
        with path.open("rb") as stream:
            video = app.state.media_store.import_video(stream, path.name)
        project = api.post(
            "/api/projects",
            json={
                "name": "Controlled recording",
                "excel_dir": str(tmp_path),
                "video_dir": str(tmp_path),
                "recording": {
                    "raw": True,
                    "annotated": True,
                    "predictions": True,
                    "fps": 8,
                    "codec": "MJPG",
                },
                "cameras": [
                    {
                        "id": "A",
                        "name": "A",
                        "source_id": video.id,
                        "model_id": model.id,
                        "compute": "cpu",
                        "operating_profile": "maximum_accuracy",
                    }
                ],
            },
        ).json()
        run = api.post(f"/api/projects/{project['id']}/start").json()
        rid = run["id"]
        base = f"/api/projects/runs/{rid}"
        assert complete.wait(8), station.summarize(rid)
        end = time.monotonic() + 6
        while time.monotonic() < end and station.j.get_run(rid)["status"] == "running":
            time.sleep(0.05)
        data = api.get(base + "?compact=true").json()
        assert data["status"] == "complete", data
        assert data["timing"]["clock_jumps"] == 2
        assert data["timing"]["elapsed_s"] == 3
        response = api.get(base + "/timing.ndjson?frames=true")
        assert response.is_success
        records = [json.loads(line) for line in response.iter_lines()]
        admissions = [r for r in records if r["record"] == "prediction"]
        captures = [r for r in records if r["record"] == "capture"]
        assert len(admissions) == len(captures) == 25
        assert len(pipeline) == 25
        assert all(
            p["inference_end_s"] <= p["callback_start_s"] <= p["published_s"] <= p["callback_end_s"]
            and p["callback_ms"] >= p["prediction_write_ms"] >= 0
            and p["spatial_ms"] >= 0
            and p["track_db_ms"] >= 0
            for p in pipeline
        )
        assert all(
            r["capture_elapsed_s"]
            <= r["inference_start_s"]
            <= r["inference_end_s"]
            <= r["published_s"]
            and r["compute_wait_ms"] >= 0
            and r["queue_ms"] >= 0
            for r in admissions
        )
        assert all(
            r["prediction_db_ms"] >= 0
            and r["capture_output_ms"] >= 0
            and r["annotation_output_ms"] >= 0
            for r in captures
        )
        assert len([r for r in records if r["record"] == "observation"]) == 3
        assert api.get(base + "/review/summary").json()["finalized_video_bytes_per_hour"] > 0
        clips = api.get(base + "/review/segments").json()
        assert len(clips) == 2 and all(r["frames"] == 25 for r in clips)
        timeline = api.get(base + "/review/segments/" + clips[0]["id"] + "/timeline").json()
        assert [r["elapsed_s"] for r in timeline["items"]] == [1, 2, 3]
        report = audit(station.j.db.path, rid)
        assert report["status"] == "passed", report
        assert report["cameras"]["A"]["valid"] == 3
        assert report["decoded_frames"] == 50


def test_uncertain_utc_boundary_is_marked_and_never_corrected_afterward(tmp_path):
    journal, run, clock = setup(tmp_path)
    rid = run["id"]
    clock.elapsed = 0.7
    publish(journal, run, clock, 1, 0.65, [2])
    clock.elapsed = 1.5
    clock.correction = 7.347034
    journal.tick(rid)
    initial = read(journal, run)[0]
    assert initial["clock_uncertain"] == 1
    assert initial["ts"] == pytest.approx(run["started"] + 1, abs=1e-6)
    clock.correction = -20
    clock.elapsed = 3
    journal.finish(rid, "complete")
    assert read(journal, run)[0] == initial
