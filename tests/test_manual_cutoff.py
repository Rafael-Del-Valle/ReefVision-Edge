"""Manual-stop races observed on the registered ReefPose video control."""

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook
from tests.fixtures.build_task_model import build_task_model
from tests.fixtures.build_video import build_mjpeg_video
from tests.test_field_timing import SimulatedClock, setup

from reefvision_edge.acquisition import AcquisitionService
from reefvision_edge.app import create_app
from reefvision_edge.config import Settings
from reefvision_edge.sources import SourceFrame


@pytest.mark.parametrize("pause_during_timestamp", [False, True])
def test_stop_closes_admission_before_journal_commit(tmp_path, monkeypatch, pause_during_timestamp):
    app = create_app(Settings(data_dir=tmp_path / "isolated"))
    station = app.state.field
    clock = SimulatedClock()
    station.j.clock = station.acq.clock = clock
    release, pending, done = threading.Event(), threading.Event(), threading.Event()
    first = threading.Event()
    received = []
    original_capture = station.acq.on_capture
    original_diagnostic = station.acq.on_diagnostic
    sample = clock.sample
    suspended = None

    def timestamp():
        if threading.current_thread() is suspended and not release.is_set():
            pending.set()
            assert release.wait(10)
        return sample()

    def frames(worker):
        nonlocal suspended
        try:
            clock.elapsed = 0.125
            yield SourceFrame(0, 0, np.full((48, 64, 3), 42, np.uint8))
            assert first.wait(10)
            if pause_during_timestamp:
                suspended = threading.current_thread()
            else:
                pending.set()
                assert release.wait(10)
            yield SourceFrame(1, 125, np.full((48, 64, 3), 90, np.uint8))
        finally:
            done.set()

    def observe(rid, cid, packet):
        received.append(packet["capture_elapsed_s"])
        original_capture(rid, cid, packet)

    def diagnostic(rid, cid, packet):
        original_diagnostic(rid, cid, packet)
        if packet.get("annotation_output_ms") is not None:
            first.set()

    request_stop = station.j.request_stop

    def delayed_commit(*args, **kwargs):
        request_stop(*args, **kwargs)
        clock.elapsed += 0.0115
        release.set()
        assert done.wait(5)

    monkeypatch.setattr(clock, "sample", timestamp)
    monkeypatch.setattr(station.j, "request_stop", delayed_commit)
    monkeypatch.setattr(station.acq, "on_capture", observe)
    monkeypatch.setattr(station.acq, "on_diagnostic", diagnostic)
    monkeypatch.setattr("reefvision_edge.acquisition.CameraWorker.source_frames", frames)
    with TestClient(app, base_url="http://127.0.0.1") as api:
        model_file, meta = build_task_model(tmp_path, "detection")
        with model_file.open("rb") as stream:
            model = app.state.model_registry.register(stream, model_file.name, meta)
        path = build_mjpeg_video(tmp_path / "controlled.avi", frame_count=4, fps=8)
        with path.open("rb") as stream:
            video = app.state.media_store.import_video(stream, path.name)
        project = (
            api.post(
                "/api/projects",
                json={
                    "name": "Cutoff test",
                    "logging_seconds": 0,
                    "excel_dir": str(tmp_path),
                    "video_dir": str(tmp_path),
                    "recording": {"raw": True, "annotated": True, "fps": 8, "codec": "MJPG"},
                    "cameras": [
                        {
                            "id": "A",
                            "name": "A",
                            "source_id": video.id,
                            "model_id": model.id,
                            "compute": "cpu",
                        }
                    ],
                },
            )
            .raise_for_status()
            .json()
        )
        rid = api.post(f"/api/projects/{project['id']}/start").raise_for_status().json()["id"]
        try:
            assert pending.wait(10), station.summarize(rid)
            clock.elapsed = 0.25
            station.stop(rid)
        finally:
            release.set()
        book = load_workbook(next(tmp_path.glob("*_Data.xlsx")), read_only=True)
        try:
            rows = list(book["A"].values)
            assert len(rows) == 2
            assert all(isinstance(n, (float, int)) for n in rows[1][1:])
        finally:
            book.close()
        journals = list(tmp_path.glob("*.frames.jsonl"))
        assert len(journals) == 2
        for path in journals:
            packets = [json.loads(line) for line in path.read_text().splitlines()]
            assert [p["capture_elapsed_s"] for p in packets] == [0.125]
        assert received == [0.125]
        assert station.summarize(rid)["timing"]["elapsed_s"] == pytest.approx(0.25)


def test_manual_cutoff_signals_all_producers_and_cannot_extend_a_run(tmp_path):
    journal, run, clock = setup(tmp_path, cameras=("A", "B"))
    workers = {k: SimpleNamespace(stopped=threading.Event()) for k in ("A", "B")}
    station = SimpleNamespace(runs={run["id"]: workers})
    sample = clock.sample

    def check_before_clock():
        assert all(w.stopped.is_set() for w in workers.values())
        return sample()

    clock.sample = check_before_clock
    for elapsed in (3.125, 18):
        clock.elapsed = elapsed
        journal.request_stop(
            run, close_admission=lambda: AcquisitionService.close_admission(station, run["id"])
        )
    with journal.connection() as c:
        boundaries = c.execute(
            "SELECT elapsed_s FROM field_timing_events WHERE run=? AND state='acquisition_stopped'",
            (run["id"],),
        )
        assert [r[0] for r in boundaries] == [3.125]
