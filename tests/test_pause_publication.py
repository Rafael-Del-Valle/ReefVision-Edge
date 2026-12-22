"""A frame spanning a logging transition gets exactly one recording decision."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from tests.test_field_timing import ORIGIN, setup

from reefvision_edge.field_events import Evidence
from reefvision_edge.field_service import FieldStation


@pytest.mark.parametrize("boundary", ["after_admission", "before_admission", "resume"])
def test_detailed_prediction_follows_committed_publication(tmp_path, monkeypatch, boundary):
    enabled = boundary != "resume"
    journal, run, clock = setup(tmp_path, enabled=enabled)
    rid = run["id"]
    station = object.__new__(FieldStation)
    station.j = journal
    station.evidence = Evidence(journal)
    station.acq = MagicMock()
    clock.elapsed = 45.017
    rt = dict(
        logging=enabled,
        run=run,
        cams={"A": {"recording": {"predictions": True, "mode": "continuous"}}},
        trackers={"A": SimpleNamespace(update=lambda objects, when: objects)},
        telemetry={},
        latest={},
        stats={},
        output=MagicMock(),
        engines={
            "A": SimpleNamespace(
                regions=[], exclusions=[], evaluate=lambda *args: [], scene_results={}
            )
        },
        measurements={},
    )
    station.active = {rid: rt}
    original = journal.observe

    def intercept(*args, **kwargs):
        if boundary == "before_admission":
            station.stop_recording(rid)
        return original(*args, **kwargs)

    def between_writes(*args):
        clock.elapsed = 45.026
        if boundary == "after_admission":
            station.stop_recording(rid)
        elif boundary == "resume":
            station.set_logging(rid, True)

    monkeypatch.setattr(journal, "observe", intercept)
    station.spatial_frame = between_writes
    packet = dict(
        captured_at=clock.utc(45.010),
        captured_monotonic=ORIGIN + 45.010,
        status="ok",
        counts={"Polyp": 0},
        objects=[],
        details={},
        frame_id=358,
        frame=None,
        width=96,
        height=64,
    )
    station.frame(rid, "A", packet)
    with journal.connection() as conn:
        timed = conn.execute("SELECT frame, eligibility FROM field_timed_frames").fetchall()
        predictions = conn.execute("SELECT frame, data FROM field_predictions").fetchall()
        assert [r[0] for r in timed] == (["358"] if boundary == "after_admission" else [])
        assert [r[0] for r in predictions] == [r[0] for r in timed]
        if timed:
            assert timed[0][1] == "partial_interval"
            assert json.loads(predictions[0][1])["counts"] == {"Polyp": 0}
        assert not conn.execute("SELECT 1 FROM field_observations WHERE slot='46'").fetchone()
