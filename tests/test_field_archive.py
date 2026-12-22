import csv
import json
from pathlib import Path

import pytest

from reefvision_edge.db import Database
from reefvision_edge.field_archive import camera_report, export_partitions
from reefvision_edge.field_journal import Journal, Project


@pytest.fixture
def session(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    db.initialize()
    journal = Journal(db)
    project = Project(
        name="Archive",
        cameras=[dict(id="near", name="Near", source_id="v", model_id="m")],
        video_dir=str(tmp_path),
        excel_dir=str(tmp_path),
        logging_seconds=0,
    )
    run = journal.begin(journal.save(project)["id"], {"near": ["polyp"]}, now=1000)
    for frame, elapsed, counts in [(1, 0, [0]), (2, 3601, None), (3, 86401, [1])]:
        journal.observe(run["id"], "near", str(frame), 1000 + elapsed, counts)
    return journal, run["id"]


def test_final_partition_replay_and_damage(session):
    j, rid = session
    with pytest.raises(ValueError, match="Stop"):
        export_partitions(j, rid, "hour", "csv")
    j.finish(rid, "stopped")
    result = export_partitions(j, rid, "hour", "csv")
    folder = Path(result["manifest"]).parent
    manifest = json.loads(Path(result["manifest"]).read_bytes())
    assert manifest["rows"] == 3 and len(manifest["parts"]) == 3
    files = [folder / p["file"] for p in manifest["parts"]]
    original = files[0].stat().st_mtime_ns
    values = []
    for f in files:
        with f.open(encoding="utf8", newline="") as stream:
            values.extend(row["counts_json"] for row in csv.DictReader(stream))
    assert values == ["[0]", "", "[1]"]
    files[-1].unlink()
    export_partitions(j, rid, "hour", "csv")
    assert files[-1].is_file() and files[0].stat().st_mtime_ns == original
    files[0].write_bytes(b"foreign change")
    with pytest.raises(ValueError, match="differ"):
        export_partitions(j, rid, "hour", "csv")
    assert files[0].read_bytes() == b"foreign change"
    assert export_partitions(j, rid, "day", "csv")["parts"] == 2


def test_no_false_camera_pass(session):
    j, rid = session
    j.finish(rid, "stopped")
    report = camera_report(j, rid)
    assert not report["cameras"]["near"]["verified_sample"]
    assert report["hardware_approval"] is False


def test_unsafe_path_and_format_rejected(session):
    j, rid = session
    j.finish(rid, "stopped")
    with pytest.raises(ValueError):
        export_partitions(j, rid, "month", "csv")
    with pytest.raises(ValueError):
        export_partitions(j, rid, "day", "../../x")


def test_sample_has_explicit_start_and_stops_on_interruption(session, monkeypatch):
    from reefvision_edge.station_checks import sample

    j, rid = session
    j.finish(rid, "stopped")
    cfg = j.get_run(rid)["config"]
    project = Project.model_validate({k: v for k, v in cfg.items() if k in Project.model_fields})

    class Station:
        stopped = False

        def __init__(self):
            self.active = {}
            self.j = j

        def start(self, pid):
            assert j.get(pid)["recording"]["raw"]
            assert not j.get(pid)["auto_resume"]
            return {"id": rid}

        def stop(self, identifier):
            assert identifier == rid
            self.stopped = True

    station = Station()

    def interrupt(_):
        raise RuntimeError("interrupted")

    monkeypatch.setattr("reefvision_edge.station_checks.wait_sample", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        sample(station, project)
    assert station.stopped
    assert not j.get(cfg["id"])["recording"]["raw"]


def test_projection_and_retention_are_advisory():
    from reefvision_edge.station_checks import projection

    assert projection(1000, 4000, 1000, 2, 1) == {"hours_left": 3, "review_due": True}
    assert projection(None, 1000, 500, 2, 0) == {"hours_left": None, "review_due": False}
