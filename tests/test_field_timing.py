"""Fault injection uses simulated clocks and private, temporary journals."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

import pytest

from reefvision_edge.db import Database
from reefvision_edge.field_journal import SCHEMA, Journal, Project
from reefvision_edge.field_timing import FrameDiagnostics, Stamp
from reefvision_edge.sources import NewestFrameQueue

ORIGIN = 512.0
UTC_START = 1797108389.304323


@dataclass
class SimulatedClock:
    elapsed: float = 0.0
    correction: float = 0.0
    offset: int = -18000

    def monotonic(self):
        return ORIGIN + self.elapsed

    def utc(self, seconds):
        return UTC_START + seconds + self.correction

    def sample(self):
        return Stamp(self.monotonic(), self.utc(self.elapsed), self.offset)


def setup(tmp_path, cameras=("A",), enabled=True, **options):
    db = Database(tmp_path / "test.sqlite")
    db.initialize()
    clock = SimulatedClock()
    journal = Journal(db, clock=clock)
    project = journal.save(
        Project(
            name="Monotonic science",
            video_dir=str(tmp_path),
            excel_dir=str(tmp_path),
            cameras=[dict(id=cam, name=cam, source_id=cam) for cam in cameras],
            **options,
        )
    )
    run = journal.begin(project["id"], {cam: ["Polyp"] for cam in cameras}, logging_enabled=enabled)
    return journal, run, clock


def publish(journal, run, clock, frame, capture, counts, camera="A", **fields):
    packet = dict(captured_monotonic=ORIGIN + capture, **fields)
    journal.observe(run["id"], camera, frame, clock.utc(capture), counts, run, packet=packet)
    return packet


def read(journal, run):
    with journal.connection() as con:
        return [
            dict(row)
            for row in con.execute(
                """SELECT o.*,t.* FROM field_observations o
               JOIN field_observation_timing t ON t.observation_id=o.id
               WHERE o.run=? ORDER BY o.id""",
                (run["id"],),
            )
        ]


@pytest.mark.parametrize(
    ("offset", "expected"),
    [(-0.000001, True), (0.0, True), (0.000001, False), (0.00425115, False)],
)
def test_stop_bounds_inference_publication_separately_from_capture(tmp_path, offset, expected):
    journal, run, clock = setup(tmp_path)
    stop = 90.05793085
    capture = 90.05755250
    # A camera packet may already be in inference when the stop transaction commits.
    if offset >= 0:
        clock.elapsed = stop
        journal.request_stop(run)
    clock.elapsed = stop + offset
    packet = dict(captured_monotonic=ORIGIN + capture)
    admitted = journal.observe(
        run["id"], "A", 718, clock.utc(capture), [0], run, packet=packet
    )
    if offset < 0:
        clock.elapsed = stop
        journal.request_stop(run)
    assert admitted is expected
    with journal.connection() as con:
        frames = con.execute(
            "SELECT frame, published_s FROM field_timed_frames WHERE run=?", (run["id"],)
        ).fetchall()
        assert len(frames) == int(expected)
        if expected:
            assert frames[0][0] == "718"
            assert frames[0][1] <= ORIGIN + stop - ORIGIN
        assert con.execute("SELECT count(*) FROM field_observations").fetchone()[0] == 0


def test_finalizing_one_slot_does_not_scan_session_history(tmp_path):
    from reefvision_edge.field_timing import finalize

    j, run, clock = setup(tmp_path)
    clock.elapsed = 0.85
    publish(j, run, clock, 1, 0.8, [4])
    clock.elapsed = 0.95
    publish(j, run, clock, 2, 0.9, [7])
    with j.connection() as con:
        # Same camera and run, but no other frame is eligible for this slot.
        columns = [row[1] for row in con.execute("PRAGMA table_info(field_timed_frames)")]
        fields = {"frame": "'other-' || n", "slot": "n + 1", "counts": "NULL"}
        projection = ", ".join(fields.get(k, k) for k in columns)
        con.execute(
            "WITH RECURSIVE ids(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM ids WHERE n<10000) "
            f"INSERT INTO field_timed_frames SELECT {projection} FROM field_timed_frames "
            "CROSS JOIN ids WHERE frame='1'"
        )
        assert con.execute("SELECT COUNT(*) FROM field_timed_frames").fetchone()[0] == 10002
        steps = []
        con.set_progress_handler(lambda: steps.append(1), 1000)
        try:
            finalize(con, run, 1.5)
        finally:
            con.set_progress_handler(None, 0)
        assert len(steps) < 10, "Finalization scanned unrelated slots"
    (observation,) = read(j, run)
    assert observation["frame"] == "2" and json.loads(observation["counts"]) == [7]


def test_forward_backward_dst_slew_and_poll_stall(tmp_path):
    j, run, clock = setup(tmp_path, ("A", "B"))
    rid = run["id"]
    for slot in range(1, 19):
        if slot == 3:
            clock.correction += 7.347034
        elif slot == 6:
            clock.correction -= 11.5
        elif slot == 8:
            clock.offset += 3600
        elif slot == 9:
            clock.offset += 8 * 3600
        elif slot >= 10:
            clock.correction += 0.003
        clock.elapsed = slot - 0.1
        publish(j, run, clock, slot, clock.elapsed - 0.04, [0])
        publish(j, run, clock, slot, clock.elapsed - 0.01, [2], "B")
        if slot not in range(5, 13):
            j.tick(rid)
            j.tick(rid)
    clock.elapsed = 18.25
    j.tick(rid)
    j.finish(rid, "stopped")
    rows = read(j, run)
    assert len(rows) == 36
    assert len({(r["camera"], r["slot"]) for r in rows}) == 36
    assert all(r["elapsed_s"] == int(r["slot"]) for r in rows)
    assert all(r["camera_skew_ms"] == pytest.approx(30) for r in rows)
    assert all(r["counts"] == ("[0]" if r["camera"] == "A" else "[2]") for r in rows)
    assert rows[4]["ts"] - rows[2]["ts"] == pytest.approx(8.347034, abs=1e-6)
    assert rows[10]["ts"] < rows[8]["ts"]
    with j.connection() as c:
        history = c.execute("SELECT * FROM field_clock_samples ORDER BY id").fetchall()
        assert [r["delta_s"] for r in history if r["kind"] == "jump"] == pytest.approx(
            [7.347034, -11.5]
        )
        assert sum(r["kind"] == "adjustment" for r in history) == 9
        assert sum(r["zone_change"] for r in history) == 2
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_policy_availability_expiration_and_delayed_admission(tmp_path):
    j, run, clock = setup(tmp_path, freshness_seconds=0.3)
    rid = run["id"]
    clock.elapsed = 1.1
    j.tick(rid)
    assert not j.observations(rid)
    publish(j, run, clock, 1, 1.0, [0])
    publish(j, run, clock, 1, 1.0, [5])
    clock.elapsed = 2.0
    publish(j, run, clock, 2, 1.9, [2])
    publish(j, run, clock, 3, 1.95, None, status="failed")
    clock.elapsed = 3
    publish(j, run, clock, 4, 2.1, [3])
    clock.elapsed = 4.251
    assert publish(j, run, clock, 5, 3.95, [4])["eligibility"] == "late"
    clock.elapsed = 5
    publish(j, run, clock, 6, 4.9, None, status="warming")
    clock.elapsed = 5.9
    j.probes[rid].record(
        "A",
        dict(
            frame_id=7,
            captured_at=clock.utc(5.9),
            capture_elapsed_s=5.9,
            disposition="queue_dropped",
        ),
    )
    clock.elapsed = 6.2
    j.camera_state(run, "A", "reconnecting", "controlled disconnect")
    clock.elapsed = 7.1
    j.camera_state(run, "A", "receiving")
    j.camera_state(run, "A", "inference_stopped")
    clock.elapsed = 8.3
    j.tick(rid)
    before = read(j, run)
    assert [r["status"] for r in before] == [
        "valid_zero",
        "valid_nonzero",
        "prediction_expired",
        "prediction_expired",
        "inference_unavailable",
        "no_eligible_prediction",
        "camera_unavailable",
        "inference_unavailable",
    ]
    assert [r["counts"] for r in before] == ["[0]", "[2]"] + [None] * 6
    assert publish(j, run, clock, 8, 5.95, [0])["eligibility"] == "late"
    j.tick(rid)
    assert read(j, run) == before


def test_pause_resume_same_interval_and_across_clock_step(tmp_path):
    j, run, clock = setup(tmp_path, enabled=False)
    rid = run["id"]
    clock.elapsed = 1.1
    j.logging(rid, True)
    clock.elapsed = 1.2
    publish(j, run, clock, 1, 1.2, [42])
    j.logging(rid, False)
    clock.elapsed = 1.5
    j.logging(rid, True)
    assert "published_s" not in publish(j, run, clock, 2, 1.4, [43])
    clock.elapsed = 2.1
    j.logging(rid, False)
    clock.correction -= 90
    clock.elapsed = 6.1
    j.tick(rid)
    j.logging(rid, True)
    clock.elapsed = 6.9
    publish(j, run, clock, 3, 6.8, [0])
    clock.elapsed = 7.01
    j.finish(rid, "stopped")
    assert [(r["slot"], r["counts"]) for r in read(j, run)] == [("2", None), ("7", "[0]")]
    with j.connection() as c:
        assert (
            c.execute(
                "SELECT COUNT(*) FROM field_timing_events WHERE state='recording_paused'"
            ).fetchone()[0]
            == 3
        )
        assert (
            c.execute("SELECT COUNT(*) FROM field_clock_samples WHERE kind='jump'").fetchone()[0]
            == 1
        )


def test_crash_recovery_excludes_new_boot_and_keeps_pending_prediction(tmp_path):
    j, run, clock = setup(tmp_path)
    clock.elapsed = 0.92
    publish(j, run, clock, 1, 0.9, [1])
    clock.elapsed = 1.1
    publish(j, run, clock, 2, 1.05, [2])
    resumed = Journal(j.db, clock=SimulatedClock(100000, 3600))
    resumed.finish(run["id"], "interrupted")
    rows = read(j, run)
    assert [(r["slot"], r["counts"]) for r in rows] == [("1", "[1]")]
    assert resumed.get_run(run["id"])["ended"] == pytest.approx(clock.utc(1.1), abs=1e-6)
    resumed.finish(run["id"], "interrupted")
    assert read(j, run) == rows


def test_legacy_schema_addition_preserves_observation_and_v1_ticking(tmp_path):
    db = Database(tmp_path / "legacy.sqlite")
    db.initialize()
    cfg = json.dumps({"schedule_version": 1, "logging_seconds": 1, "freshness_seconds": 1})
    with db.connect() as c:
        c.executescript(SCHEMA)
        c.execute(
            """INSERT INTO field_runs(id,started,status,config,mappings,workbook,tick)
               VALUES('legacy',100,'running',?,?,'book',1)""",
            (cfg, json.dumps({"A": ["x"]})),
        )
        c.execute("INSERT INTO field_log_windows VALUES(1,'legacy',100,NULL,1,NULL)")
        c.execute("INSERT INTO field_observations VALUES(1,'legacy','A','1',101,NULL,NULL)")
        original = c.execute("SELECT * FROM field_observations").fetchone()
    journal = Journal(db)
    journal.observe("legacy", "A", 2, 101.9, [0])
    journal.tick("legacy", 102)
    with journal.connection() as c:
        assert (
            tuple(c.execute("SELECT * FROM field_observations WHERE id=1").fetchone()) == original
        )
        assert c.execute("SELECT COUNT(*) FROM field_observation_timing").fetchone()[0] == 0
    assert [r["counts"] for r in journal.observations("legacy")] == [None, [0]]


def test_bounded_queue_and_diagnostic_saturation_are_explicit(tmp_path):
    j, run, clock = setup(tmp_path, logging_seconds=0)
    rid = run["id"]
    probes = j.probes[rid] = FrameDiagnostics(2)
    queue = NewestFrameQueue(1)
    for n in range(4):
        item = dict(frame_id=n, captured_at=clock.utc(n), capture_elapsed_s=n)
        discarded = queue.put(item)
        if discarded:
            probes.record("A", discarded | {"disposition": "queue_dropped"})
    clock.elapsed = 3
    assert queue.dropped == 3
    publish(j, run, clock, queue.get()["frame_id"], 3, [0])
    with (
        pytest.raises(sqlite3.OperationalError),
        j.connection() as c,
        probes.flush(c, run, clock.sample()),
    ):
        c.execute("SELECT fail_injected()")
    j.tick(rid)
    with j.connection() as c:
        assert c.execute("SELECT COUNT(*) FROM field_frame_diagnostics").fetchone()[0] == 2
        assert (
            c.execute(
                "SELECT detail FROM field_timing_events WHERE state='diagnostics_overflow'"
            ).fetchone()[0]
            == "1"
        )
    assert read(j, run)[0]["status"] == "valid_zero"


def test_failure_cannot_publish_a_numeric_zero_and_unmapped_outputs_have_timing(tmp_path):
    j, run, clock = setup(tmp_path, logging_seconds=0)
    clock.elapsed = 1.0
    publish(j, run, clock, 1, 0.9, [0], status="failed")
    packet = publish(j, run, clock, 2, 0.95, None, camera="unscored", status="ok")
    assert packet["eligibility"] == "not_scheduled"
    assert packet["published_s"] == 1.0
    assert [(r["counts"], r["status"]) for r in read(j, run)] == [(None, "inference_unavailable")]
