"""Replay failure timelines with a real, disposable SQLite journal and a monotonic clock."""

import json
import sqlite3

import pytest
from tests.test_field_timing import ORIGIN, publish, read, setup

from reefvision_edge.field_timing import FrameDiagnostics


def gaps(j):
    with j.connection() as c:
        return [
            dict(r) for r in c.execute("SELECT * FROM field_gap_evidence ORDER BY observation_id")
        ]


def test_recreate_missing_boundaries_without_carry_forward(tmp_path):
    # Subtract 2522 s from the observed trace. Two cameras share an empty
    # interval, then c0 loses the only captured frame of the next interval.
    j, run, clock = setup(
        tmp_path, cameras=("c0", "c1"), logging_seconds=1, finalization_delay_seconds=0.25
    )
    rid = run["id"]
    clock.elapsed = 0.413
    publish(j, run, clock, 20096, 0.3976, [0], "c0")
    publish(j, run, clock, 20097, 0.3973, [1], "c1")
    for fid, ts in [(20097, 0.5229), (20098, 2.8982)]:
        j.probes[rid].record(
            "c0", dict(frame_id=fid, capture_elapsed_s=ts, disposition="queue_dropped")
        )
    clock.elapsed = 2.9001
    publish(j, run, clock, 20098, 2.8906, [1], "c1")
    clock.elapsed = 3.0715
    publish(j, run, clock, 20099, 3.0041, [1], "c0")
    clock.elapsed = 3.3
    j.tick(rid)
    assert len(read(j, run)) == 6
    assert [(g["camera"], g["slot"], g["reason"]) for g in gaps(j)] == [
        ("c0", "2", "no_capture_record"),
        ("c1", "2", "no_capture_record"),
        ("c0", "3", "queue_dropped"),
    ]
    assert [r["counts"] for r in read(j, run)] == ["[0]", "[1]", None, None, None, "[1]"]


def test_publication_after_finalize_is_explained_without_rewriting_blank(tmp_path):
    j, run, clock = setup(tmp_path, logging_seconds=1, finalization_delay_seconds=0.25)
    rid = run["id"]
    j.camera_state(run, "A", "receiving")
    clock.elapsed = 1.26
    j.tick(rid)
    before = read(j, run)
    assert gaps(j)[0]["reason"] == "no_capture_record"
    clock.elapsed = 1.4
    assert publish(j, run, clock, 1, 0.99, [1])["eligibility"] == "late"
    assert read(j, run) == before and before[0]["counts"] is None
    assert gaps(j)[0]["reason"] == "late_publication"
    clock.elapsed = 4.5
    j.tick(rid)
    assert read(j, run)[-1]["status"] == "no_eligible_prediction"


def test_distinct_unavailable_expired_and_skipped_causes(tmp_path):
    j, run, clock = setup(tmp_path, logging_seconds=1, freshness_seconds=0.2)
    rid = run["id"]
    clock.elapsed = 0.6
    publish(j, run, clock, 1, 0.1, [4])
    clock.elapsed = 1.9
    publish(j, run, clock, 2, 1.9, None, status="failed")
    for i, disp in enumerate(["scheduled_skip", "queued", "inference_off"], 3):
        j.probes[rid].record("A", dict(frame_id=i, capture_elapsed_s=i - 0.1, disposition=disp))
    clock.elapsed = 5.95
    publish(j, run, clock, 6, 5.94, [0])
    clock.elapsed = 6.4
    j.tick(rid)
    assert [r["reason"] for r in gaps(j)] == [
        "expired_capture",
        "inference_unavailable",
        "scheduled_skip",
        "queued_without_publication",
        "inference_off",
    ]
    assert read(j, run)[-1]["counts"] == "[0]"


def test_stall_trace_is_bounded_and_survives_rollback(tmp_path):
    j, run, clock = setup(tmp_path)
    rid = run["id"]
    probes = FrameDiagnostics(delay_limit=3)
    j.probes[rid] = probes
    # Slow encoder, publication lock, prediction write and callback delay.
    for i in range(5):
        probes.record(
            "A",
            dict(
                frame_id=i,
                capture_elapsed_s=i / 10,
                disposition="queued",
                capture_output_ms=1 if not i else 2375,
                callback_ms=1 if not i else 867,
                prediction_write_ms=0 if not i else 824,
                prediction_db_ms=0 if not i else 102,
                enqueued_mono=ORIGIN + i / 10 + 0.01,
                forbidden="private",
            ),
        )
    clock.elapsed = 1.5
    with (
        pytest.raises(sqlite3.OperationalError),
        j.connection() as c,
        probes.flush(c, run, clock.sample()),
    ):
        c.execute("SELECT * FROM nonexistent")
    j.tick(rid)
    j.tick(rid)
    with j.connection() as c:
        rows = c.execute("SELECT frame,detail FROM field_delay_events ORDER BY frame").fetchall()
        assert len(rows) == 3 and rows[0][0] == "1"
        detail = json.loads(rows[0][1])
        assert detail["callback_ms"] == 867 and detail["prediction_write_ms"] == 824
        assert detail["enqueued_s"] == pytest.approx(0.11)
        assert "forbidden" not in detail
        assert (
            c.execute(
                "SELECT count(*) FROM field_timing_events WHERE state='delay_trace_limit'"
            ).fetchone()[0]
            == 1
        )
