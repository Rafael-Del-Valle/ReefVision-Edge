"""Playback cannot borrow time from finalization, even at an uneven camera cadence."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from reefvision_edge.acquisition_video import SegmentWriter


def capture(writer, elapsed, index):
    writer.write(
        np.full((48, 64, 3), index % 256, np.uint8),
        {"frame_id": index, "captured_at": 100000 + elapsed, "captured_monotonic": elapsed},
    )


def decoded(segment):
    ledger = [json.loads(x) for x in Path(segment["timestamps_path"]).read_text().splitlines()]
    video = cv2.VideoCapture(segment["path"])
    try:
        for row in ledger:
            ok, pixels = video.read()
            assert ok and abs(pixels.mean() - row["frame_id"] % 256) < 3
        assert not video.read()[0]
    finally:
        video.release()
    assert len(ledger) == segment["frame_count"]
    return ledger


@pytest.mark.parametrize("kind", ["raw", "annotated", "combined", "spatial", "event_alert"])
def test_last_grid_tick_after_stop_does_not_reach_video_or_ledger(tmp_path, kind):
    writer = SegmentWriter(tmp_path, "Trial", "Cam", kind, {"codec": "MJPG", "fps": 6})
    # Actual terminal grid phase and capture time, with a synthetic regular prefix.
    first = 7200.056329183334 - 281 / 6
    for n in range(281):
        capture(writer, first + n / 6, n)
    capture(writer, 7200.020763650001, 281)
    writer.close()
    segment = writer.finished[0]
    ledger = decoded(segment)
    assert ledger[-1]["presentation_monotonic"] <= 7200.0453106999985
    assert [row["frame_id"] for row in ledger] == list(range(281))
    assert writer.total_frames == 282
    terminal = decoded(writer.finished[1])
    assert len(terminal) == 1 and terminal[0]["frame_id"] == 281
    assert terminal[0]["presentation_monotonic"] == terminal[0]["captured_monotonic"]
    assert terminal[0]["presentation_monotonic"] < 7200.0453106999985
    assert segment["capture_duration_s"] == pytest.approx(280 / 6)
    assert segment["end"] == ledger[-1]["captured_at"]


def test_interior_early_frame_retained_once_with_original_pixels_and_time(tmp_path):
    writer = SegmentWriter(tmp_path, "Trial", "Cam", "raw", {"codec": "MJPG", "fps": 10})
    capture(writer, 10.0, 0)
    pixels = np.full((48, 64, 3), 40, np.uint8)
    writer.write(pixels, {"frame_id": 40, "captured_at": 1, "captured_monotonic": 10.097})
    pixels.fill(240)
    capture(writer, 10.098, 140)
    capture(writer, 10.30, 180)
    writer.close()
    ledger = decoded(writer.finished[0])
    assert [row["frame_id"] for row in ledger] == [0, 40, 40, 180]
    assert [row["held"] for row in ledger] == [False, False, True, False]
    assert ledger[1]["captured_monotonic"] == 10.097
    assert ledger[1]["presentation_monotonic"] == 10.1
    assert writer.finished[0]["start"] == 1


def test_rotation_confirms_pending_frame_without_moving_it_between_segments(tmp_path):
    settings = {"codec": "MJPG", "fps": 4, "segment_seconds": 1}
    writer = SegmentWriter(tmp_path, "Trial", "Cam", "raw", settings)
    for i, stamp in enumerate([10.0, 10.25, 10.5, 10.74, 11.05, 11.28, 9.0]):
        capture(writer, stamp, i * 20)
    writer.close()
    rows = [decoded(segment) for segment in writer.finished]
    assert [[r["frame_id"] for r in clip] for clip in rows] == [[0, 20, 40, 60], [80], [100], [120]]


def test_reserve_rechecked_before_pending_tick_is_encoded(tmp_path):
    writer = SegmentWriter(tmp_path, "Trial", "Cam", "raw", {"codec": "MJPG", "fps": 10})
    capture(writer, 10, 0)
    capture(writer, 10.09, 40)
    writer.last_space_check = float("-inf")
    writer.min_free = 2**62
    with pytest.raises(OSError, match="free-space"):
        capture(writer, 10.2, 80)
    assert [row["frame_id"] for row in decoded(writer.finished[0])] == [0]
    assert writer.total_frames == 1


@pytest.mark.parametrize("rate", [1, 6, 7.5, 15, 24, 25, 29.97, 30, 60, 120, 240])
@pytest.mark.parametrize("delta", [-1e-7, 0.0, 1e-7])
def test_selected_terminal_source_survives_grid_phase_and_repeated_close(tmp_path, rate, delta):
    settings = {"codec": "FFV1", "fps": rate, "camera_id": "far"}
    writer = SegmentWriter(tmp_path, "Trial", "Far", "raw", settings)
    entries = []
    writer.on_finalized = entries.append
    capture(writer, 100, 10)
    end = 100 + 1 / rate + delta
    capture(writer, end, 20)
    writer.close()
    writer.close()
    frames = [row for clip in entries for row in decoded(clip)]
    assert [row["frame_id"] for row in frames] == [10, 20]
    assert frames[-1]["captured_monotonic"] == end
    assert all(row["camera_id"] == "far" for row in frames)
    assert 100 < frames[-1]["presentation_monotonic"] <= end
    assert not list(tmp_path.glob("*.partial.*"))


@pytest.mark.parametrize("rate", [0.1, 1.2, 6, 7.5, 24000 / 1001, 29.97, 59.94, 120, 240])
@pytest.mark.parametrize("codec", ["MJPG", "mp4v", "FFV1"])
def test_container_and_ledger_agree_on_recording_rate(tmp_path, rate, codec):
    settings = {"codec": codec, "fps": rate, "segment_seconds": 120}
    writer = SegmentWriter(tmp_path, "Trial", "Far", "raw", settings)
    for index in range(4):
        capture(writer, 10 + index / rate, 20 + index)
    writer.close()
    for clip in writer.finished:
        video = cv2.VideoCapture(clip["path"])
        try:
            actual = video.get(cv2.CAP_PROP_FPS)
            assert all(video.read()[0] for _ in range(clip["frame_count"]))
            assert not video.read()[0]
        finally:
            video.release()
        assert abs(actual - rate) <= 0.000501
        path = Path(clip["timestamps_path"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == clip["frame_count"]
        for j, frame in enumerate(rows):
            start = rows[0]["captured_monotonic"]
            assert abs(start + j / actual - frame["presentation_monotonic"]) < 1e-6
