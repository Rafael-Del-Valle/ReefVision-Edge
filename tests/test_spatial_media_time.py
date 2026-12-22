"""Verify actual MP4 presentation times and field-worker replay pacing."""

import struct
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from reefvision_edge.acquisition import CameraWorker
from reefvision_edge.sources import RecordedVideoSource


def varied_mp4(tmp_path):
    path = tmp_path / "vfr.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    assert writer.isOpened()
    for idx in range(5):
        writer.write(np.full((64, 64, 3), idx * 30, np.uint8))
    writer.release()

    # Keep all five frames and the total 500 ms duration. Adjust only the valid MP4
    # sample durations to 100, 200, 50, 50 and 100 ms. The nominal FPS remains 10.
    def retime(boxes):
        output = bytearray()
        pos = 0
        while pos < len(boxes):
            size, tag = struct.unpack_from(">I4s", boxes, pos)
            assert size >= 8
            payload = boxes[pos + 8 : pos + size]
            if tag in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
                payload = retime(payload)
            if tag == b"stts":
                version, entries, count, step = struct.unpack(">IIII", payload)
                assert (version, entries, count) == (0, 1, 5)
                durations = [step, 2 * step, step // 2, step // 2, step]
                payload = struct.pack(">II", 0, 5) + b"".join(
                    struct.pack(">II", 1, d) for d in durations
                )
            output += struct.pack(">I4s", 8 + len(payload), tag) + payload
            pos += size
        return bytes(output)

    raw = path.read_bytes()
    assert raw.index(b"mdat") < raw.index(b"moov")
    path.write_bytes(retime(raw))
    return path


def test_presentation_time_and_playback_pacing(tmp_path, monkeypatch):
    path = varied_mp4(tmp_path)
    source = RecordedVideoSource(path)
    assert source.probe.fps == 10
    expected = [0.0, 100.0, 300.0, 350.0, 400.0]
    assert [f.timestamp_ms for f in source.frames(presentation_time=True)] == pytest.approx(
        expected
    )
    # The public v1 deterministic export contract retains nominal sampling time.
    assert [f.timestamp_ms for f in source.frames(2)] == pytest.approx([0, 200, 400])
    elapsed = [0.0]

    def wait(seconds):
        elapsed[0] += seconds
        return False

    monkeypatch.setattr("reefvision_edge.acquisition.time.monotonic", lambda: elapsed[0])
    worker = SimpleNamespace(
        source={"kind": "video", "path": str(path)},
        config={"loop": True},
        stopped=SimpleNamespace(wait=wait),
    )
    observations = [(f.timestamp_ms, elapsed[0] * 1000) for f in CameraWorker.source_frames(worker)]
    assert [p for p, _ in observations] == pytest.approx(expected)
    assert [p for _, p in observations] == pytest.approx(expected)
    assert elapsed[0] == pytest.approx(0.5)


def test_decoder_with_unavailable_time_retains_two_dimensional_images(tmp_path, monkeypatch):
    source = RecordedVideoSource(varied_mp4(tmp_path))
    original = cv2.VideoCapture

    class NoTime:
        def __init__(self, path):
            self.cap = original(path)

        def get(self, prop):
            return 0.0 if prop == cv2.CAP_PROP_POS_MSEC else self.cap.get(prop)

        def isOpened(self):
            return self.cap.isOpened()

        def read(self):
            return self.cap.read()

        def release(self):
            self.cap.release()

    monkeypatch.setattr("reefvision_edge.sources.cv2.VideoCapture", NoTime)
    frames = list(source.frames(presentation_time=True))
    assert len(frames) == 5 and all(f.timestamp_ms is None for f in frames)
