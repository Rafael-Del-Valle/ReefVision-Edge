from pathlib import Path

import numpy as np
import pytest

from reefvision_edge.acquisition_video import SegmentWriter
from reefvision_edge.sources import SourceError, camera_source


def test_disallows_credentials_and_arbitrary_pipelines():
    for value in [
        "rtsp://alice:pass@camera/live",
        "rtsp://camera/live?apikey=secret",
        "gige:device ! filesink",
        "stream:wrong-key",
    ]:
        with pytest.raises(SourceError):
            camera_source(value)


def test_failed_encoder_and_disk_exhaustion_never_publish_segment(tmp_path):
    recording = SegmentWriter(tmp_path, "../name", "A", "raw", {"minimum_free_bytes": 2**62})
    with pytest.raises(OSError, match="free-space"):
        recording.write(np.zeros((48, 64, 3), np.uint8), {"captured_at": 20.0, "frame_id": 0})
    assert not list(tmp_path.iterdir())


def test_rejects_unsupported_model_precision_for_legacy():
    from tests.test_model_registry import valid_metadata

    from reefvision_edge.domain import ModelMetadata

    with pytest.raises(ValueError):
        ModelMetadata.model_validate(valid_metadata() | {"input_dtype": "float16"})


def test_custom_tiling_respects_requested_window_sizes():
    from reefvision_edge.domain import InferenceResult
    from reefvision_edge.tiling import run_tiled_inference

    shapes = []

    def predict(frame):
        shapes.append(frame.shape[:2])
        return InferenceResult((), 0, "cpu")

    run_tiled_inference(
        np.zeros((160, 200, 3), np.uint8),
        predict,
        iou_threshold=0.5,
        tile_width=80,
        tile_height=64,
        overlap=0.25,
    )
    assert len(shapes) == 9 and set(shapes) == {(64, 80)}


def test_encoder_sample_grid_preserves_small_jitter_and_marks_held_frames(tmp_path):
    import json

    writer = SegmentWriter(tmp_path, "Site", "A", "raw", {"codec": "MJPG", "fps": 10})
    frame = np.zeros((48, 64, 3), np.uint8)
    for i, t in enumerate([100.0, 100.097, 100.201, 100.4]):
        writer.write(frame, {"frame_id": i, "captured_at": t, "source_ms": i * 100})
    writer.close()
    segment = writer.finished[0]
    ledger = [json.loads(s) for s in Path(segment["timestamps_path"]).read_text().splitlines()]
    assert [row["frame_id"] for row in ledger] == [0, 1, 2, 2, 3]
    assert ledger[3]["held"] is True and ledger[3]["presentation_utc"] == pytest.approx(100.3)


def test_shared_model_separates_temporal_windows(tmp_path):
    from tests.fixtures.build_task_model import build_task_model

    from reefvision_edge.acquisition import AcquisitionService
    from reefvision_edge.db import Database
    from reefvision_edge.media_store import MediaStore
    from reefvision_edge.model_registry import ModelRegistry

    db = Database(tmp_path / "db")
    db.initialize()
    reg = ModelRegistry(db, tmp_path / "models")
    path, meta = build_task_model(tmp_path, "behavior")
    with path.open("rb") as stream:
        model = reg.register(stream, path.name, meta)
    acq = AcquisitionService(
        db, reg, MediaStore(db, tmp_path / "media"), lambda *a: None, lambda *a: None
    )
    left = acq.new_detector(model, "cpu")
    right = acq.new_detector(model, "cpu")
    assert left.session is right.session
    frame = np.zeros((64, 64, 3), np.uint8)
    for _ in range(3):
        left.predict(frame)
    assert right.predict(frame).status == "warming"
    assert left.predict(frame).status == "ok"


def test_hard_process_interruption_preserves_finalized_segments(tmp_path):
    import hashlib
    import subprocess
    import sys

    import cv2

    program = """
import os, sys
from pathlib import Path
import numpy as np
from reefvision_edge.acquisition_video import SegmentWriter
out=SegmentWriter(Path(sys.argv[1]),"Trial","Cam","raw",{"fps":4,"codec":"MJPG","segment_seconds":1})
for i in range(12):
    out.write(np.full((64,96,3),i*12,np.uint8),{"frame_id":i,"captured_at":100+i/4})
os._exit(37)
"""
    process = subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=False)
    assert process.returncode == 37
    finalized = [p for p in tmp_path.glob("*.avi") if ".partial." not in p.name]
    assert len(finalized) == 2
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in finalized}
    assert list(tmp_path.glob("*.partial.avi"))
    writer = SegmentWriter(tmp_path, "Trial", "Cam", "raw", {"fps": 4, "codec": "MJPG"})
    writer.write(np.zeros((64, 96, 3), np.uint8), {"frame_id": 12, "captured_at": 105})
    writer.close()
    assert len(list(tmp_path.glob("*.avi"))) == 4
    for path, digest in hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        cap = cv2.VideoCapture(str(path))
        try:
            assert sum(1 for _ in iter(lambda decoder=cap: decoder.read()[0], False)) == 4
        finally:
            cap.release()


def test_composite_identity_metadata_survives_held_frames(tmp_path):
    import json

    writer = SegmentWriter(tmp_path, "Stereo", "Combined", "combined", {"fps": 4, "codec": "MJPG"})
    frame = np.zeros((48, 64, 3), np.uint8)
    meta = {
        "pair_id": "pair-8",
        "profile_id": "cal-2",
        "left_frame_id": 87,
        "right_frame_id": 91,
        "source_frames": {"left": 87, "right": 91},
    }
    writer.write(frame, {"captured_at": 200, "frame_id": 10, **meta})
    writer.write(frame, {"captured_at": 200.5, "frame_id": 11, "pair_id": "pair-9"})
    writer.close()
    rows = [
        json.loads(line)
        for line in Path(writer.finished[0]["timestamps_path"]).read_text().splitlines()
    ]
    assert all(rows[1][key] == value for key, value in meta.items())
    assert rows[1]["held"] and rows[2]["pair_id"] == "pair-9"


def test_replaced_volume_refuses_any_file_creation_or_publication(tmp_path):
    writer = SegmentWriter(
        tmp_path,
        "Field",
        "A",
        "raw",
        {"volume_device": tmp_path.stat().st_dev + 1, "codec": "MJPG"},
    )
    frame = np.zeros((48, 64, 3), np.uint8)
    with pytest.raises(OSError, match="volume"):
        writer.write(frame, {"captured_at": 100, "frame_id": 1})
    assert list(tmp_path.iterdir()) == []
    writer = SegmentWriter(
        tmp_path, "Field", "A", "raw", {"volume_device": tmp_path.stat().st_dev, "codec": "MJPG"}
    )
    writer.write(frame, {"captured_at": 100, "frame_id": 1})
    writer.volume_device += 1
    with pytest.raises(OSError, match="volume"):
        writer.close()
    assert not (tmp_path / "Field_A_raw_001.avi").exists()


def test_backwards_capture_clock_starts_new_segment_with_provenance(tmp_path):
    import json

    import cv2

    writer = SegmentWriter(
        tmp_path,
        "study",
        "lens",
        "raw",
        {"codec": "MJPG", "fps": 4, "run_id": "run16", "camera_id": "left"},
    )
    for idx, stamp in enumerate((100.0, 100.25, 95.0, 95.25)):
        frame = np.full((48, 64, 3), 40 + idx * 30, np.uint8)
        writer.write(frame, {"captured_at": stamp, "frame_id": idx})
    writer.close()
    assert len(writer.finished) == 2
    ids = []
    for segment in writer.finished:
        rows = [json.loads(s) for s in Path(segment["timestamps_path"]).read_text().splitlines()]
        assert all(r["run_id"] == "run16" and r["camera_id"] == "left" for r in rows)
        ids.extend(r["frame_id"] for r in rows)
        cap = cv2.VideoCapture(segment["path"])
        try:
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(rows) == 2
        finally:
            cap.release()
    assert ids == [0, 1, 2, 3]


@pytest.mark.parametrize(("folder", "project"), [("Étude 海", "Station"), ("Station", "Récif 海")])
def test_mjpg_recordings_retain_unicode_destinations(tmp_path, folder, project):
    import json

    import cv2

    directory = tmp_path / folder
    directory.mkdir()
    writer = SegmentWriter(directory, project, "Cam", "raw", {"codec": "MJPG", "fps": 2})
    for index, level in enumerate((30, 120, 210)):
        writer.write(
            np.full((48, 64, 3), level, np.uint8), {"frame_id": index, "captured_at": index / 2}
        )
    writer.close()
    path = Path(writer.finished[0]["path"])
    ledger = Path(writer.finished[0]["timestamps_path"])
    assert set(directory.iterdir()) == {path, ledger}
    assert path.name.startswith(project.replace(" ", "_"))
    assert [json.loads(line)["frame_id"] for line in ledger.read_text().splitlines()] == [0, 1, 2]
    cap = cv2.VideoCapture(str(path))
    try:
        for expected in (30, 120, 210):
            received, frame = cap.read()
            assert received and abs(frame.mean() - expected) < 4
        assert not cap.read()[0]
    finally:
        cap.release()
