import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from tests.fixtures.batch_detector import graph

from reefvision_edge.acquisition import AcquisitionService
from reefvision_edge.db import Database
from reefvision_edge.media_store import MediaStore
from reefvision_edge.model_registry import ModelRegistry


def test_paired_error_reaches_both_callers_and_next_singleton_can_run():
    from reefvision_edge.batching import TensorBatcher

    class Session:
        def run(self, outputs, inputs):
            data = inputs["pixels"]
            if data.shape[0] == 2:
                raise ValueError("Controlled paired session failure")
            return [data + 1]

    batcher = TensorBatcher(Session(), "pixels", threading.BoundedSemaphore(1), 50)
    tensor = np.zeros((1, 3, 8, 8), np.float32)
    barrier = threading.Barrier(2)

    def forward():
        barrier.wait(timeout=2)
        batcher.run(tensor)

    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = [pool.submit(forward) for _ in range(2)]
        for f in replies:
            with pytest.raises(ValueError, match="Controlled paired"):
                f.result(timeout=2)
    values, size = batcher.run(tensor)
    assert size == 1 and np.array_equal(values[0], tensor + 1)


def test_two_ordered_results_and_single_stream_timeout(tmp_path):
    db = Database(tmp_path / "station.sqlite")
    db.initialize()
    registry = ModelRegistry(db, tmp_path / "models")
    media = MediaStore(db, tmp_path / "media")
    onnx, metadata = graph(tmp_path)
    with onnx.open("rb") as f:
        model = registry.register(f, onnx.name, metadata)
    sources = []
    for name, bgr in (("red", (0, 0, 255)), ("blue", (255, 0, 0))):
        path = tmp_path / (name + ".avi")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (64, 64))
        assert writer.isOpened()
        for _ in range(12):
            writer.write(np.full((64, 64, 3), bgr, np.uint8))
        writer.release()
        with path.open("rb") as f:
            sources.append(media.import_video(f, path.name))
    cfg = [
        dict(id=name, name=name, source_id=s.id, model_id=model.id, compute="cpu")
        for name, s in zip(("red", "blue"), sources, strict=True)
    ]
    for batch, cameras in ((False, cfg), (True, cfg), (True, cfg[:1])):
        packets = {c["id"]: [] for c in cameras}
        service = AcquisitionService(
            db,
            registry,
            media,
            lambda run, cam, p, rows=packets: rows[cam].append(p),
            lambda *a: None,
        )
        service.start(
            "control",
            dict(
                name="batch-study",
                video_dir=str(tmp_path),
                cameras=cameras,
                batch_compatible_cameras=batch,
                batch_wait_ms=45,
            ),
        )
        try:
            deadline = time.monotonic() + 7
            while time.monotonic() < deadline and any(
                s["state"] != "completed" for s in service.status("control").values()
            ):
                time.sleep(0.03)
            status = service.status("control")
            assert all(s["state"] == "completed" for s in status.values()), status
            for name, entries in packets.items():
                assert entries and all(
                    p["counts"] == {"red": int(name == "red"), "blue": int(name == "blue")}
                    for p in entries
                )
                assert [p["frame_id"] for p in entries] == sorted({p["frame_id"] for p in entries})
            pairs = sum(s.get("batched_frames", 0) for s in status.values())
            assert (pairs > 0) == (batch and len(cameras) > 1)
            assert len(json.dumps(status)) > 0
        finally:
            service.stop("control")
