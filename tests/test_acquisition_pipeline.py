import json
import time
from pathlib import Path

import cv2
import numpy as np
from tests.fixtures.build_task_model import build_task_model
from tests.fixtures.build_video import build_mjpeg_video

from reefvision_edge.db import Database
from reefvision_edge.media_store import MediaStore
from reefvision_edge.model_registry import ModelRegistry


def test_simultaneous_finite_sources_and_independent_outputs(tmp_path):
    from reefvision_edge.acquisition import AcquisitionService

    db = Database(tmp_path / "db")
    db.initialize()
    registry = ModelRegistry(db, tmp_path / "models")
    media = MediaStore(db, tmp_path / "sources")
    path, meta = build_task_model(tmp_path, "pose")
    with path.open("rb") as f:
        model = registry.register(f, path.name, meta)
    path = build_mjpeg_video(tmp_path / "source.avi", frame_count=12, fps=8)
    with path.open("rb") as f:
        source = media.import_video(f, path.name)
    packets = {"a": [], "b": []}
    states = []
    service = AcquisitionService(
        db,
        registry,
        media,
        lambda run, cam, packet: packets[cam].append(packet),
        lambda *args: states.append(args),
    )
    cameras = [
        {
            "id": id_,
            "name": id_,
            "model_id": model.id,
            "source_id": source.id,
            "compute_device": "cpu",
            "recording": rec,
            "confidence_threshold": threshold,
        }
        for id_, rec, threshold in [("a", {"raw": True}, 0.5), ("b", {"annotated": True}, 0.98)]
    ]
    service.start(
        "trial",
        {
            "name": "Field",
            "video_dir": str(tmp_path),
            "cameras": cameras,
            "recording": {"segment_seconds": 0.55, "fps": 8, "codec": "MJPG"},
        },
    )
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not all(
            v["state"] == "completed" for v in service.status("trial").values()
        ):
            time.sleep(0.05)
        stats = service.status("trial")
        assert {v["state"] for v in stats.values()} == {"completed"}, stats
        assert all(len(p) >= 10 for p in packets.values())
        assert all(p["counts"] == {"negative": 0, "positive": 1} for p in packets["a"])
        assert all(p["counts"] == {"negative": 0, "positive": 0} for p in packets["b"])
        for cam, kind in [("a", "raw"), ("b", "annotated")]:
            segments = stats[cam]["recordings"]
            assert len(segments) >= 2
            assert all(s["kind"] == kind for s in segments)
            for segment in segments:
                path = Path(segment["path"])
                assert path.is_relative_to(tmp_path)
                assert f"Field_{cam}_{kind}_" in path.name
                rows = [
                    json.loads(line)
                    for line in Path(segment["timestamps_path"]).read_text().splitlines()
                ]
                cap = cv2.VideoCapture(str(path))
                try:
                    assert cap.isOpened() and cap.read()[0]
                    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(rows)
                finally:
                    cap.release()
                assert all(row["captured_at"] > 1e9 for row in rows)
            preview = cv2.imdecode(
                np.frombuffer(service.jpeg("trial", cam), np.uint8), cv2.IMREAD_COLOR
            )
            assert preview.shape[:2] == (90, 160)
    finally:
        service.stop("trial")


def test_disconnect_retry_keeps_other_camera_running_and_previews_fresh(tmp_path, monkeypatch):

    from reefvision_edge.acquisition import AcquisitionService
    from reefvision_edge.sources import SourceError, SourceFrame

    db = Database(tmp_path / "db")
    db.initialize()
    media = MediaStore(db, tmp_path / "media")
    reg = ModelRegistry(db, tmp_path / "models")
    path, meta = build_task_model(tmp_path, "detection")
    with path.open("rb") as stream:
        model = reg.register(stream, path.name, meta)
    path = build_mjpeg_video(tmp_path / "feed.avi", frame_count=24, fps=18)
    ids = []
    for _ in range(2):
        with path.open("rb") as f:
            ids.append(media.import_video(f, path.name).id)
    with db.connect() as c:
        c.execute("UPDATE sources SET kind='camera' WHERE id=?", (ids[0],))
    opened = []

    class Camera:
        def frames(self, queue_size, stop_event):
            opened.append(True)
            for i in range(40):
                if stop_event.wait(0.045):
                    return
                if len(opened) == 1 and i == 2:
                    raise SourceError("Injected cable loss")
                yield SourceFrame(i, i * 45, np.zeros((48, 72, 3), np.uint8), time.time())

    monkeypatch.setattr("reefvision_edge.acquisition.camera_source", lambda _: Camera())
    results = []
    states = []
    service = AcquisitionService(
        db,
        reg,
        media,
        lambda r, c, p: results.append((c, p["captured_at"])),
        lambda *e: states.append((time.time(), e)),
    )
    service.start(
        "r",
        {
            "name": "Disconnect",
            "video_dir": str(tmp_path),
            "cameras": [
                {
                    "id": str(i),
                    "name": str(i),
                    "source_id": sid,
                    "model_id": model.id,
                    "compute": "cpu",
                }
                for i, sid in enumerate(ids)
            ],
        },
    )
    try:
        end = time.monotonic() + 4
        while time.monotonic() < end and not (
            len(opened) >= 2 and sum(c == "0" for c, _ in results) > 3
        ):
            time.sleep(0.02)
        loss = next(t for t, (_, cam, state, _) in states if cam == "0" and state == "reconnecting")
        recovered = next(
            t
            for t, (_, cam, state, _) in states
            if cam == "0" and state == "receiving" and t > loss
        )
        assert any(loss <= t <= recovered for cam, t in results if cam == "1")
        assert service.status("r")["0"]["reconnects"] == 1
        assert service.jpeg("r", "0", raw=True)
        assert recovered - loss < 2
    finally:
        service.stop("r")
