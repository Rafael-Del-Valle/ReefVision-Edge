import threading
import time

from fastapi.testclient import TestClient
from tests.fixtures.build_task_model import build_task_model
from tests.fixtures.build_video import build_mjpeg_video

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


def test_finite_status_waits_for_final_workbook_sync(tmp_path, monkeypatch):
    app = create_app(Settings(data_dir=tmp_path / "station"))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 43201)) as api:
        file, meta = build_task_model(tmp_path, "detection")
        with file.open("rb") as f:
            model = app.state.model_registry.register(f, file.name, meta)
        file = build_mjpeg_video(tmp_path / "clip.avi", frame_count=16, fps=8)
        with file.open("rb") as f:
            media = app.state.media_store.import_video(f, file.name)
        pid = api.post(
            "/api/projects",
            json=dict(
                name="Final workbook",
                cameras=[
                    dict(
                        id="cam",
                        name="Camera",
                        source_id=media.id,
                        model_id=model.id,
                        loop=True,
                        compute="cpu",
                    )
                ],
                video_dir=str(tmp_path),
                excel_dir=str(tmp_path),
                logging_seconds=0,
            ),
        ).json()["id"]
        rid = api.post(f"/api/projects/{pid}/start").json()["id"]
        service = app.state.field
        end = time.monotonic() + 5
        while time.monotonic() < end and not service.j.observations(rid):
            time.sleep(0.01)
        reached, release = threading.Event(), threading.Event()
        original = service.j.sync

        def sync(run):
            if threading.current_thread().name == "finish-observer":
                reached.set()
                release.wait(8)
            return original(run)

        monkeypatch.setattr(service.j, "sync", sync)
        stopper = threading.Thread(target=service.stop, args=(rid,), name="finish-observer")
        stopper.start()
        try:
            assert reached.wait(6)
            assert service.j.get_run(rid)["ended"] is None
        finally:
            release.set()
            stopper.join(9)
        assert not stopper.is_alive()
        assert service.j.get_run(rid)["ended"] is not None
        assert service.j.sync_status(rid)["pending"] == 0
