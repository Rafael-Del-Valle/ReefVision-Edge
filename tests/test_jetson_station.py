import json
import time

from fastapi.testclient import TestClient
from tests.fixtures.build_task_model import build_task_model
from tests.fixtures.build_video import build_mjpeg_video

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


def test_headless_simulated_switch_preserves_inference_while_gating_storage(tmp_path):
    settings = Settings(data_dir=tmp_path / "station")
    clip = build_mjpeg_video(tmp_path / "source.avi", fps=10, frame_count=10)
    model, meta = build_task_model(tmp_path, "detection")
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
        post = client.post
        rid = post(
            "/api/models",
            files={"model": (model.name, model.read_bytes())},
            data={"metadata_json": json.dumps(meta)},
        ).json()["id"]
        sid = post("/api/sources/video", files={"video": (clip.name, clip.read_bytes())}).json()[
            "id"
        ]
        pid = post(
            "/api/projects",
            json=dict(
                name="Switch study",
                video_dir=str(tmp_path),
                excel_dir=str(tmp_path),
                cameras=[
                    dict(id="A", name="A", model_id=rid, source_id=sid, loop=True, compute="cpu")
                ],
                logging_seconds=0,
                recording={"raw": True, "excel": True},
            ),
        ).json()["id"]
        assert client.put("/api/field-switch/config", json={"mode": "logging_only"}).is_success
        assert client.put(
            "/api/automation/config",
            json=dict(
                enabled=True,
                project_id=pid,
                adapter="simulated",
                switch_pin=4,
                debounce_seconds=0.05,
            ),
        ).is_success
        def until(check):
            end = time.monotonic() + 5
            while time.monotonic() < end:
                value = check()
                if value:
                    return value
                time.sleep(0.04)
            raise AssertionError("Field controller failed to reconcile before timeout.")

        running = until(lambda: client.get("/api/projects/runs/active").json())[0]["id"]

        def get():
            response = client.get(f"/api/projects/runs/{running}")
            response.raise_for_status()
            return response.json()

        # The journal publishes the run before the first camera health snapshot.
        until(lambda: get().get("cameras", {}).get("A", {}).get("inference_frames", 0) >= 2)
        assert get()["logging"] is False
        assert not list(tmp_path.glob("*_raw_*.mp4"))
        assert client.put("/api/automation/simulated-switch?level=true").is_success
        until(lambda: get()["logging"] and list(tmp_path.glob("*.partial.mp4")))
        assert client.put("/api/automation/simulated-switch?level=false").is_success
        until(lambda: not get()["logging"] and list(tmp_path.glob("*_raw_001.mp4")))
        assert get()["cameras"]["A"]["inference"] is True
        assert client.put("/api/automation/config", json={"enabled": False}).is_success
