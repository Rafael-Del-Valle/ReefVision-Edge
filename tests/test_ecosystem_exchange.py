import hashlib
import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient
from tests.fixtures.build_tiny_model import build_tiny_yolo_model
from tests.test_model_registry import valid_metadata

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


def model_package(graph, change=None):
    metadata = valid_metadata() | {
        "version": "study-2",
        "supported_profiles": ["full_frame", "thesis_tiling"],
    }
    data = {"model.onnx": graph, "metadata.json": json.dumps(metadata).encode()}
    manifest = dict(
        schema="reefvision-exchange/1",
        kind="model",
        id="reviewed-incumbent",
        version="study-2",
        files=[
            dict(path=k, bytes=len(v), sha256=hashlib.sha256(v).hexdigest())
            for k, v in data.items()
        ],
        metadata=dict(
            architecture="YOLOv8",
            runtime_format="onnx",
            coordinates="source-pixel-xyxy",
            tiling=dict(profile="thesis_tiling", tile_width=1920, tile_height=1344, overlap=0.4),
            merge=dict(method="class_aware_nms", iou_threshold=0.45),
            evaluation_provenance={"study": "fixture"},
            runtime_requirements=["onnxruntime"],
            license="Private evaluation",
        ),
    )
    if change:
        change(manifest, data)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("exchange.json", json.dumps(manifest))
        for name, value in data.items():
            archive.writestr(name, value)
    return stream.getvalue()


def register(client, data):
    return client.post(
        "/api/models/exchange", files={"package": ("candidate.zip", data, "application/zip")}
    )


def test_import_persists_deployment_and_leaves_projects_inactive(tmp_path):
    graph = build_tiny_yolo_model(tmp_path / "local.onnx").read_bytes()
    settings = Settings(data_dir=tmp_path / "Échantillons du mois d'août")
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", client=("127.0.0.1", 54321)
    ) as client:
        response = register(client, model_package(graph))
        assert response.status_code == 201, response.text
        model = response.json()
        assert list(model["classes"].values()) == ["coral", "fish"]
        assert model["deployment"]["id"] == "reviewed-incumbent"
        assert model["deployment"]["metadata"]["tiling"]["tile_width"] == 1920
        assert client.get("/api/projects/runs/active").json() == []
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", client=("127.0.0.1", 54321)
    ) as client:
        assert client.get("/api/models").json()[0]["deployment"] == model["deployment"]


def test_deployment_identifiers_are_idempotent_and_immutable(tmp_path):
    graph = build_tiny_yolo_model(tmp_path / "graph.onnx").read_bytes()
    settings = Settings(data_dir=tmp_path / "station")
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", client=("127.0.0.1", 43210)
    ) as client:
        first = register(client, model_package(graph))
        assert first.is_success
        same = register(client, model_package(graph, lambda m, d: m["files"].reverse()))
        assert same.is_success and same.json()["id"] == first.json()["id"]
        changed = register(
            client, model_package(graph, lambda m, d: m["metadata"].update(architecture="other"))
        )
        assert changed.status_code == 422
        assert len(client.get("/api/models").json()) == 1


def test_review_export_preserves_model_index_utc_and_source_pixels(tmp_path):
    import cv2
    import numpy as np

    from reefvision_edge.db import Database
    from reefvision_edge.field_events import Evidence
    from reefvision_edge.field_journal import Journal, Project

    database = Database(tmp_path / "edge.sqlite3")
    database.initialize()
    journal = Journal(database)
    events = Evidence(journal)
    project = journal.save(
        Project(
            name="Reef",
            cameras=[{"id": "cam", "name": "Wide", "source_id": "video"}],
            video_dir=str(tmp_path),
            excel_dir=str(tmp_path),
        )
    )
    run = journal.begin(
        project["id"],
        {"cam": ["coral", "fish"]},
        pins={
            "cam": {
                "metadata": {"classes": {"0": "coral", "1": "fish"}},
                "model_sha256": "a" * 64,
                "source_sha256": "b" * 64,
            }
        },
    )
    frame = np.zeros((10, 16, 3), np.uint8)
    packet = dict(
        frame=frame,
        captured_at=1700000000.0,
        frame_id=15,
        width=16,
        height=10,
        model_id="ordered",
        source_ms=8023,
        task="detection",
        status="ok",
    )
    eid = events.add(
        run["id"],
        "cam",
        packet,
        {"name": "uncertain"},
        [
            {
                "class_name": "fish",
                "class_id": 1,
                "box": [0, 1, 8, 9],
                "score": 0.52,
                "track_id": "local-7",
                "oriented_corners": [[0, 2], [6, 1], [8, 8], [2, 9]],
            },
            {
                "class_name": "coral",
                "class_id": 0,
                "box": [0, 0, 8, 8],
                "score": 0.81,
                "mask": [[[0, 0], [8, 0], [0, 8]]],
            },
            {
                "class_name": "coral",
                "class_id": 0,
                "box": [0, 1, 8, 7],
                "score": 0.85,
                "mask": [[[-2, 1], [5, 1], [5, 5], [-2, 5]], [[3, 3], [8, 3], [8, 7], [3, 7]]],
            },
        ],
    )
    with zipfile.ZipFile(events.export(run["id"], {eid})) as z:
        envelope = json.loads(z.read("exchange.json"))
        assert {f["path"] for f in envelope["files"]} == set(z.namelist()) - {"exchange.json"}
        for f in envelope["files"]:
            raw = z.read(f["path"])
            assert f["sha256"] == hashlib.sha256(raw).hexdigest() and f["bytes"] == len(raw)
        coco = json.loads(z.read("annotations.json"))
        assert [c["name"] for c in coco["categories"]] == ["coral", "fish"]
        ann = coco["annotations"][0]
        assert ann["area"] == 64 and ann["bbox"] == [0, 1, 8, 8]
        assert "segmentation" not in ann and len(ann["oriented_corners"]) == 4
        # pycocotools 2.0.11 frPyObjects -> merge -> area on this 16 x 10 image.
        assert [obj["area"] for obj in coco["annotations"][1:]] == [28, 36]
        assert (
            ann["category_id"] == 2 and ann["model_class_id"] == 1 and ann["track_id"] == "local-7"
        )
        provenance = json.loads(z.read("provenance.json"))["images"][0]
        assert provenance["source_media_sha256"] == "b" * 64 and provenance["ground_truth"] is False
        assert (
            provenance["model_sha256"] == "a" * 64
            and provenance["utc"] == "2023-11-14T22:13:20+00:00"
        )
        media = z.read(provenance["file_name"])
        assert provenance["source_sha256"] == hashlib.sha256(media).hexdigest()
        assert np.array_equal(cv2.imdecode(np.frombuffer(media, np.uint8), cv2.IMREAD_COLOR), frame)


def test_saved_camera_model_rollback_restores_prior_inference_settings(tmp_path):
    settings = Settings(data_dir=tmp_path / "station")
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", client=("127.0.0.1", 54321)
    ) as client:
        camera = {
            "id": "bay",
            "name": "Bay",
            "source_id": "capture",
            "model_id": "old",
            "confidence_threshold": 0.27,
            "iou_threshold": 0.34,
            "profile": "custom_tiling",
            "tile_width": 384,
            "tile_height": 256,
            "tile_overlap": 0.2,
        }
        project = {
            "name": "Field study",
            "cameras": [camera],
            "video_dir": str(tmp_path),
            "excel_dir": str(tmp_path),
        }
        pid = client.post("/api/projects", json=project).json()["id"]
        route = f"/api/projects/{pid}"
        newer = camera | {"model_id": "new", "confidence_threshold": 0.32, "profile": "full_frame"}
        assert client.put(route, json=project | {"cameras": [newer]}).is_success
        path = route + "/cameras/bay/rollback"
        assert client.post(path, json={"expected_model_id": "wrong"}).status_code == 409
        reply = client.post(path, json={"expected_model_id": "new"})
        assert reply.is_success, reply.text
        restored = reply.json()["cameras"][0]
        assert all(restored[k] == v for k, v in camera.items())
        assert client.post(path, json={"expected_model_id": "new"}).status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        lambda m, d: m.update(version="other"),
        lambda m, d: m["files"][0].update(sha256="0" * 64),
        lambda m, d: d.update({"unlisted.json": b"{}"}),
        lambda m, d: m["metadata"]["merge"].update(method="class_agnostic_nms"),
        lambda m, d: m["metadata"]["tiling"].update(tile_width=1280),
    ],
)
def test_invalid_deployments_never_register(tmp_path, change):
    graph = build_tiny_yolo_model(tmp_path / "local.onnx").read_bytes()
    with TestClient(
        create_app(Settings(data_dir=tmp_path / "station")),
        base_url="http://127.0.0.1",
        client=("127.0.0.1", 54321),
    ) as client:
        response = register(client, model_package(graph, change))
        assert response.status_code == 422, response.text
        assert client.get("/api/models").json() == []
