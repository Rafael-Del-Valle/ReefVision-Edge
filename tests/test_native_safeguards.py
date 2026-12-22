import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.fixtures.build_tiny_model import build_tiny_yolo_model
from tests.test_ecosystem_exchange import model_package, register
from tests.test_model_registry import valid_metadata

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings
from reefvision_edge.geometry import LetterboxMapping


@pytest.fixture()
def client(tmp_path):
    with TestClient(
        create_app(Settings(data_dir=tmp_path / "station")), base_url="http://127.0.0.1"
    ) as api:
        yield api


def test_reject_ambiguous_class_map(client, tmp_path):
    graph = build_tiny_yolo_model(tmp_path / "tiny.onnx")
    sidecar = valid_metadata() | {"classes": {"0": "old", "00": "coral", "1": "fish"}}
    reply = client.post(
        "/api/models",
        files={"model": (graph.name, graph.read_bytes())},
        data={"metadata_json": json.dumps(sidecar)},
    )
    assert reply.status_code == 422 and not client.get("/api/models").json()


def test_do_not_echo_rejected_settings(client):
    response = client.post("/api/projects", json={"name": "sensitive-control", "cameras": []})
    assert response.status_code == 422 and "sensitive-control" not in response.text
    assert "cameras" in response.text


def test_deployment_redundant_digest_must_agree(client, tmp_path):
    graph = build_tiny_yolo_model(tmp_path / "tiny.onnx")
    stream = model_package(
        graph.read_bytes(), lambda m, d: m["metadata"].update(model_sha256="0" * 64)
    )
    assert register(client, stream).status_code == 422


def test_reject_foreign_scheme(client):
    response = client.post("/api/projects", json={}, headers={"Origin": "https://127.0.0.1"})
    assert response.status_code == 403


def test_no_external_tensor_materialization(client, tmp_path):
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper as nh

    data = nh.from_array(np.zeros((1, 6, 1), np.float32), "result")
    graph = h.make_graph(
        [],
        "control",
        [h.make_tensor_value_info("images", 1, [1, 3, 64, 64])],
        [h.make_tensor_value_info("result", 1, [1, 6, 1])],
        [data],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 9
    path = tmp_path / "external.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="benign.data",
        size_threshold=0,
    )
    response = register(client, model_package(path.read_bytes()))
    assert response.status_code == 422 and not client.get("/api/models").json()


@pytest.mark.parametrize("name", ["extra.json", "../other", "AUX", "Q:/other", "model.onnx/child"])
def test_fixed_member_inventory(client, name):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        for entry in ["exchange.json", "metadata.json", name]:
            z.writestr(entry, b"{}")
    assert register(client, raw.getvalue()).status_code == 422


def test_restore_exact_image_rle_with_holes_and_roi():
    from reefvision_edge.instance_raster import coco_raster, pack_mask, shift_mask

    mask = np.zeros((16, 16), bool)
    mask[4:12, :12] = True
    mask[6:8, 4:8] = False
    mask[:, 14] = True
    m = LetterboxMapping(32, 16, 64, 64, 2, 0, 16)
    raster = shift_mask(pack_mask(mask, m), 2, 1)
    rle = coco_raster(raster, 40, 20)
    counts = rle["counts"]
    actual = np.repeat(np.arange(len(counts)) % 2, counts).reshape(rle["size"], order="F")
    wanted = np.zeros((20, 40), bool)
    wanted[1:17, 2:34] = np.repeat(np.repeat(mask[4:12], 2, axis=0), 2, axis=1)
    np.testing.assert_array_equal(actual, wanted)
