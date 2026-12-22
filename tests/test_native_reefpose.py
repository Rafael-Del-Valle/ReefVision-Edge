"""Independent ONNX logits exercise deployment, missing observations and coordinate restoration."""

import hashlib
import io
import json
import zipfile

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper
from tests.test_model_registry import registry

from reefvision_edge.exchange import import_deployment
from reefvision_edge.inference import YoloOnnxDetector


def package(change=None):
    anatomy = dict(
        schema_version="reefpose-anatomy-0002",
        schema_id="specimen",
        name="Body",
        revision=1,
        description=None,
        landmarks=[
            dict(
                landmark_id=key,
                name="Tip",
                occurrence_index=i,
                allowed_visibility=["absent", "visible"],
                default_visibility="visible",
                description=None,
                group=None,
                required=True,
                symmetric_with=None,
            )
            for i, key in enumerate(("tip0", "tip1", "tip2"))
        ],
        skeleton=[dict(source_id="tip0", target_id="tip1", group=None)],
    )
    anatomy["integrity_hash"] = hashlib.sha256(
        json.dumps(anatomy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    meta = dict(
        name="Marker",
        version="1",
        format="reefpose_s_v1",
        task="pose",
        input_dtype="float32",
        input_width=64,
        input_height=64,
        classes={"0": "Marker"},
        supported_profiles=["full_frame"],
        preprocessing=dict(
            color_order="rgb",
            scale="0_1",
            letterbox="centered",
            padding_value=0,
            resize="bilinear_half_pixel",
        ),
        output=dict(
            heatmaps="heatmaps",
            visibility="visibility_logits",
            stride=4,
            decoder="sigmoid_argmax",
            visibility_threshold=0.5,
        ),
        confidence_threshold=0.0,
        anatomy=anatomy,
    )
    heat = np.zeros((1, 3, 16, 16), np.float32)
    heat[0, 0, 5, 3:5] = 1
    heat[0, 1, 10, 12] = 2
    values = {"heatmaps": heat, "visibility_logits": np.array([[1.0, 0.0, -4.0]], np.float32)}
    if change:
        change(meta, values)

    def spec(key, shape):
        return helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, list(shape))

    nodes = [
        helper.make_node("Constant", [], [k], value=numpy_helper.from_array(v))
        for k, v in values.items()
    ]
    graph = helper.make_graph(
        nodes,
        "pose",
        [spec("images", [1, 3, 64, 64])],
        [spec(k, v.shape) for k, v in values.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    data = {"metadata.json": json.dumps(meta).encode(), "model.onnx": model.SerializeToString()}
    env = dict(
        schema="reefvision-exchange/1",
        kind="model",
        id="pose-study",
        version="1",
        metadata=dict(
            runtime_format="onnx",
            architecture="reefpose_s_v1",
            coordinates="source-pixel-xy",
            merge={"method": "none"},
            tiling={"profile": "full_frame"},
            evaluation_provenance={"control": True},
            license="private",
            runtime_requirements=["CPU"],
        ),
        files=[
            dict(path=k, bytes=len(v), sha256=hashlib.sha256(v).hexdigest())
            for k, v in data.items()
        ],
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        for k, v in data.items():
            z.writestr(k, v)
        z.writestr("exchange.json", json.dumps(env))
    return archive


def test_native_pose_onnx_roundtrip(tmp_path):
    models = registry(tmp_path)
    model = import_deployment(models, package(), 10000)
    stored = models.get(model.id)
    assert stored.metadata.anatomy == model.metadata.anatomy
    result = YoloOnnxDetector(stored, "cpu").predict(np.zeros((43, 80, 3), np.uint8))
    a, b, c = result.details["pose"]["landmarks"]
    assert [p["id"] for p in (a, b, c)] == ["tip0", "tip1", "tip2"]
    assert a["x"] == 15 and a["y"] == pytest.approx(5 * 43 / 34)
    assert a["confidence"] == pytest.approx((1 / (1 + np.exp(-1))) ** 2)
    assert b["visible"] and b["visibility"] == 0.5
    assert not c["visible"] and c["x"] is c["y"] is None and c["confidence"] > 0
    assert result.details["skeleton"] == [[0, 1]]
    assert len(result.detections) == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda m, v: m["anatomy"]["landmarks"].reverse(),
        lambda m, v: m["preprocessing"].update(padding_value=114),
        lambda m, v: m["output"].update(stride=2),
        lambda m, v: v.update(visibility_logits=np.zeros((1, 2), np.float32)),
        lambda m, v: v.update(heatmaps=np.full((1, 3, 16, 16), np.nan, np.float32)),
    ],
)
def test_invalid_native_package_leaves_no_registration(tmp_path, change):
    models = registry(tmp_path)
    with pytest.raises(ValueError):
        import_deployment(models, package(change), 10000)
    assert not models.list()


def test_invisible_landmarks_do_not_generate_an_animal(tmp_path):
    stream = package(lambda m, v: v["visibility_logits"].fill(-1))
    model = import_deployment(registry(tmp_path), stream, 10000)
    result = YoloOnnxDetector(model, "cpu").predict(np.zeros((30, 80, 3), np.uint8))
    assert not result.detections
    assert all(p["x"] is None for p in result.details["pose"]["landmarks"])


def test_pixel_measurements_occlusion_and_trajectory():
    from reefvision_edge.field_events import Tracker
    from reefvision_edge.reefpose import measure_pose

    tracker = Tracker(10)
    previous = None

    def step(t, points):
        nonlocal previous
        objects = tracker.update(
            [dict(class_name="Marker", score=0.9, box=[3, 3, 9, 9])] if points else [], t
        )
        packet = dict(
            source_ms=t * 1000,
            details=dict(
                skeleton=[[0, 1]],
                pose=dict(
                    landmarks=[
                        dict(id=str(i), x=x, y=y, visible=x is not None)
                        for i, (x, y) in enumerate(points or [(None, None), (None, None)])
                    ]
                ),
            ),
        )
        measure_pose(packet, objects, previous)
        previous = packet
        return packet["details"]["pose"]

    first = step(0, [(2, 1), (5, 1)])
    second = step(0.5, [(2, 4), (2, 9)])
    assert second["track_id"] == first["track_id"]
    assert second["landmarks"][0]["velocity_px_s"] == 6
    assert second["edges"][0]["extension_px"] == 2
    assert second["edges"][0]["angular_displacement_deg"] == 90
    assert step(1, [])["edges"][0]["length_px"] is None
    after = step(1.5, [(2, 4), (2, 9)])
    assert after["track_id"] == first["track_id"] and after["edges"][0]["extension_px"] is None
    assert step(4.1, [(2, 4), (2, 9)])["track_id"] != first["track_id"]


def test_overlay_uses_visibility_even_for_low_peak_scores():
    from reefvision_edge.acquisition_overlay import render

    frame = np.zeros((80, 160, 3), np.uint8)
    packet = dict(
        objects=[dict(box=(20, 20, 80, 20), score=0.02, class_name="Marker")],
        details=dict(
            skeleton=[[0, 1]],
            pose=dict(
                landmarks=[
                    dict(name="A", x=20, y=20, confidence=0.02, visible=True),
                    dict(name="B", x=80, y=20, confidence=0.02, visible=True),
                    dict(name="C", x=None, y=None, confidence=0.01, visible=False),
                ]
            ),
        ),
    )
    settings = dict(
        boxes=False,
        landmarks=False,
        landmark_labels=False,
        labels=False,
        confidence=False,
        timer=False,
        skeleton=False,
    )
    assert not render(frame, packet, settings, {}).any()
    assert render(frame, packet, settings | {"skeleton": True}, {})[20, 50].any()
    assert render(frame, packet, settings | {"landmarks": True}, {})[20, 20].any()
    assert render(frame, packet, settings | {"landmark_labels": True}, {}).any()
    assert not frame.any()
