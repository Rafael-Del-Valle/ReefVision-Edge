import numpy as np
import pytest
from tests.fixtures.build_task_model import build_task_model
from tests.test_model_registry import registry

from reefvision_edge.inference import YoloOnnxDetector
from reefvision_edge.model_registry import ModelRegistrationError


@pytest.mark.parametrize(
    "task",
    [
        "detection",
        "pose",
        "instance_segmentation",
        "semantic_segmentation",
        "classification",
        "tracking",
        "behavior",
        "anomaly",
    ],
)
def test_real_graph_registration_and_prediction(tmp_path, task):
    path, meta = build_task_model(tmp_path, task)
    with path.open("rb") as stream:
        model = registry(tmp_path).register(stream, path.name, meta)
    detector = YoloOnnxDetector(model, "cpu")
    frame = np.zeros((80, 160, 3), np.uint8)
    if task == "behavior":
        for _ in range(3):
            assert detector.predict(frame).status == "warming"
    result = detector.predict(frame)
    assert result.status == "ok"
    if task in {"detection", "tracking", "pose", "instance_segmentation"}:
        (obj,) = result.detections
        assert obj.class_name == "positive"
        assert obj.box == pytest.approx((40, 20, 120, 60))
        if task == "tracking":
            assert obj.track_id == 15
        if task == "pose":
            assert obj.keypoints[0] == pytest.approx((50, 25, 0.95))
        if task == "instance_segmentation":
            assert obj.mask
    else:
        assert not result.detections
        if task == "semantic_segmentation":
            assert result.details["regions"][1]["mask"]
        else:
            assert result.details["scores"]["positive"] == pytest.approx(0.85)
    assert model.metadata.countable == (
        task in {"detection", "tracking", "pose", "instance_segmentation"}
    )


def test_cross_task_output_refused_before_storing(tmp_path):
    path, meta = build_task_model(tmp_path, "detection")
    meta["task"] = "pose"
    meta["output"]["keypoints"] = ["a"]
    with path.open("rb") as stream, pytest.raises(ModelRegistrationError, match="keypoints"):
        registry(tmp_path).register(stream, path.name, meta)
    assert not (tmp_path / "models").exists()


def test_model_replacement_on_disk_fails_integrity_check(tmp_path):
    path, meta = build_task_model(tmp_path, "classification")
    with path.open("rb") as stream:
        model = registry(tmp_path).register(stream, path.name, meta)
    model.path.write_bytes(model.path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256"):
        YoloOnnxDetector(model, "cpu")


def test_half_precision_graph_requires_matching_metadata_and_executes(tmp_path):
    import onnx

    path, meta = build_task_model(tmp_path, "classification")
    graph = onnx.load(path)
    graph.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
    onnx.save(graph, path)
    meta["input_dtype"] = "float16"
    with path.open("rb") as f:
        model = registry(tmp_path).register(f, path.name, meta)
    result = YoloOnnxDetector(model, "cpu").predict(np.zeros((80, 160, 3), np.uint8))
    assert result.details["scores"]["positive"] == pytest.approx(0.85)
