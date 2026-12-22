import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from tests.fixtures.build_task_model import build_task_model
from tests.test_model_registry import registry

from reefvision_edge.domain import ModelMetadata
from reefvision_edge.geometry import LetterboxMapping
from reefvision_edge.inference import YoloOnnxDetector
from reefvision_edge.model_registry import ModelRegistrationError
from reefvision_edge.task_adapters import decode_task


def embedded_nms_model(root):
    path, meta = build_task_model(root, "detection")
    meta["output"]["nms"] = "embedded"
    arrays = {
        "candidates": np.array([[[8, 8, 42, 42], [10, 10, 44, 44]]], np.float32),
        "weights": np.array([[[0.90, 0.85]]], np.float32),
        "labels": np.array([[1, 1]], np.int64),
        "limit": np.array([2], np.int64),
        "iou": np.array([0.95], np.float32),
        "conf": np.array([0.25], np.float32),
        "col": np.array(2, np.int64),
        "class_axis": np.array([1], np.int64),
    }
    op = helper.make_node
    nodes = [
        op("ReduceMean", ["images"], ["brightness"], keepdims=0),
        op("Mul", ["brightness", "weights"], ["confidences"]),
        op("NonMaxSuppression", ["candidates", "confidences", "limit", "iou", "conf"], ["kept"]),
        op("Gather", ["kept", "col"], ["indices"], axis=1),
        op("Squeeze", ["confidences", "class_axis"], ["candidate_scores"]),
        op("Gather", ["candidates", "indices"], ["boxes"], axis=1),
        op("Gather", ["candidate_scores", "indices"], ["scores"], axis=1),
        op("Gather", ["labels", "indices"], ["classes"], axis=1),
    ]
    value = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes,
        "embedded-nms",
        [value("images", TensorProto.FLOAT, [1, 3, "height", "width"])],
        [
            value("boxes", TensorProto.FLOAT, [1, "count", 4]),
            value("scores", TensorProto.FLOAT, [1, "count"]),
            value("classes", TensorProto.INT64, [1, "count"]),
        ],
        [numpy_helper.from_array(array, name) for name, array in arrays.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path, meta


@pytest.mark.parametrize("nms,expected", [("external", 1), ("embedded", 2)])
def test_dynamic_counts_and_embedded_suppression(tmp_path, nms, expected):
    path, meta = embedded_nms_model(tmp_path)
    meta["output"]["nms"] = nms
    with path.open("rb") as stream:
        model = registry(tmp_path).register(stream, path.name, meta)
    detector = YoloOnnxDetector(model, "cpu")
    frame = np.zeros((96, 96, 3), np.uint8)
    assert not detector.predict(frame).detections
    frame[:] = 255
    detected = detector.predict(frame).detections
    assert len(detected) == expected
    assert detected[0].box == pytest.approx((12, 12, 63, 63))
    assert all(obj.class_name == "positive" for obj in detected)


def test_dynamic_channels_remain_ambiguous(tmp_path):
    path, meta = embedded_nms_model(tmp_path)
    graph = onnx.load(path)
    graph.graph.input[0].type.tensor_type.shape.dim[1].dim_param = "channels"
    onnx.save(graph, path)
    with path.open("rb") as stream, pytest.raises(ModelRegistrationError, match="input"):
        registry(tmp_path).register(stream, path.name, meta)


@pytest.mark.parametrize("count", [2, 65537])
def test_live_output_candidate_cardinality_is_checked_before_decoding(tmp_path, count):
    _, data = build_task_model(tmp_path, "detection")
    meta = ModelMetadata.model_validate(data)
    mapping = LetterboxMapping(64, 64, 64, 64, 1, 0, 0)
    outputs = {
        "boxes": np.zeros((1, count, 4), np.float32),
        "scores": np.zeros((1, 1 if count == 2 else count), np.float32),
        "classes": np.zeros((1, count), np.int64),
    }
    with pytest.raises(ValueError, match="candidate"):
        decode_task(meta, outputs, mapping)
