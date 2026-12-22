"""Dynamic two-class engineered detector with per-image RGB signals and true Conv computation."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tests.test_model_registry import valid_metadata


def graph(out: Path):
    out.mkdir(exist_ok=True, parents=True)
    info = helper.make_tensor_value_info
    weights = np.zeros((6, 3, 1, 1), np.float32)
    weights[4, 0] = 1
    weights[5, 2] = 1
    params = [
        numpy_helper.from_array(weights, "weights"),
        numpy_helper.from_array(np.array([32, 32, 16, 16, 0, 0], np.float32), "bias"),
        numpy_helper.from_array(np.array([3], np.int64), "axis"),
    ]
    inputs = [info("images", TensorProto.FLOAT, ["batch", 3, 64, 64])]
    outputs = [info("detections", TensorProto.FLOAT, ["batch", 6, 1])]
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["rgb"]),
        helper.make_node("Conv", ["rgb", "weights", "bias"], ["channels"], kernel_shape=[1, 1]),
        helper.make_node("Squeeze", ["channels", "axis"], ["detections"]),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "generated-batch", inputs, outputs, params),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    path = out / "generated-fp32.onnx"
    onnx.checker.check_model(model)
    onnx.save(model, path)
    meta = valid_metadata() | {
        "name": "Color control",
        "input_width": 64,
        "input_height": 64,
        "classes": {"0": "red", "1": "blue"},
        "output": {
            "layout": "Bx(4+classes)xN",
            "box_format": "xywh",
            "score_format": "class_probabilities",
        },
    }
    return path, meta
