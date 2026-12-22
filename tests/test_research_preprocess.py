import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from tests.fixtures.build_task_model import build_task_model
from tests.test_model_registry import registry

from reefvision_edge.inference import YoloOnnxDetector


@pytest.mark.parametrize(
    "layout,order,scale",
    [("nhwc", "bgr", "0_255"), ("nchw", "rgb", "minus1_1"), ("nchw", "rgb", "0_1")],
)
def test_classification_graph_sees_declared_tensor_contract(tmp_path, layout, order, scale):
    path, meta = build_task_model(tmp_path, "classification")
    prep = meta["preprocessing"]
    prep.update(layout=layout, color_order=order, scale=scale)
    meta["classes"] = {i: s for i, s in enumerate(("first", "second", "third"))}
    shape = [1, 64, 64, 3] if layout == "nhwc" else [1, 3, 64, 64]
    axes = [1, 2] if layout == "nhwc" else [2, 3]
    bias, divisor = {"0_255": (0, 255), "minus1_1": (1, 2), "0_1": (0, 1)}[scale]
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["images"], ["means"], axes=axes, keepdims=0),
            helper.make_node("Add", ["means", "bias"], ["adjusted"]),
            helper.make_node("Div", ["adjusted", "divisor"], ["probabilities"]),
        ],
        "channel_contract",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 3])],
        initializer=[
            numpy_helper.from_array(np.array(v, np.float32), n)
            for n, v in [("bias", bias), ("divisor", divisor)]
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.save(model, path)
    with path.open("rb") as f:
        loaded = registry(tmp_path).register(f, path.name, meta)
    frame = np.zeros((64, 64, 3), np.uint8)
    frame[:] = [31, 89, 173]
    result = YoloOnnxDetector(loaded, "cpu").predict(frame)
    values = [result.details["scores"][n] for n in ("first", "second", "third")]
    expected = frame[0, 0] if order == "bgr" else frame[0, 0, ::-1]
    assert np.allclose(values, expected / 255, atol=5e-5)
