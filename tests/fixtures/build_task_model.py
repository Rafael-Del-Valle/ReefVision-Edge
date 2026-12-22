"""Small deterministic ONNX graphs for checking task contracts without external assets."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_task_model(directory: Path, task: str):
    image_shape = [1, 4, 3, 64, 64] if task == "behavior" else [1, 3, 64, 64]
    outputs = {}
    layout = "class_probabilities"
    options = {}
    if task == "oriented_detection":
        # Two crossing long objects share their enclosing box. The first object
        # has a duplicate, which rotated IoU suppression must discard.
        outputs["boxes"] = np.array(
            [[[32, 32, 40, 6, np.pi / 4], [32, 32, 40, 6, -np.pi / 4], [32, 32, 40, 6, np.pi / 4]]],
            np.float32,
        )
        outputs["scores"] = np.array([[0.95, 0.90, 0.8]], np.float32)
        outputs["classes"] = np.array([[1, 1, 1]], np.int64)
        layout = "cxcywh_radians_scores_classes"
    elif task in {"instance_segmentation", "pose", "tracking", "detection"}:
        outputs["boxes"] = np.array([[[16, 24, 48, 40]]], np.float32)
        outputs["scores"] = np.array([[0.9]], np.float32)
        outputs["classes"] = np.array([[1]], np.int64)
        layout = "xyxy_scores_classes"
        if task == "instance_segmentation":
            mask = np.zeros((1, 1, 16, 16), np.float32)
            mask[:, :, 6:10, 4:12] = 1
            outputs["masks"] = mask
        if task == "pose":
            outputs["keypoints"] = np.array([[[[20, 26, 0.95], [40, 37, 0.9]]]], np.float32)
            options = dict(keypoints=["a", "b"], skeleton=[[0, 1]])
        if task == "tracking":
            outputs["track_ids"] = np.array([[15]], np.int64)
    elif task == "semantic_segmentation":
        arr = np.zeros((1, 2, 16, 16), np.float32)
        arr[:, 0] = 1
        arr[:, 0, 6:10, 4:12] = 0
        arr[:, 1, 6:10, 4:12] = 1
        outputs["probabilities"] = arr
        layout = "class_probability_map"
    else:
        outputs["probabilities"] = np.array([[0.15, 0.85]], np.float32)
        if task == "behavior":
            options = dict(window_frames=4)
    nodes = []
    output_infos = []
    for name, value in outputs.items():
        tensor = numpy_helper.from_array(value)
        if task == "oriented_detection" and name == "scores":
            nodes.extend(
                [
                    helper.make_node("Constant", [], ["base"], value=tensor),
                    helper.make_node("ReduceMean", ["images"], ["brightness"], keepdims=0),
                    helper.make_node(
                        "Constant",
                        [],
                        ["weight"],
                        value=numpy_helper.from_array(np.array(0.01, np.float32)),
                    ),
                    helper.make_node("Mul", ["brightness", "weight"], ["delta"]),
                    helper.make_node("Add", ["base", "delta"], [name]),
                ]
            )
        else:
            nodes.append(helper.make_node("Constant", [], [name], value=tensor))
        output_infos.append(helper.make_tensor_value_info(name, tensor.data_type, value.shape))
    graph = helper.make_graph(
        nodes,
        "engineering-fixture",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, image_shape)],
        output_infos,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = directory / f"{task}.onnx"
    onnx.save(model, path)
    return path, {
        "name": f"Fixture {task}",
        "format": "reefvision_onnx_v1",
        "version": "1.0",
        "task": task,
        "input_width": 64,
        "input_height": 64,
        "classes": {0: "negative", 1: "positive"},
        "preprocessing": {"color_order": "rgb", "scale": "0_1", "letterbox": "centered"},
        "output": {"layout": layout, **options},
    }
