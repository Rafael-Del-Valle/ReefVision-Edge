"""Random deterministic weights for a 640px convolution workload, without external assets."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from tests.fixtures.build_gpu_acceptance_model import build_gpu_acceptance_model


def build_benchmark_detector(path: Path) -> Path:
    build_gpu_acceptance_model(path)
    model = onnx.load(path)
    graph = model.graph
    dims = graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value = dims[3].dim_value = 640
    rng = np.random.default_rng(42)
    prev, channels = "images", 3
    conv_nodes = []
    for i, count in enumerate([16, 32, 64, 64]):
        name = f"weights{i}"
        weights = (rng.standard_normal((count, channels, 3, 3)) * 0.1).astype(np.float32)
        graph.initializer.append(numpy_helper.from_array(weights, name))
        conv_nodes.extend(
            [
                helper.make_node(
                    "Conv",
                    [prev, name],
                    [f"conv{i}"],
                    kernel_shape=[3, 3],
                    strides=[2, 2],
                    pads=[1, 1, 1, 1],
                ),
                helper.make_node("Relu", [f"conv{i}"], [f"feat{i}"]),
            ]
        )
        prev, channels = f"feat{i}", count
    old_nodes = list(graph.node)
    old_nodes[0].input[0] = prev
    del graph.node[:]
    graph.node.extend([*conv_nodes, *old_nodes])
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path
