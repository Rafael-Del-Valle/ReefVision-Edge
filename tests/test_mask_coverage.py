from types import SimpleNamespace

import numpy as np
import pytest

from reefvision_edge.field_metrics import measure
from reefvision_edge.geometry import LetterboxMapping
from reefvision_edge.task_adapters import decode_task


def contract(task):
    return SimpleNamespace(
        classes={0: "surround", 1: "center"},
        countable=task.startswith("instance"),
        task=task,
        confidence_threshold=0.5,
        iou_threshold=0.5,
    )


def test_semantic_coverage_preserves_holes_rejection_and_padding():
    labels = np.zeros((32, 32), bool)
    labels[8:24, 8:24] = True
    prob = np.stack([~labels, labels]).astype(np.float32)[None]
    meta = contract("semantic_segmentation")
    square = LetterboxMapping(32, 32, 32, 32, 1, 0, 0)
    result = decode_task(meta, {"probabilities": prob}, square)
    assert measure([], result.details, 32, 32, {}, [])["semantic_coverage"] == {
        "surround": 0.75,
        "center": 0.25,
    }
    # The 16 visible rows exclude all vertical padding. Remove confidence for
    # one column inside the center. The full camera is twice the ROI width.
    prob[:, :, :, 8] = 0.1
    roi = LetterboxMapping(64, 32, 32, 32, 0.5, 0, 8)
    result = decode_task(meta, {"probabilities": prob}, roi)
    measured = measure([], result.details, 128, 32, {}, [])
    assert measured["semantic_coverage"] == pytest.approx({"surround": 0.25, "center": 15 / 64})


def test_exact_instance_union_counts_thin_structures_and_holes():
    mask = np.zeros((1, 2, 32, 32), np.float32)
    mask[0, 0, 4:28, 4:28] = 1
    mask[0, 0, 8:24, 8:24] = 0
    mask[0, 1, :, 16] = 1
    outputs = {
        "masks": mask,
        "boxes": np.array([[[4, 4, 28, 28], [15, 0, 17, 32]]], np.float32),
        "scores": np.array([[0.9, 0.8]], np.float32),
        "classes": np.array([[0, 1]], np.int64),
    }
    meta = contract("instance_segmentation")
    meta.output = None
    result = decode_task(meta, outputs, LetterboxMapping(32, 32, 32, 32, 1, 0, 0))
    measured = measure([], result.details, 32, 32, {}, [])
    assert measured["instance_coverage_fraction"] == np.any(mask[0], axis=0).mean()
