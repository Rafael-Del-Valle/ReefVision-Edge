"""Regression controls for low-contrast segmentation proposal scores."""

import numpy as np
import pytest
from tests.fixtures.build_task_model import build_task_model

from reefvision_edge.domain import Detection, InferenceResult, ModelMetadata
from reefvision_edge.geometry import LetterboxMapping
from reefvision_edge.instance_raster import pack_mask
from reefvision_edge.task_adapters import decode_task
from reefvision_edge.tiling import run_tiled_inference

MAPPING = LetterboxMapping(64, 64, 64, 64, 1, 0, 0)


def decode(tmp_path, scores, *, task="instance_segmentation", nms="external"):
    _, data = build_task_model(tmp_path, task)
    data["confidence_threshold"] = 0.002
    data["output"]["nms"] = nms
    arrays = {
        "boxes": np.array([[[0, 0, 32, 32], [4, 0, 36, 32]]], np.float32),
        "classes": np.array([[0, 0]], np.int64),
        "scores": np.array([scores], np.float32),
    }
    if task == "instance_segmentation":
        arrays["masks"] = np.array([[[[1, 0]], [[0, 1]]]], np.float32)
    return decode_task(ModelMetadata.model_validate(data), arrays, MAPPING).detections


@pytest.mark.parametrize("scores", [(0.00218361, 0.00218365), (0.00218367, 0.00218362)])
def test_near_tied_mask_proposals_keep_raw_order_score_and_matching_raster(tmp_path, scores):
    (selected,) = decode(tmp_path, scores)
    assert selected.box == (0, 0, 32, 32)
    assert selected.score == float(np.float32(scores[0]))
    assert selected.raster == pack_mask(np.array([[True, False]]), MAPPING)


def test_rank_resolution_does_not_change_threshold_or_clear_winners(tmp_path):
    for scores in [(0.0019999, 0.0020001), (0.00218361, 0.00219501)]:
        (selected,) = decode(tmp_path, scores)
        assert selected.box == (4, 0, 36, 32)
        assert selected.score == float(np.float32(scores[1]))


def test_other_tasks_and_graph_suppression_are_unchanged(tmp_path):
    scores = (0.00218361, 0.00218365)
    (selected,) = decode(tmp_path, scores, task="detection")
    assert selected.box == (4, 0, 36, 32)
    assert len(decode(tmp_path, scores, nms="embedded")) == 2


def test_tiled_mask_merge_preserves_first_window_on_rank_tie():
    raster = pack_mask(np.array([[True]]), MAPPING)
    proposals = iter(
        [
            Detection(0, "coral", 0.00218361, (24, 8, 56, 40), raster=raster),
            Detection(0, "coral", 0.00218365, (0, 8, 32, 40), raster=raster),
        ]
    )
    outcome = run_tiled_inference(
        np.zeros((64, 88, 3), np.uint8),
        lambda _: InferenceResult((next(proposals),), 0.0, "test"),
        iou_threshold=0.45,
        tile_width=64,
        tile_height=64,
        overlap=0.5,
    )
    (selected,) = outcome.detections
    assert selected.raster["x"] == 0
    assert selected.score == 0.00218361
