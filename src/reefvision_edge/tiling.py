from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

from reefvision_edge.domain import Detection, InferenceResult
from reefvision_edge.instance_raster import shift_mask

THESIS_TILE_WIDTH = 1920
THESIS_TILE_HEIGHT = 1344
THESIS_TILE_OVERLAP = 0.4


def mask_rank(score: float) -> float:
    """Share one stable priority across mask suppression and camera tracking."""
    return round(score, 5)


class TileWindow(NamedTuple):
    x: int
    y: int
    width: int
    height: int


def _anchors(length: int, tile_length: int, overlap: float) -> tuple[int, ...]:
    if length <= tile_length:
        return (0,)
    stride = max(1, round(tile_length * (1 - overlap)))
    anchors = list(range(0, length - tile_length + 1, stride))
    final = length - tile_length
    if anchors[-1] != final:
        anchors.append(final)
    return tuple(anchors)


def tile_windows(
    frame_width: int,
    frame_height: int,
    tile_width: int = THESIS_TILE_WIDTH,
    tile_height: int = THESIS_TILE_HEIGHT,
    overlap: float = THESIS_TILE_OVERLAP,
    *,
    overlap_y: float | None = None,
) -> tuple[TileWindow, ...]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError("Tile dimensions must be positive.")
    vertical = overlap if overlap_y is None else overlap_y
    if not (0 <= overlap < 1 and 0 <= vertical < 1):
        raise ValueError("Tile overlap must be in [0, 1).")
    width = min(frame_width, tile_width)
    height = min(frame_height, tile_height)
    xs, ys = _anchors(frame_width, width, overlap), _anchors(frame_height, height, vertical)
    if len(xs) * len(ys) > 4096:
        raise ValueError(
            "Tile layout exceeds 4,096 calls per frame. Increase tile size or reduce overlap."
        )
    return tuple(TileWindow(x, y, width, height) for y in ys for x in xs)


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x_min = max(first[0], second[0])
    y_min = max(first[1], second[1])
    x_max = min(first[2], second[2])
    y_max = min(first[3], second[3])
    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def merge_tiled_detections(
    detections: Sequence[Detection], iou_threshold: float, *, instance_masks: bool = False
) -> tuple[Detection, ...]:
    # Near-equal mask proposals can swap order across FP32 kernels and suppress
    # entirely different instances. Rank to five decimal places (1e-5 score
    # resolution), retaining graph/window order within each bin. Eligibility and
    # the reported probability always use the original score.
    def rank(item: Detection) -> float:
        return mask_rank(item.score) if instance_masks else item.score

    ordered = sorted(detections, key=rank, reverse=True)
    kept: list[Detection] = []
    while ordered:
        selected = ordered.pop(0)
        kept.append(selected)
        ordered = [
            candidate
            for candidate in ordered
            if candidate.class_id != selected.class_id
            or _detection_iou(candidate, selected) <= iou_threshold
        ]
    return tuple(kept)


def _detection_iou(first: Detection, second: Detection) -> float:
    envelope_iou = _iou(first.box, second.box)
    if not envelope_iou or not (first.oriented_corners and second.oriented_corners):
        return envelope_iou
    a = np.array(first.oriented_corners, np.float32)
    b = np.array(second.oriented_corners, np.float32)
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersection
    return min(1.0, max(0.0, intersection / union)) if union > 0 else 0.0


def run_tiled_inference(
    frame: NDArray[np.uint8],
    predict_tile: Callable[[NDArray[np.uint8]], InferenceResult],
    *,
    iou_threshold: float,
    tile_width: int = THESIS_TILE_WIDTH,
    tile_height: int = THESIS_TILE_HEIGHT,
    overlap: float = THESIS_TILE_OVERLAP,
    overlap_y: float | None = None,
) -> InferenceResult:
    detections: list[Detection] = []
    latency_ms = 0.0
    provider = ""
    height, width = frame.shape[:2]
    for window in tile_windows(
        width, height, tile_width, tile_height, overlap, overlap_y=overlap_y
    ):
        tile = frame[
            window.y : window.y + window.height,
            window.x : window.x + window.width,
        ]
        result = predict_tile(tile)
        latency_ms += result.latency_ms
        provider = result.provider
        detections.extend(
            replace(
                detection,
                raster=shift_mask(detection.raster, window.x, window.y),
                oriented_corners=tuple(
                    (x + window.x, y + window.y) for x, y in detection.oriented_corners
                ),
                keypoints=tuple(
                    (x + window.x, y + window.y, c) if c > 0 else (0.0, 0.0, 0.0)
                    for x, y, c in detection.keypoints
                ),
                mask=tuple(
                    tuple((x + window.x, y + window.y) for x, y in polygon)
                    for polygon in detection.mask
                ),
                box=(
                    detection.box[0] + window.x,
                    detection.box[1] + window.y,
                    detection.box[2] + window.x,
                    detection.box[3] + window.y,
                ),
            )
            for detection in result.detections
        )
    return InferenceResult(
        detections=merge_tiled_detections(
            detections, iou_threshold, instance_masks=any(d.raster is not None for d in detections)
        ),
        latency_ms=latency_ms,
        provider=provider,
    )
