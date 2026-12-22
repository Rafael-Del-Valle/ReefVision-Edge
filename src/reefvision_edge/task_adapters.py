"""Validated named ONNX output contracts. All geometry exits in source-frame pixels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import degrees, prod
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from reefvision_edge.domain import Detection, InferenceResult, ModelMetadata, TaskOutput
from reefvision_edge.geometry import LetterboxMapping, restore_box
from reefvision_edge.instance_raster import pack_mask
from reefvision_edge.reefpose import decode_pose, pose_shapes
from reefvision_edge.tiling import merge_tiled_detections


def input_shape(meta: ModelMetadata) -> list[int]:
    shape = (
        [1, meta.input_height, meta.input_width, 3]
        if meta.preprocessing.layout == "nhwc"
        else [1, 3, meta.input_height, meta.input_width]
    )
    if meta.task == "behavior" and isinstance(meta.output, TaskOutput):
        shape.insert(1, meta.output.window_frames)
    return shape


def validate_signature(meta: ModelMetadata, outputs: Sequence[Any]) -> None:
    if meta.format == "reefpose_s_v1":
        shapes = pose_shapes(meta)
        if len(outputs) != 2 or any(
            t.name not in shapes or t.type != "tensor(float)" or tuple(t.shape) != shapes[t.name]
            for t in outputs
        ):
            raise ValueError(f"ReefPose requires named float32 outputs {shapes}.")
        return
    if not isinstance(meta.output, TaskOutput):
        raise ValueError("Task output metadata required.")
    classes = len(meta.classes)
    expected: dict[str, tuple[int | None, ...]] = {}
    if meta.countable:
        coordinates = 5 if meta.task == "oriented_detection" else 4
        expected = {"boxes": (1, None, coordinates), "scores": (1, None), "classes": (1, None)}
        if meta.task == "pose":
            expected["keypoints"] = (1, None, len(meta.output.keypoints), 3)
        if meta.task == "tracking":
            expected["track_ids"] = (1, None)
        if meta.task == "instance_segmentation":
            expected["masks"] = (1, None, None, None)
    elif meta.task == "semantic_segmentation":
        expected["probabilities"] = (1, classes, None, None)
    else:
        expected["probabilities"] = (1, classes)
    by_name = {tensor.name: tensor for tensor in outputs}
    if set(by_name) != set(expected):
        raise ValueError(f"{meta.task} requires named outputs {', '.join(expected)}.")
    for name, spec in expected.items():
        node = by_name[name]
        dtype = "tensor(int64)" if name in {"classes", "track_ids"} else "tensor(float)"
        shape = node.shape
        fixed_axes = [dim for axis, dim in enumerate(shape) if not (meta.countable and axis == 1)]
        if (
            node.type != dtype
            or len(shape) != len(spec)
            or any(not isinstance(dim, int) or dim < 1 for dim in fixed_axes)
            or any(
                want is not None and actual != want
                for actual, want in zip(shape, spec, strict=True)
            )
            or prod(dim for dim in shape if isinstance(dim, int)) > 16_777_216
        ):
            raise ValueError(f"Invalid output {name}: expected {dtype} {spec}.")
        if meta.countable and isinstance(shape[1], int):
            box_count = by_name["boxes"].shape[1]
            if not 0 <= shape[1] <= 65536 or (isinstance(box_count, int) and shape[1] != box_count):
                raise ValueError("Instance outputs must use the same bounded candidate dimension.")


def _probabilities(values: NDArray[Any]) -> None:
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Expected finite probability values between zero and one.")


def _source_label_counts(
    labels: NDArray[Any], mapping: LetterboxMapping, categories: int
) -> list[int]:
    """Weight output cells by the number of source pixel centers sampling them."""

    def weights(source: int, target: int, pad: int, cells: int) -> NDArray[np.int64]:
        content = round(source * mapping.scale)
        centers = pad + (np.arange(source) + 0.5) * content / source
        indices = np.minimum((centers * cells / target).astype(np.int64), cells - 1)
        return np.bincount(indices, minlength=cells).astype(np.int64)

    h, w = labels.shape
    xs = weights(mapping.source_width, mapping.target_width, mapping.pad_x, w)
    ys = weights(mapping.source_height, mapping.target_height, mapping.pad_y, h)
    counts = np.zeros(categories, np.int64)
    for y in np.flatnonzero(ys):
        row = np.bincount(labels[y], weights=xs, minlength=categories)
        counts += row.astype(np.int64) * ys[y]
    return [int(count) for count in counts]


def _contours(
    mask: NDArray[Any], mapping: LetterboxMapping
) -> tuple[tuple[tuple[int, int], ...], ...]:
    # Contours are a bounded display/export approximation of the thresholded mask.
    h, w = mask.shape
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:128]:
        outline = cv2.approxPolyDP(contour, 0.5, True).reshape(-1, 2)
        if len(outline) < 3:
            continue
        points = outline[:: max(1, (len(outline) + 511) // 512)].astype(float)
        points[:, 0] = np.clip(
            (points[:, 0] * mapping.target_width / w - mapping.pad_x) / mapping.scale,
            0,
            mapping.source_width - 1,
        )
        points[:, 1] = np.clip(
            (points[:, 1] * mapping.target_height / h - mapping.pad_y) / mapping.scale,
            0,
            mapping.source_height - 1,
        )
        polygons.append(tuple((round(float(x)), round(float(y))) for x, y in points))
    return tuple(polygons)


def decode_task(
    meta: ModelMetadata, outputs: dict[str, NDArray[Any]], mapping: LetterboxMapping
) -> InferenceResult:
    if getattr(meta, "format", None) == "reefpose_s_v1":
        return decode_pose(meta, outputs, mapping)
    if not meta.countable:
        values = outputs["probabilities"][0]
        _probabilities(values)
        if meta.task == "semantic_segmentation":
            best = values.argmax(axis=0)
            accepted = values.max(axis=0) >= meta.confidence_threshold
            classes = len(meta.classes)
            counts = _source_label_counts(np.where(accepted, best, classes), mapping, classes + 1)
            regions = [
                {
                    "class_id": i,
                    "class_name": name,
                    "mask": _contours((best == i) & accepted, mapping),
                }
                for i, name in sorted(meta.classes.items())
            ]
            return InferenceResult(
                (),
                0,
                "",
                details={
                    "regions": regions,
                    "semantic_pixel_counts": {name: counts[i] for i, name in meta.classes.items()},
                    "analyzed_source_pixels": mapping.source_width * mapping.source_height,
                },
            )
        scores = {meta.classes[i]: float(value) for i, value in enumerate(values)}
        return InferenceResult(
            (),
            0,
            "",
            details={
                "scores": scores,
                "accepted": [
                    name for name, score in scores.items() if score >= meta.confidence_threshold
                ],
            },
        )
    # A graph can yield a different number after NMS for every frame. Validate
    # the actual cardinality before indexing any independently returned array.
    candidate_count = outputs["boxes"].shape[1]
    if candidate_count > 65536 or any(
        array.shape[1] != candidate_count or array.size > 16_777_216 for array in outputs.values()
    ):
        raise ValueError("Instance outputs must use the same bounded candidate dimension.")
    boxes = outputs["boxes"][0]
    scores = outputs["scores"][0]
    ids = outputs["classes"][0]
    _probabilities(scores)
    if not np.isfinite(boxes).all() or (ids < 0).any() or (ids >= len(meta.classes)).any():
        raise ValueError("Model returned nonfinite box geometry or unknown class ID.")
    if "keypoints" in outputs:
        landmarks = outputs["keypoints"][0]
        if not np.isfinite(landmarks).all():
            raise ValueError("Pose landmarks must be finite.")
        _probabilities(landmarks[:, :, 2])
    if "masks" in outputs:
        _probabilities(outputs["masks"])
    selected = np.flatnonzero(scores >= meta.confidence_threshold)
    if selected.size > 16384:
        raise ValueError("Object output exceeds the 16384 accepted candidate limit.")
    objects = []
    indices: dict[int, int] = {}
    for i in selected:
        oriented: tuple[tuple[float, float], ...] = ()
        if meta.task == "oriented_detection":
            cx, cy, width, height, angle = map(float, boxes[i])
            if width <= 0 or height <= 0:
                continue
            corners = cv2.boxPoints(((cx, cy), (width, height), degrees(angle)))
            if not np.isfinite(corners).all():
                raise ValueError("Oriented rectangle produced nonfinite vertices.")
            corners[:, 0] = (corners[:, 0] - mapping.pad_x) / mapping.scale
            corners[:, 1] = (corners[:, 1] - mapping.pad_y) / mapping.scale
            bounds = np.array(
                [
                    [0, 0],
                    [mapping.source_width, 0],
                    [mapping.source_width, mapping.source_height],
                    [0, mapping.source_height],
                ],
                np.float32,
            )
            area, visible = cv2.intersectConvexConvex(corners, bounds)
            if area <= 0:
                continue
            visible = visible.reshape(-1, 2)
            box = (
                float(visible[:, 0].min()),
                float(visible[:, 1].min()),
                float(visible[:, 0].max()),
                float(visible[:, 1].max()),
            )
            oriented = tuple((float(corners[j, 0]), float(corners[j, 1])) for j in range(4))
        else:
            box = restore_box(tuple(boxes[i].tolist()), mapping)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        cid = int(ids[i])
        track = int(outputs["track_ids"][0, i]) if "track_ids" in outputs else None
        obj = Detection(
            cid, meta.classes[cid], float(scores[i]), box, track, oriented_corners=oriented
        )
        indices[id(obj)] = int(i)
        objects.append(obj)
    embedded_nms = isinstance(meta.output, TaskOutput) and meta.output.nms == "embedded"
    kept = (
        tuple(objects)
        if embedded_nms
        else merge_tiled_detections(
            objects, meta.iou_threshold, instance_masks=meta.task == "instance_segmentation"
        )
    )
    result = []
    union = np.zeros(outputs["masks"].shape[-2:], dtype=bool) if "masks" in outputs else None
    for obj in kept:
        i = indices[id(obj)]
        if "keypoints" in outputs:
            points = tuple(
                (
                    (float(x) - mapping.pad_x) / mapping.scale if conf > 0 else 0.0,
                    (float(y) - mapping.pad_y) / mapping.scale if conf > 0 else 0.0,
                    float(conf),
                )
                for x, y, conf in landmarks[i]
            )
            obj = replace(obj, keypoints=points)
        if union is not None:
            mask = outputs["masks"][0, i] >= 0.5
            union |= mask
            obj = replace(obj, mask=_contours(mask, mapping), raster=pack_mask(mask, mapping))
        result.append(obj)
    details = {}
    if union is not None:
        details["instance_union_pixels"] = _source_label_counts(union, mapping, 2)[1]
        details["analyzed_source_pixels"] = mapping.source_width * mapping.source_height
    return InferenceResult(tuple(result), 0, "", details=details)
