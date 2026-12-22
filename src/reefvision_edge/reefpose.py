"""Single-animal ReefPose-S. Keep ordered anatomy independent of local track IDs."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .domain import Detection, InferenceResult, ModelMetadata, PoseOutput
from .geometry import LetterboxMapping

Record = dict[str, Any]


def prepare_pose(
    frame: NDArray[np.uint8], width: int, height: int
) -> tuple[NDArray[np.float32], LetterboxMapping]:
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (width - rw) // 2, (height - rh) // 2
    rgb = np.ascontiguousarray(frame[:, :, ::-1], dtype=np.float32) / np.float32(255)
    # Resize normalized floats. OpenCV INTER_LINEAR uses half-pixel centres.
    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    tensor = np.zeros((1, 3, height, width), np.float32)
    tensor[0, :, top : top + rh, left : left + rw] = resized.transpose(2, 0, 1)
    return tensor, LetterboxMapping(w, h, width, height, scale, left, top)


def pose_shapes(meta: ModelMetadata) -> dict[str, tuple[int, ...]]:
    assert meta.anatomy and isinstance(meta.output, PoseOutput)
    k = len(meta.anatomy["landmarks"])
    return {
        "heatmaps": (1, k, meta.input_height // 4, meta.input_width // 4),
        "visibility_logits": (1, k),
    }


def sigmoid(values: NDArray[Any]) -> NDArray[Any]:
    with np.errstate(over="ignore"):
        result: NDArray[Any] = np.reciprocal(np.float32(1) + np.exp(-values))
        return result


def decode_pose(
    meta: ModelMetadata, outputs: dict[str, NDArray[Any]], m: LetterboxMapping
) -> InferenceResult:
    assert meta.anatomy and isinstance(meta.output, PoseOutput)
    for name, shape in pose_shapes(meta).items():
        if outputs[name].shape != shape or not np.isfinite(outputs[name]).all():
            raise ValueError(f"ReefPose requires finite {name} logits with shape {shape}.")
    heat = sigmoid(outputs["heatmaps"][0])
    vis = sigmoid(outputs["visibility_logits"][0])
    rw = max(1, round(m.source_width * m.scale))
    rh = max(1, round(m.source_height * m.scale))
    landmarks = []
    order = {}
    for i, descriptor in enumerate(meta.anatomy["landmarks"]):
        order[descriptor["landmark_id"]] = i
        row, col = divmod(int(heat[i].argmax()), heat.shape[2])
        confidence = float(heat[i, row, col] * vis[i])
        visible = (
            float(vis[i]) >= meta.output.visibility_threshold
            and confidence >= meta.confidence_threshold
        )
        x = (col * 4 - m.pad_x) * m.source_width / rw
        y = (row * 4 - m.pad_y) * m.source_height / rh
        landmarks.append(
            dict(
                id=descriptor["landmark_id"],
                name=descriptor["name"],
                x=min(max(0.0, x), m.source_width - 1.0) if visible else None,
                y=min(max(0.0, y), m.source_height - 1.0) if visible else None,
                confidence=confidence,
                visibility=float(vis[i]),
                visible=visible,
            )
        )
    edges = [[order[e["source_id"]], order[e["target_id"]]] for e in meta.anatomy["skeleton"]]
    active = [p for p in landmarks if p["visible"]]
    detections: tuple[Detection, ...] = ()
    if active:
        # Display / association extent of visible points only. No box head in ReefPose-S.
        box = (
            min(p["x"] for p in active),
            min(p["y"] for p in active),
            max(p["x"] for p in active) + 1,
            max(p["y"] for p in active) + 1,
        )
        detections = (Detection(0, meta.classes[0], max(p["confidence"] for p in active), box),)
    pose = dict(
        schema_id=meta.anatomy["schema_id"],
        landmarks=landmarks,
        confidence_threshold=meta.confidence_threshold,
        visibility_threshold=meta.output.visibility_threshold,
        box_semantics="visible landmark extent, maximum visible landmark confidence",
    )
    return InferenceResult(detections, 0, "", details=dict(pose=pose, skeleton=edges))


def measure_pose(packet: Record, objects: list[Record], previous: Record | None) -> None:
    """Compare only observed, adjacent points on the same track and camera clock."""
    pose = packet["details"]["pose"]
    track = objects[0]["track_id"] if objects else None
    pose["track_id"] = track
    prior = previous["details"].get("pose") if previous else None
    dt: float | None = None
    source_clock = packet.get("source_ms") is not None
    if track is not None and prior and previous and prior["track_id"] == track:
        if source_clock and previous.get("source_ms") is not None:
            dt = (packet["source_ms"] - previous["source_ms"]) / 1000
        elif not source_clock and previous.get("source_ms") is None:
            dt = packet["captured_monotonic"] - previous["captured_monotonic"]
        if dt is not None and dt <= 0:
            dt = None
    pose["clock"] = "media" if source_clock else "capture_monotonic"
    pose["interval_s"] = dt
    points = pose["landmarks"]
    for i, p in enumerate(points):
        distance = None
        if dt and prior and p["visible"]:
            q = prior["landmarks"][i]
            if q["visible"] and q["id"] == p["id"]:
                distance = math.hypot(p["x"] - q["x"], p["y"] - q["y"])
        p.update(
            displacement_px=distance,
            velocity_px_s=distance / dt if distance is not None and dt else None,
        )
    pose["edges"] = []
    for index, (a, b) in enumerate(packet["details"]["skeleton"]):
        start, end = points[a], points[b]
        length = angle = extension = rotation = None
        if start["visible"] and end["visible"]:
            dx, dy = end["x"] - start["x"], end["y"] - start["y"]
            length = math.hypot(dx, dy)
            if length:
                angle = math.degrees(math.atan2(dy, dx))
            if dt and prior:
                old = prior["edges"][index]
                if old["length_px"] is not None:
                    extension = length - old["length_px"]
                if angle is not None and old["orientation_deg"] is not None:
                    rotation = (angle - old["orientation_deg"] + 180) % 360 - 180
        pose["edges"].append(
            dict(
                source_id=start["id"],
                target_id=end["id"],
                length_px=length,
                orientation_deg=angle,
                extension_px=extension,
                angular_displacement_deg=rotation,
            )
        )
    pose["definitions"] = {
        "coordinates": "Source pixels, x right, y down. No physical calibration.",
        "landmarks": "Per-point displacement (px) and speed (px/s) since previous tracked sample.",
        "edges": "Source to target. Length (px), clockwise orientation from +x (degrees), "
        "length change (px) and shortest signed angular change (degrees).",
        "identity": "Camera-local track inferred by centre proximity. Identity unverified.",
    }
