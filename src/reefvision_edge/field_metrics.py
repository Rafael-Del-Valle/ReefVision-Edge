"""Per-frame image-space measurements separate from scientific count sheets."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

Record = dict[str, Any]


class Measurement(BaseModel):
    name: str = Field(min_length=1, max_length=96)
    operation: Literal["ratio", "fraction", "difference", "sum"] = "fraction"
    first: str = Field(min_length=1, max_length=160)
    second: str = Field(min_length=1, max_length=160)


def measure(
    objects: list[Record],
    details: Record,
    width: int,
    height: int,
    regions: dict[str, NDArray[np.float32]],
    rules: list[Measurement],
    exclusions: set[str] | None = None,
) -> Record:
    counts = Counter(o["class_name"] for o in objects)
    occupancy = Counter({name: 0 for name in regions})
    paths = []
    pose = []
    positions = []
    for obj in objects:
        x, y, b, d = obj["box"]
        center = ((x + b) / 2, (y + d) / 2)
        positions.append(center)
        for name, region in regions.items():
            inside = (
                cv2.pointPolygonTest(region, (center[0] / width, center[1] / height), False) >= 0
            )
            if inside != (name in (exclusions or ())):
                occupancy[name] += 1
        trail = obj.get("trail", [])
        if trail:
            paths.append(
                {
                    "track_id": obj["track_id"],
                    "displacement_px": math.dist(trail[0], trail[-1]),
                    "centroid_px": center,
                }
            )
        points = [p for p in obj.get("keypoints", []) if len(p) >= 3 and p[2] > 0]
        if len(points) > 1:
            pose.append(
                {
                    "track_id": obj["track_id"],
                    "first_to_last_px": math.dist(points[0][:2], points[-1][:2]),
                }
            )
    pixels = width * height
    semantic = {
        key: count / pixels for key, count in details.get("semantic_pixel_counts", {}).items()
    }
    instance_pixels = details.get("instance_union_pixels")
    values = {}
    for r in rules:
        a, b = counts[r.first], counts[r.second]
        denom = (a + b) if r.operation == "fraction" else b
        value: float | None
        if r.operation == "sum":
            value = a + b
        elif r.operation == "difference":
            value = a - b
        else:
            value = a / denom if denom else None
        values[r.name] = value
    # Bound the pairwise proximity calculation for crowded views, report omission explicitly.
    nearest = None
    if 1 < len(positions) <= 128:
        nearest = min(math.dist(a, b) for i, a in enumerate(positions) for b in positions[i + 1 :])
    return dict(
        measurements=values,
        region_occupancy=dict(occupancy),
        instance_coverage_fraction=instance_pixels / pixels
        if instance_pixels is not None
        else None,
        analyzed_frame_fraction=details["analyzed_source_pixels"] / pixels
        if "analyzed_source_pixels" in details
        else None,
        semantic_coverage=semantic,
        nearest_centroid_px=nearest,
        trajectories=paths[:256],
        pose_distances=pose[:256],
    )
