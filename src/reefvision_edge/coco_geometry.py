"""Pixel area of the visible union of COCO polygon components."""

from collections.abc import Sequence

import numpy as np


def polygon_mask_area(rings: Sequence[Sequence[Sequence[float]]], width: int, height: int) -> int:
    """Count the union of vertical pixel runs using the COCO five-subpixel boundary convention."""
    runs: list[tuple[int, int]] = []
    for ring in rings:
        if len(ring) < 3:
            continue
        polygon = np.trunc(np.asarray(ring, dtype=np.float64) * 5 + 0.5).astype(np.int64)
        crossings: list[int] = []
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
            delta = end - start
            if not delta[0]:
                continue  # A vertical boundary never crosses a column center.
            forward_x = abs(delta[0]) >= abs(delta[1])
            axis = 0 if forward_x else 1
            if delta[axis] < 0:
                start, end = end, start
                delta = -delta
            step = np.arange(int(delta[axis]) + 1)
            along = start[axis] + step
            across = np.trunc(start[1 - axis] + (delta[1 - axis] / delta[axis]) * step + 0.5)
            xs, ys = (along, across) if forward_x else (across, along)
            left = np.minimum(xs[:-1], xs[1:]).astype(np.int64)
            # Downsample a crossing at subpixel 5*x + 2 to source column x.
            valid = (xs[:-1] != xs[1:]) & (left % 5 == 2) & (left >= 0) & (left < width * 5)
            x = left[valid] // 5
            y = np.minimum(ys[:-1], ys[1:])[valid].astype(np.int64)
            boundary = x * height + np.clip((y + 2) // 5, 0, height)
            crossings.extend(boundary.tolist())
        crossings.sort()
        runs.extend(zip(crossings[::2], crossings[1::2], strict=True))
    area = 0
    end_of_union = 0
    for first, last in sorted(runs):
        area += max(0, last - max(first, end_of_union))
        end_of_union = max(end_of_union, last)
    return area
