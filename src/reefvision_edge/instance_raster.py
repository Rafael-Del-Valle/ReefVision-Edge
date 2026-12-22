"""Retain thresholded mask cells. Restore source pixel centres only on event export."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .geometry import LetterboxMapping


def pack_mask(mask: NDArray[Any], m: LetterboxMapping) -> dict[str, Any]:
    return dict(
        shape=mask.shape,
        pixels=base64.b64encode(np.packbits(mask).tobytes()).decode("ascii"),
        source=(m.source_width, m.source_height),
        target=(m.target_width, m.target_height),
        pad=(m.pad_x, m.pad_y),
        content=(round(m.source_width * m.scale), round(m.source_height * m.scale)),
        x=0,
        y=0,
    )


def shift_mask(raster: dict[str, Any] | None, x: int, y: int) -> dict[str, Any] | None:
    if not raster:
        return None
    return raster | dict(x=raster["x"] + x, y=raster["y"] + y)


def coco_raster(raster: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    h, w = raster["shape"]
    sw, sh = raster["source"]
    x, y = raster["x"], raster["y"]
    if not (
        1 <= w * h <= 16777216
        and 0 < sw <= width - x
        and 0 < sh <= height - y
        and 0 <= x < width
        and 0 <= y < height
        and width * height <= 134217728
    ):
        raise ValueError("Invalid or oversized instance raster extent. Select a smaller frame.")
    data = base64.b64decode(raster["pixels"], validate=True)
    if len(data) != (h * w + 7) // 8:
        raise ValueError("Stored mask cell count differs from the model output shape.")
    cells = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=h * w).reshape(h, w)

    def indices(axis: int, n: int, grid: int) -> NDArray[np.int64]:
        centres = raster["pad"][axis] + (np.arange(n) + 0.5) * raster["content"][axis] / n
        values: NDArray[np.int64] = np.minimum(
            (centres * grid / raster["target"][axis]).astype(np.int64), grid - 1
        )
        return values

    xs, ys = indices(0, sw, w), indices(1, sh, h)
    # COCO scans down columns, starting with the number of background pixels.
    # Process a bounded strip at a time, retaining runs across strip boundaries.
    stride = max(1, 1048576 // height)
    counts: list[int] = []
    offset = x * height
    previous = 0
    last = 0
    for start in range(0, sw, stride):
        index = xs[start : start + stride]
        strip = np.zeros((len(index), height), np.uint8)
        strip[:, y : y + sh] = cells[ys[None, :], index[:, None]]
        line = strip.ravel()
        changes = np.flatnonzero(np.diff(line, prepend=np.uint8(previous))) + offset
        if len(changes):
            if len(counts) + len(changes) > 2000000:
                raise ValueError("Mask exceeds the two-million-run COCO export limit.")
            counts.extend(np.diff(changes, prepend=last).tolist())
            last = int(changes[-1])
        previous = int(line[-1])
        offset += line.size
    if previous and offset < width * height:
        counts.append(offset - last)
        last = offset
    counts.append(width * height - last)
    return dict(size=[height, width], counts=counts)
