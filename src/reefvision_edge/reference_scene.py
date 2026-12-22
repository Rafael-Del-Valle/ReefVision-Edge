"""Small registered grayscale comparisons for a fixed monitoring camera."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


def thumbnail(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    return cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA
    ).astype(np.float32)


class SceneReference:
    def __init__(self, frame: NDArray[np.uint8]) -> None:
        self.image = thumbnail(frame)
        self.shape = frame.shape[:2]
        self.sha256 = hashlib.sha256(frame.tobytes()).hexdigest()

    def compare(
        self, frame: NDArray[np.uint8], region: NDArray[Any] | None, exclude: bool = False
    ) -> tuple[dict[str, Any], NDArray[np.uint8] | None]:
        result: dict[str, Any] = {"reference_pixels_sha256": self.sha256, "status": "unregistered"}
        if tuple(frame.shape[:2]) != tuple(self.shape):
            return result | {"reason": "source dimensions changed"}, None
        current = thumbnail(frame)
        reference = self.image
        if min(np.std(reference), np.std(current)) < 6:
            return result | {"reason": "insufficient image texture"}, None
        move, score = cv2.phaseCorrelate(reference, current)
        if (
            not all(math.isfinite(n) for n in (*move, score))
            or score < 0.35
            or math.hypot(*move) > 6
        ):
            return result | {"reason": "registration confidence or displacement"}, None
        consistent = 0
        for y in [0, 60]:
            for x in [0, 80]:
                a = reference[y : y + 60, x : x + 80].copy()
                b = current[y : y + 60, x : x + 80].copy()
                local, quality = cv2.phaseCorrelate(a, b)
                if quality > 0.20 and math.dist(move, local) < 2:
                    consistent += 1
        if consistent < 3:
            return result | {"reason": "inconsistent registration across the image"}, None
        warp = np.array([[1, 0, -move[0]], [0, 1, -move[1]]], np.float32)
        warped = cv2.warpAffine(current, warp, (160, 120), borderMode=cv2.BORDER_REPLICATE)
        aligned = np.asarray(warped, dtype=np.float32)
        selection = np.ones((120, 160), np.uint8)
        if region is not None:
            selection.fill(int(exclude))
            points = np.rint(region * [159, 119]).astype(np.int32)
            cv2.fillPoly(selection, [points], int(not exclude))
        selection[:8, :] = selection[-8:, :] = selection[:, :8] = selection[:, -8:] = 0
        if int(selection.sum()) < 64:
            return result | {"reason": "region too small after removing registration borders"}, None
        a_low, a_high = np.percentile(reference, [15, 85])
        b_low, b_high = np.percentile(aligned, [15, 85])
        if min(a_high - a_low, b_high - b_low) < 12:
            return result | {"reason": "insufficient intensity range"}, None
        gain = float((a_high - a_low) / (b_high - b_low))
        if not 0.5 < gain < 2:
            return result | {"reason": "illumination outside supported range"}, None
        delta = (aligned - b_low) * gain + a_low - reference
        # Remove broad smooth illumination gradients. Hard shadow boundaries can remain.
        residual = delta - cv2.GaussianBlur(delta, (0, 0), 7)
        noise = float(np.median(np.abs(residual - np.median(residual))))
        changed = (np.abs(residual) > max(17, 6 * noise)).astype(np.uint8)
        changed = (
            cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(
                np.uint8, copy=False
            )
            & selection
        )
        count, components, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
        if count > 1:
            keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 12) + 1
            changed = np.isin(components, keep).astype(np.uint8)
        return result | {
            "status": "compared",
            "changed_percent": round(100 * float(changed.sum()) / float(selection.sum()), 3),
            "translation_thumbnail_px": [round(float(v), 2) for v in move],
            "alignment_response": round(float(score), 3),
            "gain": round(gain, 3),
        }, changed
