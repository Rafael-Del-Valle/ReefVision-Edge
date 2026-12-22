"""Validate a portable station calibration before OpenCV or SQLite receives it."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

import numpy as np

from reefvision_edge.spatial_geometry import Geometry


def validate_profile(p: dict[str, Any]) -> Geometry:
    try:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", p["id"]):
            raise ValueError("Invalid calibration identity.")
        datetime.fromisoformat(p["date"])
        if (
            p["frame"] != "left_camera_x_right_y_down_z_forward"
            or p["model"] != "OpenCV pinhole + lens distortion"
        ):
            raise ValueError("Unsupported camera model or coordinate frame.")
        w, h = p["size"]
        if any(type(v) is not int or not 16 <= v <= 8192 for v in (w, h)) or w * h > 9_000_000:
            raise ValueError("Invalid calibration image size.")
        for k in ("k1", "k2"):
            a = np.asarray(p[k], dtype=float)
            if (
                a.shape != (3, 3)
                or not np.isfinite(a).all()
                or not 0.15 * w < a[0, 0] < 12 * w
                or not 0.15 * h < a[1, 1] < 20 * max(w, h)
                or not np.allclose(a[2], [0, 0, 1])
                or not np.allclose([a[0, 1], a[1, 0]], [0, 0])
            ):
                raise ValueError("Invalid camera intrinsic matrix.")
        for k in ("d1", "d2"):
            a = np.asarray(p[k], dtype=float)
            if a.shape not in [(4,), (5,), (8,), (12,), (14,)] or not np.isfinite(a).all():
                raise ValueError("Invalid lens distortion coefficients.")
        rotation = np.asarray(p["rotation"], dtype=float)
        if (
            rotation.shape != (3, 3)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not math.isclose(float(np.linalg.det(rotation)), 1, abs_tol=1e-6)
        ):
            raise ValueError("Invalid rigid camera rotation.")
        t = np.asarray(p["translation"], dtype=float)
        b = float(p["baseline_m"])
        if (
            t.shape != (3,)
            or not b >= 0.001
            or not math.isfinite(b)
            or not math.isclose(b, np.linalg.norm(t), rel_tol=1e-6)
        ):
            raise ValueError("Translation and calibration baseline disagree.")
        residuals = [p["rms_px"], *p["camera_rms_px"]]
        if (
            len(residuals) != 3
            or not all(0 <= float(x) <= 1.5 for x in residuals)
            or not 0 <= float(p["baseline_jackknife_se_m"]) <= 0.1 * b
        ):
            raise ValueError(
                "Calibration residuals or baseline uncertainty exceed the supported limits."
            )
        if (
            type(p["samples"]) is not int
            or not 8 <= p["samples"] <= 48
            or len(p["sync_errors_ms"]) != p["samples"]
        ):
            raise ValueError("Invalid calibration sample count.")
        if any(x is not None and not 0 <= x <= p["tolerance_ms"] for x in p["sync_errors_ms"]):
            raise ValueError("Invalid calibration sample synchronization.")
        g = Geometry(p)
        calculated = g.cameras()
        if len(p["cameras"]) != 2:
            raise ValueError("Calibration must contain two camera coordinate frames.")
        for actual, expected in zip(p["cameras"], calculated, strict=True):
            for key in ("origin_m", "directions"):
                a = np.asarray(actual[key], float)
                b_arr = np.asarray(expected[key], float)
                if a.shape != b_arr.shape or not np.allclose(a, b_arr, rtol=1e-6, atol=1e-8):
                    raise ValueError(
                        "Stored camera geometry disagrees with the supplied calibration."
                    )
        return g
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid or incomplete Edge calibration profile.") from exc
