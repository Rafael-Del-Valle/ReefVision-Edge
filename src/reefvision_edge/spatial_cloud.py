"""On-demand stereo image reconstruction. Coordinates are in the left camera frame."""

from __future__ import annotations

import base64
import json
import math
from typing import Any

import cv2
import numpy as np

from reefvision_edge.spatial_geometry import Geometry


def diagnostic_map(
    size: tuple[int, int], x: Any, y: Any, values: Any, lower: float, upper: float, unit: str
) -> dict[str, Any]:
    """An explicit color scale and transparent invalid pixels for visual inspection."""
    levels = np.zeros((size[1], size[0]), np.uint8)
    mask = np.zeros_like(levels)
    if len(x):
        levels[y, x] = np.rint(np.clip((values - lower) / (upper - lower), 0, 1) * 255).astype(
            np.uint8
        )
        mask[y, x] = 255
    colored = cv2.cvtColor(cv2.applyColorMap(levels, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2BGRA)
    colored[:, :, 3] = mask
    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        raise ValueError("Could not encode the calibrated diagnostic image.")
    return {
        "png": base64.b64encode(buf.tobytes()).decode("ascii"),
        "minimum": lower,
        "maximum": upper,
        "unit": unit,
    }


def cloud(
    g: Geometry,
    left: Any,
    right: Any,
    mode: str,
    voxel_mm: float = 0,
    max_depth_m: float = 20,
    *,
    min_range_m: float = 0,
) -> dict[str, Any]:
    if not math.isfinite(max_depth_m) or not 0 <= min_range_m < max_depth_m:
        raise ValueError("Minimum range must be below maximum range.")
    maps = None
    if mode not in {"dense", "sparse"}:
        raise ValueError("Choose sparse or dense reconstruction.")
    if left.shape[:2] != right.shape[:2] or left.shape[:2] != tuple(reversed(g.size)):
        raise ValueError("Image dimensions differ from the calibrated resolution.")
    if mode == "sparse":
        orb = cv2.ORB.create(nfeatures=600)
        features = [orb.detectAndCompute(im, None) for im in (left, right)]
        (lk, ld), (rk, rd) = features
        records = []
        if ld is not None and rd is not None and len(ld) > 1 and len(rd) > 1:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

            def distinctive(a: Any, b: Any) -> dict[int, int]:
                return {
                    m.queryIdx: m.trainIdx
                    for matches in matcher.knnMatch(a, b, k=2)
                    if len(matches) == 2
                    for m, n in [matches]
                    if m.distance < 0.73 * n.distance
                }

            forward, back = distinctive(ld, rd), distinctive(rd, ld)
            for i, j in forward.items():
                if back.get(j) != i:
                    continue
                xy = lk[i].pt
                point = g.measure(xy, rk[j].pt, localization_px=1.0)
                if point and min_range_m <= point["distance_m"] <= max_depth_m:
                    x, y = map(round, xy)
                    records.append(
                        [*point["xyz_m"], *left[y, x, ::-1].tolist(), point["relative_depth_sigma"]]
                    )
        vertices: np.ndarray[Any, Any] = np.asarray(records, float).reshape(-1, 7)
        method = "Mutual ORB correspondences with ratio, epipolar and uncertainty checks"
    else:
        if g.axis != 0 or g.p2[0, 3] >= 0:
            raise ValueError(
                "Dense matching requires a horizontal rig with camera B to the right of camera A. "
                "Sparse reconstruction supports this geometry."
            )
        a, b = g.rectified(left, right)
        scale = min(1.0, 640 / g.size[0], 480 / g.size[1])
        size = (round(g.size[0] * scale), round(g.size[1] * scale))
        a, b = [cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in (a, b)]
        gray_l, gray_r = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (a, b)]
        num = min(96, (size[0] // 4 // 16) * 16)
        if num < 16:
            raise ValueError("Dense matching requires images at least 64 pixels wide.")

        def sgbm(start: int) -> Any:
            return cv2.StereoSGBM.create(
                start,
                num,
                5,
                P1=8 * 25,
                P2=32 * 25,
                disp12MaxDiff=1,
                uniquenessRatio=12,
                speckleWindowSize=60,
                speckleRange=1,
            )

        dl = sgbm(0).compute(gray_l, gray_r).astype(float) / 16
        dr = sgbm(-num).compute(gray_r, gray_l).astype(float) / 16
        y, x = np.mgrid[: size[1], : size[0]]
        xr = np.rint(x - dl).astype(int)
        rev = dr[y, np.clip(xr, 0, size[0] - 1)]
        valid = (
            (dl > 2)
            & (xr >= 0)
            & (xr < size[0])
            & (rev >= -num)
            & (rev < 0)
            & (abs(dl + rev) < 1.0)
        )
        # Convert disparity to the full-resolution rectified coordinates expected by Q.
        sx, sy = size[0] / g.size[0], size[1] / g.size[1]
        y, x = np.nonzero(valid)
        if len(y):
            disp = dl[y, x] / sx
            homog = (
                np.column_stack([(x + 0.5) / sx - 0.5, (y + 0.5) / sy - 0.5, disp, np.ones(len(x))])
                @ g.q.T
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                xyz = (homog[:, :3] / homog[:, 3:]) @ g.r1
                rel = np.hypot(
                    math.sqrt(2) * math.hypot(0.8 / sx, g.rms) / disp, g.baseline_relative_se
                )
            keep = (
                np.isfinite(xyz).all(axis=1)
                & (xyz[:, 2] > 0)
                & (np.linalg.norm(xyz, axis=1) >= min_range_m)
                & (np.linalg.norm(xyz, axis=1) <= max_depth_m)
                & (rel <= 0.20)
            )
            y, x = y[keep], x[keep]
            xyz, disp, rel = xyz[keep], disp[keep], rel[keep]
            vertices = np.column_stack([xyz, a[y, x, ::-1], rel])
        else:
            xyz = np.empty((0, 3))
            disp = rel = np.empty(0)
            vertices = np.empty((0, 7))
        maps = dict(
            valid_pixels=len(x),
            total_pixels=size[0] * size[1],
            median_depth_m=float(np.median(xyz[:, 2])) if len(x) else None,
            median_disparity_px=float(np.median(disp)) if len(x) else None,
            depth=diagnostic_map(size, x, y, xyz[:, 2], 0, max_depth_m, "m"),
            disparity=diagnostic_map(size, x, y, disp, 0, num / sx, "px"),
            relative_depth_sigma=diagnostic_map(size, x, y, rel * 100, 0, 20, "%"),
        )
        method = "Rectified SGBM with left-right consistency and positive-depth checks"
    if voxel_mm > 0 and len(vertices):
        _, indexes = np.unique(
            np.floor(vertices[:, :3] * 1000 / voxel_mm), axis=0, return_index=True
        )
        vertices = vertices[np.sort(indexes)]
    valid_count = len(vertices)
    if valid_count > 12000:
        vertices = vertices[np.linspace(0, valid_count - 1, 12000, dtype=int)]
    return dict(
        mode=mode,
        method=method,
        points=vertices.round(6).tolist(),
        valid_points=valid_count,
        retained_points=len(vertices),
        voxel_mm=voxel_mm,
        max_depth_m=max_depth_m,
        min_range_m=min_range_m,
        diagnostic_maps=maps,
        frame="left_camera_x_right_y_down_z_forward",
        units="m",
        medium=g.medium,
        profile_sha256=g.profile_sha256,
        columns=["x", "y", "z", "red", "green", "blue", "relative_depth_sigma"],
    )


def ply(data: dict[str, Any]) -> str:
    provenance = json.dumps(
        {
            key: data[key]
            for key in (
                "mode",
                "profile_id",
                "medium",
                "profile_sha256",
                "pair_id",
                "run_id",
                "timestamp_ms",
                "voxel_mm",
                "max_depth_m",
                "min_range_m",
            )
            if key in data
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )
    description = (
        "ply\nformat ascii 1.0\ncomment ReefVision Edge metric stereo cloud\n"
        "comment metre; left optical frame: x right, y down, z forward\n"
        f"comment provenance {provenance}\n"
        f"element vertex {len(data['points'])}\nproperty float x\nproperty float y\n"
        "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float relative_depth_sigma\nend_header\n"
    )
    return description + "".join(
        f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} {e:.6f}\n"
        for x, y, z, r, g, b, e in data["points"]
    )
