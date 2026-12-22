"""Metric stereo geometry in the original left camera frame (right, down, forward)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import is_dataclass
from itertools import combinations
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field


class Board(BaseModel):
    kind: Literal["checkerboard", "charuco"] = "checkerboard"
    columns: int = Field(9, ge=3, le=24)
    rows: int = Field(6, ge=3, le=24)
    square_mm: float = Field(25, gt=0, le=5000)
    marker_ratio: float = Field(0.68, ge=0.3, le=0.85)


def charuco_board(board: Board) -> Any:
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "CharucoDetector"):
        raise ValueError("This OpenCV runtime lacks the ChArUco detector.")
    aruco = cv2.aruco
    if board.columns * board.rows // 2 > 250:
        raise ValueError("This board exceeds the 250-marker dictionary.")
    side = board.square_mm / 1000
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_250)
    return aruco.CharucoBoard(
        (board.columns, board.rows), side, side * board.marker_ratio, dictionary
    )


def detect_board(board: Board, left: Any, right: Any) -> tuple[Any, Any, Any]:
    if left.shape[:2] != right.shape[:2]:
        raise ValueError("Both images must have the same resolution.")
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im for im in (left, right)]
    if board.kind == "charuco":
        target = charuco_board(board)
        detector = cv2.aruco.CharucoDetector(target)
        data = [detector.detectBoard(gray)[:2] for gray in grays]
        if any(ids is None for _, ids in data):
            raise ValueError("No ChArUco corners found in one or both images.")
        (a, ia), (b, ib) = data
        ids, il, ir = np.intersect1d(ia.ravel(), ib.ravel(), return_indices=True)
        if len(ids) < 8 or target.checkCharucoCornersCollinear(ids.astype(np.int32)):
            raise ValueError("At least eight shared, non-collinear ChArUco corners are needed.")
        return target.getChessboardCorners()[ids], a[il, 0], b[ir, 0]
    if board.columns == board.rows or (board.columns % 2 == board.rows % 2):
        raise ValueError(
            "Use a checkerboard with odd by even inner corners to resolve target orientation."
        )
    corners = []
    for gray in grays:
        ok, xy = cv2.findChessboardCornersSB(gray, (board.columns, board.rows))
        if not ok or xy is None:
            raise ValueError("The complete checkerboard must be visible in both cameras.")
        corners.append(xy[:, 0])
    obj = np.zeros((board.rows * board.columns, 3), np.float32)
    obj[:, :2] = np.mgrid[: board.columns, : board.rows].T.reshape(-1, 2) * board.square_mm / 1000
    return obj, corners[0], corners[1]


def calibrate(
    board: Board, pairs: list[tuple[Any, Any, Any]], size: tuple[int, int]
) -> dict[str, Any]:
    if len(pairs) < 8:
        raise ValueError(
            "Capture at least eight distinct poses with tilt, depth and image coverage."
        )
    obj, left, right = [list(x) for x in zip(*pairs, strict=True)]
    # Per-camera poses and intrinsics are solved separately before fitting the rigid stereo rig.
    results = [cv2.calibrateCamera(obj, points, size, None, None) for points in (left, right)]
    (err1, k1, d1, rotations, _), (err2, k2, d2, _, _) = results
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    if max(np.ptp(normals, axis=0)[:2]) < 0.15:
        raise ValueError("Target tilt diversity is insufficient. Capture additional tilted views.")
    result = cv2.stereoCalibrate(
        obj, left, right, k1, d1, k2, d2, size, flags=cv2.CALIB_FIX_INTRINSIC
    )
    rms, k1, d1, k2, d2, rotation, translation, _, _ = result
    baseline = float(np.linalg.norm(translation))
    if not all(math.isfinite(v) for v in (err1, err2, rms, baseline)) or baseline < 0.001:
        raise ValueError(
            "Calibration is degenerate. Check board dimensions and the camera baseline."
        )
    if max(rms, err1, err2) > 1.5 or any(
        not 0.15 * size[0] < k[0, 0] < 12 * size[0] for k in (k1, k2)
    ):
        raise ValueError(
            f"Calibration failed quality checks (stereo RMS {rms:.2f} px). "
            "Recapture the target with diverse, sharp views."
        )
    # Grouped jackknife estimates sensitivity to the sampled board poses. Target scale
    # error, refraction and deployment changes require independent physical checks.
    baselines = []
    for fold in range(4):
        keep = [i for i in range(len(pairs)) if i % 4 != fold]
        objects = [obj[i] for i in keep]
        a, b = [[pixels[i] for i in keep] for pixels in (left, right)]
        mono_a = cv2.calibrateCamera(objects, a, size, None, None)
        mono_b = cv2.calibrateCamera(objects, b, size, None, None)
        partial = cv2.stereoCalibrate(
            objects,
            a,
            b,
            mono_a[1],
            mono_a[2],
            mono_b[1],
            mono_b[2],
            size,
            flags=cv2.CALIB_FIX_INTRINSIC,
        )
        baselines.append(float(np.linalg.norm(partial[6])))
    offsets = np.asarray(baselines) - np.mean(baselines)
    jackknife = float(np.sqrt(0.75 * np.sum(np.square(offsets))))
    if not math.isfinite(jackknife) or jackknife > 0.1 * baseline:
        raise ValueError(
            "The baseline is unstable across target poses. Capture more diverse views."
        )
    return dict(
        size=list(size),
        k1=k1.tolist(),
        k2=k2.tolist(),
        d1=d1.ravel().tolist(),
        d2=d2.ravel().tolist(),
        rotation=rotation.tolist(),
        translation=translation.ravel().tolist(),
        rms_px=rms,
        camera_rms_px=[err1, err2],
        baseline_m=baseline,
        baseline_jackknife_se_m=jackknife,
        samples=len(pairs),
        board=board.model_dump(),
        quality="good" if max(rms, err1, err2) <= 0.7 else "usable",
    )


class Geometry:
    def __init__(self, profile: dict[str, Any]):
        # Version-independent identity of the calibration parameters and recorded setup.
        frozen = {k: v for k, v in profile.items() if k != "reference_checks"}
        self.profile_sha256 = hashlib.sha256(
            json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        self.medium = profile.get("medium")
        self.size = tuple(profile["size"])
        self.k1, self.d1, self.k2, self.d2, self.rotation, self.translation = [
            np.array(profile[name], float)
            for name in ("k1", "d1", "k2", "d2", "rotation", "translation")
        ]
        self.rms = float(profile["rms_px"])
        baseline = float(np.linalg.norm(self.translation))
        self.baseline_relative_se = float(profile.get("baseline_jackknife_se_m", 0)) / baseline
        self.r1, self.r2, self.p1, self.p2, self.q, _, _ = cv2.stereoRectify(
            self.k1,
            self.d1,
            self.k2,
            self.d2,
            self.size,
            self.rotation,
            self.translation,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        self.axis = int(abs(self.p2[1, 3]) > abs(self.p2[0, 3]))
        self.right_origin = -self.rotation.T @ self.translation.ravel()
        self.maps: list[tuple[Any, Any]] | None = None

    def cameras(self) -> list[dict[str, Any]]:
        cameras = []
        for k, d, origin, rotation in [
            (self.k1, self.d1, np.zeros(3), np.eye(3)),
            (self.k2, self.d2, self.right_origin, self.rotation.T),
        ]:
            w, h = self.size
            pixels = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float).reshape(
                -1, 1, 2
            )
            rays = cv2.undistortPoints(pixels, k, d).reshape(-1, 2)
            corners = (rotation @ np.column_stack([rays, np.ones(4)]).T).T
            cameras.append(dict(origin_m=origin.tolist(), directions=corners.tolist()))
        return cameras

    def rectified(self, left: Any, right: Any) -> tuple[Any, Any]:
        if self.maps is None:
            self.maps = [
                cv2.initUndistortRectifyMap(k, d, r, p[:, :3], self.size, cv2.CV_16SC2)
                for k, d, r, p in [
                    (self.k1, self.d1, self.r1, self.p1),
                    (self.k2, self.d2, self.r2, self.p2),
                ]
            ]
        a, b = self.maps
        return cv2.remap(left, a[0], a[1], cv2.INTER_LINEAR), cv2.remap(
            right, b[0], b[1], cv2.INTER_LINEAR
        )

    def measure(self, left: Any, right: Any, localization_px: float = 0.7) -> dict[str, Any] | None:
        rect = []
        for xy, k, d, r, p in [
            (left, self.k1, self.d1, self.r1, self.p1),
            (right, self.k2, self.d2, self.r2, self.p2),
        ]:
            xy = np.asarray(xy, float).reshape(2)
            if not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= self.size):
                return None
            rect.append(cv2.undistortPoints(xy.reshape(1, 1, 2), k, d, R=r, P=p).reshape(2))
        a, b = rect
        disparity = float(a[self.axis] - b[self.axis])
        epi = abs(float(a[1 - self.axis] - b[1 - self.axis]))
        noise = math.hypot(localization_px, self.rms)
        if epi > max(2.0, 2.5 * self.rms) or abs(disparity) < max(1.0, math.sqrt(2) * noise / 0.20):
            return None
        point = cv2.triangulatePoints(self.p1, self.p2, a, b).ravel()
        if abs(point[3]) < 1e-12:
            return None
        rect_xyz = point[:3] / point[3]
        xyz = self.r1.T @ rect_xyz
        if (
            not np.isfinite(xyz).all()
            or xyz[2] <= 0
            or (self.rotation @ xyz + self.translation.ravel())[2] <= 0
        ):
            return None
        depth_sigma = abs(float(rect_xyz[2])) * math.hypot(
            math.sqrt(2.0) * noise / disparity, self.baseline_relative_se
        )
        if depth_sigma > 0.20 * abs(rect_xyz[2]):
            return None
        return dict(
            xyz_m=xyz.tolist(),
            distance_m=float(np.linalg.norm(xyz)),
            disparity_px=disparity,
            epipolar_error_px=epi,
            depth_sigma_m=depth_sigma,
            relative_depth_sigma=depth_sigma / abs(float(rect_xyz[2])),
        )


def unpack(obj: Any) -> dict[str, Any]:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            key: getattr(obj, key, None)
            for key in ("class_id", "class_name", "score", "box", "keypoints")
        }
    if hasattr(obj, "model_dump"):
        return dict(obj.model_dump())
    return dict(obj)


def color_signature(image: Any, obj: dict[str, Any]) -> Any:
    if image is None or image.ndim != 3:
        return None
    x0, y0, x1, y1 = np.asarray(obj["box"], float)
    if not np.isfinite([x0, y0, x1, y1]).all():
        return None
    # A small interior patch avoids background around a tight detection box.
    w, h = x1 - x0, y1 - y0
    patch = image[
        max(0, round(y0 + 0.25 * h)) : round(y1 - 0.25 * h) + 1,
        max(0, round(x0 + 0.25 * w)) : round(x1 - 0.25 * w) + 1,
    ]
    if patch.size == 0:
        return None
    bgr = np.median(cv2.resize(patch, (8, 8), interpolation=cv2.INTER_AREA).reshape(-1, 3), axis=0)
    return bgr / float(np.sum(bgr)) if np.sum(bgr) > 45 else None


def landmark_geometry(
    g: Geometry, a: dict[str, Any], b: dict[str, Any], shared_pose: bool
) -> dict[str, Any]:
    landmarks = []
    for index, (ka, kb) in enumerate(
        zip(a.get("keypoints") or (), b.get("keypoints") or (), strict=False) if shared_pose else ()
    ):
        if len(ka) >= 3 and len(kb) >= 3 and min(ka[2], kb[2]) >= 0.5:
            xyz = g.measure(ka[:2], kb[:2])
            if xyz is not None:
                landmarks.append(dict(index=index, **xyz))
    spans = ((math.dist(v["xyz_m"], w["xyz_m"]), v, w) for v, w in combinations(landmarks, 2))
    longest = max(spans, key=lambda entry: entry[0], default=None)
    orientation = None
    if longest and longest[0] > 0:
        orientation = ((np.array(longest[2]["xyz_m"]) - longest[1]["xyz_m"]) / longest[0]).tolist()
    return dict(
        landmarks=landmarks,
        orientation=orientation,
        visible_landmark_span_m=longest[0] if longest else None,
    )


def match_objects(
    g: Geometry,
    left: list[Any],
    right: list[Any],
    *,
    shared_pose: bool = True,
    images: tuple[Any, Any] = (None, None),
) -> tuple[list[dict[str, Any]], bool]:
    """Accept only mutually unique class-compatible correspondences. Abstain on occlusion."""
    left, right = [list(map(unpack, items)) for items in (left, right)]
    if len(left) * len(right) > 4096:
        return [], False
    colors_l, colors_r = [
        [color_signature(im, obj) for obj in obs]
        for im, obs in zip(images, (left, right), strict=True)
    ]
    candidates = []
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if (
                a["class_name"] != b["class_name"]
                or a["class_id"] != b["class_id"]
                or min(a["score"], b["score"]) < 0.35
            ):
                continue
            if (
                colors_l[i] is not None
                and colors_r[j] is not None
                and np.linalg.norm(colors_l[i] - colors_r[j]) > 0.42
            ):
                continue
            boxes = np.array([a["box"], b["box"]], float)
            wh = boxes[:, 2:] - boxes[:, :2]
            if np.any(boxes[:, :2] <= 0) or np.any(boxes[:, 2:] >= np.asarray(g.size) - 1):
                continue
            if np.any(wh <= 0) or np.any(wh.max(axis=0) / wh.min(axis=0) > 1.8):
                continue
            centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
            point = g.measure(
                centers[0], centers[1], localization_px=max(1.0, float(wh.max()) * 0.035)
            )
            if point is None:
                continue
            candidates.append(
                (
                    i,
                    j,
                    dict(
                        **point,
                        class_name=a["class_name"],
                        class_id=a["class_id"],
                        confidence=min(a["score"], b["score"])
                        * (1 - point["relative_depth_sigma"])
                        * math.exp(-0.12 * point["epipolar_error_px"]),
                        method="paired box centers",
                    ),
                )
            )
    left_degree = [0] * len(left)
    right_degree = [0] * len(right)
    for i, j, _ in candidates:
        left_degree[i] += 1
        right_degree[j] += 1
    matches = [
        m | landmark_geometry(g, left[i], right[j], shared_pose)
        for i, j, m in candidates
        if left_degree[i] == right_degree[j] == 1
    ]
    return matches, len(matches) == len(left) == len(right)
