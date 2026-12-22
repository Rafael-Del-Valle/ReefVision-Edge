"""Controlled metric geometry. No biological imagery or physical camera claims."""

import cv2
import numpy as np
import pytest

from reefvision_edge.spatial_geometry import (
    Board,
    Geometry,
    calibrate,
    charuco_board,
    detect_board,
    match_objects,
)


def reference_profile():
    k = [[620.0, 0.0, 320.0], [0.0, 620.0, 240.0], [0.0, 0.0, 1.0]]
    return dict(
        size=[640, 480],
        k1=k,
        k2=k,
        d1=[0.0] * 5,
        d2=[0.0] * 5,
        rotation=np.eye(3).tolist(),
        translation=[-0.12, 0.0, 0.0],
        rms_px=0.15,
    )


def project(profile, xyz):
    pts = np.array(xyz, dtype=float).reshape(-1, 3)
    left, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), np.array(profile["k1"]), np.zeros(5))
    right, _ = cv2.projectPoints(
        pts, np.zeros(3), np.array(profile["translation"]), np.array(profile["k2"]), np.zeros(5)
    )
    return left.reshape(-1, 2), right.reshape(-1, 2)


def detection(u, v, cls="target", keypoints=()):
    return dict(
        class_id=0,
        class_name=cls,
        score=0.96,
        box=[u - 12, v - 7, u + 12, v + 7],
        keypoints=keypoints,
    )


def test_reference_geometry_and_ambiguity():
    p = reference_profile()
    g = Geometry(p)
    xyz = [[0.03, -0.12, 1.2], [-0.2, 0.24, 2.45]]
    left_xy, r = project(p, xyz)
    measurements, complete = match_objects(
        g, [detection(*xy) for xy in left_xy], [detection(*xy) for xy in r]
    )
    assert complete
    assert np.allclose([m["xyz_m"] for m in measurements], xyz)
    assert measurements[0]["depth_sigma_m"] < measurements[1]["depth_sigma_m"]
    assert measurements[0]["visible_landmark_span_m"] is None
    assert not match_objects(
        g, [detection(*left_xy[0])], [detection(*r[0]), detection(*(r[0] + [5, 0]))]
    )[1]
    assert g.measure(left_xy[0], left_xy[0] + [10, 0]) is None
    assert g.measure(left_xy[0], left_xy[0] - [0.2, 0]) is None
    assert g.measure(left_xy[0], r[0] + [0, 12]) is None


def test_pose_metric_span_requires_visible_correspondence():
    p = reference_profile()
    left_xy, r = project(p, [[-0.05, 0.0, 1.0], [0.05, 0.0, 1.0]])
    d = [detection(*v.mean(axis=0), keypoints=[[*k, 1.0] for k in v]) for v in (left_xy, r)]
    measurements, complete = match_objects(Geometry(p), [d[0]], [d[1]])
    assert complete and measurements[0]["visible_landmark_span_m"] == pytest.approx(0.1)
    d[1]["keypoints"][1][-1] = 0.1
    assert match_objects(Geometry(p), [d[0]], [d[1]])[0][0]["visible_landmark_span_m"] is None


def checkerboard_pair(index, charuco=False):
    # Render an independent, ideal pinhole target at multiple known physical poses.
    rng = np.random.default_rng(index + 80)
    p = reference_profile()
    k = np.array(p["k1"])
    square = 0.036
    rows, cols = 7, 10
    texture = np.kron(
        (np.indices((rows, cols)).sum(axis=0) % 2).astype("uint8") * 255,
        np.ones((80, 80), np.uint8),
    )
    if charuco:
        target = charuco_board(Board(kind="charuco", columns=cols, rows=rows, square_mm=36))
        texture = target.generateImage((800, 560))
    plane = np.array(
        [
            [0, 0, 0],
            [cols * square, 0, 0],
            [cols * square, rows * square, 0],
            [0, rows * square, 0],
        ],
        float,
    )
    rot = rng.uniform([-0.46, -0.47, -0.20], [0.45, 0.39, 0.18])
    pos = rng.uniform([-0.15, -0.14, 0.68], [-0.02, -0.05, 0.94])
    images = []
    for dx in [0, -0.12]:
        pts = cv2.projectPoints(plane, rot, pos + np.array([dx, 0, 0]), k, np.zeros(5))[0][
            :, 0
        ].astype("float32")
        wh = np.array([[0, 0], [800, 0], [800, 560], [0, 560]], np.float32)
        image = cv2.warpPerspective(
            texture, cv2.getPerspectiveTransform(wh, pts), (640, 480), borderValue=150
        )
        images.append(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    return images


@pytest.mark.parametrize("charuco", [False, True], ids=["checkerboard", "charuco"])
def test_checkerboard_calibration_independent_reference(charuco):
    board = Board(
        kind="charuco" if charuco else "checkerboard",
        columns=10 if charuco else 9,
        rows=7 if charuco else 6,
        square_mm=36,
    )
    poses = range(2, 16) if charuco else range(14)
    pairs = [detect_board(board, *checkerboard_pair(i, charuco)) for i in poses]
    result = calibrate(board, pairs, (640, 480))
    assert result["rms_px"] < 0.6
    assert result["baseline_m"] == pytest.approx(0.12, abs=0.004)
    left_xy, r = project(reference_profile(), [[0.04, 0.01, 1.3]])
    observed = Geometry(result).measure(left_xy[0], r[0])
    assert observed is not None and observed["xyz_m"][2] == pytest.approx(1.3, abs=0.05)
