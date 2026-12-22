"""Acceptance tests for timestamp pairing, missing observations, persistence and HTTP."""

import json
import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reefvision_edge.db import Database
from reefvision_edge.spatial import Setup, SpatialService, mount, spatial_video_frame
from reefvision_edge.spatial_cloud import cloud, ply
from reefvision_edge.spatial_geometry import Board, Geometry, charuco_board, detect_board
from test_spatial_geometry import checkerboard_pair, detection, project, reference_profile


def setup_pair():
    return Setup(
        name="Engineering reference",
        left_id="A",
        right_id="B",
        overlap_confirmed=True,
        board=Board(columns=9, rows=6, square_mm=36),
    )


@pytest.fixture()
def service(tmp_path):
    db = Database(tmp_path / "spatial.sqlite")
    db.initialize()
    s = SpatialService(db)
    profile = reference_profile() | setup_pair().model_dump() | {"id": "fixture"}
    profile["cameras"] = Geometry(profile).cameras()
    with db.connect() as con:
        con.execute(
            "INSERT INTO spatial_profiles(id,profile) VALUES(?,?)", ("fixture", json.dumps(profile))
        )
    s.activate("fixture")
    return s


def submit(s, side, t, objects=(), classes=("target",), **kw):
    return s.observe(
        "run", side, t, 640, 480, objects, classes=classes, frame_id=f"{side}-{t}", **kw
    )


def test_stereo_count_and_missing_observations(service):
    s = service
    left_xy, r = project(reference_profile(), [[0.1, 0.1, 1.5]])
    a, b = detection(*left_xy[0]), detection(*r[0])
    assert submit(s, "A", 100, [a]) is None
    first = submit(s, "B", 109, [b])
    assert first["counts"] == [1] and first["sync_error_ms"] == 9
    assert submit(s, "B", 109, [b]) is None
    assert submit(s, "B", 136, [b]) is None
    second = submit(s, "A", 140, [a])
    assert first["objects"][0]["track_id"] == second["objects"][0]["track_id"]
    assert len(second["objects"][0]["trail"]) == 2
    assert submit(s, "A", 185, []) is None
    assert submit(s, "B", 185, [])["counts"] == [0]
    submit(s, "A", 250, [a])
    assert submit(s, "B", 251, [b, b])["counts"] is None
    submit(s, "A", 300, [a])
    assert submit(s, "B", 301, [b], classes=("another mapping",))["counts"] is None
    submit(s, "A", 320, [])
    assert submit(s, "B", 380, []) is None
    assert s.state()["scene"]["counts"] is None
    s.disconnect("run", "A")
    assert "disconnected" in s.state()["scene"]["status"]
    assert submit(s, "A", 400, [a], clock="A media") is None
    assert submit(s, "B", 401, [b], clock="B media") is None
    assert submit(s, "A", 420, [a], lens="Moved focus") is None
    assert s.observe("run", "B", 421, 320, 240, [b], classes=["target"]) is None
    assert s.state()["scene"]["objects"] == []
    s.end_run("run")
    assert s.state("run")["scene"] is None
    restarted = SpatialService(s.database)
    assert restarted.state()["profile"]["id"] == "fixture"
    assert len(list(restarted.history("run"))) == 5


def test_two_runs_and_ambiguous_track_identity(service):
    left_xy, r = project(reference_profile(), [[0.1, 0.1, 1.5]])
    submit(service, "A", 10, [detection(*left_xy[0])])
    assert (
        service.observe("other", "B", 10, 640, 480, [detection(*r[0])], classes=["target"]) is None
    )
    s = submit(service, "B", 10, [detection(*r[0])])
    assert s["counts"] == [1]
    service.runs["run"].updated = time.monotonic() - 8
    assert service.state("run")["scene"]["counts"] is None


def test_dense_sparse_and_ply():
    g = Geometry(reference_profile())
    left = np.random.default_rng(19).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    disparity = 40
    right = np.zeros_like(left)
    right[:, :-disparity] = left[:, disparity:]
    for mode in ["dense", "sparse"]:
        data = cloud(g, left, right, mode, voxel_mm=7, max_depth_m=4)
        vertices = np.array(data["points"])
        assert len(vertices) > 50
        assert np.median(vertices[:, 2]) == pytest.approx(620 * 0.12 / 40, abs=0.03)
        assert f"element vertex {len(vertices)}" in ply(data)
    assert cloud(g, np.zeros_like(left), np.zeros_like(right), "dense")["points"] == []


def test_image_only_pairs_and_media_clock_restarts(service):
    image = np.zeros((480, 640, 3), np.uint8)
    submit(service, "A", 4000, valid=False, image=image, clock="paired:0")
    pair = submit(service, "B", 4001, valid=False, image=image, clock="paired:0")
    assert pair["counts"] is None and pair["objects"] == [] and pair["pair_id"]
    assert service.compute_cloud("run", "sparse", 0, 5)["retained_points"] == 0
    submit(service, "A", 0, clock="paired:1")
    assert submit(service, "B", 0, clock="paired:1")["counts"] == [0]


def test_live_only_stereo_continues_without_writing_scientific_history(service):
    for stamp, left_rec, right_rec in [
        (0, True, True),
        (50, False, False),
        (100, False, True),
        (150, True, True),
    ]:
        submit(service, "A", stamp, record=left_rec)
        result = submit(service, "B", stamp + 1, record=right_rec)
        assert result["counts"] == [0]
        assert result["recorded"] is (left_rec and right_rec)
    rows = [json.loads(line) for line in service.history("run")]
    assert [r["left_frame_id"] for r in rows] == ["A-0", "A-150"]


def test_conflicting_appearance_and_model_pose_order(service):
    left, right = project(reference_profile(), [[0.03, 0.1, 1.2]])
    a, b = (
        detection(*left[0], keypoints=[[*left[0], 1]]),
        detection(*right[0], keypoints=[[*right[0], 1]]),
    )
    red = np.full((480, 640, 3), (0, 0, 180), np.uint8)
    blue = np.full((480, 640, 3), (180, 0, 0), np.uint8)
    submit(service, "A", 1, [a], image=red)
    assert submit(service, "B", 2, [b], image=blue)["counts"] is None
    submit(service, "A", 50, [a], image=red, model_id="first")
    pair = submit(service, "B", 51, [b], image=red, model_id="different")
    assert pair["counts"] == [1] and pair["objects"][0]["landmarks"] == []


def test_charuco_shared_ids_and_bad_board():
    target = Board(kind="charuco", columns=7, rows=5, square_mm=40)
    image = charuco_board(target).generateImage((700, 500), marginSize=16)
    corners = detect_board(target, image, np.roll(image, -4, axis=1))
    assert len(corners[0]) >= 20
    assert np.allclose(corners[1][:, 0] - corners[2][:, 0], 4, atol=0.15)
    with pytest.raises(ValueError, match="No ChArUco"):
        detect_board(target, image, np.zeros_like(image))
    with pytest.raises(ValueError, match="odd by even"):
        detect_board(Board(rows=5, columns=5), image, image)


def test_api_full_calibration_quality_and_history(tmp_path):
    app = FastAPI()
    app.state.database = Database(tmp_path / "http.sqlite")
    app.state.database.initialize()
    service = mount(app)
    c = TestClient(app)
    draft = c.post("/api/spatial/calibration", json=setup_pair().model_dump()).json()
    base = "/api/spatial/calibration/" + draft["id"]
    assert c.post(base + "/solve").status_code == 422
    assert c.post(base + "/capture").status_code == 422
    assert (
        c.post(
            base + "/images",
            files={"left": ("a", "bad"), "right": ("b", "bad")},
            data={"same_target_pose": "true"},
        ).status_code
        == 422
    )
    for i in range(12):
        images = checkerboard_pair(i)
        files = {
            side: ("target.png", cv2.imencode(".png", im)[1].tobytes(), "image/png")
            for side, im in zip(["left", "right"], images, strict=True)
        }
        answer = c.post(base + "/images", files=files, data={"same_target_pose": "true"})
        assert answer.status_code == 200, answer.text
        if i == 0:
            assert (
                c.post(base + "/images", files=files, data={"same_target_pose": "true"}).status_code
                == 422
            )
    profile = c.post(base + "/solve")
    assert profile.status_code == 200, profile.text
    p = profile.json()
    assert p["name"] == "Engineering reference" and abs(p["baseline_m"] - 0.12) < 0.005
    assert c.get("/api/spatial/profiles/" + p["id"]).json()["board"]["square_mm"] == 36
    left_xy, r = project(reference_profile(), [[0, 0, 1.0]])
    submit(service, "A", 10, [detection(*left_xy[0])], image=images[0])
    submit(service, "B", 13, [detection(*r[0])], image=images[1])
    scene = c.get("/api/spatial/state").json()["scene"]
    assert scene["counts"] == [1] and scene["objects"][0]["track_id"] == "S1"
    assert spatial_video_frame(scene, 320, 240).shape == (240, 320, 3)
    assert c.get("/api/spatial/preview/left?rectify=true").content.startswith(b"\xff\xd8")
    montage = c.get("/api/spatial/paired-preview?rectify=true")
    assert montage.headers["x-spatial-pair"] == scene["pair_id"]
    assert cv2.imdecode(np.frombuffer(montage.content, np.uint8), 1).shape[:2] == (360, 960)
    rec = c.post("/api/spatial/cloud", json={"mode": "sparse"}).json()
    assert rec["pair_id"] == scene["pair_id"] and rec["scene"]["pair_id"] == scene["pair_id"]
    assert c.get("/api/spatial/cloud/" + rec["cloud_id"] + ".ply").content.startswith(b"ply\n")
    assert c.get("/api/spatial/history?run_id=run").json()["pair_id"] == scene["pair_id"]
    assert c.get("/api/spatial/runs").json() == [{"run_id": "run", "pairs": 1}]
    assert c.post("/api/spatial/disable").json()["profile"] is None
    assert (
        c.post("/api/spatial/profiles/" + p["id"] + "/activate").json()["profile"]["id"] == p["id"]
    )

    assert SpatialService(service.database).export_cloud(rec["cloud_id"]).startswith(b"ply\n")
