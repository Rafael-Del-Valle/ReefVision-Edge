import copy
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from reefvision_edge.spatial_api import create_spatial_router
from test_spatial_service import service as service
from test_spatial_service import submit


def test_closest_buffered_pair_preserves_order_and_signed_offset(service):
    submit(service, "A", 100, frame_utc_s=1000.1)
    submit(service, "A", 129, frame_utc_s=1000.129)
    first = submit(service, "B", 102, frame_utc_s=1000.102)
    second = submit(service, "B", 128, frame_utc_s=1000.128)
    assert first["left_frame_id"] == "A-100" and first["right_minus_left_ms"] == 2
    assert second["left_frame_id"] == "A-129" and second["right_minus_left_ms"] == -1
    assert first["capture_utc_s"] == {"left": 1000.1, "right": 1000.102}
    assert service.state("run")["synchronization"]["paired"] == 2
    for t in range(140, 280, 10):
        submit(service, "A", t)
    assert service.state("run")["synchronization"]["discarded_frames"] > 0


def test_optical_medium_mismatch_and_unknown_water_mode_withhold_measurements(service):
    submit(service, "A", 10, medium="in_situ_water")
    assert "medium" in service.state("run")["scene"]["status"].lower()
    assert submit(service, "B", 11, medium="air") is None
    with service.connection() as con:
        p = copy.deepcopy(service.active)
        p.update(id="underwater", medium="in_situ_water")
        con.execute(
            "INSERT INTO spatial_profiles(id,profile) VALUES(?,?)", (p["id"], json.dumps(p))
        )
    service.activate("underwater")
    submit(service, "A", 20)
    assert "medium" in service.state("run")["scene"]["status"].lower()
    assert submit(service, "A", 30, medium="in_situ_water") is None
    result = submit(service, "B", 31, medium="in_situ_water")
    assert result["counts"] == [0] and result["medium_confirmed"]


def test_import_actual_export_is_inactive_idempotent_and_geometry_checked(service):
    app = FastAPI()
    app.include_router(create_spatial_router(service))
    c = TestClient(app)
    p = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "docs/acceptance/spatial/controlled/calibration.json"
        ).read_bytes()
    )
    before = service.active["id"]
    for _ in range(2):
        r = c.post(
            "/api/spatial/profiles/import",
            files={"profile": ("calibration.json", json.dumps(p), "application/json")},
        )
        assert r.status_code == 200, r.text
        assert r.json()["id"] == p["id"]
    original_hash = r.json()["profile_sha256"]
    # Browser JSON.stringify turns integral calibration floats into integer literals.
    equivalent = copy.deepcopy(p)
    equivalent["k1"][2][2] = int(equivalent["k1"][2][2])
    assert equivalent == p
    res = c.post(
        "/api/spatial/profiles/import",
        files={"profile": ("calibration.json", json.dumps(equivalent), "application/json")},
    )
    assert res.json()["profile_sha256"] == original_hash
    assert service.active["id"] == before
    imported = c.get("/api/spatial/profiles/" + p["id"]).json()
    assert imported["translation"] == p["translation"] and imported["reference_checks"] == []
    from test_spatial_geometry import project

    xs, ys = project(p, [[0, 0, 2], [0.1, 0, 2]])
    r = c.post(
        "/api/spatial/profiles/" + p["id"] + "/reference-check",
        json={
            "left_px": xs.tolist(),
            "right_px": ys.tolist(),
            "reference_m": 0.1,
            "tolerance_m": 0.01,
            "note": "Controlled imported record",
            "medium": p["medium"],
            "evidence": "controlled",
        },
    )
    assert r.status_code == 200
    export = c.get("/api/spatial/profiles/" + p["id"]).json()
    with service.connection() as con:
        con.execute("DELETE FROM spatial_reference_checks WHERE profile_id=?", (p["id"],))
    invalid = copy.deepcopy(export)
    invalid["reference_checks"] += [
        dict(invalid["reference_checks"][0], id="damaged", measured_m=12)
    ]
    assert (
        c.post(
            "/api/spatial/profiles/import", files={"profile": ("range.json", json.dumps(invalid))}
        ).status_code
        == 422
    )
    assert service.reference_checks(p["id"]) == []
    for _ in range(2):
        assert c.post(
            "/api/spatial/profiles/import", files={"profile": ("range.json", json.dumps(export))}
        ).is_success
    refs = service.reference_checks(p["id"])
    assert len(refs) == 1 and refs[0]["imported"] and refs[0]["evidence"] == "controlled"
    bad = copy.deepcopy(p)
    bad["translation"] = [100.0, 0, 0]
    assert (
        c.post(
            "/api/spatial/profiles/import", files={"profile": ("bad.json", json.dumps(bad))}
        ).status_code
        == 422
    )
    bad = copy.deepcopy(p)
    bad["rotation"] = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
    assert (
        c.post(
            "/api/spatial/profiles/import", files={"profile": ("bad.json", json.dumps(bad))}
        ).status_code
        == 422
    )
    bad = copy.deepcopy(p)
    bad["name"] = "different profile same ID"
    assert (
        c.post(
            "/api/spatial/profiles/import", files={"profile": ("bad.json", json.dumps(bad))}
        ).status_code
        == 422
    )
