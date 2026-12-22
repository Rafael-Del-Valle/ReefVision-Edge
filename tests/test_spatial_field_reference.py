import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reefvision_edge.field_events import Tracker
from reefvision_edge.spatial import SpatialService
from reefvision_edge.spatial_api import create_spatial_router
from test_spatial_geometry import project, reference_profile
from test_spatial_service import service as service


def test_metric_reference_persists_and_separates_controlled_and_physical(service):
    app = FastAPI()
    app.include_router(create_spatial_router(service))
    client = TestClient(app)
    left, right = project(reference_profile(), [[0, 0, 2], [0.10, 0, 2]])
    url = "/api/spatial/profiles/fixture"
    payload = dict(
        left_px=left.tolist(),
        right_px=right.tolist(),
        reference_m=0.1,
        tolerance_m=0.002,
        medium="air",
        evidence="controlled",
        note="Synthetic ruler endpoints",
    )
    reply = client.post(url + "/reference-check", json=payload)
    assert reply.status_code == 200, reply.text
    got = reply.json()
    assert abs(got["measured_m"] - 0.1) < 1e-6 and got["within_tolerance"]
    assert got["evidence"] == "controlled" and got["profile_id"] == "fixture"
    assert (
        client.post(
            url + "/reference-check", json=payload | {"medium": "in_situ_water"}
        ).status_code
        == 422
    )
    assert (
        client.post(
            url + "/reference-check", json=payload | {"right_px": left.tolist()}
        ).status_code
        == 422
    )
    failed = client.post(
        url + "/reference-check", json=payload | {"reference_m": 0.2, "evidence": "physical"}
    ).json()
    assert not failed["within_tolerance"] and failed["error_m"] == pytest.approx(-0.1)
    assert len(SpatialService(service.database).reference_checks("fixture")) == 2
    assert len(json.loads(client.get(url).content)["reference_checks"]) == 2
    assert len(got["profile_sha256"]) == 64


def test_tracker_withholds_velocity_after_clock_reset_and_shared_candidates():
    t = Tracker(12)

    def det(x):
        return dict(score=0.9, class_name="fish", box=[x - 6, 10, x + 6, 24])

    first = t.update([det(15)], 10)[0]
    second = t.update([det(17)], 11)[0]
    assert second["track_id"] == first["track_id"] and second["speed_px_s"] == 2
    twins = t.update([det(16), det(18)], 11.1)
    assert all(x["track_id"] != second["track_id"] and not x["speed_observed"] for x in twins)
    replay = t.update([det(17)], 2)[0]
    assert not replay["speed_observed"] and len(replay["trail"]) == 1
    assert np.isfinite(replay["speed_px_s"])
