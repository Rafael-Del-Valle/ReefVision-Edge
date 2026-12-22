import csv
import io
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from reefvision_edge.spatial_api import create_spatial_router
from test_spatial_geometry import detection, project, reference_profile
from test_spatial_service import service as service
from test_spatial_service import submit


def test_csv_includes_metric_observation_and_empty_pair_without_inventing_coordinates(service):
    left, right = project(reference_profile(), [[0.1, 0.1, 1.5]])
    submit(service, "A", 100, [detection(*left[0])])
    good = submit(service, "B", 102, [detection(*right[0])])
    submit(service, "A", 200, [])
    submit(service, "B", 202, [])
    app = FastAPI()
    app.include_router(create_spatial_router(service))
    r = TestClient(app).get("/api/spatial/trajectory.csv?run_id=run")
    assert r.status_code == 200
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows[0]["profile_sha256"] == good["profile_sha256"]
    assert float(rows[0]["z_m"]) > 1.49 and rows[0]["track_id"] == "S1"
    assert rows[1]["z_m"] == "" and json.loads(rows[1]["counts"]) == [0]
