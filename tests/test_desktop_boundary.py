"""A desktop-managed port must not authorize projects merely by address."""

import pytest
from fastapi.testclient import TestClient

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/api/projects"),
        ("GET", "/api/models"),
        ("GET", "/api/recovery/native"),
        ("POST", "/api/projects"),
        ("POST", "/api/recovery/heartbeat"),
    ],
)
def test_desktop_requires_profile_identity_before_dispatch(tmp_path, monkeypatch, method, path):
    token = "a" * 64
    monkeypatch.setenv("REEFVISION_EDGE_DESKTOP_SECRET", token)
    app = create_app(Settings(data_dir=tmp_path))
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 45271)) as api:
        assert api.get("/api/health").status_code == 200
        assert api.get("/api/recovery/identity/" + "3" * 32).status_code == 200
        for headers in ({}, {"x-edge-desktop": "b" * 64}, {"Cookie": "edge_desktop=invalid"}):
            denied = api.request(method, path, headers=headers)
            assert denied.status_code == 403
            assert token not in denied.text
        api.cookies.set("edge_desktop", token, path="/api")
        assert api.get("/api/projects").status_code == 200
        assert (
            api.get("/api/projects", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 403
        )
        assert api.post("/api/recovery/heartbeat").json()["desktop"]
        assert api.get("/api/projects", headers={"x-edge-desktop": "incorrect"}).status_code == 403
        api.cookies.clear()
        assert api.get("/api/projects", headers={"x-edge-desktop": token}).status_code == 200
