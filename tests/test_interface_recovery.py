import hashlib
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from reefvision_edge.config import Settings
from reefvision_edge.db import Database
from reefvision_edge.recovery import recovery_router


def recovery_client(tmp_path: Path) -> TestClient:
    app = FastAPI()
    app.state.settings = Settings(data_dir=tmp_path)
    app.state.database = Database(app.state.settings.database_path)
    app.state.database.initialize()
    app.include_router(recovery_router)
    return TestClient(app, client=("127.0.0.1", 31000))


def test_desktop_control_needs_matching_local_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("REEFVISION_EDGE_DESKTOP_SECRET", "synthetic-test-token")
    client = recovery_client(tmp_path)
    assert client.post("/api/recovery/heartbeat").json()["desktop"] is False
    for path, body in [
        ("directory", {"purpose": "excel"}),
        ("desktop-action", {"action": "close"}),
    ]:
        assert client.post("/api/recovery/" + path, json=body).status_code == 403
    assert client.post("/api/recovery/shutdown").status_code == 403
    nonce = "f" * 32
    identity = client.get("/api/recovery/identity/" + nonce).json()
    from reefvision_edge import __version__

    assert identity == {
        "version": __version__,
        "proof": hashlib.sha256((nonce + ":synthetic-test-token").encode()).hexdigest()
    }
    client.headers["x-edge-desktop"] = "synthetic-test-token"
    reply = client.post("/api/recovery/heartbeat").json()
    assert reply["desktop"] and not reply["monitoring_active"]
    assert client.post("/api/recovery/desktop-action", json={"action": "close"}).is_success
    assert client.get("/api/recovery/native").json()["action"] == "close"
    assert client.get("/api/recovery/native").json()["action"] is None


def test_faults_persist_allowlisted_fields_and_rate_limit_repeats(tmp_path):
    client = recovery_client(tmp_path)
    good = {"kind": "render-error", "error_type": "TypeError"}
    assert client.post("/api/recovery/fault", json={**good, "url": "/private"}).status_code == 422
    for _ in range(3):
        assert client.post("/api/recovery/fault", json=good).is_success
    lines = (tmp_path / "diagnostics" / "interface.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "event": "render-error",
        "type": "TypeError",
        "utc": json.loads(lines[0])["utc"],
    }
