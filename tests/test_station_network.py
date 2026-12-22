from fastapi.testclient import TestClient

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


def test_identity_queue_retries_and_scoped_enrollment(tmp_path, monkeypatch):
    cfg = Settings(data_dir=tmp_path)
    app = create_app(cfg)
    with TestClient(app, base_url="http://localhost") as client:
        ident = client.get("/api/station/status").json()["id"]
        route = {
            "name": "lab",
            "kind": "webhook",
            "target": "https://localhost:65530/events",
            "severity": "warning",
            "cooldown": 0,
        }
        assert client.post("/api/station/routes", json=route).status_code == 200
        n = app.state.field.network
        n.event("first", {"name": "Change", "severity": "info"})
        n.event("second", {"name": "Change", "severity": "critical"})
        assert len(n.queue()) == 1
        assert n.queue()[0]["state"] in ("pending", "retry")
        enrollment = client.post(
            "/api/station/peers", json={"id": "test-station", "name": "North"}
        ).json()
        assert (
            client.post(
                "/api/station/reports/test-station", json={"id": "test-station"}
            ).status_code
            == 401
        )
        headers = {"Authorization": "Bearer " + enrollment["token"]}
        assert (
            client.post(
                "/api/station/reports/test-station",
                headers=headers,
                json={"id": "test-station", "cameras": 1},
            ).status_code
            == 200
        )
        assert client.get("/api/station/peers").json()[0]["status"]["cameras"] == 1
    app = create_app(cfg)
    assert app.state.field.network.identity == ident


def test_one_capture_time_is_shared_by_all_notification_routes(tmp_path, monkeypatch):
    network = create_app(Settings(data_dir=tmp_path / "station")).state.field.network
    routes = [
        {"id": s, "kind": s, "enabled": True, "severity": "warning"} for s in ("webhook", "mqtt")
    ]
    captured = []
    monkeypatch.setattr(network, "routes", lambda: routes)
    monkeypatch.setattr(network, "enqueue", lambda route, tag, body: captured.append(body))
    times = iter([1001, 1002, 1003])
    monkeypatch.setattr("reefvision_edge.station_network.time.time", lambda: next(times))
    network.event("same", {"name": "Change", "severity": "critical", "captured_at": 999.75})
    assert [v["ts"] for v in captured] == [999, 999]


def test_remote_cleartext_refused_even_with_credentials(tmp_path):
    cfg = Settings(
        data_dir=tmp_path, bind_host="0.0.0.0", auth_username="test", auth_password="secret"
    )
    client = TestClient(create_app(cfg), base_url="http://station.local")
    assert client.get("/api/health", auth=("test", "secret")).status_code == 403
