import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.fixtures.build_video import build_mjpeg_video

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings
from reefvision_edge.field_events import RuleEngine
from reefvision_edge.recorded_telemetry import parse_recorded
from reefvision_edge.survey_plot import Survey, estimate


def scene():
    rng = np.random.default_rng(127)
    return cv2.GaussianBlur(rng.integers(20, 210, (240, 320, 3), dtype=np.uint8), (3, 3), 0)


def test_fixed_scene_change_registration_and_confirmation():
    image = scene()
    engine = RuleEngine(
        [
            {
                "name": "plot change",
                "condition": "scene_change",
                "threshold": 1,
                "persistence": 1,
                "confirmations": 3,
                "region": "plot",
            }
        ],
        [{"name": "plot", "camera": "A", "points": [[0, 0], [0.7, 0], [0.7, 1], [0, 1]]}],
        "A",
    )

    def tick(frame, t):
        return engine.evaluate([], t, 320, 240, image=frame)

    assert not tick(image, 0)
    engine.set_baseline(image, [])
    assert not tick(cv2.convertScaleAbs(image, alpha=1.12, beta=15), 0.5)
    assert engine.scene_results["plot change"]["changed_percent"] == 0
    assert (
        not tick(np.roll(image, 35, axis=1), 1)
        and engine.scene_results["plot change"]["status"] == "unregistered"
    )
    assert not tick(np.roll(image, 2, axis=1), 1.2)
    outside = image.copy()
    outside[80:170, 250:300] = 20
    assert not tick(outside, 1.5)
    change = image.copy()
    change[70:174, 48:112] = 20
    assert not tick(change, 2)
    assert not tick(image, 2.5)
    assert not tick(change, 3)
    assert not tick(change, 3.6)
    event = tick(change, 4.4)[0]
    assert event["scene_comparison"]["changed_percent"] > 1 and not tick(change, 5)
    assert event["interpretation"] == "visual change for review"
    engine.reset_interval()
    assert not tick(change, 30)
    engine.set_baseline(change, [])
    assert not tick(change, 32)


def test_camera_scope_exclusion_and_health_deduplication():
    cfg = [{"name": "inside", "condition": "appears", "region": "exclude bed"}]
    region = [
        {
            "name": "exclude bed",
            "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]],
            "exclude": True,
            "camera": "A",
        }
    ]
    obj = {"track_id": 1, "score": 0.9, "box": [10, 10, 30, 30], "class_name": "habitat"}
    assert not RuleEngine(cfg, region, "B").evaluate([obj], 0, 100, 100)
    assert not RuleEngine(cfg, region, "A").evaluate([obj], 0, 100, 100)
    assert RuleEngine(cfg, region, "A").evaluate([dict(obj, box=[60, 10, 80, 30])], 0, 100, 100)
    rules = RuleEngine(
        [
            {
                "name": "offline",
                "condition": "camera_disconnect",
                "persistence": 1,
                "confirmations": 2,
            }
        ],
        [],
    )
    assert not rules.health({"state": "reconnecting"}, 1)
    assert (
        rules.health({"state": "reconnecting"}, 2.1)[0]["interpretation"]
        == "station equipment status"
    )
    assert not rules.health({"state": "reconnecting"}, 4)


def survey():
    def mark(x, y):
        return {"x": x, "y": y, "longitude": -155 + 0.0001 * x, "latitude": 20 + 0.0001 * y}

    return {
        "survey_reference": "Synthetic calibration plot",
        "coplanar_fixed_plot": True,
        "survey_error_m": 0.08,
        "marking_error_px": 1,
        "maximum_check_error_m": 0.3,
        "point": [0.5, 0.4],
        "controls": [mark(0.1, 0.1), mark(0.9, 0.1), mark(0.9, 0.9), mark(0.1, 0.9)],
        "checks": [mark(0.3, 0.4), mark(0.7, 0.6)],
    }


def test_survey_withholds_outside_geometry_and_failed_validation():
    body = survey()
    result = estimate(Survey.model_validate(body), 100, 100)
    assert result["geometry"]["coordinates"] == pytest.approx([-154.99995, 20.00004], abs=1e-8)
    assert result["properties"]["error_allowance_m"] > 0.08
    for invalid in [
        dict(body, point=[0.98, 0.5]),
        dict(body, coplanar_fixed_plot=False),
        dict(body, checks=[body["controls"][0], body["checks"][1]]),
        dict(body, checks=[dict(body["checks"][0], latitude=20.003), body["checks"][1]]),
    ]:
        with pytest.raises(ValueError):
            estimate(Survey.model_validate(invalid), 100, 100)


def test_recorded_plot_and_formats_through_normal_routes(tmp_path):
    app = create_app(Settings(data_dir=tmp_path / "station"))
    path = build_mjpeg_video(tmp_path / "survey.avi")
    with path.open("rb") as handle:
        source = app.state.media_store.import_video(handle, path.name)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        base = "/api/projects"
        url = f"{base}/survey-plot/{source.id}/2"
        assert client.get(url + "/frame.png").content.startswith(b"\x89PNG")
        output = client.post(url + "/point.geojson", json=survey())
        output.raise_for_status()
        props = output.json()["properties"]
        assert props["source_sha256"] == source.sha256 and props["frame_index"] == 2
        assert client.get(f"{base}/survey-plot/{source.id}/99/frame.png").status_code == 422
        payload = {
            "source_id": source.id,
            "format": "csv",
            "provenance": "Constructed markers",
            "text": (
                "start_ms,end_ms,latitude,longitude,heading_deg\n10,80,20,-155,40\n110,160,,,\n"
            ),
        }
        receipt = client.put(base + "/telemetry", json=payload)
        receipt.raise_for_status()
        track = client.get(f"{base}/telemetry/{source.id}/track.geojson").json()
        assert track["total_fixes"] == 1 and track["position_of"] == "recording platform"
        assert track["features"][0]["properties"]["heading_deg"] == 40
        original = client.get(
            f"{base}/telemetry/{source.id}/original/{receipt.json()['text_sha256']}"
        )
        assert (
            original.content == payload["text"].encode()
            and "telemetry.csv" in original.headers["Content-Disposition"]
        )


def test_gpx_requires_explicit_video_clock_and_point_support():
    text = (
        '<gpx><trk><trkseg><trkpt lat="20" lon="-155">'
        "<time>2026-01-01T00:00:01Z</time></trkpt></trkseg></trk></gpx>"
    )
    assert parse_recorded(text, "gpx", "fixture", "2026-01-01T00:00:00Z")[0]["start_ms"] == 1000
    with pytest.raises(ValueError):
        parse_recorded(text, "gpx", "fixture", None)
    with pytest.raises(ValueError):
        parse_recorded(
            '[{"start_ms":1,"end_ms":2,"latitude":99,"longitude":40}]', "json", "fixture", None
        )
