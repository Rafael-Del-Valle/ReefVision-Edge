import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
from tests.fixtures.build_video import build_mjpeg_video

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings

CUES = """1
00:00:00,100 --> 00:00:00,200
[latitude: 20.5] [longitude: 179.9] [rel_alt: 12]

2
00:00:00,200 --> 00:00:00,300
[latitude: 20.6] [longitude: -179.9]

3
00:00:00,700 --> 00:00:00,900
[latitude: 20.7] [longitude: -179.85]
"""


def test_recorded_srt_positions_clock_gaps_and_immutable_provenance(tmp_path: Path):
    app = create_app(Settings(data_dir=tmp_path / "station"))
    vid = build_mjpeg_video(tmp_path / "local.avi", frame_count=4, fps=4)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        with vid.open("rb") as f:
            source = app.state.media_store.import_video(f, vid.name)
        url = f"/api/projects/telemetry/{source.id}"
        payload = dict(source_id=source.id, text=CUES, provenance="camera.srt", offset_ms=30)
        uploaded = client.put("/api/projects/telemetry", json=payload)
        assert uploaded.status_code == 200
        digest = hashlib.sha256(CUES.encode()).hexdigest()
        assert uploaded.json()["text_sha256"] == digest
        data = client.get(url + "/track.geojson").json()
        assert data["position_of"] == "recording platform"
        assert [f["properties"]["start_ms"] for f in data["features"]] == [130, 230, 730]
        assert [f["properties"]["section"] for f in data["features"]] == [1, 2, 3]
        assert data["features"][0]["geometry"]["coordinates"] == [179.9, 20.5]
        preview = client.get(url + "/track.geojson?limit=2").json()
        assert preview["total_fixes"] == 3 and len(preview["features"]) == 2
        assert client.put(
            "/api/projects/telemetry", json={**payload, "text": CUES.replace("20.5", "20.51")}
        ).is_success
        assert client.get(url + "/original/" + digest).content == CUES.encode()
        assert client.get(url + "/original/" + "0" * 64).status_code == 404
