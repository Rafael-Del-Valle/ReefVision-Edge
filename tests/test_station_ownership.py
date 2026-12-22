from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from reefvision_edge.app import create_app
from reefvision_edge.config import Settings


def test_second_service_cannot_recover_another_live_station(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings)
    with (
        TestClient(app, base_url="http://localhost"),
        pytest.raises(RuntimeError, match="already in use"),
    ):
        create_app(settings)
    with TestClient(create_app(settings), base_url="http://localhost") as restarted:
        assert restarted.get("/api/health").is_success
