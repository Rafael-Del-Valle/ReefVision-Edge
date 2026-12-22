import json
import tomllib
from pathlib import Path

from reefvision_edge import __version__


def test_private_research_edition_versions_agree():
    root = Path(__file__).resolve().parents[1]
    launcher = root / "packaging/windows/launcher"
    assert __version__ == "1.1.8"
    assert tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"] == __version__
    assert tomllib.loads((launcher / "Cargo.toml").read_text())["package"]["version"] == __version__
    lock = tomllib.loads((launcher / "Cargo.lock").read_text(encoding="utf8"))
    assert (
        next(p["version"] for p in lock["package"] if p["name"] == "reefvision-edge-launcher")
        == __version__
    )
    assert json.loads((launcher / "tauri.conf.json").read_bytes())["version"] == __version__
    assert json.loads((root / "web/package.json").read_bytes())["version"] == __version__
    assert (
        json.loads((root / "web/package-lock.json").read_bytes())["packages"][""]["version"]
        == __version__
    )
