import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from scripts import build_reefpose_converter, package_native_tensorrt


def test_native_release_starts_with_matching_station_instructions(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    wheel = candidate / "reefvision_edge-1.0.0-py3-none-any.whl"
    wheel.write_bytes(b"package control")
    versions = candidate / "backend-versions.txt"
    versions.write_bytes(b"fixture\n")
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    (candidate / "build-provenance.json").write_text(
        json.dumps(
            {
                "application_wheel_sha256": sha,
                "backend_versions_sha256": hashlib.sha256(versions.read_bytes()).hexdigest(),
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package",
            "--candidate",
            str(candidate),
            "--out",
            str(tmp_path / "out"),
            "--wheel-sha256",
            sha,
        ],
    )
    package_native_tensorrt.main()
    with ZipFile(next((tmp_path / "out").glob("*.zip"))) as archive:
        guide = archive.read("README.md").decode()
        assert "Edge 1.0.0" in guide and "Programs\\ReefVision-Edge\\ReefVision-Edge.exe" in guide
        assert "native-tensorrt.md" in guide and "native-tensorrt.md" in archive.namelist()


def test_pose_release_separates_model_contract_and_current_setup(tmp_path, monkeypatch):
    pin = "a1" * 20
    blobs = {name: (name + "\n").encode() for name in build_reefpose_converter.FILES}

    def fixture(cmd, **kwargs):
        if cmd[1] == "rev-parse":
            return pin + "\n"
        key = cmd[-1].split(":", 1)[1]
        if key == "pyproject.toml":
            return b'[project]\nversion="1.0.0"\n'
        if key == "LICENSE":
            return b"license\n"
        return blobs[Path(key).relative_to("tools/reefpose_converter").as_posix()]

    monkeypatch.setattr(build_reefpose_converter.subprocess, "check_output", fixture)
    bundle = build_reefpose_converter.build(pin, tmp_path)
    with ZipFile(bundle) as archive:
        assert "Edge 1.0.0" in archive.read("README.md").decode()
        assert archive.read("conversion.md") == blobs["README.md"]
        assert archive.read("SOURCE-COMMIT").decode().strip() == pin
        for key in blobs.keys() - {"README.md"}:
            assert archive.read(key) == blobs[key]
