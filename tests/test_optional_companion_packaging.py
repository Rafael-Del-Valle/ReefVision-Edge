import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from scripts import build_reefpose_converter
from scripts.package_native_tensorrt import verified_candidate


def test_native_companion_checks_both_candidate_and_supplied_digests(tmp_path: Path) -> None:
    wheel = tmp_path / "reefvision_edge-0.3.0-py3-none-any.whl"
    wheel.write_bytes(b"controlled packaging test wheel")
    expected = hashlib.sha256(wheel.read_bytes()).hexdigest()
    runtime = tmp_path / "backend-versions.txt"
    runtime.write_bytes(b"onnxruntime-gpu==1.32.0\n")
    manifest = {
        "application_wheel_sha256": expected,
        "backend_versions_sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
    }
    (tmp_path / "build-provenance.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert verified_candidate(tmp_path, expected) == ("0.3.0", wheel.name)
    with pytest.raises(ValueError, match="matched"):
        verified_candidate(tmp_path, "1" * 64)
    wheel.write_bytes(b"changed")
    with pytest.raises(ValueError, match="matched"):
        verified_candidate(tmp_path, expected)


def test_reefpose_archive_is_replayable_and_uses_requested_release_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = "a12b" * 10
    blobs = {
        f"tools/reefpose_converter/{name}": (name + "\n").encode()
        for name in build_reefpose_converter.FILES
    }
    blobs.update({"LICENSE": b"fixture\n", "pyproject.toml": b'[project]\nversion="0.3.0"\n'})

    def read_fixture_tree(command, *, cwd, text=False):
        assert cwd == build_reefpose_converter.ROOT
        if command == ["git", "rev-parse", "--verify", "fixture-release^{commit}"]:
            assert text
            return pin + "\n"
        assert command[:2] == ["git", "show"] and len(command) == 3
        commit, name = command[2].split(":", 1)
        assert commit == pin and not text
        return blobs[name]

    # Exercise archive contents and replay without inheriting workstation Git settings.
    monkeypatch.setattr(build_reefpose_converter.subprocess, "check_output", read_fixture_tree)
    first = build_reefpose_converter.build("fixture-release", tmp_path / "first")
    second = build_reefpose_converter.build("fixture-release", tmp_path / "second")
    assert first.read_bytes() == second.read_bytes()
    assert "v0.3.0" in first.name
    with ZipFile(first) as archive:
        assert archive.read("SOURCE-COMMIT").decode().strip() == pin
        for name in build_reefpose_converter.FILES:
            assert archive.read(name) == blobs[f"tools/reefpose_converter/{name}"]
        for entry in archive.read("SHA256SUMS").decode().splitlines():
            digest, name = entry.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
