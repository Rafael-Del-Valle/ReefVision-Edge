"""Exercise independent frozen converter identity and station profile repack checks."""

import hashlib
import zipfile

import pytest
from scripts.relink_private_windows_candidate import unpack_station, verify_tree


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_converter_tree_binds_hashes_and_rejects_extra_files(tmp_path):
    payload = tmp_path / "converter"
    payload.mkdir()
    (payload / "worker.exe").write_bytes(b"worker")
    manifest = tmp_path / "tree.sha256"
    manifest.write_text(sha(b"worker") + "  worker.exe\n", encoding="utf8")
    assert verify_tree(payload, manifest) == ["worker.exe"]
    (payload / "extra.pyd").write_bytes(b"other")
    with pytest.raises(ValueError, match="inventory"):
        verify_tree(payload, manifest)
    (payload / "extra.pyd").unlink()
    (payload / "worker.exe").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_tree(payload, manifest)


def test_repack_only_carries_verified_station_files(tmp_path):
    original = tmp_path / "profile.zip"
    with zipfile.ZipFile(original, "w") as package:
        package.writestr("backend/reefvision-edge-backend/backend.exe", b"station")
        package.writestr("converter/displaced.dll", b"old")
        package.writestr("runtime-profile.json", "{}")
        package.writestr("README.txt", "instructions")
    out = tmp_path / "stage"
    with zipfile.ZipFile(original) as package:
        metadata = unpack_station(package, out)
    assert metadata == {"runtime-profile.json": b"{}", "README.txt": b"instructions"}
    assert (out / "reefvision-edge-backend/backend.exe").read_bytes() == b"station"
    assert not (out / "converter").exists()
    with zipfile.ZipFile(original, "a") as package:
        package.writestr("backend/../escaped.dll", b"escape")
    with zipfile.ZipFile(original) as package, pytest.raises(ValueError, match="path"):
        unpack_station(package, tmp_path / "bad")
