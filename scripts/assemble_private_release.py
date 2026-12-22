"""Assemble a private handoff using the pinned receipts and verify every archive member."""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def add_verified_file(source, target, expected):
    if digest(source) != expected:
        raise ValueError(f"Source checksum mismatch for {source}")
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    if digest(target) != expected:
        raise ValueError(f"Delivered checksum mismatch for {target}")


def check_archive(path, checksum_name):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError(f"Corrupt archive: {path}")
        entries = {}
        for line in archive.read(checksum_name).decode().splitlines():
            checksum, name = line.split(None, 1)
            name = name.strip().lstrip("*").removeprefix("./")
            if name in entries or len(checksum) != 64:
                raise ValueError(f"Invalid checksum entry: {name}")
            entries[name] = checksum
        members = [item for item in archive.namelist() if not item.endswith("/")]
        if len(members) != len(set(members)) or set(members) != set(entries) | {checksum_name}:
            raise ValueError(f"Archive inventory mismatch: {path}")
        for name, expected in entries.items():
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Changed archive member: {name}")
            if name.endswith(".xlsx"):
                book = load_workbook(io.BytesIO(data), read_only=True)
                try:
                    if not book.sheetnames or next(book.active.values, None) is None:
                        raise ValueError(f"Empty workbook: {name}")
                finally:
                    book.close()
        return len(entries)


def make_evidence(path, candidate):
    sources = {"README.md": ROOT / "README.md"}
    for item in sorted((ROOT / "docs").glob("*.md")):
        sources[item.relative_to(ROOT).as_posix()] = item
    for folder in ("docs/acceptance", "docs/screenshots", "examples/v0.2-camera-study"):
        for item in sorted((ROOT / folder).rglob("*")):
            if item.is_file():
                sources[item.relative_to(ROOT).as_posix()] = item
    for name in (
        "docs/specs/ReefVision-Edge-v0.2.0.md",
        "tools/reefpose_converter/README.md",
        "tools/reefpose_converter/requirements.txt",
    ):
        sources[name] = ROOT / name
    # The core freeze wheel versions include build inputs. Its receipt identifies runtime scope.
    sources["build/windows-backend-versions.txt"] = candidate / "backend-versions.txt"
    sources["build/windows-converter.lock"] = ROOT / "packaging/windows/model-converter.lock"
    sources["build/windows-launcher-Cargo.lock"] = ROOT / "packaging/windows/launcher/Cargo.lock"
    sources["build/dashboard-package-lock.json"] = ROOT / "web/package-lock.json"
    checks = ("pytest", "ruff", "mypy", "dependencies", "native", "browser", "webunit", "webtypes")
    for check in checks:
        item = ROOT / ".artifacts" / f"qualification-{check}.txt"
        sources["checks/" + item.name] = item
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        checksums = []
        for name, item in sorted(sources.items()):
            archive.write(item, name)
            checksums.append(f"{digest(item)}  {name}")
        archive.writestr("SHA256SUMS.txt", "\n".join(checksums) + "\n")
    return check_archive(path, "SHA256SUMS.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--addon", type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    windows = read_json("docs/acceptance/windows/final-package.json")
    jetson = read_json("docs/acceptance/jetson/bundle.json")
    candidate = ROOT / ".artifacts/windows-msi" / ("candidate-" + windows["source_commit"][:12])
    windows_file = output / "ReefVision-Edge-v0.2.0-windows-x64.msi"
    jetson_file = output / "ReefVision-Edge-v0.2.0-jetson-aarch64.zip"
    evidence = output / "ReefVision-Edge-v0.2.0-qualification.zip"
    add_verified_file(candidate / windows["msi"], windows_file, windows["msi_sha256"])
    add_verified_file(ROOT / ".artifacts/jetson" / jetson["bundle"], jetson_file, jetson["sha256"])
    files = [windows_file, jetson_file, evidence]
    core = {windows_file.name: windows["source_commit"], jetson_file.name: jetson["source_commit"]}
    member_counts = {jetson_file.name: check_archive(jetson_file, "SHA256SUMS")}
    member_counts[evidence.name] = make_evidence(evidence, candidate)
    for item in args.addon:
        addon = item.resolve()
        if not addon.is_file() or not zipfile.is_zipfile(addon):
            raise ValueError(f"Expected a private adapter distribution ZIP: {item}")
        target = output / addon.name
        addon_hash = addon.with_suffix(".zip.sha256").read_text(encoding="utf8").split()[0]
        add_verified_file(addon, target, addon_hash)
        member_counts[target.name] = check_archive(target, "SHA256SUMS")
        files.append(target)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(
        version="0.2.0",
        status="private unsigned candidate",
        branch=subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip(),
        starting_commit="b887eef269130ea612a9f9ea128c1d54aff813c3",
        handoff_commit=revision,
        application_source_commits=core,
        verified_archive_members=member_counts,
        artifacts={p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in files},
    )
    manifest_file = output / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = [f"{digest(item)}  {item.name}" for item in [*files, manifest_file]]
    (output / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
