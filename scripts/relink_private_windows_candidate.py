"""Relink frozen Windows station packages with an independently qualified, pinned converter."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path, PureWindowsPath

CONVERTER_EXE = "reefvision-edge-model-converter/reefvision-edge-model-converter.exe"
BACKEND_EXE = "reefvision-edge-backend/reefvision-edge-backend.exe"
LAUNCHER = "packaging/windows/launcher/target/release/reefvision-edge-launcher.exe"


def digest(file):
    with file.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def checked(file, expected):
    if digest(file) != expected:
        raise ValueError(f"Invalid checksum for {file.name}")
    return file


def safe_path(value):
    path = PureWindowsPath(value)
    if (
        not value
        or path.drive
        or path.root
        or "\\" in value
        or ":" in value
        or any(item in ("", ".", "..") for item in value.split("/"))
    ):
        raise ValueError(f"Invalid package path: {value!r}")
    return value


def verify_tree(directory, manifest):
    expected = {}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        checksum, path = line.split("  ", 1)
        safe_path(path)
        if path in expected or not re.fullmatch("[0-9a-f]{64}", checksum):
            raise ValueError(f"Invalid tree entry {path!r}")
        expected[path] = checksum
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if not expected or actual != set(expected):
        raise ValueError("Converter file inventory differs from its qualified tree")
    for path, checksum in expected.items():
        checked(directory / path, checksum)
    return sorted(expected)


def unpack_station(archive, destination):
    meta = {}
    seen = set()
    for item in archive.infolist():
        name = safe_path(item.filename)
        if name.lower() in seen:
            raise ValueError(f"Duplicate archive path {name}")
        seen.add(name.lower())
        if name.startswith("converter/"):
            continue
        if name in ("runtime-profile.json", "README.txt"):
            meta[name] = archive.read(item)
            continue
        if not name.startswith("backend/reefvision-edge-backend/"):
            raise ValueError(f"Unexpected station file {name}")
        target = destination / name.removeprefix("backend/")
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(item) as src, target.open("xb") as out:
            shutil.copyfileobj(src, out, length=1024 * 1024)
    if set(meta) != {"runtime-profile.json", "README.txt"}:
        raise ValueError("Missing station runtime metadata")
    return meta


def package(archive, backend, converter, member_names, metadata):
    count = 0
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as output:
        for file in sorted(backend.rglob("*")):
            if file.is_file():
                output.write(file, "backend/" + file.relative_to(backend).as_posix())
                count += 1
        for name in member_names:
            output.write(converter / name, "converter/" + name)
        for name, content in metadata.items():
            output.writestr(name, content)
    with zipfile.ZipFile(archive) as result:
        if bad := result.testzip():
            raise ValueError(f"Invalid ZIP member {bad}")
    return count + len(member_names) + len(metadata)


def main(args):
    frozen, owner = args.frozen.resolve(), args.converter_build.resolve()
    stage = args.output.resolve()
    original = checked(frozen / "build-provenance.json", args.station_manifest_sha256)
    manifest = checked(owner / "build-provenance.json", args.converter_manifest_sha256)
    build = json.loads(original.read_bytes())
    converter_record = json.loads(manifest.read_bytes())
    if (
        build["source_commit"] != args.application_pin
        or converter_record["source_commit"] != args.converter_pin
    ):
        raise ValueError("Release source identity mismatch")
    tree = checked(
        owner / "converter-tree.sha256", converter_record["converter_tree_manifest_sha256"]
    )
    converter = owner / "converter"
    members = verify_tree(converter, tree)
    if len(members) != converter_record["converter_file_count"]:
        raise ValueError("Converter file count differs from its provenance")
    if set(converter_record["converter_inputs"]) != set(build["converter_inputs"]):
        raise ValueError("Converter source inputs differ from the expected inventory")
    for name, checksum in converter_record["converter_inputs"].items():
        actual = checked(owner / "source" / safe_path(name), checksum).read_bytes()
        committed = subprocess.check_output(["git", "show", args.converter_pin + ":" + name])
        if actual.replace(b"\r\n", b"\n") != committed.replace(b"\r\n", b"\n"):
            raise ValueError(f"Converter source input differs from its pinned commit: {name}")
    checked(converter / CONVERTER_EXE, converter_record["converter_sha256"])
    source_zip = checked(frozen / "source.zip", build["source_archive_sha256"])
    launcher = checked(frozen / "source" / LAUNCHER, build["launcher_sha256"])
    prerequisite = checked(args.webview2.resolve(), build["webview2_prerequisite_sha256"])
    station_archives = {
        name: checked(frozen / safe_path(profile["archive"]), profile["sha256"])
        for name, profile in build["windows_profiles"].items()
    }
    if set(station_archives) != {"cpu", "cuda"}:
        raise ValueError("Incomplete Windows profiles")
    stage.mkdir(parents=True, exist_ok=False)
    src = stage / "source"
    with zipfile.ZipFile(source_zip) as original_source:
        for filename in (
            "scripts/link_windows_msi.ps1",
            "packaging/windows/wix/main.wxs",
            "packaging/windows/launcher/icons/icon.ico",
            "packaging/windows/launcher/tauri.conf.json",
        ):
            original_source.extract(filename, src)
    (src / LAUNCHER).parent.mkdir(parents=True)
    shutil.copy2(launcher, src / LAUNCHER)
    shutil.copy2(source_zip, stage / "source.zip")
    (wheel,) = frozen.glob("*.whl")
    shutil.copy2(checked(wheel, build["application_wheel_sha256"]), stage / wheel.name)
    versions = checked(frozen / "backend-versions.txt", build["backend_versions_sha256"])
    shutil.copy2(versions, stage / versions.name)
    shutil.copy2(manifest, stage / "converter-provenance.json")
    shutil.copy2(tree, stage / "converter-sha256.txt")
    for name, record in build["windows_profiles"].items():
        archive = station_archives[name]
        backend = stage / ("backend" if name == "cuda" else "cpu")
        with zipfile.ZipFile(archive) as previous:
            metadata = unpack_station(previous, backend)
        checked(backend / BACKEND_EXE, record["backend_sha256"])
        if json.loads(metadata["runtime-profile.json"]) != record["runtime"]:
            raise ValueError(f"Runtime diagnostics differ for {name}")
        portable = stage / archive.name
        record["files"] = package(portable, backend, converter, members, metadata)
        record.update(
            previous_archive_sha256=record["sha256"],
            sha256=digest(portable),
            bytes=portable.stat().st_size,
        )
        portable.with_suffix(".zip.sha256").write_text(
            f"{record['sha256']}  {portable.name}\n", encoding="ascii"
        )
    # Harvest only the freshly verified and unpacked CUDA-capable station backend.
    subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            src / "scripts/link_windows_msi.ps1",
            "-Backend",
            stage / "backend",
            "-Converter",
            converter,
            "-WebView2Installer",
            prerequisite,
            "-Output",
            stage,
        ],
        check=True,
    )
    msi = stage / safe_path(build["msi"])
    build.update(
        previous_msi_sha256=build["msi_sha256"],
        msi_sha256=digest(msi),
        msi_bytes=msi.stat().st_size,
        station_input_manifest_sha256=args.station_manifest_sha256,
        converter_source_commit=args.converter_pin,
        converter_provenance_sha256=args.converter_manifest_sha256,
        converter_tree_manifest_sha256=digest(tree),
        converter_sha256=digest(converter / CONVERTER_EXE),
        previous_converter_inputs=build.pop("converter_inputs"),
    )
    build["converter_inputs"] = converter_record["converter_inputs"]
    result = stage / "build-provenance.json"
    result.write_text(json.dumps(build, indent=2) + "\n", encoding="utf8")
    print(f"Final Windows build record {result} ({digest(result)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "converter-build", "webview2", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in (
        "application-pin",
        "converter-pin",
        "station-manifest-sha256",
        "converter-manifest-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    main(parser.parse_args())
