"""Build a private deterministic adapter archive against a verified Windows candidate core."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verified_candidate(candidate: Path, expected: str) -> tuple[str, str]:
    # The approved digest is supplied independently of the directory being packaged.
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("Supply the release wheel SHA-256.")
    manifest = json.loads((candidate / "build-provenance.json").read_bytes())
    versions = candidate / "backend-versions.txt"
    if hashlib.sha256(versions.read_bytes()).hexdigest() != manifest["backend_versions_sha256"]:
        raise ValueError("The candidate runtime version manifest changed.")
    for version in ("0.2.0", "0.3.0", "1.0.0", "1.0.1", "1.1.0"):
        name = f"reefvision_edge-{version}-py3-none-any.whl"
        path = candidate / name
        if (
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest()
            == expected.lower()
            == manifest["application_wheel_sha256"]
        ):
            return version, name
    raise ValueError("No approved, station-compatible release wheel matched the supplied digest.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--wheel-sha256", required=True, help="Independent digest of the release wheel"
    )
    args = parser.parse_args()
    version, core_wheel = verified_candidate(args.candidate, args.wheel_sha256)
    archive = f"ReefVision-Edge-{version}-native-TensorRT-1.0-windows-x64.zip"
    files = {
        core_wheel: args.candidate / core_wheel,
        "README.md": ROOT / "docs/native-tensorrt.md",
        "native-tensorrt.md": ROOT / "docs/native-tensorrt.md",
        "LICENSE": ROOT / "LICENSE",
        "models-and-cameras-v0.2.md": ROOT / "docs/models-and-cameras-v0.2.md",
        "register_native_tensorrt.py": ROOT / "src/reefvision_edge/native_tensorrt.py",
        "runtime-windows-cuda.lock": ROOT / "packaging/windows/runtime-windows-cuda.lock",
        "windows-extra.lock": ROOT / "deploy/native-tensorrt/windows-extra.lock",
        "backend-versions.txt": args.candidate / "backend-versions.txt",
    }
    if version in {"1.0.0", "1.0.1", "1.1.0"}:
        files["README.md"] = ROOT / "deploy/native-tensorrt/README-1.0.md"
    contents = {name: path.read_bytes() for name, path in files.items()}
    if version in {"1.0.1", "1.1.0"}:
        contents["README.md"] = contents["README.md"].replace(
            b"Edge 1.0.0", f"Edge {version}".encode()
        )
    if version == "1.1.0":
        contents["README.md"] = (
            contents["README.md"]
            .replace(b"Field Research Edition", b"Field Optimization Edition")
            .replace(b"1.0 desktop", b"1.1 desktop")
        )
    # Normalize repository text across checkouts to make the payload reproducible.
    for name in contents:
        if not name.endswith(".whl"):
            contents[name] = contents[name].replace(b"\r\n", b"\n")
    contents["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(contents.items())
    ).encode()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / archive
    with zipfile.ZipFile(target, "x") as bundle:
        for name, data in sorted(contents.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{sha}  {target.name}\n", encoding="utf8")
    print(target, sha)


if __name__ == "__main__":
    main()
