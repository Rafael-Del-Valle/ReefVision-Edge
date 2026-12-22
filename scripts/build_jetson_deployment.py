"""Wrap one verified native field runtime with board provisioning from its exact commit."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(runtime, output):
    with runtime.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    expected, name = runtime.with_suffix(".zip.sha256").read_text().strip().split("  ", 1)
    if (expected, name) != (digest, runtime.name):
        raise ValueError("Native runtime does not match its sidecar checksum")
    with zipfile.ZipFile(runtime) as package:
        commit = package.read("SOURCE-COMMIT").decode().strip()
        wheels = [
            Path(n).name for n in package.namelist() if n.startswith("wheels/reefvision_edge-")
        ]
        if len(wheels) != 1:
            raise ValueError("Expected one ReefVision application wheel")
        version = wheels[0].split("-")[1]
    output.mkdir(exist_ok=True, parents=True)
    target = output / f"ReefVision-Edge-v{version}-jetson-deployment-{commit[:12]}.zip"
    manifest = dict(
        source_commit=commit,
        runtime=runtime.name,
        runtime_sha256=digest,
        version=version,
        hardware_qualification="Requires validation on the actual Jetson and carrier",
    )
    with zipfile.ZipFile(target, "x", zipfile.ZIP_STORED) as kit:
        kit.write(runtime, runtime.name)
        for src, dst in (
            ("deploy/jetson/install-board.py", "install-board.py"),
            ("deploy/jetson/BOARD.md", "README.md"),
        ):
            kit.writestr(
                dst, subprocess.check_output(["git", "show", commit + ":" + src], cwd=ROOT)
            )
        kit.writestr("jetson-deployment.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(target) as kit:
        if kit.testzip():
            raise ValueError("Board kit CRC error")
    with target.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    target.with_suffix(".zip.sha256").write_text(
        f"{checksum}  {target.name}\n", newline="\n", encoding="ascii"
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.runtime, args.output))
