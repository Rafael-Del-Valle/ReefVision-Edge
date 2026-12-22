"""Inspect or provision a Jetson from the accompanying hash-pinned offline ARM64 bundle."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "--install",
        action="store_true",
        help="Install the validated BSP profile for the current station user",
    )
    install = args.parse_args().install
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "jetson-deployment.json").read_bytes())
    archive = root / manifest["runtime"]
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != manifest["runtime_sha256"]:
            raise SystemExit("ARM64 runtime archive digest mismatch")
    with tempfile.TemporaryDirectory(prefix="reefvision-field-") as directory:
        with zipfile.ZipFile(archive) as payload:
            payload.extractall(directory)
        expanded = Path(directory)
        if (expanded / "SOURCE-COMMIT").read_text().strip() != manifest["source_commit"]:
            raise SystemExit("Embedded runtime source mismatch")
        outcome = subprocess.run(
            [sys.executable, expanded / "check-platform.py", "bsp"], check=False
        )
        if outcome.returncode:
            raise SystemExit(outcome.returncode)
        if install:
            if platform.system() != "Linux" or os.geteuid() == 0:
                raise SystemExit("Use the non-root Linux station account.")
            subprocess.run(["sh", expanded / "install-user.sh", "bsp"], check=True)


if __name__ == "__main__":
    main()
