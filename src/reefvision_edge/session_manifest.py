"""Portable technical provenance for a single monitoring run."""

import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def environment() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "numpy",
        "openpyxl",
        "onnxruntime",
        "onnxruntime-gpu",
        "opencv-python-headless",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def write_start(directory: Path, record: dict[str, Any]) -> None:
    session = directory / f"reefvision-session-{record['run_id']}"
    # A second run or a file belonging to the researcher must never be replaced.
    session.mkdir()
    staging = session / "session.json.partial"
    try:
        with staging.open("x", encoding="utf-8") as out:
            json.dump(record, out, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        staging.rename(session / "session.json")
    except BaseException:
        staging.unlink(missing_ok=True)
        session.rmdir()
        raise
