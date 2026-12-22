"""Assemble the small standalone native pose converter ZIP from a committed tree."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "convert.py",
    "requirements.txt",
    "README.md",
    "native/__init__.py",
    "native/model.py",
    "native/schema.py",
    "native/errors.py",
)


def build(ref: str, dest: Path) -> Path:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    files = {
        name: subprocess.check_output(
            ["git", "show", f"{commit}:tools/reefpose_converter/{name}"], cwd=ROOT
        )
        for name in FILES
    }
    files["LICENSE"] = subprocess.check_output(["git", "show", f"{commit}:LICENSE"], cwd=ROOT)
    files["SOURCE-COMMIT"] = (commit + "\n").encode("ascii")
    config = subprocess.check_output(["git", "show", f"{commit}:pyproject.toml"], cwd=ROOT)
    version = tomllib.loads(config.decode())["project"]["version"]
    if version not in {"0.2.0", "0.3.0", "1.0.0", "1.0.1", "1.1.0"}:
        raise ValueError("Choose a qualified Edge station release.")
    if version in {"1.0.0", "1.0.1", "1.1.0"}:
        files["conversion.md"] = files["README.md"]
        guide = ROOT / "tools/reefpose_converter/README-1.0.md"
        files["README.md"] = guide.read_bytes().replace(b"\r\n", b"\n")
    if version in {"1.0.1", "1.1.0"}:
        files["README.md"] = files["README.md"].replace(b"Edge 1.0.0", f"Edge {version}".encode())
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("ascii")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"ReefVision-Edge-v{version}-ReefPose-S-converter-1.0.0-{commit[:12]}.zip"
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.external_attr = 0o100644 << 16
            archive.writestr(member, data, compress_type=ZIP_DEFLATED)
    with ZipFile(out) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(files)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".zip.sha256").write_text(
        f"{sha}  {out.name}\n", encoding="ascii", newline="\n"
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", default="HEAD")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(build(args.ref, args.out))
