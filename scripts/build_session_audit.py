"""Freeze the optional Windows session-integrity utility from one committed Edge revision."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def add_notices(repo: Path, pin: str, python: Path, bundle: Path) -> None:
    """Include installed license notices from the environment used to freeze the utility."""
    notices = bundle / "licenses"
    notices.mkdir()
    env = json.loads(
        subprocess.check_output(
            [
                str(python),
                "-c",
                "import json,sys,sysconfig; print(json.dumps("
                "[sys.base_prefix,sysconfig.get_path('purelib')]))",
            ],
            text=True,
        )
    )
    (bundle / "LICENSE").write_bytes(
        subprocess.check_output(["git", "show", f"{pin}:LICENSE"], cwd=repo)
    )
    shutil.copyfile(Path(env[0]) / "LICENSE.txt", notices / "CPython.txt")
    for dist in distributions(path=[env[1]]):
        name = re.sub(r"[^a-zA-Z0-9_.-]", "_", dist.metadata["Name"])
        for entry in dist.files or ():
            # Installed binary wheels can keep supplemental bundled notices in their module folder.
            if not entry.name.casefold().startswith(("license", "licence", "notice", "copying")):
                continue
            if ".." in entry.parts:
                continue
            source = Path(dist.locate_file(entry))
            if source.is_file():
                dest = notices / name / entry
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)


def build(repo: Path, pin: str, output: Path, python: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    pin = subprocess.check_output(
        ["git", "rev-parse", "--verify", pin + "^{commit}"], cwd=repo, text=True
    ).strip()
    archive = output / "source.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", "-o", str(archive), pin, "src/reefvision_edge"],
        cwd=repo,
        check=True,
    )
    source = output / "source"
    with ZipFile(archive) as z:
        # The archive is created immediately above from the selected repository's tracked source.
        z.extractall(source)
    entry = output / "session_audit_entry.py"
    entry.write_text(
        "from reefvision_edge.session_audit import main\nif __name__ == '__main__':\n    main()\n",
        encoding="utf8",
    )
    name = "reefvision-edge-session-audit"
    subprocess.run(
        [
            str(python),
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--noupx",
            "--onedir",
            "--paths",
            str(source / "src"),
            "--workpath",
            str(output / "work"),
            "--specpath",
            str(output),
            "--distpath",
            str(output / "dist"),
            "--name",
            name,
            str(entry),
        ],
        cwd=output,
        check=True,
    )
    bundle = output / "dist" / name
    (bundle / "SOURCE.json").write_text(
        json.dumps({"source_commit": pin, "entry": "reefvision_edge.session_audit:main"}, indent=2)
        + "\n",
        encoding="utf8",
    )
    add_notices(repo, pin, python, bundle)
    config = subprocess.check_output(["git", "show", f"{pin}:pyproject.toml"], cwd=repo)
    version = tomllib.loads(config.decode("utf8"))["project"]["version"]
    target = output / f"ReefVision-Edge-{version}-session-audit-windows-x64.zip"
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=3) as z:
        for item in sorted(bundle.rglob("*")):
            if item.is_file():
                z.write(item, item.relative_to(bundle))
    with target.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    target.with_suffix(".zip.sha256").write_text(f"{sha}  {target.name}\n", encoding="utf8")
    print(target.name, sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    build(
        Path(__file__).resolve().parents[1], args.pin, args.output.resolve(), args.python.resolve()
    )
