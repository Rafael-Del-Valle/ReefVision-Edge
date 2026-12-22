"""Record a freshly frozen Windows converter independently of the station source."""

import argparse
import hashlib
import json
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(tree, source, pin, manifest, out):
    pin = subprocess.check_output(["git", "rev-parse", pin + "^{commit}"], text=True).strip()
    inputs = [
        "src/reefvision_edge/converter_worker.py",
        "packaging/windows/model-converter.lock",
        "packaging/windows/reefvision-edge-model-converter.spec",
        "packaging/windows/model-converter-licenses.json",
    ]
    for name in inputs:
        committed = subprocess.check_output(["git", "show", pin + ":" + name])
        assert committed.replace(b"\r\n", b"\n") == (source / name).read_bytes().replace(
            b"\r\n", b"\n"
        )
    lock = (source / inputs[1]).read_text(encoding="utf-8")
    pins = re.findall(r"^([\w.-]+)==([^\s]+) --hash=sha256:([0-9a-f]{64})$", lock, flags=re.M)
    assert pins and all(version(name) == expected for name, expected, _ in pins)
    filelock = next(expected for name, expected, _ in pins if name == "filelock")
    executable = tree / "reefvision-edge-model-converter/reefvision-edge-model-converter.exe"
    frozen = CArchiveReader(str(executable))
    pyz = frozen.open_embedded_archive(next(n for n in frozen.toc if n.endswith(".pyz")))
    assert filelock in pyz.extract("filelock.version").co_consts
    assert not any(n == "pip" or n.startswith("pip.") for n in pyz.toc)
    assert not any("pip" in path.relative_to(tree).parts for path in tree.rglob("*"))
    entries = [file for file in sorted(tree.rglob("*")) if file.is_file()]
    with manifest.open("x", encoding="utf-8", newline="\n") as handle:
        for file in entries:
            handle.write(digest(file) + "  " + file.relative_to(tree).as_posix() + "\n")
    report = dict(
        source_commit=pin,
        converter_sha256=digest(executable),
        converter_tree_manifest_sha256=digest(manifest),
        converter_file_count=len(entries),
        converter_inputs={name: digest(source / name) for name in inputs},
        locked_distributions_verified=len(pins),
        frozen_filelock=filelock,
        frozen_pip_modules=0,
        pyinstaller=version("pyinstaller"),
        signing="unsigned",
    )
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ["tree", "source", "pin", "manifest", "out"]:
        parser.add_argument(argument, type=str if argument == "pin" else Path)
    print(json.dumps(verify(**vars(parser.parse_args()))))
