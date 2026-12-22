"""Query public advisory metadata for the exact build inputs without transmitting station data."""

import argparse
import json
import subprocess
import tomllib
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile


def inventory(
    root: Path, interpreters: dict[str, Path] | None = None, arm_zip: Path | None = None
) -> dict[tuple[str, str, str], set[str]]:
    packages: dict[tuple[str, str, str], set[str]] = {}

    def add(ecosystem: str, name: str, version: str, group: str) -> None:
        if not name.lower().startswith("reefvision"):
            packages.setdefault((ecosystem, name, version), set()).add(group)

    if interpreters is None:
        interpreters = {
            folder: root / ".artifacts/windows-msi" / folder / "Scripts/python.exe"
            for folder in ("build-venv", "converter-venv")
        }
    for folder, exe in interpreters.items():
        payload = subprocess.check_output(
            [str(exe), "-m", "pip", "list", "--format=json", "--disable-pip-version-check"],
            text=True,
        )
        for pkg in json.loads(payload):
            add("PyPI", pkg["name"], pkg["version"], folder)
    cargo = tomllib.loads(
        (root / "packaging/windows/launcher/Cargo.lock").read_text(encoding="utf8")
    )
    for pkg in cargo["package"]:
        if pkg.get("source", "").startswith("registry+"):
            add("crates.io", pkg["name"], pkg["version"], "native lock (all targets)")
    web = json.loads((root / "web/package-lock.json").read_text())
    for path, pkg in web["packages"].items():
        if path and "node_modules/" in path:
            add(
                "npm",
                path.rsplit("node_modules/", 1)[1],
                pkg["version"],
                "browser build" if pkg.get("dev") else "browser runtime",
            )
    if arm_zip:
        with ZipFile(arm_zip) as archive:
            cpu_requirements = archive.read("requirements-cpu.txt").decode().splitlines()
    else:
        jetson = json.loads((root / "docs/acceptance/jetson/bundle.json").read_text())
        cpu_requirements = jetson["cpu_environment"]
    for line in cpu_requirements:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        package, version = line.split()[0].split("==", 1)
        add("PyPI", package, version, "Jetson ARM64 CPU bundle")
    for relative, group in (
        ("deploy/native-tensorrt/windows-extra.lock", "Optional native TensorRT registration"),
        ("tools/reefpose_converter/requirements.txt", "Optional native ReefPose-S conversion"),
    ):
        for line in (root / relative).read_text(encoding="utf8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                package, version = line.split()[0].split("==", 1)
                add("PyPI", package, version, group)
    return packages


def main(
    out: Path, interpreters: dict[str, Path] | None = None, arm_zip: Path | None = None
) -> None:
    root = Path(__file__).resolve().parents[1]
    packages = inventory(root, interpreters, arm_zip)
    matches = []
    unknown = []
    keys = sorted(packages)
    for i in range(0, len(keys), 100):
        batch = keys[i : i + 100]
        data = json.dumps(
            {
                "queries": [
                    {"version": v, "package": {"name": n, "ecosystem": e}} for e, n, v in batch
                ]
            }
        ).encode()
        req = urllib.request.Request(
            "https://api.osv.dev/v1/querybatch",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as response:
                results = json.load(response)["results"]
            if len(results) != len(batch):
                raise ValueError("Advisory result count mismatch.")
            for key, r in zip(batch, results, strict=True):
                if r.get("vulns"):
                    matches.append(
                        dict(
                            ecosystem=key[0],
                            name=key[1],
                            version=key[2],
                            groups=sorted(packages[key]),
                            advisories=[v["id"] for v in r["vulns"]],
                        )
                    )
        except (OSError, ValueError) as exc:
            unknown.append(dict(group=i, count=len(batch), error=str(exc)))
    report = dict(
        checked_utc=datetime.now(UTC).isoformat(),
        source="https://api.osv.dev/v1/querybatch",
        build_inputs=len(keys),
        matches=matches,
        unverified_batches=unknown,
        inventory=[
            dict(ecosystem=k[0], name=k[1], version=k[2], groups=sorted(packages[k])) for k in keys
        ],
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(dict(build_inputs=len(keys), matches=matches, unverified_batches=unknown)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu-python", type=Path)
    parser.add_argument("--cuda-python", type=Path)
    parser.add_argument("--converter-python", type=Path)
    parser.add_argument("--arm-zip", type=Path)
    args = parser.parse_args()
    profiles = {
        "CPU freezer": args.cpu_python,
        "CUDA freezer": args.cuda_python,
        "converter freezer": args.converter_python,
    }
    main(args.out, {k: v for k, v in profiles.items() if v} or None, args.arm_zip)
