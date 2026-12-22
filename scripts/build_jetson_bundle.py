"""Build the CPython 3.12 AArch64 offline station bundle from one committed source tree."""

from __future__ import annotations

import argparse
import email
import hashlib
import io
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]


def verify_dependencies(wheels: Path) -> None:
    target = {
        "os_name": "posix",
        "platform_machine": "aarch64",
        "platform_system": "Linux",
        "sys_platform": "linux",
        "platform_python_implementation": "CPython",
        "implementation_name": "cpython",
        "python_version": "3.12",
        "python_full_version": "3.12.3",
    }
    versions = {}
    dependencies: dict[str, list[Requirement]] = {}
    for wheel in wheels.glob("*.whl"):
        name, version, _, _ = parse_wheel_filename(wheel.name)
        versions[name] = version
        with zipfile.ZipFile(wheel) as archive:
            meta_name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            metadata = email.message_from_bytes(archive.read(meta_name))
            dependencies[name] = [Requirement(v) for v in metadata.get_all("Requires-Dist", [])]
    pending = [(name, "") for name in versions] + [("reefvision-edge", "runtime-cpu")]
    visited = set()
    while pending:
        distribution, extra = pending.pop()
        if (distribution, extra) in visited:
            continue
        visited.add((distribution, extra))
        for requirement in dependencies[distribution]:
            if requirement.marker and not requirement.marker.evaluate(target | {"extra": extra}):
                continue
            child = canonicalize_name(requirement.name)
            if child not in versions or versions[child] not in requirement.specifier:
                raise ValueError(f"Bundle does not satisfy {distribution} dependency {requirement}")
            pending.extend((child, requested) for requested in requirement.extras)


def build_probe_model(path: Path) -> None:
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2, 2])
    weights = helper.make_tensor("weights", TensorProto.FLOAT, [1, 1, 3, 3], [1.0] * 9)
    conv = helper.make_node("Conv", ["x", "weights"], ["y"], kernel_shape=[3, 3])
    graph = helper.make_graph([conv], "ReefVision provider preflight", [x], [y], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    path.write_bytes(model.SerializeToString())


def build(wheelhouse: Path, output: Path, ref: str) -> Path:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=ROOT, text=True
    ).strip()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        src = work / "src"
        src.mkdir()
        archive = subprocess.check_output(
            [
                "git",
                "archive",
                "--format=zip",
                commit,
                "--",
                "src",
                "web",
                "deploy/jetson",
                "pyproject.toml",
                "README.md",
                "LICENSE",
                "docs/jetson-deployment.md",
            ],
            cwd=ROOT,
        )
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            z.extractall(src)
        app_version = tomllib.loads((src / "pyproject.toml").read_text(encoding="utf8"))["project"][
            "version"
        ]
        npm = shutil.which("npm.cmd") or shutil.which("npm")
        if not npm:
            raise RuntimeError("npm is required to build the archived dashboard")
        subprocess.run(
            [npm, "ci", "--offline", "--no-fund", "--no-audit"], cwd=src / "web", check=True
        )
        subprocess.run([npm, "run", "build"], cwd=src / "web", check=True)
        stage = work / "bundle"
        wheels = stage / "wheels"
        wheels.mkdir(parents=True)
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheels)],
            cwd=src,
            check=True,
        )
        for wheel in wheelhouse.glob("*.whl"):
            _, _, _, tags = parse_wheel_filename(wheel.name)
            if any(t.platform != "any" and not t.platform.endswith("_aarch64") for t in tags):
                raise ValueError(f"Incompatible wheel {wheel.name}")
            shutil.copy2(wheel, wheels)
        app_wheels = list(wheels.glob(f"reefvision_edge-{app_version}-*.whl"))
        if len(app_wheels) != 1:
            raise ValueError(
                f"Expected a committed ReefVision Edge {app_version} application wheel."
            )
        with zipfile.ZipFile(app_wheels[0]) as app:
            required_assets = {
                "reefvision_edge/jetson_controls.py",
                "reefvision_edge/field_api.py",
                "reefvision_edge/spatial.py",
                "reefvision_edge/acquisition.py",
                "reefvision_edge/station_network.py",
                "reefvision_edge/static/index.html",
            }
            if not required_assets.issubset(app.namelist()):
                raise ValueError(
                    "Application package is missing station modules or dashboard assets."
                )
        requirements = {}
        for wheel in sorted(wheels.glob("*.whl")):
            name, version, _, _ = parse_wheel_filename(wheel.name)
            if name in requirements:
                raise ValueError(f"Duplicate distribution {name}")
            with wheel.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            requirements[name] = f"{name}=={version} --hash=sha256:{digest}"
        required = {
            "onnxruntime",
            "opencv-python-headless",
            "numpy",
            "pip",
            "reefvision-edge",
            "uvicorn",
            "openpyxl",
            "fastapi",
            "pydantic-settings",
        }
        if not required.issubset(requirements):
            raise ValueError("Incomplete runtime wheelhouse.")
        verify_dependencies(wheels)
        for profile, omit in [("cpu", set()), ("bsp", {"onnxruntime", "opencv-python-headless"})]:
            lines = [
                row for name, row in requirements.items() if canonicalize_name(name) not in omit
            ]
            (stage / f"requirements-{profile}.txt").write_text(
                "\n".join(lines) + "\n", newline="\n", encoding="utf8"
            )
        build_probe_model(stage / "provider-check.onnx")
        for filename in (
            "install-user.sh",
            "reefvision-edge.service",
            "field-release.sh",
            "enable-headless.sh",
            "check-platform.py",
            "appliance.example.json",
        ):
            data = (src / "deploy" / "jetson" / filename).read_text(encoding="utf8")
            (stage / filename).write_text(data, encoding="utf8", newline="\n")
        shutil.copy2(src / "docs" / "jetson-deployment.md", stage / "README.md")
        shutil.copy2(src / "LICENSE", stage)
        (stage / "SOURCE-COMMIT").write_text(commit + "\n", newline="\n")
        sums = []
        for file in sorted(stage.rglob("*")):
            if file.is_file():
                with file.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                sums.append(f"{digest}  {file.relative_to(stage).as_posix()}")
        (stage / "SHA256SUMS").write_text("\n".join(sums) + "\n", newline="\n")
        output.mkdir(exist_ok=True, parents=True)
        target = output / f"ReefVision-Edge-v{app_version}-linux-aarch64-cp312-{commit[:12]}.zip"
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED) as z:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(stage))
        with zipfile.ZipFile(target) as z:
            if z.testzip():
                raise ValueError("Bundle CRC check failed.")
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", newline="\n")
        return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheelhouse", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=ROOT / ".artifacts" / "jetson")
    cli.add_argument("--ref", default="HEAD")
    args = cli.parse_args()
    print(build(args.wheelhouse, args.out, args.ref))
