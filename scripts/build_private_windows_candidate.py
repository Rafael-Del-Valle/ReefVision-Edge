"""Private manufacture driver using a literal git archive and the offline dependency inputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

from relink_private_windows_candidate import checked, verify_tree

root = Path.cwd().resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pin")
parser.add_argument(
    "--cache", required=True, type=Path, help="Prior offline converter and prerequisite directory"
)
parser.add_argument(
    "--previous", required=True, type=Path, help="Verified previous Windows candidate directory"
)
parser.add_argument(
    "--converter-build",
    type=Path,
    help="Independent verified converter build used by the prior station",
)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument(
    "--build-python", required=True, type=Path, help="Separate writable freeze environment"
)
parser.add_argument(
    "--cpu-python", required=True, type=Path, help="Separate CPU-only freeze environment"
)
parser.add_argument(
    "--cargo-target", type=Path, help="Writable local directory for the offline Cargo build"
)
args = parser.parse_args()
workspace = args.cache.resolve()
args.output.mkdir(parents=True, exist_ok=True)
pin = subprocess.check_output(["git", "rev-parse", args.pin + "^{commit}"], text=True).strip()
stage = args.output.resolve() / ("candidate-" + pin[:12])
stage.mkdir(exist_ok=False)


def run(cmd, cwd=root, env=None):
    print("$", Path(str(cmd[0])).name, " ".join(str(x) for x in cmd[1:]), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


source = stage / "source"
source.mkdir()
archive = stage / "source.zip"
run(
    [
        "git",
        "archive",
        "--format=zip",
        "-o",
        archive,
        pin,
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "pyproject.toml",
        "src",
        "packaging",
        "web",
        "scripts",
    ]
)
with zipfile.ZipFile(archive) as z:
    z.extractall(source)
# Reuse the frozen converter only if its worker, lock and packaging inputs match.
converter_inputs = [
    "src/reefvision_edge/converter_worker.py",
    "packaging/windows/model-converter.lock",
    "packaging/windows/reefvision-edge-model-converter.spec",
    "packaging/windows/model-converter-licenses.json",
]
previous = json.loads((args.previous / "build-provenance.json").read_bytes())
independent = args.converter_build.resolve() if args.converter_build else None
converter_record = None
converter_pin = "b887eef"
if independent:
    provenance = checked(
        independent / "build-provenance.json", previous["converter_provenance_sha256"]
    )
    converter_record = json.loads(provenance.read_bytes())
    converter_pin = previous["converter_source_commit"]
    if converter_record["source_commit"] != converter_pin:
        raise ValueError("Converter source does not match the qualified predecessor")
    shutil.copy2(provenance, stage / "converter-provenance.json")
for f in converter_inputs:
    committed = subprocess.check_output(["git", "show", converter_pin + ":" + f])
    assert committed.replace(b"\r\n", b"\n") == (source / f).read_bytes().replace(b"\r\n", b"\n"), (
        f"Rebuild converter for changed input {f}"
    )
run(["npm.cmd", "ci", "--offline", "--no-fund", "--no-audit"], source / "web")
run(["npm.cmd", "run", "build"], source / "web")
version = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf8"))["project"][
    "version"
]
app_python = Path(sys.executable)
build_python = args.build_python.resolve()
run(
    [
        app_python,
        "-m",
        "pip",
        "wheel",
        "--no-index",
        "--no-deps",
        "--no-build-isolation",
        "-w",
        stage,
        source,
    ],
    stage,
)
wheel = next(stage.glob("*.whl"))


def freeze_profile(profile, python, dist, work):
    run([python, "-m", "pip", "install", "--no-index", "--no-deps", "--force-reinstall", wheel])
    env = os.environ.copy()
    env.update(REEFVISION_EDGE_BUILD_COMMIT=pin, REEFVISION_EDGE_RUNTIME_PROFILE=profile)
    run(
        [
            python,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--distpath",
            dist,
            "--workpath",
            work,
            source / "packaging/windows/reefvision-edge-backend.spec",
        ],
        source,
        env,
    )
    executable = dist / "reefvision-edge-backend/reefvision-edge-backend.exe"
    details = json.loads(subprocess.check_output([executable, "--runtime-diagnostics"], text=True))
    providers = details["available_providers"]
    if (
        details["build_commit"] != pin
        or details["runtime_profile"] != profile
        or "CPUExecutionProvider" not in providers
        or ("CUDAExecutionProvider" in providers) != (profile == "cuda")
    ):
        raise RuntimeError(f"Incorrect {profile} runtime identity: {details}")
    return executable, details


backend, runtime = freeze_profile("cuda", build_python, stage / "backend", stage / "freeze")
cpu_backend, cpu_runtime = freeze_profile(
    "cpu", args.cpu_python.resolve(), stage / "cpu", stage / "cpu-freeze"
)

relative = Path("packaging/windows/launcher/target/release/reefvision-edge-launcher.exe")
native = source / relative
cargo_target = (args.cargo_target or stage / "cargo").resolve()
cargo_env = dict(os.environ, CARGO_TARGET_DIR=str(cargo_target), CARGO_NET_OFFLINE="true")

cache = os.environ.get("CARGO_HOME")
if not cache or os.environ.get("CARGO_ENCODED_RUSTFLAGS"):
    raise RuntimeError("Choose a neutral CARGO_HOME and clear encoded flags before building.")
maps = [(source, "/src"), (cargo_target, "/out"), (Path(cache).resolve(), "/cargo")]
flags = [os.environ.get("RUSTFLAGS", ""), "-C", "link-arg=/PDBALTPATH:%_PDB%"]
for directory, label in maps:
    if "users" in (p.lower() for p in directory.parts) or any(c.isspace() for c in str(directory)):
        raise RuntimeError("Use short neutral build paths outside account directories.")
    flags.extend("--remap-path-prefix=" + path + "=" + label for path in (str(directory),directory.as_posix()))
cargo_env["RUSTFLAGS"] = " ".join(flags).strip()

run(
    [
        "cargo",
        "build",
        "--features",
        "tauri/custom-protocol",
        "--release",
        "--locked",
        "--offline",
        "--manifest-path",
        source / "packaging/windows/launcher/Cargo.toml",
    ],
    source,
    cargo_env,
)
native.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(cargo_target / "release/reefvision-edge-launcher.exe", native)
assert (
    runtime["build_commit"] == pin
    and runtime["mqtt_callback_api"] == "VERSION2"
    and runtime["openpyxl_version"]
    and runtime["openssl_version"]
)
freeze = subprocess.check_output([build_python, "-m", "pip", "freeze", "--all"], text=True)
(stage / "backend-versions.txt").write_text(freeze)
converter = (independent or workspace) / "converter"
file_manifest = stage / "converter-sha256.txt"
if independent:
    tree = checked(
        independent / "converter-tree.sha256", previous["converter_tree_manifest_sha256"]
    )
    if len(verify_tree(converter, tree)) != converter_record["converter_file_count"]:
        raise ValueError("Converter inventory size differs from its build")
    checked(
        converter / "reefvision-edge-model-converter/reefvision-edge-model-converter.exe",
        previous["converter_sha256"],
    )
    shutil.copy2(tree, file_manifest)
else:
    with file_manifest.open("w", encoding="utf-8") as out:
        for file in sorted(converter.rglob("*")):
            if file.is_file():
                out.write(digest(file) + "  " + file.relative_to(converter).as_posix() + "\n")
if digest(file_manifest) != previous["converter_tree_manifest_sha256"]:
    raise RuntimeError("Frozen converter tree differs from the qualified predecessor")
runtime_input = workspace / "v01-components/Binary/MicrosoftEdgeWebView2RuntimeInstaller.exe"
run(
    [
        "pwsh",
        "-NoProfile",
        "-File",
        source / "scripts/link_windows_msi.ps1",
        "-Backend",
        stage / "backend",
        "-Converter",
        converter,
        "-WebView2Installer",
        runtime_input,
        "-Output",
        stage,
    ]
)
msi = stage / f"ReefVision-Edge-{version}-windows-x64.msi"
record = {
    "source_commit": pin,
    "source_archive_sha256": digest(archive),
    "application_wheel_sha256": digest(wheel),
    "build_runtime": runtime,
    "msi": msi.name,
    "msi_bytes": msi.stat().st_size,
    "msi_sha256": digest(msi),
    "launcher_sha256": digest(native),
    "backend_sha256": digest(backend),
    "webview2_prerequisite_sha256": digest(runtime_input),
    "converter_inputs": {f: digest(source / f) for f in converter_inputs},
    "converter_tree_manifest_sha256": digest(file_manifest),
    "backend_versions_sha256": digest(stage / "backend-versions.txt"),
    "converter_sha256": digest(
        converter / "reefvision-edge-model-converter/reefvision-edge-model-converter.exe"
    ),
    "msi_signature": "unsigned private candidate",
}
if independent:
    record.update(
        converter_source_commit=converter_pin,
        converter_provenance_sha256=previous["converter_provenance_sha256"],
    )
record["version"] = version
record["windows_profiles"] = {}
for profile, exe, diagnostics in (("cpu", cpu_backend, cpu_runtime), ("cuda", backend, runtime)):
    portable = stage / f"ReefVision-Edge-{version}-windows-x64-{profile}.zip"
    files = [
        (f, "backend/reefvision-edge-backend/" + f.relative_to(exe.parent).as_posix())
        for f in exe.parent.rglob("*")
        if f.is_file()
    ]
    files.extend(
        (f, "converter/" + f.relative_to(converter).as_posix())
        for f in converter.rglob("*")
        if f.is_file()
    )
    with zipfile.ZipFile(
        portable, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as output:
        for f, name in sorted(files, key=lambda item: item[1]):
            output.write(f, name)
        output.writestr("runtime-profile.json", json.dumps(diagnostics, indent=2) + "\n")
        output.writestr(
            "README.txt",
            f"ReefVision-Edge {version} Windows x64 ({profile})\n"
            f"Application commit {pin}\n\n"
            "Extract the entire archive to a fresh folder. In PowerShell there, run:\n"
            ".\\backend\\reefvision-edge-backend\\reefvision-edge-backend.exe "
            "--host 127.0.0.1 --port 8765\n"
            "Open http://127.0.0.1:8765/ in a browser. Control+C stops the service.\n"
            "Use --data-dir with a dedicated folder for each concurrently active station.\n"
            "The archive includes the offline model converter. "
            "Run --runtime-diagnostics to inspect providers.\n"
            "The CUDA profile requires a compatible local NVIDIA driver.\n",
        )
    with zipfile.ZipFile(portable) as packed:
        if packed.testzip() is not None:
            raise RuntimeError(f"Archive CRC mismatch in {portable}")
    checksum = digest(portable)
    portable.with_suffix(".zip.sha256").write_text(
        f"{checksum}  {portable.name}\n", encoding="ascii"
    )
    record["windows_profiles"][profile] = {
        "archive": portable.name,
        "sha256": checksum,
        "bytes": portable.stat().st_size,
        "backend_sha256": digest(exe),
        "runtime": diagnostics,
        "files": len(files) + 2,
    }
(stage / "build-provenance.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
