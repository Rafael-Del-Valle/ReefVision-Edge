"""Collect local board, camera and provider evidence without changing the board."""

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path


def read(path):
    try:
        return Path(path).read_bytes().replace(b"\x00", b"").decode().strip()
    except (OSError, UnicodeError):
        return None


def inference_probe(ort, fixture, provider):
    """Run a known convolution and verify the provider in ORT's operator trace."""
    import numpy as np

    with tempfile.TemporaryDirectory() as work:
        opts = ort.SessionOptions()
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(work) / "provider")
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(fixture), sess_options=opts, providers=[provider])
        values = session.run(None, {"x": np.ones((1, 1, 4, 4), np.float32)})[0].ravel().tolist()
        trace_file = Path(session.end_profiling())
        events = json.loads(trace_file.read_bytes())
        count = sum(
            event.get("args", {}).get("provider") == provider and event.get("cat") == "Node"
            for event in events
        )
        if values != [9.0] * 4 or not count:
            raise ValueError(f"Known convolution did not execute correctly on {provider}.")
        return {"provider": provider, "nodes": count, "values": values}


def board_evidence(root=Path("/")):
    """Read installed package versions and available thermal zones without board writes."""
    packages = {}
    status = read(root / "var/lib/dpkg/status") or ""
    for block in status.replace("\r\n", "\n").split("\n\n"):
        fields = dict(
            line.split(": ", 1)
            for line in block.splitlines()
            if ": " in line and not line.startswith(" ")
        )
        name = fields.get("Package", "")
        if fields.get("Status") == "install ok installed" and name.startswith(
            ("nvidia-jetpack", "nvidia-l4t-core", "cuda-cudart", "libnvinfer", "libcudnn")
        ):
            packages[name] = fields.get("Version")
    thermal = {}
    for zone in sorted((root / "sys/class/thermal").glob("thermal_zone*")):
        value = read(zone / "temp")
        if value and value.lstrip("-").isdigit():
            thermal[zone.name + ":" + (read(zone / "type") or "unknown")] = int(value) / 1000
    return {"packages": packages, "thermal_c": thermal}


def inspect(profile, fixture):
    board = read("/proc/device-tree/model")
    l4t = read("/etc/nv_tegra_release")
    libc, libc_version = platform.libc_ver()
    result = {
        "profile": profile,
        "system": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "libc": [libc, libc_version],
        "board": board,
        "jetson_linux": l4t,
        **board_evidence(),
        "video_nodes": sorted(str(x) for x in Path("/dev").glob("video*")),
        "failures": [],
    }
    problems = result["failures"]
    if result["system"] != "Linux" or result["arch"] not in {"aarch64", "arm64"}:
        problems.append("This field bundle requires Linux AArch64.")
    if (
        sys.version_info[:2] != (3, 12)
        or libc != "glibc"
        or tuple(int(i) for i in libc_version.split(".")[:2]) < (2, 28)
    ):
        problems.append("The bundled wheels require CPython 3.12 and glibc 2.28 or newer.")
    if profile == "bsp" and (not board or "jetson" not in board.lower() or not l4t):
        problems.append(
            "BSP verification requires the on-board Jetson model and L4T release record."
        )
    try:
        import cv2
        import onnxruntime as ort

        result.update(
            opencv=cv2.__version__,
            onnxruntime=ort.__version__,
            providers=ort.get_available_providers(),
        )
        result["camera_backends"] = {
            line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
            for line in cv2.getBuildInformation().splitlines()
            if line.strip().startswith(("GStreamer:", "FFMPEG:", "v4l/v4l2:"))
        }
        candidates = (
            ("CPUExecutionProvider",)
            if profile == "cpu"
            else ("CUDAExecutionProvider", "TensorrtExecutionProvider")
        )
        provider = next((name for name in candidates if name in result["providers"]), None)
        if not provider:
            raise ValueError(f"Missing an installed {profile} execution provider.")
        result["inference"] = inference_probe(ort, fixture, provider)
    except Exception as exc:
        problems.append(f"Runtime preflight: {exc}")
    result["passed"] = not problems
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cpu", "bsp"))
    parser.add_argument(
        "--fixture", type=Path, default=Path(__file__).with_name("provider-check.onnx")
    )
    args = parser.parse_args()
    outcome = inspect(args.profile, args.fixture)
    print(json.dumps(outcome, indent=2))
    raise SystemExit(0 if outcome["passed"] else 1)
