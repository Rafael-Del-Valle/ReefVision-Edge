"""Optional local importer for trusted, static TensorRT 10 engines. Run with python -m."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from reefvision_edge import __version__
from reefvision_edge.compute import parse_ort_profile, preload_nvidia_runtime
from reefvision_edge.config import Settings
from reefvision_edge.db import Database
from reefvision_edge.domain import ModelMetadata
from reefvision_edge.model_registry import ModelRegistry, canonical_metadata_bytes
from reefvision_edge.station_owner import own_station
from reefvision_edge.task_adapters import input_shape, validate_signature

ADAPTER_VERSION = "1.0"
PROVIDER = "TensorrtExecutionProvider"
MIB = 1024 * 1024


@dataclass(frozen=True)
class Binding:
    name: str
    dtype: str
    shape: list[int]
    is_input: bool

    @property
    def type(self) -> str:
        return {"float32": "tensor(float)", "float16": "tensor(float16)", "int64": "tensor(int64)"}[
            self.dtype
        ]


def inspect_contract(bindings: list[Binding], meta: ModelMetadata) -> int:
    names = [b.name for b in bindings]
    if (
        len(set(names)) != len(names)
        or len(names) > 8
        or any(not n or len(n) > 512 or "\x00" in n for n in names)
    ):
        raise ValueError("The engine must have distinct, named I/O bindings.")
    for b in bindings:
        if (
            not b.shape
            or len(b.shape) > 5
            or any(d <= 0 for d in b.shape)
            or b.dtype not in {"float32", "float16", "int64"}
        ):
            raise ValueError("Only fixed-shape FP32, FP16 or INT64 bindings are supported.")
    inputs, outputs = [b for b in bindings if b.is_input], [b for b in bindings if not b.is_input]
    if (
        len(inputs) != 1
        or inputs[0].shape != input_shape(meta)
        or inputs[0].dtype != meta.input_dtype
    ):
        raise ValueError(
            "Engine input dimensions or dtype differ from the declared model contract."
        )
    if meta.format == "reefvision_onnx_v1":
        validate_signature(meta, outputs)
    elif (
        len(outputs) != 1
        or len(outputs[0].shape) != 3
        or outputs[0].dtype != "float32"
        or outputs[0].shape[:2] != [1, 4 + len(meta.classes)]
    ):
        raise ValueError("Detector output must have fixed shape [1, 4 + classes, candidates].")
    return sum(prod(b.shape) * np.dtype(b.dtype).itemsize for b in bindings)


def validate_budget(required: int, free: int, budget: int) -> None:
    if required <= 0 or required > budget:
        raise ValueError("Engine workspace, bindings and plan exceed the supplied VRAM budget.")
    if free - required < 256 * MIB:
        raise ValueError(
            "Insufficient GPU headroom for the estimated allocation and 256 MiB reserve."
        )


def device() -> dict[str, int]:
    name = "cudart64_13.dll" if os.name == "nt" else "libcudart.so.13"
    cuda = ctypes.CDLL(name)
    index = ctypes.c_int()
    free, total = ctypes.c_size_t(), ctypes.c_size_t()

    def ok(status: int) -> None:
        if status != 0:
            raise ValueError(f"CUDA 13 device query failed with status {status}.")

    ok(cuda.cudaGetDevice(ctypes.byref(index)))
    if index.value != 0:
        raise ValueError("This adapter requires CUDA device 0, the station's TensorRT device.")
    major, minor = ctypes.c_int(), ctypes.c_int()
    ok(cuda.cudaDeviceGetAttribute(ctypes.byref(major), 75, index))
    ok(cuda.cudaDeviceGetAttribute(ctypes.byref(minor), 76, index))
    ok(cuda.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)))
    return {
        "device": index.value,
        "sm": 10 * major.value + minor.value,
        "free_bytes": free.value,
        "total_bytes": total.value,
    }


def inspect_engine(
    plan: bytes, meta: ModelMetadata, budget: int
) -> tuple[list[Binding], dict[str, Any]]:
    try:
        trt = importlib.import_module("tensorrt_bindings")
    except ImportError:
        trt = importlib.import_module("tensorrt")
    if trt.__version__ != "10.16.1.11" or ort.__version__ != "1.32.0":
        raise ValueError("Use TensorRT 10.16.1.11 and ONNX Runtime GPU 1.32.0 for adapter 1.0.")
    if PROVIDER not in ort.get_available_providers():
        raise ValueError("The ONNX Runtime build needs its TensorRT execution provider.")
    gpu = device()
    validate_budget(len(plan), gpu["free_bytes"], budget)
    log = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(log)
    runtime.engine_host_code_allowed = False
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise ValueError("The trusted plan cannot load on this TensorRT version and GPU.")
    if (
        engine.engine_capability != trt.EngineCapability.STANDARD
        or engine.num_optimization_profiles != 1
        or not 2 <= engine.num_io_tensors <= 8
    ):
        raise ValueError(
            "A standard engine with one optimization profile and 2 to 8 bindings is required."
        )
    bindings = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if (
            engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
            or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            or engine.is_shape_inference_io(name)
        ):
            raise ValueError("Only linear device tensors with explicit fixed shapes are supported.")
        bindings.append(
            Binding(
                name,
                np.dtype(trt.nptype(engine.get_tensor_dtype(name))).name,
                list(engine.get_tensor_shape(name)),
                engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT,
            )
        )
    io_bytes = inspect_contract(bindings, meta)
    workspace = int(engine.device_memory_size_v2)
    free_after = device()["free_bytes"]
    observed_delta = max(0, gpu["free_bytes"] - free_after)
    required = workspace + io_bytes + max(len(plan), observed_delta)
    validate_budget(required, gpu["free_bytes"], budget)
    validate_budget(max(1, workspace + io_bytes), free_after, budget)
    return bindings, {
        "tensorrt": trt.__version__,
        "onnxruntime": ort.__version__,
        "gpu_at_import": gpu,
        "execution_workspace_bytes": workspace,
        "binding_bytes": io_bytes,
        "device_free_bytes_after_deserialization": free_after,
        "observed_deserialization_delta_bytes": observed_delta,
        "estimated_required_bytes": required,
        "operator_budget_bytes": budget,
        "engine_host_code_allowed": False,
    }


def wrap(plan: bytes, bindings: list[Binding], sm: int) -> bytes:
    onnx = importlib.import_module("onnx")
    helper = onnx.helper

    def value(b: Binding) -> Any:
        dtype = {
            "float16": onnx.TensorProto.FLOAT16,
            "float32": onnx.TensorProto.FLOAT,
            "int64": onnx.TensorProto.INT64,
        }[b.dtype]
        return helper.make_tensor_value_info(b.name, dtype, b.shape)

    inputs = [value(b) for b in bindings if b.is_input]
    outputs = [value(b) for b in bindings if not b.is_input]
    node = helper.make_node(
        "EPContext",
        [i.name for i in inputs],
        [o.name for o in outputs],
        name="EPContext",
        domain="com.microsoft",
        embed_mode=1,
        main_context=1,
        source=PROVIDER,
        hardware_architecture=str(sm),
        ep_cache_context=plan,
    )
    model = helper.make_model(
        helper.make_graph([node], "EdgeNativeTensorRT", inputs, outputs),
        ir_version=10,
        producer_name="ReefVision Edge native TensorRT 1.0",
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
    )
    return bytes(model.SerializeToString())


def validate_context(graph: bytes, meta: ModelMetadata) -> dict[str, int]:
    with tempfile.TemporaryDirectory(prefix="reefvision-engine-") as tmp:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tmp) / "validation")
        session = ort.InferenceSession(graph, sess_options=options, providers=[PROVIDER])
        session.disable_fallback()
        if session.get_providers()[0] != PROVIDER:
            raise ValueError("The native engine requires TensorRT as its active provider.")
        ModelRegistry._validate_session(session, meta)
        sample = np.ones(input_shape(meta), dtype=meta.input_dtype)
        values = session.run(None, {session.get_inputs()[0].name: sample})
        if any(not np.isfinite(value).all() for value in values):
            raise ValueError("Native engine produced non-finite values on its validation input.")
        profile = parse_ort_profile(Path(session.end_profiling()))
        if set(profile.provider_counts) != {PROVIDER} or not profile.provider_counts[PROVIDER]:
            raise ValueError(
                "Dry inference did not execute the native engine exclusively on TensorRT."
            )
        return profile.provider_counts


def publish(
    db: Database,
    models: Path,
    plan: bytes,
    wrapper: bytes,
    meta: ModelMetadata,
    audit: dict[str, Any],
) -> str:
    identifier = str(uuid.uuid4())
    target = models / identifier
    stage = models / ("." + identifier + ".tmp")
    stage.mkdir(parents=True)
    metadata = canonical_metadata_bytes(meta)
    renamed = False
    try:
        for name, value in {
            "source.engine": plan,
            "model.onnx": wrapper,
            "metadata.json": metadata,
            "engine-provenance.json": json.dumps(audit, indent=2).encode("utf-8"),
        }.items():
            ModelRegistry._durable_write(stage / name, value)
        with db.connect() as cx:
            cx.execute("BEGIN IMMEDIATE")
            stage.rename(target)
            renamed = True
            cx.execute(
                """INSERT INTO models (id,name,path,model_sha256,metadata_sha256,metadata_json,
                   provider,created_at) VALUES(?,?,?,?,?,?,?,
                   strftime('%Y-%m-%dT%H:%M:%fZ','now'))""",
                (
                    identifier,
                    meta.name,
                    str(target / "model.onnx"),
                    hashlib.sha256(wrapper).hexdigest(),
                    hashlib.sha256(metadata).hexdigest(),
                    metadata.decode(),
                    PROVIDER,
                ),
            )
        return identifier
    except BaseException:
        shutil.rmtree(target if renamed else stage)
        raise


def bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError(f"Input must be nonempty and at most {limit} bytes.")
    return data


def register(
    *,
    data_dir: Path,
    engine_path: Path,
    metadata_path: Path,
    expected_sha256: str,
    trusted: bool,
    budget_mib: int,
) -> dict[str, Any]:
    if not trusted:
        raise ValueError(
            "Explicit local trust approval is required before loading a native engine."
        )
    if not re.fullmatch("[0-9a-fA-F]{64}", expected_sha256) or budget_mib < 1:
        raise ValueError("Provide the expected SHA-256 and a positive VRAM budget in MiB.")
    if __version__ not in {
        "0.2.0",
        "0.3.0",
        "1.0.0",
        "1.0.1",
        "1.1.0",
        "1.1.1",
        "1.1.2",
        "1.1.3",
        "1.1.4",
        "1.1.5",
        "1.1.6",
        "1.1.7",
        "1.1.8",
    }:
        raise ValueError(
            "Adapter 1.0 needs Edge 0.2.0, 0.3.0, 1.0.0, 1.0.1, 1.1.0, 1.1.1, 1.1.2, 1.1.3, "
            "1.1.4, 1.1.5, 1.1.6, 1.1.7 or 1.1.8 libraries."
        )
    if engine_path.suffix.lower() not in {".plan", ".engine"}:
        raise ValueError("Select a native .engine or .plan file.")
    with own_station(data_dir.resolve()):
        cfg = Settings(data_dir=data_dir.resolve())
        if not cfg.database_path.is_file():
            raise ValueError("Select an initialized station data directory.")
        plan = bounded(engine_path, cfg.max_model_upload_bytes)
        digest = hashlib.sha256(plan).hexdigest()
        if digest != expected_sha256.lower():
            raise ValueError("Engine SHA-256 differs from the operator-approved digest.")
        raw_metadata = bounded(metadata_path, cfg.max_model_config_bytes)
        meta = ModelMetadata.model_validate_json(raw_metadata)
        if meta.conversion is not None:
            raise ValueError("Use original engine metadata without PyTorch conversion provenance.")
        preload_nvidia_runtime()
        bindings, audit = inspect_engine(plan, meta, budget_mib * MIB)
        graph = wrap(plan, bindings, audit["gpu_at_import"]["sm"])
        if len(graph) > cfg.max_model_upload_bytes:
            raise ValueError("Generated EPContext exceeds the configured station model size limit.")
        counts = validate_context(graph, meta)
        audit.update(
            schema="reefvision-edge-native-tensorrt/1",
            adapter_version=ADAPTER_VERSION,
            edge_version=__version__,
            engine_sha256=digest,
            graph_sha256=hashlib.sha256(graph).hexdigest(),
            input_metadata_sha256=hashlib.sha256(raw_metadata).hexdigest(),
            canonical_metadata_sha256=hashlib.sha256(canonical_metadata_bytes(meta)).hexdigest(),
            registered_utc=datetime.now(UTC).isoformat(),
            bindings=[asdict(b) for b in bindings],
            validation_provider_counts=counts,
        )
        model_id = publish(Database(cfg.database_path), cfg.models_dir, plan, graph, meta, audit)
        return {"model_id": model_id, "provenance": audit}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--vram-budget-mib", required=True, type=int)
    parser.add_argument("--trust-engine", action="store_true")
    parser.add_argument(
        "--dll-dir",
        action="append",
        type=Path,
        default=[],
        help="Private Windows runtime DLL directory. Repeat for additional directories.",
    )
    args = parser.parse_args()
    try:
        with ExitStack() as stack:
            if args.dll_dir:
                if sys.platform != "win32":
                    raise ValueError("On Linux set the child process library path before launch.")
                dirs = [str(path.resolve(strict=True)) for path in args.dll_dir]
                for directory in dirs:
                    stack.enter_context(os.add_dll_directory(directory))
                os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])
            result = register(
                data_dir=args.data_dir,
                engine_path=args.engine,
                metadata_path=args.metadata,
                expected_sha256=args.sha256,
                trusted=args.trust_engine,
                budget_mib=args.vram_budget_mib,
            )
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Native engine registration failed: {exc}\n")


if __name__ == "__main__":
    main()
