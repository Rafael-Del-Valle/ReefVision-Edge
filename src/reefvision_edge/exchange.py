"""Versioned local model deployments. Verification happens before model registration."""

from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
import zlib
from collections.abc import Mapping
from typing import Any, BinaryIO

from .domain import ModelMetadata, RegisteredModel
from .model_registry import ModelRegistry


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Duplicate JSON key: {key}")
        values[key] = value
    return values


def read_metadata(data: bytes) -> dict[str, Any]:
    def invalid_number(value: str) -> Any:
        raise ValueError(f"Invalid JSON number: {value}")

    try:
        result = json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=invalid_number
        )
        json.dumps(result, allow_nan=False, ensure_ascii=False).encode()
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Expected a bounded UTF-8 JSON object.") from exc
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    classes = result.get("classes")
    if isinstance(classes, dict) and set(classes) != {str(i) for i in range(len(classes))}:
        raise ValueError("Class IDs must be contiguous canonical integers starting at zero.")
    return result


def verify_settings(envelope: Mapping[str, Any], model: ModelMetadata) -> None:
    policy = envelope.get("metadata")
    if not isinstance(policy, dict) or policy.get("runtime_format") != "onnx":
        raise ValueError("Only ONNX deployment packages are supported.")
    pose = model.format == "reefpose_s_v1"
    if policy.get("coordinates") != ("source-pixel-xy" if pose else "source-pixel-xyxy"):
        raise ValueError("Unsupported deployment coordinate convention.")
    if not isinstance(policy.get("architecture"), str) or not policy["architecture"].strip():
        raise ValueError("The deployment must identify the model architecture.")
    for field in ("evaluation_provenance", "runtime_requirements", "license"):
        if field not in policy:
            raise ValueError(f"The deployment must record {field}.")
    if envelope.get("version") != model.version:
        raise ValueError("The model and deployment versions differ.")
    tiling = policy.get("tiling")
    if (
        not isinstance(tiling, dict)
        or not isinstance(tiling.get("profile"), str)
        or tiling.get("profile")
        not in {
            "full_frame",
            "thesis_tiling",
            "custom_tiling",
        }
    ):
        raise ValueError("Unknown deployment tiling profile.")
    if tiling["profile"] != "full_frame":
        if model.format != "ultralytics_yolo_detect_v1":
            raise ValueError("This model adapter does not support tiled inference.")
        if tiling["profile"] == "thesis_tiling" and (
            tiling.get("tile_width"),
            tiling.get("tile_height"),
            tiling.get("overlap"),
        ) != (1920, 1344, 0.4):
            raise ValueError("The thesis profile requires 1920 by 1344 tiles with 40% overlap.")
        if not all(
            type(tiling.get(k)) is int and 32 <= tiling[k] <= 8192
            for k in ("tile_width", "tile_height")
        ):
            raise ValueError("Invalid deployment tile dimensions.")
        overlap = tiling.get("overlap")
        if (
            isinstance(overlap, bool)
            or not isinstance(overlap, (float, int))
            or not 0 <= overlap <= 0.9
        ):
            raise ValueError("Invalid deployment tile overlap.")
    merge = policy.get("merge")
    if pose:
        if policy["architecture"] != "reefpose_s_v1" or merge != {"method": "none"}:
            raise ValueError("ReefPose-S requires its native architecture and no NMS.")
        return
    if not isinstance(merge, dict) or merge.get("method") != "class_aware_nms":
        raise ValueError("Unsupported duplicate-merge method.")
    threshold = merge.get("iou_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (float, int))
        or not math.isclose(threshold, model.iou_threshold, abs_tol=1e-9)
    ):
        raise ValueError("The model and deployment IoU thresholds differ.")


def import_deployment(
    registry: ModelRegistry, stream: BinaryIO, metadata_limit: int
) -> RegisteredModel:
    model_limit = registry.max_model_bytes
    stream.seek(0, 2)
    if stream.tell() > model_limit + 2 * metadata_limit + 65536:
        raise ValueError("Deployment archive exceeds the station size limit.")
    stream.seek(0)
    limits = {
        "model.onnx": model_limit,
        "metadata.json": metadata_limit,
        "exchange.json": metadata_limit,
    }
    try:
        with zipfile.ZipFile(stream) as archive:
            entries = archive.infolist()
            if len(entries) != len(limits) or {v.filename for v in entries} != set(limits):
                raise ValueError(
                    "A deployment requires exactly exchange.json, model.onnx and metadata.json."
                )
            for entry in entries:
                if (
                    entry.orig_filename != entry.filename
                    or entry.file_size > limits[entry.filename]
                    or entry.flag_bits & 1
                    or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or (entry.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError("Unsupported or oversized deployment member.")
            envelope = read_metadata(archive.read("exchange.json"))
            if envelope.get("schema") != "reefvision-exchange/1" or envelope.get("kind") != "model":
                raise ValueError("Expected a ReefVision model deployment version 1.")
            if not isinstance(envelope.get("id"), str) or not 1 <= len(envelope["id"]) <= 256:
                raise ValueError("The deployment requires an identifying string.")
            inventory = envelope.get("files")
            if (
                not isinstance(inventory, list)
                or len(inventory) != 2
                or not all(
                    isinstance(v, dict) and isinstance(v.get("path"), str) for v in inventory
                )
                or {v["path"] for v in inventory} != {"model.onnx", "metadata.json"}
            ):
                raise ValueError("Invalid deployment file inventory.")
            envelope["files"] = sorted(inventory, key=lambda item: item["path"])
            members = {}
            for item in inventory:
                path = item["path"]
                data = archive.read(path)
                if (
                    type(item.get("bytes")) is not int
                    or len(data) != item["bytes"]
                    or hashlib.sha256(data).hexdigest() != item.get("sha256")
                ):
                    raise ValueError(f"Invalid byte count or checksum for {path}.")
                members[path] = data
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error) as exc:
        raise ValueError("The deployment ZIP is unreadable or incomplete.") from exc
    metadata = read_metadata(members["metadata.json"])
    model = ModelMetadata.model_validate(metadata)
    verify_settings(envelope, model)
    policy = envelope["metadata"]
    if (
        "model_sha256" in policy
        and policy["model_sha256"] != hashlib.sha256(members["model.onnx"]).hexdigest()
    ):
        raise ValueError("Deployment model SHA-256 differs from its verified file inventory.")
    if (
        model.conversion
        and model.conversion.derived_sha256 != hashlib.sha256(members["model.onnx"]).hexdigest()
    ):
        raise ValueError("The conversion provenance does not match the supplied graph.")
    previous = registry.existing_deployment(envelope)
    if previous is not None:
        return previous
    return registry.register(
        io.BytesIO(members["model.onnx"]),
        "model.onnx",
        metadata,
        deployment=envelope,
        original_sidecar=members["metadata.json"],
    )
