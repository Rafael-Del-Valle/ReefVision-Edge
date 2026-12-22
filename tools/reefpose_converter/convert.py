"""Offline converter for trusted, single-instance native ReefPose-S v1 checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import platform
import re
import tempfile
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from native.model import ReefPoseConfig, ReefPoseS
from native.schema import AnatomySchema

VERSION = "1.0.0"
UPSTREAM = "11e4f8ef1b149894c4e0fc656e3f367e142bc734"
FORMAT = "reefpose-checkpoint-0001"
MAX_BYTES = 256 * 1024 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def probe_geometry(path: Path, size: tuple[int, int]) -> tuple[Any, int]:
    if not path.is_file():
        raise ValueError("Provide a local native-resolution image or finite video sample.")
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    frames = 0
    first = None

    def accept(image: Any) -> None:
        nonlocal frames, first
        height, width = image.shape[:2]
        if (width, height) != size:
            raise ValueError(f"Source is {width}x{height}; expected {size[0]}x{size[1]}.")
        if first is None:
            first = image.copy()
        frames += 1

    if frame is not None:
        accept(frame)
    else:
        cap = cv2.VideoCapture(str(path))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                accept(frame)
        finally:
            cap.release()
    if first is None:
        raise ValueError("Source probe did not decode any frames.")
    return first, frames


def load_weights(path: Path, expected: str, trusted: bool) -> tuple[Mapping[str, Any], str]:
    if not trusted or not re.fullmatch("[a-fA-F0-9]{64}", expected):
        raise ValueError("Confirm the trusted source and provide its expected SHA-256.")
    if torch.__version__.split("+")[0] != "2.15.0" or torch.version.cuda is not None:
        raise ValueError("This release requires the qualified CPU build of PyTorch 2.15.0.")
    if path.suffix.lower() not in (".pt", ".pth"):
        raise ValueError("Choose a native ReefPose .pt or .pth checkpoint.")
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Checkpoint must be at most 256 MiB.")
    actual = digest(data)
    if actual != expected.lower():
        raise ValueError("Checkpoint SHA-256 mismatch.")
    # A recognized, bounded torch.save ZIP is the only accepted serialization.
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError("Expected a native tensor-state ZIP.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = archive.infolist()
        members = [f.filename.partition("/")[2] for f in files]
        allowed = re.compile(
            r"(?:data[.]pkl|byteorder|version|[.]format_version|[.]storage_alignment|[.]data/serialization_id|data/[0-9]+)"
        )
        if (
            not files
            or any(f.compress_type != zipfile.ZIP_STORED or f.flag_bits & 1 for f in files)
            or any(not re.fullmatch(r"[^/\\\\]+", f.filename.partition("/")[0]) for f in files)
            or len(files) > 4096
            or sum(f.file_size for f in files) > MAX_BYTES
            or len({f.filename.partition("/")[0] for f in files}) != 1
            or len(set(members)) != len(members)
            or "data.pkl" not in members
            or "version" not in members
            or any(not allowed.fullmatch(n) for n in members)
        ):
            raise ValueError("Unsupported checkpoint container.")
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError("Expected reefpose-checkpoint-0001.")
    if (payload.get("architecture"), payload.get("architecture_version")) != ("reefpose-s", "1"):
        raise ValueError("Only single-instance ReefPose-S architecture version 1 is supported.")
    return payload, actual


def network(
    payload: Mapping[str, Any], size: tuple[int, int]
) -> tuple[ReefPoseS, AnatomySchema, str]:
    cfg = ReefPoseConfig.from_dict(payload["model_config"])
    if (cfg.input_width, cfg.input_height) != size:
        raise ValueError(
            "Selected source geometry must exactly equal this model's native input dimensions."
        )
    if (
        cfg.input_channels != 3
        or not 32 <= cfg.input_width <= 1024
        or not 32 <= cfg.input_height <= 1024
        or not 4 <= cfg.base_channels <= 64
        or not 4 <= cfg.resolved_fpn_channels <= 256
        or not 1 <= cfg.num_keypoints <= 256
        or cfg.num_keypoints * cfg.input_width * cfg.input_height // 16 > 4_194_304
    ):
        raise ValueError(
            "Model configuration exceeds the converter's supported RGB geometry or tensor bounds."
        )
    anatomy = payload["anatomy_schema"]
    if anatomy.get("schema_version") != "reefpose-anatomy-0002":
        raise ValueError("This release accepts reefpose-anatomy-0002.")
    schema = AnatomySchema.from_dict(anatomy)
    if (
        schema.integrity_hash != anatomy.get("integrity_hash")
        or schema.integrity_hash != payload.get("anatomy_integrity_hash")
        or schema.keypoint_count != cfg.num_keypoints
        or len(schema.skeleton) > 512
    ):
        raise ValueError("Anatomy hash, landmark count or skeleton mismatch.")
    class_name = payload.get("training_config", {}).get("class_label")
    if not isinstance(class_name, str) or not class_name.strip() or len(class_name) > 160:
        raise ValueError("Checkpoint class_label is missing or invalid.")
    model = ReefPoseS(cfg).eval()
    expected = model.state_dict()
    supplied = payload["model_state"]
    if not isinstance(supplied, dict) or set(expected) != set(supplied):
        raise ValueError("Unexpected ReefPose-S state dictionary.")
    for name, reference in expected.items():
        t = supplied[name]
        if (
            not isinstance(t, torch.Tensor)
            or t.layout != torch.strided
            or t.shape != reference.shape
            or t.dtype != reference.dtype
            or (t.is_floating_point() and not torch.isfinite(t).all().item())
        ):
            raise ValueError(f"Invalid checkpoint tensor {name}.")
    model.load_state_dict(supplied, strict=True)
    return model, schema, class_name.strip()


class EdgePose(torch.nn.Module):
    def __init__(self, model: ReefPoseS, threshold: float) -> None:
        super().__init__()
        self.model = model
        self.width = model.config.input_width
        self.height = model.config.input_height
        self.threshold = threshold

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        state = self.model(image)
        peaks, indices = state.heatmaps.sigmoid().flatten(2).max(dim=2)
        visibility = state.visibility_logits.sigmoid()
        confidence = peaks * visibility
        visible = (visibility >= 0.5) & (confidence >= self.threshold)
        x = (indices % (self.width // 4)).float() * 4
        y = torch.div(indices, self.width // 4, rounding_mode="floor").float() * 4
        xx, yy = torch.where(visible, x, 0), torch.where(visible, y, 0)
        corners = torch.stack(
            (
                (torch.where(visible, x, self.width).amin(1) - 1).clamp(min=0),
                (torch.where(visible, y, self.height).amin(1) - 1).clamp(min=0),
                (xx.amax(1) + 1).clamp(max=self.width),
                (yy.amax(1) + 1).clamp(max=self.height),
            ),
            dim=1,
        )
        has_pose = visible.any(dim=1, keepdim=True)
        boxes = torch.where(has_pose, corners, 0).unsqueeze(1)
        scores = torch.where(has_pose, confidence.mean(1, keepdim=True), 0)
        keypoints = torch.stack((xx, yy, torch.where(visible, confidence, 0)), dim=2).unsqueeze(1)
        return boxes, scores, torch.zeros_like(scores, dtype=torch.int64), keypoints


def reference(model: ReefPoseS, image: torch.Tensor, threshold: float) -> list[Any]:
    with torch.inference_mode():
        state = model(image)
        heat = state.heatmaps.sigmoid()[0].numpy()
        vis = state.visibility_logits.sigmoid()[0].numpy()
    n, h, w = heat.shape
    flat = heat.reshape(n, -1)
    peak = flat.max(axis=1)
    y, x = np.divmod(flat.argmax(axis=1), w)
    conf = peak * vis
    keep = (vis >= 0.5) & (conf >= threshold)
    x = x * 4
    y = y * 4
    points = np.stack([np.where(keep, x, 0), np.where(keep, y, 0), np.where(keep, conf, 0)], axis=1)
    bounds = [0, 0, 0, 0]
    if keep.any():
        bounds = [
            max(0, int(x[keep].min()) - 1),
            max(0, int(y[keep].min()) - 1),
            min(w * 4, int(x[keep].max()) + 1),
            min(h * 4, int(y[keep].max()) + 1),
        ]
    return [
        np.asarray([[bounds]]),
        np.asarray([[conf.mean() if keep.any() else 0]]),
        np.asarray([[0]]),
        points[None, None],
    ]


def convert(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError("Choose a new conversion output directory.")
    if not 0 <= args.keypoint_confidence <= 1:
        raise ValueError("Keypoint confidence must be between zero and one.")
    size = (args.source_width, args.source_height)
    payload, sha = load_weights(args.checkpoint, args.sha256, args.trust_checkpoint)
    model, schema, label = network(payload, size)
    probe_sha = file_digest(args.source_probe)
    first, n = probe_geometry(args.source_probe, size)
    if file_digest(args.source_probe) != probe_sha:
        raise ValueError("Source probe changed during geometry verification.")
    sample = (
        torch.from_numpy(np.ascontiguousarray(first[:, :, ::-1].transpose(2, 0, 1)[None])).float()
        / 255
    )
    wrapper = EdgePose(model, args.keypoint_confidence).eval()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work) / "converted"
        stage.mkdir()
        graph = stage / "model.onnx"
        names = ["boxes", "scores", "classes", "keypoints"]
        torch.onnx.export(
            wrapper,
            (sample,),
            str(graph),
            opset_version=17,
            input_names=["images"],
            output_names=names,
            dynamo=False,
            external_data=False,
        )
        onnx.checker.check_model(str(graph))
        session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(71)
        differences = []
        for data in [
            sample,
            torch.zeros_like(sample),
            torch.from_numpy(rng.random(tuple(sample.shape), dtype=np.float32)),
        ]:
            target = reference(model, data, args.keypoint_confidence)
            actual = session.run(names, {"images": data.numpy()})
            for name, wanted, got in zip(names, target, actual, strict=True):
                if (
                    got.shape != wanted.shape
                    or not np.isfinite(got).all()
                    or not np.allclose(got, wanted, atol=1e-4, rtol=1e-5)
                ):
                    raise ValueError(f"Native/ONNX reference check failed for {name}.")
            differences.append(
                max(
                    float(np.abs(wanted - got).max())
                    for wanted, got in zip(target, actual, strict=True)
                )
            )
        slots = {slot.landmark_id: i for i, slot in enumerate(schema.landmarks)}
        indices = [[slots[e.source_id], slots[e.target_id]] for e in schema.skeleton]
        metadata = dict(
            name=f"ReefPose-S {sha[:10]} ({size[0]}x{size[1]})",
            version=VERSION,
            format="reefvision_onnx_v1",
            task="pose",
            input_width=size[0],
            input_height=size[1],
            classes={"0": label},
            confidence_threshold=0.0,
            iou_threshold=0.45,
            preprocessing={"color_order": "rgb", "scale": "0_1", "letterbox": "centered"},
            output={
                "layout": "xyxy_scores_classes",
                "keypoints": [
                    slot.name
                    if schema.expanded_names.count(slot.name) == 1
                    else f"{slot.name} ({slot.landmark_id})"
                    for slot in schema.landmarks
                ],
                "skeleton": indices,
            },
        )
        metadata_path = stage / "metadata.json"
        metadata_path.write_bytes(json_bytes(metadata))
        provenance = dict(
            converter_version=VERSION,
            upstream_source_commit=UPSTREAM,
            time_utc=datetime.now(UTC).isoformat(),
            trusted_checkpoint=True,
            source_filename=args.checkpoint.name,
            source_sha256=sha,
            source_format=FORMAT,
            architecture="reefpose-s",
            architecture_version="1",
            geometry_policy="exact_source_equals_input",
            source_probe=args.source_probe.name,
            source_probe_sha256=probe_sha,
            probe_frames_checked=n,
            source_width=size[0],
            source_height=size[1],
            anatomy=schema.to_dict(),
            class_label=label,
            keypoint_confidence=args.keypoint_confidence,
            checkpoint_epoch=payload.get("epoch"),
            checkpoint_global_step=payload.get("global_step"),
            graph_sha256=file_digest(graph),
            metadata_sha256=file_digest(metadata_path),
            runtime={
                "python": platform.python_version(),
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
            },
            reference_maximum_absolute_errors=differences,
        )
        (stage / "provenance.json").write_bytes(json_bytes(provenance))
        (stage / "SHA256SUMS").write_text(
            "".join(f"{file_digest(p)}  {p.name}\n" for p in sorted(stage.iterdir())),
            encoding="ascii",
            newline="\n",
        )
        if args.output.exists():
            raise ValueError("Conversion output already exists.")
        os.rename(stage, args.output)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--trust-checkpoint", action="store_true")
    c.add_argument("--sha256", required=True)
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--source-width", type=int, required=True)
    c.add_argument("--source-height", type=int, required=True)
    c.add_argument("--source-probe", type=Path, required=True)
    c.add_argument("--keypoint-confidence", type=float, default=0.0)
    c.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-source")
    verify.add_argument("--provenance", type=Path, required=True)
    verify.add_argument("--source-probe", type=Path, required=True)
    args = cli.parse_args()
    try:
        if args.command == "convert":
            convert(args)
            print(f"Verified ONNX, metadata and provenance written to {args.output}")
        else:
            receipt = json.loads(args.provenance.read_text(encoding="utf8"))
            _, count = probe_geometry(
                args.source_probe, (int(receipt["source_width"]), int(receipt["source_height"]))
            )
            print(f"{count} decoded source frame(s) match the required geometry.")
    except (
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        OSError,
        pickle.UnpicklingError,
        zipfile.BadZipFile,
    ) as exc:
        cli.exit(2, f"Conversion check failed: {exc}\n")


if __name__ == "__main__":
    main()
