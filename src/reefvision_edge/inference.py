from __future__ import annotations

import hashlib
import tempfile
import time
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from reefvision_edge.batching import TensorBatcher
from reefvision_edge.compute import (
    ComputeChoice,
    ComputeDeviceError,
    ComputeResolution,
    OperatorProfile,
    cpu_fallback,
    parse_ort_profile,
    resolve_compute,
)
from reefvision_edge.domain import (
    Detection,
    InferenceProfile,
    InferenceResult,
    RegisteredModel,
    TaskOutput,
)
from reefvision_edge.geometry import letterbox, restore_box
from reefvision_edge.reefpose import prepare_pose
from reefvision_edge.task_adapters import decode_task
from reefvision_edge.tiling import run_tiled_inference


class _AssignedSubgraph(Protocol):
    ep_name: str

    def get_nodes(self) -> list[object]: ...


class _AssignmentSession(Protocol):
    def get_provider_graph_assignment_info(self) -> list[_AssignedSubgraph]: ...

    def get_providers(self) -> list[str]: ...


def provider_assignment_summary(session: _AssignmentSession) -> str:
    try:
        assignments = session.get_provider_graph_assignment_info()
    except (AttributeError, RuntimeError):
        providers = session.get_providers()
        return (
            f"assignment unavailable; configured {' -> '.join(providers)}"
            if providers
            else "assignment unavailable"
        )
    counts: Counter[str] = Counter()
    for subgraph in assignments:
        counts[subgraph.ep_name] += len(subgraph.get_nodes())
    if not counts:
        providers = session.get_providers()
        return providers[0] if providers else "no executable graph nodes"
    ordered = [provider for provider in session.get_providers() if counts[provider]]
    ordered.extend(provider for provider in counts if provider not in ordered)
    accelerated = any(provider != "CPUExecutionProvider" for provider in ordered)
    parts = []
    for provider in ordered:
        fallback = " fallback" if provider == "CPUExecutionProvider" and accelerated else ""
        parts.append(f"{provider}{fallback} ({counts[provider]} nodes)")
    return " -> ".join(parts)


def _iou(
    first: tuple[float, float, float, float], second: tuple[float, float, float, float]
) -> float:
    x_min = max(first[0], second[0])
    y_min = max(first[1], second[1])
    x_max = min(first[2], second[2])
    y_max = min(first[3], second[3])
    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def non_maximum_suppression(detections: list[Detection], threshold: float) -> tuple[Detection, ...]:
    ordered = sorted(detections, key=lambda item: item.score, reverse=True)
    kept: list[Detection] = []
    while ordered:
        selected = ordered.pop(0)
        kept.append(selected)
        ordered = [
            candidate
            for candidate in ordered
            if candidate.class_id != selected.class_id
            or _iou(candidate.box, selected.box) <= threshold
        ]
    return tuple(kept)


def _session_options(enable_profiling: bool) -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.enable_profiling = enable_profiling
    if enable_profiling:
        options.profile_file_prefix = str(Path(tempfile.gettempdir()) / "reefvision-ort")
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    if hasattr(ort.InferenceSession, "get_provider_graph_assignment_info"):
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    return options


def verified_graph(model: RegisteredModel) -> bytes:
    data = model.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != model.model_sha256:
        raise ValueError("Registered ONNX file failed SHA-256 integrity verification.")
    return data


class YoloOnnxDetector:
    def __init__(
        self,
        model: RegisteredModel,
        compute_choice: ComputeChoice | str = ComputeChoice.AUTO,
        enable_profiling: bool = False,
    ) -> None:
        self.model = model
        self.batcher: TensorBatcher | None = None
        self.batched_calls = 0
        self.shared_template: YoloOnnxDetector | None = None
        self.window: deque[NDArray[np.float32]] = deque(
            maxlen=(
                model.metadata.output.window_frames
                if isinstance(model.metadata.output, TaskOutput)
                else 1
            )
        )
        graph = verified_graph(model)
        self.tile_settings = (1920, 1344, 0.4)
        self.tile_overlap_y: float | None = None
        self.compute = resolve_compute(compute_choice)
        self._requested_profiling = enable_profiling
        self._validation_error: str | None = None
        self._cuda_validation_pending = self.compute.active_provider in {
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
        }
        options = _session_options(enable_profiling or self._cuda_validation_pending)
        # CUDA otherwise permits TF32 for float32 graph operations. Preserve
        # full precision for instance scores, box crops and mask reconstruction.
        provider_options = None
        if (
            model.metadata.task == "instance_segmentation"
            and model.metadata.input_dtype == "float32"
            and "CUDAExecutionProvider" in self.compute.providers
        ):
            provider_options = [
                {"use_tf32": "0"} if provider == "CUDAExecutionProvider" else {}
                for provider in self.compute.providers
            ]
        try:
            self.session = ort.InferenceSession(
                graph,
                sess_options=options,
                providers=list(self.compute.providers),
                provider_options=provider_options,
            )
        except Exception as exc:
            if self.compute.requested is not ComputeChoice.AUTO:
                raise ComputeDeviceError(
                    f"{self.compute.requested.value} inference could not initialize: {exc}"
                ) from exc
            self.compute = cpu_fallback(self.compute.requested, str(exc))
            try:
                self.session = ort.InferenceSession(
                    graph,
                    sess_options=_session_options(enable_profiling),
                    providers=list(self.compute.providers),
                )
                self._cuda_validation_pending = False
            except Exception as cpu_exc:
                raise ComputeDeviceError(
                    f"CPU fallback could not initialize ONNX Runtime: {cpu_exc}"
                ) from cpu_exc
        self.input_name = self.session.get_inputs()[0].name
        self.provider = provider_assignment_summary(self.session)
        self.profile_path: Path | None = None
        self.profile: OperatorProfile | None = None
        self.inference_profile = InferenceProfile.FULL_FRAME

    def _fall_back_to_cpu_after_validation(self, reason: str) -> None:
        if self.profile_path is not None:
            self.profile_path.unlink(missing_ok=True)
        self.compute = cpu_fallback(self.compute.requested, reason)
        options = _session_options(self._requested_profiling)
        self.session = ort.InferenceSession(
            verified_graph(self.model),
            sess_options=options,
            providers=list(self.compute.providers),
        )
        self.input_name = self.session.get_inputs()[0].name
        self.profile_path = None
        self.profile = None
        self.provider = provider_assignment_summary(self.session)

    @property
    def resolution(self) -> ComputeResolution:
        return self.compute

    def finish_profile(self) -> OperatorProfile | None:
        if not self.session.get_session_options().enable_profiling:
            return None
        if self.profile is None:
            self.profile_path = Path(self.session.end_profiling())
            self.profile = parse_ort_profile(self.profile_path)
        return self.profile

    def predict(
        self,
        frame: NDArray[np.uint8],
        profile: InferenceProfile | str | None = None,
    ) -> InferenceResult:
        if self._validation_error:
            raise ComputeDeviceError(self._validation_error)
        selected = InferenceProfile(profile or self.inference_profile)
        if selected in {InferenceProfile.THESIS_TILING, InferenceProfile.CUSTOM_TILING}:
            if self.model.metadata.format != "ultralytics_yolo_detect_v1" and (
                selected != InferenceProfile.CUSTOM_TILING
                or selected not in self.model.metadata.supported_profiles
            ):
                raise ValueError("Tiling must be declared by the compatible instance model.")
            w, h, overlap = (
                self.tile_settings
                if selected is InferenceProfile.CUSTOM_TILING
                else (1920, 1344, 0.4)
            )
            return run_tiled_inference(
                frame,
                self._predict_frame,
                iou_threshold=self.model.metadata.iou_threshold,
                tile_width=w,
                tile_height=h,
                overlap=overlap,
                overlap_y=self.tile_overlap_y
                if selected is InferenceProfile.CUSTOM_TILING
                else None,
            )
        return self._predict_frame(frame)

    def _predict_frame(self, frame: NDArray[np.uint8]) -> InferenceResult:
        started = time.perf_counter()
        metadata = self.model.metadata
        if metadata.format == "reefpose_s_v1":
            input_tensor, mapping = prepare_pose(frame, metadata.input_width, metadata.input_height)
        else:
            transformed, mapping = letterbox(
                frame, width=metadata.input_width, height=metadata.input_height
            )
            prep = metadata.preprocessing
            channels = transformed[:, :, ::-1] if prep.color_order == "rgb" else transformed
            ordered = channels.transpose(2, 0, 1) if prep.layout == "nchw" else channels
            input_tensor = np.ascontiguousarray(ordered[None], dtype=np.float32)
            if prep.scale == "0_1":
                input_tensor /= 255.0
            elif prep.scale == "minus1_1":
                input_tensor /= 127.5
                input_tensor -= 1.0
            if metadata.input_dtype == "float16":
                input_tensor = input_tensor.astype(np.float16)
        if metadata.task == "behavior":
            self.window.append(input_tensor[0])
            if len(self.window) < (self.window.maxlen or 1):
                return InferenceResult(
                    (),
                    0,
                    self.provider,
                    status="warming",
                    details={"frames_in_window": len(self.window)},
                )
            input_tensor = np.stack(self.window, axis=0)[None]
        if self.batcher is None:
            output_values = self.session.run(None, {self.input_name: input_tensor})
        else:
            output_values, size = self.batcher.run(input_tensor)
            self.batched_calls += int(size > 1)
        if self._cuda_validation_pending:
            profile = self.finish_profile()
            self._cuda_validation_pending = False
            if self.compute.requested is ComputeChoice.TENSORRT and (
                profile is None or not profile.provider_counts.get("TensorrtExecutionProvider")
            ):
                self._validation_error = (
                    "TensorRT executed zero operators. Install a compatible runtime "
                    "and verify model support."
                )
                raise ComputeDeviceError(self._validation_error)
            if self.compute.requested is not ComputeChoice.TENSORRT and (
                profile is None or not profile.cuda_executed
            ):
                reason = (
                    "CUDAExecutionProvider initialized but executed zero operators for "
                    "this model. Check model/operator CUDA support and the bundled runtime."
                )
                if self.compute.requested is ComputeChoice.NVIDIA_GPU:
                    self._validation_error = "NVIDIA GPU mode " + reason
                    raise ComputeDeviceError(self._validation_error)
                self._fall_back_to_cpu_after_validation(reason)
                output_values = self.session.run(None, {self.input_name: input_tensor})
        if self.profile_path and not self._requested_profiling:
            self.profile_path.unlink(missing_ok=True)
            self.profile_path = None
        if metadata.format in {"reefvision_onnx_v1", "reefpose_s_v1"}:
            values = {
                out.name: val
                for out, val in zip(self.session.get_outputs(), output_values, strict=True)
            }
            result = decode_task(metadata, values, mapping)
            return replace(
                result, latency_ms=(time.perf_counter() - started) * 1000, provider=self.provider
            )
        output = output_values[0][0].T
        self.provider = provider_assignment_summary(self.session)
        detections: list[Detection] = []
        # High-resolution detectors commonly emit tens of thousands of candidates.
        # Apply the existing finite/probability tests in bulk, keeping candidate order.
        scores = output[:, 4:]
        winners = np.argmax(scores, axis=1)
        best = scores[np.arange(len(output)), winners]
        accepted = np.isfinite(output).all(axis=1) & (
            best.astype(np.float64) >= metadata.confidence_threshold
        )
        for index in np.flatnonzero(accepted):
            candidate = output[index]
            class_id = int(winners[index])
            score = float(best[index])
            center_x, center_y, width, height = (float(value) for value in candidate[:4])
            box = restore_box(
                (
                    center_x - width / 2,
                    center_y - height / 2,
                    center_x + width / 2,
                    center_y + height / 2,
                ),
                mapping,
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=metadata.classes[class_id],
                    score=score,
                    box=box,
                )
            )
        latency_ms = (time.perf_counter() - started) * 1000
        return InferenceResult(
            detections=non_maximum_suppression(detections, metadata.iou_threshold),
            latency_ms=latency_ms,
            provider=self.provider,
        )
