from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LATENCY_STATISTICS_WINDOW_FRAMES = 4096


class InferenceProfile(StrEnum):
    FULL_FRAME = "full_frame"
    THESIS_TILING = "thesis_tiling"
    CUSTOM_TILING = "custom_tiling"


class PreprocessingMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color_order: Literal["rgb", "bgr"]
    scale: Literal["0_1", "0_255", "minus1_1"]
    layout: Literal["nchw", "nhwc"] = "nchw"
    letterbox: Literal["centered"]


class PosePreprocessing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    color_order: Literal["rgb"]
    scale: Literal["0_1"]
    layout: Literal["nchw"] = "nchw"
    letterbox: Literal["centered"]
    padding_value: Literal[0]
    resize: Literal["bilinear_half_pixel"]


class PoseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heatmaps: Literal["heatmaps"]
    visibility: Literal["visibility_logits"]
    stride: Literal[4]
    decoder: Literal["sigmoid_argmax"]
    visibility_threshold: float = Field(ge=0, le=1)


def validate_anatomy(schema: dict[str, Any]) -> None:
    def text(value: Any) -> bool:
        return isinstance(value, str) and 0 < len(value.strip()) <= 256

    digest = hashlib.sha256(
        json.dumps(
            {k: v for k, v in schema.items() if k != "integrity_hash"},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    if digest != schema.get("integrity_hash"):
        raise ValueError("ReefPose anatomy integrity hash differs. Export the model again.")
    points = schema.get("landmarks")
    edges = schema.get("skeleton")
    if (
        schema.get("schema_version") != "reefpose-anatomy-0002"
        or not text(schema.get("schema_id"))
        or not text(schema.get("name"))
        or type(schema.get("revision")) is not int
        or schema["revision"] < 1
        or not isinstance(points, list)
        or not 1 <= len(points) <= 256
        or not isinstance(edges, list)
        or len(edges) > 512
    ):
        raise ValueError("Expected a version 0002 anatomy with ordered landmarks and skeleton.")
    ids = set()
    for point in points:
        if (
            not isinstance(point, dict)
            or not text(point.get("landmark_id"))
            or not text(point.get("name"))
            or point["landmark_id"] in ids
            or type(point.get("occurrence_index")) is not int
            or point["occurrence_index"] < 0
            or not isinstance(point.get("allowed_visibility"), list)
            or point.get("default_visibility") not in point["allowed_visibility"]
        ):
            raise ValueError("ReefPose landmarks require unique IDs, names, order and visibility.")
        ids.add(point["landmark_id"])
    for point in points:
        partner = point.get("symmetric_with")
        if partner is not None and (not text(partner) or partner not in ids):
            raise ValueError("ReefPose symmetry must reference an existing landmark.")
    for edge in edges:
        if (
            not isinstance(edge, dict)
            or not all(text(edge.get(k)) and edge[k] in ids for k in ("source_id", "target_id"))
            or edge["source_id"] == edge["target_id"]
        ):
            raise ValueError("ReefPose skeleton must reference two distinct landmark IDs.")


class OutputMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layout: Literal["1x(4+classes)xN", "Bx(4+classes)xN"]
    box_format: Literal["xywh"]
    score_format: Literal["class_probabilities"]


class TaskOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layout: Literal[
        "class_probabilities",
        "class_probability_map",
        "xyxy_scores_classes",
        "cxcywh_radians_scores_classes",
    ]
    nms: Literal["external", "embedded"] = "external"
    keypoints: tuple[str, ...] = Field(default=(), max_length=256)
    skeleton: tuple[tuple[int, int], ...] = Field(default=(), max_length=512)
    window_frames: int = Field(default=1, ge=1, le=64)


class ConversionProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_format: Literal["ultralytics_pt"]
    source_filename: str = Field(min_length=1, max_length=255)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    derived_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_task: str = Field(min_length=1, max_length=80)
    architecture_family: str = Field(min_length=1, max_length=160)
    exporter_name: str = Field(min_length=1, max_length=80)
    exporter_version: str = Field(min_length=1, max_length=80)
    runtime_versions: dict[str, str] = Field(min_length=1)
    export_settings: dict[str, bool | int | float | str]
    class_names: tuple[str, ...] = Field(min_length=1)
    input_width: int = Field(ge=32, le=4096, multiple_of=32)
    input_height: int = Field(ge=32, le=4096, multiple_of=32)
    preprocessing: PreprocessingMetadata
    output: OutputMetadata
    confidence_threshold: float = Field(ge=0, le=1)
    iou_threshold: float = Field(ge=0, le=1)
    converted_at: str = Field(min_length=1, max_length=80)


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=160)
    format: Literal["ultralytics_yolo_detect_v1", "reefvision_onnx_v1", "reefpose_s_v1"]
    task: Literal[
        "detection",
        "oriented_detection",
        "pose",
        "instance_segmentation",
        "semantic_segmentation",
        "tracking",
        "classification",
        "behavior",
        "anomaly",
    ] = "detection"
    input_dtype: Literal["float32", "float16"] = "float32"
    version: str = Field(default="1", min_length=1, max_length=100)
    input_width: int = Field(ge=32, le=4096, multiple_of=32)
    input_height: int = Field(ge=32, le=4096, multiple_of=32)
    classes: dict[int, str] = Field(min_length=1)
    preprocessing: PreprocessingMetadata | PosePreprocessing
    output: OutputMetadata | TaskOutput | PoseOutput
    anatomy: dict[str, Any] | None = None
    confidence_threshold: float = Field(default=0.25, ge=0, le=1)
    iou_threshold: float = Field(default=0.45, ge=0, le=1)
    conversion: ConversionProvenance | None = None
    supported_profiles: tuple[InferenceProfile, ...] = (InferenceProfile.FULL_FRAME,)

    @model_validator(mode="after")
    def validate_class_map(self) -> ModelMetadata:
        if sorted(self.classes) != list(range(len(self.classes))):
            raise ValueError("Class IDs must be contiguous integers starting at zero.")
        if any(not name.strip() for name in self.classes.values()):
            raise ValueError("Class names must not be empty.")
        if len(set(self.classes.values())) != len(self.classes):
            raise ValueError("Class names must be unique for unambiguous class counts.")
        if self.format == "reefpose_s_v1":
            if (
                self.task != "pose"
                or len(self.classes) != 1
                or self.supported_profiles != (InferenceProfile.FULL_FRAME,)
                or self.input_dtype != "float32"
                or self.conversion
                or not self.anatomy
                or not isinstance(self.preprocessing, PosePreprocessing)
                or not isinstance(self.output, PoseOutput)
            ):
                raise ValueError(
                    "ReefPose-S requires single-animal float32 full-frame inference, "
                    "native preprocessing, heatmaps, visibility and anatomy."
                )
            validate_anatomy(self.anatomy)
            if (
                self.input_height * self.input_width * len(self.anatomy["landmarks"]) // 16
                > 16777216
            ):
                raise ValueError("ReefPose heatmaps exceed the output size limit.")
            return self
        if self.anatomy is not None or isinstance(self.preprocessing, PosePreprocessing):
            raise ValueError("Native anatomy and preprocessing require the ReefPose-S adapter.")
        if self.format == "ultralytics_yolo_detect_v1":
            if (
                self.preprocessing.color_order,
                self.preprocessing.scale,
                self.preprocessing.layout,
            ) != ("rgb", "0_1", "nchw"):
                raise ValueError("The Ultralytics adapter expects NCHW, RGB and a 0-1 scale.")
            if self.input_dtype != "float32":
                raise ValueError("Legacy Ultralytics adapter requires float32 input.")
            if self.task != "detection" or not isinstance(self.output, OutputMetadata):
                raise ValueError("Ultralytics YOLO detection requires its native output layout.")
        else:
            if not isinstance(self.output, TaskOutput):
                raise ValueError("ReefVision ONNX requires metadata describing its task outputs.")
            layout = (
                "cxcywh_radians_scores_classes"
                if self.task == "oriented_detection"
                else "xyxy_scores_classes"
                if self.countable
                else "class_probability_map"
                if self.task == "semantic_segmentation"
                else "class_probabilities"
            )
            if self.output.layout != layout:
                raise ValueError(f"{self.task} requires {layout} outputs.")
            if self.output.nms == "embedded" and not self.countable:
                raise ValueError("Embedded suppression requires instance outputs.")
            if (self.task == "pose") != bool(self.output.keypoints):
                raise ValueError("Pose requires ordered keypoints. Other tasks omit keypoints.")
            if any(
                i < 0 or i >= len(self.output.keypoints)
                for edge in self.output.skeleton
                for i in edge
            ):
                raise ValueError("Skeleton index outside keypoint order.")
            if (self.task == "behavior") != (self.output.window_frames > 1):
                raise ValueError("Behavior needs a temporal window of two or more frames.")
            if self.input_width * self.input_height * self.output.window_frames > 16_777_216:
                raise ValueError("Model input exceeds the 16 megapixel window limit.")
            if self.conversion or InferenceProfile.THESIS_TILING in self.supported_profiles:
                raise ValueError(
                    "Conversion and thesis tiling require the Ultralytics detection adapter."
                )
            if InferenceProfile.CUSTOM_TILING in self.supported_profiles and self.task not in {
                "detection",
                "oriented_detection",
                "pose",
                "instance_segmentation",
            }:
                raise ValueError("Custom tiling needs a compatible per-tile instance output.")
        if not self.supported_profiles:
            raise ValueError("At least one inference profile must be supported.")
        if self.supported_profiles[0] is not InferenceProfile.FULL_FRAME:
            raise ValueError("The full-frame inference profile must be first.")
        if len(set(self.supported_profiles)) != len(self.supported_profiles):
            raise ValueError("Inference profiles must not contain duplicates.")
        if self.conversion is not None:
            expected_names = tuple(self.classes[index] for index in range(len(self.classes)))
            if self.conversion.class_names != expected_names:
                raise ValueError("Conversion class order must match the registered class map.")
            if (
                self.conversion.input_width != self.input_width
                or self.conversion.input_height != self.input_height
            ):
                raise ValueError("Conversion input shape must match registered model metadata.")
        return self

    @property
    def countable(self) -> bool:
        return self.task in {
            "detection",
            "oriented_detection",
            "instance_segmentation",
            "pose",
            "tracking",
        }


@dataclass(frozen=True)
class RegisteredModel:
    id: str
    metadata: ModelMetadata
    path: Path
    model_sha256: str
    metadata_sha256: str
    provider: str
    available_providers: tuple[str, ...]
    deployment: dict[str, Any] | None = None


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    score: float
    box: tuple[float, float, float, float]
    track_id: int | str | None = None
    keypoints: tuple[tuple[float, float, float], ...] = ()
    mask: tuple[tuple[tuple[int, int], ...], ...] = ()
    oriented_corners: tuple[tuple[float, float], ...] = ()
    raster: dict[str, Any] | None = None


@dataclass(frozen=True)
class InferenceResult:
    detections: tuple[Detection, ...]
    latency_ms: float
    provider: str
    status: str = "ok"
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OverlaySettings:
    timer: bool = True
    trails: bool = False
    boxes: bool = True
    masks: bool = False
    labels: bool = True
