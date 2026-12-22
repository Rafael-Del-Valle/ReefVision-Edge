from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import onnxruntime as ort
from pydantic import ValidationError

from reefvision_edge.db import Database
from reefvision_edge.domain import (
    ConversionProvenance,
    InferenceProfile,
    ModelMetadata,
    OutputMetadata,
    RegisteredModel,
)
from reefvision_edge.geometry import LetterboxMapping
from reefvision_edge.task_adapters import decode_task, input_shape, validate_signature


class ModelRegistrationError(ValueError):
    pass


def canonical_metadata_bytes(metadata: ModelMetadata) -> bytes:
    return json.dumps(
        metadata.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def require_onnx_filename(filename: str) -> None:
    if Path(filename).suffix.casefold() != ".onnx":
        raise ModelRegistrationError(
            "Select a supported ONNX graph or use trusted checkpoint conversion."
        )


def select_provider(available: list[str]) -> str:
    if "CPUExecutionProvider" in available:
        return "CPUExecutionProvider"
    raise ModelRegistrationError("No supported ONNX Runtime execution provider is available.")


class ModelRegistry:
    def __init__(
        self,
        database: Database,
        storage_dir: Path,
        *,
        max_model_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.database = database
        self.storage_dir = storage_dir
        self.max_model_bytes = max_model_bytes

    def existing_deployment(self, deployment: dict[str, Any]) -> RegisteredModel | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT local_model,manifest FROM model_deployments "
                "WHERE package_id=? AND version=?",
                (deployment["id"], deployment["version"]),
            ).fetchone()
        if row is None:
            return None
        stored = json.loads(row[1])
        if stored != deployment:
            raise ModelRegistrationError(
                "Another deployment already uses this package ID and version."
            )
        return self.get(row[0])

    def _load_graph(self, stream: BinaryIO) -> tuple[bytes, ort.InferenceSession, list[str]]:
        model_bytes = stream.read(self.max_model_bytes + 1)
        if not model_bytes:
            raise ModelRegistrationError("The ONNX model file is empty.")
        if len(model_bytes) > self.max_model_bytes:
            raise ModelRegistrationError(
                f"The ONNX model exceeds the {self.max_model_bytes}-byte upload limit."
            )
        available = ort.get_available_providers()
        provider = select_provider(available)
        try:
            session = ort.InferenceSession(model_bytes, providers=[provider])
        except Exception as exc:
            raise ModelRegistrationError(
                "The ONNX model could not be loaded. Use a trusted, "
                "self-contained graph with supported operators and no external weights."
            ) from exc
        return model_bytes, session, available

    def inspect(
        self, stream: BinaryIO, filename: str, metadata_value: object | None
    ) -> dict[str, Any]:
        require_onnx_filename(filename)
        _, session, available = self._load_graph(stream)
        inputs, outputs = session.get_inputs(), session.get_outputs()
        report = dict(
            ready=False,
            available_providers=available,
            inputs=[dict(name=n.name, type=n.type, shape=n.shape) for n in inputs],
            outputs=[dict(name=n.name, type=n.type, shape=n.shape) for n in outputs],
            adapter=None,
            tasks=[],
            diagnostic="Provide the metadata JSON to verify the task, class order and input size.",
        )
        if metadata_value is None:
            return report
        try:
            metadata = ModelMetadata.model_validate(metadata_value)
            report.update(adapter=metadata.format, tasks=[metadata.task])
            self._validate_session(session, metadata)
        except ValueError as exc:
            report["diagnostic"] = str(exc)
            return report
        report.update(ready=True, diagnostic="The CPU registration dry run passed.")
        return report

    def register(
        self,
        model_stream: BinaryIO,
        filename: str,
        metadata_value: Mapping[str, object],
        *,
        deployment: dict[str, Any] | None = None,
        original_sidecar: bytes | None = None,
    ) -> RegisteredModel:
        require_onnx_filename(filename)
        try:
            metadata = ModelMetadata.model_validate(metadata_value)
        except ValidationError as exc:
            raise ModelRegistrationError(str(exc)) from exc
        model_bytes, session, available = self._load_graph(model_stream)
        self._validate_session(session, metadata)

        model_id = str(uuid.uuid4())
        target = self.storage_dir / model_id
        temporary = self.storage_dir / f".{model_id}.tmp"
        metadata_bytes = canonical_metadata_bytes(metadata)
        try:
            temporary.mkdir(parents=True, exist_ok=False)
            self._durable_write(temporary / "model.onnx", model_bytes)
            self._durable_write(temporary / "metadata.json", metadata_bytes)
            if deployment is not None and original_sidecar is not None:
                self._durable_write(temporary / "exchange.json", json.dumps(deployment).encode())
                self._durable_write(temporary / "source-metadata.json", original_sidecar)
            temporary.replace(target)
            registered = RegisteredModel(
                id=model_id,
                metadata=metadata,
                path=target / "model.onnx",
                model_sha256=hashlib.sha256(model_bytes).hexdigest(),
                metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
                deployment=deployment,
                provider=session.get_providers()[0],
                available_providers=tuple(available),
            )
            with self.database.connect() as connection:
                connection.execute(
                    """
                    INSERT INTO models (
                        id, name, path, model_sha256, metadata_sha256,
                        metadata_json, provider, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                    """,
                    (
                        registered.id,
                        metadata.name,
                        str(registered.path),
                        registered.model_sha256,
                        registered.metadata_sha256,
                        metadata_bytes.decode("utf-8"),
                        registered.provider,
                    ),
                )
                if deployment is not None:
                    connection.execute(
                        "INSERT INTO model_deployments VALUES(?,?,?,?)",
                        (
                            deployment["id"],
                            deployment["version"],
                            registered.id,
                            json.dumps(deployment),
                        ),
                    )
            return registered
        except Exception as exc:
            if temporary.exists():
                shutil.rmtree(temporary)
            if target.exists():
                shutil.rmtree(target)
            if isinstance(exc, sqlite3.IntegrityError) and deployment is not None:
                previous = self.existing_deployment(deployment)
                if previous is not None:
                    return previous
            raise

    def register_converted(
        self,
        checkpoint_path: Path,
        onnx_path: Path,
        metadata_value: Mapping[str, object] | ModelMetadata,
        provenance: ConversionProvenance,
        *,
        source_config_path: Path | None = None,
    ) -> RegisteredModel:
        try:
            metadata = (
                metadata_value
                if isinstance(metadata_value, ModelMetadata)
                else ModelMetadata.model_validate(metadata_value)
            )
            metadata = metadata.model_copy(
                update={
                    "conversion": provenance,
                    "supported_profiles": (
                        InferenceProfile.FULL_FRAME,
                        InferenceProfile.THESIS_TILING,
                    ),
                }
            )
            metadata = ModelMetadata.model_validate(metadata.model_dump(mode="json"))
        except ValidationError as exc:
            raise ModelRegistrationError(str(exc)) from exc

        checkpoint_bytes = checkpoint_path.read_bytes()
        model_bytes = onnx_path.read_bytes()
        if not checkpoint_bytes:
            raise ModelRegistrationError("The source checkpoint file is empty.")
        if not model_bytes:
            raise ModelRegistrationError("The derived ONNX model file is empty.")
        if len(checkpoint_bytes) > self.max_model_bytes:
            raise ModelRegistrationError(
                f"The checkpoint exceeds the {self.max_model_bytes}-byte upload limit."
            )
        if len(model_bytes) > self.max_model_bytes:
            raise ModelRegistrationError(
                f"The derived ONNX model exceeds the {self.max_model_bytes}-byte upload limit."
            )
        source_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
        derived_sha256 = hashlib.sha256(model_bytes).hexdigest()
        if source_sha256 != provenance.source_sha256:
            raise ModelRegistrationError("The source checkpoint SHA-256 does not match provenance.")
        if derived_sha256 != provenance.derived_sha256:
            raise ModelRegistrationError("The derived SHA-256 does not match provenance.")

        available = ort.get_available_providers()
        provider = select_provider(available)
        try:
            session = ort.InferenceSession(model_bytes, providers=[provider])
        except Exception as exc:
            raise ModelRegistrationError(
                f"The converted ONNX model could not be loaded: {exc}"
            ) from exc
        self._validate_session(session, metadata)

        model_id = str(uuid.uuid4())
        target = self.storage_dir / model_id
        temporary = self.storage_dir / f".{model_id}.tmp"
        metadata_bytes = canonical_metadata_bytes(metadata)
        conversion_bytes = (
            json.dumps(provenance.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        try:
            temporary.mkdir(parents=True, exist_ok=False)
            self._durable_write(temporary / "source.pt", checkpoint_bytes)
            self._durable_write(temporary / "model.onnx", model_bytes)
            self._durable_write(temporary / "metadata.json", metadata_bytes)
            self._durable_write(temporary / "conversion.json", conversion_bytes)
            if source_config_path is not None:
                self._durable_write(
                    temporary / "source-config.yaml", source_config_path.read_bytes()
                )
            temporary.replace(target)
            registered = RegisteredModel(
                id=model_id,
                metadata=metadata,
                path=target / "model.onnx",
                model_sha256=derived_sha256,
                metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
                provider=session.get_providers()[0],
                available_providers=tuple(available),
            )
            with self.database.connect() as connection:
                connection.execute(
                    """
                    INSERT INTO models (
                        id, name, path, model_sha256, metadata_sha256,
                        metadata_json, provider, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                    """,
                    (
                        registered.id,
                        metadata.name,
                        str(registered.path),
                        registered.model_sha256,
                        registered.metadata_sha256,
                        metadata_bytes.decode("utf-8"),
                        registered.provider,
                    ),
                )
            return registered
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            if target.exists():
                shutil.rmtree(target)
            raise

    def get(self, model_id: str) -> RegisteredModel:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, path, model_sha256, metadata_sha256, metadata_json, provider, manifest
                FROM models LEFT JOIN model_deployments ON local_model=id WHERE id = ?
                """,
                (model_id,),
            ).fetchone()
        if row is None:
            raise ModelRegistrationError(f"Registered model {model_id} was not found.")
        exchange_path = Path(row[1]).with_name("exchange.json")
        return RegisteredModel(
            id=row[0],
            deployment=json.loads(row[6])
            if row[6] is not None
            else (json.loads(exchange_path.read_bytes()) if exchange_path.is_file() else None),
            metadata=ModelMetadata.model_validate_json(row[4]),
            path=Path(row[1]),
            model_sha256=row[2],
            metadata_sha256=row[3],
            provider=row[5],
            available_providers=tuple(ort.get_available_providers()),
        )

    def list(self) -> list[RegisteredModel]:
        with self.database.connect() as connection:
            identifiers = connection.execute(
                "SELECT id FROM models ORDER BY created_at DESC"
            ).fetchall()
        return [self.get(row[0]) for row in identifiers]

    @staticmethod
    def _durable_write(path: Path, value: bytes) -> None:
        with path.open("wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _validate_session(session: ort.InferenceSession, metadata: ModelMetadata) -> None:
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        expected_input = input_shape(metadata)
        batched = (
            isinstance(metadata.output, OutputMetadata)
            and metadata.output.layout == "Bx(4+classes)xN"
        )
        shape_ok = len(inputs) == 1 and inputs[0].shape == expected_input
        if metadata.format == "reefvision_onnx_v1" and len(inputs) == 1:
            # Size the runtime image from the sidecar. Batch, channels and temporal
            # axes still have to agree with the registered input contract.
            end = len(expected_input) - (metadata.preprocessing.layout == "nhwc")
            spatial_axes = (end - 2, end - 1)
            shape = inputs[0].shape
            shape_ok = len(shape) == len(expected_input) and all(
                actual == expected or (axis in spatial_axes and not isinstance(actual, int))
                for axis, (actual, expected) in enumerate(zip(shape, expected_input, strict=True))
            )
        if batched and len(inputs) == 1:
            shape = inputs[0].shape
            shape_ok = (
                len(shape) == 4
                and not isinstance(shape[0], int)
                and shape[1:] == expected_input[1:]
            )
        if not shape_ok or inputs[0].type != (
            "tensor(float16)" if metadata.input_dtype == "float16" else "tensor(float)"
        ):
            raise ModelRegistrationError(
                f"Model input must be {metadata.input_dtype} with "
                f"{'dynamic batch and fixed channels/height/width' if batched else 'shape'} "
                f"{expected_input[1:] if batched else expected_input}."
            )
        if metadata.format in {"reefvision_onnx_v1", "reefpose_s_v1"}:
            if metadata.format == "reefpose_s_v1" and inputs[0].name != "images":
                raise ModelRegistrationError("ReefPose requires input named images.")
            try:
                validate_signature(metadata, outputs)
                sample = np.zeros(expected_input, dtype=metadata.input_dtype)
                values = session.run(None, {inputs[0].name: sample})
                width, height = metadata.input_width, metadata.input_height
                mapping = LetterboxMapping(width, height, width, height, 1, 0, 0)
                decode_task(
                    metadata,
                    {out.name: value for out, value in zip(outputs, values, strict=True)},
                    mapping,
                )
            except Exception as exc:
                raise ModelRegistrationError(f"Task output validation failed: {exc}") from exc
            return
        expected_channels = 4 + len(metadata.classes)
        shape = outputs[0].shape if len(outputs) == 1 else None
        if (
            shape is None
            or outputs[0].type != "tensor(float)"
            or len(shape) != 3
            or (isinstance(shape[0], int) if batched else shape[0] != 1)
            or shape[1] != expected_channels
            or not isinstance(shape[2], int)
            or shape[2] < 1
        ):
            raise ModelRegistrationError(
                "Model output does not match [1, 4 + class_count, candidate_count]."
            )
        for size in (1, 2) if batched else (1,):
            sample = np.zeros([size, *expected_input[1:]], dtype=np.float32)
            try:
                result = session.run(None, {inputs[0].name: sample})
            except Exception as exc:
                raise ModelRegistrationError(
                    f"Model dry-run failed at batch size {size}: {exc}"
                ) from exc
            if len(result) != 1 or result[0].shape != (size, *shape[1:]):
                raise ModelRegistrationError(
                    "Model dry-run output does not match its declared output."
                )
