from __future__ import annotations

import hashlib
import json
from pathlib import Path
from sqlite3 import IntegrityError

import pytest
from tests.test_model_registry import valid_metadata

from reefvision_edge.db import Database
from reefvision_edge.domain import ModelMetadata
from reefvision_edge.native_tensorrt import (
    Binding,
    inspect_contract,
    publish,
    register,
    validate_budget,
)
from reefvision_edge.station_owner import own_station


def bindings() -> list[Binding]:
    return [
        Binding("images", "float32", [1, 3, 640, 640], True),
        Binding("output0", "float32", [1, 6, 2], False),
    ]


def test_static_contract_and_budget() -> None:
    meta = ModelMetadata.model_validate(valid_metadata())
    expected = inspect_contract(bindings(), meta)
    assert expected == (3 * 640 * 640 + 12) * 4
    for invalid in (
        Binding("images", "float32", [1, 6, 2], False),
        Binding("output0", "float32", [1, 6, -1], False),
        Binding("output0", "float16", [1, 6, 2], False),
        Binding("output0", "float32", [1, 7, 2], False),
    ):
        with pytest.raises(ValueError):
            inspect_contract([bindings()[0], invalid], meta)
    with pytest.raises(ValueError, match="budget"):
        validate_budget(64 << 20, 512 << 20, 32 << 20)
    with pytest.raises(ValueError, match="headroom"):
        validate_budget(64 << 20, 65 << 20, 128 << 20)


def test_model_integrity_trust_and_station_ownership(tmp_path: Path) -> None:
    station, engine, cfg = tmp_path / "station", tmp_path / "local.engine", tmp_path / "model.json"
    engine.write_bytes(b"fixture")
    cfg.write_text(json.dumps(valid_metadata()), encoding="utf-8")
    fields = dict(
        data_dir=station,
        engine_path=engine,
        metadata_path=cfg,
        expected_sha256=hashlib.sha256(b"different").hexdigest(),
        budget_mib=128,
    )
    with pytest.raises(ValueError, match="trust"):
        register(**fields, trusted=False)
    Database(station / "reefvision-edge.sqlite3").initialize()
    with own_station(station), pytest.raises(RuntimeError, match="already in use"):
        register(**fields, trusted=True)
    with pytest.raises(ValueError, match="SHA-256"):
        register(**fields, trusted=True)
    assert not (station / "models").exists()


def test_named_classification_contract_preserves_score_only_interpretation() -> None:
    metadata = valid_metadata() | {
        "format": "reefvision_onnx_v1",
        "task": "classification",
        "output": {"layout": "class_probabilities"},
    }
    model = ModelMetadata.model_validate(metadata)
    assert not model.countable
    output = Binding("probabilities", "float32", [1, 2], False)
    assert inspect_contract([bindings()[0], output], model) == (3 * 640 * 640 + 2) * 4
    with pytest.raises(ValueError, match="named outputs"):
        inspect_contract([bindings()[0], Binding("labels", "float32", [1, 2], False)], model)


def test_failed_registration_leaves_no_model(tmp_path: Path) -> None:
    station = Database(tmp_path / "database.sqlite")
    station.initialize()
    with station.connect() as connection:
        connection.execute(
            "CREATE TRIGGER fail_insert BEFORE INSERT ON models BEGIN "
            "SELECT RAISE(ABORT,'simulated failure'); END"
        )
    with pytest.raises(IntegrityError):
        publish(
            station,
            tmp_path / "models",
            b"fixture",
            b"wrapper",
            ModelMetadata.model_validate(valid_metadata()),
            {"test": True},
        )
    assert not list((tmp_path / "models").iterdir())
