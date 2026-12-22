import csv
import io
import json
import zipfile
from dataclasses import asdict

import numpy as np
import pytest
from tests.fixtures.build_task_model import build_task_model
from tests.test_model_registry import registry
from tests.test_sessions import prepared_services

from reefvision_edge.acquisition_overlay import render
from reefvision_edge.exports import ExportError, ExportService, validate_export
from reefvision_edge.inference import YoloOnnxDetector


def test_oriented_geometry_rotation_suppression_overlay_and_tiling(tmp_path):
    path, meta = build_task_model(tmp_path, "oriented_detection")
    meta["supported_profiles"] = ["full_frame", "custom_tiling"]
    with path.open("rb") as graph:
        registered = registry(tmp_path).register(graph, path.name, meta)
    detector = YoloOnnxDetector(registered, "cpu")
    frame = np.zeros((96, 96, 3), np.uint8)
    first, second = detector.predict(frame).detections
    corners = np.array(first.oriented_corners)
    assert corners.shape == (4, 2)
    assert corners.mean(axis=0) == pytest.approx([48, 48])
    edges = np.roll(corners, -1, axis=0) - corners
    assert sorted(np.linalg.norm(edges, axis=1)) == pytest.approx([9, 9, 60, 60])
    major_axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    assert major_axis[0] * major_axis[1] > 0
    assert first.box == pytest.approx(second.box)
    drawn = render(
        frame,
        {"objects": [asdict(first)]},
        {"labels": False, "confidence": False, "timer": False, "masks": False},
        {},
    )
    edge = np.rint((corners[0] + corners[1]) / 2).astype(int)
    assert drawn[edge[1], edge[0]].any()
    detector.tile_settings = (96, 96, 0.0)
    tiled = detector.predict(np.zeros((96, 192, 3), np.uint8), "custom_tiling")
    assert len(tiled.detections) == 4
    right = next(obj for obj in tiled.detections if obj.score == first.score and obj.box[0] > 96)
    np.testing.assert_allclose(right.oriented_corners, corners + np.array([96, 0]), atol=1e-4)


def test_session_export_preserves_oriented_corners(tmp_path):
    database, _, source, _, runner, service = prepared_services(tmp_path, frame_count=1)
    path, meta = build_task_model(tmp_path, "oriented_detection")
    with path.open("rb") as graph:
        model = registry(tmp_path).register(graph, path.name, meta)
    session = service.create(model.id, source.id, compute_device="cpu")
    runner.run(session.id)
    assert service.get(session.id).detection_count == 2
    archive = ExportService(database, tmp_path / "output").build_zip(session.id)
    assert validate_export(archive).detection_count == 2
    with zipfile.ZipFile(archive) as bundle:
        rows = list(csv.DictReader(io.StringIO(bundle.read("detections.csv").decode())))
        assert all(np.asarray(json.loads(r["oriented_corners"])).shape == (4, 2) for r in rows)
        (tmp_path / "manifest.json").write_bytes(bundle.read("manifest.json"))
    rows[0]["oriented_corners"] = "[[1,2]]"
    with (tmp_path / "detections.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ExportError, match=r"four.*corners"):
        validate_export(tmp_path)
