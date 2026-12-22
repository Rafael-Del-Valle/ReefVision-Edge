import numpy as np
import pytest
from tests.fixtures.build_task_model import build_task_model
from tests.test_model_registry import registry

from reefvision_edge.domain import Detection, InferenceResult
from reefvision_edge.inference import YoloOnnxDetector
from reefvision_edge.tiling import run_tiled_inference, tile_windows


@pytest.mark.parametrize("task", ["detection", "pose", "instance_segmentation"])
def test_named_tiled_output_preserves_global_object_geometry(tmp_path, task):
    path, meta = build_task_model(tmp_path, task)
    meta["supported_profiles"] = ["full_frame", "custom_tiling"]
    with path.open("rb") as f:
        record = registry(tmp_path).register(f, path.name, meta)
    detector = YoloOnnxDetector(record, "cpu")
    detector.tile_settings = (64, 64, 0.0)
    image = np.zeros((64, 128, 3), np.uint8)
    a, b = detector.predict(image, "custom_tiling").detections
    assert b.box == tuple(v + dx for v, dx in zip(a.box, [64, 0, 64, 0], strict=True))
    if task == "pose":
        assert b.keypoints == tuple((x + 64, y, c) for x, y, c in a.keypoints) and b.keypoints
    if task == "instance_segmentation":
        assert b.mask == tuple(tuple((x + 64, y) for x, y in poly) for poly in a.mask) and b.mask


def test_undeclared_pose_tiling_requires_explicit_model_compatibility(tmp_path):
    path, meta = build_task_model(tmp_path, "pose")
    with path.open("rb") as f:
        record = registry(tmp_path).register(f, path.name, meta)
    with pytest.raises(ValueError, match="declared"):
        YoloOnnxDetector(record, "cpu").predict(np.zeros((64, 128, 3), np.uint8), "custom_tiling")


def test_separate_axis_overlap_and_absent_landmarks():
    windows = tile_windows(96, 96, 64, 64, 0.75, overlap_y=0.0)
    assert sorted(set(w.x for w in windows)) == [0, 16, 32]
    assert sorted(set(w.y for w in windows)) == [0, 32]

    def pred(frame):
        return InferenceResult(
            (Detection(0, "target", 1, (0, 0, 2, 2), keypoints=((0, 0, 0), (1, 1, 1))),), 1, "CPU"
        )

    last = run_tiled_inference(
        np.zeros((96, 96, 3), "u1"),
        pred,
        iou_threshold=0.5,
        tile_width=64,
        tile_height=64,
        overlap=0.75,
        overlap_y=0,
    ).detections[-1]
    assert last.keypoints == ((0, 0, 0), (33, 33, 1))
