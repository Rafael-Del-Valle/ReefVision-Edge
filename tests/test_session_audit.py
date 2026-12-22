from pathlib import Path

import numpy as np
from tests.test_field_qualification import collection

from reefvision_edge.field_events import Evidence
from reefvision_edge.field_outputs import ProjectOutputs
from reefvision_edge.session_audit import audit


def test_audit_decodes_video_and_detects_corruption_without_changing_data(tmp_path):
    journal, run = collection(tmp_path, timelapse=True, timelapse_seconds=1)
    evidence = Evidence(journal)
    outputs = ProjectOutputs(run, evidence)
    for i, counts in enumerate(([0, 0], None, [2, 0])):
        journal.observe(run["id"], "camera", i, 1000 + i, counts)
        outputs.capture(
            "camera",
            dict(frame=np.full((24, 32, 3), i * 30, np.uint8), frame_id=i, captured_at=1000 + i),
        )
    outputs.close()
    journal.sync(run["id"])
    journal.finish(run["id"], "stopped")
    result = audit(journal.db.path, run["id"])
    assert result["status"] == "passed", result
    assert result["cameras"]["camera"]["zero"] == 1
    assert result["cameras"]["camera"]["missing"] == 1
    assert result["workbook_rows"] == result["decoded_frames"] == 3
    video = next(tmp_path.glob("*.avi"))
    clock = video.with_suffix(".frames.jsonl")
    sidecar = tmp_path / "recovered.frames.jsonl"
    sidecar.write_bytes(clock.read_bytes())
    partial = audit(journal.db.path, run["id"])
    assert partial["status"] == "incomplete"
    assert partial["unindexed_clocks"] == [sidecar.name]
    sidecar.unlink()
    video.write_bytes(b"damaged")
    assert audit(journal.db.path, run["id"])["status"] == "failed"
    assert video.read_bytes() == b"damaged"
    assert Path(run["workbook"]).exists()
