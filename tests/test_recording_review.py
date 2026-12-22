from pathlib import Path

import cv2
import numpy as np
import pytest
from tests.test_field_qualification import collection

from reefvision_edge.field_events import Evidence
from reefvision_edge.field_outputs import ProjectOutputs
from reefvision_edge.recording_review import describe, locate, read_jpeg, segment_page


def test_finalized_clip_review_uses_recorded_camera_times(tmp_path):
    journal, run = collection(tmp_path, timelapse=True, timelapse_seconds=1)
    evidence = Evidence(journal)
    outputs = ProjectOutputs(run, evidence)
    for i in range(5):
        outputs.capture(
            "camera",
            {
                "frame": np.full((30, 40, 3), 15 + 30 * i, np.uint8),
                "frame_id": i,
                "captured_at": 1000 + 2 * i,
                "source_ms": i * 2000,
            },
        )
    outputs.close()
    with journal.connection() as con:
        page = segment_page(con, run["id"], 0, 10)
        assert len(page) == 1
        item = describe(con, run, page[0]["id"])
        assert item["camera"] == "camera" and item["frames"] == 5
        assert item["capture_end"] == 1008 and item["fps"] == 5
        match = locate(item, 1006.2, "3")
        assert match["frame"] == 3 and match["match"] == "source frame"
        assert match["offset_seconds"] == pytest.approx(-0.2)
        assert locate(item, 1003.9, None)["frame"] == 2
        with pytest.raises(ValueError):
            locate(item, 1015, None)
        pixels = cv2.imdecode(np.frombuffer(read_jpeg(item, 3), np.uint8), cv2.IMREAD_COLOR)
        assert pixels.mean() == pytest.approx(105, abs=3)
        with pytest.raises(ValueError):
            read_jpeg(item, 5)
        with pytest.raises(KeyError):
            describe(con, {**run, "id": "unrelated"}, page[0]["id"])
        # A pre-1.0 entry can be reviewed without changing its recording or its database.
        con.execute("DELETE FROM field_segment_index WHERE run=?", (run["id"],))
        old = describe(con, run, page[0]["id"])
        assert old["frames"] == 5 and old["camera"] == "camera"
        assert old["capture_end"] == item["capture_end"]
        Path(item["ledger"]).unlink()
        with pytest.raises((OSError, ValueError)):
            describe(con, run, page[0]["id"])
