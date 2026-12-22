import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook

from reefvision_edge.db import Database
from reefvision_edge.field_events import Evidence, RuleEngine
from reefvision_edge.field_journal import Journal, Project
from reefvision_edge.field_outputs import ProjectOutputs


def collection(tmp_path, **recording):
    db = Database(tmp_path / "station.sqlite")
    db.initialize()
    j = Journal(db)
    project = j.save(
        Project(
            name="Timeline",
            video_dir=str(tmp_path),
            excel_dir=str(tmp_path),
            logging_seconds=0,
            recording={"fps": 5, "codec": "MJPG", "pre_seconds": 2, "post_seconds": 2, **recording},
            cameras=[{"id": "camera", "name": "A", "source_id": "source"}],
        )
    )
    return j, j.begin(project["id"], {"camera": ["Class B", "Class A"]}, now=1000)


def test_event_clip_retains_configured_times_and_marked_evidence(tmp_path):
    j, run = collection(tmp_path, events=True)
    outputs = ProjectOutputs(run, Evidence(j))
    for i in range(41):
        ts = 1000 + i * 0.2
        outputs.capture(
            "camera",
            dict(
                frame=np.full((90, 160, 3), i * 4, np.uint8),
                frame_id=i,
                captured_at=ts,
                source_ms=i * 200,
            ),
        )
        if i == 20:
            outputs.trigger("camera", ts, "rule")
    outputs.close()
    ledger = next(tmp_path.glob("*event*.jsonl"))
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert rows[0]["captured_at"] == pytest.approx(1002)
    assert rows[-1]["captured_at"] == pytest.approx(1006)
    assert len({r["frame_id"] for r in rows}) == len(rows)
    capture = cv2.VideoCapture(str(next(tmp_path.glob("*event*.avi"))))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == len(rows)
    ok, first = capture.read()
    capture.release()
    assert ok and first.mean() == pytest.approx(40, abs=4)


@pytest.mark.skipif(sys.platform != "win32", reason="real Windows file share modes")
def test_exclusive_windows_excel_lock_and_restart(tmp_path):
    import ctypes
    from ctypes import wintypes

    j, run = collection(tmp_path)
    rid = run["id"]
    j.observe(rid, "camera", "a", 1001, [2, 0])
    path = Path(j.sync(rid)["workbooks"][0])
    original = path.read_bytes()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    h = create(str(path), 0x80000000, 1, None, 3, 0, None)
    assert h not in (None, ctypes.c_void_p(-1).value)
    try:
        j.observe(rid, "camera", "b", 1002, None)
        assert j.sync(rid)["pending"] == 1
        assert path.read_bytes() == original
    finally:
        kernel.CloseHandle(h)
    restarted = Journal(j.db)
    assert restarted.sync(rid)["pending"] == 0
    wb = load_workbook(path)
    assert wb.active.max_row == 3
    assert [c.value for c in wb.active[3]][1:] == [None, None]
    wb.close()


def test_count_mappings_different_models_and_no_false_combined(tmp_path):
    j, _ = collection(tmp_path)
    cfg = Project(
        name="Independent cameras",
        video_dir=str(tmp_path),
        excel_dir=str(tmp_path),
        logging_seconds=0,
        cameras=[
            dict(id="a", name="Station", source_id="usb1"),
            dict(id="b", name="station", source_id="usb2"),
            dict(id="c", name="Classification", source_id="usb3"),
        ],
    )
    rid = j.begin(j.save(cfg)["id"], {"a": ["Beta", "Alpha"], "b": ["Specimen"]})["id"]
    j.observe(rid, "a", "1", 1001, [0, 2])
    j.observe(rid, "b", "1", 1001, [0])
    j.observe(rid, "c", "1", 1001, None)
    wb = load_workbook(j.sync(rid)["workbooks"][0])
    assert wb.sheetnames == ["Station", "station (2)"]
    assert [c.value for c in wb.worksheets[1][1]] == ["Timestamp", "Specimen"]
    wb.close()


def test_region_persistence_and_aligned_baseline():
    regions = [dict(name="Quadrat", points=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])]
    engine = RuleEngine(
        [
            dict(name="Entered", condition="enters", region="Quadrat", persistence=0.2),
            dict(name="Baseline change", condition="baseline", threshold=1, persistence=0.2),
        ],
        regions,
    )
    img = np.random.default_rng(4).integers(0, 255, (120, 160, 3), np.uint8)
    engine.set_baseline(img, [])

    def obj(x):
        return dict(class_name="fixture", track_id=1, box=[x, 45, x + 8, 55], score=0.8)

    engine.evaluate([obj(1)], 1000, 160, 120, image=img)
    engine.evaluate([obj(60)], 1000.1, 160, 120, image=img)
    events = engine.evaluate([obj(62)], 1000.4, 160, 120, image=img)
    assert {r["name"] for r in events} == {"Entered", "Baseline change"}
    assert not engine.evaluate([obj(62)], 1001, 160, 120, image=img)
