import json
import os
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell

from reefvision_edge.db import Database
from reefvision_edge.field_journal import Journal, Project


@pytest.fixture
def field(tmp_path):
    db = Database(tmp_path / "db.sqlite")
    db.initialize()
    journal = Journal(db, rows_per_sheet=2)
    project = Project(
        name="Reef trial",
        cameras=[dict(id="left", name="Near", source_id="usb1", model_id="m")],
        video_dir=str(tmp_path),
        excel_dir=str(tmp_path),
        logging_seconds=0,
    )
    record = journal.save(project)
    run = journal.begin(record["id"], {"left": ["=fixture", "Branch"]}, now=1000)
    return journal, project, record, run


def test_project_archive_duplicate_and_run_snapshot(field):
    j, p, record, run = field
    j.save(p.model_copy(update={"name": "New name"}), record["id"])
    other = j.duplicate(record["id"])
    assert other["id"] != record["id"] and other["cameras"] == record["cameras"]
    assert j.get_run(run["id"])["config"]["name"] == "Reef trial"
    j.archive(record["id"], True)
    with pytest.raises(ValueError, match="archived"):
        j.begin(record["id"], {})


def test_durable_workbook_lock_retry_rotation_and_literals(field, monkeypatch):
    j, _, _, run = field
    rid = run["id"]
    for i, counts in enumerate(([0, 2], None, [1, 0])):
        j.observe(rid, "left", str(i), 1000 + i, counts)
    j.observe(rid, "left", "2", 1002, [1, 0])
    original = os.replace
    monkeypatch.setattr(os, "replace", lambda *_: (_ for _ in ()).throw(PermissionError("locked")))
    assert j.sync(rid)["pending"] == 3
    monkeypatch.setattr(os, "replace", original)
    status = Journal(j.db, rows_per_sheet=2).sync(rid)
    assert status["pending"] == 0
    books = [load_workbook(f) for f in status["workbooks"]]
    assert [b.sheetnames for b in books] == [["Near"], ["Near"]]
    assert books[0].active["B1"].data_type == "s"
    assert [c.value for c in books[0].active[1]] == ["Timestamp", "=fixture", "Branch"]
    assert [c.value for c in books[0].active[2]][1:] == [0, 2]
    assert [c.value for c in books[0].active[3]][1:] == [None, None]
    assert books[1].active["B2"].value == 1


def test_workbook_collision_keeps_foreign_file_and_pending_observations(field):
    j, _, _, run = field
    path = Path(run["workbook"])
    sentinel = b"Unrelated scientific workbook bytes"
    path.write_bytes(sentinel)
    j.observe(run["id"], "left", "frame-20", 1000, [3, 0])
    result = j.sync(run["id"])
    assert result["error"] and result["pending"] == 1
    assert path.read_bytes() == sentinel
    assert j.observations(run["id"])[0]["counts"] == [3, 0]


def test_unavailable_volume_fails_without_fallback_and_recovers_at_same_path(tmp_path):
    root = tmp_path / "Étude 3 - North bay"
    root.mkdir()
    lost = tmp_path / "removed volume"
    db = Database(tmp_path / "station.sqlite")
    db.initialize()
    journal = Journal(db)
    camera = {"id": "reef", "name": "Caméra A", "source_id": "video"}
    project = Project(
        name="Étude", cameras=[camera], excel_dir=str(root), video_dir=str(root), logging_seconds=0
    )
    rid = journal.begin(journal.save(project)["id"], {"reef": ["Branch"]})["id"]
    root.rename(lost)
    journal.observe(rid, "reef", "observed-one", 1000, [3])
    assert journal.sync(rid)["pending"] == 1
    assert not root.exists()
    lost.rename(root)
    status = Journal(db).sync(rid)
    assert status["pending"] == 0 and status["error"] is None
    book = load_workbook(status["workbooks"][0], read_only=True)
    assert book.sheetnames == ["Caméra A"] and book.active["B2"].value == 3
    book.close()


def test_scheduled_frames_never_reused_and_no_storage_fallback(field, tmp_path):
    j, p, _, _ = field
    p = p.model_copy(update={"logging_seconds": 1, "freshness_seconds": 2})
    row = j.save(p)
    rid = j.begin(row["id"], {"left": ["x"]}, now=2000)["id"]
    j.observe(rid, "left", "frame-A", 2000.8, [2])
    j.tick(rid, 2003)
    j.tick(rid, 2003)
    assert [r["counts"] for r in j.observations(rid)] == [[2], None, None]
    bad = j.save(p.model_copy(update={"excel_dir": str(tmp_path / "absent")}))
    with pytest.raises(ValueError, match="directory"):
        j.begin(bad["id"], {"left": ["x"]})
    assert not (tmp_path / "absent").exists()


def test_utc_timestamp_and_old_workbook_recovery(field):
    journal, _, _, run = field
    rid = run["id"]
    journal.observe(rid, "left", "first", 1764547232.123, [2, 0])
    path = journal.sync(rid)["workbooks"][0]
    with open(path, "rb") as stream:
        book = load_workbook(stream)
        assert book.active["A2"].value == datetime(2025, 12, 1, 0, 0, 32, 123000)
        book.close()
    # Pre-0.3 run snapshots had no schema key. Retrying their journal uses the original columns.
    cfg = dict(run["config"])
    cfg.pop("workbook_schema")
    with journal.connection() as c:
        c.execute("UPDATE field_runs SET config=? WHERE id=?", (json.dumps(cfg), rid))
    journal.observe(rid, "left", "second", 1764547234, [0, 3])
    with open(journal.sync(rid)["workbooks"][0], "rb") as stream:
        book = load_workbook(stream)
        assert [c.value for c in book.active[1]] == ["Date", "Time", "=fixture", "Branch"]
        assert [c.value for c in book.active[3]][2:] == [0, 3]
        book.close()


def test_sync_streams_numeric_rows_without_spooling_uncompressed_worksheet(field, monkeypatch):
    journal, _, _, run = field
    journal.rows_per_sheet = 1000
    rid = run["id"]
    with journal.connection() as c:
        c.executemany(
            "INSERT INTO field_observations(run,camera,slot,ts,frame,counts) VALUES(?,?,?,?,?,?)",
            [(rid, "left", str(i), 1700000000 + i + 0.123, str(i), "[0,2]") for i in range(1000)],
        )
    spooled = []
    archive_write = ZipFile.write

    def observe_spool(archive, filename, arcname=None, *args, **kwargs):
        if str(arcname).startswith("xl/worksheets/"):
            spooled.append(Path(filename).stat().st_size)
        return archive_write(archive, filename, arcname, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "write", observe_spool)
    status = journal.sync(rid)
    assert status["error"] is None and status["pending"] == 0
    assert sum(spooled) < 8192, "Each cadence write spooled the full uncompressed row history"
    book = load_workbook(status["workbooks"][0], read_only=True)
    try:
        assert sum(1 for _ in book.active.rows) == 1001
        assert book.active["C1001"].value == 2
    finally:
        book.close()


@pytest.mark.parametrize("single_time", [True, False], ids=["utc", "legacy"])
def test_rotated_multi_sheet_packages_match_openpyxl_reference(tmp_path, single_time):
    db = Database(tmp_path / "db.sqlite")
    db.initialize()
    journal = Journal(db, rows_per_sheet=2)
    cams = [
        {"id": "a", "name": "R\u00e9cif & roche", "source_id": "A"},
        {"id": "b", "name": "Quadrat", "source_id": "B"},
    ]
    cfg = Project(
        name="Rotation",
        cameras=cams,
        video_dir=str(tmp_path),
        excel_dir=str(tmp_path),
        logging_seconds=0,
    )
    labels = ["=\u03b1 & <2>", " polyps ", '"'] + [f"Class {i}" for i in range(25)]
    mappings = {"a": labels, "b": ["A & B"]}
    run = journal.begin(journal.save(cfg)["id"], mappings, now=1700000000)
    rid = run["id"]
    journal.combined(rid, ["Total"])
    mappings["__combined__"] = ["Total"]
    if not single_time:
        config = dict(run["config"])
        config.pop("workbook_schema")
        with journal.connection() as conn:
            conn.execute("UPDATE field_runs SET config=? WHERE id=?", (json.dumps(config), rid))
    count_row = [0, 1, 12345678901234567, *range(25)]
    # Rows intentionally arrive out of time order. Equal timestamps retain database ID order.
    early = 315532800.987654
    later = 1764547234.123456
    observations = [
        ("a", "z", later, count_row),
        ("b", "first", early, [0]),
        ("a", "a", early, None),
        ("__combined__", "one", early, [1]),
        ("a", "tie", early, count_row),
        ("a", "y", later + 1, None),
    ]
    for cam, key, ts, values in observations:
        journal.observe(rid, cam, key, ts, values)
    status = journal.sync(rid)
    assert status["pending"] == 0 and len(status["workbooks"]) == 2
    for part, candidate in enumerate(status["workbooks"]):
        reference = Workbook(write_only=True)
        reference.properties.identifier = rid
        for camera, title in [
            ("a", cams[0]["name"]),
            ("b", cams[1]["name"]),
            ("__combined__", "Combined"),
        ]:
            ws = reference.create_sheet(title)
            time_names = ["Timestamp"] if single_time else ["Date", "Time"]
            header = []
            for value in [*time_names, *mappings[camera]]:
                cell = WriteOnlyCell(ws, value=value)
                cell.data_type = "s"
                header.append(cell)
            ws.append(header)
            ordered = sorted((o for o in observations if o[0] == camera), key=lambda o: o[2])
            for _, _, ts, counts in ordered[part * 2 : (part + 1) * 2]:
                instant = datetime.fromtimestamp(ts, UTC)
                if single_time:
                    stamp = WriteOnlyCell(ws, value=instant.replace(tzinfo=None))
                    stamp.number_format = "yyyy-mm-dd hh:mm:ss.000"
                    times = [stamp]
                else:
                    times = [instant.date(), instant.time()]
                ws.append([*times, *(counts or [])])
        path = tmp_path / f"reference-{part}.xlsx"
        reference.save(path)
        with ZipFile(candidate) as actual, ZipFile(path) as expected:
            assert actual.testzip() is None
            assert sorted(actual.namelist()) == sorted(expected.namelist())
            for name in expected.namelist():
                original = ElementTree.fromstring(expected.read(name))
                received = ElementTree.fromstring(actual.read(name))
                if name == "docProps/core.xml":
                    # Package creation and rewrite wall times can straddle seconds.
                    for element in (original, received):
                        for field in ("created", "modified"):
                            element.find(f"{{http://purl.org/dc/terms/}}{field}").text = ""
                assert ElementTree.tostring(received) == ElementTree.tostring(original), name


def test_rotated_second_part_replace_failure_retries_from_journal(field, monkeypatch):
    journal, _, _, run = field
    rid = run["id"]
    journal.observe(rid, "left", "old", 1000, [0, 0])
    first = Path(journal.sync(rid)["workbooks"][0])
    original = first.read_bytes()
    journal.observe(rid, "left", "next", 1001, [2, 0])
    journal.observe(rid, "left", "last", 1002, None)
    second = first.with_stem(first.stem + "_002")
    replace = os.replace

    def fail_second(src, dst):
        if Path(dst) == second:
            raise PermissionError("rotated workbook unavailable")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_second)
        failed = journal.sync(rid)
    assert failed["pending"] == 2
    assert failed["error"] == "rotated workbook unavailable"
    assert failed["workbooks"] == [str(first)]
    assert not second.exists()
    assert first.read_bytes() != original
    reopened = Journal(journal.db, rows_per_sheet=2)
    result = reopened.sync(rid)
    assert result == {"pending": 0, "workbooks": [str(first), str(second)], "error": None}
    for path, counts in [(first, [[0, 0], [2, 0]]), (second, [[None, None]])]:
        with path.open("rb") as stream:
            book = load_workbook(stream)
            assert book.properties.identifier == rid
            assert [
                [cell.value for cell in row[1:]] for row in list(book.active.rows)[1:]
            ] == counts
            book.close()


@pytest.mark.parametrize("missing", [True, False], ids=["sparse", "dense"])
def test_streamed_sheet_uses_original_zip_version_at_size_boundary(tmp_path, monkeypatch, missing):
    import zipfile

    import reefvision_edge.field_workbook as writer

    # The same standard library threshold governs real multi-gigabyte members.
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 50000)
    monkeypatch.setattr(writer, "ZIP64_LIMIT", 50000)
    db = Database(tmp_path / "test.db")
    db.initialize()
    journal = Journal(db)
    cfg = Project(
        name="Wide",
        cameras=[dict(id="a", name="A", source_id="a")],
        video_dir=str(tmp_path),
        excel_dir=str(tmp_path),
        logging_seconds=0,
    )
    mapping = [f"Class {i}" for i in range(48)]
    rid = journal.begin(journal.save(cfg)["id"], {"a": mapping})["id"]
    with journal.connection() as conn:
        conn.executemany(
            "INSERT INTO field_observations(run,camera,slot,ts,counts) VALUES(?,?,?,?,?)",
            [
                (rid, "a", str(i), 1700000000 + i, None if missing else json.dumps(list(range(48))))
                for i in range(140 if missing else 900)
            ],
        )
    status = journal.sync(rid)
    assert status["error"] is None
    with ZipFile(status["workbooks"][0]) as output:
        assert output.testzip() is None
        member = output.getinfo("xl/worksheets/sheet1.xml")
        assert (member.file_size < zipfile.ZIP64_LIMIT) is missing
        assert (member.file_size > 1 << 20) is not missing
        assert member.extract_version == (20 if missing else 45)
