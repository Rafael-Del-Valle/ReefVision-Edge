"""Terminate the workbook process in the first-publication window."""

import os
import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook

from reefvision_edge.db import Database
from reefvision_edge.field_journal import Journal, Project


def test_process_exit_at_initial_publication_recovers_owned_reservation(tmp_path):
    database = tmp_path / "station.sqlite3"
    db = Database(database)
    db.initialize()
    journal = Journal(db)
    p = Project(
        name="Interruption",
        video_dir=str(tmp_path),
        excel_dir=str(tmp_path),
        logging_seconds=0,
        cameras=[dict(id="cam", name="Port", source_id="v", model_id="m")],
    )
    run = journal.begin(journal.save(p)["id"], {"cam": ["count"]}, now=1000)
    rid = run["id"]
    journal.observe(rid, "cam", "1", 1000, [0])
    script = """
import os,sys
from pathlib import Path
from reefvision_edge.db import Database
from reefvision_edge.field_journal import Journal
j=Journal(Database(Path(sys.argv[1])))
original=os.replace
def fail(src,dest):
    if Path(dest)==Path(sys.argv[3]):
        os._exit(73)
    original(src,dest)
os.replace=fail
j.sync(sys.argv[2])
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run(
        [sys.executable, "-c", script, str(database), rid, run["workbook"]], env=env, timeout=30
    )
    assert result.returncode == 73
    assert journal.sync_status(rid)["pending"] == 1
    recovered = Journal(db).sync(rid)
    assert recovered["error"] is None and recovered["pending"] == 0
    book = load_workbook(run["workbook"])
    assert book.active["B2"].value == 0
    book.close()
    assert len(list(tmp_path.glob("*.xlsx"))) == 1
    assert not list(tmp_path.glob("*.partial"))
