import gc
import threading
from pathlib import Path
from types import SimpleNamespace

from reefvision_edge.db import Database
from reefvision_edge.field_journal import Journal
from reefvision_edge.field_service import FieldStation


def test_maintenance_reuses_wal_without_blocking_checkpoint(tmp_path):
    path = tmp_path / "test.sqlite3"
    db = Database(path)
    db.initialize()
    journal = Journal(db)
    wal = Path(str(path) + "-wal")
    gc.collect()
    assert not wal.exists()
    samples = []

    def tick(delay):
        assert delay > 0
        with journal.connection() as c:
            assert c.execute("PRAGMA synchronous").fetchone()[0] >= 2
            c.execute("INSERT INTO metadata VALUES(?,?)", (str(len(samples)), "visible"))
        samples.append(wal.exists())
        with journal.connection() as c:
            assert (
                c.execute(
                    "SELECT value FROM metadata WHERE key=?", (str(len(samples) - 1),)
                ).fetchone()[0]
                == "visible"
            )
            assert tuple(c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()) == (0, 0, 0)
        return len(samples) == 3

    station = FieldStation.__new__(FieldStation)
    station.shutdown_event = SimpleNamespace(wait=tick)
    station.j = journal
    station.active = {}
    station.lock = threading.Lock()
    station.automatic = None
    station.maintain()
    assert samples == [True, True, True]
    assert not wal.exists()
