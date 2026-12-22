from reefvision_edge.db import Database
from reefvision_edge.field_journal import Journal, Project


def test_paused_schedule_survives_restart_and_clock_reversal(tmp_path):
    db = Database(tmp_path / "station.sqlite3")
    db.initialize()
    j = Journal(db)
    project = j.save(
        Project(
            name="Study",
            excel_dir=str(tmp_path),
            video_dir=str(tmp_path),
            logging_seconds=1,
            cameras=[{"id": "cam", "name": "A", "source_id": "file"}],
        )
    )
    run = j.begin(project["id"], {"cam": ["animal"]}, now=1000, logging_enabled=False)
    rid = run["id"]
    j.tick(rid, 1005)
    assert not j.observations(rid)
    j.logging(rid, True, 1005)
    j.observe(rid, "cam", 1, 1005.9, [0])
    j.logging(rid, False, 1007.2)
    j.tick(rid, 1010)
    assert [r["counts"] for r in j.observations(rid)] == [[0], None]
    restarted = Journal(db)
    restarted.logging(rid, True, 1004)
    restarted.tick(rid, 1006)
    restarted.tick(rid, 1008.5)
    restarted.logging(rid, False, 1008.6)
    assert [(r["slot"], r["counts"]) for r in j.observations(rid)] == [
        ("6", [0]),
        ("7", None),
        ("8", None),
    ]
    with restarted.connection() as c:
        assert [
            tuple(r)
            for r in c.execute(
                "SELECT first_slot,last_slot FROM field_log_windows WHERE run=? ORDER BY sequence",
                (rid,),
            )
        ] == [(6, 7), (8, 8)]
