import json
from pathlib import Path

import pytest

from reefvision_edge.db import Database
from reefvision_edge.field_journal import Journal, Project


def test_named_folder_writes_unique_start_provenance_and_rejects_missing_drive(tmp_path: Path):
    root = tmp_path / "Station studies"
    root.mkdir()
    db = Database(tmp_path / "station.sqlite")
    db.initialize()
    journal = Journal(db)
    p = journal.save(
        Project(
            name="Night observations",
            project_dir=str(root),
            cameras=[dict(id="a", name="Camera A", source_id="vid")],
            excel_dir=str(tmp_path),
            video_dir=str(tmp_path),
        )
    )
    run = journal.begin(
        p["id"], {"a": ["Open", "Closed"]}, now=1740000000.5, pins={"a": {"model_sha256": "d" * 64}}
    )

    def manifest(r):
        return root / f"reefvision-session-{r['id']}" / "session.json"

    data = json.loads(manifest(run).read_bytes())
    assert (data["project_id"], data["run_id"]) == (p["id"], run["id"])
    assert data["settings"]["pins"]["a"]["model_sha256"] == "d" * 64
    assert data["started_unix_utc"] == 1740000000.5
    assert data["classes"]["a"] == ["Open", "Closed"]
    assert data["settings"]["runtime"]["python"]
    journal.finish(run["id"], "stopped")
    next_run = journal.begin(p["id"], {})
    assert manifest(next_run).exists() and manifest(run).exists()
    journal.finish(next_run["id"], "stopped")
    root.rename(tmp_path / "unmounted")
    with pytest.raises(ValueError, match="unavailable"):
        journal.begin(p["id"], {})
    assert not journal.runs(active=True)
