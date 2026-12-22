import json
import sqlite3

import pytest
from openpyxl import load_workbook


def test_workbook_preserves_order_zero_missing_and_literal_text(tmp_path):
    from scripts.export_scientific_workbook import export

    database = tmp_path / "station.sqlite3"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE field_runs(id,project_id,started,ended,status,config,mappings);
            CREATE TABLE field_observations(id,run,camera,slot,ts,frame,counts);
            INSERT INTO field_observations VALUES(1,'run','c','1',1.0,'1','[0,2]');
            INSERT INTO field_observations VALUES(2,'run','c','2',2.0,NULL,NULL);
        """)
        db.execute(
            "INSERT INTO field_runs VALUES (?,?,?,?,?,?,?)",
            (
                "run",
                "project",
                0.0,
                3.0,
                "stopped",
                json.dumps({"name": "=1+2", "cameras": [{"id": "c", "name": "View"}]}),
                json.dumps({"c": ["=literal", "coral"]}),
            ),
        )
    out = tmp_path / "report.xlsx"
    export(database, "run", out)
    with out.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True)
        assert workbook.sheetnames == ["Session Summary", "Observations", "Class Counts"]
        assert workbook["Session Summary"]["B2"].value == "=1+2"
        assert workbook["Session Summary"]["B2"].data_type == "s"
        observation = list(workbook["Observations"].values)
        assert [row[-1] for row in observation[1:]] == ["Observed", "Missing"]
        counts = workbook["Class Counts"].iter_rows(min_row=2, max_col=6, values_only=True)
        assert [(row[-2], row[-1]) for row in counts] == [
            ("=literal", 0),
            ("coral", 2),
            ("=literal", None),
            ("coral", None),
        ]
        workbook.close()
    with pytest.raises(FileExistsError):
        export(database, "run", out)
    other = tmp_path / "bad.xlsx"
    with pytest.raises(ValueError, match="Unknown"):
        export(database, "absent", other)
    assert not other.exists()
