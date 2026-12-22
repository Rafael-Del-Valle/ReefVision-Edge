"""Verify a freshly extracted Windows session auditor on a clean and an altered journal copy."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile


def verify(archive: Path, database: Path, run: str, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    runtime = output / "runtime"
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("The archive failed its CRC check.")
        z.extractall(runtime)
    exe = runtime / "reefvision-edge-session-audit.exe"
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA"}
    }
    env["PATH"] = str(Path(os.environ["SYSTEMROOT"]) / "System32")

    def check(db: Path, label: str, wanted: int) -> dict:
        report = output / f"{label}.json"
        result = subprocess.run(
            [str(exe), str(db), run, "--output", str(report)],
            cwd=runtime,
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        if result.returncode != wanted:
            raise RuntimeError(f"{label}: unexpected exit {result.returncode}: {result.stderr}")
        return json.loads(report.read_bytes())

    good = check(database, "original", 0)
    damaged = output / "altered.sqlite3"
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(damaged)) as copy:
            src.backup(copy)
            row = copy.execute(
                "SELECT id,counts FROM field_observations WHERE run=? "
                "AND counts IS NOT NULL ORDER BY id LIMIT 1",
                (run,),
            ).fetchone()
            changed = json.loads(row[1])
            changed[0] += 1
            copy.execute(
                "UPDATE field_observations SET counts=? WHERE id=?", (json.dumps(changed), row[0])
            )
            copy.commit()
    bad = check(damaged, "altered", 1)
    after = check(database, "original-again", 0)
    if (
        after != good
        or good["status"] != "passed"
        or not any("workbook counts differ" in error for error in bad["errors"])
    ):
        raise ValueError("Unexpected reconciliation result.")
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    receipt = {
        "archive": archive.name,
        "sha256": digest,
        "source": json.loads((runtime / "SOURCE.json").read_bytes()),
        "run": run,
        "fresh_extraction": True,
        "path": "Windows System32 only",
        "exit_codes": [0, 1, 0],
        "original_reports_identical": True,
        "workbook_rows": good["workbook_rows"],
        "decoded_frames": good["decoded_frames"],
        "segments": len(good["segments"]),
        "altered_copy_errors": bad["errors"],
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.archive.resolve(), args.database.resolve(), args.run, args.output.resolve())
