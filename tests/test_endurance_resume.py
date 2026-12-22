import hashlib
import json

import pytest
from scripts.study_endurance import completed_segments


def test_restart_credits_only_verified_distinct_runs(tmp_path):
    segment = tmp_path / "segment-0001"
    segment.mkdir()
    (tmp_path / "segment-0002").mkdir()
    digest = hashlib.sha256(b"example").hexdigest()
    for name in ("metrics.jsonl", "session-audit.json"):
        (segment / name).write_bytes(b"example")
    receipt = {
        "collection": {
            "run": "test-run",
            "status": "stopped",
            "requested_elapsed_s": 60,
            "elapsed_including_stop_s": 60.2,
        },
        "package": {"archive_sha256": "runtime", "diagnostics": {"build_commit": "pin"}},
        "audit": {"status": "passed", "report_sha256": digest, "audit_archive_sha256": "audit"},
        "metrics_sha256": digest,
    }
    (segment / "receipt.json").write_text(json.dumps(receipt))
    args = (tmp_path, "pin", "runtime", "audit")
    assert [r["seconds"] for r in completed_segments(*args)] == [60]
    with pytest.raises(ValueError, match="release"):
        completed_segments(tmp_path, "other", "runtime", "audit")
    (segment / "metrics.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="metrics"):
        completed_segments(*args)
    (segment / "metrics.jsonl").write_bytes(b"example")
    duplicate = tmp_path / "segment-0003"
    duplicate.mkdir()
    for f in segment.iterdir():
        (duplicate / f.name).write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        completed_segments(*args)
