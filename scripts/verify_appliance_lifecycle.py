"""Bind the offline ARM64 service observations to the exact shipped station and board archives."""

import argparse
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_file(root, name):
    return json.loads((root / name).read_bytes())


def archive_identity(path):
    expected = path.with_suffix(".zip.sha256").read_text().split()[0]
    assert digest(path) == expected
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": expected}


def verify(runtime, board, field):
    station, board_archive = archive_identity(runtime), archive_identity(board)
    with zipfile.ZipFile(runtime) as archive:
        members = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in archive.read("SHA256SUMS").decode().splitlines()
        }
        assert set(members) | {"SHA256SUMS"} == set(archive.namelist())
        for name, expected in members.items():
            with archive.open(name) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
        commit = archive.read("SOURCE-COMMIT").decode().strip()
        (app_wheel,) = [name for name in members if name.startswith("wheels/reefvision_edge-")]
        with zipfile.ZipFile(io.BytesIO(archive.read(app_wheel))) as wheel:
            base = "reefvision_edge/static/"
            index = wheel.read(base + "index.html").decode()
            (asset,) = re.findall(r'<script[^>]+src="(/[^"]+\.js)"', index)
            static = hashlib.sha256(wheel.read(base + asset.lstrip("/"))).hexdigest()
    with zipfile.ZipFile(board) as kit:
        board_manifest = json.loads(kit.read("jetson-deployment.json"))
        assert board_manifest["source_commit"] == commit
        assert board_manifest["runtime_sha256"] == station["sha256"]
        with kit.open(board_manifest["runtime"]) as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == station["sha256"]
    installed = json_file(field, "installed.json")
    watchdog = json_file(field, "watchdog.json")
    reset = json_file(field, "power-recovery.json")
    hardware = json_file(field, "board-check.json")
    platform = json_file(field, "platform.json")
    before = json_file(field, "before-reset.json")
    old, restored = [json_file(field, f"rollback-{name}.json") for name in ("old", "restored")]
    assert installed["dashboard_javascript_sha256"] == static
    assert installed["observations"] == installed["camera"]["inference_frames"] > 0
    for kind in ("_raw_", "_annotated_"):
        assert (
            sum(v["decoded"] for v in installed["videos"] if kind in v["filename"])
            == installed["camera"]["capture_frames"]
        )
    assert (
        installed["switch"]["recorded_frames"] > 0
        and installed["switch"]["stop_status"] == "stopped"
    )
    assert "Type=notify" in installed["systemd_after_restart"]
    assert watchdog["previous_status"] == "interrupted" and watchdog["successor_inferences"] > 0
    assert reset["previous_status"] == "interrupted" and reset["successor_frames"] > 0
    assert reset["service_start_monotonic_us"] < reset["first_login_monotonic_us"]
    assert reset["old_boot"] != reset["new_boot"] and reset["linger"] == "yes"
    assert reset["outage"]["unobserved_seconds"] > 0 and reset["outage"]["cause"] == "unknown"
    assert reset["archived_clips"] == before["clips"]
    assert old["health"]["version"] == "0.3.0" and restored["health"]["version"] == "1.0.0"
    assert old["runs"] == restored["runs"]
    assert restored["runs"][before["legacy"]]["sha256"] == before["old_workbook"]["sha256"]
    assert platform["passed"] and platform["arch"] == "aarch64"
    assert not hardware["passed"] and hardware["board"] is None and hardware["failures"]
    return dict(
        source_commit=commit,
        runtime=station,
        board=board_archive,
        wheel=app_wheel,
        wheel_sha256=members[app_wheel],
        member_count=len(members),
        wheel_count=sum(name.endswith(".whl") for name in members),
        served_dashboard_sha256=static,
        observation=installed,
        watchdog=watchdog,
        virtual_reset=reset,
        restored=restored,
        rolled_back=old,
        cpu_preflight=platform,
        board_preflight=hardware,
        physical_jetson_tested=False,
        physical_gpio_tested=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "board", "field", "receipt"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = verify(args.runtime, args.board, args.field)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(
        f"Verified ARM64 installation, rollback, headless recovery and board package {args.receipt}"
    )
