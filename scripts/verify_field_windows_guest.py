"""Bind the Windows guest's serial receipt to the two installers and baseline inventory."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify(guest: Path, kit: Path, media: Path, baseline: Path, previous: Path | None) -> dict:
    raw = json.loads((guest / "result.json").read_text())
    build = json.loads((kit / "build-provenance.json").read_text())
    clean = json.loads(baseline.read_text(encoding="utf-8-sig"))
    backing = Path(json.loads((guest / "guest.json").read_text())["base"])
    assert backing.resolve() == Path(clean["backing_image"]).resolve()
    assert digest(backing) == clean["backing_image_sha256"]
    assert (
        not clean["reefvision_matches"]
        and not clean["matching_program_files_or_user_program_paths"]
    )
    assert raw["status"] == "passed" and not raw["network_adapters"]
    assert raw["source"] == build["source_commit"]
    assert raw["msi_sha256"] == build["msi_sha256"] == digest(kit / build["msi"])
    assert raw["msi_bytes"] == build["msi_bytes"]
    expected = (["prior-install", "upgrade"] if previous else ["install"]) + [
        "operate",
        "uninstall",
        "reinstall",
        "verify",
        "final-uninstall",
    ]
    assert [s["stage"] for s in raw["stages"]] == expected
    results = {}
    for stage in raw["stages"]:
        response = stage["receipt"]
        assert response["success"] and not response["admin"]
        results[stage["stage"]] = response["result"]
    if previous:
        old = json.loads((previous / "build-provenance.json").read_text())
        assert digest(previous / old["msi"]) == old["msi_sha256"] == raw["previous_sha256"]
        version_in_name = re.fullmatch(
            r"ReefVision-Edge-(\d+\.\d+\.\d+)-windows-x64\.msi", old["msi"]
        )
        assert version_in_name
        assert results["prior-install"]["version"] == old.get("version", version_in_name.group(1))
        assert results["prior-install"]["installed_exe_sha256"].lower() == old["launcher_sha256"]
        assert results["upgrade"]["previous_product_code"] != results["upgrade"]["new_product_code"]
    for name in (("upgrade" if previous else "install"), "reinstall"):
        assert results[name]["version"] == build["version"] and results[name]["start_shortcut"]
        assert results[name]["installed_exe_sha256"].lower() == build["launcher_sha256"]
        if "converter_provenance_sha256" in build:
            assert results[name]["installed_backend_sha256"].lower() == build["backend_sha256"]
            assert results[name]["installed_converter_sha256"].lower() == build["converter_sha256"]
    for name in ("uninstall", "final-uninstall"):
        assert results[name]["db_present"] and not results[name]["start_shortcut"]
        assert not results[name]["launcher_present"] and results[name]["registrations"] == 0
    witnessed = {s["name"]: s for s in results["operate"]["journal"]}
    if build["version"] in {
        "1.0.0",
        "1.0.1",
        "1.1.0",
        "1.1.1",
        "1.1.2",
        "1.1.3",
        "1.1.4",
        "1.1.5",
        "1.1.6",
        "1.1.7",
        "1.1.8",
    }:
        edition = witnessed["installed-edition"]
        assert edition["version"] == build["version"]
        label = (
            "Field Optimization Edition"
            if build["version"]
            in {"1.1.0", "1.1.1", "1.1.2", "1.1.3", "1.1.4", "1.1.5", "1.1.6", "1.1.7", "1.1.8"}
            else "Field Research Edition"
        )
        assert edition["footer"] == f"ReefVision Edge v{build['version']} {label}"
    port = witnessed["occupied-port-and-repeat-launch"]
    assert port["assigned_port"] != port["preferred_port"] == 8766
    for name in (
        "installed-shell",
        "installed-deployment-import",
        "generated-source-running",
        "renderer-recovered",
        "background-reattached",
        "workbook-video-finalized",
        "unicode-mjpg-recording",
        "backend-interruption",
        "explicit-shutdown",
    ):
        assert name in witnessed
    assert witnessed["workbook-video-finalized"]["observations_during_recovery"] > 0
    assert witnessed["unicode-mjpg-recording"]["clips"] >= 2
    assert "珊瑚" in witnessed["unicode-mjpg-recording"]["video_dir"]
    assert witnessed["explicit-shutdown"]["service_exited"]
    assert witnessed["backend-interruption"]["status"] == "interrupted"
    if previous:
        prior = results["prior-install"]["prior_study"]
        migrated = witnessed["migrated-predecessor-study"]
        assert all(
            migrated[k] == prior[k] for k in ("run", "project", "workbook", "workbook_sha256")
        )
    assert results["verify"]["journal"][-1]["name"] == "reinstalled-data-intact"
    if "converter_provenance_sha256" in build:
        physical = json.loads((guest / "native-mouse.json").read_bytes())
        assert physical and all(action["score"] > 0.96 for action in physical)
        raw["duplicate_dialog_mouse"] = {
            "accepted_in_guest": True,
            "before": digest(guest / physical[0]["screenshot"]),
            "after": digest(guest / "duplicate-after.png"),
            "clicks": len(physical),
        }
    raw.update(
        iso_sha256=digest(media),
        backing_sha256=clean["backing_image_sha256"],
        baseline_inventory_sha256=digest(baseline),
        qualification="Offline standard-user desktop, native processes and generated fixture",
    )
    return raw


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("guest", "kit", "media", "baseline", "output"):
        args.add_argument(name, type=Path)
    args.add_argument("--previous", type=Path)
    params = vars(args.parse_args())
    output = params.pop("output")
    receipt = verify(**params)
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(f"Verified {len(receipt['stages'])} Windows lifecycle stages.")
