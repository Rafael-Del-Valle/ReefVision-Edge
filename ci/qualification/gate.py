"""Offline qualification checks. Reads committed input identities and locally manufactured outputs."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import zipfile

BASE = json.loads(Path(__file__).with_name("baseline.json").read_bytes())
NAME = BASE["product"]
VERSION = BASE["version"]


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args])


def source(revision):
    require(git("rev-parse", "HEAD").decode().strip() == revision, "Different checkout")
    require(not git("status", "--porcelain", "--untracked-files=normal"), "Use a clean checkout")
    require(git("rev-parse", "--is-shallow-repository").strip() == b"false", "Fetch reviewed history")
    files = git("ls-files", "-z").decode().split("\0")
    legacy = {".github/workflows/publish-approved-1.0.1-1.0.2.yml",
              ".github/workflows/publish-windows-downloader.yml"}
    require(legacy.isdisjoint(files), "Exclude legacy publisher workflows before enabling Actions")
    require(not any(re.search(r"(?i)(?:^|/)(?:\.env|id_rsa|[^/]*\.(?:pfx|p12|pt|pth|safetensors|engine|db|sqlite3?|msi|cab))$", p)
                    for p in files), "Review private, weight or installer files in tracked source")
    for name, expected in BASE["source_input_sha256"].items():
        actual = hashlib.sha256(git("show", "HEAD:" + name)).hexdigest()
        require(actual == expected, "Requalify changed dependency input " + name)
    print("Pinned source inputs agree. Advisory baseline UTC", BASE["osv_checked_utc"])
    for row in BASE["historical_matches"]:
        print("Previously reviewed match", row["package"], row["version"], len(row["ids"]))


def environment(profile):
    require(sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32, "Require CPython 3.12 x64")
    expected = BASE["manufacturing_environments"][profile]
    actual = {}
    for d in importlib.metadata.distributions():
        name = re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower()
        if name.startswith("reefvision"):
            continue
        require(name not in actual, "Duplicate distribution in manufacturing environment")
        actual[name] = d.version
    require(expected == actual, "Manufacturing packages drifted. Review exact environment against baseline.json")


def media(folder, revision):
    folder = folder.resolve(strict=True)
    prov = json.loads((folder / "build-provenance.json").read_bytes())
    require(prov["source_commit"] == revision and prov["version"] == VERSION, "Wrong provenance")
    if NAME == "ReefVision":
        target = "ReefVision_" + VERSION + "_x64_en-US.msi"
        expected = {target} | {f"rv{i}.cab" for i in range(1, 7)}
        require(prov["source_tree_clean"] and prov["msi_verified"], "Unverified MSI")
        records = {r["name"]: r["sha256"] for r in prov["files"] if r["name"].endswith((".msi", ".cab"))}
        require(set(records) == expected, "Incorrect MSI or cabinets in build record")
        require(digest(folder / "components.cdx.json") == prov["sbom"]["sha256"], "SBOM digest mismatch")
    else:
        edge = NAME == "ReefVision-Edge"
        target = ("ReefVision-Edge-" + VERSION + "-windows-x64.msi" if edge else
                  "ReefVision-Synthesis-Research-Edition_" + VERSION + "_x64.msi")
        expected = {target}
        require(prov["msi"] == target, "MSI label mismatch")
        records = {target: prov["msi_sha256" if edge else "sha256"]}
        key = "webview2_prerequisite_sha256" if edge else "webview_sha256"
        require(prov[key] == BASE["webview_sha256"], "Unexpected WebView2 prerequisite")
        if edge:
            require(prov["converter_source_commit"] == BASE["converter_commit"], "Unreviewed converter")
            for profile in ("cpu", "cuda"):
                name = target[:-4] + "-" + profile + ".zip"
                rec = prov["windows_profiles"][profile]
                require(rec["archive"] == name, "Unexpected portable filename")
                records[name] = rec["sha256"]
                with zipfile.ZipFile(folder / name) as z:
                    info = json.loads(z.read("runtime-profile.json"))
                    require(info["build_commit"] == revision and info["runtime_profile"] == profile,
                            "Portable ABI identity mismatch")
                    require(not z.testzip(), "Portable archive CRC failure")
    actual = {p.name for p in folder.iterdir() if p.suffix.lower() in (".msi", ".cab")}
    require(actual == expected, "Unexpected installer files")
    lines = []
    for name in sorted(records):
        p = folder / name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size > 0, "Missing artifact")
        require(p.resolve().parent == folder and p.stat().st_size < 2**31, "Bad location or asset size")
        if name.endswith(".msi"):
            with p.open("rb") as stream:
                require(stream.read(8) == bytes.fromhex("d0cf11e0a1b11ae1"), "Bad MSI container")
        if name.endswith(".cab"):
            with p.open("rb") as stream:
                require(stream.read(4) == b"MSCF", "Bad cabinet container")
        value = digest(p)
        require(value == records[name].lower(), "Digest mismatch " + name)
        lines.append(value + "  " + name)
    output = folder / "QUALIFICATION-SHA256.txt"
    with output.open("x", encoding="ascii", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    require(output.read_text("ascii").splitlines() == lines, "Checksum write failure")
    print("Verified local files", len(lines), "Publication remains disabled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["source", "environment", "media"])
    parser.add_argument("identity")
    parser.add_argument("--folder", type=Path)
    arguments = parser.parse_args()
    if arguments.action == "source":
        source(arguments.identity)
    elif arguments.action == "environment":
        environment(arguments.identity)
    else:
        require(arguments.folder is not None, "Supply an installer folder")
        media(arguments.folder, arguments.identity)
