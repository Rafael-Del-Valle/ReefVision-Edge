"""Offline, read-only validation. No authentication, tagging or upload capability."""

import argparse
import hashlib
import json
import re
from pathlib import Path

APP = "ReefVision-Edge"
VERSION = "1.0.1"
COMMIT = "919286bb2fbd9fdbef9cb098ff5122320a5df7aa"
REQUIRED = [
    "DEVELOPMENT-STATUS.md",
    "RELEASE-READINESS.md",
    "SECURITY-REGISTER.md",
    "LICENSE-AND-REDISTRIBUTION.md",
    "BENCHMARK-RESULTS.md",
    "INSTALLER-INVENTORY.md",
    "BUILD-INSTRUCTIONS.md",
    "KNOWN-LIMITATIONS.md",
    "OWNER-ACTIONS.md",
    "GITHUB-RELEASE-DRAFT.md",
    "RELEASE-NOTES.md",
    "THIRD-PARTY-NOTICES.md",
    "docs/index.html",
    "SBOM/components.cdx.json",
    "license-inventory.csv",
    "SIGNING.md",
    "SOURCE-PRIVACY.md",
    "HARDWARE-COMPATIBILITY.md",
    "CITATION.cff",
    "guest-records.json",
    "SBOM/LICENSE-TEXTS.txt",
]
GATES = [
    "qualification",
    "security",
    "redistribution",
    "source_privacy",
    "scientific_claims",
    "hardware_scope",
    "owner_approval",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def inspect(root, proof=None, proof_digest=None):
    index = read(root / "release.json")
    require(
        [index[k] for k in ("application", "version", "commit")] == [APP, VERSION, COMMIT],
        "Wrong product, version or tested commit",
    )
    require(
        index["publish"] is False and index["upload_assets"] == [], "Snapshot must remain private"
    )
    require(
        index.get("qualification") is True and all(index.get(k) is False for k in GATES[1:]),
        "Unexpected historical gate state",
    )
    guest = read(root / "guest-records.json")
    require(
        guest["commit"] == COMMIT
        and [x["role"] for x in guest["guests"] if x["status"] == "passed"] == ["clean", "upgrade"],
        "Missing guest evidence",
    )
    for n in REQUIRED:
        require(
            (root / n).is_file() and (root / n).stat().st_size > 0, "Required file missing " + n
        )
    sb = read(root / "SBOM/components.cdx.json")
    require(
        sb.get("bomFormat") == "CycloneDX" and len(sb.get("components", [])) > 0,
        "Missing component inventory",
    )
    expected = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, n = line.split("  ", 1)
        p = root / n
        require(
            p.resolve().is_relative_to(root.resolve()) and n not in expected and p.is_file(),
            "Invalid inventory path",
        )
        require(re.fullmatch("[0-9a-f]{64}", digest) and sha(p) == digest, "Changed content " + n)
        expected[n] = digest
    require(
        set(expected)
        == {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and p != root / "SHA256SUMS.txt"
        },
        "Incomplete inventory",
    )
    pins = {
        "ReefVision-Edge-1.0.1-session-audit-windows-x64.zip": "91a5d55bf7f92fc4786c39123f3fa4a27f42142b7cdf8664d8f2f10928cb5fa1",
        "ReefVision-Edge-1.0.1-windows-x64-cpu.zip": "c7fed1bb6a951d6bba2c1715d7ab1bcb996c815e46d640f3ab9bacbbc977002d",
        "ReefVision-Edge-1.0.1-windows-x64-cuda.zip": "e3764bebec8a5a6d8ec9c19dab56eed057d68fddf47a2ac3504e9a9d74d5ae2a",
        "ReefVision-Edge-1.0.1-windows-x64.msi": "86398fc376989e72609275c987ea0b8267f8a2044f207ca2d78ab18a3a6c349b",
        "ReefVision-Edge-v1.0.1-jetson-deployment-919286bb2fbd.zip": "9836b4703e129210085dc4cc6fe7a3f2fb6e019c81c865dacb045e61d7b0816f",
        "ReefVision-Edge-v1.0.1-linux-aarch64-cp312-919286bb2fbd.zip": "2d2f2193c5dbffbf105f09b0efef03b7eebd70e4daad957a82c40afcbf3b7fa2",
    }
    require(
        len(pins) == len(index["media"])
        and pins == {r["file"]: r["sha256"] for r in index["media"]},
        "Wrong media identity",
    )
    for item in index["media"]:
        require(
            (root / "Media-HOLD" / item["file"]).stat().st_size == item["bytes"], "Size mismatch"
        )
    require(
        guest["sha256"] == "86398fc376989e72609275c987ea0b8267f8a2044f207ca2d78ab18a3a6c349b",
        "Wrong test media",
    )
    require({p.name for p in (root / "Media-HOLD").iterdir()} == set(pins), "Unlisted media")
    for f, h in pins.items():
        require(
            expected.get("Media-HOLD/" + f) == h
            and (root / "Media-HOLD" / f).stat().st_size < 2**31,
            "Media failed " + f,
        )
    if APP == "ReefVision":
        require(
            index["components"] == None
            and len(index["components"]) == 7
            and index["combined"] == None,
            "Missing cabinet or wrong combined digest",
        )
        import zipfile, tempfile

        with tempfile.TemporaryFile() as z:
            h = hashlib.sha256()
            for part in sorted((root / "Media-HOLD").glob("*.zip.00?")):
                with part.open("rb") as f:
                    while block := f.read(2**20):
                        h.update(block)
                        z.write(block)
            require(h.hexdigest() == index["combined"], "Reassembly mismatch")
            with zipfile.ZipFile(z) as archive:
                for name, record in index["components"].items():
                    match = [n for n in archive.namelist() if Path(n).name == name]
                    require(len(match) == 1, "Installer component missing or duplicated")
                    with archive.open(match[0]) as f:
                        require(
                            hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"],
                            "Corrupt MSI or cabinet",
                        )
    if proof is not None:
        require(proof_digest and sha(proof) == proof_digest, "Untrusted external record")
        record = read(proof)
        require(
            record.get("commit") == COMMIT
            and record.get("version") == VERSION
            and record.get("application") == APP,
            "Approval identity",
        )
        require(record.get("inventory") == sha(root / "SHA256SUMS.txt"), "Approval inventory")
        for k in GATES:
            require(record.get(k) is True and index.get(k) is True, "Closed gate " + k)
    return "Local integrity verified. No publication action."


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--approval", type=Path)
    p.add_argument("--approval-sha256")
    args = p.parse_args()
    print(inspect(args.root, args.approval, args.approval_sha256))
