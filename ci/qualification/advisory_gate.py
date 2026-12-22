"""Offline runner policy. Supply review digest from the protected environment."""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def validate(path, revision, trusted):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != trusted:
        raise ValueError("Unreviewed advisory record")
    review = json.loads(payload)
    baseline = Path(__file__).with_name("baseline.json")
    expected = json.loads(baseline.read_bytes())
    if not re.fullmatch("[a-f0-9]{40}", revision) or review["commit"] != revision:
        raise ValueError("Different revision")
    if review["product"] != expected["product"] or review["version"] != expected["version"]:
        raise ValueError("Wrong release")
    if review["baseline_sha256"] != hashlib.sha256(baseline.read_bytes()).hexdigest():
        raise ValueError("Wrong dependency baseline")
    now = datetime.now(timezone.utc)
    if not datetime.fromisoformat(review["checked"]) <= now < datetime.fromisoformat(review["expires"]):
        raise ValueError("Expired or future review")
    if review["unresolved_reachable_high_or_critical"] != []:
        raise ValueError("Blocking advisory")
    if review["approved_private_build"] is not True:
        raise ValueError("No build approval")
    for ecosystem in ("python", "npm", "cargo", "native"):
        if not re.fullmatch("[a-f0-9]{64}", review["reports"][ecosystem]):
            raise ValueError("Review missing for " + ecosystem)
        report = path.with_name(ecosystem + ".json")
        if hashlib.sha256(report.read_bytes()).hexdigest() != review["reports"][ecosystem]:
            raise ValueError("Audit report mismatch")
        if not json.loads(report.read_bytes()):
            raise ValueError("Empty audit report")
    print("Private build review matches this checkout. Distribution remains disabled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("commit")
    parser.add_argument("digest")
    args = parser.parse_args()
    validate(args.review, args.commit, args.digest)
