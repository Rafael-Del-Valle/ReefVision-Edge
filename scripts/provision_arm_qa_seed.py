"""Create local NoCloud media commissioning an isolated station user for headless QA."""

import argparse
import io
from pathlib import Path

import pycdlib


def create(output, key):
    if output.exists():
        raise ValueError("Use a fresh provisioning image")
    public = key.read_text(encoding="ascii").split()
    if len(public) < 2 or public[0] != "ssh-ed25519":
        raise ValueError("Expected a public Ed25519 SSH key")
    data = (
        "#cloud-config\npreserve_hostname: true\nssh_deletekeys: false\n"
        "ssh_genkeytypes: []\nssh_pwauth: false\ndisable_root: true\n"
        "users:\n  - name: station\n    shell: /bin/bash\n    lock_passwd: true\n"
        f"    ssh_authorized_keys:\n      - {public[0]} {public[1]}\n"
        "runcmd:\n  - [loginctl, enable-linger, station]\n"
    )
    disk = pycdlib.PyCdlib()
    disk.new(interchange_level=3, vol_ident="CIDATA", joliet=3, rock_ridge="1.09")
    for name, content, iso_name in (
        ("user-data", data, "USERDATA"),
        ("meta-data", "instance-id: reefvision-field-research-qa-1\n", "METADATA"),
    ):
        raw = content.encode("utf8")
        disk.add_fp(
            io.BytesIO(raw),
            len(raw),
            iso_path="/" + iso_name + ".;1",
            rr_name=name,
            joliet_path="/" + name,
        )
    disk.write(str(output))
    disk.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    args.add_argument("--public-key", required=True, type=Path)
    options = args.parse_args()
    create(options.output, options.public_key)
