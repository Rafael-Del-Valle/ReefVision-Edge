"""Boot a disposable AArch64 overlay for station service and migration acceptance."""

import argparse
import json
import shutil
import socket
import subprocess
from contextlib import ExitStack
from pathlib import Path


def boot(run, base, qemu, variables, seed, ssh_port, monitor_port):
    qemu, base, variables, seed = [p.resolve(strict=True) for p in (qemu, base, variables, seed)]
    run = run.resolve()
    with ExitStack() as locks:
        for port in (ssh_port, monitor_port):
            sock = locks.enter_context(socket.socket())
            sock.bind(("127.0.0.1", port))
    run.mkdir(parents=True, exist_ok=False)
    overlay, local_vars = run / "station.qcow2", run / "variables.fd"
    subprocess.run(
        [qemu / "qemu-img.exe", "create", "-f", "qcow2", "-F", "qcow2", "-b", base, overlay],
        check=True,
    )
    shutil.copyfile(variables, local_vars)

    def drive(path):
        return str(path).replace(",", ",,")

    command = [
        str(qemu / "qemu-system-aarch64.exe"),
        "-name",
        "ReefVision-Edge-ARM64-Research-QA",
        "-L",
        str(qemu / "share"),
        "-M",
        "virt",
        "-accel",
        "tcg,thread=multi",
        "-cpu",
        "max",
        "-smp",
        "4",
        "-m",
        "4096",
        "-display",
        "none",
        "-serial",
        f"file:{run / 'serial.log'}",
        "-drive",
        f"if=pflash,format=raw,readonly=on,file={drive(qemu / 'share/edk2-aarch64-code.fd')}",
        "-drive",
        f"if=pflash,format=raw,file={drive(local_vars)}",
        "-drive",
        f"file={drive(overlay)},format=qcow2,if=virtio",
        "-drive",
        f"file={drive(seed)},format=raw,if=virtio,readonly=on",
        "-netdev",
        f"user,id=net0,restrict=on,hostfwd=tcp:127.0.0.1:{ssh_port}-:22",
        "-device",
        "virtio-net-pci,netdev=net0",
        "-qmp",
        f"tcp:127.0.0.1:{monitor_port},server=on,wait=off",
    ]
    with (run / "qemu.log").open("wb") as log:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    (run / "machine.json").write_text(
        json.dumps(
            dict(base=str(base), command=command, pid=proc.pid, port=monitor_port), indent=2
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "base", "qemu", "variables", "seed"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("ssh-port", "monitor-port"):
        parser.add_argument("--" + key, type=int, required=True)
    boot(**vars(parser.parse_args()))
