from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class CaptureDevice:
    id: str
    label: str
    index: int
    backend: str
    available: bool = True


def discover_capture_devices(max_devices: int = 8, *, probe: bool = True) -> list[CaptureDevice]:
    if platform.system() == "Linux":
        paths = sorted(p for p in Path("/dev").glob("video[0-9]*") if p.name[5:].isdigit())
        linux_devices = []
        for path in sorted(paths, key=lambda p: int(p.name[5:]))[: max(0, max_devices)]:
            try:
                label = (Path("/sys/class/video4linux") / path.name / "name").read_text().strip()
            except OSError:
                label = ""
            linux_devices.append(
                CaptureDevice(
                    str(path), f"{label or 'V4L2 device'} ({path.name})", int(path.name[5:]), "V4L2"
                )
            )
        return linux_devices
    if platform.system() != "Windows":
        return []
    if max_devices < 1:
        return []
    if not probe:
        from reefvision_edge.windows_camera_inventory import camera_names

        try:
            names = camera_names()
        except OSError:
            return []
        return [
            CaptureDevice(f"camera:msmf:{i}", f"{name} (Media Foundation)", i, "Media Foundation")
            for i, name in enumerate(names[:max_devices])
        ]
    backends = (
        ("msmf", "Media Foundation", cv2.CAP_MSMF),
        ("dshow", "DirectShow", cv2.CAP_DSHOW),
    )
    devices: list[CaptureDevice] = []
    for index in range(max_devices):
        for backend_id, backend_name, backend_value in backends:
            capture = cv2.VideoCapture()
            try:
                capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 500)
                capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 500)
                capture.open(index, backend_value)
                readable, _ = capture.read() if capture.isOpened() else (False, None)
                if not readable:
                    continue
                devices.append(
                    CaptureDevice(
                        id=f"camera:{backend_id}:{index}",
                        label=f"Camera {index + 1} ({backend_name})",
                        index=index,
                        backend=backend_name,
                    )
                )
            finally:
                capture.release()
    return devices
