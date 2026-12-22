from __future__ import annotations

import pytest

from reefvision_edge.capture_devices import discover_capture_devices


def test_windows_explicit_probe_offers_working_backends_and_releases_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captures: list[FakeCapture] = []

    class FakeCapture:
        def __init__(self) -> None:
            self.index = -1
            self.backend = -1
            self.released = False
            captures.append(self)

        def set(self, _property: int, _value: float) -> bool:
            return True

        def open(self, index: int, backend: int) -> bool:
            self.index = index
            self.backend = backend
            return self.index == 0

        def isOpened(self) -> bool:
            return self.index == 0

        def read(self):  # type: ignore[no-untyped-def]
            return self.index == 0, object()

        def release(self) -> None:
            self.released = True

    monkeypatch.setattr("reefvision_edge.capture_devices.platform.system", lambda: "Windows")
    monkeypatch.setattr("reefvision_edge.capture_devices.cv2.VideoCapture", FakeCapture)

    devices = discover_capture_devices(max_devices=2)

    assert [(item.id, item.index, item.backend) for item in devices] == [
        ("camera:msmf:0", 0, "Media Foundation"),
        ("camera:dshow:0", 0, "DirectShow"),
    ]
    assert devices[0].label == "Camera 1 (Media Foundation)"
    assert all(capture.released for capture in captures)


def test_capture_discovery_is_empty_on_unsupported_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("reefvision_edge.capture_devices.platform.system", lambda: "Darwin")

    assert discover_capture_devices() == []


def test_windows_inventory_uses_driver_names_without_opening_devices(monkeypatch):
    import reefvision_edge.windows_camera_inventory as mf

    monkeypatch.setattr("reefvision_edge.capture_devices.platform.system", lambda: "Windows")
    monkeypatch.setattr(mf, "camera_names", lambda: ["Microscope camera", "USB video bridge"])
    monkeypatch.setattr(
        "reefvision_edge.capture_devices.cv2.VideoCapture",
        lambda: pytest.fail("opened a driver while enumerating"),
    )
    assert [(d.id, d.label) for d in discover_capture_devices(probe=False)] == [
        ("camera:msmf:0", "Microscope camera (Media Foundation)"),
        ("camera:msmf:1", "USB video bridge (Media Foundation)"),
    ]
