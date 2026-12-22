import pytest

from reefvision_edge.compute import ComputeDeviceError, resolve_compute


def test_tensor_rt_explicit_mode_requires_registered_provider(monkeypatch):
    monkeypatch.setattr("reefvision_edge.compute.preload_nvidia_runtime", lambda: None)
    monkeypatch.setattr(
        "reefvision_edge.compute.ort.get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    with pytest.raises(ComputeDeviceError, match="TensorRT"):
        resolve_compute("tensorrt")


def test_tensor_rt_order_reports_fallback_nodes_separately(monkeypatch):
    monkeypatch.setattr("reefvision_edge.compute.preload_nvidia_runtime", lambda: None)
    monkeypatch.setattr("reefvision_edge.compute.detect_nvidia_device", lambda: "engineering GPU")
    monkeypatch.setattr(
        "reefvision_edge.compute.ort.get_available_providers",
        lambda: ["CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider"],
    )
    assert resolve_compute("tensorrt").providers == (
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    )
