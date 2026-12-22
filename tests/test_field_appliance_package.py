import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_preflight_executes_convolution_and_checks_provider(tmp_path):
    import onnxruntime
    from scripts.build_jetson_bundle import build_probe_model

    fixture = tmp_path / "fixture.onnx"
    build_probe_model(fixture)
    path = ROOT / "deploy/jetson/check-platform.py"
    spec = importlib.util.spec_from_file_location("check_platform", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.inference_probe(onnxruntime, fixture, "CPUExecutionProvider")
    assert result["provider"] == "CPUExecutionProvider" and result["nodes"] > 0
    assert result["values"] == [9.0] * 4


def test_offline_bundle_exposes_appliance_and_reversible_activation():
    installer = (ROOT / "deploy/jetson/install-user.sh").read_text()
    assert "field-release.sh" in installer and "check-platform.py" in installer
    unit = (ROOT / "deploy/jetson/reefvision-edge.service").read_text()
    assert "REEFVISION_EDGE_APPLIANCE_CONFIG=" in unit
    assert "LimitNOFILE=" in unit
    assert (ROOT / "deploy/jetson/appliance.example.json").is_file()
