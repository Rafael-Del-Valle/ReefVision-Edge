from pathlib import Path
import runpy


def test_board_thermal_and_installed_packages(tmp_path):
    board = runpy.run_path(str(Path(__file__).parents[1] / "deploy/jetson/check-platform.py"))
    zone = tmp_path / "sys/class/thermal/thermal_zone0"
    zone.mkdir(parents=True)
    (zone / "type").write_text("GPU")
    (zone / "temp").write_text("48500")
    status = tmp_path / "var/lib/dpkg/status"
    status.parent.mkdir(parents=True)
    status.write_text(
        "Package: nvidia-jetpack\nStatus: install ok installed\nVersion: 9.0-fixture\n\n"
        "Package: libnvinfer10\nStatus: deinstall ok config-files\nVersion: 0.1\n"
    )
    sample = board["board_evidence"](tmp_path)
    assert sample["packages"] == {"nvidia-jetpack": "9.0-fixture"}
    assert sample["thermal_c"] == {"thermal_zone0:GPU": 48.5}
    (zone / "temp").write_text("unavailable")
    assert board["board_evidence"](tmp_path)["thermal_c"] == {}
