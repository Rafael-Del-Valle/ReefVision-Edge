import json

import pytest

from reefvision_edge.db import Database
from reefvision_edge.field_controls import FieldSwitchPreferences, save_field_switch_preferences


def test_physical_expander_requires_matching_commissioned_wiring(tmp_path, monkeypatch):
    from reefvision_edge.jetson_controls import ControlConfig, require_commissioned_wiring

    cfg = ControlConfig(adapter="mcp23017", switch_pin=4, leds={"green": 2})
    monkeypatch.delenv("REEFVISION_EDGE_MCP23017_WIRING", raising=False)
    with pytest.raises(OSError, match="commissioned"):
        require_commissioned_wiring(cfg)
    record = tmp_path / "wiring.json"
    monkeypatch.setenv("REEFVISION_EDGE_MCP23017_WIRING", str(record))
    record.write_text(json.dumps({"bus": 1, "address": 32, "switch_pin": 4, "leds": {"green": 3}}))
    with pytest.raises(OSError, match="mismatch"):
        require_commissioned_wiring(cfg)
    record.write_text(json.dumps({"bus": 1, "address": 32, "switch_pin": 4, "leds": {"green": 2}}))
    require_commissioned_wiring(cfg)


class Station:
    def __init__(self, db):
        self.j = type("Journal", (), {"db": db})()
        self.active = {}
        self.calls = []

    def start(self, pid, logging_enabled=True):
        self.calls.append(("start", pid, logging_enabled))
        self.active["r"] = {"run": {"project_id": pid}, "logging": logging_enabled, "states": {}}
        return {"id": "r"}

    def stop(self, rid):
        self.calls.append(("stop", rid))
        self.active.pop(rid)

    def set_logging(self, rid, enabled):
        self.calls.append(("logging", enabled))
        self.active[rid]["logging"] = enabled


@pytest.fixture
def station(tmp_path):
    db = Database(tmp_path / "station.db")
    db.initialize()
    return Station(db)


def test_latching_switch_debounce_and_safe_cleanup(station):
    from reefvision_edge.jetson_controls import Controller

    controller = Controller(station)
    controller.configure(dict(enabled=True, project_id="p", adapter="simulated", switch_pin=4))
    controller.poll(100.0)
    controller.poll(101.0)
    controller.simulate(True)
    controller.poll(102.0)
    controller.simulate(False)
    controller.poll(102.05)
    controller.simulate(True)
    controller.poll(103.0)
    controller.poll(103.3)
    controller.poll(104.0)
    assert station.calls == [("start", "p", True)]
    assert controller.status()["led"] == "recording"
    controller.simulate(False)
    controller.poll(105.0)
    controller.poll(105.3)
    assert station.calls[-1] == ("stop", "r")
    controller.close()


def test_logging_only_keeps_inference_and_thermal_guard_requires_cooling(station):
    from reefvision_edge.jetson_controls import Controller

    save_field_switch_preferences(station.j.db, FieldSwitchPreferences(mode="logging_only"))
    temp = [48.0]
    ctrl = Controller(station, temperature=lambda: temp[0])
    ctrl.configure(
        dict(enabled=True, project_id="p", adapter="simulated", switch_pin=4, thermal_stop_c=85)
    )
    ctrl.poll(10.0)
    ctrl.poll(11.0)
    assert station.calls == [("start", "p", False)]
    ctrl.simulate(True)
    ctrl.poll(12.0)
    ctrl.poll(13.0)
    assert station.calls[-1] == ("logging", True)
    temp[0] = 86
    ctrl.poll(14.0)
    assert station.calls[-1] == ("stop", "r") and ctrl.status()["led"] == "critical"
    temp[0] = 83
    ctrl.poll(15.0)
    assert len(station.calls) == 3
    temp[0] = 79
    ctrl.poll(16.0)
    assert station.calls[-1] == ("start", "p", True)
    ctrl.close()


def test_settings_restore_and_schedule_window_exits(station):
    from reefvision_edge.jetson_controls import Controller

    ctrl = Controller(station)
    ctrl.configure(
        dict(
            enabled=True,
            project_id="p",
            adapter="off",
            schedule_start="23:00",
            schedule_end="01:00",
            timezone="UTC",
        )
    )
    ctrl.close()
    ctrl = Controller(station)
    ctrl.poll(23 * 3600 + 600)
    ctrl.poll(24 * 3600 + 1800)
    assert station.calls == [("start", "p", True)]
    ctrl.poll(25 * 3600 + 1)
    assert station.calls[-1] == ("stop", "r")
    assert ctrl.status()["led"] == "ready"
    ctrl.close()


def test_local_appliance_runs_once_per_service_and_retains_finished_recordings(
    station, tmp_path, monkeypatch
):
    from reefvision_edge.jetson_controls import Controller

    path = tmp_path / "appliance.json"
    path.write_text(json.dumps({"enabled": True, "project_id": "p", "start_on_boot": True}))
    monkeypatch.setenv("REEFVISION_EDGE_APPLIANCE_CONFIG", str(path))
    ctrl = Controller(station)
    ctrl.poll(100)
    assert station.calls == [("start", "p", True)]
    station.active.clear()  # A finite recording finished or an operator stopped it.
    ctrl.poll(101)
    assert len(station.calls) == 1
    ctrl.configure({"enabled": False})
    assert json.loads(path.read_text())["enabled"] is False
    assert not Controller(station).cfg.enabled


def test_bad_appliance_file_can_be_repaired_without_starting_a_run(station, tmp_path, monkeypatch):
    from reefvision_edge.jetson_controls import Controller

    path = tmp_path / "appliance.json"
    path.write_text("{incomplete")
    monkeypatch.setenv("REEFVISION_EDGE_APPLIANCE_CONFIG", str(path))
    ctrl = Controller(station)
    ctrl.poll(100)
    assert not station.calls and ctrl.status()["led"] == "critical"
    assert ctrl.status()["error"]
    ctrl.configure({"enabled": True, "project_id": "p", "start_on_boot": True})
    ctrl.poll(101)
    assert station.calls == [("start", "p", True)]
    assert not list(tmp_path.glob("*.tmp"))


def test_persistent_start_failure_latches_and_reconfiguration_rearms(station):
    from reefvision_edge.jetson_controls import Controller

    original = station.start
    attempts = []

    def unavailable(*args, **kwargs):
        attempts.append(1)
        raise ValueError("Missing camera source")

    station.start = unavailable
    ctrl = Controller(station)
    config = {"enabled": True, "project_id": "p", "start_on_boot": True}
    ctrl.configure(config)
    for timestamp in range(0, 150, 10):
        ctrl.poll(timestamp)
    assert len(attempts) == 3 and ctrl.status()["fault_latched"]
    station.start = original
    ctrl.configure(config)
    ctrl.poll(151)
    assert station.calls == [("start", "p", True)]


def test_active_levels_and_blink_frequency_are_observable_without_hardware(station):
    from reefvision_edge.jetson_controls import Controller, Expander

    ctrl = Controller(station)
    ctrl.configure(
        {
            "enabled": True,
            "project_id": "p",
            "adapter": "simulated",
            "switch_pin": 2,
            "switch_active_low": False,
            "led_active_low": True,
            "blink_hz": 2,
        }
    )
    ctrl.simulate(True)
    ctrl.poll(10)
    ctrl.poll(11)
    assert ctrl.gpio.values["green"]
    ctrl.poll(11.3)
    assert not ctrl.gpio.values["green"]
    hw = Expander.__new__(Expander)
    hw.cfg = ctrl.cfg
    hw.switch = 4
    hw.reg = lambda _: 4
    assert hw.read() is True
    hw.reg = lambda _: 0
    assert hw.read() is False


def test_unclean_restart_records_last_confirmed_and_next_seen_without_inventing_downtime(station):
    from reefvision_edge.jetson_controls import Controller

    first = Controller(station)
    first.poll(100.0)
    station.active["run-a"] = {"run": {"project_id": "p"}}
    first.poll(104.0)
    station.active.clear()  # Model the old process disappearing before graceful close.
    successor = Controller(station)
    successor.poll(132.0)
    report = successor.history.outages(10)[0]
    assert report["last_confirmed_utc"] == 104.0
    assert report["restart_seen_utc"] == 132.0
    assert report["unobserved_seconds"] == 28.0
    assert report["runs_at_last_confirmation"] == ["run-a"]
    assert report["cause"] == "unknown"
    successor.close()
    third = Controller(station)
    third.poll(150.0)
    assert len(third.history.outages(10)) == 1
