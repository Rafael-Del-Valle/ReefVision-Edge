"""Optional field controller. Physical access is confined to the configured MCP23017 bank."""

from __future__ import annotations

import json
import logging
import os
import socket
import sqlite3
import tempfile
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from reefvision_edge.appliance_history import ServiceHistory
from reefvision_edge.field_controls import load_field_switch_preferences

KEY = "autonomous_controls_v2"
LOG = logging.getLogger(__name__)


class ControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    enabled: bool = False
    project_id: str | None = Field(None, max_length=80)
    start_on_boot: bool = False
    switch_active_low: bool = True
    led_active_low: bool = False
    blink_hz: float = Field(1.0, ge=0.1, le=2.0)
    adapter: Literal["off", "simulated", "mcp23017"] = "off"
    bus: int = Field(1, ge=0, le=255)
    address: int = Field(32, ge=32, le=39)
    switch_pin: int | None = Field(None, ge=0, le=7)
    leds: dict[Literal["red", "yellow", "green", "blue"], int] = Field(default_factory=dict)
    debounce_seconds: float = Field(0.15, ge=0.03, le=3)
    schedule_start: str | None = Field(None, pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    schedule_end: str | None = Field(None, pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    timezone: str = Field("UTC", max_length=100)
    thermal_stop_c: float | None = Field(None, ge=40, le=110)
    thermal_hysteresis_c: float = Field(5, ge=1, le=20)

    @model_validator(mode="after")
    def valid(self) -> ControlConfig:
        pins = list(self.leds.values())
        if self.switch_pin is not None:
            pins.append(self.switch_pin)
        if len(set(pins)) != len(pins) or any(i < 0 or i > 7 for i in pins):
            raise ValueError("Select unique MCP23017 bank A pins in the range 0-7.")
        if self.enabled and not self.project_id:
            raise ValueError("Choose a named project before enabling the controller.")
        if bool(self.schedule_start) != bool(self.schedule_end) or (
            self.schedule_start and self.schedule_start == self.schedule_end
        ):
            raise ValueError("A schedule requires distinct starting and ending wall-clock times.")
        if (
            self.enabled
            and self.adapter == "off"
            and not self.start_on_boot
            and not self.schedule_start
            and self.thermal_stop_c is None
        ):
            raise ValueError("Select start on boot, a schedule, a thermal guard or a switch.")
        if self.adapter == "off" and pins:
            raise ValueError("Select a GPIO adapter before assigning pins.")
        if self.timezone != "UTC":
            try:
                ZoneInfo(self.timezone)
            except (KeyError, ValueError) as exc:
                raise ValueError("Unknown IANA time zone.") from exc
        return self


class SimulatedGPIO:
    level = False

    def __init__(self, config: ControlConfig):
        self.values: dict[str, bool] = {}

    def read(self) -> bool:
        return self.level

    def write(self, values: dict[str, bool]) -> None:
        self.values = values.copy()

    def close(self) -> None:
        self.values = {}


def require_commissioned_wiring(cfg: ControlConfig) -> None:
    """Compare the requested bank with wiring commissioned locally by the station operator."""
    path = os.environ.get("REEFVISION_EDGE_MCP23017_WIRING")
    if not path:
        raise OSError("MCP23017 wiring must be commissioned locally before physical access.")
    expected = cfg.model_dump(
        include={"bus", "address", "switch_pin", "leds", "switch_active_low", "led_active_low"}
    )
    try:
        wiring = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OSError("Cannot read the commissioned MCP23017 wiring record.") from exc
    if isinstance(wiring, dict):
        wiring.setdefault("switch_active_low", True)
        wiring.setdefault("led_active_low", False)
    if wiring != expected:
        raise OSError("MCP23017 configuration mismatch with the commissioned wiring record.")


class Expander:
    """BANK=0 MCP23017 using the locally commissioned input and output polarity."""

    def __init__(self, cfg: ControlConfig):
        if os.name != "posix":
            raise OSError("MCP23017 requires Linux i2c-dev.")
        require_commissioned_wiring(cfg)
        import fcntl

        self.cfg = cfg
        self.file = open(f"/dev/i2c-{cfg.bus}", "r+b", buffering=0)  # noqa: SIM115 -- owned until close()
        self.out = sum(1 << v for v in cfg.leds.values())
        self.switch = 0 if cfg.switch_pin is None else 1 << cfg.switch_pin
        self.mask = self.switch | self.out
        try:
            getattr(fcntl, "ioctl")(self.file.fileno(), 0x0703, cfg.address)  # noqa: B009
            self.saved = {reg: self.reg(reg) for reg in (0x00, 0x0C, 0x14)}
            self.update(0x14, self.out, self.out if cfg.led_active_low else 0)
            self.update(0x0C, self.switch, self.switch if cfg.switch_active_low else 0)
            self.update(0x00, self.mask, self.switch)
        except BaseException:
            self.file.close()
            raise

    def reg(self, reg: int) -> int:
        self.file.write(bytes([reg]))
        data = self.file.read(1)
        if not data:
            raise OSError("MCP23017 read failed.")
        return data[0]

    def update(self, reg: int, mask: int, value: int) -> None:
        prior = self.reg(reg)
        updated = (prior & ~mask) | (value & mask)
        if updated != prior:
            self.file.write(bytes([reg, updated]))

    def read(self) -> bool:
        return bool(self.switch) and (
            bool(self.reg(0x12) & self.switch) != self.cfg.switch_active_low
        )

    def write(self, values: dict[str, bool]) -> None:
        value = sum(1 << pin for color, pin in self.cfg.leds.items() if values.get(color))
        self.update(0x14, self.out, self.out ^ value if self.cfg.led_active_low else value)

    def close(self) -> None:
        try:
            self.update(0x14, self.out, self.out if self.cfg.led_active_low else 0)
            self.update(0x00, self.mask, self.saved[0x00])
            self.update(0x0C, self.switch, self.saved[0x0C])
        finally:
            self.file.close()


def read_thermal() -> float | None:
    values = []
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if any(x in (zone / "type").read_text().lower() for x in ("cpu", "gpu", "soc", "tj")):
                value = int((zone / "temp").read_text()) / 1000
                if -20 <= value <= 130:
                    values.append(value)
        except (ValueError, OSError):
            continue
    return max(values, default=None)


def notify_supervisor(message: str) -> None:
    path = os.getenv("NOTIFY_SOCKET")
    if not path or os.name != "posix":
        return
    try:
        with socket.socket(getattr(socket, "AF_UNIX", 1), socket.SOCK_DGRAM) as sock:
            sock.sendto(message.encode(), "\0" + path[1:] if path.startswith("@") else path)
    except OSError:
        LOG.debug("systemd notification socket unavailable")


class Controller:
    def __init__(self, station: Any, temperature: Callable[[], float | None] = read_thermal):
        self.station = station
        self.history = ServiceHistory(station.j.db)
        self.history_retry_at = 0.0
        self.history_error: str | None = None
        self.temperature = temperature
        self.lock = threading.RLock()
        self.gpio: SimulatedGPIO | Expander | None = None
        self.candidate: bool | None = None
        self.stable: bool | None = None
        self.changed = 0.0
        self.critical = False
        self.mode: str | None = None
        self.error: str | None = None
        self.led = "ready"
        self.last_notify = -1e10
        self.retry_at = 0.0
        self.thermal: float | None = None
        self.started_for_request = False
        self.failures = 0
        configured_path = os.environ.get("REEFVISION_EDGE_APPLIANCE_CONFIG")
        self.config_path = Path(configured_path) if configured_path else None
        raw: str | bytes
        try:
            if self.config_path and self.config_path.exists():
                with self.config_path.open("rb") as source:
                    raw = source.read(65537)
                if len(raw) > 65536:
                    raise ValueError("Appliance configuration exceeds 64 KiB.")
            else:
                with self.station.j.db.connect() as db:
                    row = db.execute("SELECT value FROM metadata WHERE key=?", (KEY,)).fetchone()
                raw = row[0] if row else "{}"
            self.cfg = ControlConfig.model_validate_json(raw)
        except (OSError, ValueError) as exc:
            self.cfg = ControlConfig.model_validate({})
            self.error = f"Cannot load field appliance configuration: {exc}"
            self.led = "critical"
            LOG.error("%s", self.error)

    def configure(self, value: dict[str, Any]) -> dict[str, Any]:
        cfg = ControlConfig.model_validate(value)
        with self.lock:
            if cfg.enabled and hasattr(self.station.j, "get"):
                project = self.station.j.get(cfg.project_id)
                if project.get("archived"):
                    raise ValueError("Select an active project for field monitoring.")
            if cfg.enabled and cfg.adapter == "mcp23017":
                require_commissioned_wiring(cfg)
            if self.config_path:
                with tempfile.NamedTemporaryFile(
                    dir=self.config_path.parent,
                    suffix=".tmp",
                    mode="w",
                    encoding="utf8",
                    delete=False,
                ) as tmp:
                    try:
                        tmp.write(cfg.model_dump_json(indent=2) + "\n")
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    except BaseException:
                        tmp.close()
                        Path(tmp.name).unlink(missing_ok=True)
                        raise
                try:
                    os.replace(tmp.name, self.config_path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            else:
                with self.station.j.db.connect() as db:
                    db.execute(
                        "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
                        (KEY, cfg.model_dump_json()),
                    )
            if self.gpio:
                self.gpio.close()
            self.gpio = None
            self.candidate = self.stable = None
            self.mode = None
            self.retry_at = 0.0
            self.critical = False
            self.started_for_request = False
            self.failures = 0
            self.led = "ready"
            self.error = None
            self.cfg = cfg
            return self.status()

    def simulate(self, level: bool) -> None:
        with self.lock:
            if not self.cfg.enabled or self.cfg.adapter != "simulated":
                raise ValueError("Enable the simulated adapter to set a test switch level.")
            if self.gpio is None:
                self.gpio = SimulatedGPIO(self.cfg)
            assert isinstance(self.gpio, SimulatedGPIO)
            self.gpio.level = level

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "config": self.cfg.model_dump(),
                "led": self.led,
                "switch": self.stable,
                "mode": self.mode,
                "temperature_c": self.thermal,
                "configuration_source": "file" if self.config_path else "database",
                "fault_latched": self.failures >= 3,
                "liveness_write_error": self.history_error,
                "error": self.error,
            }

    def poll(self, now: float) -> None:
        with self.lock:
            if now - self.last_notify >= 3:
                notify_supervisor("READY=1\nWATCHDOG=1")
                self.last_notify = now
            if now >= self.history_retry_at:
                try:
                    self.history.heartbeat(now, tuple(sorted(self.station.active.copy())))
                    self.history_error = None
                except sqlite3.Error as exc:
                    self.history_error = str(exc)
                    self.history_retry_at = now + 10
                    LOG.warning("Could not persist service heartbeat: %s", exc)
            if not self.cfg.enabled or self.failures >= 3 or now < self.retry_at:
                return
            try:
                self.apply(now)
                self.failures = 0
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                self.error = str(exc)
                self.led = "critical"
                self.failures += 1
                self.retry_at = now + 10 * self.failures
                if self.gpio:
                    with suppress(OSError):
                        self.gpio.write({"red": True})
                LOG.warning("Field control failure %d of 3: %s", self.failures, exc)

    def apply(self, now: float) -> None:
        cfg = self.cfg
        if cfg.adapter != "off" and self.gpio is None:
            self.gpio = Expander(cfg) if cfg.adapter == "mcp23017" else SimulatedGPIO(cfg)
        if self.gpio and cfg.switch_pin is not None:
            level = self.gpio.read()
            if level != self.candidate or now < self.changed:
                self.changed, self.candidate = now, level
            if now - self.changed >= cfg.debounce_seconds:
                self.stable = level
        # Only control the project explicitly selected in the persisted configuration.
        run = next(
            (
                (rid, rt)
                for rid, rt in self.station.active.copy().items()
                if rt["run"]["project_id"] == cfg.project_id
            ),
            None,
        )
        if cfg.thermal_stop_c is not None:
            self.thermal = self.temperature()
            self.critical = self.thermal is None or self.thermal >= cfg.thermal_stop_c - (
                cfg.thermal_hysteresis_c if self.critical else 0
            )
        if self.critical:
            self.started_for_request = False
            if run:
                self.station.stop(run[0])
            self.error = (
                "Thermal guard stopped this project."
                if self.thermal is not None
                else "Thermal sensor unavailable."
            )
            self.indicate("critical", now)
            return
        self.error = None
        if self.mode is None or run is None:
            self.mode = load_field_switch_preferences(self.station.j.db).mode
        scheduled = True
        if cfg.schedule_start and cfg.schedule_end:
            when = datetime.fromtimestamp(
                now, UTC if cfg.timezone == "UTC" else ZoneInfo(cfg.timezone)
            ).strftime("%H:%M")
            a, b = cfg.schedule_start, cfg.schedule_end
            scheduled = a <= when < b if a < b else when >= a or when < b
        has_switch = cfg.switch_pin is not None and self.gpio is not None
        if has_switch and self.stable is None:
            self.indicate("starting", now)
            return
        logging_enabled = not has_switch or bool(self.stable)
        requested = scheduled and (logging_enabled or self.mode == "logging_only")
        if has_switch or cfg.schedule_start or cfg.start_on_boot:
            if not requested:
                self.started_for_request = False
            elif run:
                self.started_for_request = True
            if requested and not run and not self.started_for_request:
                self.indicate("starting", now)
                created = self.station.start(cfg.project_id, logging_enabled=logging_enabled)
                self.started_for_request = True
                run = (created["id"], self.station.active[created["id"]])
            elif not requested and run:
                self.station.stop(run[0])
                run = None
            elif run and self.mode == "logging_only" and run[1]["logging"] != logging_enabled:
                self.station.set_logging(run[0], logging_enabled)
        if run and run[1].get("error"):
            self.indicate("critical", now)
        elif run:
            self.indicate("recording" if run[1]["logging"] else "inference", now)
        else:
            self.indicate("ready", now)

    def indicate(self, state: str, now: float) -> None:
        self.led = state
        if self.gpio:
            self.gpio.write(
                {
                    "red": state == "critical",
                    "yellow": state == "starting",
                    "green": state == "ready"
                    or (
                        state in {"inference", "recording"}
                        and int(now * self.cfg.blink_hz * 2) % 2 == 0
                    ),
                    "blue": state == "recording",
                }
            )

    def close(self) -> None:
        with self.lock:
            if self.gpio:
                self.gpio.close()
            self.gpio = None
            try:
                self.history.close()
            except sqlite3.Error:
                LOG.exception("Could not persist the clean service shutdown")
            notify_supervisor("STOPPING=1")


def mount(app: FastAPI) -> None:
    ctrl = Controller(app.state.field)
    app.state.field.automatic = ctrl

    @app.get("/api/automation/status")
    def status() -> dict[str, Any]:
        return ctrl.status()

    @app.get("/api/automation/outages")
    def outages(limit: int = Query(50, ge=1, le=1000)) -> list[dict[str, Any]]:
        return ctrl.history.outages(limit)

    @app.put("/api/automation/config")
    def configure(config: ControlConfig) -> dict[str, Any]:
        try:
            return ctrl.configure(config.model_dump())
        except (ValueError, OSError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.put("/api/automation/simulated-switch")
    def simulate(level: bool) -> dict[str, Any]:
        try:
            ctrl.simulate(level)
            return ctrl.status()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
