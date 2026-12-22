"""Renderer diagnostics and authenticated loopback desktop supervision."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

recovery_router = APIRouter(prefix="/api/recovery")
_state_lock = threading.Lock()
_picker_lock = threading.Lock()


class RecoveryState:
    def __init__(self) -> None:
        self.instance = uuid.uuid4().hex
        self.started = time.monotonic()
        self.seen = self.started
        self.action: str | None = None
        self.last_fault: dict[tuple[str, str], float] = {}


def _state(request: Request) -> RecoveryState:
    with _state_lock:
        if not hasattr(request.app.state, "recovery"):
            request.app.state.recovery = RecoveryState()
        return cast(RecoveryState, request.app.state.recovery)


def _desktop(request: Request) -> bool:
    expected = os.environ.get("REEFVISION_EDGE_DESKTOP_SECRET", "")
    supplied = request.headers.get("x-edge-desktop") or request.cookies.get("edge_desktop", "")
    return (
        bool(expected)
        and request.app.state.settings.is_loopback
        and request.client is not None
        and request.client.host in {"127.0.0.1", "::1"}
        and hmac.compare_digest(expected.encode(), supplied.encode())
    )


def _require_desktop(request: Request) -> None:
    if not _desktop(request):
        raise HTTPException(403, "Open the local Windows desktop interface to use this control.")


class Fault(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["render-error", "window-error", "unhandled-rejection"]
    error_type: Literal[
        "Error", "TypeError", "RangeError", "ReferenceError", "SyntaxError", "DOMException"
    ]


def record_event(directory: Path, kind: str, classification: str) -> None:
    """Callers pass controlled enums. Do not persist user paths, URLs or stack data."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "interface.jsonl"
    if path.exists() and path.stat().st_size >= 256 * 1024:
        path.replace(directory / "interface.previous.jsonl")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {"utc": datetime.now(UTC).isoformat(), "event": kind, "type": classification}
            )
            + "\n"
        )


@recovery_router.post("/fault")
def fault(payload: Fault, request: Request) -> dict[str, bool]:
    state = _state(request)
    now = time.monotonic()
    key = (payload.kind, payload.error_type)
    with _state_lock:
        previous = state.last_fault.get(key)
        if previous is None or now - previous >= 5:
            record_event(request.app.state.settings.data_dir / "diagnostics", *key)
            state.last_fault[key] = now
    return {"received": True}


def _monitoring_active(request: Request) -> bool:
    database = request.app.state.database
    with database.connect() as connection:
        if connection.execute("SELECT 1 FROM sessions WHERE status='running' LIMIT 1").fetchone():
            return True
        if connection.execute("SELECT 1 FROM sqlite_master WHERE name='field_runs'").fetchone():
            return bool(
                connection.execute(
                    "SELECT 1 FROM field_runs WHERE status='running' LIMIT 1"
                ).fetchone()
            )
        return False


@recovery_router.post("/heartbeat")
def heartbeat(request: Request) -> dict[str, object]:
    state = _state(request)
    desktop = _desktop(request)
    if desktop:
        with _state_lock:
            state.seen = time.monotonic()
    return {
        "desktop": desktop,
        "instance": state.instance,
        "monitoring_active": _monitoring_active(request),
    }


@recovery_router.get("/native")
def native(request: Request) -> dict[str, object]:
    _require_desktop(request)
    state = _state(request)
    with _state_lock:
        action, state.action = state.action, None
        return {
            "instance": state.instance,
            "heartbeat_age": time.monotonic() - state.seen,
            "action": action,
        }


class DesktopAction(BaseModel):
    action: Literal["close", "shutdown"]


@recovery_router.post("/desktop-action")
def desktop_action(payload: DesktopAction, request: Request) -> dict[str, bool]:
    _require_desktop(request)
    state = _state(request)
    with _state_lock:
        state.action = payload.action
    return {"accepted": True}


@recovery_router.post("/shutdown")
def shutdown(request: Request) -> dict[str, bool]:
    _require_desktop(request)
    server = getattr(request.app.state, "desktop_server", None)
    if server is None:
        raise HTTPException(409, "The service is supervised by an external host.")
    server.should_exit = True
    return {"accepted": True}


class DirectoryPurpose(BaseModel):
    purpose: Literal["video", "excel", "project"]


@recovery_router.post("/directory")
def directory(payload: DirectoryPurpose, request: Request) -> dict[str, str | None]:
    _require_desktop(request)
    if sys.platform != "win32":
        raise HTTPException(409, "The native Windows directory picker is unavailable.")
    if not _picker_lock.acquire(blocking=False):
        raise HTTPException(409, "A directory picker is already open.")
    try:
        script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
            "$p=New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$p.Description='Choose the {payload.purpose} output directory'; "
            "try {if ($p.ShowDialog() -eq 'OK') {[Console]::Write($p.SelectedPath)}} "
            "finally {$p.Dispose()}"
        )
        result = subprocess.run(
            [
                str(
                    Path(os.environ["SYSTEMROOT"])
                    / "System32/WindowsPowerShell/v1.0/powershell.exe"
                ),
                "-NoProfile",
                "-NonInteractive",
                "-STA",
                "-Command",
                script,
            ],
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return {"path": result.stdout or None}
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(503, "Windows could not complete the directory selection.") from exc
    finally:
        _picker_lock.release()


@recovery_router.get("/identity/{challenge}")
def identity(challenge: str, request: Request) -> dict[str, str]:
    secret = os.environ.get("REEFVISION_EDGE_DESKTOP_SECRET", "")
    if (
        not request.app.state.settings.is_loopback
        or not secret
        or len(challenge) != 32
        or any(char not in "0123456789abcdef" for char in challenge)
    ):
        raise HTTPException(404)
    from reefvision_edge import __version__

    return {
        "proof": hashlib.sha256((challenge + ":" + secret).encode()).hexdigest(),
        "version": __version__,
    }
