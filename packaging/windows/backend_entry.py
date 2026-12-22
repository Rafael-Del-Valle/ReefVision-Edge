from __future__ import annotations

import json
import os
import ssl
import sys
from contextlib import nullcontext
from pathlib import Path

import onnxruntime as ort
import uvicorn

from reefvision_edge.app import create_app
from reefvision_edge.cli import settings_from_argv
from reefvision_edge.compute import preload_nvidia_runtime
from reefvision_edge.desktop_endpoint import DesktopAlreadyRunning, desktop_endpoint


def build_identity() -> dict[str, str]:
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    path = root / "build-identity.json"
    if not path.is_file():
        return {"build_commit": "development", "runtime_profile": "development"}
    value = json.loads(path.read_text(encoding="utf-8"))
    return {
        "build_commit": str(value.get("build_commit", "unknown")),
        "runtime_profile": str(value.get("runtime_profile", "unknown")),
    }


def runtime_diagnostics() -> dict[str, object]:
    import openpyxl
    import paho.mqtt
    import psutil
    from paho.mqtt.client import CallbackAPIVersion

    preload_status = "unavailable"
    preload_error: str | None = None
    try:
        preload_nvidia_runtime()
        if "CUDAExecutionProvider" in ort.get_available_providers():
            preload_status = "loaded"
    except Exception as exc:
        preload_status = "failed"
        preload_error = str(exc)
    return {
        **build_identity(),
        "openpyxl_version": openpyxl.__version__,
        "mqtt_version": paho.mqtt.__version__,
        "mqtt_callback_api": CallbackAPIVersion.VERSION2.name,
        "openssl_version": ssl.OPENSSL_VERSION,
        "psutil_version": psutil.__version__,
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "nvidia_runtime_preload": preload_status,
        "preload_error": preload_error,
        "frozen": bool(getattr(sys, "frozen", False)),
    }


def main() -> None:
    if sys.argv[1:] == ["--runtime-diagnostics"]:
        print(json.dumps(runtime_diagnostics(), sort_keys=True))
        return
    settings = settings_from_argv()
    if settings.converter_command is None:
        converter = Path(sys.executable).resolve().parent.parent / "converter" / "python.exe"
        if not converter.is_file():
            raise SystemExit("The separate converter environment is missing. Run Setup again.")
        settings = settings.model_copy(update={
            "converter_command": (str(converter), "-I", "-B", "-m", "reefvision_edge.converter_worker")
        })
    desktop = bool(os.environ.get("REEFVISION_EDGE_DESKTOP_SECRET"))
    if desktop and settings.bind_host != "127.0.0.1":
        raise SystemExit("The authenticated desktop launcher only accepts --host 127.0.0.1.")
    protected = (
        not settings.is_loopback or settings.auth_password or settings.tls_cert or settings.tls_key
    )
    if protected and not (settings.tls_cert and settings.tls_key):
        raise SystemExit("Configure both TLS certificate and private key for protected monitoring.")
    endpoint = desktop_endpoint(settings.data_dir, settings.bind_port) if desktop else nullcontext()
    try:
        with endpoint as listener:
            if listener is not None:
                settings = settings.model_copy(update={"bind_port": listener.getsockname()[1]})
            app = create_app(settings)
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=settings.bind_host,
                    port=settings.bind_port,
                    log_level="info",
                    access_log=False,
                    ssl_certfile=str(settings.tls_cert) if settings.tls_cert else None,
                    ssl_keyfile=str(settings.tls_key) if settings.tls_key else None,
                    proxy_headers=False,
                )
            )
            app.state.desktop_server = server
            server.run(sockets=[listener] if listener is not None else None)
    except DesktopAlreadyRunning as exc:
        raise SystemExit(75) from exc


if __name__ == "__main__":
    log_file = os.environ.get("REEFVISION_EDGE_LOG_FILE")
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        stream = open(log_file, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = stream
        sys.stderr = stream
    main()
