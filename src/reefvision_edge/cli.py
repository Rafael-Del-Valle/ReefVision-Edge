from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from reefvision_edge import __version__
from reefvision_edge.app import create_app
from reefvision_edge.config import Settings, require_safe_bind


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reefvision-edge",
        description="Run the offline ReefVision-Edge field inference service.",
    )
    parser.add_argument("--host", help="Bind address (defaults to loopback).")
    parser.add_argument("--port", type=int, help="TCP port (defaults to 8765).")
    parser.add_argument("--data-dir", type=Path, help="Independent Edge data directory.")
    parser.add_argument("--username", help="Basic-auth username for non-loopback binding.")
    parser.add_argument("--password", help="Basic-auth password for non-loopback binding.")
    parser.add_argument("--tls-cert", type=Path, help="PEM certificate for encrypted monitoring.")
    parser.add_argument("--tls-key", type=Path, help="PEM private key for encrypted monitoring.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def settings_from_argv(argv: Sequence[str] | None = None) -> Settings:
    args = build_parser().parse_args(argv)
    base = Settings()
    settings = Settings(
        data_dir=args.data_dir if args.data_dir is not None else base.data_dir,
        bind_host=args.host if args.host is not None else base.bind_host,
        bind_port=args.port if args.port is not None else base.bind_port,
        auth_username=args.username if args.username is not None else base.auth_username,
        auth_password=args.password if args.password is not None else base.auth_password,
        tls_cert=args.tls_cert or base.tls_cert,
        tls_key=args.tls_key or base.tls_key,
    )
    require_safe_bind(settings)
    return settings


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["audit-session"]:
        from reefvision_edge.session_audit import main as audit_session

        audit_session(arguments[1:])
        return
    settings = settings_from_argv(arguments)
    if (
        not settings.is_loopback or settings.auth_password or settings.tls_cert or settings.tls_key
    ) and not (settings.tls_cert and settings.tls_key):
        raise ValueError("Configure both TLS certificate and private key for remote monitoring.")
    uvicorn.run(
        create_app(settings),
        host=settings.bind_host,
        port=settings.bind_port,
        log_level="info",
        ssl_certfile=str(settings.tls_cert) if settings.tls_cert else None,
        ssl_keyfile=str(settings.tls_key) if settings.tls_key else None,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
