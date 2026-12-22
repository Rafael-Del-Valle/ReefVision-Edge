from __future__ import annotations

import base64
import binascii
import os
import secrets
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import Response

from reefvision_edge.config import Settings
from reefvision_edge.recovery import _desktop


def _unauthorized() -> Response:
    return Response(
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="ReefVision-Edge"'},
    )


def credentials_match(authorization: str | None, settings: Settings) -> bool:
    if not authorization or not authorization.startswith("Basic "):
        return False
    try:
        raw = base64.b64decode(authorization[6:], validate=True).decode("utf-8")
        username, password = raw.split(":", 1)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return False
    expected_username = settings.auth_username or ""
    expected_password = settings.auth_password or ""
    user_matches = secrets.compare_digest(username.encode(), expected_username.encode())
    password_matches = secrets.compare_digest(password.encode(), expected_password.encode())
    return user_matches and password_matches


async def authentication_middleware(
    request: Request,
    call_next: object,
    settings: Settings,
) -> Response:
    host = request.headers.get("host", "")
    if settings.is_loopback:
        try:
            parsed_host = urlsplit(f"//{host}")
            hostname = parsed_host.hostname
            _ = parsed_host.port
            if (
                parsed_host.username is not None
                or parsed_host.path
                or parsed_host.query
                or parsed_host.fragment
            ):
                hostname = None
        except ValueError:
            hostname = None
        if hostname is None or hostname.casefold() not in {
            "127.0.0.1",
            "::1",
            "localhost",
            settings.bind_host.casefold(),
        }:
            return Response("Untrusted Host header.", status_code=400)
    if not settings.is_loopback or (settings.auth_username and settings.auth_password):
        if request.url.scheme != "https":
            return Response("Encrypted remote transport is required.", status_code=403)
        station_report = request.method == "POST" and request.url.path.startswith(
            "/api/station/reports/"
        )
        if not station_report and not credentials_match(
            request.headers.get("Authorization"), settings
        ):
            return _unauthorized()
        local_admin = (
            request.client is not None
            and request.client.host in {"127.0.0.1", "::1"}
            and request.url.hostname in {"localhost", "127.0.0.1", "::1"}
        )
        heartbeat = request.url.path == "/api/recovery/heartbeat" and request.method == "POST"
        if (
            not heartbeat
            and not station_report
            and not local_admin
            and request.method not in {"GET", "HEAD", "OPTIONS"}
        ):
            return Response("Remote monitoring access is read-only.", status_code=403)
        if request.url.path.startswith("/api/recovery/") and not heartbeat:
            return Response("Desktop controls require the local interface.", status_code=403)
    # The Windows launcher supplies the identity before navigating to the
    # dashboard. Keep only liveness and its challenge response public.
    desktop_api = bool(
        settings.is_loopback
        and os.environ.get("REEFVISION_EDGE_DESKTOP_SECRET")
        and request.url.path.startswith("/api/")
        and not (
            request.method == "GET"
            and (
                request.url.path == "/api/health"
                or request.url.path.startswith("/api/recovery/identity/")
            )
        )
    )
    if desktop_api and not _desktop(request):
        return Response("Use the local Edge desktop for this station.", status_code=403)
    if desktop_api or request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        if origin is not None:
            try:
                parsed = urlsplit(origin)
            except ValueError:
                return Response("Invalid request origin.", status_code=403)
            if (
                parsed.scheme != request.url.scheme
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.netloc.casefold() != host.casefold()
            ):
                return Response("Cross-origin mutation rejected.", status_code=403)
    return await call_next(request)  # type: ignore[operator,no-any-return]
