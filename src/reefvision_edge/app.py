from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from reefvision_edge import __version__
from reefvision_edge.api import create_api_router
from reefvision_edge.auth import authentication_middleware
from reefvision_edge.config import Settings, require_safe_bind
from reefvision_edge.db import Database
from reefvision_edge.exports import ExportService
from reefvision_edge.media_store import MediaStore
from reefvision_edge.model_imports import ModelImportService
from reefvision_edge.model_registry import ModelRegistry
from reefvision_edge.monitor import MonitorPreviewService
from reefvision_edge.preview import PreviewStore
from reefvision_edge.sessions import SessionRunner, SessionService
from reefvision_edge.station_owner import own_station


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings()
    require_safe_bind(resolved)
    with own_station(resolved.data_dir):
        return _create_app(resolved)


def _create_app(resolved: Settings) -> FastAPI:
    database = Database(resolved.database_path)
    database.initialize()
    database.recover_interrupted_sessions()
    model_registry = ModelRegistry(
        database,
        resolved.models_dir,
        max_model_bytes=resolved.max_model_upload_bytes,
    )
    model_imports = ModelImportService(
        model_registry,
        resolved.model_imports_dir,
        converter_command=resolved.converter_command,
        max_checkpoint_bytes=resolved.max_model_upload_bytes,
        max_config_bytes=resolved.max_model_config_bytes,
    )
    media_store = MediaStore(
        database,
        resolved.media_dir,
        max_video_bytes=resolved.max_video_upload_bytes,
    )
    previews = PreviewStore(resolved.previews_dir)
    runner = SessionRunner(database, model_registry, media_store, previews)
    sessions = SessionService(database, runner)
    exports = ExportService(database, resolved.exports_dir)
    monitor = MonitorPreviewService(media_store)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        with own_station(resolved.data_dir):
            field.open()
            try:
                yield
            finally:
                field.close()
                model_imports.shutdown()
                monitor.shutdown()
                sessions.shutdown(timeout=5)

    app = FastAPI(title="ReefVision-Edge", version=__version__, lifespan=lifespan)
    app.state.settings = resolved
    app.state.database = database
    app.state.model_registry = model_registry
    app.state.model_imports = model_imports
    app.state.media_store = media_store
    app.state.previews = previews
    app.state.runner = runner
    app.state.sessions = sessions
    app.state.exports = exports
    app.state.monitor = monitor

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Retain field guidance without echoing the rejected project, paths or credentials.
        detail = [
            {key: item[key] for key in ("loc", "type", "msg") if key in item}
            for item in exc.errors()[:32]
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.middleware("http")
    async def authenticate(request: Request, call_next: object):  # type: ignore[no-untyped-def]
        return await authentication_middleware(request, call_next, resolved)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"product": "ReefVision-Edge", "version": __version__, "status": "ok"}

    app.include_router(
        create_api_router(
            resolved,
            model_registry,
            model_imports,
            media_store,
            sessions,
            previews,
            exports,
            monitor,
        )
    )

    from reefvision_edge.field_api import mount as mount_field
    from reefvision_edge.recovery import recovery_router
    from reefvision_edge.spatial import mount as mount_spatial

    mount_spatial(app)
    field = mount_field(app)
    from reefvision_edge.review_api import mount as mount_review

    mount_review(app, field.j)
    from reefvision_edge.station_network import mount as mount_network

    mount_network(app)
    from reefvision_edge.jetson_controls import mount as mount_controls

    mount_controls(app)
    app.include_router(recovery_router)

    packaged_dashboard = Path(__file__).resolve().parent / "static"
    development_dashboard = Path(__file__).resolve().parents[2] / "web" / "dist"
    dashboard = packaged_dashboard if packaged_dashboard.is_dir() else development_dashboard
    if dashboard.is_dir():
        app.mount("/", StaticFiles(directory=dashboard, html=True), name="dashboard")
    else:

        @app.get("/")
        def root() -> dict[str, str]:
            return {"product": "ReefVision-Edge", "status": "dashboard not built"}

    return app
