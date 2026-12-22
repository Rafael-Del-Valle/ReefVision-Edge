"""Local authenticated-by-station spatial routes. No client-selected filesystem paths."""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from contextlib import suppress
from typing import Annotated, Any, Literal, ParamSpec, TypeVar

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from reefvision_edge.spatial import ReferenceCheck, Setup, SpatialService


def read_image(upload: UploadFile) -> Any:
    # Check dimensions before passing compressed scientific imagery to the native decoder.
    raw = upload.file.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise ValueError("Each calibration image must fit within 12 MiB.")
    size = None
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 24 and raw[12:16] == b"IHDR":
        size = struct.unpack(">II", raw[16:24])
    elif raw[:2] == b"\xff\xd8":
        offset = 2
        while offset + 9 <= len(raw) and raw[offset] == 255:
            marker = raw[offset + 1]
            if marker == 255:
                offset += 1
                continue
            length = int.from_bytes(raw[offset + 2 : offset + 4], "big")
            if marker in (192, 193, 194):
                height, width = struct.unpack(">HH", raw[offset + 5 : offset + 9])
                size = (width, height)
                break
            if length < 2 or marker in (217, 218):
                break
            offset += 2 + length
    if size is None or min(size) < 16 or max(size) > 8192 or size[0] * size[1] > 9_000_000:
        raise ValueError("Provide a JPEG or PNG calibration frame up to 9 megapixels.")
    image = cv2.imdecode(
        np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None or image.shape[:2] != tuple(reversed(size)):
        raise ValueError("Could not decode the calibration image at its stated dimensions.")
    return image


class CloudSettings(BaseModel):
    run_id: str | None = None
    mode: Literal["sparse", "dense"] = "sparse"
    voxel_mm: float = Field(default=5, ge=0, le=1000)
    max_depth_m: float = Field(default=20, gt=0, le=1000)
    min_range_m: float = Field(default=0, ge=0, le=1000)


P = ParamSpec("P")
T = TypeVar("T")


def create_spatial_router(service: SpatialService) -> APIRouter:
    router = APIRouter(prefix="/api/spatial")

    def attempt(fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return fn(*args, **kwargs)
        except (ValueError, cv2.error) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/state")
    def state(run_id: str | None = None) -> dict[str, Any]:
        return service.state(run_id)

    @router.get("/profiles")
    def profiles() -> list[dict[str, Any]]:
        return service.profiles()

    @router.post("/profiles/import")
    def import_profile(profile: Annotated[UploadFile, File()]) -> dict[str, Any]:
        raw = profile.file.read(512 * 1024 + 1)
        if len(raw) > 512 * 1024:
            raise HTTPException(422, "Calibration JSON exceeds 512 KiB.")
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise HTTPException(422, "Expected an Edge calibration JSON document.") from exc
        if not isinstance(value, dict):
            raise HTTPException(422, "Expected an Edge calibration JSON object.")
        return attempt(service.import_profile, value)

    @router.get("/profiles/{profile_id}")
    def export_profile(profile_id: str) -> Response:
        for profile in service.profiles():
            if profile["id"] == profile_id:
                filename = f'attachment; filename="calibration-{profile_id}.json"'
                return Response(
                    json.dumps(
                        {**profile, "reference_checks": service.reference_checks(profile_id)},
                        indent=2,
                    ),
                    media_type="application/json",
                    headers={"Content-Disposition": filename},
                )
        raise HTTPException(404, "Unknown calibration profile.")

    @router.get("/profiles/{profile_id}/reference-checks")
    def references(profile_id: str) -> list[dict[str, Any]]:
        return attempt(service.reference_checks, profile_id)

    @router.post("/profiles/{profile_id}/reference-check")
    def add_reference(profile_id: str, check: ReferenceCheck) -> dict[str, Any]:
        return attempt(service.check_reference, profile_id, check)

    @router.post("/profiles/{profile_id}/activate")
    def activate(profile_id: str) -> dict[str, Any]:
        attempt(service.activate, profile_id)
        return service.state()

    @router.post("/disable")
    def disable() -> dict[str, Any]:
        service.activate(None)
        return service.state()

    @router.post("/calibration")
    def start(setup: Setup) -> dict[str, Any]:
        return service.begin(setup)

    @router.post("/calibration/{draft_id}/capture")
    def capture(draft_id: str, run_id: str | None = None) -> dict[str, Any]:
        return attempt(service.capture, draft_id, run_id=run_id)

    @router.post("/calibration/{draft_id}/images")
    def upload(
        draft_id: str,
        left: Annotated[UploadFile, File()],
        right: Annotated[UploadFile, File()],
        same_target_pose: Annotated[bool, Form()],
        sync_ms: Annotated[float | None, Form()] = None,
    ) -> dict[str, Any]:
        if not same_target_pose:
            raise HTTPException(422, "Confirm both images show the same fixed target pose.")
        return attempt(
            service.capture,
            draft_id,
            attempt(read_image, left),
            attempt(read_image, right),
            sync_ms=sync_ms,
        )

    @router.post("/calibration/{draft_id}/solve")
    def solve(draft_id: str) -> dict[str, Any]:
        return attempt(service.solve, draft_id)

    @router.get("/paired-preview")
    def paired_preview(run_id: str | None = None, rectify: bool = False) -> Response:
        with service.lock:
            _, pair_id, a, b = attempt(service.paired_images, run_id)
            geometry = service.geometry
        if a.image is None or b.image is None:
            raise HTTPException(404, "Paired source imagery is unavailable.")
        images = (a.image, b.image)
        if rectify and geometry is not None:
            images = geometry.rectified(*images)
        height, width = images[0].shape[:2]
        size = (min(width, 480), max(1, round(height * min(width, 480) / width)))
        montage = cv2.hconcat([cv2.resize(im, size, interpolation=cv2.INTER_AREA) for im in images])
        ok, encoded = cv2.imencode(".jpg", montage, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise HTTPException(422, "Could not publish the synchronized pair.")
        return Response(
            encoded.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Spatial-Pair": pair_id},
        )

    @router.get("/preview/{side}")
    def preview(
        side: Literal["left", "right"], run_id: str | None = None, rectify: bool = False
    ) -> Response:
        idx = int(side == "right")
        with service.lock:
            pair = None
            with suppress(ValueError):
                pair = service.paired_images(run_id)
            draft = service.draft
            f = None
            if draft and not rectify:
                cam = draft["setup"].right_id if idx else draft["setup"].left_id
                f = service.recent.get((run_id or service.current_run or "", cam))
            elif (
                not pair
                and not rectify
                and service.active
                and service.active["disconnect_behavior"] == "fallback_2d"
            ):
                cam = service.active["right_id" if idx else "left_id"]
                f = service.recent.get((run_id or service.current_run or "", cam))
            a, b = (pair[2], pair[3]) if pair else (None, None)
            if f is None and pair:
                f = (a, b)[idx]
            g = service.geometry
        if f is None or f.image is None:
            raise HTTPException(404, "Awaiting source imagery.")
        from time import monotonic

        if monotonic() - f.arrived > 5:
            raise HTTPException(404, "Source imagery is stale.")
        img = f.image
        if rectify:
            if g is None or a is None or b is None or a.image is None or b.image is None:
                raise HTTPException(422, "Rectified imagery requires an active calibrated pair.")
            img = g.rectified(a.image, b.image)[idx]
        h, w = img.shape[:2]
        if w > 480:
            img = cv2.resize(img, (480, max(1, round(480 * h / w))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise HTTPException(422, "Could not publish source imagery.")
        return Response(
            encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"}
        )

    @router.post("/cloud")
    def make_cloud(cfg: CloudSettings) -> dict[str, Any]:
        return attempt(
            service.compute_cloud,
            cfg.run_id,
            cfg.mode,
            cfg.voxel_mm,
            cfg.max_depth_m,
            cfg.min_range_m,
        )

    @router.get("/clouds")
    def clouds() -> list[dict[str, Any]]:
        return service.clouds()

    @router.get("/cloud/{cloud_id}.ply")
    def export_cloud(cloud_id: str) -> Response:
        body = service.export_cloud(cloud_id)
        if body is None:
            raise HTTPException(404, "Unknown point-cloud capture.")
        return Response(
            body,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="stereo-{cloud_id}.ply"'},
        )

    @router.get("/runs")
    def runs() -> list[dict[str, Any]]:
        return service.recorded_runs()

    @router.get("/trajectory.csv")
    def trajectories(
        run_id: Annotated[str, Query(min_length=1, max_length=200)],
    ) -> StreamingResponse:
        return StreamingResponse(
            service.trajectory_csv(run_id),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="stereo-trajectories.csv"'},
        )

    @router.get("/history")
    def history(run_id: Annotated[str, Query(min_length=1, max_length=200)]) -> StreamingResponse:
        return StreamingResponse(
            service.history(run_id),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="spatial-observations.ndjson"'},
        )

    return router
