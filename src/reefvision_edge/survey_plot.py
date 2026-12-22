"""Manual flat habitat survey points on one recorded frame, using independent check points."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .media_store import MediaStore
from .sources import SourceError, VideoSource


class GroundPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    latitude: float = Field(ge=-80, le=80)
    longitude: float = Field(ge=-180, le=180)


class Survey(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    controls: list[GroundPoint] = Field(min_length=4, max_length=32)
    checks: list[GroundPoint] = Field(min_length=2, max_length=32)
    point: tuple[float, float]
    survey_error_m: float = Field(gt=0, le=100)
    marking_error_px: float = Field(gt=0, le=100)
    maximum_check_error_m: float = Field(gt=0, le=100)
    survey_reference: str = Field(min_length=1, max_length=200)
    coplanar_fixed_plot: bool


def estimate(s: Survey, width: int, height: int) -> dict[str, Any]:
    if not s.coplanar_fixed_plot:
        raise ValueError(
            "Confirm that the selected habitat point and surveyed marks share one stationary plane."
        )
    xy = np.array([[p.x, p.y] for p in s.controls])
    check = np.array([[p.x, p.y] for p in s.checks])
    combined = np.vstack([xy, check])
    spacing = np.linalg.norm(combined[:, None, :] - combined[None, :, :], axis=2)
    np.fill_diagonal(spacing, np.inf)
    if float(spacing.min()) < 0.02 or np.ptp(check, axis=0).max() < 0.15:
        raise ValueError("Use distinct, spatially separated fit and independent check marks.")
    hull = cv2.convexHull(xy.astype(np.float32))
    if cv2.contourArea(hull) < 0.05 or any(
        cv2.pointPolygonTest(hull, (float(x), float(y)), False) < 0 for x, y in [*check, s.point]
    ):
        raise ValueError(
            "Use a well-spread survey and keep the query and check marks inside the control hull."
        )
    # WGS84 local tangent metric at the first surveyed control. Limit the field of use explicitly.
    origin = s.controls[0]
    lat = math.radians(origin.latitude)
    eccentricity_sq = 6.6943799901413165e-3
    denom = math.sqrt(1 - eccentricity_sq * math.sin(lat) ** 2)
    east_scale = math.pi / 180 * 6378137 / denom * math.cos(lat)
    north_scale = math.pi / 180 * 6378137 * (1 - eccentricity_sq) / denom**3

    def meters(points: list[GroundPoint]) -> np.ndarray[Any, Any]:
        return np.array(
            [
                [
                    ((p.longitude - origin.longitude + 180) % 360 - 180) * east_scale,
                    (p.latitude - origin.latitude) * north_scale,
                ]
                for p in points
            ]
        )

    targets, check_targets = meters(s.controls), meters(s.checks)
    ground = np.vstack([targets, check_targets])
    if (
        np.max(np.linalg.norm(ground, axis=1)) > 500
        or cv2.contourArea(cv2.convexHull(targets.astype(np.float32))) < 0.01
    ):
        raise ValueError(
            "Survey must cover a measurable two-dimensional plot within 500 m of the origin."
        )
    design = np.column_stack([xy, np.ones(len(xy))])
    A, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    if rank < 3 or np.linalg.cond(A[:2]) > 30:
        raise ValueError("Survey geometry is poorly conditioned.")
    fit = np.linalg.norm(design @ A - targets, axis=1)
    check_error = np.linalg.norm(
        np.column_stack([check, np.ones(len(check))]) @ A - check_targets, axis=1
    )
    max_error = float(max(max(fit), max(check_error)))
    if max_error > s.maximum_check_error_m:
        raise ValueError(f"Survey residual {max_error:.3f} m exceeds the declared tolerance.")
    east, north = np.array([*s.point, 1]) @ A
    lon = (origin.longitude + east / east_scale + 180) % 360 - 180
    pixel_scale = float(
        np.linalg.norm(np.diag([1 / max(width - 1, 1), 1 / max(height - 1, 1)]) @ A[:2], ord=2)
    )
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, origin.latitude + north / north_scale]},
        "properties": {
            "position_of": "manually marked fixed habitat point",
            "method": "local WGS84 affine survey plane",
            "survey": s.model_dump(),
            "width": width,
            "height": height,
            "control_residuals_m": fit.tolist(),
            "independent_check_residuals_m": check_error.tolist(),
            "error_allowance_m": max_error + s.survey_error_m + pixel_scale * s.marking_error_px,
            "uncertainty_basis": (
                "Largest fit/check residual plus supplied survey and marking errors. "
                "Descriptive allowance without a confidence level. Motion or relief invalidates it."
            ),
        },
    }


def read_frame(src: VideoSource, index: int) -> Any:
    if index < 0 or index >= src.probe.frame_count:
        raise ValueError("Frame index is outside this recorded video.")
    capture = cv2.VideoCapture(str(src.path))
    try:
        if index and not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError("Frame selection is unavailable for this recording.")
        ok, frame = capture.read()
        if not ok or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - (index + 1)) > 0.5:
            raise ValueError("Decoder could not verify the requested frame index.")
        return frame
    finally:
        capture.release()


def mount_plot(router: APIRouter, media: MediaStore) -> None:
    @router.get("/survey-plot/{source}/{index}/frame.png")
    def preview(source: str, index: int) -> Response:
        try:
            frame = read_frame(media.get(source), index)
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError("Frame encoding failed.")
            return Response(
                png.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"}
            )
        except (SourceError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/survey-plot/{source}/{index}/point.geojson")
    def point(source: str, index: int, body: Survey) -> dict[str, Any]:
        try:
            src = media.get(source)
            frame = read_frame(src, index)
            record = estimate(body, frame.shape[1], frame.shape[0])
            record["properties"].update(
                source_id=source,
                source_sha256=src.sha256,
                frame_index=index,
                frame_bgr_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
            )
            return record
        except (SourceError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
