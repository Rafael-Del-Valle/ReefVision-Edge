"""Local recorded telemetry import. Coordinates identify the recording platform."""

from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime
from typing import Any
from xml.etree import ElementTree

from .field_events import parse_srt

OPTIONAL = {"rel_alt", "abs_alt", "heading_deg", "speed_m_s", "gb_yaw", "gb_pitch", "gb_roll"}


def absolute_time(value: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Use an ISO 8601 timestamp with a UTC offset.") from exc
    if stamp.utcoffset() is None:
        raise ValueError("An explicit UTC offset is required for absolute timestamps.")
    return stamp


def parse_recorded(
    text: str, kind: str, provenance: str, video_start_utc: str | None
) -> list[dict[str, Any]]:
    if kind == "srt":
        return parse_srt(text, provenance)
    items: list[dict[str, Any]]
    if kind == "gpx":
        if not video_start_utc:
            raise ValueError("Supply the UTC start time of the recorded video for GPX alignment.")
        origin = absolute_time(video_start_utc)
        if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
            raise ValueError("GPX declarations of document types and entities are unsupported.")
        try:
            doc = ElementTree.fromstring(text)
        except ElementTree.ParseError as exc:
            raise ValueError("Invalid GPX XML.") from exc
        if doc.tag.split("}")[-1] != "gpx":
            raise ValueError("Expected a GPX track.")
        items = []
        for n, seg in enumerate(doc.findall(".//{*}trkseg")):
            for pt in seg.findall("{*}trkpt"):
                stamp = absolute_time(pt.findtext("{*}time") or "")
                ms = round((stamp - origin).total_seconds() * 1000)
                item = {
                    "start_ms": ms,
                    "end_ms": ms,
                    "latitude": pt.get("lat"),
                    "longitude": pt.get("lon"),
                    "segment": n,
                    "original_time": stamp.isoformat(),
                }
                if pt.findtext("{*}ele") is not None:
                    item["abs_alt"] = pt.findtext("{*}ele")
                items.append(item)
    elif kind == "csv":
        items = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    elif kind == "json":
        items = json.loads(text)
    else:
        raise ValueError("Unsupported recorded telemetry format.")
    if not isinstance(items, list) or not 0 < len(items) <= 100000:
        raise ValueError("Use 1 to 100,000 recorded telemetry rows.")
    result: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError("Each telemetry row must be an object with named fields.")
        try:
            start, end = (float(entry[k]) for k in ("start_ms", "end_ms"))
            if (
                not all(
                    math.isfinite(n) and n.is_integer() and abs(n) <= 2**53 for n in (start, end)
                )
                or end < start
            ):
                raise ValueError("Invalid video presentation interval.")
            row: dict[str, Any] = {
                "start_ms": int(start),
                "end_ms": int(end),
                "provenance": provenance,
            }
            has_lat, has_lon = (entry.get(k) not in (None, "") for k in ("latitude", "longitude"))
            if has_lat != has_lon or (kind == "gpx" and not has_lat):
                raise ValueError("Supply both geographic coordinates or leave both empty.")
            if has_lat:
                lat, lon = float(entry["latitude"]), float(entry["longitude"])
                if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                    raise ValueError("Geographic coordinate is outside WGS84 bounds.")
                row.update(latitude=lat, longitude=lon, crs="EPSG:4326")
            for k in OPTIONAL:
                if entry.get(k) not in (None, ""):
                    v = float(entry[k])
                    if not math.isfinite(v) or (k == "speed_m_s" and v < 0):
                        raise ValueError("Invalid optional telemetry value.")
                    row[k] = v
            if kind == "gpx":
                row.update(segment=entry["segment"], original_time=entry["original_time"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Telemetry rows require start_ms and end_ms and numeric measurements."
            ) from exc
        if result and (
            row["start_ms"] < result[-1]["end_ms"] or row["start_ms"] == result[-1]["start_ms"]
        ):
            raise ValueError(
                "Telemetry rows must be ordered with distinct starts and no overlapping intervals."
            )
        result.append(row)
    return result
