"""Recorded camera positions on the video's presentation clock."""

from typing import Any


def feature_collection(
    rows: list[dict[str, Any]], source_id: str, limit: int | None, bbox: str | None = None
) -> dict[str, Any]:
    extent = None
    if bbox:
        extent = [float(v) for v in bbox.split(",")]
        if len(extent) != 4:
            raise ValueError("Use west,south,east,north in decimal degrees.")
        west, south, east, north = extent
        if not (-180 <= west <= 180 and -180 <= east <= 180 and -90 <= south <= north <= 90):
            raise ValueError("Invalid geographic filter bounds.")
    fixes = []
    section = 0
    previous = None
    for row in rows:
        if "latitude" not in row or "longitude" not in row:
            previous = None
            continue
        if extent:
            lon, lat = row["longitude"], row["latitude"]
            in_longitude = west <= lon <= east if west <= east else (lon >= west or lon <= east)
            if not (south <= lat <= north and in_longitude):
                previous = None
                continue
        if (
            previous is None
            or (row.get("segment") != previous.get("segment"))
            or row["start_ms"] > previous["end_ms"] + (10000 if "segment" in row else 1)
            or abs(row["longitude"] - previous["longitude"]) > 180
        ):
            section += 1
        fixes.append((row, section))
        previous = row
    total = len(fixes)
    if limit is not None and total > limit:
        fixes = [fixes[i * (total - 1) // (limit - 1)] for i in range(limit)]
    features = []
    for row, section in fixes:
        props = {
            k: row[k]
            for k in (
                "start_ms",
                "end_ms",
                "provenance",
                "rel_alt",
                "abs_alt",
                "heading_deg",
                "speed_m_s",
                "gb_yaw",
                "gb_pitch",
                "gb_roll",
                "original_time",
                "event_kind",
                "run_id",
                "event_id",
                "camera_id",
                "telemetry_pin",
            )
            if k in row
        }
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]},
                "properties": {**props, "section": section},
            }
        )
    return {
        "type": "FeatureCollection",
        "source_id": source_id,
        "position_of": "recording platform",
        "time_reference": "video presentation milliseconds",
        "total_fixes": total,
        "features": features,
    }
