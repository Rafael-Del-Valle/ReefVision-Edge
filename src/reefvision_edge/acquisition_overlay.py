"""Render camera overlays on a distinct buffer, retaining source-pixel geometry."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


def render(
    frame: NDArray[np.uint8],
    packet: dict[str, Any],
    settings: dict[str, Any],
    stats: dict[str, Any],
    roi: Any = None,
) -> NDArray[np.uint8]:
    result = frame.copy()
    color_hex = str(settings.get("color", "#72dbc9")).lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", color_hex):
        color_hex = "72dbc9"
    color = tuple(bytes.fromhex(color_hex)[::-1])
    line = max(1, min(12, int(settings.get("line_thickness", 2))))
    scale = max(0.25, min(3, float(settings.get("label_size", 0.5))))
    objects = packet.get("objects", [])
    details = packet.get("details", {})
    if settings.get("masks", True):
        masked = result.copy()
        for obj in [*details.get("regions", []), *objects]:
            polygons = [
                np.asarray(poly, np.int32) for poly in obj.get("mask", []) if len(poly) >= 3
            ]
            if polygons:
                cid = int(obj.get("class_id", 0))
                tint = tuple((c + 45 * cid * (i + 1)) % 255 for i, c in enumerate(color))
                cv2.fillPoly(masked, polygons, tint)
        alpha = max(0.0, min(1.0, float(settings.get("opacity", 0.4))))
        cv2.addWeighted(masked, alpha, result, 1 - alpha, 0, dst=result)
    for obj in objects:
        x, y, x2, y2 = (round(v) for v in obj["box"])
        if settings.get("boxes", True):
            if obj.get("oriented_corners"):
                corners = np.rint(obj["oriented_corners"]).astype(np.int32)
                cv2.polylines(result, [corners], True, color, line)
            else:
                cv2.rectangle(result, (x, y), (x2, y2), color, line)
        parts = []
        if settings.get("labels", True):
            parts.append(obj["class_name"])
        if settings.get("confidence", True):
            parts.append(f"{obj['score']:.2f}")
        if settings.get("identities", True) and obj.get("track_id") is not None:
            parts.append(f"#{obj['track_id']}")
        if parts:
            cv2.putText(
                result,
                " ".join(parts),
                (x, max(12, y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                line,
                cv2.LINE_AA,
            )
        pose = details.get("pose")
        if pose:
            landmarks = pose["landmarks"]
            if settings.get("skeleton", True):
                for i, j in details["skeleton"]:
                    a, b = landmarks[i], landmarks[j]
                    if a["visible"] and b["visible"]:
                        cv2.line(
                            result,
                            (round(a["x"]), round(a["y"])),
                            (round(b["x"]), round(b["y"])),
                            color,
                            line,
                        )
            for point_index, p in enumerate(landmarks):
                if not p["visible"]:
                    continue
                x, y = round(p["x"]), round(p["y"])
                if settings.get("landmarks", True):
                    cv2.circle(result, (x, y), line + 1, color, -1)
                label_parts = []
                if settings.get("landmark_labels", True):
                    label_parts.append(p["name"])
                if settings.get("confidence", True):
                    label_parts.append(f"{p['confidence']:.2f}")
                if label_parts:
                    label = " ".join(label_parts)
                    size = min(scale, max(0.26, frame.shape[1] / 500))
                    thickness = max(1, line - 1)
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)
                    pos = (
                        max(0, min(x + 4 if point_index % 2 else x - tw - 4, frame.shape[1] - tw)),
                        max(th, min(y + th + 4, frame.shape[0] - 3)),
                    )
                    cv2.putText(
                        result,
                        label,
                        pos,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        size,
                        (0, 0, 0),
                        thickness + 2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        result,
                        label,
                        pos,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        size,
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )
        points = obj.get("keypoints", [])
        if settings.get("landmarks", True):
            for px, py, confidence in points:
                if confidence >= 0.5:
                    cv2.circle(result, (round(px), round(py)), line + 1, color, -1)
        if settings.get("skeleton", True):
            for a, b in details.get("skeleton", []):
                if max(a, b) < len(points) and min(points[a][2], points[b][2]) >= 0.5:
                    cv2.line(
                        result,
                        tuple(map(round, points[a][:2])),
                        tuple(map(round, points[b][:2])),
                        color,
                        line,
                    )
        trail = obj.get("trail") or []
        if settings.get("trails") and len(trail) > 1:
            cv2.polylines(result, [np.asarray(trail, np.int32)], False, color, line)
    if roi and settings.get("roi", True):
        h, w = result.shape[:2]
        points = np.asarray(roi, float)
        if points.shape == (4,):
            x, y, x2, y2 = points
            points = np.array([[x, y], [x2, y], [x2, y2], [x, y2]])
        cv2.polylines(result, [(points * [w, h]).astype(np.int32)], True, color, line)
    lines = []
    if settings.get("counts") and packet.get("counts") is not None:
        lines.append("  ".join(f"{key} {count}" for key, count in packet["counts"].items()))
    if details.get("accepted") and settings.get("labels", True):
        lines.append(", ".join(details["accepted"]))
    for enabled, value in [
        ("timer", f"{stats.get('elapsed_s', 0):.1f} s"),
        ("recording", "REC" if stats.get("recording") else ""),
        ("fps", f"{stats.get('fps', 0):.1f} fps"),
        ("latency", f"{stats.get('latency_ms', 0):.1f} ms"),
        ("dropped", f"dropped {stats.get('dropped_frames', 0)}"),
        ("provider", stats.get("provider", "")),
    ]:
        if settings.get(enabled, enabled == "timer") and value:
            lines.append(value)
    for index, text in enumerate(lines):
        cv2.putText(
            result,
            text[:160],
            (4, 16 + index * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            line,
            cv2.LINE_AA,
        )
    return result
