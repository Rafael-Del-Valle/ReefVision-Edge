"""Bounded capture history and independent project video outputs."""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .acquisition_video import SegmentWriter, capture_time
from .field_events import Evidence

Record = dict[str, Any]


class ProjectOutputs:
    def __init__(self, run: Record, evidence: Evidence) -> None:
        self.run = run
        self.evidence = evidence
        self.cameras = {c["id"]: c for c in run["config"]["cameras"]}
        self.lock = threading.RLock()
        self.writers: dict[Hashable, SegmentWriter] = {}
        self.buffers: dict[str, deque[tuple[Record, NDArray[np.uint8]]]] = {}
        self.buffer_bytes: dict[str, int] = {}
        self.latest: dict[str, tuple[float, NDArray[Any], Record]] = {}
        self.last: dict[tuple[str, str], float] = {}
        self.clips: dict[str, tuple[float, SegmentWriter]] = {}
        self.off = False
        self.error = None

    def writer(
        self, key: Hashable, cam: str, kind: str, settings: Record | None = None
    ) -> SegmentWriter:
        if key not in self.writers:
            cfg = self.run["config"]
            options = (settings or self.cameras[cam]["recording"]) | {
                "run_id": self.run["id"],
                "camera_id": "multiple" if kind in ("spatial", "combined") else cam,
                "minimum_free_bytes": cfg["free_space_mb"] * 1048576,
                "volume_device": cfg.get("volume_devices", {}).get("video_dir"),
            }
            self.writers[key] = SegmentWriter(
                Path(cfg["video_dir"]),
                cfg["filename_prefix"] or cfg["name"],
                ("All_cameras" if kind in ("spatial", "combined") else self.cameras[cam]["name"])
                + "_"
                + self.run["id"][:8],
                kind,
                options,
            )
            camera_id = str(options["camera_id"])
            self.writers[key].on_finalized = lambda entry: self.evidence.register_segment(
                self.run["id"], camera_id, entry
            )
        return self.writers[key]

    def record(self, writer: SegmentWriter, frame: NDArray[np.uint8], packet: Record) -> None:
        writer.write(frame, packet)

    def capture(self, cam: str, packet: Record) -> None:
        with self.lock:
            if self.off:
                return
            rec = self.cameras[cam]["recording"]
            ts = capture_time(packet)
            frame = packet["frame"]
            small = {k: v for k, v in packet.items() if k != "frame"}
            if (
                rec["timelapse"]
                and ts - self.last.get((cam, "lapse"), -math.inf) >= rec["timelapse_seconds"]
            ):
                self.record(self.writer((cam, "lapse"), cam, "timelapse"), frame, small)
                self.last[cam, "lapse"] = ts
            buffered_mode = rec["events"] or rec["mode"] in (
                "manual",
                "uncertainty",
                "detection",
                "anomaly",
            )
            if (
                buffered_mode
                and ts - self.last.get((cam, "sample"), -math.inf) >= 1 / rec["fps"] - 0.0001
            ):
                self.last[cam, "sample"] = ts
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, rec["quality"]])
                if ok:
                    buf = self.buffers.setdefault(cam, deque())
                    buf.append((small, jpeg))
                    size = self.buffer_bytes.get(cam, 0) + jpeg.nbytes
                    while buf and (
                        ts - capture_time(buf[0][0]) > rec["pre_seconds"] + 0.001
                        or size > 32 * 1048576
                    ):
                        size -= buf.popleft()[1].nbytes
                    self.buffer_bytes[cam] = size
                    if cam in self.clips:
                        cutoff, writer = self.clips[cam]
                        if ts <= cutoff:
                            self.record(writer, frame, small)
                        else:
                            self.finish_clip(cam)
            if self.run["config"]["recording"]["combined"]:
                self.latest[cam] = (
                    ts,
                    cv2.resize(frame, (320, max(1, round(320 * frame.shape[0] / frame.shape[1])))),
                    small,
                )
                if (
                    ts - self.last.get(("global", "combined"), -math.inf)
                    >= 1 / self.run["config"]["recording"]["fps"]
                ):
                    cols = max(1, math.ceil(math.sqrt(len(self.cameras))))
                    grid = np.zeros(
                        (240 * math.ceil(len(self.cameras) / cols), 320 * cols, 3), np.uint8
                    )
                    for i, (cid, c) in enumerate(self.cameras.items()):
                        x = i % cols * 320
                        y = i // cols * 240
                        item = self.latest.get(cid)
                        if item and 0 <= ts - item[0] < 2:
                            h, w = item[1].shape[:2]
                            scale = min(320 / w, 210 / h)
                            tile = cv2.resize(
                                item[1], (max(1, round(w * scale)), max(1, round(h * scale)))
                            )
                            grid[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
                        cv2.putText(
                            grid,
                            c["name"],
                            (x + 5, y + 230),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 255, 255),
                            1,
                        )
                    self.record(
                        self.writer("combined", cam, "combined", self.run["config"]["recording"]),
                        grid,
                        small
                        | {
                            "source_frames": {
                                key: {
                                    name: entry[2][name]
                                    for name in (
                                        "frame_id",
                                        "captured_at",
                                        "captured_monotonic",
                                        "capture_elapsed_s",
                                    )
                                    if name in entry[2]
                                }
                                for key, entry in self.latest.items()
                                if 0 <= ts - entry[0] < 2
                            }
                        },
                    )
                    self.last["global", "combined"] = ts

    def spatial(self, cam: str, packet: Record, snapshot: Record | None) -> None:
        with self.lock:
            if self.off or not self.run["config"]["recording"]["spatial"]:
                return
            from .spatial import spatial_video_frame

            frame = spatial_video_frame(snapshot, 640, 480)
            self.record(
                self.writer("spatial", cam, "spatial", self.run["config"]["recording"]),
                frame,
                packet,
            )

    def trigger(self, cam: str, ts: float, label: str) -> None:
        with self.lock:
            rec = self.cameras[cam]["recording"]
            if self.off or (
                not rec["events"]
                and rec["mode"] not in ("manual", "uncertainty", "detection", "anomaly")
            ):
                return
            if cam in self.clips:
                until, writer = self.clips[cam]
                self.clips[cam] = (max(until, ts + rec["post_seconds"]), writer)
                return
            key = ("event", cam)
            writer = self.writer(key, cam, "event_" + label, rec)
            self.clips[cam] = (ts + rec["post_seconds"], writer)
            for packet, jpeg in self.buffers.get(cam, ()):
                if ts - rec["pre_seconds"] <= capture_time(packet) <= ts + rec["post_seconds"]:
                    decoded = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                    if decoded is None:
                        raise ValueError("Invalid pre-event buffer image")
                    self.record(writer, decoded.astype(np.uint8, copy=False), packet)

    def finish_clip(self, cam: str) -> None:
        _, writer = self.clips.pop(cam)
        writer.close()
        self.writers.pop(("event", cam), None)

    def close(self) -> None:
        with self.lock:
            self.off = True
            for writer in self.writers.values():
                writer.close()
            self.buffers.clear()
            self.buffer_bytes.clear()
            self.last.clear()
            self.latest.clear()
            self.clips.clear()
