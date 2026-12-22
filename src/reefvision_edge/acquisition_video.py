"""Independently finalized camera segments with frame-aligned capture timestamps."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np
from numpy.typing import NDArray

from reefvision_edge.geometry import letterbox

CODECS = {"MJPG": ".avi", "mp4v": ".mp4", "avc1": ".mp4", "FFV1": ".avi"}


def filename_part(value: str) -> str:
    return re.sub(r"[^\w-]+", "_", value, flags=re.UNICODE).strip("._ ")[:55] or "Station"


def capture_time(packet: dict[str, Any]) -> float:
    """Legacy offline callers may supply UTC only. Live workers always supply both."""
    mono = packet.get("captured_monotonic")
    return float(packet["captured_at"] if mono is None else mono)


class SegmentWriter:
    """Single writer owner. Incomplete segments retain their partial suffix and ledger."""

    def __init__(
        self, directory: Path, project: str, camera: str, kind: str, settings: dict[str, Any]
    ):
        self.directory = directory
        self.volume_device: int | None = settings.get("volume_device")
        self.kind = kind
        self.identities = {k: settings[k] for k in ("run_id", "camera_id") if settings.get(k)}
        self.stem = "_".join(map(filename_part, [project, camera, kind]))
        self.fps = float(settings.get("fps") or 15)
        self.duration = float(settings.get("segment_seconds") or 300)
        self.codec = str(settings.get("codec") or "mp4v")
        if self.codec.upper() in {"MJPG", "FFV1"}:
            self.codec = self.codec.upper()
        self.width = int(settings.get("width") or 0)
        self.height = int(settings.get("height") or 0)
        self.quality = settings.get("quality")
        if self.codec not in CODECS or not 0.1 <= self.fps <= 240 or self.duration <= 0:
            raise ValueError("Unsupported video codec, FPS, or segment duration.")
        if bool(self.width) != bool(self.height) or max(self.width, self.height) > 8192:
            raise ValueError("Set both recording dimensions, up to 8192 pixels.")
        # Use the encoder's milliframe precision for the playback grid only.
        # Keep scientific capture and observation times at original precision.
        self.fps = round(self.fps, 3)
        self.min_free = max(1, int(settings.get("minimum_free_bytes") or 64 * 1024**2))
        self.writer: cv2.VideoWriter | None = None
        self.ledger: TextIO | None = None
        self.finished: deque[dict[str, Any]] = deque(maxlen=128)
        self.on_finalized: Callable[[dict[str, Any]], None] | None = None
        self.segment_count = self.total_frames = self.number = 0
        self.first = self.last = 0.0
        self.monotonic = False
        self.previous: tuple[NDArray[np.uint8], dict[str, Any]] | None = None
        self.pending = False
        self.last_space_check = float("-inf")
        self.warning = ""
        self.count = 0
        self.quality_applied = False

    def check_volume(self) -> None:
        if self.volume_device is not None and self.directory.stat().st_dev != self.volume_device:
            raise OSError("Selected recording volume was replaced. Reconnect the original volume.")

    def _open(self, frame: NDArray[np.uint8], instant: float) -> None:
        self.check_volume()
        # The exclusive sidecar reserves this name even across processes or a previous crash.
        if not self.directory.is_dir():
            raise OSError("Selected recording directory is unavailable.")
        while True:
            self.number += 1
            stem = f"{self.stem}_{self.number:03d}"
            self.path = self.directory / (stem + CODECS[self.codec])
            self.partial = self.directory / (stem + ".partial" + CODECS[self.codec])
            self.timestamps = self.directory / (stem + ".frames.jsonl")
            if self.path.exists() or self.partial.exists():
                continue
            try:
                self.ledger = self.timestamps.open("x", encoding="utf-8")
            except FileExistsError:
                continue
            break
        h, w = frame.shape[:2]
        self.size = (self.width or w - w % 2, self.height or h - h % 2)
        if min(self.size) < 2 or any(v % 2 for v in self.size):
            self.close()
            raise ValueError("Video recording dimensions must be positive even numbers.")
        fourcc = cv2.VideoWriter_fourcc(*self.codec)  # type: ignore[attr-defined]
        backend = cv2.CAP_ANY
        if self.codec == "MJPG":
            # The native Windows MJPEG writer opens narrow paths and can create a
            # misnamed file. Choose FFmpeg before opening a Unicode destination.
            unicode_windows_path = os.name == "nt" and not str(self.partial).isascii()
            # OpenCV's native AVI writer rounds fractional rates to whole Hz.
            if unicode_windows_path or not self.fps.is_integer():
                backend = cv2.CAP_FFMPEG
            else:
                backend = cv2.CAP_OPENCV_MJPEG
        self.writer = cv2.VideoWriter(str(self.partial), backend, fourcc, self.fps, self.size)
        if not self.writer.isOpened():
            self.close()
            raise OSError(f"Video encoder {self.codec} unavailable in this runtime.")
        self.quality_applied = bool(
            self.quality is not None
            and self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, float(self.quality))
        )
        self.count = 0
        self.first = instant

    def write(self, frame: NDArray[np.uint8], packet: dict[str, Any]) -> None:
        utc = float(packet["captured_at"])
        stamp = capture_time(packet)
        monotonic = packet.get("captured_monotonic") is not None
        if not math.isfinite(stamp) or not math.isfinite(utc):
            raise ValueError("Nonfinite recording clock.")
        current = time.monotonic()
        if current >= self.last_space_check + 1:
            self.check_volume()
            remaining = shutil.disk_usage(self.directory).free
            if remaining < self.min_free:
                self._finish_segment()
                raise OSError("Recording stopped at the configured free-space reserve.")
            self.warning = (
                "Recording volume is approaching its free-space reserve."
                if remaining < 2 * self.min_free
                else ""
            )
            self.last_space_check = current
        if self.pending and monotonic:
            assert self.previous is not None
            if stamp < capture_time(self.previous[1]):
                self.close()
            elif stamp < self.first + self.count / self.fps:
                return  # Still in the same unconfirmed slot. Keep its first source.
            else:
                self._emit(*self.previous, held=False)
                self.pending = False
        if self.writer is not None and (
            self.monotonic != monotonic
            or stamp < self.last
            or stamp - self.first >= self.duration
            or (self.kind != "timelapse" and stamp - self.last > max(2.0, 2 / self.fps))
        ):
            self.close()
        if self.writer is None:
            self._open(frame, stamp)
            self.monotonic = monotonic
            self.first_utc = self.start_utc = self.end_utc = utc
        assert self.writer is not None and self.ledger is not None
        slot = self.count if self.kind == "timelapse" else round((stamp - self.first) * self.fps)
        if slot < self.count:
            return
        if frame.shape[1::-1] != self.size:
            frame = letterbox(frame, *self.size)[0]
        info = {
            **self.identities,
            "frame_id": packet["frame_id"],
            "captured_at": utc,
            "source_ms": packet.get("source_ms"),
        }
        if monotonic:
            info["captured_monotonic"] = stamp
        for key in (
            "capture_elapsed_s",
            "pair_id",
            "profile_id",
            "left_frame_id",
            "right_frame_id",
            "source_frames",
        ):
            if key in packet:
                info[key] = packet[key]
        while self.previous is not None and self.count < slot:
            self._emit(*self.previous, held=True)
        # Nearest-grid rounding can project a tick past the acquisition cutoff.
        # Keep one early frame until another admitted capture reaches that tick.
        # Finalization time is never evidence that acquisition continued.
        if monotonic and self.kind != "timelapse" and self.first + slot / self.fps > stamp:
            self.previous = (frame.copy(), info)
            self.pending = True
            return
        self._emit(frame, info, held=False)
        self.previous = (frame, info)

    def _emit(self, frame: NDArray[np.uint8], info: dict[str, Any], *, held: bool) -> None:
        assert self.writer is not None and self.ledger is not None
        self.writer.write(frame)
        row = info | {
            "frame": self.count,
            # The playback grid is anchored to the first capture. Scientific UTC
            # is captured_at and may move backwards relative to this grid.
            "presentation_utc": self.first_utc + self.count / self.fps,
            "held": held,
        }
        if self.monotonic:
            row["presentation_monotonic"] = self.first + self.count / self.fps
        self.ledger.write(json.dumps(row, separators=(",", ":")) + "\n")
        if not held:
            self.last = capture_time(info)
            self.start_utc = min(self.start_utc, info["captured_at"])
            self.end_utc = max(self.end_utc, info["captured_at"])
        self.count += 1
        self.total_frames += 1

    def close(self) -> None:
        # The next grid tick is outside the observed acquisition horizon. Keep
        # its selected source in a terminal clip anchored at capture time.
        # The ordinary prefix keeps both its time base and all existing frames.
        terminal = self.previous if self.pending else None
        self._finish_segment()
        if terminal is None:
            return
        self.check_volume()
        if shutil.disk_usage(self.directory).free < self.min_free:
            raise OSError("Terminal source could not be saved at the free-space reserve.")
        frame, info = terminal
        self._open(frame, capture_time(info))
        self.monotonic = True
        self.first_utc = self.start_utc = self.end_utc = info["captured_at"]
        try:
            self._emit(frame, info, held=False)
        finally:
            self._finish_segment()

    def _finish_segment(self) -> None:
        writer, ledger = self.writer, self.ledger
        self.writer = self.ledger = None
        self.previous = None
        self.pending = False
        try:
            if writer is not None:
                writer.release()
        finally:
            if ledger is not None:
                try:
                    ledger.flush()
                    os.fsync(ledger.fileno())
                finally:
                    ledger.close()
        if writer is None or self.count == 0:
            return
        self.check_volume()
        capture = cv2.VideoCapture(str(self.partial))
        try:
            if (
                not capture.isOpened()
                or not capture.read()[0]
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != self.count
                or abs(capture.get(cv2.CAP_PROP_FPS) - self.fps) > 1e-6
            ):
                raise OSError("Video segment verification failed. Partial file retained.")
        finally:
            capture.release()
        with self.partial.open("rb+") as stream:
            os.fsync(stream.fileno())
        if self.path.exists():
            raise FileExistsError("A file was created at the reserved video destination.")
        self.partial.rename(self.path)
        self.segment_count += 1
        self.finished.append(
            {
                "kind": self.kind,
                "path": str(self.path),
                "timestamps_path": str(self.timestamps),
                "frame_count": self.count,
                "start": self.start_utc,
                "end": self.end_utc,
                "capture_duration_s": self.last - self.first,
                "codec": self.codec,
                "quality_applied": self.quality_applied,
                "width": self.size[0],
                "height": self.size[1],
                "fps": self.fps,
            }
        )
        self.count = 0
        if self.on_finalized is not None:
            self.on_finalized(self.finished[-1])
