"""Constrained OpenCV camera interfaces. Pipeline strings are assembled from validated fields."""

from __future__ import annotations

import os
import platform
import re
import threading
from collections.abc import Iterator
from typing import cast
from urllib.parse import urlsplit

import cv2
import numpy as np
from numpy.typing import NDArray

from reefvision_edge.field_timing import SystemClock
from reefvision_edge.sources import SourceError, SourceFrame


class StreamCamera:
    def __init__(self, identifier: str) -> None:
        self.identifier = identifier
        self.dropped_frames = 0
        self.width, self.height, self.fps = 1280, 720, 30.0
        if identifier.startswith(("rtsp://", "rtsps://")):
            url = urlsplit(identifier)
            if not url.hostname or url.username or url.password or url.query or url.fragment:
                raise SourceError(
                    "Use a credential-free RTSP address or a station stream reference."
                )
        elif identifier.startswith("stream:") and re.fullmatch(
            r"stream:[A-Z][A-Z0-9_]{0,48}", identifier
        ):
            pass
        elif not re.fullmatch(r"csi:[0-7]|gige:[\w.-]{1,64}", identifier):
            raise SourceError("Expected an RTSP address, stream:NAME, csi:INDEX, or gige:DEVICE.")

    def frames(
        self, queue_size: int = 1, stop_event: threading.Event | None = None
    ) -> Iterator[SourceFrame]:
        source = self.identifier
        if source.startswith("stream:"):
            source = os.environ.get("REEFVISION_STREAM_" + source[7:], "")
            if not source.startswith(("rtsp://", "rtsps://")):
                raise SourceError("Set the station stream reference to an RTSP URL.")
        if source.startswith(("csi:", "gige:")):
            if platform.system() != "Linux":
                raise SourceError("CSI and Aravis GigE capture need Linux GStreamer support.")
            pipeline = (
                f"nvarguscamerasrc sensor-id={source[4:]} ! "
                f"video/x-raw(memory:NVMM),width={self.width},height={self.height},"
                f"framerate={int(self.fps)}/1 ! nvvidconv ! video/x-raw,format=BGRx ! "
                if source.startswith("csi:")
                else f"aravissrc camera-name={source[5:]} ! "
            )
            cap = cv2.VideoCapture(
                pipeline
                + "videoconvert ! video/x-raw,format=BGR ! appsink max-buffers=1 drop=true",
                cv2.CAP_GSTREAMER,
            )
        else:
            cap = cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500],
            )
        try:
            if not cap.isOpened():
                raise SourceError(
                    "Stream unavailable. Check runtime decoder, address and connection."
                )
            clock = SystemClock()
            origin = clock.monotonic()
            index = 0
            while stop_event is None or not stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise SourceError("Camera stream stopped delivering frames.")
                stamp = clock.sample()
                yield SourceFrame(
                    index,
                    (stamp.mono - origin) * 1000,
                    cast(NDArray[np.uint8], frame),
                    stamp.utc,
                    stamp.mono,
                )
                index += 1
        finally:
            cap.release()
