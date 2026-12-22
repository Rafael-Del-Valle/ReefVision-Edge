"""One camera owner per source, bounded latest-frame inference, and independent output control."""

from __future__ import annotations

import copy
import logging
import os
import queue
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

import cv2
import numpy as np
from numpy.typing import NDArray

from reefvision_edge.acquisition_overlay import render
from reefvision_edge.acquisition_video import SegmentWriter
from reefvision_edge.batching import TensorBatcher
from reefvision_edge.db import Database
from reefvision_edge.domain import OutputMetadata, RegisteredModel, TaskOutput
from reefvision_edge.field_timing import Clock, SystemClock
from reefvision_edge.inference import YoloOnnxDetector
from reefvision_edge.instance_raster import shift_mask
from reefvision_edge.media_store import MediaStore
from reefvision_edge.model_registry import ModelRegistry
from reefvision_edge.preview import fit_browser_preview
from reefvision_edge.sources import (
    NewestFrameQueue,
    RecordedVideoSource,
    SourceError,
    SourceFrame,
    camera_source,
)

Packet = dict[str, Any]
FrameCallback = Callable[[str, str, Packet], Any]
StateCallback = Callable[[str, str, str, str | None], None]
LOG = logging.getLogger(__name__)


class CameraWorker:
    def __init__(
        self, service: AcquisitionService, run: str, project: Packet, config: Packet
    ) -> None:
        self.service, self.run, self.config = service, run, config
        self.id = config["id"]
        self.batch_wait_ms = (
            project.get("batch_wait_ms", 12) if project.get("batch_compatible_cameras") else 0
        )
        self.source = service.media_store.get_record(config["source_id"])
        self.options = project.get("recording", {}) | config.get("recording", {})
        self.options.update(run_id=run, camera_id=config["id"])
        self.settings = dict(config.get("overlays", {}))
        self.stopped = threading.Event()
        self.capture_done = threading.Event()
        self.inference_off = threading.Event()
        self.recording_off = threading.Event()
        if project.get("logging_enabled") is False:
            self.recording_off.set()
        self.lock = threading.RLock()
        self.io_lock = threading.Lock()
        self.queue: NewestFrameQueue[Packet] = NewestFrameQueue(1)
        self.raw: Packet | None = None
        self.prediction: Packet | None = None
        self.latencies: deque[float] = deque(maxlen=240)
        self.jpeg_cache: dict[bool, tuple[int, bytes]] = {}
        self.clock = service.clock
        self.since = self.clock.monotonic()
        self.origin = project.get("monotonic_start_s", self.since)
        self.ready = False
        self.epoch = 0
        self.final_state = "completed"
        self.final_detail: str | None = None
        self.stats: Packet = dict(
            state="connecting",
            detail=None,
            frame_id=-1,
            fps=0.0,
            inference_fps=0.0,
            latency_ms=0.0,
            frame_age_ms=0.0,
            inference_frames=0,
            inference_failures=0,
            warmup_frames=0,
            batched_frames=0,
            dropped_frames=0,
            scheduled_skips=0,
            capture_frames=0,
            captured_at=None,
            source_ms=None,
            camera_id=self.id,
            model_id=config.get("model_id"),
            reconnects=0,
            recording_error=None,
            storage_warning=None,
            provider="",
            counts=None,
        )
        self.manual_recording = self.options.get("mode") != "manual"
        self.writers = {}
        self.options["volume_device"] = project.get("volume_devices", {}).get("video_dir")
        self.options["minimum_free_bytes"] = int(project.get("free_space_mb", 64)) * 1024**2
        for kind in ("raw", "annotated"):
            if self.options.get(kind):
                self.writers[kind] = SegmentWriter(
                    Path(project["video_dir"]),
                    project.get("filename_prefix") or project["name"],
                    config["name"],
                    kind,
                    self.options,
                )
        for writer in self.writers.values():
            writer.on_finalized = self.segment_ready
        self.model: RegisteredModel | None = None
        if config.get("model_id"):
            model = service.model_registry.get(config["model_id"])
            updates = {
                key: config[key]
                for key in ("confidence_threshold", "iou_threshold")
                if config.get(key) is not None
            }
            self.model = replace(model, metadata=model.metadata.model_copy(update=updates))
        self.has_inference = self.model is not None
        self.capture_thread = threading.Thread(
            target=self.capture, daemon=True, name=f"edge-capture-{self.id}"
        )
        self.infer_thread = threading.Thread(
            target=self.infer, daemon=True, name=f"edge-infer-{self.id}"
        )

    def segment_ready(self, entry: Packet) -> None:
        if self.service.on_segment is not None:
            self.service.on_segment(self.run, self.id, entry)

    def state(self, state: str, detail: str | None = None) -> None:
        with self.lock:
            changed = (self.stats["state"], self.stats["detail"]) != (state, detail)
            self.stats.update(state=state, detail=detail)
        if changed:
            self.service.on_state(self.run, self.id, state, detail)

    def source_frames(self) -> Iterator[SourceFrame]:
        path = str(self.source["path"])
        if self.source["kind"] == "video":
            source = RecordedVideoSource(Path(path))
            interval = 1 / (source.probe.fps or 30.0)
            # Legacy replay adapters expose a wait() method and use the module clock.
            clock = getattr(self, "clock", time)
            start = clock.monotonic()
            origin_ms: float | None = None
            offset = -interval
            for item in source.frames(presentation_time=True):
                if item.timestamp_ms is None:
                    # Keep preview usable. The missing scientific timestamp stays missing.
                    offset += interval
                else:
                    if origin_ms is None:
                        origin_ms = item.timestamp_ms - item.frame_index * interval * 1000
                    offset = max(offset, (item.timestamp_ms - origin_ms) / 1000)
                if self.stopped.wait(max(0.0, start + offset - clock.monotonic())):
                    return
                yield item
            if self.config.get("loop"):
                self.stopped.wait(max(0.0, start + offset + interval - clock.monotonic()))
            return
        camera = camera_source(path)
        for name in ("width", "height", "fps"):
            value = self.config.get(name)
            if value:
                setattr(camera, name, value)
        if hasattr(camera, "pixel_format"):
            camera.pixel_format = self.config.get("pixel_format", "auto")
        first = True
        for frame in camera.frames(queue_size=1, stop_event=self.stopped):
            if first:
                first = False
                with self.lock:
                    self.stats["capture_mode"] = getattr(camera, "negotiated", None)
            yield frame

    def capture(self) -> None:
        index = failures = 0
        next_due = 0.0
        requested = float(self.config.get("inference_interval_s", 0))
        profile = self.config.get("operating_profile", "maximum_accuracy")
        floors = {
            "maximum_accuracy": 0.0,
            "balanced": 1 / 20,
            "maximum_speed": 0.0,
            "low_power": 0.5,
            "multi_camera": 0.1,
            "long_duration": 0.2,
        }
        interval = max(requested, floors.get(profile, 0.0))
        self.stats.update(operating_profile=profile, effective_inference_interval_s=interval)
        try:
            while not self.stopped.is_set():
                try:
                    for item in self.source_frames():
                        if self.stopped.is_set():
                            break
                        failures = 0
                        sample = self.clock.sample()
                        # The journal may close admission during a blocking read of the clock.
                        if self.stopped.is_set():
                            break
                        now = sample.mono
                        stamp = item.captured_at if item.captured_at is not None else sample.utc
                        capture = (
                            item.captured_monotonic if item.captured_monotonic is not None else now
                        )
                        h, w = item.frame.shape[:2]
                        packet = dict(
                            frame=item.frame,
                            frame_id=index,
                            epoch=self.epoch,
                            captured_at=stamp,
                            captured_monotonic=capture,
                            capture_elapsed_s=capture - self.origin,
                            source_ms=item.timestamp_ms,
                            width=w,
                            height=h,
                            model_id=self.config.get("model_id"),
                        )
                        with self.lock:
                            self.raw = packet
                            if "capture_elapsed_s" in self.stats:
                                gap = max(
                                    0, packet["capture_elapsed_s"] - self.stats["capture_elapsed_s"]
                                )
                                packet["capture_gap_ms"] = gap * 1000
                                self.stats["max_capture_gap_ms"] = max(
                                    self.stats.get("max_capture_gap_ms", 0), gap * 1000
                                )
                            self.stats.update(
                                frame_id=index,
                                capture_frames=index + 1,
                                captured_at=stamp,
                                capture_elapsed_s=capture - self.origin,
                                source_ms=item.timestamp_ms,
                                width=w,
                                height=h,
                                fps=(index + 1) / max(now - self.since, 0.01),
                                elapsed_s=now - self.since,
                            )
                        self.state("receiving")
                        disposition = "inference_off"
                        if self.has_inference and not self.inference_off.is_set():
                            if now >= next_due:
                                disposition = "queued"
                                packet["enqueued_mono"] = self.clock.monotonic()
                                discarded = self.queue.put(packet)
                                packet["queue_depth"] = self.queue.depth
                                if discarded and self.service.on_diagnostic:
                                    drop_time = self.clock.monotonic()
                                    self.service.on_diagnostic(
                                        self.run,
                                        self.id,
                                        discarded
                                        | {
                                            "disposition": "queue_dropped",
                                            "queue_dropped_s": drop_time - self.origin,
                                            "queue_residence_ms": (
                                                drop_time - discarded["enqueued_mono"]
                                            )
                                            * 1000,
                                        },
                                    )
                                next_due = now + interval
                                if profile in {
                                    "balanced",
                                    "low_power",
                                    "multi_camera",
                                    "long_duration",
                                }:
                                    cost = self.stats["latency_ms"] / 1000
                                    interval = max(requested, floors[profile], cost * 1.15)
                                    self.stats["effective_inference_interval_s"] = interval
                                self.stats["dropped_frames"] = self.queue.dropped
                            else:
                                disposition = "scheduled_skip"
                                self.stats["scheduled_skips"] += 1
                        output_started = self.clock.monotonic()
                        if self.service.on_capture is not None:
                            self.service.on_capture(self.run, self.id, packet)
                        self.record("raw", item.frame, packet)
                        if not self.has_inference or self.inference_off.is_set():
                            self.record("annotated", item.frame, packet, annotate=True)
                        output_ms = (self.clock.monotonic() - output_started) * 1000
                        self.stats["capture_output_ms"] = output_ms
                        if self.service.on_diagnostic:
                            self.service.on_diagnostic(
                                self.run,
                                self.id,
                                packet
                                | {"disposition": disposition, "capture_output_ms": output_ms},
                            )
                        index += 1
                    if self.stopped.is_set():
                        break
                    if self.source["kind"] == "video":
                        if not self.config.get("loop"):
                            break
                        self.epoch += 1
                        continue
                    raise SourceError("Live camera stopped delivering frames.")
                except (SourceError, cv2.error, OSError) as exc:
                    if self.stopped.is_set():
                        break
                    if self.source["kind"] == "video":
                        raise
                    failures += 1
                    self.epoch += 1
                    self.stats["reconnects"] += 1
                    with self.lock:
                        self.raw = self.prediction = None
                        self.jpeg_cache.clear()
                    self.state("reconnecting", str(exc))
                    if self.stopped.wait(min(30.0, 0.25 * 2 ** min(failures - 1, 7))):
                        break
        except Exception as exc:
            self.final_state, self.final_detail = "error", str(exc)
            LOG.exception("Camera %s acquisition stopped", self.id)
        finally:
            self.capture_done.set()

    def record(
        self, kind: str, frame: NDArray[np.uint8], packet: Packet, *, annotate: bool = False
    ) -> None:
        writer = self.writers.get(kind)
        if writer is None or self.recording_off.is_set():
            return
        mode = self.options.get("mode", "continuous")
        if mode == "scheduled":
            now = datetime.fromtimestamp(packet["captured_at"]).strftime("%H:%M")
            begin, end = (
                self.options.get("schedule_start", "00:00"),
                self.options.get("schedule_end", "23:59"),
            )
            if not (begin <= now <= end if begin <= end else now >= begin or now <= end):
                return
        elif mode not in {"continuous", "manual"}:
            return
        if mode == "manual" and not self.manual_recording:
            return
        problem = None
        with self.io_lock:
            if self.recording_off.is_set():
                return
            try:
                if annotate:
                    frame = render(frame, packet, self.settings, self.stats, self.config.get("roi"))
                writer.write(frame, packet)
                self.stats["storage_warning"] = writer.warning or None
            except Exception as exc:
                self.recording_off.set()
                self.stats["recording_error"] = str(exc)
                problem = str(exc)
        if problem is not None:
            self.stop_recording()
            self.service.on_state(self.run, self.id, "recording_error", problem)

    def stop_recording(self) -> None:
        self.recording_off.set()
        problems = []
        with self.io_lock:
            for writer in self.writers.values():
                try:
                    writer.close()
                except (OSError, cv2.error) as exc:
                    self.stats["recording_error"] = str(exc)
                    problems.append(str(exc))
        for problem in problems:
            self.service.on_state(self.run, self.id, "recording_error", problem)

    def predict(self, detector: YoloOnnxDetector, packet: Packet) -> Packet:
        frame = packet["frame"]
        x = y = 0
        roi = self.config.get("roi")
        if roi:
            h, w = frame.shape[:2]
            x, y, right, bottom = (round(n * d) for n, d in zip(roi, (w, h, w, h), strict=True))
            frame = frame[y : max(y + 1, bottom), x : max(x + 1, right)]
        before = detector.batched_calls
        waiting = self.clock.monotonic()
        batcher = detector.batcher
        previous_wait = batcher.slot_wait_s() if batcher else 0.0
        with self.service.slots if detector.batcher is None else nullcontext():
            started = self.clock.monotonic()
            packet["inference_start_s"] = started - self.origin
            try:
                result = detector.predict(frame, self.config.get("profile", "full_frame"))
            finally:
                packet["inference_end_s"] = self.clock.monotonic() - self.origin
                packet["compute_wait_ms"] = (
                    (batcher.slot_wait_s() - previous_wait) if batcher else (started - waiting)
                ) * 1000
        with self.lock:
            self.stats["batched_frames"] += int(detector.batched_calls > before)
        objects = [asdict(obj) for obj in result.detections]
        details = result.details.copy()
        if roi:
            for point in details.get("pose", {}).get("landmarks", []):
                if point["visible"]:
                    point["x"] += x
                    point["y"] += y
            for obj in objects:
                obj["raster"] = shift_mask(obj["raster"], x, y)
                x1, y1, x2, y2 = obj["box"]
                obj["box"] = (x1 + x, y1 + y, x2 + x, y2 + y)
                obj["oriented_corners"] = [(px + x, py + y) for px, py in obj["oriented_corners"]]
                obj["keypoints"] = [
                    (px + x, py + y, conf) if conf > 0 else (0.0, 0.0, 0.0)
                    for px, py, conf in obj["keypoints"]
                ]
            for obj in [*objects, *details.get("regions", [])]:
                obj["mask"] = [[(px + x, py + y) for px, py in poly] for poly in obj["mask"]]
        for obj in objects:
            if not obj["raster"]:
                obj.pop("raster")
        meta = detector.model.metadata
        if meta.task != "oriented_detection":
            for obj in objects:
                obj.pop("oriented_corners", None)
        if isinstance(meta.output, TaskOutput) and meta.output.skeleton:
            details["skeleton"] = meta.output.skeleton
        counts = None
        if meta.countable and result.status == "ok":
            totals = Counter(o["class_name"] for o in objects)
            counts = {name: totals[name] for _, name in sorted(meta.classes.items())}
        return packet | dict(
            status=result.status,
            objects=objects,
            counts=counts,
            details=details,
            provider=result.provider,
            latency_ms=result.latency_ms,
            task=meta.task,
        )

    def infer(self) -> None:
        detector = None
        try:
            if self.model is not None:
                device = self.config.get("compute_device") or self.config.get("compute", "auto")
                detector = self.service.new_detector(
                    self.model, "nvidia" if device == "gpu" else device
                )
                if self.batch_wait_ms:
                    self.service.configure_batcher(self.run, detector, self.batch_wait_ms)
                detector.tile_overlap_y = self.config.get("tile_overlap_y")
                detector.tile_settings = (
                    self.config.get("tile_width", 1920),
                    self.config.get("tile_height", 1344),
                    self.config.get("tile_overlap", 0.4),
                )
            epoch = 0
            while True:
                try:
                    packet = self.queue.get(timeout=0.1)
                except queue.Empty:
                    if self.capture_done.is_set():
                        break
                    continue
                if detector is None or self.inference_off.is_set():
                    continue
                if packet["epoch"] != epoch:
                    detector.window.clear()
                    epoch = packet["epoch"]
                packet = packet.copy()
                packet["queue_ms"] = (self.clock.monotonic() - packet["enqueued_mono"]) * 1000
                try:
                    packet = self.predict(detector, packet)
                except Exception as exc:
                    packet = packet | dict(
                        status="failed", objects=[], counts=None, details={"error": str(exc)}
                    )
                with self.lock:
                    self.stats["inference_frames"] += 1
                    if packet["status"] == "ok":
                        self.latencies.append(float(packet["latency_ms"]))
                    elif packet["status"] == "warming":
                        self.stats["warmup_frames"] += 1
                    else:
                        self.stats["inference_failures"] += 1
                    self.stats.update(
                        latency_ms=packet.get("latency_ms", 0),
                        provider=packet.get("provider", ""),
                        counts=packet["counts"],
                        inference_error=packet["details"].get("error"),
                        queue_ms=packet["queue_ms"],
                        compute_wait_ms=packet.get("compute_wait_ms"),
                        frame_age_ms=max(
                            0.0, (self.clock.monotonic() - packet["captured_monotonic"]) * 1000
                        ),
                        inference_fps=self.stats["inference_frames"]
                        / max(0.01, self.clock.monotonic() - self.since),
                    )
                callback_start = self.clock.monotonic()
                packet["callback_start_s"] = callback_start - self.origin
                updated = self.service.on_frame(self.run, self.id, packet)
                callback_end = self.clock.monotonic()
                packet.update(
                    callback_end_s=callback_end - self.origin,
                    callback_ms=(callback_end - callback_start) * 1000,
                )
                if isinstance(updated, list):
                    packet["objects"] = updated
                elif isinstance(updated, dict) and "objects" in updated:
                    packet["objects"] = updated["objects"]
                with self.lock:
                    self.prediction = packet
                    self.jpeg_cache.pop(False, None)
                output_started = self.clock.monotonic()
                self.record("annotated", packet["frame"], packet, annotate=True)
                output_ms = (self.clock.monotonic() - output_started) * 1000
                self.stats.update(
                    annotation_output_ms=output_ms, prediction_db_ms=packet.get("prediction_db_ms")
                )
                if self.service.on_diagnostic:
                    self.service.on_diagnostic(
                        self.run, self.id, packet | {"annotation_output_ms": output_ms}
                    )
        except Exception as exc:
            self.final_state, self.final_detail = "error", str(exc)
            self.stopped.set()
            LOG.exception("Camera %s inference stopped", self.id)
        finally:
            self.capture_done.wait()
            self.inference_off.set()
            self.stop_recording()
            state = (
                "stopped"
                if self.stopped.is_set() and self.final_state != "error"
                else self.final_state
            )
            self.state(state, self.final_detail)

    def status(self, *, compact: bool = False) -> Packet:
        with self.lock, self.io_lock:
            result = self.stats | dict(
                recording=bool(self.writers)
                and self.manual_recording
                and not self.recording_off.is_set(),
                inference=self.has_inference and not self.inference_off.is_set(),
                recordings=[]
                if compact
                else [r for w in self.writers.values() for r in w.finished],
                segment_count=sum(w.segment_count for w in self.writers.values()),
                recorded_frames=sum(w.total_frames for w in self.writers.values()),
            )
            result["queue_depth"] = self.queue.depth
            result["latency_samples"] = len(self.latencies)
            if self.latencies:
                p50, p95 = np.percentile(self.latencies, (50, 95))
                result.update(inference_p50_ms=float(p50), inference_p95_ms=float(p95))
            if self.queue.dropped and self.queue.dropped > 0.1 * max(
                1, self.stats["inference_frames"]
            ):
                result["resource_warning"] = (
                    "Inference backlog discarded more than 10% of scheduled camera frames."
                )
            return result

    def preview(self, raw: bool) -> tuple[bytes, int, float]:
        with self.lock:
            item = self.raw
            prediction = self.prediction
            if item is None:
                raise KeyError("Camera has no current frame.")
            if (
                not raw
                and prediction
                and item["epoch"] == prediction["epoch"]
                and (0 <= item["captured_monotonic"] - prediction["captured_monotonic"] <= 0.4)
            ):
                item = prediction
            key = item["frame_id"]
            cached = self.jpeg_cache.get(raw)
            if cached and cached[0] == key:
                return cached[1], key, item["captured_at"]
            settings = dict(self.settings)
        frame = item["frame"]
        if not raw:
            frame = render(frame, item, settings, self.stats, self.config.get("roi"))
        ok, buf = cv2.imencode(".jpg", fit_browser_preview(frame), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise SourceError("Preview could not be encoded.")
        value = buf.tobytes()
        with self.lock:
            self.jpeg_cache[raw] = (key, value)
        return value, key, item["captured_at"]


class AcquisitionService:
    def __init__(
        self,
        database: Database,
        model_registry: ModelRegistry,
        media_store: MediaStore,
        on_frame: FrameCallback,
        on_state: StateCallback,
        *,
        clock: Clock | None = None,
    ):
        self.clock = clock or SystemClock()
        self.on_diagnostic: FrameCallback | None = None
        self.database, self.model_registry, self.media_store = database, model_registry, media_store
        self.on_frame, self.on_state = on_frame, on_state
        self.on_capture: FrameCallback | None = None
        self.on_segment: FrameCallback | None = None
        self.runs: OrderedDict[str, dict[str, CameraWorker]] = OrderedDict()
        self.lock = threading.RLock()
        self.model_lock = threading.Lock()
        self.templates: WeakValueDictionary[tuple[str, str, int, int], YoloOnnxDetector] = (
            WeakValueDictionary()
        )
        self.slots = threading.BoundedSemaphore(max(1, min(4, (os.cpu_count() or 2) // 2)))
        self.batchers: WeakValueDictionary[tuple[str, int], TensorBatcher] = WeakValueDictionary()

    def configure_batcher(self, run_id: str, detector: YoloOnnxDetector, wait_ms: int) -> None:
        output = detector.model.metadata.output
        if not isinstance(output, OutputMetadata) or output.layout != "Bx(4+classes)xN":
            return
        key = (run_id, id(detector.session))
        with self.model_lock:
            batcher = self.batchers.get(key)
            if batcher is None:
                batcher = TensorBatcher(detector.session, detector.input_name, self.slots, wait_ms)
                self.batchers[key] = batcher
            detector.batcher = batcher

    def new_detector(self, model: RegisteredModel, device: str) -> YoloOnnxDetector:
        stat = model.path.stat()
        key = (model.id, device, stat.st_mtime_ns, stat.st_size)
        with self.model_lock:
            template = self.templates.get(key)
            if template is None:
                template = YoloOnnxDetector(model, device)
                if template.resolution.active_provider != "CPUExecutionProvider":
                    # Verify the provider before sharing the ORT session.
                    warm_frame = np.zeros((32, 32, 3), np.uint8)
                    for _ in range(template.window.maxlen or 1):
                        template.predict(warm_frame)
                    template.window.clear()
                self.templates[key] = template
            detector = copy.copy(template)
            detector.model = model
            detector.window = deque(maxlen=template.window.maxlen)
            detector.shared_template = template
            return detector

    def start(self, run_id: str, project: Packet) -> None:
        with self.lock:
            if run_id in self.runs:
                raise ValueError("Acquisition already started for this run.")
            workers = {
                cam["id"]: CameraWorker(self, run_id, project, cam) for cam in project["cameras"]
            }
            live = [str(w.source["path"]) for w in workers.values() if w.source["kind"] == "camera"]
            busy = {
                str(w.source["path"])
                for group in self.runs.values()
                for w in group.values()
                if w.source["kind"] == "camera" and w.capture_thread.is_alive()
            }
            if busy.intersection(live) or len(live) != len(set(live)):
                raise ValueError("A selected live camera already has a capture owner.")
            for key in list(self.runs):
                if all(
                    w.stats["state"] in {"completed", "stopped", "error"}
                    for w in self.runs[key].values()
                ):
                    del self.runs[key]
            self.runs[run_id] = workers
            for worker in workers.values():
                worker.capture_thread.start()
                worker.infer_thread.start()

    def status(self, run_id: str, *, compact: bool = False) -> dict[str, Packet]:
        with self.lock:
            workers = self.runs[run_id].copy()
        return {key: worker.status(compact=compact) for key, worker in workers.items()}

    def jpeg(self, run_id: str, camera_id: str, raw: bool = False) -> bytes:
        return self.preview(run_id, camera_id, raw)[0]

    def preview(self, run_id: str, camera_id: str, raw: bool) -> tuple[bytes, int, float]:
        return self.runs[run_id][camera_id].preview(raw)

    def overlays(self, run_id: str, camera_id: str, settings: Packet) -> None:
        worker = self.runs[run_id][camera_id]
        with worker.lock:
            worker.settings = worker.settings | settings
            worker.jpeg_cache.clear()

    def resume_recording(self, run_id: str) -> None:
        for worker in self.runs[run_id].values():
            if not worker.capture_done.is_set():
                with worker.io_lock:
                    worker.manual_recording = True
                    worker.stats["recording_error"] = None
                    worker.recording_off.clear()

    def stop_recording(self, run_id: str) -> None:
        for worker in self.runs[run_id].values():
            worker.stop_recording()

    def stop_inference(self, run_id: str) -> None:
        for worker in self.runs[run_id].values():
            worker.inference_off.set()
            self.on_state(run_id, worker.id, "inference_stopped", None)

    def close_admission(self, run_id: str) -> None:
        """Signal all producers without joining threads or touching storage."""
        for worker in self.runs.get(run_id, {}).values():
            worker.stopped.set()

    def stop(self, run_id: str) -> None:
        self.close_admission(run_id)
        workers = self.runs.get(run_id, {})
        deadline = time.monotonic() + 15
        for worker in workers.values():
            for thread in (worker.capture_thread, worker.infer_thread):
                if thread is not threading.current_thread():
                    thread.join(max(0.0, deadline - time.monotonic()))
                    if thread.is_alive():
                        raise SourceError("Capture or inference is still releasing resources.")
