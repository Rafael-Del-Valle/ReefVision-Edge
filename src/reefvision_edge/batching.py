"""Pair at most two ready camera tensors from one registered session and named run."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, TimeoutError
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

Reply = tuple[list[NDArray[Any]], int]
Request = tuple[NDArray[Any], Future[Reply], list[float]]


class TensorBatcher:
    def __init__(
        self,
        session: ort.InferenceSession,
        input_name: str,
        slots: threading.BoundedSemaphore,
        wait_ms: int,
    ) -> None:
        self.session = session
        self.input_name = input_name
        self.slots = slots
        self.wait = wait_ms / 1000
        self.lock = threading.Lock()
        self.pending: Request | None = None
        self.timing = threading.local()

    def slot_wait_s(self) -> float:
        """Cumulative semaphore wait for this calling worker, including shared batches."""
        return float(getattr(self.timing, "slot_wait_s", 0.0))

    def run(self, tensor: NDArray[Any]) -> Reply:
        reply: Future[Reply] = Future()
        wait = [0.0]
        request = (tensor, reply, wait)
        try:
            return self._dispatch(request)
        finally:
            self.timing.slot_wait_s = self.slot_wait_s() + wait[0]

    def _dispatch(self, request: Request) -> Reply:
        reply = request[1]
        with self.lock:
            peer = self.pending
            self.pending = request if peer is None else None
        if peer is not None:
            self._execute([peer, request])
        else:
            try:
                return reply.result(timeout=self.wait)
            except TimeoutError:
                with self.lock:
                    run_alone = self.pending is request
                    if run_alone:
                        self.pending = None
                if run_alone:
                    self._execute([request])
        return reply.result()

    def _execute(self, requests: list[Request]) -> None:
        try:
            size = len(requests)
            values = (
                requests[0][0] if size == 1 else np.concatenate([r[0] for r in requests], axis=0)
            )
            start = time.perf_counter()
            with self.slots:
                seconds = time.perf_counter() - start
                for _, _, wait in requests:
                    wait[0] = seconds
                outputs = self.session.run(None, {self.input_name: values})
            if not outputs or any(output.shape[0] != size for output in outputs):
                raise ValueError("The registered model returned a different batch size.")
            for i, (_, future, _) in enumerate(requests):
                future.set_result(([o[i : i + 1] for o in outputs], size))
        except Exception as exc:
            for _, future, _ in requests:
                if not future.done():
                    future.set_exception(exc)
