"""Worker-local reusable scratch arrays for one bounded render.

A ScratchPool lives only for a single render call; each strip worker thread
gets its own Scratch, so buffers are reused across that worker's strips and are
released when the render returns or is cancelled. This is temporary process
memory, never part of the shared 512 MiB retained linear-cache budget.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import os
import threading

import numpy as np

STRIP_WORKERS = min(4, max(1, os.cpu_count() or 1))
STRIP_POOL = ThreadPoolExecutor(max_workers=STRIP_WORKERS, thread_name_prefix="photo-strip")
_STRIP_WORKER_STATE = threading.local()
_SENTINEL = object()


def in_strip_worker() -> bool:
    """True while running inside a bounded strip worker task on STRIP_POOL."""
    return bool(getattr(_STRIP_WORKER_STATE, "active", False))


@contextmanager
def strip_worker_scope():
    """Mark the current thread inside a strip worker so nested calls stay serial."""
    previous = in_strip_worker()
    _STRIP_WORKER_STATE.active = True
    try:
        yield
    finally:
        _STRIP_WORKER_STATE.active = previous


def resolve_strip_workers(workers: int | None) -> int:
    """Validate and clamp an optional explicit worker count to [1, STRIP_WORKERS]."""
    if workers is None:
        return STRIP_WORKERS
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("Worker count must be a positive integer.")
    return min(STRIP_WORKERS, workers)


def run_strip_tasks(
    items,
    worker_fn,
    *,
    workers: int,
    cancel=None,
    pool=None,
    on_result=None,
) -> None:
    """Execute bounded concurrent strip tasks with sliding-window scheduling and clean teardown."""
    target_pool = STRIP_POOL if pool is None else pool
    pending = iter(items)
    in_flight: set = set()
    active_futs: set = set()

    def wrapped(item):
        with strip_worker_scope():
            return worker_fn(item)

    try:
        for _ in range(workers):
            nxt = next(pending, _SENTINEL)
            if nxt is _SENTINEL:
                break
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            fut = target_pool.submit(wrapped, nxt)
            in_flight.add(fut)
            active_futs.add(fut)
        while in_flight:
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                active_futs.discard(fut)
                value = fut.result()
                if on_result is not None:
                    on_result(value)
                nxt = next(pending, _SENTINEL)
                if nxt is not _SENTINEL:
                    if cancel is not None and cancel.is_set():
                        raise CancelledError()
                    new_fut = target_pool.submit(wrapped, nxt)
                    in_flight.add(new_fut)
                    active_futs.add(new_fut)
    finally:
        for fut in active_futs:
            fut.cancel()
        for fut in active_futs:
            if not fut.cancelled():
                try:
                    fut.result()
                except Exception:
                    pass


class Scratch:
    """Named flat buffers; get() returns a C-contiguous view of the requested shape.

    Callers must treat returned arrays as uninitialized and must not retain
    them beyond the current strip: the next get() with the same name reuses
    the memory.
    """

    def __init__(self) -> None:
        self._buffers: dict[tuple[str, np.dtype], np.ndarray] = {}

    def get(self, name: str, shape, dtype) -> np.ndarray:
        dtype = np.dtype(dtype)
        count = 1
        for dimension in shape:
            count *= int(dimension)
        key = (name, dtype)
        buffer = self._buffers.get(key)
        if buffer is None or buffer.size < count:
            buffer = np.empty(count, dtype)
            self._buffers[key] = buffer
        return buffer[:count].reshape(shape)

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for buffer in self._buffers.values())


class ScratchPool:
    """One Scratch per worker thread for the lifetime of one render."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scratch: dict[int, Scratch] = {}

    def for_thread(self) -> Scratch:
        ident = threading.get_ident()
        with self._lock:
            scratch = self._scratch.get(ident)
            if scratch is None:
                scratch = self._scratch[ident] = Scratch()
            return scratch

    @property
    def nbytes(self) -> int:
        with self._lock:
            return sum(scratch.nbytes for scratch in self._scratch.values())
