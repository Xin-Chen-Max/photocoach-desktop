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


_MIN_RECYCLE_BYTES = 4096
_MAX_FREE_BUFFERS = 32
_MAX_FREE_BYTES = 8 * 1024 * 1024


class Scratch:
    """Named flat buffers; get() returns a C-contiguous view of the requested shape.

    Callers must treat returned arrays as uninitialized and must not retain
    them beyond the current strip or stage(): the next get() with the same name
    reuses the memory, and stage() exit recycles stage-local allocations.
    """

    def __init__(self) -> None:
        self._buffers: dict[tuple[str, np.dtype], np.ndarray] = {}
        self._free: list[np.ndarray] = []
        self._free_bytes = 0
        self._stage_frames: list[set[tuple[str, np.dtype]]] = []

    def _recycle_raw(self, raw: np.ndarray) -> None:
        nb = raw.nbytes
        if nb < _MIN_RECYCLE_BYTES or nb > _MAX_FREE_BYTES:
            return
        self._free.append(raw)
        self._free_bytes += nb
        while len(self._free) > _MAX_FREE_BUFFERS or self._free_bytes > _MAX_FREE_BYTES:
            smallest_idx = min(range(len(self._free)), key=lambda idx: self._free[idx].nbytes)
            removed = self._free.pop(smallest_idx)
            self._free_bytes -= removed.nbytes

    @contextmanager
    def stage(self):
        """Recycle buffers newly introduced inside this scope when the stage finishes."""
        owned: set[tuple[str, np.dtype]] = set()
        self._stage_frames.append(owned)
        try:
            yield
        finally:
            self._stage_frames.pop()
            for key in owned:
                buf = self._buffers.pop(key, None)
                if buf is not None:
                    self._recycle_raw(buf.view(np.uint8))

    def get(self, name: str, shape, dtype) -> np.ndarray:
        dtype = np.dtype(dtype)
        count = 1
        for dimension in shape:
            count *= int(dimension)
        if count <= 0:
            return np.empty(shape, dtype)
        key = (name, dtype)
        existing = self._buffers.get(key)
        if existing is not None and existing.size >= count:
            return existing[:count].reshape(shape)
        itemsize = dtype.itemsize
        align = max(1, dtype.alignment)
        nbytes = count * itemsize
        max_bytes = max(nbytes * 2, nbytes + 262_144)
        best_idx = -1
        best_bytes = max_bytes + 1
        for idx, raw in enumerate(self._free):
            rb = raw.nbytes
            if nbytes <= rb < best_bytes and rb % itemsize == 0 and raw.ctypes.data % align == 0:
                best_idx = idx
                best_bytes = rb
                if rb == nbytes:
                    break
        if best_idx >= 0:
            popped = self._free.pop(best_idx)
            self._free_bytes -= popped.nbytes
            buffer = popped.view(dtype)
        else:
            step = 64 if 64 % itemsize == 0 else itemsize
            alloc_bytes = ((nbytes + step - 1) // step) * step
            raw = (
                np.empty(alloc_bytes // 8, dtype=np.int64).view(np.uint8)
                if alloc_bytes % 8 == 0
                else np.empty(alloc_bytes, dtype=np.uint8)
            )
            buffer = raw.view(dtype)
        if existing is None and self._stage_frames:
            self._stage_frames[-1].add(key)
        self._buffers[key] = buffer
        return buffer[:count].reshape(shape)

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for buffer in self._buffers.values()) + self._free_bytes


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
