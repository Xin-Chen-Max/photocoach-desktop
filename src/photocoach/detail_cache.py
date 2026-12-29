"""Worker-owned, bounded native geometry reuse for straightened detail views."""
from __future__ import annotations

from concurrent.futures import CancelledError
import weakref

import numpy as np

from .composition import output_size, sample_composition
from .scratch import Scratch

_DEFAULT_SAMPLE_COMPOSITION = sample_composition
GEOMETRY_CACHE_BYTES = 64 * 1024 * 1024


class DetailGeometryCache:
    """Keep one pre-tonal patch, with a small margin for nearby pans.

    Source identity is weak: the patch must not keep an evicted RAW allocation
    alive. Exposure and other tone values deliberately do not enter the key.
    Callers reserve combined-cache space before allocation; large requests use
    the existing strip renderer without retaining a patch.
    """

    def __init__(self):
        self.hits = 0
        self.builds = 0
        self.partial_reuses = 0
        self.clear()

    @property
    def retained_bytes(self):
        return 0 if self._pixels is None else self._pixels.nbytes

    def clear(self):
        self._source = None
        self._key = None
        self._rect = None
        self._pixels = None

    def region(
        self,
        linear,
        identity,
        composition,
        rect,
        *,
        max_bytes,
        reserve,
        distortion=0.,
        cancel=None,
        max_transient_bytes: int | None = None,
    ):
        width, height = output_size((linear.shape[1], linear.shape[0]), composition)
        left, top, right, bottom = rect
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Invalid detail region.")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise ValueError("Invalid geometry cache budget.")
        if max_transient_bytes is not None and (
            isinstance(max_transient_bytes, bool)
            or not isinstance(max_transient_bytes, int)
            or max_transient_bytes < 0
        ):
            raise ValueError("Invalid transient geometry cache budget.")
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        # Unrotated crops are already cheap native array slices.
        limit = min(GEOMETRY_CACHE_BYTES, max_bytes)
        if ((composition.angle == 0 and not distortion) or linear.dtype != np.float32
                or (right-left) * (bottom-top) * 12 > limit):
            self.clear()
            return None
        key = (identity, composition, distortion)
        if (self._source is not None and self._source() is linear and self._key == key
                and self.retained_bytes <= limit):
            l, t, r, b = self._rect
            if l <= left and t <= top and r >= right and b >= bottom:
                reserve(self.retained_bytes)
                self.hits += 1
                return self._pixels[top-t:bottom-t, left-l:right-l]
        same_source = (
            self._source is not None
            and self._source() is linear
            and self._key == key
            and self._pixels is not None
            and self._rect is not None
        )
        old_pixels = self._pixels if same_source else None
        old_rect = self._rect if same_source else None
        old_bytes = self.retained_bytes if same_source else 0
        margin = 128
        while True:
            l, t = max(0, left-margin), max(0, top-margin)
            r, b = min(width, right+margin), min(height, bottom+margin)
            needed = (r-l) * (b-t) * 12
            if needed <= limit:
                break
            margin //= 2
        transient_limit = limit if max_transient_bytes is None else max_transient_bytes
        if old_pixels is not None and old_rect is not None and sample_composition is _DEFAULT_SAMPLE_COMPOSITION:
            ol, ot, or_, ob = old_rect
            ix0, iy0 = max(l, ol), max(t, ot)
            ix1, iy1 = min(r, or_), min(b, ob)
            overlap_px = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            target_px = (r - l) * (b - t)
            if (
                overlap_px > 0
                and overlap_px * 4 >= target_px
                and old_bytes + needed <= transient_limit
                and old_bytes + needed <= max_bytes
            ):
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                reserve(old_bytes + needed)
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                pixels = None
                try:
                    pixels = np.empty((b-t, r-l, 3), dtype=np.float32)
                except MemoryError:
                    old_pixels = None
                    self.clear()
                if pixels is not None:
                    pixels[iy0-t:iy1-t, ix0-l:ix1-l] = old_pixels[iy0-ot:iy1-ot, ix0-ol:ix1-ol]
                    # Drop the previous patch before sampling strips so transient Scratch stays bounded.
                    old_pixels = None
                    self.clear()
                    strips = []
                    if iy0 > t:
                        strips.append((l, t, r, iy0))
                    if iy1 < b:
                        strips.append((l, iy1, r, b))
                    if ix0 > l:
                        strips.append((l, iy0, ix0, iy1))
                    if ix1 < r:
                        strips.append((ix1, iy0, r, iy1))
                    try:
                        for sl, st, sr, sb in strips:
                            if cancel is not None and cancel.is_set():
                                raise CancelledError()
                            sample_composition(
                                linear,
                                composition,
                                rect=(sl, st, sr, sb),
                                distortion=distortion,
                                out=pixels[st-t:sb-t, sl-l:sr-l],
                                cancel=cancel,
                            )
                    except MemoryError:
                        return None
                    pixels.setflags(write=False)
                    self._pixels = pixels
                    self._source = weakref.ref(linear)
                    self._key = key
                    self._rect = (l, t, r, b)
                    self.builds += 1
                    self.partial_reuses += 1
                    return pixels[top-t:bottom-t, left-l:right-l]
        old_pixels = None
        self.clear()
        reserve(needed)
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        try:
            pixels = np.empty((b-t, r-l, 3), dtype=np.float32)
            if sample_composition is _DEFAULT_SAMPLE_COMPOSITION:
                sample_composition(
                    linear, composition, rect=(l, t, r, b), distortion=distortion,
                    out=pixels, cancel=cancel,
                )
            else:
                scratch = Scratch()
                for start in range(t, b, 128):
                    if cancel is not None and cancel.is_set():
                        raise CancelledError()
                    end = min(start+128, b)
                    pixels[start-t:end-t] = sample_composition(
                        linear, composition, rect=(l, start, r, end), scratch=scratch, distortion=distortion)
        except MemoryError:
            # Reuse is optional; the original bounded strip renderer still works.
            return None
        pixels.setflags(write=False)
        self._pixels = pixels
        self._source = weakref.ref(linear)
        self._key = key
        self._rect = (l, t, r, b)
        self.builds += 1
        return pixels[top-t:bottom-t, left-l:right-l]
