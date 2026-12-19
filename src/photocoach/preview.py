"""Float-only preview reduction; no JPEG intermediary in the edit pipeline."""
from __future__ import annotations

import numpy as np
from PIL import Image
from dataclasses import dataclass
import math
from concurrent.futures import CancelledError

from .adjustments import render_edit, required_halo
from .detail import DETAIL_HALO_PX
from .imaging import quantize_srgb
from .state import EditValues
from .composition import output_size, sample_composition
from .render_timing import timed
from .scratch import (
    STRIP_POOL as _STRIP_POOL,
    STRIP_WORKERS as _STRIP_WORKERS,
    ScratchPool,
    in_strip_worker,
    run_strip_tasks,
    strip_worker_scope,
)
from .gradients import RenderGeometry


_DEFAULT_RENDER_EDIT = render_edit
_DEFAULT_SAMPLE_COMPOSITION = sample_composition


LINEAR_CACHE_BYTES = 512 * 1024 * 1024
SMALL_RESERVE_BYTES = 1600 * 1600 * 3 * 4
DISPLAY_CACHE_BYTES = 64 * 1024 * 1024


def oriented_size(metadata: dict) -> tuple[int, int]:
    """LibRaw visible_size is unrotated; output_size is already oriented."""
    if metadata.get("half_size") is False:
        return tuple(metadata["output_size"])
    width, height = metadata["visible_size"]
    return (height, width) if int(metadata.get("orientation_flip", 0)) & 4 else (width, height)


@dataclass(frozen=True)
class DetailRequest:
    generation: int
    full_size: tuple[int, int]
    rect: tuple[int, int, int, int]  # exclusive right/bottom, oriented source pixels
    step: int = 1
    source_size: tuple[int, int] | None = None
    adjusting_edge: int | None = None  # Display-only cap, captured at gesture start.
    native_detail: bool = False  # Keep source-pixel filters consistent through zero.


def visible_region(full_size, viewport, center, zoom: float, dpr: float) -> tuple[int, int, int, int]:
    """Viewport dimensions are logical; zoom counts physical pixels/source pixel."""
    width, height = full_size
    half_w, half_h = viewport[0] * dpr / zoom / 2, viewport[1] * dpr / zoom / 2
    return (max(0, math.floor(center[0] - half_w)), max(0, math.floor(center[1] - half_h)),
            min(width, math.ceil(center[0] + half_w)), min(height, math.ceil(center[1] + half_h)))


def render_region(linear: np.ndarray, values: EditValues, request: DetailRequest, *,
                  composed_region: np.ndarray | None = None,
                  composed_rect: tuple[int, int, int, int] | None = None,
                  cancel=None, workers=None, timer=None) -> np.ndarray:
    """Pointwise full-resolution processing in strips; display-only BOX reduction.

    At 100% (step=1), these are exactly the full export's 8-bit pixels. Smaller
    scales average encoded pixels after editing, never before the tone curve.
    No retained NumPy slice pins the full decoded allocation in the GUI.
    """
    if output_size((linear.shape[1], linear.shape[0]), values.composition) != request.full_size:
        raise ValueError("Full-size RAW dimensions differ from the preview geometry.")
    left, top, right, bottom = request.rect
    step = request.step
    if not (isinstance(step, int) and 1 <= step and 0 <= left < right <= request.full_size[0]
            and 0 <= top < bottom <= request.full_size[1]):
        raise ValueError("Invalid detail region.")
    width, height = right - left, bottom - top
    if composed_region is not None:
        c_left, c_top, c_right, c_bottom = request.rect if composed_rect is None else composed_rect
        if not (0 <= c_left < c_right <= request.full_size[0] and 0 <= c_top < c_bottom <= request.full_size[1]):
            raise ValueError("Cached geometry differs from the requested native region.")
        if composed_region.shape != (c_bottom - c_top, c_right - c_left, 3) or composed_region.dtype != np.float32:
            raise ValueError("Cached geometry differs from the requested native region.")
    else:
        c_left = c_top = c_right = c_bottom = 0
    output_w, output_h = math.ceil(width / step), math.ceil(height / step)
    # Leave room in the display budget for the separate <=1600px quick image.
    if output_w * output_h * 3 + 1600 * 1600 * 3 > DISPLAY_CACHE_BYTES:
        raise MemoryError("The visible detail exceeds the display buffer budget. Resize the window or zoom in.")
    result = np.empty((output_h, output_w, 3), dtype=np.uint8)
    halo = required_halo(values)
    base_rows = 256 if halo > 0 else 128
    max_rows = max(step, (base_rows // step) * step)
    parallel = _STRIP_WORKERS if workers is None else max(1, min(_STRIP_WORKERS, workers))
    n_strips = math.ceil(height / max_rows)
    if in_strip_worker() or width * height < 500_000 or n_strips <= 1:
        parallel = 1
    if parallel > 1 and n_strips > 1 and (height % step == 0):
        target_strips = math.ceil(n_strips / parallel) * parallel if (halo == 0 or n_strips <= parallel) else n_strips
        balanced = math.ceil(height / target_strips / step) * step
        rows = min(max_rows, max(step, balanced))
    else:
        rows = max_rows
    pool = ScratchPool()
    need_geo_out = bool(
        values.composition.angle
        or values.lens_corrections.distortion
        or (linear.shape[1], linear.shape[0]) != request.full_size
    )
    use_default_geo = sample_composition is _DEFAULT_SAMPLE_COMPOSITION
    use_default_edit = render_edit is _DEFAULT_RENDER_EDIT

    def strip(offset):
        with strip_worker_scope():
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            scratch = pool.for_thread()
            count = min(rows, height - offset)
            if halo > 0:
                p_left = max(0, left - halo)
                p_right = min(request.full_size[0], right + halo)
                p_top = max(0, top + offset - halo)
                p_bottom = min(request.full_size[1], top + offset + count + halo)
                pw, ph = p_right - p_left, p_bottom - p_top
                with timed(timer, "geometry"):
                    if (composed_region is not None and c_left <= p_left and c_top <= p_top
                            and c_right >= p_right and c_bottom >= p_bottom):
                        region = composed_region[p_top - c_top : p_bottom - c_top,
                                                 p_left - c_left : p_right - c_left]
                    else:
                        geo_out = scratch.get("rr_geo", (ph, pw, 3), np.float32) if (need_geo_out and use_default_geo) else None
                        geo_kw = {"out": geo_out, "workers": parallel, "cancel": cancel} if use_default_geo else {}
                        region = sample_composition(linear, values.composition,
                                                    rect=(p_left, p_top, p_right, p_bottom),
                                                    scratch=scratch, distortion=values.lens_corrections.distortion,
                                                    **geo_kw)
                geo = RenderGeometry(
                    (linear.shape[1], linear.shape[0]), values.composition,
                    (p_left, p_top, p_right, p_bottom), (pw, ph), values.lens_corrections.distortion,
                )
                if use_default_edit:
                    v_x0 = left - p_left
                    v_y0 = top + offset - p_top
                    rendered = render_edit(
                        region, values, cancel=cancel, timer=timer, scratch=scratch,
                        geometry=geo, source_linear=linear,
                        valid_rect=(v_x0, v_y0, v_x0 + width, v_y0 + count),
                        out=scratch.get("rr_out", (count, width, 3), np.float32),
                        workers=parallel,
                    )
                else:
                    padded = render_edit(
                        region, values, cancel=cancel, timer=timer, scratch=scratch,
                        geometry=geo, source_linear=linear,
                    )
                    rendered = padded[top + offset - p_top : top + offset - p_top + count,
                                      left - p_left : left - p_left + width]
            else:
                with timed(timer, "geometry"):
                    if (composed_region is not None and c_left <= left and c_top <= top + offset
                            and c_right >= right and c_bottom >= top + offset + count):
                        region = composed_region[top + offset - c_top : top + offset + count - c_top,
                                                 left - c_left : right - c_left]
                    else:
                        geo_out = scratch.get("rr_geo", (count, width, 3), np.float32) if (need_geo_out and use_default_geo) else None
                        geo_kw = {"out": geo_out, "workers": parallel, "cancel": cancel} if use_default_geo else {}
                        region = sample_composition(linear, values.composition,
                                                    rect=(left, top+offset, right, top+offset+count),
                                                    scratch=scratch, distortion=values.lens_corrections.distortion,
                                                    **geo_kw)
                geo = RenderGeometry(
                    (linear.shape[1], linear.shape[0]), values.composition,
                    (left, top + offset, right, top + offset + count), (width, count),
                    values.lens_corrections.distortion,
                )
                if use_default_edit:
                    rendered = render_edit(
                        region, values, cancel=cancel, timer=timer, scratch=scratch,
                        geometry=geo, source_linear=linear,
                        out=scratch.get("rr_out", (count, width, 3), np.float32),
                        workers=parallel,
                    )
                else:
                    rendered = render_edit(
                        region, values, cancel=cancel, timer=timer, scratch=scratch,
                        geometry=geo, source_linear=linear,
                    )
            if step != 1:
                size = (output_w, math.ceil(count / step))
                with timed(timer, "reduction"):
                    rendered = np.stack([np.asarray(Image.fromarray(rendered[:, :, channel]).resize(
                        size, Image.Resampling.BOX)) for channel in range(3)], axis=2)
            with timed(timer, "quantize"):
                return offset, count, quantize_srgb(rendered, scratch=scratch)
    # Small views avoid thread handoff. Identical strips/reduction boundaries
    # preserve exact pixels at every scale, independent of completion order.
    offsets = list(range(0, height, rows))
    if parallel == 1:
        for offset in offsets:
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            _, count, pixels = strip(offset)
            result[offset // step : (offset + count + step - 1) // step] = pixels
    else:
        def store_strip(strip_result) -> None:
            offset, count, pixels = strip_result
            result[offset // step : (offset + count + step - 1) // step] = pixels

        run_strip_tasks(
            offsets,
            strip,
            workers=parallel,
            cancel=cancel,
            pool=_STRIP_POOL,
            on_result=store_strip,
        )
    result.setflags(write=False)
    return result


def reduce_linear(image: np.ndarray, max_edge: int = 1600) -> np.ndarray:
    if isinstance(max_edge, bool) or not isinstance(max_edge, int) or max_edge < 1:
        raise ValueError("Preview max_edge must be a positive integer.")
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("Preview input must be a nonempty H x W x 3 RGB array.")
    if not np.issubdtype(image.dtype, np.floating) or not np.isfinite(image).all():
        raise ValueError("Preview input must contain finite floating-point RGB values.")
    height, width, _ = image.shape
    factor = min(1.0, max_edge / max(height, width))
    if factor == 1:
        return image
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    result = np.stack([
        np.asarray(Image.fromarray(image[:, :, channel]).resize(size, Image.Resampling.BOX))
        for channel in range(3)
    ], axis=2).astype(np.float32, copy=False)
    result.setflags(write=False)
    return result
