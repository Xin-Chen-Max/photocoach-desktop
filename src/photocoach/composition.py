"""Non-destructive crop/straighten geometry in oriented, full-resolution pixels."""
from concurrent.futures import CancelledError
from dataclasses import dataclass
import math
import numpy as np

from .scratch import (
    Scratch,
    ScratchPool,
    in_strip_worker,
    resolve_strip_workers,
    run_strip_tasks,
)
from .lens import map_to_source

_COMP_BLOCK_PX = 32_768
_COMP_PARALLEL_MIN_PX = 250_000


@dataclass(frozen=True)
class Composition:
    # Crop bounds are normalized within the centered, edge-safe rotated canvas.
    crop: tuple[float, float, float, float] = (0., 0., 1., 1.)
    angle: float = 0.0  # clockwise degrees

    def __post_init__(self):
        if (not isinstance(self.crop, (tuple, list)) or len(self.crop) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (float, int)) or
                    not math.isfinite(v) or not 0 <= v <= 1 for v in self.crop)):
            raise ValueError("Crop bounds must be four finite fractions from 0 to 1.")
        l, t, r, b = self.crop
        if r - l < .02 or b - t < .02:
            raise ValueError("Keep at least 2% of each image dimension.")
        if (isinstance(self.angle, bool) or not isinstance(self.angle, (float, int)) or
                not math.isfinite(self.angle) or not -15 <= self.angle <= 15):
            raise ValueError("Straighten must be between -15 and +15 degrees.")
        object.__setattr__(self, "crop", tuple(float(v) for v in self.crop))
        object.__setattr__(self, "angle", float(self.angle))

    def to_dict(self):
        return {"crop": list(self.crop), "angle": self.angle}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != {"crop", "angle"}:
            raise ValueError("Invalid composition parameters.")
        return cls(value["crop"], value["angle"])


def canvas_size(size, angle):
    """Conservative centered same-aspect canvas with no rotated empty corners."""
    w, h = size
    a = math.radians(abs(angle))
    c, s = math.cos(a), math.sin(a)
    scale = min(w / (c*w + s*h), h / (s*w + c*h))
    return max(1, math.floor(w*scale + 1e-9)), max(1, math.floor(h*scale + 1e-9))


def crop_bounds(size, composition):
    w, h = canvas_size(size, composition.angle)
    l, t, r, b = composition.crop
    left, top = math.floor(l*w), math.floor(t*h)
    return left, top, max(left+1, math.ceil(r*w)), max(top+1, math.ceil(b*h))


def output_size(size, composition):
    l, t, r, b = crop_bounds(size, composition)
    return r-l, b-t


def sample_composition(linear, composition, *, source_size=None, rect=None, target_size=None,
                       scratch: Scratch | None = None, distortion=0., out: np.ndarray | None = None,
                       cancel=None, workers: int | None = None):
    """Sample output pixel centers in linear light, including an optional ROI.

    source_size describes the full decode even for reduced preview input. A full
    output and any native ROI use identical inverse coordinates. Identity/crop
    at native size is an exact slice; other transforms use bilinear sampling.
    The caller uses row strips to bound full-resolution temporary allocations.
    """
    resolved_workers = resolve_strip_workers(workers)
    linear = np.asarray(linear)
    if (linear.ndim != 3 or linear.shape[2] != 3 or min(linear.shape[:2]) < 1 or
            not np.issubdtype(linear.dtype, np.floating)):
        raise ValueError("Composition requires a nonempty floating-point RGB array.")
    size = source_size or (linear.shape[1], linear.shape[0])
    ow, oh = output_size(size, composition)
    l, t, r, b = rect or (0, 0, ow, oh)
    if not (0 <= l < r <= ow and 0 <= t < b <= oh):
        raise ValueError("Invalid composition output region.")
    tw, th = target_size or (r-l, b-t)
    if tw < 1 or th < 1:
        raise ValueError("Invalid composition sample size.")
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != (th, tw, 3)
        or out.dtype != np.float32
        or not out.flags.writeable
        or np.shares_memory(out, linear)
    ):
        raise ValueError("Invalid composition output buffer.")
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    cl, ct, _, _ = crop_bounds(size, composition)
    if not distortion and composition.angle == 0 and size == (linear.shape[1], linear.shape[0]) and (tw, th) == (r-l, b-t):
        cropped = linear[ct+t:ct+b, cl+l:cl+r]
        if out is None:
            return cropped
        np.copyto(out, cropped, casting="unsafe")
        return out
    cw, ch = canvas_size(size, composition.angle)
    x_all = cl + l + (np.arange(tw, dtype=np.float64)+.5)*(r-l)/tw - cw/2
    y_all = ct + t + (np.arange(th, dtype=np.float64)+.5)*(b-t)/th - ch/2
    lin_h, lin_w = linear.shape[:2]
    scale_x = lin_w / size[0]
    scale_y = lin_h / size[1]
    res = np.empty((th, tw, 3), dtype=np.float32) if out is None else out
    is_contig_f32 = linear.dtype == np.float32 and linear.flags.c_contiguous
    flat_all = linear.reshape(-1, 3) if is_contig_f32 else None
    strip_h = max(1, min(64, _COMP_BLOCK_PX // max(1, tw)))
    can_parallel = (
        is_contig_f32
        and not in_strip_worker()
        and resolved_workers > 1
        and tw * th >= _COMP_PARALLEL_MIN_PX
        and th >= resolved_workers * 2
    )

    if not distortion and composition.angle == 0:
        sx1 = x_all + size[0] / 2
        sx1 *= scale_x
        sx1 -= .5
        np.clip(sx1, 0, lin_w - 1, out=sx1)
        x0_1 = np.floor(sx1).astype(np.intp)
        fx1 = (sx1 - x0_1).astype(np.float32)
        ofx1 = np.float32(1) - fx1
        x1_1 = np.minimum(x0_1 + 1, lin_w - 1)
        sy1 = y_all + size[1] / 2
        sy1 *= scale_y
        sy1 -= .5
        np.clip(sy1, 0, lin_h - 1, out=sy1)
        y0_1 = np.floor(sy1).astype(np.intp)
        fy1 = (sy1 - y0_1).astype(np.float32)
        ofy1 = np.float32(1) - fy1
        y1_1 = np.minimum(y0_1 + 1, lin_h - 1)

        def run_axis_aligned_band(band_start: int, band_end: int, sc: Scratch) -> None:
            with sc.stage():
                for st in range(band_start, band_end, strip_h):
                    if cancel is not None and cancel.is_set():
                        raise CancelledError()
                    en = min(st + strip_h, band_end)
                    n = en - st
                    o = res[st:en]
                    sample = sc.get("comp_s0", (n, tw, 3), np.float32)
                    lower = sc.get("comp_s1", (n, tw, 3), np.float32)
                    idx = sc.get("comp_idx", (n, tw), np.intp)
                    fy_s = fy1[st:en, None]
                    ofy_s = ofy1[st:en, None]
                    y0_s = y0_1[st:en]
                    y1_s = y1_1[st:en]
                    if is_contig_f32:
                        flat = flat_all
                        ry0 = (y0_s * lin_w)[:, None]
                        ry1 = (y1_s * lin_w)[:, None]
                    else:
                        y_lo = min(int(y0_s.min()), int(y1_s.min()))
                        y_hi = max(int(y0_s.max()), int(y1_s.max())) + 1
                        flat = np.ascontiguousarray(linear[y_lo:y_hi], dtype=np.float32).reshape(-1, 3)
                        ry0 = ((y0_s - y_lo) * lin_w)[:, None]
                        ry1 = ((y1_s - y_lo) * lin_w)[:, None]
                    np.add(ry0, x0_1[None, :], out=idx)
                    np.take(flat, idx, axis=0, out=o)
                    for ch_idx in range(3):
                        o[..., ch_idx] *= ofx1
                    np.add(ry0, x1_1[None, :], out=idx)
                    np.take(flat, idx, axis=0, out=sample)
                    for ch_idx in range(3):
                        sample[..., ch_idx] *= fx1
                    o += sample
                    for ch_idx in range(3):
                        o[..., ch_idx] *= ofy_s
                    np.add(ry1, x0_1[None, :], out=idx)
                    np.take(flat, idx, axis=0, out=lower)
                    for ch_idx in range(3):
                        lower[..., ch_idx] *= ofx1
                    np.add(ry1, x1_1[None, :], out=idx)
                    np.take(flat, idx, axis=0, out=sample)
                    for ch_idx in range(3):
                        sample[..., ch_idx] *= fx1
                    lower += sample
                    for ch_idx in range(3):
                        lower[..., ch_idx] *= fy_s
                    o += lower

        if can_parallel:
            n_bands = min(th, resolved_workers * 2)
            band_rows = math.ceil(th / n_bands)
            bands = [(st, min(th, st + band_rows)) for st in range(0, th, band_rows)]
            pool = ScratchPool()
            run_strip_tasks(
                bands,
                lambda span: run_axis_aligned_band(span[0], span[1], pool.for_thread()),
                workers=resolved_workers,
                cancel=cancel,
            )
        else:
            run_axis_aligned_band(0, th, Scratch() if scratch is None else scratch)
        return res

    a = math.radians(composition.angle)
    c, s = math.cos(a), math.sin(a)
    cx = (c * x_all)[None, :]
    nsx = (-s * x_all)[None, :]

    def run_transformed_band(band_start: int, band_end: int, sc: Scratch) -> None:
        with sc.stage():
            for st in range(band_start, band_end, strip_h):
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                en = min(st + strip_h, band_end)
                n = en - st
                shape = (n, tw)
                y = y_all[st:en]
                sx = sc.get("comp_sx", shape, np.float64)
                sy = sc.get("comp_sy", shape, np.float64)
                fl = sc.get("comp_fl", shape, np.float64)
                np.add(cx, (s * y)[:, None], out=sx)
                sx += size[0] / 2
                np.add(nsx, (c * y)[:, None], out=sy)
                sy += size[1] / 2
                if distortion:
                    map_to_source(sx, sy, size, distortion, out_x=sx, out_y=sy, scratch=sc)
                sx *= scale_x
                sx -= .5
                np.clip(sx, 0, lin_w - 1, out=sx)
                sy *= scale_y
                sy -= .5
                np.clip(sy, 0, lin_h - 1, out=sy)
                x0 = sc.get("comp_x0", shape, np.intp)
                y0 = sc.get("comp_y0", shape, np.intp)
                x1 = sc.get("comp_x1", shape, np.intp)
                y1 = sc.get("comp_y1", shape, np.intp)
                idx = sc.get("comp_idx", shape, np.intp)
                fx2 = sc.get("comp_fx", shape, np.float32)
                fy2 = sc.get("comp_fy", shape, np.float32)
                ofx2 = sc.get("comp_ofx", shape, np.float32)
                ofy2 = sc.get("comp_ofy", shape, np.float32)
                np.floor(sx, out=fl)
                np.copyto(x0, fl, casting="unsafe")
                np.subtract(sx, fl, out=fl)
                np.copyto(fx2, fl, casting="unsafe")
                np.floor(sy, out=fl)
                np.copyto(y0, fl, casting="unsafe")
                np.subtract(sy, fl, out=fl)
                np.copyto(fy2, fl, casting="unsafe")
                np.add(x0, 1, out=x1)
                np.minimum(x1, lin_w - 1, out=x1)
                np.add(y0, 1, out=y1)
                np.minimum(y1, lin_h - 1, out=y1)
                np.subtract(np.float32(1), fx2, out=ofx2)
                np.subtract(np.float32(1), fy2, out=ofy2)
                if is_contig_f32:
                    flat = flat_all
                    y0 *= lin_w
                    y1 *= lin_w
                else:
                    y_lo = min(int(y0.min()), int(y1.min()))
                    y_hi = max(int(y0.max()), int(y1.max())) + 1
                    flat = np.ascontiguousarray(linear[y_lo:y_hi], dtype=np.float32).reshape(-1, 3)
                    y0 -= y_lo
                    y1 -= y_lo
                    y0 *= lin_w
                    y1 *= lin_w
                rgb_shape = (n, tw, 3)
                o = res[st:en]
                sample = sc.get("comp_s0", rgb_shape, np.float32)
                lower = sc.get("comp_s1", rgb_shape, np.float32)
                np.add(y0, x0, out=idx)
                np.take(flat, idx, axis=0, out=o)
                for ch_idx in range(3):
                    o[..., ch_idx] *= ofx2
                np.add(y0, x1, out=idx)
                np.take(flat, idx, axis=0, out=sample)
                for ch_idx in range(3):
                    sample[..., ch_idx] *= fx2
                o += sample
                for ch_idx in range(3):
                    o[..., ch_idx] *= ofy2
                np.add(y1, x0, out=idx)
                np.take(flat, idx, axis=0, out=lower)
                for ch_idx in range(3):
                    lower[..., ch_idx] *= ofx2
                np.add(y1, x1, out=idx)
                np.take(flat, idx, axis=0, out=sample)
                for ch_idx in range(3):
                    sample[..., ch_idx] *= fx2
                lower += sample
                for ch_idx in range(3):
                    lower[..., ch_idx] *= fy2
                o += lower

    if can_parallel:
        n_bands = min(th, resolved_workers * 2)
        band_rows = math.ceil(th / n_bands)
        bands = [(st, min(th, st + band_rows)) for st in range(0, th, band_rows)]
        pool = ScratchPool()
        run_strip_tasks(
            bands,
            lambda span: run_transformed_band(span[0], span[1], pool.for_thread()),
            workers=resolved_workers,
            cancel=cancel,
        )
    else:
        run_transformed_band(0, th, Scratch() if scratch is None else scratch)
    return res
