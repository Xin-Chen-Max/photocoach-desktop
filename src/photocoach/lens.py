"""Validated manual lens correction parameters in oriented source coordinates."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

CA_LIMIT = 100.0
CA_MAX_SCALE = 0.005  # +/- 0.5% radial R/B magnification relative to Green at sensor corners.
_MAP_BLOCK_PX = 32_768
_LENS_FIELDS = (("distortion", 100), ("vignetting_ev", 2), ("ca_red", 100), ("ca_blue", 100))
_LENS_KEYS = frozenset(name for name, _ in _LENS_FIELDS)


@dataclass(frozen=True)
class LensCorrections:
    distortion: float = 0.0
    vignetting_ev: float = 0.0
    ca_red: float = 0.0
    ca_blue: float = 0.0

    def __post_init__(self):
        for name, limit in _LENS_FIELDS:
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or not -limit <= value <= limit):
                raise ValueError(f"{name} must be finite and between {-limit} and {limit}.")
            object.__setattr__(self, name, float(value))

    @property
    def has_ca(self) -> bool:
        return bool(self.ca_red or self.ca_blue)

    @property
    def active(self) -> bool:
        return bool(self.distortion or self.vignetting_ev or self.ca_red or self.ca_blue)

    def to_dict(self):
        return {
            "distortion": self.distortion,
            "vignetting_ev": self.vignetting_ev,
            "ca_red": self.ca_red,
            "ca_blue": self.ca_blue,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != _LENS_KEYS:
            raise ValueError("Unknown or missing manual lens correction parameters.")
        return cls(**value)


def ca_channel_scale(amount: float) -> float:
    """Radial magnification scale factor relative to Green for a [-100, +100] CA slider."""
    return 1.0 + float(amount) * (CA_MAX_SCALE / CA_LIMIT)


def _sample_channel_bilinear(
    source_linear: np.ndarray,
    channel: int,
    sx: np.ndarray,
    sy: np.ndarray,
    source_size: tuple[int, int],
    *,
    scratch=None,
) -> np.ndarray:
    """Sample one RGB channel from source_linear using pixel-center source coordinates."""
    import numpy as np

    lin_h, lin_w = source_linear.shape[:2]
    src_w, src_h = source_size
    shape = sx.shape

    if scratch is not None:
        lx = scratch.get("ca_lx", shape, np.float64)
        ly = scratch.get("ca_ly", shape, np.float64)
        fl = scratch.get("ca_fl", shape, np.float64)
        x0 = scratch.get("ca_x0", shape, np.intp)
        y0 = scratch.get("ca_y0", shape, np.intp)
        x1 = scratch.get("ca_x1", shape, np.intp)
        y1 = scratch.get("ca_y1", shape, np.intp)
        idx = scratch.get("ca_idx", shape, np.intp)
        fx = scratch.get("ca_fx", shape, np.float32)
        fy = scratch.get("ca_fy", shape, np.float32)
        ofx = scratch.get("ca_ofx", shape, np.float32)
        ofy = scratch.get("ca_ofy", shape, np.float32)
    else:
        lx = np.empty(shape, dtype=np.float64)
        ly = np.empty(shape, dtype=np.float64)
        fl = np.empty(shape, dtype=np.float64)
        x0 = np.empty(shape, dtype=np.intp)
        y0 = np.empty(shape, dtype=np.intp)
        x1 = np.empty(shape, dtype=np.intp)
        y1 = np.empty(shape, dtype=np.intp)
        idx = np.empty(shape, dtype=np.intp)
        fx = np.empty(shape, dtype=np.float32)
        fy = np.empty(shape, dtype=np.float32)
        ofx = np.empty(shape, dtype=np.float32)
        ofy = np.empty(shape, dtype=np.float32)

    np.multiply(sx, lin_w / src_w, out=lx)
    lx -= 0.5
    np.clip(lx, 0.0, max(0.0, float(lin_w - 1)), out=lx)

    np.multiply(sy, lin_h / src_h, out=ly)
    ly -= 0.5
    np.clip(ly, 0.0, max(0.0, float(lin_h - 1)), out=ly)

    np.floor(lx, out=fl)
    np.copyto(x0, fl, casting="unsafe")
    np.subtract(lx, x0, out=fl)
    np.copyto(fx, fl, casting="unsafe")

    np.floor(ly, out=fl)
    np.copyto(y0, fl, casting="unsafe")
    np.subtract(ly, y0, out=fl)
    np.copyto(fy, fl, casting="unsafe")

    np.add(x0, 1, out=x1)
    np.minimum(x1, lin_w - 1, out=x1)
    np.add(y0, 1, out=y1)
    np.minimum(y1, lin_h - 1, out=y1)

    np.subtract(np.float32(1.0), fx, out=ofx)
    np.subtract(np.float32(1.0), fy, out=ofy)

    if source_linear.dtype == np.float32 and source_linear.flags.c_contiguous:
        # Zero-copy 1D view into interleaved RGB float32 source_linear avoids copying full-frame planes per strip.
        flat = source_linear.ravel()
        y0 *= lin_w * 3
        y0 += channel
        y1 *= lin_w * 3
        y1 += channel
        x0 *= 3
        x1 *= 3
        np.add(y0, x0, out=idx)
        out = flat[idx]
        out *= ofx
        np.add(y0, x1, out=idx)
        t_samp = flat[idx]
        t_samp *= fx
        out += t_samp
        out *= ofy

        np.add(y1, x0, out=idx)
        lower = flat[idx]
        lower *= ofx
        np.add(y1, x1, out=idx)
        t_samp = flat[idx]
        t_samp *= fx
        lower += t_samp
        lower *= fy
        out += lower
        return out
    else:
        tmp = scratch.get("ca_tmp", shape, np.float32) if scratch is not None else np.empty(shape, dtype=np.float32)
        lower = scratch.get("ca_lower", shape, np.float32) if scratch is not None else np.empty(shape, dtype=np.float32)
        out = scratch.get("ca_out", shape, np.float32) if scratch is not None else np.empty(shape, dtype=np.float32)
        y_lo = min(int(y0.min()), int(y1.min()))
        y_hi = max(int(y0.max()), int(y1.max())) + 1
        plane = np.ascontiguousarray(source_linear[y_lo:y_hi, :, channel], dtype=np.float32).ravel()
        y0 -= y_lo
        y1 -= y_lo
        y0 *= lin_w
        y1 *= lin_w

        def _sample_at(y_off, x_off, dst):
            np.add(y_off, x_off, out=idx)
            np.take(plane, idx, out=dst)

        _sample_at(y0, x0, out)
        out *= ofx
        _sample_at(y0, x1, tmp)
        tmp *= fx
        out += tmp
        out *= ofy

        _sample_at(y1, x0, lower)
        lower *= ofx
        _sample_at(y1, x1, tmp)
        tmp *= fx
        lower += tmp
        lower *= fy
        out += lower
        return out


def apply_chromatic_aberration(
    linear_rgb: np.ndarray,
    geometry,
    ca_red: float,
    ca_blue: float,
    *,
    source_linear: np.ndarray | None = None,
    grid=None,
    scratch=None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Lateral chromatic aberration correction in linear RGB before spots/vignetting.

    Scales Red and/or Blue sampling coordinates radially around the original-oriented
    sensor center relative to Green so full-frame renders, strips, and 100% ROIs agree
    bit-for-bit. Returns ``linear_rgb`` unchanged (zero allocation) when both are 0.
    """
    if not ca_red and not ca_blue:
        if out is None:
            return linear_rgb
        import numpy as np
        if (
            not isinstance(out, np.ndarray)
            or out.shape != linear_rgb.shape
            or out.dtype != np.float32
            or not out.flags.writeable
            or (out is not linear_rgb and np.shares_memory(out, linear_rgb))
        ):
            raise ValueError("Invalid chromatic aberration output buffer.")
        if out is not linear_rgb:
            np.copyto(out, linear_rgb, casting="unsafe")
        return out
    import numpy as np

    if geometry is None or geometry.target_size != (linear_rgb.shape[1], linear_rgb.shape[0]):
        raise ValueError("Chromatic aberration requires an explicit matching source sampling geometry.")
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != linear_rgb.shape
        or out.dtype != np.float32
        or not out.flags.writeable
        or np.shares_memory(out, linear_rgb)
        or (source_linear is not None and np.shares_memory(out, source_linear))
    ):
        raise ValueError("Invalid chromatic aberration output buffer.")
    if source_linear is None:
        if (not geometry.distortion
                and geometry.composition.angle == 0
                and geometry.composition.crop == (0.0, 0.0, 1.0, 1.0)
                and geometry.rect == (0, 0, *geometry.source_size)):
            src = linear_rgb
        else:
            raise ValueError("Active chromatic aberration on cropped or transformed regions requires source_linear.")
    else:
        src = source_linear

    cx = geometry.source_size[0] / 2.0
    cy = geometry.source_size[1] / 2.0

    def _apply_chunk(dst_chunk, src_chunk, sx_grid, sy_grid):
        sx_arr = np.asarray(sx_grid, dtype=np.float64)
        sy_arr = np.asarray(sy_grid, dtype=np.float64)
        dst_chunk[..., 1] = src_chunk[..., 1]
        if not ca_red:
            dst_chunk[..., 0] = src_chunk[..., 0]
        if not ca_blue:
            dst_chunk[..., 2] = src_chunk[..., 2]
        shape = sx_arr.shape
        if scratch is not None:
            dx = scratch.get("ca_dx", shape, np.float64)
            dy = scratch.get("ca_dy", shape, np.float64)
            sx_c = scratch.get("ca_sxc", shape, np.float64)
            sy_c = scratch.get("ca_syc", shape, np.float64)
        else:
            dx = np.empty(shape, dtype=np.float64)
            dy = np.empty(shape, dtype=np.float64)
            sx_c = np.empty(shape, dtype=np.float64)
            sy_c = np.empty(shape, dtype=np.float64)
        np.subtract(sx_arr, cx, out=dx)
        np.subtract(sy_arr, cy, out=dy)
        for channel, amount in ((0, ca_red), (2, ca_blue)):
            if not amount:
                continue
            scale = ca_channel_scale(amount)
            np.multiply(dx, scale, out=sx_c)
            sx_c += cx
            np.multiply(dy, scale, out=sy_c)
            sy_c += cy
            dst_chunk[..., channel] = _sample_channel_bilinear(
                src,
                channel,
                sx_c,
                sy_c,
                geometry.source_size,
                scratch=scratch,
            )

    def _apply_strip_into(dst_strip, strip, sx_grid, sy_grid):
        sub_h = 16 if strip.shape[1] > 2048 else 32
        if scratch is not None and strip.shape[0] > sub_h:
            for st in range(0, strip.shape[0], sub_h):
                en = min(strip.shape[0], st + sub_h)
                _apply_chunk(dst_strip[st:en], strip[st:en], sx_grid[st:en], sy_grid[st:en])
        else:
            _apply_chunk(dst_strip, strip, sx_grid, sy_grid)

    dst = np.empty(linear_rgb.shape, dtype=np.float32) if out is None else out
    if grid is not None or linear_rgb.shape[0] <= 64:
        sx, sy = geometry.source_grid(scratch=scratch) if grid is None else grid
        _apply_strip_into(dst, linear_rgb, sx, sy)
        return dst

    for top in range(0, linear_rgb.shape[0], 64):
        bottom = min(linear_rgb.shape[0], top + 64)
        sx, sy = geometry.rows(top, bottom).source_grid(scratch=scratch)
        _apply_strip_into(dst[top:bottom], linear_rgb[top:bottom], sx, sy)
    return dst


def map_to_source(x, y, size, distortion, *, out_x=None, out_y=None, scratch=None):
    """Corrected edge coordinates -> original edge coordinates (scalars/arrays).

    The centered safe inset and |k| <= .2 keep the visible radial mapping
    monotone and inside the source rectangle. No clipping hides empty edges.
    """
    if not distortion:
        return x, y
    w, h = size
    radius = math.hypot(w, h) / 2
    k = distortion / 500.
    scale = 1. / (1. + max(0., k))
    if scratch is not None and getattr(x, "ndim", 0) > 0 and getattr(y, "ndim", 0) > 0:
        import numpy as np
        shape = np.broadcast_shapes(x.shape, y.shape)
        rx = np.empty(shape, dtype=np.float64) if out_x is None else out_x
        ry = np.empty(shape, dtype=np.float64) if out_y is None else out_y
        if not shape or 0 in shape:
            return rx, ry
        half_w = w / 2
        half_h = h / 2

        def _eval_map_block(xb, yb, rxb, ryb, ch_shape) -> None:
            u = scratch.get("map_u", ch_shape, np.float64)
            v = scratch.get("map_v", ch_shape, np.float64)
            factor = scratch.get("map_f", ch_shape, np.float64)
            tmp = scratch.get("map_t", ch_shape, np.float64)
            np.subtract(xb, half_w, out=u)
            u /= radius
            u *= scale
            np.subtract(yb, half_h, out=v)
            v /= radius
            v *= scale
            np.multiply(u, u, out=factor)
            np.multiply(v, v, out=tmp)
            factor += tmp
            factor *= k
            factor += 1.
            np.multiply(radius, u, out=rxb)
            rxb *= factor
            rxb += half_w
            np.multiply(radius, v, out=ryb)
            ryb *= factor
            ryb += half_h

        with scratch.stage():
            if x.ndim == 2 and y.ndim == 2 and x.shape == shape and y.shape == shape and x.size > _MAP_BLOCK_PX:
                sub_h = max(1, _MAP_BLOCK_PX // max(1, shape[1]))
                for st in range(0, shape[0], sub_h):
                    en = min(shape[0], st + sub_h)
                    _eval_map_block(x[st:en], y[st:en], rx[st:en], ry[st:en], (en - st, shape[1]))
            else:
                _eval_map_block(x, y, rx, ry, shape)
        return rx, ry
    u = (x - w/2) / radius * scale
    v = (y - h/2) / radius * scale
    factor = 1. + k * (u*u + v*v)
    return w/2 + radius*u*factor, h/2 + radius*v*factor


def map_from_source(point, size, distortion):
    """Inverse only on the visible monotone ray; omitted handles return None."""
    if not distortion:
        return tuple(point)
    w, h = size
    radius = math.hypot(w, h) / 2
    x, y = (point[0]-w/2)/radius, (point[1]-h/2)/radius
    target = math.hypot(x, y)
    if not target:
        return w/2, h/2
    ux, uy = x/target, y/target
    maximum = min(w/(2*radius*abs(ux)) if ux else math.inf,
                  h/(2*radius*abs(uy)) if uy else math.inf)
    k = distortion/500.
    scale = 1/(1+max(0., k))
    def mapped(r):
        t = r*scale
        return t*(1+k*t*t)
    if target > mapped(maximum) + 1e-13:
        return None
    low, high = 0., maximum
    for _ in range(60):
        mid = (low+high)/2
        if mapped(mid) < target:
            low = mid
        else:
            high = mid
    r = (low+high)/2
    return w/2+radius*ux*r, h/2+radius*uy*r


def apply_vignetting(linear, geometry, ev, *, grid=None, scratch=None, out=None):
    """Source-radius gain after sampling, before tones; never mutate the source.

    Call on bounded row strips. Positive EV brightens original corners; the
    same floating gain is applied to all channels without clipping highlights.
    """
    if not ev:
        if out is None:
            return linear
        import numpy as np
        if (
            not isinstance(out, np.ndarray)
            or out.shape != linear.shape
            or out.dtype != np.float32
            or not out.flags.writeable
            or (np.shares_memory(out, linear) and (out.ctypes.data != linear.ctypes.data or out.strides != linear.strides))
        ):
            raise ValueError("Invalid vignetting output buffer.")
        if out is not linear:
            np.copyto(out, linear, casting="unsafe")
        return out
    import numpy as np
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != linear.shape
        or out.dtype != np.float32
        or not out.flags.writeable
        or (np.shares_memory(out, linear) and (out.ctypes.data != linear.ctypes.data or out.strides != linear.strides))
    ):
        raise ValueError("Invalid vignetting output buffer.")
    x, y = geometry.source_grid(scratch=scratch) if grid is None else grid
    w, h = geometry.source_size
    inv_r2_norm = (w * w + h * h) / 4
    dst = np.empty(linear.shape, dtype=np.float32) if out is None else out
    if scratch is not None:
        with scratch.stage():
            sub_h = 64
            for st in range(0, x.shape[0], sub_h):
                en = min(x.shape[0], st + sub_h)
                ch_shape = (en - st, x.shape[1])
                r2 = scratch.get("vig_r2", ch_shape, np.float64)
                tmp = scratch.get("vig_tmp", ch_shape, np.float64)
                g32 = scratch.get("vig_g32", ch_shape, np.float32)
                np.subtract(x[st:en], w / 2, out=r2)
                r2 *= r2
                np.subtract(y[st:en], h / 2, out=tmp)
                tmp *= tmp
                r2 += tmp
                r2 /= inv_r2_norm
                np.clip(r2, 0, 1, out=r2)
                r2 *= r2
                r2 *= ev
                np.exp2(r2, out=r2)
                np.copyto(g32, r2, casting="unsafe")
                lin_s = linear[st:en]
                dst_s = dst[st:en]
                for ch in range(3):
                    np.multiply(lin_s[..., ch], g32, out=dst_s[..., ch])
        return dst
    r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / inv_r2_norm
    np.clip(r2, 0, 1, out=r2)
    r2 *= r2
    r2 *= ev
    np.exp2(r2, out=r2)
    g32 = r2.astype(np.float32)
    for ch in range(3):
        np.multiply(linear[..., ch], g32, out=dst[..., ch])
    return dst
