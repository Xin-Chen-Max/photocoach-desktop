"""Immutable 3-way Color Grading model and bounded float32 display-space transform.

Luma zone weights use the encoded display-space proxy Y = 0.2126*R + 0.7152*G + 0.0722*B
(not physical scene luminance). Pure color-wheel tints (luminance=0) subtract their own
luma proxy so chromatic shifts stay luma-neutral before SDR [0, 1] clipping.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Any

import numpy as np

from .scratch import Scratch

WHEEL_NAMES = ("shadows", "midtones", "highlights")
WHEEL_FIELDS = ("hue", "saturation", "luminance")

_TINT_STRENGTH = np.float32(0.35)
_LUMINANCE_STRENGTH = np.float32(0.15)
_CENTER_SHADOWS = np.float32(1.0 / 3.0)
_CENTER_HIGHLIGHTS = np.float32(2.0 / 3.0)
_HALF_WIDTH_MIN = np.float32(0.18)
_HALF_WIDTH_SPAN = np.float32(0.42)
_COLOR_GRADING_BLOCK_PX = 65_536
_LUM_GRID_N = 512
# For h >= 0.18, k in [0.5, 2], |L| <= 1: |A''(u)| <= 4*0.15*(8 + 10*3/h + 3*6/h^2 + 6/(4*h^3)) < 600.
_LUM_INTERP_ERR = 600.0 / (8.0 * _LUM_GRID_N * _LUM_GRID_N)
_LUM_GRID_U = np.linspace(0.0, 1.0, _LUM_GRID_N + 1, dtype=np.float64)
_LUM_GRID_U.setflags(write=False)


def _finite_bound(
    value: Any,
    low: float,
    high: float,
    name: str,
    *,
    upper_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    val = float(value)
    in_range = (low <= val < high) if upper_exclusive else (low <= val <= high)
    if not math.isfinite(val) or not in_range:
        upper = ")" if upper_exclusive else "]"
        raise ValueError(f"{name} must be finite and in [{low:g}, {high:g}{upper}.")
    return 0.0 if val == 0.0 else val


@dataclass(frozen=True)
class ColorWheel:
    hue: float = 0.0
    saturation: float = 0.0
    luminance: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "hue", _finite_bound(self.hue, 0.0, 360.0, "Hue", upper_exclusive=True))
        object.__setattr__(self, "saturation", _finite_bound(self.saturation, 0.0, 1.0, "Saturation"))
        object.__setattr__(self, "luminance", _finite_bound(self.luminance, -1.0, 1.0, "Luminance"))

    @property
    def is_identity(self) -> bool:
        return self.saturation == 0.0 and self.luminance == 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "hue": self.hue,
            "saturation": self.saturation,
            "luminance": self.luminance,
        }

    @classmethod
    def from_dict(cls, value: dict) -> ColorWheel:
        if not isinstance(value, dict) or set(value) != set(WHEEL_FIELDS):
            raise ValueError("Invalid Color Wheel parameters.")
        return cls(
            hue=value["hue"],
            saturation=value["saturation"],
            luminance=value["luminance"],
        )


@dataclass(frozen=True)
class ColorGrading:
    shadows: ColorWheel = ColorWheel()
    midtones: ColorWheel = ColorWheel()
    highlights: ColorWheel = ColorWheel()
    blend: float = 0.5
    balance: float = 0.0

    def __post_init__(self) -> None:
        for name in WHEEL_NAMES:
            if not isinstance(getattr(self, name), ColorWheel):
                raise ValueError(f"Invalid Color Grading {name} wheel.")
        object.__setattr__(self, "blend", _finite_bound(self.blend, 0.0, 1.0, "Blend"))
        object.__setattr__(self, "balance", _finite_bound(self.balance, -1.0, 1.0, "Balance"))

    @property
    def is_identity(self) -> bool:
        return (
            self.shadows.is_identity
            and self.midtones.is_identity
            and self.highlights.is_identity
        )

    def with_wheel(self, zone: str, wheel: ColorWheel) -> ColorGrading:
        if zone not in WHEEL_NAMES:
            raise ValueError(f"Unknown Color Grading zone: {zone}")
        if not isinstance(wheel, ColorWheel):
            raise ValueError(f"Invalid Color Grading {zone} wheel.")
        return replace(self, **{zone: wheel})

    def to_dict(self) -> dict[str, object]:
        return {
            "shadows": self.shadows.to_dict(),
            "midtones": self.midtones.to_dict(),
            "highlights": self.highlights.to_dict(),
            "blend": self.blend,
            "balance": self.balance,
        }

    @classmethod
    def from_dict(cls, value: dict) -> ColorGrading:
        expected = {"shadows", "midtones", "highlights", "blend", "balance"}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("Unknown or missing Color Grading parameters.")
        return cls(
            shadows=ColorWheel.from_dict(value["shadows"]),
            midtones=ColorWheel.from_dict(value["midtones"]),
            highlights=ColorWheel.from_dict(value["highlights"]),
            blend=value["blend"],
            balance=value["balance"],
        )


def _hue_to_rgb(hue_deg: float) -> tuple[float, float, float]:
    """Convert hue angle in [0, 360) degrees to pure saturated RGB on [0, 1]."""
    sector = (float(hue_deg) % 360.0) / 60.0
    index = int(math.floor(sector)) % 6
    frac = sector - math.floor(sector)
    if index == 0:
        return (1.0, frac, 0.0)
    if index == 1:
        return (1.0 - frac, 1.0, 0.0)
    if index == 2:
        return (0.0, 1.0, frac)
    if index == 3:
        return (0.0, 1.0 - frac, 1.0)
    if index == 4:
        return (frac, 0.0, 1.0)
    return (1.0, 0.0, 1.0 - frac)


def _wheel_delta(wheel: ColorWheel, lum_scale: float = 1.0) -> tuple[np.float32, np.float32, np.float32]:
    """Compute display-space RGB offset for one wheel; tint is luma-proxy neutral."""
    if wheel.saturation > 0.0:
        cr, cg, cb = _hue_to_rgb(wheel.hue)
        yc = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
        scale = float(_TINT_STRENGTH) * wheel.saturation
        tr = scale * (cr - yc)
        tg = scale * (cg - yc)
        tb = scale * (cb - yc)
    else:
        tr = tg = tb = 0.0
    lum = float(_LUMINANCE_STRENGTH) * wheel.luminance * lum_scale
    return (np.float32(tr + lum), np.float32(tg + lum), np.float32(tb + lum))


def _luminance_slope_on_u(
    u: np.ndarray, ds: float, dm: float, dh: float, h: float, k: float
) -> np.ndarray:
    """Evaluate A(u) = g'(y(u)) for g(y) = 4*y*(1-y)*delta(u(y)) via y*(1-y)*du/dy = u*(1-u)."""
    inv_2h = 1.0 / (2.0 * h)
    ta = np.clip((u - (float(_CENTER_SHADOWS) - h)) * inv_2h, 0.0, 1.0)
    sa = ta * ta * (3.0 - 2.0 * ta)
    dsa_du = 6.0 * ta * (1.0 - ta) * inv_2h
    tb = np.clip((u - (float(_CENTER_HIGHLIGHTS) - h)) * inv_2h, 0.0, 1.0)
    sb = tb * tb * (3.0 - 2.0 * tb)
    dsb_du = 6.0 * tb * (1.0 - tb) * inv_2h
    delta = ds + (dm - ds) * sa + (dh - dm) * sb
    ddelta_du = (dm - ds) * dsa_du + (dh - dm) * dsb_du
    one_minus_2y = (k - (1.0 + k) * u) / (k + (1.0 - k) * u)
    return 4.0 * one_minus_2y * delta + 4.0 * u * (1.0 - u) * ddelta_du


@lru_cache(maxsize=256)
def _luminance_monotone_scale(
    lum_s: float, lum_m: float, lum_h: float, blend: float, balance: float
) -> float:
    """Conservative safe scale in (0, 1] keeping y + s*g(y) monotone for all y in [0, 1].

    Defines A(u) = g'(y(u)) via y*(1-y)*du/dy = u*(1-u). On the uniform grid plus clipped
    smoothstep knots, every smooth subinterval has length <= 1/_LUM_GRID_N and |A''(u)| < 600,
    bounding linear interpolation error in A by _LUM_INTERP_ERR (~2.86e-4). A tiny positive
    slope below _LUM_INTERP_ERR may be slightly scaled by this precision fringe.
    """
    lstr = float(_LUMINANCE_STRENGTH)
    l_max = max(abs(lum_s), abs(lum_m), abs(lum_h))
    if l_max == 0.0:
        return 1.0
    h = float(_HALF_WIDTH_MIN + _HALF_WIDTH_SPAN * np.float32(blend))
    # |4*(1-2y)*delta| <= 4*lstr*l_max; 4*u*(1-u) <= 1 and S'(u) <= 3/(4*h) bound negative slope.
    dec_sum = max(0.0, lum_s - lum_m) + max(0.0, lum_m - lum_h)
    if lstr * (4.0 * l_max + dec_sum * (0.75 / h)) <= 1.0:
        return 1.0
    c_s = float(_CENTER_SHADOWS)
    c_h = float(_CENTER_HIGHLIGHTS)
    knots = np.clip((c_s - h, c_s + h, c_h - h, c_h + h), 0.0, 1.0)
    u = np.concatenate((_LUM_GRID_U, knots))
    k = float(np.float32(2.0 ** float(balance))) if balance != 0.0 else 1.0
    slope_lb = float(_luminance_slope_on_u(u, lstr * lum_s, lstr * lum_m, lstr * lum_h, h, k).min()) - _LUM_INTERP_ERR
    return 1.0 if slope_lb >= -1.0 else (1.0 / (-slope_lb))


def _compute_zone_weights_into(
    y: np.ndarray,
    u: np.ndarray | None,
    w_s: np.ndarray | None,
    w_m: np.ndarray | None,
    w_h: np.ndarray | None,
    tmp: np.ndarray,
    blend: float,
    balance: float,
    *,
    need_s: bool = True,
    need_m: bool = True,
    need_h: bool = True,
) -> None:
    """Populate smooth partition-of-unity shadow/midtone/highlight weights in the buffer precision."""
    if balance == 0.0:
        u_src = y
    else:
        assert u is not None
        k = np.float32(2.0 ** float(balance))
        np.multiply(y, np.float32(k - 1.0), out=tmp)
        tmp += np.float32(1.0)
        np.multiply(y, k, out=u)
        u /= tmp
        u_src = u

    h = _HALF_WIDTH_MIN + _HALF_WIDTH_SPAN * np.float32(blend)
    inv_2h = np.float32(1.0 / (2.0 * float(h)))

    if need_s or need_m:
        assert w_m is not None
        # Shadow -> Midtone transition S_a(u)
        np.subtract(u_src, _CENTER_SHADOWS - h, out=tmp)
        tmp *= inv_2h
        np.clip(tmp, np.float32(0.0), np.float32(1.0), out=tmp)
        np.multiply(tmp, np.float32(2.0), out=w_m)
        np.subtract(np.float32(3.0), w_m, out=w_m)
        w_m *= tmp
        w_m *= tmp  # w_m now holds sa = S(a)
        if need_s:
            assert w_s is not None
            np.subtract(np.float32(1.0), w_m, out=w_s)

    if need_m or need_h:
        assert w_h is not None
        # Midtone -> Highlight transition S_b(u)
        np.subtract(u_src, _CENTER_HIGHLIGHTS - h, out=tmp)
        tmp *= inv_2h
        np.clip(tmp, np.float32(0.0), np.float32(1.0), out=tmp)
        np.multiply(tmp, np.float32(2.0), out=w_h)
        np.subtract(np.float32(3.0), w_h, out=w_h)
        w_h *= tmp
        w_h *= tmp  # w_h now holds sb = S(b)
        if need_m:
            assert w_m is not None
            w_m -= w_h
            np.maximum(w_m, np.float32(0.0), out=w_m)


def zone_weights(
    luma: np.ndarray,
    *,
    blend: float = 0.5,
    balance: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth (shadows, midtones, highlights) weights summing to 1 over luma in [0, 1]."""
    blend_v = _finite_bound(blend, 0.0, 1.0, "Blend")
    balance_v = _finite_bound(balance, -1.0, 1.0, "Balance")
    y = np.clip(np.asarray(luma, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    shape = y.shape
    u = np.empty(shape, dtype=np.float32)
    w_s = np.empty(shape, dtype=np.float32)
    w_m = np.empty(shape, dtype=np.float32)
    w_h = np.empty(shape, dtype=np.float32)
    tmp = np.empty(shape, dtype=np.float32)
    _compute_zone_weights_into(y, u, w_s, w_m, w_h, tmp, blend_v, balance_v)
    return w_s, w_m, w_h


def apply_color_grading(
    encoded_rgb: np.ndarray,
    grading: ColorGrading,
    *,
    scratch: Scratch | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Apply 3-way Color Grading in float32 encoded sRGB space.

    When grading.is_identity is True, short-circuits without allocating or modifying pixels.
    """
    if not isinstance(grading, ColorGrading):
        raise ValueError("Color Grading requires a validated ColorGrading instance.")
    if in_place:
        if not isinstance(encoded_rgb, np.ndarray):
            raise ValueError("In-place Color Grading requires a NumPy array.")
        arr = encoded_rgb
    else:
        arr = np.asarray(encoded_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError("Color Grading requires an H x W x 3 floating-point RGB array.")
    if in_place and (arr.dtype != np.float32 or (not grading.is_identity and arr.size > 0 and not arr.flags.writeable)):
        raise ValueError("In-place Color Grading requires a writeable float32 RGB array.")

    if grading.is_identity or arr.size == 0:
        if in_place or arr.dtype == np.float32:
            return arr
        return arr.astype(np.float32, copy=False)

    src = arr if arr.dtype == np.float32 else arr.astype(np.float32, copy=False)
    if scratch is None:
        scratch = Scratch()
    lum_scale = _luminance_monotone_scale(
        grading.shadows.luminance,
        grading.midtones.luminance,
        grading.highlights.luminance,
        grading.blend,
        grading.balance,
    )
    work_dtype = np.float64 if lum_scale < 1.0 else np.float32
    ds = _wheel_delta(grading.shadows, lum_scale)
    dm = _wheel_delta(grading.midtones, lum_scale)
    dh = _wheel_delta(grading.highlights, lum_scale)
    need_s = not grading.shadows.is_identity
    need_m = not grading.midtones.is_identity
    need_h = not grading.highlights.is_identity
    need_u = grading.balance != 0.0 or (int(need_s) + int(need_m) + int(need_h) >= 2)

    out = src if in_place else np.empty(src.shape, dtype=np.float32)
    height, width = src.shape[:2]
    rows_per_block = max(1, _COLOR_GRADING_BLOCK_PX // max(1, width))
    for top in range(0, height, rows_per_block):
        src_blk = src[top : top + rows_per_block]
        out_blk = out[top : top + rows_per_block]
        shape = src_blk.shape[:2]
        red = scratch.get("hsl_r", shape, np.float32)
        green = scratch.get("hsl_g", shape, np.float32)
        blue = scratch.get("hsl_b", shape, np.float32)
        np.copyto(red, src_blk[..., 0])
        np.copyto(green, src_blk[..., 1])
        np.copyto(blue, src_blk[..., 2])
        y = scratch.get("cg_y", shape, work_dtype)
        u = scratch.get("cg_u", shape, work_dtype) if need_u else None
        w_s = scratch.get("cg_ws", shape, work_dtype) if need_s else None
        w_m = scratch.get("cg_wm", shape, work_dtype) if (need_s or need_m) else None
        w_h = scratch.get("cg_wh", shape, work_dtype) if (need_m or need_h) else None
        env = scratch.get("cg_env", shape, work_dtype)
        tmp = scratch.get("cg_tmp", shape, work_dtype)

        # Display-space luma proxy Y in [0, 1]; use float64 intermediates only when lum_scale < 1.
        np.multiply(red, work_dtype(0.2126), out=y, dtype=work_dtype)
        np.multiply(green, work_dtype(0.7152), out=tmp, dtype=work_dtype)
        y += tmp
        np.multiply(blue, work_dtype(0.0722), out=tmp, dtype=work_dtype)
        y += tmp
        np.clip(y, np.float32(0.0), np.float32(1.0), out=y)

        _compute_zone_weights_into(
            y, u, w_s, w_m, w_h, tmp, grading.blend, grading.balance,
            need_s=need_s, need_m=need_m, need_h=need_h,
        )

        # Smooth endpoint envelope 4 * y * (1 - y) anchors pure black/white and prevents gamut blowups.
        np.subtract(np.float32(1.0), y, out=env)
        env *= y
        env *= np.float32(4.0)

        for channel, plane in enumerate((red, green, blue)):
            has_delta = False
            if need_s and ds[channel] != 0.0:
                np.multiply(w_s, ds[channel], out=tmp)
                has_delta = True
            if need_m and dm[channel] != 0.0:
                if has_delta:
                    np.multiply(w_m, dm[channel], out=u)
                    tmp += u
                else:
                    np.multiply(w_m, dm[channel], out=tmp)
                    has_delta = True
            if need_h and dh[channel] != 0.0:
                if has_delta:
                    np.multiply(w_h, dh[channel], out=u)
                    tmp += u
                else:
                    np.multiply(w_h, dh[channel], out=tmp)
                    has_delta = True
            if has_delta:
                if not (need_s and ds[channel] != 0.0):
                    tmp += np.float32(0.0)
                tmp *= env
                plane += tmp
            np.clip(plane, np.float32(0.0), np.float32(1.0), out=out_blk[..., channel])
    return out
