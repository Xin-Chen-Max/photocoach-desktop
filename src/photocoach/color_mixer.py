"""Immutable eight-band HSL controls and a bounded float32 display-space transform."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .scratch import Scratch

COLOR_NAMES = ("Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta")
COLOR_KEYS = tuple(name.lower() for name in COLOR_NAMES)
CENTERS = np.array((0, 30, 60, 120, 180, 240, 270, 300, 360), np.float32) / 360
CENTERS_LO = np.ascontiguousarray(CENTERS[:-1])
CENTERS_SPAN = np.ascontiguousarray(CENTERS[1:] - CENTERS[:-1])
# Every band boundary is an exact multiple of 1/12, so int(hue * 12) in 0..12 maps 1:1 to a band.
_SECTOR_TO_BAND = np.array((0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 7, 7), dtype=np.intp)
CENTERS_LO_12 = np.ascontiguousarray(CENTERS_LO[_SECTOR_TO_BAND])
CENTERS_SPAN_12 = np.ascontiguousarray(CENTERS_SPAN[_SECTOR_TO_BAND])
_COLOR_MIXER_BLOCK_PX = 131_072
AXES = ("hue", "saturation", "lightness")
NEUTRAL_BANDS = ((0., 0., 0.),) * 8


@lru_cache(maxsize=64)
def _prepared_bands(bands: tuple[tuple[float, float, float], ...]):
    table = np.array((*bands, bands[0]), np.float32)
    active = []
    for axis in range(3):
        column = table[:, axis]
        if np.any(column):
            active.append((
                axis,
                np.ascontiguousarray(column[:-1][_SECTOR_TO_BAND]),
                np.ascontiguousarray(column[1:][_SECTOR_TO_BAND]),
            ))
    return tuple(active)


@dataclass(frozen=True)
class ColorMixer:
    bands: tuple[tuple[float, float, float], ...] = NEUTRAL_BANDS

    def __post_init__(self):
        if not isinstance(self.bands, (list, tuple)) or len(self.bands) != 8:
            raise ValueError("Color Mixer requires eight color bands.")
        result = []
        for band in self.bands:
            if not isinstance(band, (list, tuple)) or len(band) != 3:
                raise ValueError("Each color requires Hue, Saturation and Lightness.")
            for value, limit in zip(band, (30, 100, 100)):
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or abs(value) > limit:
                    raise ValueError("Invalid Color Mixer value: Hue ±30°, Saturation/Lightness ±100.")
            result.append(tuple(float(value) for value in band))
        object.__setattr__(self, "bands", tuple(result))

    @property
    def neutral(self):
        return self.bands == NEUTRAL_BANDS

    def with_value(self, color, axis, value):
        bands = [list(band) for band in self.bands]
        bands[color][axis] = value
        return ColorMixer(bands)

    def to_dict(self):
        return {key: dict(zip(AXES, band)) for key, band in zip(COLOR_KEYS, self.bands)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != set(COLOR_KEYS):
            raise ValueError("Invalid Color Mixer colors.")
        for band in data.values():
            if not isinstance(band, dict) or set(band) != set(AXES):
                raise ValueError("Invalid Color Mixer axes.")
        return cls(tuple(tuple(data[key][axis] for axis in AXES) for key in COLOR_KEYS))


def apply_color_mixer(rgb, mixer, *, scratch: Scratch | None = None):
    """Modify one float32 row block in place. Selection uses original encoded hue.

    Cubic smoothstep blends adjacent band centers around the hue circle. Neutral
    protection fades from zero at S=0 to full strength at S=.1. S/L move toward
    available headroom; positive values are not exposure multipliers.
    """
    if mixer.neutral or rgb.size == 0:
        return
    if scratch is None:
        scratch = Scratch()
    rows_per_block = max(1, _COLOR_MIXER_BLOCK_PX // max(1, rgb.shape[1]))
    if rgb.shape[0] > rows_per_block:
        for top in range(0, rgb.shape[0], rows_per_block):
            apply_color_mixer(rgb[top : top + rows_per_block], mixer, scratch=scratch)
        return
    shape = rgb.shape[:2]
    red = scratch.get("hsl_r", shape, np.float32)
    green = scratch.get("hsl_g", shape, np.float32)
    blue = scratch.get("hsl_b", shape, np.float32)
    np.copyto(red, rgb[..., 0])
    np.copyto(green, rgb[..., 1])
    np.copyto(blue, rgb[..., 2])
    channels = (red, green, blue)
    maximum = scratch.get("hsl_max", shape, np.float32)
    minimum = scratch.get("hsl_min", shape, np.float32)
    chroma = scratch.get("hsl_chroma", shape, np.float32)
    lightness = scratch.get("hsl_light", shape, np.float32)
    saturation = scratch.get("hsl_sat", shape, np.float32)
    hue = scratch.get("hsl_hue", shape, np.float32)
    hue12 = scratch.get("hsl_h12", shape, np.float32)
    buf0 = scratch.get("hsl_b0", shape, np.float32)
    buf1 = scratch.get("hsl_b1", shape, np.float32)
    buf2 = scratch.get("hsl_b2", shape, np.float32)
    is_gray = scratch.get("hsl_col", shape, np.bool_)
    mask = scratch.get("hsl_mask", shape, np.bool_)
    idx12 = scratch.get("hsl_idx12", shape, np.intp)

    np.maximum(red, green, out=maximum)
    np.maximum(maximum, blue, out=maximum)
    np.minimum(red, green, out=minimum)
    np.minimum(minimum, blue, out=minimum)
    np.subtract(maximum, minimum, out=chroma)
    np.add(maximum, minimum, out=lightness)
    lightness *= np.float32(0.5)

    # At almost-white/black pixels float32 can round L to an endpoint while
    # chroma is still nonzero. Adding is_gray keeps denominator >= 1 for grays
    # so unconditional SIMD division stays finite with +0.0 saturation.
    np.equal(chroma, np.float32(0.0), out=is_gray)
    np.multiply(lightness, np.float32(2.0), out=buf0)
    np.subtract(buf0, np.float32(1.0), out=buf0)
    np.abs(buf0, out=buf0)
    np.subtract(np.float32(1.0), buf0, out=buf0)
    np.maximum(buf0, chroma, out=buf0)
    buf0 += is_gray
    np.divide(chroma, buf0, out=saturation)

    # Branchless RGB -> Hue with tie-breaking precedence matching B > G > R.
    np.subtract(green, blue, out=buf0)
    buf1.fill(np.float32(0.0))
    np.equal(maximum, green, out=mask)
    np.subtract(blue, red, out=buf2)
    buf0 = np.where(mask, buf2, buf0)
    buf1 = np.where(mask, np.float32(2.0), buf1)
    np.equal(maximum, blue, out=mask)
    np.subtract(red, green, out=buf2)
    buf0 = np.where(mask, buf2, buf0)
    buf1 = np.where(mask, np.float32(4.0), buf1)
    np.add(chroma, is_gray, out=buf2)
    np.divide(buf0, buf2, out=hue)
    hue += buf1
    np.logical_not(is_gray, out=mask)
    hue *= mask
    hue /= np.float32(6.0)
    np.less(hue, np.float32(0.0), out=mask)
    hue += mask
    hue += np.float32(0.0)

    np.multiply(hue, np.float32(12.0), out=hue12)
    np.copyto(idx12, hue12, casting="unsafe")
    np.clip(idx12, 0, 12, out=idx12)

    blend = CENTERS_LO_12[idx12]
    np.subtract(hue, blend, out=blend)
    blend /= CENTERS_SPAN_12[idx12]
    np.multiply(blend, np.float32(2.0), out=buf2)
    np.subtract(np.float32(3.0), buf2, out=buf2)
    np.multiply(blend, buf2, out=buf2)
    blend *= buf2

    protection = buf1
    np.divide(saturation, np.float32(0.1), out=protection)
    np.clip(protection, np.float32(0.0), np.float32(1.0), out=protection)
    np.multiply(protection, np.float32(2.0), out=buf2)
    np.subtract(np.float32(3.0), buf2, out=buf2)
    np.multiply(protection, buf2, out=buf2)
    protection *= buf2

    one_minus_blend = chroma
    np.subtract(np.float32(1.0), blend, out=one_minus_blend)

    hue_changed = False
    for axis, band_lo, band_hi in _prepared_bands(mixer.bands):
        amount = band_lo[idx12]
        amount *= one_minus_blend
        hi_val = band_hi[idx12]
        hi_val *= blend
        amount += hi_val
        amount *= protection
        if axis == 0:
            hue_changed = True
            amount /= np.float32(360.0)
            hue += amount
            np.greater_equal(hue, np.float32(1.0), out=mask)
            hue -= mask
            np.less(hue, np.float32(0.0), out=mask)
            hue += mask
            hue += np.float32(0.0)
        else:
            amount /= np.float32(100.0)
            target = saturation if axis == 1 else lightness
            np.subtract(np.float32(1.0), target, out=buf2)
            headroom = np.where(amount < np.float32(0.0), target, buf2)
            headroom *= amount
            target += headroom
            np.clip(target, np.float32(0.0), np.float32(1.0), out=target)

    amplitude = buf0
    np.subtract(np.float32(1.0), lightness, out=amplitude)
    np.minimum(lightness, amplitude, out=amplitude)
    amplitude *= saturation
    if hue_changed:
        np.multiply(hue, np.float32(12.0), out=hue12)
    k = buf2
    tmp = maximum
    for channel, offset in enumerate((0, 8, 4)):
        np.add(np.float32(offset), hue12, out=k)
        np.greater_equal(k, np.float32(12.0), out=mask)
        np.multiply(mask, np.float32(12.0), out=tmp)
        k -= tmp
        np.subtract(k, np.float32(3.0), out=tmp)
        np.subtract(np.float32(9.0), k, out=k)
        np.minimum(tmp, k, out=tmp)
        np.minimum(tmp, np.float32(1.0), out=tmp)
        np.maximum(np.float32(-1.0), tmp, out=tmp)
        tmp *= amplitude
        np.subtract(lightness, tmp, out=channels[channel])
        np.clip(channels[channel], np.float32(0.0), np.float32(1.0), out=rgb[..., channel])
