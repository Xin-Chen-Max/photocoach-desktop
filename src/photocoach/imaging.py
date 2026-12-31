"""Phase 0 RAW pipeline: sensor WB -> linear sRGB -> exposure -> SDR sRGB.

This is a bounded SDR development experiment, not an unclipped scene-linear
RAW engine. LibRaw's uint16 output may already clip highlights / out-of-gamut
colors before our float32 stage. Negative exposure cannot recover that data.
Half-size Bayer processing differs from full-size AHD demosaicing; it cannot
establish noise, sharpening, or fine-detail quality.

Primary references consulted for this implementation:
https://letmaik.github.io/rawpy/api/rawpy.Params.html
https://letmaik.github.io/rawpy/api/rawpy.RawPy.html
https://github.com/LibRaw/LibRaw/blob/master/src/postprocessing/postprocessing_utils_dcrdefs.cpp
https://www.libraw.org/node/2601
https://pillow.readthedocs.io/en/stable/reference/ImageCms.html
https://github.com/cgohlke/tifffile
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib.metadata
import math
from pathlib import Path
import platform
import threading
from concurrent.futures import CancelledError
from typing import Any, Literal

import numpy as np

from .safe_io import atomic_write, is_supported_raw_suffix, sha256_file, validate_destination
from .scratch import (
    Scratch,
    ScratchPool,
    in_strip_worker,
    resolve_strip_workers,
    run_strip_tasks,
)

PIPELINE_VERSION = "phase0-linear-srgb-v1"
BASE_RENDERINGS = ("natural_v1", "neutral_v1", "legacy_v1")
NATURAL_STRENGTH = np.float32(2.5)
_SRGB_LINEAR_CUTOFF = np.float32(0.0031308)
_SRGB_BLOCK_PX = 65_536


def _apply_base_rendering_planes(
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    scratch: Scratch,
) -> None:
    """Apply natural_v1 luminance shoulder and radial chroma compression to contiguous planes."""
    np.maximum(red, np.float32(0.0), out=red)
    np.maximum(green, np.float32(0.0), out=green)
    np.maximum(blue, np.float32(0.0), out=blue)
    shape = red.shape
    y = scratch.get("base_y", shape, np.float32)
    gain = scratch.get("base_gain", shape, np.float32)
    peak = scratch.get("base_peak", shape, np.float32)
    np.multiply(red, np.float32(.2126), out=y)
    np.multiply(green, np.float32(.7152), out=peak)
    y += peak
    np.multiply(blue, np.float32(.0722), out=peak)
    y += peak
    np.multiply(y, NATURAL_STRENGTH - 1, out=gain)
    gain += 1
    np.divide(NATURAL_STRENGTH, gain, out=gain)
    y *= gain
    np.minimum(y, 1, out=y)
    np.maximum(red, green, out=peak)
    np.maximum(peak, blue, out=peak)
    peak *= gain
    if np.any(peak > 1):
        # RGB' = RGB * (gain * scale) + Y' * (1-scale).
        # Fuse chroma subtraction/addition into a scalar gain and offset.
        in_gamut = scratch.get("base_ingamut", shape, np.bool_)
        np.less_equal(peak, np.float32(1.0), out=in_gamut)
        weight = scratch.get("base_weight", shape, np.float32)
        peak -= y
        np.maximum(peak, np.float32(1e-20), out=peak)
        np.subtract(np.float32(1), y, out=weight)
        np.divide(weight, peak, out=weight)
        np.clip(weight, 0, 1, out=weight)
        np.copyto(weight, np.float32(1.0), where=in_gamut)
        gain *= weight
        np.subtract(np.float32(1), weight, out=weight)
        y *= weight
        for channel in (red, green, blue):
            channel *= gain
            channel += y
    else:
        for channel in (red, green, blue):
            channel *= gain


def apply_base_rendering(block, mode, scratch):
    """Fixed luminance shoulder, with radial chroma compression into SDR sRGB.

    Natural v1 maps Y to 2.5*Y/(1+1.5*Y). It preserves black and unit white,
    lifts lower tones and approaches white smoothly. This is a display look,
    not an exposure calibration or a camera JPEG profile. Chroma is reduced
    only when the mapped RGB would exceed the destination gamut.
    """
    if mode not in BASE_RENDERINGS:
        raise ValueError("Unknown base rendering version.")
    if mode != "natural_v1" or block.size == 0:
        return
    if scratch is None:
        scratch = Scratch()
    rows = max(1, _SRGB_BLOCK_PX // max(1, block.shape[1]))
    if block.dtype != np.float32:
        for start in range(0, block.shape[0], rows):
            sub = block[start : start + rows]
            np.maximum(sub, 0, out=sub)
            shape = sub.shape[:2]
            y = scratch.get("base_y", shape, np.float32)
            gain = scratch.get("base_gain", shape, np.float32)
            peak = scratch.get("base_peak", shape, np.float32)
            np.multiply(sub[..., 0], np.float32(.2126), out=y)
            np.multiply(sub[..., 1], np.float32(.7152), out=peak)
            y += peak
            np.multiply(sub[..., 2], np.float32(.0722), out=peak)
            y += peak
            np.multiply(y, NATURAL_STRENGTH - 1, out=gain)
            gain += 1
            np.divide(NATURAL_STRENGTH, gain, out=gain)
            y *= gain
            np.minimum(y, 1, out=y)
            np.maximum(sub[..., 0], sub[..., 1], out=peak)
            np.maximum(peak, sub[..., 2], out=peak)
            peak *= gain
            if np.any(peak > 1):
                in_gamut = scratch.get("base_ingamut", shape, np.bool_)
                np.less_equal(peak, np.float32(1.0), out=in_gamut)
                weight = scratch.get("base_weight", shape, np.float32)
                peak -= y
                np.maximum(peak, np.float32(1e-20), out=peak)
                np.subtract(np.float32(1), y, out=weight)
                np.divide(weight, peak, out=weight)
                np.clip(weight, 0, 1, out=weight)
                np.copyto(weight, np.float32(1.0), where=in_gamut)
                gain *= weight
                np.subtract(np.float32(1), weight, out=weight)
                y *= weight
                for c in range(3):
                    ch = sub[..., c]
                    ch *= gain
                    ch += y
            else:
                for c in range(3):
                    sub[..., c] *= gain
        return
    for start in range(0, block.shape[0], rows):
        sub = block[start : start + rows]
        shape = sub.shape[:2]
        red = scratch.get("hsl_r", shape, np.float32)
        green = scratch.get("hsl_g", shape, np.float32)
        blue = scratch.get("hsl_b", shape, np.float32)
        np.copyto(red, sub[..., 0])
        np.copyto(green, sub[..., 1])
        np.copyto(blue, sub[..., 2])
        _apply_base_rendering_planes(red, green, blue, scratch)
        np.copyto(sub[..., 0], red)
        np.copyto(sub[..., 1], green)
        np.copyto(sub[..., 2], blue)


@dataclass(frozen=True)
class RawOptions:
    """WB gains multiply camera sensor coefficients, not display RGB or Kelvin.

    Effective RGGB coefficients are normalized by the first green coefficient.
    LibRaw additionally normalizes them during scale_colors. Consequently a
    common gain applied to all channels is NOT exposure; use exposure_ev.
    """

    wb_mode: Literal["camera", "custom"] = "camera"
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.wb_mode not in ("camera", "custom"):
            raise ValueError("White balance mode must be camera or custom.")
        if len(self.wb_gains) != 3:
            raise ValueError("White balance requires three relative RGB multipliers.")
        gains = tuple(float(value) for value in self.wb_gains)
        if any(not math.isfinite(value) or not 0.25 <= value <= 4.0 for value in gains):
            raise ValueError("Relative white balance multipliers must be finite values from 0.25 to 4.0.")
        object.__setattr__(self, "wb_gains", gains)


@dataclass(frozen=True)
class DecodedPhoto:
    """Read-only float32 image; metadata is local only, never an AI payload.

    metadata contains: photo_id/sha256, file_size, pipeline_version, versions,
    raw_size/visible_size/output_size (width,height), orientation_flip,
    optional recommended_crop (unrotated left,top,width,height; not applied),
    camera_whitebalance/effective_whitebalance (sensor R,G,B,G2), black_levels,
    white_level, half_size, color_space and warnings. Optional shooting fields:
    make, model, lens, iso, exposure_seconds, aperture, focal_length_mm.
    No GPS, author, timestamps, or filesystem paths are copied into metadata.
    """

    linear_rgb: np.ndarray
    metadata: dict[str, Any]
    options: RawOptions
    half_size: bool
    source_path: Path


def dependency_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": platform.python_version()}
    for package in ("rawpy", "numpy", "Pillow", "tifffile", "PySide6"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    try:
        import rawpy

        versions["libraw"] = ".".join(str(part) for part in rawpy.libraw_version)
    except ImportError:
        versions["libraw"] = "not installed"
    return versions


def effective_whitebalance(
    camera_wb: list[float] | tuple[float, ...], options: RawOptions,
    *, color_desc: str = "RGBG", num_colors: int = 3,
) -> tuple[float, float, float, float]:
    """Validate as-shot RGBG coefficients and derive reproducible user WB."""
    if color_desc.rstrip("\x00") != "RGBG" or num_colors not in (3, 4):
        raise ValueError("Phase 0 supports only RGBG sensor layouts.")
    values = [float(value) for value in camera_wb]
    if len(values) != 4 or any(not math.isfinite(value) or value <= 0 for value in values[:3]):
        raise ValueError("This RAW has no valid camera white balance. Processing stopped to avoid an automatic fallback.")
    if values[3] == 0 and num_colors == 3:
        values[3] = values[1]
    if not math.isfinite(values[3]) or values[3] <= 0:
        raise ValueError("The second green white balance coefficient is invalid.")
    gains = options.wb_gains if options.wb_mode == "custom" else (1.0, 1.0, 1.0)
    multiplied = [values[0] * gains[0], values[1] * gains[1], values[2] * gains[2], values[3] * gains[1]]
    return tuple(value / multiplied[1] for value in multiplied)  # type: ignore[return-value]


def _rational(value: Any) -> float:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return float(value[0]) / float(value[1])
    return float(value)


def _shooting_metadata(path: Path) -> dict[str, Any]:
    """Read only allowlisted TIFF/EXIF headers, never embedded image pixels."""
    import tifffile

    result: dict[str, Any] = {}
    try:
        with tifffile.TiffFile(path) as tiff:
            tags = tiff.pages[0].tags
            for tag, key in (("Make", "make"), ("Model", "model")):
                if tag in tags:
                    result[key] = str(tags[tag].value).strip("\x00 ")
            exif = tags["ExifTag"].value if "ExifTag" in tags else {}
            if isinstance(exif, dict):
                for tag, key in (
                    ("ExposureTime", "exposure_seconds"),
                    ("FNumber", "aperture"),
                    ("FocalLength", "focal_length_mm"),
                    ("ISOSpeedRatings", "iso"),
                    ("PhotographicSensitivity", "iso"),
                ):
                    if tag in exif:
                        try:
                            value = _rational(exif[tag])
                            if math.isfinite(value) and value > 0:
                                result[key] = value
                        except (TypeError, ValueError, ZeroDivisionError):
                            pass
                if "LensModel" in exif:
                    result["lens"] = str(exif["LensModel"]).strip("\x00 ")
                if "ExposureBiasValue" in exif:
                    try:
                        bias = _rational(exif["ExposureBiasValue"])
                        if math.isfinite(bias):
                            result["exposure_bias_ev"] = bias
                    except (TypeError, ValueError, ZeroDivisionError):
                        pass
    except (OSError, ValueError, KeyError, IndexError):
        result["metadata_warning"] = "Some shooting information could not be read; RAW decoding is unaffected."
    return result


def _fingerprint(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _check_source_unchanged(path: Path, before: tuple[int, int, int]) -> None:
    if _fingerprint(path) != before:
        raise RuntimeError("Another program changed the source file during reading. Reopen the photo.")


def decode_raw(
    path: str | Path, options: RawOptions = RawOptions(), *, half_size: bool = True, cancel=None
) -> DecodedPhoto:
    """Decode with explicit WB and brightness settings; run on a worker thread.

    no_auto_scale stays False: disabling it also disables sensor white balance.
    adjust_maximum_thr=0 suppresses the image-dependent maximum adjustment.
    Camera WB is supplied explicitly rather than use_camera_wb=True, which can
    silently fall back to auto WB. Explicit user WB is used for both modes so
    LibRaw's color matrix selection follows the same semantics in both modes.
    """
    import rawpy

    if cancel is not None and cancel.is_set():
        raise CancelledError()
    source = Path(path).expanduser().resolve(strict=True)
    if not is_supported_raw_suffix(source) or not source.is_file():
        raise ValueError("Choose an existing Sony .ARW or Nikon .NEF file.")
    before = _fingerprint(source)
    digest = sha256_file(source)
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    libraw_error = getattr(rawpy, "LibRawError", ())
    if not (isinstance(libraw_error, type) and issubclass(libraw_error, BaseException)):
        libraw_error = ()
    # File-like input guarantees our source handle is opened read-only.
    try:
        with source.open("rb") as stream, rawpy.imread(stream) as raw:
            sizes = raw.sizes
            camera_wb = list(raw.camera_whitebalance)
            color_desc = raw.color_desc.decode("ascii", errors="replace")
            wb = effective_whitebalance(camera_wb, options, color_desc=color_desc, num_colors=raw.num_colors)
            metadata: dict[str, Any] = {
                "photo_id": digest,
                "sha256": digest,
                "file_size": before[0],
                "pipeline_version": PIPELINE_VERSION,
                "versions": dependency_versions(),
                "raw_size": [int(sizes.raw_width), int(sizes.raw_height)],
                "visible_size": [int(sizes.width), int(sizes.height)],
                "orientation_flip": int(sizes.flip),
                "camera_whitebalance": camera_wb,
                "effective_whitebalance": list(wb),
                "black_levels": [int(value) for value in raw.black_level_per_channel],
                "white_level": int(raw.white_level),
                "half_size": bool(half_size),
                "color_space": "linear sRGB (D65), bounded LibRaw uint16 -> float32",
                "warnings": [
                    "LibRaw may clip highlights or out-of-gamut colors before output. Lowering exposure does not recover clipped RAW highlights.",
                    "Half-size previews cannot establish final detail, noise, or sharpness." if half_size else "Full-size AHD reconstruction has different detail from the half-size preview.",
                ],
            }
            crop_fields = ("crop_left_margin", "crop_top_margin", "crop_width", "crop_height")
            if all(hasattr(sizes, name) for name in crop_fields):
                metadata["recommended_crop"] = [int(getattr(sizes, name)) for name in crop_fields]
            decoded = raw.postprocess(
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                half_size=bool(half_size),
                four_color_rgb=False,
                use_camera_wb=False,
                use_auto_wb=False,
                user_wb=list(wb),
                output_color=rawpy.ColorSpace.sRGB,
                output_bps=16,
                gamma=(1.0, 1.0),
                no_auto_bright=True,
                no_auto_scale=False,
                adjust_maximum_thr=0.0,
                bright=1.0,
                highlight_mode=rawpy.HighlightMode.Clip,
                exp_shift=1.0,
                exp_preserve_highlights=0.0,
                median_filter_passes=0,
                fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off,
                # user_flip=None uses RAW orientation; no second EXIF rotation.
            )
    except libraw_error as exc:
        raise ValueError(
            "This RAW format or compression mode (for example Nikon High-Efficiency HE/HE*) is not supported by the local LibRaw decoder."
        ) from exc
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    _check_source_unchanged(source, before)
    if decoded.dtype != np.uint16 or decoded.ndim != 3 or decoded.shape[2] != 3:
        raise ValueError("The decoder did not return the expected 16-bit RGB image.")
    linear = decoded.astype(np.float32)
    linear *= np.float32(1.0 / 65535.0)
    linear.setflags(write=False)
    metadata["output_size"] = [int(linear.shape[1]), int(linear.shape[0])]
    metadata.update(_shooting_metadata(source))
    # The header reader reopens the path and may have seen a replacement file.
    _check_source_unchanged(source, before)
    return DecodedPhoto(linear, metadata, options, bool(half_size), source)


@dataclass(frozen=True)
class CameraPreviewResult:
    """Read-only camera-rendered preview extracted from a RAW file (never modified or exported)."""

    pixels: np.ndarray | None
    source_kind: Literal["embedded_jpeg", "embedded_bitmap", "unavailable"] = "unavailable"
    fallback_reason: str = ""


def _apply_libraw_flip(arr: np.ndarray, flip: int) -> np.ndarray:
    """Apply the inverse of white_balance.sensor_position for LibRaw 3-bit flip codes 0..7."""
    if flip not in (1, 2, 3, 4, 5, 6, 7):
        return arr
    if flip & 2:
        arr = arr[::-1, :]
    if flip & 1:
        arr = arr[:, ::-1]
    if flip & 4:
        arr = np.swapaxes(arr, 0, 1)
    return arr


def _should_apply_libraw_flip(arr: np.ndarray, flip: int, expected_size: tuple[int, int] | None) -> bool:
    """Decide whether a thumbnail still needs LibRaw flip relative to oriented expected_size."""
    if flip not in (1, 2, 3, 4, 5, 6, 7):
        return False
    if expected_size is None or not (flip & 4):
        return True
    if expected_size[0] == expected_size[1] or arr.shape[1] == arr.shape[0]:
        return True
    return (arr.shape[1] > arr.shape[0]) != (expected_size[0] > expected_size[1])


def extract_camera_preview(
    path: str | Path,
    *,
    expected_photo_id: str | None = None,
    expected_size: tuple[int, int] | None = None,
    orientation_flip: int | None = None,
    cancel=None,
) -> CameraPreviewResult:
    """Extract the read-only camera embedded JPEG/bitmap preview reflecting as-shot camera settings.

    Missing or corrupt thumbnails return 'unavailable' with a fallback reason.
    A mismatch with the open photo raises before decoding or caching a reference.
    """
    import io
    from PIL import Image, ImageOps
    import rawpy

    if cancel is not None and cancel.is_set():
        raise CancelledError()
    try:
        source = Path(path).expanduser().resolve(strict=True)
    except OSError:
        return CameraPreviewResult(None, "unavailable", "source_unavailable")
    if not is_supported_raw_suffix(source) or not source.is_file():
        return CameraPreviewResult(None, "unavailable", "unsupported_source")
    libraw_error = getattr(rawpy, "LibRawError", ())
    if not (isinstance(libraw_error, type) and issubclass(libraw_error, BaseException)):
        libraw_error = ()
    no_thumb_err = getattr(rawpy, "LibRawNoThumbnailError", ())
    if not (isinstance(no_thumb_err, type) and issubclass(no_thumb_err, BaseException)):
        no_thumb_err = ()
    unsupported_thumb_err = getattr(rawpy, "LibRawUnsupportedThumbnailError", ())
    if not (isinstance(unsupported_thumb_err, type) and issubclass(unsupported_thumb_err, BaseException)):
        unsupported_thumb_err = ()
    # rawpy reads the entire stream. Verify and decode the same snapshot even if
    # another program replaces the file between the check and thumbnail extraction.
    try:
        raw_bytes = source.read_bytes()
    except OSError:
        return CameraPreviewResult(None, "unavailable", "decode_failed")
    if expected_photo_id is not None and hashlib.sha256(raw_bytes).hexdigest() != expected_photo_id:
        raise RuntimeError("The source file has changed. Reopen the photo.")
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    try:
        with io.BytesIO(raw_bytes) as stream, rawpy.imread(stream) as raw:
            flip = int(raw.sizes.flip) if orientation_flip is None else int(orientation_flip)
            thumb = raw.extract_thumb()
    except no_thumb_err:
        return CameraPreviewResult(None, "unavailable", "missing_thumbnail")
    except unsupported_thumb_err:
        return CameraPreviewResult(None, "unavailable", "unsupported_thumbnail")
    except (OSError, ValueError, RuntimeError, libraw_error):
        return CameraPreviewResult(None, "unavailable", "decode_failed")
    # rawpy also holds the input buffer. Release both references before expanding JPEG pixels.
    del raw, raw_bytes
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    thumb_fmt = getattr(rawpy, "ThumbFormat", None)
    jpeg_fmt = getattr(thumb_fmt, "JPEG", None)
    bitmap_fmt = getattr(thumb_fmt, "BITMAP", None)
    if thumb.format == jpeg_fmt:
        try:
            with Image.open(io.BytesIO(thumb.data)) as img:
                exif = img.getexif() if hasattr(img, "getexif") else {}
                exif_orient = exif.get(274) if isinstance(exif, dict) or hasattr(exif, "get") else None
                transposed = ImageOps.exif_transpose(img)
                if transposed.width < 16 or transposed.height < 16 or transposed.width * transposed.height > 100_000_000:
                    return CameraPreviewResult(None, "unavailable", "invalid_dimensions")
                arr = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
        except Exception:
            return CameraPreviewResult(None, "unavailable", "jpeg_decode_failed")
        # Apply RAW orientation_flip only if the embedded JPEG lacked EXIF rotation.
        if exif_orient in (None, 1) and _should_apply_libraw_flip(arr, flip, expected_size):
            arr = _apply_libraw_flip(arr, flip)
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        arr.setflags(write=False)
        return CameraPreviewResult(arr, "embedded_jpeg", "")
    if thumb.format == bitmap_fmt:
        try:
            arr = np.asarray(thumb.data, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
                return CameraPreviewResult(None, "unavailable", "invalid_dimensions")
            if _should_apply_libraw_flip(arr, flip, expected_size):
                arr = _apply_libraw_flip(arr, flip)
            arr = np.ascontiguousarray(arr, dtype=np.uint8)
            arr.setflags(write=False)
            return CameraPreviewResult(arr, "embedded_bitmap", "")
        except Exception:
            return CameraPreviewResult(None, "unavailable", "bitmap_decode_failed")
    return CameraPreviewResult(None, "unavailable", "unsupported_thumbnail")


def align_preview_to_composition(
    pixels: np.ndarray,
    composition,
    *,
    source_size: tuple[int, int] | None = None,
    rect: tuple[int, int, int, int] | None = None,
    target_size: tuple[int, int] | None = None,
    distortion: float = 0.0,
) -> np.ndarray:
    """Align a uint8 RGB preview array to the active crop/angle/distortion geometry."""
    from .composition import Composition, sample_composition

    arr = np.asarray(pixels, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or min(arr.shape[:2]) < 1:
        raise ValueError("Preview alignment requires a nonempty H x W x 3 uint8 RGB array.")
    if (
        composition == Composition()
        and not distortion
        and rect is None
        and (target_size is None or target_size == (arr.shape[1], arr.shape[0]))
    ):
        if arr.flags.writeable:
            arr = arr.copy()
            arr.setflags(write=False)
        return arr
    linear = arr.astype(np.float32)
    linear *= np.float32(1.0 / 255.0)
    sampled = sample_composition(
        linear,
        composition,
        source_size=source_size,
        rect=rect,
        target_size=target_size,
        distortion=float(distortion),
    )
    out = np.rint(np.clip(sampled, 0.0, 1.0) * 255.0).astype(np.uint8)
    out = np.ascontiguousarray(out)
    out.setflags(write=False)
    return out


_DEFAULT_DECODE_RAW = decode_raw


def probe_raw_oriented_size(path: str | Path, *, cancel=None) -> tuple[int, int] | None:
    """Read oriented visible (width, height) from RAW headers without decoding pixels.

    Returns None when decode_raw is monkeypatched or headers cannot be read safely.
    """
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    if decode_raw is not _DEFAULT_DECODE_RAW:
        return None
    try:
        source = Path(path).expanduser().resolve(strict=True)
    except OSError:
        return None
    if not is_supported_raw_suffix(source) or not source.is_file():
        return None
    import rawpy

    libraw_error = getattr(rawpy, "LibRawError", ())
    if not (isinstance(libraw_error, type) and issubclass(libraw_error, BaseException)):
        libraw_error = None
    catch_errors: tuple[type[BaseException], ...] = (OSError, ValueError, RuntimeError, AttributeError, TypeError)
    if libraw_error is not None:
        catch_errors = (*catch_errors, libraw_error)
    try:
        with source.open("rb") as stream, rawpy.imread(stream) as raw:
            sizes = raw.sizes
            pixel_aspect = getattr(sizes, "pixel_aspect", 1.0)
            if pixel_aspect is not None and abs(float(pixel_aspect) - 1.0) > 1e-6:
                return None
            width = int(sizes.width)
            height = int(sizes.height)
            flip = int(sizes.flip)
    except catch_errors:
        return None
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    if width < 1 or height < 1:
        return None
    return (height, width) if (flip & 4) else (width, height)


def _validate_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("The image must be a nonempty H x W x 3 RGB array.")
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError("Processing requires floating-point RGB input.")
    return image


def render_srgb(linear_rgb: np.ndarray, exposure_ev: float = 0.0, *,
                highlights: float = 0.0, shadows: float = 0.0, cancel=None,
                scratch: Scratch | None = None, local_fields=None,
                local_warmth: np.ndarray | None = None, base_rendering: str = "legacy_v1",
                out: np.ndarray | None = None) -> np.ndarray:
    """Shared exposure, optional fixed base look and display transfer.

    Exposure is 2**EV in linear light. Optional luminance-weighted zone gains
    follow exposure, before SDR clipping. With Y=max(0, dot(RGB, sRGB weights)),
    gain=2**(shadows*.18**2/(Y**2+.18**2) + highlights*Y**2/(Y**2+.5**2)).
    Amounts are [-1,1]; both zero retain the selected base look. Positive
    lifts, negative darkens. This pointwise mapping preserves RGB ratios before
    clipping and has monotone luminance (minimum log slope > 1-ln(2)). It cannot
    reconstruct information clipped by LibRaw. SDR clips to [0,1], then applies the
    standard piecewise sRGB transfer. Row blocks keep temporary memory bounded.
    The input (including cached read-only arrays) is never modified.
    """
    source = _validate_rgb(linear_rgb)
    if base_rendering not in BASE_RENDERINGS:
        raise ValueError("Unknown base rendering version.")
    ev = float(exposure_ev)
    if not math.isfinite(ev) or not -5 <= ev <= 5:
        raise ValueError("Exposure must be a finite value from -5 to +5 EV.")
    for amount in (highlights, shadows):
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or not -1 <= amount <= 1:
            raise ValueError("Highlights and Shadows must be finite amounts from -1 to +1.")
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != source.shape
        or out.dtype != np.float32
        or not out.flags.writeable
        or (
            np.shares_memory(out, source)
            and (out.dtype != source.dtype or out.ctypes.data != source.ctypes.data or out.strides != source.strides)
        )
    ):
        raise ValueError("Invalid sRGB output buffer.")
    if scratch is None:
        scratch = Scratch()
    result = np.empty(source.shape, dtype=np.float32) if out is None else out
    if local_fields is not None and (len(local_fields)!=3 or any(
            field.shape!=source.shape[:2] or not (np.isfinite(field.min()) and np.isfinite(field.max())) for field in local_fields)):
        raise ValueError("Local tonal fields must match the sample grid.")
    if local_warmth is not None and (local_warmth.shape != source.shape[:2] or not (np.isfinite(local_warmth.min()) and np.isfinite(local_warmth.max()))):
        raise ValueError("Local warmth field must match the sample grid.")
    multiplier = np.float32(2.0 ** ev)
    sh_c = np.float32(shadows) * np.float32(.18**2)
    sh_d = np.float32(.18**2)
    hl_c = np.float32(highlights)
    hl_d = np.float32(.5**2)
    block_rows = max(1, _SRGB_BLOCK_PX // max(1, source.shape[1]))
    uses_planes = (
        local_fields is not None
        or local_warmth is not None
        or bool(highlights)
        or bool(shadows)
        or base_rendering == "natural_v1"
    )
    for start in range(0, source.shape[0], block_rows):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        end = min(source.shape[0], start + block_rows)
        block = source[start:end]
        if not (np.isfinite(block.min()) and np.isfinite(block.max())):
            raise ValueError("The image contains non-finite values.")
        blk_out = result[start:end]
        if uses_planes:
            shape2 = blk_out.shape[:2]
            red = scratch.get("hsl_r", shape2, np.float32)
            green = scratch.get("hsl_g", shape2, np.float32)
            blue = scratch.get("hsl_b", shape2, np.float32)
            channels = (red, green, blue)
            for c, plane in enumerate(channels):
                np.multiply(block[..., c], multiplier, out=plane)
            if local_fields is not None:
                ev_field, hl_field, sh_field = (field[start:end] for field in local_fields)
                w_block = local_warmth[start:end] if local_warmth is not None else None
                has_warmth = w_block is not None and bool(np.any(w_block != 0))
                has_pos_ev = bool(np.any(ev_field > 0))
                if has_warmth or has_pos_ev:
                    lum0 = scratch.get("srgb_lum", shape2, np.float32)
                    tmp = scratch.get("srgb_sq", shape2, np.float32)
                    hl_guard = scratch.get("srgb_sh", shape2, np.float32)
                    np.multiply(np.float32(0.2126), red, out=lum0)
                    np.multiply(np.float32(0.7152), green, out=tmp)
                    lum0 += tmp
                    np.multiply(np.float32(0.0722), blue, out=tmp)
                    lum0 += tmp
                    np.maximum(lum0, np.float32(0.0), out=lum0)
                    # Smooth highlight rolloff prevents blowing out bright sky/specular detail when lifting shadows locally.
                    np.divide(lum0, np.float32(0.65), out=tmp)
                    cub = scratch.get("srgb_cub", shape2, np.float32)
                    np.multiply(tmp, tmp, out=cub)
                    tmp *= cub
                    tmp += np.float32(1.0)
                    np.divide(np.float32(1.0), tmp, out=hl_guard)

                    eff_ev = scratch.get("srgb_eff", shape2, np.float32)
                    pos = scratch.get("srgb_pos", shape2, np.bool_)
                    np.multiply(np.float32(0.65), hl_guard, out=tmp)
                    tmp += np.float32(0.35)
                    tmp *= ev_field
                    np.greater(ev_field, np.float32(0.0), out=pos)
                    np.copyto(eff_ev, ev_field)
                    np.copyto(eff_ev, tmp, where=pos)
                    if has_warmth:
                        eff_w = hl_guard
                        eff_w *= w_block
                        np.multiply(np.float32(0.36), eff_w, out=tmp)
                        tmp += eff_ev
                        np.exp2(tmp, out=tmp)
                        red *= tmp
                        np.multiply(np.float32(0.04), eff_w, out=tmp)
                        tmp += eff_ev
                        np.exp2(tmp, out=tmp)
                        green *= tmp
                        np.multiply(np.float32(0.38), eff_w, out=tmp)
                        np.subtract(eff_ev, tmp, out=tmp)
                        np.exp2(tmp, out=tmp)
                        blue *= tmp
                    else:
                        np.exp2(eff_ev, out=tmp)
                        for plane in channels:
                            plane *= tmp
                else:
                    tmp = scratch.get("srgb_sq", shape2, np.float32)
                    np.exp2(ev_field, out=tmp)
                    for plane in channels:
                        plane *= tmp
            elif local_warmth is not None:
                w_block = local_warmth[start:end]
                if np.any(w_block != 0):
                    lum0 = scratch.get("srgb_lum", shape2, np.float32)
                    tmp = scratch.get("srgb_sq", shape2, np.float32)
                    eff_w = scratch.get("srgb_sh", shape2, np.float32)
                    np.multiply(np.float32(0.2126), red, out=lum0)
                    np.multiply(np.float32(0.7152), green, out=tmp)
                    lum0 += tmp
                    np.multiply(np.float32(0.0722), blue, out=tmp)
                    lum0 += tmp
                    np.maximum(lum0, np.float32(0.0), out=lum0)
                    np.divide(lum0, np.float32(0.65), out=tmp)
                    cub = scratch.get("srgb_cub", shape2, np.float32)
                    np.multiply(tmp, tmp, out=cub)
                    tmp *= cub
                    tmp += np.float32(1.0)
                    np.divide(np.float32(1.0), tmp, out=eff_w)
                    eff_w *= w_block
                    np.multiply(np.float32(0.36), eff_w, out=tmp)
                    np.exp2(tmp, out=tmp)
                    red *= tmp
                    np.multiply(np.float32(0.04), eff_w, out=tmp)
                    np.exp2(tmp, out=tmp)
                    green *= tmp
                    np.multiply(np.float32(-0.38), eff_w, out=tmp)
                    np.exp2(tmp, out=tmp)
                    blue *= tmp
            if highlights or shadows or local_fields is not None:
                luminance = scratch.get("srgb_lum", shape2, np.float32)
                square = scratch.get("srgb_sq", shape2, np.float32)
                shift = scratch.get("srgb_sh", shape2, np.float32)
                np.multiply(red, np.float32(.2126), out=luminance)
                np.multiply(green, np.float32(.7152), out=square)
                luminance += square
                np.multiply(blue, np.float32(.0722), out=square)
                luminance += square
                np.maximum(luminance, 0, out=luminance)
                np.multiply(luminance, luminance, out=square)
                np.add(square, sh_d, out=luminance)
                if local_fields is None:
                    np.divide(sh_c, luminance, out=shift)
                else:
                    np.multiply(sh_field, sh_d, out=shift)
                    np.divide(shift, luminance, out=shift)
                np.add(square, hl_d, out=luminance)
                np.multiply(hl_c if local_fields is None else hl_field, square, out=square)
                np.divide(square, luminance, out=luminance)
                shift += luminance
                np.exp2(shift, out=shift)
                for plane in channels:
                    plane *= shift
            if base_rendering == "natural_v1":
                _apply_base_rendering_planes(red, green, blue, scratch)
            for c, plane in enumerate(channels):
                np.clip(plane, np.float32(0.0), np.float32(1.0), out=blk_out[..., c])
        else:
            np.multiply(block, multiplier, out=blk_out)
            np.clip(blk_out, np.float32(0.0), np.float32(1.0), out=blk_out)
        blk_min = blk_out.min()
        blk_max = blk_out.max()
        if blk_max <= _SRGB_LINEAR_CUTOFF:
            blk_out *= np.float32(12.92)
            np.clip(blk_out, np.float32(0.0), np.float32(1.0), out=blk_out)
        elif blk_min > _SRGB_LINEAR_CUTOFF:
            np.power(blk_out, np.float32(1.0 / 2.4), out=blk_out)
            blk_out *= np.float32(1.055)
            blk_out -= np.float32(0.055)
            np.clip(blk_out, np.float32(0.0), np.float32(1.0), out=blk_out)
        else:
            low = scratch.get("srgb_low", blk_out.shape, np.bool_)
            np.less_equal(blk_out, _SRGB_LINEAR_CUTOFF, out=low)
            buf = scratch.get("comp_s0", blk_out.shape, np.float32)
            np.power(blk_out, np.float32(1.0 / 2.4), out=buf)
            buf *= np.float32(1.055)
            buf -= np.float32(0.055)
            blk_out *= np.float32(12.92)
            np.copyto(buf, blk_out, where=low)
            np.clip(buf, np.float32(0.0), np.float32(1.0), out=blk_out)
    return result


def quantize_srgb(
    srgb_float: np.ndarray,
    *,
    bits: int = 8,
    scratch: Scratch | None = None,
    out: np.ndarray | None = None,
    workers: int | None = None,
) -> np.ndarray:
    """Quantize once at a display/export boundary, rejecting invalid samples."""
    resolved_workers = resolve_strip_workers(workers)
    source = _validate_rgb(srgb_float)
    if bits not in (8, 16):
        raise ValueError("Output precision must be 8 or 16 bits.")
    out_dtype = np.uint8 if bits == 8 else np.uint16
    if out is not None and (
        not isinstance(out, np.ndarray)
        or out.shape != source.shape
        or out.dtype != out_dtype
        or not out.flags.writeable
        or np.shares_memory(out, source)
    ):
        raise ValueError("Invalid quantized sRGB output buffer.")
    result = np.empty(source.shape, dtype=out_dtype) if out is None else out
    work_dtype = np.float64 if source.dtype == np.float64 else np.float32
    lo = work_dtype(0.0)
    hi = work_dtype(1.0)
    maximum = work_dtype((1 << bits) - 1)
    block_rows = max(1, min(128, 32_768 // max(1, source.shape[1])))

    def quantize_range(y0: int, y1: int, sc: Scratch) -> None:
        with sc.stage():
            for start in range(y0, y1, block_rows):
                end = min(y1, start + block_rows)
                block = source[start:end]
                if not (np.isfinite(block.min()) and np.isfinite(block.max())):
                    raise ValueError("The image contains non-finite values.")
                tmp = sc.get("quant_tmp", block.shape, work_dtype)
                np.clip(block, lo, hi, out=tmp)
                tmp *= maximum
                np.rint(tmp, out=tmp)
                np.copyto(result[start:end], tmp, casting="unsafe")

    height, width = source.shape[:2]
    if height * width < 1_000_000 or resolved_workers <= 1 or height <= 1 or in_strip_worker():
        quantize_range(0, height, Scratch() if scratch is None else scratch)
        return result

    band_rows = math.ceil(height / resolved_workers)
    ranges = [(y0, min(height, y0 + band_rows)) for y0 in range(0, height, band_rows)]
    pool = ScratchPool()
    run_strip_tasks(
        ranges,
        lambda span: quantize_range(span[0], span[1], pool.for_thread()),
        workers=len(ranges),
    )
    return result


@lru_cache(maxsize=1)
def srgb_icc_profile() -> bytes:
    """LittleCMS-generated standard sRGB profile for encoded SDR output."""
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


EXPORT_RESIZE_MODES = ("original", "max_long_edge")
EXPORT_SHARPENING_PRESETS = ("none", "screen", "print")
MIN_EXPORT_LONG_EDGE = 64
MAX_EXPORT_LONG_EDGE = 32768
DEFAULT_EXPORT_LONG_EDGE = 2048
DEFAULT_JPEG_QUALITY = 95
_OUT_SHARP_HALO_PX = 4


def _validate_positive_size(size: Any, label: str) -> tuple[int, int]:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"{label} must be a (width, height) pair.")
    width, height = size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < 1
        or height < 1
    ):
        raise ValueError(f"{label} dimensions must be positive integers.")
    return width, height


@dataclass(frozen=True)
class ExportOptions:
    """Non-destructive export sizing, JPEG compression, and output sharpening options."""

    resize_mode: Literal["original", "max_long_edge"] = "original"
    max_long_edge: int = DEFAULT_EXPORT_LONG_EDGE
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    output_sharpening: Literal["none", "screen", "print"] = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.resize_mode, str) or self.resize_mode not in EXPORT_RESIZE_MODES:
            raise ValueError("Export resize mode must be 'original' or 'max_long_edge'.")
        if (
            isinstance(self.max_long_edge, bool)
            or not isinstance(self.max_long_edge, int)
            or not MIN_EXPORT_LONG_EDGE <= self.max_long_edge <= MAX_EXPORT_LONG_EDGE
        ):
            raise ValueError(
                f"Export long edge must be an integer from {MIN_EXPORT_LONG_EDGE} to {MAX_EXPORT_LONG_EDGE}."
            )
        if (
            isinstance(self.jpeg_quality, bool)
            or not isinstance(self.jpeg_quality, int)
            or not 1 <= self.jpeg_quality <= 100
        ):
            raise ValueError("JPEG quality must be from 1 to 100.")
        if not isinstance(self.output_sharpening, str) or self.output_sharpening not in EXPORT_SHARPENING_PRESETS:
            raise ValueError("Output sharpening preset must be 'none', 'screen', or 'print'.")

    @property
    def is_default_processing(self) -> bool:
        """True when pixel processing is an exact identity no-op."""
        return self.resize_mode == "original" and self.output_sharpening == "none"


def export_target_size(source_size: tuple[int, int], options: ExportOptions = ExportOptions()) -> tuple[int, int]:
    """Compute final export (width, height) without ever upscaling past native resolution."""
    width, height = _validate_positive_size(source_size, "Source image size")
    if not isinstance(options, ExportOptions):
        raise ValueError("Export options must be an ExportOptions instance.")
    long_edge = max(width, height)
    if options.resize_mode == "original" or long_edge <= options.max_long_edge:
        return width, height
    scale = options.max_long_edge / long_edge
    if width >= height:
        return options.max_long_edge, max(1, round(height * scale))
    return max(1, round(width * scale)), options.max_long_edge


def resize_srgb_export(
    srgb_float: np.ndarray,
    target_size: tuple[int, int],
    *,
    workers: int | None = None,
) -> np.ndarray:
    """High-quality per-channel float32 Lanczos resize clipped cleanly to encoded [0, 1] sRGB."""
    from PIL import Image

    resolved_workers = resolve_strip_workers(workers)
    source = _validate_rgb(srgb_float)
    target_w, target_h = _validate_positive_size(target_size, "Target export size")
    if not (np.isfinite(source.min()) and np.isfinite(source.max())):
        raise ValueError("The image contains non-finite values.")
    src_h, src_w = source.shape[:2]
    if (src_w, src_h) == (target_w, target_h):
        return source
    out = np.empty((target_h, target_w, 3), dtype=np.float32)

    def resize_channel(channel: int, plane: np.ndarray) -> None:
        np.clip(source[:, :, channel], np.float32(0.0), np.float32(1.0), out=plane)
        resized = np.asarray(Image.fromarray(plane).resize((target_w, target_h), Image.Resampling.LANCZOS))
        np.clip(resized, np.float32(0.0), np.float32(1.0), out=out[:, :, channel])

    if src_h * src_w < 500_000 or resolved_workers <= 1 or in_strip_worker():
        plane = np.empty((src_h, src_w), dtype=np.float32)
        for channel in range(3):
            resize_channel(channel, plane)
        return out

    pool = ScratchPool()
    run_strip_tasks(
        range(3),
        lambda ch: resize_channel(ch, pool.for_thread().get("rs_plane", (src_h, src_w), np.float32)),
        workers=min(3, resolved_workers),
    )
    return out


def _output_sharpen_patch(
    patch: np.ndarray,
    preset: str,
    *,
    scratch: Scratch,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply luminance-only halo-limited output sharpening on one encoded sRGB strip."""
    from .detail import _sep_conv_3, _sep_conv_5

    hh, ww = patch.shape[:2]
    shape = (hh, ww)
    patch_f = patch if patch.dtype == np.float32 else patch.astype(np.float32, copy=False)
    buf = scratch.get("os_buf", (hh, ww, 3), np.float32)
    y = scratch.get("os_y", shape, np.float32)
    tmp = scratch.get("os_tmp", shape, np.float32)
    np.clip(patch_f, np.float32(0.0), np.float32(1.0), out=buf)
    np.multiply(buf[..., 0], np.float32(0.2126), out=y)
    np.multiply(buf[..., 1], np.float32(0.7152), out=tmp)
    y += tmp
    np.multiply(buf[..., 2], np.float32(0.0722), out=tmp)
    y += tmp

    b3 = scratch.get("os_b3", shape, np.float32)
    b5 = scratch.get("os_b5", shape, np.float32)
    _sep_conv_3(y, scratch=scratch, out=b3)
    _sep_conv_5(b3, scratch=scratch, out=b5)

    if preset == "screen":
        w_fine, w_med, core_t, lim_pos, lim_neg, amount = 0.80, 0.20, 0.0040, 0.12, 0.15, 0.85
    else:
        w_fine, w_med, core_t, lim_pos, lim_neg, amount = 0.55, 0.45, 0.0035, 0.15, 0.19, 1.45

    high = scratch.get("os_hi", shape, np.float32)
    np.subtract(y, b3, out=high)
    high *= np.float32(w_fine)
    np.subtract(b3, b5, out=tmp)
    tmp *= np.float32(w_med)
    high += tmp

    high_sq = b5
    np.multiply(high, high, out=high_sq)
    np.add(high_sq, np.float32(core_t * core_t), out=tmp)
    tmp += np.float32(1e-12)
    np.multiply(high, high_sq, out=high)
    high /= tmp

    lim = b3
    np.copyto(lim, np.where(high >= np.float32(0.0), np.float32(lim_pos), np.float32(lim_neg)))
    np.abs(high, out=tmp)
    tmp /= lim
    tmp += np.float32(1.0)
    high /= tmp

    end_guard = lim
    np.multiply(np.float32(4.2), y, out=end_guard)
    np.subtract(np.float32(1.0), y, out=tmp)
    end_guard *= tmp
    end_guard += np.float32(0.25)
    np.clip(end_guard, np.float32(0.25), np.float32(1.0), out=end_guard)

    delta = high
    delta *= np.float32(amount)
    delta *= end_guard

    result = np.empty((hh, ww, 3), dtype=np.float32) if out is None else out
    for channel in range(3):
        np.add(buf[..., channel], delta, out=result[..., channel])
        np.clip(result[..., channel], np.float32(0.0), np.float32(1.0), out=result[..., channel])
    return result


def apply_output_sharpening(
    srgb_float: np.ndarray,
    preset: str,
    *,
    scratch: Scratch | None = None,
    in_place: bool = False,
    workers: int | None = None,
) -> np.ndarray:
    """Apply bounded 256-row luminance output sharpening ('none' | 'screen' | 'print')."""
    resolved_workers = resolve_strip_workers(workers)
    source = _validate_rgb(srgb_float)
    if not isinstance(preset, str) or preset not in EXPORT_SHARPENING_PRESETS:
        raise ValueError("Output sharpening preset must be 'none', 'screen', or 'print'.")
    if preset == "none":
        return source
    if not (np.isfinite(source.min()) and np.isfinite(source.max())):
        raise ValueError("The image contains non-finite values.")
    if in_place and (not source.flags.writeable or source.dtype != np.float32):
        raise ValueError("In-place output sharpening requires a writable float32 RGB array.")
    sc = Scratch() if scratch is None else scratch
    height = source.shape[0]
    if height <= 256 + 2 * _OUT_SHARP_HALO_PX:
        return _output_sharpen_patch(source, preset, scratch=sc, out=source if in_place else None)
    if in_place:
        width = source.shape[1]
        prev_tail: np.ndarray | None = None
        for top in range(0, height, 256):
            bottom = min(height, top + 256)
            pad_top = max(0, top - _OUT_SHARP_HALO_PX)
            pad_bottom = min(height, bottom + _OUT_SHARP_HALO_PX)
            next_tail = source[bottom - _OUT_SHARP_HALO_PX : bottom].copy() if bottom < height else None
            if prev_tail is None:
                patch_in = source[pad_top:pad_bottom]
            else:
                lead = top - pad_top
                patch_in = sc.get("os_in", (pad_bottom - pad_top, width, 3), np.float32)
                patch_in[:lead] = prev_tail[-lead:]
                patch_in[lead:] = source[top:pad_bottom]
            filtered = _output_sharpen_patch(
                patch_in, preset, scratch=sc, out=sc.get("os_out", patch_in.shape, np.float32)
            )
            source[top:bottom] = filtered[top - pad_top : top - pad_top + (bottom - top)]
            prev_tail = next_tail
        return source
    out = np.empty(source.shape, dtype=np.float32)
    offsets = list(range(0, height, 256))
    if height * source.shape[1] < 500_000 or resolved_workers <= 1 or len(offsets) <= 1 or in_strip_worker():
        for top in offsets:
            bottom = min(height, top + 256)
            pad_top = max(0, top - _OUT_SHARP_HALO_PX)
            pad_bottom = min(height, bottom + _OUT_SHARP_HALO_PX)
            patch_in = source[pad_top:pad_bottom]
            filtered = _output_sharpen_patch(
                patch_in, preset, scratch=sc, out=sc.get("os_out", patch_in.shape, np.float32)
            )
            out[top:bottom] = filtered[top - pad_top : top - pad_top + (bottom - top)]
        return out

    pool = ScratchPool()

    def worker_strip(top: int) -> None:
        sc_t = pool.for_thread()
        bottom = min(height, top + 256)
        pad_top = max(0, top - _OUT_SHARP_HALO_PX)
        pad_bottom = min(height, bottom + _OUT_SHARP_HALO_PX)
        patch_in = source[pad_top:pad_bottom]
        filtered = _output_sharpen_patch(
            patch_in, preset, scratch=sc_t, out=sc_t.get("os_out", patch_in.shape, np.float32)
        )
        out[top:bottom] = filtered[top - pad_top : top - pad_top + (bottom - top)]

    run_strip_tasks(offsets, worker_strip, workers=resolved_workers)
    return out


def prepare_export_pixels(
    srgb_float: np.ndarray,
    options: ExportOptions = ExportOptions(),
    *,
    scratch: Scratch | None = None,
) -> np.ndarray:
    """Apply optional export resize and output sharpening; identity options return srgb_float directly."""
    source = _validate_rgb(srgb_float)
    if not isinstance(options, ExportOptions):
        raise ValueError("Export options must be an ExportOptions instance.")
    if options.is_default_processing:
        return source
    if not (np.isfinite(source.min()) and np.isfinite(source.max())):
        raise ValueError("The image contains non-finite values.")
    sc = Scratch() if scratch is None else scratch
    target = export_target_size((source.shape[1], source.shape[0]), options)
    work = resize_srgb_export(source, target)
    if options.output_sharpening != "none":
        work = apply_output_sharpening(work, options.output_sharpening, scratch=sc, in_place=(work is not source))
    return work


def export_image(
    path: str | Path,
    srgb_float: np.ndarray,
    *,
    source_path: str | Path | None = None,
    jpeg_quality: int | None = None,
    options: ExportOptions | None = None,
) -> Path:
    """Export already rendered latest-state pixels, with ICC and no source EXIF.

    The caller must render a captured current state at full resolution. This
    function never substitutes cached preview pixels or loads another state.
    TIFF uses uint16 RGB and the same encoded sRGB transfer as JPEG.
    """
    from PIL import Image
    import tifffile

    forbidden = () if source_path is None else (source_path,)
    destination = validate_destination(path, forbidden_paths=forbidden)
    suffix = destination.suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".tif", ".tiff"):
        raise ValueError("Supported export extensions are .jpg, .jpeg, .tif, and .tiff.")
    if options is not None:
        if not isinstance(options, ExportOptions):
            raise ValueError("Export options must be an ExportOptions instance.")
        if jpeg_quality is not None:
            if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int) or not 1 <= jpeg_quality <= 100:
                raise ValueError("JPEG quality must be from 1 to 100.")
            if jpeg_quality != options.jpeg_quality:
                raise ValueError("Pass either options or jpeg_quality, not conflicting values.")
        resolved = options
    else:
        quality = DEFAULT_JPEG_QUALITY if jpeg_quality is None else jpeg_quality
        resolved = ExportOptions(jpeg_quality=quality)
    sc = Scratch()
    processed = prepare_export_pixels(srgb_float, resolved, scratch=sc)
    pixels = quantize_srgb(processed, bits=8 if suffix in (".jpg", ".jpeg") else 16, scratch=sc)
    profile = srgb_icc_profile()

    def write(temporary: Path) -> None:
        if suffix in (".jpg", ".jpeg"):
            Image.fromarray(pixels).save(
                temporary, format="JPEG", quality=resolved.jpeg_quality, subsampling=0,
                icc_profile=profile,
            )
        else:
            tifffile.imwrite(
                temporary, pixels, photometric="rgb", metadata=None,
                compression=None, iccprofile=profile,
                software=f"PhotoCoach {PIPELINE_VERSION}",
            )

    return atomic_write(destination, write, forbidden_paths=forbidden)


class DecodedCache:
    """Small worker-owned LRU. Exposure never changes the decode cache key.

    A WB, resolution, source stat, or pipeline change invalidates the key.
    WB changes currently redo unpack + LibRaw processing (on release, not each
    slider movement). Keeping an unpacked LibRaw object is a later optimization
    requiring memory/performance measurements on the user's real ARW.
    """

    def __init__(self, max_entries: int = 2, *, max_bytes: int = 512 * 1024 * 1024) -> None:
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_entries < 1
            or max_bytes < 1
        ):
            raise ValueError("The cache must allow at least one entry.")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.decode_count = 0
        self.hits = 0
        self.eviction_count = 0
        self.high_water_bytes = 0
        self.full_identity: tuple[str, RawOptions] | None = None
        self._entries: OrderedDict[tuple[Any, ...], DecodedPhoto] = OrderedDict()
        self._lock = threading.RLock()

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return sum(photo.linear_rgb.nbytes for photo in self._entries.values())

    def _drop_oldest(self) -> None:
        _, photo = self._entries.popitem(last=False)
        self.eviction_count += 1
        if not photo.half_size:
            self.full_identity = None

    def trim_to(self, max_bytes: int) -> None:
        """Release LRU decodes to make room for worker-owned derived pixels."""
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("The cache byte limit cannot be negative.")
        with self._lock:
            while self._entries and self.retained_bytes > max_bytes:
                self._drop_oldest()

    def peek_loaded(self, photo_id: str, options: RawOptions | None = None) -> DecodedPhoto | None:
        """Return an already-decoded entry for photo_id without disk I/O (prefers half_size=True)."""
        if not isinstance(photo_id, str) or not photo_id:
            return None
        with self._lock:
            fallback = None
            for photo in reversed(self._entries.values()):
                if photo.metadata.get("sha256") == photo_id and (options is None or photo.options == options):
                    if photo.half_size:
                        return photo
                    fallback = photo
            return fallback

    def get(self, path: str | Path, options: RawOptions = RawOptions(), *, half_size: bool = True,
            expected_bytes: int = 0, before_decode=None, cancel=None) -> DecodedPhoto:
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise ValueError("Expected decode bytes must be a non-negative integer.")
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        source = Path(path).expanduser().resolve(strict=True)
        fp = _fingerprint(source)
        half_flag = bool(half_size)
        key = (source, fp, options, half_flag, PIPELINE_VERSION)
        # Serialize raw operations for this cache; call only from a worker.
        with self._lock:
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            if key in self._entries:
                self.hits += 1
                self._entries.move_to_end(key)
                return self._entries[key]
            if expected_bytes > self.max_bytes:
                raise MemoryError("Full detail exceeds the linear cache budget. Quick preview remains available.")
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            # Infer trim_expected from a cached same-(source, fp, half_size) entry for pre-decode trimming only.
            trim_expected = expected_bytes
            if trim_expected == 0:
                for entry_key, entry_photo in reversed(self._entries.items()):
                    if (
                        entry_key[0] == source
                        and entry_key[1] == fp
                        and entry_key[3] == half_flag
                        and entry_key[4] == PIPELINE_VERSION
                    ):
                        trim_expected = entry_photo.linear_rgb.nbytes
                        break
            # Let the serial worker release derived arrays before a new RAW
            # allocation. The callback must not call back into this cache.
            if before_decode is not None:
                before_decode()
            if not half_flag:
                # Release a previous full reconstruction before allocating another.
                for old_key in list(self._entries):
                    if not self._entries[old_key].half_size:
                        del self._entries[old_key]
                        self.eviction_count += 1
                        self.full_identity = None
            while self._entries and self.retained_bytes + trim_expected > self.max_bytes:
                self._drop_oldest()
            if cancel is not None and decode_raw is _DEFAULT_DECODE_RAW:
                decoded = decode_raw(source, options, half_size=half_flag, cancel=cancel)
            else:
                decoded = decode_raw(source, options, half_size=half_flag)
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            self.decode_count += 1
            if decoded.linear_rgb.nbytes > self.max_bytes:
                raise MemoryError("Decoded image exceeds the linear cache budget.")
            while self._entries and (len(self._entries) >= self.max_entries or
                    self.retained_bytes + decoded.linear_rgb.nbytes > self.max_bytes):
                self._drop_oldest()
            self._entries[key] = decoded
            if not half_flag:
                self.full_identity = (decoded.metadata["sha256"], options)
            self.high_water_bytes = max(self.high_water_bytes, self.retained_bytes)
            return decoded

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.full_identity = None
