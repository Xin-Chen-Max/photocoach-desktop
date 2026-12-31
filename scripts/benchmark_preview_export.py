"""Offline preview-vs-export RAW pixel benchmark foundation (no GUI required).

Compares PhotoCoach's settled full-quality preview (`PreviewEngine.detail` for
native `step=1` ROIs and full-frame `step>1` Fit views) against an independent
full-resolution export (`decode_raw` -> `render_photo` -> `export_image` 16-bit
sRGB TIFF, matching `MainWindow.choose_export`), decoded separately via
`tifffile.TiffFile`. Contract checks fail closed; raw file hashes are tracked
separately from pixel hashes and LittleCMS ICC header timestamps (bytes 24:36).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import struct
import time
from typing import Any

import numpy as np
from PIL import Image, ImageCms, ImageDraw
import tifffile

from photocoach import __version__
from photocoach.adjustments import render_photo
from photocoach.app import PreviewEngine
from photocoach.color_grading import ColorGrading, ColorWheel
from photocoach.color_mixer import ColorMixer
from photocoach.composition import Composition, output_size
from photocoach.detail import DetailControls
from photocoach.gradients import LinearGradient, RadialGradient
from photocoach.imaging import (
    ExportOptions, PIPELINE_VERSION, RawOptions, decode_raw,
    dependency_versions, export_image, srgb_icc_profile,
)
from photocoach.lens import LensCorrections
from photocoach.models import ProbeState
from photocoach.preview import DetailRequest, oriented_size
from photocoach.project import SCHEMA_VERSION
from photocoach.safe_io import sha256_file
from photocoach.state import EDIT_PIPELINE_VERSION, EditValues

ICC_DATETIME_SLICE = slice(24, 36)
EXPECTED_COLOR_SPACE = "sRGB"
EXPECTED_TRANSFER = "sRGB"
EXPECTED_ORIENTATION = 1
REF_METHOD_EXACT = "exact_roi_u16_to_f32_to_u8"
REF_METHOD_BOX = "whole_roi_pillow_box_float32_encoded_srgb"


@dataclass(frozen=True)
class BenchmarkStateSpec:
    name: str
    description: str
    edit_values: EditValues


def build_state_specs() -> dict[str, BenchmarkStateSpec]:
    specs = (
        BenchmarkStateSpec(
            "neutral_natural_v1",
            "Default camera WB and natural_v1 base rendering with neutral edits.",
            EditValues(base_rendering="natural_v1"),
        ),
        BenchmarkStateSpec(
            "nontrivial_full_stack",
            "Custom WB, tonal/color/curve/grading/mixer, detail, lens vig/CA, edge_aware + linear masks.",
            EditValues(
                raw_options=RawOptions(wb_mode="custom", wb_gains=(1.06, 1.0, 0.94)),
                base_rendering="natural_v1", exposure_ev=0.35, highlights=-0.35, shadows=0.40,
                whites=-0.08, blacks=-0.05, contrast=0.15, saturation=1.12, vibrance=0.18,
                color_mixer=ColorMixer().with_value(2, 2, 12.0).with_value(5, 1, -10.0),
                color_grading=ColorGrading(
                    shadows=ColorWheel(215.0, 0.15, -0.04),
                    highlights=ColorWheel(38.0, 0.12, 0.03), blend=0.55, balance=0.10,
                ),
                rgb_curve=((0.0, 0.0), (0.25, 0.22), (0.75, 0.80), (1.0, 1.0)),
                detail=DetailControls(sharpening=35.0, masking=25.0, luminance_nr=20.0, chroma_nr=15.0),
                lens_corrections=LensCorrections(distortion=0.0, vignetting_ev=-0.35, ca_red=25.0, ca_blue=-20.0),
                local_gradients=(
                    RadialGradient("r_edge", "Edge radial", (0.25, 0.25), (0.70, 0.72),
                                   exposure_ev=0.20, shadows=0.15, luma_min=0.05, luma_max=0.80,
                                   luma_feather=0.15, edge_aware=True, feather=0.60, angle=15.0),
                    LinearGradient("l_sky", "Linear top", (0.50, 0.02), (0.50, 0.42),
                                   exposure_ev=-0.18, highlights=-0.20),
                ),
            ),
        ),
        BenchmarkStateSpec(
            "nontrivial_geom_detail",
            "Crop + straighten angle + lens distortion/vig/CA + detail + edge_aware radial mask.",
            EditValues(
                base_rendering="natural_v1", exposure_ev=-0.20, highlights=-0.25, shadows=0.25,
                composition=Composition(crop=(0.08, 0.10, 0.88, 0.90), angle=3.5),
                lens_corrections=LensCorrections(distortion=18.0, vignetting_ev=-0.25, ca_red=-15.0, ca_blue=20.0),
                detail=DetailControls(sharpening=40.0, masking=20.0, luminance_nr=15.0, chroma_nr=15.0),
                local_gradients=(
                    RadialGradient("r_geom", "Geom edge radial", (0.20, 0.22), (0.75, 0.78),
                                   exposure_ev=0.22, luma_max=0.75, edge_aware=True, feather=0.55),
                ),
            ),
        ),
    )
    return {s.name: s for s in specs}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _export_options_dict(opts: ExportOptions) -> dict[str, Any]:
    return {
        "resize_mode": opts.resize_mode, "max_long_edge": int(opts.max_long_edge),
        "jpeg_quality": int(opts.jpeg_quality), "output_sharpening": opts.output_sharpening,
    }


def _mask_icc_datetime(raw: bytes) -> bytes:
    return raw[: ICC_DATETIME_SLICE.start] + (b"\x00" * 12) + raw[ICC_DATETIME_SLICE.stop :]


@lru_cache(maxsize=1)
def _expected_srgb_icc_signature() -> tuple[int, str]:
    ref = bytes(srgb_icc_profile())
    return len(ref), sha256_bytes(_mask_icc_datetime(ref))


def expected_reference_method(step: int) -> str:
    return REF_METHOD_EXACT if step == 1 else REF_METHOD_BOX


def state_fingerprint(spec: BenchmarkStateSpec, source_sha256: str) -> str:
    payload = {
        "source_sha256": source_sha256.upper(), "state_name": spec.name,
        "edit_values": spec.edit_values.to_dict(),
        "schema_version": SCHEMA_VERSION, "pipeline_version": PIPELINE_VERSION,
        "edit_pipeline_version": EDIT_PIPELINE_VERSION,
    }
    return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _state_to_probe_state(path: Path, source_sha256: str, spec: BenchmarkStateSpec) -> ProbeState:
    ev = spec.edit_values
    return ProbeState(
        photo_id=source_sha256.lower(), source_path=path, session_id="r27-offline-benchmark",
        revision=1, raw_options=ev.raw_options, exposure_ev=ev.exposure_ev,
        contrast=ev.contrast, saturation=ev.saturation, rgb_curve=ev.rgb_curve,
        highlights=ev.highlights, shadows=ev.shadows, composition=ev.composition,
        color_mixer=ev.color_mixer, whites=ev.whites, blacks=ev.blacks, vibrance=ev.vibrance,
        local_gradients=ev.local_gradients, lens_corrections=ev.lens_corrections,
        detail=ev.detail, base_rendering=ev.base_rendering,
        color_grading=ev.color_grading, spots=ev.spots,
    )


def _icc_info(icc_bytes: bytes) -> dict[str, Any]:
    if not isinstance(icc_bytes, (bytes, bytearray)) or len(icc_bytes) < 128:
        raise ValueError("Embedded ICC profile is missing or truncated.")
    raw = bytes(icc_bytes)
    if struct.unpack(">I", raw[0:4])[0] != len(raw):
        raise ValueError("ICC declared size disagrees with actual byte length.")
    if raw[16:20].decode("ascii", errors="replace").strip() != "RGB":
        raise ValueError("Expected RGB ICC color space.")
    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(raw))
        desc = ImageCms.getProfileDescription(profile).strip()
        xcolor = str(profile.profile.xcolor_space).strip()
    except Exception as exc:
        raise ValueError(f"Embedded ICC profile failed ImageCms parsing: {exc}") from exc
    if xcolor != "RGB" or "srgb" not in desc.lower():
        raise ValueError(f"Expected RGB sRGB ICC profile, got {xcolor!r} / {desc!r}.")
    exp_len, exp_masked_sha = _expected_srgb_icc_signature()
    masked_sha = sha256_bytes(_mask_icc_datetime(raw))
    if len(raw) != exp_len or masked_sha != exp_masked_sha:
        raise ValueError(
            "Embedded ICC profile bytes outside creation datetime (24:36) do not match reference sRGB profile."
        )
    return {
        "icc_size_bytes": len(raw), "icc_sha256": sha256_bytes(raw),
        "icc_sha256_excluding_datetime_24_36": masked_sha,
        "icc_datetime_bytes_24_36_hex": raw[ICC_DATETIME_SLICE].hex().upper(),
        "icc_datetime_utc_tuple": list(struct.unpack(">6H", raw[ICC_DATETIME_SLICE])),
        "icc_description": desc, "icc_color_space": xcolor,
        "icc_version_hex": raw[8:12].hex().upper(),
    }


def decode_and_verify_export_tiff(
    path: Path, *, expected_size: tuple[int, int] | None = None,
    require_photocoach_software: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Independently decode exported 16-bit sRGB TIFF and enforce contract tags."""
    if not path.is_file():
        raise ValueError(f"Export TIFF missing: {path}")
    file_sha = sha256_file(path).upper()
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) != 1:
            raise ValueError(f"Expected single-page TIFF, got {len(tif.pages)}.")
        page = tif.pages[0]
        tags = page.tags
        if page.photometric != tifffile.PHOTOMETRIC.RGB:
            raise ValueError(f"Expected PHOTOMETRIC.RGB, got {page.photometric!r}.")
        if page.compression != tifffile.COMPRESSION.NONE:
            raise ValueError(f"Expected uncompressed TIFF, got {page.compression!r}.")
        if "Orientation" in tags and int(tags["Orientation"].value) != EXPECTED_ORIENTATION:
            raise ValueError(f"Unexpected TIFF Orientation tag: {tags['Orientation'].value!r}.")
        for bad in ("ExifTag", "GPSTag"):
            if bad in tags:
                raise ValueError(f"Forbidden metadata tag present in export TIFF: {bad}")
        software = str(tags["Software"].value) if "Software" in tags else ""
        if require_photocoach_software and not software.startswith("PhotoCoach "):
            raise ValueError(f"Unexpected TIFF Software tag: {software!r}")
        if "InterColorProfile" not in tags:
            raise ValueError("Missing embedded ICC profile (TIFF tag 34675).")
        icc_meta = _icc_info(bytes(tags["InterColorProfile"].value))
        tag_names = sorted(t.name for t in tags.values())
        pixels = page.asarray()
    if pixels.dtype != np.uint16 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Expected H x W x 3 uint16 TIFF pixels, got {pixels.shape} {pixels.dtype}.")
    if expected_size is not None and (pixels.shape[1], pixels.shape[0]) != tuple(expected_size):
        raise ValueError(f"Export TIFF dimensions {(pixels.shape[1], pixels.shape[0])} != {expected_size}.")
    pixels = np.ascontiguousarray(pixels)
    meta = {
        "tiff_path": str(path), "tiff_file_size_bytes": path.stat().st_size,
        "tiff_file_sha256": file_sha, "decoded_pixel_sha256": sha256_bytes(pixels.tobytes()),
        "width": int(pixels.shape[1]), "height": int(pixels.shape[0]),
        "bit_depth": 16, "dtype": str(pixels.dtype), "photometric": "RGB",
        "compression": "NONE", "color_space": EXPECTED_COLOR_SPACE,
        "transfer": EXPECTED_TRANSFER, "orientation": EXPECTED_ORIENTATION,
        "software": software, "tags_present": tag_names, **icc_meta,
    }
    return pixels, meta


def _check_rect_and_step(
    rect: tuple[int, int, int, int], step: int, full_size: tuple[int, int], out_size: tuple[int, int],
) -> None:
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError(f"Invalid step: {step!r}")
    l, t, r, b = rect
    fw, fh = full_size
    if not (0 <= l < r <= fw and 0 <= t < b <= fh):
        raise ValueError(f"Rect {rect} out of bounds for full_size {full_size}.")
    exp_out = (math.ceil((r - l) / step), math.ceil((b - t) / step))
    if tuple(out_size) != exp_out:
        raise ValueError(f"output_size {out_size} != expected {exp_out} for rect {rect}, step {step}.")


def validate_comparison_inputs(
    preview_u8: np.ndarray, preview_meta: dict[str, Any],
    ref_array: np.ndarray, ref_meta: dict[str, Any], *,
    expected_state_id: str, expected_source_sha256: str,
    expected_rect: tuple[int, int, int, int], expected_step: int,
    expected_full_size: tuple[int, int], expected_output_size: tuple[int, int],
) -> None:
    """Fail closed if any array dtype, shape, geometry, method, or metadata disagrees."""
    _check_rect_and_step(expected_rect, expected_step, expected_full_size, expected_output_size)
    exp_shape = (expected_output_size[1], expected_output_size[0], 3)
    if not isinstance(preview_u8, np.ndarray) or preview_u8.dtype != np.uint8 or preview_u8.shape != exp_shape:
        raise ValueError(f"Preview must be uint8 {exp_shape}, got {type(preview_u8).__name__} {getattr(preview_u8, 'shape', None)} {getattr(preview_u8, 'dtype', None)}.")
    if not isinstance(ref_array, np.ndarray) or ref_array.dtype not in (np.uint8, np.float32) or ref_array.shape != exp_shape:
        raise ValueError(f"Reference must be uint8/float32 {exp_shape}.")
    if ref_array.dtype == np.float32 and not np.all(np.isfinite(ref_array)):
        raise ValueError("Reference float32 array contains non-finite values.")
    checks = {
        "state_id": expected_state_id,
        "rect": tuple(expected_rect), "step": expected_step,
        "full_size": tuple(expected_full_size), "output_size": tuple(expected_output_size),
        "color_space": EXPECTED_COLOR_SPACE, "transfer": EXPECTED_TRANSFER,
        "orientation": EXPECTED_ORIENTATION,
    }
    for label, meta in (("preview", preview_meta), ("reference", ref_meta)):
        if str(meta.get("source_sha256", "")).upper() != expected_source_sha256.upper():
            raise ValueError(f"{label} source_sha256 mismatch.")
        for key, exp in checks.items():
            val = tuple(meta[key]) if isinstance(exp, tuple) and key in meta else meta.get(key)
            if val != exp:
                raise ValueError(f"{label} {key} mismatch: {val!r} != {exp!r}.")
    exp_method = expected_reference_method(expected_step)
    if ref_meta.get("resampling_method") != exp_method:
        raise ValueError(f"reference resampling_method mismatch: {ref_meta.get('resampling_method')!r} != {exp_method!r}.")


def derive_matched_reference(
    tiff_u16: np.ndarray, rect: tuple[int, int, int, int], step: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Derive matched float32 and uint8 encoded-sRGB reference from decoded uint16 TIFF."""
    if tiff_u16.dtype != np.uint16 or tiff_u16.ndim != 3 or tiff_u16.shape[2] != 3:
        raise ValueError("TIFF input must be H x W x 3 uint16.")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError(f"Invalid step: {step!r}")
    l, t, r, b = rect
    fh, fw = tiff_u16.shape[:2]
    if not (0 <= l < r <= fw and 0 <= t < b <= fh):
        raise ValueError(f"Rect {rect} out of TIFF bounds {(fw, fh)}.")
    crop_f32 = tiff_u16[t:b, l:r].astype(np.float32) * np.float32(1.0 / 65535.0)
    if step == 1:
        ref_f32 = np.ascontiguousarray(crop_f32, dtype=np.float32)
    else:
        ow, oh = math.ceil((r - l) / step), math.ceil((b - t) / step)
        ref_f32 = np.ascontiguousarray(np.stack([
            np.asarray(Image.fromarray(crop_f32[:, :, ch]).resize((ow, oh), Image.Resampling.BOX))
            for ch in range(3)
        ], axis=2).astype(np.float32, copy=False))
    ref_u8 = np.rint(np.clip(ref_f32, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
    return ref_u8, ref_f32, expected_reference_method(step)


def _clip_masks(arr: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "black_all_ch": np.all(arr == 0, axis=2),
        "black_any_ch": np.any(arr == 0, axis=2),
        "white_all_ch": np.all(arr == 255, axis=2),
        "white_any_ch": np.any(arr == 255, axis=2),
    }


def _mask_entry(mask: np.ndarray, denom: int) -> dict[str, Any]:
    cnt = int(np.count_nonzero(mask))
    return {"count": cnt, "denominator": denom, "fraction": float(cnt / denom)}


def compute_pixel_metrics(
    actual_u8: np.ndarray, ref_u8: np.ndarray, *,
    ref_f32: np.ndarray | None = None, thresholds: tuple[int, ...] = (0, 1, 2),
) -> tuple[dict[str, Any], list[int]]:
    """Compute exact uint8 and optional float32-residual comparison metrics and per-row max."""
    if actual_u8.dtype != np.uint8 or ref_u8.dtype != np.uint8:
        raise ValueError("compute_pixel_metrics requires uint8 arrays.")
    if actual_u8.ndim != 3 or actual_u8.shape[2] != 3 or actual_u8.shape != ref_u8.shape or min(actual_u8.shape[:2]) < 1:
        raise ValueError(f"Mismatched or invalid shapes: {actual_u8.shape} vs {ref_u8.shape}.")
    if ref_f32 is not None and (ref_f32.dtype != np.float32 or ref_f32.shape != actual_u8.shape or not np.all(np.isfinite(ref_f32))):
        raise ValueError("ref_f32 must be finite float32 matching actual_u8 shape.")
    h, w, c = actual_u8.shape
    px_n, ch_n = int(h * w), int(h * w * c)
    diff = np.abs(actual_u8.astype(np.int16) - ref_u8.astype(np.int16))
    flat, px_max = diff.reshape(-1), diff.max(axis=2).reshape(-1)
    per_row = [int(x) for x in diff.max(axis=(1, 2))]
    act_m, ref_m = _clip_masks(actual_u8), _clip_masks(ref_u8)
    metrics: dict[str, Any] = {
        "shape": [int(h), int(w), int(c)], "pixel_count": px_n, "channel_sample_count": ch_n,
        "units": "u8_lsb (0..255 encoded sRGB)",
        "max_abs_diff_u8": int(flat.max()),
        "mean_abs_diff_u8": float(flat.mean(dtype=np.float64)),
        "rmse_u8": float(math.sqrt(float(np.mean(flat.astype(np.float64) ** 2)))),
        "percentiles_u8": {k: float(np.percentile(flat, q)) for k, q in (("p50", 50), ("p95", 95), ("p99", 99), ("p99_9", 99.9))},
        "per_pixel_max_channel_percentiles_u8": {k: float(np.percentile(px_max, q)) for k, q in (("p50", 50), ("p95", 95), ("p99", 99), ("p99_9", 99.9))},
        "above_threshold": {
            f"gt_{t}_u8": {
                "threshold_u8": int(t),
                "channel_count": int(np.count_nonzero(flat > t)), "channel_denominator": ch_n,
                "channel_fraction": float(np.count_nonzero(flat > t) / ch_n),
                "pixel_any_channel_count": int(np.count_nonzero(px_max > t)), "pixel_denominator": px_n,
                "pixel_any_channel_fraction": float(np.count_nonzero(px_max > t) / px_n),
            } for t in thresholds
        },
        "nonzero_rows": int(sum(1 for v in per_row if v > 0)), "total_rows": int(h),
        "clipping": {
            "actual": {k: _mask_entry(m, px_n) for k, m in act_m.items()},
            "reference": {k: _mask_entry(m, px_n) for k, m in ref_m.items()},
            "mask_mismatch": {k: _mask_entry(act_m[k] ^ ref_m[k], px_n) for k in act_m},
        },
        "delta_e": {"computed": False, "reason": "Same encoded sRGB space with no external perceptual reference or colour-science package; no camera-truth or Lightroom claim."},
    }
    if ref_f32 is not None:
        cont = np.abs(actual_u8.astype(np.float64) / 255.0 - np.clip(ref_f32.astype(np.float64), 0.0, 1.0))
        metrics["continuous_residual_norm_srgb"] = {
            "units": "normalized_srgb (0..1)", "max_abs": float(cont.max()),
            "mean_abs": float(cont.mean()), "rmse": float(math.sqrt(float(np.mean(cont ** 2)))),
            "max_abs_x255": float(cont.max() * 255.0),
        }
    return metrics, per_row


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def run_synthetic_controls() -> dict[str, Any]:
    """Run known identical and deliberately wrong controls (safe under python -O)."""
    vals = np.array([0, 10, 100, 250, 253, 255], dtype=np.uint8)
    base = np.stack([
        vals[(np.arange(12)[:, None] + np.arange(10)[None, :] + ch) % len(vals)]
        for ch in range(3)
    ], axis=2)
    ident, _ = compute_pixel_metrics(base, base.copy())
    _require(ident["max_abs_diff_u8"] == 0 and ident["above_threshold"]["gt_0_u8"]["channel_count"] == 0, "Identical control failed.")
    p5 = np.clip(base.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    p5_m, _ = compute_pixel_metrics(p5, base)
    exp = np.abs(p5.astype(np.int16) - base.astype(np.int16)).reshape(-1)
    _require(p5_m["max_abs_diff_u8"] == 5 and abs(p5_m["mean_abs_diff_u8"] - float(exp.mean())) < 1e-12, "Offset +5 control failed.")
    _require(p5_m["clipping"]["mask_mismatch"]["white_any_ch"]["count"] > 0, "Clipping mismatch control failed.")
    rs_m, _ = compute_pixel_metrics(np.roll(base, 1, axis=0), base)
    _require(rs_m["max_abs_diff_u8"] > 200 and rs_m["nonzero_rows"] == 12, "Row-shift control failed.")
    return {"identical": ident, "deliberate_plus_5_clipped": p5_m, "deliberate_row_shift_1px": rs_m, "all_controls_passed": True}


def save_lossless_png(pixels_u8: np.ndarray, dest: Path) -> str:
    expected = sha256_bytes(np.ascontiguousarray(pixels_u8).tobytes())
    with dest.open("xb") as f:
        Image.fromarray(pixels_u8, mode="RGB").save(f, format="PNG", compress_level=6)
    with Image.open(dest) as img:
        actual = sha256_bytes(np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8)).tobytes())
    if actual != expected:
        raise RuntimeError(f"Lossless PNG roundtrip SHA mismatch for {dest.name}.")
    return expected


def compare_file_bytes(path_a: Path, path_b: Path, *, max_offsets: int = 32) -> dict[str, Any]:
    """Report exact byte differences without hiding ICC creation-timestamp bytes."""
    sha_a, sha_b = sha256_file(path_a).upper(), sha256_file(path_b).upper()
    size_a, size_b = path_a.stat().st_size, path_b.stat().st_size
    if sha_a == sha_b:
        return {"equal": True, "size_a": size_a, "size_b": size_b, "sha256_a": sha_a, "sha256_b": sha_b, "differing_byte_count": 0, "first_diff_offsets": []}
    diff_count, offsets, pos = 0, [], 0
    with path_a.open("rb") as fa, path_b.open("rb") as fb:
        while True:
            ba, bb = fa.read(1024 * 1024), fb.read(1024 * 1024)
            if not ba and not bb:
                break
            common = min(len(ba), len(bb))
            if ba[:common] != bb[:common]:
                idxs = np.flatnonzero(np.frombuffer(ba[:common], np.uint8) != np.frombuffer(bb[:common], np.uint8))
                diff_count += int(idxs.size)
                offsets.extend(pos + int(i) for i in idxs[: max(0, max_offsets - len(offsets))])
            diff_count += abs(len(ba) - len(bb))
            pos += max(len(ba), len(bb))
    icc_off = None
    with tifffile.TiffFile(path_a) as tif:
        tag = tif.pages[0].tags.get("InterColorProfile")
        if tag is not None:
            icc_off = int(tag.valueoffset)
    icc_dt_only = bool(
        icc_off is not None and diff_count == len(offsets) and offsets
        and all(icc_off + ICC_DATETIME_SLICE.start <= o < icc_off + ICC_DATETIME_SLICE.stop for o in offsets)
    )
    return {
        "equal": False, "size_a": size_a, "size_b": size_b, "sha256_a": sha_a, "sha256_b": sha_b,
        "differing_byte_count": diff_count, "first_diff_offsets": offsets,
        "icc_value_offset": icc_off, "all_diffs_inside_icc_datetime_24_36": icc_dt_only,
    }


def _block_max_diff_thumb(diff_u8: np.ndarray, tw: int, th: int) -> Image.Image:
    """Block-max pool diff magnitude so sparse 1-LSB diffs remain visible in thumbnails."""
    px_max = diff_u8.max(axis=2)
    h, w = px_max.shape
    ys = np.linspace(0, h, th + 1, dtype=int)
    xs = np.linspace(0, w, tw + 1, dtype=int)
    pooled = np.zeros((th, tw), dtype=np.uint8)
    for ry in range(th):
        y0, y1 = ys[ry], max(ys[ry] + 1, ys[ry + 1])
        row_strip = px_max[y0:min(h, y1)]
        for cx in range(tw):
            x0, x1 = xs[cx], max(xs[cx] + 1, xs[cx + 1])
            pooled[ry, cx] = row_strip[:, x0:min(w, x1)].max()
    # Amplify sparse 1-LSB hits so they stand out cleanly against black zero background.
    vis = np.zeros((th, tw, 3), dtype=np.uint8)
    hit = pooled > 0
    vis[:, :, 0] = np.where(hit, np.clip(pooled.astype(np.int16) * 80 + 120, 0, 255), 0).astype(np.uint8)
    vis[:, :, 1] = np.where(hit, np.clip(pooled.astype(np.int16) * 55 + 60, 0, 255), 0).astype(np.uint8)
    vis[:, :, 2] = np.where(pooled > 1, 255, 0).astype(np.uint8)
    img = Image.fromarray(vis, mode="RGB")
    if int(px_max.max()) > 0:
        py, px = np.unravel_index(int(np.argmax(px_max)), px_max.shape)
        mx, my = int(px * tw / w), int(py * th / h)
        draw = ImageDraw.Draw(img)
        draw.rectangle([max(0, mx - 4), max(0, my - 4), min(tw - 1, mx + 4), min(th - 1, my + 4)], outline=(0, 255, 255))
    return img


def make_contact_sheet(panels: list[tuple[str, np.ndarray, np.ndarray]], dest: Path, thumb_w: int = 320) -> None:
    if not panels:
        return
    rows_img, pad, header_h = [], 8, 24
    for label, prev_u8, ref_u8 in panels:
        h, w = prev_u8.shape[:2]
        tw, th = thumb_w, max(1, round(h * (thumb_w / w)))
        diff = np.abs(prev_u8.astype(np.int16) - ref_u8.astype(np.int16)).astype(np.uint8)
        strip = Image.new("RGB", (tw * 3 + pad * 4, th + header_h + pad), (24, 24, 24))
        ImageDraw.Draw(strip).text(
            (pad, 6), f"{label}  |  Preview / Matched Export / Block-Max Diff (max={int(diff.max())} u8, cyan=peak)",
            fill=(230, 230, 230),
        )
        strip.paste(Image.fromarray(prev_u8, "RGB").resize((tw, th), Image.Resampling.BOX), (pad, header_h))
        strip.paste(Image.fromarray(ref_u8, "RGB").resize((tw, th), Image.Resampling.BOX), (tw + pad * 2, header_h))
        strip.paste(_block_max_diff_thumb(diff, tw, th), (tw * 2 + pad * 3, header_h))
        rows_img.append(strip)
    sheet = Image.new("RGB", (max(i.width for i in rows_img), sum(i.height for i in rows_img)), (18, 18, 18))
    y = 0
    for im in rows_img:
        sheet.paste(im, (0, y))
        y += im.height
    with dest.open("xb") as f:
        sheet.save(f, format="PNG", compress_level=6)


def _resolve_within(root: Path, raw_path: str) -> Path:
    root_r = root.resolve(strict=True)
    candidate = Path(raw_path)
    resolved = (candidate if candidate.is_absolute() else (root_r / candidate)).resolve(strict=True)
    if not resolved.is_relative_to(root_r):
        raise ValueError(f"Prior artifact path escapes prior run dir: {raw_path}")
    return resolved


def _index_unique_cases(case_list: Any, label: str) -> dict[str, dict[str, Any]]:
    if not isinstance(case_list, list) or not case_list:
        raise ValueError(f"{label} case list must be a nonempty list.")
    indexed: dict[str, dict[str, Any]] = {}
    for item in case_list:
        cid = item.get("case_id") if isinstance(item, dict) else None
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{label} contains an entry without valid case_id.")
        if cid in indexed:
            raise ValueError(f"{label} contains duplicate case_id: {cid}")
        indexed[cid] = item
    return indexed


def _verify_rerun(cases: list[dict[str, Any]], compare_with: Path) -> tuple[dict[str, Any], bool]:
    prior_path = compare_with.resolve(strict=True)
    prior_root = prior_path.parent
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_by_id = _index_unique_cases(prior.get("cases"), "prior report")
    cur_by_id = _index_unique_cases(cases, "current report")
    if set(prior_by_id) != set(cur_by_id):
        missing = sorted(set(cur_by_id) - set(prior_by_id))
        extra = sorted(set(prior_by_id) - set(cur_by_id))
        raise ValueError(f"Rerun case set mismatch (missing={missing}, extra={extra}).")
    verified_tiffs: dict[Path, dict[str, Any]] = {}
    rerun_cases: list[dict[str, Any]] = []
    for cid in sorted(cur_by_id):
        c, p = cur_by_id[cid], prior_by_id[cid]
        for key in ("source_sha256", "state_id", "raw_options", "edit_values", "rect", "step", "full_size", "output_size", "reference_method"):
            if c[key] != p.get(key):
                raise ValueError(f"Rerun case {cid} metadata mismatch on {key}.")
        if "export_options" in p and c["export_options"] != p["export_options"]:
            raise ValueError(f"Rerun case {cid} export_options mismatch.")
        tiff_a = _resolve_within(prior_root, p["export_tiff"]["tiff_path"])
        prev_a = _resolve_within(prior_root, p["preview_png"])
        tiff_b = Path(c["export_tiff"]["tiff_path"]).resolve(strict=True)
        if tiff_a not in verified_tiffs:
            _, meta_a = decode_and_verify_export_tiff(tiff_a, expected_size=tuple(p["full_size"]))
            if meta_a["tiff_file_sha256"] != p["export_tiff"]["tiff_file_sha256"]:
                raise ValueError(f"Prior TIFF file hash mismatch on disk: {tiff_a.name}")
            if meta_a["decoded_pixel_sha256"] != p["export_tiff"]["decoded_pixel_sha256"]:
                raise ValueError(f"Prior TIFF pixel hash mismatch on disk: {tiff_a.name}")
            verified_tiffs[tiff_a] = meta_a
        with Image.open(prev_a) as img:
            prev_a_sha = sha256_bytes(np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8)).tobytes())
        if prev_a_sha != p["preview_pixel_sha256"]:
            raise ValueError(f"Prior preview PNG pixel hash mismatch on disk: {prev_a.name}")
        meta_a = verified_tiffs[tiff_a]
        rerun_cases.append({
            "case_id": cid,
            "preview_pixel_sha256_match": c["preview_pixel_sha256"] == prev_a_sha,
            "decoded_tiff_pixel_sha256_match": c["export_tiff"]["decoded_pixel_sha256"] == meta_a["decoded_pixel_sha256"],
            "matched_ref_u8_sha256_match": c["matched_ref_u8_sha256"] == p["matched_ref_u8_sha256"],
            "metrics_exact_match": c["metrics"] == p["metrics"],
            "raw_tiff_file_sha256_match": c["export_tiff"]["tiff_file_sha256"] == meta_a["tiff_file_sha256"],
            "icc_excluding_datetime_match": c["export_tiff"]["icc_sha256_excluding_datetime_24_36"] == meta_a["icc_sha256_excluding_datetime_24_36"],
            "prior_export_options_recorded": "export_options" in p,
            "tiff_file_diff": compare_file_bytes(tiff_a, tiff_b),
        })
    all_det = all(
        r["preview_pixel_sha256_match"] and r["decoded_tiff_pixel_sha256_match"]
        and r["matched_ref_u8_sha256_match"] and r["metrics_exact_match"]
        and r["icc_excluding_datetime_match"]
        for r in rerun_cases
    )
    summary = {
        "compared_against": str(prior_path),
        "all_pixels_and_metrics_deterministic": all_det,
        "all_raw_tiff_files_byte_identical": all(r["raw_tiff_file_sha256_match"] for r in rerun_cases),
        "cases": rerun_cases,
    }
    return summary, all_det


def _validate_unique_inputs(raw_paths: list[Path], state_names: list[str]) -> tuple[list[Path], list[str]]:
    if not raw_paths:
        raise ValueError("At least one RAW input path is required.")
    if not state_names or len(set(state_names)) != len(state_names):
        raise ValueError("State names must be nonempty and unique.")
    resolved: list[Path] = []
    seen_paths: set[Path] = set()
    seen_stems: set[str] = set()
    for p in raw_paths:
        rp = p.resolve(strict=True)
        if rp in seen_paths:
            raise ValueError(f"Duplicate RAW input path: {rp}")
        if rp.stem.lower() in seen_stems:
            raise ValueError(f"Duplicate RAW output stem: {rp.stem}")
        seen_paths.add(rp)
        seen_stems.add(rp.stem.lower())
        resolved.append(rp)
    return resolved, list(state_names)


def run_benchmark(
    raw_paths: list[Path], out_dir: Path, *,
    state_names: list[str], roi_size: tuple[int, int] = (1024, 768),
    compare_with: Path | None = None,
) -> dict[str, Any]:
    resolved_raws, unique_states = _validate_unique_inputs(raw_paths, state_names)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    for sub in ("exports", "previews", "metrics", "sheets"):
        (out_dir / sub).mkdir(parents=False, exist_ok=False)
    all_specs = build_state_specs()
    specs = [all_specs[n] for n in unique_states]
    export_opts = ExportOptions()
    controls = run_synthetic_controls()
    cases: list[dict[str, Any]] = []
    sheet_panels: list[tuple[str, np.ndarray, np.ndarray]] = []
    t_start = time.perf_counter()

    for src in resolved_raws:
        src_sha = sha256_file(src).upper()
        for spec in specs:
            state_id = state_fingerprint(spec, src_sha)
            probe_state = _state_to_probe_state(src, src_sha, spec)
            export_path = out_dir / "exports" / f"{src.stem}__{spec.name}.tif"
            t0 = time.perf_counter()
            photo = decode_raw(src, probe_state.values.raw_options, half_size=False)
            if photo.metadata["sha256"].upper() != src_sha:
                raise RuntimeError("RAW source SHA-256 changed during decode.")
            rendered = render_photo(photo.linear_rgb, probe_state.values)
            if sha256_file(src).upper() != src_sha:
                raise RuntimeError("RAW source SHA-256 changed during export render.")
            export_image(export_path, rendered, source_path=src, options=export_opts)
            export_ms = (time.perf_counter() - t0) * 1000.0
            src_oriented = oriented_size(photo.metadata)
            full_size = output_size(src_oriented, spec.edit_values.composition)
            del rendered, photo
            tiff_u16, tiff_meta = decode_and_verify_export_tiff(export_path, expected_size=full_size)

            rw, rh = min(roi_size[0], full_size[0]), min(roi_size[1], full_size[1])
            left = min(full_size[0] - rw, max(0, full_size[0] // 5))
            top = min(full_size[1] - rh, max(0, full_size[1] // 4))
            views = (
                ("fit", (0, 0, full_size[0], full_size[1]), max(1, int(math.ceil(max(full_size) / 1600)))),
                ("roi_100", (left, top, left + rw, top + rh), 1),
            )
            engine = PreviewEngine()
            try:
                for view_name, rect, step in views:
                    req = DetailRequest(0, full_size, rect, step, src_oriented)
                    out_size = (math.ceil((rect[2] - rect[0]) / step), math.ceil((rect[3] - rect[1]) / step))
                    tp0 = time.perf_counter()
                    prev_raw, eng_s, _ = engine.detail(probe_state, req, include_metadata=False)
                    prev_ms = (time.perf_counter() - tp0) * 1000.0
                    ref_u8, ref_f32, ref_method = derive_matched_reference(tiff_u16, rect, step)
                    common = {
                        "state_id": state_id, "source_sha256": src_sha, "rect": rect, "step": step,
                        "full_size": full_size, "output_size": out_size,
                        "color_space": EXPECTED_COLOR_SPACE, "transfer": EXPECTED_TRANSFER,
                        "orientation": EXPECTED_ORIENTATION,
                    }
                    # Validate raw dtype BEFORE any contiguous copy or casting.
                    validate_comparison_inputs(
                        prev_raw, common, ref_u8, {**common, "resampling_method": ref_method},
                        expected_state_id=state_id, expected_source_sha256=src_sha,
                        expected_rect=rect, expected_step=step,
                        expected_full_size=full_size, expected_output_size=out_size,
                    )
                    prev_u8 = np.ascontiguousarray(prev_raw)
                    metrics, per_row = compute_pixel_metrics(prev_u8, ref_u8, ref_f32=ref_f32)
                    cid = f"{src.stem}__{spec.name}__{view_name}"
                    prev_png = out_dir / "previews" / f"{cid}.png"
                    prev_sha = save_lossless_png(prev_u8, prev_png)
                    row_json = out_dir / "metrics" / f"{cid}__row_max.json"
                    with row_json.open("x", encoding="utf-8") as rf:
                        json.dump({"case_id": cid, "rect": list(rect), "step": step, "per_row_max_u8": per_row}, rf)
                    sheet_panels.append((cid, prev_u8, ref_u8))
                    cases.append({
                        "case_id": cid, "raw_filename": src.name, "source_sha256": src_sha,
                        "state_name": spec.name, "state_description": spec.description, "state_id": state_id,
                        "raw_options": {"wb_mode": probe_state.values.raw_options.wb_mode, "wb_gains": list(probe_state.values.raw_options.wb_gains)},
                        "edit_values": probe_state.values.to_dict(), "export_options": _export_options_dict(export_opts),
                        "view_name": view_name, "source_oriented_size": list(src_oriented),
                        "full_size": list(full_size), "rect": list(rect), "step": step,
                        "output_size": list(out_size), "reference_method": ref_method,
                        "preview_png": str(prev_png), "preview_pixel_sha256": prev_sha,
                        "matched_ref_u8_sha256": sha256_bytes(np.ascontiguousarray(ref_u8).tobytes()),
                        "export_tiff": tiff_meta, "per_row_max_json": str(row_json),
                        "export_elapsed_ms": round(export_ms, 2), "preview_elapsed_ms": round(prev_ms, 2),
                        "engine_reported_ms": round(eng_s * 1000.0, 2), "metrics": metrics,
                    })
            finally:
                engine.clear()
            del tiff_u16

    sheet_path = out_dir / "sheets" / "contact_sheet.png"
    make_contact_sheet(sheet_panels, sheet_path)
    report: dict[str, Any] = {
        "benchmark": "preview_vs_export_raw_pixel", "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "app_version": __version__, "schema_version": SCHEMA_VERSION,
        "pipeline_version": PIPELINE_VERSION, "edit_pipeline_version": EDIT_PIPELINE_VERSION,
        "versions": dependency_versions(), "platform": platform.platform(),
        "export_options": _export_options_dict(export_opts),
        "controls": controls, "cases": cases, "contact_sheet": str(sheet_path),
        "claims_boundary": (
            "Local offline PhotoCoach PreviewEngine.detail vs independently decoded 16-bit sRGB TIFF export. "
            "Small 1-LSB Fit differences are consistent with float32->u16->f32->BOX->u8 vs float32->BOX->u8 rounding. "
            "No Lightroom, physical accuracy, or camera-truth claims. Native GPU, macOS, and physical display unverified."
        ),
    }
    if compare_with is not None:
        report["rerun_comparison"], _ = _verify_rerun(cases, compare_with)
    with (out_dir / "report.json").open("x", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raws", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", nargs="+", choices=tuple(build_state_specs()), default=list(build_state_specs()))
    parser.add_argument("--roi-width", type=int, default=1024)
    parser.add_argument("--roi-height", type=int, default=768)
    parser.add_argument("--compare-with", type=Path, default=None)
    args = parser.parse_args(argv)
    out_resolved = args.output.resolve()
    report = run_benchmark(args.raws, out_resolved, state_names=args.states, roi_size=(args.roi_width, args.roi_height), compare_with=args.compare_with)
    summary = {
        "cases": len(report["cases"]),
        "max_u8_overall": max(c["metrics"]["max_abs_diff_u8"] for c in report["cases"]),
        "controls_passed": report["controls"]["all_controls_passed"],
        "output": str(out_resolved / "report.json"),
    }
    exit_code = 0 if report["controls"]["all_controls_passed"] else 1
    if "rerun_comparison" in report:
        det = report["rerun_comparison"]["all_pixels_and_metrics_deterministic"]
        summary["all_pixels_and_metrics_deterministic"] = det
        summary["all_raw_tiff_files_byte_identical"] = report["rerun_comparison"]["all_raw_tiff_files_byte_identical"]
        if not det:
            exit_code = 1
    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
