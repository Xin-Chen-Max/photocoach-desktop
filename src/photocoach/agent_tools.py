"""Read-only multimodal inspection and sandbox trial tools for PhotoCoach Agent."""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass, field
import math
import threading
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from .coach import CoachRequest, nearest_grid_region, validate_coach_roi
from .coach_actions import (ACTION_SCHEMA, CoachActionValueError, MaskCapacityError, analyze_scene_lighting,
                            build_overhead_spotlight_actions, detect_action_conflicts,
                            format_action_conflict_guidance, resolve_actions, values_after_action)
from .coach_agent import (PLAN_SCHEMA, REGIONS, AgentPlan,
                          AgentReport, TrialCandidate, TrialLedger,
                          _aligned, _pixels, _region, _roi_pixel_bounds,
                          analyze_rgb_curve, build_reflexion_prompt_summary,
                          evaluate_trial_candidate, histogram_clipping_telemetry,
                          measure_channel_clipping, measure_color_balance_shift,
                          measure_local_mask_stack,
                          parse_plan, score_trial_candidate)
from .color_mixer import COLOR_KEYS
from .composition import Composition, output_size
from .gradients import BrushMask, LinearGradient, RadialGradient, source_point
from .imaging import RawOptions
from .presets import (
    MAX_PRESETS,
    EditPreset,
    builtin_presets,
    preset_description,
    preset_display_name,
    preset_summary_text,
    validate_presets,
)
from .snapshots import MAX_SNAPSHOTS, EditSnapshot, validate_snapshots
from .state import IDENTITY_CURVE, EditState, EditValues, validate_curve
from .telemetry import forbidden_trace_literals, sanitize_trace_value


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool = True
    consumes_trial: bool = False


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    malformed_arguments: bool = False


@dataclass(frozen=True)
class ToolImage:
    label: str
    pixels: np.ndarray = field(repr=False)

    def __post_init__(self):
        arr = np.asarray(self.pixels)
        if (arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3
                or min(arr.shape[:2]) < 1 or max(arr.shape[:2]) > 768):
            raise ValueError("Tool images must be bounded RGB uint8 arrays <= 768px.")
        copy = np.array(arr, copy=True)
        copy.setflags(write=False)
        object.__setattr__(self, "pixels", copy)


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    ok: bool
    payload: dict[str, Any]
    images: tuple[ToolImage, ...] = ()
    error: str = ""


@dataclass
class ToolContext:
    """Mutable per-run sandbox state; holds zero StateStore or credential access."""
    request: CoachRequest
    state: EditState | None = None
    render_trial: Callable[[EditValues], np.ndarray] | None = None
    render_crop_100pct: Callable[..., tuple[np.ndarray, dict[str, Any]]] | None = None
    inspect_cfa: Callable[..., dict[str, Any]] | None = None
    playbook: Any | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    max_trials: int = 3
    inspected_100pct: bool = False
    inspected_corner_100pct: bool = False
    inspected_crops: list[tuple[str, np.ndarray]] = field(default_factory=list)
    user_presets: tuple[EditPreset, ...] = ()
    snapshots: tuple[EditSnapshot, ...] = ()
    trial_count: int = 0
    trial_history: list[dict[str, Any]] = field(default_factory=list)
    trial_ledger: TrialLedger = field(default_factory=TrialLedger)
    best_trial: tuple[tuple[Any, ...], AgentPlan, AgentReport] | None = None
    last_trial: tuple[tuple[Any, ...], AgentPlan, AgentReport] | None = None
    include_before: bool = field(default=True, kw_only=True)


class _ToolArgumentError(ValueError):
    def __init__(self, path: str, reason: str, message: str):
        super().__init__(message)
        self.path = path
        self.reason = reason


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> Any:
    if "anyOf" in schema:
        if isinstance(value, dict):
            for branch in schema["anyOf"]:
                operations = branch.get("properties", {}).get("operation", {}).get("enum", ())
                if value.get("operation") in operations:
                    return _validate_value(value, branch, path)
        for branch in schema["anyOf"]:
            try:
                return _validate_value(value, branch, path)
            except ValueError:
                continue
        raise _ToolArgumentError(path, "invalid_shape", f"Invalid value for {path}. Use a documented action operation and its required fields.")
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise _ToolArgumentError(path, "expected_object", f"{path} must be an object.")
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        if not required.issubset(value.keys()):
            missing = sorted(required - set(value.keys()))
            raise _ToolArgumentError(f"{path}.{missing[0]}", "missing_field", f"{path} missing required field(s): {', '.join(missing)}.")
        if schema.get("additionalProperties", True) is False:
            extra = set(value.keys()) - set(props.keys())
            if extra:
                raise _ToolArgumentError(path, "extra_field", f"{path} contains unsupported fields. Use only fields in the tool schema.")
        out = {}
        for k, v in value.items():
            if k in props:
                out[k] = _validate_value(v, props[k], f"{path}.{k}")
            else:
                out[k] = v
        return out
    if kind == "array":
        if not isinstance(value, list):
            raise _ToolArgumentError(path, "expected_array", f"{path} must be an array.")
        max_items = schema.get("maxItems", 32)
        min_items = schema.get("minItems", 0)
        if not min_items <= len(value) <= max_items:
            raise _ToolArgumentError(path, "invalid_length", f"{path} length must be between {min_items} and {max_items}.")
        item_schema = schema.get("items", {})
        return [_validate_value(item, item_schema, f"{path}[{i}]") for i, item in enumerate(value)]
    if kind == "string":
        if not isinstance(value, str):
            raise _ToolArgumentError(path, "expected_string", f"{path} must be a string.")
        max_len = schema.get("maxLength", 1200)
        min_len = schema.get("minLength", 0)
        if not min_len <= len(value) <= max_len:
            raise _ToolArgumentError(path, "invalid_length", f"{path} string length out of range.")
        if "enum" in schema and value not in schema["enum"]:
            raise _ToolArgumentError(path, "invalid_choice", f"{path} must be one of {', '.join(map(str, schema['enum']))}.")
        return value
    if kind == "integer":
        if isinstance(value, bool) or type(value) is not int:
            raise _ToolArgumentError(path, "expected_integer", f"{path} must be an integer.")
        if "minimum" in schema and value < schema["minimum"]:
            raise _ToolArgumentError(path, "out_of_range", f"{path} must be >= {schema['minimum']}.")
        if "maximum" in schema and value > schema["maximum"]:
            raise _ToolArgumentError(path, "out_of_range", f"{path} must be <= {schema['maximum']}.")
        if "enum" in schema and value not in schema["enum"]:
            raise _ToolArgumentError(path, "invalid_choice", f"{path} has unsupported integer value.")
        return value
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _ToolArgumentError(path, "expected_number", f"{path} must be a finite number.")
        try:
            num = float(value)
        except OverflowError:
            num = math.inf
        if not math.isfinite(num):
            raise _ToolArgumentError(path, "non_finite", f"{path} must be finite.")
        if "minimum" in schema and num < schema["minimum"]:
            raise _ToolArgumentError(path, "out_of_range", f"{path} must be >= {schema['minimum']}.")
        if "maximum" in schema and num > schema["maximum"]:
            raise _ToolArgumentError(path, "out_of_range", f"{path} must be <= {schema['maximum']}.")
        return num
    if kind == "boolean":
        if type(value) is not bool:
            raise _ToolArgumentError(path, "expected_boolean", f"{path} must be a boolean.")
        return value
    return value


def validate_tool_arguments(spec: ToolSpec, arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise _ToolArgumentError(spec.name, "expected_object", "Tool arguments must be a JSON object.")
    return _validate_value(arguments, spec.parameters, spec.name)


_HUE_CENTERS = (0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0)


def _measure_patch_color(
    patch: np.ndarray,
    *,
    srgb: np.ndarray | None = None,
    lin: np.ndarray | None = None,
    luma: np.ndarray | None = None,
) -> dict[str, Any]:
    srgb_f = patch.astype(np.float32) / 255.0 if srgb is None else srgb
    maxc = srgb_f.max(axis=2)
    minc = srgb_f.min(axis=2)
    delta = maxc - minc
    lin_rgb = (
        np.where(srgb_f <= 0.04045, srgb_f / 12.92, ((srgb_f + 0.055) / 1.055) ** 2.4)
        if lin is None
        else lin
    )
    luma_f = (
        0.2126 * srgb_f[..., 0] + 0.7152 * srgb_f[..., 1] + 0.0722 * srgb_f[..., 2]
        if luma is None
        else luma
    )

    # Standard HSL saturation & hue in degrees [0, 360)
    lightness = 0.5 * (maxc + minc)
    denom = 1.0 - np.abs(2.0 * lightness - 1.0)
    sat = np.where(delta > 1e-6, delta / np.maximum(1e-6, denom), 0.0)
    hue = np.zeros_like(delta)
    nonzero = delta > 1e-6
    r, g, b = srgb_f[..., 0], srgb_f[..., 1], srgb_f[..., 2]
    mask_r = nonzero & (maxc == r)
    mask_g = nonzero & (maxc == g) & (~mask_r)
    mask_b = nonzero & (~mask_r) & (~mask_g)
    hue[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    hue[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    hue[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))
    hue = np.mod(hue, 360.0)

    colored = sat > 0.08
    centers_arr = np.asarray(_HUE_CENTERS, dtype=np.float32)
    # Assign each colored pixel to its nearest hue center across the 360-deg seam.
    dists = np.abs(((hue[..., None] - centers_arr + 180.0) % 360.0) - 180.0)
    nearest_band = np.argmin(dists, axis=-1)
    bands: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(COLOR_KEYS):
        in_band = colored & (nearest_band == idx)
        frac = float(in_band.mean())
        mean_sat = float(sat[in_band].mean()) if np.any(in_band) else 0.0
        bands[name] = {"fraction": round(frac, 4), "mean_saturation": round(mean_sat, 4)}

    # Approximate linear -> XYZ(D65) -> CIELAB
    x = (0.4124564 * lin_rgb[..., 0] + 0.3575761 * lin_rgb[..., 1] + 0.1804375 * lin_rgb[..., 2]) / 0.95047
    y = (0.2126729 * lin_rgb[..., 0] + 0.7151522 * lin_rgb[..., 1] + 0.0721750 * lin_rgb[..., 2]) / 1.00000
    z = (0.0193339 * lin_rgb[..., 0] + 0.1191920 * lin_rgb[..., 1] + 0.9503041 * lin_rgb[..., 2]) / 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f_lab(t):
        return np.where(t > eps, np.cbrt(np.maximum(0.0, t)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f_lab(x), f_lab(y), f_lab(z)
    lab_l = 116.0 * fy - 16.0
    lab_a = 500.0 * (fx - fy)
    lab_b = 200.0 * (fy - fz)
    chroma = np.hypot(lab_a, lab_b)
    neutral_luma = (luma_f >= 0.20) & (luma_f <= 0.85)
    warm_skin_band = colored & (hue >= 12.0) & (hue <= 42.0) & (sat <= 0.75)
    sky_blue_band = colored & (hue >= 185.0) & (hue <= 245.0)
    return {
        "pixels": int(luma_f.size),
        "lab_mean": {
            "L": round(float(lab_l.mean()), 2),
            "a": round(float(lab_a.mean()), 2),
            "b": round(float(lab_b.mean()), 2),
        },
        "midtone_cast_ab": {
            "a": round(float(lab_a[neutral_luma].mean()), 2) if np.any(neutral_luma) else round(float(lab_a.mean()), 2),
            "b": round(float(lab_b[neutral_luma].mean()), 2) if np.any(neutral_luma) else round(float(lab_b.mean()), 2),
        },
        "chroma_p95": round(float(np.percentile(chroma, 95)), 2),
        "neutral_fraction": round(float((~colored).mean()), 4),
        "warm_orange_hue_fraction": round(float(warm_skin_band.mean()), 4),
        "cool_blue_hue_fraction": round(float(sky_blue_band.mean()), 4),
        "hue_bands": bands,
    }


def analyze_curve_diagnostics(
    points: Any,
    *,
    contrast: float = 0.0,
    goal: str = "",
    question: str = "",
    pixels: np.ndarray | None = None,
    baseline_points: Any | None = None,
    baseline_contrast: float = 0.0,
) -> dict[str, Any]:
    """Measure RGB curve geometry, endpoint lift/crush, midtone slope, and optional baseline delta."""
    diag = analyze_rgb_curve(points, contrast=contrast, goal=goal, question=question, pixels=pixels)
    if baseline_points is not None:
        base_diag = analyze_rgb_curve(baseline_points, contrast=baseline_contrast, goal=goal, question=question)
        diag["before_delta"] = {
            "curve_changed": validate_curve(points) != validate_curve(baseline_points),
            "baseline_status": base_diag["status"],
            "status_changed": diag["status"] != base_diag["status"],
            "black_point_y_delta": round(diag["black_point_y"] - base_diag["black_point_y"], 4),
            "white_point_y_delta": round(diag["white_point_y"] - base_diag["white_point_y"], 4),
            "midtone_max_slope_delta": round(diag["midtone_max_slope"] - base_diag["midtone_max_slope"], 4),
            "effective_midtone_slope_delta": round(
                diag["effective_midtone_slope"] - base_diag["effective_midtone_slope"], 4
            ),
        }
    return diag


def analyze_color_zones(pixels: np.ndarray, region: str = "whole") -> dict[str, Any]:
    """Compute 8-band hue distribution and approximate CIELAB stats on SDR sRGB pixels."""
    if region not in REGIONS:
        raise ValueError("Unsupported region name.")
    patch = _region(pixels, region)
    stats = _measure_patch_color(patch)
    return {
        "region": region,
        **stats,
        "note": "Hue-band and CIELAB statistics of the SDR preview; not semantic skin or sky detection.",
    }


def analyze_region_diagnostics(
    pixels: np.ndarray,
    box: Any,
    *,
    before_pixels: np.ndarray | None = None,
    geometry_aligned: bool = True,
    color_grading: Any = None,
    before_color_grading: Any = None,
    raw_options: Any = None,
    before_raw_options: Any = None,
    local_gradients: Any = (),
    composition: Any = None,
    distortion: float = 0.0,
    source_size: tuple[int, int] | None = None,
    global_exposure_ev: float = 0.0,
    goal: str = "",
    question: str = "",
) -> dict[str, Any]:
    """Measure local luminance quantiles, per-channel clipping, backdrop delta, halo risk, and mask anchors."""
    _pixels(pixels)
    roi = validate_coach_roi(box)
    if roi is None:
        raise ValueError("Region box must contain 4 normalized coordinates [left, top, right, bottom].")

    h, w = pixels.shape[:2]
    left, top, right, bottom = roi
    x0, y0, x1, y1 = _roi_pixel_bounds(pixels.shape, roi)

    roi_w = x1 - x0
    roi_h = y1 - y0
    mx = max(2, int(round(roi_w * 0.35)))
    my = max(2, int(round(roi_h * 0.35)))
    ox0 = max(0, x0 - mx)
    oy0 = max(0, y0 - my)
    ox1 = min(w, x1 + mx)
    oy1 = min(h, y1 + my)

    win_u8 = pixels[oy0:oy1, ox0:ox1]
    win_srgb = win_u8.astype(np.float32) / 255.0
    win_lin = np.where(win_srgb <= 0.04045, win_srgb / 12.92, ((win_srgb + 0.055) / 1.055) ** 2.4)
    win_lin_y = 0.2126 * win_lin[..., 0] + 0.7152 * win_lin[..., 1] + 0.0722 * win_lin[..., 2]
    win_perc_y = np.power(np.clip(win_lin_y, 0.0, 1.0), np.float32(1.0 / 2.2))

    ry0, ry1 = y0 - oy0, y1 - oy0
    rx0, rx1 = x0 - ox0, x1 - ox0
    patch_u8 = win_u8[ry0:ry1, rx0:rx1]
    patch_srgb = win_srgb[ry0:ry1, rx0:rx1]
    patch_lin = win_lin[ry0:ry1, rx0:rx1]
    roi_lin_y = win_lin_y[ry0:ry1, rx0:rx1]
    roi_perc_y = win_perc_y[ry0:ry1, rx0:rx1]

    lin_p05, lin_p50, lin_p95 = (float(v) for v in np.percentile(roi_lin_y, [5, 50, 95]))
    perc_p05, perc_p50, perc_p95 = (float(v) for v in np.percentile(roi_perc_y, [5, 50, 95]))
    roi_lin_mean = float(roi_lin_y.mean())
    roi_perc_mean = float(roi_perc_y.mean())

    clip_stats = measure_channel_clipping(patch_u8)
    hist_pct = histogram_clipping_telemetry(patch_u8, round_digits=2)
    channel_clipping: dict[str, Any] = {}
    for ch_name in ("r", "g", "b"):
        ch_data = clip_stats[ch_name]
        channel_clipping[ch_name] = {
            "ceiling_fraction": round(ch_data["ceiling_fraction"], 4),
            "near_ceiling_fraction": round(ch_data["near_ceiling_fraction"], 4),
            "floor_fraction": round(ch_data["floor_fraction"], 4),
            "near_floor_fraction": round(ch_data["near_floor_fraction"], 4),
        }
    display_ceiling = clip_stats["display_ceiling_fraction"]
    display_floor = clip_stats["display_floor_fraction"]
    channel_clipping["display_ceiling_fraction"] = round(display_ceiling, 4)
    channel_clipping["all_channels_ceiling_fraction"] = round(clip_stats["all_channels_ceiling_fraction"], 4)
    channel_clipping["single_channel_ceiling_fraction"] = round(clip_stats["single_channel_ceiling_fraction"], 4)
    channel_clipping["dual_channel_ceiling_fraction"] = round(clip_stats["dual_channel_ceiling_fraction"], 4)
    channel_clipping["display_floor_fraction"] = round(display_floor, 4)
    channel_clipping["all_channels_floor_fraction"] = round(clip_stats["all_channels_floor_fraction"], 4)
    channel_clipping["single_channel_floor_fraction"] = round(clip_stats["single_channel_floor_fraction"], 4)
    channel_clipping["dual_channel_floor_fraction"] = round(clip_stats["dual_channel_floor_fraction"], 4)
    channel_clipping["any_channel_floor_fraction"] = round(clip_stats["any_channel_floor_fraction"], 4)
    channel_clipping["all_channels_near_floor_fraction"] = round(clip_stats["all_channels_near_floor_fraction"], 4)
    channel_clipping["near_black_only_fraction"] = round(clip_stats["near_black_only_fraction"], 4)
    channel_clipping["any_channel_near_floor_fraction"] = round(clip_stats["any_channel_near_floor_fraction"], 4)
    channel_clipping["highlight_clip_kind"] = clip_stats["highlight_clip_kind"]
    channel_clipping["clipped_channels"] = list(clip_stats["clipped_channels"])
    channel_clipping["surviving_texture_channels"] = list(clip_stats["surviving_texture_channels"])
    channel_clipping["shadow_crush_kind"] = clip_stats["shadow_crush_kind"]
    channel_clipping["shadow_chromatic_tone"] = clip_stats["shadow_chromatic_tone"]
    channel_clipping["crushed_shadow_channels"] = list(clip_stats["crushed_shadow_channels"])
    channel_clipping["surviving_shadow_channels"] = list(clip_stats["surviving_shadow_channels"])
    channel_clipping["histogram_percent"] = {
        "white_percent": hist_pct["white_percent"],
        "all_white_percent": hist_pct["all_white_percent"],
        "black_percent": hist_pct["black_percent"],
        "any_channel_black_percent": hist_pct["any_channel_black_percent"],
        "single_channel_black_percent": hist_pct["single_channel_black_percent"],
        "dual_channel_black_percent": hist_pct["dual_channel_black_percent"],
        "all_near_black_percent": hist_pct["all_near_black_percent"],
        "channel_white_percent": hist_pct["channel_white_percent"],
        "channel_near_white_percent": hist_pct["channel_near_white_percent"],
        "channel_black_percent": hist_pct["channel_black_percent"],
        "channel_near_black_percent": hist_pct["channel_near_black_percent"],
    }

    diffs = []
    if roi_w > 1:
        diffs.append(np.abs(np.diff(roi_perc_y, axis=1)).ravel())
    if roi_h > 1:
        diffs.append(np.abs(np.diff(roi_perc_y, axis=0)).ravel())
    if diffs:
        edge_vals = np.concatenate(diffs)
        internal_edge_mean = float(edge_vals.mean())
        internal_edge_p95 = float(np.percentile(edge_vals, 95))
    else:
        internal_edge_mean = 0.0
        internal_edge_p95 = 0.0

    wh, ww = win_perc_y.shape
    yy, xx = np.mgrid[:wh, :ww]
    in_roi = (yy >= ry0) & (yy < ry1) & (xx >= rx0) & (xx < rx1)
    ring_mask = ~in_roi
    ring_pixels = int(np.count_nonzero(ring_mask))

    if ring_pixels > 0:
        ring_perc_vals = win_perc_y[ring_mask]
        ring_lin_vals = win_lin_y[ring_mask]
        ring_perc_mean = float(ring_perc_vals.mean())
        ring_perc_std = float(ring_perc_vals.std())
        ring_p25, ring_p50, ring_p75 = (float(v) for v in np.percentile(ring_perc_vals, [25, 50, 75]))
        ring_lin_mean = float(ring_lin_vals.mean())
        contrast_delta_perc = roi_perc_mean - ring_perc_mean
        contrast_delta_lin = roi_lin_mean - ring_lin_mean
        brighter_backdrop_frac = float((ring_perc_vals > perc_p95).mean())

        dx_out = np.maximum(0, np.maximum(rx0 - xx, xx - (rx1 - 1)))
        dy_out = np.maximum(0, np.maximum(ry0 - yy, yy - (ry1 - 1)))
        outer_band = ring_mask & (np.maximum(dx_out, dy_out) <= 2)
        dx_in = np.minimum(xx - rx0, (rx1 - 1) - xx)
        dy_in = np.minimum(yy - ry0, (ry1 - 1) - yy)
        inner_band = in_roi & (np.minimum(dx_in, dy_in) <= 1)
        if np.any(outer_band) and np.any(inner_band):
            boundary_step = abs(float(win_perc_y[inner_band].mean()) - float(win_perc_y[outer_band].mean()))
        else:
            boundary_step = abs(contrast_delta_perc)
        backdrop_ring: dict[str, Any] = {
            "available": True,
            "pixels": ring_pixels,
            "mean_luma_perceptual": round(ring_perc_mean, 4),
            "std_luma_perceptual": round(ring_perc_std, 4),
            "p25_luma_perceptual": round(ring_p25, 4),
            "p50_luma_perceptual": round(ring_p50, 4),
            "p75_luma_perceptual": round(ring_p75, 4),
            "mean_luma_linear": round(ring_lin_mean, 4),
            "contrast_delta_perceptual": round(contrast_delta_perc, 4),
            "contrast_delta_linear": round(contrast_delta_lin, 4),
            "brighter_backdrop_fraction": round(brighter_backdrop_frac, 4),
        }
        dark_target_halo_high = (
            (contrast_delta_perc <= -0.15 and ring_perc_mean >= 0.32 and ring_perc_std <= 0.18)
            or (
                contrast_delta_perc <= -0.115
                and brighter_backdrop_frac >= 0.75
                and ring_perc_mean >= 0.22
                and ring_perc_std <= 0.12
            )
        )
        bright_target_halo_high = (
            contrast_delta_perc >= 0.20 and boundary_step >= 0.18 and ring_perc_std <= 0.15
        )
        if dark_target_halo_high or bright_target_halo_high:
            halo_risk = "high"
        elif abs(contrast_delta_perc) >= 0.10 or boundary_step >= 0.12:
            halo_risk = "moderate"
        else:
            halo_risk = "low"
    else:
        ring_p25 = perc_p50
        contrast_delta_perc = 0.0
        boundary_step = 0.0
        halo_risk = "low"
        backdrop_ring = {
            "available": False,
            "pixels": 0,
            "mean_luma_perceptual": 0.0,
            "std_luma_perceptual": 0.0,
            "p25_luma_perceptual": 0.0,
            "p50_luma_perceptual": 0.0,
            "p75_luma_perceptual": 0.0,
            "mean_luma_linear": 0.0,
            "contrast_delta_perceptual": 0.0,
            "contrast_delta_linear": 0.0,
            "brighter_backdrop_fraction": 0.0,
        }

    color_stats = _measure_patch_color(patch_u8, srgb=patch_srgb, lin=patch_lin)
    aligned_before_patch = (
        before_pixels[y0:y1, x0:x1]
        if before_pixels is not None and geometry_aligned and before_pixels.shape == pixels.shape
        else None
    )
    color_balance = measure_color_balance_shift(
        patch_u8,
        before_pixels=aligned_before_patch,
        color_grading=color_grading,
        before_color_grading=before_color_grading,
        raw_options=raw_options,
        before_raw_options=before_raw_options,
        goal=goal,
        question=question,
    )
    hue_bands = color_stats["hue_bands"]
    dominant_bands = [
        {"band": band_name, "fraction": info["fraction"], "mean_saturation": info["mean_saturation"]}
        for band_name, info in sorted(
            ((name, hue_bands[name]) for name in COLOR_KEYS if hue_bands[name]["fraction"] >= 0.03),
            key=lambda item: (-item[1]["fraction"], COLOR_KEYS.index(item[0])),
        )[:3]
    ]

    grid_region = nearest_grid_region(roi)
    suggested_edge_aware = halo_risk in ("high", "moderate")
    if ring_pixels > 0 and contrast_delta_perc <= -0.10:
        suggested_luma_min = 0.0
        midpoint = (perc_p95 + ring_p25) * 0.5 if ring_p25 > perc_p95 else perc_p95 + 0.04
        suggested_luma_max = round(min(1.0, max(0.12, min(perc_p95 + 0.04, midpoint))), 2)
    elif ring_pixels > 0 and contrast_delta_perc >= 0.12:
        suggested_luma_min = round(max(0.0, min(0.88, perc_p05 - 0.06)), 2)
        suggested_luma_max = 1.0
    else:
        suggested_luma_min = 0.0
        suggested_luma_max = 1.0
    suggested_luma_feather = 0.08 if halo_risk == "high" else (0.12 if halo_risk == "moderate" else 0.15)

    result: dict[str, Any] = {
        "box": [left, top, right, bottom],
        "rect_px": [x0, y0, x1, y1],
        "preview_size": [w, h],
        "pixels": int(roi_perc_y.size),
        "nearest_grid_region": grid_region,
        "luminance_linear": {
            "mean": round(roi_lin_mean, 4),
            "p05": round(lin_p05, 4),
            "p50": round(lin_p50, 4),
            "p95": round(lin_p95, 4),
        },
        "luminance_perceptual": {
            "mean": round(roi_perc_mean, 4),
            "p05": round(perc_p05, 4),
            "p50": round(perc_p50, 4),
            "p95": round(perc_p95, 4),
        },
        "channel_clipping": channel_clipping,
        "edge_contrast": {
            "internal_edge_mean": round(internal_edge_mean, 4),
            "internal_edge_p95": round(internal_edge_p95, 4),
            "boundary_luma_step": round(boundary_step, 4),
        },
        "backdrop_ring": backdrop_ring,
        "halo_risk": halo_risk,
        "lab_mean": color_stats["lab_mean"],
        "neutral_fraction": color_stats["neutral_fraction"],
        "color_balance": {
            "color_balance_kind": color_balance["color_balance_kind"],
            "dominant_cast": color_balance["dominant_cast"],
            "zones": color_balance["zones"],
            "neutral_gray": color_balance["neutral_gray"],
            "skin_tone": color_balance["skin_tone"],
        },
        "dominant_hue_bands": dominant_bands,
        "hue_bands": hue_bands,
        "mask_anchors": {
            "suggested_start": [left, top],
            "suggested_end": [right, bottom],
            "suggested_edge_aware": suggested_edge_aware,
            "suggested_luma_min": suggested_luma_min,
            "suggested_luma_max": suggested_luma_max,
            "suggested_luma_feather": suggested_luma_feather,
            "nearest_grid_region": grid_region,
        },
        "note": "Reduced SDR sRGB preview local measurements and mask anchor estimates; not RAW sensor headroom or semantic segmentation.",
    }
    if any(getattr(g, "active", False) for g in (local_gradients or ())):
        ms_diag = measure_local_mask_stack(
            pixels,
            local_gradients,
            composition=composition,
            distortion=distortion,
            source_size=source_size,
            global_exposure_ev=global_exposure_ev,
            roi=roi,
        )
        result["mask_stack"] = {
            "mask_stack_kind": ms_diag["mask_stack_kind"],
            "active_mask_count": ms_diag["active_mask_count"],
            "isolated_mask_count": ms_diag["isolated_mask_count"],
            "overlap_fraction": ms_diag["overlap_fraction"],
            "peak_positive_ev": ms_diag["peak_positive_ev"],
            "peak_negative_ev": ms_diag["peak_negative_ev"],
            "peak_overlap_positive_ev": ms_diag["peak_overlap_positive_ev"],
            "peak_combined_ev": ms_diag["peak_combined_ev"],
            "roi_stack": ms_diag.get("roi_stack"),
        }
    if before_pixels is not None and geometry_aligned and before_pixels.shape == pixels.shape:
        b_patch = before_pixels[y0:y1, x0:x1]
        b_srgb = b_patch.astype(np.float32) / 255.0
        b_lin = np.where(b_srgb <= 0.04045, b_srgb / 12.92, ((b_srgb + 0.055) / 1.055) ** 2.4)
        b_lin_y = 0.2126 * b_lin[..., 0] + 0.7152 * b_lin[..., 1] + 0.0722 * b_lin[..., 2]
        b_perc_y = np.power(np.clip(b_lin_y, 0.0, 1.0), np.float32(1.0 / 2.2))
        b_clip = measure_channel_clipping(b_patch)
        b_ceil = b_clip["display_ceiling_fraction"]
        b_floor = b_clip["display_floor_fraction"]
        result["before_delta"] = {
            "mean_luma_linear_delta": round(roi_lin_mean - float(b_lin_y.mean()), 4),
            "mean_luma_perceptual_delta": round(roi_perc_mean - float(b_perc_y.mean()), 4),
            "display_ceiling_delta": round(display_ceiling - b_ceil, 4),
            "all_channels_ceiling_delta": round(clip_stats["all_channels_ceiling_fraction"] - b_clip["all_channels_ceiling_fraction"], 4),
            "dual_channel_ceiling_delta": round(clip_stats["dual_channel_ceiling_fraction"] - b_clip["dual_channel_ceiling_fraction"], 4),
            "single_channel_ceiling_delta": round(clip_stats["single_channel_ceiling_fraction"] - b_clip["single_channel_ceiling_fraction"], 4),
            "display_floor_delta": round(display_floor - b_floor, 4),
            "all_channels_floor_delta": round(clip_stats["all_channels_floor_fraction"] - b_clip["all_channels_floor_fraction"], 4),
            "dual_channel_floor_delta": round(clip_stats["dual_channel_floor_fraction"] - b_clip["dual_channel_floor_fraction"], 4),
            "single_channel_floor_delta": round(clip_stats["single_channel_floor_fraction"] - b_clip["single_channel_floor_fraction"], 4),
            "all_channels_near_floor_delta": round(
                clip_stats["all_channels_near_floor_fraction"] - b_clip["all_channels_near_floor_fraction"], 4
            ),
            "neutral_shift_ab": color_balance["neutral_gray"].get("shift_ab", 0.0),
            "neutral_delta_a": color_balance["neutral_gray"].get("delta_a", 0.0),
            "neutral_delta_b": color_balance["neutral_gray"].get("delta_b", 0.0),
            "skin_shift_ab": color_balance["skin_tone"].get("shift_ab", 0.0),
            "skin_delta_a": color_balance["skin_tone"].get("delta_a", 0.0),
            "skin_delta_b": color_balance["skin_tone"].get("delta_b", 0.0),
            "midtone_shift_ab": color_balance["zones"]["midtones"].get("shift_ab", 0.0),
        }
    return result


def _render_roi_diagnostic_overlay(preview: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """Render a bounded <=768px read-only diagnostic overlay marking the target ROI and backdrop ring."""
    img = Image.fromarray(preview).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = box
    x0 = max(0, min(w - 1, int(math.floor(left * w))))
    y0 = max(0, min(h - 1, int(math.floor(top * h))))
    x1 = max(x0, min(w - 1, int(math.ceil(right * w)) - 1)) if w <= 3 else max(x0 + 1, min(w - 1, int(math.ceil(right * w))))
    y1 = max(y0, min(h - 1, int(math.ceil(bottom * h)) - 1)) if h <= 3 else max(y0 + 1, min(h - 1, int(math.ceil(bottom * h))))

    if w >= 4 and h >= 4:
        x0 = max(1, min(w - 2, x0))
        y0 = max(1, min(h - 2, y0))
        x1 = max(x0 + 1, min(w - 1, x1))
        y1 = max(y0 + 1, min(h - 1, y1))

    mx = max(2, int(round((x1 - x0) * 0.35)))
    my = max(2, int(round((y1 - y0) * 0.35)))
    ox0 = max(0, x0 - mx)
    oy0 = max(0, y0 - my)
    ox1 = min(w - 1, x1 + mx)
    oy1 = min(h - 1, y1 + my)
    if (ox0, oy0, ox1, oy1) != (x0, y0, x1, y1):
        for px in range(ox0, ox1, 8):
            draw.line([(px, oy0), (min(ox1, px + 4), oy0)], fill=(255, 205, 110), width=1)
            draw.line([(px, oy1), (min(ox1, px + 4), oy1)], fill=(255, 205, 110), width=1)
        for py in range(oy0, oy1, 8):
            draw.line([(ox0, py), (ox0, min(oy1, py + 4))], fill=(255, 205, 110), width=1)
            draw.line([(ox1, py), (ox1, min(oy1, py + 4))], fill=(255, 205, 110), width=1)

    if w >= 4 and h >= 4:
        draw.rectangle([x0 - 1, y0 - 1, min(w - 1, x1 + 1), min(h - 1, y1 + 1)], outline=(12, 16, 22), width=3)
    draw.rectangle([x0, y0, x1, y1], outline=(80, 225, 255), width=2 if min(w, h) >= 8 else 1)
    if w >= 32 and h >= 20:
        tag = "ROI"
        tx = max(2, min(w - 30, x0))
        ty = max(2, y0 - 14) if y0 >= 16 else min(h - 14, y0 + 2)
        draw.rectangle([tx, ty, min(w - 2, tx + 24), min(h - 2, ty + 12)], fill=(18, 22, 28))
        draw.text((tx + 3, ty + 1), tag, fill=(140, 225, 255))

    out = np.asarray(img, dtype=np.uint8)
    out.setflags(write=False)
    return out


def _handle_inspect_region_100pct(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.render_crop_100pct is None:
        return ToolResult("", "inspect_region_100pct", False,
                          {"error": "Native 100% crop inspection is unavailable in this environment."},
                          error="unavailable")
    x_norm = float(args["x_norm"])
    y_norm = float(args["y_norm"])
    size_px = int(args.get("size_px", 512))
    apply_edits = bool(args.get("apply_current_edits", True))
    patch, metrics = ctx.render_crop_100pct(x_norm, y_norm, size_px, apply_current_edits=apply_edits)
    image = ToolImage(f"100% native crop at ({x_norm:.2f}, {y_norm:.2f})", patch)
    ctx.inspected_100pct = True
    if math.hypot(x_norm - 0.5, y_norm - 0.5) >= 0.30:
        ctx.inspected_corner_100pct = True
    if len(ctx.inspected_crops) < 4:
        ctx.inspected_crops.append((image.label, image.pixels))
    return ToolResult("", "inspect_region_100pct", True,
                      {"x_norm": x_norm, "y_norm": y_norm, "apply_current_edits": apply_edits, **metrics},
                      images=(image,))


def _handle_inspect_raw_headroom(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.inspect_cfa is None:
        return ToolResult("", "inspect_raw_headroom", False,
                          {"error": "Raw Bayer CFA inspection is unavailable in this environment."},
                          error="unavailable")
    x_norm = float(args.get("x_norm", 0.5))
    y_norm = float(args.get("y_norm", 0.5))
    patch_px = int(args.get("patch_px", 64))
    stats = ctx.inspect_cfa(x_norm, y_norm, patch_px)
    return ToolResult("", "inspect_raw_headroom", True, stats)


def _handle_analyze_color_zones(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    region = args.get("region", "whole")
    return ToolResult("", "analyze_color_zones", True, analyze_color_zones(ctx.request.current_preview, region))


def _handle_inspect_region_diagnostics(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_box = args.get("box")
    source_kind = "explicit_box"
    if raw_box is None:
        raw_box = getattr(ctx.request, "roi", None)
        source_kind = "user_canvas_roi"
    if raw_box is None:
        return ToolResult(
            "",
            "inspect_region_diagnostics",
            False,
            {"error": "No box provided and no canvas region selected. Pass box=[left, top, right, bottom]."},
            error="missing_box",
        )
    try:
        roi = validate_coach_roi(raw_box)
    except ValueError as exc:
        return ToolResult("", "inspect_region_diagnostics", False, {"error": str(exc)}, error="invalid_box")
    assert roi is not None
    before_ev = EditValues.from_dict(ctx.request.before_parameters)
    curr_ev = EditValues.from_dict(ctx.request.parameters)
    include_before = bool(ctx.include_before)
    diag = analyze_region_diagnostics(
        ctx.request.current_preview,
        roi,
        before_pixels=ctx.request.before_preview if include_before else None,
        geometry_aligned=_aligned(before_ev, curr_ev),
        color_grading=curr_ev.color_grading,
        before_color_grading=before_ev.color_grading if include_before else None,
        raw_options=curr_ev.raw_options,
        before_raw_options=before_ev.raw_options if include_before else None,
        local_gradients=curr_ev.local_gradients,
        composition=curr_ev.composition,
        distortion=curr_ev.lens_corrections.distortion,
        source_size=ctx.request.source_size,
        global_exposure_ev=curr_ev.exposure_ev,
        goal=ctx.request.goal,
        question=getattr(ctx.request, "question", ""),
    )
    diag["source"] = source_kind
    images: tuple[ToolImage, ...] = ()
    if bool(args.get("include_overlay", False)):
        overlay_px = _render_roi_diagnostic_overlay(ctx.request.current_preview, roi)
        images = (
            ToolImage(
                f"Selected ROI [{roi[0]:.2f}, {roi[1]:.2f}, {roi[2]:.2f}, {roi[3]:.2f}] & backdrop ring",
                overlay_px,
            ),
        )
    return ToolResult("", "inspect_region_diagnostics", True, diag, images=images)


def _render_som_lighting_overlay(preview: np.ndarray, anchors: dict[str, Any]) -> np.ndarray:
    """Create a read-only Set-of-Mark numbered overlay for model visual grounding."""
    img = Image.fromarray(preview).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)

    # Subtle normalized grid ticks (0.2, 0.4, 0.6, 0.8) along edges
    grid_color = (165, 195, 225)
    for frac in (0.2, 0.4, 0.6, 0.8):
        gx = int(round(frac * (w - 1)))
        gy = int(round(frac * (h - 1)))
        for x in range(0, w, 12):
            draw.line([(x, gy), (min(w - 1, x + 5), gy)], fill=grid_color, width=1)
        for y in range(0, h, 12):
            draw.line([(gx, y), (gx, min(h - 1, y + 5))], fill=grid_color, width=1)

    sx = float(anchors.get("source_x", 0.5)) * (w - 1)
    sy = float(anchors.get("source_y", 0.15)) * (h - 1)
    candidates = anchors.get("subject_candidates") or ()
    target = anchors.get("lighting_target", {})
    palette = ((80, 225, 255), (255, 210, 90), (140, 240, 145), (255, 155, 200), (200, 175, 255))
    for idx, cand in enumerate(candidates):
        bbox = cand.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x0 = max(1, min(w - 2, int(round(float(bbox[0]) * (w - 1)))))
        y0 = max(1, min(h - 2, int(round(float(bbox[1]) * (h - 1)))))
        x1 = max(x0 + 2, min(w - 2, int(round(float(bbox[2]) * (w - 1)))))
        y1 = max(y0 + 2, min(h - 2, int(round(float(bbox[3]) * (h - 1)))))
        color = palette[idx % len(palette)]
        draw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(0, 0, 0), width=3)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        crest = cand.get("crest")
        if isinstance(crest, (list, tuple)) and len(crest) == 2:
            cx = int(round(float(crest[0]) * (w - 1)))
            cy = int(round(float(crest[1]) * (h - 1)))
            draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(255, 225, 95), outline=(0, 0, 0))
            if idx == 0 and target.get("source", "contrast") == "contrast":
                draw.line([(int(round(sx)), int(round(sy))), (cx, cy)], fill=(255, 225, 95), width=2)
        tag = f"[{cand.get('id', idx + 1)}]"
        tx = x0
        ty = max(2, y0 - 13)
        draw.rectangle([tx, ty, min(w - 2, tx + 24), min(h - 2, ty + 12)], fill=(18, 22, 28))
        draw.text((tx + 2, ty + 1), tag, fill=color)
    if target.get("source") == "selected_region":
        x0, y0, x1, y1 = _roi_pixel_bounds(preview.shape, target["bbox"])
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(0, 0, 0), width=3)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 255, 255), width=1)
        draw.text((x0 + 2, max(0, y0 - 13)), "ROI", fill="white", stroke_width=1, stroke_fill="black")

    out = np.asarray(img, dtype=np.uint8)
    out.setflags(write=False)
    return out


def _draw_mask_outline(
    draw: ImageDraw.ImageDraw,
    mask: Any,
    x_off: int,
    y_off: int,
    pw: int,
    ph: int,
    *,
    source_size: tuple[int, int] | None = None,
    composition: Composition | None = None,
    distortion: float = 0.0,
) -> None:
    color = (255, 200, 95) if mask.inverted else (80, 225, 255)
    dist = float(distortion or 0.0)
    use_composed = (
        composition is not None
        and source_size is not None
        and len(source_size) == 2
        and min(source_size) > 0
        and (
            getattr(composition, "angle", 0.0) != 0.0
            or getattr(composition, "crop", (0.0, 0.0, 1.0, 1.0)) != (0.0, 0.0, 1.0, 1.0)
            or dist != 0.0
        )
    )
    if use_composed:
        src_w, src_h = source_size
        out_w, out_h = output_size(source_size, composition)
        sx_scale = pw / max(1.0, float(out_w))
        sy_scale = ph / max(1.0, float(out_h))

        def _project_src(sx: float, sy: float) -> tuple[float, float] | None:
            mapped = source_point(
                (sx, sy), source_size, composition, inverse=True, distortion=dist
            )
            if mapped is None:
                return None
            return (x_off + mapped[0] * sx_scale, y_off + mapped[1] * sy_scale)

    if isinstance(mask, RadialGradient):
        if use_composed:
            cx = (mask.start[0] + mask.end[0]) * src_w / 2.0
            cy = (mask.start[1] + mask.end[1]) * src_h / 2.0
            rx = max(1e-3, abs(mask.end[0] - mask.start[0]) * src_w / 2.0)
            ry = max(1e-3, abs(mask.end[1] - mask.start[1]) * src_h / 2.0)
        else:
            cx = (mask.start[0] + mask.end[0]) * pw / 2.0
            cy = (mask.start[1] + mask.end[1]) * ph / 2.0
            rx = max(2.0, abs(mask.end[0] - mask.start[0]) * pw / 2.0)
            ry = max(2.0, abs(mask.end[1] - mask.start[1]) * ph / 2.0)
        rad = math.radians(mask.angle)
        ca, sa = math.cos(rad), math.sin(rad)
        pts = []
        steps = 48
        for k in range(steps + 1):
            th = (2.0 * math.pi * k) / steps
            lx = rx * math.cos(th)
            ly = ry * math.sin(th)
            # Inverse of gradients.gradient_weight's (ca*dx + sa*dy, -sa*dx + ca*dy).
            ex = cx + ca * lx - sa * ly
            ey = cy + sa * lx + ca * ly
            pts.append(_project_src(ex, ey) if use_composed else (x_off + ex, y_off + ey))
        for k in range(0, steps, 2):
            if pts[k] is not None and pts[k + 1] is not None:
                draw.line([pts[k], pts[k + 1]], fill=color, width=2)
    elif isinstance(mask, BrushMask):
        for stroke in mask.strokes:
            if stroke.erase or not stroke.points:
                continue
            pts = [(x_off + p[0] * pw, y_off + p[1] * ph) for p in stroke.points]
            if len(pts) == 1:
                px, py = pts[0]
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], outline=color, width=2)
            else:
                draw.line(pts, fill=color, width=2)
    elif use_composed:
        ax, ay = mask.start[0] * src_w, mask.start[1] * src_h
        bx, by = mask.end[0] * src_w, mask.end[1] * src_h
        segs = 32 if dist != 0.0 else 1
        pts = [_project_src(ax + (bx - ax) * (k / segs), ay + (by - ay) * (k / segs)) for k in range(segs + 1)]
        for k in range(segs):
            if pts[k] is not None and pts[k + 1] is not None:
                draw.line([pts[k], pts[k + 1]], fill=color, width=2)
    else:
        p0 = (x_off + mask.start[0] * pw, y_off + mask.start[1] * ph)
        p1 = (x_off + mask.end[0] * pw, y_off + mask.end[1] * ph)
        draw.line([p0, p1], fill=color, width=2)


def _render_single_trial_preview(
    trial: np.ndarray,
    new_masks: tuple[Any, ...],
    trial_index: int = 1,
    *,
    source_size: tuple[int, int] | None = None,
    composition: Composition | None = None,
    distortion: float = 0.0,
) -> np.ndarray:
    """Create a full <=768px TRIAL preview with optional mask outlines so models see fine tone/color clearly."""
    h, w = trial.shape[:2]
    t_img = Image.fromarray(trial).convert("RGB")
    scale = min(1.0, 768.0 / max(1, w, h))
    pw = max(16, min(768, int(round(w * scale))))
    ph = max(16, min(768, int(round(h * scale))))
    if (pw, ph) != (w, h):
        t_img = t_img.resize((pw, ph), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(t_img)
    tag = f"TRIAL #{int(trial_index)}"
    draw.rectangle([2, 2, 6 + len(tag) * 6, 15], fill=(16, 16, 16))
    draw.text((5, 3), tag, fill=(140, 220, 255))
    for mask in new_masks:
        if isinstance(mask, LinearGradient):
            _draw_mask_outline(
                draw,
                mask,
                0,
                0,
                pw,
                ph,
                source_size=source_size,
                composition=composition,
                distortion=distortion,
            )

    out = np.asarray(t_img, dtype=np.uint8)
    out.setflags(write=False)
    return out


def _render_trial_comparison_image(
    before: np.ndarray,
    trial: np.ndarray,
    new_masks: tuple[Any, ...],
) -> np.ndarray:
    """Create a bounded <=768px BEFORE | TRIAL diagnostic preview with mask outlines on TRIAL."""
    h, w = trial.shape[:2]
    b_img = Image.fromarray(before).convert("RGB")
    t_img = Image.fromarray(trial).convert("RGB")
    if b_img.size != (w, h):
        b_img = b_img.resize((w, h), Image.Resampling.BILINEAR)

    gap = 4
    # Compare total pixels within the <=768px ToolImage cap for vertical vs horizontal stack
    v_scale = min(1.0, 768.0 / max(1, w), (768.0 - gap) / max(1, 2 * h))
    h_scale = min(1.0, (768.0 - gap) / max(1, 2 * w), 768.0 / max(1, h))
    vertical = (v_scale >= h_scale)
    scale = v_scale if vertical else h_scale
    pw = max(16, min(760, int(round(w * scale))))
    ph = max(16, min(760, int(round(h * scale))))
    if vertical and 2 * ph + gap > 768:
        ph = (768 - gap) // 2
    if (not vertical) and 2 * pw + gap > 768:
        pw = (768 - gap) // 2

    b_panel = b_img.resize((pw, ph), Image.Resampling.LANCZOS)
    t_panel = t_img.resize((pw, ph), Image.Resampling.LANCZOS)
    canvas_w = pw if vertical else 2 * pw + gap
    canvas_h = 2 * ph + gap if vertical else ph
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))
    t_x, t_y = (0, ph + gap) if vertical else (pw + gap, 0)
    canvas.paste(b_panel, (0, 0))
    canvas.paste(t_panel, (t_x, t_y))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([2, 2, 54, 15], fill=(16, 16, 16))
    draw.text((5, 3), "BEFORE", fill=(220, 220, 220))
    draw.rectangle([t_x + 2, t_y + 2, t_x + 54, t_y + 15], fill=(16, 16, 16))
    draw.text((t_x + 5, t_y + 3), "TRIAL", fill=(140, 220, 255))
    for mask in new_masks:
        if isinstance(mask, LinearGradient):
            _draw_mask_outline(draw, mask, t_x, t_y, pw, ph)

    out = np.asarray(canvas, dtype=np.uint8)
    out.setflags(write=False)
    return out


def _handle_detect_lighting(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    anchors = analyze_scene_lighting(ctx.request.current_preview, ctx.request.question, ctx.request.goal,
                                     roi=validate_coach_roi(ctx.request.roi))
    if not anchors:
        return ToolResult("", "detect_scene_lighting_anchors", False,
                          {"error": "Preview has too little contrast or resolution for lighting anchors."},
                          error="insufficient_contrast")
    som_img = _render_som_lighting_overlay(ctx.request.current_preview, anchors)
    image = ToolImage("Scene lighting anchors & numbered subjects [1..N] (diagnostic overlay)", som_img)
    return ToolResult("", "detect_scene_lighting_anchors", True, anchors, images=(image,))


def _handle_build_lighting_rig(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    recipe = str(args.get("recipe", "spotlight"))
    direction = str(args.get("light_direction", "auto"))
    strength = str(args.get("strength", "moderate"))
    baseline = EditValues.from_dict(ctx.request.parameters)
    free_slots = 4 - len(baseline.local_gradients)
    if free_slots <= 0:
        return ToolResult("", "build_lighting_rig", False,
                          {"error": "All 4 local adjustment mask slots are already used."},
                          error="mask_capacity")
    roi = validate_coach_roi(ctx.request.roi)
    anchors = analyze_scene_lighting(ctx.request.current_preview, ctx.request.question, ctx.request.goal, roi=roi)
    candidates = anchors.get("subject_candidates") or []
    src = (float(anchors.get("source_x", 0.35)), float(anchors.get("source_y", 0.14)))
    is_dark = True
    chosen_id: int | None = None
    sky_backed = False
    subj_luma_p85 = None
    bg_luma_p25 = None
    suppress_falloff = False
    target_box = args.get("target_box")
    if target_box is not None:
        target_source = "target_box"
        bbox = [float(v) for v in target_box]
        if not (len(bbox) == 4 and 0.0 <= bbox[0] < bbox[2] <= 1.0 and 0.0 <= bbox[1] < bbox[3] <= 1.0):
            return ToolResult("", "build_lighting_rig", False,
                              {"error": "target_box must be [left, top, right, bottom] inside [0, 1]."},
                              error="invalid_box")
    else:
        req_id = args.get("subject_id")
        if req_id is not None:
            target_source = "subject_id"
            cand = next((c for c in candidates if c.get("id") == int(req_id)), None)
            if cand is None:
                return ToolResult("", "build_lighting_rig", False,
                                  {"error": f"subject_id={req_id} not found; valid IDs: {[c['id'] for c in candidates]}."},
                                  error="invalid_subject")
            chosen_id = int(req_id)
        else:
            cand = anchors.get("lighting_target")
            target_source = cand["source"] if cand else ("selected_region" if roi else "scene")
            if target_source == "contrast":
                chosen_id = int(candidates[0]["id"])
        if cand is not None:
            bbox = cand["bbox"]
            is_dark = bool(cand.get("is_dark_subject", True))
            sky_backed = bool(cand.get("sky_backed_silhouette", False))
            subj_luma_p85 = cand.get("subject_luma_p85")
            bg_luma_p25 = cand.get("backdrop_luma_p25")
            sp_override = cand.get("spotlight_override") if (target_source == "selected_region" and recipe == "spotlight") else None
            if isinstance(sp_override, dict):
                sky_backed = True
                subj_luma_p85 = sp_override.get("foreground_luma_p90", subj_luma_p85)
                bg_luma_p25 = sp_override.get("backdrop_luma_p25", bg_luma_p25)
                suppress_falloff = bool(sp_override.get("suppress_falloff", False))
        elif roi is not None:
            bbox = list(roi)
        else:
            tx = float(anchors.get("target_x", 0.5))
            ty = float(anchors.get("target_y", 0.5))
            bbox = [max(0.05, tx - 0.16), max(0.08, ty - 0.12), min(0.95, tx + 0.16), min(0.92, ty + 0.12)]
            is_dark = bool(anchors.get("mean_luma", 0.3) < 0.35)

    try:
        actions = build_overhead_spotlight_actions(
            bbox, src, is_dark_subject=is_dark, direction=direction,
            strength=strength, recipe=recipe, max_masks=free_slots,
            sky_backed_silhouette=sky_backed,
            subject_luma_p85=subj_luma_p85,
            backdrop_luma_p25=bg_luma_p25,
            suppress_falloff=suppress_falloff,
        )
    except (ValueError, MaskCapacityError) as exc:
        return ToolResult("", "build_lighting_rig", False, {"error": str(exc)}, error="invalid_rig")

    return ToolResult("", "build_lighting_rig", True, {
        "recipe": recipe,
        "subject_id": chosen_id,
        "target_source": target_source,
        "subject_box": bbox,
        "sky_backed_silhouette": sky_backed,
        "light_direction": direction,
        "strength": strength,
        "actions": actions,
        "suggested_workflow_checks": [
            {
                "region": "whole",
                "metric": "visual",
                "direction": "visual",
                "expectation": "Confirm overhead illumination peaks on the subject crest and rolls off naturally into the surrounding ground.",
            }
        ],
    })


def _handle_search_playbook(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.playbook is None:
        return ToolResult("", "search_editing_playbook", False,
                          {"error": "Playbook knowledge base is not configured."}, error="unavailable")
    query = args["query"]
    top_k = int(args.get("top_k", 3))
    hits = ctx.playbook.search(query, top_k=top_k)
    return ToolResult("", "search_editing_playbook", True, {"query": query, "matches": hits})


_STRUCTURAL_EDIT_FIELDS: tuple[str, ...] = (
    "base_rendering",
    "raw_options",
    "exposure_ev",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
    "vibrance",
    "saturation",
    "rgb_curve",
    "color_mixer",
    "color_grading",
    "local_gradients",
    "lens_corrections",
    "detail",
    "composition",
    "spots",
)


def summarize_snapshot_look(snapshot: EditSnapshot) -> str:
    """Return a concise structural summary of a snapshot without exposing paths or goal text."""
    values = snapshot.values
    parts: list[str] = []
    if values.base_rendering != "legacy_v1":
        parts.append("Base")
    if any(
        getattr(values, name) != 0.0
        for name in ("exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks")
    ):
        parts.append("Tone")
    if values.vibrance != 0.0 or values.saturation != 1.0:
        parts.append("Color")
    if values.rgb_curve != IDENTITY_CURVE:
        parts.append("Curve")
    if not values.color_mixer.neutral:
        parts.append("HSL")
    if not values.color_grading.is_identity:
        parts.append("Grading")
    if values.detail.active:
        parts.append("Detail")
    if values.lens_corrections.distortion != 0.0 or values.lens_corrections.vignetting_ev != 0.0 or values.lens_corrections.ca_red != 0.0 or values.lens_corrections.ca_blue != 0.0:
        parts.append("Lens")
    if values.composition.crop != (0.0, 0.0, 1.0, 1.0) or values.composition.angle != 0.0:
        parts.append("Crop")
    if values.raw_options != RawOptions():
        parts.append("WB")
    if values.local_gradients:
        n = len(values.local_gradients)
        parts.append(f"{n} mask" + ("s" if n != 1 else ""))
    if values.spots:
        n = len(values.spots)
        parts.append(f"{n} spot" + ("s" if n != 1 else ""))
    return " · ".join(parts) if parts else "Neutral defaults"


def build_inventory_snapshot(
    user_presets: tuple[EditPreset, ...] | list[EditPreset] = (),
    snapshots: tuple[EditSnapshot, ...] | list[EditSnapshot] = (),
    *,
    state: EditState | None = None,
    request: CoachRequest | None = None,
    scope: str = "all",
    include_builtin: bool = True,
    include_user: bool = True,
    max_items: int = 32,
) -> dict[str, Any]:
    """Build a sanitized, path-free, secret-free inventory of presets and active snapshots."""
    if scope not in ("all", "presets", "snapshots"):
        raise ValueError("scope must be 'all', 'presets', or 'snapshots'.")
    if type(include_builtin) is not bool or type(include_user) is not bool:
        raise ValueError("include_builtin and include_user must be booleans.")
    if type(max_items) is not int or not 1 <= max_items <= 64:
        raise ValueError("max_items must be an integer between 1 and 64.")

    lits = forbidden_trace_literals(state, request)
    validated_user = validate_presets(tuple(user_presets or ()))
    validated_snaps = validate_snapshots(tuple(snapshots or ()))
    current_values: EditValues | None = None
    if state is not None:
        current_values = state.values
    elif request is not None:
        current_values = EditValues.from_dict(request.parameters)
    compare_snap_id = getattr(state, "compare_snapshot_id", None) if state is not None else None

    def _clean_label(raw: str) -> str:
        return str(sanitize_trace_value(raw, forbidden_literals=lits))[:80]

    payload: dict[str, Any] = {"scope": scope}
    if scope in ("all", "presets"):
        builtins = builtin_presets()
        builtin_items = (
            [
                {
                    "id": item.id,
                    "name_en": preset_display_name(item, lang="en"),
                    "name_zh": preset_display_name(item, lang="zh"),
                    "description": preset_description(item, lang="en"),
                    "summary": preset_summary_text(item, lang="en"),
                    "base_rendering": item.values.base_rendering,
                    "has_white_balance": item.values.raw_options != RawOptions(),
                    "has_local_masks": bool(item.values.local_gradients),
                    "read_only": True,
                }
                for item in builtins[:max_items]
            ]
            if include_builtin
            else []
        )
        user_items = (
            [
                {
                    "index": idx,
                    "name": _clean_label(item.name),
                    "summary": preset_summary_text(item, lang="en"),
                    "base_rendering": item.values.base_rendering,
                    "has_white_balance": item.values.raw_options != RawOptions(),
                    "local_masks_count": len(item.values.local_gradients),
                }
                for idx, item in enumerate(validated_user[:max_items], start=1)
            ]
            if include_user
            else []
        )
        payload["presets"] = {
            "builtin_count": len(builtins),
            "user_count": len(validated_user),
            "user_capacity": MAX_PRESETS,
            "user_truncated": bool(include_user and len(validated_user) > max_items),
            "builtin": builtin_items,
            "user": user_items,
            "ui_boundary_note": (
                "Read-only inventory; apply, save, rename, delete, import, or export presets manually in Edit -> Presets."
            ),
        }

    if scope in ("all", "snapshots"):
        compare_name = ""
        snap_items: list[dict[str, Any]] = []
        for idx, snap in enumerate(validated_snaps, start=1):
            is_cmp = bool(compare_snap_id and snap.id == compare_snap_id)
            clean_name = _clean_label(snap.name)
            if is_cmp:
                compare_name = clean_name
            if idx <= max_items:
                diff_fields = (
                    [
                        field
                        for field in _STRUCTURAL_EDIT_FIELDS
                        if getattr(snap.values, field) != getattr(current_values, field)
                    ]
                    if current_values is not None
                    else []
                )
                snap_items.append({
                    "index": idx,
                    "name": clean_name,
                    "summary": summarize_snapshot_look(snap),
                    "base_rendering": snap.values.base_rendering,
                    "matches_current": (len(diff_fields) == 0) if current_values is not None else False,
                    "is_compare_target": is_cmp,
                    "diff_fields": diff_fields,
                })
        payload["snapshots"] = {
            "count": len(validated_snaps),
            "capacity": MAX_SNAPSHOTS,
            "truncated": len(validated_snaps) > max_items,
            "compare_active": bool(compare_name),
            "compare_snapshot_name": compare_name,
            "items": snap_items,
            "ui_boundary_note": (
                "Read-only inventory; create, restore, rename, delete, or compare snapshots manually in History -> Snapshots."
            ),
        }

    cleaned = sanitize_trace_value(payload, forbidden_literals=lits)
    assert isinstance(cleaned, dict)
    return cleaned


def _handle_inspect_presets_and_snapshots(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    payload = build_inventory_snapshot(
        ctx.user_presets,
        ctx.snapshots,
        state=ctx.state,
        request=ctx.request,
        scope=str(args.get("scope", "all")),
        include_builtin=bool(args.get("include_builtin", True)),
        include_user=bool(args.get("include_user", True)),
        max_items=int(args.get("max_items", 32)),
    )
    return ToolResult("", "inspect_presets_and_snapshots", True, payload)


def _is_finite_num(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _mask_bounds_error(
    mask_name: str,
    field: str,
    message: str,
    expected_range: list[float],
) -> dict[str, Any]:
    return {
        "error": message,
        "code": "mask_bounds",
        "mask_name": mask_name,
        "invalid_field": field,
        "expected_range": expected_range,
        "recovery_hint": (
            "Pass normalized preview coordinates in [0.0, 1.0] (for example, inspect_region_diagnostics "
            "or detect_scene_lighting_anchors returns normalized coordinates; radial angle is in [-90, 90])."
        ),
    }


def _guard_and_coerce_mask_actions(
    raw_actions: list[Any],
) -> tuple[list[Any], list[str], dict[str, Any] | None]:
    """Reject grossly out-of-bounds mask geometry/coordinates and coerce mild overshoots cleanly."""
    coerced_actions: list[Any] = []
    notes: list[str] = []
    for idx, item in enumerate(raw_actions):
        if not isinstance(item, dict) or item.get("operation") != "create_mask":
            coerced_actions.append(item)
            continue
        cloned = dict(item)
        mask_name = str(cloned.get("name") or f"Mask #{idx + 1}")[:40]
        kind = cloned.get("kind")

        points: dict[str, list[float]] = {}
        for pt_field in ("start", "end"):
            raw_pt = cloned.get(pt_field)
            if (
                not isinstance(raw_pt, (list, tuple))
                or len(raw_pt) != 2
                or not all(_is_finite_num(v) for v in raw_pt)
            ):
                return (
                    raw_actions,
                    [],
                    _mask_bounds_error(
                        mask_name,
                        pt_field,
                        f"Local mask '{mask_name}' {pt_field} must be a finite [x, y] pair in [0.0, 1.0].",
                        [0.0, 1.0],
                    ),
                )
            vals = [float(raw_pt[0]), float(raw_pt[1])]
            if any(v < -0.25 or v > 1.25 for v in vals):
                return (
                    raw_actions,
                    [],
                    _mask_bounds_error(
                        mask_name,
                        pt_field,
                        f"Local mask '{mask_name}' {pt_field}={vals} is outside valid normalized [0.0, 1.0] coordinates.",
                        [0.0, 1.0],
                    ),
                )
            clamped = [round(max(0.0, min(1.0, v)), 4) for v in vals]
            if clamped != vals:
                cloned[pt_field] = clamped
                notes.append(f"{mask_name}.{pt_field} clamped {vals} -> {clamped}")
            points[pt_field] = clamped if clamped != vals else vals

        sx, sy = points["start"]
        ex, ey = points["end"]
        if kind == "linear":
            if math.hypot(ex - sx, ey - sy) < 0.01:
                return (
                    raw_actions,
                    [],
                    _mask_bounds_error(
                        mask_name,
                        "start/end",
                        f"Local linear mask '{mask_name}' collapsed inside [0.0, 1.0] (span < 0.01).",
                        [0.0, 1.0],
                    ),
                )
        elif kind == "radial":
            if abs(ex - sx) < 0.01 or abs(ey - sy) < 0.01:
                return (
                    raw_actions,
                    [],
                    _mask_bounds_error(
                        mask_name,
                        "start/end",
                        f"Local radial mask '{mask_name}' bounding box collapsed inside [0.0, 1.0] (span < 0.01).",
                        [0.0, 1.0],
                    ),
                )

        for luma_field in ("luma_min", "luma_max", "luma_feather"):
            if luma_field not in cloned:
                continue
            raw_val = cloned[luma_field]
            if not _is_finite_num(raw_val):
                return (
                    raw_actions,
                    [],
                    _mask_bounds_error(
                        mask_name,
                        luma_field,
                        f"Local mask '{mask_name}' {luma_field} must be a finite number in [0.0, 1.0].",
                        [0.0, 1.0],
                    ),
                )
            fval = float(raw_val)
            if fval < -0.25 or fval > 1.25:
                return (
                    raw_actions,
                    [],
                    _mask_bounds_error(
                        mask_name,
                        luma_field,
                        f"Local mask '{mask_name}' {luma_field}={fval:g} is outside [0.0, 1.0].",
                        [0.0, 1.0],
                    ),
                )
            if fval < 0.0 or fval > 1.0:
                cval = round(max(0.0, min(1.0, fval)), 4)
                cloned[luma_field] = cval
                notes.append(f"{mask_name}.{luma_field} clamped {fval:g} -> {cval:g}")

        lmin = float(cloned.get("luma_min", 0.0))
        lmax = float(cloned.get("luma_max", 1.0))
        if lmin > lmax:
            cloned["luma_min"] = round(lmax, 4)
            cloned["luma_max"] = round(lmin, 4)
            notes.append(f"{mask_name} swapped inverted luma_min/luma_max -> {cloned['luma_min']:g}..{cloned['luma_max']:g}")

        if kind == "linear":
            for lin_field in ("angle", "feather"):
                if lin_field in cloned:
                    raw_lin = cloned[lin_field]
                    if not _is_finite_num(raw_lin):
                        return (
                            raw_actions,
                            [],
                            _mask_bounds_error(
                                mask_name,
                                lin_field,
                                f"Local linear mask '{mask_name}' {lin_field} must be finite.",
                                [0.0, 0.0],
                            ),
                        )
                    if float(raw_lin) != 0.0:
                        cloned[lin_field] = 0.0
                        notes.append(f"{mask_name}.{lin_field} coerced to 0.0 for linear mask")
        elif kind == "radial":
            if "feather" in cloned:
                raw_f = cloned["feather"]
                if not _is_finite_num(raw_f):
                    return (
                        raw_actions,
                        [],
                        _mask_bounds_error(
                            mask_name,
                            "feather",
                            f"Local mask '{mask_name}' feather must be finite in [0.0, 1.0].",
                            [0.0, 1.0],
                        ),
                    )
                f_val = float(raw_f)
                if f_val < -0.25 or f_val > 1.25:
                    return (
                        raw_actions,
                        [],
                        _mask_bounds_error(
                            mask_name,
                            "feather",
                            f"Local mask '{mask_name}' feather={f_val:g} is outside [0.0, 1.0].",
                            [0.0, 1.0],
                        ),
                    )
                if f_val < 0.0 or f_val > 1.0:
                    c_f = round(max(0.0, min(1.0, f_val)), 4)
                    cloned["feather"] = c_f
                    notes.append(f"{mask_name}.feather clamped {f_val:g} -> {c_f:g}")
            if "angle" in cloned:
                raw_ang = cloned["angle"]
                if not _is_finite_num(raw_ang):
                    return (
                        raw_actions,
                        [],
                        _mask_bounds_error(
                            mask_name,
                            "angle",
                            f"Local mask '{mask_name}' angle must be finite in [-90, 90].",
                            [-90.0, 90.0],
                        ),
                    )
                ang_val = float(raw_ang)
                if ang_val < -110.0 or ang_val > 110.0:
                    return (
                        raw_actions,
                        [],
                        _mask_bounds_error(
                            mask_name,
                            "angle",
                            f"Local mask '{mask_name}' angle={ang_val:g} is outside [-90, 90] degrees.",
                            [-90.0, 90.0],
                        ),
                    )
                if ang_val < -90.0 or ang_val > 90.0:
                    c_ang = round(max(-90.0, min(90.0, ang_val)), 2)
                    cloned["angle"] = c_ang
                    notes.append(f"{mask_name}.angle clamped {ang_val:g} -> {c_ang:g}")

        coerced_actions.append(cloned)
    return coerced_actions, notes, None


def _handle_propose_trial(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.render_trial is None:
        return ToolResult("", "propose_and_preview_trial", False,
                          {"error": "Trial renderer is unavailable."}, error="unavailable")
    if ctx.trial_count >= ctx.max_trials:
        return ToolResult("", "propose_and_preview_trial", False,
                          {"error": f"Per-run trial render limit ({ctx.max_trials}) reached. Deliver your final answer."},
                          error="trial_limit")
    raw_actions = args["actions"]
    if len(raw_actions) > 18:
        return ToolResult("", "propose_and_preview_trial", False,
                          {"error": "Reduce the proposal to at most eighteen explicit adjustments for one objective."},
                          error="too_many_actions")
    coerced_actions, mask_coercions, mask_error = _guard_and_coerce_mask_actions(raw_actions)
    if mask_error is not None:
        return ToolResult("", "propose_and_preview_trial", False, mask_error, error="mask_bounds")
    try:
        plan = parse_plan(args["workflow"])
    except ValueError as exc:
        return ToolResult("", "propose_and_preview_trial", False, {
            "error": str(exc), "validation_field": "workflow", "validation_reason": "workflow_rules",
        }, error="invalid_proposal")
    try:
        baseline = EditValues.from_dict(ctx.request.parameters)
        actions = resolve_actions(coerced_actions, baseline, ctx.request.source_size)
    except CoachActionValueError as exc:
        return ToolResult("", "propose_and_preview_trial", False, {
            "error": str(exc), "validation_field": exc.path, "validation_reason": exc.reason,
        }, error="invalid_proposal")
    except (ValueError, MaskCapacityError) as exc:
        return ToolResult("", "propose_and_preview_trial", False, {
            "error": str(exc), "validation_field": "actions", "validation_reason": "action_rules",
        }, error="invalid_proposal")
    if not actions and plan.decision == "recommend":
        return ToolResult("", "propose_and_preview_trial", False,
                          {"error": "Proposed actions produced no parameter change against current state."},
                          error="no_op")
    candidate_ev = values_after_action(baseline, actions[0]) if actions else baseline
    advisory_conflicts: list[dict[str, Any]] = []
    if candidate_ev is not None:
        detected_conflicts = detect_action_conflicts(coerced_actions, baseline, candidate_ev)
        blocking_conflicts = [c for c in detected_conflicts if c.severity == "block"]
        advisory_conflicts = [c.to_dict() for c in detected_conflicts if c.severity == "warn"]
        if blocking_conflicts:
            repair_txt = format_action_conflict_guidance(blocking_conflicts)
            return ToolResult(
                "",
                "propose_and_preview_trial",
                False,
                {
                    "error": blocking_conflicts[0].message,
                    "code": "action_conflict",
                    "validation_field": "actions",
                    "validation_reason": blocking_conflicts[0].code,
                    "conflict_codes": list(dict.fromkeys(c.code for c in blocking_conflicts)),
                    "conflicts": [c.to_dict() for c in blocking_conflicts],
                    "repair_guidance": repair_txt,
                },
                error="action_conflict",
            )
    report, metrics_delta = evaluate_trial_candidate(
        ctx.request, plan, actions, ctx.render_trial,
        cancel=ctx.cancel, allow_detail=ctx.inspected_100pct, allow_ca=ctx.inspected_corner_100pct,
    )
    score = report.score or score_trial_candidate(
        report, metrics_delta, plan=plan, goal=ctx.request.goal, question=getattr(ctx.request, "question", ""),
    )
    rendered_attempted = report.trial_preview is not None or "render_error" in metrics_delta.get("failed_checks", ())
    if rendered_attempted:
        ctx.trial_count += 1
        candidate = TrialCandidate(
            trial_index=ctx.trial_count,
            actions=actions,
            plan=plan,
            report=report,
            metrics_delta=metrics_delta,
            score=score,
            action_label=actions[0].label if actions else "",
            rendered=report.trial_preview is not None,
        )
        comparison = ctx.trial_ledger.record(candidate)
    else:
        comparison = None
    best_cand = ctx.trial_ledger.best()
    ctx.last_trial = (actions, plan, report)
    ctx.best_trial = (best_cand.actions, best_cand.plan, best_cand.report) if best_cand is not None else None
    reflexion = build_reflexion_prompt_summary(report, metrics_delta, score=score, comparison=comparison)
    if mask_coercions:
        reflexion["warnings"] = [*reflexion.get("warnings", ()), *(f"Mask coerced: {n}" for n in mask_coercions)]
        reflexion["guidance"] = (
            f"{reflexion.get('guidance', '')} Mask coordinates/ranges were clamped to valid bounds — "
            "copy coerced_actions into your final JSON actions."
        ).strip()
    record = {
        "trial_index": ctx.trial_count,
        "rendered": rendered_attempted,
        "can_apply": report.can_apply,
        "status": report.status,
        "score": score.to_dict(),
        "comparison": comparison,
        "best_trial_index": best_cand.trial_index if best_cand is not None else None,
        "ledger_count": len(ctx.trial_ledger),
        "metrics_delta": metrics_delta,
        "checks": [
            {"region": c.check.region, "metric": c.check.metric, "direction": c.check.direction,
             "verdict": c.verdict, "before": c.before, "after": c.after}
            for c in report.checks
        ],
        "action_label": actions[0].label if actions else "",
        "reflexion": reflexion,
    }
    if isinstance(metrics_delta.get("curve_grounding"), dict):
        record["curve_grounding"] = metrics_delta["curve_grounding"]
    if isinstance(metrics_delta.get("shadow_grounding"), dict):
        record["shadow_grounding"] = metrics_delta["shadow_grounding"]
    if isinstance(metrics_delta.get("color_balance_grounding"), dict):
        record["color_balance_grounding"] = metrics_delta["color_balance_grounding"]
    if isinstance(metrics_delta.get("mask_stack_grounding"), dict):
        record["mask_stack_grounding"] = metrics_delta["mask_stack_grounding"]
    if mask_coercions:
        record["mask_coercions"] = list(mask_coercions)
        record["coerced_actions"] = coerced_actions
    if advisory_conflicts:
        record["action_conflict_warnings"] = advisory_conflicts
    ctx.trial_history.append(record)
    images: tuple[ToolImage, ...] = ()
    if report.trial_preview is not None:
        baseline = EditValues.from_dict(ctx.request.parameters)
        old_ids = {g.id for g in baseline.local_gradients}
        new_masks: tuple[Any, ...] = ()
        if actions:
            candidate = actions[0].new_value
            if isinstance(actions[0].changes, tuple):
                for key, val in actions[0].changes:
                    if key == "local_gradients":
                        candidate = val
                        break
            if isinstance(candidate, tuple):
                new_masks = tuple(g for g in candidate if getattr(g, "id", None) not in old_ids)
        trial_img = _render_single_trial_preview(
            report.trial_preview,
            new_masks,
            ctx.trial_count,
            source_size=ctx.request.source_size,
            composition=candidate_ev.composition if candidate_ev is not None else baseline.composition,
            distortion=candidate_ev.lens_corrections.distortion if candidate_ev is not None else baseline.lens_corrections.distortion,
        )
        images = (ToolImage(
            f"Rendered trial #{ctx.trial_count} preview (full 768px — compare with initial Before preview; not applied)",
            trial_img,
        ),)
    return ToolResult("", "propose_and_preview_trial", True, record, images=images)


ToolHandler = Callable[[dict[str, Any], ToolContext], ToolResult]


class ToolRegistry:
    """Validated, read-only tool registry shared by AgentRuntime and MCP Server."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[ToolSpec, ToolHandler]] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        if not spec.read_only:
            raise ValueError("Only read-only or sandbox trial tools may be registered.")
        self._entries[spec.name] = (spec, handler)

    def get(self, name: str) -> ToolSpec | None:
        entry = self._entries.get(name)
        return entry[0] if entry else None

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(spec for spec, _ in self._entries.values())

    def json_schemas(self) -> list[dict[str, Any]]:
        return [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in self.specs()]

    def execute(self, call: ToolCall, ctx: ToolContext) -> ToolResult:
        if ctx.cancel.is_set():
            raise CancelledError()
        if call.malformed_arguments:
            return ToolResult(call.call_id, call.name, False, {
                "error": "Malformed tool arguments. Resend one valid JSON object with double-quoted keys.",
                "validation_field": "arguments",
                "validation_reason": "malformed_json",
            }, error="invalid_arguments")
        entry = self._entries.get(call.name)
        if entry is None:
            return ToolResult(call.call_id, call.name, False,
                              {"error": f"Unknown tool '{call.name}'."}, error="unknown_tool")
        spec, handler = entry
        try:
            validated = validate_tool_arguments(spec, call.arguments)
        except _ToolArgumentError as exc:
            return ToolResult(call.call_id, call.name, False, {
                "error": str(exc),
                "validation_field": exc.path.removeprefix(spec.name + "."),
                "validation_reason": exc.reason,
            }, error="invalid_arguments")
        try:
            result = handler(validated, ctx)
            return ToolResult(call.call_id, call.name, result.ok, result.payload, result.images, result.error)
        except CancelledError:
            raise
        except ValueError as exc:
            return ToolResult(call.call_id, call.name, False, {"error": str(exc)}, error="tool_error")
        except Exception:
            return ToolResult(call.call_id, call.name, False,
                              {"error": "Tool execution failed safely without modifying edit state."},
                              error="tool_error")


def build_default_tool_registry(*, include_trial: bool = True) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="inspect_region_100pct",
        description=(
            "Render and return an actual 1:1 native-scale RGB crop (up to 512x512) at normalized "
            "(x_norm, y_norm) coordinates plus sharpness/noise/clipping metrics. Required before proposing "
            "Detail (sharpening or noise reduction) or lateral chromatic aberration (ca_red/ca_blue) edits."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x_norm": {"type": "number", "minimum": 0.0, "maximum": 1.0,
                           "description": "Horizontal center in [0, 1] of current preview."},
                "y_norm": {"type": "number", "minimum": 0.0, "maximum": 1.0,
                           "description": "Vertical center in [0, 1] of current preview."},
                "size_px": {"type": "integer", "minimum": 128, "maximum": 512,
                            "description": "Square crop edge in source pixels (128..512)."},
                "apply_current_edits": {"type": "boolean",
                                        "description": "True to inspect current edited render, False for baseline."},
            },
            "required": ["x_norm", "y_norm"],
            "additionalProperties": False,
        },
    ), _handle_inspect_region_100pct)

    registry.register(ToolSpec(
        name="inspect_raw_headroom",
        description=(
            "Read-only Bayer sensor CFA headroom and clipping check on the source RAW file, plus local "
            "neutral-patch uniformity metrics around (x_norm, y_norm)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x_norm": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "y_norm": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "patch_px": {"type": "integer", "minimum": 16, "maximum": 128},
            },
            "required": [],
            "additionalProperties": False,
        },
    ), _handle_inspect_raw_headroom)

    registry.register(ToolSpec(
        name="analyze_color_zones",
        description=(
            "Measure 8-band HSL hue distribution (matching Color Mixer bands) and approximate CIELAB "
            "color cast statistics on a preview region."
        ),
        parameters={
            "type": "object",
            "properties": {
                "region": {"type": "string", "enum": list(REGIONS)},
            },
            "required": [],
            "additionalProperties": False,
        },
    ), _handle_analyze_color_zones)

    registry.register(ToolSpec(
        name="inspect_region_diagnostics",
        description=(
            "Measure quantitative local metrics on a normalized [left, top, right, bottom] ROI "
            "(defaults to the user's canvas selected_region when box is omitted): linear & perceptual "
            "luminance quantiles (p05/p50/p95), per-channel R/G/B vs all-channel neutral clipping and "
            "shadow near-black/floor crush (distinguishing single-channel highlight saturation or deep "
            "blue-hour/warm split-tone shadows with surviving channels from all-channel blowout or blocked blacks), "
            "edge contrast, surrounding backdrop contrast delta & halo risk, 3-zone color balance / neutral-gray / "
            "skin-band cast diagnostics, local mask stack overlap/isolation, dominant hue bands, and recommended local mask luma_min/luma_max/edge_aware anchors."
        ),
        parameters={
            "type": "object",
            "properties": {
                "box": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Normalized [left, top, right, bottom] box in [0, 1]; omit to inspect the user's selected_region.",
                },
                "include_overlay": {
                    "type": "boolean",
                    "description": "If True, attach a read-only preview image marking the ROI and surrounding backdrop ring.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    ), _handle_inspect_region_diagnostics)

    registry.register(ToolSpec(
        name="detect_scene_lighting_anchors",
        description=(
            "Measure horizon/ridge profile, brightest sky/horizon source direction, and numbered [1..N] "
            "foreground subject candidates with upper crest coordinates, plus a diagnostic Set-of-Mark "
            "image overlay and ready-to-use spotlight/sunbeam recipes."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    ), _handle_detect_lighting)

    registry.register(ToolSpec(
        name="build_lighting_rig",
        description=(
            "Construct a geometry-accurate, multi-mask 3D lighting rig (e.g., an overhead key beam anchored "
            "to the subject's upper crest plus an inverted ambient falloff mask) that returns ready-to-use "
            "ACTION_SCHEMA create_mask items for propose_and_preview_trial. Omit subject_id and target_box "
            "to use the user's selected region. Numbered subjects are contrast candidates, not identities."
        ),
        parameters={
            "type": "object",
            "properties": {
                "recipe": {
                    "type": "string",
                    "enum": ["spotlight", "sunbeam", "window_light", "rim_backlight", "mountain_beam"],
                },
                "subject_id": {"type": "integer", "minimum": 1, "maximum": 5},
                "target_box": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "light_direction": {
                    "type": "string",
                    "enum": ["auto", "overhead", "top_left", "top_right"],
                },
                "strength": {
                    "type": "string",
                    "enum": ["subtle", "moderate", "dramatic"],
                },
            },
            "required": ["recipe"],
            "additionalProperties": False,
        },
    ), _handle_build_lighting_rig)

    registry.register(ToolSpec(
        name="search_editing_playbook",
        description=(
            "Search PhotoCoach's grounded editing playbook for pipeline-exact tonal, color, lighting, "
            "and detail recipes matching a photo issue or goal."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 300},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ), _handle_search_playbook)

    registry.register(ToolSpec(
        name="inspect_presets_and_snapshots",
        description=(
            "Read-only inventory of curated starter look presets, saved user presets, and active photo snapshots."
        ),
        parameters={
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["all", "presets", "snapshots"]},
                "include_builtin": {"type": "boolean"},
                "include_user": {"type": "boolean"},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 64},
            },
            "required": [],
            "additionalProperties": False,
        },
    ), _handle_inspect_presets_and_snapshots)

    if include_trial:
        registry.register(ToolSpec(
            name="propose_and_preview_trial",
            description=(
                "Run a non-mutating sandbox trial render of up to 18 coordinated adjustments with explicit "
                "verification checks (measuring luminance deltas, per-channel vs neutral clipping, per-channel "
                "vs near-black shadow crush, 3-way color grading & neutral/skin balance shift, local mask stack overfill/bleed/isolation, "
                "and RGB curve monotonicity/endpoint/midtone-slope grounding). "
                "Returns measured deltas and the actual rendered trial preview image for visual self-critique before finalizing."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "actions": ACTION_SCHEMA,
                    "workflow": PLAN_SCHEMA,
                },
                "required": ["actions", "workflow"],
                "additionalProperties": False,
            },
            consumes_trial=True,
        ), _handle_propose_trial)

    return registry
