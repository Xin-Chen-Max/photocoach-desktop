"""Pure-NumPy local-mask lighting stack overfill, feather, and halo grounding.

Depends only on core geometry/mask/state modules and coach_grounding leaf
helpers. Defers `from .coach import validate_coach_roi` inside
`measure_local_mask_stack` to avoid circular imports with coach.py.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .coach_grounding import _finite_float, _pixels, _roi_pixel_bounds
from .composition import Composition
from .gradients import (
    BrushMask,
    LinearGradient,
    RadialGradient,
    RenderGeometry,
    effective_mask_weight,
    gradient_weight,
)
from .state import EditValues


MASK_STACK_KINDS = (
    "none",
    "clean",
    "isolated_stack",
    "stack_overfill",
    "backdrop_halo_bleed",
    "isolation_guard_dropped",
    "feather_too_hard",
)
MASK_STACK_ISSUE_KINDS = (
    "stack_overfill",
    "backdrop_halo_bleed",
    "isolation_guard_dropped",
    "feather_too_hard",
)
BACKDROP_BLEED_KINDS = (
    "none",
    "bright_backdrop",
    "low_luma_backdrop",
    "both",
)
MASK_STACK_OVERLAP_FRACTION_MIN = 0.015
MASK_STACK_OVERFILL_EV_WARN = 1.35
MASK_STACK_OVERFILL_EFF_EV_WARN = 1.55
MASK_STACK_GLOBAL_COMBINED_EV_WARN = 1.85
MASK_STACK_OVERDARK_EV_WARN = -1.60
MASK_BACKDROP_LIFT_WARN = 0.045
MASK_BACKDROP_RATIO_LIFT_WARN = 0.025
MASK_BACKDROP_P90_LIFT_WARN = 0.075
MASK_DARK_BACKDROP_LUMA_MAX = 0.28
MASK_ISOLATION_CONTRAST_MIN = 0.10


def _preview_perceptual_luma(pixels: np.ndarray) -> np.ndarray:
    """Compute perceptual Rec.709 luminance [0, 1] matching gradients.perceptual_luma_guide."""
    srgb = pixels.astype(np.float32) / np.float32(255.0)
    lin = np.where(
        srgb <= np.float32(0.04045),
        srgb / np.float32(12.92),
        np.power((srgb + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    )
    lin_y = (
        np.float32(0.2126) * lin[..., 0]
        + np.float32(0.7152) * lin[..., 1]
        + np.float32(0.0722) * lin[..., 2]
    )
    return np.power(np.clip(lin_y, np.float32(0.0), np.float32(1.0)), np.float32(1.0 / 2.2))


def _mask_kind_name(mask: LinearGradient) -> str:
    if isinstance(mask, BrushMask):
        return "brush"
    if isinstance(mask, RadialGradient):
        return "radial"
    return "linear"


def _detect_mask_backdrop_bleed(
    before_px: np.ndarray,
    after_px: np.ndarray,
    spatial_w: np.ndarray,
    mask: LinearGradient | None,
    *,
    l0: np.ndarray,
    l1: np.ndarray,
    grad: np.ndarray,
    b_f: np.ndarray,
    a_f: np.ndarray,
    eff_w: np.ndarray | None = None,
    allow_dark_backdrop: bool = True,
) -> tuple[bool, str, float]:
    """Detect smooth bright-backdrop or low-luma backdrop halo bleed for a mask or combined stack."""
    h, w = before_px.shape[:2]
    if h < 12 or w < 12 or after_px.shape != before_px.shape:
        return False, "none", 0.0
    region = spatial_w >= np.float32(0.25)
    region_count = int(np.count_nonzero(region))
    if region_count < 32:
        return False, "none", 0.0

    core = spatial_w >= np.float32(0.65)
    if int(np.count_nonzero(core)) < 16:
        core = spatial_w >= np.float32(0.50)
    core_mean = float(l0[core].mean()) if int(np.count_nonzero(core)) >= 16 else float(l0[region].mean())

    outer = (spatial_w >= np.float32(0.05)) & (spatial_w < np.float32(0.35))
    if int(np.count_nonzero(outer)) < 24:
        ys, xs = np.nonzero(region)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        pad_x = max(2, int(round((x1 - x0 + 1) * 0.35)))
        pad_y = max(2, int(round((y1 - y0 + 1) * 0.35)))
        oy0, oy1 = max(0, y0 - pad_y), min(h, y1 + 1 + pad_y)
        ox0, ox1 = max(0, x0 - pad_x), min(w, x1 + 1 + pad_x)
        outer_box = np.zeros_like(region, dtype=bool)
        outer_box[oy0:oy1, ox0:ox1] = True
        outer = outer_box & (~region)
    outer_mean = float(l0[outer].mean()) if int(np.count_nonzero(outer)) >= 16 else core_mean

    p30 = float(np.percentile(l0[region], 30))
    bright_fired = False
    bright_lift_val = 0.0
    is_single_pos_radial = isinstance(mask, RadialGradient) and not mask.inverted
    check_bright = (
        (core_mean <= outer_mean + 0.08)
        if is_single_pos_radial
        else (outer_mean >= core_mean + 0.08)
    )
    if check_bright:
        smooth_bg = region & (grad < np.float32(0.035)) & (l0 > np.float32(p30 + 0.05))
        if int(np.count_nonzero(smooth_bg)) >= max(24, int(0.08 * region_count)):
            bg_eff_active = True if eff_w is None else float(eff_w[smooth_bg].mean()) >= 0.12
            dark_subj = region & (l0 <= np.float32(p30 + 0.03))
            bg_lift = float((l1 - l0)[smooth_bg].mean())
            out_bright = (spatial_w < np.float32(0.05)) & (grad < np.float32(0.035)) & (l0 > np.float32(p30 + 0.05))
            out_bg_lift = float((l1 - l0)[out_bright].mean()) if int(np.count_nonzero(out_bright)) >= 24 else 0.0
            excess_bg_lift = bg_lift - max(0.0, out_bg_lift)
            subj_lift = float((l1 - l0)[dark_subj].mean()) if bool(np.any(dark_subj)) else 0.0
            bg_rb0 = float((b_f[..., 0] - b_f[..., 2])[smooth_bg].mean())
            bg_rb1 = float((a_f[..., 0] - a_f[..., 2])[smooth_bg].mean())
            warm_spill = (bg_rb1 - bg_rb0) > 0.045 and bg_rb0 <= 0.05
            if bg_eff_active and (
                (bg_lift > 0.055 and excess_bg_lift > 0.020)
                or (bg_lift > 0.030 and excess_bg_lift > 0.015 and bg_lift > max(0.015, subj_lift * 1.15))
                or warm_spill
            ):
                bright_fired = True
                bright_lift_val = max(0.0, excess_bg_lift if out_bg_lift > 0.0 else bg_lift)

    dark_fired = False
    dark_lift_val = 0.0
    mask_allows_dark = mask is None or (not mask.inverted and mask.luma_max >= 0.65)
    if allow_dark_backdrop and mask_allows_dark and core_mean > outer_mean + 0.08:
        dark_bg = (
            region
            & (grad < np.float32(0.035))
            & (l0 <= np.float32(MASK_DARK_BACKDROP_LUMA_MAX))
            & (l0 < np.float32(core_mean - 0.10))
        )
        if int(np.count_nonzero(dark_bg)) >= max(24, int(0.08 * region_count)):
            dark_eff_active = True if eff_w is None else float(eff_w[dark_bg].mean()) >= 0.12
            bright_subj = region & (l0 >= np.float32(core_mean - 0.06))
            if dark_eff_active and int(np.count_nonzero(bright_subj)) >= 16:
                dark_deltas = (l1 - l0)[dark_bg]
                dark_lift = float(dark_deltas.mean())
                out_dark = (
                    (spatial_w < np.float32(0.05))
                    & (grad < np.float32(0.035))
                    & (l0 <= np.float32(MASK_DARK_BACKDROP_LUMA_MAX))
                    & (l0 < np.float32(core_mean - 0.10))
                )
                out_dark_lift = float((l1 - l0)[out_dark].mean()) if int(np.count_nonzero(out_dark)) >= 24 else 0.0
                excess_dark_lift = dark_lift - max(0.0, out_dark_lift)
                dark_p90_lift = float(np.percentile(dark_deltas, 90))
                subj_lift = float((l1 - l0)[bright_subj].mean())
                dark_rb0 = float((b_f[..., 0] - b_f[..., 2])[dark_bg].mean())
                dark_rb1 = float((a_f[..., 0] - a_f[..., 2])[dark_bg].mean())
                dark_warm_spill = (dark_rb1 - dark_rb0) > 0.045 and abs(dark_rb0) <= 0.06
                if (
                    (dark_lift > MASK_BACKDROP_LIFT_WARN and excess_dark_lift > 0.020)
                    or (
                        dark_lift > MASK_BACKDROP_RATIO_LIFT_WARN
                        and excess_dark_lift > 0.015
                        and dark_lift > max(0.015, subj_lift * 0.45)
                    )
                    or (dark_p90_lift > MASK_BACKDROP_P90_LIFT_WARN and excess_dark_lift > 0.020)
                    or dark_warm_spill
                ):
                    dark_fired = True
                    dark_lift_val = max(0.0, excess_dark_lift if out_dark_lift > 0.0 else dark_lift)

    if bright_fired and dark_fired:
        return True, "both", round(max(bright_lift_val, dark_lift_val), 4)
    if bright_fired:
        return True, "bright_backdrop", round(bright_lift_val, 4)
    if dark_fired:
        return True, "low_luma_backdrop", round(dark_lift_val, 4)
    return False, "none", 0.0


def measure_local_mask_stack(
    pixels: np.ndarray,
    masks: tuple[LinearGradient, ...] | list[LinearGradient],
    *,
    before_pixels: np.ndarray | None = None,
    baseline_masks: tuple[LinearGradient, ...] | list[LinearGradient] | None = None,
    composition: Composition | None = None,
    distortion: float = 0.0,
    source_size: tuple[int, int] | None = None,
    global_exposure_ev: float = 0.0,
    roi: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Pure-NumPy analysis of multi-mask EV overlap, backdrop bleed, isolation drops, and feather cutouts."""
    _pixels(pixels)
    if before_pixels is not None:
        _pixels(before_pixels)
    if roi is not None:
        from .coach import validate_coach_roi

        roi = validate_coach_roi(roi)
    mask_seq = tuple(masks or ())
    active_masks = tuple(g for g in mask_seq if getattr(g, "active", False))
    h, w = pixels.shape[:2]
    n_px = max(1, h * w)
    g_ev = _finite_float(global_exposure_ev)
    if g_ev is None:
        g_ev = 0.0
    base_combined = round(max(0.0, g_ev), 4)

    if not active_masks:
        out_empty: dict[str, Any] = {
            "mask_stack_kind": "none",
            "active_mask_count": 0,
            "total_mask_count": len(mask_seq),
            "isolated_mask_count": 0,
            "overlap_fraction": 0.0,
            "positive_overlap_fraction": 0.0,
            "negative_overlap_fraction": 0.0,
            "peak_positive_ev": 0.0,
            "peak_negative_ev": 0.0,
            "peak_overlap_positive_ev": 0.0,
            "peak_overlap_effective_ev": 0.0,
            "peak_overlap_negative_ev": 0.0,
            "peak_combined_ev": base_combined,
            "overfill_direction": "none",
            "backdrop_bleed_kind": "none",
            "backdrop_bleed_lift": 0.0,
            "dropped_isolation_count": 0,
            "hard_feather_count": 0,
            "issues": [],
            "per_mask": [],
        }
        if roi is not None:
            out_empty["roi_stack"] = {
                "active_mask_count_in_roi": 0,
                "overlap_fraction": 0.0,
                "peak_positive_ev": 0.0,
                "peak_negative_ev": 0.0,
                "peak_combined_ev": base_combined,
            }
        return out_empty

    comp = composition if isinstance(composition, Composition) else Composition()
    src = source_size if (source_size and all(type(v) is int and v > 0 for v in source_size)) else (w, h)
    dist_val = _finite_float(distortion)
    if dist_val is None:
        dist_val = 0.0
    geom = RenderGeometry.full(src, comp, (w, h), dist_val)
    grid = geom.source_grid()

    aligned_before = before_pixels is not None and before_pixels.shape == pixels.shape
    guide_l = _preview_perceptual_luma(before_pixels if aligned_before else pixels)

    ev_field = np.zeros((h, w), dtype=np.float32)
    pos_ev_field = np.zeros((h, w), dtype=np.float32)
    pos_eff_ev_field = np.zeros((h, w), dtype=np.float32)
    neg_ev_field = np.zeros((h, w), dtype=np.float32)
    overlap_count = np.zeros((h, w), dtype=np.int16)
    pos_overlap_count = np.zeros((h, w), dtype=np.int16)
    neg_overlap_count = np.zeros((h, w), dtype=np.int16)

    per_mask: list[dict[str, Any]] = []
    spatial_by_id: dict[str, np.ndarray] = {}
    eff_by_id: dict[str, np.ndarray] = {}
    isolated_count = 0
    hard_feather_count = 0

    for g in active_masks:
        spatial_w = gradient_weight(g, geom, grid)
        eff_w = effective_mask_weight(g, geom, grid, guide_l=guide_l)
        spatial_by_id[g.id] = spatial_w
        eff_by_id[g.id] = eff_w

        if g.edge_aware or g.has_luma_range:
            isolated_count += 1
        if g.exposure_ev:
            ev_field += eff_w * np.float32(g.exposure_ev)
        if g.exposure_ev > 0.0:
            pos_ev_field += eff_w * np.float32(g.exposure_ev)
        if g.exposure_ev > 0.0 or g.shadows > 0.0:
            pos_eff_ev_field += eff_w * np.float32(max(0.0, g.exposure_ev) + 0.50 * max(0.0, g.shadows))
        if g.exposure_ev < 0.0:
            neg_ev_field += eff_w * np.float32(g.exposure_ev)

        cov_mask = eff_w >= np.float32(0.20)
        overlap_count += cov_mask
        is_pos_mask = g.exposure_ev > 0.05 or g.shadows > 0.15
        is_neg_mask = g.exposure_ev < -0.05
        if is_pos_mask:
            pos_overlap_count += cov_mask
        if is_neg_mask:
            neg_overlap_count += cov_mask

        feather_val: float | None = None
        hard_feather = False
        if isinstance(g, BrushMask):
            paint_feathers = [s.feather for s in g.strokes if not s.erase]
            if paint_feathers:
                feather_val = round(float(min(paint_feathers)), 4)
                if feather_val < 0.20 and not g.edge_aware and (abs(g.exposure_ev) >= 0.40 or abs(g.shadows) >= 0.40):
                    hard_feather = True
        elif isinstance(g, RadialGradient):
            feather_val = round(float(g.feather), 4)
            if (
                not g.edge_aware
                and (
                    (not g.inverted and g.exposure_ev >= 0.25 and g.feather < 0.45)
                    or (abs(g.exposure_ev) >= 0.40 and g.feather < 0.30)
                )
            ):
                hard_feather = True
        if (
            not hard_feather
            and g.has_luma_range
            and g.luma_feather < 0.02
            and not g.edge_aware
            and (abs(g.exposure_ev) >= 0.40 or abs(g.shadows) >= 0.40)
        ):
            hard_feather = True
        if hard_feather:
            hard_feather_count += 1

        per_mask.append({
            "id": g.id,
            "name": g.name,
            "kind": _mask_kind_name(g),
            "exposure_ev": round(float(g.exposure_ev), 4),
            "highlights": round(float(g.highlights), 4),
            "shadows": round(float(g.shadows), 4),
            "warmth": round(float(g.warmth), 4),
            "inverted": bool(g.inverted),
            "edge_aware": bool(g.edge_aware),
            "has_luma_range": bool(g.has_luma_range),
            "luma_min": round(float(g.luma_min), 4),
            "luma_max": round(float(g.luma_max), 4),
            "luma_feather": round(float(g.luma_feather), 4),
            "feather": feather_val,
            "coverage_fraction": round(float(np.count_nonzero(spatial_w >= np.float32(0.20)) / n_px), 4),
            "effective_coverage_fraction": round(float(np.count_nonzero(cov_mask) / n_px), 4),
        })

    overlap_mask = overlap_count >= 2
    pos_overlap_mask = pos_overlap_count >= 2
    neg_overlap_mask = neg_overlap_count >= 2

    overlap_fraction = float(np.count_nonzero(overlap_mask) / n_px)
    pos_overlap_fraction = float(np.count_nonzero(pos_overlap_mask) / n_px)
    neg_overlap_fraction = float(np.count_nonzero(neg_overlap_mask) / n_px)

    peak_pos_ev = float(pos_ev_field.max()) if ev_field.size else 0.0
    peak_neg_ev = float(neg_ev_field.min()) if ev_field.size else 0.0
    peak_overlap_pos_ev = float(pos_ev_field[pos_overlap_mask].max()) if bool(np.any(pos_overlap_mask)) else 0.0
    peak_overlap_eff_ev = float(pos_eff_ev_field[pos_overlap_mask].max()) if bool(np.any(pos_overlap_mask)) else 0.0
    peak_overlap_neg_ev = float(neg_ev_field[neg_overlap_mask].min()) if bool(np.any(neg_overlap_mask)) else 0.0
    peak_combined_ev = float(peak_pos_ev + max(0.0, g_ev))

    over_bright = pos_overlap_fraction >= MASK_STACK_OVERLAP_FRACTION_MIN and (
        peak_overlap_pos_ev >= MASK_STACK_OVERFILL_EV_WARN
        or peak_overlap_eff_ev >= MASK_STACK_OVERFILL_EFF_EV_WARN
        or (peak_overlap_pos_ev >= 1.00 and (peak_overlap_pos_ev + max(0.0, g_ev)) >= MASK_STACK_GLOBAL_COMBINED_EV_WARN)
    )
    over_dark = neg_overlap_fraction >= MASK_STACK_OVERLAP_FRACTION_MIN and peak_overlap_neg_ev <= MASK_STACK_OVERDARK_EV_WARN
    if over_bright and over_dark:
        overfill_dir = "both"
    elif over_bright:
        overfill_dir = "over_bright"
    elif over_dark:
        overfill_dir = "over_dark"
    else:
        overfill_dir = "none"

    backdrop_bleed_kind = "none"
    backdrop_bleed_lift = 0.0
    if aligned_before and h >= 12 and w >= 12:
        brightening = [g for g in active_masks if g.exposure_ev >= 0.18 or g.shadows >= 0.18]
        if brightening:
            b_f = before_pixels.astype(np.float32) / np.float32(255.0)
            a_f = pixels.astype(np.float32) / np.float32(255.0)
            l0 = np.float32(0.2126) * b_f[..., 0] + np.float32(0.7152) * b_f[..., 1] + np.float32(0.0722) * b_f[..., 2]
            l1 = np.float32(0.2126) * a_f[..., 0] + np.float32(0.7152) * a_f[..., 1] + np.float32(0.0722) * a_f[..., 2]
            gx = np.abs(np.diff(l0, axis=1, prepend=l0[:, :1]))
            gy = np.abs(np.diff(l0, axis=0, prepend=l0[:1, :]))
            grad = gx + gy
            seen_kinds: set[str] = set()
            for g in brightening:
                fired, b_kind, b_lift = _detect_mask_backdrop_bleed(
                    before_pixels,
                    pixels,
                    spatial_by_id[g.id],
                    g,
                    l0=l0,
                    l1=l1,
                    grad=grad,
                    b_f=b_f,
                    a_f=a_f,
                    eff_w=eff_by_id[g.id],
                    allow_dark_backdrop=True,
                )
                if fired:
                    if b_kind == "both":
                        seen_kinds.update(("bright_backdrop", "low_luma_backdrop"))
                    else:
                        seen_kinds.add(b_kind)
                    backdrop_bleed_lift = max(backdrop_bleed_lift, b_lift)
            if len(brightening) >= 2:
                combined_sw = np.maximum.reduce([spatial_by_id[g.id] for g in brightening])
                combined_eff = np.maximum.reduce([eff_by_id[g.id] for g in brightening])
                allow_dark_comb = any((not g.inverted) and g.luma_max >= 0.65 for g in brightening)
                fired_c, b_kind_c, b_lift_c = _detect_mask_backdrop_bleed(
                    before_pixels,
                    pixels,
                    combined_sw,
                    None,
                    l0=l0,
                    l1=l1,
                    grad=grad,
                    b_f=b_f,
                    a_f=a_f,
                    eff_w=combined_eff,
                    allow_dark_backdrop=allow_dark_comb,
                )
                if fired_c:
                    if b_kind_c == "both":
                        seen_kinds.update(("bright_backdrop", "low_luma_backdrop"))
                    else:
                        seen_kinds.add(b_kind_c)
                    backdrop_bleed_lift = max(backdrop_bleed_lift, b_lift_c)
            if "bright_backdrop" in seen_kinds and "low_luma_backdrop" in seen_kinds:
                backdrop_bleed_kind = "both"
            elif "low_luma_backdrop" in seen_kinds:
                backdrop_bleed_kind = "low_luma_backdrop"
            elif "bright_backdrop" in seen_kinds:
                backdrop_bleed_kind = "bright_backdrop"

    dropped_isolation_count = 0
    if baseline_masks is not None:
        active_by_id = {g.id: g for g in active_masks}
        base_ids = {g.id for g in baseline_masks}
        added_active = [g for g in active_masks if g.id not in base_ids]
        for b in baseline_masks:
            if not (getattr(b, "active", False) and (b.edge_aware or b.has_luma_range)):
                continue
            cand = active_by_id.get(b.id)
            if cand is None and added_active:
                b_sw = gradient_weight(b, geom, grid)
                b_area = b_sw >= np.float32(0.20)
                b_cnt = int(np.count_nonzero(b_area))
                if b_cnt > 0:
                    best_ov = 0.0
                    for ag in added_active:
                        same_sign = (
                            (b.exposure_ev * ag.exposure_ev > 0.0)
                            or (b.shadows * ag.shadows > 0.0)
                            or (b.highlights * ag.highlights > 0.0)
                            or (b.exposure_ev == 0.0 and ag.exposure_ev == 0.0 and b.shadows == 0.0 and ag.shadows == 0.0)
                        )
                        if not same_sign:
                            continue
                        ag_area = spatial_by_id[ag.id] >= np.float32(0.20)
                        ov = float(np.count_nonzero(b_area & ag_area) / b_cnt)
                        if ov >= 0.50 and ov > best_ov:
                            best_ov = ov
                            cand = ag
            if cand is None:
                continue
            if abs(cand.exposure_ev) < 0.15 and abs(cand.shadows) < 0.15 and abs(cand.highlights) < 0.15:
                continue
            cand_region = spatial_by_id[cand.id] >= np.float32(0.15)
            if int(np.count_nonzero(cand_region)) >= 24:
                reg_l = guide_l[cand_region]
                contrast_span = float(np.percentile(reg_l, 90) - np.percentile(reg_l, 10))
                if contrast_span < MASK_ISOLATION_CONTRAST_MIN:
                    continue
            dropped = (
                (b.edge_aware and not cand.edge_aware)
                or (b.luma_max < 0.95 and cand.luma_max >= b.luma_max + 0.15)
                or (b.luma_min > 0.05 and cand.luma_min <= b.luma_min - 0.15)
            )
            if dropped:
                dropped_isolation_count += 1

    issues: list[str] = []
    if overfill_dir != "none":
        issues.append("stack_overfill")
    if backdrop_bleed_kind != "none":
        issues.append("backdrop_halo_bleed")
    if dropped_isolation_count > 0:
        issues.append("isolation_guard_dropped")
    if hard_feather_count > 0:
        issues.append("feather_too_hard")

    if "backdrop_halo_bleed" in issues:
        stack_kind = "backdrop_halo_bleed"
    elif "stack_overfill" in issues:
        stack_kind = "stack_overfill"
    elif "isolation_guard_dropped" in issues:
        stack_kind = "isolation_guard_dropped"
    elif "feather_too_hard" in issues:
        stack_kind = "feather_too_hard"
    elif isolated_count > 0:
        stack_kind = "isolated_stack"
    else:
        stack_kind = "clean"

    result: dict[str, Any] = {
        "mask_stack_kind": stack_kind,
        "active_mask_count": len(active_masks),
        "total_mask_count": len(mask_seq),
        "isolated_mask_count": isolated_count,
        "overlap_fraction": round(overlap_fraction, 4),
        "positive_overlap_fraction": round(pos_overlap_fraction, 4),
        "negative_overlap_fraction": round(neg_overlap_fraction, 4),
        "peak_positive_ev": round(peak_pos_ev, 4),
        "peak_negative_ev": round(peak_neg_ev, 4),
        "peak_overlap_positive_ev": round(peak_overlap_pos_ev, 4),
        "peak_overlap_effective_ev": round(peak_overlap_eff_ev, 4),
        "peak_overlap_negative_ev": round(peak_overlap_neg_ev, 4),
        "peak_combined_ev": round(peak_combined_ev, 4),
        "overfill_direction": overfill_dir,
        "backdrop_bleed_kind": backdrop_bleed_kind,
        "backdrop_bleed_lift": round(backdrop_bleed_lift, 4),
        "dropped_isolation_count": dropped_isolation_count,
        "hard_feather_count": hard_feather_count,
        "issues": issues,
        "per_mask": per_mask,
    }
    if roi is not None:
        rx0, ry0, rx1, ry1 = _roi_pixel_bounds(pixels.shape, roi)
        r_px = max(1, (rx1 - rx0) * (ry1 - ry0))
        r_active = sum(
            1
            for g in active_masks
            if bool(np.any(eff_by_id[g.id][ry0:ry1, rx0:rx1] >= np.float32(0.15)))
        )
        r_ov = float(np.count_nonzero(overlap_mask[ry0:ry1, rx0:rx1]) / r_px)
        r_pos_ev = float(pos_ev_field[ry0:ry1, rx0:rx1].max())
        r_neg_ev = float(neg_ev_field[ry0:ry1, rx0:rx1].min())
        result["roi_stack"] = {
            "active_mask_count_in_roi": int(r_active),
            "overlap_fraction": round(r_ov, 4),
            "peak_positive_ev": round(r_pos_ev, 4),
            "peak_negative_ev": round(r_neg_ev, 4),
            "peak_combined_ev": round(float(r_pos_ev + max(0.0, g_ev)), 4),
        }
    return result


def _detect_radial_halo_bleed(
    before_px: np.ndarray,
    after_px: np.ndarray,
    mask: RadialGradient,
    *,
    source_size: tuple[int, int] | None,
    candidate: EditValues,
) -> bool:
    """Detect glowing halos or warm cast bleeding onto smooth brighter backdrop/sky around a dark subject."""
    h, w = before_px.shape[:2]
    if h < 12 or w < 12 or after_px.shape != before_px.shape:
        return False
    src = source_size if (source_size and all(v > 0 for v in source_size)) else (w, h)
    geom = RenderGeometry.full(src, candidate.composition, (w, h), candidate.lens_corrections.distortion)
    spatial_w = gradient_weight(mask, geom)
    b_f = before_px.astype(np.float32) / np.float32(255.0)
    a_f = after_px.astype(np.float32) / np.float32(255.0)
    l0 = np.float32(0.2126) * b_f[..., 0] + np.float32(0.7152) * b_f[..., 1] + np.float32(0.0722) * b_f[..., 2]
    l1 = np.float32(0.2126) * a_f[..., 0] + np.float32(0.7152) * a_f[..., 1] + np.float32(0.0722) * a_f[..., 2]
    gx = np.abs(np.diff(l0, axis=1, prepend=l0[:, :1]))
    gy = np.abs(np.diff(l0, axis=0, prepend=l0[:1, :]))
    grad = gx + gy
    fired, bleed_kind, _ = _detect_mask_backdrop_bleed(
        before_px,
        after_px,
        spatial_w,
        mask,
        l0=l0,
        l1=l1,
        grad=grad,
        b_f=b_f,
        a_f=a_f,
        allow_dark_backdrop=False,
    )
    return fired and bleed_kind in ("bright_backdrop", "both")
