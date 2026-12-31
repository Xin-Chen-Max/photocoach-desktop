"""Executable one-click Coach actions, including Local Mask artificial lighting recipes."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Iterable, Sequence
from uuid import uuid4

import numpy as np

from .coach_grounding import (
    _analyze_wb_grading_interaction,
    _encoded_bimodal_foreground_split,
    _encoded_preview_luma,
    _roi_pixel_bounds,
)
from .color_mixer import AXES, COLOR_KEYS
from .color_grading import WHEEL_FIELDS, WHEEL_NAMES, _wheel_delta
from .composition import output_size
from .gradients import (BrushMask, DEFAULT_LUMA_FEATHER, LinearGradient, RadialGradient,
                        validate_gradients, source_point)
from .state import EditValues, validate_curve
from .imaging import RawOptions


def _clamp(value: float, low: float, high: float) -> float:
    return round(max(low, min(high, float(value))), 2)


ACTION_GROUP_ORDER: tuple[str, ...] = ("light", "color", "local_masks", "lens_detail")
ACTION_GROUP_LABELS: dict[str, tuple[str, str]] = {
    "light": ("Light", "光线与影调"),
    "color": ("Color", "色彩与白平衡"),
    "local_masks": ("Local Masks", "局部蒙版"),
    "lens_detail": ("Lens & Detail", "镜头与细节"),
}
_LIGHT_PARAMETERS = frozenset({
    "exposure_ev", "highlights", "shadows", "whites", "blacks", "contrast", "rgb_curve", "base_rendering",
})
_COLOR_PARAMETERS = frozenset({
    "raw_options", "white_balance", "vibrance", "saturation", "color_mixer", "color_grading",
})
_LENS_DETAIL_PARAMETERS = frozenset({"lens_corrections", "detail", "composition", "spots"})


def action_group_for_path(path: str) -> str:
    root = str(path or "").split(".", 1)[0]
    if root in _LIGHT_PARAMETERS:
        return "light"
    if root in _COLOR_PARAMETERS:
        return "color"
    if root == "local_gradients":
        return "local_masks"
    if root in _LENS_DETAIL_PARAMETERS:
        return "lens_detail"
    return "light"


@dataclass(frozen=True)
class CoachActionItem:
    id: str
    group: str
    label: str
    parameter: str
    path: str
    kind: str  # "set_field" | "set_subparam" | "append_mask" | "patch_mask"
    target_value: Any
    focus_control: str = ""
    field_path: tuple[str, ...] = ()
    mask_id: str = ""


@dataclass(frozen=True)
class CoachAction:
    id: str
    label: str
    parameter: str
    new_value: Any
    focus_control: str = ""
    changes: tuple[tuple[str, Any], ...] = ()
    items: tuple[CoachActionItem, ...] = ()

    def is_applied(self, values: EditValues | None) -> bool:
        if values is None:
            return False
        targets = self.changes or ((self.parameter, self.new_value),)
        return all(getattr(values, key) == target for key, target in targets)


LIGHTING_RECIPE_META: tuple[tuple[str, str, str], ...] = (
    ("mountain_beam", "Mountain / Ridge Light Beam", "Scene-targeted Radial Mountain Beam (+0.68 EV) + Valley Falloff (-0.28 EV)"),
    ("spotlight", "3D Subject Spotlight + Falloff", "Radial Key Light (+0.45 EV) + inverted Ambient Falloff (-0.28 EV)"),
    ("sunbeam", "Top-Down Sunbeam Glow", "Soft overhead Radial Sunbeam (+0.55 EV, Highlights +0.22, Shadows +0.28)"),
    ("window_light", "Directional Side Window Light", "Diagonal Window Light (+0.52 EV) + opposite Shadow Falloff (-0.26 EV)"),
    ("rim_backlight", "Backlit Rim / Halo Glow", "Upper-center Radial Backlight (+0.60 EV, Highlights +0.28, Shadows +0.35)"),
    ("sky_filter", "Graduated Sky Filter", "Top-down Linear Sky Filter (-0.45 EV, Highlights -0.35)"),
    ("foreground_fill", "Foreground Fill Light", "Bottom-up Linear Foreground Fill (+0.38 EV, Shadows +0.32)"),
)


def _box_blur_2d(arr: np.ndarray, ry: int, rx: int) -> np.ndarray:
    """Fast O(H*W) edge-padded 2D box average using pure NumPy cumulative sums."""
    arr = np.asarray(arr, dtype=np.float32)
    h, w = arr.shape[:2]
    ry = max(1, min(int(ry), max(1, h // 2)))
    rx = max(1, min(int(rx), max(1, w // 2)))
    pad_x = np.pad(arr, ((0, 0), (rx + 1, rx)), mode="edge")
    cs_x = np.cumsum(pad_x, axis=1, dtype=np.float64)
    horiz = (cs_x[:, 2 * rx + 1 :] - cs_x[:, :w]) / float(2 * rx + 1)
    pad_y = np.pad(horiz, ((ry + 1, ry), (0, 0)), mode="edge")
    cs_y = np.cumsum(pad_y, axis=0, dtype=np.float64)
    vert = (cs_y[2 * ry + 1 :, :] - cs_y[:h, :]) / float(2 * ry + 1)
    return vert.astype(np.float32)


def _lighting_limits(luma, edge_energy, bounds, background):
    """Measure the subject and the smooth upper/side ring used for halo protection."""
    h, w = luma.shape
    x0, y0, x1, y1 = bounds
    p85 = float(np.percentile(luma[y0:y1, x0:x1], 85))
    sx = max(2, int(round(.10 * w)))
    sy = max(2, int(round(.10 * h)))
    ring = np.zeros((h, w), dtype=bool)
    ring[max(0, y0 - sy):y1, max(0, x0 - sx):min(w, x1 + sx)] = True
    ring[y0:y1, x0:x1] = False
    smooth = ring & (edge_energy < .045)
    surrounding = smooth if int(smooth.sum()) >= 8 else ring
    p25 = float(np.percentile(luma[surrounding], 25)) if surrounding.any() else background
    return p85, p25, bool(p25 > p85 + .04)


def _selected_spotlight_override(
    luma: np.ndarray,
    bounds: tuple[int, int, int, int],
    p25_ring: float,
) -> dict[str, Any] | None:
    """Return spotlight-only isolation stats when a selected ROI wraps a dark foreground against bright backdrop."""
    x0, y0, x1, y1 = bounds
    patch = luma[y0:y1, x0:x1]
    split = _encoded_bimodal_foreground_split(patch)
    if split is None:
        return None
    fg = patch[split["fg_mask"]]
    fg_p90 = float(np.percentile(fg, 90)) if fg.size >= 8 else split["p50"]
    bright = patch[split["bg_mask"]]
    in_bg_p25 = float(np.percentile(bright, 25)) if bright.size >= 8 else p25_ring
    return {
        "foreground_luma_p90": fg_p90,
        "backdrop_luma_p25": max(p25_ring, in_bg_p25),
        "suppress_falloff": True,
    }


def _selected_subject_id(candidates, roi):
    """Associate a contrasting shape only when its center and footprint support the match."""
    left, top, right, bottom = roi
    area = (right - left) * (bottom - top)
    best_id, best_overlap = None, .25
    for candidate in candidates:
        cx, cy = candidate["center"]
        if not (left <= cx <= right and top <= cy <= bottom):
            continue
        x0, y0, x1, y1 = candidate["bbox"]
        intersection = (max(0., min(right, x1) - max(left, x0))
                        * max(0., min(bottom, y1) - max(top, y0)))
        overlap = intersection / (area + (x1 - x0) * (y1 - y0) - intersection)
        if overlap > best_overlap:
            best_id, best_overlap = candidate["id"], overlap
    return best_id


def _detect_foreground_subjects(
    luma: np.ndarray,
    edge_energy: np.ndarray,
    horizon_y: float,
    *,
    max_candidates: int = 5,
) -> list[dict[str, Any]]:
    """Detect salient foreground subject blobs (including dark subjects on brighter ground)."""
    h, w = luma.shape[:2]
    if h < 20 or w < 20:
        return []
    y0 = max(1, min(h - 8, int(round(max(0.10, min(0.32, horizon_y * 0.70)) * h))))
    y1 = max(y0 + 6, int(round(h * 0.92)))
    bg = _box_blur_2d(luma, max(4, h // 5), max(4, w // 5))
    dark_contrast = np.maximum(0.0, bg - luma)
    abs_contrast = np.abs(luma - bg)
    sal_map = 1.45 * dark_contrast + 0.55 * abs_contrast + 0.30 * edge_energy

    sub_sal = sal_map[y0:y1, :]
    sub_luma = luma[y0:y1, :]
    sub_bg = bg[y0:y1, :]
    gh = min(24, sub_sal.shape[0])
    gw = min(36, sub_sal.shape[1])
    r_edges = np.linspace(0, sub_sal.shape[0], gh + 1, dtype=int)
    c_edges = np.linspace(0, sub_sal.shape[1], gw + 1, dtype=int)

    grid_sal = np.zeros((gh, gw), dtype=np.float32)
    grid_lum = np.zeros((gh, gw), dtype=np.float32)
    grid_bg = np.zeros((gh, gw), dtype=np.float32)
    for r in range(gh):
        r0, r1 = int(r_edges[r]), max(int(r_edges[r]) + 1, int(r_edges[r + 1]))
        for c in range(gw):
            c0, c1 = int(c_edges[c]), max(int(c_edges[c]) + 1, int(c_edges[c + 1]))
            grid_sal[r, c] = float(sub_sal[r0:r1, c0:c1].mean())
            grid_lum[r, c] = float(sub_luma[r0:r1, c0:c1].mean())
            grid_bg[r, c] = float(sub_bg[r0:r1, c0:c1].mean())

    max_sal = float(grid_sal.max())
    if max_sal < 0.04:
        return []
    thresh = max(float(np.percentile(grid_sal, 82)), float(grid_sal.mean() + 0.95 * grid_sal.std()), 0.05)
    active = grid_sal >= thresh
    if not np.any(active):
        return []

    visited = np.zeros((gh, gw), dtype=bool)
    scored: list[tuple[float, dict[str, Any]]] = []
    span_y = (y1 - y0) / float(h)
    top_norm_base = y0 / float(h)
    for r in range(gh):
        for c in range(gw):
            if not active[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            cells: list[tuple[int, int]] = []
            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))
                # 4-connectivity keeps distinct nearby subjects from merging across diagonal sand pixels
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < gh and 0 <= nc < gw and not visited[nr, nc] and active[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            if len(cells) < 2 and max_sal > 0.08:
                continue
            rs = [cell[0] for cell in cells]
            cs = [cell[1] for cell in cells]
            left = min(cs) / float(gw)
            right = (max(cs) + 1) / float(gw)
            top = top_norm_base + (min(rs) / float(gh)) * span_y
            bottom = top_norm_base + ((max(rs) + 1) / float(gh)) * span_y
            bw = right - left
            bh = bottom - top
            # Reject horizon/background bands spanning almost the entire frame width
            if bw > 0.72 and bh < 0.20:
                continue
            if bw > 0.78 or bh > 0.65:
                continue
            weights = [float(grid_sal[cr, cc]) for cr, cc in cells]
            w_sum = sum(weights) + 1e-6
            cx = sum(((cc + 0.5) / float(gw)) * wt for (_, cc), wt in zip(cells, weights)) / w_sum
            cy = sum((top_norm_base + ((cr + 0.5) / float(gh)) * span_y) * wt for (cr, _), wt in zip(cells, weights)) / w_sum
            m_lum = sum(float(grid_lum[cr, cc]) for cr, cc in cells) / float(len(cells))
            m_bg = sum(float(grid_bg[cr, cc]) for cr, cc in cells) / float(len(cells))
            contrast = max(0.01, float(np.mean(weights)))
            dist_center = math.hypot(cx - 0.5, cy - 0.52)
            score = (len(cells) ** 0.75) * contrast * max(0.35, 1.30 - 0.75 * dist_center)
            crest_y = min(bottom - 0.01, top + 0.18 * bh)
            y0_px = max(0, min(h - 1, int(round(top * h))))
            y1_px = max(y0_px + 1, min(h, int(round(bottom * h))))
            x0_px = max(0, min(w - 1, int(round(left * w))))
            x1_px = max(x0_px + 1, min(w, int(round(right * w))))
            subject_luma_p85, backdrop_luma_p25, sky_backed_silhouette = _lighting_limits(
                luma, edge_energy, (x0_px, y0_px, x1_px, y1_px), m_bg)
            scored.append((score, {
                "center": [round(cx, 3), round(cy, 3)],
                "bbox": [round(max(0.01, left), 3), round(max(0.01, top), 3),
                         round(min(0.99, right), 3), round(min(0.99, bottom), 3)],
                "crest": [round(cx, 3), round(crest_y, 3)],
                "size": [round(bw, 3), round(bh, 3)],
                "mean_luma": round(m_lum, 3),
                "bg_luma": round(m_bg, 3),
                "subject_luma_p85": round(subject_luma_p85, 3),
                "backdrop_luma_p25": round(backdrop_luma_p25, 3),
                "sky_backed_silhouette": sky_backed_silhouette,
                "is_dark_subject": bool(m_lum < m_bg - 0.025),
            }))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results: list[dict[str, Any]] = []
    for idx, (_, item) in enumerate(scored[:max_candidates], start=1):
        results.append({"id": idx, **item})
    return results


def build_overhead_spotlight_actions(
    bbox: tuple[float, float, float, float] | list[float],
    source_pt: tuple[float, float] = (0.35, 0.14),
    *,
    is_dark_subject: bool = True,
    direction: str = "auto",
    strength: str = "moderate",
    recipe: str = "spotlight",
    max_masks: int = 4,
    sky_backed_silhouette: bool = False,
    subject_luma_p85: float | None = None,
    backdrop_luma_p25: float | None = None,
    suppress_falloff: bool = False,
) -> list[dict[str, Any]]:
    """Construct ACTION_SCHEMA-compliant create_mask actions anchored inside the subject with halo guards."""
    left, top, right, bottom = [float(v) for v in bbox]
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        raise ValueError("Invalid target_box coordinates.")
    if max_masks < 1:
        raise MaskCapacityError("No free local mask slots remain (maximum 4).")
    cx = (left + right) / 2.0
    bw = max(0.06, right - left)
    bh = max(0.05, bottom - top)
    crest_y = min(bottom, top + 0.16 * bh)

    scales = {"subtle": 0.75, "moderate": 1.0, "dramatic": 1.28}
    scale = scales.get(strength, 1.0)

    sx, sy = float(source_pt[0]), float(source_pt[1])
    if direction == "overhead":
        sx, sy = cx, max(0.03, top - 0.26)
    elif direction == "top_left":
        sx, sy = max(0.06, cx - 0.28), max(0.03, top - 0.24)
    elif direction == "top_right":
        sx, sy = min(0.94, cx + 0.28), max(0.03, top - 0.24)

    dx_light = cx - sx
    dy_light = max(0.05, crest_y - sy)
    beam_angle = 0.0 if direction == "overhead" else round(_clamp(math.degrees(math.atan2(dx_light, dy_light)) * 0.42, -30.0, 30.0), 1)

    if recipe == "window_light":
        from_right = sx > cx
        k_start = [round(min(0.96, cx + 0.34) if from_right else max(0.04, cx - 0.34), 3), round(max(0.06, crest_y - 0.18), 3)]
        k_end = [round(max(0.18, cx - 0.16) if from_right else min(0.82, cx + 0.16), 3), round(min(0.92, bottom + 0.14), 3)]
        actions: list[dict[str, Any]] = [{
            "operation": "create_mask",
            "kind": "linear",
            "name": "Window Key Light",
            "start": k_start,
            "end": k_end,
            "exposure_ev": round(_clamp((0.36 if is_dark_subject else 0.42) * scale, 0.15, 0.75), 2),
            "highlights": round(_clamp(0.14 * scale, 0.04, 0.32), 2),
            "shadows": round(_clamp((0.28 if is_dark_subject else 0.18) * scale, 0.05, 0.50), 2),
            "warmth": round(_clamp(0.18 * scale, 0.05, 0.35), 2),
            "inverted": False,
            "angle": 0.0,
            "feather": 0.0,
            "luma_min": 0.0,
            "luma_max": 1.0,
            "luma_feather": DEFAULT_LUMA_FEATHER,
            "edge_aware": True,
        }]
        if max_masks >= 2:
            actions.append({
                "operation": "create_mask",
                "kind": "linear",
                "name": "Shadow Falloff",
                "start": [round(max(0.04, 1.0 - k_start[0]), 3), round(min(0.94, bottom + 0.16), 3)],
                "end": [round(cx, 3), round(crest_y, 3)],
                "exposure_ev": round(_clamp(-0.20 * scale, -0.45, -0.10), 2),
                "highlights": -0.08,
                "shadows": -0.10,
                "warmth": -0.06,
                "inverted": False,
                "angle": 0.0,
                "feather": 0.0,
                "luma_min": 0.0,
                "luma_max": 1.0,
                "luma_feather": DEFAULT_LUMA_FEATHER,
                "edge_aware": False,
            })
        return actions

    if recipe == "sunbeam":
        span_w = max(0.42, min(0.76, bw * 2.5))
        span_h = max(0.36, min(0.70, (bottom - sy) * 0.95))
        beam_cx = max(0.16, min(0.84, 0.68 * cx + 0.32 * sx))
        beam_cy = max(0.16, min(0.76, 0.58 * crest_y + 0.42 * max(0.08, sy + 0.10)))
    elif recipe == "rim_backlight":
        span_w = max(0.32, min(0.64, bw * 1.9))
        span_h = max(0.22, min(0.48, bh * 1.9))
        beam_cx = cx
        beam_cy = max(0.08, top + 0.16 * bh)
    elif recipe == "mountain_beam":
        span_w = max(0.48, min(0.88, bw * 2.4))
        span_h = max(0.30, min(0.62, bh * 2.2))
        beam_cx = cx
        beam_cy = max(0.14, min(0.78, crest_y + 0.18 * bh))
    else:
        # Center the soft radial key inside the subject body rather than floating above it in the sky.
        span_w = max(0.24, min(0.50, bw * 1.45))
        span_h = max(0.18, min(0.42, bh * 1.45))
        beam_cx = max(0.10, min(0.90, cx + (sx - cx) * 0.08))
        beam_cy = max(0.10, min(0.84, top + 0.44 * bh))

    b_x0 = round(_clamp(beam_cx - span_w / 2.0, 0.02, 0.74), 3)
    b_y0 = round(_clamp(beam_cy - span_h / 2.0, 0.02, 0.80), 3)
    b_x1 = round(_clamp(b_x0 + span_w, min(0.98, b_x0 + 0.22), 0.98), 3)
    b_y1 = round(_clamp(b_y0 + span_h, min(0.98, b_y0 + 0.18), 0.98), 3)

    key_ev = round(_clamp((0.28 if is_dark_subject else 0.32) * scale, 0.16, 0.58), 2)
    key_hl = round(_clamp(0.12 * scale, 0.04, 0.25), 2)
    key_sh = round(_clamp((0.28 if is_dark_subject else 0.16) * scale, 0.08, 0.48), 2)
    key_warmth = round(_clamp((0.14 if recipe == "spotlight" else 0.24) * scale, 0.06, 0.32), 2)
    key_feather = 0.88

    luma_min = 0.0
    if sky_backed_silhouette or (subject_luma_p85 is not None and subject_luma_p85 < 0.35):
        if sky_backed_silhouette and subject_luma_p85 is not None and backdrop_luma_p25 is not None:
            gap = max(0.03, float(backdrop_luma_p25) - float(subject_luma_p85))
            luma_max = round(_clamp(float(subject_luma_p85) + 0.35 * gap, 0.16, 0.42), 2)
            luma_feather = round(_clamp(0.55 * gap, 0.04, 0.12), 2)
        else:
            base_p85 = 0.22 if subject_luma_p85 is None else float(subject_luma_p85)
            luma_max = round(_clamp(base_p85 + 0.04, 0.18, 0.42), 2)
            luma_feather = 0.12
        if sky_backed_silhouette:
            key_warmth = min(key_warmth, 0.12)
            key_ev = min(key_ev, 0.38)
    else:
        luma_max = 1.0
        luma_feather = DEFAULT_LUMA_FEATHER

    key_name = {
        "sunbeam": "Sunbeam Shaft",
        "rim_backlight": "Rim Backlight",
        "mountain_beam": "Overhead Ridge Beam",
    }.get(recipe, "Subject Key Light")

    actions = [{
        "operation": "create_mask",
        "kind": "radial",
        "name": key_name,
        "start": [b_x0, b_y0],
        "end": [b_x1, b_y1],
        "exposure_ev": key_ev,
        "highlights": key_hl,
        "shadows": key_sh,
        "warmth": key_warmth,
        "inverted": False,
        "angle": beam_angle,
        "feather": key_feather,
        "luma_min": luma_min,
        "luma_max": luma_max,
        "luma_feather": luma_feather,
        "edge_aware": True,
    }]
    if max_masks >= 2 and recipe != "rim_backlight" and not (suppress_falloff and recipe == "spotlight"):
        f_x0 = round(_clamp(b_x0 - 0.06, 0.01, 0.70), 3)
        f_y0 = round(_clamp(b_y0 - 0.05, 0.01, 0.72), 3)
        f_x1 = round(_clamp(b_x1 + 0.06, min(0.99, f_x0 + 0.26), 0.99), 3)
        f_y1 = round(_clamp(b_y1 + 0.06, min(0.99, f_y0 + 0.22), 0.99), 3)
        actions.append({
            "operation": "create_mask",
            "kind": "radial",
            "name": "Ambient Falloff",
            "start": [f_x0, f_y0],
            "end": [f_x1, f_y1],
            "exposure_ev": round(_clamp(-0.20 * scale, -0.45, -0.10), 2),
            "highlights": -0.10,
            "shadows": -0.08,
            "warmth": -0.06,
            "inverted": True,
            "angle": beam_angle,
            "feather": 0.85,
            "luma_min": 0.0,
            "luma_max": 1.0,
            "luma_feather": DEFAULT_LUMA_FEATHER,
            "edge_aware": False,
        })
    return actions


def analyze_scene_lighting(preview: np.ndarray, question: str = "", goal: str = "", *,
                           roi: tuple[float, float, float, float] | None = None) -> dict[str, Any]:
    """Analyze preview pixels to locate the ridge contour, peak, natural light vector, and sunlit slope."""
    h, w = preview.shape[:2]
    if h < 20 or w < 20:
        return {}
    rgb = preview.astype(np.float32) / 255.0
    luma = _encoded_preview_luma(preview)
    if float(luma.max() - luma.min()) < 0.02:
        return {}
    row_luma = luma.mean(axis=1)

    # 1. Trace 1D skyline / mountain ridge profile across horizontal bins
    mean_luma = float(luma.mean())
    p15_luma = float(np.percentile(luma, 15))
    p90_luma = float(np.percentile(luma, 90))
    if mean_luma < 0.30:
        # preview luma is sRGB-encoded (~Y^(1/2.2)), so linear EV scales by ~2.2 * log2(target / mean_luma)
        rec_exposure_ev = _clamp(2.2 * math.log2(0.285 / max(0.11, mean_luma)) * 0.68, 0.35, 1.10)
    elif mean_luma > 0.56:
        rec_exposure_ev = _clamp(2.2 * math.log2(0.46 / mean_luma) * 0.50, -0.55, -0.10)
    else:
        rec_exposure_ev = 0.25
    rec_shadows = _clamp(0.34 if p15_luma < 0.14 else 0.24, 0.16, 0.42)
    rec_highlights = _clamp(-0.22 if p90_luma > 0.65 else -0.16, -0.35, -0.10)
    r_lo, r_hi = max(2, int(round(h * 0.16))), max(4, min(h - 2, int(round(h * 0.70))))
    gx_full = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy_full = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    edge_energy = gx_full + 1.4 * gy_full
    n_bins = max(4, min(16, w // 2))
    ridge_ys: list[float] = []
    ridge_xs: list[float] = []
    for b in range(n_bins):
        c0 = min(w - 1, int(round(b * w / n_bins)))
        c1 = max(c0 + 1, min(w, int(round((b + 1) * w / n_bins))))
        col_luma = luma[:, c0:c1].mean(axis=1)
        col_edge = edge_energy[:, c0:c1].mean(axis=1)
        best_r_bin = int(round(h * 0.40))
        best_s = -1e9
        for r in range(r_lo, r_hi):
            above_l = float(col_luma[:r].mean())
            r_end = max(r + 1, min(h, r + max(1, int(round(h * 0.18)))))
            below_l = float(col_luma[r:r_end].mean())
            above_e = float(col_edge[:r].mean())
            local_e = float(col_edge[max(0, r - 2):min(h, r + 3)].mean())
            drop = float(col_luma[max(0, r - 3)] - col_luma[min(h - 1, r + 3)])
            s = (above_l - below_l) * 1.6 + drop * 1.2 + (local_e - above_e) * 2.2
            if s > best_s:
                best_s = s
                best_r_bin = r
        ridge_ys.append(_clamp(best_r_bin / max(1, h - 1), 0.18, 0.68))
        ridge_xs.append(round((b + 0.5) / n_bins, 3))

    # Dominant peak in central bins
    central_indices = range(max(0, n_bins // 6), max(1, n_bins - max(1, n_bins // 6)))
    peak_idx = min(central_indices, key=lambda idx: ridge_ys[idx])
    peak_x = _clamp(ridge_xs[peak_idx], 0.25, 0.75)
    peak_y = _clamp(ridge_ys[peak_idx], 0.18, 0.58)
    horizon_y = _clamp(float(np.median(ridge_ys)), 0.22, 0.66)
    best_r = int(round(horizon_y * (h - 1)))
    ridge_relief_span = float(max(ridge_ys) - min(ridge_ys))
    q_combined = f"{question} {goal}"
    wants_center_subject = bool(re.search(
        r"\b(?:center|middle|car|vehicle|road|street|subject|person|seal|sea ?lion|animal|bird|dog|cat|wildlife|spotlight|foreground)s?\b|"
        r"中间|中央|车|车辆|车道|道路|马路|街道|主体|人物|海狮|海豹|动物|聚光|前景",
        q_combined, re.I,
    ))
    wants_mountain = bool(re.search(
        r"\b(?:mountain|ridge|slope|peak|cliff)\b|山|山体|山峰|山脊|山坡",
        q_combined, re.I,
    ))
    is_mountain_scene = wants_mountain or (ridge_relief_span >= 0.07 and not wants_center_subject)

    # 2. Locate natural sky & horizon light source
    sky_rows = max(2, int(round(min(0.28, max(peak_y, horizon_y)) * h)))
    sky_warmth = 0.35 * luma[:sky_rows, :] + 1.80 * np.maximum(0.0, rgb[:sky_rows, :, 0] - rgb[:sky_rows, :, 2] * 0.78)
    col_weights = np.maximum(0.005, sky_warmth.mean(axis=0))
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    top_mask = col_weights >= np.percentile(col_weights, 70)
    source_x = _clamp(float((xs[top_mask] * col_weights[top_mask]).sum() / col_weights[top_mask].sum()), 0.14, 0.86)

    # Check existing sunlit vs shadowed face
    y_top = max(0, min(h - 2, int(round(peak_y * h))))
    y_bot = min(h, max(y_top + 2, int(round(min(0.84, peak_y + 0.36) * h))))
    mid_c = max(1, min(w - 1, int(round((0.50 if not is_mountain_scene else peak_x) * w))))
    span_c = max(1, int(w * 0.22))
    left_face_luma = float((luma[y_top:y_bot, max(0, mid_c - span_c):mid_c] + 0.8 * (rgb[y_top:y_bot, max(0, mid_c - span_c):mid_c, 0] - rgb[y_top:y_bot, max(0, mid_c - span_c):mid_c, 2])).mean())
    right_face_luma = float((luma[y_top:y_bot, mid_c:min(w, mid_c + span_c)] + 0.8 * (rgb[y_top:y_bot, mid_c:min(w, mid_c + span_c), 0] - rgb[y_top:y_bot, mid_c:min(w, mid_c + span_c), 2])).mean())

    # 3. Locate target subject (car/road in central corridor or sun-facing mountain slope)
    if not is_mountain_scene:
        c_lo, c_hi = max(0, int(round(w * 0.33))), min(w, max(2, int(round(w * 0.67))))
        r_sub_lo = max(0, min(h - 2, int(round(max(0.45, horizon_y + 0.05) * h))))
        r_sub_hi = min(h, max(r_sub_lo + 2, int(round(h * 0.76))))
        sub_edge = edge_energy[r_sub_lo:r_sub_hi, c_lo:c_hi]
        if sub_edge.size > 0 and float(sub_edge.sum()) > 1e-6:
            yy, xx = np.meshgrid(
                np.linspace(r_sub_lo / max(1, h - 1), (r_sub_hi - 1) / max(1, h - 1), sub_edge.shape[0]),
                np.linspace(c_lo / max(1, w - 1), (c_hi - 1) / max(1, w - 1), sub_edge.shape[1]),
                indexing="ij",
            )
            p80 = np.percentile(sub_edge, 80)
            hot = sub_edge >= p80
            w_hot = np.maximum(1e-5, sub_edge[hot])
            target_x = _clamp(float((xx[hot] * w_hot).sum() / w_hot.sum()), 0.36, 0.64)
            target_y = _clamp(float((yy[hot] * w_hot).sum() / w_hot.sum()), 0.48, 0.68)
        else:
            target_x, target_y = 0.45, 0.56
        if left_face_luma >= right_face_luma:
            source_x = _clamp(min(source_x, target_x - 0.22), 0.14, 0.32)
        elif abs(source_x - target_x) < 0.18:
            source_x = _clamp(target_x + (0.22 if source_x >= target_x else -0.22), 0.14, 0.86)
        source_y = _clamp(horizon_y - 0.12, 0.16, 0.30)
    else:
        slope_bias_x = 0.05 if (right_face_luma >= left_face_luma * 0.98 and source_x <= 0.54) else (-0.05 if source_x > 0.56 else 0.03)
        band = luma[y_top:y_bot, :]
        gx = np.abs(np.diff(band, axis=1, prepend=band[:, :1]))
        gy = np.abs(np.diff(band, axis=0, prepend=band[:1, :]))
        relief = (gx + gy) * (1.20 - np.abs(band - 0.28))
        if relief.size > 0 and float(relief.sum()) > 1e-6:
            yy, xx = np.meshgrid(
                np.linspace(y_top / max(1, h - 1), (y_bot - 1) / max(1, h - 1), band.shape[0]),
                np.linspace(0.0, 1.0, w),
                indexing="ij",
            )
            p82 = np.percentile(relief, 82)
            salient = relief >= p82
            w_sal = np.maximum(1e-5, relief[salient])
            sal_x = float((xx[salient] * w_sal).sum() / w_sal.sum())
            sal_y = float((yy[salient] * w_sal).sum() / w_sal.sum())
        else:
            sal_x = peak_x
            sal_y = min(0.68, peak_y + 0.16)
        target_x = _clamp(0.58 * peak_x + 0.42 * sal_x + slope_bias_x, 0.28, 0.72)
        target_y = _clamp(max(peak_y + 0.17, 0.55 * (peak_y + 0.18) + 0.45 * sal_y), peak_y + 0.15, 0.72)
        if abs(source_x - target_x) < 0.15:
            source_x = _clamp(target_x + (-0.20 if slope_bias_x >= 0 else 0.20), 0.16, 0.84)
        source_y = _clamp(peak_y - 0.04, 0.14, 0.34)

    # 4. Compute scene-anchored directional mask geometry & grazing angle
    if source_x <= target_x:
        dir_cn, dir_en = "左上方天际破云斜射光", "upper-left breaking sky light"
    else:
        dir_cn, dir_en = "右上方天际斜射霞光", "upper-right grazing twilight light"
    dx_px = (target_x - source_x) * w
    dy_px = (target_y - source_y) * h
    raw_deg = math.degrees(math.atan2(dy_px, dx_px))
    if raw_deg > 90.0:
        raw_deg -= 180.0
    elif raw_deg < -90.0:
        raw_deg += 180.0
    ridge_left = float(np.mean(ridge_ys[:4]))
    ridge_center = float(np.mean(ridge_ys[5:11]))
    ridge_right = float(np.mean(ridge_ys[12:]))
    if is_mountain_scene:
        # Center the directional light beam on the detected sunlit ridge/slope (target_x, target_y)
        ridge_top = _clamp(max(0.24, min(peak_y, horizon_y) - 0.01), 0.24, 0.42)
        ridge_bot = _clamp(max(target_y + 0.24, ridge_top + 0.48), 0.72, 0.90)
        left_x = _clamp(target_x - 0.44, 0.02, 0.22)
        right_x = _clamp(target_x + 0.44, max(left_x + 0.64, 0.78), 0.98)
        beam_start = (round(left_x, 2), round(ridge_top, 2))
        beam_end = (round(right_x, 2), round(ridge_bot, 2))
        ridge_tilt = (ridge_right - ridge_left) * 42.0
        grazing_sign = 1.0 if source_x <= target_x else -1.0
        beam_angle = round(_clamp(ridge_tilt + grazing_sign * 10.0, -18.0, 18.0), 1)
    else:
        # Place strictly below the sky horizon along the street/subject corridor (never floating in the open sky)
        top_y = _clamp(max(0.38, horizon_y + 0.01), 0.36, 0.52)
        bot_y = _clamp(max(target_y + 0.26, top_y + 0.40), 0.74, 0.88)
        left_x = _clamp(min(source_x, target_x - 0.28), 0.14, 0.28)
        right_x = _clamp(max(target_x + 0.32, left_x + 0.58), 0.76, 0.90)
        beam_start = (round(left_x, 2), round(top_y, 2))
        beam_end = (round(right_x, 2), round(bot_y, 2))
        beam_angle = round(_clamp(raw_deg * 0.45, -24.0, 24.0), 1)
    terrain_luma = float(luma[best_r:, :].mean()) if best_r < h else mean_luma
    sky_luma = float(luma[:best_r, :].mean()) if best_r > 0 else mean_luma
    subject_candidates = _detect_foreground_subjects(luma, edge_energy, horizon_y)
    selected_id = None
    spotlight_override: dict[str, Any] | None = None
    if roi is not None:
        selected_id = _selected_subject_id(subject_candidates, roi)
        primary_box = roi
        target_x, target_y = (roi[0] + roi[2]) / 2, (roi[1] + roi[3]) / 2
        bounds = _roi_pixel_bounds(luma.shape, roi)
        primary_luma_p85, primary_bg_p25, primary_sky_backed = _lighting_limits(
            luma, edge_energy, bounds, mean_luma)
        spotlight_override = _selected_spotlight_override(luma, bounds, primary_bg_p25)
        x0, y0, x1, y1 = bounds
        primary_dark = bool(luma[y0:y1, x0:x1].mean() < mean_luma - .025)
    elif (not is_mountain_scene) and subject_candidates:
        primary = subject_candidates[0]
        target_x = _clamp(primary["center"][0], 0.08, 0.92)
        target_y = _clamp(primary["center"][1], 0.14, 0.90)
        primary_box = tuple(primary["bbox"])
        primary_dark = bool(primary["is_dark_subject"])
        primary_sky_backed = bool(primary.get("sky_backed_silhouette", False))
        primary_luma_p85 = primary.get("subject_luma_p85")
        primary_bg_p25 = primary.get("backdrop_luma_p25")
    else:
        primary_box = (
            _clamp(target_x - 0.16, 0.05, 0.72),
            _clamp(target_y - 0.12, 0.08, 0.72),
            _clamp(target_x + 0.16, 0.28, 0.95),
            _clamp(target_y + 0.12, 0.28, 0.92),
        )
        primary_dark = bool(mean_luma < 0.35)
        primary_sky_backed = False
        primary_luma_p85 = None
        primary_bg_p25 = None
    sp_sky_backed = True if spotlight_override is not None else primary_sky_backed
    sp_luma_p85 = spotlight_override["foreground_luma_p90"] if spotlight_override is not None else primary_luma_p85
    sp_bg_p25 = spotlight_override["backdrop_luma_p25"] if spotlight_override is not None else primary_bg_p25
    sp_suppress_falloff = bool(spotlight_override and spotlight_override.get("suppress_falloff", False))
    recommended_recipes = {
        "spotlight": build_overhead_spotlight_actions(
            primary_box,
            (round(source_x, 2), round(source_y, 2)),
            is_dark_subject=primary_dark,
            recipe="spotlight",
            sky_backed_silhouette=sp_sky_backed,
            subject_luma_p85=sp_luma_p85,
            backdrop_luma_p25=sp_bg_p25,
            suppress_falloff=sp_suppress_falloff,
        ),
        "sunbeam": build_overhead_spotlight_actions(
            primary_box,
            (round(source_x, 2), round(source_y, 2)),
            is_dark_subject=primary_dark,
            recipe="sunbeam",
            sky_backed_silhouette=primary_sky_backed,
            subject_luma_p85=primary_luma_p85,
            backdrop_luma_p25=primary_bg_p25,
        ),
    }

    return {
        "horizon_y": horizon_y,
        "peak_x": peak_x,
        "peak_y": peak_y,
        "ridge_y_left": round(ridge_left, 2),
        "ridge_y_center": round(ridge_center, 2),
        "ridge_y_right": round(ridge_right, 2),
        "source_x": round(source_x, 2),
        "source_y": round(source_y, 2),
        "dir_cn": dir_cn,
        "dir_en": dir_en,
        "target_x": round(target_x, 2),
        "target_y": round(target_y, 2),
        "beam_start": (round(beam_start[0], 2), round(beam_start[1], 2)),
        "beam_end": (round(beam_end[0], 2), round(beam_end[1], 2)),
        "beam_angle": beam_angle,
        "terrain_luma": terrain_luma,
        "sky_luma": sky_luma,
        "mean_luma": mean_luma,
        "rec_exposure_ev": rec_exposure_ev,
        "rec_shadows": rec_shadows,
        "rec_highlights": rec_highlights,
        "is_mountain_scene": is_mountain_scene,
        "subject_candidates": subject_candidates,
        "selected_subject_id": selected_id,
        "lighting_target": {
            "bbox": list(primary_box), "is_dark_subject": primary_dark,
            "sky_backed_silhouette": primary_sky_backed, "subject_luma_p85": primary_luma_p85,
            "backdrop_luma_p25": primary_bg_p25,
            "source": "selected_region" if roi is not None else (
                "contrast" if subject_candidates and not is_mountain_scene else "scene"),
            **({"spotlight_override": spotlight_override} if spotlight_override is not None else {}),
        },
        "recommended_recipes": recommended_recipes,
    }


def _mask_item_label(mask: LinearGradient) -> str:
    kind = "radial" if isinstance(mask, RadialGradient) else "linear"
    extra_notes = []
    if mask.has_luma_range:
        extra_notes.append(f"luma {mask.luma_min:.2f}..{mask.luma_max:.2f}")
    if mask.edge_aware:
        extra_notes.append("edge-aware")
    extra_suffix = (", " + ", ".join(extra_notes)) if extra_notes else ""
    angle = mask.angle if isinstance(mask, RadialGradient) else 0.0
    feather = mask.feather if isinstance(mask, RadialGradient) else 0.0
    return (
        f"{mask.name} ({kind}) {mask.start} → {mask.end}, exposure {mask.exposure_ev:g} EV, "
        f"warmth {mask.warmth:g}, highlights {mask.highlights:g}, shadows {mask.shadows:g}, "
        f"invert {mask.inverted}, angle {angle:g}°, feather {feather:g}{extra_suffix}"
    )


def _format_field_item_label(param: str, value: Any) -> str:
    if param == "rgb_curve":
        return f"RGB curve → {value}"
    if param == "raw_options" and isinstance(value, RawOptions):
        return f"White balance → {value.wb_mode} {value.wb_gains}"
    if param == "local_gradients" and isinstance(value, tuple):
        if not value:
            return "Clear local masks"
        names = ", ".join(getattr(m, "name", "Mask") for m in value)
        return f"Local masks ({len(value)}): {names}"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        unit = " EV" if param == "exposure_ev" else ""
        return f"{param} → {value:g}{unit}"
    return f"{param} → {value}"


def _build_lighting_items(
    mapped_masks: Sequence[LinearGradient],
    coord_changes: Sequence[tuple[str, Any]] = (),
) -> tuple[CoachActionItem, ...]:
    items: list[CoachActionItem] = []
    idx = 0
    for param, val in coord_changes:
        if param == "local_gradients":
            continue
        items.append(
            CoachActionItem(
                id=f"item:{idx}:{param}",
                group=action_group_for_path(param),
                label=_format_field_item_label(param, val),
                parameter=param,
                path=param,
                kind="set_field",
                target_value=val,
                focus_control=param,
            )
        )
        idx += 1
    for mask in mapped_masks:
        items.append(
            CoachActionItem(
                id=f"item:{idx}:local_gradients.{mask.id}",
                group="local_masks",
                label=_mask_item_label(mask),
                parameter="local_gradients",
                path=f"local_gradients.{mask.id}",
                kind="append_mask",
                target_value=mask,
                focus_control=f"local_gradients.{mask.id}",
                mask_id=mask.id,
            )
        )
        idx += 1
    return tuple(items)


def _upsert_gradients(existing: tuple[LinearGradient, ...],
                      new_masks: Sequence[LinearGradient]) -> tuple[LinearGradient, ...]:
    check_mask_space(existing, sum(all(m.id != g.id for g in existing) for m in new_masks))
    result = list(existing)
    for mask in new_masks:
        idx = next((i for i, g in enumerate(result)
                    if g.id == mask.id), None)
        if idx is not None:
            result[idx] = replace(mask, id=result[idx].id)
        else:
            result.append(mask)
    validate_gradients(tuple(result))
    return tuple(result)


def make_lighting_action(recipe_id: str, values: EditValues,
                         custom_ev: float | None = None,
                         custom_start: tuple[float, float] | None = None,
                         custom_end: tuple[float, float] | None = None,
                         *,
                         custom_warmth: float | None = None,
                         custom_angle: float | None = None,
                         custom_highlights: float | None = None,
                         custom_shadows: float | None = None,
                         custom_feather: float | None = None,
                         preview: np.ndarray | None = None,
                         question: str = "", source_size=None) -> CoachAction:
    """Build a single-transaction Local Mask artificial lighting action."""
    existing = values.local_gradients
    scene = analyze_scene_lighting(preview, question=question) if isinstance(preview, np.ndarray) and preview.ndim == 3 else None

    def upsert(masks):
        mapped = [map_preview_mask(mask, values, source_size) for mask in masks]
        return mapped, _upsert_gradients(existing, mapped)

    if recipe_id in ("mountain_beam", "light_beam"):
        is_mountain = (
            recipe_id == "mountain_beam"
            and not re.search(r"\b(?:car|road|street|vehicle|person)\b|车|车辆|车道|道路|马路|街道|人物", question, re.I)
            and (not scene or scene.get("is_mountain_scene", True) or bool(re.search(r"\b(?:mountain|ridge|slope|peak|cliff)\b|山|山体|山峰|山脊|山坡", question, re.I)))
        )
        ev = 0.68 if custom_ev is None else custom_ev
        start = custom_start or (scene["beam_start"] if scene else ((0.04, 0.29) if is_mountain else (0.16, 0.40)))
        end = custom_end or (scene["beam_end"] if scene else ((0.96, 0.75) if is_mountain else (0.86, 0.84)))
        warmth = (0.56 if is_mountain else 0.52) if custom_warmth is None else custom_warmth
        angle = _clamp(custom_angle if custom_angle is not None else (scene["beam_angle"] if scene else (12.0 if is_mountain else 18.0)), -90.0, 90.0)
        hl = _clamp(custom_highlights if custom_highlights is not None else 0.16, -1.0, 1.0)
        sh = _clamp(custom_shadows if custom_shadows is not None else 0.30, -1.0, 1.0)
        feather = _clamp(custom_feather if custom_feather is not None else 0.82, 0.0, 1.0)
        beam_id = "coach-mountain-beam" if is_mountain else "coach-light-beam"
        beam_name = "Mountain Beam" if is_mountain else "Light Beam"
        falloff_id = "coach-valley-falloff" if is_mountain else "coach-ambient-falloff"
        falloff_name = "Valley Falloff" if is_mountain else "Ambient Falloff"
        beam = RadialGradient(
            id=beam_id,
            name=beam_name,
            start=start,
            end=end,
            exposure_ev=ev,
            highlights=hl,
            shadows=sh,
            feather=feather,
            warmth=warmth,
            angle=angle,
        )
        if is_mountain:
            falloff: LinearGradient = LinearGradient(
                id=falloff_id,
                name=falloff_name,
                start=(0.50, 0.02),
                end=(0.50, _clamp(start[1] + 0.08, 0.32, 0.46)),
                exposure_ev=-0.28,
                highlights=-0.26,
                shadows=-0.08,
                warmth=-0.16,
            )
        else:
            falloff = RadialGradient(
                id=falloff_id,
                name=falloff_name,
                start=(_clamp(start[0] - 0.06, 0.04, 0.80), _clamp(start[1] - 0.04, 0.28, 0.80)),
                end=(_clamp(end[0] + 0.06, 0.20, 0.96), _clamp(end[1] + 0.06, 0.40, 0.96)),
                exposure_ev=-0.26,
                highlights=-0.16,
                shadows=-0.14,
                inverted=True,
                feather=0.84,
                warmth=-0.16,
                angle=angle,
            )
        masks = [beam, falloff]
        mapped_masks, updated = upsert(masks)
        target = beam.id
        coord_changes: list[tuple[str, Any]] = []
        if abs(values.exposure_ev) < 0.15:
            base_ev = scene["rec_exposure_ev"] if scene else (0.50 if is_mountain else 0.40)
            coord_changes.append(("exposure_ev", base_ev))
        if abs(values.highlights) < 0.08:
            coord_changes.append(("highlights", scene["rec_highlights"] if scene else -0.16))
        if abs(values.shadows) < 0.08:
            coord_changes.append(("shadows", scene["rec_shadows"] if scene else 0.26))
        if abs(values.whites) < 0.08:
            coord_changes.append(("whites", 0.18 if is_mountain else 0.15))
        if abs(values.blacks) < 0.05:
            coord_changes.append(("blacks", -0.06))
        if abs(values.contrast) < 0.06:
            coord_changes.append(("contrast", 0.06))
        if abs(values.vibrance) < 0.08:
            coord_changes.append(("vibrance", 0.24 if is_mountain else 0.20))
        if values.rgb_curve == ((0.0, 0.0), (1.0, 1.0)):
            coord_changes.append(("rgb_curve", ((0.0, 0.0), (0.08, 0.07), (0.28, 0.32), (0.56, 0.62), (0.82, 0.86), (1.0, 1.0))))
        coord_changes.append(("local_gradients", updated))
        label = f"Apply {beam_name} + {falloff_name} & Tonal Grade ({ev:+.2f} EV, Warmth {warmth:+.2f})"
        return CoachAction(
            id=f"lighting.{recipe_id}",
            label=label,
            parameter="local_gradients",
            new_value=updated,
            focus_control=f"local_gradients.{target}",
            changes=tuple(coord_changes),
            items=_build_lighting_items(mapped_masks, coord_changes),
        )
    if recipe_id == "sunbeam":
        ev = _clamp(custom_ev if custom_ev is not None else 0.58, -3.0, 3.0)
        if scene:
            sx, sy = scene["source_x"], scene["source_y"]
            tx, ty = scene["target_x"], scene["target_y"]
            s_pt = (_clamp(min(sx, tx) - 0.22, 0.06, 0.45), _clamp(min(sy - 0.10, 0.06), 0.02, 0.18))
            e_pt = (_clamp(max(sx, tx) + 0.28, 0.55, 0.94), _clamp(max(ty + 0.16, 0.64), 0.58, 0.86))
            ang = _clamp(scene["beam_angle"], -35.0, 35.0)
        else:
            s_pt, e_pt, ang = (0.18, 0.02), (0.82, 0.68), 0.0
        mask = RadialGradient(
            id="coach-sunbeam",
            name="Sunbeam Glow",
            start=custom_start or s_pt,
            end=custom_end or e_pt,
            exposure_ev=ev,
            highlights=0.22,
            shadows=0.28,
            feather=0.82,
            warmth=0.48,
            angle=ang,
        )
        mapped_masks, updated = upsert([mask])
        target = mask.id
        return CoachAction(
            id="lighting.sunbeam",
            label=f"Add Sunbeam Glow mask ({ev:+.2f} EV)",
            parameter="local_gradients",
            new_value=updated,
            focus_control=f"local_gradients.{target}",
            items=_build_lighting_items(mapped_masks),
        )

    if recipe_id == "window_light":
        ev = _clamp(custom_ev if custom_ev is not None else 0.52, -3.0, 3.0)
        from_right = bool(scene and scene["source_x"] > scene["target_x"])
        if scene:
            tx, ty = scene["target_x"], scene["target_y"]
            k_start = (0.94, _clamp(ty - 0.24, 0.10, 0.40)) if from_right else (0.06, _clamp(ty - 0.24, 0.10, 0.40))
            k_end = (_clamp(tx - 0.14, 0.22, 0.52) if from_right else _clamp(tx + 0.14, 0.48, 0.78), _clamp(ty + 0.14, 0.50, 0.82))
            f_start = (0.06, _clamp(ty + 0.22, 0.58, 0.88)) if from_right else (0.94, _clamp(ty + 0.22, 0.58, 0.88))
            f_end = (_clamp(tx + 0.06, 0.35, 0.65) if from_right else _clamp(tx - 0.06, 0.35, 0.65), _clamp(ty - 0.06, 0.32, 0.62))
        else:
            k_start, k_end = (0.06, 0.22), (0.68, 0.66)
            f_start, f_end = (0.94, 0.78), (0.42, 0.42)
        key_mask = LinearGradient(
            id="coach-window-key",
            name="Window Light",
            start=custom_start or k_start,
            end=custom_end or k_end,
            exposure_ev=ev,
            highlights=0.18,
            shadows=0.22,
            warmth=0.36,
        )
        falloff_mask = LinearGradient(
            id="coach-window-falloff",
            name="Shadow Falloff",
            start=f_start,
            end=f_end,
            exposure_ev=-0.26,
            highlights=-0.10,
            shadows=-0.15,
            warmth=-0.12,
        )
        masks = [key_mask, falloff_mask]
        mapped_masks, updated = upsert(masks)
        target = key_mask.id
        return CoachAction(
            id="lighting.window_light",
            label=f"Add Side Window Light ({ev:+.2f} EV)",
            parameter="local_gradients",
            new_value=updated,
            focus_control=f"local_gradients.{target}",
            items=_build_lighting_items(mapped_masks),
        )

    if recipe_id == "rim_backlight":
        ev = _clamp(custom_ev if custom_ev is not None else 0.60, -3.0, 3.0)
        if scene:
            px, py = scene["peak_x"], scene["peak_y"]
            s_pt = (_clamp(px - 0.30, 0.08, 0.46), _clamp(py - 0.14, 0.06, 0.36))
            e_pt = (_clamp(px + 0.30, 0.54, 0.92), _clamp(py + 0.26, 0.42, 0.78))
        else:
            s_pt, e_pt = (0.22, 0.08), (0.78, 0.64)
        mask = RadialGradient(
            id="coach-rim-backlight",
            name="Backlight Glow",
            start=custom_start or s_pt,
            end=custom_end or e_pt,
            exposure_ev=ev,
            highlights=0.28,
            shadows=0.35,
            feather=0.85,
            warmth=0.42,
        )
        mapped_masks, updated = upsert([mask])
        target = mask.id
        return CoachAction(
            id="lighting.rim_backlight",
            label=f"Add Backlight Glow mask ({ev:+.2f} EV)",
            parameter="local_gradients",
            new_value=updated,
            focus_control=f"local_gradients.{target}",
            items=_build_lighting_items(mapped_masks),
        )

    if recipe_id == "sky_filter":
        ev = _clamp(custom_ev if custom_ev is not None else -0.45, -3.0, 3.0)
        end_y = _clamp(scene["horizon_y"] + 0.06, 0.28, 0.62) if scene else 0.48
        mask = LinearGradient(
            id="coach-sky-filter",
            name="Sky Filter",
            start=custom_start or (0.50, 0.04),
            end=custom_end or (0.50, end_y),
            exposure_ev=ev,
            highlights=-0.35,
            shadows=0.0,
            warmth=-0.12,
        )
        mapped_masks, updated = upsert([mask])
        target = mask.id
        return CoachAction(
            id="lighting.sky_filter",
            label=f"Add Sky Filter mask ({ev:+.2f} EV)",
            parameter="local_gradients",
            new_value=updated,
            focus_control=f"local_gradients.{target}",
            items=_build_lighting_items(mapped_masks),
        )

    if recipe_id == "foreground_fill":
        ev = _clamp(custom_ev if custom_ev is not None else 0.38, -3.0, 3.0)
        end_y = _clamp(max(scene["horizon_y"] + 0.08, scene["target_y"] - 0.04), 0.38, 0.68) if scene else 0.50
        mask = LinearGradient(
            id="coach-foreground-fill",
            name="Foreground Fill",
            start=custom_start or (0.50, 0.94),
            end=custom_end or (0.50, end_y),
            exposure_ev=ev,
            highlights=0.0,
            shadows=0.32,
            warmth=0.22,
        )
        mapped_masks, updated = upsert([mask])
        target = mask.id
        return CoachAction(
            id="lighting.foreground_fill",
            label=f"Add Foreground Fill mask ({ev:+.2f} EV)",
            parameter="local_gradients",
            new_value=updated,
            focus_control=f"local_gradients.{target}",
            items=_build_lighting_items(mapped_masks),
        )

    # Default recipe: Overhead 3D Subject Spotlight + Ambient Falloff (anchored on upper subject crest)
    ev = _clamp(custom_ev if custom_ev is not None else 0.46, -3.0, 3.0)
    ang = _clamp(custom_angle if custom_angle is not None else 0.0, -90.0, 90.0)
    luma_min = 0.0
    luma_max = 1.0
    luma_feather = DEFAULT_LUMA_FEATHER
    edge_aware = False
    if scene and scene.get("subject_candidates"):
        cand = scene["subject_candidates"][0]
        rig = build_overhead_spotlight_actions(
            cand["bbox"],
            (scene["source_x"], scene["source_y"]),
            is_dark_subject=bool(cand.get("is_dark_subject", True)),
            recipe="spotlight",
            sky_backed_silhouette=bool(cand.get("sky_backed_silhouette", False)),
            subject_luma_p85=cand.get("subject_luma_p85"),
            backdrop_luma_p25=cand.get("backdrop_luma_p25"),
        )
        k_spec, f_spec = rig[0], rig[1]
        k_start = tuple(k_spec["start"])
        k_end = tuple(k_spec["end"])
        a_start = tuple(f_spec["start"])
        a_end = tuple(f_spec["end"])
        if custom_ev is None:
            ev = float(k_spec["exposure_ev"])
        if custom_angle is None:
            ang = float(k_spec["angle"])
        hl = float(k_spec["highlights"])
        sh = float(k_spec["shadows"])
        feather = float(k_spec["feather"])
        w_spot = float(k_spec["warmth"])
        luma_min = float(k_spec.get("luma_min", 0.0))
        luma_max = float(k_spec.get("luma_max", 1.0))
        luma_feather = float(k_spec.get("luma_feather", DEFAULT_LUMA_FEATHER))
        edge_aware = bool(k_spec.get("edge_aware", False))
    elif scene:
        tx, ty = scene["target_x"], scene["target_y"]
        k_start = (_clamp(tx - 0.24, 0.08, 0.52), _clamp(ty - 0.28, 0.08, 0.52))
        k_end = (_clamp(tx + 0.24, 0.48, 0.92), _clamp(ty + 0.22, 0.46, 0.92))
        a_start = (_clamp(k_start[0] - 0.06, 0.04, 0.46), _clamp(k_start[1] - 0.06, 0.04, 0.48))
        a_end = (_clamp(k_end[0] + 0.06, 0.54, 0.96), _clamp(k_end[1] + 0.06, 0.52, 0.96))
        hl, sh, feather, w_spot = 0.20, 0.34, 0.78, 0.34
    else:
        k_start, k_end = (0.24, 0.16), (0.76, 0.84)
        a_start, a_end = (0.18, 0.12), (0.82, 0.88)
        hl, sh, feather, w_spot = 0.14, 0.28, 0.72, 0.0
    key_light = RadialGradient(
        id="coach-key-light",
        name="Key Light",
        start=custom_start or k_start,
        end=custom_end or k_end,
        exposure_ev=ev,
        highlights=hl if custom_highlights is None else _clamp(custom_highlights, -1.0, 1.0),
        shadows=sh if custom_shadows is None else _clamp(custom_shadows, -1.0, 1.0),
        feather=feather if custom_feather is None else _clamp(custom_feather, 0.0, 1.0),
        warmth=w_spot if custom_warmth is None else _clamp(custom_warmth, -1.0, 1.0),
        angle=ang,
        luma_min=luma_min,
        luma_max=luma_max,
        luma_feather=luma_feather,
        edge_aware=edge_aware,
    )
    ambient_falloff = RadialGradient(
        id="coach-ambient-falloff",
        name="Ambient Falloff",
        start=a_start,
        end=a_end,
        exposure_ev=-0.28,
        highlights=-0.14,
        shadows=-0.12,
        inverted=True,
        feather=0.78,
        warmth=-0.10,
        angle=ang,
    )
    masks = [key_light, ambient_falloff]
    mapped_masks, updated = upsert(masks)
    target = key_light.id
    label = f"Add 3D Spotlight + Falloff ({ev:+.2f} EV)"
    return CoachAction(
        id="lighting.spotlight",
        label=label,
        parameter="local_gradients",
        new_value=updated,
        focus_control=f"local_gradients.{target}",
        items=_build_lighting_items(mapped_masks),
    )



class MaskCapacityError(ValueError):
    pass


def check_mask_space(existing, needed):
    free = 4 - len(existing)
    if needed > free:
        raise MaskCapacityError(f"This suggestion needs {needed} free mask slots. Available: {free}.")


def map_preview_mask(mask, values, size):
    """Map normalized preview geometry into oriented source pixels."""
    comp, distortion = values.composition, values.lens_corrections.distortion
    if comp.angle == 0 and comp.crop == (0, 0, 1, 1) and not distortion:
        return mask
    if not size or min(size) <= 0:
        raise ValueError("Original image dimensions are needed to position this mask.")
    canvas = np.asarray(output_size(size, comp))

    def mapped(point):
        return np.asarray(source_point(point, size, comp, distortion=distortion))

    start, end = np.asarray(mask.start) * canvas, np.asarray(mask.end) * canvas
    if not isinstance(mask, RadialGradient) or (not comp.angle and not distortion):
        return replace(mask, start=tuple(mapped(start)/size), end=tuple(mapped(end)/size))
    center = (start + end) / 2
    theta = math.radians(mask.angle)
    c, s = math.cos(theta), math.sin(theta)
    rx, ry = abs(end - start) / 2
    axes = np.array([[rx*c, rx*s], [-ry*s, ry*c]])
    origin = mapped(center)
    # A radial mask remains an ellipse. Fit its axes from the mapped diameters.
    basis = np.column_stack([(mapped(center+a) - mapped(center-a))/2 for a in axes])
    rotation, radii, _ = np.linalg.svd(basis)
    angle = (math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])) + 90) % 180 - 90
    return replace(mask, start=tuple((origin-radii)/size), end=tuple((origin+radii)/size), angle=angle)


SCALARS = {"exposure_ev", "contrast", "saturation", "highlights", "shadows", "whites", "blacks", "vibrance"}


def strict_object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


NUMBER = {"type": "number"}
POINT = {"type": "array", "items": NUMBER}
ACTION_SCHEMA = {"type": "array", "items": {"anyOf": [
    strict_object({"operation": {"type": "string", "enum": ["set", "add"]},
                   "parameter": {"type": "string"}, "value": NUMBER}),
    strict_object({"operation": {"type": "string", "enum": ["set_curve"]},
                   "points": {"type": "array", "items": POINT}}),
    strict_object({"operation": {"type": "string", "enum": ["set_wb"]},
                   "mode": {"type": "string", "enum": ["camera", "custom"]}, "gains": POINT}),
    strict_object({"operation": {"type": "string", "enum": ["create_mask"]},
                   "kind": {"type": "string", "enum": ["radial", "linear"]},
                   "name": {"type": "string"}, "start": POINT, "end": POINT,
                   "exposure_ev": NUMBER, "warmth": NUMBER, "highlights": NUMBER, "shadows": NUMBER,
                   "inverted": {"type": "boolean"}, "angle": NUMBER, "feather": NUMBER,
                   "luma_min": NUMBER, "luma_max": NUMBER, "luma_feather": NUMBER,
                   "edge_aware": {"type": "boolean"}}),
]}}


class CoachActionValueError(ValueError):
    def __init__(self, index: int, reason: str, message: str, *, field: str = "value"):
        super().__init__(message)
        self.path = f"actions[{index}].{field}"
        self.reason = reason


_MASK_PATCH_BOUNDS: dict[str, tuple[float, float]] = {
    "exposure_ev": (-3.0, 3.0),
    "warmth": (-1.0, 1.0),
    "highlights": (-1.0, 1.0),
    "shadows": (-1.0, 1.0),
    "angle": (-90.0, 90.0),
    "feather": (0.0, 1.0),
    "luma_min": (0.0, 1.0),
    "luma_max": (0.0, 1.0),
    "luma_feather": (0.0, 1.0),
}


def resolve_actions(items, baseline, size=None):
    """Resolve the complete proposal once against the request's immutable edit state."""
    if not isinstance(items, list) or len(items) > 24:
        raise ValueError("Invalid action list.")
    values, targets, labels, seen = baseline, {}, [], set()
    action_items: list[CoachActionItem] = []
    focus_control = ""
    masks_needed = sum(isinstance(item, dict) and item.get("operation") == "create_mask" for item in items)
    check_mask_space(values.local_gradients, masks_needed)
    staged_mask_patches: dict[str, dict[str, Any]] = {}
    staged_mask_indices: dict[str, int] = {}
    new_masks: list[LinearGradient] = []
    touched_local_gradients = False
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("Invalid action.")
        op = item.get("operation")
        deferred_mask_patch = False
        if op in ("set", "add") and set(item) == {"operation", "parameter", "value"}:
            path, number = item["parameter"], item["value"]
            if not isinstance(path, str) or type(number) not in (int, float) or not math.isfinite(number):
                raise ValueError("Invalid numeric adjustment.")
            if path in seen:
                raise CoachActionValueError(idx, "duplicate_control", "Include a control only once per proposal.", field="parameter")
            seen.add(path)
            parts = path.split(".")
            name = parts[0]
            control = ".".join(parts[:2]) if name in ("local_gradients", "color_mixer") else path
            def target(current):
                return number if op == "set" else current + number
            item_kind = "set_field"
            field_path: tuple[str, ...] = ()
            mask_id = ""
            if len(parts) == 1 and name in SCALARS:
                value = result = target(getattr(values, name))
                target_value: Any = result
            elif len(parts) == 2 and (name, parts[1]) in {
                ("lens_corrections", "distortion"), ("lens_corrections", "vignetting_ev"),
                ("lens_corrections", "ca_red"), ("lens_corrections", "ca_blue"),
                *(("detail", key) for key in ("sharpening", "masking", "luminance_nr", "chroma_nr"))}:
                group = getattr(values, name)
                result = target(getattr(group, parts[1]))
                try:
                    value = replace(group, **{parts[1]: result})
                except ValueError as exc:
                    raise CoachActionValueError(idx, "out_of_range", str(exc)) from exc
                item_kind = "set_subparam"
                field_path = (parts[1],)
                target_value = result
            elif len(parts) == 3 and name == "color_mixer" and parts[1] in COLOR_KEYS and parts[2] in AXES:
                bands = values.color_mixer.to_dict()
                result = target(bands[parts[1]][parts[2]])
                bands[parts[1]][parts[2]] = result
                value = type(values.color_mixer).from_dict(bands)
                item_kind = "set_subparam"
                field_path = (parts[1], parts[2])
                target_value = result
            elif len(parts) == 2 and name == "color_grading" and parts[1] in ("blend", "balance"):
                result = target(getattr(values.color_grading, parts[1]))
                try:
                    value = replace(values.color_grading, **{parts[1]: result})
                except ValueError as exc:
                    raise CoachActionValueError(idx, "out_of_range", str(exc)) from exc
                item_kind = "set_subparam"
                field_path = (parts[1],)
                target_value = result
            elif len(parts) == 3 and name == "color_grading" and parts[1] in WHEEL_NAMES and parts[2] in WHEEL_FIELDS:
                wheel = getattr(values.color_grading, parts[1])
                current = getattr(wheel, parts[2])
                if op == "add" and parts[2] == "hue":
                    if not (-360.0 < float(number) < 360.0):
                        raise CoachActionValueError(idx, "out_of_range", "Hue delta must be in (-360, 360).")
                    result = (current + float(number)) % 360.0
                    if result == 0.0 or result >= 360.0:
                        result = 0.0
                else:
                    result = target(current)
                try:
                    value = values.color_grading.with_wheel(parts[1], replace(wheel, **{parts[2]: result}))
                except ValueError as exc:
                    raise CoachActionValueError(idx, "out_of_range", str(exc)) from exc
                item_kind = "set_subparam"
                field_path = (parts[1], parts[2])
                target_value = result
            elif len(parts) == 3 and name == "local_gradients":
                mask = next((g for g in baseline.local_gradients if g.id == parts[1]), None)
                prop = parts[2]
                if mask is None or prop not in _MASK_PATCH_BOUNDS or not hasattr(mask, prop):
                    raise ValueError("Unknown mask control.")
                result = target(getattr(mask, prop))
                lo, hi = _MASK_PATCH_BOUNDS[prop]
                if not math.isfinite(result) or not (lo <= float(result) <= hi):
                    raise CoachActionValueError(
                        idx,
                        "out_of_range",
                        f"Expected a finite number from {lo:g} to {hi:g}.",
                    )
                staged_mask_patches.setdefault(mask.id, {})[prop] = float(result)
                if prop in ("luma_min", "luma_max") or mask.id not in staged_mask_indices:
                    staged_mask_indices[mask.id] = idx
                deferred_mask_patch = True
                touched_local_gradients = True
                value = None
                item_kind = "patch_mask"
                field_path = (prop,)
                mask_id = mask.id
                target_value = result
            else:
                raise CoachActionValueError(idx, "unsupported_control", "Unsupported editing control.", field="parameter")
            unit = (
                "°" if name == "color_grading" and parts[-1] == "hue"
                else " EV" if parts[-1] in ("exposure_ev", "vignetting_ev")
                else ""
            )
            label = f"{path} → {result:g}{unit}"
            action_items.append(
                CoachActionItem(
                    id=f"item:{idx}:{path}",
                    group=action_group_for_path(path),
                    label=label,
                    parameter=name,
                    path=path,
                    kind=item_kind,
                    target_value=target_value,
                    focus_control=control,
                    field_path=field_path,
                    mask_id=mask_id,
                )
            )
        elif op == "set_curve" and set(item) == {"operation", "points"}:
            try:
                validated_pts = validate_curve(item["points"])
            except ValueError as exc:
                raise CoachActionValueError(idx, "invalid_curve", str(exc), field="points") from exc
            name, value = "rgb_curve", validated_pts
            control = name
            label = f"RGB curve → {value}"
            action_items.append(
                CoachActionItem(
                    id=f"item:{idx}:rgb_curve",
                    group="light",
                    label=label,
                    parameter="rgb_curve",
                    path="rgb_curve",
                    kind="set_field",
                    target_value=value,
                    focus_control="rgb_curve",
                )
            )
        elif op == "set_wb" and set(item) == {"operation", "mode", "gains"}:
            if not isinstance(item["gains"], list) or any(type(g) not in (float, int) for g in item["gains"]):
                raise ValueError("White balance needs numeric gains.")
            name, value = "raw_options", RawOptions(item["mode"], tuple(item["gains"]))
            control = "white_balance"
            label = f"White balance → {value.wb_mode} {value.wb_gains}"
            action_items.append(
                CoachActionItem(
                    id=f"item:{idx}:raw_options",
                    group="color",
                    label=label,
                    parameter="raw_options",
                    path="raw_options",
                    kind="set_field",
                    target_value=value,
                    focus_control="white_balance",
                )
            )
        elif op == "create_mask" and set(item) in (
            {"operation", "kind", "name", "start", "end", "exposure_ev", "warmth", "highlights", "shadows", "inverted", "angle", "feather"},
            set(ACTION_SCHEMA["items"]["anyOf"][-1]["required"]),
        ):
            fields = {k: item[k] for k in ("name", "start", "end", "inverted", "exposure_ev", "highlights", "shadows", "warmth")}
            fields["id"] = "coach-" + uuid4().hex
            fields["luma_min"] = item.get("luma_min", 0.0)
            fields["luma_max"] = item.get("luma_max", 1.0)
            fields["luma_feather"] = item.get("luma_feather", DEFAULT_LUMA_FEATHER)
            fields["edge_aware"] = item.get("edge_aware", False)
            if item["kind"] == "radial":
                mask = RadialGradient(**fields, angle=item["angle"], feather=item["feather"])
            elif (item["kind"] == "linear" and all(type(item[k]) in (int, float) and item[k] == 0
                                                   for k in ("angle", "feather"))):
                mask = LinearGradient(**fields)
            else:
                raise ValueError("Invalid mask shape.")
            name = "local_gradients"
            control = f"{name}.{mask.id}"
            mapped = map_preview_mask(mask, baseline, size)
            new_masks.append(mapped)
            touched_local_gradients = True
            deferred_mask_patch = True
            value = None
            extra_notes = []
            if mask.has_luma_range:
                extra_notes.append(f"luma {mask.luma_min:.2f}..{mask.luma_max:.2f}")
            if mask.edge_aware:
                extra_notes.append("edge-aware")
            extra_suffix = (", " + ", ".join(extra_notes)) if extra_notes else ""
            label = (f"{mask.name} ({item['kind']}) {mask.start} → {mask.end}, exposure {mask.exposure_ev:g} EV, "
                     f"warmth {mask.warmth:g}, highlights {mask.highlights:g}, shadows {mask.shadows:g}, "
                     f"invert {mask.inverted}, angle {item['angle']:g}°, feather {item['feather']:g}{extra_suffix}")
            action_items.append(
                CoachActionItem(
                    id=f"item:{idx}:{control}",
                    group="local_masks",
                    label=label,
                    parameter="local_gradients",
                    path=control,
                    kind="append_mask",
                    target_value=mapped,
                    focus_control=control,
                    mask_id=mapped.id,
                )
            )
        else:
            raise ValueError("Unknown or incomplete coach action.")
        if op in ("set_curve", "set_wb") and name in targets:
            raise CoachActionValueError(idx, "duplicate_control", "Conflicting actions.", field="operation")
        if not deferred_mask_patch:
            values = replace(values, **{name: value})
            targets[name] = getattr(values, name)
        else:
            targets.setdefault("local_gradients", ())
        labels.append(label)
        if not focus_control or name == "local_gradients":
            focus_control = control
    if touched_local_gradients:
        rebuilt_existing: list[LinearGradient] = []
        for g in baseline.local_gradients:
            patches = staged_mask_patches.get(g.id)
            if patches:
                try:
                    rebuilt_existing.append(replace(g, **patches))
                except ValueError as exc:
                    raise CoachActionValueError(staged_mask_indices[g.id], "out_of_range", str(exc)) from exc
            else:
                rebuilt_existing.append(g)
        final_masks = tuple([*rebuilt_existing, *new_masks])
        validate_gradients(final_masks)
        values = replace(values, local_gradients=final_masks)
        targets["local_gradients"] = values.local_gradients
    if values == baseline:
        return ()
    first = next(iter(targets))
    return (
        CoachAction(
            first,
            " · ".join(labels),
            first,
            targets[first],
            focus_control,
            tuple(targets.items()),
            tuple(action_items),
        ),
    )


def _legacy_action_item(idx: int, param: str, val: Any, label: str, focus: str) -> CoachActionItem:
    """Build a CoachActionItem from a legacy (parameter, value) change without failing on dotted leaves."""
    raw_param = str(param or "")
    parts = raw_param.split(".")
    root = parts[0]
    if isinstance(val, (int, float, bool)):
        defaults = EditValues()
        if len(parts) == 2 and root == "lens_corrections" and parts[1] in type(defaults.lens_corrections).__dataclass_fields__:
            return CoachActionItem(
                id=f"item:{idx}:{raw_param}",
                group=action_group_for_path(raw_param),
                label=label,
                parameter="lens_corrections",
                path=raw_param,
                kind="set_subparam",
                target_value=val,
                focus_control=focus or raw_param,
                field_path=(parts[1],),
            )
        if len(parts) == 2 and root == "detail" and parts[1] in type(defaults.detail).__dataclass_fields__:
            return CoachActionItem(
                id=f"item:{idx}:{raw_param}",
                group=action_group_for_path(raw_param),
                label=label,
                parameter="detail",
                path=raw_param,
                kind="set_subparam",
                target_value=val,
                focus_control=focus or raw_param,
                field_path=(parts[1],),
            )
        if len(parts) == 3 and root == "color_mixer" and parts[1] in COLOR_KEYS and parts[2] in AXES:
            return CoachActionItem(
                id=f"item:{idx}:{raw_param}",
                group=action_group_for_path(raw_param),
                label=label,
                parameter="color_mixer",
                path=raw_param,
                kind="set_subparam",
                target_value=val,
                focus_control=focus or raw_param,
                field_path=(parts[1], parts[2]),
            )
        if root == "color_grading":
            if len(parts) == 2 and parts[1] in ("blend", "balance"):
                return CoachActionItem(
                    id=f"item:{idx}:{raw_param}",
                    group=action_group_for_path(raw_param),
                    label=label,
                    parameter="color_grading",
                    path=raw_param,
                    kind="set_subparam",
                    target_value=val,
                    focus_control=focus or raw_param,
                    field_path=(parts[1],),
                )
            if len(parts) == 3 and parts[1] in WHEEL_NAMES and parts[2] in WHEEL_FIELDS:
                return CoachActionItem(
                    id=f"item:{idx}:{raw_param}",
                    group=action_group_for_path(raw_param),
                    label=label,
                    parameter="color_grading",
                    path=raw_param,
                    kind="set_subparam",
                    target_value=val,
                    focus_control=focus or raw_param,
                    field_path=(parts[1], parts[2]),
                )
        if len(parts) == 3 and root == "local_gradients":
            return CoachActionItem(
                id=f"item:{idx}:{raw_param}",
                group="local_masks",
                label=label,
                parameter="local_gradients",
                path=raw_param,
                kind="patch_mask",
                target_value=val,
                focus_control=focus or f"local_gradients.{parts[1]}",
                field_path=(parts[2],),
                mask_id=parts[1],
            )
    return CoachActionItem(
        id=f"item:{idx}:{raw_param}",
        group=action_group_for_path(raw_param),
        label=label,
        parameter=root,
        path=raw_param,
        kind="set_field",
        target_value=val,
        focus_control=focus or raw_param,
    )


def extract_action_items(
    action: CoachAction,
    baseline: EditValues | None = None,
) -> tuple[CoachActionItem, ...]:
    """Return atomic selectable items for a CoachAction, synthesizing safely for legacy/manual actions."""
    if action.items:
        return action.items
    targets = action.changes or ((action.parameter, action.new_value),)
    if len(targets) == 1 and targets[0][0] != "local_gradients":
        param, val = targets[0]
        return (_legacy_action_item(0, param, val, action.label, action.focus_control or str(param or "")),)
    items: list[CoachActionItem] = []
    idx = 0
    for param, val in targets:
        if param == "local_gradients" and isinstance(val, tuple):
            base_masks = baseline.local_gradients if baseline is not None else ()
            can_split_append = (
                len(val) > len(base_masks)
                and val[: len(base_masks)] == base_masks
                and all(isinstance(g, LinearGradient) for g in val[len(base_masks) :])
            )
            if can_split_append:
                added = val[len(base_masks) :]
                for mask in added:
                    items.append(
                        CoachActionItem(
                            id=f"item:{idx}:local_gradients.{mask.id}",
                            group="local_masks",
                            label=_mask_item_label(mask),
                            parameter="local_gradients",
                            path=f"local_gradients.{mask.id}",
                            kind="append_mask",
                            target_value=mask,
                            focus_control=f"local_gradients.{mask.id}",
                            mask_id=mask.id,
                        )
                    )
                    idx += 1
                if added:
                    continue
        label = action.label if len(targets) == 1 else _format_field_item_label(param, val)
        focus = action.focus_control if len(targets) == 1 else ("white_balance" if param == "raw_options" else param)
        items.append(_legacy_action_item(idx, param, val, label, focus or str(param or "")))
        idx += 1
    return tuple(items)


def group_action_items(
    items: Sequence[CoachActionItem],
) -> tuple[tuple[str, tuple[CoachActionItem, ...]], ...]:
    """Group atomic items into canonical darkroom sections while preserving per-group order."""
    grouped: list[tuple[str, tuple[CoachActionItem, ...]]] = []
    buckets: dict[str, list[CoachActionItem]] = {group: [] for group in ACTION_GROUP_ORDER}
    for item in items:
        group = item.group if item.group in buckets else action_group_for_path(item.path)
        buckets[group].append(item)
    for group in ACTION_GROUP_ORDER:
        if buckets[group]:
            grouped.append((group, tuple(buckets[group])))
    return tuple(grouped)


def compose_action_subset(
    action: CoachAction,
    selected_ids: Iterable[str],
    baseline: EditValues,
) -> CoachAction | None:
    """Compose a validated single-transaction CoachAction from checked item IDs, or None on empty/no-op."""
    if not isinstance(baseline, EditValues):
        raise ValueError("Baseline must be an EditValues instance.")
    if isinstance(selected_ids, (str, bytes)) or not isinstance(selected_ids, Iterable):
        raise ValueError("selected_ids must be an iterable of item IDs.")
    selected_list = list(selected_ids)
    if any(not isinstance(sid, str) for sid in selected_list):
        raise ValueError("All selected action item IDs must be strings.")

    all_items = extract_action_items(action, baseline)
    known_ids = {item.id for item in all_items}
    unknown = [sid for sid in selected_list if sid not in known_ids]
    if unknown:
        raise ValueError(f"Unknown coach action item: {unknown[0]}")

    selected_set = set(selected_list)
    chosen = tuple(item for item in all_items if item.id in selected_set)
    if not chosen:
        return None

    existing_ids = {g.id for g in baseline.local_gradients}
    new_mask_ids: set[str] = set()
    for item in chosen:
        if item.kind == "append_mask":
            mid = item.mask_id or getattr(item.target_value, "id", "")
            if mid and mid not in existing_ids:
                new_mask_ids.add(mid)
    check_mask_space(baseline.local_gradients, len(new_mask_ids))

    values = baseline
    targets: dict[str, Any] = {}
    labels: list[str] = []
    focus_control = ""
    staged_mask_patches: dict[str, dict[str, Any]] = {}
    touched_mask_patch = False

    for item in chosen:
        if item.kind == "set_field":
            if item.parameter not in EditValues.__dataclass_fields__:
                raise ValueError(f"Unsupported editing control: {item.parameter}")
            values = replace(values, **{item.parameter: item.target_value})
        elif item.kind == "set_subparam":
            if item.parameter in ("lens_corrections", "detail") and len(item.field_path) == 1:
                group = getattr(values, item.parameter)
                updated_group = replace(group, **{item.field_path[0]: item.target_value})
                values = replace(values, **{item.parameter: updated_group})
            elif item.parameter == "color_mixer" and len(item.field_path) == 2:
                bands = values.color_mixer.to_dict()
                bands[item.field_path[0]][item.field_path[1]] = item.target_value
                values = replace(values, color_mixer=type(values.color_mixer).from_dict(bands))
            elif item.parameter == "color_grading" and len(item.field_path) == 1:
                values = replace(
                    values,
                    color_grading=replace(values.color_grading, **{item.field_path[0]: item.target_value}),
                )
            elif item.parameter == "color_grading" and len(item.field_path) == 2:
                zone, field = item.field_path
                wheel = getattr(values.color_grading, zone)
                values = replace(
                    values,
                    color_grading=values.color_grading.with_wheel(zone, replace(wheel, **{field: item.target_value})),
                )
            else:
                raise ValueError(f"Unsupported nested editing control: {item.path}")
        elif item.kind == "append_mask":
            if not isinstance(item.target_value, LinearGradient):
                raise ValueError("Invalid local mask target.")
            updated_masks = _upsert_gradients(values.local_gradients, (item.target_value,))
            values = replace(values, local_gradients=updated_masks)
        elif item.kind == "patch_mask":
            if len(item.field_path) != 1:
                raise ValueError("Invalid mask field path.")
            prop = item.field_path[0]
            mask = next((g for g in values.local_gradients if g.id == item.mask_id), None)
            if mask is None or not hasattr(mask, prop):
                raise ValueError("Unknown mask control.")
            staged_mask_patches.setdefault(item.mask_id, {})[prop] = item.target_value
            touched_mask_patch = True
        else:
            raise ValueError(f"Unsupported coach action item kind: {item.kind}")

        if item.kind != "patch_mask":
            targets[item.parameter] = getattr(values, item.parameter)
        else:
            targets.setdefault("local_gradients", ())
        labels.append(item.label)
        if not focus_control or item.parameter == "local_gradients":
            focus_control = item.focus_control or item.path

    if touched_mask_patch:
        updated_masks = tuple(
            replace(g, **staged_mask_patches[g.id]) if g.id in staged_mask_patches else g
            for g in values.local_gradients
        )
        validate_gradients(updated_masks)
        values = replace(values, local_gradients=updated_masks)
        targets["local_gradients"] = values.local_gradients

    if values == baseline:
        return None
    orig_targets = action.changes or ((action.parameter, action.new_value),)
    if len(chosen) == len(all_items) and tuple(targets.items()) == orig_targets:
        return replace(action, items=chosen)
    first = next(iter(targets))
    return CoachAction(
        id=f"{action.id}.subset",
        label=" · ".join(labels),
        parameter=first,
        new_value=targets[first],
        focus_control=focus_control,
        changes=tuple(targets.items()),
        items=chosen,
    )


def apply_action_subset(
    baseline: EditValues,
    action: CoachAction,
    selected_ids: Iterable[str],
) -> EditValues:
    """Return immutable EditValues with only the selected CoachActionItem IDs applied."""
    subset = compose_action_subset(action, selected_ids, baseline)
    if subset is None:
        return baseline
    changes = subset.changes or ((subset.parameter, subset.new_value),)
    return replace(baseline, **dict(changes))


# --- Candidate steering (Round 35) -------------------------------------------------
# A selected trial candidate can be refined through an explicit, user-reviewed follow-up
# question. Nothing here sends requests or mutates state: it only composes bounded prompt
# text and measures style drift between the selected candidate and a later refined reply.

CANDIDATE_STEER_ORDER: tuple[str, ...] = (
    "subtler", "stronger", "protect_highlights", "tighter_mask", "keep_colors",
)
CANDIDATE_STEER_LABELS: dict[str, tuple[str, str]] = {
    "subtler": ("Make it subtler", "更含蓄一些"),
    "stronger": ("Push it a bit further", "再加强一点"),
    "protect_highlights": ("More nuanced highlights", "高光层次更细腻"),
    "tighter_mask": ("Reduce mask feather", "收紧蒙版羽化"),
    "keep_colors": ("Keep colors, refine light only", "保留色彩，只调光影"),
}
_STEER_INSTRUCTIONS: dict[str, tuple[str, str]] = {
    "subtler": (
        "Make the same look subtler: shrink every change toward my current edit without adding new adjustments.",
        "保持同一风格但更含蓄：把每项改动都向当前编辑收敛，不要新增调整。",
    ),
    "stronger": (
        "Push the same look slightly further in the same direction without adding unrelated adjustments.",
        "沿同一方向把这个风格再加强一点，不要新增无关调整。",
    ),
    "protect_highlights": (
        "Keep the look but give the highlights more nuance and separation; only touch Highlights, Whites, Exposure, the RGB curve, or local masks.",
        "保持风格，但让高光层次更细腻、更有分离度；只调整高光、白色、曝光、RGB 曲线或局部蒙版。",
    ),
    "tighter_mask": (
        "Keep the look but reduce the local mask feather so the effect stays tighter on the subject; change only the mask feather.",
        "保持风格，但减小局部蒙版羽化，让效果更集中在主体上；只修改蒙版羽化。",
    ),
    "keep_colors": (
        "Keep every color, white-balance, and grading setting exactly as in this candidate and refine only light and tone.",
        "完全保留该候选的色彩、白平衡与调色设置，只微调光线与影调。",
    ),
}
# Allowed EditValues roots per steer (None = any root, judged by magnitude instead).
_STEER_SCOPE: dict[str, frozenset[str] | None] = {
    "subtler": None,
    "stronger": None,
    "protect_highlights": frozenset({"highlights", "whites", "exposure_ev", "rgb_curve", "local_gradients"}),
    "tighter_mask": frozenset({"local_gradients"}),
    "keep_colors": frozenset((_LIGHT_PARAMETERS - {"base_rendering"}) | {"local_gradients"}),
}
_STEER_MAGNITUDE: dict[str, str] = {"subtler": "shrink", "stronger": "grow"}
_STEER_SCALARS: tuple[str, ...] = (
    "exposure_ev", "contrast", "saturation", "highlights", "shadows", "whites", "blacks", "vibrance",
)
_STEER_MASK_TONE_FIELDS: tuple[str, ...] = ("exposure_ev", "highlights", "shadows", "warmth")
_STEER_IGNORED_ROOTS = frozenset({"goal"})
_STEER_EPS = 1e-6
MAX_STEER_TARGETS = 6
_STEER_LABEL_LIMIT = 80
STEER_QUESTION_LIMIT = 2000


def _item_has_reducible_mask_feather(item: CoachActionItem) -> bool:
    if item.group != "local_masks":
        return False
    if item.kind == "append_mask":
        mask = item.target_value
        if isinstance(mask, RadialGradient) and float(getattr(mask, "feather", 0.0)) > _STEER_EPS:
            return True
        if bool(getattr(mask, "has_luma_range", False)) and float(getattr(mask, "luma_feather", 0.0)) > _STEER_EPS:
            return True
        return False
    if item.kind == "patch_mask":
        prop = item.field_path[0] if item.field_path else ""
        if prop in ("feather", "luma_feather"):
            val = item.target_value
            return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > _STEER_EPS
        return False
    # Legacy whole local_gradients tuple action item
    if isinstance(item.target_value, (tuple, list)):
        return any(
            (isinstance(m, RadialGradient) and float(getattr(m, "feather", 0.0)) > _STEER_EPS)
            or (bool(getattr(m, "has_luma_range", False)) and float(getattr(m, "luma_feather", 0.0)) > _STEER_EPS)
            for m in item.target_value
        )
    return False


def candidate_steer_available(steer_id: str, items: Sequence[CoachActionItem] = ()) -> bool:
    """Return True when a steering preset can apply to the candidate's action items."""
    if steer_id not in _STEER_INSTRUCTIONS:
        return False
    if steer_id == "tighter_mask":
        return any(_item_has_reducible_mask_feather(item) for item in items)
    return True


def _clean_steer_label(label: str) -> str:
    cleaned = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in str(label or ""))
    text = " ".join(cleaned.split())
    if len(text) > _STEER_LABEL_LIMIT:
        text = text[: _STEER_LABEL_LIMIT - 1].rstrip() + "…"
    return text


def steering_header(trial_index: int | None, score: float | None, can_apply: bool | None, *, lang: str = "en") -> str:
    """First line of a steering question; also used to recognize the matching reply."""
    zh = lang == "zh"
    if trial_index is None:
        head = "继续微调这条试调建议" if zh else "Refine the proposed edit"
    else:
        head = f"继续微调试调 {int(trial_index)}" if zh else f"Refine Trial {int(trial_index)}"
    notes: list[str] = []
    if score is not None and math.isfinite(float(score)):
        notes.append(f"{float(score):.1f}/100")
    if can_apply is not None:
        notes.append(("通过核验" if can_apply else "未通过核验") if zh else ("valid" if can_apply else "held"))
    if notes:
        head += (f"（{'，'.join(notes)}）" if zh else f" ({', '.join(notes)})")
    return head


def build_candidate_steering_question(
    steer_id: str,
    *,
    trial_index: int | None = None,
    score: float | None = None,
    can_apply: bool | None = None,
    target_labels: Sequence[str] = (),
    lang: str = "en",
) -> str:
    """Compose a bounded, human-reviewable follow-up question for one selected candidate."""
    if steer_id not in _STEER_INSTRUCTIONS:
        raise ValueError(f"Unknown candidate steer: {steer_id}")
    zh = lang == "zh"
    labels = [lbl for lbl in (_clean_steer_label(x) for x in target_labels) if lbl]
    shown = labels[:MAX_STEER_TARGETS]
    extra = len(labels) - len(shown)
    header = steering_header(trial_index, score, can_apply, lang=lang)
    instruction = _STEER_INSTRUCTIONS[steer_id][1 if zh else 0]
    lines = [f"{header}：{instruction}" if zh else f"{header}: {instruction}"]
    if shown:
        joined = ("；" if zh else "; ").join(shown)
        if extra > 0:
            joined += f"（另有 {extra} 项）" if zh else f" (+{extra} more)"
        lines.append(f"候选目标：{joined}" if zh else f"Candidate targets: {joined}")
    lines.append(
        "其余设置保持与该候选一致，请把完整的微调结果作为一个提案返回；我会先预览再决定是否应用。"
        if zh else
        "Keep everything else from this candidate unchanged and return the full refined edit as one proposal; I will preview it before applying."
    )
    return "\n".join(lines)[:STEER_QUESTION_LIMIT]


def values_after_action(values: EditValues | None, action: CoachAction | None) -> EditValues | None:
    """Return immutable values with all of an action's resolved targets applied, or None."""
    if values is None or action is None:
        return None
    targets = action.changes or ((action.parameter, action.new_value),)
    names = set(EditValues.__dataclass_fields__)
    known = {key: val for key, val in targets if key in names}
    if not known:
        return None
    try:
        return replace(values, **known)
    except (TypeError, ValueError):
        return None


def _steer_same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= _STEER_EPS
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_steer_same(x, y) for x, y in zip(a, b))
    return a == b


def _pair_masks_for_drift(
    base_masks: tuple,
    anchor_masks: tuple,
    refined_masks: tuple,
) -> tuple[list[tuple[Any, Any]], list[str]]:
    """Pair anchor and refined masks: exact ID first, then case-insensitive (type, name), then order."""
    base_ids = {m.id for m in base_masks}
    anchor_existing = {m.id: m for m in anchor_masks if m.id in base_ids}
    refined_existing = {m.id: m for m in refined_masks if m.id in base_ids}
    pairs: list[tuple[Any, Any]] = []
    unmatched: list[str] = []

    for mid in sorted(anchor_existing.keys() - refined_existing.keys()):
        unmatched.append(f"local_gradients.{mid}.removed")
    for mid in sorted(refined_existing.keys() - anchor_existing.keys()):
        unmatched.append(f"local_gradients.{mid}.added")
    for mid in sorted(anchor_existing.keys() & refined_existing.keys()):
        pairs.append((anchor_existing[mid], refined_existing[mid]))

    anchor_new = [m for m in anchor_masks if m.id not in base_ids]
    refined_new = [m for m in refined_masks if m.id not in base_ids]
    used_ref: set[int] = set()
    after_id_pass: list[Any] = []

    # Pass 1: exact ID matches first so name matches cannot steal a later mask's exact ID.
    for am in anchor_new:
        match_idx = next(
            (i for i, rm in enumerate(refined_new) if i not in used_ref and rm.id == am.id),
            None,
        )
        if match_idx is not None:
            used_ref.add(match_idx)
            pairs.append((am, refined_new[match_idx]))
        else:
            after_id_pass.append(am)

    # Pass 2: case-insensitive (type, name) match.
    remaining_anchor: list[Any] = []
    for am in after_id_pass:
        am_name = am.name.casefold()
        match_idx = next(
            (
                i
                for i, rm in enumerate(refined_new)
                if i not in used_ref and type(rm) is type(am) and rm.name.casefold() == am_name
            ),
            None,
        )
        if match_idx is not None:
            used_ref.add(match_idx)
            pairs.append((am, refined_new[match_idx]))
        else:
            remaining_anchor.append(am)

    # Pass 3: same-type positional fallback.
    still_unmatched_anchor: list[Any] = []
    for am in remaining_anchor:
        match_idx = next(
            (i for i, rm in enumerate(refined_new) if i not in used_ref and type(rm) is type(am)),
            None,
        )
        if match_idx is not None:
            used_ref.add(match_idx)
            pairs.append((am, refined_new[match_idx]))
        else:
            still_unmatched_anchor.append(am)

    for am in still_unmatched_anchor:
        unmatched.append(f"local_gradients.{am.id}.removed")
    for i, rm in enumerate(refined_new):
        if i not in used_ref:
            unmatched.append(f"local_gradients.{rm.id}.added")
    return pairs, sorted(unmatched)


def _masks_semantically_equal(
    base_masks: tuple,
    anchor_masks: tuple,
    refined_masks: tuple,
) -> bool:
    """Compare mask tuples while allowing newly proposed uncommitted masks to get fresh UUIDs."""
    pairs, unmatched = _pair_masks_for_drift(base_masks, anchor_masks, refined_masks)
    if unmatched:
        return False
    for a, r in pairs:
        if type(a) is not type(r):
            return False
        for name in a.__dataclass_fields__:
            if name == "id":
                continue
            if not _steer_same(getattr(a, name), getattr(r, name)):
                return False
    return True


def _mask_field_drift(base_masks: tuple, anchor_masks: tuple, refined_masks: tuple) -> list[str]:
    """Describe mask changes other than feather (used by the tighter_mask steer)."""
    pairs, out = _pair_masks_for_drift(base_masks, anchor_masks, refined_masks)
    for a, r in pairs:
        if type(a) is not type(r):
            out.append(f"local_gradients.{a.id}.kind")
            continue
        for name in a.__dataclass_fields__:
            if name in ("id", "feather", "luma_feather"):
                continue
            if not _steer_same(getattr(a, name), getattr(r, name)):
                out.append(f"local_gradients.{a.id}.{name}")
    return sorted(out)


def _mask_feather_check(
    base_masks: tuple,
    anchor_masks: tuple,
    refined_masks: tuple,
) -> tuple[list[str], bool]:
    """Return (grown_feather_violations, has_effective_reduction) for tighter_mask."""
    pairs, _ = _pair_masks_for_drift(base_masks, anchor_masks, refined_masks)
    grown: list[str] = []
    reduced = False
    for a, r in pairs:
        if type(a) is not type(r):
            continue
        if isinstance(a, RadialGradient):
            af, rf = float(a.feather), float(r.feather)
            if rf > af + _STEER_EPS:
                grown.append(f"local_gradients.{a.id}.feather")
            elif rf + _STEER_EPS < af:
                reduced = True
        if a.has_luma_range:
            alf, rlf = float(a.luma_feather), float(r.luma_feather)
            if rlf > alf + _STEER_EPS:
                grown.append(f"local_gradients.{a.id}.luma_feather")
            elif rlf + _STEER_EPS < alf:
                reduced = True
        elif abs(float(r.luma_feather) - float(a.luma_feather)) > _STEER_EPS:
            # Changing luma_feather when no luma range is active is a visual no-op.
            grown.append(f"local_gradients.{a.id}.luma_feather")
    return sorted(grown), reduced


def _scalar_delta_violation(direction: str, sel: float, ref: float) -> bool:
    if abs(sel) <= _STEER_EPS:
        return abs(ref) > _STEER_EPS
    if (sel > _STEER_EPS and ref < -_STEER_EPS) or (sel < -_STEER_EPS and ref > _STEER_EPS):
        return True
    if direction == "shrink" and abs(ref) > abs(sel) + _STEER_EPS:
        return True
    if direction == "grow" and abs(ref) + _STEER_EPS < abs(sel):
        return True
    return False


def _mask_magnitude_check(
    direction: str,
    base_masks: tuple,
    anchor_masks: tuple,
    refined_masks: tuple,
) -> tuple[list[str], list[str]]:
    """Enforce no mask relocation/add/remove and monotonic tone shrink/grow for subtler/stronger."""
    pairs, out = _pair_masks_for_drift(base_masks, anchor_masks, refined_masks)
    base_by_id = {m.id: m for m in base_masks}
    mag: list[str] = []
    for a, r in pairs:
        if type(a) is not type(r):
            out.append(f"local_gradients.{a.id}.kind")
            continue
        bm = base_by_id.get(a.id)
        for name in a.__dataclass_fields__:
            if name == "id":
                continue
            if name in _STEER_MASK_TONE_FIELDS:
                b_val = float(getattr(bm, name)) if bm is not None else 0.0
                sel = float(getattr(a, name)) - b_val
                ref = float(getattr(r, name)) - b_val
                if _scalar_delta_violation(direction, sel, ref):
                    mag.append(f"local_gradients.{a.id}.{name}")
            elif not _steer_same(getattr(a, name), getattr(r, name)):
                out.append(f"local_gradients.{a.id}.{name}")
    return sorted(out), sorted(mag)


def _strokes_same(sa: tuple, sr: tuple) -> bool:
    return len(sa) == len(sr) and all(
        bool(a.erase) == bool(b.erase)
        and _steer_same(a.radius, b.radius)
        and _steer_same(a.feather, b.feather)
        and _steer_same(a.points, b.points)
        for a, b in zip(sa, sr)
    )


def _radial_bounds(mask: RadialGradient) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (min(float(mask.start[0]), float(mask.end[0])), min(float(mask.start[1]), float(mask.end[1]))),
        (max(float(mask.start[0]), float(mask.end[0])), max(float(mask.start[1]), float(mask.end[1]))),
    )


def _mask_token(mid: str, field: str) -> str:
    token = f"local_gradients.{mid}.{field}"
    return token if len(token) <= 64 else f"local_gradients.{field}"


def _mask_warmth_mismatch(a: Any, r: Any) -> str | None:
    """Return one meaningful warmth or active spatial/guide mismatch, or None if equivalent."""
    if type(a) is not type(r):
        return "kind"
    if abs(float(r.warmth) - float(a.warmth)) > _STEER_EPS:
        return "warmth"
    if bool(a.edge_aware) != bool(r.edge_aware):
        return "edge_aware"
    for name in ("luma_min", "luma_max"):
        if not _steer_same(getattr(a, name), getattr(r, name)):
            return name
    if a.has_luma_range and r.has_luma_range and not _steer_same(a.luma_feather, r.luma_feather):
        return "luma_feather"
    if isinstance(a, RadialGradient):
        if bool(a.inverted) != bool(r.inverted):
            return "inverted"
        a_lo, a_hi = _radial_bounds(a)
        r_lo, r_hi = _radial_bounds(r)
        a_ang = 90.0 if abs(float(a.angle) + 90.0) <= _STEER_EPS else float(a.angle)
        r_ang = 90.0 if abs(float(r.angle) + 90.0) <= _STEER_EPS else float(r.angle)
        for name, av, rv in (("start", a_lo, r_lo), ("end", a_hi, r_hi), ("feather", a.feather, r.feather), ("angle", a_ang, r_ang)):
            if not _steer_same(av, rv):
                return name
        return None
    if isinstance(a, BrushMask):
        if bool(a.inverted) != bool(r.inverted):
            return "inverted"
        return None if _strokes_same(a.strokes, r.strokes) else "strokes"
    if bool(a.inverted) == bool(r.inverted):
        for name in ("start", "end"):
            if not _steer_same(getattr(a, name), getattr(r, name)):
                return name
        return None
    return None if (_steer_same(a.start, r.end) and _steer_same(a.end, r.start)) else "inverted"


def _active_warm(mask: Any) -> bool:
    return bool(mask.enabled) and abs(float(mask.warmth)) > _STEER_EPS


def _keep_colors_mask_warmth_drift(
    base_masks: tuple,
    anchor_masks: tuple,
    refined_masks: tuple,
) -> list[str]:
    """Flag added, removed, changed, or shifted mask warmth (one bounded token per mask)."""
    base_ids = {m.id for m in base_masks}
    out: list[str] = []

    # Existing user masks (id in base_ids): strictly match by ID, never remap across IDs.
    a_existing = {m.id: m for m in anchor_masks if m.id in base_ids}
    r_existing = {m.id: m for m in refined_masks if m.id in base_ids}
    for mid in sorted(a_existing.keys() | r_existing.keys()):
        am, rm = a_existing.get(mid), r_existing.get(mid)
        if am is None or rm is None:
            present = am if am is not None else rm
            if _active_warm(present):
                out.append(_mask_token(mid, "warmth"))
        elif not am.enabled and not rm.enabled:
            if abs(float(rm.warmth) - float(am.warmth)) > _STEER_EPS:
                out.append(_mask_token(mid, "warmth"))
        elif bool(am.enabled) != bool(rm.enabled):
            if abs(float(am.warmth)) > _STEER_EPS or abs(float(rm.warmth)) > _STEER_EPS:
                out.append(_mask_token(mid, "warmth"))
        elif _active_warm(am) or _active_warm(rm):
            field = _mask_warmth_mismatch(am, rm)
            if field is not None:
                out.append(_mask_token(mid, field))

    # Uncommitted new masks: match equivalent active warmth across fresh IDs, names, or order.
    a_new_warm = [m for m in anchor_masks if m.id not in base_ids and _active_warm(m)]
    r_new_warm = [m for m in refined_masks if m.id not in base_ids and _active_warm(m)]
    used_ref: set[int] = set()
    rem_anchor: list[Any] = []
    for am in a_new_warm:
        match_idx = next(
            (i for i, rm in enumerate(r_new_warm)
             if i not in used_ref and rm.id == am.id and _mask_warmth_mismatch(am, rm) is None),
            None,
        )
        if match_idx is None:
            match_idx = next(
                (i for i, rm in enumerate(r_new_warm)
                 if i not in used_ref and _mask_warmth_mismatch(am, rm) is None),
                None,
            )
        if match_idx is not None:
            used_ref.add(match_idx)
        else:
            rem_anchor.append(am)
    rem_refined = [rm for i, rm in enumerate(r_new_warm) if i not in used_ref]
    if rem_anchor or rem_refined:
        pairs, _ = _pair_masks_for_drift((), tuple(rem_anchor), tuple(rem_refined))
        paired_a = {a.id for a, _ in pairs}
        paired_r = {r.id for _, r in pairs}
        for a, r in pairs:
            field = _mask_warmth_mismatch(a, r)
            if field is not None:
                out.append(_mask_token(a.id, field))
        out.extend(_mask_token(a.id, "warmth") for a in rem_anchor if a.id not in paired_a)
        out.extend(_mask_token(r.id, "warmth") for r in rem_refined if r.id not in paired_r)

    # New disabled masks: preserve stored warmth when matched by ID or (type, name).
    a_new_off = [m for m in anchor_masks if m.id not in base_ids and not m.enabled]
    r_new_off = [m for m in refined_masks if m.id not in base_ids and not m.enabled]
    used_off: set[int] = set()
    for am in a_new_off:
        idx = next((i for i, rm in enumerate(r_new_off) if i not in used_off and rm.id == am.id), None)
        if idx is None:
            idx = next(
                (i for i, rm in enumerate(r_new_off)
                 if i not in used_off and type(rm) is type(am) and rm.name.casefold() == am.name.casefold()),
                None,
            )
        if idx is not None:
            used_off.add(idx)
            if abs(float(r_new_off[idx].warmth) - float(am.warmth)) > _STEER_EPS:
                out.append(_mask_token(am.id, "warmth"))
    return sorted(out)


def _curve_value_at(points: tuple[tuple[float, float], ...], x: float) -> float:
    """Evaluate a validated piecewise-linear curve on [0, 1]."""
    if x <= points[0][0]:
        return float(points[0][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            span = x1 - x0
            if span <= 0.0:
                return float(y1)
            return float(y0 + ((x - x0) / span) * (y1 - y0))
    return float(points[-1][1])


def _curve_magnitude_violation(
    direction: str,
    base_curve: tuple[tuple[float, float], ...],
    anchor_curve: tuple[tuple[float, float], ...],
    refined_curve: tuple[tuple[float, float], ...],
) -> bool:
    """Exact continuous [0, 1] monotonic shrink/grow check for piecewise-linear RGB curves.

    On each interval [x_i, x_{i+1}] of the sorted knot union, sel(x)=anchor(x)-base(x) and
    ref(x)=refined(x)-base(x) are affine. Splitting at sel's interior zero-crossing x_zero
    guarantees sel does not change sign on any sub-interval, so checking all knots and
    interior zero-crossings is exact over all of [0, 1].
    """
    xs = sorted({float(p[0]) for p in (*base_curve, *anchor_curve, *refined_curve)})
    eval_xs: list[float] = list(xs)
    for x0, x1 in zip(xs, xs[1:]):
        sel0 = _curve_value_at(anchor_curve, x0) - _curve_value_at(base_curve, x0)
        sel1 = _curve_value_at(anchor_curve, x1) - _curve_value_at(base_curve, x1)
        if (sel0 < 0.0 < sel1) or (sel1 < 0.0 < sel0):
            x_zero = x0 + (x1 - x0) * (-sel0) / (sel1 - sel0)
            if x0 < x_zero < x1:
                eval_xs.append(x_zero)
    for x in eval_xs:
        bv = _curve_value_at(base_curve, x)
        sel = _curve_value_at(anchor_curve, x) - bv
        ref = _curve_value_at(refined_curve, x) - bv
        if _scalar_delta_violation(direction, sel, ref):
            return True
    return False


def _group_magnitude_violations(
    direction: str,
    root: str,
    fields: tuple[str, ...],
    base_obj: Any,
    anchor_obj: Any,
    refined_obj: Any,
) -> list[str]:
    """Check monotonic shrink/grow on numeric subfields of a grouped EditValues control."""
    mag: list[str] = []
    for field_name in fields:
        bv = float(getattr(base_obj, field_name))
        av = float(getattr(anchor_obj, field_name))
        rv = float(getattr(refined_obj, field_name))
        if _scalar_delta_violation(direction, av - bv, rv - bv):
            mag.append(f"{root}.{field_name}")
    return mag


def _color_magnitude_violations(direction: str, base: EditValues, anchor: EditValues, refined: EditValues) -> list[str]:
    """Check monotonic shrink/grow on Color Mixer and Color Grading numeric subfields."""
    mag: list[str] = []
    for key, b_band, a_band, r_band in zip(COLOR_KEYS, base.color_mixer.bands, anchor.color_mixer.bands, refined.color_mixer.bands):
        for axis, bv, av, rv in zip(AXES, b_band, a_band, r_band):
            if _scalar_delta_violation(direction, float(av) - float(bv), float(rv) - float(bv)):
                mag.append(f"color_mixer.{key}.{axis}")
    for zone in WHEEL_NAMES:
        bw = getattr(base.color_grading, zone)
        aw = getattr(anchor.color_grading, zone)
        rw = getattr(refined.color_grading, zone)
        for field_name in ("saturation", "luminance"):
            bv = float(getattr(bw, field_name))
            av = float(getattr(aw, field_name))
            rv = float(getattr(rw, field_name))
            if _scalar_delta_violation(direction, av - bv, rv - bv):
                mag.append(f"color_grading.{zone}.{field_name}")
    if not _steer_same(base.color_grading, anchor.color_grading):
        mag.extend(
            _group_magnitude_violations(
                direction,
                "color_grading",
                ("blend", "balance"),
                base.color_grading,
                anchor.color_grading,
                refined.color_grading,
            )
        )
    return sorted(mag)


def build_candidate_refinement_context(
    steer_id: str,
    base: EditValues,
    anchor: EditValues,
    *,
    trial_index: int | None = None,
    candidate_score: float | None = None,
    candidate_can_apply: bool | None = None,
    selected_subset_only: bool = False,
    target_labels: Sequence[str] = (),
) -> dict[str, Any]:
    """Build bounded, path-free uncommitted candidate snapshot context for CoachRequest."""
    if steer_id not in _STEER_INSTRUCTIONS:
        raise ValueError(f"Unknown candidate steer: {steer_id}")
    if not isinstance(base, EditValues) or not isinstance(anchor, EditValues):
        raise ValueError("Candidate refinement context requires EditValues snapshots.")
    roots = [n for n in EditValues.__dataclass_fields__ if n not in _STEER_IGNORED_ROOTS]
    changed_params = [n for n in roots if not _steer_same(getattr(base, n), getattr(anchor, n))]
    labels = [lbl for lbl in (_clean_steer_label(x) for x in target_labels) if lbl][:MAX_STEER_TARGETS]
    score_val: float | None = None
    if candidate_score is not None and not isinstance(candidate_score, bool):
        fscore = float(candidate_score)
        if math.isfinite(fscore):
            score_val = round(max(0.0, min(100.0, fscore)), 2)
    idx_val: int | None = None
    if trial_index is not None and type(trial_index) is int and 1 <= trial_index <= 32:
        idx_val = int(trial_index)
    return {
        "version": 1,
        "kind": "candidate_refinement",
        "steer_id": steer_id,
        "trial_index": idx_val,
        "candidate_score": score_val,
        "candidate_can_apply": bool(candidate_can_apply) if candidate_can_apply is not None else None,
        "selected_subset_only": bool(selected_subset_only),
        "selected_targets": labels,
        "changed_parameters": changed_params[:16],
        "base_parameters": base.to_dict(),
        "candidate_parameters": anchor.to_dict(),
    }


def candidate_style_drift(
    steer_id: str,
    base: EditValues,
    anchor: EditValues,
    refined: EditValues | None,
) -> dict[str, Any]:
    """Measure whether a refined proposal stayed inside the requested steer scope.

    ``base`` is the edit the user had when steering, ``anchor`` is base + the selected
    candidate, and ``refined`` is the later reply's proposal applied to the then-current
    edit. Returns JSON-safe facts; ``within_scope`` is False when the refinement changed
    roots outside the steer, moved magnitudes the wrong way, dropped the proposal, erased
    the look back to baseline under ``subtler``, or widened/no-oped mask feather for ``tighter_mask``.
    """
    if steer_id not in _STEER_INSTRUCTIONS:
        raise ValueError(f"Unknown candidate steer: {steer_id}")
    report: dict[str, Any] = {
        "steer": steer_id,
        "has_proposal": refined is not None,
        "changed": [],
        "out_of_scope": [],
        "magnitude_violations": [],
        "within_scope": False,
    }
    if refined is None:
        return report
    roots = [n for n in EditValues.__dataclass_fields__ if n not in _STEER_IGNORED_ROOTS]
    changed: list[str] = []
    for n in roots:
        if n == "local_gradients":
            if not _masks_semantically_equal(base.local_gradients, anchor.local_gradients, refined.local_gradients):
                changed.append(n)
        elif not _steer_same(getattr(anchor, n), getattr(refined, n)):
            changed.append(n)
    scope = _STEER_SCOPE[steer_id]
    out_of_scope = [n for n in changed if scope is not None and n not in scope]
    magnitude: list[str] = []
    direction = _STEER_MAGNITUDE.get(steer_id)
    if direction is not None:
        for name in _STEER_SCALARS:
            b = float(getattr(base, name))
            sel = float(getattr(anchor, name)) - b
            ref = float(getattr(refined, name)) - b
            if _scalar_delta_violation(direction, sel, ref):
                magnitude.append(name)
        for name in changed:
            if name in _STEER_SCALARS:
                continue
            if name == "local_gradients":
                base_eq_anchor = _masks_semantically_equal(base.local_gradients, base.local_gradients, anchor.local_gradients)
            else:
                base_eq_anchor = _steer_same(getattr(base, name), getattr(anchor, name))
            if base_eq_anchor:
                out_of_scope.append(name)
        if "local_gradients" in changed and "local_gradients" not in out_of_scope:
            m_oos, m_mag = _mask_magnitude_check(direction, base.local_gradients, anchor.local_gradients, refined.local_gradients)
            out_of_scope.extend(m_oos)
            magnitude.extend(m_mag)
        if "rgb_curve" in changed and "rgb_curve" not in out_of_scope:
            if _curve_magnitude_violation(direction, base.rgb_curve, anchor.rgb_curve, refined.rgb_curve):
                magnitude.append("rgb_curve")
        if "detail" in changed and "detail" not in out_of_scope:
            magnitude.extend(
                _group_magnitude_violations(
                    direction,
                    "detail",
                    ("sharpening", "masking", "luminance_nr", "chroma_nr"),
                    base.detail,
                    anchor.detail,
                    refined.detail,
                )
            )
        if "lens_corrections" in changed and "lens_corrections" not in out_of_scope:
            magnitude.extend(
                _group_magnitude_violations(
                    direction,
                    "lens_corrections",
                    ("distortion", "vignetting_ev", "ca_red", "ca_blue"),
                    base.lens_corrections,
                    anchor.lens_corrections,
                    refined.lens_corrections,
                )
            )
        if "color_mixer" in changed or "color_grading" in changed:
            magnitude.extend(_color_magnitude_violations(direction, base, anchor, refined))
        if direction == "shrink":
            erased_to_base = all(
                _masks_semantically_equal(base.local_gradients, base.local_gradients, refined.local_gradients)
                if n == "local_gradients"
                else _steer_same(getattr(base, n), getattr(refined, n))
                for n in roots
            )
            if erased_to_base:
                magnitude.append("erased_to_baseline")
    if steer_id == "keep_colors" and "local_gradients" in changed:
        out_of_scope.extend(_keep_colors_mask_warmth_drift(base.local_gradients, anchor.local_gradients, refined.local_gradients))
    effective_feather_reduction = True
    if steer_id == "tighter_mask" and "local_gradients" in changed:
        out_of_scope.extend(_mask_field_drift(base.local_gradients, anchor.local_gradients, refined.local_gradients))
        grown, effective_feather_reduction = _mask_feather_check(base.local_gradients, anchor.local_gradients, refined.local_gradients)
        magnitude.extend(grown)
    report["changed"] = changed
    report["out_of_scope"] = out_of_scope
    report["magnitude_violations"] = magnitude
    report["within_scope"] = (
        bool(changed)
        and effective_feather_reduction
        and not out_of_scope
        and not magnitude
    )
    return report


_STEER_ROOT_NAMES: dict[str, tuple[str, str]] = {
    "exposure_ev": ("Exposure", "曝光"),
    "raw_options": ("White balance", "白平衡"),
    "contrast": ("Contrast", "对比度"),
    "saturation": ("Saturation", "饱和度"),
    "rgb_curve": ("RGB curve", "RGB 曲线"),
    "highlights": ("Highlights", "高光"),
    "shadows": ("Shadows", "阴影"),
    "whites": ("Whites", "白色"),
    "blacks": ("Blacks", "黑色"),
    "vibrance": ("Vibrance", "自然饱和度"),
    "composition": ("Crop & straighten", "裁剪与拉直"),
    "color_mixer": ("Color Mixer", "混色器"),
    "color_grading": ("Color Grading", "三色调色"),
    "local_gradients": ("Local masks", "局部蒙版"),
    "lens_corrections": ("Lens corrections", "镜头校正"),
    "detail": ("Detail", "细节"),
    "base_rendering": ("Base rendering", "基础显影"),
    "spots": ("Spot removal", "污点修复"),
    "erased_to_baseline": ("erased look to baseline", "效果回退清零"),
}


def _friendly_steer_token(token: str, zh: bool) -> str:
    root = str(token or "").split(".", 1)[0]
    pair = _STEER_ROOT_NAMES.get(root)
    if pair is not None:
        return pair[1 if zh else 0]
    return root


def format_refine_drift_notice(report: dict[str, Any], *, zh: bool = False) -> str:
    """Format a concise bilingual summary of candidate steering scope adherence."""
    steer_id = str(report.get("steer") or "")
    steer_pair = CANDIDATE_STEER_LABELS.get(steer_id, (steer_id, steer_id))
    steer_label = steer_pair[1 if zh else 0]
    if not report.get("has_proposal"):
        return (
            f"微调核对（{steer_label}）：本轮回复未返回可应用的调整提案。"
            if zh
            else f"Refinement check ({steer_label}): reply did not return an executable edit proposal."
        )
    if report.get("within_scope"):
        changed = list(dict.fromkeys(_friendly_steer_token(x, zh) for x in (report.get("changed") or ())))
        changed_txt = ("、".join(changed) if zh else ", ".join(changed)) or ("目标参数" if zh else "target controls")
        return (
            f"微调核对（{steer_label}）：在范围内保持风格一致（仅更新：{changed_txt}）。"
            if zh
            else f"Refinement check ({steer_label}): stayed within scope (updated {changed_txt})."
        )
    issues: list[str] = []
    oos = list(dict.fromkeys(_friendly_steer_token(x, zh) for x in (report.get("out_of_scope") or ())))
    mag = list(dict.fromkeys(_friendly_steer_token(x, zh) for x in (report.get("magnitude_violations") or ())))
    if oos:
        issues.append(("超出范围：" + "、".join(oos)) if zh else ("outside scope: " + ", ".join(oos)))
    if mag:
        issues.append(("幅度/方向偏离：" + "、".join(mag)) if zh else ("magnitude/direction drift: " + ", ".join(mag)))
    if not issues:
        issues.append("与所选候选无变化" if zh else "no change from selected candidate")
    sep = "；" if zh else "; "
    return (
        f"微调核对（{steer_label}）：检测到风格偏移（{sep.join(issues)}）。"
        if zh
        else f"Refinement check ({steer_label}): style drift detected ({sep.join(issues)})."
    )


# --- Within-turn multi-action conflict diagnostics (Round 50) ----------------------
# Pre-render static consistency checks catching self-cancelling or no-op within-turn
# proposals before consuming a trial render slot, without rejecting legitimate presets
# or moderate WB+grading combinations meant for pixel-level color_balance_grounding.

ACTION_CONFLICT_CODES: tuple[str, ...] = (
    "exposure_curve_conflict",
    "contrast_curve_conflict",
    "monochrome_color_conflict",
    "dead_color_wheel_hue",
    "tone_slider_opposition",
    "wb_grading_conflict",
    "local_mask_self_cancel",
    "no_op_mask",
)


@dataclass(frozen=True)
class ActionConflict:
    code: str
    severity: str  # "block" | "warn"
    parameters: tuple[str, ...]
    message: str
    repair_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": str(self.code),
            "severity": str(self.severity),
            "parameters": list(self.parameters),
            "message": str(self.message),
            "repair_hint": str(self.repair_hint),
        }


def _interp_curve_y(points: tuple[tuple[float, float], ...], xs: tuple[float, ...]) -> list[float]:
    cx = [float(p[0]) for p in points]
    cy = [float(p[1]) for p in points]
    arr = np.interp(xs, cx, cy)
    return [float(v) for v in arr]


def _radial_bbox_iou(m1: RadialGradient, m2: RadialGradient) -> float:
    x0_1, x1_1 = min(m1.start[0], m1.end[0]), max(m1.start[0], m1.end[0])
    y0_1, y1_1 = min(m1.start[1], m1.end[1]), max(m1.start[1], m1.end[1])
    x0_2, x1_2 = min(m2.start[0], m2.end[0]), max(m2.start[0], m2.end[0])
    y0_2, y1_2 = min(m2.start[1], m2.end[1]), max(m2.start[1], m2.end[1])
    ix0, iy0 = max(x0_1, x0_2), max(y0_1, y0_2)
    ix1, iy1 = min(x1_1, x1_2), min(y1_1, y1_2)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, x1_1 - x0_1) * max(0.0, y1_1 - y0_1)
    a2 = max(0.0, x1_2 - x0_2) * max(0.0, y1_2 - y0_2)
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def _radial_near_circular(mask: RadialGradient) -> bool:
    rx = abs(mask.end[0] - mask.start[0]) * 0.5
    ry = abs(mask.end[1] - mask.start[1]) * 0.5
    if min(rx, ry) <= 1e-6:
        return False
    ratio = rx / ry
    return 0.7 <= ratio <= 1.4


def _angle_diff_mod180(a1: float, a2: float) -> float:
    d = abs(float(a1) - float(a2)) % 180.0
    return min(d, 180.0 - d)


_MASK_CANCEL_AXES: tuple[tuple[str, float, str], ...] = (
    ("exposure_ev", 0.35, "EV"),
    ("highlights", 0.35, "highlights"),
    ("shadows", 0.35, "shadows"),
    ("warmth", 0.30, "warmth"),
)


def _opposing_mask_axes(
    m1: LinearGradient,
    m2: LinearGradient,
) -> tuple[tuple[str, float, float, str], ...]:
    opposing: list[tuple[str, float, float, str]] = []
    for field_name, thresh, label in _MASK_CANCEL_AXES:
        v1 = float(getattr(m1, field_name))
        v2 = float(getattr(m2, field_name))
        if (v1 >= thresh and v2 <= -thresh) or (v1 <= -thresh and v2 >= thresh):
            opposing.append((field_name, v1, v2, label))
    return tuple(opposing)


def _format_mask_cancel_values(
    axes: Sequence[tuple[str, float, float, str]],
    *,
    first: bool,
) -> str:
    parts: list[str] = []
    for field_name, v1, v2, label in axes:
        val = v1 if first else v2
        if field_name == "exposure_ev":
            parts.append(f"{val:+.2f} EV")
        else:
            parts.append(f"{label} {val:+.2f}")
    return ", ".join(parts)


def _linear_masks_overlap_heavily(m1: LinearGradient, m2: LinearGradient) -> bool:
    """Return True when two LinearGradients produce near-identical spatial weights."""
    s1, e1 = (m1.end, m1.start) if m1.inverted else (m1.start, m1.end)
    s2, e2 = (m2.end, m2.start) if m2.inverted else (m2.start, m2.end)
    v1x, v1y = e1[0] - s1[0], e1[1] - s1[1]
    v2x, v2y = e2[0] - s2[0], e2[1] - s2[1]
    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)
    if len1 <= 1e-6 or len2 <= 1e-6:
        return False
    min_len = min(len1, len2)
    max_len = max(len1, len2)
    u1x, u1y = v1x / len1, v1y / len1
    u2x, u2y = v2x / len2, v2y / len2
    min_dot = 0.94 if min_len < 0.25 else 0.85
    if (u1x * u2x + u1y * u2y) < min_dot:
        return False
    tol = min(0.12, 0.35 * min_len)
    if (
        math.hypot(s1[0] - s2[0], s1[1] - s2[1]) <= tol
        and math.hypot(e1[0] - e2[0], e1[1] - e2[1]) <= tol
    ):
        return True
    both_vertical = abs(u1x) <= 0.03 and abs(u2x) <= 0.03 and abs(u1x - u2x) <= 0.02
    both_horizontal = abs(u1y) <= 0.03 and abs(u2y) <= 0.03 and abs(u1y - u2y) <= 0.02
    if (both_vertical or both_horizontal) and max_len <= max(0.20, 2.5 * min_len):
        ax, ay = u1x + u2x, u1y + u2y
        alen = math.hypot(ax, ay)
        if alen <= 1e-6:
            return False
        ux, uy = ax / alen, ay / alen
        ds1 = (s1[0] - 0.5) * ux + (s1[1] - 0.5) * uy
        de1 = (e1[0] - 0.5) * ux + (e1[1] - 0.5) * uy
        ds2 = (s2[0] - 0.5) * ux + (s2[1] - 0.5) * uy
        de2 = (e2[0] - 0.5) * ux + (e2[1] - 0.5) * uy
        return abs(ds1 - ds2) <= tol and abs(de1 - de2) <= tol
    return False


def _masks_luma_ranges_overlap(m1: LinearGradient, m2: LinearGradient) -> bool:
    """Return True when two masks share substantial perceptual luminance coverage."""
    luma_ov = min(m1.luma_max, m2.luma_max) - max(m1.luma_min, m2.luma_min)
    luma_union = max(m1.luma_max, m2.luma_max) - min(m1.luma_min, m2.luma_min)
    if luma_ov >= 0.25 - 1e-9 or (luma_ov > 0.0 and luma_union > 1e-6 and (luma_ov / luma_union) >= 0.50 - 1e-9):
        return True
    if (
        (m1.luma_max - m1.luma_min) <= 0.10 + 1e-9
        and (m2.luma_max - m2.luma_min) <= 0.10 + 1e-9
        and m1.luma_feather > 0.02
        and m2.luma_feather > 0.02
    ):
        lo1 = max(0.0, m1.luma_min - 0.5 * m1.luma_feather) if m1.luma_min > 0.0 else 0.0
        hi1 = min(1.0, m1.luma_max + 0.5 * m1.luma_feather) if m1.luma_max < 1.0 else 1.0
        lo2 = max(0.0, m2.luma_min - 0.5 * m2.luma_feather) if m2.luma_min > 0.0 else 0.0
        hi2 = min(1.0, m2.luma_max + 0.5 * m2.luma_feather) if m2.luma_max < 1.0 else 1.0
        eff_ov = min(hi1, hi2) - max(lo1, lo2)
        eff_union = max(hi1, hi2) - min(lo1, lo2)
        return eff_ov > 0.0 and eff_union > 1e-6 and (eff_ov / eff_union) >= 0.50 - 1e-9
    return False


def _derive_touched_paths(
    raw_actions: Sequence[dict[str, Any]] | None,
    baseline: EditValues,
    candidate: EditValues,
) -> tuple[set[str], bool]:
    """Return (touched_paths, has_create_mask) from raw actions or baseline->candidate diff."""
    touched: set[str] = set()
    has_create_mask = False
    if raw_actions is not None:
        for item in raw_actions:
            if not isinstance(item, dict):
                continue
            op = item.get("operation")
            if op in ("set", "add"):
                param = item.get("parameter")
                if isinstance(param, str) and param:
                    touched.add(param)
            elif op == "set_curve":
                touched.add("rgb_curve")
            elif op == "set_wb":
                touched.add("raw_options")
            elif op == "create_mask":
                touched.add("local_gradients")
                has_create_mask = True
        return touched, has_create_mask

    for name in SCALARS:
        if getattr(candidate, name) != getattr(baseline, name):
            touched.add(name)
    if candidate.rgb_curve != baseline.rgb_curve:
        touched.add("rgb_curve")
    if candidate.raw_options != baseline.raw_options:
        touched.add("raw_options")
    for key, b_band, c_band in zip(COLOR_KEYS, baseline.color_mixer.bands, candidate.color_mixer.bands):
        for axis, bv, cv in zip(AXES, b_band, c_band):
            if cv != bv:
                touched.add(f"color_mixer.{key}.{axis}")
    for zone in WHEEL_NAMES:
        bw = getattr(baseline.color_grading, zone)
        cw = getattr(candidate.color_grading, zone)
        for fld in WHEEL_FIELDS:
            if getattr(cw, fld) != getattr(bw, fld):
                touched.add(f"color_grading.{zone}.{fld}")
    for fld in ("blend", "balance"):
        if getattr(candidate.color_grading, fld) != getattr(baseline.color_grading, fld):
            touched.add(f"color_grading.{fld}")
    base_ids = {g.id for g in baseline.local_gradients}
    if any(g.id not in base_ids for g in candidate.local_gradients):
        touched.add("local_gradients")
        has_create_mask = True
    elif candidate.local_gradients != baseline.local_gradients:
        touched.add("local_gradients")
    return touched, has_create_mask


def detect_action_conflicts(
    raw_actions: Sequence[dict[str, Any]] | None,
    baseline: EditValues,
    candidate: EditValues,
) -> tuple[ActionConflict, ...]:
    """Detect contradictory or no-op within-turn adjustments before trial rendering."""
    touched, has_create_mask = _derive_touched_paths(raw_actions, baseline, candidate)
    conflicts: list[ActionConflict] = []

    exp_delta = float(candidate.exposure_ev - baseline.exposure_ev)
    if "exposure_ev" in touched and "rgb_curve" in touched:
        by = _interp_curve_y(baseline.rgb_curve, (0.25, 0.50, 0.75))
        cy = _interp_curve_y(candidate.rgb_curve, (0.25, 0.50, 0.75))
        d25, d50, d75 = (cy[0] - by[0], cy[1] - by[1], cy[2] - by[2])
        mean_d = (d25 + d50 + d75) / 3.0
        if (
            (exp_delta >= 0.65 and d50 <= -0.12 and mean_d <= -0.09 and d25 <= -0.03 and d75 <= -0.03)
            or (exp_delta <= -0.65 and d50 >= 0.12 and mean_d >= 0.09 and d25 >= 0.03 and d75 >= 0.03)
        ):
            direction = "positive Exposure with downward RGB curve pull" if exp_delta > 0 else "negative Exposure with upward RGB curve lift"
            conflicts.append(ActionConflict(
                code="exposure_curve_conflict",
                severity="block",
                parameters=("exposure_ev", "rgb_curve"),
                message=f"Conflicting {direction} (ΔEV={exp_delta:+.2f}, curve Δmid={d50:+.2f}) cancels brightness across stages.",
                repair_hint="Use one stage for overall brightness (Exposure) and keep RGB curve gentle for contrast shaping.",
            ))

    if "contrast" in touched and "rgb_curve" in touched:
        c_delta = float(candidate.contrast - baseline.contrast)
        b_y25, b_y75 = _interp_curve_y(baseline.rgb_curve, (0.25, 0.75))
        c_y25, c_y75 = _interp_curve_y(candidate.rgb_curve, (0.25, 0.75))
        base_slope = (b_y75 - b_y25) / 0.50
        cand_slope = (c_y75 - c_y25) / 0.50
        slope_delta = cand_slope - base_slope
        if (
            (candidate.contrast >= 0.40 and c_delta >= 0.40 and cand_slope <= 0.68 and slope_delta <= -0.25)
            or (candidate.contrast <= -0.40 and c_delta <= -0.40 and cand_slope >= 1.40 and slope_delta >= 0.30)
        ):
            conflicts.append(ActionConflict(
                code="contrast_curve_conflict",
                severity="block",
                parameters=("contrast", "rgb_curve"),
                message=f"Contrast ({candidate.contrast:+.2f}) fights the RGB curve midtone slope ({cand_slope:.2f}, Δ={slope_delta:+.2f}).",
                repair_hint="Shape midtone contrast with either Contrast or the RGB curve instead of opposing them.",
            ))

    if candidate.saturation <= 0.01:
        bad_mono_params: list[str] = []
        if "vibrance" in touched and abs(float(candidate.vibrance)) >= 0.05:
            bad_mono_params.append("vibrance")
        for path in sorted(touched):
            if not path.startswith("color_mixer."):
                continue
            parts = path.split(".")
            if len(parts) == 3 and parts[1] in COLOR_KEYS and parts[2] in AXES:
                bi = COLOR_KEYS.index(parts[1])
                ai = AXES.index(parts[2])
                if candidate.color_mixer.bands[bi][ai] != baseline.color_mixer.bands[bi][ai] and abs(float(candidate.color_mixer.bands[bi][ai])) > 1e-6:
                    bad_mono_params.append(path)
        if bad_mono_params:
            conflicts.append(ActionConflict(
                code="monochrome_color_conflict",
                severity="block",
                parameters=("saturation", *bad_mono_params[:4]),
                message="Zero Saturation removes chroma before Vibrance or Color Mixer adjustments can have visible effect.",
                repair_hint="Remove Vibrance/Color Mixer edits for pure B&W (Color Grading remains valid for split-toned monochrome), or raise Saturation above 0.",
            ))

    for zone in WHEEL_NAMES:
        hue_path = f"color_grading.{zone}.hue"
        if hue_path not in touched:
            continue
        bw = getattr(baseline.color_grading, zone)
        cw = getattr(candidate.color_grading, zone)
        is_neutral_reset = (cw.hue == 0.0 and (bw.saturation > 1e-4 or bw.hue != 0.0))
        if cw.saturation <= 1e-4 and cw.hue != bw.hue and not is_neutral_reset:
            conflicts.append(ActionConflict(
                code="dead_color_wheel_hue",
                severity="block",
                parameters=(hue_path, f"color_grading.{zone}.saturation"),
                message=f"Color Grading {zone} hue ({cw.hue:g}°) has zero effect while {zone} saturation is 0.",
                repair_hint=f"Set color_grading.{zone}.saturation > 0 (in [0, 1]) alongside hue, or omit the hue change.",
            ))

    if {"exposure_ev", "highlights", "shadows"} <= touched:
        hl_delta = float(candidate.highlights - baseline.highlights)
        sh_delta = float(candidate.shadows - baseline.shadows)
        if (
            (exp_delta >= 0.80 and hl_delta <= -0.55 and sh_delta <= -0.45)
            or (exp_delta <= -0.80 and hl_delta >= 0.55 and sh_delta >= 0.45)
        ):
            conflicts.append(ActionConflict(
                code="tone_slider_opposition",
                severity="block",
                parameters=("exposure_ev", "highlights", "shadows"),
                message=(
                    f"Exposure ({exp_delta:+.2f} EV) strongly opposes both Highlights ({hl_delta:+.2f}) "
                    f"and Shadows ({sh_delta:+.2f})."
                ),
                repair_hint="Use a smaller Exposure shift instead of lifting/dropping Exposure while pulling both Highlights and Shadows opposite.",
            ))

    touched_midtones = any(p.startswith("color_grading.midtones.") for p in touched)
    if "raw_options" in touched and touched_midtones and candidate.raw_options.wb_mode == "custom":
        wb_int = _analyze_wb_grading_interaction(candidate.color_grading, candidate.raw_options)
        if wb_int["interaction_kind"] == "conflict":
            mid_sat = float(wb_int["midtone_saturation"])
            wb_warm = float(wb_int["wb_warm_log2"])
            wb_tint = float(wb_int["wb_tint_log2"])
            dr, dg, db = (float(v) for v in _wheel_delta(candidate.color_grading.midtones))
            mid_warm = dr - db
            mid_tint = dr - dg
            warm_opp = abs(wb_warm) >= 0.30 and abs(mid_warm) >= 0.06 and (wb_warm * mid_warm < 0.0)
            tint_opp = abs(wb_tint) >= 0.14 and abs(mid_tint) >= 0.04 and (wb_tint * mid_tint < 0.0)
            is_severe = mid_sat >= 0.55 and ((warm_opp and abs(wb_warm) >= 1.00) or (tint_opp and abs(wb_tint) >= 0.40))
            conflicts.append(ActionConflict(
                code="wb_grading_conflict",
                severity="block" if is_severe else "warn",
                parameters=("raw_options", "color_grading.midtones"),
                message=(
                    "Custom white balance and Color Grading midtones push strongly opposite tints "
                    f"(midtone sat {mid_sat:.2f}, WB warm {wb_int['wb_warm_log2']:+.2f}, tint {wb_int['wb_tint_log2']:+.2f})."
                ),
                repair_hint="Align custom WB gains and Color Grading midtones, or keep creative tinting in shadows/highlights.",
            ))

    base_by_id = {g.id: g for g in baseline.local_gradients}
    new_masks = (
        tuple(g for g in candidate.local_gradients if g.id not in base_by_id)
        if has_create_mask
        else ()
    )
    for mask in new_masks:
        if not mask.active:
            conflicts.append(ActionConflict(
                code="no_op_mask",
                severity="block",
                parameters=("local_gradients",),
                message=f"Newly created local mask '{mask.name}' has zero exposure, highlights, shadows, and warmth.",
                repair_hint="Give the new mask a non-zero adjustment (exposure_ev, highlights, shadows, or warmth) or remove it.",
            ))

    touched_mask_ids = {g.id for g in new_masks} | {
        g.id for g in candidate.local_gradients if g.id in base_by_id and g != base_by_id[g.id]
    }
    if touched_mask_ids:
        active_masks = [g for g in candidate.local_gradients if g.active]
        for i in range(len(active_masks)):
            m1 = active_masks[i]
            for j in range(i + 1, len(active_masks)):
                m2 = active_masks[j]
                if m1.id not in touched_mask_ids and m2.id not in touched_mask_ids:
                    continue
                if type(m1) not in (LinearGradient, RadialGradient) or type(m1) is not type(m2):
                    continue
                opposing_axes = _opposing_mask_axes(m1, m2)
                if not opposing_axes:
                    continue
                if not _masks_luma_ranges_overlap(m1, m2):
                    continue
                if isinstance(m1, RadialGradient) and isinstance(m2, RadialGradient):
                    if m1.inverted != m2.inverted:
                        continue
                    iou = _radial_bbox_iou(m1, m2)
                    angle_ok = (
                        _angle_diff_mod180(m1.angle, m2.angle) <= 30.0
                        or (_radial_near_circular(m1) and _radial_near_circular(m2))
                    )
                    overlaps_heavily = iou >= 0.70 and angle_ok
                else:
                    overlaps_heavily = _linear_masks_overlap_heavily(m1, m2)
                if overlaps_heavily:
                    m1_desc = _format_mask_cancel_values(opposing_axes, first=True)
                    m2_desc = _format_mask_cancel_values(opposing_axes, first=False)
                    hint = (
                        "Combine cancelling masks, align linear endpoints before inverting, "
                        "or separate regions/luma ranges."
                    )
                    conflicts.append(ActionConflict(
                        code="local_mask_self_cancel",
                        severity="block",
                        parameters=("local_gradients",),
                        message=(
                            f"Overlapping local masks '{m1.name}' ({m1_desc}) and "
                            f"'{m2.name}' ({m2_desc}) cancel each other over the same region."
                        ),
                        repair_hint=hint,
                    ))

    return tuple(conflicts)


def format_action_conflict_guidance(conflicts: Sequence[ActionConflict]) -> str:
    """Format concise deduplicated repair guidance (<= 420 chars) for pre-render conflicts."""
    hints: list[str] = []
    for conflict in conflicts:
        if conflict.repair_hint and conflict.repair_hint not in hints:
            hints.append(conflict.repair_hint)
    text = " ".join(hints)
    if len(text) > 420:
        text = text[:417].rstrip() + "..."
    return text
