"""Bounded Observe -> Diagnose -> Trial -> Verify workflow for photo coaching.

The model proposes one transaction. This module owns the evidence tools and
verification policy; it never owns the editor, credentials, transport or files.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
import copy
from dataclasses import dataclass, field, replace
import math
import re
from typing import Any, Callable

import numpy as np

from .composition import Composition
from .gradients import RadialGradient, RenderGeometry, gradient_weight
from .state import EditValues


REGIONS = ("whole", "top_left", "top_center", "top_right", "middle_left",
           "center", "middle_right", "bottom_left", "bottom_center", "bottom_right")
METRICS = ("mean_luminance", "display_ceiling_fraction", "display_floor_fraction", "visual")
NEAR_WHITE_THRESHOLD = 250
NEAR_BLACK_THRESHOLD = 5
_CLIP_KIND_THRESHOLD = 0.005
HIGHLIGHT_CLIP_KINDS = ("none", "single_channel", "dual_channel", "neutral_blowout")
MAX_TRIAL_CANDIDATES = 8
_BACKTRACK_SCORE_MARGIN = 2.0
_HARD_BLOCK_REASONS = frozenset({
    "policy",
    "render_error",
    "no_visible_change",
    "detail_requires_100pct",
    "ca_requires_100pct",
})
_HIGHLIGHT_GOAL_RE = re.compile(
    r"\b(?:highlights?|overexpos\w*|blow\w*|clip\w*|glare|darken|pull\s+back|protect)\b|"
    r"压高光|高光|过曝|防溢出|压暗|保护高光",
    re.I,
)
_LIFT_GOAL_RE = re.compile(
    r"\b(?:brighten|lift|shadows?|underexpos\w*|dim|recover\s+shadow\w*)\b|"
    r"提亮|阴影|欠曝|暗部",
    re.I,
)
_REALISM_GOAL_RE = re.compile(
    r"\b(?:halo\w*|silhouett\w*|sky|natural|clean|realis\w*|fringe\w*)\b|"
    r"光晕|剪影|天空|自然|通透|色边|紫边",
    re.I,
)


def region_label(region, zh=False):
    names = ("全图", "左上", "上方中央", "右上", "左侧中央", "中央", "右侧中央", "左下", "下方中央", "右下")
    return names[REGIONS.index(region)] if zh else region.replace("_", " ")


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _enum(values):
    return {"type": "string", "enum": list(values)}


PLAN_SCHEMA = _object({
    "version": {"type": "integer", "enum": [1]},
    "decision": _enum(("recommend", "stop", "inspect", "clarify")),
    "objective": {"type": "string"},
    "findings": {"type": "array", "items": _object({
        "region": _enum(REGIONS), "observation": {"type": "string"},
        "interpretation": {"type": "string"},
        "category": _enum(("technical", "preference")),
        "confidence": _enum(("low", "medium", "high")),
    })},
    "checks": {"type": "array", "items": _object({
        "region": _enum(REGIONS), "metric": _enum(METRICS),
        "direction": _enum(("increase", "decrease", "preserve", "visual")),
        "expectation": {"type": "string"},
    })},
    "uncertainty": {"type": "string"},
})


@dataclass(frozen=True)
class Finding:
    region: str
    observation: str
    interpretation: str
    category: str
    confidence: str


@dataclass(frozen=True)
class VerificationCheck:
    region: str
    metric: str
    direction: str
    expectation: str


@dataclass(frozen=True)
class AgentPlan:
    decision: str
    objective: str
    findings: tuple[Finding, ...]
    checks: tuple[VerificationCheck, ...]
    uncertainty: str


def _bounded_text(value, limit=400):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Invalid workflow text.")
    return value.strip()


def parse_plan(document) -> AgentPlan:
    """Strictly parse the versioned model contract; never infer a plan from prose."""
    if not isinstance(document, dict) or set(document) != set(PLAN_SCHEMA["required"]):
        raise ValueError("Incomplete coaching workflow.")
    if type(document["version"]) is not int or document["version"] != 1:
        raise ValueError("Unsupported coaching workflow version.")
    if document["decision"] not in ("recommend", "stop", "inspect", "clarify"):
        raise ValueError("Invalid workflow decision.")
    findings, checks = [], []
    for name, target, cls in (("findings", findings, Finding), ("checks", checks, VerificationCheck)):
        items = document[name]
        if not isinstance(items, list) or not 1 <= len(items) <= 3:
            raise ValueError("A workflow needs one to three findings and checks.")
        for item in items:
            properties = PLAN_SCHEMA["properties"][name]["items"]["properties"]
            if not isinstance(item, dict) or set(item) != set(properties):
                raise ValueError("Incomplete finding or verification check.")
            data = {}
            for key, schema in properties.items():
                data[key] = _bounded_text(item[key])
                if "enum" in schema and data[key] not in schema["enum"]:
                    raise ValueError("Unknown workflow region, evidence type or check.")
            if name == "checks" and ((data["metric"] == "visual") != (data["direction"] == "visual")):
                raise ValueError("Visual checks cannot claim a numerical result.")
            target.append(cls(**data))
    return AgentPlan(document["decision"], _bounded_text(document["objective"]),
                     tuple(findings), tuple(checks), _bounded_text(document["uncertainty"]))


def _pixels(pixels):
    if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3
            or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1 or max(pixels.shape[:2]) > 768):
        raise ValueError("Evidence requires a bounded RGB SDR preview.")
    return pixels


def _region(pixels, name):
    if name == "whole":
        return pixels
    index = REGIONS.index(name) - 1
    y, x = divmod(index, 3)
    h, w = pixels.shape[:2]
    return pixels[min(h-1, y*h//3):max(min(h, (y+1)*h//3), min(h-1, y*h//3)+1),
                  min(w-1, x*w//3):max(min(w, (x+1)*w//3), min(w-1, x*w//3)+1)]


def _roi_pixel_bounds(shape: tuple[int, ...], roi: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Map normalized [left, top, right, bottom] ROI into non-empty integer pixel slice bounds."""
    h, w = int(shape[0]), int(shape[1])
    left, top, right, bottom = roi
    x0 = max(0, min(w - 1, int(math.floor(left * w))))
    y0 = max(0, min(h - 1, int(math.floor(top * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(right * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(bottom * h))))
    return x0, y0, x1, y1


def _classify_highlight_clipping(
    display_ceiling: float,
    all_channels_ceiling: float,
    dual_channel_ceiling: float,
    single_channel_ceiling: float,
) -> str:
    if display_ceiling < _CLIP_KIND_THRESHOLD:
        return "none"
    if all_channels_ceiling >= _CLIP_KIND_THRESHOLD:
        return "neutral_blowout"
    if dual_channel_ceiling >= _CLIP_KIND_THRESHOLD:
        return "dual_channel"
    if single_channel_ceiling >= _CLIP_KIND_THRESHOLD:
        return "single_channel"
    # Mixed sub-threshold hits that sum past _CLIP_KIND_THRESHOLD: break ties toward higher severity.
    if all_channels_ceiling >= dual_channel_ceiling and all_channels_ceiling >= single_channel_ceiling:
        return "neutral_blowout"
    if dual_channel_ceiling >= single_channel_ceiling:
        return "dual_channel"
    return "single_channel"


def measure_channel_clipping(pixels: np.ndarray) -> dict[str, Any]:
    """Pure-NumPy per-channel vs all-channel SDR ceiling/floor statistics for any HxWx3 uint8 array."""
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or min(pixels.shape[:2]) < 1
    ):
        raise ValueError("Channel clipping inspection requires a non-empty H x W x 3 uint8 RGB array.")

    r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    count = int(pixels.shape[0] * pixels.shape[1])
    hi_r = r == 255
    hi_g = g == 255
    hi_b = b == 255
    hi_count = hi_r.astype(np.uint8) + hi_g.astype(np.uint8) + hi_b.astype(np.uint8)

    white_cnt = int(np.count_nonzero(hi_count >= 1))
    all_white_cnt = int(np.count_nonzero(hi_count == 3))
    dual_white_cnt = int(np.count_nonzero(hi_count == 2))
    single_white_cnt = int(np.count_nonzero(hi_count == 1))
    black_cnt = int(np.count_nonzero((r | g | b) == 0))
    any_floor_cnt = int(np.count_nonzero((r == 0) | (g == 0) | (b == 0)))

    display_ceiling = float(white_cnt / count)
    all_channels_ceiling = float(all_white_cnt / count)
    dual_channel_ceiling = float(dual_white_cnt / count)
    single_channel_ceiling = float(single_white_cnt / count)
    display_floor = float(black_cnt / count)
    any_channel_floor = float(any_floor_cnt / count)

    per_channel: dict[str, dict[str, Any]] = {}
    raw_counts: dict[str, dict[str, int]] = {}
    for name, ch, hi_mask in (("r", r, hi_r), ("g", g, hi_g), ("b", b, hi_b)):
        ceil_c = int(np.count_nonzero(hi_mask))
        near_ceil_c = int(np.count_nonzero(ch >= NEAR_WHITE_THRESHOLD))
        floor_c = int(np.count_nonzero(ch == 0))
        near_floor_c = int(np.count_nonzero(ch <= NEAR_BLACK_THRESHOLD))
        raw_counts[name] = {
            "ceil": ceil_c,
            "near_ceil": near_ceil_c,
            "floor": floor_c,
            "near_floor": near_floor_c,
        }
        per_channel[name] = {
            "ceiling_fraction": float(ceil_c / count),
            "near_ceiling_fraction": float(near_ceil_c / count),
            "floor_fraction": float(floor_c / count),
            "near_floor_fraction": float(near_floor_c / count),
        }

    clip_kind = _classify_highlight_clipping(
        display_ceiling, all_channels_ceiling, dual_channel_ceiling, single_channel_ceiling
    )
    clipped_channels = [c for c in ("r", "g", "b") if per_channel[c]["ceiling_fraction"] >= _CLIP_KIND_THRESHOLD]
    if (not clipped_channels and clip_kind != "none") or (
        clip_kind == "neutral_blowout" and len(clipped_channels) < 3
    ):
        clipped_channels = [c for c in ("r", "g", "b") if per_channel[c]["ceiling_fraction"] > 0.0]
    surviving_texture_channels = [c for c in ("r", "g", "b") if c not in clipped_channels]

    return {
        **per_channel,
        "pixels": count,
        "display_ceiling_fraction": display_ceiling,
        "all_channels_ceiling_fraction": all_channels_ceiling,
        "dual_channel_ceiling_fraction": dual_channel_ceiling,
        "single_channel_ceiling_fraction": single_channel_ceiling,
        "display_floor_fraction": display_floor,
        "any_channel_floor_fraction": any_channel_floor,
        "highlight_clip_kind": clip_kind,
        "clipped_channels": clipped_channels,
        "surviving_texture_channels": surviving_texture_channels,
        "_counts": {
            "total": count,
            "white": white_cnt,
            "all_white": all_white_cnt,
            "dual_white": dual_white_cnt,
            "single_white": single_white_cnt,
            "black": black_cnt,
            "channels": raw_counts,
        },
    }


def histogram_clipping_telemetry(pixels: np.ndarray, *, round_digits: int | None = 2) -> dict[str, Any]:
    """Return histogram_from_pixels-aligned SDR clipping percentages without importing PySide6."""
    stats = measure_channel_clipping(pixels)
    counts = stats["_counts"]
    total = counts["total"]

    def _pct(cnt: int) -> float:
        val = float(cnt * 100 / total)
        return round(val, round_digits) if round_digits is not None else val

    ch_counts = counts["channels"]
    return {
        "white_percent": _pct(counts["white"]),
        "all_white_percent": _pct(counts["all_white"]),
        "single_channel_white_percent": _pct(counts["single_white"]),
        "dual_channel_white_percent": _pct(counts["dual_white"]),
        "black_percent": _pct(counts["black"]),
        "channel_white_percent": {c: _pct(ch_counts[c]["ceil"]) for c in ("r", "g", "b")},
        "channel_near_white_percent": {c: _pct(ch_counts[c]["near_ceil"]) for c in ("r", "g", "b")},
        "channel_black_percent": {c: _pct(ch_counts[c]["floor"]) for c in ("r", "g", "b")},
        "channel_near_black_percent": {c: _pct(ch_counts[c]["near_floor"]) for c in ("r", "g", "b")},
        "highlight_clip_kind": stats["highlight_clip_kind"],
        "clipped_channels": list(stats["clipped_channels"]),
        "surviving_texture_channels": list(stats["surviving_texture_channels"]),
    }


def measure_preview(pixels) -> dict:
    """Measurements, not diagnoses: a bright pixel is not necessarily a defect."""
    _pixels(pixels)
    result = {}
    for name in REGIONS:
        patch = _region(pixels, name)
        rgb = patch.astype(np.float32) / 255
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        luminance = linear @ np.array([.2126, .7152, .0722], dtype=np.float32)
        hi_count = (
            (patch[..., 0] == 255).astype(np.uint8)
            + (patch[..., 1] == 255).astype(np.uint8)
            + (patch[..., 2] == 255).astype(np.uint8)
        )
        result[name] = {
            "mean_luminance": float(luminance.mean()),
            "luminance_p05_p50_p95": [float(v) for v in np.percentile(luminance, [5, 50, 95])],
            "display_ceiling_fraction": float((hi_count >= 1).mean()),
            "all_channels_ceiling_fraction": float((hi_count == 3).mean()),
            "single_channel_ceiling_fraction": float((hi_count == 1).mean()),
            "display_floor_fraction": float(np.all(patch == 0, axis=2).mean()),
            "pixels": int(luminance.size),
        }
    return result


def evidence_context(request, include_before=True) -> dict:
    current = measure_preview(request.current_preview)
    context: dict[str, Any] = {
        "version": 1, "source": "application measurements of supplied reduced SDR sRGB previews",
        "region_coordinates": "whole or a fixed 3x3 grid, top to bottom, left to right; not subject masks",
        "current": current,
        "histogram_clipping": histogram_clipping_telemetry(request.current_preview),
        "limitations": [
            "Display endpoints do not establish sensor saturation or RAW recoverability.",
            "Single-channel ceiling hits (e.g. vivid sunset or neon) still retain texture in unclipped channels; only all-channel 255 clipping loses all SDR highlight texture.",
            "Brightness statistics do not determine correct exposure or aesthetic quality.",
            "A reduced preview cannot verify noise, sharpening, focus or fine texture.",
        ],
    }
    raw_roi = getattr(request, "roi", None)
    if raw_roi is not None:
        from .coach import validate_coach_roi

        roi = validate_coach_roi(raw_roi)
        assert roi is not None
        x0, y0, x1, y1 = _roi_pixel_bounds(request.current_preview.shape, roi)
        context["roi_histogram_clipping"] = histogram_clipping_telemetry(request.current_preview[y0:y1, x0:x1])
    if include_before:
        context["before"] = measure_preview(request.before_preview)
        context["before_histogram_clipping"] = histogram_clipping_telemetry(request.before_preview)
        context["geometry_aligned"] = _aligned(EditValues.from_dict(request.before_parameters),
                                                EditValues.from_dict(request.parameters))
    return context


def _aligned(before, after):
    return (before.composition == after.composition and
            before.lens_corrections.distortion == after.lens_corrections.distortion)


def action_policy(plan: AgentPlan, actions, goal="", question="") -> str:
    if not actions:
        return ""
    if plan.decision != "recommend":
        return "The workflow requested stopping, inspection or clarification. No edit is enabled."
    if not any(f.confidence != "low" for f in plan.findings):
        return "Evidence is uncertain. Inspect the photo or clarify the goal before proposing an edit."
    if not (goal.strip() or question.strip()) and all(f.category == "preference" for f in plan.findings):
        return "Choose an editing goal before applying a preference-only recommendation."
    return ""


@dataclass(frozen=True)
class CheckResult:
    check: VerificationCheck
    before: float | None
    after: float | None
    verdict: str


@dataclass(frozen=True)
class TrialScore:
    """Deterministic objective quality score for a rendered sandbox trial (never an aesthetic rating)."""

    total: float
    checks_score: float
    clipping_penalty: float
    halo_penalty: float
    goal_alignment: float
    passed_checks: int
    total_checks: int
    warnings_count: int
    failed_checks_count: int
    has_halo_bleed: bool = False
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": float(self.total),
            "checks_score": float(self.checks_score),
            "clipping_penalty": float(self.clipping_penalty),
            "halo_penalty": float(self.halo_penalty),
            "goal_alignment": float(self.goal_alignment),
            "passed_checks": int(self.passed_checks),
            "total_checks": int(self.total_checks),
            "warnings_count": int(self.warnings_count),
            "failed_checks_count": int(self.failed_checks_count),
            "has_halo_bleed": bool(self.has_halo_bleed),
            "summary": str(self.summary),
        }


@dataclass(frozen=True)
class AgentReport:
    status: str
    can_apply: bool = False
    checks: tuple[CheckResult, ...] = ()
    notices: tuple[tuple[str, str], ...] = ()
    trace: tuple[str, ...] = ("observe", "diagnose", "recommend")
    current_preview: np.ndarray | None = field(default=None, repr=False, compare=False)
    trial_preview: np.ndarray | None = field(default=None, repr=False, compare=False)
    score: TrialScore | None = None

    def lines(self, zh=False):
        status = {"review": ("Trial rendered · Review before applying", "试调已生成 · 应用前请比较"),
                  "blocked": ("Suggestion held · Checks need attention", "建议暂不应用 · 请检查原因"),
                  "no_edit": ("No edit proposed", "本轮不修改照片")}[self.status]
        lines = [status[1 if zh else 0]]
        for result in self.checks:
            check = result.check
            if result.before is None:
                values = ""
            elif "fraction" in check.metric:
                values = f" {result.before:.2%} → {result.after:.2%}"
            else:
                values = f" {result.before:.4f} → {result.after:.4f}"
            labels = {"observed": ("Expected change observed", "已观察到预期变化"),
                      "failed": ("Expected change not observed", "未观察到预期变化"),
                      "visual": ("Visual judgment required", "需要人工视觉判断"),
                      "unaligned": ("Geometry changed; regions cannot be compared", "几何已变化，区域不可直接比较")}
            lines.append(f"{check.expectation} · {labels[result.verdict][1 if zh else 0]}{values}")
        if self.score is not None:
            sc = self.score
            lines.append(
                (
                    f"客观核验分：{sc.total:.1f}/100（核验 {sc.passed_checks}/{sc.total_checks}，"
                    f"裁剪扣分 -{sc.clipping_penalty:.1f}，光晕扣分 -{sc.halo_penalty:.1f}；非审美评分）"
                )
                if zh
                else (
                    f"Technical check score: {sc.total:.1f}/100 (checks {sc.passed_checks}/{sc.total_checks}, "
                    f"clipping -{sc.clipping_penalty:.1f}, halo -{sc.halo_penalty:.1f}; not an aesthetic rating)"
                )
            )
        lines.extend(n[1 if zh else 0] for n in self.notices)
        return tuple(lines)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        num = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def score_trial_candidate(
    report: AgentReport,
    metrics_delta: dict[str, Any] | None = None,
    *,
    plan: AgentPlan | None = None,
    goal: str = "",
    question: str = "",
) -> TrialScore:
    """Compute a deterministic [0, 100] technical check score separating valid vs blocked trials."""
    delta = metrics_delta if isinstance(metrics_delta, dict) else {}
    failed_checks = tuple(str(x) for x in (delta.get("failed_checks") or ()))
    warnings = tuple(str(x) for x in (delta.get("warnings") or ()))
    total_checks = len(report.checks)
    observed_checks = sum(1 for c in report.checks if c.verdict == "observed")
    visual_checks = sum(1 for c in report.checks if c.verdict == "visual")
    passed_checks = observed_checks + visual_checks

    if report.can_apply:
        base_checks = 80.0 if observed_checks > 0 else 76.0
        checks_score = base_checks + min(4.0, 2.0 * max(0, observed_checks - 1))
    else:
        ratio = (passed_checks / total_checks) if total_checks > 0 else 0.0
        checks_score = max(0.0, 35.0 * ratio - 10.0 * len(failed_checks))
        if any(code in _HARD_BLOCK_REASONS for code in failed_checks):
            checks_score = min(checks_score, 10.0)

    ceiling_delta = _finite_float(delta.get("ceiling_delta"))
    all_ceil_delta = _finite_float(delta.get("all_channels_ceiling_delta"))
    dual_ceil_delta = _finite_float(delta.get("dual_channel_ceiling_delta"))
    single_ceil_delta = _finite_float(delta.get("single_channel_ceiling_delta"))
    roi_clip = delta.get("roi_clipping") if isinstance(delta.get("roi_clipping"), dict) else None
    roi_all_delta = _finite_float(roi_clip.get("all_channels_ceiling_delta")) if roi_clip is not None else None
    floor_delta = _finite_float(delta.get("floor_delta"))
    whole_luma_delta = _finite_float(delta.get("whole_luminance_delta"))

    if all_ceil_delta is not None:
        all_inc = max(0.0, all_ceil_delta)
        dual_inc = max(0.0, dual_ceil_delta) if dual_ceil_delta is not None else 0.0
        single_inc = max(0.0, single_ceil_delta) if single_ceil_delta is not None else 0.0
        effective_ceil_inc = all_inc + 0.50 * dual_inc + 0.08 * max(0.0, single_inc - 0.05)
        if roi_all_delta is not None and roi_all_delta > 0.02:
            effective_ceil_inc = max(effective_ceil_inc, 0.50 * roi_all_delta)
    else:
        effective_ceil_inc = max(0.0, ceiling_delta) if ceiling_delta is not None else 0.0
    floor_inc = max(0.0, floor_delta) if floor_delta is not None else 0.0
    neutral_clip_warns = sum(
        1
        for w in warnings
        if ("display ceiling" in w.lower() and "dual-channel" not in w.lower()) or "display black" in w.lower()
    )
    dual_clip_warns = sum(1 for w in warnings if "dual-channel display ceiling" in w.lower())
    clipping_penalty = min(
        25.0,
        (effective_ceil_inc + floor_inc) * 180.0 + 4.0 * neutral_clip_warns + 2.0 * dual_clip_warns,
    )

    has_halo_bleed = any("halo_bleed" in w for w in warnings)
    halo_penalty = 18.0 if has_halo_bleed else 0.0
    for w in warnings:
        if "< 0.20x0.16" in w:
            halo_penalty += 6.0
        if "feather is below 0.45" in w:
            halo_penalty += 6.0
        if "no local shadow lift" in w:
            halo_penalty += 4.0
    halo_penalty = min(25.0, halo_penalty)

    goal_alignment = 4.0 if (report.can_apply and not warnings) else 0.0
    intent = f"{goal or ''} {question or ''} {getattr(plan, 'objective', '') or ''}".strip()
    if intent:
        if _HIGHLIGHT_GOAL_RE.search(intent) and (all_ceil_delta is not None or ceiling_delta is not None):
            if all_ceil_delta is not None:
                roi_blowout = roi_all_delta is not None and roi_all_delta > 0.02
                if all_ceil_delta < -0.002 or (
                    all_ceil_delta <= 0.002
                    and not roi_blowout
                    and ceiling_delta is not None
                    and ceiling_delta < -0.002
                ):
                    goal_alignment += 5.0
                elif all_ceil_delta > 0.01 or (dual_ceil_delta is not None and dual_ceil_delta > 0.02) or roi_blowout:
                    goal_alignment -= 5.0
                elif all_ceil_delta <= 0.005 and (dual_ceil_delta is None or dual_ceil_delta <= 0.01):
                    goal_alignment += 2.5
            elif ceiling_delta is not None:
                if ceiling_delta < -0.002:
                    goal_alignment += 5.0
                elif ceiling_delta <= 0.005:
                    goal_alignment += 2.5
                elif ceiling_delta > 0.01:
                    goal_alignment -= 5.0
        if _LIFT_GOAL_RE.search(intent) and whole_luma_delta is not None:
            if whole_luma_delta > 0.005 and (floor_delta is None or floor_delta <= 0.005):
                goal_alignment += 4.0
            elif whole_luma_delta < -0.005:
                goal_alignment -= 4.0
        if _REALISM_GOAL_RE.search(intent):
            if has_halo_bleed:
                goal_alignment -= 4.0
            elif report.can_apply and not warnings:
                goal_alignment += 3.0
    goal_alignment = max(-10.0, min(16.0, goal_alignment))

    raw = checks_score - clipping_penalty - halo_penalty + goal_alignment
    if report.can_apply:
        total = max(50.0, min(100.0, raw))
    else:
        total = max(0.0, min(45.0, raw))

    total = round(total, 2)
    checks_score = round(checks_score, 2)
    clipping_penalty = round(clipping_penalty, 2)
    halo_penalty = round(halo_penalty, 2)
    goal_alignment = round(goal_alignment, 2)
    summary = (
        f"score {total:.1f}/100 (checks {passed_checks}/{total_checks}, "
        f"clip -{clipping_penalty:.1f}, halo -{halo_penalty:.1f}, align {goal_alignment:+.1f})"
    )
    return TrialScore(
        total=total,
        checks_score=checks_score,
        clipping_penalty=clipping_penalty,
        halo_penalty=halo_penalty,
        goal_alignment=goal_alignment,
        passed_checks=passed_checks,
        total_checks=total_checks,
        warnings_count=len(warnings),
        failed_checks_count=len(failed_checks),
        has_halo_bleed=has_halo_bleed,
        summary=summary,
    )


@dataclass(frozen=True)
class TrialCandidate:
    """One bounded sandbox trial candidate stored in the per-run TrialLedger."""

    trial_index: int
    actions: tuple[Any, ...]
    plan: AgentPlan
    report: AgentReport
    metrics_delta: dict[str, Any]
    score: TrialScore
    action_label: str = ""
    rendered: bool = True

    @property
    def can_apply(self) -> bool:
        return bool(self.report.can_apply)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "trial_index": int(self.trial_index),
            "can_apply": bool(self.report.can_apply),
            "status": str(self.report.status),
            "rendered": bool(self.rendered),
            "action_label": str(self.action_label),
            "score": self.score.to_dict(),
            "failed_checks": list(self.metrics_delta.get("failed_checks", ())),
            "warnings_count": len(self.metrics_delta.get("warnings", ())),
        }


def compare_trial_candidates(
    current: TrialCandidate,
    previous: TrialCandidate | None,
    best: TrialCandidate | None,
) -> dict[str, Any]:
    """Emit structured comparative reflexion between Trial #k, Trial #k-1, and the best valid trial."""
    if previous is None:
        is_best = best is not None and best.trial_index == current.trial_index
        should_backtrack = bool(best is not None and best.can_apply and not current.can_apply)
        return {
            "comparison_label": f"Trial #{current.trial_index} (initial)",
            "current_trial_index": int(current.trial_index),
            "previous_trial_index": None,
            "current_score": float(current.score.total),
            "previous_score": None,
            "score_delta": None,
            "clipping_penalty_delta": None,
            "halo_penalty_delta": None,
            "checks_passed_delta": None,
            "trend": "initial",
            "best_trial_index": int(best.trial_index) if best is not None else None,
            "best_score": float(best.score.total) if best is not None else None,
            "is_best": bool(is_best),
            "should_backtrack": should_backtrack,
            "summary": (
                f"Trial #{current.trial_index} initial score {current.score.total:.1f}/100 "
                f"({'valid' if current.can_apply else 'blocked'})."
            ),
        }

    score_delta = round(current.score.total - previous.score.total, 2)
    clip_delta = round(current.score.clipping_penalty - previous.score.clipping_penalty, 2)
    halo_delta = round(current.score.halo_penalty - previous.score.halo_penalty, 2)
    checks_delta = int(current.score.passed_checks - previous.score.passed_checks)
    if not current.can_apply and previous.can_apply:
        trend = "regressed"
    elif current.can_apply and not previous.can_apply:
        trend = "improved"
    elif score_delta >= 0.5:
        trend = "improved"
    elif score_delta <= -0.5:
        trend = "regressed"
    else:
        trend = "unchanged"

    is_best = best is not None and best.trial_index == current.trial_index
    should_backtrack = bool(
        best is not None
        and best.can_apply
        and best.trial_index != current.trial_index
        and ((not current.can_apply) or (best.score.total >= current.score.total + _BACKTRACK_SCORE_MARGIN))
    )
    label = f"Trial #{current.trial_index} vs #{previous.trial_index}"
    if should_backtrack and best is not None:
        summary = (
            f"{label}: {trend} ({score_delta:+.1f} pts -> {current.score.total:.1f}/100; "
            f"Trial #{best.trial_index} remains stronger at {best.score.total:.1f}/100 — "
            f"repair or backtrack to Trial #{best.trial_index})."
        )
    else:
        summary = (
            f"{label}: {trend} ({score_delta:+.1f} pts -> {current.score.total:.1f}/100; "
            f"clip {clip_delta:+.1f}, halo {halo_delta:+.1f})."
        )
    return {
        "comparison_label": label,
        "current_trial_index": int(current.trial_index),
        "previous_trial_index": int(previous.trial_index),
        "current_score": float(current.score.total),
        "previous_score": float(previous.score.total),
        "score_delta": score_delta,
        "clipping_penalty_delta": clip_delta,
        "halo_penalty_delta": halo_delta,
        "checks_passed_delta": checks_delta,
        "trend": trend,
        "best_trial_index": int(best.trial_index) if best is not None else None,
        "best_score": float(best.score.total) if best is not None else None,
        "is_best": bool(is_best),
        "should_backtrack": should_backtrack,
        "summary": summary,
    }


class TrialLedger:
    """Bounded per-run ledger tracking scored sandbox trials and best valid candidate."""

    def __init__(self, max_candidates: int = MAX_TRIAL_CANDIDATES) -> None:
        if type(max_candidates) is not int or not 1 <= max_candidates <= 32:
            raise ValueError("max_candidates must be between 1 and 32.")
        self.max_candidates = max_candidates
        self._candidates: list[TrialCandidate] = []
        self._best: TrialCandidate | None = None

    def __len__(self) -> int:
        return len(self._candidates)

    @property
    def candidates(self) -> tuple[TrialCandidate, ...]:
        return tuple(self._candidates)

    def best(self) -> TrialCandidate | None:
        return self._best

    def latest(self) -> TrialCandidate | None:
        return self._candidates[-1] if self._candidates else None

    def rendered_candidates(self) -> tuple[TrialCandidate, ...]:
        return tuple(
            sorted(
                (c for c in self._candidates if c.report.trial_preview is not None),
                key=lambda c: c.trial_index,
            )
        )

    def record(self, candidate: TrialCandidate) -> dict[str, Any]:
        stored = replace(candidate, metrics_delta=copy.deepcopy(candidate.metrics_delta))
        prev = self._candidates[-1] if self._candidates else None
        self._candidates.append(stored)
        if stored.can_apply:
            # Ties (>=) prefer the newer valid trial so progressive full-retouch passes advance cleanly.
            if self._best is None or stored.score.total >= self._best.score.total:
                self._best = stored
        while len(self._candidates) > self.max_candidates:
            evict_idx = self._select_eviction_index()
            if evict_idx is None:
                break
            self._candidates.pop(evict_idx)
        return compare_trial_candidates(stored, prev, self._best)

    def _select_eviction_index(self) -> int | None:
        latest_idx = len(self._candidates) - 1
        best_trial_id = self._best.trial_index if self._best is not None else None
        victims = [
            (
                1 if cand.can_apply else 0,
                cand.score.total,
                cand.trial_index,
                idx,
            )
            for idx, cand in enumerate(self._candidates)
            if idx != latest_idx and cand.trial_index != best_trial_id
        ]
        if not victims:
            return None
        victims.sort()
        return victims[0][3]

    def find_matching(
        self,
        sig_fn: Callable[[tuple[Any, ...]], Any],
        actions: tuple[Any, ...],
        plan: AgentPlan,
        *,
        allow_stale_blocked: bool = False,
    ) -> TrialCandidate | None:
        sig = sig_fn(actions)
        ordered: list[TrialCandidate] = []
        if self._best is not None:
            ordered.append(self._best)
        ordered.extend(reversed(self._candidates))
        seen: set[int] = set()
        for cand in ordered:
            if id(cand) in seen:
                continue
            seen.add(id(cand))
            if (not cand.can_apply) and not allow_stale_blocked:
                continue
            if (
                sig_fn(cand.actions) == sig
                and cand.plan.decision == plan.decision
                and cand.plan.checks == plan.checks
            ):
                return cand
        return None

    def to_summary_list(self) -> list[dict[str, Any]]:
        return [cand.summary_dict() for cand in self._candidates]


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def evaluate_trial_candidate(request, plan: AgentPlan, actions, render: Callable[[EditValues], np.ndarray],
                             *, cancel=None, allow_detail: bool = False,
                             allow_ca: bool | None = None) -> tuple[AgentReport, dict]:
    """Render and measure one candidate transaction without mutating StateStore."""
    _cancelled(cancel)
    def _blocked_report(rep: AgentReport, delta_doc: dict[str, Any]) -> tuple[AgentReport, dict[str, Any]]:
        sc = score_trial_candidate(rep, delta_doc, plan=plan, goal=request.goal, question=getattr(request, "question", ""))
        return replace(rep, score=sc), delta_doc

    ca_allowed = allow_detail if allow_ca is None else allow_ca
    if not actions:
        report = AgentReport("no_edit", trace=("observe", "diagnose", plan.decision))
        return report, {"can_apply": False, "failed_checks": [], "warnings": [], "reason": "no_edit"}
    notice = action_policy(plan, actions, request.goal, getattr(request, "question", ""))
    if notice or len(actions) != 1:
        msg_en = notice or "Only one trial transaction is supported."
        report = AgentReport("blocked", notices=((msg_en, "本轮需补充依据或缩减为一组可撤销的试调。"),))
        return _blocked_report(report, {"can_apply": False, "failed_checks": ["policy"], "warnings": [msg_en], "reason": msg_en})
    baseline = EditValues.from_dict(request.parameters)
    action, = actions
    changes = action.changes or ((action.parameter, action.new_value),)
    candidate = replace(baseline, **dict(changes))
    detail_changed = candidate.detail != baseline.detail
    ca_changed = (
        candidate.lens_corrections.ca_red != baseline.lens_corrections.ca_red
        or candidate.lens_corrections.ca_blue != baseline.lens_corrections.ca_blue
    )
    detail_blocked = detail_changed and not allow_detail
    ca_blocked = ca_changed and not ca_allowed
    if detail_blocked or ca_blocked:
        if detail_blocked and ca_blocked:
            msg_en = (
                "Inspect Detail and high-contrast corners at 100%. These reduced previews "
                "cannot verify sharpening, noise reduction, or lateral chromatic aberration."
            )
            msg_zh = "请在 100% 视图检查细节与高反差边角。缩略预览不能验证锐化、降噪或横向色差效果。"
            failed_gate = ["detail_requires_100pct", "ca_requires_100pct"]
        elif detail_blocked:
            msg_en = "Inspect Detail at 100%. These reduced previews cannot verify sharpening or noise reduction."
            msg_zh = "请在 100% 视图检查细节。缩略预览不能验证锐化或降噪效果。"
            failed_gate = ["detail_requires_100pct"]
        else:
            msg_en = "Inspect high-contrast corners at 100%. These reduced previews cannot verify lateral chromatic aberration."
            msg_zh = "请在 100% 视图检查高反差边角。缩略预览不能验证横向色差校正效果。"
            failed_gate = ["ca_requires_100pct"]
        report = AgentReport("blocked", notices=((msg_en, msg_zh),))
        return _blocked_report(report, {"can_apply": False, "failed_checks": failed_gate,
                                        "warnings": [msg_en], "reason": msg_en})
    trace = ("observe", "diagnose", "recommend", "render_trial", "verify", "await_user")
    try:
        before = np.array(_pixels(render(baseline)), copy=True)
        _cancelled(cancel)
        after = np.array(_pixels(render(candidate)), copy=True)
        _cancelled(cancel)
    except CancelledError:
        raise
    except Exception:
        msg_en = "The trial could not be rendered. No edit was applied; inspect manually or analyze again."
        report = AgentReport("blocked", trace=trace[:4], notices=((
            msg_en,
            "无法生成试调。本轮未修改照片；请手动检查或重新分析。"),))
        return _blocked_report(report, {"can_apply": False, "failed_checks": ["render_error"], "warnings": [msg_en], "reason": msg_en})
    for pixels in (before, after):
        pixels.setflags(write=False)
    same_geometry = before.shape == after.shape and _aligned(baseline, candidate)
    left, right = measure_preview(before), measure_preview(after)
    results = []
    failed_checks = []
    for check in plan.checks:
        if check.metric == "visual":
            results.append(CheckResult(check, None, None, "visual"))
        elif not same_geometry:
            results.append(CheckResult(check, None, None, "unaligned"))
            failed_checks.append(f"{check.region}.{check.metric}:unaligned")
        else:
            a, b = left[check.region][check.metric], right[check.region][check.metric]
            tolerance = 1e-5 if "fraction" in check.metric else .0005
            matched = (b > a + tolerance if check.direction == "increase" else
                       b < a - tolerance if check.direction == "decrease" else abs(b - a) <= .005)
            verdict = "observed" if matched else "failed"
            if not matched:
                failed_checks.append(f"{check.region}.{check.metric}:expected_{check.direction}({a:.4f}->{b:.4f})")
            results.append(CheckResult(check, a, b, verdict))
    notices = [("Measurements check the stated change, not aesthetic quality. Compare the trial and use Undo after applying.",
                "统计只验证所述变化，不代表审美改善。请比较试调，应用后可撤销。")]
    if detail_changed and allow_detail:
        notices.append(("Detail change tested after 100% crop inspection; confirm texture and noise in the native crop.",
                        "已在 100% 原生裁剪核验后生成细节试调；请结合细节缩略图复核纹理与噪点。"))
    if ca_changed and ca_allowed:
        notices.append(("Lateral CA tested after 100% crop inspection; confirm high-contrast corner fringes in the native crop.",
                        "已在 100% 原生裁剪核验后生成横向色差试调；请结合边角原生裁剪复核紫边/彩边。"))
    failed = any(r.verdict in ("failed", "unaligned") for r in results)
    warnings: list[str] = []
    if before.shape == after.shape and np.array_equal(before, after):
        failed = True
        msg_en = "The trial has no visible pixel change at this preview resolution."
        notices.append((msg_en, "试调在当前预览分辨率没有像素变化。"))
        failed_checks.append("no_visible_change")
    left_clip = measure_channel_clipping(before)
    right_clip = measure_channel_clipping(after)
    all_ceil_delta = (
        right_clip["all_channels_ceiling_fraction"] - left_clip["all_channels_ceiling_fraction"]
        if same_geometry
        else None
    )
    dual_ceil_delta = (
        right_clip["dual_channel_ceiling_fraction"] - left_clip["dual_channel_ceiling_fraction"]
        if same_geometry
        else None
    )
    single_ceil_delta = (
        right_clip["single_channel_ceiling_fraction"] - left_clip["single_channel_ceiling_fraction"]
        if same_geometry
        else None
    )
    chromatic_ceiling_only = False
    if same_geometry:
        assert all_ceil_delta is not None and dual_ceil_delta is not None and single_ceil_delta is not None
        if all_ceil_delta > 0.01:
            en = "More pixels reach the display ceiling (all R/G/B channels clipped to 255); inspect bright texture."
            zh = "更多像素三通道同时达到显示上限（255 纯白溢出），请检查高光纹理。"
            notices.append((en, zh))
            warnings.append(en)
        elif dual_ceil_delta > 0.015 or (all_ceil_delta + dual_ceil_delta) > 0.02:
            en = "Dual-channel display ceiling increased; two channels clipped while one channel still retains texture."
            zh = "双通道达到显示上限的比例增加；仍有单通道保留纹理，请确认亮部色彩过渡。"
            notices.append((en, zh))
            warnings.append(en)
        elif single_ceil_delta > 0.01:
            chromatic_ceiling_only = True
            risen = [
                c.upper()
                for c in ("r", "g", "b")
                if right_clip[c]["ceiling_fraction"] > left_clip[c]["ceiling_fraction"] + 0.005
            ] or [c.upper() for c in right_clip["clipped_channels"]] or ["RGB"]
            risen_txt = "/".join(risen)
            surv_txt = "/".join(c.upper() for c in right_clip["surviving_texture_channels"]) or "other channels"
            en = (
                f"Single-channel chromatic ceiling ({risen_txt}) increased while {surv_txt} retain texture "
                "and neutral white did not blow out."
            )
            zh = (
                f"仅单通道（{risen_txt}）到达显示上限，其余通道（{surv_txt}）仍保留纹理，未发生中性高光纯白死白。"
            )
            notices.append((en, zh))
        if right["whole"]["display_floor_fraction"] > left["whole"]["display_floor_fraction"] + .01:
            en = "More pixels reach display black; inspect shadow texture."
            zh = "更多像素达到显示黑位，请检查暗部纹理。"
            notices.append((en, zh))
            warnings.append(en)

    roi_clipping_doc: dict[str, Any] | None = None
    raw_roi = getattr(request, "roi", None)
    if same_geometry and raw_roi is not None:
        from .coach import validate_coach_roi

        roi = validate_coach_roi(raw_roi)
        if roi is not None:
            x0, y0, x1, y1 = _roi_pixel_bounds(before.shape, roi)
            roi_left = measure_channel_clipping(before[y0:y1, x0:x1])
            roi_right = measure_channel_clipping(after[y0:y1, x0:x1])
            roi_all_delta = roi_right["all_channels_ceiling_fraction"] - roi_left["all_channels_ceiling_fraction"]
            roi_dual_delta = roi_right["dual_channel_ceiling_fraction"] - roi_left["dual_channel_ceiling_fraction"]
            roi_single_delta = roi_right["single_channel_ceiling_fraction"] - roi_left["single_channel_ceiling_fraction"]
            roi_any_delta = roi_right["display_ceiling_fraction"] - roi_left["display_ceiling_fraction"]
            if roi_all_delta > 0.02 and (all_ceil_delta is None or all_ceil_delta <= 0.01):
                en = "Selected ROI pixels reach the display ceiling (all R/G/B channels clipped to 255); inspect local bright texture."
                zh = "所选区域（ROI）内更多像素三通道同时到达显示上限（255 死白），请检查局部亮部纹理。"
                notices.append((en, zh))
                warnings.append(en)
                chromatic_ceiling_only = False
            elif (
                roi_all_delta <= 0.01
                and roi_dual_delta <= 0.015
                and (roi_all_delta + roi_dual_delta) <= 0.015
                and roi_single_delta > 0.02
                and not chromatic_ceiling_only
                and (all_ceil_delta is None or all_ceil_delta <= 0.01)
                and (dual_ceil_delta is None or dual_ceil_delta <= 0.015)
                and (
                    all_ceil_delta is None
                    or dual_ceil_delta is None
                    or (all_ceil_delta + dual_ceil_delta) <= 0.02
                )
            ):
                chromatic_ceiling_only = True
                risen_roi = [
                    c.upper()
                    for c in ("r", "g", "b")
                    if roi_right[c]["ceiling_fraction"] > roi_left[c]["ceiling_fraction"] + 0.005
                ] or [c.upper() for c in roi_right["clipped_channels"]] or ["RGB"]
                risen_txt = "/".join(risen_roi)
                en = (
                    f"Selected ROI has single-channel chromatic ceiling ({risen_txt}) with unclipped channels "
                    "retaining texture and no neutral white blowout."
                )
                zh = (
                    f"所选区域（ROI）仅单通道（{risen_txt}）到达显示上限，其余通道保留纹理且未发生中性死白。"
                )
                notices.append((en, zh))
            roi_clipping_doc = {
                "before_kind": roi_left["highlight_clip_kind"],
                "after_kind": roi_right["highlight_clip_kind"],
                "display_ceiling_delta": round(roi_any_delta, 5),
                "all_channels_ceiling_delta": round(roi_all_delta, 5),
                "dual_channel_ceiling_delta": round(roi_dual_delta, 5),
                "single_channel_ceiling_delta": round(roi_single_delta, 5),
                "after_white_percent": round(roi_right["display_ceiling_fraction"] * 100.0, 2),
                "after_all_white_percent": round(roi_right["all_channels_ceiling_fraction"] * 100.0, 2),
                "clipped_channels": list(roi_right["clipped_channels"]),
                "surviving_texture_channels": list(roi_right["surviving_texture_channels"]),
            }
    existing_ids = {g.id for g in baseline.local_gradients}
    new_masks = tuple(g for g in candidate.local_gradients if g.id not in existing_ids)
    key_radials = [g for g in new_masks if isinstance(g, RadialGradient) and not g.inverted and g.exposure_ev >= 0.25]
    if key_radials:
        has_broad_key = any(
            abs(g.end[0] - g.start[0]) >= 0.20 and abs(g.end[1] - g.start[1]) >= 0.16
            for g in key_radials
        )
        if not has_broad_key:
            en = (
                "Radial spotlight mask is very small (< 0.20x0.16) and risks looking like a bright dot; "
                "widen start/end around the subject crest or use build_lighting_rig."
            )
            zh = "径向聚光蒙版过小（可能出现孤立亮斑），请扩大覆盖主体顶部区域或使用 build_lighting_rig 生成双蒙版。"
            notices.append((en, zh))
            warnings.append(en)
        if any(g.feather < 0.45 for g in key_radials):
            en = "Radial spotlight feather is below 0.45 and may create a hard halo; increase feather to >= 0.65."
            zh = "径向聚光蒙版羽化值低于 0.45，容易产生生硬边缘；建议提高至 0.65 以上。"
            notices.append((en, zh))
            warnings.append(en)
        if all(g.warmth > 0.15 and g.shadows <= 0.05 for g in key_radials) and (
            left["whole"]["mean_luminance"] < 0.18 or left["center"]["mean_luminance"] < 0.15
        ):
            en = (
                "Warm spotlight on a dim scene has no local shadow lift; add local shadows (+0.20..+0.38) "
                "so dark foreground subjects illuminate cleanly without blowing out bright ground."
            )
            zh = "偏暗画面中的暖色聚光灯缺少局部阴影提亮（shadows），建议补充 +0.20..+0.38 避免仅亮起浅色地面。"
            notices.append((en, zh))
            warnings.append(en)
    brightening_radials = [
        g for g in new_masks
        if isinstance(g, RadialGradient) and not g.inverted and (g.exposure_ev >= 0.18 or g.shadows >= 0.18)
    ]
    if same_geometry and brightening_radials and any(
        _detect_radial_halo_bleed(
            before, after, g, source_size=request.source_size, candidate=candidate,
        )
        for g in brightening_radials
    ):
        en = (
            "Radial mask bleeds a glowing halo or warm cast onto adjacent smooth background/sky "
            "(halo_bleed); lower luma_max, enable edge_aware, reduce exposure/warmth, or use global/linear adjustments."
        )
        zh = "径向提亮蒙版向周围平滑天空/背景溢出了发光假光晕（halo_bleed）；请降低 luma_max 并开启 edge_aware、减弱局部曝光与暖度，或改用全局与线性渐变调整。"
        notices.append((en, zh))
        warnings.append(en)
    whole_luma_delta = (right["whole"]["mean_luminance"] - left["whole"]["mean_luminance"]) if same_geometry else None
    ceiling_delta = (right["whole"]["display_ceiling_fraction"] - left["whole"]["display_ceiling_fraction"]) if same_geometry else None
    floor_delta = (right["whole"]["display_floor_fraction"] - left["whole"]["display_floor_fraction"]) if same_geometry else None
    metrics_delta = {
        "can_apply": not failed,
        "same_geometry": same_geometry,
        "whole_luminance_delta": round(whole_luma_delta, 5) if whole_luma_delta is not None else None,
        "ceiling_delta": round(ceiling_delta, 5) if ceiling_delta is not None else None,
        "all_channels_ceiling_delta": round(all_ceil_delta, 5) if all_ceil_delta is not None else None,
        "dual_channel_ceiling_delta": round(dual_ceil_delta, 5) if dual_ceil_delta is not None else None,
        "single_channel_ceiling_delta": round(single_ceil_delta, 5) if single_ceil_delta is not None else None,
        "floor_delta": round(floor_delta, 5) if floor_delta is not None else None,
        "highlight_clip_kind": right_clip["highlight_clip_kind"],
        "before_highlight_clip_kind": left_clip["highlight_clip_kind"],
        "chromatic_ceiling_only": bool(chromatic_ceiling_only),
        "channel_clipping": {
            "before_all_white_percent": round(left_clip["all_channels_ceiling_fraction"] * 100.0, 2),
            "after_all_white_percent": round(right_clip["all_channels_ceiling_fraction"] * 100.0, 2),
            "before_white_percent": round(left_clip["display_ceiling_fraction"] * 100.0, 2),
            "after_white_percent": round(right_clip["display_ceiling_fraction"] * 100.0, 2),
            "after_channel_white_percent": {
                c: round(right_clip[c]["ceiling_fraction"] * 100.0, 2) for c in ("r", "g", "b")
            },
            "clipped_channels": list(right_clip["clipped_channels"]),
            "surviving_texture_channels": list(right_clip["surviving_texture_channels"]),
        },
        "failed_checks": failed_checks,
        "warnings": warnings,
    }
    if roi_clipping_doc is not None:
        metrics_delta["roi_clipping"] = roi_clipping_doc
    prelim_report = AgentReport("blocked" if failed else "review", not failed,
                                tuple(results), tuple(notices), trace, before, after)
    trial_score = score_trial_candidate(
        prelim_report,
        metrics_delta,
        plan=plan,
        goal=request.goal,
        question=getattr(request, "question", ""),
    )
    report = replace(prelim_report, score=trial_score)
    metrics_delta["score"] = trial_score.to_dict()
    return report, metrics_delta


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
    region = spatial_w >= 0.25
    if int(region.sum()) < 32:
        return False
    b_f = before_px.astype(np.float32) / 255.0
    a_f = after_px.astype(np.float32) / 255.0
    l0 = 0.2126 * b_f[..., 0] + 0.7152 * b_f[..., 1] + 0.0722 * b_f[..., 2]
    l1 = 0.2126 * a_f[..., 0] + 0.7152 * a_f[..., 1] + 0.0722 * a_f[..., 2]
    gx = np.abs(np.diff(l0, axis=1, prepend=l0[:, :1]))
    gy = np.abs(np.diff(l0, axis=0, prepend=l0[:1, :]))
    grad = gx + gy
    p30 = float(np.percentile(l0[region], 30))
    smooth_bg = region & (grad < 0.035) & (l0 > p30 + 0.05)
    if int(smooth_bg.sum()) < max(24, int(0.08 * int(region.sum()))):
        return False
    dark_subj = region & (l0 <= p30 + 0.03)
    bg_lift = float((l1 - l0)[smooth_bg].mean())
    subj_lift = float((l1 - l0)[dark_subj].mean()) if bool(dark_subj.any()) else 0.0
    bg_rb0 = float((b_f[..., 0] - b_f[..., 2])[smooth_bg].mean())
    bg_rb1 = float((a_f[..., 0] - a_f[..., 2])[smooth_bg].mean())
    warm_spill = (bg_rb1 - bg_rb0) > 0.045 and bg_rb0 <= 0.05
    return (
        bg_lift > 0.055
        or (bg_lift > 0.030 and bg_lift > max(0.015, subj_lift * 1.15))
        or warm_spill
    )


def build_reflexion_prompt_summary(
    report: AgentReport,
    metrics_delta: dict,
    *,
    score: TrialScore | None = None,
    comparison: dict[str, Any] | None = None,
) -> dict:
    """Summarize trial check outcomes, objective score, and comparative reflexion for the agent loop."""
    reasons = list(metrics_delta.get("failed_checks", [])) + list(metrics_delta.get("warnings", []))
    should_backtrack = bool(comparison and comparison.get("should_backtrack"))
    needs_repair = (not report.can_apply) or bool(metrics_delta.get("warnings")) or should_backtrack
    if should_backtrack and "regressed_vs_best" not in reasons:
        reasons.append("regressed_vs_best")
    if not report.can_apply:
        instruction = (
            "Trial checks FAILED (" + (", ".join(reasons) or "policy check failed") + "). "
            "Inspect the rendered trial image for artifacts, reduce magnitude or adjust checks/parameters, "
            "and call propose_and_preview_trial again or switch decision to stop/inspect if unrecoverable."
        )
    elif metrics_delta.get("warnings"):
        instruction = (
            "Numeric checks passed WITH endpoint clipping warnings (" + ", ".join(metrics_delta["warnings"]) + "). "
            "Visually inspect the rendered trial preview carefully: if highlight/shadow detail is lost or halos appear, "
            "dial back the adjustment and run one repaired propose_and_preview_trial."
        )
    else:
        instruction = (
            'Numeric checks passed cleanly. Inspect the rendered trial preview visually for halos, color casts, or '
            'unnatural transitions; if you recommend this verified trial, deliver your final structured feedback with '
            'workflow.decision="recommend" and copy the EXACT verified actions array into top-level "actions" '
            '(leaving "actions" empty or setting decision="inspect" disables the user\'s Apply button).'
        )
        if metrics_delta.get("chromatic_ceiling_only"):
            instruction += (
                " Note: only a single chromatic channel reached 255 while unclipped channels retain texture and "
                "all-channel neutral white did not blow out; do not needlessly darken vivid sunset/neon highlights "
                "unless visual color quality suffers."
            )
    if comparison and comparison.get("summary"):
        instruction = f"{comparison['summary']} {instruction}"
    out: dict[str, Any] = {"needs_repair": needs_repair, "reasons": reasons, "instruction": instruction}
    if report.can_apply and not metrics_delta.get("warnings") and metrics_delta.get("chromatic_ceiling_only"):
        out["clipping_grounding"] = "chromatic_ceiling_only"
    eff_score = score or report.score
    if eff_score is not None:
        out["score"] = eff_score.to_dict()
    if comparison is not None:
        out["comparison"] = dict(comparison)
    return out


def check_trial(request, feedback, render: Callable[[EditValues], np.ndarray], *, cancel=None):
    """Run one bounded dry run, with no editor mutations or additional model calls.

    The renderer is owned by the existing serial image worker. Current and trial
    use its SAME formal path. Model judgments are never reported as measured facts.
    """
    _cancelled(cancel)
    plan = feedback.agent_plan
    if plan is None:
        return feedback  # Legacy replies stay readable under their existing contract.
    if (feedback.photo_id, feedback.session_id, feedback.state_version) != (
            request.photo_id, request.session_id, request.state_version):
        raise ValueError("Workflow belongs to another photo or edit.")
    report, _ = evaluate_trial_candidate(request, plan, feedback.actions, render, cancel=cancel, allow_detail=False)
    return replace(feedback, agent_report=report)
