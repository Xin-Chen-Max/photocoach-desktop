"""Coach agent plan schema, validation policy, trial scoring, ledger, and reflexion summary.

Depends only on stdlib, numpy (type annotations), coach_grounding, and
coach_mask_grounding thresholds. Never imports widgets, imaging, or runtime.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import re
from typing import Any, Callable

import numpy as np

from .coach_grounding import (
    COLOR_BALANCE_ISSUE_KINDS,
    CURVE_EFFECTIVE_SLOPE_THRESHOLD,
    CURVE_MAX_SLOPE_THRESHOLD,
    CURVE_MIDTONE_SLOPE_THRESHOLD,
    CURVE_SHADOW_CRUSH_X_THRESHOLD,
    CURVE_WASHED_BLACK_THRESHOLD,
    MIDTONE_CAST_WARN_AB,
    REGIONS,
    ROI_NEUTRAL_SHIFT_WARN_AB,
    ROI_SKIN_SHIFT_WARN_AB,
    _finite_float,
)
from .coach_mask_grounding import (
    MASK_STACK_GLOBAL_COMBINED_EV_WARN,
    MASK_STACK_OVERDARK_EV_WARN,
    MASK_STACK_OVERFILL_EFF_EV_WARN,
    MASK_STACK_OVERFILL_EV_WARN,
)


METRICS = ("mean_luminance", "display_ceiling_fraction", "display_floor_fraction", "visual")
MAX_TRIAL_CANDIDATES = 8
_BACKTRACK_SCORE_MARGIN = 2.0
_HARD_BLOCK_REASONS = frozenset({
    "policy",
    "render_error",
    "no_visible_change",
    "detail_requires_100pct",
    "ca_requires_100pct",
    "curve_non_monotonic",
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
    curve_penalty: float = 0.0
    color_balance_penalty: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": float(self.total),
            "checks_score": float(self.checks_score),
            "clipping_penalty": float(self.clipping_penalty),
            "halo_penalty": float(self.halo_penalty),
            "curve_penalty": float(self.curve_penalty),
            "color_balance_penalty": float(self.color_balance_penalty),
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
            curve_zh = f"，曲线扣分 -{sc.curve_penalty:.1f}" if sc.curve_penalty > 0.0 else ""
            curve_en = f", curve -{sc.curve_penalty:.1f}" if sc.curve_penalty > 0.0 else ""
            color_zh = f"，色彩扣分 -{sc.color_balance_penalty:.1f}" if sc.color_balance_penalty > 0.0 else ""
            color_en = f", color -{sc.color_balance_penalty:.1f}" if sc.color_balance_penalty > 0.0 else ""
            lines.append(
                (
                    f"客观核验分：{sc.total:.1f}/100（核验 {sc.passed_checks}/{sc.total_checks}，"
                    f"裁剪扣分 -{sc.clipping_penalty:.1f}，光晕扣分 -{sc.halo_penalty:.1f}{curve_zh}{color_zh}；非审美评分）"
                )
                if zh
                else (
                    f"Technical check score: {sc.total:.1f}/100 (checks {sc.passed_checks}/{sc.total_checks}, "
                    f"clipping -{sc.clipping_penalty:.1f}, halo -{sc.halo_penalty:.1f}{curve_en}{color_en}; not an aesthetic rating)"
                )
            )
        lines.extend(n[1 if zh else 0] for n in self.notices)
        return tuple(lines)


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
    all_floor_delta = _finite_float(delta.get("all_channels_floor_delta"))
    dual_floor_delta = _finite_float(delta.get("dual_channel_floor_delta"))
    single_floor_delta = _finite_float(delta.get("single_channel_floor_delta"))
    near_floor_delta = _finite_float(delta.get("all_channels_near_floor_delta"))
    roi_shadow = delta.get("roi_shadow_crush") if isinstance(delta.get("roi_shadow_crush"), dict) else None
    roi_all_floor_delta = _finite_float(roi_shadow.get("all_channels_floor_delta")) if roi_shadow is not None else None
    roi_near_floor_delta = _finite_float(roi_shadow.get("all_channels_near_floor_delta")) if roi_shadow is not None else None
    moody_intent_val = bool(delta.get("moody_shadow_intent"))
    roi_all_floor_thresh = 0.06 if moody_intent_val else 0.02
    roi_near_floor_thresh = 0.12 if moody_intent_val else 0.06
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
    if all_floor_delta is not None:
        all_f_inc = max(0.0, all_floor_delta)
        dual_f_inc = max(0.0, dual_floor_delta) if dual_floor_delta is not None else 0.0
        single_f_inc = max(0.0, single_floor_delta) if single_floor_delta is not None else 0.0
        near_f_inc = max(0.0, near_floor_delta) if near_floor_delta is not None else 0.0
        if moody_intent_val:
            effective_floor_inc = (
                0.35 * max(0.0, all_f_inc - 0.05)
                + 0.25 * max(0.0, near_f_inc - 0.12)
                + 0.25 * max(0.0, dual_f_inc - 0.12)
            )
            if roi_all_floor_delta is not None and roi_all_floor_delta > roi_all_floor_thresh:
                effective_floor_inc = max(effective_floor_inc, 0.35 * (roi_all_floor_delta - 0.04))
            if roi_near_floor_delta is not None and roi_near_floor_delta > roi_near_floor_thresh:
                effective_floor_inc = max(effective_floor_inc, 0.25 * (roi_near_floor_delta - 0.10))
        else:
            effective_floor_inc = (
                all_f_inc
                + 0.40 * max(0.0, near_f_inc - 0.04)
                + 0.45 * max(0.0, dual_f_inc - 0.015)
                + 0.05 * max(0.0, single_f_inc - 0.10)
            )
            if roi_all_floor_delta is not None and roi_all_floor_delta > roi_all_floor_thresh:
                effective_floor_inc = max(effective_floor_inc, 0.50 * roi_all_floor_delta)
            if roi_near_floor_delta is not None and roi_near_floor_delta > roi_near_floor_thresh:
                effective_floor_inc = max(effective_floor_inc, 0.35 * (roi_near_floor_delta - 0.04))
    else:
        effective_floor_inc = max(0.0, floor_delta) if floor_delta is not None else 0.0
    neutral_clip_warns = sum(
        1
        for w in warnings
        if ("display ceiling" in w.lower() and "dual-channel" not in w.lower()) or "display black" in w.lower()
    )
    dual_clip_warns = sum(
        1
        for w in warnings
        if "dual-channel display ceiling" in w.lower()
        or "dual-channel shadow floor" in w.lower()
        or "near-black shadow crush" in w.lower()
    )
    clipping_penalty = min(
        25.0,
        (effective_ceil_inc + effective_floor_inc) * 180.0 + 4.0 * neutral_clip_warns + 2.0 * dual_clip_warns,
    )

    ms_g = delta.get("mask_stack_grounding") if isinstance(delta.get("mask_stack_grounding"), dict) else None
    ms_guard = ms_g is not None and ms_g.get("guard_triggered") is not False
    ms_triggered = {str(x) for x in (ms_g.get("triggered_issues") or ())} if ms_guard else set()
    has_halo_bleed = bool(any("halo_bleed" in w for w in warnings) or ("backdrop_halo_bleed" in ms_triggered))
    halo_penalty = 18.0 if has_halo_bleed else 0.0
    if ms_guard:
        if "stack_overfill" in ms_triggered:
            pos_ev = _finite_float(ms_g.get("peak_overlap_positive_ev")) or 0.0
            eff_ev = _finite_float(ms_g.get("peak_overlap_effective_ev")) or 0.0
            neg_ev = _finite_float(ms_g.get("peak_overlap_negative_ev")) or 0.0
            comb_ev = _finite_float(ms_g.get("peak_combined_ev")) or 0.0
            excess_ev = max(
                0.0,
                pos_ev - MASK_STACK_OVERFILL_EV_WARN,
                eff_ev - MASK_STACK_OVERFILL_EFF_EV_WARN,
                (comb_ev - MASK_STACK_GLOBAL_COMBINED_EV_WARN) if pos_ev >= 1.0 else 0.0,
                abs(neg_ev) - abs(MASK_STACK_OVERDARK_EV_WARN) if neg_ev <= MASK_STACK_OVERDARK_EV_WARN else 0.0,
            )
            halo_penalty += 12.0 + min(8.0, excess_ev * 6.0)
        if "isolation_guard_dropped" in ms_triggered:
            halo_penalty += 11.0
        if "feather_too_hard" in ms_triggered and not any("feather is below 0.45" in w for w in warnings):
            halo_penalty += 6.0
    for w in warnings:
        if "< 0.20x0.16" in w:
            halo_penalty += 6.0
        if "feather is below 0.45" in w:
            halo_penalty += 6.0
        if "no local shadow lift" in w:
            halo_penalty += 4.0
    halo_penalty = min(25.0, halo_penalty)

    curve_grounding = delta.get("curve_grounding") if isinstance(delta.get("curve_grounding"), dict) else None
    curve_penalty = 0.0
    cg_issues: set[str] = set()
    if curve_grounding is not None:
        if curve_grounding.get("guard_triggered"):
            raw_cg_issues = curve_grounding.get("triggered_issues") or curve_grounding.get("issues") or ()
            if not raw_cg_issues:
                st_fb = str(curve_grounding.get("status") or "")
                if st_fb in ("non_monotonic", "washed_black", "crushed_shadows", "steep_midtone_slope"):
                    raw_cg_issues = (st_fb,)
            cg_issues = {str(x) for x in raw_cg_issues}
            if "non_monotonic" in cg_issues:
                curve_penalty += 22.0
            if "washed_black" in cg_issues:
                by = _finite_float(curve_grounding.get("black_point_y"))
                by_val = by if by is not None else CURVE_WASHED_BLACK_THRESHOLD
                curve_penalty += 14.0 + min(6.0, max(0.0, by_val - CURVE_WASHED_BLACK_THRESHOLD) * 40.0)
            if "crushed_shadows" in cg_issues:
                cx_s = _finite_float(curve_grounding.get("shadow_crush_x"))
                cx_val = cx_s if cx_s is not None else CURVE_SHADOW_CRUSH_X_THRESHOLD
                curve_penalty += 12.0 + min(6.0, max(0.0, cx_val - CURVE_SHADOW_CRUSH_X_THRESHOLD) * 35.0)
            if "steep_midtone_slope" in cg_issues:
                ms = _finite_float(curve_grounding.get("midtone_max_slope"))
                es = _finite_float(curve_grounding.get("effective_midtone_slope"))
                max_s = _finite_float(curve_grounding.get("max_slope"))
                ms_val = ms if ms is not None else 1.0
                es_val = es if es is not None else ms_val
                excess = max(
                    0.0,
                    ms_val - CURVE_MIDTONE_SLOPE_THRESHOLD,
                    es_val - CURVE_EFFECTIVE_SLOPE_THRESHOLD,
                    (max_s - CURVE_MAX_SLOPE_THRESHOLD) if max_s is not None else 0.0,
                )
                curve_penalty += 12.0 + min(8.0, excess * 6.0)
    else:
        for w in warnings:
            wl = w.lower()
            if "rgb curve" in wl and (
                "non-monotonic" in wl
                or "black endpoint" in wl
                or "crushes shadows" in wl
                or "midtone slope" in wl
            ):
                curve_penalty += 12.0
    curve_penalty = min(25.0, curve_penalty)

    cb_grounding = delta.get("color_balance_grounding") if isinstance(delta.get("color_balance_grounding"), dict) else None
    roi_cb_doc = delta.get("roi_color_balance") if isinstance(delta.get("roi_color_balance"), dict) else None
    color_balance_penalty = 0.0
    cb_issues: set[str] = set()
    if cb_grounding is not None:
        if cb_grounding.get("guard_triggered"):
            raw_cb_issues = cb_grounding.get("triggered_issues") or cb_grounding.get("issues") or ()
            if not raw_cb_issues:
                cb_fb = str(cb_grounding.get("color_balance_kind") or "")
                if cb_fb in COLOR_BALANCE_ISSUE_KINDS:
                    raw_cb_issues = (cb_fb,)
            cb_issues = {str(x) for x in raw_cb_issues}
            if "wb_grading_conflict" in cb_issues:
                color_balance_penalty += 14.0
            if "skin_tone_shift" in cb_issues or "roi_skin_tone_shift" in cb_issues:
                sk_s = _finite_float(cb_grounding.get("skin_shift_ab")) or 0.0
                r_sk_s = _finite_float((roi_cb_doc or {}).get("skin_shift_ab")) or 0.0
                eff_sk = max(sk_s, r_sk_s)
                color_balance_penalty += 11.0 + min(6.0, max(0.0, eff_sk - ROI_SKIN_SHIFT_WARN_AB) * 0.9)
            if "neutral_gray_shift" in cb_issues or "roi_neutral_gray_shift" in cb_issues:
                ng_s = _finite_float(cb_grounding.get("neutral_shift_ab")) or 0.0
                r_ng_s = _finite_float((roi_cb_doc or {}).get("neutral_shift_ab")) or 0.0
                eff_ng = max(ng_s, r_ng_s)
                color_balance_penalty += 10.0 + min(6.0, max(0.0, eff_ng - ROI_NEUTRAL_SHIFT_WARN_AB) * 0.85)
            if "midtone_cast" in cb_issues:
                md_s = _finite_float(cb_grounding.get("midtone_shift_ab")) or 0.0
                color_balance_penalty += 9.0 + min(6.0, max(0.0, md_s - MIDTONE_CAST_WARN_AB) * 0.8)
            if cb_grounding.get("cast_overshoot"):
                color_balance_penalty += 6.0
    else:
        for w in warnings:
            wl = w.lower()
            if (
                "color grading" in wl
                or "neutral gray" in wl
                or "skin tone" in wl
                or "white balance" in wl
                or "midtone cast" in wl
            ):
                color_balance_penalty += 10.0
    color_balance_penalty = min(25.0, color_balance_penalty)

    goal_alignment = 4.0 if (report.can_apply and not warnings) else 0.0
    if curve_grounding is not None:
        if curve_grounding.get("matte_film_intent") and not curve_grounding.get("issues"):
            goal_alignment += 3.0
        elif curve_grounding.get("guard_triggered") and (cg_issues or curve_grounding.get("issues")):
            goal_alignment -= 3.0
    if cb_grounding is not None:
        if cb_grounding.get("guard_triggered") and (cb_issues or cb_grounding.get("issues")):
            goal_alignment -= 3.0
        elif report.can_apply and not warnings and (
            cb_grounding.get("creative_grade_intent") or cb_grounding.get("cast_reduced")
        ):
            goal_alignment += 2.5
    if moody_intent_val and report.can_apply and not warnings and (
        delta.get("chromatic_shadow_only")
        or delta.get("shadow_crush_kind") in ("single_channel_shadow", "dual_channel_shadow")
    ):
        goal_alignment += 2.5
    if ms_g is not None:
        if ms_g.get("guard_triggered"):
            goal_alignment -= 3.0
        elif (
            report.can_apply
            and not warnings
            and ms_g.get("masks_changed")
            and ms_g.get("mask_stack_kind") == "isolated_stack"
        ):
            goal_alignment += 2.0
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
        if _LIFT_GOAL_RE.search(intent) and not moody_intent_val and whole_luma_delta is not None:
            roi_shadow_bad = (
                (roi_all_floor_delta is not None and roi_all_floor_delta > roi_all_floor_thresh)
                or (roi_near_floor_delta is not None and roi_near_floor_delta > roi_near_floor_thresh)
            )
            whole_shadow_bad = (
                (all_floor_delta is not None and all_floor_delta > (0.05 if moody_intent_val else 0.01))
                or (near_floor_delta is not None and near_floor_delta > (0.12 if moody_intent_val else 0.04))
                or (all_floor_delta is None and floor_delta is not None and floor_delta > 0.005)
            )
            if whole_luma_delta > 0.005 and not whole_shadow_bad and not roi_shadow_bad:
                goal_alignment += 4.0
            elif whole_luma_delta < -0.005 or whole_shadow_bad or roi_shadow_bad:
                goal_alignment -= 4.0
        if _REALISM_GOAL_RE.search(intent):
            if has_halo_bleed:
                goal_alignment -= 4.0
            elif report.can_apply and not warnings:
                goal_alignment += 3.0
    goal_alignment = max(-10.0, min(16.0, goal_alignment))

    raw = checks_score - clipping_penalty - halo_penalty - curve_penalty - color_balance_penalty + goal_alignment
    if report.can_apply:
        total = max(50.0, min(100.0, raw))
    else:
        total = max(0.0, min(45.0, raw))

    total = round(total, 2)
    checks_score = round(checks_score, 2)
    clipping_penalty = round(clipping_penalty, 2)
    halo_penalty = round(halo_penalty, 2)
    curve_penalty = round(curve_penalty, 2)
    color_balance_penalty = round(color_balance_penalty, 2)
    goal_alignment = round(goal_alignment, 2)
    curve_bit = f", curve -{curve_penalty:.1f}" if curve_penalty > 0.0 else ""
    color_bit = f", color -{color_balance_penalty:.1f}" if color_balance_penalty > 0.0 else ""
    summary = (
        f"score {total:.1f}/100 (checks {passed_checks}/{total_checks}, "
        f"clip -{clipping_penalty:.1f}, halo -{halo_penalty:.1f}{curve_bit}{color_bit}, align {goal_alignment:+.1f})"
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
        curve_penalty=curve_penalty,
        color_balance_penalty=color_balance_penalty,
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
            "Numeric checks passed WITH verification warnings (" + ", ".join(metrics_delta["warnings"]) + "). "
            "Visually inspect the rendered trial preview carefully: if highlight/shadow detail is lost, curve contrast is extreme, or halos appear, "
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
        if metrics_delta.get("chromatic_shadow_only"):
            ch_desc = (
                "two chromatic channels"
                if metrics_delta.get("shadow_crush_kind") == "dual_channel_shadow"
                else "a single chromatic channel"
            )
            instruction += (
                f" Note: only {ch_desc} reached 0 while surviving channels retain shadow tone and "
                "all-channel blacks did not crush; do not needlessly lift deep blue-hour or split-toned shadows "
                "unless shadow detail is intentionally required."
            )
    shadow_g = metrics_delta.get("shadow_grounding")
    shadow_grounding_tag: str | None = None
    if isinstance(shadow_g, dict):
        if shadow_g.get("guard_triggered"):
            sh_issues = [str(x) for x in (shadow_g.get("triggered_issues") or ())]
            shadow_grounding_tag = sh_issues[0] if sh_issues else str(shadow_g.get("whole_kind") or "flagged")
            sh_repairs: list[str] = []
            if any(k in sh_issues for k in ("blocked_blacks", "roi_blocked_blacks")):
                sh_repairs.append("raise blacks, lift shadows, or soften contrast so R/G/B do not all hit 0")
            if any(k in sh_issues for k in ("near_black_crush", "roi_near_black_crush")):
                sh_repairs.append("pull blacks/contrast back so dark detail stays above RGB 5")
            if "dual_channel_shadow" in sh_issues:
                sh_repairs.append("ease dark saturation or color grading so two channels do not clip at 0 simultaneously")
            if sh_repairs:
                instruction += " Shadow repair: " + "; ".join(sh_repairs) + "."
        elif report.can_apply and not metrics_delta.get("warnings") and metrics_delta.get("chromatic_shadow_only"):
            shadow_grounding_tag = "chromatic_shadow_only"
        elif report.can_apply and not metrics_delta.get("warnings") and shadow_g.get("moody_shadow_intent"):
            shadow_grounding_tag = "moody_shadow_intent"
    curve_g = metrics_delta.get("curve_grounding")
    curve_grounding_tag: str | None = None
    if isinstance(curve_g, dict):
        if curve_g.get("guard_triggered"):
            cg_issues = {str(x) for x in (curve_g.get("triggered_issues") or curve_g.get("issues") or ())}
            curve_grounding_tag = (
                str(curve_g["triggered_issues"][0])
                if curve_g.get("triggered_issues")
                else str(curve_g.get("status") or "flagged")
            )
            curve_repairs: list[str] = []
            if "non_monotonic" in cg_issues:
                curve_repairs.append("keep y non-decreasing across all points")
            if "washed_black" in cg_issues:
                curve_repairs.append(
                    "anchor rgb_curve[0] near [0.0, 0.0] (<= 0.08 unless a faded/matte film look was requested)"
                )
            if "crushed_shadows" in cg_issues:
                curve_repairs.append("raise shadow control points above 0.01 before x=0.08")
            if "steep_midtone_slope" in cg_issues:
                curve_repairs.append("soften midtone S-curve slope (<= 2.0 curve slope, <= 2.35 with contrast)")
            if curve_repairs:
                instruction += " Curve repair: " + "; ".join(curve_repairs) + "."
        elif report.can_apply and not metrics_delta.get("warnings") and curve_g.get("matte_film_intent"):
            curve_grounding_tag = "matte_film_intent"
            instruction += (
                " Note: the raised black endpoint aligns with the requested faded/matte film goal; "
                "do not flatten it back to 0.0 unless shadows look overly gray."
            )
    cb_g = metrics_delta.get("color_balance_grounding")
    color_balance_tag: str | None = None
    if isinstance(cb_g, dict):
        if cb_g.get("guard_triggered"):
            cb_issues = [str(x) for x in (cb_g.get("triggered_issues") or cb_g.get("issues") or ())]
            color_balance_tag = cb_issues[0] if cb_issues else str(cb_g.get("color_balance_kind") or "flagged")
            cb_repairs: list[str] = []
            if "wb_grading_conflict" in cb_issues:
                cb_repairs.append("align white balance gains and Color Grading midtones instead of pushing opposite tints")
            if any(k in cb_issues for k in ("skin_tone_shift", "roi_skin_tone_shift")):
                cb_repairs.append("lower midtone saturation or keep tinting confined to shadows/highlights to preserve skin tones")
            if any(k in cb_issues for k in ("neutral_gray_shift", "roi_neutral_gray_shift")):
                cb_repairs.append("reduce midtone cast or re-balance WB gains so neutral grays stay clean")
            if "midtone_cast" in cb_issues:
                if cb_g.get("cast_overshoot"):
                    cb_repairs.append("pull back WB gains from overshooting past neutral into the opposite cast")
                else:
                    cb_repairs.append("dial back Color Grading midtones saturation or tune balance/blend")
            if cb_repairs:
                instruction += " Color balance repair: " + "; ".join(cb_repairs) + "."
        elif report.can_apply and not metrics_delta.get("warnings"):
            if cb_g.get("creative_grade_intent") and cb_g.get("color_balance_changed"):
                color_balance_tag = "creative_grade_intent"
                instruction += (
                    " Note: the 3-way color grading aligns with the requested creative look without excessive neutral or skin shift."
                )
            elif cb_g.get("color_balance_kind") == "split_tone_clean" and cb_g.get("color_balance_changed"):
                color_balance_tag = "split_tone_clean"
    ms_g = metrics_delta.get("mask_stack_grounding")
    mask_stack_tag: str | None = None
    if isinstance(ms_g, dict):
        if ms_g.get("guard_triggered"):
            ms_issues = [str(x) for x in (ms_g.get("triggered_issues") or ms_g.get("issues") or ())]
            mask_stack_tag = ms_issues[0] if ms_issues else str(ms_g.get("mask_stack_kind") or "flagged")
            ms_repairs: list[str] = []
            if "stack_overfill" in ms_issues:
                if ms_g.get("overfill_direction") == "over_dark":
                    ms_repairs.append("separate overlapping darkening masks or ease negative exposure")
                else:
                    ms_repairs.append("merge redundant masks or reduce overlapping positive exposure/shadows")
            if "backdrop_halo_bleed" in ms_issues:
                if ms_g.get("backdrop_bleed_kind") == "low_luma_backdrop":
                    ms_repairs.append("raise luma_min to isolate the brighter subject from dark backdrop and enable edge_aware")
                else:
                    ms_repairs.append("tighten luma_max/luma_min and enable edge_aware to stop backdrop halo spill")
            if "isolation_guard_dropped" in ms_issues:
                ms_repairs.append("preserve baseline edge_aware and luma_min/luma_max range guards across high-contrast boundaries")
            if "feather_too_hard" in ms_issues:
                ms_repairs.append("increase feather (>= 0.45 radial / >= 0.20 brush / >= 0.02 luma_feather) or enable edge_aware")
            if ms_repairs:
                instruction += " Mask stack repair: " + "; ".join(ms_repairs) + "."
        elif report.can_apply and not metrics_delta.get("warnings"):
            if ms_g.get("masks_changed") and ms_g.get("mask_stack_kind") == "isolated_stack":
                mask_stack_tag = "isolated_stack"
                instruction += (
                    " Note: local mask stack isolates the subject cleanly with restrained overlap and no backdrop bleed."
                )
    if comparison and comparison.get("summary"):
        instruction = f"{comparison['summary']} {instruction}"
    out: dict[str, Any] = {"needs_repair": needs_repair, "reasons": reasons, "instruction": instruction}
    if report.can_apply and not metrics_delta.get("warnings") and metrics_delta.get("chromatic_ceiling_only"):
        out["clipping_grounding"] = "chromatic_ceiling_only"
    if shadow_grounding_tag is not None:
        out["shadow_grounding"] = shadow_grounding_tag
    if curve_grounding_tag is not None:
        out["curve_grounding"] = curve_grounding_tag
    if color_balance_tag is not None:
        out["color_balance_grounding"] = color_balance_tag
    if mask_stack_tag is not None:
        out["mask_stack_grounding"] = mask_stack_tag
    eff_score = score or report.score
    if eff_score is not None:
        out["score"] = eff_score.to_dict()
    if comparison is not None:
        out["comparison"] = dict(comparison)
    return out
