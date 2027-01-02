"""Coach agent plan schema, validation policy, trial scoring, ledger, and reflexion summary.

Depends only on stdlib, numpy (type annotations), coach_grounding, and
coach_mask_grounding thresholds. Never imports widgets, imaging, or runtime.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import math
import re
from typing import Any, Callable, Sequence
import unicodedata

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
NEAR_DUPLICATE_DISTANCE = 0.08
_BACKTRACK_SCORE_MARGIN = 2.0
_HARD_BLOCK_REASONS = frozenset({
    "policy",
    "render_error",
    "no_visible_change",
    "selected_region_direction",
    "selected_region_requested_direction",
    "selected_region_foreground_direction",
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


# Match complete instructions about named global controls, never free-form
# mentions of an effect (e.g. "avoid overexposure") or a model's own objective.
_GLOBAL_CONTROLS = {
    "exposure_ev": ("exposure", "曝光"), "contrast": ("contrast", "对比度"),
    "highlights": ("highlights", "高光"), "shadows": ("shadows", "阴影"),
    "whites": ("whites", "白色"), "blacks": ("blacks", "黑色"),
    "saturation": ("saturation", "饱和度"), "vibrance": ("vibrance", "自然饱和度"),
    "raw_options": ("white balance", "白平衡"),
}
_CONTROL_KEYS = {label: key for key, labels in _GLOBAL_CONTROLS.items() for label in labels}
_CONTROL_KEYS.update({"exposure_ev": "exposure_ev", "曝光量": "exposure_ev", "wb": "raw_options"})
_CONTROL_TERM = re.compile(
    r"(?:the )?(?:global |全局|整体)?\s*(" + "|".join(sorted(_CONTROL_KEYS, key=len, reverse=True)) + r")"
    r"(?: slider|滑杆)?"
)
_CONTROL_JOIN = re.compile(r"\s*(?:\band\b|\bor\b|、|和|以及|或(?:者)?|及)\s*")
_NEGATIVE = r"(?:(?:do not|don't|never) |(?:不要|别|禁止|不许|勿)\s*)"
_LIMIT_CLAUSES = (
    (0, re.compile(_NEGATIVE + r"(?:change |touch |adjust |edit |alter |modify |改动|更改|修改|改变|调整|调节|改|调|动|碰)(.+)")),
    (0, re.compile(r"(?:keep |leave |保持)(.+?)(?: unchanged| untouched| fixed| alone| as is| the same|不变)")),
    (0, re.compile(r"(?:lock |锁定)(.+)")),
    (0, re.compile(r"(.+?)(?:都)?(?:保持不变|不变|(?:不要|别)(?:改动|调整|动|改))")),
    (1, re.compile(_NEGATIVE + r"(?:increase |raise |lift |boost |brighten |提高|提升|提亮|增加|调高|抬高|加)(.+)")),
    (-1, re.compile(_NEGATIVE + r"(?:decrease |lower |reduce |darken |降低|减少|调低|压暗|压低|减)(.+)")),
)
_LIMIT_VERBS = {0: ("change", "改变"), 1: ("increase", "调高"), -1: ("lower", "调低")}


def _named_controls(names: str) -> list[str]:
    # Consume whole names before separators: 饱和度 itself contains 和.
    controls = []
    pos = 0
    while term := _CONTROL_TERM.match(names, pos):
        controls.append(_CONTROL_KEYS[term[1]])
        if term.end() == len(names):
            return controls
        join = _CONTROL_JOIN.match(names, term.end())
        if not join:
            break
        pos = join.end()
    return []  # A qualifier such as "too much" is not a lock.


def _edit_limits(text: str):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    for clause in re.split(r"[,;:.!?。\n]|\bbut\b|但是|但|然后", text):
        clause = re.sub(r"^(?:please |请你|请)", "", " ".join(clause.split())).strip()
        for direction, pattern in _LIMIT_CLAUSES:
            match = pattern.fullmatch(clause)
            if not match:
                continue
            # "调高光" locks highlights, whereas "调高曝光" only bars an
            # increase. Accept a verb only once its entire target list fits.
            keys = _named_controls(match[1].strip())
            if not keys:
                continue
            for key in keys:
                yield key, direction, not clause.isascii()
            break


def _edit_limit_notice(actions, baseline, goal, question) -> str:
    # A set target can be negative yet still raise the control. Compare the
    # resolved transaction with the exact request snapshot, including no-ops.
    targets = {name: value for action in actions
               for name, value in (action.changes or ((action.parameter, action.new_value),))}
    for text in (goal, question):
        for key, direction, zh in _edit_limits(text):
            if key not in targets or (direction and key == "raw_options"):
                continue
            if baseline is not None:
                current = getattr(baseline, key)
                if targets[key] == current or (direction and (targets[key] - current) * direction <= 0):
                    continue
            en_name, zh_name = _GLOBAL_CONTROLS[key]
            verb, zh_verb = _LIMIT_VERBS[direction]
            if zh:
                return f"你要求不要{zh_verb}{zh_name}，已拦截整组建议。"
            return f"Proposal blocked. You asked not to {verb} {en_name}."
    return ""


def action_policy(plan: AgentPlan, actions, goal="", question="", *, baseline=None) -> str:
    if not actions:
        return ""
    if plan.decision != "recommend":
        return "The workflow requested stopping, inspection or clarification. No edit is enabled."
    if not any(f.confidence != "low" for f in plan.findings):
        return "Evidence is uncertain. Inspect the photo or clarify the goal before proposing an edit."
    if not (goal.strip() or question.strip()) and all(f.category == "preference" for f in plan.findings):
        return "Choose an editing goal before applying a preference-only recommendation."
    return _edit_limit_notice(actions, baseline, goal, question)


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
class SelectedRegionForegroundConflict:
    """Typed conflict record when a selected ROI brightens overall while its dark foreground darkens."""
    box_before: float
    box_after: float
    box_delta: float
    fg_before: float
    fg_after: float
    fg_delta: float
    fg_fraction: float
    p50: float
    p85: float
    fg_split: float

    def to_dict(self) -> dict[str, float]:
        return {
            "box_before": round(float(self.box_before), 7),
            "box_after": round(float(self.box_after), 7),
            "box_delta": round(float(self.box_delta), 7),
            "fg_before": round(float(self.fg_before), 7),
            "fg_after": round(float(self.fg_after), 7),
            "fg_delta": round(float(self.fg_delta), 7),
            "fg_fraction": round(float(self.fg_fraction), 6),
            "p50": round(float(self.p50), 7),
            "p85": round(float(self.p85), 7),
            "fg_split": round(float(self.fg_split), 7),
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
    # Keep the original verification scope for local subset checks, without
    # retaining an entire CoachRequest and its two additional image buffers.
    roi: tuple[float, float, float, float] | None = None
    source_size: tuple[int, int] | None = None
    detail_inspected: bool = False
    corner_inspected: bool = False
    warnings: tuple[str, ...] = ()
    foreground_conflict: SelectedRegionForegroundConflict | None = None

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


def candidate_rank_key(candidate: TrialCandidate) -> tuple[int, float, int, float, int, int]:
    """Deterministic multi-factor ranking key (higher is better) for sandbox trial candidates."""
    sc = candidate.score
    total_penalties = round(
        float(sc.clipping_penalty)
        + float(sc.halo_penalty)
        + float(sc.curve_penalty)
        + float(sc.color_balance_penalty),
        2,
    )
    observed_checks = sum(1 for c in candidate.report.checks if c.verdict == "observed")
    return (
        1 if candidate.can_apply else 0,
        round(float(sc.total), 2),
        -int(sc.warnings_count),
        -total_penalties,
        observed_checks,
        int(candidate.trial_index),
    )


_SCALAR_DISTANCE_SPECS: dict[str, tuple[float, float]] = {
    "exposure_ev": (0.0, 2.0),
    "contrast": (0.0, 1.0),
    "highlights": (0.0, 1.0),
    "shadows": (0.0, 1.0),
    "whites": (0.0, 1.0),
    "blacks": (0.0, 1.0),
    "vibrance": (0.0, 1.0),
    "saturation": (1.0, 0.5),
}
_CURVE_SAMPLE_XS = (0.0, 0.25, 0.5, 0.75, 1.0)
_DEFAULT_CURVE = ((0.0, 0.0), (1.0, 1.0))


def _extract_action_targets(candidate: TrialCandidate) -> dict[str, Any] | None:
    actions = getattr(candidate, "actions", ()) or ()
    if not actions:
        return None
    targets: dict[str, Any] = {}
    for act in actions:
        changes = getattr(act, "changes", None)
        if changes:
            for key, val in changes:
                targets[str(key)] = val
        else:
            param = getattr(act, "parameter", None)
            if param:
                targets[str(param)] = getattr(act, "new_value", None)
    return targets or None


def _eval_curve_points(curve: Any) -> tuple[float, ...]:
    pts = getattr(curve, "points", curve) if curve is not None else _DEFAULT_CURVE
    if not isinstance(pts, (list, tuple)) or len(pts) < 2:
        return _CURVE_SAMPLE_XS
    pairs: list[tuple[float, float]] = []
    for pt in pts:
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            x, y = _finite_float(pt[0]), _finite_float(pt[1])
            if x is not None and y is not None:
                pairs.append((x, y))
    if len(pairs) < 2:
        return _CURVE_SAMPLE_XS
    pairs.sort(key=lambda p: p[0])
    out: list[float] = []
    for sx in _CURVE_SAMPLE_XS:
        if sx <= pairs[0][0]:
            out.append(pairs[0][1])
        elif sx >= pairs[-1][0]:
            out.append(pairs[-1][1])
        else:
            for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
                if x0 <= sx <= x1:
                    if x1 == x0:
                        out.append(y1)
                    else:
                        t = (sx - x0) / (x1 - x0)
                        out.append(y0 + t * (y1 - y0))
                    break
    return tuple(out)


def _circular_hue_diff(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _mask_sort_key(mask: Any) -> tuple:
    kind = type(mask).__name__
    start = tuple(float(v) for v in (getattr(mask, "start", (0.0, 0.0)) or (0.0, 0.0)))
    end = tuple(float(v) for v in (getattr(mask, "end", (0.0, 0.0)) or (0.0, 0.0)))
    return (
        kind,
        bool(getattr(mask, "inverted", False)),
        bool(getattr(mask, "enabled", True)),
        start,
        end,
        float(getattr(mask, "exposure_ev", 0.0) or 0.0),
        float(getattr(mask, "highlights", 0.0) or 0.0),
        float(getattr(mask, "shadows", 0.0) or 0.0),
        float(getattr(mask, "warmth", 0.0) or 0.0),
        float(getattr(mask, "feather", 0.0) or 0.0),
        float(getattr(mask, "luma_min", 0.0) or 0.0),
        float(getattr(mask, "luma_max", 1.0) or 1.0),
        float(getattr(mask, "angle", 0.0) or 0.0),
        float(getattr(mask, "luma_feather", 0.15) if getattr(mask, "luma_feather", None) is not None else 0.15),
        bool(getattr(mask, "edge_aware", False)),
    )


def candidate_edit_distance(first: TrialCandidate, second: TrialCandidate) -> float | None:
    """Compute a normalized, deterministic edit distance between two candidates' resolved targets.

    Returns ``None`` when either candidate has no resolved actions (e.g., synthetic tests).
    """
    t1 = _extract_action_targets(first)
    t2 = _extract_action_targets(second)
    if t1 is None or t2 is None:
        return None
    deltas: list[float] = []
    keys = set(t1) | set(t2)
    for key in keys:
        v1 = t1.get(key)
        v2 = t2.get(key)
        if key in _SCALAR_DISTANCE_SPECS:
            default, scale = _SCALAR_DISTANCE_SPECS[key]
            f1 = _finite_float(v1)
            f2 = _finite_float(v2)
            a = default if f1 is None else f1
            b = default if f2 is None else f2
            deltas.append(abs(a - b) / scale)
        elif key == "rgb_curve":
            y1 = _eval_curve_points(v1)
            y2 = _eval_curve_points(v2)
            deltas.append((sum(abs(a - b) for a, b in zip(y1, y2)) / len(_CURVE_SAMPLE_XS)) / 0.25)
        elif key == "color_mixer":
            b1 = getattr(v1, "bands", None) if v1 is not None else None
            b2 = getattr(v2, "bands", None) if v2 is not None else None
            default_band = (0.0, 0.0, 0.0)
            n = max(len(b1 or ()), len(b2 or ()), 8)
            sq = 0.0
            for i in range(n):
                c1 = b1[i] if (b1 is not None and i < len(b1)) else default_band
                c2 = b2[i] if (b2 is not None and i < len(b2)) else default_band
                dh = _circular_hue_diff(float(c1[0]), float(c2[0])) / 30.0
                # ColorMixer S/L use [-100, 100] percentage points; 50 matches 0.5 normalized.
                ds = abs(float(c1[1]) - float(c2[1])) / 50.0
                dl = abs(float(c1[2]) - float(c2[2])) / 50.0
                sq += dh * dh + ds * ds + dl * dl
            deltas.append(math.sqrt(sq / max(1, n)))
        elif key == "color_grading":
            for wheel in ("shadows", "midtones", "highlights"):
                w1 = getattr(v1, wheel, None) if v1 is not None else None
                w2 = getattr(v2, wheel, None) if v2 is not None else None
                h1, s1, l1 = (
                    (float(getattr(w1, "hue", 0.0)), float(getattr(w1, "saturation", 0.0)), float(getattr(w1, "luminance", 0.0)))
                    if w1 is not None else (0.0, 0.0, 0.0)
                )
                h2, s2, l2 = (
                    (float(getattr(w2, "hue", 0.0)), float(getattr(w2, "saturation", 0.0)), float(getattr(w2, "luminance", 0.0)))
                    if w2 is not None else (0.0, 0.0, 0.0)
                )
                # Zero saturation renders no hue; positive pairs keep max(s1, s2).
                hue_weight = max(s1, s2) if s1 > 0.0 and s2 > 0.0 else 0.0
                deltas.append((_circular_hue_diff(h1, h2) * hue_weight) / 60.0)
                deltas.append(abs(s1 - s2) / 0.5)
                deltas.append(abs(l1 - l2) / 0.5)
            bl1 = float(getattr(v1, "blend", 0.5)) if v1 is not None else 0.5
            bl2 = float(getattr(v2, "blend", 0.5)) if v2 is not None else 0.5
            ba1 = float(getattr(v1, "balance", 0.0)) if v1 is not None else 0.0
            ba2 = float(getattr(v2, "balance", 0.0)) if v2 is not None else 0.0
            deltas.append(abs(bl1 - bl2))
            deltas.append(abs(ba1 - ba2))
        elif key == "local_gradients":
            m1 = sorted(tuple(v1 or ()), key=_mask_sort_key)
            m2 = sorted(tuple(v2 or ()), key=_mask_sort_key)
            if len(m1) != len(m2):
                deltas.append(0.45 * abs(len(m1) - len(m2)))
            for a, b in zip(m1, m2):
                if type(a).__name__ != type(b).__name__ or bool(getattr(a, "inverted", False)) != bool(getattr(b, "inverted", False)):
                    deltas.append(0.35)
                if bool(getattr(a, "enabled", True)) != bool(getattr(b, "enabled", True)):
                    deltas.append(0.35)
                sa, sb = getattr(a, "start", (0.0, 0.0)), getattr(b, "start", (0.0, 0.0))
                ea, eb = getattr(a, "end", (0.0, 0.0)), getattr(b, "end", (0.0, 0.0))
                deltas.append(math.hypot(float(sa[0]) - float(sb[0]), float(sa[1]) - float(sb[1])))
                deltas.append(math.hypot(float(ea[0]) - float(eb[0]), float(ea[1]) - float(eb[1])))
                deltas.append(abs(float(getattr(a, "exposure_ev", 0.0)) - float(getattr(b, "exposure_ev", 0.0))) / 1.5)
                for attr, sc in (("highlights", 1.0), ("shadows", 1.0), ("warmth", 1.0), ("feather", 2.0), ("luma_min", 1.0), ("luma_max", 1.0)):
                    deltas.append(abs(float(getattr(a, attr, 0.0)) - float(getattr(b, attr, 0.0))) / sc)
                deltas.append(abs(float(getattr(a, "angle", 0.0) or 0.0) - float(getattr(b, "angle", 0.0) or 0.0)) / 90.0)
                lfa = float(getattr(a, "luma_feather", 0.15) if getattr(a, "luma_feather", None) is not None else 0.15)
                lfb = float(getattr(b, "luma_feather", 0.15) if getattr(b, "luma_feather", None) is not None else 0.15)
                deltas.append(abs(lfa - lfb))
                if bool(getattr(a, "edge_aware", False)) != bool(getattr(b, "edge_aware", False)):
                    deltas.append(0.30)
                if hasattr(a, "strokes") or hasattr(b, "strokes"):
                    if getattr(a, "strokes", ()) != getattr(b, "strokes", ()):
                        deltas.append(0.35)
        elif key == "raw_options":
            mode1 = getattr(v1, "wb_mode", "camera") if v1 is not None else "camera"
            mode2 = getattr(v2, "wb_mode", "camera") if v2 is not None else "camera"
            if mode1 != mode2:
                deltas.append(0.35)
            g1 = getattr(v1, "wb_gains", (1.0, 1.0, 1.0)) if v1 is not None else (1.0, 1.0, 1.0)
            g2 = getattr(v2, "wb_gains", (1.0, 1.0, 1.0)) if v2 is not None else (1.0, 1.0, 1.0)
            deltas.append(sum(abs(float(a) - float(b)) for a, b in zip(g1, g2)) / 0.4)
        elif key == "lens_corrections":
            for attr, sc in (("distortion", 50.0), ("vignetting_ev", 2.0), ("ca_red", 5.0), ("ca_blue", 5.0)):
                a = float(getattr(v1, attr, 0.0)) if v1 is not None else 0.0
                b = float(getattr(v2, attr, 0.0)) if v2 is not None else 0.0
                deltas.append(abs(a - b) / sc)
        elif key == "detail":
            for attr, sc in (("sharpening", 100.0), ("luminance_nr", 100.0), ("chroma_nr", 100.0)):
                a = float(getattr(v1, attr, 0.0)) if v1 is not None else 0.0
                b = float(getattr(v2, attr, 0.0)) if v2 is not None else 0.0
                deltas.append(abs(a - b) / sc)
            # Masking only changes pixels while sharpening is active.
            sharp1 = float(getattr(v1, "sharpening", 0.0)) if v1 is not None else 0.0
            sharp2 = float(getattr(v2, "sharpening", 0.0)) if v2 is not None else 0.0
            if max(sharp1, sharp2) > 0.0:
                mask1 = float(getattr(v1, "masking", 0.0)) if v1 is not None else 0.0
                mask2 = float(getattr(v2, "masking", 0.0)) if v2 is not None else 0.0
                deltas.append(abs(mask1 - mask2) / 100.0)
        elif key == "composition":
            ang1 = float(getattr(v1, "angle", 0.0)) if v1 is not None else 0.0
            ang2 = float(getattr(v2, "angle", 0.0)) if v2 is not None else 0.0
            deltas.append(abs(ang1 - ang2) / 15.0)
            c1 = getattr(v1, "crop", (0.0, 0.0, 1.0, 1.0)) if v1 is not None else (0.0, 0.0, 1.0, 1.0)
            c2 = getattr(v2, "crop", (0.0, 0.0, 1.0, 1.0)) if v2 is not None else (0.0, 0.0, 1.0, 1.0)
            deltas.append(sum(abs(float(a) - float(b)) for a, b in zip(c1, c2)))
        elif key in ("base_rendering", "spots"):
            if v1 != v2:
                deltas.append(0.35)
        else:
            if v1 != v2:
                deltas.append(0.35)
    if not deltas:
        return 0.0
    return round(min(10.0, math.hypot(*deltas)), 4)


def find_near_duplicate(
    candidate: TrialCandidate,
    pool: Sequence[TrialCandidate],
    *,
    threshold: float = NEAR_DUPLICATE_DISTANCE,
) -> tuple[int | None, float | None]:
    """Return ``(closest_trial_index, min_distance)`` if a pool candidate is within ``threshold``."""
    best_match: tuple[float, tuple[int, float, int, float, int, int], int] | None = None
    min_dist: float | None = None
    for other in pool:
        if other.trial_index == candidate.trial_index:
            continue
        dist = candidate_edit_distance(candidate, other)
        if dist is None:
            continue
        if min_dist is None or dist < min_dist:
            min_dist = dist
        rank_other = candidate_rank_key(other)
        if best_match is None or dist < best_match[0] or (dist == best_match[0] and rank_other > best_match[1]):
            best_match = (dist, rank_other, int(other.trial_index))
    if best_match is not None and best_match[0] < threshold:
        return best_match[2], best_match[0]
    return None, min_dist


def rank_diverse_candidates(
    candidates: Sequence[TrialCandidate],
    *,
    limit: int | None = None,
    min_distance: float = NEAR_DUPLICATE_DISTANCE,
) -> tuple[TrialCandidate, ...]:
    """Order candidates with valid best first, promoting distinct alternatives ahead of near-duplicates."""
    valid = sorted((c for c in candidates if c.can_apply), key=candidate_rank_key, reverse=True)
    blocked = sorted((c for c in candidates if not c.can_apply), key=candidate_rank_key, reverse=True)
    promoted: list[TrialCandidate] = []
    deferred: list[TrialCandidate] = []
    for cand in valid:
        if not promoted:
            promoted.append(cand)
            continue
        is_distinct = True
        for kept in promoted:
            dist = candidate_edit_distance(cand, kept)
            if dist is not None and dist < min_distance:
                is_distinct = False
                break
        if is_distinct:
            promoted.append(cand)
        else:
            deferred.append(cand)
    ordered = (*promoted, *deferred, *blocked)
    return ordered[:limit] if limit is not None else ordered


def select_diversity_eviction_index(
    candidates: Sequence[TrialCandidate],
    *,
    protected_trial_indices: set[int] | frozenset[int] = frozenset(),
    protected_report_ids: set[int] | frozenset[int] = frozenset(),
    min_distance: float = NEAR_DUPLICATE_DISTANCE,
) -> int | None:
    """Choose which unprotected candidate to evict: blocked first, then redundant near-duplicates, then lowest valid."""
    victims: list[tuple[int, int, tuple[int, float, int, float, int, int], int]] = []
    for idx, cand in enumerate(candidates):
        if cand.trial_index in protected_trial_indices or id(cand.report) in protected_report_ids:
            continue
        redundant = False
        if cand.can_apply:
            c_rank = candidate_rank_key(cand)
            higher = [
                other for other in candidates
                if other.trial_index != cand.trial_index and other.can_apply and candidate_rank_key(other) > c_rank
            ]
            dup_of, _ = find_near_duplicate(cand, higher, threshold=min_distance)
            redundant = dup_of is not None
        victims.append((
            1 if cand.can_apply else 0,
            0 if redundant else 1,
            candidate_rank_key(cand),
            idx,
        ))
    if not victims:
        return None
    victims.sort()
    return victims[0][3]


def compare_trial_candidates(
    current: TrialCandidate,
    previous: TrialCandidate | None,
    best: TrialCandidate | None,
    *,
    earlier_candidates: Sequence[TrialCandidate] = (),
) -> dict[str, Any]:
    """Emit structured comparative reflexion between Trial #k, Trial #k-1, and the best valid trial."""
    edit_distance = candidate_edit_distance(current, previous) if previous is not None else None
    dup_pool = (
        [c for c in earlier_candidates if c.can_apply]
        if earlier_candidates
        else [c for c in (previous, best) if c is not None and c.can_apply]
    )
    near_dup_of, _ = find_near_duplicate(current, dup_pool) if current.can_apply else (None, None)
    if previous is None:
        is_best = best is not None and best.trial_index == current.trial_index
        should_backtrack = bool(best is not None and best.can_apply and not current.can_apply)
        summary = (
            f"Trial #{current.trial_index} initial score {current.score.total:.1f}/100 "
            f"({'valid' if current.can_apply else 'blocked'})."
        )
        if current.can_apply and near_dup_of is not None:
            summary += f" Nearly identical to Trial #{near_dup_of}."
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
            "edit_distance_from_previous": edit_distance,
            "near_duplicate_of": near_dup_of,
            "trend": "initial",
            "best_trial_index": int(best.trial_index) if best is not None else None,
            "best_score": float(best.score.total) if best is not None else None,
            "is_best": bool(is_best),
            "should_backtrack": should_backtrack,
            "summary": summary,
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
    if current.can_apply and near_dup_of is not None and score_delta <= 0.5:
        summary += f" Nearly identical to Trial #{near_dup_of}."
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
        "edit_distance_from_previous": edit_distance,
        "near_duplicate_of": near_dup_of,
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
        earlier = tuple(self._candidates)
        self._candidates.append(stored)
        if stored.can_apply:
            # Multi-factor rank breaks score ties toward fewer warnings/penalties,
            # more observed checks, and then the newer valid trial.
            if self._best is None or candidate_rank_key(stored) >= candidate_rank_key(self._best):
                self._best = stored
        while len(self._candidates) > self.max_candidates:
            evict_idx = self._select_eviction_index()
            if evict_idx is None:
                break
            self._candidates.pop(evict_idx)
        return compare_trial_candidates(stored, prev, self._best, earlier_candidates=earlier)

    def _select_eviction_index(self) -> int | None:
        if not self._candidates:
            return None
        protected = {self._candidates[-1].trial_index}
        if self._best is not None:
            protected.add(self._best.trial_index)
        return select_diversity_eviction_index(self._candidates, protected_trial_indices=protected)

    def ranked_candidates(self, *, limit: int | None = None) -> tuple[TrialCandidate, ...]:
        return rank_diverse_candidates(self._candidates, limit=limit)

    def diversity_summary(self) -> dict[str, Any]:
        ranked = self.ranked_candidates()
        valid = [c for c in ranked if c.can_apply]
        kept: list[TrialCandidate] = []
        near_dup_count = 0
        for cand in valid:
            dup_of, _ = find_near_duplicate(cand, kept)
            if dup_of is not None:
                near_dup_count += 1
            else:
                kept.append(cand)
        return {
            "total": len(self._candidates),
            "valid": len(valid),
            "distinct_valid": len(kept),
            "near_duplicate_valid": near_dup_count,
            "best_trial_index": int(self._best.trial_index) if self._best is not None else None,
            "ranked_trial_indices": [int(c.trial_index) for c in ranked],
        }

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
        ranked = self.ranked_candidates()
        rank_by_trial = {c.trial_index: pos for pos, c in enumerate(ranked, start=1)}
        out: list[dict[str, Any]] = []
        for cand in self._candidates:
            item = cand.summary_dict()
            item["rank"] = rank_by_trial[cand.trial_index]
            if cand.can_apply:
                c_rank = candidate_rank_key(cand)
                higher = [
                    other for other in self._candidates
                    if other.trial_index != cand.trial_index and other.can_apply and candidate_rank_key(other) > c_rank
                ]
                dup_of, _ = find_near_duplicate(cand, higher)
                if dup_of is not None:
                    item["near_duplicate_of"] = int(dup_of)
            out.append(item)
        return out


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
    if "policy" in metrics_delta.get("failed_checks", ()):
        instruction = (
            "No trial was rendered. " + " ".join(metrics_delta.get("warnings", ())) +
            " Respect the user's limits in a new propose_and_preview_trial or stop and ask for clarification."
        )
    elif "selected_region_foreground_direction" in metrics_delta.get("failed_checks", ()):
        fc = metrics_delta.get("selected_region_foreground_conflict") or {}
        instruction = (
            f"The selected region brightened overall ({fc.get('box_delta', 0.0):+.4f}), "
            f"while its dark foreground darkened ({fc.get('fg_delta', 0.0):+.4f}). "
            "Inspect the preview for subject darkening, adjust or remove the conflicting local mask "
            "in a new propose_and_preview_trial, or stop for manual review."
        )
    elif "selected_region_direction" in metrics_delta.get("failed_checks", ()):
        instruction = (
            "The selected region moved against the grid check. Inspect the exact box, keep the intended "
            "direction and repair local lighting in propose_and_preview_trial or stop for review."
        )
    elif "selected_region_requested_direction" in metrics_delta.get("failed_checks", ()):
        rd = metrics_delta.get("requested_roi_direction") or {}
        req_dir = "brighten" if rd.get("direction") == "increase" else "darken"
        instruction = (
            f"The selected region moved opposite to the user's request to {req_dir} it "
            f"({rd.get('before', 0.0):.4f} -> {rd.get('after', 0.0):.4f}). "
            "Adjust exposure or local lighting in propose_and_preview_trial so the selected region "
            f"{req_dir}s, or stop for review."
        )
    elif not report.can_apply:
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
    near_dup = comparison.get("near_duplicate_of") if isinstance(comparison, dict) else None
    if near_dup is not None and report.can_apply and not needs_repair:
        cur_idx = comparison.get("current_trial_index")
        instruction += (
            f" Note: Trial #{cur_idx} is very similar to Trial #{near_dup}; "
            "if exploring an alternative, try a genuinely distinct direction rather than minor tweaks."
        )
    out: dict[str, Any] = {"needs_repair": needs_repair, "reasons": reasons, "instruction": instruction}
    if near_dup is not None and report.can_apply and not needs_repair:
        out["near_duplicate_of"] = int(near_dup)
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
