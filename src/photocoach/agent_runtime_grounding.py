"""Grounding run state tracker for PhotoCoach AgentRuntime.

Owns canonical grounding enum validation (via coach_agent), baseline evidence
extraction, per-trial grounding counters, and finalized diagnostics dicts
without importing telemetry, UI, PySide6, histogram, or agent_runtime modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

from .coach_agent import (
    BACKDROP_BLEED_KINDS,
    COLOR_BALANCE_KINDS,
    COLOR_CAST_DIRECTIONS,
    CURVE_STATUS_KINDS,
    HIGHLIGHT_CLIP_KINDS,
    MASK_STACK_KINDS,
    SHADOW_CHROMATIC_TONES,
    SHADOW_CRUSH_KINDS,
    TrialCandidate,
    analyze_rgb_curve,
)
from .state import IDENTITY_CURVE, EditValues


_CLIP_KINDS = frozenset(HIGHLIGHT_CLIP_KINDS)
_SHADOW_CRUSH_KINDS = frozenset(SHADOW_CRUSH_KINDS)
_SHADOW_CHROMATIC_TONES = frozenset(SHADOW_CHROMATIC_TONES)
_CURVE_STATUS_KINDS = frozenset(CURVE_STATUS_KINDS)
_COLOR_BALANCE_KINDS = frozenset(COLOR_BALANCE_KINDS)
_COLOR_CAST_DIRECTIONS = frozenset(COLOR_CAST_DIRECTIONS)
_MASK_STACK_KINDS = frozenset(MASK_STACK_KINDS)
_BACKDROP_BLEED_KINDS = frozenset(BACKDROP_BLEED_KINDS)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def _g_float(value: Any, default: float) -> float:
    num = _finite_float(value)
    return num if num is not None else default


def _trial_number(value: Any) -> float | None:
    """Deltas are computed numbers. Only imported baselines accept numeric strings."""
    return _finite_float(value) if isinstance(value, (int, float)) else None


def _g_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _norm_enum(value: Any, allowed: frozenset[str], default: str) -> str:
    return value if isinstance(value, str) and value in allowed else default


def _opt_enum(value: Any, allowed: frozenset[str]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def _opt_finite_clamp(value: Any, *, lo: float, hi: float, digits: int) -> float | None:
    num = _trial_number(value)
    return round(max(lo, min(hi, num)), digits) if num is not None else None


def _histogram_baseline(prefix: str, value: Any) -> dict[str, Any]:
    """Normalize the same eight fields for the full image and the optional ROI."""
    obs = _as_dict(value)

    def percent(key: str) -> float:
        return round(max(0.0, min(100.0, _g_float(obs.get(key), 0.0))), 2)

    fields = {
        "clip_kind": _norm_enum(obs.get("highlight_clip_kind"), _CLIP_KINDS, "none"),
        "white_pct": percent("white_percent"),
        "all_white_pct": percent("all_white_percent"),
        "shadow_kind": _norm_enum(obs.get("shadow_crush_kind"), _SHADOW_CRUSH_KINDS, "none"),
        "shadow_tone": _norm_enum(obs.get("shadow_chromatic_tone"), _SHADOW_CHROMATIC_TONES, "neutral"),
        "black_pct": percent("black_percent"),
        "any_black_pct": percent("any_channel_black_percent"),
        "all_near_black_pct": percent("all_near_black_percent"),
    }
    missing = prefix == "roi" and not isinstance(value, dict)
    return {f"{prefix}_{key}": None if missing else item for key, item in fields.items()}


def _peak_signed_ev(pos_raw: Any, neg_raw: Any) -> float:
    pos_v = _g_float(pos_raw, 0.0)
    neg_v = _g_float(neg_raw, 0.0)
    return round(max(-12.0, min(12.0, neg_v if abs(neg_v) > abs(pos_v) else pos_v)), 2)


@dataclass
class GroundingRunTracker:
    """Tracks baseline, per-trial, and finalized diagnostics across all 5 grounding blocks."""

    whole_clip_kind: str
    whole_white_pct: float
    whole_all_white_pct: float
    whole_shadow_kind: str
    whole_shadow_tone: str
    whole_black_pct: float
    whole_any_black_pct: float
    whole_all_near_black_pct: float
    roi_clip_kind: str | None
    roi_white_pct: float | None
    roi_all_white_pct: float | None
    roi_shadow_kind: str | None
    roi_shadow_tone: str | None
    roi_black_pct: float | None
    roi_any_black_pct: float | None
    roi_all_near_black_pct: float | None
    baseline_curve_status: str
    baseline_black_y: float
    baseline_mid_slope: float
    whole_balance_kind: str
    whole_dominant_cast: str
    whole_midtone_chroma: float
    whole_neutral_chroma: float
    roi_balance_kind: str | None
    roi_dominant_cast: str | None
    baseline_stack_kind: str
    baseline_active_masks: int
    baseline_isolated_masks: int
    baseline_overlap_pct: float
    baseline_peak_ev: float

    chromatic_only_trials: int = 0
    neutral_blowout_trials: int = 0
    roi_blowout_trials: int = 0
    chromatic_shadow_only_trials: int = 0
    blocked_black_trials: int = 0
    near_black_crush_trials: int = 0
    roi_shadow_crush_trials: int = 0
    moody_intent_trials: int = 0
    curve_trials: int = 0
    curve_guard_triggered_trials: int = 0
    non_monotonic_trials: int = 0
    washed_black_trials: int = 0
    crushed_shadow_trials: int = 0
    steep_midtone_trials: int = 0
    matte_intent_trials: int = 0
    neutral_shift_trials: int = 0
    midtone_cast_trials: int = 0
    skin_shift_trials: int = 0
    wb_conflict_trials: int = 0
    roi_balance_shift_trials: int = 0
    creative_grade_trials: int = 0
    mask_trials: int = 0
    stack_overfill_trials: int = 0
    backdrop_bleed_trials: int = 0
    isolation_dropped_trials: int = 0
    feather_hard_trials: int = 0
    isolated_stack_trials: int = 0

    @classmethod
    def from_evidence(cls, app_ev: dict[str, Any]) -> GroundingRunTracker:
        """Initialize baseline grounding snapshots from application_evidence."""
        curve_obs = _as_dict(app_ev.get("curve_diagnostics"))
        baseline_curve_status = _norm_enum(curve_obs.get("status"), _CURVE_STATUS_KINDS, "identity")
        baseline_black_y = round(max(0.0, min(1.0, _g_float(curve_obs.get("black_point_y"), 0.0))), 4)
        baseline_mid_slope = round(max(-10_000.0, min(10_000.0, _g_float(curve_obs.get("midtone_max_slope"), 1.0))), 4)

        cb_obs = _as_dict(app_ev.get("color_balance"))
        roi_cb_obs = app_ev.get("roi_color_balance")
        whole_balance_kind = _norm_enum(cb_obs.get("color_balance_kind"), _COLOR_BALANCE_KINDS, "neutral")
        whole_dominant_cast = _norm_enum(cb_obs.get("dominant_cast"), _COLOR_CAST_DIRECTIONS, "neutral")
        cb_zones_obs = _as_dict(cb_obs.get("zones"))
        cb_mid_obs = _as_dict(cb_zones_obs.get("midtones"))
        cb_ng_obs = _as_dict(cb_obs.get("neutral_gray"))
        whole_midtone_chroma = round(max(0.0, min(300.0, _g_float(cb_mid_obs.get("chroma"), 0.0))), 2)
        whole_neutral_chroma = round(max(0.0, min(300.0, _g_float(cb_ng_obs.get("chroma"), 0.0))), 2)
        roi_balance_kind: str | None = None
        roi_dominant_cast: str | None = None
        if isinstance(roi_cb_obs, dict):
            roi_balance_kind = _norm_enum(roi_cb_obs.get("color_balance_kind"), _COLOR_BALANCE_KINDS, "neutral")
            roi_dominant_cast = _norm_enum(roi_cb_obs.get("dominant_cast"), _COLOR_CAST_DIRECTIONS, "neutral")

        ms_obs = _as_dict(app_ev.get("mask_stack"))
        baseline_stack_kind = _norm_enum(ms_obs.get("mask_stack_kind"), _MASK_STACK_KINDS, "none")
        baseline_active_masks = max(0, min(4, _g_int(ms_obs.get("active_mask_count"), 0)))
        baseline_isolated_masks = max(0, min(4, _g_int(ms_obs.get("isolated_mask_count"), 0)))
        baseline_overlap_pct = round(max(0.0, min(100.0, _g_float(ms_obs.get("overlap_fraction"), 0.0) * 100.0)), 2)
        baseline_peak_ev = _peak_signed_ev(ms_obs.get("peak_positive_ev"), ms_obs.get("peak_negative_ev"))

        return cls(
            **_histogram_baseline("whole", app_ev.get("histogram_clipping")),
            **_histogram_baseline("roi", app_ev.get("roi_histogram_clipping")),
            baseline_curve_status=baseline_curve_status,
            baseline_black_y=baseline_black_y,
            baseline_mid_slope=baseline_mid_slope,
            whole_balance_kind=whole_balance_kind,
            whole_dominant_cast=whole_dominant_cast,
            whole_midtone_chroma=whole_midtone_chroma,
            whole_neutral_chroma=whole_neutral_chroma,
            roi_balance_kind=roi_balance_kind,
            roi_dominant_cast=roi_dominant_cast,
            baseline_stack_kind=baseline_stack_kind,
            baseline_active_masks=baseline_active_masks,
            baseline_isolated_masks=baseline_isolated_masks,
            baseline_overlap_pct=baseline_overlap_pct,
            baseline_peak_ev=baseline_peak_ev,
        )

    def populate_observe_detail(self, obs_detail: dict[str, Any]) -> None:
        """Write baseline grounding fields into the observe span detail dict."""
        obs_detail["highlight_clip_kind"] = self.whole_clip_kind
        obs_detail["white_percent"] = self.whole_white_pct
        obs_detail["all_white_percent"] = self.whole_all_white_pct
        obs_detail["shadow_crush_kind"] = self.whole_shadow_kind
        obs_detail["shadow_chromatic_tone"] = self.whole_shadow_tone
        obs_detail["black_percent"] = self.whole_black_pct
        obs_detail["all_near_black_percent"] = self.whole_all_near_black_pct
        if self.baseline_curve_status != "identity":
            obs_detail["curve_status"] = self.baseline_curve_status
            obs_detail["curve_black_point_y"] = self.baseline_black_y
            obs_detail["curve_midtone_max_slope"] = self.baseline_mid_slope
        if self.roi_clip_kind is not None:
            obs_detail["roi_highlight_clip_kind"] = self.roi_clip_kind
            obs_detail["roi_all_white_percent"] = self.roi_all_white_pct
        if self.roi_shadow_kind is not None:
            obs_detail["roi_shadow_crush_kind"] = self.roi_shadow_kind
            obs_detail["roi_shadow_chromatic_tone"] = self.roi_shadow_tone
            obs_detail["roi_all_near_black_percent"] = self.roi_all_near_black_pct
        if self.whole_balance_kind != "neutral" or self.whole_dominant_cast != "neutral":
            obs_detail["color_balance_kind"] = self.whole_balance_kind
            obs_detail["dominant_cast"] = self.whole_dominant_cast
            obs_detail["midtone_chroma"] = self.whole_midtone_chroma
            obs_detail["neutral_chroma"] = self.whole_neutral_chroma
        if self.roi_balance_kind is not None:
            obs_detail["roi_balance_kind"] = self.roi_balance_kind
            obs_detail["roi_dominant_cast"] = self.roi_dominant_cast
        if self.baseline_active_masks > 0 or self.baseline_stack_kind != "none":
            obs_detail["mask_stack_kind"] = self.baseline_stack_kind
            obs_detail["active_mask_count"] = self.baseline_active_masks
            obs_detail["isolated_mask_count"] = self.baseline_isolated_masks
            obs_detail["mask_overlap_percent"] = self.baseline_overlap_pct
            obs_detail["mask_peak_ev"] = self.baseline_peak_ev

    def record_trial(self, m_delta: dict[str, Any], ref_detail: dict[str, Any]) -> None:
        """Update per-trial grounding counters and reflect span details from metrics_delta."""
        if m_delta.get("chromatic_ceiling_only") is True:
            self.chromatic_only_trials += 1
        all_d = _trial_number(m_delta.get("all_channels_ceiling_delta"))
        if all_d is not None and all_d > 0.01:
            self.neutral_blowout_trials += 1
        roi_d = _trial_number(_as_dict(m_delta.get("roi_clipping")).get("all_channels_ceiling_delta"))
        if roi_d is not None and roi_d > 0.02:
            self.roi_blowout_trials += 1
        hk = _opt_enum(m_delta.get("highlight_clip_kind"), _CLIP_KINDS)
        if hk is not None:
            ref_detail["highlight_clip_kind"] = hk
        if "chromatic_ceiling_only" in m_delta:
            ref_detail["chromatic_ceiling_only"] = bool(m_delta["chromatic_ceiling_only"])
        if all_d is not None:
            ref_detail["all_channels_ceiling_delta"] = round(all_d, 5)

        sh_doc = m_delta.get("shadow_grounding")
        sh_guard = bool(sh_doc.get("guard_triggered")) if isinstance(sh_doc, dict) else False
        if m_delta.get("chromatic_shadow_only") is True and not sh_guard:
            self.chromatic_shadow_only_trials += 1
        all_fd = _trial_number(m_delta.get("all_channels_floor_delta"))
        near_fd = _trial_number(m_delta.get("all_channels_near_floor_delta"))
        has_shadow_activity = (
            m_delta.get("shadow_crush_kind") not in (None, "none")
            or m_delta.get("chromatic_shadow_only") is True
            or (all_fd is not None and all_fd > 0.0)
            or (near_fd is not None and near_fd > 0.0)
        )
        if m_delta.get("moody_shadow_intent") is True and not sh_guard and has_shadow_activity:
            self.moody_intent_trials += 1
        if isinstance(sh_doc, dict) and sh_guard:
            sh_issues = tuple(sh_doc.get("triggered_issues") or ())
            if "blocked_blacks" in sh_issues or "roi_blocked_blacks" in sh_issues:
                self.blocked_black_trials += 1
            if "near_black_crush" in sh_issues or "roi_near_black_crush" in sh_issues:
                self.near_black_crush_trials += 1
        roi_sh_d = m_delta.get("roi_shadow_crush")
        if isinstance(roi_sh_d, dict):
            r_all_f = _trial_number(roi_sh_d.get("all_channels_floor_delta"))
            r_near_f = _trial_number(roi_sh_d.get("all_channels_near_floor_delta"))
            r_moody = bool(m_delta.get("moody_shadow_intent"))
            r_all_lim = 0.06 if r_moody else 0.02
            r_near_lim = 0.12 if r_moody else 0.06
            r_all_hit = r_all_f is not None and r_all_f > r_all_lim
            r_near_hit = r_near_f is not None and r_near_f > r_near_lim
            if r_all_hit or r_near_hit:
                self.roi_shadow_crush_trials += 1
            r_after_kind = _opt_enum(roi_sh_d.get("after_kind"), _SHADOW_CRUSH_KINDS)
            if r_after_kind is not None:
                ref_detail["roi_shadow_crush_kind"] = r_after_kind
            r_after_tone = _opt_enum(roi_sh_d.get("after_chromatic_tone"), _SHADOW_CHROMATIC_TONES)
            if r_after_tone is not None:
                ref_detail["roi_shadow_chromatic_tone"] = r_after_tone
            r_after_nb = _opt_finite_clamp(roi_sh_d.get("after_all_near_black_percent"), lo=0.0, hi=100.0, digits=2)
            if r_after_nb is not None:
                ref_detail["roi_all_near_black_percent"] = r_after_nb
        sk = _opt_enum(m_delta.get("shadow_crush_kind"), _SHADOW_CRUSH_KINDS)
        if sk is not None:
            ref_detail["shadow_crush_kind"] = sk
        st_sh = _opt_enum(m_delta.get("shadow_chromatic_tone"), _SHADOW_CHROMATIC_TONES)
        if st_sh is not None:
            ref_detail["shadow_chromatic_tone"] = st_sh
        if "chromatic_shadow_only" in m_delta:
            ref_detail["chromatic_shadow_only"] = bool(m_delta["chromatic_shadow_only"])
        if isinstance(sh_doc, dict):
            ref_detail["shadow_guard_triggered"] = sh_guard
        if all_fd is not None:
            ref_detail["all_channels_floor_delta"] = round(all_fd, 5)
        if near_fd is not None:
            ref_detail["all_channels_near_floor_delta"] = round(near_fd, 5)

        crv_doc = m_delta.get("curve_grounding")
        if isinstance(crv_doc, dict):
            ref_detail["curve_status"] = _norm_enum(crv_doc.get("status"), _CURVE_STATUS_KINDS, "identity")
            ref_detail["curve_guard_triggered"] = bool(crv_doc.get("guard_triggered"))
            by_v = _opt_finite_clamp(crv_doc.get("black_point_y"), lo=0.0, hi=1.0, digits=4)
            if by_v is not None:
                ref_detail["curve_black_point_y"] = by_v
            ms_v = _opt_finite_clamp(crv_doc.get("midtone_max_slope"), lo=-10_000.0, hi=10_000.0, digits=4)
            if ms_v is not None:
                ref_detail["curve_midtone_max_slope"] = ms_v
            if crv_doc.get("curve_changed") or crv_doc.get("guard_triggered"):
                self.curve_trials += 1
                if crv_doc.get("guard_triggered"):
                    self.curve_guard_triggered_trials += 1
                    for issue in (crv_doc.get("triggered_issues") or crv_doc.get("issues") or ()):
                        if issue == "non_monotonic":
                            self.non_monotonic_trials += 1
                        elif issue == "washed_black":
                            self.washed_black_trials += 1
                        elif issue == "crushed_shadows":
                            self.crushed_shadow_trials += 1
                        elif issue == "steep_midtone_slope":
                            self.steep_midtone_trials += 1
                elif crv_doc.get("matte_film_intent") is True:
                    self.matte_intent_trials += 1

        cb_doc = m_delta.get("color_balance_grounding")
        if isinstance(cb_doc, dict):
            cb_kind_t = _norm_enum(cb_doc.get("color_balance_kind"), _COLOR_BALANCE_KINDS, "neutral")
            cb_cast_t = _norm_enum(cb_doc.get("dominant_cast"), _COLOR_CAST_DIRECTIONS, "neutral")
            cb_guard = bool(cb_doc.get("guard_triggered"))
            ref_detail["color_balance_kind"] = cb_kind_t
            ref_detail["dominant_cast"] = cb_cast_t
            ref_detail["color_balance_guard_triggered"] = cb_guard
            if cb_guard:
                for cb_issue in (cb_doc.get("triggered_issues") or cb_doc.get("issues") or ()):
                    if cb_issue == "neutral_gray_shift":
                        self.neutral_shift_trials += 1
                    elif cb_issue == "midtone_cast":
                        self.midtone_cast_trials += 1
                    elif cb_issue == "skin_tone_shift":
                        self.skin_shift_trials += 1
                    elif cb_issue == "wb_grading_conflict":
                        self.wb_conflict_trials += 1
                    elif cb_issue in ("roi_neutral_gray_shift", "roi_skin_tone_shift"):
                        self.roi_balance_shift_trials += 1
            elif cb_doc.get("creative_grade_intent") and cb_doc.get("color_balance_changed"):
                self.creative_grade_trials += 1

        ms_doc = m_delta.get("mask_stack_grounding")
        if isinstance(ms_doc, dict):
            ms_kind_t = _norm_enum(ms_doc.get("mask_stack_kind"), _MASK_STACK_KINDS, "none")
            ms_bleed_t = _norm_enum(ms_doc.get("backdrop_bleed_kind"), _BACKDROP_BLEED_KINDS, "none")
            ms_guard = bool(ms_doc.get("guard_triggered"))
            ms_active_t = max(0, min(4, _g_int(ms_doc.get("active_mask_count"), 0)))
            ms_ov_t = round(max(0.0, min(100.0, _g_float(ms_doc.get("overlap_fraction"), 0.0) * 100.0)), 2)
            ms_peak_t = _peak_signed_ev(ms_doc.get("peak_positive_ev"), ms_doc.get("peak_negative_ev"))
            if ms_active_t > 0 or ms_guard or ms_doc.get("masks_changed"):
                ref_detail["mask_stack_kind"] = ms_kind_t
                ref_detail["active_mask_count"] = ms_active_t
                ref_detail["mask_overlap_percent"] = ms_ov_t
                ref_detail["mask_peak_ev"] = ms_peak_t
                ref_detail["backdrop_bleed_kind"] = ms_bleed_t
                ref_detail["mask_guard_triggered"] = ms_guard
            if ms_doc.get("masks_changed") or ms_guard:
                self.mask_trials += 1
                if ms_guard:
                    for ms_issue in (ms_doc.get("triggered_issues") or ms_doc.get("issues") or ()):
                        if ms_issue == "stack_overfill":
                            self.stack_overfill_trials += 1
                        elif ms_issue == "backdrop_halo_bleed":
                            self.backdrop_bleed_trials += 1
                        elif ms_issue == "isolation_guard_dropped":
                            self.isolation_dropped_trials += 1
                        elif ms_issue == "feather_too_hard":
                            self.feather_hard_trials += 1
                elif ms_kind_t == "isolated_stack":
                    self.isolated_stack_trials += 1

    def finalize_diagnostics(
        self,
        *,
        final_cand_match: TrialCandidate | None,
        unblocked_cand_match: TrialCandidate | None,
        final_actions: tuple[Any, ...],
        final_policy_blocked: bool,
        live_ev: EditValues,
        goal: str,
        question: str,
        values_after_actions_fn: Callable[[Any, Any], Any],
    ) -> dict[str, dict[str, Any]]:
        """Build the 5 finalized grounding diagnostic dicts preserving policy-block semantics."""
        final_trial_clip_kind = (
            _opt_enum(final_cand_match.metrics_delta.get("highlight_clip_kind"), _CLIP_KINDS)
            if final_cand_match is not None
            else None
        )
        clipping_grounding_diag: dict[str, Any] = {
            "whole_clip_kind": self.whole_clip_kind,
            "whole_white_percent": self.whole_white_pct,
            "whole_all_white_percent": self.whole_all_white_pct,
            "roi_clip_kind": self.roi_clip_kind,
            "roi_white_percent": self.roi_white_pct,
            "roi_all_white_percent": self.roi_all_white_pct,
            "chromatic_only_trials": int(self.chromatic_only_trials),
            "neutral_blowout_trials": int(self.neutral_blowout_trials),
            "roi_blowout_trials": int(self.roi_blowout_trials),
            "final_trial_clip_kind": final_trial_clip_kind,
        }

        final_trial_shadow_kind: str | None = None
        final_trial_shadow_tone: str | None = None
        if final_cand_match is not None:
            final_trial_shadow_kind = _opt_enum(
                final_cand_match.metrics_delta.get("shadow_crush_kind"), _SHADOW_CRUSH_KINDS
            )
            final_trial_shadow_tone = _opt_enum(
                final_cand_match.metrics_delta.get("shadow_chromatic_tone"), _SHADOW_CHROMATIC_TONES
            )
        shadow_grounding_diag: dict[str, Any] = {
            "whole_shadow_kind": self.whole_shadow_kind,
            "whole_shadow_tone": self.whole_shadow_tone,
            "whole_black_percent": self.whole_black_pct,
            "whole_any_black_percent": self.whole_any_black_pct,
            "whole_all_near_black_percent": self.whole_all_near_black_pct,
            "roi_shadow_kind": self.roi_shadow_kind,
            "roi_shadow_tone": self.roi_shadow_tone,
            "roi_black_percent": self.roi_black_pct,
            "roi_any_black_percent": self.roi_any_black_pct,
            "roi_all_near_black_percent": self.roi_all_near_black_pct,
            "chromatic_shadow_only_trials": int(self.chromatic_shadow_only_trials),
            "blocked_black_trials": int(self.blocked_black_trials),
            "near_black_crush_trials": int(self.near_black_crush_trials),
            "roi_shadow_crush_trials": int(self.roi_shadow_crush_trials),
            "moody_intent_trials": int(self.moody_intent_trials),
            "final_trial_shadow_kind": final_trial_shadow_kind,
            "final_trial_shadow_tone": final_trial_shadow_tone,
        }

        final_curve_status: str | None = None
        final_black_y: float | None = None
        final_mid_slope: float | None = None
        if final_actions and not final_policy_blocked:
            matched_crv_doc = (
                unblocked_cand_match.metrics_delta.get("curve_grounding")
                if unblocked_cand_match is not None
                and isinstance(unblocked_cand_match.metrics_delta.get("curve_grounding"), dict)
                else None
            )
            if matched_crv_doc is not None:
                final_curve_status = _opt_enum(matched_crv_doc.get("status"), _CURVE_STATUS_KINDS)
                final_black_y = _opt_finite_clamp(matched_crv_doc.get("black_point_y"), lo=0.0, hi=1.0, digits=4)
                final_mid_slope = _opt_finite_clamp(
                    matched_crv_doc.get("midtone_max_slope"), lo=-10_000.0, hi=10_000.0, digits=4
                )
            else:
                final_ev = values_after_actions_fn(live_ev, final_actions)
                if (
                    final_ev.rgb_curve != IDENTITY_CURVE
                    or self.curve_trials > 0
                    or self.baseline_curve_status != "identity"
                ):
                    fin_diag = analyze_rgb_curve(
                        final_ev.rgb_curve,
                        contrast=final_ev.contrast,
                        goal=goal,
                        question=question,
                    )
                    final_curve_status = fin_diag["status"]
                    final_black_y = fin_diag["black_point_y"]
                    final_mid_slope = fin_diag["midtone_max_slope"]
        curve_grounding_diag: dict[str, Any] = {
            "baseline_status": self.baseline_curve_status,
            "baseline_black_point_y": self.baseline_black_y,
            "baseline_midtone_max_slope": self.baseline_mid_slope,
            "curve_trials": int(self.curve_trials),
            "guard_triggered_trials": int(self.curve_guard_triggered_trials),
            "non_monotonic_trials": int(self.non_monotonic_trials),
            "washed_black_trials": int(self.washed_black_trials),
            "crushed_shadow_trials": int(self.crushed_shadow_trials),
            "steep_midtone_trials": int(self.steep_midtone_trials),
            "matte_intent_trials": int(self.matte_intent_trials),
            "final_curve_status": final_curve_status,
            "final_black_point_y": final_black_y,
            "final_midtone_max_slope": final_mid_slope,
        }

        final_trial_balance_kind: str | None = None
        final_trial_dominant_cast: str | None = None
        if unblocked_cand_match is not None and isinstance(
            unblocked_cand_match.metrics_delta.get("color_balance_grounding"), dict
        ):
            cb_fdoc = unblocked_cand_match.metrics_delta["color_balance_grounding"]
            final_trial_balance_kind = _opt_enum(cb_fdoc.get("color_balance_kind"), _COLOR_BALANCE_KINDS)
            final_trial_dominant_cast = _opt_enum(cb_fdoc.get("dominant_cast"), _COLOR_CAST_DIRECTIONS)
        color_balance_grounding_diag: dict[str, Any] = {
            "whole_balance_kind": self.whole_balance_kind,
            "whole_dominant_cast": self.whole_dominant_cast,
            "whole_midtone_chroma": self.whole_midtone_chroma,
            "whole_neutral_chroma": self.whole_neutral_chroma,
            "roi_balance_kind": self.roi_balance_kind,
            "roi_dominant_cast": self.roi_dominant_cast,
            "neutral_shift_trials": int(self.neutral_shift_trials),
            "midtone_cast_trials": int(self.midtone_cast_trials),
            "skin_shift_trials": int(self.skin_shift_trials),
            "wb_conflict_trials": int(self.wb_conflict_trials),
            "roi_balance_shift_trials": int(self.roi_balance_shift_trials),
            "creative_grade_trials": int(self.creative_grade_trials),
            "final_trial_balance_kind": final_trial_balance_kind,
            "final_trial_dominant_cast": final_trial_dominant_cast,
        }

        final_stack_kind: str | None = None
        final_active_masks: int | None = None
        final_overlap_pct: float | None = None
        final_peak_ev: float | None = None
        final_backdrop_bleed_kind: str | None = None
        if unblocked_cand_match is not None and isinstance(
            unblocked_cand_match.metrics_delta.get("mask_stack_grounding"), dict
        ):
            ms_fdoc = unblocked_cand_match.metrics_delta["mask_stack_grounding"]
            final_stack_kind = _opt_enum(ms_fdoc.get("mask_stack_kind"), _MASK_STACK_KINDS)
            final_active_masks = max(0, min(4, _g_int(ms_fdoc.get("active_mask_count"), 0)))
            final_overlap_pct = round(max(0.0, min(100.0, _g_float(ms_fdoc.get("overlap_fraction"), 0.0) * 100.0)), 2)
            final_peak_ev = _peak_signed_ev(ms_fdoc.get("peak_positive_ev"), ms_fdoc.get("peak_negative_ev"))
            final_backdrop_bleed_kind = _opt_enum(ms_fdoc.get("backdrop_bleed_kind"), _BACKDROP_BLEED_KINDS)
        mask_stack_grounding_diag: dict[str, Any] = {
            "baseline_stack_kind": self.baseline_stack_kind,
            "baseline_active_masks": int(self.baseline_active_masks),
            "baseline_isolated_masks": int(self.baseline_isolated_masks),
            "baseline_overlap_percent": self.baseline_overlap_pct,
            "baseline_peak_ev": self.baseline_peak_ev,
            "mask_trials": int(self.mask_trials),
            "stack_overfill_trials": int(self.stack_overfill_trials),
            "backdrop_bleed_trials": int(self.backdrop_bleed_trials),
            "isolation_dropped_trials": int(self.isolation_dropped_trials),
            "feather_hard_trials": int(self.feather_hard_trials),
            "isolated_stack_trials": int(self.isolated_stack_trials),
            "final_stack_kind": final_stack_kind,
            "final_active_masks": final_active_masks,
            "final_overlap_percent": final_overlap_pct,
            "final_peak_ev": final_peak_ev,
            "final_backdrop_bleed_kind": final_backdrop_bleed_kind,
        }

        return {
            "clipping_grounding": clipping_grounding_diag,
            "shadow_grounding": shadow_grounding_diag,
            "curve_grounding": curve_grounding_diag,
            "color_balance_grounding": color_balance_grounding_diag,
            "mask_stack_grounding": mask_stack_grounding_diag,
        }
