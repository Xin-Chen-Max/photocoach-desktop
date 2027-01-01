"""Bounded Observe -> Diagnose -> Trial -> Verify workflow for photo coaching.

The model proposes one transaction. This module owns the trial evaluator
orchestration and re-exports the cohesive grounding, mask-grounding, and
scoring submodules so existing imports remain backward compatible. It never
owns the editor, credentials, transport, or files.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
from typing import Any, Callable

import numpy as np

from .coach_grounding import (
    COLOR_BALANCE_ISSUE_KINDS as COLOR_BALANCE_ISSUE_KINDS,
    COLOR_BALANCE_KINDS as COLOR_BALANCE_KINDS,
    COLOR_CAST_DIRECTIONS as COLOR_CAST_DIRECTIONS,
    CURVE_EFFECTIVE_SLOPE_THRESHOLD as CURVE_EFFECTIVE_SLOPE_THRESHOLD,
    CURVE_ISSUE_KINDS as CURVE_ISSUE_KINDS,
    CURVE_MATTE_MAX_BLACK_Y as CURVE_MATTE_MAX_BLACK_Y,
    CURVE_MAX_SLOPE_THRESHOLD as CURVE_MAX_SLOPE_THRESHOLD,
    CURVE_MIDTONE_SLOPE_THRESHOLD as CURVE_MIDTONE_SLOPE_THRESHOLD,
    CURVE_SHADOW_CRUSH_X_THRESHOLD as CURVE_SHADOW_CRUSH_X_THRESHOLD,
    CURVE_STATUS_KINDS as CURVE_STATUS_KINDS,
    CURVE_WASHED_BLACK_THRESHOLD as CURVE_WASHED_BLACK_THRESHOLD,
    HIGHLIGHT_CLIP_KINDS as HIGHLIGHT_CLIP_KINDS,
    MIDTONE_CAST_WARN_AB as MIDTONE_CAST_WARN_AB,
    MIDTONE_GREEN_MAGENTA_CREATIVE_MAX_A as MIDTONE_GREEN_MAGENTA_CREATIVE_MAX_A,
    MIDTONE_GREEN_MAGENTA_WARN_A as MIDTONE_GREEN_MAGENTA_WARN_A,
    NEAR_BLACK_THRESHOLD as NEAR_BLACK_THRESHOLD,
    NEAR_WHITE_THRESHOLD as NEAR_WHITE_THRESHOLD,
    NEUTRAL_ANCHOR_CHROMA_MAX as NEUTRAL_ANCHOR_CHROMA_MAX,
    NEUTRAL_SHIFT_CREATIVE_MAX_AB as NEUTRAL_SHIFT_CREATIVE_MAX_AB,
    NEUTRAL_SHIFT_WARN_AB as NEUTRAL_SHIFT_WARN_AB,
    REGIONS as REGIONS,
    ROI_NEUTRAL_SHIFT_WARN_AB as ROI_NEUTRAL_SHIFT_WARN_AB,
    ROI_SKIN_SHIFT_WARN_AB as ROI_SKIN_SHIFT_WARN_AB,
    SHADOW_CHROMATIC_TONES as SHADOW_CHROMATIC_TONES,
    SHADOW_CRUSH_KINDS as SHADOW_CRUSH_KINDS,
    SKIN_SHIFT_GREEN_MAGENTA_WARN_A as SKIN_SHIFT_GREEN_MAGENTA_WARN_A,
    SKIN_SHIFT_WARN_AB as SKIN_SHIFT_WARN_AB,
    _CLIP_KIND_THRESHOLD as _CLIP_KIND_THRESHOLD,
    _NEAR_BLACK_CRUSH_THRESHOLD as _NEAR_BLACK_CRUSH_THRESHOLD,
    _display_luminance,
    _encoded_bimodal_foreground_split,
    _encoded_preview_luma,
    _finite_float as _finite_float,
    _is_benign_exposure_skin_shift as _is_benign_exposure_skin_shift,
    _pixels as _pixels,
    _region as _region,
    _roi_pixel_bounds as _roi_pixel_bounds,
    analyze_rgb_curve as analyze_rgb_curve,
    has_creative_color_grade_goal as has_creative_color_grade_goal,
    has_dark_foreground_override_goal as has_dark_foreground_override_goal,
    has_faded_matte_goal as has_faded_matte_goal,
    has_moody_shadow_goal as has_moody_shadow_goal,
    has_neutral_balance_protect_goal as has_neutral_balance_protect_goal,
    has_skin_tone_protect_goal as has_skin_tone_protect_goal,
    histogram_clipping_telemetry as histogram_clipping_telemetry,
    measure_channel_clipping as measure_channel_clipping,
    measure_color_balance_shift as measure_color_balance_shift,
    measure_preview as measure_preview,
    measure_shadow_crush as measure_shadow_crush,
    requested_selected_region_direction as requested_selected_region_direction,
    shadow_crush_telemetry as shadow_crush_telemetry,
)
from .coach_mask_grounding import (
    BACKDROP_BLEED_KINDS as BACKDROP_BLEED_KINDS,
    MASK_BACKDROP_LIFT_WARN as MASK_BACKDROP_LIFT_WARN,
    MASK_BACKDROP_P90_LIFT_WARN as MASK_BACKDROP_P90_LIFT_WARN,
    MASK_BACKDROP_RATIO_LIFT_WARN as MASK_BACKDROP_RATIO_LIFT_WARN,
    MASK_DARK_BACKDROP_LUMA_MAX as MASK_DARK_BACKDROP_LUMA_MAX,
    MASK_ISOLATION_CONTRAST_MIN as MASK_ISOLATION_CONTRAST_MIN,
    MASK_STACK_GLOBAL_COMBINED_EV_WARN as MASK_STACK_GLOBAL_COMBINED_EV_WARN,
    MASK_STACK_ISSUE_KINDS as MASK_STACK_ISSUE_KINDS,
    MASK_STACK_KINDS as MASK_STACK_KINDS,
    MASK_STACK_OVERDARK_EV_WARN as MASK_STACK_OVERDARK_EV_WARN,
    MASK_STACK_OVERFILL_EFF_EV_WARN as MASK_STACK_OVERFILL_EFF_EV_WARN,
    MASK_STACK_OVERFILL_EV_WARN as MASK_STACK_OVERFILL_EV_WARN,
    MASK_STACK_OVERLAP_FRACTION_MIN as MASK_STACK_OVERLAP_FRACTION_MIN,
    _detect_mask_backdrop_bleed as _detect_mask_backdrop_bleed,
    _detect_radial_halo_bleed as _detect_radial_halo_bleed,
    measure_local_mask_stack as measure_local_mask_stack,
)
from .coach_scoring import (
    AgentPlan as AgentPlan,
    AgentReport as AgentReport,
    SelectedRegionForegroundConflict as SelectedRegionForegroundConflict,
    CheckResult as CheckResult,
    Finding as Finding,
    MAX_TRIAL_CANDIDATES as MAX_TRIAL_CANDIDATES,
    METRICS as METRICS,
    NEAR_DUPLICATE_DISTANCE as NEAR_DUPLICATE_DISTANCE,
    PLAN_SCHEMA as PLAN_SCHEMA,
    TrialCandidate as TrialCandidate,
    TrialLedger as TrialLedger,
    TrialScore as TrialScore,
    VerificationCheck as VerificationCheck,
    _BACKTRACK_SCORE_MARGIN as _BACKTRACK_SCORE_MARGIN,
    _HARD_BLOCK_REASONS as _HARD_BLOCK_REASONS,
    _aligned as _aligned,
    action_policy as action_policy,
    build_reflexion_prompt_summary as build_reflexion_prompt_summary,
    candidate_edit_distance as candidate_edit_distance,
    candidate_rank_key as candidate_rank_key,
    compare_trial_candidates as compare_trial_candidates,
    find_near_duplicate as find_near_duplicate,
    parse_plan as parse_plan,
    rank_diverse_candidates as rank_diverse_candidates,
    region_label as region_label,
    score_trial_candidate as score_trial_candidate,
    select_diversity_eviction_index as select_diversity_eviction_index,
)
from .gradients import RadialGradient
from .state import EditValues


def evidence_context(request, include_before=True) -> dict:
    current = measure_preview(request.current_preview)
    curr_ev = EditValues.from_dict(request.parameters)
    context: dict[str, Any] = {
        "version": 1, "source": "application measurements of supplied reduced SDR sRGB previews",
        "region_coordinates": "whole or a fixed 3x3 grid, top to bottom, left to right; not subject masks",
        "current": current,
        "histogram_clipping": histogram_clipping_telemetry(request.current_preview),
        "color_balance": measure_color_balance_shift(
            request.current_preview,
            color_grading=curr_ev.color_grading,
            raw_options=curr_ev.raw_options,
            goal=request.goal,
            question=getattr(request, "question", ""),
        ),
        "curve_diagnostics": analyze_rgb_curve(
            curr_ev.rgb_curve,
            contrast=curr_ev.contrast,
            goal=request.goal,
            question=getattr(request, "question", ""),
            pixels=request.current_preview,
        ),
        "limitations": [
            "Display endpoints do not establish sensor saturation or RAW recoverability.",
            "Single-channel ceiling hits (e.g. vivid sunset or neon) still retain texture in unclipped channels; only all-channel 255 clipping loses all SDR highlight texture.",
            "Single-channel zero-floor shadows (e.g. deep blue-hour R=0 or warm split-toned B=0) still retain chromatic shadow tone; only all-channel 0 or near-black <=5 collapse loses SDR shadow separation.",
            "3-zone CIELAB balance, neutral-gray, and skin-band measurements reflect SDR display pixels only, not semantic face detection or calibrated scene colorimetry.",
            "Local mask stack overlap, EV headroom, and backdrop halo bleed metrics reflect reduced SDR preview pixel geometry, not semantic subject segmentation.",
            "Brightness statistics do not determine correct exposure or aesthetic quality.",
            "A reduced preview cannot verify noise, sharpening, focus or fine texture.",
        ],
    }
    raw_roi = getattr(request, "roi", None)
    validated_roi = None
    if raw_roi is not None:
        from .coach import validate_coach_roi

        roi = validate_coach_roi(raw_roi)
        assert roi is not None
        validated_roi = roi
        x0, y0, x1, y1 = _roi_pixel_bounds(request.current_preview.shape, roi)
        context["roi_histogram_clipping"] = histogram_clipping_telemetry(request.current_preview[y0:y1, x0:x1])
        context["roi_color_balance"] = measure_color_balance_shift(
            request.current_preview[y0:y1, x0:x1],
            color_grading=curr_ev.color_grading,
            raw_options=curr_ev.raw_options,
            goal=request.goal,
            question=getattr(request, "question", ""),
        )
    mask_stack = measure_local_mask_stack(
        request.current_preview,
        curr_ev.local_gradients,
        composition=curr_ev.composition,
        distortion=curr_ev.lens_corrections.distortion,
        source_size=request.source_size,
        global_exposure_ev=curr_ev.exposure_ev,
        roi=validated_roi,
    )
    roi_stack = mask_stack.pop("roi_stack", None)
    if mask_stack.get("active_mask_count", 0) == 0:
        context["mask_stack"] = {"mask_stack_kind": "none", "active_mask_count": 0}
        if roi_stack is not None:
            context["roi_mask_stack"] = {"active_mask_count_in_roi": 0}
    else:
        context["mask_stack"] = mask_stack
        if roi_stack is not None:
            context["roi_mask_stack"] = roi_stack
    if include_before:
        before_ev = EditValues.from_dict(request.before_parameters)
        context["before"] = measure_preview(request.before_preview)
        context["before_histogram_clipping"] = histogram_clipping_telemetry(request.before_preview)
        context["before_color_balance"] = measure_color_balance_shift(
            request.before_preview,
            color_grading=before_ev.color_grading,
            raw_options=before_ev.raw_options,
            goal=request.goal,
            question=getattr(request, "question", ""),
        )
        context["geometry_aligned"] = _aligned(before_ev, curr_ev)
    return context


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
    baseline = EditValues.from_dict(request.parameters)
    notice = action_policy(plan, actions, request.goal, getattr(request, "question", ""), baseline=baseline)
    if notice or len(actions) != 1:
        msg_en = notice or "Only one trial transaction is supported."
        msg_zh = notice if not notice.isascii() else "本轮需补充依据或缩减为一组可撤销的试调。"
        report = AgentReport("blocked", notices=((msg_en, msg_zh),), warnings=(msg_en,))
        return _blocked_report(report, {"can_apply": False, "failed_checks": ["policy"], "warnings": [msg_en], "reason": msg_en})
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
        report = AgentReport("blocked", notices=((msg_en, msg_zh),), warnings=(msg_en,))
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
            "无法生成试调。本轮未修改照片；请手动检查或重新分析。"),), warnings=(msg_en,))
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
    all_floor_delta = (
        right_clip["all_channels_floor_fraction"] - left_clip["all_channels_floor_fraction"]
        if same_geometry
        else None
    )
    dual_floor_delta = (
        right_clip["dual_channel_floor_fraction"] - left_clip["dual_channel_floor_fraction"]
        if same_geometry
        else None
    )
    single_floor_delta = (
        right_clip["single_channel_floor_fraction"] - left_clip["single_channel_floor_fraction"]
        if same_geometry
        else None
    )
    near_floor_delta = (
        right_clip["all_channels_near_floor_fraction"] - left_clip["all_channels_near_floor_fraction"]
        if same_geometry
        else None
    )
    moody_shadow_intent = has_moody_shadow_goal(request.goal, getattr(request, "question", ""))
    chromatic_ceiling_only = False
    chromatic_shadow_only = False
    shadow_warning_triggered = False
    triggered_shadow_issues: list[str] = []
    if same_geometry:
        assert all_ceil_delta is not None and dual_ceil_delta is not None and single_ceil_delta is not None
        assert (
            all_floor_delta is not None
            and dual_floor_delta is not None
            and single_floor_delta is not None
            and near_floor_delta is not None
        )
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

        tone_label = right_clip["shadow_chromatic_tone"]
        tone_en = {
            "warm_split_tone": "warm split-tone",
            "cool_blue_hour": "cool blue-hour",
            "deep_green": "deep green",
        }.get(tone_label, "chromatic")
        tone_zh = {
            "warm_split_tone": "暖调分离色调",
            "cool_blue_hour": "蓝调冷色暗部",
            "deep_green": "深青绿暗部",
        }.get(tone_label, "彩色暗部")
        crushed_sh_chs = [
            c.upper()
            for c in ("r", "g", "b")
            if right_clip[c]["floor_fraction"] > left_clip[c]["floor_fraction"] + 0.005
        ] or [c.upper() for c in right_clip["crushed_shadow_channels"]] or ["RGB"]
        crushed_sh_txt = "/".join(crushed_sh_chs)
        surv_sh_txt = "/".join(c.upper() for c in right_clip["surviving_shadow_channels"]) or "other channels"

        if moody_shadow_intent:
            if all_floor_delta > 0.05:
                shadow_warning_triggered = True
                triggered_shadow_issues.append("blocked_blacks")
                en = (
                    "More pixels reach display black (all R/G/B channels crushed to 0 beyond bounded moody range > 5%); "
                    "inspect deep shadow separation."
                )
                zh = "三通道同时死黑（R/G/B 均为 0）增幅超过低调氛围保护上限（> 5%），请检查暗部层次。"
                notices.append((en, zh))
                warnings.append(en)
            elif near_floor_delta > 0.12:
                shadow_warning_triggered = True
                triggered_shadow_issues.append("near_black_crush")
                en = (
                    "More pixels collapse into near-black shadow crush (all R/G/B <= 5 beyond moody range > 12%); "
                    "ease blacks or contrast slightly."
                )
                zh = "三通道同时塌陷至近黑死黑（R/G/B <= 5）超过暗调保护范围（> 12%），请适度回调黑色或对比度。"
                notices.append((en, zh))
                warnings.append(en)
            elif dual_floor_delta > 0.12:
                shadow_warning_triggered = True
                triggered_shadow_issues.append("dual_channel_shadow")
                en = (
                    "Dual-channel shadow floor increased sharply (> 12%); confirm deep moody shadow transitions."
                )
                zh = "双通道暗部触底比例上升较多（> 12%），请确认低调暗部色彩过渡。"
                notices.append((en, zh))
                warnings.append(en)
            elif single_floor_delta > 0.01 or (
                dual_floor_delta > 0.01 and all_floor_delta <= 0.01 and near_floor_delta <= 0.04
            ):
                chromatic_shadow_only = True
                en = (
                    f"Chromatic {tone_en} shadow floor ({crushed_sh_txt}=0 while {surv_sh_txt} retain tonal separation) "
                    "aligns with your moody look without all-channel blocked blacks."
                )
                zh = (
                    f"{tone_zh}阴影仅 {crushed_sh_txt} 通道触底为 0，其余通道（{surv_sh_txt}）仍保留暗部层次，"
                    "符合低调氛围且未发生三通道死黑。"
                )
                notices.append((en, zh))
            elif all_floor_delta > 0.01 or near_floor_delta > 0.04:
                en = (
                    "Deep shadow density aligns with your requested moody/low-key goal within bounded black protection."
                )
                zh = "深邃暗部压暗符合你指定的低调/暗调氛围目标，且处于安全死黑保护范围内。"
                notices.append((en, zh))
        else:
            if all_floor_delta > 0.01:
                shadow_warning_triggered = True
                triggered_shadow_issues.append("blocked_blacks")
                en = "More pixels reach display black (all R/G/B channels crushed to 0); inspect shadow texture."
                zh = "更多像素三通道同时达到显示黑位（R/G/B 均为 0 死黑），请检查暗部纹理。"
                notices.append((en, zh))
                warnings.append(en)
            elif near_floor_delta > 0.04:
                shadow_warning_triggered = True
                triggered_shadow_issues.append("near_black_crush")
                en = (
                    "More pixels collapse into near-black shadow crush (all R/G/B <= 5); inspect dark tonal separation."
                )
                zh = "更多像素塌陷至近黑死黑区（R/G/B 均 <= 5），请检查暗部细节与层次。"
                notices.append((en, zh))
                warnings.append(en)
            elif dual_floor_delta > 0.025 or (all_floor_delta + dual_floor_delta) > 0.03:
                shadow_warning_triggered = True
                triggered_shadow_issues.append("dual_channel_shadow")
                en = "Dual-channel shadow floor increased; two channels hit 0 while one channel retains texture."
                zh = "双通道暗部触底（0）比例增加；虽有单通道保留纹理，请确认暗部层次。"
                notices.append((en, zh))
                warnings.append(en)
            elif single_floor_delta > 0.01:
                chromatic_shadow_only = True
                en = (
                    f"Single-channel {tone_en} shadow floor ({crushed_sh_txt}=0) increased while {surv_sh_txt} "
                    "retain dark detail and all-channel blacks did not crush."
                )
                zh = (
                    f"仅单通道（{crushed_sh_txt}=0）构成{tone_zh}阴影，其余通道（{surv_sh_txt}）仍保留暗部细节，"
                    "未发生三通道死黑。"
                )
                notices.append((en, zh))

    roi_clipping_doc: dict[str, Any] | None = None
    roi_direction: dict[str, Any] | None = None
    requested_roi_direction: dict[str, Any] | None = None
    foreground_conflict: SelectedRegionForegroundConflict | None = None
    roi_shadow_crush_doc: dict[str, Any] | None = None
    raw_roi = getattr(request, "roi", None)
    if same_geometry and raw_roi is not None:
        from .coach import nearest_grid_region, validate_coach_roi

        roi = validate_coach_roi(raw_roi)
        if roi is not None:
            x0, y0, x1, y1 = _roi_pixel_bounds(before.shape, roi)
            before_roi_px = before[y0:y1, x0:x1]
            after_roi_px = after[y0:y1, x0:x1]
            region = nearest_grid_region(roi)
            direction = next((r.check.direction for r in results if r.verdict == "observed"
                              and r.check.region == region and r.check.metric == "mean_luminance"
                              and r.check.direction in ("increase", "decrease")), None)
            requested_direction = requested_selected_region_direction(
                request.goal, getattr(request, "question", "")
            )
            if direction or requested_direction:
                before_lin = _display_luminance(before_roi_px)
                after_lin = _display_luminance(after_roi_px)
                start = float(before_lin.mean())
                end = float(after_lin.mean())
                box_delta = end - start
            grid_opposite = False
            if direction:
                # A grid cell can move as requested while the marked subject moves the other way.
                opposite = box_delta * (1 if direction == "increase" else -1) < -.0005
                grid_opposite = opposite
                roi_direction = dict(direction=direction, before=round(start, 7), after=round(end, 7),
                                     opposite=opposite)
                if opposite:
                    failed = True
                    failed_checks.append("selected_region_direction")
                    notices.append((
                        f"The selected region moved against the grid check ({start:.4f} → {end:.4f}). Review the local light.",
                        f"选区亮度与网格检查方向相反（{start:.4f} → {end:.4f}），请检查局部光线。",
                    ))
            if (
                not grid_opposite
                and (direction == "increase" or requested_direction == "increase")
                and box_delta > 0.0005
                and not has_dark_foreground_override_goal(request.goal, getattr(request, "question", ""))
            ):
                split = _encoded_bimodal_foreground_split(_encoded_preview_luma(before_roi_px))
                if split is not None and split["fg_mask"].any():
                    fg_mask = split["fg_mask"]
                    fg_before = float(before_lin[fg_mask].mean())
                    fg_after = float(after_lin[fg_mask].mean())
                    fg_delta = fg_after - fg_before
                    if fg_delta < -0.0005:
                        failed = True
                        failed_checks.append("selected_region_foreground_direction")
                        foreground_conflict = SelectedRegionForegroundConflict(
                            box_before=start,
                            box_after=end,
                            box_delta=box_delta,
                            fg_before=fg_before,
                            fg_after=fg_after,
                            fg_delta=fg_delta,
                            fg_fraction=split["fg_fraction"],
                            p50=split["p50"],
                            p85=split["p85"],
                            fg_split=split["fg_split"],
                        )
                        notices.append((
                            "Selected region brightened overall, while its dark foreground darkened. Check whether the subject got darker.",
                            "选区整体变亮，但暗部变暗。请检查人物是否更暗了。",
                        ))
            if requested_direction:
                req_opposite = box_delta * (1 if requested_direction == "increase" else -1) < -.0005
                requested_roi_direction = dict(
                    direction=requested_direction,
                    before=round(start, 7),
                    after=round(end, 7),
                    opposite=req_opposite,
                )
                if req_opposite and not grid_opposite:
                    failed = True
                    failed_checks.append("selected_region_requested_direction")
                    req_en = "brighten" if requested_direction == "increase" else "darken"
                    req_zh = "提亮" if requested_direction == "increase" else "压暗"
                    notices.append((
                        f"The selected region moved opposite to your request to {req_en} it ({start:.4f} → {end:.4f}). Adjust exposure or local light.",
                        f"选区亮度变化与你要求{req_zh}选区的方向相反（{start:.4f} → {end:.4f}），请调整曝光或局部光线。",
                    ))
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

            roi_all_f_delta = roi_right["all_channels_floor_fraction"] - roi_left["all_channels_floor_fraction"]
            roi_dual_f_delta = roi_right["dual_channel_floor_fraction"] - roi_left["dual_channel_floor_fraction"]
            roi_single_f_delta = roi_right["single_channel_floor_fraction"] - roi_left["single_channel_floor_fraction"]
            roi_near_f_delta = (
                roi_right["all_channels_near_floor_fraction"] - roi_left["all_channels_near_floor_fraction"]
            )
            roi_any_f_delta = roi_right["any_channel_floor_fraction"] - roi_left["any_channel_floor_fraction"]
            roi_all_f_thresh = 0.06 if moody_shadow_intent else 0.02
            roi_near_f_thresh = 0.12 if moody_shadow_intent else 0.06
            whole_all_f_thresh = 0.05 if moody_shadow_intent else 0.01

            if roi_all_f_delta > roi_all_f_thresh and (all_floor_delta is None or all_floor_delta <= whole_all_f_thresh):
                shadow_warning_triggered = True
                if "roi_blocked_blacks" not in triggered_shadow_issues:
                    triggered_shadow_issues.append("roi_blocked_blacks")
                en = (
                    "Selected ROI pixels reach display black (all R/G/B channels crushed to 0); "
                    "inspect local shadow texture."
                )
                zh = "所选区域（ROI）内更多像素三通道同时到达显示黑位（死黑），请检查局部暗部纹理。"
                notices.append((en, zh))
                warnings.append(en)
                chromatic_shadow_only = False
            elif roi_near_f_delta > roi_near_f_thresh and not shadow_warning_triggered:
                shadow_warning_triggered = True
                if "roi_near_black_crush" not in triggered_shadow_issues:
                    triggered_shadow_issues.append("roi_near_black_crush")
                en = (
                    "Selected ROI collapses into near-black shadow crush (all R/G/B <= 5); "
                    "inspect local dark tonal separation."
                )
                zh = "所选区域（ROI）塌陷至近黑死黑区（R/G/B <= 5），请检查局部暗部层次。"
                notices.append((en, zh))
                warnings.append(en)
                chromatic_shadow_only = False
            elif (
                not shadow_warning_triggered
                and not chromatic_shadow_only
                and roi_single_f_delta > 0.02
                and roi_all_f_delta <= 0.01
                and roi_dual_f_delta <= 0.02
                and (roi_all_f_delta + roi_dual_f_delta) <= 0.02
                and roi_near_f_delta <= 0.04
                and (all_floor_delta is None or all_floor_delta <= 0.01)
                and (dual_floor_delta is None or dual_floor_delta <= 0.025)
                and (near_floor_delta is None or near_floor_delta <= 0.04)
            ):
                chromatic_shadow_only = True
                roi_sh_chs = [
                    c.upper()
                    for c in ("r", "g", "b")
                    if roi_right[c]["floor_fraction"] > roi_left[c]["floor_fraction"] + 0.005
                ] or [c.upper() for c in roi_right["crushed_shadow_channels"]] or ["RGB"]
                roi_sh_txt = "/".join(roi_sh_chs)
                roi_surv_txt = "/".join(c.upper() for c in roi_right["surviving_shadow_channels"]) or "other channels"
                en = (
                    f"Selected ROI has single-channel chromatic shadow ({roi_sh_txt}=0) while {roi_surv_txt} "
                    "retain dark detail with no all-channel blocked blacks."
                )
                zh = (
                    f"所选区域（ROI）仅单通道（{roi_sh_txt}=0）触底，其余通道（{roi_surv_txt}）仍保留暗部细节，"
                    "未发生三通道死黑。"
                )
                notices.append((en, zh))
            roi_shadow_crush_doc = {
                "before_kind": roi_left["shadow_crush_kind"],
                "after_kind": roi_right["shadow_crush_kind"],
                "after_chromatic_tone": roi_right["shadow_chromatic_tone"],
                "display_floor_delta": round(roi_all_f_delta, 5),
                "all_channels_floor_delta": round(roi_all_f_delta, 5),
                "dual_channel_floor_delta": round(roi_dual_f_delta, 5),
                "single_channel_floor_delta": round(roi_single_f_delta, 5),
                "all_channels_near_floor_delta": round(roi_near_f_delta, 5),
                "any_channel_floor_delta": round(roi_any_f_delta, 5),
                "after_black_percent": round(roi_right["all_channels_floor_fraction"] * 100.0, 2),
                "after_any_black_percent": round(roi_right["any_channel_floor_fraction"] * 100.0, 2),
                "after_all_near_black_percent": round(roi_right["all_channels_near_floor_fraction"] * 100.0, 2),
                "crushed_shadow_channels": list(roi_right["crushed_shadow_channels"]),
                "surviving_shadow_channels": list(roi_right["surviving_shadow_channels"]),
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
    radial_halo_fired = False
    if same_geometry and brightening_radials and any(
        _detect_radial_halo_bleed(
            before, after, g, source_size=request.source_size, candidate=candidate,
        )
        for g in brightening_radials
    ):
        radial_halo_fired = True
        en = (
            "Radial mask bleeds a glowing halo or warm cast onto adjacent smooth background/sky "
            "(halo_bleed); lower luma_max, enable edge_aware, reduce exposure/warmth, or use global/linear adjustments."
        )
        zh = "径向提亮蒙版向周围平滑天空/背景溢出了发光假光晕（halo_bleed）；请降低 luma_max 并开启 edge_aware、减弱局部曝光与暖度，或改用全局与线性渐变调整。"
        notices.append((en, zh))
        warnings.append(en)

    masks_changed = candidate.local_gradients != baseline.local_gradients
    global_ev_stacked = bool(candidate.local_gradients and candidate.exposure_ev > baseline.exposure_ev + 1e-6)
    mask_stack_doc: dict[str, Any] | None = None
    roi_mask_stack_doc: dict[str, Any] | None = None
    triggered_ms_issues: list[str] = []
    if same_geometry and (candidate.local_gradients or baseline.local_gradients):
        validated_ms_roi = None
        if getattr(request, "roi", None) is not None:
            from .coach import validate_coach_roi

            validated_ms_roi = validate_coach_roi(getattr(request, "roi", None))
        ms_after = measure_local_mask_stack(
            after,
            candidate.local_gradients,
            before_pixels=before,
            baseline_masks=baseline.local_gradients,
            composition=candidate.composition,
            distortion=candidate.lens_corrections.distortion,
            source_size=request.source_size,
            global_exposure_ev=candidate.exposure_ev,
            roi=validated_ms_roi,
        )
        raw_ms_issues = list(ms_after["issues"])
        if masks_changed and ("backdrop_halo_bleed" in raw_ms_issues or radial_halo_fired):
            triggered_ms_issues.append("backdrop_halo_bleed")
            if not radial_halo_fired:
                bleed_kind = ms_after.get("backdrop_bleed_kind", "bright_backdrop")
                if bleed_kind == "low_luma_backdrop":
                    en = (
                        "Local lighting mask bleeds bright lift onto the smooth dark backdrop "
                        "(halo_bleed); raise luma_min to isolate the lit subject, enable edge_aware, "
                        "or reduce mask exposure/shadows."
                    )
                    zh = (
                        "局部补光蒙版向周围暗背景溢出了亮边光晕（halo_bleed）；"
                        "请提高 luma_min 将调整限制在主体亮部并开启 edge_aware，或减弱局部曝光与阴影。"
                    )
                else:
                    en = (
                        "Local lighting stack bleeds onto adjacent smooth sky/backdrop (halo_bleed); "
                        "tighten luma_min/luma_max range, enable edge_aware, or dial back local exposure."
                    )
                    zh = (
                        "局部蒙版叠加向周围平滑背景/天空溢出了光晕（halo_bleed）；"
                        "请收紧 luma_min/luma_max 范围、开启 edge_aware 或减弱局部曝光。"
                    )
                notices.append((en, zh))
                warnings.append(en)
        if (masks_changed or global_ev_stacked) and "stack_overfill" in raw_ms_issues:
            triggered_ms_issues.append("stack_overfill")
            if ms_after.get("overfill_direction") == "over_dark":
                en = (
                    f"Overlapping darkening masks stack to {ms_after['peak_overlap_negative_ev']:+.2f} EV "
                    f"across {ms_after['negative_overlap_fraction']:.1%} of the frame (stack_overfill); "
                    "separate mask regions or ease negative exposure."
                )
                zh = (
                    f"多个压暗蒙版在画面 {ms_after['negative_overlap_fraction']:.1%} 区域叠加至 "
                    f"{ms_after['peak_overlap_negative_ev']:+.2f} EV（局部过暗叠加）；请分离蒙版范围或回调负曝光。"
                )
            else:
                en = (
                    f"Overlapping local masks stack +{ms_after['peak_overlap_positive_ev']:.2f} EV "
                    f"(effective {ms_after['peak_overlap_effective_ev']:.2f} EV, combined with global "
                    f"{ms_after['peak_combined_ev']:+.2f} EV) across {ms_after['positive_overlap_fraction']:.1%} "
                    "of the frame (stack_overfill); merge redundant masks or dial back overlapping boost."
                )
                zh = (
                    f"多个提亮蒙版在画面 {ms_after['positive_overlap_fraction']:.1%} 区域叠加至 "
                    f"+{ms_after['peak_overlap_positive_ev']:.2f} EV（等效 {ms_after['peak_overlap_effective_ev']:.2f} EV，"
                    f"含全局累计 {ms_after['peak_combined_ev']:+.2f} EV），请合并冗余蒙版或减弱叠加提亮。"
                )
            notices.append((en, zh))
            warnings.append(en)
        if masks_changed and "isolation_guard_dropped" in raw_ms_issues:
            triggered_ms_issues.append("isolation_guard_dropped")
            en = (
                "Candidate drops or widens baseline luma_min/luma_max or edge_aware isolation on a "
                "high-contrast boundary (isolation_guard_dropped); restore subject-range isolation."
            )
            zh = (
                "当前试调去掉或放宽了原有蒙版的 luma_min/luma_max 亮度隔离或 edge_aware 边缘吸附；"
                "请在保留局部隔离保护的前提下微调强度。"
            )
            notices.append((en, zh))
            warnings.append(en)
        if masks_changed and "feather_too_hard" in raw_ms_issues:
            triggered_ms_issues.append("feather_too_hard")
            if not any("feather is below 0.45" in w for w in warnings):
                en = (
                    "Local mask spatial or luminance feather is too abrupt without edge_aware "
                    "(feather_too_hard); raise feather / luma_feather or enable edge_aware."
                )
                zh = (
                    "局部蒙版的空间或亮度羽化过硬且未开启 edge_aware（边缘生硬）；"
                    "请提高 feather / luma_feather 或开启 edge_aware。"
                )
                notices.append((en, zh))
                warnings.append(en)
        if (
            masks_changed
            and not triggered_ms_issues
            and not radial_halo_fired
            and ms_after["mask_stack_kind"] == "isolated_stack"
        ):
            notices.append((
                f"Local mask stack ({ms_after['active_mask_count']} active, {ms_after['isolated_mask_count']} isolated) "
                "keeps subject range isolated with low backdrop bleed.",
                f"局部蒙版组合（有效 {ms_after['active_mask_count']} 个，其中隔离保护 {ms_after['isolated_mask_count']} 个）"
                "范围受控且背景无明显溢光。",
            ))
        roi_ms = ms_after.get("roi_stack")
        if isinstance(roi_ms, dict):
            roi_mask_stack_doc = roi_ms
        if candidate.local_gradients or masks_changed:
            eff_kind = ms_after["mask_stack_kind"]
            if radial_halo_fired and eff_kind in ("clean", "isolated_stack", "none"):
                eff_kind = "backdrop_halo_bleed"
            mask_stack_doc = {
                "masks_changed": bool(masks_changed),
                "mask_stack_kind": eff_kind,
                "active_mask_count": int(ms_after["active_mask_count"]),
                "isolated_mask_count": int(ms_after["isolated_mask_count"]),
                "overlap_fraction": ms_after["overlap_fraction"],
                "positive_overlap_fraction": ms_after["positive_overlap_fraction"],
                "negative_overlap_fraction": ms_after["negative_overlap_fraction"],
                "peak_positive_ev": ms_after["peak_positive_ev"],
                "peak_negative_ev": ms_after["peak_negative_ev"],
                "peak_overlap_positive_ev": ms_after["peak_overlap_positive_ev"],
                "peak_overlap_effective_ev": ms_after["peak_overlap_effective_ev"],
                "peak_overlap_negative_ev": ms_after["peak_overlap_negative_ev"],
                "peak_combined_ev": ms_after["peak_combined_ev"],
                "overfill_direction": ms_after["overfill_direction"],
                "backdrop_bleed_kind": ms_after["backdrop_bleed_kind"],
                "backdrop_bleed_lift": ms_after["backdrop_bleed_lift"],
                "dropped_isolation_count": int(ms_after["dropped_isolation_count"]),
                "hard_feather_count": int(ms_after["hard_feather_count"]),
                "issues": raw_ms_issues,
                "triggered_issues": list(triggered_ms_issues),
                "guard_triggered": bool(triggered_ms_issues),
            }
    whole_luma_delta = (right["whole"]["mean_luminance"] - left["whole"]["mean_luminance"]) if same_geometry else None
    ceiling_delta = (right["whole"]["display_ceiling_fraction"] - left["whole"]["display_ceiling_fraction"]) if same_geometry else None
    floor_delta = (right["whole"]["display_floor_fraction"] - left["whole"]["display_floor_fraction"]) if same_geometry else None

    candidate_curve_diag = analyze_rgb_curve(
        candidate.rgb_curve,
        contrast=candidate.contrast,
        goal=request.goal,
        question=getattr(request, "question", ""),
        pixels=None,
    )
    curve_changed = candidate.rgb_curve != baseline.rgb_curve
    contrast_stacked_on_curve = (candidate.contrast > baseline.contrast + 1e-6) and not candidate_curve_diag["is_identity"]
    curve_guard_active = curve_changed or contrast_stacked_on_curve
    triggered_curve_issues: list[str] = []
    if curve_changed and "non_monotonic" in candidate_curve_diag["issues"]:
        failed = True
        failed_checks.append("curve_non_monotonic")
        triggered_curve_issues.append("non_monotonic")
        en = (
            f"Proposed RGB curve is non-monotonic (min slope {candidate_curve_diag['min_slope']:.2f}); "
            "tonal inversions break natural brightness ordering."
        )
        zh = (
            f"建议的 RGB 曲线存在非单调反转段（最小斜率 {candidate_curve_diag['min_slope']:.2f}），"
            "会破坏正常明暗顺序，已拦截应用。"
        )
        notices.append((en, zh))
        warnings.append(en)
    if curve_changed and "washed_black" in candidate_curve_diag["issues"]:
        triggered_curve_issues.append("washed_black")
        by = candidate_curve_diag["black_point_y"]
        if candidate_curve_diag["matte_goal_detected"]:
            en = (
                f"Proposed RGB curve black endpoint ({by:.2f}) exceeds the bounded matte range (<= 0.22) "
                "and risks heavily washed shadows."
            )
            zh = f"建议的 RGB 曲线黑位端点（{by:.2f}）已超过柔和胶片雾感上限（<= 0.22），阴影易严重发灰。"
        else:
            en = (
                f"Proposed RGB curve lifts the black endpoint to {by:.2f} (> 0.08) without a faded-film goal, "
                "washing true blacks toward gray."
            )
            zh = f"在未指定胶片雾感目标时，建议的 RGB 曲线将黑位端点抬升至 {by:.2f}（> 0.08），会导致暗部发灰。"
        notices.append((en, zh))
        warnings.append(en)
    if curve_changed and "crushed_shadows" in candidate_curve_diag["issues"]:
        triggered_curve_issues.append("crushed_shadows")
        cx_s = candidate_curve_diag["shadow_crush_x"]
        en = (
            f"Proposed RGB curve crushes shadows near black (output <= 0.01 through input x={cx_s:.2f} > 0.08); "
            "lift the shadow point or anchor [0.0, 0.0]."
        )
        zh = (
            f"建议的 RGB 曲线在暗部出现过长平底死黑（输入 x={cx_s:.2f} > 0.08 时输出仍 <= 0.01），"
            "请适当抬高暗部控制点。"
        )
        notices.append((en, zh))
        warnings.append(en)
    if "steep_midtone_slope" in candidate_curve_diag["issues"] and (
        curve_changed
        or (contrast_stacked_on_curve and candidate_curve_diag["effective_midtone_slope"] > CURVE_EFFECTIVE_SLOPE_THRESHOLD)
    ):
        triggered_curve_issues.append("steep_midtone_slope")
        ms = candidate_curve_diag["midtone_max_slope"]
        es = candidate_curve_diag["effective_midtone_slope"]
        m_all = candidate_curve_diag["max_slope"]
        if ms <= CURVE_MIDTONE_SLOPE_THRESHOLD and es <= CURVE_EFFECTIVE_SLOPE_THRESHOLD and m_all > CURVE_MAX_SLOPE_THRESHOLD:
            en = (
                f"Proposed RGB curve segment slope is steep (max slope {m_all:.2f} > 2.60; midtone {ms:.2f}); "
                "soften the steep shadow/highlight ramp to avoid harsh tonal banding."
            )
            zh = (
                f"建议的 RGB 曲线局部斜率过陡（最大斜率 {m_all:.2f} > 2.60，中间调 {ms:.2f}），"
                "请缓和暗部/亮部过渡斜率以免色调断层。"
            )
        else:
            en = (
                f"Proposed RGB curve midtone slope is steep ({ms:.2f}, effective {es:.2f} with contrast); "
                "soften the S-curve to avoid harsh midtone posterization."
            )
            zh = (
                f"建议的 RGB 曲线中间调斜率过陡（曲线 {ms:.2f}，叠加对比度后等效 {es:.2f}），"
                "请缓和 S 曲线以免中间调断层或过渡生硬。"
            )
        notices.append((en, zh))
        warnings.append(en)
    if curve_changed and candidate_curve_diag["matte_film_intent"] and not triggered_curve_issues:
        by = candidate_curve_diag["black_point_y"]
        notices.append((
            f"RGB curve black lift ({by:.2f}) aligns with your requested faded/matte film look.",
            f"RGB 曲线黑位抬升（{by:.2f}）符合你指定的复古胶片雾感风格。",
        ))

    curve_grounding_doc: dict[str, Any] | None = None
    if curve_guard_active or not candidate_curve_diag["is_identity"]:
        curve_grounding_doc = {
            "curve_changed": bool(curve_changed),
            "status": candidate_curve_diag["status"],
            "issues": list(candidate_curve_diag["issues"]),
            "triggered_issues": list(triggered_curve_issues),
            "black_point_y": candidate_curve_diag["black_point_y"],
            "white_point_y": candidate_curve_diag["white_point_y"],
            "shadow_crush_x": candidate_curve_diag["shadow_crush_x"],
            "highlight_clip_span": candidate_curve_diag["highlight_clip_span"],
            "min_slope": candidate_curve_diag["min_slope"],
            "max_slope": candidate_curve_diag["max_slope"],
            "midtone_max_slope": candidate_curve_diag["midtone_max_slope"],
            "effective_midtone_slope": candidate_curve_diag["effective_midtone_slope"],
            "matte_goal_detected": candidate_curve_diag["matte_goal_detected"],
            "matte_film_intent": candidate_curve_diag["matte_film_intent"],
            "guard_triggered": bool(triggered_curve_issues),
        }

    chroma_changed = (
        candidate.saturation != baseline.saturation
        or candidate.vibrance != baseline.vibrance
        or candidate.color_mixer != baseline.color_mixer
    )
    color_guard_active = bool(
        same_geometry
        and (
            candidate.color_grading != baseline.color_grading
            or candidate.raw_options != baseline.raw_options
            or (
                (not candidate.color_grading.is_identity or candidate.raw_options.wb_mode == "custom")
                and chroma_changed
            )
        )
    )
    color_balance_doc: dict[str, Any] | None = None
    roi_color_balance_doc: dict[str, Any] | None = None
    triggered_cb_issues: list[str] = []
    if same_geometry:
        whole_cb = measure_color_balance_shift(
            after,
            before_pixels=before,
            color_grading=candidate.color_grading,
            before_color_grading=baseline.color_grading,
            raw_options=candidate.raw_options,
            before_raw_options=baseline.raw_options,
            goal=request.goal,
            question=getattr(request, "question", ""),
        )
        skin_chroma_guard_active = bool(
            not color_guard_active
            and chroma_changed
            and whole_cb["skin_protect_intent"]
        )
        whole_cb_issues = (
            list(whole_cb["issues"])
            if color_guard_active
            else (
                ["skin_tone_shift"]
                if skin_chroma_guard_active and "skin_tone_shift" in whole_cb["issues"]
                else []
            )
        )
        if color_guard_active:
            if "wb_grading_conflict" in whole_cb_issues:
                triggered_cb_issues.append("wb_grading_conflict")
                en = (
                    "Custom white balance and 3-way Color Grading midtones push opposite color directions "
                    "(WB/grading conflict); align them instead of canceling casts across stages."
                )
                zh = "自定义白平衡与色彩分级中间调色轮方向相互冲突；请统一调整方向而非跨阶段互相抵消。"
                notices.append((en, zh))
                warnings.append(en)
            if "skin_tone_shift" in whole_cb_issues:
                triggered_cb_issues.append("skin_tone_shift")
                sk = whole_cb["skin_tone"]
                en = (
                    f"Color grading/WB shifts warm skin-tone pixels by Δab={sk['shift_ab']:.1f} "
                    f"(Δa*={sk['delta_a']:+.1f}, Δb*={sk['delta_b']:+.1f}); lower midtone saturation, shift balance, "
                    "or keep blend tighter to shadows/highlights."
                )
                zh = (
                    f"当前色彩分级或白平衡使肤色区域发生明显偏移（Δab={sk['shift_ab']:.1f}，Δa*={sk['delta_a']:+.1f}，"
                    f"Δb*={sk['delta_b']:+.1f}）；请降低中间调饱和度、调节平衡或收紧阴影/高光分区混合。"
                )
                notices.append((en, zh))
                warnings.append(en)
            if "neutral_gray_shift" in whole_cb_issues:
                triggered_cb_issues.append("neutral_gray_shift")
                ng = whole_cb["neutral_gray"]
                en = (
                    f"Neutral-gray anchor tones shifted noticeably (Δab={ng['shift_ab']:.1f}, cast {ng['cast']}); "
                    "keep midtones cleaner or refine white balance so whites and grays stay neutral."
                )
                zh = (
                    f"中性灰参考像素发生明显偏色（Δab={ng['shift_ab']:.1f}，色偏方向 {ng['cast']}）；"
                    "请减少中间调偏色或校准白平衡以保持灰阶纯净。"
                )
                notices.append((en, zh))
                warnings.append(en)
            if "midtone_cast" in whole_cb_issues:
                triggered_cb_issues.append("midtone_cast")
                md = whole_cb["zones"]["midtones"]
                hi_z = whole_cb["zones"]["highlights"]
                sh_z = whole_cb["zones"]["shadows"]
                if whole_cb["cast_overshoot"]:
                    ov_cast = md["cast"] if md["available"] and md["cast"] != "neutral" else whole_cb["dominant_cast"]
                    ov_chroma = md["chroma"] if md["available"] else max(hi_z["chroma"], sh_z["chroma"])
                    en = (
                        f"White balance / grading overshot the prior cast into an opposite cast "
                        f"({ov_cast}, C*={ov_chroma:.1f}); dial back the WB gains toward neutral."
                    )
                    zh = f"白平衡或色彩分级调节过度，出现反向偏色（{ov_cast}，C*={ov_chroma:.1f}）；请适度回调增益。"
                else:
                    en = (
                        f"3-way Color Grading / WB introduces an unintended midtone cast ({md['cast']}, "
                        f"Δab={md['shift_ab']:.1f}, Δa*={md['delta_a']:+.1f}); reduce midtone saturation or adjust balance."
                    )
                    zh = (
                        f"三向色彩分级或白平衡引入了过强中间调色偏（{md['cast']}，Δab={md['shift_ab']:.1f}）；"
                        "请降低中间调饱和度或调整色彩平衡。"
                    )
                notices.append((en, zh))
                warnings.append(en)
        elif skin_chroma_guard_active and "skin_tone_shift" in whole_cb_issues:
            triggered_cb_issues.append("skin_tone_shift")
            sk = whole_cb["skin_tone"]
            en = (
                f"Saturation, vibrance, or Color Mixer shifts warm skin-tone pixels by Δab={sk['shift_ab']:.1f} "
                f"(Δa*={sk['delta_a']:+.1f}, Δb*={sk['delta_b']:+.1f}); dial back chroma or orange/red mixer adjustments "
                "to keep skin tones natural."
            )
            zh = (
                f"饱和度、自然饱和度或混色器使肤色区域发生明显偏移（Δab={sk['shift_ab']:.1f}，Δa*={sk['delta_a']:+.1f}，"
                f"Δb*={sk['delta_b']:+.1f}）；请适度回调饱和度或橙/红混色以保持肤色自然。"
            )
            notices.append((en, zh))
            warnings.append(en)

        if raw_roi is not None:
            from .coach import validate_coach_roi

            roi_box = validate_coach_roi(raw_roi)
            if roi_box is not None:
                rx0, ry0, rx1, ry1 = _roi_pixel_bounds(before.shape, roi_box)
                roi_cb = measure_color_balance_shift(
                    after[ry0:ry1, rx0:rx1],
                    before_pixels=before[ry0:ry1, rx0:rx1],
                    color_grading=candidate.color_grading,
                    before_color_grading=baseline.color_grading,
                    raw_options=candidate.raw_options,
                    before_raw_options=baseline.raw_options,
                    goal=request.goal,
                    question=getattr(request, "question", ""),
                )
                roi_sk = roi_cb["skin_tone"]
                roi_ng = roi_cb["neutral_gray"]
                roi_sk_benign = _is_benign_exposure_skin_shift(
                    roi_sk,
                    candidate.color_grading,
                    candidate.raw_options,
                    skin_protect=roi_cb["skin_protect_intent"],
                    neutral_protect=roi_cb["neutral_protect_intent"],
                    sk_a_lim=2.8,
                )
                roi_sk_bad = bool(
                    (color_guard_active or skin_chroma_guard_active)
                    and roi_sk["available"]
                    and (
                        roi_sk["delta_a"] < -2.8
                        or roi_sk["delta_a"] > 4.2
                        or (roi_sk["shift_ab"] > ROI_SKIN_SHIFT_WARN_AB and not roi_cb["cast_reduced"] and not roi_sk_benign)
                        or (roi_sk["delta_b"] < -ROI_SKIN_SHIFT_WARN_AB and not roi_cb["cast_reduced"])
                    )
                )
                roi_ng_bad = bool(
                    color_guard_active
                    and roi_ng["available"]
                    and (
                        roi_cb["cast_overshoot"]
                        or roi_ng["shift_ab"] > (
                            3.5
                            if roi_cb["neutral_protect_intent"]
                            else (NEUTRAL_SHIFT_CREATIVE_MAX_AB if roi_cb["creative_grade_intent"] else ROI_NEUTRAL_SHIFT_WARN_AB)
                        )
                        or (
                            (not roi_cb["neutral_protect_intent"])
                            and abs(roi_ng["delta_a"]) > (
                                MIDTONE_GREEN_MAGENTA_CREATIVE_MAX_A if roi_cb["creative_grade_intent"] else 4.5
                            )
                        )
                    )
                )
                if roi_sk_bad and "skin_tone_shift" not in triggered_cb_issues:
                    triggered_cb_issues.append("roi_skin_tone_shift")
                    if skin_chroma_guard_active:
                        en = (
                            f"Selected ROI skin tones shift significantly under saturation, vibrance, or Color Mixer "
                            f"(Δab={roi_sk['shift_ab']:.1f}, Δa*={roi_sk['delta_a']:+.1f}); dial back chroma or "
                            "orange/red mixer adjustments to keep skin tones natural."
                        )
                        zh = (
                            f"所选区域（ROI）内肤色在饱和度、自然饱和度或混色器调整下明显偏移（Δab={roi_sk['shift_ab']:.1f}，"
                            f"Δa*={roi_sk['delta_a']:+.1f}）；请适度回调饱和度或橙/红混色以保持肤色自然。"
                        )
                    else:
                        en = (
                            f"Selected ROI skin tones shift significantly (Δab={roi_sk['shift_ab']:.1f}, "
                            f"Δa*={roi_sk['delta_a']:+.1f}); isolate grading away from midtone skin."
                        )
                        zh = (
                            f"所选区域（ROI）内肤色明显偏色（Δab={roi_sk['shift_ab']:.1f}，Δa*={roi_sk['delta_a']:+.1f}）；"
                            "请减少对中间调肤色的染色。"
                        )
                    notices.append((en, zh))
                    warnings.append(en)
                if roi_ng_bad and "neutral_gray_shift" not in triggered_cb_issues:
                    triggered_cb_issues.append("roi_neutral_gray_shift")
                    en = (
                        f"Selected ROI neutral tones shift significantly (Δab={roi_ng['shift_ab']:.1f}, "
                        f"cast {roi_ng['cast']}); keep ROI neutrals clean."
                    )
                    zh = (
                        f"所选区域（ROI）内中性灰明显偏色（Δab={roi_ng['shift_ab']:.1f}，{roi_ng['cast']}）；"
                        "请保持局部灰阶纯净。"
                    )
                    notices.append((en, zh))
                    warnings.append(en)
                roi_color_balance_doc = {
                    "color_balance_kind": roi_cb["color_balance_kind"],
                    "dominant_cast": roi_cb["dominant_cast"],
                    "neutral_shift_ab": roi_ng.get("shift_ab", 0.0),
                    "skin_shift_ab": roi_sk.get("shift_ab", 0.0),
                    "midtone_shift_ab": roi_cb["zones"]["midtones"].get("shift_ab", 0.0),
                    "neutral_gray_available": bool(roi_ng["available"]),
                    "skin_tone_available": bool(roi_sk["available"]),
                }

        if color_guard_active and whole_cb["creative_grade_intent"] and not triggered_cb_issues:
            notices.append((
                f"3-way color grading ({whole_cb['dominant_cast'].replace('_', ' ')}) aligns with your creative look while keeping neutral/skin balance controlled.",
                f"三向色彩分级（{whole_cb['dominant_cast'].replace('_', ' ')}）符合指定创意风格，且未明显破坏中性灰或肤色平衡。",
            ))

        if color_guard_active or triggered_cb_issues or whole_cb["color_balance_kind"] != "neutral":
            color_balance_doc = {
                "color_balance_changed": bool(color_guard_active),
                "color_balance_kind": whole_cb["color_balance_kind"],
                "dominant_cast": whole_cb["dominant_cast"],
                "issues": list(whole_cb_issues),
                "triggered_issues": list(triggered_cb_issues),
                "guard_triggered": bool(triggered_cb_issues),
                "creative_grade_intent": bool(whole_cb["creative_grade_intent"]),
                "neutral_protect_intent": bool(whole_cb["neutral_protect_intent"]),
                "skin_protect_intent": bool(whole_cb["skin_protect_intent"]),
                "cast_reduced": bool(whole_cb["cast_reduced"]),
                "cast_overshoot": bool(whole_cb["cast_overshoot"]),
                "wb_grading_interaction": str(whole_cb["wb_grading_interaction"]["interaction_kind"]),
                "shadow_cast": whole_cb["zones"]["shadows"]["cast"],
                "midtone_cast": whole_cb["zones"]["midtones"]["cast"],
                "highlight_cast": whole_cb["zones"]["highlights"]["cast"],
                "midtone_chroma": whole_cb["zones"]["midtones"]["chroma"],
                "midtone_shift_ab": whole_cb["zones"]["midtones"].get("shift_ab", 0.0),
                "neutral_chroma": whole_cb["neutral_gray"]["chroma"],
                "neutral_shift_ab": whole_cb["neutral_gray"].get("shift_ab", 0.0),
                "skin_shift_ab": whole_cb["skin_tone"].get("shift_ab", 0.0),
            }

    shadow_grounding_doc = {
        "whole_kind": right_clip["shadow_crush_kind"],
        "before_whole_kind": left_clip["shadow_crush_kind"],
        "shadow_chromatic_tone": right_clip["shadow_chromatic_tone"],
        "chromatic_shadow_only": bool(chromatic_shadow_only and not shadow_warning_triggered),
        "moody_shadow_intent": bool(moody_shadow_intent),
        "guard_triggered": bool(shadow_warning_triggered),
        "triggered_issues": list(triggered_shadow_issues),
        "all_channels_floor_delta": round(all_floor_delta, 5) if all_floor_delta is not None else None,
        "dual_channel_floor_delta": round(dual_floor_delta, 5) if dual_floor_delta is not None else None,
        "single_channel_floor_delta": round(single_floor_delta, 5) if single_floor_delta is not None else None,
        "all_channels_near_floor_delta": round(near_floor_delta, 5) if near_floor_delta is not None else None,
        "after_black_percent": round(right_clip["all_channels_floor_fraction"] * 100.0, 2),
        "after_any_black_percent": round(right_clip["any_channel_floor_fraction"] * 100.0, 2),
        "after_all_near_black_percent": round(right_clip["all_channels_near_floor_fraction"] * 100.0, 2),
        "crushed_shadow_channels": list(right_clip["crushed_shadow_channels"]),
        "surviving_shadow_channels": list(right_clip["surviving_shadow_channels"]),
    }

    metrics_delta = {
        "can_apply": not failed,
        "same_geometry": same_geometry,
        "whole_luminance_delta": round(whole_luma_delta, 5) if whole_luma_delta is not None else None,
        "ceiling_delta": round(ceiling_delta, 5) if ceiling_delta is not None else None,
        "all_channels_ceiling_delta": round(all_ceil_delta, 5) if all_ceil_delta is not None else None,
        "dual_channel_ceiling_delta": round(dual_ceil_delta, 5) if dual_ceil_delta is not None else None,
        "single_channel_ceiling_delta": round(single_ceil_delta, 5) if single_ceil_delta is not None else None,
        "floor_delta": round(floor_delta, 5) if floor_delta is not None else None,
        "all_channels_floor_delta": round(all_floor_delta, 5) if all_floor_delta is not None else None,
        "dual_channel_floor_delta": round(dual_floor_delta, 5) if dual_floor_delta is not None else None,
        "single_channel_floor_delta": round(single_floor_delta, 5) if single_floor_delta is not None else None,
        "all_channels_near_floor_delta": round(near_floor_delta, 5) if near_floor_delta is not None else None,
        "highlight_clip_kind": right_clip["highlight_clip_kind"],
        "before_highlight_clip_kind": left_clip["highlight_clip_kind"],
        "chromatic_ceiling_only": bool(chromatic_ceiling_only),
        "shadow_crush_kind": right_clip["shadow_crush_kind"],
        "before_shadow_crush_kind": left_clip["shadow_crush_kind"],
        "shadow_chromatic_tone": right_clip["shadow_chromatic_tone"],
        "chromatic_shadow_only": bool(chromatic_shadow_only and not shadow_warning_triggered),
        "moody_shadow_intent": bool(moody_shadow_intent),
        "shadow_grounding": shadow_grounding_doc,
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
            "before_any_black_percent": round(left_clip["any_channel_floor_fraction"] * 100.0, 2),
            "after_any_black_percent": round(right_clip["any_channel_floor_fraction"] * 100.0, 2),
            "before_all_near_black_percent": round(left_clip["all_channels_near_floor_fraction"] * 100.0, 2),
            "after_all_near_black_percent": round(right_clip["all_channels_near_floor_fraction"] * 100.0, 2),
            "crushed_shadow_channels": list(right_clip["crushed_shadow_channels"]),
            "surviving_shadow_channels": list(right_clip["surviving_shadow_channels"]),
        },
        "failed_checks": failed_checks,
        "warnings": warnings,
    }
    if roi_direction is not None:
        metrics_delta["roi_direction"] = roi_direction
    if requested_roi_direction is not None:
        metrics_delta["requested_roi_direction"] = requested_roi_direction
    if foreground_conflict is not None:
        metrics_delta["selected_region_foreground_conflict"] = foreground_conflict.to_dict()
    if roi_clipping_doc is not None:
        metrics_delta["roi_clipping"] = roi_clipping_doc
    if roi_shadow_crush_doc is not None:
        metrics_delta["roi_shadow_crush"] = roi_shadow_crush_doc
    if curve_grounding_doc is not None:
        metrics_delta["curve_grounding"] = curve_grounding_doc
    if color_balance_doc is not None:
        metrics_delta["color_balance_grounding"] = color_balance_doc
    if roi_color_balance_doc is not None:
        metrics_delta["roi_color_balance"] = roi_color_balance_doc
    if mask_stack_doc is not None:
        metrics_delta["mask_stack_grounding"] = mask_stack_doc
    if roi_mask_stack_doc is not None:
        metrics_delta["roi_mask_stack"] = roi_mask_stack_doc
    prelim_report = AgentReport("blocked" if failed else "review", not failed,
                                tuple(results), tuple(notices), trace, before, after,
                                warnings=tuple(warnings),
                                foreground_conflict=foreground_conflict)
    trial_score = score_trial_candidate(
        prelim_report,
        metrics_delta,
        plan=plan,
        goal=request.goal,
        question=getattr(request, "question", ""),
    )
    report = replace(prelim_report, score=trial_score, roi=getattr(request, "roi", None),
                     source_size=request.source_size, detail_inspected=allow_detail, corner_inspected=ca_allowed)
    metrics_delta["score"] = trial_score.to_dict()
    return report, metrics_delta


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
