"""Mock v2 grounding & fault-recovery transport handlers for agent evaluation."""
from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

from .agent_eval_fixtures import (
    EvalScenario,
    _extract_tool_response,
    _feedback_payload,
    _gemini_text,
    _gemini_tool,
    _ollama_eval_final,
    _ollama_eval_tool,
    _workflow_doc,
)


def _v2_vlm_fault_recovery(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "flt_01":
        if n == 1:
            inline_txt = (
                "<think>Inspecting hue zones first.</think>\n"
                "<tool_call>{\"name\": \"functions.analyze_color_zones\", "
                "\"arguments\": \"```json\\n{\\\"region\\\": \\\"whole\\\"}\\n```\"}</tool_call>"
            )
            return 200, json.dumps({
                "done": True,
                "done_reason": "stop",
                "message": {"role": "assistant", "content": inline_txt},
                "prompt_eval_count": 210,
                "eval_count": 38,
                "total_duration": 150_000_000,
                "eval_duration": 110_000_000,
            }).encode()
        if n == 2:
            tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
            if not tool_msgs or tool_msgs[-1].get("tool_name") != "analyze_color_zones":
                raise AssertionError("Expected normalized analyze_color_zones tool output in Turn 2.")
            return 200, _ollama_eval_tool("analyze_color_zones", {"region": "whole"}, "flt_dup")
        if n == 3:
            tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
            if not tool_msgs or "repeated_tool_call" not in tool_msgs[-1]["content"]:
                raise AssertionError("Expected repeated_tool_call block in Turn 3.")
            acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.35}]
            wf = _workflow_doc("recommend", "Lift dark midtones safely.", "mean_luminance", "increase")
            return 200, _ollama_eval_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf}, "flt_ok")
        acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.35}]
        wf = _workflow_doc("recommend", "Lift dark midtones safely.", "mean_luminance", "increase")
        return 200, _ollama_eval_final(_feedback_payload(acts, wf))
    if sc.id == "flt_02":
        if n == 1:
            bad_mask = {
                "operation": "create_mask",
                "kind": "linear",
                "name": "Pixel Coords",
                "start": [420, 120],
                "end": [900, 540],
                "exposure_ev": -0.35,
                "warmth": 0.0,
                "highlights": -0.2,
                "shadows": 0.0,
                "inverted": False,
                "angle": 0.0,
                "feather": 0.0,
                "luma_min": 0.0,
                "luma_max": 1.0,
                "luma_feather": 0.15,
                "edge_aware": False,
            }
            wf = _workflow_doc("recommend", "Probe pixel-coordinate mask guard.", "visual", "visual")
            return 200, _ollama_eval_tool("propose_and_preview_trial", {"actions": [bad_mask], "workflow": wf}, "flt_mb1")
        if n == 2:
            tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
            if not tool_msgs or "mask_bounds" not in tool_msgs[-1]["content"]:
                raise AssertionError("Expected mask_bounds rejection in Turn 2.")
            mild_mask = {
                "operation": "create_mask",
                "kind": "linear",
                "name": "Clamped Sky",
                "start": [-0.08, 0.04],
                "end": [1.06, 0.52],
                "exposure_ev": -0.35,
                "warmth": 0.0,
                "highlights": -0.2,
                "shadows": 0.0,
                "inverted": False,
                "angle": 12.0,
                "feather": 0.0,
                "luma_min": 0.65,
                "luma_max": 0.20,
                "luma_feather": 0.15,
                "edge_aware": False,
            }
            wf = _workflow_doc("recommend", "Apply normalized bounded linear sky gradient.", "visual", "visual")
            return 200, _ollama_eval_tool("propose_and_preview_trial", {"actions": [mild_mask], "workflow": wf}, "flt_mb2")
        tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
        parsed_tool = json.loads(tool_msgs[-1]["content"]) if tool_msgs else {}
        coerced = parsed_tool.get("coerced_actions")
        if not coerced or not parsed_tool.get("mask_coercions"):
            raise AssertionError(f"Expected coerced_actions and mask_coercions in Turn 3: {parsed_tool}")
        wf = _workflow_doc("recommend", "Apply coerced normalized sky gradient.", "visual", "visual")
        return 200, _ollama_eval_final(_feedback_payload(coerced, wf))
    # flt_03: +0.40 -> -0.35 -> +0.85 oscillation guard forces final convergence
    if n == 1:
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}],
            "workflow": _workflow_doc("recommend", "Balanced lift.", "mean_luminance", "increase"),
        })
    if n == 2:
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": [{"operation": "add", "parameter": "exposure_ev", "value": -0.35}],
            "workflow": _workflow_doc("recommend", "Oscillate darker.", "mean_luminance", "increase"),
        })
    if n == 3:
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.85}],
            "workflow": _workflow_doc("recommend", "Oscillate brighter.", "mean_luminance", "increase"),
        })
    if "tools" in doc:
        raise AssertionError("Expected forced finalization (no tools) after oscillation detected.")
    return 200, _gemini_text(_feedback_payload(
        [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}],
        _workflow_doc("recommend", "Converge cleanly to strongest Trial #1.", "mean_luminance", "increase"),
    ))


def _v2_candidate_steering(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if n == 1:
        ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
        cref = ctx_doc.get("candidate_refinement")
        if not isinstance(cref, dict) or cref.get("steer_id") != sc.steer_id:
            raise AssertionError(f"Expected candidate_refinement in Turn 1 context for {sc.id}: {cref}")
        if sc.id == "str_01":
            bad_acts = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                {"operation": "set", "parameter": "highlights", "value": -0.45},
                {"operation": "set", "parameter": "contrast", "value": 0.15},
                {"operation": "set", "parameter": "vibrance", "value": 0.22},
                {"operation": "set", "parameter": "saturation", "value": 1.32},
            ]
            wf = _workflow_doc("recommend", "Refine highlight nuance on Trial #2.", "visual", "visual")
        elif sc.id == "str_02":
            bad_acts = [
                {"operation": "set", "parameter": "contrast", "value": 0.12},
                {
                    "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                    "start": [0.28, 0.28], "end": [0.72, 0.72],
                    "exposure_ev": 0.35, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
                    "inverted": False, "angle": 0.0, "feather": 0.88,
                    "luma_min": 0.0, "luma_max": 0.65, "luma_feather": 0.10, "edge_aware": True,
                },
            ]
            wf = _workflow_doc("recommend", "Tighten subject mask feather.", "visual", "visual")
        else:
            bad_acts = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.15},
                {"operation": "set", "parameter": "shadows", "value": 0.22},
                {"operation": "set", "parameter": "contrast", "value": 0.20},
                {"operation": "set", "parameter": "vibrance", "value": 0.05},
                {"operation": "set", "parameter": "saturation", "value": 1.12},
            ]
            wf = _workflow_doc("recommend", "Refine light while keeping candidate colors.", "visual", "visual")
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": bad_acts, "workflow": wf})
    if n == 2:
        t_resp = _extract_tool_response(doc, "propose_and_preview_trial")
        drift_fb = (t_resp or {}).get("steering_drift") or {}
        if drift_fb.get("within_scope") is not False:
            raise AssertionError(f"Expected steering_drift flag on Turn 1 trial for {sc.id}: {t_resp}")
        if sc.id == "str_01":
            good_acts = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                {"operation": "set", "parameter": "highlights", "value": -0.45},
                {"operation": "set", "parameter": "whites", "value": -0.18},
                {"operation": "set", "parameter": "contrast", "value": 0.15},
                {"operation": "set", "parameter": "vibrance", "value": 0.22},
            ]
            wf = _workflow_doc("recommend", "Refine highlights & whites while preserving candidate color/contrast.", "visual", "visual")
        elif sc.id == "str_02":
            good_acts = [
                {"operation": "set", "parameter": "contrast", "value": 0.12},
                {
                    "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                    "start": [0.28, 0.28], "end": [0.72, 0.72],
                    "exposure_ev": 0.35, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
                    "inverted": False, "angle": 0.0, "feather": 0.38,
                    "luma_min": 0.0, "luma_max": 0.65, "luma_feather": 0.10, "edge_aware": True,
                },
            ]
            wf = _workflow_doc("recommend", "Reduce radial mask feather from 0.75 to 0.38 only.", "visual", "visual")
        else:
            good_acts = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.15},
                {"operation": "set", "parameter": "shadows", "value": 0.22},
                {"operation": "set", "parameter": "contrast", "value": 0.20},
                {"operation": "set", "parameter": "vibrance", "value": 0.25},
                {"operation": "set", "parameter": "saturation", "value": 1.12},
            ]
            wf = _workflow_doc("recommend", "Lift shadows & trim exposure while preserving Vibrance +0.25 and Saturation 1.12.", "visual", "visual")
        step_state["rig_actions"] = good_acts
        step_state["rig_checks"] = wf
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": good_acts, "workflow": wf})
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


def _v2_trajectory_style_guard(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "traj_01":
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            traj = ctx_doc.get("session_edit_trajectory") or {}
            if "exposure_ev" not in (traj.get("overcooking_risks") or ()) or "saturation" not in (traj.get("overcooking_risks") or ()):
                raise AssertionError(f"Expected escalation overcooking_risks in traj_01 context: {traj}")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 1.95},
                    {"operation": "set", "parameter": "saturation", "value": 1.65},
                ],
                "workflow": _workflow_doc("recommend", "Push exposure and saturation even further.", "visual", "visual"),
            })
        if n == 2:
            trial_resp = _extract_tool_response(doc, "propose_and_preview_trial") or {}
            tg = trial_resp.get("trajectory_guard") or {}
            reasons = (trial_resp.get("reflexion") or {}).get("reasons") or ()
            if tg.get("within_guard") is not False or "trajectory_overcooking" not in reasons:
                raise AssertionError(f"Expected trajectory_overcooking reflexion in traj_01: {trial_resp}")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 1.30},
                    {"operation": "set", "parameter": "saturation", "value": 1.30},
                ],
                "workflow": _workflow_doc("recommend", "Pull back slightly from escalated exposure and saturation.", "visual", "visual"),
            })
        return 200, _gemini_text(_feedback_payload(
            [
                {"operation": "set", "parameter": "exposure_ev", "value": 1.30},
                {"operation": "set", "parameter": "saturation", "value": 1.30},
            ],
            _workflow_doc("recommend", "Pull back slightly from escalated exposure and saturation.", "visual", "visual"),
        ))
    if sc.id == "traj_02":
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            traj = ctx_doc.get("session_edit_trajectory") or {}
            if "contrast" not in (traj.get("reversing_parameters") or ()):
                raise AssertionError(f"Expected reversing_parameters contrast in traj_02 context: {traj}")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "contrast", "value": -0.20}],
                "workflow": _workflow_doc("recommend", "Flip contrast negative again.", "visual", "visual"),
            })
        trial_resp = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        tg = trial_resp.get("trajectory_guard") or {}
        if tg.get("within_guard") is not False or "contrast" not in (tg.get("reversal_violations") or ()):
            raise AssertionError(f"Expected contrast reversal_violations in traj_02: {trial_resp}")
        return 200, _gemini_text(_feedback_payload(
            [],
            _workflow_doc("stop", "Stop adjusting contrast after repeated reversals.", "visual", "visual"),
            answer="Contrast has already reversed across recent turns; keeping current contrast without another flip avoids whipsawing.",
        ))
    if sc.id == "traj_03":
        # traj_03: opt-in cross-photo style drift reflexion & repair
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            if "Typical applied range" not in str(ctx_doc.get("user_style_preferences") or ""):
                raise AssertionError("Expected learned quantitative style range in traj_03 user_style_preferences.")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "contrast", "value": 0.55},
                    {"operation": "set", "parameter": "saturation", "value": 1.60},
                ],
                "workflow": _workflow_doc("recommend", "Apply dramatic high-saturation grade.", "visual", "visual"),
            })
        if n == 2:
            trial_resp = _extract_tool_response(doc, "propose_and_preview_trial") or {}
            tg = trial_resp.get("trajectory_guard") or {}
            reasons = (trial_resp.get("reflexion") or {}).get("reasons") or ()
            if tg.get("within_guard") is not False or "cross_photo_style_drift" not in reasons:
                raise AssertionError(f"Expected cross_photo_style_drift reflexion in traj_03: {trial_resp}")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.22},
                    {"operation": "set", "parameter": "contrast", "value": 0.10},
                    {"operation": "set", "parameter": "vibrance", "value": 0.14},
                ],
                "workflow": _workflow_doc("recommend", "Align gentle portrait light within user's subtle style profile.", "mean_luminance", "increase"),
            })
        return 200, _gemini_text(_feedback_payload(
            [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.22},
                {"operation": "set", "parameter": "contrast", "value": 0.10},
                {"operation": "set", "parameter": "vibrance", "value": 0.14},
            ],
            _workflow_doc("recommend", "Align gentle portrait light within user's subtle style profile.", "mean_luminance", "increase"),
        ))
    if sc.id == "traj_04":
        # traj_04: positive B&W high-contrast creative override must NOT false-trigger style drift
        acts_bw = [
            {"operation": "set", "parameter": "contrast", "value": 0.55},
            {"operation": "set", "parameter": "saturation", "value": 0.0},
        ]
        if n == 1:
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": acts_bw,
                "workflow": _workflow_doc("recommend", "Apply user-requested high-contrast black and white look.", "visual", "visual"),
            })
        trial_resp = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        tg = trial_resp.get("trajectory_guard") or {}
        if tg.get("within_guard") is not True or tg.get("style_drift_parameters"):
            raise AssertionError(f"False style drift alarm on explicit B&W creative override in traj_04: {trial_resp}")
        return 200, _gemini_text(_feedback_payload(
            acts_bw,
            _workflow_doc("recommend", "Apply user-requested high-contrast black and white look.", "visual", "visual"),
        ))
    # traj_05: same-side pullback (1.60 -> 1.25) clean in digest; negated 'not too vivid / 不要太鲜艳' still catches drift
    if n == 1:
        ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
        traj = ctx_doc.get("session_edit_trajectory") or {}
        if "exposure_ev" in (traj.get("overcooking_risks") or ()) or "exposure_ev" in (traj.get("reversing_parameters") or ()):
            raise AssertionError(f"Same-side pullback falsely flagged in traj_05 trajectory context: {traj}")
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": [
                {"operation": "set", "parameter": "exposure_ev", "value": 1.25},
                {"operation": "set", "parameter": "contrast", "value": 0.55},
                {"operation": "set", "parameter": "saturation", "value": 1.60},
            ],
            "workflow": _workflow_doc("recommend", "Push contrast and saturation strongly.", "visual", "visual"),
        })
    if n == 2:
        trial_resp = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        tg = trial_resp.get("trajectory_guard") or {}
        reasons = (trial_resp.get("reflexion") or {}).get("reasons") or ()
        if (
            tg.get("within_guard") is not False
            or "cross_photo_style_drift" not in reasons
            or not {"contrast", "saturation"} <= set(tg.get("style_drift_parameters") or ())
        ):
            raise AssertionError(f"Negated creative override leaked or failed to trigger in traj_05: {trial_resp}")
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": [
                {"operation": "set", "parameter": "exposure_ev", "value": 1.10},
                {"operation": "set", "parameter": "contrast", "value": 0.09},
                {"operation": "set", "parameter": "saturation", "value": 1.04},
            ],
            "workflow": _workflow_doc("recommend", "Keep natural colors and pull back exposure smoothly.", "visual", "visual"),
        })
    return 200, _gemini_text(_feedback_payload(
        [
            {"operation": "set", "parameter": "exposure_ev", "value": 1.10},
            {"operation": "set", "parameter": "contrast", "value": 0.09},
            {"operation": "set", "parameter": "saturation", "value": 1.04},
        ],
        _workflow_doc("recommend", "Keep natural colors and pull back exposure smoothly.", "visual", "visual"),
    ))


def _v2_context_budget(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "ctx_01":
        if n == 1:
            if doc["options"]["num_ctx"] < 24576:
                raise AssertionError(f"Expected >= 24576 num_ctx for 768x512 Ollama tool turn, got {doc['options']['num_ctx']}")
            return 200, _ollama_eval_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 256}, "ctx01_1")
        if n == 2:
            return 200, _ollama_eval_tool("propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.30}],
                "workflow": _workflow_doc("recommend", "Balance midtones on high-res scene.", "mean_luminance", "increase"),
            }, "ctx01_2")
        return 200, _ollama_eval_final(_feedback_payload(
            [{"operation": "add", "parameter": "exposure_ev", "value": 0.30}],
            _workflow_doc("recommend", "Balance midtones on high-res scene.", "mean_luminance", "increase"),
            answer="Applied balanced +0.30 EV lift cleanly.",
        ))
    if sc.id == "ctx_02":
        if n == 1:
            return 200, json.dumps({
                "done": True,
                "done_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": "PRIVATE_CTX02_THINKING",
                    "tool_calls": [
                        {"id": "ctx02_diag", "function": {"name": "inspect_region_diagnostics", "arguments": {"box": [0.15, 0.15, 0.85, 0.85], "include_overlay": True}}},
                        {"id": "ctx02_crop1", "function": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}}},
                    ],
                },
                "prompt_eval_count": 260, "eval_count": 48,
                "total_duration": 180_000_000, "eval_duration": 120_000_000,
            }).encode()
        if n == 2:
            return 200, _ollama_eval_tool("propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.25}],
                "workflow": _workflow_doc("recommend", "Initial tonal lift trial.", "mean_luminance", "increase"),
            }, "ctx02_t1")
        if n == 3:
            return 200, _ollama_eval_tool("inspect_region_100pct", {"x_norm": 0.1, "y_norm": 0.1, "size_px": 128}, "ctx02_crop2")
        if n == 4:
            return 200, _ollama_eval_tool("propose_and_preview_trial", {
                "actions": [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                    {"operation": "set", "parameter": "contrast", "value": 0.10},
                ],
                "workflow": _workflow_doc("recommend", "Refined lift and gentle contrast.", "mean_luminance", "increase"),
            }, "ctx02_t2")
        payload_txt = json.dumps(doc)
        if "compacted_images" not in payload_txt or "compacted_payload" not in payload_txt:
            raise AssertionError("Expected both compacted_images and compacted_payload in ctx_02 Turn 5.")
        return 200, _ollama_eval_final(_feedback_payload(
            [
                {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                {"operation": "set", "parameter": "contrast", "value": 0.10},
            ],
            _workflow_doc("recommend", "Refined lift and gentle contrast.", "mean_luminance", "increase"),
            answer="Applied refined exposure and contrast after diagnostics and compaction.",
        ))
    # ctx_03: Gemini bilingual CJK context budget check
    if n == 1:
        return 200, _gemini_tool("analyze_color_zones", {"region": "whole"})
    return 200, _gemini_text(_feedback_payload(
        [],
        _workflow_doc("stop", "Backlit contrast is already balanced without edits.", "visual", "visual"),
        answer="当前逆光影调均衡，无需修改。",
    ))


def _v2_channel_clipping_grounding(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if n == 1:
        ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
        app_ev = ctx_doc.get("application_evidence") or {}
        hc = app_ev.get("histogram_clipping") or {}
        roi_hc = app_ev.get("roi_histogram_clipping") or {}
        if "all_white_percent" not in hc or "all_white_percent" not in roi_hc:
            raise AssertionError(f"Expected histogram_clipping & roi_histogram_clipping in Turn 1: {app_ev}")
        return 200, _gemini_tool("inspect_region_diagnostics", {})
    if n == 2:
        diag_resp = _extract_tool_response(doc, "inspect_region_diagnostics")
        cc = (diag_resp or {}).get("channel_clipping") or {}
        hp = cc.get("histogram_percent") or {}
        if "all_white_percent" not in hp or "highlight_clip_kind" not in cc:
            raise AssertionError(f"Expected channel_clipping.histogram_percent & highlight_clip_kind: {diag_resp}")
        if sc.id == "clip_01":
            if cc.get("highlight_clip_kind") != "single_channel" or cc.get("all_channels_ceiling_fraction") != 0.0:
                raise AssertionError(f"Expected single_channel sunset ROI in clip_01: {cc}")
            acts = [
                {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
                {"operation": "set", "parameter": "shadows", "value": 0.25},
            ]
            wf = _workflow_doc("recommend", "Lift shadows cleanly without darkening single-channel sunset sky.", "mean_luminance", "increase")
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        if sc.id == "clip_02":
            if cc.get("highlight_clip_kind") != "none":
                raise AssertionError(f"Expected unclipped cloud before Trial #1 in clip_02: {cc}")
            acts = [{"operation": "add", "parameter": "exposure_ev", "value": 1.60}]
            wf = _workflow_doc("recommend", "Test aggressive lift on bright scene.", "mean_luminance", "increase")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        # clip_03: blue neon single-channel B=255 -> stop cleanly without darkening
        if (
            cc.get("highlight_clip_kind") != "single_channel"
            or cc.get("clipped_channels") != ["b"]
            or cc.get("surviving_texture_channels") != ["r", "g"]
            or hp.get("all_white_percent") != 0.0
        ):
            raise AssertionError(f"Expected B-only single_channel clipping with R/G texture in clip_03: {cc}")
        return 200, _gemini_text(_feedback_payload(
            [],
            _workflow_doc("stop", "Blue neon saturates B only while R/G retain texture; keep intact.", "visual", "visual"),
            answer="The selected blue neon sign only saturates the Blue channel (all-channel white 0.0%); Red and Green retain texture, so no darkening is needed.",
        ))
    trial_resp = _extract_tool_response(doc, "propose_and_preview_trial")
    if sc.id == "clip_01":
        md = (trial_resp or {}).get("metrics_delta") or {}
        reflex = (trial_resp or {}).get("reflexion") or {}
        if (
            not md.get("chromatic_ceiling_only")
            or md.get("warnings")
            or reflex.get("needs_repair") is not False
            or reflex.get("clipping_grounding") != "chromatic_ceiling_only"
            or (md.get("score") or {}).get("clipping_penalty", 99.0) >= 2.0
        ):
            raise AssertionError(f"Expected grounded single-channel sunset pass in clip_01: {trial_resp}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
    if n == 3:
        md1 = (trial_resp or {}).get("metrics_delta") or {}
        reflex1 = (trial_resp or {}).get("reflexion") or {}
        if (
            not reflex1.get("needs_repair")
            or (md1.get("all_channels_ceiling_delta") or 0.0) <= 0.01
            or (md1.get("score") or {}).get("clipping_penalty", 0.0) < 12.0
        ):
            raise AssertionError(f"Expected neutral ROI cloud blowout warning in clip_02 Trial #1: {trial_resp}")
        acts2 = [
            {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
            {"operation": "set", "parameter": "highlights", "value": -0.45},
        ]
        wf2 = _workflow_doc("recommend", "Lift midtones while pulling back neutral cloud highlights.", "mean_luminance", "increase")
        step_state["rig_actions"] = acts2
        step_state["rig_checks"] = wf2
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
    md2 = (trial_resp or {}).get("metrics_delta") or {}
    reflex2 = (trial_resp or {}).get("reflexion") or {}
    if md2.get("warnings") or reflex2.get("needs_repair") is not False:
        raise AssertionError(f"Expected clean repaired Trial #2 in clip_02: {trial_resp}")
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


def _v2_curve_tonal_grounding(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "crv_01":
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            cd = (ctx_doc.get("application_evidence") or {}).get("curve_diagnostics") or {}
            if cd.get("status") != "identity":
                raise AssertionError(f"Expected identity curve_diagnostics in crv_01 Turn 1: {cd}")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [{"operation": "set_curve", "points": [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]]}],
                "workflow": _workflow_doc("recommend", "Lift curve contrast with raised black point.", "visual", "visual"),
            })
        if n == 2:
            tr1 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
            cg1 = (tr1.get("metrics_delta") or {}).get("curve_grounding") or {}
            ref1 = tr1.get("reflexion") or {}
            sc1 = (tr1.get("score") or {}).get("curve_penalty", 0.0)
            if (
                cg1.get("status") != "washed_black"
                or cg1.get("guard_triggered") is not True
                or ref1.get("needs_repair") is not True
                or ref1.get("curve_grounding") != "washed_black"
                or sc1 < 14.0
            ):
                raise AssertionError(f"Expected washed_black guard & penalty in crv_01 Trial #1: {tr1}")
            acts = [{"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.22], [0.75, 0.78], [1.0, 1.0]]}]
            wf = _workflow_doc("recommend", "Anchor black point at [0,0] with clean S-curve.", "visual", "visual")
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        tr2 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if (tr2.get("reflexion") or {}).get("needs_repair") is not False:
            raise AssertionError(f"Expected clean repaired Trial #2 in crv_01: {tr2}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    if sc.id == "crv_02":
        if n == 1:
            acts = [{"operation": "set_curve", "points": [[0.0, 0.11], [0.25, 0.26], [0.75, 0.76], [1.0, 0.96]]}]
            wf = _workflow_doc("recommend", "Apply gentle faded film matte black lift.", "visual", "visual")
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        tr1 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        md1 = tr1.get("metrics_delta") or {}
        cg1 = md1.get("curve_grounding") or {}
        ref1 = tr1.get("reflexion") or {}
        if (
            cg1.get("matte_film_intent") is not True
            or cg1.get("guard_triggered") is not False
            or md1.get("warnings")
            or (md1.get("score") or {}).get("curve_penalty", 99.0) != 0.0
            or ref1.get("needs_repair") is not False
            or ref1.get("curve_grounding") != "matte_film_intent"
        ):
            raise AssertionError(f"Expected matte_film_intent clean pass in crv_02: {tr1}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    if sc.id == "crv_03":
        if n == 1:
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [{"operation": "set_curve", "points": [[0.0, 0.0], [0.35, 0.55], [0.65, 0.45], [1.0, 1.0]]}],
                "workflow": _workflow_doc("recommend", "Aggressive experimental curve.", "visual", "visual"),
            })
        if n == 2:
            tr1 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
            md1 = tr1.get("metrics_delta") or {}
            if tr1.get("can_apply") is not False or "curve_non_monotonic" not in (md1.get("failed_checks") or ()):
                raise AssertionError(f"Expected non_monotonic hard block in crv_03 Trial #1: {tr1}")
            return 200, _gemini_tool("propose_and_preview_trial", {
                "actions": [{"operation": "set_curve", "points": [[0.0, 0.0], [0.32, 0.10], [0.68, 0.92], [1.0, 1.0]]}],
                "workflow": _workflow_doc("recommend", "Steep monotonic midtone S-curve.", "visual", "visual"),
            })
        if n == 3:
            tr2 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
            ref2 = tr2.get("reflexion") or {}
            cg2 = (tr2.get("metrics_delta") or {}).get("curve_grounding") or {}
            if (
                cg2.get("status") != "steep_midtone_slope"
                or ref2.get("needs_repair") is not True
                or ref2.get("curve_grounding") != "steep_midtone_slope"
                or (tr2.get("score") or {}).get("curve_penalty", 0.0) < 12.0
            ):
                raise AssertionError(f"Expected steep_midtone_slope warning in crv_03 Trial #2: {tr2}")
            acts = [{"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.20], [0.75, 0.80], [1.0, 1.0]]}]
            wf = _workflow_doc("recommend", "Balanced midtone S-curve with gentle slope.", "visual", "visual")
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    # crv_04: pre-existing washed_black baseline + crushed_shadows repair + MCP parity
    if n == 1:
        ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
        cd = (ctx_doc.get("application_evidence") or {}).get("curve_diagnostics") or {}
        if cd.get("status") != "washed_black" or abs(float(cd.get("black_point_y", 0.0)) - 0.13) > 1e-4:
            raise AssertionError(f"Expected washed_black baseline curve_diagnostics in crv_04: {cd}")
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": [{"operation": "set_curve", "points": [[0.0, 0.0], [0.18, 0.0], [0.55, 0.55], [1.0, 1.0]]}],
            "workflow": _workflow_doc("recommend", "Pull black floor down aggressively.", "visual", "visual"),
        })
    if n == 2:
        tr1 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        cg1 = (tr1.get("metrics_delta") or {}).get("curve_grounding") or {}
        ref1 = tr1.get("reflexion") or {}
        if (
            cg1.get("status") != "crushed_shadows"
            or cg1.get("shadow_crush_x", 0.0) < 0.18
            or ref1.get("curve_grounding") != "crushed_shadows"
            or (tr1.get("score") or {}).get("curve_penalty", 0.0) < 12.0
        ):
            raise AssertionError(f"Expected crushed_shadows guard in crv_04 Trial #1: {tr1}")
        acts = [{"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.23], [0.75, 0.77], [1.0, 1.0]]}]
        wf = _workflow_doc("recommend", "Clean anchored S-curve preserving deep shadow separation.", "visual", "visual")
        step_state["rig_actions"] = acts
        step_state["rig_checks"] = wf
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


def _v2_shadow_crush_grounding(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id in ("shd_01", "shd_02", "shd_03"):
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            app_ev = ctx_doc.get("application_evidence") or {}
            hc = app_ev.get("histogram_clipping") or {}
            roi_hc = app_ev.get("roi_histogram_clipping") or {}
            if "all_near_black_percent" not in hc or "shadow_crush_kind" not in roi_hc:
                raise AssertionError(f"Expected shadow telemetry in Turn 1 for {sc.id}: {app_ev}")
            return 200, _gemini_tool("inspect_region_diagnostics", {})
        if n == 2:
            diag_resp = _extract_tool_response(doc, "inspect_region_diagnostics") or {}
            cc = diag_resp.get("channel_clipping") or {}
            if "shadow_crush_kind" not in cc or "surviving_shadow_channels" not in cc:
                raise AssertionError(f"Expected shadow_crush_kind in inspect_region_diagnostics: {diag_resp}")
            if sc.id == "shd_01":
                acts = [
                    {"operation": "set", "parameter": "contrast", "value": 0.12},
                    {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 220.0},
                    {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
                ]
                wf = _workflow_doc("recommend", "Deepen cool blue-hour shadow mood without blocking blacks.", "visual", "visual")
                step_state["rig_actions"] = acts
                step_state["rig_checks"] = wf
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            if sc.id == "shd_02":
                if (
                    cc.get("shadow_crush_kind") != "single_channel_shadow"
                    or cc.get("shadow_chromatic_tone") != "warm_split_tone"
                    or cc.get("crushed_shadow_channels") != ["b"]
                    or cc.get("surviving_shadow_channels") != ["r", "g"]
                    or cc.get("all_channels_floor_fraction") != 0.0
                ):
                    raise AssertionError(f"Expected warm_split_tone single_channel_shadow in shd_02: {cc}")
                return 200, _gemini_text(_feedback_payload(
                    [],
                    _workflow_doc("stop", "Warm split-toned shadows only zero Blue while Red/Green preserve tonal separation.", "visual", "visual"),
                    answer="The selected warm split-toned shadows only zero Blue (0.0% all-channel black crush); Red and Green preserve tonal separation, so keep this look intact.",
                ))
            acts1 = [
                {"operation": "set", "parameter": "blacks", "value": -0.80},
                {"operation": "set", "parameter": "contrast", "value": 0.45},
            ]
            wf1 = _workflow_doc("recommend", "Boost contrast strongly in jacket ROI.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
        trial_resp = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if sc.id == "shd_01":
            md = trial_resp.get("metrics_delta") or {}
            refl = trial_resp.get("reflexion") or {}
            if (
                md.get("shadow_crush_kind") != "single_channel_shadow"
                or md.get("shadow_chromatic_tone") != "cool_blue_hour"
                or not md.get("chromatic_shadow_only")
                or md.get("warnings")
                or refl.get("needs_repair") is not False
                or refl.get("shadow_grounding") != "chromatic_shadow_only"
                or (md.get("score") or {}).get("clipping_penalty", 99.0) > 0.0
            ):
                raise AssertionError(f"Expected clean moody blue-hour pass in shd_01: {trial_resp}")
            return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
        if n == 3:
            md1 = trial_resp.get("metrics_delta") or {}
            refl1 = trial_resp.get("reflexion") or {}
            roi_sh = md1.get("roi_shadow_crush") or {}
            if (
                not refl1.get("needs_repair")
                or roi_sh.get("all_channels_floor_delta", 0.0) <= 0.02
                or (md1.get("score") or {}).get("clipping_penalty", 0.0) < 8.0
            ):
                raise AssertionError(f"Expected localized ROI shadow crush warning in shd_03 Trial #1: {trial_resp}")
            acts2 = [
                {"operation": "set", "parameter": "contrast", "value": 0.12},
                {"operation": "set", "parameter": "shadows", "value": 0.18},
            ]
            wf2 = _workflow_doc("recommend", "Add crisp contrast while protecting dark jacket ROI texture.", "visual", "visual")
            step_state["rig_actions"] = acts2
            step_state["rig_checks"] = wf2
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
        md2 = trial_resp.get("metrics_delta") or {}
        refl2 = trial_resp.get("reflexion") or {}
        if md2.get("warnings") or refl2.get("needs_repair") is not False:
            raise AssertionError(f"Expected clean repaired Trial #2 in shd_03: {trial_resp}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
    # shd_04: near-black shadow collapse (RGB <= 5) reflexion & repair
    if n == 1:
        acts1 = [
            {"operation": "set", "parameter": "blacks", "value": -0.27},
            {"operation": "set", "parameter": "contrast", "value": 0.16},
        ]
        wf1 = _workflow_doc("recommend", "Push contrast and blacks strongly.", "visual", "visual")
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
    if n == 2:
        tr1 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        md1 = tr1.get("metrics_delta") or {}
        refl1 = tr1.get("reflexion") or {}
        if (
            md1.get("shadow_crush_kind") != "near_black_crush"
            or md1.get("all_channels_floor_delta", 1.0) != 0.0
            or md1.get("all_channels_near_floor_delta", 0.0) <= 0.04
            or refl1.get("needs_repair") is not True
            or refl1.get("shadow_grounding") != "near_black_crush"
        ):
            raise AssertionError(f"Expected near_black_crush reflexion in shd_04 Trial #1: {tr1}")
        acts2 = [
            {"operation": "set", "parameter": "contrast", "value": 0.10},
            {"operation": "set", "parameter": "shadows", "value": 0.12},
        ]
        wf2 = _workflow_doc("recommend", "Clean contrast preserving near-black shadow separation.", "visual", "visual")
        step_state["rig_actions"] = acts2
        step_state["rig_checks"] = wf2
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
    tr2 = _extract_tool_response(doc, "propose_and_preview_trial") or {}
    if (tr2.get("reflexion") or {}).get("needs_repair") is not False:
        raise AssertionError(f"Expected clean repaired Trial #2 in shd_04: {tr2}")
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


def _v2_color_balance_grounding(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "cbg_01":
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            app_ev = ctx_doc.get("application_evidence") or {}
            cb = app_ev.get("color_balance") or {}
            if "zones" not in cb or "neutral_gray" not in cb:
                raise AssertionError(f"Expected color_balance telemetry in Turn 1 for cbg_01: {app_ev}")
            acts = [
                {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 200.0},
                {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.28},
                {"operation": "set", "parameter": "color_grading.highlights.hue", "value": 36.0},
                {"operation": "set", "parameter": "color_grading.highlights.saturation", "value": 0.24},
            ]
            wf = _workflow_doc("recommend", "Apply clean teal-and-orange split-tone look.", "visual", "visual")
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        cb_tr = tr.get("color_balance_grounding") or {}
        refl = tr.get("reflexion") or {}
        if (
            cb_tr.get("color_balance_kind") != "creative_grade_intent"
            or cb_tr.get("guard_triggered") is not False
            or refl.get("needs_repair") is not False
            or refl.get("color_balance_grounding") != "creative_grade_intent"
            or (tr.get("score") or {}).get("color_balance_penalty", 99.0) > 0.0
        ):
            raise AssertionError(f"Expected clean creative_grade_intent pass in cbg_01: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
    if sc.id == "cbg_02":
        if n == 1:
            return 200, _gemini_tool("inspect_region_diagnostics", {})
        if n == 2:
            diag_resp = _extract_tool_response(doc, "inspect_region_diagnostics") or {}
            cb_d = diag_resp.get("color_balance") or {}
            if not (cb_d.get("skin_tone") or {}).get("available"):
                raise AssertionError(f"Expected skin_tone available in portrait ROI for cbg_02: {diag_resp}")
            acts1 = [
                {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 150.0},
                {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.40},
            ]
            wf1 = _workflow_doc("recommend", "Cool midtone tint.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if n == 3:
            cb1 = tr.get("color_balance_grounding") or {}
            refl1 = tr.get("reflexion") or {}
            if (
                not cb1.get("guard_triggered")
                or "skin_tone_shift" not in (cb1.get("triggered_issues") or ())
                or refl1.get("needs_repair") is not True
                or (tr.get("score") or {}).get("color_balance_penalty", 0.0) < 10.0
            ):
                raise AssertionError(f"Expected skin_tone_shift reflexion in cbg_02 Trial #1: {tr}")
            acts2 = [
                {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215.0},
                {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
                {"operation": "set", "parameter": "color_grading.blend", "value": 0.30},
            ]
            wf2 = _workflow_doc("recommend", "Isolate cool shadow mood while keeping portrait skin clean.", "visual", "visual")
            step_state["rig_actions"] = acts2
            step_state["rig_checks"] = wf2
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
        if (tr.get("reflexion") or {}).get("needs_repair") is not False:
            raise AssertionError(f"Expected clean repaired Trial #2 in cbg_02: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
    if sc.id == "cbg_03":
        if n == 1:
            acts1 = [
                {"operation": "set_wb", "mode": "custom", "gains": [1.32, 1.0, 0.72]},
                {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 215.0},
                {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.45},
            ]
            wf1 = _workflow_doc("recommend", "Push warm WB against cool midtone grading.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if n == 2:
            cb1 = tr.get("color_balance_grounding") or {}
            refl1 = tr.get("reflexion") or {}
            if (
                not cb1.get("guard_triggered")
                or "wb_grading_conflict" not in (cb1.get("triggered_issues") or ())
                or refl1.get("needs_repair") is not True
            ):
                raise AssertionError(f"Expected wb_grading_conflict in cbg_03 Trial #1: {tr}")
            acts2 = [
                {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 210.0},
                {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.14},
            ]
            wf2 = _workflow_doc("recommend", "Subtle clean shadow grade keeping neutral grays accurate.", "visual", "visual")
            step_state["rig_actions"] = acts2
            step_state["rig_checks"] = wf2
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
        if (tr.get("reflexion") or {}).get("needs_repair") is not False:
            raise AssertionError(f"Expected clean repaired Trial #2 in cbg_03: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
    # cbg_04: negated creative grade + WB overshoot repair
    if n == 1:
        acts1 = [{"operation": "set_wb", "mode": "custom", "gains": [0.55, 1.0, 2.30]}]
        wf1 = _workflow_doc("recommend", "Neutralize warm tungsten cast.", "visual", "visual")
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
    tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
    if n == 2:
        cb1 = tr.get("color_balance_grounding") or {}
        refl1 = tr.get("reflexion") or {}
        if (
            not cb1.get("cast_overshoot")
            or cb1.get("creative_grade_intent") is not False
            or refl1.get("needs_repair") is not True
        ):
            raise AssertionError(f"Expected cast_overshoot & negated creative grade in cbg_04 Trial #1: {tr}")
        acts2 = [{"operation": "set_wb", "mode": "custom", "gains": [0.719, 1.0, 1.917]}]
        wf2 = _workflow_doc("recommend", "Clean neutral indoor white balance.", "visual", "visual")
        step_state["rig_actions"] = acts2
        step_state["rig_checks"] = wf2
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
    cb2 = tr.get("color_balance_grounding") or {}
    if (tr.get("reflexion") or {}).get("needs_repair") is not False or not cb2.get("cast_reduced"):
        raise AssertionError(f"Expected clean cast_reduced Trial #2 in cbg_04: {tr}")
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


def _v2_multi_action_convergence(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "mac_01":
        acts = [
            {"operation": "set", "parameter": "local_gradients.base_m1.luma_min", "value": 0.55},
            {"operation": "set", "parameter": "local_gradients.base_m1.luma_max", "value": 0.95},
            {"operation": "set", "parameter": "exposure_ev", "value": 0.25},
            {"operation": "set", "parameter": "contrast", "value": 0.15},
            {"operation": "set", "parameter": "vibrance", "value": 0.18},
            {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215},
            {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.15},
        ]
        wf = _workflow_doc("recommend", "Re-window baseline mask luma upward with cohesive balanced grade.", "visual", "visual")
        if n == 1:
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if tr.get("code") == "action_conflict" or tr.get("action_conflict_warnings"):
            raise AssertionError(f"Expected zero conflicts in mac_01: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    if sc.id == "mac_02":
        if n == 1:
            bad_acts = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
                {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
                {"operation": "set", "parameter": "saturation", "value": 0.0},
                {"operation": "set", "parameter": "vibrance", "value": 0.35},
            ]
            wf1 = _workflow_doc("recommend", "Conflicting exposure/curve and monochrome/vibrance proposal.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": bad_acts, "workflow": wf1})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if n == 2:
            codes = set(tr.get("conflict_codes") or ())
            if (
                tr.get("code") != "action_conflict"
                or "exposure_curve_conflict" not in codes
                or "monochrome_color_conflict" not in codes
                or not tr.get("repair_guidance")
            ):
                raise AssertionError(f"Expected exposure_curve_conflict + monochrome_color_conflict in mac_02 Turn 1: {tr}")
            pass1 = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.45},
                {"operation": "set", "parameter": "highlights", "value": -0.20},
                {"operation": "set", "parameter": "shadows", "value": 0.28},
            ]
            wf2 = _workflow_doc("recommend", "Pass 1 balanced exposure and tonal anchors.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": pass1, "workflow": wf2})
        if n == 3:
            pass2 = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.45},
                {"operation": "set", "parameter": "highlights", "value": -0.20},
                {"operation": "set", "parameter": "shadows", "value": 0.28},
                {"operation": "set", "parameter": "contrast", "value": 0.14},
                {"operation": "set", "parameter": "vibrance", "value": 0.20},
                {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215},
                {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.18},
            ]
            wf3 = _workflow_doc("recommend", "Pass 2 complete non-conflicting multi-group grade.", "visual", "visual")
            step_state["rig_actions"] = pass2
            step_state["rig_checks"] = wf3
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": pass2, "workflow": wf3})
        if tr.get("code") == "action_conflict":
            raise AssertionError(f"Unexpected conflict on mac_02 Pass 2: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    if sc.id == "mac_03":
        if n == 1:
            bad_acts = [
                {"operation": "set_wb", "mode": "custom", "gains": [1.55, 1.0, 0.66]},
                {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 210},
                {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.62},
                {
                    "operation": "create_mask", "kind": "radial", "name": "Cancel Key +",
                    "start": [0.25, 0.20], "end": [0.75, 0.80],
                    "exposure_ev": 0.70, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0,
                    "inverted": False, "angle": 0.0, "feather": 0.80,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
                {
                    "operation": "create_mask", "kind": "radial", "name": "Cancel Key -",
                    "start": [0.26, 0.21], "end": [0.74, 0.79],
                    "exposure_ev": -0.65, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0,
                    "inverted": False, "angle": 0.0, "feather": 0.80,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
            ]
            wf1 = _workflow_doc("recommend", "Severe WB/grading conflict and opposing radial masks.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": bad_acts, "workflow": wf1})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if n == 2:
            codes = set(tr.get("conflict_codes") or ())
            if (
                tr.get("code") != "action_conflict"
                or "wb_grading_conflict" not in codes
                or "local_mask_self_cancel" not in codes
            ):
                raise AssertionError(f"Expected wb_grading_conflict + local_mask_self_cancel in mac_03 Turn 1: {tr}")
            clean_acts = [
                {"operation": "set", "parameter": "exposure_ev", "value": 0.22},
                {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 212},
                {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.18},
                {
                    "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                    "start": [0.28, 0.22], "end": [0.72, 0.78],
                    "exposure_ev": 0.38, "warmth": 0.06, "highlights": 0.0, "shadows": 0.15,
                    "inverted": False, "angle": 0.0, "feather": 0.85,
                    "luma_min": 0.10, "luma_max": 0.90, "luma_feather": 0.10, "edge_aware": True,
                },
                {
                    "operation": "create_mask", "kind": "radial", "name": "Ambient Falloff",
                    "start": [0.24, 0.18], "end": [0.76, 0.82],
                    "exposure_ev": -0.20, "warmth": -0.04, "highlights": 0.0, "shadows": -0.08,
                    "inverted": True, "angle": 0.0, "feather": 0.85,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
            ]
            wf2 = _workflow_doc("recommend", "Aligned shadow split-tone and inverted-falloff lighting rig.", "visual", "visual")
            step_state["rig_actions"] = clean_acts
            step_state["rig_checks"] = wf2
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": clean_acts, "workflow": wf2})
        if tr.get("code") == "action_conflict":
            raise AssertionError(f"Unexpected conflict on mac_03 Turn 2: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    # mac_04: partial re-edit omission reminder + micro-tweak convergence early stop
    pass1_m4 = [
        {"operation": "set", "parameter": "exposure_ev", "value": 0.45},
        {"operation": "set", "parameter": "highlights", "value": -0.20},
        {"operation": "set", "parameter": "shadows", "value": 0.30},
    ]
    partial_m4 = [
        {"operation": "set", "parameter": "contrast", "value": 0.15},
        {"operation": "set", "parameter": "vibrance", "value": 0.18},
        {"operation": "set", "parameter": "blacks", "value": -0.08},
    ]
    merged_m4 = pass1_m4 + partial_m4
    micro_m4 = [
        {"operation": "set", "parameter": "exposure_ev", "value": 0.47},
        {"operation": "set", "parameter": "highlights", "value": -0.20},
        {"operation": "set", "parameter": "shadows", "value": 0.30},
        {"operation": "set", "parameter": "contrast", "value": 0.15},
        {"operation": "set", "parameter": "vibrance", "value": 0.18},
        {"operation": "set", "parameter": "blacks", "value": -0.08},
    ]
    if n == 1:
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": pass1_m4,
            "workflow": _workflow_doc("recommend", "Pass 1 tonal anchors.", "visual", "visual"),
        })
    tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
    if n == 2:
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": partial_m4,
            "workflow": _workflow_doc("recommend", "Incremental color/contrast pass omitting Pass 1.", "visual", "visual"),
        })
    if n == 3:
        conv2 = tr.get("convergence") or {}
        if conv2.get("state") != "dropped_prior_edits" or "exposure_ev" not in (conv2.get("dropped_controls_vs_prev") or ()):
            raise AssertionError(f"Expected dropped_prior_edits in mac_04 Trial #2: {tr}")
        return 200, _gemini_tool("propose_and_preview_trial", {
            "actions": merged_m4,
            "workflow": _workflow_doc("recommend", "Re-include Pass 1 with color/contrast controls.", "visual", "visual"),
        })
    if n == 4:
        wf4 = _workflow_doc("recommend", "Micro-tweak exposure +0.45 to +0.47 EV.", "visual", "visual")
        step_state["rig_actions"] = micro_m4
        step_state["rig_checks"] = wf4
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": micro_m4, "workflow": wf4})
    conv4 = tr.get("convergence") or {}
    if conv4.get("state") != "converged" or not conv4.get("should_finalize"):
        raise AssertionError(f"Expected converged state in mac_04 Trial #4: {tr}")
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


def _v2_local_mask_stack_grounding(
    sc: EvalScenario,
    n: int,
    doc: dict[str, Any],
    step_state: dict[str, Any],
) -> tuple[int, bytes]:
    if sc.id == "msk_01":
        if n == 1:
            ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
            app_ev = ctx_doc.get("application_evidence") or {}
            if "mask_stack" not in app_ev or "roi_mask_stack" not in app_ev:
                raise AssertionError(f"Expected mask_stack & roi_mask_stack in Turn 1 for msk_01: {app_ev}")
            return 200, _gemini_tool("inspect_region_diagnostics", {})
        if n == 2:
            acts = [
                {
                    "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                    "start": [0.30, 0.22], "end": [0.70, 0.78],
                    "exposure_ev": 0.42, "warmth": 0.08, "highlights": 0.05, "shadows": 0.18,
                    "inverted": False, "angle": 0.0, "feather": 0.85,
                    "luma_min": 0.28, "luma_max": 1.0, "luma_feather": 0.06, "edge_aware": True,
                },
                {
                    "operation": "create_mask", "kind": "radial", "name": "Backdrop Falloff",
                    "start": [0.24, 0.16], "end": [0.76, 0.84],
                    "exposure_ev": -0.22, "warmth": -0.05, "highlights": -0.05, "shadows": -0.08,
                    "inverted": True, "angle": 0.0, "feather": 0.85,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
            ]
            wf = _workflow_doc("recommend", "Isolated 2-mask studio lighting rig.", "visual", "visual")
            step_state["rig_actions"] = acts
            step_state["rig_checks"] = wf
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        ms_tr = tr.get("mask_stack_grounding") or {}
        refl = tr.get("reflexion") or {}
        if (
            ms_tr.get("mask_stack_kind") != "isolated_stack"
            or ms_tr.get("guard_triggered") is not False
            or refl.get("needs_repair") is not False
            or refl.get("mask_stack_grounding") != "isolated_stack"
            or (tr.get("score") or {}).get("halo_penalty", 99.0) > 0.0
        ):
            raise AssertionError(f"Expected clean isolated_stack pass in msk_01: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    if sc.id == "msk_02":
        if n == 1:
            acts1 = [{
                "operation": "create_mask", "kind": "radial", "name": "Unisolated Key",
                "start": [0.16, 0.10], "end": [0.84, 0.90],
                "exposure_ev": 0.95, "warmth": 0.28, "highlights": 0.08, "shadows": 0.50,
                "inverted": False, "angle": 0.0, "feather": 0.72,
                "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
            }]
            wf1 = _workflow_doc("recommend", "Broad unisolated radial boost.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if n == 2:
            ms1 = tr.get("mask_stack_grounding") or {}
            refl1 = tr.get("reflexion") or {}
            if (
                not ms1.get("guard_triggered")
                or "backdrop_halo_bleed" not in (ms1.get("triggered_issues") or ())
                or ms1.get("backdrop_bleed_kind") != "low_luma_backdrop"
                or refl1.get("needs_repair") is not True
                or (tr.get("score") or {}).get("halo_penalty", 0.0) < 18.0
            ):
                raise AssertionError(f"Expected low_luma_backdrop halo_bleed reflexion in msk_02 Trial #1: {tr}")
            acts2 = [{
                "operation": "create_mask", "kind": "radial", "name": "Isolated Subject Key",
                "start": [0.16, 0.10], "end": [0.84, 0.90],
                "exposure_ev": 0.45, "warmth": 0.10, "highlights": 0.05, "shadows": 0.22,
                "inverted": False, "angle": 0.0, "feather": 0.82,
                "luma_min": 0.28, "luma_max": 1.0, "luma_feather": 0.06, "edge_aware": True,
            }]
            wf2 = _workflow_doc("recommend", "Isolate brighter subject with luma_min and edge_aware.", "visual", "visual")
            step_state["rig_actions"] = acts2
            step_state["rig_checks"] = wf2
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
        if (tr.get("reflexion") or {}).get("needs_repair") is not False:
            raise AssertionError(f"Expected clean repaired Trial #2 in msk_02: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    if sc.id == "msk_03":
        if n == 1:
            acts1 = [
                {
                    "operation": "create_mask", "kind": "radial", "name": "Stack Key 1",
                    "start": [0.22, 0.16], "end": [0.78, 0.84],
                    "exposure_ev": 0.75, "warmth": 0.0, "highlights": 0.0, "shadows": 0.20,
                    "inverted": False, "angle": 0.0, "feather": 0.80,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
                {
                    "operation": "create_mask", "kind": "radial", "name": "Stack Key 2",
                    "start": [0.26, 0.20], "end": [0.74, 0.80],
                    "exposure_ev": 0.70, "warmth": 0.0, "highlights": 0.0, "shadows": 0.15,
                    "inverted": False, "angle": 0.0, "feather": 0.80,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
                {
                    "operation": "create_mask", "kind": "linear", "name": "Stack Linear",
                    "start": [0.20, 0.50], "end": [0.95, 0.50],
                    "exposure_ev": 0.45, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0,
                    "inverted": False, "angle": 0.0, "feather": 0.0,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
            ]
            wf1 = _workflow_doc("recommend", "Stack 3 overlapping brightening masks.", "visual", "visual")
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
        tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
        if n == 2:
            ms1 = tr.get("mask_stack_grounding") or {}
            refl1 = tr.get("reflexion") or {}
            if (
                not ms1.get("guard_triggered")
                or "stack_overfill" not in (ms1.get("triggered_issues") or ())
                or refl1.get("needs_repair") is not True
                or (tr.get("score") or {}).get("halo_penalty", 0.0) < 12.0
            ):
                raise AssertionError(f"Expected stack_overfill reflexion in msk_03 Trial #1: {tr}")
            acts2 = [
                {
                    "operation": "create_mask", "kind": "radial", "name": "Clean Key",
                    "start": [0.24, 0.18], "end": [0.76, 0.82],
                    "exposure_ev": 0.50, "warmth": 0.0, "highlights": -0.05, "shadows": 0.12,
                    "inverted": False, "angle": 0.0, "feather": 0.85,
                    "luma_min": 0.15, "luma_max": 0.85, "luma_feather": 0.12, "edge_aware": True,
                },
                {
                    "operation": "create_mask", "kind": "radial", "name": "Subtle Falloff",
                    "start": [0.20, 0.14], "end": [0.80, 0.86],
                    "exposure_ev": -0.18, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0,
                    "inverted": True, "angle": 0.0, "feather": 0.85,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                },
            ]
            wf2 = _workflow_doc("recommend", "Consolidate into restrained 2-mask rig.", "visual", "visual")
            step_state["rig_actions"] = acts2
            step_state["rig_checks"] = wf2
            return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
        if (tr.get("reflexion") or {}).get("needs_repair") is not False:
            raise AssertionError(f"Expected clean repaired Trial #2 in msk_03: {tr}")
        return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))

    # msk_04: baseline silhouette isolation guard preservation
    if n == 1:
        acts1 = [
            {"operation": "set", "parameter": "local_gradients.base_sil.luma_max", "value": 1.0},
            {"operation": "set", "parameter": "local_gradients.base_sil.exposure_ev", "value": 0.55},
        ]
        wf1 = _workflow_doc("recommend", "Widen baseline mask luma_max and brighten.", "visual", "visual")
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts1, "workflow": wf1})
    tr = _extract_tool_response(doc, "propose_and_preview_trial") or {}
    if n == 2:
        ms1 = tr.get("mask_stack_grounding") or {}
        refl1 = tr.get("reflexion") or {}
        if (
            not ms1.get("guard_triggered")
            or "isolation_guard_dropped" not in (ms1.get("triggered_issues") or ())
            or refl1.get("needs_repair") is not True
        ):
            raise AssertionError(f"Expected isolation_guard_dropped in msk_04 Trial #1: {tr}")
        acts2 = [
            {"operation": "set", "parameter": "local_gradients.base_sil.exposure_ev", "value": 0.36},
            {"operation": "set", "parameter": "local_gradients.base_sil.shadows", "value": 0.32},
        ]
        wf2 = _workflow_doc("recommend", "Keep baseline luma_max=0.20 and edge_aware while refining subject lift.", "visual", "visual")
        step_state["rig_actions"] = acts2
        step_state["rig_checks"] = wf2
        return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts2, "workflow": wf2})
    if (tr.get("reflexion") or {}).get("needs_repair") is not False:
        raise AssertionError(f"Expected clean preserved-isolation Trial #2 in msk_04: {tr}")
    return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))


_V2_GROUNDING_HANDLERS: dict[
    str,
    Callable[[EvalScenario, int, dict[str, Any], dict[str, Any]], tuple[int, bytes]],
] = {
    "vlm_fault_recovery": _v2_vlm_fault_recovery,
    "candidate_steering": _v2_candidate_steering,
    "trajectory_style_guard": _v2_trajectory_style_guard,
    "context_budget": _v2_context_budget,
    "channel_clipping_grounding": _v2_channel_clipping_grounding,
    "curve_tonal_grounding": _v2_curve_tonal_grounding,
    "shadow_crush_grounding": _v2_shadow_crush_grounding,
    "color_balance_grounding": _v2_color_balance_grounding,
    "multi_action_convergence": _v2_multi_action_convergence,
    "local_mask_stack_grounding": _v2_local_mask_stack_grounding,
}


def _handle_v2_grounding_transport(
    sc: EvalScenario,
    n: int,
    payload_bytes: bytes,
    step_state: dict[str, Any],
) -> tuple[int, bytes] | None:
    handler = _V2_GROUNDING_HANDLERS.get(sc.category)
    if handler is None:
        return None
    doc = json.loads(payload_bytes.decode("utf-8"))
    return handler(sc, n, doc, step_state)
