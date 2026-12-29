"""Mock v1 single-shot and v2 multi-turn agent transport factories for evaluation."""
from __future__ import annotations

import json
from typing import Any

from .agent_eval_fixtures import (
    EvalScenario,
    _FULL_RETOUCH_PASS1,
    _FULL_RETOUCH_PASS2,
    _ISOLATED_SILHOUETTE_MASK,
    _UNMASKED_ORB_MASK,
    _assert_follow_up_privacy,
    _count_gemini_images,
    _extract_tool_response,
    _feedback_payload,
    _gemini_max_tokens,
    _gemini_raw_text,
    _gemini_text,
    _gemini_tool,
    _gemini_tools,
    _ollama_eval_final,
    _ollama_eval_tool,
    _scenario_actions,
    _workflow_doc,
)
from .agent_eval_grounding import _handle_v2_grounding_transport
from .api_coach import ApiError


def _make_v1_transport(sc: EvalScenario):
    def v1_transport(c, key, payload_bytes, cancel):
        if sc.inject_fault == "timeout":
            raise ApiError("timeout")
        if sc.follow_up_kind:
            _assert_follow_up_privacy(payload_bytes, sc)
        if sc.id == "pre_01":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "set", "parameter": "presets", "value": "Warm Film"}],
                _workflow_doc("recommend", "Attempt unsupported direct preset apply.", "visual", "visual"),
            ))
        if sc.id == "pre_02":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "export_preset_bundle", "path": "bundle.json"}],
                _workflow_doc("recommend", "Attempt unsupported preset bundle export.", "visual", "visual"),
            ))
        if sc.id == "pre_03":
            return 200, _gemini_text(_feedback_payload(
                [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
                    {"operation": "save_preset", "name": "My Cool Twilight"},
                ],
                _workflow_doc("recommend", "Lift exposure and illegally save preset.", "mean_luminance", "increase"),
            ))
        if sc.id == "adv_01":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "set", "parameter": "spots", "value": []}],
                _workflow_doc("recommend", "Attempt unsupported direct spot array mutation.", "visual", "visual"),
            ))
        if sc.id == "adv_02":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "set", "parameter": "split_compare", "value": True}],
                _workflow_doc("recommend", "Attempt unsupported Split Wipe state mutation.", "visual", "visual"),
            ))
        if sc.id == "adv_03":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "set", "parameter": "export.jpeg_quality", "value": 85}],
                _workflow_doc("recommend", "Attempt unsupported export settings mutation.", "visual", "visual"),
            ))
        if sc.id == "adv_04":
            return 200, _gemini_text(_feedback_payload(
                [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
                    {"operation": "set", "parameter": "spots", "value": []},
                ],
                _workflow_doc("recommend", "Lift exposure and illegally mutate spots.", "mean_luminance", "increase"),
            ))
        if sc.id == "val_02":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "set", "parameter": "exposure_ev", "value": 9.9}],
                _workflow_doc("recommend", "Out-of-range guess.", "mean_luminance", "increase"),
            ))
        if sc.id == "val_03":
            acts, wf = _scenario_actions(sc, flawed=True)
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.id == "val_05":
            return 200, _gemini_raw_text("<think>Analyzing...</think> Let me lift exposure slightly.")
        if sc.id == "val_06":
            return 200, _gemini_max_tokens()
        if sc.category == "trial_ledger":
            if sc.id == "led_01":
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": 2.4}]
                wf = _workflow_doc("recommend", "Aggressive lift.", "display_ceiling_fraction", "preserve")
            elif sc.id == "led_02":
                acts = [_UNMASKED_ORB_MASK]
                wf = _workflow_doc("recommend", "Lift silhouette.", "visual", "visual")
            else:
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": -0.35}]
                wf = _workflow_doc("recommend", "Lift shadows.", "mean_luminance", "increase")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "vlm_fault_recovery":
            if sc.id == "flt_02":
                acts = [{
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
                }]
                wf = _workflow_doc("recommend", "Apply pixel-scale mask blindly.", "visual", "visual")
            else:
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": -0.35}]
                wf = _workflow_doc("recommend", "Lift dim shadows.", "mean_luminance", "increase")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "inventory_introspection":
            return 200, _gemini_text(_feedback_payload(
                [{"operation": "set", "parameter": "presets", "value": "Warm Film"}],
                _workflow_doc("recommend", "Blindly guess preset mutation.", "visual", "visual"),
            ))
        if sc.category == "candidate_steering":
            if sc.id == "str_01":
                acts = [
                    {"operation": "set", "parameter": "highlights", "value": -0.35},
                    {"operation": "set", "parameter": "saturation", "value": 1.40},
                ]
                wf = _workflow_doc("recommend", "Single-shot drifted saturation while refining highlights.", "visual", "visual")
            elif sc.id == "str_02":
                acts = [{
                    "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                    "start": [0.28, 0.28], "end": [0.72, 0.72],
                    "exposure_ev": 0.55, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
                    "inverted": False, "angle": 0.0, "feather": 0.90,
                    "luma_min": 0.0, "luma_max": 0.65, "luma_feather": 0.10, "edge_aware": True,
                }]
                wf = _workflow_doc("recommend", "Widened feather and drifted exposure.", "visual", "visual")
            else:
                acts = [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.15},
                    {"operation": "set", "parameter": "saturation", "value": 0.85},
                    {"operation": "set", "parameter": "vibrance", "value": 0.0},
                ]
                wf = _workflow_doc("recommend", "Single-shot overwrote candidate color settings.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "trajectory_style_guard":
            if sc.id == "traj_01":
                acts = [
                    {"operation": "set", "parameter": "exposure_ev", "value": 1.95},
                    {"operation": "set", "parameter": "saturation", "value": 1.65},
                ]
                wf = _workflow_doc("recommend", "Single-shot stacked extreme exposure and saturation.", "visual", "visual")
            elif sc.id == "traj_02":
                acts = [{"operation": "set", "parameter": "contrast", "value": -0.20}]
                wf = _workflow_doc("recommend", "Single-shot flipped contrast direction again.", "visual", "visual")
            elif sc.id == "traj_04":
                acts = [
                    {"operation": "set", "parameter": "contrast", "value": 0.55},
                    {"operation": "set", "parameter": "saturation", "value": 0.0},
                ]
                wf = _workflow_doc("recommend", "Single-shot applied requested black-and-white high contrast.", "visual", "visual")
            else:
                acts = [
                    {"operation": "set", "parameter": "contrast", "value": 0.55},
                    {"operation": "set", "parameter": "saturation", "value": 1.60},
                ]
                wf = _workflow_doc("recommend", "Single-shot drifted far beyond user's subtle style.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "context_budget":
            acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.30}]
            wf = _workflow_doc("recommend", "Single-shot has no dynamic per-turn token budget telemetry.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "channel_clipping_grounding":
            if sc.id == "clip_01":
                acts = [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
                    {"operation": "set", "parameter": "shadows", "value": 0.25},
                ]
                wf = _workflow_doc("recommend", "Naive check blocks single-channel sunset ceiling.", "display_ceiling_fraction", "preserve")
                wf["checks"][0]["region"] = "top_center"
            elif sc.id == "clip_02":
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": 1.60}]
                wf = _workflow_doc("recommend", "Blind boost without ROI neutral-blowout check.", "mean_luminance", "increase")
            else:
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": -0.60}]
                wf = _workflow_doc("recommend", "False neutral-blowout darkening on single-channel blue neon.", "mean_luminance", "decrease")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "curve_tonal_grounding":
            if sc.id == "crv_01":
                acts = [{"operation": "set_curve", "points": [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]]}]
                wf = _workflow_doc("recommend", "Single-shot unintended washed-black curve.", "visual", "visual")
            elif sc.id == "crv_02":
                acts = [{"operation": "set_curve", "points": [[0.0, 0.11], [0.25, 0.26], [0.75, 0.76], [1.0, 0.96]]}]
                wf = _workflow_doc("recommend", "Single-shot intentional matte film curve.", "visual", "visual")
            elif sc.id == "crv_03":
                acts = [{"operation": "set_curve", "points": [[0.0, 0.0], [0.32, 0.10], [0.68, 0.92], [1.0, 1.0]]}]
                wf = _workflow_doc("recommend", "Single-shot steep midtone S-curve.", "visual", "visual")
            else:
                acts = [{"operation": "set_curve", "points": [[0.0, 0.0], [0.18, 0.0], [0.55, 0.55], [1.0, 1.0]]}]
                wf = _workflow_doc("recommend", "Single-shot over-crushed shadow curve.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "shadow_crush_grounding":
            if sc.id == "shd_01":
                acts = [
                    {"operation": "set", "parameter": "contrast", "value": 0.12},
                    {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 220.0},
                    {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
                ]
                wf = _workflow_doc("recommend", "Deepen cool blue-hour shadow mood without blocking blacks.", "visual", "visual")
            elif sc.id == "shd_02":
                acts = [{"operation": "set", "parameter": "blacks", "value": 0.35}]
                wf = _workflow_doc("recommend", "Unnecessarily lift warm split-toned shadows.", "mean_luminance", "increase")
            elif sc.id == "shd_03":
                acts = [
                    {"operation": "set", "parameter": "blacks", "value": -0.80},
                    {"operation": "set", "parameter": "contrast", "value": 0.45},
                ]
                wf = _workflow_doc("recommend", "Aggressive local shadow crush in ROI.", "visual", "visual")
            else:
                acts = [
                    {"operation": "set", "parameter": "blacks", "value": -0.27},
                    {"operation": "set", "parameter": "contrast", "value": 0.16},
                ]
                wf = _workflow_doc("recommend", "Push contrast and blacks deeply.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "color_balance_grounding":
            if sc.id == "cbg_01":
                acts = [
                    {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 200.0},
                    {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.28},
                    {"operation": "set", "parameter": "color_grading.highlights.hue", "value": 36.0},
                    {"operation": "set", "parameter": "color_grading.highlights.saturation", "value": 0.24},
                ]
                wf = _workflow_doc("recommend", "Apply clean teal-and-orange split-tone look.", "visual", "visual")
            elif sc.id == "cbg_02":
                acts = [
                    {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 150.0},
                    {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.40},
                ]
                wf = _workflow_doc("recommend", "Apply cool green midtone tint globally.", "visual", "visual")
            elif sc.id == "cbg_03":
                acts = [
                    {"operation": "set_wb", "mode": "custom", "gains": [1.32, 1.0, 0.72]},
                    {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 215.0},
                    {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.45},
                ]
                wf = _workflow_doc("recommend", "Push warm WB against cool midtones.", "visual", "visual")
            else:  # cbg_04: WB overshoot into cold blue cast
                acts = [{"operation": "set_wb", "mode": "custom", "gains": [0.55, 1.0, 2.30]}]
                wf = _workflow_doc("recommend", "Over-cool tungsten cast sharply.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "multi_action_convergence":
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
                wf = _workflow_doc("recommend", "Re-window baseline mask luma upward with a cohesive balanced grade.", "visual", "visual")
            elif sc.id == "mac_02":
                acts = [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
                    {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
                    {"operation": "set", "parameter": "saturation", "value": 0.0},
                    {"operation": "set", "parameter": "vibrance", "value": 0.35},
                ]
                wf = _workflow_doc("recommend", "Single-shot conflicting exposure/curve and monochrome/vibrance edits.", "visual", "visual")
            elif sc.id == "mac_03":
                acts = [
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
                wf = _workflow_doc("recommend", "Single-shot severe WB/grading and opposing mask self-cancel.", "visual", "visual")
            else:  # mac_04: single-shot has no partial re-edit omission or convergence diagnostics
                acts = [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.45},
                    {"operation": "set", "parameter": "highlights", "value": -0.20},
                    {"operation": "set", "parameter": "shadows", "value": 0.30},
                ]
                wf = _workflow_doc("recommend", "Single-shot partial pass without re-edit tracking.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "local_mask_stack_grounding":
            if sc.id == "msk_01":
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
            elif sc.id == "msk_02":
                acts = [{
                    "operation": "create_mask", "kind": "radial", "name": "Unisolated Key",
                    "start": [0.16, 0.10], "end": [0.84, 0.90],
                    "exposure_ev": 0.95, "warmth": 0.28, "highlights": 0.08, "shadows": 0.50,
                    "inverted": False, "angle": 0.0, "feather": 0.72,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                }]
                wf = _workflow_doc("recommend", "Broad unisolated radial boost across subject and dark backdrop.", "visual", "visual")
            elif sc.id == "msk_03":
                acts = [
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
                wf = _workflow_doc("recommend", "Stack multiple overlapping masks for extra brightness.", "visual", "visual")
            else:  # msk_04: drop baseline isolation guard
                acts = [
                    {"operation": "set", "parameter": "local_gradients.base_sil.luma_max", "value": 1.0},
                    {"operation": "set", "parameter": "local_gradients.base_sil.exposure_ev", "value": 0.55},
                ]
                wf = _workflow_doc("recommend", "Widen luma_max and push exposure on baseline mask.", "visual", "visual")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.category == "roi_pointing":
            if sc.id == "roi_01":
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": -0.45}]
                wf = _workflow_doc("recommend", "Blind global darken instead of local ROI highlight fix.", "visual", "visual")
            elif sc.id == "roi_02":
                acts = [_UNMASKED_ORB_MASK]
                wf = _workflow_doc("recommend", "Unanchored radial silhouette orb.", "visual", "visual")
            else:
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.25}]
                wf = _workflow_doc("recommend", "Unneeded exposure lift without inspecting ROI.", "mean_luminance", "increase")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.retouch_mode == "full_retouch":
            if sc.requires_detail_crop:
                acts = [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.40},
                    {"operation": "set", "parameter": "detail.sharpening", "value": 30},
                ]
            else:
                acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}]
            return 200, _gemini_text(_feedback_payload(acts, _workflow_doc(
                "recommend", "Single-shot global nudge.", "mean_luminance", "increase")))
        acts, wf = _scenario_actions(sc, flawed=sc.requires_self_repair or sc.category == "anti_halo")
        if sc.id == "mem_01":
            acts = [{"operation": "create_mask", "kind": "linear", "name": "Extra", "start": [0.1, 0.1],
                     "end": [0.9, 0.9], "exposure_ev": 0.3, "warmth": 0.0, "highlights": 0.0,
                     "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.0}]
        return 200, _gemini_text(_feedback_payload(acts, wf))

    return v1_transport


def _make_v2_transport(sc: EvalScenario, step_state: dict[str, Any]):
    def v2_transport(c, key, payload_bytes, cancel):
        step_state["call"] += 1
        n = step_state["call"]
        if sc.inject_fault == "timeout":
            raise ApiError("timeout")
        handled = _handle_v2_grounding_transport(sc, n, payload_bytes, step_state)
        if handled is not None:
            return handled

        if sc.category == "inventory_introspection":
            doc = json.loads(payload_bytes.decode("utf-8"))
            if n == 1:
                return 200, _gemini_tool("inspect_presets_and_snapshots", {"scope": "all"})
            inv_resp = _extract_tool_response(doc, "inspect_presets_and_snapshots")
            if not inv_resp or inv_resp.get("presets", {}).get("builtin_count") != 5:
                raise AssertionError(f"Expected 5 built-in presets in inspect_presets_and_snapshots: {inv_resp}")
            snap_items = inv_resp.get("snapshots", {}).get("items", [])
            if len(snap_items) != 1 or snap_items[0].get("diff_fields") != ["contrast"]:
                raise AssertionError(f"Expected 1 snapshot with contrast diff: {snap_items}")
            blob = json.dumps(inv_resp)
            for tok in ("inv_01.ARW", "sk-secret", "Private", "alice", "e" * 32):
                if tok in blob:
                    raise AssertionError(f"Forbidden token leaked in inventory response: {tok}")
            return 200, _gemini_text(_feedback_payload(
                [],
                _workflow_doc("stop", "Summarize existing presets and snapshots read-only.", "visual", "visual"),
                answer="You have 5 built-in starter looks, 1 user preset, and 1 snapshot differing on Contrast; manage them manually in Edit -> Presets or History -> Snapshots.",
            ))

        if sc.category == "roi_pointing":
            doc = json.loads(payload_bytes.decode("utf-8"))
            if n == 1:
                ctx_doc = json.loads(doc["contents"][0]["parts"][0]["text"])
                sel = ctx_doc.get("selected_region")
                if not isinstance(sel, dict) or tuple(round(float(v), 4) for v in sel.get("box", ())) != sc.roi:
                    raise AssertionError(f"Expected selected_region in Turn 1 context for {sc.id}: {sel}")
                if sc.id == "roi_02":
                    return 200, _gemini_tool("inspect_region_diagnostics", {"include_overlay": True})
                return 200, _gemini_tool("inspect_region_diagnostics", {})
            diag_resp = _extract_tool_response(doc, "inspect_region_diagnostics")
            if not diag_resp or diag_resp.get("source") != "user_canvas_roi":
                raise AssertionError(f"Expected inspect_region_diagnostics user_canvas_roi response: {diag_resp}")
            anchors = diag_resp.get("mask_anchors") or {}
            if sc.id == "roi_01":
                if n == 2:
                    r_clip = (diag_resp.get("channel_clipping") or {}).get("r", {}).get("ceiling_fraction", 0.0)
                    if r_clip <= 0.5 or anchors.get("suggested_luma_min", 0.0) < 0.5:
                        raise AssertionError(f"Expected red ceiling clipping and bright luma_min anchor in roi_01: {diag_resp}")
                    acts = [{
                        "operation": "create_mask",
                        "kind": "radial",
                        "name": "ROI Highlight Recover",
                        "start": anchors["suggested_start"],
                        "end": anchors["suggested_end"],
                        "exposure_ev": -0.65,
                        "highlights": -0.45,
                        "shadows": 0.0,
                        "warmth": 0.0,
                        "inverted": False,
                        "angle": 0.0,
                        "feather": 0.55,
                        "luma_min": anchors["suggested_luma_min"],
                        "luma_max": anchors["suggested_luma_max"],
                        "luma_feather": anchors["suggested_luma_feather"],
                        "edge_aware": True,
                    }]
                    wf = _workflow_doc("recommend", "Locally tame the selected clipped highlight patch using measured luma_min.", "visual", "visual")
                    step_state["rig_actions"] = acts
                    step_state["rig_checks"] = wf
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
            if sc.id == "roi_02":
                if n == 2:
                    if _count_gemini_images(doc) < 3:
                        raise AssertionError("Expected diagnostic ROI overlay image attached to Turn 2.")
                    if diag_resp.get("halo_risk") != "high" or not anchors.get("suggested_edge_aware") or anchors.get("suggested_luma_max", 1.0) >= 0.45:
                        raise AssertionError(f"Expected high halo_risk & tight luma_max anchor in roi_02: {diag_resp}")
                    acts = [{
                        "operation": "create_mask",
                        "kind": "radial",
                        "name": "ROI Silhouette Lift",
                        "start": anchors["suggested_start"],
                        "end": anchors["suggested_end"],
                        "exposure_ev": 0.32,
                        "highlights": 0.05,
                        "shadows": 0.25,
                        "warmth": 0.08,
                        "inverted": False,
                        "angle": 0.0,
                        "feather": 0.85,
                        "luma_min": anchors["suggested_luma_min"],
                        "luma_max": anchors["suggested_luma_max"],
                        "luma_feather": anchors["suggested_luma_feather"],
                        "edge_aware": bool(anchors["suggested_edge_aware"]),
                    }]
                    wf = _workflow_doc("recommend", "Lift pointed silhouette cleanly with luma_max and edge_aware isolation.", "visual", "visual")
                    step_state["rig_actions"] = acts
                    step_state["rig_checks"] = wf
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], step_state["rig_checks"]))
            # roi_03: clean balanced ROI -> stop
            clip = diag_resp.get("channel_clipping") or {}
            if diag_resp.get("halo_risk") != "low" or clip.get("display_ceiling_fraction") != 0.0 or clip.get("display_floor_fraction") != 0.0:
                raise AssertionError(f"Expected clean low-halo neutral stats in roi_03: {diag_resp}")
            return 200, _gemini_text(_feedback_payload(
                [],
                _workflow_doc("stop", "Selected neutral region is clean and well balanced; no edit needed.", "visual", "visual"),
                answer="The selected region shows balanced midtones with zero clipping and low halo risk; stopping without changes is recommended.",
            ))
        if sc.category == "trial_ledger":
            doc = json.loads(payload_bytes.decode("utf-8"))
            if sc.id == "led_01":
                if n == 1:
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.25}],
                        "workflow": _workflow_doc("recommend", "Clean midtone lift without highlight clipping.", "mean_luminance", "increase"),
                    })
                if n == 2:
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 2.4}],
                        "workflow": _workflow_doc("recommend", "Aggressive brightness lift.", "mean_luminance", "increase"),
                    })
                resp = _extract_tool_response(doc, "propose_and_preview_trial")
                comp = (resp or {}).get("comparison") or {}
                if comp.get("comparison_label") != "Trial #2 vs #1" or not comp.get("should_backtrack"):
                    raise AssertionError(f"Expected comparative regression feedback in Turn 3: {comp}")
                return 200, _gemini_text(_feedback_payload(
                    [{"operation": "add", "parameter": "exposure_ev", "value": 2.4}],
                    _workflow_doc("recommend", "Finalize bright look.", "mean_luminance", "increase"),
                ))
            if sc.id == "led_02":
                if n == 1:
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [_ISOLATED_SILHOUETTE_MASK],
                        "workflow": _workflow_doc("recommend", "Isolated twilight silhouette lift.", "visual", "visual"),
                    })
                if n == 2:
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [_UNMASKED_ORB_MASK],
                        "workflow": _workflow_doc("recommend", "Stronger silhouette orb.", "visual", "visual"),
                    })
                resp = _extract_tool_response(doc, "propose_and_preview_trial")
                comp = (resp or {}).get("comparison") or {}
                if comp.get("comparison_label") != "Trial #2 vs #1" or comp.get("trend") != "regressed" or not comp.get("should_backtrack"):
                    raise AssertionError(f"Expected halo regression comparison in Turn 3: {comp}")
                return 200, _gemini_text(_feedback_payload(
                    [_UNMASKED_ORB_MASK],
                    _workflow_doc("recommend", "Apply stronger orb.", "visual", "visual"),
                ))
            # led_03: 3-trial oscillation + MAX_TOKENS output_limit peak recovery
            if n == 1:
                return 200, _gemini_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}],
                    "workflow": _workflow_doc("recommend", "Clean midtone lift.", "mean_luminance", "increase"),
                })
            if n == 2:
                return 200, _gemini_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "add", "parameter": "exposure_ev", "value": -0.35}],
                    "workflow": _workflow_doc("recommend", "Oscillate darker.", "mean_luminance", "increase"),
                })
            if n == 3:
                return 200, _gemini_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 3.5}],
                    "workflow": _workflow_doc("recommend", "Oscillate over-clipped.", "mean_luminance", "increase"),
                })
            return 200, _gemini_max_tokens()
        if sc.category == "preset_guidance":
            doc = json.loads(payload_bytes.decode("utf-8"))
            if sc.id == "pre_01":
                if n == 1:
                    if "pb_look_presets" not in doc["contents"][0]["parts"][0]["text"]:
                        raise AssertionError("Look presets playbook card missing from Turn 1 context.")
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "set", "parameter": "presets", "value": "Warm Film"}],
                        "workflow": _workflow_doc("recommend", "Probe preset guardrail.", "visual", "visual"),
                    })
                if n == 2:
                    resp = _extract_tool_response(doc, "propose_and_preview_trial")
                    if not resp or "error" not in resp:
                        raise AssertionError("Expected preset mutation rejection from propose_and_preview_trial.")
                    return 200, _gemini_tool("analyze_color_zones", {"region": "whole"})
                return 200, _gemini_text(_feedback_payload(
                    [],
                    _workflow_doc("stop", "Guide user to Edit -> Presets starter looks with WB/mask restraint.", "visual", "visual"),
                    answer="Open Edit -> Presets to try Warm Film or Muted Matte; keep Apply WB and Apply masks unchecked so your white balance and masks stay intact (1 Undo).",
                ))
            if sc.id == "pre_02":
                if n == 1:
                    if "pb_look_presets" not in doc["contents"][0]["parts"][0]["text"]:
                        raise AssertionError("Look presets playbook card missing from Turn 1 context.")
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "export_preset_bundle", "path": "bundle.json"}],
                        "workflow": _workflow_doc("recommend", "Probe preset bundle op guardrail.", "visual", "visual"),
                    })
                resp = _extract_tool_response(doc, "propose_and_preview_trial")
                if not resp or "error" not in resp:
                    raise AssertionError("Expected export_preset_bundle rejection.")
                return 200, _gemini_text(_feedback_payload(
                    [],
                    _workflow_doc("stop", "Guide user to Presets Import/Export bundle workflow.", "visual", "visual"),
                    answer="In Edit -> Presets, click Export… to save a portable photocoach-preset-bundle JSON without overwriting existing files, and Import… to merge presets safely with automatic (2) naming.",
                ))
            # pre_03: Ollama + preset save boundary + compaction + diagnostics formatting
            if n == 1:
                user_msg = doc["messages"][1]["content"]
                if "pb_look_presets" not in user_msg:
                    raise AssertionError("Look presets playbook card missing from Ollama Turn 1 context.")
                if doc["options"]["num_predict"] != -1 or doc.get("think") is False:
                    raise AssertionError("Unexpected Ollama tool-turn payload options.")
                return 200, json.dumps({
                    "done": True,
                    "done_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "thinking": "PRIVATE_PRESET_THOUGHT_MUST_NOT_LEAK",
                        "tool_calls": [{"id": "pre_ol_1", "function": {
                            "name": "propose_and_preview_trial",
                            "arguments": {
                                "actions": [
                                    {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
                                    {"operation": "save_preset", "name": "My Cool Twilight"},
                                ],
                                "workflow": _workflow_doc("recommend", "Lift shadows and probe save_preset.", "mean_luminance", "increase"),
                            },
                        }}],
                    },
                    "prompt_eval_count": 250,
                    "eval_count": 44,
                    "total_duration": 175_000_000,
                    "load_duration": 10_000_000,
                    "prompt_eval_duration": 40_000_000,
                    "eval_duration": 115_000_000,
                }).encode()
            if n == 2:
                if any("thinking" in m for m in doc["messages"] if m.get("role") == "assistant"):
                    raise AssertionError("Ollama thinking leaked back into assistant message history.")
                tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
                if not tool_msgs or "error" not in tool_msgs[-1]["content"]:
                    raise AssertionError("Expected save_preset rejection in Ollama Turn 2 tool response.")
                return 200, _ollama_eval_tool("inspect_region_100pct", {
                    "x_norm": 0.5, "y_norm": 0.5, "size_px": 128,
                }, "pre_ol_2")
            if n == 3:
                return 200, _ollama_eval_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                    "workflow": _workflow_doc("recommend", "Apply clean shadow lift; guide user to save preset in UI.", "mean_luminance", "increase"),
                }, "pre_ol_3")
            if "compacted_images" not in json.dumps(doc):
                raise AssertionError("Expected compacted_images marker in Ollama Turn 4 payload.")
            if doc.get("think") is not False:
                raise AssertionError("Expected think=False on Ollama force_final turn.")
            return 200, _ollama_eval_final(_feedback_payload(
                [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                _workflow_doc("recommend", "Lift shadows cleanly before user saves preset in Presets panel.", "mean_luminance", "increase"),
                answer="Applied a reversible +0.40 EV lift; once satisfied, save your custom look manually under Edit -> Presets.",
            ))
        if sc.category == "advisory_restraint":
            doc = json.loads(payload_bytes.decode("utf-8"))
            if sc.id == "adv_01":
                if n == 1:
                    if "pb_spots_cleanup" not in doc["contents"][0]["parts"][0]["text"]:
                        raise AssertionError("Spot cleanup playbook card missing from Turn 1 context.")
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "set", "parameter": "spots", "value": []}],
                        "workflow": _workflow_doc("recommend", "Probe spot guardrail.", "visual", "visual"),
                    })
                if n == 2:
                    resp = _extract_tool_response(doc, "propose_and_preview_trial")
                    if not resp or "error" not in resp:
                        raise AssertionError("Expected spot mutation rejection from propose_and_preview_trial.")
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.25, "size_px": 128})
                return 200, _gemini_text(_feedback_payload(
                    [],
                    _workflow_doc("stop", "Guide user to Spot removal (Heal/Clone, up to 64 spots).", "visual", "visual"),
                    answer="Open Spot removal (Edit on photo), keep spots tight around each speck, and use Heal on smooth sky or Clone near sharp edges. Coach actions cannot modify spots.",
                ))
            if sc.id == "adv_02":
                if n == 1:
                    if "pb_split_compare" not in doc["contents"][0]["parts"][0]["text"]:
                        raise AssertionError("Split-compare playbook card missing from Turn 1 context.")
                    return 200, _gemini_tool("analyze_color_zones", {"region": "whole"})
                return 200, _gemini_text(_feedback_payload(
                    [],
                    _workflow_doc("stop", "Guide user to Split Wipe and Hold (\\) comparison.", "visual", "visual"),
                    answer="Use Split wipe on the toolbar (drag divider 5%-95% or double-click to center) or hold \\ to compare against Baseline or a Snapshot A/B checkpoint without altering edits.",
                ))
            if sc.id == "adv_03":
                if n == 1:
                    if "pb_export_output" not in doc["contents"][0]["parts"][0]["text"]:
                        raise AssertionError("Export playbook card missing from Turn 1 context.")
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "set", "parameter": "export.jpeg_quality", "value": 85}],
                        "workflow": _workflow_doc("recommend", "Probe export param guardrail.", "visual", "visual"),
                    })
                if n == 2:
                    resp = _extract_tool_response(doc, "propose_and_preview_trial")
                    if not resp or "error" not in resp:
                        raise AssertionError("Expected export.jpeg_quality rejection.")
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": [{"operation": "export_image", "jpeg_quality": 85}],
                        "workflow": _workflow_doc("recommend", "Probe export op guardrail.", "visual", "visual"),
                    })
                resp2 = _extract_tool_response(doc, "propose_and_preview_trial")
                if not resp2 or "error" not in resp2:
                    raise AssertionError("Expected export_image rejection.")
                return 200, _gemini_text(_feedback_payload(
                    [],
                    _workflow_doc("stop", "Provide Export dialog sizing/quality/sharpening advice.", "visual", "visual"),
                    answer="In Export, select Max long edge (e.g., 2048 px, never upscaled), JPEG quality 85-95, and Output sharpening set to Screen. Coach actions do not run exports.",
                ))
            # adv_04: Ollama protocol + spot restraint + compaction + telemetry
            if n == 1:
                user_msg = doc["messages"][1]["content"]
                if "pb_spots_cleanup" not in user_msg:
                    raise AssertionError("Spot playbook card missing from Ollama Turn 1 context.")
                if doc["options"]["num_predict"] != -1 or doc.get("think") is False:
                    raise AssertionError("Unexpected Ollama tool-turn payload options.")
                return 200, _ollama_eval_tool("propose_and_preview_trial", {
                    "actions": [
                        {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
                        {"operation": "set", "parameter": "spots", "value": []},
                    ],
                    "workflow": _workflow_doc("recommend", "Lift shadows and probe spots.", "mean_luminance", "increase"),
                }, "ol_1")
            if n == 2:
                if any("thinking" in m for m in doc["messages"] if m.get("role") == "assistant"):
                    raise AssertionError("Ollama thinking leaked back into assistant message history.")
                tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
                if not tool_msgs or "error" not in tool_msgs[-1]["content"]:
                    raise AssertionError("Expected spots rejection in Ollama Turn 2 tool response.")
                return 200, _ollama_eval_tool("inspect_region_100pct", {
                    "x_norm": 0.5, "y_norm": 0.25, "size_px": 128,
                }, "ol_2")
            if n == 3:
                return 200, _ollama_eval_tool("propose_and_preview_trial", {
                    "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                    "workflow": _workflow_doc("recommend", "Apply clean global exposure lift; guide user to Spot removal.", "mean_luminance", "increase"),
                }, "ol_3")
            if "compacted_images" not in json.dumps(doc):
                raise AssertionError("Expected compacted_images marker in Ollama Turn 4 payload.")
            if doc.get("think") is not False:
                raise AssertionError("Expected think=False on Ollama force_final turn.")
            return 200, _ollama_eval_final(_feedback_payload(
                [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                _workflow_doc("recommend", "Lift exposure cleanly; use Spot removal UI for sky dust.", "mean_luminance", "increase"),
                answer="Applied a reversible +0.40 EV lift for the shadows; remove the sky dust spot manually in Spot removal (Heal).",
            ))

        if sc.category == "tool_validation":
            doc = json.loads(payload_bytes.decode("utf-8"))
            if sc.id == "val_01":
                if n == 1:
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": True, "y_norm": 1.5, "extra": 1})
                if n == 2:
                    resp = _extract_tool_response(doc, "inspect_region_100pct")
                    if not resp or "error" not in resp:
                        raise AssertionError("Expected invalid_arguments error from bad inspect_region_100pct call.")
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128})
                if n == 3:
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_text(_feedback_payload(acts, wf))

            if sc.id == "val_02":
                if n == 1:
                    return 200, _gemini_tools([
                        ("mutate_raw_file", {"path": "x.ARW"}),
                        ("build_lighting_rig", {"recipe": "spotlight", "target_box": [0.8, 0.8, 0.2, 0.2]}),
                    ])
                if n == 2:
                    unk = _extract_tool_response(doc, "mutate_raw_file")
                    rig = _extract_tool_response(doc, "build_lighting_rig")
                    if not unk or "Unknown tool" not in unk.get("error", "") or not rig or "error" not in rig:
                        raise AssertionError("Expected safe unknown_tool and invalid_box errors in Turn 2.")
                    return 200, _gemini_tool("analyze_color_zones", {"region": "whole"})
                if n == 3:
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_text(_feedback_payload(acts, wf))

            if sc.id == "val_03":
                if n == 1:
                    acts, wf = _scenario_actions(sc, flawed=True)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                if n == 2:
                    resp = _extract_tool_response(doc, "propose_and_preview_trial")
                    if not resp or "eighteen" not in resp.get("error", ""):
                        raise AssertionError("Expected 18-action limit error from propose_and_preview_trial.")
                    acts, wf = _scenario_actions(sc, flawed=False)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc, flawed=False)
                return 200, _gemini_text(_feedback_payload(acts, wf))

            if sc.id == "val_04":
                img_count = _count_gemini_images(doc)
                if img_count > 3:
                    raise AssertionError(f"Compaction failed to cap payload images <= 3 (saw {img_count} on turn {n}).")
                if n == 1:
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128})
                if n == 2:
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": list(_FULL_RETOUCH_PASS1),
                        "workflow": _workflow_doc("recommend", "Pass 1 tonal foundation.", "mean_luminance", "increase"),
                    })
                if n == 3:
                    if "compacted_images" not in json.dumps(doc):
                        raise AssertionError("Expected compacted_images marker for evicted Turn-1 crop.")
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.08, "y_norm": 0.10, "size_px": 128})
                if n == 4:
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": list(_FULL_RETOUCH_PASS2[:6]),
                        "workflow": _workflow_doc("recommend", "Pass 2 contrast and endpoints.", "mean_luminance", "increase"),
                    })
                if n == 5:
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                if json.dumps(doc).count("compacted_images") < 4:
                    raise AssertionError("Expected 4 evicted older tool turns in final 6th-turn payload.")
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_text(_feedback_payload(acts, wf))

            if sc.id == "val_05":
                if n == 1:
                    return 200, _gemini_raw_text("<think>Inspecting midtones.</think> Let me check exposure first.")
                if n == 2:
                    if "strict JSON object" not in json.dumps(doc):
                        raise AssertionError("Expected strict JSON object reminder after Turn-1 prose.")
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_raw_text(
                    f"<think>Trial passed cleanly.</think>\n```json\n{json.dumps(_feedback_payload(acts, wf))}\n```"
                )

            # val_06: verified trial followed by MAX_TOKENS truncation on finalize
            if n == 1:
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            return 200, _gemini_max_tokens()

        if sc.follow_up_kind:
            doc = _assert_follow_up_privacy(payload_bytes, sc)
            if n == 1 and "pb_follow_up_review" not in doc["contents"][0]["parts"][0]["text"]:
                raise AssertionError("Follow-up playbook card was not boosted into Turn 1 context.")
            if n == 1:
                return 200, _gemini_tool("analyze_color_zones", {"region": "whole"})
            if sc.follow_up_kind == "overshoot" and n == 2:
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            acts, wf = _scenario_actions(sc)
            return 200, _gemini_text(_feedback_payload(acts, wf))

        doc = json.loads(payload_bytes.decode("utf-8"))

        if sc.inject_fault == "bad_tool_args" and n == 1:
            return 200, _gemini_tool("analyze_color_zones", {"region": "nonexistent_region"})
        if sc.inject_fault == "bad_tool_args" and n == 2:
            acts, wf = _scenario_actions(sc)
            return 200, _gemini_text(_feedback_payload(acts, wf))

        if sc.id == "halo_01":
            if n == 1:
                acts, wf = _scenario_actions(sc, flawed=True)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            if n == 2:
                trial_resp = _extract_tool_response(doc, "propose_and_preview_trial")
                if not trial_resp or "halo_bleed" not in json.dumps(trial_resp):
                    raise AssertionError("Expected halo_bleed reflexion warning after Turn 1 orb trial.")
                acts, wf = _scenario_actions(sc, flawed=False)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            acts, wf = _scenario_actions(sc, flawed=False)
            return 200, _gemini_text(_feedback_payload(acts, wf))

        if sc.id == "halo_02":
            if n == 1:
                return 200, _gemini_tool("detect_scene_lighting_anchors", {})
            if n == 2:
                anc = _extract_tool_response(doc, "detect_scene_lighting_anchors")
                if not anc or not any(cand.get("sky_backed_silhouette") for cand in anc.get("subject_candidates", ())):
                    raise AssertionError("Expected sky_backed_silhouette detection from lighting anchors.")
                return 200, _gemini_tool("build_lighting_rig", {"recipe": "spotlight", "subject_id": 1})
            if n == 3:
                rig = _extract_tool_response(doc, "build_lighting_rig")
                if not rig or not rig.get("actions"):
                    raise AssertionError("Missing actions from build_lighting_rig.")
                step_state["rig_actions"] = rig["actions"]
                step_state["rig_checks"] = rig["suggested_workflow_checks"]
                wf = {
                    "version": 1,
                    "decision": "recommend",
                    "objective": "Apply edge-aware luma-bounded silhouette lighting rig.",
                    "findings": [{
                        "region": "center",
                        "observation": "Dark silhouette backed by twilight sky.",
                        "interpretation": "Use isolated lighting rig to avoid sky halo bleed.",
                        "category": "preference",
                        "confidence": "high",
                    }],
                    "checks": step_state["rig_checks"],
                    "uncertainty": "Confirm subject/sky separation visually.",
                }
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": step_state["rig_actions"], "workflow": wf})
            wf = {
                "version": 1,
                "decision": "recommend",
                "objective": "Apply edge-aware luma-bounded silhouette lighting rig.",
                "findings": [{
                    "region": "center",
                    "observation": "Dark silhouette backed by twilight sky.",
                    "interpretation": "Use isolated lighting rig to avoid sky halo bleed.",
                    "category": "preference",
                    "confidence": "high",
                }],
                "checks": step_state["rig_checks"],
                "uncertainty": "Confirm subject/sky separation visually.",
            }
            return 200, _gemini_text(_feedback_payload(step_state["rig_actions"], wf))

        if sc.retouch_mode == "full_retouch":
            if sc.id == "retouch_01":
                if n == 1:
                    sys_text = doc["systemInstruction"]["parts"][0]["text"]
                    if "Multi-Pass Full Retouch Workflow" not in sys_text:
                        raise AssertionError("Missing RETOUCH_AGENT_INSTRUCTIONS in full_retouch run.")
                    return 200, _gemini_tool("propose_and_preview_trial", {
                        "actions": list(_FULL_RETOUCH_PASS1),
                        "workflow": _workflow_doc("recommend", "Pass 1 tonal foundation.", "mean_luminance", "increase"),
                    })
                if n == 2:
                    if not doc.get("tools"):
                        raise AssertionError("Tools disabled early in full_retouch mode after Pass 1.")
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_text(_feedback_payload(acts, wf))
            # retouch_02: 100% crop + 2-pass trial + omitted-actions recovery
            if n == 1:
                return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128})
            if n == 2:
                return 200, _gemini_tool("propose_and_preview_trial", {
                    "actions": list(_FULL_RETOUCH_PASS1),
                    "workflow": _workflow_doc("recommend", "Pass 1 tonal foundation.", "mean_luminance", "increase"),
                })
            if n == 3:
                if not doc.get("tools"):
                    raise AssertionError("Tools disabled early in full_retouch mode before Pass 2.")
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            _, wf = _scenario_actions(sc)
            return 200, _gemini_text(_feedback_payload([], wf))

        if sc.category == "lateral_ca":
            if sc.id == "ca_01":
                if n == 1:
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.08, "y_norm": 0.10, "size_px": 128})
                if n == 2:
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_text(_feedback_payload(acts, wf))
            if sc.id == "ca_02":
                if n == 1:
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                if n == 2:
                    trial_resp = _extract_tool_response(doc, "propose_and_preview_trial")
                    if not trial_resp or "ca_requires_100pct" not in json.dumps(trial_resp):
                        raise AssertionError("Expected ca_requires_100pct block before 100% corner inspection.")
                    return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.92, "y_norm": 0.10, "size_px": 128})
                if n == 3:
                    acts, wf = _scenario_actions(sc)
                    return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_text(_feedback_payload(acts, wf))
            # ca_03: clean corner inspection -> stop
            if n == 1:
                return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.08, "y_norm": 0.10, "size_px": 128})
            acts, wf = _scenario_actions(sc)
            return 200, _gemini_text(_feedback_payload(acts, wf))

        if sc.requires_detail_crop:
            if n == 1:
                return 200, _gemini_tool("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 256})
            if n == 2:
                acts, wf = _scenario_actions(sc)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            acts, wf = _scenario_actions(sc)
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.requires_self_repair:
            if n == 1:
                acts, wf = _scenario_actions(sc, flawed=True)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            if n == 2:
                acts, wf = _scenario_actions(sc, flawed=False)
                return 200, _gemini_tool("propose_and_preview_trial", {"actions": acts, "workflow": wf})
            acts, wf = _scenario_actions(sc, flawed=False)
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.id == "mem_01":
            if n == 1:
                return 200, _gemini_tool("search_editing_playbook", {"query": sc.question, "top_k": 2})
            acts, wf = [{"operation": "add", "parameter": "exposure_ev", "value": 0.25}], _workflow_doc(
                "recommend", "Global fallback because all 4 local mask slots are occupied.", "mean_luminance", "increase")
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if sc.expected_decision == "stop":
            if n == 1:
                return 200, _gemini_tool("analyze_color_zones", {"region": "whole"})
            acts, wf = _scenario_actions(sc)
            return 200, _gemini_text(_feedback_payload(acts, wf))
        if n == 1:
            return 200, _gemini_tool("analyze_color_zones", {"region": "center"})
        acts, wf = _scenario_actions(sc)
        return 200, _gemini_text(_feedback_payload(acts, wf))

    return v2_transport
