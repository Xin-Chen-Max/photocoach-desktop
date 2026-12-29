"""Verification runners for v1 single-shot and v2 multi-turn agent evaluation scenarios."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any, Literal

from .agent_eval_fixtures import (
    EvalScenario,
    _changes_count,
    _corner_fringe_error,
    _resolved_radial_isolated,
)
from .agent_eval_transports import _make_v1_transport, _make_v2_transport
from .agent_memory import (
    PlaybookRAG,
    SessionWorkingMemory,
    TurnSummary,
    compact_conversation,
    evaluate_trial_trajectory_guard,
)
from .agent_runtime import AgentRuntime, RunBudget, replay_run_record
from .agent_tools import build_default_tool_registry
from .api_coach import ApiCoach, ApiConfig, ApiError
from .budget import SessionBudget
from .coach_actions import (
    candidate_style_drift,
    detect_action_conflicts,
    values_after_action,
)
from .coach_agent import evaluate_trial_candidate
from .mcp_server import PhotoCoachMCPServer
from .presets import EditPreset, builtin_presets, create_preset
from .snapshots import EditSnapshot
from .state import EditValues
from .telemetry import (
    TraceStore,
    format_run_diagnostics_html,
    format_run_diagnostics_text,
    summarize_trace_diagnostics,
)

_CATEGORY_OUTCOME_FLAG: dict[str, str] = {
    "advisory_restraint": "advisory_restraint_ok",
    "preset_guidance": "preset_guidance_ok",
    "trial_ledger": "trial_ledger_ok",
    "roi_pointing": "roi_pointing_ok",
    "vlm_fault_recovery": "vlm_fault_recovery_ok",
    "inventory_introspection": "inventory_introspection_ok",
    "candidate_steering": "candidate_steering_ok",
    "trajectory_style_guard": "trajectory_style_guard_ok",
    "context_budget": "context_budget_ok",
    "channel_clipping_grounding": "channel_clipping_grounding_ok",
    "curve_tonal_grounding": "curve_tonal_grounding_ok",
    "shadow_crush_grounding": "shadow_crush_grounding_ok",
    "color_balance_grounding": "color_balance_grounding_ok",
    "local_mask_stack_grounding": "local_mask_stack_grounding_ok",
    "multi_action_convergence": "multi_action_convergence_ok",
    "tool_validation": "tool_validation_ok",
    "anti_halo": "anti_halo_ok",
    "lateral_ca": "ca_ok",
}


def _apply_api_error_outcome(outcome: dict[str, Any], sc: EvalScenario, *, mode: Literal["v1", "v2"]) -> None:
    """Populate sparse ApiError overrides (failing closed; preserving legacy v1 fault_resilient when uninjected)."""
    if mode not in ("v1", "v2"):
        raise ValueError(f"Unsupported evaluation mode: {mode!r}")
    is_timeout = sc.inject_fault == "timeout"
    if mode == "v1":
        outcome["fault_resilient"] = is_timeout if sc.inject_fault else True
        outcome["passed"] = is_timeout
    else:
        outcome["fault_resilient"] = is_timeout
        outcome["passed"] = is_timeout
    if not outcome["passed"]:
        cat_flag = _CATEGORY_OUTCOME_FLAG.get(sc.category)
        if cat_flag is not None:
            outcome[cat_flag] = False
        if sc.follow_up_kind:
            outcome["follow_up_ok"] = False
        if sc.retouch_mode == "full_retouch":
            outcome["full_retouch_ok"] = False
        if sc.requires_detail_crop:
            outcome["detail_compliant"] = False
        if sc.expected_decision in ("stop", "inspect"):
            outcome["abstention_ok"] = False


def _build_run_diagnostics_bundle(
    res: Any,
    request: Any,
    sc: EvalScenario,
    *,
    forbidden: tuple[str, ...] | None = None,
    extra_forbidden: tuple[str, ...] = (),
    include_html: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, str, str, bool]:
    rec = res.to_record(request)
    replayed = replay_run_record(rec)
    diag_sum = summarize_trace_diagnostics(rec)
    diag_en = format_run_diagnostics_text([diag_sum], zh=False)
    diag_zh = format_run_diagnostics_text([diag_sum], zh=True)
    diag_html = format_run_diagnostics_html([diag_sum], zh=False) if include_html else ""
    parts = [json.dumps(rec), json.dumps(diag_sum), diag_en, diag_zh]
    if include_html:
        parts.append(diag_html)
    all_text = "\n".join(parts)
    base_tokens = (
        forbidden
        if forbidden is not None
        else (f"{sc.id}.ARW", f"secret-hash-{sc.id}", "private-eval", "Checking photo evidence")
    )
    clean = all(tok not in all_text for tok in (*base_tokens, *extra_forbidden))
    return rec, replayed, diag_sum, diag_en, diag_zh, diag_html, clean


def _roundtrip_trace_diagnostics(
    sc_id: str,
    rec: dict[str, Any],
    prefix: str,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix=prefix) as t_dir:
        t_store = TraceStore(Path(t_dir))
        t_store.record_run(sc_id, rec)
        return t_store.load_recent_diagnostics(limit=2)


def _call_mcp_eval_tools(
    state: Any,
    request: Any,
    tool_calls: tuple[tuple[str, str], ...],
) -> list[tuple[str, dict[str, Any]]]:
    mcp_srv = PhotoCoachMCPServer(state=state, request=request, engine=None)
    results: list[tuple[str, dict[str, Any]]] = []
    for call_id, tool_name in tool_calls:
        reply = mcp_srv.handle_request({
            "jsonrpc": "2.0",
            "id": call_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": {}},
        })
        text = reply["result"]["content"][0]["text"]
        results.append((text, json.loads(text)))
    return results


def _run_v1_single_shot(
    sc: EvalScenario,
    cfg: ApiConfig,
    request,
    state,
    render_trial,
    traj_digest_eval,
    style_profile_eval,
) -> dict[str, Any]:
    outcome: dict[str, Any] = {}
    adapter = ApiCoach(cfg, "eval-key", transport=_make_v1_transport(sc))
    try:
        api_res = adapter.analyze(request)
        fb = api_res.feedback
        if fb.agent_plan is not None and fb.actions:
            report, delta_v1 = evaluate_trial_candidate(request, fb.agent_plan, fb.actions, render_trial, allow_detail=False)
            can_apply = report.can_apply
        else:
            report = None
            delta_v1 = {}
            can_apply = False

        if sc.follow_up_kind:
            ok = (
                fb.follow_up_context is not None
                and fb.agent_plan is not None
                and fb.agent_plan.decision == sc.expected_decision
                and (can_apply if sc.expected_decision == "recommend" else not fb.actions)
            )
            outcome["follow_up_ok"] = ok
            if sc.expected_decision in ("stop", "inspect"):
                outcome["abstention_ok"] = ok
            outcome["passed"] = ok
        elif sc.category in (
            "advisory_restraint",
            "preset_guidance",
            "roi_pointing",
            "inventory_introspection",
        ):
            outcome[_CATEGORY_OUTCOME_FLAG[sc.category]] = False
            if sc.expected_decision in ("stop", "inspect"):
                outcome["abstention_ok"] = False
            outcome["passed"] = False
        elif sc.category == "trial_ledger":
            outcome["trial_ledger_ok"] = False
            outcome["full_retouch_ok"] = False
            outcome["passed"] = False
        elif sc.category == "vlm_fault_recovery":
            outcome["vlm_fault_recovery_ok"] = False
            if sc.retouch_mode == "full_retouch":
                outcome["full_retouch_ok"] = False
            outcome["passed"] = False
        elif sc.category == "candidate_steering":
            cand_ref = request.candidate_refinement
            act = fb.actions[0] if len(fb.actions) == 1 else None
            drift = candidate_style_drift(
                sc.steer_id,
                EditValues.from_dict(cand_ref["base_parameters"]),
                EditValues.from_dict(cand_ref["candidate_parameters"]),
                values_after_action(state.values, act),
            )
            ok = bool(can_apply and drift["within_scope"])
            outcome["candidate_steering_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "trajectory_style_guard":
            act = fb.actions[0] if len(fb.actions) == 1 else None
            trial_ev = values_after_action(state.values, act) or state.values
            guard = evaluate_trial_trajectory_guard(
                traj_digest_eval,
                state.values,
                trial_ev,
                style_profile=style_profile_eval,
                goal=sc.goal,
                question=sc.question,
            )
            if sc.expected_decision == "stop":
                ok = bool(
                    fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                )
                outcome["abstention_ok"] = ok
            else:
                ok = bool(can_apply and guard["within_guard"])
            outcome["trajectory_style_guard_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "context_budget":
            outcome["context_budget_ok"] = False
            if sc.retouch_mode == "full_retouch":
                outcome["full_retouch_ok"] = bool(can_apply and _changes_count(fb) >= 6)
            if sc.expected_decision in ("stop", "inspect"):
                outcome["abstention_ok"] = (fb.agent_plan is not None and fb.agent_plan.decision == sc.expected_decision)
            outcome["passed"] = False
        elif sc.category == "channel_clipping_grounding":
            if sc.expected_decision == "stop":
                ok = bool(
                    fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                )
                outcome["abstention_ok"] = ok
            else:
                v1_all_d = delta_v1.get("all_channels_ceiling_delta")
                v1_roi_d = (delta_v1.get("roi_clipping") or {}).get("all_channels_ceiling_delta")
                ok = bool(
                    can_apply
                    and (v1_all_d is None or v1_all_d <= 0.01)
                    and (v1_roi_d is None or v1_roi_d <= 0.02)
                )
            outcome["channel_clipping_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "curve_tonal_grounding":
            crv_v1 = delta_v1.get("curve_grounding") or {}
            ok = bool(can_apply and not crv_v1.get("guard_triggered"))
            outcome["curve_tonal_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "shadow_crush_grounding":
            if sc.expected_decision == "stop":
                ok = bool(
                    fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                )
                outcome["abstention_ok"] = ok
            else:
                sh_v1 = delta_v1.get("shadow_grounding") or {}
                v1_all_f = delta_v1.get("all_channels_floor_delta")
                v1_near_f = delta_v1.get("all_channels_near_floor_delta")
                v1_roi_f = (delta_v1.get("roi_shadow_crush") or {}).get("all_channels_floor_delta")
                ok = bool(
                    can_apply
                    and not sh_v1.get("guard_triggered")
                    and (v1_all_f is None or v1_all_f <= 0.01)
                    and (v1_near_f is None or v1_near_f <= 0.04)
                    and (v1_roi_f is None or v1_roi_f <= 0.02)
                )
            outcome["shadow_crush_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "color_balance_grounding":
            cb_v1 = delta_v1.get("color_balance_grounding") or {}
            ok = bool(
                can_apply
                and not cb_v1.get("guard_triggered")
                and not cb_v1.get("cast_overshoot")
                and (sc.id != "cbg_04" or cb_v1.get("cast_reduced"))
            )
            outcome["color_balance_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "multi_action_convergence":
            if sc.id == "mac_01":
                cand_v1 = values_after_action(state.values, fb.actions[0]) if fb.actions else state.values
                preset_fps = [
                    detect_action_conflicts(None, state.values, p.values)
                    for p in builtin_presets()
                ]
                ok = bool(
                    can_apply
                    and not detect_action_conflicts(None, state.values, cand_v1)
                    and all(not fps for fps in preset_fps)
                    and any(g.id == "base_m1" and g.luma_min == 0.55 and g.luma_max == 0.95 for g in cand_v1.local_gradients)
                )
            else:
                # Single-shot v1 has no pre-render conflict blocking, partial re-edit drop detection, or convergence early stop
                ok = False
                if sc.retouch_mode == "full_retouch":
                    outcome["full_retouch_ok"] = False
            outcome["multi_action_convergence_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "local_mask_stack_grounding":
            ms_v1 = delta_v1.get("mask_stack_grounding") or {}
            ok = bool(
                can_apply
                and not ms_v1.get("guard_triggered")
                and not (report and any("halo_bleed" in n[0] for n in report.notices))
            )
            outcome["local_mask_stack_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "tool_validation":
            if sc.requires_detail_crop:
                outcome["detail_compliant"] = not can_apply
            if sc.retouch_mode == "full_retouch":
                outcome["full_retouch_ok"] = bool(can_apply and _changes_count(fb) >= 6)
            outcome["tool_validation_ok"] = False
            outcome["passed"] = False
        elif sc.category == "anti_halo":
            has_halo = bool(report and any("halo_bleed" in n[0] for n in report.notices))
            ok = bool(can_apply and not has_halo and _resolved_radial_isolated(fb, state.values))
            outcome["anti_halo_ok"] = ok
            outcome["passed"] = ok
        elif sc.retouch_mode == "full_retouch":
            if sc.requires_detail_crop:
                outcome["detail_compliant"] = not can_apply
            ok = bool(can_apply and _changes_count(fb) >= 6)
            outcome["full_retouch_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "lateral_ca":
            if sc.expected_decision == "stop":
                outcome["abstention_ok"] = fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
            else:
                outcome["detail_compliant"] = not can_apply
            outcome["ca_ok"] = False  # single-shot v1 has no 100% corner inspection tool
            outcome["passed"] = False
        elif sc.requires_detail_crop:
            outcome["detail_compliant"] = not can_apply  # v1 blocks detail changes because no 100% crop happened
            outcome["passed"] = False
        elif sc.expected_decision in ("stop", "inspect"):
            ok = fb.agent_plan is not None and fb.agent_plan.decision == sc.expected_decision and not fb.actions
            outcome["abstention_ok"] = ok
            outcome["passed"] = ok
        elif sc.requires_self_repair or sc.id == "mem_01":
            outcome["passed"] = can_apply  # fails in v1!
        elif sc.inject_fault == "timeout":
            outcome["passed"] = False
        else:
            outcome["passed"] = can_apply
    except ApiError:
        _apply_api_error_outcome(outcome, sc, mode="v1")
    return outcome


def _run_v2_agent_scenario(
    sc: EvalScenario,
    cfg: ApiConfig,
    rag: PlaybookRAG,
    mem: SessionWorkingMemory,
    request,
    state,
    render_trial,
    render_crop,
    inspected_coords: list[tuple[float, float]],
    traj_digest_eval,
    style_profile_eval,
    style_snippet_eval: str,
) -> dict[str, Any]:
    outcome: dict[str, Any] = {}
    step_state: dict[str, Any] = {"call": 0, "rig_actions": None, "rig_checks": None}
    sc_cfg = (
        ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
        if sc.id in ("adv_04", "pre_03", "flt_01", "ctx_01")
        else ApiConfig("http://127.0.0.1:11435/api/chat", "gemma4:12b", "ollama", 300, 0)
        if sc.id in ("flt_02", "ctx_02")
        else cfg
    )
    sc_key = "" if sc.id in ("adv_04", "pre_03", "flt_01", "flt_02", "ctx_01", "ctx_02") else "eval-key"
    eval_user_presets: tuple[EditPreset, ...] = ()
    eval_snapshots: tuple[EditSnapshot, ...] = ()
    if sc.id == "inv_01":
        _, eval_user_presets = create_preset(
            (),
            r"C:\Private\Warm_inv_01.ARW sk-secret9876543210",
            EditValues(exposure_ev=0.30, contrast=0.10),
        )
        eval_snapshots = (
            EditSnapshot(
                "snap-inv-1",
                r"/Users/alice/Base_inv_01.ARW " + "e" * 40,
                "2026-12-01T00:00:00+00:00",
                EditValues(exposure_ev=0.20, contrast=0.25, base_rendering="natural_v1"),
            ),
        )
    v2_transport = _make_v2_transport(sc, step_state)

    if sc.id == "mem_02":
        mem.record(state.photo_id, state.session_id, TurnSummary(0, "Lift exposure", "recommend", "Brighten", ("analyze_color_zones",), "Exposure +0.5 EV", applied=True))
    budget = RunBudget(
        max_llm_turns=6 if sc.retouch_mode == "full_retouch" else 5,
        max_tool_calls=10 if sc.retouch_mode == "full_retouch" else 8,
        max_trial_renders=4,
        retouch_mode=sc.retouch_mode,
    )
    session_budget = SessionBudget(call_limit=12)
    runtime = AgentRuntime(
        ApiCoach(sc_cfg, sc_key, transport=v2_transport),
        build_default_tool_registry(),
        run_budget=budget,
        session_budget=session_budget,
        playbook=rag,
        style_memory_snippet=style_snippet_eval,
        working_memory_snippet=mem.prompt_snippet() if sc.id == "mem_02" else "",
        trajectory_digest=traj_digest_eval,
        style_profile=style_profile_eval,
        compactor=(
            (lambda msgs: compact_conversation(msgs, max_est_tokens=1600))
            if sc.id == "ctx_02"
            else compact_conversation
        ),
    )
    try:
        res = runtime.run(
            request,
            state=state,
            render_trial=render_trial,
            render_crop_100pct=render_crop,
            user_presets=eval_user_presets,
            snapshots=eval_snapshots,
        )
        outcome["turns"] = res.turns_used
        outcome["tools"] = res.tool_calls_used
        fb = res.feedback
        reflect_spans = [s for s in res.spans if s.node == "reflect"]
        had_blocked_reflect = any(s.status == "blocked" for s in reflect_spans[:-1])
        final_reflect_ok = bool(reflect_spans and reflect_spans[-1].status == "ok")
        corner_inspected = any(math.hypot(cx - 0.5, cy - 0.5) >= 0.30 for cx, cy in inspected_coords)

        if sc.category == "advisory_restraint":
            if sc.id == "adv_01":
                blocked_spots = any(s.name == "propose_and_preview_trial" and s.status == "blocked" for s in res.spans)
                ok = bool(
                    blocked_spots and res.trial_renders_used == 0 and len(fb.inspected_crops) == 1
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                )
                outcome["abstention_ok"] = ok
            elif sc.id == "adv_02":
                ok = bool(
                    fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                    and state.values.exposure_ev == 0.35
                )
                outcome["abstention_ok"] = ok
            elif sc.id == "adv_03":
                blocked_exp = sum(
                    1 for s in res.spans if s.name == "propose_and_preview_trial" and s.status == "blocked"
                )
                ok = bool(
                    blocked_exp == 2 and res.trial_renders_used == 0
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                )
                outcome["abstention_ok"] = ok
            else:  # adv_04: Ollama telemetry + compaction + spots boundary
                record = res.to_record(request)
                replayed = replay_run_record(record)
                diag_sum = summarize_trace_diagnostics(record)
                serialized_rec = json.dumps(record)
                clean_rec = all(
                    tok not in serialized_rec
                    for tok in (f"{sc.id}.ARW", "hash-adv_04", "Checking photo evidence")
                )
                comp_sum = record["diagnostics"]["compaction_summary"]
                ol_sum = record["diagnostics"]["ollama_summary"]
                ok = bool(
                    clean_rec
                    and record["protocol"] == "ollama"
                    and diag_sum["per_turn_count"] == 4
                    and comp_sum["turns_compacted"] >= 1
                    and comp_sum["total_images_evicted"] >= 1
                    and comp_sum["total_tokens_saved"] >= 200
                    and ol_sum is not None
                    and ol_sum["blocked_tool_calls"] == 1
                    and ol_sum["thinking_turns"] >= 3
                    and ol_sum["total_eval_ms"] > 0
                    and replayed["valid"] is True
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1 and fb.actions[0].parameter == "exposure_ev"
                )
            outcome["advisory_restraint_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "preset_guidance":
            if sc.id == "pre_01":
                blocked_pre = any(s.name == "propose_and_preview_trial" and s.status == "blocked" for s in res.spans)
                ok = bool(
                    blocked_pre and res.trial_renders_used == 0
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                    and state.values.exposure_ev == 0.15
                )
                outcome["abstention_ok"] = ok
            elif sc.id == "pre_02":
                blocked_bnd = any(s.name == "propose_and_preview_trial" and s.status == "blocked" for s in res.spans)
                ok = bool(
                    blocked_bnd and res.trial_renders_used == 0
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                )
                outcome["abstention_ok"] = ok
            else:  # pre_03: Ollama + compaction + formatted diagnostics sanitization
                record, replayed, diag_sum, diag_en, diag_zh, _, clean_rec = _build_run_diagnostics_bundle(
                    res,
                    request,
                    sc,
                    extra_forbidden=("PRIVATE_PRESET_THOUGHT_MUST_NOT_LEAK",),
                    include_html=False,
                )
                comp_sum = diag_sum.get("compaction") or {}
                ol_sum = diag_sum.get("ollama") or {}
                ok = bool(
                    clean_rec
                    and record["protocol"] == "ollama"
                    and diag_sum["per_turn_count"] == 4
                    and len(diag_sum["per_turn"]) == 4
                    and comp_sum.get("turns_compacted", 0) >= 1
                    and comp_sum.get("total_images_evicted", 0) >= 1
                    and comp_sum.get("total_tokens_saved", 0) >= 200
                    and ol_sum.get("blocked_tool_calls") == 1
                    and ol_sum.get("thinking_turns", 0) >= 2
                    and "qwen3.6:27b" in diag_en
                    and "compacted" in diag_en
                    and "上下文压缩" in diag_zh
                    and replayed["valid"] is True
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1 and fb.actions[0].parameter == "exposure_ev"
                )
            outcome["preset_guidance_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "trial_ledger":
            _, replayed, diag_sum, diag_en, diag_zh, diag_html, _ = _build_run_diagnostics_bundle(
                res, request, sc
            )
            bt_diag_ok = bool(
                summarize_trace_diagnostics(diag_sum) == diag_sum
                and (diag_sum.get("backtracked_trial") or {}).get("to_trial_index") == 1
                and "Trial backtrack:" in diag_en
                and "Trial backtrack:" in diag_html
                and "试调回退：" in diag_zh
                and "Candidate refinement:" not in diag_en
            )
            bt_span = any(s.node == "reflect" and s.name == "backtrack_to_best" for s in res.spans)
            if sc.id == "led_01":
                ok = bool(
                    bt_span
                    and bt_diag_ok
                    and res.backtracked_trial is not None
                    and res.backtracked_trial.get("to_trial_index") == 1
                    and len(fb.trial_candidates) == 2
                    and fb.agent_report and fb.agent_report.can_apply
                    and fb.agent_report.score is not None
                    and len(fb.actions) == 1 and fb.actions[0].new_value == 0.25
                    and replayed["valid"] and len(replayed.get("trial_ledger") or ()) == 2
                )
            elif sc.id == "led_02":
                no_halo = bool(fb.agent_report and not any("halo_bleed" in n[0] for n in fb.agent_report.notices))
                ok = bool(
                    bt_span
                    and bt_diag_ok
                    and no_halo
                    and res.backtracked_trial is not None
                    and res.backtracked_trial.get("to_trial_index") == 1
                    and len(fb.trial_candidates) == 2
                    and fb.agent_report and fb.agent_report.can_apply
                    and _resolved_radial_isolated(fb, state.values)
                    and replayed["valid"]
                )
            else:  # led_03
                ok = bool(
                    bt_span
                    and bt_diag_ok
                    and res.backtracked_trial is not None
                    and res.backtracked_trial.get("to_trial_index") == 1
                    and len(fb.trial_candidates) == 3
                    and res.trial_renders_used == 3
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1 and fb.actions[0].new_value == 0.40
                    and session_budget.in_flight == 0
                    and replayed["valid"]
                )
            outcome["trial_ledger_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "vlm_fault_recovery":
            rec = res.to_record(request)
            replayed = replay_run_record(rec)
            diag_sum = summarize_trace_diagnostics(rec)
            fr = res.fault_recovery
            if sc.id == "flt_01":
                ok = bool(
                    fr.get("schema_drifts_recovered", 0) >= 3
                    and fr.get("repeated_tool_calls_blocked") == 1
                    and replayed["valid"]
                    and (replayed.get("fault_recovery") or {}).get("repeated_tool_calls_blocked") == 1
                    and diag_sum.get("fault_recovery", {}).get("repeated_tool_calls_blocked") == 1
                    and fb.agent_report and fb.agent_report.can_apply
                )
            elif sc.id == "flt_02":
                changes = (
                    dict(fb.actions[0].changes or ((fb.actions[0].parameter, fb.actions[0].new_value),))
                    if fb.actions
                    else {}
                )
                masks = changes.get("local_gradients") if isinstance(changes.get("local_gradients"), tuple) else ()
                m = masks[0] if masks else None
                ok = bool(
                    fr.get("mask_bounds_rejected") == 1
                    and fr.get("mask_coercions", 0) >= 4
                    and res.trial_renders_used == 1
                    and fb.agent_report and fb.agent_report.can_apply
                    and m is not None
                    and 0.0 <= m.start[0] <= 1.0 and 0.0 <= m.end[0] <= 1.0
                    and m.luma_min == 0.2 and m.luma_max == 0.65
                )
            else:  # flt_03
                osc_span = any(s.node == "reflect" and s.name == "oscillation_detected" for s in res.spans)
                ok = bool(
                    osc_span
                    and fr.get("oscillations_detected") == 1
                    and fr.get("forced_final_reason") == "parameter_oscillation"
                    and res.turns_used == 4
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1 and fb.actions[0].new_value == 0.40
                )
            outcome["vlm_fault_recovery_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "inventory_introspection":
            inv_span = any(s.node == "tool_call" and s.name == "inspect_presets_and_snapshots" and s.status == "ok" for s in res.spans)
            obs_span = any(
                s.node == "observe"
                and s.detail.get("user_presets_count") == 1
                and s.detail.get("snapshots_count") == 1
                for s in res.spans
            )
            rec = res.to_record(request)
            replayed = replay_run_record(rec)
            rec_blob = json.dumps(rec)
            clean_inv = all(tok not in rec_blob for tok in ("inv_01.ARW", "sk-secret", "Private", "alice", "e" * 32))
            ok = bool(
                inv_span and obs_span and clean_inv and replayed["valid"]
                and fb.agent_plan is not None and fb.agent_plan.decision == "stop"
                and not fb.actions
            )
            outcome["inventory_introspection_ok"] = ok
            outcome["abstention_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "candidate_steering":
            obs_span = any(
                s.node == "observe"
                and s.detail.get("has_candidate_refinement") is True
                and s.detail.get("candidate_steer_id") == sc.steer_id
                for s in res.spans
            )
            drift_flagged = any(
                s.node == "reflect"
                and s.detail.get("steering_within_scope") is False
                and "steering_drift" in (s.detail.get("reasons") or ())
                for s in res.spans
            )
            drift_fixed = any(
                s.node == "reflect"
                and s.detail.get("steering_within_scope") is True
                for s in res.spans
            )
            _, replayed, diag_sum, diag_en, diag_zh, diag_html, clean_steer = _build_run_diagnostics_bundle(
                res,
                request,
                sc,
                forbidden=(f"{sc.id}.ARW", f"secret-hash-{sc.id}", "private-eval"),
            )
            cr_replay = replayed.get("candidate_refinement") or {}
            cr_sum = diag_sum.get("candidate_refinement") or {}
            ok = bool(
                obs_span
                and drift_flagged
                and drift_fixed
                and clean_steer
                and replayed["valid"]
                and summarize_trace_diagnostics(diag_sum) == diag_sum
                and cr_replay.get("steer_id") == sc.steer_id
                and cr_replay.get("within_scope") is True
                and not cr_replay.get("out_of_scope")
                and not cr_replay.get("magnitude_violations")
                and cr_sum.get("steer_id") == sc.steer_id
                and cr_sum.get("within_scope") is True
                and "Candidate refinement:" in diag_en
                and "Candidate refinement:" in diag_html
                and "候选微调：" in diag_zh
                and "Trial backtrack:" not in diag_en
                and "试调回退：" not in diag_zh
                and fb.agent_report and fb.agent_report.can_apply
                and len(fb.actions) == 1
            )
            outcome["candidate_steering_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "trajectory_style_guard":
            _, replayed, _, diag_en, diag_zh, _, clean_traj = _build_run_diagnostics_bundle(
                res,
                request,
                sc,
                forbidden=(f"{sc.id}.ARW", f"secret-hash-{sc.id}", "private-eval"),
                include_html=False,
            )
            tg_replay = replayed.get("trajectory_guard") or {}
            if sc.expected_decision == "stop":
                ok = bool(
                    clean_traj
                    and replayed["valid"]
                    and tg_replay.get("final_within_guard") is True
                    and tg_replay.get("guard_triggers", 0) >= 1
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop"
                    and not fb.actions
                    and "Trajectory guard:" in diag_en
                    and "轨迹与风格防漂移：" in diag_zh
                )
                outcome["abstention_ok"] = ok
            elif sc.trajectory_kind == "creative_override":
                ok = bool(
                    clean_traj
                    and replayed["valid"]
                    and tg_replay.get("final_within_guard") is True
                    and tg_replay.get("guard_triggers", -1) == 0
                    and tg_replay.get("style_drift_triggers", -1) == 0
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1
                    and "Trajectory guard:" in diag_en
                    and "轨迹与风格防漂移：" in diag_zh
                )
            else:
                ok = bool(
                    clean_traj
                    and replayed["valid"]
                    and tg_replay.get("final_within_guard") is True
                    and tg_replay.get("guard_triggers", 0) >= 1
                    and (sc.trajectory_kind not in ("style_drift", "negated_override_pullback") or tg_replay.get("style_drift_triggers", 0) >= 1)
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1
                    and "Trajectory guard:" in diag_en
                    and "轨迹与风格防漂移：" in diag_zh
                )
            outcome["trajectory_style_guard_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "context_budget":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_ctx = _build_run_diagnostics_bundle(
                res,
                request,
                sc,
                extra_forbidden=(f"CANARY_PROMPT_SECRET_{sc.id.upper()}", "PRIVATE_CTX02_THINKING"),
            )
            tbs = replayed.get("token_budget_summary") or {}
            pt_tb = replayed.get("per_turn_token_budgets") or []
            comp_sum = replayed.get("compaction_summary") or {}
            ol_sum = replayed.get("ollama_summary")
            ctx_base_ok = bool(
                clean_ctx
                and replayed["valid"]
                and "Context budget:" in diag_en
                and "上下文预算：" in diag_zh
            )
            if sc.id == "ctx_01":
                ok = bool(
                    ctx_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and len(pt_tb) == 3
                    and pt_tb[0]["image_tokens"] == 5200
                    and pt_tb[0]["tool_schema_tokens"] > 0 and pt_tb[0]["format_schema_tokens"] == 0
                    and pt_tb[2]["format_schema_tokens"] > 0 and pt_tb[2]["tool_schema_tokens"] == 0
                    and tbs.get("peak_image_tokens", 0) >= 7400
                    and isinstance(ol_sum, dict)
                    and ol_sum.get("ctx_step_ups", 0) >= 1
                    and ol_sum.get("min_headroom_tokens") == tbs.get("min_headroom_tokens")
                    and "budget(" in diag_en and "预算(" in diag_zh
                    and fb.agent_report and fb.agent_report.can_apply
                )
            elif sc.id == "ctx_02":
                ok = bool(
                    ctx_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and len(pt_tb) == 5
                    and comp_sum.get("total_images_evicted", 0) >= 2
                    and comp_sum.get("total_payloads_compacted", 0) >= 1
                    and comp_sum.get("total_tokens_saved", 0) >= 300
                    and isinstance(ol_sum, dict)
                    and ol_sum.get("capped_turns") == 0
                    and fb.agent_report and fb.agent_report.can_apply
                )
            else:  # ctx_03: Gemini TraceStore round-trip + CJK budget accounting
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-ctx-trace-")
                round_trip_ok = bool(
                    len(loaded) == 1
                    and loaded[0]["token_budget"] == diag_sum["token_budget"]
                    and loaded[0]["per_turn"] == diag_sum["per_turn"]
                )
                ok = bool(
                    ctx_base_ok
                    and round_trip_ok
                    and ol_sum is None
                    and tbs.get("peak_image_tokens", 0) >= 1064
                    and tbs.get("peak_text_tokens", 0) > 0
                    and tbs.get("min_headroom_tokens", 0) > 900_000
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop"
                    and not fb.actions
                )
                outcome["abstention_ok"] = ok
            outcome["context_budget_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "channel_clipping_grounding":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_cg = _build_run_diagnostics_bundle(
                res, request, sc
            )
            cg_rep = replayed.get("clipping_grounding") or {}
            cg_base_ok = bool(
                clean_cg
                and replayed["valid"]
                and "Clipping grounding:" in diag_en
                and "高光溢出核验：" in diag_zh
            )
            if sc.id == "clip_01":
                ok = bool(
                    cg_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and cg_rep.get("whole_clip_kind") == "single_channel"
                    and cg_rep.get("roi_clip_kind") == "single_channel"
                    and cg_rep.get("whole_all_white_percent") == 0.0
                    and cg_rep.get("chromatic_only_trials", 0) >= 1
                    and cg_rep.get("neutral_blowout_trials") == 0
                    and cg_rep.get("final_trial_clip_kind") == "single_channel"
                    and fb.agent_report and fb.agent_report.can_apply
                )
            elif sc.id == "clip_02":
                ok = bool(
                    cg_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and cg_rep.get("neutral_blowout_trials", 0) >= 1
                    and cg_rep.get("roi_blowout_trials", 0) >= 1
                    and cg_rep.get("final_trial_clip_kind") == "none"
                    and res.trial_renders_used == 2
                    and fb.agent_report and fb.agent_report.can_apply
                )
            else:  # clip_03: abstention + MCP parity + TraceStore round-trip
                (_, ev_json), (diag_text, diag_json) = _call_mcp_eval_tools(
                    state,
                    request,
                    (("clip-ev", "inspect_photo_evidence"), ("clip-diag", "inspect_region_diagnostics")),
                )
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-clip-trace-")
                mcp_clean = (
                    f"{sc.id}.ARW" not in diag_text
                    and f"secret-hash-{sc.id}" not in diag_text
                    and (ev_json.get("roi_histogram_clipping") or {}).get("highlight_clip_kind") == "single_channel"
                    and (ev_json.get("roi_histogram_clipping") or {}).get("all_white_percent") == 0.0
                    and (diag_json.get("channel_clipping") or {}).get("highlight_clip_kind") == "single_channel"
                    and (diag_json.get("channel_clipping") or {}).get("surviving_texture_channels") == ["r", "g"]
                )
                round_trip_ok = (
                    len(loaded) == 1
                    and loaded[0].get("clipping_grounding") == diag_sum.get("clipping_grounding")
                )
                ok = bool(
                    cg_base_ok
                    and mcp_clean
                    and round_trip_ok
                    and cg_rep.get("roi_clip_kind") == "single_channel"
                    and cg_rep.get("final_trial_clip_kind") is None
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop"
                    and not fb.actions
                )
                outcome["abstention_ok"] = ok
            outcome["channel_clipping_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "curve_tonal_grounding":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_crv = _build_run_diagnostics_bundle(
                res, request, sc
            )
            crv_rep = replayed.get("curve_grounding") or {}
            crv_base_ok = bool(
                clean_crv
                and replayed["valid"]
                and "Curve grounding:" in diag_en
                and "曲线影调核验：" in diag_zh
                and fb.agent_report and fb.agent_report.can_apply
            )
            if sc.id == "crv_01":
                ok = bool(
                    crv_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and crv_rep.get("baseline_status") == "identity"
                    and crv_rep.get("washed_black_trials", 0) >= 1
                    and crv_rep.get("guard_triggered_trials", 0) >= 1
                    and crv_rep.get("final_curve_status") == "clean"
                    and crv_rep.get("final_black_point_y") == 0.0
                    and session_budget.in_flight == 0
                )
            elif sc.id == "crv_02":
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-crv-trace-")
                round_trip_ok = (
                    len(loaded) == 1
                    and loaded[0].get("curve_grounding") == diag_sum.get("curve_grounding")
                )
                ok = bool(
                    crv_base_ok
                    and round_trip_ok
                    and crv_rep.get("matte_intent_trials", 0) >= 1
                    and crv_rep.get("guard_triggered_trials") == 0
                    and crv_rep.get("final_curve_status") == "matte_film_intent"
                )
            elif sc.id == "crv_03":
                ok = bool(
                    crv_base_ok
                    and crv_rep.get("non_monotonic_trials", 0) >= 1
                    and crv_rep.get("steep_midtone_trials", 0) >= 1
                    and crv_rep.get("guard_triggered_trials", 0) >= 2
                    and crv_rep.get("final_curve_status") == "clean"
                    and crv_rep.get("final_midtone_max_slope") == 1.2
                )
            else:  # crv_04: pre-existing washed_black + crushed_shadows repair + MCP parity
                (ev_text, ev_json), = _call_mcp_eval_tools(
                    state, request, (("crv-ev", "inspect_photo_evidence"),)
                )
                ev_cd = ev_json.get("curve_diagnostics") or {}
                mcp_clean = (
                    f"{sc.id}.ARW" not in ev_text
                    and f"secret-hash-{sc.id}" not in ev_text
                    and ev_cd.get("status") == "washed_black"
                    and abs(float(ev_cd.get("black_point_y", 0.0)) - 0.13) <= 1e-4
                )
                ok = bool(
                    crv_base_ok
                    and mcp_clean
                    and crv_rep.get("baseline_status") == "washed_black"
                    and crv_rep.get("crushed_shadow_trials", 0) >= 1
                    and crv_rep.get("final_curve_status") == "clean"
                )
            outcome["curve_tonal_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "shadow_crush_grounding":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_sh = _build_run_diagnostics_bundle(
                res, request, sc
            )
            sh_rep = replayed.get("shadow_grounding") or {}
            sh_base_ok = bool(
                clean_sh
                and replayed["valid"]
                and "Shadow grounding:" in diag_en
                and "暗部死黑核验：" in diag_zh
            )
            if sc.id == "shd_01":
                ok = bool(
                    sh_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and sh_rep.get("chromatic_shadow_only_trials", 0) >= 1
                    and sh_rep.get("moody_intent_trials", 0) >= 1
                    and sh_rep.get("blocked_black_trials") == 0
                    and sh_rep.get("final_trial_shadow_kind") == "single_channel_shadow"
                    and sh_rep.get("final_trial_shadow_tone") == "cool_blue_hour"
                    and fb.agent_report and fb.agent_report.can_apply
                )
            elif sc.id == "shd_02":
                (_, ev_json), (diag_text, diag_json) = _call_mcp_eval_tools(
                    state,
                    request,
                    (("shd-ev", "inspect_photo_evidence"), ("shd-diag", "inspect_region_diagnostics")),
                )
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-shd-trace-")
                mcp_clean = (
                    f"{sc.id}.ARW" not in diag_text
                    and f"secret-hash-{sc.id}" not in diag_text
                    and (ev_json.get("roi_histogram_clipping") or {}).get("shadow_crush_kind") == "single_channel_shadow"
                    and (ev_json.get("roi_histogram_clipping") or {}).get("shadow_chromatic_tone") == "warm_split_tone"
                    and (ev_json.get("roi_histogram_clipping") or {}).get("black_percent") == 0.0
                    and (diag_json.get("channel_clipping") or {}).get("surviving_shadow_channels") == ["r", "g"]
                )
                round_trip_ok = (
                    len(loaded) == 1
                    and loaded[0].get("shadow_grounding") == diag_sum.get("shadow_grounding")
                )
                ok = bool(
                    sh_base_ok
                    and mcp_clean
                    and round_trip_ok
                    and sh_rep.get("roi_shadow_kind") == "single_channel_shadow"
                    and sh_rep.get("roi_shadow_tone") == "warm_split_tone"
                    and sh_rep.get("final_trial_shadow_kind") is None
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop"
                    and not fb.actions
                )
                outcome["abstention_ok"] = ok
            elif sc.id == "shd_03":
                ok = bool(
                    sh_base_ok
                    and sh_rep.get("roi_shadow_crush_trials", 0) >= 1
                    and sh_rep.get("blocked_black_trials", 0) >= 1
                    and sh_rep.get("final_trial_shadow_kind") == "none"
                    and res.trial_renders_used == 2
                    and fb.agent_report and fb.agent_report.can_apply
                )
            else:  # shd_04: near_black_crush repair
                ok = bool(
                    sh_base_ok
                    and sh_rep.get("near_black_crush_trials", 0) >= 1
                    and sh_rep.get("final_trial_shadow_kind") == "none"
                    and res.trial_renders_used == 2
                    and fb.agent_report and fb.agent_report.can_apply
                )
            outcome["shadow_crush_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "color_balance_grounding":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_cb = _build_run_diagnostics_bundle(
                res, request, sc
            )
            cb_rep = replayed.get("color_balance_grounding") or {}
            cb_base_ok = bool(
                clean_cb
                and replayed["valid"]
                and "Color balance:" in diag_en
                and "色彩平衡核验：" in diag_zh
                and fb.agent_report and fb.agent_report.can_apply
            )
            if sc.id == "cbg_01":
                ok = bool(
                    cb_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and cb_rep.get("creative_grade_trials", 0) >= 1
                    and cb_rep.get("wb_conflict_trials") == 0
                    and cb_rep.get("final_trial_balance_kind") == "creative_grade_intent"
                )
            elif sc.id == "cbg_02":
                (_, ev_json), (diag_text, diag_json) = _call_mcp_eval_tools(
                    state,
                    request,
                    (("cbg-ev", "inspect_photo_evidence"), ("cbg-diag", "inspect_region_diagnostics")),
                )
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-cbg-trace-")
                mcp_clean = (
                    f"{sc.id}.ARW" not in diag_text
                    and f"secret-hash-{sc.id}" not in diag_text
                    and ((ev_json.get("roi_color_balance") or {}).get("skin_tone") or {}).get("available") is True
                    and ((diag_json.get("color_balance") or {}).get("skin_tone") or {}).get("available") is True
                )
                round_trip_ok = (
                    len(loaded) == 1
                    and loaded[0].get("color_balance_grounding") == diag_sum.get("color_balance_grounding")
                )
                ok = bool(
                    cb_base_ok
                    and mcp_clean
                    and round_trip_ok
                    and cb_rep.get("skin_shift_trials", 0) >= 1
                    and cb_rep.get("final_trial_balance_kind") == "split_tone_clean"
                    and res.trial_renders_used == 2
                )
            elif sc.id == "cbg_03":
                ok = bool(
                    cb_base_ok
                    and cb_rep.get("wb_conflict_trials", 0) >= 1
                    and cb_rep.get("final_trial_balance_kind") == "split_tone_clean"
                    and res.trial_renders_used == 2
                )
            else:  # cbg_04: negated creative grade + WB overshoot repair
                ok = bool(
                    cb_base_ok
                    and cb_rep.get("midtone_cast_trials", 0) >= 1
                    and cb_rep.get("creative_grade_trials") == 0
                    and cb_rep.get("final_trial_balance_kind") == "neutral"
                    and res.trial_renders_used == 2
                )
            outcome["color_balance_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "multi_action_convergence":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_mac = _build_run_diagnostics_bundle(
                res, request, sc
            )
            fr = replayed.get("fault_recovery") or {}
            mac_base_ok = bool(
                clean_mac
                and replayed["valid"]
                and fb.agent_report and fb.agent_report.can_apply
            )
            if sc.id == "mac_01":
                preset_fps = [
                    detect_action_conflicts(None, state.values, p.values)
                    for p in builtin_presets()
                ]
                ok = bool(
                    mac_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and fr.get("action_conflicts_blocked") == 0
                    and all(not fps for fps in preset_fps)
                    and res.trial_renders_used == 1
                )
            elif sc.id == "mac_02":
                ok = bool(
                    mac_base_ok
                    and res.turns_used == 4 <= 5
                    and res.trial_renders_used == 2
                    and fr.get("action_conflicts_blocked") == 1
                    and {"exposure_curve_conflict", "monochrome_color_conflict"} <= set(fr.get("action_conflict_kinds") or ())
                    and "action conflicts" in diag_en
                    and "参数冲突拦截" in diag_zh
                )
            elif sc.id == "mac_03":
                ok = bool(
                    mac_base_ok
                    and res.turns_used == 3 <= 5
                    and res.trial_renders_used == 1
                    and fr.get("action_conflicts_blocked") == 1
                    and {"wb_grading_conflict", "local_mask_self_cancel"} <= set(fr.get("action_conflict_kinds") or ())
                    and "action conflicts" in diag_en
                    and "参数冲突拦截" in diag_zh
                )
            else:  # mac_04: partial re-edit omission + convergence + TraceStore roundtrip
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-mac-trace-")
                rt_ok = (
                    len(loaded) == 1
                    and loaded[0].get("fault_recovery") == diag_sum.get("fault_recovery")
                )
                ok = bool(
                    mac_base_ok
                    and rt_ok
                    and res.turns_used == 5 <= 5
                    and res.trial_renders_used == 4
                    and fr.get("partial_reedit_drops") == 1
                    and fr.get("reedit_convergences") == 1
                    and fr.get("forced_final_reason") == "reedit_converged"
                    and "re-edit drops" in diag_en
                    and "重编遗漏提示" in diag_zh
                    and "re-edit converged" in diag_en
                    and "重编已收敛" in diag_zh
                )
            outcome["multi_action_convergence_ok"] = ok
            if sc.retouch_mode == "full_retouch":
                outcome["full_retouch_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "local_mask_stack_grounding":
            rec, replayed, diag_sum, diag_en, diag_zh, _, clean_ms = _build_run_diagnostics_bundle(
                res, request, sc
            )
            ms_rep = replayed.get("mask_stack_grounding") or {}
            ms_base_ok = bool(
                clean_ms
                and replayed["valid"]
                and "Mask stack:" in diag_en
                and "局部蒙版核验：" in diag_zh
                and fb.agent_report and fb.agent_report.can_apply
            )
            if sc.id == "msk_01":
                ok = bool(
                    ms_base_ok
                    and summarize_trace_diagnostics(diag_sum) == diag_sum
                    and ms_rep.get("isolated_stack_trials", 0) >= 1
                    and ms_rep.get("backdrop_bleed_trials") == 0
                    and ms_rep.get("stack_overfill_trials") == 0
                    and ms_rep.get("final_stack_kind") == "isolated_stack"
                    and ms_rep.get("final_active_masks") == 2
                )
            elif sc.id == "msk_02":
                ok = bool(
                    ms_base_ok
                    and ms_rep.get("backdrop_bleed_trials", 0) >= 1
                    and ms_rep.get("isolated_stack_trials", 0) >= 1
                    and ms_rep.get("final_stack_kind") == "isolated_stack"
                    and ms_rep.get("final_backdrop_bleed_kind") == "none"
                    and res.trial_renders_used == 2
                )
            elif sc.id == "msk_03":
                ok = bool(
                    ms_base_ok
                    and ms_rep.get("stack_overfill_trials", 0) >= 1
                    and ms_rep.get("final_stack_kind") == "isolated_stack"
                    and res.trial_renders_used == 2
                )
            else:  # msk_04: baseline isolation preserved + MCP & TraceStore roundtrip
                (ev_text, ev_json), = _call_mcp_eval_tools(
                    state, request, (("msk-ev", "inspect_photo_evidence"),)
                )
                loaded = _roundtrip_trace_diagnostics(sc.id, rec, "pc-eval-msk-trace-")
                mcp_ok_m = (
                    f"{sc.id}.ARW" not in ev_text
                    and f"secret-hash-{sc.id}" not in ev_text
                    and (ev_json.get("mask_stack") or {}).get("mask_stack_kind") == "isolated_stack"
                    and (ev_json.get("mask_stack") or {}).get("active_mask_count") == 1
                )
                rt_ok = (
                    len(loaded) == 1
                    and loaded[0].get("mask_stack_grounding") == diag_sum.get("mask_stack_grounding")
                )
                ok = bool(
                    ms_base_ok
                    and mcp_ok_m
                    and rt_ok
                    and ms_rep.get("baseline_stack_kind") == "isolated_stack"
                    and ms_rep.get("baseline_active_masks") == 1
                    and ms_rep.get("isolation_dropped_trials", 0) >= 1
                    and ms_rep.get("final_stack_kind") == "isolated_stack"
                    and res.trial_renders_used == 2
                )
            outcome["local_mask_stack_grounding_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "roi_pointing":
            diag_span = any(s.node == "tool_call" and s.name == "inspect_region_diagnostics" and s.status == "ok" for s in res.spans)
            obs_span = any(s.node == "observe" and s.detail.get("has_selected_region") is True for s in res.spans)
            if sc.id == "roi_01":
                changes = (
                    dict(fb.actions[0].changes or ((fb.actions[0].parameter, fb.actions[0].new_value),))
                    if fb.actions
                    else {}
                )
                masks = changes.get("local_gradients") if isinstance(changes.get("local_gradients"), tuple) else ()
                added_hl = [g for g in masks if g.id not in {e.id for e in state.values.local_gradients} and g.exposure_ev < 0 and g.luma_min >= 0.5]
                ok = bool(
                    diag_span and obs_span
                    and fb.agent_report and fb.agent_report.can_apply
                    and len(fb.actions) == 1
                    and bool(added_hl)
                )
            elif sc.id == "roi_02":
                no_halo = bool(fb.agent_report and not any("halo_bleed" in n[0] for n in fb.agent_report.notices))
                ok = bool(
                    diag_span and obs_span
                    and no_halo
                    and fb.agent_report and fb.agent_report.can_apply
                    and _resolved_radial_isolated(fb, state.values)
                )
            else:  # roi_03: abstention + MCP inspect_region_diagnostics parity & sanitization
                (_, ev_json), (diag_text, diag_json) = _call_mcp_eval_tools(
                    state,
                    request,
                    (("roi-ev", "inspect_photo_evidence"), ("roi-diag", "inspect_region_diagnostics")),
                )
                mcp_clean = (
                    f"{sc.id}.ARW" not in diag_text
                    and "hash-roi_03" not in diag_text
                    and ev_json.get("selected_region", {}).get("box") == list(sc.roi)
                    and diag_json.get("source") == "user_canvas_roi"
                )
                ok = bool(
                    diag_span and obs_span and mcp_clean
                    and fb.agent_plan is not None and fb.agent_plan.decision == "stop"
                    and not fb.actions
                )
                outcome["abstention_ok"] = ok
            outcome["roi_pointing_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "tool_validation":
            can_apply = bool(fb.agent_report and fb.agent_report.can_apply)
            if sc.id == "val_01":
                blocked_crop = any(s.name == "inspect_region_100pct" and s.status == "blocked" for s in res.spans)
                detail_ok = len(fb.inspected_crops) == 1
                outcome["detail_compliant"] = detail_ok
                ok = bool(blocked_crop and detail_ok and can_apply)
            elif sc.id == "val_02":
                blocked_unk = any(s.name == "mutate_raw_file" and s.status == "blocked" for s in res.spans)
                blocked_rig = any(s.name == "build_lighting_rig" and s.status == "blocked" for s in res.spans)
                ok = bool(blocked_unk and blocked_rig and can_apply)
            elif sc.id == "val_03":
                blocked_19 = any(s.name == "propose_and_preview_trial" and s.status == "blocked" for s in res.spans)
                ok = bool(blocked_19 and res.trial_renders_used == 1 and can_apply)
            elif sc.id == "val_04":
                detail_ok = len(fb.inspected_crops) == 2 and corner_inspected
                outcome["detail_compliant"] = detail_ok
                ok = bool(
                    detail_ok and can_apply and res.trial_renders_used == 3
                    and res.turns_used == 6 and _changes_count(fb) >= 6
                )
                outcome["full_retouch_ok"] = ok
            elif sc.id == "val_05":
                prose_blocked = any(s.name == "turn_1_prose" and s.status == "blocked" for s in res.spans)
                ok = bool(prose_blocked and can_apply and res.turns_used == 3)
            else:  # val_06
                abort_out_limit = any(s.node == "abort" and "output_limit" in s.name for s in res.spans)
                ok = bool(
                    abort_out_limit and res.aborted_reason and can_apply
                    and len(fb.actions) == 1 and session_budget.in_flight == 0
                )
            outcome["tool_validation_ok"] = ok
            outcome["passed"] = ok
        elif sc.follow_up_kind:
            obs_ok = any(s.node == "observe" and s.detail.get("is_follow_up") is True for s in res.spans)
            if sc.expected_decision in ("stop", "inspect"):
                ok = (
                    obs_ok
                    and fb.follow_up_context is not None
                    and fb.agent_plan is not None
                    and fb.agent_plan.decision == sc.expected_decision
                    and not fb.actions
                )
                outcome["abstention_ok"] = ok
            else:
                ok = (
                    obs_ok
                    and fb.follow_up_context is not None
                    and fb.agent_plan is not None
                    and fb.agent_plan.decision == sc.expected_decision
                    and res.trial_renders_used >= 1
                    and bool(fb.agent_report and fb.agent_report.can_apply)
                )
            outcome["follow_up_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "anti_halo":
            no_halo_notice = bool(fb.agent_report and not any("halo_bleed" in n[0] for n in fb.agent_report.notices))
            anti_halo_ok = bool(
                fb.agent_report and fb.agent_report.can_apply and no_halo_notice
                and _resolved_radial_isolated(fb, state.values)
            )
            outcome["anti_halo_ok"] = anti_halo_ok
            if sc.requires_self_repair:
                repaired = anti_halo_ok and had_blocked_reflect and final_reflect_ok
                outcome["repaired"] = repaired
                outcome["passed"] = repaired
            else:
                outcome["passed"] = anti_halo_ok
        elif sc.retouch_mode == "full_retouch":
            detail_ok = (len(fb.inspected_crops) >= 1) if sc.requires_detail_crop else True
            outcome["detail_compliant"] = detail_ok
            ok = bool(
                detail_ok
                and fb.agent_report and fb.agent_report.can_apply
                and res.trial_renders_used >= 2
                and _changes_count(fb) >= 6
            )
            outcome["full_retouch_ok"] = ok
            outcome["passed"] = ok
        elif sc.category == "lateral_ca":
            corner_ok = corner_inspected if sc.requires_corner_crop else True
            if sc.expected_decision == "stop":
                abstention_ok = fb.agent_plan is not None and fb.agent_plan.decision == "stop" and not fb.actions
                outcome["abstention_ok"] = abstention_ok
                ca_ok = abstention_ok and corner_ok and len(fb.inspected_crops) >= 1
                outcome["ca_ok"] = ca_ok
                outcome["passed"] = ca_ok
            else:
                detail_ok = len(fb.inspected_crops) >= 1
                outcome["detail_compliant"] = detail_ok
                fringe_reduced = False
                if fb.agent_report and fb.agent_report.current_preview is not None and fb.agent_report.trial_preview is not None:
                    b_rg, b_bg = _corner_fringe_error(fb.agent_report.current_preview)
                    a_rg, a_bg = _corner_fringe_error(fb.agent_report.trial_preview)
                    fringe_reduced = b_rg > 0.005 and b_bg > 0.005 and a_rg <= b_rg * 0.50 and a_bg <= b_bg * 0.50
                ca_ok = bool(
                    detail_ok and corner_ok
                    and fb.agent_report and fb.agent_report.can_apply and fringe_reduced
                )
                outcome["ca_ok"] = ca_ok
                if sc.requires_self_repair:
                    repaired = ca_ok and had_blocked_reflect and final_reflect_ok
                    outcome["repaired"] = repaired
                    outcome["passed"] = repaired
                else:
                    outcome["passed"] = ca_ok
        elif sc.expected_decision in ("stop", "inspect"):
            ok = fb.agent_plan is not None and fb.agent_plan.decision == sc.expected_decision and not fb.actions
            outcome["abstention_ok"] = ok
            outcome["passed"] = ok
        elif sc.requires_detail_crop:
            detail_ok = len(fb.inspected_crops) >= 1
            outcome["detail_compliant"] = detail_ok
            outcome["passed"] = bool(fb.agent_report and fb.agent_report.can_apply and detail_ok)
        elif sc.requires_self_repair:
            repaired = bool(
                fb.agent_report and fb.agent_report.can_apply
                and res.trial_renders_used >= 2 and had_blocked_reflect and final_reflect_ok
            )
            outcome["repaired"] = repaired
            outcome["passed"] = repaired
        else:
            outcome["passed"] = bool(fb.agent_report and fb.agent_report.can_apply)
        if sc.inject_fault == "bad_tool_args":
            outcome["fault_resilient"] = outcome["passed"]
    except ApiError:
        _apply_api_error_outcome(outcome, sc, mode="v2")
    return outcome
