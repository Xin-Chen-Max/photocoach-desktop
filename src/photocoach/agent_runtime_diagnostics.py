"""Trace replay validation, turn diagnostics, tool summaries, and convergence helpers.

Pure headless diagnostics module extracted from agent_runtime.py. Has zero
imports from agent_runtime, agent_runtime_grounding, coach_agent, api_coach,
PySide6, histogram, or UI modules.
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any

from .agent_memory import STYLE_PROFILE_AXIS_NAMES, TRAJECTORY_AXIS_NAMES
from .agent_tools import ToolCall, ToolContext
from .coach import CoachRequest
from .coach_actions import (
    ACTION_CONFLICT_CODES,
    CANDIDATE_STEER_ORDER,
    action_group_for_path,
    extract_action_items,
)
from .ollama_client import DEFAULT_NUM_CTX
from .telemetry import (
    GROUNDING_SPECS,
    VALID_BACKTRACK_REASONS as _VALID_BACKTRACK_REASONS,
    validate_grounding_block,
    validate_replay_bounded_float,
)


_TRAJECTORY_GUARD_KEYS = frozenset({
    "trajectory_active",
    "style_profile_active",
    "snapshots_analyzed",
    "style_profile_samples",
    "trajectory_risk",
    "guard_triggers",
    "style_drift_triggers",
    "final_within_guard",
    "overcooking_violations",
    "reversal_violations",
    "style_drift_parameters",
})
_TURN_TOKEN_BUDGET_INT_KEYS = (
    "system_tokens",
    "text_tokens",
    "image_tokens",
    "tool_schema_tokens",
    "format_schema_tokens",
    "reserved_output_tokens",
    "overhead_tokens",
    "estimated_prompt_tokens",
    "estimated_total_tokens",
    "image_count",
    "tool_image_count",
    "context_limit",
    "headroom_tokens",
    "overflow_tokens",
)
_TURN_TOKEN_BUDGET_KEYS = frozenset((*_TURN_TOKEN_BUDGET_INT_KEYS, "utilization_pct", "capped_at_max_ctx"))
_TOKEN_BUDGET_SUMMARY_INT_KEYS = (
    "turns_measured",
    "peak_estimated_prompt_tokens",
    "peak_estimated_total_tokens",
    "peak_text_tokens",
    "peak_image_tokens",
    "peak_tool_schema_tokens",
    "peak_format_schema_tokens",
    "max_context_limit",
    "min_headroom_tokens",
    "max_overflow_tokens",
    "capped_turns",
)
_TOKEN_BUDGET_SUMMARY_KEYS = frozenset((*_TOKEN_BUDGET_SUMMARY_INT_KEYS, "max_utilization_pct"))
_TURN_ENTRY_KEYS = frozenset({
    "turn", "status", "force_final", "protocol", "model", "input_tokens", "output_tokens",
    "cached_input_tokens", "retries", "tool_calls", "compaction", "token_budget", "payload_bytes",
    "ollama", "schema_drift", "error",
})
_TURN_COMPACTION_KEYS = frozenset({
    "compactor_enabled", "applied", "before_est_tokens", "after_est_tokens", "tokens_saved",
    "before_images", "after_images", "images_evicted", "payloads_compacted",
})
_TURN_OLLAMA_KEYS = frozenset({
    "num_ctx", "num_predict", "payload_images", "thinking_chars", "est_system_tokens",
    "est_text_tokens", "est_image_tokens", "est_tool_schema_tokens", "est_format_schema_tokens",
    "est_prompt_tokens", "est_total_tokens", "headroom_tokens", "overflow_tokens", "ctx_step_index",
    "total_duration_ms", "load_duration_ms", "prompt_eval_duration_ms", "eval_duration_ms",
    "eval_tok_per_sec", "utilization_pct", "think_disabled", "thinking_present",
    "capped_at_max_ctx", "done_reason",
})
_COMPACTION_SUMMARY_KEYS = frozenset({
    "turns_compacted", "total_tokens_saved", "total_images_evicted", "total_payloads_compacted",
    "max_images_before_compaction", "max_images_after_compaction", "max_est_tokens_after_compaction",
})
_OLLAMA_SUMMARY_KEYS = frozenset({
    "max_num_ctx", "turns_with_tool_calls", "total_tool_calls", "blocked_tool_calls",
    "prose_turns", "thinking_turns", "aborted_turns", "ctx_step_ups", "capped_turns",
    "min_headroom_tokens", "max_utilization_pct", "total_eval_ms", "total_load_ms", "total_prompt_eval_ms",
})
_TRIAL_LEDGER_ENTRY_KEYS = frozenset({
    "trial_index", "can_apply", "status", "rendered", "action_label",
    "score", "failed_checks", "warnings_count", "rank", "near_duplicate_of",
})
_BACKTRACKED_TRIAL_KEYS = frozenset({"from_trial_index", "to_trial_index", "from_score", "to_score", "reason"})
_FAULT_RECOVERY_KEYS = frozenset({
    "schema_drifts_recovered", "schema_drift_kinds", "repeated_tool_calls_blocked",
    "mask_bounds_rejected", "mask_coercions", "oscillations_detected", "forced_final_reason",
    "action_conflicts_blocked", "action_conflict_kinds", "partial_reedit_drops", "reedit_convergences",
})
_CANDIDATE_REFINEMENT_KEYS = frozenset({
    "steer_id", "trial_index", "selected_subset_only", "has_proposal",
    "within_scope", "changed", "out_of_scope", "magnitude_violations",
})
_VERIFICATION_GATE_KEYS = frozenset({
    "turn_policy", "max_llm_turns", "turns_used", "gate_rejections",
    "gate_rejection_reasons", "verified_count", "inferred_count", "unverified_count",
})
_replay_bounded_float = validate_replay_bounded_float


def _summarize_turn_diagnostics(
    per_turn: list[dict[str, Any]],
    protocol: str,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    comp_entries = [t.get("compaction") for t in per_turn if isinstance(t.get("compaction"), dict)]
    compaction_summary = {
        "turns_compacted": sum(1 for c in comp_entries if c.get("applied")),
        "total_tokens_saved": sum(int(c.get("tokens_saved") or 0) for c in comp_entries),
        "total_images_evicted": sum(int(c.get("images_evicted") or 0) for c in comp_entries),
        "total_payloads_compacted": sum(int(c.get("payloads_compacted") or 0) for c in comp_entries),
        "max_images_before_compaction": max((int(c.get("before_images") or 0) for c in comp_entries), default=0),
        "max_images_after_compaction": max((int(c.get("after_images") or 0) for c in comp_entries), default=0),
        "max_est_tokens_after_compaction": max((int(c.get("after_est_tokens") or 0) for c in comp_entries), default=0),
    }
    tb_entries = [t.get("token_budget") for t in per_turn if isinstance(t.get("token_budget"), dict)]
    token_budget_summary: dict[str, Any] | None = None
    if tb_entries:
        token_budget_summary = {
            "turns_measured": len(tb_entries),
            "peak_estimated_prompt_tokens": max(int(b.get("estimated_prompt_tokens") or 0) for b in tb_entries),
            "peak_estimated_total_tokens": max(int(b.get("estimated_total_tokens") or 0) for b in tb_entries),
            "peak_text_tokens": max(
                int(b.get("system_tokens") or 0) + int(b.get("text_tokens") or 0) for b in tb_entries
            ),
            "peak_image_tokens": max(int(b.get("image_tokens") or 0) for b in tb_entries),
            "peak_tool_schema_tokens": max(int(b.get("tool_schema_tokens") or 0) for b in tb_entries),
            "peak_format_schema_tokens": max(int(b.get("format_schema_tokens") or 0) for b in tb_entries),
            "max_context_limit": max(int(b.get("context_limit") or 0) for b in tb_entries),
            "min_headroom_tokens": min(int(b.get("headroom_tokens") or 0) for b in tb_entries),
            "max_overflow_tokens": max(int(b.get("overflow_tokens") or 0) for b in tb_entries),
            "max_utilization_pct": round(max(float(b.get("utilization_pct") or 0.0) for b in tb_entries), 1),
            "capped_turns": sum(1 for b in tb_entries if b.get("capped_at_max_ctx")),
        }
    ollama_summary: dict[str, Any] | None = None
    if protocol == "ollama":
        ol_entries = [t.get("ollama") for t in per_turn if isinstance(t.get("ollama"), dict)]
        tool_rows = [
            tc
            for t in per_turn
            for tc in (t.get("tool_calls") or ())
            if isinstance(tc, dict)
        ]
        headrooms = [int(o["headroom_tokens"]) for o in ol_entries if type(o.get("headroom_tokens")) is int]
        utils = [
            float(o["utilization_pct"])
            for o in ol_entries
            if isinstance(o.get("utilization_pct"), (int, float))
            and not isinstance(o.get("utilization_pct"), bool)
            and math.isfinite(float(o["utilization_pct"]))
        ]
        ollama_summary = {
            "max_num_ctx": max((int(o.get("num_ctx") or 0) for o in ol_entries), default=0),
            "turns_with_tool_calls": sum(1 for t in per_turn if (t.get("tool_calls") or ())),
            "total_tool_calls": len(tool_rows),
            "blocked_tool_calls": sum(1 for tc in tool_rows if not tc.get("ok")),
            "prose_turns": sum(1 for t in per_turn if t.get("status") == "prose"),
            "thinking_turns": sum(1 for o in ol_entries if o.get("thinking_present")),
            "aborted_turns": sum(1 for t in per_turn if t.get("status") == "aborted"),
            "ctx_step_ups": sum(
                1 for o in ol_entries if type(o.get("num_ctx")) is int and o["num_ctx"] > DEFAULT_NUM_CTX
            ),
            "capped_turns": sum(1 for o in ol_entries if o.get("capped_at_max_ctx") is True),
            "total_eval_ms": round(sum(float(o.get("eval_duration_ms") or 0.0) for o in ol_entries), 2),
            "total_load_ms": round(sum(float(o.get("load_duration_ms") or 0.0) for o in ol_entries), 2),
            "total_prompt_eval_ms": round(sum(float(o.get("prompt_eval_duration_ms") or 0.0) for o in ol_entries), 2),
        }
        if headrooms:
            ollama_summary["min_headroom_tokens"] = min(headrooms)
        if utils:
            ollama_summary["max_utilization_pct"] = round(max(utils), 1)
    return compaction_summary, token_budget_summary, ollama_summary


def _validate_conflict_codes(codes: Any, *, limit: int, label: str) -> None:
    if (
        not isinstance(codes, list)
        or len(codes) > limit
        or any(not isinstance(code, str) or code not in ACTION_CONFLICT_CODES for code in codes)
        or len(set(codes)) != len(codes)
    ):
        raise ValueError(f"Invalid {label} in trace record.")


def replay_run_record(record: dict[str, Any]) -> dict[str, Any]:
    """Deterministically validate and summarize an exported AgentRunResult record offline."""
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported agent trace record schema.")
    spans = record.get("spans", [])
    checkpoints = record.get("checkpoints", [])
    if not isinstance(spans, list) or not isinstance(checkpoints, list) or not spans:
        raise ValueError("Trace record contains invalid spans or checkpoints.")
    expected_nodes = {"observe", "reason", "tool_call", "trial_render", "reflect", "finalize", "abort"}
    for key in ("turns_used", "tool_calls_used", "trial_renders_used"):
        if type(record.get(key)) is not int or record[key] < 0:
            raise ValueError(f"Invalid {key} in trace record.")
    totals = {"input_tokens": 0, "output_tokens": 0}
    counted = set()
    duration_ms = 0.0
    for idx, span in enumerate(spans):
        if (
            not isinstance(span, dict) or type(span.get("step_index")) is not int or span["step_index"] != idx
            or not isinstance(span.get("node"), str) or span["node"] not in expected_nodes
        ):
            raise ValueError("Corrupted trace span sequence.")
        detail = span.get("detail", {})
        if not isinstance(detail, dict):
            raise ValueError("Invalid span detail in trace record.")
        if "conflict_codes" in detail:
            _validate_conflict_codes(detail["conflict_codes"], limit=8, label="span.detail.conflict_codes")
        duration_ms += _replay_bounded_float(
            span.get("duration_ms", 0.0), lo=0.0, hi=sys.float_info.max, label="span.duration_ms"
        )
        for key in totals:
            count = span.get(key)
            if count is not None:
                if type(count) is not int or count < 0:
                    raise ValueError(f"Invalid span.{key} in trace record.")
                totals[key] += count
                counted.add(key)
    if not math.isfinite(duration_ms):
        raise ValueError("Invalid total duration in trace record.")
    for key, actual in totals.items():
        expected = record.get(f"total_{key}")
        if expected is not None and (
            type(expected) is not int or expected < 0 or (key in counted and expected != actual)
        ):
            raise ValueError("Token ledger mismatch in trace replay.")
    compaction_summary = None
    token_budget_summary: dict[str, Any] | None = None
    per_turn_token_budgets: list[dict[str, Any]] = []
    ollama_summary = None
    trial_ledger: list[dict[str, Any]] | None = None
    backtracked_trial: dict[str, Any] | None = None
    fault_recovery: dict[str, Any] | None = None
    candidate_refinement: dict[str, Any] | None = None
    verification_gate: dict[str, Any] | None = None
    trajectory_guard: dict[str, Any] | None = None
    grounding_replayed: dict[str, dict[str, Any] | None] = {spec.name: None for spec in GROUNDING_SPECS}
    if "diagnostics" in record:
        diag = record["diagnostics"]
        if not isinstance(diag, dict):
            raise ValueError("Invalid diagnostics in trace record.")
        per_turn = diag.get("per_turn", [])
        if (
            not isinstance(per_turn, list)
            or len(per_turn) > 16
            or any(
                not isinstance(t, dict)
                or type(t.get("turn")) is not int
                or not 1 <= t["turn"] <= 64
                or not (set(t) <= _TURN_ENTRY_KEYS)
                for t in per_turn
            )
        ):
            raise ValueError("Invalid per-turn diagnostics in trace record.")
        for t in per_turn:
            if "cached_input_tokens" in t and t["cached_input_tokens"] is not None:
                if type(t["cached_input_tokens"]) is not int or not 0 <= t["cached_input_tokens"] <= 10_000_000:
                    raise ValueError("Invalid per-turn cached_input_tokens in trace record.")
            if "tool_calls" in t and t["tool_calls"] is not None:
                tc_list = t["tool_calls"]
                if not isinstance(tc_list, list) or len(tc_list) > 16 or any(not isinstance(tc, dict) for tc in tc_list):
                    raise ValueError("Invalid per-turn tool_calls in trace record.")
            if "schema_drift" in t and t["schema_drift"] is not None:
                sd_list = t["schema_drift"]
                if (
                    not isinstance(sd_list, list)
                    or len(sd_list) > 16
                    or any(not isinstance(s, str) or len(s) > 120 for s in sd_list)
                ):
                    raise ValueError("Invalid per-turn schema_drift in trace record.")
            if "compaction" in t and t["compaction"] is not None:
                comp = t["compaction"]
                if not isinstance(comp, dict) or not (set(comp) <= _TURN_COMPACTION_KEYS):
                    raise ValueError("Invalid per-turn compaction in trace record.")
            if "ollama" in t and t["ollama"] is not None:
                ol = t["ollama"]
                if not isinstance(ol, dict) or not (set(ol) <= _TURN_OLLAMA_KEYS):
                    raise ValueError("Invalid per-turn ollama in trace record.")
            if "token_budget" in t and t["token_budget"] is not None:
                tb = t["token_budget"]
                if not isinstance(tb, dict) or not tb or not (set(tb) <= _TURN_TOKEN_BUDGET_KEYS):
                    raise ValueError("Invalid per-turn token_budget keys in trace record.")
                for ikey in _TURN_TOKEN_BUDGET_INT_KEYS:
                    if ikey in tb and (type(tb[ikey]) is not int or not 0 <= tb[ikey] <= 10_000_000):
                        raise ValueError(f"Invalid per-turn token_budget.{ikey} in trace record.")
                if "utilization_pct" in tb:
                    _replay_bounded_float(tb["utilization_pct"], lo=0.0, hi=999.9, label="per-turn token_budget.utilization_pct")
                if "capped_at_max_ctx" in tb and type(tb["capped_at_max_ctx"]) is not bool:
                    raise ValueError("Invalid per-turn token_budget.capped_at_max_ctx in trace record.")
                per_turn_token_budgets.append(tb)
        if "compaction_summary" in diag and diag["compaction_summary"] is not None:
            cs = diag["compaction_summary"]
            if (
                not isinstance(cs, dict)
                or not (set(cs) <= _COMPACTION_SUMMARY_KEYS)
                or any(type(v) is not int or not 0 <= v <= 10_000_000 for v in cs.values())
            ):
                raise ValueError("Invalid compaction_summary in trace record.")
            compaction_summary = cs
        if "token_budget_summary" in diag and diag["token_budget_summary"] is not None:
            tbs = diag["token_budget_summary"]
            if not isinstance(tbs, dict) or not tbs or not (set(tbs) <= _TOKEN_BUDGET_SUMMARY_KEYS):
                raise ValueError("Invalid token_budget_summary keys in trace record.")
            for ikey in _TOKEN_BUDGET_SUMMARY_INT_KEYS:
                if ikey in tbs and (type(tbs[ikey]) is not int or not 0 <= tbs[ikey] <= 10_000_000):
                    raise ValueError(f"Invalid token_budget_summary.{ikey} in trace record.")
            if "max_utilization_pct" in tbs:
                _replay_bounded_float(tbs["max_utilization_pct"], lo=0.0, hi=999.9, label="token_budget_summary.max_utilization_pct")
            token_budget_summary = tbs
        if "ollama_summary" in diag and diag["ollama_summary"] is not None:
            os_val = diag["ollama_summary"]
            if not isinstance(os_val, dict) or not (set(os_val) <= _OLLAMA_SUMMARY_KEYS):
                raise ValueError("Invalid ollama_summary in trace record.")
            for k, v in os_val.items():
                if k in ("total_eval_ms", "total_load_ms", "total_prompt_eval_ms"):
                    _replay_bounded_float(v, lo=0.0, hi=86_400_000.0, label=f"ollama_summary.{k}")
                elif k == "max_utilization_pct":
                    _replay_bounded_float(v, lo=0.0, hi=999.9, label="ollama_summary.max_utilization_pct")
                elif type(v) is not int or not 0 <= v <= 10_000_000:
                    raise ValueError(f"Invalid ollama_summary.{k} in trace record.")
            ollama_summary = os_val
        if "trial_ledger" in diag and diag["trial_ledger"] is not None:
            raw_ledger = diag["trial_ledger"]
            if (
                not isinstance(raw_ledger, list)
                or len(raw_ledger) > 32
                or any(not isinstance(it, dict) or not (set(it) <= _TRIAL_LEDGER_ENTRY_KEYS) for it in raw_ledger)
            ):
                raise ValueError("Invalid trial_ledger in trace record.")
            for it in raw_ledger:
                if "rank" in it and it["rank"] is not None:
                    r_val = it["rank"]
                    if type(r_val) is not int or not 1 <= r_val <= 32:
                        raise ValueError("Invalid trial_ledger.rank in trace record.")
                if "near_duplicate_of" in it and it["near_duplicate_of"] is not None:
                    nd_val = it["near_duplicate_of"]
                    if type(nd_val) is not int or not 1 <= nd_val <= 32 or nd_val == it.get("trial_index"):
                        raise ValueError("Invalid trial_ledger.near_duplicate_of in trace record.")
            trial_ledger = raw_ledger
        if "backtracked_trial" in diag and diag["backtracked_trial"] is not None:
            raw_bt = diag["backtracked_trial"]
            if not isinstance(raw_bt, dict) or not (set(raw_bt) <= _BACKTRACKED_TRIAL_KEYS):
                raise ValueError("Invalid backtracked_trial in trace record.")
            to_idx = raw_bt.get("to_trial_index")
            if type(to_idx) is not int or not 1 <= to_idx <= 32:
                raise ValueError("Invalid backtracked_trial.to_trial_index in trace record.")
            if "from_trial_index" in raw_bt and raw_bt["from_trial_index"] is not None:
                from_idx = raw_bt["from_trial_index"]
                if type(from_idx) is not int or not 1 <= from_idx <= 32 or from_idx == to_idx:
                    raise ValueError("Invalid backtracked_trial.from_trial_index in trace record.")
            for skey in ("to_score", "from_score"):
                if skey in raw_bt and raw_bt[skey] is not None:
                    _replay_bounded_float(raw_bt[skey], lo=0.0, hi=100.0, label=f"backtracked_trial.{skey}")
            if "reason" in raw_bt and (
                not isinstance(raw_bt["reason"], str) or raw_bt["reason"] not in _VALID_BACKTRACK_REASONS
            ):
                raise ValueError("Invalid backtracked_trial.reason in trace record.")
            backtracked_trial = raw_bt
        if "fault_recovery" in diag and diag["fault_recovery"] is not None:
            raw_fr = diag["fault_recovery"]
            if not isinstance(raw_fr, dict) or not (set(raw_fr) <= _FAULT_RECOVERY_KEYS):
                raise ValueError("Invalid fault_recovery in trace record.")
            if "schema_drift_kinds" in raw_fr:
                kinds = raw_fr["schema_drift_kinds"]
                if not isinstance(kinds, list) or len(kinds) > 16 or any(not isinstance(x, str) or len(x) > 64 for x in kinds):
                    raise ValueError("Invalid fault_recovery.schema_drift_kinds in trace record.")
            for ikey in ("action_conflicts_blocked", "partial_reedit_drops", "reedit_convergences"):
                if ikey in raw_fr and (type(raw_fr[ikey]) is not int or not 0 <= raw_fr[ikey] <= 10_000):
                    raise ValueError(f"Invalid fault_recovery.{ikey} in trace record.")
            if "action_conflict_kinds" in raw_fr:
                _validate_conflict_codes(
                    raw_fr["action_conflict_kinds"], limit=16, label="fault_recovery.action_conflict_kinds"
                )
            fault_recovery = raw_fr
        if "candidate_refinement" in diag and diag["candidate_refinement"] is not None:
            raw_cr = diag["candidate_refinement"]
            if not isinstance(raw_cr, dict) or not (set(raw_cr) <= _CANDIDATE_REFINEMENT_KEYS) or raw_cr.get("steer_id") not in CANDIDATE_STEER_ORDER:
                raise ValueError("Invalid candidate_refinement in trace record.")
            if type(raw_cr.get("within_scope")) is not bool:
                raise ValueError("Invalid candidate_refinement.within_scope in trace record.")
            for bkey in ("has_proposal", "selected_subset_only"):
                if bkey in raw_cr and type(raw_cr[bkey]) is not bool:
                    raise ValueError(f"Invalid candidate_refinement.{bkey} in trace record.")
            if "trial_index" in raw_cr and raw_cr["trial_index"] is not None:
                if type(raw_cr["trial_index"]) is not int or not 1 <= raw_cr["trial_index"] <= 32:
                    raise ValueError("Invalid candidate_refinement.trial_index in trace record.")
            for lkey in ("changed", "out_of_scope", "magnitude_violations"):
                if lkey in raw_cr:
                    val = raw_cr[lkey]
                    if not isinstance(val, list) or len(val) > 32 or any(not isinstance(x, str) or len(x) > 64 for x in val):
                        raise ValueError(f"Invalid candidate_refinement.{lkey} in trace record.")
            candidate_refinement = raw_cr
        if "verification_gate" in diag and diag["verification_gate"] is not None:
            raw_vg = diag["verification_gate"]
            if not isinstance(raw_vg, dict) or not (set(raw_vg) <= _VERIFICATION_GATE_KEYS):
                raise ValueError("Invalid verification_gate in trace record.")
            if "gate_rejection_reasons" in raw_vg:
                reasons = raw_vg["gate_rejection_reasons"]
                if not isinstance(reasons, list) or len(reasons) > 16 or any(not isinstance(x, str) or len(x) > 120 for x in reasons):
                    raise ValueError("Invalid verification_gate.gate_rejection_reasons in trace record.")
            verification_gate = raw_vg
        if "trajectory_guard" in diag and diag["trajectory_guard"] is not None:
            raw_tg = diag["trajectory_guard"]
            if not isinstance(raw_tg, dict) or not (set(raw_tg) <= _TRAJECTORY_GUARD_KEYS):
                raise ValueError("Invalid trajectory_guard in trace record.")
            if raw_tg.get("trajectory_risk") not in ("low", "moderate", "high"):
                raise ValueError("Invalid trajectory_guard.trajectory_risk in trace record.")
            if type(raw_tg.get("final_within_guard")) is not bool:
                raise ValueError("Invalid trajectory_guard.final_within_guard in trace record.")
            for bkey in ("trajectory_active", "style_profile_active"):
                if bkey in raw_tg and type(raw_tg[bkey]) is not bool:
                    raise ValueError(f"Invalid trajectory_guard.{bkey} in trace record.")
            for ikey in ("snapshots_analyzed", "style_profile_samples", "guard_triggers", "style_drift_triggers"):
                if ikey in raw_tg and (type(raw_tg[ikey]) is not int or not 0 <= raw_tg[ikey] <= 100_000):
                    raise ValueError(f"Invalid trajectory_guard.{ikey} in trace record.")
            for lkey, allowed_axes in (
                ("overcooking_violations", TRAJECTORY_AXIS_NAMES),
                ("reversal_violations", TRAJECTORY_AXIS_NAMES),
                ("style_drift_parameters", STYLE_PROFILE_AXIS_NAMES),
            ):
                if lkey in raw_tg:
                    val = raw_tg[lkey]
                    if (
                        not isinstance(val, list)
                        or len(val) > 16
                        or any(not isinstance(x, str) or x not in allowed_axes for x in val)
                    ):
                        raise ValueError(f"Invalid trajectory_guard.{lkey} in trace record.")
            trajectory_guard = raw_tg
        for spec in GROUNDING_SPECS:
            if spec.name in diag and diag[spec.name] is not None:
                grounding_replayed[spec.name] = validate_grounding_block(spec, diag[spec.name])
    return {
        "valid": True,
        "nodes": [s["node"] for s in spans],
        "turns_used": record["turns_used"],
        "tool_calls_used": record["tool_calls_used"],
        "trial_renders_used": record["trial_renders_used"],
        "total_duration_ms": round(duration_ms, 2),
        "tokens": (totals["input_tokens"], totals["output_tokens"]) if counted else None,
        "can_apply": bool(record.get("can_apply")),
        "compaction_summary": compaction_summary,
        "token_budget_summary": token_budget_summary,
        "per_turn_token_budgets": per_turn_token_budgets,
        "ollama_summary": ollama_summary,
        "trial_ledger": trial_ledger,
        "backtracked_trial": backtracked_trial,
        "fault_recovery": fault_recovery,
        "candidate_refinement": candidate_refinement,
        "verification_gate": verification_gate,
        "trajectory_guard": trajectory_guard,
        **grounding_replayed,
    }


def _safe_float(value: Any, default: float) -> float:
    try:
        num = float(value)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _summarize_tool_call(call: ToolCall) -> tuple[dict[str, Any], str]:
    """Extract sanitized display metadata and an active-step hint for a ToolCall."""
    args = call.arguments if isinstance(call.arguments, dict) else {}
    name = call.name
    if name == "inspect_region_100pct":
        x = round(_safe_float(args.get("x_norm"), 0.5), 2)
        y = round(_safe_float(args.get("y_norm"), 0.5), 2)
        size = _safe_int(args.get("size_px"), 512)
        return {"x_norm": x, "y_norm": y, "size_px": size}, f"({x:.2f}, {y:.2f})"
    if name == "inspect_raw_headroom":
        x = round(_safe_float(args.get("x_norm"), 0.5), 2)
        y = round(_safe_float(args.get("y_norm"), 0.5), 2)
        patch = _safe_int(args.get("patch_px"), 64)
        return {"x_norm": x, "y_norm": y, "patch_px": patch}, f"({x:.2f}, {y:.2f})"
    if name == "analyze_color_zones":
        region = str(args.get("region", "whole") or "whole")[:24]
        return {"region": region}, region
    if name == "inspect_region_diagnostics":
        raw_box = args.get("box")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            coords = [round(_safe_float(v, 0.0), 2) for v in raw_box]
            return {"box": coords}, f"[{coords[0]:.2f}, {coords[1]:.2f}]–[{coords[2]:.2f}, {coords[3]:.2f}]"
        return {"box": "selected_region"}, "selected ROI"
    if name == "detect_scene_lighting_anchors":
        return {}, ""
    if name == "search_editing_playbook":
        query = " ".join(str(args.get("query", "")).split())[:48]
        return {"query": query}, query
    if name == "inspect_presets_and_snapshots":
        scope = str(args.get("scope", "all") or "all")[:16]
        return {"scope": scope}, scope
    if name == "build_lighting_rig":
        recipe = str(args.get("recipe", "spotlight"))[:24]
        direction = str(args.get("light_direction", "auto"))[:16]
        strength = str(args.get("strength", "moderate"))[:16]
        return {"recipe": recipe, "direction": direction, "strength": strength}, f"{recipe}, {direction}"
    if name == "propose_and_preview_trial":
        raw_actions = args.get("actions", [])
        params: list[str] = []
        if isinstance(raw_actions, list):
            for item in raw_actions:
                if isinstance(item, dict):
                    param = item.get("parameter")
                    if not isinstance(param, str) or not param:
                        op = item.get("operation")
                        if op == "set_curve":
                            param = "rgb_curve"
                        elif op == "set_wb":
                            param = "white_balance"
                        elif op == "create_mask":
                            param = "local_gradients"
                    if isinstance(param, str) and param and param not in params:
                        params.append(param)
                        if len(params) >= 4:
                            break
        wf = args.get("workflow", {})
        decision = str(wf.get("decision", ""))[:24] if isinstance(wf, dict) else ""
        return {"params": params, "decision": decision}, ", ".join(params)
    return {}, ""


def _actions_signature(actions: tuple[Any, ...], baseline_mask_ids: frozenset[str] = frozenset()) -> tuple[Any, ...]:
    if not actions:
        return ()
    action = actions[0]
    changes = action.changes or ((action.parameter, action.new_value),)
    sig_items: list[tuple[str, str]] = []
    for k, v in sorted(changes, key=lambda kv: kv[0]):
        if k == "local_gradients" and isinstance(v, tuple):
            norm = []
            for mask in v:
                if hasattr(mask, "to_dict"):
                    d = mask.to_dict()
                    if d.get("id") not in baseline_mask_ids:
                        d["id"] = "__new__"
                    norm.append(repr(sorted(d.items())))
                else:
                    norm.append(repr(mask))
            sig_items.append((k, "|".join(norm)))
        else:
            sig_items.append((k, repr(v)))
    return tuple(sig_items)


def _canonical_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {str(k): _canonical_json_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(v) for v in value]
    return repr(value)


def _canonical_tool_call_key(call: ToolCall, ctx: ToolContext) -> str:
    args = call.arguments if isinstance(call.arguments, dict) else {"raw": repr(call.arguments)}
    payload: dict[str, Any] = {"name": call.name, "args": _canonical_json_value(args)}
    if call.malformed_arguments:
        payload["malformed_arguments"] = True
    if call.name == "propose_and_preview_trial":
        # Allow retrying the same trial once 100% center/corner inspection unlocks previously gated parameters.
        payload["gate"] = [bool(ctx.inspected_100pct), bool(ctx.inspected_corner_100pct)]
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _extract_changes_numeric_params(
    changes: Any,
    baseline_mask_ids: frozenset[str] = frozenset(),
) -> dict[str, float]:
    """Extract numeric scalar, submodule, and local-mask parameters from EditValues or action changes."""
    out: dict[str, float] = {}
    for key, val in changes:
        if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
            out[str(key)] = float(val)
        elif key in ("lens_corrections", "detail"):
            for sub in (
                ("distortion", "vignetting_ev", "ca_red", "ca_blue")
                if key == "lens_corrections"
                else ("sharpening", "masking", "luminance_nr", "chroma_nr")
            ):
                if hasattr(val, sub):
                    sval = getattr(val, sub)
                    if not isinstance(sval, bool) and isinstance(sval, (int, float)) and math.isfinite(float(sval)):
                        out[f"{key}.{sub}"] = float(sval)
        elif key == "color_grading":
            for sub in ("blend", "balance"):
                if hasattr(val, sub):
                    sval = getattr(val, sub)
                    if not isinstance(sval, bool) and isinstance(sval, (int, float)) and math.isfinite(float(sval)):
                        out[f"color_grading.{sub}"] = float(sval)
            for zone in ("shadows", "midtones", "highlights"):
                wheel = getattr(val, zone, None)
                if wheel is not None:
                    for sub in ("saturation", "luminance"):
                        wval = getattr(wheel, sub, None)
                        if not isinstance(wval, bool) and isinstance(wval, (int, float)) and math.isfinite(float(wval)):
                            out[f"color_grading.{zone}.{sub}"] = float(wval)
        elif key == "color_mixer" and hasattr(val, "to_dict"):
            for band, axes in val.to_dict().items():
                if isinstance(axes, dict):
                    for axis, aval in axes.items():
                        if not isinstance(aval, bool) and isinstance(aval, (int, float)) and math.isfinite(float(aval)):
                            out[f"color_mixer.{band}.{axis}"] = float(aval)
        elif key == "local_gradients" and isinstance(val, tuple):
            new_idx = 0
            for mask in val:
                mid = str(getattr(mask, "id", "") or "")
                if mid and mid in baseline_mask_ids:
                    slot = mid
                else:
                    slot = f"new_{new_idx}"
                    new_idx += 1
                for field in (
                    "exposure_ev", "warmth", "highlights", "shadows",
                    "feather", "angle", "luma_min", "luma_max", "luma_feather",
                ):
                    mval = getattr(mask, field, None)
                    if not isinstance(mval, bool) and isinstance(mval, (int, float)) and math.isfinite(float(mval)):
                        out[f"local_gradients.{slot}.{field}"] = float(mval)
    return out


def _extract_numeric_trial_params(
    actions: tuple[Any, ...],
    baseline_mask_ids: frozenset[str] = frozenset(),
) -> dict[str, float]:
    """Extract resolved numeric parameter values from a CoachAction for oscillation checks."""
    if not actions:
        return {}
    action = actions[0]
    changes = action.changes or ((action.parameter, action.new_value),)
    return _extract_changes_numeric_params(changes, baseline_mask_ids)


def _baseline_numeric_params(request: CoachRequest, baseline_mask_ids: frozenset[str]) -> dict[str, float]:
    from .state import EditValues

    vals = EditValues.from_dict(request.parameters)
    pairs = tuple((k, getattr(vals, k)) for k in vals.__dataclass_fields__)
    return _extract_changes_numeric_params(pairs, baseline_mask_ids)


def _oscillation_eps(param: str) -> float:
    if (
        param.startswith("color_mixer.")
        or param.startswith("detail.")
        or param in ("lens_corrections.distortion", "lens_corrections.ca_red", "lens_corrections.ca_blue")
        or param.endswith(".angle")
    ):
        return 2.0
    return 0.05


def _detect_trial_oscillation(
    prior_sigs: list[tuple[Any, ...]],
    param_history: list[dict[str, float]],
    current_sig: tuple[Any, ...],
    current_params: dict[str, float],
    *,
    baseline_params: dict[str, float] | None = None,
    restored_controls: frozenset[str] = frozenset(),
    current_can_apply: bool,
    is_best: bool,
) -> dict[str, Any] | None:
    """Detect A->B->A signature cycles or divergent 3-step parameter sign reversals."""
    if current_sig and current_sig in prior_sigs:
        matched_idx = prior_sigs.index(current_sig) + 1
        return {
            "kind": "value_cycle",
            "matched_trial_index": matched_idx,
            "parameters": sorted(current_params.keys())[:6],
        }
    if len(param_history) < 2 or not current_params:
        return None
    p1, p2 = param_history[-2], param_history[-1]
    base_map = baseline_params or {}
    oscillating: list[str] = []
    for param, v3 in current_params.items():
        if param not in p1 and param not in p2:
            continue
        if current_can_apply and param in restored_controls and param not in p2:
            if param in p1 and abs(v3 - p1[param]) <= _oscillation_eps(param):
                continue
        default_base = base_map.get(param)
        if (
            default_base is None
            and param.startswith("local_gradients.new_")
            and param.rsplit(".", 1)[-1] in ("exposure_ev", "warmth", "highlights", "shadows")
        ):
            default_base = 0.0
        v1 = p1.get(param, default_base)
        v2 = p2.get(param, default_base)
        if v1 is None or v2 is None:
            continue
        d1 = v2 - v1
        d2 = v3 - v2
        eps = _oscillation_eps(param)
        if abs(d1) >= eps and abs(d2) >= eps and (d1 * d2) < 0.0:
            divergent = abs(d2) >= 0.85 * abs(d1) or (not current_can_apply) or ((not is_best) and abs(d2) > 0.65 * abs(d1) + 1e-6)
            if divergent:
                oscillating.append(param)
    if oscillating:
        return {
            "kind": "sign_reversal",
            "parameters": sorted(oscillating)[:6],
        }
    return None


def _extract_action_control_paths(
    actions: tuple[Any, ...],
    baseline_mask_ids: frozenset[str] = frozenset(),
) -> tuple[set[str], set[str]]:
    """Extract normalized control paths and darkroom groups from resolved CoachAction objects."""
    paths: set[str] = set()
    groups: set[str] = set()
    new_idx = 0
    new_id_map: dict[str, str] = {}
    for act in actions:
        for item in extract_action_items(act):
            raw_path = str(item.path or item.parameter or "")
            if raw_path.startswith("local_gradients."):
                parts = raw_path.split(".")
                mid = item.mask_id or (parts[1] if len(parts) >= 2 else "")
                if mid and mid not in baseline_mask_ids:
                    slot = new_id_map.setdefault(mid, f"new_{new_idx}")
                    if slot == f"new_{new_idx}":
                        new_idx += 1
                    norm = f"local_gradients.{slot}" + (f".{parts[2]}" if len(parts) >= 3 else "")
                else:
                    norm = raw_path
            else:
                norm = raw_path
            if norm:
                paths.add(norm)
                groups.add(action_group_for_path(norm))
    return paths, groups


def _extract_non_numeric_signature(actions: tuple[Any, ...]) -> tuple[Any, ...]:
    """Capture curve, WB, and local-mask geometry/type signatures so geometry edits never look converged."""
    sig: list[tuple[str, Any]] = []
    for act in actions:
        changes = act.changes or ((act.parameter, act.new_value),)
        for k, v in sorted(changes, key=lambda kv: kv[0]):
            if k == "rgb_curve":
                sig.append((k, repr(v)))
            elif k == "raw_options":
                sig.append((k, repr(v)))
            elif k == "color_grading":
                wheel_hues = tuple(
                    (zone, round(float(getattr(v, zone).hue), 2))
                    for zone in ("shadows", "midtones", "highlights")
                    if hasattr(v, zone) and float(getattr(v, zone).saturation) > 0.0
                )
                if wheel_hues:
                    sig.append((k, wheel_hues))
            elif k == "local_gradients" and isinstance(v, tuple):
                g_sig = []
                for mask in v:
                    if hasattr(mask, "to_dict"):
                        d = mask.to_dict()
                        g_sig.append((
                            type(mask).__name__,
                            d.get("start"),
                            d.get("end"),
                            d.get("inverted"),
                            d.get("enabled"),
                            d.get("edge_aware"),
                            d.get("strokes"),
                        ))
                sig.append((k, repr(g_sig)))
    return tuple(sig)


def _assess_reedit_convergence(
    *,
    prev_paths: set[str] | None,
    prev_groups: set[str],
    prev_params: dict[str, float],
    prev_non_numeric: tuple[Any, ...],
    prev_clean: bool,
    curr_paths: set[str],
    curr_groups: set[str],
    curr_params: dict[str, float],
    curr_non_numeric: tuple[Any, ...],
    current_can_apply: bool,
    current_clean: bool,
    needs_repair: bool,
    osc_info: dict[str, Any] | None,
    comparison: dict[str, Any] | None,
    turn: int,
    max_turns: int,
    trials_used: int,
    max_trials: int,
) -> dict[str, Any]:
    """Classify trial-to-trial convergence, dropped baseline edits, and remaining budget."""
    turns_remaining = max(0, int(max_turns) - int(turn))
    trials_remaining = max(0, int(max_trials) - int(trials_used))
    if prev_paths is None:
        return {
            "state": "initial",
            "turns_remaining": turns_remaining,
            "trials_remaining": trials_remaining,
            "changed_controls_vs_prev": sorted(curr_paths)[:12],
            "new_groups_added": sorted(curr_groups)[:8],
            "dropped_controls_vs_prev": [],
            "max_param_delta": None,
            "should_finalize": bool(current_clean and turns_remaining <= 1),
        }

    added_paths = sorted(curr_paths - prev_paths)
    dropped_paths = sorted(prev_paths - curr_paths)
    new_groups = sorted(curr_groups - prev_groups)
    changed_numeric: list[str] = []
    max_delta: float | None = None
    all_keys = sorted(set(prev_params) | set(curr_params))
    for key in all_keys:
        if key in prev_params and key in curr_params:
            diff = abs(float(curr_params[key]) - float(prev_params[key]))
            if max_delta is None or diff > max_delta:
                max_delta = diff
            if diff > 1e-6:
                changed_numeric.append(key)
        else:
            changed_numeric.append(key)
    changed_controls = sorted(set(added_paths) | set(dropped_paths) | set(changed_numeric))
    non_numeric_changed = curr_non_numeric != prev_non_numeric
    score_delta = comparison.get("score_delta") if isinstance(comparison, dict) else None
    regressed = (
        (not current_can_apply)
        or bool(comparison and comparison.get("should_backtrack"))
        or bool(comparison and comparison.get("trend") == "regressed")
    )
    all_small_numeric = (
        bool(curr_params)
        and all(
            abs(float(curr_params[k]) - float(prev_params[k])) < _oscillation_eps(k)
            for k in curr_params
            if k in prev_params
        )
    )
    small_score = score_delta is None or abs(float(score_delta)) < 0.5

    if osc_info is not None:
        state = "oscillating"
    elif prev_clean and current_can_apply and len(dropped_paths) >= 2 and bool(added_paths):
        state = "dropped_prior_edits"
    elif regressed:
        state = "regressed"
    elif (not prev_clean) and current_clean:
        state = "repaired"
    elif (
        prev_clean
        and current_clean
        and (not needs_repair)
        and curr_paths == prev_paths
        and (not non_numeric_changed)
        and max_delta is not None
        and all_small_numeric
        and small_score
    ):
        state = "converged"
    else:
        state = "progressing"

    return {
        "state": state,
        "turns_remaining": turns_remaining,
        "trials_remaining": trials_remaining,
        "changed_controls_vs_prev": changed_controls[:12],
        "new_groups_added": new_groups[:8],
        "dropped_controls_vs_prev": dropped_paths[:12],
        "max_param_delta": round(max_delta, 4) if max_delta is not None else None,
        "should_finalize": bool(
            state in ("converged", "oscillating") or (current_clean and turns_remaining <= 1)
        ),
    }
