"""Deterministic state-graph runtime, RunBudget, checkpoints, and replay for PhotoCoach Agent."""
from __future__ import annotations

from concurrent.futures import CancelledError
import copy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
import json
import math
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from .agent_memory import (
    STYLE_PROFILE_AXIS_NAMES,
    TRAJECTORY_AXIS_NAMES,
    _count_compacted_payloads,
    estimate_prompt_context_budget,
    evaluate_trial_trajectory_guard,
    measure_conversation_budget,
    validate_style_profile,
    validate_trajectory_digest,
)
from .agent_tools import ToolCall, ToolContext, ToolRegistry, ToolResult, build_default_tool_registry
from .api_coach import (
    _FINAL_SCHEMA_KEYS,
    AGENT_INSTRUCTIONS,
    FEEDBACK_SCHEMA,
    RETOUCH_AGENT_INSTRUCTIONS,
    ApiCoach,
    ApiError,
    TransportProgress,
    _ollama_feedback_schema,
    request_context,
)
from .budget import BudgetExceeded, SessionBudget
from .coach import CoachFeedback, CoachRequest, validate_candidate_refinement_context
from .coach_actions import CANDIDATE_STEER_ORDER, analyze_scene_lighting, candidate_style_drift, values_after_action
from .coach_agent import (
    _BACKTRACK_SCORE_MARGIN,
    MAX_TRIAL_CANDIDATES,
    AgentReport,
    TrialCandidate,
    action_policy,
    analyze_rgb_curve,
    evaluate_trial_candidate,
    score_trial_candidate,
)
from .ollama_client import DEFAULT_NUM_CTX
from .state import IDENTITY_CURVE, EditState, EditValues
from .telemetry import (
    GROUNDING_SPECS,
    _VALID_BACKDROP_BLEED_KINDS,
    _VALID_CLIP_KINDS,
    _VALID_COLOR_BALANCE_KINDS,
    _VALID_COLOR_CAST_DIRECTIONS,
    _VALID_CURVE_STATUSES,
    _VALID_MASK_STACK_KINDS,
    _VALID_SHADOW_CHROMATIC_TONES,
    _VALID_SHADOW_CRUSH_KINDS,
    forbidden_trace_literals,
    populate_grounding_finalize_detail,
    sanitize_trace_value,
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
    "retries", "tool_calls", "compaction", "token_budget", "payload_bytes", "ollama", "schema_drift", "error",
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
    "score", "failed_checks", "warnings_count",
})
_BACKTRACKED_TRIAL_KEYS = frozenset({"from_trial_index", "to_trial_index", "from_score", "to_score", "reason"})
_VALID_BACKTRACK_REASONS = frozenset({
    "fallback_best_candidate",
    "omitted_actions_recovered_best",
    "final_blocked",
    "final_score_regressed",
})
_FAULT_RECOVERY_KEYS = frozenset({
    "schema_drifts_recovered", "schema_drift_kinds", "repeated_tool_calls_blocked",
    "mask_bounds_rejected", "mask_coercions", "oscillations_detected", "forced_final_reason",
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


AUTO_LOCAL_MAX_TURNS = 8
AUTO_CLOUD_MAX_TURNS = 5
MAX_HARD_TURN_LIMIT = 16
TURN_POLICIES = ("auto", "custom")


def _values_after_actions(values: Any, actions: Any) -> Any:
    """Apply every EditValues-touching action in order; non-value actions are skipped.

    Falls back to the unchanged baseline when no action touches EditValues.
    """
    if actions is None:
        return values
    seq = actions if isinstance(actions, (tuple, list)) else (actions,)
    cur = values
    for act in seq:
        nxt = values_after_action(cur, act)
        if nxt is not None:
            cur = nxt
    return cur


def auto_turn_limit_for_protocol(protocol: str) -> int:
    """Return the built-in tiered safety hard cap for Auto adaptive turn management."""
    return AUTO_LOCAL_MAX_TURNS if str(protocol or "").strip().lower() == "ollama" else AUTO_CLOUD_MAX_TURNS


def resolve_run_budget(
    protocol: str,
    *,
    turn_policy: str = "auto",
    custom_max_turns: int | None = None,
    custom_max_trials: int | None = None,
    timeout_seconds: float = 90.0,
    retouch_mode: str = "full_retouch",
    max_run_usd: Decimal | None = None,
    verify_before_finalize: bool = True,
) -> "RunBudget":
    """Resolve an explicit RunBudget honoring Auto tiered caps or explicit user overrides."""
    policy = str(turn_policy or "auto").strip().lower()
    if policy not in TURN_POLICIES:
        raise ValueError("turn_policy must be 'auto' or 'custom'.")
    if policy == "custom" and custom_max_turns is not None:
        if isinstance(custom_max_turns, bool) or not isinstance(custom_max_turns, int):
            raise ValueError("custom_max_turns must be an integer.")
        max_turns = max(1, min(MAX_HARD_TURN_LIMIT, custom_max_turns))
    else:
        max_turns = auto_turn_limit_for_protocol(protocol)
    default_trials = min(10, max(3, max_turns - 1)) if max_turns > 1 else 0
    if custom_max_trials is not None:
        if isinstance(custom_max_trials, bool) or not isinstance(custom_max_trials, int):
            raise ValueError("custom_max_trials must be an integer.")
        max_trials = max(0, min(10, custom_max_trials))
    else:
        max_trials = default_trials
    mode = "coach" if max_turns <= 1 else retouch_mode
    return RunBudget(
        max_llm_turns=max_turns,
        max_tool_calls=min(48, max(12, max_turns * 4)) if max_turns > 1 else 0,
        max_trial_renders=max_trials,
        max_wall_seconds=min(3600.0, max(120.0, float(timeout_seconds) * max_turns)),
        max_run_usd=max_run_usd,
        retouch_mode=mode,
        turn_policy=policy,
        verify_before_finalize=bool(verify_before_finalize),
    )


@dataclass(frozen=True)
class RunBudget:
    max_llm_turns: int = 3
    max_tool_calls: int = 8
    max_trial_renders: int = 3
    max_wall_seconds: float = 120.0
    max_run_usd: Decimal | None = None
    retouch_mode: str = "coach"
    turn_policy: str = "auto"
    verify_before_finalize: bool = True

    def __post_init__(self):
        if type(self.max_llm_turns) is not int or not 1 <= self.max_llm_turns <= MAX_HARD_TURN_LIMIT:
            raise ValueError(f"max_llm_turns must be between 1 and {MAX_HARD_TURN_LIMIT}.")
        if type(self.max_tool_calls) is not int or not 0 <= self.max_tool_calls <= 48:
            raise ValueError("max_tool_calls must be between 0 and 48.")
        if type(self.max_trial_renders) is not int or not 0 <= self.max_trial_renders <= 10:
            raise ValueError("max_trial_renders must be between 0 and 10.")
        if self.max_wall_seconds <= 0 or self.max_wall_seconds > 3600:
            raise ValueError("max_wall_seconds must be in (0, 3600].")
        if self.retouch_mode not in ("coach", "full_retouch"):
            raise ValueError("retouch_mode must be 'coach' or 'full_retouch'.")
        if self.turn_policy not in TURN_POLICIES:
            raise ValueError("turn_policy must be 'auto' or 'custom'.")
        if type(self.verify_before_finalize) is not bool:
            raise ValueError("verify_before_finalize must be a bool.")


@dataclass(frozen=True)
class TraceSpan:
    step_index: int
    node: str  # observe | reason | tool_call | trial_render | reflect | finalize | abort
    name: str
    started_ms: float
    duration_ms: float
    status: str  # ok | blocked | cancelled | error
    input_tokens: int | None = None
    output_tokens: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentCheckpoint:
    step_index: int
    node: str
    turn: int
    tool_calls_used: int
    trial_renders_used: int
    tokens_in: int
    tokens_out: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentRunResult:
    feedback: CoachFeedback
    spans: tuple[TraceSpan, ...]
    checkpoints: tuple[AgentCheckpoint, ...]
    total_input_tokens: int | None
    total_output_tokens: int | None
    turns_used: int
    tool_calls_used: int
    trial_renders_used: int
    live_photo_response: bool = False
    aborted_reason: str = ""
    protocol: str = ""
    model: str = ""
    turn_diagnostics: tuple[dict[str, Any], ...] = ()
    trial_ledger: tuple[dict[str, Any], ...] = ()
    backtracked_trial: dict[str, Any] | None = None
    fault_recovery: dict[str, Any] = field(default_factory=dict)
    candidate_refinement: dict[str, Any] | None = None
    verification_gate: dict[str, Any] = field(default_factory=dict)
    trajectory_guard: dict[str, Any] | None = None
    clipping_grounding: dict[str, Any] | None = None
    shadow_grounding: dict[str, Any] | None = None
    curve_grounding: dict[str, Any] | None = None
    color_balance_grounding: dict[str, Any] | None = None
    mask_stack_grounding: dict[str, Any] | None = None
    forbidden_literals: tuple[str, ...] = field(default=(), repr=False, compare=False)

    def to_record(self, request: CoachRequest | None = None) -> dict[str, Any]:
        """Export a sanitized, path-free, credential-free replay record."""
        per_turn = [dict(item) for item in self.turn_diagnostics]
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
        if self.protocol == "ollama":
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
        record = {
            "schema_version": 1,
            "state_version": self.feedback.state_version,
            "pipeline_version": request.pipeline_version if request else "",
            "protocol": self.protocol,
            "model": self.model,
            "turns_used": self.turns_used,
            "tool_calls_used": self.tool_calls_used,
            "trial_renders_used": self.trial_renders_used,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "aborted_reason": self.aborted_reason,
            "decision": self.feedback.agent_plan.decision if self.feedback.agent_plan else "legacy",
            "can_apply": bool(self.feedback.agent_report and self.feedback.agent_report.can_apply),
            "actions_count": len(self.feedback.actions),
            "spans": [span.to_dict() for span in self.spans],
            "checkpoints": [cp.to_dict() for cp in self.checkpoints],
            "diagnostics": {
                "per_turn": per_turn,
                "compaction_summary": compaction_summary,
                "token_budget_summary": token_budget_summary,
                "ollama_summary": ollama_summary,
                "trial_ledger": [dict(item) for item in self.trial_ledger],
                "backtracked_trial": dict(self.backtracked_trial) if self.backtracked_trial else None,
                "fault_recovery": dict(self.fault_recovery) if self.fault_recovery else None,
                "candidate_refinement": dict(self.candidate_refinement) if self.candidate_refinement else None,
                "verification_gate": dict(self.verification_gate) if self.verification_gate else None,
                "trajectory_guard": dict(self.trajectory_guard) if self.trajectory_guard else None,
                **{
                    spec.name: (dict(v) if (v := getattr(self, spec.name)) else None)
                    for spec in GROUNDING_SPECS
                },
            },
        }
        lits = self.forbidden_literals or forbidden_trace_literals(None, request)
        return sanitize_trace_value(record, forbidden_literals=lits)


def replay_run_record(record: dict[str, Any]) -> dict[str, Any]:
    """Deterministically validate and summarize an exported AgentRunResult record offline."""
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported agent trace record schema.")
    spans = record.get("spans", [])
    checkpoints = record.get("checkpoints", [])
    if not isinstance(spans, list) or not isinstance(checkpoints, list) or not spans:
        raise ValueError("Trace record contains invalid spans or checkpoints.")
    expected_nodes = {"observe", "reason", "tool_call", "trial_render", "reflect", "finalize", "abort"}
    total_in = 0
    total_out = 0
    has_token_counts = False
    for idx, span in enumerate(spans):
        if span.get("step_index") != idx or span.get("node") not in expected_nodes:
            raise ValueError("Corrupted trace span sequence.")
        if span.get("input_tokens") is not None:
            total_in += int(span["input_tokens"])
            has_token_counts = True
        if span.get("output_tokens") is not None:
            total_out += int(span["output_tokens"])
            has_token_counts = True
    if has_token_counts and record.get("total_input_tokens") is not None and total_in != record["total_input_tokens"]:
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
        "total_duration_ms": round(sum(float(s.get("duration_ms", 0.0)) for s in spans), 2),
        "tokens": (total_in, total_out) if has_token_counts else None,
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


class AgentProgress(TransportProgress):
    """Thread-safe transport + multi-step agent loop progress snapshot."""

    def __init__(self, max_turns: int = 1):
        super().__init__()
        self._agent_lock = threading.Lock()
        self._turn = 0
        self._max_turns = max(1, int(max_turns))
        self._step_label = ""
        self._active_detail = ""
        self._spans: tuple[TraceSpan, ...] = ()

    def set_agent_step(self, turn: int, max_turns: int, label: str, *, detail: str = "") -> None:
        with self._agent_lock:
            self._turn = int(turn)
            self._max_turns = max(1, int(max_turns))
            self._step_label = str(label)
            self._active_detail = str(detail)

    def agent_snapshot(self) -> tuple[int, int, str]:
        with self._agent_lock:
            return self._turn, self._max_turns, self._step_label

    def record_spans(self, spans: list[TraceSpan] | tuple[TraceSpan, ...]) -> None:
        with self._agent_lock:
            self._spans = tuple(spans)

    def live_trace_snapshot(self) -> tuple[int, int, str, str, tuple[TraceSpan, ...]]:
        with self._agent_lock:
            return self._turn, self._max_turns, self._step_label, self._active_detail, self._spans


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


class AgentRuntime:
    """Bounded Observe -> Reason -> Tool -> Render -> Reflect -> Finalize loop."""

    def __init__(
        self,
        adapter: ApiCoach,
        registry: ToolRegistry | None = None,
        *,
        run_budget: RunBudget = RunBudget(),
        session_budget: SessionBudget | None = None,
        playbook: Any | None = None,
        style_memory_snippet: str = "",
        working_memory_snippet: str = "",
        trajectory_digest: dict[str, Any] | None = None,
        style_profile: dict[str, Any] | None = None,
        compactor: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.adapter = adapter
        self.registry = registry if registry is not None else build_default_tool_registry()
        self.run_budget = run_budget
        self.session_budget = session_budget
        self.playbook = playbook
        self.style_memory_snippet = style_memory_snippet.strip()
        self.working_memory_snippet = working_memory_snippet.strip()
        self.trajectory_digest = validate_trajectory_digest(trajectory_digest)
        self.style_profile = validate_style_profile(style_profile)
        self.compactor = compactor

    def run(
        self,
        request: CoachRequest,
        *,
        state: EditState | None = None,
        include_before: bool = True,
        render_trial: Callable[[EditValues], np.ndarray] | None = None,
        render_crop_100pct: Callable[..., tuple[np.ndarray, dict[str, Any]]] | None = None,
        inspect_cfa: Callable[..., dict[str, Any]] | None = None,
        user_presets: tuple[Any, ...] = (),
        snapshots: tuple[Any, ...] = (),
        cancel: threading.Event | None = None,
        progress: TransportProgress | None = None,
        stale_check: Callable[[], bool] | None = None,
        initial_ticket: str | None = None,
    ) -> AgentRunResult:
        cancel = cancel if cancel is not None else threading.Event()
        t_start = time.monotonic()
        deadline = t_start + self.run_budget.max_wall_seconds

        def ensure_active() -> None:
            if cancel.is_set() or (stale_check is not None and stale_check()):
                raise ApiError("cancelled")
            if time.monotonic() >= deadline:
                raise ApiError("timeout", elapsed_seconds=time.monotonic() - t_start,
                               timeout_seconds=self.run_budget.max_wall_seconds)

        ensure_active()
        ctx = ToolContext(
            request=request,
            state=state,
            render_trial=render_trial,
            render_crop_100pct=render_crop_100pct,
            inspect_cfa=inspect_cfa,
            playbook=self.playbook,
            user_presets=tuple(user_presets or ()),
            snapshots=tuple(snapshots or ()),
            cancel=cancel,
            max_trials=self.run_budget.max_trial_renders,
        )

        spans: list[TraceSpan] = []
        checkpoints: list[AgentCheckpoint] = []
        total_in = 0
        total_out = 0
        has_in = False
        has_out = False
        turns_used = 0
        tool_calls_used = 0

        def add_span(node: str, name: str, started: float, status: str, *,
                     in_tok: int | None = None, out_tok: int | None = None,
                     detail: dict[str, Any] | None = None) -> None:
            now = time.monotonic()
            idx = len(spans)
            spans.append(TraceSpan(
                step_index=idx,
                node=node,
                name=name,
                started_ms=round((started - t_start) * 1000.0, 2),
                duration_ms=round(max(0.0, (now - started) * 1000.0), 2),
                status=status,
                input_tokens=in_tok,
                output_tokens=out_tok,
                detail=detail or {},
            ))
            checkpoints.append(AgentCheckpoint(
                step_index=idx,
                node=node,
                turn=turns_used,
                tool_calls_used=tool_calls_used,
                trial_renders_used=ctx.trial_count,
                tokens_in=total_in,
                tokens_out=total_out,
                status=status,
            ))
            if isinstance(progress, AgentProgress):
                progress.record_spans(spans)

        # 1. Observe phase: prepare bounded context + optional playbook, pre-anchors & memory hints
        obs_start = time.monotonic()
        ctx_dict = request_context(request, include_before=include_before)
        query_text = f"{request.question} {request.goal}".strip()
        if re.search(
            r"\b(?:spotlight|key[ _]?light|sunbeam|backlight|window[ _]?light|mountain[ _]?beam|lighting|light|mask|gradient)s?\b|"
            r"聚光|追光|补光|人造光|逆光|侧光|丁达尔|耶稣光|打光|光照|局部|蒙版|渐变",
            query_text,
            re.I,
        ):
            try:
                pre_anchors = analyze_scene_lighting(request.current_preview, request.question, request.goal)
                if pre_anchors:
                    ctx_dict["precomputed_lighting_anchors"] = {
                        "source_x": pre_anchors.get("source_x"),
                        "source_y": pre_anchors.get("source_y"),
                        "horizon_y": pre_anchors.get("horizon_y"),
                        "subject_candidates": (pre_anchors.get("subject_candidates") or ())[:3],
                    }
            except Exception:
                pass
        if self.playbook is not None:
            pb_query = (f"follow up review {query_text}".strip() if request.follow_up is not None
                        else (query_text or "exposure tone color balance"))
            hints = self.playbook.search(pb_query, top_k=2)
            if hints:
                ctx_dict["playbook_hints"] = hints
        if self.working_memory_snippet:
            ctx_dict["session_working_memory"] = self.working_memory_snippet
        if self.style_memory_snippet:
            ctx_dict["user_style_preferences"] = self.style_memory_snippet
        traj_digest = validate_trajectory_digest(self.trajectory_digest)
        if traj_digest is not None and not (
            traj_digest["snapshots_analyzed"] >= 2
            or traj_digest["risk_level"] != "low"
            or traj_digest["undo_count"] > 0
        ):
            traj_digest = None
        if traj_digest is not None:
            ctx_dict["session_edit_trajectory"] = copy.deepcopy(traj_digest)
        validated_style = validate_style_profile(self.style_profile)
        active_style_profile = (
            validated_style
            if (validated_style is not None and validated_style["sample_count"] >= 2 and validated_style["axes"])
            else None
        )
        user_text = json.dumps(ctx_dict, ensure_ascii=False, allow_nan=False)
        images = [("Before this editing round", request.before_preview)] if include_before else []
        images.append(("Current effect", request.current_preview))
        messages: list[dict[str, Any]] = [{"role": "user", "text": user_text, "images": images}]
        cand_ref = validate_candidate_refinement_context(getattr(request, "candidate_refinement", None))
        cand_ref_evs: tuple[str, EditValues, EditValues, EditValues] | None = None
        if cand_ref is not None:
            cand_ref_evs = (
                cand_ref["steer_id"],
                EditValues.from_dict(cand_ref["base_parameters"]),
                EditValues.from_dict(cand_ref["candidate_parameters"]),
                EditValues.from_dict(request.parameters),
            )
        live_ev = EditValues.from_dict(request.parameters)
        app_ev = ctx_dict.get("application_evidence") or {}
        hist_clip_obs = app_ev.get("histogram_clipping") or {}
        roi_clip_obs = app_ev.get("roi_histogram_clipping")
        whole_clip_kind = str(hist_clip_obs.get("highlight_clip_kind") or "none")
        if whole_clip_kind not in _VALID_CLIP_KINDS:
            whole_clip_kind = "none"
        whole_white_pct = round(float(hist_clip_obs.get("white_percent") or 0.0), 2)
        whole_all_white_pct = round(float(hist_clip_obs.get("all_white_percent") or 0.0), 2)
        whole_shadow_kind = str(hist_clip_obs.get("shadow_crush_kind") or "none")
        if whole_shadow_kind not in _VALID_SHADOW_CRUSH_KINDS:
            whole_shadow_kind = "none"
        whole_shadow_tone = str(hist_clip_obs.get("shadow_chromatic_tone") or "neutral")
        if whole_shadow_tone not in _VALID_SHADOW_CHROMATIC_TONES:
            whole_shadow_tone = "neutral"
        whole_black_pct = round(max(0.0, min(100.0, _safe_float(hist_clip_obs.get("black_percent"), 0.0))), 2)
        whole_any_black_pct = round(
            max(0.0, min(100.0, _safe_float(hist_clip_obs.get("any_channel_black_percent"), 0.0))), 2
        )
        whole_all_near_black_pct = round(
            max(0.0, min(100.0, _safe_float(hist_clip_obs.get("all_near_black_percent"), 0.0))), 2
        )
        roi_clip_kind: str | None = None
        roi_white_pct: float | None = None
        roi_all_white_pct: float | None = None
        roi_shadow_kind: str | None = None
        roi_shadow_tone: str | None = None
        roi_black_pct: float | None = None
        roi_any_black_pct: float | None = None
        roi_all_near_black_pct: float | None = None
        if isinstance(roi_clip_obs, dict):
            rk = str(roi_clip_obs.get("highlight_clip_kind") or "none")
            roi_clip_kind = rk if rk in _VALID_CLIP_KINDS else "none"
            roi_white_pct = round(float(roi_clip_obs.get("white_percent") or 0.0), 2)
            roi_all_white_pct = round(float(roi_clip_obs.get("all_white_percent") or 0.0), 2)
            rsk = str(roi_clip_obs.get("shadow_crush_kind") or "none")
            roi_shadow_kind = rsk if rsk in _VALID_SHADOW_CRUSH_KINDS else "none"
            rst = str(roi_clip_obs.get("shadow_chromatic_tone") or "neutral")
            roi_shadow_tone = rst if rst in _VALID_SHADOW_CHROMATIC_TONES else "neutral"
            roi_black_pct = round(max(0.0, min(100.0, _safe_float(roi_clip_obs.get("black_percent"), 0.0))), 2)
            roi_any_black_pct = round(
                max(0.0, min(100.0, _safe_float(roi_clip_obs.get("any_channel_black_percent"), 0.0))), 2
            )
            roi_all_near_black_pct = round(
                max(0.0, min(100.0, _safe_float(roi_clip_obs.get("all_near_black_percent"), 0.0))), 2
            )
        curve_obs = app_ev.get("curve_diagnostics") or {}
        baseline_curve_status = str(curve_obs.get("status") or "identity")
        if baseline_curve_status not in _VALID_CURVE_STATUSES:
            baseline_curve_status = "identity"
        baseline_black_y = round(max(0.0, min(1.0, _safe_float(curve_obs.get("black_point_y"), 0.0))), 4)
        baseline_mid_slope = round(max(-10_000.0, min(10_000.0, _safe_float(curve_obs.get("midtone_max_slope"), 1.0))), 4)
        cb_obs = app_ev.get("color_balance") or {}
        roi_cb_obs = app_ev.get("roi_color_balance")
        whole_balance_kind = str(cb_obs.get("color_balance_kind") or "neutral")
        if whole_balance_kind not in _VALID_COLOR_BALANCE_KINDS:
            whole_balance_kind = "neutral"
        whole_dominant_cast = str(cb_obs.get("dominant_cast") or "neutral")
        if whole_dominant_cast not in _VALID_COLOR_CAST_DIRECTIONS:
            whole_dominant_cast = "neutral"
        cb_zones_obs = cb_obs.get("zones") or {}
        cb_mid_obs = cb_zones_obs.get("midtones") if isinstance(cb_zones_obs, dict) else {}
        cb_ng_obs = cb_obs.get("neutral_gray") if isinstance(cb_obs.get("neutral_gray"), dict) else {}
        whole_midtone_chroma = round(max(0.0, min(300.0, _safe_float((cb_mid_obs or {}).get("chroma"), 0.0))), 2)
        whole_neutral_chroma = round(max(0.0, min(300.0, _safe_float(cb_ng_obs.get("chroma"), 0.0))), 2)
        roi_balance_kind: str | None = None
        roi_dominant_cast: str | None = None
        if isinstance(roi_cb_obs, dict):
            rbk = str(roi_cb_obs.get("color_balance_kind") or "neutral")
            roi_balance_kind = rbk if rbk in _VALID_COLOR_BALANCE_KINDS else "neutral"
            rdc = str(roi_cb_obs.get("dominant_cast") or "neutral")
            roi_dominant_cast = rdc if rdc in _VALID_COLOR_CAST_DIRECTIONS else "neutral"
        ms_obs = app_ev.get("mask_stack") or {}
        baseline_stack_kind = str(ms_obs.get("mask_stack_kind") or "none")
        if baseline_stack_kind not in _VALID_MASK_STACK_KINDS:
            baseline_stack_kind = "none"
        baseline_active_masks = max(0, min(4, _safe_int(ms_obs.get("active_mask_count"), 0)))
        baseline_isolated_masks = max(0, min(4, _safe_int(ms_obs.get("isolated_mask_count"), 0)))
        baseline_overlap_pct = round(
            max(0.0, min(100.0, _safe_float(ms_obs.get("overlap_fraction"), 0.0) * 100.0)), 2
        )
        ms_pos_b = _safe_float(ms_obs.get("peak_positive_ev"), 0.0)
        ms_neg_b = _safe_float(ms_obs.get("peak_negative_ev"), 0.0)
        baseline_peak_ev = round(
            max(-12.0, min(12.0, ms_neg_b if abs(ms_neg_b) > abs(ms_pos_b) else ms_pos_b)), 2
        )

        obs_detail: dict[str, Any] = {
            "include_before": include_before,
            "tools": len(self.registry.specs()),
            "is_follow_up": bool(request.follow_up),
            "has_selected_region": getattr(request, "roi", None) is not None,
            "has_candidate_refinement": cand_ref is not None,
            "has_trajectory_digest": traj_digest is not None,
            "has_style_profile": active_style_profile is not None,
            "user_presets_count": len(ctx.user_presets),
            "snapshots_count": len(ctx.snapshots),
            "highlight_clip_kind": whole_clip_kind,
            "white_percent": whole_white_pct,
            "all_white_percent": whole_all_white_pct,
            "shadow_crush_kind": whole_shadow_kind,
            "shadow_chromatic_tone": whole_shadow_tone,
            "black_percent": whole_black_pct,
            "all_near_black_percent": whole_all_near_black_pct,
        }
        if baseline_curve_status != "identity":
            obs_detail["curve_status"] = baseline_curve_status
            obs_detail["curve_black_point_y"] = baseline_black_y
            obs_detail["curve_midtone_max_slope"] = baseline_mid_slope
        if roi_clip_kind is not None:
            obs_detail["roi_highlight_clip_kind"] = roi_clip_kind
            obs_detail["roi_all_white_percent"] = roi_all_white_pct
        if roi_shadow_kind is not None:
            obs_detail["roi_shadow_crush_kind"] = roi_shadow_kind
            obs_detail["roi_shadow_chromatic_tone"] = roi_shadow_tone
            obs_detail["roi_all_near_black_percent"] = roi_all_near_black_pct
        if whole_balance_kind != "neutral" or whole_dominant_cast != "neutral":
            obs_detail["color_balance_kind"] = whole_balance_kind
            obs_detail["dominant_cast"] = whole_dominant_cast
            obs_detail["midtone_chroma"] = whole_midtone_chroma
            obs_detail["neutral_chroma"] = whole_neutral_chroma
        if roi_balance_kind is not None:
            obs_detail["roi_balance_kind"] = roi_balance_kind
            obs_detail["roi_dominant_cast"] = roi_dominant_cast
        if baseline_active_masks > 0 or baseline_stack_kind != "none":
            obs_detail["mask_stack_kind"] = baseline_stack_kind
            obs_detail["active_mask_count"] = baseline_active_masks
            obs_detail["isolated_mask_count"] = baseline_isolated_masks
            obs_detail["mask_overlap_percent"] = baseline_overlap_pct
            obs_detail["mask_peak_ev"] = baseline_peak_ev
        if traj_digest is not None:
            obs_detail["trajectory_risk"] = traj_digest["risk_level"]
            obs_detail["trajectory_warnings"] = len(traj_digest.get("warnings") or ())
        if active_style_profile is not None:
            obs_detail["style_profile_samples"] = int(active_style_profile["sample_count"])
        if getattr(request, "roi", None) is not None:
            obs_detail["selected_region_box"] = [round(float(v), 4) for v in request.roi]
        if cand_ref is not None:
            obs_detail["candidate_steer_id"] = cand_ref["steer_id"]
            if cand_ref["trial_index"] is not None:
                obs_detail["candidate_trial_index"] = cand_ref["trial_index"]
        add_span("observe", "context_ready", obs_start, "ok", detail=obs_detail)

        final_feedback: CoachFeedback | None = None
        live_response = False
        aborted_reason = ""
        verified_trial_ready = False
        forced_final_reason = ""
        tools = self.registry.specs()
        adapter_cfg = getattr(self.adapter, "config", None)
        protocol = str(getattr(adapter_cfg, "protocol", "") or "")
        model = str(getattr(adapter_cfg, "model", "") or "")
        turn_diagnostics: list[dict[str, Any]] = []
        baseline_mask_ids = frozenset(
            str(g.get("id", ""))
            for g in (request.parameters.get("local_gradients") or ())
            if isinstance(g, dict) and g.get("id")
        )
        sig_fn = lambda acts: _actions_signature(acts, baseline_mask_ids)
        baseline_params = _baseline_numeric_params(request, baseline_mask_ids)
        seen_tool_calls: dict[str, tuple[bool, str]] = {}
        rendered_trial_sigs: list[tuple[Any, ...]] = []
        param_history: list[dict[str, float]] = []
        stalled_turns = 0
        schema_drifts_recovered = 0
        schema_drift_kinds: set[str] = set()
        repeated_tool_calls_blocked = 0
        mask_bounds_rejected = 0
        mask_coercions = 0
        oscillations_detected = 0
        trial_validation_failures = 0
        last_turn_failed_tools: list[str] = []
        unresolved_failed_tools: dict[str, str] = {}
        succeeded_tools: list[str] = []
        gate_rejections = 0
        gate_rejection_reasons: list[str] = []
        trajectory_guard_triggers = 0
        style_drift_triggers = 0
        chromatic_only_trials = 0
        neutral_blowout_trials = 0
        roi_blowout_trials = 0
        chromatic_shadow_only_trials = 0
        blocked_black_trials = 0
        near_black_crush_trials = 0
        roi_shadow_crush_trials = 0
        moody_intent_trials = 0
        curve_trials = 0
        curve_guard_triggered_trials = 0
        non_monotonic_trials = 0
        washed_black_trials = 0
        crushed_shadow_trials = 0
        steep_midtone_trials = 0
        matte_intent_trials = 0
        neutral_shift_trials = 0
        midtone_cast_trials = 0
        skin_shift_trials = 0
        wb_conflict_trials = 0
        roi_balance_shift_trials = 0
        creative_grade_trials = 0
        mask_trials = 0
        stack_overfill_trials = 0
        backdrop_bleed_trials = 0
        isolation_dropped_trials = 0
        feather_hard_trials = 0
        isolated_stack_trials = 0
        schema_chars_cache: dict[bool, int] = {}

        def _schema_chars(is_final: bool) -> int:
            if not is_final:
                return 0
            cached = schema_chars_cache.get(True)
            if cached is None:
                schema_doc = _ollama_feedback_schema() if protocol == "ollama" else FEEDBACK_SCHEMA
                cached = len(json.dumps(schema_doc, ensure_ascii=False))
                schema_chars_cache[True] = cached
            return cached

        for turn in range(1, self.run_budget.max_llm_turns + 1):
            ensure_active()
            force_final = (
                verified_trial_ready
                or bool(forced_final_reason)
                or (turn == self.run_budget.max_llm_turns)
                or (tool_calls_used >= self.run_budget.max_tool_calls)
            )
            if isinstance(progress, AgentProgress):
                progress.set_agent_step(
                    turn, self.run_budget.max_llm_turns,
                    "Finalizing structured guidance" if force_final else "Reasoning and selecting tools",
                )

            response = None
            turn_in: int | None = None
            turn_out: int | None = None
            turn_start = time.monotonic()
            compaction_info: dict[str, Any] | None = None
            turn_token_budget: dict[str, Any] | None = None
            retries_used = 0
            sys_prompt = (
                RETOUCH_AGENT_INSTRUCTIONS
                if self.run_budget.retouch_mode == "full_retouch"
                else AGENT_INSTRUCTIONS
            )
            max_out_opt = int(getattr(adapter_cfg, "max_output_tokens", 0) or 0)
            for attempt in range(2):
                ensure_active()
                ticket = None
                if self.session_budget is not None:
                    if turn == 1 and attempt == 0 and initial_ticket is not None:
                        ticket = initial_ticket
                    else:
                        try:
                            ticket = self.session_budget.reserve()
                        except BudgetExceeded as exc:
                            if turn == 1 and attempt == 0:
                                raise ApiError("rate_limit") from exc
                            aborted_reason = str(exc)
                            add_span("abort", "budget_exhausted", time.monotonic(), "blocked", detail={"reason": aborted_reason})
                            response = None
                            break

                turn_start = time.monotonic()
                turns_used = turn
                turn_ok = False
                turn_in = None
                turn_out = None
                response = None
                retry_exc: ApiError | None = None
                try:
                    try:
                        pre_budget = measure_conversation_budget(messages)
                        pre_payloads = _count_compacted_payloads(messages)
                        call_messages = self.compactor(messages) if self.compactor is not None else messages
                        post_budget = measure_conversation_budget(call_messages)
                        post_payloads = _count_compacted_payloads(call_messages)
                        payloads_compacted = max(0, post_payloads - pre_payloads)
                        compaction_info = {
                            "compactor_enabled": self.compactor is not None,
                            "applied": bool(
                                self.compactor is not None
                                and (
                                    pre_budget["images"] > post_budget["images"]
                                    or payloads_compacted > 0
                                    or pre_budget["est_tokens"] > post_budget["est_tokens"]
                                )
                            ),
                            "before_est_tokens": pre_budget["est_tokens"],
                            "after_est_tokens": post_budget["est_tokens"],
                            "tokens_saved": max(0, pre_budget["est_tokens"] - post_budget["est_tokens"]),
                            "before_images": pre_budget["images"],
                            "after_images": post_budget["images"],
                            "images_evicted": max(0, pre_budget["images"] - post_budget["images"]),
                            "payloads_compacted": payloads_compacted,
                        }
                        turn_token_budget = estimate_prompt_context_budget(
                            call_messages,
                            system_prompt=sys_prompt,
                            tools=() if force_final else tools,
                            protocol=protocol or "generic",
                            output_tokens=max_out_opt,
                            has_final_schema=force_final,
                            final_schema_chars=_schema_chars(force_final),
                        )
                        response = self.adapter.step(
                            request,
                            sys_prompt,
                            call_messages,
                            () if force_final else tools,
                            cancel_event=cancel,
                            progress=progress,
                            force_final_schema=force_final,
                        )
                        turn_ok = True
                        turn_in = response.input_tokens
                        turn_out = response.output_tokens
                        live_response = live_response or response.live_photo_response
                    except ApiError as exc:
                        if (
                            attempt == 0
                            and turn > 1
                            and exc.code == "rate_limit"
                            and not cancel.is_set()
                            and (deadline - time.monotonic() > 8.0)
                            and (self.session_budget is None or self.session_budget.can_authorize_turns(1) is None)
                        ):
                            retry_exc = exc
                        else:
                            recoverable = ("timeout", "unavailable", "rate_limit", "invalid_response", "output_limit", "http_error")
                            if turn > 1 and ctx.best_trial is not None and exc.code in recoverable and not cancel.is_set():
                                aborted_reason = str(exc)
                                add_span("abort", f"turn_{turn}_{exc.code}", turn_start, "blocked", detail={"reason": aborted_reason})
                                response = None
                            else:
                                raise
                finally:
                    if ticket is not None:
                        self.session_budget.settle(ticket, turn_in, turn_out, success=turn_ok)
                if retry_exc is not None:
                    retries_used += 1
                    if isinstance(progress, AgentProgress):
                        progress.set_agent_step(turn, self.run_budget.max_llm_turns, "Rate-limited; waiting briefly to retry…")
                    sleep_end = min(deadline - 5.0, time.monotonic() + 2.5)
                    while time.monotonic() < sleep_end:
                        ensure_active()
                        time.sleep(0.2)
                    continue
                break
            if compaction_info is None:
                cur_budget = measure_conversation_budget(messages)
                compaction_info = {
                    "compactor_enabled": self.compactor is not None,
                    "applied": False,
                    "before_est_tokens": cur_budget["est_tokens"],
                    "after_est_tokens": cur_budget["est_tokens"],
                    "tokens_saved": 0,
                    "before_images": cur_budget["images"],
                    "after_images": cur_budget["images"],
                    "images_evicted": 0,
                    "payloads_compacted": 0,
                }
            if turn_token_budget is None:
                turn_token_budget = estimate_prompt_context_budget(
                    messages,
                    system_prompt=sys_prompt,
                    tools=() if force_final else tools,
                    protocol=protocol or "generic",
                    output_tokens=max_out_opt,
                    has_final_schema=force_final,
                    final_schema_chars=_schema_chars(force_final),
                )
            if response is None:
                turn_diagnostics.append({
                    "turn": turn,
                    "status": "aborted",
                    "force_final": bool(force_final),
                    "protocol": protocol,
                    "model": model,
                    "error": aborted_reason[:200],
                    "retries": retries_used,
                    "compaction": compaction_info,
                    "token_budget": turn_token_budget,
                })
                break

            if turn_in is not None:
                total_in += turn_in
                has_in = True
            if turn_out is not None:
                total_out += turn_out
                has_out = True

            resp_diag = getattr(response, "diagnostics", None)
            if not isinstance(resp_diag, dict):
                resp_diag = {}
            ol_diag = resp_diag.get("ollama") if isinstance(resp_diag.get("ollama"), dict) else None
            if protocol == "ollama" and ol_diag is not None and type(ol_diag.get("est_prompt_tokens")) is int:
                res_out = turn_token_budget["reserved_output_tokens"]
                if type(ol_diag.get("num_predict")) is int and ol_diag["num_predict"] > 0:
                    res_out = min(8192, max(512, ol_diag["num_predict"]))
                turn_token_budget = {
                    **turn_token_budget,
                    "system_tokens": int(ol_diag.get("est_system_tokens", turn_token_budget["system_tokens"])),
                    "text_tokens": int(ol_diag.get("est_text_tokens", turn_token_budget["text_tokens"])),
                    "image_tokens": int(ol_diag.get("est_image_tokens", turn_token_budget["image_tokens"])),
                    "tool_schema_tokens": int(ol_diag.get("est_tool_schema_tokens", turn_token_budget["tool_schema_tokens"])),
                    "format_schema_tokens": int(ol_diag.get("est_format_schema_tokens", turn_token_budget["format_schema_tokens"])),
                    "reserved_output_tokens": int(res_out),
                    "overhead_tokens": 1024,
                    "estimated_prompt_tokens": int(ol_diag["est_prompt_tokens"]),
                    "estimated_total_tokens": int(ol_diag.get("est_total_tokens", turn_token_budget["estimated_total_tokens"])),
                    "context_limit": int(ol_diag.get("num_ctx") or turn_token_budget["context_limit"]),
                    "headroom_tokens": int(ol_diag.get("headroom_tokens", turn_token_budget["headroom_tokens"])),
                    "overflow_tokens": int(ol_diag.get("overflow_tokens", turn_token_budget["overflow_tokens"])),
                    "utilization_pct": float(ol_diag.get("utilization_pct", turn_token_budget["utilization_pct"])),
                    "capped_at_max_ctx": bool(ol_diag.get("capped_at_max_ctx", False)),
                }
            reason_detail: dict[str, Any] = {}
            if protocol:
                reason_detail["protocol"] = protocol
            if compaction_info["compactor_enabled"]:
                reason_detail["compaction"] = {
                    "applied": compaction_info["applied"],
                    "tokens_saved": compaction_info["tokens_saved"],
                    "images_evicted": compaction_info["images_evicted"],
                    "payloads_compacted": compaction_info["payloads_compacted"],
                    "after_images": compaction_info["after_images"],
                }
            reason_detail["token_budget"] = {
                "est_prompt_tokens": turn_token_budget["estimated_prompt_tokens"],
                "image_tokens": turn_token_budget["image_tokens"],
                "headroom_tokens": turn_token_budget["headroom_tokens"],
                "utilization_pct": turn_token_budget["utilization_pct"],
            }
            if isinstance(ol_diag, dict):
                reason_detail["ollama"] = dict(ol_diag)
            turn_drifts = resp_diag.get("schema_drift")
            if isinstance(turn_drifts, (list, tuple)) and turn_drifts:
                clean_drifts = [str(d) for d in turn_drifts if isinstance(d, str) and d]
                if clean_drifts:
                    schema_drifts_recovered += len(clean_drifts)
                    schema_drift_kinds.update(clean_drifts)
                    reason_detail["schema_drift"] = clean_drifts

            def _build_turn_entry(status_name: str, tool_rows: list[dict[str, Any]]) -> dict[str, Any]:
                entry: dict[str, Any] = {
                    "turn": turn,
                    "status": status_name,
                    "force_final": bool(force_final),
                    "protocol": protocol,
                    "model": model,
                    "input_tokens": turn_in,
                    "output_tokens": turn_out,
                    "retries": retries_used,
                    "tool_calls": tool_rows,
                    "compaction": compaction_info,
                    "token_budget": turn_token_budget,
                }
                if type(resp_diag.get("payload_bytes")) is int:
                    entry["payload_bytes"] = resp_diag["payload_bytes"]
                if isinstance(ol_diag, dict):
                    entry["ollama"] = dict(ol_diag)
                if "schema_drift" in reason_detail:
                    entry["schema_drift"] = list(reason_detail["schema_drift"])
                return entry

            if response.tool_calls and not force_final:
                add_span("reason", f"turn_{turn}_tool_plan", turn_start, "ok",
                         in_tok=turn_in, out_tok=turn_out,
                         detail={"calls": [c.name for c in response.tool_calls], **reason_detail})
                messages.append(response.raw_assistant_message)
                tool_results: list[ToolResult] = []
                turn_tool_rows: list[dict[str, Any]] = []
                for call in response.tool_calls:
                    ensure_active()
                    if tool_calls_used >= self.run_budget.max_tool_calls:
                        tool_results.append(ToolResult(
                            call.call_id, call.name, False,
                            {"error": f"Per-run tool budget ({self.run_budget.max_tool_calls}) reached."},
                            error="tool_limit",
                        ))
                        turn_tool_rows.append({
                            "name": call.name,
                            "ok": False,
                            "error": "tool_limit",
                            "images_returned": 0,
                            "duration_ms": 0.0,
                        })
                        continue
                    tool_calls_used += 1
                    summary_detail, active_detail = _summarize_tool_call(call)
                    if isinstance(progress, AgentProgress):
                        progress.set_agent_step(turn, self.run_budget.max_llm_turns, call.name, detail=active_detail)
                    tool_start = time.monotonic()
                    call_key = _canonical_tool_call_key(call, ctx)
                    if call_key in seen_tool_calls:
                        repeated_tool_calls_blocked += 1
                        result = ToolResult(
                            call.call_id,
                            call.name,
                            False,
                            {
                                "error": (
                                    f"Repeated identical '{call.name}' call blocked to prevent stalling. "
                                    "Use the earlier result, change parameters, or emit your final JSON."
                                ),
                                "code": "repeated_tool_call",
                            },
                            error="repeated_tool_call",
                        )
                    else:
                        try:
                            result = self.registry.execute(call, ctx)
                        except CancelledError:
                            raise ApiError("cancelled") from None
                        seen_tool_calls[call_key] = (bool(result.ok), result.error or "")
                    tool_ms = round(max(0.0, (time.monotonic() - tool_start) * 1000.0), 2)
                    if result.error == "mask_bounds":
                        mask_bounds_rejected += 1
                    if result.ok and isinstance(result.payload.get("mask_coercions"), list):
                        mask_coercions += len(result.payload["mask_coercions"])
                    validation = {
                        key: result.payload[key]
                        for key in ("validation_field", "validation_reason")
                        if isinstance(result.payload.get(key), str)
                    }
                    if call.name == "propose_and_preview_trial":
                        if result.ok:
                            trial_validation_failures = 0
                        elif result.error in ("invalid_arguments", "invalid_proposal"):
                            trial_validation_failures += 1
                            repair = "Fix the reported validation error before retrying. Keep the same user objective."
                            if trial_validation_failures >= 2:
                                repair += (
                                    " Simplify to the fewest actions that still satisfy the user, with one finding and one check."
                                    " Preserve required edits and candidate scope. If that is not possible, finalize with no actions."
                                )
                            result.payload["retry_guidance"] = repair
                    turn_tool_rows.append({
                        "name": call.name,
                        "ok": bool(result.ok),
                        "error": result.error or "",
                        "images_returned": len(result.images),
                        "duration_ms": tool_ms,
                        **validation,
                    })
                    node = "trial_render" if call.name == "propose_and_preview_trial" else "tool_call"
                    status = "ok" if result.ok else "blocked"
                    detail_info: dict[str, Any] = {"ok": result.ok, **summary_detail, **validation}
                    if result.error:
                        detail_info["error"] = result.error
                    if call.name == "propose_and_preview_trial" and result.ok:
                        detail_info["can_apply"] = bool(result.payload.get("can_apply"))
                        detail_info["trial_index"] = result.payload.get("trial_index")
                        score_doc = result.payload.get("score")
                        if isinstance(score_doc, dict) and "total" in score_doc:
                            detail_info["score"] = score_doc["total"]
                        if result.payload.get("best_trial_index") is not None:
                            detail_info["best_trial_index"] = result.payload.get("best_trial_index")
                        if result.payload.get("mask_coercions"):
                            detail_info["mask_coercions"] = len(result.payload["mask_coercions"])
                    add_span(node, call.name, tool_start, status, detail=detail_info)
                    if call.name == "propose_and_preview_trial" and result.ok:
                        ref_start = time.monotonic()
                        reflex = result.payload.get("reflexion", {})
                        needs_repair = bool(reflex.get("needs_repair"))
                        ref_detail: dict[str, Any] = {
                            "passed": not needs_repair,
                            "needs_repair": needs_repair,
                            "reasons": list(reflex.get("reasons", [])),
                        }
                        score_doc = result.payload.get("score")
                        if isinstance(score_doc, dict) and "total" in score_doc:
                            ref_detail["score"] = score_doc["total"]
                        m_delta = result.payload.get("metrics_delta")
                        if isinstance(m_delta, dict) and result.payload.get("rendered"):
                            if m_delta.get("chromatic_ceiling_only") is True:
                                chromatic_only_trials += 1
                            all_d = m_delta.get("all_channels_ceiling_delta")
                            if isinstance(all_d, (int, float)) and not isinstance(all_d, bool) and all_d > 0.01:
                                neutral_blowout_trials += 1
                            roi_d = m_delta.get("roi_clipping")
                            if (
                                isinstance(roi_d, dict)
                                and isinstance(roi_d.get("all_channels_ceiling_delta"), (int, float))
                                and not isinstance(roi_d.get("all_channels_ceiling_delta"), bool)
                                and roi_d["all_channels_ceiling_delta"] > 0.02
                            ):
                                roi_blowout_trials += 1
                            hk = m_delta.get("highlight_clip_kind")
                            if isinstance(hk, str) and hk in _VALID_CLIP_KINDS:
                                ref_detail["highlight_clip_kind"] = hk
                            if "chromatic_ceiling_only" in m_delta:
                                ref_detail["chromatic_ceiling_only"] = bool(m_delta["chromatic_ceiling_only"])
                            if isinstance(all_d, (int, float)) and not isinstance(all_d, bool):
                                ref_detail["all_channels_ceiling_delta"] = round(float(all_d), 5)
                            sh_doc = m_delta.get("shadow_grounding")
                            sh_guard = bool(sh_doc.get("guard_triggered")) if isinstance(sh_doc, dict) else False
                            if m_delta.get("chromatic_shadow_only") is True and not sh_guard:
                                chromatic_shadow_only_trials += 1
                            all_fd_raw = m_delta.get("all_channels_floor_delta")
                            near_fd_raw = m_delta.get("all_channels_near_floor_delta")
                            has_shadow_activity = (
                                m_delta.get("shadow_crush_kind") not in (None, "none")
                                or m_delta.get("chromatic_shadow_only") is True
                                or (
                                    isinstance(all_fd_raw, (int, float))
                                    and not isinstance(all_fd_raw, bool)
                                    and math.isfinite(float(all_fd_raw))
                                    and float(all_fd_raw) > 0.0
                                )
                                or (
                                    isinstance(near_fd_raw, (int, float))
                                    and not isinstance(near_fd_raw, bool)
                                    and math.isfinite(float(near_fd_raw))
                                    and float(near_fd_raw) > 0.0
                                )
                            )
                            if m_delta.get("moody_shadow_intent") is True and not sh_guard and has_shadow_activity:
                                moody_intent_trials += 1
                            if isinstance(sh_doc, dict) and sh_guard:
                                sh_issues = tuple(sh_doc.get("triggered_issues") or ())
                                if "blocked_blacks" in sh_issues or "roi_blocked_blacks" in sh_issues:
                                    blocked_black_trials += 1
                                if "near_black_crush" in sh_issues or "roi_near_black_crush" in sh_issues:
                                    near_black_crush_trials += 1
                            roi_sh_d = m_delta.get("roi_shadow_crush")
                            if isinstance(roi_sh_d, dict):
                                r_all_f = roi_sh_d.get("all_channels_floor_delta")
                                r_near_f = roi_sh_d.get("all_channels_near_floor_delta")
                                r_moody = bool(m_delta.get("moody_shadow_intent"))
                                r_all_lim = 0.06 if r_moody else 0.02
                                r_near_lim = 0.12 if r_moody else 0.06
                                r_all_hit = isinstance(r_all_f, (int, float)) and not isinstance(r_all_f, bool) and r_all_f > r_all_lim
                                r_near_hit = isinstance(r_near_f, (int, float)) and not isinstance(r_near_f, bool) and r_near_f > r_near_lim
                                if r_all_hit or r_near_hit:
                                    roi_shadow_crush_trials += 1
                                r_after_kind = roi_sh_d.get("after_kind")
                                if isinstance(r_after_kind, str) and r_after_kind in _VALID_SHADOW_CRUSH_KINDS:
                                    ref_detail["roi_shadow_crush_kind"] = r_after_kind
                                r_after_tone = roi_sh_d.get("after_chromatic_tone")
                                if isinstance(r_after_tone, str) and r_after_tone in _VALID_SHADOW_CHROMATIC_TONES:
                                    ref_detail["roi_shadow_chromatic_tone"] = r_after_tone
                                r_after_nb = roi_sh_d.get("after_all_near_black_percent")
                                if isinstance(r_after_nb, (int, float)) and not isinstance(r_after_nb, bool) and math.isfinite(float(r_after_nb)):
                                    ref_detail["roi_all_near_black_percent"] = round(max(0.0, min(100.0, float(r_after_nb))), 2)
                            sk = m_delta.get("shadow_crush_kind")
                            if isinstance(sk, str) and sk in _VALID_SHADOW_CRUSH_KINDS:
                                ref_detail["shadow_crush_kind"] = sk
                            st_sh = m_delta.get("shadow_chromatic_tone")
                            if isinstance(st_sh, str) and st_sh in _VALID_SHADOW_CHROMATIC_TONES:
                                ref_detail["shadow_chromatic_tone"] = st_sh
                            if "chromatic_shadow_only" in m_delta:
                                ref_detail["chromatic_shadow_only"] = bool(m_delta["chromatic_shadow_only"])
                            if isinstance(sh_doc, dict):
                                ref_detail["shadow_guard_triggered"] = sh_guard
                            all_fd = m_delta.get("all_channels_floor_delta")
                            if isinstance(all_fd, (int, float)) and not isinstance(all_fd, bool) and math.isfinite(float(all_fd)):
                                ref_detail["all_channels_floor_delta"] = round(float(all_fd), 5)
                            near_fd = m_delta.get("all_channels_near_floor_delta")
                            if isinstance(near_fd, (int, float)) and not isinstance(near_fd, bool) and math.isfinite(float(near_fd)):
                                ref_detail["all_channels_near_floor_delta"] = round(float(near_fd), 5)
                            crv_doc = m_delta.get("curve_grounding")
                            if isinstance(crv_doc, dict):
                                c_st = str(crv_doc.get("status") or "identity")
                                if c_st not in _VALID_CURVE_STATUSES:
                                    c_st = "identity"
                                ref_detail["curve_status"] = c_st
                                ref_detail["curve_guard_triggered"] = bool(crv_doc.get("guard_triggered"))
                                by_v = crv_doc.get("black_point_y")
                                if isinstance(by_v, (int, float)) and not isinstance(by_v, bool) and math.isfinite(float(by_v)):
                                    ref_detail["curve_black_point_y"] = round(max(0.0, min(1.0, float(by_v))), 4)
                                ms_v = crv_doc.get("midtone_max_slope")
                                if isinstance(ms_v, (int, float)) and not isinstance(ms_v, bool) and math.isfinite(float(ms_v)):
                                    ref_detail["curve_midtone_max_slope"] = round(max(-10_000.0, min(10_000.0, float(ms_v))), 4)
                                if crv_doc.get("curve_changed") or crv_doc.get("guard_triggered"):
                                    curve_trials += 1
                                    if crv_doc.get("guard_triggered"):
                                        curve_guard_triggered_trials += 1
                                        for issue in (crv_doc.get("triggered_issues") or crv_doc.get("issues") or ()):
                                            if issue == "non_monotonic":
                                                non_monotonic_trials += 1
                                            elif issue == "washed_black":
                                                washed_black_trials += 1
                                            elif issue == "crushed_shadows":
                                                crushed_shadow_trials += 1
                                            elif issue == "steep_midtone_slope":
                                                steep_midtone_trials += 1
                                    elif crv_doc.get("matte_film_intent") is True:
                                        matte_intent_trials += 1
                            cb_doc = m_delta.get("color_balance_grounding")
                            if isinstance(cb_doc, dict):
                                cb_kind_t = str(cb_doc.get("color_balance_kind") or "neutral")
                                if cb_kind_t not in _VALID_COLOR_BALANCE_KINDS:
                                    cb_kind_t = "neutral"
                                cb_cast_t = str(cb_doc.get("dominant_cast") or "neutral")
                                if cb_cast_t not in _VALID_COLOR_CAST_DIRECTIONS:
                                    cb_cast_t = "neutral"
                                cb_guard = bool(cb_doc.get("guard_triggered"))
                                ref_detail["color_balance_kind"] = cb_kind_t
                                ref_detail["dominant_cast"] = cb_cast_t
                                ref_detail["color_balance_guard_triggered"] = cb_guard
                                if cb_guard:
                                    for cb_issue in (cb_doc.get("triggered_issues") or cb_doc.get("issues") or ()):
                                        if cb_issue == "neutral_gray_shift":
                                            neutral_shift_trials += 1
                                        elif cb_issue == "midtone_cast":
                                            midtone_cast_trials += 1
                                        elif cb_issue == "skin_tone_shift":
                                            skin_shift_trials += 1
                                        elif cb_issue == "wb_grading_conflict":
                                            wb_conflict_trials += 1
                                        elif cb_issue in ("roi_neutral_gray_shift", "roi_skin_tone_shift"):
                                            roi_balance_shift_trials += 1
                                elif cb_doc.get("creative_grade_intent") and cb_doc.get("color_balance_changed"):
                                    creative_grade_trials += 1
                            ms_doc = m_delta.get("mask_stack_grounding")
                            if isinstance(ms_doc, dict):
                                ms_kind_t = str(ms_doc.get("mask_stack_kind") or "none")
                                if ms_kind_t not in _VALID_MASK_STACK_KINDS:
                                    ms_kind_t = "none"
                                ms_bleed_t = str(ms_doc.get("backdrop_bleed_kind") or "none")
                                if ms_bleed_t not in _VALID_BACKDROP_BLEED_KINDS:
                                    ms_bleed_t = "none"
                                ms_guard = bool(ms_doc.get("guard_triggered"))
                                ms_active_t = max(0, min(4, _safe_int(ms_doc.get("active_mask_count"), 0)))
                                ms_ov_t = round(
                                    max(0.0, min(100.0, _safe_float(ms_doc.get("overlap_fraction"), 0.0) * 100.0)), 2
                                )
                                ms_pos_t = _safe_float(ms_doc.get("peak_positive_ev"), 0.0)
                                ms_neg_t = _safe_float(ms_doc.get("peak_negative_ev"), 0.0)
                                ms_peak_t = round(
                                    max(-12.0, min(12.0, ms_neg_t if abs(ms_neg_t) > abs(ms_pos_t) else ms_pos_t)), 2
                                )
                                if ms_active_t > 0 or ms_guard or ms_doc.get("masks_changed"):
                                    ref_detail["mask_stack_kind"] = ms_kind_t
                                    ref_detail["active_mask_count"] = ms_active_t
                                    ref_detail["mask_overlap_percent"] = ms_ov_t
                                    ref_detail["mask_peak_ev"] = ms_peak_t
                                    ref_detail["backdrop_bleed_kind"] = ms_bleed_t
                                    ref_detail["mask_guard_triggered"] = ms_guard
                                if ms_doc.get("masks_changed") or ms_guard:
                                    mask_trials += 1
                                    if ms_guard:
                                        for ms_issue in (ms_doc.get("triggered_issues") or ms_doc.get("issues") or ()):
                                            if ms_issue == "stack_overfill":
                                                stack_overfill_trials += 1
                                            elif ms_issue == "backdrop_halo_bleed":
                                                backdrop_bleed_trials += 1
                                            elif ms_issue == "isolation_guard_dropped":
                                                isolation_dropped_trials += 1
                                            elif ms_issue == "feather_too_hard":
                                                feather_hard_trials += 1
                                    elif ms_kind_t == "isolated_stack":
                                        isolated_stack_trials += 1
                        comp_doc = result.payload.get("comparison")
                        if isinstance(comp_doc, dict):
                            ref_detail["comparison_label"] = comp_doc.get("comparison_label", "")
                            ref_detail["trend"] = comp_doc.get("trend", "")
                            ref_detail["score_delta"] = comp_doc.get("score_delta")
                            ref_detail["best_trial_index"] = comp_doc.get("best_trial_index")
                            ref_detail["should_backtrack"] = bool(comp_doc.get("should_backtrack"))
                        trial_drift: dict[str, Any] | None = None
                        if cand_ref_evs is not None and ctx.last_trial is not None:
                            steer_id, ref_base, ref_anchor, live_ev = cand_ref_evs
                            t_actions = ctx.last_trial[0]
                            t_action = t_actions[0] if len(t_actions) == 1 else None
                            trial_drift = candidate_style_drift(
                                steer_id, ref_base, ref_anchor, values_after_action(live_ev, t_action)
                            )
                            result.payload["steering_drift"] = trial_drift
                            ref_detail["steering_within_scope"] = bool(trial_drift["within_scope"])
                            if not trial_drift["within_scope"]:
                                needs_repair = True
                                ref_detail["passed"] = False
                                ref_detail["needs_repair"] = True
                                drift_reasons = list(reflex.get("reasons") or ())
                                if "steering_drift" not in drift_reasons:
                                    drift_reasons.append("steering_drift")
                                reflex["needs_repair"] = True
                                reflex["reasons"] = drift_reasons
                                ref_detail["reasons"] = drift_reasons
                                bad_parts = list(trial_drift.get("out_of_scope") or ()) + list(
                                    trial_drift.get("magnitude_violations") or ()
                                )
                                bad_txt = ", ".join(bad_parts[:6]) if bad_parts else "no change from anchor candidate"
                                drift_msg = (
                                    f"Steering drift outside '{steer_id}' scope ({bad_txt}); "
                                    "preserve the anchor candidate's untouched controls and retry."
                                )
                                reflex["instruction"] = f"{reflex.get('instruction', '')} {drift_msg}".strip()
                        elif (
                            cand_ref_evs is None
                            and (traj_digest is not None or active_style_profile is not None)
                            and ctx.last_trial is not None
                        ):
                            t_actions = ctx.last_trial[0]
                            t_action = tuple(t_actions)
                            guard_res = evaluate_trial_trajectory_guard(
                                traj_digest,
                                live_ev,
                                _values_after_actions(live_ev, t_action),
                                style_profile=active_style_profile,
                                goal=request.goal,
                                question=getattr(request, "question", ""),
                            )
                            result.payload["trajectory_guard"] = guard_res
                            ref_detail["trajectory_within_guard"] = bool(guard_res["within_guard"])
                            if not guard_res["within_guard"]:
                                trajectory_guard_triggers += 1
                                if guard_res["style_drift_parameters"]:
                                    style_drift_triggers += 1
                                needs_repair = True
                                ref_detail["passed"] = False
                                ref_detail["needs_repair"] = True
                                g_reasons = list(reflex.get("reasons") or ())
                                if (
                                    guard_res["overcooking_violations"] or guard_res["reversal_violations"]
                                ) and "trajectory_overcooking" not in g_reasons:
                                    g_reasons.append("trajectory_overcooking")
                                if (
                                    guard_res["style_drift_parameters"]
                                    and "cross_photo_style_drift" not in g_reasons
                                ):
                                    g_reasons.append("cross_photo_style_drift")
                                reflex["needs_repair"] = True
                                reflex["reasons"] = g_reasons
                                ref_detail["reasons"] = g_reasons
                                guard_notice = " ".join(guard_res.get("notices") or ())[:240]
                                guard_msg = (
                                    f"Trajectory/style guard flagged over-cooking or style drift ({guard_notice}); "
                                    "dial back magnitude, stabilize, or stop cleanly."
                                )
                                reflex["instruction"] = f"{reflex.get('instruction', '')} {guard_msg}".strip()
                        add_span("reflect", f"trial_{result.payload.get('trial_index', ctx.trial_count)}_check",
                                 ref_start, "ok" if not needs_repair else "blocked",
                                 detail=ref_detail)
                        if result.payload.get("rendered") and ctx.last_trial is not None:
                            trial_actions = ctx.last_trial[0]
                            cur_sig = sig_fn(trial_actions)
                            cur_params = _extract_numeric_trial_params(trial_actions, baseline_mask_ids)
                            best_now = ctx.trial_ledger.best()
                            is_best_now = bool(
                                best_now is not None and best_now.trial_index == result.payload.get("trial_index")
                            )
                            osc_info = _detect_trial_oscillation(
                                rendered_trial_sigs,
                                param_history,
                                cur_sig,
                                cur_params,
                                baseline_params=baseline_params,
                                current_can_apply=bool(result.payload.get("can_apply")),
                                is_best=is_best_now,
                            )
                            rendered_trial_sigs.append(cur_sig)
                            param_history.append(cur_params)
                            if osc_info is not None:
                                oscillations_detected += 1
                                osc_params = ", ".join(osc_info.get("parameters") or ())
                                osc_msg = (
                                    f"Parameter oscillation ({osc_info['kind']}) detected across trials"
                                    + (f" ({osc_params})" if osc_params else "")
                                    + "; converging to the best verified trial."
                                )
                                reflex_warns = list(reflex.get("warnings") or ())
                                reflex_warns.append(osc_msg)
                                reflex["warnings"] = reflex_warns
                                reflex["oscillation_detected"] = osc_info
                                best_idx = result.payload.get("best_trial_index")
                                if best_idx is not None:
                                    reflex["guidance"] = (
                                        f"{reflex.get('guidance', '')} Stop oscillating and finalize using "
                                        f"strongest verified Trial #{best_idx}."
                                    ).strip()
                                add_span(
                                    "reflect",
                                    "oscillation_detected",
                                    time.monotonic(),
                                    "blocked",
                                    detail={**osc_info, "best_trial_index": best_idx},
                                )
                                if not forced_final_reason:
                                    forced_final_reason = "parameter_oscillation"
                        raw_acts = call.arguments.get("actions") if isinstance(call.arguments, dict) else None
                        has_new_mask = isinstance(raw_acts, list) and any(
                            isinstance(it, dict) and it.get("operation") == "create_mask" for it in raw_acts
                        )
                        verified_trial_ready = bool(
                            self.run_budget.retouch_mode != "full_retouch"
                            and (not needs_repair)
                            and (not has_new_mask)
                            and result.payload.get("can_apply")
                        )
                    tool_results.append(result)
                if turn_tool_rows and all(
                    (not r["ok"]) and r["error"] in ("repeated_tool_call", "no_op")
                    for r in turn_tool_rows
                ):
                    stalled_turns += 1
                else:
                    stalled_turns = 0
                last_turn_failed_tools = []
                for tr_row in turn_tool_rows:
                    tname = str(tr_row.get("name") or tr_row.get("tool") or "")
                    if tr_row.get("ok"):
                        if tname and tname not in succeeded_tools:
                            succeeded_tools.append(tname)
                        unresolved_failed_tools.pop(tname, None)
                    else:
                        err_code = str(tr_row.get("error") or "tool_error")
                        if err_code not in ("repeated_tool_call", "no_op") and tname:
                            last_turn_failed_tools.append(tname)
                            unresolved_failed_tools[tname] = err_code
                if (
                    stalled_turns >= 2
                    or (repeated_tool_calls_blocked >= 2 and ctx.trial_ledger.best() is not None)
                ) and not forced_final_reason:
                    forced_final_reason = "stall_recovery"
                turn_diagnostics.append(_build_turn_entry("tool_calls", turn_tool_rows))
                messages.append({"role": "tool_results", "results": tool_results})
                continue

            if response.final_feedback is not None:
                cand_fb = response.final_feedback
                cand_plan = cand_fb.agent_plan
                cand_decision = cand_plan.decision if cand_plan is not None else "recommend"
                is_edit_proposal = bool(cand_fb.actions) and cand_decision == "recommend"
                latest_trial_now = ctx.trial_ledger.latest()
                best_trial_now = ctx.trial_ledger.best()
                can_gate_retry = (
                    self.run_budget.verify_before_finalize
                    and not force_final
                    and turn < self.run_budget.max_llm_turns
                    and not forced_final_reason
                    and gate_rejections < 2
                    and time.monotonic() < deadline
                    and (self.session_budget is None or self.session_budget.blocked_reason is None)
                )
                gate_block_reason = ""
                gate_correction = ""
                if (
                    can_gate_retry
                    and is_edit_proposal
                    and ctx.trial_count == 0
                    and self.run_budget.max_trial_renders > 0
                    and render_trial is not None
                ):
                    gate_block_reason = "unverified_edit_proposal"
                    gate_correction = (
                        "Verification gate blocked premature completion: you proposed edit actions without running "
                        "'propose_and_preview_trial' to inspect and verify the actual rendered result. "
                        "Do not claim completion from assumptions alone. Call 'propose_and_preview_trial' with your "
                        "proposed actions (or diagnostic tools first) so the result is objectively verified before finalizing."
                    )
                elif (
                    can_gate_retry
                    and is_edit_proposal
                    and ctx.trial_count < self.run_budget.max_trial_renders
                    and (
                        bool(last_turn_failed_tools)
                        or (latest_trial_now is not None and not latest_trial_now.can_apply and best_trial_now is None)
                    )
                ):
                    gate_block_reason = "unrepaired_failure"
                    failed_str = ", ".join(last_turn_failed_tools) if last_turn_failed_tools else "propose_and_preview_trial (blocked)"
                    gate_correction = (
                        f"Verification gate blocked premature completion: a prior step failed or was blocked ({failed_str}) "
                        "and no verified passing candidate exists yet. Analyze the cause and call a tool to repair and "
                        "re-verify your edit within the remaining turn budget instead of skipping or claiming success."
                    )
                if gate_block_reason:
                    gate_rejections += 1
                    gate_rejection_reasons.append(gate_block_reason)
                    add_span(
                        "reflect",
                        "verification_gate",
                        turn_start,
                        "blocked",
                        in_tok=turn_in,
                        out_tok=turn_out,
                        detail={
                            "reason": gate_block_reason,
                            "turn": turn,
                            "failed_tools": list(last_turn_failed_tools),
                        },
                    )
                    turn_diagnostics.append(_build_turn_entry("verification_blocked", []))
                    messages.append(response.raw_assistant_message)
                    messages.append({"role": "user", "text": gate_correction})
                    last_turn_failed_tools = []
                    continue
                add_span("reason", f"turn_{turn}_final", turn_start, "ok",
                         in_tok=turn_in, out_tok=turn_out, detail=reason_detail)
                turn_diagnostics.append(_build_turn_entry("final", []))
                final_feedback = cand_fb
                break

            # Unstructured intermediate text (e.g. model forgot schema); ask strictly on next turn.
            stalled_turns += 1
            if stalled_turns >= 2 and not forced_final_reason:
                forced_final_reason = "stall_recovery"
            add_span("reason", f"turn_{turn}_prose", turn_start, "blocked",
                     in_tok=turn_in, out_tok=turn_out, detail=reason_detail)
            turn_diagnostics.append(_build_turn_entry("prose", []))
            messages.append(response.raw_assistant_message)
            messages.append({
                "role": "user",
                "text": (
                    "Either invoke the appropriate diagnostic/trial tool OR emit a single strict JSON object "
                    f"(no prose/markdown outside JSON) containing ALL required top-level keys: {_FINAL_SCHEMA_KEYS}."
                ),
            })

        def _with_backtrack_notice(report: AgentReport, from_idx: int | None, to_idx: int,
                                   from_score: float | None, to_score: float) -> AgentReport:
            if from_idx is not None and from_score is not None:
                en = (
                    f"Auto-backtracked from Trial #{from_idx} ({from_score:.1f}/100) to stronger "
                    f"Trial #{to_idx} ({to_score:.1f}/100) based on objective checks."
                )
                zh = (
                    f"已根据客观核验分从第 {from_idx} 次试调（{from_score:.1f}/100）"
                    f"自动回溯至更稳健的第 {to_idx} 次试调（{to_score:.1f}/100）。"
                )
            else:
                en = f"Selected stronger verified Trial #{to_idx} ({to_score:.1f}/100) based on objective checks."
                zh = f"已根据客观核验分选用更稳健的第 {to_idx} 次试调（{to_score:.1f}/100）。"
            return replace(report, notices=(*report.notices, (en, zh)))

        def _candidate_within_scope(cand: TrialCandidate | None) -> bool:
            if cand_ref_evs is None or cand is None or len(cand.actions) != 1:
                return False
            s_id, r_base, r_anchor, l_ev = cand_ref_evs
            return bool(
                candidate_style_drift(s_id, r_base, r_anchor, values_after_action(l_ev, cand.actions[0]))["within_scope"]
            )

        def _candidate_within_trajectory_guard(cand: TrialCandidate | None) -> bool:
            if cand_ref_evs is not None or (traj_digest is None and active_style_profile is None):
                return True
            if cand is None or not cand.actions:
                return False
            act = tuple(cand.actions)
            return bool(
                evaluate_trial_trajectory_guard(
                    traj_digest,
                    live_ev,
                    _values_after_actions(live_ev, act),
                    style_profile=active_style_profile,
                    goal=request.goal,
                    question=getattr(request, "question", ""),
                )["within_guard"]
            )

        def _select_best_candidate() -> TrialCandidate | None:
            if cand_ref_evs is not None:
                in_scope = [
                    c for c in ctx.trial_ledger.candidates
                    if c.can_apply and c.actions and _candidate_within_scope(c)
                ]
                if in_scope:
                    return max(in_scope, key=lambda c: (float(c.score.total), int(c.trial_index)))
            elif traj_digest is not None or active_style_profile is not None:
                in_guard = [
                    c for c in ctx.trial_ledger.candidates
                    if c.can_apply and c.actions and _candidate_within_trajectory_guard(c)
                ]
                if in_guard:
                    return max(in_guard, key=lambda c: (round(float(c.score.total), 2), int(c.trial_index)))
            return ctx.trial_ledger.best()

        backtracked_info: dict[str, Any] | None = None
        best_cand = _select_best_candidate()
        latest_cand = ctx.trial_ledger.latest()

        synthesized_fallback = False
        active_report_override: tuple[int, AgentReport] | None = None
        if final_feedback is None and (best_cand is not None or ctx.best_trial is not None):
            # Synthesize bounded fallback using the highest-scoring verified trial.
            synthesized_fallback = True
            if best_cand is not None:
                actions, plan, report = best_cand.actions, best_cand.plan, best_cand.report
                if latest_cand is not None and latest_cand.trial_index != best_cand.trial_index:
                    backtracked_info = {
                        "from_trial_index": int(latest_cand.trial_index),
                        "to_trial_index": int(best_cand.trial_index),
                        "from_score": float(latest_cand.score.total),
                        "to_score": float(best_cand.score.total),
                        "reason": "fallback_best_candidate",
                    }
                    report = _with_backtrack_notice(
                        report,
                        latest_cand.trial_index,
                        best_cand.trial_index,
                        latest_cand.score.total,
                        best_cand.score.total,
                    )
                    add_span("reflect", "backtrack_to_best", time.monotonic(), "ok", detail=backtracked_info)
            else:
                assert ctx.best_trial is not None
                actions, plan, report = ctx.best_trial
            if aborted_reason:
                report = replace(report, notices=(*report.notices, (aborted_reason, aborted_reason)))
            if best_cand is not None and report is not best_cand.report:
                active_report_override = (best_cand.trial_index, report)
            final_feedback = CoachFeedback(
                photo_id=request.photo_id,
                session_id=request.session_id,
                state_version=request.state_version,
                main_change="Verified reversible trial prepared after multi-step inspection.",
                reason=plan.objective,
                next_step_or_stop=f"Compare and apply the verified trial: {actions[0].label}" if actions else "No edit.",
                observe_and_stop_when=plan.uncertainty,
                evidence=tuple(f"Observed ({f.region}): {f.observation}" for f in plan.findings),
                source="AI · " + self.adapter.config.model,
                answer=plan.objective,
                question=request.question,
                actions=actions,
                action_notice="",
                agent_plan=plan,
                agent_report=report,
                follow_up_context=copy.deepcopy(request.follow_up) if request.follow_up is not None else None,
            )

        if final_feedback is None:
            if any(s.node == "abort" and s.name == "budget_exhausted" for s in spans):
                raise BudgetExceeded(aborted_reason or "Session budget limit reached.")
            raise ApiError("invalid_response")

        # Ensure final feedback carries a verified AgentReport matching its exact actions,
        # and automatically backtrack when a final recommendation regresses relative to a verified trial.
        fin_start = time.monotonic()
        extra_rendered: list[TrialCandidate] = []
        if final_feedback.agent_plan is not None:
            plan = final_feedback.agent_plan
            policy_msg = action_policy(plan, final_feedback.actions, request.goal, getattr(request, "question", ""))
            if not synthesized_fallback:
                if not final_feedback.actions:
                    if (
                        not final_feedback.action_notice
                        and plan.decision == "recommend"
                        and not policy_msg
                        and (
                            (best_cand is not None and best_cand.actions and best_cand.can_apply)
                            or (ctx.best_trial is not None and ctx.best_trial[0] and ctx.best_trial[2].can_apply)
                        )
                    ):
                        if best_cand is not None and best_cand.actions and best_cand.can_apply:
                            best_actions, best_report = best_cand.actions, best_cand.report
                            if latest_cand is not None and latest_cand.trial_index != best_cand.trial_index:
                                backtracked_info = {
                                    "from_trial_index": int(latest_cand.trial_index),
                                    "to_trial_index": int(best_cand.trial_index),
                                    "from_score": float(latest_cand.score.total),
                                    "to_score": float(best_cand.score.total),
                                    "reason": "omitted_actions_recovered_best",
                                }
                                best_report = _with_backtrack_notice(
                                    best_report,
                                    latest_cand.trial_index,
                                    best_cand.trial_index,
                                    latest_cand.score.total,
                                    best_cand.score.total,
                                )
                                active_report_override = (best_cand.trial_index, best_report)
                                add_span("reflect", "backtrack_to_best", fin_start, "ok", detail=backtracked_info)
                        else:
                            assert ctx.best_trial is not None
                            best_actions, _, best_report = ctx.best_trial
                        final_feedback = replace(final_feedback, actions=best_actions, agent_report=best_report)
                    else:
                        report = AgentReport("no_edit", trace=("observe", "diagnose", plan.decision))
                        final_feedback = replace(final_feedback, agent_report=report)
                else:
                    matched_report: AgentReport | None = None
                    matched_score = None
                    matched_trial_idx: int | None = None
                    sig = sig_fn(final_feedback.actions)
                    allow_stale_blocked = not (ctx.inspected_100pct or ctx.inspected_corner_100pct)
                    matched_cand = ctx.trial_ledger.find_matching(
                        sig_fn,
                        final_feedback.actions,
                        plan,
                        allow_stale_blocked=allow_stale_blocked,
                    )
                    if matched_cand is not None:
                        matched_report = matched_cand.report
                        matched_score = matched_cand.score
                        matched_trial_idx = matched_cand.trial_index
                    else:
                        for candidate in (ctx.best_trial, ctx.last_trial):
                            if candidate is None:
                                continue
                            c_actions, c_plan, c_report = candidate
                            stale_blocked = (not c_report.can_apply) and (ctx.inspected_100pct or ctx.inspected_corner_100pct)
                            if (not stale_blocked
                                    and sig_fn(c_actions) == sig
                                    and c_plan.decision == plan.decision
                                    and c_plan.checks == plan.checks):
                                matched_report = c_report
                                matched_score = c_report.score
                                break
                    if matched_report is None and render_trial is not None:
                        matched_report, matched_delta = evaluate_trial_candidate(
                            request, plan, final_feedback.actions, render_trial,
                            cancel=cancel, allow_detail=ctx.inspected_100pct, allow_ca=ctx.inspected_corner_100pct,
                        )
                        matched_score = matched_report.score or score_trial_candidate(
                            matched_report,
                            matched_delta,
                            plan=plan,
                            goal=request.goal,
                            question=getattr(request, "question", ""),
                        )
                        if matched_report.trial_preview is not None:
                            next_idx = max((c.trial_index for c in ctx.trial_ledger.candidates), default=0) + 1
                            matched_trial_idx = next_idx
                            extra_rendered.append(
                                TrialCandidate(
                                    trial_index=next_idx,
                                    actions=final_feedback.actions,
                                    plan=plan,
                                    report=matched_report,
                                    metrics_delta=matched_delta,
                                    score=matched_score,
                                    action_label=final_feedback.actions[0].label if final_feedback.actions else "",
                                    rendered=True,
                                )
                            )
                    if matched_report is not None:
                        if matched_cand is not None and matched_cand.actions:
                            final_feedback = replace(
                                final_feedback,
                                actions=matched_cand.actions,
                                agent_report=matched_report,
                            )
                        else:
                            final_feedback = replace(final_feedback, agent_report=matched_report)

                    if (
                        not final_feedback.action_notice
                        and plan.decision == "recommend"
                        and not policy_msg
                        and best_cand is not None
                        and best_cand.can_apply
                        and best_cand.actions
                        and sig_fn(best_cand.actions) != sig
                        and matched_report is not None
                    ):
                        final_failed = not matched_report.can_apply
                        score_regressed = (
                            matched_score is not None
                            and best_cand.score.total >= matched_score.total + _BACKTRACK_SCORE_MARGIN
                        )
                        allow_backtrack = final_failed or score_regressed
                        if cand_ref_evs is not None and allow_backtrack and not final_failed:
                            steer_id, ref_base, ref_anchor, live_ev_ref = cand_ref_evs
                            cur_act = final_feedback.actions[0] if len(final_feedback.actions) == 1 else None
                            best_act = best_cand.actions[0] if len(best_cand.actions) == 1 else None
                            cur_ok = candidate_style_drift(
                                steer_id, ref_base, ref_anchor, values_after_action(live_ev_ref, cur_act)
                            )["within_scope"]
                            best_ok = candidate_style_drift(
                                steer_id, ref_base, ref_anchor, values_after_action(live_ev_ref, best_act)
                            )["within_scope"]
                            if cur_ok and not best_ok:
                                allow_backtrack = False
                        elif cand_ref_evs is None and (traj_digest is not None or active_style_profile is not None) and not final_failed:
                            cur_act = tuple(final_feedback.actions)
                            cur_guard_ok = evaluate_trial_trajectory_guard(
                                traj_digest,
                                live_ev,
                                _values_after_actions(live_ev, cur_act),
                                style_profile=active_style_profile,
                                goal=request.goal,
                                question=getattr(request, "question", ""),
                            )["within_guard"]
                            best_guard_ok = _candidate_within_trajectory_guard(best_cand)
                            if cur_guard_ok and not best_guard_ok:
                                allow_backtrack = False
                            elif (not cur_guard_ok) and best_guard_ok:
                                allow_backtrack = True
                        if allow_backtrack:
                            from_idx = (
                                matched_trial_idx
                                if matched_trial_idx is not None
                                else (
                                    latest_cand.trial_index
                                    if (latest_cand is not None and latest_cand.trial_index != best_cand.trial_index)
                                    else None
                                )
                            )
                            from_score = (
                                float(matched_score.total)
                                if matched_score is not None
                                else (float(latest_cand.score.total) if latest_cand is not None else None)
                            )
                            backtracked_info = {
                                "from_trial_index": from_idx,
                                "to_trial_index": int(best_cand.trial_index),
                                "from_score": from_score,
                                "to_score": float(best_cand.score.total),
                                "reason": "final_blocked" if final_failed else "final_score_regressed",
                            }
                            backtracked_report = _with_backtrack_notice(
                                best_cand.report,
                                from_idx,
                                best_cand.trial_index,
                                from_score,
                                best_cand.score.total,
                            )
                            active_report_override = (best_cand.trial_index, backtracked_report)
                            final_feedback = replace(
                                final_feedback,
                                actions=best_cand.actions,
                                agent_report=backtracked_report,
                            )
                            add_span("reflect", "backtrack_to_best", fin_start, "ok", detail=backtracked_info)

            if (
                not final_feedback.action_notice
                and plan.decision == "recommend"
                and not action_policy(plan, final_feedback.actions, request.goal, getattr(request, "question", ""))
            ):
                all_rendered = list(ctx.trial_ledger.rendered_candidates()) + extra_rendered
                if active_report_override is not None:
                    ov_idx, ov_rep = active_report_override
                    all_rendered = [
                        replace(c, report=ov_rep) if c.trial_index == ov_idx else c
                        for c in all_rendered
                    ]
                while len(all_rendered) > MAX_TRIAL_CANDIDATES:
                    active_sig = sig_fn(final_feedback.actions) if final_feedback.actions else ()
                    best_id = best_cand.trial_index if best_cand is not None else None
                    drop_candidates = [
                        (1 if c.can_apply else 0, c.score.total, c.trial_index, idx)
                        for idx, c in enumerate(all_rendered)
                        if c.trial_index != best_id and sig_fn(c.actions) != active_sig
                    ]
                    if not drop_candidates:
                        all_rendered = all_rendered[-MAX_TRIAL_CANDIDATES:]
                        break
                    drop_candidates.sort()
                    all_rendered.pop(drop_candidates[0][3])
                final_feedback = replace(final_feedback, trial_candidates=tuple(all_rendered))

        cand_ref_diag: dict[str, Any] | None = None
        if cand_ref is not None and cand_ref_evs is not None:
            steer_id, ref_base, ref_anchor, live_ev = cand_ref_evs
            policy_blocked = bool(final_feedback.action_notice) or (
                final_feedback.agent_plan is not None and final_feedback.agent_plan.decision != "recommend"
            )
            fin_action = (
                final_feedback.actions[0]
                if (len(final_feedback.actions) == 1 and not policy_blocked)
                else None
            )
            drift_res = candidate_style_drift(
                steer_id, ref_base, ref_anchor, values_after_action(live_ev, fin_action)
            )
            cand_ref_diag = {
                "steer_id": steer_id,
                "trial_index": cand_ref["trial_index"],
                "selected_subset_only": bool(cand_ref["selected_subset_only"]),
                "has_proposal": bool(drift_res["has_proposal"]),
                "within_scope": bool(drift_res["within_scope"]),
                "changed": list(drift_res["changed"]),
                "out_of_scope": list(drift_res["out_of_scope"]),
                "magnitude_violations": list(drift_res["magnitude_violations"]),
            }

        verified_items: list[str] = []
        inferred_items: list[str] = []
        unverified_items: list[str] = []
        for tname in succeeded_tools:
            if tname == "propose_and_preview_trial":
                continue
            verified_items.append(f"Tool '{tname}' executed and returned objective data.")
        rep = final_feedback.agent_report
        best_final = ctx.trial_ledger.best()
        if rep is not None and rep.trial_preview is not None:
            if rep.can_apply:
                score_txt = f" (score {best_final.score.total:.1f}/100)" if best_final is not None else ""
                verified_items.append(
                    f"Trial render passed objective verification checks{score_txt}."
                )
            else:
                unverified_items.append(
                    "Trial render did not pass objective verification checks and requires review before applying."
                )
        elif final_feedback.actions:
            unverified_items.append(
                "Proposed edit actions were not visually verified with a trial render."
            )
        for tname, err_code in unresolved_failed_tools.items():
            unverified_items.append(f"Tool '{tname}' failed ({err_code}) without a subsequent verified retry.")
        if final_feedback.agent_plan is not None:
            for finding in final_feedback.agent_plan.findings[:4]:
                inferred_items.append(f"{finding.region}: {finding.observation} ({finding.confidence})")
            if final_feedback.agent_plan.uncertainty:
                unverified_items.append(final_feedback.agent_plan.uncertainty)
        elif final_feedback.evidence:
            for ev_line in final_feedback.evidence[:4]:
                inferred_items.append(str(ev_line))
        evidence_breakdown = {
            "verified": tuple(verified_items),
            "inferred": tuple(inferred_items),
            "unverified": tuple(unverified_items),
        }
        verification_gate_summary = {
            "turn_policy": self.run_budget.turn_policy,
            "max_llm_turns": int(self.run_budget.max_llm_turns),
            "turns_used": int(turns_used),
            "gate_rejections": int(gate_rejections),
            "gate_rejection_reasons": list(gate_rejection_reasons),
            "verified_count": len(verified_items),
            "inferred_count": len(inferred_items),
            "unverified_count": len(unverified_items),
        }

        trajectory_guard_diag: dict[str, Any] | None = None
        if cand_ref_evs is None and (traj_digest is not None or active_style_profile is not None):
            tg_policy_blocked = bool(final_feedback.action_notice) or (
                final_feedback.agent_plan is not None and final_feedback.agent_plan.decision != "recommend"
            )
            tg_fin_action = (
                tuple(final_feedback.actions) if not tg_policy_blocked else ()
            )
            fin_guard = evaluate_trial_trajectory_guard(
                traj_digest,
                live_ev,
                _values_after_actions(live_ev, tg_fin_action),
                style_profile=active_style_profile,
                goal=request.goal,
                question=getattr(request, "question", ""),
            )
            trajectory_guard_diag = {
                "trajectory_active": traj_digest is not None,
                "style_profile_active": active_style_profile is not None,
                "snapshots_analyzed": int(traj_digest["snapshots_analyzed"]) if traj_digest is not None else 0,
                "style_profile_samples": int(active_style_profile["sample_count"]) if active_style_profile is not None else 0,
                "trajectory_risk": str(fin_guard["risk_level"]),
                "guard_triggers": int(trajectory_guard_triggers),
                "style_drift_triggers": int(style_drift_triggers),
                "final_within_guard": bool(fin_guard["within_guard"]),
                "overcooking_violations": list(fin_guard["overcooking_violations"])[:8],
                "reversal_violations": list(fin_guard["reversal_violations"])[:8],
                "style_drift_parameters": list(fin_guard["style_drift_parameters"])[:8],
            }

        final_cand_match: TrialCandidate | None = None
        if final_feedback.actions:
            if synthesized_fallback or backtracked_info is not None:
                final_cand_match = best_cand
            else:
                active_sig = sig_fn(final_feedback.actions)
                final_cand_match = next(
                    (c for c in reversed(ctx.trial_ledger.candidates) if sig_fn(c.actions) == active_sig),
                    None,
                )
                if final_cand_match is None and extra_rendered:
                    final_cand_match = extra_rendered[-1]
        final_policy_blocked = bool(final_feedback.action_notice) or (
            final_feedback.agent_plan is not None and final_feedback.agent_plan.decision != "recommend"
        )
        unblocked_cand_match = None if final_policy_blocked else final_cand_match

        final_trial_clip_kind: str | None = None
        if final_cand_match is not None:
            hk = final_cand_match.metrics_delta.get("highlight_clip_kind")
            if isinstance(hk, str) and hk in _VALID_CLIP_KINDS:
                final_trial_clip_kind = hk

        clipping_grounding_diag: dict[str, Any] = {
            "whole_clip_kind": whole_clip_kind,
            "whole_white_percent": whole_white_pct,
            "whole_all_white_percent": whole_all_white_pct,
            "roi_clip_kind": roi_clip_kind,
            "roi_white_percent": roi_white_pct,
            "roi_all_white_percent": roi_all_white_pct,
            "chromatic_only_trials": int(chromatic_only_trials),
            "neutral_blowout_trials": int(neutral_blowout_trials),
            "roi_blowout_trials": int(roi_blowout_trials),
            "final_trial_clip_kind": final_trial_clip_kind,
        }

        final_trial_shadow_kind: str | None = None
        final_trial_shadow_tone: str | None = None
        if final_cand_match is not None:
            sk_f = final_cand_match.metrics_delta.get("shadow_crush_kind")
            if isinstance(sk_f, str) and sk_f in _VALID_SHADOW_CRUSH_KINDS:
                final_trial_shadow_kind = sk_f
            st_f = final_cand_match.metrics_delta.get("shadow_chromatic_tone")
            if isinstance(st_f, str) and st_f in _VALID_SHADOW_CHROMATIC_TONES:
                final_trial_shadow_tone = st_f

        shadow_grounding_diag: dict[str, Any] = {
            "whole_shadow_kind": whole_shadow_kind,
            "whole_shadow_tone": whole_shadow_tone,
            "whole_black_percent": whole_black_pct,
            "whole_any_black_percent": whole_any_black_pct,
            "whole_all_near_black_percent": whole_all_near_black_pct,
            "roi_shadow_kind": roi_shadow_kind,
            "roi_shadow_tone": roi_shadow_tone,
            "roi_black_percent": roi_black_pct,
            "roi_any_black_percent": roi_any_black_pct,
            "roi_all_near_black_percent": roi_all_near_black_pct,
            "chromatic_shadow_only_trials": int(chromatic_shadow_only_trials),
            "blocked_black_trials": int(blocked_black_trials),
            "near_black_crush_trials": int(near_black_crush_trials),
            "roi_shadow_crush_trials": int(roi_shadow_crush_trials),
            "moody_intent_trials": int(moody_intent_trials),
            "final_trial_shadow_kind": final_trial_shadow_kind,
            "final_trial_shadow_tone": final_trial_shadow_tone,
        }

        final_curve_status: str | None = None
        final_black_y: float | None = None
        final_mid_slope: float | None = None
        if final_feedback.actions and not final_policy_blocked:
            matched_crv_doc = (
                unblocked_cand_match.metrics_delta.get("curve_grounding")
                if unblocked_cand_match is not None
                and isinstance(unblocked_cand_match.metrics_delta.get("curve_grounding"), dict)
                else None
            )
            if matched_crv_doc is not None:
                st_f = matched_crv_doc.get("status")
                if isinstance(st_f, str) and st_f in _VALID_CURVE_STATUSES:
                    final_curve_status = st_f
                by_f = matched_crv_doc.get("black_point_y")
                if isinstance(by_f, (int, float)) and not isinstance(by_f, bool) and math.isfinite(float(by_f)):
                    final_black_y = round(max(0.0, min(1.0, float(by_f))), 4)
                ms_f = matched_crv_doc.get("midtone_max_slope")
                if isinstance(ms_f, (int, float)) and not isinstance(ms_f, bool) and math.isfinite(float(ms_f)):
                    final_mid_slope = round(max(-10_000.0, min(10_000.0, float(ms_f))), 4)
            else:
                final_ev = _values_after_actions(live_ev, tuple(final_feedback.actions))
                if final_ev.rgb_curve != IDENTITY_CURVE or curve_trials > 0 or baseline_curve_status != "identity":
                    fin_diag = analyze_rgb_curve(
                        final_ev.rgb_curve,
                        contrast=final_ev.contrast,
                        goal=request.goal,
                        question=getattr(request, "question", ""),
                    )
                    final_curve_status = fin_diag["status"]
                    final_black_y = fin_diag["black_point_y"]
                    final_mid_slope = fin_diag["midtone_max_slope"]

        curve_grounding_diag: dict[str, Any] = {
            "baseline_status": baseline_curve_status,
            "baseline_black_point_y": baseline_black_y,
            "baseline_midtone_max_slope": baseline_mid_slope,
            "curve_trials": int(curve_trials),
            "guard_triggered_trials": int(curve_guard_triggered_trials),
            "non_monotonic_trials": int(non_monotonic_trials),
            "washed_black_trials": int(washed_black_trials),
            "crushed_shadow_trials": int(crushed_shadow_trials),
            "steep_midtone_trials": int(steep_midtone_trials),
            "matte_intent_trials": int(matte_intent_trials),
            "final_curve_status": final_curve_status,
            "final_black_point_y": final_black_y,
            "final_midtone_max_slope": final_mid_slope,
        }

        final_trial_balance_kind: str | None = None
        final_trial_dominant_cast: str | None = None
        if unblocked_cand_match is not None and isinstance(unblocked_cand_match.metrics_delta.get("color_balance_grounding"), dict):
            cb_fdoc = unblocked_cand_match.metrics_delta["color_balance_grounding"]
            fk_cb = cb_fdoc.get("color_balance_kind")
            if isinstance(fk_cb, str) and fk_cb in _VALID_COLOR_BALANCE_KINDS:
                final_trial_balance_kind = fk_cb
            fc_cb = cb_fdoc.get("dominant_cast")
            if isinstance(fc_cb, str) and fc_cb in _VALID_COLOR_CAST_DIRECTIONS:
                final_trial_dominant_cast = fc_cb

        color_balance_grounding_diag: dict[str, Any] = {
            "whole_balance_kind": whole_balance_kind,
            "whole_dominant_cast": whole_dominant_cast,
            "whole_midtone_chroma": whole_midtone_chroma,
            "whole_neutral_chroma": whole_neutral_chroma,
            "roi_balance_kind": roi_balance_kind,
            "roi_dominant_cast": roi_dominant_cast,
            "neutral_shift_trials": int(neutral_shift_trials),
            "midtone_cast_trials": int(midtone_cast_trials),
            "skin_shift_trials": int(skin_shift_trials),
            "wb_conflict_trials": int(wb_conflict_trials),
            "roi_balance_shift_trials": int(roi_balance_shift_trials),
            "creative_grade_trials": int(creative_grade_trials),
            "final_trial_balance_kind": final_trial_balance_kind,
            "final_trial_dominant_cast": final_trial_dominant_cast,
        }

        final_stack_kind: str | None = None
        final_active_masks: int | None = None
        final_overlap_pct: float | None = None
        final_peak_ev: float | None = None
        final_backdrop_bleed_kind: str | None = None
        if unblocked_cand_match is not None and isinstance(unblocked_cand_match.metrics_delta.get("mask_stack_grounding"), dict):
            ms_fdoc = unblocked_cand_match.metrics_delta["mask_stack_grounding"]
            f_sk = ms_fdoc.get("mask_stack_kind")
            if isinstance(f_sk, str) and f_sk in _VALID_MASK_STACK_KINDS:
                final_stack_kind = f_sk
            final_active_masks = max(0, min(4, _safe_int(ms_fdoc.get("active_mask_count"), 0)))
            final_overlap_pct = round(
                max(0.0, min(100.0, _safe_float(ms_fdoc.get("overlap_fraction"), 0.0) * 100.0)), 2
            )
            f_pos = _safe_float(ms_fdoc.get("peak_positive_ev"), 0.0)
            f_neg = _safe_float(ms_fdoc.get("peak_negative_ev"), 0.0)
            final_peak_ev = round(max(-12.0, min(12.0, f_neg if abs(f_neg) > abs(f_pos) else f_pos)), 2)
            f_bk = ms_fdoc.get("backdrop_bleed_kind")
            if isinstance(f_bk, str) and f_bk in _VALID_BACKDROP_BLEED_KINDS:
                final_backdrop_bleed_kind = f_bk

        mask_stack_grounding_diag: dict[str, Any] = {
            "baseline_stack_kind": baseline_stack_kind,
            "baseline_active_masks": int(baseline_active_masks),
            "baseline_isolated_masks": int(baseline_isolated_masks),
            "baseline_overlap_percent": baseline_overlap_pct,
            "baseline_peak_ev": baseline_peak_ev,
            "mask_trials": int(mask_trials),
            "stack_overfill_trials": int(stack_overfill_trials),
            "backdrop_bleed_trials": int(backdrop_bleed_trials),
            "isolation_dropped_trials": int(isolation_dropped_trials),
            "feather_hard_trials": int(feather_hard_trials),
            "isolated_stack_trials": int(isolated_stack_trials),
            "final_stack_kind": final_stack_kind,
            "final_active_masks": final_active_masks,
            "final_overlap_percent": final_overlap_pct,
            "final_peak_ev": final_peak_ev,
            "final_backdrop_bleed_kind": final_backdrop_bleed_kind,
        }

        finalize_detail: dict[str, Any] = {
            "can_apply": bool(final_feedback.agent_report and final_feedback.agent_report.can_apply),
            "trial_candidates": len(final_feedback.trial_candidates),
            "backtracked": backtracked_info is not None,
            "turn_policy": self.run_budget.turn_policy,
            "gate_rejections": int(gate_rejections),
        }
        if cand_ref_diag is not None:
            finalize_detail["candidate_steer_id"] = cand_ref_diag["steer_id"]
            finalize_detail["candidate_refinement_within_scope"] = cand_ref_diag["within_scope"]
            finalize_detail["candidate_refinement_has_proposal"] = bool(cand_ref_diag["has_proposal"])
            finalize_detail["candidate_refinement_drift_count"] = (
                len(cand_ref_diag["out_of_scope"]) + len(cand_ref_diag["magnitude_violations"])
            )
        if backtracked_info is not None:
            finalize_detail["backtrack_to_trial_index"] = int(backtracked_info["to_trial_index"])
            finalize_detail["backtrack_reason"] = str(backtracked_info["reason"])
            if backtracked_info.get("from_trial_index") is not None:
                finalize_detail["backtrack_from_trial_index"] = int(backtracked_info["from_trial_index"])
        if trajectory_guard_diag is not None:
            finalize_detail["trajectory_within_guard"] = trajectory_guard_diag["final_within_guard"]
            finalize_detail["trajectory_guard_triggers"] = trajectory_guard_diag["guard_triggers"]
        populate_grounding_finalize_detail(
            finalize_detail,
            {
                "clipping_grounding": clipping_grounding_diag,
                "shadow_grounding": shadow_grounding_diag,
                "curve_grounding": curve_grounding_diag,
                "color_balance_grounding": color_balance_grounding_diag,
                "mask_stack_grounding": mask_stack_grounding_diag,
            },
        )
        add_span("finalize", "ready_for_user", fin_start, "ok", detail=finalize_detail)
        final_feedback = replace(
            final_feedback,
            agent_trace=tuple(spans),
            inspected_crops=tuple(ctx.inspected_crops),
            evidence_breakdown=evidence_breakdown,
        )
        fault_recovery_summary = {
            "schema_drifts_recovered": schema_drifts_recovered,
            "schema_drift_kinds": sorted(schema_drift_kinds),
            "repeated_tool_calls_blocked": repeated_tool_calls_blocked,
            "mask_bounds_rejected": mask_bounds_rejected,
            "mask_coercions": mask_coercions,
            "oscillations_detected": oscillations_detected,
            "forced_final_reason": forced_final_reason,
        }
        return AgentRunResult(
            feedback=final_feedback,
            spans=tuple(spans),
            checkpoints=tuple(checkpoints),
            total_input_tokens=total_in if has_in else None,
            total_output_tokens=total_out if has_out else None,
            turns_used=turns_used,
            tool_calls_used=tool_calls_used,
            trial_renders_used=ctx.trial_count,
            live_photo_response=live_response,
            aborted_reason=aborted_reason,
            protocol=protocol,
            model=model,
            turn_diagnostics=tuple(turn_diagnostics),
            trial_ledger=tuple(ctx.trial_ledger.to_summary_list()),
            backtracked_trial=backtracked_info,
            fault_recovery=fault_recovery_summary,
            candidate_refinement=cand_ref_diag,
            verification_gate=verification_gate_summary,
            trajectory_guard=trajectory_guard_diag,
            clipping_grounding=clipping_grounding_diag,
            shadow_grounding=shadow_grounding_diag,
            curve_grounding=curve_grounding_diag,
            color_balance_grounding=color_balance_grounding_diag,
            mask_stack_grounding=mask_stack_grounding_diag,
            forbidden_literals=forbidden_trace_literals(state, request),
        )
