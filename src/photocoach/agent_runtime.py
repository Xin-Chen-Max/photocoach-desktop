"""Deterministic state-graph runtime, RunBudget, checkpoints, and replay for PhotoCoach Agent."""
from __future__ import annotations

from concurrent.futures import CancelledError
import copy
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
import json
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from .agent_memory import (
    _count_compacted_payloads,
    estimate_prompt_context_budget,
    evaluate_trial_trajectory_guard,
    measure_conversation_budget,
    validate_style_profile,
    validate_trajectory_digest,
)
from .agent_runtime_cache import PerRunRenderCache, is_trial_limit_only_turn, prune_exhausted_trial_tools, should_finalize_trial_budget_exhausted
from .agent_runtime_diagnostics import (
    _VALID_BACKTRACK_REASONS as _VALID_BACKTRACK_REASONS,
    _actions_signature as _actions_signature,
    _assess_reedit_convergence as _assess_reedit_convergence,
    _baseline_numeric_params as _baseline_numeric_params,
    _canonical_tool_call_key as _canonical_tool_call_key,
    _detect_trial_oscillation as _detect_trial_oscillation,
    _extract_action_control_paths as _extract_action_control_paths,
    _extract_non_numeric_signature as _extract_non_numeric_signature,
    _extract_numeric_trial_params as _extract_numeric_trial_params,
    _oscillation_eps as _oscillation_eps,
    _replay_bounded_float as _replay_bounded_float,
    _summarize_tool_call as _summarize_tool_call,
    _summarize_turn_diagnostics as _summarize_turn_diagnostics,
    replay_run_record as replay_run_record,
)
from .agent_runtime_grounding import GroundingRunTracker as GroundingRunTracker
from .agent_tools import ToolContext, ToolRegistry, ToolResult, build_default_tool_registry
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
from .budget import BudgetExceeded, RunAllocation, SessionBudget, validate_usd
from .i18n import AGENT_FINALIZING, AGENT_REASONING, AGENT_RETRY_WAIT, localize_budget_reason
from .coach import CoachFeedback, CoachRequest, validate_candidate_refinement_context, validate_coach_roi
from .coach_actions import (
    ACTION_CONFLICT_CODES,
    analyze_scene_lighting,
    candidate_style_drift,
    values_after_action,
)
from .coach_agent import (
    _BACKTRACK_SCORE_MARGIN,
    MAX_TRIAL_CANDIDATES,
    AgentReport,
    TrialCandidate,
    action_policy,
    candidate_rank_key,
    evaluate_trial_candidate,
    score_trial_candidate,
    select_diversity_eviction_index,
)
from .state import EditState, EditValues
from .telemetry import (
    GROUNDING_SPECS,
    forbidden_trace_literals,
    populate_grounding_finalize_detail,
    sanitize_trace_value,
)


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


def agent_request_context(
    request: CoachRequest, *, include_before: bool = True,
    playbook: Any | None = None, working_memory_snippet: str = "",
    style_memory_snippet: str = "", trajectory_digest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the same first-turn text for local review and agent dispatch."""
    working_memory_snippet = working_memory_snippet.strip()
    style_memory_snippet = style_memory_snippet.strip()
    ctx_dict = request_context(request, include_before=include_before)
    query_text = f"{request.question} {request.goal}".strip()
    if re.search(
        r"\b(?:spotlight|key[ _]?light|sunbeam|backlight|window[ _]?light|mountain[ _]?beam|lighting|light|mask|gradient)s?\b|"
        r"聚光|追光|补光|人造光|逆光|侧光|丁达尔|耶稣光|打光|光照|局部|蒙版|渐变",
        query_text,
        re.I,
    ):
        try:
            pre_anchors = analyze_scene_lighting(request.current_preview, request.question, request.goal,
                                                 roi=validate_coach_roi(request.roi))
            if pre_anchors:
                ctx_dict["precomputed_lighting_anchors"] = {
                    "source_x": pre_anchors.get("source_x"),
                    "source_y": pre_anchors.get("source_y"),
                    "horizon_y": pre_anchors.get("horizon_y"),
                    "target_box": (pre_anchors.get("lighting_target") or {}).get("bbox"),
                    "selected_subject_id": pre_anchors.get("selected_subject_id"),
                    "subject_candidates": (pre_anchors.get("subject_candidates") or ())[:3],
                }
        except Exception:
            pass
    if playbook is not None:
        pb_query = (f"follow up review {query_text}".strip() if request.follow_up is not None
                    else (query_text or "exposure tone color balance"))
        hints = playbook.search(pb_query, top_k=2)
        if hints:
            ctx_dict["playbook_hints"] = hints
    if working_memory_snippet:
        ctx_dict["session_working_memory"] = working_memory_snippet
    if style_memory_snippet:
        ctx_dict["user_style_preferences"] = style_memory_snippet
    traj_digest = validate_trajectory_digest(trajectory_digest)
    if traj_digest is not None and not (
        traj_digest["snapshots_analyzed"] >= 2
        or traj_digest["risk_level"] != "low"
        or traj_digest["undo_count"] > 0
    ):
        traj_digest = None
    if traj_digest is not None:
        ctx_dict["session_edit_trajectory"] = copy.deepcopy(traj_digest)
    return ctx_dict


def agent_instructions(retouch_mode: str) -> str:
    return RETOUCH_AGENT_INSTRUCTIONS if retouch_mode == "full_retouch" else AGENT_INSTRUCTIONS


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
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds < float("inf"):
        raise ValueError("timeout_seconds must be a positive finite number.")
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
        max_wall_seconds=min(3600.0, max(120.0, timeout_seconds * max_turns)),
        max_run_usd=max_run_usd,
        retouch_mode=mode,
        turn_policy=policy,
        verify_before_finalize=verify_before_finalize,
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
        if type(self.max_wall_seconds) not in (int, float) or not 0 < self.max_wall_seconds <= 3600:
            raise ValueError("max_wall_seconds must be in (0, 3600].")
        object.__setattr__(self, "max_run_usd", validate_usd(self.max_run_usd, "max_run_usd"))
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
        compaction_summary, token_budget_summary, ollama_summary = _summarize_turn_diagnostics(
            per_turn, self.protocol
        )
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
        try:
            cancel_event = cancel if cancel is not None else threading.Event()
            cached_render = (
                PerRunRenderCache(render_trial, cancel=cancel_event, stale_check=stale_check)
                if render_trial is not None
                else None
            )
            ctx = ToolContext(
                request=request,
                state=state,
                render_trial=cached_render,
                render_crop_100pct=render_crop_100pct,
                inspect_cfa=inspect_cfa,
                playbook=self.playbook,
                user_presets=tuple(user_presets or ()),
                snapshots=tuple(snapshots or ()),
                cancel=cancel_event,
                max_trials=self.run_budget.max_trial_renders,
                include_before=bool(include_before),
            )
            return self._run_context(ctx, include_before=include_before, progress=progress,
                                     stale_check=stale_check, initial_ticket=initial_ticket)
        finally:
            if initial_ticket is not None and self.session_budget is not None:
                self.session_budget.settle_unclaimed(initial_ticket)

    def _run_context(
        self, ctx: ToolContext, *, include_before: bool, progress: TransportProgress | None,
        stale_check: Callable[[], bool] | None, initial_ticket: str | None,
    ) -> AgentRunResult:
        request, state, cancel, render_trial = ctx.request, ctx.state, ctx.cancel, ctx.render_trial
        allocation = RunAllocation(self.session_budget, self.run_budget.max_run_usd)
        t_start = time.monotonic()
        deadline = t_start + self.run_budget.max_wall_seconds
        spans: list[TraceSpan] = []

        def remaining_time(*, before_dispatch: bool = False) -> float:
            if cancel.is_set() or (stale_check is not None and stale_check()):
                raise ApiError("cancelled")
            elapsed = max(0.0, time.monotonic() - t_start)
            remaining = self.run_budget.max_wall_seconds - elapsed
            # A new ApiConfig needs at least one second. Do not reserve an
            # attempt if its minimum transport timeout would exceed the run.
            if remaining <= 0 or (before_dispatch and isinstance(self.adapter, ApiCoach) and remaining < 1):
                raise ApiError("timeout", elapsed_seconds=elapsed,
                               timeout_seconds=self.run_budget.max_wall_seconds)
            return min(float(self.run_budget.max_wall_seconds), remaining)

        def ensure_active(*, before_dispatch: bool = False, started: float | None = None,
                          late_turn: Callable[[], dict[str, Any]] | None = None) -> None:
            try:
                remaining_time(before_dispatch=before_dispatch)
            except ApiError as error:
                if error.code == "timeout" and spans:
                    entry = late_turn() if late_turn else {}
                    if entry:
                        entry["error"] = str(error)
                        turn_diagnostics.append(entry)
                    add_span("abort", "run_timeout", time.monotonic() if started is None else started, "blocked",
                             in_tok=entry.get("input_tokens"), out_tok=entry.get("output_tokens"))
                    error.trace_record = _build_aborted_trace_record(str(error))
                raise

        ensure_active()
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
        ctx_dict = agent_request_context(
            request, include_before=include_before, playbook=self.playbook,
            working_memory_snippet=self.working_memory_snippet,
            style_memory_snippet=self.style_memory_snippet, trajectory_digest=self.trajectory_digest,
        )
        traj_digest = ctx_dict.get("session_edit_trajectory")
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
        grounding = GroundingRunTracker.from_evidence(app_ev)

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
        }
        grounding.populate_observe_detail(obs_detail)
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
        forbidden_lits = forbidden_trace_literals(state, request)

        def _build_aborted_trace_record(reason_text: str) -> dict[str, Any]:
            per_turn_snap = [dict(item) for item in turn_diagnostics]
            comp_sum, tb_sum, ol_sum = _summarize_turn_diagnostics(per_turn_snap, protocol)
            record = {
                "schema_version": 1,
                "state_version": request.state_version,
                "pipeline_version": request.pipeline_version,
                "protocol": protocol,
                "model": model,
                "turns_used": turns_used,
                "tool_calls_used": tool_calls_used,
                "trial_renders_used": ctx.trial_count,
                "total_input_tokens": total_in if has_in else None,
                "total_output_tokens": total_out if has_out else None,
                "aborted_reason": reason_text,
                "decision": "aborted",
                "can_apply": False,
                "actions_count": 0,
                "spans": [span.to_dict() for span in spans],
                "checkpoints": [cp.to_dict() for cp in checkpoints],
                "diagnostics": {
                    "per_turn": per_turn_snap,
                    "compaction_summary": comp_sum,
                    "token_budget_summary": tb_sum,
                    "ollama_summary": ol_sum,
                },
            }
            return sanitize_trace_value(record, forbidden_literals=forbidden_lits)
        verified_trial_ready = False
        forced_final_reason = ""
        tools = self.registry.specs()
        adapter_cfg = getattr(self.adapter, "config", None)
        dispatch_guard = ({"before_dispatch": lambda: remaining_time(before_dispatch=True)}
                          if isinstance(self.adapter, ApiCoach) else {})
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
        stalled_turns = consecutive_trial_limit_turns = 0
        schema_drifts_recovered = 0
        schema_drift_kinds: set[str] = set()
        repeated_tool_calls_blocked = 0
        mask_bounds_rejected = 0
        mask_coercions = 0
        oscillations_detected = 0
        action_conflicts_blocked = 0
        action_conflict_kinds: set[str] = set()
        partial_reedit_drops = 0
        reedit_convergences = 0
        prev_trial_paths: set[str] | None = None
        prev_trial_groups: set[str] = set()
        prev_trial_params: dict[str, float] = {}
        prev_trial_non_numeric: tuple[Any, ...] = ()
        prev_trial_clean = False
        prev_dropped_controls: frozenset[str] = frozenset()
        trial_validation_failures = 0
        last_turn_failed_tools: list[str] = []
        unresolved_failed_tools: dict[str, str] = {}
        succeeded_tools: list[str] = []
        gate_rejections = 0
        gate_rejection_reasons: list[str] = []
        trajectory_guard_triggers = 0
        style_drift_triggers = 0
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

        def _idle_compaction_info() -> dict[str, Any]:
            cur_budget = measure_conversation_budget(messages)
            return {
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

        def _estimate_turn_budget(
            msgs: list[dict[str, Any]],
            sys_txt: str,
            is_final: bool,
            out_toks: int,
            avail_tools: tuple[Any, ...] | None = None,
        ) -> dict[str, Any]:
            return estimate_prompt_context_budget(
                msgs,
                system_prompt=sys_txt,
                tools=() if is_final else (tools if avail_tools is None else avail_tools),
                protocol=protocol or "generic",
                output_tokens=out_toks,
                has_final_schema=is_final,
                final_schema_chars=_schema_chars(is_final),
            )

        def _append_aborted_turn_diag(
            turn_idx: int,
            is_final: bool,
            err_text: str,
            retries: int,
            comp: dict[str, Any],
            tb: dict[str, Any],
        ) -> None:
            turn_diagnostics.append({
                "turn": turn_idx,
                "status": "aborted",
                "force_final": bool(is_final),
                "protocol": protocol,
                "model": model,
                "error": err_text[:200],
                "retries": retries,
                "compaction": comp,
                "token_budget": tb,
            })

        for turn in range(1, self.run_budget.max_llm_turns + 1):
            ensure_active()
            offered_tools = prune_exhausted_trial_tools(
                tools, turn_policy=self.run_budget.turn_policy,
                trial_count=ctx.trial_count, max_trial_renders=self.run_budget.max_trial_renders,
            )
            force_final = (
                verified_trial_ready
                or bool(forced_final_reason)
                or not getattr(self.adapter, "supports_tools", True)
                or not offered_tools
                or (turn == self.run_budget.max_llm_turns)
                or (turn > 1 and not allocation.can_fit(2))
                or (tool_calls_used >= self.run_budget.max_tool_calls)
            )
            response = None
            turn_in: int | None = None
            turn_out: int | None = None
            turn_start = time.monotonic()
            compaction_info: dict[str, Any] | None = None
            turn_token_budget: dict[str, Any] | None = None
            retries_used = 0
            sys_prompt = agent_instructions(self.run_budget.retouch_mode)
            max_out_opt = int(getattr(adapter_cfg, "max_output_tokens", 0) or 0)
            for attempt in range(2):
                ensure_active(before_dispatch=True)
                if attempt and not allocation.can_fit(2):
                    # The failed attempt consumed a reservation, including on retries.
                    force_final = True
                if isinstance(progress, AgentProgress):
                    progress.set_agent_step(turn, self.run_budget.max_llm_turns,
                                            AGENT_FINALIZING if force_final else AGENT_REASONING)
                first_attempt = turn == 1 and attempt == 0
                try:
                    ticket = allocation.reserve(initial_ticket if first_attempt else None)
                except BudgetExceeded as exc:
                    reason_txt = str(exc)
                    add_span("abort", "budget_exhausted", time.monotonic(), "blocked", detail={"reason": reason_txt})
                    if first_attempt:
                        _append_aborted_turn_diag(
                            turn, force_final, reason_txt, retries_used, _idle_compaction_info(),
                            _estimate_turn_budget(messages, sys_prompt, force_final, max_out_opt, offered_tools),
                        )
                        exc.trace_record = _build_aborted_trace_record(reason_txt)
                        raise ApiError("rate_limit") from exc
                    aborted_reason = reason_txt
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
                        turn_token_budget = _estimate_turn_budget(call_messages, sys_prompt, force_final, max_out_opt, offered_tools)
                        remaining_time(before_dispatch=True)
                        response = self.adapter.step(
                            request,
                            sys_prompt,
                            call_messages,
                            () if force_final else offered_tools,
                            cancel_event=cancel,
                            progress=progress,
                            force_final_schema=force_final,
                            **dispatch_guard,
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
                            and allocation.can_fit(1)
                        ):
                            retry_exc = exc
                        else:
                            recoverable = ("timeout", "unavailable", "rate_limit", "invalid_response", "output_limit", "http_error")
                            if turn > 1 and ctx.best_trial is not None and exc.code in recoverable and not cancel.is_set():
                                aborted_reason = str(exc)
                                add_span("abort", f"turn_{turn}_{exc.code}", turn_start, "blocked", detail={"reason": aborted_reason})
                                response = None
                            else:
                                if exc.code != "cancelled" and not cancel.is_set():
                                    reason_txt = str(exc)
                                    add_span("abort", f"turn_{turn}_{exc.code}", turn_start, "blocked", detail={"reason": reason_txt})
                                    if compaction_info is None:
                                        compaction_info = _idle_compaction_info()
                                    if turn_token_budget is None:
                                        turn_token_budget = _estimate_turn_budget(messages, sys_prompt, force_final, max_out_opt, offered_tools)
                                    _append_aborted_turn_diag(
                                        turn, force_final, reason_txt, retries_used, compaction_info, turn_token_budget
                                    )
                                    exc.trace_record = _build_aborted_trace_record(reason_txt)
                                raise
                finally:
                    if ticket is not None:
                        self.session_budget.settle(ticket, turn_in, turn_out, success=turn_ok)
                if retry_exc is not None:
                    retries_used += 1
                    if isinstance(progress, AgentProgress):
                        progress.set_agent_step(turn, self.run_budget.max_llm_turns, AGENT_RETRY_WAIT)
                    sleep_end = min(deadline - 5.0, time.monotonic() + 2.5)
                    while time.monotonic() < sleep_end:
                        ensure_active()
                        time.sleep(0.2)
                    continue
                break
            if compaction_info is None:
                compaction_info = _idle_compaction_info()
            if turn_token_budget is None:
                turn_token_budget = _estimate_turn_budget(messages, sys_prompt, force_final, max_out_opt, offered_tools)
            if response is None:
                _append_aborted_turn_diag(
                    turn, force_final, aborted_reason, retries_used, compaction_info, turn_token_budget
                )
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
            cached_in = resp_diag.get("cached_input_tokens")
            if type(cached_in) is int and cached_in > 0:
                reason_detail["cached_input_tokens"] = cached_in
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
                if type(cached_in) is int and cached_in > 0:
                    entry["cached_input_tokens"] = cached_in
                if isinstance(ol_diag, dict):
                    entry["ollama"] = dict(ol_diag)
                if "schema_drift" in reason_detail:
                    entry["schema_drift"] = list(reason_detail["schema_drift"])
                return entry

            # Settle and account for a completed call even if its result is too late to use.
            ensure_active(started=turn_start, late_turn=lambda: _build_turn_entry("aborted", []))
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
                    if result.error == "action_conflict":
                        action_conflicts_blocked += 1
                        raw_codes = result.payload.get("conflict_codes")
                        if isinstance(raw_codes, (list, tuple)):
                            for code in raw_codes:
                                if isinstance(code, str) and code in ACTION_CONFLICT_CODES:
                                    action_conflict_kinds.add(code)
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
                        elif result.error in ("invalid_arguments", "invalid_proposal", "action_conflict"):
                            trial_validation_failures += 1
                            if result.error == "action_conflict":
                                base_hint = str(result.payload.get("repair_guidance") or "").strip()
                                repair = (
                                    f"Resolve the pre-render action conflict before retrying: {base_hint}"
                                    if base_hint
                                    else "Resolve the conflicting within-turn actions before retrying."
                                )
                            else:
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
                    if result.error == "action_conflict" and isinstance(result.payload.get("conflict_codes"), (list, tuple)):
                        detail_info["conflict_codes"] = list(dict.fromkeys(
                            c for c in result.payload["conflict_codes"]
                            if isinstance(c, str) and c in ACTION_CONFLICT_CODES
                        ))[:8]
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
                            grounding.record_trial(m_delta, ref_detail)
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
                            cur_paths, cur_groups = _extract_action_control_paths(trial_actions, baseline_mask_ids)
                            cur_non_numeric = _extract_non_numeric_signature(trial_actions)
                            cur_can_apply = bool(result.payload.get("can_apply"))
                            cur_warnings = (
                                (m_delta.get("warnings") if isinstance(m_delta, dict) else None)
                                or ()
                            )
                            cur_clean = bool(cur_can_apply and (not cur_warnings) and (not needs_repair))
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
                                restored_controls=prev_dropped_controls,
                                current_can_apply=cur_can_apply,
                                is_best=is_best_now,
                            )
                            conv_info = _assess_reedit_convergence(
                                prev_paths=prev_trial_paths,
                                prev_groups=prev_trial_groups,
                                prev_params=prev_trial_params,
                                prev_non_numeric=prev_trial_non_numeric,
                                prev_clean=prev_trial_clean,
                                curr_paths=cur_paths,
                                curr_groups=cur_groups,
                                curr_params=cur_params,
                                curr_non_numeric=cur_non_numeric,
                                current_can_apply=cur_can_apply,
                                current_clean=cur_clean,
                                needs_repair=needs_repair,
                                osc_info=osc_info,
                                comparison=comp_doc if isinstance(comp_doc, dict) else None,
                                turn=turn,
                                max_turns=self.run_budget.max_llm_turns,
                                trials_used=ctx.trial_count,
                                max_trials=self.run_budget.max_trial_renders,
                            )
                            result.payload["convergence"] = conv_info
                            reflex["convergence"] = conv_info
                            ref_detail["convergence_state"] = conv_info["state"]
                            if conv_info["state"] == "dropped_prior_edits":
                                partial_reedit_drops += 1
                                dropped_txt = ", ".join(conv_info["dropped_controls_vs_prev"][:6])
                                drop_msg = (
                                    f"Note: each trial evaluates from baseline (not incrementally); prior clean controls "
                                    f"({dropped_txt}) were omitted. Re-include intended prior edits in the complete actions list."
                                )
                                reflex_warns = list(reflex.get("warnings") or ())
                                reflex_warns.append(drop_msg)
                                reflex["warnings"] = reflex_warns
                                reflex["instruction"] = f"{reflex.get('instruction', '')} {drop_msg}".strip()
                                ref_detail["dropped_controls"] = conv_info["dropped_controls_vs_prev"][:6]
                            elif conv_info["state"] == "converged":
                                reedit_convergences += 1
                                best_idx = result.payload.get("best_trial_index")
                                conv_msg = (
                                    f"Re-edit converged (max parameter delta {conv_info['max_param_delta']:.4f}); "
                                    f"finalize now with the strongest verified Trial #{best_idx}."
                                    if best_idx is not None
                                    else "Re-edit converged; finalize now with this verified trial."
                                )
                                reflex["instruction"] = f"{reflex.get('instruction', '')} {conv_msg}".strip()
                                add_span(
                                    "reflect",
                                    "reedit_converged",
                                    time.monotonic(),
                                    "ok",
                                    detail={
                                        "trial_index": result.payload.get("trial_index"),
                                        "best_trial_index": best_idx,
                                        "max_param_delta": conv_info["max_param_delta"],
                                        "convergence_state": "converged",
                                    },
                                )
                                if not forced_final_reason:
                                    forced_final_reason = "reedit_converged"
                            prev_trial_paths = cur_paths
                            prev_trial_groups = cur_groups
                            prev_trial_params = cur_params
                            prev_trial_non_numeric = cur_non_numeric
                            prev_trial_clean = cur_clean
                            prev_dropped_controls = (
                                frozenset(conv_info["dropped_controls_vs_prev"])
                                if conv_info["state"] == "dropped_prior_edits"
                                else frozenset()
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
                                if not forced_final_reason or forced_final_reason == "reedit_converged":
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
                consecutive_trial_limit_turns = (consecutive_trial_limit_turns + 1) if is_trial_limit_only_turn(
                    turn_tool_rows, turn_policy=self.run_budget.turn_policy,
                    trial_count=ctx.trial_count, max_trial_renders=self.run_budget.max_trial_renders,
                ) else 0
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
                if not forced_final_reason:
                    if (
                        stalled_turns >= 2
                        or (repeated_tool_calls_blocked >= 2 and ctx.trial_ledger.best() is not None)
                    ):
                        forced_final_reason = "stall_recovery"
                    elif should_finalize_trial_budget_exhausted(
                        turn_policy=self.run_budget.turn_policy, trial_count=ctx.trial_count, max_trial_renders=self.run_budget.max_trial_renders,
                        turn_tool_rows=turn_tool_rows, unresolved_failed_tools=unresolved_failed_tools, best_cand=ctx.trial_ledger.best(),
                        latest_cand=ctx.trial_ledger.latest(), trial_history=ctx.trial_history, inspected_100pct=ctx.inspected_100pct,
                        inspected_corner_100pct=ctx.inspected_corner_100pct, consecutive_trial_limit_turns=consecutive_trial_limit_turns,
                    ):
                        forced_final_reason = "trial_budget_exhausted"
                turn_diagnostics.append(_build_turn_entry("tool_calls", turn_tool_rows))
                messages.append({"role": "tool_results", "results": tool_results})
                continue

            # A tool response still needs a separate turn to emit the final JSON.
            can_retry_with_tools = (
                not force_final and turn + 1 < self.run_budget.max_llm_turns
                and allocation.can_fit(2)
            )
            if response.final_feedback is not None:
                cand_fb = response.final_feedback
                cand_plan = cand_fb.agent_plan
                cand_decision = cand_plan.decision if cand_plan is not None else "recommend"
                is_edit_proposal = bool(cand_fb.actions) and cand_decision == "recommend"
                latest_trial_now = ctx.trial_ledger.latest()
                best_trial_now = ctx.trial_ledger.best()
                can_gate_retry = (
                    self.run_budget.verify_before_finalize
                    and can_retry_with_tools
                    and self.registry.get("propose_and_preview_trial") is not None
                    and render_trial is not None
                    and not forced_final_reason
                    and gate_rejections < 2
                    and time.monotonic() < deadline
                )
                gate_block_reason = ""
                gate_correction = ""
                if (
                    can_gate_retry
                    and is_edit_proposal
                    and ctx.trial_count == 0
                    and self.run_budget.max_trial_renders > 0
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
                    last_turn_failed_tools, consecutive_trial_limit_turns = [], 0
                    continue
                add_span("reason", f"turn_{turn}_final", turn_start, "ok",
                         in_tok=turn_in, out_tok=turn_out, detail=reason_detail)
                turn_diagnostics.append(_build_turn_entry("final", []))
                final_feedback = cand_fb
                break

            # Unstructured intermediate text (e.g. model forgot schema); ask strictly on next turn.
            stalled_turns, consecutive_trial_limit_turns = stalled_turns + 1, 0
            if stalled_turns >= 2 and not forced_final_reason:
                forced_final_reason = "stall_recovery"
            add_span("reason", f"turn_{turn}_prose", turn_start, "blocked",
                     in_tok=turn_in, out_tok=turn_out, detail=reason_detail)
            turn_diagnostics.append(_build_turn_entry("prose", []))
            messages.append(response.raw_assistant_message)
            hint = resp_diag.get("validation_error")
            correction = f"Correction needed: {hint} " if hint else ""
            if not forced_final_reason and can_retry_with_tools:
                correction += "Either invoke the appropriate diagnostic/trial tool OR emit"
            else:
                correction += "Emit"
            messages.append({
                "role": "user",
                "text": (
                    f"{correction} a single strict JSON object "
                    f"(no prose/markdown outside JSON) containing ALL required top-level keys: {_FINAL_SCHEMA_KEYS}."
                ),
            })

        def _with_backtrack_notice(report: AgentReport, from_idx: int | None, to_idx: int,
                                   from_score: float | None, to_score: float, reason: str = "") -> AgentReport:
            if reason in ("final_steering_drift", "final_trajectory_drift"):
                why = "respect your refinement request" if reason == "final_steering_drift" else "avoid edit or style drift"
                why_zh = "符合你的微调要求" if reason == "final_steering_drift" else "避免过度调整或风格偏移"
                en = f"Selected Trial #{to_idx} ({to_score:.1f}/100) to {why}."
                zh = f"为{why_zh}，已选用第 {to_idx} 次试调（{to_score:.1f}/100）。"
            elif from_idx is not None and from_score is not None:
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

        def _actions_within_scope(actions: tuple) -> bool:
            if cand_ref_evs is None or len(actions) != 1:
                return False
            s_id, r_base, r_anchor, l_ev = cand_ref_evs
            return bool(
                candidate_style_drift(s_id, r_base, r_anchor, values_after_action(l_ev, actions[0]))["within_scope"]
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
                    if c.can_apply and c.actions and _actions_within_scope(c.actions)
                ]
                if in_scope:
                    return max(in_scope, key=candidate_rank_key)
            elif traj_digest is not None or active_style_profile is not None:
                in_guard = [
                    c for c in ctx.trial_ledger.candidates
                    if c.can_apply and c.actions and _candidate_within_trajectory_guard(c)
                ]
                if in_guard:
                    return max(in_guard, key=candidate_rank_key)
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
                clean_aborted = str(sanitize_trace_value(aborted_reason, forbidden_literals=forbidden_lits)).strip()
                if clean_aborted:
                    report = replace(
                        report,
                        notices=(
                            *report.notices,
                            (clean_aborted, localize_budget_reason(clean_aborted, zh=True)),
                        ),
                    )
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
                reason_txt = aborted_reason or "Session budget limit reached."
                raise BudgetExceeded(reason_txt, trace_record=_build_aborted_trace_record(reason_txt))
            if not any(s.node == "abort" for s in spans):
                add_span(
                    "abort",
                    "invalid_response",
                    time.monotonic(),
                    "error",
                    detail={"reason": aborted_reason or "No valid structured feedback was produced."},
                )
            err = ApiError("invalid_response")
            err.trace_record = _build_aborted_trace_record(aborted_reason or str(err))
            raise err

        # Ensure final feedback carries a verified AgentReport matching its exact actions,
        # and automatically backtrack when a final recommendation regresses relative to a verified trial.
        fin_start = time.monotonic()
        extra_rendered: list[TrialCandidate] = []
        # Equal adjustments can be evaluated against different checks. Carry
        # the exact trial through to diagnostics and the candidate switcher.
        final_cand_match = best_cand if synthesized_fallback else None
        if final_feedback.agent_plan is not None:
            plan = final_feedback.agent_plan
            policy_msg = action_policy(plan, final_feedback.actions, request.goal, getattr(request, "question", ""),
                                       baseline=live_ev)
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
                        final_cand_match = best_cand
                        recovered_plan = best_cand.plan if best_cand is not None else ctx.best_trial[1]
                        final_feedback = replace(final_feedback, actions=best_actions, agent_plan=recovered_plan,
                                                 agent_report=best_report)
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
                        final_cand_match = matched_cand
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
                        try:
                            matched_report, matched_delta = evaluate_trial_candidate(
                                request, plan, final_feedback.actions, render_trial,
                                cancel=cancel, allow_detail=ctx.inspected_100pct, allow_ca=ctx.inspected_corner_100pct,
                            )
                        except CancelledError:
                            raise ApiError("cancelled") from None
                        ensure_active()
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
                            final_cand_match = extra_rendered[-1]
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
                        reason = "final_blocked" if final_failed else ("final_score_regressed" if score_regressed else "")
                        if cand_ref_evs is not None and not final_failed:
                            cur_ok = _actions_within_scope(final_feedback.actions)
                            best_ok = _actions_within_scope(best_cand.actions)
                            if cur_ok and not best_ok:
                                reason = ""
                            elif not cur_ok and best_ok and not reason:
                                reason = "final_steering_drift"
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
                                reason = ""
                            elif not cur_guard_ok and best_guard_ok and not reason:
                                reason = "final_trajectory_drift"
                        if reason:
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
                                "reason": reason,
                            }
                            backtracked_report = _with_backtrack_notice(
                                best_cand.report,
                                from_idx,
                                best_cand.trial_index,
                                from_score,
                                best_cand.score.total,
                                reason,
                            )
                            active_report_override = (best_cand.trial_index, backtracked_report)
                            final_cand_match = best_cand
                            final_feedback = replace(
                                final_feedback,
                                actions=best_cand.actions,
                                agent_plan=best_cand.plan,
                                agent_report=backtracked_report,
                            )
                            add_span("reflect", "backtrack_to_best", fin_start, "ok", detail=backtracked_info)

            plan = final_feedback.agent_plan
            if (
                not final_feedback.action_notice
                and plan.decision == "recommend"
                and not action_policy(plan, final_feedback.actions, request.goal, getattr(request, "question", ""),
                                      baseline=live_ev)
            ):
                all_rendered = list(ctx.trial_ledger.rendered_candidates()) + extra_rendered
                if active_report_override is not None:
                    ov_idx, ov_rep = active_report_override
                    all_rendered = [
                        replace(c, report=ov_rep) if c.trial_index == ov_idx else c
                        for c in all_rendered
                    ]
                while len(all_rendered) > MAX_TRIAL_CANDIDATES:
                    protected_ids = {best_cand.trial_index} if best_cand is not None else set()
                    evict_idx = select_diversity_eviction_index(
                        all_rendered,
                        protected_trial_indices=protected_ids,
                        protected_report_ids={id(final_feedback.agent_report)},
                    )
                    if evict_idx is None:
                        all_rendered = all_rendered[-MAX_TRIAL_CANDIDATES:]
                        break
                    all_rendered.pop(evict_idx)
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
        if rep is not None and rep.trial_preview is not None:
            if rep.can_apply:
                score_txt = f" (score {rep.score.total:.1f}/100)" if rep.score is not None else ""
                measured = any(check.verdict == "observed" for check in rep.checks)
                summary = "Trial render passed objective verification checks" if measured else "Trial rendered for visual review"
                verified_items.append(f"{summary}{score_txt}.")
                if any(check.verdict == "visual" for check in rep.checks):
                    unverified_items.append("Visual expectations still require your review.")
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

        final_policy_blocked = bool(final_feedback.action_notice) or (
            final_feedback.agent_plan is not None and final_feedback.agent_plan.decision != "recommend"
        )
        unblocked_cand_match = None if final_policy_blocked else final_cand_match

        grounding_diags = grounding.finalize_diagnostics(
            final_cand_match=final_cand_match,
            unblocked_cand_match=unblocked_cand_match,
            final_actions=tuple(final_feedback.actions),
            final_policy_blocked=final_policy_blocked,
            live_ev=live_ev,
            goal=request.goal,
            question=getattr(request, "question", ""),
            values_after_actions_fn=_values_after_actions,
        )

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
        if isinstance(render_trial, PerRunRenderCache) and (render_trial.hits or render_trial.misses):
            finalize_detail.update(render_trial.finalize_detail())
        populate_grounding_finalize_detail(finalize_detail, grounding_diags)
        ensure_active()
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
            "action_conflicts_blocked": action_conflicts_blocked,
            "action_conflict_kinds": sorted(action_conflict_kinds),
            "partial_reedit_drops": partial_reedit_drops,
            "reedit_convergences": reedit_convergences,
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
            **grounding_diags,
            forbidden_literals=forbidden_trace_literals(state, request),
        )
