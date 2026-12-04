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

from .agent_memory import measure_conversation_budget
from .agent_tools import ToolCall, ToolContext, ToolRegistry, ToolResult, build_default_tool_registry
from .api_coach import (
    _FINAL_SCHEMA_KEYS,
    AGENT_INSTRUCTIONS,
    RETOUCH_AGENT_INSTRUCTIONS,
    ApiCoach,
    ApiError,
    TransportProgress,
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
    evaluate_trial_candidate,
    score_trial_candidate,
)
from .state import EditState, EditValues
from .telemetry import forbidden_trace_literals, sanitize_trace_value


@dataclass(frozen=True)
class RunBudget:
    max_llm_turns: int = 3
    max_tool_calls: int = 8
    max_trial_renders: int = 3
    max_wall_seconds: float = 120.0
    max_run_usd: Decimal | None = None
    retouch_mode: str = "coach"

    def __post_init__(self):
        if type(self.max_llm_turns) is not int or not 1 <= self.max_llm_turns <= 16:
            raise ValueError("max_llm_turns must be between 1 and 16.")
        if type(self.max_tool_calls) is not int or not 0 <= self.max_tool_calls <= 48:
            raise ValueError("max_tool_calls must be between 0 and 48.")
        if type(self.max_trial_renders) is not int or not 0 <= self.max_trial_renders <= 10:
            raise ValueError("max_trial_renders must be between 0 and 10.")
        if self.max_wall_seconds <= 0 or self.max_wall_seconds > 3600:
            raise ValueError("max_wall_seconds must be in (0, 3600].")
        if self.retouch_mode not in ("coach", "full_retouch"):
            raise ValueError("retouch_mode must be 'coach' or 'full_retouch'.")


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
    forbidden_literals: tuple[str, ...] = field(default=(), repr=False, compare=False)

    def to_record(self, request: CoachRequest | None = None) -> dict[str, Any]:
        """Export a sanitized, path-free, credential-free replay record."""
        per_turn = [dict(item) for item in self.turn_diagnostics]
        comp_entries = [t.get("compaction") for t in per_turn if isinstance(t.get("compaction"), dict)]
        compaction_summary = {
            "turns_compacted": sum(1 for c in comp_entries if c.get("applied")),
            "total_tokens_saved": sum(int(c.get("tokens_saved") or 0) for c in comp_entries),
            "total_images_evicted": sum(int(c.get("images_evicted") or 0) for c in comp_entries),
            "max_images_before_compaction": max((int(c.get("before_images") or 0) for c in comp_entries), default=0),
            "max_images_after_compaction": max((int(c.get("after_images") or 0) for c in comp_entries), default=0),
            "max_est_tokens_after_compaction": max((int(c.get("after_est_tokens") or 0) for c in comp_entries), default=0),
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
            ollama_summary = {
                "max_num_ctx": max((int(o.get("num_ctx") or 0) for o in ol_entries), default=0),
                "turns_with_tool_calls": sum(1 for t in per_turn if (t.get("tool_calls") or ())),
                "total_tool_calls": len(tool_rows),
                "blocked_tool_calls": sum(1 for tc in tool_rows if not tc.get("ok")),
                "prose_turns": sum(1 for t in per_turn if t.get("status") == "prose"),
                "thinking_turns": sum(1 for o in ol_entries if o.get("thinking_present")),
                "aborted_turns": sum(1 for t in per_turn if t.get("status") == "aborted"),
                "total_eval_ms": round(sum(float(o.get("eval_duration_ms") or 0.0) for o in ol_entries), 2),
                "total_load_ms": round(sum(float(o.get("load_duration_ms") or 0.0) for o in ol_entries), 2),
                "total_prompt_eval_ms": round(sum(float(o.get("prompt_eval_duration_ms") or 0.0) for o in ol_entries), 2),
            }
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
                "ollama_summary": ollama_summary,
                "trial_ledger": [dict(item) for item in self.trial_ledger],
                "backtracked_trial": dict(self.backtracked_trial) if self.backtracked_trial else None,
                "fault_recovery": dict(self.fault_recovery) if self.fault_recovery else None,
                "candidate_refinement": dict(self.candidate_refinement) if self.candidate_refinement else None,
            },
        }
        lits = self.forbidden_literals or forbidden_trace_literals(None, request)
        return sanitize_trace_value(record, forbidden_literals=lits)


def replay_run_record(record: dict[str, Any]) -> dict[str, Any]:
    """Deterministically validate and summarize an exported AgentRunResult record offline."""
    if not isinstance(record, dict) or record.get("schema_version") != 1:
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
    ollama_summary = None
    trial_ledger: list[dict[str, Any]] | None = None
    backtracked_trial: dict[str, Any] | None = None
    fault_recovery: dict[str, Any] | None = None
    candidate_refinement: dict[str, Any] | None = None
    if "diagnostics" in record:
        diag = record["diagnostics"]
        if not isinstance(diag, dict):
            raise ValueError("Invalid diagnostics in trace record.")
        per_turn = diag.get("per_turn", [])
        if not isinstance(per_turn, list) or any(
            not isinstance(t, dict) or type(t.get("turn")) is not int or t["turn"] < 1
            for t in per_turn
        ):
            raise ValueError("Invalid per-turn diagnostics in trace record.")
        if isinstance(diag.get("compaction_summary"), dict):
            compaction_summary = diag["compaction_summary"]
        if isinstance(diag.get("ollama_summary"), dict):
            ollama_summary = diag["ollama_summary"]
        if "trial_ledger" in diag:
            raw_ledger = diag["trial_ledger"]
            if not isinstance(raw_ledger, list) or any(not isinstance(it, dict) for it in raw_ledger):
                raise ValueError("Invalid trial_ledger in trace record.")
            trial_ledger = raw_ledger
        if isinstance(diag.get("backtracked_trial"), dict):
            backtracked_trial = diag["backtracked_trial"]
        if "fault_recovery" in diag and diag["fault_recovery"] is not None:
            raw_fr = diag["fault_recovery"]
            if not isinstance(raw_fr, dict):
                raise ValueError("Invalid fault_recovery in trace record.")
            fault_recovery = raw_fr
        if "candidate_refinement" in diag and diag["candidate_refinement"] is not None:
            raw_cr = diag["candidate_refinement"]
            if not isinstance(raw_cr, dict) or raw_cr.get("steer_id") not in CANDIDATE_STEER_ORDER:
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
                    if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
                        raise ValueError(f"Invalid candidate_refinement.{lkey} in trace record.")
            candidate_refinement = raw_cr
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
        "ollama_summary": ollama_summary,
        "trial_ledger": trial_ledger,
        "backtracked_trial": backtracked_trial,
        "fault_recovery": fault_recovery,
        "candidate_refinement": candidate_refinement,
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
        compactor: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.adapter = adapter
        self.registry = registry if registry is not None else build_default_tool_registry()
        self.run_budget = run_budget
        self.session_budget = session_budget
        self.playbook = playbook
        self.style_memory_snippet = style_memory_snippet.strip()
        self.working_memory_snippet = working_memory_snippet.strip()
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
        obs_detail: dict[str, Any] = {
            "include_before": include_before,
            "tools": len(self.registry.specs()),
            "is_follow_up": bool(request.follow_up),
            "has_selected_region": getattr(request, "roi", None) is not None,
            "has_candidate_refinement": cand_ref is not None,
            "user_presets_count": len(ctx.user_presets),
            "snapshots_count": len(ctx.snapshots),
        }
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
            retries_used = 0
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
                        call_messages = self.compactor(messages) if self.compactor is not None else messages
                        post_budget = measure_conversation_budget(call_messages)
                        compaction_info = {
                            "compactor_enabled": self.compactor is not None,
                            "applied": bool(
                                self.compactor is not None
                                and (
                                    pre_budget["images"] > post_budget["images"]
                                    or pre_budget["est_tokens"] > post_budget["est_tokens"]
                                )
                            ),
                            "before_est_tokens": pre_budget["est_tokens"],
                            "after_est_tokens": post_budget["est_tokens"],
                            "tokens_saved": max(0, pre_budget["est_tokens"] - post_budget["est_tokens"]),
                            "before_images": pre_budget["images"],
                            "after_images": post_budget["images"],
                            "images_evicted": max(0, pre_budget["images"] - post_budget["images"]),
                        }
                        sys_prompt = (
                            RETOUCH_AGENT_INSTRUCTIONS
                            if self.run_budget.retouch_mode == "full_retouch"
                            else AGENT_INSTRUCTIONS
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
                }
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
            reason_detail: dict[str, Any] = {}
            if protocol:
                reason_detail["protocol"] = protocol
            if compaction_info["compactor_enabled"]:
                reason_detail["compaction"] = {
                    "applied": compaction_info["applied"],
                    "tokens_saved": compaction_info["tokens_saved"],
                    "images_evicted": compaction_info["images_evicted"],
                    "after_images": compaction_info["after_images"],
                }
            if isinstance(resp_diag.get("ollama"), dict):
                reason_detail["ollama"] = dict(resp_diag["ollama"])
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
                }
                if type(resp_diag.get("payload_bytes")) is int:
                    entry["payload_bytes"] = resp_diag["payload_bytes"]
                if isinstance(resp_diag.get("ollama"), dict):
                    entry["ollama"] = dict(resp_diag["ollama"])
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
                if (
                    stalled_turns >= 2
                    or (repeated_tool_calls_blocked >= 2 and ctx.trial_ledger.best() is not None)
                ) and not forced_final_reason:
                    forced_final_reason = "stall_recovery"
                turn_diagnostics.append(_build_turn_entry("tool_calls", turn_tool_rows))
                messages.append({"role": "tool_results", "results": tool_results})
                continue

            if response.final_feedback is not None:
                add_span("reason", f"turn_{turn}_final", turn_start, "ok",
                         in_tok=turn_in, out_tok=turn_out, detail=reason_detail)
                turn_diagnostics.append(_build_turn_entry("final", []))
                final_feedback = response.final_feedback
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

        def _select_best_candidate() -> TrialCandidate | None:
            if cand_ref_evs is not None:
                in_scope = [
                    c for c in ctx.trial_ledger.candidates
                    if c.can_apply and c.actions and _candidate_within_scope(c)
                ]
                if in_scope:
                    return max(in_scope, key=lambda c: (float(c.score.total), int(c.trial_index)))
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
                            steer_id, ref_base, ref_anchor, live_ev = cand_ref_evs
                            cur_act = final_feedback.actions[0] if len(final_feedback.actions) == 1 else None
                            best_act = best_cand.actions[0] if len(best_cand.actions) == 1 else None
                            cur_ok = candidate_style_drift(
                                steer_id, ref_base, ref_anchor, values_after_action(live_ev, cur_act)
                            )["within_scope"]
                            best_ok = candidate_style_drift(
                                steer_id, ref_base, ref_anchor, values_after_action(live_ev, best_act)
                            )["within_scope"]
                            if cur_ok and not best_ok:
                                allow_backtrack = False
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

        finalize_detail: dict[str, Any] = {
            "can_apply": bool(final_feedback.agent_report and final_feedback.agent_report.can_apply),
            "trial_candidates": len(final_feedback.trial_candidates),
            "backtracked": backtracked_info is not None,
        }
        if cand_ref_diag is not None:
            finalize_detail["candidate_steer_id"] = cand_ref_diag["steer_id"]
            finalize_detail["candidate_refinement_within_scope"] = cand_ref_diag["within_scope"]
        add_span("finalize", "ready_for_user", fin_start, "ok", detail=finalize_detail)
        final_feedback = replace(
            final_feedback,
            agent_trace=tuple(spans),
            inspected_crops=tuple(ctx.inspected_crops),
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
            forbidden_literals=forbidden_trace_literals(state, request),
        )
