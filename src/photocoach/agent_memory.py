"""Bounded Context Engineering: working memory, compaction, opt-in style memory, and Playbook RAG."""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence
import weakref

from .agent_tools import ToolResult
from .imaging import BASE_RENDERINGS
from .ollama_client import (
    DEFAULT_NUM_CTX as _OLLAMA_DEFAULT_NUM_CTX,
    MAX_NUM_CTX as _OLLAMA_MAX_NUM_CTX,
    OLLAMA_BASE_IMAGE_TOKENS,
    OLLAMA_MAX_IMAGE_TOKENS,
    _NUM_CTX_STEPS as _OLLAMA_NUM_CTX_STEPS,
    _OLLAMA_OVERHEAD_TOKENS,
    _decode_png_b64_size,
    _ollama_text_tokens,
)
from .state import EditState, EditValues, HistoryEntry


MAX_TRAJECTORY_DIGEST_BYTES = 4096
DEFAULT_PROTOCOL_CONTEXT_LIMITS: dict[str, int] = {
    "ollama": _OLLAMA_DEFAULT_NUM_CTX,
    "gemini": 1_048_576,
    "responses": 128_000,
    "chat_completions": 128_000,
    "generic": 32_768,
}
_CJK_TOKEN_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
_TRAJECTORY_RISK_LEVELS = ("low", "moderate", "high")
# (axis_name, neutral, step_eps, escalation_abs, extreme_abs)
_TRAJECTORY_AXES: tuple[tuple[str, float, float, float, float], ...] = (
    ("exposure_ev", 0.0, 0.10, 1.20, 2.00),
    ("contrast", 0.0, 0.05, 0.40, 0.65),
    ("saturation", 1.0, 0.05, 0.35, 0.55),
    ("vibrance", 0.0, 0.06, 0.45, 0.70),
    ("highlights", 0.0, 0.06, 0.55, 0.80),
    ("shadows", 0.0, 0.06, 0.55, 0.80),
    ("whites", 0.0, 0.05, 0.40, 0.65),
    ("blacks", 0.0, 0.05, 0.40, 0.65),
    ("detail.sharpening", 0.0, 5.0, 55.0, 75.0),
    ("detail.luminance_nr", 0.0, 5.0, 45.0, 70.0),
    ("color_grading.max_saturation", 0.0, 0.05, 0.45, 0.70),
)
_TRAJECTORY_AXIS_MAP: dict[str, tuple[float, float, float, float]] = {
    row[0]: row[1:] for row in _TRAJECTORY_AXES
}
TRAJECTORY_AXIS_NAMES: frozenset[str] = frozenset(_TRAJECTORY_AXIS_MAP)
# (axis_name, neutral, drift_tol, low_bound, high_bound)
_STYLE_PROFILE_AXES: tuple[tuple[str, float, float, float, float], ...] = (
    ("exposure_ev", 0.0, 0.85, -5.0, 5.0),
    ("contrast", 0.0, 0.30, -1.0, 1.0),
    ("saturation", 1.0, 0.25, 0.0, 2.0),
    ("vibrance", 0.0, 0.30, -1.0, 1.0),
    ("highlights", 0.0, 0.35, -1.0, 1.0),
    ("shadows", 0.0, 0.35, -1.0, 1.0),
    ("whites", 0.0, 0.30, -1.0, 1.0),
    ("blacks", 0.0, 0.30, -1.0, 1.0),
    ("color_grading.max_saturation", 0.0, 0.25, 0.0, 1.0),
    ("detail.sharpening", 0.0, 30.0, 0.0, 100.0),
)
_STYLE_PROFILE_AXIS_MAP: dict[str, tuple[float, float, float, float]] = {
    row[0]: row[1:] for row in _STYLE_PROFILE_AXES
}
STYLE_PROFILE_AXIS_NAMES: frozenset[str] = frozenset(_STYLE_PROFILE_AXIS_MAP)
SCENE_STYLE_TAGS: tuple[str, ...] = (
    "low_light",
    "high_contrast",
    "high_key",
    "warm_golden",
    "cool_twilight",
    "balanced",
)
_SCENE_TAG_LABELS: dict[str, str] = {
    "low_light": "low light",
    "high_contrast": "high contrast",
    "high_key": "high key",
    "warm_golden": "warm golden",
    "cool_twilight": "cool twilight",
    "balanced": "balanced",
}
MAX_SCENE_PREFERENCES = 6
_FORBIDDEN_DIGEST_KEYS = frozenset({"photo_id", "session_id", "source_path", "api_key", "path", "goal", "question"})
_UNSAFE_DIGEST_TEXT_TOKENS = (
    ":\\", ":/", "/users/", "/home/", "/var/", "/tmp/", "\\\\",
    ".arw", ".nef", ".dng", ".cr2", ".cr3", ".raf", ".orf", ".rw2", ".photocoach",
    "sk-proj", "sk-ant", "aiza", "bearer ", "authorization",
)
_TRAJECTORY_DIGEST_TOP_KEYS = frozenset({
    "version",
    "kind",
    "snapshots_analyzed",
    "turns_recorded",
    "risk_level",
    "escalated_parameters",
    "reversing_parameters",
    "overcooking_risks",
    "compound_overcooking",
    "undo_count",
    "redo_count",
    "reset_count",
    "mask_count",
    "warnings",
    "axes",
})
_TRAJECTORY_AXIS_ENTRY_KEYS = frozenset({
    "start",
    "current",
    "net_delta",
    "from_neutral",
    "cumulative_travel",
    "reversal_count",
    "same_dir_steps",
    "last_step_sign",
    "status",
})


def _clean_summary_text(text: Any, limit: int) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or "")).strip()
    cleaned = " ".join(cleaned.split())
    return cleaned[:limit]


def summarize_parameter_deltas(before_params: dict[str, Any], current_params: dict[str, Any]) -> list[dict[str, Any]]:
    """Return bounded, path-free parameter deltas between two validated EditValues dicts."""
    before_ev = EditValues.from_dict(before_params)
    current_ev = EditValues.from_dict(current_params)
    if before_ev == current_ev:
        return []
    b_dict = before_ev.to_dict()
    c_dict = current_ev.to_dict()
    deltas: list[dict[str, Any]] = []

    for name in ("exposure_ev", "contrast", "saturation", "highlights", "shadows", "whites", "blacks", "vibrance"):
        b_val = getattr(before_ev, name)
        c_val = getattr(current_ev, name)
        if b_val != c_val:
            deltas.append({
                "parameter": name,
                "before": round(float(b_val), 4),
                "after": round(float(c_val), 4),
                "delta": round(float(c_val - b_val), 4),
            })

    if before_ev.base_rendering != current_ev.base_rendering:
        deltas.append({
            "parameter": "base_rendering",
            "before": before_ev.base_rendering,
            "after": current_ev.base_rendering,
        })

    if before_ev.raw_options != current_ev.raw_options:
        deltas.append({
            "parameter": "white_balance",
            "before_mode": before_ev.raw_options.wb_mode,
            "after_mode": current_ev.raw_options.wb_mode,
            "before_gains": [round(float(g), 4) for g in before_ev.raw_options.wb_gains],
            "after_gains": [round(float(g), 4) for g in current_ev.raw_options.wb_gains],
        })

    if before_ev.composition != current_ev.composition:
        deltas.append({
            "parameter": "composition",
            "before_crop": [round(float(v), 4) for v in before_ev.composition.crop],
            "after_crop": [round(float(v), 4) for v in current_ev.composition.crop],
            "before_angle": round(float(before_ev.composition.angle), 3),
            "after_angle": round(float(current_ev.composition.angle), 3),
        })

    for field in ("distortion", "vignetting_ev", "ca_red", "ca_blue"):
        b_val = getattr(before_ev.lens_corrections, field)
        c_val = getattr(current_ev.lens_corrections, field)
        if b_val != c_val:
            deltas.append({
                "parameter": f"lens_corrections.{field}",
                "before": round(float(b_val), 4),
                "after": round(float(c_val), 4),
                "delta": round(float(c_val - b_val), 4),
            })

    for field in ("sharpening", "masking", "luminance_nr", "chroma_nr"):
        b_val = getattr(before_ev.detail, field)
        c_val = getattr(current_ev.detail, field)
        if b_val != c_val:
            deltas.append({
                "parameter": f"detail.{field}",
                "before": round(float(b_val), 4),
                "after": round(float(c_val), 4),
                "delta": round(float(c_val - b_val), 4),
            })

    b_cm = b_dict["color_mixer"]
    c_cm = c_dict["color_mixer"]
    for band in b_cm:
        if b_cm[band] != c_cm[band]:
            deltas.append({
                "parameter": f"color_mixer.{band}",
                "before": b_cm[band],
                "after": c_cm[band],
            })

    b_cg = b_dict["color_grading"]
    c_cg = c_dict["color_grading"]
    for zone in ("shadows", "midtones", "highlights"):
        if b_cg[zone] != c_cg[zone]:
            deltas.append({
                "parameter": f"color_grading.{zone}",
                "before": b_cg[zone],
                "after": c_cg[zone],
            })
    for key in ("blend", "balance"):
        if b_cg[key] != c_cg[key]:
            deltas.append({
                "parameter": f"color_grading.{key}",
                "before": round(float(b_cg[key]), 4),
                "after": round(float(c_cg[key]), 4),
                "delta": round(float(c_cg[key] - b_cg[key]), 4),
            })

    if before_ev.rgb_curve != current_ev.rgb_curve:
        deltas.append({
            "parameter": "rgb_curve",
            "before_points": len(before_ev.rgb_curve),
            "after_points": len(current_ev.rgb_curve),
            "before_black_y": round(float(before_ev.rgb_curve[0][1]), 4),
            "after_black_y": round(float(current_ev.rgb_curve[0][1]), 4),
            "before_white_y": round(float(before_ev.rgb_curve[-1][1]), 4),
            "after_white_y": round(float(current_ev.rgb_curve[-1][1]), 4),
        })

    if before_ev.local_gradients != current_ev.local_gradients:
        before_by_id = {g.id: g for g in before_ev.local_gradients}
        after_by_id = {g.id: g for g in current_ev.local_gradients}
        deltas.append({
            "parameter": "local_gradients",
            "before_count": len(before_ev.local_gradients),
            "after_count": len(current_ev.local_gradients),
            "added": [_clean_summary_text(g.name, 40) for gid, g in after_by_id.items() if gid not in before_by_id][:4],
            "removed": [_clean_summary_text(g.name, 40) for gid, g in before_by_id.items() if gid not in after_by_id][:4],
            "changed": [_clean_summary_text(g.name, 40) for gid, g in after_by_id.items()
                        if gid in before_by_id and g != before_by_id[gid]][:4],
        })

    if before_ev.spots != current_ev.spots:
        deltas.append({
            "parameter": "spots",
            "before_count": len(before_ev.spots),
            "after_count": len(current_ev.spots),
            "after_heal": sum(1 for s in current_ev.spots if s.mode == "heal" and s.enabled),
            "after_clone": sum(1 for s in current_ev.spots if s.mode == "clone" and s.enabled),
        })

    if before_ev.goal != current_ev.goal:
        deltas.append({"parameter": "goal", "changed": True})

    return deltas[:16]


@dataclass(frozen=True)
class TurnSummary:
    state_version: int
    question: str
    decision: str
    objective: str
    tools_used: tuple[str, ...] = ()
    action_label: str = ""
    applied: bool = False
    parameters: dict[str, Any] | None = None
    proposed_actions: tuple[str, ...] = ()
    next_step: str = ""
    watch_stop: str = ""
    goal: str = ""


def _subsequent_edit_events(
    events: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    photo_id: str,
    session_id: str,
    since_version: int,
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("photo_id") != photo_id or event.get("session_id") != session_id:
            continue
        ver = event.get("state_version")
        if type(ver) is not int or ver <= since_version:
            continue
        etype = event.get("type")
        if etype in ("parameter", "undo", "redo", "reset", "snapshot_restore"):
            if event.get("phase") != "update":
                matched.append(event)
        elif etype == "gesture":
            if event.get("phase") == "end" and event.get("history_entry") is not None:
                matched.append(event)
    return matched


class SessionWorkingMemory:
    """In-memory ring buffer scoped to one (photo_id, session_id)."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max(1, int(max_turns))
        self._binding: tuple[str, str] | None = None
        self._entries: list[TurnSummary] = []

    def is_bound_to(self, photo_id: str, session_id: str) -> bool:
        return self._binding == (photo_id, session_id)

    def bind(self, photo_id: str, session_id: str) -> None:
        key = (photo_id, session_id)
        if self._binding != key:
            self._binding = key
            self._entries.clear()

    def clear(self) -> None:
        self._binding = None
        self._entries.clear()

    def record(self, photo_id: str, session_id: str, summary: TurnSummary) -> None:
        self.bind(photo_id, session_id)
        params = EditValues.from_dict(summary.parameters).to_dict() if summary.parameters is not None else None
        cleaned = TurnSummary(
            state_version=max(0, int(summary.state_version)),
            question=_clean_summary_text(summary.question, 400),
            decision=_clean_summary_text(summary.decision, 400),
            objective=_clean_summary_text(summary.objective, 400),
            tools_used=tuple(_clean_summary_text(t, 80) for t in summary.tools_used[:8] if _clean_summary_text(t, 80)),
            action_label=_clean_summary_text(summary.action_label, 200),
            applied=bool(summary.applied),
            parameters=params,
            proposed_actions=tuple(
                _clean_summary_text(a, 200) for a in summary.proposed_actions[:6] if _clean_summary_text(a, 200)
            ),
            next_step=_clean_summary_text(summary.next_step, 400),
            watch_stop=_clean_summary_text(summary.watch_stop, 400),
            goal=_clean_summary_text(summary.goal, 400),
        )
        self._entries.append(cleaned)
        if len(self._entries) > self.max_turns:
            self._entries = self._entries[-self.max_turns :]

    def mark_last_applied(self, action_label: str = "", *,
                          photo_id: str | None = None, session_id: str | None = None) -> None:
        if (photo_id is not None or session_id is not None) and self._binding != (photo_id, session_id):
            return
        if not self._entries:
            return
        last = self._entries[-1]
        cleaned_label = _clean_summary_text(action_label, 200) if action_label else ""
        self._entries[-1] = replace(
            last,
            applied=True,
            action_label=cleaned_label or last.action_label,
        )

    def entries(self) -> tuple[TurnSummary, ...]:
        return tuple(self._entries)

    def last_advice_for(self, photo_id: str, session_id: str) -> TurnSummary | None:
        if self._binding != (photo_id, session_id) or not self._entries:
            return None
        return self._entries[-1]

    def last_advice_summary(self, photo_id: str | None = None, session_id: str | None = None) -> dict[str, Any] | None:
        if (photo_id is not None or session_id is not None) and self._binding != (photo_id, session_id):
            return None
        if not self._entries:
            return None
        last = self._entries[-1]
        proposed = list(last.proposed_actions[:6]) if last.proposed_actions else (
            [last.action_label] if last.action_label else []
        )
        return {
            "state_version": last.state_version,
            "question": last.question,
            "decision": last.decision,
            "objective": last.objective,
            "next_step": last.next_step,
            "watch_stop": last.watch_stop,
            "proposed_actions": proposed[:6],
            "applied": bool(last.applied),
            "tools_used": list(last.tools_used[:8]),
            "has_parameters_snapshot": last.parameters is not None,
        }

    def has_subsequent_edits(
        self,
        photo_id: str,
        session_id: str,
        current_state_version: int,
        events: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        *,
        current_values: EditValues | None = None,
    ) -> bool:
        last = self.last_advice_for(photo_id, session_id)
        if last is None:
            return False
        if _subsequent_edit_events(events or (), photo_id, session_id, last.state_version):
            return True
        if current_values is not None and last.parameters is not None:
            try:
                if EditValues.from_dict(last.parameters).to_dict() != current_values.to_dict():
                    return True
            except (TypeError, ValueError):
                pass
        if not events and last.parameters is None and current_state_version > last.state_version:
            return True
        return False

    def follow_up_context(
        self,
        events: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        current_state: EditState,
    ) -> dict[str, Any] | None:
        last = self.last_advice_for(current_state.photo_id, current_state.session_id)
        if last is None:
            return None
        prior_summary = self.last_advice_summary(current_state.photo_id, current_state.session_id)
        assert prior_summary is not None
        sub_events = _subsequent_edit_events(
            events or (), current_state.photo_id, current_state.session_id, last.state_version
        )
        subsequent_actions = [
            {
                "sequence": int(event["sequence"]),
                "state_version": int(event["state_version"]),
                "type": str(event["type"]),
                "parameter": _clean_summary_text(str(event.get("parameter") or "all"), 80),
            }
            for event in sub_events[-12:]
        ]
        undo_count = sum(1 for event in sub_events if event.get("type") == "undo")
        redo_count = sum(1 for event in sub_events if event.get("type") == "redo")
        reset_count = sum(1 for event in sub_events if event.get("type") == "reset")
        curr_dict = current_state.values.to_dict()
        deltas = summarize_parameter_deltas(last.parameters, curr_dict) if last.parameters is not None else []
        changed_since = bool(deltas) if last.parameters is not None else bool(sub_events)
        reverted = bool(last.parameters is not None and not deltas and bool(sub_events))
        payload = {
            "version": 1,
            "kind": "follow_up_review",
            "prior_advice": prior_summary,
            "current_state_version": int(current_state.revision),
            "revisions_elapsed": max(0, int(current_state.revision) - last.state_version),
            "subsequent_actions": subsequent_actions,
            "undo_count": undo_count,
            "redo_count": redo_count,
            "reset_count": reset_count,
            "parameter_deltas": deltas,
            "parameters_changed_since_advice": changed_since,
            "reverted_to_prior_parameters": reverted,
        }
        from .coach import validate_follow_up_context
        return validate_follow_up_context(payload, state_version=current_state.revision)

    def prompt_snippet(self, max_chars: int = 800) -> str:
        if not self._entries:
            return ""
        lines = []
        for item in self._entries:
            status = f"applied ({item.action_label})" if item.applied else (
                f"suggested ({item.action_label})" if item.action_label else "no edit"
            )
            tools = ", ".join(item.tools_used) if item.tools_used else "none"
            q = f"Q='{item.question[:80]}'" if item.question else "Q=review"
            lines.append(f"- v{item.state_version} {q} -> {item.decision}: {item.objective[:100]} [tools: {tools}; {status}]")
        joined = "\n".join(lines)
        return joined[:max_chars]

    def trajectory_digest(
        self,
        current_parameters: EditValues | dict[str, Any] | None = None,
        *,
        events: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        photo_id: str | None = None,
        session_id: str | None = None,
        max_warnings: int = 6,
    ) -> dict[str, Any]:
        """Compute a bounded, path-free edit-trajectory digest scoped strictly to (photo_id, session_id)."""
        scope_matched = (
            (photo_id is None and session_id is None)
            or self._binding == (photo_id, session_id)
        )
        target_photo = photo_id if photo_id is not None else (self._binding[0] if self._binding else None)
        target_session = session_id if session_id is not None else (self._binding[1] if self._binding else None)

        matched_events: list[dict[str, Any]] = []
        for event in (events or ()):
            if not isinstance(event, dict):
                continue
            if target_photo is not None and event.get("photo_id") != target_photo:
                continue
            if target_session is not None and event.get("session_id") != target_session:
                continue
            etype = event.get("type")
            phase = event.get("phase")
            if etype in ("parameter", "undo", "redo", "reset", "snapshot_restore"):
                if phase != "update":
                    matched_events.append(event)
            elif etype == "gesture" and phase == "end" and event.get("history_entry") is not None:
                matched_events.append(event)

        timeline: list[tuple[int, int, dict[str, Any]]] = []
        order = 0
        if matched_events:
            first_ev = matched_events[0]
            first_before = first_ev.get("edit_before")
            # A gesture end is a no-op in project replay. Its Undo entry spans
            # all updates and survives even if the begin marker was trimmed.
            entry = first_ev.get("history_entry")
            if first_ev["type"] == "gesture" and isinstance(entry, dict) and isinstance(entry.get("before"), dict):
                first_before = entry["before"]
            if isinstance(first_before, dict):
                sv_before = first_ev.get("state_version_before")
                sv_num = sv_before if type(sv_before) is int and sv_before >= 0 else 0
                timeline.append((sv_num, order, first_before))
                order += 1
            for ev in matched_events:
                after_dict = ev.get("edit_after")
                sv = ev.get("state_version")
                if isinstance(after_dict, dict):
                    timeline.append((sv if type(sv) is int and sv >= 0 else 0, order, after_dict))
                    order += 1
        if scope_matched:
            for entry in self._entries:
                if entry.parameters is not None:
                    timeline.append((int(entry.state_version), order, entry.parameters))
                    order += 1

        if matched_events and scope_matched:
            timeline.sort(key=lambda item: (item[0], item[1]))
        snapshots = [item[2] for item in timeline[-24:]]
        digest = summarize_edit_trajectory(
            snapshots,
            current_parameters=current_parameters,
            events=matched_events,
            max_warnings=max_warnings,
        )
        digest["turns_recorded"] = len(self._entries) if scope_matched else 0
        return validate_trajectory_digest(digest) or digest

    def trajectory_prompt_snippet(
        self,
        current_parameters: EditValues | dict[str, Any] | None = None,
        *,
        events: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        photo_id: str | None = None,
        session_id: str | None = None,
        max_chars: int = 450,
    ) -> str:
        digest = self.trajectory_digest(
            current_parameters,
            events=events,
            photo_id=photo_id,
            session_id=session_id,
        )
        if digest["risk_level"] == "low" and not digest["warnings"] and not digest["escalated_parameters"]:
            return ""
        parts = [f"Trajectory risk={digest['risk_level']} (snapshots={digest['snapshots_analyzed']}"]
        if digest["undo_count"]:
            parts[0] += f", undos={digest['undo_count']}"
        parts[0] += ")."
        if digest["overcooking_risks"]:
            parts.append("Overcooking risk: " + ", ".join(digest["overcooking_risks"]) + ".")
        if digest["reversing_parameters"]:
            parts.append("Whipsaw reversals: " + ", ".join(digest["reversing_parameters"]) + ".")
        if digest["escalated_parameters"]:
            parts.append("Escalated: " + ", ".join(digest["escalated_parameters"]) + ".")
        if digest["warnings"]:
            parts.append(" ".join(digest["warnings"][:2]))
        return " ".join(parts)[:max_chars]


def _coerce_edit_values(raw: EditValues | dict[str, Any] | None) -> EditValues | None:
    if raw is None:
        return None
    if isinstance(raw, EditValues):
        return raw
    if isinstance(raw, dict):
        try:
            return EditValues.from_dict(raw)
        except (TypeError, ValueError):
            return None
    return None


def _extract_trajectory_scalars(ev: EditValues) -> dict[str, float]:
    cg = ev.color_grading
    cg_max = max(float(cg.shadows.saturation), float(cg.midtones.saturation), float(cg.highlights.saturation))
    return {
        "exposure_ev": float(ev.exposure_ev),
        "contrast": float(ev.contrast),
        "saturation": float(ev.saturation),
        "vibrance": float(ev.vibrance),
        "highlights": float(ev.highlights),
        "shadows": float(ev.shadows),
        "whites": float(ev.whites),
        "blacks": float(ev.blacks),
        "detail.sharpening": float(ev.detail.sharpening),
        "detail.luminance_nr": float(ev.detail.luminance_nr),
        "color_grading.max_saturation": cg_max,
    }


_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;:!?\n—–，。；：！？、]|\b(?:but|however|yet|instead|rather|though|although|while)\b|但是|不过|但|而是|反而|却"
)
_LOCAL_NEGATION_RE = re.compile(
    r"(?:\bnon-|\b(?:not|no|never|without|avoid(?:ing)?|don't|dont|doesn't|doesnt|didn't|didnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|wouldn't|wouldnt|couldn't|couldnt|"
    r"shouldn't|shouldnt|won't|wont|cannot|can't|cant|less|prevent(?:ing)?)\b|"
    r"不要太|别太|不要|别做|别|不能|不可|不想|不用|无需|不必|不是|莫|勿|避免|防止|切忌|切勿|拒绝|并非|没必要|不想要|不喜欢|不需要|不太|不希望)"
)
_TRAILING_NEGATION_RE = re.compile(
    r"^\s*(?:(?:look|style|effect|tone|render(?:ing)?|result|option)\s+)?(?:"
    r"is\s+(?:not|what\s+(?:i|we)\s+(?:want|need)\s+to\s+avoid|unwanted|undesired)|"
    r"are\s+(?:not|unwanted|undesired)|isn't|aren't|"
    r"(?:not|never)\s+(?:desired|wanted|needed|requested)|"
    r"should\s+be\s+avoided|"
    r"就不用(?:了)?|不用(?:了)?|不需要(?:了)?|不想要|不喜欢|没必要|不可取|不需要用|算了"
    r")"
)


def _has_positive_intent(text: str, pattern: str) -> bool:
    for clause in _CLAUSE_SPLIT_RE.split(text):
        for match in re.finditer(pattern, clause):
            prefix = clause[:match.start()][-160:]
            suffix = clause[match.end():][:96]
            if _LOCAL_NEGATION_RE.search(prefix) is None and _TRAILING_NEGATION_RE.match(suffix) is None:
                return True
    return False


def _creative_override_axes(goal: str, question: str, *, include_exposure_recovery: bool = False) -> set[str]:
    text = f"{goal or ''}\n{question or ''}".replace("\u2019", "'").replace("\u2018", "'").lower()
    overrides: set[str] = set()
    if _has_positive_intent(
        text,
        r"\b(?:b&w|bw|black\s*(?:and|&)\s*white|monochrome|grayscale|desaturat\w*|vivid|vibrant|bold color|saturated)\b|"
        r"黑白|去色|灰度|单色|浓郁|鲜艳|高饱和",
    ):
        overrides.update({"saturation", "vibrance"})
    if _has_positive_intent(
        text,
        r"\b(?:cinematic|split\s*ton\w*|color\s*grad\w*|teal|neon|vintage|film\s*look)\b|"
        r"电影感|分离色调|色彩分级|青橙|复古|胶片",
    ):
        overrides.update({"color_grading.max_saturation", "saturation", "vibrance"})
    if _has_positive_intent(
        text,
        r"\b(?:high[\s-]*contrast|dramatic|punchy|stark)\b|高反差|强对比|戏剧",
    ):
        overrides.add("contrast")
    if _has_positive_intent(
        text,
        r"\b(?:matte|faded|low[\s-]*key|high[\s-]*key|silhouette|moody)\b|暗调|高调|剪影|雾感|发灰",
    ):
        overrides.update({"blacks", "exposure_ev", "shadows", "contrast"})
    if _has_positive_intent(
        text,
        r"\b(?:ultra[\s-]*sharp|crisp detail|heavy\s*(?:denoise|nr)|smooth skin)\b|极锐|强降噪",
    ):
        overrides.update({"detail.sharpening", "detail.luminance_nr"})
    if include_exposure_recovery and _has_positive_intent(
        text,
        r"\b(?:underexpos\w*|overexpos\w*|too dark|too bright|brighten|darken|recover)\b|欠曝|过曝|太暗|太亮|提亮|压暗",
    ):
        overrides.update({"exposure_ev", "shadows", "highlights"})
    return overrides


def _validate_safe_digest_text(value: Any, limit: int, field_name: str) -> str:
    if not isinstance(value, str) or len(value) > limit or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Invalid trajectory digest text for {field_name}.")
    low = value.lower()
    if any(tok in low for tok in _UNSAFE_DIGEST_TEXT_TOKENS) or re.search(r"(?<![a-z0-9])sk-[a-z0-9_-]{8,}", low):
        raise ValueError(f"Unsafe literal in trajectory digest {field_name}.")
    if re.search(r"\b[0-9a-f]{32,}\b", low):
        raise ValueError(f"Hex hash literal in trajectory digest {field_name}.")
    return value


def _validate_digest_nonneg_int(value: Any, field_name: str, *, upper: int = 100_000) -> int:
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"Invalid integer for trajectory digest {field_name}.")
    return value


def _validate_digest_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid number for trajectory digest {field_name}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Non-finite number for trajectory digest {field_name}.")
    return round(num, 4)


def validate_trajectory_digest(digest: Any) -> dict[str, Any] | None:
    """Strictly validate and deep-copy a bounded, path-free session edit-trajectory digest."""
    if digest is None:
        return None
    if not isinstance(digest, dict) or set(digest) != _TRAJECTORY_DIGEST_TOP_KEYS:
        raise ValueError("Invalid trajectory digest structure.")
    if any(str(k).lower() in _FORBIDDEN_DIGEST_KEYS for k in digest):
        raise ValueError("Forbidden key in trajectory digest.")
    if type(digest["version"]) is not int or digest["version"] != 1:
        raise ValueError("Unsupported trajectory digest version.")
    if digest["kind"] != "edit_trajectory_digest":
        raise ValueError("Unsupported trajectory digest kind.")
    if digest["risk_level"] not in _TRAJECTORY_RISK_LEVELS:
        raise ValueError("Invalid trajectory digest risk_level.")
    if type(digest["compound_overcooking"]) is not bool:
        raise ValueError("Invalid compound_overcooking flag in trajectory digest.")

    snapshots_analyzed = _validate_digest_nonneg_int(digest["snapshots_analyzed"], "snapshots_analyzed")
    turns_recorded = _validate_digest_nonneg_int(digest["turns_recorded"], "turns_recorded")
    undo_count = _validate_digest_nonneg_int(digest["undo_count"], "undo_count")
    redo_count = _validate_digest_nonneg_int(digest["redo_count"], "redo_count")
    reset_count = _validate_digest_nonneg_int(digest["reset_count"], "reset_count")
    mask_count = _validate_digest_nonneg_int(digest["mask_count"], "mask_count", upper=16)

    def _validate_param_list(key: str) -> list[str]:
        raw = digest[key]
        if not isinstance(raw, list) or len(raw) > 16:
            raise ValueError(f"Invalid {key} in trajectory digest.")
        out: list[str] = []
        for item in raw:
            name = _validate_safe_digest_text(item, 64, key)
            if name not in _TRAJECTORY_AXIS_MAP:
                raise ValueError(f"Unknown axis '{name}' in trajectory digest {key}.")
            out.append(name)
        return out

    escalated = _validate_param_list("escalated_parameters")
    reversing = _validate_param_list("reversing_parameters")
    overcooking = _validate_param_list("overcooking_risks")

    raw_warnings = digest["warnings"]
    if not isinstance(raw_warnings, list) or len(raw_warnings) > 12:
        raise ValueError("Invalid warnings in trajectory digest.")
    warnings = [_validate_safe_digest_text(w, 240, "warnings") for w in raw_warnings]

    raw_axes = digest["axes"]
    if not isinstance(raw_axes, dict) or len(raw_axes) > 12:
        raise ValueError("Invalid axes in trajectory digest.")
    axes: dict[str, dict[str, Any]] = {}
    for raw_k, raw_entry in raw_axes.items():
        k = _validate_safe_digest_text(raw_k, 64, "axes.key")
        if k not in _TRAJECTORY_AXIS_MAP:
            raise ValueError(f"Unknown axis '{k}' in trajectory digest axes.")
        if not isinstance(raw_entry, dict) or set(raw_entry) != _TRAJECTORY_AXIS_ENTRY_KEYS:
            raise ValueError(f"Invalid axis entry '{k}' in trajectory digest.")
        status = raw_entry["status"]
        if status not in ("normal", "escalating", "overcooking", "reversing"):
            raise ValueError(f"Invalid axis status '{status}' in trajectory digest.")
        sign = raw_entry["last_step_sign"]
        if type(sign) is not int or sign not in (-1, 0, 1):
            raise ValueError("Invalid last_step_sign in trajectory digest.")
        axes[k] = {
            "start": _validate_digest_float(raw_entry["start"], f"axes.{k}.start"),
            "current": _validate_digest_float(raw_entry["current"], f"axes.{k}.current"),
            "net_delta": _validate_digest_float(raw_entry["net_delta"], f"axes.{k}.net_delta"),
            "from_neutral": _validate_digest_float(raw_entry["from_neutral"], f"axes.{k}.from_neutral"),
            "cumulative_travel": _validate_digest_float(raw_entry["cumulative_travel"], f"axes.{k}.cumulative_travel"),
            "reversal_count": _validate_digest_nonneg_int(raw_entry["reversal_count"], f"axes.{k}.reversal_count"),
            "same_dir_steps": _validate_digest_nonneg_int(raw_entry["same_dir_steps"], f"axes.{k}.same_dir_steps"),
            "last_step_sign": sign,
            "status": status,
        }

    cleaned = {
        "version": 1,
        "kind": "edit_trajectory_digest",
        "snapshots_analyzed": snapshots_analyzed,
        "turns_recorded": turns_recorded,
        "risk_level": digest["risk_level"],
        "escalated_parameters": escalated,
        "reversing_parameters": reversing,
        "overcooking_risks": overcooking,
        "compound_overcooking": digest["compound_overcooking"],
        "undo_count": undo_count,
        "redo_count": redo_count,
        "reset_count": reset_count,
        "mask_count": mask_count,
        "warnings": warnings,
        "axes": axes,
    }
    encoded = json.dumps(cleaned, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_TRAJECTORY_DIGEST_BYTES:
        raise ValueError("Trajectory digest exceeds maximum allowed bytes.")
    return copy.deepcopy(cleaned)


def summarize_edit_trajectory(
    snapshots: list[EditValues | dict[str, Any]] | tuple[EditValues | dict[str, Any], ...],
    *,
    current_parameters: EditValues | dict[str, Any] | None = None,
    events: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    max_warnings: int = 6,
) -> dict[str, Any]:
    """Summarize multi-step edit progression, cumulative escalation, and whipsaw reversals."""
    parsed: list[EditValues] = []
    for raw in (snapshots or ()):
        ev = _coerce_edit_values(raw)
        if ev is not None and (not parsed or parsed[-1] != ev):
            parsed.append(ev)
    cur_ev = _coerce_edit_values(current_parameters)
    if cur_ev is not None and (not parsed or parsed[-1] != cur_ev):
        parsed.append(cur_ev)

    undo_count = sum(1 for e in (events or ()) if isinstance(e, dict) and e.get("type") == "undo" and e.get("phase") != "update")
    redo_count = sum(1 for e in (events or ()) if isinstance(e, dict) and e.get("type") == "redo" and e.get("phase") != "update")
    reset_count = sum(1 for e in (events or ()) if isinstance(e, dict) and e.get("type") == "reset" and e.get("phase") != "update")

    mask_counts = [len(ev.local_gradients) for ev in parsed]
    mask_count = mask_counts[-1] if mask_counts else 0
    scalar_series = [_extract_trajectory_scalars(ev) for ev in parsed]

    escalated: list[str] = []
    reversing: list[str] = []
    overcooking: list[str] = []
    compound_axes: list[str] = []
    axis_entries: list[tuple[float, str, dict[str, Any]]] = []
    warnings: list[str] = []

    if scalar_series:
        for axis, neutral, step_eps, escalation_abs, extreme_abs in _TRAJECTORY_AXES:
            vals = [s[axis] for s in scalar_series]
            start_v = vals[0]
            curr_v = vals[-1]
            from_neutral = curr_v - neutral
            net_delta = curr_v - start_v
            step_pairs: list[tuple[float, float, float]] = []
            for a, b in zip(vals, vals[1:]):
                diff = b - a
                if abs(diff) >= step_eps:
                    step_pairs.append((a, b, diff))
            steps = [item[2] for item in step_pairs]
            cumulative_travel = sum(abs(s) for s in steps)
            reversal_count = sum(1 for d1, d2 in zip(steps, steps[1:]) if d1 * d2 < 0.0)
            last_step_sign = (1 if steps[-1] > 0 else -1) if steps else 0
            away_same_dir_steps = 0
            for a_step, b_step, step in reversed(step_pairs):
                if ((step > 0 and last_step_sign > 0) or (step < 0 and last_step_sign < 0)) and (
                    abs(b_step - neutral) > abs(a_step - neutral) + 1e-9
                ):
                    away_same_dir_steps += 1
                else:
                    break
            same_side_pullback_last = bool(
                step_pairs
                and ((step_pairs[-1][0] - neutral) * (step_pairs[-1][1] - neutral) >= -1e-9)
                and (abs(step_pairs[-1][1] - neutral) < abs(step_pairs[-1][0] - neutral) - 1e-9)
            )

            abs_neutral = abs(from_neutral)
            is_reversing = bool(
                reversal_count >= 2
                or (
                    reversal_count == 1
                    and not same_side_pullback_last
                    and (
                        (len(steps) >= 2 and abs(steps[-1]) > abs(steps[-2]) + step_eps * 0.5)
                        or undo_count >= 2
                    )
                )
            )
            is_overcooking = bool(
                abs_neutral >= extreme_abs
                or (
                    (not same_side_pullback_last)
                    and abs_neutral >= escalation_abs
                    and (away_same_dir_steps >= 2 or cumulative_travel >= escalation_abs * 1.25)
                )
            )
            is_escalating = bool(
                (not is_overcooking)
                and away_same_dir_steps >= 2
                and abs_neutral >= 0.75 * escalation_abs
            )
            if axis in ("exposure_ev", "contrast", "saturation", "vibrance", "highlights", "shadows", "whites", "blacks", "color_grading.max_saturation"):
                if abs_neutral >= 0.75 * escalation_abs and (len(steps) >= 1 or len(vals) == 1):
                    if (not same_side_pullback_last) or abs_neutral >= extreme_abs:
                        compound_axes.append(axis)

            if is_overcooking:
                status = "overcooking"
                overcooking.append(axis)
                if away_same_dir_steps >= 2:
                    escalated.append(axis)
                if is_reversing:
                    reversing.append(axis)
            elif is_reversing:
                status = "reversing"
                reversing.append(axis)
            elif is_escalating:
                status = "escalating"
                escalated.append(axis)
            else:
                status = "normal"

            if status != "normal" or abs(net_delta) >= step_eps or abs_neutral >= 0.5 * escalation_abs:
                priority = (3.0 if status == "overcooking" else (2.5 if status == "reversing" else (2.0 if status == "escalating" else 1.0))) + abs_neutral / max(step_eps, 1e-6) * 0.01
                axis_entries.append((
                    priority,
                    axis,
                    {
                        "start": round(start_v, 4),
                        "current": round(curr_v, 4),
                        "net_delta": round(net_delta, 4),
                        "from_neutral": round(from_neutral, 4),
                        "cumulative_travel": round(cumulative_travel, 4),
                        "reversal_count": int(reversal_count),
                        "same_dir_steps": int(away_same_dir_steps),
                        "last_step_sign": int(last_step_sign),
                        "status": status,
                    },
                ))

    compound_overcooking = len(compound_axes) >= 3
    axis_entries.sort(key=lambda item: (-item[0], item[1]))
    bounded_axes = {name: entry for _, name, entry in axis_entries[:8]}

    for axis in overcooking:
        ent = bounded_axes.get(axis)
        cur_txt = f"{ent['current']:+.2f}" if ent else ""
        warnings.append(
            f"{axis} has pushed cumulatively to {cur_txt}; avoid stacking further away from neutral."
        )
    for axis in reversing:
        ent = bounded_axes.get(axis)
        rev_n = ent["reversal_count"] if ent else 1
        warnings.append(
            f"{axis} reversed direction {rev_n} time(s) (whipsaw); stabilize or stop instead of flipping again."
        )
    for axis in escalated:
        if axis in overcooking:
            continue
        ent = bounded_axes.get(axis)
        cur_txt = f"{ent['current']:+.2f}" if ent else ""
        warnings.append(
            f"{axis} stepped repeatedly in one direction (now {cur_txt}); verify before pushing further."
        )
    if compound_overcooking:
        warnings.append(
            f"Compound tonal or color push across {len(compound_axes)} controls ({', '.join(compound_axes[:4])}); check for over-cooking."
        )
    if mask_counts and mask_count >= 3 and mask_count > mask_counts[0]:
        warnings.append(
            f"Local masks accumulated to {mask_count} of 4 slots; inspect naturalness before adding another mask."
        )
    if undo_count >= 2 and not reversing:
        warnings.append(
            f"Session recorded {undo_count} undo steps; favor restraint or stopping over further trial stacking."
        )

    cap_warn = max(1, min(8, int(max_warnings)))
    if len(overcooking) >= 1 or (compound_overcooking and len(escalated) >= 1) or len(reversing) >= 2:
        risk_level = "high"
    elif escalated or reversing or compound_overcooking or undo_count >= 2 or (mask_count >= 3 and len(mask_counts) >= 2 and mask_count > mask_counts[0]):
        risk_level = "moderate"
    else:
        risk_level = "low"

    raw_digest = {
        "version": 1,
        "kind": "edit_trajectory_digest",
        "snapshots_analyzed": len(parsed),
        "turns_recorded": 0,
        "risk_level": risk_level,
        "escalated_parameters": escalated[:8],
        "reversing_parameters": reversing[:8],
        "overcooking_risks": overcooking[:8],
        "compound_overcooking": compound_overcooking,
        "undo_count": int(undo_count),
        "redo_count": int(redo_count),
        "reset_count": int(reset_count),
        "mask_count": int(mask_count),
        "warnings": [_clean_summary_text(w, 220) for w in warnings[:cap_warn]],
        "axes": bounded_axes,
    }
    validated = validate_trajectory_digest(raw_digest)
    assert validated is not None
    return validated


def _empty_style_profile() -> dict[str, Any]:
    return {
        "sample_count": 0,
        "preferred_base_rendering": {},
        "axes": {},
    }


def normalize_scene_tag(scene_tag: Any) -> str | None:
    """Return a canonical scene tag if recognized, else ``None``."""
    if not isinstance(scene_tag, str):
        return None
    cleaned = scene_tag.strip().lower()
    return cleaned if cleaned in SCENE_STYLE_TAGS else None


def classify_scene_tag(preview: Any) -> str | None:
    """Deterministically classify a reduced SDR sRGB uint8 preview into a lighting/tonal scene tag."""
    if preview is None:
        return None
    import numpy as np

    arr = np.asarray(preview)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        return None
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h * w < 4:
        return None
    if h * w > 120_000:
        step = max(1, int(math.ceil(math.sqrt((h * w) / 120_000))))
        arr = arr[::step, ::step]
    rgb = arr.astype(np.float32) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luma = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    mean_luma = float(luma.mean())
    p05 = float(np.percentile(luma, 5))
    p95 = float(np.percentile(luma, 95))
    lit = luma > 0.02
    sample = lin[lit] if int(lit.sum()) >= 16 else lin.reshape(-1, 3)
    r_m = float(sample[:, 0].mean())
    g_m = float(sample[:, 1].mean())
    b_m = float(sample[:, 2].mean())
    warm_bias = (r_m - b_m) / max(0.05, r_m + g_m + b_m)
    if mean_luma < 0.14 and p95 < 0.58:
        return "low_light"
    if (p95 - p05) >= 0.58 and p05 < 0.05 and p95 >= 0.62:
        return "high_contrast"
    if mean_luma >= 0.45 and p05 >= 0.08:
        return "high_key"
    if warm_bias >= 0.06 and r_m > g_m * 1.03:
        return "warm_golden"
    if warm_bias <= -0.06 and b_m > g_m * 1.02:
        return "cool_twilight"
    return "balanced"


def validate_scene_profiles(raw: Any) -> dict[str, dict[str, Any]]:
    """Strictly validate per-scene style buckets; raise ValueError on any unknown tag or corrupt entry."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > len(SCENE_STYLE_TAGS):
        raise ValueError("Invalid scene_profiles structure.")
    out: dict[str, dict[str, Any]] = {}
    for raw_tag, bucket in raw.items():
        if not isinstance(raw_tag, str) or raw_tag not in SCENE_STYLE_TAGS:
            raise ValueError(f"Unknown scene tag in scene_profiles: {raw_tag}")
        if not isinstance(bucket, dict) or set(bucket) != {"preferences", "style_profile"}:
            raise ValueError(f"Invalid bucket structure for scene '{raw_tag}'.")
        raw_prefs = bucket["preferences"]
        if not isinstance(raw_prefs, list):
            raise ValueError(f"Invalid preferences list for scene '{raw_tag}'.")
        prefs = [p.strip() for p in raw_prefs if _is_safe_preference(p)][:MAX_SCENE_PREFERENCES]
        prof = validate_style_profile(bucket["style_profile"])
        if prof is None:
            raise ValueError(f"Missing style_profile for scene '{raw_tag}'.")
        out[raw_tag] = {"preferences": prefs, "style_profile": prof}
    return out


def _update_profile_dict(profile: dict[str, Any], before: EditValues, after: EditValues, goal: str = "") -> dict[str, Any]:
    scalars = _extract_trajectory_scalars(after)
    before_scalars = _extract_trajectory_scalars(before)
    skip_axes = _creative_override_axes(goal, "")
    n = int(profile.get("sample_count", 0))
    alpha = 0.35 if n >= 1 else 1.0
    axes = dict(profile.get("axes") or {})
    for axis, (neutral, _, low_b, high_b) in _STYLE_PROFILE_AXIS_MAP.items():
        if axis in skip_axes or abs(float(scalars[axis]) - float(before_scalars[axis])) < 1e-6:
            continue  # learn only axes this edit moved, never creative looks
        val = max(low_b, min(high_b, float(scalars[axis])))
        abs_val = abs(val - neutral)
        prev = axes.get(axis)
        if not isinstance(prev, dict):
            axes[axis] = {
                "ema": round(val, 4),
                "min": round(val, 4),
                "max": round(val, 4),
                "typical_abs": round(abs_val, 4),
            }
        else:
            ema_next = (1.0 - alpha) * float(prev["ema"]) + alpha * val
            typ_next = (1.0 - alpha) * float(prev["typical_abs"]) + alpha * abs_val
            axes[axis] = {
                "ema": round(ema_next, 4),
                "min": round(min(float(prev["min"]), val), 4),
                "max": round(max(float(prev["max"]), val), 4),
                "typical_abs": round(typ_next, 4),
            }
    pref_base = dict(profile.get("preferred_base_rendering") or {})
    if after.base_rendering in BASE_RENDERINGS:
        pref_base[after.base_rendering] = int(pref_base.get(after.base_rendering, 0)) + 1
    validated = validate_style_profile({
        "sample_count": n + 1,
        "preferred_base_rendering": pref_base,
        "axes": axes,
    })
    assert validated is not None
    return validated


def _format_style_snippet(
    preferences: Sequence[str],
    profile: dict[str, Any],
    *,
    prefix: str = "",
    max_chars: int = 400,
) -> str:
    chunks: list[str] = []
    if preferences:
        chunks.append(" ".join(preferences))
    sample_n = int(profile.get("sample_count", 0))
    axes = profile.get("axes") or {}
    if sample_n >= 2 and isinstance(axes, dict):
        range_bits: list[str] = []
        for key, label in (
            ("exposure_ev", "EV"),
            ("contrast", "Contrast"),
            ("saturation", "Sat"),
            ("vibrance", "Vib"),
        ):
            st = axes.get(key)
            if isinstance(st, dict):
                neutral = _STYLE_PROFILE_AXIS_MAP[key][0]
                if abs(float(st["ema"]) - neutral) >= 0.03 or (float(st["max"]) - float(st["min"])) >= 0.05:
                    range_bits.append(
                        f"{label} {float(st['min']):+.2f}..{float(st['max']):+.2f}"
                        if neutral == 0.0
                        else f"{label} {float(st['min']):.2f}..{float(st['max']):.2f}"
                    )
        if range_bits:
            chunks.append(f"Typical applied range ({sample_n} edits): {', '.join(range_bits)}.")
    if not chunks:
        return ""
    body = " ".join(chunks)
    return f"{prefix}{body}"[:max_chars]


def _resolve_profile_scope(
    global_profile: dict[str, Any],
    scene_profiles: dict[str, dict[str, Any]],
    scene_tag: str | None,
) -> tuple[dict[str, Any], str]:
    if scene_tag is None:
        return copy.deepcopy(global_profile), ("global" if global_profile.get("sample_count", 0) > 0 else "none")
    bucket = scene_profiles.get(scene_tag)
    if bucket is not None:
        s_prof = bucket["style_profile"]
        if int(s_prof.get("sample_count", 0)) >= 2 and s_prof.get("axes"):
            return copy.deepcopy(s_prof), f"scene:{scene_tag}"
    tagged_samples = sum(int(b["style_profile"].get("sample_count", 0)) for b in scene_profiles.values())
    untagged_samples = max(0, int(global_profile.get("sample_count", 0)) - tagged_samples)
    if tagged_samples > 0 and untagged_samples < 2:
        return _empty_style_profile(), "none"
    if int(global_profile.get("sample_count", 0)) >= 2 and global_profile.get("axes"):
        return copy.deepcopy(global_profile), "global"
    return _empty_style_profile(), "none"


def resolve_scene_style(
    snapshot: dict[str, Any] | None,
    preview_or_tag: Any = None,
    *,
    max_chars: int = 400,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Thread-safe resolver returning ``(prompt_snippet, active_profile, scene_tag)`` without cross-scene pollution."""
    if not isinstance(snapshot, dict) or not snapshot.get("enabled"):
        return "", None, None
    global_prefs = tuple(snapshot.get("preferences") or ())
    global_profile = validate_style_profile(snapshot.get("style_profile")) or _empty_style_profile()
    scene_profiles = validate_scene_profiles(snapshot.get("scene_profiles"))
    scene_tag = (
        normalize_scene_tag(preview_or_tag)
        if isinstance(preview_or_tag, str)
        else classify_scene_tag(preview_or_tag)
    )
    scoped_prof, _scope = _resolve_profile_scope(global_profile, scene_profiles, scene_tag)
    active_profile = (
        scoped_prof
        if (int(scoped_prof.get("sample_count", 0)) >= 2 and scoped_prof.get("axes"))
        else None
    )
    tagged_samples = sum(int(b["style_profile"].get("sample_count", 0)) for b in scene_profiles.values())
    untagged_samples = max(0, int(global_profile.get("sample_count", 0)) - tagged_samples)
    if scene_tag is None:
        snippet = _format_style_snippet(global_prefs, global_profile, max_chars=max_chars)
    else:
        bucket = scene_profiles.get(scene_tag)
        if bucket is not None and (bucket["preferences"] or int(bucket["style_profile"].get("sample_count", 0)) >= 1):
            snippet = _format_style_snippet(
                bucket["preferences"],
                bucket["style_profile"],
                prefix=f"Scene ({_SCENE_TAG_LABELS[scene_tag]}): ",
                max_chars=max_chars,
            )
        elif tagged_samples == 0 or untagged_samples > 0 or int(global_profile.get("sample_count", 0)) == 0:
            snippet = _format_style_snippet(global_prefs, global_profile, max_chars=max_chars)
        else:
            snippet = ""
    return snippet, (copy.deepcopy(active_profile) if active_profile is not None else None), scene_tag


def validate_style_profile(profile: Any) -> dict[str, Any] | None:
    """Strictly validate and normalize an opt-in quantitative cross-photo style profile."""
    if profile is None:
        return None
    if not isinstance(profile, dict) or set(profile) != {"sample_count", "preferred_base_rendering", "axes"}:
        raise ValueError("Invalid style_profile structure.")
    sample_count = _validate_digest_nonneg_int(profile["sample_count"], "sample_count", upper=100_000)
    raw_base = profile["preferred_base_rendering"]
    if not isinstance(raw_base, dict) or len(raw_base) > len(BASE_RENDERINGS):
        raise ValueError("Invalid preferred_base_rendering in style_profile.")
    pref_base: dict[str, int] = {}
    for k, v in raw_base.items():
        if k not in BASE_RENDERINGS:
            raise ValueError(f"Unknown base rendering in style_profile: {k}")
        pref_base[k] = _validate_digest_nonneg_int(v, f"preferred_base_rendering.{k}")

    raw_axes = profile["axes"]
    if not isinstance(raw_axes, dict) or len(raw_axes) > len(_STYLE_PROFILE_AXIS_MAP):
        raise ValueError("Invalid axes in style_profile.")
    axes: dict[str, dict[str, float]] = {}
    for axis, raw_stats in raw_axes.items():
        if axis not in _STYLE_PROFILE_AXIS_MAP:
            raise ValueError(f"Unknown axis in style_profile: {axis}")
        neutral, _, low_b, high_b = _STYLE_PROFILE_AXIS_MAP[axis]
        if not isinstance(raw_stats, dict) or set(raw_stats) != {"ema", "min", "max", "typical_abs"}:
            raise ValueError(f"Invalid axis stats for '{axis}' in style_profile.")
        ema_v = _validate_digest_float(raw_stats["ema"], f"axes.{axis}.ema")
        min_v = _validate_digest_float(raw_stats["min"], f"axes.{axis}.min")
        max_v = _validate_digest_float(raw_stats["max"], f"axes.{axis}.max")
        typ_v = _validate_digest_float(raw_stats["typical_abs"], f"axes.{axis}.typical_abs")
        if not (low_b <= min_v <= max_v <= high_b) or not (low_b <= ema_v <= high_b):
            raise ValueError(f"Out-of-bounds stats for '{axis}' in style_profile.")
        max_abs_span = max(abs(low_b - neutral), abs(high_b - neutral))
        if not 0.0 <= typ_v <= max_abs_span + 1e-4:
            raise ValueError(f"Out-of-bounds typical_abs for '{axis}' in style_profile.")
        axes[axis] = {"ema": ema_v, "min": min_v, "max": max_v, "typical_abs": typ_v}

    return {
        "sample_count": sample_count,
        "preferred_base_rendering": pref_base,
        "axes": axes,
    }


def evaluate_cross_photo_style_drift(
    profile: dict[str, Any] | None,
    candidate: EditValues | dict[str, Any],
    *,
    goal: str = "",
    question: str = "",
) -> dict[str, Any]:
    """Compare a candidate edit against the user's opt-in learned cross-photo style envelope."""
    valid_profile = validate_style_profile(profile)
    cand_ev = _coerce_edit_values(candidate)
    if cand_ev is None:
        raise ValueError("Invalid candidate edit values for style drift check.")
    if valid_profile is None or valid_profile["sample_count"] < 2 or not valid_profile["axes"]:
        return {
            "active": False,
            "sample_count": valid_profile["sample_count"] if valid_profile else 0,
            "within_style": True,
            "override_detected": False,
            "drifted_parameters": [],
            "notices": [],
        }

    scalars = _extract_trajectory_scalars(cand_ev)
    overrides = _creative_override_axes(goal, question, include_exposure_recovery=True)
    drifted: list[str] = []
    notices: list[str] = []
    override_hit = False

    for axis, (neutral, drift_tol, _, _) in _STYLE_PROFILE_AXIS_MAP.items():
        stats = valid_profile["axes"].get(axis)
        if stats is None:
            continue
        val = scalars[axis]
        ema_v = float(stats["ema"])
        min_v = float(stats["min"])
        max_v = float(stats["max"])
        span = max(0.0, max_v - min_v)
        abs_from_neutral = abs(val - neutral)
        if abs_from_neutral < 0.75 * drift_tol:
            continue
        exceeds_ema = abs(val - ema_v) > max(drift_tol, 1.5 * span)
        exceeds_envelope = val > (max_v + 0.5 * drift_tol) or val < (min_v - 0.5 * drift_tol)
        if exceeds_ema and exceeds_envelope:
            if axis in overrides:
                override_hit = True
                continue
            drifted.append(axis)
            notices.append(
                f"{axis} ({val:.2f}) exceeds typical learned range [{min_v:.2f}, {max_v:.2f}] (ema {ema_v:.2f})."
            )

    return {
        "active": True,
        "sample_count": int(valid_profile["sample_count"]),
        "within_style": len(drifted) == 0,
        "override_detected": override_hit,
        "drifted_parameters": drifted[:8],
        "notices": [_clean_summary_text(n, 220) for n in notices[:4]],
    }


def evaluate_trial_trajectory_guard(
    trajectory_digest: dict[str, Any] | None,
    baseline_values: EditValues | dict[str, Any],
    trial_values: EditValues | dict[str, Any],
    *,
    style_profile: dict[str, Any] | None = None,
    goal: str = "",
    question: str = "",
) -> dict[str, Any]:
    """Check whether a proposed trial over-cooks an active trajectory, deepens whipsaws, or drifts off style."""
    digest = validate_trajectory_digest(trajectory_digest)
    base_ev = _coerce_edit_values(baseline_values)
    trial_ev = _coerce_edit_values(trial_values)
    if base_ev is None or trial_ev is None:
        raise ValueError("Invalid EditValues for trial trajectory guard.")

    base_s = _extract_trajectory_scalars(base_ev)
    trial_s = _extract_trajectory_scalars(trial_ev)
    overrides = _creative_override_axes(goal, question, include_exposure_recovery=False)

    overcooking_violations: list[str] = []
    reversal_violations: list[str] = []
    style_drift_params: list[str] = []
    notices: list[str] = []

    if digest is not None:
        risk_set = set(digest["overcooking_risks"]) | set(digest["escalated_parameters"])
        reversing_set = set(digest["reversing_parameters"])
        multi_step = int(digest["snapshots_analyzed"]) >= 2

        for axis, (neutral, step_eps, escalation_abs, extreme_abs) in _TRAJECTORY_AXIS_MAP.items():
            b = base_s[axis]
            t = trial_s[axis]
            if abs(t - b) < step_eps:
                continue
            b_dist = abs(b - neutral)
            t_dist = abs(t - neutral)
            same_side_pullback = ((b - neutral) * (t - neutral) >= -1e-9) and (t_dist <= b_dist + 1e-9)

            if axis in reversing_set and not same_side_pullback:
                crossed_neutral = ((b - neutral) * (t - neutral) < -1e-9) and t_dist >= step_eps
                pushed_farther = t_dist > b_dist + step_eps * 0.5
                if crossed_neutral or pushed_farther:
                    reversal_violations.append(axis)
                    notices.append(
                        f"{axis} continues whipsawing across earlier reversals; stabilize or pull back toward neutral."
                    )
                    continue

            if same_side_pullback or axis in overrides:
                continue

            if axis in risk_set and t_dist > b_dist + step_eps * 0.5:
                overcooking_violations.append(axis)
                notices.append(
                    f"{axis} pushes an already escalated session parameter farther ({b:+.2f} -> {t:+.2f})."
                )
            elif multi_step and b_dist >= escalation_abs and t_dist > b_dist + step_eps:
                overcooking_violations.append(axis)
                notices.append(
                    f"{axis} pushes a high multi-step baseline farther ({b:+.2f} -> {t:+.2f})."
                )
            elif (digest["compound_overcooking"] or (multi_step and b_dist >= 0.5 * escalation_abs)) and t_dist >= extreme_abs:
                overcooking_violations.append(axis)
                notices.append(
                    f"{axis} jumps to extreme magnitude ({t:+.2f}) on top of prior session edits."
                )

    style_res = evaluate_cross_photo_style_drift(
        style_profile,
        trial_ev,
        goal=goal,
        question=question,
    )
    if style_res["active"] and style_res["drifted_parameters"]:
        valid_prof = validate_style_profile(style_profile)
        assert valid_prof is not None
        for axis in style_res["drifted_parameters"]:
            stats = valid_prof["axes"].get(axis)
            if stats is None:
                continue
            step_eps = _TRAJECTORY_AXIS_MAP.get(axis, (0.0, 0.05, 0.0, 0.0))[1]
            ema_v = float(stats["ema"])
            b = base_s[axis]
            t = trial_s[axis]
            if abs(t - b) >= step_eps and abs(t - ema_v) > abs(b - ema_v) + step_eps * 0.5:
                style_drift_params.append(axis)
                notices.append(
                    f"{axis} ({t:.2f}) drifts beyond learned cross-photo style envelope [{stats['min']:.2f}, {stats['max']:.2f}]."
                )

    within_guard = not (overcooking_violations or reversal_violations or style_drift_params)
    risk_level = digest["risk_level"] if digest is not None else ("moderate" if style_drift_params else "low")
    return {
        "within_guard": within_guard,
        "risk_level": risk_level,
        "overcooking_violations": sorted(set(overcooking_violations)),
        "reversal_violations": sorted(set(reversal_violations)),
        "style_drift_parameters": sorted(set(style_drift_params)),
        "notices": [_clean_summary_text(n, 220) for n in notices[:6]],
    }


def estimate_text_tokens(text: Any, *, ascii_chars_per_token: int = 4) -> int:
    """Estimate token count for multilingual text with CJK weighting (prompt-safe scalar return)."""
    if not isinstance(text, str) or not text:
        return 0
    divisor = max(1, int(ascii_chars_per_token))
    if divisor == 3:
        return _ollama_text_tokens(text)
    cjk = len(_CJK_TOKEN_RE.findall(text))
    non_cjk = len(text) - cjk
    return (non_cjk // divisor) + cjk + ((cjk + 3) // 4)


def _image_dimensions(image: Any) -> tuple[int, int] | None:
    if isinstance(image, tuple) and len(image) == 2 and not hasattr(image, "shape"):
        image = image[1]
    pixels = getattr(image, "pixels", image)
    shape = getattr(pixels, "shape", None)
    if isinstance(shape, tuple) and len(shape) >= 2:
        h, w = int(shape[0]), int(shape[1])
        if h > 0 and w > 0:
            return w, h
    if isinstance(pixels, str):
        return _decode_png_b64_size(pixels)
    return None


def estimate_image_tokens(image: Any, *, protocol: str = "generic") -> int:
    """Estimate vision tokens dynamically from image dimensions and transport protocol."""
    proto = str(protocol or "generic").strip().lower()
    dims = _image_dimensions(image)
    if proto == "ollama":
        if dims is None:
            return OLLAMA_BASE_IMAGE_TOKENS
        area = dims[0] * dims[1]
        if area <= 262_144:
            return OLLAMA_BASE_IMAGE_TOKENS
        extra = int(math.ceil((area - 262_144) / 327.68))
        return min(OLLAMA_MAX_IMAGE_TOKENS, OLLAMA_BASE_IMAGE_TOKENS + max(0, extra))
    if dims is None:
        return 256
    patches = int(math.ceil(dims[0] / 28.0) * math.ceil(dims[1] / 28.0))
    return max(256, min(1536, patches))


def _serialize_tool_spec_tokens(tools: Any, *, ascii_chars_per_token: int) -> int:
    if not tools:
        return 0
    normalized: list[dict[str, Any]] = []
    for item in tools:
        if isinstance(item, dict):
            normalized.append(item)
        elif hasattr(item, "name") and hasattr(item, "parameters"):
            normalized.append({
                "name": getattr(item, "name", ""),
                "description": getattr(item, "description", ""),
                "parameters": getattr(item, "parameters", {}),
            })
        else:
            normalized.append({"repr": str(item)})
    try:
        blob = json.dumps(normalized, ensure_ascii=False, default=str)
    except TypeError:
        blob = str(normalized)
    return estimate_text_tokens(blob, ascii_chars_per_token=ascii_chars_per_token)


def _estimate_message_tokens(msg: dict[str, Any], *, protocol: str = "generic") -> int:
    divisor = 3 if str(protocol or "generic").strip().lower() == "ollama" else 4
    role = msg.get("role")
    if role == "user":
        text_toks = estimate_text_tokens(msg.get("text") or "", ascii_chars_per_token=divisor)
        img_toks = sum(estimate_image_tokens(img, protocol=protocol) for img in (msg.get("images") or ()))
        return text_toks + img_toks
    if role == "tool_results":
        total = 0
        for r in (msg.get("results") or ()):
            total += estimate_text_tokens(
                json.dumps(r.payload, ensure_ascii=False, default=str),
                ascii_chars_per_token=divisor,
            )
            total += sum(estimate_image_tokens(img, protocol=protocol) for img in (r.images or ()))
        return total
    return estimate_text_tokens(json.dumps(msg, ensure_ascii=False, default=str), ascii_chars_per_token=divisor)


def estimate_prompt_context_budget(
    messages: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    *,
    system_prompt: str = "",
    tools: list[Any] | tuple[Any, ...] = (),
    protocol: str = "generic",
    output_tokens: int = 0,
    context_limit: int | None = None,
    has_final_schema: bool = False,
    final_schema_chars: int = 0,
) -> dict[str, Any]:
    """Compute dynamic image/text/tool-schema/format-schema budget splits and context headroom."""
    proto = str(protocol or "generic").strip().lower() or "generic"
    divisor = 3 if proto == "ollama" else 4
    system_tokens = estimate_text_tokens(system_prompt or "", ascii_chars_per_token=divisor)
    text_tokens = 0
    image_tokens = 0
    image_count = 0
    tool_image_count = 0

    for msg in messages or ():
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            text_tokens += estimate_text_tokens(msg.get("text") or "", ascii_chars_per_token=divisor)
            imgs = msg.get("images") or ()
            image_count += len(imgs)
            image_tokens += sum(estimate_image_tokens(img, protocol=proto) for img in imgs)
        elif role == "tool_results":
            for r in (msg.get("results") or ()):
                text_tokens += estimate_text_tokens(
                    json.dumps(r.payload, ensure_ascii=False, default=str),
                    ascii_chars_per_token=divisor,
                )
                r_imgs = getattr(r, "images", ()) or ()
                n_imgs = len(r_imgs)
                image_count += n_imgs
                tool_image_count += n_imgs
                image_tokens += sum(estimate_image_tokens(img, protocol=proto) for img in r_imgs)
        else:
            raw_msg = msg.get("raw_message") if role == "assistant" and isinstance(msg.get("raw_message"), dict) else None
            if raw_msg is not None and "thinking" in raw_msg:
                msg_for_toks = {**msg, "raw_message": {k: v for k, v in raw_msg.items() if k != "thinking"}}
            else:
                msg_for_toks = msg
            text_tokens += estimate_text_tokens(
                json.dumps(msg_for_toks, ensure_ascii=False, default=str),
                ascii_chars_per_token=divisor,
            )

    tool_schema_tokens = _serialize_tool_spec_tokens(tools, ascii_chars_per_token=divisor) if tools else 0
    if has_final_schema:
        eff_schema_chars = int(final_schema_chars) if int(final_schema_chars or 0) > 0 else 4700
        format_schema_tokens = eff_schema_chars // divisor
    else:
        format_schema_tokens = 0

    out_val = int(output_tokens or 0)
    if proto == "ollama":
        reserved_output_tokens = min(8192, max(512, out_val if out_val > 0 else 4096))
        overhead_tokens = _OLLAMA_OVERHEAD_TOKENS
    else:
        reserved_output_tokens = min(16384, max(512, out_val if out_val > 0 else 1500))
        overhead_tokens = 256

    estimated_prompt_tokens = (
        system_tokens
        + text_tokens
        + image_tokens
        + tool_schema_tokens
        + format_schema_tokens
        + overhead_tokens
    )
    estimated_total_tokens = estimated_prompt_tokens + reserved_output_tokens

    if context_limit is not None and int(context_limit) > 0:
        resolved_limit = int(context_limit)
    elif proto == "ollama":
        floor_ctx = max(_OLLAMA_DEFAULT_NUM_CTX, estimated_total_tokens)
        resolved_limit = _OLLAMA_MAX_NUM_CTX
        for step in _OLLAMA_NUM_CTX_STEPS:
            if floor_ctx <= step:
                resolved_limit = step
                break
    else:
        resolved_limit = DEFAULT_PROTOCOL_CONTEXT_LIMITS.get(proto, DEFAULT_PROTOCOL_CONTEXT_LIMITS["generic"])

    headroom_tokens = max(0, resolved_limit - estimated_total_tokens)
    overflow_tokens = max(0, estimated_total_tokens - resolved_limit)
    capped_at_max_ctx = bool(proto == "ollama" and estimated_total_tokens > _OLLAMA_MAX_NUM_CTX)
    utilization_pct = round(min(999.9, (100.0 * estimated_total_tokens) / max(1, resolved_limit)), 1)
    return {
        "system_tokens": int(system_tokens),
        "text_tokens": int(text_tokens),
        "image_tokens": int(image_tokens),
        "tool_schema_tokens": int(tool_schema_tokens),
        "format_schema_tokens": int(format_schema_tokens),
        "reserved_output_tokens": int(reserved_output_tokens),
        "overhead_tokens": int(overhead_tokens),
        "estimated_prompt_tokens": int(estimated_prompt_tokens),
        "estimated_total_tokens": int(estimated_total_tokens),
        "image_count": int(image_count),
        "tool_image_count": int(tool_image_count),
        "context_limit": int(resolved_limit),
        "headroom_tokens": int(headroom_tokens),
        "overflow_tokens": int(overflow_tokens),
        "utilization_pct": float(utilization_pct),
        "capped_at_max_ctx": capped_at_max_ctx,
    }


def measure_conversation_budget(messages: list[dict[str, Any]]) -> dict[str, int]:
    """Compute deterministic estimated tokens and image counts across canonical conversation messages."""
    if not isinstance(messages, (list, tuple)):
        return {"est_tokens": 0, "images": 0, "tool_images": 0, "messages": 0}
    est_tokens = 0
    total_images = 0
    tool_images = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        est_tokens += _estimate_message_tokens(msg)
        role = msg.get("role")
        if role == "user":
            total_images += len(msg.get("images") or ())
        elif role == "tool_results":
            for r in (msg.get("results") or ()):
                n_imgs = len(getattr(r, "images", ()) or ())
                total_images += n_imgs
                tool_images += n_imgs
    return {
        "est_tokens": int(est_tokens),
        "images": int(total_images),
        "tool_images": int(tool_images),
        "messages": len(messages),
    }


def _count_compacted_payloads(messages: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> int:
    count = 0
    for msg in messages or ():
        if not isinstance(msg, dict) or msg.get("role") != "tool_results":
            continue
        for r in (msg.get("results") or ()):
            payload = getattr(r, "payload", None)
            if isinstance(payload, dict) and payload.get("compacted_payload") is True:
                count += 1
    return count


def _compact_older_tool_payload(payload: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in (
        "ok",
        "error",
        "code",
        "can_apply",
        "trial_index",
        "best_trial_index",
        "rendered",
        "compacted_images",
        "source",
        "halo_risk",
        "validation_field",
        "validation_reason",
    ):
        if key in payload:
            summary[key] = payload[key]
    score = payload.get("score")
    if isinstance(score, dict) and "total" in score:
        summary["score"] = {"total": score["total"]}
    for nested_key, sub_key in (("trajectory_guard", "within_guard"), ("steering_drift", "within_scope")):
        nested = payload.get(nested_key)
        if isinstance(nested, dict) and sub_key in nested:
            summary[nested_key] = {sub_key: nested[sub_key]}
    kept = len(summary)
    summary["compacted_payload"] = True
    summary["omitted_keys"] = max(0, len(payload) - kept)
    return summary


def compact_conversation_with_stats(
    messages: list[dict[str, Any]],
    max_est_tokens: int = 6000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run `compact_conversation` and return `(compacted_messages, reduction_stats)`."""
    before = measure_conversation_budget(messages)
    before_payloads = _count_compacted_payloads(messages)
    compacted = compact_conversation(messages, max_est_tokens=max_est_tokens)
    after = measure_conversation_budget(compacted)
    after_payloads = _count_compacted_payloads(compacted)
    tokens_saved = max(0, before["est_tokens"] - after["est_tokens"])
    images_evicted = max(0, before["images"] - after["images"])
    payloads_compacted = max(0, after_payloads - before_payloads)
    stats = {
        "applied": bool(images_evicted > 0 or payloads_compacted > 0 or tokens_saved > 0),
        "before_est_tokens": before["est_tokens"],
        "after_est_tokens": after["est_tokens"],
        "tokens_saved": tokens_saved,
        "before_images": before["images"],
        "after_images": after["images"],
        "images_evicted": images_evicted,
        "payloads_compacted": payloads_compacted,
        "before_tool_images": before["tool_images"],
        "after_tool_images": after["tool_images"],
    }
    return compacted, stats


def compact_conversation(messages: list[dict[str, Any]], max_est_tokens: int = 6000) -> list[dict[str, Any]]:
    """Evict older tool-returned images (and oversized older tool payloads under pressure)."""
    copied = []
    for m in messages:
        cm = dict(m)
        if cm.get("role") == "user" and cm.get("images") is not None:
            cm["images"] = list(cm["images"])
        if cm.get("role") == "tool_results" and "results" in cm:
            cm["results"] = list(cm.get("results") or ())
        copied.append(cm)
    tool_img_indices = [
        idx for idx, msg in enumerate(copied)
        if msg.get("role") == "tool_results" and any(r.images for r in (msg.get("results") or ()))
    ]
    if len(tool_img_indices) <= 1 and sum(_estimate_message_tokens(m) for m in copied) <= max_est_tokens:
        return copied

    # Always preserve the initial user message (index 0) and the most recent tool_results turn's images.
    keep_idx = tool_img_indices[-1] if tool_img_indices else -1
    for idx in tool_img_indices:
        if idx == keep_idx:
            continue
        new_results = []
        for r in (copied[idx].get("results") or ()):
            if r.images:
                new_payload = dict(r.payload)
                new_payload["compacted_images"] = [img.label for img in r.images]
                new_results.append(ToolResult(r.call_id, r.name, r.ok, new_payload, images=(), error=r.error))
            else:
                new_results.append(r)
        copied[idx]["results"] = new_results
        if sum(_estimate_message_tokens(m) for m in copied) <= max_est_tokens and len(
            [i for i in tool_img_indices if i > idx]
        ) <= 1:
            break

    if keep_idx >= 0 and sum(_estimate_message_tokens(m) for m in copied) > max_est_tokens:
        results = copied[keep_idx].get("results") or ()
        img_pos = [pos for pos, r in enumerate(results) if r.images]
        if len(img_pos) > 1:
            last_pos = img_pos[-1]
            new_results = list(results)
            for pos in img_pos:
                if pos == last_pos:
                    continue
                r = new_results[pos]
                new_payload = dict(r.payload)
                new_payload["compacted_images"] = [img.label for img in r.images]
                new_results[pos] = ToolResult(r.call_id, r.name, r.ok, new_payload, images=(), error=r.error)
                copied[keep_idx]["results"] = new_results
                if sum(_estimate_message_tokens(m) for m in copied) <= max_est_tokens:
                    break
        if sum(_estimate_message_tokens(m) for m in copied) > max_est_tokens:
            results = copied[keep_idx].get("results") or ()
            img_pos = [pos for pos, r in enumerate(results) if r.images]
            if img_pos:
                last_pos = img_pos[-1]
                last_res = results[last_pos]
                if len(last_res.images) > 1:
                    new_results = list(results)
                    new_payload = dict(last_res.payload)
                    prior = list(new_payload.get("compacted_images") or ())
                    prior.extend(img.label for img in last_res.images[:-1])
                    new_payload["compacted_images"] = prior
                    new_results[last_pos] = ToolResult(
                        last_res.call_id, last_res.name, last_res.ok, new_payload,
                        images=last_res.images[-1:], error=last_res.error,
                    )
                    copied[keep_idx]["results"] = new_results

    # Phase 3: If context still exceeds max_est_tokens, summarize oversized older tool payloads strictly before the latest tool turn.
    if sum(_estimate_message_tokens(m) for m in copied) > max_est_tokens:
        tool_turn_indices = [
            idx for idx, msg in enumerate(copied)
            if msg.get("role") == "tool_results" and (msg.get("results") or ())
        ]
        if len(tool_turn_indices) > 1:
            last_tool_idx = tool_turn_indices[-1]
            for idx in tool_turn_indices[:-1]:
                if idx == 0 or idx >= last_tool_idx:
                    continue
                if sum(_estimate_message_tokens(m) for m in copied) <= max_est_tokens:
                    break
                cur_results = list(copied[idx].get("results") or ())
                changed = False
                for pos, r in enumerate(cur_results):
                    if not isinstance(r.payload, dict) or r.payload.get("compacted_payload") is True:
                        continue
                    orig_toks = estimate_text_tokens(json.dumps(r.payload, ensure_ascii=False, default=str))
                    if orig_toks <= 160:
                        continue
                    compact_payload = _compact_older_tool_payload(r.payload)
                    new_toks = estimate_text_tokens(json.dumps(compact_payload, ensure_ascii=False, default=str))
                    if new_toks < orig_toks:
                        cur_results[pos] = ToolResult(
                            r.call_id, r.name, r.ok, compact_payload, images=r.images, error=r.error
                        )
                        changed = True
                if changed:
                    copied[idx]["results"] = cur_results
    return copied


def _is_safe_preference(text: str) -> bool:
    if not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not 3 <= len(cleaned) <= 160 or any(ord(c) < 32 for c in cleaned):
        return False
    low = cleaned.lower()
    forbidden = (":\\", ":/", "/", "\\", ".arw", ".nef", ".photocoach", "sk-", "aiza")
    if any(tok in low for tok in forbidden):
        return False
    if re.search(r"\b[0-9a-f]{32,}\b", low):
        return False
    return True


def _strict_json_load(raw: str) -> Any:
    def _no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("Duplicate JSON field.")
            out[k] = v
        return out

    def _no_const(token):
        raise ValueError(f"Non-finite JSON constant: {token}")

    return json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_no_const)


@dataclass(frozen=True)
class _LearnedStyle:
    preferences: tuple[str, ...]
    profile: dict[str, Any]
    scene_profiles: dict[str, dict[str, Any]]


class StyleMemoryStore:
    """Opt-in, bounded, path-free user editing style preference store."""

    MAX_BYTES = 32 * 1024
    MAX_PREFERENCES = 12

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from .settings import SettingsStore
            path = SettingsStore().path.with_name("agent_style_memory.json")
        self.path = Path(path)
        self._enabled = False
        self._preferences: list[str] = []
        self._profile: dict[str, Any] = _empty_style_profile()
        self._scene_profiles: dict[str, dict[str, Any]] = {}
        self._loaded = False
        self._history: dict[int, tuple[weakref.ReferenceType[HistoryEntry], _LearnedStyle, _LearnedStyle]] = {}

    def load(self) -> None:
        self._loaded = True
        self._history.clear()
        self._enabled = False
        self._preferences = []
        self._profile = _empty_style_profile()
        self._scene_profiles = {}
        if not self.path.exists():
            return
        try:
            raw = self.path.read_bytes()
            if len(raw) > self.MAX_BYTES:
                raise ValueError
            doc = _strict_json_load(raw.decode("utf-8"))
            req_keys = {"schema_version", "enabled", "preferences"}
            allowed_keys = req_keys | {"style_profile", "scene_profiles"}
            if (
                type(doc) is not dict
                or not (req_keys <= set(doc) <= allowed_keys)
                or type(doc["schema_version"]) is not int or doc["schema_version"] != 1
                or type(doc["enabled"]) is not bool
                or not isinstance(doc["preferences"], list)
            ):
                raise ValueError
            prefs = [p.strip() for p in doc["preferences"] if _is_safe_preference(p)]
            profile = (
                validate_style_profile(doc["style_profile"])
                if "style_profile" in doc
                else _empty_style_profile()
            )
            scene_profiles = (
                validate_scene_profiles(doc["scene_profiles"])
                if "scene_profiles" in doc
                else {}
            )
            assert profile is not None
            self._enabled = doc["enabled"]
            self._preferences = prefs[: self.MAX_PREFERENCES]
            self._profile = profile
            self._scene_profiles = scene_profiles
        except (OSError, ValueError, TypeError, UnicodeError):
            self._enabled = False
            self._preferences = []
            self._profile = _empty_style_profile()
            self._scene_profiles = {}

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    @property
    def enabled(self) -> bool:
        self._ensure_loaded()
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._ensure_loaded()
        self._enabled = bool(enabled)
        self.save()

    def preferences(self) -> tuple[str, ...]:
        self._ensure_loaded()
        return tuple(self._preferences)

    def scene_profiles(self) -> dict[str, dict[str, Any]]:
        self._ensure_loaded()
        if not self._enabled:
            return {}
        return copy.deepcopy(self._scene_profiles)

    def scene_snapshot(self) -> dict[str, Any]:
        self._ensure_loaded()
        return {
            "enabled": bool(self._enabled),
            "preferences": list(self._preferences),
            "style_profile": copy.deepcopy(self._profile),
            "scene_profiles": copy.deepcopy(self._scene_profiles),
        }

    def style_profile_for_scene(self, scene_tag: str | None = None) -> tuple[dict[str, Any], str]:
        self._ensure_loaded()
        if not self._enabled:
            return _empty_style_profile(), "none"
        return _resolve_profile_scope(self._profile, self._scene_profiles, normalize_scene_tag(scene_tag))

    def style_profile(self, *, scene_tag: str | None = None) -> dict[str, Any]:
        self._ensure_loaded()
        if not self._enabled:
            return _empty_style_profile()
        if scene_tag is None:
            return copy.deepcopy(self._profile)
        return self.style_profile_for_scene(scene_tag)[0]

    def check_style_drift(
        self,
        candidate: EditValues | dict[str, Any],
        *,
        goal: str = "",
        question: str = "",
        scene_tag: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        return evaluate_cross_photo_style_drift(
            self.style_profile(scene_tag=scene_tag),
            candidate,
            goal=goal,
            question=question,
        )

    def add_preference(self, rule: str) -> bool:
        self._ensure_loaded()
        if not self._remember_rule(rule):
            return False
        self.save()
        return True

    def _remember_rule(self, rule: str) -> bool:
        if not _is_safe_preference(rule):
            return False
        cleaned = rule.strip()
        if cleaned in self._preferences:
            self._preferences.remove(cleaned)
        self._preferences.append(cleaned)
        self._preferences = self._preferences[-self.MAX_PREFERENCES :]
        return True

    def _update_profile(self, before: EditValues, after: EditValues, goal: str = "") -> None:
        self._profile = _update_profile_dict(self._profile, before, after, goal)

    def _learned_style(self) -> _LearnedStyle:
        # Deep-copy scene_profiles so Undo/Redo snapshots remain strictly isolated.
        return _LearnedStyle(tuple(self._preferences), copy.deepcopy(self._profile), copy.deepcopy(self._scene_profiles))

    def _restore_style(self, snapshot: _LearnedStyle) -> None:
        self._preferences = list(snapshot.preferences)
        self._profile = copy.deepcopy(snapshot.profile)
        self._scene_profiles = copy.deepcopy(snapshot.scene_profiles)

    def follow_history(self, entry: HistoryEntry, *, redo: bool) -> bool:
        """Reverse/replay only this live transaction. Never learn again on Redo."""
        record = self._history.get(id(entry))
        if record is None or record[0]() is not entry:
            return False
        _, before, after = record
        expected, target = (before, after) if redo else (after, before)
        if (redo and not self._enabled) or self._learned_style() != expected:
            return False
        self._restore_style(target)
        self.save()
        return True

    def record_applied_edit(self, before: EditValues, after: EditValues, goal: str = "", *,
                            history_entry: HistoryEntry | None = None,
                            scene_tag: str | None = None) -> None:
        self._ensure_loaded()
        if not self._enabled or after == before:
            return
        candidates: list[str] = []
        if after.base_rendering != before.base_rendering and after.base_rendering != "legacy_v1":
            candidates.append(f"Uses {after.base_rendering} base rendering.")
        if after.highlights <= -0.10 and after.highlights < before.highlights:
            candidates.append("Protects bright highlights with negative linear Highlights.")
        if after.shadows >= 0.15 and after.shadows > before.shadows:
            candidates.append("Lifts dark regions gently via linear Shadows.")
        if after.vibrance > before.vibrance and after.saturation == before.saturation:
            candidates.append("Prefers muted-color Vibrance boost over global Saturation.")
        if len(after.local_gradients) > len(before.local_gradients):
            added = after.local_gradients[-1]
            if getattr(added, "warmth", 0.0) >= 0.2:
                candidates.append("Favors warm directional local lighting masks.")
        if after.color_grading != before.color_grading and not after.color_grading.is_identity:
            candidates.append("Uses subtle 3-way Color Grading tonal mood.")
        if not candidates:
            candidates.append("Applies conservative incremental adjustments.")
        previous = self._learned_style()
        self._update_profile(before, after, goal)
        for rule in candidates[:2]:
            self._remember_rule(rule)
        tag = normalize_scene_tag(scene_tag)
        if tag is not None:
            existing = self._scene_profiles.get(tag)
            s_prefs = list(existing["preferences"]) if isinstance(existing, dict) else []
            s_prof = (
                copy.deepcopy(existing["style_profile"])
                if isinstance(existing, dict)
                else _empty_style_profile()
            )
            s_prof = _update_profile_dict(s_prof, before, after, goal)
            for rule in candidates[:2]:
                if _is_safe_preference(rule):
                    cleaned = rule.strip()
                    if cleaned in s_prefs:
                        s_prefs.remove(cleaned)
                    s_prefs.append(cleaned)
                    s_prefs = s_prefs[-MAX_SCENE_PREFERENCES:]
            self._scene_profiles[tag] = {"preferences": s_prefs, "style_profile": s_prof}
        try:
            self.save()
        except (OSError, ValueError):
            self._restore_style(previous)
            raise
        if history_entry is not None and history_entry.before == before and history_entry.after == after:
            # Dropping the redo branch or changing photos releases the snapshots.
            # Identity avoids hashing brush strokes or matching a reopened project.
            key = id(history_entry)
            history = self._history
            ref = weakref.ref(history_entry, lambda _: history.pop(key, None))
            history[key] = (ref, previous, self._learned_style())

    def clear(self) -> None:
        self._loaded = True
        self._history.clear()
        self._preferences = []
        self._profile = _empty_style_profile()
        self._scene_profiles = {}
        self.save()

    def save(self) -> None:
        self._ensure_loaded()
        payload: dict[str, Any] = {
            "schema_version": 1,
            "enabled": bool(self._enabled),
            "preferences": list(self._preferences[-self.MAX_PREFERENCES :]),
            "style_profile": validate_style_profile(self._profile) or _empty_style_profile(),
        }
        if self._scene_profiles:
            payload["scene_profiles"] = validate_scene_profiles(self._scene_profiles)
        raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
        if len(raw) > self.MAX_BYTES:
            raise ValueError("Style memory exceeds maximum allowed size.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".photocoach-style-", suffix=".tmp", dir=self.path.parent)
        tmp = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def prompt_snippet(self, max_chars: int = 400, *, scene_tag: str | None = None) -> str:
        self._ensure_loaded()
        if not self._enabled:
            return ""
        return resolve_scene_style(self.scene_snapshot(), scene_tag, max_chars=max_chars)[0]


@dataclass(frozen=True)
class PlaybookCard:
    id: str
    title: str
    keywords: str
    guidance: str
    controls: tuple[str, ...]
    stop_when: str


PLAYBOOK_CARDS: tuple[PlaybookCard, ...] = (
    PlaybookCard(
        "pb_underexposure",
        "Underexposed RAW Midtone Recovery",
        "dark underexposed exposure lift shadows brighten noise 欠曝 提亮 曝光 阴影",
        "Lift global exposure_ev conservatively (+0.25 to +0.80 EV) in linear space, then check shadows (+0.15 to +0.35). Check 100% crop if ISO noise increases in deep shadows.",
        ("exposure_ev", "shadows"),
        "Stop lifting once display_ceiling_fraction rises sharply or shadow noise breaks down.",
    ),
    PlaybookCard(
        "pb_highlights_sky",
        "Bright Sky & Highlight Protection",
        "highlights blown sky overexposed bright white 高光 过曝 天空 压暗 死白",
        "Use negative linear Highlights (-0.15 to -0.45) before reducing global exposure_ev. For directional bright skies, consider a top-down linear mask (sky_filter).",
        ("highlights", "whites", "local_gradients"),
        "Stop if midtones become muddy or sky banding appears.",
    ),
    PlaybookCard(
        "pb_cfa_headroom",
        "Bayer Sensor Headroom vs Display Clipping",
        "raw clipping recoverability sensor headroom highlight recovery 传感器 宽容度 溢出 可恢复",
        "Call inspect_raw_headroom before claiming whether bright pixels are recoverable in RAW; display SDR ceiling (255) does not establish LibRaw sensor saturation.",
        ("highlights", "exposure_ev"),
        "Abstain from recovery claims when sensor_clipped_fraction > 0.",
    ),
    PlaybookCard(
        "pb_base_rendering",
        "Base Rendering Shoulder Semantics",
        "natural neutral legacy base rendering shoulder rolloff 基础渲染 自然 中性",
        "Natural v1 applies 2.5*Y/(1+1.5*Y) luminance rolloff with radial gamut compression. Never propose altering base_rendering via Coach actions (it is read-only).",
        ("highlights", "contrast", "whites"),
        "Do not duplicate Natural's midtone lift with aggressive extra contrast.",
    ),
    PlaybookCard(
        "pb_mountain_beam",
        "Golden-Hour Mountain Ridge Grazing Light",
        "mountain ridge peak sunlit beam golden warm 光束 丁达尔 山脊 山峰 金色 日落",
        "Call detect_scene_lighting_anchors first. Place an angled RadialGradient beam over the sunlit slope (+0.45 to +0.75 EV, warmth +0.35 to +0.56, feather >= 0.75) paired with a cool valley/sky falloff mask.",
        ("local_gradients",),
        "Stop if warm light spills onto cool blue sky or clips sunlit snow crests.",
    ),
    PlaybookCard(
        "pb_spotlight",
        "3D Subject Spotlight & Ambient Falloff",
        "subject spotlight portrait car street focus center 聚光 主体 立体感 压暗周围",
        "Detect subject anchor coordinates first, then combine a soft radial Key Light (+0.35 to +0.55 EV, feather ~0.70) with an inverted Ambient Falloff (-0.20 to -0.35 EV).",
        ("local_gradients",),
        "Stop if the transition edge reads as an artificial halo around the subject.",
    ),
    PlaybookCard(
        "pb_sunbeam",
        "Top-Down Sunbeam Glow",
        "sunbeam glow overhead ray atmosphere 耶稣光 顶光 透光",
        "Anchor a wide feathered radial mask (feather ~0.82, warmth ~0.48) bridging from the brightest upper horizon quadrant toward the subject.",
        ("local_gradients",),
        "Stop if contrast across the midtones washes out.",
    ),
    PlaybookCard(
        "pb_window_light",
        "Directional Side Window Light",
        "window side light directional portrait interior 窗户光 侧光 明暗对比",
        "Use two LinearGradients opposing each other: a warm key side (+0.40 to +0.55 EV, warmth +0.30) and a cool opposite shadow falloff (-0.20 to -0.30 EV).",
        ("local_gradients",),
        "Stop if shadow falloff crushes useful texture.",
    ),
    PlaybookCard(
        "pb_rim_backlight",
        "Backlit Rim & Halo Separation",
        "backlight rim halo silhouette 逆光 轮廓光",
        "Use a soft radial backlight glow (+0.45 to +0.65 EV, shadows +0.30, warmth +0.35 to +0.45) centered on the upper subject crest.",
        ("local_gradients",),
        "Stop if highlights around the rim clip to flat 255.",
    ),
    PlaybookCard(
        "pb_sky_filter",
        "Graduated Neutral / Cool Sky Filter",
        "graduated sky filter horizon dark blue 渐变滤镜 压暗天空 地平线",
        "Call detect_scene_lighting_anchors for horizon_y, then place a top-down LinearGradient ending near horizon_y + 0.06 (-0.30 to -0.50 EV, highlights -0.30).",
        ("local_gradients",),
        "Stop if tall mountain peaks or trees darken unnaturally across the horizon.",
    ),
    PlaybookCard(
        "pb_foreground_fill",
        "Foreground Fill Light",
        "foreground bottom dark road shadow fill 前景 补光 底部提亮",
        "Use a bottom-up LinearGradient ending just below the horizon (+0.25 to +0.45 EV, shadows +0.25 to +0.35).",
        ("local_gradients",),
        "Stop if foreground shadows become flat or noisy.",
    ),
    PlaybookCard(
        "pb_whites_blacks",
        "SDR Endpoint Shaping (Whites & Blacks)",
        "whites blacks dynamic range punch muddy 白色 黑色 黑位 白位 通透",
        "Whites and Blacks shape encoded endpoints c + 0.25*w*c^4 + 0.25*b*(1-c)^4 without RAW recovery. Small steps (±0.08 to ±0.25) set clean black/white anchor points.",
        ("whites", "blacks"),
        "Stop when display_floor_fraction or display_ceiling_fraction spikes past 1%.",
    ),
    PlaybookCard(
        "pb_contrast_curve",
        "S-Curve vs Global Contrast",
        "contrast curve flat gray midtones punch 对比度 曲线 发灰 通透",
        "Use gentle rgb_curve S-curves (e.g. [0.25, 0.22] and [0.75, 0.78]) for selective midtone separation instead of large global contrast (> 0.35), which can clip both ends.",
        ("rgb_curve", "contrast"),
        "Stop if skin or foliage shadows lose subtle tonal gradation.",
    ),
    PlaybookCard(
        "pb_faded_blacks",
        "Raised Curve Black Point / Gray Wash",
        "faded gray washed out matte black point 发灰 雾感 黑点",
        "Check rgb_curve[0][1]; values above 0.05 lift true blacks toward gray. Restore [0.0, 0.0] or lower Blacks slightly (-0.08) if crispness is desired.",
        ("rgb_curve", "blacks"),
        "Do not remove raised blacks if the user explicitly requested a matte film look.",
    ),
    PlaybookCard(
        "pb_vibrance_vs_saturation",
        "Vibrance vs Global Saturation",
        "vibrance saturation dull vivid muted color 自然饱和度 饱和度 鲜艳 色彩",
        "Prefer Vibrance (+0.10 to +0.30) to lift muted colors without clipping already vivid reds/blues; keep global Saturation near 1.00 (0.90 to 1.15).",
        ("vibrance", "saturation"),
        "Stop when any color channel clips or neon artifacts appear.",
    ),
    PlaybookCard(
        "pb_skin_hsl",
        "Skin-Tone Hue, Saturation & Lightness",
        "skin portrait face orange red complexion 肤色 人像 偏黄 偏红 橙色",
        "Inspect orange/red bands via analyze_color_zones. Adjust color_mixer.orange (lightness +5 to +15, saturation -10 to +10, subtle hue ±5) rather than heavy global saturation.",
        ("color_mixer",),
        "Remember PhotoCoach has no semantic skin detector; stop if background oranges shift unnaturally.",
    ),
    PlaybookCard(
        "pb_foliage_hsl",
        "Foliage & Landscape Greens",
        "foliage grass trees green yellow landscape 树叶 绿色 黄色 风景 植物",
        "Shift color_mixer.yellow toward +10..+20 or green saturation -10..-25 to tame harsh digital greens in sunlit foliage.",
        ("color_mixer",),
        "Stop if moss or grass loses natural warmth.",
    ),
    PlaybookCard(
        "pb_sky_hsl",
        "Sky & Water Blue/Aqua Depth",
        "blue aqua sky water sea cyan 蓝色 青色 天空 海水",
        "Deepen bright skies cleanly with color_mixer.blue.lightness (-10 to -25) and moderate saturation (+5 to +15) before resorting to heavy polarizer gradients.",
        ("color_mixer",),
        "Stop if sky noise or smooth-gradient banding appears.",
    ),
    PlaybookCard(
        "pb_color_grading",
        "3-Way Color Grading & Split Toning",
        "color grading split tone toning teal orange cinematic mood shadows midtones highlights blend balance hue wheel 色彩分级 分离色调 色轮 青橙 电影感 阴影偏冷 高光偏暖 混合 平衡",
        "Use color_grading.<shadows|midtones|highlights>.<hue|saturation|luminance> (hue 0..359, saturation 0..1, luminance -1..1) plus blend (0..1) and balance (-1..1). Always set saturation > 0 when introducing a hue tint, start subtle (saturation 0.12-0.30), and use visual verification checks for pure luma-neutral tints.",
        ("color_grading",),
        "Stop if neutral grays, snow, or skin tones pick up an unintended cast or midtone transitions turn muddy.",
    ),
    PlaybookCard(
        "pb_white_balance",
        "Sensor White Balance (Warmth/Tint & Neutral Picker)",
        "white balance wb warmth tint color cast yellow blue magenta green 白平衡 偏色 色温 色调",
        "Use analyze_color_zones to check midtone_cast_ab, and inspect_raw_headroom to verify neutral candidates. Adjust raw_options via relative sensor gains (mode='custom').",
        ("raw_options",),
        "Avoid shifting WB when warm golden light is intentional.",
    ),
    PlaybookCard(
        "pb_detail_sharpening",
        "Luminance Sharpening & Edge Masking",
        "sharpen sharpening blurry crisp halo edge masking 锐化 清晰度 边缘蒙版 光晕",
        "ALWAYS call inspect_region_100pct before proposing detail changes. Start with detail.sharpening 25-45 and detail.masking 10-30 so smooth skies stay unsharpened.",
        ("detail",),
        "Stop immediately if bright edge halos or sky grain amplification appear at 100%.",
    ),
    PlaybookCard(
        "pb_detail_nr",
        "High-ISO Luminance & Color Noise Reduction",
        "noise grain iso chroma luminance nr denoise 噪点 降噪 彩噪 明度降噪",
        "ALWAYS inspect a dark/midtone shadow area at 100% first. Prefer color_nr (detail.chroma_nr 20-35) to remove color speckles while keeping luminance_nr (0-20) conservative to preserve texture.",
        ("detail",),
        "Stop if fine fabric, hair, or foliage turns plastic/waxy.",
    ),
    PlaybookCard(
        "pb_camera_raw_preset",
        "Camera Raw Baseline Detail Preset",
        "camera raw preset default detail sharpening color nr 默认细节 预设",
        "PhotoCoach's calibrated Camera Raw detail baseline is sharpening=40, masking=10, luminance_nr=0, chroma_nr=25 (verified against A7C II XMP baseline), only after 100% crop verification.",
        ("detail",),
        "Reduce sharpening or raise masking on clean portraits.",
    ),
    PlaybookCard(
        "pb_lens_corrections",
        "Manual Lens Distortion, Vignetting & Lateral Chromatic Aberration",
        "lens distortion barrel pincushion vignette corners chromatic aberration lateral ca fringe defringe ca_red ca_blue 镜头 畸变 暗角 边缘 色差 紫边 彩边 红青 蓝黄",
        "Use lens_corrections.distortion (-100..+100) for barrel/pincushion bowing, vignetting_ev (-2..+2 EV) for linear-light corner brightening or framing, and ca_red / ca_blue (-100..+100) for +/-0.5% radial Red/Blue defringing (inspect high-contrast corners at 100% first). Geometry changes invalidate regional luminance comparisons.",
        ("lens_corrections",),
        "Use visual verification checks when distortion changes, and check 100% corners when adjusting ca_red/ca_blue.",
    ),
    PlaybookCard(
        "pb_stop_abstain",
        "Intentional Lighting & When to Stop",
        "stop finished good enough low key high key moody silhouette 停止 完成 暗调 剪影 不需要改",
        "If current parameters and preview already honor the user's goal (including intentional low-key shadows or silhouettes), choose decision='stop' with actions=[] instead of forcing unnecessary edits.",
        (),
        "Stop cleanly and explain why current tonal separation already works.",
    ),
    PlaybookCard(
        "pb_follow_up_review",
        "Follow-Up Diagnosis (Did My Adjustment Help?)",
        "follow up followup did it help adjustment review compare before after undo revert overshoot 复盘 效果 有帮助吗 变好了吗 有效吗 撤销",
        "When follow_up is present, give a direct verdict first (helped / mixed / neutral or reverted / regressed) comparing prior_advice, actual parameter_deltas, undo/redo history, and before-vs-current application_evidence. Separate measured pixel/histogram changes from subjective preference, and choose decision='stop' with actions=[] when the edit already met the goal or was reverted.",
        (),
        "Stop cleanly once the adjustment achieves the goal or was intentionally reverted, rather than stacking redundant edits.",
    ),
    PlaybookCard(
        "pb_spots_cleanup",
        "Spot Removal, Sensor Dust & Blemish Healing",
        "spot spots removal heal clone dust sensor blemish distraction speck 污点 修复 除尘 传感器灰尘 杂物 仿制 去除 斑点",
        "Open Spot removal panel (Edit on photo; up to 64 circular spots in original-oriented coordinates) for sensor dust, specks, or distractions. Choose Heal on smooth skies or skin so perimeter luminance and gradient blend seamlessly, and Clone near sharp boundaries or repeating textures to prevent smears. Inspect native pixels first, keep spot size tight around each blemish (0.3%-15.0%) with ~50% feather, and drag source ring onto uniform nearby texture. Coach actions cannot add or alter spots.",
        ("spots",),
        "Stop if healed spots show repeated texture patterns, blurred borders, or blotchy patches.",
    ),
    PlaybookCard(
        "pb_split_compare",
        "Canvas Split Wipe, Hold (\\) & Snapshot A/B Comparison",
        "split wipe compare before after hold backslash divider snapshot a/b baseline peek verify overedit 分屏 对比 卷帘 按住 反斜杠 原片基准 快照 比较 过度修图",
        "To inspect restraint before committing a look, use main-canvas Split Wipe (draggable vertical divider clamped 5%-95%, double-click to reset 50%, Left/Right arrows to nudge) or momentary Hold (\\) to peek against Baseline or an active Snapshot A/B checkpoint at matching zoom and pan. Both views are display-only (activating Split Wipe from Baseline/A/B returns state comparison to Edited without altering parameters), and candidate looks belong in History -> Snapshots.",
        (),
        "Stop or dial back parameters when Split Wipe or Hold (\\) exposes crushed blacks, unnatural transitions, unwanted casts, or lost highlight texture versus Baseline.",
    ),
    PlaybookCard(
        "pb_export_output",
        "Export Sizing, JPEG Quality & Web/Print Settings",
        "export save jpeg jpg tiff quality resize long edge web print screen sharing 导出 保存 输出 文件 压缩 画质 尺寸 长边 网页 打印 输出锐化",
        "In the Export dialog, choose Original size or Max long edge (64-32768 px, strictly no upscaling), JPEG quality 1-100 (default 95, ~85-95 for web) or lossless 16-bit TIFF, and luminance-only Output sharpening (None, Screen for web resizing, or Print for physical prints). Coach actions cannot export files or change export settings.",
        (),
        "Stop recommending extra image edits when the user only asks for export sizing, JPEG compression, or TIFF format guidance.",
    ),
    PlaybookCard(
        "pb_look_presets",
        "Reusable Look Presets & Portable Bundles",
        "preset presets starter bundle json builtin reusable 调色预设 内置预设 风格预设 暖调胶片 清透纪实 柔和雾感 高反差黑白 冷调蓝时 预设包 导入预设 导出预设",
        "Open Edit -> Presets (five read-only built-in starter looks: Warm Film, Crisp Editorial, Muted Matte, High-Contrast B&W, Cool Twilight), up to 64 user presets, or portable photocoach-preset-bundle JSON Import/Export. Preset application runs in one Undo step updating vignetting_ev plus global style controls while preserving crop, spots, distortion, CA, plus goal; leave Apply WB and Apply masks unchecked unless replacing photo white balance or masks. Coach actions never save, mutate, or export presets.",
        (),
        "Stop recommending extra image edits when the user only asks to save, share, import, export, or pick a starter look preset.",
    ),
)


def _tokenize_bilingual(text: str) -> list[str]:
    low = text.lower()
    tokens = re.findall(r"[a-z0-9_]+", low)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", low)
    for run in cjk_runs:
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])
    return tokens


class PlaybookRAG:
    """Zero-dependency bilingual BM25 retriever over PhotoCoach-exact editing playbooks."""

    def __init__(self, cards: tuple[PlaybookCard, ...] = PLAYBOOK_CARDS) -> None:
        self.cards = cards
        self._docs = [
            _tokenize_bilingual(f"{c.title} {c.keywords} {c.guidance} {' '.join(c.controls)}")
            for c in cards
        ]
        self._tfs = [Counter(doc) for doc in self._docs]
        self._avg_dl = sum(len(d) for d in self._docs) / max(1, len(self._docs))
        n = len(self._docs)
        df: Counter[str] = Counter()
        for tf in self._tfs:
            for tok in tf:
                df[tok] += 1
        self._idf = {
            tok: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []
        q_tokens = _tokenize_bilingual(query)
        if not q_tokens:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[float, PlaybookCard]] = []
        for idx, card in enumerate(self.cards):
            tf = self._tfs[idx]
            dl = max(1, len(self._docs[idx]))
            score = 0.0
            for tok in q_tokens:
                if tok not in tf:
                    continue
                f = tf[tok]
                idf = self._idf.get(tok, 0.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avg_dl))
            if score > 0.0:
                scored.append((score, card))
        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [
            {
                "id": card.id,
                "title": card.title,
                "guidance": card.guidance,
                "controls": list(card.controls),
                "stop_when": card.stop_when,
                "score": round(score, 3),
            }
            for score, card in scored[: max(1, min(5, int(top_k)))]
        ]
