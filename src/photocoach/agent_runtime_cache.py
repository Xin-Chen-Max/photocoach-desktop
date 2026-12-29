"""Bounded per-run preview render cache for AgentRuntime.

Caches only exact, validated, successful preview arrays keyed by full
``EditValues`` equality. Never caches errors, cancelled/stale renders,
invalid shapes/dtypes, or near-duplicate parameter distances.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import CancelledError
import threading
from typing import Any, Callable

import numpy as np

from .state import EditValues

DEFAULT_MAX_ENTRIES = 16
DEFAULT_MAX_BYTES = 32 * 1024 * 1024


class PerRunRenderCache:
    """Bounded cache scoped to a single sequential AgentRuntime.run invocation."""

    def __init__(
        self,
        render_fn: Callable[[EditValues], np.ndarray],
        *,
        cancel: threading.Event,
        stale_check: Callable[[], bool] | None = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self._render_fn = render_fn
        self._cancel = cancel
        self._stale_check = stale_check
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(1, int(max_bytes))
        self._entries: OrderedDict[EditValues, np.ndarray] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _ensure_active(self) -> None:
        if self._cancel.is_set() or (self._stale_check is not None and self._stale_check()):
            raise CancelledError()

    def __call__(self, values: EditValues) -> np.ndarray:
        self._ensure_active()
        if not isinstance(values, EditValues):
            return self._render_fn(values)
        cached = self._entries.get(values)
        if cached is not None:
            self._entries.move_to_end(values)
            self.hits += 1
            return np.array(cached, copy=True)
        self.misses += 1
        raw = self._render_fn(values)
        self._ensure_active()
        if not (
            isinstance(raw, np.ndarray)
            and raw.dtype == np.uint8
            and raw.ndim == 3
            and raw.shape[2] == 3
            and min(raw.shape[:2]) >= 1
            and max(raw.shape[:2]) <= 768
            and raw.nbytes <= self._max_bytes
        ):
            return raw
        stored = np.array(raw, copy=True)
        stored.setflags(write=False)
        while self._entries and (
            len(self._entries) >= self._max_entries
            or self._bytes + stored.nbytes > self._max_bytes
        ):
            _, old = self._entries.popitem(last=False)
            self._bytes -= old.nbytes
            self.evictions += 1
        self._entries[values] = stored
        self._bytes += stored.nbytes
        return np.array(stored, copy=True)

    def finalize_detail(self) -> dict[str, int | str]:
        """Return bounded, privacy-safe cache statistics for trace spans."""
        return {
            "render_cache_hits": int(self.hits),
            "render_cache_misses": int(self.misses),
            "render_cache_evictions": int(self.evictions),
            "render_cache_key_policy": "exact_edit_values",
        }


def prune_exhausted_trial_tools(
    tools: tuple[Any, ...],
    *,
    turn_policy: str,
    trial_count: int,
    max_trial_renders: int,
) -> tuple[Any, ...]:
    """Hide consumes_trial tools in Auto mode once trial render slots are exhausted."""
    if turn_policy == "auto" and trial_count >= max_trial_renders:
        return tuple(t for t in tools if not getattr(t, "consumes_trial", False))
    return tools


def _is_clean_trial_candidate(cand: Any) -> bool:
    if cand is None or not bool(getattr(cand, "can_apply", False)):
        return False
    report = getattr(cand, "report", None)
    score = getattr(cand, "score", None)
    if report is not None and (getattr(report, "warnings", ()) or ()):
        return False
    return not (score is not None and int(getattr(score, "warnings_count", 0) or 0) > 0)


def is_trial_limit_only_turn(
    turn_tool_rows: list[dict[str, Any]],
    *,
    turn_policy: str,
    trial_count: int,
    max_trial_renders: int,
) -> bool:
    """Return True when an exhausted Auto turn contained only trial_limit failures."""
    return bool(
        turn_policy == "auto"
        and max_trial_renders > 0
        and trial_count >= max_trial_renders
        and turn_tool_rows
        and all((not r.get("ok")) and r.get("error") == "trial_limit" for r in turn_tool_rows)
    )


def should_finalize_trial_budget_exhausted(
    *,
    turn_policy: str,
    trial_count: int,
    max_trial_renders: int,
    turn_tool_rows: list[dict[str, Any]],
    unresolved_failed_tools: dict[str, str],
    best_cand: Any,
    trial_history: list[dict[str, Any]],
    inspected_100pct: bool,
    inspected_corner_100pct: bool,
    consecutive_trial_limit_turns: int = 2,
    latest_cand: Any = None,
) -> bool:
    """Return True when Auto should finalize after two consecutive trial_limit-only turns."""
    if consecutive_trial_limit_turns < 2:
        return False
    if not is_trial_limit_only_turn(
        turn_tool_rows,
        turn_policy=turn_policy,
        trial_count=trial_count,
        max_trial_renders=max_trial_renders,
    ):
        return False
    if any(err != "trial_limit" for err in unresolved_failed_tools.values()):
        return False
    if not _is_clean_trial_candidate(best_cand) or not _is_clean_trial_candidate(latest_cand):
        return False
    for entry in trial_history:
        failed = (entry.get("metrics_delta") or {}).get("failed_checks") or ()
        if "detail_requires_100pct" in failed and not inspected_100pct:
            return False
        if "ca_requires_100pct" in failed and not inspected_corner_100pct:
            return False
    return True
