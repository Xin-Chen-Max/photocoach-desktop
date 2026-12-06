"""Bounded local trace logging and optional OpenTelemetry span export."""
from __future__ import annotations

from html import escape
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

import numpy as np


_FORBIDDEN_TRACE_KEYS = frozenset({
    "photo_id",
    "photoid",
    "session_id",
    "sessionid",
    "request_id",
    "requestid",
    "source_path",
    "sourcepath",
    "source_file",
    "file_path",
    "raw_path",
    "path",
    "api_key",
    "apikey",
    "authorization",
    "x-goog-api-key",
    "token",
    "access_token",
    "auth_token",
    "secret",
    "secret_key",
    "credential",
    "password",
    "thinking",
    "raw_thinking",
    "thought",
    "thoughts",
    "reasoning",
    "reasoning_content",
})
_AUTHORIZATION_PATTERN = re.compile(
    r"(?i)(\bauthorization\s*[:=]\s*(?:(?:Basic|Bearer|Token|ApiKey)\s+)?)(?!(?:(?:Basic|Bearer|Token|ApiKey)\s+)?\[redacted(?:-[a-z]+)?\](?=$|[\s\"'&,;)}\]]))(?:\"[^\"\r\n]+\"|'[^'\r\n]+'|[^\s\"'&,;)}\]]+)"
)
_SECRET_KV_PATTERN = re.compile(
    r"(?i)(\b(?:api_key|apikey|access_token|auth_token|token|secret_key|secret|credential|password|x-goog-api-key)\s*[:=]\s*|(?<=[?&])key=)(?!\[redacted(?:-[a-z]+)?\](?=$|[\s\"'&,;)}\]]))(?:\"[^\"\r\n]+\"|'[^'\r\n]+'|[^\s\"'&,;)}\]]+)"
)
_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{12,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}(?=$|[\s\"'<>,;)\]])"),
)
_FULL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<=\")(?:[A-Za-z]:[\\/]|\\\\[^\s\\/:\"'<>|]+[\\/]|/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/|~/)[^\"\r\n]+(?=\")"),
    re.compile(r"(?<=')(?:[A-Za-z]:[\\/]|\\\\[^\s\\/:\"'<>|]+[\\/]|/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/|~/)[^'\r\n]+(?=')"),
    re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|\\\\[^\s\\/:\"'<>|]+[\\/])[^\r\n:\"'<>|]{0,220}?\.[A-Za-z0-9]{1,12}(?=$|[\s\"')\],;:.!?])"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/[^\r\n:\"'<>|]{0,220}?\.[A-Za-z0-9]{1,12}(?=$|[\s\"')\],;:.!?])"),
    re.compile(r"(?<![A-Za-z0-9_])~/[^\r\n:\"'<>|]{0,220}?\.[A-Za-z0-9]{1,12}(?=$|[\s\"')\],;:.!?])"),
)
_FALLBACK_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|\\\\[^\s\\/:\"'<>|]+[\\/])(?:[^\r\n\\/:\"'<>|]+[\\/])*[^\s\"'<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/(?:[^\r\n\\/:\"'<>|]+/)*[^\s\"'<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_])~/(?:[^\r\n\\/:\"'<>|]+/)*[^\s\"'<>|]+"),
    re.compile(r"(?i)[^\s/\\:\"'<>|\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+\.(?:arw|nef|dng|cr2|cr3|raf|orf|rw2|photocoach)(?![A-Za-z0-9_])"),
)
_HEX_HASH_PATTERN = re.compile(r"(?i)\b[0-9a-f]{32,}\b")


def _collect_path_literals(path: Path, literals: set[str]) -> None:
    candidates: list[Path] = [path]
    candidates.extend(p for p in path.parents if len(p.parts) > 1)
    for candidate in candidates:
        raw_str = str(candidate)
        posix_str = candidate.as_posix()
        if len(raw_str) >= 4 and (
            candidate.is_absolute()
            or "/" in posix_str
            or "\\" in raw_str
            or ":" in raw_str
            or candidate.suffix.lower() in (".arw", ".nef", ".photocoach")
        ):
            literals.add(raw_str)
            literals.add(posix_str)
    if len(path.name) >= 4 and path.suffix:
        literals.add(path.name)


def forbidden_trace_literals(state: Any = None, request: Any = None) -> tuple[str, ...]:
    """Collect sensitive session literals (source paths, photo/session IDs) to redact from traces."""
    literals: set[str] = set()
    src = getattr(state, "source_path", None) if state is not None else None
    if isinstance(src, Path):
        _collect_path_literals(src, literals)
        try:
            _collect_path_literals(src.resolve(strict=False), literals)
        except (OSError, RuntimeError):
            pass
    for obj in (state, request):
        if obj is None:
            continue
        for attr in ("photo_id", "session_id"):
            ident = getattr(obj, attr, "")
            if isinstance(ident, str) and (len(ident) >= 8 or ("-" in ident and len(ident) >= 6)):
                literals.add(ident)
    return tuple(sorted(literals, key=len, reverse=True))


def sanitize_trace_value(
    value: Any,
    *,
    forbidden_literals: tuple[str, ...] = (),
    depth: int = 0,
) -> Any:
    """Recursively redact paths/hashes/secrets and normalize scalars into strict JSON-safe primitives."""
    if depth >= 24 and isinstance(value, (dict, list, tuple)):
        return "[truncated]"
    if depth > 24:
        return "[truncated]"
    if value is None or isinstance(value, (bool, np.bool_)):
        return None if value is None else bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if type(value) is int:
        return value
    if isinstance(value, (float, np.floating)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, Path):
        return "[redacted-path]"
    if isinstance(value, str):
        cleaned = re.sub(r"[\ud800-\udfff]", "\ufffd", value)
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", cleaned)
        cleaned = _AUTHORIZATION_PATTERN.sub(lambda m: m.group(1) + "[redacted-key]", cleaned)
        cleaned = _SECRET_KV_PATTERN.sub(lambda m: m.group(1) + "[redacted-key]", cleaned)
        for pattern in _KEY_PATTERNS:
            cleaned = pattern.sub("[redacted-key]", cleaned)
        for pattern in _FULL_PATH_PATTERNS:
            cleaned = pattern.sub("[redacted-path]", cleaned)
        for lit in forbidden_literals:
            if lit:
                cleaned = re.sub(re.escape(lit), "[redacted]", cleaned, flags=re.IGNORECASE)
        for pattern in _FALLBACK_PATH_PATTERNS:
            cleaned = pattern.sub("[redacted-path]", cleaned)
        cleaned = _HEX_HASH_PATTERN.sub("[redacted]", cleaned)
        return cleaned[:500]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key_str = str(raw_key)
            if key_str.strip().lower() in _FORBIDDEN_TRACE_KEYS:
                continue
            clean_key = sanitize_trace_value(key_str, forbidden_literals=forbidden_literals, depth=depth + 1)
            out[str(clean_key)] = sanitize_trace_value(raw_val, forbidden_literals=forbidden_literals, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [sanitize_trace_value(item, forbidden_literals=forbidden_literals, depth=depth + 1) for item in value]
    return sanitize_trace_value(str(value), forbidden_literals=forbidden_literals, depth=depth + 1)


def _sanitize_value(value: Any) -> Any:
    return sanitize_trace_value(value)


_VALID_CLIP_KINDS = frozenset(("none", "single_channel", "dual_channel", "neutral_blowout"))
_CLIPPING_GROUNDING_INT_KEYS = (
    "chromatic_only_trials",
    "neutral_blowout_trials",
    "roi_blowout_trials",
)
_CLIPPING_GROUNDING_FLOAT_KEYS = (
    "whole_white_percent",
    "whole_all_white_percent",
    "roi_white_percent",
    "roi_all_white_percent",
)
_CLIPPING_GROUNDING_STR_KEYS = (
    "whole_clip_kind",
    "roi_clip_kind",
    "final_trial_clip_kind",
)
_COMPACTION_SUMMARY_INT_KEYS = (
    "turns_compacted",
    "total_tokens_saved",
    "total_images_evicted",
    "total_payloads_compacted",
    "max_images_before_compaction",
    "max_images_after_compaction",
    "max_est_tokens_after_compaction",
)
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
_OLLAMA_SUMMARY_INT_KEYS = (
    "max_num_ctx",
    "turns_with_tool_calls",
    "total_tool_calls",
    "blocked_tool_calls",
    "prose_turns",
    "thinking_turns",
    "aborted_turns",
    "ctx_step_ups",
    "capped_turns",
    "min_headroom_tokens",
)
_OLLAMA_SUMMARY_FLOAT_KEYS = (
    "total_eval_ms",
    "total_load_ms",
    "total_prompt_eval_ms",
    "max_utilization_pct",
)
_FAULT_RECOVERY_INT_KEYS = (
    "schema_drifts_recovered",
    "repeated_tool_calls_blocked",
    "mask_bounds_rejected",
    "mask_coercions",
    "oscillations_detected",
)
_TURN_COMPACTION_INT_KEYS = (
    "before_est_tokens",
    "after_est_tokens",
    "tokens_saved",
    "before_images",
    "after_images",
    "images_evicted",
    "payloads_compacted",
)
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
_TURN_OLLAMA_INT_KEYS = (
    "num_ctx",
    "num_predict",
    "payload_images",
    "thinking_chars",
    "est_system_tokens",
    "est_text_tokens",
    "est_image_tokens",
    "est_tool_schema_tokens",
    "est_format_schema_tokens",
    "est_prompt_tokens",
    "est_total_tokens",
    "headroom_tokens",
    "overflow_tokens",
    "ctx_step_index",
)
_TURN_OLLAMA_FLOAT_KEYS = (
    "total_duration_ms",
    "load_duration_ms",
    "prompt_eval_duration_ms",
    "eval_duration_ms",
    "eval_tok_per_sec",
    "utilization_pct",
)


def _safe_nonneg_int(value: Any, default: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        return default
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        return min(iv, 1_000_000_000_000) if iv >= 0 else default
    if isinstance(value, (float, np.floating)):
        num = float(value)
        if math.isfinite(num) and 0.0 <= num <= 1e12 and num.is_integer():
            return int(num)
    return default


def _safe_opt_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        return min(iv, 1_000_000_000_000) if iv >= 0 else None
    if isinstance(value, (float, np.floating)):
        num = float(value)
        if math.isfinite(num) and 0.0 <= num <= 1e12 and num.is_integer():
            return int(num)
    return None


def _safe_opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            num = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if math.isfinite(num) and num >= 0.0:
            return round(num, 2)
    return None


def _safe_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return False


def _clean_bounded_str(value: Any, limit: int) -> str:
    if value is None:
        return ""
    cleaned = sanitize_trace_value(str(value))
    return str(cleaned)[:limit]


def _allowlist_dict(
    raw: Any,
    *,
    int_keys: tuple[str, ...] = (),
    float_keys: tuple[str, ...] = (),
    bool_keys: tuple[str, ...] = (),
    str_keys: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for key in int_keys:
        if key in raw:
            val = _safe_opt_nonneg_int(raw[key])
            if val is not None:
                out[key] = val
    for key in float_keys:
        if key in raw:
            val = _safe_opt_float(raw[key])
            if val is not None:
                out[key] = val
    for key in bool_keys:
        if key in raw:
            out[key] = _safe_bool(raw[key])
    for key in str_keys:
        if key in raw and raw[key] is not None:
            out[key] = _clean_bounded_str(raw[key], 120)
    return out


def _sanitize_per_turn_diagnostics(raw_turns: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_turns, (list, tuple)):
        return []
    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_turns[:16]):
        if not isinstance(item, dict):
            continue
        turn_num = _safe_opt_nonneg_int(item.get("turn"))
        if turn_num is None or turn_num < 1:
            turn_num = idx + 1
        tools_clean: list[dict[str, Any]] = []
        raw_tools = item.get("tool_calls")
        if isinstance(raw_tools, (list, tuple)):
            for tc in raw_tools[:12]:
                if not isinstance(tc, dict):
                    continue
                tool_row = {
                    "name": _clean_bounded_str(tc.get("name"), 64),
                    "ok": _safe_bool(tc.get("ok")),
                    "error": _clean_bounded_str(tc.get("error"), 80),
                    "images_returned": _safe_nonneg_int(tc.get("images_returned")),
                    "duration_ms": _safe_opt_float(tc.get("duration_ms")) or 0.0,
                }
                for key in ("validation_field", "validation_reason"):
                    if tc.get(key):
                        tool_row[key] = _clean_bounded_str(tc[key], 100)
                tools_clean.append(tool_row)
        entry: dict[str, Any] = {
            "turn": turn_num,
            "status": _clean_bounded_str(item.get("status"), 32),
            "force_final": _safe_bool(item.get("force_final")),
            "input_tokens": _safe_opt_nonneg_int(item.get("input_tokens")),
            "output_tokens": _safe_opt_nonneg_int(item.get("output_tokens")),
            "retries": _safe_nonneg_int(item.get("retries")),
            "tool_calls": tools_clean,
        }
        payload_bytes = _safe_opt_nonneg_int(item.get("payload_bytes"))
        if payload_bytes is not None:
            entry["payload_bytes"] = payload_bytes
        if item.get("error"):
            entry["error"] = _clean_bounded_str(item.get("error"), 200)
        comp = _allowlist_dict(
            item.get("compaction"),
            int_keys=_TURN_COMPACTION_INT_KEYS,
            bool_keys=("compactor_enabled", "applied"),
        )
        if comp is not None:
            entry["compaction"] = comp
        tb = _allowlist_dict(
            item.get("token_budget"),
            int_keys=_TURN_TOKEN_BUDGET_INT_KEYS,
            float_keys=("utilization_pct",),
            bool_keys=("capped_at_max_ctx",),
        )
        if tb is not None:
            if "utilization_pct" in tb:
                tb["utilization_pct"] = min(999.9, tb["utilization_pct"])
            entry["token_budget"] = tb
        ol = _allowlist_dict(
            item.get("ollama"),
            int_keys=_TURN_OLLAMA_INT_KEYS,
            float_keys=_TURN_OLLAMA_FLOAT_KEYS,
            bool_keys=("think_disabled", "thinking_present", "capped_at_max_ctx"),
            str_keys=("done_reason",),
        )
        if ol is not None:
            entry["ollama"] = ol
        cleaned.append(entry)
    return cleaned


def summarize_trace_diagnostics(record: dict[str, Any]) -> dict[str, Any]:
    """Summarize sanitized run diagnostics, remaining backwards-compatible with legacy records."""
    if not isinstance(record, dict):
        raise ValueError("Trace record must be a dict.")
    diag = record.get("diagnostics") if isinstance(record.get("diagnostics"), dict) else None
    if diag is not None:
        raw_per_turn = diag.get("per_turn")
        raw_compaction = diag.get("compaction_summary")
        raw_tb = diag.get("token_budget_summary")
        raw_ollama = diag.get("ollama_summary")
        raw_fault = diag.get("fault_recovery")
        raw_tg = diag.get("trajectory_guard")
        raw_cg = diag.get("clipping_grounding")
    else:
        raw_per_turn = record.get("per_turn")
        raw_compaction = record.get("compaction")
        raw_tb = record.get("token_budget")
        raw_ollama = record.get("ollama")
        raw_fault = record.get("fault_recovery")
        raw_tg = record.get("trajectory_guard")
        raw_cg = record.get("clipping_grounding")

    per_turn = _sanitize_per_turn_diagnostics(raw_per_turn)
    compaction = _allowlist_dict(raw_compaction, int_keys=_COMPACTION_SUMMARY_INT_KEYS)
    token_budget = _allowlist_dict(
        raw_tb,
        int_keys=_TOKEN_BUDGET_SUMMARY_INT_KEYS,
        float_keys=("max_utilization_pct",),
    )
    if token_budget is not None and "max_utilization_pct" in token_budget:
        token_budget["max_utilization_pct"] = min(999.9, token_budget["max_utilization_pct"])
    ollama = _allowlist_dict(
        raw_ollama,
        int_keys=_OLLAMA_SUMMARY_INT_KEYS,
        float_keys=_OLLAMA_SUMMARY_FLOAT_KEYS,
    )
    fault_recovery = _allowlist_dict(
        raw_fault,
        int_keys=_FAULT_RECOVERY_INT_KEYS,
        str_keys=("forced_final_reason",),
    )
    if fault_recovery is not None and isinstance(raw_fault, dict):
        raw_kinds = raw_fault.get("schema_drift_kinds")
        if isinstance(raw_kinds, (list, tuple)):
            fault_recovery["schema_drift_kinds"] = [
                _clean_bounded_str(k, 48)
                for k in raw_kinds[:8]
                if isinstance(k, str) and k.strip()
            ]
    trajectory_guard = _allowlist_dict(
        raw_tg,
        int_keys=("snapshots_analyzed", "style_profile_samples", "guard_triggers", "style_drift_triggers"),
        bool_keys=("trajectory_active", "style_profile_active", "final_within_guard"),
        str_keys=("trajectory_risk",),
    )
    if trajectory_guard is not None and isinstance(raw_tg, dict):
        risk = str(trajectory_guard.get("trajectory_risk") or "")
        trajectory_guard["trajectory_risk"] = risk if risk in ("low", "moderate", "high") else "low"
        for lkey in ("overcooking_violations", "reversal_violations", "style_drift_parameters"):
            raw_list = raw_tg.get(lkey)
            if isinstance(raw_list, (list, tuple)):
                trajectory_guard[lkey] = [
                    _clean_bounded_str(item, 64)
                    for item in raw_list[:8]
                    if isinstance(item, str) and item.strip()
                ]
    clipping_grounding = _allowlist_dict(
        raw_cg,
        int_keys=_CLIPPING_GROUNDING_INT_KEYS,
        float_keys=_CLIPPING_GROUNDING_FLOAT_KEYS,
        str_keys=_CLIPPING_GROUNDING_STR_KEYS,
    )
    if clipping_grounding is not None:
        for fkey in _CLIPPING_GROUNDING_FLOAT_KEYS:
            if fkey in clipping_grounding:
                clipping_grounding[fkey] = min(100.0, clipping_grounding[fkey])
        wk = str(clipping_grounding.get("whole_clip_kind") or "")
        clipping_grounding["whole_clip_kind"] = wk if wk in _VALID_CLIP_KINDS else "none"
        for opt_kind in ("roi_clip_kind", "final_trial_clip_kind"):
            if opt_kind in clipping_grounding:
                val = str(clipping_grounding[opt_kind] or "")
                if val in _VALID_CLIP_KINDS:
                    clipping_grounding[opt_kind] = val
                else:
                    clipping_grounding.pop(opt_kind, None)
    summary = {
        "run_id": _clean_bounded_str(record.get("run_id"), 64),
        "protocol": _clean_bounded_str(record.get("protocol"), 32),
        "model": _clean_bounded_str(record.get("model"), 96),
        "turns_used": _safe_nonneg_int(record.get("turns_used")),
        "tool_calls_used": _safe_nonneg_int(record.get("tool_calls_used")),
        "trial_renders_used": _safe_nonneg_int(record.get("trial_renders_used")),
        "total_input_tokens": _safe_opt_nonneg_int(record.get("total_input_tokens")),
        "total_output_tokens": _safe_opt_nonneg_int(record.get("total_output_tokens")),
        "aborted_reason": _clean_bounded_str(record.get("aborted_reason"), 200),
        "decision": _clean_bounded_str(record.get("decision"), 32),
        "can_apply": _safe_bool(record.get("can_apply")),
        "per_turn_count": len(per_turn),
        "compaction": compaction,
        "token_budget": token_budget,
        "ollama": ollama,
        "fault_recovery": fault_recovery,
        "trajectory_guard": trajectory_guard,
        "clipping_grounding": clipping_grounding,
        "per_turn": per_turn,
    }
    sanitized = sanitize_trace_value(summary)
    assert isinstance(sanitized, dict)
    return sanitized


class TraceStore:
    """Bounded local JSON trace store with automatic oldest-file rotation."""

    def __init__(self, directory: Path | None = None, *, max_files: int = 50,
                 max_total_bytes: int = 5 * 1024 * 1024) -> None:
        if directory is None:
            from .settings import SettingsStore
            directory = SettingsStore().path.parent / "traces"
        self.directory = Path(directory)
        self.max_files = max(1, int(max_files))
        self.max_total_bytes = max(1024, int(max_total_bytes))

    def record_run(
        self,
        run_id: str,
        record: dict[str, Any],
        *,
        forbidden_literals: tuple[str, ...] = (),
    ) -> Path | None:
        cleaned_id = sanitize_trace_value(str(run_id), forbidden_literals=forbidden_literals)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(cleaned_id))[:48] or "run"
        sanitized = sanitize_trace_value(dict(record), forbidden_literals=forbidden_literals)
        if not isinstance(sanitized, dict):
            sanitized = {}
        sanitized["run_id"] = safe_id
        raw = (json.dumps(sanitized, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
        if len(raw) > self.max_total_bytes // 2:
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime)
        idx = len(existing) + 1
        target = self.directory / f"trace-{idx:05d}-{safe_id}.json"
        while target.exists():
            idx += 1
            target = self.directory / f"trace-{idx:05d}-{safe_id}.json"
        fd, name = tempfile.mkstemp(prefix=".photocoach-trace-", suffix=".tmp", dir=self.directory)
        tmp = Path(name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        self._prune()
        return target

    def _prune(self) -> None:
        files = sorted(self.directory.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name))
        total = sum(p.stat().st_size for p in files)
        while files and (len(files) > self.max_files or total > self.max_total_bytes):
            victim = files.pop(0)
            try:
                size = victim.stat().st_size
                victim.unlink(missing_ok=True)
                total -= size
            except OSError:
                break

    def load_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        max_count = max(0, int(limit))
        if max_count == 0 or not self.directory.is_dir():
            return []
        max_file_bytes = max(1024, self.max_total_bytes)
        candidates: list[tuple[float, str, Path]] = []
        try:
            for entry in self.directory.glob("*.json"):
                try:
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    st = entry.stat()
                    if st.st_size <= max_file_bytes:
                        candidates.append((st.st_mtime, entry.name, entry))
                except OSError:
                    continue
        except OSError:
            return []
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        records: list[dict[str, Any]] = []
        for _, _, path in candidates:
            if len(records) >= max_count:
                break
            try:
                with path.open("rb") as stream:
                    raw = stream.read(max_file_bytes + 1)
                if len(raw) > max_file_bytes:
                    continue
                doc = json.loads(raw.decode("utf-8"))
                if isinstance(doc, dict):
                    records.append(doc)
            except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
                continue
        return records

    def load_recent_diagnostics(self, limit: int = 10) -> list[dict[str, Any]]:
        """Load recent trace records as sanitized, allowlisted diagnostic summaries."""
        summaries: list[dict[str, Any]] = []
        for doc in self.load_recent(limit=limit):
            try:
                summaries.append(summarize_trace_diagnostics(doc))
            except (ValueError, TypeError, OverflowError, RecursionError):
                continue
        return summaries


def _normalize_diagnostic_items(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if records is None:
        return normalized
    for item in records:
        if not isinstance(item, dict):
            continue
        try:
            normalized.append(summarize_trace_diagnostics(item))
        except (ValueError, TypeError):
            continue
    return normalized


def _decision_label(decision: str, zh: bool) -> str:
    labels = {
        "recommend": ("Recommend", "建议试调"),
        "stop": ("Stop", "停止调整"),
        "inspect": ("Inspect", "先检查"),
        "clarify": ("Clarify", "澄清目标"),
        "legacy": ("Legacy", "旧版"),
    }
    pair = labels.get(decision)
    if pair:
        return pair[1] if zh else pair[0]
    return decision or ("Unknown" if not zh else "未知")


def _status_label(status: str, zh: bool) -> str:
    labels = {
        "tool_calls": ("tools", "工具调用"),
        "final": ("final", "最终建议"),
        "prose": ("prose retry", "纯文本重试"),
        "verification_blocked": ("verification blocked", "校验拦截"),
        "aborted": ("aborted", "提前中止"),
    }
    pair = labels.get(status)
    if pair:
        return pair[1] if zh else pair[0]
    return status or ("step" if not zh else "步骤")


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _format_run_lines(summary: dict[str, Any], index: int, *, zh: bool) -> tuple[str, str, list[str]]:
    proto = str(summary.get("protocol") or ("unknown" if not zh else "未知"))
    model = str(summary.get("model") or ("unspecified" if not zh else "未指定模型"))
    run_id = str(summary.get("run_id") or "")
    decision = _decision_label(str(summary.get("decision") or ""), zh)
    can_apply = bool(summary.get("can_apply"))
    if can_apply:
        verify_label = "可应用" if zh else "Apply ready"
    elif summary.get("decision") == "recommend":
        verify_label = "未通过校验" if zh else "Held"
    else:
        verify_label = "仅建议" if zh else "Advisory"

    turns_used = int(summary.get("turns_used") or 0)
    tools_used = int(summary.get("tool_calls_used") or 0)
    trials_used = int(summary.get("trial_renders_used") or 0)
    in_tok = summary.get("total_input_tokens")
    out_tok = summary.get("total_output_tokens")

    if zh:
        header = f"#{index} · {proto} · {model}" + (f" · {run_id}" if run_id else "")
        if in_tok is not None and out_tok is not None:
            tok_part = f" · Token {in_tok}/{out_tok}"
        elif in_tok is not None:
            tok_part = f" · 输入 Token {in_tok}"
        elif out_tok is not None:
            tok_part = f" · 输出 Token {out_tok}"
        else:
            tok_part = ""
        overview = (
            f"决策：{decision}（{verify_label}） · {turns_used} 轮 · "
            f"{tools_used} 次工具 · {trials_used} 次试调{tok_part}"
        )
    else:
        header = f"#{index} · {proto} · {model}" + (f" · {run_id}" if run_id else "")
        if in_tok is not None and out_tok is not None:
            tok_part = f" · tokens {in_tok}/{out_tok}"
        elif in_tok is not None:
            tok_part = f" · tokens {in_tok} in"
        elif out_tok is not None:
            tok_part = f" · tokens {out_tok} out"
        else:
            tok_part = ""
        overview = (
            f"Decision: {decision} ({verify_label}) · {_plural(turns_used, 'turn')} · "
            f"{_plural(tools_used, 'tool')} · {_plural(trials_used, 'trial')}{tok_part}"
        )

    lines: list[str] = [overview]
    aborted = str(summary.get("aborted_reason") or "").strip()
    if aborted:
        lines.append((f"中止原因：{aborted}" if zh else f"Aborted: {aborted}"))

    comp = summary.get("compaction")
    if isinstance(comp, dict) and comp:
        turns_c = comp.get("turns_compacted", 0)
        tok_saved = comp.get("total_tokens_saved", 0)
        imgs_evicted = comp.get("total_images_evicted", 0)
        payloads_c = comp.get("total_payloads_compacted", 0)
        max_b = comp.get("max_images_before_compaction")
        max_a = comp.get("max_images_after_compaction")
        max_est = comp.get("max_est_tokens_after_compaction")
        if zh:
            comp_str = f"上下文压缩：{turns_c} 轮触发 · 节省约 {tok_saved} tokens · 清理 {imgs_evicted} 张图"
            if payloads_c:
                comp_str += f" · 摘要 {payloads_c} 条负载"
            if max_b is not None and max_a is not None:
                comp_str += f"（图像峰值 {max_b} → {max_a}" + (f"，最高约 {max_est} tokens" if max_est is not None else "") + "）"
        else:
            comp_str = (
                f"Compaction: {_plural(turns_c, 'compacted turn')} · saved {tok_saved} est. tokens · "
                f"evicted {_plural(imgs_evicted, 'image')}"
            )
            if payloads_c:
                comp_str += f" · summarized {_plural(payloads_c, 'payload')}"
            if max_b is not None and max_a is not None:
                comp_str += f" (peak images {max_b} -> {max_a}" + (f", max {max_est} est. tokens" if max_est is not None else "") + ")"
        lines.append(comp_str)

    tb_sum = summary.get("token_budget")
    if isinstance(tb_sum, dict) and tb_sum:
        tb_parts: list[str] = []
        peak_tot = tb_sum.get("peak_estimated_total_tokens")
        max_lim = tb_sum.get("max_context_limit")
        max_util = tb_sum.get("max_utilization_pct")
        if peak_tot is not None and max_lim is not None:
            util_txt = (
                f" · 最高占用 {max_util:.1f}%"
                if zh
                else f" · max util {max_util:.1f}%"
            ) if max_util is not None else ""
            tb_parts.append(
                f"峰值 {peak_tot}/{max_lim} tokens{util_txt}"
                if zh
                else f"peak {peak_tot}/{max_lim} est. tokens{util_txt}"
            )
        p_txt = tb_sum.get("peak_text_tokens")
        p_img = tb_sum.get("peak_image_tokens")
        p_tool = tb_sum.get("peak_tool_schema_tokens")
        p_fmt = tb_sum.get("peak_format_schema_tokens")
        split_bits: list[str] = []
        if p_txt is not None:
            split_bits.append(f"{'文本' if zh else 'text'} {p_txt}")
        if p_img is not None:
            split_bits.append(f"{'图像' if zh else 'img'} {p_img}")
        if p_tool:
            split_bits.append(f"{'工具' if zh else 'tools'} {p_tool}")
        if p_fmt:
            split_bits.append(f"{'格式' if zh else 'schema'} {p_fmt}")
        if split_bits:
            tb_parts.append("/".join(split_bits))
        min_hr = tb_sum.get("min_headroom_tokens")
        if min_hr is not None:
            tb_parts.append(f"{'最小余量' if zh else 'min headroom'}={min_hr}")
        if tb_sum.get("capped_turns"):
            tb_parts.append(f"{'触及上限轮次' if zh else 'capped turns'}={tb_sum['capped_turns']}")
        if tb_parts:
            lines.append(("上下文预算：" if zh else "Context budget: ") + " · ".join(tb_parts))

    ollama = summary.get("ollama")
    if isinstance(ollama, dict) and ollama:
        parts: list[str] = []
        if "max_num_ctx" in ollama:
            parts.append(f"max num_ctx={ollama['max_num_ctx']}")
        if "ctx_step_ups" in ollama and ollama["ctx_step_ups"]:
            parts.append(f"{'扩容轮次' if zh else 'step-ups'}={ollama['ctx_step_ups']}")
        if "min_headroom_tokens" in ollama and not (
            isinstance(tb_sum, dict) and tb_sum.get("min_headroom_tokens") is not None
        ):
            parts.append(f"{'最小余量' if zh else 'min headroom'}={ollama['min_headroom_tokens']}")
        if "thinking_turns" in ollama:
            parts.append(f"{'推理轮次' if zh else 'thinking turns'}={ollama['thinking_turns']}")
        if "total_tool_calls" in ollama or "blocked_tool_calls" in ollama:
            blk = ollama.get("blocked_tool_calls", 0)
            tot = ollama.get("total_tool_calls", 0)
            parts.append(f"{'拦截工具' if zh else 'blocked tools'}={blk}/{tot}")
        if "total_eval_ms" in ollama:
            parts.append(f"eval={ollama['total_eval_ms']}ms")
        if "total_prompt_eval_ms" in ollama:
            parts.append(f"prompt={ollama['total_prompt_eval_ms']}ms")
        if "total_load_ms" in ollama and ollama["total_load_ms"]:
            parts.append(f"load={ollama['total_load_ms']}ms")
        if parts:
            lines.append(("Ollama 汇总：" if zh else "Ollama summary: ") + " · ".join(parts))

    fr = summary.get("fault_recovery")
    if isinstance(fr, dict) and fr:
        fr_parts: list[str] = []
        if fr.get("schema_drifts_recovered", 0) > 0:
            fr_parts.append(f"{'协议容错' if zh else 'schema drift'}={fr['schema_drifts_recovered']}")
        if fr.get("repeated_tool_calls_blocked", 0) > 0:
            fr_parts.append(f"{'重复拦截' if zh else 'repeats blocked'}={fr['repeated_tool_calls_blocked']}")
        if fr.get("mask_bounds_rejected", 0) > 0:
            fr_parts.append(f"{'蒙版越界拦截' if zh else 'mask bounds'}={fr['mask_bounds_rejected']}")
        if fr.get("mask_coercions", 0) > 0:
            fr_parts.append(f"{'蒙版修正' if zh else 'mask coerced'}={fr['mask_coercions']}")
        if fr.get("oscillations_detected", 0) > 0:
            fr_parts.append(f"{'振荡收敛' if zh else 'oscillations'}={fr['oscillations_detected']}")
        if fr.get("forced_final_reason"):
            reason_raw = str(fr["forced_final_reason"])
            reason_map = {
                "parameter_oscillation": ("parameter oscillation", "参数振荡"),
                "stall_recovery": ("stall recovery", "停滞收敛"),
            }
            pair = reason_map.get(reason_raw)
            reason_disp = (pair[1] if zh else pair[0]) if pair else reason_raw
            fr_parts.append(f"{'强制收敛' if zh else 'forced final'}={reason_disp}")
        if fr_parts:
            lines.append(("容错自愈：" if zh else "Fault recovery: ") + " · ".join(fr_parts))

    tg = summary.get("trajectory_guard")
    if isinstance(tg, dict) and tg:
        tg_parts: list[str] = []
        risk = str(tg.get("trajectory_risk") or "low")
        risk_zh = {"low": "低", "moderate": "中", "high": "高"}.get(risk, risk)
        if tg.get("trajectory_active"):
            snaps = int(tg.get("snapshots_analyzed") or 0)
            tg_parts.append(f"风险={risk_zh}(快照 {snaps})" if zh else f"risk={risk} ({snaps} snapshots)")
        if tg.get("style_profile_active"):
            s_cnt = int(tg.get("style_profile_samples") or 0)
            tg_parts.append(f"风格基线={s_cnt}次" if zh else f"style={s_cnt} edits")
        triggers = int(tg.get("guard_triggers") or 0)
        if triggers > 0:
            tg_parts.append(f"拦截={triggers}" if zh else f"triggers={triggers}")
        within = tg.get("final_within_guard")
        if within is not None:
            tg_parts.append(("最终合规" if within else "仍含偏移") if zh else ("final=ok" if within else "final=flagged"))
        viols = list(tg.get("overcooking_violations") or ()) + list(tg.get("reversal_violations") or ()) + list(tg.get("style_drift_parameters") or ())
        if viols:
            tg_parts.append(", ".join(str(v) for v in viols[:4]))
        if tg_parts:
            lines.append(("轨迹与风格防漂移：" if zh else "Trajectory guard: ") + " · ".join(tg_parts))

    cg = summary.get("clipping_grounding")
    if isinstance(cg, dict) and cg:
        wk = str(cg.get("whole_clip_kind") or "none")
        rk = str(cg.get("roi_clip_kind") or "")
        fk = str(cg.get("final_trial_clip_kind") or "")
        c_only = int(cg.get("chromatic_only_trials") or 0)
        n_blow = int(cg.get("neutral_blowout_trials") or 0)
        r_blow = int(cg.get("roi_blowout_trials") or 0)
        if (
            wk != "none"
            or (rk and rk != "none")
            or (fk and fk != "none")
            or c_only > 0
            or n_blow > 0
            or r_blow > 0
        ):
            kind_zh = {
                "none": "无明显溢出",
                "single_channel": "单通道饱和",
                "dual_channel": "双通道溢出",
                "neutral_blowout": "三通道纯白死白",
            }
            cg_parts: list[str] = []
            w_any = cg.get("whole_white_percent")
            w_all = cg.get("whole_all_white_percent")
            if zh:
                pct_bit = (
                    f" (任一 {w_any:.1f}%, 全通道 {w_all:.1f}%)"
                    if w_any is not None and w_all is not None
                    else ""
                )
                cg_parts.append(f"全图={kind_zh.get(wk, wk)}{pct_bit}")
                if rk:
                    cg_parts.append(f"选区={kind_zh.get(rk, rk)}")
                if c_only > 0:
                    cg_parts.append(f"单通道试调={c_only}")
                if n_blow > 0:
                    cg_parts.append(f"全通道死白试调={n_blow}")
                if r_blow > 0:
                    cg_parts.append(f"选区死白试调={r_blow}")
                if fk:
                    cg_parts.append(f"终版={kind_zh.get(fk, fk)}")
                lines.append("高光溢出核验：" + " · ".join(cg_parts))
            else:
                pct_bit = (
                    f" (any {w_any:.1f}%, all {w_all:.1f}%)"
                    if w_any is not None and w_all is not None
                    else ""
                )
                cg_parts.append(f"whole={wk}{pct_bit}")
                if rk:
                    cg_parts.append(f"ROI={rk}")
                if c_only > 0:
                    cg_parts.append(f"chromatic-only trials={c_only}")
                if n_blow > 0:
                    cg_parts.append(f"neutral-blowout trials={n_blow}")
                if r_blow > 0:
                    cg_parts.append(f"ROI-blowout trials={r_blow}")
                if fk:
                    cg_parts.append(f"final={fk}")
                lines.append("Clipping grounding: " + " · ".join(cg_parts))

    per_turn = summary.get("per_turn") or []
    if not per_turn:
        if turns_used == 0 or aborted:
            lines.append("无分轮次明细记录。" if zh else "No per-turn details recorded.")
        else:
            lines.append("旧版运行记录（无分轮次诊断）。" if zh else "Legacy trace record (no per-turn breakdown).")
        return header, overview, lines

    for t in per_turn:
        t_num = t.get("turn", 0)
        t_status = _status_label(str(t.get("status") or ""), zh)
        t_parts: list[str] = [f"第 {t_num} 轮 · {t_status}" if zh else f"Turn {t_num} · {t_status}"]
        if t.get("force_final"):
            t_parts.append("强制收敛" if zh else "force_final")
        t_in = t.get("input_tokens")
        t_out = t.get("output_tokens")
        if t_in is not None and t_out is not None:
            t_parts.append(f"tok {t_in}/{t_out}")
        elif t_in is not None:
            t_parts.append(f"tok {t_in}in")
        elif t_out is not None:
            t_parts.append(f"tok {t_out}out")
        t_bytes = t.get("payload_bytes")
        if t_bytes is not None:
            try:
                t_parts.append(f"{float(t_bytes) / 1024.0:.1f}KB")
            except (OverflowError, TypeError, ValueError):
                pass

        tool_rows = t.get("tool_calls") or []
        if tool_rows:
            t_desc = []
            for tc in tool_rows:
                tname = str(tc.get("name") or "tool")
                flag = "ok" if tc.get("ok") else (str(tc.get("error") or "blocked"))
                dur = tc.get("duration_ms")
                dur_txt = f" {dur:.0f}ms" if dur else ""
                validation = " ".join(str(tc[key]) for key in ("validation_field", "validation_reason") if tc.get(key))
                diag = f" · {validation}" if validation else ""
                t_desc.append(f"{tname}[{flag}{diag}{dur_txt}]")
            t_parts.append(("工具: " if zh else "tools: ") + ", ".join(t_desc))

        t_comp = t.get("compaction")
        if isinstance(t_comp, dict) and t_comp.get("applied"):
            p_bit = (
                f"/-{t_comp.get('payloads_compacted', 0)}pay"
                if t_comp.get("payloads_compacted")
                else ""
            )
            t_parts.append(
                f"{'压缩' if zh else 'compacted'} -{t_comp.get('tokens_saved', 0)}tok/-{t_comp.get('images_evicted', 0)}img{p_bit}"
            )

        t_tb = t.get("token_budget")
        if isinstance(t_tb, dict) and t_tb:
            tb_bits: list[str] = []
            txt_sum = (t_tb.get("system_tokens") or 0) + (t_tb.get("text_tokens") or 0)
            if "system_tokens" in t_tb or "text_tokens" in t_tb:
                tb_bits.append(f"{'文本' if zh else 'txt'}={txt_sum}")
            if "image_tokens" in t_tb:
                tb_bits.append(f"{'图像' if zh else 'img'}={t_tb['image_tokens']}")
            if t_tb.get("tool_schema_tokens"):
                tb_bits.append(f"{'工具' if zh else 'tools'}={t_tb['tool_schema_tokens']}")
            elif t_tb.get("format_schema_tokens"):
                tb_bits.append(f"{'格式' if zh else 'schema'}={t_tb['format_schema_tokens']}")
            if "headroom_tokens" in t_tb:
                tb_bits.append(f"{'余量' if zh else 'headroom'}={t_tb['headroom_tokens']}")
            if tb_bits:
                t_parts.append(("预算(" if zh else "budget(") + ", ".join(tb_bits) + ")")

        t_ol = t.get("ollama")
        if isinstance(t_ol, dict) and t_ol:
            ol_bits: list[str] = []
            if "num_ctx" in t_ol:
                ol_bits.append(f"ctx={t_ol['num_ctx']}")
            if "payload_images" in t_ol:
                ol_bits.append(f"imgs={t_ol['payload_images']}")
            if t_ol.get("done_reason"):
                ol_bits.append(f"done={t_ol['done_reason']}")
            if t_ol.get("think_disabled"):
                ol_bits.append("think=off")
            elif t_ol.get("thinking_present"):
                ol_bits.append(f"think=on({t_ol.get('thinking_chars', 0)}ch)")
            if "eval_duration_ms" in t_ol:
                ol_bits.append(f"eval={t_ol['eval_duration_ms']}ms")
            if "eval_tok_per_sec" in t_ol:
                ol_bits.append(f"{t_ol['eval_tok_per_sec']} tok/s")
            if ol_bits:
                t_parts.append("ollama(" + ", ".join(ol_bits) + ")")

        if t.get("error"):
            t_parts.append(f"{'错误' if zh else 'err'}: {t['error']}")

        lines.append("  • " + " · ".join(t_parts))

    return header, overview, lines


def format_run_diagnostics_text(records: Iterable[dict[str, Any]], *, zh: bool = False) -> str:
    """Format sanitized recent Agent v2 run diagnostics as plain EN/ZH text."""
    runs = _normalize_diagnostic_items(records)
    if not runs:
        return (
            "暂无本地智能体 v2 运行诊断记录。\n"
            "触发一次 AI 教练分析后，可在此查看脱敏后的分轮次 Ollama、Token 与上下文压缩诊断。"
            "本地轨迹绝不记录文件路径、API 密钥或原始推理文本。"
            if zh
            else "No local Agent v2 run diagnostics recorded yet.\n"
            "Run an AI Coach analysis to inspect sanitized per-turn Ollama, token, and context compaction diagnostics. "
            "File paths, API keys, and raw model thinking text are never stored."
        )
    heading = (
        f"最近智能体 v2 运行诊断（共 {len(runs)} 条 · 已脱敏路径/密钥/原始推理）"
        if zh
        else f"Recent Agent v2 Run Diagnostics ({len(runs)} runs · paths, keys & raw thinking redacted)"
    )
    sections: list[str] = [heading]
    for idx, run in enumerate(runs, 1):
        header, _, lines = _format_run_lines(run, idx, zh=zh)
        sections.append("\n".join([header, *lines]))
    return "\n\n".join(sections)


def format_run_diagnostics_html(records: Iterable[dict[str, Any]], *, zh: bool = False) -> str:
    """Format sanitized recent Agent v2 run diagnostics as darkroom-styled safe HTML."""
    runs = _normalize_diagnostic_items(records)
    if not runs:
        empty_msg = (
            "暂无本地智能体 v2 运行诊断记录。触发一次 AI 教练分析后，可在此查看脱敏后的分轮次 Ollama、Token 与上下文压缩诊断；文件路径、API 密钥与原始推理文本绝不写入本地诊断。"
            if zh
            else "No local Agent v2 run diagnostics recorded yet. Run an AI Coach analysis to inspect sanitized per-turn Ollama, token, and context compaction diagnostics; file paths, API keys, and raw model thinking text are never stored."
        )
        return (
            '<style>body, p { color:#e4e4e4; margin:3px 0 6px; }</style>'
            f'<p style="color:#bcbcbc;">{escape(empty_msg, quote=True)}</p>'
        )

    heading = (
        f"最近智能体 v2 运行诊断（{len(runs)} 条 · 已脱敏路径、密钥与原始推理）"
        if zh
        else f"Recent Agent v2 Run Diagnostics ({len(runs)} runs · paths, keys & raw thinking redacted)"
    )
    blocks: list[str] = [
        '<style>body, p { color:#e4e4e4; margin:2px 0 4px; font-size:12px; }</style>',
        f'<p style="color:#9fc6ff; font-size:13px;"><b>{escape(heading, quote=True)}</b></p>',
    ]
    for idx, run in enumerate(runs, 1):
        header, _, lines = _format_run_lines(run, idx, zh=zh)
        accent = "#8fd19e" if run.get("can_apply") else ("#f1c58c" if run.get("aborted_reason") else "#435266")
        row_html = [f'<p style="color:#ffffff; margin:2px 0 3px;"><b>{escape(header, quote=True)}</b></p>']
        for line in lines:
            is_turn = line.startswith("  • ")
            if is_turn:
                row_html.append(
                    f'<p style="margin:1px 0 2px 10px; color:#cccccc;">{escape(line.lstrip(), quote=True)}</p>'
                )
            elif line.startswith(("Aborted:", "中止原因：")):
                row_html.append(f'<p style="margin:2px 0; color:#f08b8b;">{escape(line, quote=True)}</p>')
            elif line.startswith(("Compaction:", "上下文压缩：", "Context budget:", "上下文预算：", "Ollama summary:", "Ollama 汇总：", "Trajectory guard:", "轨迹与风格防漂移：", "Clipping grounding:", "高光溢出核验：")):
                row_html.append(f'<p style="margin:2px 0; color:#9fc6ff;">{escape(line, quote=True)}</p>')
            else:
                row_html.append(f'<p style="margin:2px 0; color:#dcdcdc;">{escape(line, quote=True)}</p>')
        blocks.append(
            '<table border="0" cellspacing="0" cellpadding="0" style="margin:6px 0 8px 2px;">'
            '<tr>'
            f'<td width="3" bgcolor="{accent}"></td>'
            '<td style="padding-left:9px;">'
            + "".join(row_html)
            + '</td></tr></table>'
        )
    return "".join(blocks)


def export_otel_spans(
    run_id: str,
    spans: tuple[Any, ...],
    attributes: dict[str, Any] | None = None,
    *,
    forbidden_literals: tuple[str, ...] = (),
) -> bool:
    """Export agent TraceSpans via OpenTelemetry if the optional `[otel]` extra is installed."""
    try:
        from opentelemetry import trace as otel_trace  # type: ignore[import-not-found]
    except ImportError:
        return False
    tracer = otel_trace.get_tracer("photocoach.agent")
    safe_run_id = str(sanitize_trace_value(str(run_id), forbidden_literals=forbidden_literals))[:64]
    root_attrs: dict[str, Any] = {"photocoach.run_id": safe_run_id}
    if attributes:
        clean_attrs = sanitize_trace_value(attributes, forbidden_literals=forbidden_literals)
        if isinstance(clean_attrs, dict):
            for k, v in clean_attrs.items():
                if isinstance(v, (str, int, float, bool)):
                    root_attrs[f"photocoach.{k}"] = v
    with tracer.start_as_current_span("photocoach.agent.run", attributes=root_attrs):
        for span in spans:
            safe_node = str(sanitize_trace_value(str(getattr(span, "node", "") or ""), forbidden_literals=forbidden_literals))
            safe_name = str(sanitize_trace_value(str(getattr(span, "name", "") or ""), forbidden_literals=forbidden_literals))
            safe_status = str(sanitize_trace_value(str(getattr(span, "status", "") or ""), forbidden_literals=forbidden_literals))
            span_attrs: dict[str, Any] = {
                "agent.node": safe_node,
                "agent.status": safe_status,
                "agent.duration_ms": _safe_opt_float(getattr(span, "duration_ms", 0.0)) or 0.0,
            }
            if getattr(span, "input_tokens", None) is not None:
                span_attrs["llm.input_tokens"] = int(span.input_tokens)
            if getattr(span, "output_tokens", None) is not None:
                span_attrs["llm.output_tokens"] = int(span.output_tokens)
            detail = sanitize_trace_value(getattr(span, "detail", None) or {}, forbidden_literals=forbidden_literals)
            if isinstance(detail, dict):
                proto = detail.get("protocol")
                if isinstance(proto, str) and proto:
                    span_attrs["llm.protocol"] = proto
                ollama = detail.get("ollama")
                if isinstance(ollama, dict):
                    for key in ("num_ctx", "done_reason", "thinking_present", "eval_duration_ms"):
                        val = ollama.get(key)
                        if isinstance(val, (str, int, float, bool)):
                            span_attrs[f"ollama.{key}"] = val
                comp = detail.get("compaction")
                if isinstance(comp, dict):
                    for key in ("tokens_saved", "images_evicted", "payloads_compacted"):
                        val = comp.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            span_attrs[f"compaction.{key}"] = val
                tb = detail.get("token_budget")
                if isinstance(tb, dict):
                    for key in ("est_prompt_tokens", "image_tokens", "headroom_tokens", "utilization_pct"):
                        val = tb.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            span_attrs[f"budget.{key}"] = val
                for c_key in (
                    "highlight_clip_kind",
                    "roi_highlight_clip_kind",
                    "final_trial_clip_kind",
                    "white_percent",
                    "all_white_percent",
                    "roi_all_white_percent",
                    "chromatic_ceiling_only",
                    "all_channels_ceiling_delta",
                    "chromatic_only_trials",
                    "neutral_blowout_trials",
                    "roi_blowout_trials",
                ):
                    c_val = detail.get(c_key)
                    if isinstance(c_val, (str, int, float, bool)):
                        span_attrs[f"clipping.{c_key}"] = c_val
            with tracer.start_as_current_span(
                f"photocoach.agent.{safe_node or 'step'}.{safe_name or 'op'}",
                attributes=span_attrs,
            ):
                pass
    return True
