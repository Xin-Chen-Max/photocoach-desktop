"""Bounded local trace logging and optional OpenTelemetry span export."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Iterable, Literal

import numpy as np

from .i18n import localize_budget_reason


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
    re.compile(r"(?<=\")(?:[A-Za-z]:[\\/]|(?:\\\\|//)[^\s\\/:\"'<>|]+[\\/]|/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/|~/)[^\"\r\n]+(?=\")"),
    re.compile(r"(?<=')(?:[A-Za-z]:[\\/]|(?:\\\\|//)[^\s\\/:\"'<>|]+[\\/]|/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/|~/)[^'\r\n]+(?=')"),
    re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|(?:\\\\|//)[^\s\\/:\"'<>|]+[\\/])[^\r\n:\"'<>|]{0,220}\.[A-Za-z0-9]{1,12}(?=$|[\s\"')\],;!?]|[.:](?=$|[\s\"')\],;!?]))"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/[^\r\n:\"'<>|]{0,220}\.[A-Za-z0-9]{1,12}(?=$|[\s\"')\],;!?]|[.:](?=$|[\s\"')\],;!?]))"),
    re.compile(r"(?<![A-Za-z0-9_])~/[^\r\n:\"'<>|]{0,220}\.[A-Za-z0-9]{1,12}(?=$|[\s\"')\],;!?]|[.:](?=$|[\s\"')\],;!?]))"),
)
_FALLBACK_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|(?:\\\\|//)[^\s\\/:\"'<>|]+[\\/])(?:[^\r\n\\/:\"'<>|]+[\\/])*[^\s\"'<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home|etc|var|tmp|mnt|Volumes|opt|media|srv|root)/(?:[^\r\n\\/:\"'<>|]+/)*[^\s\"'<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_])~/(?:[^\r\n\\/:\"'<>|]+/)*[^\s\"'<>|]+"),
    re.compile(r"(?i)[^\s/\\:\"'<>|\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+\.(?:arw|nef|dng|cr2|cr3|raf|orf|rw2|photocoach)(?![A-Za-z0-9_])"),
)
_HEX_HASH_PATTERN = re.compile(r"(?i)\b[0-9a-f]{32,}\b")


def collect_path_literals(
    path: Path,
    literals: set[str],
    *,
    any_suffix: bool = False,
    include_resolved: bool = True,
) -> None:
    """Collect normalized path variants and sensitive leaf filenames for redaction."""
    roots: list[Path] = [path]
    if include_resolved:
        try:
            roots.append(path.resolve(strict=False))
        except (OSError, RuntimeError):
            pass
    for root in roots:
        candidates: list[Path] = [root]
        candidates.extend(p for p in root.parents if len(p.parts) > 1)
        for candidate in candidates:
            raw_str = str(candidate)
            posix_str = candidate.as_posix()
            has_sensitive_suffix = (
                bool(candidate.suffix)
                if any_suffix
                else candidate.suffix.lower() in (".arw", ".nef", ".photocoach")
            )
            if len(raw_str) >= 4 and (
                candidate.is_absolute()
                or "/" in posix_str
                or "\\" in raw_str
                or ":" in raw_str
                or has_sensitive_suffix
            ):
                literals.add(raw_str)
                literals.add(posix_str)
        if len(root.name) >= 4 and root.suffix:
            literals.add(root.name)


def _collect_path_literals(path: Path, literals: set[str]) -> None:
    collect_path_literals(path, literals, any_suffix=False, include_resolved=False)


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
_VALID_SHADOW_CRUSH_KINDS = frozenset((
    "none",
    "single_channel_shadow",
    "dual_channel_shadow",
    "near_black_crush",
    "blocked_blacks",
))
_VALID_SHADOW_CHROMATIC_TONES = frozenset((
    "neutral",
    "warm_split_tone",
    "cool_blue_hour",
    "deep_green",
    "chromatic",
))
_VALID_CURVE_STATUSES = frozenset((
    "identity",
    "clean",
    "matte_film_intent",
    "washed_black",
    "crushed_shadows",
    "steep_midtone_slope",
    "non_monotonic",
))
_VALID_COLOR_BALANCE_KINDS = frozenset((
    "neutral",
    "split_tone_clean",
    "creative_grade_intent",
    "neutral_gray_shift",
    "midtone_cast",
    "skin_tone_shift",
    "wb_grading_conflict",
))
_VALID_COLOR_CAST_DIRECTIONS = frozenset((
    "neutral",
    "warm_amber",
    "yellow_cast",
    "green_cast",
    "teal_cyan",
    "cool_blue",
    "magenta_cast",
    "red_cast",
))
_VALID_MASK_STACK_KINDS = frozenset((
    "none",
    "clean",
    "isolated_stack",
    "stack_overfill",
    "backdrop_halo_bleed",
    "isolation_guard_dropped",
    "feather_too_hard",
))
_VALID_BACKDROP_BLEED_KINDS = frozenset(("none", "bright_backdrop", "low_luma_backdrop", "both"))


@dataclass(frozen=True)
class GroundingEnumField:
    name: str
    allowed: frozenset[str]
    default: str | None = None


@dataclass(frozen=True)
class GroundingIntField:
    name: str
    lo: int = 0
    hi: int = 10_000
    required: bool = True


@dataclass(frozen=True)
class GroundingFloatField:
    name: str
    lo: float
    hi: float
    digits: int = 2
    drop_negative: bool = False
    required: bool = True


@dataclass(frozen=True)
class GroundingFinalizeField:
    diag_key: str
    detail_key: str
    mode: Literal["always", "truthy", "not_none"] = "always"


@dataclass(frozen=True)
class GroundingOtelAttr:
    detail_key: str
    attr_name: str
    kind: Literal["bool", "enum", "int", "float"]
    allowed: frozenset[str] = frozenset()
    lo: float = 0.0
    hi: float = 0.0
    digits: int = 2


@dataclass(frozen=True)
class GroundingSpec:
    """Declarative specification for replay, sanitize, format, finalize, and OTel."""

    name: str
    otel_prefix: str
    enum_fields: tuple[GroundingEnumField, ...]
    int_fields: tuple[GroundingIntField, ...]
    float_fields: tuple[GroundingFloatField, ...]
    en_prefix: str
    zh_prefix: str
    base_label_en: str
    base_label_zh: str
    base_kind_key: str
    base_kind_default: str
    kind_zh: dict[str, str]
    final_kind_key: str
    counter_labels: tuple[tuple[str, str, str], ...]
    active_enum_idle: tuple[tuple[str, str], ...]
    active_nonzero_ints: tuple[str, ...]
    finalize_fields: tuple[GroundingFinalizeField, ...]
    otel_attrs: tuple[GroundingOtelAttr, ...]
    roi_kind_key: str = ""
    base_sub_key: str = ""
    roi_sub_key: str = ""
    final_sub_key: str = ""
    sub_idle: str = ""
    sub_zh: dict[str, str] | None = None
    finalize_active_enum_idle: tuple[tuple[str, str], ...] | None = None
    finalize_active_nonzero_ints: tuple[str, ...] | None = None
    base_extra_fn: Callable[[dict[str, Any], bool], str] | None = None
    final_extra_fn: Callable[[dict[str, Any], bool], str] | None = None

    @property
    def allowed_keys(self) -> frozenset[str]:
        return frozenset((*(f.name for f in self.enum_fields), *(f.name for f in self.int_fields), *(f.name for f in self.float_fields)))


def _fin(diag_key: str, detail_key: str | None = None, mode: str = "always") -> GroundingFinalizeField:
    return GroundingFinalizeField(diag_key, detail_key or diag_key, mode)


def _oa_i(key: str, attr: str, hi: int = 10_000) -> GroundingOtelAttr:
    return GroundingOtelAttr(key, attr, "int", lo=0, hi=hi)


def _oa_f(key: str, attr: str, lo: float, hi: float, digits: int = 2) -> GroundingOtelAttr:
    return GroundingOtelAttr(key, attr, "float", lo=lo, hi=hi, digits=digits)


def _pair_extra(data: dict[str, Any], k1: str, k2: str, zh_fmt: str, en_fmt: str, zh: bool) -> str:
    v1, v2 = data.get(k1), data.get(k2)
    return "" if v1 is None or v2 is None else (zh_fmt if zh else en_fmt).format(v1, v2)


def _ms_base_extra(data: dict[str, Any], zh: bool) -> str:
    b_act = int(data.get("baseline_active_masks") or 0)
    if b_act <= 0:
        return ""
    b_iso = int(data.get("baseline_isolated_masks") or 0)
    return f"（{b_act} 蒙版，{b_iso} 隔离）" if zh else f" ({b_act} masks, {b_iso} isolated)"


def _ms_final_extra(data: dict[str, Any], zh: bool) -> str:
    f_act, f_ov, f_ev = data.get("final_active_masks"), data.get("final_overlap_percent"), data.get("final_peak_ev")
    bits = []
    if f_act is not None:
        bits.append(f"{int(f_act)} 蒙版" if zh else f"{int(f_act)} masks")
    if f_ov is not None:
        bits.append(f"重叠 {f_ov:.1f}%" if zh else f"ov={f_ov:.1f}%")
    if f_ev is not None:
        bits.append(f"峰值 {f_ev:+.2f} EV" if zh else f"peak={f_ev:+.2f} EV")
    return "" if not bits else (f"（{'，'.join(bits)}）" if zh else f" ({', '.join(bits)})")


_EF, _IF, _FF = GroundingEnumField, GroundingIntField, GroundingFloatField


def _oa_e(key: str, attr: str, allowed: frozenset[str]) -> GroundingOtelAttr:
    return GroundingOtelAttr(key, attr, "enum", allowed)


def _oa_b(key: str, attr: str) -> GroundingOtelAttr:
    return GroundingOtelAttr(key, attr, "bool")

GROUNDING_SPECS: tuple[GroundingSpec, ...] = (
    GroundingSpec(
        name="clipping_grounding", otel_prefix="clipping",
        enum_fields=(_EF("whole_clip_kind", _VALID_CLIP_KINDS, "none"), _EF("roi_clip_kind", _VALID_CLIP_KINDS), _EF("final_trial_clip_kind", _VALID_CLIP_KINDS)),
        int_fields=(_IF("chromatic_only_trials"), _IF("neutral_blowout_trials"), _IF("roi_blowout_trials")),
        float_fields=(
            _FF("whole_white_percent", 0.0, 100.0, drop_negative=True), _FF("whole_all_white_percent", 0.0, 100.0, drop_negative=True),
            _FF("roi_white_percent", 0.0, 100.0, drop_negative=True, required=False), _FF("roi_all_white_percent", 0.0, 100.0, drop_negative=True, required=False),
        ),
        en_prefix="Clipping grounding: ", zh_prefix="高光溢出核验：",
        base_label_en="whole", base_label_zh="全图", base_kind_key="whole_clip_kind", base_kind_default="none",
        roi_kind_key="roi_clip_kind", final_kind_key="final_trial_clip_kind",
        kind_zh={"none": "无明显溢出", "single_channel": "单通道饱和", "dual_channel": "双通道溢出", "neutral_blowout": "三通道纯白死白"},
        counter_labels=(
            ("chromatic_only_trials", "chromatic-only trials", "单通道试调"),
            ("neutral_blowout_trials", "neutral-blowout trials", "全通道死白试调"),
            ("roi_blowout_trials", "ROI-blowout trials", "选区死白试调"),
        ),
        active_enum_idle=(("whole_clip_kind", "none"), ("roi_clip_kind", "none"), ("final_trial_clip_kind", "none")),
        active_nonzero_ints=("chromatic_only_trials", "neutral_blowout_trials", "roi_blowout_trials"),
        finalize_active_enum_idle=(("whole_clip_kind", "none"), ("roi_clip_kind", "none")),
        finalize_fields=(
            _fin("whole_clip_kind", "highlight_clip_kind"), _fin("whole_all_white_percent", "all_white_percent"),
            _fin("chromatic_only_trials"), _fin("neutral_blowout_trials"), _fin("roi_blowout_trials"), _fin("final_trial_clip_kind", mode="truthy"),
        ),
        otel_attrs=(
            _oa_e("highlight_clip_kind", "highlight_clip_kind", _VALID_CLIP_KINDS), _oa_e("roi_highlight_clip_kind", "roi_highlight_clip_kind", _VALID_CLIP_KINDS),
            _oa_e("final_trial_clip_kind", "final_trial_clip_kind", _VALID_CLIP_KINDS), _oa_f("white_percent", "white_percent", 0.0, 100.0),
            _oa_f("all_white_percent", "all_white_percent", 0.0, 100.0), _oa_f("roi_all_white_percent", "roi_all_white_percent", 0.0, 100.0),
            _oa_b("chromatic_ceiling_only", "chromatic_ceiling_only"), _oa_f("all_channels_ceiling_delta", "all_channels_ceiling_delta", -1.0, 1.0, 5),
            _oa_i("chromatic_only_trials", "chromatic_only_trials"), _oa_i("neutral_blowout_trials", "neutral_blowout_trials"), _oa_i("roi_blowout_trials", "roi_blowout_trials"),
        ),
        base_extra_fn=lambda d, z: _pair_extra(d, "whole_white_percent", "whole_all_white_percent", " (任一 {:.1f}%, 全通道 {:.1f}%)", " (any {:.1f}%, all {:.1f}%)", z),
    ),
    GroundingSpec(
        name="shadow_grounding", otel_prefix="shadow",
        enum_fields=(
            _EF("whole_shadow_kind", _VALID_SHADOW_CRUSH_KINDS, "none"), _EF("whole_shadow_tone", _VALID_SHADOW_CHROMATIC_TONES, "neutral"),
            _EF("roi_shadow_kind", _VALID_SHADOW_CRUSH_KINDS), _EF("roi_shadow_tone", _VALID_SHADOW_CHROMATIC_TONES),
            _EF("final_trial_shadow_kind", _VALID_SHADOW_CRUSH_KINDS), _EF("final_trial_shadow_tone", _VALID_SHADOW_CHROMATIC_TONES),
        ),
        int_fields=(_IF("chromatic_shadow_only_trials"), _IF("blocked_black_trials"), _IF("near_black_crush_trials"), _IF("roi_shadow_crush_trials"), _IF("moody_intent_trials")),
        float_fields=(
            _FF("whole_black_percent", 0.0, 100.0, drop_negative=True), _FF("whole_any_black_percent", 0.0, 100.0, drop_negative=True),
            _FF("whole_all_near_black_percent", 0.0, 100.0, drop_negative=True), _FF("roi_black_percent", 0.0, 100.0, drop_negative=True, required=False),
            _FF("roi_any_black_percent", 0.0, 100.0, drop_negative=True, required=False), _FF("roi_all_near_black_percent", 0.0, 100.0, drop_negative=True, required=False),
        ),
        en_prefix="Shadow grounding: ", zh_prefix="暗部死黑核验：",
        base_label_en="whole", base_label_zh="全图", base_kind_key="whole_shadow_kind", base_kind_default="none",
        roi_kind_key="roi_shadow_kind", final_kind_key="final_trial_shadow_kind",
        base_sub_key="whole_shadow_tone", roi_sub_key="roi_shadow_tone", final_sub_key="final_trial_shadow_tone", sub_idle="neutral",
        kind_zh={"none": "无死黑塌陷", "single_channel_shadow": "单通道彩色暗部", "dual_channel_shadow": "双通道暗部触底", "near_black_crush": "近黑死黑塌陷", "blocked_blacks": "三通道纯黑死黑"},
        sub_zh={"neutral": "中性", "warm_split_tone": "暖调分离", "cool_blue_hour": "蓝调冷色", "deep_green": "深青绿", "chromatic": "彩色"},
        counter_labels=(
            ("chromatic_shadow_only_trials", "chromatic-only trials", "单通道暗部试调"), ("moody_intent_trials", "moody-intent trials", "低调暗部意图"),
            ("blocked_black_trials", "blocked-black trials", "死黑试调"), ("near_black_crush_trials", "near-black trials", "近黑塌陷试调"),
            ("roi_shadow_crush_trials", "ROI-crush trials", "选区死黑试调"),
        ),
        active_enum_idle=(("whole_shadow_kind", "none"), ("roi_shadow_kind", "none"), ("final_trial_shadow_kind", "none")),
        active_nonzero_ints=("chromatic_shadow_only_trials", "blocked_black_trials", "near_black_crush_trials", "roi_shadow_crush_trials", "moody_intent_trials"),
        finalize_fields=(
            _fin("whole_shadow_kind", "shadow_crush_kind"), _fin("whole_shadow_tone", "shadow_chromatic_tone"),
            _fin("whole_black_percent", "black_percent"), _fin("whole_all_near_black_percent", "all_near_black_percent"),
            _fin("chromatic_shadow_only_trials"), _fin("blocked_black_trials"), _fin("near_black_crush_trials"),
            _fin("roi_shadow_crush_trials"), _fin("moody_intent_trials"),
            _fin("final_trial_shadow_kind", mode="truthy"), _fin("final_trial_shadow_tone", mode="truthy"),
        ),
        otel_attrs=(
            _oa_e("shadow_crush_kind", "crush_kind", _VALID_SHADOW_CRUSH_KINDS), _oa_e("shadow_chromatic_tone", "chromatic_tone", _VALID_SHADOW_CHROMATIC_TONES),
            _oa_e("roi_shadow_crush_kind", "roi_crush_kind", _VALID_SHADOW_CRUSH_KINDS), _oa_e("roi_shadow_chromatic_tone", "roi_chromatic_tone", _VALID_SHADOW_CHROMATIC_TONES),
            _oa_e("final_trial_shadow_kind", "final_crush_kind", _VALID_SHADOW_CRUSH_KINDS), _oa_e("final_trial_shadow_tone", "final_chromatic_tone", _VALID_SHADOW_CHROMATIC_TONES),
            _oa_f("black_percent", "black_percent", 0.0, 100.0), _oa_f("all_near_black_percent", "all_near_black_percent", 0.0, 100.0),
            _oa_f("roi_all_near_black_percent", "roi_all_near_black_percent", 0.0, 100.0), _oa_b("chromatic_shadow_only", "chromatic_only"),
            _oa_b("shadow_guard_triggered", "guard_triggered"), _oa_f("all_channels_floor_delta", "all_channels_floor_delta", -1.0, 1.0, 5),
            _oa_f("all_channels_near_floor_delta", "all_channels_near_floor_delta", -1.0, 1.0, 5), _oa_i("chromatic_shadow_only_trials", "chromatic_only_trials"),
            _oa_i("blocked_black_trials", "blocked_black_trials"), _oa_i("near_black_crush_trials", "near_black_crush_trials"),
            _oa_i("roi_shadow_crush_trials", "roi_crush_trials"), _oa_i("moody_intent_trials", "moody_intent_trials"),
        ),
        base_extra_fn=lambda d, z: _pair_extra(d, "whole_black_percent", "whole_all_near_black_percent", " (纯黑 {:.1f}%, <=5近黑 {:.1f}%)", " (all 0 {:.1f}%, <=5 {:.1f}%)", z),
    ),
    GroundingSpec(
        name="curve_grounding", otel_prefix="curve",
        enum_fields=(_EF("baseline_status", _VALID_CURVE_STATUSES, "identity"), _EF("final_curve_status", _VALID_CURVE_STATUSES)),
        int_fields=(_IF("curve_trials"), _IF("guard_triggered_trials"), _IF("non_monotonic_trials"), _IF("washed_black_trials"), _IF("crushed_shadow_trials"), _IF("steep_midtone_trials"), _IF("matte_intent_trials")),
        float_fields=(
            _FF("baseline_black_point_y", 0.0, 1.0, 4), _FF("final_black_point_y", 0.0, 1.0, 4, required=False),
            _FF("baseline_midtone_max_slope", -10_000.0, 10_000.0, 4), _FF("final_midtone_max_slope", -10_000.0, 10_000.0, 4, required=False),
        ),
        en_prefix="Curve grounding: ", zh_prefix="曲线影调核验：",
        base_label_en="baseline", base_label_zh="基线", base_kind_key="baseline_status", base_kind_default="identity", final_kind_key="final_curve_status",
        kind_zh={"identity": "线性默认", "clean": "正常", "matte_film_intent": "胶片雾感", "washed_black": "黑位偏灰", "crushed_shadows": "暗部死黑", "steep_midtone_slope": "中间调过陡", "non_monotonic": "非单调反转"},
        counter_labels=(("curve_trials", "trials", "曲线试调"), ("guard_triggered_trials", "flagged", "触发拦截"), ("matte_intent_trials", "matte-intent", "雾感意图")),
        active_enum_idle=(("baseline_status", "identity"), ("final_curve_status", "identity")),
        active_nonzero_ints=("curve_trials", "guard_triggered_trials", "matte_intent_trials"),
        finalize_fields=(
            _fin("baseline_status", "curve_baseline_status"), _fin("curve_trials"), _fin("guard_triggered_trials", "curve_guard_triggered_trials"),
            _fin("matte_intent_trials", "curve_matte_intent_trials"), _fin("final_curve_status", mode="truthy"),
            _fin("final_black_point_y", "curve_black_point_y", "not_none"), _fin("final_midtone_max_slope", "curve_midtone_max_slope", "not_none"),
        ),
        otel_attrs=(
            _oa_e("curve_status", "status", _VALID_CURVE_STATUSES), _oa_e("curve_baseline_status", "baseline_status", _VALID_CURVE_STATUSES),
            _oa_e("final_curve_status", "final_status", _VALID_CURVE_STATUSES), _oa_f("curve_black_point_y", "black_point_y", 0.0, 1.0, 4),
            _oa_f("curve_midtone_max_slope", "midtone_max_slope", -10_000.0, 10_000.0, 4), _oa_b("curve_guard_triggered", "guard_triggered"),
            _oa_i("curve_trials", "trials"), _oa_i("curve_guard_triggered_trials", "guard_triggered_trials"), _oa_i("curve_matte_intent_trials", "matte_intent_trials"),
        ),
        final_extra_fn=lambda d, z: _pair_extra(d, "final_black_point_y", "final_midtone_max_slope", " (黑位 {:.2f}, 斜率 {:.2f})", " (black={:.2f}, slope={:.2f})", z),
    ),
    GroundingSpec(
        name="color_balance_grounding", otel_prefix="color_balance",
        enum_fields=(
            _EF("whole_balance_kind", _VALID_COLOR_BALANCE_KINDS, "neutral"), _EF("whole_dominant_cast", _VALID_COLOR_CAST_DIRECTIONS, "neutral"),
            _EF("roi_balance_kind", _VALID_COLOR_BALANCE_KINDS), _EF("roi_dominant_cast", _VALID_COLOR_CAST_DIRECTIONS),
            _EF("final_trial_balance_kind", _VALID_COLOR_BALANCE_KINDS), _EF("final_trial_dominant_cast", _VALID_COLOR_CAST_DIRECTIONS),
        ),
        int_fields=(_IF("neutral_shift_trials"), _IF("midtone_cast_trials"), _IF("skin_shift_trials"), _IF("wb_conflict_trials"), _IF("roi_balance_shift_trials"), _IF("creative_grade_trials")),
        float_fields=(_FF("whole_midtone_chroma", 0.0, 300.0), _FF("whole_neutral_chroma", 0.0, 300.0)),
        en_prefix="Color balance: ", zh_prefix="色彩平衡核验：",
        base_label_en="whole", base_label_zh="全图", base_kind_key="whole_balance_kind", base_kind_default="neutral",
        roi_kind_key="roi_balance_kind", final_kind_key="final_trial_balance_kind",
        base_sub_key="whole_dominant_cast", roi_sub_key="roi_dominant_cast", final_sub_key="final_trial_dominant_cast", sub_idle="neutral",
        kind_zh={"neutral": "中性", "split_tone_clean": "分离色调正常", "creative_grade_intent": "创意调色意图", "neutral_gray_shift": "中性灰偏色", "midtone_cast": "中间调偏色", "skin_tone_shift": "肤色偏移", "wb_grading_conflict": "白平衡/调色冲突"},
        sub_zh={"neutral": "中性", "warm_amber": "暖琥珀", "yellow_cast": "偏黄", "green_cast": "偏绿", "teal_cyan": "青蓝", "cool_blue": "冷蓝", "magenta_cast": "偏洋红", "red_cast": "偏红"},
        counter_labels=(
            ("creative_grade_trials", "creative-grade", "创意调色"), ("wb_conflict_trials", "wb-conflict", "白平衡冲突"),
            ("skin_shift_trials", "skin-shift", "肤色偏移试调"), ("neutral_shift_trials", "neutral-shift", "灰阶偏移试调"),
            ("midtone_cast_trials", "midtone-cast", "中间调偏色试调"), ("roi_balance_shift_trials", "ROI-shift", "选区偏移试调"),
        ),
        active_enum_idle=(
            ("whole_balance_kind", "neutral"), ("whole_dominant_cast", "neutral"), ("roi_balance_kind", "neutral"),
            ("roi_dominant_cast", "neutral"), ("final_trial_balance_kind", "neutral"), ("final_trial_dominant_cast", "neutral"),
        ),
        active_nonzero_ints=("neutral_shift_trials", "midtone_cast_trials", "skin_shift_trials", "wb_conflict_trials", "roi_balance_shift_trials", "creative_grade_trials"),
        finalize_active_enum_idle=(("whole_balance_kind", "neutral"), ("whole_dominant_cast", "neutral"), ("roi_balance_kind", "neutral"), ("final_trial_balance_kind", "neutral")),
        finalize_fields=(
            _fin("whole_balance_kind", "color_balance_kind"), _fin("whole_dominant_cast", "dominant_cast"),
            _fin("whole_midtone_chroma", "midtone_chroma"), _fin("whole_neutral_chroma", "neutral_chroma"),
            _fin("neutral_shift_trials"), _fin("midtone_cast_trials"), _fin("skin_shift_trials"), _fin("wb_conflict_trials"),
            _fin("roi_balance_shift_trials"), _fin("creative_grade_trials"),
            _fin("final_trial_balance_kind", mode="truthy"), _fin("final_trial_dominant_cast", mode="truthy"),
        ),
        otel_attrs=(
            _oa_e("color_balance_kind", "balance_kind", _VALID_COLOR_BALANCE_KINDS), _oa_e("dominant_cast", "dominant_cast", _VALID_COLOR_CAST_DIRECTIONS),
            _oa_e("roi_balance_kind", "roi_balance_kind", _VALID_COLOR_BALANCE_KINDS), _oa_e("roi_dominant_cast", "roi_dominant_cast", _VALID_COLOR_CAST_DIRECTIONS),
            _oa_e("final_trial_balance_kind", "final_balance_kind", _VALID_COLOR_BALANCE_KINDS), _oa_e("final_trial_dominant_cast", "final_dominant_cast", _VALID_COLOR_CAST_DIRECTIONS),
            _oa_f("midtone_chroma", "midtone_chroma", 0.0, 300.0), _oa_f("neutral_chroma", "neutral_chroma", 0.0, 300.0),
            _oa_b("color_balance_guard_triggered", "guard_triggered"), _oa_i("neutral_shift_trials", "neutral_shift_trials"),
            _oa_i("midtone_cast_trials", "midtone_cast_trials"), _oa_i("skin_shift_trials", "skin_shift_trials"),
            _oa_i("wb_conflict_trials", "wb_conflict_trials"), _oa_i("roi_balance_shift_trials", "roi_balance_shift_trials"), _oa_i("creative_grade_trials", "creative_grade_trials"),
        ),
        base_extra_fn=lambda d, z: _pair_extra(d, "whole_midtone_chroma", "whole_neutral_chroma", " (中间调C*={:.1f}, 灰C*={:.1f})", " (mid C*={:.1f}, gray C*={:.1f})", z),
    ),
    GroundingSpec(
        name="mask_stack_grounding", otel_prefix="mask_stack",
        enum_fields=(_EF("baseline_stack_kind", _VALID_MASK_STACK_KINDS, "none"), _EF("final_stack_kind", _VALID_MASK_STACK_KINDS), _EF("final_backdrop_bleed_kind", _VALID_BACKDROP_BLEED_KINDS)),
        int_fields=(
            _IF("baseline_active_masks", 0, 4), _IF("baseline_isolated_masks", 0, 4), _IF("final_active_masks", 0, 4, required=False),
            _IF("mask_trials"), _IF("stack_overfill_trials"), _IF("backdrop_bleed_trials"), _IF("isolation_dropped_trials"), _IF("feather_hard_trials"), _IF("isolated_stack_trials"),
        ),
        float_fields=(
            _FF("baseline_overlap_percent", 0.0, 100.0), _FF("final_overlap_percent", 0.0, 100.0, required=False),
            _FF("baseline_peak_ev", -12.0, 12.0), _FF("final_peak_ev", -12.0, 12.0, required=False),
        ),
        en_prefix="Mask stack: ", zh_prefix="局部蒙版核验：",
        base_label_en="baseline", base_label_zh="基线", base_kind_key="baseline_stack_kind", base_kind_default="none", final_kind_key="final_stack_kind",
        kind_zh={"none": "无局部蒙版", "clean": "正常", "isolated_stack": "隔离保护组合", "stack_overfill": "叠加过量", "backdrop_halo_bleed": "背景光晕溢出", "isolation_guard_dropped": "隔离保护失效", "feather_too_hard": "羽化过硬"},
        counter_labels=(
            ("mask_trials", "trials", "试调"), ("stack_overfill_trials", "overfill", "过量叠加"), ("backdrop_bleed_trials", "bleed", "背景溢光"),
            ("isolation_dropped_trials", "iso-drop", "隔离失效"), ("feather_hard_trials", "hard-feather", "羽化过硬"), ("isolated_stack_trials", "isolated", "隔离正常"),
        ),
        active_enum_idle=(("baseline_stack_kind", "none"), ("final_stack_kind", "none")),
        active_nonzero_ints=("baseline_active_masks", "mask_trials", "stack_overfill_trials", "backdrop_bleed_trials", "isolation_dropped_trials", "feather_hard_trials", "isolated_stack_trials", "final_active_masks"),
        finalize_active_nonzero_ints=("baseline_active_masks", "mask_trials", "stack_overfill_trials", "backdrop_bleed_trials", "isolation_dropped_trials", "feather_hard_trials", "isolated_stack_trials"),
        finalize_fields=(
            _fin("baseline_stack_kind", "mask_stack_kind"), _fin("baseline_active_masks", "active_mask_count"),
            _fin("mask_trials"), _fin("stack_overfill_trials"), _fin("backdrop_bleed_trials"), _fin("isolation_dropped_trials"),
            _fin("feather_hard_trials"), _fin("isolated_stack_trials"), _fin("final_stack_kind", mode="truthy"),
            _fin("final_active_masks", mode="not_none"), _fin("final_overlap_percent", mode="not_none"),
            _fin("final_peak_ev", mode="not_none"), _fin("final_backdrop_bleed_kind", mode="truthy"),
        ),
        otel_attrs=(
            _oa_e("mask_stack_kind", "stack_kind", _VALID_MASK_STACK_KINDS), _oa_e("final_stack_kind", "final_stack_kind", _VALID_MASK_STACK_KINDS),
            _oa_e("backdrop_bleed_kind", "backdrop_bleed_kind", _VALID_BACKDROP_BLEED_KINDS), _oa_e("final_backdrop_bleed_kind", "final_backdrop_bleed_kind", _VALID_BACKDROP_BLEED_KINDS),
            _oa_i("active_mask_count", "active_masks", 4), _oa_i("isolated_mask_count", "isolated_masks", 4), _oa_i("final_active_masks", "final_active_masks", 4),
            _oa_f("mask_overlap_percent", "overlap_percent", 0.0, 100.0), _oa_f("final_overlap_percent", "final_overlap_percent", 0.0, 100.0),
            _oa_f("mask_peak_ev", "peak_ev", -12.0, 12.0), _oa_f("final_peak_ev", "final_peak_ev", -12.0, 12.0), _oa_b("mask_guard_triggered", "guard_triggered"),
            _oa_i("mask_trials", "mask_trials"), _oa_i("stack_overfill_trials", "stack_overfill_trials"), _oa_i("backdrop_bleed_trials", "backdrop_bleed_trials"),
            _oa_i("isolation_dropped_trials", "isolation_dropped_trials"), _oa_i("feather_hard_trials", "feather_hard_trials"), _oa_i("isolated_stack_trials", "isolated_stack_trials"),
        ),
        base_extra_fn=_ms_base_extra, final_extra_fn=_ms_final_extra,
    ),
)
GROUNDING_SPECS_BY_NAME: dict[str, GroundingSpec] = {spec.name: spec for spec in GROUNDING_SPECS}
GROUNDING_DIAG_PREFIXES: tuple[str, ...] = tuple(
    p for spec in GROUNDING_SPECS for p in (spec.en_prefix.rstrip(), spec.zh_prefix)
)


def validate_replay_bounded_float(value: Any, *, lo: float, hi: float, label: str) -> float:
    """Validate a finite bounded float for trace replay, rejecting bools and huge ints."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {label} in trace record.")
    if isinstance(value, int) and (value < int(lo) - 1 or value > int(hi) + 1):
        raise ValueError(f"Invalid {label} in trace record.")
    try:
        num = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label} in trace record.") from exc
    if not math.isfinite(num) or not lo <= num <= hi:
        raise ValueError(f"Invalid {label} in trace record.")
    return num


def validate_grounding_block(spec: GroundingSpec, raw: Any) -> dict[str, Any]:
    """Strictly validate a grounding diagnostic dict against its declarative spec."""
    if not isinstance(raw, dict) or not (set(raw) <= spec.allowed_keys):
        raise ValueError(f"Invalid {spec.name} in trace record.")
    for f in spec.enum_fields:
        val = raw.get(f.name)
        if not (val is None and f.default is None) and (not isinstance(val, str) or val not in f.allowed):
            raise ValueError(f"Invalid {spec.name}.{f.name} in trace record.")
    for f in spec.int_fields:
        val = raw.get(f.name)
        if not (val is None and not f.required) and (type(val) is not int or not f.lo <= val <= f.hi):
            raise ValueError(f"Invalid {spec.name}.{f.name} in trace record.")
    for f in spec.float_fields:
        val = raw.get(f.name)
        if not (val is None and not f.required):
            validate_replay_bounded_float(val, lo=f.lo, hi=f.hi, label=f"{spec.name}.{f.name}")
    return raw


def sanitize_grounding_block(spec: GroundingSpec, raw: Any) -> dict[str, Any] | None:
    """Sanitize an untrusted grounding diagnostic dict with allowlists and bounds clamping."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for f in spec.int_fields:
        val = raw.get(f.name)
        if val is not None and isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)) and f.lo <= int(val) <= f.hi:
            out[f.name] = int(val)
    for f in spec.float_fields:
        val = raw.get(f.name)
        if val is None:
            continue
        if f.drop_negative:
            if f.lo != 0.0 or f.digits != 2:
                raise ValueError(f"drop_negative requires lo=0.0 and digits=2 on {spec.name}.{f.name}")
            raw_v = _safe_opt_float(val)
            fval = None if raw_v is None else min(f.hi, raw_v)
        else:
            fval = _safe_opt_clamped_float(val, lo=f.lo, hi=f.hi, digits=f.digits)
        if fval is not None:
            out[f.name] = fval
    for f in spec.enum_fields:
        val = raw.get(f.name)
        if f.default is not None:
            out[f.name] = val if isinstance(val, str) and val in f.allowed else f.default
        elif isinstance(val, str) and val in f.allowed:
            out[f.name] = val
    return out


def grounding_block_is_active(spec: GroundingSpec, data: dict[str, Any], *, for_finalize: bool = False) -> bool:
    """Return True when a grounding block has non-idle baseline, ROI, or trial signals."""
    enums = spec.finalize_active_enum_idle if for_finalize and spec.finalize_active_enum_idle is not None else spec.active_enum_idle
    ints = spec.finalize_active_nonzero_ints if for_finalize and spec.finalize_active_nonzero_ints is not None else spec.active_nonzero_ints
    req_keys = (spec.base_kind_key, spec.base_sub_key)
    for key, idle in enums:
        val = str(data.get(key) or (idle if key in req_keys else ""))
        if val and val != idle:
            return True
    return any(data.get(k) is not None and int(data.get(k) or 0) > 0 for k in ints)


def populate_grounding_finalize_detail(finalize_detail: dict[str, Any], grounding_diags: dict[str, dict[str, Any]]) -> None:
    """Copy active grounding summaries into the `finalize` span detail dict."""
    for spec in GROUNDING_SPECS:
        diag = grounding_diags.get(spec.name)
        if not isinstance(diag, dict) or not grounding_block_is_active(spec, diag, for_finalize=True):
            continue
        for fs in spec.finalize_fields:
            if fs.mode == "always":
                if fs.diag_key in diag:
                    finalize_detail[fs.detail_key] = diag[fs.diag_key]
            elif fs.mode == "truthy":
                if val := diag.get(fs.diag_key):
                    finalize_detail[fs.detail_key] = val
            elif fs.mode == "not_none":
                if (val := diag.get(fs.diag_key)) is not None:
                    finalize_detail[fs.detail_key] = val
            else:
                raise ValueError(f"Unknown GroundingFinalizeField.mode: {fs.mode!r}")


def _format_sub_tag(sub_val: str, spec: GroundingSpec, *, zh: bool) -> str:
    if not sub_val or sub_val == spec.sub_idle:
        return ""
    return f"[{(spec.sub_zh or {}).get(sub_val, sub_val)}]" if zh else f" [{sub_val}]"


def format_grounding_diagnostics_line(spec: GroundingSpec, data: Any, *, zh: bool) -> str | None:
    """Format one grounding diagnostic block into an EN or ZH summary line, or None if idle."""
    if not isinstance(data, dict) or not data or not grounding_block_is_active(spec, data):
        return None
    def _entry(lbl: str, val: str, sub_key: str, extra: str = "") -> str:
        disp = spec.kind_zh.get(val, val) if zh else val
        sub = _format_sub_tag(str(data.get(sub_key) or (spec.sub_idle if sub_key == spec.base_sub_key else "")), spec, zh=zh) if sub_key else ""
        return f"{lbl}={disp}{sub}{extra}"
    base_extra = spec.base_extra_fn(data, zh) if spec.base_extra_fn else ""
    parts = [_entry(spec.base_label_zh if zh else spec.base_label_en, str(data.get(spec.base_kind_key) or spec.base_kind_default), spec.base_sub_key, base_extra)]
    if spec.roi_kind_key and (roi_val := str(data.get(spec.roi_kind_key) or "")):
        parts.append(_entry("选区" if zh else "ROI", roi_val, spec.roi_sub_key))
    parts.extend(f"{zl if zh else el}={int(data.get(k) or 0)}" for k, el, zl in spec.counter_labels if int(data.get(k) or 0) > 0)
    if final_val := str(data.get(spec.final_kind_key) or ""):
        parts.append(_entry("终版" if zh else "final", final_val, spec.final_sub_key, spec.final_extra_fn(data, zh) if spec.final_extra_fn else ""))
    return (spec.zh_prefix if zh else spec.en_prefix) + " · ".join(parts)


def export_grounding_otel_attrs(detail: dict[str, Any], span_attrs: dict[str, Any]) -> None:
    """Populate bounded, typed grounding OpenTelemetry span attributes for all specs."""
    for spec in GROUNDING_SPECS:
        for attr in spec.otel_attrs:
            val = detail.get(attr.detail_key)
            if val is None:
                continue
            out_key = f"{spec.otel_prefix}.{attr.attr_name}"
            if attr.kind == "bool":
                if isinstance(val, bool):
                    span_attrs[out_key] = val
            elif attr.kind not in ("enum", "int", "float"):
                raise ValueError(f"Unknown GroundingOtelAttr.kind: {attr.kind!r}")
            elif isinstance(val, bool):
                continue
            elif attr.kind == "enum":
                if isinstance(val, str) and val in attr.allowed:
                    span_attrs[out_key] = val
            elif attr.kind == "int":
                if isinstance(val, int) and int(attr.lo) <= val <= int(attr.hi):
                    span_attrs[out_key] = val
            elif (flt := _safe_opt_clamped_float(val, lo=attr.lo, hi=attr.hi, digits=attr.digits)) is not None:
                span_attrs[out_key] = flt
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
    "action_conflicts_blocked",
    "partial_reedit_drops",
    "reedit_convergences",
)
_VALID_ACTION_CONFLICT_CODES = frozenset((
    "exposure_curve_conflict", "contrast_curve_conflict", "monochrome_color_conflict",
    "dead_color_wheel_hue", "tone_slider_opposition", "wb_grading_conflict",
    "local_mask_self_cancel", "no_op_mask",
))
_VALID_CONVERGENCE_STATES = frozenset((
    "initial", "progressing", "repaired", "dropped_prior_edits", "converged", "regressed", "oscillating",
))
_VALID_STEER_IDS = frozenset(("subtler", "stronger", "protect_highlights", "tighter_mask", "keep_colors"))
_STEER_LABELS_EN_ZH: dict[str, tuple[str, str]] = {
    "subtler": ("Make it subtler", "更含蓄一些"),
    "stronger": ("Push it a bit further", "再加强一点"),
    "protect_highlights": ("More nuanced highlights", "高光层次更细腻"),
    "tighter_mask": ("Reduce mask feather", "收紧蒙版羽化"),
    "keep_colors": ("Keep colors, refine light only", "保留色彩，只调光影"),
}
_STEER_ROOT_NAMES_EN_ZH: dict[str, tuple[str, str]] = {
    "exposure_ev": ("Exposure", "曝光"),
    "raw_options": ("White balance", "白平衡"),
    "contrast": ("Contrast", "对比度"),
    "saturation": ("Saturation", "饱和度"),
    "rgb_curve": ("RGB curve", "RGB 曲线"),
    "highlights": ("Highlights", "高光"),
    "shadows": ("Shadows", "阴影"),
    "whites": ("Whites", "白色"),
    "blacks": ("Blacks", "黑色"),
    "vibrance": ("Vibrance", "自然饱和度"),
    "composition": ("Crop & straighten", "裁剪与拉直"),
    "color_mixer": ("Color Mixer", "混色器"),
    "color_grading": ("Color Grading", "三色调色"),
    "local_gradients": ("Local masks", "局部蒙版"),
    "lens_corrections": ("Lens corrections", "镜头校正"),
    "detail": ("Detail", "细节"),
    "base_rendering": ("Base rendering", "基础显影"),
    "spots": ("Spot removal", "污点修复"),
    "erased_to_baseline": ("erased look to baseline", "效果回退清零"),
}
_BACKTRACK_REASON_LABELS: dict[str, tuple[str, str]] = {
    "fallback_best_candidate": ("fallback to best trial", "回退至最优试调"),
    "omitted_actions_recovered_best": ("recovered omitted actions", "恢复遗漏建议"),
    "final_blocked": ("final trial blocked", "终版试调未通过校验"),
    "final_score_regressed": ("final score regressed", "终版评分回落"),
    "final_steering_drift": ("outside requested refinement", "终版偏离微调要求"),
    "final_trajectory_drift": ("edit or style drift", "终版过度调整或风格偏移"),
}
VALID_BACKTRACK_REASONS = frozenset(_BACKTRACK_REASON_LABELS)
_VALID_BACKTRACK_REASONS = VALID_BACKTRACK_REASONS  # Compatibility with older trace readers.


def _friendly_steer_token(token: str, zh: bool) -> str:
    root = str(token or "").split(".", 1)[0].split(":", 1)[0].strip()
    pair = _STEER_ROOT_NAMES_EN_ZH.get(root)
    if pair is not None:
        return pair[1 if zh else 0]
    return "其他参数" if zh else "other control"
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


def _safe_opt_clamped_float(value: Any, *, lo: float, hi: float, digits: int = 4) -> float | None:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            num = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if math.isfinite(num):
            return round(max(lo, min(hi, num)), digits)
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
        cached_in = _safe_opt_nonneg_int(item.get("cached_input_tokens"))
        if cached_in is not None and cached_in > 0:
            entry["cached_input_tokens"] = cached_in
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


def _unique_conflict_codes(codes: list | tuple) -> list[str]:
    return list(dict.fromkeys(
        code for code in codes if isinstance(code, str) and code in _VALID_ACTION_CONFLICT_CODES
    ))[:8]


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
        raw_grounding = {spec.name: diag.get(spec.name) for spec in GROUNDING_SPECS}
        raw_cr = diag.get("candidate_refinement")
        raw_bt = diag.get("backtracked_trial")
    else:
        raw_per_turn = record.get("per_turn")
        raw_compaction = record.get("compaction")
        raw_tb = record.get("token_budget")
        raw_ollama = record.get("ollama")
        raw_fault = record.get("fault_recovery")
        raw_tg = record.get("trajectory_guard")
        raw_grounding = {spec.name: record.get(spec.name) for spec in GROUNDING_SPECS}
        raw_cr = record.get("candidate_refinement")
        raw_bt = record.get("backtracked_trial")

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
        raw_conflicts = raw_fault.get("action_conflict_kinds")
        if isinstance(raw_conflicts, (list, tuple)):
            fault_recovery["action_conflict_kinds"] = _unique_conflict_codes(raw_conflicts)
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
    grounding_blocks = {
        spec.name: sanitize_grounding_block(spec, raw_grounding[spec.name])
        for spec in GROUNDING_SPECS
    }

    candidate_refinement: dict[str, Any] | None = None
    if isinstance(raw_cr, dict):
        steer_id = str(raw_cr.get("steer_id") or "")
        if steer_id in _VALID_STEER_IDS:
            within_scope = _safe_bool(raw_cr.get("within_scope"))
            has_proposal = _safe_bool(raw_cr["has_proposal"]) if "has_proposal" in raw_cr else within_scope
            cr_clean: dict[str, Any] = {
                "steer_id": steer_id,
                "selected_subset_only": _safe_bool(raw_cr.get("selected_subset_only")),
                "has_proposal": has_proposal,
                "within_scope": within_scope,
            }
            cr_tidx = _safe_opt_nonneg_int(raw_cr.get("trial_index"))
            if cr_tidx is not None and 1 <= cr_tidx <= 32:
                cr_clean["trial_index"] = cr_tidx
            for lkey in ("changed", "out_of_scope", "magnitude_violations"):
                raw_list = raw_cr.get(lkey)
                if isinstance(raw_list, (list, tuple)):
                    cleaned_items: list[str] = []
                    for item in raw_list:
                        if len(cleaned_items) >= 8:
                            break
                        if not isinstance(item, str):
                            continue
                        cleaned = _clean_bounded_str(item, 64).strip()
                        root = cleaned.split(".", 1)[0].split(":", 1)[0].strip()
                        if root in _STEER_ROOT_NAMES_EN_ZH:
                            cleaned_items.append(cleaned)
                    cr_clean[lkey] = cleaned_items
                else:
                    cr_clean[lkey] = []
            cr_clean["within_scope"] = bool(
                within_scope
                and has_proposal
                and not cr_clean["out_of_scope"]
                and not cr_clean["magnitude_violations"]
            )
            candidate_refinement = cr_clean

    backtracked_trial: dict[str, Any] | None = None
    if isinstance(raw_bt, dict):
        to_idx = _safe_opt_nonneg_int(raw_bt.get("to_trial_index"))
        if to_idx is not None and 1 <= to_idx <= 32:
            raw_reason = raw_bt.get("reason")
            bt_reason = (
                raw_reason
                if isinstance(raw_reason, str) and raw_reason in _VALID_BACKTRACK_REASONS
                else "fallback_best_candidate"
            )
            bt_clean: dict[str, Any] = {
                "to_trial_index": to_idx,
                "reason": bt_reason,
            }
            from_idx = _safe_opt_nonneg_int(raw_bt.get("from_trial_index"))
            if from_idx is not None and 1 <= from_idx <= 32 and from_idx != to_idx:
                bt_clean["from_trial_index"] = from_idx
            from_score = _safe_opt_clamped_float(raw_bt.get("from_score"), lo=0.0, hi=100.0, digits=1)
            if from_score is not None:
                bt_clean["from_score"] = from_score
            to_score = _safe_opt_clamped_float(raw_bt.get("to_score"), lo=0.0, hi=100.0, digits=1)
            if to_score is not None:
                bt_clean["to_score"] = to_score
            backtracked_trial = bt_clean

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
        **grounding_blocks,
        "candidate_refinement": candidate_refinement,
        "backtracked_trial": backtracked_trial,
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

    def _target_path(self, idx: int, safe_id: str) -> Path:
        target = self.directory / f"trace-{idx:05d}-{safe_id}.json"
        if os.name != "nt" or len(str(target).encode("utf-16-le")) // 2 < 260:
            return target
        tag = hashlib.sha256(safe_id.encode("utf-8")).hexdigest()[:8]
        for name in (f"trace-{idx:05d}-{tag}.json", f"t-{idx:05d}-{tag}.json", f"t-{idx:05d}.json", f"t-{idx}.json"):
            cand = self.directory / name
            if len(str(cand).encode("utf-16-le")) // 2 < 260:
                return cand
        return self.directory / f"t-{idx}.json"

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
        target = self._target_path(idx, safe_id)
        while target.exists():
            idx += 1
            target = self._target_path(idx, safe_id)
        tmp_prefix = ".photocoach-trace-"
        if os.name == "nt" and len(str(self.directory / f"{tmp_prefix}12345678.tmp").encode("utf-16-le")) // 2 >= 260:
            tmp_prefix = ".t-" if len(str(self.directory / ".t-12345678.tmp").encode("utf-16-le")) // 2 < 260 else ""
        fd, name = tempfile.mkstemp(prefix=tmp_prefix, suffix=".tmp", dir=self.directory)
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
                if isinstance(doc, dict) and isinstance(doc.get("run_id"), str) and doc["run_id"].strip():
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
        "aborted": ("Stopped early", "提前中止"),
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
    elif summary.get("decision") == "aborted":
        verify_label = "未完成" if zh else "Not completed"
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
        aborted_txt = localize_budget_reason(aborted, zh=zh)
        lines.append((f"中止原因：{aborted_txt}" if zh else f"Aborted: {aborted_txt}"))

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
        if fr.get("action_conflicts_blocked", 0) > 0:
            fr_parts.append(f"{'参数冲突拦截' if zh else 'action conflicts'}={fr['action_conflicts_blocked']}")
        if fr.get("partial_reedit_drops", 0) > 0:
            fr_parts.append(f"{'重编遗漏提示' if zh else 're-edit drops'}={fr['partial_reedit_drops']}")
        if fr.get("reedit_convergences", 0) > 0:
            fr_parts.append(f"{'重编收敛' if zh else 're-edit converged'}={fr['reedit_convergences']}")
        if fr.get("forced_final_reason"):
            reason_raw = str(fr["forced_final_reason"])
            reason_map = {
                "parameter_oscillation": ("parameter oscillation", "参数振荡"),
                "stall_recovery": ("stall recovery", "停滞收敛"),
                "reedit_converged": ("re-edit converged", "重编已收敛"),
                "trial_budget_exhausted": ("trial budget exhausted", "试调次数已用尽"),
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

    for spec in GROUNDING_SPECS:
        g_line = format_grounding_diagnostics_line(spec, summary.get(spec.name), zh=zh)
        if g_line is not None:
            lines.append(g_line)

    cr = summary.get("candidate_refinement")
    if isinstance(cr, dict) and cr:
        steer_id = str(cr.get("steer_id") or "")
        if steer_id in _VALID_STEER_IDS:
            steer_pair = _STEER_LABELS_EN_ZH.get(steer_id, (steer_id, steer_id))
            steer_label = steer_pair[1 if zh else 0]
            cr_parts: list[str] = [steer_label]
            cr_tidx = cr.get("trial_index")
            subset_only = bool(cr.get("selected_subset_only"))
            if cr_tidx is not None:
                if zh:
                    cr_parts.append(f"试调 #{cr_tidx}" + ("（部分项）" if subset_only else ""))
                else:
                    cr_parts.append(f"Trial #{cr_tidx}" + (" (subset)" if subset_only else ""))
            elif subset_only:
                cr_parts.append("部分项" if zh else "subset")
            if not cr.get("has_proposal"):
                cr_parts.append("未返回可执行提案" if zh else "no executable proposal")
            elif cr.get("within_scope"):
                changed = [
                    x for x in dict.fromkeys(_friendly_steer_token(t, zh) for t in (cr.get("changed") or ()))
                    if x
                ][:4]
                if changed:
                    changed_txt = ("、".join(changed) if zh else ", ".join(changed))
                    cr_parts.append(f"范围合规（仅更新：{changed_txt}）" if zh else f"within scope (updated {changed_txt})")
                else:
                    cr_parts.append("范围合规" if zh else "within scope")
            else:
                issues: list[str] = []
                oos = [
                    x for x in dict.fromkeys(_friendly_steer_token(t, zh) for t in (cr.get("out_of_scope") or ()))
                    if x
                ][:4]
                mag = [
                    x for x in dict.fromkeys(_friendly_steer_token(t, zh) for t in (cr.get("magnitude_violations") or ()))
                    if x
                ][:4]
                if oos:
                    issues.append(("超出范围：" + "、".join(oos)) if zh else ("outside scope: " + ", ".join(oos)))
                if mag:
                    issues.append(("幅度/方向偏离：" + "、".join(mag)) if zh else ("magnitude/direction drift: " + ", ".join(mag)))
                if not issues:
                    issues.append("与原候选无变化" if zh else "no change from candidate")
                sep = "；" if zh else "; "
                cr_parts.append(
                    f"风格偏移（{sep.join(issues)}）" if zh else f"style drift ({sep.join(issues)})"
                )
            lines.append(("候选微调：" if zh else "Candidate refinement: ") + " · ".join(cr_parts))

    bt = summary.get("backtracked_trial")
    if isinstance(bt, dict) and bt and bt.get("to_trial_index") is not None:
        to_idx = int(bt["to_trial_index"])
        from_idx = bt.get("from_trial_index")
        bt_parts: list[str] = []
        if from_idx is not None:
            bt_parts.append(f"试调 #{from_idx} → #{to_idx}" if zh else f"Trial #{from_idx} -> #{to_idx}")
        else:
            bt_parts.append(f"回退至试调 #{to_idx}" if zh else f"to Trial #{to_idx}")
        from_score = bt.get("from_score")
        to_score = bt.get("to_score")
        if to_score is not None:
            if from_score is not None:
                bt_parts.append(
                    f"评分 {float(from_score):.1f} → {float(to_score):.1f}"
                    if zh
                    else f"score {float(from_score):.1f} -> {float(to_score):.1f}"
                )
            else:
                bt_parts.append(
                    f"评分 {float(to_score):.1f}/100"
                    if zh
                    else f"score {float(to_score):.1f}/100"
                )
        reason_raw = str(bt.get("reason") or "fallback_best_candidate")
        reason_pair = _BACKTRACK_REASON_LABELS.get(reason_raw, (reason_raw, reason_raw))
        bt_parts.append(reason_pair[1 if zh else 0])
        lines.append(("试调回退：" if zh else "Trial backtrack: ") + " · ".join(bt_parts))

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
            err_txt = localize_budget_reason(str(t["error"]), zh=zh)
            t_parts.append(f"{'错误' if zh else 'err'}: {err_txt}")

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
        accent = (
            "#f08b8b"
            if run.get("decision") == "aborted"
            else ("#f1c58c" if run.get("aborted_reason") else ("#8fd19e" if run.get("can_apply") else "#435266"))
        )
        row_html = [f'<p style="color:#ffffff; margin:2px 0 3px;"><b>{escape(header, quote=True)}</b></p>']
        for line in lines:
            is_turn = line.startswith("  • ")
            if is_turn:
                row_html.append(
                    f'<p style="margin:1px 0 2px 10px; color:#cccccc;">{escape(line.lstrip(), quote=True)}</p>'
                )
            elif line.startswith(("Aborted:", "中止原因：")):
                row_html.append(f'<p style="margin:2px 0; color:#f08b8b;">{escape(line, quote=True)}</p>')
            elif line.startswith(("Trial backtrack:", "试调回退：")):
                row_html.append(f'<p style="margin:2px 0; color:#f1c58c;">{escape(line, quote=True)}</p>')
            elif line.startswith(("Candidate refinement:", "候选微调：")):
                cr_color = (
                    "#f1c58c"
                    if any(
                        m in line
                        for m in (
                            " · style drift (",
                            " · 风格偏移（",
                            " · no executable proposal",
                            " · 未返回可执行提案",
                        )
                    )
                    else "#9fc6ff"
                )
                row_html.append(f'<p style="margin:2px 0; color:{cr_color};">{escape(line, quote=True)}</p>')
            elif line.startswith(("Compaction:", "上下文压缩：", "Context budget:", "上下文预算：", "Ollama summary:", "Ollama 汇总：", "Trajectory guard:", "轨迹与风格防漂移：", *GROUNDING_DIAG_PREFIXES)):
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
    root_attrs: dict[str, Any] = {"photocoach.run_id": safe_run_id, "openinference.span.kind": "AGENT"}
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
            span_kind = ("LLM" if safe_node in ("reason", "plan") else
                         "TOOL" if safe_node in ("tool", "trial_render") else
                         "GUARDRAIL" if safe_node in ("verify", "reflect", "abort") else "CHAIN")
            span_attrs: dict[str, Any] = {
                "openinference.span.kind": span_kind,
                "agent.node": safe_node,
                "agent.status": safe_status,
                "agent.duration_ms": _safe_opt_float(getattr(span, "duration_ms", 0.0)) or 0.0,
            }
            if getattr(span, "input_tokens", None) is not None:
                span_attrs["llm.input_tokens"] = int(span.input_tokens)
                span_attrs["llm.token_count.prompt"] = int(span.input_tokens)
            if getattr(span, "output_tokens", None) is not None:
                span_attrs["llm.output_tokens"] = int(span.output_tokens)
                span_attrs["llm.token_count.completion"] = int(span.output_tokens)
            detail = sanitize_trace_value(getattr(span, "detail", None) or {}, forbidden_literals=forbidden_literals)
            if isinstance(detail, dict):
                proto = detail.get("protocol")
                if isinstance(proto, str) and proto:
                    span_attrs["llm.protocol"] = proto
                cached_in = detail.get("cached_input_tokens")
                if type(cached_in) is int and cached_in > 0:
                    span_attrs["llm.token_count.prompt_details.cache_read"] = cached_in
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
                export_grounding_otel_attrs(detail, span_attrs)
                if detail.get("has_candidate_refinement") is True:
                    span_attrs["steering.active"] = True
                for src_key, attr_name, expected_kind in (
                    ("candidate_steer_id", "steer_id", "str"),
                    ("candidate_trial_index", "trial_index", "int"),
                    ("steering_within_scope", "within_scope", "bool"),
                    ("candidate_refinement_within_scope", "final_within_scope", "bool"),
                    ("candidate_refinement_has_proposal", "has_proposal", "bool"),
                    ("candidate_refinement_drift_count", "drift_count", "int"),
                ):
                    s_val = detail.get(src_key)
                    if expected_kind == "str" and isinstance(s_val, str) and s_val in _VALID_STEER_IDS:
                        span_attrs[f"steering.{attr_name}"] = s_val
                    elif expected_kind == "bool" and isinstance(s_val, bool):
                        span_attrs[f"steering.{attr_name}"] = s_val
                    elif expected_kind == "int" and isinstance(s_val, int) and not isinstance(s_val, bool):
                        if attr_name == "trial_index":
                            if 1 <= s_val <= 32:
                                span_attrs[f"steering.{attr_name}"] = s_val
                        else:
                            span_attrs[f"steering.{attr_name}"] = max(0, min(64, s_val))
                if safe_node == "reflect" and safe_name == "backtrack_to_best":
                    for b_key in ("from_trial_index", "to_trial_index"):
                        b_val = detail.get(b_key)
                        if isinstance(b_val, int) and not isinstance(b_val, bool) and 1 <= b_val <= 32:
                            span_attrs[f"backtrack.{b_key}"] = b_val
                    for b_key in ("from_score", "to_score"):
                        b_val = detail.get(b_key)
                        if isinstance(b_val, (int, float)) and not isinstance(b_val, bool) and math.isfinite(float(b_val)):
                            span_attrs[f"backtrack.{b_key}"] = round(max(0.0, min(100.0, float(b_val))), 2)
                    b_reason = detail.get("reason")
                    if isinstance(b_reason, str) and b_reason in _VALID_BACKTRACK_REASONS:
                        span_attrs["backtrack.reason"] = b_reason
                if detail.get("backtracked") is True:
                    span_attrs["backtrack.triggered"] = True
                    for src_key, attr_name in (
                        ("backtrack_from_trial_index", "from_trial_index"),
                        ("backtrack_to_trial_index", "to_trial_index"),
                    ):
                        b_val = detail.get(src_key)
                        if isinstance(b_val, int) and not isinstance(b_val, bool) and 1 <= b_val <= 32:
                            span_attrs[f"backtrack.{attr_name}"] = b_val
                    b_reason = detail.get("backtrack_reason")
                    if isinstance(b_reason, str) and b_reason in _VALID_BACKTRACK_REASONS:
                        span_attrs["backtrack.reason"] = b_reason
                c_codes = detail.get("conflict_codes")
                if safe_node == "trial_render" and isinstance(c_codes, (list, tuple)):
                    valid_c = _unique_conflict_codes(c_codes)
                    if valid_c:
                        span_attrs["conflict.codes_count"] = len(valid_c)
                conv_state = detail.get("convergence_state")
                if safe_node == "reflect" and isinstance(conv_state, str) and conv_state in _VALID_CONVERGENCE_STATES:
                    span_attrs["convergence.state"] = conv_state
            with tracer.start_as_current_span(
                f"photocoach.agent.{safe_node or 'step'}.{safe_name or 'op'}",
                attributes=span_attrs,
            ):
                pass
    return True
