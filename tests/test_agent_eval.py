"""Tests for PhotoCoach telemetry, OTel fallback, and 76-scenario v1 vs v2 evaluation harness."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QApplication, QDialog

from photocoach import app as desktop
from photocoach.agent_eval import (
    EVAL_SCENARIOS,
    _prepare_scenario_run,
    run_benchmark,
    write_eval_report,
)
from photocoach.agent_memory import SessionWorkingMemory
from photocoach.agent_runtime import TraceSpan
from photocoach.api_coach import ApiCoach, ApiConfig, FEEDBACK_FIELDS
from photocoach.coach import MockCoach, build_request
from photocoach.coach_ui import ApiSettings, SendReviewDialog
from photocoach.imaging import DecodedPhoto, RawOptions
from photocoach.settings import SettingsStore
from photocoach.telemetry import (
    TraceStore,
    export_otel_spans,
    forbidden_trace_literals,
    format_run_diagnostics_html,
    format_run_diagnostics_text,
    sanitize_trace_value,
    summarize_trace_diagnostics,
)


def test_trace_store_sanitizes_rotates_and_otel_falls_back(tmp_path):
    store = TraceStore(tmp_path / "traces", max_files=3, max_total_bytes=16 * 1024)
    for i in range(5):
        store.record_run(f"run-{i}", {
            "schema_version": 1,
            "note": f"Path C:\\secret\\photo.ARW key sk-abcdef1234567890 run {i}",
        })
    recent = store.load_recent(limit=10)
    assert len(recent) == 3
    joined = json.dumps(recent)
    assert "secret" not in joined and "sk-abcdef" not in joined
    spans = (TraceSpan(0, "observe", "context_ready", 0.0, 1.2, "ok"),)
    # Should return bool cleanly whether opentelemetry is installed or not
    assert isinstance(export_otel_spans("run-0", spans, {"turns": 1}), bool)


def test_trace_store_hardened_sanitization_diagnostics_and_fake_otel(tmp_path, monkeypatch):
    secret_path = Path(r"C:\Users\Sample User\Private Shoot\7C204108.ARW")
    secret_hash = "0123456789abcdef" * 4
    state = SimpleNamespace(source_path=secret_path, photo_id=secret_hash, session_id="sess-secret-99")
    request = SimpleNamespace(photo_id=secret_hash, session_id="sess-secret-99", request_id="run-uuid-42")
    lits = forbidden_trace_literals(state, request)
    assert str(secret_path) in lits and str(secret_path.parents[1]) in lits and secret_hash in lits and "sess-secret-99" in lits

    nested: dict[str, object] = {"leaf": "ok"}
    for _ in range(30):
        nested = {"child": nested}

    # Blocking-fix adversarial edge cases: spaced path tails, punctuation-terminated RAW names, quoted secrets, Auth Basic, comma Bearer
    spaced_samples = sanitize_trace_value({
        "win_spaced": r"Read C:\Users\Sample User\Private Shoot\My Photo.jpg ok",
        "posix_spaced": "/Users/Alice Smith/My Raw/My Shot.jpg ok",
        "quoted_dir": r'Folder "C:\Users\Sample User" opened',
        "ancestor": r"In C:\Users\Sample User here",
        "punct_raw": "Error reading 7C204108.ARW.",
        "quoted_kv": 'api_key="hunter2secret" password=\'my secret\'',
        "auth_basic": "Authorization: Basic dXNlcjpwYXNz",
        "comma_bearer": "Bearer eyJhbGciOiJIUzI1NiJ9, ok",
    }, forbidden_literals=lits)
    assert "Sample User" not in spaced_samples["win_spaced"] and "Photo.jpg" not in spaced_samples["win_spaced"]
    assert "Alice Smith" not in spaced_samples["posix_spaced"] and "Shot.jpg" not in spaced_samples["posix_spaced"]
    assert "Sample User" not in spaced_samples["quoted_dir"]
    assert "Sample User" not in spaced_samples["ancestor"]
    assert "7C204108.ARW" not in spaced_samples["punct_raw"] and spaced_samples["punct_raw"].endswith(".")
    assert "hunter2secret" not in spaced_samples["quoted_kv"] and "my secret" not in spaced_samples["quoted_kv"]
    assert "dXNlcjpwYXNz" not in spaced_samples["auth_basic"]
    assert "eyJhbGciOiJIUzI1NiJ9" not in spaced_samples["comma_bearer"]

    store = TraceStore(tmp_path / "traces")
    payload = {
        "schema_version": 1,
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "photo_id": secret_hash,
        "session_id": "sess-secret-99",
        "request_id": "req-drop-me",
        "source_path": str(secret_path),
        "apiKey": "raw-secret-val",
        "api_key": "sk-secret1234567890",
        "password": "hunter2-password",
        "path": "/Users/Alice Smith/My Raw/.hidden.ARW",
        "raw_path_obj": secret_path,
        "debug_text": (
            f"Read {secret_path} \\\\fileserver\\share\\DSC_0001.NEF /home/alice/shot.photocoach "
            f"~/raw/clip.dng bare_frame.CR3 hash={secret_hash} sk-abcdef1234567890 "
            f"AIzaSyDummyKey1234567890123456 Bearer eyJhbGciOiJIUzI1NiJ9+sig==/end "
            f"https://example.invalid/m?key=secretQueryKey99&token=tok_abc_123 "
            f"api_key=leakSecretValue123\ud800end"
        ),
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "np_flag": np.bool_(True),
        "np_int": np.int64(42),
        "np_float": np.float32(1.5),
        "deep": nested,
        "diagnostics": {
            "per_turn": [{"turn": 1, "status": "final"}],
            "compaction_summary": {"turns_compacted": 1, "total_tokens_saved": 242, "total_images_evicted": 1},
            "ollama_summary": {"max_num_ctx": 24576, "total_eval_ms": 180.0},
        },
        "turns_used": 1,
        "tool_calls_used": 0,
        "trial_renders_used": 0,
        "decision": "stop",
        "can_apply": False,
    }
    saved = store.record_run("run-hardened", payload, forbidden_literals=lits)
    assert saved is not None
    raw_text = saved.read_text(encoding="utf-8")
    for forbidden in (
        "Sample User", "Private Shoot", "7C204108.ARW", "DSC_0001.NEF", "shot.photocoach",
        "clip.dng", "bare_frame.CR3", "fileserver", "Alice Smith", secret_hash,
        "sess-secret-99", "sk-secret", "sk-abcdef", "AIzaSyDummy", "eyJhbGciOiJIUzI1NiJ9",
        "secretQueryKey99", "tok_abc_123", "leakSecretValue123", "raw-secret-val",
        "hunter2-password", "req-drop-me",
    ):
        assert forbidden not in raw_text
    loaded = json.loads(raw_text)
    assert loaded["run_id"] == "run-hardened"
    assert loaded["model"] == "qwen3.6:27b"
    for fk in ("photo_id", "session_id", "request_id", "source_path", "apiKey", "api_key", "password", "path"):
        assert fk not in loaded
    assert loaded["nan_val"] is None and loaded["inf_val"] is None
    assert loaded["np_flag"] is True and loaded["np_int"] == 42 and loaded["np_float"] == 1.5
    assert loaded["raw_path_obj"] == "[redacted-path]"

    # Even if run_id embeds a forbidden literal or key, TraceStore sanitizes both filename and run_id
    bad_id_path = store.record_run("sk-secret1234567890", {"schema_version": 1}, forbidden_literals=lits)
    assert bad_id_path is not None and "sk-secret" not in bad_id_path.name
    assert "sk-secret" not in bad_id_path.read_text(encoding="utf-8")

    # Depth-24 dict collapses cleanly at the dict itself without collapsing its sibling keys
    deep24: dict[str, object] = {"k": "v"}
    for _ in range(24):
        deep24 = {"d": deep24}
    sanitized_24 = sanitize_trace_value(deep24)
    cur = sanitized_24
    for _ in range(24):
        cur = cur["d"]
    assert cur == "[truncated]"

    diag = summarize_trace_diagnostics(loaded)
    assert diag["protocol"] == "ollama" and diag["model"] == "qwen3.6:27b"
    assert diag["per_turn_count"] == 1 and len(diag["per_turn"]) == 1
    assert diag["compaction"]["total_tokens_saved"] == 242
    assert diag["ollama"]["max_num_ctx"] == 24576
    assert summarize_trace_diagnostics(diag) == diag
    legacy_diag = summarize_trace_diagnostics({"run_id": "old-1", "turns_used": 2, "decision": "recommend", "can_apply": True})
    assert legacy_diag["per_turn_count"] == 0 and legacy_diag["per_turn"] == []
    assert legacy_diag["compaction"] is None and legacy_diag["ollama"] is None

    # Corrupt/hostile disk trace files + oversized files + XSS/thinking/path scrubbing
    assert format_run_diagnostics_text([]) != ""
    assert "No local Agent v2 run diagnostics" in format_run_diagnostics_text([], zh=False)
    assert "暂无本地智能体 v2" in format_run_diagnostics_text([], zh=True)
    hostile_path = store.directory / "trace-99999-hostile.json"
    hostile_path.write_text(json.dumps({
        "run_id": "<script>alert(1)</script>",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": True,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "per_turn": [
                "bad-non-dict",
                {
                    "turn": 1,
                    "status": "tool_calls",
                    "thinking": "HOSTILE_THINKING_LEAK",
                    "reasoning_content": "HOSTILE_REASONING_LEAK",
                    "tool_calls": [{"name": "inspect_region_100pct", "ok": True, "duration_ms": 12.5}],
                    "ollama": {
                        "num_ctx": 16384,
                        "thinking_present": True,
                        "thinking_chars": 77,
                        "thinking": "NESTED_THINKING_LEAK",
                        "eval_duration_ms": 120.0,
                        "eval_tok_per_sec": 42.5,
                    },
                },
            ],
            "compaction_summary": {"turns_compacted": 1, "total_tokens_saved": 320, "total_images_evicted": 2},
            "ollama_summary": {"max_num_ctx": 16384, "thinking_turns": 1, "total_eval_ms": 120.0},
        },
        "aborted_reason": r"Failed on C:\Users\Sample User\secret.ARW with sk-secret1234567890",
    }), encoding="utf-8")
    (store.directory / "trace-99998-corrupt.json").write_text("{not valid json", encoding="utf-8")
    (store.directory / "trace-99997-oversized.json").write_bytes(b"x" * (store.max_total_bytes + 128))
    recent_diag = store.load_recent_diagnostics(limit=2)
    assert len(recent_diag) == 2
    assert recent_diag[0]["turns_used"] == 0  # bool rejected cleanly
    assert recent_diag[0]["per_turn_count"] == 1
    assert "HOSTILE_THINKING_LEAK" not in json.dumps(recent_diag)
    assert "HOSTILE_REASONING_LEAK" not in json.dumps(recent_diag)
    assert "NESTED_THINKING_LEAK" not in json.dumps(recent_diag)
    txt_en = format_run_diagnostics_text(recent_diag, zh=False)
    txt_zh = format_run_diagnostics_text(recent_diag, zh=True)
    html_en = format_run_diagnostics_html(recent_diag, zh=False)
    html_zh = format_run_diagnostics_html(recent_diag, zh=True)
    for rendered in (txt_en, txt_zh, html_en, html_zh):
        for forbidden_tok in ("Sample User", "secret.ARW", "sk-secret", "HOSTILE_THINKING_LEAK", "HOSTILE_REASONING_LEAK", "NESTED_THINKING_LEAK"):
            assert forbidden_tok not in rendered
        assert "qwen3.6:27b" in rendered
    assert "<script>" not in html_en and "&lt;script&gt;" in html_en

    # Fake OpenTelemetry tracer checks attribute sanitization & forwarding without installing [otel]
    recorded_spans: list[tuple[str, dict]] = []

    class FakeSpanCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeTracer:
        def start_as_current_span(self, name, attributes=None):
            recorded_spans.append((name, dict(attributes or {})))
            return FakeSpanCtx()

    fake_trace = types.SimpleNamespace(get_tracer=lambda _name: FakeTracer())
    fake_otel = types.ModuleType("opentelemetry")
    fake_otel.trace = fake_trace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_otel)

    spans = (
        TraceSpan(0, "reason", "turn_1_tool_plan", 0.0, 5.0, "ok", 100, 40, detail={
            "protocol": "ollama",
            "compaction": {"tokens_saved": 242, "images_evicted": 1},
            "ollama": {"num_ctx": 24576, "done_reason": "tool_calls", "thinking_present": True, "eval_duration_ms": 120.0},
        }),
        TraceSpan(1, "tool_call", r"C:\Users\Sample User\bad_tool.ARW", 5.0, 1.0, "blocked"),
    )
    assert export_otel_spans(
        "run-otel", spans,
        {"note": "C:\\secret\\a.ARW", "protocol": "ollama"},
        forbidden_literals=lits,
    ) is True
    assert recorded_spans[0][1]["photocoach.note"] == "[redacted-path]"
    span_attrs = recorded_spans[1][1]
    assert span_attrs["llm.protocol"] == "ollama"
    assert span_attrs["ollama.num_ctx"] == 24576 and span_attrs["ollama.thinking_present"] is True
    assert span_attrs["compaction.tokens_saved"] == 242 and span_attrs["compaction.images_evicted"] == 1
    assert "Sample User" not in recorded_spans[2][0]


def test_trace_diagnostics_hardening_edges(tmp_path):
    store = TraceStore(tmp_path / "traces")
    store.record_run("good-1", {
        "schema_version": 1, "protocol": "ollama", "model": "qwen3.6:27b",
        "turns_used": 1, "decision": "stop", "can_apply": False,
    })
    # Deeply nested JSON triggering json.loads RecursionError on disk is skipped cleanly
    deep_raw = '{"a":' * 3500 + '1' + ('}' * 3500)
    (store.directory / "trace-99999-deep.json").write_text(deep_raw, encoding="utf-8")
    # Broken symlink inside trace directory is tolerated without crashing
    broken_link = store.directory / "trace-99998-broken.json"
    try:
        broken_link.symlink_to(tmp_path / "missing-target.json")
    except OSError:
        pass
    loaded = store.load_recent(limit=4)
    assert [row["run_id"] for row in loaded] == ["good-1"]
    assert [row["run_id"] for row in store.load_recent_diagnostics(limit=4)] == ["good-1"]

    # Direct deep-nested dict does not crash sanitize_trace_value
    nested: dict = {"leaf": 1}
    for _ in range(1500):
        nested = {"child": nested}
    assert isinstance(sanitize_trace_value(nested), dict)

    # Huge integers triggering float() OverflowError, negative counts, and split secrets/CJK RAW names
    huge_int = 10 ** 400
    raw_huge = {
        "run_id": "edge-run",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": -3,
        "total_input_tokens": -5,
        "total_output_tokens": 42,
        "aborted_reason": "Authorization: Bearer " + ("x" * 500) + " secret_key=s3cr3t credential=cred99 _DSC1234.NEF，处理7C204108.ARW失败",
        "diagnostics": {
            "ollama_summary": {"total_eval_ms": huge_int, "avg_eval_tok_per_sec": huge_int},
            "fault_recovery": {
                "schema_drifts_recovered": 2,
                "schema_drift_kinds": ["prefixed_tool_name", r"C:\Private\bad.ARW"],
                "repeated_tool_calls_blocked": -1,
                "forced_final_reason": "stall_recovery",
            },
            "per_turn": [
                {
                    "turn": 1,
                    "input_tokens": -1,
                    "output_tokens": 18,
                    "compaction": {"tokens_saved": -5},
                    "ollama": {"eval_duration_ms": huge_int, "eval_tok_per_sec": huge_int, "payload_bytes": huge_int},
                }
            ],
        },
    }
    summary1 = summarize_trace_diagnostics(raw_huge)
    summary2 = summarize_trace_diagnostics(summary1)
    assert summary1 == summary2  # strictly idempotent
    assert summary1["turns_used"] == 0
    assert summary1["total_input_tokens"] is None and summary1["total_output_tokens"] == 42
    assert summary1["ollama"] == {}
    assert summary1["fault_recovery"]["schema_drifts_recovered"] == 2
    assert "repeated_tool_calls_blocked" not in summary1["fault_recovery"]
    assert "bad.ARW" not in json.dumps(summary1["fault_recovery"])
    assert summary1["per_turn"][0]["input_tokens"] is None and summary1["per_turn"][0]["output_tokens"] == 18
    assert summary1["per_turn"][0]["compaction"] == {} and summary1["per_turn"][0]["ollama"] == {}
    for leak in ("xxxx", "s3cr3t", "cred99", "_DSC1234", ".NEF", "7C204108", ".ARW"):
        assert leak not in summary1["aborted_reason"]
    # Format single-side token counts and non-legacy message on 0-turn/aborted empty per_turn
    assert "42 out" in format_run_diagnostics_text([summary1], zh=False)
    empty_aborted = summarize_trace_diagnostics({
        "run_id": "abort-0", "protocol": "gemini", "model": "gemini-3.8-flash",
        "aborted_reason": "Cancelled before turn 1", "total_input_tokens": 120,
    })
    rendered_en = format_run_diagnostics_text([empty_aborted], zh=False)
    rendered_zh = format_run_diagnostics_text([empty_aborted], zh=True)
    assert "No per-turn details recorded." in rendered_en and "legacy" not in rendered_en.lower()
    assert "tokens 120 in" in rendered_en
    assert "无分轮次明细记录。" in rendered_zh and "旧版" not in rendered_zh and "输入 Token 120" in rendered_zh


def test_telemetry_clipping_grounding_sanitization_formatting_and_otel(monkeypatch):
    import sys
    import types
    from dataclasses import dataclass, field
    from photocoach.telemetry import (
        export_otel_spans,
        format_run_diagnostics_html,
        format_run_diagnostics_text,
        summarize_trace_diagnostics,
    )

    hostile_record = {
        "run_id": "run-clip-1",
        "finished_at": 1700000100.0,
        "protocol": "responses",
        "model": "gpt-4.1-mini",
        "turns": 2,
        "tool_calls_used": 2,
        "trial_renders_used": 1,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "clipping_grounding": {
                "whole_clip_kind": "single_channel",
                "whole_white_percent": 250.0,  # out of range -> clamped to 100.0
                "whole_all_white_percent": -5.0,  # negative -> dropped
                "roi_clip_kind": "C:\\Users\\bob\\sk-secret123.arw",  # invalid clip kind/secret -> popped
                "roi_white_percent": float("nan"),  # non-finite -> dropped
                "roi_all_white_percent": 0.0,
                "chromatic_only_trials": 2,
                "neutral_blowout_trials": -3,  # negative -> dropped
                "roi_blowout_trials": True,  # bool rejected -> dropped
                "final_trial_clip_kind": "single_channel",
                "injected_secret": "sk-live-secret-999",
            },
            "per_turn": [],
        },
    }
    summary = summarize_trace_diagnostics(hostile_record)
    cg = summary["clipping_grounding"]
    assert cg["whole_clip_kind"] == "single_channel"
    assert cg["whole_white_percent"] == 100.0
    assert "whole_all_white_percent" not in cg  # negative dropped
    assert "roi_clip_kind" not in cg  # invalid clip kind/secret popped
    assert "roi_white_percent" not in cg  # NaN dropped
    assert cg["roi_all_white_percent"] == 0.0
    assert cg["chromatic_only_trials"] == 2
    assert "neutral_blowout_trials" not in cg  # negative int dropped
    assert "roi_blowout_trials" not in cg  # bool dropped
    assert cg["final_trial_clip_kind"] == "single_channel"
    assert "injected_secret" not in cg
    assert "sk-live-secret-999" not in str(summary)
    assert "bob" not in str(summary)

    # Idempotency when re-summarizing a sanitized summary wrapped as diagnostics
    summary2 = summarize_trace_diagnostics({
        **hostile_record,
        "diagnostics": {"clipping_grounding": dict(cg), "per_turn": []},
    })
    assert summary2["clipping_grounding"] == cg

    # EN / ZH Run Diagnostics text + darkroom HTML formatting
    rec_for_fmt = {
        **hostile_record,
        "diagnostics": {
            "clipping_grounding": {
                "whole_clip_kind": "single_channel",
                "whole_white_percent": 8.4,
                "whole_all_white_percent": 0.0,
                "roi_clip_kind": "single_channel",
                "roi_white_percent": 31.2,
                "roi_all_white_percent": 0.0,
                "chromatic_only_trials": 1,
                "neutral_blowout_trials": 0,
                "roi_blowout_trials": 0,
                "final_trial_clip_kind": "single_channel",
            },
            "per_turn": [],
        },
    }
    en_text = format_run_diagnostics_text([rec_for_fmt], zh=False)
    zh_text = format_run_diagnostics_text([rec_for_fmt], zh=True)
    assert "Clipping grounding:" in en_text
    assert "single_channel" in en_text
    assert "高光溢出核验：" in zh_text

    en_html = format_run_diagnostics_html([rec_for_fmt], zh=False)
    zh_html = format_run_diagnostics_html([rec_for_fmt], zh=True)
    assert "#9fc6ff" in en_html and "Clipping grounding:" in en_html
    assert "#9fc6ff" in zh_html and "高光溢出核验：" in zh_html

    # Zero-noise omission when whole frame, ROI, and trials have no clipping activity
    clean_record = {
        "run_id": "run-clean-1",
        "finished_at": 1700000200.0,
        "protocol": "responses",
        "model": "gpt-4.1-mini",
        "turns": 1,
        "tool_calls_used": 0,
        "trial_renders_used": 0,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "clipping_grounding": {
                "whole_clip_kind": "none",
                "whole_white_percent": 0.0,
                "whole_all_white_percent": 0.0,
                "roi_clip_kind": "",
                "roi_white_percent": 0.0,
                "roi_all_white_percent": 0.0,
                "chromatic_only_trials": 0,
                "neutral_blowout_trials": 0,
                "roi_blowout_trials": 0,
                "final_trial_clip_kind": "",
            },
            "per_turn": [],
        },
    }
    assert "Clipping grounding:" not in format_run_diagnostics_text([clean_record], zh=False)
    assert "高光溢出核验：" not in format_run_diagnostics_text([clean_record], zh=True)

    # OTel span attribute export (clipping.* namespace)
    recorded_spans = []

    class _FakeSpanCtx:
        def __init__(self, name, attributes=None):
            recorded_spans.append((name, dict(attributes or {})))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _FakeTracer:
        def start_as_current_span(self, name, attributes=None):
            return _FakeSpanCtx(name, attributes)

    fake_trace_mod = types.SimpleNamespace(get_tracer=lambda _name: _FakeTracer())
    fake_otel_pkg = types.SimpleNamespace(trace=fake_trace_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_otel_pkg)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod)

    @dataclass
    class _Span:
        node: str
        name: str
        status: str = "ok"
        duration_ms: float = 12.5
        input_tokens: int | None = 100
        output_tokens: int | None = 40
        detail: dict = field(default_factory=dict)

    exported = export_otel_spans(
        "run-otel-1",
        (
            _Span(
                node="reflect",
                name="trial_1",
                detail={
                    "highlight_clip_kind": "single_channel",
                    "roi_highlight_clip_kind": "single_channel",
                    "white_percent": 8.4,
                    "all_white_percent": 0.0,
                    "roi_all_white_percent": 0.0,
                    "chromatic_ceiling_only": True,
                    "all_channels_ceiling_delta": 0.0,
                    "chromatic_only_trials": 1,
                    "neutral_blowout_trials": 0,
                },
            ),
        ),
        attributes={"session_secret": "sk-forbidden-xyz"},
        forbidden_literals=("sk-forbidden-xyz",),
    )
    assert exported is True
    span_names = [n for n, _ in recorded_spans]
    assert "photocoach.agent.reflect.trial_1" in span_names
    trial_attrs = dict(recorded_spans)[ "photocoach.agent.reflect.trial_1" ]
    assert trial_attrs["clipping.highlight_clip_kind"] == "single_channel"
    assert trial_attrs["clipping.roi_highlight_clip_kind"] == "single_channel"
    assert trial_attrs["clipping.white_percent"] == 8.4
    assert trial_attrs["clipping.all_white_percent"] == 0.0
    assert trial_attrs["clipping.chromatic_ceiling_only"] is True
    assert trial_attrs["clipping.chromatic_only_trials"] == 1
    assert trial_attrs["clipping.neutral_blowout_trials"] == 0


def test_eval_benchmark_v2_beats_v1_and_writes_artifacts(tmp_path, monkeypatch):
    assert len(EVAL_SCENARIOS) == 76
    expected_categories = {
        "underexposure", "highlights", "color_cast", "abstention",
        "detail_gate", "self_repair", "memory_masks", "safety_fault",
        "follow_up", "anti_halo", "full_retouch", "lateral_ca", "tool_validation",
        "advisory_restraint", "mcp_session", "preset_guidance", "trial_ledger",
        "roi_pointing", "vlm_fault_recovery", "inventory_introspection",
        "candidate_steering", "trajectory_style_guard", "context_budget",
        "channel_clipping_grounding",
    }
    assert {s.category for s in EVAL_SCENARIOS} == expected_categories

    # Offline evaluation must make zero external HTTP requests or Windows credential reads.
    def _no_network(*args, **kwargs):
        raise AssertionError("Offline eval benchmark attempted network access")

    import socket
    monkeypatch.setattr(http.client, "HTTPSConnection", _no_network)
    monkeypatch.setattr(http.client, "HTTPConnection", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    import photocoach.credentials as creds
    monkeypatch.setattr(creds, "_load_api", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No credential API loads")))
    monkeypatch.setattr(creds.WindowsCredentialStore, "read", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No credential reads")))

    report = write_eval_report(tmp_path)
    assert report["scenario_count"] == 76 and report["category_count"] == 24
    v1 = report["v1_baseline"]
    v2 = report["v2_industrial_agent"]
    assert v2["scenario_pass_rate"] > v1["scenario_pass_rate"]
    assert v2["scenario_pass_rate"] == 1.0
    assert v1["scenario_pass_rate"] < 0.5
    assert v2["self_repair_recovery_rate"] == 1.0 and v1["self_repair_recovery_rate"] == 0.0
    assert v2["detail_evidence_compliance_rate"] == 1.0
    assert v2["abstention_accuracy"] == 1.0 and v1["abstention_accuracy"] < 1.0
    assert v2["fault_resilience_rate"] == 1.0 and v1["fault_resilience_rate"] == 1.0
    assert v2["follow_up_accuracy"] == 1.0 and v1["follow_up_accuracy"] == 1.0
    assert v2["anti_halo_pass_rate"] == 1.0 and v1["anti_halo_pass_rate"] == 0.0
    assert v2["full_retouch_completion_rate"] == 1.0 and v1["full_retouch_completion_rate"] == 0.0
    assert v2["lateral_ca_compliance_rate"] == 1.0 and v1["lateral_ca_compliance_rate"] == 0.0
    assert v2["tool_validation_recovery_rate"] == 1.0 and v1["tool_validation_recovery_rate"] == 0.0
    assert v2["advisory_restraint_rate"] == 1.0 and v1["advisory_restraint_rate"] == 0.0
    assert v2["mcp_session_gating_rate"] == 1.0 and v1["mcp_session_gating_rate"] == 0.0
    assert v2["preset_guidance_rate"] == 1.0 and v1["preset_guidance_rate"] == 0.0
    assert v2["trial_ledger_backtrack_rate"] == 1.0 and v1["trial_ledger_backtrack_rate"] == 0.0
    assert v2["roi_pointing_probe_rate"] == 1.0 and v1["roi_pointing_probe_rate"] == 0.0
    assert v2["vlm_fault_recovery_rate"] == 1.0 and v1["vlm_fault_recovery_rate"] == 0.0
    assert v2["inventory_introspection_rate"] == 1.0 and v1["inventory_introspection_rate"] == 0.0
    assert v2["candidate_steering_rate"] == 1.0 and v1["candidate_steering_rate"] == 0.0
    assert v2["trajectory_style_guard_rate"] == 1.0 and v1["trajectory_style_guard_rate"] == 0.2
    assert v2["context_budget_replay_rate"] == 1.0 and v1["context_budget_replay_rate"] == 0.0
    assert v2["channel_clipping_grounding_rate"] == 1.0 and v1["channel_clipping_grounding_rate"] == 0.0
    assert set(v2["category_summary"]) == expected_categories
    assert all(row["pass_rate"] == 1.0 for row in v2["category_summary"].values())
    assert (tmp_path / "benchmark.json").is_file() and (tmp_path / "benchmark.md").is_file()
    md = (tmp_path / "benchmark.md").read_text(encoding="utf-8")
    assert "76 deterministic scenarios across 24 categories" in md
    assert "| `advisory_restraint` | 4 | 0/4 | 4/4 | +4 |" in md
    assert "| `mcp_session` | 2 | 0/2 | 2/2 | +2 |" in md
    assert "| `preset_guidance` | 3 | 0/3 | 3/3 | +3 |" in md
    assert "| `trial_ledger` | 3 | 0/3 | 3/3 | +3 |" in md
    assert "| `roi_pointing` | 3 | 0/3 | 3/3 | +3 |" in md
    assert "| `vlm_fault_recovery` | 3 | 0/3 | 3/3 | +3 |" in md
    assert "| `inventory_introspection` | 2 | 0/2 | 2/2 | +2 |" in md
    assert "| `candidate_steering` | 3 | 0/3 | 3/3 | +3 |" in md
    assert "| `trajectory_style_guard` | 5 | 1/5 | 5/5 | +4 |" in md
    assert "| `context_budget` | 3 | 0/3 | 3/3 | +3 |" in md
    assert "| `channel_clipping_grounding` | 3 | 0/3 | 3/3 | +3 |" in md


def test_eval_cli_script_and_mock_follow_up_verdict_alignment(tmp_path):
    out_dir = tmp_path / "cli-eval"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "run_agent_eval.py"), "--output", str(out_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    assert "76 deterministic scenarios across 24 categories" in proc.stdout
    assert (out_dir / "benchmark.json").is_file() and (out_dir / "benchmark.md").is_file()

    # Check trajectory_guard telemetry idempotency, path sanitization, and EN/ZH formatting
    tg_rec = {
        "run_id": "r36-tg-test",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": 3,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "per_turn": [{"turn": 1, "status": "final"}],
            "trajectory_guard": {
                "trajectory_active": True,
                "style_profile_active": True,
                "snapshots_analyzed": 4,
                "style_profile_samples": 4,
                "trajectory_risk": "high",
                "guard_triggers": 1,
                "style_drift_triggers": 1,
                "final_within_guard": True,
                "overcooking_violations": [],
                "reversal_violations": [],
                "style_drift_parameters": [r"C:\Private\bad.ARW", "saturation"],
            },
        },
    }
    tg_s1 = summarize_trace_diagnostics(tg_rec)
    assert summarize_trace_diagnostics(tg_s1) == tg_s1
    tg_en = format_run_diagnostics_text([tg_s1], zh=False)
    tg_zh = format_run_diagnostics_text([tg_s1], zh=True)
    tg_html = format_run_diagnostics_html([tg_s1], zh=False)
    assert "Trajectory guard:" in tg_en and "轨迹与风格防漂移：" in tg_zh
    assert "Trajectory guard:" in tg_html and "bad.ARW" not in tg_en and "bad.ARW" not in tg_zh

    # Check Round 37 token_budget_summary + per-turn token_budget idempotency and EN/ZH formatting
    tb_rec = {
        "run_id": "r37-tb-test",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": 2,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "per_turn": [{
                "turn": 1,
                "status": "tool_calls",
                "token_budget": {
                    "system_tokens": 7900,
                    "text_tokens": 2800,
                    "image_tokens": 5200,
                    "tool_schema_tokens": 2950,
                    "format_schema_tokens": 0,
                    "reserved_output_tokens": 4096,
                    "overhead_tokens": 1024,
                    "estimated_prompt_tokens": 19874,
                    "estimated_total_tokens": 23970,
                    "image_count": 2,
                    "tool_image_count": 0,
                    "context_limit": 24576,
                    "headroom_tokens": 606,
                    "overflow_tokens": 0,
                    "utilization_pct": 97.5,
                    "capped_at_max_ctx": False,
                },
            }],
            "token_budget_summary": {
                "turns_measured": 2,
                "peak_estimated_prompt_tokens": 19874,
                "peak_estimated_total_tokens": 23970,
                "peak_text_tokens": 10700,
                "peak_image_tokens": 7800,
                "peak_tool_schema_tokens": 2950,
                "peak_format_schema_tokens": 1572,
                "max_context_limit": 32768,
                "min_headroom_tokens": 606,
                "max_overflow_tokens": 0,
                "max_utilization_pct": 97.5,
                "capped_turns": 0,
            },
        },
    }
    tb_s1 = summarize_trace_diagnostics(tb_rec)
    assert summarize_trace_diagnostics(tb_s1) == tb_s1
    tb_en = format_run_diagnostics_text([tb_s1], zh=False)
    tb_zh = format_run_diagnostics_text([tb_s1], zh=True)
    tb_html = format_run_diagnostics_html([tb_s1], zh=False)
    assert "Context budget:" in tb_en and "budget(" in tb_en and "min headroom=606" in tb_en
    assert "上下文预算：" in tb_zh and "预算(" in tb_zh and "最小余量=606" in tb_zh
    assert "Context budget:" in tb_html

    # Cross-check MockCoach verdicts on the follow-up scenarios where MockCoach matches expectations.
    mem = SessionWorkingMemory()
    mock = MockCoach()
    for sc in EVAL_SCENARIOS:
        if sc.follow_up_kind in ("helped", "reverted", "no_edits"):
            _, _, _, req = _prepare_scenario_run(sc, mem)
            fb = mock.analyze(req)
            assert fb.agent_plan is not None
            assert fb.agent_plan.decision == sc.expected_decision
            assert fb.follow_up_context is not None


def test_mainwindow_multi_turn_agent_loop_end_to_end(tmp_path, monkeypatch):
    qt_app = QApplication.instance() or QApplication([])
    settings_path = tmp_path / "settings.json"
    window = desktop.MainWindow(settings_store=SettingsStore(settings_path))
    try:
        linear = np.full((160, 240, 3), 0.12, dtype=np.float32)
        linear[:, 120:, :] = 0.25
        linear.setflags(write=False)
        meta = {
            "sha256": "e2e-photo-hash",
            "photo_id": "e2e-photo-hash",
            "half_size": False,
            "output_size": (240, 160),
            "visible_size": (240, 160),
            "orientation_flip": 0,
        }
        decoded = DecodedPhoto(linear, meta, RawOptions(), False, tmp_path / "sample.ARW")
        monkeypatch.setattr(window.engine.cache, "get", lambda *a, **kw: decoded)
        window.store.activate(tmp_path / "sample.ARW", "e2e-photo-hash")
        window._set_controls(True)
        window.style_memory_enabled.setChecked(True)
        window.api_settings = ApiSettings(
            ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini"),
            {"call_limit": 8},
            "dummy-key",
        )
        window.coach_mode.setCurrentIndex(1)

        preview = np.full((64, 96, 3), 85, dtype=np.uint8)
        window.question.setText("Sharpen slightly and brighten center.")
        request = build_request(window.store.current, window.store.current, [], preview, preview,
                                question=window.question.text(), source_size=(240, 160))

        # Verify SendReviewDialog exposes Auto adaptive controls defaulting to cloud safety cap (5 turns)
        dlg = SendReviewDialog(window, request, window.api_settings.config, window.api_budget)
        assert dlg.agent_loop_enabled.isChecked() and dlg.selected_turn_policy() == "auto" and dlg.selected_max_turns() == 5
        dlg.deleteLater()

        class AcceptReview:
            include_before = SimpleNamespace(isChecked=lambda: False)
            skip_session = SimpleNamespace(isChecked=lambda: False)
            def __init__(self, *args):
                pass
            def exec(self):
                return QDialog.DialogCode.Accepted
            def selected_max_turns(self):
                return 3
            def deleteLater(self):
                pass

        turn = {"n": 0}
        def transport(cfg, key, payload_bytes, cancel):
            turn["n"] += 1
            if turn["n"] == 1:
                return 200, json.dumps({
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [
                        {"functionCall": {"id": "c1", "name": "inspect_region_100pct",
                                          "args": {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}},
                         "thoughtSignature": "sig-1"}
                    ]}}],
                    "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 20},
                }).encode()
            if turn["n"] == 2:
                return 200, json.dumps({
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [
                        {"functionCall": {"id": "c2", "name": "propose_and_preview_trial", "args": {
                            "actions": [
                                {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                                {"operation": "set", "parameter": "detail.sharpening", "value": 30},
                            ],
                            "workflow": {
                                "version": 1, "decision": "recommend",
                                "objective": "Brighten midtones and add light sharpening after 100% check.",
                                "findings": [{"region": "center", "observation": "Dim edge.",
                                              "interpretation": "Moderate EV and sharpening trial.",
                                              "category": "technical", "confidence": "medium"}],
                                "checks": [{"region": "center", "metric": "mean_luminance", "direction": "increase",
                                            "expectation": "Center luminance rises cleanly."}],
                                "uncertainty": "Confirm visual edge quality in 100% crop.",
                            },
                        }}, "thoughtSignature": "sig-2"}
                    ]}}],
                    "usageMetadata": {"promptTokenCount": 140, "candidatesTokenCount": 35},
                }).encode()
            ans = {f: "Verified after 100% crop and trial preview." for f in FEEDBACK_FIELDS}
            ans["actions"] = [
                {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                {"operation": "set", "parameter": "detail.sharpening", "value": 30},
            ]
            ans["workflow"] = {
                "version": 1, "decision": "recommend",
                "objective": "Brighten midtones and add light sharpening after 100% check.",
                "findings": [{"region": "center", "observation": "Dim edge.",
                              "interpretation": "Moderate EV and sharpening trial.",
                              "category": "technical", "confidence": "medium"}],
                "checks": [{"region": "center", "metric": "mean_luminance", "direction": "increase",
                            "expectation": "Center luminance rises cleanly."}],
                "uncertainty": "Confirm visual edge quality in 100% crop.",
            }
            return 200, json.dumps({
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(ans)}]}}],
                "usageMetadata": {"promptTokenCount": 190, "candidatesTokenCount": 60},
            }).encode()

        monkeypatch.setattr(desktop, "SendReviewDialog", AcceptReview)
        monkeypatch.setattr(desktop, "ApiCoach", lambda cfg, key: ApiCoach(cfg, key, transport=transport))
        job = desktop.Job("api_prepare", window._generation, lambda: None, window.store.current, window._coach_generation)
        window.review_api_request(request, job)

        import time as _t
        deadline = _t.monotonic() + 10.0
        while (window._network_active is not None or window._active is not None or window.coach_text._feedback is None) and _t.monotonic() < deadline:
            qt_app.processEvents()
            _t.sleep(0.01)

        fb = window.coach_text._feedback
        assert fb is not None
        assert fb.agent_report is not None and fb.agent_report.can_apply is True
        assert len(fb.inspected_crops) == 1 and len(fb.agent_trace) >= 5
        assert window.api_budget.attempts == 3 and window.api_budget.in_flight == 0
        recent_traces = window.trace_store.load_recent(5)
        assert len(recent_traces) == 1
        trace_doc = recent_traces[0]
        assert trace_doc["protocol"] == "gemini"
        assert len(trace_doc["diagnostics"]["per_turn"]) == 3
        assert "compaction_summary" in trace_doc["diagnostics"]
        assert trace_doc["diagnostics"]["ollama_summary"] is None
        trace_raw = json.dumps(trace_doc)
        assert "sample.ARW" not in trace_raw and "e2e-photo-hash" not in trace_raw
        assert len(window.agent_memory.entries()) == 1

        # Open Run diagnostics via Reply options and confirm sanitized Gemini run renders cleanly
        window.coach_response.diagnostics_action.trigger()
        qt_app.processEvents()
        assert window.coach_response.reader.isVisible()
        assert window.coach_response.diagnostics_visible
        diag_text = window.coach_response.reader_diagnostics_view.toPlainText()
        assert "gemini-3.8-flash" in diag_text and "3 turns" in diag_text
        assert "sample.ARW" not in diag_text and "e2e-photo-hash" not in diag_text
        window.coach_response.reader.hide()

        # Open trial dialog and verify 100% crop widget is visible
        window.coach_response.open_trial()
        assert not window.coach_response.trial_crop_box.isHidden()
        window.coach_response.trial.hide()

        # Explicit HITL Apply -> 1 undoable transaction -> Undo restores cleanly
        assert window._apply_coach_suggestion(0) is True
        assert window.store.current.exposure_ev == 0.35
        assert window.store.current.detail.sharpening == 30.0
        assert window.agent_memory.entries()[-1].applied is True
        assert len(window.style_memory.preferences()) >= 1
        window.undo()
        assert window.store.current.exposure_ev == 0.0 and window.store.current.detail.sharpening == 0.0
    finally:
        window._close_approved = True
        window.close()
        window.deleteLater()
        qt_app.processEvents()
