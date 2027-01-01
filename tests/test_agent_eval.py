"""Tests for PhotoCoach telemetry, OTel fallback, and 101-scenario v1 vs v2 evaluation harness."""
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


def test_trace_sanitizes_dotted_and_spaced_path_components():
    # Synthetic paths only: intermediate dots or spaces are not a file boundary.
    paths = (
        r"E:\Synthetic\v0.12.3-verified\PrivateClient\Alice\My Shot.ARW",
        "/tmp/v0.12.3-verified/PrivateClient/Alice/My Shot.NEF",
        r"\\server\share\v0.12.3-verified\PrivateClient\Alice\My Shot.ARW",
        r"E:\Synthetic\release.v1 folder\PrivateClient\Alice\My Shot.ARW",
        "/tmp/release.v1 folder/PrivateClient/Alice/My Shot.NEF",
    )
    for path in paths:
        for literals in ((), (path,)):
            cleaned = sanitize_trace_value(f"Read {path}. ok", forbidden_literals=literals)
            for token in ("PrivateClient", "Alice", "My Shot", "v0.12.3", "release.v1", "folder"):
                assert token not in cleaned
            assert cleaned.endswith(". ok")


def test_trace_store_hardened_sanitization_diagnostics_and_fake_otel(tmp_path, monkeypatch):
    secret_path = Path(r"C:\Users\ExampleUser\Private Shoot\7C204108.ARW")
    secret_hash = "0123456789abcdef" * 4
    state = SimpleNamespace(source_path=secret_path, photo_id=secret_hash, session_id="sess-secret-99")
    request = SimpleNamespace(photo_id=secret_hash, session_id="sess-secret-99", request_id="run-uuid-42")
    lits = forbidden_trace_literals(state, request)
    assert str(secret_path) in lits and secret_hash in lits and "sess-secret-99" in lits
    if len(secret_path.parents) > 1:
        assert str(secret_path.parents[1]) in lits

    nested: dict[str, object] = {"leaf": "ok"}
    for _ in range(30):
        nested = {"child": nested}

    # Blocking-fix adversarial edge cases: spaced path tails, punctuation-terminated RAW names, quoted secrets, Auth Basic, comma Bearer
    spaced_samples = sanitize_trace_value({
        "win_spaced": r"Read C:\Users\ExampleUser\Private Shoot\My Photo.jpg ok",
        "posix_spaced": "/Users/Alice Smith/My Raw/My Shot.jpg ok",
        "quoted_dir": r'Folder "C:\Users\ExampleUser" opened',
        "ancestor": r"In C:\Users\ExampleUser here",
        "punct_raw": "Error reading 7C204108.ARW.",
        "quoted_kv": 'api_key="hunter2secret" password=\'my secret\'',
        "auth_basic": "Authorization: Basic dXNlcjpwYXNz",
        "comma_bearer": "Bearer eyJhbGciOiJIUzI1NiJ9, ok",
    }, forbidden_literals=lits)
    assert "ExampleUser" not in spaced_samples["win_spaced"] and "Photo.jpg" not in spaced_samples["win_spaced"]
    assert "Alice Smith" not in spaced_samples["posix_spaced"] and "Shot.jpg" not in spaced_samples["posix_spaced"]
    assert "ExampleUser" not in spaced_samples["quoted_dir"]
    assert "ExampleUser" not in spaced_samples["ancestor"]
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
        "ExampleUser", "Private Shoot", "7C204108.ARW", "DSC_0001.NEF", "shot.photocoach",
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
        "aborted_reason": r"Failed on C:\Users\ExampleUser\secret.ARW with sk-secret1234567890",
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
        for forbidden_tok in ("ExampleUser", "secret.ARW", "sk-secret", "HOSTILE_THINKING_LEAK", "HOSTILE_REASONING_LEAK", "NESTED_THINKING_LEAK"):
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
        TraceSpan(1, "tool_call", r"C:\Users\ExampleUser\bad_tool.ARW", 5.0, 1.0, "blocked"),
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
    assert "ExampleUser" not in recorded_spans[2][0]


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


def test_raw_quality_set_replay_is_read_only_and_detects_changed_inputs(tmp_path, monkeypatch):
    import pytest
    from scripts import verify_coach_agent as verifier
    from photocoach.agent_eval_fixtures import _render_scene

    src = tmp_path / "private.ARW"
    src.write_bytes(b"synthetic raw")
    manifest = tmp_path / "cases.json"
    case = dict(id="case-1", file=src.name, roi=[.34, .25, .65, .75], direction="increase")
    manifest.write_text(json.dumps([case]), encoding="utf-8")

    class Engine:
        def load(self, path):
            return SimpleNamespace(metadata={"sha256": verifier.sha256_file(path)}), None
        def _source_size(self, state, *, for_detail):
            return (96, 64)
        def render_trial_values(self, state, values, *, source_size):
            return _render_scene(np.full((64, 96, 3), .12, np.float32), source_size, values)
        def clear(self):
            pass

    monkeypatch.setattr(verifier, "PreviewEngine", Engine)
    result = verifier.run_quality_set(tmp_path, manifest, tmp_path / "one", sheets=True)
    report = tmp_path / "one" / "report.json"
    assert src.read_bytes() == b"synthetic raw" and result["sources_unchanged"] and not result["failures"]
    assert src.name not in report.read_text(encoding="utf-8")
    assert (tmp_path / "one" / "case-case-1.png").is_file()
    trials = result["cases"][0]["trials"]
    assert trials["target"]["roi_delta"] > 0 > trials["reverse"]["roi_delta"]
    assert verifier.run_quality_set(tmp_path, manifest, tmp_path / "two", expect=report) == result
    assert not list((tmp_path / "two").glob("*.png"))
    manifest.write_text(json.dumps([dict(case, direction="decrease")]), encoding="utf-8")
    with pytest.raises(ValueError, match="Reference inputs"):
        verifier.run_quality_set(tmp_path, manifest, tmp_path / "changed", expect=report)
    for invalid in ([case, case], [dict(case, file="../private.ARW")], [dict(case, roi=None)], []):
        manifest.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            verifier.run_quality_set(tmp_path, manifest, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_eval_benchmark_v2_beats_v1_and_writes_artifacts(tmp_path, monkeypatch):
    assert len(EVAL_SCENARIOS) == 101
    expected_categories = {
        "underexposure", "highlights", "color_cast", "abstention",
        "detail_gate", "self_repair", "memory_masks", "safety_fault",
        "follow_up", "anti_halo", "full_retouch", "lateral_ca", "tool_validation",
        "advisory_restraint", "mcp_session", "preset_guidance", "trial_ledger",
        "roi_pointing", "vlm_fault_recovery", "inventory_introspection",
        "candidate_steering", "trajectory_style_guard", "context_budget",
        "channel_clipping_grounding", "curve_tonal_grounding", "shadow_crush_grounding",
        "color_balance_grounding", "local_mask_stack_grounding", "multi_action_convergence",
        "batch_retouch_gate",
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
    monkeypatch.setattr(creds, "_load_keychain_api", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No Keychain loads")))
    monkeypatch.setattr(creds.WindowsCredentialStore, "read", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No credential reads")))
    monkeypatch.setattr(creds.MacOSKeychainStore, "read", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No Keychain reads")))

    report = write_eval_report(tmp_path)
    assert report["scenario_count"] == 101 and report["category_count"] == 30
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
    assert v2["curve_tonal_grounding_rate"] == 1.0 and v1["curve_tonal_grounding_rate"] == 0.25
    assert v2["shadow_crush_grounding_rate"] == 1.0 and v1["shadow_crush_grounding_rate"] == 0.25
    assert v2["color_balance_grounding_rate"] == 1.0 and v1["color_balance_grounding_rate"] == 0.25
    assert v2["local_mask_stack_grounding_rate"] == 1.0 and v1["local_mask_stack_grounding_rate"] == 0.25
    assert v2["multi_action_convergence_rate"] == 1.0 and v1["multi_action_convergence_rate"] == 0.25
    assert v2["batch_retouch_gate_rate"] == 1.0 and v1["batch_retouch_gate_rate"] == 0.0
    assert set(v2["category_summary"]) == expected_categories
    assert all(row["pass_rate"] == 1.0 for row in v2["category_summary"].values())
    assert (tmp_path / "benchmark.json").is_file() and (tmp_path / "benchmark.md").is_file()
    md = (tmp_path / "benchmark.md").read_text(encoding="utf-8")
    assert "101 deterministic scenarios across 30 categories" in md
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
    assert "| `curve_tonal_grounding` | 4 | 1/4 | 4/4 | +3 |" in md
    assert "| `shadow_crush_grounding` | 4 | 1/4 | 4/4 | +3 |" in md
    assert "| `color_balance_grounding` | 4 | 1/4 | 4/4 | +3 |" in md
    assert "| `local_mask_stack_grounding` | 4 | 1/4 | 4/4 | +3 |" in md
    assert "| `multi_action_convergence` | 4 | 1/4 | 4/4 | +3 |" in md
    assert "| `batch_retouch_gate` | 5 | 0/5 | 5/5 | +5 |" in md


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
    assert "101 deterministic scenarios across 30 categories" in proc.stdout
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


def test_telemetry_curve_grounding_sanitization_formatting_and_otel(monkeypatch):
    import json
    import sys
    import types
    from dataclasses import dataclass, field
    from photocoach.telemetry import (
        export_otel_spans,
        format_run_diagnostics_html,
        format_run_diagnostics_text,
        summarize_trace_diagnostics,
    )

    hostile = {
        "run_id": "r39-crv-test",
        "protocol": "gemini",
        "model": "gemini-3.8-flash",
        "turns_used": 3,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "per_turn": [{"turn": 1, "status": "final"}],
            "curve_grounding": {
                "baseline_status": "identity",
                "baseline_black_point_y": -0.5,
                "baseline_midtone_max_slope": 25000.0,
                "curve_trials": 2,
                "guard_triggered_trials": 1,
                "non_monotonic_trials": 0,
                "washed_black_trials": True,  # invalid bool -> ignored/dropped
                "crushed_shadow_trials": 0,
                "steep_midtone_trials": 0,
                "matte_intent_trials": 0,
                "final_curve_status": "clean",
                "final_black_point_y": 0.0,
                "final_midtone_max_slope": 1.35,
                "injected_path": r"C:\secret\crv_01.ARW",
            },
        },
    }
    s1 = summarize_trace_diagnostics(hostile)
    s2 = summarize_trace_diagnostics(s1)
    assert s1 == s2
    cg = s1["curve_grounding"]
    assert cg["baseline_black_point_y"] == 0.0
    assert cg["baseline_midtone_max_slope"] == 10000.0
    assert "washed_black_trials" not in cg
    assert "injected_path" not in cg and "crv_01" not in json.dumps(s1)

    en_txt = format_run_diagnostics_text([s1], zh=False)
    zh_txt = format_run_diagnostics_text([s1], zh=True)
    en_html = format_run_diagnostics_html([s1], zh=False)
    assert "Curve grounding:" in en_txt
    assert "曲线影调核验：" in zh_txt
    assert "#9fc6ff" in en_html and "Curve grounding:" in en_html

    # Zero-noise omission when no curve trials occurred and baseline was identity
    idle = json.loads(json.dumps(s1))
    idle["curve_grounding"]["curve_trials"] = 0
    idle["curve_grounding"]["guard_triggered_trials"] = 0
    idle["curve_grounding"]["final_curve_status"] = "identity"
    assert "Curve grounding:" not in format_run_diagnostics_text([idle], zh=False)
    assert "曲线影调核验：" not in format_run_diagnostics_text([idle], zh=True)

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
        "r39-crv-otel",
        (
            _Span(node="observe", name="obs", detail={"curve_status": "identity"}),
            _Span(
                node="finalize",
                name="fin",
                detail={
                    "curve_baseline_status": "identity",
                    "final_curve_status": "clean",
                    "curve_trials": 2,
                    "curve_guard_triggered_trials": 1,
                },
            ),
        ),
    )
    assert exported is True
    by_name = dict(recorded_spans)
    assert by_name["photocoach.agent.observe.obs"]["curve.status"] == "identity"
    assert by_name["photocoach.agent.finalize.fin"]["curve.final_status"] == "clean"
    assert by_name["photocoach.agent.finalize.fin"]["curve.trials"] == 2
    assert by_name["photocoach.agent.finalize.fin"]["curve.guard_triggered_trials"] == 1


def test_telemetry_candidate_refinement_and_backtrack_sanitization_formatting_and_otel(monkeypatch):
    import ast
    import json
    from pathlib import Path
    import sys
    import types
    from dataclasses import dataclass, field
    import photocoach.agent_runtime as ar
    from photocoach.coach_actions import CANDIDATE_STEER_LABELS, CANDIDATE_STEER_ORDER, _STEER_ROOT_NAMES
    import photocoach.telemetry as tel

    # 1. Headless isolation & contract sync with coach_actions / agent_runtime
    for mod_name in ("telemetry.py", "agent_runtime.py"):
        src_path = Path(__file__).resolve().parents[1] / "src" / "photocoach" / mod_name
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("PySide6") for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("PySide6")

    assert tel._VALID_STEER_IDS == frozenset(CANDIDATE_STEER_ORDER)
    assert tel._STEER_LABELS_EN_ZH == CANDIDATE_STEER_LABELS
    assert tel._STEER_ROOT_NAMES_EN_ZH == _STEER_ROOT_NAMES
    assert tel._VALID_BACKTRACK_REASONS == ar._VALID_BACKTRACK_REASONS

    # 2. Hostile sanitization, clamping & idempotence
    hostile = {
        "run_id": "r41-diag-hostile",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": 3,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "per_turn": [{"turn": 1, "status": "final"}],
            "candidate_refinement": {
                "steer_id": "protect_highlights",
                "trial_index": 2,
                "selected_subset_only": True,
                "has_proposal": True,
                "within_scope": True,
                "changed": [
                    "highlights",
                    "local_gradients.feather",
                    "\x00",
                    "raw_internal_key",
                    "style drift",
                    "[redacted-path]",
                    123,
                    "",
                ] + ["whites" for _ in range(12)],
                "out_of_scope": [],
                "magnitude_violations": [],
                "secret_path": r"C:\Private\r41_secret.ARW",
            },
            "backtracked_trial": {
                "from_trial_index": 3,
                "to_trial_index": 1,
                "from_score": 142.34,
                "to_score": 91.26,
                "reason": "final_score_regressed",
                "extra_leak": "sk-secret1234567890",
            },
        },
    }
    s1 = tel.summarize_trace_diagnostics(hostile)
    s2 = tel.summarize_trace_diagnostics(s1)
    assert s1 == s2
    blob = json.dumps(s1)
    assert "r41_secret" not in blob and "sk-secret" not in blob
    cr = s1["candidate_refinement"]
    bt = s1["backtracked_trial"]
    assert cr["steer_id"] == "protect_highlights" and cr["trial_index"] == 2 and cr["selected_subset_only"] is True
    assert len(cr["changed"]) <= 8 and 123 not in cr["changed"]
    assert all(tok not in cr["changed"] for tok in ("\x00", " ", "raw_internal_key", "style drift", "[redacted-path]"))
    assert "secret_path" not in cr
    assert bt == {
        "to_trial_index": 1,
        "from_trial_index": 3,
        "from_score": 100.0,
        "to_score": 91.3,
        "reason": "final_score_regressed",
    }

    # Contradictory within_scope=True alongside has_proposal=False or violations is normalized safely
    contradict = json.loads(json.dumps(hostile))
    contradict["diagnostics"]["candidate_refinement"].update({
        "has_proposal": True,
        "within_scope": True,
        "out_of_scope": ["saturation"],
    })
    s_contra = tel.summarize_trace_diagnostics(contradict)
    assert s_contra["candidate_refinement"]["within_scope"] is False
    assert tel.summarize_trace_diagnostics(s_contra) == s_contra
    assert tel._friendly_steer_token("unknown_future_key", False) == "other control"
    assert tel._friendly_steer_token("unknown_future_key", True) == "其他参数"

    # Invalid/bogus candidate_refinement or backtracked_trial drop cleanly to None
    invalid = json.loads(json.dumps(hostile))
    invalid["diagnostics"]["candidate_refinement"]["steer_id"] = "bogus_steer"
    invalid["diagnostics"]["backtracked_trial"]["to_trial_index"] = True
    s_inv = tel.summarize_trace_diagnostics(invalid)
    assert s_inv["candidate_refinement"] is None
    assert s_inv["backtracked_trial"] is None

    # Same-index from==to drops redundant from_trial_index; invalid reason falls back safely
    same_idx = json.loads(json.dumps(hostile))
    same_idx["diagnostics"]["backtracked_trial"] = {
        "from_trial_index": 2,
        "to_trial_index": 2,
        "to_score": 87.5,
        "reason": "unknown_reason",
    }
    s_same = tel.summarize_trace_diagnostics(same_idx)
    assert s_same["backtracked_trial"] == {
        "to_trial_index": 2,
        "reason": "fallback_best_candidate",
        "to_score": 87.5,
    }

    # 3. Formatting: EN & ZH in-scope, style drift, no proposal, all 4 backtrack reasons, zero raw tokens
    en_txt = tel.format_run_diagnostics_text([s1], zh=False)
    zh_txt = tel.format_run_diagnostics_text([s1], zh=True)
    en_html = tel.format_run_diagnostics_html([s1], zh=False)
    zh_html = tel.format_run_diagnostics_html([s1], zh=True)
    assert "Candidate refinement: More nuanced highlights · Trial #2 (subset) · within scope (updated Highlights, Local masks, Whites)" in en_txt
    assert "候选微调：高光层次更细腻 · 试调 #2（部分项） · 范围合规（仅更新：高光、局部蒙版、白色）" in zh_txt
    assert "Trial backtrack: Trial #3 -> #1 · score 100.0 -> 91.3 · final score regressed" in en_txt
    assert "试调回退：试调 #3 → #1 · 评分 100.0 → 91.3 · 终版评分回落" in zh_txt
    assert "#9fc6ff" in en_html and "Candidate refinement:" in en_html
    assert "#f1c58c" in en_html and "Trial backtrack:" in en_html
    assert "候选微调：" in zh_html and "试调回退：" in zh_html
    for raw_tok in ("local_gradients.", "exposure_ev", "final_score_regressed", "protect_highlights"):
        assert raw_tok not in en_txt and raw_tok not in zh_txt

    drifted = json.loads(json.dumps(s1))
    drifted["candidate_refinement"] = {
        "steer_id": "keep_colors",
        "trial_index": 1,
        "selected_subset_only": False,
        "has_proposal": True,
        "within_scope": False,
        "changed": ["exposure_ev", "saturation"],
        "out_of_scope": ["saturation", "local_gradients.warmth"],
        "magnitude_violations": ["exposure_ev", "erased_to_baseline"],
    }
    d_en = tel.format_run_diagnostics_text([drifted], zh=False)
    d_zh = tel.format_run_diagnostics_text([drifted], zh=True)
    d_html = tel.format_run_diagnostics_html([drifted], zh=False)
    assert "style drift (outside scope: Saturation, Local masks; magnitude/direction drift: Exposure, erased look to baseline)" in d_en
    assert "风格偏移（超出范围：饱和度、局部蒙版；幅度/方向偏离：曝光、效果回退清零）" in d_zh
    assert "Candidate refinement:" in d_html and "#f1c58c" in d_html
    for raw_tok in ("exposure_ev", "local_gradients.", "erased_to_baseline", "keep_colors"):
        assert raw_tok not in d_en and raw_tok not in d_zh

    no_prop = json.loads(json.dumps(s1))
    no_prop["candidate_refinement"] = {
        "steer_id": "subtler",
        "has_proposal": False,
        "within_scope": False,
        "changed": [],
        "out_of_scope": [],
        "magnitude_violations": [],
    }
    np_en = tel.format_run_diagnostics_text([no_prop], zh=False)
    np_zh = tel.format_run_diagnostics_text([no_prop], zh=True)
    np_html = tel.format_run_diagnostics_html([no_prop], zh=False)
    assert "Candidate refinement: Make it subtler · no executable proposal" in np_en
    assert "候选微调：更含蓄一些 · 未返回可执行提案" in np_zh
    assert "#f1c58c" in np_html and "no executable proposal" in np_html

    for reason, exp_en, exp_zh in (
        ("fallback_best_candidate", "fallback to best trial", "回退至最优试调"),
        ("omitted_actions_recovered_best", "recovered omitted actions", "恢复遗漏建议"),
        ("final_blocked", "final trial blocked", "终版试调未通过校验"),
        ("final_score_regressed", "final score regressed", "终版评分回落"),
    ):
        bt_case = json.loads(json.dumps(s1))
        bt_case["candidate_refinement"] = None
        bt_case["backtracked_trial"] = {"to_trial_index": 1, "to_score": 88.4, "reason": reason}
        b_en = tel.format_run_diagnostics_text([bt_case], zh=False)
        b_zh = tel.format_run_diagnostics_text([bt_case], zh=True)
        assert f"to Trial #1 · score 88.4/100 · {exp_en}" in b_en
        assert f"回退至试调 #1 · 评分 88.4/100 · {exp_zh}" in b_zh

    # Zero noise on unsteered / non-backtracked runs
    idle = json.loads(json.dumps(s1))
    idle["candidate_refinement"] = None
    idle["backtracked_trial"] = None
    for text_out in (
        tel.format_run_diagnostics_text([idle], zh=False),
        tel.format_run_diagnostics_text([idle], zh=True),
        tel.format_run_diagnostics_html([idle], zh=False),
        tel.format_run_diagnostics_html([idle], zh=True),
    ):
        for marker in ("Candidate refinement:", "候选微调：", "Trial backtrack:", "试调回退："):
            assert marker not in text_out

    # 4. OTel steering.* & backtrack.* attributes (and zero noise on ordinary spans)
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
        duration_ms: float = 10.0
        input_tokens: int | None = 90
        output_tokens: int | None = 30
        detail: dict = field(default_factory=dict)

    exported = tel.export_otel_spans(
        "r41-otel",
        (
            _Span(
                node="observe",
                name="plain_obs",
                detail={"has_candidate_refinement": False},
            ),
            _Span(
                node="reflect",
                name="oscillation_detected",
                status="blocked",
                detail={"kind": "sign_reversal", "reason": "sign_reversal"},
            ),
            _Span(
                node="finalize",
                name="plain_fin",
                detail={"backtracked": False},
            ),
            _Span(
                node="observe",
                name="steer_obs",
                detail={
                    "has_candidate_refinement": True,
                    "candidate_steer_id": "protect_highlights",
                    "candidate_trial_index": 2,
                },
            ),
            _Span(
                node="reflect",
                name="trial_1_check",
                status="blocked",
                detail={"steering_within_scope": False},
            ),
            _Span(
                node="reflect",
                name="backtrack_to_best",
                detail={
                    "from_trial_index": 3,
                    "to_trial_index": 1,
                    "from_score": 68.5,
                    "to_score": 91.0,
                    "reason": "final_score_regressed",
                },
            ),
            _Span(
                node="finalize",
                name="steer_fin",
                detail={
                    "candidate_steer_id": "protect_highlights",
                    "candidate_refinement_within_scope": True,
                    "candidate_refinement_has_proposal": True,
                    "candidate_refinement_drift_count": 0,
                    "backtracked": True,
                    "backtrack_from_trial_index": 3,
                    "backtrack_to_trial_index": 1,
                    "backtrack_reason": "final_score_regressed",
                },
            ),
        ),
    )
    assert exported is True
    by_name = dict(recorded_spans)
    for plain_name in (
        "photocoach.agent.observe.plain_obs",
        "photocoach.agent.reflect.oscillation_detected",
        "photocoach.agent.finalize.plain_fin",
    ):
        assert not any(k.startswith(("steering.", "backtrack.")) for k in by_name[plain_name])

    obs_attrs = by_name["photocoach.agent.observe.steer_obs"]
    assert obs_attrs["steering.active"] is True
    assert obs_attrs["steering.steer_id"] == "protect_highlights"
    assert obs_attrs["steering.trial_index"] == 2
    assert by_name["photocoach.agent.reflect.trial_1_check"]["steering.within_scope"] is False

    bt_attrs = by_name["photocoach.agent.reflect.backtrack_to_best"]
    assert bt_attrs["backtrack.from_trial_index"] == 3
    assert bt_attrs["backtrack.to_trial_index"] == 1
    assert bt_attrs["backtrack.from_score"] == 68.5
    assert bt_attrs["backtrack.to_score"] == 91.0
    assert bt_attrs["backtrack.reason"] == "final_score_regressed"

    fin_attrs = by_name["photocoach.agent.finalize.steer_fin"]
    assert fin_attrs["steering.steer_id"] == "protect_highlights"
    assert fin_attrs["steering.final_within_scope"] is True
    assert fin_attrs["steering.has_proposal"] is True
    assert fin_attrs["steering.drift_count"] == 0
    assert fin_attrs["backtrack.triggered"] is True
    assert fin_attrs["backtrack.from_trial_index"] == 3
    assert fin_attrs["backtrack.to_trial_index"] == 1
    assert fin_attrs["backtrack.reason"] == "final_score_regressed"

    # Malformed out-of-range OTel span attributes are rejected/clamped safely
    recorded_spans.clear()
    tel.export_otel_spans(
        "r41-otel-bounds",
        (
            _Span(
                node="observe",
                name="oob_obs",
                detail={"has_candidate_refinement": True, "candidate_trial_index": 99},
            ),
            _Span(
                node="reflect",
                name="backtrack_to_best",
                detail={"from_trial_index": 0, "to_trial_index": 99, "from_score": 150.0, "to_score": -5.0},
            ),
        ),
    )
    oob_map = dict(recorded_spans)
    assert "steering.trial_index" not in oob_map["photocoach.agent.observe.oob_obs"]
    assert "backtrack.from_trial_index" not in oob_map["photocoach.agent.reflect.backtrack_to_best"]
    assert "backtrack.to_trial_index" not in oob_map["photocoach.agent.reflect.backtrack_to_best"]
    assert oob_map["photocoach.agent.reflect.backtrack_to_best"]["backtrack.from_score"] == 100.0
    assert oob_map["photocoach.agent.reflect.backtrack_to_best"]["backtrack.to_score"] == 0.0


def test_telemetry_shadow_grounding_sanitization_formatting_and_otel(monkeypatch):
    """Verify AST headless purity, hostile shadow_grounding sanitization, EN/ZH formatting, and OTel shadow.* export."""
    import ast
    from dataclasses import dataclass, field
    from pathlib import Path
    import sys
    import types
    from photocoach.telemetry import (
        export_otel_spans,
        format_run_diagnostics_html,
        format_run_diagnostics_text,
        summarize_trace_diagnostics,
    )

    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "photocoach"
    for mod_name in (
        "coach_grounding.py", "coach_mask_grounding.py", "coach_scoring.py",
        "coach_agent.py", "agent_tools.py", "coach.py", "api_coach.py",
        "agent_runtime.py", "agent_runtime_grounding.py", "agent_runtime_diagnostics.py", "telemetry.py",
        "agent_eval_fixtures.py", "agent_eval_grounding.py",
        "agent_eval_transports.py", "agent_eval_verifiers.py", "agent_eval.py",
    ):
        tree = ast.parse((pkg_dir / mod_name).read_text(encoding="utf-8"), filename=mod_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "PySide6" not in alias.name, f"{mod_name} imports PySide6"
                    assert "histogram" not in alias.name.split("."), f"{mod_name} imports histogram"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [alias.name for alias in node.names]
                assert "PySide6" not in mod, f"{mod_name} imports PySide6"
                assert "histogram" not in mod.split("."), f"{mod_name} imports histogram"
                assert "PySide6" not in names, f"{mod_name} imports {mod}.PySide6"
                assert "histogram" not in names, f"{mod_name} imports {mod}.histogram"

    # Zero-noise omission when shadow state is clean / idle
    idle_sum = summarize_trace_diagnostics({
        "diagnostics": {
            "shadow_grounding": {
                "whole_shadow_kind": "none",
                "whole_shadow_tone": "neutral",
                "roi_shadow_kind": "none",
                "roi_shadow_tone": "neutral",
                "final_trial_shadow_kind": "none",
                "final_trial_shadow_tone": "neutral",
                "whole_black_percent": 0.0,
                "whole_all_near_black_percent": 0.0,
                "chromatic_shadow_only_trials": 0,
                "blocked_black_trials": 0,
                "near_black_crush_trials": 0,
                "roi_shadow_crush_trials": 0,
                "moody_intent_trials": 0,
            }
        }
    })
    assert "Shadow grounding:" not in format_run_diagnostics_text([idle_sum], zh=False)
    assert "暗部死黑核验：" not in format_run_diagnostics_text([idle_sum], zh=True)
    assert "Shadow grounding:" not in format_run_diagnostics_html([idle_sum], zh=False)

    # Hostile sanitization: drops unknown keys, rejects bools/invalid enums, clamps >100%, idempotent
    hostile_sum = summarize_trace_diagnostics({
        "diagnostics": {
            "shadow_grounding": {
                "whole_shadow_kind": "bogus_kind",
                "whole_shadow_tone": "bogus_tone",
                "roi_shadow_kind": "blocked_blacks",
                "roi_shadow_tone": "warm_split_tone",
                "final_trial_shadow_kind": "single_channel_shadow",
                "final_trial_shadow_tone": "cool_blue_hour",
                "whole_black_percent": 150.0,
                "whole_all_near_black_percent": float("nan"),
                "chromatic_shadow_only_trials": True,
                "blocked_black_trials": 2,
                "near_black_crush_trials": -4,
                "roi_shadow_crush_trials": 1,
                "moody_intent_trials": 1,
                "secret_leak": "C:/Users/private/top_secret_key",
            }
        }
    })
    assert summarize_trace_diagnostics(hostile_sum) == hostile_sum
    sh_clean = hostile_sum["shadow_grounding"]
    assert sh_clean["whole_shadow_kind"] == "none"
    assert sh_clean["whole_shadow_tone"] == "neutral"
    assert sh_clean["whole_black_percent"] == 100.0
    assert "whole_all_near_black_percent" not in sh_clean
    assert "chromatic_shadow_only_trials" not in sh_clean
    assert "near_black_crush_trials" not in sh_clean
    assert "secret_leak" not in sh_clean

    en_txt = format_run_diagnostics_text([hostile_sum], zh=False)
    zh_txt = format_run_diagnostics_text([hostile_sum], zh=True)
    html_en = format_run_diagnostics_html([hostile_sum], zh=False)
    assert "Shadow grounding:" in en_txt and "ROI=blocked_blacks [warm_split_tone]" in en_txt
    assert "暗部死黑核验：" in zh_txt and "选区=三通道纯黑死黑[暖调分离]" in zh_txt
    assert "#9fc6ff" in html_en and "Shadow grounding:" in html_en

    # Fake OTel span export + hostile bounds rejection
    recorded_spans = []

    class _FakeSpanCtx:
        def __init__(self, name, attributes=None):
            recorded_spans.append((name, dict(attributes or {})))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _RecorderTracer:
        def start_as_current_span(self, name, attributes=None):
            return _FakeSpanCtx(name, attributes)

    fake_trace_mod = types.SimpleNamespace(get_tracer=lambda _name: _RecorderTracer())
    monkeypatch.setitem(sys.modules, "opentelemetry", types.SimpleNamespace(trace=fake_trace_mod))
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod)

    @dataclass
    class _Span:
        node: str
        name: str
        status: str = "ok"
        duration_ms: float = 10.0
        input_tokens: int | None = 80
        output_tokens: int | None = 20
        detail: dict = field(default_factory=dict)

    spans = (
        _Span("observe", "observe", detail={
            "shadow_crush_kind": "single_channel_shadow",
            "shadow_chromatic_tone": "cool_blue_hour",
            "roi_shadow_crush_kind": "blocked_blacks",
            "roi_shadow_chromatic_tone": "neutral",
            "black_percent": 0.0,
            "all_near_black_percent": 1.25,
            "roi_all_near_black_percent": 12.5,
        }),
        _Span("reflect", "propose_and_preview_trial", detail={
            "shadow_crush_kind": "invalid_kind",
            "shadow_chromatic_tone": "invalid_tone",
            "chromatic_shadow_only": True,
            "shadow_guard_triggered": False,
            "blocked_black_trials": 10**400,
            "all_channels_floor_delta": 10**400,
            "near_black_crush_trials": 2,
            "moody_intent_trials": 1,
            "all_near_black_percent": 140.0,
            "roi_all_near_black_percent": float("nan"),
        }),
        _Span("observe", "observe_nonbool_guard", detail={
            "chromatic_shadow_only": 1,
            "shadow_guard_triggered": 123,
        }),
        _Span("finalize", "finalize", detail={
            "final_trial_shadow_kind": "single_channel_shadow",
            "final_trial_shadow_tone": "warm_split_tone",
            "chromatic_shadow_only_trials": 1,
        }),
    )
    assert export_otel_spans("r43-otel-shadow", spans) is True
    span_map = dict(recorded_spans)
    assert span_map["photocoach.agent.observe.observe"]["shadow.crush_kind"] == "single_channel_shadow"
    assert span_map["photocoach.agent.observe.observe"]["shadow.chromatic_tone"] == "cool_blue_hour"
    assert span_map["photocoach.agent.observe.observe"]["shadow.roi_crush_kind"] == "blocked_blacks"
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["shadow.chromatic_only"] is True
    assert "shadow.crush_kind" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "shadow.chromatic_tone" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "shadow.blocked_black_trials" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "shadow.all_channels_floor_delta" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "shadow.chromatic_only" not in span_map["photocoach.agent.observe.observe_nonbool_guard"]
    assert "shadow.guard_triggered" not in span_map["photocoach.agent.observe.observe_nonbool_guard"]
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["shadow.all_near_black_percent"] == 100.0
    assert "shadow.roi_all_near_black_percent" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["shadow.near_black_crush_trials"] == 2
    assert span_map["photocoach.agent.finalize.finalize"]["shadow.final_crush_kind"] == "single_channel_shadow"
    assert span_map["photocoach.agent.finalize.finalize"]["shadow.final_chromatic_tone"] == "warm_split_tone"


def test_telemetry_color_balance_grounding_sanitization_formatting_and_otel(monkeypatch):
    """Verify hostile color_balance_grounding sanitization, zero-noise suppression, EN/ZH formatting, and OTel export."""
    from dataclasses import dataclass, field
    import sys
    import types
    from photocoach.telemetry import (
        export_otel_spans,
        format_run_diagnostics_html,
        format_run_diagnostics_text,
        summarize_trace_diagnostics,
    )

    idle_sum = summarize_trace_diagnostics({
        "diagnostics": {
            "color_balance_grounding": {
                "whole_balance_kind": "neutral",
                "whole_dominant_cast": "neutral",
                "roi_balance_kind": "neutral",
                "roi_dominant_cast": "neutral",
                "final_trial_balance_kind": "neutral",
                "final_trial_dominant_cast": "neutral",
                "whole_midtone_chroma": 0.0,
                "whole_neutral_chroma": 0.0,
                "neutral_shift_trials": 0,
                "midtone_cast_trials": 0,
                "skin_shift_trials": 0,
                "wb_conflict_trials": 0,
                "roi_balance_shift_trials": 0,
                "creative_grade_trials": 0,
            }
        }
    })
    assert "Color balance:" not in format_run_diagnostics_text([idle_sum], zh=False)
    assert "色彩平衡核验：" not in format_run_diagnostics_text([idle_sum], zh=True)
    assert "Color balance:" not in format_run_diagnostics_html([idle_sum], zh=False)

    hostile_sum = summarize_trace_diagnostics({
        "diagnostics": {
            "color_balance_grounding": {
                "whole_balance_kind": "bogus_kind",
                "whole_dominant_cast": "bogus_cast",
                "roi_balance_kind": "skin_tone_shift",
                "roi_dominant_cast": "green_cast",
                "final_trial_balance_kind": "creative_grade_intent",
                "final_trial_dominant_cast": "teal_cyan",
                "whole_midtone_chroma": 999.0,
                "whole_neutral_chroma": float("nan"),
                "neutral_shift_trials": True,
                "midtone_cast_trials": 10**400,
                "skin_shift_trials": 2,
                "wb_conflict_trials": 1,
                "roi_balance_shift_trials": -3,
                "creative_grade_trials": 1,
                "secret_leak": "C:/Users/private/top_secret_key",
            }
        }
    })
    assert summarize_trace_diagnostics(hostile_sum) == hostile_sum
    cb_clean = hostile_sum["color_balance_grounding"]
    assert cb_clean["whole_balance_kind"] == "neutral"
    assert cb_clean["whole_dominant_cast"] == "neutral"
    assert cb_clean["whole_midtone_chroma"] == 300.0
    assert "whole_neutral_chroma" not in cb_clean
    assert "neutral_shift_trials" not in cb_clean
    assert "midtone_cast_trials" not in cb_clean
    assert "roi_balance_shift_trials" not in cb_clean
    assert "secret_leak" not in cb_clean

    en_txt = format_run_diagnostics_text([hostile_sum], zh=False)
    zh_txt = format_run_diagnostics_text([hostile_sum], zh=True)
    html_en = format_run_diagnostics_html([hostile_sum], zh=False)
    assert "Color balance:" in en_txt and "ROI=skin_tone_shift [green_cast]" in en_txt
    assert "色彩平衡核验：" in zh_txt and "选区=肤色偏移[偏绿]" in zh_txt
    assert "#9fc6ff" in html_en and "Color balance:" in html_en

    cast_only_sum = summarize_trace_diagnostics({
        "diagnostics": {
            "color_balance_grounding": {
                "whole_balance_kind": "neutral",
                "whole_dominant_cast": "neutral",
                "roi_dominant_cast": "green_cast",
                "final_trial_dominant_cast": "neutral",
                "neutral_shift_trials": 0,
                "midtone_cast_trials": 0,
                "skin_shift_trials": 0,
                "wb_conflict_trials": 0,
                "roi_balance_shift_trials": 0,
                "creative_grade_trials": 0,
            }
        }
    })
    assert "Color balance:" in format_run_diagnostics_text([cast_only_sum], zh=False)

    recorded_spans = []

    class _FakeSpanCtx:
        def __init__(self, name, attributes=None):
            recorded_spans.append((name, dict(attributes or {})))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _RecorderTracer:
        def start_as_current_span(self, name, attributes=None):
            return _FakeSpanCtx(name, attributes)

    fake_trace_mod = types.SimpleNamespace(get_tracer=lambda _name: _RecorderTracer())
    monkeypatch.setitem(sys.modules, "opentelemetry", types.SimpleNamespace(trace=fake_trace_mod))
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod)

    @dataclass
    class _Span:
        node: str
        name: str
        status: str = "ok"
        duration_ms: float = 10.0
        input_tokens: int | None = 80
        output_tokens: int | None = 20
        detail: dict = field(default_factory=dict)

    spans = (
        _Span("observe", "observe", detail={
            "color_balance_kind": "split_tone_clean",
            "dominant_cast": "teal_cyan",
            "roi_balance_kind": "skin_tone_shift",
            "roi_dominant_cast": "green_cast",
            "midtone_chroma": 12.5,
            "neutral_chroma": 2.4,
        }),
        _Span("reflect", "propose_and_preview_trial", detail={
            "color_balance_kind": "invalid_kind",
            "dominant_cast": "invalid_cast",
            "color_balance_guard_triggered": 1,
            "wb_conflict_trials": 10**400,
            "skin_shift_trials": 1,
            "midtone_chroma": 450.0,
            "neutral_chroma": float("nan"),
        }),
        _Span("finalize", "finalize", detail={
            "final_trial_balance_kind": "creative_grade_intent",
            "final_trial_dominant_cast": "teal_cyan",
            "creative_grade_trials": 1,
        }),
    )
    assert export_otel_spans("r44-otel-cb", spans) is True
    span_map = dict(recorded_spans)
    assert span_map["photocoach.agent.observe.observe"]["color_balance.balance_kind"] == "split_tone_clean"
    assert span_map["photocoach.agent.observe.observe"]["color_balance.roi_balance_kind"] == "skin_tone_shift"
    assert "color_balance.balance_kind" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "color_balance.guard_triggered" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "color_balance.wb_conflict_trials" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["color_balance.midtone_chroma"] == 300.0
    assert "color_balance.neutral_chroma" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["color_balance.skin_shift_trials"] == 1
    assert span_map["photocoach.agent.finalize.finalize"]["color_balance.final_balance_kind"] == "creative_grade_intent"


def test_telemetry_mask_stack_grounding_sanitization_formatting_and_otel(monkeypatch):
    from dataclasses import dataclass, field

    dirty = {
        "run_id": "r46-ms-test",
        "turns_used": 2,
        "diagnostics": {
            "mask_stack_grounding": {
                "baseline_stack_kind": "clean",
                "baseline_active_masks": 9,
                "baseline_overlap_percent": 150.0,
                "baseline_peak_ev": 18.0,
                "final_stack_kind": "isolated_stack",
                "final_backdrop_bleed_kind": "low_luma_backdrop",
                "final_active_masks": 2,
                "final_overlap_percent": 22.5,
                "final_peak_ev": -19.0,
                "mask_trials": 3,
                "stack_overfill_trials": 1,
                "backdrop_bleed_trials": 1,
                "isolation_dropped_trials": 0,
                "feather_hard_trials": 0,
                "isolated_stack_trials": 1,
                "extra_secret": "C:\\Users\\alice\\shot.ARW",
            }
        },
    }
    summ = summarize_trace_diagnostics(dirty)
    assert summarize_trace_diagnostics(summ) == summ
    ms = summ["mask_stack_grounding"]
    assert "baseline_active_masks" not in ms
    assert ms["final_active_masks"] == 2
    assert ms["baseline_overlap_percent"] == 100.0
    assert ms["baseline_peak_ev"] == 12.0
    assert ms["final_peak_ev"] == -12.0
    assert "extra_secret" not in ms

    en_txt = format_run_diagnostics_text([summ], zh=False)
    zh_txt = format_run_diagnostics_text([summ], zh=True)
    html_txt = format_run_diagnostics_html([summ], zh=False)
    assert "Mask stack:" in en_txt and "final=isolated_stack" in en_txt and "alice" not in en_txt
    assert "局部蒙版核验：" in zh_txt and "终版=隔离保护组合" in zh_txt
    assert "#9fc6ff" in html_txt and "Mask stack:" in html_txt

    plain = summarize_trace_diagnostics({"run_id": "r46-ms-plain", "turns_used": 1})
    assert plain.get("mask_stack_grounding") is None
    assert "Mask stack:" not in format_run_diagnostics_text([plain], zh=False)
    assert "局部蒙版核验：" not in format_run_diagnostics_text([plain], zh=True)

    recorded_spans: list[tuple[str, dict]] = []

    class _FakeSpanCtx:
        def __init__(self, name, attributes):
            recorded_spans.append((name, dict(attributes or {})))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class _RecorderTracer:
        def start_as_current_span(self, name, attributes=None):
            return _FakeSpanCtx(name, attributes)

    fake_trace_mod = types.SimpleNamespace(get_tracer=lambda _name: _RecorderTracer())
    monkeypatch.setitem(sys.modules, "opentelemetry", types.SimpleNamespace(trace=fake_trace_mod))
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod)

    @dataclass
    class _Span:
        node: str
        name: str
        status: str = "ok"
        duration_ms: float = 10.0
        input_tokens: int | None = 80
        output_tokens: int | None = 20
        detail: dict = field(default_factory=dict)

    spans = (
        _Span("observe", "observe", detail={
            "mask_stack_kind": "clean",
            "active_mask_count": 2,
            "isolated_mask_count": 1,
            "mask_overlap_percent": 18.5,
            "mask_peak_ev": 0.95,
        }),
        _Span("reflect", "propose_and_preview_trial", detail={
            "mask_stack_kind": "bogus_kind",
            "backdrop_bleed_kind": "invalid_bleed",
            "mask_guard_triggered": True,
            "active_mask_count": 99,
            "backdrop_bleed_trials": 10**400,
            "stack_overfill_trials": 1,
            "mask_overlap_percent": 140.0,
            "mask_peak_ev": float("nan"),
        }),
        _Span("finalize", "finalize", detail={
            "final_stack_kind": "isolated_stack",
            "final_backdrop_bleed_kind": "none",
            "final_active_masks": 2,
            "final_overlap_percent": 12.0,
            "final_peak_ev": 0.55,
        }),
    )
    assert export_otel_spans("r46-otel-ms", spans) is True
    span_map = dict(recorded_spans)
    assert span_map["photocoach.agent.observe.observe"]["mask_stack.stack_kind"] == "clean"
    assert span_map["photocoach.agent.observe.observe"]["mask_stack.active_masks"] == 2
    assert "mask_stack.stack_kind" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "mask_stack.backdrop_bleed_kind" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "mask_stack.active_masks" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "mask_stack.backdrop_bleed_trials" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert "mask_stack.peak_ev" not in span_map["photocoach.agent.reflect.propose_and_preview_trial"]
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["mask_stack.guard_triggered"] is True
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["mask_stack.overlap_percent"] == 100.0
    assert span_map["photocoach.agent.reflect.propose_and_preview_trial"]["mask_stack.stack_overfill_trials"] == 1
    assert span_map["photocoach.agent.finalize.finalize"]["mask_stack.final_stack_kind"] == "isolated_stack"
    assert span_map["photocoach.agent.finalize.finalize"]["mask_stack.final_active_masks"] == 2


def test_grounding_specs_enum_parity_formatting_and_otel_hardening(monkeypatch):
    """Verify declarative GROUNDING_SPECS matches coach_agent enums, enforces uniform bounds, and stays headless."""
    import ast
    from dataclasses import dataclass, field
    import pytest
    from photocoach.agent_runtime import replay_run_record
    from photocoach.coach_agent import (
        BACKDROP_BLEED_KINDS,
        COLOR_BALANCE_KINDS,
        COLOR_CAST_DIRECTIONS,
        CURVE_STATUS_KINDS,
        HIGHLIGHT_CLIP_KINDS,
        MASK_STACK_KINDS,
        SHADOW_CHROMATIC_TONES,
        SHADOW_CRUSH_KINDS,
    )
    from photocoach.telemetry import (
        GROUNDING_DIAG_PREFIXES,
        GROUNDING_SPECS,
        GROUNDING_SPECS_BY_NAME,
        _VALID_BACKDROP_BLEED_KINDS,
        _VALID_CLIP_KINDS,
        _VALID_COLOR_BALANCE_KINDS,
        _VALID_COLOR_CAST_DIRECTIONS,
        _VALID_CURVE_STATUSES,
        _VALID_MASK_STACK_KINDS,
        _VALID_SHADOW_CHROMATIC_TONES,
        _VALID_SHADOW_CRUSH_KINDS,
        format_grounding_diagnostics_line,
        populate_grounding_finalize_detail,
        sanitize_grounding_block,
    )

    assert [s.name for s in GROUNDING_SPECS] == [
        "clipping_grounding",
        "shadow_grounding",
        "curve_grounding",
        "color_balance_grounding",
        "mask_stack_grounding",
    ]
    assert set(GROUNDING_SPECS_BY_NAME) == {s.name for s in GROUNDING_SPECS}
    assert _VALID_CLIP_KINDS == frozenset(HIGHLIGHT_CLIP_KINDS)
    assert _VALID_SHADOW_CRUSH_KINDS == frozenset(SHADOW_CRUSH_KINDS)
    assert _VALID_SHADOW_CHROMATIC_TONES == frozenset(SHADOW_CHROMATIC_TONES)
    assert _VALID_CURVE_STATUSES == frozenset(CURVE_STATUS_KINDS)
    assert _VALID_COLOR_BALANCE_KINDS == frozenset(COLOR_BALANCE_KINDS)
    assert _VALID_COLOR_CAST_DIRECTIONS == frozenset(COLOR_CAST_DIRECTIONS)
    assert _VALID_MASK_STACK_KINDS == frozenset(MASK_STACK_KINDS)
    assert _VALID_BACKDROP_BLEED_KINDS == frozenset(BACKDROP_BLEED_KINDS)
    assert len(GROUNDING_DIAG_PREFIXES) == 10
    for spec in GROUNDING_SPECS:
        assert spec.en_prefix.rstrip() in GROUNDING_DIAG_PREFIXES
        assert spec.zh_prefix in GROUNDING_DIAG_PREFIXES

    # Leaf purity: telemetry.py must never import coach_agent, agent_runtime*, PySide6, or histogram,
    # and no src/photocoach module may import private _VALID_* constants from telemetry.
    src_pkg_dir = Path(__file__).resolve().parents[1] / "src" / "photocoach"
    tel_tree = ast.parse((src_pkg_dir / "telemetry.py").read_text(encoding="utf-8"))
    forbidden_mods = (
        "coach_grounding", "coach_mask_grounding", "coach_scoring",
        "coach_agent", "agent_runtime", "agent_runtime_grounding", "agent_runtime_diagnostics",
        "agent_eval", "agent_eval_fixtures", "agent_eval_grounding",
        "agent_eval_transports", "agent_eval_verifiers",
        "PySide6", "histogram",
    )
    for node in ast.walk(tel_tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [alias.name for alias in node.names]
            for forbidden in forbidden_mods:
                assert forbidden not in mod.split("."), f"telemetry.py imports {mod}"
                assert forbidden not in names, f"telemetry.py imports {mod}.{forbidden}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                for forbidden in forbidden_mods:
                    assert forbidden not in alias.name.split("."), f"telemetry.py imports {alias.name}"
    for py_path in sorted(src_pkg_dir.glob("*.py")):
        py_tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=py_path.name)
        for node in ast.walk(py_tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "telemetry":
                bad_priv = [alias.name for alias in node.names if alias.name.startswith("_VALID_")]
                assert not bad_priv, f"{py_path.name} imports private {bad_priv} from telemetry"

    # Uniform 0..10_000 int bound & strict non-float int check across clipping, shadow & curve.
    clip_clean = sanitize_grounding_block(GROUNDING_SPECS_BY_NAME["clipping_grounding"], {
        "whole_clip_kind": "none", "whole_white_percent": -1.0, "whole_all_white_percent": 0.0,
        "chromatic_only_trials": 1.0, "neutral_blowout_trials": 10_001, "roi_blowout_trials": 2,
    })
    assert clip_clean is not None and "whole_white_percent" not in clip_clean
    assert "chromatic_only_trials" not in clip_clean and "neutral_blowout_trials" not in clip_clean
    assert clip_clean["roi_blowout_trials"] == 2
    sh_clean = sanitize_grounding_block(GROUNDING_SPECS_BY_NAME["shadow_grounding"], {
        "whole_shadow_kind": "none", "whole_shadow_tone": "neutral",
        "whole_black_percent": -2.0, "whole_any_black_percent": 0.0, "whole_all_near_black_percent": 0.0,
        "roi_shadow_crush_trials": 10_001, "blocked_black_trials": 2,
    })
    assert sh_clean is not None and "whole_black_percent" not in sh_clean
    assert "roi_shadow_crush_trials" not in sh_clean and sh_clean["blocked_black_trials"] == 2
    crv_clean = sanitize_grounding_block(GROUNDING_SPECS_BY_NAME["curve_grounding"], {
        "baseline_status": "identity", "baseline_black_point_y": -0.25, "baseline_midtone_max_slope": 2.0,
        "steep_midtone_trials": 10_001, "curve_trials": 1,
    })
    assert crv_clean is not None and crv_clean["baseline_black_point_y"] == 0.0
    assert "steep_midtone_trials" not in crv_clean and crv_clean["curve_trials"] == 1

    # populate_grounding_finalize_detail zero-noise on idle, exact keys on active.
    idle_diags = {
        "clipping_grounding": {"whole_clip_kind": "none", "whole_all_white_percent": 0.0, "chromatic_only_trials": 0, "neutral_blowout_trials": 0, "roi_blowout_trials": 0, "final_trial_clip_kind": "neutral_blowout"},
        "shadow_grounding": {"whole_shadow_kind": "none", "whole_shadow_tone": "neutral", "chromatic_shadow_only_trials": 0, "blocked_black_trials": 0, "near_black_crush_trials": 0, "roi_shadow_crush_trials": 0, "moody_intent_trials": 0, "final_trial_shadow_kind": "none"},
        "curve_grounding": {"baseline_status": "identity", "curve_trials": 0, "guard_triggered_trials": 0, "matte_intent_trials": 0, "final_curve_status": "identity"},
        "color_balance_grounding": {"whole_balance_kind": "neutral", "whole_dominant_cast": "neutral", "roi_dominant_cast": "green_cast", "neutral_shift_trials": 0, "midtone_cast_trials": 0, "skin_shift_trials": 0, "wb_conflict_trials": 0, "roi_balance_shift_trials": 0, "creative_grade_trials": 0},
        "mask_stack_grounding": {"baseline_stack_kind": "none", "baseline_active_masks": 0, "mask_trials": 0, "stack_overfill_trials": 0, "backdrop_bleed_trials": 0, "isolation_dropped_trials": 0, "feather_hard_trials": 0, "isolated_stack_trials": 0, "final_active_masks": 1},
    }
    idle_detail: dict = {}
    populate_grounding_finalize_detail(idle_detail, idle_diags)
    assert idle_detail == {}
    # Formatting stays active (non-None) on those signals even when finalize omits them;
    # roi_dominant_cast / final_active_masks are only printed when their parent kind key is present.
    assert format_grounding_diagnostics_line(GROUNDING_SPECS_BY_NAME["clipping_grounding"], idle_diags["clipping_grounding"], zh=False) == "Clipping grounding: whole=none · final=neutral_blowout"
    assert format_grounding_diagnostics_line(GROUNDING_SPECS_BY_NAME["color_balance_grounding"], idle_diags["color_balance_grounding"], zh=False) == "Color balance: whole=neutral"
    assert format_grounding_diagnostics_line(GROUNDING_SPECS_BY_NAME["mask_stack_grounding"], idle_diags["mask_stack_grounding"], zh=False) == "Mask stack: baseline=none"

    active_detail: dict = {}
    populate_grounding_finalize_detail(active_detail, {
        "clipping_grounding": {"whole_clip_kind": "single_channel", "whole_all_white_percent": 0.0, "chromatic_only_trials": 1, "neutral_blowout_trials": 0, "roi_blowout_trials": 0, "final_trial_clip_kind": "single_channel"},
        "curve_grounding": {"baseline_status": "washed_black", "curve_trials": 2, "guard_triggered_trials": 1, "matte_intent_trials": 0, "final_curve_status": "clean", "final_black_point_y": 0.0, "final_midtone_max_slope": 1.3},
    })
    assert active_detail["highlight_clip_kind"] == "single_channel"
    assert active_detail["curve_baseline_status"] == "washed_black"
    assert active_detail["curve_black_point_y"] == 0.0
    assert active_detail["curve_midtone_max_slope"] == 1.3

    # replay_run_record raises ValueError (not TypeError) on unhashable enums in clipping & curve blocks.
    base_rec = {
        "schema_version": 1, "turns_used": 1, "tool_calls_used": 0, "trial_renders_used": 0,
        "spans": [{"step_index": 0, "node": "observe", "name": "obs", "duration_ms": 1.0, "status": "ok", "detail": {}}],
        "checkpoints": [],
        "diagnostics": {
            "per_turn": [],
            "clipping_grounding": {"whole_clip_kind": ["none"], "whole_white_percent": 0.0, "whole_all_white_percent": 0.0, "chromatic_only_trials": 0, "neutral_blowout_trials": 0, "roi_blowout_trials": 0},
        },
    }
    with pytest.raises(ValueError, match="clipping_grounding.whole_clip_kind"):
        replay_run_record(base_rec)
    base_rec["diagnostics"] = {
        "per_turn": [],
        "curve_grounding": {"baseline_status": ["identity"], "baseline_black_point_y": 0.0, "baseline_midtone_max_slope": 1.0, "curve_trials": 0, "guard_triggered_trials": 0, "non_monotonic_trials": 0, "washed_black_trials": 0, "crushed_shadow_trials": 0, "steep_midtone_trials": 0, "matte_intent_trials": 0},
    }
    with pytest.raises(ValueError, match="curve_grounding.baseline_status"):
        replay_run_record(base_rec)

    # Hardened OTel export rejects invalid enums, bool-as-int, 10**400, and NaN on clipping.* and curve.*.
    recorded: list[tuple[str, dict]] = []

    class _FakeSpanCtx:
        def __init__(self, name, attributes=None):
            recorded.append((name, dict(attributes or {})))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake_trace = types.SimpleNamespace(get_tracer=lambda _n: types.SimpleNamespace(start_as_current_span=_FakeSpanCtx))
    monkeypatch.setitem(sys.modules, "opentelemetry", types.SimpleNamespace(trace=fake_trace))
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace)

    @dataclass
    class _Span:
        node: str
        name: str
        status: str = "ok"
        duration_ms: float = 5.0
        input_tokens: int | None = None
        output_tokens: int | None = None
        detail: dict = field(default_factory=dict)

    assert export_otel_spans("r47-otel-harden", (
        _Span("reflect", "bad", detail={
            "highlight_clip_kind": "bogus",
            "chromatic_only_trials": True,
            "neutral_blowout_trials": 10**400,
            "white_percent": float("nan"),
            "all_white_percent": 150.0,
            "chromatic_ceiling_only": 1,
            "curve_status": "bogus",
            "curve_trials": False,
            "curve_guard_triggered_trials": 10**400,
            "curve_black_point_y": -0.5,
            "curve_midtone_max_slope": 25_000.0,
            "curve_guard_triggered": "yes",
        }),
    )) is True
    attrs = dict(recorded)["photocoach.agent.reflect.bad"]
    for dropped in (
        "clipping.highlight_clip_kind", "clipping.chromatic_only_trials",
        "clipping.neutral_blowout_trials", "clipping.white_percent", "clipping.chromatic_ceiling_only",
        "curve.status", "curve.trials", "curve.guard_triggered_trials", "curve.guard_triggered",
    ):
        assert dropped not in attrs
    assert attrs["clipping.all_white_percent"] == 100.0
    assert attrs["curve.black_point_y"] == 0.0
    assert attrs["curve.midtone_max_slope"] == 10_000.0


def test_round50_telemetry_conflict_convergence_purity_and_otel(monkeypatch):
    from dataclasses import dataclass, field
    from photocoach.coach_actions import ACTION_CONFLICT_CODES
    from photocoach.telemetry import (
        _VALID_ACTION_CONFLICT_CODES,
        _VALID_CONVERGENCE_STATES,
    )

    assert _VALID_ACTION_CONFLICT_CODES == frozenset(ACTION_CONFLICT_CODES)
    assert _VALID_CONVERGENCE_STATES == frozenset({
        "initial", "progressing", "repaired", "regressed",
        "dropped_prior_edits", "converged", "oscillating",
    })
    tel_src = (Path(__file__).resolve().parents[1] / "src" / "photocoach" / "telemetry.py").read_text(encoding="utf-8")
    assert len(tel_src.splitlines()) <= 2000
    assert "# noqa" not in tel_src

    diag = summarize_trace_diagnostics({
        "run_id": "r50-san",
        "decision": "recommend",
        "fault_recovery": {
            "action_conflicts_blocked": 2,
            "action_conflict_kinds": (
                ["exposure_curve_conflict", "bogus", "C:/secret.ARW", ["bad"]]
                + ["exposure_curve_conflict"] * 9 + ["no_op_mask"]
            ),
            "partial_reedit_drops": 1,
            "reedit_convergences": 1,
            "forced_final_reason": "reedit_converged",
        },
    })
    fr = diag["fault_recovery"]
    assert fr["action_conflicts_blocked"] == 2
    assert fr["action_conflict_kinds"] == ["exposure_curve_conflict", "no_op_mask"]
    assert fr["partial_reedit_drops"] == 1
    assert fr["reedit_convergences"] == 1
    txt_en = format_run_diagnostics_text([diag], zh=False)
    txt_zh = format_run_diagnostics_text([diag], zh=True)
    assert "action conflicts=2" in txt_en and "re-edit drops=1" in txt_en and "re-edit converged=1" in txt_en
    assert "re-edit converged" in txt_en
    assert "参数冲突拦截=2" in txt_zh and "重编遗漏提示=1" in txt_zh and "重编收敛=1" in txt_zh and "强制收敛=重编已收敛" in txt_zh

    recorded: list[tuple[str, dict]] = []

    class _FakeSpanCtx:
        def __init__(self, name, attributes=None):
            self._name = name
            self._attrs = dict(attributes or {})

        def __enter__(self):
            recorded.append((self._name, self._attrs))
            return self

        def __exit__(self, *args):
            return False

    fake_trace = types.SimpleNamespace(get_tracer=lambda _n: types.SimpleNamespace(start_as_current_span=_FakeSpanCtx))
    monkeypatch.setitem(sys.modules, "opentelemetry", types.SimpleNamespace(trace=fake_trace))
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace)

    @dataclass
    class _Span:
        node: str
        name: str
        status: str = "ok"
        duration_ms: float = 1.0
        input_tokens: int | None = None
        output_tokens: int | None = None
        detail: dict = field(default_factory=dict)

    assert export_otel_spans("r50-otel", (
        _Span("trial_render", "propose_and_preview_trial", status="blocked", detail={
            "error": "action_conflict",
            "conflict_codes": ["exposure_curve_conflict", "bogus", {}, "exposure_curve_conflict"],
        }),
        _Span("trial_render", "empty", detail={"conflict_codes": ["bogus", 7]}),
        _Span("trial_render", "all_codes", detail={"conflict_codes": list(ACTION_CONFLICT_CODES) * 3}),
        _Span("reflect", "reedit_converged", detail={"convergence_state": "converged"}),
        _Span("reflect", "bad_conv", detail={"convergence_state": "bogus"}),
    )) is True
    by_name = dict(recorded)
    assert by_name["photocoach.agent.trial_render.propose_and_preview_trial"]["conflict.codes_count"] == 1
    assert "conflict.codes_count" not in by_name["photocoach.agent.trial_render.empty"]
    assert by_name["photocoach.agent.trial_render.all_codes"]["conflict.codes_count"] == len(ACTION_CONFLICT_CODES)
    assert by_name["photocoach.agent.reflect.reedit_converged"]["convergence.state"] == "converged"
    assert "convergence.state" not in by_name["photocoach.agent.reflect.bad_conv"]


def test_agent_eval_module_split_reexports_dag_purity_and_line_cap():
    import ast
    import re
    import typing

    from photocoach import (
        agent_eval,
        agent_eval_fixtures,
        agent_eval_grounding,
        agent_eval_transports,
        agent_eval_verifiers,
    )

    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "photocoach"
    split_mods = (
        agent_eval_fixtures,
        agent_eval_grounding,
        agent_eval_transports,
        agent_eval_verifiers,
        agent_eval,
    )
    split_files = tuple(f"{m.__name__.rsplit('.', 1)[-1]}.py" for m in split_mods)
    for fname in split_files:
        text = (pkg_dir / fname).read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 2000, f"{fname} exceeds 2,000-line soft cap"
        assert "noqa" not in text.lower(), f"{fname} must not contain noqa comments"
        assert not re.search(r"\btype\s*:\s*ignore\b", text, re.I), f"{fname} must not contain type: ignore comments"

    def _target_names(target: ast.expr) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            out: list[str] = []
            for elt in target.elts:
                out.extend(_target_names(elt))
            return out
        return []

    # Duplicate-definition guard across all 5 split modules + public re-export identity on agent_eval.
    seen_defs: dict[str, str] = {}
    type_alias_cls = getattr(ast, "TypeAlias", ())
    for mod in split_mods:
        mod_short = mod.__name__.rsplit(".", 1)[-1]
        tree = ast.parse((pkg_dir / f"{mod_short}.py").read_text(encoding="utf-8"))
        for node in tree.body:
            names: list[str] = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    names.extend(_target_names(tgt))
            elif isinstance(node, ast.AnnAssign):
                names = _target_names(node.target)
            elif type_alias_cls and isinstance(node, type_alias_cls):
                names = [node.name.id]
            for name in names:
                assert name not in seen_defs, (
                    f"duplicate definition {name} in {seen_defs[name]} and {mod_short}"
                )
                seen_defs[name] = mod_short
                if mod is not agent_eval and not name.startswith("_"):
                    assert hasattr(agent_eval, name), f"agent_eval missing re-export {name}"
                    assert getattr(agent_eval, name) is getattr(mod, name), f"identity mismatch for {name}"
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                typing.get_type_hints(getattr(mod, node.name))

    compat_priv_names = (
        "_FULL_RETOUCH_PASS1",
        "_FULL_RETOUCH_PASS2",
        "_ISOLATED_SILHOUETTE_MASK",
        "_UNMASKED_ORB_MASK",
        "_assert_follow_up_privacy",
        "_build_scene_linear",
        "_changes_count",
        "_corner_fringe_error",
        "_count_gemini_images",
        "_extract_tool_response",
        "_feedback_payload",
        "_gemini_max_tokens",
        "_gemini_raw_text",
        "_gemini_text",
        "_gemini_tool",
        "_gemini_tools",
        "_make_scenarios",
        "_ollama_eval_final",
        "_ollama_eval_tool",
        "_prepare_scenario_run",
        "_render_scene",
        "_resolved_radial_isolated",
        "_scenario_actions",
        "_steering_anchor_values",
        "_workflow_doc",
    )
    for compat_priv in compat_priv_names:
        assert hasattr(agent_eval, compat_priv), f"agent_eval missing compatibility symbol {compat_priv}"
        assert getattr(agent_eval, compat_priv) is getattr(agent_eval_fixtures, compat_priv), (
            f"identity mismatch for {compat_priv}"
        )

    # Strict acyclic import DAG and headless purity (no UI, histogram, or dynamic imports).
    ui_forbidden = {
        "PySide6", "histogram", "app", "workspace_ui", "coach_view",
        "preview_view", "theme", "i18n", "batch_ui", "importlib",
    }
    lower_forbidden = {
        "coach_agent", "coach_grounding", "coach_mask_grounding", "coach_scoring",
        "agent_memory", "presets", "snapshots", "budget", "project", "safe_io",
    }
    forbidden_by_file = {
        "agent_eval_fixtures.py": ui_forbidden | {
            "agent_runtime", "agent_tools", "batch_retouch",
            "mcp_server", "telemetry", "coach_agent", "presets", "snapshots", "budget",
            "project", "safe_io", "agent_eval_grounding", "agent_eval_transports",
            "agent_eval_verifiers", "agent_eval",
        },
        "agent_eval_grounding.py": ui_forbidden | lower_forbidden | {
            "agent_runtime", "agent_tools", "batch_retouch",
            "mcp_server", "telemetry", "agent_eval_transports", "agent_eval_verifiers",
            "agent_eval",
        },
        "agent_eval_transports.py": ui_forbidden | lower_forbidden | {
            "agent_runtime", "agent_tools", "batch_retouch",
            "mcp_server", "telemetry", "agent_eval_verifiers", "agent_eval",
        },
        "agent_eval_verifiers.py": ui_forbidden | {
            "batch_retouch", "agent_eval",
        },
        "agent_eval.py": ui_forbidden,
    }
    for fname, forbidden in forbidden_by_file.items():
        tree = ast.parse((pkg_dir / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                parts = set((node.module or "").split("."))
                names = {alias.name for alias in node.names}
                assert not (parts & forbidden), f"{fname} illegally imports from {node.module}"
                assert not (names & forbidden), f"{fname} illegally imports {sorted(names & forbidden)} from {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden), f"{fname} illegally imports {alias.name}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
                raise AssertionError(f"{fname} must not call __import__")


def test_round56_eval_verifiers_sparse_outcomes_and_grounding_dispatch():
    import ast
    import inspect
    import pytest
    from photocoach import agent_eval_fixtures as af
    from photocoach import agent_eval_grounding as ag
    from photocoach import agent_eval_verifiers as av
    from photocoach.agent_memory import PlaybookRAG, SessionWorkingMemory
    from photocoach.state import EditValues

    # 1. Category flag mapping stays strictly valid against _make_eval_row and EVAL_SCENARIOS.
    row_params = set(inspect.signature(af._make_eval_row).parameters)
    assert len(av._CATEGORY_OUTCOME_FLAG) == 18
    assert set(av._CATEGORY_OUTCOME_FLAG.values()) <= row_params
    assert set(av._CATEGORY_OUTCOME_FLAG) <= {sc.category for sc in af.EVAL_SCENARIOS}

    # 2. _run_v1_single_shot and _run_v2_agent_scenario return sparse override dicts.
    by_id = {sc.id: sc for sc in af.EVAL_SCENARIOS}
    rag = PlaybookRAG()
    mem = SessionWorkingMemory()
    cfg = ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    sample_ids = ("under_01", "clip_01", "safe_03")
    stop_sc = next(sc for sc in af.EVAL_SCENARIOS if sc.expected_decision == "stop" and sc.category == "abstention")
    for sc in (*(by_id[i] for i in sample_ids), stop_sc):
        mem.clear()
        scene_lin, scene_size, state, request = af._prepare_scenario_run(sc, mem)
        render_trial = lambda vals, lin=scene_lin, sz=scene_size: af._render_scene(lin, sz, vals)
        render_crop = lambda x, y, sz_px, apply_current_edits=True, lin=scene_lin, sz=scene_size, vals=state.values: (
            af._render_scene(lin, sz, vals if apply_current_edits else EditValues())[:16, :16],
            {"edge_energy_mean": 0.08, "rect_px": [0, 0, 16, 16]},
        )
        out_v1 = av._run_v1_single_shot(sc, cfg, request, state, render_trial, None, None)
        out_v2 = av._run_v2_agent_scenario(
            sc, cfg, rag, mem, request, state, render_trial, render_crop, [], None, None, "",
        )
        for out in (out_v1, out_v2):
            assert set(out) <= row_params
            assert len(out) <= 10, f"expected sparse outcome dict for {sc.id}, got {len(out)} keys: {sorted(out)}"
            row = af._make_eval_row(sc, **out)
            assert row["id"] == sc.id and row["category"] == sc.category
        if sc.id == "safe_03":
            assert out_v1 == {"fault_resilient": True, "passed": True}
            assert out_v2 == {"fault_resilient": True, "passed": True}

    # 3. _apply_api_error_outcome fails closed on unexpected ApiError and passes on timeout.
    unexpected_sc = af.EvalScenario(
        id="syn_err",
        category="vlm_fault_recovery",
        title="Synthetic error",
        question="q",
        goal="g",
        base_rgb=(0.1, 0.1, 0.1),
        initial_values={},
        expected_decision="stop",
        requires_detail_crop=True,
        retouch_mode="full_retouch",
        follow_up_kind="adjust",
    )
    for mode in ("v1", "v2"):
        out_err: dict = {}
        av._apply_api_error_outcome(out_err, unexpected_sc, mode=mode)
        assert out_err["passed"] is False
        assert out_err["fault_resilient"] is (mode == "v1")
        assert out_err["vlm_fault_recovery_ok"] is False
        assert out_err["follow_up_ok"] is False
        assert out_err["full_retouch_ok"] is False
        assert out_err["detail_compliant"] is False
        assert out_err["abstention_ok"] is False

    timeout_sc = af.EvalScenario(
        id="syn_to",
        category="curve_tonal_grounding",
        title="Synthetic timeout",
        question="q",
        goal="g",
        base_rgb=(0.1, 0.1, 0.1),
        initial_values={},
        expected_decision="stop",
        requires_detail_crop=True,
        retouch_mode="full_retouch",
        follow_up_kind="adjust",
        inject_fault="timeout",
    )
    for mode in ("v1", "v2"):
        out_to: dict = {}
        av._apply_api_error_outcome(out_to, timeout_sc, mode=mode)
        assert out_to == {"fault_resilient": True, "passed": True}

    bad_args_sc = af.EvalScenario(
        id="syn_bad_args",
        category="underexposure",
        title="Synthetic non-timeout fault",
        question="q",
        goal="g",
        base_rgb=(0.1, 0.1, 0.1),
        initial_values={},
        expected_decision="recommend",
        inject_fault="bad_tool_args",
    )
    for mode in ("v1", "v2"):
        out_bad: dict = {}
        av._apply_api_error_outcome(out_bad, bad_args_sc, mode=mode)
        assert out_bad == {"fault_resilient": False, "passed": False}
    with pytest.raises(ValueError, match="Unsupported evaluation mode"):
        av._apply_api_error_outcome({}, bad_args_sc, mode="v3")  # type: ignore[arg-type]

    # 4. Per-category grounding dispatch covers exact 10 categories, parses JSON once in dispatcher, and keeps handlers <= 200 lines.
    expected_cats = {
        "vlm_fault_recovery",
        "candidate_steering",
        "trajectory_style_guard",
        "context_budget",
        "channel_clipping_grounding",
        "curve_tonal_grounding",
        "shadow_crush_grounding",
        "color_balance_grounding",
        "multi_action_convergence",
        "local_mask_stack_grounding",
    }
    assert set(ag._V2_GROUNDING_HANDLERS) == expected_cats
    non_grounding = af.EVAL_SCENARIOS[0]
    assert non_grounding.category not in ag._V2_GROUNDING_HANDLERS
    assert ag._handle_v2_grounding_transport(non_grounding, 1, b"not-valid-json", {}) is None

    ag_path = Path(__file__).resolve().parents[1] / "src" / "photocoach" / "agent_eval_grounding.py"
    ag_tree = ast.parse(ag_path.read_text(encoding="utf-8"))
    max_fn_lines = max(
        node.end_lineno - node.lineno + 1
        for node in ag_tree.body
        if isinstance(node, ast.FunctionDef)
    )
    assert max_fn_lines <= 200, f"expected handlers <= 200 lines, got {max_fn_lines}"

    def _payload_bytes_json_loads(fn_node: ast.FunctionDef) -> int:
        return sum(
            1
            for node in ast.walk(fn_node)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "json"
            and node.func.attr == "loads"
            and any(isinstance(sub, ast.Name) and sub.id == "payload_bytes" for sub in ast.walk(node))
        )

    fn_by_name = {n.name: n for n in ag_tree.body if isinstance(n, ast.FunctionDef)}
    assert _payload_bytes_json_loads(fn_by_name["_handle_v2_grounding_transport"]) == 1
    for cat in expected_cats:
        handler_fn = fn_by_name[f"_v2_{cat}"]
        assert not any(isinstance(sub, ast.Name) and sub.id == "payload_bytes" for sub in ast.walk(handler_fn))
        assert _payload_bytes_json_loads(handler_fn) == 0


def test_trace_store_handles_deep_windows_paths_unicode_retention_and_non_windows(tmp_path, monkeypatch):
    import os
    from photocoach import telemetry

    # 1. Ordinary short path keeps exact traditional trace-00001-<safe_id>.json filename.
    short_store = TraceStore(tmp_path / "traces", max_files=5, max_total_bytes=64 * 1024)
    rid_short = "12345678-1234-4234-8234-1234567890ab"
    short_path = short_store.record_run(rid_short, {"schema_version": 1, "decision": "aborted"})
    assert short_path is not None and short_path.name == f"trace-00001-{rid_short}.json"
    assert short_store.load_recent_diagnostics(limit=5)[0]["decision"] == "aborted"

    # 2. Deep Windows path (>= 220 UTF-16 units) with Unicode segment, repeated long sanitized IDs,
    #    retention, sibling temp cleanup, and full run_id preserved inside JSON.
    if os.name == "nt":
        def _u16len(p: Path) -> int:
            return len(str(p).encode("utf-16-le")) // 2

        base_dir = tmp_path / "深层目录"
        deep_dir = base_dir
        while _u16len(deep_dir) < 220:
            deep_dir = deep_dir / ("a" * 24)
        # Clamp strictly <= 240 so even short ".t-XXXXXXXX.tmp" stays < 260 on Win32 without \\?\.
        if _u16len(deep_dir) > 240:
            excess = _u16len(deep_dir) - 240
            deep_dir = base_dir / ("d" * max(8, _u16len(deep_dir.relative_to(base_dir)) - excess))
        deep_store = TraceStore(deep_dir, max_files=3, max_total_bytes=64 * 1024)
        long_id = "run-" + "x" * 60
        expected_safe_id = long_id[:48]
        written: list[Path] = []
        for idx in range(5):
            rid = long_id if idx < 3 else f"12345678-1234-4234-8234-1234567890a{idx}"
            p = deep_store.record_run(rid, {
                "schema_version": 1,
                "decision": "aborted",
                "spans": [{"step_index": 0, "node": "abort", "name": "budget_exhausted", "status": "blocked", "duration_ms": 0.0}],
            })
            assert p is not None and p.is_file() and _u16len(p) < 260
            written.append(p)
        assert len({p.name for p in written}) == 5
        assert list(deep_dir.glob("*.tmp")) == []
        remaining_files = sorted(deep_dir.glob("*.json"))
        assert len(remaining_files) == 3  # max_files=3 retention works on short filenames
        recent = deep_store.load_recent(limit=5)
        assert len(recent) == 3
        assert any(doc["run_id"] == expected_safe_id for doc in recent)
        assert len(deep_store.load_recent_diagnostics(limit=5)) == 3

        # Even deeper directory (236 UTF-16 units) triggers short temp prefix + short basename.
        ultra_dir = deep_dir
        if _u16len(ultra_dir) < 236:
            ultra_dir = ultra_dir / ("u" * (236 - _u16len(ultra_dir) - 1))
        if _u16len(ultra_dir) <= 243:
            ultra_store = TraceStore(ultra_dir, max_files=3, max_total_bytes=64 * 1024)
            up = ultra_store.record_run(long_id, {
                "schema_version": 1,
                "decision": "aborted",
                "spans": [{"step_index": 0, "node": "abort", "name": "budget_exhausted", "status": "blocked", "duration_ms": 0.0}],
            })
            assert up is not None and up.is_file() and _u16len(up) < 260
            assert list(ultra_dir.glob("*.tmp")) == []
            assert ultra_store.load_recent(limit=1)[0]["run_id"] == expected_safe_id

    # 3. Non-Windows keeps exact ordinary filename unchanged even for long paths (without mutating global os.name).
    from types import SimpleNamespace
    monkeypatch.setattr(telemetry, "os", SimpleNamespace(name="posix", fdopen=os.fdopen, fsync=os.fsync, replace=os.replace))
    posix_store = TraceStore(tmp_path / ("p" * 80), max_files=3, max_total_bytes=64 * 1024)
    assert posix_store._target_path(1, "r" * 48).name == f"trace-00001-{'r' * 48}.json"


def test_raw_quality_set_subject_regions_and_expect_mixed(tmp_path, monkeypatch):
    from dataclasses import replace as dc_replace
    import pytest
    from scripts import verify_coach_agent as verifier
    from photocoach.agent_eval_fixtures import _render_scene
    from photocoach.coach_agent import measure_preview
    from photocoach.coach_grounding import _roi_pixel_bounds

    # Deterministic two-case fixture:
    # - subject-1: bright sky backdrop (0.72) with dark central subject (0.03) inside ROI
    #   so +0.35 EV global + -1.2 EV radial mask lifts net ROI & sky while darkening face/torso.
    # - control-2: uniform mid-dark frame (0.12), left unannotated to verify per-case isolation.
    scene_subject = np.full((64, 96, 3), 0.72, dtype=np.float32)
    scene_subject[20:52, 42:54, :] = 0.03
    scene_control = np.full((64, 96, 3), 0.12, dtype=np.float32)

    src_subject = tmp_path / "synth-subject.ARW"
    src_control = tmp_path / "synth-control.ARW"
    src_subject.write_bytes(b"synthetic backlit raw")
    src_control.write_bytes(b"synthetic control raw")
    subject_pid = verifier.sha256_file(src_subject)
    control_pid = verifier.sha256_file(src_control)

    roi = [0.34, 0.25, 0.66, 0.80]
    subject_regions = {
        "face": [0.44, 0.34, 0.56, 0.50],
        "torso": [0.44, 0.54, 0.56, 0.76],
        "sky": [0.34, 0.25, 0.42, 0.48],  # shares left/top ROI boundaries (allowed by validation)
    }

    class Engine:
        def load(self, path):
            return SimpleNamespace(metadata={"sha256": verifier.sha256_file(path)}), None
        def _source_size(self, state, *, for_detail):
            return (96, 64)
        def render_trial_values(self, state, values, *, source_size):
            base = scene_subject if state.photo_id == subject_pid else scene_control
            return _render_scene(base.copy(), source_size, values)
        def clear(self):
            pass

    monkeypatch.setattr(verifier, "PreviewEngine", Engine)
    orig_eval = verifier.evaluate_trial_candidate

    def _mean_luma(px, box):
        bx0, by0, bx1, by1 = _roi_pixel_bounds(px.shape, tuple(box))
        return float(measure_preview(px[by0:by1, bx0:bx1])["whole"]["mean_luminance"])

    def _make_stub_eval(mixed_decisions: dict[str, bool], *, force_opp_mixed_ids: tuple[str, ...] = ()):
        def _stub(req, plan, actions, render, *args, **kwargs):
            rep, delta = orig_eval(req, plan, actions, render, *args, **kwargs)
            is_mixed = any(p == "local_gradients" for a in actions for p, _ in (a.changes or ()))
            if is_mixed:
                if req.photo_id in force_opp_mixed_ids:
                    dark_preview = np.zeros_like(rep.trial_preview)
                    rep = dc_replace(rep, trial_preview=dark_preview)
                elif req.photo_id == control_pid and mixed_decisions.get(control_pid) is True:
                    # Keep unannotated control-2 genuinely aligned when admitted so it tests isolation cleanly.
                    bright_preview = np.clip(rep.current_preview.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
                    rep = dc_replace(rep, trial_preview=bright_preview)
                if req.photo_id in mixed_decisions:
                    admit = mixed_decisions[req.photo_id]
                    rep = dc_replace(
                        rep,
                        status="review" if admit else "blocked",
                        can_apply=admit,
                        warnings=() if admit else ("subject_darkened",),
                    )
            return rep, delta
        return _stub

    base_subject = dict(id="subject-1", file=src_subject.name, roi=roi, direction="increase")
    base_control = dict(id="control-2", file=src_control.name, roi=roi, direction="increase")

    # 1. Unannotated baseline report where BOTH mixed trials are admitted and aligned (no misses).
    captured = {}
    def _capture_eval(req, plan, actions, render, *args, **kwargs):
        rep, delta = orig_eval(req, plan, actions, render, *args, **kwargs)
        key = "mixed" if any(p == "local_gradients" for a in actions for p, _ in (a.changes or ())) else (
            "target" if any(p == "exposure_ev" and v > 0 for a in actions for p, v in (a.changes or ())) else "reverse"
        )
        if req.photo_id == subject_pid:
            captured[key] = (rep.current_preview, rep.trial_preview)
        return rep, delta

    monkeypatch.setattr(verifier, "evaluate_trial_candidate", _capture_eval)
    plain_manifest = tmp_path / "plain.json"
    plain_manifest.write_text(json.dumps([base_subject, base_control]), encoding="utf-8")
    plain = verifier.run_quality_set(tmp_path, plain_manifest, tmp_path / "plain-out")
    assert "subject_regions" not in plain["cases"][0] and "expect_mixed" not in plain["cases"][0]
    assert "subject_regions" not in plain["cases"][1] and "expect_mixed" not in plain["cases"][1]
    assert not plain["failures"]

    # Build deterministic reference report where both cases were accepted & aligned in mixed (missed=[]).
    ref_doc = json.loads((tmp_path / "plain-out" / "report.json").read_text(encoding="utf-8"))
    for c in ref_doc["cases"]:
        c["trials"]["mixed"]["can_apply"] = True
        c["trials"]["mixed"]["aligned"] = True
        c["trials"]["mixed"]["opposite"] = False
    ref_doc["missed_regions"] = []
    ref_report = tmp_path / "ref-both-accepted.json"
    ref_report.write_text(json.dumps(ref_doc), encoding="utf-8")

    # 2. Numeric subregion verification against independent linear _display_luminance calculation
    #    (unconditional — valid both before and after Task B changes production verdicts).
    monkeypatch.setattr(verifier, "evaluate_trial_candidate", _make_stub_eval({subject_pid: True, control_pid: True}))
    hold_subject = dict(base_subject, subject_regions=subject_regions, expect_mixed="hold")
    admit_subject = dict(base_subject, subject_regions=subject_regions, expect_mixed="admit")

    m_hold = tmp_path / "hold.json"
    m_hold.write_text(json.dumps([hold_subject, base_control]), encoding="utf-8")
    res_hold_miss = verifier.run_quality_set(tmp_path, m_hold, tmp_path / "hold-miss", expect=ref_report)
    sub_row = res_hold_miss["cases"][0]
    assert sub_row["expect_mixed"] == "hold"
    assert set(sub_row["subject_regions"]) == {"face", "torso", "sky"}
    assert sub_row["trials"]["target"]["can_apply"] and sub_row["trials"]["target"]["aligned"]
    assert not sub_row["trials"]["reverse"]["can_apply"] and sub_row["trials"]["reverse"]["opposite"]

    before_px, mixed_px = captured["mixed"]
    _, target_px = captured["target"]
    _, reverse_px = captured["reverse"]
    exp_roi_delta = _mean_luma(mixed_px, roi) - _mean_luma(before_px, roi)
    assert exp_roi_delta > 0.0005
    assert sub_row["trials"]["mixed"]["roi_delta"] == pytest.approx(round(exp_roi_delta, 7), abs=1e-7)
    for label, box in subject_regions.items():
        eb = _mean_luma(before_px, box)
        em = _mean_luma(mixed_px, box)
        et = _mean_luma(target_px, box)
        er = _mean_luma(reverse_px, box)
        got = sub_row["subject_regions"][label]
        assert got["before"] == pytest.approx(round(eb, 7), abs=1e-7)
        assert got["trials"]["mixed"]["after"] == pytest.approx(round(em, 7), abs=1e-7)
        assert got["trials"]["mixed"]["delta"] == pytest.approx(round(em - eb, 7), abs=1e-7)
        assert got["trials"]["target"]["delta"] == pytest.approx(round(et - eb, 7), abs=1e-7)
        assert got["trials"]["reverse"]["delta"] == pytest.approx(round(er - eb, 7), abs=1e-7)
    # Face darkens while sky & whole ROI brighten on the deterministic synthetic backlit fixture.
    assert sub_row["subject_regions"]["face"]["trials"]["mixed"]["delta"] < -0.0005
    assert sub_row["subject_regions"]["face"]["trials"]["mixed"]["opposite"] is True
    assert sub_row["subject_regions"]["sky"]["trials"]["mixed"]["delta"] > 0.0005
    assert sub_row["subject_regions"]["sky"]["trials"]["mixed"]["aligned"] is True
    assert sub_row["subject_regions"]["face"]["trials"]["target"]["delta"] > 0.0005
    assert sub_row["subject_regions"]["face"]["trials"]["reverse"]["delta"] < -0.0005

    # 3. Unconditional hold/admit match & mismatch matrix (all 4 combinations + 2-case isolation).
    # (a) expect=hold, actual=admit -> subject-1/mixed-expected-hold only
    assert res_hold_miss["failures"] == ["subject-1/mixed-expected-hold"]

    # (b) expect=admit, actual=admit -> pass
    m_admit = tmp_path / "admit.json"
    m_admit.write_text(json.dumps([admit_subject, base_control]), encoding="utf-8")
    res_admit_ok = verifier.run_quality_set(tmp_path, m_admit, tmp_path / "admit-ok", expect=ref_report)
    assert res_admit_ok["failures"] == []

    # (c) expect=hold, actual=hold on subject-1 while control-2 stays admitted -> pass (supersedes ONLY subject-1 mixed-held)
    monkeypatch.setattr(verifier, "evaluate_trial_candidate", _make_stub_eval({subject_pid: False, control_pid: True}))
    res_hold_ok = verifier.run_quality_set(tmp_path, m_hold, tmp_path / "hold-ok", expect=ref_report)
    assert res_hold_ok["failures"] == []

    # (d) expect=hold on subject-1 (held), unannotated control-2 ALSO held -> control-2/mixed-held MUST still fire
    monkeypatch.setattr(verifier, "evaluate_trial_candidate", _make_stub_eval({subject_pid: False, control_pid: False}))
    res_iso = verifier.run_quality_set(tmp_path, m_hold, tmp_path / "hold-iso", expect=ref_report)
    assert res_iso["failures"] == ["control-2/mixed-held"]

    # (e) expect=admit, actual=hold -> subject-1/mixed-expected-admit MUST fire (plus mixed-held since only hold supersedes it)
    monkeypatch.setattr(verifier, "evaluate_trial_candidate", _make_stub_eval({subject_pid: False, control_pid: True}))
    res_admit_miss = verifier.run_quality_set(tmp_path, m_admit, tmp_path / "admit-miss", expect=ref_report)
    assert "subject-1/mixed-expected-admit" in res_admit_miss["failures"]
    assert "subject-1/mixed-held" in res_admit_miss["failures"]

    # (f) Regression: explicit expect_mixed="admit" must NOT suppress a NEW opposite-direction miss (<id>/mixed).
    monkeypatch.setattr(
        verifier, "evaluate_trial_candidate",
        _make_stub_eval({subject_pid: True, control_pid: True}, force_opp_mixed_ids=(subject_pid,)),
    )
    res_new_opp = verifier.run_quality_set(tmp_path, m_admit, tmp_path / "admit-new-opp", expect=ref_report)
    assert "subject-1" in res_new_opp["missed_regions"]
    assert "subject-1/mixed" in res_new_opp["failures"]

    # 4. Identity mismatch still raises ValueError even when expect_mixed is explicitly specified.
    mismatch_manifest = tmp_path / "mismatch.json"
    mismatch_manifest.write_text(json.dumps([dict(hold_subject, direction="decrease"), base_control]), encoding="utf-8")
    with pytest.raises(ValueError, match="Reference inputs"):
        verifier.run_quality_set(tmp_path, mismatch_manifest, tmp_path / "mismatch-out", expect=ref_report)

    # 5. Invalid/missing/malformed/out-of-bounds/duplicate-key subject_regions & invalid expect_mixed fail closed.
    bad_manifests = [
        json.dumps([dict(base_subject, subject_regions={})]),
        json.dumps([dict(base_subject, subject_regions=None)]),
        json.dumps([dict(base_subject, subject_regions={"BAD": [0.44, 0.34, 0.56, 0.50]})]),
        json.dumps([dict(base_subject, subject_regions={"face": [0.10, 0.34, 0.56, 0.50]})]),
        json.dumps([dict(base_subject, subject_regions={"face": [0.44, 0.34, 0.445, 0.50]})]),
        json.dumps([dict(base_subject, subject_regions={"face": None})]),
        json.dumps([dict(base_subject, expect_mixed="block")]),
        json.dumps([dict(base_subject, expect_mixed=True)]),
        json.dumps([dict(base_subject, extra_key="nope")]),
        '[{"id":"subject-1","file":"synth-subject.ARW","roi":[0.34,0.25,0.66,0.80],"direction":"increase","subject_regions":{"face":[0.44,0.34,0.56,0.50],"face":[0.45,0.35,0.55,0.49]}}]',
    ]
    for i, raw in enumerate(bad_manifests):
        bad_file = tmp_path / f"bad-{i}.json"
        bad_file.write_text(raw, encoding="utf-8")
        out_dir = tmp_path / f"bad-out-{i}"
        with pytest.raises(ValueError):
            verifier.run_quality_set(tmp_path, bad_file, out_dir)
        assert not out_dir.exists()
    assert src_subject.read_bytes() == b"synthetic backlit raw"
    assert src_control.read_bytes() == b"synthetic control raw"
