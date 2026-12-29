"""Offline unit tests for Ollama NDJSON streaming, prompt caching, and local OTel/Phoenix export."""
from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from photocoach import ollama_client as client
from photocoach.agent_runtime import AgentRuntime, RunBudget, TraceSpan, replay_run_record
from photocoach.agent_tools import ToolSpec
from photocoach.api_coach import (
    ApiCoach,
    ApiConfig,
    ApiError,
    TransportProgress,
    build_payload,
    build_tool_turn_payload,
    parse_tool_turn_response,
    prompt_cache_key_for_request,
)
from photocoach.coach import CoachRequest
from photocoach.otel_local import (
    DEFAULT_PHOENIX_OTLP_ENDPOINT,
    configure_local_otel_exporter,
    export_run_record_to_otel,
    is_loopback_otel_endpoint,
)
from photocoach.state import EDIT_PIPELINE_VERSION, EditValues
from photocoach.telemetry import TraceStore, _sanitize_per_turn_diagnostics, export_otel_spans


def _make_request(photo_id: str = "a" * 64, session_id: str = "sess-1") -> CoachRequest:
    img = np.full((16, 24, 3), 128, dtype=np.uint8)
    params = EditValues(base_rendering="natural_v1", goal="Clean natural light").to_dict()
    return CoachRequest(
        request_id="req-1",
        photo_id=photo_id,
        session_id=session_id,
        state_version=1,
        before_state_version=0,
        pipeline_version=EDIT_PIPELINE_VERSION,
        goal="Clean natural light",
        question="Review exposure",
        parameters=params,
        before_parameters=params,
        recent_operations=(),
        before_preview=img,
        current_preview=img,
    )


def _valid_feedback_json() -> str:
    return json.dumps({
        "answer": "Looks slightly flat.",
        "main_change": "Small exposure lift.",
        "reason": "Midtones sit low.",
        "next_step_or_stop": "Try +0.15 EV.",
        "observe_and_stop_when": "Stop when highlights stay clean.",
        "observed": "Midtones are muted.",
        "inferred": "Scene is mildly underexposed.",
        "preference": "Natural tone.",
        "actions": [],
        "workflow": {
            "version": 1,
            "decision": "inspect",
            "objective": "Check exposure balance",
            "findings": [{
                "region": "whole",
                "observation": "Mean display luminance is moderate.",
                "interpretation": "Mildly dark overall.",
                "category": "technical",
                "confidence": "medium",
            }],
            "checks": [{
                "region": "whole",
                "metric": "visual",
                "direction": "visual",
                "expectation": "Confirm overall balance.",
            }],
            "uncertainty": "Reduced preview only.",
        },
    })


class _FakeStreamHTTP:
    """Minimal fake HTTPConnection yielding NDJSON lines for /api/chat streaming tests."""

    def __init__(self, lines: list[bytes], *, status: int = 200, on_line=None):
        self._lines = list(lines)
        self._idx = 0
        self.status = status
        self.sock = None
        self._on_line = on_line
        self.requested: tuple[str, str, dict] | None = None

    def request(self, method, path, body=None, headers=None):
        self.requested = (method, path, json.loads(body.decode("utf-8")) if body else {})

    def getresponse(self):
        return self

    def readline(self, _limit: int = -1) -> bytes:
        if self._on_line is not None:
            self._on_line(self._idx)
        if self._idx >= len(self._lines):
            return b""
        line = self._lines[self._idx]
        self._idx += 1
        return line

    def read(self, _limit: int = -1) -> bytes:
        return b""

    def close(self):
        pass


def test_accumulate_chat_stream_chunks_assembles_thinking_content_tools_and_metrics():
    doc = client.accumulate_chat_stream_chunks([
        {"model": "qwen3.6:27b", "message": {"role": "assistant", "thinking": "Step 1. ", "content": ""}},
        {"message": {"role": "assistant", "thinking": "Step 2.", "content": "Hello "}},
        {"message": {"content": "world", "tool_calls": [{"id": "c1", "function": {"name": "inspect_raw_headroom", "arguments": {}}}]}},
        {
            "done": True,
            "done_reason": "tool_calls",
            "model": "qwen3.6:27b",
            "prompt_eval_count": 1200,
            "eval_count": 85,
            "eval_duration": 1_500_000_000,
            "total_duration": 2_000_000_000,
        },
    ])
    assert doc["done"] is True
    assert doc["done_reason"] == "tool_calls"
    assert doc["message"]["role"] == "assistant"
    assert doc["message"]["thinking"] == "Step 1. Step 2."
    assert doc["message"]["content"] == "Hello world"
    assert len(doc["message"]["tool_calls"]) == 1
    assert doc["prompt_eval_count"] == 1200
    assert doc["eval_count"] == 85


def test_accumulate_chat_stream_chunks_rejects_incomplete_and_error():
    with pytest.raises(client.LocalError, match="incomplete stream"):
        client.accumulate_chat_stream_chunks([{"message": {"role": "assistant", "content": "partial"}}])
    with pytest.raises(client.LocalError):
        client.accumulate_chat_stream_chunks([{"error": "model requires newer version of Ollama"}])


def test_chat_payload_stream_flag_defaults_false():
    default_p = client.chat_payload("qwen3.6:27b", [{"role": "user", "content": "hi"}])
    stream_p = client.chat_payload("qwen3.6:27b", [{"role": "user", "content": "hi"}], stream=True)
    assert default_p["stream"] is False
    assert stream_p["stream"] is True


def test_ollama_exchange_streaming_progress_cancel_and_size_limit(monkeypatch):
    lines = [
        (json.dumps({"message": {"role": "assistant", "thinking": "Checking..."}}) + "\n").encode(),
        (json.dumps({"message": {"role": "assistant", "content": '{"ok": '}}) + "\n").encode(),
        (json.dumps({"message": {"content": "true}"}, "done": True, "done_reason": "stop", "eval_count": 4}) + "\n").encode(),
    ]
    fake = _FakeStreamHTTP(lines)
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *_a, **_kw: fake)
    events: list[dict] = []
    doc = client.exchange("/api/chat", {"model": "qwen3.6:27b", "messages": [], "stream": True}, progress=events.append)
    assert doc["done"] is True
    assert doc["message"]["content"] == '{"ok": true}'
    assert doc["message"]["thinking"] == "Checking..."
    assert events and events[0]["stage"] == "thinking"
    assert any(e["stage"] == "generating" for e in events)
    assert fake.requested[2]["stream"] is True

    # Instant mid-stream cancellation
    cancel = threading.Event()
    cancel_fake = _FakeStreamHTTP(lines, on_line=lambda i: cancel.set() if i == 1 else None)
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *_a, **_kw: cancel_fake)
    with pytest.raises(client.LocalError) as exc_info:
        client.exchange("/api/chat", {"model": "qwen3.6:27b", "messages": [], "stream": True}, cancel=cancel)
    assert exc_info.value.code == "cancelled"

    # Cumulative 2 MiB guard
    big_chunk = "x" * (client.MAX_JSON // 2 + 100)
    big_lines = [
        (json.dumps({"message": {"role": "assistant", "content": big_chunk}}) + "\n").encode(),
        (json.dumps({"message": {"content": big_chunk}, "done": True, "done_reason": "stop"}) + "\n").encode(),
    ]
    big_fake = _FakeStreamHTTP(big_lines)
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *_a, **_kw: big_fake)
    with pytest.raises(client.LocalError) as size_exc:
        client.exchange("/api/chat", {"model": "qwen3.6:27b", "messages": [], "stream": True})
    assert size_exc.value.code == "response"
    assert "2 MiB" in size_exc.value.detail

    # Incomplete stream without done: true
    trunc_fake = _FakeStreamHTTP(lines[:1])
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *_a, **_kw: trunc_fake)
    with pytest.raises(client.LocalError) as trunc_exc:
        client.exchange("/api/chat", {"model": "qwen3.6:27b", "messages": [], "stream": True})
    assert trunc_exc.value.code == "response"


def test_api_coach_ollama_streaming_only_on_production_exchange(monkeypatch):
    req = _make_request()
    cfg = ApiConfig(protocol="ollama", endpoint="http://127.0.0.1:11435/api/chat", model="qwen3.6:27b", max_output_tokens=1024, timeout_seconds=30)
    seen_streams: list[bool] = []

    # 1. Monkeypatched exchange stays non-streaming for legacy test compatibility.
    def fake_exchange(path, payload, **kwargs):
        seen_streams.append(bool(payload.get("stream")))
        return {"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": _valid_feedback_json()}}

    monkeypatch.setattr(client, "exchange", fake_exchange)
    ApiCoach(cfg, "", supports_tools=False).step(req, "sys", [{"role": "user", "text": "hi"}])
    assert seen_streams == [False]

    # 2. Live production exchange enables stream=True and advances progress to "receiving".
    lines = [
        (json.dumps({"message": {"role": "assistant", "content": _valid_feedback_json()}}) + "\n").encode(),
        (json.dumps({"done": True, "done_reason": "stop", "eval_count": 10}) + "\n").encode(),
    ]
    fake_http = _FakeStreamHTTP(lines)
    monkeypatch.setattr(client, "exchange", client._PRODUCTION_EXCHANGE)
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *_a, **_kw: fake_http)
    prog = TransportProgress()
    resp = ApiCoach(cfg, "", supports_tools=False).step(req, "sys", [{"role": "user", "text": "hi"}], progress=prog)
    assert fake_http.requested[2]["stream"] is True
    assert resp.final_feedback is not None
    assert prog.snapshot()[0] == "receiving"


def test_prompt_cache_key_scoping_and_payload_injection():
    req = _make_request()
    openai_resp = ApiConfig(protocol="responses", endpoint="https://api.openai.com/v1/responses", model="gpt-6-luna", max_output_tokens=1024, timeout_seconds=30)
    openai_chat = ApiConfig(protocol="chat_completions", endpoint="https://api.openai.com/v1/chat/completions", model="gpt-4.1", max_output_tokens=1024, timeout_seconds=30)
    custom_chat = ApiConfig(protocol="chat_completions", endpoint="https://example.invalid/v1/chat/completions", model="custom-m", max_output_tokens=1024, timeout_seconds=30)
    gemini_cfg = ApiConfig(protocol="gemini", endpoint="https://generativelanguage.googleapis.com/v1beta/models", model="gemini-3.5-flash", max_output_tokens=1024, timeout_seconds=30)
    ollama_cfg = ApiConfig(protocol="ollama", endpoint="http://127.0.0.1:11435/api/chat", model="qwen3.6:27b", max_output_tokens=1024, timeout_seconds=30)

    k_resp = prompt_cache_key_for_request(openai_resp, req)
    k_resp_2 = prompt_cache_key_for_request(openai_resp, req)
    k_chat = prompt_cache_key_for_request(openai_chat, req)
    assert k_resp is not None and k_resp == k_resp_2 and k_resp.startswith("pc-")
    assert k_chat is not None and k_chat != k_resp
    assert prompt_cache_key_for_request(custom_chat, req) is None
    assert prompt_cache_key_for_request(gemini_cfg, req) is None
    assert prompt_cache_key_for_request(ollama_cfg, req) is None

    # No session_id / photo_id literal exposed inside key
    assert req.session_id not in k_resp
    assert req.photo_id[:8] not in k_resp

    p_single = build_payload(openai_resp, req, prompt_cache_key=k_resp)
    p_chat_single = build_payload(openai_chat, req, prompt_cache_key=k_chat)
    assert p_single["prompt_cache_key"] == k_resp
    assert p_chat_single["prompt_cache_key"] == k_chat

    # Multi-turn prefix stability & prompt_cache_key persistence across turns 1 & 2
    tool = ToolSpec("inspect_raw_headroom", "Inspect headroom", {"type": "object", "properties": {}})
    msgs_t1 = [{"role": "user", "text": "Review photo", "images": [("Current", req.current_preview)]}]
    msgs_t2 = [
        *msgs_t1,
        {"role": "assistant", "raw_output": [{"type": "function_call", "call_id": "c1", "name": "inspect_raw_headroom", "arguments": "{}"}]},
        {"role": "tool_results", "results": []},
    ]
    t1 = build_tool_turn_payload(openai_resp, "SYS", msgs_t1, [tool], prompt_cache_key=k_resp)
    t2 = build_tool_turn_payload(openai_resp, "SYS", msgs_t2, [tool], prompt_cache_key=k_resp)
    assert t1["prompt_cache_key"] == t2["prompt_cache_key"] == k_resp
    assert t1["instructions"] == t2["instructions"]
    assert t1["tools"] == t2["tools"]
    assert t1["input"][0] == t2["input"][0]

    # Gemini / Ollama / invalid key never emit prompt_cache_key
    assert "prompt_cache_key" not in build_tool_turn_payload(gemini_cfg, "SYS", msgs_t1, [tool], prompt_cache_key=k_resp)
    assert "prompt_cache_key" not in build_tool_turn_payload(openai_chat, "SYS", msgs_t1, [tool], prompt_cache_key="bad key!")


def test_cached_input_tokens_parsed_and_replayed_across_protocols():
    req = _make_request()
    fb = _valid_feedback_json()

    # Gemini
    gem_cfg = ApiConfig(protocol="gemini", endpoint="https://generativelanguage.googleapis.com/v1beta/models", model="gemini-3.5-flash", max_output_tokens=1024, timeout_seconds=30)
    gem_body = json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": fb}]}}],
        "usageMetadata": {"promptTokenCount": 500, "cachedContentTokenCount": 320, "candidatesTokenCount": 120},
    }).encode()
    gem_resp = parse_tool_turn_response(gem_cfg, req, gem_body, allow_tools=False, require_schema=True)
    assert gem_resp.diagnostics["cached_input_tokens"] == 320

    # OpenAI Responses
    resp_cfg = ApiConfig(protocol="responses", endpoint="https://api.openai.com/v1/responses", model="gpt-6-luna", max_output_tokens=1024, timeout_seconds=30)
    resp_body = json.dumps({
        "status": "completed",
        "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": fb}]}],
        "usage": {"input_tokens": 600, "output_tokens": 110, "input_tokens_details": {"cached_tokens": 450}},
    }).encode()
    resp_out = parse_tool_turn_response(resp_cfg, req, resp_body, allow_tools=False, require_schema=True)
    assert resp_out.diagnostics["cached_input_tokens"] == 450

    # OpenAI Chat Completions (zero cached tokens omitted to preserve eval parity)
    chat_cfg = ApiConfig(protocol="chat_completions", endpoint="https://api.openai.com/v1/chat/completions", model="gpt-4.1", max_output_tokens=1024, timeout_seconds=30)
    chat_body_hit = json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": fb}}],
        "usage": {"prompt_tokens": 700, "completion_tokens": 90, "prompt_tokens_details": {"cached_tokens": 500}},
    }).encode()
    chat_body_zero = json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": fb}}],
        "usage": {"prompt_tokens": 700, "completion_tokens": 90, "prompt_tokens_details": {"cached_tokens": 0}},
    }).encode()
    assert parse_tool_turn_response(chat_cfg, req, chat_body_hit, allow_tools=False, require_schema=True).diagnostics["cached_input_tokens"] == 500
    assert "cached_input_tokens" not in parse_tool_turn_response(chat_cfg, req, chat_body_zero, allow_tools=False, require_schema=True).diagnostics

    # End-to-end AgentRuntime -> to_record -> replay_run_record -> telemetry sanitize
    def transport(_cfg, _key, payload_bytes, _cancel):
        seen = json.loads(payload_bytes.decode())
        assert seen.get("prompt_cache_key", "").startswith("pc-")
        return 200, resp_body

    adapter = ApiCoach(resp_cfg, "sk-test-fake-key-1234567890", transport=transport)
    run = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=1)).run(req)
    record = run.to_record(req)
    assert record["diagnostics"]["per_turn"][0]["cached_input_tokens"] == 450
    replayed = replay_run_record(record)
    assert replayed["valid"] is True
    sanitized_turns = _sanitize_per_turn_diagnostics(record["diagnostics"]["per_turn"])
    assert sanitized_turns[0]["cached_input_tokens"] == 450


def test_loopback_otel_guard_openinference_attrs_and_cli(monkeypatch, tmp_path):
    assert is_loopback_otel_endpoint(DEFAULT_PHOENIX_OTLP_ENDPOINT)
    assert is_loopback_otel_endpoint("http://localhost:4318/v1/traces")
    assert is_loopback_otel_endpoint("https://[::1]:6006/v1/traces")
    assert not is_loopback_otel_endpoint("https://app.phoenix.arize.com/v1/traces")
    assert not is_loopback_otel_endpoint("http://user:pass@127.0.0.1:6006/v1/traces")
    assert not is_loopback_otel_endpoint("ftp://127.0.0.1:6006/v1/traces")
    assert not is_loopback_otel_endpoint("http://127.0.0.1:99999/v1/traces")

    with pytest.raises(ValueError, match="loopback"):
        configure_local_otel_exporter("https://remote.example.com/v1/traces")

    # Fake OpenTelemetry tracer verifies OpenInference span kind & cache_read tokens.
    captured: list[tuple[str, dict]] = []

    class _FakeTracer:
        @contextmanager
        def start_as_current_span(self, name, attributes=None):
            captured.append((name, dict(attributes or {})))
            yield

    fake_otel_trace = SimpleNamespace(get_tracer=lambda _name: _FakeTracer())
    fake_otel_pkg = SimpleNamespace(trace=fake_otel_trace)
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_otel_pkg)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_otel_trace)

    ok = export_otel_spans(
        "run-42",
        (
            TraceSpan(0, "reason", "turn_1_final", 0.0, 120.5, "ok", input_tokens=600, output_tokens=110,
                      detail={"protocol": "responses", "cached_input_tokens": 450}),
            TraceSpan(1, "tool", "inspect_raw_headroom", 120.5, 12.0, "ok", detail={}),
        ),
        {"protocol": "responses", "model": "gpt-6-luna"},
    )
    assert ok is True
    assert captured[0][1]["openinference.span.kind"] == "AGENT"
    assert captured[1][1]["openinference.span.kind"] == "LLM"
    assert captured[1][1]["llm.token_count.prompt"] == 600
    assert captured[1][1]["llm.token_count.completion"] == 110
    assert captured[1][1]["llm.token_count.prompt_details.cache_read"] == 450
    assert captured[2][1]["openinference.span.kind"] == "TOOL"

    # Replay through export_run_record_to_otel + redact forbidden literal
    captured.clear()
    trace_dir = tmp_path / "traces"
    store = TraceStore(trace_dir)
    rec = {
        "run_id": "run-cli-1",
        "protocol": "responses",
        "model": "gpt-6-luna",
        "decision": "stop",
        "turns_used": 1,
        "tool_calls": 0,
        "spans": [{"node": "reason", "name": "turn_1_final", "status": "ok", "duration_ms": 50.0,
                   "input_tokens": 200, "output_tokens": 40, "detail": {"cached_input_tokens": 120}}],
    }
    store.record_run("run-cli-1", rec)
    assert export_run_record_to_otel({**rec, "run_id": r"C:\secret\photo.ARW"}, forbidden_literals=(r"C:\secret\photo.ARW",))
    assert r"C:\secret" not in captured[0][1]["photocoach.run_id"]

    # CLI rejects non-loopback endpoint cleanly with exit code 2
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "inspect_otel_traces.py"
    proc = subprocess.run(
        [sys.executable, str(script_path),
         "--trace-dir", str(trace_dir), "--endpoint", "https://remote.example.com/v1/traces"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 2
    assert "loopback" in (proc.stderr or "").lower()

    # CLI rejects a regular file path cleanly on both --trace-dir and --trace-file alias
    single_file = tmp_path / "single.jsonl"
    single_file.write_text("{}\n", encoding="utf-8")
    for flag in ("--trace-dir", "--trace-file"):
        proc_file = subprocess.run(
            [sys.executable, str(script_path), flag, str(single_file), "--console"],
            capture_output=True, text=True, encoding="utf-8",
        )
        assert proc_file.returncode == 2
        assert "directory" in (proc_file.stderr or "").lower()


def test_agent_eval_rejects_non_loopback_otel_before_writing_output(tmp_path, capsys):
    from photocoach import agent_eval

    out_dir = tmp_path / "eval-out"
    rc = agent_eval.main(["--output", str(out_dir), "--otel-endpoint", "https://remote.example/v1/traces"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "loopback" in captured.err.lower()
    assert not out_dir.exists()
