"""Tests for AgentRuntime state graph, RunBudget, 4-protocol tool calling, reflexion repair, and replay."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import threading

import numpy as np
import pytest

from photocoach import api_coach as api
from photocoach.adjustments import render_edit
from photocoach.agent_runtime import (
    AgentProgress,
    AgentRuntime,
    RunBudget,
    replay_run_record,
)
from photocoach.agent_tools import (
    ToolCall,
    ToolResult,
    build_default_tool_registry,
)
from photocoach.budget import BudgetExceeded, SessionBudget
from photocoach.coach import build_request
from photocoach.imaging import quantize_srgb
from photocoach.state import StateStore


def _make_request():
    store = StateStore()
    state = store.activate(Path("C:/secret-dir/private-raw.ARW"), "secret-hash-1234")
    pixels = np.full((64, 96, 3), 72, dtype=np.uint8)
    request = build_request(state, state, store.events, pixels, pixels,
                            question="Lift the midtones and check detail.", source_size=(96, 64))
    return store, state, request


def _sample_workflow(decision="recommend", metric="mean_luminance", direction="increase"):
    return {
        "version": 1,
        "decision": decision,
        "objective": "Lift the midtones carefully without clipping highlights.",
        "findings": [{
            "region": "center",
            "observation": "The center preview appears dim.",
            "interpretation": "A moderate exposure lift is a reversible trial.",
            "category": "technical",
            "confidence": "medium",
        }],
        "checks": [{
            "region": "center",
            "metric": metric,
            "direction": direction,
            "expectation": "Center luminance moves in the intended direction.",
        }],
        "uncertainty": "Preview luminance does not measure aesthetic preference.",
    }


def _final_json(actions=None, workflow=None):
    payload = {field: "Measured photographic guidance." for field in api.FEEDBACK_FIELDS}
    payload["actions"] = actions if actions is not None else []
    payload["workflow"] = workflow if workflow is not None else _sample_workflow()
    return payload


def _tool_response(protocol: str, call_name: str, args: dict, *, thought_sig: str = "sig-xyz"):
    if protocol == "gemini":
        return json.dumps({
            "candidates": [{
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"thought": True, "text": "Checking crop first."},
                        {"functionCall": {"id": "fc-1", "name": call_name, "args": args},
                         "thoughtSignature": thought_sig},
                    ]
                },
            }],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 30, "thoughtsTokenCount": 12},
        }).encode()
    if protocol == "responses":
        return json.dumps({
            "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {"type": "function_call", "call_id": "fc-1", "name": call_name, "arguments": json.dumps(args)},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 40},
        }).encode()
    if protocol == "ollama":
        return json.dumps({
            "done": True,
            "done_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "fc-1", "function": {"name": call_name, "arguments": args}}],
            },
            "prompt_eval_count": 100,
            "eval_count": 40,
        }).encode()
    return json.dumps({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "fc-1", "type": "function",
                                "function": {"name": call_name, "arguments": json.dumps(args)}}],
            },
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 40},
    }).encode()


def _final_response(protocol: str, body_dict: dict):
    text = json.dumps(body_dict)
    if protocol == "gemini":
        return json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 150, "candidatesTokenCount": 80, "thoughtsTokenCount": 10},
        }).encode()
    if protocol == "responses":
        return json.dumps({
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 150, "output_tokens": 80},
        }).encode()
    if protocol == "ollama":
        return json.dumps({
            "done": True,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": text},
            "prompt_eval_count": 150,
            "eval_count": 80,
        }).encode()
    return json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 150, "completion_tokens": 80},
    }).encode()


@pytest.mark.parametrize("bad", [True, -1, float("inf"), float("nan"), Decimal("NaN"), "oops"])
def test_invalid_run_limits_rejected(bad):
    with pytest.raises(ValueError):
        RunBudget(max_run_usd=bad)
    with pytest.raises(ValueError):
        RunBudget(max_wall_seconds=bad)


def test_run_budget_resolver_rejects_invalid_timeouts_and_false_like_flags():
    from photocoach.agent_runtime import resolve_run_budget
    for invalid in (False, True, -10, 0, float("nan"), float("inf"), None, "90"):
        with pytest.raises(ValueError, match="timeout_seconds"):
            resolve_run_budget("gemini", timeout_seconds=invalid)
    for invalid in (0, 1, None, "false"):
        with pytest.raises(ValueError, match="verify_before_finalize"):
            resolve_run_budget("gemini", verify_before_finalize=invalid)
    assert not resolve_run_budget("gemini", timeout_seconds=30, verify_before_finalize=False).verify_before_finalize


@pytest.mark.parametrize("case", ["missing_session", "missing_reserve", "too_small", "pre_reserved"])
def test_run_allocation_blocks_unfunded_first_turn_before_transport(case):
    _, state, req = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    calls = []

    def transport(*args):
        calls.append(1)
        return 200, _final_response("gemini", _final_json())

    budget = None if case == "missing_session" else SessionBudget(
        call_limit=8, reserve_usd=None if case == "missing_reserve" else "0.05",
    )
    ticket = budget.reserve() if case == "pre_reserved" else None
    runtime = AgentRuntime(api.ApiCoach(cfg, "k", transport), session_budget=budget,
                           run_budget=RunBudget(max_run_usd=Decimal("0.01")))
    with pytest.raises(api.ApiError) as failed:
        runtime.run(req, state=state, initial_ticket=ticket)
    assert failed.value.code == "rate_limit" and isinstance(failed.value.__cause__, BudgetExceeded)
    assert replay_run_record(failed.value.__cause__.trace_record)["valid"]
    assert not calls
    if budget:
        assert budget.attempts == int(ticket is not None) and not budget.in_flight


def test_run_allocation_resets_per_run_and_does_not_count_other_session_attempts():
    from photocoach.agent_runtime import resolve_run_budget
    _, state, req = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    budget = SessionBudget(call_limit=10, budget_usd="0.30", reserve_usd="0.05")
    seen = []

    def transport(c, k, payload, cancel):
        seen.append(json.loads(payload))
        if len(seen) % 2:
            # An unrelated session call must not consume this run's allowance.
            budget.settle(budget.reserve(), success=False)
            return 200, _tool_response("gemini", "analyze_color_zones", {})
        return 200, _final_response("gemini", _final_json())

    runtime = AgentRuntime(api.ApiCoach(cfg, "k", transport), session_budget=budget,
                           run_budget=resolve_run_budget("gemini", max_run_usd=Decimal("0.10")))
    for ticket in (budget.reserve(), None):
        result = runtime.run(req, state=state, initial_ticket=ticket)
        assert result.turns_used == 2 and not result.aborted_reason
        assert "tools" in seen[-2] and "tools" not in seen[-1]
        assert not budget.in_flight
    assert budget.attempts == 6 and budget.allocated_usd == Decimal("0.30")


def test_run_allocation_honors_actual_overrun_and_unresolved_reservations():
    from photocoach.i18n import localize_budget_reason
    _, state, req = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    for cap, price in (("0.05", None), ("0.10", "1000")):
        budget = SessionBudget(call_limit=10, reserve_usd="0.05",
                               input_usd_per_million=price, output_usd_per_million=price)
        seen = []

        def transport(c, k, payload, cancel):
            seen.append(1)
            return 200, _tool_response("gemini", "analyze_color_zones", {})

        runtime = AgentRuntime(api.ApiCoach(cfg, "k", transport), session_budget=budget,
                               run_budget=RunBudget(max_run_usd=Decimal(cap)))
        with pytest.raises(BudgetExceeded, match="Run dollar allocation") as failed:
            runtime.run(req, state=state)
        assert replay_run_record(failed.value.trace_record)["nodes"][-1] == "abort"
        assert "预算" in localize_budget_reason(str(failed.value), zh=True)
        assert budget.attempts == len(seen) == 1 and not budget.in_flight
        assert not budget.blocked_reason


@pytest.mark.parametrize("cap", ["0.10", "0.15"])
def test_run_allocation_reserves_rate_limit_retry_and_forces_last_answer(monkeypatch, cap):
    from types import SimpleNamespace
    import photocoach.agent_runtime as runtime_module

    clock = [0.0]
    progress = AgentProgress(5)
    waits = []

    def wait(seconds):
        waits.append(progress.agent_snapshot()[2])
        clock[0] += seconds

    monkeypatch.setattr(runtime_module, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=wait,
    ))
    _, state, req = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    seen = []

    def transport(c, k, payload, cancel):
        seen.append(json.loads(payload))
        if len(seen) == 1:
            return 200, _tool_response("gemini", "analyze_color_zones", {})
        if len(seen) == 2:
            raise api.ApiError("rate_limit", http_status=429)
        assert progress.agent_snapshot() == (2, 5, "Finalizing structured guidance")
        return 200, _final_response("gemini", _final_json())

    budget = SessionBudget(call_limit=9, reserve_usd="0.05")
    runtime = AgentRuntime(api.ApiCoach(cfg, "k", transport), session_budget=budget,
                           run_budget=RunBudget(max_llm_turns=5, max_run_usd=Decimal(cap)))
    if cap == "0.10":
        with pytest.raises(api.ApiError) as err:
            runtime.run(req, state=state, progress=progress)
        assert err.value.code == "rate_limit" and len(seen) == 2 and clock[0] == 0.0
        assert not waits
    else:
        result = runtime.run(req, state=state, progress=progress)
        assert set(waits) == {"Waiting to retry after a rate limit"}
        assert len(seen) == 3 and result.turn_diagnostics[-1]["retries"] == 1
        assert "tools" in seen[1] and "tools" not in seen[2]
    assert budget.allocated_usd == Decimal(cap) and not budget.in_flight


def test_session_budget_can_authorize_turns():
    budget = SessionBudget(call_limit=5, budget_usd="1.00", reserve_usd="0.30")
    assert budget.can_authorize_turns(3) is None
    assert budget.can_authorize_turns(4) is not None
    t = budget.reserve()
    budget.settle(t, 100, 100, success=False)
    assert budget.can_authorize_turns(2) is None
    assert budget.can_authorize_turns(3) is not None


@pytest.mark.parametrize("protocol", ["gemini", "responses", "chat_completions", "ollama"])
def test_four_protocols_tool_roundtrip_and_multimodal_crop(protocol):
    _, state, request = _make_request()
    endpoint = ("http://127.0.0.1:11435/api/chat" if protocol == "ollama"
                else api.GEMINI_ENDPOINT if protocol == "gemini"
                else "https://api.openai.com/v1/responses")
    model = ("qwen3.6:27b" if protocol == "ollama"
             else "gemini-3.8-flash" if protocol == "gemini"
             else "gpt-6-astra")
    cfg = api.ApiConfig(endpoint, model, protocol)
    captured_payloads: list[dict] = []

    def transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        captured_payloads.append(doc)
        serialized = payload_bytes.decode("utf-8")
        assert "secret-dir" not in serialized and "secret-hash" not in serialized
        if len(captured_payloads) == 1:
            return 200, _tool_response(protocol, "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 256})
        return 200, _final_response(protocol, _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
        ))

    adapter = api.ApiCoach(cfg, "" if protocol == "ollama" else "test-api-key", transport=transport)
    session_budget = SessionBudget(call_limit=5)
    runtime = AgentRuntime(adapter, build_default_tool_registry(), run_budget=RunBudget(max_llm_turns=3, verify_before_finalize=False),
                           session_budget=session_budget)
    crop_patch = np.full((128, 128, 3), 90, dtype=np.uint8)

    def render_crop(x_norm, y_norm, size_px, apply_current_edits=True):
        return crop_patch, {"edge_energy_mean": 0.12, "rect_px": [0, 0, 128, 128]}

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    result = runtime.run(request, state=state, render_trial=render_trial, render_crop_100pct=render_crop)
    assert result.turns_used == 2 and result.tool_calls_used == 1
    assert session_budget.attempts == 2 and session_budget.in_flight == 0
    assert result.feedback.agent_report and result.feedback.agent_report.can_apply
    assert len(result.feedback.inspected_crops) == 1
    assert len(captured_payloads) == 2

    second_payload = captured_payloads[1]
    if protocol == "gemini":
        # Preserved thoughtSignature from turn 1 and attached multimodal FunctionResponse.parts with $ref
        model_turn = second_payload["contents"][1]
        assert model_turn["role"] == "model"
        assert model_turn["parts"][1]["thoughtSignature"] == "sig-xyz"
        tool_turn = second_payload["contents"][2]
        fr = tool_turn["parts"][0]["functionResponse"]
        assert fr["name"] == "inspect_region_100pct" and len(fr["parts"]) == 1
        assert "inlineData" in fr["parts"][0]
        assert fr["response"]["attached_images"][0]["image"]["$ref"] == fr["parts"][0]["inlineData"]["displayName"]
    elif protocol == "responses":
        assert any(item.get("type") == "function_call_output" for item in second_payload["input"])
        assert any(item.get("role") == "user" and any(p.get("type") == "input_image" for p in item["content"])
                   for item in second_payload["input"][1:])
    elif protocol == "ollama":
        assert any(m.get("role") == "tool" and m.get("tool_name") == "inspect_region_100pct"
                   for m in second_payload["messages"])
        assert any(m.get("role") == "user" and m.get("images") for m in second_payload["messages"][2:])
    else:
        assert any(m.get("role") == "tool" for m in second_payload["messages"])
        assert any(m.get("role") == "user" and isinstance(m.get("content"), list)
                   and any(p.get("type") == "image_url" for p in m["content"])
                   for m in second_payload["messages"][2:])


def test_visual_reflexion_self_repair_and_detail_gate():
    store, state, request = _make_request()
    before_history = tuple(store.undo_stack)
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    turn_idx = 0
    render_calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal turn_idx
        turn_idx += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        if turn_idx == 1:
            # Turn 1: propose Detail sharpening WITHOUT 100% crop -> blocked by policy gate!
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "detail.sharpening", "value": 45}],
                "workflow": _sample_workflow(metric="visual", direction="visual"),
            })
        if turn_idx == 2:
            # Verify tool error instructed 100% inspection; now inspect 100% crop + wrong-direction exposure trial
            text = json.dumps(doc)
            assert "100%" in text
            return 200, _tool_response("gemini", "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 256})
        if turn_idx == 3:
            # Turn 3: propose excessive darkening when check expects increase -> fails numeric check, triggers reflexion
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": -0.8}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        if turn_idx == 4:
            # Turn 4: repair with positive lift + sharpening (now unlocked!)
            text = json.dumps(doc)
            assert "FAILED" in text
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
                    {"operation": "set", "parameter": "detail.sharpening", "value": 35},
                ],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        # Turn 5: finalize matching repaired trial (must reuse cached trial report without extra render!)
        return 200, _final_response("gemini", _final_json(
            actions=[
                {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
                {"operation": "set", "parameter": "detail.sharpening", "value": 35},
            ],
            workflow=_sample_workflow(metric="mean_luminance", direction="increase"),
        ))

    def render_trial(values):
        nonlocal render_calls
        render_calls += 1
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    adapter = api.ApiCoach(cfg, "test-key", transport=transport)
    runtime = AgentRuntime(adapter, build_default_tool_registry(), run_budget=RunBudget(max_llm_turns=5, max_trial_renders=3))
    result = runtime.run(
        request, state=state, render_trial=render_trial,
        render_crop_100pct=lambda x, y, s, apply_current_edits=True: (np.full((128, 128, 3), 85, np.uint8), {"ok": True}),
    )

    assert result.turns_used == 5
    assert result.trial_renders_used == 2  # Turn 1 blocked before rendering; Turn 3 + Turn 4 rendered; Turn 5 reused!
    assert render_calls == 3  # 1 baseline (reused on Turn 4) + 2 distinct trials = 3, zero redundant render on finalize!
    assert result.feedback.agent_report.can_apply is True
    assert store.current is state and tuple(store.undo_stack) == before_history

    record = result.to_record(request)
    replayed = replay_run_record(record)
    assert replayed["valid"] and replayed["can_apply"]
    assert "reflect" in replayed["nodes"] and "trial_render" in replayed["nodes"]


def test_replay_validates_conflicts_at_span_and_run_level_and_keeps_legacy_records():
    from photocoach.coach_actions import ACTION_CONFLICT_CODES

    record = {
        "schema_version": 1, "turns_used": 1, "tool_calls_used": 1, "trial_renders_used": 0,
        "spans": [{"step_index": 0, "node": "trial_render"}],
    }
    assert replay_run_record(record)["valid"]
    detail = record["spans"][0]["detail"] = {}
    recovery = {}
    record["diagnostics"] = {"fault_recovery": recovery}
    for target, key in ((detail, "conflict_codes"), (recovery, "action_conflict_kinds")):
        for codes in ([], list(ACTION_CONFLICT_CODES), ["no_op_mask"]):
            target[key] = codes
            assert replay_run_record(record)["valid"]
        for invalid in (None, 1, "no_op_mask", ("no_op_mask",), ["bad"], ["no_op_mask"] * 2,
                        ["no_op_mask"] * 9, [["no_op_mask"]], [{}], [True]):
            target[key] = invalid
            with pytest.raises(ValueError, match=key):
                replay_run_record(record)
        target.pop(key)


def test_replay_rejects_corrupt_span_data_and_both_token_ledger_mismatches():
    span = {"step_index": 0, "node": "reason", "input_tokens": 7, "output_tokens": 2, "duration_ms": 0.5}
    record = {
        "schema_version": 1, "turns_used": 1, "tool_calls_used": 0, "trial_renders_used": 0,
        "spans": [span], "total_input_tokens": 7, "total_output_tokens": 2,
    }
    assert replay_run_record(record)["tokens"] == (7, 2)
    for key in ("total_output_tokens", "total_input_tokens"):
        with pytest.raises(ValueError, match="ledger"):
            replay_run_record({**record, key: 9})
    for bad_span in (None, {}, {**span, "step_index": False}, {**span, "node": []}, {**span, "detail": []},
                     {**span, "input_tokens": "7"}, {**span, "output_tokens": 2.1}, {**span, "duration_ms": -1},
                     {**span, "duration_ms": float("nan")}, {**span, "duration_ms": 10**500}):
        with pytest.raises(ValueError):
            replay_run_record({**record, "spans": [bad_span]})


def test_cancellation_and_stale_guard_abort_cleanly_and_settle_budget():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    cancel = threading.Event()
    calls = 0

    def transport(c, key, payload_bytes, ev):
        nonlocal calls
        calls += 1
        cancel.set()  # Cancel immediately after turn 1
        return 200, _tool_response("gemini", "analyze_color_zones", {"region": "whole"})

    budget = SessionBudget(call_limit=5)
    runtime = AgentRuntime(api.ApiCoach(cfg, "k", transport), build_default_tool_registry(),
                           session_budget=budget, run_budget=RunBudget(max_llm_turns=3))
    with pytest.raises(api.ApiError, match="cancelled"):
        runtime.run(request, state=state, cancel=cancel)
    assert calls == 1 and budget.attempts == 1 and budget.in_flight == 0

    # Stale state check aborts before sending turn 1
    budget2 = SessionBudget(call_limit=5)
    runtime2 = AgentRuntime(api.ApiCoach(cfg, "k", transport), build_default_tool_registry(), session_budget=budget2)
    with pytest.raises(api.ApiError, match="cancelled"):
        runtime2.run(request, state=state, stale_check=lambda: True)
    assert budget2.attempts == 0


@pytest.mark.parametrize("stage", ["reply", "render"])
@pytest.mark.parametrize("failure", ["timeout", "cancelled"])
def test_late_or_stale_final_never_becomes_ready(monkeypatch, stage, failure):
    from types import SimpleNamespace
    from photocoach import agent_runtime
    clock = [10.0]
    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    _, state, request = _make_request()
    rendered = []

    def transport(*_):
        if stage == "reply":
            clock[0] += 4.0
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.25}]))

    def render(values):
        rendered.append(values)
        if stage == "render":
            clock[0] += 4.0
        return np.full_like(request.current_preview, 96)

    budget = SessionBudget(call_limit=2, input_usd_per_million="1", output_usd_per_million="2")
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    agent = AgentRuntime(api.ApiCoach(cfg, "k", transport), session_budget=budget,
                         run_budget=RunBudget(max_llm_turns=1, max_wall_seconds=3))
    with pytest.raises(api.ApiError) as exc:
        agent.run(request, state=state, render_trial=render,
                  stale_check=lambda: failure == "cancelled" and clock[0] > 10)
    assert exc.value.code == failure
    assert budget.in_flight == 0 and budget.attempts == 1
    assert budget.known_cost_usd == Decimal("0.00033")
    assert bool(rendered) == (stage == "render")
    if failure == "timeout":
        record = exc.value.trace_record
        assert record["total_input_tokens"] == 150 and record["total_output_tokens"] == 90
        assert record["decision"] == "aborted" and not record["can_apply"]
        assert replay_run_record(record)["nodes"][-1] == "abort"
        if stage == "reply":
            last = record["diagnostics"]["per_turn"][-1]
            assert last["status"] == "aborted" and last["input_tokens"] == 150 and last["output_tokens"] == 90
            assert record["spans"][-1]["duration_ms"] == 4000
    else:
        assert getattr(exc.value, "trace_record", None) is None


def test_turn_timeout_shrinks_with_remaining_run_time_and_preserves_config(monkeypatch):
    from types import SimpleNamespace
    from photocoach import agent_runtime
    clock = [0.0]
    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    _, state, request = _make_request()
    timeouts = []

    def transport(config, *_):
        timeouts.append(config.timeout_seconds)
        if len(timeouts) == 1:
            clock[0] += 1.5
            return 200, _tool_response("gemini", "analyze_color_zones", {})
        return 200, _final_response("gemini", _final_json(workflow=_sample_workflow("stop")))

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=30)
    adapter = api.ApiCoach(cfg, "k", transport)
    run = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=2, max_wall_seconds=3))
    progress = AgentProgress(2)
    assert run.run(request, state=state, progress=progress).turns_used == 2
    assert len(timeouts) == 2 and 2.9 < timeouts[0] <= 3 and 1.4 < timeouts[1] <= 1.5
    assert adapter.config is cfg and cfg.timeout_seconds == 30
    assert progress.attempt_timeout == timeouts[-1]


@pytest.mark.parametrize(
    "t_start, max_wall, config_timeout, expected_max",
    [
        (1009.099, 15, 30, 15.0),
        (1009.099, 15, 120, 15.0),
        (1009.099, 15, 15, 15),
        (1009.099, 15.5, 30, 15.5),
        (1.003, 1.25, 30, 1.25),
    ],
)
def test_turn_timeout_caps_float_overshoot_at_wall_budget(
    monkeypatch, t_start, max_wall, config_timeout, expected_max
):
    from types import SimpleNamespace
    from photocoach import agent_runtime

    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: t_start))
    _, state, request = _make_request()
    seen_timeouts = []

    def transport(config, *_):
        seen_timeouts.append(config.timeout_seconds)
        assert 1 <= config.timeout_seconds <= expected_max
        return 200, _final_response("gemini", _final_json(workflow=_sample_workflow("stop")))

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=config_timeout)
    adapter = api.ApiCoach(cfg, "k", transport)
    progress = AgentProgress(2)
    run = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=2, max_wall_seconds=max_wall))
    result = run.run(request, state=state, progress=progress)
    assert result.turns_used == 1
    assert seen_timeouts == [expected_max]
    assert progress.attempt_timeout == expected_max
    assert adapter.config is cfg and cfg.timeout_seconds == config_timeout


def test_backward_monotonic_clock_stays_bounded_to_wall_budget(monkeypatch):
    from types import SimpleNamespace
    from photocoach import agent_runtime

    ticks = iter([1009.099])
    last = [1009.099]

    def fake_monotonic():
        try:
            last[0] = next(ticks)
        except StopIteration:
            last[0] = 1008.5
        return last[0]

    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=fake_monotonic))
    _, state, request = _make_request()
    seen_timeouts = []

    def transport(config, *_):
        seen_timeouts.append(config.timeout_seconds)
        assert 1 <= config.timeout_seconds <= 15
        return 200, _final_response("gemini", _final_json(workflow=_sample_workflow("stop")))

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=30)
    progress = AgentProgress(2)
    run = AgentRuntime(api.ApiCoach(cfg, "k", transport), run_budget=RunBudget(max_llm_turns=2, max_wall_seconds=15))
    run.run(request, state=state, progress=progress)
    assert seen_timeouts == [15.0]
    assert progress.attempt_timeout == 15.0


def test_timeout_preserves_non_negative_elapsed_seconds(monkeypatch):
    from types import SimpleNamespace
    from photocoach import agent_runtime

    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=30)
    adapter = api.ApiCoach(cfg, "k", lambda *_: pytest.fail("transport must not run"))

    # Immediate sub-second budget timeout where (t_start + 0.5) - t_start overshoots 0.5.
    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: 1.503))
    run_short = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=1, max_wall_seconds=0.5))
    with pytest.raises(api.ApiError) as exc_short:
        run_short.run(request, state=state)
    assert exc_short.value.code == "timeout"
    assert exc_short.value.elapsed_seconds == 0.0
    assert exc_short.value.timeout_seconds == 0.5

    # Exact overshoot exhaustion after payload encoding.
    now = [1009.099]
    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    encode = api.build_tool_turn_payload

    def slow_encode(*args, **kwargs):
        result = encode(*args, **kwargs)
        now[0] += 5.0
        return result

    monkeypatch.setattr(api, "build_tool_turn_payload", slow_encode)
    run_over = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=1, max_wall_seconds=4.0))
    with pytest.raises(api.ApiError) as exc_over:
        run_over.run(request, state=state)
    assert exc_over.value.code == "timeout"
    assert exc_over.value.elapsed_seconds == pytest.approx(5.0)
    assert exc_over.value.timeout_seconds == 4.0


@pytest.mark.parametrize("case", ["exhausted", "sub_second", "cancel_event", "stale_check"])
def test_remaining_time_exhaustion_and_cancellation_prevent_dispatch(monkeypatch, case):
    from types import SimpleNamespace
    from photocoach import agent_runtime

    now = [1009.099]
    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    _, state, request = _make_request()
    encode = api.build_tool_turn_payload

    def advance_encode(*args, **kwargs):
        result = encode(*args, **kwargs)
        if case == "exhausted":
            now[0] += 15.0
        elif case == "sub_second":
            now[0] += 14.5
        return result

    monkeypatch.setattr(api, "build_tool_turn_payload", advance_encode)
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=30)
    adapter = api.ApiCoach(cfg, "k", lambda *_: pytest.fail("transport must not be called"))
    cancel = threading.Event()
    if case == "cancel_event":
        cancel.set()
    run = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=2, max_wall_seconds=15))
    with pytest.raises(api.ApiError) as exc:
        run.run(request, state=state, cancel=cancel, stale_check=(lambda: case == "stale_check"))
    expected_code = "cancelled" if case in ("cancel_event", "stale_check") else "timeout"
    assert exc.value.code == expected_code


def test_advancing_clock_decay_and_rate_limit_retry_preserve_bounds(monkeypatch):
    from types import SimpleNamespace
    from photocoach import agent_runtime

    clock = [1009.099]

    def fake_sleep(dt):
        clock[0] += dt

    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=fake_sleep))
    _, state, request = _make_request()
    seen_timeouts = []

    def transport(config, *_):
        seen_timeouts.append(config.timeout_seconds)
        if len(seen_timeouts) == 1:
            clock[0] += 1.5
            return 200, _tool_response("gemini", "analyze_color_zones", {})
        if len(seen_timeouts) == 2:
            # Trigger one retryable turn>1 rate_limit while deadline - now > 8.0.
            return 429, b"rate limited"
        return 200, _final_response("gemini", _final_json(workflow=_sample_workflow("stop")))

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=30)
    progress = AgentProgress(3)
    run = AgentRuntime(api.ApiCoach(cfg, "k", transport), run_budget=RunBudget(max_llm_turns=3, max_wall_seconds=15))
    result = run.run(request, state=state, progress=progress)
    assert result.turns_used == 2
    assert len(seen_timeouts) == 3
    assert seen_timeouts[0] == 15.0
    assert seen_timeouts[1] == pytest.approx(13.5)
    assert 10.0 < seen_timeouts[2] < seen_timeouts[1]
    assert all(1 <= t <= 15.0 for t in seen_timeouts)
    assert progress.attempt_timeout == seen_timeouts[-1]


def test_genuine_transport_exception_surfaces_as_connection_error(monkeypatch):
    from types import SimpleNamespace
    from photocoach import agent_runtime

    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: 1009.099))
    _, state, request = _make_request()

    def failing_transport(config, *_):
        assert 1 <= config.timeout_seconds <= 15
        raise RuntimeError("sensitive-transport-failure")

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini", timeout_seconds=30)
    run = AgentRuntime(api.ApiCoach(cfg, "k", failing_transport), run_budget=RunBudget(max_llm_turns=2, max_wall_seconds=15))
    with pytest.raises(api.ApiError) as exc:
        run.run(request, state=state)
    assert exc.value.code == "connection"
    assert exc.value.timeout_seconds == 15.0
    assert "sensitive-transport-failure" not in str(exc.value)


@pytest.mark.parametrize("failure", ["cancelled", "timeout"])
def test_abort_during_payload_encoding_prevents_transport(monkeypatch, failure):
    from types import SimpleNamespace
    from photocoach import agent_runtime
    now = [0.0]
    monkeypatch.setattr(agent_runtime, "time", SimpleNamespace(monotonic=lambda: now[0]))
    _, state, request = _make_request()
    encode = api.build_tool_turn_payload

    def slow_encode(*args, **kwargs):
        result = encode(*args, **kwargs)
        now[0] += 5
        return result

    monkeypatch.setattr(api, "build_tool_turn_payload", slow_encode)
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    adapter = api.ApiCoach(cfg, "k", lambda *_: pytest.fail("expired payload must not be sent"))
    budget = SessionBudget(call_limit=3)
    run = AgentRuntime(adapter, session_budget=budget, run_budget=RunBudget(max_wall_seconds=4))
    with pytest.raises(api.ApiError) as exc:
        run.run(request, state=state, stale_check=lambda: failure == "cancelled" and now[0] > 0)
    assert exc.value.code == failure and not budget.in_flight
    if failure == "timeout":
        assert exc.value.timeout_seconds == 4
        assert replay_run_record(exc.value.trace_record)["nodes"].count("abort") == 1


@pytest.mark.parametrize("case", ["cancel", "stale", "observe"])
def test_unused_initial_ticket_settled_on_early_exit(case):
    from types import SimpleNamespace
    _, state, request = _make_request()
    cancel = threading.Event()
    if case == "cancel":
        cancel.set()

    def fail_prepare(*args, **kwargs):
        raise ValueError("playbook fixture unavailable")

    budget = SessionBudget(call_limit=3, reserve_usd="0.05")
    ticket = budget.reserve()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    adapter = api.ApiCoach(cfg, "k", lambda *_: pytest.fail("no transport before preparation"))
    run = AgentRuntime(adapter, session_budget=budget, playbook=SimpleNamespace(search=fail_prepare))
    with pytest.raises(ValueError if case == "observe" else api.ApiError):
        run.run(request, state=state, initial_ticket=ticket, cancel=cancel, stale_check=lambda: case == "stale")
    assert budget.is_settled(ticket) and not budget.in_flight
    assert budget.attempts == 1 and budget.allocated_usd == Decimal("0.05")


def test_agent_progress_preserves_transport_progress_contract():
    progress = AgentProgress(max_turns=3)
    progress.advance("waiting")
    progress.set_agent_step(2, 3, "inspect_region_100pct")
    assert isinstance(progress, api.TransportProgress)
    assert progress.snapshot()[0] == "waiting"
    assert progress.agent_snapshot() == (2, 3, "inspect_region_100pct")


def test_verified_trial_triggers_force_final_schema_on_next_turn():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    captured: list[dict] = []

    def transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        captured.append(doc)
        if len(captured) == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
            workflow=_sample_workflow(metric="mean_luminance", direction="increase"),
        ))

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4),
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert res.turns_used == 2
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply
    # Turn 2 forced strict schema and omitted tools because Turn 1 produced a verified clean trial
    turn2_doc = captured[1]
    assert "tools" not in turn2_doc
    assert turn2_doc["generationConfig"].get("responseMimeType") == "application/json"
    assert "responseJsonSchema" in turn2_doc["generationConfig"]


@pytest.mark.parametrize("error_code", ["unavailable", "timeout"])
def test_transient_mid_run_api_error_recovers_verified_best_trial(error_code):
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        raise api.ApiError(error_code)

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    budget = SessionBudget(call_limit=5)
    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, verify_before_finalize=False),
        session_budget=budget,
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply
    assert len(res.feedback.actions) == 1
    assert res.aborted_reason and budget.in_flight == 0 and budget.attempts == 2


def test_agent_progress_streams_live_spans_and_sanitized_tool_details():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    snapshots: list[tuple[int, int, str, str, int]] = []
    progress = AgentProgress(max_turns=3)
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        turn, max_t, label, detail, spans = progress.live_trace_snapshot()
        snapshots.append((turn, max_t, label, detail, len(spans)))
        if calls == 1:
            return 200, _tool_response("gemini", "inspect_region_100pct", {"x_norm": 0.48, "y_norm": 0.52, "size_px": 256})
        if calls == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
                    {"operation": "add", "parameter": "shadows", "value": 0.15},
                ],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[
                {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
                {"operation": "add", "parameter": "shadows", "value": 0.15},
            ],
            workflow=_sample_workflow(metric="mean_luminance", direction="increase"),
        ))

    def render_crop(x_norm, y_norm, size_px, apply_current_edits=True):
        turn, max_t, label, detail, spans = progress.live_trace_snapshot()
        snapshots.append((turn, max_t, label, detail, len(spans)))
        return np.full((64, 64, 3), 80, dtype=np.uint8), {"rect_px": [0, 0, 64, 64]}

    def render_trial(values):
        turn, max_t, label, detail, spans = progress.live_trace_snapshot()
        snapshots.append((turn, max_t, label, detail, len(spans)))
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3),
    )
    res = runtime.run(request, state=state, render_trial=render_trial, render_crop_100pct=render_crop, progress=progress)
    _, _, _, _, final_spans = progress.live_trace_snapshot()
    assert final_spans == res.spans
    # During crop inspection, active detail showed coordinates; during trial render, parameter names
    assert any(lbl == "inspect_region_100pct" and detail == "(0.48, 0.52)" for _, _, lbl, detail, _ in snapshots)
    assert any(lbl == "propose_and_preview_trial" and "exposure_ev" in detail for _, _, lbl, detail, _ in snapshots)
    # Recorded TraceSpan details carry sanitized metadata for UI timeline rendering
    crop_span = next(s for s in res.spans if s.name == "inspect_region_100pct")
    assert crop_span.detail["x_norm"] == 0.48 and crop_span.detail["y_norm"] == 0.52
    trial_span = next(s for s in res.spans if s.node == "trial_render")
    assert trial_span.detail["params"] == ["exposure_ev", "shadows"]
    reflect_span = next(s for s in res.spans if s.node == "reflect")
    assert reflect_span.detail["passed"] is True


def test_agent_runtime_precomputes_lighting_anchors_and_retries_turn2_rate_limit(monkeypatch):
    import photocoach.agent_runtime as rt_mod
    monkeypatch.setattr(rt_mod.time, "sleep", lambda *_: None)

    store = StateStore()
    state = store.activate(Path("C:/secret-dir/beach.ARW"), "secret-hash-beach")
    pixels = np.full((64, 96, 3), 135, dtype=np.uint8)
    pixels[20:42, 32:64] = 48
    request = build_request(state, state, store.events, pixels, pixels,
                            question="Add an overhead spotlight on the sea lion", source_size=(96, 64))
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    turn1_payloads: list[dict] = []
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        if calls == 1:
            turn1_payloads.append(doc)
            return 200, _tool_response("gemini", "build_lighting_rig", {
                "recipe": "spotlight",
                "light_direction": "overhead",
                "strength": "moderate",
            })
        if calls == 2:
            raise api.ApiError("rate_limit", http_status=429)
        return 200, _final_response("gemini", _final_json(
            actions=[{
                "operation": "create_mask",
                "kind": "radial",
                "name": "Overhead Key Light",
                "start": [0.25, 0.20],
                "end": [0.70, 0.65],
                "exposure_ev": 0.45,
                "warmth": 0.35,
                "highlights": 0.20,
                "shadows": 0.35,
                "inverted": False,
                "angle": 0.0,
                "feather": 0.80,
            }],
            workflow=_sample_workflow(metric="visual", direction="visual"),
        ))

    def render_trial(values):
        from photocoach.composition import Composition
        from photocoach.gradients import RenderGeometry
        return quantize_srgb(render_edit(
            np.full((64, 96, 3), 0.14, dtype=np.float32), values,
            geometry=RenderGeometry.full((96, 64), Composition(), (96, 64)),
        ))

    budget = SessionBudget(call_limit=5)
    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, verify_before_finalize=False),
        session_budget=budget,
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    # Observe pre-populated compact lighting anchors directly in Turn 1 prompt
    prompt_text = json.dumps(turn1_payloads[0])
    assert "precomputed_lighting_anchors" in prompt_text
    # Rate limit on Turn 2 retried once and completed Turn 2 final guidance cleanly
    assert calls == 3 and budget.attempts == 3 and budget.in_flight == 0
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply


def test_recommend_with_omitted_actions_recovers_verified_best_trial():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.5}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[],
            workflow=_sample_workflow(decision="recommend", metric="mean_luminance", direction="increase"),
        ))

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3),
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert res.turns_used == 2
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply is True
    assert len(res.feedback.actions) == 1
    assert res.feedback.actions[0].new_value == 0.5


@pytest.mark.parametrize("decision", ["stop", "inspect"])
def test_stop_or_inspect_after_trial_does_not_force_apply(decision):
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.5}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[],
            workflow=_sample_workflow(decision=decision, metric="visual", direction="visual"),
        ))

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3),
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert res.feedback.actions == ()
    assert res.feedback.agent_report is not None
    assert res.feedback.agent_report.status == "no_edit"
    assert res.feedback.agent_report.can_apply is False


@pytest.mark.parametrize("forbidden_first", [True, False])
def test_explicit_edit_limit_cannot_be_bypassed_by_tool_or_final(forbidden_first):
    from dataclasses import replace

    _, state, request = _make_request()
    request = replace(request, question="Lift shadows but do not change exposure.")
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    calls, renders = [], []

    def transport(config, key, body, cancel):
        first = not calls
        calls.append(json.loads(body))
        target = "exposure_ev" if first == forbidden_first else "shadows"
        proposal = dict(actions=[dict(operation="add", parameter=target, value=.35)],
                        workflow=_sample_workflow())
        if first:
            return 200, _tool_response("gemini", "propose_and_preview_trial", proposal)
        return 200, _final_response("gemini", _final_json(**proposal))

    def render(values):
        renders.append(values)
        return quantize_srgb(render_edit(np.full((64, 96, 3), .1, dtype=np.float32), values))

    runtime = AgentRuntime(api.ApiCoach(cfg, "test-key", transport=transport), build_default_tool_registry(),
                           run_budget=RunBudget(max_llm_turns=3))
    result = runtime.run(request, state=state, render_trial=render)
    assert len(calls) == 2 and len(renders) == 2
    assert all(v.exposure_ev == 0 for v in renders) and renders[-1].shadows == .35
    fb = result.feedback
    if forbidden_first:
        assert "No trial was rendered" in json.dumps(calls[1])
        assert fb.actions[0].parameter == "shadows" and fb.agent_report.can_apply
        assert not fb.action_notice
    else:
        assert not fb.actions and "exposure" in fb.action_notice.lower()
        assert not fb.agent_report.can_apply


def test_policy_blocked_final_actions_are_not_overridden_by_best_trial():
    store = StateStore()
    state = store.activate(Path("C:/secret-dir/private-raw.ARW"), "secret-hash-pref")
    pixels = np.full((64, 96, 3), 72, dtype=np.uint8)
    request = build_request(state, state, store.events, pixels, pixels, question="", source_size=(96, 64))
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        pref_wf = _sample_workflow(decision="recommend", metric="visual", direction="visual")
        pref_wf["findings"][0]["category"] = "preference"
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "saturation", "value": 0.1}],
            workflow=pref_wf,
        ))

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3),
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert res.feedback.actions == ()
    assert res.feedback.action_notice != ""
    assert res.feedback.agent_report is not None and res.feedback.agent_report.can_apply is False


def test_full_retouch_mode_allows_multipass_trial_refinement_without_early_exit():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    seen_docs: list[dict] = []

    def transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        seen_docs.append(doc)
        step_n = len(seen_docs)
        if step_n == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.6}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        if step_n == 2:
            # In full_retouch mode, tools must STILL remain enabled on Turn 2 after clean Trial #1!
            assert "tools" in doc and doc["tools"]
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.6},
                    {"operation": "set", "parameter": "contrast", "value": 0.25},
                ],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[
                {"operation": "set", "parameter": "exposure_ev", "value": 0.6},
                {"operation": "set", "parameter": "contrast", "value": 0.25},
            ],
            workflow=_sample_workflow(decision="recommend", metric="mean_luminance", direction="increase"),
        ))

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.12, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_trial_renders=4, retouch_mode="full_retouch"),
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert res.turns_used == 3
    assert res.trial_renders_used == 2
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply is True
    assert "Multi-Pass Full Retouch Workflow" in seen_docs[0]["systemInstruction"]["parts"][0]["text"]
    assert res.feedback.actions[0].changes == (("exposure_ev", 0.6), ("contrast", 0.25))


def test_default_3turn_runtime_rechecks_after_100pct_crop_unlocks_prior_blocked_trial():
    """Verify Turn-1 gate block + Turn-2 100% corner crop + Turn-3 finalize does not reuse stale blocked last_trial."""
    store = StateStore()
    state = store.activate(Path("C:/secret-dir/ca-3turn.ARW"), "secret-hash-ca3")
    h, w = 96, 144
    yy, xx = np.mgrid[:h, :w]
    pat = (0.08 + 0.65 * (0.5 + 0.45 * np.sin(0.25 * xx) * np.sin(0.25 * yy))).astype(np.float32)
    linear = np.stack([pat, pat * 0.94, pat * 1.05], axis=-1).astype(np.float32)
    px = quantize_srgb(render_edit(linear, state.values))
    request = build_request(state, state, store.events, px, px,
                            question="Fix lateral CA at corners.", source_size=(w, h))
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    calls = 0
    ca_actions = [
        {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 45},
        {"operation": "set", "parameter": "lens_corrections.ca_blue", "value": -35},
    ]

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": ca_actions,
                "workflow": _sample_workflow(metric="visual", direction="visual"),
            })
        if calls == 2:
            # Center crop first is NOT enough for corner CA; inspect actual corner here.
            return 200, _tool_response("gemini", "inspect_region_100pct", {"x_norm": 0.08, "y_norm": 0.10, "size_px": 128})
        return 200, _final_response("gemini", _final_json(
            actions=ca_actions,
            workflow=_sample_workflow(decision="recommend", metric="visual", direction="visual"),
        ))

    def render_trial(values):
        from photocoach.composition import Composition
        from photocoach.gradients import RenderGeometry
        g = RenderGeometry.full((w, h), values.composition, (w, h), values.lens_corrections.distortion)
        return quantize_srgb(render_edit(linear, values, geometry=g, source_linear=linear))

    def render_crop(x_norm, y_norm, size_px, apply_current_edits=True):
        return np.full((64, 64, 3), 85, dtype=np.uint8), {"rect_px": [0, 0, 64, 64]}

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3),
    )
    res = runtime.run(request, state=state, render_trial=render_trial, render_crop_100pct=render_crop)
    assert res.turns_used == 3
    assert res.feedback.agent_report is not None and res.feedback.agent_report.can_apply is True
    assert len(res.feedback.inspected_crops) == 1


@pytest.mark.parametrize("protocol", ["gemini", "responses", "chat_completions", "ollama"])
def test_multi_protocol_prose_retry_and_final_turn_output_limit_recovery(protocol):
    _, state, request = _make_request()
    endpoint = (
        "http://127.0.0.1:11435/api/chat" if protocol == "ollama"
        else api.GEMINI_ENDPOINT if protocol == "gemini"
        else "https://api.openai.com/v1/responses" if protocol == "responses"
        else "https://api.openai.com/v1/chat/completions"
    )
    model = (
        "qwen3.6:27b" if protocol == "ollama"
        else "gemini-3.5-flash" if protocol == "gemini"
        else "gpt-4o"
    )
    cfg = api.ApiConfig(endpoint, model, protocol)
    calls = 0
    seen_payloads: list[dict] = []

    def _prose_body():
        txt = "<think>Thinking about midtones.</think> Let me examine the frame."
        if protocol == "gemini":
            return json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": txt}]}}]}).encode()
        if protocol == "responses":
            return json.dumps({"status": "completed", "output": [
                {"type": "message", "status": "completed", "content": [{"type": "output_text", "text": txt}]}
            ]}).encode()
        if protocol == "ollama":
            return json.dumps({"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": txt}}).encode()
        return json.dumps({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": txt}}]}).encode()

    def _trunc_body():
        if protocol == "gemini":
            return json.dumps({"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"answer":"'}]}}]}).encode()
        if protocol == "responses":
            return json.dumps({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}).encode()
        if protocol == "ollama":
            return json.dumps({"done": True, "done_reason": "length", "message": {"role": "assistant", "content": '{"answer":"'}, "eval_count": 4096}).encode()
        return json.dumps({"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": '{"answer":"'}}]}).encode()

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        seen_payloads.append(json.loads(payload_bytes.decode("utf-8")))
        if calls == 1:
            return 200, _prose_body()
        if calls == 2:
            assert "strict JSON object" in json.dumps(seen_payloads[-1])
            return 200, _tool_response(protocol, "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, _trunc_body()

    budget = SessionBudget(call_limit=5)
    runtime = AgentRuntime(
        api.ApiCoach(cfg, "" if protocol == "ollama" else "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_trial_renders=2),
        session_budget=budget,
    )
    res = runtime.run(
        request, state=state,
        render_trial=lambda values: quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values)),
    )
    assert calls == 3 and budget.attempts == 3 and budget.in_flight == 0
    assert any(s.name == "turn_1_prose" and s.status == "blocked" for s in res.spans)
    assert any(s.node == "abort" and "output_limit" in s.name for s in res.spans)
    assert res.aborted_reason != ""
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply is True
    assert len(res.feedback.actions) == 1
    assert replay_run_record(res.to_record(request))["valid"] is True


def test_runtime_max_tool_calls_budget_blocks_excess_and_forces_final():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    trial_renders = {"n": 0}
    seen_docs: list[dict] = []

    def transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        seen_docs.append(doc)
        if len(seen_docs) == 1:
            return 200, json.dumps({
                "candidates": [{"finishReason": "STOP", "content": {"parts": [
                    {"functionCall": {"id": "c1", "name": "analyze_color_zones", "args": {"region": "whole"}}, "thoughtSignature": "s1"},
                    {"functionCall": {"id": "c2", "name": "inspect_region_100pct", "args": {"x_norm": 0.5, "y_norm": 0.5}}, "thoughtSignature": "s2"},
                    {"functionCall": {"id": "c3", "name": "propose_and_preview_trial", "args": {
                        "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                        "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
                    }}, "thoughtSignature": "s3"},
                ]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 40},
            }).encode()
        assert "tools" not in doc  # max_tool_calls reached -> force_final=True on Turn 2
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
            workflow=_sample_workflow(metric="mean_luminance", direction="increase"),
        ))

    def render_trial(values):
        trial_renders["n"] += 1
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4, max_tool_calls=2, max_trial_renders=2),
    )
    res = runtime.run(
        request, state=state, render_trial=render_trial,
        render_crop_100pct=lambda *a, **k: (np.full((64, 64, 3), 90, np.uint8), {"rect_px": [0, 0, 64, 64]}),
    )
    assert res.tool_calls_used == 2 and res.trial_renders_used == 0
    assert trial_renders["n"] == 2  # Only final verification render ran; blocked 3rd tool call did not render!
    fr_list = [p["functionResponse"] for p in seen_docs[1]["contents"][2]["parts"] if "functionResponse" in p]
    assert len(fr_list) == 3 and "budget" in fr_list[2]["response"]["error"].lower()
    assert res.feedback.agent_report and res.feedback.agent_report.can_apply is True


def test_ollama_per_turn_compaction_telemetry_and_replay_backcompat():
    from photocoach.agent_memory import compact_conversation
    from photocoach.telemetry import summarize_trace_diagnostics

    store = StateStore()
    state = store.activate(Path("C:/Users/Private/7C209000.ARW"), "hash-" + ("b" * 60))
    px = np.full((64, 96, 3), 72, dtype=np.uint8)
    req = build_request(state, state, store.events, px, px, question="Lift midtones cleanly.", source_size=(96, 64))
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
    calls = {"n": 0}

    def transport(c, key, payload_bytes, cancel):
        calls["n"] += 1
        n = calls["n"]
        if n == 1:
            return 200, json.dumps({
                "done": True, "done_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "",
                    "thinking": "PRIVATE_THOUGHT_DO_NOT_LOG",
                    "tool_calls": [{"id": "c1", "function": {
                        "name": "propose_and_preview_trial",
                        "arguments": {"actions": [{"operation": "set", "parameter": "spots", "value": 0}], "workflow": _sample_workflow()},
                    }}],
                },
                "prompt_eval_count": 210, "eval_count": 35,
                "total_duration": 160_000_000, "load_duration": 20_000_000,
                "prompt_eval_duration": 40_000_000, "eval_duration": 100_000_000,
            }).encode()
        if n == 2:
            return 200, json.dumps({
                "done": True, "done_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "",
                    "thinking": "Inspecting center crop.",
                    "tool_calls": [{"id": "c2", "function": {
                        "name": "inspect_region_100pct",
                        "arguments": {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128},
                    }}],
                },
                "prompt_eval_count": 240, "eval_count": 28,
                "total_duration": 130_000_000, "load_duration": 0,
                "prompt_eval_duration": 30_000_000, "eval_duration": 90_000_000,
            }).encode()
        if n == 3:
            return 200, json.dumps({
                "done": True, "done_reason": "tool_calls",
                "message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "c3", "function": {
                        "name": "propose_and_preview_trial",
                        "arguments": {"actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}], "workflow": _sample_workflow()},
                    }}],
                },
                "prompt_eval_count": 260, "eval_count": 42,
                "total_duration": 150_000_000, "load_duration": 0,
                "prompt_eval_duration": 35_000_000, "eval_duration": 110_000_000,
            }).encode()
        return 200, json.dumps({
            "done": True, "done_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps(_final_json(
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                workflow=_sample_workflow(),
            ))},
            "prompt_eval_count": 300, "eval_count": 75,
            "total_duration": 200_000_000, "load_duration": 0,
            "prompt_eval_duration": 50_000_000, "eval_duration": 145_000_000,
        }).encode()

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_trial_renders=4),
        compactor=compact_conversation,
    )
    res = runtime.run(
        req, state=state,
        render_trial=lambda values: quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values)),
        render_crop_100pct=lambda x, y, s, apply_current_edits=True: (np.full((64, 64, 3), 90, np.uint8), {"rect_px": [0, 0, 64, 64]}),
    )
    rec = res.to_record(req)
    raw = json.dumps(rec)
    assert "PRIVATE_THOUGHT_DO_NOT_LOG" not in raw
    assert "7C209000.ARW" not in raw and ("b" * 32) not in raw
    assert rec["protocol"] == "ollama" and rec["model"] == "qwen3.6:27b"
    per_turn = rec["diagnostics"]["per_turn"]
    assert len(per_turn) == 4
    assert per_turn[0]["tool_calls"][0]["ok"] is False and per_turn[0]["tool_calls"][0]["error"] == "invalid_proposal"
    assert per_turn[0]["ollama"]["think_disabled"] is False
    assert per_turn[0]["ollama"]["thinking_present"] is True and per_turn[0]["ollama"]["thinking_chars"] == len("PRIVATE_THOUGHT_DO_NOT_LOG")
    assert per_turn[0]["ollama"]["load_duration_ms"] == 20.0 and per_turn[0]["ollama"]["eval_tok_per_sec"] == 350.0
    assert per_turn[3]["compaction"]["applied"] is True and per_turn[3]["compaction"]["images_evicted"] == 1
    assert per_turn[3]["ollama"]["think_disabled"] is True

    ol_sum = rec["diagnostics"]["ollama_summary"]
    comp_sum = rec["diagnostics"]["compaction_summary"]
    assert ol_sum["max_num_ctx"] >= 16384 and ol_sum["blocked_tool_calls"] == 1
    assert ol_sum["thinking_turns"] == 2 and ol_sum["total_load_ms"] == 20.0
    assert ol_sum["total_eval_ms"] == 445.0
    assert comp_sum["turns_compacted"] == 1 and comp_sum["total_tokens_saved"] > 200

    replayed = replay_run_record(rec)
    assert replayed["valid"] and replayed["ollama_summary"] == ol_sum and replayed["compaction_summary"] == comp_sum
    diag_sum = summarize_trace_diagnostics(rec)
    assert diag_sum["per_turn_count"] == 4 and diag_sum["ollama"]["blocked_tool_calls"] == 1

    # Legacy schema_version == 1 trace records without "diagnostics" still replay cleanly
    legacy = {k: v for k, v in rec.items() if k not in ("diagnostics", "protocol", "model")}
    legacy_replayed = replay_run_record(legacy)
    assert legacy_replayed["valid"] is True and legacy_replayed["compaction_summary"] is None

    # Corrupted diagnostics in replay_run_record fails loudly
    bad = dict(rec, diagnostics={"per_turn": [{"turn": 0}]})
    with pytest.raises(ValueError, match="diagnostics"):
        replay_run_record(bad)


def test_ollama_trial_retries_identify_invalid_fields_and_render_only_the_corrected_edit():
    from photocoach.coach_view import format_agent_step_line
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    store, state, request = _make_request()
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
    noise_and_hue = [
        {"operation": "set", "parameter": "detail.luminance_nr", "value": 12},
        {"operation": "set", "parameter": "detail.chroma_nr", "value": 20},
        {"operation": "set", "parameter": "color_grading.highlights.hue", "value": 45},
    ]
    saturation = {"operation": "set", "parameter": "color_grading.highlights.saturation", "value": 0.18}
    workflow = _sample_workflow(metric="visual", direction="visual")
    scripted_calls = iter((
        ("inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.6, "size_px": 128}),
        ("propose_and_preview_trial", {"actions": [*noise_and_hue, {**saturation, "value": 18}], "workflow": workflow}),
        ("propose_and_preview_trial", {"actions": [*noise_and_hue, {**saturation, "value": "0.18"}], "workflow": workflow}),
        ("propose_and_preview_trial", {"actions": [noise_and_hue[2], saturation], "workflow": workflow}),
    ))
    payloads = []

    def transport(config, key, payload, cancel):
        payloads.append(json.loads(payload))
        call = next(scripted_calls, None)
        if call is not None:
            return 200, _tool_response("ollama", *call)
        return 200, _final_response("ollama", _final_json([noise_and_hue[2], saturation], workflow))

    renders = []

    def render(values):
        renders.append((len(payloads), values.color_grading.highlights.saturation))
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.1, np.float32), values))

    result = AgentRuntime(
        api.ApiCoach(cfg, "", transport=transport), build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5),
    ).run(request, state=state, render_trial=render, render_crop_100pct=lambda *a, **kw: (
        np.full((64, 64, 3), 90, np.uint8), {"rect_px": [0, 0, 64, 64]},
    ))
    first_error = json.loads(payloads[2]["messages"][-1]["content"])
    second_error = json.loads(payloads[3]["messages"][-1]["content"])
    assert first_error["validation_field"] == second_error["validation_field"] == "actions[3].value"
    assert first_error["validation_reason"] == "out_of_range" and "[0, 1]" in first_error["error"]
    assert second_error["validation_reason"] == "expected_number" and "finite number" in second_error["error"]
    assert "Fix the reported validation error" in first_error["retry_guidance"]
    assert "fewest actions" in second_error["retry_guidance"]
    assert result.trial_renders_used == 1
    assert [value for turn, value in renders if turn <= 4] == [0.0, 0.18]
    assert store.current.revision == state.revision and store.current.values == state.values
    blocked = [span for span in result.spans if span.node == "trial_render" and span.status == "blocked"]
    assert "Trial rejected before rendering" in format_agent_step_line(blocked[0])
    assert "试调参数未通过校验" in format_agent_step_line(blocked[1], zh=True)
    diagnostics = summarize_trace_diagnostics(result.to_record(request))
    assert "actions[3].value expected_number" in format_run_diagnostics_text([diagnostics])
    assert "finite number" not in json.dumps(result.to_record(request))

def test_ollama_output_limit_abort_telemetry_records_aborted_turn():
    _, state, request = _make_request()
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 4096)
    calls = {"n": 0}

    def transport(c, key, payload_bytes, cancel):
        calls["n"] += 1
        if calls["n"] == 1:
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}],
                "workflow": _sample_workflow(metric="mean_luminance", direction="increase"),
            })
        return 200, json.dumps({
            "done": True, "done_reason": "length",
            "message": {"role": "assistant", "content": '{"answer":"cut'},
            "eval_count": 4096,
        }).encode()

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_trial_renders=2),
    )
    res = runtime.run(
        request, state=state,
        render_trial=lambda values: quantize_srgb(render_edit(np.full((64, 96, 3), 0.10, dtype=np.float32), values)),
    )
    rec = res.to_record(request)
    assert rec["diagnostics"]["per_turn"][-1]["status"] == "aborted"
    assert rec["diagnostics"]["ollama_summary"]["aborted_turns"] == 1
    assert replay_run_record(rec)["valid"] is True


def test_cloud_protocols_omit_ollama_diagnostics_from_records():
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")

    def transport(c, key, payload_bytes, cancel):
        return 200, _final_response("gemini", _final_json(actions=[], workflow=_sample_workflow(decision="stop", metric="visual", direction="visual")))

    res = AgentRuntime(api.ApiCoach(cfg, "k", transport=transport), build_default_tool_registry()).run(request, state=state)
    rec = res.to_record(request)
    assert rec["protocol"] == "gemini"
    assert rec["diagnostics"]["ollama_summary"] is None
    assert "ollama" not in rec["diagnostics"]["per_turn"][0]


def test_runtime_auto_backtracks_when_final_trial_regresses_and_records_comparison():
    import json
    import numpy as np
    from photocoach.agent_runtime import RunBudget

    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    wf = _sample_workflow(decision="recommend", metric="mean_luminance", direction="increase")
    good_acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}]
    bad_acts = [{"operation": "add", "parameter": "exposure_ev", "value": -0.60}]
    turn = 0
    seen_reflexions = []

    def render_trial(vals):
        delta = int(round(vals.exposure_ev * 90.0))
        return np.clip(request.before_preview.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    def transport(c, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        seen_reflexions.append(payload_bytes.decode("utf-8"))
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": good_acts, "workflow": wf})
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": bad_acts, "workflow": wf})
        return 200, _final_response("gemini", _final_json(actions=bad_acts, workflow=wf))

    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4, max_tool_calls=8, max_trial_renders=3, retouch_mode="full_retouch"),
    ).run(request, state=state, render_trial=render_trial)
    fb = res.feedback
    assert fb.actions and fb.actions[0].changes == (("exposure_ev", 0.45),)
    assert fb.agent_report is not None and fb.agent_report.can_apply is True
    assert len(fb.trial_candidates) == 2
    assert fb.trial_candidates[0].score.total > fb.trial_candidates[1].score.total
    assert res.backtracked_trial is not None
    assert res.backtracked_trial["to_trial_index"] == 1
    assert any(s.node == "reflect" and s.name == "backtrack_to_best" for s in res.spans)
    assert any("Trial #2 vs #1" in body for body in seen_reflexions[2:])
    rec = res.to_record(request)
    replayed = replay_run_record(rec)
    assert replayed["valid"] is True
    assert len(replayed["trial_ledger"]) == 2
    assert replayed["backtracked_trial"]["to_trial_index"] == 1
    assert json.loads(json.dumps(rec))["diagnostics"]["backtracked_trial"]["to_trial_index"] == 1


def test_runtime_anti_halo_mask_backtracks_without_duplicate_new_mask_trial():
    from pathlib import Path
    import numpy as np
    from photocoach.state import StateStore

    h, w = 80, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist2 = ((xx - 60.0) / 14.0) ** 2 + ((yy - 40.0) / 14.0) ** 2
    silhouette = np.where(dist2 <= 1.0, 0.04, 0.72).astype(np.float32)
    linear = np.stack([silhouette, silhouette * 0.98, silhouette * 0.96], axis=-1).astype(np.float32)
    store = StateStore()
    store.activate(Path("silhouette.arw"), "a" * 64)
    store.apply_changes([("goal", "Lift the dark silhouette only without bright halo around it")], primary_parameter="goal")
    state = store.current
    before_px = np.clip((linear ** (1 / 2.2)) * 255.0, 0.0, 255.0).astype(np.uint8)
    req = build_request(
        state,
        state,
        store.events,
        before_px,
        before_px,
        question="Lift silhouette safely",
        source_size=(w, h),
    )

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    wf = _sample_workflow(decision="recommend", metric="mean_luminance", direction="increase")
    good_mask = [{
        "operation": "create_mask",
        "kind": "radial",
        "name": "Silhouette",
        "start": [0.36, 0.28],
        "end": [0.64, 0.72],
        "exposure_ev": 0.95,
        "warmth": 0.0,
        "highlights": 0.0,
        "shadows": 0.35,
        "inverted": False,
        "angle": 0.0,
        "feather": 0.55,
        "luma_min": 0.0,
        "luma_max": 0.25,
        "luma_feather": 0.12,
        "edge_aware": False,
    }]
    halo_mask = [{
        "operation": "create_mask",
        "kind": "radial",
        "name": "Silhouette Wide",
        "start": [0.22, 0.16],
        "end": [0.78, 0.84],
        "exposure_ev": 1.15,
        "warmth": 0.0,
        "highlights": 0.0,
        "shadows": 0.45,
        "inverted": False,
        "angle": 0.0,
        "feather": 0.85,
        "luma_min": 0.0,
        "luma_max": 1.0,
        "luma_feather": 0.15,
        "edge_aware": False,
    }]
    turn = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": good_mask, "workflow": wf})
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": halo_mask, "workflow": wf})
        return 200, _final_response("gemini", _final_json(actions=halo_mask, workflow=wf))

    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
    ).run(
        req,
        state=state,
        render_trial=lambda vals: (
            before_px
            if not vals.local_gradients
            else np.clip(
                before_px.astype(np.float32)
                + 42.0 * (silhouette[..., None] < 0.2)
                + 32.0 * ((vals.local_gradients[0].luma_max > 0.5) & (silhouette[..., None] > 0.5)),
                0,
                255,
            ).astype(np.uint8)
        ),
    )
    fb = res.feedback
    assert len(fb.trial_candidates) == 2
    assert res.backtracked_trial is not None and res.backtracked_trial["to_trial_index"] == 1
    assert fb.actions[0].new_value and fb.actions[0].new_value[0].luma_max <= 0.3


def test_runtime_three_trial_output_limit_fallback_keeps_all_candidates_and_unlocks_budget():
    import numpy as np
    from photocoach.agent_runtime import RunBudget
    from photocoach.budget import SessionBudget

    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    wf = _sample_workflow(decision="recommend", metric="mean_luminance", direction="increase")
    t1 = [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}]
    t2 = [{"operation": "add", "parameter": "exposure_ev", "value": -0.50}]
    t3 = [{"operation": "add", "parameter": "exposure_ev", "value": 2.20}]
    budget = SessionBudget()
    turn = 0

    def render_trial(vals):
        delta = int(round(vals.exposure_ev * 90.0))
        return np.clip(request.before_preview.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    def transport(c, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": t1, "workflow": wf})
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": t2, "workflow": wf})
        if turn == 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": t3, "workflow": wf})
        return 429, b'{"error": {"message": "output token limit"}}'

    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=8, max_trial_renders=3, retouch_mode="full_retouch"),
        session_budget=budget,
    ).run(request, state=state, render_trial=render_trial)
    fb = res.feedback
    assert len(fb.trial_candidates) == 3
    assert fb.action_notice == ""
    assert fb.agent_report is not None and fb.agent_report.can_apply is True
    notice_en = " ".join(en for en, _ in fb.agent_report.notices)
    assert "Trial #1" in notice_en and res.aborted_reason and res.aborted_reason in notice_en
    assert fb.trial_candidates[0].report.notices == fb.agent_report.notices
    assert budget.in_flight == 0


def test_runtime_tie_advances_in_full_retouch_and_respects_stop_and_policy_guards():
    import numpy as np
    from photocoach.agent_runtime import RunBudget

    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    wf = _sample_workflow(decision="recommend", metric="mean_luminance", direction="increase")
    pass1 = [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}]
    pass2 = [{"operation": "add", "parameter": "exposure_ev", "value": 0.42}, {"operation": "set", "parameter": "contrast", "value": 0.15}]
    turn = 0

    def render_trial(vals):
        delta = int(round(vals.exposure_ev * 90.0))
        return np.clip(request.before_preview.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    def tie_transport(c, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": pass1, "workflow": wf})
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": pass2, "workflow": wf})
        return 200, _final_response("gemini", _final_json(actions=pass2, workflow=wf))

    res_tie = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=tie_transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4, max_tool_calls=8, max_trial_renders=3, retouch_mode="full_retouch"),
    ).run(request, state=state, render_trial=render_trial)
    assert res_tie.backtracked_trial is None
    assert res_tie.feedback.actions[0].changes == (("exposure_ev", 0.42), ("contrast", 0.15))

    stop_wf = _sample_workflow(decision="stop", metric="visual", direction="visual")
    stop_turn = 0

    def stop_transport(c, key, payload_bytes, cancel):
        nonlocal stop_turn
        stop_turn += 1
        if stop_turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": pass1, "workflow": wf})
        return 200, _final_response("gemini", _final_json(actions=[], workflow=stop_wf))

    res_stop = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=stop_transport),
        build_default_tool_registry(),
    ).run(request, state=state, render_trial=render_trial)
    assert res_stop.backtracked_trial is None
    assert res_stop.feedback.actions == ()
    assert res_stop.feedback.trial_candidates == ()


def test_runtime_new_mask_within_margin_preserves_candidate_id_and_skips_self_referential_notice():
    from pathlib import Path
    import numpy as np
    from photocoach.agent_runtime import RunBudget
    from photocoach.state import StateStore

    h, w = 64, 96
    linear = np.full((h, w, 3), 0.14, dtype=np.float32)
    before_px = np.clip((linear ** (1 / 2.2)) * 255.0, 0.0, 255.0).astype(np.uint8)
    store = StateStore()
    store.activate(Path("m.arw"), "a" * 64)
    state = store.current
    req = build_request(state, state, store.events, before_px, before_px, question="Balance midtones", source_size=(w, h))
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    wf = _sample_workflow(decision="recommend", metric="mean_luminance", direction="increase")

    m1 = {
        "operation": "create_mask",
        "kind": "radial",
        "name": "Subject A",
        "start": [0.25, 0.25],
        "end": [0.75, 0.75],
        "exposure_ev": 0.45,
        "warmth": 0.0,
        "highlights": 0.0,
        "shadows": 0.15,
        "inverted": False,
        "angle": 0.0,
        "feather": 0.6,
        "luma_min": 0.0,
        "luma_max": 1.0,
        "luma_feather": 0.15,
        "edge_aware": False,
    }
    m2 = {
        "operation": "create_mask",
        "kind": "radial",
        "name": "Subject B",
        "start": [0.24, 0.24],
        "end": [0.76, 0.76],
        "exposure_ev": 0.50,
        "warmth": 0.0,
        "highlights": 0.0,
        "shadows": 0.15,
        "inverted": False,
        "angle": 0.0,
        "feather": 0.6,
        "luma_min": 0.0,
        "luma_max": 1.0,
        "luma_feather": 0.15,
        "edge_aware": False,
    }
    turn = 0

    def render_masks(vals):
        delta = int(round(vals.exposure_ev * 70.0)) + (28 if vals.local_gradients else 0)
        if delta == 0:
            return before_px
        return np.clip(before_px.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    def transport(c, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": [m1], "workflow": wf})
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": [m2], "workflow": wf})
        return 200, _final_response("gemini", _final_json(actions=[m2], workflow=wf))

    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4, max_tool_calls=8, max_trial_renders=3, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=render_masks)
    fb = res.feedback
    assert res.backtracked_trial is None
    assert len(fb.trial_candidates) == 2
    assert fb.actions == fb.trial_candidates[1].actions

    # Un-previewed final proposal blocked by detail gate with only Trial #1 in ledger must not say "Trial #1 to Trial #1".
    turn2 = 0

    def blocked_transport(c, key, payload_bytes, cancel):
        nonlocal turn2
        turn2 += 1
        if turn2 == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}], "workflow": wf})
        return 200, _final_response("gemini", _final_json(actions=[{"operation": "set", "parameter": "detail.sharpening", "value": 40.0}], workflow=wf))

    res2 = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=blocked_transport),
        build_default_tool_registry(),
    ).run(req, state=state, render_trial=render_masks)
    assert res2.backtracked_trial is not None
    assert res2.backtracked_trial["from_trial_index"] is None
    notice_text = " ".join(en for en, _ in res2.feedback.agent_report.notices)
    assert "from Trial #1" not in notice_text


def test_agent_runtime_with_selected_region_records_roi_span_and_replay_cleanliness():
    from dataclasses import replace

    store, state, req = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    before_px = np.full((80, 100, 3), [60, 68, 86], dtype=np.uint8)
    before_px[28:68, 34:66] = [14, 14, 16]
    roi_box = (0.34, 0.35, 0.66, 0.85)
    req_roi = replace(
        req,
        question="How should I recover shadow detail in this silhouette?",
        before_preview=before_px,
        current_preview=before_px.copy(),
        roi=roi_box,
    )

    turn_requests: list[dict] = []

    def transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        turn_requests.append(doc)
        if len(turn_requests) == 1:
            return 200, _tool_response("gemini", "inspect_region_diagnostics", {"include_overlay": True})
        return 200, _final_response("gemini", _final_json(actions=[]))

    res = AgentRuntime(
        api.ApiCoach(cfg, "fake-key", transport=transport),
        build_default_tool_registry(),
    ).run(req_roi, state=state)

    assert res.aborted_reason == ""
    assert res.turns_used == 2
    assert res.tool_calls_used == 1
    obs = next(s for s in res.spans if s.node == "observe")
    assert obs.detail["has_selected_region"] is True
    assert obs.detail["selected_region_box"] == [0.34, 0.35, 0.66, 0.85]
    roi_span = next(s for s in res.spans if s.node == "tool_call" and s.name == "inspect_region_diagnostics")
    assert roi_span.status == "ok"
    req2_blob = json.dumps(turn_requests[1])
    assert "halo_risk" in req2_blob
    assert res.forbidden_literals

    record = res.to_record(req_roi)
    replayed = replay_run_record(record)
    assert replayed["valid"] is True
    blob = json.dumps(record)
    assert "fake-key" not in blob
    for forbidden in res.forbidden_literals:
        assert forbidden not in blob
        assert forbidden not in req2_blob


_BEFORE_ONLY_DIAG_KEYS = frozenset({
    "before_delta",
    "before_mean_a",
    "before_mean_b",
    "before_chroma",
    "delta_a",
    "delta_b",
    "shift_ab",
})


def _collect_before_diag_keys(obj, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if k in _BEFORE_ONLY_DIAG_KEYS or str(k).startswith("before_"):
                hits.append(path)
            hits.extend(_collect_before_diag_keys(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_collect_before_diag_keys(item, f"{prefix}[{idx}]"))
    return hits


def _extract_turn_payload_for_tool(protocol: str, doc: dict, tool_name: str) -> tuple[dict, int]:
    if protocol == "gemini":
        for content in doc.get("contents", ()):
            for part in content.get("parts", ()):
                fr = part.get("functionResponse")
                if fr and fr.get("name") == tool_name:
                    return fr["response"], len(fr.get("parts") or ())
    elif protocol == "responses":
        items = doc.get("input", ())
        for idx, item in enumerate(items):
            if item.get("type") == "function_call_output":
                img_count = 0
                if idx + 1 < len(items) and items[idx + 1].get("role") == "user":
                    img_count = sum(p.get("type") == "input_image" for p in items[idx + 1].get("content", ()))
                return json.loads(item["output"]), img_count
    elif protocol == "ollama":
        msgs = doc.get("messages", ())
        for idx, msg in enumerate(msgs):
            if msg.get("role") == "tool" and msg.get("tool_name") == tool_name:
                img_count = 0
                if idx + 1 < len(msgs) and msgs[idx + 1].get("role") == "user":
                    img_count = len(msgs[idx + 1].get("images") or ())
                return json.loads(msg["content"]), img_count
    else:
        msgs = doc.get("messages", ())
        for idx, msg in enumerate(msgs):
            if msg.get("role") == "tool":
                img_count = 0
                if idx + 1 < len(msgs) and msgs[idx + 1].get("role") == "user":
                    img_count = sum(p.get("type") == "image_url" for p in msgs[idx + 1].get("content", ()))
                return json.loads(msg["content"]), img_count
    raise AssertionError(f"Missing {tool_name} response in {protocol} turn-2 request.")


def _extract_turn1_context_and_images(protocol: str, doc: dict) -> tuple[dict, int]:
    if protocol == "gemini":
        parts = doc["contents"][0]["parts"]
        return json.loads(parts[0]["text"]), sum("inlineData" in p for p in parts)
    if protocol == "responses":
        content = doc["input"][0]["content"]
        return json.loads(content[0]["text"]), sum(p.get("type") == "input_image" for p in content)
    if protocol == "ollama":
        user_msg = doc["messages"][1]
        text = user_msg["content"].split("\nImages in order:", 1)[0]
        return json.loads(text), len(user_msg.get("images") or ())
    content = doc["messages"][1]["content"]
    return json.loads(content[0]["text"]), sum(p.get("type") == "image_url" for p in content)


@pytest.mark.parametrize("protocol", ["gemini", "responses", "chat_completions", "ollama"])
def test_current_only_region_diagnostics_withholds_before_pixels_across_protocols(monkeypatch, protocol):
    import photocoach.agent_tools as agent_tools_mod
    from photocoach.coach import build_request

    store = StateStore()
    before_state = store.activate(Path("C:/secret-dir/private-raw.ARW"), "secret-hash-1234")
    store.set_exposure(0.5)
    curr_state = store.current

    h, w = 80, 100
    before_a = np.full((h, w, 3), [40, 50, 75], dtype=np.uint8)
    before_a[20:60, 25:75] = [120, 122, 124]
    before_b = np.full((h, w, 3), [220, 175, 130], dtype=np.uint8)
    before_b[20:60, 25:75] = [255, 210, 165]
    current = np.full((h, w, 3), [135, 130, 122], dtype=np.uint8)
    current[20:60, 25:75] = [190, 150, 118]
    roi = (0.25, 0.25, 0.75, 0.75)

    endpoint = (
        "http://127.0.0.1:11435/api/chat" if protocol == "ollama"
        else api.GEMINI_ENDPOINT if protocol == "gemini"
        else "https://api.openai.com/v1/responses" if protocol == "responses"
        else "https://api.openai.com/v1/chat/completions"
    )
    model = (
        "qwen3.6:27b" if protocol == "ollama"
        else "gemini-3.5-flash" if protocol == "gemini"
        else "gpt-5.4"
    )
    cfg = api.ApiConfig(endpoint, model, protocol)
    api_key = "" if protocol == "ollama" else "k"

    spy_calls: list[dict] = []
    orig_analyze = agent_tools_mod.analyze_region_diagnostics

    def spy_analyze(*args, **kwargs):
        spy_calls.append({
            "before_pixels": kwargs.get("before_pixels"),
            "before_color_grading": kwargs.get("before_color_grading"),
            "before_raw_options": kwargs.get("before_raw_options"),
        })
        return orig_analyze(*args, **kwargs)

    monkeypatch.setattr(agent_tools_mod, "analyze_region_diagnostics", spy_analyze)

    def _run_two(include_before: bool, tool_args: dict):
        turn1_docs, turn2_wire, tool_payloads, img_counts = [], [], [], []
        for before_px in (before_a, before_b):
            orig_before = before_px.copy()
            req = build_request(
                curr_state, before_state, store.events, before_px, current,
                question="Inspect this region.", source_size=(w, h), roi=roi,
            )
            orig_params = json.dumps(req.parameters, sort_keys=True)
            captured: list[dict] = []
            captured_bytes: list[bytes] = []

            def transport(c, key, payload_bytes, cancel):
                raw_bytes = bytes(payload_bytes)
                captured_bytes.append(raw_bytes)
                doc = json.loads(raw_bytes.decode("utf-8"))
                captured.append(doc)
                if len(captured) == 1:
                    return 200, _tool_response(protocol, "inspect_region_diagnostics", tool_args)
                return 200, _final_response(protocol, _final_json(actions=[]))

            spy_calls.clear()
            res = AgentRuntime(
                api.ApiCoach(cfg, api_key, transport=transport),
                build_default_tool_registry(),
            ).run(req, state=curr_state, include_before=include_before)
            assert res.aborted_reason == ""
            assert np.array_equal(req.before_preview, orig_before)
            assert json.dumps(req.parameters, sort_keys=True) == orig_params
            assert len(spy_calls) == 1
            if include_before:
                assert spy_calls[0]["before_pixels"] is not None
                assert np.array_equal(spy_calls[0]["before_pixels"], orig_before)
            else:
                assert spy_calls[0]["before_pixels"] is None
                assert spy_calls[0]["before_color_grading"] is None
                assert spy_calls[0]["before_raw_options"] is None

            turn1_docs.append(captured[0])
            turn2_wire.append(captured_bytes[1])
            tp, ic = _extract_turn_payload_for_tool(protocol, captured[1], "inspect_region_diagnostics")
            tool_payloads.append(tp)
            img_counts.append(ic)
        return turn1_docs, turn2_wire, tool_payloads, img_counts

    # Current-only (include_before=False): zero before pixels, measurements, or variation across aligned before frames.
    t1_docs, t2_wire, payloads, img_counts = _run_two(False, {"include_overlay": True})
    t1_ctx, t1_imgs = _extract_turn1_context_and_images(protocol, t1_docs[0])
    assert t1_imgs == 1
    assert t1_ctx["included_previews"] == ["current"]
    assert "before_parameters" in t1_ctx
    assert "before" not in t1_ctx["application_evidence"]
    assert "before_color_balance" not in t1_ctx["application_evidence"]
    assert "before_histogram_clipping" not in t1_ctx["application_evidence"]
    assert "geometry_aligned" not in t1_ctx["application_evidence"]
    assert t2_wire[0] == t2_wire[1]
    assert payloads[0] == payloads[1]
    assert img_counts == [1, 1]
    assert _collect_before_diag_keys(payloads[0]) == []
    assert _collect_before_diag_keys(payloads[1]) == []
    assert payloads[0]["source"] == "user_canvas_roi"
    for keep in ("luminance_linear", "luminance_perceptual", "channel_clipping", "edge_contrast", "backdrop_ring", "halo_risk", "color_balance", "mask_anchors"):
        assert keep in payloads[0]

    # Opt-in comparison (include_before=True): retains before_delta, nested shifts, and reflects before-pixel changes.
    t1_docs_b, t2_wire_b, payloads_b, img_counts_b = _run_two(True, {"include_overlay": True})
    _, t1_imgs_b = _extract_turn1_context_and_images(protocol, t1_docs_b[0])
    assert t1_imgs_b == 2
    assert t2_wire_b[0] != t2_wire_b[1]
    assert payloads_b[0] != payloads_b[1]
    assert img_counts_b == [1, 1]
    assert "before_delta" in payloads_b[0]
    assert "shift_ab" in payloads_b[0]["color_balance"]["zones"]["midtones"]


def test_current_only_explicit_box_unaligned_safeguard_and_default_context():
    from photocoach.agent_tools import ToolContext
    from photocoach.coach import build_request
    from photocoach.state import EditValues

    store = StateStore()
    before_state = store.activate(Path("C:/secret-dir/private-raw.ARW"), "secret-hash-1234")
    before_px = np.full((80, 100, 3), 60, dtype=np.uint8)
    curr_px = np.full((80, 100, 3), 130, dtype=np.uint8)
    req_aligned = build_request(before_state, before_state, store.events, before_px, curr_px, source_size=(100, 80))

    # Default ToolContext keeps include_before=True for MCP and direct callers.
    assert ToolContext(state=before_state, request=req_aligned).include_before is True

    # Explicit box with include_before=False omits before data and retains source/current metrics.
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    captured: list[dict] = []

    def transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        captured.append(doc)
        if len(captured) == 1:
            return 200, _tool_response("gemini", "inspect_region_diagnostics", {"box": [0.2, 0.2, 0.8, 0.8]})
        return 200, _final_response("gemini", _final_json(actions=[]))

    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
    ).run(req_aligned, state=before_state, include_before=False)
    assert res.aborted_reason == ""
    payload, _ = _extract_turn_payload_for_tool("gemini", captured[1], "inspect_region_diagnostics")
    assert payload["source"] == "explicit_box"
    assert _collect_before_diag_keys(payload) == []

    # Unaligned crop with include_before=True still suppresses before_delta.
    from photocoach.composition import Composition
    store.set_parameter("composition", Composition(crop=(0.1, 0.1, 0.9, 0.9)))
    cropped_state = store.current
    req_unaligned = build_request(cropped_state, before_state, store.events, before_px, curr_px, source_size=(100, 80))
    res_un = build_default_tool_registry().execute(
        ToolCall("u1", "inspect_region_diagnostics", {"box": [0.2, 0.2, 0.8, 0.8]}),
        ToolContext(state=cropped_state, request=req_unaligned, include_before=True),
    )
    assert res_un.ok and "before_delta" not in res_un.payload
    assert _collect_before_diag_keys(res_un.payload) == []

    # Propose trial still compares against rendered current baseline even when include_before=False.
    def render_trial(values: EditValues) -> np.ndarray:
        return np.full((80, 100, 3), 180 if values.exposure_ev > 0.1 else 130, dtype=np.uint8)

    captured_trial: list[dict] = []

    def trial_transport(c, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        captured_trial.append(doc)
        if len(captured_trial) == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                "workflow": _sample_workflow(),
            })
        return 200, _final_response("gemini", _final_json(actions=[]))

    res_t = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=trial_transport),
        build_default_tool_registry(),
    ).run(req_aligned, state=before_state, include_before=False, render_trial=render_trial)
    assert res_t.aborted_reason == ""
    t_payload, _ = _extract_turn_payload_for_tool("gemini", captured_trial[1], "propose_and_preview_trial")
    assert t_payload["rendered"] is True and t_payload["can_apply"] is True


def test_tool_context_preserves_legacy_positional_signature():
    from photocoach.agent_tools import ToolContext
    from photocoach.coach import build_request

    store = StateStore()
    state = store.activate(Path("C:/secret-dir/private-raw.ARW"), "secret-hash-1234")
    px = np.full((64, 96, 3), 90, dtype=np.uint8)
    req = build_request(state, state, store.events, px, px, source_size=(96, 64))
    prior_crops = [("center", px[:16, :16].copy())]
    ev = threading.Event()
    ctx = ToolContext(req, state, None, None, None, None, ev, 3, True, False, prior_crops)
    assert ctx.inspected_100pct is True
    assert ctx.inspected_corner_100pct is False
    assert len(ctx.inspected_crops) == 1
    assert ctx.inspected_crops[0][0] == "center"
    with pytest.raises(TypeError):
        ToolContext(req, state, None, None, None, None, ev, 3, True, False, prior_crops, (), (), 0, [], None, None, None, False)


def test_runtime_vlm_fault_recovery_repeat_stall_and_oscillation():
    from photocoach.coach_actions import resolve_actions

    cfg_local = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
    cfg_gemini = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")

    # 1. Repeated identical tool call blocked, but identical retry AFTER inspect_region_100pct flips detail gate is allowed!
    store1, state1, req1 = _make_request()
    before_px = np.full((64, 96, 3), 72, dtype=np.uint8)
    after_px = np.full((64, 96, 3), 128, dtype=np.uint8)

    def render_clean(values):
        return after_px.copy() if float(getattr(values, "exposure_ev", 0.0)) > 0.1 else before_px.copy()

    def crop_ok(x_norm, y_norm, size_px, apply_current_edits=True):
        return before_px[:32, :32], {"rect_px": [0, 0, 32, 32], "edge_energy_mean": 0.08}

    turn1 = 0
    seen_payloads1: list[dict] = []

    def t_repeat(c, key, payload_bytes, cancel):
        nonlocal turn1
        turn1 += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        seen_payloads1.append(doc)
        if turn1 == 1:
            return 200, _tool_response("ollama", "analyze_color_zones", {"region": "whole"})
        if turn1 == 2:
            return 200, _tool_response("ollama", "analyze_color_zones", {"region": "whole"})
        if turn1 == 3:
            assert "repeated_tool_call" in seen_payloads1[-1]["messages"][-1]["content"]
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                    {"operation": "set", "parameter": "detail.sharpening", "value": 30.0},
                ],
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        if turn1 == 4:
            return 200, _tool_response("ollama", "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128})
        if turn1 == 5:
            # Exact same trial is now allowed because inspected_100pct flipped!
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                    {"operation": "set", "parameter": "detail.sharpening", "value": 30.0},
                ],
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        return 200, _final_response("ollama", _final_json(
            actions=[
                {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
                {"operation": "set", "parameter": "detail.sharpening", "value": 30.0},
            ],
            workflow=_sample_workflow("recommend", "mean_luminance", "increase"),
        ))

    res1 = AgentRuntime(
        api.ApiCoach(cfg_local, "", transport=t_repeat),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=7, max_tool_calls=8, max_trial_renders=3),
    ).run(req1, state=state1, render_trial=render_clean, render_crop_100pct=crop_ok)
    assert res1.fault_recovery["repeated_tool_calls_blocked"] == 1
    assert res1.trial_renders_used == 1
    assert res1.feedback.agent_report and res1.feedback.agent_report.can_apply is True

    # 2. Stalled turns >= 2 forces finalization (tools omitted on turn 3)
    store2, state2, req2 = _make_request()
    turn2 = 0
    seen_payloads2: list[dict] = []

    def t_stall(c, key, payload_bytes, cancel):
        nonlocal turn2
        turn2 += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        seen_payloads2.append(doc)
        if turn2 in (1, 2):
            return 200, json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Plain prose only."}]}}]}).encode()
        assert "tools" not in doc
        return 200, _final_response("gemini", _final_json(actions=[], workflow=_sample_workflow("stop", "visual", "visual")))

    res2 = AgentRuntime(
        api.ApiCoach(cfg_gemini, "k", transport=t_stall),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=2),
    ).run(req2, state=state2)
    assert res2.turns_used == 3
    assert res2.fault_recovery["forced_final_reason"] == "stall_recovery"

    # 3. Monotonic convergent binary search (+0.50 -> +0.25 -> +0.35) does NOT trigger oscillation guard
    store3, state3, req3 = _make_request()
    turn3 = 0

    def t_converge(c, key, payload_bytes, cancel):
        nonlocal turn3
        turn3 += 1
        vals = [0.50, 0.25, 0.35]
        if turn3 <= 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": vals[turn3 - 1]}],
                "workflow": _sample_workflow(),
            })
        doc = json.loads(payload_bytes.decode("utf-8"))
        assert "tools" in doc
        return 200, _final_response("gemini", _final_json(actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.35}]))

    res3 = AgentRuntime(
        api.ApiCoach(cfg_gemini, "k", transport=t_converge),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=8, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req3, state=state3, render_trial=render_clean)
    assert res3.trial_renders_used == 3
    assert res3.fault_recovery["oscillations_detected"] == 0
    assert res3.fault_recovery["forced_final_reason"] == ""

    # 4. Divergent sign reversal (+0.40 -> -0.35 -> +0.85) triggers oscillation_detected, forces finalization, backtracks to Trial #1
    store4, state4, req4 = _make_request()
    turn4 = 0

    def render_osc(values):
        val = float(getattr(values, "exposure_ev", 0.0))
        if abs(val - 0.40) < 1e-6:
            return after_px.copy()
        if val < 0:
            return np.full((64, 96, 3), 24, dtype=np.uint8)
        return np.full((64, 96, 3), 255, dtype=np.uint8)

    def t_osc(c, key, payload_bytes, cancel):
        nonlocal turn4
        turn4 += 1
        vals = [0.40, -0.35, 0.85]
        if turn4 <= 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": vals[turn4 - 1]}],
                "workflow": _sample_workflow(),
            })
        doc = json.loads(payload_bytes.decode("utf-8"))
        assert "tools" not in doc
        return 200, _final_response("gemini", _final_json(actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.40}]))

    res4 = AgentRuntime(
        api.ApiCoach(cfg_gemini, "k", transport=t_osc),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=8, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req4, state=state4, render_trial=render_osc)
    assert any(s.node == "reflect" and s.name == "oscillation_detected" for s in res4.spans)
    assert res4.fault_recovery["oscillations_detected"] == 1
    assert res4.fault_recovery["forced_final_reason"] == "parameter_oscillation"
    assert res4.feedback.actions[0].new_value == pytest.approx(0.40)
    replayed = replay_run_record(res4.to_record(req4))
    assert replayed["valid"] is True
    assert replayed["fault_recovery"]["oscillations_detected"] == 1
    assert replayed["fault_recovery"]["forced_final_reason"] == "parameter_oscillation"

    # 5. Sparse drop-and-rebound (+0.40 -> contrast-only -> +0.85) triggers oscillation_detected too
    store5, state5, req5 = _make_request()
    turn5 = 0

    def t_sparse_osc(c, key, payload_bytes, cancel):
        nonlocal turn5
        turn5 += 1
        if turn5 == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}],
                "workflow": _sample_workflow(),
            })
        if turn5 == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "contrast", "value": 0.15}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn5 == 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.85}],
                "workflow": _sample_workflow(),
            })
        doc = json.loads(payload_bytes.decode("utf-8"))
        assert "tools" not in doc
        return 200, _final_response("gemini", _final_json(actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.40}]))

    res5 = AgentRuntime(
        api.ApiCoach(cfg_gemini, "k", transport=t_sparse_osc),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=8, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req5, state=state5, render_trial=render_clean)
    assert res5.fault_recovery["oscillations_detected"] == 1
    assert res5.fault_recovery["forced_final_reason"] == "parameter_oscillation"

    # 6. Local mask exposure oscillation across 3 trials triggers oscillation_detected via local_gradients extraction
    from photocoach.agent_runtime import _detect_trial_oscillation, _extract_numeric_trial_params
    def _mask_act(ev: float, name: str):
        return resolve_actions([{
            "operation": "create_mask", "kind": "linear", "name": name,
            "start": [0.0, 0.0], "end": [1.0, 0.5], "exposure_ev": ev,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        }], state5.values)
    mp1 = _extract_numeric_trial_params(_mask_act(0.40, "Sky 1"))
    mp2 = _extract_numeric_trial_params(_mask_act(-0.35, "Sky 2"))
    mp3 = _extract_numeric_trial_params(_mask_act(0.85, "Sky 3"))
    osc_mask = _detect_trial_oscillation([(), ()], [mp1, mp2], ("s3",), mp3, current_can_apply=True, is_best=False)
    assert osc_mask is not None and "local_gradients.new_0.exposure_ev" in osc_mask["parameters"]





def test_round35_candidate_steering_reflexion_and_replay():
    from photocoach.coach_actions import build_candidate_refinement_context
    from photocoach.state import EditValues

    store = StateStore()
    state = store.activate(Path(r"C:\Private\r35_steer.ARW"), "hash-r35-secret-01")
    prev = np.full((64, 64, 3), 110, dtype=np.uint8)
    anchor = EditValues(exposure_ev=0.25, highlights=-0.20, vibrance=0.22)
    cand_ref = build_candidate_refinement_context(
        "protect_highlights",
        state.values,
        anchor,
        trial_index=2,
        candidate_score=88.0,
        candidate_can_apply=True,
        target_labels=("Exposure +0.25 EV", "Highlights -0.20", "Vibrance +0.22"),
    )
    req = build_request(
        state, state, store.events, prev, prev,
        question="Refine Trial 2 (88.0/100, valid): More nuanced highlights.",
        source_size=(64, 64),
        candidate_refinement=cand_ref,
    )

    def render_trial(values: EditValues) -> np.ndarray:
        out = np.clip(110.0 + values.exposure_ev * 40.0 + values.highlights * 15.0, 0, 255).astype(np.uint8)
        return np.full((64, 64, 3), int(out), dtype=np.uint8)

    turn = 0
    seen_drift_payload: dict[str, Any] = {}

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        if turn == 1:
            # Turn 1 drifts saturation outside protect_highlights scope.
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                    {"operation": "set", "parameter": "highlights", "value": -0.40},
                    {"operation": "set", "parameter": "vibrance", "value": 0.22},
                    {"operation": "set", "parameter": "saturation", "value": 1.35},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            # Inspect tool response from Turn 1 to confirm steering_drift feedback reached model.
            for item in doc.get("contents", []):
                for part in item.get("parts", []):
                    fr = part.get("functionResponse")
                    if fr and fr.get("name") == "propose_and_preview_trial":
                        seen_drift_payload.update(fr.get("response") or {})
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                    {"operation": "set", "parameter": "highlights", "value": -0.40},
                    {"operation": "set", "parameter": "whites", "value": -0.15},
                    {"operation": "set", "parameter": "vibrance", "value": 0.22},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[
                {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                {"operation": "set", "parameter": "highlights", "value": -0.40},
                {"operation": "set", "parameter": "whites", "value": -0.15},
                {"operation": "set", "parameter": "vibrance", "value": 0.22},
            ],
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="coach"),
    ).run(req, state=state, render_trial=render_trial)

    assert seen_drift_payload.get("steering_drift", {}).get("within_scope") is False
    assert "steering_drift" in (seen_drift_payload.get("reflexion", {}).get("reasons") or ())
    assert res.candidate_refinement is not None
    assert res.candidate_refinement["steer_id"] == "protect_highlights"
    assert res.candidate_refinement["within_scope"] is True
    assert res.candidate_refinement["out_of_scope"] == []
    assert any(s.node == "observe" and s.detail.get("has_candidate_refinement") is True for s in res.spans)
    assert any(s.node == "reflect" and s.detail.get("steering_within_scope") is False for s in res.spans)
    assert any(s.node == "reflect" and s.detail.get("steering_within_scope") is True for s in res.spans)

    rec = res.to_record(req)
    rec_blob = json.dumps(rec)
    assert "r35_steer.ARW" not in rec_blob and "hash-r35-secret-01" not in rec_blob
    replayed = replay_run_record(rec)
    assert replayed["valid"] is True
    assert replayed["candidate_refinement"]["within_scope"] is True
    assert replayed["candidate_refinement"]["steer_id"] == "protect_highlights"
    assert store.current.values == EditValues()

    # Corrupted candidate_refinement block in record is rejected by replay_run_record
    bad_rec = json.loads(json.dumps(rec))
    bad_rec["diagnostics"]["candidate_refinement"] = {"steer_id": "protect_highlights", "within_scope": "yes"}
    with pytest.raises(ValueError, match="candidate_refinement.within_scope"):
        replay_run_record(bad_rec)


def test_round35_steering_fallback_prefers_in_scope_candidate_and_strict_replay():
    from photocoach.coach_actions import build_candidate_refinement_context
    from photocoach.state import EditValues

    store = StateStore()
    state = store.activate(Path(r"C:\Private\r35_fb.ARW"), "hash-r35-fb-02")
    prev = np.full((64, 64, 3), 110, dtype=np.uint8)
    anchor = EditValues(exposure_ev=0.25, highlights=-0.20, vibrance=0.22)
    cand_ref = build_candidate_refinement_context(
        "protect_highlights", state.values, anchor, trial_index=1, candidate_score=88.0, candidate_can_apply=True,
    )
    req = build_request(
        state, state, store.events, prev, prev,
        question="Refine Trial 1 (88.0/100, valid): More nuanced highlights.",
        source_size=(64, 64),
        candidate_refinement=cand_ref,
    )

    def render_trial(values: EditValues) -> np.ndarray:
        out = np.clip(110.0 + values.exposure_ev * 40.0 + values.highlights * 15.0, 0, 255).astype(np.uint8)
        return np.full((64, 64, 3), int(out), dtype=np.uint8)

    turn = 0

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            # Turn 1 drifts saturation outside protect_highlights, yet passes visual check (higher score if unchecked)
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                    {"operation": "set", "parameter": "highlights", "value": -0.35},
                    {"operation": "set", "parameter": "vibrance", "value": 0.22},
                    {"operation": "set", "parameter": "saturation", "value": 1.30},
                ],
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        if turn == 2:
            # Turn 2 repairs strictly inside protect_highlights scope (lower score than Turn 1's observed check)
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
                    {"operation": "set", "parameter": "highlights", "value": -0.35},
                    {"operation": "set", "parameter": "whites", "value": -0.15},
                    {"operation": "set", "parameter": "vibrance", "value": 0.22},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        # Turn 3 (final turn, tools disabled) returns unstructured prose -> exhausts budget -> synthesized_fallback!
        return 200, _final_response("gemini", "Unable to format final JSON.")

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_tool_calls=4, max_trial_renders=3, retouch_mode="coach"),
    ).run(req, state=state, render_trial=render_trial)

    # Synthesized fallback must pick in-scope Trial #2, NOT higher-scoring drifted Trial #1
    assert len(res.trial_ledger) == 2
    assert res.candidate_refinement is not None
    assert res.candidate_refinement["within_scope"] is True
    assert res.candidate_refinement["out_of_scope"] == []
    rec = res.to_record(req)
    assert replay_run_record(rec)["candidate_refinement"]["within_scope"] is True

    # Strict replay_run_record validation rejects unknown steer_id and malformed lists
    bad1 = json.loads(json.dumps(rec))
    bad1["diagnostics"]["candidate_refinement"]["steer_id"] = "bogus"
    with pytest.raises(ValueError, match="Invalid candidate_refinement"):
        replay_run_record(bad1)
    bad2 = json.loads(json.dumps(rec))
    bad2["diagnostics"]["candidate_refinement"]["changed"] = "highlights"
    with pytest.raises(ValueError, match="candidate_refinement.changed"):
        replay_run_record(bad2)


@pytest.mark.parametrize("turns,calls,supports_tools", [(2, 5, True), (5, 2, True), (5, 5, False)])
def test_gate_requires_a_tool_turn_and_a_final_turn(turns, calls, supports_tools):
    _, state, request = _make_request()
    sent = []

    def transport(cfg, key, payload, cancel):
        sent.append(json.loads(payload))
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    adapter = api.ApiCoach(api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"), "k",
                           transport=transport, supports_tools=supports_tools)
    result = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=turns),
                          session_budget=SessionBudget(call_limit=calls)).run(
        request, state=state, render_trial=lambda values: np.full((64, 96, 3), 72 + 80 * values.exposure_ev, dtype=np.uint8),
    )
    assert result.turns_used == len(sent) == 1
    assert result.verification_gate["gate_rejections"] == 0
    report = result.feedback.agent_report
    assert report.can_apply and report.trial_preview is not None
    verified = " ".join(result.feedback.evidence_breakdown["verified"])
    assert f"{report.score.total:.1f}/100" in verified
    assert "objective verification checks" not in verified


@pytest.mark.parametrize("refine", [True, False])
def test_steering_can_outweigh_a_higher_score_and_evidence_matches_selected_report(refine):
    from photocoach.coach_actions import build_candidate_refinement_context
    from photocoach.state import EditValues
    from photocoach.telemetry import summarize_trace_diagnostics

    store, state, _ = _make_request()
    pixels = np.full((64, 96, 3), 72, dtype=np.uint8)
    ref = build_candidate_refinement_context(
        "protect_highlights", state.values, EditValues(exposure_ev=0.25, vibrance=0.2),
        trial_index=1, candidate_score=89.0, candidate_can_apply=True,
    )
    request = build_request(state, state, store.events, pixels, pixels, question="Protect highlights.",
                            source_size=(96, 64), candidate_refinement=ref if refine else None)
    scoped = [{"operation": "set", "parameter": key, "value": value}
              for key, value in (("exposure_ev", 0.25), ("vibrance", 0.2), ("highlights", -0.3))]
    off_scope = [*scoped, {"operation": "set", "parameter": "saturation", "value": 1.1}]
    visual = _sample_workflow("recommend", "visual", "visual")
    responses = iter([
        _tool_response("gemini", "propose_and_preview_trial", {"actions": scoped, "workflow": visual}),
        _tool_response("gemini", "propose_and_preview_trial", {"actions": off_scope, "workflow": _sample_workflow()}),
        _final_response("gemini", _final_json(actions=off_scope)),
    ])
    adapter = api.ApiCoach(api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"), "k",
                           transport=lambda *_: (200, next(responses)))
    result = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=3, retouch_mode="full_retouch")).run(
        request, state=state, render_trial=lambda values: np.full_like(pixels, 72 + 80 * values.exposure_ev),
    )
    first, second = result.feedback.trial_candidates
    assert first.can_apply and second.can_apply and first.score.total < second.score.total
    selected = first if refine else second
    assert result.feedback.actions == selected.actions
    assert result.feedback.agent_report.score == selected.score
    assert result.feedback.agent_plan.checks == selected.plan.checks
    assert f"{selected.score.total:.1f}/100" in " ".join(result.feedback.evidence_breakdown["verified"])
    if refine:
        assert result.candidate_refinement["within_scope"]
        assert result.backtracked_trial["reason"] == "final_steering_drift"
        record = result.to_record(request)
        assert replay_run_record(record)["backtracked_trial"]["reason"] == "final_steering_drift"
        assert summarize_trace_diagnostics(record)["backtracked_trial"]["reason"] == "final_steering_drift"
    else:
        assert result.backtracked_trial is None


def test_final_recheck_uses_the_selected_reports_metrics_with_identical_edit_parameters(monkeypatch):
    from photocoach import agent_runtime

    _, state, request = _make_request()
    actions = [{"operation": "add", "parameter": "exposure_ev", "value": 0.25}]
    responses = iter([
        _tool_response("gemini", "propose_and_preview_trial", {
            "actions": actions, "workflow": _sample_workflow("recommend", "visual", "visual"),
        }),
        _final_response("gemini", _final_json(actions=actions)),
    ])
    adapter = api.ApiCoach(api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"), "k",
                           transport=lambda *_: (200, next(responses)))
    evaluate = agent_runtime.evaluate_trial_candidate

    def distinguish_recheck(*args, **kwargs):
        report, delta = evaluate(*args, **kwargs)
        return report, {**delta, "highlight_clip_kind": "single_channel"}

    monkeypatch.setattr(agent_runtime, "evaluate_trial_candidate", distinguish_recheck)
    result = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=2)).run(
        request, state=state, render_trial=lambda values: np.full((64, 96, 3), 72 + 80 * values.exposure_ev, np.uint8)
    )
    old, selected = result.feedback.trial_candidates
    assert old.actions == selected.actions and old.plan.checks != selected.plan.checks
    assert result.feedback.agent_report is selected.report
    assert result.clipping_grounding["final_trial_clip_kind"] == selected.metrics_delta["highlight_clip_kind"]


def test_adaptive_turn_budget_and_anti_overconfidence_verification_gate():
    from photocoach.agent_runtime import (
        AUTO_CLOUD_MAX_TURNS,
        AUTO_LOCAL_MAX_TURNS,
        MAX_HARD_TURN_LIMIT,
        auto_turn_limit_for_protocol,
        resolve_run_budget,
    )

    # 1. Auto tiered caps (local=8, cloud=5) and explicit user custom override precedence (clamped to 16).
    assert auto_turn_limit_for_protocol("ollama") == AUTO_LOCAL_MAX_TURNS == 8
    assert auto_turn_limit_for_protocol("gemini") == AUTO_CLOUD_MAX_TURNS == 5
    b_local = resolve_run_budget("ollama", turn_policy="auto")
    assert b_local.turn_policy == "auto" and b_local.max_llm_turns == 8 and b_local.verify_before_finalize is True
    b_cloud = resolve_run_budget("gemini", turn_policy="auto")
    assert b_cloud.turn_policy == "auto" and b_cloud.max_llm_turns == 5
    b_custom = resolve_run_budget("gemini", turn_policy="custom", custom_max_turns=11, custom_max_trials=6)
    assert b_custom.turn_policy == "custom" and b_custom.max_llm_turns == 11 and b_custom.max_trial_renders == 6
    b_clamped = resolve_run_budget("ollama", turn_policy="custom", custom_max_turns=99)
    assert b_clamped.max_llm_turns == MAX_HARD_TURN_LIMIT == 16

    # 2. Verification Gate rejects unverified edit completion on Turn 1, forcing trial verification on Turn 2.
    _, state, request = _make_request()
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    calls = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Premature unverified completion claiming an edit without calling propose_and_preview_trial.
            return 200, _final_response("gemini", _final_json(
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
            ))
        if calls == 2:
            # Model responds to verification_gate by actually running propose_and_preview_trial.
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.4}],
        ))

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((64, 96, 3), 0.14, dtype=np.float32), values))

    runtime = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport),
        build_default_tool_registry(),
        run_budget=resolve_run_budget("gemini", turn_policy="auto"),
    )
    res = runtime.run(request, state=state, render_trial=render_trial)
    assert calls == 3
    assert res.trial_renders_used == 1
    assert res.verification_gate["gate_rejections"] == 1
    assert res.verification_gate["gate_rejection_reasons"] == ["unverified_edit_proposal"]
    assert res.verification_gate["turn_policy"] == "auto"
    assert res.feedback.evidence_breakdown is not None
    assert len(res.feedback.evidence_breakdown["verified"]) >= 1
    assert len(res.feedback.evidence_breakdown["inferred"]) >= 1
    rec = res.to_record(request)
    assert replay_run_record(rec)["verification_gate"]["gate_rejections"] == 1

    # 3. Verification Gate rejects premature completion right after a failed tool call without repair.
    calls_err = 0

    def transport_err(c, key, payload_bytes, cancel):
        nonlocal calls_err
        calls_err += 1
        if calls_err == 1:
            # Trigger a tool failure (invalid trial argument type).
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": "bad"}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if calls_err == 2:
            # Overconfident model tries to finalize anyway after the failed tool call.
            return 200, _final_response("gemini", _final_json(
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
            ))
        if calls_err == 3:
            # Repaired trial call.
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
        ))

    res2 = AgentRuntime(
        api.ApiCoach(cfg, "test-key", transport=transport_err),
        build_default_tool_registry(),
        run_budget=resolve_run_budget("gemini", turn_policy="auto"),
    ).run(request, state=state, render_trial=render_trial)
    assert calls_err == 4
    assert res2.trial_renders_used == 1
    assert res2.verification_gate["gate_rejections"] == 1
    assert res2.feedback.agent_report is not None and res2.feedback.agent_report.can_apply is True


def test_round36_trajectory_guard_reflexion_backtrack_and_replay(tmp_path):
    from photocoach.agent_memory import SessionWorkingMemory, StyleMemoryStore, TurnSummary
    from photocoach.state import EditValues

    # 1. Multi-turn trajectory over-cooking triggers reflexion, repairs cleanly, populates verified tool evidence, and validates replay
    store = StateStore()
    s0 = store.activate(Path(r"C:\Private\r36_traj.ARW"), "hash-r36-secret-01")
    mem = SessionWorkingMemory()
    mem.record(s0.photo_id, s0.session_id, TurnSummary(0, "Lift", "recommend", "Lift shadows", parameters=s0.values.to_dict()))
    store.set_exposure(0.60)
    store.set_exposure(1.10)
    assert store.current is not None
    mem.record(store.current.photo_id, store.current.session_id, TurnSummary(store.current.revision, "Brighter", "recommend", "More lift", parameters=store.current.values.to_dict()))
    store.set_exposure(1.45)
    assert store.current is not None
    digest = mem.trajectory_digest(store.current.values, events=store.project_events(),
                                   photo_id=store.current.photo_id, session_id=store.current.session_id)
    prev = np.full((64, 64, 3), 120, dtype=np.uint8)
    req = build_request(store.current, store.current, store.project_events(), prev, prev,
                        question="Should I lift exposure more?", source_size=(64, 64))

    def render_trial(values):
        out = int(np.clip(110.0 + values.exposure_ev * 40.0, 10, 245))
        return np.full((64, 64, 3), out, dtype=np.uint8)

    turn = 0
    seen_t1_ctx = {}
    seen_t2_trial_resp = {}

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        if turn == 1:
            seen_t1_ctx.update(json.loads(doc["contents"][0]["parts"][0]["text"]))
            return 200, _tool_response("gemini", "analyze_color_zones", {"region": "whole"})
        if turn == 2:
            # Propose pushing already-escalated exposure even higher -> blocked by trajectory_overcooking
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 1.95}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 3:
            for item in doc.get("contents", []):
                for part in item.get("parts", []):
                    fr = part.get("functionResponse")
                    if fr and fr.get("name") == "propose_and_preview_trial":
                        seen_t2_trial_resp.update(fr.get("response") or {})
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 1.30}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "set", "parameter": "exposure_ev", "value": 1.30}],
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=8, max_trial_renders=4, retouch_mode="full_retouch"),
        trajectory_digest=digest,
    ).run(req, state=store.current, render_trial=render_trial)

    assert "session_edit_trajectory" in seen_t1_ctx
    assert seen_t2_trial_resp.get("trajectory_guard", {}).get("within_guard") is False
    assert "trajectory_overcooking" in (seen_t2_trial_resp.get("reflexion", {}).get("reasons") or ())
    assert res.trajectory_guard is not None
    assert res.trajectory_guard["guard_triggers"] == 1
    assert res.trajectory_guard["final_within_guard"] is True
    assert res.feedback.actions[0].new_value == pytest.approx(1.30)
    # Line-1225 fix: analyze_color_zones now populates verified evidence_breakdown!
    assert any("analyze_color_zones" in item for item in (res.feedback.evidence_breakdown or {}).get("verified", ()))
    rec = res.to_record(req)
    rec_blob = json.dumps(rec)
    assert "r36_traj.ARW" not in rec_blob and "hash-r36-secret-01" not in rec_blob
    replayed = replay_run_record(rec)
    assert replayed["valid"] and replayed["trajectory_guard"]["final_within_guard"] is True

    bad1 = json.loads(json.dumps(rec))
    bad1["diagnostics"]["trajectory_guard"]["trajectory_risk"] = "bogus"
    with pytest.raises(ValueError, match="trajectory_guard.trajectory_risk"):
        replay_run_record(bad1)
    bad2 = json.loads(json.dumps(rec))
    bad2["diagnostics"]["trajectory_guard"]["final_within_guard"] = "yes"
    with pytest.raises(ValueError, match="trajectory_guard.final_within_guard"):
        replay_run_record(bad2)

    # 2. Cross-photo style drift fallback prefers in-guard candidate over higher-scoring drifted trial
    st_mem = StyleMemoryStore(tmp_path / "style.json")
    st_mem.set_enabled(True)
    for ev_v in (0.20, 0.24, 0.18, 0.22):
        st_mem.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, contrast=0.08, saturation=1.04))
    prof = st_mem.style_profile()

    store2 = StateStore()
    s2 = store2.activate(Path(r"C:\Private\r36_style.ARW"), "hash-r36-style-02")
    req2 = build_request(s2, s2, [], prev, prev, question="Balance this new shot.", source_size=(64, 64))
    turn2 = 0

    def transport_style(cfg, key, payload_bytes, cancel):
        nonlocal turn2
        turn2 += 1
        if turn2 == 1:
            # Drifted saturation=1.60 with mean_luminance check (higher raw score than visual check)
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.25},
                    {"operation": "set", "parameter": "saturation", "value": 1.60},
                ],
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        if turn2 == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.22},
                    {"operation": "set", "parameter": "contrast", "value": 0.09},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        # Turn 3 unstructured prose -> fallback selects in-guard Trial #2 instead of drifted Trial #1
        return 200, _final_response("gemini", "Unable to emit final JSON.")

    res2_run = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport_style),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_tool_calls=4, max_trial_renders=3, retouch_mode="coach"),
        style_profile=prof,
    ).run(req2, state=s2, render_trial=render_trial)
    assert res2_run.trajectory_guard is not None
    assert res2_run.trajectory_guard["style_drift_triggers"] == 1
    assert res2_run.trajectory_guard["final_within_guard"] is True
    assert dict(res2_run.feedback.actions[0].changes).get("contrast") == pytest.approx(0.09)
    assert "saturation" not in dict(res2_run.feedback.actions[0].changes)


def test_round36_values_after_actions_applies_every_action_sequentially() -> None:
    from types import SimpleNamespace

    from photocoach.agent_memory import evaluate_trial_trajectory_guard, summarize_edit_trajectory
    from photocoach.agent_runtime import _values_after_actions
    from photocoach.state import EditValues

    def act(name: str, val: float) -> SimpleNamespace:
        return SimpleNamespace(changes=((name, val),), parameter=name, new_value=val)

    base = EditValues(exposure_ev=1.45)
    digest = summarize_edit_trajectory(
        [EditValues(), EditValues(exposure_ev=0.6), EditValues(exposure_ev=1.1), base]
    )
    two = _values_after_actions(base, (act("contrast", 0.1), act("exposure_ev", 1.95)))
    assert two.exposure_ev == 1.95 and two.contrast == 0.1
    assert _values_after_actions(base, ()) is base
    assert evaluate_trial_trajectory_guard(digest, base, two)["within_guard"] is False


def test_round36_style_profile_ignores_untouched_axes_and_creative_goals(tmp_path: Path) -> None:
    from photocoach.agent_memory import StyleMemoryStore
    from photocoach.state import EditValues

    store = StyleMemoryStore(tmp_path / "agent_style_memory.json")
    store.set_enabled(True)
    store.record_applied_edit(EditValues(), EditValues(contrast=0.2))
    axes = store.style_profile()["axes"]
    assert "contrast" in axes and "exposure_ev" not in axes


def test_round37_per_turn_token_budget_replay_and_strict_allowlists() -> None:
    from photocoach.adjustments import render_edit
    from photocoach.imaging import quantize_srgb
    from photocoach.state import StateStore
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    store = StateStore()
    state = store.activate(Path(r"C:\Private\r37_budget.ARW"), "hash-r37-budget-01")
    px = np.full((512, 768, 3), 68, dtype=np.uint8)
    req = build_request(
        state, state, [], px, px,
        question="请提升阴影亮度。CANARY_PROMPT_MUST_NOT_APPEAR",
        source_size=(768, 512),
    )

    def render_trial(values):
        return quantize_srgb(render_edit(np.full((48, 64, 3), 0.12, np.float32), values))

    turn_idx = 0

    def ollama_transport(c, k, payload_bytes, cancel):
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            return 200, _tool_response(
                "ollama",
                "propose_and_preview_trial",
                {
                    "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
                    "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
                },
            )
        return 200, _final_response(
            "ollama",
            _final_json(
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
                workflow=_sample_workflow("recommend", "mean_luminance", "increase"),
            ),
        )

    ol_cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
    res = AgentRuntime(
        api.ApiCoach(ol_cfg, "", transport=ollama_transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4, max_tool_calls=6, max_trial_renders=3, retouch_mode="coach"),
    ).run(req, state=state, render_trial=render_trial)

    rec = res.to_record(req)
    assert "CANARY_PROMPT_MUST_NOT_APPEAR" not in json.dumps(rec)
    replayed = replay_run_record(rec)
    assert replayed["valid"] is True
    tbs = replayed["token_budget_summary"]
    pt_tb = replayed["per_turn_token_budgets"]
    assert tbs is not None and tbs["turns_measured"] == 2 and len(pt_tb) == 2
    assert pt_tb[0]["image_tokens"] == 5200
    assert pt_tb[0]["tool_schema_tokens"] > 0 and pt_tb[0]["format_schema_tokens"] == 0
    assert pt_tb[1]["format_schema_tokens"] > 0 and pt_tb[1]["tool_schema_tokens"] == 0
    assert pt_tb[0]["headroom_tokens"] == rec["diagnostics"]["per_turn"][0]["ollama"]["headroom_tokens"]
    assert rec["diagnostics"]["ollama_summary"]["ctx_step_ups"] >= 1

    diag_sum = summarize_trace_diagnostics(rec)
    assert summarize_trace_diagnostics(diag_sum) == diag_sum
    assert "Context budget:" in format_run_diagnostics_text([diag_sum], zh=False)
    assert "上下文预算：" in format_run_diagnostics_text([diag_sum], zh=True)

    # Strict replay_run_record allowlists & caps reject injected/poisoned fields
    bad_tg_key = json.loads(json.dumps(rec))
    bad_tg_key["diagnostics"]["trajectory_guard"] = {
        "trajectory_risk": "low", "final_within_guard": True, "injected": "bad"
    }
    with pytest.raises(ValueError, match="Invalid trajectory_guard"):
        replay_run_record(bad_tg_key)

    bad_tg_axis = json.loads(json.dumps(rec))
    bad_tg_axis["diagnostics"]["trajectory_guard"] = {
        "trajectory_risk": "high", "final_within_guard": False,
        "overcooking_violations": ["not_an_axis"],
    }
    with pytest.raises(ValueError, match="overcooking_violations"):
        replay_run_record(bad_tg_axis)

    bad_tg_style_axis = json.loads(json.dumps(rec))
    bad_tg_style_axis["diagnostics"]["trajectory_guard"] = {
        "trajectory_risk": "moderate", "final_within_guard": False,
        "style_drift_parameters": ["detail.luminance_nr"],
    }
    with pytest.raises(ValueError, match="style_drift_parameters"):
        replay_run_record(bad_tg_style_axis)

    bad_tb_key = json.loads(json.dumps(rec))
    bad_tb_key["diagnostics"]["token_budget_summary"]["raw_prompt"] = "leak"
    with pytest.raises(ValueError, match="token_budget_summary"):
        replay_run_record(bad_tb_key)

    bad_turn_tb = json.loads(json.dumps(rec))
    bad_turn_tb["diagnostics"]["per_turn"][0]["token_budget"]["image_tokens"] = True
    with pytest.raises(ValueError, match="token_budget.image_tokens"):
        replay_run_record(bad_turn_tb)

    bad_util = json.loads(json.dumps(rec))
    bad_util["diagnostics"]["token_budget_summary"]["max_utilization_pct"] = 5000.0
    with pytest.raises(ValueError, match="max_utilization_pct"):
        replay_run_record(bad_util)
    assert summarize_trace_diagnostics(bad_util)["token_budget"]["max_utilization_pct"] == 999.9

    bad_bool_ver = json.loads(json.dumps(rec))
    bad_bool_ver["schema_version"] = True
    with pytest.raises(ValueError, match="Unsupported agent trace record schema"):
        replay_run_record(bad_bool_ver)

    bad_empty_tb = json.loads(json.dumps(rec))
    bad_empty_tb["diagnostics"]["per_turn"][0]["token_budget"] = {}
    with pytest.raises(ValueError, match="token_budget"):
        replay_run_record(bad_empty_tb)

    bad_huge_int = json.loads(json.dumps(rec))
    bad_huge_int["diagnostics"]["token_budget_summary"]["max_utilization_pct"] = 10**400
    with pytest.raises(ValueError, match="max_utilization_pct"):
        replay_run_record(bad_huge_int)

    bad_comp_key = json.loads(json.dumps(rec))
    bad_comp_key["diagnostics"]["compaction_summary"]["injected"] = 1
    with pytest.raises(ValueError, match="compaction_summary"):
        replay_run_record(bad_comp_key)


def test_agent_runtime_channel_clipping_grounding_replay_and_validation():
    import json
    from pathlib import Path
    import numpy as np
    import pytest
    from photocoach.agent_runtime import AgentRuntime, RunBudget, replay_run_record
    from photocoach.api_coach import ApiCoach, ApiConfig
    from photocoach.coach import build_request
    from photocoach.state import EditValues, StateStore

    size = (100, 100)
    before = np.full((100, 100, 3), [45, 32, 22], dtype=np.uint8)
    before[5:25, 30:70] = [228, 146, 90]

    roi = (0.30, 0.05, 0.70, 0.25)
    store = StateStore()
    store.activate(Path("runtime_clip_secret.arw"), "a" * 64)
    state = store.current
    req = build_request(
        state,
        state,
        store.events,
        before,
        before,
        question="Lift dark shadows without blowing out sunset highlights.",
        source_size=size,
        roi=roi,
    )

    def _render_trial(vals: EditValues) -> np.ndarray:
        if vals.shadows == 0.0:
            return before
        out = np.full((100, 100, 3), [72, 54, 40], dtype=np.uint8)
        if vals.shadows >= 0.45:
            # Aggressive push -> true ROI neutral blowout
            out[5:25, 30:70] = [255, 255, 255]
        else:
            # Gentle push -> single-channel sunset orange saturation
            out[5:25, 30:70] = [255, 174, 118]
        return out

    workflow_base = {
        "version": 1,
        "decision": "recommend",
        "objective": "Lift shadows while protecting cloud highlight texture.",
        "findings": [
            {
                "region": "top_center",
                "observation": "Warm orange sunset cloud gradient.",
                "interpretation": "Protect luminance detail without crushing hue.",
                "category": "technical",
                "confidence": "high",
            }
        ],
        "checks": [
            {
                "region": "whole",
                "metric": "mean_luminance",
                "direction": "increase",
                "expectation": "Shadows lift visibly.",
            },
            {
                "region": "whole",
                "metric": "display_floor_fraction",
                "direction": "preserve",
                "expectation": "Shadow detail stays preserved.",
            },
        ],
        "uncertainty": "None",
    }

    turns = [
        # Turn 1: excessive shadow lift triggers neutral blowout in ROI -> needs repair
        {
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "propose_and_preview_trial",
                    "arguments": json.dumps({
                        "actions": [{"operation": "set", "parameter": "shadows", "value": 0.60}],
                        "workflow": workflow_base,
                    }),
                }
            ],
            "usage": {"input_tokens": 110, "output_tokens": 45},
        },
        # Turn 2: backtrack to gentler +0.30 -> chromatic single-channel only, clean pass
        {
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "propose_and_preview_trial",
                    "arguments": json.dumps({
                        "actions": [{"operation": "set", "parameter": "shadows", "value": 0.30}],
                        "workflow": workflow_base,
                    }),
                }
            ],
            "usage": {"input_tokens": 135, "output_tokens": 48},
        },
        # Turn 3: final coach answer
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({
                                "answer": "Lift Shadows +0.30 to open the foreground cleanly while keeping green and blue highlight texture intact in the sunset clouds.",
                                "main_change": "Set Shadows to +0.30 (rolled back from +0.60 after neutral ROI blowout check).",
                                "reason": "At +0.60 all RGB channels clipped to 255 in the cloud ROI, whereas +0.30 limits clipping to the red channel only with G/B texture surviving.",
                                "next_step_or_stop": "Apply Shadows +0.30 and stop here unless more foreground contrast is desired.",
                                "observe_and_stop_when": "Inspect cloud luminance detail and all-channel white readout stays at 0.0%.",
                                "observed": "Red hits 255 in warm sky while G and B remain well below 255 (0.0% all-channel blowout).",
                                "inferred": "Single-channel warm sunset saturation carries no true neutral blowout risk.",
                                "preference": "Keeps natural warm sunset saturation without dulling the sky.",
                                "actions": [{"operation": "set", "parameter": "shadows", "value": 0.30}],
                                "workflow": workflow_base,
                            }),
                        }
                    ],
                }
            ],
            "usage": {"input_tokens": 150, "output_tokens": 80},
        },
    ]
    turn_idx = {"i": 0}

    def _transport(_cfg, _key, _payload, _cancel):
        doc = turns[min(turn_idx["i"], len(turns) - 1)]
        turn_idx["i"] += 1
        return 200, json.dumps(doc).encode()

    coach = ApiCoach(ApiConfig(model="gpt-4.1-mini"), "sk-test", transport=_transport)
    rt = AgentRuntime(coach, run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=3))
    res = rt.run(req, state=state, render_trial=_render_trial)

    cg = res.clipping_grounding
    assert cg["whole_clip_kind"] == "none"
    assert cg["roi_clip_kind"] == "none"
    assert cg["neutral_blowout_trials"] == 1
    assert cg["roi_blowout_trials"] == 1
    assert cg["chromatic_only_trials"] == 1
    assert cg["final_trial_clip_kind"] == "single_channel"

    rec = res.to_record()
    assert rec["diagnostics"]["clipping_grounding"] == cg
    replayed = replay_run_record(rec)
    assert replayed["clipping_grounding"] == cg

    # Strict replay validation rejects unknown keys, invalid clip kinds, bools, out-of-range floats, and huge ints
    bad_extra = json.loads(json.dumps(rec))
    bad_extra["diagnostics"]["clipping_grounding"]["injected"] = 1
    with pytest.raises(ValueError, match="clipping_grounding"):
        replay_run_record(bad_extra)

    bad_kind = json.loads(json.dumps(rec))
    bad_kind["diagnostics"]["clipping_grounding"]["final_trial_clip_kind"] = "bogus"
    with pytest.raises(ValueError, match="final_trial_clip_kind"):
        replay_run_record(bad_kind)

    bad_bool = json.loads(json.dumps(rec))
    bad_bool["diagnostics"]["clipping_grounding"]["chromatic_only_trials"] = True
    with pytest.raises(ValueError, match="chromatic_only_trials"):
        replay_run_record(bad_bool)

    bad_pct = json.loads(json.dumps(rec))
    bad_pct["diagnostics"]["clipping_grounding"]["whole_white_percent"] = 101.5
    with pytest.raises(ValueError, match="whole_white_percent"):
        replay_run_record(bad_pct)

    bad_huge = json.loads(json.dumps(rec))
    bad_huge["diagnostics"]["clipping_grounding"]["neutral_blowout_trials"] = 10**400
    with pytest.raises(ValueError, match="neutral_blowout_trials"):
        replay_run_record(bad_huge)


def test_agent_runtime_curve_grounding_reflexion_backtrack_and_replay():
    from dataclasses import replace
    import numpy as np
    from photocoach.adjustments import render_edit
    from photocoach.agent_runtime import AgentRuntime, RunBudget, replay_run_record
    from photocoach.imaging import quantize_srgb

    store, state, _ = _make_request()
    state = replace(state, goal="Add crisp S-curve contrast without washed blacks.")
    lin_px = np.tile(np.linspace(0.02, 0.85, 64, dtype=np.float32), (64, 1))[:, :, None].repeat(3, axis=2)
    px = quantize_srgb(render_edit(lin_px, state.values))
    req = build_request(
        state,
        state,
        store.events,
        px,
        px,
        question="Shape a balanced tone curve while keeping blacks deep and crisp.",
        source_size=(64, 64),
    )
    wf = {
        "version": 1, "decision": "recommend", "objective": "Shape balanced crisp tone curve.",
        "findings": [{"region": "whole", "observation": "Full tonal ramp.", "interpretation": "Apply clean S-curve.", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Deep anchored blacks."}],
        "uncertainty": "Reduced preview.",
    }
    clean_pts = [[0.0, 0.0], [0.25, 0.22], [0.75, 0.78], [1.0, 1.0]]
    turns = [
        # Turn 1: non-monotonic curve -> hard blocked
        {"status": "completed", "output": [{"type": "function_call", "call_id": "c1", "name": "propose_and_preview_trial", "arguments": json.dumps({"actions": [{"operation": "set_curve", "points": [[0.0, 0.0], [0.30, 0.65], [0.60, 0.35], [1.0, 1.0]]}], "workflow": wf})}], "usage": {"input_tokens": 90, "output_tokens": 35}},
        # Turn 2: premature finalize right after failed non-monotonic trial -> stopped by verification_gate
        {"status": "completed", "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": json.dumps({"answer": "Done early.", "main_change": "Bad curve.", "reason": "N/A", "next_step_or_stop": "Stop.", "observe_and_stop_when": "Blacks.", "observed": "None.", "inferred": "None.", "preference": "None.", "actions": [{"operation": "set_curve", "points": clean_pts}], "workflow": wf})}]}], "usage": {"input_tokens": 95, "output_tokens": 45}},
        # Turn 3: washed_black candidate -> triggers reflexion guard (needs_repair=True, keeps tool loop open)
        {"status": "completed", "output": [{"type": "function_call", "call_id": "c2", "name": "propose_and_preview_trial", "arguments": json.dumps({"actions": [{"operation": "set_curve", "points": [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]]}], "workflow": wf})}], "usage": {"input_tokens": 110, "output_tokens": 40}},
        # Turn 4: clean anchored S-curve -> repairs washed_black and becomes best candidate in ledger
        {"status": "completed", "output": [{"type": "function_call", "call_id": "c3", "name": "propose_and_preview_trial", "arguments": json.dumps({"actions": [{"operation": "set_curve", "points": clean_pts}], "workflow": wf})}], "usage": {"input_tokens": 120, "output_tokens": 40}},
        # Turn 5: finalize with stale washed_black points -> runtime auto-backtracks to best Trial #3 (clean_pts)
        {"status": "completed", "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": json.dumps({"answer": "Anchored clean S-curve.", "main_change": "Balanced S-curve.", "reason": "Black point anchored cleanly at [0,0].", "next_step_or_stop": "Apply and stop.", "observe_and_stop_when": "Blacks crisp.", "observed": "Anchored shadows with crisp midtone ramp.", "inferred": "Balanced tone curve.", "preference": "Natural punch.", "actions": [{"operation": "set_curve", "points": [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]]}], "workflow": wf})}]}], "usage": {"input_tokens": 130, "output_tokens": 60}},
    ]
    idx = {"i": 0}

    def _transport(_cfg, _key, _payload, _cancel):
        doc = turns[min(idx["i"], len(turns) - 1)]
        idx["i"] += 1
        return 200, json.dumps(doc).encode()

    rt = AgentRuntime(
        api.ApiCoach(api.ApiConfig("https://api.openai.com/v1/responses", "gpt-4.1-mini", "responses"), "sk-test", transport=_transport),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=6, max_trial_renders=4),
    )
    res = rt.run(req, state=state, render_trial=lambda vals: quantize_srgb(render_edit(lin_px, vals)))
    assert idx["i"] == 5
    assert res.verification_gate["gate_rejections"] >= 1
    assert res.backtracked_trial is not None
    assert res.feedback.actions[0].new_value == tuple(tuple(p) for p in clean_pts)

    cg = res.curve_grounding
    assert cg["baseline_status"] == "identity"
    assert cg["curve_trials"] == 3
    assert cg["non_monotonic_trials"] == 1
    assert cg["washed_black_trials"] == 1
    assert cg["guard_triggered_trials"] >= 2
    assert cg["final_curve_status"] == "clean"
    assert cg["final_black_point_y"] == 0.0

    rec = res.to_record(req)
    assert rec["diagnostics"]["curve_grounding"] == cg
    replayed = replay_run_record(rec)
    assert replayed["curve_grounding"] == cg

    ref_spans = [s for s in res.spans if s.node == "reflect"]
    tr_spans = [s for s in res.spans if s.node == "trial_render"]
    fin_spans = [s for s in res.spans if s.node == "finalize"]
    assert any("rgb_curve" in (s.detail.get("params") or ()) for s in tr_spans)
    assert any(s.detail.get("curve_status") == "washed_black" for s in ref_spans)
    assert any(s.detail.get("curve_status") == "clean" for s in ref_spans)
    assert fin_spans and fin_spans[-1].detail["final_curve_status"] == "clean"

    for mut_fn, pat in (
        (lambda d: d["diagnostics"]["curve_grounding"].__setitem__("extra", 1), "curve_grounding"),
        (lambda d: d["diagnostics"]["curve_grounding"].__setitem__("final_curve_status", "bogus"), "final_curve_status"),
        (lambda d: d["diagnostics"]["curve_grounding"].__setitem__("curve_trials", True), "curve_trials"),
        (lambda d: d["diagnostics"]["curve_grounding"].__setitem__("curve_trials", -1), "curve_trials"),
        (lambda d: d["diagnostics"]["curve_grounding"].__setitem__("final_black_point_y", 1.5), "final_black_point_y"),
        (lambda d: d["diagnostics"]["curve_grounding"].__setitem__("final_midtone_max_slope", 10001.0), "final_midtone_max_slope"),
    ):
        bad = json.loads(json.dumps(rec))
        mut_fn(bad)
        with pytest.raises(ValueError, match=pat):
            replay_run_record(bad)


def test_round41_backtracked_trial_and_steering_finalize_replay_validation():
    from photocoach.coach_actions import build_candidate_refinement_context
    from photocoach.state import EditValues
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    store = StateStore()
    state = store.activate(Path(r"C:\Private\r41_bt.ARW"), "hash-r41-secret-bt")
    prev = np.full((64, 64, 3), 110, dtype=np.uint8)
    anchor = EditValues(exposure_ev=0.25, highlights=-0.20, vibrance=0.20)
    cand_ref = build_candidate_refinement_context(
        "protect_highlights", state.values, anchor, trial_index=1, candidate_score=89.0, candidate_can_apply=True,
    )
    req = build_request(
        state, state, store.events, prev, prev,
        question="Refine Trial 1 (89.0/100, valid): More nuanced highlights.",
        source_size=(64, 64),
        candidate_refinement=cand_ref,
    )

    def render_trial(values: EditValues) -> np.ndarray:
        # Drastic exposure push clips highlights (>255) on Turn 2 while Turn 1 stays clean
        val = int(np.clip(110.0 + values.exposure_ev * 220.0 + values.highlights * 10.0, 0, 255))
        return np.full((64, 64, 3), val, dtype=np.uint8)

    turn = 0

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.25},
                    {"operation": "set", "parameter": "highlights", "value": -0.35},
                    {"operation": "set", "parameter": "vibrance", "value": 0.20},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            # High-exposure Trial #2 triggers severe clipping penalty -> lower score than Trial #1 -> final_score_regressed
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.90},
                    {"operation": "set", "parameter": "highlights", "value": -0.35},
                    {"operation": "set", "parameter": "vibrance", "value": 0.20},
                ],
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        return 200, _final_response(
            "gemini",
            _final_json(
                actions=[
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.90},
                    {"operation": "set", "parameter": "highlights", "value": -0.35},
                    {"operation": "set", "parameter": "vibrance", "value": 0.20},
                ],
                workflow=_sample_workflow("recommend", "mean_luminance", "increase"),
            ),
        )

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=render_trial)

    assert res.backtracked_trial is not None
    assert res.backtracked_trial["from_trial_index"] == 2
    assert res.backtracked_trial["to_trial_index"] == 1
    assert res.backtracked_trial["reason"] == "final_score_regressed"
    assert res.candidate_refinement is not None and res.candidate_refinement["within_scope"] is True

    fin_spans = [s for s in res.spans if s.node == "finalize"]
    assert fin_spans
    fin_detail = fin_spans[-1].detail
    assert fin_detail["backtracked"] is True
    assert fin_detail["backtrack_from_trial_index"] == 2
    assert fin_detail["backtrack_to_trial_index"] == 1
    assert fin_detail["backtrack_reason"] == "final_score_regressed"
    assert fin_detail["candidate_refinement_has_proposal"] is True
    assert fin_detail["candidate_refinement_drift_count"] == 0

    rec = res.to_record(req)
    replayed = replay_run_record(rec)
    assert replayed["backtracked_trial"]["to_trial_index"] == 1
    diag_sum = summarize_trace_diagnostics(rec)
    assert summarize_trace_diagnostics(diag_sum) == diag_sum
    en_diag = format_run_diagnostics_text([diag_sum], zh=False)
    zh_diag = format_run_diagnostics_text([diag_sum], zh=True)
    assert "Candidate refinement:" in en_diag and "Trial backtrack:" in en_diag
    assert "候选微调：" in zh_diag and "试调回退：" in zh_diag
    assert "r41_bt" not in en_diag and "r41_bt" not in zh_diag

    for mut_fn, pat in (
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("extra", 1), "backtracked_trial"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_trial_index", True), "backtracked_trial.to_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_trial_index", 0), "backtracked_trial.to_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_trial_index", 33), "backtracked_trial.to_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("from_trial_index", False), "backtracked_trial.from_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("from_trial_index", 0), "backtracked_trial.from_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("from_trial_index", 33), "backtracked_trial.from_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("from_trial_index", 1), "backtracked_trial.from_trial_index"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_score", -0.5), "backtracked_trial.to_score"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_score", 101.0), "backtracked_trial.to_score"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_score", True), "backtracked_trial.to_score"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("to_score", float("nan")), "backtracked_trial.to_score"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("from_score", 105.0), "backtracked_trial.from_score"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("from_score", float("inf")), "backtracked_trial.from_score"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("reason", "bogus"), "backtracked_trial.reason"),
        (lambda d: d["diagnostics"]["backtracked_trial"].__setitem__("reason", ["final_blocked"]), "backtracked_trial.reason"),
    ):
        bad = json.loads(json.dumps(rec))
        mut_fn(bad)
        with pytest.raises(ValueError, match=pat):
            replay_run_record(bad)

    # Backward-compatible record omitting backtracked_trial.reason or backtracked_trial key
    compat_no_reason = json.loads(json.dumps(rec))
    compat_no_reason["diagnostics"]["backtracked_trial"].pop("reason", None)
    assert replay_run_record(compat_no_reason)["backtracked_trial"]["to_trial_index"] == 1
    compat_no_bt = json.loads(json.dumps(rec))
    compat_no_bt["diagnostics"].pop("backtracked_trial", None)
    assert replay_run_record(compat_no_bt)["backtracked_trial"] is None


def test_agent_runtime_shadow_grounding_reflexion_backtrack_and_replay():
    """Verify runtime shadow_grounding tracking across near-black, ROI crush, blue-hour recovery, and strict replay."""
    from photocoach.coach import validate_coach_roi
    from photocoach.state import EditValues
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    store = StateStore()
    store.activate(Path("C:/secret-dir/r43_shadow_" + ("q" * 32) + ".ARW"), "q" * 64)
    store.set_parameter("goal", "Moody blue-hour shadows without losing structure")
    state = store.current
    base_px = np.full((200, 200, 3), 90, dtype=np.uint8)
    roi = validate_coach_roi([0.45, 0.45, 0.55, 0.55])
    req = build_request(
        state, state, store.events, base_px, base_px,
        question="Keep blue-hour moody shadow tone rich without crushing texture.",
        roi=roi,
        source_size=(200, 200),
    )

    def render_trial(values: EditValues) -> np.ndarray:
        out = base_px.copy()
        if values.blacks <= -0.75:
            # Localized ROI blocked blacks (25% of ROI, 0.25% of whole)
            out[92:102, 92:102] = [0, 0, 0]
        elif values.blacks <= -0.40:
            # Widespread near-black collapse outside ROI (33.75% of whole -> exceeds 12% moody cap; all=0 stays 0%)
            out[10:85, 10:190] = [3, 4, 2]
        elif values.blacks <= -0.10:
            # Clean blue-hour single-channel chromatic shadow (R=0, G/B preserved)
            out[120:170, 20:180] = [0, 20, 64]
        return out

    turn = 0

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "blacks", "value": -0.45}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "blacks", "value": -0.80}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "blacks", "value": -0.15}],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        # Final answer regresses to blocked ROI trial -> runtime backtracks to Trial #3 (blue-hour single-channel)
        return 200, _final_response(
            "gemini",
            _final_json(
                actions=[{"operation": "set", "parameter": "blacks", "value": -0.80}],
                workflow=_sample_workflow("recommend", "visual", "visual"),
            ),
        )

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=8, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=render_trial)

    assert res.backtracked_trial is not None and res.backtracked_trial["to_trial_index"] == 3
    sh = res.shadow_grounding
    assert sh is not None
    assert sh["whole_shadow_kind"] == "none"
    assert sh["whole_shadow_tone"] == "neutral"
    assert sh["roi_shadow_kind"] == "none"
    assert sh["final_trial_shadow_kind"] == "single_channel_shadow"
    assert sh["final_trial_shadow_tone"] == "cool_blue_hour"
    assert sh["near_black_crush_trials"] == 1
    assert sh["blocked_black_trials"] == 1
    assert sh["roi_shadow_crush_trials"] == 1
    assert sh["chromatic_shadow_only_trials"] == 1
    assert sh["moody_intent_trials"] == 1

    obs_spans = [s for s in res.spans if s.node == "observe"]
    ref_spans = [s for s in res.spans if s.node == "reflect"]
    fin_spans = [s for s in res.spans if s.node == "finalize"]
    assert obs_spans and obs_spans[0].detail["shadow_crush_kind"] == "none"
    assert len(ref_spans) >= 3
    assert ref_spans[0].detail["shadow_crush_kind"] == "near_black_crush"
    assert ref_spans[0].detail["shadow_guard_triggered"] is True
    assert ref_spans[1].detail["roi_shadow_crush_kind"] == "blocked_blacks"
    assert ref_spans[2].detail["chromatic_shadow_only"] is True
    assert fin_spans and fin_spans[-1].detail["final_trial_shadow_kind"] == "single_channel_shadow"
    assert fin_spans[-1].detail["final_trial_shadow_tone"] == "cool_blue_hour"

    rec = res.to_record(req)
    replayed = replay_run_record(rec)
    assert replayed["shadow_grounding"] == sh
    diag_sum = summarize_trace_diagnostics(rec)
    assert summarize_trace_diagnostics(diag_sum) == diag_sum
    en_diag = format_run_diagnostics_text([diag_sum], zh=False)
    zh_diag = format_run_diagnostics_text([diag_sum], zh=True)
    assert "Shadow grounding:" in en_diag and "final=single_channel_shadow [cool_blue_hour]" in en_diag
    assert "暗部死黑核验：" in zh_diag and "终版=单通道彩色暗部[蓝调冷色]" in zh_diag
    assert "r43_shadow_" not in en_diag and "q" * 32 not in zh_diag

    for mut_fn, pat in (
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("extra", 1), "shadow_grounding"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("whole_shadow_kind", "bogus"), "shadow_grounding.whole_shadow_kind"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("whole_shadow_tone", "purple"), "shadow_grounding.whole_shadow_tone"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("roi_shadow_kind", "bogus"), "shadow_grounding.roi_shadow_kind"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("final_trial_shadow_kind", "bad"), "shadow_grounding.final_trial_shadow_kind"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("roi_shadow_tone", "red"), "shadow_grounding.roi_shadow_tone"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("final_trial_shadow_tone", "blue"), "shadow_grounding.final_trial_shadow_tone"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("whole_black_percent", 101.0), "shadow_grounding.whole_black_percent"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("roi_all_near_black_percent", -0.5), "shadow_grounding.roi_all_near_black_percent"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("chromatic_shadow_only_trials", True), "shadow_grounding.chromatic_shadow_only_trials"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("blocked_black_trials", -1), "shadow_grounding.blocked_black_trials"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("near_black_crush_trials", 10**400), "shadow_grounding.near_black_crush_trials"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("whole_shadow_kind", ["blocked_blacks"]), "shadow_grounding.whole_shadow_kind"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("roi_shadow_tone", {}), "shadow_grounding.roi_shadow_tone"),
        (lambda d: d["diagnostics"]["shadow_grounding"].__setitem__("whole_black_percent", float("nan")), "shadow_grounding.whole_black_percent"),
    ):
        bad = json.loads(json.dumps(rec))
        mut_fn(bad)
        with pytest.raises(ValueError, match=pat):
            replay_run_record(bad)

    legacy_rec = json.loads(json.dumps(rec))
    legacy_rec["diagnostics"].pop("shadow_grounding", None)
    assert replay_run_record(legacy_rec)["shadow_grounding"] is None


def test_agent_runtime_color_balance_grounding_replay_and_telemetry():
    """Verify color_balance_grounding spans, zero-noise EN/ZH diagnostics, and strict replay_run_record checks."""
    from dataclasses import replace
    from photocoach.adjustments import render_edit
    from photocoach.agent_runtime import AgentRuntime, RunBudget, replay_run_record
    from photocoach.coach import validate_coach_roi
    from photocoach.imaging import quantize_srgb
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    store = StateStore()
    state = store.activate(Path(r"C:\Private\r44_cb_" + ("z" * 32) + ".ARW"), "z" * 64, base_rendering="natural_v1")
    state = replace(state, goal="Preserve portrait skin tones while adding subtle shadow mood.")
    lin = np.full((120, 160, 3), (0.14, 0.14, 0.14), dtype=np.float32)
    lin[36:84, 48:112] = (0.38, 0.20, 0.13)
    px = quantize_srgb(render_edit(lin, state.values))
    roi = validate_coach_roi([0.3, 0.3, 0.7, 0.7])
    req = build_request(state, state, store.events, px, px,
                        question="Keep skin tones natural and avoid WB/grading conflict.", roi=roi, source_size=(160, 120))

    def _render_trial(ev):
        src = lin
        if ev.raw_options.wb_mode == "custom":
            r_g, g_g, b_g = ev.raw_options.wb_gains
            src = (lin * np.array([r_g / g_g, 1.0, b_g / g_g], dtype=np.float32)).astype(np.float32)
        return quantize_srgb(render_edit(src, ev))

    turn = 0

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set_wb", "mode": "custom", "gains": [1.30, 1.0, 0.74]},
                    {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 195.0},
                    {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.42},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215.0},
                    {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
                    {"operation": "set", "parameter": "color_grading.blend", "value": 0.30},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        # Regress back to conflicting trial -> runtime auto-backtracks to Trial #2
        return 200, _final_response("gemini", _final_json(
            actions=[
                {"operation": "set_wb", "mode": "custom", "gains": [1.30, 1.0, 0.74]},
                {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 195.0},
                {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.42},
            ],
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=_render_trial)

    assert res.backtracked_trial is not None and res.backtracked_trial["to_trial_index"] == 2
    cb = res.color_balance_grounding
    assert cb is not None
    assert cb["wb_conflict_trials"] == 1
    assert cb["skin_shift_trials"] == 1
    assert cb["final_trial_balance_kind"] == "split_tone_clean"

    ref_spans = [s for s in res.spans if s.node == "reflect"]
    fin_spans = [s for s in res.spans if s.node == "finalize"]
    assert ref_spans[0].detail["color_balance_guard_triggered"] is True
    assert fin_spans and fin_spans[-1].detail["final_trial_balance_kind"] == "split_tone_clean"

    rec = res.to_record(req)
    assert replay_run_record(rec)["color_balance_grounding"] == cb
    diag_sum = summarize_trace_diagnostics(rec)
    assert summarize_trace_diagnostics(diag_sum) == diag_sum
    en_diag = format_run_diagnostics_text([diag_sum], zh=False)
    zh_diag = format_run_diagnostics_text([diag_sum], zh=True)
    assert "Color balance:" in en_diag and "final=split_tone_clean" in en_diag
    assert "色彩平衡核验：" in zh_diag and "终版=分离色调正常" in zh_diag
    assert "r44_cb_" not in en_diag and "z" * 32 not in zh_diag

    for mut_fn, pat in (
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("extra", 1), "color_balance_grounding"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("whole_balance_kind", "bogus"), "color_balance_grounding.whole_balance_kind"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("whole_dominant_cast", "purple"), "color_balance_grounding.whole_dominant_cast"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("roi_balance_kind", ["split_tone_clean"]), "color_balance_grounding.roi_balance_kind"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("final_trial_dominant_cast", {}), "color_balance_grounding.final_trial_dominant_cast"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("whole_midtone_chroma", 301.0), "color_balance_grounding.whole_midtone_chroma"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("whole_neutral_chroma", float("nan")), "color_balance_grounding.whole_neutral_chroma"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("wb_conflict_trials", True), "color_balance_grounding.wb_conflict_trials"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("skin_shift_trials", -1), "color_balance_grounding.skin_shift_trials"),
        (lambda d: d["diagnostics"]["color_balance_grounding"].__setitem__("creative_grade_trials", 10**400), "color_balance_grounding.creative_grade_trials"),
    ):
        bad = json.loads(json.dumps(rec))
        mut_fn(bad)
        with pytest.raises(ValueError, match=pat):
            replay_run_record(bad)

    legacy_rec = json.loads(json.dumps(rec))
    legacy_rec["diagnostics"].pop("color_balance_grounding", None)
    assert replay_run_record(legacy_rec)["color_balance_grounding"] is None


def test_agent_runtime_turn2_budget_exhausted_without_trial_raises_budget_exceeded(tmp_path):
    from photocoach.budget import BudgetExceeded, SessionBudget

    store = StateStore()
    state = store.activate(tmp_path / "r45_budget.ARW", "b" * 64)
    px = np.full((64, 64, 3), 100, dtype=np.uint8)
    req = build_request(state, state, [], px, px, question="Analyze color zones and lift exposure.")

    def transport(cfg, key, payload_bytes, cancel):
        return 200, _tool_response("gemini", "analyze_color_zones", {"region": "whole"})

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    budget = SessionBudget(call_limit=1)
    rt = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_trial_renders=2),
        session_budget=budget,
    )
    with pytest.raises(BudgetExceeded, match="Session request limit reached") as exc_info:
        rt.run(req, state=state)
    assert budget.attempts == 1
    tr = exc_info.value.trace_record
    assert isinstance(tr, dict)
    assert tr["decision"] == "aborted"
    assert tr["can_apply"] is False
    assert tr["aborted_reason"] == "Session request limit reached (failed and in-flight calls count)."
    assert any(s["node"] == "abort" and s["name"] == "budget_exhausted" for s in tr["spans"])
    replayed = replay_run_record(tr)
    assert replayed["valid"] is True
    assert "abort" in replayed["nodes"]
    assert len(replayed["nodes"]) == len(tr["spans"])


def test_agent_runtime_cancelled_run_attaches_no_abort_trace(tmp_path):
    store = StateStore()
    state = store.activate(tmp_path / "r49_cancel.ARW", "e" * 64)
    px = np.full((64, 64, 3), 90, dtype=np.uint8)
    req = build_request(state, state, [], px, px, question="Analyze exposure.")
    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    cancel_ev = threading.Event()
    cancel_ev.set()

    rt = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=lambda *a: (500, b"{}")),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=2, max_trial_renders=1),
        session_budget=SessionBudget(call_limit=2),
    )
    with pytest.raises(api.ApiError) as cancel_exc:
        rt.run(req, state=state, cancel=cancel_ev)
    assert cancel_exc.value.code == "cancelled"
    assert getattr(cancel_exc.value, "trace_record", None) is None

    def transport_cancelled(cfg_, key_, payload_, cancel_):
        raise api.ApiError("cancelled")

    rt2 = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport_cancelled),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=2, max_trial_renders=1),
        session_budget=SessionBudget(call_limit=2),
    )
    with pytest.raises(api.ApiError) as api_cancel:
        rt2.run(req, state=state)
    assert api_cancel.value.code == "cancelled"
    assert getattr(api_cancel.value, "trace_record", None) is None


def test_agent_runtime_turn1_budget_and_non_recoverable_api_error_attach_sanitized_trace(tmp_path):
    from photocoach.budget import BudgetExceeded, SessionBudget
    from photocoach.telemetry import format_run_diagnostics_html, format_run_diagnostics_text, summarize_trace_diagnostics

    store = StateStore()
    state = store.activate(tmp_path / "r49_abort_trace.ARW", "a" * 64)
    px = np.full((64, 64, 3), 90, dtype=np.uint8)
    req = build_request(state, state, [], px, px, question="Analyze highlights carefully.")
    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")

    # Turn-1 BudgetExceeded wrapped as ApiError("rate_limit") keeps sanitized trace_record on __cause__
    exhausted = SessionBudget(call_limit=0)
    rt_budget = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=lambda *a: (500, b"{}")),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=2, max_trial_renders=1),
        session_budget=exhausted,
    )
    with pytest.raises(api.ApiError) as budget_exc:
        rt_budget.run(req, state=state)
    assert isinstance(budget_exc.value.__cause__, BudgetExceeded)
    b_rec = budget_exc.value.__cause__.trace_record
    assert isinstance(b_rec, dict) and b_rec["decision"] == "aborted"
    assert any(s["node"] == "abort" and s["name"] == "budget_exhausted" for s in b_rec["spans"])
    assert replay_run_record(b_rec)["valid"] is True
    assert "abort" in replay_run_record(b_rec)["nodes"]
    b_sum = summarize_trace_diagnostics(b_rec)
    assert "Stopped early (Not completed)" in format_run_diagnostics_text([b_sum], zh=False)
    assert "提前中止（未完成）" in format_run_diagnostics_text([b_sum], zh=True)
    assert "当前会话请求次数已达上限" in format_run_diagnostics_text([b_sum], zh=True)
    assert "Session request limit reached" not in format_run_diagnostics_text([b_sum], zh=True)
    assert "#f08b8b" in format_run_diagnostics_html([b_sum], zh=False)

    # Non-recoverable ApiError("authentication") attaches sanitized aborted trace_record
    def auth_fail(cfg_, key_, payload_, cancel_):
        return 401, b"{}"

    rt_auth = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=auth_fail),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=2, max_trial_renders=1),
        session_budget=SessionBudget(call_limit=3),
    )
    with pytest.raises(api.ApiError) as auth_exc:
        rt_auth.run(req, state=state)
    assert auth_exc.value.code == "authentication"
    a_rec = auth_exc.value.trace_record
    assert isinstance(a_rec, dict) and a_rec["decision"] == "aborted"
    assert any(s["node"] == "abort" and s["name"] == "turn_1_authentication" for s in a_rec["spans"])
    assert replay_run_record(a_rec)["valid"] is True

    # Unrecoverable final invalid_response (no abort span yet) attaches sanitized abort trace
    prose_turn = 0

    def prose_only(cfg_, key_, payload_, cancel_):
        nonlocal prose_turn
        prose_turn += 1
        if prose_turn == 1:
            return 200, _tool_response("gemini", "analyze_color_zones", {"region": "whole"})
        return 200, json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "plain prose only"}]}}]}).encode()

    rt_invalid = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=prose_only),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=2, max_trial_renders=1),
        session_budget=SessionBudget(call_limit=4),
    )
    with pytest.raises(api.ApiError) as inv_exc:
        rt_invalid.run(req, state=state)
    assert inv_exc.value.code == "invalid_response"
    i_rec = inv_exc.value.trace_record
    assert isinstance(i_rec, dict) and i_rec["decision"] == "aborted"
    assert any(s["node"] == "abort" and s["name"] in ("invalid_response", "turn_2_invalid_response") for s in i_rec["spans"])
    assert replay_run_record(i_rec)["valid"] is True


def test_agent_runtime_mask_stack_grounding_tracking_and_replay_validation():
    from photocoach.adjustments import render_edit
    from photocoach.coach import validate_coach_roi
    from photocoach.gradients import RenderGeometry
    from photocoach.imaging import quantize_srgb
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    def _render_spatial(lin: np.ndarray, ev) -> np.ndarray:
        h, w = lin.shape[:2]
        geom = RenderGeometry.full((w, h), ev.composition, (w, h), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    store = StateStore()
    store.activate(Path(r"C:\Private\r46_ms_" + ("m" * 32) + ".ARW"), "m" * 64, base_rendering="natural_v1")
    store.set_parameter("goal", "Relight subject on dark backdrop cleanly without spill or overfill.")
    state = store.current
    lin = np.full((140, 210, 3), (0.018, 0.020, 0.024), dtype=np.float32)
    lin[42:98, 76:134] = (0.17, 0.145, 0.125)
    px = _render_spatial(lin, state.values)
    roi = validate_coach_roi([0.30, 0.22, 0.70, 0.78])
    req = build_request(state, state, store.events, px, px,
                        question="Relight the subject without spilling onto dark backdrop.", roi=roi, source_size=(210, 140))

    turn = 0

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{
                    "operation": "create_mask", "kind": "radial", "name": "Unisolated Key",
                    "start": [0.16, 0.10], "end": [0.84, 0.90],
                    "exposure_ev": 0.95, "warmth": 0.28, "highlights": 0.08, "shadows": 0.50,
                    "inverted": False, "angle": 0.0, "feather": 0.72,
                    "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
                }],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{
                    "operation": "create_mask", "kind": "radial", "name": "Isolated Subject Key",
                    "start": [0.16, 0.10], "end": [0.84, 0.90],
                    "exposure_ev": 0.45, "warmth": 0.10, "highlights": 0.05, "shadows": 0.22,
                    "inverted": False, "angle": 0.0, "feather": 0.82,
                    "luma_min": 0.28, "luma_max": 1.0, "luma_feather": 0.06, "edge_aware": True,
                }],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        # Finalize pointing at Trial #2 directly
        return 200, _final_response("gemini", _final_json(
            actions=[{
                "operation": "create_mask", "kind": "radial", "name": "Isolated Subject Key",
                "start": [0.16, 0.10], "end": [0.84, 0.90],
                "exposure_ev": 0.45, "warmth": 0.10, "highlights": 0.05, "shadows": 0.22,
                "inverted": False, "angle": 0.0, "feather": 0.82,
                "luma_min": 0.28, "luma_max": 1.0, "luma_feather": 0.06, "edge_aware": True,
            }],
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=lambda ev: _render_spatial(lin, ev))

    ms = res.mask_stack_grounding
    assert ms is not None
    assert ms["backdrop_bleed_trials"] == 1
    assert ms["isolated_stack_trials"] == 1
    assert ms["final_stack_kind"] == "isolated_stack"
    assert ms["final_active_masks"] == 1

    ref_spans = [s for s in res.spans if s.node == "reflect"]
    fin_spans = [s for s in res.spans if s.node == "finalize"]
    assert ref_spans[0].detail["mask_guard_triggered"] is True
    assert fin_spans and fin_spans[-1].detail["final_stack_kind"] == "isolated_stack"

    rec = res.to_record(req)
    assert replay_run_record(rec)["mask_stack_grounding"] == ms
    diag_sum = summarize_trace_diagnostics(rec)
    assert summarize_trace_diagnostics(diag_sum) == diag_sum
    en_diag = format_run_diagnostics_text([diag_sum], zh=False)
    zh_diag = format_run_diagnostics_text([diag_sum], zh=True)
    assert "Mask stack:" in en_diag and "final=isolated_stack" in en_diag
    assert "局部蒙版核验：" in zh_diag and "终版=隔离保护组合" in zh_diag
    assert "r46_ms_" not in en_diag and "m" * 32 not in zh_diag

    # Zero-noise omission when a run has no active masks anywhere
    st_plain = store.activate(Path("plain.ARW"), "p" * 64)
    px_plain = np.full((64, 64, 3), 120, dtype=np.uint8)
    req_plain = build_request(st_plain, st_plain, [], px_plain, px_plain, question="Check tone.")
    t_plain = 0

    def plain_transport(cfg, key, payload_bytes, cancel):
        nonlocal t_plain
        t_plain += 1
        if t_plain == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.25}],
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=[{"operation": "set", "parameter": "exposure_ev", "value": 0.25}],
            workflow=_sample_workflow("recommend", "mean_luminance", "increase"),
        ))

    res_plain = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=plain_transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=4, max_tool_calls=4, max_trial_renders=2),
    ).run(req_plain, state=st_plain, render_trial=lambda ev: quantize_srgb(render_edit(np.full((64, 64, 3), 0.14, dtype=np.float32), ev)))
    assert res_plain.mask_stack_grounding is not None
    assert res_plain.mask_stack_grounding["baseline_stack_kind"] == "none"
    assert res_plain.mask_stack_grounding["mask_trials"] == 0
    assert "mask_stack_kind" not in [s for s in res_plain.spans if s.node == "finalize"][-1].detail
    assert "Mask stack:" not in format_run_diagnostics_text([summarize_trace_diagnostics(res_plain.to_record(req_plain))], zh=False)

    # Hostile / malformed replay validation
    for mut_fn, pat in (
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("extra", 1), "mask_stack_grounding"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("baseline_stack_kind", "bogus"), "mask_stack_grounding.baseline_stack_kind"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("final_stack_kind", ["isolated_stack"]), "mask_stack_grounding.final_stack_kind"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("final_backdrop_bleed_kind", "neon"), "mask_stack_grounding.final_backdrop_bleed_kind"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("final_active_masks", 5), "mask_stack_grounding.final_active_masks"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("baseline_active_masks", True), "mask_stack_grounding.baseline_active_masks"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("final_peak_ev", 13.5), "mask_stack_grounding.final_peak_ev"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("baseline_overlap_percent", float("nan")), "mask_stack_grounding.baseline_overlap_percent"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("backdrop_bleed_trials", -1), "mask_stack_grounding.backdrop_bleed_trials"),
        (lambda d: d["diagnostics"]["mask_stack_grounding"].__setitem__("stack_overfill_trials", 10**400), "mask_stack_grounding.stack_overfill_trials"),
    ):
        bad = json.loads(json.dumps(rec))
        mut_fn(bad)
        with pytest.raises(ValueError, match=pat):
            replay_run_record(bad)

    legacy_rec = json.loads(json.dumps(rec))
    legacy_rec["diagnostics"].pop("mask_stack_grounding", None)
    assert replay_run_record(legacy_rec)["mask_stack_grounding"] is None


def test_runtime_action_conflict_recovery_partial_reedit_and_convergence():
    lin = np.full((64, 96, 3), 0.10, dtype=np.float32)
    lin.setflags(write=False)
    px = quantize_srgb(render_edit(lin, StateStore().activate(Path("tmp.ARW"), "tmp").values))

    store = StateStore()
    state = store.activate(Path("mac-rt.ARW"), "hash-mac-rt")
    req = build_request(state, state, store.events, px, px, question="Build a balanced multi-control edit.", source_size=(96, 64))

    pass1 = [
        {"operation": "set", "parameter": "exposure_ev", "value": 0.45},
        {"operation": "set", "parameter": "highlights", "value": -0.20},
        {"operation": "set", "parameter": "shadows", "value": 0.30},
    ]
    partial = [
        {"operation": "set", "parameter": "contrast", "value": 0.15},
        {"operation": "set", "parameter": "vibrance", "value": 0.18},
        {"operation": "set", "parameter": "blacks", "value": -0.08},
    ]
    merged = pass1 + partial
    micro = [{"operation": "set", "parameter": "exposure_ev", "value": 0.47}] + merged[1:]

    turn = 0
    seen_payloads: list[dict] = []

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        seen_payloads.append(json.loads(payload_bytes.decode("utf-8")))
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [
                    {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
                    {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
                ],
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": pass1, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": partial, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 4:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": merged, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 5:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": micro, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=micro, workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=6, max_tool_calls=8, max_trial_renders=5, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=lambda ev: quantize_srgb(render_edit(lin, ev)))

    assert res.turns_used == 6 and res.trial_renders_used == 4
    rec = res.to_record(req)
    replayed = replay_run_record(rec)
    fr = replayed["fault_recovery"]
    assert fr["action_conflicts_blocked"] == 1
    assert "exposure_curve_conflict" in fr["action_conflict_kinds"]
    assert fr["partial_reedit_drops"] == 1
    assert fr["reedit_convergences"] == 1
    assert fr["forced_final_reason"] == "reedit_converged"
    assert any(s.node == "reflect" and s.name == "reedit_converged" for s in res.spans)

    # Confirm baseline reminder surfaced on Turn 4 and retry guidance surfaced on Turn 2.
    t2_blob = json.dumps(seen_payloads[1])
    t4_blob = json.dumps(seen_payloads[3])
    assert "action_conflict" in t2_blob and "exposure_curve_conflict" in t2_blob
    assert "dropped_prior_edits" in t4_blob and "from baseline" in t4_blob

    # Strict replay validation for new Round 50 fields + legacy compatibility.
    for mut_fn, pat in (
        (lambda d: d["diagnostics"]["fault_recovery"].__setitem__("action_conflicts_blocked", True), "action_conflicts_blocked"),
        (lambda d: d["diagnostics"]["fault_recovery"].__setitem__("action_conflicts_blocked", -1), "action_conflicts_blocked"),
        (lambda d: d["diagnostics"]["fault_recovery"].__setitem__("partial_reedit_drops", 10**400), "partial_reedit_drops"),
        (lambda d: d["diagnostics"]["fault_recovery"].__setitem__("reedit_convergences", "1"), "reedit_convergences"),
        (lambda d: d["diagnostics"]["fault_recovery"].__setitem__("action_conflict_kinds", ["bogus_code"]), "action_conflict_kinds"),
        (lambda d: d["diagnostics"]["fault_recovery"].__setitem__("action_conflict_kinds", ["no_op_mask"] * 17), "action_conflict_kinds"),
    ):
        bad = json.loads(json.dumps(rec))
        mut_fn(bad)
        with pytest.raises(ValueError, match=pat):
            replay_run_record(bad)

    legacy = json.loads(json.dumps(rec))
    for k in ("action_conflicts_blocked", "action_conflict_kinds", "partial_reedit_drops", "reedit_convergences"):
        legacy["diagnostics"]["fault_recovery"].pop(k, None)
    assert replay_run_record(legacy)["valid"] is True

    # Review regressions: duplicate action_conflict_kinds rejected, hue flip != converged,
    # and restored_controls exemption does NOT mask overshoots or sign flips.
    dup = json.loads(json.dumps(rec))
    dup["diagnostics"]["fault_recovery"]["action_conflict_kinds"] = ["no_op_mask", "no_op_mask"]
    with pytest.raises(ValueError, match="action_conflict_kinds"):
        replay_run_record(dup)

    from photocoach.agent_runtime import (
        _assess_reedit_convergence,
        _detect_trial_oscillation,
        _extract_non_numeric_signature,
    )
    from photocoach.coach_actions import resolve_actions

    base_ev = StateStore().activate(Path("hue.ARW"), "hash-hue").values
    warm_act, = resolve_actions([
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 30.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.20},
    ], base_ev)
    cool_act, = resolve_actions([
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 210.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.20},
    ], base_ev)
    conv_hue = _assess_reedit_convergence(
        prev_paths={"color_grading.shadows.hue", "color_grading.shadows.saturation"},
        prev_groups={"color"},
        prev_params={"color_grading.shadows.saturation": 0.20},
        prev_non_numeric=_extract_non_numeric_signature((warm_act,)),
        prev_clean=True,
        curr_paths={"color_grading.shadows.hue", "color_grading.shadows.saturation"},
        curr_groups={"color"},
        curr_params={"color_grading.shadows.saturation": 0.20},
        curr_non_numeric=_extract_non_numeric_signature((cool_act,)),
        current_can_apply=True,
        current_clean=True,
        needs_repair=False,
        osc_info=None,
        comparison={"score_delta": 0.0},
        turn=2,
        max_turns=5,
        trials_used=2,
        max_trials=4,
    )
    assert conv_hue["state"] == "progressing" and conv_hue["should_finalize"] is False

    # Overshoot (0.5 -> omitted -> 1.5 / 0.8) must still flag sign_reversal; exact restore (0.5) is exempted;
    # monotonic downward shift (0.5 -> omitted -> -0.5) has d1*d2 > 0 so is not a sign reversal.
    assert _detect_trial_oscillation(
        [("t1",), ("t2",)],
        [{"exposure_ev": 0.5}, {"contrast": 0.1}],
        ("t3",),
        {"exposure_ev": 1.5, "contrast": 0.1},
        baseline_params={"exposure_ev": 0.0, "contrast": 0.0},
        restored_controls=frozenset({"exposure_ev"}),
        current_can_apply=True,
        is_best=True,
    ) is not None
    assert _detect_trial_oscillation(
        [("t1",), ("t2",)],
        [{"exposure_ev": 0.5}, {"contrast": 0.1}],
        ("t3",),
        {"exposure_ev": 0.8, "contrast": 0.1},
        baseline_params={"exposure_ev": 0.0, "contrast": 0.0},
        restored_controls=frozenset({"exposure_ev"}),
        current_can_apply=True,
        is_best=True,
    ) is not None
    assert _detect_trial_oscillation(
        [("t1",), ("t2",)],
        [{"exposure_ev": 0.5}, {"contrast": 0.1}],
        ("t3",),
        {"exposure_ev": -0.5, "contrast": 0.1},
        baseline_params={"exposure_ev": 0.0, "contrast": 0.0},
        restored_controls=frozenset({"exposure_ev"}),
        current_can_apply=True,
        is_best=True,
    ) is None
    assert _detect_trial_oscillation(
        [("t1",), ("t2",)],
        [{"exposure_ev": 0.5}, {"contrast": 0.1}],
        ("t3",),
        {"exposure_ev": 0.5, "contrast": 0.1},
        baseline_params={"exposure_ev": 0.0, "contrast": 0.0},
        restored_controls=frozenset({"exposure_ev"}),
        current_can_apply=True,
        is_best=True,
    ) is None


def test_agent_runtime_module_split_reexports_dag_purity_and_line_cap():
    import ast
    import itertools
    from pathlib import Path
    import re
    import subprocess
    import sys
    import typing

    from photocoach import (
        agent_runtime,
        agent_runtime_diagnostics,
        agent_runtime_grounding,
    )

    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "photocoach"
    split_mods = (
        agent_runtime_grounding,
        agent_runtime_diagnostics,
        agent_runtime,
    )
    for mod in split_mods:
        fname = f"{mod.__name__.rsplit('.', 1)[-1]}.py"
        text = (pkg_dir / fname).read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 2000, f"{fname} exceeds 2,000-line soft cap ({len(text.splitlines())})"
        assert not re.search(r"#\s*noqa\b", text, re.I), f"{fname} must not contain noqa comments"
        assert not re.search(r"\btype\s*:\s*ignore\b", text, re.I), f"{fname} must not contain type: ignore comments"

    seen_defs: dict[str, str] = {}
    for mod in split_mods:
        mod_short = mod.__name__.rsplit(".", 1)[-1]
        tree = ast.parse((pkg_dir / f"{mod_short}.py").read_text(encoding="utf-8"), filename=f"{mod_short}.py")
        for node in tree.body:
            names: list[str] = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            for name in names:
                assert name not in seen_defs, f"duplicate definition {name} in {seen_defs[name]} and {mod_short}"
                seen_defs[name] = mod_short
                if mod is not agent_runtime and not name.startswith("_"):
                    assert hasattr(agent_runtime, name), f"agent_runtime missing re-export {name}"
                    assert getattr(agent_runtime, name) is getattr(mod, name), f"identity mismatch for {name}"
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                typing.get_type_hints(getattr(mod, node.name))

    compat_priv_owners = {
        "_VALID_BACKTRACK_REASONS": agent_runtime_diagnostics,
        "_actions_signature": agent_runtime_diagnostics,
        "_assess_reedit_convergence": agent_runtime_diagnostics,
        "_baseline_numeric_params": agent_runtime_diagnostics,
        "_canonical_tool_call_key": agent_runtime_diagnostics,
        "_detect_trial_oscillation": agent_runtime_diagnostics,
        "_extract_action_control_paths": agent_runtime_diagnostics,
        "_extract_non_numeric_signature": agent_runtime_diagnostics,
        "_extract_numeric_trial_params": agent_runtime_diagnostics,
        "_oscillation_eps": agent_runtime_diagnostics,
        "_replay_bounded_float": agent_runtime_diagnostics,
        "_summarize_tool_call": agent_runtime_diagnostics,
        "_summarize_turn_diagnostics": agent_runtime_diagnostics,
    }
    for compat_priv, owner_mod in compat_priv_owners.items():
        assert getattr(agent_runtime, compat_priv) is getattr(owner_mod, compat_priv)

    ui_forbidden = {
        "PySide6", "histogram", "app", "workspace_ui", "coach_view",
        "preview_view", "theme", "batch_ui", "importlib",
    }
    forbidden_by_file = {
        "agent_runtime_grounding.py": ui_forbidden | {
            "i18n", "telemetry", "agent_runtime", "agent_runtime_diagnostics",
            "agent_tools", "agent_memory", "api_coach",
        },
        "agent_runtime_diagnostics.py": ui_forbidden | {
            "i18n", "agent_runtime", "agent_runtime_grounding", "coach_agent", "api_coach",
        },
        "agent_runtime.py": ui_forbidden,
    }
    for fname, forbidden in forbidden_by_file.items():
        tree = ast.parse((pkg_dir / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                parts = set((node.module or "").split("."))
                names = {alias.name for alias in node.names}
                assert not (parts & forbidden), f"{fname} illegally imports from {node.module}"
                assert not (names & forbidden), f"{fname} illegally imports {sorted(names & forbidden)} from {node.module}"
                if (node.module or "").split(".")[-1] == "telemetry":
                    bad_priv = [alias.name for alias in node.names if alias.name.startswith("_VALID_")]
                    assert not bad_priv, f"{fname} imports private {bad_priv} from telemetry"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (set(alias.name.split(".")) & forbidden), f"{fname} illegally imports {alias.name}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__import__":
                raise AssertionError(f"{fname} must not call __import__")

    mod_names = ("photocoach.agent_runtime_grounding", "photocoach.agent_runtime_diagnostics", "photocoach.agent_runtime")
    for order in itertools.permutations(mod_names):
        stmt = "; ".join(f"import {name}" for name in order)
        proc = subprocess.run([sys.executable, "-c", stmt], capture_output=True, text=True, check=False, timeout=15)
        assert proc.returncode == 0, f"cold import order {order} failed: {proc.stderr}"


@pytest.mark.parametrize("bad", ["corrupt", "NaN", float("inf"), float("-inf"), True, 10**500])
def test_grounding_invalid_baselines_are_finite_and_symmetric(bad):
    from dataclasses import asdict
    from photocoach.agent_runtime_grounding import GroundingRunTracker

    hist = {
        "white_percent": bad, "all_white_percent": "123.4", "black_percent": "-2.5",
        "any_channel_black_percent": "2.347", "all_near_black_percent": bad,
    }
    tracker = GroundingRunTracker.from_evidence({
        "histogram_clipping": hist, "roi_histogram_clipping": hist,
        "mask_stack": {"active_mask_count": float("inf"), "isolated_mask_count": True},
        "curve_diagnostics": {"black_point_y": bad},
    })
    for prefix in ("whole", "roi"):
        assert getattr(tracker, f"{prefix}_white_pct") == 0.0
        assert getattr(tracker, f"{prefix}_all_white_pct") == 100.0
        assert getattr(tracker, f"{prefix}_black_pct") == 0.0
        assert getattr(tracker, f"{prefix}_any_black_pct") == 2.35
        assert getattr(tracker, f"{prefix}_all_near_black_pct") == 0.0
    assert tracker.baseline_black_y == tracker.baseline_active_masks == tracker.baseline_isolated_masks == 0
    detail = {}
    tracker.populate_observe_detail(detail)
    json.dumps([asdict(tracker), detail], allow_nan=False)


def test_grounding_absent_or_invalid_blocks_and_empty_roi():
    from photocoach.agent_runtime_grounding import GroundingRunTracker

    tracker = GroundingRunTracker.from_evidence({
        "histogram_clipping": "unavailable", "roi_histogram_clipping": [1],
        "curve_diagnostics": 42, "mask_stack": ["unknown"],
        "color_balance": {"zones": {"midtones": "unavailable"}, "neutral_gray": True},
    })
    assert tracker == GroundingRunTracker.from_evidence({})
    assert tracker.roi_white_pct is None
    assert GroundingRunTracker.from_evidence({"roi_histogram_clipping": {}}).roi_white_pct == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "0.6", 10**500])
def test_grounding_ignores_non_numeric_or_nonfinite_trial_deltas(bad):
    from photocoach.agent_runtime_grounding import GroundingRunTracker

    tracker = GroundingRunTracker.from_evidence({})
    detail = {}
    tracker.record_trial({
        "all_channels_ceiling_delta": bad, "roi_clipping": {"all_channels_ceiling_delta": bad},
        "all_channels_floor_delta": bad, "all_channels_near_floor_delta": bad,
        "roi_shadow_crush": {"all_channels_floor_delta": bad, "all_channels_near_floor_delta": bad,
                             "after_all_near_black_percent": bad},
        "moody_shadow_intent": True,
    }, detail)
    assert tracker.neutral_blowout_trials == tracker.roi_blowout_trials == 0
    assert tracker.moody_intent_trials == tracker.roi_shadow_crush_trials == 0
    assert detail == {}
    tracker.record_trial({
        "all_channels_ceiling_delta": 0.010001, "roi_clipping": {"all_channels_ceiling_delta": 0.020001},
        "all_channels_floor_delta": 0.2, "roi_shadow_crush": {"all_channels_near_floor_delta": 0.08},
    }, detail)
    assert tracker.neutral_blowout_trials == tracker.roi_blowout_trials == tracker.roi_shadow_crush_trials == 1
    assert detail == {"all_channels_ceiling_delta": 0.01, "all_channels_floor_delta": 0.2}


def test_grounding_run_tracker_observe_trial_and_finalize_parity():
    from photocoach.agent_runtime import _values_after_actions
    from photocoach.agent_runtime_grounding import GroundingRunTracker
    from photocoach.coach_agent import AgentReport, TrialCandidate, TrialScore, parse_plan
    from photocoach.state import EditValues

    idle_tracker = GroundingRunTracker.from_evidence({
        "histogram_clipping": {"highlight_clip_kind": "bogus", "shadow_crush_kind": "bogus", "shadow_chromatic_tone": "bogus"},
        "curve_diagnostics": {"status": "bogus", "black_point_y": 2.0},
        "color_balance": {"color_balance_kind": "bogus", "dominant_cast": "bogus"},
        "mask_stack": {"mask_stack_kind": "bogus", "active_mask_count": 9, "peak_positive_ev": 0.4, "peak_negative_ev": -1.2},
    })
    assert idle_tracker.whole_clip_kind == "none"
    assert idle_tracker.whole_shadow_kind == "none"
    assert idle_tracker.whole_shadow_tone == "neutral"
    assert idle_tracker.baseline_curve_status == "identity"
    assert idle_tracker.baseline_black_y == 1.0
    assert idle_tracker.baseline_mid_slope == 1.0
    assert idle_tracker.baseline_active_masks == 4
    assert idle_tracker.baseline_peak_ev == -1.2
    assert idle_tracker.roi_clip_kind is None and idle_tracker.roi_balance_kind is None

    idle_obs: dict = {}
    idle_tracker.populate_observe_detail(idle_obs)
    assert "curve_status" not in idle_obs
    assert "roi_highlight_clip_kind" not in idle_obs
    assert "color_balance_kind" not in idle_obs
    assert "roi_balance_kind" not in idle_obs
    assert idle_obs["mask_stack_kind"] == "none" and idle_obs["active_mask_count"] == 4

    active_tracker = GroundingRunTracker.from_evidence({
        "histogram_clipping": {"highlight_clip_kind": "single_channel", "white_percent": 1.25, "all_white_percent": 0.0},
        "roi_histogram_clipping": {"highlight_clip_kind": "neutral_blowout", "white_percent": 3.0, "all_white_percent": 1.5, "shadow_crush_kind": "blocked_blacks", "shadow_chromatic_tone": "neutral", "black_percent": 2.0, "any_channel_black_percent": 2.5, "all_near_black_percent": 4.0},
        "curve_diagnostics": {"status": "washed_black", "black_point_y": 0.12, "midtone_max_slope": 1.6},
        "color_balance": {"color_balance_kind": "midtone_cast", "dominant_cast": "warm_amber", "zones": {"midtones": {"chroma": 12.5}}, "neutral_gray": {"chroma": 5.0}},
        "roi_color_balance": {"color_balance_kind": "skin_tone_shift", "dominant_cast": "green_cast"},
        "mask_stack": {"mask_stack_kind": "isolated_stack", "active_mask_count": 2, "isolated_mask_count": 2, "overlap_fraction": 0.25, "peak_positive_ev": 0.8},
    })
    active_obs: dict = {}
    active_tracker.populate_observe_detail(active_obs)
    assert active_obs["curve_status"] == "washed_black"
    assert active_obs["roi_highlight_clip_kind"] == "neutral_blowout"
    assert active_obs["roi_shadow_crush_kind"] == "blocked_blacks"
    assert active_obs["color_balance_kind"] == "midtone_cast"
    assert active_obs["roi_balance_kind"] == "skin_tone_shift"
    assert active_obs["mask_stack_kind"] == "isolated_stack" and active_obs["mask_overlap_percent"] == 25.0
    assert active_tracker.whole_white_pct == 1.25
    assert active_tracker.whole_all_white_pct == 0.0
    assert active_tracker.roi_white_pct == 3.0
    assert active_tracker.roi_all_white_pct == 1.5
    assert active_tracker.roi_black_pct == 2.0
    assert active_tracker.roi_any_black_pct == 2.5
    assert active_tracker.roi_all_near_black_pct == 4.0
    assert active_tracker.whole_midtone_chroma == 12.5
    assert active_tracker.whole_neutral_chroma == 5.0
    assert active_tracker.baseline_isolated_masks == 2

    ref_detail: dict = {}
    active_tracker.record_trial({
        "chromatic_ceiling_only": True,
        "highlight_clip_kind": "single_channel",
        "all_channels_ceiling_delta": 0.0,
        "moody_shadow_intent": True,
        "chromatic_shadow_only": True,
        "shadow_crush_kind": "single_channel_shadow",
        "shadow_chromatic_tone": "warm_split_tone",
        "all_channels_floor_delta": 0.01,
        "shadow_grounding": {"guard_triggered": False},
        "roi_shadow_crush": {
            "all_channels_floor_delta": 0.08,
            "all_channels_near_floor_delta": 0.01,
            "after_kind": "blocked_blacks",
            "after_chromatic_tone": "neutral",
            "after_all_near_black_percent": 9.5,
        },
        "curve_grounding": {"status": "matte_film_intent", "curve_changed": True, "matte_film_intent": True, "black_point_y": 0.12, "midtone_max_slope": 1.1},
        "color_balance_grounding": {"color_balance_kind": "creative_grade_intent", "dominant_cast": "teal_cyan", "creative_grade_intent": True, "color_balance_changed": True},
        "mask_stack_grounding": {"mask_stack_kind": "backdrop_halo_bleed", "backdrop_bleed_kind": "low_luma_backdrop", "guard_triggered": True, "triggered_issues": ["backdrop_halo_bleed"], "active_mask_count": 1, "overlap_fraction": 0.0, "peak_positive_ev": 0.9},
    }, ref_detail)
    assert active_tracker.chromatic_only_trials == 1
    assert active_tracker.chromatic_shadow_only_trials == 1
    assert active_tracker.moody_intent_trials == 1
    assert active_tracker.roi_shadow_crush_trials == 1
    assert active_tracker.matte_intent_trials == 1
    assert active_tracker.creative_grade_trials == 1
    assert active_tracker.backdrop_bleed_trials == 1
    assert ref_detail["roi_shadow_crush_kind"] == "blocked_blacks"
    assert ref_detail["backdrop_bleed_kind"] == "low_luma_backdrop"

    plan = parse_plan({
        "version": 1, "decision": "recommend", "objective": "Test finalize asymmetry",
        "findings": [{"region": "whole", "observation": "ok", "interpretation": "ok", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "whole", "metric": "mean_luminance", "direction": "increase", "expectation": "brighter"}],
        "uncertainty": "none",
    })
    cand = TrialCandidate(
        1, (), plan, AgentReport("review", True),
        {
            "highlight_clip_kind": "single_channel",
            "shadow_crush_kind": "single_channel_shadow",
            "shadow_chromatic_tone": "warm_split_tone",
            "curve_grounding": {"status": "clean", "black_point_y": 0.02, "midtone_max_slope": 1.3},
            "color_balance_grounding": {"color_balance_kind": "split_tone_clean", "dominant_cast": "warm_amber"},
            "mask_stack_grounding": {"mask_stack_kind": "isolated_stack", "active_mask_count": 2, "overlap_fraction": 0.1, "peak_positive_ev": 0.4, "backdrop_bleed_kind": "none"},
        },
        TrialScore(80.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        rendered=True,
    )
    blocked_out = active_tracker.finalize_diagnostics(
        final_cand_match=cand,
        unblocked_cand_match=None,
        final_actions=(),
        final_policy_blocked=True,
        live_ev=EditValues(),
        goal="",
        question="",
        values_after_actions_fn=_values_after_actions,
    )
    assert blocked_out["clipping_grounding"]["final_trial_clip_kind"] == "single_channel"
    assert blocked_out["shadow_grounding"]["final_trial_shadow_kind"] == "single_channel_shadow"
    assert blocked_out["curve_grounding"]["final_curve_status"] is None
    assert blocked_out["color_balance_grounding"]["final_trial_balance_kind"] is None
    assert blocked_out["mask_stack_grounding"]["final_stack_kind"] is None

    from photocoach.coach_actions import resolve_actions

    curve_acts = resolve_actions([
        {"operation": "set_curve", "points": [[0.0, 0.05], [0.5, 0.52], [1.0, 1.0]]},
        {"operation": "set", "parameter": "contrast", "value": 0.1},
    ], EditValues())
    unblocked_curve_fallback = active_tracker.finalize_diagnostics(
        final_cand_match=None,
        unblocked_cand_match=None,
        final_actions=curve_acts,
        final_policy_blocked=False,
        live_ev=EditValues(),
        goal="",
        question="",
        values_after_actions_fn=_values_after_actions,
    )
    assert unblocked_curve_fallback["curve_grounding"]["final_curve_status"] == "clean"
    assert unblocked_curve_fallback["curve_grounding"]["final_black_point_y"] == 0.05
    assert unblocked_curve_fallback["curve_grounding"]["final_midtone_max_slope"] is not None


def test_runtime_multipair_mask_conflict_dedupes_span_codes_and_recovers():
    lin = np.full((64, 96, 3), 0.10, dtype=np.float32)
    lin.setflags(write=False)
    px = quantize_srgb(render_edit(lin, StateStore().activate(Path("tmp.ARW"), "tmp").values))

    store = StateStore()
    state = store.activate(Path("mac-mp.ARW"), "hash-mac-mp")
    req = build_request(state, state, store.events, px, px, question="Add clean directional light.", source_size=(96, 64))

    bad_acts = [
        {
            "operation": "create_mask", "kind": "linear", "name": "Lin +",
            "start": [0.50, 0.10], "end": [0.50, 0.55], "exposure_ev": 0.60,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
        {
            "operation": "create_mask", "kind": "linear", "name": "Lin -",
            "start": [0.50, 0.55], "end": [0.50, 0.10], "exposure_ev": -0.60,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": True,
            "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
        {
            "operation": "create_mask", "kind": "radial", "name": "Warm +",
            "start": [0.05, 0.15], "end": [0.40, 0.85], "exposure_ev": 0.0,
            "warmth": 0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
        {
            "operation": "create_mask", "kind": "radial", "name": "Warm -",
            "start": [0.06, 0.16], "end": [0.39, 0.84], "exposure_ev": 0.0,
            "warmth": -0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
    ]
    clean_acts = [
        {
            "operation": "create_mask", "kind": "radial", "name": "Subject Key",
            "start": [0.25, 0.20], "end": [0.75, 0.80], "exposure_ev": 0.42,
            "warmth": 0.08, "highlights": 0.05, "shadows": 0.15, "inverted": False,
            "angle": 0.0, "feather": 0.85, "luma_min": 0.10, "luma_max": 0.90,
            "luma_feather": 0.10, "edge_aware": True,
        },
        {
            "operation": "create_mask", "kind": "radial", "name": "Ambient Falloff",
            "start": [0.20, 0.15], "end": [0.80, 0.85], "exposure_ev": -0.20,
            "warmth": -0.05, "highlights": 0.0, "shadows": -0.05, "inverted": True,
            "angle": 0.0, "feather": 0.85, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
    ]

    turn = 0
    seen_payloads: list[dict] = []

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        seen_payloads.append(json.loads(payload_bytes.decode("utf-8")))
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": bad_acts, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": clean_acts, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=clean_acts, workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=lambda ev: quantize_srgb(render_edit(lin, ev)))

    assert res.trial_renders_used == 1
    rec = res.to_record(req)
    replayed = replay_run_record(rec)
    assert replayed["valid"] is True
    fr = replayed["fault_recovery"]
    assert fr["action_conflicts_blocked"] == 1
    assert fr["action_conflict_kinds"] == ["local_mask_self_cancel"]

    blocked_spans = [
        s for s in res.spans
        if s.node == "trial_render" and s.status == "blocked" and s.detail.get("error") == "action_conflict"
    ]
    assert len(blocked_spans) == 1
    assert blocked_spans[0].detail["conflict_codes"] == ["local_mask_self_cancel"]

    t2_blob = json.dumps(seen_payloads[1])
    for name in ("Lin +", "Lin -", "Warm +", "Warm -"):
        assert name in t2_blob


def test_agent_runtime_multi_factor_tiebreak_and_ledger_diversity_replay():
    import copy
    lin = np.full((64, 96, 3), 0.18, dtype=np.float32)
    store = StateStore()
    store.activate(Path("diversity.arw"), "d" * 64, base_rendering="natural_v1")
    state = store.current
    px = quantize_srgb(render_edit(lin, state.values))
    req = build_request(state, state, store.events, px, px, question="Give options", source_size=(96, 64))
    api = __import__("photocoach.api_coach", fromlist=["ApiCoach"])
    act_1 = [{"operation": "set", "parameter": "exposure_ev", "value": 0.30}]
    act_2 = [{"operation": "set", "parameter": "exposure_ev", "value": 0.32}]  # near-duplicate of act_1
    act_3 = [{"operation": "set", "parameter": "shadows", "value": 0.35}]      # distinct alternative
    turn = 0

    def transport(_cfg, _key, _payload, _cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": act_1, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            # Distinct alternative first so Round 50 reedit_converged doesn't stop before Trial #3
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": act_3, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 3:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": act_2, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=act_3, workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=lambda ev: quantize_srgb(render_edit(lin, ev)))

    assert res.trial_renders_used == 3
    rec = res.to_record(req)
    replayed = replay_run_record(rec)
    assert replayed["valid"] is True
    ledger_rows = replayed["trial_ledger"]
    assert len(ledger_rows) == 3
    assert all(isinstance(r.get("rank"), int) and 1 <= r["rank"] <= 3 for r in ledger_rows)
    # Near-duplicate between Trial 1 (0.30 EV) and Trial 3 (0.32 EV) is recorded cleanly
    assert any(r.get("near_duplicate_of") in (1, 3) for r in ledger_rows if r["trial_index"] in (1, 3))

    # Replay rejects invalid rank and self-referencing near_duplicate_of
    bad_rank = copy.deepcopy(rec)
    bad_rank["diagnostics"]["trial_ledger"][0]["rank"] = 99
    with pytest.raises(ValueError, match="trial_ledger.rank"):
        replay_run_record(bad_rank)

    bad_dup = copy.deepcopy(rec)
    row0 = bad_dup["diagnostics"]["trial_ledger"][0]
    row0["near_duplicate_of"] = row0["trial_index"]
    with pytest.raises(ValueError, match="trial_ledger.near_duplicate_of"):
        replay_run_record(bad_dup)


def test_per_run_render_cache_exact_identity_isolation_and_bounds():
    from concurrent.futures import CancelledError
    from photocoach.agent_runtime_cache import PerRunRenderCache
    from photocoach.detail import DetailControls
    from photocoach.gradients import LinearGradient
    from photocoach.imaging import RawOptions
    from photocoach.lens import LensCorrections
    from photocoach.state import EditValues

    calls: list[EditValues] = []
    returned_buf: np.ndarray | None = None
    fail_next = False
    bad_next: object = None
    cancel = threading.Event()
    stale_flag = {"stale": False}

    def render_fn(vals: EditValues) -> np.ndarray:
        nonlocal returned_buf, fail_next, bad_next
        calls.append(vals)
        if fail_next:
            fail_next = False
            raise RuntimeError("boom")
        if bad_next is not None:
            out = bad_next
            bad_next = None
            return out  # type: ignore[return-value]
        val = int(round(max(0.0, min(255.0, 100.0 + vals.exposure_ev * 50.0))))
        returned_buf = np.full((8, 12, 3), val, dtype=np.uint8)
        return returned_buf

    cache = PerRunRenderCache(
        render_fn,
        cancel=cancel,
        stale_check=lambda: stale_flag["stale"],
        max_entries=3,
        max_bytes=3 * 8 * 12 * 3,
    )

    ev_35 = EditValues(exposure_ev=0.35)
    ev_35_same = EditValues(exposure_ev=0.35)
    ev_3501 = EditValues(exposure_ev=0.3501)
    ev_goal = EditValues(exposure_ev=0.35, goal="warm mood")
    ev_mask = EditValues(
        exposure_ev=0.35,
        local_gradients=(LinearGradient(id="g1", name="Sky", start=(0.0, 0.0), end=(0.0, 0.5), exposure_ev=-0.2),),
    )
    ev_detail = EditValues(exposure_ev=0.35, detail=DetailControls(sharpening=20.0))
    ev_ca = EditValues(exposure_ev=0.35, lens_corrections=LensCorrections(ca_red=0.1))
    ev_wb = EditValues(exposure_ev=0.35, raw_options=RawOptions(wb_mode="custom", wb_gains=(1.1, 1.0, 0.9)))

    # 1. Exact hit returns independent copy; mutating caller copy or renderer buffer cannot corrupt cache.
    out1 = cache(ev_35)
    assert len(calls) == 1 and cache.misses == 1 and cache.hits == 0
    expected_val = int(out1[0, 0, 0])
    out1[:] = 255
    assert returned_buf is not None
    returned_buf[:] = 1
    out2 = cache(ev_35_same)
    assert len(calls) == 1 and cache.hits == 1
    assert np.all(out2 == expected_val)

    # 2. Full EditValues identity: near-duplicates and metadata/sub-struct changes never collide.
    for distinct in (ev_3501, ev_goal, ev_mask, ev_detail, ev_ca, ev_wb):
        before_len = len(calls)
        cache(distinct)
        assert len(calls) == before_len + 1
    assert cache.evictions >= 4

    # 3. Error / invalid outputs never poison the cache.
    ev_err = EditValues(exposure_ev=0.9)
    fail_next = True
    with pytest.raises(RuntimeError, match="boom"):
        cache(ev_err)
    before_len = len(calls)
    valid_after_err = cache(ev_err)
    assert len(calls) == before_len + 1 and np.all(valid_after_err == 145)

    for idx, bad_payload in enumerate((
        np.zeros((8, 12, 3), dtype=np.float32),
        np.zeros((8, 12), dtype=np.uint8),
        np.zeros((769, 10, 3), dtype=np.uint8),
        "not-an-array",
    )):
        ev_bad = EditValues(exposure_ev=1.1 + idx * 0.1)
        bad_next = bad_payload
        assert cache(ev_bad) is bad_payload
        before_len = len(calls)
        recovered = cache(ev_bad)
        assert len(calls) == before_len + 1 and recovered.dtype == np.uint8

    # 4. Non-EditValues passthrough skips cache.
    sentinel = object()
    bad_next = np.full((8, 12, 3), 7, dtype=np.uint8)
    before_len = len(calls)
    out_s = cache(sentinel)  # type: ignore[arg-type]
    assert len(calls) == before_len + 1 and out_s is not None and np.all(out_s == 7)

    # 5. Byte bound rejects oversized single entry without evicting valid entries or caching it.
    tiny_cache = PerRunRenderCache(render_fn, cancel=cancel, max_entries=4, max_bytes=100)
    ev_big = EditValues(exposure_ev=0.25)
    tiny_cache(ev_big)
    tiny_cache(ev_big)
    assert tiny_cache.hits == 0 and tiny_cache.misses == 2

    # 6. Cancel and stale checks fail closed even on a cache hit and prevent caching after miss.
    ev_hit = EditValues(exposure_ev=0.5)
    cache(ev_hit)
    cancel.set()
    with pytest.raises(CancelledError):
        cache(ev_hit)
    cancel.clear()
    stale_flag["stale"] = True
    with pytest.raises(CancelledError):
        cache(ev_hit)

    # Stale triggered during in-flight render must raise CancelledError and not populate cache.
    stale_flag["stale"] = False
    mid_calls = 0

    def stale_during_render(vals: EditValues) -> np.ndarray:
        nonlocal mid_calls
        mid_calls += 1
        if mid_calls == 1:
            stale_flag["stale"] = True
        return np.full((8, 12, 3), 120, dtype=np.uint8)

    mid_cache = PerRunRenderCache(stale_during_render, cancel=threading.Event(), stale_check=lambda: stale_flag["stale"])
    ev_mid = EditValues(exposure_ev=0.4)
    with pytest.raises(CancelledError):
        mid_cache(ev_mid)
    stale_flag["stale"] = False
    mid_cache(ev_mid)
    assert mid_calls == 2 and mid_cache.hits == 0


def test_agent_runtime_render_cache_reuses_exact_pixels_and_revalidates_checks():
    from photocoach.api_coach import ModelTurnResponse
    from photocoach.coach import CoachFeedback, CoachRequest
    from photocoach.state import EditValues
    from types import SimpleNamespace

    def _make_lin() -> np.ndarray:
        h, w = 80, 120
        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")
        base = 0.05 + 0.07 * (1.0 - yy) + 0.03 * np.sin(xx * 6.28318)
        return np.clip(np.stack([base * 1.02, base, base * 0.96], axis=-1), 0.0, 1.0).astype(np.float32)

    lin = _make_lin()
    true_base = quantize_srgb(render_edit(lin, EditValues(base_rendering="natural_v1")))
    # Intentionally distinct sentinel preview to verify baseline is rendered via render_trial, never blindly substituted.
    sentinel_preview = np.full_like(true_base, 250)

    def _wf(direction: str, expectation: str = "Adjust brightness.") -> dict:
        return {
            "version": 1,
            "decision": "recommend",
            "objective": "Adjust exposure.",
            "findings": [{"region": "whole", "observation": "Tone observed.", "interpretation": "Test.", "category": "technical", "confidence": "medium"}],
            "checks": [{"region": "whole", "metric": "mean_luminance", "direction": direction, "expectation": expectation}],
            "uncertainty": "Verify visually.",
        }

    def _trial_resp(cid: str, actions: list[dict], wf: dict) -> ModelTurnResponse:
        tc = ToolCall(cid, "propose_and_preview_trial", {"actions": actions, "workflow": wf})
        return ModelTurnResponse(
            tool_calls=(tc,), final_feedback=None,
            raw_assistant_message={"role": "assistant", "content": "", "tool_calls": [tc]},
            input_tokens=None, output_tokens=None, live_photo_response=False,
        )

    def _final_resp(req: CoachRequest, actions: list[dict], wf: dict) -> ModelTurnResponse:
        from photocoach.coach_actions import resolve_actions
        from photocoach.coach_agent import parse_plan
        plan = parse_plan(wf)
        resolved = resolve_actions(actions, EditValues.from_dict(req.parameters), (120, 80)) if actions else ()
        fb = CoachFeedback(
            photo_id=req.photo_id, session_id=req.session_id, state_version=req.state_version,
            main_change=plan.objective, reason="ok", next_step_or_stop="review",
            observe_and_stop_when=plan.uncertainty, evidence=("obs",), source="scripted",
            answer=plan.objective, question=req.question, actions=resolved, action_notice="", agent_plan=plan,
        )
        return ModelTurnResponse(
            tool_calls=(), final_feedback=fb, raw_assistant_message={"role": "assistant", "content": "{}"},
            input_tokens=None, output_tokens=None, live_photo_response=False,
        )

    class _Adapter:
        supports_tools = True

        def __init__(self, steps):
            self._steps = list(steps)
            self._i = 0
            self.config = SimpleNamespace(protocol="ollama", model="scripted", max_output_tokens=0, timeout_seconds=30.0)

        def step(self, request, _sys, _msgs, _tools, *, force_final_schema=False, **_kw):
            fn = self._steps[min(self._i, len(self._steps) - 1)]
            self._i += 1
            return fn(request, force_final_schema)

    a35 = [{"operation": "set", "parameter": "exposure_ev", "value": 0.35}]
    a37 = [{"operation": "set", "parameter": "exposure_ev", "value": 0.37}]

    def _run(steps, *, preview=None, photo_id="p1", runtime_obj=None):
        store = StateStore()
        state = store.activate(Path(f"{photo_id}.raw"), "a" * 64, base_rendering="natural_v1")
        px = true_base if preview is None else preview
        req = build_request(state, state, [], px, px, source_size=(120, 80), question="Retouch exposure.")
        calls: list[EditValues] = []

        def rfn(vals: EditValues) -> np.ndarray:
            calls.append(vals)
            return quantize_srgb(render_edit(lin, vals))

        rt = runtime_obj or AgentRuntime(
            _Adapter(steps), build_default_tool_registry(),
            run_budget=RunBudget(max_llm_turns=5, max_tool_calls=12, max_trial_renders=4, retouch_mode="full_retouch"),
        )
        res = rt.run(req, state=state, render_trial=rfn)
        return res, req, calls

    # R1: near-duplicate (+0.35 -> +0.37) reuses baseline only: 4 -> 3 actual renders, sentinel NOT substituted.
    r1_res, r1_req, r1_calls = _run([
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t1", a35, _wf("increase")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t2", a37, _wf("increase")),
        lambda req, ff: _final_resp(req, a37, _wf("increase")),
    ], preview=sentinel_preview)
    assert len(r1_calls) == 3
    assert [round(v.exposure_ev, 2) for v in r1_calls] == [0.0, 0.35, 0.37]
    assert r1_res.feedback.agent_report is not None and r1_res.feedback.agent_report.can_apply is True
    fin_span = next(s for s in r1_res.spans if s.node == "finalize")
    assert fin_span.detail["render_cache_hits"] == 1
    assert fin_span.detail["render_cache_misses"] == 3
    assert fin_span.detail["render_cache_evictions"] == 0
    assert fin_span.detail["render_cache_key_policy"] == "exact_edit_values"
    assert replay_run_record(r1_res.to_record(r1_req))["valid"] is True

    # R2: identical actions with reworded check reuse both baseline and trial: 4 -> 2 actual renders.
    r2_res, r2_req, r2_calls = _run([
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t1", a35, _wf("increase")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t2", a35, _wf("increase", "Brighten overall.")),
        lambda req, ff: _final_resp(req, a35, _wf("increase", "Brighten overall.")),
    ])
    assert len(r2_calls) == 2
    assert r2_res.feedback.agent_report is not None and r2_res.feedback.agent_report.can_apply is True
    r2_fin = next(s for s in r2_res.spans if s.node == "finalize")
    assert r2_fin.detail["render_cache_hits"] == 2 and r2_fin.detail["render_cache_misses"] == 2

    # C4: identical actions with opposite checks reuse pixels (4 -> 2) AND evaluate checks freshly with distinct verdicts.
    c4_res, _c4_req, c4_calls = _run([
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t1", a35, _wf("increase")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t2", a35, _wf("decrease", "Darken.")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")),
    ])
    assert len(c4_calls) == 2
    assert len(c4_res.trial_ledger) == 2
    t1, t2 = c4_res.trial_ledger[0], c4_res.trial_ledger[1]
    assert t1["can_apply"] is True and t1["score"]["total"] == 84.0
    assert t2["can_apply"] is False and t2["score"]["total"] == 0.0

    # Cross-run isolation: reusing the same AgentRuntime instance does NOT share cached renders across runs.
    shared_adapter = _Adapter([
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t1", a35, _wf("increase")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")) if ff else _trial_resp("t2", a35, _wf("increase")),
        lambda req, ff: _final_resp(req, a35, _wf("increase")),
    ])
    shared_rt = AgentRuntime(
        shared_adapter, build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=12, max_trial_renders=4, retouch_mode="full_retouch"),
    )
    _, _, run1_calls = _run([], photo_id="photo-1", runtime_obj=shared_rt)
    _, _, run2_calls = _run([], photo_id="photo-2", runtime_obj=shared_rt)
    assert len(run1_calls) == 2 and len(run2_calls) == 2

    # Zero-noise on non-trial stop run.
    stop_wf = {
        "version": 1, "decision": "stop", "objective": "Already balanced.",
        "findings": [{"region": "whole", "observation": "OK.", "interpretation": "Keep.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Unchanged."}],
        "uncertainty": "None.",
    }
    stop_res, _stop_req, stop_calls = _run([lambda req, ff: _final_resp(req, [], stop_wf)])
    assert stop_calls == []
    stop_fin = next(s for s in stop_res.spans if s.node == "finalize")
    assert "render_cache_hits" not in stop_fin.detail
    assert "render_cache_misses" not in stop_fin.detail


def test_agent_runtime_render_cache_preserves_stall_recovery_and_repair():
    from photocoach.api_coach import ModelTurnResponse
    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import parse_plan
    from photocoach.state import EditValues
    from types import SimpleNamespace

    h, w = 80, 120
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")
    base = 0.05 + 0.07 * (1.0 - yy) + 0.03 * np.sin(xx * 6.28318)
    lin = np.clip(np.stack([base * 1.02, base, base * 0.96], axis=-1), 0.0, 1.0).astype(np.float32)
    px = quantize_srgb(render_edit(lin, EditValues(base_rendering="natural_v1")))
    store = StateStore()
    state = store.activate(Path("c1.raw"), "c" * 64, base_rendering="natural_v1")
    req = build_request(state, state, [], px, px, source_size=(w, h), question="Balanced full retouch.")

    wf = {
        "version": 1, "decision": "recommend", "objective": "Balance tones.",
        "findings": [{"region": "whole", "observation": "Low tones.", "interpretation": "Lift.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "whole", "metric": "mean_luminance", "direction": "increase", "expectation": "Increase luminance."}],
        "uncertainty": "Verify visually.",
    }
    a35 = [{"operation": "set", "parameter": "exposure_ev", "value": 0.35}]
    a_better = [
        {"operation": "set", "parameter": "exposure_ev", "value": 0.35},
        {"operation": "set", "parameter": "shadows", "value": 0.25},
        {"operation": "set", "parameter": "highlights", "value": -0.15},
        {"operation": "set", "parameter": "vibrance", "value": 0.18},
    ]

    def _tc(cid: str, acts: list[dict]) -> ModelTurnResponse:
        tc = ToolCall(cid, "propose_and_preview_trial", {"actions": acts, "workflow": wf})
        return ModelTurnResponse(tool_calls=(tc,), final_feedback=None, raw_assistant_message={"role": "assistant", "content": "", "tool_calls": [tc]}, input_tokens=None, output_tokens=None, live_photo_response=False)

    def _fin(acts: list[dict]) -> ModelTurnResponse:
        plan = parse_plan(wf)
        resolved = resolve_actions(acts, EditValues.from_dict(req.parameters), (w, h))
        fb = CoachFeedback(
            photo_id=req.photo_id, session_id=req.session_id, state_version=req.state_version,
            main_change=plan.objective, reason="ok", next_step_or_stop="review",
            observe_and_stop_when=plan.uncertainty, evidence=("obs",), source="scripted",
            answer=plan.objective, question=req.question, actions=resolved, action_notice="", agent_plan=plan,
        )
        return ModelTurnResponse(tool_calls=(), final_feedback=fb, raw_assistant_message={"role": "assistant", "content": "{}"}, input_tokens=None, output_tokens=None, live_photo_response=False)

    ff_seen: list[bool] = []
    steps = [
        lambda: _tc("t1", a35),
        lambda: _tc("t2", a35),
        lambda: _tc("t3", a_better),
        lambda: _fin(a_better),
    ]

    class _Adapter:
        supports_tools = True
        config = SimpleNamespace(protocol="ollama", model="scripted", max_output_tokens=0, timeout_seconds=30.0)

        def step(self, _req, _sys, _msgs, _tools, *, force_final_schema=False, **_kw):
            ff_seen.append(bool(force_final_schema))
            if force_final_schema:
                return _fin(a35)
            return steps[len(ff_seen) - 1]()

    render_calls = 0

    def rfn(vals: EditValues) -> np.ndarray:
        nonlocal render_calls
        render_calls += 1
        return quantize_srgb(render_edit(lin, vals))

    res = AgentRuntime(
        _Adapter(), build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=8, max_tool_calls=32, max_trial_renders=7, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=rfn)
    assert ff_seen == [False, False, False, False]
    assert res.fault_recovery["repeated_tool_calls_blocked"] == 1
    assert len(res.trial_ledger) == 2
    assert res.feedback.agent_report is not None
    assert len(res.feedback.actions[0].changes) == 4
    assert render_calls == 3  # baseline rendered once, a35 once, a_better once


def test_agent_runtime_cache_module_hygiene():
    import ast
    import itertools
    import re
    import subprocess
    import sys
    import typing
    from photocoach import agent_runtime_cache

    cache_path = Path(__file__).resolve().parents[1] / "src" / "photocoach" / "agent_runtime_cache.py"
    text = cache_path.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 2000
    assert not re.search(r"#\s*noqa\b", text, re.I)
    assert not re.search(r"\btype\s*:\s*ignore\b", text, re.I)
    tree = ast.parse(text, filename="agent_runtime_cache.py")
    forbidden = {"PySide6", "histogram", "app", "workspace_ui", "coach_view", "preview_view", "theme", "batch_ui"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            parts = set((node.module or "").split("."))
            assert not (parts & forbidden)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not (set(alias.name.split(".")) & forbidden)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            typing.get_type_hints(getattr(agent_runtime_cache, node.name))
    for order in itertools.permutations(("photocoach.agent_runtime_cache", "photocoach.agent_runtime")):
        stmt = "; ".join(f"import {name}" for name in order)
        proc = subprocess.run([sys.executable, "-c", stmt], capture_output=True, text=True, check=False, timeout=15)
        assert proc.returncode == 0, proc.stderr


def test_auto_trial_budget_exhaustion_prunes_and_preserves_controls():
    from types import SimpleNamespace
    from photocoach.agent_runtime import resolve_run_budget
    from photocoach.agent_runtime_cache import (
        prune_exhausted_trial_tools,
        should_finalize_trial_budget_exhausted,
    )
    from photocoach.api_coach import ModelTurnResponse
    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import parse_plan
    from photocoach.state import EditValues

    # Direct helper checks: custom untouched, auto prunes only consumes_trial=True.
    all_tools = build_default_tool_registry().specs()
    assert len(all_tools) == 9
    assert prune_exhausted_trial_tools(all_tools, turn_policy="custom", trial_count=4, max_trial_renders=4) == all_tools
    assert prune_exhausted_trial_tools(all_tools, turn_policy="auto", trial_count=3, max_trial_renders=4) == all_tools
    pruned = prune_exhausted_trial_tools(all_tools, turn_policy="auto", trial_count=4, max_trial_renders=4)
    assert len(pruned) == 8 and all(not t.consumes_trial for t in pruned)
    assert "inspect_region_100pct" in {t.name for t in pruned}
    assert not should_finalize_trial_budget_exhausted(
        turn_policy="custom",
        trial_count=4,
        max_trial_renders=4,
        turn_tool_rows=[{"name": "propose_and_preview_trial", "ok": False, "error": "trial_limit"}],
        unresolved_failed_tools={"propose_and_preview_trial": "trial_limit"},
        best_cand=None,
        trial_history=[],
        inspected_100pct=False,
        inspected_corner_100pct=False,
    )

    h, w = 80, 120
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")
    base = 0.05 + 0.07 * (1.0 - yy) + 0.03 * np.sin(xx * 6.28318)
    lin = np.clip(np.stack([base * 1.02, base, base * 0.96], axis=-1), 0.0, 1.0).astype(np.float32)
    px = quantize_srgb(render_edit(lin, EditValues(base_rendering="natural_v1")))

    wf = {
        "version": 1, "decision": "recommend", "objective": "Balance exposure cleanly.",
        "findings": [{"region": "whole", "observation": "Low tones.", "interpretation": "Lift.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "whole", "metric": "mean_luminance", "direction": "increase", "expectation": "Increase luminance."}],
        "uncertainty": "Verify visually.",
    }
    wf_vis = {
        **wf, "objective": "Sharpen gently after 100% check.",
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Check edges."}],
    }
    a_ev = lambda v: [{"operation": "set", "parameter": "exposure_ev", "value": v}]
    a_best = [
        {"operation": "set", "parameter": "exposure_ev", "value": 0.35},
        {"operation": "set", "parameter": "shadows", "value": 0.25},
        {"operation": "set", "parameter": "highlights", "value": -0.15},
        {"operation": "set", "parameter": "vibrance", "value": 0.18},
    ]
    a_detail = [{"operation": "set", "parameter": "detail.sharpening", "value": 25.0}]
    a_ol_7 = [
        a_ev(0.20),
        [{"operation": "set", "parameter": "shadows", "value": 0.25}],
        [{"operation": "set", "parameter": "contrast", "value": 0.18}],
        [{"operation": "set", "parameter": "vibrance", "value": 0.22}],
        [{"operation": "set", "parameter": "highlights", "value": -0.20}],
        [{"operation": "set", "parameter": "exposure_ev", "value": 0.35}, {"operation": "set", "parameter": "shadows", "value": 0.20}],
        a_best,
    ]

    def _tc(cid, acts, wf_doc=wf):
        return ToolCall(cid, "propose_and_preview_trial", {"actions": acts, "workflow": wf_doc})

    def _mresp(calls):
        return ModelTurnResponse(
            tool_calls=tuple(calls), final_feedback=None,
            raw_assistant_message={"role": "assistant", "content": "", "tool_calls": list(calls)},
            input_tokens=None, output_tokens=None, live_photo_response=False,
        )

    def _fresp(req, acts, wf_doc=wf):
        plan = parse_plan(wf_doc)
        resolved = resolve_actions(acts, EditValues.from_dict(req.parameters), (w, h)) if acts else ()
        fb = CoachFeedback(
            photo_id=req.photo_id, session_id=req.session_id, state_version=req.state_version,
            main_change=plan.objective, reason="ok", next_step_or_stop="review",
            observe_and_stop_when=plan.uncertainty, evidence=("obs",), source="scripted",
            answer=plan.objective, question=req.question, actions=resolved, action_notice="", agent_plan=plan,
        )
        return ModelTurnResponse(
            tool_calls=(), final_feedback=fb, raw_assistant_message={"role": "assistant", "content": "{}"},
            input_tokens=None, output_tokens=None, live_photo_response=False,
        )

    def _run(proto, fn, *, turn_policy="auto", custom_max_turns=None, custom_max_trials=None):
        store = StateStore()
        state = store.activate(Path(f"{proto}.raw"), "b" * 64, base_rendering="natural_v1")
        req = build_request(state, state, [], px, px, source_size=(w, h), question="Give this photo a balanced full retouch.")
        offered_log: list[list[str]] = []
        ff_log: list[bool] = []
        n = {"c": 0}

        class _A:
            supports_tools = True
            config = SimpleNamespace(protocol=proto, model="scripted", max_output_tokens=0, timeout_seconds=30.0)

            def step(self, r, _sys, _msgs, tools, *, force_final_schema=False, **_kw):
                n["c"] += 1
                names = [t.name for t in tools]
                offered_log.append(names)
                ff_log.append(bool(force_final_schema))
                return fn(n["c"], r, names, bool(force_final_schema))

        rb = resolve_run_budget(
            proto, turn_policy=turn_policy, custom_max_turns=custom_max_turns,
            custom_max_trials=custom_max_trials, retouch_mode="full_retouch", timeout_seconds=30.0,
        )
        res = AgentRuntime(_A(), build_default_tool_registry(), run_budget=rb).run(
            req, state=state, render_trial=lambda vals: quantize_srgb(render_edit(lin, vals)),
            render_crop_100pct=lambda x, y, s=128, apply_current_edits=True: (px[:64, :64].copy(), {"ok": True}),
        )
        return res, req, offered_log, ff_log

    # 1. Cloud Auto faithful: Turn 1 exhausts 4/4 -> Turn 2 prunes propose_and_preview_trial -> finalizes in 2 calls (was 5).
    r1, r1_req, r1_off, r1_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if (ff or (c > 1 and "propose_and_preview_trial" not in names))
        else _mresp([_tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else _mresp([_tc(f"tx{c}", a_ev(0.5 + 0.05 * c))])
    ))
    assert r1.turns_used == 2 and r1.trial_renders_used == 4
    assert "propose_and_preview_trial" in r1_off[0] and "propose_and_preview_trial" not in r1_off[1]
    assert "inspect_region_100pct" in r1_off[1]
    assert r1.feedback.agent_report is not None and r1.feedback.agent_report.can_apply is True
    assert replay_run_record(r1.to_record(r1_req))["valid"] is True

    # 2. Ollama Auto faithful: Turns 1-2 exhaust 7/7 -> Turn 3 prunes -> finalizes in 3 calls (was 8).
    r2, _r2_req, r2_off, _r2_ff = _run("ollama", lambda c, r, names, ff: (
        _fresp(r, a_best) if (ff or (c > 2 and "propose_and_preview_trial" not in names))
        else _mresp([_tc(f"t{i+1}", a_ol_7[i]) for i in range(4)]) if c == 1
        else _mresp([_tc(f"t{i+1}", a_ol_7[i]) for i in range(4, 7)]) if c == 2
        else _mresp([_tc(f"tx{c}", a_ev(0.45 + 0.05 * c))])
    ))
    assert r2.turns_used == 3 and r2.trial_renders_used == 7
    assert "propose_and_preview_trial" in r2_off[1] and "propose_and_preview_trial" not in r2_off[2]

    # 3. Cloud Auto adversarial ignores pruning -> requires 2 consecutive trial_limit-only turns (5 -> 4).
    r3, r3_req, _r3_off, r3_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if ff
        else _mresp([_tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else _mresp([_tc(f"tx{c}", a_ev(0.5 + 0.05 * c))])
    ))
    assert r3.turns_used == 4 and r3_ff == [False, False, False, True]
    assert r3.fault_recovery["forced_final_reason"] == "trial_budget_exhausted"
    assert replay_run_record(r3.to_record(r3_req))["valid"] is True

    # 3b. Single dead-end trial_limit turn followed by recovery 100% inspection MUST preserve inspection.
    r3b, _r3b_req, r3b_off, r3b_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if ff
        else _mresp([_tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else _mresp([_tc("tx2", a_ev(0.55))]) if c == 2
        else _mresp([ToolCall("insp3", "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128})]) if c == 3
        else _fresp(r, a_best)
    ))
    assert r3b.turns_used == 4 and len(r3b.feedback.inspected_crops) == 1
    assert "propose_and_preview_trial" not in r3b_off[2] and r3b_ff == [False, False, False, False]
    assert r3b.fault_recovery["forced_final_reason"] == ""

    # 3c. Consecutive streak resets on a prose turn.
    r3c, _r3c_req, _r3c_off, r3c_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if ff
        else _mresp([_tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else ModelTurnResponse(tool_calls=(), final_feedback=None, raw_assistant_message={"role": "assistant", "content": "Thinking."}, input_tokens=None, output_tokens=None, live_photo_response=False) if c == 3
        else _mresp([_tc(f"tx{c}", a_ev(0.5 + 0.05 * c))])
    ))
    assert r3c.turns_used == 5 and r3c.fault_recovery["forced_final_reason"] == ""

    # 3d. Older clean best + latest blocked trial MUST NOT trigger trial_budget_exhausted.
    r3d, _r3d_req, _r3d_off, _r3d_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_ev(0.25)) if ff
        else _mresp([
            _tc("t1", a_ev(0.25)),
            _tc("t2", [{"operation": "set", "parameter": "shadows", "value": 0.25}]),
            _tc("t3", [{"operation": "set", "parameter": "contrast", "value": 0.18}]),
            _tc("t4", a_ev(-0.50)),
        ]) if c == 1
        else _mresp([_tc(f"tx{c}", a_ev(0.5 + 0.05 * c))])
    ))
    assert r3d.turns_used == 5 and r3d.fault_recovery["forced_final_reason"] != "trial_budget_exhausted"

    # 3e. Older clean best + latest warned trial MUST NOT trigger trial_budget_exhausted.
    from photocoach.coach_agent import TrialCandidate, TrialScore, AgentReport
    assert not should_finalize_trial_budget_exhausted(
        turn_policy="auto",
        trial_count=4,
        max_trial_renders=4,
        turn_tool_rows=[{"name": "propose_and_preview_trial", "ok": False, "error": "trial_limit"}],
        unresolved_failed_tools={"propose_and_preview_trial": "trial_limit"},
        best_cand=TrialCandidate(1, (), parse_plan(wf), AgentReport("review", True, warnings=()), {}, TrialScore(88.0, 80.0, 0.0, 0.0, 8.0, 1, 1, 0, 0), rendered=True),
        latest_cand=TrialCandidate(4, (), parse_plan(wf), AgentReport("review", True, warnings=("clipping",)), {}, TrialScore(54.0, 80.0, 30.0, 0.0, 4.0, 1, 1, 1, 0), rendered=True),
        trial_history=[],
        inspected_100pct=False,
        inspected_corner_100pct=False,
        consecutive_trial_limit_turns=2,
    )

    # 3f. Pending ca_requires_100pct gate alongside exhausted trials MUST NOT trigger trial_budget_exhausted.
    r3f, _r3f_req, _r3f_off, _r3f_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if ff
        else _mresp([_tc("tca", [{"operation": "set", "parameter": "lens_corrections.ca_red", "value": 0.2}], wf_vis), _tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else _mresp([_tc(f"tx{c}", [{"operation": "set", "parameter": "lens_corrections.ca_red", "value": 0.2 + 0.05 * c}], wf_vis)])
    ))
    assert r3f.turns_used == 5 and r3f.fault_recovery["forced_final_reason"] != "trial_budget_exhausted"

    # 4. Control: genuine late 100% inspection after trial exhaustion still executes.
    r4, _r4_req, r4_off, r4_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if ff
        else _mresp([_tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else _mresp([ToolCall("insp", "inspect_region_100pct", {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128})]) if c == 2
        else _fresp(r, a_best)
    ))
    assert r4.turns_used == 3 and len(r4.feedback.inspected_crops) == 1
    assert "propose_and_preview_trial" not in r4_off[1] and r4_ff == [False, False, False]

    # 5. Control: pending detail_requires_100pct gate alongside exhausted trials does NOT force trial_budget_exhausted.
    r5, _r5_req, _r5_off, _r5_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if ff
        else _mresp([_tc("td", a_detail, wf_vis), _tc("t1", a_ev(0.20)), _tc("t2", a_ev(0.30)), _tc("t3", a_ev(0.40)), _tc("t4", a_best)]) if c == 1
        else _mresp([_tc(f"tx{c}", [{"operation": "set", "parameter": "detail.sharpening", "value": 25.0 + c}], wf_vis)])
    ))
    assert r5.fault_recovery["forced_final_reason"] != "trial_budget_exhausted"

    # 6. Control: all-blocked (no passing candidate) does NOT force trial_budget_exhausted.
    r6, _r6_req, _r6_off, _r6_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_ev(-0.50)) if ff
        else _mresp([_tc("t1", a_ev(-0.20)), _tc("t2", a_ev(-0.30)), _tc("t3", a_ev(-0.40)), _tc("t4", a_ev(-0.50))]) if c == 1
        else _mresp([_tc(f"tx{c}", a_ev(-0.55 - 0.05 * c))])
    ))
    assert r6.fault_recovery["forced_final_reason"] != "trial_budget_exhausted"
    assert r6.turns_used == 5

    # 7. Control: custom budget remains completely untouched.
    r7, _r7_req, r7_off, _r7_ff = _run("gemini", lambda c, r, names, ff: (
        _fresp(r, a_best) if (ff or (c > 1 and "propose_and_preview_trial" not in names))
        else _mresp([_tc("t1", a_ev(0.25)), _tc("t2", a_best)]) if c == 1
        else _mresp([_tc(f"tx{c}", a_ev(0.55 + 0.05 * c))])
    ), turn_policy="custom", custom_max_turns=5, custom_max_trials=2)
    assert r7.turns_used == 5 and all("propose_and_preview_trial" in o for o in r7_off[:-1])
    assert r7.fault_recovery["forced_final_reason"] != "trial_budget_exhausted"


def test_keep_colors_runtime_repairs_dropped_warm_mask_and_selects_in_scope():
    from photocoach.coach_actions import build_candidate_refinement_context, resolve_actions, values_after_action
    from photocoach.gradients import RenderGeometry
    from photocoach.state import EditValues

    lin = np.full((200, 320, 3), 0.18, dtype=np.float32)
    store = StateStore()
    state = store.activate(Path(r"C:\Private\r15_keep_colors.ARW"), "hash-r15-keep-colors", base_rendering="natural_v1")
    warm_spec = {
        "operation": "create_mask", "kind": "radial", "name": "Warm Anchor",
        "start": [0.10, 0.20], "end": [0.45, 0.80],
        "exposure_ev": 0.0, "highlights": 0.0, "shadows": 0.0, "warmth": 0.8,
        "inverted": False, "angle": 0.0, "feather": 0.25,
        "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
    }
    (anchor_act,) = resolve_actions([warm_spec], state.values)
    anchor = values_after_action(state.values, anchor_act)
    assert anchor is not None

    def render_trial(ev: EditValues) -> np.ndarray:
        geom = RenderGeometry.full((320, 200), ev.composition, (320, 200), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    prev = render_trial(state.values)
    cand_ref = build_candidate_refinement_context(
        "keep_colors", state.values, anchor,
        trial_index=1, candidate_score=87.0, candidate_can_apply=True,
        target_labels=("Warm Anchor · Warmth +0.80",),
    )
    req = build_request(
        state, state, store.events, prev, prev,
        question="Refine Trial 1 (87.0/100, valid): Keep colors, refine light only.",
        source_size=(320, 200),
        candidate_refinement=cand_ref,
    )

    dropped_actions = [{"operation": "set", "parameter": "exposure_ev", "value": 0.1}]
    repaired_actions = [
        {**warm_spec, "name": "Warm Anchor Kept", "exposure_ev": 0.15},
        {"operation": "set", "parameter": "exposure_ev", "value": 0.1},
    ]

    # Case 1: Trial 1 drops the warm anchor -> steering_drift triggers repair -> Trial 2 keeps it.
    turn = 0
    seen_drift_payload: dict[str, Any] = {}

    def repair_transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": dropped_actions,
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            for item in doc.get("contents", []):
                for part in item.get("parts", []):
                    fr = part.get("functionResponse")
                    if fr and fr.get("name") == "propose_and_preview_trial":
                        seen_drift_payload.update(fr.get("response") or {})
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": repaired_actions,
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=repaired_actions,
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=repair_transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="coach"),
    ).run(req, state=state, render_trial=render_trial)

    assert seen_drift_payload.get("steering_drift", {}).get("within_scope") is False
    assert seen_drift_payload.get("steering_drift", {}).get("out_of_scope")
    assert "steering_drift" in (seen_drift_payload.get("reflexion", {}).get("reasons") or ())
    assert res.candidate_refinement is not None
    assert res.candidate_refinement["steer_id"] == "keep_colors"
    assert res.candidate_refinement["within_scope"] is True
    assert res.candidate_refinement["out_of_scope"] == []
    assert any(s.node == "reflect" and s.detail.get("steering_within_scope") is False for s in res.spans)
    assert any(s.node == "reflect" and s.detail.get("steering_within_scope") is True for s in res.spans)
    rec = res.to_record(req)
    assert replay_run_record(rec)["valid"] is True
    assert store.current.values == EditValues(base_rendering="natural_v1")

    # Case 2: Model finalizes the drifted dropped-warmth candidate (higher observed check score);
    # runtime must select the valid in-scope repaired candidate instead.
    turn2 = 0

    def select_transport(cfg, key, payload_bytes, cancel):
        nonlocal turn2
        turn2 += 1
        if turn2 == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": repaired_actions,
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn2 == 2:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": dropped_actions,
                "workflow": _sample_workflow("recommend", "mean_luminance", "increase"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=dropped_actions,
            workflow=_sample_workflow("recommend", "mean_luminance", "increase"),
        ))

    res2 = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=select_transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_tool_calls=4, max_trial_renders=3, retouch_mode="full_retouch"),
    ).run(req, state=state, render_trial=render_trial)

    assert len(res2.feedback.trial_candidates) == 2
    assert res2.candidate_refinement is not None
    assert res2.candidate_refinement["within_scope"] is True
    assert res2.backtracked_trial is not None
    assert res2.backtracked_trial["reason"] == "final_steering_drift"
    assert replay_run_record(res2.to_record(req))["backtracked_trial"]["reason"] == "final_steering_drift"


def test_keep_colors_four_mask_full_drift_replays_within_trace_limits():
    from photocoach.coach_actions import build_candidate_refinement_context, resolve_actions, values_after_action
    from photocoach.gradients import RenderGeometry
    from photocoach.state import EditValues

    lin = np.full((120, 160, 3), 0.18, dtype=np.float32)
    store = StateStore()
    state = store.activate(Path(r"C:\Private\r15_four_mask.ARW"), "hash-r15-four-mask", base_rendering="natural_v1")

    def mask_spec(i: int, drifted: bool = False) -> dict[str, Any]:
        dx = 0.02 if drifted else 0.0
        return {
            "operation": "create_mask", "kind": "radial", "name": f"Mask {i}",
            "start": [0.05 + i * 0.20 + dx, 0.15 + dx],
            "end": [0.20 + i * 0.20 + dx, 0.80 + dx],
            "exposure_ev": 0.0, "highlights": 0.0, "shadows": 0.0,
            "warmth": -0.5 if drifted else 0.8,
            "inverted": drifted, "angle": 20.0 if drifted else 0.0,
            "feather": 0.65 if drifted else 0.25,
            "luma_min": 0.10 if drifted else 0.25,
            "luma_max": 0.70 if drifted else 0.85,
            "luma_feather": 0.02 if drifted else 0.15,
            "edge_aware": drifted,
        }

    (anchor_act,) = resolve_actions([mask_spec(i, False) for i in range(4)], state.values)
    anchor = values_after_action(state.values, anchor_act)
    assert anchor is not None

    def render_trial(ev: EditValues) -> np.ndarray:
        geom = RenderGeometry.full((160, 120), ev.composition, (160, 120), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    prev = render_trial(state.values)
    cand_ref = build_candidate_refinement_context("keep_colors", state.values, anchor, trial_index=1, candidate_score=85.0, candidate_can_apply=True)
    req = build_request(state, state, store.events, prev, prev, question="Keep colors, refine light only.", source_size=(160, 120), candidate_refinement=cand_ref)
    drifted_actions = [mask_spec(i, True) for i in range(4)]

    turn = 0

    def transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": drifted_actions, "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=drifted_actions, workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=3, max_tool_calls=4, max_trial_renders=2, retouch_mode="coach"),
    ).run(req, state=state, render_trial=render_trial)

    assert res.candidate_refinement is not None
    assert res.candidate_refinement["within_scope"] is False
    oos = res.candidate_refinement["out_of_scope"]
    assert 1 <= len(oos) <= 8 and all(len(t) <= 64 for t in oos)
    replayed = replay_run_record(res.to_record(req))
    assert replayed["valid"] is True and replayed["candidate_refinement"]["within_scope"] is False


def test_subtler_runtime_repairs_amplified_curve_detail_lens_and_replays():
    from dataclasses import replace
    from photocoach.coach_actions import build_candidate_refinement_context
    from photocoach.detail import DetailControls
    from photocoach.gradients import RenderGeometry
    from photocoach.lens import LensCorrections
    from photocoach.state import EditValues

    lin = np.full((120, 160, 3), 0.18, dtype=np.float32)
    store = StateStore()
    state = store.activate(Path(r"C:\Private\r23_subtler_curve_detail_lens.ARW"), "hash-r23-subtler", base_rendering="natural_v1")
    anchor = replace(
        state.values,
        rgb_curve=((0.0, 0.0), (0.5, 0.60), (1.0, 1.0)),
        detail=DetailControls(sharpening=40.0, masking=20.0, luminance_nr=20.0, chroma_nr=15.0),
        lens_corrections=LensCorrections(distortion=20.0, vignetting_ev=-0.6, ca_red=30.0, ca_blue=-20.0),
    )

    def render_trial(ev: EditValues) -> np.ndarray:
        geom = RenderGeometry.full((160, 120), ev.composition, (160, 120), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    prev = render_trial(state.values)
    cand_ref = build_candidate_refinement_context(
        "subtler", state.values, anchor,
        trial_index=1, candidate_score=86.0, candidate_can_apply=True,
    )
    req = build_request(
        state, state, store.events, prev, prev,
        question="Refine Trial 1 (86.0/100, valid): Make it subtler.",
        source_size=(160, 120),
        candidate_refinement=cand_ref,
    )

    amplified_actions = [
        {"operation": "set_curve", "points": [[0.0, 0.0], [0.5, 0.95], [1.0, 1.0]]},
        {"operation": "set", "parameter": "detail.sharpening", "value": 100.0},
        {"operation": "set", "parameter": "detail.masking", "value": 80.0},
        {"operation": "set", "parameter": "detail.luminance_nr", "value": 80.0},
        {"operation": "set", "parameter": "detail.chroma_nr", "value": 90.0},
        {"operation": "set", "parameter": "lens_corrections.distortion", "value": 80.0},
        {"operation": "set", "parameter": "lens_corrections.vignetting_ev", "value": -2.0},
        {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 100.0},
        {"operation": "set", "parameter": "lens_corrections.ca_blue", "value": -90.0},
    ]
    shrunk_actions = [
        {"operation": "set_curve", "points": [[0.0, 0.0], [0.5, 0.54], [1.0, 1.0]]},
        {"operation": "set", "parameter": "detail.sharpening", "value": 20.0},
        {"operation": "set", "parameter": "detail.masking", "value": 10.0},
        {"operation": "set", "parameter": "detail.luminance_nr", "value": 10.0},
        {"operation": "set", "parameter": "detail.chroma_nr", "value": 8.0},
        {"operation": "set", "parameter": "lens_corrections.distortion", "value": 10.0},
        {"operation": "set", "parameter": "lens_corrections.vignetting_ev", "value": -0.3},
        {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 15.0},
        {"operation": "set", "parameter": "lens_corrections.ca_blue", "value": -10.0},
    ]

    turn = 0
    seen_drift_payload: dict[str, Any] = {}

    def repair_transport(cfg, key, payload_bytes, cancel):
        nonlocal turn
        turn += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        if turn == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": amplified_actions,
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        if turn == 2:
            for item in doc.get("contents", []):
                for part in item.get("parts", []):
                    fr = part.get("functionResponse")
                    if fr and fr.get("name") == "propose_and_preview_trial":
                        seen_drift_payload.update(fr.get("response") or {})
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": shrunk_actions,
                "workflow": _sample_workflow("recommend", "visual", "visual"),
            })
        return 200, _final_response("gemini", _final_json(
            actions=shrunk_actions,
            workflow=_sample_workflow("recommend", "visual", "visual"),
        ))

    cfg = api.ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
    res = AgentRuntime(
        api.ApiCoach(cfg, "k", transport=repair_transport),
        build_default_tool_registry(),
        run_budget=RunBudget(max_llm_turns=5, max_tool_calls=6, max_trial_renders=4, retouch_mode="coach"),
    ).run(req, state=state, render_trial=render_trial)

    sd = seen_drift_payload.get("steering_drift") or {}
    assert sd.get("within_scope") is False
    mag = sd.get("magnitude_violations") or []
    assert "rgb_curve" in mag
    assert any(t.startswith("detail.") for t in mag)
    assert any(t.startswith("lens_corrections.") for t in mag)
    assert "steering_drift" in (seen_drift_payload.get("reflexion", {}).get("reasons") or ())
    assert res.candidate_refinement is not None
    assert res.candidate_refinement["within_scope"] is True
    assert res.candidate_refinement["magnitude_violations"] == []
    assert any(s.node == "reflect" and s.detail.get("steering_within_scope") is False for s in res.spans)
    assert any(s.node == "reflect" and s.detail.get("steering_within_scope") is True for s in res.spans)
    assert replay_run_record(res.to_record(req))["valid"] is True
