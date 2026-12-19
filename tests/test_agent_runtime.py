"""Tests for AgentRuntime state graph, RunBudget, 4-protocol tool calling, reflexion repair, and replay."""
from __future__ import annotations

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
from photocoach.budget import SessionBudget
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
    assert render_calls == 4  # 2 trials * (before + after) = 4, zero redundant render on finalize!
    assert result.feedback.agent_report.can_apply is True
    assert store.current is state and tuple(store.undo_stack) == before_history

    record = result.to_record(request)
    replayed = replay_run_record(record)
    assert replayed["valid"] and replayed["can_apply"]
    assert "reflect" in replayed["nodes"] and "trial_render" in replayed["nodes"]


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
    with pytest.raises(BudgetExceeded, match="Session request limit reached"):
        rt.run(req, state=state)
    assert budget.attempts == 1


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








