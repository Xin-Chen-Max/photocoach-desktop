"""Offline provider-contract tests. No real keys, providers, or remote requests."""
import base64
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
import pytest

from photocoach import api_coach as api
from photocoach.coach import build_request
from photocoach.state import StateStore


@pytest.fixture
def coach_request():
    store = StateStore()
    store.activate(Path("E:/private-not-sent/photo.ARW"), "private-content-hash")
    store.set_exposure(.3)
    image = np.full((12, 20, 3), 80, dtype=np.uint8)
    return build_request(store.current, store.before_last_edit(), store.events, image, image, "What next?")


def response_body(protocol="responses", *, feedback=None, **changes):
    answer = {field: "A short photographic observation." for field in api.FEEDBACK_FIELDS}
    if feedback is not None:
        answer = feedback
    if protocol == "gemini":
        response = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": json.dumps(answer, ensure_ascii=False)}]}}]}
    elif protocol == "responses":
        response = {"status": "completed", "output": [{"type": "message", "status": "completed",
            "content": [{"type": "output_text", "text": json.dumps(answer)}]}],
            "usage": {"input_tokens": 1200, "output_tokens": 180}}
    else:
        response = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 180}}
    response.update(changes)
    return json.dumps(response).encode()


@pytest.mark.parametrize("protocol", ["responses", "chat_completions"])
@pytest.mark.parametrize("include_before", [True, False])
def test_payload_images_context_and_result_binding(coach_request, protocol, include_before):
    config = api.ApiConfig(model="chosen-test-model", protocol=protocol)
    captured = []
    def transport(config, key, payload, cancel):
        captured.append(json.loads(payload))
        return 200, response_body(protocol)
    client = api.ApiCoach(config, "dummy-test-key", transport)
    result = client.analyze(coach_request, include_before=include_before)
    assert "dummy-test-key" not in repr(client)
    payload = captured[0]
    serialized = json.dumps(payload)
    assert "private-content-hash" not in serialized and "private-not-sent" not in serialized
    assert payload["store"] is False
    content = payload["input"][0]["content"] if protocol == "responses" else payload["messages"][1]["content"]
    context = json.loads(content[0]["text"])
    assert context == api.request_context(coach_request, include_before=include_before)
    assert context["parameters"] == coach_request.parameters
    assert context["before_state_version"] == coach_request.before_state_version
    image_items = [part for part in content if part["type"] in ("input_image", "image_url")]
    assert len(image_items) == (2 if include_before else 1)
    for item in image_items:
        uri = item["image_url"] if protocol == "responses" else item["image_url"]["url"]
        with Image.open(BytesIO(base64.b64decode(uri.split(",")[1]))) as image:
            assert image.size == (20, 12) and not image.getexif()
    assert result.feedback.photo_id == coach_request.photo_id
    assert result.feedback.state_version == coach_request.state_version
    assert result.feedback.source == "AI · chosen-test-model"
    assert result.input_tokens == 1200 and result.output_tokens == 180


@pytest.mark.parametrize("protocol", ["responses", "chat_completions", "gemini"])
@pytest.mark.parametrize("question", ["具体怎么调整rgb？", "How do I adjust the RGB curve?"])
def test_question_and_actionable_answer_survive_all_adapters(coach_request, protocol, question, agent_workflow):
    request = replace(coach_request, question=question)
    answer = {name: "No new visible comparison is established." for name in api.FEEDBACK_FIELDS}
    answer["actions"] = [{"operation": "add", "parameter": "exposure_ev", "value": 0.35}]
    answer["workflow"] = agent_workflow
    answer["answer"] = "这里先按 RGB 总曲线解释；它同时影响三个通道，不是分通道调色。\n先保留黑白端点，再尝试小幅抬高中间调。"
    answer["next_step_or_stop"] = "1. 在 RGB curve 中双击添加中间控制点。\n2. 向上小幅拖动；如果失去层次，用 Undo 撤销。"
    captured = []
    config = (api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-test", "gemini") if protocol == "gemini"
              else api.ApiConfig(model="test", protocol=protocol))
    def transport(config, key, body, cancel):
        captured.append(json.loads(body))
        return 200, response_body(protocol, feedback=answer)
    result = api.ApiCoach(config, "fake", transport).analyze(request)
    payload = captured[0]
    if protocol == "gemini":
        context = json.loads(payload["contents"][0]["parts"][0]["text"])
        schema = payload["generationConfig"]["responseJsonSchema"]
    elif protocol == "responses":
        context = json.loads(payload["input"][0]["content"][0]["text"])
        schema = payload["text"]["format"]["schema"]
    else:
        context = json.loads(payload["messages"][1]["content"][0]["text"])
        schema = payload["response_format"]["json_schema"]["schema"]
    assert context["question"] == question
    assert "actions" in schema["required"]
    action, = result.feedback.actions
    assert action.new_value == pytest.approx(0.65)
    assert "0.65 EV" in action.label
    assert "answer" in schema["required"]
    assert result.feedback.answer == answer["answer"]
    assert result.feedback.next_step_or_stop == answer["next_step_or_stop"]
    assert result.feedback.question == question
    assert answer["answer"] in result.feedback.text()


@pytest.mark.parametrize("protocol", ["responses", "chat_completions", "gemini"])
@pytest.mark.parametrize("problem", ["missing", "empty", "oversized", "spoofed_question"])
def test_direct_answer_is_required_bounded_and_cannot_replace_question(coach_request, protocol, problem):
    answer = {name: "A valid observation." for name in api.FEEDBACK_FIELDS}
    if problem == "missing":
        del answer["answer"]
    elif problem == "empty":
        answer["answer"] = "  "
    elif problem == "oversized":
        answer["answer"] = "x" * 2401
    else:
        answer["question"] = "A different question invented by the model"
    config = (api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-test", "gemini") if protocol == "gemini"
              else api.ApiConfig(model="test", protocol=protocol))
    with pytest.raises(api.ApiError, match="invalid structured"):
        api.ApiCoach(config, "fake", lambda *a: (200, response_body(protocol, feedback=answer))).analyze(coach_request)


@pytest.mark.parametrize("kwargs", [{"endpoint": "http://example.test/v1"}, {"model": ""},
    {"endpoint": "https://user:pass@example.test/v1"}, {"endpoint": "https://example.test/v1?key=x"},
    {"endpoint": "https://example.test/v1#fragment"}, {"timeout_seconds": float("nan")},
    {"timeout_seconds": 121}, {"max_output_tokens": True}, {"protocol": "unsupported"}])
def test_invalid_configuration(kwargs):
    values = {"model": "test"}
    values.update(kwargs)
    with pytest.raises(api.ApiError):
        api.ApiConfig(**values)


@pytest.mark.parametrize("status, code", [(401, "authentication"), (403, "authentication"),
    (429, "rate_limit"), (500, "unavailable"), (302, "http_error"), (400, "http_error")])
def test_failure_sanitized_no_retry(coach_request, status, code):
    calls = []
    def transport(*args):
        calls.append(1)
        return status, b"provider echoed secret-key and private-photo-path"
    with pytest.raises(api.ApiError) as failure:
        api.ApiCoach(api.ApiConfig(model="test"), "dummy", transport).analyze(coach_request)
    assert failure.value.code == code
    assert failure.value.http_status == status
    assert f"HTTP {status}" in str(failure.value)
    assert "secret-key" not in str(failure.value) and len(calls) == 1


@pytest.mark.parametrize("body", [b"not-json", b'{"status":"completed","status":"failed"}',
    response_body(status="incomplete"), response_body(output=[]),
    response_body(output=[{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]),
    response_body(output=[{"type": "message", "content": [{"type": "output_text", "text": "{\"bad\":true}"}]}]),
    b"x" * (api.MAX_RESPONSE_BYTES + 1)], ids=["json", "duplicates", "incomplete", "empty", "refusal", "schema", "oversized"])
def test_malformed_refused_oversized_and_incomplete_responses(coach_request, body):
    with pytest.raises(api.ApiError, match="invalid structured"):
        api.ApiCoach(api.ApiConfig(model="test"), "dummy", lambda *a: (200, body)).analyze(coach_request)


def test_cancellation_before_send_and_secret_exception(coach_request):
    event = threading.Event()
    event.set()
    with pytest.raises(api.ApiError, match="cancelled"):
        api.ApiCoach(api.ApiConfig(model="test"), "dummy", lambda *a: pytest.fail("must not send")).analyze(coach_request, cancel_event=event)
    def failure(*args):
        raise OSError("secret-dummy-key")
    with pytest.raises(api.ApiError) as result:
        api.ApiCoach(api.ApiConfig(model="test"), "dummy", failure).analyze(coach_request)
    assert "secret-dummy-key" not in str(result.value)


def test_default_transport_timeout_is_bounded_and_does_not_follow_redirects(monkeypatch):
    released = threading.Event()
    closed = threading.Event()
    calls = []
    class Connection:
        sock = None
        def __init__(self, *args, **kwargs):
            pass
        def connect(self):
            pass
        def request(self, *args, **kwargs):
            calls.append(1)
            released.wait(4)
        def getresponse(self):
            class Response:
                status = 302
                def read(self, *args):
                    pytest.fail("redirect body must not be read")
            return Response()
        def close(self):
            closed.set()
    monkeypatch.setattr(api.http.client, "HTTPSConnection", Connection)
    start = time.monotonic()
    try:
        with pytest.raises(api.ApiError, match="timed out"):
            api._https_transport(api.ApiConfig(model="test", timeout_seconds=1), "dummy", b"{}", threading.Event())
        assert time.monotonic() - start < 2.5
        with pytest.raises(api.ApiError, match="previous connection"):
            api._https_transport(api.ApiConfig(model="test"), "dummy", b"{}", threading.Event())
    finally:
        released.set()
    deadline = time.monotonic() + 2
    while api._TRANSPORT_LOCK.locked() and time.monotonic() < deadline:
        time.sleep(.01)
    assert not api._TRANSPORT_LOCK.locked() and closed.is_set() and calls == [1]
    assert api._https_transport(api.ApiConfig(model="test"), "dummy", b"{}", threading.Event()) == (302, b"")


@pytest.mark.parametrize("include_before", [True, False])
def test_gemini_native_images_schema_auth_and_usage(coach_request, include_before):
    config = api.ApiConfig(endpoint=api.GEMINI_ENDPOINT, model="gemini-test-model", protocol="gemini")
    assert api.request_endpoint(config) == api.GEMINI_ENDPOINT + "/gemini-test-model:generateContent"
    headers = api.request_headers(config, "dummy-test-key")
    assert headers["x-goog-api-key"] == "dummy-test-key" and "Authorization" not in headers
    captured = []
    def transport(config, key, body, cancel):
        captured.append(json.loads(body))
        answer = {field: "A concise photographic observation." for field in api.FEEDBACK_FIELDS}
        response = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "ignored internal thought", "thought": True}, {"text": json.dumps(answer)}]}}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 120, "thoughtsTokenCount": 40}}
        return 200, json.dumps(response).encode()
    result = api.ApiCoach(config, "dummy-test-key", transport).analyze(coach_request, include_before=include_before)
    payload = captured[0]
    assert "dummy-test-key" not in json.dumps(payload) and "private-content-hash" not in json.dumps(payload)
    assert "messages" not in payload and "max_completion_tokens" not in payload
    assert payload["generationConfig"]["maxOutputTokens"] == config.max_output_tokens
    assert payload["generationConfig"]["responseJsonSchema"] == api.FEEDBACK_SCHEMA
    assert payload["store"] is False
    parts = payload["contents"][0]["parts"]
    assert json.loads(parts[0]["text"]) == api.request_context(coach_request, include_before=include_before)
    images = [part["inlineData"] for part in parts if "inlineData" in part]
    assert len(images) == (2 if include_before else 1)
    for image in images:
        assert image["mimeType"] == "image/png"
        with Image.open(BytesIO(base64.b64decode(image["data"]))) as pixels:
            assert pixels.size == (20, 12) and not pixels.getexif()
    assert result.feedback.state_version == coach_request.state_version
    assert "internal thought" not in result.feedback.text()
    assert result.input_tokens == 1000 and result.output_tokens == 160


@pytest.mark.parametrize("change", ["blocked", "truncated", "no_candidate", "malformed", "tool_call"])
def test_gemini_native_rejects_incomplete_and_unsafe_structure(coach_request, change):
    document = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "{}"}]}}]}
    if change == "blocked":
        document["promptFeedback"] = {"blockReason": "SAFETY"}
    elif change == "truncated":
        document["candidates"][0]["finishReason"] = "MAX_TOKENS"
    elif change == "no_candidate":
        document["candidates"] = []
    elif change == "tool_call":
        document["candidates"][0]["content"]["parts"] = [{"functionCall": {"name": "change_photo"}}]
    config = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-test-model", "gemini")
    with pytest.raises(api.ApiError) as error:
        api.ApiCoach(config, "dummy", lambda *a: (200, json.dumps(document).encode())).analyze(coach_request)
    assert error.value.code == ("output_limit" if change == "truncated" else "invalid_response")


@pytest.mark.parametrize("model", ["Gemini API Key", "gemini-test/name", "test", "gemini-test\n"])
def test_gemini_rejects_display_names_and_unsafe_model_paths(model):
    with pytest.raises(api.ApiError, match="exact model ID"):
        api.ApiConfig(api.GEMINI_ENDPOINT, model, "gemini")


@pytest.mark.parametrize("endpoint", ["https://example.test/models", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"])
def test_native_gemini_requires_native_base(endpoint):
    with pytest.raises(api.ApiError):
        api.ApiConfig(endpoint, "gemini-test", "gemini")


def test_error_diagnostics_distinguish_http400_and_http404_without_body(coach_request):
    for status, expected in ((400, "request parameters"), (404, "not found")):
        with pytest.raises(api.ApiError) as error:
            api.ApiCoach(api.ApiConfig(model="test"), "dummy", lambda *a: (status, b"secret-provider-error")).analyze(coach_request)
        assert expected in str(error.value) and "secret-provider-error" not in str(error.value)



@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-argon"])
def test_gemini_3_and_4_models_use_low_thinking_level_to_prevent_timeout(coach_request, model):
    config = api.ApiConfig(endpoint=api.GEMINI_ENDPOINT, model=model, protocol="gemini", max_output_tokens=8192)
    payload = api.build_payload(config, coach_request)
    assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}


def test_agent_instructions_strip_v1_single_shot_prohibitions_and_specify_schema():
    assert "You do not see that trial" in api.COACH_INSTRUCTIONS
    assert "No second\nmodel request" in api.COACH_INSTRUCTIONS
    assert "You do not see that trial" not in api.AGENT_INSTRUCTIONS
    assert "No second\nmodel request" not in api.AGENT_INSTRUCTIONS
    assert "do not propose Detail changes from these previews" not in api.AGENT_INSTRUCTIONS
    assert "inspect_region_100pct" in api.AGENT_INSTRUCTIONS
    assert "propose_and_preview_trial" in api.AGENT_INSTRUCTIONS
    for key in (*api.FEEDBACK_FIELDS, "actions", "workflow"):
        assert key in api.AGENT_INSTRUCTIONS
    assert "user-controlled UI operations rather than Coach actions" in api.COACH_INSTRUCTIONS
    assert "Export (" in api.COACH_INSTRUCTIONS and "Split Wipe" in api.COACH_INSTRUCTIONS
    for marker in (
        "Edit -> Presets",
        "Warm Film",
        "Crisp Editorial",
        "Muted Matte",
        "High-Contrast B&W",
        "Cool Twilight",
        "photocoach-preset-bundle",
        "Apply WB",
        "Apply masks",
    ):
        assert marker in api.COACH_INSTRUCTIONS and marker in api.AGENT_INSTRUCTIONS


def test_parse_tool_turn_response_strips_markdown_json_fences(coach_request):
    config = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    doc = {field: "Observed midtone response." for field in api.FEEDBACK_FIELDS}
    doc["actions"] = []
    doc["workflow"] = {
        "version": 1, "decision": "stop", "objective": "No edit needed.",
        "findings": [{"region": "whole", "observation": "Balanced.", "interpretation": "Keep as is.",
                      "category": "technical", "confidence": "high"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Check balance."}],
        "uncertainty": "Reduced preview only.",
    }
    fenced = "```json\n" + json.dumps(doc, ensure_ascii=False) + "\n```"
    body = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": fenced}]}}]}).encode()
    resp = api.parse_tool_turn_response(config, coach_request, body, allow_tools=True, require_schema=False)
    assert resp.final_feedback is not None
    assert resp.final_feedback.agent_plan is not None
    assert resp.final_feedback.agent_plan.decision == "stop"


def test_gemini_tool_without_id_omits_fake_id_and_uses_standard_inline_parts(coach_request):
    from photocoach.agent_tools import ToolImage, ToolResult
    config = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    tool_body = json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "inspect_region_100pct", "args": {"x_norm": 0.5, "y_norm": 0.5}}}
        ]}}],
    }).encode()
    parsed = api.parse_tool_turn_response(config, coach_request, tool_body, allow_tools=True)
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].call_id == ""

    crop = np.full((32, 32, 3), 80, dtype=np.uint8)
    payload = api.build_tool_turn_payload(
        config, api.AGENT_INSTRUCTIONS,
        [
            {"role": "user", "text": "check detail"},
            parsed.raw_assistant_message,
            {"role": "tool_results", "results": [
                ToolResult("", "inspect_region_100pct", True, {"ok": True},
                           images=(ToolImage("100% crop", crop),)),
            ]},
        ],
    )
    user_parts = payload["contents"][2]["parts"]
    fr = user_parts[0]["functionResponse"]
    assert "id" not in fr and "parts" not in fr
    assert any("inlineData" in p for p in user_parts[1:])


def test_lifted_output_token_limits_and_ollama_unlimited_mode():
    for proto, ep, mdl in (
        ("responses", "https://api.openai.com/v1/responses", "gpt-4o"),
        ("chat_completions", "https://api.openai.com/v1/chat/completions", "gpt-4o"),
        ("gemini", api.GEMINI_ENDPOINT, "gemini-3.5-flash"),
        ("ollama", "http://127.0.0.1:11435/api/chat", "qwen3.6:27b"),
    ):
        assert api.ApiConfig(ep, mdl, proto, 60, 65536).max_output_tokens == 65536
        with pytest.raises(api.ApiError):
            api.ApiConfig(ep, mdl, proto, 60, 65537)
    assert api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0).max_output_tokens == 0
    for cloud_proto, ep, mdl in (
        ("responses", "https://api.openai.com/v1/responses", "gpt-4o"),
        ("chat_completions", "https://api.openai.com/v1/chat/completions", "gpt-4o"),
        ("gemini", api.GEMINI_ENDPOINT, "gemini-3.5-flash"),
    ):
        with pytest.raises(api.ApiError):
            api.ApiConfig(ep, mdl, cloud_proto, 60, 0)


def _proto_config(protocol: str) -> api.ApiConfig:
    if protocol == "ollama":
        return api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 4096)
    if protocol == "gemini":
        return api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    if protocol == "responses":
        return api.ApiConfig("https://api.openai.com/v1/responses", "gpt-4o", "responses")
    return api.ApiConfig("https://api.openai.com/v1/chat/completions", "gpt-4o", "chat_completions")


def _wrap_text_body(protocol: str, text: str) -> bytes:
    if protocol == "ollama":
        return json.dumps({
            "done": True, "done_reason": "stop",
            "message": {"role": "assistant", "content": text},
            "prompt_eval_count": 20, "eval_count": 40,
        }).encode()
    if protocol == "gemini":
        return json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 40},
        }).encode()
    if protocol == "responses":
        return json.dumps({
            "status": "completed",
            "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 20, "output_tokens": 40},
        }).encode()
    return json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 40},
    }).encode()


@pytest.mark.parametrize("protocol", ["ollama", "gemini", "responses", "chat_completions"])
@pytest.mark.parametrize("wrapper", ["single_think", "multi_think", "single_line_bom_fence", "ws_before_bom", "multiline_fence"])
def test_extract_json_text_and_single_shot_recovery_across_all_four_protocols(coach_request, agent_workflow, protocol, wrapper):
    cfg = _proto_config(protocol)
    doc = {field: "Observed balanced midtones." for field in api.FEEDBACK_FIELDS}
    doc["actions"] = []
    doc["workflow"] = agent_workflow
    raw_json = json.dumps(doc, ensure_ascii=False)
    if wrapper == "single_think":
        text = f"<think>inspecting exposure</think>\n{raw_json}"
    elif wrapper == "multi_think":
        text = f"<think>pass 1</think>\n<think>pass 2</think> {raw_json}"
    elif wrapper == "single_line_bom_fence":
        text = f"\ufeff```json {raw_json} ```"
    elif wrapper == "ws_before_bom":
        text = f"  \ufeff{raw_json}"
    else:
        text = f"<think>done</think>\n```json\n{raw_json}\n```"
    body = _wrap_text_body(protocol, text)
    single = api.ApiCoach(cfg, "" if protocol == "ollama" else "fake-key", lambda *a: (200, body)).analyze(coach_request)
    assert single.feedback.main_change == "Observed balanced midtones."
    turn = api.parse_tool_turn_response(cfg, coach_request, body, allow_tools=False, require_schema=True)
    assert turn.final_feedback is not None and turn.final_feedback.agent_plan is not None


@pytest.mark.parametrize("protocol", ["ollama", "gemini", "responses", "chat_completions"])
@pytest.mark.parametrize("bad_kind", ["unclosed_think", "trailing_prose", "leading_prose_fence", "duplicate_key", "nan_val", "oversized_field"])
def test_malformed_json_wrappers_rejected_with_cloud_zero_leakage(coach_request, agent_workflow, protocol, bad_kind):
    cfg = _proto_config(protocol)
    doc = {field: "Valid line." for field in api.FEEDBACK_FIELDS}
    doc["actions"] = []
    doc["workflow"] = agent_workflow
    raw = json.dumps(doc)
    if bad_kind == "unclosed_think":
        text = f"<think>never closed {raw}"
    elif bad_kind == "trailing_prose":
        text = f"```json\n{raw}\n```\nHope this helps!"
    elif bad_kind == "leading_prose_fence":
        text = f"Here is the JSON:\n```json\n{raw}\n```"
    elif bad_kind == "duplicate_key":
        text = '{"answer":"a","answer":"b"}'
    elif bad_kind == "nan_val":
        text = raw.replace('"Valid line."', "NaN", 1)
    else:
        bad_doc = {**doc, "answer": "z" * (api.MAX_FEEDBACK_FIELD_CHARS + 1)}
        text = json.dumps(bad_doc)
    body = _wrap_text_body(protocol, text)
    with pytest.raises(api.ApiError) as single_err:
        api._parse_response(cfg, coach_request, body)
    assert single_err.value.code == "invalid_response"
    with pytest.raises(api.ApiError) as turn_err:
        api.parse_tool_turn_response(cfg, coach_request, body, allow_tools=False, require_schema=True)
    assert turn_err.value.code == "invalid_response"
    if protocol == "ollama":
        assert single_err.value.local_detail != "" and turn_err.value.local_detail != ""
    else:
        assert single_err.value.local_detail == "" and turn_err.value.local_detail == ""


@pytest.mark.parametrize("protocol", ["ollama", "gemini", "responses", "chat_completions"])
def test_output_limit_truncation_mapped_consistently_across_all_four_protocols(coach_request, protocol):
    cfg = _proto_config(protocol)
    if protocol == "ollama":
        body = json.dumps({"done": True, "done_reason": "length", "message": {"role": "assistant", "content": '{"answer":"'}, "eval_count": 4096}).encode()
    elif protocol == "gemini":
        body = json.dumps({"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": '{"answer":"'}]}}]}).encode()
    elif protocol == "responses":
        body = json.dumps({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}).encode()
    else:
        body = json.dumps({"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": '{"answer":"'}}]}).encode()
    with pytest.raises(api.ApiError) as e1:
        api._parse_response(cfg, coach_request, body)
    assert e1.value.code == "output_limit"
    if protocol != "ollama":
        assert e1.value.local_detail == ""
    for allow_tools in (True, False):
        for req_schema in (True, False):
            with pytest.raises(api.ApiError) as e2:
                api.parse_tool_turn_response(cfg, coach_request, body, allow_tools=allow_tools, require_schema=req_schema)
            assert e2.value.code == "output_limit"
            if protocol != "ollama":
                assert e2.value.local_detail == ""
    if protocol == "responses":
        incomplete_no_details = json.dumps({"status": "incomplete", "output": []}).encode()
        with pytest.raises(api.ApiError) as e_inc:
            api.parse_tool_turn_response(cfg, coach_request, incomplete_no_details, allow_tools=True, require_schema=True)
        assert e_inc.value.code == "invalid_response" and e_inc.value.local_detail == ""
    if protocol == "chat_completions":
        no_msg_len = json.dumps({"choices": [{"finish_reason": "length"}]}).encode()
        with pytest.raises(api.ApiError) as e_len1:
            api._parse_response(cfg, coach_request, no_msg_len)
        with pytest.raises(api.ApiError) as e_len2:
            api.parse_tool_turn_response(cfg, coach_request, no_msg_len, allow_tools=True)
        assert e_len1.value.code == "output_limit" and e_len2.value.code == "output_limit"


@pytest.mark.parametrize("protocol", ["ollama", "responses", "chat_completions"])
def test_parse_tool_turn_response_empty_and_malformed_tool_arguments_fuzz(coach_request, protocol):
    cfg = _proto_config(protocol)

    def _tool_body(raw_args):
        if protocol == "ollama":
            return json.dumps({"done": True, "done_reason": "tool_calls", "message": {
                "role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "detect_scene_lighting_anchors", "arguments": raw_args}}],
            }}).encode()
        if protocol == "responses":
            return json.dumps({"status": "completed", "output": [
                {"type": "function_call", "call_id": "c1", "name": "detect_scene_lighting_anchors", "arguments": raw_args},
            ]}).encode()
        return json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "detect_scene_lighting_anchors", "arguments": raw_args}}],
        }}]}).encode()

    for empty_arg in ("", "   "):
        parsed = api.parse_tool_turn_response(cfg, coach_request, _tool_body(empty_arg), allow_tools=True)
        assert len(parsed.tool_calls) == 1 and parsed.tool_calls[0].arguments == {}

    # Syntax errors can be returned to the model as a failed call. Ambiguous
    # objects, non-objects and non-finite values still fail closed.
    for bad_arg in (None, "[1,2]", "123", '"str"', "null", '{"x":1,"x":2}', '{"x":NaN}',
                    '{"x":1e999}', '{"x":-1e999}', '{"x":' + '[' * 2000 + '0' + ']' * 2000 + '}'):
        with pytest.raises(api.ApiError) as err:
            api.parse_tool_turn_response(cfg, coach_request, _tool_body(bad_arg), allow_tools=True)
        assert err.value.code == "invalid_response"

    with pytest.raises(api.ApiError) as disallowed:
        api.parse_tool_turn_response(cfg, coach_request, _tool_body("{}"), allow_tools=False)
    assert disallowed.value.code == "invalid_response"


@pytest.mark.parametrize("protocol", ["ollama", "gemini", "responses", "chat_completions", "legacy"])
def test_malformed_tool_json_blocks_only_that_call_and_allows_empty_retry(coach_request, protocol):
    from photocoach.agent_runtime import AgentRuntime, RunBudget, replay_run_record

    cfg = _proto_config("chat_completions" if protocol == "legacy" else protocol)
    name = "analyze_color_zones"  # {} is valid and must never be executed as a substitute.

    def body(raw):
        call = {"name": name, "arguments": raw}
        if protocol == "gemini":
            doc = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"functionCall": {"id": "c1", "name": name, "args": raw}, "thoughtSignature": "sig-a"}
            ]}}]}
        elif protocol == "responses":
            doc = {"status": "completed", "output": [dict(call, type="function_call", call_id="c1")]}
        elif protocol == "legacy":
            doc = {"choices": [{"finish_reason": "function_call", "message": {
                "role": "assistant", "content": None, "function_call": call,
            }}]}
        else:
            msg = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": call},
            ]}
            if protocol == "ollama":
                doc = {"done": True, "done_reason": "tool_calls", "message": msg}
            else:
                doc = {"choices": [{"finish_reason": "tool_calls", "message": msg}]}
        return json.dumps(doc).encode()

    broken = body('{"region":malformed-private-text')
    with pytest.raises(api.ApiError, match="invalid structured feedback"):
        api.parse_tool_turn_response(cfg, coach_request, broken, require_schema=True)
    sent = []
    answer = {key: "Stop here." for key in api.FEEDBACK_FIELDS}
    replies = iter([broken, body("{}"), _wrap_text_body(cfg.protocol, json.dumps(answer))])

    def transport(config, key, payload, cancel):
        sent.append(payload.decode())
        return 200, next(replies)

    adapter = api.ApiCoach(cfg, "" if protocol == "ollama" else "k", transport)
    result = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=3)).run(coach_request)
    first, retry, _ = result.turn_diagnostics
    assert first["tool_calls"][0]["error"] == "invalid_arguments"
    assert first["tool_calls"][0]["validation_reason"] == "malformed_json"
    assert retry["tool_calls"][0]["ok"]
    assert result.tool_calls_used == 2 and result.trial_renders_used == 0
    assert "malformed_json" in sent[1] and "malformed-private-text" not in "".join(sent)
    if protocol == "gemini":
        assert "sig-a" in sent[1]
    record = result.to_record(coach_request)
    assert "malformed-private-text" not in json.dumps(record)
    replay_run_record(record)


@pytest.mark.parametrize("protocol", ["gemini", "responses", "chat_completions", "ollama"])
def test_malformed_argument_does_not_suppress_valid_sibling(coach_request, protocol):
    from photocoach.agent_runtime import AgentRuntime, RunBudget

    cfg = _proto_config(protocol)
    calls = [("bad-1", '{"private-text":'), ("good-2", "{}")]
    name = "analyze_color_zones"
    if protocol == "gemini":
        body = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"id": cid, "name": name, "args": raw}, "thoughtSignature": f"sig-{cid}"}
            for cid, raw in calls
        ]}}]}
    elif protocol == "responses":
        body = {"status": "completed", "output": [
            {"type": "function_call", "call_id": cid, "name": name, "arguments": raw} for cid, raw in calls
        ]}
    else:
        message = {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}} for cid, raw in calls
        ]}
        body = ({"done": True, "done_reason": "tool_calls", "message": message} if protocol == "ollama"
                else {"choices": [{"finish_reason": "tool_calls", "message": message}]})
    sent = []
    answer = {key: "Stop here." for key in api.FEEDBACK_FIELDS}
    replies = iter([json.dumps(body).encode(), _wrap_text_body(protocol, json.dumps(answer))])

    def transport(config, key, payload, cancel):
        sent.append(payload.decode())
        return 200, next(replies)

    adapter = api.ApiCoach(cfg, "" if protocol == "ollama" else "k", transport)
    result = AgentRuntime(adapter, run_budget=RunBudget(max_llm_turns=2)).run(coach_request)
    bad, good = result.turn_diagnostics[0]["tool_calls"]
    assert not bad["ok"] and bad["validation_reason"] == "malformed_json" and good["ok"]
    assert result.tool_calls_used == 2 and not result.fault_recovery["repeated_tool_calls_blocked"]
    assert "private-text" not in sent[1] and "malformed_json" in sent[1]
    assert all(cid in sent[1] for cid, _ in calls)
    if protocol == "gemini":
        assert all(f"sig-{cid}" in sent[1] for cid, _ in calls)


@pytest.mark.parametrize("turns", [2, 5])
@pytest.mark.parametrize("mistake,hint", [
    ({"preference": ""}, "empty feedback field 'preference'"),
    ({"workflow": {}, "actions": []}, "Incomplete coaching workflow"),
    ({"actions": [{"operation": "set", "parameter": "contrast", "value": "bad"}]}, "Invalid numeric adjustment"),
    ({"unexpected-private-field": 1}, "invalid feedback keys"),
])
def test_invalid_intermediate_feedback_passes_bounded_correction_to_next_turn(coach_request, mistake, hint, turns):
    from photocoach.agent_runtime import AgentRuntime, RunBudget
    from photocoach.budget import SessionBudget

    cfg = _proto_config("gemini")
    answer = {key: "Stop here." for key in api.FEEDBACK_FIELDS}
    bad = response_body("gemini", feedback={**answer, **mistake})
    sent = []

    def transport(config, key, payload, cancel):
        sent.append(json.loads(payload))
        return 200, bad if len(sent) == 1 else response_body("gemini", feedback=answer)

    result = AgentRuntime(api.ApiCoach(cfg, "k", transport), run_budget=RunBudget(max_llm_turns=turns),
                          session_budget=SessionBudget(call_limit=2)).run(coach_request)
    correction = sent[1]["contents"][-1]["parts"][0]["text"]
    assert hint in correction and "unexpected-private-field" not in correction
    assert "invoke" not in correction.lower()
    assert "tools" not in sent[1]
    assert result.turns_used == 2
    assert "unexpected-private-field" not in json.dumps(result.to_record(coach_request))
    with pytest.raises(api.ApiError) as err:
        api.parse_tool_turn_response(cfg, coach_request, bad, require_schema=True)
    assert err.value.code == "invalid_response" and not err.value.local_detail


def test_gemini_tool_calls_rejected_when_allow_tools_false_or_non_dict_args(coach_request):
    cfg = _proto_config("gemini")
    valid_body = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"functionCall": {"id": "c1", "name": "detect_scene_lighting_anchors", "args": {}}}
    ]}}]}).encode()
    with pytest.raises(api.ApiError) as err1:
        api.parse_tool_turn_response(cfg, coach_request, valid_body, allow_tools=False)
    assert err1.value.code == "invalid_response"
    for bad_args in (["not-a-dict"], None):
        bad_args_body = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"id": "c1", "name": "detect_scene_lighting_anchors", "args": bad_args}}
        ]}}]}).encode()
        with pytest.raises(api.ApiError) as err2:
            api.parse_tool_turn_response(cfg, coach_request, bad_args_body, allow_tools=True)
        assert err2.value.code == "invalid_response"


def test_request_context_includes_or_omits_selected_region_and_rejects_bad_roi(coach_request):
    from dataclasses import replace

    from photocoach.coach import MockCoach

    req_none = replace(coach_request, roi=None)
    ctx_none = api.request_context(req_none)
    assert "selected_region" not in ctx_none

    req_roi = replace(coach_request, roi=(0.25, 0.10, 0.75, 0.45))
    ctx_roi = api.request_context(req_roi)
    assert ctx_roi["selected_region"]["box"] == [0.25, 0.1, 0.75, 0.45]
    assert ctx_roi["selected_region"]["coordinate_space"] == "normalized_current_preview"
    assert ctx_roi["selected_region"]["nearest_grid_region"] == "top_center"

    payload = api.build_payload(
        api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini"),
        req_roi,
    )
    parts_blob = "\n".join(str(p) for c in payload.get("contents", []) for p in c.get("parts", []))
    assert "selected_region" in parts_blob

    bad_req = replace(coach_request, roi=(0.9, 0.2, 0.3, 0.8))
    with pytest.raises(api.ApiError) as err:
        api.request_context(bad_req)
    assert err.value.code == "input"

    fb = MockCoach().analyze(req_roi)
    assert any("selected region" in line.lower() for line in fb.evidence)


@pytest.mark.parametrize("protocol", ["ollama", "gemini", "responses", "chat_completions"])
def test_schema_drift_normalization_across_protocols_and_strict_guards(coach_request, agent_workflow, protocol):
    from photocoach.agent_tools import ToolResult, build_default_tool_registry

    cfg = _proto_config(protocol)
    reg_tools = [s for s in build_default_tool_registry().specs() if s.name in ("analyze_color_zones", "inspect_raw_headroom")]

    # 1. Native structured tool calls with namespace prefix + omitted arguments + fenced JSON strings
    if protocol == "ollama":
        drift_body = json.dumps({
            "done": True,
            "done_reason": "stop",  # drift on stop when tool_calls present
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "functions.analyze_color_zones"}},
                    {"id": "c2", "function": {"name": "default_api:inspect_raw_headroom", "arguments": "```json\n{\"region\": \"whole\"}\n```"}},
                ],
            },
        }).encode()
    elif protocol == "gemini":
        drift_body = json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"functionCall": {"id": "c1", "name": "default_api.analyze_color_zones"}},
                {"functionCall": {"id": "c2", "name": "tools.inspect_raw_headroom", "args": "```json\n{\"region\": \"whole\"}\n```"}},
            ]}}],
        }).encode()
    elif protocol == "responses":
        drift_body = json.dumps({
            "status": "completed",
            "output": [
                {"type": "function_call", "call_id": "c1", "name": "functions.analyze_color_zones"},
                {"type": "function_call", "call_id": "c2", "name": "tools.inspect_raw_headroom", "arguments": "<think>x</think>\n```json\n{\"region\": \"whole\"}\n```"},
            ],
        }).encode()
    else:
        drift_body = json.dumps({
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant",
                "content": None,
                "function_call": {"name": "functions.analyze_color_zones", "arguments": "```json\n{\"region\": \"whole\"}\n```"},
            }}],
        }).encode()

    parsed = api.parse_tool_turn_response(cfg, coach_request, drift_body, allow_tools=True)
    assert parsed.tool_calls[0].name == "analyze_color_zones"
    assert "prefixed_tool_name" in parsed.diagnostics.get("schema_drift", [])
    if protocol == "gemini":
        assert "gemini_string_args" in parsed.diagnostics["schema_drift"]
    if protocol == "chat_completions":
        assert "legacy_function_call" in parsed.diagnostics["schema_drift"]
    else:
        assert parsed.tool_calls[0].arguments == {}
        assert parsed.tool_calls[1].name == "inspect_raw_headroom"
        assert parsed.tool_calls[1].arguments == {"region": "whole"}
        assert "omitted_tool_arguments" in parsed.diagnostics["schema_drift"]
        assert "wrapped_tool_arguments" in parsed.diagnostics["schema_drift"]

    # Roundtrip synthesized raw_assistant_message into Turn-2 payload without schema error
    history = [
        parsed.raw_assistant_message,
        {"role": "tool_results", "results": [
            ToolResult(parsed.tool_calls[0].call_id, parsed.tool_calls[0].name, True, {"ok": True}),
        ]},
    ]
    turn2_payload = api.build_tool_turn_payload(cfg, api.AGENT_INSTRUCTIONS, history, reg_tools)
    assert isinstance(turn2_payload, dict) and turn2_payload

    # 2. Inline <tool_call> and standalone tool JSON recovery on tool turns, blocked on strict final turns
    inline_text = (
        "<think>Check zone luminance.</think>\n"
        "<tool_call>{\"name\": \"functions.analyze_color_zones\", \"arguments\": \"```json\\n{\\\"region\\\": \\\"whole\\\"}\\n```\"}</tool_call>"
    )
    inline_resp = api.parse_tool_turn_response(cfg, coach_request, _wrap_text_body(protocol, inline_text), allow_tools=True, require_schema=False)
    assert len(inline_resp.tool_calls) == 1
    assert inline_resp.tool_calls[0].name == "analyze_color_zones"
    assert inline_resp.tool_calls[0].arguments == {"region": "whole"}
    assert {"inline_text_tool_call", "prefixed_tool_name", "wrapped_tool_arguments"} <= set(inline_resp.diagnostics["schema_drift"])

    standalone_text = json.dumps({"tool": "default_api:inspect_raw_headroom", "parameters": {"region": "whole"}})
    standalone_resp = api.parse_tool_turn_response(cfg, coach_request, _wrap_text_body(protocol, standalone_text), allow_tools=True, require_schema=False)
    assert standalone_resp.tool_calls[0].name == "inspect_raw_headroom"
    assert standalone_resp.tool_calls[0].arguments == {"region": "whole"}

    prose_fallback = api.parse_tool_turn_response(
        cfg, coach_request, _wrap_text_body(protocol, inline_text), allow_tools=False, require_schema=False
    )
    assert prose_fallback.tool_calls == () and prose_fallback.final_feedback is None
    with pytest.raises(api.ApiError) as strict_err:
        api.parse_tool_turn_response(cfg, coach_request, _wrap_text_body(protocol, inline_text), allow_tools=True, require_schema=True)
    assert strict_err.value.code == "invalid_response"

    # Unknown namespace prefix is NOT stripped, and unsafe tool characters are rejected cleanly
    unstripped = api.parse_tool_turn_response(
        cfg, coach_request, _wrap_text_body(protocol, '<tool_call>{"name": "evil.mutate", "arguments": {}}</tool_call>'), allow_tools=True
    )
    assert unstripped.tool_calls[0].name == "evil.mutate"

    bad_chars_inline = api.parse_tool_turn_response(
        cfg, coach_request, _wrap_text_body(protocol, '<tool_call>{"name": "bad/tool!", "arguments": {}}</tool_call>'), allow_tools=True
    )
    assert bad_chars_inline.tool_calls == ()
    if protocol == "ollama":
        bad_native = json.dumps({"done": True, "done_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "bad/tool!", "arguments": {}}}],
        }}).encode()
    elif protocol == "gemini":
        bad_native = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"id": "c1", "name": "bad/tool!", "args": {}}},
        ]}}]}).encode()
    elif protocol == "responses":
        bad_native = json.dumps({"status": "completed", "output": [
            {"type": "function_call", "call_id": "c1", "name": "bad/tool!", "arguments": "{}"},
        ]}).encode()
    else:
        bad_native = json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bad/tool!", "arguments": "{}"}}],
        }}]}).encode()
    with pytest.raises(api.ApiError) as bad_err:
        api.parse_tool_turn_response(cfg, coach_request, bad_native, allow_tools=True)
    assert bad_err.value.code == "invalid_response"

    # Protocol container normalization (ollama string args -> dict; responses/chat dict args & omitted call_id -> serialized)
    if protocol == "ollama":
        str_arg_body = json.dumps({"done": True, "done_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "tool_calls": [{"id": "s1", "function": {"name": "analyze_color_zones", "arguments": '{"region": "whole"}'}}],
        }}).encode()
        str_parsed = api.parse_tool_turn_response(cfg, coach_request, str_arg_body, allow_tools=True)
        assert isinstance(str_parsed.raw_assistant_message["raw_message"]["tool_calls"][0]["function"]["arguments"], dict)
        assert "ollama_string_args" in str_parsed.diagnostics["schema_drift"]
    elif protocol in ("responses", "chat_completions"):
        if protocol == "responses":
            obj_body = json.dumps({"status": "completed", "output": [
                {"type": "function_call", "name": "analyze_color_zones", "arguments": {"region": "whole"}},
            ]}).encode()
        else:
            obj_body = json.dumps({"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"type": "function", "function": {"name": "analyze_color_zones", "arguments": {"region": "whole"}}}],
            }}]}).encode()
        obj_parsed = api.parse_tool_turn_response(cfg, coach_request, obj_body, allow_tools=True)
        assert {"object_tool_arguments", "omitted_call_id"} <= set(obj_parsed.diagnostics["schema_drift"])
        raw_call = (
            obj_parsed.raw_assistant_message["raw_output"][0]
            if protocol == "responses"
            else obj_parsed.raw_assistant_message["raw_message"]["tool_calls"][0]["function"]
        )
        assert isinstance(raw_call["arguments"], str)
        raw_id = raw_call["call_id"] if protocol == "responses" else obj_parsed.raw_assistant_message["raw_message"]["tool_calls"][0]["id"]
        assert raw_id == obj_parsed.tool_calls[0].call_id

    # Trailing-empty prefix and chat_completions empty function_call rejected cleanly
    assert api.parse_tool_turn_response(cfg, coach_request, _wrap_text_body(protocol, '<tool_call>{"name": "functions.", "arguments": {}}</tool_call>'), allow_tools=True).tool_calls == ()
    if protocol == "chat_completions":
        empty_fc_body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hi", "function_call": {}}}]}).encode()
        with pytest.raises(api.ApiError) as fc_err:
            api.parse_tool_turn_response(cfg, coach_request, empty_fc_body, allow_tools=False)
        assert fc_err.value.code == "invalid_response"

    # Inline call ID validation + deduplication across multi-call blocks
    multi_inline = (
        '<tool_call>{"id": "dup", "name": "analyze_color_zones", "arguments": {"region": "whole"}}</tool_call>'
        '<tool_call>{"id": "dup", "name": "inspect_raw_headroom", "arguments": {"region": "whole"}}</tool_call>'
    )
    multi_resp = api.parse_tool_turn_response(cfg, coach_request, _wrap_text_body(protocol, multi_inline), allow_tools=True)
    assert len(multi_resp.tool_calls) == 2
    assert len({c.call_id for c in multi_resp.tool_calls}) == 2

    from photocoach.ollama_client import LocalError, chat_result
    with pytest.raises(LocalError):
        chat_result({"done": True, "done_reason": "stop", "message": None}, allow_tool_calls=False)


def test_round35_candidate_refinement_context_and_mock_coach():
    from photocoach.coach import MockCoach, build_request
    from photocoach.coach_actions import build_candidate_refinement_context
    from photocoach.state import EditValues, StateStore

    assert "candidate_refinement" in api.COACH_INSTRUCTIONS
    assert "candidate_refinement" in api.AGENT_INSTRUCTIONS

    store = StateStore()
    state = store.activate(Path(r"C:\Private\secret_steer.ARW"), "secret-hash-steer-999")
    prev = np.full((64, 64, 3), 120, dtype=np.uint8)
    anchor = EditValues(exposure_ev=0.35, highlights=-0.25, vibrance=0.20)
    cand_ref = build_candidate_refinement_context(
        "protect_highlights",
        state.values,
        anchor,
        trial_index=2,
        candidate_score=89.0,
        candidate_can_apply=True,
        selected_subset_only=True,
        target_labels=("Exposure +0.35 EV", "Highlights -0.25"),
    )
    req = build_request(
        state, state, store.events, prev, prev,
        question="Refine Trial 2 (89.0/100, valid): Keep the look with nuanced highlights.",
        source_size=(64, 64),
        candidate_refinement=cand_ref,
    )
    ctx = api.request_context(req, include_before=False)
    assert ctx["candidate_refinement"]["steer_id"] == "protect_highlights"
    assert ctx["candidate_refinement"]["trial_index"] == 2
    assert ctx["candidate_refinement"]["selected_subset_only"] is True
    blob = json.dumps(ctx)
    assert "secret_steer.ARW" not in blob and "secret-hash-steer-999" not in blob

    mock = MockCoach()
    fb = mock.analyze(req)
    assert any("Candidate refinement context (Trial #2, uncommitted)" in line for line in fb.evidence)
    assert store.current.values == EditValues()


def test_api_coach_and_mock_surface_channel_clipping_grounding():
    import numpy as np
    from pathlib import Path
    from photocoach.api_coach import (
        AGENT_INSTRUCTIONS,
        COACH_INSTRUCTIONS,
        _COACH_SCOPE_LIMITS,
        _V1_TRIAL_RULES,
        request_context,
    )
    from photocoach.coach import MockCoach, build_request
    from photocoach.state import StateStore

    assert "histogram_clipping" in COACH_INSTRUCTIONS
    assert "roi_histogram_clipping" in COACH_INSTRUCTIONS
    assert "inspect_region_diagnostics" in AGENT_INSTRUCTIONS
    assert "all_channels_ceiling_fraction" in AGENT_INSTRUCTIONS
    assert "single_channel_ceiling_fraction" in AGENT_INSTRUCTIONS
    assert "surviving_texture_channels" in AGENT_INSTRUCTIONS
    assert _V1_TRIAL_RULES and _COACH_SCOPE_LIMITS

    store = StateStore()
    store.activate(Path("secret_clip_777.arw"), "e" * 64)
    state = store.current
    roi = (0.25, 0.0, 0.75, 0.25)

    before = np.full((64, 64, 3), [65, 50, 40], dtype=np.uint8)
    before[0:16, 16:48] = [222, 130, 82]

    after_sunset = np.full((64, 64, 3), [78, 60, 48], dtype=np.uint8)
    after_sunset[0:16, 16:48] = [255, 165, 112]  # single-channel R

    req_sunset = build_request(
        state, state, store.events, before, after_sunset,
        question="Analyze this sunset horizon ROI.",
        source_size=(64, 64),
        roi=roi,
    )
    ctx_full = request_context(req_sunset, include_before=True)
    ev_full = ctx_full["application_evidence"]
    assert ev_full["histogram_clipping"]["highlight_clip_kind"] == "single_channel"
    assert ev_full["roi_histogram_clipping"]["highlight_clip_kind"] == "single_channel"
    assert "before_histogram_clipping" in ev_full

    ctx_curr = request_context(req_sunset, include_before=False)
    ev_curr = ctx_curr["application_evidence"]
    assert "before_histogram_clipping" not in ev_curr
    assert "histogram_clipping" in ev_curr

    mock = MockCoach()
    fb_sunset = mock.analyze(req_sunset)
    roi_lines_sunset = [line for line in fb_sunset.evidence if "Observed (selected region" in line]
    assert roi_lines_sunset
    assert any(
        "single channel R" in line
        and "texture left in G/B" in line
        and "all-channel neutral 0.0%" in line
        for line in roi_lines_sunset
    )

    after_neutral = after_sunset.copy()
    after_neutral[0:16, 16:48] = [255, 255, 255]
    req_neutral = build_request(
        state, state, store.events, before, after_neutral,
        question="Analyze this blown window ROI.",
        source_size=(64, 64),
        roi=roi,
    )
    fb_neutral = mock.analyze(req_neutral)
    roi_lines_neutral = [line for line in fb_neutral.evidence if "Observed (selected region" in line]
    assert roi_lines_neutral
    assert any("all-channel neutral 100.0%" in line for line in roi_lines_neutral)


def test_api_coach_and_mock_surface_curve_diagnostics():
    import json
    import numpy as np
    from dataclasses import replace
    from pathlib import Path
    from photocoach.api_coach import (
        AGENT_INSTRUCTIONS,
        COACH_INSTRUCTIONS,
        RETOUCH_AGENT_INSTRUCTIONS,
        _COACH_SCOPE_LIMITS,
        _V1_TRIAL_RULES,
        request_context,
    )
    from photocoach.coach import MockCoach, build_request
    from photocoach.state import StateStore

    assert "curve_diagnostics" in COACH_INSTRUCTIONS
    assert "Curve Grounding Rule" in AGENT_INSTRUCTIONS
    assert "curve_grounding" in AGENT_INSTRUCTIONS
    assert "Curve Grounding Rule" in RETOUCH_AGENT_INSTRUCTIONS
    assert _V1_TRIAL_RULES and _COACH_SCOPE_LIMITS

    store = StateStore()
    store.activate(Path("secret_curve_surface.arw"), "c" * 64)
    st_id = store.current
    assert st_id is not None
    px = np.tile(np.linspace(12, 235, 64, dtype=np.uint8), (64, 1))[:, :, None].repeat(3, axis=2)

    req_id = build_request(st_id, st_id, store.events, px, px, question="Analyze curve tones.", source_size=(64, 64))
    ctx_id = request_context(req_id, include_before=False)
    assert ctx_id["application_evidence"]["curve_diagnostics"]["status"] == "identity"

    mock = MockCoach()
    fb_id = mock.analyze(req_id)
    assert not any("Observed (RGB curve):" in line for line in fb_id.evidence)

    st_washed = replace(
        st_id,
        rgb_curve=((0.0, 0.14), (0.5, 0.52), (1.0, 1.0)),
        contrast=0.20,
    )
    req_washed = build_request(st_washed, st_washed, store.events, px, px, question="Why do blacks look hazy?", source_size=(64, 64))
    ctx_washed = request_context(req_washed, include_before=False)
    cd = ctx_washed["application_evidence"]["curve_diagnostics"]
    assert cd["status"] == "washed_black" and abs(cd["black_point_y"] - 0.14) < 1e-4
    assert "secret_curve_surface" not in json.dumps(ctx_washed)

    fb_washed = mock.analyze(req_washed)
    assert any("Observed (RGB curve):" in line and "washed_black" in line for line in fb_washed.evidence)
    fb_follow = mock.analyze(
        build_request(st_washed, st_id, store.events, px, px, question="Did the haze go away?", source_size=(64, 64))
    )
    assert any("Observed (RGB curve):" in line and "washed_black" in line for line in fb_follow.evidence)


def test_api_coach_and_mock_surface_shadow_crush_grounding():
    """Verify prompt instructions, request_context shadow_grounding, secret redaction, and MockCoach ROI lines."""
    from photocoach.coach import MockCoach, validate_coach_roi

    assert "shadow_crush_kind" in api.COACH_INSTRUCTIONS
    assert "shadow_chromatic_tone" in api.COACH_INSTRUCTIONS
    assert "all_near_black_percent" in api.COACH_INSTRUCTIONS
    assert "Shadow Grounding Rule" in api.AGENT_INSTRUCTIONS
    assert "Shadow Grounding Rule" in api.RETOUCH_AGENT_INSTRUCTIONS
    assert "blocked_blacks" in api.AGENT_INSTRUCTIONS
    assert "near_black_crush" in api.AGENT_INSTRUCTIONS
    assert "surviving_shadow_channels" in api.AGENT_INSTRUCTIONS
    assert "No second\nmodel request or automatic retry occurs." in api._V1_TRIAL_RULES
    assert "Never force numbers, a complete grading recipe or an edit." in api._COACH_SCOPE_LIMITS

    store = StateStore()
    store.activate(Path("C:/private/secret_shadow_surface/shot_" + ("s" * 32) + ".ARW"), "s" * 64)
    base_px = np.full((80, 120, 3), 84, dtype=np.uint8)

    warm_px = base_px.copy()
    warm_px[24:56, 36:84] = [76, 38, 0]
    roi = validate_coach_roi([0.3, 0.3, 0.7, 0.7])
    req_warm = build_request(store.current, store.current, store.events, base_px, warm_px,
                             roi=roi, question="Keep warm split-tone shadows?", source_size=(120, 80))
    ctx_warm = api.request_context(req_warm, include_before=True)
    ae_warm = ctx_warm["application_evidence"]
    assert ae_warm["histogram_clipping"]["shadow_crush_kind"] in ("single_channel_shadow", "none")
    assert ae_warm["roi_histogram_clipping"]["shadow_crush_kind"] == "single_channel_shadow"
    assert ae_warm["roi_histogram_clipping"]["shadow_chromatic_tone"] == "warm_split_tone"
    assert "before_histogram_clipping" in ae_warm
    assert "secret_shadow_surface" not in json.dumps(ctx_warm)

    mock = MockCoach()
    fb_warm = mock.analyze(req_warm)
    assert any("single channel shadow B=0 [warm split tone]; shadow tone in R/G" in line for line in fb_warm.evidence)

    nb_px = base_px.copy()
    nb_px[24:56, 36:84] = [3, 4, 2]
    req_nb = build_request(store.current, store.current, store.events, base_px, nb_px,
                           roi=roi, question="Check shadows", source_size=(120, 80))
    assert any("near-black <=5 collapse" in line for line in mock.analyze(req_nb).evidence)

    blk_px = base_px.copy()
    blk_px[24:56, 36:84] = [0, 0, 0]
    req_blk = build_request(store.current, store.current, store.events, base_px, blk_px,
                            roi=roi, question="Check shadows", source_size=(120, 80))
    assert any("all-channel black 0" in line for line in mock.analyze(req_blk).evidence)

    req_clean = build_request(store.current, store.current, store.events, base_px, base_px,
                              roi=roi, question="Check shadows", source_size=(120, 80))
    assert any("floor 0.0%, halo risk" in line for line in mock.analyze(req_clean).evidence)


def test_api_coach_and_mock_surface_color_balance_grounding():
    """Verify prompt instructions, request_context color_balance, secret redaction, and MockCoach skin/cast ROI lines."""
    from photocoach.coach import MockCoach, validate_coach_roi

    assert "color_balance" in api.COACH_INSTRUCTIONS
    assert "roi_color_balance" in api.COACH_INSTRUCTIONS
    assert "Color Balance Grounding Rule" in api.AGENT_INSTRUCTIONS
    assert "Color Balance Grounding Rule" in api.RETOUCH_AGENT_INSTRUCTIONS
    assert "wb_grading_conflict" in api.AGENT_INSTRUCTIONS
    assert "wb_grading_interaction" in api.AGENT_INSTRUCTIONS
    assert "No second\nmodel request or automatic retry occurs." in api._V1_TRIAL_RULES
    assert "Never force numbers, a complete grading recipe or an edit." in api._COACH_SCOPE_LIMITS

    store = StateStore()
    store.activate(Path("C:/private/secret_color_balance/shot_" + ("m" * 32) + ".ARW"), "m" * 64)
    neutral_px = np.full((80, 120, 3), 120, dtype=np.uint8)
    base_px = neutral_px.copy()
    base_px[24:56, 36:84] = [218, 164, 135]
    skin_px = base_px.copy()
    skin_px[24:56, 36:84] = [208, 169, 136]
    roi = validate_coach_roi([0.3, 0.3, 0.7, 0.7])
    req_skin = build_request(store.current, store.current, store.events, base_px, skin_px,
                             roi=roi, question="Preserve skin tone?", source_size=(120, 80))
    ctx_skin = api.request_context(req_skin, include_before=True)
    ae = ctx_skin["application_evidence"]
    assert "color_balance" in ae and "before_color_balance" in ae
    assert ae["roi_color_balance"]["skin_tone"]["available"] is True
    assert "secret_color_balance" not in json.dumps(ctx_skin)

    mock = MockCoach()
    fb = mock.analyze(req_skin)
    assert any("floor 0.0%, halo risk" in line and "skin-band Lab" in line for line in fb.evidence)

    req_clean = build_request(store.current, store.current, store.events, neutral_px, neutral_px,
                              roi=roi, question="Check neutral ROI", source_size=(120, 80))
    ev_clean = mock.analyze(req_clean).evidence
    assert any("floor 0.0%, halo risk" in line and "skin-band Lab" not in line and "color cast" not in line for line in ev_clean)


def test_api_coach_and_mock_surface_mask_stack_grounding():
    """Verify prompt instructions, request_context mask_stack, secret redaction, and MockCoach ROI local masks line."""
    import dataclasses
    from photocoach.coach import MockCoach, validate_coach_roi
    from photocoach.gradients import RadialGradient

    assert "mask_stack" in api.COACH_INSTRUCTIONS
    assert "roi_mask_stack" in api.COACH_INSTRUCTIONS
    assert "Local Mask Stack Grounding Rule" in api.AGENT_INSTRUCTIONS
    assert "Local Mask Stack Grounding Rule" in api.RETOUCH_AGENT_INSTRUCTIONS
    assert "No second\nmodel request or automatic retry occurs." in api._V1_TRIAL_RULES
    assert "Never force numbers, a complete grading recipe or an edit." in api._COACH_SCOPE_LIMITS

    store = StateStore()
    st_clean = store.activate(Path("C:/private/secret_mask_stack/shot_" + ("n" * 32) + ".ARW"), "n" * 64)
    g1 = RadialGradient(id="m1", name="Key", start=(0.25, 0.20), end=(0.75, 0.80), exposure_ev=0.55, edge_aware=True, luma_min=0.3)
    store.set_parameter("local_gradients", (g1,))
    st_masked = store.current
    px = np.full((80, 120, 3), 110, dtype=np.uint8)
    roi = validate_coach_roi([0.25, 0.20, 0.75, 0.80])
    req_masked = build_request(st_masked, st_clean, store.events, px, px,
                               roi=roi, question="Check local masks in ROI?", source_size=(120, 80))
    ctx = api.request_context(req_masked, include_before=True)
    ae = ctx["application_evidence"]
    assert "mask_stack" in ae and "roi_mask_stack" in ae
    assert ae["roi_mask_stack"]["active_mask_count_in_roi"] == 1
    assert "secret_mask_stack" not in json.dumps(ctx)

    mock = MockCoach()
    ev_masked = mock.analyze(req_masked).evidence
    assert any("floor 0.0%, halo risk" in line and "local masks 1" in line for line in ev_masked)

    g_neg = RadialGradient(id="m_neg", name="Darken", start=(0.25, 0.20), end=(0.75, 0.80), exposure_ev=-0.50, edge_aware=True)
    store.set_parameter("local_gradients", (g_neg,))
    req_neg = build_request(store.current, st_clean, store.events, px, px,
                            roi=roi, question="Check negative mask EV", source_size=(120, 80))
    assert any("local masks 1 active" in line and "peak -0." in line for line in mock.analyze(req_neg).evidence)

    req_nomask = build_request(st_clean, st_clean, store.events, px, px,
                               roi=roi, question="No masks here", source_size=(120, 80))
    ev_nomask = mock.analyze(req_nomask).evidence
    assert any("floor 0.0%, halo risk" in line and "local masks" not in line for line in ev_nomask)


def test_api_coach_step_omits_tools_and_enforces_schema_when_tools_unsupported():
    from photocoach.agent_tools import build_default_tool_registry

    store = StateStore()
    state = store.activate(Path("no-tools-step.ARW"), "t" * 64, base_rendering="natural_v1")
    px = np.full((64, 96, 3), 100, dtype=np.uint8)
    req = build_request(state, state, [], px, px, question="Balance this photo.", source_size=(96, 64))
    tools = build_default_tool_registry().specs()
    seen_payloads: list[dict] = []

    answer = {
        **{f: "Balanced natural tone." for f in api.FEEDBACK_FIELDS},
        "actions": [],
        "workflow": {
            "version": 1,
            "decision": "stop",
            "objective": "Verify no-tool single-turn enforcement.",
            "findings": [{
                "region": "whole",
                "observation": "Even neutral gray test patch.",
                "interpretation": "No exposure adjustment needed.",
                "category": "technical",
                "confidence": "high",
            }],
            "checks": [{
                "region": "whole",
                "metric": "visual",
                "direction": "visual",
                "expectation": "Confirm balanced neutral frame.",
            }],
            "uncertainty": "Synthetic uniform preview.",
        },
    }

    def _ok_transport(cfg, key, payload_bytes, cancel):
        doc = json.loads(payload_bytes.decode("utf-8"))
        seen_payloads.append(doc)
        return 200, json.dumps({
            "message": {"role": "assistant", "content": json.dumps(answer)},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 40,
            "eval_count": 30,
        }).encode("utf-8")

    # 1. Curated non-tool local model (qwen3-vl:8b) automatically sets supports_tools=False.
    adapter_vl = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"),
        "",
        transport=_ok_transport,
    )
    assert adapter_vl.supports_tools is False
    resp = adapter_vl.step(req, api.AGENT_INSTRUCTIONS, [{"role": "user", "text": "check", "images": [("Current", px)]}], tools)
    assert len(seen_payloads) == 1
    assert "tools" not in seen_payloads[0]
    assert isinstance(seen_payloads[0].get("format"), dict)
    assert resp.diagnostics["tools_offered"] is False
    assert resp.diagnostics["schema_enforced"] is True
    assert resp.final_feedback is not None and resp.final_feedback.agent_plan is not None
    assert resp.final_feedback.agent_plan.decision == "stop"

    # 2. Explicit supports_tools=False also suppresses tools and rejects unexpected tool_calls in response.
    def _bad_tool_transport(cfg, key, payload_bytes, cancel):
        seen_payloads.append(json.loads(payload_bytes.decode("utf-8")))
        return 200, json.dumps({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "analyze_color_zones", "arguments": {"region": "whole"}}}],
            },
            "done": True,
            "done_reason": "tool_calls",
        }).encode("utf-8")

    adapter_custom = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"),
        "",
        transport=_bad_tool_transport,
        supports_tools=False,
    )
    with pytest.raises(api.ApiError) as exc_info:
        adapter_custom.step(req, api.AGENT_INSTRUCTIONS, [{"role": "user", "text": "check", "images": [("Current", px)]}], tools)
    assert exc_info.value.code == "invalid_response"
    assert "tools" not in seen_payloads[-1]
    assert isinstance(seen_payloads[-1].get("format"), dict)

    # 3. Cloud protocol (Gemini) with supports_tools=False also omits tools and enforces schema.
    def _gemini_ok(cfg, key, payload_bytes, cancel):
        seen_payloads.append(json.loads(payload_bytes.decode("utf-8")))
        return 200, json.dumps({
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": json.dumps(answer)}]}}],
            "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 20},
        }).encode("utf-8")

    adapter_cloud = api.ApiCoach(
        api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-2.5-flash", "gemini"),
        "sk-test-dummy-key",
        transport=_gemini_ok,
        supports_tools=False,
    )
    resp_cloud = adapter_cloud.step(req, api.AGENT_INSTRUCTIONS, [{"role": "user", "text": "check", "images": [("Current", px)]}], tools)
    assert "tools" not in seen_payloads[-1]
    assert resp_cloud.diagnostics["tools_offered"] is False
    assert resp_cloud.diagnostics["schema_enforced"] is True


@pytest.mark.parametrize(
    "bad_limit",
    [float("nan"), float("inf"), float("-inf"), 0.999, 0.0, -1.0],
)
def test_before_dispatch_rejects_non_finite_or_sub_second_limits(bad_limit):
    cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-2.5-flash", "gemini", timeout_seconds=30)
    adapter = api.ApiCoach(cfg, "sk-test-dummy-key", transport=lambda *_: pytest.fail("transport must not run"))
    with pytest.raises(api.ApiError) as exc:
        adapter._dispatch(b"{}", threading.Event(), None, before_dispatch=lambda: bad_limit)
    assert exc.value.code == "timeout"


@pytest.mark.parametrize("bad_timeout", [float("inf"), float("-inf"), 0.99, 0, -5, True])
def test_api_config_rejects_invalid_timeout_seconds(bad_timeout):
    with pytest.raises(api.ApiError) as exc:
        api.ApiConfig(model="test", timeout_seconds=bad_timeout)
    assert exc.value.code == "configuration"


def test_genuine_transport_exception_in_analyze_is_sanitized(coach_request):
    def boom(*_args):
        raise ConnectionError("secret-provider-detail")

    adapter = api.ApiCoach(api.ApiConfig(model="test", timeout_seconds=15), "dummy", transport=boom)
    with pytest.raises(api.ApiError) as exc:
        adapter.analyze(coach_request)
    assert exc.value.code == "connection"
    assert exc.value.timeout_seconds == 15
    assert "secret-provider-detail" not in str(exc.value)
