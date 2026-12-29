"""Tests for PhotoCoach read-only MCP stdio JSON-RPC server."""
from __future__ import annotations

import base64
from io import BytesIO, StringIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import photocoach.mcp_server as mcp_mod
from photocoach.app import PreviewEngine
from photocoach.coach import build_request
from photocoach.imaging import DecodedPhoto, RawOptions, quantize_srgb
from photocoach.adjustments import render_edit
from photocoach.mcp_server import PhotoCoachMCPServer, main
from photocoach.state import StateStore


def _make_synthetic_decoded_session(
    *,
    source_path: Path = Path("C:/private/shoot/7C209999.ARW"),
    photo_id: str = "a" * 64,
    width: int = 256,
    height: int = 192,
):
    store = StateStore()
    state = store.activate(source_path, photo_id, base_rendering="natural_v1")
    y_grad = np.linspace(0.08, 0.36, height, dtype=np.float32)[:, None, None]
    x_grad = np.linspace(0.85, 1.15, width, dtype=np.float32)[None, :, None]
    full_lin = np.empty((height, width, 3), dtype=np.float32)
    full_lin[..., 0] = (y_grad[..., 0] * x_grad[..., 0] * 1.12)
    full_lin[..., 1] = (y_grad[..., 0] * x_grad[..., 0] * 0.96)
    full_lin[..., 2] = (y_grad[..., 0] * x_grad[..., 0] * 0.88)
    # Add high-contrast checkerboard texture near center & top-left corner for 100% detail/CA crops.
    full_lin[72:120, 104:152] *= np.where((np.indices((48, 48)).sum(axis=0) % 2 == 0)[..., None], 1.45, 0.65)
    full_lin[8:40, 8:40, 0] *= 1.35
    full_lin[8:40, 8:40, 2] *= 0.72
    full_lin.setflags(write=False)

    half_lin = np.array(full_lin[::2, ::2], copy=True)
    half_lin.setflags(write=False)

    base_meta = {
        "photo_id": photo_id,
        "sha256": photo_id,
        "visible_size": [width, height],
        "orientation_flip": 0,
        "raw_size": [width, height],
    }
    engine = PreviewEngine()

    def fake_get(path, options=RawOptions(), *, half_size=True, expected_bytes=None, before_decode=None):
        arr = half_lin if half_size else full_lin
        meta = dict(base_meta, half_size=bool(half_size), output_size=[arr.shape[1], arr.shape[0]])
        return DecodedPhoto(arr, meta, options, bool(half_size), Path(path))

    engine.cache.get = fake_get  # type: ignore[method-assign]
    small = engine._render_small(fake_get(source_path, half_size=True), half_lin, state.values, 768)
    request = build_request(state, state, store.events, small, small, question="Inspect & balance.", source_size=(width, height))
    return store, state, request, engine, full_lin


def test_mcp_server_initialize_list_and_call_tools():
    server = PhotoCoachMCPServer()

    init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "photocoach-mcp"
    assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {"jsonrpc": "2.0", "id": 2, "result": {}}

    listed = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {
        "inspect_photo_evidence",
        "inspect_region_100pct",
        "inspect_raw_headroom",
        "analyze_color_zones",
        "detect_scene_lighting_anchors",
        "build_lighting_rig",
        "search_editing_playbook",
        "propose_and_preview_trial",
    } <= names

    # Call search_editing_playbook
    pb_res = server.handle_request({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "search_editing_playbook", "arguments": {"query": "sharpening edge masking", "top_k": 2}},
    })
    assert pb_res["result"]["isError"] is False
    data = json.loads(pb_res["result"]["content"][0]["text"])
    assert len(data["matches"]) >= 1

    # Call inspect_photo_evidence
    ev_res = server.handle_request({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })
    assert ev_res["result"]["isError"] is False
    ev_data = json.loads(ev_res["result"]["content"][0]["text"])
    assert "current" in ev_data and "whole" in ev_data["current"]

    # Unknown tool returns clean isError=True without crashing
    bad = server.handle_request({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "mutate_raw_file", "arguments": {}},
    })
    assert bad["result"]["isError"] is True


def test_mcp_stdio_loop_and_image_block_and_self_check(capsys):
    crop = np.full((64, 64, 3), 120, dtype=np.uint8)

    class FakeEngine:
        def inspect_region_100pct(self, state, x, y, size_px, apply_current_edits=True):
            return crop, {"edge_energy_mean": 0.05, "rect_px": [0, 0, 64, 64]}

    server = PhotoCoachMCPServer(engine=FakeEngine())
    in_lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call",
                    "params": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}}}),
        "{broken-json",
    ]) + "\n"
    out = StringIO()
    server.serve_stdio(StringIO(in_lines), out)
    responses = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(responses) == 2
    blocks = responses[0]["result"]["content"]
    assert blocks[0]["type"] == "text"
    assert blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/png"
    assert responses[1]["error"]["code"] == -32700

    # CLI self-check exits 0 and emits JSON manifest
    rc = main(["--self-check"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["server"] == "photocoach-mcp"
    assert "propose_and_preview_trial" in captured["tools"]


def test_concurrent_calls_share_one_trial_limit_and_cannot_rebind_mid_render(agent_workflow):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    _, state, request, engine, _ = _make_synthetic_decoded_session()
    server = PhotoCoachMCPServer(state=state, request=request, engine=engine, max_trials=1)
    first_render, release = threading.Event(), threading.Event()
    render = engine.render_trial_values

    def delayed(*args, **kwargs):
        if not first_render.is_set():
            first_render.set()
            assert release.wait(5)
        return render(*args, **kwargs)

    engine.render_trial_values = delayed

    def trial(req_id):
        return server.handle_request({
            "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
            "params": {"name": "propose_and_preview_trial", "arguments": {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.2}],
                "workflow": agent_workflow,
            }},
        })["result"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(trial, 1)
        try:
            assert first_render.wait(3)
            # The UI cannot swap the bound session between budget check and commit.
            acquired = server._lock.acquire(blocking=False)
            if acquired:
                server._lock.release()
            second = pool.submit(trial, 2)
        finally:
            release.set()
        assert not acquired
        assert first.result(timeout=5)["isError"] is False
        denied = second.result(timeout=5)
        assert denied["isError"] and "limit" in denied["content"][0]["text"]
    assert server.session_status["trial_count"] == 1
    server.bind_session(state, request)
    assert server.session_status["trial_count"] == 0


def test_mcp_live_state_session_rigidity_and_synthetic_raw_roundtrip():
    store, state, request, engine, _ = _make_synthetic_decoded_session()
    with pytest.raises(ValueError, match="supplied together"):
        PhotoCoachMCPServer(state=state)
    with pytest.raises(ValueError, match="supplied together"):
        PhotoCoachMCPServer(request=request)
    with pytest.raises(ValueError, match="max_trials"):
        PhotoCoachMCPServer(max_trials=-1)

    wrong_req = build_request(
        store.activate(Path("C:/other/photo.NEF"), "b" * 64),
        store.current,
        [],
        request.before_preview,
        request.current_preview,
    )
    with pytest.raises(ValueError, match="mismatch"):
        PhotoCoachMCPServer(state=state, request=wrong_req)

    # Restore original store session and create server with max_trials=3
    store, state, request, engine, _ = _make_synthetic_decoded_session()
    server = PhotoCoachMCPServer(state=state, request=request, engine=engine, max_trials=3)
    assert server.session_status == {
        "state_version": 0,
        "inspected_100pct": False,
        "inspected_corner_100pct": False,
        "trial_count": 0,
        "max_trials": 3,
        "has_best_trial": False,
    }

    # 1. inspect_photo_evidence returns active parameters + session metadata without paths/hashes
    ev_reply = server.handle_request({
        "jsonrpc": "2.0", "id": "ev-1", "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })
    assert ev_reply["result"]["isError"] is False
    ev_text = ev_reply["result"]["content"][0]["text"]
    ev_json = json.loads(ev_text)
    assert ev_json["state_version"] == 0
    assert ev_json["source_size"] == [256, 192]
    assert ev_json["parameters"]["base_rendering"] == "natural_v1"
    assert ev_json["session"]["inspected_100pct"] is False
    assert "7C209999" not in ev_text and ("a" * 32) not in ev_text

    # 2. analyze_color_zones + search_editing_playbook cover Round 17 cards
    cz_reply = server.handle_request({
        "jsonrpc": "2.0", "id": "cz-1", "method": "tools/call",
        "params": {"name": "analyze_color_zones", "arguments": {"region": "whole"}},
    })
    assert cz_reply["result"]["isError"] is False
    assert json.loads(cz_reply["result"]["content"][0]["text"])["pixels"] > 0

    for query, expected_id in (
        ("remove sensor dust spots with heal or clone", "pb_spots_cleanup"),
        ("compare before after with split wipe hold backslash", "pb_split_compare"),
    ):
        pb_reply = server.handle_request({
            "jsonrpc": "2.0", "id": f"pb-{expected_id}", "method": "tools/call",
            "params": {"name": "search_editing_playbook", "arguments": {"query": query, "top_k": 3}},
        })
        matches = json.loads(pb_reply["result"]["content"][0]["text"])["matches"]
        assert any(m["id"] == expected_id for m in matches)

    wf_visual = {
        "version": 1,
        "decision": "recommend",
        "objective": "Test detail & CA gating cleanly.",
        "findings": [{
            "region": "whole",
            "observation": "Reduced preview shows low midtone punch.",
            "interpretation": "Inspect 100% before sharpening or CA defringing.",
            "category": "technical",
            "confidence": "medium",
        }],
        "checks": [{
            "region": "whole",
            "metric": "visual",
            "direction": "visual",
            "expectation": "Confirm crisp edges and clean corners.",
        }],
        "uncertainty": "Reduced preview cannot certify detail or CA.",
    }

    # 3. Detail trial blocked before 100% crop inspection
    blocked_det = server.handle_request({
        "jsonrpc": "2.0", "id": "t-block-det", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {
                "actions": [{"operation": "set", "parameter": "detail.sharpening", "value": 30}],
                "workflow": wf_visual,
            },
        },
    })
    det_payload = json.loads(blocked_det["result"]["content"][0]["text"])
    assert det_payload["can_apply"] is False
    assert det_payload["metrics_delta"]["failed_checks"] == ["detail_requires_100pct"]
    assert server.session_status["trial_count"] == 0

    # 4. Center 100% crop persists in session -> Detail trial unlocks, while Corner CA stays blocked
    crop_center = server.handle_request({
        "jsonrpc": "2.0", "id": "crop-c", "method": "tools/call",
        "params": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}},
    })
    assert crop_center["result"]["isError"] is False
    assert server.session_status["inspected_100pct"] is True
    assert server.session_status["inspected_corner_100pct"] is False

    det_trial = server.handle_request({
        "jsonrpc": "2.0", "id": "t-det", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {
                "actions": [{"operation": "set", "parameter": "detail.sharpening", "value": 35}],
                "workflow": wf_visual,
            },
        },
    })
    assert det_trial["result"]["isError"] is False
    det_ok = json.loads(det_trial["result"]["content"][0]["text"])
    assert det_ok["can_apply"] is True and det_ok["trial_index"] == 1
    assert det_trial["result"]["content"][1]["type"] == "image"
    decoded_img = Image.open(BytesIO(base64.b64decode(det_trial["result"]["content"][1]["data"])))
    assert decoded_img.size == (256, 192)

    blocked_ca = server.handle_request({
        "jsonrpc": "2.0", "id": "t-block-ca", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {
                "actions": [{"operation": "set", "parameter": "lens_corrections.ca_red", "value": 30}],
                "workflow": wf_visual,
            },
        },
    })
    ca_block_payload = json.loads(blocked_ca["result"]["content"][0]["text"])
    assert ca_block_payload["can_apply"] is False
    assert ca_block_payload["metrics_delta"]["failed_checks"] == ["ca_requires_100pct"]

    # 5. Corner 100% crop unlocks CA trial; max_trials=3 caps 4th render; StateStore remains untouched
    crop_corner = server.handle_request({
        "jsonrpc": "2.0", "id": "crop-corner", "method": "tools/call",
        "params": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.08, "y_norm": 0.08, "size_px": 128}},
    })
    assert crop_corner["result"]["isError"] is False
    assert server.session_status["inspected_corner_100pct"] is True

    ca_trial = server.handle_request({
        "jsonrpc": "2.0", "id": "t-ca", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {
                "actions": [{"operation": "set", "parameter": "lens_corrections.ca_red", "value": 30}],
                "workflow": wf_visual,
            },
        },
    })
    assert json.loads(ca_trial["result"]["content"][0]["text"])["can_apply"] is True
    assert server.session_status["trial_count"] == 2

    tone_trial = server.handle_request({
        "jsonrpc": "2.0", "id": "t-tone", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.4}],
                "workflow": wf_visual,
            },
        },
    })
    assert json.loads(tone_trial["result"]["content"][0]["text"])["trial_index"] == 3

    limit_trial = server.handle_request({
        "jsonrpc": "2.0", "id": "t-limit", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.5}],
                "workflow": wf_visual,
            },
        },
    })
    assert limit_trial["result"]["isError"] is True
    assert "limit (3)" in json.loads(limit_trial["result"]["content"][0]["text"])["error"]
    assert store.current.revision == 0 and store.current.exposure_ev == 0.0

    # 6. bind_session rejects invalid binding without clobbering, and resets gates on valid revision bump & engine swap
    with pytest.raises(ValueError, match="mismatch"):
        server.bind_session(store.current, wrong_req)
    assert server.session_status["trial_count"] == 3 and server.session_status["inspected_corner_100pct"] is True

    store.set_exposure(0.25)
    new_state = store.current
    assert new_state is not None and new_state.revision == 1
    new_req = build_request(new_state, state, store.events, request.before_preview, request.current_preview, source_size=(256, 192))
    server.bind_session(new_state, new_req, engine=None)
    assert server.session_status == {
        "state_version": 1,
        "inspected_100pct": False,
        "inspected_corner_100pct": False,
        "trial_count": 0,
        "max_trials": 3,
        "has_best_trial": False,
    }
    # Swapping engine=None cleanly reports unavailable without crashing
    no_eng_crop = server.handle_request({
        "jsonrpc": "2.0", "id": "no-eng", "method": "tools/call",
        "params": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.5, "y_norm": 0.5}},
    })
    assert no_eng_crop["result"]["isError"] is True

    # Out-of-sync external state mutation is caught cleanly on tools/call
    server.state = state  # mismatch vs new_req
    mismatch_ev = server.handle_request({
        "jsonrpc": "2.0", "id": "mismatch", "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })
    assert mismatch_ev["result"]["isError"] is True
    assert "mismatch" in json.loads(mismatch_ev["result"]["content"][0]["text"])["error"].lower()

    # max_trials=0 blocks even tone trials cleanly
    zero_srv = PhotoCoachMCPServer(state=state, request=request, engine=engine, max_trials=0)
    zero_res = zero_srv.handle_request({
        "jsonrpc": "2.0", "id": "zero-trials", "method": "tools/call",
        "params": {
            "name": "propose_and_preview_trial",
            "arguments": {"actions": [{"operation": "set", "parameter": "exposure_ev", "value": 0.3}], "workflow": wf_visual},
        },
    })
    assert zero_res["result"]["isError"] is True and "limit (0)" in json.loads(zero_res["result"]["content"][0]["text"])["error"]


def test_mcp_adversarial_jsonrpc_and_stdio_fuzzing(monkeypatch):
    server = PhotoCoachMCPServer()

    malformed_messages = [
        ("not-a-dict", -32600),
        (["ping"], -32600),
        ({"jsonrpc": "1.0", "id": 1, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": 1}, -32600),
        ({"jsonrpc": "2.0", "id": 1, "method": ""}, -32600),
        ({"jsonrpc": "2.0", "id": 1, "method": 123}, -32600),
        ({"jsonrpc": "2.0", "id": None, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": True, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": 1.5, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": [], "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": "x" * 300, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": "bad\ud800id", "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": None}, -32602),
        ({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": [1, 2]}, -32602),
        ({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": "bad"}, -32602),
        ({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "ping", "extra": 1}}, -32602),
        ({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "   "}}, -32602),
        ({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "inspect_photo_evidence", "arguments": []}}, -32602),
        ({"jsonrpc": "2.0", "id": 7, "method": "unknown/method\nctrl", "params": {}}, -32600),
        ({"jsonrpc": "2.0", "id": 8, "method": "unknown/method", "params": {}}, -32601),
        ({"jsonrpc": "2.0", "id": 9, "method": "notifications/initialized"}, -32601),
    ]
    for msg, expected_code in malformed_messages:
        reply = server.handle_request(msg)  # type: ignore[arg-type]
        assert reply is not None and reply["error"]["code"] == expected_code

    # Notification (no id) yields None
    assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None

    # inspect_photo_evidence rejects unexpected arguments cleanly with isError=True
    bad_ev = server.handle_request({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {"unexpected": True}},
    })
    assert bad_ev["result"]["isError"] is True

    # Stdio fuzzing: duplicate keys, NaN, deep RecursionError, and lone surrogates
    deep_json = '{"jsonrpc":"2.0","id":9,"method":"ping","params":' + ("[" * 5000) + ("]" * 5000) + "}"
    dup_keys = '{"jsonrpc":"2.0","id":12,"id":13,"method":"ping"}'
    nan_req = '{"jsonrpc":"2.0","id":14,"method":"ping","params":{"x":NaN}}'
    surrogate_req = r'{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"search_editing_playbook","arguments":{"query":"ab\ud800cd"}}}'
    good_ping = '{"jsonrpc":"2.0","id":"ok-after-fuzz","method":"ping"}'

    stream = StringIO("\n".join([dup_keys, nan_req, deep_json, surrogate_req, good_ping]) + "\n")
    out = StringIO()
    server.serve_stdio(stream, out)
    replies = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert [r.get("error", {}).get("code") for r in replies[:2]] == [-32700, -32700]
    assert replies[2].get("error", {}).get("code") in (-32700, -32602)
    assert replies[3]["result"]["isError"] is False
    assert replies[-1] == {"jsonrpc": "2.0", "id": "ok-after-fuzz", "result": {}}

    # Oversized ASCII & multi-byte UTF-8 lines drain cleanly so subsequent ping succeeds
    monkeypatch.setattr(mcp_mod, "MAX_RPC_LINE_BYTES", 4096)
    oversized_ascii = '{"jsonrpc":"2.0","id":10,"method":"ping","params":{"pad":"' + ("x" * 4500) + '"}}'
    oversized_utf8 = '{"jsonrpc":"2.0","id":11,"method":"ping","params":{"pad":"' + ("测试" * 1500) + '"}}'
    stream2 = StringIO("\n".join([oversized_ascii, oversized_utf8, good_ping]) + "\n")
    out2 = StringIO()
    server.serve_stdio(stream2, out2)
    replies2 = [json.loads(line) for line in out2.getvalue().splitlines() if line.strip()]
    assert [r.get("error", {}).get("code") for r in replies2[:-1]] == [-32600, -32600]
    assert replies2[-1] == {"jsonrpc": "2.0", "id": "ok-after-fuzz", "result": {}}


def test_mcp_sanitizes_paths_hashes_secrets_and_nonfinite_values():
    secret_path = Path(r"C:\Users\ExampleUser\Private Shoot\7C204108.ARW")
    secret_hash = "0123456789abcdef" * 4
    store = StateStore()
    state = store.activate(secret_path, secret_hash)
    preview = np.full((64, 64, 3), 100, dtype=np.uint8)
    req = build_request(state, state, [], preview, preview, source_size=(64, 64))

    class LeakyEngine:
        def inspect_region_100pct(self, s, x, y, size_px, apply_current_edits=True):
            return preview, {
                "photo_id": secret_hash,
                "source_path": str(secret_path),
                "path": "/Users/Alice Smith/My Raw/.hidden.ARW",
                "apiKey": "raw-secret-val",
                "request_id": "req-leak-1",
                "api_key": "sk-secret1234567890",
                "debug": (
                    f"Decoded {secret_path} ({secret_hash}) parent={secret_path.parent} using sk-abcdef1234567890 "
                    f"and AIzaSyDummyKey1234567890123456 /Users/Alice Smith/My Photos/DSC_0001.NEF "
                    f"~/My Photos/.hidden.ARW https://example.invalid/m?key=secretQueryKey99&token=tok_abc_123 "
                    f"Bearer eyJhbGciOiJIUzI1NiJ9+sig==/end"
                ),
                "nan_metric": float("nan"),
                "inf_metric": float("inf"),
                "np_flag": np.bool_(True),
                "rect_px": [0, 0, 64, 64],
            }

        def inspect_raw_headroom(self, s, x, y, p):
            raise ValueError(f"Cannot read C:\\Secret Folder\\Sub Dir\\DSC_0900.NEF with hash {secret_hash}")

    server = PhotoCoachMCPServer(state=state, request=req, engine=LeakyEngine())
    in_lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.5, "y_norm": 0.5}}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "inspect_raw_headroom", "arguments": {"x_norm": 0.5, "y_norm": 0.5}}}),
    ]) + "\n"
    out = StringIO()
    server.serve_stdio(StringIO(in_lines), out)
    raw_out = out.getvalue()

    for forbidden in (
        "ExampleUser",
        "Private Shoot",
        "7C204108.ARW",
        "DSC_0001.NEF",
        "DSC_0900.NEF",
        ".hidden.ARW",
        "Secret Folder",
        "Alice Smith",
        "My Photos",
        secret_hash,
        "sk-secret",
        "sk-abcdef",
        "AIzaSyDummy",
        "eyJhbGciOiJIUzI1NiJ9",
        "secretQueryKey99",
        "tok_abc_123",
        "raw-secret-val",
        "req-leak-1",
    ):
        assert forbidden not in raw_out

    replies = [json.loads(line) for line in raw_out.splitlines() if line.strip()]
    crop_payload = json.loads(replies[0]["result"]["content"][0]["text"])
    for fk in ("photo_id", "source_path", "path", "apiKey", "request_id", "api_key"):
        assert fk not in crop_payload
    assert crop_payload["nan_metric"] is None and crop_payload["inf_metric"] is None
    assert crop_payload["np_flag"] is True
    assert crop_payload["rect_px"] == [0, 0, 64, 64]
    headroom_payload = json.loads(replies[1]["result"]["content"][0]["text"])
    assert replies[1]["result"]["isError"] is True
    assert "[redacted]" in headroom_payload["error"]


def test_mcp_sdk_bridge_and_main_photo_portrait_roundtrip(monkeypatch, capsys):
    from contextlib import closing
    import sys
    import types
    import photocoach.app as app_mod

    def run_sdk_callback(coroutine):
        # These fake SDK callbacks finish without scheduling I/O.
        with closing(coroutine), pytest.raises(StopIteration) as completed:
            coroutine.send(None)
        return completed.value.value

    # 1. Exercise create_mcp_sdk_server against fake mcp lowlevel SDK types
    class FakeToolAnnotations:
        def __init__(self, **kw):
            self.kw = kw

    class FakeTool:
        def __init__(self, **kw):
            self.kw = kw

    class FakeTextContent:
        def __init__(self, type, text):
            self.type = type
            self.text = text

    class FakeImageContent:
        def __init__(self, type, data, mimeType):
            self.type = type
            self.data = data
            self.mimeType = mimeType

    class FakeSDKServer:
        def __init__(self, name):
            self.name = name
            self.list_fn = None
            self.call_fn = None

        def list_tools(self):
            def _dec(fn):
                self.list_fn = fn
                return fn
            return _dec

        def call_tool(self):
            def _dec(fn):
                self.call_fn = fn
                return fn
            return _dec

    fake_mcp = types.ModuleType("mcp")
    fake_types = types.ModuleType("mcp.types")
    fake_types.Tool = FakeTool
    fake_types.ToolAnnotations = FakeToolAnnotations
    fake_types.TextContent = FakeTextContent
    fake_types.ImageContent = FakeImageContent
    fake_server_pkg = types.ModuleType("mcp.server")
    fake_lowlevel = types.ModuleType("mcp.server.lowlevel")
    fake_lowlevel.Server = FakeSDKServer
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.types", fake_types)
    monkeypatch.setitem(sys.modules, "mcp.server", fake_server_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server.lowlevel", fake_lowlevel)

    sdk_srv = mcp_mod.create_mcp_sdk_server()
    listed_tools = run_sdk_callback(sdk_srv.list_fn())
    assert len(listed_tools) >= 8
    assert all(t.kw["annotations"].kw["readOnlyHint"] is True for t in listed_tools)
    ok_items = run_sdk_callback(sdk_srv.call_fn("inspect_photo_evidence", {}))
    assert len(ok_items) == 1 and "current" in json.loads(ok_items[0].text)
    with pytest.raises(ValueError, match="object"):
        run_sdk_callback(sdk_srv.call_fn("inspect_photo_evidence", []))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_sdk_callback(sdk_srv.call_fn("inspect_photo_evidence", {"bad": 1}))
    with pytest.raises(ValueError, match="Unknown tool"):
        run_sdk_callback(sdk_srv.call_fn("nonexistent_tool", {}))

    # 2. main --photo uses oriented_size (portrait flip=6 swaps width/height) and expanded photo.source_path
    store, state, request, engine, full_lin = _make_synthetic_decoded_session(width=320, height=200)
    resolved_src = Path("C:/expanded/7C204108.ARW")
    half_lin = np.array(full_lin[::2, ::2], copy=True)
    half_lin.setflags(write=False)

    class PortraitEngine(PreviewEngine):
        def __init__(self):
            super().__init__()
            def _get(path, options=RawOptions(), *, half_size=True, expected_bytes=None, before_decode=None):
                arr = half_lin if half_size else full_lin
                meta = {
                    "photo_id": state.photo_id,
                    "sha256": state.photo_id,
                    "visible_size": [200, 320],
                    "orientation_flip": 6,  # bit 4 set -> oriented_size swaps to (320, 200)
                    "half_size": bool(half_size),
                    "output_size": [arr.shape[1], arr.shape[0]],
                }
                return DecodedPhoto(arr, meta, options, bool(half_size), resolved_src)
            self.cache.get = _get  # type: ignore[method-assign]

    captured = {}
    orig_cls = mcp_mod.PhotoCoachMCPServer

    def spying_server(*args, **kwargs):
        srv = orig_cls(*args, **kwargs)
        captured["server"] = srv
        return srv

    monkeypatch.setattr(app_mod, "PreviewEngine", PortraitEngine)
    monkeypatch.setattr(mcp_mod, "PhotoCoachMCPServer", spying_server)

    rc = main(["--photo", "~/raw/7C204108.ARW", "--self-check"])
    assert rc == 0
    capsys.readouterr()
    srv = captured["server"]
    assert srv.state.source_path == resolved_src
    assert srv.state.base_rendering == "natural_v1"
    assert srv.request.source_size == (320, 200)
    ev = json.loads(srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "inspect_photo_evidence", "arguments": {}}})["result"]["content"][0]["text"])
    assert ev["source_size"] == [320, 200]
    crop = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inspect_region_100pct", "arguments": {"x_norm": 0.5, "y_norm": 0.5, "size_px": 128}}})
    assert crop["result"]["isError"] is False
    trial = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "propose_and_preview_trial", "arguments": {
        "actions": [{"operation": "set", "parameter": "detail.sharpening", "value": 25}],
        "workflow": {
            "version": 1, "decision": "recommend", "objective": "Portrait detail check.",
            "findings": [{"region": "whole", "observation": "Soft edges.", "interpretation": "Add subtle sharpening.", "category": "technical", "confidence": "medium"}],
            "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Crisper edges."}],
            "uncertainty": "Reduced preview.",
        },
    }}})
    assert json.loads(trial["result"]["content"][0]["text"])["can_apply"] is True


def test_mcp_server_rejects_spot_and_export_mutations_cleanly():
    store, state, request, engine, _ = _make_synthetic_decoded_session()
    server = PhotoCoachMCPServer(state=state, request=request, engine=engine, max_trials=4)
    wf_visual = {
        "version": 1, "decision": "recommend", "objective": "Check restraint.",
        "findings": [{"region": "whole", "observation": "Check.", "interpretation": "Probe.", "category": "technical", "confidence": "medium"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Unchanged."}],
        "uncertainty": "Reduced preview.",
    }
    bad_tool = server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "export_image", "arguments": {"jpeg_quality": 90}},
    })
    assert bad_tool["result"]["isError"] is True
    bad_spot = server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "propose_and_preview_trial", "arguments": {
            "actions": [{"operation": "set", "parameter": "spots", "value": 1}], "workflow": wf_visual,
        }},
    })
    assert bad_spot["result"]["isError"] is True and server.session_status["trial_count"] == 0
    bad_export = server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "propose_and_preview_trial", "arguments": {
            "actions": [{"operation": "set", "parameter": "export.jpeg_quality", "value": 80}], "workflow": wf_visual,
        }},
    })
    assert bad_export["result"]["isError"] is True and server.session_status["trial_count"] == 0
    assert store.current is state and state.revision == 0 and not state.values.spots


def test_mcp_inspect_region_diagnostics_overlay_and_selected_region_parity():
    from dataclasses import replace

    store, state, req, engine, _px = _make_synthetic_decoded_session()
    req_roi = replace(req, roi=(0.25, 0.20, 0.75, 0.80))
    server = PhotoCoachMCPServer(state=state, request=req_roi, engine=engine)

    listed = server.handle_request({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
    tools = {t["name"]: t for t in listed["result"]["tools"]}
    assert "inspect_region_diagnostics" in tools
    ann = tools["inspect_region_diagnostics"]["annotations"]
    assert ann["readOnlyHint"] is True and ann["destructiveHint"] is False

    ev_resp = server.handle_request({
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })
    assert ev_resp["result"]["isError"] is False
    ev_data = json.loads(ev_resp["result"]["content"][0]["text"])
    assert ev_data["selected_region"]["box"] == [0.25, 0.2, 0.75, 0.8]
    assert ev_data["selected_region"]["coordinate_space"] == "normalized_current_preview"

    call_line = json.dumps({
        "jsonrpc": "2.0",
        "id": 12,
        "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"include_overlay": True}},
    }) + "\n"
    outstream = StringIO()
    server.serve_stdio(StringIO(call_line), outstream)
    rpc_line = outstream.getvalue().strip()
    roi_resp = json.loads(rpc_line)
    assert roi_resp["result"]["isError"] is False
    content = roi_resp["result"]["content"]
    roi_data = json.loads(content[0]["text"])
    assert roi_data["source"] == "user_canvas_roi"
    assert roi_data["box"] == [0.25, 0.2, 0.75, 0.8]
    assert "luminance_perceptual" in roi_data and "mask_anchors" in roi_data
    img_blocks = [b for b in content if b.get("type") == "image"]
    assert len(img_blocks) == 1 and img_blocks[0]["mimeType"] == "image/png"
    raw_png = base64.b64decode(img_blocks[0]["data"])
    assert raw_png.startswith(b"\x89PNG")

    serialized_blob = json.dumps(ev_resp) + rpc_line
    assert "7C209999.ARW" not in serialized_blob
    assert "private/shoot" not in serialized_blob
    assert ("a" * 32) not in serialized_blob


def test_mcp_inventory_introspection_and_session_status_contract():
    from photocoach.presets import create_preset
    from photocoach.state import EditValues

    store, state, req, engine, _px = _make_synthetic_decoded_session()
    store.set_parameter("exposure_ev", 0.25)
    snap1 = store.save_snapshot(r"C:\private\shoot\Base_7C209999.ARW sk-secret1234567890")
    store.set_parameter("contrast", 0.30)
    store.set_compare_snapshot(snap1.id)
    state = store.current
    assert state is not None
    req = build_request(
        state,
        state,
        store.events,
        req.before_preview,
        req.current_preview,
        question=req.question,
        source_size=req.source_size,
    )

    _, presets_list = create_preset(
        (),
        r"/Users/alice/Warm_7C209999.ARW " + "f" * 40,
        EditValues(exposure_ev=0.35),
    )
    server = PhotoCoachMCPServer(
        state=state,
        request=req,
        engine=engine,
        user_presets=presets_list,
        snapshots=store.snapshots,
    )

    # session_status preserves exact 6-key contract
    assert set(server.session_status) == {
        "state_version", "inspected_100pct", "inspected_corner_100pct",
        "trial_count", "max_trials", "has_best_trial",
    }

    listed = server.handle_request({"jsonrpc": "2.0", "id": 20, "method": "tools/list"})
    tools = listed["result"]["tools"]
    assert len(tools) >= 10
    assert "inspect_presets_and_snapshots" in {t["name"] for t in tools}
    assert all(t["annotations"]["readOnlyHint"] is True and t["annotations"]["destructiveHint"] is False for t in tools)

    ev = server.handle_request({"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "inspect_photo_evidence", "arguments": {}}})
    ev_doc = json.loads(ev["result"]["content"][0]["text"])
    assert ev_doc["inventory"] == {
        "builtin_presets_count": 5,
        "user_presets_count": 1,
        "snapshots_count": 1,
        "compare_snapshot_active": True,
    }

    stdio_in = StringIO(json.dumps({
        "jsonrpc": "2.0", "id": 22, "method": "tools/call",
        "params": {"name": "inspect_presets_and_snapshots", "arguments": {"scope": "all"}},
    }) + "\n")
    stdio_out = StringIO()
    server.serve_stdio(stdio_in, stdio_out)
    inv_doc = json.loads(json.loads(stdio_out.getvalue())["result"]["content"][0]["text"])
    assert inv_doc["presets"]["builtin_count"] == 5
    assert inv_doc["snapshots"]["items"][0]["is_compare_target"] is True
    assert inv_doc["snapshots"]["items"][0]["diff_fields"] == ["contrast"]

    blob = json.dumps(ev) + stdio_out.getvalue()
    for secret in ("7C209999.ARW", "sk-secret", "private/shoot", "alice", "a" * 32, "f" * 32):
        assert secret not in blob

    manifests = server.tool_manifests()
    assert len(manifests) >= 10
    assert "inspect_presets_and_snapshots" in {m["name"] for m in manifests}

    # bind_session refreshes presets/snapshots cleanly without mutating StateStore
    server.bind_session(state, req, user_presets=(), snapshots=())
    rebound = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 23, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })["result"]["content"][0]["text"])
    assert rebound["inventory"] == {
        "builtin_presets_count": 5,
        "user_presets_count": 0,
        "snapshots_count": 0,
        "compare_snapshot_active": False,
    }
    assert store.current is state and store.snapshots == [snap1]


def test_mcp_server_evidence_and_roi_channel_clipping_grounding():
    import json
    from pathlib import Path
    import numpy as np
    from photocoach.coach import build_request
    from photocoach.mcp_server import PhotoCoachMCPServer
    from photocoach.state import StateStore

    store = StateStore()
    store.activate(Path(r"C:\Users\alice\PrivateSunset.arw"), "f" * 64)
    state = store.current
    rev_before = state.revision

    before = np.full((64, 64, 3), [55, 42, 32], dtype=np.uint8)
    before[4:20, 16:48] = [225, 132, 85]

    after = np.full((64, 64, 3), [70, 54, 42], dtype=np.uint8)
    after[4:20, 16:48] = [255, 168, 114]  # single-channel red in sunset ROI

    roi = [0.25, 0.07, 0.75, 0.31]
    req = build_request(
        state, state, store.events, before, after,
        question="Inspect sunset highlights in ROI.",
        source_size=(64, 64),
        roi=roi,
    )

    server = PhotoCoachMCPServer()
    server.bind_session(state, req)

    ev_resp = server.handle_request({
        "jsonrpc": "2.0",
        "id": 101,
        "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })
    ev_payload = json.loads(ev_resp["result"]["content"][0]["text"])
    assert ev_payload["histogram_clipping"]["highlight_clip_kind"] == "single_channel"
    assert ev_payload["histogram_clipping"]["all_white_percent"] == 0.0
    assert ev_payload["roi_histogram_clipping"]["highlight_clip_kind"] == "single_channel"
    assert ev_payload["roi_histogram_clipping"]["clipped_channels"] == ["r"]

    roi_resp = server.handle_request({
        "jsonrpc": "2.0",
        "id": 102,
        "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"box": roi}},
    })
    roi_payload = json.loads(roi_resp["result"]["content"][0]["text"])
    cc = roi_payload["channel_clipping"]
    assert cc["all_channels_ceiling_fraction"] == 0.0
    assert cc["single_channel_ceiling_fraction"] > 0.9
    assert cc["surviving_texture_channels"] == ["g", "b"]
    assert cc["histogram_percent"]["white_percent"] > 90.0
    assert cc["histogram_percent"]["all_white_percent"] == 0.0
    assert cc["histogram_percent"]["channel_white_percent"]["r"] > 90.0
    assert roi_payload["before_delta"]["all_channels_ceiling_delta"] == 0.0
    assert roi_payload["before_delta"]["single_channel_ceiling_delta"] > 0.9

    combined_blob = json.dumps({"ev": ev_payload, "roi": roi_payload})
    for secret in ("alice", "PrivateSunset", "f" * 32):
        assert secret not in combined_blob
    assert store.current is state and store.current.revision == rev_before


def test_mcp_inspect_photo_evidence_surfaces_curve_diagnostics_cleanly():
    import json
    from dataclasses import replace
    from pathlib import Path
    import numpy as np
    from photocoach.coach import build_request
    from photocoach.mcp_server import PhotoCoachMCPServer
    from photocoach.state import StateStore

    store = StateStore()
    store.activate(Path(r"C:\Users\alice\PrivateCurveShot.arw"), "b" * 64)
    st_id = store.current
    assert st_id is not None
    px = np.tile(np.linspace(12, 235, 64, dtype=np.uint8), (64, 1))[:, :, None].repeat(3, axis=2)

    req_id = build_request(st_id, st_id, store.events, px, px, question="Inspect tone curve baseline.", source_size=(64, 64))
    server = PhotoCoachMCPServer(state=st_id, request=req_id)
    ev_id = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })["result"]["content"][0]["text"])
    assert ev_id["curve_diagnostics"]["status"] == "identity"

    st_washed = replace(
        st_id,
        rgb_curve=((0.0, 0.14), (0.5, 0.52), (1.0, 1.0)),
        contrast=0.25,
    )
    req_washed = build_request(st_washed, st_washed, store.events, px, px, question="Check lifted black floor.", source_size=(64, 64))
    server.bind_session(st_washed, req_washed)
    ev_washed = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })["result"]["content"][0]["text"])
    cd = ev_washed["curve_diagnostics"]
    assert cd["status"] == "washed_black" and abs(cd["black_point_y"] - 0.14) < 1e-4

    blob = json.dumps({"id": ev_id, "w": ev_washed})
    for secret in ("alice", "PrivateCurveShot", "b" * 32):
        assert secret not in blob
    assert store.current is st_id and st_id.revision == 0


def test_mcp_server_evidence_and_roi_shadow_crush_grounding():
    """Verify read-only MCP inspect_photo_evidence & inspect_region_diagnostics expose shadow crush accurately."""
    store, state, _req, engine, _full_lin = _make_synthetic_decoded_session(
        source_path=Path("C:/private/bob/PrivateShadowShot_" + ("d" * 32) + ".ARW"),
        photo_id="d" * 64,
    )
    after_px = np.full((192, 256, 3), 90, dtype=np.uint8)
    after_px[48:96, 64:128] = [74, 34, 0]     # warm split-tone single-channel
    after_px[100:148, 128:192] = [3, 4, 2]    # near-black collapse
    after_px.setflags(write=False)
    before_px = np.full((192, 256, 3), 90, dtype=np.uint8)
    before_px.setflags(write=False)
    req2 = build_request(state, state, store.events, before_px, after_px,
                         question="Inspect warm split-tone and near-black shadow regions.", source_size=(256, 192))
    server = PhotoCoachMCPServer(
        state=state,
        request=req2,
        engine=engine,
    )

    ev = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })["result"]["content"][0]["text"])
    hc = ev["histogram_clipping"]
    assert hc["shadow_crush_kind"] in ("single_channel_shadow", "near_black_crush")
    assert hc["all_near_black_percent"] > 0.0

    roi_warm = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"box": [0.25, 0.25, 0.5, 0.5]}},
    })["result"]["content"][0]["text"])
    assert roi_warm["channel_clipping"]["shadow_crush_kind"] == "single_channel_shadow"
    assert roi_warm["channel_clipping"]["shadow_chromatic_tone"] == "warm_split_tone"

    roi_nb = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"box": [0.5, 0.52, 0.75, 0.77]}},
    })["result"]["content"][0]["text"])
    assert roi_nb["channel_clipping"]["shadow_crush_kind"] == "near_black_crush"
    assert roi_nb["channel_clipping"]["histogram_percent"]["black_percent"] == 0.0
    assert roi_nb["channel_clipping"]["histogram_percent"]["all_near_black_percent"] > 90.0

    blob = json.dumps({"ev": ev, "w": roi_warm, "nb": roi_nb})
    for secret in ("bob", "PrivateShadowShot", "d" * 32):
        assert secret not in blob
    assert store.current.revision == 0


def test_mcp_server_evidence_and_roi_color_balance_grounding():
    """Verify read-only MCP inspect_photo_evidence & inspect_region_diagnostics surface color_balance & skin/cast stats."""
    store, state, _req, engine, _full_lin = _make_synthetic_decoded_session(
        source_path=Path("C:/private/carol/PrivatePortrait_" + ("k" * 32) + ".ARW"),
        photo_id="k" * 64,
    )
    after_px = np.full((192, 256, 3), 120, dtype=np.uint8)
    after_px[48:112, 64:128] = [218, 164, 135]   # skin-band ROI
    after_px[112:168, 136:212] = [104, 138, 128]  # green/teal-tinted neutral ROI
    after_px.setflags(write=False)
    before_px = np.full((192, 256, 3), 120, dtype=np.uint8)
    before_px[48:112, 64:128] = [218, 164, 135]
    before_px.setflags(write=False)
    req2 = build_request(state, state, store.events, before_px, after_px,
                         question="Inspect skin tones and green cast region.", source_size=(256, 192))
    server = PhotoCoachMCPServer(state=state, request=req2, engine=engine)

    ev = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })["result"]["content"][0]["text"])
    assert "color_balance" in ev and "before_color_balance" not in ev
    assert ev["color_balance"]["skin_tone"]["available"] is True

    roi_skin = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"box": [0.25, 0.25, 0.5, 0.58]}},
    })["result"]["content"][0]["text"])
    assert roi_skin["color_balance"]["skin_tone"]["available"] is True
    assert roi_skin["before_delta"]["skin_shift_ab"] >= 0.0

    roi_cast = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"box": [0.53, 0.58, 0.83, 0.87]}},
    })["result"]["content"][0]["text"])
    assert roi_cast["color_balance"]["zones"]["midtones"]["cast"] in ("green_cast", "teal_cyan")

    blob = json.dumps({"ev": ev, "s": roi_skin, "c": roi_cast})
    for secret in ("carol", "PrivatePortrait", "k" * 32):
        assert secret not in blob
    assert store.current.revision == 0


def test_mcp_inspect_evidence_and_roi_expose_mask_stack_without_paths():
    from photocoach.adjustments import render_edit
    from photocoach.gradients import RadialGradient, RenderGeometry
    from photocoach.imaging import quantize_srgb

    def _render_spatial(lin: np.ndarray, ev) -> np.ndarray:
        h, w = lin.shape[:2]
        geom = RenderGeometry.full((w, h), ev.composition, (w, h), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    store = StateStore()
    base_state = store.activate(
        Path(r"C:\Users\dan\PrivateMask\studio_" + ("q" * 32) + ".ARW"),
        "q" * 64,
        base_rendering="natural_v1",
    )
    lin = np.full((140, 210, 3), (0.018, 0.020, 0.024), dtype=np.float32)
    lin[42:98, 76:134] = (0.17, 0.145, 0.125)
    before_px = _render_spatial(lin, base_state.values)
    before_px.setflags(write=False)

    m1 = RadialGradient(
        id="iso_key", name="Subject Key", start=(0.30, 0.22), end=(0.70, 0.78),
        exposure_ev=0.55, feather=0.80, luma_min=0.28, luma_max=1.0, luma_feather=0.06, edge_aware=True,
    )
    m2 = RadialGradient(
        id="inv_bg", name="Backdrop Falloff", start=(0.24, 0.16), end=(0.76, 0.84),
        exposure_ev=-0.25, inverted=True, feather=0.85,
    )
    store.set_parameter("local_gradients", (m1, m2))
    masked_state = store.current
    after_px = _render_spatial(lin, masked_state.values)
    after_px.setflags(write=False)
    req = build_request(
        masked_state, base_state, store.events, before_px, after_px,
        roi=(0.30, 0.22, 0.70, 0.78),
        question="Verify local mask isolation and stack safety.",
        source_size=(210, 140),
    )
    server = PhotoCoachMCPServer(state=masked_state, request=req, engine=None)

    ev = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "inspect_photo_evidence", "arguments": {}},
    })["result"]["content"][0]["text"])
    assert ev["mask_stack"]["mask_stack_kind"] == "isolated_stack"
    assert ev["mask_stack"]["active_mask_count"] == 2
    assert ev["roi_mask_stack"]["active_mask_count_in_roi"] >= 1

    roi_diag = json.loads(server.handle_request({
        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
        "params": {"name": "inspect_region_diagnostics", "arguments": {"box": [0.30, 0.22, 0.70, 0.78]}},
    })["result"]["content"][0]["text"])
    assert roi_diag["mask_stack"]["mask_stack_kind"] == "isolated_stack"
    assert roi_diag["mask_stack"]["roi_stack"]["active_mask_count_in_roi"] >= 1

    blob = json.dumps({"ev": ev, "roi": roi_diag})
    for secret in ("dan", "PrivateMask", "q" * 32):
        assert secret not in blob
    assert store.current.revision == masked_state.revision





