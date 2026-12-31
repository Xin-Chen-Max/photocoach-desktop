"""Tests for Phase 3 Batch Auto-Retouch + Dual Atomic Save engine, dialog UI, and Phase 2 budget/prefs."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import threading
import numpy as np
import pytest

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent

from photocoach import api_coach as api
from photocoach import app as desktop
from photocoach import batch_retouch as br
from photocoach.app import PreviewEngine
from photocoach.batch_retouch import (
    BatchConfig,
    BatchItemInput,
    BatchRetouchRunner,
    build_batch_session_budget,
    discover_batch_inputs,
    process_single_batch_item,
    resolve_batch_output_paths,
    sanitize_batch_text,
    summarize_batch_run,
)
from photocoach.batch_ui import (
    BatchRetouchDialog,
    _STATUS_LABELS,
    compute_batch_outcome_counts,
    format_batch_gate_disclosure,
    matches_outcome_filter,
)
from photocoach.budget import SessionBudget
from photocoach.i18n import set_global_language
from photocoach.imaging import DecodedPhoto, ExportOptions, RawOptions
from photocoach.presets import builtin_presets
from photocoach.project import read_project, snapshot_project, write_project
from photocoach.safe_io import sha256_file
from photocoach.settings import DEFAULT_AGENT_PREFERENCES, SettingsStore
from photocoach.state import StateStore
from photocoach.theme import configure_appearance


def _tool_response(protocol: str, name: str, args: dict, call_id: str = "call_1") -> bytes:
    if protocol == "ollama":
        return json.dumps({
            "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
            "done": True, "done_reason": "stop", "prompt_eval_count": 50, "eval_count": 20,
        }).encode("utf-8")
    return json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"functionCall": {"id": call_id, "name": name, "args": args}}]}}],
        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
    }).encode("utf-8")


def _final_response(protocol: str, payload: dict) -> bytes:
    text = json.dumps(payload, ensure_ascii=False)
    if protocol == "ollama":
        return json.dumps({
            "message": {"role": "assistant", "content": text},
            "done": True, "done_reason": "stop", "prompt_eval_count": 60, "eval_count": 40,
        }).encode("utf-8")
    return json.dumps({
        "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": text}]}}],
        "usageMetadata": {"promptTokenCount": 60, "candidatesTokenCount": 40},
    }).encode("utf-8")


def _workflow(decision: str = "recommend") -> dict:
    return {
        "version": 1,
        "decision": decision,
        "objective": "Balanced natural look",
        "findings": [{
            "region": "center",
            "category": "technical",
            "observation": "Midtones are slightly dark",
            "interpretation": "Moderate exposure lift restores clarity",
            "confidence": "high",
        }],
        "checks": [{
            "region": "center",
            "metric": "visual",
            "direction": "visual",
            "expectation": "Verify balanced exposure without highlight clipping",
        }],
        "uncertainty": "Subjective brightness preference",
    }


def _final_doc(*, decision: str = "recommend", actions: list[dict] | None = None) -> dict:
    return {
        "answer": "Balanced the image." if decision == "recommend" else "Already well balanced.",
        "main_change": "Lifted exposure cleanly." if decision == "recommend" else "No change needed.",
        "reason": "Restores clean midtone brightness.",
        "next_step_or_stop": "Apply the verified lift." if decision == "recommend" else "Stop — already balanced.",
        "observe_and_stop_when": "Stop if highlights clip.",
        "observed": "Measured center midtones.",
        "inferred": "Moderate lift clarifies midtones.",
        "preference": "Natural tonal balance.",
        "actions": list(actions or []),
        "workflow": _workflow(decision),
    }


def _fake_decode_raw(path: Path, options: RawOptions = RawOptions(), *, half_size: bool = True, cancel=None) -> DecodedPhoto:
    src = Path(path).resolve()
    digest = sha256_file(src)
    h, w = (64, 96) if half_size else (128, 192)
    linear = np.full((h, w, 3), 0.14, dtype=np.float32)
    linear.setflags(write=False)
    meta = {
        "photo_id": digest,
        "sha256": digest,
        "visible_size": [192, 128],
        "output_size": [w, h],
        "orientation_flip": 0,
        "half_size": bool(half_size),
    }
    return DecodedPhoto(linear, meta, options, bool(half_size), src)


def test_discover_batch_inputs_and_collision_policies(tmp_path: Path):
    sub = tmp_path / "sub"
    sub.mkdir()
    a = tmp_path / "a.ARW"
    b = tmp_path / "b.nef"
    c = tmp_path / "c.photocoach"
    d = sub / "nested.ARW"
    e = tmp_path / "readme.txt"
    for p in (a, b, c, d, e):
        p.write_bytes(b"data")

    top = discover_batch_inputs(folder=tmp_path, recursive=False, include_projects=True)
    assert [it.source_path.name for it in top] == ["a.ARW", "b.nef", "c.photocoach"]
    assert [it.kind for it in top] == ["raw", "raw", "project"]

    no_proj = discover_batch_inputs(folder=tmp_path, recursive=False, include_projects=False)
    assert [it.source_path.name for it in no_proj] == ["a.ARW", "b.nef"]

    rec = discover_batch_inputs(folder=tmp_path, recursive=True, include_projects=True)
    assert len(rec) == 4 and any(it.relative_dir == Path("sub") for it in rec)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cfg_skip = BatchConfig(output_dir=out_dir, collision_policy="skip")
    exp, prj, skip = resolve_batch_output_paths(top[0], cfg_skip)
    assert not skip and exp == out_dir / "a.jpg" and prj == out_dir / "a.photocoach"

    # Existing output -> skip under 'skip', allocate -1 under 'suffix'.
    exp.write_bytes(b"existing")
    _, _, skip2 = resolve_batch_output_paths(top[0], cfg_skip)
    assert skip2 is True
    cfg_suf = BatchConfig(output_dir=out_dir, collision_policy="suffix")
    exp_s, prj_s, skip_s = resolve_batch_output_paths(top[0], cfg_suf)
    assert not skip_s and exp_s == out_dir / "a-1.jpg" and prj_s == out_dir / "a-1.photocoach"


def test_budget_unlimited_local_and_agent_preferences_persistence(tmp_path: Path):
    # Unlimited local budget never blocks on call count while tracking attempts.
    local_b = SessionBudget(call_limit=None, input_usd_per_million=0, output_usd_per_million=0)
    assert local_b.remaining_calls is None
    assert local_b.blocked_reason is None
    assert local_b.can_authorize_turns(16) is None
    for _ in range(125):
        t = local_b.reserve()
        local_b.settle(t, success=True)
    assert local_b.attempts == 125
    assert local_b.blocked_reason is None

    # Cloud batch budget requires explicit call cap.
    cloud_cfg = api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini")
    with pytest.raises(ValueError, match="explicit positive maximum call budget"):
        build_batch_session_budget(BatchConfig(output_dir=tmp_path / "out"), cloud_cfg)
    cb = build_batch_session_budget(
        BatchConfig(output_dir=tmp_path / "out", cloud_max_calls=12, cloud_max_usd=Decimal("1.50"), cloud_reserve_usd=Decimal("0.05")),
        cloud_cfg,
    )
    assert cb.call_limit == 12 and cb.budget_usd == Decimal("1.50")

    # Agent preferences persist cleanly to sibling agent_preferences.json without touching settings.json.
    store = SettingsStore(tmp_path / "settings.json")
    assert store.load_agent_preferences() == DEFAULT_AGENT_PREFERENCES
    store.save_agent_preferences({"turn_policy": "custom", "custom_max_turns": 10, "custom_max_trials": 6, "retouch_mode": "full_retouch"})
    loaded = store.load_agent_preferences()
    assert loaded["turn_policy"] == "custom" and loaded["custom_max_turns"] == 10 and loaded["custom_max_trials"] == 6
    assert not store.path.exists()
    assert store.agent_preferences_path.exists()


@pytest.mark.parametrize("turns", [1, 3])
def test_batch_explicit_edit_limit_prevents_project_and_export(tmp_path, monkeypatch, turns):
    import photocoach.imaging as imaging

    for module in (br, imaging, desktop):
        monkeypatch.setattr(module, "decode_raw", _fake_decode_raw)
    src = tmp_path / "locked.ARW"
    src.write_bytes(b"synthetic raw fixture")
    initial_hash = sha256_file(src)
    actions = [dict(operation="add", parameter="exposure_ev", value=.35)]
    doc = _final_doc(actions=actions)
    doc["workflow"]["checks"][0].update(metric="mean_luminance", direction="increase")
    calls = []

    def transport(config, key, body, cancel):
        calls.append(json.loads(body))
        if turns > 1 and len(calls) == 1:
            return 200, _tool_response("ollama", "propose_and_preview_trial",
                                       {"actions": actions, "workflow": doc["workflow"]})
        return 200, _final_response("ollama", doc)

    config = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama")
    coach = api.ApiCoach(config, "", transport=transport)
    if turns == 1:
        coach.supports_tools = False
    out = tmp_path / "out"
    cfg = BatchConfig(output_dir=out, save_export=True, save_project=True, goal="只调阴影，不要改曝光。",
                      turn_policy="custom", custom_max_turns=turns)
    row = BatchRetouchRunner([BatchItemInput(src, "raw", src.name)], cfg, coach).run().results[0]
    assert calls and cfg.goal in json.dumps(calls[0], ensure_ascii=False)
    assert row.status == "needs_review" and "曝光" in row.error
    assert row.trial_renders_used == 0 and not row.project_path and not row.export_path
    assert not any(p.is_file() for p in out.rglob("*"))
    assert sha256_file(src) == initial_hash


def test_batch_runner_verified_retouch_stop_needs_review_and_cloud_cap(tmp_path: Path, monkeypatch):
    import photocoach.imaging as img_mod
    monkeypatch.setattr(br, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(img_mod, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(desktop, "decode_raw", _fake_decode_raw)

    src1 = tmp_path / "01_retouch.ARW"
    src2 = tmp_path / "02_balanced.ARW"
    src3 = tmp_path / "03_unverified.ARW"
    src4 = tmp_path / "04_budget_stop.ARW"
    for idx, p in enumerate((src1, src2, src3, src4), start=1):
        p.write_bytes(f"raw-bytes-{idx}".encode("utf-8"))
    orig_hashes = {p: sha256_file(p) for p in (src1, src2, src3, src4)}

    # Also test continuing from an existing .photocoach project
    proj_path = tmp_path / "05_existing.photocoach"
    st_store = StateStore()
    st_store.activate(src1, orig_hashes[src1], base_rendering="natural_v1")
    st_store.set_parameter("contrast", 0.15)
    write_project(proj_path, snapshot_project(st_store))

    out_dir = tmp_path / "PhotoCoach_Export"

    # Scripted responses per photo:
    # Photo 1 (calls 1-2): trial render -> verified final recommend
    # Photo 2 (call 3): verified decision='stop' (no changes needed)
    # Photo 3 (calls 4-5): only one verification request fits before finalization.
    # Photo 5 (calls 6-7): trial render -> verified final recommend on top of contrast=0.15
    call_idx = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}],
                "workflow": _workflow("recommend"),
            })
        if call_idx == 2:
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.45}],
            ))
        if call_idx == 3:
            return 200, _final_response("ollama", _final_doc(decision="stop", actions=[]))
        if call_idx in (4, 5):
            # Repeatedly tries to finalize edit without calling propose_and_preview_trial
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.6}],
            ))
        if call_idx == 6:
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.30}],
                "workflow": _workflow("recommend"),
            })
        return 200, _final_response("ollama", _final_doc(
            decision="recommend",
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.30}],
        ))

    cfg_api = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama")
    adapter = api.ApiCoach(cfg_api, "", transport=transport)
    batch_cfg = BatchConfig(
        output_dir=out_dir,
        export_format="jpeg",
        export_options=ExportOptions(jpeg_quality=90),
        save_export=True,
        save_project=True,
        collision_policy="skip",
        goal="Natural crisp tones",
        turn_policy="custom",
        custom_max_turns=3,
    )
    items = [
        BatchItemInput(src1, "raw", src1.name),
        BatchItemInput(src2, "raw", src2.name),
        BatchItemInput(src3, "raw", src3.name),
        BatchItemInput(proj_path, "project", proj_path.name),
    ]
    runner = BatchRetouchRunner(items, batch_cfg, adapter)
    summary = runner.run()

    # Original RAWs are 100% untouched.
    for p, h in orig_hashes.items():
        assert sha256_file(p) == h

    r1, r2, r3, r5 = summary.results
    assert r1.status == "retouched", r1
    assert r1.export_path is not None and r1.export_path.is_file()
    assert r1.project_path is not None and r1.project_path.is_file()
    saved_store1 = read_project(r1.project_path)
    assert saved_store1.current.exposure_ev == pytest.approx(0.45)

    assert r2.status == "unchanged_verified"
    assert r2.export_path is not None and r2.export_path.is_file()
    assert r2.project_path is not None and r2.project_path.is_file()

    # Photo 3 was unverified -> NEVER silently exported!
    assert r3.status == "needs_review"
    assert r3.turns_used == 2 and r3.trial_renders_used == 0
    assert r3.export_path is None and r3.project_path is None
    assert not (out_dir / "03_unverified.jpg").exists()
    assert not (out_dir / "03_unverified.photocoach").exists()

    # Photo 5 (.photocoach) preserved existing contrast=0.15 and added exposure_ev=0.30!
    assert r5.status == "retouched"
    assert r5.turns_used == 2 and r5.trial_renders_used == 1 and call_idx == 7
    assert r5.project_path is not None and r5.project_path.is_file()
    saved_store5 = read_project(r5.project_path)
    assert saved_store5.current.contrast == pytest.approx(0.15)
    assert saved_store5.current.exposure_ev == pytest.approx(0.30)

    # Re-running with collision_policy='skip' skips already-saved items cleanly.
    r1_skip = process_single_batch_item(items[0], batch_cfg, adapter, runner.budget)
    assert r1_skip.status == "skipped"

    # Cloud hard budget cap stops safely mid-batch while preserving completed photos.
    cloud_calls = 0

    def cloud_transport(c, key, payload_bytes, cancel):
        nonlocal cloud_calls
        cloud_calls += 1
        return 200, _final_response("gemini", _final_doc(decision="stop", actions=[]))

    cloud_adapter = api.ApiCoach(
        api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"),
        "test-key",
        transport=cloud_transport,
    )
    out_cloud = tmp_path / "Cloud_Export"
    cloud_batch_cfg = BatchConfig(
        output_dir=out_cloud,
        cloud_max_calls=1,
        turn_policy="auto",
    )
    cloud_runner = BatchRetouchRunner(
        [BatchItemInput(src1, "raw", src1.name), BatchItemInput(src4, "raw", src4.name)],
        cloud_batch_cfg,
        cloud_adapter,
    )
    cloud_summary = cloud_runner.run()
    assert cloud_summary.results[0].status == "unchanged_verified"
    assert cloud_summary.results[0].export_path.is_file()
    assert cloud_summary.results[1].status == "budget_stopped"
    assert cloud_summary.total_calls == 1


@pytest.mark.parametrize("save_project", [False, True])
def test_batch_source_change_during_render_blocks_export_and_allows_retry(tmp_path, monkeypatch, save_project):
    from photocoach import imaging

    for module in (br, desktop, imaging):
        monkeypatch.setattr(module, "decode_raw", _fake_decode_raw)
    source = tmp_path / "private-shoot.NEF"
    source.write_bytes(b"synthetic RAW A")
    original = sha256_file(source)
    render = br.render_photo

    def render_then_replace(*args, **kwargs):
        pixels = render(*args, **kwargs)
        source.write_bytes(b"synthetic RAW B")  # Same length, different content.
        return pixels

    reply = _final_response("ollama", _final_doc(decision="stop"))
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama")
    adapter = api.ApiCoach(cfg, "", transport=lambda *_: (200, reply))
    config = BatchConfig(output_dir=tmp_path / "out", save_project=save_project)
    runner = BatchRetouchRunner([BatchItemInput(source, "raw", source.name)], config, adapter)
    with monkeypatch.context() as patch:
        patch.setattr(br, "render_photo", render_then_replace)
        (failed,) = runner.run().results

    assert source.read_bytes() == b"synthetic RAW B"
    assert failed.status == "failed" and failed.export_path is None and failed.project_path is None
    assert not any(p.is_file() for p in config.output_dir.rglob("*"))
    assert "changed" in failed.error and source.name not in failed.error and original not in failed.error

    # A stray image would make the default collision policy skip this retry.
    source.write_bytes(b"synthetic RAW A")
    (retried,) = runner.run().results
    assert retried.status == "unchanged_verified" and retried.export_path.is_file()
    if save_project:
        assert read_project(retried.project_path).current.photo_id == original
    else:
        assert retried.project_path is None
    assert sha256_file(source) == original and runner.budget.in_flight == 0


@pytest.mark.parametrize("model", ["qwen3-vl:8b", "qwen3.6:27b"])
@pytest.mark.parametrize("stage", [
    "prepare", "encode", "reply", "render", "cancel_render", "hash", "cancel_hash", "ok",
])
def test_batch_photo_deadline_starts_at_load_and_guards_publication(tmp_path, monkeypatch, model, stage):
    from types import SimpleNamespace
    from photocoach import agent_runtime, imaging

    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    for module in (br, agent_runtime):
        monkeypatch.setattr(module, "time", clock)
    for module in (br, desktop, imaging):
        monkeypatch.setattr(module, "decode_raw", _fake_decode_raw)

    source = tmp_path / "deadline.ARW"
    source.write_bytes(b"synthetic batch input")
    attempts = []

    def prepare(cancel):
        now[0] += 16 if stage == "prepare" else 4

    def transport(cfg, *_):
        attempts.append(cfg.timeout_seconds)
        if stage == "reply":
            now[0] += 12
        return 200, _final_response("ollama", _final_doc(decision="stop", actions=[]))

    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", model, "ollama", timeout_seconds=30)
    adapter = api.ApiCoach(cfg, "", transport=transport)
    encoder = "build_tool_turn_payload" if adapter.supports_tools else "build_payload"
    original_encode = getattr(api, encoder)
    original_render = br.render_photo

    def encode(*args, **kwargs):
        result = original_encode(*args, **kwargs)
        now[0] += 12 if stage == "encode" else 1
        return result

    def render(*args, **kwargs):
        result = original_render(*args, **kwargs)
        if stage == "render":
            now[0] += 12
        if stage == "cancel_render":
            kwargs["cancel"].set()
        return result

    monkeypatch.setattr(api, encoder, encode)
    monkeypatch.setattr(br, "render_photo", render)
    config = BatchConfig(output_dir=tmp_path / "out", per_photo_timeout_seconds=15)
    runner = BatchRetouchRunner([BatchItemInput(source, "raw", source.name)], config, adapter, prepare_runtime=prepare)

    def hash_source(path):
        digest = sha256_file(path)
        if stage == "hash":
            now[0] += 12
        if stage == "cancel_hash":
            runner.cancel()
        return digest

    monkeypatch.setattr(br, "sha256_file", hash_source)
    result = runner.run().results[0]
    assert runner.budget.in_flight == 0 and adapter.config is cfg
    assert attempts == ([] if stage in ("prepare", "encode") else [10.0])
    if stage == "ok":
        assert result.status == "unchanged_verified"
        assert result.export_path.is_file() and result.project_path.is_file()
    else:
        cancelled = stage in ("cancel_render", "cancel_hash")
        assert result.status == ("cancelled" if cancelled else "failed")
        if not cancelled:
            assert "timed out" in result.error
        assert not any(path.is_file() for path in config.output_dir.rglob("*"))
    assert source.read_bytes() == b"synthetic batch input"


def test_batch_score_describes_the_exported_trial_instead_of_an_earlier_check(tmp_path, monkeypatch):
    import photocoach.imaging as imaging

    for module in (br, desktop, imaging):
        monkeypatch.setattr(module, "decode_raw", _fake_decode_raw)
    source = tmp_path / "score.ARW"
    source.write_bytes(b"synthetic score input")
    actions = [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}]
    measured = _workflow()
    measured["checks"][0].update(metric="mean_luminance", direction="increase")
    replies = iter([
        _tool_response("ollama", "propose_and_preview_trial", {"actions": actions, "workflow": measured}),
        _final_response("ollama", _final_doc(actions=actions)),
    ])
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama")
    adapter = api.ApiCoach(cfg, "", transport=lambda *_: (200, next(replies)))
    config = BatchConfig(output_dir=tmp_path / "output", turn_policy="custom", custom_max_turns=2)
    runner = BatchRetouchRunner([BatchItemInput(source, "raw", source.name)], config, adapter)
    first = runner.run()
    result = first.results[0]
    assert result.status == "retouched" and result.trial_renders_used == 1
    verified = " ".join(result.evidence_breakdown["verified"])
    assert "visual review" in verified and f"{result.score:.1f}/100" in verified
    second = runner.run()
    assert first.total_calls == 2 and second.results[0].status == "skipped"
    assert second.total_calls == 0 and runner.budget.attempts == first.total_calls


def test_batch_retouch_dialog_bilingual_controls_and_review_signal(tmp_path: Path, qt_application_session, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    app = qt_application_session
    f1 = tmp_path / "img1.ARW"
    f1.write_bytes(b"raw1")
    out_proj = tmp_path / "PhotoCoach_Export" / "img1.photocoach"
    out_proj.parent.mkdir()
    out_proj.write_text("{}", encoding="utf-8")

    dlg = BatchRetouchDialog(
        None,
        connection_summary_provider=lambda: (True, True, "gemini", "gemini-3.8-flash · generativelanguage.googleapis.com"),
        user_presets=(),
        lang="en",
    )
    opened_targets: list[Path] = []
    dlg.openReviewRequested.connect(opened_targets.append)
    prompts = []

    def capture_confirmation(parent, title, body, *args):
        prompts.append(body)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", capture_confirmation)
    try:
        dlg.show()
        app.processEvents()
        assert dlg.cloud_budget_widget.isVisibleTo(dlg)
        assert dlg.turn_policy_combo.currentData() == "auto"
        assert not dlg.advanced_turn_box.isVisibleTo(dlg)

        # Load item -> output dir defaults to sibling PhotoCoach_Export, Start becomes enabled.
        dlg.set_items([BatchItemInput(f1, "raw", f1.name)], source_folder=tmp_path)
        app.processEvents()
        assert dlg.start_button.isEnabled()
        assert dlg.output_dir_edit.text().endswith("PhotoCoach_Export")
        assert not dlg._confirm_batch_start(1, BatchConfig(output_dir=tmp_path, cloud_max_calls=5))
        assert "retry once" in prompts[-1] and "Retries count" in prompts[-1]
        assert not dlg._confirm_batch_start(1, BatchConfig(
            output_dir=tmp_path, cloud_max_calls=5, turn_policy="custom", custom_max_turns=1))
        assert "retry once" not in prompts[-1]

        # Switch to Custom override -> reveals Advanced box; Restore Auto resets cleanly.
        dlg.turn_policy_combo.setCurrentIndex(dlg.turn_policy_combo.findData("custom"))
        app.processEvents()
        assert dlg.advanced_turn_box.isVisibleTo(dlg)
        assert dlg.max_turns_spin.isEnabled()
        dlg.restore_auto_button.click()
        app.processEvents()
        assert dlg.turn_policy_combo.currentData() == "auto"
        assert not dlg.max_turns_spin.isEnabled()

        # A live language change should keep the running row, turn and step.
        dlg._active_row_indices = [0]
        dlg._running = True
        dlg._on_item_started(0)
        dlg._on_turn_progress(0, 2, 3, "Waiting to retry after a rate limit")
        assert "Waiting to retry" in dlg.queue_table.item(0, 4).text()
        dlg.set_language("zh")
        assert "处理中" in dlg.queue_table.item(0, 2).text() and "2/3" in dlg.queue_table.item(0, 2).text()
        assert "等待重试" in dlg.queue_table.item(0, 4).text()
        assert "正在处理" in dlg.status_label.text()
        dlg._on_turn_progress(0, 2, 3, "propose_and_preview_trial")
        assert "沙盒试调" in dlg.queue_table.item(0, 4).text()
        dlg._on_turn_progress(0, 2, 3, "Finalizing structured guidance")
        assert "结构化修图建议" in dlg.queue_table.item(0, 4).text()
        dlg.set_language("en")
        assert "Finalizing" in dlg.queue_table.item(0, 4).text()
        dlg._running = False
        # Double-clicking a completed row opens its saved .photocoach project for review.
        dlg._on_item_finished(0, br.BatchItemResult(f1, "raw", "retouched", project_path=out_proj, turns_used=3, score=91.5))
        dlg._on_row_double_clicked(0, 0)
        assert opened_targets == [out_proj]

        # Live bilingual switch EN <-> ZH
        dlg.set_language("zh")
        app.processEvents()
        assert "批量自动修图" in dlg.windowTitle()
        assert dlg.start_button.text() == "开始批量修图"
        assert not dlg._confirm_batch_start(1, BatchConfig(output_dir=tmp_path, cloud_max_calls=5))
        assert "最多重试" in prompts[-1] and "重试计入" in prompts[-1]

        # style_profile setter updates dialog memory for subsequent runs
        dlg.set_style_memory("Prefers subtle contrast.", {"sample_count": 3, "preferred_base_rendering": {}, "axes": {}})
        assert dlg._style_profile is not None and dlg._style_profile["sample_count"] == 3
    finally:
        set_global_language("en")
        dlg.close()
        dlg.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("command", ["pause", "cancel"])
def test_batch_delayed_progress_preserves_pause_cancel_and_active_details(tmp_path, qt_application_session, command):
    items = [BatchItemInput(tmp_path / "wait.ARW", "raw", "wait.ARW")]
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama")
    adapter = api.ApiCoach(cfg, "", transport=lambda *_: pytest.fail("no actual worker in this test"))
    dlg = BatchRetouchDialog(None, lang="en")
    dlg.set_items(items)
    dlg._active_row_indices = [0]
    dlg._runner = BatchRetouchRunner(items, BatchConfig(output_dir=tmp_path), adapter)
    dlg._running = True
    try:
        dlg._on_item_started(0)
        dlg.set_gate_disclosure_expanded(True)
        dlg._on_turn_progress(0, 1, 3, "analyze_color_zones")
        if command == "pause":
            dlg.toggle_pause()
        else:
            dlg.cancel_batch()
        dlg._on_turn_progress(0, 2, 3, "Finalizing structured guidance")
        assert ("Pause requested" if command == "pause" else "Cancelling") in dlg.status_label.text()
        assert "Queued for processing" not in dlg.gate_disclosure_text.toPlainText()
        assert "Running" in dlg.queue_table.item(0, 4).toolTip()
        dlg.set_language("zh")
        assert ("暂停" if command == "pause" else "取消") in dlg.status_label.text()
        assert "等待处理" not in dlg.gate_disclosure_text.toPlainText()
        if command == "pause":
            assert "结构化修图建议" in dlg.gate_disclosure_text.toPlainText()
            dlg._on_item_finished(0, br.BatchItemResult(items[0].source_path, "raw", "cancelled"))
            assert "已暂停" in dlg.status_label.text()
            dlg.toggle_pause()
            assert not dlg._runner.is_paused
        else:
            dlg._on_item_finished(0, br.BatchItemResult(items[0].source_path, "raw", "cancelled"))
        dlg._on_turn_progress(0, 3, 3, "Finalizing structured guidance")
        assert "已取消" in dlg.queue_table.item(0, 2).text()
        dlg._on_batch_finished(br.BatchRunSummary(tuple(dlg._results.values()), total_calls=1, aborted_reason="cancelled"))
        assert "已取消" in dlg.status_label.text() and "cancelled" not in dlg.status_label.text()
    finally:
        dlg._running = False
        dlg._runner = None
        dlg.close()
        dlg.deleteLater()
        qt_application_session.processEvents()


def test_batch_worker_error_releases_active_row_and_keeps_queued_items(tmp_path, qt_application_session):
    from photocoach.batch_ui import _BatchWorker

    items = [BatchItemInput(tmp_path / name, "raw", name) for name in ("done.ARW", "active.ARW", "next.NEF")]
    dlg = BatchRetouchDialog(None, lang="en")
    dlg.set_items(items)
    dlg._active_row_indices = [0, 1, 2]
    dlg._running = True
    received = []

    class BrokenRunner:
        def run(self, *, on_item_start, on_item_done, on_turn_progress):
            on_item_start(0, items[0])
            on_item_done(0, br.BatchItemResult(items[0].source_path, "raw", "unchanged_verified"))
            on_item_start(1, items[1])
            on_turn_progress(1, 2, 4, "analyze_color_zones")
            raise RuntimeError("Unexpected render failure at C:/private-folder/active.ARW")

    worker = _BatchWorker(BrokenRunner())
    worker.signals.itemStarted.connect(dlg._on_item_started)
    worker.signals.itemFinished.connect(dlg._on_item_finished)
    worker.signals.turnProgress.connect(dlg._on_turn_progress)
    worker.signals.batchError.connect(received.append)
    worker.signals.batchError.connect(dlg._on_batch_error)
    try:
        worker.run()
        assert not dlg._running and dlg._current_step is None
        assert dlg._results[0].status == "unchanged_verified" and 2 not in dlg._results
        assert dlg._failed_row_indices() == [1] and dlg._results[1].turns_used == 2
        assert dlg.queue_table.item(1, 2).text() == "Failed"
        assert dlg.queue_table.item(2, 2).text() == "Pending"
        assert "Unexpected render failure" in dlg.status_label.text()
        assert len(received) == 1 and "private-folder" not in received[0]
        assert "private-folder" not in dlg.status_label.text() and "active.ARW" not in dlg._results[1].error
        dlg._on_turn_progress(1, 3, 4, "Finalizing structured guidance")
        dlg.set_language("zh")
        assert dlg.queue_table.item(1, 2).text() == "失败" and dlg.queue_table.item(2, 2).text() == "待处理"
        assert dlg.outcome_counts()["failed"] == 1
    finally:
        dlg._running = False
        dlg.close()
        dlg.deleteLater()
        qt_application_session.processEvents()


def test_batch_runner_supports_inspect_raw_headroom_args(tmp_path: Path, monkeypatch):
    import photocoach.imaging as img_mod

    monkeypatch.setattr(br, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(img_mod, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(desktop, "decode_raw", _fake_decode_raw)

    src = tmp_path / "cfa_check.ARW"
    src.write_bytes(b"cfa-raw")
    out_dir = tmp_path / "BatchOut"

    seen_cfa_args: list[tuple[float, float, int]] = []

    class _FakeEngine(PreviewEngine):
        def inspect_raw_headroom(self, state, x_norm: float = 0.5, y_norm: float = 0.5, patch_px: int = 64) -> dict:
            seen_cfa_args.append((float(x_norm), float(y_norm), int(patch_px)))
            return {"sensor_clipped_fraction": 0.0, "recoverable": True, "patch_px": int(patch_px)}

    call_n = 0

    def transport(c, key, payload_bytes, cancel):
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            return 200, _tool_response("ollama", "inspect_raw_headroom", {"x_norm": 0.25, "y_norm": 0.75, "patch_px": 32})
        if call_n == 2:
            doc = json.loads(payload_bytes.decode("utf-8"))
            tool_msgs = [m for m in doc["messages"] if m.get("role") == "tool"]
            assert tool_msgs and "recoverable" in tool_msgs[-1]["content"]
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
                "workflow": _workflow("recommend"),
            })
        return 200, _final_response("ollama", _final_doc(
            decision="recommend",
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.35}],
        ))

    adapter = api.ApiCoach(api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"), "", transport=transport)
    cfg = BatchConfig(output_dir=out_dir, turn_policy="custom", custom_max_turns=4)
    runner = BatchRetouchRunner([BatchItemInput(src, "raw", src.name)], cfg, adapter)
    summary = runner.run(engine_factory=_FakeEngine)
    assert seen_cfa_args == [(0.25, 0.75, 32)]
    assert summary.results[0].status == "retouched"


def test_batch_outcome_counts_filter_and_gate_disclosure_helpers(tmp_path: Path):
    for label_en, label_zh in _STATUS_LABELS.values():
        for glyph in ("✓", "⚠", "✗"):
            assert glyph not in label_en and glyph not in label_zh

    statuses = [
        "pending",
        "running",
        "retouched",
        "unchanged_verified",
        "skipped",
        "needs_review",
        "failed",
        "cancelled",
        "budget_stopped",
    ]
    items = [BatchItemInput(tmp_path / f"{i}_{st}.ARW", "raw", f"{i}_{st}.ARW") for i, st in enumerate(statuses)]
    results = {
        i: br.BatchItemResult(items[i].source_path, "raw", st)  # type: ignore[arg-type]
        for i, st in enumerate(statuses)
    }
    # Out-of-range stale keys must not skew partition counts.
    results[99] = br.BatchItemResult(tmp_path / "stale.ARW", "raw", "failed")

    counts = compute_batch_outcome_counts(len(items), results)
    assert counts == {
        "all": 9,
        "completed": 2,
        "needs_review": 1,
        "failed": 1,
        "skipped": 1,
        "stopped": 2,
        "pending": 2,
    }
    assert (
        counts["completed"]
        + counts["needs_review"]
        + counts["failed"]
        + counts["skipped"]
        + counts["stopped"]
        + counts["pending"]
    ) == counts["all"]

    assert matches_outcome_filter(None, "all") is True
    assert matches_outcome_filter(None, "needs_review") is False
    assert matches_outcome_filter(results[5], "needs_review") is True
    assert matches_outcome_filter(results[5], "failed") is False
    assert matches_outcome_filter(results[6], "failed") is True
    with pytest.raises(ValueError, match="Unknown outcome filter"):
        matches_outcome_filter(None, "bogus")

    t_none_en, p_none_en, _ = format_batch_gate_disclosure(None, None, zh=False)
    t_none_zh, p_none_zh, _ = format_batch_gate_disclosure(None, None, zh=True)
    assert "Verification gate" in t_none_en and "Select any queued" in p_none_en
    assert "验证闸门" in t_none_zh and "选择任意照片" in p_none_zh

    pend_title, pend_plain, _ = format_batch_gate_disclosure(items[0], None, zh=False)
    assert "(Pending)" in pend_title and "strictly read-only" in pend_plain

    review_res = br.BatchItemResult(
        items[5].source_path,
        "raw",
        "needs_review",
        turns_used=4,
        trial_renders_used=1,
        score=38.0,
        summary="Heavy shadow lift",
        error="Highlight clipping exceeded threshold (+4.2%).",
        evidence_breakdown={
            "verified": ("Trial #1 rendered",),
            "inferred": ("Sky highlights clipped",),
            "unverified": ("No passing follow-up trial",),
        },
    )
    r_title_en, r_plain_en, r_html_en = format_batch_gate_disclosure(items[5], review_res, zh=False)
    assert "Verification gate details" in r_title_en
    assert "Gate reason: Highlight clipping exceeded threshold (+4.2%)." in r_plain_en
    assert "Verified: Trial #1 rendered" in r_plain_en
    assert "Model inferences: Sky highlights clipped" in r_plain_en
    assert "Unverified: No passing follow-up trial" in r_plain_en
    assert "Highlight clipping exceeded threshold" in r_html_en

    _, r_plain_zh, _ = format_batch_gate_disclosure(items[5], review_res, zh=True)
    assert "门禁原因：" in r_plain_zh and "已验证：" in r_plain_zh and "未验证：" in r_plain_zh

    hostile_item = BatchItemInput(tmp_path / "x.ARW", "raw", "Bad<script>Name\x00\x07\n.ARW")
    hostile_res = br.BatchItemResult(
        hostile_item.source_path,
        "raw",
        "failed",
        turns_used=1,
        error="<img src=x onerror=alert(1)>\r\n\x00\x07Timeout",
        evidence_breakdown={"verified": "plain-str", "inferred": (None, 0, {"k": 1}), "unverified": ()},  # type: ignore[arg-type]
    )
    h_title, h_plain, h_html = format_batch_gate_disclosure(hostile_item, hostile_res, zh=False)
    assert "\x00" not in h_title and "\x07" not in h_title and "\n" not in h_title
    assert "\x00" not in h_plain and "\x07" not in h_plain
    assert "<script>" not in h_html and "<img" not in h_html
    assert "&lt;script&gt;" in h_html and "&lt;img src=x onerror=alert(1)&gt;" in h_html
    assert "Verified:" not in h_plain
    assert "Model inferences: 0" in h_plain
    _, _, m_html = format_batch_gate_disclosure(
        items[0],
        br.BatchItemResult(items[0].source_path, "raw", "retouched", evidence_breakdown="bad"),  # type: ignore[arg-type]
        zh=False,
    )
    assert "Retouched" in m_html


def test_batch_retouch_dialog_outcome_filters_gate_disclosure_and_a11y(tmp_path: Path, qt_application_session):
    app = qt_application_session
    configure_appearance(app)
    names = [
        "01_sunset.ARW",
        "02_portrait.ARW",
        "03_street&alley.ARW",
        "04_night.NEF",
        "05_already.ARW",
        "06_capped.ARW",
    ]
    items = [BatchItemInput(tmp_path / name, "raw", name) for name in names]
    for it in items:
        it.source_path.write_bytes(b"raw")
    out_dir = tmp_path / "PhotoCoach_Export"
    out_dir.mkdir()
    proj0 = out_dir / "01_sunset.photocoach"
    proj0.write_text("{}", encoding="utf-8")

    results = [
        br.BatchItemResult(
            items[0].source_path,
            "raw",
            "retouched",
            export_path=out_dir / "01_sunset.jpg",
            project_path=proj0,
            turns_used=3,
            trial_renders_used=2,
            score=92.4,
            summary="Warm highlight recovery",
            evidence_breakdown={"verified": ("Score 92.4/100",), "inferred": (), "unverified": ()},
        ),
        br.BatchItemResult(
            items[1].source_path,
            "raw",
            "unchanged_verified",
            export_path=out_dir / "02_portrait.jpg",
            project_path=out_dir / "02_portrait.photocoach",
            turns_used=2,
            summary="Balanced unchanged",
        ),
        br.BatchItemResult(
            items[2].source_path,
            "raw",
            "needs_review",
            turns_used=4,
            trial_renders_used=1,
            score=38.0,
            summary="Attempted heavy shadow lift",
            error="Proposal blocked by highlight clipping check (+4.2% all-channel 255).",
            evidence_breakdown={
                "verified": ("Trial #1 rendered",),
                "inferred": ("Sky highlights clipped",),
                "unverified": ("No passing follow-up trial",),
            },
        ),
        br.BatchItemResult(
            items[3].source_path,
            "raw",
            "failed",
            turns_used=1,
            error="HTTP 503 <script>alert(1)</script> timeout",
        ),
        br.BatchItemResult(
            items[4].source_path,
            "raw",
            "skipped",
            export_path=out_dir / "05_already.jpg",
            summary="Output already exists (skipped).",
        ),
        br.BatchItemResult(
            items[5].source_path,
            "raw",
            "budget_stopped",
            error="Cloud session budget reached.",
        ),
    ]

    dlg = BatchRetouchDialog(
        None,
        connection_summary_provider=lambda: (True, False, "ollama", "qwen3.6:27b · 127.0.0.1:11434"),
        lang="en",
    )
    opened_targets: list[Path] = []
    dlg.openReviewRequested.connect(opened_targets.append)
    try:
        dlg.show()
        dlg.set_items(items, source_folder=tmp_path)
        dlg._active_row_indices = list(range(len(items)))
        for idx, res in enumerate(results):
            dlg._on_item_finished(idx, res)
        dlg._on_batch_finished(br.BatchRunSummary(tuple(results), total_calls=10))
        app.processEvents()

        # Primary CTA objectName & accessibility contracts
        assert dlg.start_button.objectName() == "primaryAction"
        assert dlg.queue_table.tabKeyNavigation() is False
        assert dlg.body_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert dlg.connection_banner.textFormat() == Qt.TextFormat.PlainText
        assert dlg.status_label.textFormat() == Qt.TextFormat.PlainText
        assert not dlg.is_gate_disclosure_expanded()
        assert not dlg.gate_disclosure_panel.isVisibleTo(dlg)

        # Outcome pill counts & conditional stopped pill
        assert dlg.outcome_counts() == {
            "all": 6,
            "completed": 2,
            "needs_review": 1,
            "failed": 1,
            "skipped": 1,
            "stopped": 1,
            "pending": 0,
        }
        assert dlg.filter_all_button.text() == "All (6)"
        assert dlg.filter_needs_review_button.text() == "Needs review (1)"
        assert dlg.filter_failed_button.text() == "Failed (1)"
        assert dlg.saved_count_label.text() == "Saved 2"
        assert dlg.skipped_count_label.text() == "Skipped 1"
        assert dlg.stopped_count_label.text() == "Stopped 1"
        assert dlg.stopped_count_label.isVisibleTo(dlg)

        # Deterministic visual Tab order across filter bar -> table -> disclosure -> settings -> footer
        focusable: list = []
        cur = dlg.filter_all_button
        for _ in range(120):
            if cur.focusPolicy() != Qt.FocusPolicy.NoFocus and cur not in focusable:
                focusable.append(cur)
            cur = cur.nextInFocusChain()
            if cur is dlg.filter_all_button and len(focusable) > 1:
                break
        assert focusable[:5] == [
            dlg.filter_all_button,
            dlg.filter_needs_review_button,
            dlg.filter_failed_button,
            dlg.queue_table,
            dlg.gate_disclosure_toggle,
        ]
        assert dlg.body_scroll not in focusable
        for w in (
            dlg.filter_all_button,
            dlg.filter_needs_review_button,
            dlg.filter_failed_button,
            dlg.saved_count_label,
            dlg.skipped_count_label,
            dlg.stopped_count_label,
            dlg.gate_disclosure_toggle,
            dlg.gate_disclosure_text,
            dlg.review_selected_button,
        ):
            assert bool(w.accessibleName().strip())

        # Select row 0, then filter to Needs review -> auto-selects row 2, preserves all checkboxes, escapes '&'
        dlg.queue_table.selectRow(0)
        app.processEvents()
        dlg.filter_needs_review_button.click()
        app.processEvents()
        assert dlg.active_outcome_filter == "needs_review"
        assert dlg.visible_row_indices() == [2]
        assert dlg.current_selected_row() == 2
        assert dlg.selected_row_indices() == [0, 1, 2, 3, 4, 5]
        assert "03_street&&alley.ARW" in dlg.gate_disclosure_toggle.text()
        assert "03_street&alley.ARW" in dlg.gate_disclosure_toggle.accessibleName()
        assert "&&" not in dlg.gate_disclosure_toggle.accessibleName()

        # Expand gate disclosure & verify full reason + evidence + review button
        dlg.gate_disclosure_toggle.click()
        app.processEvents()
        assert dlg.is_gate_disclosure_expanded()
        assert dlg.gate_disclosure_panel.isVisibleTo(dlg)
        disc_plain = dlg.gate_disclosure_text.toPlainText()
        assert "Proposal blocked by highlight clipping check" in disc_plain
        assert "No passing follow-up trial" in disc_plain
        dlg.review_selected_button.click()
        assert opened_targets == [items[2].source_path]

        # Switch to Failed filter -> selects row 3, escapes <script> in disclosure & tooltip, Enter opens review
        dlg.filter_failed_button.click()
        app.processEvents()
        assert dlg.visible_row_indices() == [3]
        assert dlg.current_selected_row() == 3
        assert "<script>" not in dlg.gate_disclosure_text.toHtml()
        assert "HTTP 503" in dlg.gate_disclosure_text.toPlainText()
        tip_html = dlg.queue_table.item(3, 4).toolTip()
        assert "<script>" not in tip_html and "&lt;script&gt;" in tip_html
        app.sendEvent(dlg.queue_table, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        assert opened_targets == [items[2].source_path, items[3].source_path]

        # Focus border QSS check (#79afff = 121, 175, 255) on unchecked warn/error pills and disclosure text
        dlg.filter_all_button.click()
        app.processEvents()
        for focus_widget in (dlg.filter_needs_review_button, dlg.filter_failed_button, dlg.gate_disclosure_text):
            focus_widget.setFocus()
            app.processEvents()
            top_px = focus_widget.grab().toImage().pixelColor(focus_widget.width() // 2, 0)
            assert (top_px.red(), top_px.green(), top_px.blue()) == (121, 175, 255)

        # Horizontal overflow invariants and screen fit (including narrow 580x400)
        avail = app.primaryScreen().availableGeometry()
        assert dlg.width() <= avail.width() and dlg.height() <= avail.height()
        assert dlg.body_scroll.horizontalScrollBar().maximum() == 0
        assert dlg.queue_table.horizontalScrollBar().maximum() == 0
        dlg.resize(900, 740)
        app.processEvents()
        assert dlg.body_scroll.horizontalScrollBar().maximum() == 0

        # Live bilingual switch updates pills, status summary, and gate disclosure
        dlg.set_language("zh")
        app.processEvents()
        assert dlg.filter_all_button.text() == "全部 (6)"
        assert dlg.filter_needs_review_button.text() == "待复核 (1)"
        assert dlg.filter_failed_button.text() == "失败 (1)"
        assert dlg.saved_count_label.text() == "已保存 2"
        assert "批次结束：" in dlg.status_label.text()
        assert "空格键" in dlg.gate_disclosure_toggle.accessibleDescription()
        assert "回车" not in dlg.gate_disclosure_toggle.accessibleDescription()

        # Cycling through an empty filter back to 'all' must not leave a stale currentRow phantom selection
        dlg.set_items([items[0], items[2]], source_folder=tmp_path)
        dlg._active_row_indices = [0, 1]
        dlg._on_item_finished(0, results[0])
        dlg._on_item_finished(1, results[2])
        dlg.queue_table.selectRow(1)
        app.processEvents()
        dlg.set_outcome_filter("failed")
        app.processEvents()
        assert dlg.visible_row_indices() == []
        assert dlg.filter_empty_label.isVisibleTo(dlg)
        assert dlg.current_selected_row() is None
        assert not dlg.review_selected_button.isEnabled()
        dlg.set_outcome_filter("all")
        app.processEvents()
        assert dlg.current_selected_row() is None
        assert not dlg.review_selected_button.isEnabled()

        # Calling set_items() clears active_row_indices and stale currentRow()
        dlg.queue_table.selectRow(1)
        app.processEvents()
        dlg.set_items([items[0]], source_folder=tmp_path)
        app.processEvents()
        assert dlg._active_row_indices == []
        assert dlg.current_selected_row() is None
        assert not dlg.review_selected_button.isEnabled()

        # Live progress under active filter: hidden start must not steal selection; matching finish reveals & selects
        dlg.set_items(items[:3], source_folder=tmp_path)
        dlg.set_outcome_filter("needs_review")
        dlg.set_gate_disclosure_expanded(True)
        dlg._active_row_indices = [0, 1, 2]
        dlg._on_item_started(0)
        assert dlg.current_selected_row() is None
        dlg._on_item_finished(0, results[0])
        assert dlg.visible_row_indices() == []
        dlg._on_item_finished(2, results[2])
        app.processEvents()
        assert dlg.visible_row_indices() == [2]
        assert dlg.current_selected_row() == 2

        # _failed_row_indices sorted order + retry resets filter to 'all' & preserves completed count
        dlg._results[0] = results[0]
        dlg._results[1] = results[3]
        dlg._results[2] = results[2]
        assert dlg._failed_row_indices() == [1, 2]
        dlg.set_outcome_filter("failed")
        dlg._adapter_factory = lambda: (
            api.ApiCoach(api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"), ""),
            api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"),
        )
        dlg._pool = type("_NoopPool", (), {"start": lambda self, w: None})()
        assert dlg.start_batch(row_indices=dlg._failed_row_indices(), skip_confirm=True) is True
        dlg._running = False
        assert dlg.active_outcome_filter == "all"
        assert dlg.outcome_counts()["completed"] == 1
        assert dlg.outcome_counts()["pending"] == 2

        dlg.set_items([], source_folder=None)
        app.processEvents()
        assert dlg.active_outcome_filter == "all"
        assert not dlg.filter_empty_label.isVisibleTo(dlg)
    finally:
        set_global_language("en")
        dlg.close()
        dlg.deleteLater()
        app.processEvents()

    # Timer deletion safety: toggling disclosure then deleting immediately must not raise RuntimeError
    dlg2 = BatchRetouchDialog(None, lang="en")
    dlg2.show()
    dlg2.set_gate_disclosure_expanded(True)
    dlg2.close()
    dlg2.deleteLater()
    app.processEvents()


def test_batch_config_bounds_validation(tmp_path: Path):
    out_dir = tmp_path / "out"
    for kwargs, pat in (
        ({"save_export": "yes"}, "save_export must be a boolean"),
        ({"save_project": 1}, "save_project must be a boolean"),
        ({"include_before": 0}, "include_before must be a boolean"),
        ({"per_photo_timeout_seconds": True}, "per_photo_timeout_seconds"),
        ({"per_photo_timeout_seconds": 10**400}, "per_photo_timeout_seconds"),
        ({"custom_max_turns": True}, "custom_max_turns"),
        ({"custom_max_turns": 0}, "custom_max_turns"),
        ({"custom_max_turns": 99}, "custom_max_turns"),
        ({"custom_max_trials": True}, "custom_max_trials"),
        ({"custom_max_trials": -1}, "custom_max_trials"),
        ({"custom_max_trials": 11}, "custom_max_trials"),
        ({"cloud_max_calls": True}, "cloud_max_calls"),
        ({"cloud_max_calls": 0}, "cloud_max_calls"),
        ({"cloud_max_usd": True}, "cloud_max_usd"),
        ({"cloud_max_usd": -1}, "cloud_max_usd"),
        ({"cloud_max_usd": "nan"}, "cloud_max_usd"),
        ({"cloud_reserve_usd": 0}, "cloud_reserve_usd"),
        ({"input_usd_per_million": -0.5}, "input_usd_per_million"),
        ({"output_usd_per_million": "bogus"}, "output_usd_per_million"),
    ):
        with pytest.raises(ValueError, match=pat):
            BatchConfig(output_dir=out_dir, **kwargs)  # type: ignore[arg-type]

    valid = BatchConfig(
        output_dir=out_dir,
        turn_policy="custom",
        custom_max_turns=6,
        custom_max_trials=4,
        cloud_max_calls=10,
        cloud_max_usd="2.50",  # type: ignore[arg-type]
        cloud_reserve_usd="0.01",  # type: ignore[arg-type]
    )
    assert valid.cloud_max_usd == Decimal("2.50")
    assert valid.cloud_reserve_usd == Decimal("0.01")


def test_batch_mid_photo_budget_exhaustion_stop_gates_and_sanitized_summary(tmp_path: Path, monkeypatch):
    import photocoach.imaging as img_mod

    priv_dir = tmp_path / "PrivateClient" / "Alice"
    priv_dir.mkdir(parents=True)
    raws = [priv_dir / f"r45_{i}.ARW" for i in range(1, 6)]
    for idx, p in enumerate(raws, 1):
        p.write_bytes(f"r45-bytes-{idx}".encode("utf-8"))
    orig_hashes = {p: sha256_file(p) for p in raws}
    out_dir = tmp_path / "BatchOut"

    decode_fn_calls = 0

    def local_decode(path, options=RawOptions(), *, half_size=True, cancel=None):
        nonlocal decode_fn_calls
        decode_fn_calls += 1
        return _fake_decode_raw(Path(path), options, half_size=half_size, cancel=cancel)

    monkeypatch.setattr(img_mod, "decode_raw", _fake_decode_raw)

    # 1. Mid-photo cloud BudgetExceeded across all 3 failure modes + clean skip-policy resume.
    # Mode A (Turn 1 pre-blocked): cloud_max_calls=1 spent by item 0's analyze_color_zones (Turn 1),
    #   then item 0 Turn 2 hits BudgetExceeded without a trial -> budget_stopped with turns_used == 1!
    calls_a = 0

    def transport_a(c, key, payload_bytes, cancel):
        nonlocal calls_a
        calls_a += 1
        return 200, _tool_response("gemini", "analyze_color_zones", {"region": "whole"})

    cfg_a = BatchConfig(output_dir=out_dir, collision_policy="skip", cloud_max_calls=1, turn_policy="auto")
    ad_a = api.ApiCoach(api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"), "k", transport=transport_a)
    sum_a = BatchRetouchRunner(
        [BatchItemInput(raws[0], "raw", raws[0].name), BatchItemInput(raws[1], "raw", raws[1].name)],
        cfg_a,
        ad_a,
    ).run(decode_raw_fn=local_decode)
    assert sum_a.total_calls == 1 and calls_a == 1
    assert sum_a.stopped_count == 2
    assert sum_a.results[0].status == "budget_stopped" and sum_a.results[0].turns_used == 1
    assert sum_a.results[1].status == "budget_stopped" and sum_a.results[1].turns_used == 0
    assert not (out_dir / "r45_1.jpg").exists() and not (out_dir / "r45_1.photocoach").exists()

    # Mode B: Item 0 completes in 2 calls; Item 1 spends 3rd call on Turn 1 propose_and_preview_trial,
    #   then Turn 2 hits BudgetExceeded -> AgentRuntime synthesizes fallback with budget_exhausted span ->
    #   batch_retouch must mark it budget_stopped and NEVER export unfinalized draft!
    calls_b = 0

    def transport_b(c, key, payload_bytes, cancel):
        nonlocal calls_b
        calls_b += 1
        acts = [{"operation": "add", "parameter": "exposure_ev", "value": 0.40}]
        if calls_b in (1, 3):
            return 200, _tool_response("gemini", "propose_and_preview_trial", {"actions": acts, "workflow": _workflow("recommend")})
        return 200, _final_response("gemini", _final_doc(decision="recommend", actions=acts))

    cfg_b = BatchConfig(output_dir=out_dir, collision_policy="skip", cloud_max_calls=3, turn_policy="auto")
    ad_b = api.ApiCoach(api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"), "k", transport=transport_b)
    sum_b = BatchRetouchRunner(
        [BatchItemInput(raws[0], "raw", raws[0].name), BatchItemInput(raws[1], "raw", raws[1].name)],
        cfg_b,
        ad_b,
    ).run(decode_raw_fn=local_decode)
    assert sum_b.total_calls == 3 and calls_b == 3
    assert decode_fn_calls == 1
    assert sum_b.results[0].status == "retouched"
    assert sum_b.results[1].status == "budget_stopped" and sum_b.results[1].turns_used == 1
    assert sum_b.results[1].export_path is None and sum_b.results[1].project_path is None
    assert not (out_dir / "r45_2.jpg").exists() and not (out_dir / "r45_2.photocoach").exists()

    # Mode C: Pre-exhausted budget passed directly to process_single_batch_item on Turn 1 -> budget_stopped (not failed).
    exhausted_budget = SessionBudget(call_limit=1)
    t_used = exhausted_budget.reserve()
    exhausted_budget.settle(t_used, success=True)
    res_c = process_single_batch_item(
        BatchItemInput(raws[2], "raw", raws[2].name),
        cfg_b,
        ad_b,
        exhausted_budget,
        decode_raw_fn=local_decode,
    )
    assert res_c.status == "budget_stopped" and res_c.turns_used == 0

    # Mode D: Mid-photo USD budget exhaustion (cloud_max_usd=0.015, cloud_reserve_usd=0.01):
    #   Turn 1 spends ~$0.01 reserving/settling; Turn 2 exceeds remaining USD cap -> budget_stopped, 0 exports.
    cfg_usd = BatchConfig(
        output_dir=tmp_path / "UsdOut",
        cloud_max_calls=10,
        cloud_max_usd=Decimal("0.015"),
        cloud_reserve_usd=Decimal("0.01"),
        input_usd_per_million=Decimal("100.0"),
        output_usd_per_million=Decimal("100.0"),
        turn_policy="auto",
    )
    sum_usd = BatchRetouchRunner(
        [BatchItemInput(raws[0], "raw", raws[0].name), BatchItemInput(raws[1], "raw", raws[1].name)],
        cfg_usd,
        ad_a,
    ).run(decode_raw_fn=local_decode)
    assert sum_usd.results[0].status == "budget_stopped" and sum_usd.results[0].turns_used == 1
    assert sum_usd.results[1].status == "budget_stopped" and sum_usd.results[1].turns_used == 0
    assert not any((tmp_path / "UsdOut").glob("*")) if (tmp_path / "UsdOut").exists() else True

    # Mode E: Genuine provider HTTP 429 on final allowed call must remain 'failed', NOT 'budget_stopped'.
    def transport_429(c, key, payload_bytes, cancel):
        raise api.ApiError("rate_limit", http_status=429)

    ad_429 = api.ApiCoach(api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"), "k", transport=transport_429)
    sum_429 = BatchRetouchRunner(
        [BatchItemInput(raws[0], "raw", raws[0].name), BatchItemInput(raws[1], "raw", raws[1].name)],
        BatchConfig(output_dir=tmp_path / "Out429", cloud_max_calls=1),
        ad_429,
    ).run(decode_raw_fn=local_decode)
    assert sum_429.results[0].status == "failed"
    assert sum_429.results[1].status == "budget_stopped" and sum_429.results[1].turns_used == 0

    # 2. Policy-blocked stop + mid-run aborted Trial #1 + blocked trial -> all held in needs_review!
    calls_gate = 0

    def transport_gate(c, key, payload_bytes, cancel):
        nonlocal calls_gate
        calls_gate += 1
        if calls_gate == 1:
            # Contradictory stop with actions -> action_notice -> needs_review
            return 200, _final_response("ollama", _final_doc(
                decision="stop",
                actions=[{"operation": "set", "parameter": "exposure_ev", "value": 0.45}],
            ))
        if calls_gate == 2:
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 0.45}],
                "workflow": _workflow("recommend"),
            })
        if calls_gate == 3:
            # Mid-run abort after trial -> aborted_reason set -> needs_review (no silent export!)
            raise api.ApiError("timeout")
        blocked_wf = {
            **_workflow("recommend"),
            "checks": [{
                "region": "center",
                "metric": "mean_luminance",
                "direction": "decrease",
                "expectation": "Reduce center luminance without raising exposure.",
            }],
        }
        if calls_gate == 4:
            # Blocked trial (contradicts expected luminance decrease) followed by unblocked? No, final repeats blocked action
            return 200, _tool_response("ollama", "propose_and_preview_trial", {
                "actions": [{"operation": "add", "parameter": "exposure_ev", "value": 4.0}],
                "workflow": blocked_wf,
            })
        blocked_doc = _final_doc(
            decision="recommend",
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 4.0}],
        )
        blocked_doc["workflow"] = blocked_wf
        return 200, _final_response("ollama", blocked_doc)

    ad_gate = api.ApiCoach(api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"), "", transport=transport_gate)
    gate_dir = tmp_path / "GateOut"
    cfg_gate = BatchConfig(output_dir=gate_dir, turn_policy="custom", custom_max_turns=2)
    sum_gate = BatchRetouchRunner(
        [BatchItemInput(p, "raw", p.name) for p in raws[2:5]],
        cfg_gate,
        ad_gate,
    ).run(decode_raw_fn=local_decode)
    assert [r.status for r in sum_gate.results] == ["needs_review", "needs_review", "needs_review"]
    assert all(r.export_path is None and r.project_path is None for r in sum_gate.results)
    assert not any(gate_dir.glob("*")) if gate_dir.exists() else True

    # 3. Sanitization & summarize_batch_run replay invariants (paths, UNC, relative, newlines, keys, hashes, NaN guard).
    hostile_txt = sanitize_batch_text(
        f"Err {raws[0]}\r\nsk-secretkey1234567890\n//nas/share/Client Dir/shot.jpg\nhash={orig_hashes[raws[0]]}",
        forbidden_literals=(str(priv_dir), raws[0].name, orig_hashes[raws[0]]),
    )
    assert "\n" not in hostile_txt and "\r" not in hostile_txt
    for tok in ("PrivateClient", "Alice", "r45_1.ARW", "//nas/share", "Client Dir", "secretkey1234567890", orig_hashes[raws[0]]):
        assert tok not in hostile_txt

    def bad_decode(path, options=RawOptions(), *, half_size=True, cancel=None):
        raise RuntimeError(f"Cannot read {path} token=tok_secret99 sk-secretbatch987654")

    class _BadEngine(PreviewEngine):
        def photo(self, path, options=RawOptions()):
            raise RuntimeError(f"Load failed on {path} hash={orig_hashes[raws[3]]} api_key=leak999")

    san_dir = tmp_path / "SanOut"
    res_err = process_single_batch_item(
        BatchItemInput(raws[3], "raw", raws[3].name),
        BatchConfig(output_dir=san_dir),
        ad_gate,
        SessionBudget(call_limit=None),
        engine=_BadEngine(),
        decode_raw_fn=bad_decode,
    )
    assert res_err.status == "failed"
    for leak in ("PrivateClient", "Alice", "r45_4.ARW", orig_hashes[raws[3]], "leak999"):
        assert leak not in res_err.error

    # Pre-load .photocoach error must also scrub internal state.source_path even if engine.photo raises before runtime.
    rel_proj_dir = tmp_path / "RelativeClient" / "Secret Shoot"
    rel_proj_dir.mkdir(parents=True)
    rel_src = rel_proj_dir / "shot_rel.ARW"
    rel_src.write_bytes(b"rel-proj-bytes")
    monkeypatch.chdir(tmp_path)
    rel_proj = Path("proj_err.photocoach")
    st_proj = StateStore()
    st_proj.activate(Path("RelativeClient/Secret Shoot/shot_rel.ARW"), sha256_file(rel_src), base_rendering="natural_v1")
    write_project(rel_proj, snapshot_project(st_proj))
    res_proj_err = process_single_batch_item(
        BatchItemInput(rel_proj, "project", rel_proj.name),
        BatchConfig(output_dir=san_dir),
        ad_gate,
        SessionBudget(call_limit=None),
        engine=_BadEngine(),
        decode_raw_fn=bad_decode,
    )
    assert res_proj_err.status == "failed"
    assert "RelativeClient" not in res_proj_err.error and "Secret Shoot" not in res_proj_err.error and "shot_rel" not in res_proj_err.error

    mixed_summary = br.BatchRunSummary(
        results=(
            sum_b.results[0],
            sum_b.results[1],
            sum_gate.results[0],
            res_err,
            br.BatchItemResult(
                Path("RelativeClient/raw5.ARW"),
                "raw",
                "retouched",
                score="bad-score",  # type: ignore[arg-type]
                turns_used=10**400,  # type: ignore[arg-type]
                summary=f"Done RelativeClient/raw5.ARW sk-abc123456789",
            ),
        ),
        total_calls=7,
        aborted_reason=f"Budget stopped at //nas/share/Client Dir/r.ARW AIzaSyLeak1234567890123",
        elapsed_seconds=-2.5,
    )
    rep = summarize_batch_run(mixed_summary)
    dumped = json.dumps(rep, allow_nan=False)
    for leak in (
        "PrivateClient",
        "Alice",
        "RelativeClient",
        "r45_1.ARW",
        "r45_2.ARW",
        "//nas/share",
        "sk-abc123456789",
        "AIzaSyLeak",
        orig_hashes[raws[3]],
    ):
        assert leak not in dumped
    cnts = rep["counts"]
    assert cnts["completed"] + cnts["needs_review"] + cnts["failed"] + cnts["skipped"] + cnts["stopped"] + cnts["pending"] == cnts["all"] == 5
    assert rep["elapsed_seconds"] == 0.0 and rep["items"][4]["score"] is None
    assert all(sha256_file(p) == h for p, h in orig_hashes.items())


def test_round57_batch_local_ollama_single_turn_verified_mode_and_gates(tmp_path: Path, monkeypatch):
    import photocoach.imaging as img_mod
    from photocoach.agent_memory import StyleMemoryStore
    from photocoach.ollama_client import LocalError, register_model_capabilities

    monkeypatch.setattr(br, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(img_mod, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(desktop, "decode_raw", _fake_decode_raw)

    raws = [tmp_path / f"r57_{i}.ARW" for i in range(1, 9)]
    for idx, p in enumerate(raws, start=1):
        p.write_bytes(f"r57-bytes-{idx}".encode("utf-8"))
    orig_hashes = {p: sha256_file(p) for p in raws}
    out_dir = tmp_path / "R57Out"

    seen_payloads: list[dict] = []
    call_idx = 0

    def _vl_transport(c, key, payload_bytes, cancel):
        nonlocal call_idx
        call_idx += 1
        doc = json.loads(payload_bytes.decode("utf-8"))
        seen_payloads.append(doc)
        assert "tools" not in doc, "Non-tool Ollama model must never receive tool schemas"
        if call_idx == 1:
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.40}],
            ))
        if call_idx == 2:
            return 200, _final_response("ollama", _final_doc(decision="stop", actions=[]))
        if call_idx == 3:
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "set", "parameter": "detail.sharpening", "value": 45}],
            ))
        if call_idx == 4:
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "set", "parameter": "lens_corrections.ca_red", "value": 25}],
            ))
        if call_idx == 5:
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[
                    {"operation": "set", "parameter": "exposure_ev", "value": 1.2},
                    {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.14], [0.50, 0.30], [0.75, 0.60], [1.0, 1.0]]},
                ],
            ))
        if call_idx == 6:
            # Excessive lift causes clipping warning (needs_repair=True) -> held in needs_review
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "set", "parameter": "exposure_ev", "value": 3.5}],
            ))
        if call_idx == 7:
            return 200, _final_response("ollama", _final_doc(decision="inspect", actions=[]))
        # Call 8: legacy reply without workflow -> held in needs_review
        legacy_doc = _final_doc(decision="recommend", actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.25}])
        legacy_doc.pop("workflow")
        return 200, _final_response("ollama", legacy_doc)

    adapter = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"),
        "",
        transport=_vl_transport,
    )
    assert adapter.supports_tools is False
    cfg = BatchConfig(output_dir=out_dir, turn_policy="auto")
    summary = BatchRetouchRunner([BatchItemInput(p, "raw", p.name) for p in raws], cfg, adapter).run()
    assert len(seen_payloads) == 8
    assert br.DEFAULT_BATCH_SINGLE_TURN_QUESTION in seen_payloads[0]["messages"][1]["content"]
    assert all("propose_and_preview_trial" not in p["messages"][1]["content"] for p in seen_payloads)

    r1, r2, r3, r4, r5, r6, r7, r8 = summary.results
    assert r1.status == "retouched" and r1.turns_used == 1 and r1.trial_renders_used == 1
    assert r1.export_path is not None and r1.export_path.is_file()
    assert r1.project_path is not None and r1.project_path.is_file()
    assert read_project(r1.project_path).current.exposure_ev == pytest.approx(0.40)
    assert r1.evidence_breakdown is not None and r1.evidence_breakdown["verified"]
    assert "visual expectation unverified" in r1.evidence_breakdown["verified"][0]
    assert any("did not visually inspect" in s for s in r1.evidence_breakdown["unverified"])

    assert r2.status == "unchanged_verified" and r2.turns_used == 1 and r2.trial_renders_used == 0
    assert r2.export_path is not None and r2.export_path.is_file()
    assert r2.evidence_breakdown is not None
    assert "visual balance remains unverified" in r2.evidence_breakdown["verified"][0]

    for held in (r3, r4, r5, r6, r7, r8):
        assert held.status == "needs_review", held
        assert held.turns_used == 1
        assert held.export_path is None and held.project_path is None
    assert r5.trial_renders_used == 0  # blocked pre-render by exposure_curve_conflict
    assert r6.trial_renders_used == 1
    assert "Measurements check the stated change" not in r6.error
    assert any(tok in r6.error.lower() for tok in ("ceiling", "clipping", "brightest", "blowout", "highlight")), r6.error
    assert r7.trial_renders_used == 0
    assert r8.trial_renders_used == 0
    for idx in range(3, 9):
        assert not (out_dir / f"r57_{idx}.jpg").exists()
        assert not (out_dir / f"r57_{idx}.photocoach").exists()

    # decision='stop' with non-empty actions must NOT export as unchanged_verified.
    stop_with_actions = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"),
        "",
        transport=lambda c, k, b, ev: (200, _final_response("ollama", _final_doc(
            decision="stop",
            actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.25}],
        ))),
    )
    bad_stop_res = process_single_batch_item(
        BatchItemInput(raws[2], "raw", raws[2].name),
        BatchConfig(output_dir=out_dir),
        stop_with_actions,
        SessionBudget(call_limit=None),
    )
    assert bad_stop_res.status == "needs_review" and bad_stop_res.trial_renders_used == 0
    assert bad_stop_res.export_path is None and bad_stop_res.project_path is None

    # Pre-cancelled run after prepare_runtime must not consume a SessionBudget call slot.
    cancel_ev = threading.Event()
    cancel_budget = SessionBudget(call_limit=5)
    cancel_after_prep = process_single_batch_item(
        BatchItemInput(raws[2], "raw", raws[2].name),
        BatchConfig(output_dir=out_dir),
        stop_with_actions,
        cancel_budget,
        prepare_runtime=lambda ev: cancel_ev.set(),
        cancel=cancel_ev,
    )
    assert cancel_after_prep.status == "cancelled" and cancel_budget.attempts == 0

    # Export failure after a single-turn trial render must preserve trial_renders_used == 1.
    def _fail_export(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(br, "_export_and_save_dual", _fail_export)
        exp_fail_adapter = api.ApiCoach(
            api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"),
            "",
            transport=lambda c, k, b, ev: (200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.30}],
            ))),
        )
        exp_fail_res = process_single_batch_item(
            BatchItemInput(raws[2], "raw", raws[2].name),
            BatchConfig(output_dir=out_dir),
            exp_fail_adapter,
            SessionBudget(call_limit=None),
        )
        assert exp_fail_res.status == "failed" and exp_fail_res.trial_renders_used == 1
        assert "disk full" in exp_fail_res.error

    # Opt-in style_profile drift guard also blocks single-turn drift before exporting.
    sm = StyleMemoryStore(tmp_path / "style.json")
    sm.set_enabled(True)
    from photocoach.state import EditValues

    sm.record_applied_edit(EditValues(), read_project(r1.project_path).current)
    sm.record_applied_edit(EditValues(), EditValues(exposure_ev=0.35))
    drift_out = tmp_path / "DriftOut"
    drift_adapter = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"),
        "",
        transport=lambda c, k, b, ev: (200, _final_response("ollama", _final_doc(
            decision="recommend",
            actions=[{"operation": "set", "parameter": "exposure_ev", "value": 1.8}],
        ))),
    )
    drift_res = process_single_batch_item(
        BatchItemInput(raws[2], "raw", raws[2].name),
        BatchConfig(output_dir=drift_out),
        drift_adapter,
        SessionBudget(call_limit=None),
        style_profile=sm.style_profile(),
    )
    assert drift_res.status == "needs_review" and drift_res.trial_renders_used == 0
    assert "Style drift guard" in drift_res.error
    assert not (drift_out / "r57_3.jpg").exists()

    # Runtime lifecycle: prepare_runtime skipped on already-exported items, dynamic capability downgrade,
    # lock released before export, busy lock skips budget reservation, and LocalError mappings.
    custom_port = 12345
    custom_tag = "custom-vlm:7b"
    try:
        register_model_capabilities(custom_tag, has_vision=True, supports_tools=True, has_thinking=False, port=custom_port)
        prep_calls: list[int] = []
        lock = threading.Lock()
        lock_states_transport: list[bool] = []
        lock_states_decode: list[bool] = []
        dyn_payloads: list[dict] = []

        def _dyn_prep(cancel):
            prep_calls.append(1)
            assert not lock.locked(), "prepare_runtime must run before acquiring inference_lock"
            register_model_capabilities(custom_tag, has_vision=True, supports_tools=False, has_thinking=False, port=custom_port)

        def _dyn_decode(path, options=RawOptions(), *, half_size=True, cancel=None):
            lock_states_decode.append(lock.locked())
            return _fake_decode_raw(Path(path), options, half_size=half_size, cancel=cancel)

        def _dyn_transport(c, k, b, ev):
            lock_states_transport.append(lock.locked())
            dyn_payloads.append(json.loads(b.decode("utf-8")))
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.30}],
            ))

        dyn_adapter = api.ApiCoach(
            api.ApiConfig(f"http://127.0.0.1:{custom_port}/api/chat", custom_tag, "ollama"),
            "",
            transport=_dyn_transport,
        )
        assert dyn_adapter.supports_tools is True
        dyn_out = tmp_path / "DynOut"
        dyn_runner = BatchRetouchRunner(
            [BatchItemInput(raws[0], "raw", raws[0].name)],
            BatchConfig(output_dir=dyn_out, collision_policy="skip"),
            dyn_adapter,
            prepare_runtime=_dyn_prep,
            inference_lock=lock,
        )
        s_dyn1 = dyn_runner.run(decode_raw_fn=_dyn_decode)
        assert s_dyn1.results[0].status == "retouched"
        assert dyn_adapter.supports_tools is False
        assert "tools" not in dyn_payloads[0]
        assert len(prep_calls) == 1
        assert lock_states_transport == [True]
        assert lock_states_decode == [False]
        assert not lock.locked()

        # Re-run with skip policy must NOT call prepare_runtime again.
        s_dyn2 = dyn_runner.run(decode_raw_fn=_dyn_decode)
        assert s_dyn2.results[0].status == "skipped"
        assert len(prep_calls) == 1

        # Held inference_lock fails cleanly with busy and does NOT consume a budget attempt.
        busy_budget = SessionBudget(call_limit=5)
        assert lock.acquire(blocking=False)
        try:
            busy_res = process_single_batch_item(
                BatchItemInput(raws[1], "raw", raws[1].name),
                BatchConfig(output_dir=dyn_out),
                dyn_adapter,
                busy_budget,
                inference_lock=lock,
            )
            assert busy_res.status == "failed" and "previous connection" in busy_res.error.lower()
            assert busy_budget.attempts == 0
        finally:
            lock.release()

        # prepare_runtime LocalError('cancelled') -> cancelled; LocalError('vision') -> failed (sanitized).
        cancel_res = process_single_batch_item(
            BatchItemInput(raws[1], "raw", raws[1].name),
            BatchConfig(output_dir=dyn_out),
            dyn_adapter,
            SessionBudget(call_limit=None),
            prepare_runtime=lambda ev: (_ for _ in ()).throw(LocalError("cancelled")),
        )
        assert cancel_res.status == "cancelled"

        vision_res = process_single_batch_item(
            BatchItemInput(raws[1], "raw", raws[1].name),
            BatchConfig(output_dir=dyn_out),
            dyn_adapter,
            SessionBudget(call_limit=None),
            prepare_runtime=lambda ev: (_ for _ in ()).throw(LocalError("vision", detail=f"bad {raws[1]}")),
        )
        assert vision_res.status == "failed"
        assert raws[1].name not in vision_res.error

        # LocalError code alignment with ApiCoach._dispatch (http/response/busy/timeout/connection).
        with pytest.raises(api.ApiError) as http_exc:
            br._run_prepare_runtime(
                lambda ev: (_ for _ in ()).throw(LocalError("http", http_status=503, detail="engine down")),
                threading.Event(),
            )
        assert http_exc.value.code == "http_error" and http_exc.value.http_status == 503
        with pytest.raises(api.ApiError) as resp_exc:
            br._run_prepare_runtime(
                lambda ev: (_ for _ in ()).throw(LocalError("response", detail="bad json")),
                threading.Event(),
            )
        assert resp_exc.value.code == "invalid_response"
        for code, expected in (("busy", "busy"), ("timeout", "timeout"), ("connection", "local_connection")):
            with pytest.raises(api.ApiError) as err_exc:
                br._run_prepare_runtime(
                    lambda ev, c=code: (_ for _ in ()).throw(LocalError(c, detail="local err")),
                    threading.Event(),
                )
            assert err_exc.value.code == expected
    finally:
        from photocoach import ollama_client as _oc

        _oc._OBSERVED_CAPABILITIES.pop((custom_port, custom_tag), None)
        _oc._OBSERVED_CAPABILITIES.pop((-1, custom_tag), None)

    assert all(sha256_file(p) == h for p, h in orig_hashes.items())


def test_round57_batch_multi_turn_forwards_presets_snapshots_and_dialog_ui(tmp_path: Path, monkeypatch, qt_application_session):
    from photocoach.presets import create_preset
    from photocoach.state import EditValues
    from PySide6.QtWidgets import QMessageBox

    import photocoach.imaging as img_mod
    monkeypatch.setattr(br, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(img_mod, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(desktop, "decode_raw", _fake_decode_raw)

    raw = tmp_path / "r57_snap.ARW"
    raw.write_bytes(b"r57-snap-raw")
    digest = sha256_file(raw)
    proj_path = tmp_path / "r57_snap.photocoach"
    st_store = StateStore()
    st_store.activate(raw, digest, base_rendering="natural_v1")
    st_store.set_parameter("contrast", 0.12)
    st_store.save_snapshot("Initial Clean")
    write_project(proj_path, snapshot_project(st_store))
    _, user_presets = create_preset((), "Studio Warm", EditValues(exposure_ev=0.20))

    seen_inv: list[dict] = []
    call_n = 0

    def _inv_transport(c, k, b, ev):
        nonlocal call_n
        call_n += 1
        doc = json.loads(b.decode("utf-8"))
        if call_n == 1:
            return 200, _tool_response("ollama", "inspect_presets_and_snapshots", {"scope": "all"})
        for m in doc.get("messages", ()):
            if m.get("role") == "tool" and m.get("tool_name") == "inspect_presets_and_snapshots":
                seen_inv.append(json.loads(m["content"]))
        return 200, _final_response("ollama", _final_doc(decision="stop", actions=[]))

    adapter = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"),
        "",
        transport=_inv_transport,
    )
    out_dir = tmp_path / "SnapOut"
    res = process_single_batch_item(
        BatchItemInput(proj_path, "project", proj_path.name),
        BatchConfig(output_dir=out_dir, turn_policy="custom", custom_max_turns=3),
        adapter,
        SessionBudget(call_limit=None),
        user_presets=user_presets,
    )
    assert res.status == "unchanged_verified"
    assert seen_inv
    assert seen_inv[0]["presets"]["user"][0]["name"] == "Studio Warm"
    assert seen_inv[0]["snapshots"]["items"][0]["name"] == "Initial Clean"

    # BatchRetouchDialog: 5-tuple supports_tools=False banner, disabled multi-turn controls, EN/ZH,
    # 4-tuple backward compat, set_user_presets, and locked inference_lock refusal.
    app = qt_application_session
    configure_appearance(app)
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(str(a[2])))

    lock = threading.Lock()
    dlg = BatchRetouchDialog(
        None,
        adapter_factory=lambda: (adapter, adapter.config),
        connection_summary_provider=lambda: (True, False, "ollama", "qwen3-vl:8b · 127.0.0.1", False),
        inference_lock=lock,
        lang="en",
    )
    try:
        assert "Single-turn verified mode" in dlg.connection_banner.text()
        assert "Single-turn verified" in dlg.turn_policy_combo.itemText(0)
        assert not dlg.turn_policy_combo.isEnabled()
        assert not dlg.max_turns_spin.isEnabled()
        assert not dlg.max_trials_spin.isEnabled()
        assert not dlg.restore_auto_button.isEnabled()
        assert dlg.timeout_spin.isEnabled()
        dlg.set_language("zh")
        assert "单轮核验模式" in dlg.connection_banner.text()
        assert "单轮核验模式" in dlg.turn_policy_combo.itemText(0)

        dlg.set_user_presets(user_presets)
        assert any(dlg.preset_combo.itemText(i) == "Studio Warm" for i in range(dlg.preset_combo.count()))
        dlg.set_items([BatchItemInput(raw, "raw", raw.name)])
        dlg.output_dir_edit.setText(str(tmp_path / "DlgOut"))
        cfg_built = dlg.build_config()
        assert cfg_built.turn_policy == "auto" and cfg_built.custom_max_turns is None

        assert lock.acquire(blocking=False)
        try:
            started = dlg.start_batch(skip_confirm=True)
            assert started is False and warnings and "另一个本地 AI" in warnings[-1]
        finally:
            lock.release()
    finally:
        dlg.close()
        dlg.deleteLater()

    # 4-tuple backward compatibility defaults supports_tools=True; toggling to supports_tools=False
    # resets custom turn policy and keeps timeout_spin reachable inside Advanced... while locking turns/trials.
    summary_state: list[tuple] = [(True, False, "ollama", "qwen3.6:27b · 127.0.0.1")]
    dlg4 = BatchRetouchDialog(
        None,
        connection_summary_provider=lambda: summary_state[0],
        lang="en",
    )
    try:
        assert dlg4.turn_policy_combo.isEnabled()
        assert "Auto cap 8 turns/photo" in dlg4.connection_banner.text()
        dlg4.turn_policy_combo.setCurrentIndex(1)
        dlg4.advanced_turn_toggle.setChecked(True)
        assert dlg4.max_turns_spin.isEnabled() and dlg4.max_trials_spin.isEnabled()
        summary_state[0] = (True, False, "ollama", "qwen3-vl:8b · 127.0.0.1", False)
        dlg4.refresh_connection_status()
        assert dlg4.turn_policy_combo.currentIndex() == 0
        assert not dlg4.turn_policy_combo.isEnabled()
        assert not dlg4.max_turns_spin.isEnabled()
        assert not dlg4.max_trials_spin.isEnabled()
        assert not dlg4.restore_auto_button.isEnabled()
        assert dlg4.timeout_spin.isEnabled()
    finally:
        dlg4.close()
        dlg4.deleteLater()

    # MainWindow wiring: 5-tuple summary, local_config preparer, _local_dialog.busy guard,
    # and live preset/connection refresh on an open non-modal BatchRetouchDialog.
    from types import SimpleNamespace
    from photocoach.connections import ApiSettings
    from photocoach.local_runtime import LocalConfig

    w = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "mw-settings.json"))
    try:
        w.api_settings = ApiSettings(api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"), "none")
        w.local_config = LocalConfig(
            model="qwen3-vl:8b",
            port=11435,
            supports_tools=False,
        )
        summary5 = w._batch_connection_summary()
        assert len(summary5) == 5 and summary5[0] is True and summary5[1] is False and summary5[4] is False

        prep_calls = []
        monkeypatch.setattr(w.local_runtime, "ensure_ready", lambda cfg, c: prep_calls.append(cfg.model))
        prep = w._build_batch_runtime_preparer(w.api_settings.config)
        assert callable(prep)
        prep(threading.Event())
        assert prep_calls == ["qwen3-vl:8b"]

        w._local_dialog = SimpleNamespace(busy=True)
        with pytest.raises(api.ApiError) as exc_info:
            w._build_batch_adapter()
        assert exc_info.value.code == "busy"
        w._local_dialog = None

        w.open_batch_retouch()
        assert w._batch_dialog is not None
        assert "Single-turn verified mode" in w._batch_dialog.connection_banner.text()
        w.store.activate(raw, digest, base_rendering="natural_v1")
        w._commit_preset_change(
            lambda: create_preset(w._presets, "Live Added", EditValues(exposure_ev=0.15)),
            lambda p: f"Saved {p.name}",
            lambda p: f"已保存 {p.name}",
        )
        assert any(
            w._batch_dialog.preset_combo.itemText(i) == "Live Added"
            for i in range(w._batch_dialog.preset_combo.count())
        )
        w.api_settings = ApiSettings(
            api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-2.5-flash", "gemini"),
            "session",
        )
        w._update_coach_status()
        assert w._batch_dialog._is_cloud is True
    finally:
        w._local_dialog = None
        w._close_approved = True
        w.close()
        w.deleteLater()


@pytest.mark.parametrize("change", ["disable", "clear", "enable"])
def test_batch_start_uses_current_style_memory(tmp_path, qt_application_session, monkeypatch, change):
    from photocoach.state import EditValues

    raw = tmp_path / "photo.NEF"
    raw.write_bytes(b"fixture")
    cfg = api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama")
    w = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=object())
    try:
        monkeypatch.setattr(w, "_batch_connection_summary", lambda: (True, False, "ollama", "Offline", True))
        monkeypatch.setattr(w, "_build_batch_adapter", lambda: (api.ApiCoach(cfg, ""), cfg))
        monkeypatch.setattr(w, "_build_batch_runtime_preparer", lambda _: None)
        w.style_memory_enabled.setChecked(True)
        for ev in (-0.1, -0.2):
            w.style_memory.record_applied_edit(EditValues(), EditValues(exposure_ev=ev), scene_tag="high_key")
        w.style_memory_enabled.setChecked(change != "enable")
        w.open_batch_retouch()
        dlg = w._batch_dialog
        dlg.set_items([BatchItemInput(raw, "raw", raw.name)], source_folder=tmp_path)

        # The editor remains usable while the batch dialog is open.
        if change == "clear":
            w.clear_style_memory_button.click()
        else:
            w.style_memory_enabled.setChecked(change == "enable")
        expected = w.style_memory.scene_snapshot() if w.style_memory.enabled else None
        pending = []
        monkeypatch.setattr(dlg._pool, "start", pending.append)
        assert dlg.start_batch(skip_confirm=True)
        worker, = pending
        dlg._finish_batch()
        w.clear_style_memory_button.click()
        assert worker.runner.scene_style_snapshot == expected
        if change != "enable":
            assert not worker.runner.style_memory_snippet
            assert not worker.runner.style_profile or not worker.runner.style_profile["sample_count"]
    finally:
        w._close_approved = True
        w.close()
        w.deleteLater()


def test_pass7_batch_resolves_scene_specific_style_per_photo(tmp_path: Path, monkeypatch):
    import photocoach.imaging as img_mod
    from photocoach.agent_memory import StyleMemoryStore
    from photocoach.state import EditValues

    hk_raw = tmp_path / "bright.ARW"
    ll_raw = tmp_path / "dark.NEF"
    hk_raw.write_bytes(b"fake-hk-raw")
    ll_raw.write_bytes(b"fake-ll-raw")

    def decode_by_name(path: Path, options: RawOptions = RawOptions(), *, half_size: bool = True, cancel=None) -> DecodedPhoto:
        src = Path(path).resolve()
        digest = sha256_file(src)
        h, w = (64, 96) if half_size else (128, 192)
        level = 0.65 if "bright" in src.name else 0.04
        linear = np.full((h, w, 3), level, dtype=np.float32)
        linear.setflags(write=False)
        meta = {
            "photo_id": digest,
            "sha256": digest,
            "visible_size": [192, 128],
            "output_size": [w, h],
            "orientation_flip": 0,
            "half_size": bool(half_size),
        }
        return DecodedPhoto(linear, meta, options, bool(half_size), src)

    for module in (br, img_mod, desktop):
        monkeypatch.setattr(module, "decode_raw", decode_by_name)

    # Learn a tight high_key envelope only (never low_light)
    style = StyleMemoryStore(tmp_path / "style.json")
    style.set_enabled(True)
    for ev_v in (-0.10, -0.08, -0.12):
        style.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, contrast=0.08), scene_tag="high_key")
    snap = style.scene_snapshot()

    # 1. Single-turn verified mode enforces per-photo scene drift guard without cross-scene pollution
    single_adapter = api.ApiCoach(
        api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"),
        "",
        transport=lambda _c, _k, _b, _x: (200, _final_response("ollama", _final_doc(
            decision="recommend",
            actions=[{"operation": "set", "parameter": "exposure_ev", "value": 0.90}],
        ))),
        supports_tools=False,
    )
    out_dir = tmp_path / "Out"
    cfg = BatchConfig(
        output_dir=out_dir,
        export_format="jpeg",
        export_options=ExportOptions(jpeg_quality=90),
        collision_policy="skip",
        cloud_max_calls=10,
        per_photo_timeout_seconds=60.0,
    )
    budget = build_batch_session_budget(cfg, single_adapter.config)
    res_hk = process_single_batch_item(
        BatchItemInput(hk_raw, "raw", hk_raw.name),
        cfg, single_adapter, budget,
        scene_style_snapshot=snap,
        decode_raw_fn=decode_by_name,
    )
    res_ll = process_single_batch_item(
        BatchItemInput(ll_raw, "raw", ll_raw.name),
        cfg, single_adapter, budget,
        scene_style_snapshot=snap,
        decode_raw_fn=decode_by_name,
    )
    assert res_hk.status == "needs_review" and "Style drift guard" in res_hk.error
    assert res_ll.status == "retouched"

    # 2. Multi-turn AgentRuntime forwards scene-specific user_style_preferences independently per photo
    seen_prompts: list[str] = []
    calls = {"n": 0}

    def multi_transport(_cfg, _key, payload_bytes: bytes, _cancel):
        seen_prompts.append(payload_bytes.decode("utf-8"))
        calls["n"] += 1
        step = calls["n"] % 2
        if step == 1:
            return 200, _tool_response("gemini", "propose_and_preview_trial", {
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": -0.10}],
                "workflow": _workflow("recommend"),
            })
        return 200, _final_response("gemini", _final_doc(
            decision="recommend",
            actions=[{"operation": "set", "parameter": "exposure_ev", "value": -0.10}],
        ))

    multi_adapter = api.ApiCoach(
        api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-2.5-flash", "gemini"),
        "dummy-key",
        transport=multi_transport,
        supports_tools=True,
    )
    out_dir2 = tmp_path / "Out2"
    cfg2 = BatchConfig(
        output_dir=out_dir2,
        export_format="jpeg",
        export_options=ExportOptions(jpeg_quality=90),
        collision_policy="skip",
        cloud_max_calls=10,
        per_photo_timeout_seconds=60.0,
    )
    multi_budget = build_batch_session_budget(cfg2, multi_adapter.config)
    runner = BatchRetouchRunner(
        [BatchItemInput(hk_raw, "raw", hk_raw.name), BatchItemInput(ll_raw, "raw", ll_raw.name)],
        cfg2, multi_adapter,
        scene_style_snapshot=snap,
        batch_budget=multi_budget,
    )
    summary = runner.run(decode_raw_fn=decode_by_name)
    assert len(summary.results) == 2
    assert "Scene (high key):" in seen_prompts[0]
    assert "Scene (high key):" not in seen_prompts[2]


def test_batch_multi_turn_warning_gate_holds_final_warnings_only(tmp_path: Path, monkeypatch):
    """Multi-turn Batch Auto-Retouch holds unresolved final warnings (0 files) without breaking repairs, backtracks, or missing/capped evidence."""
    from dataclasses import replace as _replace
    from types import SimpleNamespace
    import photocoach.agent_runtime as ar_mod
    import photocoach.imaging as img_mod
    from photocoach.coach_scoring import AgentReport, TrialScore

    def _clip_prone_decode(path: Path, options: RawOptions = RawOptions(), *, half_size: bool = True, cancel=None) -> DecodedPhoto:
        src = Path(path).resolve()
        digest = sha256_file(src)
        h, w = (64, 96) if half_size else (128, 192)
        linear = np.full((h, w, 3), 0.14, dtype=np.float32)
        linear[:24, :] = 0.72  # pushes >1% pixels to 255 under strong positive EV
        linear.setflags(write=False)
        meta = {
            "photo_id": digest,
            "sha256": digest,
            "visible_size": [192, 128],
            "output_size": [w, h],
            "orientation_flip": 0,
            "half_size": bool(half_size),
        }
        return DecodedPhoto(linear, meta, options, bool(half_size), src)

    monkeypatch.setattr(br, "decode_raw", _clip_prone_decode)
    monkeypatch.setattr(img_mod, "decode_raw", _clip_prone_decode)
    monkeypatch.setattr(desktop, "decode_raw", _clip_prone_decode)

    def _count_files(out_dir: Path) -> tuple[int, int]:
        if not out_dir.exists():
            return 0, 0
        imgs = [p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".tif", ".tiff")]
        projs = [p for p in out_dir.rglob("*.photocoach") if p.is_file()]
        return len(imgs), len(projs)

    clip_acts = [{"operation": "set", "parameter": "exposure_ev", "value": 1.60}]
    clean_acts = [{"operation": "set", "parameter": "exposure_ev", "value": 0.15}]
    vis_wf = {
        "version": 1,
        "decision": "recommend",
        "objective": "Gentle balanced retouch",
        "findings": [{
            "region": "whole",
            "category": "technical",
            "observation": "Image can be refined gently.",
            "interpretation": "Small lift maintains highlight detail.",
            "confidence": "medium",
        }],
        "checks": [{
            "region": "whole",
            "metric": "visual",
            "direction": "visual",
            "expectation": "Confirm balanced highlights visually.",
        }],
        "uncertainty": "Subjective brightness preference.",
    }

    def _doc(acts: list[dict], wf: dict) -> dict:
        return {
            "answer": "Prepared edit.",
            "main_change": "Adjusted exposure.",
            "reason": "Tonal refinement.",
            "next_step_or_stop": "Review result.",
            "observe_and_stop_when": "Stop on clipping.",
            "observed": "Measured preview tones.",
            "inferred": "Adjustment matches goal.",
            "preference": "Natural balance.",
            "actions": acts,
            "workflow": wf,
        }

    def _run_script(name: str, responses: list[bytes], *, max_turns: int = 4):
        raw = tmp_path / f"{name}.ARW"
        raw.write_bytes(f"batch-warn-gate-{name}".encode("utf-8"))
        out = tmp_path / f"out_{name}"
        idx = {"i": 0}

        def _transport(_c, _k, _pb, _cancel):
            cur = min(idx["i"], len(responses) - 1)
            idx["i"] += 1
            return 200, responses[cur]

        adapter = api.ApiCoach(api.ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"), "", transport=_transport)
        cfg = BatchConfig(
            output_dir=out,
            export_format="jpeg",
            export_options=ExportOptions(jpeg_quality=85),
            save_export=True,
            save_project=True,
            turn_policy="custom",
            custom_max_turns=max_turns,
        )
        res = process_single_batch_item(
            BatchItemInput(raw, "raw", raw.name), cfg, adapter, SessionBudget(call_limit=None),
            decode_raw_fn=_clip_prone_decode,
        )
        return res, out

    def _trial(acts: list[dict]) -> bytes:
        return _tool_response("ollama", "propose_and_preview_trial", {"actions": acts, "workflow": vis_wf})

    def _final(acts: list[dict], wf: dict | None = None) -> bytes:
        return _final_response("ollama", _doc(acts, wf or vis_wf))

    # 1. Warning-only multi-turn trial -> needs_review, 0 exported images, 0 .photocoach files
    res1, out1 = _run_script("warn_only", [_trial(clip_acts), _final(clip_acts)], max_turns=3)
    assert res1.status == "needs_review" and _count_files(out1) == (0, 0)
    assert "display ceiling" in res1.error.lower() or "clipped" in res1.error.lower()
    assert res1.score is not None and res1.score < 80.0
    assert any("display ceiling" in line.lower() or "clipped" in line.lower() for line in res1.evidence_breakdown.get("unverified", ()))

    # 2. Warned trial -> CLEAN repair -> retouched with serialized exposure_ev == 0.15
    res2, out2 = _run_script("warn_then_clean", [_trial(clip_acts), _trial(clean_acts), _final(clean_acts)])
    assert res2.status == "retouched" and _count_files(out2) == (1, 1)
    assert read_project(res2.project_path).current.values.exposure_ev == pytest.approx(0.15)

    # 3. Clean trial -> warned trial -> auto-backtracks to clean Trial #1 (exports exposure_ev == 0.15, NOT 1.60!)
    res3, out3 = _run_script("clean_then_warn_backtrack", [_trial(clean_acts), _trial(clip_acts), _final(clip_acts)])
    assert res3.status == "retouched" and _count_files(out3) == (1, 1)
    assert res3.score == res2.score
    assert read_project(res3.project_path).current.values.exposure_ev == pytest.approx(0.15)

    # 4. Clean visual-only single trial (informational notice only, no warnings) -> retouched
    res4, out4 = _run_script("clean_visual", [_trial(clean_acts), _final(clean_acts)], max_turns=3)
    assert res4.status == "retouched" and _count_files(out4) == (1, 1)
    assert read_project(res4.project_path).current.values.exposure_ev == pytest.approx(0.15)

    # 5. Clean decision='stop' remains unchanged_verified with saved pair
    res_stop, out_stop = _run_script("clean_stop", [_final([], {**vis_wf, "decision": "stop"})], max_turns=3)
    assert res_stop.status == "unchanged_verified" and _count_files(out_stop) == (1, 1)

    # 6. Defense-in-depth: warnings_count=1 with empty warnings tuple -> needs_review, 0 files
    orig_run = ar_mod.AgentRuntime.run

    def _patch_run(fn):
        def _wrapped(self, *args, **kwargs):
            return fn(orig_run(self, *args, **kwargs))
        monkeypatch.setattr(ar_mod.AgentRuntime, "run", _wrapped)

    def _count_only(r):
        rep = r.feedback.agent_report
        assert rep is not None
        sc = TrialScore(
            total=70.0, checks_score=80.0, clipping_penalty=10.0, halo_penalty=0.0,
            goal_alignment=0.0, passed_checks=1, total_checks=1,
            warnings_count=1, failed_checks_count=0, summary="score 70.0/100",
        )
        patched_rep = AgentReport(
            status=rep.status, can_apply=True, checks=rep.checks, notices=rep.notices,
            trace=rep.trace, current_preview=rep.current_preview, trial_preview=rep.trial_preview,
            score=sc, warnings=(),
        )
        return _replace(r, feedback=_replace(r.feedback, agent_report=patched_rep))

    _patch_run(_count_only)
    res5, out5 = _run_script("count_only_warn", [_trial(clean_acts), _final(clean_acts)], max_turns=3)
    assert res5.status == "needs_review" and _count_files(out5) == (0, 0)
    assert res5.score == 70.0 and "warning" in res5.error.lower()

    # 7. Warning-only final report with evidence_breakdown=None -> usable needs_review, no exception, 0 files
    _patch_run(lambda r: _replace(r, feedback=_replace(r.feedback, evidence_breakdown=None)))
    res6, out6 = _run_script("warn_none_evidence", [_trial(clip_acts), _final(clip_acts)], max_turns=3)
    assert res6.status == "needs_review" and _count_files(out6) == (0, 0)
    assert "display ceiling" in res6.error.lower() or "clipped" in res6.error.lower()
    assert res6.evidence_breakdown is not None
    assert len(res6.evidence_breakdown["unverified"]) == 1
    assert res6.evidence_breakdown["verified"] == () and res6.evidence_breakdown["inferred"] == ()

    # 8. Warning-only final report with 16 prior unverified entries -> stays <=16, prioritizes warning without dupes
    prior_16 = tuple(f"prior note {i}" for i in range(16))

    def _cap_16(r):
        return _replace(r, feedback=_replace(r.feedback, evidence_breakdown={
            "verified": ("keep verified",),
            "inferred": ("keep inferred",),
            "unverified": prior_16,
        }))

    _patch_run(_cap_16)
    res7, out7 = _run_script("warn_capped_evidence", [_trial(clip_acts), _final(clip_acts)], max_turns=3)
    assert res7.status == "needs_review" and _count_files(out7) == (0, 0)
    eb7 = res7.evidence_breakdown
    assert eb7 is not None
    assert eb7["verified"] == ("keep verified",) and eb7["inferred"] == ("keep inferred",)
    assert len(eb7["unverified"]) == 16
    assert eb7["unverified"][0] == res7.error
    assert eb7["unverified"].count(res7.error) == 1
    assert "prior note 15" not in eb7["unverified"]


def test_batch_holds_conflicted_foreground_report_single_and_multi_turn(tmp_path, monkeypatch):
    """Verify both single-turn and multi-turn batch paths route an injected conflicted AgentReport to needs_review with zero outputs."""
    from dataclasses import replace as _replace
    from types import SimpleNamespace
    from photocoach import batch_retouch as br
    from photocoach.agent_runtime import AgentRunResult
    from photocoach.coach import CoachFeedback, build_request
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import (
        AgentPlan,
        Finding,
        VerificationCheck,
        evaluate_trial_candidate,
    )
    from photocoach.state import StateStore

    src = tmp_path / "batch-fg.ARW"
    src.write_bytes(b"synthetic batch raw")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    base_px = np.full((60, 60, 3), 220, dtype=np.uint8)
    base_px[15:35, 15:45, :] = 40
    after_px = base_px.copy()
    after_px[35:45, 15:45, :] = 250
    after_px[15:35, 15:45, :] = 35

    digest = sha256_file(src)
    state = StateStore().activate(src, digest, base_rendering="natural_v1")
    roi = (0.25, 0.25, 0.75, 0.75)
    req = build_request(state, state, [], base_px, base_px, question="Lift subject", source_size=(60, 60), roi=roi)
    plan = AgentPlan(
        "recommend", "Lift center.",
        (Finding("center", "Dark foreground.", "Adjust.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "increase", "Lift center."),),
        "Injected conflict test.",
    )
    actions = resolve_actions([{"operation": "add", "parameter": "exposure_ev", "value": 0.2}], state.values, (60, 60))
    conflict_rep, _ = evaluate_trial_candidate(req, plan, actions, lambda v: base_px if v == state.values else after_px)
    assert not conflict_rep.can_apply and conflict_rep.foreground_conflict is not None

    fb = CoachFeedback(
        photo_id=state.photo_id,
        session_id=state.session_id,
        state_version=state.revision,
        main_change="exposure +0.20",
        reason="test",
        next_step_or_stop="review",
        observe_and_stop_when="check subject",
        evidence=("Observed: dark foreground.",),
        source="offline",
        answer="Trial rendered.",
        question=req.question,
        actions=actions,
        agent_plan=plan,
        agent_report=conflict_rep,
    )

    import photocoach.imaging as img_mod
    monkeypatch.setattr(br, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(img_mod, "decode_raw", _fake_decode_raw)
    monkeypatch.setattr(desktop, "decode_raw", _fake_decode_raw)

    # 1. Multi-turn batch with injected genuine conflicted report -> needs_review, 0 exported files.
    class _MultiCoach:
        config = SimpleNamespace(protocol="gemini", model="offline-mock", timeout_seconds=30.0)
        supports_tools = True

    def _fake_rt_run(self, request, **kwargs):
        return AgentRunResult(
            feedback=_replace(
                fb,
                photo_id=request.photo_id,
                session_id=request.session_id,
                state_version=request.state_version,
                question=request.question,
            ),
            spans=(),
            checkpoints=(),
            total_input_tokens=10,
            total_output_tokens=10,
            turns_used=2,
            tool_calls_used=1,
            trial_renders_used=1,
            trial_ledger=(),
        )

    monkeypatch.setattr(br.AgentRuntime, "run", _fake_rt_run)
    cfg_mt = br.BatchConfig(output_dir=out_dir / "mt", collision_policy="skip")
    cfg_mt.output_dir.mkdir()
    res_mt = br.process_single_batch_item(
        br.BatchItemInput(src, "raw", src.name), cfg_mt, _MultiCoach(), br.SessionBudget(call_limit=4),
        decode_raw_fn=_fake_decode_raw,
    )
    assert res_mt.status == "needs_review", f"status={res_mt.status!r} error={res_mt.error!r}"
    assert not list(cfg_mt.output_dir.glob("*"))

    # 2. Single-turn batch (supports_tools=False) with injected conflicted report -> needs_review, 0 files.
    class _SingleCoach:
        config = SimpleNamespace(protocol="ollama", model="offline-single", timeout_seconds=30.0)
        supports_tools = False
        def analyze(self, request, cancel_event=None, include_before=True, progress=None, **kwargs):
            return SimpleNamespace(
                feedback=_replace(
                    fb,
                    photo_id=request.photo_id,
                    session_id=request.session_id,
                    state_version=request.state_version,
                    question=request.question,
                ),
                input_tokens=10, output_tokens=10,
            )

    monkeypatch.setattr(br, "_resolve_effective_supports_tools", lambda adapter, *a, **kw: False)
    monkeypatch.setattr(br, "evaluate_trial_candidate", lambda *a, **kw: (conflict_rep, {"warnings": [], "failed_checks": ["selected_region_foreground_direction"]}))
    cfg_st = br.BatchConfig(output_dir=out_dir / "st", collision_policy="skip")
    cfg_st.output_dir.mkdir()
    res_st = br.process_single_batch_item(
        br.BatchItemInput(src, "raw", src.name), cfg_st, _SingleCoach(), br.SessionBudget(call_limit=4),
        decode_raw_fn=_fake_decode_raw,
    )
    assert res_st.status == "needs_review", f"status={res_st.status!r} error={res_st.error!r}"
    assert not list(cfg_st.output_dir.glob("*"))
