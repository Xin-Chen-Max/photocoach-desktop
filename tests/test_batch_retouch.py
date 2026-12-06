"""Tests for Phase 3 Batch Auto-Retouch + Dual Atomic Save engine, dialog UI, and Phase 2 budget/prefs."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import threading
import numpy as np
import pytest

from PySide6.QtCore import Qt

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
)
from photocoach.batch_ui import BatchRetouchDialog
from photocoach.budget import SessionBudget
from photocoach.i18n import set_global_language
from photocoach.imaging import DecodedPhoto, ExportOptions, RawOptions
from photocoach.presets import builtin_presets
from photocoach.project import read_project, snapshot_project, write_project
from photocoach.safe_io import sha256_file
from photocoach.settings import DEFAULT_AGENT_PREFERENCES, SettingsStore
from photocoach.state import StateStore


def _tool_response(protocol: str, name: str, args: dict, call_id: str = "call_1") -> bytes:
    if protocol == "ollama":
        return json.dumps({
            "message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},
            "done": True, "done_reason": "stop", "prompt_eval_count": 50, "eval_count": 20,
        }).encode("utf-8")
    return json.dumps({
        "candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]}}],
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
    # Photo 3 (calls 4-6): stubborn unverified final recommend (no trial) -> flagged needs_review, NOT exported!
    # Photo 5 (calls 7-8): trial render -> verified final recommend on top of contrast=0.15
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
        if call_idx in (4, 5, 6):
            # Repeatedly tries to finalize edit without calling propose_and_preview_trial
            return 200, _final_response("ollama", _final_doc(
                decision="recommend",
                actions=[{"operation": "add", "parameter": "exposure_ev", "value": 0.6}],
            ))
        if call_idx == 7:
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
    assert r3.export_path is None and r3.project_path is None
    assert not (out_dir / "03_unverified.jpg").exists()
    assert not (out_dir / "03_unverified.photocoach").exists()

    # Photo 5 (.photocoach) preserved existing contrast=0.15 and added exposure_ev=0.30!
    assert r5.status == "retouched"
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


def test_batch_retouch_dialog_bilingual_controls_and_review_signal(tmp_path: Path, qt_application_session):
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

        # Switch to Custom override -> reveals Advanced box; Restore Auto resets cleanly.
        dlg.turn_policy_combo.setCurrentIndex(dlg.turn_policy_combo.findData("custom"))
        app.processEvents()
        assert dlg.advanced_turn_box.isVisibleTo(dlg)
        assert dlg.max_turns_spin.isEnabled()
        dlg.restore_auto_button.click()
        app.processEvents()
        assert dlg.turn_policy_combo.currentData() == "auto"
        assert not dlg.max_turns_spin.isEnabled()

        # Double-clicking a completed row opens its saved .photocoach project for review.
        dlg._active_row_indices = [0]
        dlg._on_item_finished(0, br.BatchItemResult(f1, "raw", "retouched", project_path=out_proj, turns_used=3, score=91.5))
        dlg._on_row_double_clicked(0, 0)
        assert opened_targets == [out_proj]

        # Live bilingual switch EN <-> ZH
        dlg.set_language("zh")
        app.processEvents()
        assert "批量自动修图" in dlg.windowTitle()
        assert dlg.start_button.text() == "开始批量修图"

        # style_profile setter updates dialog memory for subsequent runs
        dlg.set_style_memory("Prefers subtle contrast.", {"sample_count": 3, "preferred_base_rendering": {}, "axes": {}})
        assert dlg._style_profile is not None and dlg._style_profile["sample_count"] == 3
    finally:
        set_global_language("en")
        dlg.close()
        dlg.deleteLater()
        app.processEvents()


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

