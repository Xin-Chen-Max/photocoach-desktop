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


