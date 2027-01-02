"""Build offline from clean inputs and exercise the extracted wheel, outside checkout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    source = output/"source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(root/name, source/name)
    shutil.copytree(root/"src"/"photocoach", source/"src"/"photocoach",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "PhotoCoach-source.png", "recent_projects.json"))
    wheels = output/"wheels"
    temporary = output/"temp"
    temporary.mkdir()
    build_environment = dict(os.environ, TEMP=str(temporary), TMP=str(temporary), TMPDIR=str(temporary))
    proc = subprocess.run([sys.executable, "-m", "pip", "wheel", str(source), "--no-index",
                    "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels)],
                    check=False, capture_output=True, text=True, env=build_environment)
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout, file=sys.stderr)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"pip wheel failed ({proc.returncode}): {(proc.stderr or proc.stdout or '').strip()}")
    wheel, = wheels.glob("*.whl")
    isolated = output/"isolated"
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        # Match pyproject's existing explicit asset contract.
        import tomllib
        config = tomllib.loads((root/"pyproject.toml").read_text(encoding="utf-8"))
        expected = {f"photocoach/{name}" for name in config["tool"]["setuptools"]["package-data"]["photocoach"]}
        actual = {n for n in names if n.startswith("photocoach/assets/") and not n.endswith("/")}
        assert actual == expected, actual ^ expected
        assert archive.read("photocoach/assets/denali.jpg") == (root / "src/photocoach/assets/denali.jpg").read_bytes()
        assert archive.read("photocoach/imaging.py") == (root / "src/photocoach/imaging.py").read_bytes()
        assert archive.read("photocoach/app.py") == (root / "src/photocoach/app.py").read_bytes()
        assert archive.read("photocoach/batch_ui.py") == (root / "src/photocoach/batch_ui.py").read_bytes()
        assert archive.read("photocoach/batch_retouch.py") == (root / "src/photocoach/batch_retouch.py").read_bytes()
        assert not any(n.lower().endswith(("source.png", "recent_projects.json", ".arw", ".nef", ".photocoach"))
                       for n in names)
        expected_modules = {p.relative_to(root/"src").as_posix() for p in (root/"src/photocoach").rglob("*.py")}
        assert expected_modules == {n for n in names if n.startswith("photocoach/") and n.endswith(".py")}
        archive.extractall(isolated)
    code = r'''
import sys,json
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, sys.argv[1])
import photocoach
from importlib.metadata import distributions
dist = next(d for d in distributions(path=[sys.argv[1]]) if d.metadata["Name"].lower() == "photocoach")
entry = {e.name: e for e in dist.entry_points if e.group == "console_scripts"}
for name in ("photocoach", "photocoach-verify", "photocoach-mcp", "photocoach-eval"):
    assert callable(entry[name].load())
from photocoach.app import MainWindow, PreviewEngine, configure_appearance
from photocoach.curve import CURVE_FINE_STEP, CURVE_NUDGE_STEP
from photocoach.workspace_ui import ExportDialog
from photocoach.home_ui import HomePage
from photocoach.ui_icons import ASSETS, icon
from photocoach.composition_ui import CompositionDialog, CROP_NUDGE_STEP
from photocoach.color_grading import ColorWheel, ColorGrading, apply_color_grading
from photocoach.spots import SpotRemoval, MAX_SPOTS, apply_spots
from photocoach.lens import LensCorrections, apply_chromatic_aberration, apply_vignetting, map_to_source
from photocoach.detail import CAMERA_RAW_DETAIL, DETAIL_HALO_PX, DetailControls, _detail_patch, apply_detail
from photocoach.gradients import MASK_EDGE_HALO_PX, RadialGradient, RenderGeometry, OverlaySpec, clipping_overlay_rgba, local_mask_fields, overlay_pixels
from photocoach.histogram import channel_clipping_stats, highlight_indicator_color, histogram_from_pixels, shadow_indicator_color
from photocoach.white_balance import _bayer_sample_grid
from photocoach.preview import DetailRequest, render_region, DISPLAY_CACHE_BYTES
from photocoach.preview_view import MAX_COMBINED_DISPLAY_BYTES
from photocoach.detail_cache import DetailGeometryCache
from photocoach.imaging import (
    CameraPreviewResult, DecodedCache, ExportOptions, align_preview_to_composition,
    export_target_size, extract_camera_preview, prepare_export_pixels, quantize_srgb,
)
from photocoach.batch_retouch import (
    BatchConfig, BatchItemInput, BatchRetouchRunner, BatchRunSummary,
    build_batch_session_budget, discover_batch_inputs, resolve_batch_output_paths,
    sanitize_batch_text, summarize_batch_run,
)
from photocoach.batch_ui import BatchRetouchDialog, compute_batch_outcome_counts, format_batch_gate_disclosure
from photocoach.scratch import Scratch, _MAX_FREE_BUFFERS, _MAX_FREE_BYTES
from photocoach.composition import Composition, output_size, sample_composition
from photocoach.state import EditValues as _SmokeEV
from photocoach.snapshots import EditSnapshot, MAX_SNAPSHOTS
from photocoach.presets import (
    BUILTIN_STARTER_PRESETS,
    EditPreset,
    MAX_PRESETS,
    PresetStore,
    apply_preset_values,
    builtin_presets,
    create_preset,
    export_preset_bundle,
    merge_imported_presets,
    read_preset_bundle,
)
from photocoach.presets_ui import PresetsPanel
from photocoach.project import SCHEMA_VERSION, capture_project, read_project, write_project
from photocoach.safe_io import sha256_file
from photocoach.state import EDIT_PIPELINE_VERSION, EditValues, StateStore
from photocoach.settings import DEFAULT_PANEL_STATES, SettingsStore
from photocoach.coach_ui import budget_text, format_model_check_result, format_ui_error
from photocoach.coach import CoachFeedback, build_request
from photocoach.coach_actions import (
    CoachActionItem,
    apply_action_subset,
    compose_action_subset,
    extract_action_items,
    group_action_items,
    resolve_actions,
)
from photocoach.coach_agent import (
    MAX_TRIAL_CANDIDATES,
    PLAN_SCHEMA,
    AgentReport,
    TrialCandidate,
    TrialLedger,
    TrialScore,
    compare_trial_candidates,
    evaluate_trial_candidate,
    measure_preview,
    parse_plan,
    score_trial_candidate,
)
from photocoach.agent_eval import EVAL_SCENARIOS
from photocoach.agent_runtime import (
    AUTO_CLOUD_MAX_TURNS, AUTO_LOCAL_MAX_TURNS, AgentRuntime, RunBudget,
    auto_turn_limit_for_protocol, resolve_run_budget,
)
from photocoach.agent_tools import build_default_tool_registry, build_inventory_snapshot
from photocoach.agent_memory import (
    PLAYBOOK_CARDS,
    PlaybookRAG,
    SessionWorkingMemory,
    compact_conversation,
    compact_conversation_with_stats,
    measure_conversation_budget,
)
from photocoach.api_coach import _extract_json_text
from photocoach.mcp_server import PhotoCoachMCPServer
from photocoach.telemetry import (
    TraceStore,
    format_run_diagnostics_html,
    format_run_diagnostics_text,
    sanitize_trace_value,
    summarize_trace_diagnostics,
)
from photocoach.coach_view import related_control
assert len(build_default_tool_registry().specs()) >= 9
assert len(EVAL_SCENARIOS) == 101
from photocoach.agent_memory import (
    _creative_override_axes,
    estimate_prompt_context_budget,
    evaluate_trial_trajectory_guard,
    summarize_edit_trajectory,
)
from photocoach.ollama_client import estimate_ollama_context_budget
_traj = summarize_edit_trajectory([_SmokeEV(), _SmokeEV(exposure_ev=0.6), _SmokeEV(exposure_ev=1.1), _SmokeEV(exposure_ev=1.45)])
assert "exposure_ev" in _traj["overcooking_risks"]
assert evaluate_trial_trajectory_guard(_traj, _SmokeEV(exposure_ev=1.45), _SmokeEV(exposure_ev=1.95))["within_guard"] is False
assert evaluate_trial_trajectory_guard(_traj, _SmokeEV(exposure_ev=1.45), _SmokeEV(exposure_ev=1.30))["within_guard"] is True
_pull_traj = summarize_edit_trajectory([_SmokeEV(), _SmokeEV(exposure_ev=1.60), _SmokeEV(exposure_ev=1.25)])
assert "exposure_ev" not in _pull_traj["overcooking_risks"] and _pull_traj["reversing_parameters"] == []
assert _creative_override_axes("", "高反差就不用了，保持自然不要太鲜艳") == set()
_r37_tb = estimate_prompt_context_budget([{"role": "user", "text": "影" * 20}], protocol="ollama")
_r37_ol_b = estimate_ollama_context_budget([{"role": "user", "content": "请检查高光"}], tools=[{"type": "function", "function": {"name": "probe"}}])
assert _r37_tb["text_tokens"] > 0 and _r37_tb["context_limit"] >= 8192
assert _r37_ol_b["selected_num_ctx"] >= 8192 and _r37_ol_b["text_tokens"] > 0 and _r37_ol_b["tool_schema_tokens"] > 0 and _r37_ol_b["headroom_tokens"] > 0
import numpy as _r38_np
from photocoach.coach_agent import (
    histogram_clipping_telemetry as _r38_hist_clip,
    measure_channel_clipping as _r38_chan_clip,
)
_r38_sunset = _r38_np.full((8, 8, 3), [255, 165, 112], dtype=_r38_np.uint8)
_r38_cc = _r38_chan_clip(_r38_sunset)
_r38_ht = _r38_hist_clip(_r38_sunset)
assert _r38_cc["highlight_clip_kind"] == "single_channel" and _r38_cc["all_channels_ceiling_fraction"] == 0.0
assert _r38_ht["white_percent"] == 100.0 and _r38_ht["all_white_percent"] == 0.0
assert _r38_ht["surviving_texture_channels"] == ["g", "b"]
from photocoach.coach_agent import (
    analyze_rgb_curve as _r39_curve_analyze,
    has_faded_matte_goal as _r39_matte_goal,
)
from photocoach.agent_tools import analyze_curve_diagnostics as _r39_curve_diag
assert _r39_matte_goal(goal="vintage film fade") and not _r39_matte_goal(goal="crisp contrast rather than faded blacks")
assert _r39_curve_analyze(((0.0, 0.14), (0.5, 0.52), (1.0, 1.0)), goal="crisp punch")["status"] == "washed_black"
assert _r39_curve_analyze(((0.0, 0.11), (0.25, 0.26), (0.75, 0.76), (1.0, 0.96)), goal="vintage film fade")["status"] == "matte_film_intent"
assert _r39_curve_analyze(((0.0, 0.0), (0.35, 0.55), (0.65, 0.45), (1.0, 1.0)))["status"] == "non_monotonic"
assert _r39_curve_diag(((0.0, 0.14), (0.5, 0.52), (1.0, 1.0)), baseline_points=((0.0, 0.0), (1.0, 1.0)))["before_delta"]["status_changed"] is True
from photocoach.coach_agent import (
    has_moody_shadow_goal as _r43_moody_goal,
    measure_shadow_crush as _r43_shadow_measure,
    shadow_crush_telemetry as _r43_shadow_telemetry,
)
_r43_px = _r38_np.array([[[0, 20, 64], [3, 4, 2], [0, 0, 0], [48, 20, 0]]], dtype=_r38_np.uint8)
assert _r43_shadow_measure(_r38_np.array([[[0, 20, 64]]], dtype=_r38_np.uint8))["shadow_crush_kind"] == "single_channel_shadow"
assert _r43_shadow_measure(_r38_np.array([[[0, 20, 64]]], dtype=_r38_np.uint8))["shadow_chromatic_tone"] == "cool_blue_hour"
assert _r43_shadow_measure(_r38_np.array([[[3, 4, 2]]], dtype=_r38_np.uint8))["shadow_crush_kind"] == "near_black_crush"
assert _r43_shadow_telemetry(_r43_px)["black_percent"] == 25.0
assert _r43_moody_goal("blue-hour moody shadows") is True
assert _r43_moody_goal("Don't lift the shadows, keep moody blue-hour depth") is True
assert _r43_moody_goal("moody shadows but preserve shadow detail") is False
assert _r43_moody_goal("Moody blue-hour shadows without blocked blacks") is False
from photocoach.coach_agent import (
    measure_color_balance_shift as _r44_cb,
    has_creative_color_grade_goal as _r44_creative,
    has_skin_tone_protect_goal as _r44_skin,
    has_neutral_balance_protect_goal as _r44_neutral,
)
assert _r44_creative("Cinematic teal and orange") is True and _r44_creative("Neutralize warm sunset cast") is False
assert _r44_skin("keep skin natural, warm highlights") is True and _r44_neutral("I don't want a green cast") is True
_r44_ng_px = _r38_np.full((16, 16, 3), 120, dtype=_r38_np.uint8)
assert _r44_cb(_r44_ng_px)["color_balance_kind"] == "neutral"
_r44_sk_b = _r38_np.full((16, 16, 3), (218, 164, 135), dtype=_r38_np.uint8)
_r44_sk_a = _r38_np.full((16, 16, 3), (186, 182, 136), dtype=_r38_np.uint8)
assert "skin_tone_shift" in _r44_cb(_r44_sk_a, before_pixels=_r44_sk_b, goal="keep skin tones natural")["issues"]
from photocoach.coach_agent import (
    MASK_STACK_ISSUE_KINDS as _R46_ISSUE_KINDS,
    MASK_STACK_KINDS as _R46_STACK_KINDS,
    measure_local_mask_stack as _r46_mask_stack,
)
from photocoach.gradients import RadialGradient as _R46Radial
_r46_px = _r38_np.full((48, 64, 3), 120, dtype=_r38_np.uint8)
assert _r46_mask_stack(_r46_px, (), roi=(0.25, 0.25, 0.75, 0.75))["mask_stack_kind"] == "none"
_r46_m1 = _R46Radial(id="w1", name="W1", start=(0.22, 0.18), end=(0.78, 0.82), exposure_ev=0.95, feather=0.75)
_r46_m2 = _R46Radial(id="w2", name="W2", start=(0.24, 0.20), end=(0.76, 0.80), exposure_ev=0.90, feather=0.75)
assert "stack_overfill" in _r46_mask_stack(_r46_px, (_r46_m1, _r46_m2), before_pixels=_r46_px)["issues"]
assert {"trajectory_style_guard", "context_budget", "channel_clipping_grounding", "curve_tonal_grounding", "shadow_crush_grounding", "color_balance_grounding", "local_mask_stack_grounding", "multi_action_convergence", "batch_retouch_gate"} <= {s.category for s in EVAL_SCENARIOS}
assert {"follow_up", "anti_halo", "full_retouch", "lateral_ca", "tool_validation", "advisory_restraint", "mcp_session", "preset_guidance", "trial_ledger", "roi_pointing", "vlm_fault_recovery", "inventory_introspection", "candidate_steering"} <= {s.category for s in EVAL_SCENARIOS}
from photocoach.coach import validate_candidate_refinement_context as _r35_val_ref
from photocoach.coach_actions import (
    CANDIDATE_STEER_ORDER as _R35_STEERS,
    build_candidate_refinement_context as _r35_build_ref,
    build_candidate_steering_question as _r35_build_q,
    candidate_style_drift as _r35_drift,
)
assert len(_R35_STEERS) == 5
_r35_base = EditValues(base_rendering="natural_v1")
_r35_anc = EditValues(base_rendering="natural_v1", exposure_ev=0.25, highlights=-0.20, vibrance=0.20)
_r35_ctx = _r35_val_ref(_r35_build_ref("protect_highlights", _r35_base, _r35_anc, trial_index=1, candidate_score=89.0, candidate_can_apply=True))
assert _r35_ctx["steer_id"] == "protect_highlights" and "Refine Trial 1" in _r35_build_q("protect_highlights", trial_index=1, score=89.0, can_apply=True)
assert _r35_drift("protect_highlights", _r35_base, _r35_anc, EditValues(base_rendering="natural_v1", exposure_ev=0.25, highlights=-0.35, vibrance=0.20))["within_scope"] is True
assert _r35_drift("protect_highlights", _r35_base, _r35_anc, EditValues(base_rendering="natural_v1", exposure_ev=0.25, highlights=-0.35, vibrance=0.20, saturation=1.3))["within_scope"] is False
assert MAX_TRIAL_CANDIDATES == 8
_r29_ledger = TrialLedger()
_r29_c1 = TrialCandidate(1, (), parse_plan({"version": 1, "decision": "recommend", "objective": "Lift shadows cleanly", "findings": [{"region": "center", "observation": "dim", "interpretation": "lift", "category": "technical", "confidence": "high"}], "checks": [{"region": "center", "metric": "mean_luminance", "direction": "increase", "expectation": "brighter"}], "uncertainty": "none"}), AgentReport("review", True), {}, score_trial_candidate(AgentReport("review", True), {"whole_luminance_delta": 0.05}), rendered=True)
_r29_c2 = TrialCandidate(2, (), _r29_c1.plan, AgentReport("blocked", False), {}, score_trial_candidate(AgentReport("blocked", False), {"failed_checks": ["target_failed"]}), rendered=True)
_r29_ledger.record(_r29_c1)
_r29_cmp = _r29_ledger.record(_r29_c2)
assert _r29_c1.score.total >= 50.0 and 0.0 <= _r29_c2.score.total <= 45.0
assert _r29_cmp["comparison_label"] == "Trial #2 vs #1" and _r29_cmp["should_backtrack"] is True and _r29_ledger.best().trial_index == 1
assert len(PLAYBOOK_CARDS) >= 30
assert _extract_json_text('  \ufeff<think>a</think><think>b</think>\n```json {"ok":true} ```') == '{"ok":true}'
assert compact_conversation([], max_est_tokens=0) == []
assert measure_conversation_budget([]) == {"est_tokens": 0, "images": 0, "tool_images": 0, "messages": 0}
assert compact_conversation_with_stats([], max_est_tokens=0)[1]["applied"] is False
assert sanitize_trace_value({"api_key": "sk-1234567890", "secret_key": "abc", "note": r"C:\secret\a.ARW"}) == {"note": "[redacted-path]"}
diag_smoke = summarize_trace_diagnostics({"run_id": "smoke", "protocol": "ollama", "model": "qwen3.6:27b", "turns_used": 1, "diagnostics": {"fault_recovery": {"schema_drifts_recovered": 1, "forced_final_reason": "parameter_oscillation"}}})
assert diag_smoke["per_turn_count"] == 0 and diag_smoke["fault_recovery"]["schema_drifts_recovered"] == 1
assert "qwen3.6:27b" in format_run_diagnostics_text([diag_smoke]) and "parameter oscillation" in format_run_diagnostics_text([diag_smoke])
assert "qwen3.6:27b" in format_run_diagnostics_html([diag_smoke])
assert build_inventory_snapshot()["presets"]["builtin_count"] == 5
assert len(PlaybookRAG().search("sharpening", top_k=2)) >= 1
assert any(h["id"] == "pb_color_grading" for h in PlaybookRAG().search("color grading split tone", top_k=3))
assert any(h["id"] == "pb_follow_up_review" for h in PlaybookRAG().search("follow up did it help", top_k=3))
assert any(h["id"] == "pb_spots_cleanup" for h in PlaybookRAG().search("spot heal dust blemish", top_k=3))
assert any(h["id"] == "pb_split_compare" for h in PlaybookRAG().search("split wipe hold backslash compare", top_k=3))
assert any(h["id"] == "pb_export_output" for h in PlaybookRAG().search("export max long edge jpeg quality output sharpening", top_k=3))
assert any(h["id"] == "pb_look_presets" for h in PlaybookRAG().search("warm film starter look preset", top_k=3))
assert related_control("Try Warm Film or Muted Matte in Edit -> Presets.") == "presets"
_mcp_srv = PhotoCoachMCPServer()
assert len(_mcp_srv.tool_manifests()) >= 10
assert _mcp_srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "ping"})["result"] == {}
_mcp_ev = _mcp_srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "inspect_photo_evidence", "arguments": {}}})
assert _mcp_ev["result"]["isError"] is False and "photocoach-session.ARW" not in _mcp_ev["result"]["content"][0]["text"]
assert json.loads(_mcp_ev["result"]["content"][0]["text"])["inventory"]["builtin_presets_count"] == 5
assert _mcp_srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect_presets_and_snapshots", "arguments": {"scope": "all"}}})["result"]["isError"] is False
assert _mcp_srv.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "inspect_photo_evidence", "arguments": {"bad": 1}}})["result"]["isError"] is True
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFontDatabase
assert Path(photocoach.__file__).is_relative_to(Path(sys.argv[1]))
assert photocoach.__version__ == "0.12.10"
app=QApplication([])
QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
configure_appearance(app)
w=MainWindow(settings_store=SettingsStore(Path(sys.argv[2])/"unused-settings.json"))
w.show()
app.processEvents()
assert not w.windowIcon().isNull()
assert w.color_mixer.color.count() == 8
assert set(w.color_grading.zone_buttons) == {"shadows", "midtones", "highlights"}
assert set(w.color_grading.sliders) == {"hue", "saturation", "luminance", "blend", "balance"}
assert not w.color_grading.toggle.isChecked() and w.color_grading.body.isHidden()
assert all(name in w.adjustment_sliders for name in ("whites", "blacks", "vibrance"))
assert [w.base_rendering.itemData(i) for i in range(3)] == ["natural_v1", "neutral_v1", "legacy_v1"]
assert w.pick_wb.text() == "Pick neutral white balance"
assert w.clipping.isCheckable() and not w.clipping.isChecked()
assert w.save_project_button.text() == "Save project"
assert w.export_button.text() == "Export image"
assert w.compare_group_label.text() == "Compare"
assert w.compare.text() == "Before" and w.edited_button.text() == "After"
assert w.split_compare_button.isCheckable() and not w.split_compare_button.isChecked()
assert w.split_compare_button.text() == "Split"
assert not w.split_compare_button.isEnabled()
assert w.hold_before_button.text() == "Hold"
assert not w.hold_before_button.isEnabled()
assert isinstance(w.home, HomePage) and w.home.isVisible() and not w.histogram.isVisible()
assert (ASSETS / "denali.jpg").is_file() and not icon("photo").pixmap(20, 20).isNull()
sample = w.home.sample
assert not sample.before.isNull() and sample.after != sample.before
sample.compare.click()
sample.setValue(31)
assert sample.compare.isChecked() and sample.value() == 31 and w.store.current is None
assert sample.lesson.isVisible() and "midtones" in sample.effect.text()
sample.compare.click()
assert not sample.lesson.isVisible()
assert not w.focus_button.isEnabled() and not w.focus_button.icon().isNull()
assert not w.light_section.toggle.icon().isNull()
assert not w.exposure_label.value.isEnabled()
assert w.home.open_raw.height() >= 52 and w.home.batch.isVisible()
assert "read-only" in w.home.readonly.text() and w.home.project.detail.text() == ".photocoach"
assert not w.home.resume.isVisible() and not w.home.recent_panel.isVisible()
assert not w.api_budget.attempts
# Measure even the disabled toolbar before the synthetic photo is ready.
w.pages.setCurrentWidget(w.editor_page)
app.processEvents()
w.set_language("zh")
assert w.save_project_button.text() == "保存工程"
assert w.export_button.text() == "导出成片"
assert w.compare_group_label.text() == "对比"
assert w.compare.text() == "原片" and w.edited_button.text() == "修后"
assert w.split_compare_button.text() == "分屏"
assert w.hold_before_button.text() == "按住"
assert w.fit_button.text() == "适应窗口"
assert w.zoom_preset_actions["fit"].text() == "适应窗口"
assert w.fit_button.width() >= w.fit_button.fontMetrics().horizontalAdvance(w.fit_button.text()) + 20
assert sys.platform == "darwin" or not w.photo_toolbar.two_rows
assert "未知费用请求数" in budget_text(w.api_budget)
assert "模型查询成功" in format_model_check_result(type("_R", (), {"supports_generation": True})())
w.set_language("en")
assert w.fit_button.width() >= 44 and (sys.platform == "darwin" or not w.photo_toolbar.two_rows)
assert w.zoom_preset_actions["fit"].text() == "Fit"
assert set(w.zoom_preset_actions) == {"fit", "50", "100", "200"}
# The packaged toolbar must stay one row with less canvas space than its default split.
w.resize(1280, 800)
app.processEvents()
w.editor_splitter.setSizes([840, 440])
for language, expected in (("en", "Preview unavailable"), ("zh", "调节预览不可用")):
    w.set_language(language)
    w.preview.set_quality("Adjustment preview unavailable")
    for _ in range(4):
        app.processEvents()
    assert sys.platform == "darwin" or not w.photo_toolbar.two_rows
    assert w.detail_label.text() == expected
    assert w.detail_label.fontMetrics().horizontalAdvance(expected) <= w.detail_label.contentsRect().width()
w.set_language("en")
w.preview.set_quality("Quick preview")
w.editor_splitter.setSizes([900, 344])
app.processEvents()
assert w.edit_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
assert w.preview.focusPolicy() == Qt.FocusPolicy.StrongFocus
assert w.preview.nextInFocusChain() is not None
assert not w.shortcuts_dialog.isModal() and not w.shortcuts_dialog.isVisible()
w.shortcuts_action.trigger()
app.processEvents()
assert w.shortcuts_dialog.isVisible() and w.shortcuts_dialog.scroll.horizontalScrollBar().maximum() == 0
w.shortcuts_dialog.hide()
panel_store = SettingsStore(Path(sys.argv[2])/"panel-test-settings.json")
assert panel_store.load_panel_states() == DEFAULT_PANEL_STATES
panel_store.save_panel_states({"detail": True, "light": False})
assert panel_store.load_panel_states()["detail"] is True and not panel_store.path.exists()
w.preview.set_compare_mode("split")
w.preview.set_split_ratio(0.3)
assert w.preview.compare_mode == "split" and abs(w.preview.split_ratio - 0.3) < 1e-6
w.preview.set_hold_before(True)
assert w.preview.hold_before
w.preview.set_hold_before(False)
w.preview.set_compare_mode("single")
assert set(w.local_gradients.sliders)=={'exposure_ev','highlights','shadows','warmth'} and hasattr(w.local_gradients, 'feather') and hasattr(w.local_gradients, 'angle')
assert hasattr(w.local_gradients, 'brush_panel') and w.local_gradients.brush_panel.isHidden()
assert all(hasattr(w.local_gradients, attr) for attr in ('brush_size', 'brush_feather', 'brush_paint', 'brush_erase'))
assert hasattr(w, "spots_section") and hasattr(w, "spots_editor")
assert not w.spots_section.toggle.isChecked() and w.spots_section.body.isHidden()
assert set(w.spots_editor.sliders) == {"radius", "feather", "opacity"}
assert all(hasattr(w.spots_editor, attr) for attr in ("mode_heal", "mode_clone", "edit_on_photo", "delete_button", "reset_button"))
assert set(w.lens_editor.sliders)=={'distortion','vignetting_ev','ca_red','ca_blue'}
assert set(w.detail_editor.sliders)=={'sharpening','masking','luminance_nr','chroma_nr'}
assert hasattr(w, "lang_button") and w.lang_button.text() == chr(0x4e2d) + chr(0x6587) + " / EN"
assert w.composition_button.text() == "Crop / Straighten"
assert hasattr(w, "crop_section") and w.crop_open_button.text() == "Crop and straighten" + chr(0x2026)
from photocoach.gradients import LinearGradient, RadialGradient, BrushMask, BrushStroke
assert LinearGradient('smoke','Gradient 1',(0.,0.),(1.,1.)).to_dict()['exposure_ev']==0.
assert RadialGradient('radial','Radial 1',(.1,.1),(.9,.9)).to_dict()['kind']=='radial'
assert BrushMask('brush','Brush 1',strokes=(BrushStroke(((0.2,0.3),(0.7,0.6))),)).to_dict()['kind']=='brush'
assert [w.local_gradients.new_shape.itemText(i) for i in range(3)] == ['Linear', 'Radial', 'Brush']
assert w.coach_mode.currentIndex() == 1 and w.api_budget.attempts == 0
assert not w.auto_mock.isChecked() and w.auto_mock.isHidden()
assert w.analyze_button.text() == "Set up coach"
assert hasattr(w, "followup_button") and w.followup_button.text() == "Did it help?" and not w.followup_button.isEnabled()
assert len(w.coach_question_actions) == 4 and w.coach_question_actions[3].text() == "Follow-up: Did it help?"
assert not w.coach_model_picker.isEditable()
assert w.local_ai_button.text() == "Local models"
assert w.coach_selection.isHidden() and w.goal_panel.isHidden()
assert hasattr(w.question, "submitRequested") and w.question.limit == 2000
assert w.coach_response.trial_button.text() == "Preview trial"
assert w.coach_response.trial_button.isHidden() and not w.coach_response.trial.isModal()
assert hasattr(w.coach_response, "trial_compare") and hasattr(w.coach_response, "trial_apply")
assert hasattr(w.coach_response, "select_actions_button") and hasattr(w.coach_response, "action_selector_panel")
assert hasattr(w.coach_response, "trial_actions_panel") and hasattr(w.coach_response, "trial_select_all") and hasattr(w.coach_response, "trial_select_none")
assert hasattr(w.coach_response, "trial_candidate_bar") and hasattr(w.coach_response, "trial_candidate_meta") and hasattr(w.coach_response, "select_trial_candidate")
assert hasattr(w.coach_response, "trial_refine_button") and hasattr(w.coach_response, "request_candidate_refine") and hasattr(w, "_prepare_candidate_refine")
assert hasattr(w, "coach_roi_button") and hasattr(w, "coach_roi_clear_button") and hasattr(w, "ask_about_region") and hasattr(w, "clear_coach_roi")
assert len(w.coach_question_actions) == 4
from pathlib import Path as _R30Path
import numpy as _r30_np
from photocoach.coach import build_request as _r30_build_req, validate_coach_roi, selected_region_context
from photocoach.agent_tools import analyze_region_diagnostics, ToolCall as _R30ToolCall, ToolContext as _R30ToolContext, build_default_tool_registry as _r30_reg
from photocoach.state import StateStore as _R30Store
_r30_st = _R30Store().activate(_R30Path("wheel-r30.ARW"), "wheel-r30")
_r30_roi = validate_coach_roi((0.25, 0.20, 0.75, 0.80))
assert _r30_roi == (0.25, 0.2, 0.75, 0.8)
_r30_ctx = selected_region_context(_r30_roi)
assert _r30_ctx["nearest_grid_region"] == "center"
_r30_px = _r30_np.full((64, 80, 3), 140, dtype=_r30_np.uint8)
_r30_diag = analyze_region_diagnostics(_r30_px, _r30_roi)
assert "luminance_perceptual" in _r30_diag and "mask_anchors" in _r30_diag
_r30_tool = _r30_reg().execute(_R30ToolCall("w", "inspect_region_diagnostics", {"box": list(_r30_roi), "include_overlay": True}), _R30ToolContext(state=_r30_st, request=_r30_build_req(_r30_st, _r30_st, [], _r30_px, _r30_px, question="Check region", roi=_r30_roi)))
assert _r30_tool.ok and len(_r30_tool.images) == 1 and "before_delta" in _r30_tool.payload
_r30_curr_only = _r30_reg().execute(_R30ToolCall("w-curr", "inspect_region_diagnostics", {"box": list(_r30_roi), "include_overlay": True}), _R30ToolContext(state=_r30_st, request=_r30_build_req(_r30_st, _r30_st, [], _r30_np.full((64, 80, 3), 40, dtype=_r30_np.uint8), _r30_px, question="Check region", roi=_r30_roi), include_before=False))
assert _r30_curr_only.ok and len(_r30_curr_only.images) == 1 and "before_delta" not in _r30_curr_only.payload
assert "shift_ab" not in _r30_curr_only.payload["color_balance"]["zones"]["midtones"]
assert "before_mean_a" not in _r30_curr_only.payload["color_balance"]["zones"]["midtones"]
import threading as _r30_threading
_r30_pos_ctx = _R30ToolContext(_r30_build_req(_r30_st, _r30_st, [], _r30_px, _r30_px), _r30_st, None, None, None, None, _r30_threading.Event(), 3, True, False, [("center", _r30_px[:8, :8])])
assert _r30_pos_ctx.inspected_100pct is True and _r30_pos_ctx.inspected_corner_100pct is False and len(_r30_pos_ctx.inspected_crops) == 1 and _r30_pos_ctx.include_before is True
_trial_registry = _r30_reg()
_trial_context = _R30ToolContext(state=_r30_st, request=_r30_build_req(_r30_st, _r30_st, [], _r30_px, _r30_px))
_bad_trial = _trial_registry.execute(_R30ToolCall("w-invalid", "propose_and_preview_trial", {
    "actions": [{"operation": "set", "parameter": "color_grading.highlights.saturation", "value": "0.18"}],
    "workflow": {},
}), _trial_context)
assert _bad_trial.error == "invalid_arguments" and _bad_trial.payload["validation_field"] == "actions[0].value"
assert _bad_trial.payload["validation_reason"] == "expected_number" and _trial_context.trial_count == 0
assert w.ask_about_region(_r30_roi, "Check shadows here?", submit=False) is False
assert w.preview.coach_roi is None and w.coach_roi_clear_button.isHidden() is True
_r28_base = EditValues()
_r28_act, = resolve_actions(
    [
        {"operation": "add", "parameter": "exposure_ev", "value": 0.35},
        {"operation": "set", "parameter": "detail.sharpening", "value": 25.0},
    ],
    _r28_base,
)
_r28_items = extract_action_items(_r28_act, _r28_base)
assert len(_r28_items) == 2 and all(isinstance(it, CoachActionItem) for it in _r28_items)
assert [g for g, _ in group_action_items(_r28_items)] == ["light", "lens_detail"]
assert compose_action_subset(_r28_act, [it.id for it in _r28_items], _r28_base) == _r28_act
assert apply_action_subset(_r28_base, _r28_act, [_r28_items[0].id]).detail.sharpening == 0.0
assert compose_action_subset(_r28_act, [], _r28_base) is None
assert w.coach_response.more_button.text() == "Reply options"
assert hasattr(w.coach_response, "diagnostics_action") and hasattr(w.coach_response, "reader_diagnostics_button")
assert hasattr(w, "open_run_diagnostics_button")
w.coach_response.open_diagnostics()
assert w.coach_response.reader.isVisible() and w.coach_response.diagnostics_visible
w.coach_response.reader.hide()
from photocoach.edit_controls import EditComboBox, EditSlider, SliderValueEdit
_sliders = w.findChildren(EditSlider)
assert len(_sliders) == 40, len(_sliders)
_fields = w.findChildren(SliderValueEdit)
assert len(_fields) == len(_sliders) and {field.slider for field in _fields} == set(_sliders)
assert len({slider.parameter for slider in _sliders}) == 40
assert all(
    s.minimum() <= s.default_tick <= s.maximum() and "F2" in s.accessibleDescription()
    and (sys.platform != "darwin" or "Return" in s.accessibleDescription())
    for s in _sliders
)
assert len(w.edit_scroll.findChildren(EditComboBox)) == 6
assert all(not w.color_mixer.color.itemIcon(i).isNull() for i in range(8))
assert all(s.receivers("2doubleClicked()") > 0 for s in _sliders)
assert all(bool(s.accessibleName().strip()) for s in _sliders)
assert all(bool(s.toolTip().strip()) for s in _sliders)
assert "findings" in PLAN_SCHEMA["required"]
assert SCHEMA_VERSION == 15 and EDIT_PIPELINE_VERSION == "phase1-sdr-srgb-v15"
with TemporaryDirectory(dir=sys.argv[2]) as _project_dir:
    _source = Path(_project_dir) / "synthetic.NEF"
    _source.write_bytes(b"synthetic input for project persistence only")
    _project_store = StateStore()
    _project_store.activate(_source, sha256_file(_source))
    _project_store.set_parameter("goal", "保留雪地层次")
    # Even a short brush history spans batches. Leave both stacks populated.
    _stroke = BrushStroke(tuple((i / 239, .45) for i in range(240)))
    _mask = BrushMask("snow", "雪", strokes=(_stroke,), exposure_ev=.35)
    _project_store.set_parameter("local_gradients", (_mask,))
    for _index in range(8):
        _project_store.set_exposure(.2 if _index % 2 else -.2)
    _project_store.undo()
    _captured = capture_project(_project_store)
    _project_store.set_exposure(.4)
    _project_file = write_project(Path(_project_dir) / "snow.photocoach", _captured)
    _payload = _project_file.read_bytes()
    assert json.loads(_payload)["source"]["path"] == _source.name
    assert _payload == json.dumps(json.loads(_payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    _reopened = read_project(_project_file)
    assert _reopened.current.source_path == _source.resolve()
    assert tuple(_reopened.undo_stack) == _captured.undo
    assert tuple(_reopened.redo_stack) == _captured.redo
    assert _reopened.current.values == _captured.state.values
    _source.write_bytes(b"replacement synthetic input")
    try:
        PreviewEngine().camera_preview(_reopened.current)
    except RuntimeError as _error:
        assert "Reopen the photo" in str(_error)
    else:
        raise AssertionError("Camera comparison accepted a different RAW")
assert hasattr(w.local_gradients, "luma_min") and hasattr(w.local_gradients, "edge_aware")
assert MAX_SNAPSHOTS == 24 and MAX_SPOTS == 64 and MAX_PRESETS == 64
assert hasattr(w, "snapshots_panel") and w.snapshots_panel.count_label.text() == "0 / 24"
assert hasattr(w, "presets_section") and hasattr(w, "presets_panel") and w.presets_panel.count_label.text() == "0 / 64"
assert not w.presets_section.toggle.isChecked() and w.presets_section.body.isHidden()
assert len(builtin_presets()) == 5 and BUILTIN_STARTER_PRESETS == builtin_presets()
assert all(p.is_builtin for p in BUILTIN_STARTER_PRESETS)
assert w.presets_panel.list_widget.count() == 1 + len(BUILTIN_STARTER_PRESETS)
assert not w.presets_panel.rename_button.isEnabled() and not w.presets_panel.delete_button.isEnabled()
assert not w.presets_panel.export_button.isEnabled() and w.presets_panel.import_button.isEnabled()
_p_store = PresetStore(Path(sys.argv[2])/"smoke-presets.json")
assert _p_store.load() == ()
_p_item, _p_lib = create_preset((), "Smoke Film", _SmokeEV(exposure_ev=0.5, contrast=0.2))
_p_store.save(_p_lib)
assert _p_store.load() == _p_lib
_p_applied = apply_preset_values(_SmokeEV(goal="keep-goal"), _p_item)
assert _p_applied.exposure_ev == 0.5 and _p_applied.goal == "keep-goal"
_b_path = Path(sys.argv[2])/"smoke-bundle.json"
export_preset_bundle(_b_path, _p_lib)
_b_loaded = read_preset_bundle(_b_path)
assert _b_loaded == _p_lib
_b_merged = merge_imported_presets(_p_lib, _b_loaded)
assert [p.name for p in _b_merged.updated] == ["Smoke Film", "Smoke Film (2)"]
_b_path.unlink(missing_ok=True)
_p_store.clear()
spot_sample = SpotRemoval("smoke1", (0.3, 0.4), (0.5, 0.4))
assert SpotRemoval.from_dict(spot_sample.to_dict()) == spot_sample
ca_sample = LensCorrections(ca_red=25.0, ca_blue=-20.0)
assert LensCorrections.from_dict(ca_sample.to_dict()) == ca_sample
cg_neutral = ColorGrading()
assert cg_neutral.is_identity and ColorGrading.from_dict(cg_neutral.to_dict()) == cg_neutral
cg_split = ColorGrading(shadows=ColorWheel(210.0, 0.5, 0.0), highlights=ColorWheel(35.0, 0.5, 0.0))
assert not cg_split.is_identity and ColorGrading.from_dict(cg_split.to_dict()) == cg_split
import numpy as np
spot_probe = np.full((8, 8, 3), 0.5, dtype=np.float32)
smoke_sc = Scratch()
smoke_geo = RenderGeometry.full((8, 8), Composition(), (8, 8), distortion=12.0)
assert apply_spots(spot_probe, (), smoke_geo, spot_probe) is spot_probe
assert apply_chromatic_aberration(spot_probe, smoke_geo, 0.0, 0.0) is spot_probe
smoke_grid = smoke_geo.source_grid(scratch=smoke_sc)
assert map_to_source(smoke_grid[0], smoke_grid[1], (8, 8), 12.0, scratch=smoke_sc)[0].shape == (8, 8)
assert apply_vignetting(spot_probe, smoke_geo, 0.25, grid=smoke_grid, scratch=smoke_sc).shape == (8, 8, 3)
assert apply_detail(spot_probe.copy(), DetailControls(sharpening=25, chroma_nr=20), scratch=smoke_sc).shape == (8, 8, 3)
assert apply_detail(np.full((310, 16, 3), 0.5, dtype=np.float32), DetailControls(sharpening=25, chroma_nr=20), scratch=smoke_sc).shape == (310, 16, 3)
assert local_mask_fields((RadialGradient("smk", "S", (0.1, 0.1), (0.9, 0.9), exposure_ev=0.2, edge_aware=True),), smoke_geo, 0.0, 0.0, guide_l=spot_probe[..., 0], scratch=smoke_sc, reuse_outputs=True)[0][0].shape == (8, 8)
from photocoach.adjustments import render_edit as _smoke_render_edit, render_photo as _smoke_render_photo, apply_rgb_curve as _smoke_apply_rgb_curve
from photocoach.color_mixer import ColorMixer as _SmokeCM, apply_color_mixer as _smoke_apply_cm
from photocoach.imaging import (
    apply_output_sharpening as _smoke_out_sharpen,
    render_srgb as _smoke_render_srgb,
    resize_srgb_export as _smoke_resize_export,
)
from photocoach.scratch import in_strip_worker as _smoke_in_strip_worker
assert _smoke_in_strip_worker() is False
_smoke_cm_arr = spot_probe.copy()
_smoke_apply_cm(_smoke_cm_arr, _SmokeCM().with_value(0, 1, 20.0), scratch=smoke_sc)
assert _smoke_cm_arr.shape == (8, 8, 3)
_smoke_apply_rgb_curve(_smoke_cm_arr, ((0.0, 0.0), (0.5, 0.6), (1.0, 1.0)), scratch=smoke_sc, clamped=True)
assert _smoke_cm_arr.shape == (8, 8, 3)
smoke_sub = smoke_geo.subrect(1, 1, 7, 7)
assert smoke_sub.target_size == (6, 6) and smoke_sub.source_grid(scratch=smoke_sc, out=(np.empty((6, 6), np.float64), np.empty((6, 6), np.float64)))[0].shape == (6, 6)
assert _smoke_render_srgb(spot_probe, 0.1, base_rendering="natural_v1", scratch=smoke_sc, out=np.empty_like(spot_probe)).shape == (8, 8, 3)
assert _smoke_render_edit(spot_probe, _SmokeEV(detail=DetailControls(sharpening=25)), geometry=smoke_geo, scratch=smoke_sc, valid_rect=(1, 1, 7, 7), out=np.empty((6, 6, 3), np.float32)).shape == (6, 6, 3)
assert _smoke_render_photo(spot_probe, _SmokeEV(), workers=2).shape == (8, 8, 3)
_smoke_lin = np.full((80, 100, 3), 0.25, dtype=np.float32)
_smoke_comp = Composition(angle=2.5)
_smoke_sz = output_size((100, 80), _smoke_comp)
_smoke_gcache = DetailGeometryCache()
_smoke_grect = (0, 0, *_smoke_sz)
_smoke_creg = _smoke_gcache.region(_smoke_lin, "smoke-geom", _smoke_comp, _smoke_grect, max_bytes=16*1024*1024, reserve=lambda n: None)
_smoke_ev = _SmokeEV(composition=_smoke_comp, detail=DetailControls(sharpening=25))
assert render_region(_smoke_lin, _smoke_ev, DetailRequest(1, _smoke_sz, (20, 20, 60, 60)), composed_region=_smoke_creg, composed_rect=_smoke_grect).shape == (40, 40, 3)
_smoke_q_out = np.empty((8, 8, 3), dtype=np.uint8)
assert quantize_srgb(spot_probe, bits=8, scratch=smoke_sc, out=_smoke_q_out, workers=1) is _smoke_q_out
assert _smoke_resize_export(spot_probe, (4, 4), workers=2).shape == (4, 4, 3)
assert _smoke_out_sharpen(spot_probe, "screen", scratch=smoke_sc, workers=2).shape == (8, 8, 3)
assert MAX_COMBINED_DISPLAY_BYTES == DISPLAY_CACHE_BYTES and DecodedCache().eviction_count == 0
assert w.preview.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES
assert histogram_from_pixels(np.full((4, 4, 3), 128, dtype=np.uint8))["samples"] == 16
# The global RAW estimate must sample all four Bayer sites at about 1/16 density.
_cfa = np.tile([[0, 1], [3, 2]], (8, 12))
_sampled_cfa = _cfa[_bayer_sample_grid(*_cfa.shape)]
assert np.bincount(_sampled_cfa.ravel()).tolist() == [6, 6, 6, 6]
_r32_px = np.array([[[255, 140, 40], [0, 0, 0]]], dtype=np.uint8)
_r32_hist = histogram_from_pixels(_r32_px)
assert _r32_hist["channel_white_percent"]["r"] == 50.0 and _r32_hist["all_white_percent"] == 0.0
assert channel_clipping_stats(_r32_hist)["channel_near_white_percent"]["r"] == 50.0
assert highlight_indicator_color(_r32_hist) == "#ff5f5a" and shadow_indicator_color(_r32_hist) == ("#5ea6ff", True)
_r32_ov = clipping_overlay_rgba(_r32_px, mode="rgb")
assert _r32_ov.shape == (1, 2, 4) and _r32_ov[0, 0, 0] == 255
assert np.array_equal(overlay_pixels(_r32_px, RenderGeometry.full((2, 1), Composition(), (2, 1)), OverlaySpec("clipping", channel_mode="rgb")), _r32_ov)
assert hasattr(w.histogram, "channel_clip_button") and w.histogram.channel_clip_button.isCheckable()
w.preview.set_channel_clipping_mode("rgb")
assert w.preview.channel_clipping_mode == "rgb"
w.preview.set_channel_clipping_mode("off")
assert w.histogram.plot.focusPolicy() == Qt.FocusPolicy.ClickFocus and w.histogram.accessibleDescription().strip()
assert w.engine.preview_cache_bytes == 0 and w.engine.preview_cache_hits == 0 and w.engine.histogram_reuse_hits == 0
import threading as _smoke_thr
from concurrent.futures import CancelledError as _SmokeCancelled
_smoke_ev = _smoke_thr.Event(); _smoke_ev.set()
try:
    DecodedCache().get(Path("nonexistent.ARW"), cancel=_smoke_ev)
except _SmokeCancelled:
    pass
else:
    raise AssertionError("Pre-cancelled DecodedCache.get must raise CancelledError")
_exp_opts = ExportOptions("max_long_edge", 1600, 90, "screen")
assert export_target_size((6000, 4000), _exp_opts) == (1600, 1067)
assert prepare_export_pixels(spot_probe, ExportOptions()) is spot_probe
assert prepare_export_pixels(spot_probe, _exp_opts).shape == (8, 8, 3)
_exp_dlg = ExportDialog(w, source_size=(6000, 4000), initial_options=_exp_opts, lang="zh")
assert _exp_dlg.export_options() == _exp_opts and "1600 × 1067 px" in _exp_dlg.dimensions_label.text()
_exp_dlg.close()
_exp_dlg.deleteLater()
cg_probe = np.full((2, 2, 3), 0.5, dtype=np.float32)
assert apply_color_grading(cg_probe, cg_neutral) is cg_probe
assert apply_color_grading(cg_probe, cg_split, scratch=smoke_sc).shape == (2, 2, 3)
assert measure_preview(np.zeros((9,9,3),np.uint8))["center"]["display_floor_fraction"] == 1.
from photocoach.state import EditValues as _EV, StateStore as _SS
_ss = _SS(); _st = _ss.activate(Path("ca-gate.ARW"), "ca-gate")
_req = build_request(_st, _st, [], np.zeros((16,16,3),np.uint8), np.zeros((16,16,3),np.uint8), question="Fix CA")
_plan = parse_plan({"version":1,"decision":"recommend","objective":"Check CA gate.","findings":[{"region":"whole","observation":"Fringe.","interpretation":"Fix.","category":"technical","confidence":"medium"}],"checks":[{"region":"whole","metric":"visual","direction":"visual","expectation":"Clean."}],"uncertainty":"Reduced preview."})
_ca_rep, _ca_delta = evaluate_trial_candidate(_req, _plan, resolve_actions([{"operation":"set","parameter":"lens_corrections.ca_red","value":30}], _EV()), lambda v: np.zeros((16,16,3),np.uint8), allow_detail=True, allow_ca=False)
assert not _ca_rep.can_apply and _ca_delta["failed_checks"] == ["ca_requires_100pct"]
from dataclasses import replace as _replace_request
_locked_req = _replace_request(_req, question="Lift shadows. Do not change exposure.")
_mixed = resolve_actions([{"operation":"add","parameter":"shadows","value":0.2},
                          {"operation":"add","parameter":"exposure_ev","value":0.35}], _EV())
_renders = []
_locked_rep, _locked_delta = evaluate_trial_candidate(_locked_req, _plan, _mixed, _renders.append)
assert _locked_delta["failed_checks"] == ["policy"] and "exposure" in _locked_delta["reason"]
assert not _renders and not _locked_rep.can_apply and _locked_rep.trial_preview is None
assert "Local AI" not in [w.coach_menu_button.menu().actions()[i].text() for i in range(2)]
assert w.local_budget.call_limit == 100 and w.local_runtime.process is None
from photocoach.api_coach import ApiConfig, ApiCoach, TransportProgress
loading_progress = TransportProgress()
for stage in ("local_preparing", "local_running"):
    loading_progress.advance(stage)
    assert loading_progress.snapshot()[0] == stage
from photocoach.ollama_client import ENDPOINT, LOCAL_MODEL_CATALOG, MODEL, PullProgressTracker
from photocoach.local_runtime import LocalConfig, LocalHardwareInfo, classify_hardware_fit
assert [m.id for m in LOCAL_MODEL_CATALOG] == ["qwen3.5:4b", "qwen3-vl:8b", "qwen3.5:9b", "gemma4:12b", "gemma4:26b", "qwen3.6:27b"]
assert PullProgressTracker(expected_model_bytes=1000).update({"status": "success"})["percent"] == 100
assert classify_hardware_fit("qwen3.6:27b", LocalHardwareInfo(system_ram_bytes=64*1024**3, vram_bytes=24*1024**3, free_disk_bytes=100), is_installed=True).disk_ok is True
ApiCoach(ApiConfig(ENDPOINT, MODEL, "ollama", 300, 0), "")
ApiCoach(ApiConfig(ENDPOINT, MODEL, "ollama", 300, 4096), "")
assert ApiCoach(ApiConfig("http://127.0.0.1:11434/api/chat", "qwen3-vl:8b", "ollama", 300, 4096), "").supports_tools is False
w.show_home()
assert w.home.isVisible() and not w.home.resume.isVisible()
current=w.store.activate(Path("package-smoke.ARW"),"package-smoke")
w._set_controls(True)
assert w.editor_page.isVisible() and not w.home.isVisible()
w.focus_button.click()
assert w.tabs.isHidden() and w.coach_panel.isHidden() and w.focus_button.text() == "Show panels"
w.focus_button.click()
assert w.tabs.isVisible() and w.store.current is current and not w.store.undo_stack
assert w.local_gradients.brush_size_label.value.scale == w.spots_editor.labels["radius"].value.scale == 10
assert w.detail_editor.labels["sharpening"].value.scale == 1
assert w.lens_editor.labels["vignetting_ev"].value.scale == 100
assert w.exposure_label.value.slider is w.exposure_slider and w.exposure_label.value.isEnabled()
assert "F2" in w.exposure_slider.accessibleDescription()
assert sys.platform != "darwin" or "Return" in w.exposure_slider.accessibleDescription()
assert all("Hold an arrow" in slider.accessibleDescription() for slider in _sliders)
w.home_button.click()
assert w.home.resume.isVisible() and "package-smoke.ARW" in w.home.resume.accessibleDescription()
w.home.resume.click()
assert w.editor_page.isVisible() and w.store.current is current and not w.home.resume.caption.text()
w.coach_text.show_ready()
assert "photocoach:prompt/1" in w.coach_text.toHtml() and not w.api_budget.attempts
w._sync_controls()
_first_history_row = w.history_list.item(0)
w._refresh_history()
assert _first_history_row is not None and w.history_list.item(0) is _first_history_row
w.preview.configure_photo((600, 400))
w.preview.display(np.full((200, 300, 3), (50, 100, 150), dtype=np.uint8))
_thumb = w.preview.session_thumbnail()
assert _thumb.width() == 168 and _thumb.height() == 112
assert _thumb.pixelColor(80, 60).getRgb()[:3] == (50, 100, 150)
w.preview.set_zoom(0.5)
assert abs(w.preview.zoom - 0.5) < 1e-6 and w.zoom_preset_actions["50"].isChecked()
w.preview.set_zoom(2.0)
assert abs(w.preview.zoom - 2.0) < 1e-6 and w.zoom_preset_actions["200"].isChecked()
w.preview.fit()
assert w.preview.fit_mode and w.zoom_preset_actions["fit"].isChecked()
from PySide6.QtCore import QEvent
from PySide6.QtGui import QMouseEvent
_lp = w.preview.photo_viewport_rect().center()
app.sendEvent(w.preview, QMouseEvent(QEvent.Type.MouseMove, _lp, w.preview.mapToGlobal(_lp), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
app.processEvents()
assert w.preview.hover_sample is not None and (w.preview.hover_sample.r, w.preview.hover_sample.g, w.preview.hover_sample.b) == (50, 100, 150)
assert w.loupe_container.isVisibleTo(w) and "RGB 50 100 150" in w.loupe_label.text()
app.sendEvent(w.preview, QEvent(QEvent.Type.Leave))
assert w.preview.hover_sample is None and not w.loupe_container.isVisibleTo(w)
_tab_chain = []
_cur = w.fit_button
for _ in range(12):
    _tab_chain.append(_cur)
    _cur = _cur.nextInFocusChain()
assert _tab_chain.index(w.fit_button) < _tab_chain.index(w.actual_size_button) < _tab_chain.index(w.zoom_preset_button) < _tab_chain.index(w.compare)
w.presets_section.set_expanded(True)
app.processEvents()
_preset_chain = []
_pcur = w.presets_panel.delete_button
for _ in range(10):
    _preset_chain.append(_pcur)
    _pcur = _pcur.nextInFocusChain()
assert _preset_chain.index(w.presets_panel.delete_button) < _preset_chain.index(w.presets_panel.import_button) < _preset_chain.index(w.presets_panel.export_button) < _preset_chain.index(w.light_section.toggle)
w.presets_section.set_expanded(False)
app.processEvents()
_light_chain = []
_cur = w.light_section.toggle
for _ in range(12):
    _light_chain.append(_cur)
    _cur = _cur.nextInFocusChain()
assert _light_chain.index(w.exposure_slider) < _light_chain.index(w.adjustment_sliders["contrast"]) < _light_chain.index(w.adjustment_sliders["highlights"]) < _light_chain.index(w.adjustment_sliders["shadows"]) < _light_chain.index(w.adjustment_sliders["whites"]) < _light_chain.index(w.adjustment_sliders["blacks"])
w.snapshots_panel.name_input.setText("Smoke Look")
w.snapshots_panel.save_button.click()
app.processEvents()
assert len(w.store.snapshots) == 1 and w.store.snapshots[0].name == "Smoke Look"
w.snapshots_panel.compare_button.click()
app.processEvents()
assert w.store.current.compare_snapshot == w.store.snapshots[0]
w.edited_button.click()
app.processEvents()
assert w.store.current.compare_snapshot is None and w.api_budget.attempts == 0
w.coach_text.show_feedback(CoachFeedback(current.photo_id,current.session_id,0,
    "No changes.","Neutral parameters.","Use the RGB curve.","Stop if texture looks flat.",(),
    answer="A small midtone lift is a trial.",question="How should I use the curve?"))
assert not w.coach_response.apply_button.isEnabled()
w.coach_response.open_reader()
app.processEvents()
assert w.coach_response.reader.isVisible() and not w.coach_response.reader.isModal()
assert "small midtone lift" in w.coach_response.reader_output.toPlainText()
w.coach_response.reader.close()
w.set_language("zh")
app.processEvents()
w.coach_response.open_reader()
app.processEvents()
assert "教练阅读器" in w.coach_response.reader.windowTitle()
w.coach_response.reader.close()
w.set_language("en")
app.processEvents()
from photocoach.budget import SessionBudget
from photocoach.coach_ui import ApiSettingsDialog
from photocoach.coach_view import TrialCompareWidget
from photocoach.imaging import ExportOptions
from photocoach.local_models_ui import LocalModelsDialog
from photocoach.local_runtime import LocalConfig, LocalHardwareInfo, LocalRuntime, LocalSettingsStore
from photocoach.presets_ui import PresetRenameDialog
from photocoach.settings import SettingsStore
from photocoach.workspace_ui import ExportDialog, ShortcutsHelpDialog
from photocoach.composition_ui import CompositionDialog, CROP_NUDGE_STEP
class _WheelNoVault:
    def load(self, target): return None
    def save(self, target, secret): pass
    def delete(self, target): pass
assert w.coach_details_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
assert w.tabs.accessibleName().strip() and w.tabs.tabBar().accessibleName().strip()
assert isinstance(w.coach_response.trial_compare, TrialCompareWidget)
assert w.coach_response.trial_compare.focusPolicy() == Qt.FocusPolicy.StrongFocus
sh = ShortcutsHelpDialog(w)
assert sh.scroll.focusPolicy() == Qt.FocusPolicy.NoFocus and sh.accessibleName().strip()
sh.close()
sh.deleteLater()
ed = ExportDialog(w, initial_options=ExportOptions())
assert ed.scroll.focusPolicy() == Qt.FocusPolicy.NoFocus and ed.accessibleName().strip()
ed.close()
ed.deleteLater()
pr = PresetRenameDialog(w, "Test preset")
assert pr.accessibleName().strip() and pr.ok_button.accessibleName().strip()
pr.close()
pr.deleteLater()
lm_tmp = Path(sys.argv[2]) / "lm_wheel"
lm_tmp.mkdir(parents=True, exist_ok=True)
lm = LocalModelsDialog(
    w,
    LocalRuntime(LocalSettingsStore(lm_tmp / "local.json")),
    LocalConfig(model_dir=str(lm_tmp / "models")),
    hardware=LocalHardwareInfo(system_ram_bytes=32*1024**3, vram_bytes=16*1024**3, free_disk_bytes=120*1024**3, gpu_name="SyntheticGPU"),
)
assert lm.body_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus and lm.model_table.tabKeyNavigation() is False
lm.close()
lm.deleteLater()
asd = ApiSettingsDialog(w, None, SessionBudget(call_limit=5), settings_store=SettingsStore(lm_tmp / "settings.json"), credentials=_WheelNoVault())
assert asd.settings_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus and asd.accessibleName().strip()
asd.close()
asd.deleteLater()
comp_dlg = CompositionDialog(w, np.full((60, 90, 3), 0.25, dtype=np.float32), (600, 400), _SmokeEV(), lang="zh")
assert comp_dlg.windowTitle() == "裁剪与拉直" and comp_dlg.canvas.focusPolicy() == Qt.FocusPolicy.StrongFocus
assert comp_dlg.accessibleName().strip() and comp_dlg.canvas.accessibleName().strip() and comp_dlg.apply_button.accessibleName().strip()
_scr_avail = app.primaryScreen().availableGeometry()
assert comp_dlg.width() <= _scr_avail.width() and comp_dlg.height() <= _scr_avail.height()
import time as _smoke_time
_comp_deadline = _smoke_time.monotonic() + 8.0
while not comp_dlg.apply_button.isEnabled():
    app.processEvents()
    assert _smoke_time.monotonic() < _comp_deadline
    _smoke_time.sleep(0.002)
assert comp_dlg.canvas.resize_crop(-0.1, -0.1) and comp_dlg.canvas.nudge_crop(CROP_NUDGE_STEP, 0.0)
comp_dlg.set_language("en")
assert comp_dlg.windowTitle() == "Crop and straighten" and comp_dlg.apply_button.text() == "Apply"
comp_dlg.reject()
comp_dlg.deleteLater()
app.processEvents()
w.curve_section.set_expanded(True)
w.curve.select_point(0)
assert "Point · Input" in w.curve.readout.text()
assert w.curve.add_point_near_selected() and len(w.curve.points) == 3
assert w.curve.nudge_selected(0.0, CURVE_NUDGE_STEP)
w.curve.finish()
w.set_language("zh")
assert "控制点 · 输入" in w.curve.readout.text()
assert w.curve.accessibleName().strip() and w.reset_curve_button.accessibleName().strip()
w.set_language("en")
w.reset_curve_button.click()
w.curve_section.set_expanded(False)
app.processEvents()
assert w.grab().save(str(Path(sys.argv[2])/"isolated-window.png"))
assert hasattr(w, "compare_ref_button") and hasattr(w, "batch_button")
assert auto_turn_limit_for_protocol("ollama") == AUTO_LOCAL_MAX_TURNS == 8
assert auto_turn_limit_for_protocol("gemini") == AUTO_CLOUD_MAX_TURNS == 5
assert resolve_run_budget("ollama", turn_policy="auto").max_llm_turns == 8
assert SessionBudget(call_limit=None).can_authorize_turns(16) is None
_bdlg = BatchRetouchDialog(None, connection_summary_provider=lambda: (True, False, "ollama", "qwen · 127.0.0.1"), lang="en")
assert _bdlg.turn_policy_combo.currentData() == "auto" and _bdlg.accessibleName().strip()
assert _bdlg.start_button.objectName() == "primaryAction" and _bdlg.queue_table.tabKeyNavigation() is False
assert _bdlg.body_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
_b_items = [
    BatchItemInput(Path("a.ARW"), "raw", "a.ARW"),
    BatchItemInput(Path("b&c.ARW"), "raw", "b&c.ARW"),
    BatchItemInput(Path("d.NEF"), "raw", "d.NEF"),
]
_bdlg.set_items(_b_items)
_bdlg._active_row_indices = [0, 1, 2]
from photocoach.i18n import AGENT_RETRY_WAIT as _RETRY_WAIT
from photocoach.coach_view import format_live_agent_step as _live_step
_retry_step, _old_stage = _live_step(2, 3, _RETRY_WAIT, "", "receiving", zh=True)
assert "等待重试" in _retry_step and not _old_stage
_bdlg._running = True
_bdlg._on_item_started(0)
_bdlg._on_turn_progress(0, 2, 3, _RETRY_WAIT)
_bdlg.set_language("zh")
assert "2/3" in _bdlg.queue_table.item(0, 2).text() and "等待重试" in _bdlg.queue_table.item(0, 4).text()
_bdlg.set_language("en")
_bdlg._running = False
from photocoach.batch_retouch import BatchItemResult as _SmokeBatchResult
_bdlg._on_item_finished(0, _SmokeBatchResult(Path("a.ARW"), "raw", "retouched", turns_used=2, score=90.0))
_bdlg._on_item_finished(1, _SmokeBatchResult(Path("b&c.ARW"), "raw", "needs_review", turns_used=3, error="Highlight clipping check failed"))
_bdlg._on_item_finished(2, _SmokeBatchResult(Path("d.NEF"), "raw", "failed", turns_used=1, error="Timeout"))
assert _bdlg.outcome_counts() == {"all": 3, "completed": 1, "needs_review": 1, "failed": 1, "skipped": 0, "stopped": 0, "pending": 0}
_bdlg.set_outcome_filter("needs_review")
assert _bdlg.visible_row_indices() == [1] and _bdlg.current_selected_row() == 1
assert "b&&c.ARW" in _bdlg.gate_disclosure_toggle.text()
_bdlg.set_gate_disclosure_expanded(True)
assert _bdlg.is_gate_disclosure_expanded() and "Highlight clipping" in _bdlg.gate_disclosure_text.toPlainText()
_bdlg.set_language("zh")
assert _bdlg.filter_needs_review_button.text() == "待复核 (1)"
_bdlg.set_items(_b_items)
_bdlg._active_row_indices = [0, 1, 2]
_bdlg._running = True
_bdlg._on_item_started(0)
_bdlg._on_batch_error("Worker interrupted")
assert _bdlg._failed_row_indices() == [0] and _bdlg.outcome_counts()["pending"] == 2
assert not _bdlg._running and _bdlg._current_step is None
_bdlg.close()
_bdlg.deleteLater()
app.processEvents()
try:
    BatchConfig(output_dir=Path("."), cloud_max_calls=0)
    raise AssertionError("Expected BatchConfig bounds ValueError")
except ValueError:
    pass
_r45_clean = sanitize_batch_text(r"Err C:\Secret\Client\shot_1.ARW //nas/share/Priv Dir/x.jpg sk-smoke123456789")
assert "Secret" not in _r45_clean and "//nas/share" not in _r45_clean and "sk-smoke" not in _r45_clean
_r45_sum = summarize_batch_run(BatchRunSummary(
    results=(_SmokeBatchResult(Path("C:/Secret/a.ARW"), "raw", "retouched", score=float("nan"), summary="Done sk-leak987654321"),),
    total_calls=1,
    elapsed_seconds=-1.0,
))
_r45_dumped = json.dumps(_r45_sum, allow_nan=False)
assert "Secret" not in _r45_dumped and "sk-leak" not in _r45_dumped and _r45_sum["counts"]["completed"] == 1 and _r45_sum["elapsed_seconds"] == 0.0
assert DETAIL_HALO_PX == 20 and MASK_EDGE_HALO_PX == 16
_r40_sc = Scratch()
_r40_keep = _r40_sc.get("k", (64, 64), np.float32)
with _r40_sc.stage():
    _r40_tmp = _r40_sc.get("tmp", (128, 64), np.float32)
    assert ("tmp", np.dtype(np.float32)) in _r40_sc._buffers
assert ("k", np.dtype(np.float32)) in _r40_sc._buffers and ("tmp", np.dtype(np.float32)) not in _r40_sc._buffers
assert len(_r40_sc._free) <= _MAX_FREE_BUFFERS and _r40_sc._free_bytes <= _MAX_FREE_BYTES
_r40_src = np.linspace(0.05, 0.90, 540 * 960 * 3, dtype=np.float32).reshape(540, 960, 3)
_r40_comp = Composition((0.05, 0.05, 0.95, 0.95), angle=2.0)
_r40_c1 = sample_composition(_r40_src, _r40_comp, target_size=(540, 500), distortion=10.0, workers=1)
_r40_c2 = sample_composition(_r40_src, _r40_comp, target_size=(540, 500), distortion=10.0, workers=2)
np.testing.assert_array_equal(_r40_c1.view(np.uint32), _r40_c2.view(np.uint32))
_r40_ad_ref = _detail_patch(_r40_src, CAMERA_RAW_DETAIL, scratch=Scratch())
_r40_ad_par = apply_detail(_r40_src.copy(), CAMERA_RAW_DETAIL, workers=2)
np.testing.assert_array_equal(_r40_ad_ref.view(np.uint32), _r40_ad_par.view(np.uint32))
_r41_diag = summarize_trace_diagnostics({
    "run_id": "r41-smoke",
    "protocol": "ollama",
    "model": "qwen3.6:27b",
    "turns_used": 2,
    "decision": "recommend",
    "can_apply": True,
    "diagnostics": {
        "candidate_refinement": {
            "steer_id": "protect_highlights",
            "trial_index": 2,
            "selected_subset_only": True,
            "has_proposal": True,
            "within_scope": True,
            "changed": ["highlights", "unknown_token"],
        },
        "backtracked_trial": {
            "from_trial_index": 2,
            "to_trial_index": 1,
            "from_score": 68.0,
            "to_score": 91.5,
            "reason": "final_score_regressed",
        },
    },
})
_r41_en = format_run_diagnostics_text([_r41_diag], zh=False)
_r41_zh = format_run_diagnostics_text([_r41_diag], zh=True)
_r41_html = format_run_diagnostics_html([_r41_diag], zh=False)
assert "Candidate refinement:" in _r41_en and "Trial backtrack:" in _r41_en and "unknown_token" not in _r41_en
assert "候选微调：" in _r41_zh and "试调回退：" in _r41_zh
assert "#9fc6ff" in _r41_html and "#f1c58c" in _r41_html
_r41_plain = summarize_trace_diagnostics({"run_id": "r41-plain", "turns_used": 1})
assert "Candidate refinement:" not in format_run_diagnostics_text([_r41_plain], zh=False)
assert "Trial backtrack:" not in format_run_diagnostics_text([_r41_plain], zh=False)
_r46_diag = summarize_trace_diagnostics({
    "run_id": "r46-wheel-ms",
    "turns_used": 2,
    "diagnostics": {
        "mask_stack_grounding": {
            "baseline_stack_kind": "clean",
            "baseline_active_masks": 1,
            "baseline_isolated_masks": 1,
            "baseline_overlap_percent": 0.0,
            "baseline_peak_ev": 0.35,
            "mask_trials": 2,
            "stack_overfill_trials": 1,
            "backdrop_bleed_trials": 0,
            "isolation_dropped_trials": 0,
            "feather_hard_trials": 0,
            "isolated_stack_trials": 1,
            "final_stack_kind": "isolated_stack",
            "final_active_masks": 2,
            "final_overlap_percent": 14.2,
            "final_peak_ev": 0.55,
            "final_backdrop_bleed_kind": "none",
        },
    },
})
assert "Mask stack:" in format_run_diagnostics_text([_r46_diag], zh=False)
assert "局部蒙版核验：" in format_run_diagnostics_text([_r46_diag], zh=True)
assert "#9fc6ff" in format_run_diagnostics_html([_r46_diag], zh=False)
assert "Mask stack:" not in format_run_diagnostics_text([_r41_plain], zh=False)
from photocoach.telemetry import (
    GROUNDING_DIAG_PREFIXES as _R47_PREFIXES,
    GROUNDING_SPECS as _R47_SPECS,
    GROUNDING_SPECS_BY_NAME as _R47_SPECS_BY_NAME,
    export_grounding_otel_attrs as _r47_export_otel,
    populate_grounding_finalize_detail as _r47_populate_fin,
    validate_grounding_block as _r47_validate_block,
)
assert [s.name for s in _R47_SPECS] == ["clipping_grounding", "shadow_grounding", "curve_grounding", "color_balance_grounding", "mask_stack_grounding"]
assert set(_R47_PREFIXES) == {
    "Clipping grounding:", "高光溢出核验：", "Shadow grounding:", "暗部死黑核验：",
    "Curve grounding:", "曲线影调核验：", "Color balance:", "色彩平衡核验：", "Mask stack:", "局部蒙版核验：",
}
_r47_validate_block(_R47_SPECS_BY_NAME["mask_stack_grounding"], _r46_diag["mask_stack_grounding"])
_r47_fin = {}
_r47_populate_fin(_r47_fin, {"mask_stack_grounding": _r46_diag["mask_stack_grounding"]})
assert _r47_fin.get("final_stack_kind") == "isolated_stack"
_r47_otel = {}
_r47_export_otel({"highlight_clip_kind": "single_channel", "chromatic_only_trials": True}, _r47_otel)
assert _r47_otel == {"clipping.highlight_clip_kind": "single_channel"}
from photocoach import (
    coach_agent as _r48_ca,
    coach_grounding as _r48_cg,
    coach_mask_grounding as _r48_cmg,
    coach_scoring as _r48_cs,
)
assert _r48_ca.measure_channel_clipping is _r48_cg.measure_channel_clipping
assert _r48_ca.measure_shadow_crush is _r48_cg.measure_shadow_crush
assert _r48_ca.analyze_rgb_curve is _r48_cg.analyze_rgb_curve
assert _r48_ca.measure_color_balance_shift is _r48_cg.measure_color_balance_shift
assert _r48_ca.measure_local_mask_stack is _r48_cmg.measure_local_mask_stack
assert _r48_ca.TrialLedger is _r48_cs.TrialLedger
assert _r48_ca.score_trial_candidate is _r48_cs.score_trial_candidate
assert _r48_ca.parse_plan is _r48_cs.parse_plan
from photocoach.budget import BudgetExceeded as _R49BudgetExceeded
from photocoach.coach_view import (
    _extract_abort_info as _r49_extract_abort,
    build_budget_shortfall_notice as _r49_shortfall_notice,
    build_single_photo_error_notice as _r49_error_notice,
)
from photocoach.i18n import localize_budget_reason as _r49_localize_budget
from photocoach.telemetry import (
    format_run_diagnostics_html as _r49_diag_html,
    format_run_diagnostics_text as _r49_diag_text,
    summarize_trace_diagnostics as _r49_diag_sum,
)
assert "上限" in _r49_localize_budget("Session request limit reached (failed and in-flight calls count).", zh=True)
_r49_exc = _R49BudgetExceeded("Session request limit reached (failed and in-flight calls count).", trace_record={"schema_version": 1, "decision": "aborted"})
assert _r49_exc.trace_record == {"schema_version": 1, "decision": "aborted"}
_r49_n = _r49_error_notice(_r49_exc, protocol="gemini")
assert _r49_n["kind"] == "budget" and _r49_n["show_diagnostics_link"] and _r49_n["show_budget_link"]
_r49_sn = _r49_shortfall_notice("Session request limit allows 1 more calls, fewer than the selected 3 agent turns.", cancelled=True)
assert _r49_sn["kind"] == "cancelled" and "1" in _r49_sn["detail_zh"]
_r49_ds = _r49_diag_sum({"run_id": "r49-wheel", "decision": "aborted", "aborted_reason": "Session request limit reached."})
assert "Stopped early (Not completed)" in _r49_diag_text([_r49_ds], zh=False)
assert "提前中止（未完成）" in _r49_diag_text([_r49_ds], zh=True)
assert "#f08b8b" in _r49_diag_html([_r49_ds], zh=False)
assert callable(_r49_extract_abort)
from photocoach.coach_actions import (
    detect_action_conflicts as _r50_detect_conflicts,
    resolve_actions as _r50_resolve_actions,
    values_after_action as _r50_values_after,
)
from photocoach.gradients import LinearGradient as _R50Linear
from photocoach.presets import builtin_presets as _r50_presets
_r50_base = EditValues(base_rendering="natural_v1")
for _r50_p in _r50_presets():
    assert _r50_detect_conflicts(None, _r50_base, _r50_p.values) == ()
_r50_mbase = EditValues(base_rendering="natural_v1", local_gradients=(_R50Linear("r50_m", "M", (0.1, 0.8), (0.9, 0.2), exposure_ev=0.2, luma_min=0.0, luma_max=0.25),))
_r50_mact, = _r50_resolve_actions([
    {"operation": "set", "parameter": "local_gradients.r50_m.luma_min", "value": 0.55},
    {"operation": "set", "parameter": "local_gradients.r50_m.luma_max", "value": 0.95},
], _r50_mbase)
_r50_mafter = _r50_values_after(_r50_mbase, _r50_mact)
assert _r50_mafter is not None and _r50_mafter.local_gradients[0].luma_min == 0.55
_r50_bad_raw = [
    {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
    {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
]
_r50_bad_act, = _r50_resolve_actions(_r50_bad_raw, _r50_base)
assert any(c.code == "exposure_curve_conflict" for c in _r50_detect_conflicts(_r50_bad_raw, _r50_base, _r50_values_after(_r50_base, _r50_bad_act)))
_r50_canc_raw = [
    {"operation": "create_mask", "kind": "radial", "name": "A", "start": [0.25, 0.20], "end": [0.75, 0.80], "exposure_ev": 0.70, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
    {"operation": "create_mask", "kind": "radial", "name": "B", "start": [0.26, 0.21], "end": [0.74, 0.79], "exposure_ev": -0.65, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
]
_r50_canc_act, = _r50_resolve_actions(_r50_canc_raw, _r50_base)
assert any(c.code == "local_mask_self_cancel" for c in _r50_detect_conflicts(_r50_canc_raw, _r50_base, _r50_values_after(_r50_base, _r50_canc_act)))
from photocoach import (
    agent_eval as _r51_ae,
    agent_eval_fixtures as _r51_af,
    agent_eval_grounding as _r51_ag,
    agent_eval_transports as _r51_at,
    agent_eval_verifiers as _r51_av,
)
assert _r51_ae.EvalScenario is _r51_af.EvalScenario
assert _r51_ae.EVAL_SCENARIOS is _r51_af.EVAL_SCENARIOS
assert _r51_ae._prepare_scenario_run is _r51_af._prepare_scenario_run
assert _r51_ae._FULL_RETOUCH_PASS2 is _r51_af._FULL_RETOUCH_PASS2
assert _r51_ae._ISOLATED_SILHOUETTE_MASK is _r51_af._ISOLATED_SILHOUETTE_MASK
assert callable(_r51_ag._handle_v2_grounding_transport)
assert callable(_r51_at._make_v1_transport) and callable(_r51_at._make_v2_transport)
assert callable(_r51_av._run_v1_single_shot) and callable(_r51_av._run_v2_agent_scenario)
assert _r51_ae.main is entry["photocoach-eval"].load()
assert callable(_r51_ae.run_benchmark) and len(_r51_ae.EVAL_SCENARIOS) == 101
from photocoach.imaging import probe_raw_oriented_size as _r52_probe_size
assert callable(_r52_probe_size)
_r52_dc = DecodedCache(max_entries=2, max_bytes=1024)
assert _r52_dc.peek_loaded("") is None
try:
    _r52_dc.get(Path("nonexistent.ARW"), expected_bytes=True)
except ValueError:
    pass
else:
    raise AssertionError("DecodedCache.get must reject bool expected_bytes")
_r52_lin = _r38_np.full((420, 560, 3), 0.25, dtype=_r38_np.float32)
_r52_comp = Composition(angle=2.5)
_r52_gc = DetailGeometryCache()
_r52_gc.region(_r52_lin, "r52", _r52_comp, (40, 40, 220, 190), max_bytes=16*1024*1024, reserve=lambda n: None, distortion=8.0)
_r52_warm = _r52_gc.retained_bytes
_r52_ev = _smoke_thr.Event(); _r52_ev.set()
try:
    _r52_gc.region(_r52_lin, "r52", _r52_comp, (220, 40, 400, 190), max_bytes=16*1024*1024, reserve=lambda n: None, distortion=8.0, cancel=_r52_ev)
except _SmokeCancelled:
    pass
else:
    raise AssertionError("Pre-cancelled DetailGeometryCache.region must raise CancelledError")
assert _r52_gc.retained_bytes == _r52_warm
_r52_pan = _r52_gc.region(_r52_lin, "r52", _r52_comp, (200, 40, 380, 190), max_bytes=16*1024*1024, reserve=lambda n: None, distortion=8.0)
assert _r52_gc.partial_reuses == 1
assert _r38_np.array_equal(_r52_pan.view(_r38_np.uint32), sample_composition(_r52_lin, _r52_comp, rect=(200, 40, 380, 190), distortion=8.0, workers=1).view(_r38_np.uint32))
from photocoach.coach_view import (
    _TRACE_DISCLOSURE_COLLAPSED as _R53_COLLAPSED,
    _TRACE_DISCLOSURE_EXPANDED as _R53_EXPANDED,
    _TRACE_ICON_BLOCKED as _R53_BLOCKED,
    _TRACE_ICON_ERROR as _R53_ERROR,
    _TRACE_ICON_OK as _R53_OK,
    _render_trace_tree_html as _r53_tree_html,
    _span_icon_and_color as _r53_span_icon,
)
from photocoach.agent_runtime import TraceSpan as _R53Span
from PySide6.QtGui import QFont as _R53Font, QFontMetrics as _R53FM
assert (_R53_COLLAPSED, _R53_EXPANDED, _R53_OK, _R53_BLOCKED, _R53_ERROR) == ("►", "▼", "●", "◆", "!")
assert _r53_span_icon("ok")[0] == "●" and _r53_span_icon("blocked")[0] == "◆" and _r53_span_icon("error")[0] == "!"
_r53_fams = set(QFontDatabase.families())
for _r53_fam in ("Segoe UI", "Microsoft YaHei"):
    if _r53_fam in _r53_fams:
        _r53_fm = _R53FM(_R53Font(_r53_fam, 10))
        for _r53_ch in (_R53_COLLAPSED, _R53_EXPANDED, _R53_OK, _R53_BLOCKED, _R53_ERROR):
            assert _r53_fm.inFontUcs4(ord(_r53_ch))
_r53_html = _r53_tree_html((
    _R53Span(0, "observe", "context_ready", 0.0, 2.0, "ok"),
    _R53Span(1, "reflect", "trial_1_check", 2.0, 5.0, "blocked"),
    _R53Span(2, "abort", "budget_exhausted", 7.0, 1.0, "error"),
), zh=False, active_step_line="Checking…")
assert "Segoe UI Symbol" not in _r53_html and all(g not in _r53_html for g in ("▸", "▾", "✓", "↻"))
assert all(g in _r53_html for g in ("●", "◆", "!", "►", "&nbsp;"))
w.set_language("zh")
app.processEvents()
assert w.home.readonly.text() == "原片只读，保存工程即可保留调整。"
assert w.home.subtitle.text() == "可直接拖入 RAW 照片或工程文件。"
assert not w.photo_toolbar.two_rows
from photocoach import (
    agent_runtime as _r54_ar,
    agent_runtime_diagnostics as _r54_ard,
    agent_runtime_grounding as _r54_arg,
    coach_agent as _r54_ca,
    coach_mask_grounding as _r54_cmg,
    telemetry as _r54_tel,
)
assert _r54_ca.BACKDROP_BLEED_KINDS is _r54_cmg.BACKDROP_BLEED_KINDS
assert _r54_ca.BACKDROP_BLEED_KINDS == ("none", "bright_backdrop", "low_luma_backdrop", "both")
assert _r54_tel._VALID_BACKDROP_BLEED_KINDS == frozenset(_r54_ca.BACKDROP_BLEED_KINDS)
assert _r54_ar.GroundingRunTracker is _r54_arg.GroundingRunTracker
assert _r54_ar.replay_run_record is _r54_ard.replay_run_record
assert _r54_ar._VALID_BACKTRACK_REASONS is _r54_ard._VALID_BACKTRACK_REASONS
_r54_tr = _r54_arg.GroundingRunTracker.from_evidence({})
_r54_obs = {}
_r54_tr.populate_observe_detail(_r54_obs)
assert _r54_obs["highlight_clip_kind"] == "none" and "curve_status" not in _r54_obs
_r54_fin = _r54_tr.finalize_diagnostics(
    final_cand_match=None, unblocked_cand_match=None, final_actions=(),
    final_policy_blocked=False, live_ev=EditValues(), goal="", question="",
    values_after_actions_fn=_r54_ar._values_after_actions,
)
assert set(_r54_fin) == {"clipping_grounding", "shadow_grounding", "curve_grounding", "color_balance_grounding", "mask_stack_grounding"}
from photocoach.coach_actions import (
    LIGHTING_RECIPE_META as _R55_RECIPES,
    make_lighting_action as _r55_make_lighting,
)
_r55_base = EditValues(base_rendering="natural_v1")
for _r55_rid, _, _ in _R55_RECIPES:
    _r55_ev = _r50_values_after(_r55_base, _r55_make_lighting(_r55_rid, _r55_base))
    assert _r50_detect_conflicts(None, _r55_base, _r55_ev) == (), _r55_rid
_r55_rev_raw = [
    {"operation": "create_mask", "kind": "linear", "name": "RevA", "start": [0.50, 0.10], "end": [0.50, 0.55], "exposure_ev": 0.60, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
    {"operation": "create_mask", "kind": "linear", "name": "RevB", "start": [0.50, 0.55], "end": [0.50, 0.10], "exposure_ev": -0.60, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": True, "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
    {"operation": "create_mask", "kind": "radial", "name": "WarmA", "start": [0.05, 0.15], "end": [0.40, 0.85], "exposure_ev": 0.0, "warmth": 0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
    {"operation": "create_mask", "kind": "radial", "name": "WarmB", "start": [0.06, 0.16], "end": [0.39, 0.84], "exposure_ev": 0.0, "warmth": -0.45, "highlights": 0.0, "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
]
_r55_rev_act, = _r50_resolve_actions(_r55_rev_raw, _r55_base)
_r55_rev_hits = _r50_detect_conflicts(_r55_rev_raw, _r55_base, _r50_values_after(_r55_base, _r55_rev_act))
assert len(_r55_rev_hits) == 2 and all(c.code == "local_mask_self_cancel" for c in _r55_rev_hits)
_r55_split_raw = [
    {"operation": "create_mask", "kind": "linear", "name": "SplitA", "start": [0.50, 0.46], "end": [0.50, 0.54], "exposure_ev": 0.55, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False, "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
    {"operation": "create_mask", "kind": "linear", "name": "SplitB", "start": [0.50, 0.46], "end": [0.50, 0.54], "exposure_ev": -0.55, "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": True, "angle": 0.0, "feather": 0.0, "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
]
_r55_split_act, = _r50_resolve_actions(_r55_split_raw, _r55_base)
assert _r50_detect_conflicts(_r55_split_raw, _r55_base, _r50_values_after(_r55_base, _r55_split_act)) == ()
assert len(_r51_ag._V2_GROUNDING_HANDLERS) == 10
assert _r51_ae.EVAL_SCENARIOS[0].category not in _r51_ag._V2_GROUNDING_HANDLERS
assert _r51_ag._handle_v2_grounding_transport(_r51_ae.EVAL_SCENARIOS[0], 1, b"not-json", {}) is None
assert len(_r51_av._CATEGORY_OUTCOME_FLAG) == 18 and callable(_r51_av._apply_api_error_outcome)
from photocoach.batch_retouch import DEFAULT_BATCH_SINGLE_TURN_QUESTION as _R57_Q
from photocoach.batch_ui import BatchRetouchDialog as _R57Dlg
from photocoach.api_coach import ApiCoach as _R57Coach, ApiConfig as _R57Cfg, AGENT_INSTRUCTIONS as _R57_INST, FEEDBACK_FIELDS as _R57_FIELDS
from photocoach.state import StateStore as _R57Store
_r57_seen = []
def _r57_tr(_c, _k, _body, _ev):
    _r57_seen.append(json.loads(_body.decode("utf-8")))
    _ans = {**{f: "Balanced." for f in _R57_FIELDS}, "actions": [], "workflow": {"version": 1, "decision": "stop", "objective": "Smoke", "findings": [{"region": "whole", "observation": "Even.", "interpretation": "Keep.", "category": "technical", "confidence": "high"}], "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Balanced."}], "uncertainty": "Smoke"}}
    return 200, json.dumps({"message": {"role": "assistant", "content": json.dumps(_ans)}, "done": True, "done_reason": "stop"}).encode("utf-8")
_r57_ad = _R57Coach(_R57Cfg("http://127.0.0.1:11435/api/chat", "qwen3-vl:8b", "ollama"), "", transport=_r57_tr)
assert _r57_ad.supports_tools is False and "tools" not in _r57_seen and bool(_R57_Q)
_r57_st = _R57Store().activate(Path("r57.ARW"), "a"*64, base_rendering="natural_v1")
_r57_px = _r38_np.full((32, 48, 3), 120, dtype=_r38_np.uint8)
_r57_req = build_request(_r57_st, _r57_st, [], _r57_px, _r57_px, question="Check.", source_size=(48, 32))
_r57_resp = _r57_ad.step(_r57_req, _R57_INST, [{"role": "user", "text": "check", "images": [("Current", _r57_px)]}], build_default_tool_registry().specs())
assert "tools" not in _r57_seen[0] and _r57_resp.diagnostics["tools_offered"] is False and _r57_resp.diagnostics["schema_enforced"] is True
_r57_dlg = _R57Dlg(None, connection_summary_provider=lambda: (True, False, "ollama", "qwen3-vl:8b · 127.0.0.1", False), lang="en")
assert not _r57_dlg.turn_policy_combo.isEnabled() and _r57_dlg.timeout_spin.isEnabled()
_r57_dlg.close(); _r57_dlg.deleteLater()
from photocoach.coach_scoring import (
    AgentReport as _WarnGateRep,
    SelectedRegionForegroundConflict as _FgConflict,
)
assert _WarnGateRep("review").warnings == () and _WarnGateRep("blocked", warnings=("halo_bleed",)).warnings == ("halo_bleed",)
assert _WarnGateRep("review").foreground_conflict is None
assert _FgConflict(0.1, 0.11, 0.01, 0.02, 0.018, -0.002, 0.5, 0.06, 0.7, 0.2).to_dict()["fg_delta"] == -0.002
from photocoach import platform_support as _mac_ps
from photocoach.credentials import MacOSKeychainStore as _MacKC, default_credential_store as _def_cred
from photocoach.local_ai_controller import LocalAIController as _MacLAC
from photocoach.local_runtime import apple_gpu_budget_bytes as _mac_budget
from photocoach.shortcuts import register_window_shortcuts as _mac_reg_sc
from photocoach.theme import build_stylesheet as _mac_qss
assert _mac_ps.app_data_dir(platform="darwin", environ={}, home=lm_tmp) == lm_tmp / "Library" / "Application Support" / "PhotoCoach"
assert _mac_ps.native_shortcut_text("Ctrl+Shift+Z / Y · Ctrl+Enter", platform="darwin") == "⇧⌘Z / ⌘Y · ⌘Return"
assert _mac_ps.window_icon_filename(platform="darwin") == "PhotoCoach.png"
assert "SF Pro Text" in _mac_qss(lm_tmp, platform="darwin").split("font-family:")[1].split(";")[0]
assert isinstance(_def_cred(platform="darwin"), _MacKC)
assert _mac_budget(24 * 1024**3) == int(24 * 1024**3 * (2 / 3))
assert callable(_MacLAC) and callable(_mac_reg_sc)

# Exercise packaged budget, style, trajectory, repair, selection and replay offline.
from decimal import Decimal
from photocoach.agent_memory import StyleMemoryStore
from photocoach.api_coach import COACH_INSTRUCTIONS, ApiError as _CoachError
from photocoach.budget import BudgetExceeded, RunAllocation
from photocoach.coach_ui import SendReviewDialog
from photocoach.coach_view import CoachResponsePanel, _TRACE_ICON_FONT
_review = SendReviewDialog(None, _r57_req, _R57Cfg(model="wheel-review"), SessionBudget())
_review.details_button.setChecked(True)
_review.retouch_mode.setCurrentIndex(_review.retouch_mode.findData("coach"))
assert _review.context.toPlainText().endswith(_R57_INST)
_review.turn_policy_combo.setCurrentIndex(_review.turn_policy_combo.findData("custom"))
_review.agent_max_turns.setValue(1)
assert _review.context.toPlainText().endswith(COACH_INSTRUCTIONS)
assert not _review.retouch_mode.isEnabled() and not _review.agent_max_trials.isEnabled()
_review.reject()
_review.deleteLater()
_budget = SessionBudget(call_limit=4, reserve_usd="0.05")
_allocation = RunAllocation(_budget, Decimal("0.05"))
_ticket = _allocation.reserve(_budget.reserve())
_budget.settle(_ticket, success=False)
assert _budget.attempts == 1 and not _budget.in_flight and not _allocation.can_fit(1)
try:
    _allocation.reserve()
except BudgetExceeded:
    assert _budget.attempts == 1 and _budget.remaining_calls == 3
else:
    raise AssertionError("An unsuccessful call must still consume its run allocation")
_style = StyleMemoryStore(lm_tmp / "style.json")
_style.set_enabled(True)
_neutral = EditValues(base_rendering="natural_v1")
_style.record_applied_edit(_neutral, _neutral)
assert _style.preferences() == ()
_style.record_applied_edit(_neutral, EditValues(base_rendering="natural_v1", highlights=-0.3, shadows=0.25))
assert len(_style.preferences()) == 2 and "natural_v1" not in _style.prompt_snippet()
_gestures = _R57Store()
_base = _gestures.activate(Path("gesture.ARW"), "b" * 64)
_gestures.apply_changes([("contrast", 0.1), ("exposure_ev", 0.6)])
_learned = _gestures.undo_stack[-1]
_style.record_applied_edit(_learned.before, _learned.after, history_entry=_learned)
assert _style.style_profile()["sample_count"] == 2
assert _style.follow_history(_learned, redo=False)
assert StyleMemoryStore(_style.path).style_profile()["sample_count"] == 1
assert _style.follow_history(_learned, redo=True)
assert _style.style_profile()["sample_count"] == 2
_gestures.set_exposure(1.25)
_digest = SessionWorkingMemory().trajectory_digest(
    _gestures.current.values, events=_gestures.project_events()[-2:],
    photo_id=_base.photo_id, session_id=_base.session_id,
)
assert _digest["snapshots_analyzed"] == 3 and "exposure_ev" in _digest["overcooking_risks"]
_requests = []
def _offline_turn(_cfg, _key, data, _cancel):
    assert 1 <= _cfg.timeout_seconds <= 15
    _requests.append(json.loads(data))
    msg = {"role": "assistant", "content": ""}
    if len(_requests) == 1:
        msg["tool_calls"] = [{"function": {"name": "analyze_color_zones", "arguments": "{broken"}}]
    else:
        reply = {key: "Review the trial." for key in _R57_FIELDS}
        reply["actions"] = [
            {"operation": "add", "parameter": "exposure_ev", "value": 0.25},
            {"operation": "set", "parameter": "contrast", "value": 0.1},
        ]
        reply["workflow"] = {
            "version": 1, "decision": "recommend", "objective": "Open midtones.",
            "findings": [{"region": "whole", "observation": "Dark.", "interpretation": "Lift.",
                          "category": "technical", "confidence": "high"}],
            "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Balanced."}],
            "uncertainty": "Check the image.",
        }
        msg["content"] = json.dumps(reply)
    return 200, json.dumps({"done": True, "done_reason": "stop", "message": msg}).encode()

_offline = _R57Coach(_R57Cfg("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama"), "", transport=_offline_turn)
_bounded_runtime = AgentRuntime(_offline, run_budget=RunBudget(max_llm_turns=3, max_wall_seconds=15),
                                session_budget=SessionBudget(call_limit=4))
_unused_ticket = _bounded_runtime.session_budget.reserve()
try:
    _bounded_runtime.run(_r57_req, state=_r57_st, initial_ticket=_unused_ticket, stale_check=lambda: True)
except _CoachError as exc:
    assert exc.code == "cancelled" and _bounded_runtime.session_budget.in_flight == 0 and not _requests
else:
    raise AssertionError("An obsolete request was dispatched")
_run = _bounded_runtime.run(
    _r57_req, state=_r57_st, render_trial=lambda ev: _r57_px + int(ev.exposure_ev * 60),
)
assert len(_requests) == 2 and _run.verification_gate["gate_rejections"] == 0
assert _offline.config.timeout_seconds == 30 and _bounded_runtime.session_budget.in_flight == 0
assert "malformed_json" in json.dumps(_requests[1]) and "{broken" not in json.dumps(_requests[1])
assert _run.feedback.agent_report.can_apply and _run.feedback.agent_report.score
assert _mac_ps.ui_font_stack() in _TRACE_ICON_FONT
_panel = CoachResponsePanel()
_panel.output.set_edit_values(_r57_st.values)
_panel.output.show_feedback(_run.feedback)
_items = _panel.selected_action_item_ids()
assert len(_items) == 2 and _panel.apply_button.isEnabled()
_panel.set_action_item_selected(_items[1], False)
assert not _panel.apply_button.isEnabled() and not _panel.reader_apply.isEnabled() and not _panel.trial_apply.isEnabled()
_panel.set_trial_subset_preview(_run.feedback, _items[:1], _r57_px)
assert not _panel.apply_button.isEnabled() and not _panel.trial_apply.isEnabled()
_subset = compose_action_subset(_run.feedback.actions[0], _items[:1], _r57_st.values)
_sub_report, _ = evaluate_trial_candidate(
    _r57_req, _run.feedback.agent_plan, (_subset,), lambda ev: _r57_px + int(ev.exposure_ev * 60))
_panel.set_trial_subset_preview(_run.feedback, _items[:1], _sub_report)
assert _panel.apply_button.isEnabled() and _panel.trial_apply.isEnabled()
_panel.output.mark_applied_subset(_subset, 1, 2)
_panel.output.set_edit_values(_r50_values_after(_r57_st.values, _subset))
assert _panel.apply_button.text() == "Applied (1/2)"
_panel.set_language("zh")
assert _panel.apply_button.text() == "已应用 (1/2)"
_panel.close()
_panel.deleteLater()
_ground = _r54_arg.GroundingRunTracker.from_evidence({
    "histogram_clipping": {"white_percent": "nan"}, "roi_histogram_clipping": {"white_percent": "125"},
})
_detail = {}
_ground.record_trial({"all_channels_ceiling_delta": float("inf")}, _detail)
assert _ground.whole_white_pct == 0 and _ground.roi_white_pct == 100 and _detail == {}
_record = _run.to_record(_r57_req)
assert _r54_ar.replay_run_record(_record)["valid"]
_record["spans"][0]["detail"]["conflict_codes"] = ["no_op_mask", "no_op_mask"]
try:
    _r54_ar.replay_run_record(_record)
except ValueError as exc:
    assert "conflict_codes" in str(exc)
else:
    raise AssertionError("Duplicate span conflict codes passed replay")
from photocoach.ollama_client import accumulate_chat_stream_chunks as _acc_stream
from photocoach.api_coach import prompt_cache_key_for_request as _pck_fn
from photocoach.otel_local import DEFAULT_PHOENIX_OTLP_ENDPOINT as _phx_ep, is_loopback_otel_endpoint as _is_lb
_sdoc = _acc_stream([
    {"message": {"role": "assistant", "content": "ok"}},
    {"done": True, "done_reason": "stop"},
])
assert _sdoc["done"] is True and _sdoc["message"]["content"] == "ok"
assert _is_lb(_phx_ep) and not _is_lb("https://remote.example.com/v1/traces")
_pck = _pck_fn(ApiConfig(protocol="responses", endpoint="https://api.openai.com/v1/responses", model="gpt-6-luna", max_output_tokens=1024, timeout_seconds=30), _r57_req)
assert isinstance(_pck, str) and _pck.startswith("pc-")
from photocoach.coach_actions import analyze_scene_lighting as _p5_light
from photocoach.coach_agent import (
    _HARD_BLOCK_REASONS as _P5_BLOCKS,
    candidate_edit_distance as _p6_dist,
    candidate_rank_key as _p6_rank,
    rank_diverse_candidates as _p6_diverse,
    requested_selected_region_direction as _req_roi_dir,
)
assert "selected_region_direction" in _P5_BLOCKS
assert "selected_region_requested_direction" in _P5_BLOCKS
assert _req_roi_dir("", "Brighten the selected region.") == "increase"
assert _req_roi_dir("压暗选区。", "") == "decrease"
assert _req_roi_dir("If needed, brighten the selected region.", "") is None
assert _req_roi_dir("Brighten the selected region.", "Darken the selected region.") is None
assert _req_roi_dir("不要提亮选区。", "") is None
_p5_scene = _r38_np.full((120, 180, 3), 160, dtype=_r38_np.uint8)
_p5_scene[40:90, 70:110] = 35
_p5_roi = (0.1, 0.2, 0.35, 0.7)
_p5_res = _p5_light(_p5_scene, "Spotlight the subject", roi=_p5_roi)
assert _p5_res["lighting_target"]["source"] == "selected_region" and _p5_res["lighting_target"]["bbox"] == list(_p5_roi)
_p6_base = EditValues(base_rendering="natural_v1")
_p6_a1 = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.30}], _p6_base, (80, 60))
_p6_a2 = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.32}], _p6_base, (80, 60))
_p6_a3 = resolve_actions([{"operation": "set", "parameter": "shadows", "value": 0.35}], _p6_base, (80, 60))
_p6_plan = parse_plan({"version": 1, "decision": "recommend", "objective": "Balance exposure", "findings": [{"region": "center", "observation": "dim", "interpretation": "lift", "category": "technical", "confidence": "high"}], "checks": [{"region": "center", "metric": "mean_luminance", "direction": "increase", "expectation": "brighter"}], "uncertainty": "none"})
_p6_c1 = TrialCandidate(1, _p6_a1, _p6_plan, AgentReport("review", True), {}, TrialScore(88.0, 80.0, 0.0, 0.0, 8.0, 1, 1, 0, 0), rendered=True)
_p6_c2 = TrialCandidate(2, _p6_a2, _p6_plan, AgentReport("review", True), {}, TrialScore(87.8, 80.0, 0.0, 0.0, 7.8, 1, 1, 0, 0), rendered=True)
_p6_c3 = TrialCandidate(3, _p6_a3, _p6_plan, AgentReport("review", True), {}, TrialScore(84.0, 80.0, 0.0, 0.0, 4.0, 1, 1, 0, 0), rendered=True)
assert _p6_dist(_p6_c1, _p6_c2) < 0.08 and _p6_dist(_p6_c1, _p6_c3) >= 0.08
assert [c.trial_index for c in _p6_diverse((_p6_c1, _p6_c2, _p6_c3))] == [1, 3, 2]
_p6_ledger = TrialLedger()
for _pc in (_p6_c1, _p6_c2, _p6_c3):
    _p6_ledger.record(_pc)
assert _p6_ledger.diversity_summary()["distinct_valid"] == 2 and _p6_rank(_p6_c1) > _p6_rank(_p6_c2)
from photocoach.agent_memory import (
    StyleMemoryStore as _P7Style,
    classify_scene_tag as _p7_classify,
    resolve_scene_style as _p7_resolve,
)
_p7_hk = _r38_np.full((32, 32, 3), 210, dtype=_r38_np.uint8)
_p7_ll = _r38_np.full((32, 32, 3), 45, dtype=_r38_np.uint8)
assert _p7_classify(_p7_hk) == "high_key" and _p7_classify(_p7_ll) == "low_light"
_p7_store = _P7Style(lm_tmp / "scene_style.json")
_p7_store.set_enabled(True)
_p7_store.record_applied_edit(EditValues(), EditValues(exposure_ev=-0.1, contrast=0.08), scene_tag="high_key")
_p7_store.record_applied_edit(EditValues(), EditValues(exposure_ev=-0.12, contrast=0.10), scene_tag="high_key")
assert _p7_store.check_style_drift(EditValues(exposure_ev=0.90), scene_tag="low_light")["active"] is False
assert _p7_store.check_style_drift(EditValues(exposure_ev=0.90), scene_tag="high_key")["within_style"] is False
_p7_snip, _p7_prof, _p7_tag = _p7_resolve(_p7_store.scene_snapshot(), _p7_hk)
assert _p7_tag == "high_key" and "Scene (high key):" in _p7_snip and _p7_prof is not None
import threading as _p8_thr
from photocoach.agent_runtime_cache import (
    PerRunRenderCache as _P8Cache,
    prune_exhausted_trial_tools as _p8_prune,
    should_finalize_trial_budget_exhausted as _p8_fin,
)
_p8_calls = []
def _p8_render(vals):
    _p8_calls.append(vals)
    return _r38_np.full((8, 8, 3), int(round(100 + vals.exposure_ev * 20)), dtype=_r38_np.uint8)
_p8_cache = _P8Cache(_p8_render, cancel=_p8_thr.Event(), max_entries=4, max_bytes=4096)
_p8_ev = EditValues(exposure_ev=0.5)
_p8_a = _p8_cache(_p8_ev)
_p8_a[:] = 0
_p8_b = _p8_cache(EditValues(exposure_ev=0.5))
assert len(_p8_calls) == 1 and int(_p8_b[0, 0, 0]) == 110 and _p8_cache.hits == 1
_p8_cache(EditValues(exposure_ev=0.51))
assert len(_p8_calls) == 2
_p8_all_tools = build_default_tool_registry().specs()
_p8_pruned = _p8_prune(_p8_all_tools, turn_policy="auto", trial_count=4, max_trial_renders=4)
assert len(_p8_pruned) == len(_p8_all_tools) - 1 and all(not t.consumes_trial for t in _p8_pruned)
assert _p8_prune(_p8_all_tools, turn_policy="custom", trial_count=4, max_trial_renders=4) == _p8_all_tools
assert not _p8_fin(turn_policy="custom", trial_count=4, max_trial_renders=4, turn_tool_rows=[{"ok": False, "error": "trial_limit"}], unresolved_failed_tools={}, best_cand=None, latest_cand=None, trial_history=[], inspected_100pct=False, inspected_corner_100pct=False, consecutive_trial_limit_turns=2)
w.set_language("en")
w._close_approved=True
w.close()
print(json.dumps({"version":photocoach.__version__,"isolated_module":photocoach.__file__,
                 "gallery_sample":True,"home_resume":True,"coach_draft_prompts":True,
                 "bilingual_retry_progress":True,"bounded_attempt_timeout":True,"send_review_instructions":True,"run_allocation":True,
                 "style_changes_only":True,"gesture_baseline":True,
                 "tool_argument_repair":True,"trial_selection_readiness":True,"finite_evidence_replay":True,
                 "eight_hsl_colors":True,"icon_loaded":True,"coach_reader":True,"dialog_a11y":True,"composition_ui":True,
                 "local_gradient_controls":True,"lens_controls":True,"detail_controls":True,
                 "bilingual_toggle":True,"display_clipping":True,"rgb_channel_clipping":True,"curve_keyboard_a11y":True,"curve_tones_tiling":True,"color_grading_engine":True,"color_grading_ui":True,"snapshots":True,"presets":True,"brush_masks":True,"spots":True,"coach_followup":True,"selective_coach_actions":True,"trial_ledger_backtracking":True,"canvas_roi_diagnostics":True,"vlm_fault_recovery":True,"inventory_introspection":True,"candidate_steering":True,"camera_as_shot_compare":True,"adaptive_turn_verification_gate":True,"batch_auto_retouch":True,"batch_outcome_filter_disclosure":True,"batch_retouch_gate_replay":True,"trajectory_style_guard":True,"context_budget_replay":True,"channel_clipping_grounding":True,"curve_tonal_grounding":True,"shadow_crush_grounding":True,"color_balance_grounding":True,"mask_stack_grounding":True,"multi_action_convergence_diagnostics":True,"grounding_spec_consolidation":True,"coach_agent_module_split":True,"agent_eval_module_split":True,"agent_runtime_grounding_split":True,"cold_decode_geometry_cache_reliability":True,"agent_badge_glyph_zh_empty_wrap":True,"single_photo_budget_abort_diagnostics":True,"detail_geometry_micro_tiling":True,"steering_backtrack_diagnostics":True,"mask_conflict_reversed_linear_chromatic":True,"eval_verifiers_grounding_dedup":True,"batch_local_ollama_single_turn":True,"macos_compat_reliability":True,"ollama_streaming_prompt_cache_local_otel":True,"selected_region_targeting":True,"candidate_diversity_ranking":True,"scene_specific_preferences":True,"per_run_exact_render_cache":True,"api_attempts":0}))
'''
    smoke_script = output / "wheel_smoke.py"
    smoke_script.write_text(code, encoding="utf-8")
    environment = dict(build_environment, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR="1")
    child = subprocess.run([sys.executable, "-I", "-X", "utf8", str(smoke_script), str(isolated), str(output)],
                           cwd=output, env=environment, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
    if child.returncode != 0:
        raise RuntimeError(f"Isolated smoke failed (exit {child.returncode}):\n{child.stderr}\n{child.stdout}")
    result = dict(json.loads(child.stdout), wheel=wheel.name, assets=sorted(expected),
                  gallery_home=True, sample_comparison=True, resume_editing=True, coach_prompts=True,
                  original_source_in_build=(source/"src/photocoach/assets/PhotoCoach-source.png").exists(),
                  original_source_excluded=True, dependencies_downloaded=False)
    (output/"report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__": main()
