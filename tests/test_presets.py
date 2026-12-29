"""Tests for Round 20: Local Reusable Look Presets (Save / Apply / Manage) & Schema 15 Replay."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QIcon, QKeyEvent, QPalette
from PySide6.QtWidgets import QApplication, QMessageBox

from photocoach.adjustments import render_photo
from photocoach.app import MainWindow
from photocoach.color_grading import ColorGrading, ColorWheel
from photocoach.color_mixer import ColorMixer
from photocoach.composition import Composition
from photocoach.detail import DetailControls
from photocoach.edit_controls import EditSlider
from photocoach.gradients import BrushMask, BrushStroke, LinearGradient, RadialGradient
from photocoach.i18n import set_global_language
from photocoach.imaging import RawOptions, quantize_srgb
from photocoach.lens import LensCorrections
from photocoach.presets import (
    BUILTIN_PRESET_ID_PREFIX,
    BUILTIN_STARTER_PRESETS,
    MAX_PRESET_BUNDLE_BYTES,
    MAX_PRESETS,
    MAX_PRESET_NAME_LENGTH,
    MAX_PRESETS_BYTES,
    PRESET_BUNDLE_FORMAT,
    PRESET_BUNDLE_SCHEMA_VERSION,
    PRESETS_SCHEMA_VERSION,
    EditPreset,
    PresetError,
    PresetImportResult,
    PresetStore,
    apply_preset_values,
    builtin_presets,
    create_preset,
    delete_preset,
    export_preset_bundle,
    find_preset,
    format_preset_error,
    is_builtin_preset_id,
    localize_preset_name,
    merge_imported_presets,
    parse_preset_bundle,
    parse_presets,
    preset_description,
    preset_display_name,
    preset_summary_text,
    read_preset_bundle,
    rename_preset,
    resolve_unique_preset_name,
    sanitize_preset_values,
    serialize_preset_bundle,
    validate_preset_name,
    validate_presets,
)
from photocoach.presets_ui import PresetRenameDialog, PresetsPanel
from photocoach.preview import DetailRequest, render_region
from photocoach.project import SCHEMA_VERSION, read_project, snapshot_project, write_project
from photocoach.safe_io import sha256_file
from photocoach.settings import DEFAULT_PANEL_STATES, SettingsStore
from photocoach.spots import SpotRemoval
from photocoach.state import EDIT_PIPELINE_VERSION, EditValues, StateStore
from photocoach.theme import configure_appearance


def _rich_look_values() -> EditValues:
    return EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.55,
        raw_options=RawOptions("custom", (1.25, 1.0, 0.85)),
        contrast=0.22,
        saturation=1.15,
        rgb_curve=((0.0, 0.02), (0.35, 0.30), (0.7, 0.76), (1.0, 0.98)),
        goal="Warm sunset cinema",
        highlights=-0.35,
        shadows=0.40,
        composition=Composition((0.1, 0.1, 0.85, 0.9), -2.5),
        color_mixer=ColorMixer().with_value(1, 1, 12.0).with_value(1, 2, 6.0),
        whites=0.14,
        blacks=-0.10,
        vibrance=0.18,
        local_gradients=(
            LinearGradient("g-sky", "Sky", (0.5, 0.05), (0.5, 0.55), exposure_ev=-0.65),
        ),
        lens_corrections=LensCorrections(
            distortion=18.0,
            vignetting_ev=-0.45,
            ca_red=24.0,
            ca_blue=-18.0,
        ),
        detail=DetailControls(sharpening=35.0, masking=25.0, luminance_nr=12.0, chroma_nr=18.0),
        color_grading=ColorGrading(
            shadows=ColorWheel(215.0, 0.35, -0.04),
            highlights=ColorWheel(38.0, 0.30, 0.02),
            blend=0.6,
            balance=0.1,
        ),
        spots=(SpotRemoval("sp1", (0.25, 0.35), (0.40, 0.35)),),
    )


@pytest.fixture
def window(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    set_global_language("en")
    app = QApplication.instance() or QApplication([])
    previous = (
        app.styleSheet(),
        app.style().objectName(),
        QPalette(app.palette()),
        QIcon(app.windowIcon()),
    )
    configure_appearance(app)
    store = SettingsStore(tmp_path / "PhotoCoach" / "settings.json")
    win = MainWindow(settings_store=store)
    monkeypatch.setattr(win, "request_preview", lambda **kw: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)

    win.resize(1280, 800)
    win.show()
    app.processEvents()

    yield win

    set_global_language("en")
    win._render_timer.stop()
    win._settle_timer.stop()
    win._detail_timer.stop()
    win._notice_timer.stop()
    win._highlight_timer.stop()
    win._close_approved = True
    win.close()
    win.deleteLater()
    app.setStyleSheet(previous[0])
    app.setStyle(previous[1])
    app.setPalette(previous[2])
    app.setWindowIcon(previous[3])
    app.processEvents()


def test_preset_validation_sanitization_rename_delete_and_capacity():
    assert validate_preset_name("  Warm  Film  ") == "Warm  Film"
    assert validate_preset_name("  " + "a" * MAX_PRESET_NAME_LENGTH + "  ") == "a" * MAX_PRESET_NAME_LENGTH
    for bad in ("", "   ", "\t\n", "bad\x00name", "x" * (MAX_PRESET_NAME_LENGTH + 1), 123):
        with pytest.raises(ValueError):
            validate_preset_name(bad)

    rich = _rich_look_values()
    sanitized = sanitize_preset_values(rich)
    assert sanitized.composition == Composition()
    assert sanitized.spots == ()
    assert sanitized.goal == ""
    assert sanitized.lens_corrections == LensCorrections(vignetting_ev=-0.45)
    assert sanitized.raw_options == rich.raw_options
    assert sanitized.local_gradients == rich.local_gradients
    assert sanitized.color_grading == rich.color_grading
    assert sanitized.detail == rich.detail

    preset_a, library = create_preset((), "  Warm Film  ", rich, preset_id="p-1", created_utc="2026-11-28T01:00:00+00:00")
    assert preset_a.name == "Warm Film"
    assert preset_a.values == sanitized
    assert EditPreset.from_dict(preset_a.to_dict()) == preset_a

    # Case-insensitive duplicate name rejected.
    with pytest.raises(ValueError, match="already exists"):
        create_preset(library, "warm film", EditValues())

    preset_b, library = create_preset(library, "Cool Crisp", EditValues(contrast=0.3), preset_id="p-2", created_utc="2026-11-28T01:01:00+00:00")
    # Case-only rename on the same preset succeeds; collision with another fails.
    renamed_a, library = rename_preset(library, "p-1", "warm film")
    assert renamed_a.name == "warm film"
    with pytest.raises(ValueError, match="already exists"):
        rename_preset(library, "p-2", "WARM FILM")
    with pytest.raises(ValueError, match="not found"):
        rename_preset(library, "missing", "Other")

    removed, library = delete_preset(library, "p-1")
    assert removed.id == "p-1"
    assert [p.id for p in library] == ["p-2"]
    with pytest.raises(ValueError, match="not found"):
        delete_preset(library, "p-1")

    # Capacity guard enforces MAX_PRESETS = 64.
    for idx in range(MAX_PRESETS - len(library)):
        _, library = create_preset(library, f"Look {idx}", EditValues(), preset_id=f"extra-{idx}")
    assert len(library) == MAX_PRESETS
    with pytest.raises(ValueError, match=str(MAX_PRESETS)):
        create_preset(library, "Overflow", EditValues())

    for bad_record in (
        {"id": "x", "name": "ok", "created_utc": "2026-11-28T01:00:00+00:00"},
        {"id": "x", "name": "ok", "created_utc": "2026-11-28T01:00:00+00:00", "values": sanitized.to_dict(), "extra": 1},
        {"id": "", "name": "ok", "created_utc": "2026-11-28T01:00:00+00:00", "values": sanitized.to_dict()},
        {"id": "x", "name": "ok", "created_utc": "bad-utc", "values": sanitized.to_dict()},
    ):
        with pytest.raises(ValueError):
            EditPreset.from_dict(bad_record)

    summary_en = preset_summary_text(preset_a, lang="en")
    summary_zh = preset_summary_text(preset_a, lang="zh")
    assert all(tok in summary_en for tok in ("Base", "Tone", "Color", "Curve", "HSL", "Grading", "Detail", "Vignette", "has WB", "1 mask"))
    assert all(tok in summary_zh for tok in ("基础渲染", "影调", "色彩", "曲线", "混色器", "色彩分级", "细节", "暗角", "含白平衡", "含1个蒙版"))


def test_preset_store_atomic_persistence_isolation_and_error_handling(tmp_path: Path, monkeypatch):
    # Missing file and clear do not create directories.
    missing_store = PresetStore(tmp_path / "missing" / "presets.json")
    assert missing_store.load() == ()
    missing_store.clear()
    assert not missing_store.path.parent.exists()

    # Default location uses platform app_data_dir() (Windows: %LOCALAPPDATA%/PhotoCoach/presets.json).
    from photocoach import platform_support
    monkeypatch.setattr(platform_support, "current_platform", lambda platform=None: platform or "windows")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    default_store = PresetStore()
    assert default_store.path == tmp_path / "PhotoCoach" / "presets.json"
    assert default_store.load() == ()

    for bad_local in (None, "", "relative-dir"):
        if bad_local is None:
            monkeypatch.delenv("LOCALAPPDATA", raising=False)
        else:
            monkeypatch.setenv("LOCALAPPDATA", bad_local)
        with pytest.raises(PresetError) as caught:
            PresetStore()
        assert caught.value.code == "location"
        assert "relative-dir" not in str(caught.value)

    # macOS and POSIX resolve without LOCALAPPDATA.
    fake_home = tmp_path / "posix-home"
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(platform_support, "current_platform", lambda platform=None: platform or "darwin")
    assert PresetStore().path == fake_home / "Library" / "Application Support" / "PhotoCoach" / "presets.json"
    monkeypatch.setattr(platform_support, "current_platform", lambda platform=None: platform or "posix")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert PresetStore().path == tmp_path / "xdg" / "PhotoCoach" / "presets.json"
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert PresetStore().path == fake_home / ".local" / "share" / "PhotoCoach" / "presets.json"

    # Round-trip isolated from settings.json and ui_preferences.json.
    app_dir = tmp_path / "AppDir"
    settings_store = SettingsStore(app_dir / "settings.json")
    settings_store.save_panel_states({"detail": True})
    ui_before = settings_store.ui_preferences_path.read_bytes()

    preset_store = PresetStore(app_dir / "presets.json")
    preset, library = create_preset((), "Studio Warm", _rich_look_values())
    preset_store.save(library)
    assert settings_store.ui_preferences_path.read_bytes() == ui_before
    assert not settings_store.path.exists()
    doc = json.loads(preset_store.path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == PRESETS_SCHEMA_VERSION == 1
    assert preset_store.load() == library

    # Atomic replace failure preserves existing file and cleans up temp files without leaking path.
    before_bytes = preset_store.path.read_bytes()
    def fail_replace(*_args):
        raise PermissionError("secret-preset-folder")

    monkeypatch.setattr("photocoach.presets.os.replace", fail_replace)
    _, library2 = create_preset(library, "Second Look", EditValues(exposure_ev=0.3))
    with pytest.raises(PresetError) as save_err:
        preset_store.save(library2)
    assert save_err.value.code == "save"
    assert "secret-preset-folder" not in str(save_err.value)
    assert preset_store.path.read_bytes() == before_bytes
    assert [p.name for p in app_dir.iterdir() if p.name.startswith(".photocoach-presets-")] == []
    monkeypatch.undo()

    # Corrupt file is preserved as .damaged-* when saving a valid new library.
    corrupt_bytes = b'{"schema_version":1,"presets":"broken"}'
    preset_store.path.write_bytes(corrupt_bytes)
    with pytest.raises(PresetError):
        preset_store.load()
    preset_store.save(library)
    damaged_files = list(app_dir.glob("presets.json.damaged-*"))
    assert len(damaged_files) == 1
    assert damaged_files[0].read_bytes() == corrupt_bytes
    assert preset_store.load() == library

    preset_store.clear()
    assert not preset_store.path.exists()
    assert settings_store.ui_preferences_path.read_bytes() == ui_before


@pytest.mark.parametrize(
    "raw",
    [
        b'{"schema_version":2,"presets":[]}',
        b'{"schema_version":true,"presets":[]}',
        b'{"schema_version":1,"presets":{}}',
        b'{"schema_version":1,"extra":1,"presets":[]}',
        b'{"schema_version":1,"schema_version":1,"presets":[]}',
        b'{"schema_version":1,"presets":NaN}',
        b'[]',
        b'\xff',
        b'{' * 2000,
        b' ' * (MAX_PRESETS_BYTES + 1),
    ],
    ids=["bad_ver", "bool_ver", "obj_list", "extra_top", "dup", "nan", "array", "utf8", "nesting", "oversize"],
)
def test_parse_presets_rejects_invalid_or_oversized_payloads(raw: bytes):
    with pytest.raises(PresetError):
        parse_presets(raw)


def test_apply_preset_values_isolation_single_undo_and_schema15_project_roundtrip(tmp_path: Path):
    rich = _rich_look_values()
    preset, _ = create_preset((), "Warm Cinema", rich, preset_id="preset-cinema")

    target_current = EditValues(
        base_rendering="legacy_v1",
        exposure_ev=-0.2,
        raw_options=RawOptions("custom", (1.05, 1.0, 1.30)),
        composition=Composition((0.15, 0.2, 0.95, 0.95), 3.0),
        lens_corrections=LensCorrections(distortion=-24.0, vignetting_ev=0.5, ca_red=-30.0, ca_blue=28.0),
        local_gradients=(LinearGradient("target-mask", "Foreground", (0.5, 0.9), (0.5, 0.4), exposure_ev=0.4),),
        spots=(SpotRemoval("target-spot", (0.6, 0.6), (0.7, 0.6)),),
        goal="Keep crisp portrait crop",
    )

    merged_default = apply_preset_values(target_current, preset)
    assert merged_default.base_rendering == "natural_v1"
    assert merged_default.exposure_ev == 0.55
    assert merged_default.color_grading == rich.color_grading
    assert merged_default.detail == rich.detail
    # Photo-specific geometry, spots, goal, distortion, CA, WB, and masks are preserved by default.
    assert merged_default.composition == target_current.composition
    assert merged_default.spots == target_current.spots
    assert merged_default.goal == target_current.goal
    assert merged_default.raw_options == target_current.raw_options
    assert merged_default.local_gradients == target_current.local_gradients
    assert merged_default.lens_corrections == LensCorrections(
        distortion=-24.0,
        vignetting_ev=-0.45,
        ca_red=-30.0,
        ca_blue=28.0,
    )

    merged_with_opts = apply_preset_values(
        target_current,
        preset,
        include_white_balance=True,
        include_local_masks=True,
    )
    assert merged_with_opts.raw_options == rich.raw_options
    assert merged_with_opts.local_gradients == rich.local_gradients
    assert merged_with_opts.composition == target_current.composition
    assert merged_with_opts.spots == target_current.spots
    assert merged_with_opts.goal == target_current.goal

    # StateStore.apply_preset commits both single-field and multi-field presets in 1 Undo step under Schema 15.
    source = tmp_path / "portrait.ARW"
    source.write_bytes(b"readonly synthetic portrait raw bytes")
    photo_id = sha256_file(source)

    store = StateStore()
    store.activate(source, photo_id, base_rendering="legacy_v1")
    store.set_parameter("composition", target_current.composition)
    store.set_parameter("spots", target_current.spots)
    store.set_parameter("lens_corrections", target_current.lens_corrections)
    store.set_parameter("goal", target_current.goal)
    pre_preset_values = store.current.values
    pre_undo_len = len(store.undo_stack)

    # Multi-field apply commits as 1 Undo step.
    assert store.apply_preset("Warm Cinema", merged_default) is True
    assert store.current.values == merged_default
    assert len(store.undo_stack) == pre_undo_len + 1
    assert store.undo_stack[-1].label == "Apply preset: Warm Cinema"
    # No-op re-apply adds 0 revisions / undo entries.
    rev_after_apply = store.current.revision
    assert store.apply_preset("Warm Cinema", merged_default) is False
    assert store.current.revision == rev_after_apply

    # Single-field preset (e.g. only base_rendering differs) also commits cleanly in 1 Undo step.
    base_only_preset, _ = create_preset((), "Natural Base", EditValues(base_rendering="natural_v1"))
    store.undo()
    assert store.current.values == pre_preset_values
    store.redo()
    assert store.current.values == merged_default

    store2 = StateStore()
    store2.activate(source, photo_id, base_rendering="legacy_v1")
    base_merged = apply_preset_values(store2.current.values, base_only_preset)
    assert store2.apply_preset("Natural Base", base_merged) is True
    assert len(store2.undo_stack) == 1
    assert store2.undo_stack[-1].label == "Apply preset: Natural Base"

    # Full Schema 15 write_project / read_project audit replay roundtrip.
    project_path = tmp_path / "preset_audit.photocoach"
    doc = snapshot_project(store)
    assert doc["schema_version"] == SCHEMA_VERSION == 15
    assert doc["pipeline_version"] == EDIT_PIPELINE_VERSION == "phase1-sdr-srgb-v15"
    write_project(project_path, doc)
    restored = read_project(project_path)
    assert restored.current.values == merged_default
    assert [e.label for e in restored.undo_stack] == [e.label for e in store.undo_stack]
    restored.undo()
    assert restored.current.values == pre_preset_values


def test_preset_render_parity_against_manual_edits():
    h, w = 96, 128
    yy = np.linspace(0.05, 0.7, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.05, 0.7, w, dtype=np.float32)[None, :]
    r, g, b = np.broadcast_arrays(xx * 0.9 + 0.05, yy * 0.8 + 0.05, 0.25 + 0.3 * (1.0 - xx))
    linear = np.stack([r, g, b], axis=-1).astype(np.float32)

    target_base = EditValues(
        base_rendering="natural_v1",
        composition=Composition((0.05, 0.05, 0.95, 0.95), 2.0),
        lens_corrections=LensCorrections(distortion=10.0),
    )
    preset_values = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.5,
        contrast=0.25,
        highlights=-0.3,
        shadows=0.35,
        vibrance=0.2,
        color_grading=ColorGrading(shadows=ColorWheel(215.0, 0.4, -0.04), highlights=ColorWheel(35.0, 0.35, 0.0)),
        detail=DetailControls(sharpening=30.0, chroma_nr=15.0),
        lens_corrections=LensCorrections(vignetting_ev=-0.4),
    )
    preset, _ = create_preset((), "Warm Sunset", preset_values)
    applied = apply_preset_values(target_base, preset)

    baseline_px = quantize_srgb(render_photo(linear, target_base))
    preset_px = quantize_srgb(render_photo(linear, applied))
    manual_px = quantize_srgb(
        render_photo(
            linear,
            replace(
                preset_values,
                composition=target_base.composition,
                lens_corrections=LensCorrections(distortion=10.0, vignetting_ev=-0.4),
            ),
        )
    )
    assert np.array_equal(preset_px, manual_px)
    assert float(np.mean(np.abs(preset_px.astype(np.float32) - baseline_px.astype(np.float32)))) > 5.0

    roi_req = DetailRequest(1, (preset_px.shape[1], preset_px.shape[0]), (8, 8, preset_px.shape[1] - 8, preset_px.shape[0] - 8), 1, (w, h))
    roi_px = render_region(linear, applied, roi_req)
    assert np.array_equal(roi_px, preset_px[8:preset_px.shape[0] - 8, 8:preset_px.shape[1] - 8])


def test_main_window_cross_photo_preset_workflow_bilingual_focus_and_zero_jitter(window: MainWindow, tmp_path: Path, monkeypatch):
    app = QApplication.instance()
    assert window.findChildren(EditSlider) and len(window.findChildren(EditSlider)) == 40
    assert not window.presets_section.toggle.isChecked()
    assert window.presets_section.body.isHidden()

    # Photo A: configure look + photo-specific crop/spots/distortion/WB, save preset.
    photo_a = tmp_path / "photo_a.ARW"
    photo_a.write_bytes(b"readonly raw a")
    window.store.activate(photo_a, sha256_file(photo_a), base_rendering="natural_v1")
    window._set_controls(True)
    window._sync_controls()
    window.preview.configure_photo((6000, 4000))
    window.preview.display(np.full((400, 600, 3), 120, dtype=np.uint8))

    window.change_parameter("exposure_ev", 0.65, sync=True)
    window.change_parameter("contrast", 0.25, sync=True)
    window.change_parameter(
        "color_grading",
        ColorGrading(shadows=ColorWheel(210.0, 0.3, 0.0), highlights=ColorWheel(40.0, 0.3, 0.0)),
        sync=True,
    )
    window.change_parameter("composition", Composition((0.1, 0.1, 0.9, 0.9), 2.0), sync=True)

    rev_before_save = window.store.current.revision
    undo_before_save = len(window.store.undo_stack)
    window.presets_section.set_expanded(True)
    window.presets_panel.name_input.setText("Warm Editorial")
    window.presets_panel.save_button.click()
    app.processEvents()

    assert len(window._presets) == 1
    assert window.store.current.revision == rev_before_save
    assert len(window.store.undo_stack) == undo_before_save
    assert window.api_budget.attempts == window.coach.calls == 0
    assert window.preset_store.path.exists()
    assert window.presets_panel.count_label.text() == f"1 / {MAX_PRESETS}"

    # Hold `\` must NOT engage when typing inside preset name input.
    window.presets_panel.name_input.setFocus()
    app.processEvents()
    app.sendEvent(window.presets_panel.name_input, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier, "\\"))
    assert not window._hold_before

    # Switch to Photo B with its own crop, spots, distortion, CA, WB, and goal.
    photo_b = tmp_path / "photo_b.NEF"
    photo_b.write_bytes(b"readonly raw b")
    window.store.activate(photo_b, sha256_file(photo_b), base_rendering="legacy_v1")
    window._set_controls(True)
    window._sync_controls()
    target_comp = Composition((0.2, 0.15, 0.85, 0.9), -1.5)
    target_spots = (SpotRemoval("sb", (0.3, 0.4), (0.45, 0.4)),)
    target_lens = LensCorrections(distortion=-18.0, vignetting_ev=0.25, ca_red=15.0, ca_blue=-12.0)
    target_wb = RawOptions("custom", (1.15, 1.0, 0.92))
    target_goal = "Keep Photo B identity"
    window.store.set_parameter("composition", target_comp)
    window.store.set_parameter("spots", target_spots)
    window.store.set_parameter("lens_corrections", target_lens)
    window.store.set_parameter("raw_options", target_wb)
    window.store.set_parameter("goal", target_goal)
    window._sync_controls()
    window.preview.configure_photo((6000, 4000))
    window.preview.set_composition(target_comp, distortion=target_lens.distortion)
    window.preview.display(np.full((400, 600, 3), 120, dtype=np.uint8))

    # Apply while in Baseline comparison: returns to Edited, preserves viewport geometry & Photo B specifics.
    window.preview.actual_size()
    window.preview.pan(25, 15)
    view_before = (window.preview.center, window.preview.zoom)
    window.change_compare(True)
    assert window.store.current.compare_baseline

    undo_before_apply = len(window.store.undo_stack)
    window.presets_panel.apply_button.click()
    app.processEvents()

    cur = window.store.current
    assert not cur.compare_baseline
    assert (window.preview.center, window.preview.zoom) == view_before
    assert abs(cur.exposure_ev - 0.65) < 1e-9
    assert abs(cur.contrast - 0.25) < 1e-9
    assert cur.base_rendering == "natural_v1"
    assert cur.composition == target_comp
    assert cur.spots == target_spots
    assert cur.raw_options == target_wb
    assert cur.goal == target_goal
    assert cur.lens_corrections.distortion == -18.0
    assert cur.lens_corrections.ca_red == 15.0
    assert cur.lens_corrections.ca_blue == -12.0
    assert cur.lens_corrections.vignetting_ev == 0.0
    assert len(window.store.undo_stack) == undo_before_apply + 1
    assert "Apply preset: Warm Editorial" in window.history_list.item(window.history_list.count() - 1).text()

    # Single Undo reverts cleanly; Redo re-applies.
    window.undo()
    assert window.store.current.exposure_ev == 0.0
    assert window.store.current.base_rendering == "legacy_v1"
    window.redo()
    assert abs(window.store.current.exposure_ev - 0.65) < 1e-9

    # Bilingual EN -> ZH switch localizes section, panel, History label, and rename dialog.
    window.toggle_language()
    app.processEvents()
    assert window.presets_section.toggle.text() == "调色预设 Presets"
    assert window.presets_panel.save_button.text() == "保存"
    assert window.presets_panel.apply_button.text() == "应用"
    assert window.presets_panel.rename_button.text() == "重命名"
    assert window.presets_panel.delete_button.text() == "删除"
    assert window.presets_panel.include_wb_checkbox.text() == "应用白平衡"
    assert window.presets_panel.include_local_checkbox.text() == "应用局部蒙版"
    zh_history = [window.history_list.item(i).text() for i in range(window.history_list.count())]
    assert any("应用预设：Warm Editorial" in item for item in zh_history), zh_history

    dlg = PresetRenameDialog(window, "Warm Editorial", lang="zh")
    try:
        assert dlg.windowTitle() == "重命名调色预设"
        assert dlg.accessibleName() == "重命名调色预设"
        assert dlg.ok_button.text() == "保存"
        assert dlg.ok_button.accessibleName() == "保存调色预设名称"
        assert dlg.cancel_button.text() == "取消"
        assert dlg.cancel_button.accessibleName() == "取消重命名调色预设"
        dlg.show()
        app.processEvents()
        ordered = [dlg.name_input, dlg.ok_button, dlg.cancel_button]
        chain = []
        cur = dlg.name_input
        seen = set()
        while id(cur) not in seen and len(seen) < 40:
            seen.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(dlg) and cur.isEnabled():
                if cur in ordered:
                    chain.append(cur)
            cur = cur.nextInFocusChain()
        assert chain == ordered
        from PySide6.QtTest import QTest
        QTest.keyClick(dlg, Qt.Key.Key_Escape)
        app.processEvents()
        assert not dlg.isVisible()
    finally:
        dlg.close()
        dlg.deleteLater()

    # Rename & delete do not touch StateStore or API budget.
    rev_before_manage = window.store.current.revision
    pid = window._presets[0].id
    assert window.rename_look_preset(pid, "Golden Film") is not None
    assert window._presets[0].name == "Golden Film"
    assert window.store.current.revision == rev_before_manage

    # Layout anti-jitter & single-row PhotoToolbar in both EN and ZH at 1280x800 and 1920x1080.
    for size in ((1280, 800), (1920, 1080)):
        window.resize(*size)
        for lang in ("en", "zh"):
            window.set_language(lang)
            for _ in range(3):
                app.processEvents()
            assert not window.photo_toolbar.two_rows
            vp_w = window.edit_scroll.viewport().width()
            splitter_sizes = window.editor_splitter.sizes()
            window.presets_section.toggle.click()
            for _ in range(3):
                app.processEvents()
            assert window.edit_scroll.viewport().width() == vp_w
            assert window.editor_splitter.sizes() == splitter_sizes
            window.presets_section.toggle.click()
            for _ in range(3):
                app.processEvents()

    # Tab order places Presets toggle and controls visually between base_rendering and light_section.toggle.
    window.set_language("en")
    window.presets_section.set_expanded(True)
    app.processEvents()
    chain = []
    cur_w = window.base_rendering
    for _ in range(25):
        if (cur_w.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur_w.isVisibleTo(window) and cur_w.isEnabled():
            chain.append(cur_w)
        cur_w = cur_w.nextInFocusChain()
    expected = [
        window.base_rendering,
        window.presets_section.toggle,
        window.presets_panel.name_input,
        window.presets_panel.save_button,
        window.presets_panel.list_widget,
        window.presets_panel.include_wb_checkbox,
        window.presets_panel.include_local_checkbox,
        window.presets_panel.apply_button,
        window.presets_panel.rename_button,
        window.presets_panel.delete_button,
        window.presets_panel.import_button,
        window.presets_panel.export_button,
        window.light_section.toggle,
    ]
    indices = [chain.index(w) for w in expected]
    assert indices == sorted(indices)

    # Delete preset without changing edits; verify presets persist across new MainWindow & corrupt fallback preserves disk.
    assert window.delete_look_preset(pid) is not None
    assert len(window._presets) == 0
    assert window.save_look_preset("Saved Across Restart") is not None
    saved_path = window.preset_store.path
    assert window.api_budget.attempts == window.coach.calls == 0

    window2 = MainWindow(settings_store=SettingsStore(tmp_path / "PhotoCoach" / "settings.json"))
    try:
        assert [p.name for p in window2._presets] == ["Saved Across Restart"]
        assert window2.ui_settings_store.load_panel_states() == DEFAULT_PANEL_STATES
    finally:
        window2._close_approved = True
        window2.close()
        window2.deleteLater()
        app.processEvents()

    corrupt_bytes = b'{"schema_version":99,"presets":[]}'
    saved_path.write_bytes(corrupt_bytes)
    window3 = MainWindow(settings_store=SettingsStore(tmp_path / "PhotoCoach" / "settings.json"))
    try:
        assert window3._presets == ()
        assert window3._presets_load_error is True
        assert not window3.presets_panel.feedback_label.isHidden()
        assert "invalid" in window3.presets_panel.feedback_label.text().lower()
        assert saved_path.read_bytes() == corrupt_bytes
        window3.set_language("zh")
        assert "空列表" in window3.presets_panel.feedback_label.text()
    finally:
        window3._close_approved = True
        window3.close()
        window3.deleteLater()
        app.processEvents()


def test_presets_panel_no_photo_management_and_optional_wb_masks_apply(window: MainWindow, tmp_path: Path):
    app = QApplication.instance()
    # With no photo open: Save and Apply stay disabled; list, Rename, and Delete stay available once presets exist.
    assert not window.presets_panel.save_button.isEnabled()
    assert not window.presets_panel.apply_button.isEnabled()

    photo = tmp_path / "wb_mask_src.ARW"
    photo.write_bytes(b"readonly raw wb mask")
    window.store.activate(photo, sha256_file(photo), base_rendering="natural_v1")
    window._set_controls(True)
    window.store.set_parameter("raw_options", RawOptions("custom", (1.3, 1.0, 0.8)))
    window.store.set_parameter("local_gradients", (LinearGradient("m1", "Sky", (0.5, 0.0), (0.5, 0.5), exposure_ev=-0.5),))
    window._sync_controls()
    saved = window.save_look_preset("With WB And Sky")
    assert saved is not None

    # Simulate reopening window before opening any photo.
    window.presets_panel.set_photo_open(False)
    assert not window.presets_panel.save_button.isEnabled()
    assert not window.presets_panel.apply_button.isEnabled()
    assert window.presets_panel.rename_button.isEnabled()
    assert window.presets_panel.delete_button.isEnabled()
    assert window.rename_look_preset(saved.id, "Sky Preset") is not None

    # Open a second photo and explicitly opt into Apply WB + Apply masks.
    photo2 = tmp_path / "wb_mask_dst.NEF"
    photo2.write_bytes(b"readonly raw wb mask dst")
    window.store.activate(photo2, sha256_file(photo2), base_rendering="legacy_v1")
    window._set_controls(True)
    window._sync_controls()
    window.presets_panel.include_wb_checkbox.setChecked(True)
    window.presets_panel.include_local_checkbox.setChecked(True)
    window.presets_panel.apply_button.click()
    app.processEvents()
    assert window.store.current.raw_options == RawOptions("custom", (1.3, 1.0, 0.8))
    assert len(window.store.current.local_gradients) == 1
    assert window.store.current.local_gradients[0].name == "Sky"
    window.undo()
    assert window.store.current.raw_options == RawOptions()
    assert window.store.current.local_gradients == ()


def test_presets_adversarial_edge_cases_and_store_failures(window: MainWindow, tmp_path: Path, monkeypatch):
    app = QApplication.instance()

    # 1. PresetStore read/clear failure when presets.json is a directory (never leaks path, never recurses).
    dir_store = PresetStore(tmp_path / "dir_case" / "presets.json")
    dir_store.path.mkdir(parents=True)
    sentinel = dir_store.path / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    for fn, expected_code in ((dir_store.load, "read"), (dir_store.clear, "clear")):
        with pytest.raises(PresetError) as caught:
            fn()
        assert caught.value.code == expected_code
        assert "dir_case" not in str(caught.value)
    assert sentinel.read_text(encoding="utf-8") == "keep"

    # 2. Invalid presets passed to save() leave missing directories untouched, and oversized existing file is never clobbered.
    never_dir_store = PresetStore(tmp_path / "never_created" / "presets.json")
    with pytest.raises(PresetError, match="invalid"):
        never_dir_store.save("bad-type")  # type: ignore[arg-type]
    assert not never_dir_store.path.parent.exists()

    oversize_store = PresetStore(tmp_path / "oversized" / "presets.json")
    oversize_store.path.parent.mkdir(parents=True)
    oversize_bytes = b" " * (MAX_PRESETS_BYTES + 1)
    oversize_store.path.write_bytes(oversize_bytes)
    _, valid_lib = create_preset((), "Valid", EditValues(exposure_ev=0.2))
    with pytest.raises(PresetError) as oversize_err:
        oversize_store.save(valid_lib)
    assert oversize_err.value.code == "save"
    assert oversize_store.path.read_bytes() == oversize_bytes
    assert list(oversize_store.path.parent.iterdir()) == [oversize_store.path]

    # 3. parse_presets rejects > MAX_PRESETS early, bool/invalid EditValues, and strips tampered geometry/spots in from_dict.
    many_dicts = [
        EditPreset(f"id-{i}", f"P{i}", "2026-11-28T01:00:00+00:00", EditValues()).to_dict()
        for i in range(MAX_PRESETS + 1)
    ]
    with pytest.raises(PresetError):
        parse_presets(json.dumps({"schema_version": 1, "presets": many_dicts}).encode("utf-8"))

    bad_ev = _rich_look_values().to_dict()
    bad_ev["exposure_ev"] = True
    with pytest.raises(PresetError):
        parse_presets(
            json.dumps(
                {
                    "schema_version": 1,
                    "presets": [{"id": "p1", "name": "Bad", "created_utc": "2026-11-28T01:00:00+00:00", "values": bad_ev}],
                }
            ).encode("utf-8")
        )

    tampered_doc = {
        "schema_version": 1,
        "presets": [
            {
                "id": "p-tamper",
                "name": "Tampered",
                "created_utc": "2026-11-28T01:00:00+00:00",
                "values": _rich_look_values().to_dict(),
            }
        ],
    }
    parsed_tampered = parse_presets(json.dumps(tampered_doc).encode("utf-8"))
    assert parsed_tampered[0].values.composition == Composition()
    assert parsed_tampered[0].values.spots == ()
    assert parsed_tampered[0].values.goal == ""
    assert parsed_tampered[0].values.lens_corrections == LensCorrections(vignetting_ev=-0.45)

    # 4. Non-bool toggles rejected by apply_preset_values.
    with pytest.raises(ValueError):
        apply_preset_values(EditValues(), parsed_tampered[0], include_white_balance=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_preset_values(EditValues(), parsed_tampered[0], include_local_masks="yes")  # type: ignore[arg-type]

    # 5. RadialGradient + BrushMask round-trip cleanly in PresetStore.
    mixed_masks = EditValues(
        local_gradients=(
            RadialGradient("rg1", "Spot", (0.2, 0.2), (0.8, 0.8), exposure_ev=0.5, edge_aware=True),
            BrushMask("bm1", "Brush", exposure_ev=-0.3, strokes=(BrushStroke(((0.2, 0.3), (0.6, 0.7)), radius=0.05),)),
        )
    )
    _, mask_lib = create_preset((), "Mixed Masks", mixed_masks)
    mask_store = PresetStore(tmp_path / "masks_presets.json")
    mask_store.save(mask_lib)
    reloaded_masks = mask_store.load()
    assert reloaded_masks[0].values.local_gradients == mixed_masks.local_gradients

    # 6. Bilingual error formatting in Chinese and English.
    assert "同名预设" in format_preset_error(ValueError("Preset 'X' already exists."), lang="zh")
    assert "64" in format_preset_error(ValueError(f"At most {MAX_PRESETS} look presets are supported."), lang="zh")
    assert "保留" in format_preset_error(PresetError("save"), lang="zh")

    # 7. PresetRenameDialog rejects whitespace-only name inline without closing, accepts valid name.
    dlg = PresetRenameDialog(window, "Old Name", lang="zh")
    dlg.name_input.setText("   ")
    dlg.accept()
    assert not dlg.error_label.isHidden()
    assert "不能为空" in dlg.error_label.text()
    assert dlg.result() == 0
    dlg.name_input.setText("New Name")
    dlg.accept()
    assert dlg.result() == 1
    assert dlg.new_name() == "New Name"
    dlg.deleteLater()

    # 8. MainWindow: Split Wipe, Snapshot A/B, double-click apply, Enter at 64/64, save failure rollback, _exporting, 80-char name, status localization.
    src = tmp_path / "edge_photo.ARW"
    src.write_bytes(b"readonly raw edge")
    window.store.activate(src, sha256_file(src), base_rendering="legacy_v1")
    window._set_controls(True)
    window._sync_controls()
    window.preview.configure_photo((600, 400))
    window.preview.display(np.full((200, 300, 3), 100, dtype=np.uint8))

    # Populate 64 presets directly in store & reload to test 64/64 capacity + Enter feedback in ZH.
    fill = ()
    for i in range(MAX_PRESETS - 1):
        _, fill = create_preset(fill, f"Look {i:02d}", EditValues(exposure_ev=0.1))
    long_name = "W" * MAX_PRESET_NAME_LENGTH
    long_preset, fill = create_preset(fill, long_name, EditValues(exposure_ev=0.5, contrast=0.2))
    window.preset_store.save(fill)
    window._load_presets()
    window.presets_section.set_expanded(True)
    assert len(window._presets) == MAX_PRESETS
    assert window.presets_panel.count_label.text() == f"{MAX_PRESETS} / {MAX_PRESETS}"

    # Verify 80-char preset fits without horizontal scrollbar in EN & ZH.
    for lang in ("en", "zh"):
        window.set_language(lang)
        app.processEvents()
        assert window.edit_scroll.horizontalScrollBar().maximum() == 0

    # Pressing Return at 64/64 surfaces localized error feedback.
    window.presets_panel.name_input.setText("Overflow Name")
    window.presets_panel.name_input.returnPressed.emit()
    app.processEvents()
    assert not window.presets_panel.feedback_label.isHidden()
    assert str(MAX_PRESETS) in window.presets_panel.feedback_label.text()

    # Failed PresetStore.save on delete leaves window._presets and StateStore untouched.
    before_presets = window._presets
    monkeypatch.setattr(window.preset_store, "save", lambda *_: (_ for _ in ()).throw(PresetError("save")))
    assert window.delete_look_preset(long_preset.id) is None
    assert window._presets == before_presets
    assert not window.presets_panel.feedback_label.isHidden()
    monkeypatch.undo()

    # Snapshot A/B compare exited cleanly when double-clicking preset item, preserving notice timer.
    snap = window.store.save_snapshot("Checkpoint")
    window.change_compare_snapshot(snap.id)
    assert window.store.current.compare_snapshot == snap
    window.presets_panel.list_widget.setCurrentRow(MAX_PRESETS - 1)
    item = window.presets_panel.list_widget.currentItem()
    window.presets_panel.list_widget.itemDoubleClicked.emit(item)
    app.processEvents()
    assert window.store.current.compare_snapshot is None
    assert abs(window.store.current.exposure_ev - 0.5) < 1e-9
    assert "当前显示编辑效果" in window.view_notice.text() or "Showing edited photo" in window.view_notice.text()

    # Split Wipe stays active on preset apply and triggers compare reference refresh when base_rendering changed.
    window.undo()
    window.set_split_compare(True)
    assert window._split_compare
    ref_calls = []
    monkeypatch.setattr(window, "_request_compare_reference", lambda *a, **k: ref_calls.append(True))
    # Change preset to natural_v1 so base_rendering differs.
    nat_preset, nat_lib = create_preset(fill[:-1], "Natural", EditValues(base_rendering="natural_v1", contrast=0.3))
    window.preset_store.save(nat_lib)
    window._load_presets()
    assert window.apply_look_preset(nat_preset.id) is True
    assert window._split_compare and ref_calls

    # Live language toggle translates preset status text cleanly.
    window.set_language("en")
    window.save_look_preset("Bilingual Status") if False else None
    window.rename_look_preset(nat_preset.id, "Bilingual Renamed")
    assert "Renamed preset: Bilingual Renamed" in window.status.text()
    window.set_language("zh")
    assert "已重命名预设：Bilingual Renamed" in window.status.text()

    # Exporting freezes all preset controls (including Rename, Delete, Import, Export).
    window._freeze_output("Exporting")
    assert not window.presets_panel.isEnabled()
    assert not window.presets_panel.rename_button.isEnabled()
    assert not window.presets_panel.delete_button.isEnabled()
    assert not window.presets_panel.apply_button.isEnabled()
    assert not window.presets_panel.import_button.isEnabled()
    assert not window.presets_panel.export_button.isEnabled()
    window._exporting = False
    window._set_controls(True)
    assert (
        window.presets_panel.isEnabled()
        and window.presets_panel.rename_button.isEnabled()
        and not window.presets_panel.import_button.isEnabled()
        and window.presets_panel.export_button.isEnabled()
    )


def test_builtin_starter_presets_read_only_render_parity_and_schema15_roundtrip(tmp_path: Path):
    starters = builtin_presets()
    assert starters == BUILTIN_STARTER_PRESETS
    assert [p.id for p in starters] == [
        "builtin:warm_film",
        "builtin:crisp_editorial",
        "builtin:muted_matte",
        "builtin:high_contrast_bw",
        "builtin:cool_twilight",
    ]
    assert all(p.is_builtin and is_builtin_preset_id(p.id) for p in starters)
    assert all(p.values.composition == Composition() and p.values.spots == () and p.values.goal == "" for p in starters)
    assert all(p.values.raw_options == RawOptions() for p in starters)
    assert all(p.values.lens_corrections.distortion == 0.0 and p.values.lens_corrections.ca_red == 0.0 and p.values.lens_corrections.ca_blue == 0.0 for p in starters)

    for p in starters:
        assert preset_display_name(p, lang="en") == p.name
        zh_name = preset_display_name(p, lang="zh")
        assert zh_name != p.name
        assert localize_preset_name(p.name, lang="zh") == zh_name
        assert localize_preset_name(p.name, lang="en") == p.name
        assert preset_description(p, lang="en").strip()
        assert preset_description(p, lang="zh").strip()
        assert find_preset((), p.id, include_builtin=True) == p
        assert find_preset((), p.id, include_builtin=False) is None

    assert localize_preset_name("User Custom Look", lang="zh") == "User Custom Look"

    # Read-only guards across collection, store, create, rename, delete, and bundle serialization.
    with pytest.raises(ValueError, match="read-only"):
        validate_presets([starters[0]])
    with pytest.raises(ValueError, match="reserved built-in prefix"):
        create_preset((), "Hack", EditValues(), preset_id=f"{BUILTIN_PRESET_ID_PREFIX}custom")
    with pytest.raises(ValueError, match="read-only"):
        rename_preset((), starters[0].id, "Edited")
    with pytest.raises(ValueError, match="read-only"):
        delete_preset((), starters[0].id)
    with pytest.raises(PresetError, match="invalid"):
        PresetStore(tmp_path / "ro-presets.json").save([starters[0]])
    with pytest.raises(ValueError, match="read-only"):
        serialize_preset_bundle([starters[0]])
    assert "内置起步预设" in format_preset_error(ValueError("Built-in starter presets are read-only."), lang="zh")

    # Render parity & visual separation on a colorful synthetic RAW fixture.
    h, w = 96, 144
    yy = np.linspace(0.02, 0.85, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.02, 0.85, w, dtype=np.float32)[None, :]
    r = np.clip(0.18 + 0.55 * yy + 0.22 * np.sin(xx * 5.0), 0.01, 0.98)
    g = np.clip(0.15 + 0.45 * xx + 0.20 * (1.0 - yy), 0.01, 0.98)
    b = np.clip(0.65 * (1.0 - yy) + 0.15 * np.cos(xx * 4.0), 0.01, 0.98)
    linear = np.stack([r, g, b], axis=-1).astype(np.float32)

    rendered = {}
    for base_mode in ("legacy_v1", "natural_v1"):
        base_ev = EditValues(
            base_rendering=base_mode,
            composition=Composition((0.05, 0.05, 0.95, 0.95), 1.5),
            lens_corrections=LensCorrections(distortion=8.0, ca_red=12.0, ca_blue=-10.0),
            spots=(SpotRemoval("s1", (0.2, 0.3), (0.35, 0.3)),),
            goal="Keep target photo invariants",
        )
        base_px = quantize_srgb(render_photo(linear, base_ev))
        for p in starters:
            applied = apply_preset_values(base_ev, p)
            assert applied.composition == base_ev.composition
            assert applied.spots == base_ev.spots
            assert applied.goal == base_ev.goal
            assert applied.lens_corrections.distortion == 8.0
            assert applied.lens_corrections.ca_red == 12.0
            assert applied.lens_corrections.ca_blue == -10.0
            px = quantize_srgb(render_photo(linear, applied))
            roi_req = DetailRequest(1, (px.shape[1], px.shape[0]), (12, 12, px.shape[1] - 12, px.shape[0] - 12), 1, (w, h))
            roi_px = render_region(linear, applied, roi_req)
            assert np.array_equal(roi_px, px[12 : px.shape[0] - 12, 12 : px.shape[1] - 12])
            delta = float(np.mean(np.abs(px.astype(np.float32) - base_px.astype(np.float32))))
            assert delta > 5.0, f"{p.id} delta vs {base_mode} too subtle: {delta}"
            if p.id == "builtin:high_contrast_bw":
                f32_bw = render_photo(linear, applied)
                assert float(np.max(np.abs(f32_bw[..., 0] - f32_bw[..., 1]))) < 1e-5
                assert float(np.max(np.abs(f32_bw[..., 1] - f32_bw[..., 2]))) < 1e-5
                assert int(np.max(np.abs(px[..., 0].astype(np.int16) - px[..., 1].astype(np.int16)))) <= 1
                assert int(np.max(np.abs(px[..., 1].astype(np.int16) - px[..., 2].astype(np.int16)))) <= 1
            rendered[p.id] = px

    ids = list(rendered)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            pair_delta = float(np.mean(np.abs(rendered[ids[i]].astype(np.float32) - rendered[ids[j]].astype(np.float32))))
            assert pair_delta > 5.0, f"{ids[i]} vs {ids[j]} too similar: {pair_delta}"

    # Schema 15 StateStore + project round-trip for a built-in starter preset.
    src = tmp_path / "starter.ARW"
    src.write_bytes(b"readonly starter raw")
    store = StateStore()
    store.activate(src, sha256_file(src), base_rendering="legacy_v1")
    store.set_parameter("composition", Composition((0.1, 0.1, 0.9, 0.9), -1.0))
    pre_values = store.current.values
    merged = apply_preset_values(pre_values, starters[0])
    assert store.apply_preset(starters[0].name, merged, starter=True) is True
    assert store.undo_stack[-1].label == "Apply starter preset: Warm Film"

    proj_path = tmp_path / "starter_roundtrip.photocoach"
    doc = snapshot_project(store)
    assert doc["schema_version"] == SCHEMA_VERSION == 15
    assert doc["pipeline_version"] == EDIT_PIPELINE_VERSION == "phase1-sdr-srgb-v15"
    write_project(proj_path, doc)
    replayed = read_project(proj_path)
    assert replayed.current.values == merged
    replayed.undo()
    assert replayed.current.values == pre_values


def test_portable_preset_bundle_export_import_validation_and_collisions(tmp_path: Path, monkeypatch):
    p1, lib = create_preset((), "Sunset Glow", _rich_look_values(), preset_id="u-1", created_utc="2026-11-29T01:00:00+00:00")
    mask_vals = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.35,
        local_gradients=(
            RadialGradient("r1", "Center", (0.25, 0.25), (0.75, 0.75), exposure_ev=0.45, edge_aware=True),
            BrushMask("b1", "Paint", exposure_ev=-0.25, strokes=(BrushStroke(((0.2, 0.3), (0.5, 0.6)), radius=0.05),)),
        ),
    )
    p2, lib = create_preset(lib, "Mask Study", mask_vals, preset_id="u-2", created_utc="2026-11-29T01:05:00+00:00")

    bundle_path = tmp_path / "looks_bundle.json"
    written = export_preset_bundle(bundle_path, lib, exported_utc="2026-11-29T02:00:00+00:00")
    assert written == bundle_path.resolve()
    doc = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert doc["format"] == PRESET_BUNDLE_FORMAT
    assert doc["schema_version"] == PRESET_BUNDLE_SCHEMA_VERSION == 1
    assert len(doc["presets"]) == 2

    loaded = read_preset_bundle(bundle_path)
    assert loaded == lib

    # No-clobber export refuses existing file unless overwrite=True.
    with pytest.raises(PresetError) as exists_err:
        export_preset_bundle(bundle_path, lib[:1], overwrite=False)
    assert exists_err.value.code == "bundle_exists"
    assert read_preset_bundle(bundle_path) == lib

    export_preset_bundle(bundle_path, lib[:1], overwrite=True)
    assert len(read_preset_bundle(bundle_path)) == 1

    # Protected targets: .ARW/.NEF, active photo, internal presets.json, directory, ADS colon, trailing space/dot, missing dir, non-bool overwrite.
    raw_file = tmp_path / "source.ARW"
    raw_file.write_bytes(b"raw")
    presets_json = tmp_path / "presets.json"
    existing_dir = tmp_path / "bundle_dir.json"
    existing_dir.mkdir()
    for bad_dest, expected_code in (
        (raw_file, "bundle_raw"),
        (tmp_path / "shot.NEF", "bundle_raw"),
        (presets_json, "bundle_write"),
        (existing_dir, "bundle_write"),
        (tmp_path / "missing_dir" / "out.json", "bundle_write"),
        (tmp_path / "bad:stream.json", "bundle_write"),
        (tmp_path / "trailing_space.json ", "bundle_write"),
        (tmp_path / "trailing_dot.json.", "bundle_write"),
    ):
        with pytest.raises(PresetError) as caught:
            export_preset_bundle(bad_dest, lib, forbidden_paths=(raw_file, presets_json), overwrite=True)
        assert caught.value.code == expected_code
        assert str(tmp_path) not in str(caught.value)

    with pytest.raises(ValueError, match="boolean"):
        export_preset_bundle(tmp_path / "other.json", lib, overwrite="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="At least one"):
        export_preset_bundle(tmp_path / "empty.json", ())

    # Failed atomic write leaves existing file untouched and path private.
    def fail_replace(*_args):
        raise PermissionError("secret-export-dir")

    monkeypatch.setattr("photocoach.safe_io.os.replace", fail_replace)
    with pytest.raises(PresetError) as write_err:
        export_preset_bundle(bundle_path, lib, overwrite=True)
    assert write_err.value.code == "bundle_write"
    assert "secret-export-dir" not in str(write_err.value)
    monkeypatch.undo()

    # Read errors on missing file or directory stay path-free.
    with pytest.raises(PresetError) as read_err:
        read_preset_bundle(tmp_path / "missing_secret_bundle.json")
    assert read_err.value.code == "bundle_read"
    assert "missing_secret_bundle" not in str(read_err.value)

    # Validation & sanitization of malformed or tampered bundles.
    valid_item = p1.to_dict()
    valid_doc = {
        "format": PRESET_BUNDLE_FORMAT,
        "schema_version": 1,
        "exported_utc": "2026-11-29T02:00:00+00:00",
        "presets": [valid_item],
    }
    bad_payloads = [
        b"[]",
        b"\xff",
        b"{" * 2000,
        b" " * (MAX_PRESET_BUNDLE_BYTES + 1),
        json.dumps({**valid_doc, "format": "wrong"}).encode("utf-8"),
        json.dumps({**valid_doc, "schema_version": 2}).encode("utf-8"),
        json.dumps({**valid_doc, "schema_version": True}).encode("utf-8"),
        json.dumps({**valid_doc, "extra": 1}).encode("utf-8"),
        json.dumps({**valid_doc, "presets": []}).encode("utf-8"),
        json.dumps({**valid_doc, "exported_utc": "not-a-date"}).encode("utf-8"),
        b'{"format":"photocoach-preset-bundle","format":"photocoach-preset-bundle","schema_version":1,"exported_utc":"2026-11-29T02:00:00+00:00","presets":[' + json.dumps(valid_item).encode("utf-8") + b"]}",
        b'{"format":"photocoach-preset-bundle","schema_version":1,"exported_utc":"2026-11-29T02:00:00+00:00","presets":[{"id":"x","name":"n","created_utc":"2026-11-29T02:00:00+00:00","values":{"exposure_ev":NaN}}]}',
        b'{"format":"photocoach-preset-bundle","schema_version":1,"exported_utc":"2026-11-29T02:00:00+00:00","presets":[{"id":"x","name":"n","created_utc":"2026-11-29T02:00:00+00:00","values":{"exposure_ev":Infinity}}]}',
        b'{"format":"photocoach-preset-bundle","schema_version":1,"exported_utc":"2026-11-29T02:00:00+00:00","presets":[{"id":"x","name":"n","created_utc":"2026-11-29T02:00:00+00:00","values":{"exposure_ev":-Infinity}}]}',
        json.dumps({**valid_doc, "presets": [{**valid_item, "id": "dup"}, {**valid_item, "id": "dup", "name": "Other"}]}).encode("utf-8"),
        json.dumps({**valid_doc, "presets": [{**valid_item, "id": "i1", "name": "Same"}, {**valid_item, "id": "i2", "name": "same"}]}).encode("utf-8"),
        json.dumps({**valid_doc, "presets": [{**valid_item, "id": "builtin:warm_film"}]}).encode("utf-8"),
        json.dumps(
            {
                **valid_doc,
                "presets": [
                    EditPreset(f"i{i}", f"N{i}", "2026-11-29T02:00:00+00:00", EditValues()).to_dict()
                    for i in range(MAX_PRESETS + 1)
                ],
            }
        ).encode("utf-8"),
    ]
    for raw_bad in bad_payloads:
        with pytest.raises(PresetError) as bundle_err:
            parse_preset_bundle(raw_bad)
        assert bundle_err.value.code == "bundle_invalid"

    # Tampered geometry/spots/goal/distortion/CA inside a bundle are stripped on parse.
    tampered_bundle = dict(valid_doc)
    tampered_bundle["presets"] = [{**valid_item, "values": _rich_look_values().to_dict()}]
    parsed_clean = parse_preset_bundle(json.dumps(tampered_bundle).encode("utf-8"))
    assert parsed_clean[0].values.composition == Composition()
    assert parsed_clean[0].values.spots == ()
    assert parsed_clean[0].values.goal == ""
    assert parsed_clean[0].values.lens_corrections == LensCorrections(vignetting_ev=-0.45)

    # Duplicate-name auto-numbering + 80-char clamp (incl. space-boundary trim) + fresh UUIDs + exact capacity boundary.
    used = {"warm film", "warm film (2)"}
    assert resolve_unique_preset_name("  WARM FILM  ", used) == "WARM FILM (3)"
    long_name = "L" * MAX_PRESET_NAME_LENGTH
    resolved_long = resolve_unique_preset_name(long_name, {long_name.casefold()})
    assert len(resolved_long) == MAX_PRESET_NAME_LENGTH and resolved_long.endswith(" (2)")
    resolved_long_3 = resolve_unique_preset_name(long_name, {long_name.casefold(), resolved_long.casefold()})
    assert len(resolved_long_3) == MAX_PRESET_NAME_LENGTH and resolved_long_3.endswith(" (3)")
    spaced_long = ("A" * 75) + "   xy"
    resolved_spaced = resolve_unique_preset_name(spaced_long, {spaced_long.casefold()})
    assert resolved_spaced == ("A" * 75) + " (2)" and len(resolved_spaced) <= MAX_PRESET_NAME_LENGTH

    import_res = merge_imported_presets(lib, lib)
    assert isinstance(import_res, PresetImportResult)
    assert len(import_res.imported) == 2 and len(import_res.updated) == 4
    assert {p.id for p in import_res.imported}.isdisjoint({p.id for p in lib})
    assert import_res.renamed == (("Sunset Glow", "Sunset Glow (2)"), ("Mask Study", "Mask Study (2)"))

    lib_50 = ()
    for idx in range(50):
        _, lib_50 = create_preset(lib_50, f"Base {idx}", EditValues())
    batch_14 = tuple(create_preset((), f"In {idx}", EditValues())[0] for idx in range(14))
    batch_15 = tuple(create_preset((), f"In {idx}", EditValues())[0] for idx in range(15))
    exact_cap = merge_imported_presets(lib_50, batch_14)
    assert len(exact_cap.updated) == MAX_PRESETS
    with pytest.raises(ValueError, match="only 14 of 64 slots remain"):
        merge_imported_presets(lib_50, batch_15)

    assert "无效" in format_preset_error(PresetError("bundle_invalid"), lang="zh")
    assert "RAW" in format_preset_error(PresetError("bundle_raw"), lang="zh")
    assert "已存在" in format_preset_error(PresetError("bundle_exists"), lang="zh")


def test_main_window_builtin_starters_and_portable_bundle_ui(window: MainWindow, tmp_path: Path, monkeypatch):
    app = QApplication.instance()
    starters = builtin_presets()

    # Fresh startup: 0 / 64 user count, 5 built-ins + 1 non-selectable header, Rename/Delete/Export disabled, Import enabled.
    assert window._presets == ()
    assert window.presets_panel.count_label.text() == f"0 / {MAX_PRESETS}"
    assert window.presets_panel.list_widget.count() == 1 + len(starters)
    header_item = window.presets_panel.list_widget.item(0)
    assert header_item.flags() == Qt.ItemFlag.NoItemFlags
    assert window.presets_panel.selected_preset() == starters[0]
    assert not window.presets_panel.rename_button.isEnabled()
    assert not window.presets_panel.delete_button.isEnabled()
    assert not window.presets_panel.export_button.isEnabled()
    assert window.presets_panel.import_button.isEnabled()
    assert not window.presets_panel.apply_button.isEnabled()

    # Open synthetic photo and apply a built-in starter look (High-Contrast B&W).
    photo = tmp_path / "starter_ui.ARW"
    photo.write_bytes(b"readonly raw starter ui")
    window.store.activate(photo, sha256_file(photo), base_rendering="legacy_v1")
    window._set_controls(True)
    window._sync_controls()
    window.preview.configure_photo((600, 400))
    window.preview.display(np.full((200, 300, 3), 128, dtype=np.uint8))

    window.presets_section.set_expanded(True)
    app.processEvents()
    assert window.presets_panel.apply_button.isEnabled()

    # Double-clicking the non-selectable header is a safe no-op.
    rev_before = window.store.current.revision
    window.presets_panel.list_widget.itemDoubleClicked.emit(header_item)
    assert window.store.current.revision == rev_before

    # Select High-Contrast B&W (row 1 + 3 = 4) and apply via Apply button.
    bw_row = 1 + next(i for i, p in enumerate(starters) if p.id == "builtin:high_contrast_bw")
    window.presets_panel.list_widget.setCurrentRow(bw_row)
    app.processEvents()
    assert "Built-in starter" in window.presets_panel.detail_label.text()
    assert not window.presets_panel.rename_button.isEnabled()
    assert not window.presets_panel.delete_button.isEnabled()

    window.presets_panel.apply_button.click()
    app.processEvents()
    assert window.store.current.saturation == 0.0
    assert "Applied starter preset: High-Contrast B&W" in window.status.text()
    assert any("Apply starter preset: High-Contrast B&W" in window.history_list.item(i).text() for i in range(window.history_list.count()))

    # Built-in read-only rename/delete guards never open dialog or mutate disk/state.
    called_dialog = []
    monkeypatch.setattr("photocoach.presets_ui.PresetRenameDialog.exec", lambda *_: called_dialog.append(True))
    window._prompt_rename_look_preset("builtin:warm_film")
    assert called_dialog == []
    assert window.delete_look_preset("builtin:warm_film") is None
    assert "read-only" in window.presets_panel.feedback_label.text().lower()

    # Toggle ZH: built-in list badges, header, buttons, feedback, status, and History localize live.
    window.toggle_language()
    app.processEvents()
    assert window.presets_panel.import_button.text() == "导入…"
    assert window.presets_panel.export_button.text() == "导出…"
    assert "[内置] 高反差黑白" == window.presets_panel.list_widget.item(bw_row).text()
    assert "内置起步预设" in window.presets_panel.list_widget.item(0).text()
    assert "只读" in window.presets_panel.feedback_label.text()
    assert any("应用内置预设：高反差黑白" in window.history_list.item(i).text() for i in range(window.history_list.count()))
    assert window.edit_scroll.horizontalScrollBar().maximum() == 0

    # Save a user preset, export portable bundle via choose_export_preset_bundle (auto-.json + overwrite guard + RAW refusal), then import back.
    window.set_language("en")
    window.presets_panel.name_input.setText("Studio Gold")
    window.presets_panel.save_button.click()
    app.processEvents()
    assert len(window._presets) == 1
    assert window.presets_panel.export_button.isEnabled()
    assert window.presets_panel.list_widget.count() == 1 + 1 + len(starters)

    export_base = tmp_path / "my_looks"  # No suffix -> auto-appends .json
    monkeypatch.setattr(
        "photocoach.app.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(export_base), "PhotoCoach preset bundle (*.json)"),
    )
    rev_before_xfer = window.store.current.revision
    written = window.choose_export_preset_bundle()
    assert written == (tmp_path / "my_looks.json").resolve()
    assert window.store.current.revision == rev_before_xfer
    assert window.api_budget.attempts == window.coach.calls == 0

    # Existing file triggers overwrite prompt: No cancels cleanly, Yes replaces.
    monkeypatch.setattr("photocoach.app.QMessageBox.question", lambda *a, **k: QMessageBox.StandardButton.No)
    assert window.choose_export_preset_bundle() is None
    monkeypatch.setattr("photocoach.app.QMessageBox.question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    assert window.choose_export_preset_bundle() == written

    # Protected RAW target is rejected immediately without overwrite prompt.
    asked_raw = []
    monkeypatch.setattr(
        "photocoach.app.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(photo), "PhotoCoach preset bundle (*.json)"),
    )
    monkeypatch.setattr("photocoach.app.QMessageBox.question", lambda *a, **k: asked_raw.append(True))
    assert window.choose_export_preset_bundle() is None
    assert asked_raw == []
    assert "read-only" in window.presets_panel.feedback_label.text().lower()

    # Import the exported bundle back -> auto-renames "Studio Gold" to "Studio Gold (2)", preserves original, zero StateStore edits.
    monkeypatch.setattr(
        "photocoach.app.QFileDialog.getOpenFileName",
        lambda *a, **k: (str(written), "PhotoCoach preset bundle (*.json)"),
    )
    imported = window.choose_import_preset_bundle()
    assert imported is not None
    assert [p.name for p in window._presets] == ["Studio Gold", "Studio Gold (2)"]
    assert window.presets_panel.count_label.text() == f"2 / {MAX_PRESETS}"
    assert "1 auto-renamed" in window.presets_panel.feedback_label.text()
    assert window.store.current.revision == rev_before_xfer
    assert window.api_budget.attempts == window.coach.calls == 0

    window.set_language("zh")
    app.processEvents()
    assert "已自动编号" in window.presets_panel.feedback_label.text()
    assert "已自动编号" in window.status.text()
    assert window.edit_scroll.horizontalScrollBar().maximum() == 0

    # Verify single Undo reverts built-in starter application cleanly.
    window.undo()
    assert window.store.current.saturation == 1.0

    # Corrupt presets.json recovers cleanly on import while preserving .damaged-* backup.
    corrupt_bytes = b'{"schema_version":99,"presets":[]}'
    window.preset_store.path.write_bytes(corrupt_bytes)
    window._load_presets()
    assert window._presets_load_error is True
    recovered = window.import_look_preset_bundle(written)
    assert recovered is not None
    assert window._presets_load_error is False
    assert len(list(window.preset_store.path.parent.glob("presets.json.damaged-*"))) == 1
    assert [p.name for p in window._presets] == ["Studio Gold"]

    # At 64/64 capacity, import_button disables and direct import fails atomically.
    full_lib = window._presets
    for i in range(MAX_PRESETS - len(full_lib)):
        _, full_lib = create_preset(full_lib, f"Cap {i:02d}", EditValues())
    window.preset_store.save(full_lib)
    window._load_presets()
    assert len(window._presets) == MAX_PRESETS
    assert not window.presets_panel.import_button.isEnabled()
    assert window.import_look_preset_bundle(written) is None
    assert len(window._presets) == MAX_PRESETS

    # Custom user preset literally named "Warm Film" preserves verbatim name in ZH History & status (never misattributed as starter).
    window.delete_look_preset(window._presets[-1].id)
    window.set_language("en")
    custom_warm = window.save_look_preset("Warm Film")
    assert custom_warm is not None
    window.change_parameter("exposure_ev", 0.9, sync=True)
    window.apply_look_preset(custom_warm.id)
    window.set_language("zh")
    app.processEvents()
    assert "已应用预设：Warm Film" in window.status.text()
    assert any("应用预设：Warm Film" in window.history_list.item(i).text() for i in range(window.history_list.count()))

    # Keyboard Up/Down navigation inside list_widget skips the non-selectable header row.
    from PySide6.QtTest import QTest
    user_last_row = len(window._presets) - 1
    window.presets_panel.list_widget.setCurrentRow(user_last_row)
    window.presets_panel.list_widget.setFocus()
    QTest.keyClick(window.presets_panel.list_widget, Qt.Key.Key_Down)
    app.processEvents()
    assert window.presets_panel.list_widget.currentRow() == user_last_row + 2
    assert window.presets_panel.selected_preset_id() == starters[0].id
    QTest.keyClick(window.presets_panel.list_widget, Qt.Key.Key_Up)
    app.processEvents()
    assert window.presets_panel.list_widget.currentRow() == user_last_row

    # Failed export/import leaves _last_preset_dir unchanged, and trailing-space target never shows overwrite dialog.
    saved_dir = window._last_preset_dir
    window.import_look_preset_bundle(tmp_path / "bad_sub" / "missing.json")
    assert window._last_preset_dir == saved_dir
    asked_trailing = []
    monkeypatch.setattr(
        "photocoach.app.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(tmp_path / "my_looks.json "), "PhotoCoach preset bundle (*.json)"),
    )
    monkeypatch.setattr("photocoach.app.QMessageBox.question", lambda *a, **k: asked_trailing.append(True))
    assert window.choose_export_preset_bundle() is None
    assert asked_trailing == []

    # _exporting becoming True while QFileDialog is open cancels cleanly before writing.
    race_dest = tmp_path / "race_out.json"
    def race_save(*_a, **_k):
        window._exporting = True
        return (str(race_dest), "PhotoCoach preset bundle (*.json)")
    monkeypatch.setattr("photocoach.app.QFileDialog.getSaveFileName", race_save)
    assert window.choose_export_preset_bundle() is None
    assert not race_dest.exists()
    window._exporting = False


