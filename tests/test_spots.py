"""Non-destructive circular spot removal (heal/clone): strip/ROI parity, Schema 13 migration, and canvas UI."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photocoach.adjustments import render_edit, render_photo
from photocoach.app import MainWindow, PreviewEngine, display_render_spec
from photocoach.coach import MockCoach, build_request
from photocoach.coach_view import related_control
from photocoach.composition import Composition, sample_composition
from photocoach.detail import DetailControls
from photocoach.gradients import BrushMask, BrushStroke, LinearGradient, RadialGradient, RenderGeometry
from photocoach.histogram import sampled_histogram
from photocoach.i18n import apply_workspace_language
from photocoach.imaging import DecodedPhoto, RawOptions, quantize_srgb
from photocoach.lens import LensCorrections
from photocoach.preview import DetailRequest, render_region
from photocoach.project import (
    SCHEMA_VERSION,
    read_project,
    snapshot_project,
    upgrade_project,
    validate_project,
    write_project,
)
from photocoach.safe_io import sha256_file
from photocoach.settings import SettingsStore
from photocoach.spots import (
    DEFAULT_SPOT_FEATHER,
    DEFAULT_SPOT_OPACITY,
    DEFAULT_SPOT_RADIUS,
    MAX_SPOT_RADIUS,
    MAX_SPOTS,
    MIN_SPOT_RADIUS,
    SpotRemoval,
    apply_spots,
    suggest_spot_source,
)
from photocoach.state import EDIT_PIPELINE_VERSION, EditState, EditValues, StateStore


def _spot(**fields) -> SpotRemoval:
    defaults = dict(
        id="s1",
        target=(0.35, 0.40),
        source=(0.55, 0.40),
        radius=0.05,
        feather=0.5,
        mode="heal",
        opacity=1.0,
        enabled=True,
    )
    defaults.update(fields)
    return SpotRemoval(**defaults)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": ""},
        {"id": "bad id!"},
        {"target": (0.5,)},
        {"target": (-0.01, 0.5)},
        {"target": (0.5, 1.01)},
        {"target": (float("nan"), 0.5)},
        {"target": (True, 0.5)},
        {"source": (0.5,)},
        {"source": (-0.1, 0.5)},
        {"source": (1.1, 0.5)},
        {"source": (0.5, False)},
        {"radius": MIN_SPOT_RADIUS * 0.5},
        {"radius": MAX_SPOT_RADIUS + 0.01},
        {"radius": True},
        {"feather": -0.01},
        {"feather": 1.01},
        {"feather": False},
        {"mode": "airbrush"},
        {"mode": 1},
        {"opacity": -0.05},
        {"opacity": 1.05},
        {"opacity": True},
        {"enabled": 1},
    ],
)
def test_spot_validation_rejects_invalid_inputs(kwargs):
    params = dict(
        id="spot1",
        target=(0.3, 0.4),
        source=(0.5, 0.4),
        radius=DEFAULT_SPOT_RADIUS,
        feather=DEFAULT_SPOT_FEATHER,
        mode="heal",
        opacity=DEFAULT_SPOT_OPACITY,
        enabled=True,
    )
    params.update(kwargs)
    with pytest.raises(ValueError):
        SpotRemoval(**params)


def test_spot_caps_duplicate_ids_and_roundtrip():
    s = _spot(mode="clone", opacity=0.75, feather=0.25)
    serialized = s.to_dict()
    assert SpotRemoval.from_dict(serialized) == s
    assert EditValues.from_dict(EditValues(spots=(s,)).to_dict()).spots == (s,)

    bad = dict(serialized, extra=1)
    with pytest.raises(ValueError):
        SpotRemoval.from_dict(bad)

    bad_list = dict(serialized, target=(0.3, 0.4))
    with pytest.raises(ValueError):
        SpotRemoval.from_dict(bad_list)

    many = tuple(_spot(id=f"s{i}", target=(0.1 + 0.01 * i, 0.5)) for i in range(MAX_SPOTS))
    assert len(EditValues(spots=many).spots) == MAX_SPOTS
    with pytest.raises(ValueError):
        EditValues(spots=(*many, _spot(id="extra")))

    with pytest.raises(ValueError):
        EditValues(spots=(_spot(id="dup"), _spot(id="dup", target=(0.6, 0.6))))


@pytest.mark.parametrize(
    "target",
    [(0.5, 0.5), (0.02, 0.02), (0.98, 0.02), (0.02, 0.98), (0.98, 0.98)],
)
def test_suggest_spot_source_is_deterministic_clean_and_bounded(target):
    s1 = suggest_spot_source(target, DEFAULT_SPOT_RADIUS, (600, 400))
    s2 = suggest_spot_source(target, DEFAULT_SPOT_RADIUS, (600, 400))
    assert s1 == s2
    assert 0.0 <= s1[0] <= 1.0 and 0.0 <= s1[1] <= 1.0
    assert s1 != target


@pytest.mark.parametrize("mode", ["empty", "disabled", "zero_opacity"])
def test_spot_idle_bypass_is_bit_exact(mode):
    linear = np.random.default_rng(17).uniform(0.02, 0.85, (148, 213, 3)).astype(np.float32)
    linear.setflags(write=False)
    base = EditValues(exposure_ev=0.1, contrast=0.15)
    if mode == "empty":
        spots = ()
    elif mode == "disabled":
        spots = (_spot(enabled=False, opacity=1.0),)
    else:
        spots = (_spot(enabled=True, opacity=0.0),)

    a = render_edit(linear, base)
    b = render_edit(linear, replace(base, spots=spots))
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))

    geom = RenderGeometry.full((213, 148), Composition(), (213, 148))
    assert apply_spots(linear, spots, geom, linear) is linear


def test_heal_matches_target_luminance_and_gradient_better_than_clone():
    # Vertical sky gradient from dark (top) to bright (bottom), plus a dark sensor dust speck.
    h, w = 240, 320
    y_ramp = np.linspace(0.18, 0.52, h, dtype=np.float32)[:, None, None]
    clean = np.broadcast_to(y_ramp, (h, w, 3)).copy()
    # Add subtle uniform texture so source/target texture transfers meaningfully.
    noise = np.random.default_rng(9).normal(0.0, 0.004, (h, w, 3)).astype(np.float32)
    clean = np.clip(clean + noise, 0.02, 0.95)

    # Place a dark dust blob near (0.5, 0.72) where sky is brighter (~0.42),
    # and sample source from (0.5, 0.25) where sky is much darker (~0.26).
    yy, xx = np.ogrid[:h, :w]
    tx, ty = int(0.5 * w), int(0.72 * h)
    r_px = 0.06 * min(w, h)
    dust_mask = (xx - tx) ** 2 + (yy - ty) ** 2 <= (r_px * 0.65) ** 2
    dirty = clean.copy()
    dirty[dust_mask] = 0.03
    dirty.setflags(write=False)

    heal_spot = SpotRemoval("h1", target=(0.5, 0.72), source=(0.5, 0.25), radius=0.06, feather=0.5, mode="heal")
    clone_spot = replace(heal_spot, mode="clone")
    half_spot = replace(heal_spot, opacity=0.5)

    geom = RenderGeometry.full((w, h), Composition(), (w, h))
    healed = apply_spots(dirty, (heal_spot,), geom, dirty)
    cloned = apply_spots(dirty, (clone_spot,), geom, dirty)
    half_healed = apply_spots(dirty, (half_spot,), geom, dirty)

    assert np.isfinite(healed).all() and np.isfinite(cloned).all()
    # Dust center should be lifted close to clean target sky (~0.42).
    assert abs(float(healed[ty, tx].mean()) - float(clean[ty, tx].mean())) < 0.03
    # Clone transfers the darker top sky (~0.26) directly, leaving a strong brightness mismatch.
    assert abs(float(cloned[ty, tx].mean()) - float(clean[ty, tx].mean())) > 0.12
    # Healed seam error inside the spot vs clean reference is far lower than clone.
    disc = (xx - tx) ** 2 + (yy - ty) ** 2 <= r_px ** 2
    heal_err = float(np.abs(healed[disc] - clean[disc]).mean())
    clone_err = float(np.abs(cloned[disc] - clean[disc]).mean())
    assert heal_err < clone_err * 0.25
    # Partial opacity blends smoothly halfway between dirty and full heal.
    assert np.allclose(half_healed[ty, tx], 0.5 * dirty[ty, tx] + 0.5 * healed[ty, tx], atol=1e-5)


@pytest.mark.parametrize("angle", [0.0, 4.5, -6.0])
@pytest.mark.parametrize("distortion", [0.0, -25.0, 20.0])
def test_spot_strip_and_roi_8bit_16bit_exact_with_crop_angle_distortion_detail(angle, distortion):
    linear = np.random.default_rng(77).uniform(0.03, 0.85, (289, 413, 3)).astype(np.float32)
    # Inject visible dust spots.
    linear[130:144, 190:204] = 0.02
    linear[160:172, 230:242] = 0.92
    original = linear.copy()
    linear.setflags(write=False)

    # Spot 1's source (0.08, 0.10) intentionally lies OUTSIDE the cropped ROI rect!
    spots = (
        SpotRemoval("s1", target=(0.48, 0.47), source=(0.08, 0.10), radius=0.05, feather=0.5, mode="heal", opacity=1.0),
        SpotRemoval("s2", target=(0.57, 0.57), source=(0.82, 0.80), radius=0.04, feather=0.35, mode="clone", opacity=0.85),
    )
    values = EditValues(
        base_rendering="natural_v1",
        exposure_ev=0.15,
        composition=Composition((0.12, 0.12, 0.88, 0.88), angle),
        lens_corrections=LensCorrections(distortion=distortion, vignetting_ev=0.35),
        detail=DetailControls(sharpening=35.0, masking=10.0, luminance_nr=10.0, chroma_nr=20.0),
        spots=spots,
    )

    full = render_photo(linear, values)
    size = (full.shape[1], full.shape[0])
    rect = (15, 21, size[0] - 13, size[1] - 17)
    roi_1 = render_region(linear, values, DetailRequest(0, size, rect, 1), workers=1)
    roi_4 = render_region(linear, values, DetailRequest(0, size, rect, 1), workers=4)
    assert np.array_equal(roi_1, roi_4)
    assert np.array_equal(roi_1, quantize_srgb(full)[rect[1] : rect[3], rect[0] : rect[2]])

    # Without detail active, verify direct 16-bit ROI equivalence against full render_photo.
    no_detail = replace(values, detail=DetailControls())
    full_nd = render_photo(linear, no_detail)
    geom = RenderGeometry((413, 289), no_detail.composition, rect, (rect[2] - rect[0], rect[3] - rect[1]), distortion)
    sampled = sample_composition(linear, no_detail.composition, rect=rect, distortion=distortion)
    roi_float = render_edit(sampled, no_detail, geometry=geom, source_linear=linear)
    assert np.array_equal(
        quantize_srgb(roi_float, bits=16),
        quantize_srgb(full_nd, bits=16)[rect[1] : rect[3], rect[0] : rect[2]],
    )
    assert np.array_equal(linear, original) and np.isfinite(full).all()


def test_spots_histogram_baseline_and_ai_preview_isolation(monkeypatch):
    linear = np.full((64, 96, 3), 0.35, dtype=np.float32)
    linear[20:44, 36:60] = 0.01  # large dark spot
    linear.setflags(write=False)

    spot = SpotRemoval("s1", target=(0.5, 0.5), source=(0.15, 0.2), radius=0.14, feather=0.3, mode="heal")
    values = EditValues(spots=(spot,))

    hist_base = sampled_histogram(linear, EditValues())
    hist_healed = sampled_histogram(linear, values)
    assert hist_healed["rgb"] != hist_base["rgb"]

    # Baseline view ignores spots while Edited shows them.
    state = EditState("a", Path("test.ARW"), "sess", revision=1, compare_baseline=True, spots=(spot,))
    _, baseline_vals = display_render_spec(state)
    assert baseline_vals.spots == ()
    _, edited_vals = display_render_spec(replace(state, compare_baseline=False))
    assert edited_vals.spots == (spot,)

    # Coach request receives healed preview and spot metadata without overlay graphics.
    photo = DecodedPhoto(linear, {"sha256": "a", "half_size": False, "output_size": [96, 64]}, RawOptions(), False, Path("test.ARW"))
    engine = PreviewEngine()
    monkeypatch.setattr(engine, "photo", lambda *args: (photo, linear))
    before = EditState("a", Path("test.ARW"), "sess")
    req = engine.coach_request(replace(state, compare_baseline=False), before, [], "Check dust removal")
    expected_preview = quantize_srgb(render_photo(linear, values))
    assert np.array_equal(req.current_preview, expected_preview)
    assert req.parameters["spots"] == [spot.to_dict()]
    reply = MockCoach().analyze(req)
    assert "Spot removal" in reply.main_change


def test_schema13_roundtrip_and_strict_legacy_migration(tmp_path: Path):
    source = tmp_path / "photo.ARW"
    source.write_bytes(b"readonly arw bytes")
    digest = sha256_file(source)

    store = StateStore()
    store.activate(source, digest, base_rendering="natural_v1")
    s1 = _spot(id="s1", target=(0.3, 0.4), source=(0.5, 0.4), mode="heal")
    s2 = _spot(id="s2", target=(0.7, 0.6), source=(0.8, 0.6), mode="clone", opacity=0.75)
    store.set_parameter("spots", (s1, s2))
    snap = store.save_snapshot("Spots Cleaned")

    doc = snapshot_project(store)
    assert doc["schema_version"] == SCHEMA_VERSION == 15
    assert doc["pipeline_version"] == EDIT_PIPELINE_VERSION == "phase1-sdr-srgb-v15"

    project_path = tmp_path / "spots_v13.photocoach"
    write_project(project_path, doc)
    restored = read_project(project_path)
    assert restored.current.values == store.current.values
    assert restored.snapshots == [snap]
    assert restored.undo_stack == store.undo_stack
    assert not restored.load_warnings
    assert sha256_file(source) == digest

    # Schema 12 project (with BrushMask + snapshots) upgrades cleanly in memory to Schema 13 read-only.
    v12_store = StateStore()
    v12_store.activate(source, digest, base_rendering="natural_v1")
    brush = BrushMask("b1", "Brush 1", strokes=(BrushStroke(((0.2, 0.3), (0.6, 0.5))),), exposure_ev=0.5)
    v12_store.set_parameter("local_gradients", (brush,))
    v12_store.save_snapshot("With Brush")
    v12_doc = snapshot_project(v12_store)
    v12_doc["source"]["byte_length"] = source.stat().st_size

    def _strip_spots(node):
        if isinstance(node, dict):
            node.pop("spots", None)
            if isinstance(node.get("lens_corrections"), dict):
                node["lens_corrections"].pop("ca_red", None)
                node["lens_corrections"].pop("ca_blue", None)
            for child in node.values():
                _strip_spots(child)
        elif isinstance(node, list):
            for child in node:
                _strip_spots(child)

    _strip_spots(v12_doc)
    v12_doc["schema_version"] = 12
    v12_doc["pipeline_version"] = "phase1-sdr-srgb-v12"
    v12_orig = copy.deepcopy(v12_doc)

    upgraded = upgrade_project(v12_doc)
    assert v12_doc == v12_orig
    assert upgraded["schema_version"] == 15
    assert upgraded["pipeline_version"] == "phase1-sdr-srgb-v15"
    validate_project(upgraded)

    v12_file = tmp_path / "legacy_v12.photocoach"
    v12_file.write_text(json.dumps(v12_doc), encoding="utf-8")
    v12_hash = sha256_file(v12_file)
    loaded_v12 = read_project(v12_file)
    assert sha256_file(v12_file) == v12_hash
    assert loaded_v12.current.values == v12_store.current.values
    assert loaded_v12.snapshots == v12_store.snapshots
    assert "format v15" in loaded_v12.load_warnings[0]

    # Reject spots smuggled into Schema 12 state or snapshots, and into Schema 11 / 10 / 6.
    bad_v12_state = copy.deepcopy(v12_doc)
    bad_v12_state["state"]["parameters"]["spots"] = [s1.to_dict()]
    with pytest.raises(ValueError):
        upgrade_project(bad_v12_state)

    bad_v12_snap = copy.deepcopy(v12_doc)
    bad_v12_snap["snapshots"][0]["values"]["spots"] = [s1.to_dict()]
    with pytest.raises(ValueError):
        upgrade_project(bad_v12_snap)

    for legacy_ver, pipe_ver in ((6, "phase1-sdr-srgb-v6"), (10, "phase1-sdr-srgb-v10"), (11, "phase1-sdr-srgb-v10")):
        legacy_doc = copy.deepcopy(v12_doc)
        if legacy_ver < 11:
            legacy_doc.pop("snapshots")
            legacy_doc["state"].pop("compare_snapshot_id")
        if legacy_ver < 12:
            def _clean_old(node):
                if isinstance(node, dict):
                    if "local_gradients" in node:
                        node["local_gradients"] = []
                    if legacy_ver < 10:
                        node.pop("color_grading", None)
                        node.pop("base_rendering", None)
                        node.pop("lens_corrections", None)
                    for child in node.values():
                        _clean_old(child)
                elif isinstance(node, list):
                    for child in node:
                        _clean_old(child)
            _clean_old(legacy_doc)
        legacy_doc["schema_version"] = legacy_ver
        legacy_doc["pipeline_version"] = pipe_ver
        legacy_doc["state"]["parameters"]["spots"] = [s1.to_dict()]
        with pytest.raises(ValueError):
            upgrade_project(legacy_doc)


@pytest.fixture
def window(tmp_path: Path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    w = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(w, "request_preview", lambda **kwargs: None)
    monkeypatch.setattr(w, "request_detail", lambda: None)
    monkeypatch.setattr(w.network_pool, "start", lambda *a: pytest.fail("No network allowed"))
    w.store.activate(Path("synthetic.ARW"), "photo-spots")
    w.preview.configure_photo((1200, 800))
    w.preview.display(np.full((400, 600, 3), 90, np.uint8))
    w._set_controls(True)
    w._sync_controls()
    w.resize(1280, 800)
    w.show()
    app.processEvents()
    yield w
    w._close_approved = True
    w.close()
    w.deleteLater()
    app.processEvents()


def test_spots_ui_direct_manipulation_grouped_undo_cancel_pan_and_i18n(window: MainWindow):
    w = window
    se = w.spots_editor
    layer = w.spots_controller.layer
    view = w.preview

    assert not w.spots_section.toggle.isChecked()
    w.spots_section.set_expanded(True)

    # Passive controls before any spot exists must NOT mutate StateStore.
    before_state = w.store.current
    before_events = list(w.store.events)
    se.mode_clone.click()
    se.sliders["radius"].setValue(40)
    se.sliders["feather"].setValue(30)
    se.sliders["opacity"].setValue(80)
    assert w.store.current is before_state
    assert w.store.events == before_events
    assert se.count_label.text() == f"0 / {MAX_SPOTS}"

    # Mutual exclusion: enabling spots edit_on_photo disables local_gradients edit_on_photo and pick_wb.
    w.local_gradients.edit_on_photo.setChecked(True)
    se.edit_on_photo.setChecked(True)
    assert not w.local_gradients.edit_on_photo.isChecked()
    assert not w.pick_wb.isChecked()

    # Click photo to place a spot (grouped 1 Undo entry).
    click_pos = view.rect().center() + QPoint(-30, -20)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=click_pos)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=click_pos)
    assert len(w.store.undo_stack) == 1
    assert len(w.store.current.spots) == 1
    s1 = w.store.current.spots[0]
    assert s1.mode == "clone"
    assert s1.radius == pytest.approx(0.04)
    assert s1.feather == pytest.approx(0.30)
    assert s1.opacity == pytest.approx(0.80)
    assert s1.source != s1.target
    assert se.count_label.text() == f"1 / {MAX_SPOTS}"

    # Drag target circle independently -> target moves, source stays fixed, 1 Undo step.
    tgt_scr = layer.screen_point(s1.target).toPoint()
    tgt_dst = tgt_scr + QPoint(24, 16)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=tgt_scr)
    QTest.mouseMove(view, tgt_dst)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=tgt_dst)
    assert len(w.store.undo_stack) == 2
    s1_after_tgt = w.store.current.spots[0]
    assert s1_after_tgt.target != s1.target
    assert s1_after_tgt.source == s1.source

    # Drag source circle independently -> source moves, target stays fixed, 1 Undo step.
    src_scr = layer.screen_point(s1_after_tgt.source).toPoint()
    src_dst = src_scr + QPoint(-18, 22)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=src_scr)
    QTest.mouseMove(view, src_dst)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=src_dst)
    assert len(w.store.undo_stack) == 3
    s1_after_src = w.store.current.spots[0]
    assert s1_after_src.source != s1_after_tgt.source
    assert s1_after_src.target == s1_after_tgt.target

    # Drag perimeter resize handle -> radius changes, 1 Undo step.
    handle_scr = layer.screen_point(layer.resize_handle_norm(s1_after_src)).toPoint()
    handle_dst = handle_scr + QPoint(18, 0)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=handle_scr)
    QTest.mouseMove(view, handle_dst)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=handle_dst)
    assert len(w.store.undo_stack) == 4
    assert w.store.current.spots[0].radius > s1_after_src.radius

    # Switch mode to Heal and adjust slider -> updates selected spot.
    se.mode_heal.click()
    assert len(w.store.undo_stack) == 5
    assert w.store.current.spots[0].mode == "heal"

    # Esc mid-drag cancels cleanly without adding an Undo step and exits Edit on photo.
    cur_tgt_scr = layer.screen_point(w.store.current.spots[0].target).toPoint()
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=cur_tgt_scr)
    QTest.mouseMove(view, cur_tgt_scr + QPoint(35, -15))
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert len(w.store.undo_stack) == 5
    assert w.store.current.spots[0].target == s1_after_src.target
    assert not se.edit_on_photo.isChecked()

    # Space + drag pans when zoomed in without placing or moving a spot.
    view.actual_size(view.rect().center())
    center_before = view.center
    se.edit_on_photo.setChecked(True)
    QTest.keyPress(view, Qt.Key.Key_Space)
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=view.rect().center())
    QTest.mouseMove(view, view.rect().center() + QPoint(30, 20))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=view.rect().center() + QPoint(30, 20))
    QTest.keyRelease(view, Qt.Key.Key_Space)
    assert view.center != center_before
    assert len(w.store.current.spots) == 1

    # Delete spot + Undo + Reset spots + Undo.
    se.delete_button.click()
    assert len(w.store.current.spots) == 0
    w.undo()
    assert len(w.store.current.spots) == 1
    se.reset_button.click()
    assert len(w.store.current.spots) == 0
    w.undo()
    assert len(w.store.current.spots) == 1

    # Bilingual ZH/EN toggle translates Spot removal section and controls without changing state.
    state_before_i18n = w.store.current
    apply_workspace_language(w, "zh")
    assert w.spots_section.toggle.text() == "污点修复 Spots"
    assert se.mode_heal.text() == "修复 Heal"
    assert se.mode_clone.text() == "仿制 Clone"
    assert "污点大小" in se.labels["radius"].name.text()
    assert "不透明度" in se.labels["opacity"].name.text()
    assert se.delete_button.text() == "删除污点"
    assert se.reset_button.text() == "重置污点"
    assert w.store.current is state_before_i18n

    apply_workspace_language(w, "en")
    assert w.spots_section.toggle.text() == "Spot removal"
    assert se.mode_heal.text() == "Heal"
    assert se.mode_clone.text() == "Clone"

    # Coach navigation separates spot removal from spotlight masks.
    assert related_control("Remove sensor dust using Spot removal.") == "spots"
    assert related_control("用污点修复清理灰尘瑕疵。") == "spots"
    assert related_control("Add a warm spotlight on the subject.") == "local_gradients"
    assert w.coach.calls == w.api_budget.attempts == 0


def test_spot_cap_shows_hint_without_crashing(window: MainWindow):
    w = window
    se = w.spots_editor
    view = w.preview
    full_spots = tuple(_spot(id=f"s{i}", target=(0.05 + 0.014 * i, 0.1)) for i in range(MAX_SPOTS))
    w.change_parameter("spots", full_spots, sync=True)
    se.edit_on_photo.setChecked(True)
    before = w.store.current
    QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=view.rect().center() + QPoint(0, 80))
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=view.rect().center() + QPoint(0, 80))
    assert w.store.current is before
    assert str(MAX_SPOTS) in se.hint.text()


def test_heal_rejects_partial_ring_obstacle_outliers():
    from photocoach.spots import prepare_spots

    h, w = 240, 320
    clean_sky = np.full((h, w, 3), 0.30, dtype=np.float32)
    clean_sky[..., 2] = 0.45
    dirty = clean_sky.copy()
    # Dark dust fully inside the core (r_px * (1 - feather) = 0.5 * r_px) at target (0.35, 0.45)
    yy, xx = np.ogrid[:h, :w]
    tx, ty = int(0.35 * w), int(0.45 * h)
    r_px = 0.06 * min(w, h)
    dirty[(xx - tx) ** 2 + (yy - ty) ** 2 <= (r_px * 0.45) ** 2] = 0.02
    # Obstacle intersecting the bottom edge of the source perimeter ring around (0.65, 0.45)
    sx, sy = int(0.65 * w), int(0.45 * h)
    dirty[int(sy + r_px * 1.06) :, sx - 30 : sx + 30] = 0.01
    dirty.setflags(write=False)

    spot = SpotRemoval("o1", target=(0.35, 0.45), source=(0.65, 0.45), radius=0.06, feather=0.5, mode="heal")
    ps = prepare_spots((spot,), dirty, (w, h))[0]
    assert np.allclose(ps.gain_a, 0.0, atol=1e-5)
    assert np.allclose(ps.gain_bx, 0.0, atol=1e-5)
    assert np.allclose(ps.gain_by, 0.0, atol=1e-5)

    geom = RenderGeometry.full((w, h), Composition(), (w, h))
    healed = apply_spots(dirty, (spot,), geom, dirty)
    disc = (xx - tx) ** 2 + (yy - ty) ** 2 <= r_px ** 2
    assert float(np.abs(healed[disc] - clean_sky[disc]).max()) < 1e-4


def _synth_ca_edge(w=1200, h=640, edge_x=1020):
    cx = w / 2.0

    def _edge_at(sx):
        return (0.04 + 0.72 * (0.5 + 0.5 * np.tanh((sx + 0.5 - edge_x) * 2.5))).astype(np.float32)

    x = np.arange(w, dtype=np.float64)[None, :]
    g = _edge_at(x)
    r = _edge_at(cx + (x + 0.5 - cx) / 1.005 - 0.5)
    b = _edge_at(cx + (x + 0.5 - cx) / 0.995 - 0.5)
    return np.broadcast_to(np.stack([r, g, b], axis=-1).astype(np.float32), (h, w, 3)).copy()


def test_ca_self_source_and_translated_clone_match_ca_oracle(tmp_path: Path):
    import tifffile
    from photocoach.imaging import export_image

    w, h = 1200, 640
    synth = _synth_ca_edge(w, h, edge_x=1020)
    synth.setflags(write=False)
    lens_ca = LensCorrections(ca_red=100.0, ca_blue=-100.0)
    ca_only_lin = render_photo(synth, EditValues(lens_corrections=lens_ca))
    ca_only_u8 = quantize_srgb(ca_only_lin)
    ca_only_u16 = quantize_srgb(ca_only_lin, bits=16)

    # Self-source clone matches CA-only oracle bit-for-bit without reintroducing fringes.
    spot_self = SpotRemoval("sc", target=(0.85, 0.50), source=(0.85, 0.50), radius=0.06, feather=0.0, mode="clone")
    vals_self = EditValues(lens_corrections=lens_ca, spots=(spot_self,))
    out_self = render_photo(synth, vals_self)
    np.testing.assert_allclose(out_self, ca_only_lin, atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(quantize_srgb(out_self), ca_only_u8)
    tif_self = tmp_path / "self_clone.tif"
    export_image(tif_self, out_self)
    np.testing.assert_array_equal(tifffile.imread(tif_self), ca_only_u16)
    edge_crop = quantize_srgb(out_self)[260:380, 960:1080]
    ca_edge_crop = ca_only_u8[260:380, 960:1080]
    assert int((edge_crop.max(axis=-1).astype(np.int16) - edge_crop.min(axis=-1).astype(np.int16)).max()) == int(
        (ca_edge_crop.max(axis=-1).astype(np.int16) - ca_edge_crop.min(axis=-1).astype(np.int16)).max()
    )

    # Translated clone matches shifted CA-only donor pixels and 1:1 ROI preview.
    spot_tr = SpotRemoval("tc", target=(0.65, 0.50), source=(0.85, 0.50), radius=0.06, feather=0.0, mode="clone")
    vals_tr = EditValues(lens_corrections=lens_ca, spots=(spot_tr,))
    out_tr = render_photo(synth, vals_tr)
    yy, xx = np.mgrid[:h, :w]
    disc = ((xx + 0.5 - 780.0) ** 2 + (yy + 0.5 - 320.0) ** 2) <= ((0.06 * h) ** 2)
    ys, xs = np.where(disc)
    np.testing.assert_allclose(out_tr[ys, xs], ca_only_lin[ys, xs + 240], atol=1e-6, rtol=0.0)
    assert np.array_equal(
        quantize_srgb(out_tr)[260:380, 720:840],
        render_region(synth, vals_tr, DetailRequest(0, (w, h), (720, 260, 840, 380), 1)),
    )


def test_ca_heal_analytic_affine_ramps():
    from photocoach.lens import apply_chromatic_aberration

    # Exact analytic test: bilinear interpolation reproduces affine ramps exactly.
    # Build source around sx=1020 and target around tx=780 so CA-corrected rings satisfy
    # T_ca(tx+dx, ty+dy) + eps == k_ch * (S_ca(sx+dx, sy+dy) + eps) identically for all 32 ring angles.
    w, h = 1200, 640
    cx = w / 2.0
    eps = 0.01
    sx0, tx0, cy0 = 1020.0, 780.0, 320.0
    shift_x = sx0 - tx0
    scales = (1.005, 1.0, 0.995)
    slopes = (0.0020, -0.0012, 0.0018)
    k_gains = (0.65, 1.35, 0.80)

    x_coord = np.arange(w, dtype=np.float64)[None, :] + 0.5
    scene = np.empty((h, w, 3), dtype=np.float32)
    expected_tgt = np.empty((h, w, 3), dtype=np.float32)
    for ch, (sc, m, kg) in enumerate(zip(scales, slopes, k_gains)):
        # CA-corrected source ramp is linear in sensor x: (0.32 + m * (x - sx0)) - eps.
        # Put inverse-scaled ramp into source_linear so CA sampling gives the exact affine ramp.
        src_raw_val = 0.32 + m * (cx + (x_coord - cx) / sc - sx0) - eps
        # Corresponding CA-corrected target ramp: kg * (0.32 + m * (x + shift_x - sx0)) - eps.
        tgt_ca_val = kg * (0.32 + m * (x_coord + shift_x - sx0)) - eps
        tgt_raw_val = kg * (0.32 + m * (cx + (x_coord - cx) / sc + shift_x - sx0)) - eps
        expected_tgt[..., ch] = tgt_ca_val.astype(np.float32)
        scene[..., ch] = np.where(x_coord < 900.0, tgt_raw_val, src_raw_val).astype(np.float32)

    # Add dust speck strictly inside target core (radius=0.06*h=38.4, feather=0.5 -> core=19.2).
    yy, xx = np.mgrid[:h, :w]
    dust = (xx + 0.5 - tx0) ** 2 + (yy + 0.5 - cy0) ** 2 <= (14.0 ** 2)
    scene[dust] = 0.02
    scene.setflags(write=False)

    spot = SpotRemoval("hl", target=(0.65, 0.50), source=(0.85, 0.50), radius=0.06, feather=0.5, mode="heal")
    lens_ca = LensCorrections(ca_red=100.0, ca_blue=-100.0)
    healed = render_photo(scene, EditValues(lens_corrections=lens_ca, spots=(spot,)))
    expected_srgb = render_edit(expected_tgt, EditValues())
    core = (xx + 0.5 - tx0) ** 2 + (yy + 0.5 - cy0) ** 2 <= (18.0 ** 2)
    np.testing.assert_allclose(healed[core], expected_srgb[core], atol=1e-5, rtol=0.0)
    expected_src = np.broadcast_to(
        (0.32 + np.array(slopes)[None, None, :] * (x_coord[:, 960:1080, None] - sx0) - eps).astype(np.float32),
        (120, 120, 3),
    )
    np.testing.assert_allclose(
        apply_chromatic_aberration(
            scene, RenderGeometry.full((w, h), Composition(), (w, h)), 100.0, -100.0, source_linear=scene,
        )[260:380, 960:1080],
        expected_src,
        atol=1e-5,
    )


def test_ca_spots_controls_reduced_roi_and_overlay_guide():
    from photocoach.composition import output_size
    from photocoach.gradients import OverlaySpec, effective_mask_weight, perceptual_luma_guide
    from photocoach.lens import apply_chromatic_aberration

    w, h = 480, 320
    synth = _synth_ca_edge(w, h, edge_x=408)
    synth.setflags(write=False)
    spot_c = SpotRemoval("tc", target=(0.65, 0.50), source=(0.85, 0.50), radius=0.08, feather=0.0, mode="clone")
    spot_h = SpotRemoval("th", target=(0.65, 0.50), source=(0.85, 0.50), radius=0.08, feather=0.4, mode="heal")

    # Channel isolation & donor match strictly inside the clone core (x=312 <- donor x=408, y=160).
    base_no_ca = render_photo(synth, EditValues(spots=(spot_c,)))
    r_lens, b_lens = LensCorrections(ca_red=100.0), LensCorrections(ca_blue=-100.0)
    r_only = render_photo(synth, EditValues(lens_corrections=r_lens, spots=(spot_c,)))
    b_only = render_photo(synth, EditValues(lens_corrections=b_lens, spots=(spot_c,)))
    r_ca_only = render_photo(synth, EditValues(lens_corrections=r_lens))
    b_ca_only = render_photo(synth, EditValues(lens_corrections=b_lens))
    core_x = slice(300, 324)
    donor_x = slice(396, 420)
    np.testing.assert_allclose(r_only[160, core_x], r_ca_only[160, donor_x], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(b_only[160, core_x], b_ca_only[160, donor_x], atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(r_only[160, core_x, 1:], base_no_ca[160, core_x, 1:])
    assert not np.array_equal(r_only[160, core_x, 0], base_no_ca[160, core_x, 0])
    np.testing.assert_array_equal(b_only[160, core_x, :2], base_no_ca[160, core_x, :2])
    assert not np.array_equal(b_only[160, core_x, 2], base_no_ca[160, core_x, 2])

    # Active CA with disabled spots is bit-exact with CA-only.
    ca_both = LensCorrections(ca_red=100.0, ca_blue=-100.0)
    ca_both_lin = render_photo(synth, EditValues(lens_corrections=ca_both))
    np.testing.assert_array_equal(
        render_photo(synth, EditValues(lens_corrections=ca_both, spots=(replace(spot_c, enabled=False),))).view(np.uint32),
        ca_both_lin.view(np.uint32),
    )

    geo_id = RenderGeometry.full((w, h), Composition(), (w, h))

    # Non-contiguous float32 & float64 source_linear parity + transformed/reduced strip/ROI parity.
    padded = np.zeros((h + 2, w + 2, 3), dtype=np.float32)
    padded[1:-1, 1:-1] = synth
    nc_f32 = padded[1:-1, 1:-1]
    nc_f64 = np.asfortranarray(synth.astype(np.float64))
    vals_mix = EditValues(
        composition=Composition((0.06, 0.08, 0.94, 0.94), angle=4.0),
        lens_corrections=LensCorrections(distortion=-20.0, vignetting_ev=0.35, ca_red=90.0, ca_blue=-85.0),
        spots=(spot_h,),
    )
    full_sz = output_size((w, h), vals_mix.composition)
    geo_f = RenderGeometry.full((w, h), vals_mix.composition, full_sz, vals_mix.lens_corrections.distortion)
    s_comp = sample_composition(synth, vals_mix.composition, source_size=(w, h), target_size=full_sz, distortion=vals_mix.lens_corrections.distortion)
    out_c = render_edit(s_comp, vals_mix, geometry=geo_f, source_linear=synth)
    np.testing.assert_array_equal(out_c, render_edit(s_comp, vals_mix, geometry=geo_f, source_linear=nc_f32))
    np.testing.assert_array_equal(out_c, render_edit(s_comp, vals_mix, geometry=geo_f, source_linear=nc_f64))

    full_mix = render_photo(synth, vals_mix)
    roi_rect = (15, 19, full_sz[0] - 13, full_sz[1] - 11)
    assert np.array_equal(
        render_region(synth, vals_mix, DetailRequest(0, full_sz, roi_rect, 1), workers=1),
        quantize_srgb(full_mix)[roi_rect[1]:roi_rect[3], roi_rect[0]:roi_rect[2]],
    )
    assert np.array_equal(
        render_region(synth, vals_mix, DetailRequest(0, full_sz, roi_rect, 1), workers=4),
        quantize_srgb(full_mix)[roi_rect[1]:roi_rect[3], roi_rect[0]:roi_rect[2]],
    )

    # Reduced max_edge clone matches shifted CA-only donor pixels at reduced scale (no double resampling).
    vals_red = EditValues(lens_corrections=LensCorrections(ca_red=100.0, ca_blue=-100.0), spots=(spot_c,))
    red_actual = render_photo(synth, vals_red, max_edge=240)
    red_ca = render_photo(synth, EditValues(lens_corrections=LensCorrections(ca_red=100.0, ca_blue=-100.0)), max_edge=240)
    rh, rw = red_actual.shape[:2]
    # Exact horizontal shift of 0.20 * rw pixels (240 * 0.20 = 48 integer pixels!).
    ry, rx = np.mgrid[:rh, :rw]
    r_disc = ((rx + 0.5 - 0.65 * rw) ** 2 + (ry + 0.5 - 0.50 * rh) ** 2) <= ((0.08 * rh) ** 2)
    rys, rxs = np.where(r_disc)
    np.testing.assert_allclose(red_actual[rys, rxs], red_ca[rys, rxs + 48], atol=1e-6, rtol=0.0)

    # app.py pre-mask overlay guide matches CA-only shifted donor luma guide for active CA + clone spot.
    mask = LinearGradient("m1", "Luma", (0.50, 0.50), (0.95, 0.50), luma_min=0.05, luma_max=0.6, luma_feather=0.08, edge_aware=True, exposure_ev=0.5)
    photo = DecodedPhoto(
        synth,
        {"sha256": "ov-ca", "photo_id": "ov-ca", "half_size": False, "output_size": [w, h], "visible_size": [w, h], "orientation_flip": 0},
        RawOptions(), False, Path("synth.ARW"),
    )
    engine = PreviewEngine()
    engine.photo = lambda *args, **kwargs: (photo, synth)
    engine.cache.get = lambda *args, **kwargs: photo
    engine.overlay_spec = OverlaySpec("mask", mask)
    ov_rect = (260, 110, 360, 210)
    _, _, meta = engine.detail(
        EditState("ov-ca", Path("synth.ARW"), "s", lens_corrections=LensCorrections(ca_red=100.0, ca_blue=-100.0), spots=(spot_c,), local_gradients=(mask,)),
        DetailRequest(0, (w, h), ov_rect, 1, (w, h)),
    )
    ca_full = apply_chromatic_aberration(synth, geo_id, 100.0, -100.0, source_linear=synth)
    oy, ox = np.mgrid[:h, :w]
    odisc = ((ox + 0.5 - 0.65 * w) ** 2 + (oy + 0.5 - 0.50 * h) ** 2) <= ((0.08 * h) ** 2)
    sp_oracle = ca_full.copy()
    sp_oracle[np.where(odisc)] = ca_full[np.where(odisc)[0], np.where(odisc)[1] + 96]
    exp_wt = effective_mask_weight(mask, geo_id, guide_l=perceptual_luma_guide(sp_oracle, 0.0))
    np.testing.assert_array_equal(meta["display_overlay"][0][..., 3], np.rint(exp_wt[ov_rect[1]:ov_rect[3], ov_rect[0]:ov_rect[2]] * 90).astype(np.uint8))
