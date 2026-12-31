"""Tests for concrete Coach suggestions, 1-click Apply, and Local Mask artificial lighting."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QApplication

from photocoach.app import MainWindow
from photocoach.coach import CoachFeedback, MockCoach, build_request
from photocoach.coach_actions import (
    ACTION_CONFLICT_CODES,
    CoachActionValueError,
    LIGHTING_RECIPE_META,
    compose_action_subset,
    detect_action_conflicts,
    format_action_conflict_guidance,
    resolve_actions, analyze_scene_lighting,
    make_lighting_action,
    values_after_action,
)
from photocoach.color_grading import ColorGrading, ColorWheel
from photocoach.presets import builtin_presets
from photocoach.detail import CAMERA_RAW_DETAIL
from photocoach.gradients import LinearGradient, RadialGradient
from photocoach.imaging import sha256_file
from photocoach.project import snapshot_project, validate_project
from photocoach.settings import SettingsStore
from photocoach.state import EditValues, StateStore


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _feedback(next_step: str, question: str = "", photo_id: str = "photo-a", session_id: str = "session-a") -> CoachFeedback:
    return CoachFeedback(
        photo_id=photo_id,
        session_id=session_id,
        state_version=1,
        main_change="No changes yet.",
        reason="Test reason.",
        next_step_or_stop=next_step,
        observe_and_stop_when="Stop when balanced.",
        evidence=("Observed: test.",),
        source="AI · test-model",
        answer="Test answer.",
        question=question,
    )


def mask_action():
    return dict(operation="create_mask", kind="radial", name="Subject", start=[.2,.2], end=[.6,.8],
                inverted=False, exposure_ev=.10, highlights=0, shadows=0, warmth=.10, angle=0, feather=.6)


@pytest.mark.parametrize("text", ["保持曝光不变", "Do not change exposure", "Insufficient evidence"])
def test_text_only_feedback_is_read_only(app, text):
    from photocoach.coach_view import CoachResponsePanel
    panel = CoachResponsePanel()
    panel.output.show_feedback(_feedback(text, question="Add a mountain beam?"))
    assert not panel.apply_button.isEnabled()
    assert not panel.output._actions


def test_structured_targets_validate_each_control_and_the_whole_transaction():
    values = EditValues()
    assert resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0}], values) == ()
    spec = [{"operation":"add", "parameter":"exposure_ev", "value":.35},
            {"operation":"set", "parameter":"shadows", "value":.22}]
    action, = resolve_actions(spec, values)
    assert not action.is_applied(replace(values, exposure_ev=.35))
    assert action.is_applied(replace(values, exposure_ev=.35, shadows=.22))
    for invalid in [dict(spec[0], value=100), dict(spec[0], parameter="goal"), dict(spec[0], value=True)]:
        with pytest.raises(ValueError):
            resolve_actions([spec[1], invalid], values)
    extras = [{"operation":"set","parameter":key,"value":v} for key,v in
              [("detail.sharpening",45),("color_mixer.blue.saturation",-20),("lens_corrections.vignetting_ev",.4)]]
    extras.append({"operation":"set_curve","points":[[0,0],[.5,.6],[1,1]]})
    extras.append({"operation":"set_wb","mode":"custom","gains":[1.1,1,1.2]})
    update, = resolve_actions(extras, values)
    edited = replace(values, **dict(update.changes))
    assert (edited.detail.sharpening, edited.color_mixer.bands[5][1], edited.lens_corrections.vignetting_ev) == (45,-20,.4)
    assert edited.rgb_curve[1] == (.5,.6) and edited.raw_options.wb_gains == (1.1,1,1.2)


@pytest.mark.parametrize("recipe_id,title,description", LIGHTING_RECIPE_META)
def test_recipe_preserves_existing_masks(recipe_id,title,description):
    result = make_lighting_action(recipe_id, EditValues())
    assert 1 <= len(result.new_value) <= 2
    full = EditValues(local_gradients=tuple(LinearGradient(f"g{i}",f"Mask {i}",(.1,.2),(.8,.8)) for i in range(4)))
    with pytest.raises(ValueError, match="free mask slots"):
        make_lighting_action(recipe_id, full)
    with pytest.raises(ValueError, match="free mask slots"):
        resolve_actions([mask_action()], full)


def test_preview_mask_preserves_geometry_and_values():
    from photocoach.composition import Composition
    values = EditValues(composition=Composition((.5,0,1,1)))
    act, = resolve_actions([mask_action()], values, (1000,800))
    mask, = act.new_value
    assert mask.start == pytest.approx((.6,.2)) and mask.end == pytest.approx((.8,.8))
    assert mask.exposure_ev == mask.warmth == .10 and len(act.changes) == 1
    assert analyze_scene_lighting(np.full((64,96,3),128,np.uint8)) == {}


def test_fixed_targets_in_window(app,tmp_path,monkeypatch):
    import photocoach.coach_actions as actions
    window = MainWindow(settings_store=SettingsStore(tmp_path/"settings.json"),dev_mode=True)
    monkeypatch.setattr(window,"request_preview",lambda **kw:None)
    monkeypatch.setattr(window,"request_detail",lambda:None)
    path=tmp_path/"fixture.NEF"
    path.write_bytes(b"fixture")
    state=window.store.activate(path,sha256_file(path))
    window.preview.configure_photo((1000,800))
    window._set_controls(True)
    window._sync_controls()
    action, = resolve_actions([{"operation":"add","parameter":"exposure_ev","value":.35}, mask_action()],state.values)
    fb=replace(_feedback("Trial",photo_id=state.photo_id,session_id=state.session_id),
               state_version=state.revision, actions=(action,))
    monkeypatch.setattr(actions,"analyze_scene_lighting",lambda *a,**k:pytest.fail("UI reanalysis"))
    window.coach_text.set_preview_pixels(np.full((1067,1600,3),128,np.uint8))
    window.coach_text.show_feedback(fb)
    window.coach_response.open_reader()
    for lang in ("zh", "en"):
        window.set_language(lang)
        window.coach_text._follow_link(QUrl("photocoach:evidence"))
        assert "0.35 EV" in window.coach_text.toPlainText()
        assert "0.35 EV" in window.coach_response.reader_output.toPlainText()
    assert window.coach_response.reader_output._actions is fb.actions
    window.question.setText("Another question?")
    window.question.clear()
    assert not window.coach_response.apply_button.isEnabled()
    assert not window._apply_coach_suggestion()
    window.coach_text.show_feedback(fb)
    window.coach_response.reader.close()
    assert window._apply_coach_suggestion()
    assert not window._apply_coach_suggestion()
    assert len(window.store.undo_stack)==1 and window.store.current.exposure_ev==.35
    validate_project(snapshot_project(window.store))
    window.undo()
    assert window.store.current.values==state.values and not window._apply_coach_suggestion()
    window.store.activate(path,"different-photo")
    assert not window._apply_coach_suggestion()
    window._close_approved=True
    window.close()


def test_audit_fixes_reader_preview_slider_focus_and_bilingual_status(tmp_path):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from photocoach.connections import ConnectionBook

    app = QApplication.instance() or QApplication([])
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), dev_mode=True)
    window.show()
    app.processEvents()

    state = window.store.activate(tmp_path / "sample.ARW", "a" * 64)
    preview = np.zeros((40, 60, 3), dtype=np.uint8)
    preview[:14, :20] = (240, 190, 110)  # Upper-left light source
    preview[22:32, 26:38] = 150
    window.coach_text.set_preview_pixels(preview)
    window._set_controls(True)
    window._sync_controls()

    # 1. CoachResponsePanel._sync_reader forwards _preview_pixels to reader_output
    fb = _feedback(
        "1. Add a Radial local mask 'Light Beam' to cast a light shaft on the center car.",
        question="给中间的车打一道光束",
        photo_id=state.photo_id,
        session_id=state.session_id,
    )
    window.coach_text.show_feedback(fb)
    window.coach_response.open_reader()
    app.processEvents()
    assert window.coach_response.reader_output._preview_pixels is preview
    assert window.coach_response.reader_output._actions == window.coach_text._actions
    window.coach_response.reader.close()

    # 2. FocusOut closes gesture on detail/lens/radial-angle sliders
    for slider, param in (
        (window.detail_editor.sliders["sharpening"], "detail"),
        (window.lens_editor.sliders["distortion"], "lens_corrections"),
        (window.local_gradients.angle, "local_gradients"),
    ):
        window._begin_parameter_gesture(param)
        assert window.store.gesture_active
        slider.setSliderDown(True)
        QApplication.sendEvent(slider, QFocusEvent(QEvent.Type.FocusOut))
        assert not slider.isSliderDown()
        assert not window.store.gesture_active

    # 3. Bilingual toggle keeps Coach status buttons translated and resets on new MainWindow
    window.toggle_language()
    assert window.analyze_button.text() in ("分析照片", "设置教练", "准备本地模型")
    assert window.pause_coach.text() == "暂停教练"
    window.coach_question_actions[0].trigger()
    assert "下一步最该调整什么" in window.question.text()
    window.set_coach_paused(True)
    assert window.pause_coach.text() == "恢复教练"
    window.set_coach_paused(False)
    assert window.pause_coach.text() == "暂停教练"

    # Creating a fresh MainWindow resets global language to 'en'
    w2 = MainWindow(settings_store=SettingsStore(tmp_path / "settings2.json"), dev_mode=True)
    assert w2.exposure_label.name.text() == "Exposure"
    assert w2.pause_coach.text() == "Pause coach"
    w2._close_approved = True
    w2.close()
    w2.deleteLater()

    # 4. Gemini default_for_provider has max_output_tokens == 8192 and timeout_seconds == 60
    gem_conn = ConnectionBook().default_for_provider("gemini")
    assert gem_conn.config.max_output_tokens == 8192
    assert gem_conn.config.timeout_seconds == 60

    window._close_approved = True
    window.close()
    window.deleteLater()


def test_surface_selective_rendering():
    from photocoach.adjustments import render_photo
    # Explicit perceptual luminance range gating isolates a sunlit ridge (0.288)
    # cleanly from brighter blue sky (0.405) and deep shadow crevices (0.091).
    lin = np.zeros((48, 72, 3), dtype=np.float32)
    lin[:16, :] = (0.08, 0.14, 0.28)     # Blue sky
    lin[16:35, :] = (0.09, 0.06, 0.035)  # Sunlit warm ridge
    lin[35:, :] = (0.004, 0.005, 0.009)  # Deep occluded shadow crevice
    ridge_beam = RadialGradient(
        "g-test", "Test Beam", (0.0, 0.0), (1.0, 1.0),
        exposure_ev=0.68, warmth=0.35, feather=0.0,
        luma_min=0.22, luma_max=0.32, luma_feather=0.05, edge_aware=True,
    )
    only_beam = EditValues(local_gradients=(ridge_beam,))
    base_out = render_photo(lin, EditValues())
    beam_out = render_photo(lin, only_beam)
    sky_red_gain = float(beam_out[8, 36, 0] / max(1e-5, base_out[8, 36, 0]))
    ridge_red_gain = float(beam_out[24, 36, 0] / max(1e-5, base_out[24, 36, 0]))
    crevice_red_gain = float(beam_out[40, 36, 0] / max(1e-5, base_out[40, 36, 0]))
    assert ridge_red_gain > sky_red_gain * 1.18
    assert ridge_red_gain > crevice_red_gain * 1.15


def test_create_mask_supports_legacy_and_extended_range_edge_schema():
    values = EditValues()
    legacy_spec = mask_action()
    action_legacy, = resolve_actions([legacy_spec], values)
    mask_legacy = action_legacy.new_value[0]
    assert mask_legacy.luma_min == 0.0 and mask_legacy.luma_max == 1.0 and mask_legacy.edge_aware is False

    ext_spec = {
        **mask_action(),
        "luma_min": 0.0,
        "luma_max": 0.34,
        "luma_feather": 0.08,
        "edge_aware": True,
    }
    action_ext, = resolve_actions([ext_spec], values)
    mask_ext = action_ext.new_value[0]
    assert mask_ext.luma_max == 0.34 and mask_ext.luma_feather == 0.08 and mask_ext.edge_aware is True

    updated_vals = replace(values, local_gradients=(mask_ext,))
    action_edit, = resolve_actions([
        {"operation": "set", "parameter": f"local_gradients.{mask_ext.id}.luma_max", "value": 0.28},
        {"operation": "add", "parameter": f"local_gradients.{mask_ext.id}.luma_feather", "value": -0.02},
    ], updated_vals)
    assert action_edit.new_value[0].luma_max == 0.28
    assert abs(action_edit.new_value[0].luma_feather - 0.06) < 1e-6


def test_coach_action_items_grouping_and_selective_subset_composition():
    from photocoach.coach_actions import (
        MaskCapacityError,
        apply_action_subset,
        compose_action_subset,
        extract_action_items,
        group_action_items,
    )
    from photocoach.composition import Composition
    from photocoach.spots import SpotRemoval

    existing_mask = RadialGradient("g-exist", "Existing", (0.1, 0.1), (0.4, 0.4), exposure_ev=0.1)
    existing_spot = SpotRemoval("s-exist", (0.3, 0.3), (0.5, 0.3))
    baseline = EditValues(
        composition=Composition((0.05, 0.05, 0.95, 0.95), angle=1.5),
        spots=(existing_spot,),
        local_gradients=(existing_mask,),
        goal="Keep crisp natural separation",
    )
    proposal = [
        {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
        {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.28], [1.0, 1.0]]},
        {"operation": "set", "parameter": "vibrance", "value": 0.18},
        {"operation": "set", "parameter": "color_mixer.blue.saturation", "value": -18.0},
        {"operation": "set", "parameter": "color_mixer.orange.lightness", "value": 12.0},
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
        mask_action(),
        {
            "operation": "create_mask",
            "kind": "linear",
            "name": "Sky Trim",
            "start": [0.5, 0.05],
            "end": [0.5, 0.45],
            "exposure_ev": -0.35,
            "warmth": -0.1,
            "highlights": -0.25,
            "shadows": 0.0,
            "inverted": False,
            "angle": 0.0,
            "feather": 0.0,
        },
        {"operation": "set", "parameter": "detail.sharpening", "value": 42.0},
        {"operation": "set", "parameter": "detail.luminance_nr", "value": 16.0},
        {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 24.0},
        {"operation": "set", "parameter": "lens_corrections.vignetting_ev", "value": -0.25},
        {"operation": "set", "parameter": f"local_gradients.{existing_mask.id}.warmth", "value": 0.25},
    ]
    full_action, = resolve_actions(proposal, baseline, size=(1200, 800))
    items = extract_action_items(full_action, baseline)
    assert len(items) == len(proposal)
    grouped = group_action_items(items)
    assert [g for g, _ in grouped] == ["light", "color", "local_masks", "lens_detail"]

    # Selecting all items matches the original action bit-exactly.
    recomposed_all = compose_action_subset(full_action, [it.id for it in items], baseline)
    assert recomposed_all == full_action

    # Partial subset mutates ONLY selected leaf fields and preserves unchecked fields/geometry/spots/goal.
    wanted_paths = {
        "exposure_ev",
        "color_mixer.blue.saturation",
        "color_grading.shadows.saturation",
        "detail.sharpening",
        f"local_gradients.{existing_mask.id}.warmth",
    }
    first_new_mask = next(it for it in items if it.kind == "append_mask")
    selected_ids = [it.id for it in items if it.path in wanted_paths or it.id == first_new_mask.id]
    subset_action = compose_action_subset(full_action, selected_ids, baseline)
    assert subset_action is not None and subset_action != full_action
    applied = apply_action_subset(baseline, full_action, selected_ids)

    assert applied.exposure_ev == pytest.approx(0.45)
    assert applied.rgb_curve == baseline.rgb_curve
    assert applied.vibrance == baseline.vibrance
    assert applied.color_mixer.bands[5][1] == pytest.approx(-18.0)  # blue saturation
    assert applied.color_mixer.bands[1][2] == pytest.approx(0.0)    # orange lightness untouched
    assert applied.color_grading.shadows.hue == pytest.approx(0.0)  # hue untouched
    assert applied.color_grading.shadows.saturation == pytest.approx(0.22)
    assert applied.detail.sharpening == pytest.approx(42.0)
    assert applied.detail.luminance_nr == pytest.approx(0.0)        # unchecked detail field untouched
    assert applied.lens_corrections == baseline.lens_corrections
    assert len(applied.local_gradients) == 2
    assert applied.local_gradients[0].warmth == pytest.approx(0.25)
    assert applied.local_gradients[1] == first_new_mask.target_value
    assert applied.composition == baseline.composition
    assert applied.spots == baseline.spots
    assert applied.goal == baseline.goal
    assert applied.base_rendering == baseline.base_rendering

    # Empty & no-op subsets return None; unknown IDs raise ValueError; mask capacity enforces 4-mask max.
    assert compose_action_subset(full_action, [], baseline) is None
    assert apply_action_subset(baseline, full_action, []) == baseline
    noop_action, = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.45}], baseline)
    assert compose_action_subset(noop_action, [noop_action.items[0].id], replace(baseline, exposure_ev=0.45)) is None
    with pytest.raises(ValueError, match="Unknown coach action item"):
        compose_action_subset(full_action, ["bad:id"], baseline)
    full_masks_base = replace(
        baseline,
        local_gradients=tuple(LinearGradient(f"m{i}", f"Mask {i}", (0.1, 0.1), (0.9, 0.9)) for i in range(4)),
    )
    with pytest.raises(MaskCapacityError):
        compose_action_subset(full_action, [first_new_mask.id], full_masks_base)

    # Lighting recipes also decompose cleanly into selectable items.
    beam_action = make_lighting_action("mountain_beam", EditValues())
    beam_items = extract_action_items(beam_action, EditValues())
    assert {g for g, _ in group_action_items(beam_items)} == {"light", "color", "local_masks"}
    beam_masks_only = [it.id for it in beam_items if it.group == "local_masks"]
    masks_only_vals = apply_action_subset(EditValues(), beam_action, beam_masks_only)
    assert masks_only_vals.exposure_ev == 0.0 and len(masks_only_vals.local_gradients) == 2

    # StateStore.apply_changes rolls back cleanly on invalid parameter mid-transaction.
    store = StateStore()
    store.activate(Path("synthetic-rollback.ARW"), "photo-rb")
    before_rev = store.current.revision
    with pytest.raises(ValueError, match="Unknown editing parameter"):
        store.apply_changes([("exposure_ev", 0.5), ("nonexistent_field", 1.0)], primary_parameter="exposure_ev")
    assert not store.gesture_active
    assert store.current.revision == before_rev
    assert store.current.exposure_ev == 0.0
    assert store.undo_stack == []

    # Legacy dotted parameter CoachAction and reordered+appended local_gradients preserve bit-exact semantics.
    from photocoach.coach_actions import CoachAction

    legacy_dotted = CoachAction(
        "legacy-dot",
        "detail.sharpening -> 30 · color_mixer.blue.saturation -> -12",
        "detail.sharpening",
        30.0,
        changes=(("detail.sharpening", 30.0), ("color_mixer.blue.saturation", -12.0)),
    )
    dotted_items = extract_action_items(legacy_dotted, baseline)
    assert [it.kind for it in dotted_items] == ["set_subparam", "set_subparam"]
    dotted_subset = compose_action_subset(legacy_dotted, [dotted_items[0].id], baseline)
    assert dotted_subset is not None
    dotted_vals = apply_action_subset(baseline, legacy_dotted, [dotted_items[0].id])
    assert dotted_vals.detail.sharpening == pytest.approx(30.0)
    assert dotted_vals.color_mixer.bands[5][1] == baseline.color_mixer.bands[5][1]

    g1 = LinearGradient("g1", "One", (0.1, 0.1), (0.5, 0.5))
    g2 = LinearGradient("g2", "Two", (0.2, 0.2), (0.8, 0.8))
    g3 = LinearGradient("g3", "Three", (0.3, 0.3), (0.9, 0.9))
    base_two = replace(baseline, local_gradients=(g1, g2))
    reordered = CoachAction(
        "legacy-reorder",
        "Reorder and add mask",
        "local_gradients",
        (g2, g1, g3),
        changes=(("local_gradients", (g2, g1, g3)),),
    )
    reorder_items = extract_action_items(reordered, base_two)
    assert len(reorder_items) == 1 and reorder_items[0].kind == "set_field"
    assert [g.id for g in apply_action_subset(base_two, reordered, [reorder_items[0].id]).local_gradients] == ["g2", "g1", "g3"]

    # Mask capacity boundary: 3 existing + 1 selected succeeds; 3 existing + 2 selected raises MaskCapacityError.
    three_masks_base = replace(
        baseline,
        local_gradients=tuple(LinearGradient(f"b{i}", f"Base {i}", (0.1, 0.1), (0.9, 0.9)) for i in range(3)),
    )
    two_new_masks_action, = resolve_actions(
        [
            mask_action(),
            {
                "operation": "create_mask",
                "kind": "linear",
                "name": "Top Sky",
                "start": [0.5, 0.1],
                "end": [0.5, 0.5],
                "exposure_ev": -0.3,
                "warmth": 0.0,
                "highlights": -0.1,
                "shadows": 0.0,
                "inverted": False,
                "angle": 0.0,
                "feather": 0.0,
            },
        ],
        EditValues(),
    )
    two_new_items = extract_action_items(two_new_masks_action, three_masks_base)
    assert len(apply_action_subset(three_masks_base, two_new_masks_action, [two_new_items[0].id]).local_gradients) == 4
    with pytest.raises(MaskCapacityError):
        compose_action_subset(two_new_masks_action, [it.id for it in two_new_items], three_masks_base)
    with pytest.raises(ValueError):
        compose_action_subset(full_action, "not-a-sequence", baseline)





def test_round35_candidate_steering_and_style_drift():
    from photocoach.coach import validate_candidate_refinement_context
    from photocoach.coach_actions import (
        CANDIDATE_STEER_LABELS,
        CANDIDATE_STEER_ORDER,
        build_candidate_refinement_context,
        build_candidate_steering_question,
        candidate_steer_available,
        candidate_style_drift,
        extract_action_items,
        format_refine_drift_notice,
        values_after_action,
    )
    from photocoach.gradients import RadialGradient

    assert CANDIDATE_STEER_ORDER == ("subtler", "stronger", "protect_highlights", "tighter_mask", "keep_colors")
    assert set(CANDIDATE_STEER_LABELS) == set(CANDIDATE_STEER_ORDER)

    base = EditValues(base_rendering="natural_v1")
    light_act, = resolve_actions([
        {"operation": "set", "parameter": "exposure_ev", "value": 0.30},
        {"operation": "set", "parameter": "highlights", "value": -0.20},
        {"operation": "set", "parameter": "vibrance", "value": 0.25},
    ], base)
    light_items = extract_action_items(light_act, base)
    assert candidate_steer_available("protect_highlights", light_items) is True
    assert candidate_steer_available("tighter_mask", light_items) is False
    assert candidate_steer_available("unknown_steer", light_items) is False

    mask_act, = resolve_actions([
        {"operation": "set", "parameter": "contrast", "value": 0.12},
        {
            "operation": "create_mask", "kind": "radial", "name": "Subject Key",
            "start": [0.25, 0.25], "end": [0.75, 0.75],
            "exposure_ev": 0.35, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
            "inverted": False, "angle": 0.0, "feather": 0.75,
            "luma_min": 0.0, "luma_max": 0.70, "luma_feather": 0.12, "edge_aware": True,
        },
    ], base)
    mask_items = extract_action_items(mask_act, base)
    assert candidate_steer_available("tighter_mask", mask_items) is True

    # Bounded EN/ZH steering prompts with truncation
    long_targets = [f"Target {i} " + ("x" * 90) for i in range(8)]
    q_en = build_candidate_steering_question(
        "protect_highlights", trial_index=2, score=88.5, can_apply=True, target_labels=long_targets, lang="en"
    )
    q_zh = build_candidate_steering_question(
        "protect_highlights", trial_index=2, score=88.5, can_apply=True, target_labels=long_targets, lang="zh"
    )
    assert len(q_en) <= 2000 and "Refine Trial 2 (88.5/100, valid)" in q_en and "(+2 more)" in q_en
    assert len(q_zh) <= 2000 and "继续微调试调 2（88.5/100，通过核验）" in q_zh and "另有 2 项" in q_zh
    with pytest.raises(ValueError, match="Unknown candidate steer"):
        build_candidate_steering_question("bad_steer")

    # Context builder + strict schema/security validator
    anchor_light = values_after_action(base, light_act)
    assert anchor_light is not None
    ctx = build_candidate_refinement_context(
        "protect_highlights", base, anchor_light,
        trial_index=2, candidate_score=88.5, candidate_can_apply=True,
        selected_subset_only=False, target_labels=("Exposure +0.30 EV", "Highlights -0.20"),
    )
    validated = validate_candidate_refinement_context(ctx)
    assert validated == ctx and validated is not ctx
    assert validate_candidate_refinement_context(None) is None
    with pytest.raises(ValueError):
        validate_candidate_refinement_context({**ctx, "steer_id": "invalid"})
    with pytest.raises(ValueError):
        validate_candidate_refinement_context({**ctx, "candidate_score": float("nan")})
    with pytest.raises(ValueError):
        validate_candidate_refinement_context({**ctx, "base_parameters": {**ctx["base_parameters"], "photo_id": "leak"}})

    # Style-drift verification across protect_highlights, subtler, stronger, keep_colors, and tighter_mask (fresh UUIDs)
    good_hl = replace(anchor_light, highlights=-0.42, whites=-0.15)
    dr_ok = candidate_style_drift("protect_highlights", base, anchor_light, good_hl)
    assert dr_ok["within_scope"] is True and dr_ok["out_of_scope"] == [] and set(dr_ok["changed"]) == {"highlights", "whites"}
    bad_hl = replace(anchor_light, highlights=-0.42, saturation=1.35)
    dr_bad = candidate_style_drift("protect_highlights", base, anchor_light, bad_hl)
    assert dr_bad["within_scope"] is False and "saturation" in dr_bad["out_of_scope"]

    # Subtler shrinks toward base; uninvited non-scalar root or magnitude overshoot fails
    subtler_ok = replace(base, exposure_ev=0.18, highlights=-0.10, vibrance=0.12)
    assert candidate_style_drift("subtler", base, anchor_light, subtler_ok)["within_scope"] is True
    subtler_overshoot = replace(base, exposure_ev=0.50, highlights=-0.10, vibrance=0.12)
    assert candidate_style_drift("subtler", base, anchor_light, subtler_overshoot)["within_scope"] is False
    subtler_uninvited = replace(subtler_ok, rgb_curve=((0.0, 0.0), (0.5, 0.58), (1.0, 1.0)))
    dr_uninv = candidate_style_drift("subtler", base, anchor_light, subtler_uninvited)
    assert dr_uninv["within_scope"] is False and "rgb_curve" in dr_uninv["out_of_scope"]

    # Stronger grows in same direction; reversing sign fails
    stronger_ok = replace(base, exposure_ev=0.45, highlights=-0.30, vibrance=0.35)
    assert candidate_style_drift("stronger", base, anchor_light, stronger_ok)["within_scope"] is True
    stronger_rev = replace(base, exposure_ev=-0.20, highlights=-0.30, vibrance=0.35)
    assert candidate_style_drift("stronger", base, anchor_light, stronger_rev)["within_scope"] is False

    # Keep colors preserves vibrance/saturation/WB/grading and allows light refinements
    keep_ok = replace(anchor_light, shadows=0.20, contrast=0.10)
    assert candidate_style_drift("keep_colors", base, anchor_light, keep_ok)["within_scope"] is True
    keep_bad = replace(anchor_light, shadows=0.20, vibrance=0.05)
    assert candidate_style_drift("keep_colors", base, anchor_light, keep_bad)["within_scope"] is False

    # Tighter mask pairs uncommitted newly-added radial masks across fresh UUIDs
    anchor_mask = values_after_action(base, mask_act)
    assert anchor_mask is not None
    orig_m = anchor_mask.local_gradients[0]
    tighter_m = replace(orig_m, id="fresh_uuid_turn2", feather=0.38)
    assert candidate_style_drift(
        "tighter_mask", base, anchor_mask, replace(anchor_mask, local_gradients=(tighter_m,))
    )["within_scope"] is True
    wider_m = replace(orig_m, id="fresh_uuid_turn2", feather=0.92)
    dr_wide = candidate_style_drift(
        "tighter_mask", base, anchor_mask, replace(anchor_mask, local_gradients=(wider_m,))
    )
    assert dr_wide["within_scope"] is False and dr_wide["magnitude_violations"]
    drifted_ev_m = replace(orig_m, id="fresh_uuid_turn2", feather=0.38, exposure_ev=0.55)
    dr_ev = candidate_style_drift(
        "tighter_mask", base, anchor_mask, replace(anchor_mask, local_gradients=(drifted_ev_m,))
    )
    assert dr_ev["within_scope"] is False and dr_ev["out_of_scope"]

    # Missing proposal & bilingual formatting (no raw snake_case tokens)
    dr_none = candidate_style_drift("keep_colors", base, anchor_light, None)
    assert dr_none["within_scope"] is False and dr_none["has_proposal"] is False
    en_ok = format_refine_drift_notice(dr_ok, zh=False)
    zh_ok = format_refine_drift_notice(dr_ok, zh=True)
    en_bad = format_refine_drift_notice(dr_bad, zh=False)
    zh_bad = format_refine_drift_notice(dr_bad, zh=True)
    assert "stayed within scope" in en_ok and "Highlights" in en_ok and "exposure_ev" not in en_ok
    assert "在范围内保持风格一致" in zh_ok and "高光" in zh_ok
    assert "style drift detected" in en_bad and "Saturation" in en_bad
    assert "检测到风格偏移" in zh_bad and "饱和度" in zh_bad


def test_round35_adversarial_style_drift_edge_cases():
    from photocoach.coach import validate_candidate_refinement_context
    from photocoach.coach_actions import (
        build_candidate_refinement_context,
        candidate_steer_available,
        candidate_style_drift,
        extract_action_items,
        values_after_action,
    )
    from photocoach.color_grading import ColorGrading, ColorWheel
    from photocoach.gradients import LinearGradient

    base = EditValues(base_rendering="natural_v1")
    # 1. subtler rejects erasing back to baseline & mask overshoot/relocation
    mask_act, = resolve_actions([
        {
            "operation": "create_mask", "kind": "radial", "name": "Subject Key\x7f",
            "start": [0.25, 0.25], "end": [0.75, 0.75],
            "exposure_ev": 0.40, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
            "inverted": False, "angle": 0.0, "feather": 0.65,
            "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
        },
    ], base)
    anchor_m = values_after_action(base, mask_act)
    assert anchor_m is not None
    # DEL stripped cleanly from target_labels so validator accepts it
    ctx = build_candidate_refinement_context(
        "subtler", base, anchor_m, trial_index=99, candidate_score=120.0,
        target_labels=("Subject Key\x7f · +0.40 EV",),
    )
    validated = validate_candidate_refinement_context(ctx)
    assert validated["trial_index"] is None and validated["candidate_score"] == 100.0
    assert "\x7f" not in validated["selected_targets"][0]

    assert candidate_style_drift("subtler", base, anchor_m, base)["within_scope"] is False
    subtler_m_ok = replace(anchor_m.local_gradients[0], id="new_m", exposure_ev=0.22)
    assert candidate_style_drift("subtler", base, anchor_m, replace(anchor_m, local_gradients=(subtler_m_ok,)))["within_scope"] is True
    subtler_m_over = replace(anchor_m.local_gradients[0], id="new_m", exposure_ev=0.80)
    assert candidate_style_drift("subtler", base, anchor_m, replace(anchor_m, local_gradients=(subtler_m_over,)))["within_scope"] is False
    subtler_m_moved = replace(anchor_m.local_gradients[0], id="new_m", exposure_ev=0.22, start=(0.10, 0.10))
    assert candidate_style_drift("subtler", base, anchor_m, replace(anchor_m, local_gradients=(subtler_m_moved,)))["within_scope"] is False

    # 2. subtler checks color_grading numeric subfields
    anchor_cg = replace(base, color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.30, 0.0)))
    cg_ok = replace(base, color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.15, 0.0)))
    cg_over = replace(base, color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.55, 0.0)))
    assert candidate_style_drift("subtler", base, anchor_cg, cg_ok)["within_scope"] is True
    assert candidate_style_drift("subtler", base, anchor_cg, cg_over)["within_scope"] is False

    # 3. keep_colors rejects base_rendering swap and mask warmth shift
    assert candidate_style_drift("keep_colors", base, anchor_m, replace(anchor_m, base_rendering="legacy_v1"))["within_scope"] is False
    warm_m = replace(anchor_m.local_gradients[0], id="new_m", exposure_ev=0.30, warmth=0.45)
    dr_warm = candidate_style_drift("keep_colors", base, anchor_m, replace(anchor_m, local_gradients=(warm_m,)))
    assert dr_warm["within_scope"] is False and any("warmth" in x for x in dr_warm["out_of_scope"])

    # 4. tighter_mask disabled for plain LinearGradient without luma_range & rejects no-op luma_feather edit
    lin_act, = resolve_actions([
        {
            "operation": "create_mask", "kind": "linear", "name": "Sky Grad",
            "start": [0.0, 0.0], "end": [0.0, 0.5],
            "exposure_ev": -0.35, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
            "inverted": False, "angle": 0.0, "feather": 0.0,
            "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
        },
    ], base)
    assert candidate_steer_available("tighter_mask", extract_action_items(lin_act, base)) is False
    anchor_lin = values_after_action(base, lin_act)
    assert anchor_lin is not None
    noop_lf = replace(anchor_lin.local_gradients[0], id="new_l", luma_feather=0.05)
    assert candidate_style_drift("tighter_mask", base, anchor_lin, replace(anchor_lin, local_gradients=(noop_lf,)))["within_scope"] is False


def test_subtler_stronger_curve_detail_lens_and_grading_magnitude_drift():
    from photocoach.coach_actions import candidate_style_drift, format_refine_drift_notice
    from photocoach.color_grading import ColorGrading, ColorWheel
    from photocoach.color_mixer import ColorMixer
    from photocoach.detail import DetailControls
    from photocoach.lens import LensCorrections

    base = EditValues(base_rendering="natural_v1")

    # 1. rgb_curve: amplified, flipped, added overshooting knot, valid shrink/grow
    anc_curve = replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.60), (1.0, 1.0)))
    dr_amp = candidate_style_drift("subtler", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.95), (1.0, 1.0))))
    assert dr_amp["within_scope"] is False and dr_amp["out_of_scope"] == [] and dr_amp["magnitude_violations"] == ["rgb_curve"]
    dr_flip = candidate_style_drift("subtler", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.10), (1.0, 1.0))))
    assert dr_flip["within_scope"] is False and "rgb_curve" in dr_flip["magnitude_violations"]
    dr_ok_sub = candidate_style_drift("subtler", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.54), (1.0, 1.0))))
    assert dr_ok_sub["within_scope"] is True and dr_ok_sub["magnitude_violations"] == []
    dr_ok_sub_knot = candidate_style_drift(
        "subtler", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.25, 0.27), (0.5, 0.55), (1.0, 1.0)))
    )
    assert dr_ok_sub_knot["within_scope"] is True
    dr_bad_knot = candidate_style_drift(
        "subtler", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.25, 0.35), (0.5, 0.55), (1.0, 1.0)))
    )
    assert dr_bad_knot["within_scope"] is False and dr_bad_knot["magnitude_violations"] == ["rgb_curve"]
    dr_str_shrunk = candidate_style_drift("stronger", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.52), (1.0, 1.0))))
    assert dr_str_shrunk["within_scope"] is False and "rgb_curve" in dr_str_shrunk["magnitude_violations"]
    dr_str_flip = candidate_style_drift("stronger", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.30), (1.0, 1.0))))
    assert dr_str_flip["within_scope"] is False and "rgb_curve" in dr_str_flip["magnitude_violations"]
    dr_str_ok = candidate_style_drift("stronger", base, anc_curve, replace(base, rgb_curve=((0.0, 0.0), (0.5, 0.72), (1.0, 1.0))))
    assert dr_str_ok["within_scope"] is True

    # Exact piecewise-linear S-curve zero-crossing strictly between knots (0.3, 0.7) -> x_zero = 0.5
    anc_scurve = replace(base, rgb_curve=((0.0, 0.0), (0.3, 0.20), (0.7, 0.80), (1.0, 1.0)))
    scurve_ok = replace(base, rgb_curve=((0.0, 0.0), (0.3, 0.25), (0.7, 0.75), (1.0, 1.0)))
    assert candidate_style_drift("subtler", base, anc_scurve, scurve_ok)["within_scope"] is True
    # Both knots shrink toward identity (-0.04 vs -0.10, +0.06 vs +0.10), yet crossing shifts from 0.5 -> 0.46
    scurve_shift_sub = replace(base, rgb_curve=((0.0, 0.0), (0.3, 0.26), (0.7, 0.76), (1.0, 1.0)))
    dr_shift_sub = candidate_style_drift("subtler", base, anc_scurve, scurve_shift_sub)
    assert dr_shift_sub["within_scope"] is False and dr_shift_sub["magnitude_violations"] == ["rgb_curve"]
    # Both knots grow (-0.15 vs -0.10, +0.12 vs +0.10), yet crossing shifts at x_zero = 0.5 (ref = -0.015)
    scurve_shift_str = replace(base, rgb_curve=((0.0, 0.0), (0.3, 0.15), (0.7, 0.82), (1.0, 1.0)))
    dr_shift_str = candidate_style_drift("stronger", base, anc_scurve, scurve_shift_str)
    assert dr_shift_str["within_scope"] is False and dr_shift_str["magnitude_violations"] == ["rgb_curve"]

    # 2. detail: all 4 numeric fields
    anc_det = replace(base, detail=DetailControls(sharpening=40.0, masking=20.0, luminance_nr=20.0, chroma_nr=15.0))
    det_amp = replace(base, detail=DetailControls(sharpening=100.0, masking=80.0, luminance_nr=80.0, chroma_nr=90.0))
    dr_det_amp = candidate_style_drift("subtler", base, anc_det, det_amp)
    assert dr_det_amp["within_scope"] is False and dr_det_amp["out_of_scope"] == []
    assert dr_det_amp["magnitude_violations"] == [
        "detail.sharpening", "detail.masking", "detail.luminance_nr", "detail.chroma_nr",
    ]
    det_sub_ok = replace(base, detail=DetailControls(sharpening=20.0, masking=10.0, luminance_nr=10.0, chroma_nr=8.0))
    assert candidate_style_drift("subtler", base, anc_det, det_sub_ok)["within_scope"] is True
    det_str_shrunk = replace(base, detail=DetailControls(sharpening=10.0, masking=5.0, luminance_nr=5.0, chroma_nr=5.0))
    dr_det_str = candidate_style_drift("stronger", base, anc_det, det_str_shrunk)
    assert dr_det_str["within_scope"] is False and len(dr_det_str["magnitude_violations"]) == 4
    det_str_ok = replace(base, detail=DetailControls(sharpening=60.0, masking=30.0, luminance_nr=35.0, chroma_nr=25.0))
    assert candidate_style_drift("stronger", base, anc_det, det_str_ok)["within_scope"] is True
    base_det = replace(base, detail=DetailControls(masking=40.0))
    anc_det_neg = replace(base, detail=DetailControls(masking=20.0))
    assert candidate_style_drift("subtler", base_det, anc_det_neg, replace(base, detail=DetailControls(masking=50.0)))["within_scope"] is False

    # 3. lens_corrections: all 4 numeric fields
    anc_lens = replace(base, lens_corrections=LensCorrections(distortion=20.0, vignetting_ev=-0.6, ca_red=30.0, ca_blue=-20.0))
    lens_amp = replace(base, lens_corrections=LensCorrections(distortion=80.0, vignetting_ev=-2.0, ca_red=100.0, ca_blue=-90.0))
    dr_lens_amp = candidate_style_drift("subtler", base, anc_lens, lens_amp)
    assert dr_lens_amp["within_scope"] is False and dr_lens_amp["out_of_scope"] == []
    assert dr_lens_amp["magnitude_violations"] == [
        "lens_corrections.distortion", "lens_corrections.vignetting_ev",
        "lens_corrections.ca_red", "lens_corrections.ca_blue",
    ]
    lens_flip = replace(base, lens_corrections=LensCorrections(distortion=-10.0, vignetting_ev=0.4, ca_red=-15.0, ca_blue=15.0))
    dr_lens_flip = candidate_style_drift("subtler", base, anc_lens, lens_flip)
    assert dr_lens_flip["within_scope"] is False and len(dr_lens_flip["magnitude_violations"]) == 4
    lens_sub_ok = replace(base, lens_corrections=LensCorrections(distortion=10.0, vignetting_ev=-0.3, ca_red=15.0, ca_blue=-10.0))
    assert candidate_style_drift("subtler", base, anc_lens, lens_sub_ok)["within_scope"] is True
    dr_lens_str = candidate_style_drift("stronger", base, anc_lens, lens_sub_ok)
    assert dr_lens_str["within_scope"] is False and len(dr_lens_str["magnitude_violations"]) == 4
    lens_str_ok = replace(base, lens_corrections=LensCorrections(distortion=35.0, vignetting_ev=-0.9, ca_red=45.0, ca_blue=-35.0))
    assert candidate_style_drift("stronger", base, anc_lens, lens_str_ok)["within_scope"] is True

    # 4. color_grading.{blend, balance}
    anc_cg = replace(base, color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.30, 0.0), blend=0.7, balance=0.3))
    cg_amp = replace(base, color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.15, 0.0), blend=1.0, balance=0.8))
    dr_cg_amp = candidate_style_drift("subtler", base, anc_cg, cg_amp)
    assert dr_cg_amp["within_scope"] is False
    assert dr_cg_amp["magnitude_violations"] == ["color_grading.balance", "color_grading.blend"]
    cg_ok = replace(base, color_grading=ColorGrading(shadows=ColorWheel(210.0, 0.15, 0.0), blend=0.6, balance=0.15))
    assert candidate_style_drift("subtler", base, anc_cg, cg_ok)["within_scope"] is True
    dr_cg_str = candidate_style_drift("stronger", base, anc_cg, cg_ok)
    assert dr_cg_str["within_scope"] is False
    assert {"color_grading.blend", "color_grading.balance"} <= set(dr_cg_str["magnitude_violations"])

    # 5. Scope guard: uninvited roots appear ONLY in out_of_scope (no duplicate magnitude_violations)
    anc_mix = replace(base, color_mixer=ColorMixer(bands=((0.2, 0.0, 0.0),) + ((0.0, 0.0, 0.0),) * 7))
    uninv = replace(
        base,
        rgb_curve=anc_curve.rgb_curve,
        detail=anc_det.detail,
        lens_corrections=anc_lens.lens_corrections,
        color_grading=ColorGrading(blend=0.8, balance=0.4),
    )
    dr_uninv = candidate_style_drift("subtler", base, anc_mix, uninv)
    assert dr_uninv["within_scope"] is False
    assert set(dr_uninv["out_of_scope"]) >= {"rgb_curve", "detail", "lens_corrections", "color_grading"}
    assert dr_uninv["magnitude_violations"] == []

    # 6. Token bounds & EN/ZH user-facing notice formatting (no raw snake_case tokens)
    for dr, en_label, zh_label in (
        (dr_amp, "RGB curve", "RGB 曲线"),
        (dr_det_amp, "Detail", "细节"),
        (dr_lens_amp, "Lens corrections", "镜头校正"),
        (dr_cg_amp, "Color Grading", "三色调色"),
    ):
        assert len(dr["magnitude_violations"]) <= 32
        assert all(len(t) <= 64 for t in dr["magnitude_violations"])
        en_txt = format_refine_drift_notice(dr, zh=False)
        zh_txt = format_refine_drift_notice(dr, zh=True)
        assert en_label in en_txt and zh_label in zh_txt
        for raw_tok in ("rgb_curve", "luminance_nr", "chroma_nr", "vignetting_ev", "lens_corrections", "color_grading"):
            assert raw_tok not in en_txt and raw_tok not in zh_txt


def test_order_independent_mask_staging_and_duplicate_control_errors():
    base_mask = LinearGradient(
        "m1", "Shadow Band", (0.1, 0.8), (0.9, 0.2),
        exposure_ev=0.20, luma_min=0.0, luma_max=0.25, luma_feather=0.08,
    )
    base = EditValues(base_rendering="natural_v1", local_gradients=(base_mask,))

    # luma_min raised above old luma_max BEFORE luma_max is raised succeeds atomically.
    reordered = [
        {"operation": "set", "parameter": "local_gradients.m1.luma_min", "value": 0.55},
        {"operation": "set", "parameter": "local_gradients.m1.luma_max", "value": 0.95},
    ]
    resolved, = resolve_actions(reordered, base)
    after = values_after_action(base, resolved)
    assert after is not None and after.local_gradients[0].luma_min == 0.55 and after.local_gradients[0].luma_max == 0.95

    # Inverted combined pair is still rejected.
    with pytest.raises(CoachActionValueError) as exc_inv:
        resolve_actions([
            {"operation": "set", "parameter": "local_gradients.m1.luma_min", "value": 0.85},
            {"operation": "set", "parameter": "local_gradients.m1.luma_max", "value": 0.40},
        ], base)
    assert exc_inv.value.reason == "out_of_range" or "luma" in str(exc_inv.value).lower()

    # compose_action_subset also stages patch_mask fields atomically across orderings.
    from photocoach.coach_actions import extract_action_items
    subset_items = extract_action_items(resolved, base)
    subset_act = compose_action_subset(resolved, [it.id for it in subset_items], base)
    assert subset_act is not None
    subset_after = values_after_action(base, subset_act)
    assert subset_after is not None and subset_after.local_gradients[0].luma_min == 0.55 and subset_after.local_gradients[0].luma_max == 0.95

    # Duplicate set_curve / set_wb raise CoachActionValueError(reason="duplicate_control").
    with pytest.raises(CoachActionValueError) as exc_curve:
        resolve_actions([
            {"operation": "set_curve", "points": [[0.0, 0.0], [0.5, 0.55], [1.0, 1.0]]},
            {"operation": "set_curve", "points": [[0.0, 0.0], [0.5, 0.45], [1.0, 1.0]]},
        ], base)
    assert exc_curve.value.reason == "duplicate_control" and str(exc_curve.value) == "Conflicting actions."

    with pytest.raises(CoachActionValueError) as exc_wb:
        resolve_actions([
            {"operation": "set_wb", "mode": "camera", "gains": [1.0, 1.0, 1.0]},
            {"operation": "set_wb", "mode": "custom", "gains": [1.1, 1.0, 0.9]},
        ], base)
    assert exc_wb.value.reason == "duplicate_control" and str(exc_wb.value) == "Conflicting actions."


def test_detect_action_conflicts_all_rules_and_zero_false_positives():
    from photocoach.agent_eval import _FULL_RETOUCH_PASS2

    base = EditValues(base_rendering="natural_v1")

    def _codes(raw_actions, start=base):
        act, = resolve_actions(raw_actions, start)
        cand = values_after_action(start, act)
        assert cand is not None
        return {c.code: c for c in detect_action_conflicts(raw_actions, start, cand)}

    # 1. exposure_curve_conflict
    c1 = _codes([
        {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
        {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
    ])
    assert c1["exposure_curve_conflict"].severity == "block"

    # 2. contrast_curve_conflict
    c2 = _codes([
        {"operation": "set", "parameter": "contrast", "value": 0.55},
        {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.35], [0.75, 0.65], [1.0, 1.0]]},
    ])
    assert c2["contrast_curve_conflict"].severity == "block"

    # 3. monochrome_color_conflict
    c3 = _codes([
        {"operation": "set", "parameter": "saturation", "value": 0.0},
        {"operation": "set", "parameter": "vibrance", "value": 0.35},
    ])
    assert c3["monochrome_color_conflict"].severity == "block"

    # 4. dead_color_wheel_hue
    c4 = _codes([
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215.0},
    ])
    assert c4["dead_color_wheel_hue"].severity == "block"

    # 5. tone_slider_opposition
    c5 = _codes([
        {"operation": "set", "parameter": "exposure_ev", "value": 0.95},
        {"operation": "set", "parameter": "highlights", "value": -0.65},
        {"operation": "set", "parameter": "shadows", "value": -0.55},
    ])
    assert c5["tone_slider_opposition"].severity == "block"

    # 6. wb_grading_conflict: moderate warns, severe blocks
    c6_warn = _codes([
        {"operation": "set_wb", "mode": "custom", "gains": [1.32, 1.0, 0.72]},
        {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 210.0},
        {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.45},
    ])
    assert c6_warn["wb_grading_conflict"].severity == "warn"
    c6_block = _codes([
        {"operation": "set_wb", "mode": "custom", "gains": [1.55, 1.0, 0.66]},
        {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 210.0},
        {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.62},
    ])
    assert c6_block["wb_grading_conflict"].severity == "block"

    # 7. local_mask_self_cancel
    c7 = _codes([
        {
            "operation": "create_mask", "kind": "radial", "name": "Key +",
            "start": [0.25, 0.20], "end": [0.75, 0.80], "exposure_ev": 0.70,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
        {
            "operation": "create_mask", "kind": "radial", "name": "Key -",
            "start": [0.26, 0.21], "end": [0.74, 0.79], "exposure_ev": -0.65,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
    ])
    assert c7["local_mask_self_cancel"].severity == "block"

    # 8. no_op_mask
    c8 = _codes([
        {
            "operation": "create_mask", "kind": "radial", "name": "Empty",
            "start": [0.25, 0.20], "end": [0.75, 0.80], "exposure_ev": 0.0,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.80, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
    ])
    assert c8["no_op_mask"].severity == "block"

    assert set(ACTION_CONFLICT_CODES) == {
        "exposure_curve_conflict", "contrast_curve_conflict", "monochrome_color_conflict",
        "dead_color_wheel_hue", "tone_slider_opposition", "wb_grading_conflict",
        "local_mask_self_cancel", "no_op_mask",
    }

    # Guidance deduplicates and respects <= 420 char bound.
    all_conflicts = tuple(list(c1.values()) + list(c2.values()) + list(c3.values()) + list(c4.values()) + list(c5.values()) + list(c6_block.values()) + list(c7.values()) + list(c8.values()) + list(c1.values()))
    guidance = format_action_conflict_guidance(all_conflicts)
    assert 0 < len(guidance) <= 420

    # Zero false positives across all 5 built-in presets, split-toned B&W, neutral hue reset,
    # non-overlapping opposing masks, inverted ambient falloff pair, and _FULL_RETOUCH_PASS2.
    for preset in builtin_presets():
        assert detect_action_conflicts(None, base, preset.values) == (), preset.name
    assert _codes([
        {"operation": "set", "parameter": "saturation", "value": 0.0},
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.18},
    ]) == {}
    graded_base = replace(base, color_grading=ColorGrading(shadows=ColorWheel(215.0, 0.25, 0.0)))
    assert _codes([
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 0.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.0},
    ], start=graded_base) == {}
    assert _codes([
        {
            "operation": "create_mask", "kind": "radial", "name": "Left +",
            "start": [0.05, 0.20], "end": [0.35, 0.80], "exposure_ev": 0.55,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.70, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
        {
            "operation": "create_mask", "kind": "radial", "name": "Right -",
            "start": [0.65, 0.20], "end": [0.95, 0.80], "exposure_ev": -0.55,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.70, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
    ]) == {}
    assert _codes([
        {
            "operation": "create_mask", "kind": "radial", "name": "Subject Key",
            "start": [0.25, 0.20], "end": [0.75, 0.80], "exposure_ev": 0.45,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": False,
            "angle": 0.0, "feather": 0.85, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
        {
            "operation": "create_mask", "kind": "radial", "name": "Ambient Falloff",
            "start": [0.25, 0.20], "end": [0.75, 0.80], "exposure_ev": -0.40,
            "warmth": 0.0, "highlights": 0.0, "shadows": 0.0, "inverted": True,
            "angle": 0.0, "feather": 0.85, "luma_min": 0.0, "luma_max": 1.0,
            "luma_feather": 0.15, "edge_aware": False,
        },
    ]) == {}
    assert _codes(_FULL_RETOUCH_PASS2) == {}

    # Review regressions: cross-axis WB+grading stays warn, dead hue reset to 0 allowed,
    # compose_action_subset preserves key order when patch_mask precedes a scalar action,
    # and resolve_actions attributes combined luma_min/luma_max error to the luma action index.
    cross_axis = _codes([
        {"operation": "set_wb", "mode": "custom", "gains": [1.30, 1.0, 0.62]},
        {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 300.0},
        {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.60},
    ])
    assert cross_axis["wb_grading_conflict"].severity == "warn"
    dead_hue_base = replace(base, color_grading=ColorGrading(shadows=ColorWheel(215.0, 0.0, 0.0)))
    assert _codes([{"operation": "set", "parameter": "color_grading.shadows.hue", "value": 0.0}], start=dead_hue_base) == {}

    from photocoach.coach_actions import extract_action_items
    m_base = EditValues(
        base_rendering="natural_v1",
        local_gradients=(LinearGradient("m1", "M1", (0.1, 0.8), (0.9, 0.2), exposure_ev=0.2, luma_min=0.0, luma_max=0.25),),
    )
    mixed_raw = [
        {"operation": "set", "parameter": "local_gradients.m1.luma_min", "value": 0.55},
        {"operation": "set", "parameter": "exposure_ev", "value": 0.20},
        {"operation": "set", "parameter": "local_gradients.m1.luma_max", "value": 0.95},
    ]
    mixed_act, = resolve_actions(mixed_raw, m_base)
    mixed_items = extract_action_items(mixed_act, m_base)
    recomp = compose_action_subset(mixed_act, [it.id for it in mixed_items], m_base)
    assert recomp == mixed_act and recomp.id == mixed_act.id
    with pytest.raises(CoachActionValueError) as exc_attr:
        resolve_actions([
            {"operation": "set", "parameter": "local_gradients.m1.luma_min", "value": 0.90},
            {"operation": "set", "parameter": "local_gradients.m1.exposure_ev", "value": 0.50},
        ], m_base)
    assert exc_attr.value.path == "actions[0].value"


def test_detect_action_conflicts_reversed_linear_chromatic_multipair_and_recipes():
    from photocoach.coach_actions import build_overhead_spotlight_actions
    from photocoach.composition import Composition
    from photocoach.gradients import BrushMask, BrushStroke, RenderGeometry, gradient_weight

    base = EditValues(base_rendering="natural_v1")
    geo_sq = RenderGeometry.full((100, 100), Composition(), (100, 100))
    geo_32 = RenderGeometry.full((150, 100), Composition(), (150, 100))

    def _mask_spec(
        kind: str,
        name: str,
        start: list[float],
        end: list[float],
        *,
        inverted: bool = False,
        exposure_ev: float = 0.0,
        highlights: float = 0.0,
        shadows: float = 0.0,
        warmth: float = 0.0,
        feather: float | None = None,
        luma_min: float = 0.0,
        luma_max: float = 1.0,
        luma_feather: float = 0.15,
        edge_aware: bool = False,
    ) -> dict:
        if feather is None:
            feather = 0.80 if kind == "radial" else 0.0
        return {
            "operation": "create_mask",
            "kind": kind,
            "name": name,
            "start": start,
            "end": end,
            "exposure_ev": exposure_ev,
            "highlights": highlights,
            "shadows": shadows,
            "warmth": warmth,
            "inverted": inverted,
            "angle": 0.0,
            "feather": feather,
            "luma_min": luma_min,
            "luma_max": luma_max,
            "luma_feather": luma_feather,
            "edge_aware": edge_aware,
        }

    def _conflicts(raw_actions, start=base):
        act, = resolve_actions(raw_actions, start)
        cand = values_after_action(start, act)
        assert cand is not None
        return detect_action_conflicts(raw_actions, start, cand), cand

    # 1. Physics parity: reversed+inverted vertical, horizontal, diagonal twins + jitter
    for label, s, e in (
        ("vert", [0.50, 0.10], [0.50, 0.60]),
        ("horiz", [0.15, 0.50], [0.75, 0.50]),
        ("diag", [0.15, 0.20], [0.80, 0.75]),
    ):
        g1 = LinearGradient(f"{label}1", f"{label} A", tuple(s), tuple(e), inverted=False, exposure_ev=0.55)
        g2 = LinearGradient(f"{label}2", f"{label} B", tuple(e), tuple(s), inverted=True, exposure_ev=-0.55)
        for geo in (geo_sq, geo_32):
            np.testing.assert_allclose(gradient_weight(g1, geo), gradient_weight(g2, geo), atol=1e-6)
        found, _ = _conflicts([
            _mask_spec("linear", f"{label} A", s, e, inverted=False, exposure_ev=0.55),
            _mask_spec("linear", f"{label} B", e, s, inverted=True, exposure_ev=-0.55),
        ])
        assert len(found) == 1 and found[0].code == "local_mask_self_cancel"
        assert "align linear endpoints" in found[0].repair_hint

    jitter_found, _ = _conflicts([
        _mask_spec("linear", "Diag A", [0.15, 0.20], [0.80, 0.75], inverted=False, exposure_ev=0.55),
        _mask_spec("linear", "Diag B", [0.78, 0.77], [0.17, 0.18], inverted=True, exposure_ev=-0.55),
    ])
    assert len(jitter_found) == 1 and jitter_found[0].code == "local_mask_self_cancel"

    # Axis-aligned translated identical linear bands (vertical + horizontal)
    for label, s1, e1, s2, e2 in (
        ("vband", [0.20, 0.04], [0.20, 0.48], [0.80, 0.48], [0.80, 0.04]),
        ("hband", [0.10, 0.20], [0.55, 0.20], [0.55, 0.85], [0.10, 0.85]),
    ):
        g1 = LinearGradient(f"{label}1", f"{label} A", tuple(s1), tuple(e1), inverted=False, exposure_ev=0.50)
        g2 = LinearGradient(f"{label}2", f"{label} B", tuple(s2), tuple(e2), inverted=True, exposure_ev=-0.50)
        for geo in (geo_sq, geo_32):
            np.testing.assert_allclose(gradient_weight(g1, geo), gradient_weight(g2, geo), atol=1e-6)
        found, _ = _conflicts([
            _mask_spec("linear", f"{label} A", s1, e1, inverted=False, exposure_ev=0.50),
            _mask_spec("linear", f"{label} B", s2, e2, inverted=True, exposure_ev=-0.50),
        ])
        assert len(found) == 1 and found[0].code == "local_mask_self_cancel"

    # Complementary same-endpoints inverted LinearGradient split (incl. short len=0.08 transition)
    for s, e in (([0.50, 0.10], [0.50, 0.60]), ([0.50, 0.46], [0.50, 0.54])):
        g1 = LinearGradient("cs1", "Comp A", tuple(s), tuple(e), inverted=False, exposure_ev=0.55)
        g2 = LinearGradient("cs2", "Comp B", tuple(s), tuple(e), inverted=True, exposure_ev=-0.55)
        np.testing.assert_allclose(gradient_weight(g1, geo_32) + gradient_weight(g2, geo_32), 1.0, atol=1e-6)
        found, _ = _conflicts([
            _mask_spec("linear", "Comp A", s, e, inverted=False, exposure_ev=0.55),
            _mask_spec("linear", "Comp B", s, e, inverted=True, exposure_ev=-0.55),
        ])
        assert found == ()

    # Far perpendicularly shifted diagonal linear masks differ on 3:2 and must not false-positive
    d1 = LinearGradient("dp1", "Diag 1", (0.50, 0.00), (1.00, 0.50), inverted=False, exposure_ev=0.60)
    d2 = LinearGradient("dp2", "Diag 2", (0.00, 0.50), (0.50, 1.00), inverted=False, exposure_ev=-0.60)
    assert float(np.abs(gradient_weight(d1, geo_32) - gradient_weight(d2, geo_32)).max()) > 0.2
    found_dp, _ = _conflicts([
        _mask_spec("linear", "Diag 1", [0.50, 0.00], [1.00, 0.50], exposure_ev=0.60),
        _mask_spec("linear", "Diag 2", [0.00, 0.50], [0.50, 1.00], exposure_ev=-0.60),
    ])
    assert found_dp == ()

    # 2. Chromatic & tonal axes (warmth, highlights, shadows, multi-axis) and below-threshold pass
    for field_name, val, token in (
        ("warmth", 0.30, "warmth"),
        ("highlights", 0.35, "highlights"),
        ("shadows", 0.35, "shadows"),
    ):
        found, _ = _conflicts([
            _mask_spec("radial", "Axis +", [0.25, 0.20], [0.75, 0.80], **{field_name: val}),
            _mask_spec("radial", "Axis -", [0.26, 0.21], [0.74, 0.79], **{field_name: -val}),
        ])
        assert len(found) == 1 and found[0].code == "local_mask_self_cancel"
        assert token in found[0].message

    multi_axis, _ = _conflicts([
        _mask_spec("radial", "Dual +", [0.25, 0.20], [0.75, 0.80], exposure_ev=0.60, warmth=0.40),
        _mask_spec("radial", "Dual -", [0.26, 0.21], [0.74, 0.79], exposure_ev=-0.60, warmth=-0.40),
    ])
    assert len(multi_axis) == 1 and multi_axis[0].code == "local_mask_self_cancel"
    assert "EV" in multi_axis[0].message and "warmth" in multi_axis[0].message

    for field_name, val in (("warmth", 0.25), ("highlights", 0.30), ("shadows", 0.30)):
        below, _ = _conflicts([
            _mask_spec("radial", "Sub +", [0.25, 0.20], [0.75, 0.80], **{field_name: val}),
            _mask_spec("radial", "Sub -", [0.26, 0.21], [0.74, 0.79], **{field_name: -val}),
        ])
        assert below == ()

    # 3. Multi-pair reporting across a 4-mask proposal (no early break)
    multi_pairs, _ = _conflicts([
        _mask_spec("radial", "Rad Warm +", [0.05, 0.15], [0.40, 0.85], warmth=0.45),
        _mask_spec("radial", "Rad Warm -", [0.06, 0.16], [0.39, 0.84], warmth=-0.45),
        _mask_spec("linear", "Lin Top +", [0.50, 0.10], [0.50, 0.55], inverted=False, exposure_ev=0.60),
        _mask_spec("linear", "Lin Top -", [0.50, 0.55], [0.50, 0.10], inverted=True, exposure_ev=-0.60),
    ])
    assert len(multi_pairs) == 2
    assert all(c.code == "local_mask_self_cancel" for c in multi_pairs)
    combined_msg = " ".join(c.message for c in multi_pairs)
    for name in ("Rad Warm +", "Rad Warm -", "Lin Top +", "Lin Top -"):
        assert name in combined_msg
    assert 0 < len(format_action_conflict_guidance(multi_pairs)) <= 420

    # 4. Patched existing masks, untouched pre-existing conflicts, zeroing existing mask, narrow luma
    m_base = EditValues(
        base_rendering="natural_v1",
        local_gradients=(
            RadialGradient("pm1", "Existing +", (0.25, 0.20), (0.75, 0.80), warmth=0.40, feather=0.80),
            RadialGradient("pm2", "Existing Neutral", (0.26, 0.21), (0.74, 0.79), warmth=0.10, feather=0.80),
        ),
    )
    patched, _ = _conflicts(
        [{"operation": "set", "parameter": "local_gradients.pm2.warmth", "value": -0.40}],
        start=m_base,
    )
    assert len(patched) == 1 and patched[0].code == "local_mask_self_cancel"

    # Patching via raw_actions=None (EditValues diff) also detects patched mask cancellation
    patched_cand = replace(
        m_base,
        local_gradients=(
            m_base.local_gradients[0],
            replace(m_base.local_gradients[1], warmth=-0.40),
        ),
    )
    diff_found = detect_action_conflicts(None, m_base, patched_cand)
    assert len(diff_found) == 1 and diff_found[0].code == "local_mask_self_cancel"

    # Untouched pre-existing cancelling masks do not fire on an unrelated scalar edit
    pre_cancel = EditValues(
        base_rendering="natural_v1",
        local_gradients=(
            RadialGradient("pc1", "Old +", (0.25, 0.20), (0.75, 0.80), warmth=0.40, feather=0.80),
            RadialGradient("pc2", "Old -", (0.26, 0.21), (0.74, 0.79), warmth=-0.40, feather=0.80),
        ),
    )
    unrelated, _ = _conflicts([{"operation": "set", "parameter": "contrast", "value": 0.15}], start=pre_cancel)
    assert unrelated == ()

    # Patching an existing mask's sole non-zero field to 0.0 must NOT emit no_op_mask
    zeroed, _ = _conflicts(
        [{"operation": "set", "parameter": "local_gradients.pm2.warmth", "value": 0.0}],
        start=m_base,
    )
    assert zeroed == ()

    # Narrow identical luma-range cancelling masks block; modest boundary overlap allowed
    narrow_luma, _ = _conflicts([
        _mask_spec("radial", "Dark +", [0.25, 0.20], [0.75, 0.80], exposure_ev=0.55, luma_min=0.0, luma_max=0.20),
        _mask_spec("radial", "Dark -", [0.26, 0.21], [0.74, 0.79], exposure_ev=-0.55, luma_min=0.0, luma_max=0.20),
    ])
    assert len(narrow_luma) == 1 and narrow_luma[0].code == "local_mask_self_cancel"
    modest_luma, _ = _conflicts([
        _mask_spec("radial", "Low +", [0.25, 0.20], [0.75, 0.80], exposure_ev=0.55, luma_min=0.0, luma_max=0.50),
        _mask_spec("radial", "High -", [0.26, 0.21], [0.74, 0.79], exposure_ev=-0.55, luma_min=0.35, luma_max=1.0),
    ])
    assert modest_luma == ()

    # 5. Zero false positives across presets, all 7 lighting recipes, combined sky+fg, spotlight rigs, and BrushMask
    for preset in builtin_presets():
        assert detect_action_conflicts(None, base, preset.values) == (), preset.name

    syn = np.zeros((120, 160, 3), dtype=np.uint8)
    syn[:45] = (180, 190, 210)
    syn[45:] = (55, 65, 50)
    syn[55:95, 55:105] = (35, 30, 28)
    for rid, _, _ in LIGHTING_RECIPE_META:
        for preview in (None, syn):
            act = make_lighting_action(rid, base, preview=preview)
            ev = values_after_action(base, act)
            assert ev is not None
            assert detect_action_conflicts(None, base, ev) == (), f"{rid} preview={preview is not None}"

    sky_ev = values_after_action(base, make_lighting_action("sky_filter", base))
    assert sky_ev is not None
    sky_fg_ev = values_after_action(sky_ev, make_lighting_action("foreground_fill", sky_ev))
    assert sky_fg_ev is not None
    assert detect_action_conflicts(None, base, sky_fg_ev) == ()

    for sil in (False, True):
        rig = build_overhead_spotlight_actions(
            (0.32, 0.38, 0.68, 0.76), (0.20, 0.14),
            is_dark_subject=True, recipe="spotlight",
            sky_backed_silhouette=sil,
            subject_luma_p85=0.18 if sil else 0.28,
            backdrop_luma_p25=0.72 if sil else 0.35,
        )
        assert _conflicts(rig)[0] == ()

    brush_base = EditValues(
        base_rendering="natural_v1",
        local_gradients=(
            BrushMask("br1", "Brush +", strokes=(BrushStroke(((0.4, 0.4), (0.6, 0.6))),), exposure_ev=0.60),
        ),
    )
    brush_cand = replace(
        brush_base,
        local_gradients=(
            brush_base.local_gradients[0],
            BrushMask("br2", "Brush -", strokes=(BrushStroke(((0.4, 0.4), (0.6, 0.6))),), exposure_ev=-0.60),
        ),
    )
    assert detect_action_conflicts(None, brush_base, brush_cand) == ()

    # 6. Adversarial review regressions:
    # (a) Short linear mask at 31.7 deg mismatch must NOT trigger local_mask_self_cancel.
    short_ang_found, _ = _conflicts([
        _mask_spec("linear", "Short A", [0.50, 0.30], [0.50, 0.50], exposure_ev=0.50),
        _mask_spec("linear", "Short B", [0.50, 0.30], [0.605, 0.470], exposure_ev=-0.50),
    ])
    assert short_ang_found == ()

    # (b) Opposite-tilt translated vertical masks & 6x width mismatch must NOT trigger.
    opp_tilt, _ = _conflicts([
        _mask_spec("linear", "Tilt A", [0.00, 0.20], [0.01196, 0.59982], exposure_ev=0.50),
        _mask_spec("linear", "Tilt B", [1.00, 0.29], [0.98804, 0.68982], exposure_ev=-0.50),
    ])
    assert opp_tilt == ()
    width_mismatch, _ = _conflicts([
        _mask_spec("linear", "Thin", [0.20, 0.50], [0.20, 0.54], exposure_ev=0.50),
        _mask_spec("linear", "Wide", [0.80, 0.40], [0.80, 0.64], exposure_ev=-0.50),
    ])
    assert width_mismatch == ()

    # (c) Point-width & adjacent narrow feathered luma windows block cleanly.
    point_luma, _ = _conflicts([
        _mask_spec("radial", "Pt +", [0.25, 0.20], [0.75, 0.80], exposure_ev=0.60, luma_min=0.50, luma_max=0.50, luma_feather=0.15),
        _mask_spec("radial", "Pt -", [0.25, 0.20], [0.75, 0.80], exposure_ev=-0.60, luma_min=0.50, luma_max=0.50, luma_feather=0.15),
    ])
    assert len(point_luma) == 1 and point_luma[0].code == "local_mask_self_cancel"
    adj_narrow, _ = _conflicts([
        _mask_spec("radial", "Adj +", [0.25, 0.20], [0.75, 0.80], exposure_ev=0.60, luma_min=0.40, luma_max=0.45, luma_feather=0.15),
        _mask_spec("radial", "Adj -", [0.25, 0.20], [0.75, 0.80], exposure_ev=-0.60, luma_min=0.46, luma_max=0.51, luma_feather=0.15),
    ])
    assert len(adj_narrow) == 1 and adj_narrow[0].code == "local_mask_self_cancel"

    # (d) Below-threshold exposure, chromatic LinearGradient, mixed-code guidance non-truncation,
    # and sky_filter + foreground_fill on synthetic scene.
    sub_ev, _ = _conflicts([
        _mask_spec("radial", "SubEV +", [0.25, 0.20], [0.75, 0.80], exposure_ev=0.30),
        _mask_spec("radial", "SubEV -", [0.26, 0.21], [0.74, 0.79], exposure_ev=-0.30),
    ])
    assert sub_ev == ()
    lin_warm, _ = _conflicts([
        _mask_spec("linear", "LW +", [0.15, 0.20], [0.75, 0.20], warmth=0.35),
        _mask_spec("linear", "LW -", [0.75, 0.20], [0.15, 0.20], inverted=True, warmth=-0.35),
    ])
    assert len(lin_warm) == 1 and lin_warm[0].code == "local_mask_self_cancel" and "warmth" in lin_warm[0].message

    mixed_guidance_found, _ = _conflicts([
        {"operation": "set", "parameter": "exposure_ev", "value": 0.85},
        {"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.16], [0.50, 0.34], [0.75, 0.58], [1.0, 1.0]]},
        {"operation": "set", "parameter": "saturation", "value": 0.0},
        {"operation": "set", "parameter": "vibrance", "value": 0.35},
        _mask_spec("radial", "RW +", [0.05, 0.15], [0.40, 0.85], warmth=0.45),
        _mask_spec("radial", "RW -", [0.06, 0.16], [0.39, 0.84], warmth=-0.45),
        _mask_spec("linear", "LT +", [0.50, 0.10], [0.50, 0.55], inverted=False, exposure_ev=0.60),
        _mask_spec("linear", "LT -", [0.50, 0.55], [0.50, 0.10], inverted=True, exposure_ev=-0.60),
    ])
    mixed_guidance = format_action_conflict_guidance(mixed_guidance_found)
    assert len(mixed_guidance) <= 420 and not mixed_guidance.endswith("...")
    assert "split-toned monochrome" in mixed_guidance and "align linear endpoints" in mixed_guidance

    sky_syn = values_after_action(base, make_lighting_action("sky_filter", base, preview=syn))
    assert sky_syn is not None
    sky_fg_syn = values_after_action(sky_syn, make_lighting_action("foreground_fill", sky_syn, preview=syn))
    assert sky_fg_syn is not None
    assert detect_action_conflicts(None, base, sky_fg_syn) == ()

    # (e) Patching luma_min/luma_max into overlap and enabling a dormant conflicting mask both fire.
    luma_patch_base = EditValues(
        base_rendering="natural_v1",
        local_gradients=(
            RadialGradient("lp1", "Band A", (0.25, 0.20), (0.75, 0.80), exposure_ev=0.60, luma_min=0.0, luma_max=0.35, feather=0.80),
            RadialGradient("lp2", "Band B", (0.25, 0.20), (0.75, 0.80), exposure_ev=-0.60, luma_min=0.65, luma_max=1.0, feather=0.80),
        ),
    )
    luma_patched, _ = _conflicts([
        {"operation": "set", "parameter": "local_gradients.lp2.luma_min", "value": 0.10},
        {"operation": "set", "parameter": "local_gradients.lp2.luma_max", "value": 0.50},
    ], start=luma_patch_base)
    assert len(luma_patched) == 1 and luma_patched[0].code == "local_mask_self_cancel"

    dormant_base = EditValues(
        base_rendering="natural_v1",
        local_gradients=(
            RadialGradient("dm1", "On", (0.25, 0.20), (0.75, 0.80), exposure_ev=0.60, enabled=True, feather=0.80),
            RadialGradient("dm2", "Off", (0.25, 0.20), (0.75, 0.80), exposure_ev=-0.60, enabled=False, feather=0.80),
        ),
    )
    enabled_cand = replace(
        dormant_base,
        local_gradients=(dormant_base.local_gradients[0], replace(dormant_base.local_gradients[1], enabled=True)),
    )
    assert len(detect_action_conflicts(None, dormant_base, enabled_cand)) == 1


def _kc_apply(start: EditValues, specs: list[dict]) -> EditValues:
    from photocoach.coach_actions import values_after_action
    (act,) = resolve_actions(specs, start)
    after = values_after_action(start, act)
    assert after is not None
    return after


def _kc_rad(name: str = "Warm Anchor", **kw) -> dict:
    base = {
        "operation": "create_mask", "kind": "radial", "name": name,
        "start": [0.10, 0.20], "end": [0.45, 0.80],
        "exposure_ev": 0.0, "highlights": 0.0, "shadows": 0.0, "warmth": 0.8,
        "inverted": False, "angle": 0.0, "feather": 0.25,
        "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False,
    }
    base.update(kw)
    return base


def test_keep_colors_rejects_lost_or_shifted_local_warmth_and_luma_gates():
    from photocoach.adjustments import render_edit
    from photocoach.coach_actions import candidate_style_drift
    from photocoach.gradients import BrushMask, BrushStroke, LinearGradient, RadialGradient, RenderGeometry
    from photocoach.imaging import quantize_srgb

    base = EditValues(base_rendering="natural_v1")
    ev = {"operation": "set", "parameter": "exposure_ev", "value": 0.1}
    anchor = _kc_apply(base, [_kc_rad()])
    control = _kc_apply(base, [_kc_rad("Retained Warm"), ev])
    omitted = _kc_apply(base, [ev])

    lin = np.full((200, 320, 3), 0.18, dtype=np.float32)
    geom_c = RenderGeometry.full((320, 200), control.composition, (320, 200), control.lens_corrections.distortion)
    geom_o = RenderGeometry.full((320, 200), omitted.composition, (320, 200), omitted.lens_corrections.distortion)
    ctrl_px = quantize_srgb(render_edit(lin, control, geometry=geom_c))
    omit_px = quantize_srgb(render_edit(lin, omitted, geometry=geom_o))
    assert int(np.any(ctrl_px != omit_px, axis=2).sum()) > 5000
    assert candidate_style_drift("keep_colors", base, anchor, control)["within_scope"] is True

    # Spatial, warmth, guide, and kind changes on positive warm radial anchor
    bad_specs = [
        [ev],
        [_kc_rad(start=[0.50, 0.20], end=[0.85, 0.80]), ev],
        [_kc_rad(inverted=True), ev],
        [_kc_rad(feather=0.75), ev],
        [_kc_rad(angle=45.0), ev],
        [_kc_rad(warmth=0.3), ev],
        [_kc_rad(warmth=-0.8), ev],
        [_kc_rad(luma_min=0.3), ev],
        [_kc_rad(luma_max=0.7), ev],
        [_kc_rad(edge_aware=True), ev],
        [{**_kc_rad("Warm Linear", feather=0.0), "kind": "linear"}, ev],
    ]
    for specs in bad_specs:
        dr = candidate_style_drift("keep_colors", base, anchor, _kc_apply(base, specs))
        assert dr["within_scope"] is False and dr["out_of_scope"]

    # Active luma_feather change rejected; negative warmth and added warmth rejected
    anchor_lr = _kc_apply(base, [_kc_rad(luma_min=0.25, luma_max=0.85, luma_feather=0.15)])
    bad_lf = _kc_apply(base, [_kc_rad(luma_min=0.25, luma_max=0.85, luma_feather=0.02), ev])
    assert candidate_style_drift("keep_colors", base, anchor_lr, bad_lf)["within_scope"] is False
    anchor_neg = _kc_apply(base, [_kc_rad("Cool Anchor", warmth=-0.8)])
    neg_bad = (
        [ev],
        [_kc_rad("Cool Anchor", warmth=-0.8, inverted=True), ev],
        [_kc_rad("Cool Anchor", warmth=-0.8, start=[0.5, 0.2], end=[0.85, 0.8]), ev],
    )
    for specs in neg_bad:
        assert candidate_style_drift("keep_colors", base, anchor_neg, _kc_apply(base, specs))["within_scope"] is False
    assert candidate_style_drift("keep_colors", base, base, _kc_apply(base, [_kc_rad(warmth=0.5), ev]))["within_scope"] is False
    assert candidate_style_drift("keep_colors", base, base, _kc_apply(base, [_kc_rad(warmth=-0.5), ev]))["within_scope"] is False

    # Disabled toggle, matched disabled stored-warmth edit, retarget, duplicate drop, brush & linear
    warm_ex = RadialGradient("w_ex", "Existing Warm", (0.10, 0.20), (0.45, 0.80), enabled=True, warmth=0.8, feather=0.25)
    base_ex = replace(base, local_gradients=(warm_ex,))
    anchor_ex = replace(base_ex, exposure_ev=0.05)
    dis_off = replace(base_ex, exposure_ev=0.15, local_gradients=(replace(warm_ex, enabled=False),))
    assert candidate_style_drift("keep_colors", base_ex, anchor_ex, dis_off)["within_scope"] is False
    base_off = replace(base, local_gradients=(replace(warm_ex, enabled=False),))
    dis_on = replace(base_off, exposure_ev=0.1, local_gradients=(replace(warm_ex, enabled=True),))
    dis_warm_chg = replace(base_off, exposure_ev=0.1, local_gradients=(replace(warm_ex, enabled=False, warmth=0.2),))
    assert candidate_style_drift("keep_colors", base_off, base_off, dis_on)["within_scope"] is False
    assert candidate_style_drift("keep_colors", base_off, base_off, dis_warm_chg)["within_scope"] is False
    retarget = _kc_apply(base_ex, [
        {"operation": "set", "parameter": "local_gradients.w_ex.warmth", "value": 0.0},
        _kc_rad("Moved Warm", start=[0.50, 0.20], end=[0.85, 0.80]),
        ev,
    ])
    assert candidate_style_drift("keep_colors", base_ex, anchor_ex, retarget)["within_scope"] is False
    dup_anchor = replace(base, local_gradients=(
        RadialGradient("d1", "W1", (0.1, 0.2), (0.45, 0.8), warmth=0.5, feather=0.25),
        RadialGradient("d2", "W2", (0.1, 0.2), (0.45, 0.8), warmth=0.5, feather=0.25),
    ))
    dup_one = replace(dup_anchor, exposure_ev=0.1, local_gradients=(dup_anchor.local_gradients[0],))
    assert candidate_style_drift("keep_colors", base, dup_anchor, dup_one)["within_scope"] is False
    sa = BrushStroke(points=((0.20, 0.30), (0.35, 0.65)), radius=0.08, feather=0.5, erase=False)
    br_a = BrushMask("br_a", "Warm Brush", strokes=(sa,), warmth=0.7)
    anchor_br = replace(base, local_gradients=(br_a,))
    for bad_br in (
        BrushMask("br_b", "Warm Brush", strokes=(BrushStroke(((0.60, 0.30), (0.75, 0.65)), 0.08, 0.5, False),), warmth=0.7),
        BrushMask("br_b", "Warm Brush", strokes=(replace(sa, radius=0.12),), warmth=0.7),
        BrushMask("br_b", "Warm Brush", strokes=(replace(sa, feather=0.1),), warmth=0.7),
        BrushMask("br_b", "Warm Brush", strokes=(sa,), warmth=0.7, inverted=True),
    ):
        cand_br = replace(base, exposure_ev=0.1, local_gradients=(bad_br,))
        assert candidate_style_drift("keep_colors", base, anchor_br, cand_br)["within_scope"] is False
    assert candidate_style_drift(
        "keep_colors", base, anchor_br, replace(base, exposure_ev=0.1, local_gradients=()),
    )["within_scope"] is False
    lin_a = LinearGradient("la", "Warm Sky", (0.10, 0.20), (0.10, 0.80), warmth=0.6, inverted=False)
    lin_inv = replace(lin_a, id="lb", inverted=True)
    assert candidate_style_drift(
        "keep_colors", base, replace(base, local_gradients=(lin_a,)), replace(base, exposure_ev=0.1, local_gradients=(lin_inv,)),
    )["within_scope"] is False


def test_keep_colors_preserves_existing_base_mask_identity():
    from photocoach.coach_actions import candidate_style_drift
    from photocoach.gradients import RadialGradient

    mine = RadialGradient("mine", "User Warm", (0.10, 0.20), (0.45, 0.80), enabled=True, exposure_ev=0.15, warmth=0.8, feather=0.25)
    base = EditValues(base_rendering="natural_v1", local_gradients=(mine,))
    anchor = _kc_apply(base, [{"operation": "set", "parameter": "shadows", "value": 0.05}])

    # Zeroing existing user mask warmth while adding an identical new mask must NOT pass
    replaced = _kc_apply(base, [
        {"operation": "set", "parameter": "shadows", "value": 0.10},
        {"operation": "set", "parameter": "local_gradients.mine.warmth", "value": 0.0},
        _kc_rad("Subject", exposure_ev=0.15, warmth=0.8, feather=0.25),
    ])
    dr_zero = candidate_style_drift("keep_colors", base, anchor, replaced)
    assert dr_zero["within_scope"] is False
    assert "local_gradients.mine.warmth" in dr_zero["out_of_scope"]

    # Disabling or removing existing user mask while recreating same footprint also fails
    disabled_rep = replace(
        base, shadows=0.10,
        local_gradients=(replace(mine, enabled=False), replace(mine, id="new_subj", name="Subject")),
    )
    assert candidate_style_drift("keep_colors", base, anchor, disabled_rep)["within_scope"] is False
    removed_rep = replace(base, shadows=0.10, local_gradients=(replace(mine, id="new_subj", name="Subject"),))
    assert candidate_style_drift("keep_colors", base, anchor, removed_rep)["within_scope"] is False

    # Control: keeping existing ID with light-only edit passes
    kept = _kc_apply(base, [
        {"operation": "set", "parameter": "shadows", "value": 0.10},
        {"operation": "set", "parameter": "local_gradients.mine.exposure_ev", "value": 0.25},
    ])
    assert candidate_style_drift("keep_colors", base, anchor, kept)["within_scope"] is True


def test_keep_colors_allows_light_only_neutral_mixed_and_equivalent_masks():
    from photocoach.coach_actions import candidate_style_drift
    from photocoach.gradients import BrushMask, BrushStroke, LinearGradient, RadialGradient

    base = EditValues(base_rendering="natural_v1")
    ev = {"operation": "set", "parameter": "exposure_ev", "value": 0.1}
    anchor = _kc_apply(base, [_kc_rad()])

    # Light-only edit, inactive luma_feather edit, and omitted disabled mask
    ok_light = _kc_apply(base, [_kc_rad("Renamed Warm", exposure_ev=0.25, highlights=-0.1, shadows=0.1), ev])
    assert candidate_style_drift("keep_colors", base, anchor, ok_light)["within_scope"] is True
    ok_inact = _kc_apply(base, [_kc_rad(luma_min=0.0, luma_max=1.0, luma_feather=0.02), ev])
    assert candidate_style_drift("keep_colors", base, anchor, ok_inact)["within_scope"] is True
    warm_off = RadialGradient("w_ex", "Existing Warm", (0.10, 0.20), (0.45, 0.80), enabled=False, warmth=0.8, feather=0.25)
    base_off = replace(base, local_gradients=(warm_off,))
    assert candidate_style_drift("keep_colors", base_off, base_off, replace(base_off, exposure_ev=0.1, local_gradients=()))["within_scope"] is True

    # Mixed masks: neutral add/drop/rename/reorder without positional false positive
    anchor_mixed = _kc_apply(base, [
        _kc_rad("Neutral Fill", start=[0.55, 0.20], end=[0.90, 0.80], warmth=0.0, exposure_ev=0.3),
        _kc_rad("Warm Key", start=[0.10, 0.20], end=[0.45, 0.80], warmth=0.8, exposure_ev=0.1),
    ])
    mixed_cases = (
        [_kc_rad("Key Renamed", exposure_ev=0.25), _kc_rad("New Neutral", start=[0.60, 0.15], end=[0.95, 0.65], warmth=0.0, exposure_ev=-0.2), ev],
        [_kc_rad("Key Renamed", exposure_ev=0.25), ev],
    )
    for specs in mixed_cases:
        assert candidate_style_drift("keep_colors", base, anchor_mixed, _kc_apply(base, specs))["within_scope"] is True

    # Swapped names/order/IDs on two new warm masks, swapped radial corners & ±90°, linear reversal+invert, brush light-only
    m_l = RadialGradient("wl", "Left Warm", (0.10, 0.20), (0.40, 0.80), warmth=0.6, feather=0.25)
    m_r = RadialGradient("wr", "Right Cool", (0.55, 0.20), (0.90, 0.80), warmth=-0.4, feather=0.25)
    swapped = replace(base, exposure_ev=0.1, local_gradients=(
        replace(m_r, id="n1", name="Left Warm"),
        replace(m_l, id="n2", name="Right Cool", exposure_ev=0.2),
    ))
    assert candidate_style_drift("keep_colors", base, replace(base, local_gradients=(m_l, m_r)), swapped)["within_scope"] is True
    anchor_rot = replace(base, local_gradients=(RadialGradient("r1", "Rot", (0.10, 0.20), (0.45, 0.80), warmth=0.7, feather=0.25, angle=-90.0),))
    eq_rot = replace(base, exposure_ev=0.1, local_gradients=(RadialGradient("r2", "Rot", (0.45, 0.80), (0.10, 0.20), warmth=0.7, feather=0.25, angle=90.0),))
    assert candidate_style_drift("keep_colors", base, anchor_rot, eq_rot)["within_scope"] is True
    lin_a = LinearGradient("la", "Warm Sky", (0.10, 0.20), (0.10, 0.80), warmth=0.6, inverted=False)
    lin_eq = LinearGradient("lb", "Sky", (0.10, 0.80), (0.10, 0.20), warmth=0.6, inverted=True, exposure_ev=0.2)
    assert candidate_style_drift("keep_colors", base, replace(base, local_gradients=(lin_a,)), replace(base, exposure_ev=0.1, local_gradients=(lin_eq,)))["within_scope"] is True
    sa = BrushStroke(points=((0.20, 0.30), (0.35, 0.65)), radius=0.08, feather=0.5, erase=False)
    br_a = BrushMask("br_a", "Warm Brush", strokes=(sa,), warmth=0.7)
    br_ok = replace(br_a, id="br_b", name="Renamed", exposure_ev=0.2)
    assert candidate_style_drift("keep_colors", base, replace(base, local_gradients=(br_a,)), replace(base, exposure_ev=0.1, local_gradients=(br_ok,)))["within_scope"] is True


def test_keep_colors_bounds_out_of_scope_tokens_for_four_masks_and_long_ids():
    from photocoach.coach_actions import candidate_style_drift
    from photocoach.gradients import RadialGradient

    base = EditValues(base_rendering="natural_v1")
    anchors = tuple(
        RadialGradient(
            f"{'m' * 62}{i:02d}", f"Mask {i}",
            (0.05 + i * 0.2, 0.15), (0.20 + i * 0.2, 0.80),
            warmth=0.8, feather=0.25, luma_min=0.25, luma_max=0.85, luma_feather=0.15,
        )
        for i in range(4)
    )
    refined = tuple(
        replace(
            m, id=f"{'r' * 62}{i:02d}",
            start=(m.start[0] + 0.02, m.start[1] + 0.02), end=(m.end[0] + 0.02, m.end[1] + 0.02),
            inverted=True, angle=20.0, feather=0.65, luma_min=0.10, luma_max=0.70, luma_feather=0.02,
            edge_aware=True, warmth=-0.5,
        )
        for i, m in enumerate(anchors)
    )
    dr = candidate_style_drift("keep_colors", base, replace(base, local_gradients=anchors), replace(base, local_gradients=refined))
    assert dr["within_scope"] is False
    assert 1 <= len(dr["out_of_scope"]) <= 8
    assert all(isinstance(t, str) and len(t) <= 64 for t in dr["out_of_scope"])


@pytest.mark.parametrize(
    "sky_rgb,subj_rgb,ground_rgb,expected_sky_changed_max",
    [
        ((0.35, 0.48, 0.72), (0.015, 0.014, 0.013), (0.05, 0.045, 0.04), 0),
        ((0.16, 0.22, 0.34), (0.012, 0.011, 0.010), (0.04, 0.036, 0.032), 200),
    ],
)
def test_spotlight_recipe_preserves_halo_guards_and_silhouette_caps(
    sky_rgb, subj_rgb, ground_rgb, expected_sky_changed_max
):
    from photocoach.adjustments import render_photo
    from photocoach.coach_actions import build_overhead_spotlight_actions
    from photocoach.coach_mask_grounding import measure_local_mask_stack
    from photocoach.imaging import quantize_srgb

    h, w = 240, 320
    lin = np.full((h, w, 3), sky_rgb, dtype=np.float32)
    lin[70:220, 120:200] = subj_rgb
    lin[220:, :] = ground_rgb
    base = EditValues(base_rendering="natural_v1")
    before_u8 = quantize_srgb(render_photo(lin, base), bits=8)
    scene = analyze_scene_lighting(before_u8)
    cand = scene["subject_candidates"][0]
    assert cand["sky_backed_silhouette"] is True

    oracle_specs = build_overhead_spotlight_actions(
        cand["bbox"],
        (scene["source_x"], scene["source_y"]),
        is_dark_subject=bool(cand.get("is_dark_subject", True)),
        recipe="spotlight",
        sky_backed_silhouette=bool(cand.get("sky_backed_silhouette", False)),
        subject_luma_p85=cand.get("subject_luma_p85"),
        backdrop_luma_p25=cand.get("backdrop_luma_p25"),
    )
    oracle_key = resolve_actions(oracle_specs, base, (w, h))[0].new_value[0]
    act = make_lighting_action("spotlight", base, preview=before_u8, source_size=(w, h))
    key_light, ambient_falloff = act.new_value

    for field in (
        "start", "end", "enabled", "inverted", "exposure_ev", "highlights", "shadows",
        "warmth", "feather", "angle", "luma_min", "luma_max", "luma_feather", "edge_aware",
    ):
        assert getattr(key_light, field) == getattr(oracle_key, field), field
    assert key_light.id == "coach-key-light"
    assert key_light.name == "Key Light"
    assert key_light.edge_aware is True
    assert key_light.luma_max < 1.0
    assert key_light.warmth <= 0.12
    assert (
        ambient_falloff.id, ambient_falloff.exposure_ev, ambient_falloff.highlights,
        ambient_falloff.shadows, ambient_falloff.warmth, ambient_falloff.feather,
        ambient_falloff.inverted, ambient_falloff.edge_aware,
    ) == ("coach-ambient-falloff", -0.28, -0.14, -0.12, -0.10, 0.78, True, False)

    act_f32 = render_photo(lin, replace(base, local_gradients=(key_light,)))
    ora_f32 = render_photo(lin, replace(base, local_gradients=(oracle_key,)))
    act_u8 = quantize_srgb(act_f32, bits=8)
    ora_u8 = quantize_srgb(ora_f32, bits=8)
    assert np.array_equal(act_u8, ora_u8)
    assert np.array_equal(quantize_srgb(act_f32, bits=16), quantize_srgb(ora_f32, bits=16))

    sky_mask = np.zeros((h, w), dtype=bool)
    sky_mask[80:210, 75:118] = True
    sky_diff = np.abs(act_u8[sky_mask].astype(np.int16) - before_u8[sky_mask].astype(np.int16))
    assert int(np.count_nonzero(np.any(sky_diff > 0, axis=1))) <= expected_sky_changed_max

    ms = measure_local_mask_stack(
        act_u8, (key_light,), before_pixels=before_u8, source_size=(w, h)
    )
    assert ms["mask_stack_kind"] == "isolated_stack"
    assert ms["isolated_mask_count"] == 1
    assert detect_action_conflicts(None, base, values_after_action(base, act)) == ()


def test_spotlight_recipe_dark_subject_non_silhouette_overrides_and_mainwindow(app, tmp_path, monkeypatch):
    from photocoach.adjustments import render_photo
    from photocoach.coach_actions import build_overhead_spotlight_actions
    from photocoach.composition import Composition
    from photocoach.gradients import DEFAULT_LUMA_FEATHER
    from photocoach.imaging import quantize_srgb
    from photocoach.lens import LensCorrections

    # Non-sky-backed dark subject: dim surrounding tone with subject_luma_p85 < 0.35
    h, w = 240, 320
    lin = np.full((h, w, 3), (0.010, 0.010, 0.010), dtype=np.float32)
    lin[90:195, 115:205] = (0.006, 0.006, 0.006)
    base = EditValues(base_rendering="natural_v1")
    before_u8 = quantize_srgb(render_photo(lin, base), bits=8)
    scene = analyze_scene_lighting(before_u8)
    cand = scene["subject_candidates"][0]
    assert cand["is_dark_subject"] is True
    assert cand["sky_backed_silhouette"] is False
    assert cand["subject_luma_p85"] < 0.35

    oracle_specs = build_overhead_spotlight_actions(
        cand["bbox"],
        (scene["source_x"], scene["source_y"]),
        is_dark_subject=True,
        recipe="spotlight",
        sky_backed_silhouette=False,
        subject_luma_p85=cand["subject_luma_p85"],
        backdrop_luma_p25=cand["backdrop_luma_p25"],
    )
    oracle_key = resolve_actions(oracle_specs, base, (w, h))[0].new_value[0]
    act = make_lighting_action("spotlight", base, preview=before_u8, source_size=(w, h))
    key_light = act.new_value[0]
    assert key_light.luma_min == oracle_key.luma_min
    assert key_light.luma_max == oracle_key.luma_max < 1.0
    assert key_light.luma_feather == oracle_key.luma_feather == 0.12
    assert key_light.edge_aware is True
    assert np.array_equal(
        quantize_srgb(render_photo(lin, replace(base, local_gradients=(key_light,))), bits=8),
        quantize_srgb(render_photo(lin, replace(base, local_gradients=(oracle_key,))), bits=8),
    )

    # Explicit custom_* overrides still keep halo guards
    custom_act = make_lighting_action(
        "spotlight",
        base,
        preview=before_u8,
        source_size=(w, h),
        custom_ev=0.55,
        custom_warmth=0.25,
        custom_highlights=0.18,
        custom_shadows=0.33,
        custom_feather=0.70,
        custom_angle=12.0,
        custom_start=(0.25, 0.25),
        custom_end=(0.75, 0.80),
    )
    custom_key = custom_act.new_value[0]
    assert (
        custom_key.exposure_ev, custom_key.warmth, custom_key.highlights,
        custom_key.shadows, custom_key.feather, custom_key.angle,
        custom_key.start, custom_key.end,
    ) == (0.55, 0.25, 0.18, 0.33, 0.70, 12.0, (0.25, 0.25), (0.75, 0.80))
    assert (custom_key.luma_min, custom_key.luma_max, custom_key.luma_feather, custom_key.edge_aware) == (
        oracle_key.luma_min, oracle_key.luma_max, oracle_key.luma_feather, True,
    )

    # preview=None fallback keeps neutral defaults
    fallback_key = make_lighting_action("spotlight", base).new_value[0]
    assert (fallback_key.luma_min, fallback_key.luma_max, fallback_key.luma_feather, fallback_key.edge_aware) == (
        0.0, 1.0, DEFAULT_LUMA_FEATHER, False,
    )

    # Cropped + straightened geometry preserves halo guards through map_preview_mask
    comp_base = EditValues(
        base_rendering="natural_v1",
        composition=Composition(crop=(0.1, 0.05, 0.9, 0.95), angle=4.0),
        lens_corrections=LensCorrections(distortion=15.0),
    )
    comp_key = make_lighting_action("spotlight", comp_base, preview=before_u8, source_size=(w, h)).new_value[0]
    comp_ora = resolve_actions(oracle_specs, comp_base, (w, h))[0].new_value[0]
    assert (comp_key.luma_min, comp_key.luma_max, comp_key.luma_feather, comp_key.edge_aware) == (
        comp_ora.luma_min, comp_ora.luma_max, comp_ora.luma_feather, True,
    )
    assert comp_key.start == pytest.approx(comp_ora.start)
    assert comp_key.end == pytest.approx(comp_ora.end)

    # End-to-end MainWindow._apply_lighting_recipe("spotlight") + Undo/Redo
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), dev_mode=True)
    monkeypatch.setattr(window, "request_preview", lambda **kw: None)
    monkeypatch.setattr(window, "request_detail", lambda: None)
    fixture = tmp_path / "fixture.NEF"
    fixture.write_bytes(b"fixture")
    window.store.activate(fixture, sha256_file(fixture), base_rendering="natural_v1")
    window.preview.configure_photo((w, h))
    window._set_controls(True)
    window._sync_controls()
    window.coach_text.set_preview_pixels(before_u8)
    assert window._apply_lighting_recipe("spotlight") is True
    win_key = window.store.current.values.local_gradients[0]
    assert (win_key.luma_min, win_key.luma_max, win_key.luma_feather, win_key.edge_aware) == (
        oracle_key.luma_min, oracle_key.luma_max, oracle_key.luma_feather, True,
    )
    saved_after = window.store.current.values
    window.undo()
    assert window.store.current.values == base
    window.redo()
    assert window.store.current.values == saved_after
    window._close_approved = True
    window.close()
