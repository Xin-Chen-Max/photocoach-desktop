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
    LIGHTING_RECIPE_META,
    resolve_actions, analyze_scene_lighting,
    make_lighting_action,
)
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

    # 2. FocusOut eventFilter closes gesture on detail/lens/radial-angle sliders
    for slider, param in (
        (window.detail_editor.sliders["sharpening"], "detail"),
        (window.lens_editor.sliders["distortion"], "lens_corrections"),
        (window.local_gradients.angle, "local_gradients"),
    ):
        window._begin_parameter_gesture(param)
        assert window.store.gesture_active
        slider.setSliderDown(True)
        window.eventFilter(slider, QFocusEvent(QEvent.Type.FocusOut))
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
