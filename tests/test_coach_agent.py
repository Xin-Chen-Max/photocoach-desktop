"""Evidence tools, one-trial verification and production/UI workflow boundaries."""
from dataclasses import replace
from concurrent.futures import CancelledError
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from shiboken6 import delete

from photocoach import api_coach as api
from photocoach.app import Job, MainWindow, PreviewEngine
from photocoach.coach import CoachFeedback, build_request
from photocoach.coach_actions import resolve_actions
from photocoach.coach_agent import check_trial, evidence_context, measure_preview, parse_plan
from photocoach.coach_view import CoachResponsePanel
from photocoach.imaging import DecodedPhoto, RawOptions, quantize_srgb
from photocoach.adjustments import render_edit
from photocoach.settings import SettingsStore
from photocoach.state import EditValues, StateStore


def workflow(**changes):
    data = dict(version=1, decision="recommend", objective="Lift the central subject while checking bright texture.",
        findings=[dict(region="center", observation="The central area is relatively dark.",
                       interpretation="A small lift is a reversible experiment, not a measured ideal exposure.",
                       category="technical", confidence="medium")],
        checks=[dict(region="center", metric="mean_luminance", direction="increase",
                     expectation="The central area becomes brighter.")],
        uncertainty="A reduced SDR preview cannot establish sensor headroom or aesthetic improvement.")
    return dict(data, **changes)


def setup_request():
    store = StateStore()
    store.activate(Path("private-photo.ARW"), "private-hash")
    pixels = np.full((96, 144, 3), 80, dtype=np.uint8)
    request = build_request(store.current, store.current, store.events, pixels, pixels,
                            source_size=(144, 96))
    return store, request


def feedback_for(request, *, plan=None, items=None):
    actions = resolve_actions(items if items is not None else [dict(operation="add", parameter="exposure_ev", value=.35)],
                              EditValues.from_dict(request.parameters),
                              request.source_size)
    return CoachFeedback(request.photo_id, request.session_id, request.state_version,
        "No edit has been applied.", "One reversible trial.", "Compare a small exposure lift.", "Undo if texture disappears.",
        ("Observed: the central area is relatively dark.",), answer="Compare the trial before deciding.",
        question=request.question, actions=actions, agent_plan=parse_plan(plan or workflow()))


def renderer(values):
    linear = np.full((96, 144, 3), .08, dtype=np.float32)
    return quantize_srgb(render_edit(linear, values))


@pytest.mark.parametrize("direction,sign", [("increase", 1), ("decrease", -1)])
@pytest.mark.parametrize("scope", ["opposite", "same", "unchanged", "other_cell", "whole", "no_box"])
def test_selected_region_checks_the_exact_box_when_grid_passes(direction, sign, scope):
    from photocoach.coach_agent import evaluate_trial_candidate
    from photocoach.coach_scoring import build_reflexion_prompt_summary

    _, req = setup_request()
    roi = None if scope == "no_box" else (.45, .45, .55, .55)
    req = replace(req, roi=roi)
    region = {"whole": "whole", "other_cell": "top_left"}.get(scope, "center")
    plan = workflow(checks=[dict(region=region, metric="mean_luminance",
                                 direction=direction, expectation="Check this area.")])
    fb = feedback_for(req, plan=plan)
    before = np.full_like(req.current_preview, 100)
    after = np.full_like(before, 100 + sign * 20)
    if scope != "same":
        after[43:53, 64:80] = 100 if scope == "unchanged" else 100 - sign * 20
    report, delta = evaluate_trial_candidate(
        req, fb.agent_plan, fb.actions, lambda v: after if v.exposure_ev else before)
    assert report.checks[0].verdict == "observed"
    assert report.can_apply == (scope != "opposite")
    if scope in ("other_cell", "whole", "no_box"):
        assert "roi_direction" not in delta
    else:
        assert delta["roi_direction"]["opposite"] == (scope == "opposite")
        assert delta["roi_direction"]["direction"] == direction
        assert delta["roi_direction"]["before"] == pytest.approx(.127438, abs=1e-6)
    if scope == "opposite":
        assert delta["failed_checks"] == ["selected_region_direction"]
        repair = build_reflexion_prompt_summary(report, delta)
        assert repair["needs_repair"] and "selected region" in repair["instruction"]
        assert any("选区" in zh for _, zh in report.notices)


def test_measurements_are_linear_display_evidence_with_correct_regions():
    image = np.full((9, 9, 3), 128, dtype=np.uint8)
    image[:3, :3] = [255, 0, 0]
    image[6:, 6:] = 0
    measured = measure_preview(image)
    assert measured["center"]["mean_luminance"] == pytest.approx(.21586, abs=1e-4)
    assert measured["top_left"]["mean_luminance"] == pytest.approx(.2126, abs=1e-5)
    assert measured["top_left"]["display_ceiling_fraction"] == 1
    assert measured["bottom_right"]["display_floor_fraction"] == 1
    assert measured["whole"]["display_floor_fraction"] == pytest.approx(1/9)
    assert "diagnosis" not in measured
    with pytest.raises(ValueError):
        measure_preview(image.astype(np.float32))


def test_current_only_context_does_not_measure_or_disclose_before_preview():
    _, request = setup_request()
    request = replace(request, before_preview=np.zeros((8, 8, 3), dtype=np.uint8))
    context = evidence_context(request, False)
    assert "before" not in context and "geometry_aligned" not in context
    assert "sensor" in " ".join(context["limitations"])
    assert evidence_context(request)["before"]["whole"]["display_floor_fraction"] == 1


@pytest.mark.parametrize("change", [dict(version=True), dict(version=2), dict(objective=""),
    dict(findings=[]), dict(checks=[]), dict(findings=[dict(region="face")]),
    dict(checks=[dict(region="whole", metric="visual", direction="increase", expectation="Wrong claim.")])])
def test_invalid_workflow_is_rejected(change):
    with pytest.raises(ValueError):
        parse_plan(workflow(**change))


def encoded_response(protocol, fields):
    answer = json.dumps(fields)
    if protocol == "responses":
        document = dict(status="completed", output=[dict(type="message", content=[dict(type="output_text", text=answer)])])
    elif protocol == "gemini":
        document = dict(candidates=[dict(finishReason="STOP", content=dict(parts=[dict(text=answer)]))])
    elif protocol == "ollama":
        document = dict(done=True, done_reason="stop", message=dict(role="assistant", content=answer))
    else:
        document = dict(choices=[dict(finish_reason="stop", message=dict(content=answer))])
    return json.dumps(document).encode()


@pytest.mark.parametrize("protocol", ["responses", "chat_completions", "gemini", "ollama"])
def test_workflow_contract_shared_by_all_transports_without_key_or_path_disclosure(protocol):
    _, request = setup_request()
    endpoint = "http://127.0.0.1:11435/api/chat" if protocol == "ollama" else (
        api.GEMINI_ENDPOINT if protocol == "gemini" else "https://api.openai.com/v1")
    model = "gemini-test-model" if protocol == "gemini" else "qwen3.6:27b" if protocol == "ollama" else "test-model"
    config = api.ApiConfig(endpoint, model, protocol)
    fields = {name: "A bounded photographic observation." for name in api.FEEDBACK_FIELDS}
    fields.update(actions=[dict(operation="add", parameter="exposure_ev", value=.35)], workflow=workflow())
    payload = api.build_payload(config, request, include_before=False)
    serialized = json.dumps(payload)
    assert 'application_evidence' in serialized
    assert 'private-photo' not in serialized and 'private-hash' not in serialized
    assert 'workflow' in serialized
    result = api._parse_response(config, request, encoded_response(protocol, fields))
    assert result.feedback.agent_plan.decision == "recommend"
    assert result.feedback.actions[0].new_value == .35
    assert result.feedback.agent_report is None  # Transport cannot claim local checks happened.


@pytest.mark.parametrize(("field", "instruction", "locked", "label"), [
    ("question", "只调阴影来提亮画面，不要改曝光。", "exposure_ev", "曝光"),
    ("goal", "Keep the global exposure unchanged. Lift shadows.", "exposure_ev", "exposure"),
    ("question", "提亮暗部，但请勿更改全局曝光量！", "exposure_ev", "曝光"),
    ("question", "Lock the exposure slider.", "exposure_ev", "exposure"),
    ("goal", "请保持对比度不变，提亮阴影。", "contrast", "对比度"),
    ("question", "Please don’t adjust highlights or whites.", "whites", "whites"),
    ("question", "曝光和高光都别动。", "highlights", "高光"),
    ("question", "不要调高光。", "highlights", "高光"),
    ("goal", "Leave the blacks alone.", "blacks", "blacks"),
    ("question", "不要调整自然饱和度", "vibrance", "自然饱和度"),
    ("goal", "Do not touch saturation.", "saturation", "saturation"),
    ("goal", "别动白平衡", "raw_options", "白平衡"),
    ("question", "Do not touch exposure or white balance.", "raw_options", "white balance"),
])
def test_explicit_edit_limit_blocks_whole_proposal_before_render(field, instruction, locked, label):
    _, request = setup_request()
    request = replace(request, **{field: instruction + ". private-tag"})
    forbidden = (dict(operation="set_wb", mode="custom", gains=[1.1, 1., .95])
                 if locked == "raw_options" else dict(operation="add", parameter=locked, value=.1))
    items = [dict(operation="add", parameter="shadows", value=.35), forbidden]
    fields = {name: "Try both adjustments." for name in api.FEEDBACK_FIELDS}
    fields.update(actions=items, workflow=workflow(objective="Apply both changes together."))
    parsed = api._parse_response(api.ApiConfig(model="test"), request, encoded_response("responses", fields)).feedback
    assert not parsed.actions and label in parsed.action_notice.lower()
    assert "private-tag" not in parsed.action_notice
    assert parsed.answer == fields["answer"]

    checked = check_trial(request, feedback_for(request, items=items), lambda _: pytest.fail("forbidden render"))
    assert not checked.agent_report.can_apply and checked.agent_report.trial_preview is None
    assert checked.agent_report.status == "blocked"
    assert parsed.action_notice in checked.agent_report.notices[0]


@pytest.mark.parametrize(("question", "start", "end", "blocked"), [
    ("不要提亮阴影", -.5, -.2, True),
    ("不要提亮阴影", -.2, -.5, False),
    ("不要调高阴影", -.5, -.2, True),
    ("不要调低阴影", .5, .2, True),
    ("不要调低阴影", .2, .5, False),
    ("Don't lower shadows.", .5, .2, True),
    ("Don't lower shadows.", .2, .5, False),
    ("Do not change shadows too much.", .2, .23, False),
    ("Lift shadows without overexposing highlights.", .2, .5, False),
    ("不要让阴影变得不自然。", .2, .5, False),
    ("不要改曝光。", .2, .5, False),
    ("保持阴影不变。", .2, .2, False),
])
def test_explicit_edit_limit_checks_actual_delta_not_model_prose(question, start, end, blocked):
    _, request = setup_request()
    request = replace(request, question=question, parameters=dict(request.parameters, shadows=start))
    fields = {name: "Do not change shadows." for name in api.FEEDBACK_FIELDS}
    fields.update(actions=[dict(operation="set", parameter="shadows", value=end),
                           dict(operation="add", parameter="contrast", value=.1)],
                  workflow=workflow(objective="Do not change shadows."))
    fb = api._parse_response(api.ApiConfig(model="test"), request, encoded_response("responses", fields)).feedback
    assert bool(fb.action_notice) is blocked
    assert bool(fb.actions) is not blocked


@pytest.mark.parametrize(("instruction", "target"), [
    ("Do not change global exposure.", "local_gradients"),
    ("不要改自然饱和度。", "saturation"),
    ("不要改饱和度。", "vibrance"),
    ("不要过曝。", "exposure_ev"),
    ("Don't change exposure too much.", "exposure_ev"),
    ("Do not change the sky exposure.", "exposure_ev"),
])
def test_explicit_edit_limit_does_not_expand_to_unrelated_controls(instruction, target):
    _, request = setup_request()
    request = replace(request, goal=instruction)
    if target == "local_gradients":
        item = dict(operation="create_mask", kind="radial", name="Subject", start=[.2, .2], end=[.8, .8],
                    exposure_ev=.3, warmth=0., highlights=0., shadows=0., inverted=False, angle=0., feather=.8)
    else:
        item = dict(operation="add", parameter=target, value=.1)
    fields = {name: "Try one adjustment." for name in api.FEEDBACK_FIELDS}
    fields.update(actions=[item], workflow=workflow())
    fb = api._parse_response(api.ApiConfig(model="test"), request, encoded_response("responses", fields)).feedback
    assert not fb.action_notice and fb.actions[0].parameter == target


@pytest.mark.parametrize("decision", ["stop", "inspect", "clarify"])
def test_non_edit_decision_cannot_smuggle_an_action(decision):
    _, request = setup_request()
    fields = {name: "No change is justified." for name in api.FEEDBACK_FIELDS}
    fields.update(actions=[dict(operation="add", parameter="exposure_ev", value=.35)],
                  workflow=workflow(decision=decision))
    feedback = api._parse_response(api.ApiConfig(model="test"), request, encoded_response("responses", fields)).feedback
    assert not feedback.actions and feedback.action_notice


def test_legacy_reply_cannot_bypass_the_trial_contract():
    _, request = setup_request()
    fields = {name: "A legacy explanation remains readable." for name in api.FEEDBACK_FIELDS}
    fields["actions"] = [dict(operation="add", parameter="exposure_ev", value=.35)]
    feedback = api._parse_response(api.ApiConfig(model="test"), request, encoded_response("responses", fields)).feedback
    assert not feedback.actions and feedback.agent_plan is None
    assert "Legacy" in feedback.action_notice and "legacy explanation" in feedback.answer


@pytest.mark.parametrize("category,confidence", [("technical", "low"), ("preference", "high")])
def test_uncertainty_or_missing_style_goal_holds_the_proposal(category, confidence):
    _, request = setup_request()
    plan = workflow()
    plan["findings"][0].update(category=category, confidence=confidence)
    feedback = feedback_for(request, plan=plan)
    report = check_trial(request, feedback, lambda _: pytest.fail("Evidence policy must run before rendering")).agent_report
    assert not report.can_apply and report.status == "blocked"


def test_trial_is_one_transaction_no_state_change_and_no_mutable_images():
    store, request = setup_request()
    state, history = store.current, tuple(store.undo_stack)
    calls = []
    def render(values):
        calls.append(values)
        return renderer(values)
    feedback = check_trial(request, feedback_for(request), render)
    assert store.current == state and tuple(store.undo_stack) == history
    report = feedback.agent_report
    assert len(calls) == 2 and report.can_apply and report.status == "review"
    assert report.checks[0].verdict == "observed" and report.checks[0].after > report.checks[0].before
    assert report.trace[-1] == "await_user"
    assert not report.trial_preview.flags.writeable
    assert "not aesthetic" in " ".join(report.lines())


@pytest.mark.parametrize("mode", ["opposite", "no_change", "render_error", "detail", "geometry"])
def test_failed_unobservable_or_incomparable_trials_do_not_enable_apply(mode):
    _, request = setup_request()
    feedback = feedback_for(request)
    render = renderer
    if mode == "opposite":
        plan = workflow()
        plan["checks"][0]["direction"] = "decrease"
        feedback = feedback_for(request, plan=plan)
    elif mode == "no_change":
        render = lambda _: request.current_preview
    elif mode == "render_error":
        def render(_):
            raise MemoryError("Do not expose internal paths.")
    elif mode == "detail":
        feedback = feedback_for(request, items=[dict(operation="set", parameter="detail.sharpening", value=40)])
        render = lambda _: pytest.fail("Reduced previews must abstain on native-detail quality")
    else:
        feedback = feedback_for(request, items=[dict(operation="set", parameter="lens_corrections.distortion", value=10)])
    report = check_trial(request, feedback, render).agent_report
    assert report.status == "blocked" and not report.can_apply
    assert "internal paths" not in " ".join(report.lines())


def test_visual_check_remains_a_human_judgment_even_when_pixels_change():
    _, request = setup_request()
    plan = workflow(checks=[dict(region="center", metric="visual", direction="visual", expectation="Does the separation serve the goal?")])
    report = check_trial(request, feedback_for(request, plan=plan), renderer).agent_report
    assert report.can_apply and report.checks[0].verdict == "visual"


def test_cancellation_and_wrong_snapshot_never_return_a_verified_trial():
    _, request = setup_request()
    cancel = threading.Event()
    def render(values):
        cancel.set()
        return renderer(values)
    with pytest.raises(CancelledError):
        check_trial(request, feedback_for(request), render, cancel=cancel)
    with pytest.raises(ValueError):
        check_trial(request, replace(feedback_for(request), session_id="another"), renderer)


def test_engine_uses_the_same_formal_renderer_for_both_trial_images(monkeypatch):
    store, request = setup_request()
    engine = PreviewEngine()
    linear = np.full((96, 144, 3), .08, dtype=np.float32)
    photo = DecodedPhoto(linear, dict(sha256=store.current.photo_id, output_size=[144,96], visible_size=[144,96], half_size=False),
                         RawOptions(), False, store.current.source_path)
    monkeypatch.setattr(engine.cache, "get", lambda *a, **k: photo)
    report = engine.check_coach_trial(store.current, request, feedback_for(request)).agent_report
    assert report.can_apply
    np.testing.assert_array_equal(report.current_preview, renderer(store.current.values))
    np.testing.assert_array_equal(report.trial_preview, renderer(replace(store.current.values, exposure_ev=.35)))


def test_ui_requires_checks_shares_report_and_invalidates_trial_without_reanalysis():
    _, request = setup_request()
    panel = CoachResponsePanel()
    panel.output.set_question_draft("")
    feedback = feedback_for(request)
    panel.output.show_feedback(feedback)
    assert not panel.apply_button.isEnabled()
    checked = check_trial(request, feedback, renderer)
    panel.output.show_feedback(checked)
    assert panel.apply_button.isEnabled() and panel.trial_button.isEnabled()
    panel.open_trial()
    assert panel.trial.isVisible() and not panel.trial.isModal()
    panel.open_reader()
    assert panel.reader_output._feedback.agent_report is checked.agent_report
    panel.set_language("zh")
    assert panel.trial_button.text() == "预览试调"
    assert "需要" in " ".join(checked.agent_report.lines(True)) or "试调" in panel.trial_notice.text()
    panel.output.set_question_draft("A different question")
    assert not panel.apply_button.isEnabled() and not panel.trial.isVisible()
    assert "WORKFLOW" in panel.output.response_text()
    panel.reader.hide()
    panel.close()
    delete(panel)
    QApplication.instance().processEvents()


@pytest.fixture
def window(tmp_path, monkeypatch):
    view = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    monkeypatch.setattr(view, "request_preview", lambda **kw: None)
    monkeypatch.setattr(view, "request_detail", lambda: None)
    monkeypatch.setattr(view.network_pool, "start", lambda _: pytest.fail("No real model request"))
    view.store.activate(Path("private-photo.ARW"), "private-hash")
    view._set_controls(True)
    view._sync_controls()
    yield view
    view._active = view._network_active = None
    view._protected_jobs.clear()
    view._close_approved = True
    view._render_timer.stop()
    view._settle_timer.stop()
    view.close()
    delete(view)
    QApplication.instance().processEvents()


@pytest.mark.parametrize(("language", "instruction", "heading"), [
    ("zh", "不要改曝光。", "原建议 · 仅供参考"),
    ("en", "Don't adjust exposure.", "Original suggestion · reference only"),
])
def test_explicit_edit_limit_is_visible_before_advice_and_cannot_be_overridden(window, language, instruction, heading):
    window.set_language(language)
    state = window.store.current
    pixels = np.full((96, 144, 3), 80, np.uint8)
    window.question.setText(instruction)
    window.coach_text.set_question_draft(instruction)
    request = build_request(state, state, window.store.events, pixels, pixels, question=instruction)
    fields = {name: "Apply the exposure adjustment." for name in api.FEEDBACK_FIELDS}
    fields.update(actions=[dict(operation="add", parameter="exposure_ev", value=.35)], workflow=workflow())
    fb = api._parse_response(api.ApiConfig(model="test"), request, encoded_response("responses", fields)).feedback
    window.coach_text.show_feedback(fb)
    text = window.coach_text.toPlainText()
    assert text.index(fb.action_notice) < text.index(heading)
    copied = window.coach_text.response_text()
    assert copied.index(fb.action_notice) < copied.index("ORIGINAL SUGGESTION")
    assert not window.coach_response.apply_button.isEnabled()
    assert not window._apply_coach_suggestion() and not window._apply_coach_suggestion(allow_previewed_override=True)
    assert window.store.current == state and not window.store.undo_stack


def test_apply_boundary_requires_checked_trial_and_is_idempotent(window):
    state = window.store.current
    pixels = np.full((96,144,3), 80, np.uint8)
    request = build_request(state, state, window.store.events, pixels, pixels)
    feedback = feedback_for(request)
    window.coach_text.show_feedback(feedback)
    assert not window._apply_coach_suggestion()
    window.coach_text.show_feedback(check_trial(request, feedback, renderer))
    assert window._apply_coach_suggestion()
    assert window.store.current.exposure_ev == .35 and len(window.store.undo_stack) == 1
    assert not window._apply_coach_suggestion()
    window.undo()
    assert window.store.current.exposure_ev == 0


def test_provider_response_enters_serial_trial_before_feedback_becomes_actionable(window, monkeypatch):
    state = window.store.current
    pixels = np.full((96,144,3), 80, np.uint8)
    request = build_request(state, state, window.store.events, pixels, pixels)
    feedback = feedback_for(request)
    job = Job("api_prepare", window._generation, lambda: None, state, window._coach_generation,
              coach_request=request)
    ticket = window.api_budget.reserve()
    window._network_active = (None, job, threading.Event(), ticket)
    queued = []
    monkeypatch.setattr(window, "_queue", queued.append)
    monkeypatch.setattr(window.engine, "check_coach_trial", lambda state, req, fb, **kw: check_trial(req, fb, renderer))
    window._network_done(api.ApiResult(feedback, 100, 200), None)
    assert window.coach_text._feedback is None
    assert len(queued) == 1 and queued[0].kind == "coach_check"
    assert window.api_budget.attempts == 1
    trial = queued[0]
    window._active = (None, trial)
    assert window._coach_busy()
    window._done(trial.function(), None)
    assert window.coach_text._feedback.agent_report.can_apply
    assert window.coach_response.apply_button.isEnabled()
    assert window.api_budget.attempts == 1 and state == window.store.current


def test_close_cancels_active_trial_and_waits_for_worker(window):
    from PySide6.QtGui import QCloseEvent
    cancel = threading.Event()
    window._active = (None, Job("coach_check", window._generation, lambda: None,
                                window.store.current, window._coach_generation, cancel=cancel))
    window._close_approved = True
    event = QCloseEvent()
    window.closeEvent(event)
    assert cancel.is_set() and window._closing and not event.isAccepted()
    window._done(None, CancelledError())
    QApplication.instance().processEvents()


@pytest.mark.parametrize("invalidate", ["question", "edit", "coach", "photo", "cancel", "close"])
def test_late_local_verification_cannot_override_new_context(window, invalidate, monkeypatch):
    state = window.store.current
    pixels = np.full((96,144,3), 80, np.uint8)
    request = build_request(state, state, window.store.events, pixels, pixels)
    checked = check_trial(request, feedback_for(request), renderer)
    cancel = threading.Event()
    job = Job("coach_check", window._generation, lambda: None, state, window._coach_generation, cancel=cancel)
    window._active = (None, job)
    if invalidate == "edit":
        window.change_parameter("exposure_ev", -.2)
    elif invalidate == "photo":
        window.store.activate(Path("another.ARW"), "another")
    elif invalidate == "question":
        window.question.setText("Something else")
    elif invalidate == "close":
        window._closing = True
        monkeypatch.setattr(window, "close", lambda: None)
        cancel.set()
    else:
        window._invalidate_coach("Cancelled or coach changed.", coach_changed=invalidate == "coach")
    window._done(checked, CancelledError() if cancel.is_set() else None)
    assert window.coach_text._feedback is None
    window._closing = False


def test_explicit_user_question_authorizes_preference_recommendation_without_goal():
    _, base_request = setup_request()
    assert not base_request.goal.strip()
    question_req = replace(base_request, question="Add a warm spotlight mask on the sea lion.")
    plan_dict = workflow()
    plan_dict["findings"][0].update(category="preference", confidence="high")
    fields = {name: "Try a radial key-light mask." for name in api.FEEDBACK_FIELDS}
    fields.update(
        actions=[dict(operation="add", parameter="exposure_ev", value=.35)],
        workflow=plan_dict,
    )
    parsed = api._parse_response(api.ApiConfig(model="test"), question_req, encoded_response("responses", fields))
    assert parsed.feedback.actions and not parsed.feedback.action_notice
    checked = check_trial(question_req, parsed.feedback, renderer)
    assert checked.agent_report and checked.agent_report.can_apply


def test_pinhole_hard_radial_spotlight_triggers_reflexion_repair_warning():
    from photocoach.coach_agent import build_reflexion_prompt_summary, evaluate_trial_candidate
    from photocoach.composition import Composition
    from photocoach.gradients import RenderGeometry

    _, base_request = setup_request()
    req = replace(base_request, question="Add a warm spotlight in the center.")
    pinhole = [{
        "operation": "create_mask",
        "kind": "radial",
        "name": "Tiny Dot",
        "start": [0.45, 0.45],
        "end": [0.54, 0.54],  # 0.09 x 0.09 pinhole spot!
        "exposure_ev": 0.85,
        "warmth": 0.45,
        "highlights": 0.2,
        "shadows": 0.0,
        "inverted": False,
        "angle": 0.0,
        "feather": 0.30,  # Hard edge < 0.45!
    }]
    plan = parse_plan(workflow(decision="recommend"))
    acts = resolve_actions(pinhole, EditValues(), req.source_size)

    def render_with_geom(values):
        linear = np.full((96, 144, 3), .08, dtype=np.float32)
        return quantize_srgb(render_edit(
            linear, values, geometry=RenderGeometry.full((144, 96), Composition(), (144, 96)),
        ))

    report, delta = evaluate_trial_candidate(req, plan, acts, render_with_geom)
    reflex = build_reflexion_prompt_summary(report, delta)
    assert reflex["needs_repair"] is True
    joined = " ".join(delta["warnings"]).lower()
    assert "small" in joined and "feather" in joined and "shadows" in joined


def test_halo_bleed_detector_flags_unmasked_orb_and_passes_isolated_mask():
    from photocoach.adjustments import render_edit
    from photocoach.coach import build_request
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import build_reflexion_prompt_summary, evaluate_trial_candidate
    from photocoach.composition import Composition
    from photocoach.gradients import RenderGeometry
    from photocoach.imaging import quantize_srgb

    h, w = 140, 210
    linear = np.empty((h, w, 3), dtype=np.float32)
    linear[:, :] = (0.04, 0.055, 0.085)  # twilight sky
    linear[45:125, 70:140] = (0.010, 0.009, 0.008)  # dark foreground silhouette
    geom = RenderGeometry.full((w, h), Composition(), (w, h))
    before = quantize_srgb(render_edit(linear, EditValues(), geometry=geom))

    store = StateStore()
    state = store.activate(Path("silhouette.ARW"), "sil-id")
    req = build_request(state, state, [], before, before, question="Make the silhouette pop naturally.", source_size=(w, h))
    plan = parse_plan(workflow(decision="recommend"))

    def render_trial(values):
        return quantize_srgb(render_edit(linear, values, geometry=geom))

    # 1. Unmasked bright warm radial orb over sky + silhouette bleeds a glowing halo -> flagged!
    unmasked = [{
        "operation": "create_mask", "kind": "radial", "name": "Glowing Orb",
        "start": [0.22, 0.16], "end": [0.78, 0.86],
        "exposure_ev": 1.15, "warmth": 0.45, "highlights": 0.1, "shadows": 0.25,
        "inverted": False, "angle": 0.0, "feather": 0.55,
    }]
    rep_bad, delta_bad = evaluate_trial_candidate(req, plan, resolve_actions(unmasked, EditValues(), (w, h)), render_trial)
    ref_bad = build_reflexion_prompt_summary(rep_bad, delta_bad)
    assert ref_bad["needs_repair"] is True
    assert any("halo_bleed" in w_msg for w_msg in delta_bad["warnings"])

    # 2. Range-isolated + edge-aware radial mask keeps sky untouched -> passes cleanly!
    isolated = [{
        "operation": "create_mask", "kind": "radial", "name": "Subject Lift",
        "start": [0.22, 0.16], "end": [0.78, 0.86],
        "exposure_ev": 0.32, "warmth": 0.12, "highlights": 0.08, "shadows": 0.28,
        "inverted": False, "angle": 0.0, "feather": 0.88,
        "luma_min": 0.0, "luma_max": 0.20, "luma_feather": 0.06, "edge_aware": True,
    }]
    rep_ok, delta_ok = evaluate_trial_candidate(req, plan, resolve_actions(isolated, EditValues(), (w, h)), render_trial)
    ref_ok = build_reflexion_prompt_summary(rep_ok, delta_ok)
    assert not any("halo_bleed" in w_msg for w_msg in delta_ok["warnings"])
    assert not ref_ok["needs_repair"]


def test_lateral_ca_requires_100pct_inspection_while_distortion_and_vignetting_stay_unblocked():
    from photocoach.adjustments import render_edit
    from photocoach.coach_agent import evaluate_trial_candidate
    from photocoach.composition import Composition
    from photocoach.gradients import RenderGeometry
    from photocoach.imaging import quantize_srgb

    _, base_request = setup_request()
    req = replace(base_request, question="Clean lateral chromatic aberration at corners.")
    plan = parse_plan(workflow(
        decision="recommend",
        checks=[dict(region="whole", metric="visual", direction="visual", expectation="Confirm corner edges look clean.")],
    ))
    h, w = 96, 144
    yy, xx = np.mgrid[:h, :w]
    base_pat = (0.08 + 0.65 * (0.5 + 0.45 * np.sin(0.25 * xx) * np.sin(0.25 * yy))).astype(np.float32)
    linear = np.stack([base_pat, base_pat * 0.96, base_pat * 1.04], axis=-1).astype(np.float32)

    def render_ca(values):
        g = RenderGeometry.full((w, h), values.composition, (w, h), values.lens_corrections.distortion)
        return quantize_srgb(render_edit(linear, values, geometry=g, source_linear=linear))

    ca_acts = resolve_actions([
        {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 45},
        {"operation": "set", "parameter": "lens_corrections.ca_blue", "value": -35},
    ], EditValues(), (w, h))

    # 1. Uninspected lateral CA is blocked with ca_requires_100pct (EN & ZH notices).
    rep_blocked, delta_blocked = evaluate_trial_candidate(req, plan, ca_acts, render_ca, allow_detail=False)
    assert rep_blocked.status == "blocked" and rep_blocked.can_apply is False
    assert delta_blocked["failed_checks"] == ["ca_requires_100pct"]
    assert "100%" in rep_blocked.notices[0][0] and "100%" in rep_blocked.notices[0][1]

    # 1b. Center-only inspection (allow_detail=True, allow_ca=False) unlocks Detail but STILL blocks lateral CA!
    rep_center, delta_center = evaluate_trial_candidate(req, plan, ca_acts, render_ca, allow_detail=True, allow_ca=False)
    assert rep_center.status == "blocked" and rep_center.can_apply is False
    assert delta_center["failed_checks"] == ["ca_requires_100pct"]

    # 2. Combined uninspected Detail + lateral CA reports both gate reasons cleanly.
    both_acts = resolve_actions([
        {"operation": "set", "parameter": "detail.sharpening", "value": 30},
        {"operation": "set", "parameter": "lens_corrections.ca_red", "value": 45},
    ], EditValues(), (w, h))
    rep_both, delta_both = evaluate_trial_candidate(req, plan, both_acts, render_ca, allow_detail=False)
    assert rep_both.status == "blocked" and not rep_both.can_apply
    assert delta_both["failed_checks"] == ["detail_requires_100pct", "ca_requires_100pct"]

    # 3. 100% corner inspection unlocks lateral CA with bilingual confirmation notice.
    rep_ok, delta_ok = evaluate_trial_candidate(req, plan, ca_acts, render_ca, allow_detail=True)
    assert rep_ok.status == "review" and rep_ok.can_apply is True
    assert any("Lateral CA tested after 100%" in n[0] and "横向色差" in n[1] for n in rep_ok.notices)
    assert delta_ok["failed_checks"] == []

    # 4. Distortion & vignetting alone are NOT blocked when allow_detail=False.
    dist_vign_acts = resolve_actions([
        {"operation": "set", "parameter": "lens_corrections.distortion", "value": -20.0},
        {"operation": "set", "parameter": "lens_corrections.vignetting_ev", "value": -0.5},
    ], EditValues(), (w, h))
    rep_vign, _ = evaluate_trial_candidate(req, plan, dist_vign_acts, render_ca, allow_detail=False)
    assert rep_vign.status == "review" and rep_vign.can_apply is True


def test_trial_score_band_separation_penalties_and_bilingual_report():
    import math
    from photocoach.coach_agent import (
        AgentPlan,
        AgentReport,
        CheckResult,
        Finding,
        VerificationCheck,
        score_trial_candidate,
    )

    check = VerificationCheck("center", "mean_luminance", "increase", "Lift center subject")
    plan = AgentPlan(
        "recommend",
        "Lift center subject cleanly without halo bleed",
        (Finding("center", "Subject dim.", "Needs shadow lift.", "technical", "high"),),
        (check,),
        "Verify highlights.",
    )
    rep_ok = AgentReport("review", True, checks=(CheckResult(check, 0.15, 0.28, "observed"),))
    score_ok = score_trial_candidate(
        rep_ok,
        {"whole_luminance_delta": 0.08, "ceiling_delta": 0.0, "floor_delta": 0.0, "warnings": ()},
        plan=plan,
        goal="提亮主体同时保持背景自然无光晕",
        question="Lift center",
    )
    assert 50.0 <= score_ok.total <= 100.0
    assert score_ok.total >= 80.0
    assert score_ok.clipping_penalty == 0.0
    assert score_ok.halo_penalty == 0.0
    assert score_ok.passed_checks == 1 and score_ok.total_checks == 1
    assert score_ok.to_dict()["total"] == score_ok.total

    rep_with_score = AgentReport("review", True, checks=rep_ok.checks, score=score_ok)
    en_lines = "\n".join(rep_with_score.lines(False))
    zh_lines = "\n".join(rep_with_score.lines(True))
    assert f"Technical check score: {score_ok.total:.1f}/100" in en_lines
    assert f"客观核验分：{score_ok.total:.1f}/100" in zh_lines

    rep_blocked = AgentReport("blocked", False, checks=(CheckResult(check, 0.15, 0.15, "failed"),))
    score_blocked = score_trial_candidate(
        rep_blocked,
        {"failed_checks": ("target_failed",), "warnings": ()},
        plan=plan,
        goal="Lift center",
    )
    assert 0.0 <= score_blocked.total <= 45.0
    assert score_blocked.total < score_ok.total

    score_clip = score_trial_candidate(
        rep_ok,
        {
            "ceiling_delta": 0.05,
            "floor_delta": 0.0,
            "whole_luminance_delta": 0.08,
            "warnings": ("Display ceiling clipping increased",),
        },
        plan=plan,
        goal="Keep highlights safe",
    )
    assert score_clip.clipping_penalty > 0.0
    assert 50.0 <= score_clip.total < score_ok.total

    score_halo = score_trial_candidate(
        rep_ok,
        {
            "whole_luminance_delta": 0.08,
            "warnings": (
                "halo_bleed: outer background rose disproportionately",
                "Mask < 0.20x0.16 on subject",
                "feather is below 0.45",
            ),
        },
        plan=plan,
        goal="Preserve silhouette without halo",
    )
    assert score_halo.has_halo_bleed is True
    assert score_halo.halo_penalty > 0.0
    assert 50.0 <= score_halo.total < score_ok.total

    score_nan = score_trial_candidate(
        rep_ok,
        {"ceiling_delta": float("nan"), "floor_delta": float("inf"), "whole_luminance_delta": float("-inf")},
        plan=plan,
    )
    assert math.isfinite(score_nan.total)
    assert 50.0 <= score_nan.total <= 100.0


def test_trial_ledger_capacity_eviction_tie_preference_and_comparison():
    from photocoach.coach_agent import (
        MAX_TRIAL_CANDIDATES,
        AgentPlan,
        AgentReport,
        TrialCandidate,
        TrialLedger,
        TrialScore,
        compare_trial_candidates,
    )

    assert MAX_TRIAL_CANDIDATES == 8
    ledger = TrialLedger()
    assert len(ledger) == 0
    assert ledger.best() is None and ledger.latest() is None
    assert ledger.rendered_candidates() == ()

    plan = AgentPlan("recommend", "Goal", (), (), "")
    scores = [92.0, 61.0, 64.0, 62.0, 68.0, 65.0, 70.0, 69.0, 72.0, 75.0, 71.0]
    for idx, total in enumerate(scores, start=1):
        cand = TrialCandidate(
            trial_index=idx,
            actions=(),
            plan=plan,
            report=AgentReport("review", True),
            metrics_delta={},
            score=TrialScore(total, total, 0.0, 0.0, 0.0, 1, 1, 0, 0),
            action_label=f"Pass {idx}",
            rendered=True,
        )
        ledger.record(cand)

    assert len(ledger) == MAX_TRIAL_CANDIDATES
    assert ledger.best() is not None and ledger.best().trial_index == 1
    assert ledger.latest() is not None and ledger.latest().trial_index == 11
    kept_indices = [c.trial_index for c in ledger.candidates]
    assert 1 in kept_indices and 11 in kept_indices
    assert ledger.to_summary_list()[-1]["trial_index"] == 11

    tie_ledger = TrialLedger()
    c1 = TrialCandidate(1, (), plan, AgentReport("review", True), {}, TrialScore(84.0, 80.0, 0.0, 0.0, 4.0, 1, 1, 0, 0), rendered=True)
    c2 = TrialCandidate(2, (), plan, AgentReport("review", True), {}, TrialScore(84.0, 80.0, 0.0, 0.0, 4.0, 1, 1, 0, 0), rendered=True)
    c3_blocked = TrialCandidate(3, (), plan, AgentReport("blocked", False), {}, TrialScore(44.0, 40.0, 0.0, 0.0, 4.0, 1, 1, 0, 1), rendered=True)
    tie_ledger.record(c1)
    tie_ledger.record(c2)
    tie_ledger.record(c3_blocked)
    assert tie_ledger.best() is not None and tie_ledger.best().trial_index == 2

    regressed = TrialCandidate(4, (), plan, AgentReport("review", True), {}, TrialScore(68.0, 80.0, 12.0, 0.0, 0.0, 1, 1, 1, 0), rendered=True)
    cmp_dict = compare_trial_candidates(regressed, c2, c2)
    assert cmp_dict["comparison_label"] == "Trial #4 vs #2"
    assert cmp_dict["trend"] == "regressed"
    assert cmp_dict["should_backtrack"] is True
    assert "Trial #4 vs #2" in cmp_dict["summary"]

    # Early-blocked evaluate_trial_candidate paths attach deterministic [0, 45] TrialScore too.
    from pathlib import Path
    import numpy as np
    from photocoach.coach import build_request
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import evaluate_trial_candidate
    from photocoach.state import EditValues, StateStore

    store = StateStore()
    store.activate(Path("detail-gate.arw"), "a" * 64)
    st = store.current
    px = np.full((32, 48, 3), 90, dtype=np.uint8)
    early_req = build_request(st, st, store.events, px, px, question="Sharpen", source_size=(48, 32))
    early_detail_acts = resolve_actions(
        [{"operation": "set", "parameter": "detail.sharpening", "value": 30.0}],
        EditValues(),
        (48, 32),
    )
    rep_early_blocked, _ = evaluate_trial_candidate(
        early_req,
        plan,
        early_detail_acts,
        lambda _vals: px,
        allow_detail=False,
    )
    assert not rep_early_blocked.can_apply
    assert rep_early_blocked.score is not None
    assert 0.0 <= rep_early_blocked.score.total <= 45.0


def test_histogram_clipping_telemetry_matches_histogram_from_pixels_exact():
    from photocoach.coach_agent import (
        HIGHLIGHT_CLIP_KINDS,
        histogram_clipping_telemetry,
        measure_channel_clipping,
    )
    from photocoach.histogram import histogram_from_pixels

    assert HIGHLIGHT_CLIP_KINDS == ("none", "single_channel", "dual_channel", "neutral_blowout")

    # Build a synthetic frame containing every 255/0 bitmask, near-white (250..254),
    # near-black (1..5), and neutral midtones.
    rows = [
        [255, 255, 255],  # all 3 clipped white
        [255, 255, 100],  # dual R+G
        [255, 110, 255],  # dual R+B
        [90, 255, 255],   # dual G+B
        [255, 140, 80],   # single R (sunset)
        [70, 255, 120],   # single G
        [60, 90, 255],    # single B (neon)
        [0, 0, 0],        # all 3 crushed black
        [0, 12, 18],      # single R floor
        [252, 250, 120],  # near white R & G, not 255
        [3, 5, 110],      # near black R & G, not 0
        [128, 128, 128],  # clean midtone
    ]
    px = np.array(rows, dtype=np.uint8).reshape(3, 4, 3)
    hist = histogram_from_pixels(px)
    tele = histogram_clipping_telemetry(px, round_digits=None)

    assert abs(tele["white_percent"] - hist["white_percent"]) < 1e-12
    assert abs(tele["all_white_percent"] - hist["all_white_percent"]) < 1e-12
    assert abs(tele["black_percent"] - hist["black_percent"]) < 1e-12
    for ch in ("r", "g", "b"):
        assert abs(tele["channel_white_percent"][ch] - hist["channel_white_percent"][ch]) < 1e-12
        assert abs(tele["channel_near_white_percent"][ch] - hist["channel_near_white_percent"][ch]) < 1e-12
        assert abs(tele["channel_black_percent"][ch] - hist["channel_black_percent"][ch]) < 1e-12
        assert abs(tele["channel_near_black_percent"][ch] - hist["channel_near_black_percent"][ch]) < 1e-12

    # 1x1 edge cases for every clip kind
    single_1x1 = np.array([[[255, 80, 20]]], dtype=np.uint8)
    s1 = measure_channel_clipping(single_1x1)
    assert s1["highlight_clip_kind"] == "single_channel"
    assert s1["clipped_channels"] == ["r"]
    assert s1["surviving_texture_channels"] == ["g", "b"]
    assert s1["single_channel_ceiling_fraction"] == 1.0
    assert s1["all_channels_ceiling_fraction"] == 0.0

    dual_px = np.full((2, 2, 3), [255, 255, 40], dtype=np.uint8)
    d2 = measure_channel_clipping(dual_px)
    assert d2["highlight_clip_kind"] == "dual_channel"
    assert d2["clipped_channels"] == ["r", "g"]
    assert d2["surviving_texture_channels"] == ["b"]
    assert d2["dual_channel_ceiling_fraction"] == 1.0
    assert d2["all_channels_ceiling_fraction"] == 0.0

    neutral_px = np.full((2, 2, 3), 255, dtype=np.uint8)
    n2 = measure_channel_clipping(neutral_px)
    assert n2["highlight_clip_kind"] == "neutral_blowout"
    assert n2["clipped_channels"] == ["r", "g", "b"]
    assert n2["surviving_texture_channels"] == []
    assert n2["all_channels_ceiling_fraction"] == 1.0


def test_measure_preview_and_evidence_context_channel_clipping():
    from photocoach.coach import build_request
    from photocoach.coach_agent import evidence_context, measure_preview

    before = np.full((40, 40, 3), [70, 55, 45], dtype=np.uint8)
    before[0:10, 12:28] = [220, 130, 85]

    after = np.full((40, 40, 3), [85, 68, 55], dtype=np.uint8)
    after[0:10, 12:28] = [255, 160, 110]  # 160/1600 = 10% single-channel R clipping

    m = measure_preview(after)
    assert m["whole"]["all_channels_ceiling_fraction"] == 0.0
    assert abs(m["whole"]["single_channel_ceiling_fraction"] - 0.10) < 1e-6

    store = StateStore()
    store.activate(Path("sunset.arw"), "b" * 64)
    st = store.current
    roi = (0.30, 0.0, 0.70, 0.25)
    req = build_request(
        st,
        st,
        store.events,
        before,
        after,
        question="Lift shadows without blowing out sunset clouds.",
        source_size=(40, 40),
        roi=roi,
    )

    ctx_with_before = evidence_context(req, include_before=True)
    assert "histogram_clipping" in ctx_with_before
    assert ctx_with_before["histogram_clipping"]["highlight_clip_kind"] == "single_channel"
    assert ctx_with_before["histogram_clipping"]["all_white_percent"] == 0.0
    assert "before_histogram_clipping" in ctx_with_before
    assert "roi_histogram_clipping" in ctx_with_before
    assert ctx_with_before["roi_histogram_clipping"]["highlight_clip_kind"] == "single_channel"
    assert ctx_with_before["roi_histogram_clipping"]["clipped_channels"] == ["r"]

    req_no_roi = build_request(
        st,
        st,
        store.events,
        before,
        after,
        question="Check exposure.",
        source_size=(40, 40),
    )
    ctx_no_before = evidence_context(req_no_roi, include_before=False)
    assert "before_histogram_clipping" not in ctx_no_before
    assert "roi_histogram_clipping" not in ctx_no_before


def test_trial_scoring_single_channel_chromatic_vs_neutral_and_roi_blowout():
    from photocoach.coach import build_request
    from photocoach.coach_agent import (
        AgentPlan,
        AgentReport,
        CheckResult,
        Finding,
        VerificationCheck,
        build_reflexion_prompt_summary,
        evaluate_trial_candidate,
        score_trial_candidate,
    )
    from photocoach.state import EditValues

    store = StateStore()
    store.activate(Path("grounding.arw"), "c" * 64)
    st = store.current
    size = (100, 100)

    # Case A: Single-channel sunset red saturation after shadow/exposure lift
    before_sunset = np.full((100, 100, 3), [45, 32, 22], dtype=np.uint8)
    before_sunset[0:20, 0:40] = [232, 148, 92]
    after_sunset = np.full((100, 100, 3), [72, 54, 40], dtype=np.uint8)
    after_sunset[0:20, 0:40] = [255, 174, 118]  # 8% single-channel red

    req_sunset = build_request(
        st,
        st,
        store.events,
        before_sunset,
        before_sunset,
        question="Lift shadows and protect highlights in this sunset.",
        source_size=size,
    )
    plan_sunset = AgentPlan(
        decision="recommend",
        objective="Lift dark shadows and protect highlights while preserving warm sky color",
        findings=(
            Finding(
                region="top_center",
                observation="Warm sunset horizon sky.",
                interpretation="Protect luminance detail.",
                category="technical",
                confidence="high",
            ),
        ),
        checks=(
            VerificationCheck("whole", "mean_luminance", "increase", "Shadows lift"),
            VerificationCheck("whole", "display_floor_fraction", "preserve", "Keep shadow detail"),
        ),
        uncertainty="None",
    )
    acts = resolve_actions(
        [{"operation": "set", "parameter": "shadows", "value": 0.35}],
        EditValues(),
        size,
    )
    rep_sunset, md_sunset = evaluate_trial_candidate(
        req_sunset,
        plan_sunset,
        acts,
        lambda vals: before_sunset if vals.shadows == 0.0 else after_sunset,
    )
    assert md_sunset["chromatic_ceiling_only"] is True
    assert md_sunset["highlight_clip_kind"] == "single_channel"
    assert md_sunset["all_channels_ceiling_delta"] == 0.0
    assert md_sunset["single_channel_ceiling_delta"] > 0.05
    assert md_sunset["warnings"] == []
    assert rep_sunset.can_apply
    assert rep_sunset.score is not None and rep_sunset.score.total >= 80.0

    refl = build_reflexion_prompt_summary(rep_sunset, md_sunset)
    assert refl["needs_repair"] is False
    assert refl["clipping_grounding"] == "chromatic_ceiling_only"

    # Highlight-goal parity: single-channel should score higher than neutral blowout
    after_neutral = after_sunset.copy()
    after_neutral[0:20, 0:40] = [255, 255, 255]  # 8% true all-channel blowout
    rep_neutral, md_neutral = evaluate_trial_candidate(
        req_sunset,
        plan_sunset,
        acts,
        lambda vals: before_sunset if vals.shadows == 0.0 else after_neutral,
    )
    assert md_neutral["chromatic_ceiling_only"] is False
    assert md_neutral["highlight_clip_kind"] == "neutral_blowout"
    assert md_neutral["all_channels_ceiling_delta"] > 0.05
    assert md_neutral["warnings"]
    assert build_reflexion_prompt_summary(rep_neutral, md_neutral)["needs_repair"] is True
    assert rep_sunset.score.total > rep_neutral.score.total + 15.0

    # Case B: Dual-channel clipping (R+G at 255, B surviving) — treated gently vs neutral blowout
    after_dual = after_sunset.copy()
    after_dual[0:20, 0:40] = [255, 255, 110]
    rep_dual, md_dual = evaluate_trial_candidate(
        req_sunset,
        plan_sunset,
        acts,
        lambda vals: before_sunset if vals.shadows == 0.0 else after_dual,
    )
    assert md_dual["highlight_clip_kind"] == "dual_channel"
    assert md_dual["chromatic_ceiling_only"] is False
    assert md_dual["all_channels_ceiling_delta"] == 0.0
    assert rep_dual.score is not None
    assert rep_sunset.score.total >= rep_dual.score.total > rep_neutral.score.total

    # Case C: Localized ROI neutral blowout (80/10000 = 0.008 whole-frame <= 0.01,
    # while inside 30x30 ROI = 80/900 = 0.0889 > 0.02)
    after_roi_blowout = np.full((100, 100, 3), [72, 54, 40], dtype=np.uint8)
    after_roi_blowout[10:20, 40:48] = [255, 255, 255]  # 80 px inside ROI
    req_roi = build_request(
        st,
        st,
        store.events,
        before_sunset,
        before_sunset,
        question="Lift shadows without blowing out the window ROI.",
        source_size=size,
        roi=(0.35, 0.05, 0.65, 0.35),
    )
    rep_roi, md_roi = evaluate_trial_candidate(
        req_roi,
        plan_sunset,
        acts,
        lambda vals: before_sunset if vals.shadows == 0.0 else after_roi_blowout,
    )
    assert md_roi["all_channels_ceiling_delta"] < 0.01
    assert md_roi["roi_clipping"]["all_channels_ceiling_delta"] > 0.02
    assert md_roi["roi_clipping"]["before_kind"] == "none"
    assert md_roi["roi_clipping"]["after_kind"] == "neutral_blowout"
    assert build_reflexion_prompt_summary(rep_roi, md_roi)["needs_repair"] is True
    assert any("ROI" in w and "all R/G/B channels clipped to 255" in w for w in md_roi["warnings"])

    # Case D: Legacy caller fallback when all_channels_ceiling_delta is omitted
    rep_legacy = AgentReport(
        status="ok",
        can_apply=True,
        checks=(
            CheckResult(plan_sunset.checks[0], 0.25, 0.30, "observed"),
            CheckResult(plan_sunset.checks[1], 0.0, 0.0, "observed"),
        ),
    )
    legacy_score = score_trial_candidate(
        rep_legacy,
        {
            "whole_luminance_delta": 0.05,
            "ceiling_delta": 0.04,
            "floor_delta": 0.0,
            "warnings": ["More pixels reach the display ceiling."],
        },
        plan=plan_sunset,
    )
    assert legacy_score.clipping_penalty > 5.0
    assert legacy_score.goal_alignment < 0.0
    assert legacy_score.total < rep_sunset.score.total

    # Case E: Whole-frame all+dual > 0.02 + ROI single-channel must NOT contradict warnings
    after_mixed_roi = before_sunset.copy()
    after_mixed_roi[:] = [72, 54, 40]
    # Whole frame: 100 all-white (0.01) + 150 dual-white (0.015) outside ROI -> all+dual = 0.025 > 0.02
    after_mixed_roi[80:90, 0:10] = [255, 255, 255]
    after_mixed_roi[80:95, 10:20] = [255, 255, 100]
    # Inside ROI: +300 single-channel red pixels (300/900 = 33.3% > 0.02)
    after_mixed_roi[5:25, 35:50] = [255, 174, 118]
    rep_mixed, md_mixed = evaluate_trial_candidate(
        req_roi,
        plan_sunset,
        acts,
        lambda vals: before_sunset if vals.shadows == 0.0 else after_mixed_roi,
    )
    assert md_mixed["warnings"]
    assert md_mixed["chromatic_ceiling_only"] is False


def test_curve_tonal_grounding_presets_matte_and_trial_scoring():
    import numpy as np
    from dataclasses import replace
    from pathlib import Path
    from photocoach.adjustments import render_edit
    from photocoach.agent_eval import _FULL_RETOUCH_PASS2
    from photocoach.coach import build_request
    from photocoach.coach_actions import resolve_actions
    from photocoach.imaging import quantize_srgb
    from photocoach.coach_agent import (
        AgentReport,
        CheckResult,
        analyze_rgb_curve,
        build_reflexion_prompt_summary,
        evaluate_trial_candidate,
        evidence_context,
        has_faded_matte_goal,
        parse_plan,
        score_trial_candidate,
    )
    from photocoach.presets import builtin_presets, preset_description
    from photocoach.state import EditValues, StateStore

    # 1. Negation-aware EN/ZH matte intent detector (P1/P2 hardened against splits, bare tokens & scoped verbs)
    assert has_faded_matte_goal(goal="Give it a faded film matte look with lifted shadows.") is True
    assert has_faded_matte_goal(question="想要一点复古胶片褪色感和灰雾阴影") is True
    assert has_faded_matte_goal(goal="Give me a non-harsh faded film look") is True
    assert has_faded_matte_goal(goal="Fix the exposure and give it a vintage film look") is True
    assert has_faded_matte_goal(question="改善曝光并做出复古胶片感") is True
    assert has_faded_matte_goal(goal="Add punchy contrast without faded blacks.") is False
    assert has_faded_matte_goal(goal="Give me crisp contrast rather than faded blacks.") is False
    assert has_faded_matte_goal(goal="Give me crisp contrast instead of faded blacks.") is False
    assert has_faded_matte_goal(question="我要通透对比度，而非灰雾黑位") is False
    assert has_faded_matte_goal(goal="Add a smooth radial gradient fade on the sky") is False
    assert has_faded_matte_goal(goal="Pick neutral white balance on this matte gray wall") is False
    assert has_faded_matte_goal(goal="Export for matte paper print") is False
    assert has_faded_matte_goal(goal="My photo already has faded blacks, make it punchy") is False
    assert has_faded_matte_goal(goal="I dislike the faded look") is False
    assert has_faded_matte_goal(question="不要灰雾或褪色黑位，保持扎实纯黑") is False
    assert has_faded_matte_goal(goal="Fix washed out blacks and anchor blacks cleanly.") is False
    assert has_faded_matte_goal(goal="Darkroom curve punch without matte shadows.") is False

    # 2. Built-in presets and _FULL_RETOUCH_PASS2 curve must produce zero false-positive issues
    collinear = analyze_rgb_curve([(0.0, 0.0), (0.25, 0.25), (0.75, 0.75), (1.0, 1.0)])
    assert collinear["status"] == "identity" and collinear["issues"] == []
    assert analyze_rgb_curve(EditValues().rgb_curve)["status"] == "identity"

    for preset in builtin_presets():
        diag = analyze_rgb_curve(
            preset.values.rgb_curve,
            contrast=preset.values.contrast,
            goal=preset_description(preset),
        )
        assert diag["status"] in ("identity", "clean"), f"Preset {preset.name} flagged: {diag}"
        assert diag["issues"] == [], f"Preset {preset.name} had false issues: {diag}"

    retouch_pts = next(a["points"] for a in _FULL_RETOUCH_PASS2 if a.get("operation") == "set_curve")
    retouch_diag = analyze_rgb_curve(retouch_pts, contrast=0.06)
    assert retouch_diag["status"] == "clean" and retouch_diag["issues"] == []

    # 3. Classify washed_black, matte_film_intent, crushed_shadows, steep_midtone_slope, non_monotonic
    washed = analyze_rgb_curve([[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]], goal="Clean crisp punch")
    assert washed["status"] == "washed_black" and abs(washed["black_point_y"] - 0.14) < 1e-4

    matte = analyze_rgb_curve(
        [[0.0, 0.11], [0.25, 0.26], [0.75, 0.76], [1.0, 0.96]],
        goal="Subtle faded film matte look",
    )
    assert matte["status"] == "matte_film_intent" and matte["matte_film_intent"] is True and matte["issues"] == []

    excessive_matte = analyze_rgb_curve([[0.0, 0.25], [0.5, 0.56], [1.0, 0.96]], goal="Faded film matte look")
    assert excessive_matte["status"] == "washed_black"

    crushed = analyze_rgb_curve([[0.0, 0.0], [0.18, 0.0], [0.55, 0.55], [1.0, 1.0]])
    assert crushed["status"] == "crushed_shadows" and crushed["shadow_crush_x"] >= 0.18

    steep = analyze_rgb_curve([[0.0, 0.0], [0.32, 0.10], [0.68, 0.92], [1.0, 1.0]])
    assert steep["status"] == "steep_midtone_slope" and steep["midtone_max_slope"] > 2.0

    stacked = analyze_rgb_curve([[0.0, 0.0], [0.25, 0.14], [0.75, 0.86], [1.0, 1.0]], contrast=0.80)
    assert stacked["status"] == "steep_midtone_slope" and stacked["effective_midtone_slope"] > 2.35

    non_mono = analyze_rgb_curve([[0.0, 0.0], [0.30, 0.65], [0.60, 0.35], [1.0, 1.0]])
    assert non_mono["status"] == "non_monotonic" and non_mono["is_monotonic"] is False

    eps_crush = analyze_rgb_curve([[0.0, 0.01], [0.5, 0.01 + 1e-13], [1.0, 1.0]])
    assert eps_crush["status"] == "crushed_shadows" and abs(eps_crush["shadow_crush_x"] - 0.5) < 1e-4
    eps_clip = analyze_rgb_curve([[0.0, 0.0], [0.5, 0.99 - 1e-13], [1.0, 0.99]])
    assert abs(eps_clip["highlight_clip_span"] - 0.5) < 1e-4

    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))[:, :, None].repeat(3, axis=2)
    with_px = analyze_rgb_curve([[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]], pixels=ramp)
    assert with_px["preview_tonal_stats"] is not None
    assert "empty_midtone_bin_fraction" in with_px["preview_tonal_stats"]

    # 4. Evaluate trial blocking, warnings, score penalties, matte exemption, and untouched baseline safety
    store = StateStore()
    store.activate(Path("synthetic_curve_01.arw"), "c" * 64)
    st = store.current
    assert st is not None
    lin_ramp = np.tile(np.linspace(0.02, 0.85, 64, dtype=np.float32), (64, 1))[:, :, None].repeat(3, axis=2)
    before_ramp = quantize_srgb(render_edit(lin_ramp, st.values))
    render_fn = lambda vals: quantize_srgb(render_edit(lin_ramp, vals))
    wf = parse_plan({
        "version": 1, "decision": "recommend", "objective": "Shape tone curve cleanly.",
        "findings": [{"region": "whole", "observation": "Ramp.", "interpretation": "Add clean S-curve.", "category": "technical", "confidence": "high"}],
        "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Balanced tones."}],
        "uncertainty": "Reduced preview.",
    })
    st_goal = replace(st, goal="Add clean S-curve punch.")
    req = build_request(st_goal, st_goal, store.events, before_ramp, before_ramp, question="Add clean S-curve punch.", source_size=(64, 64))

    acts_bad = resolve_actions([{"operation": "set_curve", "points": [[0.0, 0.0], [0.30, 0.65], [0.60, 0.35], [1.0, 1.0]]}], st.values)
    rep_bad, md_bad = evaluate_trial_candidate(req, wf, acts_bad, render_fn)
    assert rep_bad.can_apply is False
    assert "curve_non_monotonic" in md_bad["failed_checks"]
    assert rep_bad.score is not None and rep_bad.score.curve_penalty == 25.0 and rep_bad.score.total <= 45.0

    acts_wash = resolve_actions([{"operation": "set_curve", "points": [[0.0, 0.14], [0.5, 0.52], [1.0, 1.0]]}], st.values)
    rep_wash, md_wash = evaluate_trial_candidate(req, wf, acts_wash, render_fn)
    assert md_wash["curve_grounding"]["guard_triggered"] is True
    assert rep_wash.score is not None and rep_wash.score.curve_penalty >= 14.0
    ref_wash = build_reflexion_prompt_summary(rep_wash, md_wash, score=rep_wash.score)
    assert ref_wash["needs_repair"] is True and ref_wash["curve_grounding"] == "washed_black"

    acts_ok = resolve_actions([{"operation": "set_curve", "points": [[0.0, 0.0], [0.25, 0.22], [0.75, 0.78], [1.0, 1.0]]}], st.values)
    rep_ok, md_ok = evaluate_trial_candidate(req, wf, acts_ok, render_fn)
    assert md_ok["curve_grounding"]["guard_triggered"] is False
    assert rep_ok.score is not None and rep_ok.score.curve_penalty == 0.0
    assert rep_ok.score.total > rep_wash.score.total

    st_matte = replace(st, goal="Subtle faded film matte look.")
    req_matte = build_request(st_matte, st_matte, store.events, before_ramp, before_ramp, question="Subtle faded film matte look.", source_size=(64, 64))
    acts_matte = resolve_actions([{"operation": "set_curve", "points": [[0.0, 0.11], [0.25, 0.26], [0.75, 0.76], [1.0, 0.96]]}], st.values)
    rep_matte, md_matte = evaluate_trial_candidate(req_matte, wf, acts_matte, render_fn)
    assert md_matte["curve_grounding"]["matte_film_intent"] is True
    assert md_matte["curve_grounding"]["guard_triggered"] is False
    assert not md_matte["warnings"]
    assert rep_matte.score is not None and rep_matte.score.curve_penalty == 0.0
    assert build_reflexion_prompt_summary(rep_matte, md_matte, score=rep_matte.score)["needs_repair"] is False

    # Pre-existing washed_black baseline must NOT penalize unrelated exposure/shadow edits
    st_pre_washed = replace(st, goal="Lift midtones.", rgb_curve=((0.0, 0.13), (0.5, 0.52), (1.0, 1.0)))
    before_pre = render_fn(st_pre_washed.values)
    req_pre = build_request(st_pre_washed, st_pre_washed, store.events, before_pre, before_pre, question="Lift midtones.", source_size=(64, 64))
    assert evidence_context(req_pre)["curve_diagnostics"]["status"] == "washed_black"
    acts_ev = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.25}], st_pre_washed.values)
    rep_pre, md_pre = evaluate_trial_candidate(req_pre, wf, acts_ev, render_fn)
    assert md_pre["curve_grounding"]["status"] == "washed_black"
    assert md_pre["curve_grounding"]["guard_triggered"] is False
    assert rep_pre.score is not None and rep_pre.score.curve_penalty == 0.0

    # Legacy fallback when metrics_delta omits curve warnings
    rep_leg = AgentReport(status="ok", can_apply=True, checks=(CheckResult(wf.checks[0], 0.4, 0.45, "observed"),))
    leg_score = score_trial_candidate(
        rep_leg,
        {"whole_luminance_delta": 0.02, "ceiling_delta": 0.0, "floor_delta": 0.0, "curve_grounding": {"status": "washed_black", "guard_triggered": True}},
        plan=wf,
    )
    assert leg_score.curve_penalty > 5.0

    # Steep shadow/highlight segment (max_slope=3.0 > 2.6, calm midtone=0.57) uses max_slope message and scaled penalty
    acts_edge_steep = resolve_actions([{"operation": "set_curve", "points": [[0.0, 0.0], [0.15, 0.45], [0.85, 0.85], [1.0, 1.0]]}], st.values)
    rep_es, md_es = evaluate_trial_candidate(req, wf, acts_edge_steep, render_fn)
    assert md_es["curve_grounding"]["status"] == "steep_midtone_slope"
    assert any("max slope 3.00 > 2.60" in w for w in md_es["warnings"])
    assert rep_es.score is not None and rep_es.score.curve_penalty > 13.0


def test_shadow_crush_telemetry_matches_histogram_and_moody_trial_scoring():
    """Verify shadow crush parity with histogram_from_pixels, chromatic-vs-crush scoring, ROI, and intent."""
    from photocoach.agent_eval import _FULL_RETOUCH_PASS2
    from photocoach.coach import validate_coach_roi
    from photocoach.coach_agent import (
        SHADOW_CHROMATIC_TONES,
        SHADOW_CRUSH_KINDS,
        build_reflexion_prompt_summary,
        evaluate_trial_candidate,
        has_moody_shadow_goal,
        histogram_clipping_telemetry,
        measure_channel_clipping,
        measure_shadow_crush,
        score_trial_candidate,
        shadow_crush_telemetry,
    )
    from photocoach.histogram import histogram_from_pixels
    from photocoach.presets import builtin_presets
    from photocoach.coach_agent import AgentReport, CheckResult

    assert set(SHADOW_CRUSH_KINDS) == {
        "none", "single_channel_shadow", "dual_channel_shadow", "near_black_crush", "blocked_blacks",
    }
    assert set(SHADOW_CHROMATIC_TONES) == {
        "neutral", "cool_blue_hour", "warm_split_tone", "deep_green", "chromatic",
    }

    # Exact < 1e-12 parity with histogram_from_pixels on mixed pixels
    mixed = np.zeros((10, 10, 3), dtype=np.uint8)
    mixed[:2, :5] = [0, 0, 0]        # 10 px all zero + all near-black
    mixed[2:4, :5] = [3, 4, 2]       # 10 px all near-black (not 0)
    mixed[4:7, :] = [0, 22, 64]      # 30 px single-channel blue-hour
    mixed[7:9, :] = [48, 22, 0]      # 20 px single-channel warm split-tone
    mixed[9, :5] = [0, 0, 36]        # 5 px dual-channel
    mixed[9, 5:] = [90, 95, 100]     # 5 px clean midtones
    mixed[4, 9] = [0, 38, 0]         # extra chromatic shadow
    h = histogram_from_pixels(mixed)
    sh_exact = shadow_crush_telemetry(mixed, round_digits=None)
    comb_exact = histogram_clipping_telemetry(mixed, round_digits=None)
    assert abs(sh_exact["black_percent"] - h["black_percent"]) < 1e-12
    assert abs(comb_exact["black_percent"] - h["black_percent"]) < 1e-12
    for ch in ("r", "g", "b"):
        assert abs(sh_exact["channel_black_percent"][ch] - h["channel_black_percent"][ch]) < 1e-12
        assert abs(sh_exact["channel_near_black_percent"][ch] - h["channel_near_black_percent"][ch]) < 1e-12
        assert abs(comb_exact["channel_near_black_percent"][ch] - h["channel_near_black_percent"][ch]) < 1e-12

    # 1x1 edge coverage across all crush kinds & chromatic tones
    assert measure_shadow_crush(np.array([[[20, 20, 20]]], dtype=np.uint8))["shadow_crush_kind"] == "none"
    assert measure_shadow_crush(np.array([[[3, 4, 2]]], dtype=np.uint8))["shadow_crush_kind"] == "near_black_crush"
    assert measure_shadow_crush(np.array([[[0, 0, 0]]], dtype=np.uint8))["shadow_crush_kind"] == "blocked_blacks"
    s_blue = measure_shadow_crush(np.array([[[0, 12, 48]]], dtype=np.uint8))
    assert s_blue["shadow_crush_kind"] == "single_channel_shadow"
    assert s_blue["shadow_chromatic_tone"] == "cool_blue_hour"
    s_warm = measure_shadow_crush(np.array([[[48, 20, 0]]], dtype=np.uint8))
    assert s_warm["shadow_crush_kind"] == "single_channel_shadow"
    assert s_warm["shadow_chromatic_tone"] == "warm_split_tone"
    s_green = measure_shadow_crush(np.array([[[0, 36, 0]]], dtype=np.uint8))
    assert s_green["shadow_crush_kind"] == "dual_channel_shadow"
    assert s_green["shadow_chromatic_tone"] == "deep_green"
    s_chrom = measure_shadow_crush(np.array([[[28, 0, 32]]], dtype=np.uint8))
    assert s_chrom["shadow_crush_kind"] == "single_channel_shadow"
    assert s_chrom["shadow_chromatic_tone"] == "chromatic"

    # Negation- and protection-aware moody shadow goal helper (EN + ZH)
    assert has_moody_shadow_goal("blue-hour moody shadows") is True
    assert has_moody_shadow_goal("warm split tone shadows") is True
    assert has_moody_shadow_goal("营造低调蓝调暗部氛围") is True
    assert has_moody_shadow_goal("Don't lift the shadows, keep moody blue-hour depth") is True
    assert has_moody_shadow_goal("不要提亮暗部，保持蓝调暗部氛围") is True
    assert has_moody_shadow_goal("not moody shadows") is False
    assert has_moody_shadow_goal("avoid crushed dark blue-hour blacks") is False
    assert has_moody_shadow_goal("Moody blue-hour shadows without blocked blacks") is False
    assert has_moody_shadow_goal("Add a subtle spotlight on the dark foreground silhouette against the sky.") is False
    assert has_moody_shadow_goal("不要死黑，保持自然") is False
    assert has_moody_shadow_goal("moody blue-hour look but preserve shadow detail") is False
    assert has_moody_shadow_goal("低调氛围但保留暗部细节") is False

    # Zero false positives on all built-in presets & _FULL_RETOUCH_PASS2 using clean tonal ramp
    from photocoach.adjustments import RenderGeometry
    from photocoach.composition import Composition
    w_r, h_r = 210, 140
    ramp = np.linspace(0.004, 0.78, w_r, dtype=np.float32)[None, :, None]
    tonal_lin = np.repeat(np.repeat(ramp, h_r, axis=0), 3, axis=2)
    geom_r = RenderGeometry.full((w_r, h_r), Composition(), (w_r, h_r))
    base_presets_vals = EditValues()
    for preset in builtin_presets():
        p_vals = preset.values if hasattr(preset, "values") else EditValues.from_dict(preset["values"])
        out_p = quantize_srgb(render_edit(tonal_lin, p_vals, geometry=geom_r, source_linear=tonal_lin))
        p_clip = measure_channel_clipping(out_p)
        assert p_clip["all_channels_floor_fraction"] <= 0.01, f"{preset.id} blocked blacks {p_clip['all_channels_floor_fraction']}"
        assert p_clip["all_channels_near_floor_fraction"] <= 0.04, f"{preset.id} near-black {p_clip['all_channels_near_floor_fraction']}"
    p2_vals = resolve_actions(list(_FULL_RETOUCH_PASS2), base_presets_vals)[0]
    p2_vals = replace(base_presets_vals, **dict(p2_vals.changes))
    p2_clip = measure_channel_clipping(quantize_srgb(render_edit(tonal_lin, p2_vals, geometry=geom_r, source_linear=tonal_lin)))
    assert p2_clip["all_channels_floor_fraction"] <= 0.01
    assert p2_clip["all_channels_near_floor_fraction"] <= 0.04

    wf = parse_plan(workflow(checks=[dict(region="center", metric="visual", direction="visual",
                                         expectation="Inspect tonal quality.")]))

    # 1) Blue-hour single-channel shadow -> chromatic_shadow_only=True, no warnings
    lin_blue = np.full((140, 210, 3), (0.04, 0.055, 0.095), dtype=np.float32)
    lin_blue[76:130, 20:190] = (0.0001, 0.0055, 0.032)
    st_b = StateStore()
    st_b.activate(Path("blue_hour.ARW"), "blue-hour-hash", base_rendering="natural_v1")
    st_b.set_parameter("goal", "blue-hour moody shadows")
    before_b = quantize_srgb(render_edit(lin_blue, st_b.current.values))
    req_b = build_request(st_b.current, st_b.current, st_b.events, before_b, before_b, source_size=(210, 140))
    acts_b = resolve_actions([
        {"operation": "set", "parameter": "contrast", "value": 0.12},
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 220.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
    ], st_b.current.values)
    rep_b, md_b = evaluate_trial_candidate(req_b, wf, acts_b, lambda ev: quantize_srgb(render_edit(lin_blue, ev)))
    assert rep_b.can_apply is True and not md_b["warnings"]
    assert md_b["chromatic_shadow_only"] is True
    assert md_b["shadow_grounding"]["whole_kind"] == "single_channel_shadow"
    assert md_b["shadow_grounding"]["shadow_chromatic_tone"] == "cool_blue_hour"
    assert md_b["shadow_grounding"]["moody_shadow_intent"] is True
    assert rep_b.score is not None and rep_b.score.clipping_penalty == 0.0 and rep_b.score.goal_alignment >= 6.0
    ref_b = build_reflexion_prompt_summary(rep_b, md_b)
    assert ref_b["needs_repair"] is False and ref_b["shadow_grounding"] == "chromatic_shadow_only"

    # 2) Warm split-tone shadow -> chromatic_shadow_only=True, warm_split_tone
    lin_warm = np.full((140, 210, 3), (0.08, 0.075, 0.068), dtype=np.float32)
    lin_warm[78:130, 30:180] = (0.026, 0.009, 0.0002)
    st_w = StateStore()
    st_w.activate(Path("warm_split.ARW"), "warm-split-hash", base_rendering="natural_v1")
    st_w.set_parameter("goal", "cinematic warm shadows")
    before_w = quantize_srgb(render_edit(lin_warm, st_w.current.values))
    req_w = build_request(st_w.current, st_w.current, st_w.events, before_w, before_w, source_size=(210, 140))
    acts_w = resolve_actions([
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 34.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.28},
    ], st_w.current.values)
    rep_w, md_w = evaluate_trial_candidate(req_w, wf, acts_w, lambda ev: quantize_srgb(render_edit(lin_warm, ev)))
    assert rep_w.can_apply is True and not md_w["warnings"]
    assert md_w["chromatic_shadow_only"] is True
    assert md_w["shadow_grounding"]["shadow_chromatic_tone"] == "warm_split_tone"
    assert rep_w.score is not None and rep_w.score.clipping_penalty < 2.0

    # 3) Near-black collapse (RGB <= 5 with all=0 blocked blacks == 0)
    lin_nb = np.full((140, 210, 3), (0.12, 0.12, 0.12), dtype=np.float32)
    lin_nb[105:135, 20:190] = (0.0045, 0.0045, 0.0045)
    st_nb = StateStore()
    st_nb.activate(Path("near_black.ARW"), "near-black-hash", base_rendering="natural_v1")
    st_nb.set_parameter("goal", "balanced tonal range")
    before_nb = quantize_srgb(render_edit(lin_nb, st_nb.current.values))
    req_nb = build_request(st_nb.current, st_nb.current, st_nb.events, before_nb, before_nb, source_size=(210, 140))
    acts_nb = resolve_actions([
        {"operation": "set", "parameter": "blacks", "value": -0.27},
        {"operation": "set", "parameter": "contrast", "value": 0.16},
    ], st_nb.current.values)
    rep_nb, md_nb = evaluate_trial_candidate(req_nb, wf, acts_nb, lambda ev: quantize_srgb(render_edit(lin_nb, ev)))
    assert md_nb["all_channels_floor_delta"] == 0.0 and md_nb["all_channels_near_floor_delta"] > 0.04
    assert md_nb["shadow_grounding"]["guard_triggered"] is True
    assert "near_black_crush" in md_nb["shadow_grounding"]["triggered_issues"]
    assert md_nb["chromatic_shadow_only"] is False
    ref_nb = build_reflexion_prompt_summary(rep_nb, md_nb)
    assert ref_nb["needs_repair"] is True and "Shadow repair:" in ref_nb["instruction"]

    # Bounded moody near-black vs excess (> 12% near-black crush)
    st_nb_moody = StateStore()
    st_nb_moody.activate(Path("near_black.ARW"), "near-black-hash", base_rendering="natural_v1")
    st_nb_moody.set_parameter("goal", "moody shadow look")
    req_nb_moody = build_request(st_nb_moody.current, st_nb_moody.current, st_nb_moody.events, before_nb, before_nb, source_size=(210, 140))
    lin_nb_mod = np.full((140, 210, 3), (0.12, 0.12, 0.12), dtype=np.float32)
    lin_nb_mod[112:125, 20:190] = (0.0045, 0.0045, 0.0045)  # ~7.5% pixels -> <= 0.12 moody cap
    before_nb_mod = quantize_srgb(render_edit(lin_nb_mod, st_nb_moody.current.values))
    rep_nb_ok, md_nb_ok = evaluate_trial_candidate(
        build_request(st_nb_moody.current, st_nb_moody.current, st_nb_moody.events, before_nb_mod, before_nb_mod, source_size=(210, 140)),
        wf, acts_nb, lambda ev: quantize_srgb(render_edit(lin_nb_mod, ev)),
    )
    assert md_nb_ok["shadow_grounding"]["guard_triggered"] is False and not md_nb_ok["warnings"]
    rep_nb_over, md_nb_over = evaluate_trial_candidate(req_nb_moody, wf, acts_nb, lambda ev: quantize_srgb(render_edit(lin_nb, ev)))
    assert md_nb_over["shadow_grounding"]["guard_triggered"] is True and "near_black_crush" in md_nb_over["shadow_grounding"]["triggered_issues"]

    # 4) Localized ROI blocked blacks (whole <= 0.01, ROI > 0.02)
    lin_roi = np.full((140, 210, 3), (0.14, 0.15, 0.16), dtype=np.float32)
    lin_roi[78:92, 95:113] = (0.0035, 0.0035, 0.0035)
    st_r = StateStore()
    st_r.activate(Path("roi_black.ARW"), "roi-black-hash", base_rendering="natural_v1")
    st_r.set_parameter("goal", "inspect local dark shadow patch")
    before_r = quantize_srgb(render_edit(lin_roi, st_r.current.values))
    roi_norm = validate_coach_roi([0.44, 0.54, 0.56, 0.67])
    req_r = build_request(st_r.current, st_r.current, st_r.events, before_r, before_r,
                          roi=roi_norm, source_size=(210, 140))
    acts_r = resolve_actions([
        {"operation": "set", "parameter": "blacks", "value": -0.80},
        {"operation": "set", "parameter": "contrast", "value": 0.45},
    ], st_r.current.values)
    rep_r, md_r = evaluate_trial_candidate(req_r, wf, acts_r, lambda ev: quantize_srgb(render_edit(lin_roi, ev)))
    assert md_r["all_channels_floor_delta"] <= 0.01
    assert md_r["roi_shadow_crush"]["all_channels_floor_delta"] > 0.02
    assert "roi_blocked_blacks" in md_r["shadow_grounding"]["triggered_issues"]
    assert md_r["chromatic_shadow_only"] is False
    assert rep_r.score is not None and rep_r.score.clipping_penalty >= 8.0
    assert build_reflexion_prompt_summary(rep_r, md_r)["needs_repair"] is True

    # 5) Legacy fallback (score_trial_candidate without all_channels_floor_delta) + evidence_context shadow fields
    rep_leg = AgentReport(status="ok", can_apply=True, checks=(CheckResult(wf.checks[0], None, None, "visual"),))
    leg_sh_score = score_trial_candidate(rep_leg, {"whole_luminance_delta": 0.01, "ceiling_delta": 0.0, "floor_delta": 0.05}, plan=wf)
    assert leg_sh_score.clipping_penalty >= 8.0

    # P1-4: monotonic ROI near-black penalty + moody deepening not penalized by _LIFT_GOAL_RE
    s_roi_mild = score_trial_candidate(
        rep_leg,
        {
            "whole_luminance_delta": -0.02,
            "all_channels_ceiling_delta": 0.0,
            "all_channels_floor_delta": 0.0,
            "all_channels_near_floor_delta": 0.0,
            "roi_clipping": {"all_channels_ceiling_delta": 0.0},
            "roi_shadow_crush": {"all_channels_floor_delta": 0.025, "all_channels_near_floor_delta": 0.02},
            "moody_shadow_intent": False,
        },
        plan=wf,
        goal="preserve shadow detail",
    )
    s_roi_severe_nb = score_trial_candidate(
        rep_leg,
        {
            "whole_luminance_delta": -0.02,
            "all_channels_ceiling_delta": 0.0,
            "all_channels_floor_delta": 0.0,
            "all_channels_near_floor_delta": 0.0,
            "roi_clipping": {"all_channels_ceiling_delta": 0.0},
            "roi_shadow_crush": {"all_channels_floor_delta": 0.025, "all_channels_near_floor_delta": 0.90},
            "moody_shadow_intent": False,
        },
        plan=wf,
        goal="preserve shadow detail",
    )
    assert s_roi_severe_nb.clipping_penalty > s_roi_mild.clipping_penalty

    s_moody_deepen = score_trial_candidate(
        rep_leg,
        {
            "whole_luminance_delta": -0.02,
            "all_channels_ceiling_delta": 0.0,
            "all_channels_floor_delta": 0.0,
            "all_channels_near_floor_delta": 0.0,
            "dual_channel_floor_delta": 0.0,
            "single_channel_floor_delta": 0.04,
            "chromatic_shadow_only": True,
            "shadow_crush_kind": "single_channel_shadow",
            "moody_shadow_intent": True,
        },
        plan=wf,
        goal="Deep moody blue-hour shadows",
    )
    assert s_moody_deepen.goal_alignment >= 6.5

    mp = measure_preview(mixed)
    assert mp["whole"]["single_channel_floor_fraction"] > 0.4
    assert mp["whole"]["all_channels_near_floor_fraction"] > mp["whole"]["display_floor_fraction"]

    ev_ctx = evidence_context(req_r, include_before=True)
    assert ev_ctx["histogram_clipping"]["shadow_crush_kind"] in SHADOW_CRUSH_KINDS
    assert "roi_histogram_clipping" in ev_ctx
    assert ev_ctx["roi_histogram_clipping"]["shadow_crush_kind"] in SHADOW_CRUSH_KINDS
    assert "before_histogram_clipping" in ev_ctx

    # 6) Mixed whole-crush + ROI single-channel non-contradiction guard
    mixed_whole_and_roi = np.full((100, 100, 3), (65, 70, 75), dtype=np.uint8)
    mixed_whole_and_roi_after = mixed_whole_and_roi.copy()
    mixed_whole_and_roi_after[:25, :] = [0, 0, 0]       # whole blocked blacks (>1%)
    mixed_whole_and_roi_after[50:80, 50:80] = [0, 20, 60]  # ROI single-channel
    req_mix = build_request(st_r.current, st_r.current, st_r.events, mixed_whole_and_roi, mixed_whole_and_roi,
                            roi=validate_coach_roi([0.5, 0.5, 0.8, 0.8]), source_size=(100, 100))
    rep_mix, md_mix = evaluate_trial_candidate(
        req_mix, wf,
        resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": -0.1}], st_r.current.values),
        lambda ev: mixed_whole_and_roi_after if ev.exposure_ev < 0 else mixed_whole_and_roi,
    )
    assert md_mix["shadow_grounding"]["guard_triggered"] is True
    assert md_mix["chromatic_shadow_only"] is False


def test_color_balance_grounding_zones_intents_presets_and_scoring():
    """Verify pure-NumPy 3-zone CIELAB balance, WB+grading conflict, EN/ZH intents, presets, and TrialScore."""
    from photocoach.adjustments import RenderGeometry
    from photocoach.agent_eval import _FULL_RETOUCH_PASS2
    from photocoach.coach import validate_coach_roi
    from photocoach.coach_agent import (
        COLOR_BALANCE_ISSUE_KINDS,
        COLOR_BALANCE_KINDS,
        COLOR_CAST_DIRECTIONS,
        AgentReport,
        CheckResult,
        TrialScore,
        build_reflexion_prompt_summary,
        evaluate_trial_candidate,
        has_creative_color_grade_goal,
        has_neutral_balance_protect_goal,
        has_skin_tone_protect_goal,
        measure_color_balance_shift,
        score_trial_candidate,
    )
    from photocoach.color_grading import ColorGrading, ColorWheel
    from photocoach.composition import Composition
    from photocoach.imaging import RawOptions
    from photocoach.presets import builtin_presets

    assert set(COLOR_BALANCE_KINDS) == {
        "neutral", "split_tone_clean", "creative_grade_intent",
        "neutral_gray_shift", "midtone_cast", "skin_tone_shift", "wb_grading_conflict",
    }
    assert "teal_cyan" in COLOR_CAST_DIRECTIONS and "green_cast" in COLOR_CAST_DIRECTIONS
    assert "wb_grading_conflict" in COLOR_BALANCE_ISSUE_KINDS and "roi_skin_tone_shift" in COLOR_BALANCE_ISSUE_KINDS

    # Validation edge cases (1x1 allowed, mismatch or invalid dtype rejected)
    one_px = np.array([[[128, 128, 128]]], dtype=np.uint8)
    cb_one = measure_color_balance_shift(one_px)
    assert cb_one["color_balance_kind"] == "neutral" and cb_one["dominant_cast"] == "neutral"
    with pytest.raises(ValueError, match="Color balance"):
        measure_color_balance_shift(np.zeros((2, 2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Before pixels"):
        measure_color_balance_shift(one_px, before_pixels=np.zeros((2, 2, 3), dtype=np.uint8))

    # Clause- and negation-aware EN/ZH intent helpers
    assert has_creative_color_grade_goal("Cinematic teal and orange split-tone look. 青橙电影色调") is True
    assert has_creative_color_grade_goal("don't give it a teal and orange grade") is False
    assert has_creative_color_grade_goal("不要青橙调，保持自然") is False
    assert has_creative_color_grade_goal("fix the warm color cast") is False
    assert has_creative_color_grade_goal("Warm sunset film grade", question="Avoid stylized color grading") is False
    assert has_skin_tone_protect_goal("Cool shadows while keeping portrait skin tones natural") is True
    assert has_skin_tone_protect_goal("keep skin natural, warm highlights") is True
    assert has_skin_tone_protect_goal("no green cast and keep skin tones natural") is True
    assert has_skin_tone_protect_goal("remove the warm cast without shifting skin tones") is True
    assert has_skin_tone_protect_goal("不要偏色并保留自然肤色") is True
    assert has_skin_tone_protect_goal("保留自然肤色，不要染偏肤色") is True
    assert has_neutral_balance_protect_goal("Keep neutral grays accurate without green tint") is True
    assert has_neutral_balance_protect_goal("I don't want a green cast") is True
    assert has_neutral_balance_protect_goal("remove any green color cast") is True
    assert has_neutral_balance_protect_goal("Neutralize the warm sunset cast") is True
    assert has_creative_color_grade_goal("Neutralize the warm sunset cast") is False
    assert has_creative_color_grade_goal("Correct the cool twilight cast") is False
    assert has_creative_color_grade_goal("warm highlights look too strong") is False
    assert has_creative_color_grade_goal("teal and orange too strong") is False
    assert has_neutral_balance_protect_goal("保持中性灰纯净，消除偏色") is True

    # Orthogonal coexistence: creative grade + skin protection
    assert has_creative_color_grade_goal("Cool split-tone shadows while keeping natural skin tones") is True
    assert has_skin_tone_protect_goal("Cool split-tone shadows while keeping natural skin tones") is True

    # Built-in presets (both Warm Film / Cool Twilight under creative goals) & _FULL_RETOUCH_PASS2 (blue-hour + skin)
    from photocoach.lens import LensCorrections
    from photocoach.presets import apply_preset_values

    ramp = np.linspace(0.015, 0.70, 120, dtype=np.float32)[None, :, None]
    lin_ramp = np.repeat(np.repeat(ramp, 40, axis=0), 3, axis=2)
    geom_r = RenderGeometry.full((120, 40), Composition(), (120, 40))
    base_ev = EditValues(base_rendering="natural_v1")
    b_ramp = quantize_srgb(render_edit(lin_ramp, base_ev, geometry=geom_r, source_linear=lin_ramp))
    for preset in builtin_presets():
        p_vals = preset.values if hasattr(preset, "values") else EditValues.from_dict(preset["values"])
        p_out = quantize_srgb(render_edit(lin_ramp, p_vals, geometry=geom_r, source_linear=lin_ramp))
        cb_p = measure_color_balance_shift(p_out, color_grading=p_vals.color_grading, raw_options=p_vals.raw_options)
        assert "wb_grading_conflict" not in cb_p["issues"], preset.id
        full_p_vals = replace(apply_preset_values(base_ev, preset), lens_corrections=LensCorrections())
        full_p_out = quantize_srgb(render_edit(lin_ramp, full_p_vals, geometry=geom_r, source_linear=lin_ramp))
        cb_cmp = measure_color_balance_shift(
            full_p_out,
            before_pixels=b_ramp,
            color_grading=full_p_vals.color_grading,
            before_color_grading=base_ev.color_grading,
            raw_options=full_p_vals.raw_options,
            before_raw_options=base_ev.raw_options,
            goal=preset.name,
        )
        assert cb_cmp["issues"] == [], (preset.id, cb_cmp["issues"])

    p2_act = resolve_actions(list(_FULL_RETOUCH_PASS2), base_ev)[0]
    p2_ev = replace(base_ev, **dict(p2_act.changes))
    p2_out = quantize_srgb(render_edit(lin_ramp, p2_ev, geometry=geom_r, source_linear=lin_ramp))
    cb_p2 = measure_color_balance_shift(
        p2_out, before_pixels=b_ramp, color_grading=p2_ev.color_grading, before_color_grading=base_ev.color_grading,
    )
    assert cb_p2["issues"] == [] and cb_p2["color_balance_kind"] == "split_tone_clean"

    geom_sc = RenderGeometry.full((48, 48), Composition(), (48, 48))
    for scene_rgb in ((0.38, 0.20, 0.13), (0.04, 0.055, 0.095)):
        lin_sc = np.full((48, 48, 3), scene_rgb, dtype=np.float32)
        b_sc = quantize_srgb(render_edit(lin_sc, base_ev, geometry=geom_sc, source_linear=lin_sc))
        a_sc = quantize_srgb(render_edit(lin_sc, p2_ev, geometry=geom_sc, source_linear=lin_sc))
        cb_sc = measure_color_balance_shift(
            a_sc,
            before_pixels=b_sc,
            color_grading=p2_ev.color_grading,
            before_color_grading=base_ev.color_grading,
            goal="Improve overall photo",
        )
        assert cb_sc["issues"] == [], (scene_rgb, cb_sc["issues"])

    # Pure yellow midtone (hue=60) + magenta custom WB does NOT trigger green/magenta tint_conflict
    cb_ym = measure_color_balance_shift(
        b_ramp,
        before_pixels=b_ramp,
        color_grading=ColorGrading(midtones=ColorWheel(60.0, 0.45, 0.0)),
        raw_options=RawOptions(wb_mode="custom", wb_gains=(1.22, 1.0, 1.22)),
    )
    assert cb_ym["wb_grading_interaction"]["interaction_kind"] != "conflict"

    # Intentional creative cool grade on a slightly warm scene must NOT fire cast_overshoot when WB untouched
    warm_before = np.full((40, 40, 3), (132, 122, 108), dtype=np.uint8)
    cool_after = np.full((40, 40, 3), (112, 122, 138), dtype=np.uint8)
    cb_int_cool = measure_color_balance_shift(
        cool_after,
        before_pixels=warm_before,
        color_grading=ColorGrading(shadows=ColorWheel(212.0, 0.25, 0.0), midtones=ColorWheel(212.0, 0.20, 0.0)),
        goal="Cool Twilight mood",
    )
    assert cb_int_cool["cast_overshoot"] is False and cb_int_cool["issues"] == []

    # Pure luminance lift must NOT fabricate a midtone cast or neutral gray shift
    bright_ramp = quantize_srgb(render_edit(lin_ramp, EditValues(base_rendering="natural_v1", exposure_ev=0.8), geometry=geom_r, source_linear=lin_ramp))
    cb_exp = measure_color_balance_shift(bright_ramp, before_pixels=b_ramp)
    assert cb_exp["issues"] == [] and cb_exp["color_balance_kind"] == "neutral"

    # TrialScore backward positional compatibility (11-arg, 12-arg, 13-arg) & Report lines
    ts11 = TrialScore(90.0, 82.0, 0.0, 0.0, 8.0, 1, 1, 0, 0, False, "ok")
    ts12 = TrialScore(90.0, 82.0, 0.0, 0.0, 8.0, 1, 1, 0, 0, False, "ok", 2.0)
    assert ts11.color_balance_penalty == 0.0 and ts12.curve_penalty == 2.0 and ts12.color_balance_penalty == 0.0
    wf = parse_plan(workflow(checks=[dict(region="center", metric="visual", direction="visual",
                                         expectation="Verify color balance.")]))
    rep_clean = AgentReport(status="review", can_apply=True, checks=(CheckResult(wf.checks[0], None, None, "visual"),), score=ts11)
    assert "color -" not in "\n".join(rep_clean.lines(zh=False)) and "色彩扣分" not in "\n".join(rep_clean.lines(zh=True))

    # 1) WB + Color Grading conflict + neutral shift detection & scoring
    st_n = StateStore()
    st_n.activate(Path("neutral_studio.ARW"), "neutral-studio-hash", base_rendering="natural_v1")
    st_n.set_parameter("goal", "Keep neutral grays accurate")
    lin_gray = np.full((80, 120, 3), 0.18, dtype=np.float32)
    before_gray = quantize_srgb(render_edit(lin_gray, st_n.current.values))
    req_n = build_request(st_n.current, st_n.current, st_n.events, before_gray, before_gray, source_size=(120, 80))

    def _render_wb(ev: EditValues) -> np.ndarray:
        src = lin_gray
        if ev.raw_options.wb_mode == "custom":
            r_g, g_g, b_g = ev.raw_options.wb_gains
            src = (lin_gray * np.array([r_g / g_g, 1.0, b_g / g_g], dtype=np.float32)).astype(np.float32)
        return quantize_srgb(render_edit(src, ev))

    acts_conflict = resolve_actions([
        {"operation": "set_wb", "mode": "custom", "gains": [1.32, 1.0, 0.72]},
        {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 215.0},
        {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.45},
    ], st_n.current.values)
    rep_cf, md_cf = evaluate_trial_candidate(req_n, wf, acts_conflict, _render_wb)
    assert md_cf["color_balance_grounding"]["guard_triggered"] is True
    assert "wb_grading_conflict" in md_cf["color_balance_grounding"]["triggered_issues"]
    assert rep_cf.score is not None and rep_cf.score.color_balance_penalty >= 14.0
    assert "color -" in "\n".join(rep_cf.lines(zh=False)) and "色彩扣分" in "\n".join(rep_cf.lines(zh=True))
    refl_cf = build_reflexion_prompt_summary(rep_cf, md_cf)
    assert refl_cf["needs_repair"] is True and "Color balance repair:" in refl_cf["instruction"]

    # 2) Portrait skin-tone ROI shift vs clean shadow split-tone
    lin_skin = np.full((120, 160, 3), (0.12, 0.14, 0.16), dtype=np.float32)
    lin_skin[36:84, 52:108] = (0.38, 0.20, 0.13)
    st_s = StateStore()
    st_s.activate(Path("skin_roi.ARW"), "skin-roi-hash", base_rendering="natural_v1")
    st_s.set_parameter("goal", "Preserve natural portrait skin tones")
    before_skin = quantize_srgb(render_edit(lin_skin, st_s.current.values))
    roi_skin = validate_coach_roi([0.32, 0.30, 0.68, 0.70])
    req_skin = build_request(st_s.current, st_s.current, st_s.events, before_skin, before_skin, roi=roi_skin, source_size=(160, 120))
    acts_bleed = resolve_actions([
        {"operation": "set", "parameter": "color_grading.midtones.hue", "value": 150.0},
        {"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.40},
    ], st_s.current.values)
    rep_bl, md_bl = evaluate_trial_candidate(req_skin, wf, acts_bleed, lambda ev: quantize_srgb(render_edit(lin_skin, ev)))
    assert md_bl["color_balance_grounding"]["guard_triggered"] is True
    assert "skin_tone_shift" in md_bl["color_balance_grounding"]["triggered_issues"]
    assert md_bl["roi_color_balance"]["skin_tone_available"] is True
    assert rep_bl.score is not None and rep_bl.score.color_balance_penalty >= 11.0

    acts_clean_split = resolve_actions([
        {"operation": "set", "parameter": "color_grading.shadows.hue", "value": 215.0},
        {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.22},
        {"operation": "set", "parameter": "color_grading.blend", "value": 0.30},
    ], st_s.current.values)
    rep_cs, md_cs = evaluate_trial_candidate(req_skin, wf, acts_clean_split, lambda ev: quantize_srgb(render_edit(lin_skin, ev)))
    assert rep_cs.can_apply is True and not md_cs["warnings"]
    assert md_cs["color_balance_grounding"]["guard_triggered"] is False
    assert rep_cs.score is not None and rep_cs.score.color_balance_penalty == 0.0

    # 3) Monotonic penalty & legacy warning fallback in score_trial_candidate
    rep_leg = AgentReport(status="review", can_apply=True, checks=(CheckResult(wf.checks[0], None, None, "visual"),))
    s_mild = score_trial_candidate(rep_leg, {"color_balance_grounding": {"guard_triggered": True, "triggered_issues": ["neutral_gray_shift"], "neutral_shift_ab": 5.0}}, plan=wf)
    s_heavy = score_trial_candidate(rep_leg, {"color_balance_grounding": {"guard_triggered": True, "triggered_issues": ["neutral_gray_shift"], "neutral_shift_ab": 11.5}}, plan=wf)
    assert s_heavy.color_balance_penalty > s_mild.color_balance_penalty
    s_leg_w = score_trial_candidate(rep_leg, {"warnings": ["Neutral gray shifted strongly."]}, plan=wf)
    assert s_leg_w.color_balance_penalty >= 10.0

    ev_ctx = evidence_context(req_skin, include_before=True)
    assert ev_ctx["color_balance"]["color_balance_kind"] in COLOR_BALANCE_KINDS
    assert ev_ctx["roi_color_balance"]["skin_tone"]["available"] is True
    assert "before_color_balance" in ev_ctx


def test_skin_protection_chroma_controls_whole_and_roi():
    import math
    from photocoach.coach import validate_coach_roi
    from photocoach.coach_agent import build_reflexion_prompt_summary, evaluate_trial_candidate

    wf = parse_plan(workflow(checks=[dict(region="center", metric="visual", direction="visual",
                                         expectation="Verify skin tones stay natural.")]))

    def _run_case(side: int, param: str, value: float, *, protect: bool):
        h, w = 120, 160
        y0, x0 = (h - side) // 2, (w - side) // 2
        lin = np.full((h, w, 3), 0.18, dtype=np.float32)
        lin[y0:y0 + side, x0:x0 + side] = (0.38, 0.20, 0.13)
        st = StateStore()
        st.activate(Path("skin_chroma.ARW"), "skin-chroma-hash", base_rendering="natural_v1")
        if protect:
            st.set_parameter("goal", "Keep skin tones natural")
        assert st.current.values.color_grading.is_identity
        assert st.current.values.raw_options.wb_mode != "custom"
        before = quantize_srgb(render_edit(lin, st.current.values))
        roi = validate_coach_roi([x0 / w, y0 / h, (x0 + side) / w, (y0 + side) / h])
        assert roi is not None
        req = build_request(st.current, st.current, st.events, before, before, roi=roi, source_size=(w, h))
        acts = resolve_actions([{"operation": "set", "parameter": param, "value": value}], st.current.values)
        rep, md = evaluate_trial_candidate(req, wf, acts, lambda ev: quantize_srgb(render_edit(lin, ev)))
        return rep, md, build_reflexion_prompt_summary(rep, md)

    strong_cases = [
        ("saturation", 1.5, 15.92),
        ("vibrance", 0.9, 11.00),
        ("color_mixer.orange.saturation", 60.0, 13.33),
    ]
    for side, expected_issue in ((48, "skin_tone_shift"), (8, "roi_skin_tone_shift")):
        for param, value, expected_shift in strong_cases:
            rep, md, refl = _run_case(side, param, value, protect=True)
            assert rep.can_apply is True
            cb_g = md.get("color_balance_grounding")
            assert isinstance(cb_g, dict) and cb_g["guard_triggered"] is True
            assert cb_g["color_balance_changed"] is False
            assert cb_g["triggered_issues"] == [expected_issue]
            measured_shift = (
                cb_g["skin_shift_ab"] if side == 48 else md["roi_color_balance"]["skin_shift_ab"]
            )
            assert math.isclose(measured_shift, expected_shift, abs_tol=0.05)
            assert rep.score is not None and rep.score.color_balance_penalty >= 11.0
            assert refl["needs_repair"] is True
            skin_notices = [(en, zh) for en, zh in rep.notices if "skin" in en.lower() and "肤色" in zh]
            assert skin_notices
            for en, zh in skin_notices:
                low = en.lower()
                assert "grading" not in low and "white balance" not in low and " wb" not in low
                assert "分级" not in zh and "白平衡" not in zh

        # Mild chroma change stays clean even with explicit skin protection
        rep_m, md_m, refl_m = _run_case(side, "saturation", 1.03, protect=True)
        assert rep_m.can_apply is True and not md_m["warnings"]
        assert rep_m.score is not None and rep_m.score.color_balance_penalty == 0.0
        assert refl_m["needs_repair"] is False
        cb_m = md_m.get("color_balance_grounding")
        assert not (isinstance(cb_m, dict) and cb_m.get("guard_triggered"))

    # Without explicit skin protection request, plain saturation stays clean
    rep_np, md_np, refl_np = _run_case(48, "saturation", 1.5, protect=False)
    assert rep_np.can_apply is True and not md_np["warnings"]
    assert rep_np.score is not None and rep_np.score.color_balance_penalty == 0.0
    assert refl_np["needs_repair"] is False
    cb_np = md_np.get("color_balance_grounding")
    assert isinstance(cb_np, dict) and cb_np["guard_triggered"] is False
    assert cb_np["triggered_issues"] == []


def test_local_mask_stack_grounding_and_replay():
    import dataclasses
    from photocoach.coach import validate_coach_roi
    from photocoach.coach_actions import build_overhead_spotlight_actions
    from photocoach.coach_agent import (
        BACKDROP_BLEED_KINDS,
        MASK_STACK_ISSUE_KINDS,
        MASK_STACK_KINDS,
        AgentReport,
        CheckResult,
        TrialScore,
        build_reflexion_prompt_summary,
        evaluate_trial_candidate,
        measure_local_mask_stack,
        score_trial_candidate,
    )
    from photocoach.gradients import BrushMask, BrushStroke, LinearGradient, RadialGradient, RenderGeometry
    from photocoach.agent_eval import _ISOLATED_SILHOUETTE_MASK

    def _render_spatial(lin: np.ndarray, ev: EditValues) -> np.ndarray:
        h, w = lin.shape[:2]
        geom = RenderGeometry.full((w, h), ev.composition, (w, h), ev.lens_corrections.distortion)
        return quantize_srgb(render_edit(lin, ev, geometry=geom))

    assert len(dataclasses.fields(TrialScore)) == 13
    assert "isolated_stack" in MASK_STACK_KINDS
    assert BACKDROP_BLEED_KINDS == ("none", "bright_backdrop", "low_luma_backdrop", "both")
    assert set(MASK_STACK_ISSUE_KINDS) == {
        "stack_overfill",
        "backdrop_halo_bleed",
        "isolation_guard_dropped",
        "feather_too_hard",
    }

    wf = parse_plan(workflow())

    # 0) Uniform / zero-mask scene yields "none"
    px_uniform = np.full((120, 160, 3), 120, dtype=np.uint8)
    empty_ms = measure_local_mask_stack(px_uniform, (), roi=(0.25, 0.25, 0.75, 0.75))
    assert empty_ms["mask_stack_kind"] == "none"
    assert empty_ms["active_mask_count"] == 0
    assert empty_ms["issues"] == []
    assert empty_ms["roi_stack"]["active_mask_count_in_roi"] == 0

    # 1) Stack overfill: positive 2-mask overlap, negative 2-mask overlap, and single mask + global EV
    st = StateStore()
    st.activate(Path("stack_test.ARW"), "stack-hash", base_rendering="natural_v1")
    lin_mid = np.full((120, 160, 3), 0.16, dtype=np.float32)
    before_mid = _render_spatial(lin_mid, st.current.values)
    roi_mid = validate_coach_roi([0.25, 0.20, 0.75, 0.80])
    req_mid = build_request(st.current, st.current, st.events, before_mid, before_mid, roi=roi_mid, source_size=(160, 120))

    acts_over = resolve_actions([
        {"operation": "create_mask", "kind": "radial", "name": "Key A", "start": [0.22, 0.18], "end": [0.78, 0.82],
         "exposure_ev": 1.0, "warmth": 0.0, "highlights": 0.0, "shadows": 0.45,
         "inverted": False, "angle": 0.0, "feather": 0.78,
         "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
        {"operation": "create_mask", "kind": "radial", "name": "Key B", "start": [0.26, 0.22], "end": [0.74, 0.78],
         "exposure_ev": 0.90, "warmth": 0.0, "highlights": 0.0, "shadows": 0.40,
         "inverted": False, "angle": 0.0, "feather": 0.78,
         "luma_min": 0.0, "luma_max": 1.0, "luma_feather": 0.15, "edge_aware": False},
    ], st.current.values)
    rep_over, md_over = evaluate_trial_candidate(req_mid, wf, acts_over, lambda ev: _render_spatial(lin_mid, ev))
    ms_over = md_over["mask_stack_grounding"]
    assert ms_over["guard_triggered"] is True
    assert "stack_overfill" in ms_over["triggered_issues"]
    assert ms_over["overfill_direction"] == "over_bright"
    assert md_over["roi_mask_stack"]["active_mask_count_in_roi"] == 2
    assert rep_over.score is not None and 12.0 <= rep_over.score.halo_penalty <= 25.0
    refl_over = build_reflexion_prompt_summary(rep_over, md_over)
    assert refl_over["needs_repair"] is True and "Mask stack repair:" in refl_over["instruction"]

    # Negative overfill (over_dark)
    m_neg1 = RadialGradient(id="n1", name="Neg A", start=(0.20, 0.18), end=(0.80, 0.82), exposure_ev=-1.05, feather=0.8)
    m_neg2 = RadialGradient(id="n2", name="Neg B", start=(0.24, 0.22), end=(0.76, 0.78), exposure_ev=-0.95, feather=0.8)
    after_neg = _render_spatial(lin_mid, dataclasses.replace(st.current.values, local_gradients=(m_neg1, m_neg2)))
    ms_neg = measure_local_mask_stack(after_neg, (m_neg1, m_neg2), before_pixels=before_mid, roi=roi_mid)
    assert "stack_overfill" in ms_neg["issues"] and ms_neg["overfill_direction"] == "over_dark"

    # Global EV + overlapping positive masks overfill
    m_g1 = RadialGradient(id="g1", name="Key G1", start=(0.22, 0.18), end=(0.78, 0.82), exposure_ev=0.55, feather=0.8)
    m_g2 = RadialGradient(id="g2", name="Key G2", start=(0.24, 0.20), end=(0.76, 0.80), exposure_ev=0.55, feather=0.8)
    ev_g = dataclasses.replace(st.current.values, exposure_ev=0.85, local_gradients=(m_g1, m_g2))
    after_g = _render_spatial(lin_mid, ev_g)
    ms_g_clean = measure_local_mask_stack(after_g, (m_g1, m_g2), before_pixels=before_mid, global_exposure_ev=0.0)
    assert "stack_overfill" not in ms_g_clean["issues"]
    ms_g = measure_local_mask_stack(after_g, (m_g1, m_g2), before_pixels=before_mid, global_exposure_ev=0.85)
    assert "stack_overfill" in ms_g["issues"] and ms_g["peak_combined_ev"] >= 1.90

    # 2) Bright sky & dark backdrop halo bleed (LinearGradient sky + RadialGradient dark studio + 2-mask combined bleed)
    lin_sky = np.full((120, 160, 3), (0.16, 0.22, 0.34), dtype=np.float32)
    lin_sky[60:, :] = (0.04, 0.045, 0.05)
    before_sky = _render_spatial(lin_sky, st.current.values)
    g_sky = LinearGradient(id="sky", name="Low Fill", start=(0.50, 0.90), end=(0.50, 0.05), exposure_ev=1.10, warmth=0.25, shadows=0.45)
    after_sky = _render_spatial(lin_sky, dataclasses.replace(st.current.values, local_gradients=(g_sky,)))
    ms_sky = measure_local_mask_stack(after_sky, (g_sky,), before_pixels=before_sky)
    assert "backdrop_halo_bleed" in ms_sky["issues"] and ms_sky["backdrop_bleed_kind"] == "bright_backdrop"

    lin_dark = np.full((140, 210, 3), (0.018, 0.020, 0.024), dtype=np.float32)
    lin_dark[42:98, 76:134] = (0.17, 0.145, 0.125)
    st_d = StateStore()
    st_d.activate(Path("dark_studio.ARW"), "dark-studio-hash", base_rendering="natural_v1")
    before_dark = _render_spatial(lin_dark, st_d.current.values)
    g_dark_a = RadialGradient(id="da", name="Unisolated A", start=(0.16, 0.10), end=(0.84, 0.90), exposure_ev=0.70, shadows=0.35, feather=0.72)
    g_dark_b = RadialGradient(id="db", name="Unisolated B", start=(0.20, 0.14), end=(0.80, 0.86), exposure_ev=0.45, shadows=0.25, feather=0.75)
    after_dark2 = _render_spatial(lin_dark, dataclasses.replace(st_d.current.values, local_gradients=(g_dark_a, g_dark_b)))
    ms_dark2 = measure_local_mask_stack(after_dark2, (g_dark_a, g_dark_b), before_pixels=before_dark)
    assert "backdrop_halo_bleed" in ms_dark2["issues"] and ms_dark2["backdrop_bleed_kind"] == "low_luma_backdrop"

    # 3) Isolation guard dropped (baseline edge_aware + luma_min/luma_max stripped by candidate)
    base_iso = RadialGradient(
        id="iso1", name="Subject Iso", start=(0.24, 0.18), end=(0.76, 0.82),
        exposure_ev=0.45, feather=0.80, luma_min=0.30, luma_max=0.92, luma_feather=0.08, edge_aware=True,
    )
    cand_drop = RadialGradient(
        id="iso1", name="Subject Iso", start=(0.24, 0.18), end=(0.76, 0.82),
        exposure_ev=0.45, feather=0.80, luma_min=0.0, luma_max=1.0, luma_feather=0.15, edge_aware=False,
    )
    ms_drop = measure_local_mask_stack(before_dark, (cand_drop,), before_pixels=before_dark, baseline_masks=(base_iso,))
    assert ms_drop["mask_stack_kind"] == "isolation_guard_dropped"
    assert ms_drop["dropped_isolation_count"] == 1

    # 4) Feather too hard: radial feather < 0.45, BrushMask stroke feather < 0.20, tight luma_feather < 0.04
    g_hard_r = RadialGradient(id="hr", name="Hard R", start=(0.30, 0.25), end=(0.70, 0.75), exposure_ev=0.55, feather=0.20)
    g_hard_b = BrushMask(
        id="hb", name="Hard B", exposure_ev=0.60, edge_aware=False,
        strokes=(BrushStroke(points=((0.35, 0.40), (0.65, 0.60)), radius=0.08, feather=0.10),),
    )
    g_hard_lf = RadialGradient(
        id="hlf", name="Hard LF", start=(0.30, 0.25), end=(0.70, 0.75),
        exposure_ev=0.70, feather=0.75, luma_min=0.32, luma_max=1.0, luma_feather=0.01, edge_aware=False,
    )
    assert "feather_too_hard" in measure_local_mask_stack(before_mid, (g_hard_r,), before_pixels=before_mid)["issues"]
    assert "feather_too_hard" in measure_local_mask_stack(before_mid, (g_hard_b,), before_pixels=before_mid)["issues"]
    assert "feather_too_hard" in measure_local_mask_stack(before_mid, (g_hard_lf,), before_pixels=before_mid)["issues"]

    # 5) Zero false positives on clean isolated rigs (overhead spotlight + _ISOLATED_SILHOUETTE_MASK)
    spot_acts = resolve_actions(build_overhead_spotlight_actions((0.32, 0.22, 0.68, 0.78)), st_d.current.values)
    req_d = build_request(st_d.current, st_d.current, st_d.events, before_dark, before_dark, roi=(0.30, 0.22, 0.70, 0.78), source_size=(210, 140))
    rep_spot, md_spot = evaluate_trial_candidate(req_d, wf, spot_acts, lambda ev: _render_spatial(lin_dark, ev))
    assert md_spot["mask_stack_grounding"]["guard_triggered"] is False
    assert rep_spot.score is not None and rep_spot.score.halo_penalty == 0.0

    iso_mask_acts = resolve_actions([dict(_ISOLATED_SILHOUETTE_MASK)], st_d.current.values)
    rep_iso, md_iso = evaluate_trial_candidate(req_d, wf, iso_mask_acts, lambda ev: _render_spatial(lin_dark, ev))
    assert md_iso["mask_stack_grounding"]["guard_triggered"] is False

    # 5b) Adversarial hardening: isolated mask + heavy global EV/shadows must not false-fire backdrop_halo_bleed,
    # edge_aware=True radial with feather=0.35 must not fire feather_too_hard, and non-finite args must sanitize/validate.
    import math
    ev_global_iso = dataclasses.replace(
        st_d.current.values, exposure_ev=0.80, shadows=0.60,
        local_gradients=(RadialGradient(
            id="giso", name="Isolated Key", start=(0.16, 0.10), end=(0.84, 0.90),
            exposure_ev=0.35, feather=0.75, luma_min=0.30, luma_max=1.0, luma_feather=0.05, edge_aware=True,
        ),),
    )
    after_giso = _render_spatial(lin_dark, ev_global_iso)
    ms_giso = measure_local_mask_stack(
        after_giso, ev_global_iso.local_gradients, before_pixels=before_dark, global_exposure_ev=0.80,
    )
    assert "backdrop_halo_bleed" not in ms_giso["issues"]
    g_edge_radial = RadialGradient(
        id="er", name="Edge Radial", start=(0.30, 0.25), end=(0.70, 0.75),
        exposure_ev=0.35, feather=0.35, edge_aware=True,
    )
    assert "feather_too_hard" not in measure_local_mask_stack(before_mid, (g_edge_radial,), before_pixels=before_mid)["issues"]
    ms_inf = measure_local_mask_stack(
        before_dark, (base_iso,), before_pixels=before_dark,
        global_exposure_ev=float("inf"), distortion=float("nan"),
    )
    assert math.isfinite(ms_inf["peak_combined_ev"])
    with pytest.raises(ValueError):
        measure_local_mask_stack(before_dark, (base_iso,), roi=(float("nan"), 0.0, 1.0, 1.0))

    # 6) Penalty cap <= 25.0 & evidence_context keys
    rep_cap = AgentReport(status="review", can_apply=True, checks=(CheckResult(wf.checks[0], None, None, "visual"),))
    s_cap = score_trial_candidate(
        rep_cap,
        {"mask_stack_grounding": {
            "guard_triggered": True,
            "triggered_issues": ["backdrop_halo_bleed", "stack_overfill", "isolation_guard_dropped", "feather_too_hard"],
            "peak_overlap_positive_ev": 2.4,
            "peak_overlap_effective_ev": 2.6,
            "peak_combined_ev": 2.8,
        }},
        plan=wf,
    )
    assert s_cap.halo_penalty == 25.0
    base_d = st_d.current
    st_d.set_parameter("local_gradients", (base_iso,))
    ev_d = evidence_context(build_request(
        st_d.current, base_d, st_d.events, before_dark, before_dark,
        roi=(0.30, 0.22, 0.70, 0.78), source_size=(210, 140),
    ), include_before=True)
    assert ev_d["mask_stack"]["mask_stack_kind"] == "isolated_stack"
    assert ev_d["roi_mask_stack"]["active_mask_count_in_roi"] == 1


def test_coach_agent_module_split_reexports_dag_purity_and_line_cap():
    import ast
    from pathlib import Path

    from photocoach import coach_agent, coach_grounding, coach_mask_grounding, coach_scoring

    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "photocoach"
    split_files = (
        "coach_grounding.py",
        "coach_mask_grounding.py",
        "coach_scoring.py",
        "coach_agent.py",
    )
    for fname in split_files:
        text = (pkg_dir / fname).read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 2000, f"{fname} exceeds 2,000-line soft cap"
        assert "noqa" not in text.lower(), f"{fname} must not contain noqa comments"

    # Re-export object identity parity for every public symbol defined in each submodule.
    seen_submodule_defs: dict[str, str] = {}
    for mod in (coach_grounding, coach_mask_grounding, coach_scoring):
        mod_short = mod.__name__.rsplit(".", 1)[-1]
        tree = ast.parse((pkg_dir / f"{mod_short}.py").read_text(encoding="utf-8"))
        for node in tree.body:
            names: list[str] = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            for name in names:
                assert name not in seen_submodule_defs, (
                    f"duplicate definition {name} in {seen_submodule_defs[name]} and {mod_short}"
                )
                seen_submodule_defs[name] = mod_short
                if not name.startswith("_"):
                    assert hasattr(coach_agent, name), f"coach_agent missing re-export {name}"
                    assert getattr(coach_agent, name) is getattr(mod, name), f"identity mismatch for {name}"

    compat_priv_owners = {
        "_CLIP_KIND_THRESHOLD": coach_grounding,
        "_NEAR_BLACK_CRUSH_THRESHOLD": coach_grounding,
        "_pixels": coach_grounding,
        "_region": coach_grounding,
        "_roi_pixel_bounds": coach_grounding,
        "_finite_float": coach_grounding,
        "_is_benign_exposure_skin_shift": coach_grounding,
        "_detect_mask_backdrop_bleed": coach_mask_grounding,
        "_detect_radial_halo_bleed": coach_mask_grounding,
        "_BACKTRACK_SCORE_MARGIN": coach_scoring,
        "_HARD_BLOCK_REASONS": coach_scoring,
        "_aligned": coach_scoring,
    }
    for compat_priv, owner_mod in compat_priv_owners.items():
        assert hasattr(coach_agent, compat_priv), f"coach_agent missing compatibility symbol {compat_priv}"
        assert getattr(coach_agent, compat_priv) is getattr(owner_mod, compat_priv), (
            f"identity mismatch for {compat_priv}"
        )

    # Strict acyclic import DAG and headless purity (0 PySide6/histogram imports).
    forbidden_by_file = {
        "coach_grounding.py": {
            "PySide6", "histogram", "gradients", "composition",
            "coach_mask_grounding", "coach_scoring", "coach_agent", "agent_runtime", "telemetry",
        },
        "coach_mask_grounding.py": {
            "PySide6", "histogram", "coach_scoring", "coach_agent", "agent_runtime", "telemetry",
        },
        "coach_scoring.py": {
            "PySide6", "histogram", "gradients", "composition", "color_grading", "imaging",
            "coach_agent", "agent_runtime", "telemetry",
        },
        "coach_agent.py": {
            "PySide6", "histogram", "agent_runtime", "telemetry",
        },
    }
    for fname, forbidden in forbidden_by_file.items():
        tree = ast.parse((pkg_dir / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                parts = set((node.module or "").split("."))
                names = {alias.name for alias in node.names}
                assert not (parts & forbidden), f"{fname} illegally imports from {node.module}"
                assert not (names & forbidden), f"{fname} illegally imports {sorted(names & forbidden)} from {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden), f"{fname} illegally imports {alias.name}"


def test_candidate_rank_key_edit_distance_and_diversity_ledger():
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import (
        NEAR_DUPLICATE_DISTANCE,
        AgentPlan,
        AgentReport,
        CheckResult,
        TrialCandidate,
        TrialLedger,
        TrialScore,
        VerificationCheck,
        build_reflexion_prompt_summary,
        candidate_edit_distance,
        candidate_rank_key,
        compare_trial_candidates,
        rank_diverse_candidates,
    )
    from photocoach.state import EditValues

    base = EditValues(base_rendering="natural_v1")
    plan = AgentPlan("recommend", "Balance exposure", (), (), "Review pixels")
    obs_check = CheckResult(VerificationCheck("center", "mean_luminance", "increase", "Brighter"), 0.1, 0.2, "observed")
    vis_check = CheckResult(VerificationCheck("whole", "visual", "visual", "Check"), None, None, "visual")

    def make_cand(idx, actions, *, total=84.0, warnings=0, penalties=(0.0, 0.0, 0.0, 0.0), can_apply=True, observed=True):
        rep = AgentReport("review" if can_apply else "blocked", can_apply, checks=(obs_check if observed else vis_check,))
        sc = TrialScore(
            total=total, checks_score=80.0,
            clipping_penalty=penalties[0], halo_penalty=penalties[1],
            goal_alignment=4.0, passed_checks=1, total_checks=1,
            warnings_count=warnings, failed_checks_count=0 if can_apply else 1,
            curve_penalty=penalties[2], color_balance_penalty=penalties[3],
        )
        return TrialCandidate(idx, actions, plan, rep, {}, sc, action_label=f"Pass {idx}", rendered=True)

    # 1) Multi-factor tie-breaking: fewer warnings -> lower penalties -> more observed checks -> newer index
    a_warn = make_cand(1, (), total=84.0, warnings=1, penalties=(0.0, 0.0, 0.0, 0.0))
    a_pen = make_cand(2, (), total=84.0, warnings=0, penalties=(2.0, 0.0, 0.0, 0.0))
    a_vis = make_cand(3, (), total=84.0, warnings=0, penalties=(0.0, 0.0, 0.0, 0.0), observed=False)
    a_clean = make_cand(4, (), total=84.0, warnings=0, penalties=(0.0, 0.0, 0.0, 0.0), observed=True)
    a_clean_newer = make_cand(5, (), total=84.0, warnings=0, penalties=(0.0, 0.0, 0.0, 0.0), observed=True)
    assert candidate_rank_key(a_clean_newer) > candidate_rank_key(a_clean)
    assert candidate_rank_key(a_clean) > candidate_rank_key(a_vis)
    assert candidate_rank_key(a_vis) > candidate_rank_key(a_pen)
    assert candidate_rank_key(a_pen) > candidate_rank_key(a_warn)
    # Empty actions return None edit distance (preserves legacy tests)
    assert candidate_edit_distance(a_clean, a_clean_newer) is None

    # 2) Edit distance across scalars and masks (ignoring random mask UUID/name)
    act_exp_30 = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.30}], base, (100, 100))
    act_exp_32 = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.32}], base, (100, 100))
    act_shadows = resolve_actions([{"operation": "set", "parameter": "shadows", "value": 0.35}], base, (100, 100))
    act_mask_a = resolve_actions([{"operation": "create_mask", "kind": "radial", "name": "A", "start": [0.2, 0.2], "end": [0.8, 0.8], "exposure_ev": 0.4, "highlights": 0.0, "shadows": 0.2, "warmth": 0.0, "inverted": False, "angle": 0.0, "feather": 0.6}], base, (100, 100))
    act_mask_b = resolve_actions([{"operation": "create_mask", "kind": "radial", "name": "B", "start": [0.2, 0.2], "end": [0.8, 0.8], "exposure_ev": 0.4, "highlights": 0.0, "shadows": 0.2, "warmth": 0.0, "inverted": False, "angle": 0.0, "feather": 0.6}], base, (100, 100))
    act_curve = resolve_actions([{"operation": "set_curve", "points": [[0.0, 0.0], [0.5, 0.62], [1.0, 1.0]]}], base, (100, 100))

    c_30 = make_cand(1, act_exp_30, total=90.0)
    c_32 = make_cand(2, act_exp_32, total=89.5)
    c_sh = make_cand(3, act_shadows, total=84.0)
    c_ma = make_cand(4, act_mask_a, total=86.0)
    c_mb = make_cand(5, act_mask_b, total=85.5)
    c_cv = make_cand(6, act_curve, total=83.0)

    assert candidate_edit_distance(c_ma, c_mb) == 0.0
    act_mask_rot = resolve_actions([{"operation": "create_mask", "kind": "radial", "name": "R", "start": [0.2, 0.2], "end": [0.8, 0.8], "exposure_ev": 0.4, "highlights": 0.0, "shadows": 0.2, "warmth": 0.0, "inverted": False, "angle": 60.0, "feather": 0.6}], base, (100, 100))
    act_lin_base = resolve_actions([{"operation": "create_mask", "kind": "linear", "name": "L1", "start": [0.1, 0.1], "end": [0.9, 0.9], "exposure_ev": 0.4, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0, "inverted": False, "angle": 0.0, "feather": 0.0, "luma_min": 0.2, "luma_max": 0.8, "luma_feather": 0.05, "edge_aware": False}], base, (100, 100))
    act_lin_feather = resolve_actions([{"operation": "create_mask", "kind": "linear", "name": "L2", "start": [0.1, 0.1], "end": [0.9, 0.9], "exposure_ev": 0.4, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0, "inverted": False, "angle": 0.0, "feather": 0.0, "luma_min": 0.2, "luma_max": 0.8, "luma_feather": 0.85, "edge_aware": False}], base, (100, 100))
    act_lin_edge = resolve_actions([{"operation": "create_mask", "kind": "linear", "name": "L3", "start": [0.1, 0.1], "end": [0.9, 0.9], "exposure_ev": 0.4, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0, "inverted": False, "angle": 0.0, "feather": 0.0, "luma_min": 0.2, "luma_max": 0.8, "luma_feather": 0.05, "edge_aware": True}], base, (100, 100))
    c_rot = make_cand(7, act_mask_rot, total=85.0)
    c_lb = make_cand(8, act_lin_base, total=85.0)
    c_lf = make_cand(9, act_lin_feather, total=84.5)
    c_le = make_cand(10, act_lin_edge, total=84.0)
    for pair in ((c_ma, c_rot), (c_lb, c_lf), (c_lb, c_le)):
        d_mask = candidate_edit_distance(*pair)
        assert d_mask is not None and d_mask > NEAR_DUPLICATE_DISTANCE
    d_nudge = candidate_edit_distance(c_30, c_32)
    assert d_nudge is not None and 0.0 < d_nudge < NEAR_DUPLICATE_DISTANCE
    d_distinct = candidate_edit_distance(c_30, c_sh)
    assert d_distinct is not None and d_distinct >= NEAR_DUPLICATE_DISTANCE
    assert candidate_edit_distance(c_30, c_cv) is not None and candidate_edit_distance(c_30, c_cv) >= NEAR_DUPLICATE_DISTANCE

    # 3) Diverse ranking promotes distinct alternatives ahead of near-duplicates
    ranked = rank_diverse_candidates((c_30, c_32, c_sh, c_ma, c_mb))
    assert [c.trial_index for c in ranked[:3]] == [1, 4, 3]
    assert {c.trial_index for c in ranked[3:]} == {2, 5}

    # 4) Near-duplicate eviction: fill ledger beyond capacity with tweaks of Trial 1 + distinct Trial 3
    ledger = TrialLedger()
    ledger.record(c_30)
    ledger.record(c_sh)  # distinct alternative at 84.0 (trial_index=3)
    for i in range(10, 17):
        ev = round(0.30 + 0.005 * (i - 9), 4)
        acts = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": ev}], base, (100, 100))
        ledger.record(make_cand(i, acts, total=89.5 - 0.1 * (i - 9)))
    kept = {c.trial_index for c in ledger.candidates}
    assert 1 in kept  # best preserved
    assert 16 in kept  # latest preserved
    assert c_sh.trial_index in kept  # distinct lower-scoring alt survived!
    assert len(ledger) == 8
    div = ledger.diversity_summary()
    assert div["total"] == 8 and div["distinct_valid"] >= 2 and div["best_trial_index"] == 1
    summaries = ledger.to_summary_list()
    assert all(isinstance(s["rank"], int) and 1 <= s["rank"] <= 8 for s in summaries)
    assert any("near_duplicate_of" in s for s in summaries)

    # 5) Reflexion keeps clean near-duplicate non-blocking (needs_repair=False) with helpful hint
    cmp_dup = compare_trial_candidates(c_32, c_30, c_30, earlier_candidates=(c_30,))
    assert cmp_dup["near_duplicate_of"] == 1
    assert cmp_dup["edit_distance_from_previous"] == d_nudge
    assert "Nearly identical to Trial #1" in cmp_dup["summary"]
    refl = build_reflexion_prompt_summary(c_32.report, {}, score=c_32.score, comparison=cmp_dup)
    assert refl["needs_repair"] is False
    assert refl["near_duplicate_of"] == 1
    assert "similar to Trial #1" in refl["instruction"]


def test_candidate_edit_distance_counts_detail_masking_only_when_sharpening_active():
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_scoring import (
        NEAR_DUPLICATE_DISTANCE, AgentPlan, AgentReport, TrialCandidate, TrialScore,
        candidate_edit_distance, find_near_duplicate,
    )
    from photocoach.state import EditValues

    base = EditValues(base_rendering="natural_v1")
    plan = AgentPlan("recommend", "Sharpen", (), (), "Review pixels")
    score = TrialScore(total=85.0, checks_score=80.0, clipping_penalty=0.0, halo_penalty=0.0, goal_alignment=4.0,
                       passed_checks=1, total_checks=1, warnings_count=0, failed_checks_count=0,
                       curve_penalty=0.0, color_balance_penalty=0.0)

    def det(idx, sharpening, masking, nr=None):
        items = [{"operation": "set", "parameter": "detail.sharpening", "value": sharpening},
                 {"operation": "set", "parameter": "detail.masking", "value": masking}]
        if nr is not None:
            items.append({"operation": "set", "parameter": "detail.luminance_nr", "value": nr})
        return TrialCandidate(idx, resolve_actions(items, base, (100, 100)), plan,
                              AgentReport("review", True), {}, score)

    # Masking changes the sharpened pixels, so masking-only differences are distinct candidates.
    a, b = det(1, 40, 0), det(2, 40, 80)
    assert candidate_edit_distance(a, b) == pytest.approx(0.8)
    assert candidate_edit_distance(det(1, 40, 10), det(2, 40, 100)) == pytest.approx(0.9)
    assert find_near_duplicate(b, [a]) == (None, pytest.approx(0.8))

    # Negative controls.
    assert candidate_edit_distance(det(1, 40, 20), det(2, 40, 20)) == 0.0
    assert candidate_edit_distance(det(1, 40, 20), det(2, 60, 20)) == pytest.approx(0.2)
    assert candidate_edit_distance(det(1, 40, 20, nr=0), det(2, 40, 20, nr=50)) == pytest.approx(0.5)
    assert 0.0 < candidate_edit_distance(det(1, 40, 20), det(2, 41, 20)) < NEAR_DUPLICATE_DISTANCE
    # Without sharpening, masking is a render no-op and must stay invisible to the distance.
    assert candidate_edit_distance(det(1, 0, 0, nr=30), det(2, 0, 90, nr=30)) == 0.0


@pytest.mark.parametrize("zone", ("shadows", "midtones", "highlights"))
def test_candidate_edit_distance_ignores_zero_sat_color_wheel_hue(zone):
    import math
    from photocoach.coach_actions import detect_action_conflicts
    from photocoach.coach_scoring import (
        NEAR_DUPLICATE_DISTANCE, AgentPlan, AgentReport, TrialCandidate, TrialLedger, TrialScore,
        candidate_edit_distance, find_near_duplicate, rank_diverse_candidates,
    )
    from photocoach.color_grading import ColorGrading, ColorWheel

    base = EditValues(color_grading=ColorGrading().with_wheel(zone, ColorWheel(30.0, 0.20, 0.0)))
    plan = AgentPlan("recommend", "Grade", (), (), "Review pixels")

    def wheel_items(**fields):
        return [{"operation": "set", "parameter": f"color_grading.{zone}.{k}", "value": v} for k, v in fields.items()]

    def cand(idx, raw_items, *, baseline=base, total=85.0):
        acts = resolve_actions(raw_items, baseline, (16, 4))
        vals = replace(baseline, **dict(acts[0].changes))
        assert not detect_action_conflicts(raw_items, baseline, vals)
        sc = TrialScore(total, 80.0, 0.0, 0.0, total - 80.0, 1, 1, 0, 0)
        return TrialCandidate(idx, acts, plan, AgentReport("review", True), {}, sc), vals

    c_keep, v_keep = cand(1, wheel_items(saturation=0.0), total=89.0)
    c_reset, v_reset = cand(2, wheel_items(hue=0.0, saturation=0.0), total=89.0)
    c_tint, v_tint = cand(3, wheel_items(hue=210.0, saturation=0.03), total=90.0)
    c_exp, _ = cand(4, [{"operation": "set", "parameter": "exposure_ev", "value": 0.25}], total=85.0)

    ramp = np.repeat(np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :, None], 3, axis=2)
    assert np.array_equal(render_edit(ramp, v_keep).view(np.uint32), render_edit(ramp, v_reset).view(np.uint32))
    assert not np.array_equal(render_edit(ramp, v_keep).view(np.uint32), render_edit(ramp, v_tint).view(np.uint32))

    assert candidate_edit_distance(c_keep, c_reset) == 0.0
    for c_neu in (c_keep, c_reset):
        assert candidate_edit_distance(c_neu, c_tint) == pytest.approx(0.06)
        assert find_near_duplicate(c_neu, [c_tint]) == (3, pytest.approx(0.06))
        assert [c.trial_index for c in rank_diverse_candidates((c_tint, c_neu, c_exp))] == [3, 4, c_neu.trial_index]
        ledger = TrialLedger()
        ledger.record(c_tint)
        assert ledger.record(c_neu)["near_duplicate_of"] == 3

    # Luminance with zero saturation ignores hue; positive pairs keep max(s1, s2) and hue wrap.
    c_lum_keep, _ = cand(5, wheel_items(saturation=0.0, luminance=0.30))
    c_lum_reset, _ = cand(6, wheel_items(hue=0.0, saturation=0.0, luminance=0.30))
    expected_lum = round(math.hypot(0.03 / 0.5, 0.30 / 0.5), 4)
    assert candidate_edit_distance(c_lum_keep, c_tint) == expected_lum
    assert candidate_edit_distance(c_lum_reset, c_tint) == expected_lum
    assert candidate_edit_distance(c_lum_keep, c_keep) == pytest.approx(0.6)

    c_small, _ = cand(7, wheel_items(saturation=0.02))
    assert candidate_edit_distance(c_small, c_tint) == round(math.hypot((180.0 * 0.03) / 60.0, 0.01 / 0.5), 4) >= NEAR_DUPLICATE_DISTANCE
    c_w1, _ = cand(8, wheel_items(hue=350.0, saturation=0.30), baseline=EditValues())
    c_w2, _ = cand(9, wheel_items(hue=10.0, saturation=0.30), baseline=EditValues())
    assert candidate_edit_distance(c_w1, c_w2) == pytest.approx(0.1)
    c_tiny, _ = cand(10, wheel_items(saturation=0.0001))
    c_strong, _ = cand(11, wheel_items(hue=210.0, saturation=0.25))
    assert candidate_edit_distance(c_tiny, c_strong) == round(math.hypot((180.0 * 0.25) / 60.0, (0.25 - 0.0001) / 0.5), 4)


def test_dark_foreground_conflict_gate_thresholds_intent_and_repair():
    from photocoach.coach import build_request
    from photocoach.coach_actions import _selected_spotlight_override, resolve_actions
    from photocoach.coach_agent import (
        AgentPlan,
        Finding,
        SelectedRegionForegroundConflict,
        TrialCandidate,
        TrialLedger,
        VerificationCheck,
        build_reflexion_prompt_summary,
        evaluate_trial_candidate,
        score_trial_candidate,
    )
    from photocoach.coach_grounding import (
        _display_luminance,
        _encoded_bimodal_foreground_split,
        _encoded_preview_luma,
        has_dark_foreground_override_goal,
    )
    from photocoach.state import StateStore

    # 1. Shared helper parity with _selected_spotlight_override (zero drift).
    roi_px = np.full((24, 24, 3), 220, dtype=np.uint8)
    roi_px[2:22, 2:22, :] = 18  # 400/576 (69%) dark foreground so p50 < 0.22 against bright sky
    enc = _encoded_preview_luma(roi_px)
    sp = _encoded_bimodal_foreground_split(enc)
    assert sp is not None and sp["p50"] < 0.22 and sp["p85"] >= max(0.38, sp["p50"] + 0.20)
    ov = _selected_spotlight_override(enc, (0, 0, 24, 24), 0.5)
    assert ov is not None and ov["suppress_falloff"] is True
    assert ov["foreground_luma_p90"] == pytest.approx(float(np.percentile(enc[sp["fg_mask"]], 90)))

    # 2. Conservative EN/ZH intent matcher + negation controls + broad-keyword non-exclusion.
    assert has_dark_foreground_override_goal("Keep the silhouette dramatic", "") is True
    assert has_dark_foreground_override_goal("", "Intentionally darken the subject slightly.") is True
    assert has_dark_foreground_override_goal("Lift only the background", "") is True
    assert has_dark_foreground_override_goal("请保留逆光剪影效果", "") is True
    assert has_dark_foreground_override_goal("", "故意压暗人物，突出背景") is True
    assert has_dark_foreground_override_goal("只提亮背景", "") is True
    assert has_dark_foreground_override_goal("Don't keep a silhouette, lift the subject", "") is False
    assert has_dark_foreground_override_goal("Lift the subject, do not darken the person", "") is False
    assert has_dark_foreground_override_goal("不要保留剪影，提亮人物", "") is False
    assert has_dark_foreground_override_goal("别压暗人物", "") is False
    assert has_dark_foreground_override_goal("不故意压暗人物", "") is False
    assert has_dark_foreground_override_goal("不保留剪影，提亮人物", "") is False
    assert has_dark_foreground_override_goal("不压暗人物", "") is False
    assert has_dark_foreground_override_goal("压暗背景提亮人物", "") is False
    assert has_dark_foreground_override_goal("压暗人物背后的天空", "") is False
    assert has_dark_foreground_override_goal("只提亮背景中的人物", "") is False
    assert has_dark_foreground_override_goal("Darken sky behind the subject", "") is False
    assert has_dark_foreground_override_goal("Brighten the face, don\u2019t darken the subject", "") is False
    assert has_dark_foreground_override_goal("Keep the silhouette", "提亮人物，不要保留剪影") is False
    assert has_dark_foreground_override_goal("Keep the silhouette", "Lift the person") is False
    assert has_dark_foreground_override_goal("Keep the silhouette", "Make it look nicer") is True
    assert has_dark_foreground_override_goal("Brighten the sky and subject evenly", "") is False
    assert has_dark_foreground_override_goal("", "") is False

    # Build deterministic 60x60 frame with bright sky (220) and dark center subject (40 -> linear ~0.0212).
    # ROI [0.25, 0.25, 0.75, 0.75] => 30x30 px (900 px). Make 600 px dark (2/3) and 300 px bright (1/3).
    base = np.full((60, 60, 3), 220, dtype=np.uint8)
    base[15:35, 15:45, :] = 40  # 20*30 = 600 dark px inside ROI [15:45, 15:45]
    # Confirm before mask triggers on encoded scale.
    before_roi = base[15:45, 15:45]
    split = _encoded_bimodal_foreground_split(_encoded_preview_luma(before_roi))
    assert split is not None
    fg_mask = split["fg_mask"]
    assert int(fg_mask.sum()) == 600

    # Construct an `after` frame whose whole ROI brightens (> +0.0005) while dark foreground darkens (< -0.0005).
    conflict_after = base.copy()
    conflict_after[35:45, 15:45, :] = 250  # brighten bright sky band
    conflict_after[15:35, 15:45, :] = 35   # darken dark subject band (linear drop ~ -0.0044)
    # Also construct a `recompute_tricky` frame where dark pixels move up above fg_split while original
    # before-mask pixels drop inside the bottom half — proving mask is frozen on `before`, never recomputed!
    frozen_after = base.copy()
    frozen_after[35:45, 15:45, :] = 255
    frozen_after[15:28, 15:45, :] = 90   # crosses above encoded fg_split (~0.20) on after frame
    frozen_after[28:35, 15:45, :] = 10   # severely darkened subset of original foreground
    b_lin = _display_luminance(before_roi)
    f_lin = _display_luminance(frozen_after[15:45, 15:45])
    # Wait: ensure exact weighted mean drops under frozen mask while after-only dark pixels are lower
    fg_before_val = float(b_lin[fg_mask].mean())
    if float(f_lin[fg_mask].mean()) - fg_before_val >= -0.0005:
        frozen_after[15:22, 15:45, :] = 80
        frozen_after[22:35, 15:45, :] = 5

    state = StateStore().activate(Path("fg-conflict.ARW"), "c" * 64)
    roi = (0.25, 0.25, 0.75, 0.75)
    plan_inc = AgentPlan(
        "recommend", "Keep silhouette and brighten sky.",  # model self-authorization must NOT bypass!
        (Finding("center", "Dark foreground.", "Check light.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "increase", "Lift center."),),
        "Synthetic unit test.",
    )
    action = resolve_actions([{"operation": "add", "parameter": "exposure_ev", "value": 0.2}], state.values, (60, 60))

    def _render_pair(target_after):
        return lambda v: base if v == state.values else target_after

    # 3. Conflict detected on real evaluate_trial_candidate (model objective cannot self-authorize!).
    req = build_request(state, state, [], base, base, question="Lift the subject", source_size=(60, 60), roi=roi)
    rep, delta = evaluate_trial_candidate(req, plan_inc, action, _render_pair(conflict_after))
    assert not rep.can_apply and rep.status == "blocked"
    assert isinstance(rep.foreground_conflict, SelectedRegionForegroundConflict)
    assert rep.trial_preview is not None
    assert "selected_region_foreground_direction" in delta["failed_checks"]
    assert delta["selected_region_foreground_conflict"]["box_delta"] > 0.0005
    assert delta["selected_region_foreground_conflict"]["fg_delta"] < -0.0005
    assert rep.score is not None and rep.score.total <= 45.0
    assert any("暗部变暗" in zh for _, zh in rep.notices)
    assert any("dark foreground darkened" in en for en, _ in rep.notices)

    # Reflexion guidance & TrialLedger: never selects conflicted candidate over clean passing candidate.
    refl = build_reflexion_prompt_summary(rep, delta)
    assert refl["needs_repair"] is True and "dark foreground darkened" in refl["instruction"]
    ledger = TrialLedger()
    clean_after = np.clip(base.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    clean_rep, clean_delta = evaluate_trial_candidate(req, plan_inc, action, _render_pair(clean_after))
    assert clean_rep.can_apply and clean_rep.foreground_conflict is None
    ledger.record(TrialCandidate(1, action, plan_inc, rep, delta, rep.score, rendered=True))
    ledger.record(TrialCandidate(2, action, plan_inc, clean_rep, clean_delta, clean_rep.score, rendered=True))
    assert ledger.best().trial_index == 2

    # 4. Frozen before-mask vs recomputed after-mask check (using crafted pixel array).
    # Build an after frame where original fg_mask drops (mean < -0.0005), while recomputing the
    # bimodal mask on `after` yields a HIGHER mean (because darker pixels moved or bright pixels kept).
    recalc_base = np.full((60, 60, 3), 210, dtype=np.uint8)
    recalc_base[15:35, 15:45, :] = 38
    recalc_after = recalc_base.copy()
    recalc_after[35:45, 15:45, :] = 255
    recalc_after[15:25, 15:45, :] = 30  # darker inside original fg
    recalc_after[25:35, 15:45, :] = 40  # slightly lighter inside original fg, overall fg drops
    r_req = build_request(state, state, [], recalc_base, recalc_base, source_size=(60, 60), roi=roi)
    r_rep, r_delta = evaluate_trial_candidate(r_req, plan_inc, action, lambda v: recalc_base if v == state.values else recalc_after)
    r_fg_d = float((_display_luminance(recalc_after[15:45, 15:45])[fg_mask] - _display_luminance(recalc_base[15:45, 15:45])[fg_mask]).mean())
    assert r_fg_d < -0.0005 and r_rep.foreground_conflict is not None
    assert r_rep.foreground_conflict.fg_delta == pytest.approx(r_fg_d, abs=1e-7)

    # 5. User explicit silhouette / darken-subject / background-only intent allows trial;
    #    negated intent still blocks.
    for allowed_goal in ("Keep the silhouette", "Intentionally darken the subject", "Lift only the background", "保留剪影", "只提亮背景"):
        areq = build_request(state, state, [], base, base, question=allowed_goal, source_size=(60, 60), roi=roi)
        arep, _ = evaluate_trial_candidate(areq, plan_inc, action, _render_pair(conflict_after))
        assert arep.can_apply and arep.foreground_conflict is None, allowed_goal
    neg_req = build_request(state, state, [], base, base, question="Do not keep a silhouette, lift the subject", source_size=(60, 60), roi=roi)
    neg_rep, _ = evaluate_trial_candidate(neg_req, plan_inc, action, _render_pair(conflict_after))
    assert not neg_rep.can_apply and neg_rep.foreground_conflict is not None

    # 6. No new gate for: no ROI, small (<16px) ROI, non-bimodal, dark-background, decrease, visual-only, unrelated grid, incompatible geometry.
    no_roi_rep, _ = evaluate_trial_candidate(build_request(state, state, [], base, base, source_size=(60, 60)), plan_inc, action, _render_pair(conflict_after))
    assert no_roi_rep.foreground_conflict is None

    # Non-bimodal uniform midtone
    non_bi = np.full((60, 60, 3), 120, dtype=np.uint8)
    non_bi_after = np.full((60, 60, 3), 140, dtype=np.uint8)
    nb_rep, _ = evaluate_trial_candidate(build_request(state, state, [], non_bi, non_bi, source_size=(60, 60), roi=roi), plan_inc, action, lambda v: non_bi if v == state.values else non_bi_after)
    assert nb_rep.can_apply and nb_rep.foreground_conflict is None

    # Dark background / low p85
    dark_bg = np.full((60, 60, 3), 30, dtype=np.uint8)
    dark_bg_after = dark_bg.copy()
    dark_bg_after[35:45, 15:45, :] = 60
    dark_bg_after[15:35, 15:45, :] = 20
    db_rep, _ = evaluate_trial_candidate(build_request(state, state, [], dark_bg, dark_bg, source_size=(60, 60), roi=roi), plan_inc, action, lambda v: dark_bg if v == state.values else dark_bg_after)
    assert db_rep.foreground_conflict is None

    # Small ROI (< 16 px via tiny preview)
    tiny_base = np.full((60, 60, 3), 220, dtype=np.uint8)
    tiny_base[29:31, 29:31, :] = 30
    tiny_after = tiny_base.copy()
    tiny_after[28:32, 28:32, :] = 250
    tiny_rep, _ = evaluate_trial_candidate(build_request(state, state, [], tiny_base, tiny_base, source_size=(60, 60), roi=(0.48, 0.48, 0.51, 0.51)), plan_inc, action, lambda v: tiny_base if v == state.values else tiny_after)
    assert tiny_rep.foreground_conflict is None

    # Decrease check
    plan_dec = AgentPlan(
        "recommend", "Darken center.",
        (Finding("center", "Bright.", "Darken.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "decrease", "Lower center."),),
        "Unit test.",
    )
    dec_after = base.copy()
    dec_after[35:45, 15:45, :] = 120
    dec_rep, _ = evaluate_trial_candidate(req, plan_dec, action, _render_pair(dec_after))
    assert dec_rep.foreground_conflict is None

    # Visual-only check
    plan_vis = AgentPlan(
        "recommend", "Visual check.",
        (Finding("center", "Look.", "Adjust.", "technical", "high"),),
        (VerificationCheck("center", "visual", "visual", "Check visually."),),
        "Unit test.",
    )
    vis_rep, _ = evaluate_trial_candidate(req, plan_vis, action, _render_pair(conflict_after))
    assert vis_rep.foreground_conflict is None

    # Unrelated grid cell (check on top_left while ROI is center)
    plan_unrel = AgentPlan(
        "recommend", "Unrelated grid.",
        (Finding("top_left", "Sky.", "Brighten.", "technical", "high"),),
        (VerificationCheck("top_left", "mean_luminance", "increase", "Lift top_left."),),
        "Unit test.",
    )
    unrel_rep, _ = evaluate_trial_candidate(req, plan_unrel, action, _render_pair(conflict_after))
    assert unrel_rep.foreground_conflict is None

    # Incompatible geometry (crop changes geometry)
    from photocoach.coach_actions import CoachAction
    from photocoach.composition import Composition
    crop_action = (
        CoachAction(
            id="crop-change",
            label="Crop",
            parameter="composition",
            new_value=Composition(crop=(0.1, 0.0, 1.0, 1.0)),
            changes=(("composition", Composition(crop=(0.1, 0.0, 1.0, 1.0))),),
        ),
    )
    crop_rep, _ = evaluate_trial_candidate(req, plan_inc, crop_action, _render_pair(conflict_after))
    assert crop_rep.foreground_conflict is None

    # 7. Exact threshold equality & strict both-sides checks (monkeypatching _display_luminance linearly).
    from photocoach import coach_agent as ca_mod
    orig_disp = ca_mod._display_luminance
    try:
        def _run_exact(box_d: float, fg_d: float):
            def _fake_disp(patch):
                if patch is base[15:45, 15:45] or np.array_equal(patch, base[15:45, 15:45]):
                    return np.zeros(patch.shape[:2], dtype=np.float64)
                if np.array_equal(patch, conflict_after[15:45, 15:45]):
                    # Craft exact float64 means matching box_d and fg_d bit-for-bit.
                    out = np.full(patch.shape[:2], (900.0 * box_d - 600.0 * fg_d) / 300.0, dtype=np.float64)
                    out[fg_mask] = fg_d
                    out[0, 0] += 600.0 * fg_d - float(out[fg_mask].sum())
                    bg_mask = ~fg_mask
                    bg_r, bg_c = np.argwhere(bg_mask)[0]
                    out[bg_r, bg_c] += 900.0 * box_d - float(out.sum())
                    # Nudge single pixel if final division still differs by 1 ULP
                    for _ in range(4):
                        diff_fg = float(out[fg_mask].mean()) - fg_d
                        if diff_fg != 0.0:
                            out[0, 0] -= diff_fg * 600.0
                        diff_box = float(out.mean()) - box_d
                        if diff_box != 0.0:
                            out[bg_r, bg_c] -= diff_box * 900.0
                        if float(out[fg_mask].mean()) == fg_d and float(out.mean()) == box_d:
                            break
                    return out
                return orig_disp(patch)
            ca_mod._display_luminance = _fake_disp
            return evaluate_trial_candidate(req, plan_inc, action, _render_pair(conflict_after))[0]

        # Strict equality on EITHER side must NOT trigger conflict:
        assert _run_exact(0.0005, -0.0010).foreground_conflict is None
        assert _run_exact(0.0010, -0.0005).foreground_conflict is None
        assert _run_exact(0.0005, -0.0005).foreground_conflict is None
        # Strictly beyond both thresholds MUST trigger:
        assert _run_exact(0.00052, -0.00052).foreground_conflict is not None
    finally:
        ca_mod._display_luminance = orig_disp


@pytest.mark.parametrize(
    ("goal", "question", "expect_blocked"),
    [
        # Apostrophe-free, straight/curly apostrophe, and "do not" negation parity
        ("", "dont darken the subject", True),
        ("", "Dont keep a silhouette", True),
        ("", "Don't keep a silhouette, lift the subject", True),
        ("", "Brighten the face, don\u2019t darken the subject", True),
        ("", "Lift the subject, do not darken the person", True),
        # Chinese object-before-verb & negated darken overriding stale silhouette goals
        ("保留剪影", "把人物提亮", True),
        ("Keep the silhouette", "人物提亮一点", True),
        ("保留剪影", "请把脸调亮", True),
        ("Keep the silhouette", "不要把人物压暗", True),
        ("Keep the silhouette", "提亮人物，不要保留剪影", True),
        ("Keep the silhouette", "Lift the person", True),
        # Outside-subject / exclusion / direct-object / cross-object boundaries (no background-only non-brighten exemption)
        ("", "压暗人物的背景", True),
        ("", "压暗人物背景", True),
        ("", "调暗主体的环境", True),
        ("", "只还原背景", True),
        ("", "只恢复天空", True),
        ("", "只看清背景", True),
        ("", "压暗人物以外的区域", True),
        ("", "只压暗人物周围", True),
        ("", "压暗人物身后的墙", True),
        ("", "压暗人物背后的天空", True),
        ("", "只提亮背景中的人物", True),
        ("", "压暗背景提亮人物", True),
        ("", "Darken sky behind the subject", True),
        ("", "不保留剪影，提亮人物", True),
        ("", "不压暗人物", True),
        ("", "不故意压暗人物", True),
        # Clear unambiguous positive controls & unrelated current question with old goal
        ("Keep the silhouette dramatic", "", False),
        ("", "Intentionally darken the subject slightly.", False),
        ("Lift only the background", "", False),
        ("请保留逆光剪影效果", "", False),
        ("", "故意压暗人物，突出背景", False),
        ("只提亮背景", "", False),
        ("Keep the silhouette", "Make it look nicer", False),
    ],
)
def test_dark_foreground_intent_matrix_via_evaluate_trial_candidate(goal, question, expect_blocked):
    """Verify intent override/block decisions through build_request + evaluate_trial_candidate, not regexes alone."""
    from dataclasses import replace as _replace
    from photocoach.coach import build_request
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, Finding, VerificationCheck, evaluate_trial_candidate
    from photocoach.state import StateStore

    base = np.full((60, 60, 3), 220, dtype=np.uint8)
    base[15:35, 15:45, :] = 40
    after = base.copy()
    after[35:45, 15:45, :] = 250
    after[15:35, 15:45, :] = 35
    state = StateStore().activate(Path("intent-entry.ARW"), "d" * 64)
    roi = (0.25, 0.25, 0.75, 0.75)
    action = resolve_actions([{"operation": "add", "parameter": "exposure_ev", "value": 0.2}], state.values, (60, 60))
    plan = AgentPlan(
        "recommend",
        "Keep silhouette and brighten sky.",  # model self-authorization must never bypass
        (Finding("center", "Dark foreground.", "Check light.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "increase", "Lift center."),),
        "Parameterized intent regression.",
    )
    req = build_request(state, state, [], base, base, question=question, source_size=(60, 60), roi=roi)
    if goal:
        req = _replace(req, goal=goal)
    rep, _ = evaluate_trial_candidate(req, plan, action, lambda v: base if v == state.values else after)
    if expect_blocked:
        assert rep.can_apply is False and rep.foreground_conflict is not None
    else:
        assert rep.can_apply is True and rep.foreground_conflict is None


@pytest.mark.parametrize(
    "goal,question,expected_dir",
    [
        ("Brighten the selected region.", "", "increase"),
        ("", "Brighten the selected region.", "increase"),
        ("", "Please brighten the selected area.", "increase"),
        ("", "Please brighten the selected area", "increase"),
        ("I want to brighten the selected region", "", "increase"),
        ("Lift the selected region", "", "increase"),
        ("", "Increase the brightness of the selected region.", "increase"),
        ("Make the selected region brighter.", "", "increase"),
        ("提亮选区。", "", "increase"),
        ("", "请提亮所选区域", "increase"),
        ("请把所选区域调亮", "", "increase"),
        ("提亮选区，背景不变", "", "increase"),
        ("把选区提亮一点", "", "increase"),
        ("", "提高选区亮度。", "increase"),
        ("Brighten the selected region, keep sky natural.", "", "increase"),
        ("Brighten the selected region, do not darken the selected region.", "", "increase"),
        ("Darken the selected region.", "", "decrease"),
        ("", "Darken the selected area.", "decrease"),
        ("Dim the selected region", "", "decrease"),
        ("", "Reduce the brightness of the selected area.", "decrease"),
        ("Make the selected region darker.", "", "decrease"),
        ("压暗选区。", "", "decrease"),
        ("", "请压暗所选区域", "decrease"),
        ("将选中区域压暗。", "", "decrease"),
        ("", "降低选区亮度。", "decrease"),
    ],
)
@pytest.mark.parametrize("check_mode", ["visual_whole", "whole_actual", "other_cell", "opposite_center"])
def test_explicit_requested_roi_direction_blocks_opposite_independent_of_model_check(
    goal, question, expected_dir, check_mode
):
    from photocoach.coach_agent import evaluate_trial_candidate
    from photocoach.coach_scoring import build_reflexion_prompt_summary

    _, req = setup_request()
    roi = (0.45, 0.45, 0.55, 0.55)
    req = replace(req, goal=goal, question=question, roi=roi)
    opp_sign = -1 if expected_dir == "increase" else 1
    opp_dir = "decrease" if expected_dir == "increase" else "increase"

    before = np.full_like(req.current_preview, 100)
    after = np.full_like(before, 100 + opp_sign * 20)
    if check_mode == "whole_actual":
        # Whole frame moves in requested direction while ROI moves opposite.
        after = np.full_like(before, 100 - opp_sign * 20)
        after[43:53, 64:80] = 100 + opp_sign * 20
        check = dict(region="whole", metric="mean_luminance", direction=expected_dir, expectation="Whole moves.")
    elif check_mode == "other_cell":
        after[0:32, 0:48] = 100 - opp_sign * 20
        check = dict(region="top_left", metric="mean_luminance", direction=expected_dir, expectation="Corner moves.")
    elif check_mode == "opposite_center":
        check = dict(region="center", metric="mean_luminance", direction=opp_dir, expectation="Opposite center check.")
    else:
        check = dict(region="whole", metric="visual", direction="visual", expectation="Visual review.")

    plan = workflow(
        objective="Model picks opposite direction." if check_mode == "opposite_center" else "Visual review.",
        checks=[check],
    )
    fb = feedback_for(req, plan=plan)
    report, delta = evaluate_trial_candidate(
        req, fb.agent_plan, fb.actions, lambda v: after if v.exposure_ev else before
    )
    assert report.checks[0].verdict in ("observed", "visual")
    assert report.can_apply is False
    assert report.status == "blocked"
    assert report.trial_preview is not None
    assert "selected_region_requested_direction" in delta["failed_checks"]
    assert "selected_region_direction" not in delta["failed_checks"]
    assert delta["requested_roi_direction"]["direction"] == expected_dir
    assert delta["requested_roi_direction"]["opposite"] is True
    assert report.score is not None and report.score.checks_score <= 10.0

    # Bilingual notices and reflexion repair must not make a false grid claim.
    en_joined = " ".join(en for en, _ in report.notices).lower()
    zh_joined = " ".join(zh for _, zh in report.notices)
    assert "grid" not in en_joined and "网格" not in zh_joined
    assert "selected region" in en_joined and "选区" in zh_joined
    repair = build_reflexion_prompt_summary(report, delta)
    assert repair["needs_repair"] is True
    assert "grid" not in repair["instruction"].lower()
    assert "selected region" in repair["instruction"].lower()


@pytest.mark.parametrize(
    "goal,question,delta_sign,expect_blocked",
    [
        # Exact tolerance boundary (0.0005 linear) is NOT blocked.
        ("", "Brighten the selected region.", "exact_neg", False),
        ("", "Brighten the selected region.", "just_over_neg", True),
        ("压暗选区。", "", "exact_pos", False),
        ("压暗选区。", "", "just_over_pos", True),
        # Positive compatible controls pass.
        ("", "Brighten the selected region.", "pos_large", False),
        ("压暗选区。", "", "neg_large", False),
    ],
)
def test_explicit_requested_roi_direction_tolerance_and_positive_controls(
    goal, question, delta_sign, expect_blocked
):
    from photocoach.coach_agent import _display_luminance, _roi_pixel_bounds, evaluate_trial_candidate

    _, req = setup_request()
    roi = (0.45, 0.45, 0.55, 0.55)
    req = replace(req, goal=goal, question=question, roi=roi)
    plan = workflow(checks=[dict(region="whole", metric="visual", direction="visual", expectation="Visual check.")])
    fb = feedback_for(req, plan=plan)

    # Pick exact integer gray values whose linear delta straddles 0.0005:
    # linear(100) ~= 0.127438; linear(99) ~= 0.124772 (delta ~= -0.002666)
    # Mix a fraction of ROI pixels to hit <= 0.0005 and > 0.0005 precisely.
    before = np.full((96, 144, 3), 100, dtype=np.uint8)
    after = before.copy()
    x0, y0, x1, y1 = _roi_pixel_bounds(before.shape, roi)
    roi_view = after[y0:y1, x0:x1].copy()
    flat = roi_view.reshape(-1, 3)
    if delta_sign == "exact_neg":
        # 29 * (0.124772 - 0.127438) / 160 = -0.0004832 (>= -0.0005)
        flat[:29] = 99
    elif delta_sign == "just_over_neg":
        # 31 * (0.124772 - 0.127438) / 160 = -0.0005166 (< -0.0005)
        flat[:31] = 99
    elif delta_sign == "exact_pos":
        # linear(101) ~= 0.130136 (step ~= +0.002699): 29 / 160 * step = +0.0004892 (<= 0.0005)
        flat[:29] = 101
    elif delta_sign == "just_over_pos":
        # 31 / 160 * step = +0.0005229 (> 0.0005)
        flat[:31] = 101
    elif delta_sign == "pos_large":
        flat[:] = 120
    elif delta_sign == "neg_large":
        flat[:] = 80
    after[y0:y1, x0:x1] = roi_view
    roi_delta = float(_display_luminance(after[y0:y1, x0:x1]).mean() - _display_luminance(before[y0:y1, x0:x1]).mean())
    if delta_sign == "exact_neg":
        assert -0.0005 <= roi_delta < 0.0
    elif delta_sign == "just_over_neg":
        assert roi_delta < -0.0005
    elif delta_sign == "exact_pos":
        assert 0.0 < roi_delta <= 0.0005
    elif delta_sign == "just_over_pos":
        assert roi_delta > 0.0005

    report, delta = evaluate_trial_candidate(
        req, fb.agent_plan, fb.actions, lambda v: after if v.exposure_ev else before
    )
    assert report.can_apply is (not expect_blocked)
    if expect_blocked:
        assert "selected_region_requested_direction" in delta["failed_checks"]
    else:
        assert "selected_region_requested_direction" not in delta["failed_checks"]


@pytest.mark.parametrize(
    "goal,question,objective",
    [
        # Negations
        ("Don't brighten the selected region.", "", "Adjust."),
        ("", "Do not darken the selected area.", "Adjust."),
        ("Avoid brightening the selected region.", "", "Adjust."),
        ("Never darken the selected region.", "", "Adjust."),
        ("不要提亮选区。", "", "调整。"),
        ("", "别压暗选区。", "调整。"),
        ("不需要压暗选区。", "", "调整。"),
        ("选区不用提亮。", "", "调整。"),
        # Ambiguous / conflicting
        ("Brighten the selected region.", "Darken the selected region.", "Adjust."),
        ("Brighten or darken the selected region.", "", "Adjust."),
        ("Brighten the selected region and darken the selected region.", "", "Adjust."),
        ("提亮选区，但是压暗选区。", "", "调整。"),
        # Qualified / conditional / interrogative
        ("Brighten the selected region?", "", "Adjust."),
        ("", "Should I brighten the selected region?", "Adjust."),
        ("If needed, brighten the selected region.", "", "Adjust."),
        ("Brighten the selected region, if needed.", "", "Adjust."),
        ("如果太暗，提亮选区。", "", "调整。"),
        ("Brighten the selected region.", "Don't brighten the selected region.", "Adjust."),
        ("提亮选区。", "不要提亮选区。", "调整。"),
        ("Maybe brighten the selected region.", "", "Adjust."),
        ("Check if the selected region needs brightening.", "", "Adjust."),
        ("Brighten the selected region rather than darken it.", "", "Adjust."),
        ("提亮选区吗？", "", "调整。"),
        ("如果太暗就提亮选区", "", "调整。"),
        ("也许可以压暗选区", "", "调整。"),
        ("检查选区是否需要提亮", "", "调整。"),
        # Unrelated / outside / sub-element
        ("Brighten the sky.", "", "Adjust."),
        ("Darken the background.", "", "Adjust."),
        ("Brighten the area outside the selected region.", "", "Adjust."),
        ("Brighten the shadows in the selected region.", "", "Adjust."),
        ("Brighten the selected region's background.", "", "Adjust."),
        ("提亮选区以外的背景。", "", "调整。"),
        ("提亮选区里的天空。", "", "调整。"),
        # Model prose must never count as user intent
        ("", "", "Brighten the selected region."),
        ("Keep natural look.", "", "Darken the selected region."),
        # Reported speech, past attempts, other targets, negation with parenthetical, advice, unchanged conflicts
        ("", "She said: \u201cBrighten the selected region.\u201d", "Adjust."),
        ("", "I tried to darken the selected area yesterday.", "Adjust."),
        ("", "Boost the selected region saturation.", "Adjust."),
        ("", "Do not, under any circumstances, brighten the selected area.", "Adjust."),
        ("提亮选区外的背景。", "", "调整。"),
        ("", "只提亮选区外天空", "调整。"),
        ("提亮选区阴影。", "", "调整。"),
        ("", "压暗选区背景。", "调整。"),
        ("不建议提亮选区。", "", "调整。"),
        ("", "我之前试过压暗选区。", "调整。"),
        ("", "能否提亮选区", "调整。"),
        ("提亮选区。", "保持选区不变。", "调整。"),
        ("Brighten the selected region.", "Leave the selected region unchanged.", "Adjust."),
        ("Brighten the selected region.", "Leave it unchanged.", "Adjust."),
        ("Brighten the selected region.", "Keep it as is.", "Adjust."),
        ("Brighten the selected region, leave it unchanged.", "", "Adjust."),
        ("压暗选区。", "保持不变。", "调整。"),
        ("He asked me to \"darken the selected region\".", "", "Adjust."),
    ],
)
def test_explicit_requested_roi_direction_skips_negated_ambiguous_qualified_and_model_prose(
    goal, question, objective
):
    from photocoach.coach_agent import evaluate_trial_candidate

    _, req = setup_request()
    roi = (0.45, 0.45, 0.55, 0.55)
    req = replace(req, goal=goal, question=question, roi=roi)
    plan = workflow(
        objective=objective,
        checks=[dict(region="whole", metric="visual", direction="visual", expectation="Visual check.")],
    )
    fb = feedback_for(req, plan=plan)
    before = np.full_like(req.current_preview, 100)
    after_dark = np.full_like(before, 80)
    after_bright = np.full_like(before, 120)
    for after in (after_dark, after_bright):
        report, delta = evaluate_trial_candidate(
            req, fb.agent_plan, fb.actions, lambda v, px=after: px if v.exposure_ev else before
        )
        assert report.can_apply is True
        assert "selected_region_requested_direction" not in delta["failed_checks"]
        assert "requested_roi_direction" not in delta


def test_explicit_requested_roi_direction_engine_tool_path_and_safeguards(monkeypatch):
    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach_agent import evaluate_trial_candidate

    store, base_req = setup_request()
    engine = PreviewEngine()
    linear = np.full((96, 144, 3), 0.08, dtype=np.float32)
    photo = DecodedPhoto(
        linear,
        dict(sha256=store.current.photo_id, output_size=[144, 96], visible_size=[144, 96], half_size=False),
        RawOptions(),
        False,
        store.current.source_path,
    )
    monkeypatch.setattr(engine.cache, "get", lambda *a, **k: photo)
    roi = (0.45, 0.45, 0.55, 0.55)
    req = replace(base_req, question="Brighten the selected region.", roi=roi)
    plan_doc = workflow(
        objective="Darken frame visually.",
        checks=[dict(region="whole", metric="visual", direction="visual", expectation="Visual check.")],
    )
    fb = feedback_for(
        req,
        plan=plan_doc,
        items=[dict(operation="set", parameter="exposure_ev", value=-0.35)],
    )
    state_before = store.current.values.to_dict()
    renders = {"count": 0}
    orig_render = engine.render_trial_values

    def _counting_render(st, values, **kw):
        renders["count"] += 1
        return orig_render(st, values, **kw)

    monkeypatch.setattr(engine, "render_trial_values", _counting_render)
    checked = engine.check_coach_trial(store.current, req, fb)
    assert store.current.values.to_dict() == state_before
    assert renders["count"] == 2
    assert checked.agent_report is not None
    assert checked.agent_report.can_apply is False
    assert checked.agent_report.status == "blocked"
    assert checked.agent_report.trial_preview is not None

    # Shared multi-turn propose_and_preview_trial tool path matches identically.
    reg = build_default_tool_registry()
    ctx = ToolContext(
        request=req,
        state=store.current,
        render_trial=lambda values: renderer(values),
        max_trials=3,
    )
    t_res = reg.execute(
        ToolCall(
            call_id="roi_dir_1",
            name="propose_and_preview_trial",
            arguments={
                "workflow": plan_doc,
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": -0.35}],
            },
        ),
        ctx,
    )
    assert t_res.ok is True
    assert t_res.payload["can_apply"] is False
    assert t_res.payload["status"] == "blocked"
    assert "selected_region_requested_direction" in t_res.payload["metrics_delta"]["failed_checks"]
    assert t_res.payload["metrics_delta"]["requested_roi_direction"]["opposite"] is True
    assert t_res.payload["reflexion"]["needs_repair"] is True
    assert "grid" not in t_res.payload["reflexion"]["instruction"].lower()
    assert store.current.values.to_dict() == state_before

    # No-ROI and unaligned crop safeguards preserved.
    no_roi_req = replace(req, roi=None)
    no_roi_rep, no_roi_delta = evaluate_trial_candidate(no_roi_req, fb.agent_plan, fb.actions, renderer)
    assert no_roi_rep.can_apply is True
    assert "requested_roi_direction" not in no_roi_delta

    from photocoach.coach_actions import CoachAction
    from photocoach.composition import Composition

    crop_action = (
        CoachAction(
            id="crop-change",
            label="Crop",
            parameter="composition",
            new_value=Composition(crop=(0.1, 0.1, 0.9, 0.9)),
            changes=(("composition", Composition(crop=(0.1, 0.1, 0.9, 0.9))),),
        ),
    )
    crop_rep, crop_delta = evaluate_trial_candidate(req, fb.agent_plan, crop_action, renderer)
    assert "selected_region_requested_direction" not in crop_delta["failed_checks"]
    assert "requested_roi_direction" not in crop_delta
    assert crop_rep.trial_preview is not None

    # Existing grid mismatch stays selected_region_direction (with grid notice), not duplicated.
    before_px = np.full_like(req.current_preview, 100)
    after_px = np.full_like(before_px, 120)
    after_px[43:53, 64:80] = 80
    grid_plan = parse_plan(workflow(
        checks=[dict(region="center", metric="mean_luminance", direction="increase", expectation="Center brighter.")],
    ))
    grid_rep, grid_delta = evaluate_trial_candidate(
        req, grid_plan, fb.actions, lambda v: after_px if v.exposure_ev else before_px
    )
    assert grid_rep.can_apply is False
    assert grid_delta["failed_checks"] == ["selected_region_direction"]
    assert grid_delta["roi_direction"]["opposite"] is True
    assert grid_delta["requested_roi_direction"]["opposite"] is True
    assert any("grid check" in en.lower() for en, _ in grid_rep.notices)

    # Existing backlit dark-foreground protection remains intact even with explicit brighten request.
    bm_before = np.full((60, 60, 3), 220, dtype=np.uint8)
    bm_before[15:35, 15:45, :] = 40
    bm_after = bm_before.copy()
    bm_after[35:45, 15:45, :] = 250
    bm_after[15:35, 15:45, :] = 35
    bm_req = replace(
        build_request(store.current, store.current, [], bm_before, bm_before,
                      question="Brighten the selected region.", source_size=(60, 60), roi=(0.25, 0.25, 0.75, 0.75))
    )
    bm_fb = feedback_for(bm_req, plan=workflow(
        checks=[dict(region="center", metric="mean_luminance", direction="increase", expectation="Lift center.")],
    ))
    bm_rep, bm_delta = evaluate_trial_candidate(
        bm_req, bm_fb.agent_plan, bm_fb.actions, lambda v: bm_after if v.exposure_ev else bm_before
    )
    assert bm_rep.can_apply is False
    assert bm_rep.foreground_conflict is not None
    assert "selected_region_foreground_direction" in bm_delta["failed_checks"]


@pytest.mark.parametrize(
    "goal,question",
    [
        ("Brighten the selected region.", "Do not make the selected region brighter."),
        ("Brighten the selected region.", "Do not increase the brightness of the selected region."),
        ("Brighten the selected region.", "Do not brighten it."),
        ("Darken the selected area.", "Do not make the selected area darker."),
        ("提亮选区。", "不要把选区提亮。"),
        ("提亮选区。", "不要提高选区亮度。"),
        ("提亮选区。", "不建议提亮选区。"),
        ("压暗选区。", "别把选区压暗。"),
        ("压暗选区。", "不要压暗它。"),
        ("", "Do anything but brighten the selected region."),
        ("", "Please do not, under any circumstances, brighten the selected area."),
        ("", "请不要，千万不要，提亮选区。"),
    ],
)
def test_explicit_requested_roi_direction_r3_symmetric_negations_and_split_guards(goal, question):
    from photocoach.coach_agent import evaluate_trial_candidate

    _, req = setup_request()
    req = replace(req, goal=goal, question=question, roi=(0.45, 0.45, 0.55, 0.55))
    plan = workflow(checks=[dict(region="whole", metric="visual", direction="visual", expectation="Visual check.")])
    fb = feedback_for(req, plan=plan)
    before = np.full_like(req.current_preview, 100)
    for px in (80, 120):
        after = np.full_like(before, px)
        report, delta = evaluate_trial_candidate(
            req, fb.agent_plan, fb.actions, lambda v, img=after: img if v.exposure_ev else before
        )
        assert report.can_apply is True
        assert "selected_region_requested_direction" not in delta["failed_checks"]
        assert "requested_roi_direction" not in delta


@pytest.mark.parametrize(
    "goal,question,expected_dir",
    [
        ("提亮选区。", "别压暗背景。", "increase"),
        ("Brighten the selected region.", "Do not darken the background.", "increase"),
        ("压暗选区。", "不要提亮天空。", "decrease"),
    ],
)
def test_explicit_requested_roi_direction_r3_unrelated_negation_preserves_request(goal, question, expected_dir):
    from photocoach.coach_agent import evaluate_trial_candidate

    _, req = setup_request()
    req = replace(req, goal=goal, question=question, roi=(0.45, 0.45, 0.55, 0.55))
    plan = workflow(checks=[dict(region="whole", metric="visual", direction="visual", expectation="Visual check.")])
    fb = feedback_for(req, plan=plan)
    before = np.full_like(req.current_preview, 100)
    opp_px = 80 if expected_dir == "increase" else 120
    after = np.full_like(before, opp_px)
    report, delta = evaluate_trial_candidate(
        req, fb.agent_plan, fb.actions, lambda v: after if v.exposure_ev else before
    )
    assert report.can_apply is False
    assert "selected_region_requested_direction" in delta["failed_checks"]
    assert delta["requested_roi_direction"]["direction"] == expected_dir
    assert delta["requested_roi_direction"]["opposite"] is True


def test_explicit_requested_roi_direction_r3_tool_path_contradiction_and_no_extra_positive():
    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach_agent import evaluate_trial_candidate

    store, base_req = setup_request()
    roi = (0.45, 0.45, 0.55, 0.55)
    plan_doc = workflow(
        objective="Visual check.",
        checks=[dict(region="whole", metric="visual", direction="visual", expectation="Visual check.")],
    )
    # Contradicting question cancels stored positive goal through real ToolRegistry.execute.
    req = replace(
        base_req,
        goal="Brighten the selected region.",
        question="Do not make the selected region brighter.",
        roi=roi,
    )
    reg = build_default_tool_registry()
    ctx = ToolContext(request=req, state=store.current, render_trial=renderer, max_trials=3)
    res = reg.execute(
        ToolCall(
            call_id="r3_contra_1",
            name="propose_and_preview_trial",
            arguments={
                "workflow": plan_doc,
                "actions": [{"operation": "set", "parameter": "exposure_ev", "value": -0.35}],
            },
        ),
        ctx,
    )
    assert res.ok is True
    assert res.payload["can_apply"] is True
    assert "selected_region_requested_direction" not in res.payload["metrics_delta"]["failed_checks"]
    assert "requested_roi_direction" not in res.payload["metrics_delta"]

    # Advice-only ZH phrasing ("建议提亮选区。") and bare pronouns ("Brighten it.") must not trigger a constraint.
    before = np.full_like(base_req.current_preview, 100)
    after_dark = np.full_like(before, 80)
    for goal, q in (("", "建议提亮选区。"), ("", "Brighten it."), ("", "压暗它。")):
        extra_req = replace(base_req, goal=goal, question=q, roi=roi)
        fb = feedback_for(extra_req, plan=plan_doc)
        rep, delta = evaluate_trial_candidate(
            extra_req, fb.agent_plan, fb.actions, lambda v: after_dark if v.exposure_ev else before
        )
        assert rep.can_apply is True
        assert "requested_roi_direction" not in delta


def _r16_backlit_fixture():
    from photocoach.adjustments import render_photo
    from photocoach.imaging import quantize_srgb

    src = np.empty((200, 200, 3), dtype=np.float32)
    src[:120, :] = 0.012
    src[120:, :] = 0.58
    base_ev = EditValues(base_rendering="legacy_v1")
    before = quantize_srgb(render_photo(src, base_ev))
    mixed_raw = [
        {"operation": "set", "parameter": "exposure_ev", "value": 0.50},
        {
            "operation": "create_mask",
            "kind": "linear",
            "name": "DarkenSubject",
            "start": [0.5, 0.0],
            "end": [0.5, 0.99],
            "exposure_ev": -1.20,
            "warmth": 0.0,
            "highlights": 0.0,
            "shadows": 0.0,
            "inverted": False,
            "angle": 0.0,
            "feather": 0.0,
            "luma_min": 0.0,
            "luma_max": 0.35,
            "luma_feather": 0.05,
            "edge_aware": False,
        },
    ]

    def _render_fn(ev: EditValues) -> np.ndarray:
        return quantize_srgb(render_photo(src, ev))

    return base_ev, before, mixed_raw, _render_fn


@pytest.mark.parametrize(
    "case_name,goal,question,check_region,check_metric,check_direction",
    [
        ("en_visual_only", "", "Brighten the selected region.", "center", "visual", "visual"),
        ("en_whole_check", "", "Brighten the selected region.", "whole", "mean_luminance", "increase"),
        ("en_other_cell_pass", "", "Brighten the selected region.", "bottom_center", "mean_luminance", "increase"),
        ("en_goal_visual_only", "Please brighten the selected area", "", "center", "visual", "visual"),
        ("zh_visual_only", "", "提亮选区。", "center", "visual", "visual"),
        ("zh_whole_check", "请把所选区域调亮", "", "whole", "mean_luminance", "increase"),
    ],
)
def test_explicit_brighten_roi_blocks_backlit_dark_foreground_conflict_independent_of_model_check(
    case_name,
    goal,
    question,
    check_region,
    check_metric,
    check_direction,
):
    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach import CoachRequest
    from photocoach.coach_agent import SelectedRegionForegroundConflict

    base_ev, before, mixed_raw, _render_fn = _r16_backlit_fixture()
    workflow = {
        "version": 1,
        "decision": "recommend",
        "objective": "Brighten the selected area.",
        "findings": [
            {
                "region": check_region,
                "observation": "Mixed dark foreground and bright sky.",
                "interpretation": "Balance brightness carefully.",
                "category": "technical",
                "confidence": "high",
            }
        ],
        "checks": [
            {
                "region": check_region,
                "metric": check_metric,
                "direction": check_direction,
                "expectation": "Check brightness.",
            }
        ],
        "uncertainty": "Reduced preview only.",
    }
    store = StateStore()
    store.activate(Path(f"r16-{case_name}.ARW"), "d" * 64)
    state = store.current
    assert state is not None
    req = CoachRequest(
        request_id=f"r16-{case_name}",
        photo_id=state.photo_id,
        session_id=state.session_id,
        state_version=state.revision,
        before_state_version=state.revision,
        pipeline_version="phase1-sdr-srgb-v15",
        goal=goal,
        question=question,
        parameters=base_ev.to_dict(),
        before_parameters=base_ev.to_dict(),
        recent_operations=(),
        current_preview=before,
        before_preview=before,
        source_size=(200, 200),
        roi=(0.0, 0.0, 1.0, 1.0),
    )
    registry = build_default_tool_registry(include_trial=True)
    ctx = ToolContext(
        request=req,
        cancel=threading.Event(),
        render_trial=_render_fn,
        max_trials=3,
    )
    t_res = registry.execute(
        ToolCall("c1", "propose_and_preview_trial", {"workflow": workflow, "actions": mixed_raw}),
        ctx,
    )
    assert t_res.ok is True
    payload = t_res.payload
    assert payload["can_apply"] is False
    assert payload["status"] == "blocked"
    m_delta = payload["metrics_delta"]
    assert "selected_region_foreground_direction" in m_delta["failed_checks"]
    assert m_delta["selected_region_foreground_conflict"]["box_delta"] > 0.0005
    assert m_delta["selected_region_foreground_conflict"]["fg_delta"] < -0.0005
    assert m_delta["requested_roi_direction"]["opposite"] is False
    assert ctx.last_trial is not None
    rep = ctx.last_trial[2]
    assert isinstance(rep.foreground_conflict, SelectedRegionForegroundConflict)
    assert rep.trial_preview is not None
    assert sum(1 for en, _ in rep.notices if "dark foreground darkened" in en) == 1


def test_explicit_brighten_roi_backlit_foreground_controls_and_no_duplicate_notice():
    from photocoach.coach import CoachRequest
    from photocoach.coach_actions import CoachAction
    from photocoach.coach_agent import AgentPlan, Finding, VerificationCheck, evaluate_trial_candidate
    from photocoach.composition import Composition

    base_ev, before, mixed_raw, _render_fn = _r16_backlit_fixture()
    mixed_acts = resolve_actions(mixed_raw, base_ev, (200, 200))
    clean_acts = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.50}], base_ev, (200, 200))
    crop_acts = (
        CoachAction(
            id="crop-change",
            label="Crop",
            parameter="composition",
            new_value=Composition(crop=(0.1, 0.0, 1.0, 1.0)),
            changes=(("composition", Composition(crop=(0.1, 0.0, 1.0, 1.0))),),
        ),
    )
    plan_grid = AgentPlan(
        "recommend", "Brighten ROI.",
        (Finding("center", "Mixed.", "Lift.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "increase", "Lift center."),),
        "Unit test.",
    )
    plan_vis = AgentPlan(
        "recommend", "Brighten ROI.",
        (Finding("center", "Mixed.", "Lift.", "technical", "high"),),
        (VerificationCheck("center", "visual", "visual", "Inspect visually."),),
        "Unit test.",
    )

    def _req(question: str, roi: tuple[float, float, float, float] | None = (0.0, 0.0, 1.0, 1.0)):
        return CoachRequest(
            request_id="r16-ctrl",
            photo_id="p",
            session_id="s",
            state_version=0,
            before_state_version=0,
            pipeline_version="phase1-sdr-srgb-v15",
            goal="",
            question=question,
            parameters=base_ev.to_dict(),
            before_parameters=base_ev.to_dict(),
            recent_operations=(),
            current_preview=before,
            before_preview=before,
            source_size=(200, 200),
            roi=roi,
        )

    # Matching grid check + explicit brighten emits exactly ONE foreground conflict & notice.
    g_rep, g_delta = evaluate_trial_candidate(_req("Brighten the selected region."), plan_grid, mixed_acts, _render_fn)
    assert g_rep.can_apply is False
    assert g_delta["failed_checks"] == ["selected_region_foreground_direction"]
    assert sum(1 for en, _ in g_rep.notices if "dark foreground darkened" in en) == 1

    # Grid increase + explicit darken preserves pre-existing foreground diagnostic alongside requested direction.
    d_rep, d_delta = evaluate_trial_candidate(_req("Darken the selected region."), plan_grid, mixed_acts, _render_fn)
    assert d_rep.can_apply is False
    assert d_rep.foreground_conflict is not None
    assert d_delta["failed_checks"] == [
        "selected_region_foreground_direction",
        "selected_region_requested_direction",
    ]
    assert sum(1 for en, _ in d_rep.notices if "dark foreground darkened" in en) == 1

    # Positive/override/non-explicit/no-ROI/unaligned controls remain clean.
    for label, req, plan, acts in (
        ("uniform_brighten", _req("Brighten the selected region."), plan_vis, clean_acts),
        ("silhouette_override", _req("Brighten the selected region. Keep the silhouette."), plan_vis, mixed_acts),
        ("non_explicit_visual", _req("Lift the subject."), plan_vis, mixed_acts),
        ("no_roi", _req("Brighten the selected region.", roi=None), plan_vis, mixed_acts),
        ("crop_unaligned", _req("Brighten the selected region."), plan_vis, crop_acts),
    ):
        c_rep, _ = evaluate_trial_candidate(req, plan, acts, _render_fn)
        assert c_rep.can_apply is True and c_rep.foreground_conflict is None, label


def _r17_color_mixer_fixture():
    import numpy as np
    from photocoach.adjustments import render_photo
    from photocoach.coach import build_request
    from photocoach.imaging import quantize_srgb
    from photocoach.state import EditValues, StateStore

    yy = np.linspace(0.0, 1.0, 64, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, 96, dtype=np.float32)[None, :]
    lin = np.empty((64, 96, 3), dtype=np.float32)
    sky = yy < 0.55
    lin[..., 0] = np.where(sky, 0.08 + 0.06 * yy, 0.16 + 0.06 * (1.0 - xx))
    lin[..., 1] = np.where(sky, 0.19 + 0.10 * yy, 0.16 + 0.06 * (1.0 - xx))
    lin[..., 2] = np.where(sky, 0.42 + 0.18 * (1.0 - yy), 0.16 + 0.06 * (1.0 - xx))

    base = EditValues(base_rendering="natural_v1")

    def render_u8(ev: EditValues) -> np.ndarray:
        return quantize_srgb(render_photo(lin, ev, workers=1))

    before = render_u8(base)
    store = StateStore()
    store.activate("C:/synthetic/r17_sky.arw", "a" * 64, base_rendering="natural_v1")
    st = store.current
    assert st is not None
    req = build_request(st, st, (), before, before, "Balance sky color and exposure.")
    return base, st, req, render_u8


@pytest.mark.parametrize(
    "axis,first_val,second_val",
    [
        ("saturation", 30, 32),
        ("lightness", -20, -22),
    ],
)
def test_color_mixer_sat_lightness_distance_scale_and_trial_near_duplicate(axis, first_val, second_val):
    import math
    from photocoach.agent_tools import ToolCall, ToolContext, build_default_tool_registry
    from photocoach.coach_agent import NEAR_DUPLICATE_DISTANCE, candidate_edit_distance

    _base, st, req, render_u8 = _r17_color_mixer_fixture()
    registry = build_default_tool_registry(include_trial=True)
    ctx = ToolContext(request=req, state=st, render_trial=render_u8, max_trials=6)
    wf = {
        "version": 1,
        "decision": "recommend",
        "objective": f"Tune blue {axis}",
        "findings": [
            {
                "region": "whole",
                "observation": "Blue sky can be refined slightly.",
                "interpretation": "Compare subtle Color Mixer variants.",
                "category": "technical",
                "confidence": "high",
            }
        ],
        "checks": [
            {
                "region": "whole",
                "metric": "visual",
                "direction": "visual",
                "expectation": "Inspect sky tone visually.",
            }
        ],
        "uncertainty": "Reduced SDR preview only.",
    }
    param = f"color_mixer.blue.{axis}"
    r1 = registry.execute(
        ToolCall("t1", "propose_and_preview_trial", {"actions": [{"operation": "set", "parameter": param, "value": first_val}], "workflow": wf}),
        ctx,
    )
    r2 = registry.execute(
        ToolCall("t2", "propose_and_preview_trial", {"actions": [{"operation": "set", "parameter": param, "value": second_val}], "workflow": wf}),
        ctx,
    )
    assert r1.ok and r2.ok
    c1, c2 = ctx.trial_ledger.candidates
    expected_dist = round(math.sqrt(((abs(second_val - first_val) / 50.0) ** 2) / 8.0), 4)
    dist = candidate_edit_distance(c1, c2)
    assert dist == expected_dist
    assert 0.0 < dist < NEAR_DUPLICATE_DISTANCE
    assert r2.payload["comparison"]["near_duplicate_of"] == 1
    assert r2.payload["reflexion"]["near_duplicate_of"] == 1
    # Tied clean candidates rank the newer trial (#2) first, so #1 is marked near-duplicate of #2.
    summary_by_idx = {row["trial_index"]: row for row in ctx.trial_ledger.to_summary_list()}
    assert summary_by_idx[1]["near_duplicate_of"] == 2
    assert "near_duplicate_of" not in summary_by_idx[2]


def test_color_mixer_diversity_ranking_eviction_and_controls():
    import math
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import (
        AgentPlan,
        AgentReport,
        CheckResult,
        Finding,
        NEAR_DUPLICATE_DISTANCE,
        TrialCandidate,
        TrialLedger,
        TrialScore,
        VerificationCheck,
        candidate_edit_distance,
        rank_diverse_candidates,
    )

    base, _st, _req, _render_u8 = _r17_color_mixer_fixture()
    plan = AgentPlan(
        "recommend",
        "Explore options",
        (Finding("whole", "Sky adjustment.", "Explore diversity.", "technical", "high"),),
        (VerificationCheck("whole", "visual", "visual", "Inspect visually."),),
        "Unit test.",
    )
    vis = CheckResult(plan.checks[0], None, None, "visual")

    def _cand(idx: int, items: list[dict], total: float) -> TrialCandidate:
        acts = resolve_actions(items, base, (96, 64))
        rep = AgentReport("review", True, checks=(vis,))
        sc = TrialScore(total, 80.0, 0.0, 0.0, total - 80.0, 1, 1, 0, 0)
        return TrialCandidate(idx, acts, plan, rep, {}, sc, action_label=f"T{idx}", rendered=True)

    c_sat30 = _cand(1, [{"operation": "set", "parameter": "color_mixer.blue.saturation", "value": 30}], 90.0)
    c_sat32 = _cand(2, [{"operation": "set", "parameter": "color_mixer.blue.saturation", "value": 32}], 89.5)
    c_exp = _cand(3, [{"operation": "set", "parameter": "exposure_ev", "value": 0.35}], 84.0)

    ranked = rank_diverse_candidates((c_sat30, c_sat32, c_exp))
    assert [c.trial_index for c in ranked] == [1, 3, 2]

    ledger = TrialLedger()
    ledger.record(c_sat30)
    ledger.record(c_exp)
    for i in range(10, 17):
        s_val = 30.0 + 0.5 * (i - 9)
        ledger.record(_cand(i, [{"operation": "set", "parameter": "color_mixer.blue.saturation", "value": s_val}], 89.5 - 0.1 * (i - 9)))
    kept = {c.trial_index for c in ledger.candidates}
    assert 1 in kept and 3 in kept and 16 in kept and len(ledger) == 8

    # Large ColorMixer deltas remain distinct and unclamped; other controls keep exact distances.
    c_sat100 = _cand(4, [{"operation": "set", "parameter": "color_mixer.blue.saturation", "value": 100}], 85.0)
    c_lit100 = _cand(5, [{"operation": "set", "parameter": "color_mixer.blue.lightness", "value": 100}], 85.0)
    d_sat70 = candidate_edit_distance(c_sat30, c_sat100)
    d_cross = candidate_edit_distance(c_sat30, c_lit100)
    assert d_sat70 == round(math.sqrt(((70.0 / 50.0) ** 2) / 8.0), 4)
    assert d_cross == round(math.sqrt(((30.0 / 50.0) ** 2 + (100.0 / 50.0) ** 2) / 8.0), 4)
    assert d_sat70 >= NEAR_DUPLICATE_DISTANCE and d_cross >= NEAR_DUPLICATE_DISTANCE

    c_hue10 = _cand(6, [{"operation": "set", "parameter": "color_mixer.blue.hue", "value": 10}], 85.0)
    c_hue12 = _cand(7, [{"operation": "set", "parameter": "color_mixer.blue.hue", "value": 12}], 85.0)
    assert candidate_edit_distance(c_hue10, c_hue12) == round(math.sqrt(((2.0 / 30.0) ** 2) / 8.0), 4)

    c_cg1 = _cand(8, [{"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.10}], 85.0)
    c_cg2 = _cand(9, [{"operation": "set", "parameter": "color_grading.midtones.saturation", "value": 0.12}], 85.0)
    assert candidate_edit_distance(c_cg1, c_cg2) == 0.04

    c_e1 = _cand(10, [{"operation": "set", "parameter": "exposure_ev", "value": 0.30}], 85.0)
    c_e2 = _cand(11, [{"operation": "set", "parameter": "exposure_ev", "value": 0.32}], 85.0)
    assert candidate_edit_distance(c_e1, c_e2) == 0.01

    # Single-band 11-point vs 12-point delta straddles NEAR_DUPLICATE_DISTANCE (0.08).
    c_s41 = _cand(12, [{"operation": "set", "parameter": "color_mixer.blue.saturation", "value": 41}], 85.0)
    c_s42 = _cand(13, [{"operation": "set", "parameter": "color_mixer.blue.saturation", "value": 42}], 85.0)
    d_11 = candidate_edit_distance(c_sat30, c_s41)
    d_12 = candidate_edit_distance(c_sat30, c_s42)
    assert d_11 == round(math.sqrt(((11.0 / 50.0) ** 2) / 8.0), 4)
    assert d_12 == round(math.sqrt(((12.0 / 50.0) ** 2) / 8.0), 4)
    assert d_11 < NEAR_DUPLICATE_DISTANCE <= d_12
