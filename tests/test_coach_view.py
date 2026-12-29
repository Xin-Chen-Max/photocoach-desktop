"""Coach navigation is local; older advice is labeled and never crosses photos."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from photocoach import api_coach
from photocoach.api_coach import ApiConfig, GEMINI_ENDPOINT
from photocoach.app import MainWindow
from photocoach.budget import SessionBudget
from photocoach.coach import CoachFeedback
from photocoach.coach_ui import ApiSettingsDialog, budget_text
from photocoach.coach_view import (
    CoachOutput,
    CoachResponsePanel,
    _display_text,
    agent_trace_summary,
    format_agent_step_line,
    format_live_agent_step,
    related_control,
    usage_summary,
)
from photocoach.settings import ApiSettings, SettingsStore


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Presentation tests must not contact a provider")
    monkeypatch.setattr(api_coach, "_https_transport", forbidden)


class NoVault:
    def read(self, *args):
        pytest.fail("Presentation must not read saved secrets")

    write = delete = read


def feedback(**changes):
    return replace(CoachFeedback("photo-a", "session-a", 2, "No changes yet.",
        "Parameters are neutral.", "Increase exposure slightly.", "Stop when rock texture looks natural.",
        ("Observed: Dark rocks.", "Inference: Possibly underexposed.", "Preference: Natural light."),
        "AI · example-model"), **changes)


def test_feedback_priority_disclosure_and_safe_text(application):
    output = CoachOutput()
    payload = '<img src="https://example.invalid/tracker.png"><a href="https://example.invalid">Click</a>'
    output.show_feedback(feedback(next_step_or_stop=payload))
    text = output.toPlainText()
    assert text.index("Suggestion") < text.index("Check after editing")
    assert "No changes yet." not in text and "Parameters are neutral." not in text
    assert payload in text  # Provider markup is literal text, never an image or link.
    assert "tracker.png&quot;" in output.toHtml()
    assert '<img src="https://example.invalid' not in output.toHtml()
    assert "Observed: Dark rocks." not in text
    output.anchorClicked.emit(QUrl("https://example.invalid"))
    assert not output.evidence_expanded
    output.anchorClicked.emit(QUrl("photocoach:evidence"))
    assert output.evidence_expanded
    text = output.toPlainText()
    assert text.index("Parameters are neutral.") < text.index("No changes yet.")
    assert all(item in output.toPlainText() for item in feedback().evidence)
    output.anchorClicked.emit(QUrl("photocoach:evidence"))
    assert "Observed: Dark rocks." not in output.toPlainText()
    output.deleteLater()


def test_direct_answer_and_original_question_are_visible_and_escaped(application):
    output = CoachOutput()
    question = '具体怎么调整rgb？ <img src="https://example.invalid/question">'
    answer = '先区分 RGB 总曲线和白平衡增益。\n<img src="https://example.invalid/answer">是文本。'
    steps = "1. 在 RGB curve 双击添加控制点。\n2. 拖动中间点；用 Undo 比较。"
    output.set_question_draft(question)
    output.show_feedback(feedback(question=question, answer=answer, next_step_or_stop=steps))
    text = output.toPlainText()
    assert text.index(question) < text.index(answer) < text.index("Suggestion")
    assert steps in text and "Evidence and reasoning" in text
    assert "Parameters are neutral." not in text and not output.evidence_expanded
    assert '<img src="https://example.invalid' not in output.toHtml()
    output.set_question_draft("接下来怎么做？")
    text = output.toPlainText()
    assert "Edit or question changed." in text and question in text
    assert "接下来怎么做" not in text  # Keep the request's question, not the new draft, beside this answer.
    output.set_question_draft(question)
    assert "Edit or question changed." in output.toPlainText()
    output.deleteLater()


def test_question_edit_keeps_reply_as_labeled_reference_without_editing_or_sending(application, tmp_path):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    state = window.store.activate(Path("synthetic.ARW"), "photo-a")
    window._set_controls(True)
    window.question.setText("How should I use RGB curve?")
    window.coach_text.show_feedback(feedback(photo_id=state.photo_id, session_id=state.session_id,
        state_version=state.revision, question=window.question.text(), answer="Use the shared tonal curve."))
    events = list(window.store.events)
    token = window._coach_generation
    window.question.setText("具体怎么调整rgb？")
    assert window.store.current is state and window.store.events == events
    assert window._coach_generation > token
    assert "Edit or question changed." in window.coach_text.toPlainText()
    assert "How should I use RGB curve?" in window.coach_text.toPlainText()
    assert "changed" in window.coach_text.toPlainText()
    assert window.api_budget.attempts == 0
    window.close()
    window.deleteLater()


def test_status_and_new_response_clear_previous_evidence(application):
    output = CoachOutput()
    available = []
    output.feedbackAvailable.connect(available.append)
    output.show_feedback(feedback())
    output.anchorClicked.emit(QUrl("photocoach:evidence"))
    output.setPlainText("The edit changed. Analyze again when ready.")
    output.anchorClicked.emit(QUrl("photocoach:evidence"))
    assert not output.evidence_expanded
    assert output.toPlainText() == "The edit changed. Analyze again when ready."
    assert available == [True, False]
    output.show_feedback(feedback(evidence=("Observed: New photo.",)))
    output.anchorClicked.emit(QUrl("photocoach:evidence"))
    assert "New photo" in output.toPlainText()
    assert "Dark rocks" not in output.toPlainText()
    output.deleteLater()


def test_bottom_coach_navigation_does_not_change_edits_or_send(application, tmp_path):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    window.store.activate(Path("synthetic.ARW"), "photo-a")
    state, events = window.store.current, list(window.store.events)
    window.tabs.setCurrentIndex(1)  # History can be open without hiding the coach.
    assert window.tabs.count() == 2 and window.tabs.tabText(1) == "History"
    assert window.coach_details.isHidden()
    window.api_settings = ApiSettings(ApiConfig(GEMINI_ENDPOINT, "gemini-example", "gemini"), {}, key_source="saved")
    window.coach_mode.setCurrentIndex(1)
    window._update_coach_status()
    assert "gemini-example" in window.coach_connection.text()
    assert "Saved key selected" in window.coach_connection.text()
    assert window.coach_connection.textFormat() == Qt.TextFormat.PlainText
    window.coach_text.show_feedback(feedback())
    window.coach_usage_action.trigger()
    assert not window.coach_details.isHidden()
    window.coach_text.anchorClicked.emit(QUrl("photocoach:locate/exposure_ev"))
    assert window.tabs.currentIndex() == 0
    assert window.exposure_label.property("coachTarget") is True
    assert window.store.current == state and window.store.events == events
    assert window.api_budget.attempts == 0 and window._network_active is None
    window._invalidate_coach("Photo changed.")
    assert window.exposure_label.property("coachTarget") is False
    assert window.coach_text.toPlainText() == "Photo changed."
    window._close_approved = True
    window.close()
    window.deleteLater()


def test_collapse_restores_dragged_height_and_keeps_editing_visible(application, tmp_path):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    window.store.activate(tmp_path / "synthetic.ARW", "dock-resize")
    window._set_controls(True)
    window.show()
    application.processEvents()
    assert window.coach_body.isHidden()
    assert window.coach_collapse.text() == "Open coach"
    window.coach_collapse.click()
    application.processEvents()
    assert window.coach_text.isVisible() and window.exposure_slider.isVisible()
    total = sum(window.workspace_splitter.sizes())
    window.workspace_splitter.setSizes([total - 320, 320])
    application.processEvents()
    before = window.workspace_splitter.sizes()
    window.coach_collapse.click()
    application.processEvents()
    assert window.coach_body.isHidden()
    assert window.coach_panel.isHidden()
    assert window.workspace_splitter.sizes()[0] > before[0]
    window.coach_text.show_feedback(feedback(next_step_or_stop="1. Increase exposure slightly.\n2. Compare with Undo."))
    application.processEvents()
    assert "Increase exposure" in window.coach_text.toPlainText()
    assert "New reply" in window.coach_collapse.text()
    assert "\n" not in window.coach_summary.toolTip()
    assert window.coach_panel.isHidden()
    assert window.coach_body.isHidden()  # New feedback does not defeat the user's photo space choice.
    assert "New reply" in window.coach_collapse.text()
    window.coach_collapse.click()
    application.processEvents()
    assert window.coach_text.isVisible() and window.exposure_slider.isVisible()
    assert abs(window.workspace_splitter.sizes()[1] - before[1]) <= 4
    assert window.api_budget.attempts == 0 and not window.coach.paused
    window.close()
    window.deleteLater()


def test_reply_keeps_expanded_height_and_question_cursor(application, tmp_path):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    window.store.activate(Path("synthetic.ARW"), "photo-a")
    window._set_controls(True)
    window.show()
    window.coach_collapse.click()
    window.goal.setText("Natural light")
    window.question.setText("How should I adjust RGB?")
    window.question.setFocus()
    cursor = window.question.textCursor()
    cursor.setPosition(8)
    window.question.setTextCursor(cursor)
    application.processEvents()
    sizes = window.workspace_splitter.sizes()
    window.coach_text.show_feedback(feedback())
    application.processEvents()
    assert window.question.hasFocus() and window.question.textCursor().position() == 8
    assert window.workspace_splitter.sizes() == sizes
    window.coach_collapse.click()
    window.coach_collapse.click()
    assert window.goal.text() == "Natural light"
    assert window.question.text() == "How should I adjust RGB?"
    assert window.coach_text._feedback is not None
    window._close_approved = True
    window.close()
    window.deleteLater()


def test_completed_advice_survives_edit_as_reference_but_not_photo_or_session_change(application, tmp_path):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    state = window.store.activate(Path("synthetic.ARW"), "photo-a")
    window._set_controls(True)
    window.coach_text.show_feedback(feedback(photo_id=state.photo_id, session_id=state.session_id, state_version=0))
    window.change_exposure(25)
    window._render_timer.stop()
    text = window.coach_text.toPlainText()
    assert "Increase exposure" in text and "Stop when rock texture" in text
    assert "Edit or question changed." in text
    assert "Current edit is v1" in window.coach_text.response_text()
    assert "not been rechecked" in window.coach_text.response_text()
    assert window.store.current.exposure_ev == .25
    assert window.coach_text.reference_revision == 1
    window.undo()
    window._render_timer.stop()
    assert window.store.current.exposure_ev == 0
    assert window.coach_text.reference_revision == 2
    window.store.activate(Path("synthetic.ARW"), "photo-a")  # Same bytes, new session.
    window._after_edit()
    window._render_timer.stop()
    assert "Increase exposure" not in window.coach_text.toPlainText()
    state = window.store.current
    window.coach_text.show_feedback(feedback(photo_id=state.photo_id, session_id=state.session_id, state_version=state.revision))
    window.store.activate(Path("other.ARW"), "photo-b")
    window._after_edit()
    window._render_timer.stop()
    assert "Increase exposure" not in window.coach_text.toPlainText()
    window._close_approved = True
    window.close()
    window.deleteLater()


@pytest.mark.parametrize("suggestion,control", [
    ("Increase exposure_ev slightly.", "exposure_ev"), ("Compare the white balance.", "white_balance"),
    ("Reduce saturation.", "saturation"), ("Try a little contrast.", "contrast"),
    ("Lower the RGB curve black endpoint.", "rgb_curve"),
    ("Try exposure and contrast.", None), ("Stop; this already fits your goal.", None),
    ("Try sharpening.", None),
    ("在 RGB 曲线中添加一个点。", "rgb_curve"), ("稍微增加曝光。", "exposure_ev"),
    ("调整白平衡。", "white_balance"), ("增加对比度和饱和度。", None),
])
def test_related_control_is_a_limited_unambiguous_navigation_hint(suggestion, control):
    assert related_control(suggestion) == control


def test_location_links_only_emit_the_referenced_control(application):
    output = CoachOutput()
    emitted = []
    summaries = []
    output.locateRequested.connect(emitted.append)
    output.summaryChanged.connect(summaries.append)
    output.show_feedback(feedback(next_step_or_stop="Increase exposure_ev slightly."))
    assert "Increase Exposure slightly" in output.toPlainText()
    assert summaries == ["State v2 · Increase Exposure slightly."]
    output.anchorClicked.emit(QUrl("photocoach:locate/saturation"))
    output.anchorClicked.emit(QUrl("https://example.invalid"))
    assert not emitted
    output.anchorClicked.emit(QUrl("photocoach:locate/exposure_ev"))
    assert emitted == ["exposure_ev"]
    output.setPlainText("Photo changed.")
    output.anchorClicked.emit(QUrl("photocoach:locate/exposure_ev"))
    assert emitted == ["exposure_ev"]
    output.deleteLater()


def test_reader_is_modeless_retains_size_and_follows_question_and_state(application):
    panel = CoachResponsePanel()
    assert not panel.reader_button.isEnabled() and not panel.copy_button.isEnabled()
    panel.open_reader()
    assert panel.reader.isHidden()
    question = "How should I adjust the curve?"
    panel.output.set_question_draft(question)
    panel.output.show_feedback(feedback(question=question, answer="Lift one midtone point."))
    panel.reader_button.trigger()
    application.processEvents()
    assert panel.reader.isVisible() and not panel.reader.isModal()
    assert "Lift one midtone point." in panel.reader_output.toPlainText()
    panel.reader.resize(520, 420)
    panel.reader.hide()
    panel.reader_button.trigger()
    assert panel.reader.size().width() == 520 and panel.reader.size().height() == 420
    panel.output.keep_as_reference("photo-a", "session-a", 3)
    panel.output.set_question_draft("A new question")
    assert "Edit or question changed." in panel.reader_output.toPlainText()
    assert "Edit or question changed." in panel.reader_output.toPlainText()
    assert question in panel.reader_output.toPlainText()
    panel.output.setPlainText("Photo changed. Ask about the current edit.")
    assert panel.reader_output.toPlainText() == "Photo changed. Ask about the current edit."
    assert not panel.copy_button.isEnabled() and not panel.reader_copy.isEnabled()
    panel.reader.close()
    panel.deleteLater()


def test_reader_disclosure_scroll_and_navigation_are_local(application):
    panel = CoachResponsePanel()
    try:
        panel.output.show_feedback(feedback(answer="A long answer. " * 300, next_step_or_stop="Use the RGB curve."))
        panel.reader_button.trigger()
        application.processEvents()
        panel.reader_sections[2].click()
        assert panel.reader_output.verticalScrollBar().value() > 0
        panel.reader_output.anchorClicked.emit(QUrl("photocoach:evidence"))
        assert panel.reader_output.evidence_expanded and not panel.output.evidence_expanded
        assert "Observed: Dark rocks." in panel.reader_output.toPlainText()
        scrollbar = panel.reader_output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum() // 2)
        position = scrollbar.value()
        panel.output.keep_as_reference("photo-a", "session-a", 8)
        assert panel.reader_output.evidence_expanded and scrollbar.value() == position
        controls = []
        panel.locateRequested.connect(controls.append)
        panel.reader_output.anchorClicked.emit(QUrl("https://example.invalid"))
        panel.reader_output.anchorClicked.emit(QUrl("photocoach:locate/saturation"))
        assert controls == [] and panel.reader.isVisible()
        panel.reader_output.anchorClicked.emit(QUrl("photocoach:locate/rgb_curve"))
        assert controls == ["rgb_curve"] and panel.reader.isHidden()
        panel.output.show_feedback(feedback(answer="New response."))
        panel.reader_button.trigger()
        assert "New response." in panel.reader_output.toPlainText()
        assert not panel.reader_output.evidence_expanded
        assert panel.reader_output.verticalScrollBar().value() == 0
    finally:
        panel.reader.close()
        panel.close()
        panel.deleteLater()
    application.processEvents()


def test_hidden_reader_does_not_relayout_during_edits(application, monkeypatch):
    panel = CoachResponsePanel()
    renders = []
    original = panel.reader_output._render_feedback
    monkeypatch.setattr(panel.reader_output, "_render_feedback", lambda: (renders.append(True), original()))
    panel.output.show_feedback(feedback())
    for revision in range(3, 13):
        panel.output.keep_as_reference("photo-a", "session-a", revision)
    assert not renders
    panel.open_reader()
    assert renders and "Current edit is v12" in panel.reader_output.response_text()
    panel.reader.close()
    panel.deleteLater()


def test_closing_main_window_closes_its_reader(application, tmp_path):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    window.show()
    window.coach_text.show_feedback(feedback())
    window.coach_response.open_reader()
    application.processEvents()
    assert window.coach_response.reader.isVisible()
    window._close_approved = True
    window.close()
    application.processEvents()
    assert not window.coach_response.reader.isVisible()
    window.deleteLater()


def test_copy_includes_bound_question_hidden_evidence_and_reference_warning(application, monkeypatch):
    panel = CoachResponsePanel()
    copies = []
    class Clipboard:
        setText = staticmethod(copies.append)
    monkeypatch.setattr(QApplication, "clipboard", lambda: Clipboard())
    panel.output.set_question_draft("Original question")
    panel.output.show_feedback(feedback(question="Original question", answer='<img src="https://example.invalid">'))
    panel.output.keep_as_reference("photo-a", "session-a", 9)
    panel.output.set_question_draft("New draft")
    panel.copy_button.trigger()
    assert len(copies) == 1
    assert "Current edit is v9" in copies[0] and "Edit or question changed." in copies[0]
    assert "Question sent: Original question" in copies[0] and "New draft" not in copies[0]
    assert "Observed: Dark rocks." in copies[0] and "WHAT CHANGED" in copies[0]
    assert '<img src="https://example.invalid">' in copies[0]  # Literal clipboard text.
    assert not panel.output.evidence_expanded
    assert panel.copy_button.text() == "Copied"
    panel.output.keep_as_reference("photo-a", "session-a", 10)
    assert panel.copy_button.text() == "Copy response"
    panel.output.setPlainText("Photo changed.")
    panel.copy_response()
    assert len(copies) == 1
    panel.deleteLater()


def test_reader_navigation_and_question_shortcut_do_not_edit_or_send(application, tmp_path, monkeypatch):
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    state = window.store.activate(Path("synthetic.ARW"), "photo-a")
    window._set_controls(True)
    monkeypatch.setattr(window, "request_preview", lambda: None)
    window.show()
    window.coach_collapse.click()
    window.goal.setText("Natural light")
    window.question.setText("My original draft")
    application.processEvents()
    events = list(window.store.events)
    size = window.workspace_splitter.sizes()
    window.coach_question_actions[1].trigger()
    assert "shared RGB curve" in window.question.text() and window.question.hasFocus()
    QTest.keyClick(window.question, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.question.text() == "My original draft"
    window.coach_text.show_feedback(feedback(photo_id=state.photo_id, session_id=state.session_id,
        state_version=state.revision, next_step_or_stop="Use the RGB curve."))
    window.coach_response.reader_button.trigger()
    application.processEvents()
    assert window.workspace_splitter.sizes() == size
    window.coach_response.reader_output.anchorClicked.emit(QUrl("photocoach:locate/rgb_curve"))
    application.processEvents()
    assert window.curve_section.toggle.isChecked() and window.tabs.currentIndex() == 0
    assert window.goal.text() == "Natural light"
    assert window.store.current is state and window.store.events == events
    assert window.api_budget.attempts == window.coach.calls == 0
    window._invalidate_coach("Photo changed.")
    assert window.coach_response.reader_output.toPlainText() == "Photo changed."
    window._close_approved = True
    window.close()
    window.deleteLater()


def test_success_without_prices_is_unknown_cost_not_failed():
    budget = SessionBudget(call_limit=5)
    ticket = budget.reserve()
    budget.settle(ticket, input_tokens=100, output_tokens=20, success=True)
    assert "1/5" in usage_summary(budget, 0, True)
    assert "Cost unknown" in usage_summary(budget, 0, True)
    text = budget_text(budget)
    assert "Requests with unknown cost: 1" in text
    assert "including successful requests without pricing" in text
    assert "Unresolved attempts" not in text


def test_wrong_official_provider_is_blocked_before_saving(application, tmp_path, monkeypatch):
    storage = SettingsStore(tmp_path / "settings.json")
    dialog = ApiSettingsDialog(None, None, SessionBudget(), settings_store=storage, credentials=NoVault())
    dialog.model.setText("gemini-example")
    assert not dialog.connection_issue.isHidden()
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: messages.append(text))
    dialog.validate_and_accept()
    assert messages and "pointing to OpenAI" in messages[0]
    assert dialog.result_settings is None and storage.load() is None
    dialog.protocol.setCurrentIndex(dialog.protocol.findData("gemini"))
    assert dialog.connection_issue.isHidden()
    assert dialog.endpoint.text() == GEMINI_ENDPOINT
    dialog.reject()
    dialog.deleteLater()


def test_connection_details_keep_custom_provider_and_values(application, tmp_path):
    config = ApiConfig("https://example.invalid/v1/chat/completions", "gemini-example", "chat_completions", timeout_seconds=75)
    settings = ApiSettings(config, {"call_limit": 3}, api_key="fake-test-key")
    storage = SettingsStore(tmp_path / "settings.json")
    dialog = ApiSettingsDialog(None, settings, SessionBudget(), settings_store=storage, credentials=NoVault())
    assert dialog.connection_details.isHidden() and dialog.connection_issue.isHidden()
    dialog.connection_details_button.click()
    assert not dialog.connection_details.isHidden()
    dialog.connection_details_button.click()
    dialog.validate_and_accept()
    assert dialog.result_settings.config == config
    assert dialog.result_settings.budget_settings["call_limit"] == 3
    assert dialog.result_settings.api_key == "fake-test-key"
    dialog.deleteLater()


def test_switching_known_interfaces_updates_default_endpoint_only(application, tmp_path):
    dialog = ApiSettingsDialog(None, None, SessionBudget(),
        settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    dialog.protocol.setCurrentIndex(dialog.protocol.findData("chat_completions"))
    assert dialog.endpoint.text() == "https://api.openai.com/v1/chat/completions"
    dialog.protocol.setCurrentIndex(dialog.protocol.findData("responses"))
    assert dialog.endpoint.text() == "https://api.openai.com/v1/responses"
    dialog.endpoint.setText("https://example.invalid/custom")
    dialog.protocol.setCurrentIndex(dialog.protocol.findData("chat_completions"))
    assert dialog.endpoint.text() == "https://example.invalid/custom"
    dialog.reject()
    dialog.deleteLater()


def test_display_text_collapses_duplicate_control_labels_and_keeps_notes():
    assert _display_text("Drag Exposure (exposure_ev) up to +2.20 EV") == "Drag Exposure up to +2.20 EV"
    assert _display_text("Drag Exposure (Exposure) up to +2.20 EV") == "Drag Exposure up to +2.20 EV"
    assert _display_text("Check White balance (white_balance) warmth") == "Check White balance warmth"
    assert _display_text("Use RGB curve (RGB curve) gently") == "Use RGB curve gently"
    assert _display_text("Adjust Exposure (about +0.3 EV)") == "Adjust Exposure (about +0.3 EV)"


def test_agent_v2_badge_visible_in_coach_output_and_trial_dialog(application):
    import numpy as np
    from photocoach.agent_runtime import TraceSpan
    from photocoach.coach_agent import AgentPlan, AgentReport, Finding

    spans = (
        TraceSpan(0, "observe", "context_ready", 0.0, 2.0, "ok"),
        TraceSpan(1, "reason", "turn_1_tool_plan", 2.0, 120.0, "ok"),
        TraceSpan(2, "tool_call", "inspect_region_100pct", 122.0, 45.0, "ok"),
        TraceSpan(3, "reason", "turn_2_tool_plan", 167.0, 110.0, "ok"),
        TraceSpan(4, "trial_render", "propose_and_preview_trial", 277.0, 35.0, "ok"),
        TraceSpan(5, "reflect", "trial_1_check", 312.0, 1.0, "blocked"),
        TraceSpan(6, "reason", "turn_3_tool_plan", 313.0, 115.0, "ok"),
        TraceSpan(7, "trial_render", "propose_and_preview_trial", 428.0, 32.0, "ok"),
        TraceSpan(8, "reflect", "trial_2_check", 460.0, 1.0, "ok"),
        TraceSpan(9, "reason", "turn_4_final", 461.0, 95.0, "ok"),
        TraceSpan(10, "finalize", "ready_for_user", 556.0, 1.0, "ok"),
    )
    summary_en = agent_trace_summary(spans, zh=False)
    assert "Agent v2" in summary_en and "repaired" in summary_en
    assert agent_trace_summary((), zh=False) == ""

    preview = np.full((32, 48, 3), 90, dtype=np.uint8)
    plan = AgentPlan(
        "recommend", "Lift underexposed seals carefully.",
        (Finding("center", "Midtones are dim.", "Lift exposure safely.", "technical", "medium"),),
        (), "Noise increases when lifting shadows.",
    )
    report = AgentReport("review", True, (), (("Trial checked.", "试调已校验。"),), ("observe", "trial"), preview, preview)

    panel = CoachResponsePanel()
    panel.output.show_feedback(feedback(
        next_step_or_stop="1. Drag Exposure (exposure_ev) up to +2.20 EV.",
        agent_plan=plan,
        agent_report=report,
        agent_trace=spans,
    ))
    text_en = panel.output.toPlainText()
    assert not panel.output.evidence_expanded
    assert "Agent v2" in text_en
    assert text_en.index("Agent v2") < text_en.index("Suggestion")
    assert "Drag Exposure up to +2.20 EV" in text_en
    assert "Exposure (Exposure)" not in text_en

    panel.open_trial()
    assert "Agent v2" in panel.trial_report.toPlainText()

    panel.set_language("zh")
    text_zh = panel.output.toPlainText()
    assert "智能体 v2" in text_zh and "已自修复" in text_zh
    assert "智能体 v2" in panel.trial_report.toPlainText()

    panel.output.show_feedback(feedback(agent_trace=()))
    assert "Agent v2" not in panel.output.toPlainText()
    panel.trial.hide()
    panel.deleteLater()


def test_agent_trace_tree_collapses_and_expands_on_click_in_en_and_zh(application):
    from photocoach.agent_runtime import TraceSpan

    spans = (
        TraceSpan(0, "observe", "context_ready", 0.0, 2.0, "ok", detail={"tools": 6}),
        TraceSpan(1, "reason", "turn_1_tool_plan", 2.0, 120.0, "ok", detail={"calls": ["inspect_region_100pct"]}),
        TraceSpan(2, "tool_call", "inspect_region_100pct", 122.0, 45.0, "ok", detail={"x_norm": 0.48, "y_norm": 0.52}),
        TraceSpan(3, "reason", "turn_2_tool_plan", 167.0, 110.0, "ok", detail={"calls": ["propose_and_preview_trial"]}),
        TraceSpan(4, "trial_render", "propose_and_preview_trial", 277.0, 35.0, "ok", detail={"params": ["exposure_ev", "shadows"]}),
        TraceSpan(5, "reflect", "trial_1_check", 312.0, 1.0, "ok", detail={"passed": True, "needs_repair": False}),
        TraceSpan(6, "reason", "turn_3_final", 313.0, 95.0, "ok"),
        TraceSpan(7, "finalize", "ready_for_user", 408.0, 2.0, "ok"),
    )
    assert "Inspected 100% native RAW crop at (0.48, 0.52)" in format_agent_step_line(spans[2], zh=False)
    assert "查验 100% 原生局部细节 (0.48, 0.52)" in format_agent_step_line(spans[2], zh=True)

    panel = CoachResponsePanel()
    panel.output.show_feedback(feedback(agent_trace=spans))
    assert not panel.output.trace_expanded
    collapsed_en = panel.output.toPlainText()
    collapsed_html = panel.output.toHtml()
    assert "►" in collapsed_en and "Worked for" in collapsed_en
    assert "▸" not in collapsed_en and "▾" not in collapsed_en
    assert "Segoe UI Symbol" not in collapsed_html
    assert "Inspected 100% native RAW crop" not in collapsed_en

    # Click disclosure link to expand hierarchical timeline
    panel.output.anchorClicked.emit(QUrl("photocoach:trace"))
    assert panel.output.trace_expanded
    expanded_en = panel.output.toPlainText()
    expanded_html = panel.output.toHtml()
    assert "▼" in expanded_en
    for legacy in ("▸", "▾", "✓", "↻"):
        assert legacy not in expanded_en and legacy not in expanded_html
    assert "Segoe UI Symbol" not in expanded_html
    assert "Prepared photo previews & editing context" in expanded_en
    assert "Inspected 100% native RAW crop at (0.48, 0.52)" in expanded_en
    assert "Rendered sandbox trial preview (Exposure, Shadows)" in expanded_en
    assert "Verified trial quality checks · Passed" in expanded_en
    assert "Finalized verified coaching advice" in expanded_en
    assert expanded_en.index("Finalized verified coaching advice") < expanded_en.index("Suggestion")

    # Language switch updates expanded steps in place
    panel.set_language("zh")
    expanded_zh = panel.output.toPlainText()
    assert "耗时" in expanded_zh
    assert "查验 100% 原生局部细节 (0.48, 0.52)" in expanded_zh
    assert "渲染沙盒试调预览（Exposure, Shadows）" in expanded_zh
    assert "核验试调质量指标 · 通过" in expanded_zh

    # Clicking again collapses cleanly
    panel.output.anchorClicked.emit(QUrl("photocoach:trace"))
    assert not panel.output.trace_expanded
    assert "查验 100% 原生局部细节" not in panel.output.toPlainText()
    panel.deleteLater()


def test_agent_trace_glyphs_are_supported_in_darkroom_fonts_and_no_symbol_font_fallback(application):
    from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
    from photocoach.agent_runtime import TraceSpan
    from photocoach.coach_view import (
        _TRACE_DISCLOSURE_COLLAPSED,
        _TRACE_DISCLOSURE_EXPANDED,
        _TRACE_ICON_BLOCKED,
        _TRACE_ICON_ERROR,
        _TRACE_ICON_OK,
        _render_trace_tree_html,
        _span_icon_and_color,
    )

    glyphs = (
        _TRACE_DISCLOSURE_COLLAPSED,
        _TRACE_DISCLOSURE_EXPANDED,
        _TRACE_ICON_OK,
        _TRACE_ICON_BLOCKED,
        _TRACE_ICON_ERROR,
    )
    assert glyphs == ("►", "▼", "●", "◆", "!")
    assert _span_icon_and_color("ok") == (_TRACE_ICON_OK, "#8fd19e")
    assert _span_icon_and_color("blocked") == (_TRACE_ICON_BLOCKED, "#f1c58c")
    assert _span_icon_and_color("error") == (_TRACE_ICON_ERROR, "#f08b8b")

    loaded_families = set(QFontDatabase.families())
    checked_families = [fam for fam in ("Segoe UI", "Microsoft YaHei") if fam in loaded_families]
    for fam in checked_families:
        fm = QFontMetrics(QFont(fam, 10))
        for ch in glyphs:
            assert fm.inFontUcs4(ord(ch)), f"Missing U+{ord(ch):04X} in {fam}"

    spans = (
        TraceSpan(0, "observe", "context_ready", 0.0, 2.0, "ok", detail={"tools": 6}),
        TraceSpan(1, "reflect", "trial_1_check", 2.0, 12.0, "blocked", detail={"failed_checks": ["highlight_clip"]}),
        TraceSpan(2, "abort", "budget_exhausted", 14.0, 1.0, "error"),
    )
    legacy_missing = ("▸", "▾", "✓", "↻")
    tree_html = _render_trace_tree_html(spans, zh=False, active_step_line="Checking highlights…", stage_hint="Turn 2/3")
    assert "Segoe UI Symbol" not in tree_html
    for legacy in legacy_missing:
        assert legacy not in tree_html
    for sym in (_TRACE_ICON_OK, _TRACE_ICON_BLOCKED, _TRACE_ICON_ERROR, _TRACE_DISCLOSURE_COLLAPSED):
        assert sym in tree_html

    panel = CoachResponsePanel()
    fb = feedback(agent_trace=spans)
    for lang in ("en", "zh"):
        panel.set_language(lang)
        panel.output.show_feedback(fb)
        collapsed_txt = panel.output.toPlainText()
        collapsed_html = panel.output.toHtml()
        assert _TRACE_DISCLOSURE_COLLAPSED in collapsed_txt
        assert "Segoe UI Symbol" not in collapsed_html
        for legacy in legacy_missing:
            assert legacy not in collapsed_txt and legacy not in collapsed_html

        panel.output.anchorClicked.emit(QUrl("photocoach:trace"))
        expanded_txt = panel.output.toPlainText()
        expanded_html = panel.output.toHtml()
        for sym in (_TRACE_DISCLOSURE_EXPANDED, _TRACE_ICON_OK, _TRACE_ICON_BLOCKED, _TRACE_ICON_ERROR):
            assert sym in expanded_txt
        assert "Segoe UI Symbol" not in expanded_html
        for legacy in legacy_missing:
            assert legacy not in expanded_txt and legacy not in expanded_html

        panel.open_reader()
        reader_html = panel.reader_output.toHtml()
        reader_txt = panel.reader_output.toPlainText()
        assert "Segoe UI Symbol" not in reader_html
        for legacy in legacy_missing:
            assert legacy not in reader_txt and legacy not in reader_html
        if lang == "en":
            assert _TRACE_DISCLOSURE_COLLAPSED in reader_txt
            panel.reader_output.anchorClicked.emit(QUrl("photocoach:trace"))
            reader_exp_html = panel.reader_output.toHtml()
            reader_exp_txt = panel.reader_output.toPlainText()
            for sym in (_TRACE_DISCLOSURE_EXPANDED, _TRACE_ICON_OK, _TRACE_ICON_BLOCKED, _TRACE_ICON_ERROR):
                assert sym in reader_exp_txt
            assert "Segoe UI Symbol" not in reader_exp_html
            for legacy in legacy_missing:
                assert legacy not in reader_exp_txt and legacy not in reader_exp_html
        else:
            # Same feedback keeps reader_output expanded across language switch; verify collapse too.
            for sym in (_TRACE_DISCLOSURE_EXPANDED, _TRACE_ICON_OK, _TRACE_ICON_BLOCKED, _TRACE_ICON_ERROR):
                assert sym in reader_txt
            panel.reader_output.anchorClicked.emit(QUrl("photocoach:trace"))
            assert _TRACE_DISCLOSURE_COLLAPSED in panel.reader_output.toPlainText()
            assert "Segoe UI Symbol" not in panel.reader_output.toHtml()
        panel.reader.hide()

    panel.output.show_live_progress("Running checks", spans=spans, active_step="Checking highlights…", stage_hint="Turn 2/3", zh=True)
    live_txt = panel.output.toPlainText()
    live_html = panel.output.toHtml()
    for sym in (_TRACE_ICON_OK, _TRACE_ICON_BLOCKED, _TRACE_ICON_ERROR, _TRACE_DISCLOSURE_COLLAPSED):
        assert sym in live_txt
    assert "Segoe UI Symbol" not in live_html
    for legacy in legacy_missing:
        assert legacy not in live_txt and legacy not in live_html
    panel.deleteLater()


@pytest.mark.parametrize("zh", [False, True])
def test_retry_progress_is_not_rendered_as_a_tool_or_an_active_transfer(zh):
    step, hint = format_live_agent_step(
        2, 3, "Waiting to retry after a rate limit", "", "receiving", zh=zh,
    )
    assert ("等待重试" if zh else "Waiting to retry") in step
    assert ("正在执行" if zh else "Running") not in step
    assert hint == ""
    assert ("rate limit" in step) == (not zh)


def test_live_progress_renders_completed_spans_and_active_step_in_main_window(application, tmp_path):
    from photocoach.agent_runtime import AgentProgress, TraceSpan
    from photocoach.app import Job
    from photocoach.api_coach import ApiConfig, GEMINI_ENDPOINT
    from photocoach.settings import ApiSettings
    import threading

    active_step, hint = format_live_agent_step(2, 3, "propose_and_preview_trial", "exposure_ev, shadows", "waiting", zh=False)
    assert "Turn 2/3 · Running sandbox trial (Exposure, Shadows)" in active_step
    assert "Executing local diagnostic tool" in hint

    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    state = window.store.activate(Path("synthetic.ARW"), "photo-a")
    window._set_controls(True)
    window.api_settings = ApiSettings(ApiConfig(GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini"), {}, key_source="saved")
    window.coach_mode.setCurrentIndex(1)

    progress = AgentProgress(max_turns=3)
    progress.advance("waiting")
    progress.record_spans((
        TraceSpan(0, "observe", "context_ready", 0.0, 2.0, "ok"),
        TraceSpan(1, "reason", "turn_1_tool_plan", 2.0, 90.0, "ok", detail={"calls": ["inspect_region_100pct"]}),
        TraceSpan(2, "tool_call", "inspect_region_100pct", 92.0, 42.0, "ok", detail={"x_norm": 0.45, "y_norm": 0.55}),
    ))
    progress.set_agent_step(2, 3, "propose_and_preview_trial", detail="exposure_ev, shadows")
    cancel = threading.Event()
    job = Job("api_prepare", window._generation, lambda: None, state, window._coach_generation)
    window._network_active = (None, job, cancel, None)
    window._network_progress = (progress, 60)

    window._update_network_progress()
    live_text = window.coach_text.toPlainText()
    assert "Analyzing selected previews" in live_text
    assert "Inspected 100% native RAW crop at (0.45, 0.55)" in live_text
    assert "Turn 2/3 · Running sandbox trial (Exposure, Shadows)" in live_text
    assert live_text.count("Turn 2/3") == 1
    assert "total connection limit" not in window.coach_hint.text()
    window.set_language("zh")
    progress.advance("receiving")
    progress.set_attempt_timeout(11.217348)
    progress.set_agent_step(2, 3, "Waiting to retry after a rate limit")
    window._update_network_progress()
    assert "等待重试" in window.coach_hint.text()
    assert "11.2" not in window.coach_text.toPlainText()
    progress.set_agent_step(2, 3, "Finalizing structured guidance")
    window._update_network_progress()
    assert "读取响应体" in window.coach_hint.text() and "11.2s" in window.coach_hint.text()
    assert "状态 v" in window.coach_hint.text() and "11.2s" in window.coach_text.toPlainText()
    from photocoach.coach_ui import format_ui_error
    error = api_coach.ApiError("timeout", transport_stage="receiving")
    assert "读取响应体" in format_ui_error(error, zh=True)
    window.set_language("en")

    window._network_active = window._network_progress = None
    window._close_approved = True
    window.close()
    window.deleteLater()


def test_trial_compare_widget_and_apply_anyway_override_with_single_undo(application, tmp_path):
    import numpy as np
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, Finding, VerificationCheck
    from photocoach.coach_view import TrialCompareWidget

    # 1. TrialCompareWidget supports split/hold/side_by_side + zoom/pan and paints cleanly.
    widget = TrialCompareWidget()
    widget.resize(800, 500)
    before = np.full((64, 96, 3), 60, np.uint8)
    after = np.full((64, 96, 3), 140, np.uint8)
    widget.set_images(before, after, "Before", "Trial")
    for mode in ("split", "hold", "side_by_side"):
        widget.set_mode(mode)
        widget.set_zoom(2.0)
        widget.grab()
    widget.set_zoom(1.0)
    widget.deleteLater()

    # 2. Check-failed ("blocked") trial on recommend decision hides main Apply but enables Apply anyway in Preview trial.
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    state = window.store.activate(Path("synthetic.ARW"), "photo-override")
    window._set_controls(True)
    actions = resolve_actions([{"operation": "add", "parameter": "exposure_ev", "value": 0.5}], state.values)
    plan = AgentPlan(
        decision="recommend",
        objective="Brighten the dark subject cleanly.",
        findings=(Finding("center", "Dim subject.", "Exposure +0.5 EV.", "technical", "high"),),
        checks=(VerificationCheck("center", "mean_luminance", "increase", "Raise subject brightness."),),
        uncertainty="Reduced preview only.",
    )
    blocked_report = AgentReport(
        status="blocked",
        can_apply=False,
        notices=(("Held for ceiling warning.", "请核对高光提示。"),),
        current_preview=before,
        trial_preview=after,
    )
    fb = CoachFeedback(
        photo_id=state.photo_id,
        session_id=state.session_id,
        state_version=state.revision,
        main_change="Exposure +0.5 EV",
        reason="Brightens dark subject.",
        next_step_or_stop="Compare in Preview trial.",
        observe_and_stop_when="Check highlight separation.",
        evidence=("Observed: dim.", "Inference: lift.", "Preference: natural."),
        actions=actions,
        agent_plan=plan,
        agent_report=blocked_report,
    )
    window.coach_text.show_feedback(fb)
    assert not window.coach_response.apply_button.isEnabled()
    assert window.coach_response.trial_button.isEnabled()
    window.coach_response.open_trial()
    assert window.coach_response.trial_apply.isVisible() and window.coach_response.trial_apply.isEnabled()
    assert "Apply anyway" in window.coach_response.trial_apply.text()

    window.coach_response.trial_apply.click()
    assert not window.coach_response.trial.isVisible()
    assert window.store.current.values.exposure_ev == 0.5
    assert len(window.store.undo_stack) == 1
    window.undo()
    assert window.store.current.values.exposure_ev == 0.0

    # 3. Stop / inspect / policy-blocked outputs must NEVER offer Apply anyway override.
    for blocked_decision, notice in (("inspect", ""), ("recommend", "Policy blocked.")):
        bad_plan = replace(plan, decision=blocked_decision)
        bad_fb = replace(fb, state_version=window.store.current.revision, agent_plan=bad_plan, action_notice=notice)
        window.coach_text.show_feedback(bad_fb)
        window.coach_response.open_trial()
        assert not window.coach_response.trial_apply.isVisible()
        assert window._apply_coach_suggestion(0, allow_previewed_override=True) is False
        window.coach_response.trial.hide()

    window._close_approved = True
    window.close()
    window.deleteLater()


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_send_review_matches_the_selected_mode_turns_and_retry_policy(application, tmp_path, lang):
    import numpy as np
    from PySide6.QtWidgets import QLabel
    from photocoach.coach import build_request
    from photocoach.coach_ui import SendReviewDialog, format_ui_error
    from photocoach.i18n import set_global_language
    from photocoach.state import StateStore

    state = StateStore().activate(Path("review.ARW"), "review")
    px = np.full((48, 64, 3), 90, np.uint8)
    request = build_request(state, state, [], px, px, question="Preserve skin tones")
    config = ApiConfig(GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    budget = SessionBudget(call_limit=3)
    set_global_language(lang)
    dialog = SendReviewDialog(None, request, config, budget)
    settings = ApiSettingsDialog(None, None, budget, settings_store=SettingsStore(tmp_path / "empty.json"),
                                 credentials=NoVault())
    retry = "重试" if lang == "zh" else "retry"
    try:
        dialog.resize(493, 473)
        dialog.show()
        dialog.details_button.setChecked(True)
        application.processEvents()
        assert dialog.context.toPlainText().endswith(api_coach.RETOUCH_AGENT_INSTRUCTIONS)
        dialog.retouch_mode.setCurrentIndex(dialog.retouch_mode.findData("coach"))
        assert dialog.context.toPlainText().endswith(api_coach.AGENT_INSTRUCTIONS)
        assert retry in dialog._summary_label.text()
        if lang == "zh":
            assert "Session request limit" not in dialog._summary_label.text()
        assert dialog._summary_label.heightForWidth(dialog._summary_label.width()) <= dialog._summary_label.height()
        dialog.turn_policy_combo.setCurrentIndex(dialog.turn_policy_combo.findData("custom"))
        dialog.agent_max_turns.setValue(1)
        assert dialog.context.toPlainText().endswith(api_coach.COACH_INSTRUCTIONS)
        assert retry not in dialog._summary_label.text()
        assert not dialog.retouch_mode.isEnabled()
        assert not dialog.agent_max_trials.isEnabled() and dialog.selected_max_trials() == 0
        dialog.agent_max_turns.setValue(3)
        assert dialog.retouch_mode.isEnabled() and dialog.agent_max_trials.isEnabled()
        assert dialog.context.toPlainText().endswith(api_coach.AGENT_INSTRUCTIONS)
        dialog.retouch_mode.setCurrentIndex(dialog.retouch_mode.findData("full_retouch"))
        dialog.agent_loop_enabled.setChecked(False)
        assert dialog.context.toPlainText().endswith(api_coach.COACH_INSTRUCTIONS)
        dialog.restore_auto_button.click()
        assert dialog.context.toPlainText().endswith(api_coach.RETOUCH_AGENT_INSTRUCTIONS)
        assert retry in dialog._summary_label.text()
        labels = " ".join(label.text() for label in settings.findChildren(QLabel))
        assert ("最多重试" if lang == "zh" else "retry once") in labels
        assert "绝不自动重试" not in labels and "No automatic retries" not in labels
        for code in ("rate_limit", "invalid_response", "timeout", "unavailable"):
            message = format_ui_error(api_coach.ApiError(code), zh=lang == "zh")
            assert "未自动重试" not in message and "No retry was made" not in message
    finally:
        dialog.reject()
        settings.reject()
        set_global_language("en")
        dialog.deleteLater()
        settings.deleteLater()


def test_send_review_dialog_zero_jitter_on_turns_and_details(application):
    import numpy as np
    from photocoach.coach import CoachRequest
    from photocoach.coach_ui import SendReviewDialog
    from photocoach.state import EDIT_PIPELINE_VERSION, EditValues

    px = np.zeros((120, 160, 3), dtype=np.uint8)
    ev = EditValues().to_dict()
    req = CoachRequest(
        request_id="r1",
        photo_id="p1",
        session_id="s1",
        state_version=1,
        before_state_version=0,
        pipeline_version=EDIT_PIPELINE_VERSION,
        goal="",
        question="Fix lighting",
        parameters=ev,
        before_parameters=ev,
        recent_operations=(),
        before_preview=px,
        current_preview=px,
    )
    cfg = ApiConfig("http://127.0.0.1:11435/api/chat", "qwen3.6:27b", "ollama", 300, 0)
    dialog = SendReviewDialog(None, req, cfg, SessionBudget(call_limit=100))
    dialog.show()
    for _ in range(3):
        application.processEvents()

    for width in (480, 520, 600, 720):
        dialog.resize(width, 540)
        for _ in range(3):
            application.processEvents()
        baseline_vp = dialog.body_scroll.viewport().width()
        baseline_summary_h = dialog._summary_label.height()
        baseline_spin = dialog.agent_max_turns.geometry()
        baseline_details_btn = dialog.details_button.geometry()
        for turns in (1, 2, 6, 9, 10, 12):
            dialog.agent_max_turns.setValue(turns)
            for _ in range(2):
                application.processEvents()
            assert dialog.body_scroll.viewport().width() == baseline_vp
            assert dialog._summary_label.height() == baseline_summary_h
            assert dialog.agent_max_turns.geometry() == baseline_spin
            assert dialog.details_button.geometry() == baseline_details_btn
        dialog.agent_loop_enabled.click()
        for _ in range(2):
            application.processEvents()
        assert dialog.body_scroll.viewport().width() == baseline_vp
        assert dialog._summary_label.height() == baseline_summary_h
        assert dialog.agent_max_turns.geometry() == baseline_spin
        assert dialog.details_button.geometry() == baseline_details_btn
        dialog.agent_loop_enabled.click()
        for _ in range(2):
            application.processEvents()
        dialog.details_button.click()
        for _ in range(2):
            application.processEvents()
        assert dialog.body_scroll.viewport().width() == baseline_vp
        assert dialog._summary_label.height() == baseline_summary_h
        assert dialog.agent_max_turns.geometry() == baseline_spin
        assert dialog.details_button.geometry() == baseline_details_btn
        dialog.details_button.click()
        for _ in range(2):
            application.processEvents()

    dialog.reject()
    dialog.deleteLater()


def test_send_review_dialog_bilingual_zh_auto_reveal_details_and_compact_15x_fit(
    application,
) -> None:
    import time
    import numpy as np
    from PySide6.QtCore import QPoint
    from photocoach.api_coach import ApiConfig, CoachRequest
    from photocoach.budget import SessionBudget
    from photocoach.coach_ui import SendReviewDialog
    from photocoach.i18n import set_global_language
    from photocoach.state import EDIT_PIPELINE_VERSION, EditValues

    preview = np.full((32, 48, 3), 120, dtype=np.uint8)
    request = CoachRequest(
        request_id="req-zh-1",
        photo_id="photo-1",
        session_id="sess-1",
        state_version=2,
        before_state_version=0,
        pipeline_version=EDIT_PIPELINE_VERSION,
        goal="Keep sky texture clean.",
        question="Should I lift shadows?",
        parameters=EditValues(goal="Keep sky texture clean.", exposure_ev=0.25).to_dict(),
        before_parameters=EditValues(goal="Keep sky texture clean.", exposure_ev=0.0).to_dict(),
        recent_operations=(
            {
                "sequence": 1,
                "type": "parameter",
                "parameter": "exposure_ev",
                "state_version": 2,
                "before": 0.0,
                "after": 0.25,
            },
        ),
        before_preview=preview,
        current_preview=preview,
        source_size=(640, 480),
    )
    config = ApiConfig(model="gpt-5-mini")
    budget = SessionBudget(call_limit=5)

    set_global_language("zh")
    dialog = SendReviewDialog(None, request, config, budget)
    try:
        dialog.resize(493, 473)
        dialog.show()
        for _ in range(5):
            application.processEvents()

        vp = dialog.body_scroll.viewport()
        skip_bottom = dialog.skip_session.mapTo(vp, QPoint(0, dialog.skip_session.height())).y()
        details_bottom = dialog.details_button.mapTo(
            vp, QPoint(0, dialog.details_button.height())
        ).y()
        assert skip_bottom <= vp.height(), (skip_bottom, vp.height())
        assert details_bottom <= vp.height(), (details_bottom, vp.height())

        from PySide6.QtWidgets import QPushButton

        assert dialog.skip_session.text() == "本次会话不再提示确认"
        assert dialog.details_button.text() == "查看发送详情"
        btn_texts = [btn.text() for btn in dialog.findChildren(QPushButton)]
        assert "发送" in btn_texts
        assert "取消" in btn_texts
        assert "咨询 AI 教练" in dialog.windowTitle()
        label_texts = [lbl.text() for lbl in dialog.findChildren(type(dialog._summary_label))]
        assert any("提问" in txt for txt in label_texts)
        assert any("编辑目标" in txt for txt in label_texts)

        dialog.details_button.click()
        for _ in range(5):
            time.sleep(0.01)
            application.processEvents()
        assert dialog.details.isVisible()
        assert dialog.body_scroll.verticalScrollBar().value() > 0
        details_text = "\n".join(
            lbl.text() for lbl in dialog.details.findChildren(type(dialog._summary_label))
        )
        assert "模型" in details_text and "发送目标" in details_text

        dialog.details_button.click()
        for _ in range(5):
            time.sleep(0.01)
            application.processEvents()
        assert not dialog.details.isVisible()
        assert dialog.body_scroll.verticalScrollBar().value() == 0
    finally:
        set_global_language("en")
        dialog.reject()
        dialog.deleteLater()
        application.processEvents()


def test_coach_action_display_labels_startup_reply_options_and_trial_apply_cta(
    application,
) -> None:
    import numpy as np
    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import CoachAction
    from photocoach.coach_agent import AgentReport
    from photocoach.coach_view import CoachResponsePanel
    from photocoach.i18n import set_global_language

    set_global_language("en")
    panel = CoachResponsePanel()
    try:
        assert panel.more_button.text() == "Reply options"

        preview = np.full((32, 48, 3), 120, dtype=np.uint8)
        actions = (
            CoachAction(
                id="a1",
                label="lens_corrections.ca_red → 30",
                parameter="lens_corrections.ca_red",
                new_value=30,
            ),
            CoachAction(
                id="a2",
                label="detail.sharpening → 40",
                parameter="detail.sharpening",
                new_value=40,
            ),
            CoachAction(
                id="a3",
                label="color_grading.shadows.hue → 210°",
                parameter="color_grading.shadows.hue",
                new_value=210,
            ),
            CoachAction(
                id="a4",
                label="color_mixer.red.hue → 15",
                parameter="color_mixer",
                new_value=None,
            ),
            CoachAction(
                id="a5",
                label="shadows → 0.22",
                parameter="shadows",
                new_value=0.22,
            ),
        )
        report = AgentReport(
            status="review",
            can_apply=True,
            current_preview=preview,
            trial_preview=preview,
        )
        feedback = CoachFeedback(
            photo_id="photo-1",
            session_id="sess-1",
            state_version=1,
            main_change="Lift shadows gently and tame edge fringing.",
            reason="Edge contrast shows slight chromatic fringing.",
            next_step_or_stop="Check highlights after applying.",
            observe_and_stop_when="Stop when sky texture holds.",
            evidence=("highlight margin ok",),
            actions=actions,
            agent_report=report,
        )
        panel.output.show_feedback(feedback)
        application.processEvents()

        raw_tokens = (
            "lens_corrections.",
            "detail.",
            "color_grading.",
            "color_mixer.",
            "exposure_ev",
            "shadows →",
        )
        en_rendered = "\n".join(
            [
                panel.changes_label.text(),
                panel.output.toPlainText(),
                panel.output.response_text(),
                panel.reader_output.toPlainText(),
            ]
        )
        for token in raw_tokens:
            assert token not in en_rendered, (token, en_rendered)
        assert "CA Red/Cyan" in en_rendered
        assert "Sharpening" in en_rendered
        assert "Color Mixer · Red Hue" in en_rendered
        panel.copy_response()
        assert panel.copy_button.text() == "Copied"

        assert "#3566a5" in panel.trial_apply.styleSheet().lower()

        panel.set_language("zh")
        set_global_language("zh")
        panel.output.show_feedback(feedback)
        application.processEvents()
        zh_rendered = "\n".join(
            [
                panel.changes_label.text(),
                panel.output.toPlainText(),
                panel.reader_output.toPlainText(),
            ]
        )
        for token in raw_tokens:
            assert token not in zh_rendered, (token, zh_rendered)
        assert "色彩分级 · 阴影色相 Shadows Hue" in zh_rendered
        assert "混色器 · 红色色相 Red Hue" in zh_rendered
        assert "红青色差" in zh_rendered
        assert "锐化" in zh_rendered
        assert "定位到 高光 Highlights →" in zh_rendered
        assert "色彩分级 · Shadows Hue" not in zh_rendered
        assert "混色器 · Red Hue" not in zh_rendered
        panel.copy_response()
        assert panel.copy_button.text() == "已复制"

        blocked_report = AgentReport(
            status="blocked",
            can_apply=False,
            current_preview=preview,
            trial_preview=preview,
        )
        blocked_feedback = CoachFeedback(
            photo_id="photo-1",
            session_id="sess-1",
            state_version=2,
            main_change="Hold edits.",
            reason="Pending check.",
            next_step_or_stop="Inspect shadow region.",
            observe_and_stop_when="Wait.",
            evidence=(),
            actions=actions,
            agent_report=blocked_report,
        )
        panel.output.show_feedback(blocked_feedback)
        application.processEvents()
        assert "#3566a5" not in panel.trial_apply.styleSheet().lower()
    finally:
        set_global_language("en")
        panel.close()
        panel.deleteLater()
        application.processEvents()


def test_secondary_coach_dialogs_accessibility_tab_order_high_dpi_and_trial_keyboard(application, tmp_path) -> None:
    import numpy as np
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractButton, QAbstractItemView, QAbstractSpinBox, QComboBox, QScrollArea, QTextBrowser, QTextEdit, QWidget
    from photocoach.api_coach import ApiConfig, GEMINI_ENDPOINT
    from photocoach.budget import SessionBudget
    from photocoach.coach import CoachFeedback, build_request
    from photocoach.coach_actions import CoachAction
    from photocoach.coach_agent import AgentReport
    from photocoach.coach_ui import ApiSettingsDialog, SendReviewDialog, TextProbeReviewDialog
    from photocoach.coach_view import CoachResponsePanel, TrialCompareWidget
    from photocoach.i18n import set_global_language
    from photocoach.settings import SettingsStore
    from photocoach.state import StateStore

    def _audit_dialog(dlg):
        assert dlg.accessibleName().strip()
        for sa in dlg.findChildren(QScrollArea):
            if sa.isVisibleTo(dlg):
                assert sa.focusPolicy() == Qt.FocusPolicy.NoFocus
                assert sa.horizontalScrollBar().maximum() == 0
        for te in dlg.findChildren(QTextEdit):
            if not isinstance(te, QTextBrowser):
                assert te.tabChangesFocus() is True
        tabbable = []
        for w in dlg.findChildren(QWidget):
            if not w.isVisibleTo(dlg) or not (w.focusPolicy() & Qt.FocusPolicy.TabFocus):
                continue
            if isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox)):
                continue
            if w.parentWidget() and isinstance(w.parentWidget().parentWidget(), QAbstractItemView):
                continue
            assert w.accessibleName().strip(), (w.metaObject().className(), w.objectName())
            pos = w.mapTo(dlg, QPoint(0, 0))
            tabbable.append((pos.y(), pos.x(), w))
        return tabbable

    def _walk_tabbable(dlg, start, allowed):
        chain = []
        cur = start
        seen = set()
        while id(cur) not in seen and len(seen) < 200:
            seen.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(dlg) and cur.isEnabled():
                if cur in allowed:
                    chain.append(cur)
            cur = cur.nextInFocusChain()
        return chain

    px = np.full((64, 96, 3), 120, dtype=np.uint8)
    ss = StateStore()
    st = ss.activate(Path("synth-r22.ARW"), "photo-r22")
    req = build_request(st, st, [], px, px, question="Fix exposure")
    cfg = ApiConfig(GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")
    budget = SessionBudget(call_limit=5)

    try:
        for lang in ("en", "zh"):
            set_global_language(lang)

            sr = SendReviewDialog(None, req, cfg, budget)
            try:
                sr.show()
                sr.details_button.setChecked(True)
                application.processEvents()
                sr_tabs = [w for _, _, w in _audit_dialog(sr)]
                sr_chain = _walk_tabbable(sr, sr.question_view, sr_tabs)
                assert [sr_chain.index(w) for w in (
                    sr.question_view, sr.goal_view, sr.include_before, sr.retouch_mode,
                    sr.turn_policy_combo, sr.advanced_turn_button, sr.skip_session,
                    sr.details_button, sr.context, sr.send_button, sr.cancel_button,
                )] == list(range(11))
                # Expanding Advanced turn settings & selecting Custom exposes override controls in exact Tab order.
                sr.turn_policy_combo.setCurrentIndex(sr.turn_policy_combo.findData("custom"))
                application.processEvents()
                sr_adv_tabs = [w for _, _, w in _audit_dialog(sr)]
                sr_adv_chain = _walk_tabbable(sr, sr.question_view, sr_adv_tabs)
                assert [sr_adv_chain.index(w) for w in (
                    sr.question_view, sr.goal_view, sr.include_before, sr.retouch_mode,
                    sr.turn_policy_combo, sr.advanced_turn_button,
                    sr.agent_loop_enabled, sr.agent_max_turns, sr.agent_max_trials,
                    sr.restore_auto_button, sr.skip_session,
                    sr.details_button, sr.context, sr.send_button, sr.cancel_button,
                )] == list(range(15))
                QTest.keyClick(sr, Qt.Key.Key_Escape)
                application.processEvents()
                assert not sr.isVisible()
            finally:
                sr.close()
                sr.deleteLater()

            asd = ApiSettingsDialog(
                None,
                None,
                budget,
                settings_store=SettingsStore(tmp_path / f"settings-{lang}.json"),
                credentials=NoVault(),
            )
            try:
                asd.show()
                asd.protocol.setCurrentIndex(asd.protocol.findData("gemini"))
                asd.key_source.setCurrentIndex(asd.key_source.findData("environment"))
                asd.more_models_button.show()
                asd.model_choices.setEnabled(True)
                asd.connection_details_button.setChecked(True)
                asd.advanced_button.setChecked(True)
                application.processEvents()
                asd_tabs = [w for _, _, w in _audit_dialog(asd)]
                asd_chain = _walk_tabbable(asd, asd.protocol, asd_tabs)
                expected_asd = [
                    asd.protocol, asd.model, asd.load_models_button, asd.more_models_button,
                    asd.model_choices, asd.key_source, asd.environment, asd.remember_settings,
                    asd.replace_key_button, asd.delete_key_button, asd.calls,
                    asd.connection_details_button, asd.endpoint, asd.timeout, asd.output_tokens,
                    asd.model_check_button, asd.advanced_button, asd.amounts["budget_usd"],
                    asd.save_button, asd.cancel_button,
                ]
                idx_asd = [asd_chain.index(w) for w in expected_asd]
                assert idx_asd == sorted(idx_asd)
                QTest.keyClick(asd, Qt.Key.Key_Escape)
                application.processEvents()
                assert not asd.isVisible()
            finally:
                asd.close()
                asd.deleteLater()

            tp = TextProbeReviewDialog(None, cfg, budget)
            try:
                tp.show()
                application.processEvents()
                tp_tabs = [w for _, _, w in _audit_dialog(tp)]
                assert len(tp_tabs) == 3
                QTest.keyClick(tp, Qt.Key.Key_Escape)
                application.processEvents()
                assert not tp.isVisible()
            finally:
                tp.close()
                tp.deleteLater()

            panel = CoachResponsePanel()
            try:
                from photocoach.theme import STYLE
                assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
                panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
                panel.set_language(lang)
                fb = CoachFeedback(
                    "photo-r22", "sess-r22", 2, "Lift shadows", "Dark",
                    "Adjust shadows", "Stop if flat", ("obs",),
                    actions=(CoachAction("a1", "shadows -> 0.2", "shadows", 0.2),),
                    agent_report=AgentReport("review", True, current_preview=px, trial_preview=px),
                    inspected_crops=(("center (0.50, 0.50)", px),),
                )
                panel.output.show_feedback(fb)
                panel.open_reader()
                application.processEvents()
                reader_tabs = [w for _, _, w in _audit_dialog(panel.reader)]
                reader_chain = _walk_tabbable(panel.reader, panel.reader_sections[0], reader_tabs)
                assert reader_chain == [
                    *panel.reader_sections,
                    panel.reader_diagnostics_button,
                    panel.reader_output,
                    panel.reader_copy,
                    panel.reader_apply,
                    panel.reader_close,
                ]
                assert ("教练阅读器" if lang == "zh" else "Coach reader") in panel.reader.windowTitle()
                assert "复制" in panel.reader_copy.accessibleName() or "Copy" in panel.reader_copy.accessibleName()

                # Toggle Diagnostics mode inside modeless reader and audit accessibility/tab chain/no-overflow
                panel.reader_diagnostics_button.click()
                application.processEvents()
                assert panel.diagnostics_visible
                diag_tabs = [w for _, _, w in _audit_dialog(panel.reader)]
                diag_chain = _walk_tabbable(panel.reader, panel.reader_sections[0], diag_tabs)
                assert diag_chain == [
                    *panel.reader_sections,
                    panel.reader_diagnostics_button,
                    panel.reader_diagnostics_refresh,
                    panel.reader_diagnostics_copy,
                    panel.reader_diagnostics_view,
                    panel.reader_copy,
                    panel.reader_apply,
                    panel.reader_close,
                ]
                assert panel.reader_diagnostics_view.horizontalScrollBar().maximum() == 0
                panel.reader_sections[0].click()
                application.processEvents()
                assert not panel.diagnostics_visible

                QTest.keyClick(panel.reader, Qt.Key.Key_Escape)
                application.processEvents()
                assert not panel.reader.isVisible()

                panel.open_trial()
                application.processEvents()
                trial_tabs = [w for _, _, w in _audit_dialog(panel.trial)]
                assert panel.trial_compare in trial_tabs
                assert panel.trial.minimumSizeHint().height() <= 326
                assert panel.trial.minimumSizeHint().width() <= 460
                assert "#c6e0ff" in panel.trial_apply.styleSheet().lower()
                # TrialCompareWidget focus ring + keyboard shortcuts + bidirectional hold toggle sync
                w = panel.trial_compare
                w.setFocus()
                application.processEvents()
                assert w.hasFocus()
                focused_img = w.grab().toImage()
                px_border = focused_img.pixelColor(0, 0)
                assert (px_border.red(), px_border.green(), px_border.blue()) == (121, 175, 255)
                # Narrow pill elision & painting without error in split and side_by_side
                w.resize(220, 120)
                w.grab()
                panel._set_trial_mode("side_by_side")
                w.grab()
                panel._set_trial_mode("split")
                # Split nudge, zoom +/-/0, Hold \ & button bidirectional sync, and Esc cancellation order
                r0 = w._split_ratio
                QTest.keyClick(w, Qt.Key.Key_Right)
                assert w._split_ratio > r0
                QTest.keyClick(w, Qt.Key.Key_Plus)
                assert w._zoom_factor > 1.01
                QTest.keyClick(w, Qt.Key.Key_Down)
                assert w._pan.y() > 0.0
                QTest.keyClick(w, Qt.Key.Key_0)
                assert w._zoom_factor == 1.0 and abs(w._split_ratio - 0.5) < 1e-6
                panel._set_trial_mode("hold")
                import sys
                assert panel.trial.minimumSizeHint().width() <= (520 if sys.platform == "darwin" else 460)
                panel.trial_hold_toggle.click()
                assert w._holding_before is True and panel.trial_hold_toggle.isChecked()
                w.setFocus()
                QTest.keyClick(w, Qt.Key.Key_Escape)
                assert w._holding_before is False and not panel.trial_hold_toggle.isChecked() and panel.trial.isVisible()
                QTest.keyPress(w, Qt.Key.Key_Backslash)
                assert w._holding_before is True and panel.trial_hold_toggle.isChecked()
                QTest.keyRelease(w, Qt.Key.Key_Backslash)
                assert w._holding_before is False and not panel.trial_hold_toggle.isChecked()
                panel.trial_hold_toggle.click()
                assert w._holding_before is True
                panel.trial_apply.setFocus()
                application.processEvents()
                assert w._holding_before is False and not panel.trial_hold_toggle.isChecked()
                w.setFocus()
                application.processEvents()
                QTest.keyClick(w, Qt.Key.Key_Escape)
                application.processEvents()
                assert not panel.trial.isVisible()

                # Override state also has focus ring and keeps #3566a5 out
                panel.output.show_feedback(
                    replace(fb, agent_report=AgentReport("blocked", False, current_preview=px, trial_preview=px))
                )
                assert "#79afff" in panel.trial_apply.styleSheet().lower()
                assert "#3566a5" not in panel.trial_apply.styleSheet().lower()
            finally:
                panel.trial.close()
                panel.reader.close()
                panel.close()
                panel.deleteLater()
    finally:
        set_global_language("en")
        application.processEvents()


def test_related_control_presets_and_mainwindow_locate(application, tmp_path) -> None:
    from photocoach.i18n import set_global_language

    for text in (
        "Try Warm Film or High-Contrast B&W in Edit -> Presets.",
        "1. Open Presets and preview Warm Film or Muted Matte.\n2. Keep Apply WB and Apply masks unchecked unless replacing photo WB/masks.",
        "Apply Warm Film in Edit -> Presets, preserving crop, spots, distortion, CA, and goal while leaving Apply WB and Apply masks unchecked.",
        "Apply Muted Matte starter look.",
        "Export your look preset as a preset bundle JSON.",
        "Try Cool Twilight or Crisp Editorial preset.",
        "在调色预设中试试暖调胶片或柔和雾感，并保留应用白平衡/应用蒙版不勾选。",
        "应用暖调胶片内置预设并保留照片原白平衡和局部蒙版。",
        "在调色面板保存用户预设并导出预设包。",
    ):
        assert related_control(text) == "presets", text

    assert related_control("Use Camera Raw detail preset for sharpening.") == "detail.sharpening"
    assert related_control("Use the Camera Raw detail baseline preset.") is None
    assert related_control("Try a Lighting preset for sunset.") is None
    assert related_control("Choose a Zoom preset like 100%.") is None
    for ambiguous in (
        "Try Warm Film in Presets and adjust Exposure.",
        "Try Warm Film in Presets and adjust Sharpening.",
        "Try Warm Film in Presets and adjust Vignetting.",
        "Try Warm Film in Presets and adjust Color Grading.",
        "Open Edit -> Presets and adjust Color Mixer Blues.",
        "Try Warm Film in Presets, preserving crop and spots, and adjust Sharpening.",
    ):
        assert related_control(ambiguous) is None, ambiguous

    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    try:
        window.store.activate(Path("synthetic-presets.ARW"), "photo-presets")
        events = list(window.store.events)
        window.tabs.setCurrentIndex(1)
        window.presets_section.set_expanded(False)
        window.coach_text.show_feedback(
            feedback(
                photo_id="photo-presets",
                session_id=window.store.current.session_id,
                state_version=window.store.current.revision,
                next_step_or_stop="Try Warm Film or High-Contrast B&W in Edit -> Presets.",
            )
        )
        assert "Go to Presets" in window.coach_text.toPlainText()
        window.coach_text.anchorClicked.emit(QUrl("photocoach:locate/presets"))
        application.processEvents()
        assert window.tabs.currentIndex() == 0
        assert window.presets_section.toggle.isChecked()
        assert window.presets_panel.header_label.property("coachTarget") is True
        assert window.store.events == events and window.api_budget.attempts == 0

        window.set_language("zh")
        application.processEvents()
        assert "定位到 调色预设 Presets" in window.coach_text.toPlainText()
    finally:
        set_global_language("en")
        window._close_approved = True
        window.close()
        window.deleteLater()
        application.processEvents()


def test_coach_reader_run_diagnostics_bilingual_sanitized_and_live_refresh(application, tmp_path, monkeypatch) -> None:
    import json
    from photocoach.i18n import set_global_language
    from photocoach.telemetry import TraceStore

    trace_store = TraceStore(tmp_path / "traces")
    sample_ollama = {
        "schema_version": 1,
        "run_id": "run-ol-25",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": 4,
        "tool_calls_used": 3,
        "trial_renders_used": 1,
        "total_input_tokens": 980,
        "total_output_tokens": 210,
        "decision": "recommend",
        "can_apply": True,
        "diagnostics": {
            "per_turn": [
                {
                    "turn": 1,
                    "status": "tool_calls",
                    "force_final": False,
                    "input_tokens": 220,
                    "output_tokens": 42,
                    "payload_bytes": 18432,
                    "tool_calls": [{"name": "propose_and_preview_trial", "ok": False, "error": "invalid_proposal", "duration_ms": 8.0}],
                    "compaction": {"compactor_enabled": True, "applied": False, "before_est_tokens": 900, "after_est_tokens": 900, "tokens_saved": 0, "before_images": 2, "after_images": 2, "images_evicted": 0},
                    "ollama": {"num_ctx": 16384, "num_predict": -1, "think_disabled": False, "payload_images": 2, "done_reason": "tool_calls", "thinking_present": True, "thinking_chars": 64, "thinking": "SECRET_THOUGHT_LEAK", "eval_duration_ms": 115.0, "eval_tok_per_sec": 36.5},
                },
                {
                    "turn": 4,
                    "status": "final",
                    "force_final": True,
                    "input_tokens": 310,
                    "output_tokens": 88,
                    "payload_bytes": 14200,
                    "tool_calls": [],
                    "compaction": {"compactor_enabled": True, "applied": True, "before_est_tokens": 1800, "after_est_tokens": 1180, "tokens_saved": 620, "before_images": 4, "after_images": 3, "images_evicted": 1},
                    "ollama": {"num_ctx": 24576, "num_predict": -1, "think_disabled": True, "payload_images": 3, "done_reason": "stop", "thinking_present": False, "thinking_chars": 0, "eval_duration_ms": 140.0, "eval_tok_per_sec": 44.2},
                },
            ],
            "compaction_summary": {
                "turns_compacted": 1,
                "total_tokens_saved": 620,
                "total_images_evicted": 1,
                "max_images_before_compaction": 4,
                "max_images_after_compaction": 3,
                "max_est_tokens_after_compaction": 1180,
            },
            "ollama_summary": {
                "max_num_ctx": 24576,
                "turns_with_tool_calls": 2,
                "total_tool_calls": 3,
                "blocked_tool_calls": 1,
                "prose_turns": 0,
                "thinking_turns": 2,
                "aborted_turns": 0,
                "total_eval_ms": 420.0,
                "total_load_ms": 15.0,
                "total_prompt_eval_ms": 95.0,
            },
        },
        "aborted_reason": r"Note C:\Users\Private\7C204108.ARW key=sk-secret9876543210",
    }
    trace_store.record_run("run-ol-25", sample_ollama)

    copies = []
    class _Clipboard:
        setText = staticmethod(copies.append)
    monkeypatch.setattr(QApplication, "clipboard", lambda: _Clipboard())

    panel = CoachResponsePanel(diagnostics_provider=lambda: trace_store.load_recent_diagnostics(limit=8))
    try:
        # open_reader remains guarded without feedback, whereas open_diagnostics works even before any coach reply
        panel.open_reader()
        assert not panel.reader.isVisible()
        panel.open_diagnostics()
        application.processEvents()
        assert panel.reader.isVisible() and panel.diagnostics_visible
        assert panel.reader_diagnostics_panel.isVisible() and not panel.reader_output.isVisible()

        en_diag = panel.reader_diagnostics_view.toPlainText()
        assert "qwen3.6:27b" in en_diag and "24576" in en_diag and "620" in en_diag
        assert "SECRET_THOUGHT_LEAK" not in en_diag and "7C204108.ARW" not in en_diag and "sk-secret" not in en_diag
        assert panel.reader_diagnostics_refresh.toolTip() != ""

        panel.reader_diagnostics_copy.click()
        assert len(copies) == 1 and "qwen3.6:27b" in copies[0] and "SECRET_THOUGHT_LEAK" not in copies[0]
        assert panel.reader_diagnostics_copy.text() == "Copied"
        panel._reset_diagnostics_copy_label()
        assert panel.reader_diagnostics_copy.text() == "Copy diagnostics"

        # Narrow width (460px) retains zero horizontal overflow in EN and ZH
        panel.reader.resize(460, 520)
        application.processEvents()
        assert panel.reader_diagnostics_view.horizontalScrollBar().maximum() == 0
        panel.set_language("zh")
        application.processEvents()
        assert panel.reader_diagnostics_refresh.toolTip() != ""
        zh_diag = panel.reader_diagnostics_view.toPlainText()
        assert "上下文压缩" in zh_diag and "qwen3.6:27b" in zh_diag
        assert panel.reader_diagnostics_view.horizontalScrollBar().maximum() == 0

        # Refresh updates live when a new trace arrives; clicking section exits diagnostics mode
        panel.set_language("en")
        trace_store.record_run("run-gem-26", {
            "schema_version": 1, "protocol": "gemini", "model": "gemini-3.8-flash",
            "turns_used": 2, "tool_calls_used": 1, "trial_renders_used": 0,
            "decision": "stop", "can_apply": False,
        })
        panel.reader_diagnostics_refresh.click()
        application.processEvents()
        assert "gemini-3.8-flash" in panel.reader_diagnostics_view.toPlainText()

        panel.output.show_feedback(feedback(answer="Use subtle contrast."))
        panel.open_reader()
        application.processEvents()
        assert not panel.diagnostics_visible and panel.reader_output.isVisible()
    finally:
        set_global_language("en")
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()

    # MainWindow coach_details "View recent run diagnostics..." opens the modeless reader cleanly
    window = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"), credentials=NoVault())
    try:
        window.trace_store.record_run("mw-run-1", sample_ollama)
        window._show_coach_details()
        window.open_run_diagnostics_button.click()
        application.processEvents()
        assert window.coach_response.reader.isVisible()
        assert window.coach_response.diagnostics_visible
        assert "qwen3.6:27b" in window.coach_response.reader_diagnostics_view.toPlainText()
        window.set_language("zh")
        assert window.open_run_diagnostics_button.text() == "查看最近运行诊断…"
        assert "查看最近运行诊断" in window.open_run_diagnostics_button.accessibleName()
    finally:
        set_global_language("en")
        window._close_approved = True
        window.close()
        window.deleteLater()
        application.processEvents()


def test_selective_coach_action_checklist_bidirectional_sync_and_accessibility(application, tmp_path) -> None:
    import numpy as np
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QAbstractItemView, QAbstractSpinBox, QComboBox, QScrollArea, QTextBrowser, QTextEdit, QWidget
    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, Finding, VerificationCheck
    from photocoach.coach_view import CoachResponsePanel
    from photocoach.i18n import set_global_language
    from photocoach.state import EditValues

    def _audit_dialog(dlg):
        assert dlg.accessibleName().strip()
        for sa in dlg.findChildren(QScrollArea):
            if sa.isVisibleTo(dlg):
                assert sa.focusPolicy() == Qt.FocusPolicy.NoFocus
                assert sa.horizontalScrollBar().maximum() == 0
        for te in dlg.findChildren(QTextEdit):
            if not isinstance(te, QTextBrowser):
                assert te.tabChangesFocus() is True
        tabbable = []
        for w in dlg.findChildren(QWidget):
            if not w.isVisibleTo(dlg) or not (w.focusPolicy() & Qt.FocusPolicy.TabFocus):
                continue
            if isinstance(w.parentWidget(), (QAbstractSpinBox, QComboBox)):
                continue
            if w.parentWidget() and isinstance(w.parentWidget().parentWidget(), QAbstractItemView):
                continue
            assert w.accessibleName().strip(), (w.metaObject().className(), w.objectName())
            pos = w.mapTo(dlg, QPoint(0, 0))
            tabbable.append((pos.y(), pos.x(), w))
        return tabbable

    def _walk_tabbable(dlg, start, allowed):
        chain = []
        cur = start
        seen = set()
        while id(cur) not in seen and len(seen) < 200:
            seen.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(dlg) and cur.isEnabled():
                if cur in allowed:
                    chain.append(cur)
            cur = cur.nextInFocusChain()
        return chain

    before_px = np.full((48, 72, 3), 80, dtype=np.uint8)
    full_trial_px = np.full((48, 72, 3), 150, dtype=np.uint8)
    subset_px = np.full((48, 72, 3), 118, dtype=np.uint8)

    base = EditValues()
    actions = resolve_actions(
        [
            {"operation": "add", "parameter": "exposure_ev", "value": 0.4},
            {"operation": "set_curve", "points": [[0.0, 0.0], [0.4, 0.48], [1.0, 1.0]]},
            {"operation": "set", "parameter": "color_mixer.blue.saturation", "value": -20.0},
            {"operation": "set", "parameter": "color_grading.shadows.saturation", "value": 0.2},
            {
                "operation": "create_mask",
                "kind": "radial",
                "name": "Subject Glow",
                "start": [0.2, 0.2],
                "end": [0.7, 0.8],
                "exposure_ev": 0.35,
                "warmth": 0.15,
                "highlights": 0.05,
                "shadows": 0.2,
                "inverted": False,
                "angle": 10.0,
                "feather": 0.7,
            },
            {"operation": "set", "parameter": "detail.sharpening", "value": 35.0},
        ],
        base,
    )
    plan = AgentPlan(
        "recommend",
        "Lift tone, tame blue saturation, add key glow, and crisp detail.",
        (Finding("center", "Slightly dim.", "Balanced multi-step polish.", "technical", "high"),),
        (VerificationCheck("whole", "mean_luminance", "increase", "Raise overall brightness."),),
        "Reduced preview only.",
    )
    report = AgentReport("review", True, current_preview=before_px, trial_preview=full_trial_px)
    fb = CoachFeedback(
        photo_id="photo-r28",
        session_id="sess-r28",
        state_version=1,
        main_change="Multi-group full retouch.",
        reason="Balances exposure, blue saturation, subject light, and detail.",
        next_step_or_stop="Review and toggle items in Preview trial.",
        observe_and_stop_when="Check highlight texture.",
        evidence=("Observed: balanced.",),
        actions=actions,
        agent_plan=plan,
        agent_report=report,
    )

    # 1. Coach panel height in MainWindow stays constant on multi-action show_feedback (drawer collapsed by default).
    win = MainWindow(settings_store=SettingsStore(tmp_path / "settings-r28.json"), credentials=NoVault())
    try:
        st = win.store.activate(Path("synthetic-r28.ARW"), "photo-r28")
        win._set_controls(True)
        win.resize(1280, 800)
        win.show()
        win.coach_collapse.click()
        application.processEvents()
        panel_h_before = win.coach_panel.height()
        fb_win = replace(fb, photo_id=st.photo_id, session_id=st.session_id, state_version=st.revision)
        win.coach_text.show_feedback(fb_win)
        application.processEvents()
        assert win.coach_panel.height() == panel_h_before
        assert win.coach_response.select_actions_button.isVisible()
        assert not win.coach_response.action_selector_panel.isVisible()
        assert win.coach_response.select_actions_button.text() == "Select (6/6)"
        sidebar = win.coach_response
        sidebar.set_action_item_selected(sidebar.selected_action_item_ids()[-1], False)
        for language in ("zh", "en"):
            win.set_language(language)
            application.processEvents()
            for button in (sidebar.apply_button, sidebar.trial_button, sidebar.select_actions_button, sidebar.more_button):
                assert button.width() >= button.sizeHint().width(), (language, button.text(), button.size())
    finally:
        win._close_approved = True
        win.close()
        win.deleteLater()
        application.processEvents()

    # 2. Bidirectional checklist sync, preview emissions, cache, EN/ZH switching, Tab chain & High-DPI bounds.
    from photocoach.theme import STYLE

    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    set_global_language("en")
    panel = CoachResponsePanel()
    panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    preview_requests = []
    subset_applies = []
    panel.trialSubsetPreviewRequested.connect(preview_requests.append)
    panel.applySubsetRequested.connect(lambda idx, ids, ov: subset_applies.append((idx, ids, ov)))
    try:
        panel.output.set_edit_values(base)
        panel.output.show_feedback(fb)
        panel.show()
        application.processEvents()

        item_ids = [it.id for it in panel._action_items]
        assert len(item_ids) == 6
        assert panel.selected_action_item_ids() == tuple(item_ids)
        assert panel.select_actions_button.text() == "Select (6/6)"
        assert panel.apply_button.text() == "Apply suggestion"

        # Expand bottom selector and verify zero raw tokens across checkboxes.
        panel.select_actions_button.click()
        application.processEvents()
        assert panel.action_selector_panel.isVisible()
        raw_tokens = (
            "exposure_ev",
            "detail.",
            "lens_corrections.",
            "color_mixer.",
            "color_grading.",
            "local_gradients.",
        )
        for cb in panel._panel_checkboxes.values():
            combined = f"{cb.full_text}\n{cb.toolTip()}\n{cb.accessibleName()}"
            for tok in raw_tokens:
                assert tok not in combined, (tok, combined)

        # Open TrialDialog and verify grouped checklist, sizing bounds, accessibility & Tab chain.
        panel.open_trial()
        application.processEvents()
        assert panel.trial_actions_panel.isVisible()
        assert panel.trial.minimumSizeHint().width() <= 460
        assert panel.trial.minimumSizeHint().height() <= 326
        trial_tabs = [w for _, _, w in _audit_dialog(panel.trial)]
        trial_chain = _walk_tabbable(panel.trial, panel.trial_mode_buttons["split"], trial_tabs)
        candidate_trial_order = [
            panel.trial_mode_buttons["split"],
            panel.trial_mode_buttons["hold"],
            panel.trial_mode_buttons["side_by_side"],
            panel.trial_before_source,
            panel.trial_zoom_buttons[1.0],
            panel.trial_zoom_buttons[2.0],
            panel.trial_zoom_buttons[3.0],
            panel.trial_compare,
            panel.trial_select_all,
            panel.trial_select_none,
            *[panel._trial_checkboxes[iid] for iid in item_ids],
            panel.trial_report,
            panel.trial_apply,
            panel.trial_refine_button,
            panel.trial_close,
        ]
        expected_trial_order = [
            w for w in candidate_trial_order
            if (w.focusPolicy() & Qt.FocusPolicy.TabFocus) and w.isVisibleTo(panel.trial) and w.isEnabled()
        ]
        assert trial_chain == expected_trial_order
        for must_have in (
            panel.trial_mode_buttons["split"],
            panel.trial_zoom_buttons[1.0],
            panel.trial_compare,
            panel.trial_select_none,
            *[panel._trial_checkboxes[iid] for iid in item_ids],
            panel.trial_report,
            panel.trial_apply,
            panel.trial_close,
        ):
            assert must_have in trial_chain
        assert preview_requests == []

        # Set zoom & split before toggling subset; verify subset preview preserves zoom & split.
        panel.trial_compare.set_zoom(2.0)
        panel.trial_compare.set_split_ratio(0.32)
        sharp_id = item_ids[-1]
        panel._trial_checkboxes[sharp_id].click()
        application.processEvents()
        assert not panel._panel_checkboxes[sharp_id].isChecked()
        assert panel.select_actions_button.text() == "Select (5/6)"
        assert panel.apply_button.text() == "Apply selected (5/6)"
        assert "Apply selected (5/6" in panel.trial_apply.text()
        assert preview_requests == [tuple(item_ids[:-1])]

        panel.set_trial_subset_preview(fb, tuple(item_ids[:-1]), subset_px)
        assert not panel.apply_button.isEnabled() and not panel.trial_apply.isEnabled()
        panel.set_trial_subset_preview(fb, tuple(item_ids[:-1]), replace(report, trial_preview=subset_px))
        application.processEvents()
        assert panel.trial_compare._zoom_factor == pytest.approx(2.0)
        assert panel.trial_compare._split_ratio == pytest.approx(0.32)
        assert panel.trial_compare._trial.pixelColor(4, 4).red() == 118

        # Switch to ZH and verify labels, zero raw tokens, preserved selection & preserved cached subset preview!
        panel.set_language("zh")
        set_global_language("zh")
        application.processEvents()
        assert panel.select_actions_button.text() == "选择项 (5/6)"
        assert panel.apply_button.text() == "应用已选 (5/6)"
        assert panel.apply_button.accessibleName() == "应用已选 (5/6)"
        assert "应用已选 (5/6)" in panel.reader_apply.accessibleName()
        assert "应用已选 (5/6" in panel.trial_apply.text()
        zh_all = panel.changes_label.text() + "\n" + panel.output.toPlainText()
        assert "invert False" not in zh_all
        assert "((0.0, 0.0)" not in zh_all
        assert "曝光" in zh_all and "正向" in zh_all
        assert panel.trial.minimumSizeHint().width() <= 460
        assert panel.trial.minimumSizeHint().height() <= 326
        _audit_dialog(panel.trial)
        for cb in panel._trial_checkboxes.values():
            combined = f"{cb.full_text}\n{cb.toolTip()}\n{cb.accessibleName()}"
            for tok in raw_tokens:
                assert tok not in combined, (tok, combined)
        assert len(preview_requests) == 1  # ZH switch hit the subset cache with 0 re-renders
        assert panel.trial_compare._trial.pixelColor(4, 4).red() == 118

        # Subset preview error state updates trial_subset_status without altering canvas comparison.
        panel.set_trial_subset_preview_error(tuple(item_ids[:-1]), "Worker aborted")
        assert "Worker aborted" in panel.trial_subset_status.text()
        assert panel.trial_compare._trial.pixelColor(4, 4).red() == 118
        assert panel.trial_apply.isEnabled()

        # Clear all ("None") shows Before image with 0 render requests and disables all Apply CTAs.
        panel.trial_select_none.click()
        application.processEvents()
        assert panel.selected_action_item_ids() == ()
        assert not panel.apply_button.isEnabled()
        assert not panel.reader_apply.isEnabled()
        assert not panel.trial_apply.isEnabled()
        assert panel.apply_button.text() == "应用已选 (0/6)"
        assert panel.trial_compare._trial.pixelColor(4, 4).red() == 80
        assert len(preview_requests) == 1

        # Restoring All -> unchecking Sharp hits cached 5/6 (0 new render requests), then Apply emits applySubsetRequested.
        req_count_before = len(preview_requests)
        panel.select_all_action_items()
        application.processEvents()
        assert len(preview_requests) == req_count_before
        panel._panel_checkboxes[sharp_id].click()
        application.processEvents()
        assert len(preview_requests) == req_count_before
        assert panel.trial_compare._trial.pixelColor(4, 4).red() == 118
        assert panel.trial_apply.isEnabled()
        panel.trial_apply.click()
        assert subset_applies == [(0, tuple(item_ids[:-1]), False)]
    finally:
        set_global_language("en")
        panel.trial.close()
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()


def test_trial_dialog_multi_candidate_switcher_compact_layout_bilingual_tab_chain_and_isolation(application):
    import numpy as np
    from photocoach.coach import CoachAction
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, TrialCandidate, TrialScore
    from photocoach.i18n import set_global_language
    from photocoach.state import EditValues
    from photocoach.theme import STYLE

    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    panel = CoachResponsePanel()
    panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    try:
        panel.resize(440, 740)
        panel.show()
        vals = EditValues()
        a1 = resolve_actions(
            [
                {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
                {"operation": "set", "parameter": "contrast", "value": 0.25},
            ],
            vals,
            (80, 60),
        )[0]
        a2 = resolve_actions(
            [
                {"operation": "add", "parameter": "exposure_ev", "value": 0.90},
                {"operation": "set", "parameter": "highlights", "value": -0.20},
            ],
            vals,
            (80, 60),
        )[0]
        before_px = np.full((32, 48, 3), 60, dtype=np.uint8)
        px1 = np.full((32, 48, 3), 120, dtype=np.uint8)
        px2 = np.full((32, 48, 3), 175, dtype=np.uint8)
        plan = AgentPlan("recommend", "Lift exposure safely", (), (), "")
        rep1 = AgentReport("review", True, current_preview=before_px, trial_preview=px1)
        rep2 = AgentReport("blocked", False, current_preview=before_px, trial_preview=px2)
        c1 = TrialCandidate(1, (a1,), plan, rep1, {}, TrialScore(88.5, 84.0, 0.0, 0.0, 4.5, 1, 1, 0, 0), action_label=a1.label, rendered=True)
        c2 = TrialCandidate(2, (a2,), plan, rep2, {}, TrialScore(34.0, 30.0, 4.0, 0.0, 0.0, 0, 1, 1, 1), action_label=a2.label, rendered=True)

        # 1) Single-trial feedback keeps candidate switcher hidden.
        single_fb = CoachFeedback(
            photo_id="a" * 64,
            session_id="s1",
            state_version=1,
            main_change="Lift exposure",
            reason="Too dark",
            next_step_or_stop="Apply or adjust",
            observe_and_stop_when="Check sky",
            evidence=("Center is underexposed.",),
            actions=(a1,),
            agent_plan=plan,
            agent_report=rep1,
            trial_candidates=(c1,),
        )
        panel.output.show_feedback(single_fb)
        panel._sync_reader()
        application.processEvents()
        assert not panel.trial_candidate_bar.isVisible()

        # Same edits can be checked twice against different expectations. A
        # stale blocked report must not override the final verified report.
        repeated = replace(single_fb, trial_candidates=(
            replace(c2, actions=(a1,), trial_index=1), replace(c1, trial_index=2),
        ))
        panel.output.show_feedback(repeated)
        application.processEvents()
        assert panel.active_trial_index == 2
        assert panel.selected_trial_action()[1] is rep1
        assert panel.apply_button.isEnabled()

        # 2) Two candidates (Trial 1 ★ vs blocked Trial 2): compact size, preserve zoom/split, checklist/cache isolation, amber CTA.
        two_fb = replace(single_fb, trial_candidates=(c1, c2))
        panel.output.show_feedback(two_fb)
        panel._sync_reader()
        panel.open_trial()
        application.processEvents()
        assert panel.trial_candidate_bar.isVisible()
        assert panel.active_trial_index == 1
        assert panel._trial_candidate_buttons[1].text() == "Trial 1 ★"
        assert panel._trial_candidate_buttons[2].text() == "Trial 2"
        assert panel.trial.minimumSizeHint().width() <= 460
        assert panel.trial.minimumSizeHint().height() <= 326

        panel.trial_compare.set_mode("split")
        panel.trial_compare.set_zoom(2.0)
        assert len(panel._action_items) == 2
        first_id = panel._action_items[0].id
        panel.set_action_item_selected(first_id, False)
        c1_subset = np.full((32, 48, 3), 140, dtype=np.uint8)
        panel.set_trial_subset_preview(two_fb, panel.selected_action_item_ids(), replace(rep1, trial_preview=c1_subset), trial_index=1)
        assert (id(two_fb), 1, panel.selected_action_item_ids()) in panel._subset_preview_cache

        # Switch to blocked Trial 2 -> zoom/split stay intact, apply_button disables, trial_apply switches to amber override CTA.
        panel.select_trial_candidate(2)
        application.processEvents()
        assert panel.active_trial_index == 2
        assert panel.trial_compare._mode == "split"
        assert panel.trial_compare._zoom_factor == pytest.approx(2.0)
        assert not panel.apply_button.isEnabled()
        assert panel.trial_apply.isEnabled()
        assert "anyway" in panel.trial_apply.text().lower()
        assert "apply_button" not in panel.trial_candidate_meta.text()
        assert "held" in panel.trial_candidate_meta.text()
        # Switching back restores Trial 1 ★'s partial selection & cached preview immediately without cross-talk.
        panel.select_trial_candidate(1)
        application.processEvents()
        assert panel.active_trial_index == 1
        assert len(panel.selected_action_item_ids()) == 1
        assert panel.apply_button.isEnabled()

        # 3) ZH language toggle + 8-candidate compact mode (`#1 ★`) stay inside compact bounds & keep clean Tab chain.
        cands_8 = tuple(
            TrialCandidate(
                i,
                resolve_actions([{"operation": "add", "parameter": "exposure_ev", "value": 0.1 * i}], vals, (80, 60)),
                plan,
                rep1 if i == 1 else AgentReport("review", True, current_preview=before_px, trial_preview=px1),
                {},
                TrialScore(95.0 - i, 85.0, 0.0, 0.0, 5.0, 1, 1, 0, 0),
                action_label=f"Pass {i}",
                rendered=True,
            )
            for i in range(1, 9)
        )
        eight_fb = replace(single_fb, actions=cands_8[0].actions, trial_candidates=cands_8)
        panel.output.show_feedback(eight_fb)
        set_global_language("zh")
        panel.set_language("zh")
        panel._sync_reader()
        application.processEvents()
        assert panel._trial_candidate_buttons[1].text() == "#1 ★"
        assert panel._trial_candidate_buttons[8].text() == "#8"
        assert "第 1 次试调" in panel._trial_candidate_buttons[1].accessibleName()
        assert panel.trial.minimumSizeHint().width() <= 460
        assert panel.trial.minimumSizeHint().height() <= 326
        assert panel._trial_candidate_buttons[1].nextInFocusChain() is panel._trial_candidate_buttons[2]

        # 4) Backtrack span formatting EN & ZH.
        from photocoach.agent_runtime import TraceSpan
        backtrack_span = TraceSpan(
            0,
            "reflect",
            "backtrack_to_best",
            0.0,
            10.0,
            "ok",
            detail={"from_trial_index": 2, "to_trial_index": 1},
        )
        assert "Trial #2" in format_agent_step_line(backtrack_span, zh=False)
        assert "回溯" in format_agent_step_line(backtrack_span, zh=True)

        # 5) inspect_region_diagnostics formatting EN & ZH (with and without source/grid detail).
        roi_span = TraceSpan(
            3,
            "tool_call",
            "inspect_region_diagnostics",
            120.0,
            18.0,
            "ok",
            detail={"nearest_grid_region": "center", "halo_risk": "high"},
        )
        en_line = format_agent_step_line(roi_span, zh=False)
        zh_line = format_agent_step_line(roi_span, zh=True)
        assert "diagnosed local region" in en_line.lower()
        assert "诊断局部选区" in zh_line

        en_live, en_hint = format_live_agent_step(1, 3, "inspect_region_diagnostics", "center", "waiting", zh=False)
        zh_live, zh_hint = format_live_agent_step(1, 3, "inspect_region_diagnostics", "center", "waiting", zh=True)
        assert "region diagnostics" in en_live.lower() and en_hint
        assert "局部区域诊断" in zh_live and zh_hint
    finally:
        set_global_language("en")
        panel.trial.close()
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()


def test_round31_trace_step_and_diagnostics_formatting():
    from photocoach.agent_runtime import TraceSpan
    from photocoach.telemetry import format_run_diagnostics_text, summarize_trace_diagnostics

    inv_span = TraceSpan(
        1,
        "tool_call",
        "inspect_presets_and_snapshots",
        10.0,
        5.0,
        "ok",
        detail={"scope": "all"},
    )
    osc_span = TraceSpan(
        2,
        "reflect",
        "oscillation_detected",
        18.0,
        1.0,
        "blocked",
        detail={"reason": "sign_reversal", "parameter": "exposure_ev"},
    )
    assert "inspected read-only presets & snapshots inventory" in format_agent_step_line(inv_span, zh=False).lower()
    assert "查询只读目录（全部预设与快照）" in format_agent_step_line(inv_span, zh=True)
    assert "parameter oscillation detected" in format_agent_step_line(osc_span, zh=False).lower()
    assert "检测到参数来回振荡" in format_agent_step_line(osc_span, zh=True)

    en_live, en_hint = format_live_agent_step(1, 3, "inspect_presets_and_snapshots", "presets", "waiting", zh=False)
    zh_live, zh_hint = format_live_agent_step(1, 3, "inspect_presets_and_snapshots", "presets", "waiting", zh=True)
    assert "presets & snapshots" in en_live.lower() and en_hint
    assert "预设与快照目录" in zh_live and zh_hint

    summary = summarize_trace_diagnostics({
        "run_id": "r31-diag",
        "protocol": "ollama",
        "model": "qwen3.6:27b",
        "turns_used": 3,
        "diagnostics": {
            "fault_recovery": {
                "schema_drifts_recovered": 2,
                "schema_drift_kinds": ["prefixed_tool_name", "wrapped_tool_arguments"],
                "repeated_tool_calls_blocked": 1,
                "mask_bounds_rejected": 1,
                "mask_coercions": 3,
                "oscillations_detected": 1,
                "forced_final_reason": "parameter_oscillation",
            },
        },
    })
    en_diag = format_run_diagnostics_text([summary], zh=False)
    zh_diag = format_run_diagnostics_text([summary], zh=True)
    assert "Fault recovery:" in en_diag
    assert "schema drift=2" in en_diag and "repeats blocked=1" in en_diag and "forced final=parameter oscillation" in en_diag
    assert "容错自愈：" in zh_diag
    assert "协议容错=2" in zh_diag and "重复拦截=1" in zh_diag and "强制收敛=参数振荡" in zh_diag




def test_round35_trial_dialog_refine_candidate_ui_and_drift_notice(application):
    import numpy as np
    from photocoach.agent_runtime import TraceSpan
    from photocoach.coach_actions import CANDIDATE_STEER_ORDER, resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, TrialCandidate, TrialScore
    from photocoach.i18n import set_global_language
    from photocoach.state import EditValues
    from photocoach.theme import STYLE

    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    panel = CoachResponsePanel()
    panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    try:
        panel.resize(440, 740)
        panel.show()
        vals = EditValues(base_rendering="natural_v1")
        panel.output.set_edit_values(vals)

        a1 = resolve_actions([
            {"operation": "set", "parameter": "exposure_ev", "value": 0.30},
            {"operation": "set", "parameter": "highlights", "value": -0.20},
            {"operation": "set", "parameter": "vibrance", "value": 0.22},
        ], vals, (80, 60))[0]
        a2 = resolve_actions([
            {"operation": "set", "parameter": "contrast", "value": 0.14},
            {
                "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                "start": [0.25, 0.25], "end": [0.75, 0.75],
                "exposure_ev": 0.35, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
                "inverted": False, "angle": 0.0, "feather": 0.75,
                "luma_min": 0.0, "luma_max": 0.70, "luma_feather": 0.10, "edge_aware": True,
            },
        ], vals, (80, 60))[0]

        before_px = np.full((40, 60, 3), 90, dtype=np.uint8)
        trial_px1 = np.full((40, 60, 3), 120, dtype=np.uint8)
        trial_px2 = np.full((40, 60, 3), 130, dtype=np.uint8)
        plan = AgentPlan("recommend", "Balance highlights and subject.", (), (), "")
        score1 = TrialScore(88.5, 82.0, 0.0, 0.0, 6.5, 1, 1, 0, 0, False, "clean")
        score2 = TrialScore(91.0, 84.0, 0.0, 0.0, 7.0, 1, 1, 0, 0, False, "best")
        rep1 = AgentReport("review", True, current_preview=before_px, trial_preview=trial_px1, score=score1)
        rep2 = AgentReport("review", True, current_preview=before_px, trial_preview=trial_px2, score=score2)
        c1 = TrialCandidate(1, (a1,), plan, rep1, {}, score1, a1.label, True)
        c2 = TrialCandidate(2, (a2,), plan, rep2, {}, score2, a2.label, True)

        fb = CoachFeedback(
            "p1", "s1", 1, "Proposed multi-candidate look.", "Reason.", "Next.", "Watch.",
            ("Observed.",), answer="Two candidates ready.", question="Balance light.",
            actions=(a2,), agent_plan=plan, agent_report=rep2, trial_candidates=(c1, c2),
        )
        panel.output.show_feedback(fb)
        panel.open_trial()
        application.processEvents()

        # Compact minimumSizeHint <= 460x326 in EN & ZH
        hint_en = panel.trial.minimumSizeHint()
        assert hint_en.width() <= 460 and hint_en.height() <= 326, f"EN hint too large: {hint_en}"
        assert panel.trial_refine_button.isVisible() and panel.trial_refine_button.isEnabled()
        assert panel.trial_refine_button.text() == "Refine…"
        assert list(panel.trial_refine_actions) == list(CANDIDATE_STEER_ORDER)
        # Tab order places trial_refine_button between trial_apply and trial_close
        assert panel.trial_apply.nextInFocusChain() is panel.trial_refine_button
        assert panel.trial_refine_button.nextInFocusChain() is panel.trial_close

        # Trial #2 has a local mask -> tighter_mask enabled; switching to Trial #1 (no mask) disables tighter_mask
        assert panel.trial_refine_actions["tighter_mask"].isEnabled() is True
        panel.select_trial_candidate(1)
        application.processEvents()
        assert panel.trial_refine_actions["tighter_mask"].isEnabled() is False

        # Switch back to Trial #2 and uncheck its mask item -> tighter_mask disables for partial light-only subset
        panel.select_trial_candidate(2)
        mask_item_id = next(it.id for it in panel._action_items if it.group == "local_masks")
        panel.set_action_item_selected(mask_item_id, False)
        application.processEvents()
        assert panel.trial_refine_actions["tighter_mask"].isEnabled() is False

        # Unchecking ALL items (0 selected) disables Refine… and blocks request_candidate_refine
        panel.clear_action_items()
        application.processEvents()
        assert not panel.trial_refine_button.isEnabled()
        assert panel.request_candidate_refine("protect_highlights") == ""
        # Re-select light-only item for partial refine test below
        light_item_id = next(it.id for it in panel._action_items if it.group == "light")
        panel.set_action_item_selected(light_item_id, True)
        application.processEvents()
        assert panel.trial_refine_button.isEnabled()

        # Check ZH localization & compact minimumSizeHint <= 460x326
        set_global_language("zh")
        panel.set_language("zh")
        application.processEvents()
        hint_zh = panel.trial.minimumSizeHint()
        assert hint_zh.width() <= 460 and hint_zh.height() <= 326, f"ZH hint too large: {hint_zh}"
        assert panel.trial_refine_button.text() == "继续微调…"
        assert panel.trial_refine_actions["protect_highlights"].text() == "高光层次更细腻"
        assert panel.trial_refine_actions["tighter_mask"].text() == "收紧蒙版羽化"

        # Trigger refine on partial subset (Contrast only) -> emits question + ref_ctx with selected_subset_only=True
        emitted: list[tuple[str, object]] = []
        panel.refineRequested.connect(lambda q, ctx: emitted.append((q, ctx)))
        q_text = panel.request_candidate_refine("protect_highlights")
        application.processEvents()
        assert q_text and not panel.trial.isVisible()
        assert len(emitted) == 1
        assert emitted[0][0] == q_text
        ref_ctx = emitted[0][1]
        assert isinstance(ref_ctx, dict)
        assert ref_ctx["steer_id"] == "protect_highlights"
        assert ref_ctx["trial_index"] == 2
        assert ref_ctx["selected_subset_only"] is True
        assert panel.pending_refine_steer == "protect_highlights"

        # Matching refined reply with 2 candidates (Trial 1 drifted, Trial 2 clean) updates drift note per selected candidate
        drift_msgs: list[str] = []
        panel.refineDriftEvaluated.connect(drift_msgs.append)
        drifted_act = resolve_actions([
            {"operation": "set", "parameter": "contrast", "value": 0.14},
            {"operation": "set", "parameter": "highlights", "value": -0.35},
            {"operation": "set", "parameter": "saturation", "value": 1.35},
        ], vals, (80, 60))[0]
        refined_act = resolve_actions([
            {"operation": "set", "parameter": "contrast", "value": 0.14},
            {"operation": "set", "parameter": "highlights", "value": -0.35},
        ], vals, (80, 60))[0]
        rep_drift = AgentReport("review", True, current_preview=before_px, trial_preview=trial_px1, score=score1)
        rep_ref = AgentReport("review", True, current_preview=before_px, trial_preview=trial_px2, score=score2)
        rc1 = TrialCandidate(1, (drifted_act,), plan, rep_drift, {}, score1, drifted_act.label, True)
        rc2 = TrialCandidate(2, (refined_act,), plan, rep_ref, {}, score2, refined_act.label, True)
        fb_ref = CoachFeedback(
            "p1", "s1", 1, "Refined highlights.", "Reason.", "Next.", "Watch.",
            ("Observed.",), answer="Refined highlights cleanly.", question=q_text,
            actions=(refined_act,), agent_plan=plan, agent_report=rep_ref, trial_candidates=(rc1, rc2),
        )
        panel.output.show_feedback(fb_ref)
        panel.open_trial()
        application.processEvents()
        assert panel.last_refine_drift is not None and panel.last_refine_drift["within_scope"] is True
        assert len(drift_msgs) == 1 and "在范围内保持风格一致" in drift_msgs[0]
        assert "在范围内保持风格一致" in panel.trial_report.toPlainText()
        # Switching to drifted Trial #1 dynamically displays drift detected on Trial #1's report
        panel.select_trial_candidate(1)
        application.processEvents()
        assert "检测到风格偏移" in panel.trial_report.toPlainText()
        panel.select_trial_candidate(2)
        # Switching back to EN re-renders drift note in English
        set_global_language("en")
        panel.set_language("en")
        application.processEvents()
        assert "Refinement check (More nuanced highlights): stayed within scope" in panel.trial_report.toPlainText()

        # Applied state hides trial_refine_button; stale state disables it
        panel.output.set_edit_values(EditValues(base_rendering="natural_v1", contrast=0.14, highlights=-0.35))
        application.processEvents()
        assert panel.trial_refine_button.isHidden()

        # Trace formatting for observe span with candidate refinement
        obs_span = TraceSpan(0, "observe", "context_ready", 0.0, 2.0, "ok", detail={"tools": 9, "has_candidate_refinement": True})
        assert "candidate refine" in format_agent_step_line(obs_span, zh=False).lower()
        assert "候选微调" in format_agent_step_line(obs_span, zh=True)
    finally:
        set_global_language("en")
        panel.trial.close()
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()


def test_round41_run_diagnostics_surfaces_steering_and_backtrack_in_reader(application):
    from PySide6.QtWidgets import QApplication
    from photocoach.i18n import set_global_language
    from photocoach.telemetry import summarize_trace_diagnostics
    from photocoach.theme import STYLE

    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    records = [
        summarize_trace_diagnostics({
            "run_id": "r41-clean",
            "protocol": "ollama",
            "model": "qwen3.6:27b",
            "turns_used": 3,
            "tool_calls_used": 2,
            "trial_renders_used": 2,
            "decision": "recommend",
            "can_apply": True,
            "diagnostics": {
                "per_turn": [{"turn": 1, "status": "final"}],
                "candidate_refinement": {
                    "steer_id": "protect_highlights",
                    "trial_index": 2,
                    "selected_subset_only": True,
                    "has_proposal": True,
                    "within_scope": True,
                    "changed": ["highlights", "whites"],
                    "out_of_scope": [],
                    "magnitude_violations": [],
                    "secret_path": r"C:\Users\alice\r41_secret.ARW",
                },
                "backtracked_trial": {
                    "from_trial_index": 2,
                    "to_trial_index": 1,
                    "from_score": 68.4,
                    "to_score": 91.2,
                    "reason": "final_score_regressed",
                },
            },
        }),
        summarize_trace_diagnostics({
            "run_id": "r41-drift",
            "protocol": "gemini",
            "model": "gemini-3.8-flash",
            "turns_used": 2,
            "tool_calls_used": 1,
            "trial_renders_used": 1,
            "decision": "recommend",
            "can_apply": False,
            "diagnostics": {
                "per_turn": [{"turn": 1, "status": "final"}],
                "candidate_refinement": {
                    "steer_id": "keep_colors",
                    "trial_index": 1,
                    "selected_subset_only": False,
                    "has_proposal": True,
                    "within_scope": False,
                    "changed": ["saturation", "exposure_ev"],
                    "out_of_scope": ["saturation"],
                    "magnitude_violations": ["exposure_ev"],
                },
            },
        }),
        summarize_trace_diagnostics({
            "run_id": "r41-plain",
            "protocol": "ollama",
            "model": "qwen3.6:27b",
            "turns_used": 1,
            "decision": "stop",
            "can_apply": False,
            "diagnostics": {"per_turn": [{"turn": 1, "status": "final"}]},
        }),
    ]
    panel = CoachResponsePanel(diagnostics_provider=lambda: records)
    panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    try:
        panel.resize(440, 740)
        panel.show()
        panel.open_reader()
        panel.open_diagnostics()
        panel.reader.resize(620, 480)
        application.processEvents()

        en_html = panel.reader_diagnostics_view.toHtml()
        en_plain = panel.reader_diagnostics_view.toPlainText()
        assert panel.reader_diagnostics_view.horizontalScrollBar().maximum() == 0
        assert "Candidate refinement:" in en_plain
        assert "Trial backtrack:" in en_plain
        assert "More nuanced highlights" in en_plain
        assert "style drift" in en_plain
        assert "#9fc6ff" in en_html and "#f1c58c" in en_html
        for bad in ("r41_secret", "exposure_ev", "protect_highlights", "keep_colors"):
            assert bad not in en_plain and bad not in en_html

        panel.copy_diagnostics()
        copied_en = QApplication.clipboard().text()
        assert "Candidate refinement:" in copied_en and "Trial backtrack:" in copied_en
        assert panel.reader_diagnostics_copy.text() == "Copied"

        set_global_language("zh")
        panel.set_language("zh")
        application.processEvents()
        zh_html = panel.reader_diagnostics_view.toHtml()
        zh_plain = panel.reader_diagnostics_view.toPlainText()
        assert panel.reader_diagnostics_view.horizontalScrollBar().maximum() == 0
        assert "候选微调：" in zh_plain
        assert "试调回退：" in zh_plain
        assert "高光层次更细腻" in zh_plain
        assert "风格偏移" in zh_plain
        assert "#9fc6ff" in zh_html and "#f1c58c" in zh_html
        for bad in ("r41_secret", "exposure_ev", "protect_highlights", "keep_colors"):
            assert bad not in zh_plain and bad not in zh_html

        panel.copy_diagnostics()
        copied_zh = QApplication.clipboard().text()
        assert "候选微调：" in copied_zh and "试调回退：" in copied_zh
        assert panel.reader_diagnostics_copy.text() == "已复制"
    finally:
        set_global_language("en")
        panel.trial.close()
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()


def test_coach_response_diagnostic_notice_and_partial_abort_banner_bilingual(application, monkeypatch):
    from photocoach.agent_runtime import TraceSpan
    from photocoach.api_coach import ApiError
    from photocoach.budget import BudgetExceeded
    from photocoach.coach_view import (
        agent_trace_summary,
        build_budget_shortfall_notice,
        build_single_photo_error_notice,
        format_agent_step_line,
    )
    from photocoach.i18n import localize_budget_reason, set_global_language

    # All 5 SessionBudget messages localize cleanly in ZH without altering EN
    budget_samples = [
        "Session request limit reached (failed and in-flight calls count).",
        "Earlier session costs are unknown; a dollar cap cannot authorize another request.",
        "Session dollar allocation limit reached. Actual provider charges may differ.",
        "Session request limit allows 1 more calls, fewer than the selected 3 agent turns.",
        "Session dollar allocation limit cannot cover up to 4 agent turns. Reduce max turns or raise the budget.",
    ]
    for msg in budget_samples:
        assert localize_budget_reason(msg, zh=False) == msg
        zh_msg = localize_budget_reason(msg, zh=True)
        assert zh_msg != msg and any("\u4e00" <= ch <= "\u9fff" for ch in zh_msg)

    # Hostile HTML/path/secret sanitization inside error notice & never exposing arbitrary exceptions
    hostile_exc = BudgetExceeded(r"Session request limit reached <img src=x> C:\Private\7C204108.ARW key=sk-secret9876543210")
    h_notice = build_single_photo_error_notice(hostile_exc, protocol="gemini")
    assert h_notice["kind"] == "budget"
    assert h_notice["show_diagnostics_link"] and h_notice["show_budget_link"]
    assert "7C204108.ARW" not in h_notice["detail_en"] and "sk-secret9876543210" not in h_notice["detail_en"]

    secret_err = OSError("never-display-secret-key")
    s_notice = build_single_photo_error_notice(secret_err, protocol="gemini")
    assert "never-display-secret-key" not in s_notice["detail_en"]
    assert "never-display-secret-key" not in s_notice["detail_zh"]
    assert s_notice["show_diagnostics_link"] and not s_notice["show_budget_link"]

    wrapped_budget = ApiError("rate_limit")
    wrapped_budget.__cause__ = BudgetExceeded("Session request limit reached (failed and in-flight calls count).")
    w_notice = build_single_photo_error_notice(wrapped_budget, protocol="gemini")
    assert w_notice["kind"] == "budget" and w_notice["show_budget_link"]

    provider_429 = ApiError("rate_limit")
    p_notice = build_single_photo_error_notice(provider_429, protocol="gemini")
    assert p_notice["kind"] == "error" and not p_notice["show_budget_link"]
    assert "Rate limit reached" in p_notice["detail_en"]

    # Aborted span labels & trace summary formatting
    abort_span = TraceSpan(1, "abort", "budget_exhausted", 0.0, 0.0, "blocked", detail={"reason": "Session request limit reached (failed and in-flight calls count)."})
    assert "session budget limit reached" in format_agent_step_line(abort_span, zh=False)
    assert "已达会话预算上限" in format_agent_step_line(abort_span, zh=True)
    assert "budget limit" in agent_trace_summary((abort_span,), zh=False)
    assert "预算已满提前结束" in agent_trace_summary((abort_span,), zh=True)

    # Non-budget partial abort localizes cleanly in ZH banner instead of leaking raw English ApiError text
    timeout_span = TraceSpan(2, "abort", "turn_2_timeout", 50.0, 0.0, "blocked", detail={"reason": "Analysis timed out. No retry was made."})
    assert "第 2 轮请求超时" in format_agent_step_line(timeout_span, zh=True)
    from photocoach.coach_view import format_abort_reason_text
    assert "第 2 轮请求超时" in format_abort_reason_text("turn_2_timeout", "Analysis timed out. No retry was made.", zh=True)

    diag_calls = []
    budget_calls = []
    panel = CoachResponsePanel(diagnostics_provider=lambda: [])
    panel.budgetSettingsRequested.connect(lambda: budget_calls.append(True))
    orig_open_diag = panel.open_diagnostics
    panel.open_diagnostics = lambda: (diag_calls.append(True), orig_open_diag())
    try:
        panel.resize(360, 540)
        panel.show()
        panel.output.show_diagnostic_notice(**h_notice)
        application.processEvents()
        assert panel.diagnostics_button.isVisible() and panel.budget_settings_button.isVisible()
        assert panel.output.horizontalScrollBar().maximum() == 0
        assert "<img src=x>" not in panel.output.toHtml()
        assert "&lt;img src=x&gt;" in panel.output.toHtml()
        assert "7C204108.ARW" not in panel.output.toPlainText()

        panel.output.anchorClicked.emit(QUrl("photocoach:diagnostics"))
        panel.output.anchorClicked.emit(QUrl("photocoach:budget"))
        assert len(diag_calls) == 1 and len(budget_calls) == 1

        set_global_language("zh")
        panel.set_language("zh")
        application.processEvents()
        assert panel.diagnostics_button.text() == "运行诊断…"
        assert panel.budget_settings_button.text() == "调整预算…"
        assert "提前中止" in panel.output.toPlainText()

        # Partial aborted run keeps feedback + action buttons + shows amber callout banner (and local AI wording)
        fb_abort = feedback(answer="Partial verified trial.")
        fb_abort = replace(fb_abort, agent_trace=(abort_span,))
        panel.output.show_feedback(fb_abort)
        application.processEvents()
        assert not panel.diagnostics_button.isVisible()
        assert not panel.budget_settings_button.isVisible()
        assert "提前中止" in panel.output.toPlainText()
        assert "会话预算已满" in panel.output.toPlainText()
        assert "调整会话预算…" in panel.output.toPlainText()
        assert "提前中止：" in panel.output.response_text()
        assert "photocoach:diagnostics" in panel.output.toHtml()
        assert "photocoach:budget" in panel.output.toHtml()
        panel.output.set_budget_action_kind("local_ai")
        application.processEvents()
        assert "打开本地模型设置…" in panel.output.toPlainText()
        panel.open_reader()
        application.processEvents()
        panel.reader_output.anchorClicked.emit(QUrl("photocoach:budget"))
        application.processEvents()
        assert not panel.reader.isVisible() and len(budget_calls) == 2

        # Pre-send shortfall notice cleanly renders cancelled amber style & local AI button wording
        panel.output.show_diagnostic_notice(
            **build_budget_shortfall_notice(
                "Session request limit allows 1 more calls, fewer than the selected 3 agent turns.",
                cancelled=True,
                is_local=True,
            )
        )
        application.processEvents()
        assert panel.budget_settings_button.text() == "本地模型…"
    finally:
        set_global_language("en")
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()


def test_format_agent_step_line_round50_conflict_and_convergence():
    from photocoach.agent_runtime import TraceSpan

    conflict_span = TraceSpan(
        step_index=1, node="tool_call", name="propose_and_preview_trial",
        started_ms=0.0, duration_ms=2.0, status="blocked",
        detail={"error": "action_conflict", "conflict_codes": ["exposure_curve_conflict"]},
    )
    conv_span = TraceSpan(
        step_index=4, node="reflect", name="reedit_converged",
        started_ms=0.0, duration_ms=1.0, status="ok",
        detail={"best_trial_index": 3, "convergence_state": "converged"},
    )
    assert "conflicting actions" in format_agent_step_line(conflict_span, zh=False).lower()
    assert "参数冲突" in format_agent_step_line(conflict_span, zh=True)
    assert "Trial #3" in format_agent_step_line(conv_span, zh=False) and "converged" in format_agent_step_line(conv_span, zh=False).lower()
    assert "已收敛" in format_agent_step_line(conv_span, zh=True) and "第 3 次试调" in format_agent_step_line(conv_span, zh=True)


def test_trial_candidate_panel_multi_factor_star_and_near_duplicate_meta(application):
    import numpy as np
    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, CheckResult, TrialCandidate, TrialScore, VerificationCheck
    from photocoach.coach_view import CoachResponsePanel
    from photocoach.i18n import set_global_language
    from photocoach.state import EditValues
    from photocoach.theme import STYLE

    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    set_global_language("en")
    panel = CoachResponsePanel()
    panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    try:
        vals = EditValues(base_rendering="natural_v1")
        px_before = np.full((32, 48, 3), 90, dtype=np.uint8)
        px_after = np.full((32, 48, 3), 120, dtype=np.uint8)
        plan = AgentPlan("recommend", "Lift exposure", (), (), "Check highlights")
        obs = CheckResult(VerificationCheck("center", "mean_luminance", "increase", "Brighter"), 0.1, 0.2, "observed")
        rep = AgentReport("review", True, checks=(obs,), current_preview=px_before, trial_preview=px_after)

        a1 = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.30}], vals, (80, 60))
        a2 = resolve_actions([{"operation": "set", "parameter": "exposure_ev", "value": 0.32}], vals, (80, 60))
        # Same score (84.0), but Trial 1 has 0 warnings while newer Trial 2 has 1 warning -> Trial 1 wins ★
        c1 = TrialCandidate(1, a1, plan, rep, {}, TrialScore(84.0, 80.0, 0.0, 0.0, 4.0, 1, 1, 0, 0), action_label="Exp +0.30", rendered=True)
        c2 = TrialCandidate(2, a2, plan, rep, {}, TrialScore(84.0, 80.0, 0.0, 0.0, 4.0, 1, 1, 1, 0), action_label="Exp +0.32", rendered=True)
        fb = CoachFeedback(
            photo_id="p", session_id="s", state_version=1,
            main_change="Lift", reason="Dark", next_step_or_stop="Apply", observe_and_stop_when="Check",
            evidence=("Dim",), actions=a1, agent_plan=plan, agent_report=rep, trial_candidates=(c1, c2),
        )
        panel.output.set_edit_values(vals)
        panel.output.show_feedback(fb)
        panel.open_trial()
        application.processEvents()
        assert panel._trial_candidate_buttons[1].text() == "Trial 1 ★"
        assert panel._trial_candidate_buttons[2].text() == "Trial 2"

        panel.select_trial_candidate(2)
        application.processEvents()
        assert "similar to Trial 1" in panel.trial_candidate_meta.text()
        assert panel.trial.minimumSizeHint().width() <= 460
        assert panel.trial.minimumSizeHint().height() <= 326

        set_global_language("zh")
        panel.set_language("zh")
        application.processEvents()
        assert "与试调 1 相近" in panel.trial_candidate_meta.text()
    finally:
        set_global_language("en")
        panel.trial.close()
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        application.processEvents()
