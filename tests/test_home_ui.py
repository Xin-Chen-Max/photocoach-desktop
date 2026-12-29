"""Gallery launcher, read-only example, project history and return-to-edit contracts."""
import json

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from photocoach.app import MainWindow
from photocoach.settings import MAX_UI_PREFERENCES_BYTES, SettingsError, SettingsStore
from photocoach.theme import configure_appearance


def settle():
    for _ in range(5):
        QApplication.processEvents()


@pytest.fixture
def launcher(tmp_path, qt_application_session, monkeypatch):
    configure_appearance(qt_application_session)
    view = MainWindow(settings_store=SettingsStore(tmp_path / "ui" / "settings.json"))
    monkeypatch.setattr(view, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(view, "request_detail", lambda *a, **k: None)
    view.resize(1280, 800)
    view.show()
    view.activateWindow()
    settle()
    yield view
    view._close_approved = True
    view.close()
    view.deleteLater()
    settle()


def test_history_is_small_local_clearable_and_does_not_probe_sources(tmp_path):
    store = SettingsStore(tmp_path / "ui" / "config.json")
    assert store.load_recent_projects() == ()
    one, two, three, four = (tmp_path / name for name in
                            ("1.photocoach", "山 & 水.photocoach", "three.json", "4.PHOTOCOACH"))
    one.write_text("leave this project unchanged", encoding="utf-8")
    for path in (one, two, three, four, two):
        store.remember_project(path)
    assert not store.path.exists() and not store.ui_preferences_path.exists()
    expected = (two, four, three)
    assert SettingsStore(store.path).load_recent_projects() == expected
    for path in (tmp_path / "image.NEF", tmp_path / "photo.jpg", store.path, store.recent_projects_path,
                 store.ui_preferences_path, store.agent_preferences_path):
        assert store.remember_project(path) == expected
    assert store.remember_project(None) == () and store.load_recent_projects() == ()
    assert one.read_text(encoding="utf-8") == "leave this project unchanged"
    assert not two.exists() and not four.exists()


@pytest.mark.parametrize("value", [
    b'{"version":1,"version":1,"paths":[]}', b'{"version":1,"paths":["relative.photocoach"]}',
    b'{"version":true,"paths":[]}', b'{"version":2,"paths":[]}', b'{"version":1,"paths":[],"other":1}',
    b"\xff", b" " * (MAX_UI_PREFERENCES_BYTES + 1),
])
def test_corrupt_history_is_never_silently_replaced(tmp_path, value):
    store = SettingsStore(tmp_path / "config.json")
    store.recent_projects_path.write_bytes(value)
    with pytest.raises(SettingsError):
        store.remember_project(tmp_path / "new.photocoach")
    assert store.recent_projects_path.read_bytes() == value


def test_invalid_recent_targets_and_duplicates(tmp_path):
    store = SettingsStore(tmp_path / "config.json")
    project = str(tmp_path / "one.photocoach")
    for paths in ([project, project], [str(tmp_path / "photo.ARW")], [str(store.path)],
                  [str(store.recent_projects_path)], [str(store.ui_preferences_path)],
                  [str(store.agent_preferences_path)], [str(tmp_path / "\ud800.json")], [project] * 4):
        store.recent_projects_path.write_text(json.dumps({"version": 1, "paths": paths}), encoding="utf-8")
        with pytest.raises(SettingsError):
            store.load_recent_projects()


def test_history_never_opens_a_conflicting_settings_file(tmp_path):
    store = SettingsStore(tmp_path / "recent_projects.json")
    with pytest.raises(SettingsError):
        store.load_recent_projects()
    with pytest.raises(SettingsError):
        store.remember_project(tmp_path / "edit.photocoach")
    assert not store.path.exists()


def test_responsive_launcher_with_recents_and_resume(launcher, tmp_path):
    w = launcher
    h = w.home
    assert h.isVisible() and not w.editor_page.isVisible() and not h.resume.isVisible()
    assert not h.recent_panel.isVisible()
    h.set_recent((tmp_path / ("Autumn" * 20 + ".photocoach"), tmp_path / "二.json", tmp_path / "3.photocoach"))
    h.set_session(True, True)
    for lang in ("zh", "en"):
        w.set_language(lang)
        for width, height in ((1920, 1080), (1280, 800), (1000, 700)):
            w.resize(width, height)
            settle()
            assert h.scroll.horizontalScrollBar().maximum() == 0
            assert h.scroll.verticalScrollBar().maximum() == 0
            assert h.open_raw.height() >= 52 and h.project.height() >= 56
            assert h.open_raw.detail.height() < h.open_raw.height() - 8
            assert h.recents[0].name.text().endswith("photocoach")
            assert len(h.recents[0].name.text()) < len(h.recents[0].accessibleName())
            for row in (h.open_raw, h.project, h.batch, h.resume):
                assert row.name.text() == row.accessibleName()
                assert row.name.width() >= row.name.fontMetrics().horizontalAdvance(row.name.text())
                assert row.height() >= row.name.sizeHint().height()
    assert not w.store.current and not w._active and not w._network_active


def test_comparison_drag_keys_and_exit_leave_document_alone(launcher):
    w = launcher
    sample = w.home.sample
    assert not sample.before.isNull() and sample.before.size() == sample.after.size()
    assert sample.before != sample.after
    sample.compare.click()
    assert sample.value() == 50
    QTest.keyClick(sample, Qt.Key.Key_Right)
    assert sample.value() == 51
    QTest.mousePress(sample, Qt.MouseButton.LeftButton, pos=sample.rect().center())
    QTest.mouseMove(sample, QPoint(sample.width() // 4, 100))
    QTest.mouseRelease(sample, Qt.MouseButton.LeftButton, pos=QPoint(sample.width() // 4, 100))
    assert sample.value() == 25
    QTest.mouseDClick(sample, Qt.MouseButton.LeftButton)
    assert sample.value() == 50
    QTest.mousePress(sample, Qt.MouseButton.LeftButton, pos=sample.rect().center())
    assert sample.isSliderDown()
    QTest.keyClick(sample, Qt.Key.Key_Escape)
    assert not sample.isSliderDown()
    QTest.mouseRelease(sample, Qt.MouseButton.LeftButton)
    assert not sample.compare.isChecked() and sample.compare.hasFocus()
    assert w.store.current is None and not w.store.events and not w._active and not w._network_active


def test_clicking_sample_reveals_the_curve_and_localized_controls(launcher):
    w = launcher
    sample = w.home.sample
    assert not sample.lesson.isVisible()
    QTest.mouseClick(sample, Qt.MouseButton.LeftButton, pos=QPoint(sample.width() // 4, 100))
    settle()
    assert sample.compare.isChecked() and sample.value() == 25 and sample.hasFocus()
    assert sample.lesson.isVisible() and "midtones" in sample.effect.text()
    for lang, text in (("zh", "中间调"), ("en", "midtones")):
        w.set_language(lang)
        w.resize(1000, 700)
        settle()
        assert text in sample.effect.text() and sample.value() == 25
        assert sample.instruction.width() >= sample.instruction.sizeHint().width()
        assert sample.lesson.y() > sample.height() / 2 + 16
        assert sample.credit.isVisible() and sample.caption.isVisible()
    QTest.keyClick(sample, Qt.Key.Key_Escape)
    assert not sample.lesson.isVisible() and sample.compare.hasFocus()
    assert not w.store.current and not w.store.events and not w.api_budget.attempts


def test_home_routes_real_actions_and_drops(launcher, tmp_path, monkeypatch):
    w = launcher
    h = w.home
    calls = []
    paths = iter((tmp_path / "image.NEF", tmp_path / "edit.photocoach"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(next(paths)), ""))
    monkeypatch.setattr(w, "open_raw", lambda path: calls.append(("raw", path)))
    monkeypatch.setattr(w, "open_project", lambda path: calls.append(("project", path)))
    h.open_raw.click()
    h.project.click()
    assert calls == [("raw", tmp_path / "image.NEF"), ("project", tmp_path / "edit.photocoach")]
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(tmp_path / "sample.NEF"))])
    drag = QDragEnterEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    w.dragEnterEvent(drag)
    assert drag.isAccepted() and h.panel.property("dragActive")
    w.dragLeaveEvent(QDragLeaveEvent())
    assert not h.panel.property("dragActive")
    h.language.click()
    assert h.title.text() == "开始修图"
    for button, name in ((h.shortcuts, "shortcuts_dialog"), (h.coach, "coach_selection"), (h.batch, "_batch_dialog")):
        button.click()
        settle()
        dialog = getattr(w, name)
        assert dialog.isVisible()
        dialog.close()
    assert not w._network_active and not w.store.current


def test_suspended_edit_shortcuts_discard_guards_and_resume(launcher, tmp_path, monkeypatch):
    w = launcher
    w.store.activate(tmp_path / "test.NEF", "return-to-edit")
    w._set_controls(True)
    w.change_exposure(40)
    w._finish_gesture()
    w.question.setText("Keep this draft")
    state = w.store.current
    events = list(w.store.events)
    assert w.store.dirty
    project = tmp_path / "resume.photocoach"
    project.write_text("not touched", encoding="utf-8")
    w._update_recent(project)
    w.home_button.click()
    settle()
    assert w.home.resume.hasFocus() and w.home.resume.detail.text() == "Unsaved"
    warnings, opened, saves = [], [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args) or QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (saves.append(a) or "", ""))
    monkeypatch.setattr(w, "open_project", opened.append)
    for key in (Qt.Key.Key_Z, Qt.Key.Key_Y, Qt.Key.Key_S):
        QTest.keyClick(w.home.resume, key, Qt.KeyboardModifier.ControlModifier)
    assert not saves and w.store.current is state and w.store.events == events
    w.home.recents[0].click()
    w._open_batch_review_target(project)
    assert len(warnings) == 2 and not opened and w.home.isVisible()
    assert w.store.current is state and w.store.dirty and w.store.events == events
    w.home.clear.click()
    assert not w.home.recent_panel.isVisible() and w.ui_settings_store.load_recent_projects() == ()
    assert project.read_text(encoding="utf-8") == "not touched"
    QTest.keyClick(w.home.open_raw, Qt.Key.Key_Escape)
    settle()
    assert w.editor_page.isVisible() and w.question.text() == "Keep this draft"
    assert w.store.current is state and w.store.events == events
    QTest.keyClick(w.preview, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert w.store.current is not state and w.store.redo_stack


def test_history_reopens_in_displayed_order_and_busy_blocks_actions(launcher, tmp_path, monkeypatch):
    w = launcher
    h = w.home
    opened = []
    monkeypatch.setattr(w, "open_project", opened.append)
    older, newer = tmp_path / "a.json", tmp_path / "b.photocoach"
    w._update_recent(older)
    w._update_recent(newer)
    h.set_busy(True)
    h.recents[1].click()
    assert not opened and not h.open_raw.isEnabled() and not h.batch.isEnabled()
    h.set_busy(False)
    h.recents[1].click()
    h.recents[0].click()
    assert opened == [older, newer] and not h.notice.isVisible()


def test_coach_prompts_fill_a_localized_draft_only(launcher, tmp_path, monkeypatch):
    w = launcher
    state = w.store.activate(tmp_path / "image.ARW", "coach-prompts")
    w._set_controls(True)
    w.coach_collapse.setChecked(False)
    requests = []
    monkeypatch.setattr(w, "analyze", lambda *a, **kw: requests.append(a))
    output = w.coach_text
    output.show_ready(project=True)
    w.set_language("zh")
    settle()
    assert "工程已恢复" in output.toPlainText() and "补光" in output.toPlainText()
    assert "选择或加载" in w.coach_model_picker.itemText(w.coach_model_picker.count() - 1)
    for target in ("photocoach:prompt/3", "photocoach:prompt/-1", "https://invalid.example/prompt/1"):
        output.anchorClicked.emit(QUrl(target))
    assert not w.question.text()
    for i in range(3):
        output.show_ready()
        output.anchorClicked.emit(QUrl(f"photocoach:prompt/{i}"))
        assert w.question.text() == w.coach_question_actions[i].property("question_text")
        assert w.question.hasFocus() and not w._pending_follow_up
        assert not output.showing_prompts
    output.setPlainText("No old prompt is still active.")
    output.anchorClicked.emit(QUrl("photocoach:prompt/0"))
    assert w.question.text() == w.coach_question_actions[2].property("question_text")
    assert w.store.current is state and not requests and w.api_budget.attempts == 0
    assert not w._network_active and not w._active


def test_wrapped_questions_grow_to_four_lines_then_scroll(launcher, tmp_path):
    w = launcher
    w.store.activate(tmp_path / "image.ARW", "wrap-draft")
    w._set_controls(True)
    w.coach_collapse.setChecked(False)
    settle()
    initial = w.question.height()
    w.question.setText("Please look at the skyline. " * 30)
    settle()
    assert w.question.blockCount() == 1 and w.question.document().lineCount() > 4
    tall = w.question.height()
    assert tall > initial and w.question.verticalScrollBar().maximum() > 0
    w.question.setText("\n".join(["line"] * 15))
    settle()
    assert w.question.height() == tall and w.analyze_button.isVisible()
    w.question.clear()
    settle()
    assert w.question.height() == initial


def test_keyboard_navigation_and_prompt_focus(launcher, monkeypatch):
    h = launcher.home
    calls = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (calls.append(args) or "", ""))
    assert h.open_raw.hasFocus()
    for target in (h.project, h.batch, h.sample.compare, h.coach, h.shortcuts, h.language, h.open_raw):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        assert QApplication.focusWidget() is target
    QTest.keyClick(h.open_raw, Qt.Key.Key_Backtab)
    assert h.language.hasFocus()
    QTest.keyClick(h.language, Qt.Key.Key_Tab)
    assert h.open_raw.hasFocus()
    QTest.keyClick(h.open_raw, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    assert len(calls) == 1 and launcher.store.current is None
    h.sample.compare.click()
    assert h.sample.hasFocus()
    h.language.setFocus()
    QTest.keyClick(h.language, Qt.Key.Key_Escape)
    assert not h.sample.compare.isChecked() and h.sample.compare.hasFocus()


def test_failed_recent_open_keeps_session_and_history(launcher, tmp_path):
    from photocoach.app import Job

    w = launcher
    state = w.store.activate(tmp_path / "before.NEF", "before")
    w._set_controls(True)
    w.home_button.click()
    previous = tmp_path / "saved.photocoach"
    w._update_recent(previous)
    w.set_language("zh")
    w._resume_preview_job = lambda _: None
    w._active = (None, Job("project_load", w._generation, lambda: None))
    w.home.set_busy(True)
    w._set_controls(False)
    w._done(None, FileNotFoundError())
    settle()
    assert w.home.isVisible() and w.home.resume.isEnabled() and "找不到文件" in w.home.notice.text()
    w.set_language("en")
    assert "File not found" in w.home.notice.text()
    assert w.store.current is state and w.ui_settings_store.load_recent_projects() == (previous,)
    w.home.resume.click()
    assert w.editor_page.isVisible() and w.store.current is state


def test_batch_coach_settings_preserve_queue_and_small_window(launcher, tmp_path):
    from photocoach.batch_retouch import BatchItemInput

    w = launcher
    w.home.batch.click()
    dlg = w._batch_dialog
    assert dlg.empty_queue.isVisible() and not dlg.clear_list_button.isEnabled()
    photo = tmp_path / "example.ARW"
    dlg.set_items([BatchItemInput(photo, "raw", photo.name)])
    folder = str(tmp_path / "exports")
    dlg.output_dir_edit.setText(folder)
    dlg.resize(580, 400)
    for language in ("zh", "en"):
        w.set_language(language)
        settle()
        assert dlg.body_scroll.horizontalScrollBar().maximum() == 0
        assert not dlg.empty_queue.isVisible()
        assert dlg.rect().contains(dlg.close_button.geometry()) and dlg.clear_list_button.isEnabled()
    dlg.configure_button.click()
    settle()
    assert w.coach_selection.isVisible()
    w.coach_selection.close()
    assert dlg.selected_row_indices() == [0] and dlg.output_dir_edit.text() == folder
    assert w.api_budget.attempts == 0
    dlg.clear_list_button.click()
    assert dlg.empty_queue.isVisible()
    dlg.close()
