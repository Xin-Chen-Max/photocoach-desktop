"""Offline interaction contracts, separate from physical desktop acceptance."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from photocoach.app import MainWindow
from photocoach.settings import SettingsStore


@pytest.fixture
def window(tmp_path, monkeypatch):
    application = QApplication.instance() or QApplication([])
    view = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(view, "request_preview", lambda: None)
    monkeypatch.setattr(view, "request_detail", lambda: None)
    view.store.activate(Path("synthetic.ARW"), "photo-a")
    view._set_controls(True)
    view.resize(1280, 800)
    view.show()
    application.processEvents()
    view.preview.configure_photo((6000,4000))
    view.preview.display(np.zeros((1000,1500,3), np.uint8))
    view.preview.actual_size()
    view.preview.pan(60,40)
    yield view
    view._render_timer.stop()
    view._stop_detail()
    view._close_approved = True
    view.close()
    view.deleteLater()
    application.processEvents()


@pytest.mark.parametrize("action", ["exposure", "contrast", "saturation", "curve", "wb", "reset", "undo", "redo"])
def test_edit_returns_to_edited_without_moving_view(window, action):
    window.change_exposure(40)
    if action == "redo":
        window.undo()
    window.change_compare(True)
    center, zoom = window.preview.center, window.preview.zoom
    start = len(window.store.events)
    if action == "exposure": window.change_exposure(60)
    elif action in ("contrast", "saturation"): window.change_parameter(action, .2)
    elif action == "curve": window.change_parameter("rgb_curve", ((0.,0.),(.5,.6),(1.,1.)))
    elif action == "wb":
        window.wb_mode.setCurrentIndex(1)
        window.gains[0].setValue(1.1)
        window.change_wb()
    elif action == "reset": window.reset_edits()
    elif action == "undo": window.undo()
    else: window.redo()
    assert not window.store.current.compare_baseline
    assert window.edited_button.isChecked() and not window.compare.isChecked()
    assert window.store.events[start]["type"] == "compare"
    assert window.preview.center == center and window.preview.zoom == zoom
    assert window.view_notice.text() == "Showing edited photo"
    assert window.api_budget.attempts == 0


def test_drag_switch_precedes_one_undo_transaction(window):
    window.change_compare(True)
    window.exposure_slider.sliderPressed.emit()
    for value in range(10, 101, 10): window.exposure_slider.setValue(value)
    window.exposure_slider.sliderReleased.emit()
    assert len(window.store.undo_stack) == 1
    assert window.store.current.exposure_ev == 1

    assert not window.store.current.compare_baseline
    window.undo()
    assert window.store.current.exposure_ev == 0
    window.redo()
    assert window.store.current.exposure_ev == 1


@pytest.mark.parametrize("size", [(1280, 800), (1920, 1080)])
@pytest.mark.parametrize("fit", [False, True])
def test_histogram_updates_do_not_move_slider_or_blink_plot(window, size, fit):
    from photocoach.histogram import sampled_histogram
    application = QApplication.instance()
    window.resize(*size)
    if fit:
        window.preview.fit()
    data = sampled_histogram(np.full((12, 18, 3), .18, np.float32), window.store.current.values)
    window.histogram.display(data)
    for _ in range(4): application.processEvents()
    slider = window.adjustment_sliders["shadows"]
    window.edit_scroll.ensureWidgetVisible(slider)
    for _ in range(4): application.processEvents()
    origin = slider.mapTo(window, slider.rect().topLeft())
    height = window.histogram.height()
    view = (window.preview.center, window.preview.zoom, window.preview.size())
    window._begin_parameter_gesture("shadows")
    for value in range(10, 101, 10):
        slider.setValue(value)
        for _ in range(4): application.processEvents()
        assert slider.mapTo(window, slider.rect().topLeft()) == origin
        assert window.histogram.height() == height
        assert window.histogram.plot.data is data
        assert "Updating" in window.histogram.title.text()
        assert (window.preview.center, window.preview.zoom, window.preview.size()) == view
        window.histogram.display(data)
        for _ in range(4): application.processEvents()
        assert slider.mapTo(window, slider.rect().topLeft()) == origin
    window._finish_gesture()
    assert len(window.store.undo_stack) == 1
    assert window.api_budget.attempts == 0
    window.histogram.clear("Opening photo…")
    assert window.histogram.plot.data is None
    for _ in range(4): application.processEvents()
    assert window.histogram.height() == height
    window.histogram.display(data)
    window.histogram.mark_updating()
    window.histogram.clear("Unavailable")
    for _ in range(4): application.processEvents()
    assert window.histogram.height() == height and window.histogram.plot.data is None


def test_drafts_comparison_navigation_and_noop_history_do_not_edit_or_call_ai(window):
    window.change_compare(True)
    params = window.store.current.values
    window.undo()
    window.redo()
    assert window.store.current.compare_baseline
    window.goal.setText("Keep natural light")
    window.change_goal()
    window.question.setText("How should I adjust RGB?")
    window.wb_mode.setCurrentIndex(1)
    window.gains[0].setValue(1.3)
    window.preview.fit()
    window.preview.actual_size()
    window.coach_collapse.click()
    window.coach_collapse.click()
    assert window.store.current.compare_baseline
    assert window.store.current.values == replace(params, goal="Keep natural light")
    assert window.question.text() == "How should I adjust RGB?"
    assert window.goal.text() == "Keep natural light"
    assert window.coach.calls == window.api_budget.attempts == 0


def test_history_keeps_position_during_drag_and_appends_one_row_on_release(window):
    store = window.store
    for i in range(1, 106):
        store.set_exposure(i / 100)
    window._sync_controls()
    window.tabs.setCurrentIndex(1)
    QApplication.processEvents()
    rows = window.history_list
    assert rows.count() == 100
    assert rows.item(0).text().startswith("7 · ")
    rows.setCurrentRow(15)
    scroll = rows.verticalScrollBar()
    scroll.setValue(9)
    assert scroll.maximum() > 9
    selected = rows.currentItem()
    changes = []
    rows.model().modelReset.connect(lambda: changes.append("reset"))
    rows.model().rowsInserted.connect(lambda _, first, last: changes.append((first, last)))
    window._refresh_history()
    slider = window.exposure_slider
    slider.setSliderDown(True)
    slider.setValue(120)
    slider.setValue(130)
    assert not changes
    assert rows.currentItem() is selected and scroll.value() == 9
    assert window.history_summary.text().startswith(f"{len(store.events)} ")
    assert len(store.undo_stack) == 105
    slider.setSliderDown(False)
    assert changes == [(99, 99)]
    assert rows.count() == 100 and rows.item(14) is selected
    assert rows.item(0).text().startswith("8 · ")
    assert rows.item(99).toolTip().endswith("gesture · exposure_ev")
    assert len(store.undo_stack) == 106
    window.undo()
    assert rows.item(99).toolTip().endswith("undo · all")
    assert window.redo_button.isEnabled()
    window.redo()
    assert rows.item(99).toolTip().endswith("redo · all")
    assert not window.redo_button.isEnabled()


def test_history_rebuilds_for_language_photo_and_replaced_store(window):
    window.change_exposure(40)
    rows = window.history_list
    window.set_language("zh")
    try:
        assert rows.count() == 2 and "打开照片" in rows.item(0).text()
        assert "曝光" in rows.item(1).text()
        window.store.activate(Path("next.NEF"), "photo-b")
        window._sync_controls()
        assert rows.count() == 1 and rows.item(0).text().startswith("3 · ")
        assert window.history_summary.text().startswith("1 条审计事件")
    finally:
        window.set_language("en")
    assert rows.item(0).text().endswith("Opened photo")
    window.store = type(window.store)()
    window.store.activate(Path("other.ARW"), "photo-c")
    window.store.set_exposure(0.2)
    window.store.undo()
    window._sync_controls()
    assert rows.count() == 3
    assert rows.item(0).text().startswith("1 · ") and rows.item(2).text().endswith("Undo")


def test_project_save_serializes_off_gui_and_tracks_only_captured_snapshots(window, tmp_path, monkeypatch):
    import threading
    from PySide6.QtWidgets import QFileDialog
    from photocoach.project import read_project
    from photocoach.safe_io import sha256_file
    from photocoach.state import HistoryEntry

    source = tmp_path / "synthetic.NEF"
    source.write_bytes(b"synthetic save input")
    dest = tmp_path / "edit.photocoach"
    store = window.store
    store.activate(source, sha256_file(source))
    store.set_exposure(.5)
    store.mark_preview(store.current)
    store.save_snapshot("First")
    window._sync_controls()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(dest), ""))
    gui = threading.get_ident()
    threads = []
    original = HistoryEntry.to_dict

    def record_thread(entry):
        threads.append(threading.get_ident())
        return original(entry)

    monkeypatch.setattr(HistoryEntry, "to_dict", record_thread)
    window.save_project_button.click()
    assert window._exporting and not window.save_project_button.isEnabled()
    # A late snapshot changes the document without changing the edit revision.
    store.save_snapshot("Later")
    # QTest.qWait can hold the GIL needed by the Python save worker.
    # Wait for the worker, then deliver its queued completion on the GUI thread.
    assert window.pool.waitForDone(5000), "Project save worker did not finish"
    QApplication.processEvents()
    assert not window._exporting and window.save_project_button.isEnabled()
    assert window._project_path == dest and store.dirty and window.unsaved_label.isVisible()
    assert threads and gui not in threads
    saved = read_project(dest)
    assert [s.name for s in saved.snapshots] == ["First"]
    assert saved.undo_stack == store.undo_stack


def test_toolbar_states_and_diagnostics(window):
    window.preview.set_quality("Loading detail")
    assert window.detail_busy.isVisible() and window.detail_busy.maximum() == 0
    window.preview.set_quality("Detail unavailable")
    assert window.retry_detail_button.isVisible() and not window.detail_busy.isVisible()
    window.preview.set_quality("Full detail")
    assert not window.retry_detail_button.isVisible()
    window.change_exposure(50)
    assert window.unsaved_label.isVisible()
    window.store.mark_saved(window.store.current.revision)
    window._refresh_history()
    assert not window.unsaved_label.isVisible()
    assert [a.text() for a in window.open_button.menu().actions()] == ["Open RAW…", "Open project…"]
    assert "Save diagnostics…" in [a.text() for a in window.more_button.menu().actions()]
    assert not window.version_label.isVisible()


def test_responsive_toolbar_keeps_actions_visible(window):
    application = QApplication.instance()
    for width in (600, 950, 600):
        window.photo_toolbar.setFixedWidth(width)
        application.processEvents()
        if width == 600:
            assert window.photo_toolbar.two_rows
        for part in window.photo_toolbar.parts:
            assert window.photo_toolbar.rect().contains(part.geometry())
        a,b,c = [part.geometry() for part in window.photo_toolbar.parts]
        assert not a.intersects(b) and not a.intersects(c) and not b.intersects(c)


def test_composition_dialog_cancel_preserves_baseline_and_view(window):
    import time
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from photocoach.composition_ui import CompositionDialog

    application = QApplication.instance()
    window.change_compare(True)
    center, zoom = window.preview.center, window.preview.zoom
    before_state = window.store.current
    dialog = CompositionDialog(
        window,
        np.full((80, 120, 3), 0.25, np.float32),
        (6000, 4000),
        before_state.values,
        lang="en",
    )
    dialog.show()
    try:
        deadline = time.monotonic() + 8.0
        while not dialog.apply_button.isEnabled():
            application.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.002)
        dialog.canvas.setFocus()
        QTest.keyClick(dialog.canvas, Qt.Key.Key_Right)
        QTest.keyClick(dialog.canvas, Qt.Key.Key_Escape)
        application.processEvents()
        assert not dialog.isVisible()
    finally:
        if dialog.isVisible():
            dialog.reject()
        worker_deadline = time.monotonic() + 8.0
        while dialog._worker is not None and time.monotonic() < worker_deadline:
            application.processEvents()
            time.sleep(0.002)
        dialog.deleteLater()
        application.processEvents()
    assert window.store.current == before_state
    assert window.store.current.compare_baseline
    assert window.preview.center == center and window.preview.zoom == zoom
    assert window.api_budget.attempts == window.coach.calls == 0


def test_curve_keyboard_passive_selection_preserves_baseline_and_nudge_returns_to_edited(window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    application = QApplication.instance()
    window.curve_section.set_expanded(True)
    window.change_compare(True)
    center, zoom = window.preview.center, window.preview.zoom
    before_state = window.store.current
    events_before = len(window.store.events)

    window.edit_scroll.ensureWidgetVisible(window.curve)
    window.curve.setFocus()
    application.processEvents()

    # Passive selection, boundary no-op, and Esc clear must NOT leave Baseline or mutate StateStore
    QTest.keyClick(window.curve, Qt.Key.Key_BracketRight)
    QTest.keyClick(window.curve, Qt.Key.Key_End)
    QTest.keyClick(window.curve, Qt.Key.Key_Home)
    QTest.keyClick(window.curve, Qt.Key.Key_Left)  # endpoint X=0.0 -> no-op
    QTest.keyClick(window.curve, Qt.Key.Key_Down)  # endpoint Y=0.0 -> no-op
    application.processEvents()
    assert window.store.current == before_state
    assert window.store.current.compare_baseline
    assert len(window.store.events) == events_before
    assert window.preview.center == center and window.preview.zoom == zoom
    assert window.api_budget.attempts == window.coach.calls == 0

    # Actual keyboard nudge returns to Edited at exact zoom/center and commits 1 Undo entry
    QTest.keyClick(window.curve, Qt.Key.Key_Up)
    window.curve.finish()
    application.processEvents()
    assert not window.store.current.compare_baseline
    assert window.edited_button.isChecked() and not window.compare.isChecked()
    assert window.preview.center == center and window.preview.zoom == zoom
    assert len(window.store.undo_stack) == 1
    assert window.store.current.rgb_curve[0][1] == pytest.approx(0.01)
    assert window.api_budget.attempts == window.coach.calls == 0
