"""Synthetic headless integration checks; these do not validate GUI appearance."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtGui import QIcon, QImage, QPalette
from PySide6.QtWidgets import QApplication

from photocoach import app as desktop
from photocoach.imaging import ExportOptions, RawOptions, render_srgb


def spin_until(application: QApplication, condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        application.processEvents()
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for a headless Qt worker.")
        time.sleep(0.002)
    application.processEvents()


@pytest.fixture(scope="module")
def application():
    instance = QApplication.instance() or QApplication([])
    yield instance


@pytest.fixture
def window(application, monkeypatch):
    view = desktop.MainWindow()
    # No actual RAW, filesystem output, or visible desktop interaction is used.
    state = view.store.activate(Path("tests/fixtures/synthetic-a.ARW"), "photo-a")
    view.store.mark_preview(state)
    view._set_controls(True)
    view._show_metadata({"visible_size": [6, 4], "photo_id": "photo-a"})
    # Final gesture settling now uses formal detail, including at Fit. Keep this
    # synthetic integration fixture offline on that path as well as quick rendering.
    monkeypatch.setattr(view.engine, "detail", lambda state, request: render_result(state))
    yield view
    view._render_timer.stop()
    spin_until(application, lambda: view._active is None and view._pending is None)
    view.close()
    view.deleteLater()
    application.processEvents()


def render_result(state):
    return (
        np.full((4, 6, 3), state.revision, dtype=np.uint8),
        0.001,
        {"visible_size": [6, 4], "photo_id": state.photo_id},
    )


def test_visual_identity_assets_and_main_window_surface(application, tmp_path):
    icon_path = Path(desktop.__file__).with_name("assets") / "PhotoCoach.ico"
    assert icon_path.is_file()
    icon = QIcon(str(icon_path))
    assert not icon.isNull()
    assert icon.availableSizes()
    assert not QImage(str(icon_path.with_suffix(".png"))).isNull()
    for filename in ("chevron-down.svg", "chevron-up.svg", "check.svg"):
        indicator = QIcon(str(icon_path.with_name(filename)))
        assert not indicator.pixmap(14, 14).isNull()
    previous = (application.styleSheet(), application.style().objectName(),
                QPalette(application.palette()), QIcon(application.windowIcon()))
    view = None
    try:
        desktop.configure_appearance(application)
        view = desktop.MainWindow(settings_store=desktop.SettingsStore(tmp_path / "unused-settings.json"))
        view.show()
        application.processEvents()
        assert not view.windowIcon().isNull()
        assert view.windowIcon().availableSizes() == icon.availableSizes()
        assert view.centralWidget().objectName() == "appBody"
        assert view.findChild(type(view.preview), "photoCanvas") is view.preview
        assert view.findChild(type(view.workspace_splitter), "workspaceSplitter") is view.workspace_splitter
        view.open_button.setFocus()
        assert view.open_button.hasFocus()
        assert view.coach_collapse.text() == "Open coach"
        view.resize(1280, 800)
        view.coach_collapse.click()
        view.goal.setEnabled(True)
        view.question.setEnabled(True)
        view.goal.setText("Natural light")
        view.question.setText("How should I adjust the shared RGB curve?")
        view.question.setFocus()
        application.processEvents()
        height = view.coach_panel.height()
        for field in (view.goal, view.question):
            assert field.height() >= field.sizeHint().height()
        view.coach_text.setPlainText("A long answer. " * 300)
        application.processEvents()
        assert view.question.hasFocus() and view.coach_panel.height() == height
        view.coach_collapse.click()
        view.coach_collapse.click()
        assert view.goal.text() == "Natural light"
        assert view.question.text() == "How should I adjust the shared RGB curve?"
        from PySide6.QtWidgets import QScrollArea
        assert view.question.isVisible()
        view._show_coach_details()
        application.processEvents()
        scroll = view.coach_details.findChild(QScrollArea)
        scroll.ensureWidgetVisible(view.coach_usage)
        application.processEvents()
        assert scroll.viewport().rect().contains(view.coach_usage.mapTo(
            scroll.viewport(), view.coach_usage.rect().center()))
        assert view.api_budget.attempts == 0
    finally:
        if view is not None:
            view.close()
            view.deleteLater()
        application.setStyleSheet(previous[0])
        application.setStyle(previous[1])
        application.setPalette(previous[2])
        application.setWindowIcon(previous[3])
        application.processEvents()


@pytest.mark.parametrize("name", ["highlights", "shadows"])
def test_zone_slider_baseline_gesture_history_and_histogram_invalidation(window, monkeypatch, name):
    monkeypatch.setattr(window, "request_preview", lambda: None)
    window.preview.configure_photo((6000,4000))
    window.preview.display(np.zeros((1000,1500,3),np.uint8))
    window.preview.actual_size()
    window.preview.pan(20,40)
    geometry = (window.preview.center, window.preview.zoom)
    window.store.set_compare(True)
    slider = window.adjustment_sliders[name]
    slider.sliderPressed.emit()
    slider.setValue(10)
    slider.setValue(40)
    slider.sliderReleased.emit()
    assert not window.store.current.compare_baseline
    assert len(window.store.undo_stack)==1 and getattr(window.store.current,name)==.4
    assert geometry == (window.preview.center,window.preview.zoom)
    assert window.histogram.plot.data is None and "Updating" in window.histogram.title.text()
    window.undo()
    assert getattr(window.store.current,name)==0
    window.redo()
    assert getattr(window.store.current,name)==.4
    assert window.api_budget.attempts==window.coach.calls==0


def test_histogram_samples_full_photo_once_per_render_state_not_per_pan(monkeypatch):
    from photocoach.imaging import DecodedPhoto
    from photocoach.preview import DetailRequest
    from photocoach.histogram import sampled_histogram
    from photocoach.state import StateStore
    engine = desktop.PreviewEngine()
    store = StateStore()
    state = store.activate(Path("synthetic.ARW"),"synthetic")
    pixels = np.full((80,120,3),.18,np.float32)
    pixels[:,90:] = 1
    pixels.setflags(write=False)
    photo = DecodedPhoto(pixels,{"sha256":"synthetic"},RawOptions(),False,state.source_path)
    monkeypatch.setattr(engine.cache,"get",lambda *a,**k:photo)
    calls=[]
    def histogram(*args):
        calls.append(True)
        return sampled_histogram(*args)
    monkeypatch.setattr(desktop,"sampled_histogram",histogram)
    first = engine.detail(state,DetailRequest(1,(120,80),(0,0,50,60)))[2]["display_histogram"]
    second = engine.detail(state,DetailRequest(2,(120,80),(50,0,100,60)))[2]["display_histogram"]
    assert first is second and first["white_percent"]==25 and len(calls)==1
    store.set_parameter("highlights",-1)
    third = engine.detail(store.current,DetailRequest(3,(120,80),(0,0,50,60)))[2]["display_histogram"]
    assert third["white_percent"] < 25 and len(calls)==2


def test_session_confirmation_uses_fresh_requests_and_preserves_limits(window, monkeypatch):
    from photocoach.api_coach import ApiConfig, ApiError
    from photocoach.settings import ApiSettings
    from photocoach.coach import build_request
    window.api_settings = ApiSettings(ApiConfig(model="test-model"), {}, "dummy")
    window.coach_mode.setCurrentIndex(1)
    window.api_budget.configure(call_limit=3)
    assert window._review_settings is None
    reviews, sent = [], []

    class Review:
        include_before = SimpleNamespace(isChecked=lambda: False)
        skip_session = SimpleNamespace(isChecked=lambda: True)
        def __init__(self, *args):
            reviews.append(True)
        def exec(self):
            return desktop.QDialog.DialogCode.Accepted
        def deleteLater(self):
            pass

    class Adapter:
        def __init__(self, *args):
            pass
        def analyze(self, request, **kwargs):
            sent.append((request, kwargs["include_before"]))
            raise ApiError("unavailable")

    monkeypatch.setattr(desktop, "SendReviewDialog", Review)
    monkeypatch.setattr(desktop, "ApiCoach", Adapter)
    # Run the fake worker synchronously; it never makes a network connection.
    monkeypatch.setattr(window.network_pool, "start", lambda worker: worker.run())
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    def send():
        state = window.store.current
        request = build_request(state, state, window.store.events, image, image, window.question.text())
        job = desktop.Job("api_prepare", window._generation, lambda: None, state, window._coach_generation)
        window.review_api_request(request, job)

    send()
    assert len(reviews) == len(sent) == 1
    assert window.analyze_button.text() == "Analyze photo"
    window.store.set_exposure(.5)
    window.question.setText("What about this new exposure?")
    send()
    assert len(reviews) == 1 and len(sent) == 2
    assert sent[-1][0].state_version == window.store.current.revision
    assert sent[-1][0].question == window.question.text()
    assert sent[-1][0].parameters["exposure_ev"] == .5
    assert all(not include for _, include in sent)
    window.set_coach_paused(True)
    send()
    assert len(sent) == 2
    window.set_coach_paused(False)
    window.restore_send_confirmation()
    send()
    assert len(reviews) == 2 and len(sent) == 3
    send()
    assert len(sent) == 3 and window.api_budget.attempts == 3


def test_compact_review_defaults_and_details_preserve_preview_selection(application):
    from photocoach.api_coach import ApiConfig
    from photocoach.budget import SessionBudget
    from photocoach.coach import build_request
    from photocoach.coach_ui import SendReviewDialog
    from photocoach.state import StateStore
    from PySide6.QtWidgets import QDialogButtonBox
    state = StateStore().activate(Path("synthetic.ARW"), "synthetic")
    pixels = np.zeros((60, 90, 3), np.uint8)
    request = build_request(state, state, [], pixels, pixels, "How should I edit this?")
    dialog = SendReviewDialog(None, request, ApiConfig(model="test-model"), SessionBudget())
    dialog.resize(580, 380)
    dialog.show()
    application.processEvents()
    assert dialog.include_before.isChecked() and not dialog.skip_session.isChecked()
    assert dialog.details.isHidden()
    dialog.details_button.click()
    dialog.include_before.setChecked(False)
    application.processEvents()
    assert not dialog.details.isHidden() and dialog.before_label.isHidden()
    assert "How should I edit this?" in dialog.context.toPlainText()
    buttons = dialog.findChild(QDialogButtonBox)
    assert dialog.rect().contains(buttons.geometry())
    assert dialog.body_scroll.verticalScrollBar().maximum() > 0
    dialog.reject()
    dialog.deleteLater()


def test_open_clears_previous_detail_error_and_opening_messages(window, application, monkeypatch):
    window.preview.set_quality("Detail unavailable")
    window.detail_label.setToolTip("Old photo failed")
    path = Path("new-photo.ARW")
    photo = SimpleNamespace(source_path=path, metadata={"photo_id":"new", "visible_size":[6000,4000],
        "output_size":[3000,2000], "half_size":True, "orientation_flip":0})
    monkeypatch.setattr(window.engine, "load", lambda _: (photo, np.zeros((1000,1500,3), np.uint8)))
    window.open_raw(path)
    assert window.preview.quality == "Opening photo…"
    assert window.detail_label.toolTip() == ""
    assert window.retry_detail_button.isHidden()
    spin_until(application, lambda: window._active is None)
    assert window.status.text() == ""
    assert "Photo ready" in window.coach_text.toPlainText()
    assert "opening" not in window.coach_summary.toolTip().lower()
    assert window.store.current.photo_id == "new" and window.preview.fit_mode


def test_rapid_edits_discard_active_stale_result_and_replace_pending_job(window, application, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls = []
    displayed = []
    render_threads = []
    display_threads = []
    gui_thread = threading.get_ident()

    def render(state):
        calls.append(state.revision)
        render_threads.append(threading.get_ident())
        if len(calls) == 1:
            started.set()
            if not release.wait(5):
                raise TimeoutError("Synthetic worker was not released.")
        return render_result(state)

    def display(pixels):
        displayed.append(int(pixels[0, 0, 0]))
        display_threads.append(threading.get_ident())

    monkeypatch.setattr(window.engine, "render", render)
    monkeypatch.setattr(window.preview, "display", display)
    try:
        window.store.set_exposure(0.1)
        window.request_preview()
        spin_until(application, started.is_set)
        window.store.set_exposure(0.2)
        window.request_preview()
        window.store.set_exposure(0.3)
        window.request_preview()
    finally:
        release.set()
    spin_until(application, lambda: window._active is None and window._pending is None)
    assert calls == [1, 3], "The intermediate pending edit must not become another expensive job."
    assert displayed == [3], "The late result for revision 1 must never be displayed."
    assert all(thread != gui_thread for thread in render_threads)
    assert display_threads == [gui_thread], "Worker completion must update widgets on the GUI thread."
    assert window.store.preview_revision == window.store.current.revision == 3


def test_switching_photo_discards_previous_photos_inflight_preview(window, application, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    displayed = []
    second_path = Path("tests/fixtures/synthetic-b.ARW")

    def old_render(state):
        started.set()
        if not release.wait(5):
            raise TimeoutError("Synthetic worker was not released.")
        return render_result(state)

    def new_load(path):
        photo = SimpleNamespace(
            source_path=path,
            metadata={"photo_id": "photo-b", "visible_size": [6, 4]},
        )
        return photo, np.full((4, 6, 3), 42, dtype=np.uint8)

    monkeypatch.setattr(window.engine, "render", old_render)
    monkeypatch.setattr(window.engine, "load", new_load)
    monkeypatch.setattr(window.preview, "display", lambda pixels: displayed.append(int(pixels[0, 0, 0])))
    try:
        window.store.set_exposure(0.1)
        window.request_preview()
        spin_until(application, started.is_set)
        window.open_raw(second_path)
    finally:
        release.set()
    spin_until(application, lambda: window._active is None and window._pending is None)
    assert displayed == [42]
    assert window.store.current.photo_id == "photo-b"
    assert window.store.current.source_path == second_path
    assert window.store.preview_revision == 0
    assert window._metadata_binding["photo_id"] == "photo-b"


@pytest.mark.parametrize("export_fails", [False, True])
def test_export_uses_latest_parameters_and_restores_dropped_preview(window, application, monkeypatch, export_fails):
    """Regression: freezing output used to lose the queued current preview."""
    started = threading.Event()
    release = threading.Event()
    renders = []
    decodes = []
    exports = []
    displayed = []
    linear = np.full((8, 12, 3), 0.08, dtype=np.float32)
    destination = Path("tests/fixtures/synthetic-never-written.tif")

    def slow_first_render(state):
        renders.append(state.revision)
        if len(renders) == 1:
            started.set()
            if not release.wait(5):
                raise TimeoutError("Synthetic worker was not released.")
        return render_result(state)

    def full_decode(path, options, *, half_size):
        decodes.append((path, options, half_size))
        return SimpleNamespace(linear_rgb=linear, metadata={"sha256": "photo-a"})

    def export(path, pixels, *, source_path, options=ExportOptions()):
        exports.append((path, pixels.copy(), source_path, options))
        if export_fails:
            raise OSError("Synthetic output failure")
        return path

    monkeypatch.setattr(window.engine, "render", slow_first_render)
    monkeypatch.setattr(window.preview, "display", lambda pixels: displayed.append(int(pixels[0, 0, 0])))
    monkeypatch.setattr(desktop.QFileDialog, "getSaveFileName", lambda *args: (str(destination), "16-bit RGB TIFF (*.tif)"))
    monkeypatch.setattr(desktop, "validate_destination", lambda path, **kwargs: path)
    monkeypatch.setattr(desktop, "decode_raw", full_decode)
    monkeypatch.setattr(desktop, "sha256_file", lambda path: "photo-a")
    monkeypatch.setattr(desktop, "export_image", export)
    try:
        window.store.set_exposure(0.1)
        window.request_preview()
        spin_until(application, started.is_set)
        window.store.set_exposure(0.75)
        options = RawOptions("custom", (1.1, 1.0, 0.95))
        window.store.set_whitebalance(options)
        window.store.set_compare(True)
        latest = window.store.current
        window.request_preview()
        window.choose_export(options=ExportOptions())
        assert window._exporting
        assert not window.exposure_slider.isEnabled()
    finally:
        release.set()
    spin_until(application, lambda: window._active is None and window._pending is None)
    assert decodes == [(latest.source_path, options, False)]
    assert len(exports) == 1
    np.testing.assert_array_equal(exports[0][1], render_srgb(linear, 0.75))
    assert exports[0][0] == destination
    assert exports[0][3] == ExportOptions()
    assert displayed == [latest.revision]
    assert renders == [1, latest.revision]
    assert window.store.preview_revision == latest.revision
    assert not window._exporting
    assert window.exposure_slider.isEnabled()
    assert window.open_button.isEnabled()
    assert not window.output_status.isHidden()
    if export_fails:
        assert "Synthetic output failure" in window.output_status.text(), "A successful preview must not hide an export error."
    else:
        assert str(destination) in window.output_status.text()


@pytest.mark.parametrize("action", ["edit", "switch", "pause", "failure", "malformed"])
def test_coach_late_result_and_failure_never_block_editing(window, application, monkeypatch, action):
    from photocoach.coach import build_request, MockCoach
    window.coach_mode.setCurrentIndex(0)
    started, release = threading.Event(), threading.Event()
    image = np.zeros((4, 6, 3), dtype=np.uint8)

    def request(state, before, events, question):
        return build_request(state, before, events, image, image, question)

    def analyze(request):
        started.set()
        if not release.wait(5):
            raise TimeoutError("Test worker timeout")
        if action == "failure":
            raise RuntimeError("Synthetic adapter unavailable")
        if action == "malformed":
            return {"unexpected": "response"}
        return MockCoach().analyze(request)

    monkeypatch.setattr(window.engine, "coach_request", request)
    monkeypatch.setattr(window.coach, "analyze", analyze)
    monkeypatch.setattr(window.engine, "render", render_result)
    try:
        window.analyze()
        spin_until(application, started.is_set)
        assert window.exposure_slider.isEnabled()
        if action == "edit":
            window.exposure_slider.setValue(50)
        elif action == "pause":
            window.set_coach_paused(True)
        elif action == "switch":
            monkeypatch.setattr(window.engine, "load", lambda path: (
                SimpleNamespace(source_path=path, metadata={"photo_id": "photo-b", "visible_size": [6, 4]}), image))
            window.open_raw(Path("tests/fixtures/synthetic-b.ARW"))
    finally:
        release.set()
    spin_until(application, lambda: window._active is None and window._pending is None and not window._render_timer.isActive())
    assert "MOCK · Local rules" not in window.coach_text.toPlainText()
    if action == "failure":
        assert "Synthetic adapter unavailable" in window.coach_text.toPlainText()
    if action == "malformed":
        assert "invalid feedback" in window.coach_text.toPlainText()
    assert window.exposure_slider.isEnabled()
    window.exposure_slider.setValue(75)
    spin_until(application, lambda: window.store.preview_revision == window.store.current.revision)


def test_curve_hover_readout_is_passive_and_drag_uses_actual_point(application):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from photocoach.curve import CurveEditor
    curve = CurveEditor()
    curve.resize(300, 180)
    curve.set_points(((0., 0.), (.4, .6), (1., 1.)))
    changes = []
    curve.pointsChanged.connect(changes.append)
    curve.show()
    curve.raise_()
    curve.activateWindow()
    application.processEvents()
    QTest.mouseMove(curve, curve._screen((.4, .6)).toPoint())
    application.processEvents()
    assert curve.readout.text() == "Point · Input 0.400 / Output 0.600"
    assert curve.readout.width() <= curve.width() - 12
    QTest.mouseMove(curve, curve._screen((.5, .2)).toPoint())
    application.processEvents()
    assert curve.readout.text().startswith("Cursor · Input 0.500 / Output")
    assert not changes
    QTest.mousePress(curve, Qt.MouseButton.LeftButton, pos=curve._screen((0., 0.)).toPoint())
    QTest.mouseMove(curve, curve._screen((.3, .5)).toPoint())
    application.processEvents()
    assert curve.readout.text() == "Point · Input 0.000 / Output 0.500"
    QTest.mouseRelease(curve, Qt.MouseButton.LeftButton)
    QApplication.sendEvent(curve, QEvent(QEvent.Type.Leave))
    assert curve.readout.isHidden()
    curve.close()
    curve.deleteLater()
    application.processEvents()


def test_curve_widget_add_drag_delete_and_history(window, application, monkeypatch):
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest
    monkeypatch.setattr(window.engine, "render", render_result)
    curve = window.curve
    curve.resize(300, 180)
    middle = curve._screen((.5, .5)).toPoint()
    QTest.mouseDClick(curve, Qt.MouseButton.LeftButton, pos=middle)
    assert len(window.store.current.rgb_curve) == 3
    assert len(window.store.undo_stack) == 1
    added = window.store.current.rgb_curve
    QTest.mousePress(curve, Qt.MouseButton.LeftButton, pos=middle)
    QTest.mouseMove(curve, middle + QPoint(10, -20))
    QTest.mouseMove(curve, middle + QPoint(15, -25))
    QTest.mouseRelease(curve, Qt.MouseButton.LeftButton, pos=middle + QPoint(15, -25))
    assert len(window.store.undo_stack) == 2
    window.undo()
    assert window.store.current.rgb_curve == added
    window.redo()
    QTest.keyClick(curve, Qt.Key.Key_Delete)
    assert len(window.store.current.rgb_curve) == 2
    assert len(window.store.undo_stack) == 3
    window.undo()
    assert len(window.store.current.rgb_curve) == 3


@pytest.mark.parametrize("review_outcome", ["cancel", "changed", "question_changed", "missing_key"])
def test_api_review_never_sends_without_current_confirmed_context(window, application, monkeypatch, review_outcome):
    from photocoach.api_coach import ApiConfig
    from photocoach.coach_ui import ApiSettings
    from photocoach.coach import build_request
    window.api_settings = ApiSettings(ApiConfig(model="test-model"), {"call_limit": 5},
                                     "" if review_outcome == "missing_key" else "dummy")
    window.coach_mode.setCurrentIndex(1)
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    state = window.store.current
    request = build_request(state, state, window.store.events, image, image)
    job = desktop.Job("api_prepare", window._generation, lambda: None, state, window._coach_generation)
    monkeypatch.delenv("PHOTOCOACH_API_KEY", raising=False)
    monkeypatch.setattr(window.engine, "render", render_result)
    class Review:
        include_before = SimpleNamespace(isChecked=lambda: True)
        skip_session = SimpleNamespace(isChecked=lambda: True)
        def __init__(self, *args):
            pass
        def exec(self):
            if review_outcome == "changed":
                window.exposure_slider.setValue(30)
            elif review_outcome == "question_changed":
                window.question.setText("A new question after the review was prepared")
            return desktop.QDialog.DialogCode.Rejected if review_outcome == "cancel" else desktop.QDialog.DialogCode.Accepted
        def deleteLater(self):
            pass
    monkeypatch.setattr(desktop, "SendReviewDialog", Review)
    window.review_api_request(request, job)
    assert window._network_active is None and window.api_budget.attempts == 0
    if review_outcome != "missing_key":
        assert window._review_settings is None


@pytest.mark.parametrize("outcome", ["success", "edit", "question", "switch", "pause", "failure", "timeout_connecting", "timeout_waiting", "timeout_no_metadata"])
def test_api_uses_separate_worker_and_stale_results_are_discarded(window, application, monkeypatch, outcome):
    from photocoach.api_coach import ApiConfig, ApiCoach, ApiError, FEEDBACK_FIELDS
    from photocoach.coach_ui import ApiSettings
    from photocoach.coach import build_request
    import json
    window.api_settings = ApiSettings(ApiConfig(model="test-model"), {"call_limit": 5}, "dummy-test-key")
    window.coach_mode.setCurrentIndex(1)
    started, release = threading.Event(), threading.Event()
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    monkeypatch.setattr(window.engine, "render", render_result)
    monkeypatch.setattr(window.engine, "coach_request", lambda state, before, events, question:
                        build_request(state, before, events, image, image, question))
    class Review:
        include_before = SimpleNamespace(isChecked=lambda: False)
        skip_session = SimpleNamespace(isChecked=lambda: False)
        def __init__(self, *args):
            pass
        def exec(self):
            return desktop.QDialog.DialogCode.Accepted
        def deleteLater(self):
            pass
    def transport(config, key, payload, cancel):
        assert threading.get_ident() != gui_thread
        assert "dummy-test-key" not in payload.decode()
        started.set()
        if not release.wait(5):
            raise TimeoutError("test")
        if outcome == "failure":
            raise OSError("never-display-secret-key")
        if outcome == "timeout_no_metadata":
            raise ApiError("timeout")
        if outcome.startswith("timeout_"):
            raise ApiError("timeout", transport_stage=outcome.removeprefix("timeout_"),
                           elapsed_seconds=30, timeout_seconds=30)
        fields = {name: "Test photographic feedback." for name in FEEDBACK_FIELDS}
        result = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": json.dumps(fields)}]}],
            "usage": {"input_tokens": 100, "output_tokens": 80}}
        return 200, json.dumps(result).encode()
    gui_thread = threading.get_ident()
    monkeypatch.setattr(desktop, "SendReviewDialog", Review)
    monkeypatch.setattr(desktop, "ApiCoach", lambda config, key: ApiCoach(config, key, transport))
    try:
        window.analyze()
        spin_until(application, started.is_set)
        assert window.analyze_button.isEnabled() and window.analyze_button.text() == "Cancel analysis"
        assert window.exposure_slider.isEnabled()
        assert window.api_budget.attempts == 1
        window._network_progress[0].advance("waiting")
        window._update_network_progress()
        assert "Waiting for response headers" in window.coach_hint.text()
        assert "30s total connection limit" in window.coach_hint.text()
        if outcome == "edit":
            window.exposure_slider.setValue(40)
            # This completes while the network worker is still blocked.
            spin_until(application, lambda: window.store.preview_revision == window.store.current.revision)
            assert window._network_active is not None
        elif outcome == "question":
            original_state = window.store.current
            window.question.setText("Now answer a different question")
            assert window.store.current is original_state
            assert window._network_active[2].is_set()
        elif outcome == "pause":
            window.set_coach_paused(True)
        elif outcome == "switch":
            monkeypatch.setattr(window.engine, "load", lambda path: (
                SimpleNamespace(source_path=path, metadata={"photo_id": "photo-b", "visible_size": [6, 4]}), image))
            window.open_raw(Path("tests/fixtures/synthetic-b.ARW"))
            spin_until(application, lambda: window.store.current.photo_id == "photo-b")
            assert window._network_active is not None
        if outcome in ("edit", "question", "pause", "switch"):
            text_before_tick = window.coach_text.toPlainText()
            window._update_network_progress()
            assert window.coach_text.toPlainText() == text_before_tick
    finally:
        release.set()
    spin_until(application, lambda: window._network_active is None and window._active is None and window._pending is None)
    text = window.coach_text.response_text()
    assert ("AI · test-model" in text) == (outcome == "success")
    assert "never-display-secret-key" not in text
    assert window.api_budget.attempts == 1 and window.api_budget.in_flight == 0
    assert not window._network_timer.isActive() and window._network_progress is None
    assert window.exposure_slider.isEnabled()
    if outcome == "failure":
        assert "Editing remains available" in text
    if outcome == "timeout_no_metadata":
        assert "timed out" in text.lower() and "None" not in text
    if outcome == "timeout_connecting":
        assert "No analysis request was sent" in text and "charges may still apply" not in text
    if outcome == "timeout_waiting":
        assert "upload completed locally" in text and "charges are unknown" in text


def test_gemini_settings_preset_does_not_send_and_validates_model(application):
    from photocoach.coach_ui import ApiSettingsDialog
    from photocoach.budget import SessionBudget
    from photocoach.api_coach import GEMINI_ENDPOINT
    budget = SessionBudget(call_limit=1)
    dialog = ApiSettingsDialog(None, None, budget)
    dialog.protocol.setCurrentIndex(dialog.protocol.findData("gemini"))
    assert dialog.endpoint.text() == GEMINI_ENDPOINT
    assert dialog.environment.text() == "GEMINI_API_KEY"
    assert dialog.timeout.value() == 60
    dialog.model.setText("gemini-test-model")
    dialog.validate_and_accept()
    assert dialog.result_settings.config.protocol == "gemini"
    assert budget.attempts == 0
    dialog.deleteLater()


@pytest.mark.parametrize("outcome", ["success", "failure", "close"])
def test_gemini_metadata_check_is_explicit_async_and_separate_from_analysis_budget(application, monkeypatch, outcome):
    from photocoach import coach_ui
    from photocoach.api_coach import ModelCheckResult, ModelCheckError, ApiError
    from photocoach.budget import SessionBudget
    budget = SessionBudget(call_limit=1)
    ticket = budget.reserve()
    budget.settle(ticket, success=False)
    dialog = coach_ui.ApiSettingsDialog(None, None, budget)
    dialog.protocol.setCurrentIndex(dialog.protocol.findData("gemini"))
    dialog.model.setText("gemini-test-model")
    dialog.key.setText("dummy-test-key")
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    gui_thread = threading.get_ident()
    calls = []

    def check(config, key, cancel):
        assert threading.get_ident() != gui_thread
        assert config.protocol == "gemini" and key == "dummy-test-key"
        calls.append(cancel)
        started.set()
        try:
            assert release.wait(5)
            if outcome == "failure":
                raise ModelCheckError(ApiError("authentication", http_status=403))
            return ModelCheckResult(True)
        finally:
            finished.set()

    monkeypatch.setattr(coach_ui, "check_gemini_model", check)
    assert not calls
    dialog.show()
    try:
        dialog.check_model()
        spin_until(application, started.is_set)
        dialog.check_model()  # No concurrent or queued duplicate.
        assert len(calls) == 1 and not dialog.model.isEnabled() and not dialog.save_button.isEnabled()
        if outcome == "close":
            dialog.reject()
            assert calls[0].is_set()
    finally:
        release.set()
    spin_until(application, lambda: finished.is_set() and dialog._check_worker is None)
    assert budget.attempts == 1 and budget.in_flight == 0 and budget.unresolved == 1
    text = dialog.model_check_status.text()
    assert "dummy-test-key" not in text
    if outcome == "success":
        assert "lookup succeeded" in text and dialog.save_button.isEnabled()
        dialog.model.setText("gemini-different-test")
        assert "Settings changed" in dialog.model_check_status.text()
        assert "lookup succeeded" not in dialog.model_check_status.text()
        assert len(calls) == 1
    elif outcome == "failure":
        assert "HTTP 403" in text and dialog.model_check_button.isEnabled()
    else:
        assert "lookup succeeded" not in text
    dialog.close()
    dialog.deleteLater()


def _configure_text_probe(view):
    from photocoach.api_coach import ApiConfig, GEMINI_ENDPOINT
    from photocoach.coach_ui import ApiSettings
    from photocoach.budget import SessionBudget
    view.api_settings = ApiSettings(ApiConfig(GEMINI_ENDPOINT, "gemini-test-model", "gemini"),
                                    {"call_limit": 1}, "dummy-probe-key")
    view.api_budget = SessionBudget(call_limit=1, input_usd_per_million="1", output_usd_per_million="2")
    view.coach_mode.setCurrentIndex(1)
    view._update_coach_status()


def _probe_review(monkeypatch, action=None, accepted=True):
    class Review:
        def __init__(self, *args):
            pass

        def exec(self):
            if action:
                action()
            return desktop.QDialog.DialogCode.Accepted if accepted else desktop.QDialog.DialogCode.Rejected

        def deleteLater(self):
            pass
    monkeypatch.setattr(desktop, "TextProbeReviewDialog", Review)


@pytest.mark.parametrize("outcome", ["cancel", "changed", "missing_key", "call_cap", "dollar_cap"])
def test_text_probe_review_budget_and_credentials_gate_sending(window, monkeypatch, outcome):
    from photocoach.coach_ui import ApiSettings
    _configure_text_probe(window)
    monkeypatch.setattr(desktop, "run_text_probe", lambda *a, **kw: pytest.fail("Must not send"))
    _probe_review(monkeypatch, action=(lambda: window.set_coach_paused(True)) if outcome == "changed" else None,
                  accepted=outcome != "cancel")
    if outcome == "missing_key":
        window.api_settings = ApiSettings(window.api_settings.config, {"call_limit": 1}, "")
        monkeypatch.delenv("PHOTOCOACH_API_KEY", raising=False)
    elif outcome == "call_cap":
        window.api_budget.configure(call_limit=0)
    elif outcome == "dollar_cap":
        window.api_budget.configure(budget_usd="0.01", reserve_usd="0.02")
    window.test_text_only()
    assert window._network_active is None and window.api_budget.attempts == 0


@pytest.mark.parametrize("outcome", ["ok", "other_text", "output_limit", "failure", "timeout", "edit", "pause", "switch"])
def test_text_probe_uses_shared_budget_worker_and_stale_result_rules(window, application, monkeypatch, outcome):
    from photocoach.text_probe import TextProbeResult
    from photocoach.api_coach import ApiError
    _configure_text_probe(window)
    _probe_review(monkeypatch)
    started, release = threading.Event(), threading.Event()
    calls = []
    gui_thread = threading.get_ident()
    result = TextProbeResult(outcome if outcome in ("ok", "other_text", "output_limit") else "ok", 10, 5)

    def run(config, key, cancel, progress=None):
        assert threading.get_ident() != gui_thread and key == "dummy-probe-key"
        calls.append(cancel)
        progress.advance("waiting")
        started.set()
        assert release.wait(5)
        if outcome == "failure":
            raise RuntimeError("secret-should-never-display")
        if outcome == "timeout":
            raise ApiError("timeout", transport_stage="waiting", elapsed_seconds=30, timeout_seconds=30)
        return result

    monkeypatch.setattr(desktop, "run_text_probe", run)
    monkeypatch.setattr(window.engine, "render", render_result)
    monkeypatch.setattr(window.engine, "coach_request", lambda *a: pytest.fail("No photos should be prepared"))
    try:
        window.test_text_only()
        spin_until(application, started.is_set)
        window._update_network_progress()
        assert "Text-only test" in window.coach_text.toPlainText()
        assert not window.text_probe_button.isEnabled()
        assert window.analyze_button.isEnabled() and window.analyze_button.text() == "Cancel analysis"
        window.test_text_only()
        assert len(calls) == 1 and window.api_budget.attempts == 1 and window.api_budget.in_flight == 1
        if outcome == "edit":
            window.exposure_slider.setValue(40)
            spin_until(application, lambda: window.store.preview_revision == window.store.current.revision)
            assert window._network_active is not None
        elif outcome == "pause":
            window.set_coach_paused(True)
        elif outcome == "switch":
            image = np.zeros((4, 6, 3), dtype=np.uint8)
            monkeypatch.setattr(window.engine, "load", lambda path: (
                SimpleNamespace(source_path=path, metadata={"photo_id": "photo-b", "visible_size": [6, 4]}), image))
            window.open_raw(Path("tests/fixtures/synthetic-b.ARW"))
            spin_until(application, lambda: window.store.current.photo_id == "photo-b")
        if outcome in ("edit", "pause", "switch"):
            old_text = window.coach_text.toPlainText()
            window._update_network_progress()
            assert window.coach_text.toPlainText() == old_text
    finally:
        release.set()
    spin_until(application, lambda: window._network_active is None)
    assert window.api_budget.attempts == 1 and window.api_budget.in_flight == 0
    assert not window._network_timer.isActive()
    text = window.coach_text.toPlainText()
    assert "secret-should-never-display" not in text
    if outcome in ("ok", "other_text", "output_limit"):
        assert text == result.text() and window.api_budget.known_cost_usd is not None
    elif outcome in ("failure", "timeout"):
        assert "Text-only test failed" in text and window.api_budget.known_cost_usd is None
    else:
        assert text != result.text()
    window.test_text_only()  # The exhausted shared cap must stop another request.
    assert len(calls) == 1


def test_text_probe_needs_no_open_photo_and_discloses_exact_payload(application, monkeypatch):
    import json
    from photocoach.text_probe import TextProbeResult, build_text_probe_payload
    from photocoach.coach_ui import TextProbeReviewDialog
    view = desktop.MainWindow()
    _configure_text_probe(view)
    assert view.store.current is None and view.text_probe_button.isEnabled()
    dialog = TextProbeReviewDialog(view, view.api_settings.config, view.api_budget)
    assert json.loads(dialog.payload.toPlainText()) == build_text_probe_payload(view.api_settings.config)
    assert "dummy-probe-key" not in dialog.payload.toPlainText()
    dialog.reject()
    dialog.deleteLater()
    _probe_review(monkeypatch)
    monkeypatch.setattr(desktop, "run_text_probe", lambda *a, **kw: TextProbeResult("ok", 10, 5))
    view.test_text_only()
    spin_until(application, lambda: view._network_active is None)
    assert view.api_budget.attempts == 1 and view.api_budget.known_cost_usd is not None
    assert view.coach_text.toPlainText() == TextProbeResult("ok", 10, 5).text()
    view.close()
    view.deleteLater()


def test_text_probe_controls_recover_when_test_finishes_before_export(window, application, monkeypatch):
    from photocoach.text_probe import TextProbeResult
    _configure_text_probe(window)
    _probe_review(monkeypatch)
    probe_started, probe_release = threading.Event(), threading.Event()
    export_started, export_release = threading.Event(), threading.Event()

    def probe(*args, **kwargs):
        probe_started.set()
        assert probe_release.wait(5)
        return TextProbeResult("ok", 10, 5)

    def export():
        export_started.set()
        assert export_release.wait(5)
        return Path("synthetic-no-file-written.jpg")

    monkeypatch.setattr(desktop, "run_text_probe", probe)
    try:
        window.test_text_only()
        spin_until(application, probe_started.is_set)
        window._freeze_output("Synthetic export")
        window._queue(desktop.Job("export", window._generation, export, window.store.current))
        spin_until(application, export_started.is_set)
        probe_release.set()
        spin_until(application, lambda: window._network_active is None)
        assert window._exporting and not window.text_probe_button.isEnabled()
    finally:
        probe_release.set()
        export_release.set()
    spin_until(application, lambda: window._active is None)
    assert not window._exporting and window.text_probe_button.isEnabled()


def test_split_wipe_and_hold_before_isolate_export_project_and_coach(window, application, monkeypatch, tmp_path):
    from photocoach.imaging import DecodedPhoto
    from photocoach.project import SCHEMA_VERSION, snapshot_project
    window.preview.configure_photo((12, 8))
    window.preview.display(np.zeros((8, 12, 3), dtype=np.uint8))
    window.change_exposure(75)
    spin_until(application, lambda: window._active is None and window._pending is None)

    snap = window.store.save_snapshot("Dark Ref")
    window.change_compare_snapshot(snap.id)
    window.set_split_compare(True)
    window._set_hold_before(True)
    assert window._split_compare and window._compare_ref_snapshot_id == snap.id and window.preview.hold_before

    # Project serialization stores actual state.values and exits/ignores non-persistent Split UI flags.
    doc = snapshot_project(window.store)
    assert doc["schema_version"] == SCHEMA_VERSION == 15
    assert doc["state"]["parameters"]["exposure_ev"] == pytest.approx(0.75)
    assert doc["state"]["compare_baseline"] is False
    assert doc["state"]["compare_snapshot_id"] is None

    # Export still uses latest state.values (0.75 EV), releasing Hold Before during freeze.
    linear = np.full((8, 12, 3), 0.12, dtype=np.float32)
    linear.setflags(write=False)
    destination = tmp_path / "split-export.tif"
    exported = []
    monkeypatch.setattr(desktop.QFileDialog, "getSaveFileName", lambda *args: (str(destination), "16-bit RGB TIFF (*.tif)"))
    monkeypatch.setattr(desktop, "validate_destination", lambda path, **kwargs: path)
    monkeypatch.setattr(desktop, "decode_raw", lambda path, opt, *, half_size: DecodedPhoto(
        linear, {"sha256": "photo-a", "visible_size": [12, 8], "orientation_flip": 0}, opt, half_size, path))
    monkeypatch.setattr(desktop, "sha256_file", lambda path: "photo-a")
    monkeypatch.setattr(desktop, "export_image", lambda path, pixels, *, source_path, options=ExportOptions(): exported.append(pixels.copy()) or path)

    window.choose_export(options=ExportOptions())
    assert not window.preview.hold_before
    spin_until(application, lambda: window._active is None and window._pending is None)
    assert len(exported) == 1
    np.testing.assert_array_equal(exported[0], render_srgb(linear, 0.75))

    # Coach trial & 100% crop inspection stay strictly on state.values.
    fake_photo = DecodedPhoto(
        linear,
        {"sha256": "photo-a", "photo_id": "photo-a", "visible_size": [12, 8], "output_size": [12, 8], "orientation_flip": 0},
        RawOptions(),
        False,
        window.store.current.source_path,
    )
    from photocoach.coach_agent import measure_preview
    real_engine = desktop.PreviewEngine()
    real_engine.cache.get = lambda *a, **k: fake_photo
    _, metrics_split = real_engine.inspect_region_100pct(window.store.current, 0.5, 0.5, 8, apply_current_edits=True)
    plain_trial = real_engine.render_trial_values(window.store.current, window.store.current.values, source_size=(12, 8))
    assert metrics_split["mean_luminance"] == pytest.approx(measure_preview(plain_trial)["whole"]["mean_luminance"], abs=1e-4)
    assert window.api_budget.attempts == 0


def test_export_dialog_custom_options_cancel_and_extension_guard(window, application, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QDialog
    from photocoach.imaging import DecodedPhoto, export_image as real_export_image
    from photocoach.workspace_ui import ExportDialog

    linear = np.full((120, 180, 3), 0.18, dtype=np.float32)
    linear.setflags(write=False)
    window._show_metadata({"visible_size": [180, 120], "photo_id": "photo-a"})
    window.change_exposure(25)
    spin_until(application, lambda: window._active is None and window._pending is None)
    before_rev = window.store.current.revision
    before_undo = list(window.store.undo_stack)
    before_dirty = window.store.dirty

    # Cancelling ExportDialog must not open QFileDialog or mutate state/budget.
    save_calls = []
    monkeypatch.setattr(desktop.QFileDialog, "getSaveFileName", lambda *args: save_calls.append(args) or ("", ""))
    monkeypatch.setattr(ExportDialog, "exec", lambda self: int(QDialog.DialogCode.Rejected))
    window.choose_export()
    assert save_calls == []
    assert window.store.current.revision == before_rev
    assert window.api_budget.attempts == 0

    # Unsupported extension must warn before RAW decode runs.
    decodes = []
    warnings = []
    monkeypatch.setattr(desktop, "decode_raw", lambda *a, **k: decodes.append(True))
    monkeypatch.setattr(desktop.QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(desktop.QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "bad.png"), "JPEG (*.jpg)"))
    window.choose_export(options=ExportOptions())
    assert warnings and not decodes

    # Accepting ExportDialog with custom resize + quality + screen sharpening forwards end-to-end.
    captured_dialogs = []

    def fake_exec(self):
        captured_dialogs.append(self.dimensions_label.text())
        self.set_export_options(
            ExportOptions("max_long_edge", 90, 78, "screen"),
            file_format="jpeg",
        )
        return int(QDialog.DialogCode.Accepted)

    destination = tmp_path / "custom-web.jpg"
    monkeypatch.setattr(ExportDialog, "exec", fake_exec)
    monkeypatch.setattr(desktop.QFileDialog, "getSaveFileName", lambda *args: (str(destination), "JPEG (*.jpg)"))
    monkeypatch.setattr(desktop, "decode_raw", lambda path, opt, *, half_size: DecodedPhoto(
        linear, {"sha256": "photo-a", "visible_size": [180, 120], "output_size": [180, 120], "orientation_flip": 0}, opt, half_size, path))
    monkeypatch.setattr(desktop, "sha256_file", lambda path: "photo-a")
    monkeypatch.setattr(desktop, "export_image", real_export_image)

    window.choose_export()
    spin_until(application, lambda: window._active is None and window._pending is None)

    assert captured_dialogs and "180 × 120 px" in captured_dialogs[0]
    assert destination.is_file()
    from PIL import Image
    with Image.open(destination) as exported:
        assert exported.size == (90, 60)
    assert "90 × 60 px" in window.output_status.text()
    assert "JPEG Q78" in window.output_status.text()
    assert "screen" in window.output_status.text()
    assert window._last_export_options == ExportOptions("max_long_edge", 90, 78, "screen")
    assert window._last_export_format == "jpeg"
    assert window._last_export_dir == tmp_path
    assert window.store.current.revision == before_rev
    assert window.store.undo_stack == before_undo
    assert window.store.dirty == before_dirty
    assert window.api_budget.attempts == 0

    # Second export in Chinese mode as 16-bit TIFF with Print sharpening preserves session defaults.
    window.set_language("zh")
    seen_initial: list[tuple[ExportOptions, str, str]] = []
    seen_suggested: list[str] = []

    def fake_exec_tiff(self):
        seen_initial.append((self.export_options(), self.export_format(), self.windowTitle()))
        self.set_export_options(
            ExportOptions("max_long_edge", 120, 95, "print"),
            file_format="tiff",
        )
        return int(QDialog.DialogCode.Accepted)

    tif_dest = tmp_path / "custom-print.tif"
    monkeypatch.setattr(ExportDialog, "exec", fake_exec_tiff)
    monkeypatch.setattr(
        desktop.QFileDialog,
        "getSaveFileName",
        lambda _p, _t, suggested, *_rest: seen_suggested.append(suggested) or (str(tif_dest), "16-bit RGB TIFF (*.tif)"),
    )
    window.choose_export()
    spin_until(application, lambda: window._active is None and window._pending is None)

    assert seen_initial == [(ExportOptions("max_long_edge", 90, 78, "screen"), "jpeg", "导出设置")]
    assert seen_suggested and Path(seen_suggested[0]).parent == tmp_path
    assert tif_dest.is_file()
    assert "已导出：" in window.output_status.text()
    assert "120 × 80 px" in window.output_status.text()
    assert "16 位 TIFF" in window.output_status.text()
    assert "输出锐化：打印" in window.output_status.text()
    assert window._last_export_format == "tiff"
    assert window.api_budget.attempts == 0


def test_rapid_photo_switches_cancel_compare_prune_protected_jobs_and_unstick_wb_pick(window, application, monkeypatch):
    compare_started = threading.Event()
    release_compare = threading.Event()
    seen_cancels = []
    loaded_names = []
    wb_ran = []

    def slow_compare(state, ref_snapshot=None, request=None):
        seen_cancels.append(window.engine.cancel)
        compare_started.set()
        if not release_compare.wait(5):
            raise TimeoutError("compare worker timed out")
        return np.zeros((4, 6, 3), dtype=np.uint8), 0.001, None

    def fake_load(path):
        loaded_names.append(Path(path).name)
        photo = SimpleNamespace(
            source_path=path,
            metadata={"photo_id": f"id-{Path(path).name}", "visible_size": [6, 4]},
        )
        return photo, np.full((4, 6, 3), 64, dtype=np.uint8)

    monkeypatch.setattr(window.engine, "render_reference", slow_compare)
    monkeypatch.setattr(window.engine, "load", fake_load)
    monkeypatch.setattr(desktop, "sample_white_balance", lambda state, pos: wb_ran.append(pos))
    try:
        window.split_compare_button.click()
        spin_until(application, compare_started.is_set)
        assert seen_cancels and seen_cancels[0] is not None

        # Simulate a pending wb_pick queued behind the active compare_ref job.
        window._wb_sampling = True
        window.pick_wb.setEnabled(False)
        window._queue(desktop.Job(
            "wb_pick", window._generation,
            lambda: desktop.sample_white_balance(window.store.current, (0.5, 0.5)),
            window.store.current,
        ))
        assert any(j.kind == "wb_pick" for j in window._protected_jobs)

        # Rapidly switch to photo_b then photo_c before compare_ref finishes.
        window.open_raw(Path("tests/fixtures/synthetic-b.ARW"))
        window.open_raw(Path("tests/fixtures/synthetic-c.ARW"))
        assert seen_cancels[0].is_set()
        assert not window._wb_sampling
        assert [j.kind for j in window._protected_jobs] == ["load"]
    finally:
        release_compare.set()

    spin_until(application, lambda: window._active is None and not window._protected_jobs and window._pending is None)
    assert loaded_names == ["synthetic-c.ARW"]
    assert wb_ran == []
    assert window.store.current.photo_id == "id-synthetic-c.ARW"
    assert not window._wb_sampling
    assert window.pick_wb.isEnabled()
    assert window.api_budget.attempts == 0


def test_slider_burst_and_settle_evicts_pending_slots_and_cancels_active_adjusting(window, application, monkeypatch):
    from concurrent.futures import CancelledError

    started = threading.Event()
    release = threading.Event()
    adjust_revs = []
    detail_revs = []
    cancel_events = []

    def fake_adjusting(state, request):
        adjust_revs.append(state.revision)
        cancel_events.append(window.engine.cancel)
        if len(adjust_revs) == 1:
            started.set()
            if not release.wait(5):
                raise TimeoutError("adjusting worker timed out")
            if window.engine.cancel is not None and window.engine.cancel.is_set():
                raise CancelledError()
        return np.full((4, 6, 3), state.revision, dtype=np.uint8), 0.001, {}

    def fake_detail(state, request):
        detail_revs.append(state.revision)
        return render_result(state)

    monkeypatch.setattr(window.engine, "adjusting", fake_adjusting)
    monkeypatch.setattr(window.engine, "detail", fake_detail)
    monkeypatch.setattr(window.engine, "render", render_result)
    try:
        window._begin_parameter_gesture("exposure_ev")
        window.change_exposure(5)
        window._render_timer.stop()
        window.request_preview(interactive=True)
        spin_until(application, started.is_set)

        # Seed backdrop/compare slots that a fresh edit must drop/preserve properly.
        window._pending_backdrop = desktop.Job("backdrop", window._generation, lambda: None, window.store.current)

        for step_idx in range(1, 16):
            window.change_exposure(step_idx * 5)
            window._render_timer.stop()
            window.request_preview(interactive=True)
            assert window._pending is not None
            assert window._pending_backdrop is None
        assert cancel_events[0] is not None and cancel_events[0].is_set()
        final_rev = window.store.current.revision
        assert window._pending.snapshot.revision == final_rev
    finally:
        release.set()

    spin_until(application, lambda: window._active is None and window._pending is None)
    window._finish_gesture()
    spin_until(application, lambda: window._active is None and window._pending is None and window._pending_detail is None)
    assert len(adjust_revs) == 2 and adjust_revs[-1] == final_rev
    assert detail_revs and detail_revs[-1] == final_rev
    assert window.store.preview_revision == final_rev


def test_cancel_in_flight_api_prepare_and_close_with_active_load(window, application, monkeypatch):
    from photocoach.api_coach import ApiConfig
    from photocoach.settings import ApiSettings

    # 1. Active api_prepare receives cancel when invalidated by an edit.
    window.api_settings = ApiSettings(ApiConfig(model="test-model"), {}, "dummy")
    window.coach_mode.setCurrentIndex(1)
    prep_started = threading.Event()
    prep_release = threading.Event()
    prep_cancels = []

    def slow_coach_request(state, before, events, question, *, follow_up=None):
        prep_cancels.append(window.engine.cancel)
        prep_started.set()
        if not prep_release.wait(5):
            raise TimeoutError("api_prepare timed out")
        from photocoach.coach import build_request
        img = np.zeros((4, 6, 3), dtype=np.uint8)
        return build_request(state, before, events, img, img, question)

    monkeypatch.setattr(window.engine, "coach_request", slow_coach_request)
    monkeypatch.setattr(window.engine, "render", render_result)
    try:
        window.analyze()
        spin_until(application, prep_started.is_set)
        assert prep_cancels and prep_cancels[0] is not None and not prep_cancels[0].is_set()
        window.change_exposure(25)
        assert prep_cancels[0].is_set()
    finally:
        prep_release.set()
    spin_until(application, lambda: window._active is None and window._pending is None and not window._render_timer.isActive())
    assert window.api_budget.attempts == 0

    # 2. closeEvent sets cancel on active load and queued protected jobs.
    load_started = threading.Event()
    load_release = threading.Event()
    load_cancels = []

    def slow_load(path):
        load_cancels.append(window.engine.cancel)
        load_started.set()
        if not load_release.wait(5):
            raise TimeoutError("load timed out")
        return SimpleNamespace(source_path=path, metadata={"photo_id": "p2", "visible_size": [6, 4]}), np.zeros((4, 6, 3), np.uint8)

    monkeypatch.setattr(window.engine, "load", slow_load)
    extra_cancel = threading.Event()
    try:
        window.open_raw(Path("tests/fixtures/closing-raw.ARW"))
        spin_until(application, load_started.is_set)
        window._protected_jobs.append(desktop.Job("wb_pick", window._generation, lambda: None, cancel=extra_cancel))
        window._close_approved = True
        window.close()
        assert window._closing
        assert load_cancels and load_cancels[0] is not None and load_cancels[0].is_set()
        assert extra_cancel.is_set()
        assert not window._wb_sampling
    finally:
        load_release.set()
    spin_until(application, lambda: window._active is None)


def test_resize_zoom_and_overlay_never_cancel_active_load_or_api_prepare_and_wb_prune_on_edit(window, application, monkeypatch):
    from photocoach.api_coach import ApiConfig
    from photocoach.settings import ApiSettings

    # 1. Resize / _view_changed during active load must NOT cancel load or lock controls.
    load_started = threading.Event()
    load_release = threading.Event()
    load_cancels = []

    def gated_load(path):
        load_cancels.append(window.engine.cancel)
        load_started.set()
        if not load_release.wait(5):
            raise TimeoutError("gated load timed out")
        return SimpleNamespace(source_path=path, metadata={"photo_id": "id-b", "visible_size": [100, 80]}), np.zeros((80, 100, 3), dtype=np.uint8)

    monkeypatch.setattr(window.engine, "load", gated_load)
    try:
        window.open_raw(Path("tests/fixtures/resize-safe.ARW"))
        spin_until(application, load_started.is_set)
        window._view_changed()
        window.resize(1360, 860)
        application.processEvents()
        assert load_cancels and load_cancels[0] is not None and not load_cancels[0].is_set()
    finally:
        load_release.set()
    spin_until(application, lambda: window._active is None)
    assert window.open_button.isEnabled()
    assert window.exposure_slider.isEnabled()
    assert window.store.current.photo_id == "id-b"

    # 2. Zoom / view change / non-edit overlay toggle during active api_prepare must NOT cancel it.
    window.api_settings = ApiSettings(ApiConfig(model="test-model"), {}, "dummy")
    window.coach_mode.setCurrentIndex(1)
    prep_started = threading.Event()
    prep_release = threading.Event()
    prep_cancels = []

    def gated_coach_request(state, before, events, question, *, follow_up=None):
        prep_cancels.append(window.engine.cancel)
        prep_started.set()
        if not prep_release.wait(5):
            raise TimeoutError("gated api_prepare timed out")
        from photocoach.coach import build_request
        img = np.zeros((4, 6, 3), dtype=np.uint8)
        return build_request(state, before, events, img, img, question)

    monkeypatch.setattr(window.engine, "coach_request", gated_coach_request)
    monkeypatch.setattr(window.engine, "render", render_result)
    review_called = []
    monkeypatch.setattr(window, "review_api_request", lambda req, job: review_called.append(req.state_version))
    try:
        window.analyze()
        spin_until(application, prep_started.is_set)
        window._view_changed()
        window._cancel_obsolete_render()
        assert prep_cancels and prep_cancels[0] is not None and not prep_cancels[0].is_set()
    finally:
        prep_release.set()
    spin_until(application, lambda: window._active is None and not window._protected_jobs)
    assert review_called == [window.store.current.revision]

    # 3. Queued wb_pick pruned on edit recovers _wb_sampling & pick_wb; _coach_cancel_requested resets on edit.
    blocker_started = threading.Event()
    blocker_release = threading.Event()
    wb_calls = []

    def blocking_render(state):
        if len(wb_calls) == 0 and not blocker_started.is_set():
            blocker_started.set()
            blocker_release.wait(5)
        return render_result(state)

    monkeypatch.setattr(window.engine, "render", blocking_render)
    monkeypatch.setattr(desktop, "sample_white_balance", lambda state, pos: wb_calls.append(pos))
    try:
        window._coach_cancel_requested = True
        window.request_preview()
        spin_until(application, blocker_started.is_set)
        window._wb_sampling = True
        window.pick_wb.setEnabled(False)
        window._queue(desktop.Job(
            "wb_pick", window._generation,
            lambda: desktop.sample_white_balance(window.store.current, (0.5, 0.5)),
            window.store.current,
        ))
        window.change_exposure(45)
        assert not window._coach_cancel_requested
    finally:
        blocker_release.set()
    spin_until(application, lambda: window._active is None and not window._protected_jobs and window._pending is None)
    assert wb_calls == []
    assert not window._wb_sampling
    assert window.pick_wb.isEnabled()


def test_selective_coach_subset_live_preview_parity_single_undo_and_policy_guards(window, application, monkeypatch):
    from dataclasses import replace

    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import compose_action_subset, resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, Finding, VerificationCheck
    from photocoach.composition import Composition
    from photocoach.imaging import DecodedPhoto
    from photocoach.project import snapshot_project, validate_project
    from photocoach.spots import SpotRemoval
    from photocoach.state import EditValues

    # Ensure real PreviewEngine.render_trial_values executes cleanly against a colorful synthetic RAW frame.
    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    linear = np.stack(
        [
            0.04 + 0.14 * (xx / max(1, w - 1)),
            0.05 + 0.12 * (yy / max(1, h - 1)),
            0.08 + 0.22 * (1.0 - yy / max(1, h - 1)),
        ],
        axis=-1,
    ).astype(np.float32)
    window.store.activate(window.store.current.source_path, "a" * 64)
    linear.setflags(write=False)
    photo = DecodedPhoto(
        linear,
        {"sha256": window.store.current.photo_id, "visible_size": [w, h], "output_size": [w, h], "orientation": 1},
        RawOptions(),
        False,
        window.store.current.source_path,
    )
    monkeypatch.setattr(window.engine.cache, "peek_loaded", lambda *_a, **_k: None)
    monkeypatch.setattr(window.engine.cache, "get", lambda *_a, **_k: photo)
    monkeypatch.setattr(window.engine, "render", render_result)
    monkeypatch.setattr(window.engine, "detail", desktop.PreviewEngine.detail.__get__(window.engine, desktop.PreviewEngine))

    # Preserve non-neutral composition, spots, and goal across selective Coach subset apply.
    window.store.apply_changes(
        [
            ("composition", Composition((0.05, 0.05, 0.95, 0.95), angle=1.0)),
            ("spots", (SpotRemoval("s1", (0.2, 0.2), (0.3, 0.2)),)),
            ("goal", "Balanced sunset with crisp foreground"),
        ],
        primary_parameter="spots",
    )
    window.coach_mode.setCurrentIndex(0)
    window._sync_controls()
    state = window.store.current
    baseline_values = state.values
    baseline_rev = state.revision
    undo_before = len(window.store.undo_stack)
    budget_before = window.api_budget.attempts
    mock_before = window.coach.calls

    proposal = [
        {"operation": "add", "parameter": "exposure_ev", "value": 0.45},
        {"operation": "set", "parameter": "color_mixer.blue.saturation", "value": -28.0},
        {
            "operation": "create_mask",
            "kind": "radial",
            "name": "Key Glow",
            "start": [0.22, 0.30],
            "end": [0.74, 0.82],
            "exposure_ev": 0.50,
            "warmth": 0.30,
            "highlights": 0.10,
            "shadows": 0.25,
            "inverted": False,
            "angle": 0.0,
            "feather": 0.8,
        },
        {
            "operation": "create_mask",
            "kind": "radial",
            "name": "Ambient Falloff",
            "start": [0.16, 0.24],
            "end": [0.80, 0.88],
            "exposure_ev": -0.35,
            "warmth": -0.10,
            "highlights": -0.10,
            "shadows": -0.10,
            "inverted": True,
            "angle": 0.0,
            "feather": 0.85,
        },
        {"operation": "set", "parameter": "detail.sharpening", "value": 55.0},
    ]
    actions = resolve_actions(proposal, baseline_values, size=(w, h))
    full_changes = actions[0].changes or ((actions[0].parameter, actions[0].new_value),)
    full_values = replace(baseline_values, **dict(full_changes))
    before_px = window.engine.render_trial_values(state, baseline_values, source_size=(w, h))
    full_px = window.engine.render_trial_values(state, full_values, source_size=(w, h))

    plan = AgentPlan(
        "recommend",
        "Boost key glow and tone while cooling blues and crisping detail.",
        (Finding("center", "Foreground dim.", "Balanced multi-step edit.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "increase", "Brighten foreground."),),
        "Reduced preview check.",
    )
    report = AgentReport("review", True, current_preview=before_px, trial_preview=full_px)
    fb = CoachFeedback(
        photo_id=state.photo_id,
        session_id=state.session_id,
        state_version=state.revision,
        main_change="Multi-group edit.",
        reason="Improves separation.",
        next_step_or_stop="Toggle items in Preview trial.",
        observe_and_stop_when="Check highlight texture.",
        evidence=("Observed: dim foreground.",),
        actions=actions,
        agent_plan=plan,
        agent_report=report,
    )
    window.coach_text.show_feedback(fb)
    application.processEvents()

    # Open TrialDialog, uncheck Ambient Falloff and Sharpening (3/5 selected), and verify real serial worker render parity.
    window.coach_response.open_trial()
    application.processEvents()
    items = window.coach_response._action_items
    assert len(items) == 5
    falloff_id = next(it.id for it in items if "Ambient Falloff" in it.label)
    sharp_id = next(it.id for it in items if it.path == "detail.sharpening")
    kept_ids = tuple(it.id for it in items if it.id not in (falloff_id, sharp_id))

    # Rapid toggle tests latest-slot cancellation: uncheck Ambient Falloff, then immediately uncheck Sharpening.
    window.coach_response.set_action_item_selected(falloff_id, False)
    window.coach_response.set_action_item_selected(sharp_id, False)
    spin_until(
        application,
        lambda: (
            window._active is None
            and window._pending_trial_subset is None
            and window.coach_response._subset_preview_pending_ids is None
            and (id(fb), kept_ids) in window.coach_response._subset_preview_cache
        ),
    )

    assert window.api_budget.attempts == budget_before
    assert window.coach.calls == mock_before
    assert window.store.current.revision == baseline_rev
    assert len(window.store.undo_stack) == undo_before

    subset_action = compose_action_subset(actions[0], kept_ids, baseline_values)
    assert subset_action is not None
    expected_subset_values = replace(baseline_values, **dict(subset_action.changes))
    direct_subset_px = window.engine.render_trial_values(state, expected_subset_values, source_size=(w, h))
    cached_subset_px = window.coach_response._subset_preview_cache[(id(fb), kept_ids)]
    assert np.array_equal(cached_subset_px, direct_subset_px)
    assert not np.array_equal(cached_subset_px, full_px)

    # Apply the 3/5 subset from TrialDialog -> 1 Undo step, Schema-15 valid, no false staleness warning.
    window.coach_response.trial_apply.click()
    application.processEvents()
    assert not window.coach_response.trial.isVisible()
    assert len(window.store.undo_stack) == undo_before + 1
    applied_vals = window.store.current.values
    assert applied_vals.exposure_ev == pytest.approx(0.45)
    assert applied_vals.color_mixer.bands[5][1] == pytest.approx(-28.0)
    assert applied_vals.detail.sharpening == 0.0
    assert [g.name for g in applied_vals.local_gradients] == ["Key Glow"]
    assert applied_vals.composition == baseline_values.composition
    assert applied_vals.spots == baseline_values.spots
    assert applied_vals.goal == baseline_values.goal
    assert window.coach_response.apply_button.text() == "Applied (3/5) ✓"
    assert not window.coach_response.apply_button.isEnabled()
    assert "Edit or question changed." not in window.coach_text.toPlainText()
    assert "Applied 3/5 selected" in window.coach_summary.text()
    validate_project(snapshot_project(window.store))

    # Single Undo restores exact pre-apply values; Redo restores subset cleanly; second Undo restores baseline.
    window.undo()
    application.processEvents()
    assert window.store.current.values == baseline_values
    assert "Edit or question changed." in window.coach_text.toPlainText()
    window.redo()
    application.processEvents()
    assert window.store.current.values == applied_vals
    window.undo()
    application.processEvents()
    assert window.store.current.values == baseline_values

    # Policy-blocked feedback ("inspect" or action_notice even when can_apply=True) hides checklist and blocks all Apply paths.
    for blocked_decision, notice in (("inspect", ""), ("recommend", "Policy blocked.")):
        blocked_fb = replace(
            fb,
            state_version=window.store.current.revision,
            agent_plan=replace(plan, decision=blocked_decision),
            action_notice=notice,
        )
        window.coach_text.show_feedback(blocked_fb)
        application.processEvents()
        assert not window.coach_response.select_actions_button.isVisible()
        assert not window.coach_response.apply_button.isEnabled()
        assert not window.coach_response.reader_apply.isEnabled()
        assert window._apply_coach_suggestion(0) is False
        assert window._apply_coach_subset_suggestion(0, kept_ids, False) is False
        assert window._apply_coach_subset_suggestion(0, kept_ids, True) is False
        window.coach_response.open_trial()
        assert not window.coach_response.trial_actions_panel.isVisible()
        assert not window.coach_response.trial_apply.isVisible()
        window.coach_response.trial.hide()

    # Worker cancellation on TrialDialog close preserves Store & clears pending state.
    window.coach_text.show_feedback(replace(fb, state_version=window.store.current.revision))
    application.processEvents()
    window.coach_response.open_trial()
    window.coach_response.set_action_item_selected(falloff_id, False)
    window.coach_response.trial.hide()
    spin_until(application, lambda: window._active is None and window._pending_trial_subset is None)
    assert window.store.current.values == baseline_values


def test_main_window_multi_candidate_switch_subset_apply_and_single_undo(window, application, monkeypatch):
    from dataclasses import replace

    from photocoach.coach import CoachFeedback
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, Finding, TrialCandidate, VerificationCheck, score_trial_candidate
    from photocoach.imaging import DecodedPhoto
    from photocoach.project import snapshot_project, validate_project
    from photocoach.state import EditValues

    h, w = 64, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    linear = np.stack(
        [
            0.05 + 0.14 * (xx / max(1, w - 1)),
            0.06 + 0.12 * (yy / max(1, h - 1)),
            0.08 + 0.18 * (1.0 - yy / max(1, h - 1)),
        ],
        axis=-1,
    ).astype(np.float32)
    linear.setflags(write=False)
    window.store.activate(window.store.current.source_path, "a" * 64)
    photo = DecodedPhoto(
        linear,
        {"sha256": window.store.current.photo_id, "visible_size": [w, h], "output_size": [w, h], "orientation": 1},
        RawOptions(),
        False,
        window.store.current.source_path,
    )
    monkeypatch.setattr(window.engine.cache, "peek_loaded", lambda *_a, **_k: None)
    monkeypatch.setattr(window.engine.cache, "get", lambda *_a, **_k: photo)
    monkeypatch.setattr(window.engine, "render", render_result)
    monkeypatch.setattr(window.engine, "detail", desktop.PreviewEngine.detail.__get__(window.engine, desktop.PreviewEngine))

    state = window.store.current
    baseline_values = state.values
    undo_before = len(window.store.undo_stack)
    a1 = resolve_actions([{"operation": "add", "parameter": "exposure_ev", "value": 0.45}], baseline_values, size=(w, h))
    a2 = resolve_actions(
        [
            {"operation": "add", "parameter": "exposure_ev", "value": 0.65},
            {"operation": "set", "parameter": "contrast", "value": 0.25},
        ],
        baseline_values,
        size=(w, h),
    )
    v1 = replace(baseline_values, **dict(a1[0].changes))
    v2 = replace(baseline_values, **dict(a2[0].changes))
    before_px = window.engine.render_trial_values(state, baseline_values, source_size=(w, h))
    px1 = window.engine.render_trial_values(state, v1, source_size=(w, h))
    px2 = window.engine.render_trial_values(state, v2, source_size=(w, h))
    plan = AgentPlan(
        "recommend",
        "Lift exposure cleanly",
        (Finding("center", "Foreground dim.", "Needs lift.", "technical", "high"),),
        (VerificationCheck("center", "mean_luminance", "increase", "Lift foreground"),),
        "Check highlights",
    )
    r1 = AgentReport("review", True, current_preview=before_px, trial_preview=px1)
    r2 = AgentReport("review", True, current_preview=before_px, trial_preview=px2)
    c1 = TrialCandidate(1, a1, plan, r1, {}, score_trial_candidate(r1, {"whole_luminance_delta": 0.05}, plan=plan), action_label=a1[0].label, rendered=True)
    c2 = TrialCandidate(2, a2, plan, r2, {}, score_trial_candidate(r2, {"whole_luminance_delta": 0.08}, plan=plan), action_label=a2[0].label, rendered=True)

    fb = CoachFeedback(
        photo_id=state.photo_id,
        session_id=state.session_id,
        state_version=state.revision,
        main_change="Two trial options",
        reason="Candidate 1 is selected by default; Candidate 2 adds contrast.",
        next_step_or_stop="Compare Trial 1 and Trial 2",
        observe_and_stop_when="Check highlight texture",
        evidence=("Observed: center midtones dim.",),
        actions=a1,
        agent_plan=plan,
        agent_report=r1,
        trial_candidates=(c1, c2),
    )
    window.coach_text.show_feedback(fb)
    application.processEvents()
    window.coach_response.open_trial()
    application.processEvents()
    assert window.coach_response.active_trial_index == 1

    # Switch to Trial 2 and uncheck Contrast -> subset worker renders Trial 2 subset, 1 Undo applies & reverts cleanly.
    window.coach_response.select_trial_candidate(2)
    application.processEvents()
    assert window.coach_response.active_trial_index == 2
    contrast_id = next(it.id for it in window.coach_response._action_items if it.path == "contrast")
    kept_ids = tuple(it.id for it in window.coach_response._action_items if it.id != contrast_id)
    window.coach_response.set_action_item_selected(contrast_id, False)
    spin_until(
        application,
        lambda: (
            window._active is None
            and window._pending_trial_subset is None
            and (id(fb), 2, kept_ids) in window.coach_response._subset_preview_cache
        ),
    )
    window.coach_response.trial_apply.click()
    application.processEvents()
    assert len(window.store.undo_stack) == undo_before + 1
    assert window.store.current.values.exposure_ev == pytest.approx(0.65)
    assert window.store.current.values.contrast == pytest.approx(baseline_values.contrast)
    assert "Edit or question changed." not in window.coach_text.toPlainText()
    validate_project(snapshot_project(window.store))

    window.undo()
    application.processEvents()
    assert window.store.current.values == baseline_values


def test_canvas_roi_pointing_ui_send_review_and_mutual_exclusion(window, application, monkeypatch):
    from photocoach.api_coach import ApiConfig, GEMINI_ENDPOINT
    from photocoach.coach import build_request
    from photocoach.coach_ui import SendReviewDialog

    cfg = ApiConfig(GEMINI_ENDPOINT, "gemini-3.5-flash", "gemini")

    try:
        assert window.coach_roi_button.parentWidget() is not window.photo_toolbar
        assert len(window.coach_question_actions) == 4
        window.preview.configure_photo((120, 90))
        baseline_rev = window.store.current.revision
        undo_before = len(window.store.undo_stack)

        # Toggle ROI picker on and verify mutual exclusion with WB, spots, and split compare
        window.coach_roi_button.setChecked(True)
        application.processEvents()
        assert window.preview.selecting_coach_roi is True

        window.pick_wb.setChecked(True)
        application.processEvents()
        assert window.coach_roi_button.isChecked() is False
        assert window.preview.selecting_coach_roi is False
        window.pick_wb.setChecked(False)

        window.coach_roi_button.setChecked(True)
        application.processEvents()
        window.spots_editor.edit_on_photo.setChecked(True)
        application.processEvents()
        assert window.coach_roi_button.isChecked() is False
        window.spots_editor.edit_on_photo.setChecked(False)

        window.coach_roi_button.setChecked(True)
        application.processEvents()
        window.set_split_compare(True)
        application.processEvents()
        assert window.coach_roi_button.isChecked() is False
        window.set_split_compare(False)

        window.coach_roi_button.setChecked(True)
        application.processEvents()
        window.change_compare(True)
        application.processEvents()
        assert window.coach_roi_button.isChecked() is False
        window.change_compare(False)
        spin_until(application, lambda: window._active is None and window._pending is None)
        application.processEvents()
        baseline_rev = window.store.current.revision
        assert len(window.store.undo_stack) == undo_before

        # Programmatic ask_about_region activates canvas overlay, clear button, and question text
        assert window.ask_about_region((0.25, 0.20, 0.75, 0.80), "Check shadow detail here?", submit=False) is True
        application.processEvents()
        assert window.preview.coach_roi == (0.25, 0.20, 0.75, 0.80)
        assert window.coach_roi_clear_button.isHidden() is False
        assert "Check shadow detail here?" in window.question.toPlainText()
        assert "Question updated" in window.coach_text.toPlainText()

        # Toggling Change region on then cancelling restores the committed ROI status message
        window.coach_roi_button.setChecked(True)
        application.processEvents()
        assert "Drag on the photo" in window.status.text()
        window.coach_roi_button.setChecked(False)
        application.processEvents()
        assert "Coach region set" in window.status.text()

        # EN/ZH localization keeps controls non-hidden with translated labels
        window.set_language("zh")
        application.processEvents()
        assert "区域" in window.coach_roi_button.text()
        assert window.coach_roi_clear_button.text() == "清除"

        px = np.full((60, 80, 3), 64, dtype=np.uint8)
        req_roi = build_request(
            window.store.current,
            window.store.current,
            [],
            px,
            px,
            "Check shadow detail here?",
            roi=(0.25, 0.20, 0.75, 0.80),
        )
        dlg_zh = SendReviewDialog(window, req_roi, cfg, window.api_budget)
        assert dlg_zh.roi_note.isHidden() is False
        assert "区域" in dlg_zh.roi_note.text()
        dlg_zh.close()
        dlg_zh.deleteLater()

        window.set_language("en")
        application.processEvents()
        assert "Change region" in window.coach_roi_button.text()
        assert window.coach_roi_clear_button.text() == "Clear"
        assert window.coach_roi_button.isHidden() is False
        assert window.coach_roi_clear_button.isHidden() is False

        dlg_en = SendReviewDialog(window, req_roi, cfg, window.api_budget)
        assert dlg_en.roi_note.isHidden() is False
        assert "selected region" in dlg_en.roi_note.text().lower()
        dlg_en.close()
        dlg_en.deleteLater()

        req_none = build_request(window.store.current, window.store.current, [], px, px, "Overall look?")
        dlg_none = SendReviewDialog(window, req_none, cfg, window.api_budget)
        assert dlg_none.roi_note.isHidden() is True
        dlg_none.close()
        dlg_none.deleteLater()

        # Offline analyze() forwards roi only when active and leaves StateStore & api_budget untouched
        captured_calls: list[dict] = []

        def fake_coach_request(*args, **kwargs):
            captured_calls.append(kwargs)
            return req_roi if kwargs.get("roi") is not None else req_none

        monkeypatch.setattr(window.engine, "coach_request", fake_coach_request)
        window.coach_mode.setCurrentIndex(0)
        window.analyze()
        spin_until(application, lambda: len(captured_calls) == 1)
        spin_until(application, lambda: window._active is None)
        assert captured_calls[0].get("roi") == (0.25, 0.20, 0.75, 0.80)

        window.clear_coach_roi()
        application.processEvents()
        assert window.preview.coach_roi is None
        assert window.coach_roi_clear_button.isHidden() is True

        window.analyze()
        spin_until(application, lambda: len(captured_calls) == 2)
        spin_until(application, lambda: window._active is None)
        assert "roi" not in captured_calls[1]

        assert window.api_budget.attempts == 0
        assert window.store.current.revision == baseline_rev
        assert len(window.store.undo_stack) == undo_before
    finally:
        window.set_language("en")
        application.processEvents()


def test_mainwindow_forwards_immutable_presets_and_snapshots_to_agent_runtime(window, application, monkeypatch):
    from photocoach import api_coach as api
    from photocoach.agent_runtime import AgentRunResult, AgentRuntime
    from photocoach.coach import CoachFeedback
    from photocoach.coach_agent import AgentPlan, AgentReport, Finding, VerificationCheck
    from photocoach.presets import create_preset
    from photocoach.settings import ApiSettings
    from photocoach.state import EditValues

    _, window._presets = create_preset(window._presets, "Soft Film Test", EditValues(contrast=0.12))
    snap = window.store.save_snapshot("Baseline Snapshot Test")
    window.store.set_compare_snapshot(snap.id)
    window.coach_mode.setCurrentIndex(1)
    window.api_settings = ApiSettings(
        api.ApiConfig(api.GEMINI_ENDPOINT, "gemini-3.8-flash", "gemini"),
        {},
        key_source="saved",
    )
    monkeypatch.setattr(desktop, "resolve_api_key", lambda *a: "test-key")
    window.question.setPlainText("Check presets and snapshots cleanly.")

    captured: dict[str, object] = {}

    class AcceptReview:
        include_before = SimpleNamespace(isChecked=lambda: True)
        skip_session = SimpleNamespace(isChecked=lambda: False)

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return desktop.QDialog.DialogCode.Accepted

        def selected_max_turns(self):
            return 3

        def selected_retouch_mode(self):
            return "full_retouch"

        def deleteLater(self):
            pass

    def fake_run(self, request, *, user_presets=(), snapshots=(), **_kwargs):
        captured["user_presets"] = user_presets
        captured["snapshots"] = snapshots
        plan = AgentPlan(
            decision="stop",
            objective="Summarize existing presets and snapshots.",
            findings=(Finding("whole", "Look matches.", "No slider edits needed.", "technical", "medium"),),
            checks=(VerificationCheck("whole", "visual", "visual", "Unchanged."),),
            uncertainty="Read-only summary.",
        )
        fb = CoachFeedback(
            photo_id=request.photo_id,
            session_id=request.session_id,
            state_version=request.state_version,
            main_change="None",
            reason="Summary only.",
            next_step_or_stop="Manage manually in Edit -> Presets or History -> Snapshots.",
            observe_and_stop_when="Done",
            evidence=("Compared existing preset and snapshot.",),
            source="mock",
            actions=(),
            agent_plan=plan,
            agent_report=AgentReport("review", True),
        )
        return AgentRunResult(feedback=fb, spans=(), per_turn=(), aborted_reason="")

    monkeypatch.setattr(desktop, "SendReviewDialog", AcceptReview)
    monkeypatch.setattr(AgentRuntime, "run", fake_run)
    img = np.full((32, 48, 3), 80, dtype=np.uint8)
    monkeypatch.setattr(window.engine, "coach_request", lambda s, b, e, q, roi=None: desktop.build_request(s, b, e, img, img, q, roi=roi))

    job = desktop.Job("api_prepare", window._generation, lambda: None, window.store.current, window._coach_generation)
    req = window.engine.coach_request(window.store.current, window.store.current, [], "Check presets and snapshots cleanly.")
    window.review_api_request(req, job)
    spin_until(application, lambda: "snapshots" in captured and window._network_active is None)

    assert isinstance(captured["user_presets"], tuple)
    assert isinstance(captured["snapshots"], tuple)
    assert any(p.name == "Soft Film Test" for p in captured["user_presets"])
    assert [s.id for s in captured["snapshots"]] == [snap.id]
    assert window.store.snapshots == [snap]


def test_mainwindow_histogram_channel_readout_and_zero_worker_rgb_clipping_toggle(window, application, monkeypatch):
    from photocoach.gradients import LinearGradient
    from photocoach.histogram import histogram_from_pixels

    state = window.store.activate(Path("sunset-channel-clip.ARW"), "sunset-clip-id")
    window._close_approved = True
    window.store.mark_preview(state)
    window._set_controls(True)
    window.resize(1280, 800)
    window.show()
    application.processEvents()

    # Synthetic warm sunset + neon pixel buffer with single-channel R clipping and pure black floor
    px = np.full((100, 100, 3), 120, dtype=np.uint8)
    px[:10, :] = (255, 160, 70)   # 10% R-only clipped
    px[90:91, :1] = (0, 255, 0)   # 0.01% G-only (<0.1% formatting!)
    px[95:, :20] = (0, 0, 0)      # 1% all-0 black floor
    window.preview.configure_photo((100, 100))
    window.preview.display(px)
    hist = histogram_from_pixels(px)
    window.histogram.display(hist)
    application.processEvents()

    assert "RGB 255" in window.histogram.limits.text()
    assert "R 10.0%" in window.histogram.limits.text()
    assert "G <0.1%" in window.histogram.limits.text()
    assert "B 0.0%" in window.histogram.limits.text()
    assert "Channels at 255:" in window.histogram.toolTip()
    assert "Near ceiling (>=250):" in window.histogram.toolTip()
    assert "All channels at 255 (neutral ceiling):" in window.histogram.toolTip()

    # Zero worker renders, zero StateStore mutations, zero AI calls when toggling RGB tint
    worker_calls: list[str] = []
    monkeypatch.setattr(window, "_queue", lambda job: worker_calls.append(f"queue:{job.kind}"))
    monkeypatch.setattr(window.engine, "render", lambda *a, **k: worker_calls.append("render"))
    monkeypatch.setattr(window.engine, "detail", lambda *a, **k: worker_calls.append("detail"))
    monkeypatch.setattr(window.engine, "adjusting", lambda *a, **k: worker_calls.append("adjusting"))
    events_before = list(window.store.events)
    rev_before = window.store.current.revision

    en_hist_h = window.histogram.height()
    window.histogram.channel_clip_button.click()
    application.processEvents()
    assert window.histogram.channel_clip_button.isChecked() is True
    assert window.preview.channel_clipping_mode == "rgb"
    assert "RGB clip" in window.view_notice.text()
    assert worker_calls == []
    assert window.store.events == events_before
    assert window.store.current.revision == rev_before
    assert window.api_budget.attempts == window.coach.calls == 0

    # Bilingual EN <-> ZH switch keeps histogram height strictly identical and localizes readout/notice/tooltip
    window.set_language("zh")
    application.processEvents()
    assert window.histogram.height() == en_hist_h
    assert "通道255" in window.histogram.limits.text()
    assert "G <0.1%" in window.histogram.limits.text()
    assert "分通道" == window.histogram.channel_clip_button.text()
    assert "分通道溢出" in window.view_notice.text()
    assert "通道 255 溢出：" in window.histogram.toolTip()

    window.set_language("en")
    application.processEvents()
    assert window.histogram.height() == en_hist_h
    assert "RGB clip" in window.view_notice.text()
    assert worker_calls == []

    # Mutual exclusion with local_gradients.show_mask and window.clipping
    window.store.set_parameter(
        "local_gradients",
        (LinearGradient("g1", "Grad 1", (0.1, 0.1), (0.9, 0.9), exposure_ev=0.2),),
    )
    window._sync_controls()
    monkeypatch.setattr(window, "request_preview", lambda **k: None)
    window.local_gradients.show_mask.setChecked(True)
    application.processEvents()
    assert window.histogram.channel_clip_button.isChecked() is False
    assert window.preview.channel_clipping_mode == "off"

    window.histogram.channel_clip_button.click()
    application.processEvents()
    assert window.local_gradients.show_mask.isChecked() is False
    assert window.preview.channel_clipping_mode == "rgb"

    window.clipping.setChecked(True)
    application.processEvents()
    assert window.histogram.channel_clip_button.isChecked() is False
    assert window.preview.channel_clipping_mode == "off"
    assert window.clipping.isChecked() is True

    worker_calls.clear()
    window.histogram.channel_clip_button.click()
    application.processEvents()
    assert window.clipping.isChecked() is False
    assert window.preview.channel_clipping_mode == "rgb"
    assert worker_calls == []

    window.histogram.channel_clip_button.click()
    application.processEvents()
    assert window.preview.channel_clipping_mode == "off"
    assert window.view_notice.text() == ""
    assert worker_calls == []


def test_channel_clipping_in_flight_detail_race_open_raw_baseline_and_export_freeze(window, application, monkeypatch):
    from photocoach.imaging import DecodedPhoto, RawOptions

    state = window.store.activate(Path("race-open-export.ARW"), "race-id")
    window._close_approved = True
    window.store.mark_preview(state)
    window._set_controls(True)
    window.preview.configure_photo((800, 600))
    window.preview.display(np.full((400, 533, 3), (255, 160, 70), dtype=np.uint8))

    # 1. Toggling RGB tint ON while a worker-clipping detail render is mid-flight re-queues detail cleanly
    detail_entered = threading.Event()
    detail_release = threading.Event()
    detail_calls = 0

    def gated_detail(st, req):
        nonlocal detail_calls
        detail_calls += 1
        if detail_calls == 1:
            detail_entered.set()
            assert detail_release.wait(4.0)
        return (
            np.full((req.rect[3] - req.rect[1], req.rect[2] - req.rect[0], 3), (255, 160, 70), dtype=np.uint8),
            0.001,
            {"visible_size": [800, 600], "photo_id": st.photo_id},
        )

    monkeypatch.setattr(window.engine, "detail", gated_detail)
    window.clipping.setChecked(True)
    application.processEvents()
    window.preview.actual_size()
    window._detail_timer.stop()
    window.request_detail()
    spin_until(application, detail_entered.is_set)

    try:
        window.histogram.channel_clip_button.click()
        application.processEvents()
        assert window.clipping.isChecked() is False
        assert window.preview.channel_clipping_mode == "rgb"
    finally:
        detail_release.set()

    spin_until(application, lambda: window._active is None and window._pending is None and window._pending_detail is None)
    assert detail_calls >= 2
    assert window.preview.quality == "Full detail"
    assert window.detail_busy.isHidden()

    # 2. Export _freeze_output -> _set_controls(True) preserves RGB tint checked state
    window._freeze_output("Exporting test…")
    assert not window.histogram.channel_clip_button.isEnabled()
    assert window.histogram.channel_clip_button.isChecked() is True
    window._exporting = False
    window._set_controls(True)
    assert window.histogram.channel_clip_button.isEnabled()
    assert window.histogram.channel_clip_button.isChecked() is True
    assert window.preview.channel_clipping_mode == "rgb"

    # 3. open_raw load restores localized view_notice when RGB tint stays checked
    monkeypatch.setattr(window, "_allow_discard", lambda *a, **k: True)
    new_px = np.full((80, 120, 3), (255, 140, 40), dtype=np.uint8)
    new_lin = np.full((80, 120, 3), 0.25, dtype=np.float32)
    new_lin.setflags(write=False)
    monkeypatch.setattr(
        window.engine,
        "load",
        lambda path: (
            DecodedPhoto(
                new_lin,
                {"photo_id": "next-id", "sha256": "next-id", "visible_size": [120, 80]},
                RawOptions(),
                False,
                path,
            ),
            new_px,
        ),
    )
    window.open_raw(Path("next-sunset.ARW"))
    spin_until(application, lambda: window._active is None and window.store.current.photo_id == "next-id")
    assert window.histogram.channel_clip_button.isChecked() is True
    assert window.preview.channel_clipping_mode == "rgb"
    assert "RGB clip" in window.view_notice.text()


def test_curve_bilingual_readout_tooltips_and_corner_dodge(application):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtTest import QTest
    from photocoach.curve import CurveEditor

    curve = CurveEditor()
    curve.resize(300, 180)
    curve.set_points(((0.0, 0.96), (0.5, 0.5), (1.0, 1.0)))
    curve.show()
    curve.raise_()
    curve.activateWindow()
    application.processEvents()
    try:
        geom = curve.geometry()
        assert curve.accessibleName() == "Shared RGB tone curve"
        assert "Insert / +" in curve.toolTip()
        assert "2 points" not in curve.accessibleDescription() and "3 points" in curve.accessibleDescription()

        # Selecting top-left point (0.0, 0.96) dodges readout pill to bottom-right so it doesn't cover point
        curve.select_point(0)
        application.processEvents()
        assert curve.readout.isVisible()
        assert curve.readout.text() == "Point · Input 0.000 / Output 0.960"
        assert curve.readout.width() <= curve.width() - 12
        assert curve.readout.y() > curve.height() // 2
        assert curve.geometry() == geom

        # Bilingual ZH toggle localizes readout, tooltip, and accessible description with zero geometry shift
        curve.set_language("zh")
        application.processEvents()
        assert curve.geometry() == geom
        assert curve.readout.text() == "控制点 · 输入 0.000 / 输出 0.960"
        assert curve.accessibleName() == "RGB 共享色调曲线"
        assert "Insert / +" in curve.toolTip()
        assert "输入 0.000" in curve.accessibleDescription()

        # Hover over empty canvas shows ZH Cursor readout, Leave hides it
        QTest.mouseMove(curve, curve._screen((0.5, 0.25)).toPoint())
        application.processEvents()
        assert curve.readout.text() == "光标 · 输入 0.500 / 输出 0.250"
        QApplication.sendEvent(curve, QEvent(QEvent.Type.Leave))
        application.processEvents()
        assert curve.readout.isHidden()

        curve.set_language("en")
        application.processEvents()
        assert curve.geometry() == geom
        assert curve.accessibleName() == "Shared RGB tone curve"
    finally:
        curve.close()
        curve.deleteLater()
        application.processEvents()


def test_curve_keyboard_select_add_nudge_clamp_undo_and_escape(window, application, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from photocoach.curve import CURVE_FINE_STEP, CURVE_NUDGE_STEP, MAX_CURVE_POINTS
    from photocoach.project import snapshot_project, validate_project
    from photocoach.state import IDENTITY_CURVE, validate_curve

    monkeypatch.setattr(window.engine, "render", render_result)
    state = window.store.activate(Path("tests/fixtures/synthetic-curve.ARW"), "a" * 64)
    window.store.mark_preview(state)
    window._set_controls(True)
    window._close_approved = True
    window.curve_section.set_expanded(True)
    window.resize(1280, 800)
    window.show()
    application.processEvents()

    curve = window.curve
    window.edit_scroll.ensureWidgetVisible(curve)
    curve.setFocus()
    application.processEvents()

    # 1. Passive selection with ], [, Ctrl+Left/Right, Home, End produces zero Undo steps
    assert curve.selected == -1
    QTest.keyClick(curve, Qt.Key.Key_BracketRight)
    assert curve.selected == 0
    QTest.keyClick(curve, Qt.Key.Key_BracketRight)
    assert curve.selected == 1
    QTest.keyClick(curve, Qt.Key.Key_BracketLeft)
    assert curve.selected == 0
    QTest.keyClick(curve, Qt.Key.Key_End)
    assert curve.selected == 1
    QTest.keyClick(curve, Qt.Key.Key_Home)
    assert curve.selected == 0
    QTest.keyClick(curve, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
    assert curve.selected == 1
    QTest.keyClick(curve, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
    assert curve.selected == 0
    assert len(window.store.undo_stack) == 0
    assert window.store.current.rgb_curve == IDENTITY_CURVE

    # 2. Insert adds a midpoint control point in 1 Undo step; Undo shrinks curve and clears stale selection
    QTest.keyClick(curve, Qt.Key.Key_Insert)
    application.processEvents()
    assert len(window.store.current.rgb_curve) == 3
    assert window.store.current.rgb_curve[1] == pytest.approx((0.5, 0.5))
    assert curve.selected == 1
    assert len(window.store.undo_stack) == 1
    window.undo()
    assert curve.selected == -1
    window.redo()
    curve.select_point(1)

    # 3. Consecutive Arrow + Shift+Arrow nudges group into a single Undo transaction
    QTest.keyClick(curve, Qt.Key.Key_Up)
    QTest.mouseRelease(curve, Qt.MouseButton.RightButton)
    assert curve._keyboard_gesture is True
    QTest.keyClick(curve, Qt.Key.Key_Up)
    QTest.keyClick(curve, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    application.processEvents()
    expected_y = round(0.5 + 2 * CURVE_NUDGE_STEP, 12)
    expected_x = round(0.5 + CURVE_FINE_STEP, 12)
    assert window.store.current.rgb_curve[1] == pytest.approx((expected_x, expected_y))
    assert len(window.store.undo_stack) == 1  # grouped until commit
    spin_until(application, lambda: not curve._keyboard_gesture and not window.store.gesture_active, timeout=2.0)
    assert len(window.store.undo_stack) == 2

    # Undo restores the exact pre-nudge 3-point curve
    window.undo()
    assert window.store.current.rgb_curve == ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0))
    window.redo()
    assert window.store.current.rgb_curve[1] == pytest.approx((expected_x, expected_y))

    # 4. FocusOut commits pending keyboard nudge; point switching also commits prior point cleanly
    curve.setFocus()
    curve.select_point(1)
    QTest.keyClick(curve, Qt.Key.Key_Down)
    assert curve._keyboard_gesture is True
    window.open_button.setFocus()
    application.processEvents()
    assert curve._keyboard_gesture is False
    assert len(window.store.undo_stack) == 3

    # 5. Endpoint X lock & boundary no-op produce zero extra Undo entries
    curve.setFocus()
    QTest.keyClick(curve, Qt.Key.Key_Home)
    assert curve.selected == 0
    undo_before = len(window.store.undo_stack)
    QTest.keyClick(curve, Qt.Key.Key_Left)
    QTest.keyClick(curve, Qt.Key.Key_Down)  # y already 0.0 -> strict boundary no-op
    application.processEvents()
    assert window.store.current.rgb_curve[0] == (0.0, 0.0)
    assert len(window.store.undo_stack) == undo_before
    assert curve._keyboard_gesture is False

    # Endpoint Y nudge moves black endpoint vertically while keeping X == 0.0
    QTest.keyClick(curve, Qt.Key.Key_Up)
    application.processEvents()
    assert window.store.current.rgb_curve[0] == pytest.approx((0.0, CURVE_NUDGE_STEP))
    # Switching selected point commits the endpoint nudge before switching
    QTest.keyClick(curve, Qt.Key.Key_BracketRight)
    assert curve.selected == 1
    assert len(window.store.undo_stack) == undo_before + 1

    # 6. Inner X monotonicity clamping passes validate_curve and validate_project
    window.change_parameter("rgb_curve", ((0.0, 0.0), (0.48, 0.5), (0.50, 0.6), (1.0, 1.0)), sync=True)
    curve.setFocus()
    curve.select_point(1)
    for _ in range(5):
        QTest.keyClick(curve, Qt.Key.Key_Right)
    curve.finish()
    validate_curve(window.store.current.rgb_curve)
    assert window.store.current.rgb_curve[1][0] < window.store.current.rgb_curve[2][0]
    validate_project(snapshot_project(window.store))

    # 7. Two-stage Esc: 1st cancels active keyboard nudge (0 Undo entries), 2nd clears selection & readout
    undo_pre_esc = len(window.store.undo_stack)
    curve_pre_esc = window.store.current.rgb_curve
    QTest.keyClick(curve, Qt.Key.Key_Up)
    assert curve._keyboard_gesture is True
    assert window.store.current.rgb_curve != curve_pre_esc
    QTest.keyClick(curve, Qt.Key.Key_Escape)
    application.processEvents()
    assert curve._keyboard_gesture is False
    assert window.store.current.rgb_curve == curve_pre_esc
    assert len(window.store.undo_stack) == undo_pre_esc
    assert curve.selected == 1
    QTest.keyClick(curve, Qt.Key.Key_Escape)
    application.processEvents()
    assert curve.selected == -1
    assert curve.readout.isHidden()

    # 8. Reset curve commits cleanly even mid-nudge; max 16 points cap enforced
    curve.select_point(1)
    QTest.keyClick(curve, Qt.Key.Key_Up)
    assert curve._keyboard_gesture is True
    window.reset_curve_button.click()
    application.processEvents()
    assert curve._keyboard_gesture is False
    assert window.store.current.rgb_curve == IDENTITY_CURVE
    for _ in range(20):
        QTest.keyClick(curve, Qt.Key.Key_Plus)
    assert len(window.store.current.rgb_curve) == MAX_CURVE_POINTS

    # 9. Disabling cleanly stops timer, ignores select/remove, and clears readout; reset_edits clears selection
    curve.select_point(1)
    QTest.keyClick(curve, Qt.Key.Key_Up)
    assert curve._keyboard_commit_timer.isActive()
    curve.setEnabled(False)
    application.processEvents()
    assert not curve._keyboard_commit_timer.isActive()
    assert curve.readout.isHidden()
    assert curve.select_point(0) == -1
    before_disabled_pts = curve.points
    curve.remove_selected()
    assert curve.points == before_disabled_pts and curve.readout.isHidden()
    curve.setEnabled(True)
    curve.select_point(1)
    window.reset_edits()
    assert curve.selected == -1 and curve.readout.isHidden()





def test_round35_mainwindow_refine_candidate_end_to_end_and_send_review(window, application, monkeypatch):
    from photocoach.api_coach import ApiConfig, request_context
    from photocoach.budget import SessionBudget
    from photocoach.coach import CoachFeedback, build_request
    from photocoach.coach_actions import resolve_actions
    from photocoach.coach_agent import AgentPlan, AgentReport, TrialCandidate, TrialScore
    from photocoach.coach_ui import SendReviewDialog
    from photocoach.i18n import set_global_language
    from photocoach.state import EditValues

    try:
        px = np.full((60, 80, 3), 110, dtype=np.uint8)
        monkeypatch.setattr(window.engine, "render", render_result)
        monkeypatch.setattr(
            window.engine,
            "coach_request",
            lambda st, before, events, question, *, follow_up=None, roi=None, candidate_refinement=None: build_request(
                st, before, events, px, px, question=question, source_size=(80, 60),
                follow_up=follow_up, roi=roi, candidate_refinement=candidate_refinement,
            ),
        )
        monkeypatch.setattr(window.engine, "check_coach_trial", lambda st, req, fb, *, cancel=None: fb)
        state = window.store.activate(Path("tests/fixtures/synthetic-r35.ARW"), "b" * 64)
        window.store.mark_preview(state)
        window._set_controls(True)
        window._close_approved = True
        window.resize(1280, 800)
        window.show()
        application.processEvents()

        vals = state.values
        rev_before = state.revision
        undo_before = len(window.store.undo_stack)
        api_attempts_before = window.api_budget.attempts

        a1 = resolve_actions([
            {"operation": "set", "parameter": "exposure_ev", "value": 0.30},
            {"operation": "set", "parameter": "highlights", "value": -0.20},
            {"operation": "set", "parameter": "vibrance", "value": 0.22},
        ], vals, (80, 60))[0]
        a2 = resolve_actions([
            {"operation": "set", "parameter": "contrast", "value": 0.15},
            {
                "operation": "create_mask", "kind": "radial", "name": "Subject Key",
                "start": [0.25, 0.25], "end": [0.75, 0.75],
                "exposure_ev": 0.35, "highlights": 0.0, "shadows": 0.0, "warmth": 0.0,
                "inverted": False, "angle": 0.0, "feather": 0.72,
                "luma_min": 0.0, "luma_max": 0.70, "luma_feather": 0.10, "edge_aware": True,
            },
        ], vals, (80, 60))[0]
        plan = AgentPlan("recommend", "Refine candidate tone.", (), (), "")
        s1 = TrialScore(88.0, 82.0, 0.0, 0.0, 6.0, 1, 1, 0, 0, False, "valid")
        s2 = TrialScore(91.5, 84.0, 0.0, 0.0, 7.5, 1, 1, 0, 0, False, "best")
        r1 = AgentReport("review", True, current_preview=px, trial_preview=px, score=s1)
        r2 = AgentReport("review", True, current_preview=px, trial_preview=px, score=s2)
        c1 = TrialCandidate(1, (a1,), plan, r1, {}, s1, a1.label, True)
        c2 = TrialCandidate(2, (a2,), plan, r2, {}, s2, a2.label, True)
        fb = CoachFeedback(
            state.photo_id, state.session_id, state.revision,
            "Proposed candidate.", "Reason.", "Next.", "Watch.", ("Observed.",),
            answer="Two candidates ready.", question="Balance tones.",
            actions=(a2,), agent_plan=plan, agent_report=r2, trial_candidates=(c1, c2),
        )
        window.question.setText("Balance tones.")
        window.coach_text.set_edit_values(vals)
        window.coach_text.show_feedback(fb)
        window.coach_response.open_trial()
        application.processEvents()

        # Select Trial #1 and click Refine -> More nuanced highlights
        window.coach_response.select_trial_candidate(1)
        q = window.coach_response.request_candidate_refine("protect_highlights")
        application.processEvents()

        # Zero silent API calls, zero StateStore mutations, question prefilled, pending refinement stored
        assert q and window.question.text() == q
        assert not window.coach_response.trial.isVisible()
        assert not window.coach_collapse.isChecked()
        assert window.api_budget.attempts == api_attempts_before == 0
        assert window.store.current.revision == rev_before
        assert len(window.store.undo_stack) == undo_before
        assert window._pending_candidate_refinement is not None
        assert window._pending_candidate_refinement[2]["steer_id"] == "protect_highlights"
        assert window._pending_candidate_refinement[2]["trial_index"] == 1

        # SendReviewDialog displays localized candidate_refinement_note in EN & ZH
        ref_ctx = window._pending_candidate_refinement[2]
        req = window.engine.coach_request(
            window.store.current, window.store.before_last_edit(), window.store.project_events(),
            window.question.text(), candidate_refinement=ref_ctx,
        )
        assert req.candidate_refinement is not None and req.candidate_refinement["steer_id"] == "protect_highlights"
        assert request_context(req)["candidate_refinement"]["trial_index"] == 1

        cfg = ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini")
        dlg_en = SendReviewDialog(window, req, cfg, window.api_budget)
        try:
            assert not dlg_en.candidate_refinement_note.isHidden()
            assert "More nuanced highlights" in dlg_en.candidate_refinement_note.text()
            assert "uncommitted" in dlg_en.candidate_refinement_note.text().lower()
        finally:
            dlg_en.close()
            dlg_en.deleteLater()

        set_global_language("zh")
        dlg_zh = SendReviewDialog(window, req, cfg, window.api_budget)
        try:
            assert not dlg_zh.candidate_refinement_note.isHidden()
            assert "高光层次更细腻" in dlg_zh.candidate_refinement_note.text()
        finally:
            dlg_zh.close()
            dlg_zh.deleteLater()
            set_global_language("en")

        # Submitting via local mock analyze attaches candidate_refinement and never mutates edits
        window.coach_mode.setCurrentIndex(0)
        window.analyze()
        spin_until(application, lambda: window.coach.last_request is not None and not window._coach_busy())
        assert window.coach.last_request.candidate_refinement is not None
        assert window.coach.last_request.candidate_refinement["steer_id"] == "protect_highlights"
        assert window.store.current.revision == rev_before
        assert window._pending_candidate_refinement is None

        # Clearing question clears pending candidate refinement cleanly
        window.question.setText("Balance tones.")
        window.coach_text.show_feedback(fb)
        window.coach_response.open_trial()
        window.coach_response.request_candidate_refine("tighter_mask")
        assert window._pending_candidate_refinement is not None
        window.question.setText("")
        application.processEvents()
        assert window._pending_candidate_refinement is None
        assert window.coach_response.pending_refine_steer is None

        # Editing the live photo clears pending refinement, disables trial_refine_button, and blocks stale refine
        window.question.setText("Balance tones.")
        window.coach_text.show_feedback(fb)
        window.coach_response.open_trial()
        window.coach_response.request_candidate_refine("tighter_mask")
        assert window._pending_candidate_refinement is not None
        window.change_parameter("exposure_ev", 0.15, sync=True)
        application.processEvents()
        assert window._pending_candidate_refinement is None
        assert window.coach_response.pending_refine_steer is None
        assert not window.coach_response.trial_refine_button.isEnabled()
        assert window.coach_response.request_candidate_refine("protect_highlights") == ""
    finally:
        set_global_language("en")
        window.coach_response.trial.hide()
        application.processEvents()


def test_round36_mainwindow_forwards_trajectory_digest_and_opt_in_style_profile(window, application, monkeypatch):
    from photocoach import app as desktop
    from photocoach.agent_runtime import AgentRuntime as RealAgentRuntime
    from photocoach.api_coach import ApiCoach, ApiConfig, FEEDBACK_FIELDS
    from photocoach.coach import build_request
    from photocoach.coach_ui import ApiSettings
    from photocoach.state import EditValues

    captured_kwargs: list[dict] = []

    class CapturingAgentRuntime(RealAgentRuntime):
        def __init__(self, adapter, registry=None, **kwargs):
            captured_kwargs.append({
                "trajectory_digest": kwargs.get("trajectory_digest"),
                "style_profile": kwargs.get("style_profile"),
            })
            super().__init__(adapter, registry, **kwargs)

    class AcceptReview:
        include_before = type("C", (), {"isChecked": lambda self: False})()
        skip_session = type("C", (), {"isChecked": lambda self: False})()
        def __init__(self, *args):
            pass
        def exec(self):
            from PySide6.QtWidgets import QDialog
            return QDialog.DialogCode.Accepted
        def selected_max_turns(self):
            return 3
        def selected_turn_policy(self):
            return "custom"
        def selected_max_trials(self):
            return 2
        def deleteLater(self):
            pass

    px = np.full((64, 96, 3), 100, dtype=np.uint8)
    state = window.store.activate(Path("tests/fixtures/synthetic-r36.ARW"), "c" * 64)
    window.store.mark_preview(state)
    window._set_controls(True)
    window.store.set_exposure(0.60)
    window.store.set_exposure(1.10)
    window.store.set_exposure(1.45)
    window.style_memory.clear()
    window.style_memory.set_enabled(True)
    for ev_v in (0.20, 0.25, 0.22):
        window.style_memory.record_applied_edit(EditValues(), EditValues(exposure_ev=ev_v, contrast=0.08))
    window.api_settings = ApiSettings(
        ApiConfig("https://generativelanguage.googleapis.com/v1beta/models", "gemini-3.8-flash", "gemini"),
        {"call_limit": 8},
        "dummy-key",
    )
    window.coach_mode.setCurrentIndex(1)
    window.question.setText("Should I push exposure higher?")

    def transport(cfg, key, payload_bytes, cancel):
        doc = {f: "Stabilized trajectory." for f in FEEDBACK_FIELDS}
        doc["actions"] = []
        doc["workflow"] = {
            "version": 1, "decision": "stop", "objective": "Avoid over-cooking exposure.",
            "findings": [{"region": "whole", "observation": "Bright frame.", "interpretation": "Keep current lift.", "category": "technical", "confidence": "medium"}],
            "checks": [{"region": "whole", "metric": "visual", "direction": "visual", "expectation": "Stop cleanly."}],
            "uncertainty": "Reduced preview.",
        }
        return 200, json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(doc)}]}}]}).encode()

    monkeypatch.setattr(desktop, "AgentRuntime", CapturingAgentRuntime)
    monkeypatch.setattr(desktop, "SendReviewDialog", AcceptReview)
    monkeypatch.setattr(desktop, "ApiCoach", lambda cfg, key: ApiCoach(cfg, key, transport=transport))

    req = build_request(window.store.current, window.store.before_last_edit(), window.store.project_events(), px, px,
                        question=window.question.text(), source_size=(96, 64))
    job = desktop.Job("api_prepare", window._generation, lambda: None, window.store.current, window._coach_generation)
    window.review_api_request(req, job)
    spin_until(application, lambda: len(captured_kwargs) == 1 and not window._coach_busy())

    assert captured_kwargs[0]["trajectory_digest"] is not None
    assert "exposure_ev" in captured_kwargs[0]["trajectory_digest"]["overcooking_risks"]
    assert captured_kwargs[0]["style_profile"] is not None
    assert captured_kwargs[0]["style_profile"]["sample_count"] == 3

    # Opt-out disables forwarding style_profile
    window.style_memory.set_enabled(False)
    job2 = desktop.Job("api_prepare", window._generation, lambda: None, window.store.current, window._coach_generation)
    window.review_api_request(req, job2)
    spin_until(application, lambda: len(captured_kwargs) == 2 and not window._coach_busy())
    assert captured_kwargs[1]["style_profile"] is None
