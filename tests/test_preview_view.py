"""Pixel geometry, full-detail rendering and asynchronous view integration."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import threading
import time
from dataclasses import replace
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QPoint, Qt, QEvent
from PySide6.QtGui import QImage, QWheelEvent, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photocoach import app as desktop
from photocoach.preview import DetailRequest, render_region, oriented_size
from photocoach.preview_view import ImageView
from photocoach.adjustments import render_edit
from photocoach.imaging import quantize_srgb
from photocoach.state import EditValues


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def spin(app, predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while not predicate():
        app.processEvents()
        if time.monotonic() > deadline:
            raise AssertionError("Background detail did not finish")
        time.sleep(.002)
    app.processEvents()


@pytest.fixture
def canvas(application):
    view = ImageView()
    view.resize(501, 301)
    view.configure_photo((4000, 3000))
    view.display(np.zeros((300, 400, 3), np.uint8))
    yield view
    view.close()


@pytest.mark.parametrize("dpr", [1, 1.5, 2])
def test_true_100_percent_has_one_source_pixel_per_physical_pixel(canvas, monkeypatch, dpr):
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: dpr)
    canvas.actual_size()
    a = canvas.source_at(QPointF(101, 100))
    b = canvas.source_at(QPointF(101 + 1 / dpr, 100))
    assert b[0] - a[0] == pytest.approx(1)
    origin = canvas.width() * dpr / 2 - canvas.center[0]
    assert origin == pytest.approx(round(origin))
    left, top, right, bottom = canvas.detail_request().rect
    assert right - left >= canvas.width() * dpr
    assert bottom - top >= canvas.height() * dpr


@pytest.mark.parametrize("dpr", [1, 1.5, 2])
def test_actual_qt_paint_pixels_match_native_checkerboard(canvas, monkeypatch, dpr):
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: dpr)
    canvas.actual_size()
    request = canvas.detail_request()
    l, t, r, b = request.rect
    yy, xx = np.mgrid[t:b, l:r]
    rgb = np.stack([xx % 256, yy % 256, (xx + yy) % 2 * 255], axis=2).astype(np.uint8)
    canvas.display_detail(rgb, request)
    target = QImage(round(canvas.width() * dpr), round(canvas.height() * dpr), QImage.Format.Format_RGB888)
    target.setDevicePixelRatio(dpr)
    canvas.render(target)
    pixels = np.frombuffer(target.constBits(), dtype=np.uint8).reshape(target.height(), target.bytesPerLine())
    pixels = pixels[:, :target.width() * 3].reshape(target.height(), target.width(), 3)
    origin_x = round(canvas.width() * dpr / 2 - canvas.center[0])
    origin_y = round(canvas.height() * dpr / 2 - canvas.center[1])
    np.testing.assert_array_equal(pixels[10:60, 10:60], rgb[10-origin_y-t:60-origin_y-t, 10-origin_x-l:60-origin_x-l])


@pytest.mark.parametrize('dpr',[1,1.5,2])
@pytest.mark.parametrize('zoom',[1.,2.])
def test_temporary_raster_is_smoothed_even_while_refining(canvas,monkeypatch,dpr,zoom):
    monkeypatch.setattr(canvas,'devicePixelRatioF',lambda:dpr)
    canvas.actual_size();canvas.zoom_at(zoom,QPointF(canvas.width()/2,canvas.height()/2))
    request=canvas.detail_request()
    coarse=np.zeros((2,2,3),np.uint8);coarse[:,1]=255
    canvas.display_adjusting(coarse,request)
    key=canvas._detail.cacheKey();canvas.invalidate_edit()
    assert canvas.quality=='Refining' and canvas._detail.cacheKey()==key
    target=QImage(round(canvas.width()*dpr),round(canvas.height()*dpr),QImage.Format.Format_RGB888)
    target.setDevicePixelRatio(dpr);canvas.render(target)
    pixels=np.frombuffer(target.constBits(),np.uint8).reshape(target.height(),target.bytesPerLine())
    rgb=pixels[:,:target.width()*3].reshape(target.height(),target.width(),3)
    assert len(np.unique(rgb[target.height()//2,:,0]))>16


def test_cursor_zoom_anchor_pan_and_fit(canvas):
    canvas.actual_size()
    point = QPointF(121, 112)
    anchor = canvas.source_at(point)
    canvas.zoom_at(1.25, point)
    np.testing.assert_allclose(canvas.source_at(point), anchor)
    center = canvas.center
    canvas.pan(20, -30)
    np.testing.assert_allclose(canvas.center, [center[0] - 16, center[1] + 24])
    canvas.fit()
    assert canvas.center == (2000, 1500)
    assert canvas.fit_mode


def test_events_only_ctrl_wheel_zooms_and_space_drag_pans(canvas, application):
    canvas.show()
    canvas.actual_size()
    application.processEvents()
    def wheel(mods):
        return QWheelEvent(QPointF(100, 100), QPointF(100, 100), QPoint(), QPoint(0, 120),
                           Qt.MouseButton.NoButton, mods, Qt.ScrollPhase.NoScrollPhase, False)
    application.sendEvent(canvas, wheel(Qt.KeyboardModifier.NoModifier))
    assert canvas.zoom == 1
    application.sendEvent(canvas, wheel(Qt.KeyboardModifier.ControlModifier))
    assert canvas.zoom == 1.25
    center = canvas.center
    QTest.keyPress(canvas, Qt.Key.Key_Space)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(100, 100))
    QTest.mouseMove(canvas, QPoint(140, 110))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(140, 110))
    QTest.keyRelease(canvas, Qt.Key.Key_Space)
    assert canvas.center != center
    assert canvas._drag is None and not canvas._space
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(200, 150))
    assert canvas.fit_mode
    target = canvas.source_at(QPointF(250, 150))
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(250, 150))
    assert canvas.zoom == 1 and not canvas.fit_mode
    np.testing.assert_allclose(canvas.center, target, atol=1)


def test_resize_edit_display_and_failed_open_keep_view(canvas, application):
    canvas.show()
    canvas.actual_size()
    canvas.pan(100, 20)
    old = canvas.center
    canvas.resize(601, 401)
    application.processEvents()
    np.testing.assert_allclose(canvas.center, old, atol=1)
    canvas.invalidate_edit()
    canvas.clear_photo()
    canvas.display(np.ones((300, 400, 3), np.uint8))
    assert canvas.zoom == 1 and not canvas.fit_mode
    np.testing.assert_allclose(canvas.center, old, atol=1)
    canvas.configure_photo((3000, 4000))
    assert canvas.fit_mode and canvas.center == (1500, 2000)


@pytest.mark.parametrize("flip,expected", [(0,(7028,4688)), (6,(4688,7028)), (5,(4688,7028))])
def test_oriented_full_geometry(flip, expected):
    assert oriented_size({"visible_size": [7028,4688], "orientation_flip": flip}) == expected


@pytest.mark.parametrize("rect", [(0,0,53,47), (17,11,53,47), (0,0,1,1)])
def test_roi_exactly_matches_full_export_pixels(rect):
    linear = np.random.default_rng(7).random((47,53,3), dtype=np.float32)
    original = linear.copy()
    linear.setflags(write=False)
    values = EditValues(exposure_ev=.7, contrast=.21, saturation=.85,
                        rgb_curve=((0.,0.), (.3,.2), (.7,.82), (1.,1.)))
    roi = render_region(linear, values, DetailRequest(1,(53,47),rect))
    left, top, right, bottom = rect
    np.testing.assert_array_equal(roi, quantize_srgb(render_edit(linear, values))[top:bottom,left:right])
    np.testing.assert_array_equal(linear, original)
    assert not np.shares_memory(roi, linear)


def test_reduced_detail_averages_after_tone_curve():
    linear = np.zeros((128,128,3), np.float32)
    linear[:,1::2] = .8
    pixels = render_region(linear, EditValues(), DetailRequest(1,(128,128),(0,0,128,128),2))
    reference = quantize_srgb(render_edit(linear, EditValues()).reshape(64,2,64,2,3).mean(axis=(1,3)))
    np.testing.assert_array_equal(pixels, reference)


@pytest.fixture
def window(application, monkeypatch):
    window = desktop.MainWindow()
    state = window.store.activate(Path("synthetic.ARW"), "photo-a")
    window.store.mark_preview(state)
    window.preview.configure_photo((4000,3000))
    window.preview.display(np.zeros((1200,1600,3), np.uint8))
    window._set_controls(True)
    metadata = {"visible_size":[4000,3000], "photo_id":"photo-a"}
    monkeypatch.setattr(window.engine, "render", lambda state:
                        (np.full((1200,1600,3), state.revision % 255, np.uint8), .01, metadata))
    monkeypatch.setattr(window.engine, "detail", lambda state, request:
                        (np.full((30,40,3), state.revision % 255, np.uint8), .01, metadata))
    monkeypatch.setattr(window.engine, "adjusting", lambda state, request:
                        (np.full((30,40,3), state.revision % 255, np.uint8), .01, {}))
    yield window
    window._stop_detail()
    window._render_timer.stop()
    spin(application, lambda: window._active is None)
    window._close_approved = True
    window.close()


def settled(window):
    return not (window._active or window._pending or window._pending_detail or
                window._protected_jobs or window._render_timer.isActive() or window._detail_timer.isActive()
                or window._settle_timer.isActive())


def test_ten_edits_undo_compare_keep_zoom_and_latest_detail(window, application):
    window.preview.actual_size()
    window.preview.pan(140, 90)
    center = window.preview.center
    for i in range(10):
        window.change_exposure(10 * (i+1))
    spin(application, lambda: settled(window))
    assert window.preview.quality == "Full detail"
    assert window.store.preview_revision == window.store.current.revision == 10
    assert window.preview.center == center and window.preview.zoom == 1
    window.undo()
    spin(application, lambda: settled(window))
    window.redo()
    spin(application, lambda: settled(window))
    window.change_compare(True)
    spin(application, lambda: settled(window))
    assert window.preview.center == center and window.preview.zoom == 1
    assert window.store.current.exposure_ev == 1


@pytest.mark.parametrize("change", ["view", "edit", "photo"])
def test_inflight_detail_never_overwrites_newer_binding(window, application, monkeypatch, change):
    started, release = threading.Event(), threading.Event()
    def slow(state, request):
        started.set()
        assert release.wait(5)
        return np.full((30,40,3), 255, np.uint8), .1, {"visible_size":[4000,3000]}
    monkeypatch.setattr(window.engine, "detail", slow)
    window.preview.actual_size()
    window._detail_timer.stop()
    window.request_detail()
    spin(application, started.is_set)
    try:
        if change == "view":
            window.preview.pan(30, 50)
        elif change == "edit":
            window.change_exposure(30)
        else:
            window._generation += 1
            window.store.activate(Path("second.ARW"), "photo-b")
            window.preview.configure_photo((3000,4000))
        window._stop_detail()
        window._render_timer.stop()
    finally:
        release.set()
    spin(application, lambda: not window._active)
    assert window.preview._detail.isNull()


def test_preview_requests_do_not_replace_protected_job(window, application, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []
    def active():
        started.set()
        assert release.wait(5)
    window._queue(desktop.Job("test", window._generation, active))
    spin(application, started.is_set)
    try:
        window._queue(desktop.Job("test-save", window._generation, lambda: calls.append("save")))
        for i in range(10):
            window.change_exposure(i)
            window.request_preview()
    finally:
        release.set()
    spin(application, lambda: settled(window))
    assert calls == ["save"]
    assert window.store.preview_revision == window.store.current.revision


def test_detail_failure_does_not_retry_until_user_action(window, application, monkeypatch):
    calls = []
    def fail(*args):
        calls.append(1)
        raise MemoryError("budget")
    monkeypatch.setattr(window.engine, "detail", fail)
    window.preview.actual_size()
    spin(application, lambda: settled(window))
    assert calls == [1] and window.preview.quality == "Detail unavailable"
    assert window.exposure_slider.isEnabled()
    assert window.retry_detail_button.isVisibleTo(window)
    assert window.store.current.exposure_ev == 0


def test_view_changes_are_not_edits_or_ai_requests(window, application):
    events = len(window.store.events)
    revision = window.store.current.revision
    for _ in range(10):
        window.preview.actual_size()
        window.preview.pan(3, 5)
    window._stop_detail()
    assert len(window.store.events) == events
    assert window.store.current.revision == revision
    assert window.api_budget.attempts == 0


def test_pan_during_warm_edit_still_finishes_current_state(window, application, monkeypatch):
    from photocoach.imaging import RawOptions
    window.engine.cache.full_identity = ("photo-a", RawOptions())
    window.preview.actual_size()
    spin(application, lambda: settled(window))
    started, release = threading.Event(), threading.Event()
    calls = []
    def render(state, request):
        calls.append(request.generation)
        if len(calls) == 1:
            started.set()
            assert release.wait(5)
        return np.ones((30,40,3), np.uint8), .01, {"visible_size":[4000,3000]}
    monkeypatch.setattr(window.engine, "detail", render)
    window.change_exposure(40)
    window._render_timer.stop()
    window.request_preview()
    spin(application, started.is_set)
    try:
        window.preview.pan(10, 20)
        window._detail_timer.stop()
        window.request_detail()
    finally:
        release.set()
    spin(application, lambda: settled(window))
    assert len(calls) == 2 and calls[-1] == window.preview.view_generation
    assert window.store.preview_revision == window.store.current.revision
    assert window.preview.quality == "Full detail"
    assert not window.preview.quick_current
    window.preview.fit()
    spin(application, lambda: settled(window))
    # Returning to Fit after native detail must keep formal processing quality.
    assert window.preview.quality == "Full detail"
    assert not window.preview.quick_current
    assert calls[-1] == window.preview.view_generation
    assert window.store.preview_revision == window.store.current.revision


def test_zoom_out_retains_pre_zoom_full_frame_layer_without_box(canvas, monkeypatch):
    from photocoach.composition import Composition
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: 1.0)
    canvas.resize(500, 300)
    canvas.set_composition(Composition(angle=2.0))
    assert canvas._quick.isNull()

    req_fit = canvas.detail_request()
    full_w, full_h = canvas.full_size
    assert req_fit.rect == (0, 0, full_w, full_h)
    fit_h = max(1, (full_h + req_fit.step - 1) // req_fit.step)
    fit_w = max(1, (full_w + req_fit.step - 1) // req_fit.step)
    canvas.display_detail(np.full((fit_h, fit_w, 3), (120, 140, 160), dtype=np.uint8), req_fit)

    canvas.actual_size()
    req_100 = canvas.detail_request()
    rw = req_100.rect[2] - req_100.rect[0]
    rh = req_100.rect[3] - req_100.rect[1]
    canvas.display_detail(np.full((rh, rw, 3), (120, 140, 160), dtype=np.uint8), req_100)

    # Zoom out before any new detail tile renders: surrounding pre-zoom Fit region stays visible.
    canvas.zoom_at(0.4, QPointF(canvas.width() / 2, canvas.height() / 2))
    outside_pt_x, outside_pt_y = 20, 20
    sx, sy = canvas.source_at(QPointF(outside_pt_x, outside_pt_y))
    assert 0 <= sx < full_w and 0 <= sy < full_h
    assert not (req_100.rect[0] <= sx < req_100.rect[2] and req_100.rect[1] <= sy < req_100.rect[3])

    target = QImage(canvas.width(), canvas.height(), QImage.Format.Format_RGB888)
    canvas.render(target)
    color = target.pixelColor(outside_pt_x, outside_pt_y)
    assert (color.red(), color.green(), color.blue()) == (120, 140, 160)


def test_edit_at_100pct_populates_full_frame_backdrop_for_zoom_out(window, application, monkeypatch):
    from photocoach.imaging import DecodedPhoto, RawOptions
    monkeypatch.setattr(window.preview, "devicePixelRatioF", lambda: 1.0)
    window.preview.resize(500, 300)
    linear = np.full((300, 400, 3), 0.25, dtype=np.float32)
    photo = DecodedPhoto(
        linear_rgb=linear,
        metadata={"sha256": "photo-a", "visible_size": [4000, 3000], "orientation_flip": 0},
        options=RawOptions(),
        half_size=True,
        source_path=Path("synthetic.ARW"),
    )
    window.engine.cache._entries[("synthetic", "photo-a")] = photo

    window.preview.actual_size()
    window.change_exposure(120)
    spin(application, lambda: settled(window))
    assert window.preview.quality == "Full detail"
    assert not window.preview.quick_current
    assert window.preview.has_current_full_frame()
    assert window.engine.cache.decode_count == 0

    roi_100 = window.preview._detail_rect
    # Zoom out before release and stop detail timer: surround must already reflect +1.20 EV, not dark _quick.
    window.preview.zoom_at(0.35, QPointF(250, 150))
    window._detail_timer.stop()
    px, py = 20, 20
    sx, sy = window.preview.source_at(QPointF(px, py))
    assert 0 <= sx < 4000 and 0 <= sy < 3000
    assert not (roi_100[0] <= sx < roi_100[2] and roi_100[1] <= sy < roi_100[3])

    target = QImage(window.preview.width(), window.preview.height(), QImage.Format.Format_RGB888)
    window.preview.render(target)
    color = target.pixelColor(px, py)
    assert color.red() > 100 and color.green() > 100 and color.blue() > 100


def test_zoom_in_and_out_does_not_cancel_inflight_backdrop(window, application, monkeypatch):
    from photocoach.imaging import DecodedPhoto, RawOptions
    photo = DecodedPhoto(
        linear_rgb=np.full((300, 400, 3), 0.2, dtype=np.float32),
        metadata={"sha256": "photo-a", "visible_size": [4000, 3000], "orientation_flip": 0},
        options=RawOptions(),
        half_size=True,
        source_path=Path("synthetic.ARW"),
    )
    window.engine.cache._entries[("synthetic", "photo-a")] = photo

    entered, release = threading.Event(), threading.Event()
    cancel_states = []

    def fake_backdrop(state):
        entered.set()
        assert release.wait(5)
        cancel_states.append(bool(window.engine.cancel and window.engine.cancel.is_set()))
        return np.full((300, 400, 3), 180, dtype=np.uint8), (4000, 3000)

    monkeypatch.setattr(window.engine, "backdrop", fake_backdrop)
    window.preview.actual_size()
    window.change_exposure(50)
    window._render_timer.stop()
    window.request_preview()
    spin(application, entered.is_set)
    try:
        window.preview.pan(40, 20)
        window.preview.zoom_at(0.5, QPointF(window.preview.width() / 2, window.preview.height() / 2))
        window._detail_timer.stop()
        assert window._active is not None and window._active[1].kind == "backdrop"
        assert not window._active[1].cancel.is_set()
    finally:
        release.set()
    spin(application, lambda: window._active is None)
    assert cancel_states == [False]
    assert window.preview.has_current_full_frame()


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("zoom_mode", ["fit", "100%", "200%"])
def test_split_wipe_exact_pixels_and_hold_before_across_dpr_and_zoom(canvas, monkeypatch, dpr, zoom_mode):
    monkeypatch.setattr(canvas, "devicePixelRatioF", lambda: dpr)
    if zoom_mode == "fit":
        canvas.fit()
        ref_quick = np.full((300, 400, 3), (30, 70, 160), dtype=np.uint8)
        edit_quick = np.full((300, 400, 3), (220, 150, 40), dtype=np.uint8)
        canvas.display(edit_quick)
        canvas.display_comparison(ref_quick)
    else:
        canvas.actual_size()
        if zoom_mode == "200%":
            canvas.zoom_at(2.0, QPointF(canvas.width() / 2, canvas.height() / 2))
        request = canvas.detail_request()
        l, t, r, b = request.rect
        yy, xx = np.mgrid[t:b, l:r]
        ref_rgb = np.stack([(xx * 3) % 120, (yy * 5) % 120, np.full_like(xx, 210)], axis=2).astype(np.uint8)
        edit_rgb = np.stack([np.full_like(xx, 235), (xx * 7) % 140, (yy * 3) % 90], axis=2).astype(np.uint8)
        assert canvas.display_detail(edit_rgb, request)
        assert canvas.display_comparison_detail(ref_rgb, request)

    canvas.set_compare_mode("split")
    canvas.set_split_ratio(0.5)
    target = QImage(round(canvas.width() * dpr), round(canvas.height() * dpr), QImage.Format.Format_RGB888)
    target.setDevicePixelRatio(dpr)
    canvas.render(target)
    pixels = np.frombuffer(target.constBits(), dtype=np.uint8).reshape(target.height(), target.bytesPerLine())
    pixels = pixels[:, :target.width() * 3].reshape(target.height(), target.width(), 3)

    box = canvas.photo_viewport_rect()
    sx_px = round(canvas.split_x() * dpr)
    cy_px = round(box.center().y() * dpr)
    left_x_px = round((box.left() + box.width() * 0.25) * dpr)
    right_x_px = round((box.left() + box.width() * 0.75) * dpr)
    assert left_x_px < sx_px - 16 and right_x_px > sx_px + 16

    if zoom_mode == "fit":
        np.testing.assert_allclose(pixels[cy_px, left_x_px], [30, 70, 160], atol=2)
        np.testing.assert_allclose(pixels[cy_px, right_x_px], [220, 150, 40], atol=2)
    elif zoom_mode == "100%":
        origin_x = round(canvas.width() * dpr / 2 - canvas.center[0])
        origin_y = round(canvas.height() * dpr / 2 - canvas.center[1])
        lx = slice(left_x_px - 10, left_x_px + 10)
        rx = slice(right_x_px - 10, right_x_px + 10)
        ys = slice(cy_px - 10, cy_px + 10)
        np.testing.assert_array_equal(
            pixels[ys, lx],
            ref_rgb[ys.start - origin_y - t:ys.stop - origin_y - t, lx.start - origin_x - l:lx.stop - origin_x - l],
        )
        np.testing.assert_array_equal(
            pixels[ys, rx],
            edit_rgb[ys.start - origin_y - t:ys.stop - origin_y - t, rx.start - origin_x - l:rx.stop - origin_x - l],
        )
    else:
        assert int(pixels[cy_px, left_x_px, 2]) > 180 and int(pixels[cy_px, left_x_px, 0]) < 140
        assert int(pixels[cy_px, right_x_px, 0]) > 200 and int(pixels[cy_px, right_x_px, 2]) < 120

    # Hold Before replaces right side with Reference pixels, then releasing restores Split.
    canvas.set_hold_before(True)
    target_hold = QImage(target.size(), QImage.Format.Format_RGB888)
    target_hold.setDevicePixelRatio(dpr)
    canvas.render(target_hold)
    hold_px = np.frombuffer(target_hold.constBits(), dtype=np.uint8).reshape(target_hold.height(), target_hold.bytesPerLine())
    hold_px = hold_px[:, :target_hold.width() * 3].reshape(target_hold.height(), target_hold.width(), 3)
    if zoom_mode == "fit":
        np.testing.assert_allclose(hold_px[cy_px, right_x_px], [30, 70, 160], atol=2)
    else:
        assert int(hold_px[cy_px, right_x_px, 2]) > 180 and int(hold_px[cy_px, right_x_px, 0]) < 140

    canvas.set_hold_before(False)
    assert canvas.compare_mode == "split"


def test_split_wipe_divider_drag_reset_pan_zoom_and_keyboard(canvas, application):
    canvas.show()
    canvas.actual_size()
    canvas.set_compare_mode("split")
    application.processEvents()

    box = canvas.photo_viewport_rect()
    sx0 = round(canvas.split_x())
    cy = round(box.center().y())

    # Drag divider near right edge -> clamped to SPLIT_MAX_RATIO (0.95).
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(sx0, cy))
    QTest.mouseMove(canvas, QPoint(round(box.right()), cy))
    assert canvas.split_ratio == pytest.approx(0.95)
    QTest.mouseMove(canvas, QPoint(round(box.left()), cy))
    assert canvas.split_ratio == pytest.approx(0.05)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(round(box.left()), cy))

    # Double-clicking divider resets split_ratio to 0.5 without toggling Fit.
    sx1 = round(canvas.split_x())
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(sx1, cy))
    assert canvas.split_ratio == pytest.approx(0.5)
    assert not canvas.fit_mode and canvas.zoom == 1.0

    # Space + drag pans without moving split_ratio.
    old_center = canvas.center
    QTest.keyPress(canvas, Qt.Key.Key_Space)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(sx0, cy))
    QTest.mouseMove(canvas, QPoint(sx0 + 30, cy - 20))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(sx0 + 30, cy - 20))
    QTest.keyRelease(canvas, Qt.Key.Key_Space)
    assert canvas.center != old_center
    assert canvas.split_ratio == pytest.approx(0.5)

    # Ctrl + wheel zooms without moving split_ratio.
    wheel = QWheelEvent(
        QPointF(100, 100), QPointF(100, 100), QPoint(), QPoint(0, 120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False,
    )
    application.sendEvent(canvas, wheel)
    assert canvas.zoom == pytest.approx(1.25)
    assert canvas.split_ratio == pytest.approx(0.5)

    # Left/Right keys nudge divider; double-clicking off divider toggles Fit.
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_Right)
    assert canvas.split_ratio == pytest.approx(0.52)
    QTest.keyClick(canvas, Qt.Key.Key_Left)
    assert canvas.split_ratio == pytest.approx(0.50)

    far_x = round(canvas.photo_viewport_rect().right() - 20)
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(far_x, cy))
    assert canvas.fit_mode


def test_hold_before_backslash_shortcut_guards_and_auto_release(tmp_path, application, monkeypatch):
    from photocoach.settings import SettingsStore
    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kw: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    try:
        state = win.store.activate(Path("synthetic.ARW"), "photo-hold")
        win.store.mark_preview(state)
        win._set_controls(True)
        win.preview.configure_photo((600, 400))
        win.preview.display(np.full((200, 300, 3), 120, dtype=np.uint8))
        win.resize(1280, 800)
        win.show()
        application.processEvents()

        # Pressing '\' while photo has focus activates momentary Hold Before; auto-repeat ignored.
        win.preview.setFocus()
        application.processEvents()
        QTest.keyPress(win.preview, Qt.Key.Key_Backslash)
        assert win.preview.hold_before and win._hold_before and win.hold_before_button.isDown()
        repeat_evt = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier, "\\", True)
        application.sendEvent(win.preview, repeat_evt)
        assert win.preview.hold_before
        QTest.keyRelease(win.preview, Qt.Key.Key_Backslash)
        assert not win.preview.hold_before and not win._hold_before and not win.hold_before_button.isDown()

        # Focusing text inputs lets '\' type literally without triggering Hold Before.
        win.coach_collapse.setChecked(False)
        win.edit_goal_action.setChecked(True)
        application.processEvents()
        win.goal.setFocus()
        application.processEvents()
        QTest.keyPress(win.goal, Qt.Key.Key_Backslash)
        QTest.keyRelease(win.goal, Qt.Key.Key_Backslash)
        assert not win.preview.hold_before
        assert "\\" in win.goal.text()

        win.question.setFocus()
        application.processEvents()
        QTest.keyPress(win.question, Qt.Key.Key_Backslash)
        QTest.keyRelease(win.question, Qt.Key.Key_Backslash)
        assert not win.preview.hold_before
        assert "\\" in win.question.text()

        # WindowDeactivate releases active Hold Before automatically.
        win.preview.setFocus()
        application.processEvents()
        QTest.keyPress(win.preview, Qt.Key.Key_Backslash)
        assert win.preview.hold_before
        application.sendEvent(win, QEvent(QEvent.Type.WindowDeactivate))
        assert not win.preview.hold_before and not win._hold_before and not win.hold_before_button.isDown()
    finally:
        win._render_timer.stop()
        win._stop_detail()
        win._close_approved = True
        win.close()
        win.deleteLater()
        application.processEvents()


def test_mainwindow_split_wipe_baseline_snapshot_live_edit_and_tool_mutual_exclusion(window, application, monkeypatch):
    from photocoach.spots import SpotRemoval
    window.preview.fit()
    spin(application, lambda: settled(window) and not window._pending_compare)

    ref_calls = []

    def fake_render(state):
        if state.compare_baseline:
            ref_calls.append(("baseline", state.revision))
            return np.full((300, 400, 3), (30, 60, 140), dtype=np.uint8), 0.01, {"visible_size": [4000, 3000]}
        if state.compare_snapshot is not None:
            ref_calls.append(("snap:" + state.compare_snapshot.name, state.revision))
            return np.full((300, 400, 3), (180, 90, 210), dtype=np.uint8), 0.01, {"visible_size": [4000, 3000]}
        return np.full((300, 400, 3), (220, 180, 60), dtype=np.uint8), 0.01, {"visible_size": [4000, 3000]}

    def fake_detail(state, request, *, include_metadata=True):
        pixels, elapsed, metadata = fake_render(state)
        return pixels, elapsed, (metadata if include_metadata else None)

    monkeypatch.setattr(window.engine, "render", fake_render)
    monkeypatch.setattr(window.engine, "detail", fake_detail)

    # Enable Split Wipe -> Baseline rendered once on Left without creating Undo or AI calls.
    undo_before = len(window.store.undo_stack)
    window.split_compare_button.click()
    spin(application, lambda: settled(window) and not window._pending_compare)
    assert window._split_compare and window.preview.compare_mode == "split"
    assert window.preview.has_comparison_image()
    assert len(ref_calls) >= 1 and all(kind == "baseline" for kind, _ in ref_calls)
    assert "Split wipe: Baseline | Edited" in window.view_notice.text()
    assert len(window.store.undo_stack) == undo_before
    assert window.api_budget.attempts == window.coach.calls == 0

    # Live exposure edits upgrade once to formal Baseline (if quick-only) and never re-render Baseline afterward.
    window.change_exposure(80)
    spin(application, lambda: settled(window) and not window._pending_compare)
    calls_after_first_edit = len(ref_calls)
    window.change_exposure(110)
    spin(application, lambda: settled(window) and not window._pending_compare)
    assert window.store.current.exposure_ev == pytest.approx(1.1)
    assert window._split_compare
    assert len(ref_calls) == calls_after_first_edit

    # Save snapshot, switch to it via Compare A/B while in Split Wipe, then delete it -> reverts to Baseline.
    snap = window.store.save_snapshot("Warm Split")
    window._sync_snapshots()
    window.change_compare_snapshot(snap.id)
    spin(application, lambda: settled(window) and not window._pending_compare)
    assert window._compare_ref_snapshot_id == snap.id
    assert "Split wipe: Warm Split | Edited" in window.view_notice.text()
    assert len(ref_calls) == calls_after_first_edit + 1 and ref_calls[-1][0] == "snap:Warm Split"

    window.delete_named_snapshot(snap.id)
    spin(application, lambda: settled(window) and not window._pending_compare)
    assert window._compare_ref_snapshot_id is None
    assert "Split wipe: Baseline | Edited" in window.view_notice.text()

    # Canvas edit tools cleanly exit Split Wipe; Hold Before suppresses spot placement.
    window.spots_editor.edit_on_photo.setChecked(True)
    application.processEvents()
    assert not window._split_compare and window.preview.compare_mode == "single"

    window.spots_controller.change((SpotRemoval("s1", (0.4, 0.4), (0.6, 0.4)),))
    spot_count = len(window.store.current.spots)
    window._set_hold_before(True)
    assert window.preview.hold_before
    QTest.mousePress(window.preview, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
    QTest.mouseRelease(window.preview, Qt.MouseButton.LeftButton, pos=QPoint(120, 120))
    assert len(window.store.current.spots) == spot_count
    window._set_hold_before(False)

    # Pick neutral WB also exits Split Wipe cleanly.
    window.spots_editor.edit_on_photo.setChecked(False)
    window.set_split_compare(True)
    assert window._split_compare
    window.pick_wb.setChecked(True)
    assert not window._split_compare


def test_photo_toolbar_single_row_at_1280x800_en_zh(tmp_path, application):
    from PySide6.QtGui import QFontDatabase, QPalette, QIcon
    from photocoach.settings import SettingsStore
    from photocoach.i18n import set_global_language
    font_ids = [
        fid
        for path in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/msyh.ttc")
        if (fid := QFontDatabase.addApplicationFont(path)) >= 0
    ]
    previous = (
        application.styleSheet(),
        application.style().objectName(),
        QPalette(application.palette()),
        QIcon(application.windowIcon()),
    )
    desktop.configure_appearance(application)
    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    try:
        win.resize(1280, 800)
        win.show()
        for lang, expected_split, expected_hold in (("en", "Split wipe", "Hold"), ("zh", "分屏对比", "按住")):
            win.set_language(lang)
            for _ in range(4):
                application.processEvents()
            assert win.photo_toolbar.two_rows is False
            assert win.split_compare_button.text() == expected_split
            assert win.hold_before_button.text() == expected_hold
            parts = [p.geometry() for p in win.photo_toolbar.parts]
            assert all(win.photo_toolbar.rect().contains(r) for r in parts)
            assert all(not a.intersects(b) for i, a in enumerate(parts) for b in parts[i + 1:])
            for btn in (win.split_compare_button, win.hold_before_button, win.composition_button):
                assert btn.width() >= btn.minimumSizeHint().width()
                assert win.photo_toolbar.rect().contains(btn.mapTo(win.photo_toolbar, btn.rect().topLeft()))
                assert win.photo_toolbar.rect().contains(btn.mapTo(win.photo_toolbar, btn.rect().bottomRight()))
    finally:
        set_global_language("en")
        win._render_timer.stop()
        win._stop_detail()
        win._close_approved = True
        win.close()
        win.deleteLater()
        application.setStyleSheet(previous[0])
        application.setStyle(previous[1])
        application.setPalette(previous[2])
        application.setWindowIcon(previous[3])
        for font_id in font_ids:
            QFontDatabase.removeApplicationFont(font_id)
        application.processEvents()


def test_photo_toolbar_keeps_controls_visible_with_wider_edit_panel(tmp_path, application):
    from PySide6.QtGui import QFontDatabase, QIcon, QPalette
    from photocoach.settings import SettingsStore

    fonts = [QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{name}")
             for name in ("segoeui.ttf", "msyh.ttc")]
    previous = (application.styleSheet(), application.style().objectName(),
                QPalette(application.palette()), QIcon(application.windowIcon()))
    desktop.configure_appearance(application)
    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    try:
        win.resize(1280, 800)
        win.show()
        application.processEvents()
        win.editor_splitter.setSizes([840, 440])
        for lang in ("en", "zh"):
            win.set_language(lang)
            for status in ("Quick preview", "Adjustment preview unavailable"):
                win.preview.set_quality(status)
                for _ in range(4):
                    application.processEvents()
                toolbar = win.photo_toolbar
                assert win.width() == 1280
                assert not toolbar.two_rows, (lang, status, toolbar.width())
                parts = [part.geometry() for part in toolbar.parts]
                assert all(toolbar.rect().contains(rect) for rect in parts)
                assert all(not left.intersects(right) for i, left in enumerate(parts) for right in parts[i + 1:])
                label = win.detail_label
                assert label.fontMetrics().horizontalAdvance(label.text()) <= label.contentsRect().width()

        # An actually narrow canvas still wraps; controls stay reachable.
        win.editor_splitter.setSizes([675, 605])
        for _ in range(4):
            application.processEvents()
        toolbar = win.photo_toolbar
        assert toolbar.two_rows
        parts = [part.geometry() for part in toolbar.parts]
        assert all(toolbar.rect().contains(rect) for rect in parts)
        assert parts[2].top() > parts[0].bottom()

        win.editor_splitter.setSizes([840, 440])
        for _ in range(4):
            application.processEvents()
        assert not toolbar.two_rows
    finally:
        _close_test_window(application, win)
        application.setStyle(previous[1])
        application.setStyleSheet(previous[0])
        application.setPalette(previous[2])
        application.setWindowIcon(previous[3])
        for font_id in fonts:
            if font_id >= 0:
                QFontDatabase.removeApplicationFont(font_id)
        application.processEvents()


def _canvas_rgb_array(widget) -> np.ndarray:
    image = widget.grab().toImage().convertToFormat(widget.grab().toImage().Format.Format_RGB888)
    width, height, stride = image.width(), image.height(), image.bytesPerLine()
    ptr = image.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=height * stride).reshape((height, stride))
    return arr[:, : width * 3].reshape((height, width, 3)).copy()


def _create_open_window(tmp_path: Path, size: tuple[int, int] = (1400, 900)):
    from photocoach.app import MainWindow
    from photocoach.imaging import DecodedPhoto, RawOptions
    from photocoach.settings import SettingsStore

    app = QApplication.instance() or QApplication([])
    w, h = size
    photo_path = tmp_path / "uniform_midtone.ARW"
    photo_path.write_bytes(b"synthetic-raw")
    linear = np.full((h, w, 3), 0.25, dtype=np.float32)
    linear.setflags(write=False)
    photo_id = "synth-uniform-midtone"
    photo = DecodedPhoto(
        linear_rgb=linear,
        metadata={
            "sha256": photo_id,
            "photo_id": photo_id,
            "visible_size": [w, h],
            "output_size": [w, h],
            "orientation_flip": 0,
            "half_size": False,
        },
        options=RawOptions(),
        half_size=False,
        source_path=photo_path,
    )

    win = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    win.engine.cache.get = lambda path, opt=RawOptions(), half_size=True, **kw: photo
    win.engine.cache.peek_loaded = lambda pid, opt=RawOptions(): photo
    win.engine.cache.full_identity = (photo_id, RawOptions())
    state = win.store.activate(photo_path, photo_id, base_rendering="natural_v1")
    win.preview.configure_photo((w, h))
    win.store.mark_preview(state)
    win._set_controls(True)
    win._sync_controls()
    win._show_metadata({"visible_size": [w, h], "photo_id": photo_id})
    win.resize(1280, 800)
    win.show()
    app.processEvents()
    win.request_preview()
    spin(app, lambda: _fully_settled(win))
    return app, win


def _fully_settled(win) -> bool:
    return (
        settled(win)
        and win._pending_compare is None
        and win._pending_backdrop is None
    )


def _close_test_window(app, win) -> None:
    win._render_timer.stop()
    win._stop_detail()
    win._close_approved = True
    win.close()
    win.deleteLater()
    spin(app, lambda: win._active is None)
    app.processEvents()


def test_zoomed_split_wipe_populates_quick_backdrop_without_voids(tmp_path: Path):
    app, win = _create_open_window(tmp_path, size=(1600, 1000))
    try:
        win.change_parameter("exposure_ev", 0.65, sync=True)
        spin(app, lambda: _fully_settled(win))

        view = win.preview
        view.actual_size(view.rect().center())
        spin(app, lambda: _fully_settled(win))

        win.split_compare_button.click()
        spin(app, lambda: _fully_settled(win))
        assert win.split_compare_button.isChecked()
        assert view.compare_mode == "split"
        assert view.has_comparison_image()
        assert not view._compare_quick.isNull()

        # Pan aggressively past the initial partial detail tile; quick backdrop must fill the Before half without #1e1e1e voids.
        center_before = view.center
        QTest.keyPress(view, Qt.Key.Key_Space)
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=view.rect().center())
        QTest.mouseMove(view, view.rect().center() + QPoint(240, 150))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=view.rect().center() + QPoint(240, 150))
        QTest.keyRelease(view, Qt.Key.Key_Space)
        app.processEvents()
        assert view.center != center_before

        canvas_rgb = _canvas_rgb_array(view)
        h, w, _ = canvas_rgb.shape
        split_x = int(round(w * view.split_ratio))
        before_band = canvas_rgb[int(h * 0.25) : int(h * 0.75), max(12, split_x - 140) : max(24, split_x - 16)]
        void_mask = np.all(before_band == np.array([30, 30, 30], dtype=np.uint8), axis=2)
        assert not bool(np.any(void_mask))

        # Returning to Fit immediately paints the full photo via quick backdrop with zero #1e1e1e voids.
        view.fit()
        app.processEvents()
        canvas_fit_check = _canvas_rgb_array(view)
        before_band_fit = canvas_fit_check[int(h * 0.35) : int(h * 0.65), max(12, split_x - 140) : max(24, split_x - 16)]
        assert not bool(np.any(np.all(before_band_fit == np.array([30, 30, 30], dtype=np.uint8), axis=2)))
        spin(app, lambda: _fully_settled(win))
        assert win.api_budget.attempts == 0
    finally:
        _close_test_window(app, win)


def test_backslash_mid_drag_ends_spot_and_gradient_drags_cleanly(tmp_path: Path, monkeypatch):
    from photocoach.app import MainWindow
    from photocoach.gradients import LinearGradient
    from photocoach.settings import SettingsStore
    from photocoach.spots import SpotRemoval

    app = QApplication.instance() or QApplication([])
    win = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kwargs: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    monkeypatch.setattr(win.network_pool, "start", lambda *a: pytest.fail("No network allowed"))
    try:
        win.store.activate(Path("synthetic.ARW"), "photo-drag-hold")
        win.preview.configure_photo((1200, 800))
        win.preview.display(np.full((400, 600, 3), 100, np.uint8))
        win._set_controls(True)
        win._sync_controls()
        win.resize(1280, 800)
        win.show()
        app.processEvents()

        view = win.preview
        # 1) SpotInteraction mid-drag interrupted by Hold Before (\)
        win.spots_section.set_expanded(True)
        win.change_parameter(
            "spots",
            (SpotRemoval("s1", target=(0.35, 0.45), source=(0.60, 0.45), radius=0.05, feather=0.5, mode="heal"),),
            sync=True,
        )
        win.spots_editor.edit_on_photo.setChecked(True)
        spot_layer = win.spots_controller.layer
        spot_start = spot_layer.screen_point(win.store.current.spots[0].target).toPoint()
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=spot_start)
        QTest.mouseMove(view, spot_start + QPoint(24, 16))
        assert spot_layer.drag is not None
        assert win.store.gesture_active

        QTest.keyPress(view, Qt.Key.Key_Backslash)
        app.processEvents()
        assert view.hold_before
        assert spot_layer.drag is None
        assert not win.store.gesture_active
        spots_at_hold = win.store.current.spots

        QTest.mouseMove(view, spot_start + QPoint(90, 65))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=spot_start + QPoint(90, 65))
        app.processEvents()
        assert win.store.current.spots == spots_at_hold
        assert spot_layer.drag is None
        assert not win.store.gesture_active
        QTest.keyRelease(view, Qt.Key.Key_Backslash)
        app.processEvents()
        assert not view.hold_before

        # 2) GradientInteraction mid-drag interrupted by Hold Before (\)
        win.local_section.set_expanded(True)
        win.change_parameter(
            "local_gradients",
            (LinearGradient("g1", "Gradient 1", (0.25, 0.35), (0.65, 0.65), exposure_ev=0.4),),
            sync=True,
        )
        win.local_gradients.edit_on_photo.setChecked(True)
        grad_layer = win.local_controller.layer
        grad_start = grad_layer.screen_point(win.store.current.local_gradients[0].start).toPoint()
        QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=grad_start)
        QTest.mouseMove(view, grad_start + QPoint(24, 16))
        assert grad_layer.drag is not None
        assert win.store.gesture_active

        QTest.keyPress(view, Qt.Key.Key_Backslash)
        app.processEvents()
        assert view.hold_before
        assert grad_layer.drag is None
        assert not win.store.gesture_active
        grads_at_hold = win.store.current.local_gradients

        QTest.mouseMove(view, grad_start + QPoint(90, 65))
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=grad_start + QPoint(90, 65))
        app.processEvents()
        assert win.store.current.local_gradients == grads_at_hold
        assert grad_layer.drag is None
        assert not win.store.gesture_active
        QTest.keyRelease(view, Qt.Key.Key_Backslash)
        app.processEvents()
        assert not view.hold_before
    finally:
        _close_test_window(app, win)


def test_rapid_split_wipe_toggle_recovers_after_cancelled_worker(tmp_path: Path, monkeypatch):
    import threading

    app, win = _create_open_window(tmp_path, size=(900, 600))
    first_entered = threading.Event()
    release_first = threading.Event()
    calls = 0
    real_render_reference = win.engine.render_reference

    def intercepted_render_reference(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            release_first.wait(timeout=5)
        return real_render_reference(*args, **kwargs)

    monkeypatch.setattr(win.engine, "render_reference", intercepted_render_reference)
    try:
        win.change_parameter("exposure_ev", 0.5, sync=True)
        spin(app, lambda: settled(win))

        win.split_compare_button.click()
        app.processEvents()
        assert first_entered.wait(timeout=5)

        # Toggle OFF -> ON while the cancelled first compare_ref worker is still in flight.
        win.split_compare_button.click()
        app.processEvents()
        win.split_compare_button.click()
        app.processEvents()

        release_first.set()
        spin(app, lambda: _fully_settled(win))
        assert calls >= 2
        assert win.split_compare_button.isChecked()
        assert win.preview.compare_mode == "split"
        assert win.preview.has_comparison_full_frame()
        assert win.api_budget.attempts == 0
    finally:
        release_first.set()
        _close_test_window(app, win)


def test_focused_draft_gain_spinbox_ignores_backslash(tmp_path: Path, monkeypatch):
    from photocoach.app import MainWindow
    from photocoach.settings import SettingsStore

    app = QApplication.instance() or QApplication([])
    win = MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kwargs: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    monkeypatch.setattr(win.network_pool, "start", lambda *a: pytest.fail("No network allowed"))
    try:
        win.store.activate(Path("synthetic.ARW"), "photo-spinbox")
        win.preview.configure_photo((900, 600))
        win.preview.display(np.full((300, 450, 3), 100, np.uint8))
        win._set_controls(True)
        win._sync_controls()
        win.resize(1280, 800)
        win.show()
        win.activateWindow()
        win.wb_mode.setCurrentIndex(1)
        spinbox = win.gains[0]
        parent = spinbox
        while parent is not None and parent is not win:
            if hasattr(parent, "set_expanded"):
                parent.set_expanded(True)
            elif parent.isHidden():
                parent.show()
            parent = parent.parentWidget()
        app.processEvents()

        spinbox.setFocus()
        app.processEvents()
        focused = app.focusWidget()
        assert spinbox.isVisibleTo(win)
        assert spinbox.isEnabled()
        assert spinbox.hasFocus() or focused in (spinbox, spinbox.lineEdit())

        target = focused or spinbox
        QTest.keyPress(target, Qt.Key.Key_Backslash)
        app.processEvents()
        assert not win.preview.hold_before
        assert not win.hold_before_button.isDown()
        assert not win.hold_before_button.property("holding")
        QTest.keyRelease(target, Qt.Key.Key_Backslash)
        app.processEvents()
        assert not win.preview.hold_before

        win.preview.setFocus()
        app.processEvents()
        QTest.keyPress(win.preview, Qt.Key.Key_Backslash)
        app.processEvents()
        assert win.preview.hold_before
        assert win.hold_before_button.isDown()
        assert win.hold_before_button.property("holding") is True
        QTest.keyRelease(win.preview, Qt.Key.Key_Backslash)
        app.processEvents()
        assert not win.preview.hold_before
        assert not win.hold_before_button.isDown()
        assert not win.hold_before_button.property("holding")
    finally:
        _close_test_window(app, win)


def test_rapid_pan_zoom_tile_eviction_keeps_nearby_and_bounds_combined_memory(canvas):
    from photocoach.preview_view import (
        MAX_COMBINED_DISPLAY_BYTES,
        MAX_COMPARE_LAYERS,
        MAX_DETAIL_LAYERS,
        MAX_DETAIL_LAYER_BYTES,
        MAX_COMPARE_LAYER_BYTES,
    )

    canvas.configure_photo((6000, 4000))
    canvas.display(np.zeros((1067, 1600, 3), dtype=np.uint8))
    canvas.set_compare_mode("split")
    canvas.display_comparison(np.zeros((1067, 1600, 3), dtype=np.uint8))

    # Full-frame zoom-out backdrop must survive non-full pan/zoom eviction.
    canvas.display_backdrop(np.full((1000, 1500, 3), 90, dtype=np.uint8), (6000, 4000))
    assert canvas.has_current_full_frame()

    tile_w, tile_h = 1920, 1200  # ~6.9 MiB per RGB888 QImage
    for i in range(30):
        x0 = (i * 120) % (6000 - tile_w)
        y0 = (i * 80) % (4000 - tile_h)
        rect = (x0, y0, x0 + tile_w, y0 + tile_h)
        canvas.view_generation = i + 1
        req = DetailRequest(i + 1, (6000, 4000), rect, step=1)
        px = np.full((tile_h, tile_w, 3), (i * 11) % 255, dtype=np.uint8)
        assert canvas.display_detail(px, req)
        if i < 20:
            assert canvas.display_comparison_detail(px, req)
        assert len(canvas._detail_layers) <= MAX_DETAIL_LAYERS
        assert canvas.detail_layer_bytes <= MAX_DETAIL_LAYER_BYTES
        assert len(canvas._compare_detail_layers) <= MAX_COMPARE_LAYERS
        assert canvas.compare_layer_bytes <= MAX_COMPARE_LAYER_BYTES
        assert canvas.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES

    assert canvas.has_current_full_frame()
    assert not canvas._compare_quick.isNull()

    # Exiting Split Wipe trims multi-tile compare cache down to <= 1 while retaining quick Before.
    assert len(canvas._compare_detail_layers) > 1
    canvas.set_compare_mode("single")
    assert len(canvas._compare_detail_layers) <= 1
    assert not canvas._compare_quick.isNull()
    assert canvas.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES

    # Verify intersecting-vs-faraway eviction priority when sizes differ (smaller intersecting tile vs larger far tile).
    canvas.configure_photo((8000, 6000))
    canvas.display(np.zeros((300, 400, 3), dtype=np.uint8))
    tiles = [
        (0, 0, 1000, 600),        # seq 1: oldest faraway large tile
        (1100, 0, 2100, 600),     # seq 2
        (2200, 0, 3200, 600),     # seq 3
        (3300, 0, 4300, 600),     # seq 4
        (4500, 1000, 5200, 1500), # seq 5: smaller tile adjacent to/overlapping final view!
        (4600, 1100, 5600, 1700), # seq 6
        (4650, 1150, 5650, 1750), # seq 7: overlaps seq 5 & seq 6 -> should evict seq 1 (faraway) BEFORE seq 5!
    ]
    for idx, rect in enumerate(tiles, 1):
        canvas.view_generation = idx
        w_t, h_t = rect[2] - rect[0], rect[3] - rect[1]
        canvas.display_detail(np.full((h_t, w_t, 3), idx * 20, dtype=np.uint8), DetailRequest(idx, (8000, 6000), rect, step=1))

    retained = {l.rect for l in canvas._detail_layers}
    assert (0, 0, 1000, 600) not in retained
    assert (4500, 1000, 5200, 1500) in retained
    assert (4650, 1150, 5650, 1750) in retained


def test_backdrop_never_evicts_active_detail_and_compare_generation_never_stales(canvas):
    from photocoach.preview_view import MAX_COMBINED_DISPLAY_BYTES

    # 1) Huge active 1:1 tile (46.5 MB) + 5.1 MB backdrop must keep active 1:1 tile intact.
    canvas.configure_photo((6000, 4000))
    canvas.display(np.zeros((1067, 1600, 3), dtype=np.uint8))
    canvas.view_generation = 10
    big_req = DetailRequest(10, (6000, 4000), (0, 0, 5000, 3100), step=1)
    assert canvas.display_detail(np.full((3100, 5000, 3), 120, dtype=np.uint8), big_req)
    assert not canvas.display_backdrop(np.full((1067, 1600, 3), 60, dtype=np.uint8), (6000, 4000))
    assert any(l.rect == (0, 0, 5000, 3100) and not l.is_backdrop for l in canvas._detail_layers)
    assert canvas.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES

    # 2) Combined Split Wipe + backdrop + overlay stays <= MAX_COMBINED_DISPLAY_BYTES and active tile survives.
    canvas.configure_photo((6000, 4000))
    canvas.display(np.zeros((1067, 1600, 3), dtype=np.uint8))
    canvas.set_compare_mode("split")
    canvas.display_comparison(np.zeros((1067, 1600, 3), dtype=np.uint8))
    canvas.view_generation = 20
    p_req = DetailRequest(20, (6000, 4000), (0, 0, 3840, 2600), step=1)
    c_req = DetailRequest(20, (6000, 4000), (0, 0, 3200, 2400), step=1)
    assert canvas.display_detail(np.full((2600, 3840, 3), 150, dtype=np.uint8), p_req)
    canvas.display_backdrop(np.full((1067, 1600, 3), 75, dtype=np.uint8), (6000, 4000))
    canvas.display_comparison_detail(np.full((2400, 3200, 3), 90, dtype=np.uint8), c_req)
    canvas.accept_overlay((np.zeros((1067, 1600, 4), dtype=np.uint8), (0, 0, 6000, 4000)))
    assert canvas.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES

    # 3) Fit (gen=1, step=4) -> Zoom (gen=2, step=1) -> exit Split Wipe must keep gen=2 crisp or clear generation.
    canvas.configure_photo((6000, 4000))
    canvas.display(np.zeros((1067, 1600, 3), dtype=np.uint8))
    canvas.set_compare_mode("split")
    canvas.display_comparison(np.zeros((1067, 1600, 3), dtype=np.uint8))
    canvas.view_generation = 1
    assert canvas.display_comparison_detail(
        np.full((1000, 1500, 3), 40, dtype=np.uint8),
        DetailRequest(1, (6000, 4000), (0, 0, 6000, 4000), step=4),
    )
    canvas.view_generation = 2
    assert canvas.display_comparison_detail(
        np.full((800, 1200, 3), 180, dtype=np.uint8),
        DetailRequest(2, (6000, 4000), (1000, 1000, 2200, 1800), step=1),
    )
    canvas.set_compare_mode("single")
    assert len(canvas._compare_detail_layers) == 1
    if canvas.has_comparison_detail(2):
        assert canvas._compare_detail_layers[0].step == 1
        assert canvas._compare_detail_layers[0].generation == 2
    else:
        assert canvas._compare_detail_generation is None


def test_zoom_presets_menu_set_zoom_clamping_and_sync(tmp_path: Path, application, monkeypatch):
    from photocoach.settings import SettingsStore

    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kw: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    monkeypatch.setattr(win.network_pool, "start", lambda *a: pytest.fail("No network allowed"))
    try:
        # Disabled until a photo is open.
        assert not win.zoom_preset_button.isEnabled()

        state = win.store.activate(Path("synthetic.ARW"), "photo-zoom")
        win.store.mark_preview(state)
        win._set_controls(True)
        win.preview.configure_photo((4000, 3000))
        win.preview.display(np.full((300, 400, 3), 100, dtype=np.uint8))
        win.resize(1280, 800)
        win.show()
        application.processEvents()

        assert win.zoom_preset_button.isEnabled()
        assert set(win.zoom_preset_actions) == {"fit", "50", "100", "200"}
        assert win.zoom_preset_actions["fit"].isChecked()
        assert not any(win.zoom_preset_actions[k].isChecked() for k in ("50", "100", "200"))

        # Invalid/bool/non-finite set_zoom values are ignored safely.
        gen_before = win.preview.view_generation
        for bad in (True, False, float("nan"), float("inf"), float("-inf"), "bad", None):
            win.preview.set_zoom(bad)
        assert win.preview.fit_mode and win.preview.view_generation == gen_before

        # Clamping bounds and interior position centering on set_zoom(zoom, position).
        box = win.preview.photo_viewport_rect()
        anchor_pos = QPointF(box.left() + box.width() * 0.35, box.top() + box.height() * 0.35)
        anchor_src = win.preview.source_at(anchor_pos)
        win.preview.set_zoom(2.0, anchor_pos)
        np.testing.assert_allclose(win.preview.center, anchor_src, atol=1.0)
        # Near-edge zoom anchor clamps cleanly to half-viewport bounds.
        win.preview.fit()
        edge_pos = QPointF(box.left() + 8.0, box.top() + 8.0)
        win.preview.set_zoom(2.0, edge_pos)
        dpr = win.preview.devicePixelRatioF()
        assert win.preview.center[0] == pytest.approx(win.preview.width() * dpr / 4.0)
        assert win.preview.center[1] == pytest.approx(win.preview.height() * dpr / 4.0)
        win.preview.set_zoom(99.0)
        assert win.preview.zoom == pytest.approx(8.0)
        win.preview.set_zoom(0.0001)
        assert win.preview.zoom == pytest.approx(0.01)

        events_before = len(win.store.events)
        undo_before = len(win.store.undo_stack)
        # Trigger preset actions and verify toolbar/menu sync.
        win.zoom_preset_actions["50"].trigger()
        application.processEvents()
        assert not win.preview.fit_mode and win.preview.zoom == pytest.approx(0.5)
        assert win.zoom_label.text() == "50%"
        assert not win.fit_button.isChecked() and not win.actual_size_button.isChecked()
        assert win.zoom_preset_actions["50"].isChecked()
        assert not any(win.zoom_preset_actions[k].isChecked() for k in ("fit", "100", "200"))

        win.zoom_preset_actions["100"].trigger()
        application.processEvents()
        assert not win.preview.fit_mode and win.preview.zoom == pytest.approx(1.0)
        assert win.zoom_label.text() == "100%"
        assert win.actual_size_button.isChecked()
        assert win.zoom_preset_actions["100"].isChecked()

        win.zoom_preset_actions["200"].trigger()
        application.processEvents()
        assert not win.preview.fit_mode and win.preview.zoom == pytest.approx(2.0)
        assert win.zoom_label.text() == "200%"
        assert not win.actual_size_button.isChecked()
        assert win.zoom_preset_actions["200"].isChecked()

        # Ctrl+Wheel away from preset unchecks all preset checkmarks.
        wheel = QWheelEvent(
            QPointF(150, 150), QPointF(150, 150), QPoint(), QPoint(0, 120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False,
        )
        application.sendEvent(win.preview, wheel)
        application.processEvents()
        assert not any(act.isChecked() for act in win.zoom_preset_actions.values())

        win.zoom_preset_actions["fit"].trigger()
        application.processEvents()
        assert win.preview.fit_mode and win.fit_button.isChecked()
        assert win.zoom_preset_actions["fit"].isChecked()
        assert len(win.store.events) == events_before
        assert len(win.store.undo_stack) == undo_before
        assert win.api_budget.attempts == 0
    finally:
        _close_test_window(application, win)


@pytest.mark.parametrize("scale", ["1", "1.5", "2"])
def test_photo_toolbar_single_row_across_dpi_en_zh(scale: str):
    import json
    import subprocess
    import sys

    code = r"""
import json, tempfile
from pathlib import Path
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication
from photocoach.app import MainWindow, configure_appearance
from photocoach.settings import SettingsStore

app = QApplication([])
QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
configure_appearance(app)
with tempfile.TemporaryDirectory() as d:
    win = MainWindow(settings_store=SettingsStore(Path(d) / "unused.json"))
    win.store.activate(Path("synthetic.ARW"), "photo-dpi")
    win._set_controls(True)
    win.resize(1280, 800)
    win.show()
    rows = []
    for lang, expected_fit in (("en", "Fit"), ("zh", "适应窗口")):
        win.set_language(lang)
        for _ in range(4):
            app.processEvents()
        tb = win.photo_toolbar
        parts = [p.geometry() for p in tb.parts]
        assert tb.two_rows is False, (lang, tb.width(), [p.width() for p in tb.parts])
        assert all(tb.rect().contains(r) for r in parts)
        assert all(not a.intersects(b) for i, a in enumerate(parts) for b in parts[i + 1 :])
        assert win.zoom_preset_button.isVisibleTo(win)
        assert win.zoom_preset_button.width() >= 20
        assert tb.rect().contains(win.zoom_preset_button.mapTo(tb, win.zoom_preset_button.rect().topLeft()))
        assert tb.rect().contains(win.zoom_preset_button.mapTo(tb, win.zoom_preset_button.rect().bottomRight()))
        assert win.zoom_preset_actions["fit"].text() == expected_fit
        rows.append({"lang": lang, "dpr": win.devicePixelRatioF(), "tb_w": tb.width()})
    win._render_timer.stop()
    win._stop_detail()
    win._close_approved = True
    win.close()
    print(json.dumps(rows))
"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR=scale)
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    rows = json.loads(proc.stdout.strip())
    assert len(rows) == 2


def test_hover_loupe_readout_exact_pixels_split_hold_overlay_and_zero_workers(tmp_path: Path, application, monkeypatch):
    from PySide6.QtGui import QMouseEvent
    from photocoach.preview_view import LoupeSample
    from photocoach.settings import SettingsStore

    def _send_hover(pos: QPointF) -> None:
        ev = QMouseEvent(
            QEvent.Type.MouseMove,
            pos,
            win.preview.mapToGlobal(pos),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        application.sendEvent(win.preview, ev)
        application.processEvents()

    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kw: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    monkeypatch.setattr(win.network_pool, "start", lambda *a: pytest.fail("No network allowed"))
    try:
        state = win.store.activate(Path("synthetic.ARW"), "photo-loupe")
        win.store.mark_preview(state)
        win._set_controls(True)
        win.preview.configure_photo((600, 400))
        # Wide aspect window so letterbox margins exist in Fit mode.
        win.resize(1280, 800)
        win.show()
        application.processEvents()

        # Quick image in primary: uniform RGB(40, 120, 200) -> Rec.709 luma = 108.772 / 255 * 100 = 42.656% -> 43%.
        primary_quick = np.full((200, 300, 3), (40, 120, 200), dtype=np.uint8)
        win.preview.display(primary_quick)
        application.processEvents()

        # Hover must NEVER launch any PreviewEngine worker or mutate StateStore.
        monkeypatch.setattr(win.engine, "render", lambda *a, **k: pytest.fail("Hover must not call engine.render"))
        monkeypatch.setattr(win.engine, "detail", lambda *a, **k: pytest.fail("Hover must not call engine.detail"))
        monkeypatch.setattr(win.engine, "adjusting", lambda *a, **k: pytest.fail("Hover must not call engine.adjusting"))
        monkeypatch.setattr(win.engine, "render_reference", lambda *a, **k: pytest.fail("Hover must not call engine.render_reference"))

        preview_size_before = win.preview.size()
        splitter_before = win.editor_splitter.sizes()
        zoom_before = win.preview.zoom
        events_before = list(win.store.events)
        revision_before = win.store.current.revision

        box = win.preview.photo_viewport_rect()
        center_pos = box.center()
        _send_hover(center_pos)

        sample = win.preview.hover_sample
        assert isinstance(sample, LoupeSample)
        assert (sample.r, sample.g, sample.b) == (40, 120, 200)
        assert sample.side == "primary"
        assert sample.luma_pct == pytest.approx((0.2126 * 40 + 0.7152 * 120 + 0.0722 * 200) / 255.0 * 100.0, abs=1e-4)
        assert win.loupe_container.isVisibleTo(win)
        assert win.loupe_label.text() == "RGB 40 120 200 · L 43%"
        assert win.preview.size() == preview_size_before
        assert win.editor_splitter.sizes() == splitter_before
        assert win.preview.zoom == zoom_before

        # Clipping overlay active must NOT alter the sampled photo RGB values.
        win.preview.accept_overlay((np.full((200, 300, 4), (255, 0, 0, 200), dtype=np.uint8), (0, 0, 600, 400)))
        _send_hover(center_pos + QPointF(5, 0))
        assert (win.preview.hover_sample.r, win.preview.hover_sample.g, win.preview.hover_sample.b) == (40, 120, 200)
        win.preview.clear_overlay()

        # Split Wipe: Before side (left of split_x) vs Edited side (right of split_x).
        comp_quick = np.full((200, 300, 3), (210, 80, 50), dtype=np.uint8)
        win.preview.display_comparison(comp_quick)
        win.preview.set_compare_mode("split")
        win.preview.set_split_ratio(0.5)
        sx = win.preview.split_x()
        left_pt = QPointF((box.left() + sx) / 2.0, box.center().y())
        right_pt = QPointF((sx + box.right()) / 2.0, box.center().y())
        _send_hover(left_pt)
        assert win.preview.hover_sample.side == "before"
        assert (win.preview.hover_sample.r, win.preview.hover_sample.g, win.preview.hover_sample.b) == (210, 80, 50)
        assert win.loupe_label.text().startswith("Camera as-shot · RGB 210 80 50 · L ")

        # Live EN -> ZH switch updates loupe readout immediately.
        win.set_language("zh")
        application.processEvents()
        assert "拍照原片 · RGB 210 80 50 · 亮度 " in win.loupe_label.text()
        win.set_language("en")
        application.processEvents()
        assert win.loupe_label.text().startswith("Camera as-shot · RGB 210 80 50 · L ")

        _send_hover(right_pt)
        assert win.preview.hover_sample.side == "primary"
        assert (win.preview.hover_sample.r, win.preview.hover_sample.g, win.preview.hover_sample.b) == (40, 120, 200)
        assert win.loupe_label.text() == "RGB 40 120 200 · L 43%"

        # Hold Before flips right-hand pointer to sample Before pixels automatically.
        win.preview.set_hold_before(True)
        application.processEvents()
        assert win.preview.hover_sample.side == "before"
        assert (win.preview.hover_sample.r, win.preview.hover_sample.g, win.preview.hover_sample.b) == (210, 80, 50)
        win.preview.set_hold_before(False)
        win.preview.set_compare_mode("single")

        # 100% and 200% zoom across DPR 1.0, 1.5, 2.0 on a native detail layer read exact pixel coordinates.
        for dpr in (1.0, 1.5, 2.0):
            monkeypatch.setattr(win.preview, "devicePixelRatioF", lambda d=dpr: d)
            for target_zoom in (1.0, 2.0):
                win.preview.set_zoom(target_zoom)
                req = win.preview.detail_request()
                l, t, r, b = req.rect
                yy, xx = np.mgrid[t:b, l:r]
                detail_rgb = np.stack([(xx * 3) % 256, (yy * 5) % 256, np.full_like(xx, 99)], axis=2).astype(np.uint8)
                win.preview.display_detail(detail_rgb, req)
                probe_pt = QPointF(win.preview.width() * 0.4, win.preview.height() * 0.4)
                sampled = win.preview.sample_displayed_pixel(probe_pt)
                assert sampled is not None
                sx, sy = win.preview.source_at(probe_pt)
                ex_ix = min(detail_rgb.shape[1] - 1, max(0, int(np.floor(sx)) - l))
                ex_iy = min(detail_rgb.shape[0] - 1, max(0, int(np.floor(sy)) - t))
                expected_rgb = tuple(int(c) for c in detail_rgb[ex_iy, ex_ix])
                assert (sampled.r, sampled.g, sampled.b) == expected_rgb

        # Letterbox margin (if present) or Leave event clears loupe cleanly.
        win.preview.fit()
        box = win.preview.photo_viewport_rect()
        if box.left() >= 4:
            _send_hover(QPointF(1.0, box.center().y()))
            assert win.preview.hover_sample is None
            assert not win.loupe_container.isVisibleTo(win)
        _send_hover(box.center())
        assert win.preview.hover_sample is not None and win.loupe_container.isVisibleTo(win)

        application.sendEvent(win.preview, QEvent(QEvent.Type.Leave))
        application.processEvents()
        assert win.preview.hover_sample is None
        assert not win.loupe_container.isVisibleTo(win)
        assert win.preview.size() == preview_size_before
        assert win.editor_splitter.sizes() == splitter_before

        # clear_photo and setText clear active loupe.
        _send_hover(box.center())
        assert win.preview.hover_sample is not None
        win.preview.setText("Opening…")
        application.processEvents()
        assert win.preview.hover_sample is None
        assert not win.loupe_container.isVisibleTo(win)

        win.preview.display(primary_quick)
        _send_hover(box.center())
        assert win.preview.hover_sample is not None
        win.preview.clear_photo()
        application.processEvents()
        assert win.preview.hover_sample is None
        assert not win.loupe_container.isVisibleTo(win)
        assert list(win.store.events) == events_before
        assert win.store.current.revision == revision_before

        # Partial detail tile over quick + Split Wipe uncovered primary fallback + cropped/rotated full_size.
        from photocoach.composition import Composition
        win.preview.configure_photo((800, 600))
        win.preview.set_composition(Composition(crop=(0.1, 0.1, 0.9, 0.9), angle=3.0))
        fw, fh = win.preview.full_size
        assert (fw, fh) != (800, 600)
        win.preview.display(np.full((200, 300, 3), (30, 60, 90), dtype=np.uint8))
        partial_rect = (10, 10, min(fw, 200), min(fh, 150))
        win.preview.view_generation += 1
        win.preview.display_detail(
            np.full((partial_rect[3] - partial_rect[1], partial_rect[2] - partial_rect[0], 3), (180, 190, 200), dtype=np.uint8),
            DetailRequest(win.preview.view_generation, (fw, fh), partial_rect, step=1),
        )
        # Inside partial detail tile reads (180, 190, 200); outside tile falls back to quick (30, 60, 90).
        scale = win.preview.zoom / win.preview.devicePixelRatioF()
        ox = win.preview.width() / 2.0 - win.preview.center[0] * scale
        oy = win.preview.height() / 2.0 - win.preview.center[1] * scale
        inside_pt = QPointF(ox + 50.0 * scale, oy + 50.0 * scale)
        outside_pt = QPointF(ox + (fw - 20.0) * scale, oy + (fh - 20.0) * scale)
        s_in = win.preview.sample_displayed_pixel(inside_pt)
        s_out = win.preview.sample_displayed_pixel(outside_pt)
        assert s_in is not None and (s_in.r, s_in.g, s_in.b) == (180, 190, 200)
        assert s_out is not None and (s_out.r, s_out.g, s_out.b) == (30, 60, 90)

        # Uncovered comparison edge (_compare_quick isNull, partial compare tile on right) falls back to primary side.
        win.preview.clear_comparison_buffers()
        win.preview.set_compare_mode("split")
        win.preview.display_comparison_detail(
            np.full((40, 40, 3), (240, 20, 10), dtype=np.uint8),
            DetailRequest(win.preview.view_generation, (fw, fh), (fw - 40, fh - 40, fw, fh), step=1),
        )
        left_uncovered = QPointF(ox + 50.0 * scale, oy + 50.0 * scale)
        s_uncov = win.preview.sample_displayed_pixel(left_uncovered)
        assert s_uncov is not None and s_uncov.side == "primary" and (s_uncov.r, s_uncov.g, s_uncov.b) == (180, 190, 200)
        win.preview.set_compare_mode("single")

        # SpotInteraction drag keeps _hover_pos tracking the live pointer without freezing at drag-start.
        from photocoach.spots import SpotRemoval
        win.preview.configure_photo((600, 400))
        win.preview.display(primary_quick)
        win.change_parameter("spots", (SpotRemoval("s1", target=(0.3, 0.4), source=(0.6, 0.4), radius=0.05),), sync=True)
        win.spots_editor.edit_on_photo.setChecked(True)
        spot_layer = win.spots_controller.layer
        s_pt = spot_layer.screen_point((0.3, 0.4))
        application.sendEvent(
            win.preview,
            QMouseEvent(QEvent.Type.MouseButtonPress, s_pt, win.preview.mapToGlobal(s_pt), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier),
        )
        drag_pt = s_pt + QPointF(30.0, 15.0)
        _send_hover(drag_pt)
        assert win.preview._hover_pos == drag_pt
        assert win.preview.hover_sample is not None
        application.sendEvent(
            win.preview,
            QMouseEvent(QEvent.Type.MouseButtonRelease, drag_pt, win.preview.mapToGlobal(drag_pt), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier),
        )
        win.spots_editor.edit_on_photo.setChecked(False)
        assert win.api_budget.attempts == 0
    finally:
        desktop.set_global_language("en") if hasattr(desktop, "set_global_language") else None
        from photocoach.i18n import set_global_language
        set_global_language("en")
        _close_test_window(application, win)


def test_hover_loupe_native_detail_layer_has_no_ieee754_off_by_one(application, monkeypatch):
    # Test exact pixel sampling on IEEE-754 sensitive layer spans (e.g. 100 and 567) without style dependencies.
    from photocoach.preview_view import ImageView

    view = ImageView()
    try:
        view.configure_photo((4000, 3000))
        view.display(np.full((300, 400, 3), 100, dtype=np.uint8))

        # Exact 100x100 native layer at offsets 29 and 57 where ((n / 100) * 100) < n in float64.
        view.resize(200, 200)
        view.show()
        application.processEvents()
        monkeypatch.setattr(view, "devicePixelRatioF", lambda: 1.0)
        view.set_zoom(1.0)
        view.center = (1050.0, 1050.0)
        req_100 = DetailRequest(view.view_generation, (4000, 3000), (1000, 1000, 1100, 1100), step=1)
        yy, xx = np.mgrid[1000:1100, 1000:1100]
        layer_100 = np.stack([(xx * 3) % 256, (yy * 5) % 256, np.full_like(xx, 99)], axis=2).astype(np.uint8)
        assert view.display_detail(layer_100, req_100)
        for off_x, off_y in ((29, 29), (57, 57), (29, 57), (58, 87)):
            pt = QPointF(view.width() / 2.0 + (1000 + off_x - view.center[0]), view.height() / 2.0 + (1000 + off_y - view.center[1]))
            sampled = view.sample_displayed_pixel(pt)
            assert sampled is not None
            assert (sampled.r, sampled.g, sampled.b) == tuple(int(c) for c in layer_100[off_y, off_x])

        # Exact 984x567 preview viewport matching styled 1280x800 geometry across DPR 1.0/1.5/2.0 & zoom 1.0/2.0.
        view.resize(984, 567)
        application.processEvents()
        for dpr in (1.0, 1.5, 2.0):
            monkeypatch.setattr(view, "devicePixelRatioF", lambda d=dpr: d)
            for target_zoom in (1.0, 2.0):
                view.set_zoom(target_zoom)
                req = view.detail_request()
                l, t, r, b = req.rect
                yy, xx = np.mgrid[t:b, l:r]
                detail_rgb = np.stack([(xx * 3) % 256, (yy * 5) % 256, np.full_like(xx, 99)], axis=2).astype(np.uint8)
                assert view.display_detail(detail_rgb, req)
                for frac in (0.4, 0.25, 0.75):
                    probe_pt = QPointF(view.width() * frac, view.height() * frac)
                    sampled = view.sample_displayed_pixel(probe_pt)
                    assert sampled is not None
                    sx, sy = view.source_at(probe_pt)
                    ex_ix = min(detail_rgb.shape[1] - 1, max(0, int(np.floor(sx)) - l))
                    ex_iy = min(detail_rgb.shape[0] - 1, max(0, int(np.floor(sy)) - t))
                    assert (sampled.r, sampled.g, sampled.b) == tuple(int(c) for c in detail_rgb[ex_iy, ex_ix])
    finally:
        view.close()
        view.deleteLater()
        application.processEvents()


def test_canvas_coach_roi_marquee_lifecycle_and_loupe_isolation(tmp_path):
    app, win = _create_open_window(tmp_path)
    try:
        from dataclasses import replace as dc_replace
        from photocoach.state import EditValues

        view = win.preview
        roi_events: list[object] = []
        mode_events: list[bool] = []
        view.coachRoiChanged.connect(roi_events.append)
        view.coachRoiModeChanged.connect(mode_events.append)

        # Enter ROI picking mode
        view.set_coach_roi_mode(True)
        assert view.selecting_coach_roi is True
        assert mode_events[-1] is True

        vrect = view.photo_viewport_rect()
        assert vrect.width() > 40 and vrect.height() > 40

        # Tiny 2x2 click/drag is ignored (< MIN_COACH_ROI_SPAN)
        tiny_start = QPoint(int(vrect.left() + vrect.width() * 0.50), int(vrect.top() + vrect.height() * 0.50))
        QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, tiny_start)
        QTest.mouseMove(view, QPoint(tiny_start.x() + 2, tiny_start.y() + 2))
        QTest.mouseRelease(
            view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(tiny_start.x() + 2, tiny_start.y() + 2)
        )
        app.processEvents()
        assert view.coach_roi is None

        # Re-arm (or keep armed) and perform meaningful drag to commit normalized ROI
        if not view.selecting_coach_roi:
            view.set_coach_roi_mode(True)
        p1 = QPoint(int(vrect.left() + vrect.width() * 0.25), int(vrect.top() + vrect.height() * 0.25))
        p2 = QPoint(int(vrect.left() + vrect.width() * 0.75), int(vrect.top() + vrect.height() * 0.75))
        QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p1)
        QTest.mouseMove(view, p2)
        QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, p2)
        app.processEvents()

        assert view.coach_roi is not None
        assert view.coach_roi == pytest.approx((0.25, 0.25, 0.75, 0.75), abs=0.05)
        assert view.selecting_coach_roi is False
        assert roi_events and roi_events[-1] == view.coach_roi

        # Rendered marquee draws cyan border on canvas; hold-before temporarily hides it without clearing coach_roi
        with_roi = _canvas_rgb_array(view)
        edge_y = int(vrect.top() + vrect.height() * 0.25)
        x_lo = int(vrect.left() + vrect.width() * 0.40)
        x_hi = int(vrect.left() + vrect.width() * 0.60)
        edge_band = with_roi[max(0, edge_y - 3) : min(with_roi.shape[0], edge_y + 4), x_lo:x_hi]
        assert np.any((edge_band[..., 2].astype(int) - edge_band[..., 0].astype(int)) > 20)

        view.set_hold_before(True)
        app.processEvents()
        held = _canvas_rgb_array(view)
        held_band = held[max(0, edge_y - 3) : min(held.shape[0], edge_y + 4), x_lo:x_hi]
        assert not np.any((held_band[..., 2].astype(int) - held_band[..., 0].astype(int)) > 20)
        assert view.coach_roi is not None
        view.set_hold_before(False)
        app.processEvents()

        # Loupe readout samples rendered layers cleanly without cyan marquee overlay bleed
        sample = view.sample_displayed_pixel(QPointF(float(vrect.left() + vrect.width() * 0.50), float(edge_y)))
        if sample is not None:
            assert abs(int(sample.b) - int(sample.r)) <= 6

        # FocusOut while idle preserves committed ROI
        QApplication.sendEvent(view, QEvent(QEvent.Type.FocusOut))
        app.processEvents()
        assert view.coach_roi is not None

        # Esc cancels picking mode first without clearing committed ROI; second Esc clears committed ROI
        view.set_coach_roi_mode(True)
        assert view.selecting_coach_roi is True
        QTest.keyClick(view, Qt.Key.Key_Escape)
        app.processEvents()
        assert view.selecting_coach_roi is False
        assert view.coach_roi is not None
        QTest.keyClick(view, Qt.Key.Key_Escape)
        app.processEvents()
        assert view.coach_roi is None

        # Lifecycle clearing on composition change, configure_photo, clear_photo, and neutral picker mode cancellation
        view.set_coach_roi((0.2, 0.2, 0.8, 0.8))
        assert view.coach_roi is not None
        default_comp = EditValues().composition
        view.set_composition(dc_replace(default_comp, crop=(0.05, 0.05, 0.95, 0.95)))
        assert view.coach_roi is None

        view.set_coach_roi((0.2, 0.2, 0.8, 0.8))
        view.set_coach_roi_mode(True)
        view.set_neutral_picker(True)
        assert view.selecting_coach_roi is False
        view.set_neutral_picker(False)

        view.configure_photo((1400, 900))
        assert view.coach_roi is None

        view.set_coach_roi((0.2, 0.2, 0.8, 0.8))
        view.clear_photo()
        assert view.coach_roi is None
    finally:
        _close_test_window(app, win)


def test_imageview_cached_rgb_channel_clipping_layers_split_hold_loupe_and_budget(application, monkeypatch):
    from photocoach.preview_view import MAX_COMBINED_DISPLAY_BYTES

    view = ImageView()
    view.resize(400, 300)
    view.configure_photo((400, 300))

    # Build a synthetic quick image with 4 distinct clipping regions + midtone center
    quick_px = np.full((300, 400, 3), 120, dtype=np.uint8)
    quick_px[:100, :100] = (255, 130, 60)      # R only clipped (top-left)
    quick_px[:100, 100:200] = (255, 255, 40)   # R+G clipped
    quick_px[:100, 200:300] = (40, 255, 255)   # G+B clipped
    quick_px[:100, 300:] = (255, 255, 255)     # R+G+B neutral ceiling (top-right)
    quick_px[200:, :100] = (0, 0, 0)           # all-0 black floor (bottom-left)
    quick_px[200:, 300:] = (50, 110, 255)      # B only clipped (bottom-right)
    view.display(quick_px)

    assert view.channel_clipping_mode == "off"
    with pytest.raises(ValueError):
        view.set_channel_clipping_mode("unknown")

    def grab_rgb() -> np.ndarray:
        target = QImage(view.width(), view.height(), QImage.Format.Format_RGB888)
        target.setDevicePixelRatio(1.0)
        view.render(target)
        arr = np.frombuffer(target.constBits(), dtype=np.uint8, count=target.height() * target.bytesPerLine())
        return arr.reshape(target.height(), target.bytesPerLine())[:, : target.width() * 3].reshape(
            target.height(), target.width(), 3
        ).copy()

    monkeypatch.setattr(view, "devicePixelRatioF", lambda: 1.0)
    view.actual_size()
    base_frame = grab_rgb()

    # Toggle RGB channel clipping ON (purely on cached QImages)
    view.set_channel_clipping_mode("rgb")
    assert view.channel_clipping_mode == "rgb"
    tinted_frame = grab_rgb()

    # Verify distinct channel colors vs untinted midtones
    # Midtone untouched
    np.testing.assert_array_equal(tinted_frame[150, 200], (120, 120, 120))
    # R-only vs R+G vs G+B vs R+G+B vs B-only vs Black floor all yield distinct blended pixels
    r_px = tuple(int(c) for c in tinted_frame[50, 50])
    rg_px = tuple(int(c) for c in tinted_frame[50, 150])
    gb_px = tuple(int(c) for c in tinted_frame[50, 250])
    all_w_px = tuple(int(c) for c in tinted_frame[50, 350])
    black_px = tuple(int(c) for c in tinted_frame[250, 50])
    b_px = tuple(int(c) for c in tinted_frame[250, 350])
    assert len({r_px, rg_px, gb_px, all_w_px, black_px, b_px}) == 6
    assert r_px[0] > r_px[1] > r_px[2]         # red dominance
    assert rg_px[0] > 230 and rg_px[1] > 200   # yellow tint
    assert gb_px[2] > 180 and gb_px[1] > 200   # cyan tint
    assert max(all_w_px) < 120                 # dark slate on pure white contrasts sharply
    assert black_px[2] > 150                   # blue black-floor tint
    assert b_px[2] > b_px[1] > b_px[0]         # blue highlight tint

    # Add an opaque 100% partial detail tile overlapping the R-only clipped corner: zero double-alpha seam!
    req = DetailRequest(view.view_generation, (400, 300), (0, 0, 120, 120), step=1)
    tile = np.full((120, 120, 3), (255, 130, 60), dtype=np.uint8)
    assert view.display_detail(tile, req) is True
    tile_frame = grab_rgb()
    assert tuple(int(c) for c in tile_frame[50, 50]) == r_px
    assert view.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES

    # Loupe reads untouched primary RGB even while channel clipping tint is visible
    sample = view.sample_displayed_pixel(QPointF(50.0, 50.0))
    assert sample is not None and (sample.r, sample.g, sample.b) == (255, 130, 60)

    # Split Wipe: left (Before) side omits tint, right (Edited) side paints tint
    comp_px = np.full((300, 400, 3), (255, 255, 255), dtype=np.uint8)
    view.display_comparison(comp_px)
    view.set_compare_mode("split")
    view.set_split_ratio(0.5)
    split_frame = grab_rgb()
    assert tuple(int(c) for c in split_frame[50, 50]) == (255, 255, 255)   # left Before untinted
    assert tuple(int(c) for c in split_frame[50, 350]) == all_w_px         # right Edited tinted

    # Hold Before hides channel clipping tint completely
    view.set_hold_before(True)
    held_frame = grab_rgb()
    assert tuple(int(c) for c in held_frame[50, 350]) == (255, 255, 255)
    view.set_hold_before(False)
    view.set_compare_mode("single")

    # Cache clears cleanly on configure_photo, clear_photo, and turning off
    assert len(view._channel_clip_cache) >= 1
    view.configure_photo((400, 300))
    assert len(view._channel_clip_cache) == 0
    view.display(quick_px)
    _ = grab_rgb()
    assert len(view._channel_clip_cache) >= 1
    view.clear_photo()
    assert len(view._channel_clip_cache) == 0
    view.display(quick_px)
    _ = grab_rgb()
    view.set_channel_clipping_mode("off")
    assert len(view._channel_clip_cache) == 0
    np.testing.assert_array_equal(grab_rgb(), base_frame)
    view.close()


def test_imageview_large_4k_detail_and_budget_pressure_cached_stride_channel_clipping(application, monkeypatch):
    from photocoach.preview_view import MAX_COMBINED_DISPLAY_BYTES

    view = ImageView()
    view.resize(400, 300)
    view.configure_photo((3840, 2160))
    monkeypatch.setattr(view, "devicePixelRatioF", lambda: 1.0)
    view.display(np.full((216, 384, 3), 120, dtype=np.uint8))

    # Full 4K (3840x2160 = 24.88 MB RGB888 -> 33.18 MB RGBA) fits within 36 MiB cap & 64 MiB combined budget
    view.actual_size()
    req_4k = DetailRequest(view.view_generation, (3840, 2160), (0, 0, 3840, 2160), step=1)
    tile_4k = np.full((2160, 3840, 3), (255, 130, 60), dtype=np.uint8)
    assert view.display_detail(tile_4k, req_4k) is True

    view.set_channel_clipping_mode("rgb")
    target = QImage(view.width(), view.height(), QImage.Format.Format_RGB888)
    target.setDevicePixelRatio(1.0)
    view.render(target)
    px = target.pixelColor(200, 150)
    # Must be tinted red (NOT untouched 255, 130, 60!), quick skipped by full_cover, and within 64 MiB
    assert px.red() > px.green() and px.green() < 120
    assert view.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES
    assert view._quick.cacheKey() not in {k[0] for k in view._channel_clip_cache}

    # Under tight combined budget pressure (~48 MiB primary + compare leaving ~16 MiB), overlay automatically
    # steps stride down, caches cleanly, and performs zero recomputation on subsequent paints.
    view.clear_photo()
    view.configure_photo((4000, 3000))
    view.display(np.full((300, 400, 3), 120, dtype=np.uint8))
    view.actual_size()
    # ~42 MiB detail layer + ~14 MiB compare layer = ~56 MiB retained, leaving ~8 MiB for overlay!
    big_tile = np.full((3000, 4000, 3), (255, 255, 40), dtype=np.uint8)  # 36 MB RGB888
    req_big = DetailRequest(view.view_generation, (4000, 3000), (0, 0, 4000, 3000), step=1)
    assert view.display_detail(big_tile, req_big) is True
    comp_big = np.full((2000, 3000, 3), 128, dtype=np.uint8)  # 18 MB RGB888
    view.display_comparison(comp_big)

    view.render(target)
    px2 = target.pixelColor(200, 150)
    assert px2.red() > 230 and px2.green() > 200 and px2.blue() > 35
    assert view.retained_display_bytes <= MAX_COMBINED_DISPLAY_BYTES
    assert len(view._channel_clip_cache) == 1

    # Second render hits _channel_clip_cache with zero recomputation
    import photocoach.preview_view as pv_mod
    monkeypatch.setattr(pv_mod, "clipping_overlay_rgba", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Cache miss!")))
    view.render(target)
    view.close()


