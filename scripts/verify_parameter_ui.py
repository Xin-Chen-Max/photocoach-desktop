"""Native Windows real-RAW acceptance for every parameter case and slider wiring."""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photocoach.app import MainWindow, configure_appearance
from photocoach.color_grading import WHEEL_NAMES
from photocoach.edit_controls import EditSlider
from photocoach.imaging import RawOptions
from photocoach.project import read_project, snapshot_project, write_project
from photocoach.safe_io import sha256_file
from photocoach.settings import SettingsStore
from photocoach.white_balance import balance_gains
from verify_parameter_previews import parameter_cases


def pixels(image):
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[:, :image.width()*3].reshape(image.height(), image.width(), 3).copy()


def changed_key(before, after):
    keys = [f.name for f in fields(before) if getattr(before, f.name) != getattr(after, f.name)]
    return keys[0] if len(keys) == 1 else None


def slider_target(window, field, original, value):
    """Exercise the actual editor when a case is representable with a single slider."""
    if field == 'exposure_ev':
        return window.exposure_slider, round(value * 100)
    if field in window.adjustment_sliders:
        return window.adjustment_sliders[field], round(value * 100)
    if field == 'color_mixer':
        for color, band in enumerate(value.bands):
            for axis, amount in enumerate(band):
                if amount != original.bands[color][axis]:
                    window.color_mixer.color.setCurrentIndex(color)
                    return window.color_mixer.sliders[axis], round(amount)
    if field in ('detail', 'lens_corrections'):
        key = changed_key(original, value)
        if key:
            editor = window.detail_editor if field == 'detail' else window.lens_editor
            return editor.sliders[key], round(getattr(value, key) * (100 if key == 'vignetting_ev' else 1))
    if field == 'color_grading':
        editor = window.color_grading
        key = changed_key(original, value)
        if key in WHEEL_NAMES:
            editor.select_zone(key)
            original, value = getattr(original, key), getattr(value, key)
            key = changed_key(original, value)
        if key in editor.sliders:
            return editor.sliders[key], round(getattr(value, key) * (1 if key == 'hue' else 100))
    if field in ('local_gradients', 'spots') and len(original) == len(value) == 1:
        key = changed_key(original[0], value[0])
        if field == 'spots' and key in window.spots_editor.sliders:
            return window.spots_editor.sliders[key], round(getattr(value[0], key) * (1000 if key == 'radius' else 100))
        if field == 'local_gradients':
            editor = window.local_gradients
            if key in editor.sliders:
                return editor.sliders[key], round(getattr(value[0], key) * 100)
            if key in ('feather', 'angle', 'luma_min', 'luma_max', 'luma_feather'):
                return getattr(editor, key), round(getattr(value[0], key) * (1 if key == 'angle' else 100))
    return None, None


def verify_key_hold(window, idle, verify_frame):
    """Send Qt repeat events and check the settled native frame and history."""
    slider = window.exposure_slider
    store = window.store
    before = store.current.values
    count = len(store.undo_stack)

    def key_event(pressed=True, repeat=False):
        kind = QEvent.Type.KeyPress if pressed else QEvent.Type.KeyRelease
        QApplication.sendEvent(slider, QKeyEvent(kind, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier, "", repeat))

    for cancel in (True, False):
        key_event()
        for _ in range(11):
            key_event(False, True)
            key_event(True, True)
        assert store.gesture_active and store.current.exposure_ev == .12
        if cancel:
            QTest.keyClick(slider, Qt.Key.Key_Escape)
            key_event(True, True)  # physical key still held
        key_event(False)
        idle()
        assert not store.gesture_active and not slider.isSliderDown()
        assert len(store.undo_stack) == count + int(not cancel)
        verify_frame('held arrow: cancel' if cancel else 'held arrow: release')
        if not cancel:
            assert store.current.exposure_ev == .12
            window.undo()
            idle()
            verify_frame('held arrow: undo')
        assert store.current.values == before


def verify_drafts(window, idle, verify_frame):
    """The remaining four sliders affect drafts or the next stroke, not the current photo."""
    store = window.store
    baseline = store.current.values
    camera = pixels(window.preview._detail)
    reports = []
    for index, name in enumerate(('warmth', 'tint', 'red_gain', 'green_gain', 'blue_gain')):
        count = len(store.undo_stack)
        if index < 2:
            window.balance_sliders[index].setValue(25)
            gains = balance_gains(.25, 0) if index == 0 else balance_gains(0, .25)
            expected = tuple(round(g, 3) for g in gains)
        else:
            window.wb_mode.setCurrentIndex(1)
            window.gains[index - 2].setValue(1.25)
            expected = tuple(1.25 if channel == index - 2 else 1. for channel in range(3))
        assert store.current.values == baseline and len(store.undo_stack) == count, name
        assert np.array_equal(camera, pixels(window.preview._detail)), name
        window.apply_wb.click()
        idle()
        assert store.current.raw_options == RawOptions('custom', expected), name
        assert len(store.undo_stack) == count + 1, name
        verify_frame(name)
        assert not np.array_equal(camera, pixels(window.preview._detail)), name
        window.undo()
        idle()
        assert store.current.values == baseline, name
        verify_frame(name + ': undo')
        assert np.array_equal(camera, pixels(window.preview._detail)), name
        reports.append(name)

    editor = window.local_gradients
    editor.new_shape.setCurrentIndex(2)
    editor.add.click()
    editor.brush_size.setValue(82)
    editor.brush_feather.setValue(33)
    count = len(store.undo_stack)
    assert store.current.values == baseline
    center = window.preview.rect().center()
    QTest.mousePress(window.preview, Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseMove(window.preview, center + QPoint(30, 12))
    QTest.mouseRelease(window.preview, Qt.MouseButton.LeftButton, pos=center + QPoint(30, 12))
    editor.done.click()
    idle()
    stroke = store.current.local_gradients[0].strokes[0]
    assert (stroke.radius, stroke.feather) == (.082, .33)
    assert len(store.undo_stack) == count + 1
    editor.brush_size.setValue(60)
    editor.brush_feather.setValue(50)
    assert store.current.local_gradients[0].strokes == (stroke,)
    assert len(store.undo_stack) == count + 1
    window.undo()
    idle()
    assert store.current.values == baseline
    verify_frame('brush: undo')
    return reports + ['local.brush_size', 'local.brush_feather']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--screenshots-only', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = QApplication([])
    assert app.platformName() == 'windows', 'Native fonts required'
    configure_appearance(app)
    class NoCredentials:
        def read(self, *_):
            raise AssertionError('Credentials forbidden')
    window = MainWindow(settings_store=SettingsStore(args.output / 'unused.json'), credentials=NoCredentials())
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.network_pool.start = lambda *_: (_ for _ in ()).throw(AssertionError('No network'))
    window.resize(1280, 800)
    window.show()
    digest = sha256_file(args.source)
    rows = []
    def wait(predicate):
        end = time.monotonic() + 180
        while not predicate():
            app.processEvents()
            if time.monotonic() > end:
                raise TimeoutError(window.status.text())
            time.sleep(.002)
        app.processEvents()
    def idle():
        wait(lambda: not (window._active or window._pending or window._pending_detail
             or window._render_timer.isActive() or window._settle_timer.isActive() or window._detail_timer.isActive()))
    def verify_frame(label):
        assert window.preview.quality == 'Full detail', label
        request = window.preview.detail_request()
        expected = window.engine.detail(window.store.current, request)[0]
        assert np.array_equal(pixels(window.preview._detail), expected), label + ': displayed pixels'
        assert window.store.preview_revision == window.store.current.revision
    try:
        window.open_raw(args.source); idle()
        window.preview.actual_size(); idle()
        if not args.screenshots_only:
            verify_key_hold(window, idle, verify_frame)
            print('Checked held arrow, cancellation and one-step undo', flush=True)
        drafts = [] if args.screenshots_only else verify_drafts(window, idle, verify_frame)
        print(f'Checked {len(drafts)} drafts and tool settings', flush=True)
        for name, before, after in ([] if args.screenshots_only else parameter_cases()):
            window.store.apply_changes(before.fields().items())
            window._sync_controls(); window._after_edit(); idle()
            window.preview.actual_size(); idle()
            count = len(window.store.undo_stack)
            changed = [(field, getattr(after, field)) for field in after.fields() if getattr(after, field) != getattr(before, field)]
            slider = None
            if len(changed) == 1:
                field, value = changed[0]
                slider, target = slider_target(window, field, getattr(before, field), value)
            if slider is not None:
                assert slider.isEnabled() and slider.minimum() <= target <= slider.maximum(), name
                slider.setSliderDown(True); slider.setValue(target)
            elif name == 'camera_raw_detail_preset':
                window.detail_editor.preset.click()
            elif len(changed) == 1:
                field, value = changed[0]
                if field in ('base_rendering', 'composition'):
                    window.change_parameter(field, value, sync=True)
                else:
                    window._begin_parameter_gesture(field)
                    window.change_parameter(field, value)
            else:
                window.store.apply_changes(after.fields().items())
                window._sync_controls(); window._after_edit()
            if window.store.gesture_active:
                window._render_timer.stop()
                window.request_preview(interactive=True)
                wait(lambda: window._active is None and window._pending is None and window._pending_detail is None)
                assert window.preview.quality == 'Adjusting', name
                if slider is not None:
                    slider.setSliderDown(False)
                else:
                    window._finish_gesture()
            idle()
            assert window.store.current.values == after, name + ': parameter wiring'
            window.preview.actual_size(); idle()
            verify_frame(name)
            assert len(window.store.undo_stack) == count + 1, name + ': one undo'
            window.undo(); idle()
            assert window.store.current.values == before, name + ': undo values'
            verify_frame(name + ': undo')
            window.redo(); idle()
            assert window.store.current.values == after, name + ': redo values'
            verify_frame(name + ': redo')
            rows.append(dict(parameter=name, displayed_matches_native=True, undo_redo=True, widget=slider is not None,
                             slider=slider.parameter if slider is not None else None))
            if len(rows) % 20 == 0:
                print(f'Checked {len(rows)} native parameter cases', flush=True)
        covered = {row['slider'] for row in rows if row['widget']} | (set(drafts) - {'red_gain', 'green_gain', 'blue_gain'})
        if rows:
            assert len(covered) == 40 and covered == {s.parameter for s in window.findChildren(EditSlider)}
            project = args.output / 'parameter-review.photocoach'
            write_project(project, snapshot_project(window.store))
            restored = read_project(project)
            assert restored.current.values == window.store.current.values
            assert restored.undo_stack == window.store.undo_stack and not restored.redo_stack
        base = parameter_cases()[0][1]
        def capture(name):
            # Resizing/i18n and value-label changes can move the editor. Scroll
            # after layout settlement so the screenshot proves usable controls.
            app.processEvents()
            window.edit_scroll.ensureWidgetVisible(window.detail_editor, 0, 4)
            app.processEvents()
            viewport = window.edit_scroll.viewport()
            for widget in (window.detail_editor.sliders['sharpening'], window.detail_editor.reset):
                assert viewport.rect().contains(widget.mapTo(viewport, widget.rect().topLeft()))
                assert viewport.rect().contains(widget.mapTo(viewport, widget.rect().bottomRight()))
            assert window.grab().save(str(args.output / name))
        for language in ('en', 'zh'):
            window.set_language(language)
            for width, height in ((1280, 800), (1920, 1080)):
                window.resize(width, height)
                window.detail_section.toggle.setChecked(True)
                window.edit_scroll.ensureWidgetVisible(window.detail_editor)
                for native in (False, True):
                    window.store.apply_changes(base.fields().items())
                    window._sync_controls(); window._after_edit(); idle()
                    (window.preview.actual_size if native else window.preview.fit)(); idle()
                    prefix = f'{language}-{width}-' + ('100' if native else 'fit')
                    capture(prefix + '-off.png')
                    slider = window.detail_editor.sliders['sharpening']
                    slider.setSliderDown(True); slider.setValue(80)
                    window._render_timer.stop(); window.request_preview(interactive=True)
                    wait(lambda: window._active is None and window._pending is None)
                    capture(prefix + '-adjusting.png')
                    slider.setSliderDown(False); idle()
                    verify_frame(prefix)
                    capture(prefix + '-full.png')
        assert sha256_file(args.source) == digest
        report = dict(native_cases=rows, drafts=drafts, sliders_checked=len(covered),
                      screenshots=24, source_unchanged=True, project_reopened=bool(rows),
                      held_key_undo=not args.screenshots_only,
                      provider_calls=0, decode_count=window.engine.cache.decode_count)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(dict(native_cases=len(rows), source_unchanged=True, provider_calls=0)))
    finally:
        window._close_approved = True
        window.close(); idle()
        app.processEvents()


if __name__ == '__main__':
    main()
