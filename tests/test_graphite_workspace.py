"""Graphite layout/navigation must stay separate from edits and cloud requests."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import pytest
from PySide6.QtWidgets import QApplication
from photocoach.app import MainWindow
from photocoach.settings import SettingsStore


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    view = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(view, "request_preview", lambda: None)
    monkeypatch.setattr(view, "request_detail", lambda: None)
    view.store.activate(Path("synthetic.ARW"), "photo-a")
    view._set_controls(True)
    view.resize(1280, 800)
    view.show()
    app.processEvents()
    yield view
    view._close_approved = True
    view.close()
    view.deleteLater()
    app.processEvents()


def test_initial_groups_and_passive_navigation(window):
    assert window.light_section.toggle.isChecked()
    assert not window.color_section.toggle.isChecked()
    assert not window.curve_section.toggle.isChecked()
    assert not window.color_mixer.toggle.isChecked() and not window.advanced_wb.isChecked()
    state, events = window.store.current, list(window.store.events)
    for name in ("saturation", "rgb_curve", "color_mixer.blue", "white_balance", "exposure_ev", "composition"):
        window._locate_control(name)
        QApplication.processEvents()
        if name != "composition":
            target = (window.color_mixer.color if name.startswith("color_mixer") else
                      window.wb_mode if name == "white_balance" else
                      window.curve if name == "rgb_curve" else
                      window.exposure_slider if name == "exposure_ev" else window.adjustment_sliders[name])
            viewport = window.edit_scroll.viewport()
            assert viewport.rect().contains(target.mapTo(viewport, target.rect().center()))
    assert all(section.toggle.isChecked() for section in
               (window.light_section, window.color_section, window.curve_section))
    assert window.color_mixer.color.currentText() == "Blue"
    assert window.store.current is state and window.store.events == events
    assert window.api_budget.attempts == window.coach.calls == 0
    assert window.curve.isVisible() and window.color_mixer.color.isVisible()


def test_topbar_info_and_sidebar_width(window):
    app = QApplication.instance()
    for size in ((1280, 800), (1920, 1080)):
        window.resize(*size)
        for _ in range(4): app.processEvents()
        assert 320 <= window.tabs.width() <= 350
        for widget in (window.undo_button, window.redo_button, window.photo_info_button, window.composition_button):
            assert widget.isVisible()
    window.photo_info_button.click()
    assert window.photo_info.isVisible()
    window.photo_info.reject()
    assert not window.photo_info_button.isChecked()


@pytest.mark.parametrize("requested_width", [300, 380])
def test_coach_menu_and_height_inputs_survive_navigation(window, requested_width):
    app = QApplication.instance()
    assert not window.pause_coach.isVisible() and window.coach_panel.isHidden()
    assert window.coach_collapse.isVisible()
    photo_h_collapsed = window.preview.height()
    window.coach_collapse.click()
    app.processEvents()
    assert not window.pause_coach.isVisible() and window.coach_menu_button.isVisible()
    assert window.coach_panel.isVisible() and window.coach_dock_close_button.isVisible()
    assert window.preview.height() >= photo_h_collapsed - 44  # Side dock preserves photo height (at most toolbar wrap)
    header_rects = [widget.geometry() for widget in (window.coach_title_label, window.coach_menu_button, window.coach_dock_close_button)]
    assert all(not a.intersects(b) for i, a in enumerate(header_rects) for b in header_rects[i + 1:])
    selector_rects = [widget.geometry() for widget in (window.coach_selector, window.coach_summary)]
    assert not selector_rects[0].intersects(selector_rects[1])
    assert [a.text() for a in window.coach_menu_button.menu().actions()] == [
        "Edit goal", "Usage and diagnostics"]
    window.goal.setText("Natural light")
    window.question.setText("How does the curve work?")
    total = sum(window.workspace_splitter.sizes())
    window.workspace_splitter.setSizes([total - requested_width, requested_width])
    app.processEvents()
    width = window.coach_panel.width()
    height = window.coach_panel.height()
    for name in ("rgb_curve", "saturation", "exposure_ev"):
        window._locate_control(name)
        app.processEvents()
        assert window.coach_panel.width() == width
        assert window.coach_panel.height() == height
    window.coach_collapse.click(); window.coach_collapse.click()
    app.processEvents()
    assert abs(window.coach_panel.width() - width) <= 2
    assert window.goal.text() == "Natural light"
    assert window.question.text() == "How does the curve work?"
    window.coach_menu_button.menu().actions()[1].trigger()
    assert window.coach_details.isVisible() and (window.coach_mode.isVisible() if window.dev_mode else not window.coach_mode.isVisible())
    assert window.api_budget.attempts == window.coach.calls == 0


def test_darkroom_ui_polish_compare_group_save_model_and_empty_drop_target(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt, QMimeData, QUrl, QPointF
    from PySide6.QtGui import QDropEvent
    from photocoach import theme
    from photocoach.i18n import set_global_language

    app = QApplication.instance() or QApplication([])
    view = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(view, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(view, "request_detail", lambda *a, **k: None)
    opened_raw = []
    opened_proj = []
    monkeypatch.setattr(view, "open_raw", lambda p: opened_raw.append(Path(p)))
    monkeypatch.setattr(view, "open_project", lambda p: opened_proj.append(Path(p)))
    try:
        view.resize(1280, 800)
        view.show()
        app.processEvents()

        # 1. Higher contrast darkroom tokens & ParameterLabel styling
        assert theme.TEXT.lower() == "#f2f2f2"
        assert theme.MUTED.lower() == "#c8c8c8"
        assert "#cfd4da" in view.exposure_label.value.styleSheet()

        # 2. Labeled Compare group containing Before / After / Split / Hold only
        assert view.compare_group_label.text() == "Compare"
        assert view.compare.text() == "Before"
        assert view.edited_button.text() == "After"
        assert view.split_compare_button.text() == "Split"
        assert view.hold_before_button.text() == "Hold"
        for btn in (view.compare, view.compare_ref_button, view.edited_button, view.split_compare_button, view.hold_before_button):
            assert btn.parentWidget() is view.compare_group
        assert view.composition_button.parentWidget() is not view.compare_group

        # 3. Clarified Save model & unsaved badge
        assert view.save_project_button.text() == "Save project"
        assert view.export_button.text() == "Export image"
        assert not view.unsaved_label.isVisible()

        # 4. Collapsible right-side Coach dock (horizontal splitter)
        assert view.workspace_splitter.orientation() == Qt.Orientation.Horizontal
        assert view.coach_panel.isHidden()

        # The launcher uses the whole window. Editor controls stay out of the focus chain.
        assert view.home.isVisible() and not view.histogram.isVisible()
        assert "Sony .ARW" in view.home.formats.text() and "Nikon .NEF" in view.home.formats.text()
        assert view.home.project.detail.text() == ".photocoach"
        assert "read-only" in view.home.readonly.text().lower()

        # Drop a supported RAW, a project, and an unsupported file
        raw_file = tmp_path / "sample.ARW"
        raw_file.write_bytes(b"fake")
        proj_file = tmp_path / "edit.photocoach"
        proj_file.write_text("{}", encoding="utf-8")
        bad_file = tmp_path / "photo.jpg"
        bad_file.write_bytes(b"jpg")

        def _drop(file_path: Path):
            mime = QMimeData()
            mime.setUrls([QUrl.fromLocalFile(str(file_path))])
            evt = QDropEvent(QPointF(200, 200), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
            view.dropEvent(evt)

        _drop(raw_file)
        assert opened_raw == [raw_file]
        _drop(proj_file)
        assert opened_proj == [proj_file]
        _drop(bad_file)
        assert "Unsupported file" in view.status.text()

        # Activating a photo opens the editor. A dirty edit reveals the Unsaved pill and title marker.
        view.store.activate(raw_file, "photo-polish")
        view._set_controls(True)
        view.preview.configure_photo((800, 600))
        app.processEvents()
        assert view.home.isHidden() and view.histogram.isVisible()
        view.change_exposure(40)
        view._finish_gesture()
        app.processEvents()
        assert view.unsaved_label.isVisible()
        assert "Unsaved" in view.unsaved_label.text()
        assert "Unsaved" in view.windowTitle()
        assert "#a8d1ff" in view.exposure_label.value.styleSheet()

        # Bilingual ZH check
        view.set_language("zh")
        app.processEvents()
        assert view.save_project_button.text() == "保存工程"
        assert view.export_button.text() == "导出成片"
        assert "未保存" in view.unsaved_label.text()
        assert "未保存" in view.windowTitle()
        assert view.compare_group_label.text() == "对比"
        assert view.compare.text() == "原片"
        assert view.edited_button.text() == "修后"
        assert view.split_compare_button.text() == "分屏"
        assert view.split_compare_button.accessibleName() == "分屏对比"
        assert view.hold_before_button.text() == "按住"
        assert "只读" in view.home.open_raw.toolTip()
        assert "历史" in view.home.project.toolTip()

        # Empty-state window title follows active language
        view.store.current = None
        view._refresh_history()
        assert "单张照片编辑" in view.windowTitle()
        view.set_language("en")
        assert "Single-photo editor" in view.windowTitle()
    finally:
        set_global_language("en")
        view._render_timer.stop()
        view._stop_detail()
        view._close_approved = True
        view.close()
        view.deleteLater()
        app.processEvents()


def test_crop_straighten_entry_points_summary_and_undoable_reset(window):
    from photocoach.composition import Composition
    assert window.composition_button.text() == "Crop / Straighten"
    assert window.crop_section.toggle.text() == "Crop and straighten"
    assert window.crop_open_button.text() == "Crop and straighten…"
    assert not window.crop_section.toggle.isChecked() and window.crop_section.body.isHidden()
    assert window.crop_summary.text() == "Full frame · Angle +0.00°"
    assert window.crop_open_button.isEnabled() and not window.crop_reset_button.isEnabled()
    depth = len(window.store.undo_stack)
    window.crop_reset_button.click()  # Neutral: no history entry.
    assert len(window.store.undo_stack) == depth
    window.change_parameter("composition", Composition((.1, .2, .9, .8), -3.5), sync=True)
    assert window.crop_summary.text() == "Cropped 80% × 60% · Angle -3.50°"
    assert window.crop_reset_button.isEnabled()
    edited = window.store.current.composition
    window.reset_composition()
    assert window.store.current.composition == Composition()
    assert len(window.store.undo_stack) == depth + 2
    assert window.crop_summary.text() == "Full frame · Angle +0.00°" and not window.crop_reset_button.isEnabled()
    window.undo()
    assert window.store.current.composition == edited and window.crop_reset_button.isEnabled()
    window._set_controls(False)
    assert not window.crop_open_button.isEnabled() and not window.crop_reset_button.isEnabled()
    assert window.api_budget.attempts == window.coach.calls == 0


def test_edit_sections_toggle_without_horizontal_or_zoom_jitter(window):
    import numpy as np
    from PySide6.QtCore import Qt
    app = QApplication.instance()
    assert window.detail_editor.note.wordWrap()
    assert window.lens_editor.note.wordWrap()
    assert window.edit_scroll.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOn
    assert window.edit_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff

    window.preview.configure_photo((6000, 4000))
    window.preview.display(np.full((400, 600, 3), 120, dtype=np.uint8))
    sections = (
        window.light_section,
        window.crop_section,
        window.lens_section,
        window.detail_section,
        window.local_section,
        window.spots_section,
        window.color_section,
        window.curve_section,
    )
    for size in ((1280, 800), (1920, 1080)):
        window.resize(*size)
        for lang in ("en", "zh"):
            if (lang == "zh") != window.lang_button.isChecked():
                window.toggle_language()
            for _ in range(3):
                app.processEvents()
            baseline_vp_w = window.edit_scroll.viewport().width()
            baseline_splitter = window.editor_splitter.sizes()
            baseline_preview_size = window.preview.size()
            baseline_zoom = window.preview.zoom
            for section in sections:
                section.toggle.click()
                for _ in range(3):
                    app.processEvents()
                assert window.edit_scroll.viewport().width() == baseline_vp_w
                assert window.editor_splitter.sizes() == baseline_splitter
                assert window.preview.size() == baseline_preview_size
                assert abs(window.preview.zoom - baseline_zoom) < 1e-9
                section.toggle.click()
                for _ in range(3):
                    app.processEvents()
    if window.lang_button.isChecked():
        window.toggle_language()


def test_all_edit_sliders_support_double_click_reset_accessibility_and_focus_filter(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    import numpy as np
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    from photocoach.color_mixer import ColorMixer
    from photocoach.edit_controls import EditSlider
    from photocoach.gradients import RadialGradient
    from photocoach.i18n import set_global_language
    from photocoach.spots import SpotRemoval

    set_global_language("en")
    window = MainWindow()
    monkeypatch.setattr(window, "_allow_discard", lambda *a, **k: True)
    monkeypatch.setattr(
        window.engine,
        "detail",
        lambda st, req: (
            np.full((4, 6, 3), 120, dtype=np.uint8),
            0.001,
            {"visible_size": [6, 4], "photo_id": st.photo_id},
        ),
    )
    try:
        state = window.store.activate(Path("tests/fixtures/synthetic-reset.ARW"), "photo-reset")
        window.store.mark_preview(state)
        window._set_controls(True)
        window._show_metadata({"visible_size": [640, 480], "photo_id": "photo-reset"})
        window._render_timer.stop()

        sliders = window.findChildren(EditSlider)
        assert len(sliders) == 40
        assert all(s.receivers("2doubleClicked()") > 0 for s in sliders)
        assert all(bool(s.accessibleName().strip()) for s in sliders)
        assert all(bool(s.toolTip().strip()) for s in sliders)

        base_history = window.history_list.count()
        # Neutral double-click is a no-op with 0 extra history steps.
        window.exposure_slider.doubleClicked.emit()
        assert window.store.current.values.exposure_ev == 0.0
        assert window.history_list.count() == base_history

        # Non-neutral double-click while slider is held down clears gesture and resets in 1 Undo.
        window.exposure_slider.sliderPressed.emit()
        window.exposure_slider.setValue(int(round(0.75 * 100)))
        window.exposure_slider.sliderReleased.emit()
        after_edit = window.history_list.count()
        assert after_edit > base_history
        window.exposure_slider.setSliderDown(True)
        window._begin_parameter_gesture("exposure_ev")
        assert window.store.gesture_active
        window.exposure_slider.doubleClicked.emit()
        assert not window.exposure_slider.isSliderDown()
        assert not window.store.gesture_active
        assert abs(window.store.current.values.exposure_ev) < 1e-9
        after_reset = window.history_list.count()
        assert after_reset == after_edit + 1
        window.exposure_slider.doubleClicked.emit()
        assert window.history_list.count() == after_reset

        # Stale transaction guard when gesture_active=True without isSliderDown().
        window._begin_parameter_gesture("contrast")
        window.change_parameter("contrast", 0.35, sync=True)
        assert window.store.gesture_active
        window.adjustment_sliders["contrast"].doubleClicked.emit()
        assert not window.store.gesture_active
        assert window.store.current.values.contrast == 0.0

        for name, target_neutral in (("contrast", 0.0), ("saturation", 1.0)):
            slider = window.adjustment_sliders[name]
            slider.sliderPressed.emit()
            slider.setValue(35)
            slider.sliderReleased.emit()
            assert getattr(window.store.current.values, name) != target_neutral
            slider.doubleClicked.emit()
            assert getattr(window.store.current.values, name) == target_neutral

        # WB draft sliders reset passively to camera default without adding history.
        before_wb_hist = window.history_list.count()
        wb_default = window.balance_sliders[0].value()
        window.balance_sliders[0].setValue(wb_default + 20)
        window.balance_sliders[0].doubleClicked.emit()
        assert window.balance_sliders[0].value() == wb_default
        assert window.history_list.count() == before_wb_hist

        # Detail, Color Mixer, and Color Grading sliders reset cleanly.
        detail_s = window.detail_editor.sliders["masking"]
        detail_s.sliderPressed.emit()
        detail_s.setValue(45)
        detail_s.sliderReleased.emit()
        detail_s.doubleClicked.emit()
        assert window.store.current.values.detail.masking == 0.0

        mixer_s = window.color_mixer.sliders[0]
        mixer_s.sliderPressed.emit()
        mixer_s.setValue(25)
        mixer_s.sliderReleased.emit()
        assert not window.store.current.values.color_mixer.neutral
        mixer_s.doubleClicked.emit()
        assert mixer_s.value() == 0
        assert window.store.current.values.color_mixer == ColorMixer()

        grading_s = window.color_grading.sliders["balance"]
        grading_s.sliderPressed.emit()
        grading_s.setValue(30)
        grading_s.sliderReleased.emit()
        grading_s.doubleClicked.emit()
        assert window.store.current.values.color_grading.balance == 0.0

        blend_s = window.color_grading.sliders["blend"]
        blend_s.sliderPressed.emit()
        blend_s.setValue(80)
        blend_s.sliderReleased.emit()
        assert window.store.current.values.color_grading.blend != 0.5
        blend_s.doubleClicked.emit()
        assert window.store.current.values.color_grading.blend == 0.5

        # Gradient brush + radial non-zero defaults + real FocusOut cleanup + source_size=(0, 0) guard.
        window.local_gradients.brush_size.setValue(80)
        window.local_gradients.brush_size.doubleClicked.emit()
        assert window.local_gradients.brush_size.value() != 80

        grad = RadialGradient(
            id="g1",
            name="Mask 1",
            start=(0.2, 0.2),
            end=(0.8, 0.8),
            feather=0.25,
            luma_min=0.35,
            luma_max=0.75,
            luma_feather=0.40,
        )
        window.local_controller.change((grad,))
        app.processEvents()
        for slider, expected_val in (
            (window.local_gradients.feather, 0.5),
            (window.local_gradients.luma_min, 0.0),
            (window.local_gradients.luma_max, 1.0),
            (window.local_gradients.luma_feather, 0.15),
        ):
            slider.doubleClicked.emit()
            app.processEvents()
        lg = window.store.current.values.local_gradients[0]
        assert lg.feather == 0.5
        assert lg.luma_min == 0.0
        assert lg.luma_max == 1.0
        assert abs(lg.luma_feather - 0.15) < 1e-6

        mask_exp = window.local_gradients.sliders["exposure_ev"]
        mask_exp.sliderPressed.emit()
        mask_exp.setValue(80)
        mask_exp.sliderReleased.emit()
        assert window.store.current.values.local_gradients[0].exposure_ev != 0.0
        mask_exp.doubleClicked.emit()
        app.processEvents()
        assert window.store.current.values.local_gradients[0].exposure_ev == 0.0

        # Non-vacuous FocusOut test: active gesture on each luma slider is closed cleanly.
        for s in (
            window.local_gradients.luma_min,
            window.local_gradients.luma_max,
            window.local_gradients.luma_feather,
        ):
            window._begin_parameter_gesture("local_gradients")
            s.setSliderDown(True)
            assert window.store.gesture_active and s.isSliderDown()
            app.sendEvent(s, QFocusEvent(QEvent.Type.FocusOut))
            assert not s.isSliderDown()
            assert not window.store.gesture_active

        window.preview.source_size = (0, 0)
        window.local_controller.sync()

        # Unselected Spot resets passively; selected Spot resets to non-zero defaults with 1 Undo.
        window.spots_editor.sliders["opacity"].setValue(25)
        window.spots_editor.sliders["opacity"].doubleClicked.emit()
        assert window.spots_editor.sliders["opacity"].value() == 100

        spot = SpotRemoval(
            id="s1",
            target=(0.3, 0.3),
            source=(0.4, 0.4),
            radius=0.08,
            feather=0.2,
            opacity=0.4,
        )
        window.spots_controller.change((spot,))
        app.processEvents()
        hist_before_spot_reset = window.history_list.count()
        window.spots_editor.sliders["opacity"].doubleClicked.emit()
        app.processEvents()
        assert window.store.current.values.spots[0].opacity == 1.0
        assert window.history_list.count() == hist_before_spot_reset + 1
        window.spots_editor.sliders["feather"].doubleClicked.emit()
        window.spots_editor.sliders["radius"].doubleClicked.emit()
        app.processEvents()
        assert window.store.current.values.spots[0].feather == 0.5
        assert abs(window.store.current.values.spots[0].radius - 0.025) < 1e-6
    finally:
        import time
        from shiboken6 import isValid

        set_global_language("en")
        if isValid(window):
            window._render_timer.stop()
            deadline = time.monotonic() + 2.0
            while (window._active is not None or window._pending is not None) and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.005)
            window.close()
        if isValid(window):
            window.deleteLater()
        app.processEvents()


def test_bilingual_zh_chrome_histogram_crop_status_and_history_zero_jitter(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    import numpy as np
    from photocoach.i18n import set_global_language

    set_global_language("en")
    window = MainWindow()
    monkeypatch.setattr(window, "_allow_discard", lambda *a, **k: True)
    monkeypatch.setattr(
        window.engine,
        "detail",
        lambda st, req: (
            np.full((4, 6, 3), 120, dtype=np.uint8),
            0.001,
            {"visible_size": [6, 4], "photo_id": st.photo_id},
        ),
    )
    try:
        state = window.store.activate(Path("tests/fixtures/synthetic-i18n.ARW"), "photo-i18n")
        window.store.mark_preview(state)
        window._set_controls(True)
        window._show_metadata({"visible_size": [640, 480], "photo_id": "photo-i18n"})
        window._render_timer.stop()

        assert "Ready" in window.status.text()
        window.toggle_language()
        app.processEvents()
        assert "就绪" in window.status.text()
        window.toggle_language()
        app.processEvents()
        assert "Ready" in window.status.text()

        window.exposure_slider.sliderPressed.emit()
        window.exposure_slider.setValue(40)
        window.exposure_slider.sliderReleased.emit()
        window._render_timer.stop()
        sharp = window.detail_editor.sliders["sharpening"]
        sharp.sliderPressed.emit()
        sharp.setValue(30)
        sharp.sliderReleased.emit()
        window._render_timer.stop()
        cg_blend = window.color_grading.sliders["blend"]
        cg_blend.sliderPressed.emit()
        cg_blend.setValue(70)
        cg_blend.sliderReleased.emit()
        window._render_timer.stop()
        app.processEvents()

        window.resize(1280, 800)
        window.show()
        app.processEvents()

        en_hist_h = window.histogram.height()
        assert window.crop_summary.text() == "Full frame · Angle +0.00°"
        assert "Histogram" in window.histogram.title.text() or "Updating" in window.histogram.title.text()
        assert window.coach_response.more_button.text() == "Reply options"

        window.toggle_language()
        for _ in range(3):
            app.processEvents()

        assert window.histogram.height() == en_hist_h
        assert "Histogram" not in window.histogram.title.text()
        assert "Updating" not in window.histogram.title.text()
        assert "Full frame" not in window.crop_summary.text()
        assert "适应" in window.zoom_label.text()
        assert window.preview.zoom_text.startswith("Fit")
        assert window.preview.quality.isascii() and bool(window.preview.quality)
        assert any("\u4e00" <= ch <= "\u9fff" for ch in window.detail_label.text())
        if window.status.text():
            assert any("\u4e00" <= ch <= "\u9fff" for ch in window.status.text())
        assert any("\u4e00" <= ch <= "\u9fff" for ch in window.connection_label.text())
        from photocoach.edit_controls import EditSlider

        sliders = window.findChildren(EditSlider)
        assert all(
            any("\u4e00" <= ch <= "\u9fff" for ch in s.toolTip())
            for s in sliders
        ), [s.accessibleName() for s in sliders if not any("\u4e00" <= ch <= "\u9fff" for ch in s.toolTip())]
        assert "恢复默认" in window.spots_editor.sliders["opacity"].toolTip()
        assert "归零" not in window.spots_editor.sliders["opacity"].toolTip()
        history_texts = [
            window.history_list.item(i).text() for i in range(window.history_list.count())
        ]
        assert any("曝光" in item for item in history_texts), history_texts
        assert any("细节与降噪" in item for item in history_texts), history_texts
        assert any("色彩分级" in item for item in history_texts), history_texts
        assert (
            window.zoom_label.fontMetrics().horizontalAdvance(window.zoom_label.text())
            <= window.zoom_label.width()
        )

        baseline_vp_w = window.edit_scroll.viewport().width()
        window.detail_section.toggle.click()
        app.processEvents()
        assert window.edit_scroll.viewport().width() == baseline_vp_w
        window.detail_section.toggle.click()
        app.processEvents()

        window.toggle_language()
        for _ in range(3):
            app.processEvents()

        assert window.crop_summary.text() == "Full frame · Angle +0.00°"
        assert window.coach_response.more_button.text() == "Reply options"
    finally:
        import time
        from shiboken6 import isValid

        set_global_language("en")
        if isValid(window):
            window._render_timer.stop()
            deadline = time.monotonic() + 2.0
            while (window._active is not None or window._pending is not None) and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.005)
            window.close()
        if isValid(window):
            window.deleteLater()
        app.processEvents()


def test_shortcuts_help_dialog_panel_persistence_and_residual_bilingual_polish(
    monkeypatch, tmp_path
) -> None:
    import json
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence, QShortcut
    from PySide6.QtWidgets import QDialogButtonBox, QLabel, QPushButton
    from photocoach.api_coach import ApiConfig, ApiError, CoachRequest, ModelCheckError, ModelCheckResult
    from photocoach.app import Job
    from photocoach.budget import SessionBudget
    from photocoach.coach_ui import (
        ApiSettingsDialog,
        SendReviewDialog,
        budget_text,
        format_model_check_result,
        format_ui_error,
    )
    from photocoach.credentials import CredentialError
    from photocoach.i18n import set_global_language
    from photocoach.model_catalog import CatalogError
    from photocoach.settings import ApiSettings, SettingsError
    from photocoach.state import EDIT_PIPELINE_VERSION, EditValues
    from photocoach.theme import STYLE

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    store = SettingsStore(tmp_path / "PhotoCoach" / "settings.json")
    set_global_language("en")
    window = MainWindow(settings_store=store)
    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    window.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    window.set_language("en")
    monkeypatch.setattr(window, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(window, "request_detail", lambda *a, **k: None)
    try:
        state = window.store.activate(Path("synthetic.ARW"), "photo-r14")
        window._set_controls(True)
        window.resize(1280, 800)
        window.show()
        for _ in range(4):
            app.processEvents()

        # 1. Modeless ShortcutsHelpDialog from Editing help, More menu, and F1; bilingual live toggle.
        assert not window.shortcuts_dialog.isModal()
        assert not window.shortcuts_dialog.isVisible()
        window.help_button.click()
        app.processEvents()
        assert window.shortcuts_dialog.isVisible()
        from photocoach.platform_support import native_shortcut_text
        en_labels = "\n".join(lbl.text() for lbl in window.shortcuts_dialog.findChildren(QLabel))
        for token in ("Hold \\", "Ctrl+Z", "Ctrl+Shift+Z", "Space + Drag", "Left / Right arrows", "Arrows / Ctrl+Arrows", "Ctrl+Enter", "Delete", "Esc", "Double-click slider"):
            expected_token = native_shortcut_text(token)
            assert expected_token in en_labels, expected_token
        assert window.shortcuts_dialog.scroll.horizontalScrollBar().maximum() == 0

        for crop_btn in (window.composition_button, window.crop_open_button, window.crop_reset_button):
            assert crop_btn.accessibleName().strip() and crop_btn.toolTip().strip()

        window.shortcuts_dialog.hide()
        window.shortcuts_action.trigger()
        app.processEvents()
        assert window.shortcuts_dialog.isVisible()

        f1_shortcuts = [s for s in window.findChildren(QShortcut) if s.key() == QKeySequence("F1")]
        assert len(f1_shortcuts) == 1
        window.shortcuts_dialog.hide()
        f1_shortcuts[0].activated.emit()
        app.processEvents()
        assert window.shortcuts_dialog.isVisible()

        # Live EN -> ZH toggle updates dialog & fit_button & residual secondary controls.
        en_fit_adv = window.fit_button.fontMetrics().horizontalAdvance(window.fit_button.text())
        assert window.fit_button.width() >= max(44, en_fit_adv + 20)

        window.toggle_language()
        for _ in range(4):
            app.processEvents()

        zh_fit_adv = window.fit_button.fontMetrics().horizontalAdvance(window.fit_button.text())
        assert window.fit_button.text() == "适应窗口"
        assert window.fit_button.width() >= zh_fit_adv + 20
        assert window.shortcuts_dialog.windowTitle() == "暗房快捷键与编辑帮助"
        zh_labels = "\n".join(lbl.text() for lbl in window.shortcuts_dialog.findChildren(QLabel))
        assert "快捷键" in zh_labels or "适应窗口" in zh_labels
        assert [a.text() for a in window.more_button.menu().actions()] == [
            "预览与渲染详情…",
            "快捷键与编辑帮助…",
            "保存诊断报告…",
        ]
        assert window.photo_info.windowTitle() == "照片信息"
        assert window.preview_details.windowTitle() == "预览与渲染详情"
        assert window.wb_mode.itemText(0) == "相机默认"
        assert window.wb_form.labelForField(window.gains[0]).text() == "红通道 R"
        window.pick_wb.setChecked(True)
        assert window.pick_wb.text() == "取消白平衡吸管"
        window.pick_wb.setChecked(False)
        assert window.pick_wb.text() == "吸取中性灰白平衡"
        assert "恢复发送前确认" in window.restore_review_button.text()
        assert "Gemini" in window.text_probe_button.text() and "测试" in window.text_probe_button.text()
        assert "分析始终手动触发" in window.coach_details_info.text()

        # Loaded photo_info, preview_details, and coach_details runtime status all update cleanly in ZH & EN.
        window._show_metadata({"make": "Sony", "model": "A7C II", "visible_size": [6000, 4000], "iso": 100})
        window._record_render_details(Job("detail", 1, lambda: None, window.store.current), 0.125)
        assert "RAW 可见区域 6000 × 4000" in window.metadata_label.text()
        assert "状态 v" in window.version_label.text()
        assert "完整细节" in window.render_details.text()
        assert "工作线程耗时：125 ms" in window.render_details.text()

        window.api_settings = ApiSettings(ApiConfig(model="gpt-5-mini"), {}, key_source="saved")
        window.coach_mode.setCurrentIndex(1)
        window._update_coach_status()
        assert "已选本机保存密钥" in window.coach_connection.text()
        assert "发送前先审阅预览图" in window.coach_hint.text()
        assert "当前会话已请求" in window.coach_usage.text()
        assert "未知费用请求数" in window.coach_count.text()
        assert "参考模型列表" in window.coach_catalog_status.text()

        # Error / model-check formatters stay strictly Chinese in ZH without altering EN messages.
        assert "HTTP 403：" in format_ui_error(ModelCheckError(ApiError("authentication", http_status=403)))
        assert "模型查询成功（HTTP 200）" in format_model_check_result(ModelCheckResult(True))
        assert "连接设置保存失败" in format_ui_error(SettingsError("save"))
        from photocoach.platform_support import credential_store_name
        assert credential_store_name()[1] in format_ui_error(CredentialError("write"))
        assert "模型缓存保存失败" in format_ui_error(CatalogError())
        assert "单次预留金额" in format_ui_error(ValueError("reserve_usd must be positive and finite"))

        window.toggle_language()
        for _ in range(3):
            app.processEvents()
        assert "RAW visible area 6000 × 4000" in window.metadata_label.text()
        assert "Full detail" in window.render_details.text()
        assert "Saved key selected" in window.coach_connection.text()
        assert "HTTP 403:" in format_ui_error(ModelCheckError(ApiError("authentication", http_status=403)))
        window.toggle_language()
        for _ in range(3):
            app.processEvents()

        # ApiSettingsDialog & SendReviewDialog residual ZH checks.
        budget = SessionBudget(call_limit=5)
        assert "未知费用请求数" in budget_text(budget)
        api_dlg = ApiSettingsDialog(None, None, budget, settings_store=store)
        try:
            api_dlg.resize(660, 620)
            api_dlg.show()
            for _ in range(3):
                app.processEvents()
            assert api_dlg.windowTitle() == "AI 连接与接口设置"
            assert api_dlg.settings_scroll.horizontalScrollBar().maximum() == 0
            api_dlg.connection_details_button.click()
            api_dlg.advanced_button.click()
            app.processEvents()
            assert "隐藏连接详情" in api_dlg.connection_details_button.text()
            assert "隐藏高级费用设置" in api_dlg.advanced_button.text()
            assert "应用设置（不发请求）" in api_dlg.save_button.text()
            assert api_dlg.settings_scroll.horizontalScrollBar().maximum() == 0
        finally:
            api_dlg.reject()
            api_dlg.deleteLater()

        px = np.full((32, 48, 3), 90, dtype=np.uint8)
        req = CoachRequest(
            request_id="r14",
            photo_id=state.photo_id,
            session_id=state.session_id,
            state_version=state.revision,
            before_state_version=state.revision,
            pipeline_version=EDIT_PIPELINE_VERSION,
            goal="",
            question="",
            parameters=EditValues().to_dict(),
            before_parameters=EditValues().to_dict(),
            recent_operations=(),
            before_preview=px,
            current_preview=px,
        )
        send_dlg = SendReviewDialog(None, req, ApiConfig(model="gpt-5-mini"), budget)
        try:
            send_dlg.show()
            send_dlg.details_button.click()
            app.processEvents()
            assert "修图教练系统指令" in send_dlg.context.toPlainText()
            assert "未知费用请求数" in "\n".join(lbl.text() for lbl in send_dlg.details.findChildren(QLabel))
            assert send_dlg._before_title_label.isVisible()
            send_dlg.include_before.setChecked(False)
            app.processEvents()
            assert not send_dlg.before_label.isVisible()
            assert not send_dlg._before_title_label.isVisible()
        finally:
            send_dlg.reject()
            send_dlg.deleteLater()

        # 2. Panel state toggles persist into ui_preferences.json without touching StateStore or settings.json.
        assert not store.path.exists()
        assert window.store.current is state
        assert window.api_budget.attempts == 0
        window.light_section.toggle.click()
        window.detail_section.toggle.click()
        window.color_section.toggle.click()
        window.color_grading.toggle.click()
        app.processEvents()
        assert store.ui_preferences_path.exists()
        assert not store.path.exists()
        assert window.store.current is state
        saved_prefs = json.loads(store.ui_preferences_path.read_text(encoding="utf-8"))
        assert saved_prefs["panels"]["light"] is False
        assert saved_prefs["panels"]["detail"] is True
        assert saved_prefs["panels"]["color"] is True
        assert saved_prefs["panels"]["color_grading"] is True
    finally:
        set_global_language("en")
        window._close_approved = True
        window.close()
        assert not window.shortcuts_dialog.isVisible()
        window.deleteLater()
        app.processEvents()

    # Reopen MainWindow and verify panel states restore cleanly.
    window2 = MainWindow(settings_store=store)
    try:
        assert not window2.light_section.toggle.isChecked()
        assert window2.detail_section.toggle.isChecked()
        assert window2.color_section.toggle.isChecked()
        assert window2.color_grading.toggle.isChecked()
        assert not window2.curve_section.toggle.isChecked()
    finally:
        window2._close_approved = True
        window2.close()
        window2.deleteLater()
        app.processEvents()

    # Corrupt ui_preferences.json falls back cleanly to defaults without overwriting the file until user toggles.
    corrupt_bytes = b'{"schema_version":1,"panels":"corrupt"}'
    store.ui_preferences_path.write_bytes(corrupt_bytes)
    window3 = MainWindow(settings_store=store)
    try:
        assert window3.light_section.toggle.isChecked()
        assert not window3.detail_section.toggle.isChecked()
        assert store.ui_preferences_path.read_bytes() == corrupt_bytes
    finally:
        window3._close_approved = True
        window3.close()
        window3.deleteLater()
        app.processEvents()


def test_tab_order_accessible_names_and_focus_rings(monkeypatch, tmp_path) -> None:
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from photocoach.theme import STYLE

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()
    window.setStyleSheet(STYLE.replace("@assets@", assets_dir))
    monkeypatch.setattr(window, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(window, "request_detail", lambda *a, **k: None)
    try:
        window.store.activate(Path("synthetic.ARW"), "photo-tab-focus")
        window._set_controls(True)
        window.preview.configure_photo((800, 600))
        window.preview.display(np.full((300, 400, 3), 80, dtype=np.uint8))
        window.resize(1280, 800)
        window.show()
        for section in (
            window.light_section,
            window.crop_section,
            window.lens_section,
            window.detail_section,
            window.local_section,
            window.spots_section,
            window.color_section,
            window.curve_section,
        ):
            section.set_expanded(True)
        window.color_mixer.toggle.setChecked(True)
        window.color_grading.toggle.setChecked(True)
        window.wb_mode.setCurrentIndex(1)
        window.advanced_wb.setChecked(True)
        window.coach_collapse.setChecked(False)
        window.edit_goal_action.setChecked(True)
        for _ in range(4):
            app.processEvents()

        # edit_scroll never steals Tab focus; preview accepts keyboard focus directly.
        assert window.edit_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert window.preview.focusPolicy() == Qt.FocusPolicy.StrongFocus

        # Walk the focus chain from Home in visual order.
        chain = []
        cur = window.home_button
        seen = set()
        while id(cur) not in seen and len(chain) < 300:
            seen.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(window) and cur.isEnabled():
                chain.append(cur)
            cur = cur.nextInFocusChain()

        assert window.edit_scroll not in chain
        expected_prefixes = [
            window.home_button,
            window.open_button,
            window.save_project_button,
            window.batch_button,
            window.undo_button if window.undo_button.isEnabled() else None,
            window.redo_button if window.redo_button.isEnabled() else None,
            window.photo_info_button,
            window.lang_button,
            window.coach_collapse,
            window.export_button,
            window.more_button,
            window.fit_button,
            window.actual_size_button,
            window.zoom_preset_button,
            window.compare,
            window.edited_button,
            window.split_compare_button,
            window.hold_before_button,
            window.composition_button,
            window.clipping,
            window.preview,
            window.tabs.tabBar(),
            window.histogram.channel_clip_button,
            window.base_rendering,
            window.light_section.toggle,
            window.exposure_slider,
            window.adjustment_sliders["contrast"],
            window.adjustment_sliders["highlights"],
            window.adjustment_sliders["shadows"],
            window.adjustment_sliders["whites"],
            window.adjustment_sliders["blacks"],
            window.crop_section.toggle,
            window.crop_open_button,
            window.lens_section.toggle,
            window.lens_editor.sliders["distortion"],
            window.lens_editor.sliders["vignetting_ev"],
            window.lens_editor.sliders["ca_red"],
            window.lens_editor.sliders["ca_blue"],
            window.lens_editor.reset,
            window.detail_section.toggle,
            window.detail_editor.sliders["sharpening"],
            window.detail_editor.sliders["masking"],
            window.detail_editor.sliders["luminance_nr"],
            window.detail_editor.sliders["chroma_nr"],
            window.detail_editor.preset,
            window.detail_editor.reset,
        ]
        expected_ordered = [w for w in expected_prefixes if w is not None]
        positions = [chain.index(w) for w in expected_ordered]
        assert positions == sorted(positions), [w.accessibleName() or w.objectName() for w in expected_ordered]

        # Color section follows Local/Spots in exact visual order (WB -> Vibrance/Sat -> Mixer -> Grading -> Curve -> Footer -> Coach).
        tail_ordered = [
            window.local_section.toggle,
            window.local_gradients.list,
            window.local_gradients.new_shape,
            window.local_gradients.add,
            window.coach_light_menu_button,
            window.spots_section.toggle,
            window.spots_editor.edit_on_photo,
            window.spots_editor.mode_heal,
            window.spots_editor.mode_clone,
            *window.spots_editor.sliders.values(),
            window.color_section.toggle,
            window.wb_mode,
            window.balance_sliders[0],
            window.balance_sliders[1],
            window.advanced_wb,
            *window.gains,
            window.apply_wb,
            window.pick_wb,
            window.adjustment_sliders["vibrance"],
            window.adjustment_sliders["saturation"],
            window.color_mixer.toggle,
            window.color_mixer.color,
            *window.color_mixer.sliders,
            window.color_grading.toggle,
            window.color_grading.zone_buttons["shadows"],
            window.color_grading.zone_buttons["midtones"],
            window.color_grading.zone_buttons["highlights"],
            window.curve_section.toggle,
            window.curve,
            window.reset_curve_button,
            window.reset_button,
            window.help_button,
            window.coach_menu_button,
            window.coach_dock_close_button,
            window.coach_selector,
            window.coach_response.output,
            window.goal,
            window.question,
            window.analyze_button,
            window.coach_questions_button,
        ]
        tail_positions = [chain.index(w) for w in tail_ordered]
        assert tail_positions == sorted(tail_positions)
        assert tail_positions[0] > positions[-1]

        # History tab focus order: tabBar -> name_input -> save_button -> list_widget -> history_list.
        window.tabs.setCurrentIndex(1)
        app.processEvents()
        hist_chain = []
        cur = window.tabs.tabBar()
        seen_h = set()
        while id(cur) not in seen_h and len(hist_chain) < 50:
            seen_h.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(window) and cur.isEnabled():
                hist_chain.append(cur)
            cur = cur.nextInFocusChain()
        hist_ordered = [
            window.tabs.tabBar(),
            window.snapshots_panel.name_input,
            window.snapshots_panel.save_button,
            window.snapshots_panel.list_widget,
            window.history_list,
            window.coach_selector,
        ]
        assert [hist_chain.index(w) for w in hist_ordered] == sorted(hist_chain.index(w) for w in hist_ordered)
        window.tabs.setCurrentIndex(0)
        app.processEvents()

        # Traverse the visible canvas footer, then wrap from Coach to Home.
        window.preview.setFocus()
        app.processEvents()
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert app.focusWidget() is window.focus_button
        assert window.focus_button.accessibleName() == window.focus_button.text()
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert app.focusWidget() is window.tabs.tabBar()
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert app.focusWidget() is window.histogram.channel_clip_button
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert app.focusWidget() is window.base_rendering
        window.coach_questions_button.setFocus()
        app.processEvents()
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert app.focusWidget() is window.home_button
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert app.focusWidget() is window.open_button

        # Accessible names present on audited toolbar, Edit, History, and Coach controls.
        for ctrl in (
            window.preview,
            window.fit_button,
            window.actual_size_button,
            window.zoom_preset_button,
            window.compare,
            window.edited_button,
            window.split_compare_button,
            window.hold_before_button,
            window.composition_button,
            window.clipping,
            window.tabs,
            window.tabs.tabBar(),
            window.histogram,
            window.histogram.channel_clip_button,
            window.histogram.limits,
            window.wb_mode,
            *window.gains,
            window.color_mixer.color,
            window.curve,
            window.loupe_label,
            window.history_list,
            window.goal,
            window.question,
            window.coach_response.output,
        ):
            assert ctrl.accessibleName().strip(), ctrl

        # Custom QPainter widgets paint #79afff outer focus ring (0px geometry shift).
        for widget in (window.preview, window.curve, window.histogram.plot):
            window.edit_scroll.ensureWidgetVisible(widget) if widget is window.curve else None
            geom = widget.geometry()
            window.open_button.setFocus()
            app.processEvents()
            img_unfocused = widget.grab().toImage()
            widget.setFocus()
            app.processEvents()
            assert widget.hasFocus() and widget.geometry() == geom
            img_focused = widget.grab().toImage()
            px = img_focused.pixelColor(0, 0)
            px_un = img_unfocused.pixelColor(0, 0)
            assert (px.red(), px.green(), px.blue()) == (121, 175, 255)
            assert (px_un.red(), px_un.green(), px_un.blue()) != (121, 175, 255)

        # QSS focus states visually change pixels (including CoachOutput and QuestionInput) with 0px geometry jump.
        for widget in (
            window.light_section.toggle,
            window.export_button,
            window.tabs.tabBar(),
            window.histogram.channel_clip_button,
            window.coach_response.output,
            window.question,
        ):
            geom = widget.geometry()
            window.open_button.setFocus()
            app.processEvents()
            before_bytes = widget.grab().toImage().constBits().tobytes()
            widget.setFocus()
            app.processEvents()
            assert widget.geometry() == geom
            after_bytes = widget.grab().toImage().constBits().tobytes()
            assert before_bytes != after_bytes

        # ShortcutsHelpDialog keyboard scroll from close_button (Down/Up/PageDown/Home) + Esc + accessible names.
        from photocoach.theme import STYLE

        assert "QTableWidget:focus" in STYLE and "QToolButton:checked:focus" in STYLE
        window.help_button.click()
        app.processEvents()
        sh = window.shortcuts_dialog
        assert sh.isVisible() and sh.scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert sh.accessibleName().strip() and sh.close_button.accessibleName().strip()
        sh.resize(420, 320)
        sh.close_button.setFocus()
        app.processEvents()
        assert app.focusWidget() is sh.close_button
        bar = sh.scroll.verticalScrollBar()
        assert bar.maximum() > 0 and bar.value() == 0
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Down)
        down_val = bar.value()
        assert down_val > 0
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Up)
        assert bar.value() < down_val
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_PageDown)
        assert bar.value() > down_val
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Home)
        assert bar.value() == 0
        QTest.keyClick(app.focusWidget(), Qt.Key.Key_Escape)
        app.processEvents()
        assert not sh.isVisible()

        assert window.coach_details_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
        for lang in ("en", "zh"):
            window.set_language(lang)
            for dlg_ctrl in (
                window.composition_button, window.crop_open_button, window.crop_reset_button,
                window.photo_info, window.photo_info_close,
                window.preview_details, window.preview_details_close,
                window.coach_selection, window.coach_mode, window.coach_favorite,
                window.coach_connection_button, window.local_ai_button, window.coach_selection_close,
                window.coach_details, window.restore_review_button,
                window.style_memory_enabled, window.clear_style_memory_button,
                window.open_run_diagnostics_button, window.text_probe_button, window.coach_details_close,
                window.tabs, window.tabs.tabBar(),
                window.histogram, window.histogram.title, window.histogram.plot,
                window.histogram.channel_clip_button, window.histogram.limits,
                window.curve, window.curve.readout, window.reset_curve_button,
                window.snapshots_panel.name_input, window.snapshots_panel.list_widget,
                window.local_gradients.list, window.local_gradients.new_shape, window.local_gradients.name,
                window.spots_editor.list, *window.gains,
                window.coach_response.output, window.coach_response.changes_label,
            ):
                assert dlg_ctrl.accessibleName().strip(), (lang, dlg_ctrl)
                assert "&" not in getattr(dlg_ctrl, "text", lambda: "")().replace("&&", ""), (lang, dlg_ctrl)
        window.set_language("en")
        window.coach_selection.show()
        app.processEvents()
        sel_ordered = [
            window.coach_provider_picker,
            window.coach_model_picker,
            window.coach_favorite,
            window.coach_connection_button,
            window.local_ai_button,
            window.coach_selection_close,
        ]
        sel_chain = []
        cur = window.coach_provider_picker
        seen_sel = set()
        while id(cur) not in seen_sel and len(seen_sel) < 50:
            seen_sel.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(window.coach_selection) and cur in sel_ordered:
                sel_chain.append(cur)
            cur = cur.nextInFocusChain()
        assert sel_chain == sel_ordered
        window.coach_selection.hide()

        window.coach_details.show()
        window.text_probe_button.show()
        window.text_probe_button.setEnabled(True)
        app.processEvents()
        det_ordered = [
            window.restore_review_button,
            window.style_memory_enabled,
            window.clear_style_memory_button,
            window.open_run_diagnostics_button,
            window.text_probe_button,
            window.coach_details_close,
        ]
        det_chain = []
        cur = window.restore_review_button
        seen_det = set()
        while id(cur) not in seen_det and len(seen_det) < 60:
            seen_det.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(window.coach_details) and cur in det_ordered:
                det_chain.append(cur)
            cur = cur.nextInFocusChain()
        assert det_chain == det_ordered
        window.text_probe_button.hide()
        window.text_probe_button.setEnabled(False)
        window.coach_details.hide()
    finally:
        window._render_timer.stop()
        window._stop_detail()
        window._close_approved = True
        window.close()
        window.deleteLater()
        app.processEvents()


def test_curve_and_histogram_scope_accessibility_and_zero_jitter(monkeypatch, tmp_path) -> None:
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon, QPalette
    from PySide6.QtWidgets import QLabel
    from photocoach.histogram import histogram_from_pixels
    from photocoach.i18n import set_global_language
    from photocoach.theme import configure_appearance

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    prev_style = (app.style().objectName(), app.styleSheet(), QPalette(app.palette()), QIcon(app.windowIcon()))
    configure_appearance(app)
    window = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(window, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(window, "request_detail", lambda *a, **k: None)
    try:
        window.store.activate(Path("synthetic.ARW"), "photo-scope-a11y")
        window._set_controls(True)
        window.preview.configure_photo((800, 600))
        px = np.full((100, 100, 3), 128, dtype=np.uint8)
        px[:10, :] = (255, 160, 60)
        window.preview.display(px)
        window.histogram.display(histogram_from_pixels(px))
        window.curve_section.set_expanded(True)
        window.resize(1280, 800)
        window.show()
        for _ in range(4):
            app.processEvents()

        # HistogramPlot accepts click focus (for inspection) without stealing Tab order from channel_clip_button
        from photocoach.histogram import HistogramView

        fresh_hist = HistogramView(compact=True)
        assert "No photo" in fresh_hist.accessibleDescription()
        assert fresh_hist.plot.accessibleDescription() == fresh_hist.accessibleDescription()
        fresh_hist.deleteLater()

        assert window.histogram.plot.focusPolicy() == Qt.FocusPolicy.ClickFocus
        assert window.curve.focusPolicy() == Qt.FocusPolicy.StrongFocus

        hist_h_en = window.histogram.height()
        curve_geom_en = window.curve.geometry()
        window.curve.select_point(0)
        app.processEvents()
        assert window.curve.geometry() == curve_geom_en
        assert "Point · Input 0.000 / Output 0.000" == window.curve.readout.text()
        assert "2 points" in window.curve.accessibleDescription()
        assert "Histogram · Edited" in window.histogram.accessibleDescription()
        assert window.histogram.plot.accessibleDescription() == window.histogram.accessibleDescription()

        window.set_language("zh")
        app.processEvents()
        assert window.histogram.height() == hist_h_en
        assert window.curve.geometry() == curve_geom_en
        assert not window.photo_toolbar.two_rows
        assert window.edit_scroll.horizontalScrollBar().maximum() == 0
        assert "控制点 · 输入 0.000 / 输出 0.000" == window.curve.readout.text()
        assert "共 2 个控制点" in window.curve.accessibleDescription()
        assert "直方图 · 编辑效果" in window.histogram.accessibleDescription()
        assert "Insert / +" in window.curve.toolTip()
        assert "重置 RGB 曲线" == window.reset_curve_button.accessibleName()

        # ShortcutsHelpDialog renders new curve keyboard shortcuts in EN & ZH with zero bare & mnemonics
        for lang, marker in (("zh", "方向键（曲线）"), ("en", "[ / ] / Arrows (curve)")):
            window.set_language(lang)
            app.processEvents()
            texts = [lbl.text() for lbl in window.shortcuts_dialog.findChildren(QLabel)]
            assert any(marker in t for t in texts)
            assert all("&" not in t.replace("&&", "") for t in texts)
    finally:
        set_global_language("en")
        window._render_timer.stop()
        window._stop_detail()
        window._close_approved = True
        window.close()
        window.deleteLater()
        app.processEvents()
        app.setStyle(prev_style[0])
        app.setStyleSheet(prev_style[1])
        app.setPalette(prev_style[2])
        app.setWindowIcon(prev_style[3])


_R41_PRE_MUTATION_STATE: dict[str, object] = {}


def test_round41_offscreen_font_cache_and_style_isolation(monkeypatch, tmp_path) -> None:
    import os
    from PySide6.QtGui import QFont, QFontDatabase
    from photocoach.coach_view import CoachResponsePanel
    from photocoach.i18n import get_language, set_global_language
    from photocoach.theme import STYLE, configure_appearance

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    _R41_PRE_MUTATION_STATE.clear()
    _R41_PRE_MUTATION_STATE.update({
        "style": app.style().objectName() if app.style() is not None else "",
        "stylesheet": app.styleSheet(),
        "palette": app.palette(),
        "icon_key": app.windowIcon().cacheKey(),
        "font": QFont(app.font()),
        "lang": get_language(),
    })
    assets_dir = (Path(__file__).resolve().parents[1] / "src/photocoach/assets").as_posix()

    panel = CoachResponsePanel()
    window = MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(window, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(window, "request_detail", lambda *a, **k: None)
    try:
        panel.setStyleSheet(STYLE.replace("@assets@", assets_dir))
        configure_appearance(app)
        custom_font = QFont(app.font())
        custom_font.setPointSize(16)
        app.setFont(custom_font)
        set_global_language("zh")
        window.resize(1280, 800)
        window.show()
        assert not window.fit_button.isVisible()
        window.store.activate(Path("synthetic.ARW"), "photo-font-test")
        window._set_controls(True)
        assert window.fit_button.isVisible()
        for _ in range(4):
            app.processEvents()

        if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and Path("C:/Windows/Fonts/segoeui.ttf").is_file():
            assert "Segoe UI" in QFontDatabase.families()
            assert window.fit_button.fontMetrics().horizontalAdvance("Fit") < 24
        assert window.photo_toolbar.two_rows is False
        assert panel.trial.minimumSizeHint().width() <= 460
    finally:
        # Deliberately leave app styling, font, and global language mutated so conftest teardown is exercised.
        window._render_timer.stop()
        window._stop_detail()
        window._close_approved = True
        window.close()
        window.deleteLater()
        panel.trial.close()
        panel.reader.close()
        panel.close()
        panel.deleteLater()
        app.processEvents()


def test_round41_post_teardown_app_isolation_restored() -> None:
    from photocoach.i18n import get_language

    app = QApplication.instance() or QApplication([])
    assert get_language() == "en"
    assert "#3566a5" not in app.styleSheet()
    if _R41_PRE_MUTATION_STATE:
        assert (app.style().objectName() if app.style() is not None else "") == _R41_PRE_MUTATION_STATE["style"]
        assert app.styleSheet() == _R41_PRE_MUTATION_STATE["stylesheet"]
        assert app.palette() == _R41_PRE_MUTATION_STATE["palette"]
        assert app.windowIcon().cacheKey() == _R41_PRE_MUTATION_STATE["icon_key"]
        assert app.font() == _R41_PRE_MUTATION_STATE["font"]
        assert get_language() == _R41_PRE_MUTATION_STATE["lang"]
        _R41_PRE_MUTATION_STATE.clear()


def test_zh_home_avoids_orphan_wrap_and_keeps_single_row_editor_toolbar(tmp_path, monkeypatch) -> None:
    from PySide6.QtGui import QTextLayout
    from photocoach.theme import configure_appearance

    def _wrapped_lines(label) -> list[str]:
        width = max(1, label.contentsRect().width())
        lines: list[str] = []
        for para in label.text().split("\n"):
            layout = QTextLayout(para, label.font())
            layout.beginLayout()
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(width)
                lines.append(para[line.textStart():line.textStart() + line.textLength()])
            layout.endLayout()
        return lines

    app = QApplication.instance() or QApplication([])
    configure_appearance(app)
    view = MainWindow(settings_store=SettingsStore(tmp_path / "unused-empty-wrap.json"))
    try:
        view.resize(1280, 800)
        view.show()

        # EN baseline check
        view.set_language("en")
        for _ in range(5):
            app.processEvents()
        assert view.home.isVisible()
        assert "read-only" in view.home.readonly.text().lower()
        assert not view.photo_toolbar.isVisible()

        view.set_language("zh")
        for width, height in ((1920, 1080), (1000, 700), (1280, 800)):
            view.resize(width, height)
            for _ in range(5):
                app.processEvents()
            assert view.home.rect().contains(view.home.panel.geometry())
            assert _wrapped_lines(view.home.readonly) == ["原片只读，保存工程即可保留调整。"]
            assert _wrapped_lines(view.home.subtitle) == ["可直接拖入 RAW 照片或工程文件。"]
            assert view.home.open_raw.name.text() == "打开 RAW 照片"
            assert view.home.scroll.verticalScrollBar().maximum() == 0
        monkeypatch.setattr(view, "request_preview", lambda *a, **k: None)
        monkeypatch.setattr(view, "request_detail", lambda *a, **k: None)
        view.store.activate(Path("synthetic.ARW"), "photo-chinese-toolbar")
        view._set_controls(True)
        for _ in range(5):
            app.processEvents()
        assert view.photo_toolbar.isVisible() and not view.photo_toolbar.two_rows
        view.coach_collapse.setChecked(False)
        view.home_button.click()
        app.processEvents()
        assert view.home.resume.isVisible()
        assert _wrapped_lines(view.home.readonly) == ["原片只读，保存工程即可保留调整。"]
    finally:
        view._close_approved = True
        view.close()
        view.deleteLater()
        app.processEvents()
