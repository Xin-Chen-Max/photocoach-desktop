"""Real Qt interactions for panel visibility, precision entry and live session context."""
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photocoach.app import MainWindow
from photocoach.settings import SettingsStore
from photocoach.theme import configure_appearance


def settle():
    for _ in range(5):
        QApplication.processEvents()


@pytest.fixture
def editor(tmp_path, qt_application_session, monkeypatch):
    configure_appearance(qt_application_session)
    w = MainWindow(settings_store=SettingsStore(tmp_path / "config.json"))
    monkeypatch.setattr(w, "request_preview", lambda *a, **k: None)
    monkeypatch.setattr(w, "request_detail", lambda *a, **k: None)
    w.resize(1280, 800)
    w.show()
    w.activateWindow()
    settle()
    w.store.activate(tmp_path / "Snow & sky 雪.NEF", "test-image")
    w._set_controls(True)
    w._sync_controls()
    w.preview.configure_photo((2400, 1600))
    w.preview.display(np.full((400, 600, 3), (48, 110, 204), dtype=np.uint8))
    w.store.mark_preview(w.store.current)
    settle()
    yield w
    w._close_approved = True
    w.close()
    w.deleteLater()
    settle()


def _panes(w):
    return w.editor_splitter.sizes(), w.workspace_splitter.sizes()


@pytest.mark.parametrize("expanded", [True, False])
def test_focus_returns_user_panel_widths_and_preserves_session(editor, expanded):
    w = editor
    w.coach_collapse.setChecked(not expanded)
    settle()
    if expanded:
        w.workspace_splitter.setSizes([880, 368])
    w.editor_splitter.setSizes([w.editor_splitter.width() - 360, 356])
    w.question.setText("Keep this draft")
    w.preview.setFocus()
    settle()
    state = w.store.current
    sizes = _panes(w)
    previous = w.preview.width()
    QTest.keyClick(w.preview, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    assert not w.focus_button.isChecked()
    QTest.keyClick(w.preview, Qt.Key.Key_F)
    settle()
    assert w.focus_button.isChecked() and w.preview.width() > previous + 300
    assert not w.tabs.isVisible() and not w.coach_panel.isVisible()
    w.preview.set_neutral_picker(True)
    QTest.keyClick(w.preview, Qt.Key.Key_Escape)
    assert not w.preview.picking_neutral and w.focus_button.isChecked()
    QTest.keyClick(w.preview, Qt.Key.Key_Escape)
    settle()
    assert w.tabs.isVisible() and w.coach_panel.isVisible() == expanded
    assert _panes(w) == sizes and w.preview.hasFocus()
    w.focus_button.click()
    w.set_language("zh")
    assert w.focus_button.text() == "恢复侧栏"
    w.home_button.click()
    QTest.keyClick(w.home.resume, Qt.Key.Key_F)
    assert w.home.isVisible() and w.focus_button.isChecked()
    w.home.resume.click()
    settle()
    assert w.focus_button.isChecked() and not w.tabs.isVisible()
    w.coach_collapse.click()
    settle()
    assert w.coach_panel.isVisible() and w.tabs.isVisible()
    assert w.editor_splitter.sizes()[1] == sizes[0][1]
    if expanded:
        assert _panes(w) == sizes
    assert w.store.current is state and not w.store.undo_stack
    assert w.question.text() == "Keep this draft" and not w.api_budget.attempts


def test_focus_navigation_and_shortcut_scope(editor):
    w = editor
    w.coach_collapse.setChecked(False)
    w.question.setFocus()
    QTest.keyClicks(w.question, "focus")
    assert w.question.text() == "focus" and not w.focus_button.isChecked()
    w.focus_button.click()
    w.resize(1500, 900)
    settle()
    assert w.preview.width() >= 1450
    w._locate_control("contrast")
    settle()
    assert w.adjustment_sliders["contrast"].hasFocus()
    assert w.tabs.isVisible() and not w.focus_button.isChecked()
    assert w.edit_scroll.horizontalScrollBar().maximum() == 0


@pytest.mark.parametrize("language", ["zh", "en"])
def test_compact_coach_shares_sidebar_without_forcing_resize_or_losing_edits(editor, language):
    w = editor
    w.set_language(language)
    w.filename.setText(w.store.current.source_path.name)
    w.exposure_slider.setValue(30)
    w.question.setText("Keep this question")
    current = w.store.current
    w.resize(1000, 700)
    settle()

    def _filename_ok():
        import sys
        if sys.platform == "darwin":
            return w.filename.text().endswith(".NEF") and w.filename.toolTip() == current.source_path.name
        return w.filename.text() == current.source_path.name

    assert w.tabs.isVisible() and _filename_ok()
    assert w.open_button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert w.batch_button.isVisible() and w.batch_button.accessibleName()
    tools = w.editor_splitter.sizes()[1]
    w.coach_collapse.click()
    settle()
    assert w.width() == 1000 and w.coach_panel.isVisible() and not w.tabs.isVisible()
    assert w.preview.width() > 550 and _filename_ok()
    assert w.coach_collapse.text() == ("返回编辑" if language == "zh" else "Back to edit")
    for part in w.photo_toolbar.parts:
        assert w.photo_toolbar.rect().contains(part.geometry())
    w.focus_button.click()
    settle()
    assert w.preview.width() > 950 and not w.coach_panel.isVisible()
    w.focus_button.click()
    settle()
    assert w.coach_panel.isVisible() and not w.tabs.isVisible()
    w.coach_dock_close_button.click()
    settle()
    assert w.tabs.isVisible() and w.editor_splitter.sizes()[1] == tools
    w.coach_collapse.click()
    w.resize(1280, 800)
    settle()
    assert w.coach_panel.isVisible() and w.tabs.isVisible()
    assert w.open_button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
    w.resize(1000, 700)
    settle()
    assert w.width() == 1000 and w.coach_panel.isVisible() and not w.tabs.isVisible()
    w._locate_control("vibrance")
    settle()
    assert w.tabs.isVisible() and not w.coach_panel.isVisible()
    assert w.adjustment_sliders["vibrance"].hasFocus()
    assert w.question.text() == "Keep this question" and w.store.current is current
    assert len(w.store.undo_stack) == 1 and not w.api_budget.attempts
    name = "DSC_0029 autumn afternoon near the old harbour" * 3 + ".NEF"
    w.filename.setText(name)
    settle()
    assert w.filename.text().startswith("DSC") and w.filename.text().endswith(".NEF")
    assert len(w.filename.text()) < len(name) and w.filename.toolTip() == name


def test_complete_canvas_hints_survive_narrow_footer_and_loupe(editor):
    w = editor
    w.coach_collapse.setChecked(False)
    for language in ("zh", "en"):
        w.set_language(language)
        for width in (1280, 1920):
            w.resize(width, 800)
            for hover in (False, True):
                w.loupe_label.setText("RGB 123 234 255 · L 99%")
                w.loupe_container.setVisible(hover)
                settle()
                hint = w.canvas_hint_label
                assert hint.text() and hint.toolTip().startswith(hint.text())
                assert hint.text().split(" · ")[-1] in hint.toolTip().split(" · ")
                assert hint.fontMetrics().horizontalAdvance(hint.text()) <= hint.width()
                assert w.focus_button.width() >= w.focus_button.sizeHint().width()


def test_section_markers_track_applied_values_and_language_not_wb_drafts(editor):
    w = editor
    assert all(section.adjusted.isHidden() for section in w._section_parameters)
    w.balance_sliders[0].setValue(20)
    assert w.color_section.adjusted.isHidden()
    w.apply_wb.click()
    w.exposure_slider.setValue(20)
    w.light_section.set_expanded(False)
    settle()
    assert w.light_section.adjusted.isVisible()
    assert w.light_section.toggle.accessibleDescription() == "Adjusted"
    assert w.color_section.adjusted.text() == "Adjusted"
    assert w.curve_section.adjusted.isHidden()
    w.set_language("zh")
    assert w.light_section.adjusted.text() == "已调整"
    w.undo()
    assert w.light_section.adjusted.isHidden() and not w.color_section.adjusted.isHidden()
    w.undo()
    assert w.color_section.adjusted.isHidden()
    w.redo()
    assert not w.color_section.adjusted.isHidden()


def test_click_numeric_value_commit_one_edit_then_undo_redo(editor):
    w = editor
    field = w.exposure_label.value
    assert not field.focusPolicy() & Qt.FocusPolicy.TabFocus
    QTest.mouseClick(field, Qt.MouseButton.LeftButton)
    assert field.hasFocus() and field.selectedText() == "0.00"
    assert w.exposure_label.limits.isVisible()
    QTest.keyClicks(field, "-0,35")
    assert w.store.current.exposure_ev == 0 and not w.store.undo_stack
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert field.text() == "-0.35 EV" and w.exposure_slider.hasFocus()
    assert not w.exposure_label.limits.isVisible()
    assert w.store.current.exposure_ev == -0.35 and len(w.store.undo_stack) == 1
    w.undo()
    assert w.store.current.exposure_ev == 0 and field.text() == "+0.00 EV"
    w.redo()
    assert w.store.current.exposure_ev == -0.35 and field.text() == "-0.35 EV"
    QTest.keyClick(w.exposure_slider, Qt.Key.Key_Right)
    assert w.store.current.exposure_ev == -0.34
    QTest.mouseDClick(w.exposure_slider, Qt.MouseButton.LeftButton)
    assert w.store.current.exposure_ev == 0


def test_undo_while_typing_only_changes_the_numeric_draft(editor):
    w = editor
    w.exposure_slider.setValue(30)
    current = w.store.current
    field = w.exposure_label.value
    field.begin_edit()
    QTest.keyClicks(field, "-0.42")
    QTest.keyClick(field, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert field.hasFocus() and field.text() != "-0.42"
    assert w.store.current is current and len(w.store.undo_stack) == 1
    QTest.keyClick(field, Qt.Key.Key_Escape)
    assert field.text() == "+0.30 EV"


def test_precision_input_rejects_invalid_and_cancels_stale_drafts(editor):
    w = editor
    slider = w.adjustment_sliders["contrast"]
    field = w.adjustment_labels["contrast"].value
    slider.setFocus()
    QTest.keyClick(slider, Qt.Key.Key_F2)
    assert field.hasFocus() and field.selectedText() == "0.00"
    for value in ("-1.01", "1.01", "0.225", "", "1e1", "NaN", "f", "1,2.0"):
        field.selectAll()
        QTest.keyClick(field, Qt.Key.Key_Backspace)
        QTest.keyClicks(field, value)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.hasFocus() and field.property("invalid")
        assert not w.store.undo_stack and not w.focus_button.isChecked()
    QTest.keyClick(field, Qt.Key.Key_Escape)
    assert slider.hasFocus() and field.text() == "0.00" and not field.property("invalid")
    QTest.keyClick(slider, Qt.Key.Key_Return)
    QTest.keyClicks(field, ".75")
    w.preview.setFocus()
    assert field.text() == "0.00" and not w.store.undo_stack
    field.begin_edit()
    QTest.keyClicks(field, ".65")
    w._sync_controls()
    assert not field.hasFocus() and field.text() == "0.00"
    field.begin_edit()
    QTest.keyClicks(field, ".55")
    w._set_controls(False)
    assert not field.isEnabled() and not w.store.undo_stack
    w._set_controls(True)
    assert field.isEnabled() and field.text() == "0.00"


def test_precision_color_tone_and_white_balance_drafts(editor):
    w = editor
    w.color_section.set_expanded(True)
    w.set_language("zh")
    settle()
    names = ["contrast", "highlights", "shadows", "whites", "blacks", "vibrance", "saturation"]
    for index, name in enumerate(names):
        slider = w.adjustment_sliders[name]
        label = w.adjustment_labels[name]
        assert label.value.slider is slider and "回车" in slider.accessibleDescription()
        assert "#cfd4da" in label.value.styleSheet()
        w.edit_scroll.ensureWidgetVisible(slider)
        slider.setFocus()
        QTest.keyClick(slider, Qt.Key.Key_F2)
        assert label.value.hasFocus() and label.value.accessibleName() == label.name.text()
        QTest.keyClicks(label.value, "0" if name == "saturation" else "1.00")
        QTest.keyClick(label.value, Qt.Key.Key_Return)
        assert "#a8d1ff" in label.value.styleSheet()
        assert len(w.store.undo_stack) == index + 1
        assert getattr(w.store.current, name) == (0 if name == "saturation" else 1)
    prior = w.store.current
    for index, text in enumerate(("−0.4", "+.2")):
        slider = w.balance_sliders[index]
        label = w.balance_labels[index]
        w.edit_scroll.ensureWidgetVisible(slider)
        slider.setFocus()
        QTest.keyClick(slider, Qt.Key.Key_Return)
        label.value.setText(text)
        QTest.keyClick(label.value, Qt.Key.Key_Enter)
        assert slider.value() == (-40, 20)[index]
    assert w.store.current is prior and w.wb_mode.currentIndex() == 1
    assert len(w.store.undo_stack) == len(names)
    w.apply_wb.click()
    assert w.store.current.raw_options.wb_mode == "custom"
    assert len(w.store.undo_stack) == len(names) + 1
    w.undo()
    assert w.store.current.raw_options == prior.raw_options


def test_resume_shows_only_current_filename_and_in_memory_preview(editor, tmp_path):
    w = editor
    state = w.store.current
    w.show_home()
    settle()
    row = w.home.resume
    assert row.caption.text() == state.source_path.name
    assert str(tmp_path) not in row.toolTip() and state.source_path.name in row.accessibleDescription()
    assert row.glyph.pixmap().toImage().pixelColor(10, 10).getRgb()[:3] == (48, 110, 204)
    assert not state.source_path.exists()
    w.set_language("zh")
    assert row.caption.text() == state.source_path.name and row.name.text() == "继续编辑"
    row.click()
    assert not row.caption.text() and not row.isVisible()
    assert state.source_path.name not in row.toolTip() and not w.api_budget.attempts
    w.store.set_exposure(0.25)
    w.show_home()
    assert row.caption.text() == state.source_path.name and row.detail.text() == "未保存"
    assert row.glyph.pixmap().deviceIndependentSize().width() == 22
    assert not w.ui_settings_store.recent_projects_path.exists()


def test_thumbnail_excludes_stale_backdrops_temporary_tiles_and_compare(editor):
    w = editor
    preview = w.preview
    thumb = preview.session_thumbnail()
    assert (thumb.width(), thumb.height()) == (168, 112)
    request = preview.detail_request()
    full = replace(request, rect=(0, 0, *preview.full_size))
    tile = replace(request, rect=(120, 120, 250, 230))
    red = np.full((80, 120, 3), (200, 10, 10), dtype=np.uint8)
    green = np.full((80, 120, 3), (0, 200, 0), dtype=np.uint8)
    preview.invalidate_edit()
    assert preview.session_thumbnail().isNull()
    assert preview.display_adjusting(red, full)
    assert preview.session_thumbnail().isNull()
    assert preview.display_detail(green, full)
    assert preview.session_thumbnail().pixelColor(40, 40).green() == 200
    preview.invalidate_edit()
    assert preview.display_detail(red, tile)
    assert preview.session_thumbnail().isNull()
    assert preview.display_backdrop(green, preview.full_size)
    assert preview.session_thumbnail().pixelColor(40, 40).green() == 200
    preview.display_comparison(red)
    assert preview.session_thumbnail().pixelColor(40, 40).green() == 200
    preview.setText("Loading")
    assert preview.session_thumbnail().isNull()


def test_resume_long_filename_keeps_extension_and_action_readable(editor, tmp_path):
    w = editor
    name = "a very long & quiet landscape " * 5 + "日出.ARW"
    w.store.activate(tmp_path / name, "long-name")
    w.store.mark_preview(w.store.current)
    w.resize(1000, 700)
    w.home.set_recent(tuple(tmp_path / f"{i}.photocoach" for i in range(3)))
    w.show_home()
    for language in ("en", "zh"):
        w.set_language(language)
        settle()
        row = w.home.resume
        assert len(row.caption.text()) < len(name) and row.caption.text().endswith(".ARW")
        assert name in row.accessibleDescription()
        assert row.name.text() == row.accessibleName()
        assert w.home.scroll.horizontalScrollBar().maximum() == 0
        assert w.home.scroll.verticalScrollBar().maximum() == 0


# Display units are intentionally independent of renderer units. Specifying all
# ticks here catches accidental /100 conversions and wrong defaults per control.
# key, minimum tick, maximum tick, reset tick, displayed decimals, optional suffix
_SLIDER_SPECS = [
    ("exposure_ev", -500, 500, 0, 2, " EV"),
    *((key, -100, 100, 0, 2, "") for key in ("contrast", "highlights", "shadows", "whites", "blacks", "vibrance")),
    ("saturation", 0, 200, 100, 2, ""),
    ("warmth", -200, 200, 0, 2, ""),
    ("tint", -400, 400, 0, 2, ""),
    *((f"lens.{key}", -100, 100, 0, 0, "") for key in ("distortion", "ca_red", "ca_blue")),
    ("lens.vignetting_ev", -200, 200, 0, 2, " EV"),
    *((f"detail.{key}", 0, 100, 0, 0, "") for key in ("sharpening", "masking", "chroma_nr", "luminance_nr")),
    ("mixer.hue", -30, 30, 0, 0, "°"),
    ("mixer.saturation", -100, 100, 0, 0, ""),
    ("mixer.lightness", -100, 100, 0, 0, ""),
    ("grading.hue", 0, 359, 0, 0, "°"),
    ("grading.saturation", 0, 100, 0, 0, "%"),
    ("grading.luminance", -100, 100, 0, 0, ""),
    ("grading.blend", 0, 100, 50, 0, "%"),
    ("grading.balance", -100, 100, 0, 0, ""),
    ("local.exposure_ev", -300, 300, 0, 2, " EV"),
    *((f"local.{key}", -100, 100, 0, 2, "") for key in ("highlights", "shadows", "warmth")),
    ("local.feather", 0, 100, 50, 0, "%"),
    ("local.angle", -90, 90, 0, 0, "°"),
    ("local.luma_min", 0, 100, 0, 0, "%"),
    ("local.luma_max", 0, 100, 100, 0, "%"),
    ("local.luma_feather", 0, 100, 15, 0, "%"),
    ("local.brush_size", 5, 350, 60, 1, "%"),
    ("local.brush_feather", 0, 100, 50, 0, "%"),
    ("spots.radius", 3, 150, 25, 1, "%"),
    ("spots.feather", 0, 100, 50, 0, "%"),
    ("spots.opacity", 0, 100, 100, 0, "%"),
]


def _reveal_parameter(w, key):
    from photocoach.edit_controls import SliderValueEdit
    from photocoach.gradients import BrushMask, BrushStroke, RadialGradient
    from photocoach.spots import SpotRemoval

    if key.startswith("local."):
        mask = (BrushMask("m", "Paint", strokes=(BrushStroke(((.45, .55),)),))
                if key.startswith("local.brush") else RadialGradient("m", "Mask", (.2, .2), (.8, .7)))
        w.change_parameter("local_gradients", (mask,), sync=True)
    if key.startswith("spots."):
        w.change_parameter("spots", (SpotRemoval("spot", (.6, .7), (.3, .4)),), sync=True)
    field, = (item for item in w.findChildren(SliderValueEdit) if item.slider.parameter == key)
    for section in w._section_parameters:
        section.set_expanded(section.isAncestorOf(field))
    w.color_mixer.toggle.setChecked(key.startswith("mixer."))
    w.color_grading.toggle.setChecked(key.startswith("grading."))
    settle()
    w.edit_scroll.ensureWidgetVisible(field)
    field.slider.setFocus()
    settle()
    assert field.isVisible() and field.slider.isVisible()
    return field


def _expected_change(values, key, tick):
    """Independent mapping from one UI tick to precisely one field in the edit."""
    group, _, attr = key.partition(".")
    if group == "mixer":
        axis = ("hue", "saturation", "lightness").index(attr)
        return replace(values, color_mixer=values.color_mixer.with_value(0, axis, tick))
    if group == "grading":
        grade = values.color_grading
        amount = tick if attr == "hue" else tick / 100
        if attr in ("balance", "blend"):
            grade = replace(grade, **{attr: amount})
        else:
            grade = replace(grade, shadows=replace(grade.shadows, **{attr: amount}))
        return replace(values, color_grading=grade)
    if group == "lens":
        amount = tick / 100 if attr == "vignetting_ev" else tick
        return replace(values, lens_corrections=replace(values.lens_corrections, **{attr: amount}))
    if group == "detail":
        return replace(values, detail=replace(values.detail, **{attr: tick}))
    if group == "local":
        amount = tick if attr == "angle" else tick / 100
        return replace(values, local_gradients=(replace(values.local_gradients[0], **{attr: amount}),))
    if group == "spots":
        amount = tick / (1000 if attr == "radius" else 100)
        return replace(values, spots=(replace(values.spots[0], **{attr: amount}),))
    return replace(values, **{key: tick / 100})


def test_slider_inventory_matches_numeric_specs(editor):
    from photocoach.edit_controls import EditSlider, SliderValueEdit
    sliders = editor.findChildren(EditSlider)
    fields = editor.findChildren(SliderValueEdit)
    assert len(sliders) == len(fields) == len(_SLIDER_SPECS) == 40
    assert set(sliders) == {field.slider for field in fields}
    assert {slider.parameter for slider in sliders} == {spec[0] for spec in _SLIDER_SPECS}


@pytest.mark.parametrize("key,low,high,default,decimals,unit", _SLIDER_SPECS, ids=[s[0] for s in _SLIDER_SPECS])
def test_slider_limits_precision_and_history(editor, key, low, high, default, decimals, unit):
    w = editor
    field = _reveal_parameter(w, key)
    slider = field.slider
    assert (slider.minimum(), slider.maximum(), slider.value(), slider.default_tick) == (low, high, default, default)
    assert field.text().endswith(unit) and "#cfd4da" in field.styleSheet()
    assert (field.decimals, field.unit) == (decimals, unit)
    start = w.store.current
    count = len(w.store.undo_stack)
    scale = 10 ** decimals
    QTest.keyClick(slider, Qt.Key.Key_F2)
    assert field.hasFocus() and field.selectedText() == f"{default / scale:.{decimals}f}"
    for raw in (str((low - 1) / scale), str((high + 1) / scale), "0." + "0" * decimals + "1", "12kg"):
        field.setText(raw)
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.hasFocus() and field.property("invalid") and field.selectedText() == raw
        assert slider.value() == default and w.store.current is start
    QTest.keyClick(field, Qt.Key.Key_Escape)
    for tick in (low, high):
        QTest.keyClick(slider, Qt.Key.Key_Return)
        field.setText(f"{tick / scale:.{decimals}f}{unit}".replace(".", ","))
        QTest.keyClick(field, Qt.Key.Key_Enter)
        assert slider.value() == tick and not field.property("invalid")
        assert not w.store.gesture_active
        if key in ("warmth", "tint", "local.brush_size", "local.brush_feather"):
            assert w.store.current is start and len(w.store.undo_stack) == count
            if key == "local.brush_size":
                assert w.local_gradients.brush_radius == tick / 1000
            if key == "local.brush_feather":
                assert w.local_gradients.brush_feather_value == tick / 100
        else:
            expected = _expected_change(start.values, key, tick)
            assert w.store.current.values == expected
            assert len(w.store.undo_stack) == count + int(tick != default)
            if tick != default:
                assert "#a8d1ff" in field.styleSheet()
                w.undo()
                assert w.store.current.values == start.values and slider.value() == default
                w.redo()
                assert w.store.current.values == expected and slider.value() == tick
        QTest.mouseDClick(slider, Qt.MouseButton.LeftButton)
        assert slider.value() == default and "#cfd4da" in field.styleSheet()
        assert w.store.current.values == start.values
        count = len(w.store.undo_stack)
        QTest.mouseDClick(slider, Qt.MouseButton.LeftButton)
        assert len(w.store.undo_stack) == count


def test_white_balance_draft_lifetime_and_explanation(editor, tmp_path):
    w = editor
    w.set_language("zh")
    w.wb_mode.setCurrentIndex(1)
    w.gains[0].setValue(1.125)
    assert "草稿" in w.wb_hint.text() and not w.store.undo_stack
    w.balance_sliders[0].setValue(40)
    w.balance_sliders[1].setValue(-10)
    draft = tuple(gain.value() for gain in w.gains)
    w.adjustment_sliders["contrast"].setValue(35)
    w.adjustment_sliders["contrast"].doubleClicked.emit()
    assert w.store.current.contrast == 0 and w.balance_sliders[0].value() == 40
    w.undo()
    w.redo()
    assert tuple(gain.value() for gain in w.gains) == draft and "草稿" in w.wb_hint.text()
    assert w.store.current.raw_options.wb_mode == "camera"
    w.balance_sliders[1].setValue(400)
    assert "超出" in w.wb_hint.text() and not w.apply_wb.isEnabled()
    w.set_language("en")
    assert "out of range" in w.wb_hint.text()
    w.change_wb()
    assert w.store.current.raw_options.wb_mode == "camera"
    w.balance_sliders[1].setValue(-10)
    assert w.apply_wb.isEnabled()
    w.apply_wb.click()
    assert w.store.current.raw_options.wb_gains == draft and "applied" in w.wb_hint.text()
    w.undo()
    assert w.store.current.raw_options.wb_mode == "camera" and w.balance_sliders[0].value() == 0
    w.balance_sliders[0].setValue(40)
    w.store.activate(tmp_path / "other.ARW", "new-photo")
    w._sync_controls(preserve_wb=True)
    assert w.balance_sliders[0].value() == 0 and w.wb_mode.currentIndex() == 0


def test_color_band_and_zone_switches_cancel_stale_values(editor):
    w = editor
    field = _reveal_parameter(w, "mixer.hue")
    field.begin_edit()
    QTest.keyClicks(field, "12")
    mixer = w.color_mixer
    previous = mixer.sliders[0].track_colors
    mixer.color.setCurrentIndex(5)
    assert not field.hasFocus() and field.text() == "+0°" and mixer.sliders[0].track_colors != previous
    field.begin_edit()
    QTest.keyClicks(field, "-14")
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert w.store.current.color_mixer.bands[5][0] == -14 and w.store.current.color_mixer.bands[0][0] == 0
    field = _reveal_parameter(w, "grading.hue")
    field.begin_edit()
    QTest.keyClicks(field, "210")
    grading = w.color_grading
    grading.select_zone("highlights")
    assert not field.hasFocus() and field.text() == "0°"
    w.set_language("zh")
    assert "蓝" in mixer.color.currentText()
    grading.sliders["hue"].setValue(220)
    assert "饱和度" in grading.hint.text() and w.store.current.color_grading.highlights.hue == 220
    grading.sliders["saturation"].setValue(30)
    assert "全部三个分区" in grading.hint.text()
    w.detail_editor.sliders["masking"].setValue(18)
    assert "先提高锐化" in w.detail_editor.note.text()
    w.set_language("en")
    assert "Raise Sharpening" in w.detail_editor.note.text()
    w.detail_editor.sliders["sharpening"].setValue(1)
    assert "100%" in w.detail_editor.note.text()


def test_luma_range_crossing_and_spot_tool_use_their_own_transactions(editor):
    w = editor
    field = _reveal_parameter(w, "local.luma_max")
    w.local_gradients.luma_min.setValue(65)
    before = w.store.current.values
    field.begin_edit()
    QTest.keyClicks(field, "35%")
    QTest.keyClick(field, Qt.Key.Key_Return)
    g = w.store.current.local_gradients[0]
    assert (g.luma_min, g.luma_max) == (.35, .35)
    assert w.local_gradients.luma_min_label.value.text() == "35%"
    w.undo()
    assert w.store.current.values == before
    w.spots_section.set_expanded(True)
    draft = w.spots_editor.labels["radius"].value
    settle()
    draft.begin_edit()
    QTest.keyClicks(draft, "4,2%")
    QTest.keyClick(draft, Qt.Key.Key_Enter)
    assert w.spots_editor.tool_radius == .042 and w.store.current.values == before
    for lang, word in (("zh", "半径"), ("en", "Radius")):
        w.set_language(lang)
        tip = w.local_gradients.brush_size.toolTip()
        assert word in tip and "6%" in tip


def _press_move(slider):
    from PySide6.QtWidgets import QStyle, QStyleOptionSlider
    opt = QStyleOptionSlider()
    slider.initStyleOption(opt)
    center = slider.style().subControlRect(
        QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, slider,
    ).center()
    slider.setFocus()
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=center)
    dest = slider.rect().center()
    dest.setX(slider.width() * (1 if center.x() > dest.x() else 3) // 4)
    QTest.mouseMove(slider, dest)
    assert slider.isSliderDown()
    return center


def _release_after_interrupt(slider, center):
    QTest.mouseMove(slider, center)
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=center)
    assert not slider.isSliderDown()


def test_real_mouse_sequence_esc_focus_loss_and_track_reset(editor):
    w = editor
    slider = w.exposure_slider
    w.change_parameter("exposure_ev", .753, sync=True)
    before = w.store.current.values
    center = _press_move(slider)
    assert w.store.current.values != before
    QTest.keyClick(slider, Qt.Key.Key_Escape)
    _release_after_interrupt(slider, center)
    assert w.store.current.values == before and len(w.store.undo_stack) == 1
    center = _press_move(slider)
    middle = w.store.current.values
    w.preview.setFocus()
    _release_after_interrupt(slider, center)
    assert w.store.current.values == middle and len(w.store.undo_stack) == 2
    assert not w.store.gesture_active
    w.undo()
    assert w.store.current.values == before
    # On a real double click Qt sends a regular press/release first.
    point = slider.rect().center()
    point.setX(slider.width() // 4)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseDClick(slider, Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=point)
    assert slider.value() == 0 and len(w.store.undo_stack) == 2
    w.undo()
    assert w.store.current.values == before


def test_track_click_drag_and_cancellation(editor):
    w = editor
    slider = w.exposure_slider
    left = slider.rect().center()
    left.setX(slider.width() // 4)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=left)
    QTest.keyClick(slider, Qt.Key.Key_Escape)
    assert not w.store.undo_stack
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=left)
    w.preview.setFocus()
    assert slider.value() == -slider.pageStep() and len(w.store.undo_stack) == 1
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=left)
    right = slider.rect().center()
    right.setX(3 * slider.width() // 4)
    QTest.mouseMove(slider, right)
    assert slider.isSliderDown() and slider.value() > 0 and w.store.gesture_active
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=right)
    assert len(w.store.undo_stack) == 2 and not w.store.gesture_active
    w.undo()
    assert slider.value() == -slider.pageStep()


@pytest.mark.parametrize("key", ["spots.radius", "spots.feather", "spots.opacity", "local.luma_min",
                                 "local.brush_size", "warmth", "tint"])
def test_interrupted_slider_restores_related_controls_and_tool_defaults(editor, key):
    w = editor
    slider = _reveal_parameter(w, key).slider
    if key == "local.luma_min":
        w.local_gradients.luma_max.setValue(55)
    if key == "tint":
        w.wb_mode.setCurrentIndex(1)
        w.gains[0].setValue(1.337)
    def snapshot():
        return (w.store.current.values, len(w.store.undo_stack),
                w.spots_editor.tool_radius, w.spots_editor.tool_feather, w.spots_editor.tool_opacity,
                w.wb_mode.currentIndex(), w.wb_hint.text(),
                tuple(widget.value() for widget in (*w.balance_sliders, *w.gains)),
                w.local_gradients.brush_radius, w.local_gradients.luma_max.value())
    start = snapshot()
    center = _press_move(slider)
    assert snapshot() != start
    if key == "local.luma_min":
        assert w.local_gradients.luma_max.value() > 55
    QTest.keyClick(slider, Qt.Key.Key_Escape)
    _release_after_interrupt(slider, center)
    assert not w.store.gesture_active and snapshot() == start


def test_wheel_over_edit_selectors_keeps_base_wb_and_tool_selection(editor):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QComboBox
    from photocoach.edit_controls import EditComboBox
    from photocoach.gradients import LinearGradient
    from photocoach.spots import SpotRemoval

    w = editor
    masks = tuple(LinearGradient(str(i), f"Mask {i}", (.15, .2), (.45, .75)) for i in range(2))
    spots = tuple(SpotRemoval(str(i), (.35 + i/4, .5), (.5, .3)) for i in range(2))
    w.change_parameter("local_gradients", masks, sync=True)
    w.change_parameter("spots", spots, sync=True)
    w.balance_sliders[0].setValue(25)
    state = w.store.current
    controls = w.edit_scroll.findChildren(QComboBox)
    assert len(controls) == 6 and all(isinstance(c, EditComboBox) for c in controls)
    for selector in controls:
        current = selector.currentIndex()
        assert selector.count() >= 2
        pos = selector.rect().center()
        event = QWheelEvent(QPointF(pos), QPointF(selector.mapToGlobal(pos)), QPoint(), QPoint(0, 120 if current else -120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False)
        QApplication.sendEvent(selector, event)
        assert not event.isAccepted() and selector.currentIndex() == current
        assert w.store.current is state and w.balance_sliders[0].value() == 25
    QTest.keyClick(w.color_mixer.color, Qt.Key.Key_Down)
    assert w.color_mixer.color.currentIndex() == 1


def test_changed_bands_and_no_effect_guidance_follow_the_edit(editor):
    w = editor
    mixer = w.color_mixer
    assert all(not mixer.color.itemIcon(i).isNull() for i in range(8))
    mixer.color.setCurrentIndex(5)
    mixer.sliders[1].setValue(30)
    mixer.color.setCurrentIndex(1)
    w.set_language("zh")
    assert "已调整" in mixer.color.itemText(5) and "已调整" not in mixer.color.itemText(1)
    w.set_language("en")
    assert "Adjusted" in mixer.color.itemText(5) and mixer.color.itemText(1) == "Orange"
    w.undo()
    assert mixer.color.itemText(5) == "Blue"
    _reveal_parameter(w, "local.exposure_ev")
    g = w.local_gradients
    assert "light or warmth" in g.range_hint.text()
    g.sliders["exposure_ev"].setValue(50)
    assert "Narrow" in g.range_hint.text()
    g.luma_min.setValue(30)
    assert "boundaries" in g.range_hint.text()
    g.enabled.click()
    assert "Enable" in g.range_hint.text()
    _reveal_parameter(w, "spots.opacity")
    w.spots_editor.sliders["opacity"].setValue(0)
    assert "Opacity" in w.spots_editor.hint.text()
    w.spots_editor.enabled.click()
    assert "Enable" in w.spots_editor.hint.text()


def test_pending_groove_click_precedes_undo_and_delayed_drag_is_one_edit(editor):
    w = editor
    slider = w.exposure_slider
    slider.setFocus()
    left = slider.rect().center()
    left.setX(slider.width() // 4)
    w.change_parameter("exposure_ev", .5, sync=True)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=left)
    QTest.keyClick(slider, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    settle()
    assert not slider._page.isActive()
    assert slider.value() == 50 and len(w.store.undo_stack) == len(w.store.redo_stack) == 1
    w.redo()
    assert slider.value() == 50 - slider.pageStep()
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=left)
    assert not slider._page.isActive()
    right = slider.rect().center()
    right.setX(3 * slider.width() // 4)
    QTest.mouseMove(slider, right)
    assert slider.isSliderDown()
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=right)
    assert len(w.store.undo_stack) == 3 and not w.store.gesture_active


def test_focus_loss_closes_an_edit_once(editor, monkeypatch):
    w = editor
    released = []
    monkeypatch.setattr(w.auto_schedule, "released", lambda: released.append(True))
    center = _press_move(w.exposure_slider)
    w.preview.setFocus()
    _release_after_interrupt(w.exposure_slider, center)
    assert released == [True]
    assert not w.store.gesture_active and len(w.store.undo_stack) == 1


@pytest.mark.parametrize("mode", ["handle", "groove"])
def test_ctrl_z_mid_mouse_drag_disarms_slider_and_preserves_redo(editor, mode):
    from PySide6.QtWidgets import QStyle, QStyleOptionSlider
    w = editor
    slider = w.exposure_slider
    slider.setFocus()
    if mode == "handle":
        opt = QStyleOptionSlider()
        slider.initStyleOption(opt)
        origin = slider.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, slider,
        ).center()
    else:
        origin = slider.rect().center()
        origin.setX(slider.width() // 4)
    dest = slider.rect().center()
    dest.setX(3 * slider.width() // 4)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=origin)
    QTest.mouseMove(slider, dest)
    assert slider.isSliderDown() and w.store.gesture_active
    dragged_ev = w.store.current.exposure_ev
    assert dragged_ev != 0.0

    QTest.keyClick(slider, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert not slider.isSliderDown() and not w.store.gesture_active
    assert w.store.current.exposure_ev == 0.0
    assert len(w.store.undo_stack) == 0 and len(w.store.redo_stack) == 1

    # Continued mouse moves before physical button release must not reopen edits or destroy redo.
    mid = slider.rect().center()
    mid.setX(slider.width() * 5 // 8)
    QTest.mouseMove(slider, mid)
    _release_after_interrupt(slider, origin)
    assert w.store.current.exposure_ev == 0.0
    assert len(w.store.undo_stack) == 0 and len(w.store.redo_stack) == 1

    w.redo()
    assert w.store.current.exposure_ev == dragged_ev
    assert len(w.store.undo_stack) == 1 and len(w.store.redo_stack) == 0

    # A fresh drag after the interrupted gesture must still work cleanly as one Undo step.
    origin2 = _press_move(slider)
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=origin2)
    assert not slider.isSliderDown() and not w.store.gesture_active
    assert len(w.store.undo_stack) == 2


def _key_event(slider, key, *, release=False, repeat=False):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent
    kind = QEvent.Type.KeyRelease if release else QEvent.Type.KeyPress
    QApplication.sendEvent(slider, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier, "", repeat))


def _hold_key(slider, key, count=4):
    _key_event(slider, key)
    for _ in range(count - 1):
        # Some platforms pair repeat presses with synthetic releases.
        _key_event(slider, key, release=True, repeat=True)
        _key_event(slider, key, repeat=True)


@pytest.mark.parametrize("key", [spec[0] for spec in _SLIDER_SPECS])
def test_held_arrow_groups_one_edit_and_esc_restores_the_previous_value(editor, key):
    w = editor
    slider = _reveal_parameter(w, key).slider
    direction = Qt.Key.Key_Left if slider.value() == slider.maximum() else Qt.Key.Key_Right
    step = -slider.singleStep() if direction == Qt.Key.Key_Left else slider.singleStep()
    draft = key in {"warmth", "tint", "local.brush_size", "local.brush_feather"}
    start = w.store.current.values
    original = slider.value()
    n = len(w.store.undo_stack)
    _hold_key(slider, direction)
    assert slider.value() == original + 4 * step
    QTest.keyClick(slider, Qt.Key.Key_Escape)
    _key_event(slider, direction, repeat=True)
    _key_event(slider, direction, release=True)
    assert slider.value() == original and w.store.current.values == start
    assert len(w.store.undo_stack) == n and not w.store.gesture_active
    _hold_key(slider, direction)
    _key_event(slider, direction, release=True)
    assert not slider.isSliderDown() and not w.store.gesture_active
    assert slider.value() == original + 4 * step
    assert len(w.store.undo_stack) == n + int(not draft)
    if draft:
        assert w.store.current.values == start
    else:
        after = w.store.current.values
        assert after == _expected_change(start, key, original + 4 * step)
        w.undo()
        assert slider.value() == original and w.store.current.values == start
        w.redo()
        assert w.store.current.values == after


def test_held_slider_key_boundaries_shortcuts_and_separate_presses(editor):
    w = editor
    slider = w.exposure_slider
    slider.setFocus()
    right, up = Qt.Key.Key_Right, Qt.Key.Key_PageUp
    for _ in range(3):
        QTest.keyClick(slider, right)
    assert slider.value() == 3 and len(w.store.undo_stack) == 3
    _hold_key(slider, up, count=2)
    w.preview.setFocus()
    assert slider.value() == 3 + 2 * slider.pageStep()
    assert not w.store.gesture_active and len(w.store.undo_stack) == 4
    slider.setFocus()
    _key_event(slider, up, repeat=True)
    _key_event(slider, up, release=True)
    assert len(w.store.undo_stack) == 4
    _hold_key(slider, right)
    QTest.keyClick(slider, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    _key_event(slider, right, repeat=True)
    _key_event(slider, right, release=True)
    assert slider.value() == 3 + 2 * slider.pageStep()
    assert not slider.isSliderDown() and not w.store.gesture_active
    assert len(w.store.undo_stack) == 4 and len(w.store.redo_stack) == 1
    slider.setValue(slider.maximum())
    w.compare.setChecked(True)
    before = w.store.current
    event_count = len(w.store.events)
    _hold_key(slider, right)
    _key_event(slider, right, release=True)
    assert w.store.current is before and before.compare_baseline
    assert len(w.store.events) == event_count and not w.store.gesture_active


def test_slider_value_edit_platform_tooltip_wording(editor, monkeypatch):
    from photocoach import platform_support

    field = editor.exposure_label.value
    slider = editor.exposure_slider

    monkeypatch.setattr(platform_support, "is_macos", lambda platform=None: False)
    editor.set_language("en")
    field.refresh_language("Exposure")
    assert "Enter" in field._hint and "Enter confirms." in field.toolTip()
    assert "F2" in slider.accessibleDescription() and "Return" not in slider.accessibleDescription()
    editor.set_language("zh")
    field.refresh_language("曝光")
    assert "回车" in field._hint and "F2" in slider.accessibleDescription() and "Return" not in slider.accessibleDescription()

    monkeypatch.setattr(platform_support, "is_macos", lambda platform=None: True)
    editor.set_language("en")
    field.refresh_language("Exposure")
    assert "Return" in field._hint and "Return confirms." in field.toolTip()
    assert "Return or F2" in slider.accessibleDescription()
    editor.set_language("zh")
    field.refresh_language("曝光")
    assert "回车" in field._hint and "Return 或 F2" in slider.accessibleDescription()
