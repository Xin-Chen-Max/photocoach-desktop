"""Composition geometry, persistence, asynchronous drafts and editor contracts."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import copy
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from photocoach.composition import Composition, canvas_size, crop_bounds, output_size, sample_composition
from photocoach.adjustments import render_edit, render_photo
from photocoach.preview import DetailRequest, render_region
from photocoach.state import StateStore, EditValues
from photocoach.project import snapshot_project, write_project, read_project, validate_project, upgrade_project
from photocoach.safe_io import sha256_file
from photocoach.imaging import quantize_srgb, DecodedPhoto, RawOptions
from photocoach.composition_ui import CompositionDialog
from photocoach.settings import SettingsStore
from photocoach import app as desktop


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def spin(application, predicate):
    deadline = time.monotonic()+8
    while not predicate():
        application.processEvents()
        assert time.monotonic() < deadline
        time.sleep(.002)
    application.processEvents()


@pytest.mark.parametrize("crop,angle", [((0,0,1,1),True), ((0,0,1,1),float("nan")),
    ((0,0,1,1),16), ((0,0,1,1),-16), ((0,0,1,1),"2"), ((0,0,.01,1),0),
    ((0,0,1,0),0), ((1,0,0,1),0), ((-1,0,1,1),0), ((0,0,True,1),0), ((0,0,1),0)])
def test_invalid_composition_is_rejected(crop, angle):
    with pytest.raises(ValueError): Composition(crop,angle)


def test_identity_and_native_crop_are_exact_read_only_slices():
    source = np.random.default_rng(1).random((100,150,3),dtype=np.float32)
    source.setflags(write=False)
    values = EditValues(exposure_ev=.6, shadows=.4, highlights=-.5)
    np.testing.assert_array_equal(render_photo(source, values), render_edit(source, values))
    comp = Composition((.2,.1,.8,.9))
    np.testing.assert_array_equal(sample_composition(source,comp), source[10:90,30:120])
    np.testing.assert_array_equal(render_photo(source,replace(values,composition=comp)),
                                  render_edit(source[10:90,30:120],values))
    with pytest.raises(ValueError):
        sample_composition(np.zeros((10,15,3),np.uint8),comp)


@pytest.mark.parametrize("angle", [-15,-4.25,0,5.5,15])
@pytest.mark.parametrize("size", [(153,100),(100,153)])
def test_native_roi_matches_full_export_for_each_geometry(angle,size):
    source = np.random.default_rng(2).random((size[1],size[0],3),dtype=np.float32)
    original = source.copy()
    source.setflags(write=False)
    values = EditValues(exposure_ev=.4,shadows=.5,highlights=-.6,contrast=.2,
                       composition=Composition((.1,.15,.93,.95),angle))
    rendered = render_photo(source,values)
    w,h = output_size(size,values.composition)
    assert rendered.shape == (h,w,3) and np.isfinite(rendered).all()
    rect=(3,5,w-4,h-6)
    roi=render_region(source,values,DetailRequest(0,(w,h),rect,1,size))
    np.testing.assert_array_equal(roi,quantize_srgb(rendered)[5:h-6,3:w-4])
    np.testing.assert_array_equal(source,original)


def test_clockwise_inverse_mapping_and_empty_corner_trimming():
    yy,xx=np.mgrid[:200,:300]
    source=np.stack((xx,yy,np.ones_like(xx)),axis=2).astype(np.float32)
    comp=Composition(angle=10)
    w,h=output_size((300,200),comp)
    assert w<300 and h<200
    image=sample_composition(source,comp)
    # Clockwise rotates a vertical source line right at the top: inverse source
    # x increases with output y, and inverse source y decreases with output x.
    assert image[-1,0,0]>image[0,0,0] and image[0,-1,1]<image[0,0,1]
    assert image[:,:,0].min()>0 and image[:,:,0].max()<299
    assert image[:,:,1].min()>0 and image[:,:,1].max()<199
    np.testing.assert_allclose(image[:,:,2],1,atol=1e-7)


def test_small_crop_preview_does_not_pretend_to_have_native_resolution():
    source=np.full((400,600,3),.18,np.float32)
    values=EditValues(composition=Composition((.4,.4,.6,.6)))
    result=render_photo(source,values,source_size=(6000,4000),max_edge=1600)
    assert result.shape==(80,120,3)  # 1/10 source density, not an upscaled 1200px crop


def make_store(tmp_path):
    source=tmp_path/"synthetic.ARW"
    source.write_bytes(b"test source - not a real RAW")
    store=StateStore()
    store.activate(source,sha256_file(source))
    return store


def test_composition_history_reset_roundtrip_and_strict_v2_upgrade(tmp_path):
    store=make_store(tmp_path)
    store.set_exposure(.4)
    old=snapshot_project(store)
    # Build the exact previous-v2 shape, including its history snapshots.
    def strip(value):
        if isinstance(value,dict):
            value.pop("compare_snapshot_id", None)
            value.pop("snapshots", None)
            if "white_balance" in value:
                value.pop("base_rendering")
                value.pop("composition")
                value.pop("color_mixer")
                value.pop("color_grading")
                value.pop("spots")
                value.pop("local_gradients")
                value.pop("lens_corrections")
                for name in ("whites", "blacks", "vibrance"): value.pop(name)
            for item in value.values(): strip(item)
        elif isinstance(value,list):
            for item in value: strip(item)
    strip(old)
    old["schema_version"]=2
    old["pipeline_version"]="phase1-sdr-srgb-v2"
    before=copy.deepcopy(old)
    upgraded=upgrade_project(old)
    validate_project(upgraded)
    assert old==before and upgraded["schema_version"]==15
    bad=copy.deepcopy(old)
    bad["state"]["parameters"]["composition"]={}
    with pytest.raises(ValueError): validate_project(bad)
    store.set_parameter("composition",Composition((.1,.2,.9,.95),3.5))
    committed=store.current.values
    assert len(store.undo_stack)==2
    store.undo()
    assert store.current.composition==Composition()
    store.redo()
    assert store.current.values==committed
    target=tmp_path/"edit.photocoach"
    write_project(target,snapshot_project(store))
    restored=read_project(target)
    assert restored.current.values==committed and restored.undo_stack==store.undo_stack
    restored.reset()
    assert restored.current.composition==Composition()
    assert sha256_file(store.current.source_path)==store.current.photo_id


def test_preview_baseline_export_geometry_and_ai_context(monkeypatch):
    engine=desktop.PreviewEngine()
    store=StateStore()
    store.activate(Path("synthetic.ARW"),"photo")
    before=store.current
    linear=np.random.default_rng(3).random((100,150,3),dtype=np.float32)
    photo=DecodedPhoto(linear,{"sha256":"photo","half_size":False,"output_size":[150,100],
                              "visible_size":[150,100]},RawOptions(),False,store.current.source_path)
    monkeypatch.setattr(engine,"photo",lambda *a:(photo,linear))
    monkeypatch.setattr(engine.cache,"get",lambda *a,**kw:photo)
    comp=Composition((.1,.1,.9,.9),4)
    store.set_parameter("composition",comp)
    store.set_exposure(.4)
    edited=engine.render(store.current)[0]
    store.set_compare(True)
    baseline=engine.render(store.current)[0]
    assert edited.shape==baseline.shape and not np.array_equal(edited,baseline)
    request=engine.coach_request(store.current,before,store.events,"How is this crop?")
    assert request.parameters["composition"]==comp.to_dict()
    assert request.before_parameters["composition"]==Composition().to_dict()
    assert request.before_preview.shape!=request.current_preview.shape
    np.testing.assert_array_equal(request.current_preview,edited)


def test_dialog_drafts_aspect_drag_angle_and_cancel(application):
    values=EditValues()
    dialog=CompositionDialog(None,np.full((200,300,3),.2,np.float32),(6000,4000),values)
    dialog.show()
    spin(application,lambda:dialog.apply_button.isEnabled())
    box=dialog.canvas.crop_rect()
    QTest.mousePress(dialog.canvas,Qt.MouseButton.LeftButton,pos=box.topLeft().toPoint())
    QTest.mouseMove(dialog.canvas,(box.topLeft()+QPoint(45,30)).toPoint())
    QTest.mouseRelease(dialog.canvas,Qt.MouseButton.LeftButton)
    assert dialog.composition.crop[0]>0 and dialog.composition.crop[1]>0
    dialog.ratio.setCurrentText("1:1")
    w,h=output_size((6000,4000),dialog.composition)
    assert abs(w-h)<=2
    dialog.angle.setValue(4.25)
    assert not dialog.apply_button.isEnabled()
    spin(application,lambda:dialog.apply_button.isEnabled())
    assert dialog.composition.angle==4.25
    dialog.reject()
    assert dialog.result()==QDialog.DialogCode.Rejected and values==EditValues()
    dialog.deleteLater()


def test_dialog_only_latest_angle_and_safe_close(application,monkeypatch):
    import threading
    from photocoach import composition_ui as ui
    started,release=threading.Event(),threading.Event()
    real=ui.render_photo
    angles=[]
    def render(linear,values,**kwargs):
        angles.append(values.composition.angle)
        if len(angles)==1:
            started.set()
            assert release.wait(5)
        return real(linear,values,**kwargs)
    monkeypatch.setattr(ui,"render_photo",render)
    dialog=CompositionDialog(None,np.ones((20,30,3),np.float32),(300,200),EditValues())
    dialog.show()
    try:
        spin(application,started.is_set)
        dialog.angle.setValue(1)
        dialog.angle.setValue(5)
    finally:
        release.set()
    spin(application,lambda:dialog.apply_button.isEnabled())
    assert dialog._rendered_angle==5 and angles==[0,5]
    dialog.reject()
    dialog.deleteLater()


@pytest.mark.parametrize("accept",[False,True])
def test_apply_commits_once_cancel_is_inert_and_no_cloud(application,tmp_path,monkeypatch,accept):
    window=desktop.MainWindow(settings_store=SettingsStore(tmp_path/"settings.json"))
    window.store=make_store(tmp_path)
    window._set_controls(True)
    window.preview.configure_photo((6000,4000))
    window.preview.display(np.zeros((100,150,3),np.uint8))
    window.store.set_compare(True)
    start=window.store.current
    comp=Composition((.1,.2,.9,.95),2)
    class FakeDialog:
        composition=comp
        def __init__(self,*args): pass
        def exec(self): return QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected
        def deleteLater(self): pass
    monkeypatch.setattr(desktop,"CompositionDialog",FakeDialog)
    monkeypatch.setattr(window,"request_preview",lambda:None)
    window._edit_composition((np.zeros((20,30,3),np.float32),(6000,4000)),start)
    if accept:
        assert window.store.current.composition==comp and len(window.store.undo_stack)==1
        assert not window.store.current.compare_baseline
        assert window.preview.full_size==output_size((6000,4000),comp)
        window.undo()
        assert window.store.current.composition==Composition()
        window.redo()
        assert window.store.current.composition==comp
    else:
        assert window.store.current==start and not window.store.undo_stack
    assert window.api_budget.attempts==window.coach.calls==0
    window._render_timer.stop()
    window._stop_detail()
    window._close_approved=True
    window.close()
    window.deleteLater()


def test_preparation_failure_recovers_controls_and_stale_dialog_does_not_open(application,tmp_path,monkeypatch):
    window=desktop.MainWindow(settings_store=SettingsStore(tmp_path/"settings.json"))
    window.store=make_store(tmp_path)
    window._set_controls(True)
    snapshot=window.store.current
    def fail(state): raise RuntimeError("Synthetic decode failure")
    monkeypatch.setattr(window.engine,"composition_input",fail)
    monkeypatch.setattr(desktop,"CompositionDialog",lambda *a:pytest.fail("No stale/failed dialog"))
    window.open_composition()
    assert window._exporting and not window.composition_button.isEnabled()
    spin(application,lambda:window._active is None)
    assert not window._exporting and window.composition_button.isEnabled()
    assert "Synthetic decode failure" in window.output_status.text()
    window.store.set_exposure(.2)
    window._edit_composition(None,snapshot)
    window._close_approved=True
    window.close()
    window.deleteLater()


def test_cancel_waits_safely_for_running_draft(application,monkeypatch):
    import threading
    from photocoach import composition_ui as ui
    started,release=threading.Event(),threading.Event()
    def render(*args,**kwargs):
        started.set()
        assert release.wait(5)
        return np.zeros((20,30,3),np.float32)
    monkeypatch.setattr(ui,"render_photo",render)
    dialog=CompositionDialog(None,np.zeros((20,30,3),np.float32),(300,200),EditValues())
    dialog.show()
    try:
        spin(application,started.is_set)
        dialog.reject()
        assert dialog.isVisible() and not dialog.isEnabled()
    finally:
        release.set()
    spin(application,lambda:not dialog.isVisible())
    assert dialog.result()==QDialog.DialogCode.Rejected and dialog._worker is None
    dialog.deleteLater()


def test_composition_dialog_bilingual_localization_and_accessible_names(application):
    from photocoach.i18n import get_language, set_global_language

    prev_lang = get_language()
    try:
        set_global_language("en")
        values = EditValues(composition=Composition((0.1, 0.15, 0.9, 0.85), 2.5))
        dialog = CompositionDialog(
            None,
            np.full((120, 180, 3), 0.25, np.float32),
            (600, 400),
            values,
            lang="en",
        )
        dialog.show()
        try:
            spin(application, lambda: dialog.apply_button.isEnabled())
            assert dialog.windowTitle() == "Crop and straighten"
            assert [dialog.ratio.itemText(i) for i in range(2)] == ["Free", "Original"]
            assert [dialog.ratio.itemText(i) for i in range(2, dialog.ratio.count())] == [
                "3:2", "4:3", "1:1", "16:9", "2:3", "3:4", "9:16"
            ]
            assert dialog.apply_button.text() == "Apply"
            assert dialog.cancel_button.text() == "Cancel"
            assert dialog.reset_button.text() == "Reset crop and angle"
            assert dialog.info.text().startswith("Output: ")
            assert "pixels" in dialog.info.text()
            interactive = (
                dialog,
                dialog.canvas,
                dialog.ratio,
                dialog.angle,
                dialog.reset_button,
                dialog.cancel_button,
                dialog.apply_button,
            )
            for ctrl in interactive:
                assert ctrl.accessibleName().strip()
            for text in (
                dialog.windowTitle(),
                dialog.instruction_label.text(),
                dialog.aspect_label.text(),
                dialog.angle_label.text(),
                dialog.note_label.text(),
                dialog.apply_button.text(),
                dialog.cancel_button.text(),
                dialog.reset_button.text(),
            ):
                assert "&" not in text

            gen_before = dialog._generation
            crop_before = dialog.canvas.crop
            angle_before = dialog.angle.value()

            dialog.set_language("zh")
            application.processEvents()
            assert dialog._generation == gen_before
            assert dialog.canvas.crop == crop_before
            assert dialog.angle.value() == angle_before
            assert dialog.windowTitle() == "裁剪与拉直"
            assert [dialog.ratio.itemText(i) for i in range(2)] == ["自由", "原始比例"]
            assert [dialog.ratio.itemText(i) for i in range(2, dialog.ratio.count())] == [
                "3:2", "4:3", "1:1", "16:9", "2:3", "3:4", "9:16"
            ]
            assert dialog.aspect_label.text() == "比例"
            assert dialog.angle_label.text() == "拉直"
            assert dialog.apply_button.text() == "应用"
            assert dialog.cancel_button.text() == "取消"
            assert dialog.reset_button.text() == "重置裁剪与角度"
            assert dialog.info.text().startswith("输出尺寸：")
            assert "像素" in dialog.info.text()
            for ctrl in interactive:
                assert ctrl.accessibleName().strip()
                assert not ctrl.accessibleName().isascii()

            dialog._last_error = "decode timeout"
            dialog._update_info()
            assert dialog.info.text() == "预览生成失败：decode timeout"
            dialog.set_language("en")
            assert dialog.info.text() == "Preview failed: decode timeout"
            dialog._last_error = None
            dialog._update_info()
            assert dialog.info.text().startswith("Output: ")
        finally:
            if dialog.isVisible():
                dialog.reject()
            dialog.deleteLater()
            application.processEvents()
    finally:
        set_global_language(prev_lang)


def test_composition_dialog_focus_ring_and_tab_chain(application):
    dialog = CompositionDialog(
        None,
        np.full((100, 150, 3), 0.3, np.float32),
        (600, 400),
        EditValues(),
        lang="en",
    )
    dialog.show()
    spin(application, lambda: dialog.apply_button.isEnabled())
    try:
        assert dialog.canvas.focusPolicy() == Qt.FocusPolicy.StrongFocus
        assert dialog.apply_button.objectName() == "exportAction"
        # Initial focus lands on the canvas once the first preview finishes.
        assert dialog.canvas.hasFocus()
        assert not dialog.reset_button.autoDefault()
        assert not dialog.cancel_button.autoDefault()
        assert not dialog.apply_button.autoDefault()

        dialog.ratio.setFocus()
        application.processEvents()
        geom = dialog.canvas.geometry()
        unfocused = dialog.canvas.grab().toImage().pixelColor(0, 0)
        assert (unfocused.red(), unfocused.green(), unfocused.blue()) == (56, 56, 56)

        dialog.canvas.setFocus()
        application.processEvents()
        assert dialog.canvas.hasFocus()
        assert dialog.canvas.geometry() == geom
        focused = dialog.canvas.grab().toImage().pixelColor(0, 0)
        assert (focused.red(), focused.green(), focused.blue()) == (121, 175, 255)

        expected = [
            dialog.canvas,
            dialog.ratio,
            dialog.angle,
            dialog.reset_button,
            dialog.cancel_button,
            dialog.apply_button,
        ]
        chain = []
        cur = dialog.canvas
        seen = set()
        while id(cur) not in seen and len(seen) < 40:
            seen.add(id(cur))
            if cur in expected:
                chain.append(cur)
            cur = cur.nextInFocusChain()
        assert chain == expected

        dialog.ratio.setFocus()
        application.processEvents()
        box = dialog.canvas.image_rect()
        QTest.mouseClick(dialog.canvas, Qt.MouseButton.LeftButton, pos=box.center().toPoint())
        application.processEvents()
        assert dialog.canvas.hasFocus()
    finally:
        if dialog.isVisible():
            dialog.reject()
        dialog.deleteLater()
        application.processEvents()


def test_crop_canvas_keyboard_nudging_resize_aspect_and_esc(application):
    from photocoach.composition_ui import CROP_FINE_STEP, CROP_NUDGE_STEP

    dialog = CompositionDialog(
        None,
        np.full((120, 180, 3), 0.25, np.float32),
        (6000, 4000),
        EditValues(composition=Composition((0.2, 0.2, 0.8, 0.8), 0.0)),
        lang="en",
    )
    dialog.show()
    spin(application, lambda: dialog.apply_button.isEnabled())
    try:
        canvas = dialog.canvas
        canvas.setFocus()
        application.processEvents()

        # Invalid nudge/resize inputs are rejected cleanly without mutating state.
        before = canvas.crop
        assert canvas.nudge_crop(True, 0.0) is False
        assert canvas.nudge_crop(float("nan"), 0.0) is False
        assert canvas.resize_crop(float("inf"), 0.0) is False
        assert canvas.crop == before

        # Arrow pan (0.01) and Shift+Arrow fine pan (0.002).
        QTest.keyClick(canvas, Qt.Key.Key_Right)
        assert canvas.crop == pytest.approx((0.2 + CROP_NUDGE_STEP, 0.2, 0.8 + CROP_NUDGE_STEP, 0.8), abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
        expected_dx = CROP_NUDGE_STEP - CROP_FINE_STEP
        assert canvas.crop == pytest.approx((0.2 + expected_dx, 0.2, 0.8 + expected_dx, 0.8), abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Down)
        QTest.keyClick(canvas, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        expected_dy = CROP_NUDGE_STEP - CROP_FINE_STEP
        assert canvas.crop == pytest.approx((0.2 + expected_dx, 0.2 + expected_dy, 0.8 + expected_dx, 0.8 + expected_dy), abs=1e-9)

        # Clamping at right/bottom edge preserves width and height.
        w_before = canvas.crop[2] - canvas.crop[0]
        assert canvas.nudge_crop(1.0, 1.0) is True
        assert canvas.crop[2] == pytest.approx(1.0, abs=1e-9)
        assert canvas.crop[3] == pytest.approx(1.0, abs=1e-9)
        assert (canvas.crop[2] - canvas.crop[0]) == pytest.approx(w_before, abs=1e-9)

        # Ctrl+Arrow resize and +/- uniform scale in Free mode.
        canvas.set_crop((0.2, 0.2, 0.8, 0.8))
        QTest.keyClick(canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier)
        assert (canvas.crop[2] - canvas.crop[0]) == pytest.approx(0.6 - CROP_NUDGE_STEP, abs=1e-9)
        assert (canvas.crop[3] - canvas.crop[1]) == pytest.approx(0.6, abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Down, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        assert (canvas.crop[3] - canvas.crop[1]) == pytest.approx(0.6 - CROP_FINE_STEP, abs=1e-9)
        w_pre_plus = canvas.crop[2] - canvas.crop[0]
        h_pre_plus = canvas.crop[3] - canvas.crop[1]
        QTest.keyClick(canvas, Qt.Key.Key_Equal)
        w_post_plus = canvas.crop[2] - canvas.crop[0]
        h_post_plus = canvas.crop[3] - canvas.crop[1]
        assert h_post_plus == pytest.approx(h_pre_plus + CROP_NUDGE_STEP, abs=1e-9)
        assert (w_post_plus / h_post_plus) == pytest.approx(w_pre_plus / h_pre_plus, abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Minus)
        assert (canvas.crop[2] - canvas.crop[0]) == pytest.approx(w_pre_plus, abs=1e-9)
        assert (canvas.crop[3] - canvas.crop[1]) == pytest.approx(h_pre_plus, abs=1e-9)
        # Shift + = (Key_Plus|ShiftModifier or Key_Equal|ShiftModifier) & Shift + - / Underscore perform fine 0.002 uniform steps.
        QTest.keyClick(canvas, Qt.Key.Key_Plus, Qt.KeyboardModifier.ShiftModifier)
        assert (canvas.crop[3] - canvas.crop[1]) == pytest.approx(h_pre_plus + CROP_FINE_STEP, abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Underscore)
        assert (canvas.crop[3] - canvas.crop[1]) == pytest.approx(h_pre_plus, abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Minus, Qt.KeyboardModifier.ShiftModifier)
        assert (canvas.crop[3] - canvas.crop[1]) == pytest.approx(h_pre_plus - CROP_FINE_STEP, abs=1e-9)

        # Minimum 2% clamp keeps Composition valid and shrink keys never expand a 0.02 box.
        canvas.resize_crop(-2.0, -2.0)
        l, t, r, b = canvas.crop
        assert r - l >= 0.02 and b - t >= 0.02
        Composition(canvas.crop)
        canvas.set_crop((0.0, 0.0, 0.02, 0.02))
        assert canvas.resize_crop(-0.01, -0.01) is False
        assert canvas.resize_crop(-0.01, -0.01, uniform=True) is False
        assert canvas.crop == (0.0, 0.0, 0.02, 0.02)
        # IEEE-754 float-subtraction edges along 0.02 nudges must never fail Composition.
        for _ in range(98):
            assert canvas.nudge_crop(CROP_NUDGE_STEP, CROP_NUDGE_STEP) is True
            Composition(canvas.crop)

        # Enter/Return inside canvas, ratio, or angle never triggers Reset crop and angle.
        canvas.set_crop((0.2, 0.2, 0.8, 0.8))
        dialog.angle.setValue(2.5)
        spin(application, lambda: dialog.apply_button.isEnabled())
        expected_crop = canvas.crop
        for focused_w in (canvas, dialog.ratio, dialog.angle):
            focused_w.setFocus()
            application.processEvents()
            QTest.keyClick(focused_w, Qt.Key.Key_Return)
            QTest.keyClick(focused_w, Qt.Key.Key_Enter)
            application.processEvents()
            assert canvas.crop == pytest.approx(expected_crop, abs=1e-9)
            assert dialog.angle.value() == pytest.approx(2.5, abs=1e-9)
        canvas.setFocus()
        application.processEvents()

        # Reset at already-neutral 0° does not double-schedule a redundant render.
        dialog.reset()
        spin(application, lambda: dialog.apply_button.isEnabled())
        gen_neutral = dialog._generation
        dialog.reset()
        assert dialog._generation == gen_neutral
        assert dialog.apply_button.isEnabled()

        # Aspect-locked (1:1) keyboard pan + resize stays square in output pixels.
        canvas.set_crop((0.2, 0.1, 0.7, 0.85))
        dialog.ratio.setCurrentText("1:1")
        for key, mod in (
            (Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_Left, Qt.KeyboardModifier.ControlModifier),
            (Qt.Key.Key_Up, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier),
            (Qt.Key.Key_Equal, Qt.KeyboardModifier.NoModifier),
            (Qt.Key.Key_Minus, Qt.KeyboardModifier.NoModifier),
        ):
            QTest.keyClick(canvas, key, mod)
            ow, oh = output_size((6000, 4000), dialog.composition)
            assert abs(ow - oh) <= 2

        # Esc cancels active mouse drag without closing dialog; second Esc closes dialog.
        box = canvas.crop_rect()
        pre_drag = canvas.crop
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=box.center().toPoint())
        QTest.mouseMove(canvas, (box.center() + QPoint(24, 16)).toPoint())
        assert canvas.crop != pre_drag
        QTest.keyClick(canvas, Qt.Key.Key_Escape)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=box.center().toPoint())
        application.processEvents()
        assert dialog.isVisible()
        assert canvas.crop == pytest.approx(pre_drag, abs=1e-9)
        QTest.keyClick(canvas, Qt.Key.Key_Escape)
        application.processEvents()
        assert not dialog.isVisible()
        assert dialog.result() == QDialog.DialogCode.Rejected
    finally:
        if dialog.isVisible():
            dialog.reject()
        dialog.deleteLater()
        application.processEvents()


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("avail_wh", [(400, 400), (640, 400)])
def test_composition_dialog_high_dpi_screen_clamping(application, monkeypatch, lang, avail_wh):
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QScreen

    monkeypatch.setattr(QScreen, "availableGeometry", lambda _self: QRect(0, 0, avail_wh[0], avail_wh[1]))
    dialog = CompositionDialog(
        None,
        np.full((80, 120, 3), 0.2, np.float32),
        (6000, 4000),
        EditValues(),
        lang=lang,
    )
    dialog.show()
    spin(application, lambda: dialog.apply_button.isEnabled())
    for _ in range(4):
        application.processEvents()
    try:
        assert dialog.width() <= avail_wh[0] and dialog.height() <= avail_wh[1]
        assert dialog.minimumWidth() <= avail_wh[0] and dialog.minimumHeight() <= avail_wh[1]
        for widget in (
            dialog.instruction_label,
            dialog.canvas,
            dialog.aspect_label,
            dialog.ratio,
            dialog.angle_label,
            dialog.angle,
            dialog.info,
            dialog.note_label,
            dialog.reset_button,
            dialog.cancel_button,
            dialog.apply_button,
        ):
            assert widget.isVisible()
            tl = widget.mapTo(dialog, widget.rect().topLeft())
            br = widget.mapTo(dialog, widget.rect().bottomRight())
            assert dialog.rect().contains(tl) and dialog.rect().contains(br), (lang, avail_wh, widget, tl, br)
    finally:
        dialog.reject()
        dialog.deleteLater()
        application.processEvents()


def test_main_window_composition_zh_and_live_dialog_sync(application, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from photocoach.i18n import get_language, set_global_language

    prev_lang = get_language()
    window = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    try:
        window.set_language("zh")
        window.store = make_store(tmp_path)
        window.store.mark_preview(window.store.current)
        window._set_controls(True)
        window.preview.configure_photo((6000, 4000))
        window.preview.display(np.zeros((100, 150, 3), np.uint8))

        def fail(_state):
            raise RuntimeError("stop")

        monkeypatch.setattr(window.engine, "composition_input", fail)
        window.open_composition()
        assert "正在准备裁剪预览" in window.output_status.text()
        spin(application, lambda: window._active is None)

        # Exercise real _edit_composition lifecycle: live ZH -> EN toggle + keyboard nudge + Apply -> 1 Undo.
        monkeypatch.setattr(window, "request_preview", lambda: None)
        snap = window.store.current
        observed = {}

        def drive_open_dialog():
            dlg = window._composition_dialog
            if dlg is None or not dlg.apply_button.isEnabled():
                QTimer.singleShot(10, drive_open_dialog)
                return
            observed["initial_title"] = dlg.windowTitle()
            observed["canvas_focused"] = dlg.canvas.hasFocus()
            window.set_language("en")
            observed["toggled_title"] = dlg.windowTitle()
            QTest.keyClick(dlg.canvas, Qt.Key.Key_Minus)
            QTest.keyClick(dlg.canvas, Qt.Key.Key_Right)
            dlg.apply_button.click()

        QTimer.singleShot(10, drive_open_dialog)
        window._edit_composition((np.full((80, 120, 3), 0.25, np.float32), (6000, 4000)), snap)
        assert observed["initial_title"] == "裁剪与拉直"
        assert observed["canvas_focused"] is True
        assert observed["toggled_title"] == "Crop and straighten"
        assert window._composition_dialog is None
        assert len(window.store.undo_stack) == 1
        assert window.store.current.composition.crop[0] > 0.0
        assert window.api_budget.attempts == 0
    finally:
        window._render_timer.stop()
        window._stop_detail()
        window._close_approved = True
        window.close()
        window.deleteLater()
        application.processEvents()
        set_global_language(prev_lang)


def test_composition_dialog_extreme_aspect_fallback_and_close_rejects_dialog(application, tmp_path):
    extreme = CompositionDialog(
        None,
        np.full((20, 120, 3), 0.25, np.float32),
        (6000, 100),
        EditValues(),
        lang="en",
    )
    extreme.show()
    spin(application, lambda: extreme.apply_button.isEnabled())
    try:
        # 1:1 on 6000x100 requires aspect=1/60 where min_w > max_w -> safely falls back to Free.
        extreme.ratio.setCurrentText("1:1")
        assert extreme.canvas.aspect is None
        assert extreme.ratio.currentIndex() == 0
    finally:
        if extreme.isVisible():
            extreme.reject()
        extreme.deleteLater()
        application.processEvents()

    window = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "settings.json"))
    live = CompositionDialog(
        window,
        np.full((40, 60, 3), 0.25, np.float32),
        (600, 400),
        EditValues(),
        lang="en",
    )
    live.show()
    spin(application, lambda: live.apply_button.isEnabled())
    window._composition_dialog = live
    window._close_approved = True
    window.close()
    application.processEvents()
    assert not live.isVisible()
    assert live.result() == QDialog.DialogCode.Rejected
    window._composition_dialog = None
    live.deleteLater()
    window.deleteLater()
    application.processEvents()
