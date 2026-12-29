"""Tests for Phase 1: Camera As-Shot embedded JPEG comparison, isolated RAW baseline, uncropped view & Trial Compare."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest

from PySide6.QtCore import Qt

from photocoach import app as desktop
from photocoach.app import (
    DEFAULT_BASELINE_RENDERING,
    PreviewEngine,
    baseline_render_spec,
    display_render_spec,
)
from photocoach.coach import CoachFeedback
from photocoach.coach_actions import CoachAction
from photocoach.coach_agent import AgentReport
from photocoach.coach_view import CoachResponsePanel
from photocoach.composition import Composition
from photocoach.i18n import set_global_language
from photocoach.imaging import (
    CameraPreviewResult,
    DecodedPhoto,
    RawOptions,
    align_preview_to_composition,
    extract_camera_preview,
)
from photocoach.lens import LensCorrections
from photocoach.settings import SettingsStore
from photocoach.state import EditValues, StateStore


def _jpeg_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_extract_camera_preview_embedded_jpeg_orientation_and_fallback(tmp_path: Path, monkeypatch):
    import rawpy

    src = tmp_path / "shot.ARW"
    src.write_bytes(b"fake-raw")
    # 60x40 landscape RGB thumbnail (distinct red left, blue right)
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[:, :30] = (220, 40, 40)
    rgb[:, 30:] = (40, 80, 220)
    jpeg = _jpeg_bytes(rgb)

    class _FakeRaw:
        def __init__(self, flip=0, fmt=rawpy.ThumbFormat.JPEG, data=jpeg, raise_err=None):
            self.sizes = SimpleNamespace(flip=flip)
            self._fmt = fmt
            self._data = data
            self._raise_err = raise_err

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            if self._raise_err is not None:
                raise self._raise_err
            return SimpleNamespace(format=self._fmt, data=self._data)

    # 1. Embedded JPEG extraction without rotation.
    monkeypatch.setattr(rawpy, "imread", lambda stream: _FakeRaw(flip=0))
    res = extract_camera_preview(src, expected_size=(600, 400))
    assert res.source_kind == "embedded_jpeg"
    assert res.fallback_reason == ""
    assert res.pixels is not None and res.pixels.shape == (40, 60, 3)
    assert not res.pixels.flags.writeable
    assert res.pixels[20, 10, 0] > 180 and res.pixels[20, 50, 2] > 180

    # 2. Portrait RAW flip=6 rotates an unrotated embedded JPEG to match oriented expected_size.
    monkeypatch.setattr(rawpy, "imread", lambda stream: _FakeRaw(flip=6))
    res_rot = extract_camera_preview(src, expected_size=(400, 600))
    assert res_rot.source_kind == "embedded_jpeg"
    assert res_rot.pixels is not None and res_rot.pixels.shape == (60, 40, 3)

    # 3. Missing thumbnail returns explicit unavailable fallback without raising.
    no_thumb = getattr(rawpy, "LibRawNoThumbnailError", RuntimeError)("no thumb")
    monkeypatch.setattr(rawpy, "imread", lambda stream: _FakeRaw(raise_err=no_thumb))
    res_miss = extract_camera_preview(src)
    assert res_miss.pixels is None
    assert res_miss.source_kind == "unavailable"
    assert res_miss.fallback_reason == "missing_thumbnail"

    # 4. Non-RAW suffix safely returns unavailable.
    txt = tmp_path / "notes.txt"
    txt.write_text("hi", encoding="utf-8")
    res_bad = extract_camera_preview(txt)
    assert res_bad.pixels is None and res_bad.source_kind == "unavailable"


def test_align_preview_to_composition_identity_and_crop():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    img[:, :100] = (20, 200, 40)
    img[:, 100:] = (200, 30, 180)
    img.setflags(write=False)

    same = align_preview_to_composition(img, Composition())
    assert same is img

    cropped = align_preview_to_composition(
        img,
        Composition(crop=(0.5, 0.0, 1.0, 1.0), angle=0.0),
        source_size=(2000, 1000),
        target_size=(100, 100),
    )
    assert cropped.shape == (100, 100, 3)
    assert not cropped.flags.writeable
    assert int(cropped[50, 50, 0]) > 180 and int(cropped[50, 50, 1]) < 50


def test_baseline_render_spec_isolated_from_edited_base_rendering_and_supports_uncropped():
    store = StateStore()
    state = store.activate(Path("photo.ARW"), "sha-iso", base_rendering="natural_v1")
    store.set_parameter("base_rendering", "neutral_v1")
    store.set_parameter("exposure_ev", 1.5)
    store.set_parameter("composition", Composition(crop=(0.1, 0.1, 0.9, 0.9), angle=3.0))
    store.set_parameter("lens_corrections", LensCorrections(distortion=0.25, vignetting_ev=-0.4))
    cur = store.current
    assert cur is not None
    assert cur.base_rendering == "neutral_v1"

    # Aligned baseline must NOT inherit edited base_rendering='neutral_v1' or exposure/vignette.
    raw_opts, base_vals = baseline_render_spec(cur, uncropped=False)
    assert raw_opts == RawOptions()
    assert base_vals.base_rendering == DEFAULT_BASELINE_RENDERING == "natural_v1"
    assert base_vals.exposure_ev == 0.0
    assert base_vals.composition == cur.composition
    assert base_vals.lens_corrections == LensCorrections(distortion=0.25)

    # Uncropped baseline restores full framing and zero distortion.
    _, uncropped_vals = baseline_render_spec(cur, uncropped=True)
    assert uncropped_vals.base_rendering == DEFAULT_BASELINE_RENDERING
    assert uncropped_vals.composition == Composition()
    assert uncropped_vals.lens_corrections == LensCorrections()

    # display_render_spec respects compare_baseline + uncropped without mutating state.
    store.set_compare(True)
    _, disp_uncropped = display_render_spec(store.current, uncropped=True)
    assert disp_uncropped.composition == Composition()
    assert store.current.values.composition == cur.composition


def test_preview_engine_camera_as_shot_vs_raw_baseline_and_fallback(tmp_path: Path, monkeypatch):
    src = tmp_path / "real.ARW"
    src.write_bytes(b"raw")
    linear = np.full((60, 80, 3), 0.25, dtype=np.float32)
    linear.setflags(write=False)
    meta = {
        "photo_id": "sha-1",
        "sha256": "sha-1",
        "visible_size": [160, 120],
        "output_size": [80, 60],
        "orientation_flip": 0,
        "half_size": True,
    }
    decoded = DecodedPhoto(linear, dict(meta), RawOptions(), True, src)

    engine = PreviewEngine()
    monkeypatch.setattr(engine.cache, "get", lambda *a, **k: decoded)
    monkeypatch.setattr(engine.cache, "peek_loaded", lambda *a, **k: decoded)

    cam_px = np.full((60, 80, 3), (240, 120, 30), dtype=np.uint8)
    cam_px.setflags(write=False)
    monkeypatch.setattr(
        desktop,
        "extract_camera_preview",
        lambda *a, **k: CameraPreviewResult(cam_px, "embedded_jpeg", ""),
    )

    store = StateStore()
    state = store.activate(src, "sha-1", base_rendering="natural_v1")
    store.set_parameter("exposure_ev", 1.2)
    cur = store.current
    assert cur is not None

    # 1. Camera As-Shot reference returns embedded JPEG pixels directly.
    px_cam, _, info_cam = engine.render_reference(cur, None, ref_mode="camera_as_shot")
    assert info_cam["compare_source"] == "embedded_jpeg"
    assert info_cam["compare_fallback_reason"] == ""
    assert tuple(int(v) for v in px_cam[10, 10]) == (240, 120, 30)

    # 2. RAW initial development reference renders RAW pipeline (distinct from embedded JPEG).
    px_raw, _, info_raw = engine.render_reference(cur, None, ref_mode="raw_baseline")
    assert info_raw["compare_source"] == "raw_baseline"
    assert not np.array_equal(px_raw, px_cam)

    # 3. Missing embedded JPEG falls back explicitly to RAW baseline with fallback metadata.
    engine.clear()
    monkeypatch.setattr(
        desktop,
        "extract_camera_preview",
        lambda *a, **k: CameraPreviewResult(None, "unavailable", "missing_thumbnail"),
    )
    px_fb, _, info_fb = engine.render_reference(cur, None, ref_mode="camera_as_shot")
    assert info_fb["compare_source"] == "raw_baseline_fallback"
    assert info_fb["compare_fallback_reason"] == "missing_thumbnail"
    assert np.array_equal(px_fb, px_raw)


def test_mainwindow_compare_modes_uncropped_and_trial_before_switcher(tmp_path: Path, qt_application_session, monkeypatch):
    application = qt_application_session
    set_global_language("en")
    win = desktop.MainWindow(settings_store=SettingsStore(tmp_path / "unused.json"))
    monkeypatch.setattr(win, "request_preview", lambda **kw: None)
    monkeypatch.setattr(win, "request_detail", lambda: None)
    monkeypatch.setattr(win, "_request_compare_reference", lambda **kw: None)
    try:
        state = win.store.activate(Path("shot.ARW"), "sha-ui")
        win.store.mark_preview(state)
        win._set_controls(True)
        win.store.set_parameter("composition", Composition(crop=(0.1, 0.1, 0.9, 0.9), angle=2.0))
        undo_before = len(win.store.undo_stack)

        # Default mode is camera_as_shot, aligned crop.
        assert win._compare_ref_mode == "camera_as_shot"
        assert win._compare_uncropped is False
        assert win.compare_ref_actions["camera_as_shot"].isChecked()
        assert not win.compare_ref_actions["raw_baseline"].isChecked()

        # Switch to RAW initial development without touching StateStore/Undo.
        win.set_compare_reference_mode("raw_baseline")
        assert win._compare_ref_mode == "raw_baseline"
        assert win.compare_ref_actions["raw_baseline"].isChecked()
        assert len(win.store.undo_stack) == undo_before

        # Enabling Split Wipe then toggling Full uncropped original switches cleanly to full Before view.
        win.set_compare_reference_mode("camera_as_shot")
        win.set_split_compare(True)
        assert win._split_compare
        win.set_compare_uncropped(True)
        assert win._compare_uncropped is True
        assert not win._split_compare
        assert win.store.current.compare_baseline is True
        assert "uncropped" in win.view_notice.text().lower()

        # Explicit fallback notice when embedded JPEG is unavailable.
        win._apply_compare_source_info(
            {"compare_source": "raw_baseline_fallback", "compare_fallback_reason": "missing_thumbnail"}
        )
        assert "Camera preview unavailable" in win.view_notice.text()
        win.set_language("zh")
        application.processEvents()
        assert "无相机内嵌预览" in win.view_notice.text()
    finally:
        set_global_language("en")
        win._close_approved = True
        win.close()
        win.deleteLater()
        application.processEvents()

    # Trial Compare reference switcher: default 'current', supports 'camera_as_shot' (and fallback) & 'raw_baseline'.
    panel = CoachResponsePanel()
    requested = []
    panel.trialBeforeSourceRequested.connect(requested.append)
    try:
        cur_px = np.full((32, 48, 3), (80, 80, 80), dtype=np.uint8)
        trial_px = np.full((32, 48, 3), (150, 150, 150), dtype=np.uint8)
        cam_px = np.full((32, 48, 3), (200, 120, 60), dtype=np.uint8)
        raw_px = np.full((32, 48, 3), (110, 110, 130), dtype=np.uint8)
        fb = CoachFeedback(
            "sha-ui", "sess-1", 2, "Balance tones", "Underexposed",
            "Lift exposure", "Stop", ("obs",),
            actions=(CoachAction("a1", "exposure -> 0.5", "exposure_ev", 0.5),),
            agent_report=AgentReport("review", True, current_preview=cur_px, trial_preview=trial_px),
        )
        panel.output.show_feedback(fb)
        panel.open_trial()
        application.processEvents()
        assert panel.trial_before_source.currentData() == "current"

        # Switch to Camera as-shot -> emits request -> delivers embedded JPEG.
        panel.trial_before_source.setCurrentIndex(panel.trial_before_source.findData("camera_as_shot"))
        assert requested == ["camera_as_shot"]
        panel.set_trial_before_reference(fb, "camera_as_shot", np.zeros((1, 1, 4), dtype=np.uint8))
        assert not panel._trial_before_ref_pending and not panel._trial_before_ref_cache
        assert "Invalid preview" in panel.trial_before_note.toolTip()
        assert "Current edit" in panel.trial_titles[0].text()
        assert panel.trial_compare._before.pixelColor(1, 1).red() == 80
        panel.set_language("zh")
        panel.set_language("en")
        assert requested == ["camera_as_shot"] and "Invalid preview" in panel.trial_before_note.toolTip()
        panel.set_trial_before_reference(fb, "camera_as_shot", cam_px, {"compare_source": "embedded_jpeg"})
        assert "Camera as-shot" in panel.trial_titles[0].text()
        assert panel.trial_before_note.isHidden()
        cam_px[1, 1, :] = 0
        assert panel._trial_before_ref_cache["camera_as_shot"][0][1, 1, 0] == 200
        assert not panel._trial_before_ref_cache["camera_as_shot"][0].flags.writeable

        # Fallback delivers explicit note.
        panel.set_trial_before_reference(
            fb, "camera_as_shot", raw_px, {"compare_source": "raw_baseline_fallback", "compare_fallback_reason": "missing_thumbnail"}
        )
        assert "fallback" in panel.trial_titles[0].text().lower()
        assert not panel.trial_before_note.isHidden()

        # Switch to RAW initial development.
        panel.trial_before_source.setCurrentIndex(panel.trial_before_source.findData("raw_baseline"))
        assert requested == ["camera_as_shot", "raw_baseline"]
        panel.set_trial_before_reference(fb, "raw_baseline", raw_px, {"compare_source": "raw_baseline"})
        assert "RAW baseline" in panel.trial_titles[0].text()
        assert panel.trial_before_note.isHidden()
    finally:
        panel.trial.close()
        panel.reader.close()
        panel.deleteLater()
        application.processEvents()
