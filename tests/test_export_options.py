"""Tests for ExportOptions, float32 Lanczos resizing, luminance output sharpening, and ExportDialog UI."""

from __future__ import annotations

import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QLabel, QPushButton, QWidget
import tifffile

from photocoach import imaging
from photocoach.imaging import (
    DEFAULT_EXPORT_LONG_EDGE,
    DEFAULT_JPEG_QUALITY,
    ExportOptions,
    MAX_EXPORT_LONG_EDGE,
    MIN_EXPORT_LONG_EDGE,
    apply_output_sharpening,
    export_image,
    export_target_size,
    prepare_export_pixels,
    resize_srgb_export,
    _output_sharpen_patch,
)
from photocoach.scratch import Scratch
from photocoach.workspace_ui import ExportDialog


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def test_export_options_validation_and_defaults() -> None:
    default = ExportOptions()
    assert default.resize_mode == "original"
    assert default.max_long_edge == DEFAULT_EXPORT_LONG_EDGE
    assert default.jpeg_quality == DEFAULT_JPEG_QUALITY
    assert default.output_sharpening == "none"
    assert default.is_default_processing is True

    custom = ExportOptions(
        resize_mode="max_long_edge",
        max_long_edge=1600,
        jpeg_quality=85,
        output_sharpening="screen",
    )
    assert custom.is_default_processing is False

    for kwargs in (
        {"resize_mode": "fit"},
        {"resize_mode": 123},
        {"max_long_edge": True},
        {"max_long_edge": MIN_EXPORT_LONG_EDGE - 1},
        {"max_long_edge": MAX_EXPORT_LONG_EDGE + 1},
        {"max_long_edge": 2048.5},
        {"jpeg_quality": True},
        {"jpeg_quality": 0},
        {"jpeg_quality": 101},
        {"jpeg_quality": 90.5},
        {"output_sharpening": "ultra"},
        {"output_sharpening": None},
    ):
        with pytest.raises(ValueError):
            ExportOptions(**kwargs)


def test_export_target_size_bounds_and_no_upscale() -> None:
    assert export_target_size((6000, 4000), ExportOptions()) == (6000, 4000)
    assert export_target_size((6000, 4000), ExportOptions("max_long_edge", 2048)) == (2048, 1365)
    assert export_target_size((4000, 6000), ExportOptions("max_long_edge", 2048)) == (1365, 2048)
    assert export_target_size((3000, 3000), ExportOptions("max_long_edge", 1600)) == (1600, 1600)
    assert export_target_size((1200, 800), ExportOptions("max_long_edge", 2048)) == (1200, 800)
    assert export_target_size((2048, 1365), ExportOptions("max_long_edge", 2048)) == (2048, 1365)
    assert export_target_size((5000, 2), ExportOptions("max_long_edge", 100)) == (100, 1)

    for bad_size in ((0, 10), (10, 0), (True, 10), (10,), "6000x4000"):
        with pytest.raises(ValueError):
            export_target_size(bad_size)  # type: ignore[arg-type]


def test_default_export_options_match_legacy_and_preserve_readonly(tmp_path) -> None:
    rng = np.random.default_rng(12)
    srgb = rng.uniform(0.05, 0.95, size=(48, 64, 3)).astype(np.float32)
    srgb.setflags(write=False)

    assert prepare_export_pixels(srgb, ExportOptions()) is srgb

    tif_legacy = export_image(tmp_path / "legacy.tif", srgb)
    tif_opts = export_image(tmp_path / "opts.tif", srgb, options=ExportOptions())
    np.testing.assert_array_equal(tifffile.imread(tif_legacy), tifffile.imread(tif_opts))

    jpg_legacy = export_image(tmp_path / "legacy.jpg", srgb, jpeg_quality=88)
    jpg_opts = export_image(tmp_path / "opts.jpg", srgb, options=ExportOptions(jpeg_quality=88))
    assert jpg_legacy.read_bytes() == jpg_opts.read_bytes()

    with pytest.raises(ValueError):
        export_image(tmp_path / "bad1.jpg", srgb, options="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        export_image(tmp_path / "bad2.jpg", srgb, jpeg_quality=90, options=ExportOptions(jpeg_quality=80))
    matching = export_image(tmp_path / "match.jpg", srgb, jpeg_quality=80, options=ExportOptions(jpeg_quality=80))
    assert matching.is_file()


def test_lanczos_resize_and_16bit_tiff_precision_and_jpeg_quality(tmp_path) -> None:
    y, x = np.mgrid[0:240, 0:360]
    ramp = np.stack(
        [
            x / 359.0,
            y / 239.0,
            0.5 * (x / 359.0 + y / 239.0),
        ],
        axis=2,
    ).astype(np.float32)
    ramp.setflags(write=False)

    resized = resize_srgb_export(ramp, (180, 120))
    assert resized.shape == (120, 180, 3)
    assert resized.dtype == np.float32
    assert float(resized.min()) >= 0.0 and float(resized.max()) <= 1.0

    tif_path = export_image(
        tmp_path / "resized.tif",
        ramp,
        options=ExportOptions("max_long_edge", 180, 95, "screen"),
    )
    with tifffile.TiffFile(tif_path) as tiff:
        page = tiff.pages[0]
        arr = page.asarray()
        assert arr.dtype == np.uint16
        assert arr.shape == (120, 180, 3)
        assert np.unique(arr).size > 256
        assert page.tags[34675].value == imaging.srgb_icc_profile()
        assert 34853 not in page.tags and 34665 not in page.tags

    # Textured detail demonstrates real compression-ratio difference across JPEG quality.
    xx, yy = np.meshgrid(np.linspace(0, 40, 320), np.linspace(0, 30, 240))
    textured = np.stack(
        [
            0.5 + 0.35 * np.sin(xx) * np.cos(yy),
            0.5 + 0.35 * np.sin(1.3 * xx + 0.4),
            0.5 + 0.35 * np.cos(1.7 * yy - 0.2),
        ],
        axis=2,
    ).astype(np.float32)
    q60 = export_image(tmp_path / "q60.jpg", textured, options=ExportOptions(jpeg_quality=60))
    q95 = export_image(tmp_path / "q95.jpg", textured, options=ExportOptions(jpeg_quality=95))
    assert q60.stat().st_size < q95.stat().st_size
    with Image.open(q60) as im:
        assert im.size == (320, 240)
        assert im.info["icc_profile"] == imaging.srgb_icc_profile()
        assert not im.getexif()

    bad = ramp.copy()
    bad[5, 5, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        prepare_export_pixels(bad, ExportOptions("max_long_edge", 180))


def test_output_sharpening_properties_strip_parity_and_tiny_images() -> None:
    flat = np.full((64, 64, 3), 0.45, dtype=np.float32)
    flat.setflags(write=False)
    assert apply_output_sharpening(flat, "none") is flat
    for preset in ("screen", "print"):
        out_flat = apply_output_sharpening(flat, preset)
        assert out_flat.dtype == np.float32
        np.testing.assert_array_equal(out_flat, flat)

    # Neutral step edge stays neutral and increases contrast strictly: none < screen < print.
    step = np.full((48, 48, 3), 0.28, dtype=np.float32)
    step[:, 24:, :] = 0.68
    step.setflags(write=False)
    out_screen = apply_output_sharpening(step, "screen")
    out_print = apply_output_sharpening(step, "print")
    assert float(np.max(np.abs(out_screen[..., 0] - out_screen[..., 1]))) == 0.0
    assert float(np.max(np.abs(out_screen[..., 2] - out_screen[..., 1]))) == 0.0
    assert float(np.max(np.abs(out_print[..., 0] - out_print[..., 1]))) == 0.0
    assert float(out_print[:, 24, 0].mean() - out_print[:, 23, 0].mean()) > float(
        out_screen[:, 24, 0].mean() - out_screen[:, 23, 0].mean()
    ) > float(step[:, 24, 0].mean() - step[:, 23, 0].mean())

    # Tiny shapes must succeed cleanly.
    for shape in ((1, 1, 3), (2, 3, 3)):
        tiny = np.full(shape, 0.5, dtype=np.float32)
        res = apply_output_sharpening(tiny, "print")
        assert res.shape == shape and res.dtype == np.float32

    # Multi-strip (> 264 rows) must be bit-identical to unchunked single patch.
    rng = np.random.default_rng(7)
    tall = rng.uniform(0.08, 0.92, size=(560, 80, 3)).astype(np.float32)
    tall.setflags(write=False)
    for preset in ("screen", "print"):
        expected = _output_sharpen_patch(tall, preset, scratch=Scratch())
        actual_ro = apply_output_sharpening(tall, preset)
        np.testing.assert_array_equal(actual_ro, expected)
        mutable = tall.copy()
        actual_ip = apply_output_sharpening(mutable, preset, in_place=True)
        assert actual_ip is mutable
        np.testing.assert_array_equal(actual_ip, expected)

    with pytest.raises(ValueError):
        apply_output_sharpening(tall, "screen", in_place=True)
    with pytest.raises(ValueError):
        apply_output_sharpening(tall, "invalid")


def test_export_dialog_bilingual_controls_preview_and_zero_jitter(application) -> None:
    dlg = ExportDialog(
        source_size=(6000, 4000),
        initial_options=ExportOptions("original", 2048, 95, "none"),
        initial_format="jpeg",
        lang="en",
    )
    dlg.show()
    application.processEvents()
    try:
        assert "6000 × 4000 px" in dlg.dimensions_label.text()
        assert dlg.quality_slider.isEnabled() and dlg.quality_spin.isEnabled()
        assert not dlg.long_edge_spin.isEnabled()
        assert dlg.scroll.horizontalScrollBar().maximum() == 0
        y_confirm_jpeg = dlg.confirm_button.geometry().y()
        y_sharp_jpeg = dlg.sharpening_combo.mapTo(dlg, dlg.sharpening_combo.rect().topLeft()).y()
        y_safety_jpeg = dlg.safety_label.mapTo(dlg, dlg.safety_label.rect().topLeft()).y()

        # No raw single '&' Qt mnemonic anywhere in visible controls.
        for widget_cls in (QLabel, QPushButton, QComboBox):
            for widget in dlg.findChildren(widget_cls):
                if isinstance(widget, QComboBox):
                    texts = [widget.itemText(i) for i in range(widget.count())]
                else:
                    texts = [widget.text()]
                for text in texts:
                    assert re.search(r"(?<!&)&(?!&)", text) is None, f"Unescaped '&' in {text!r}"

        # Switching to TIFF & Print disables JPEG quality with 0px internal/footer jitter.
        dlg.format_combo.setCurrentIndex(dlg.format_combo.findData("tiff"))
        dlg.sharpening_combo.setCurrentIndex(dlg.sharpening_combo.findData("print"))
        application.processEvents()
        assert dlg.export_format() == "tiff"
        assert not dlg.quality_slider.isEnabled()
        assert not dlg.quality_spin.isEnabled()
        assert dlg.confirm_button.geometry().y() == y_confirm_jpeg
        assert dlg.sharpening_combo.mapTo(dlg, dlg.sharpening_combo.rect().topLeft()).y() == y_sharp_jpeg
        assert dlg.safety_label.mapTo(dlg, dlg.safety_label.rect().topLeft()).y() == y_safety_jpeg

        # Size preset & custom long edge sync.
        dlg.size_preset_combo.setCurrentIndex(dlg.size_preset_combo.findData("1600"))
        application.processEvents()
        assert dlg.long_edge_spin.isEnabled() and dlg.long_edge_spin.value() == 1600
        assert "1600 × 1067 px" in dlg.dimensions_label.text()

        dlg.long_edge_spin.setValue(1800)
        application.processEvents()
        assert dlg.size_preset_combo.currentData() == "custom"
        assert "1800 × 1200 px" in dlg.dimensions_label.text()

        dlg.set_export_options(ExportOptions("max_long_edge", 2048, 90, "screen"), file_format="jpeg")
        application.processEvents()
        assert dlg.size_preset_combo.currentData() == "2048"
        assert dlg.export_format() == "jpeg" and dlg.quality_slider.isEnabled()

        # No-upscale indicator when long edge >= native size.
        dlg.long_edge_spin.setValue(8000)
        application.processEvents()
        assert dlg.size_preset_combo.currentData() == "custom"
        assert "no upscale" in dlg.dimensions_label.text()
        assert "6000 × 4000 px" in dlg.dimensions_label.text()

        # Switch live language to Chinese and verify localized accessible metadata & zero horizontal overflow.
        dlg.set_language("zh")
        application.processEvents()
        assert dlg.windowTitle() == "导出设置"
        assert "不放大" in dlg.dimensions_label.text()
        assert dlg.confirm_button.text() == "选择文件名并导出…"
        assert dlg.format_combo.accessibleName() == "导出格式"
        for ctrl in (
            dlg.format_combo,
            dlg.size_preset_combo,
            dlg.long_edge_spin,
            dlg.quality_slider,
            dlg.quality_spin,
            dlg.sharpening_combo,
            dlg.confirm_button,
            dlg.cancel_button,
        ):
            assert ctrl.accessibleName().strip()
            assert ctrl.toolTip().strip()

        # Uncommitted spinbox text ("50") commits & clamps via _commit_spinboxes() on export_options()/accept().
        dlg.long_edge_spin.lineEdit().setText("50")
        dlg.sharpening_combo.setCurrentIndex(dlg.sharpening_combo.findData("print"))
        opts = dlg.export_options()
        assert opts == ExportOptions("max_long_edge", MIN_EXPORT_LONG_EDGE, 90, "print")
        assert "64 × 43 px" in dlg.dimensions_label.text()

        # Small 2.0x-DPI viewport keeps buttons visible and scroll area free of horizontal overflow.
        dlg.resize(400, 340)
        application.processEvents()
        assert dlg.scroll.horizontalScrollBar().maximum() == 0
        assert dlg.confirm_button.geometry().bottom() <= dlg.height()

        # Tab order, NoFocus on scroll, accessible names, and Esc dismissal.
        assert dlg.accessibleName().strip()
        assert dlg.scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
        ordered = [
            dlg.format_combo,
            dlg.size_preset_combo,
            dlg.long_edge_spin,
            dlg.quality_slider,
            dlg.quality_spin,
            dlg.sharpening_combo,
            dlg.cancel_button,
            dlg.confirm_button,
        ]
        chain = []
        cur = dlg.format_combo
        seen = set()
        while id(cur) not in seen and len(seen) < 100:
            seen.add(id(cur))
            if (cur.focusPolicy() & Qt.FocusPolicy.TabFocus) and cur.isVisibleTo(dlg) and cur.isEnabled():
                if not isinstance(cur.parentWidget(), (QAbstractSpinBox, QComboBox)) and cur in ordered:
                    chain.append(cur)
            cur = cur.nextInFocusChain()
        assert chain == ordered
        QTest.keyClick(dlg, Qt.Key.Key_Escape)
        application.processEvents()
        assert not dlg.isVisible()

        # Unknown source size fallback renders cleanly in both languages.
        dlg_unknown = ExportDialog(source_size=None, initial_options=ExportOptions("max_long_edge", 2048), lang="zh")
        assert "2048" in dlg_unknown.dimensions_label.text()
        dlg_unknown.close()
        dlg_unknown.deleteLater()
    finally:
        dlg.close()
        dlg.deleteLater()
        application.processEvents()
