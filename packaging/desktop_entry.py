"""Frozen desktop entry with an offline, opt-in bundle verification command."""
from multiprocessing import freeze_support
import sys
import traceback


def _flush_stream(stream) -> None:
    if stream is None:
        return
    try:
        stream.flush()
    except Exception:
        pass


def _write_stderr(text: str) -> None:
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(text)
        stream.flush()
    except Exception:
        pass


def _validate_self_check_args(arguments) -> tuple[str, str | None]:
    args = list(arguments)
    if len(args) not in (1, 2) or not str(args[0]).strip():
        raise ValueError("Usage: --self-check <new-output-dir> [raw-path]")
    raw_arg = args[1] if len(args) == 2 else None
    if raw_arg is not None and not str(raw_arg).strip():
        raise ValueError("Usage: --self-check <new-output-dir> [raw-path]")
    return str(args[0]), (str(raw_arg) if raw_arg is not None else None)


def _register_offscreen_windows_fonts(app) -> list[int]:
    """Load existing Windows UI fonts for offscreen self-check without installing any font."""
    import os
    from pathlib import Path
    from PySide6.QtGui import QFontDatabase

    if app.platformName() != "offscreen" or os.name != "nt":
        return []
    fonts = Path(os.environ.get("WINDIR") or os.environ.get("SystemRoot") or "C:/Windows") / "Fonts"
    families = set(QFontDatabase.families())
    added: list[int] = []
    if "Segoe UI" not in families:
        segoe_path = fonts / "segoeui.ttf"
        fid = QFontDatabase.addApplicationFont(str(segoe_path))
        if fid < 0:
            raise RuntimeError(f"The offscreen self-check could not load Windows UI font: {segoe_path}")
        added.append(fid)
    # The English toolbar still includes the Chinese language switch.
    if "Microsoft YaHei" not in families and "Microsoft YaHei UI" not in families:
        yahei_path = fonts / "msyh.ttc"
        if yahei_path.is_file():
            fid = QFontDatabase.addApplicationFont(str(yahei_path))
            if fid >= 0:
                added.append(fid)
    return added


def self_check(arguments):
    import json
    from pathlib import Path
    import time
    import numpy as np
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    from photocoach import __version__
    from photocoach.app import MainWindow, configure_appearance
    from photocoach.detail import DetailControls
    from photocoach.edit_controls import EditComboBox, EditSlider, SliderValueEdit
    from photocoach.imaging import dependency_versions, export_image, quantize_srgb
    from photocoach.adjustments import render_photo
    from photocoach.state import EditValues
    from photocoach.safe_io import sha256_file
    from photocoach.settings import SettingsStore
    import tifffile

    output_arg, raw_arg = _validate_self_check_args(arguments)
    output = Path(output_arg).resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    source = Path(raw_arg).resolve() if raw_arg is not None else None
    if source is not None and not source.is_file():
        raise FileNotFoundError(f"RAW source file not found: {source}")
    output.mkdir(parents=True, exist_ok=False)

    class NoCredentials:
        def read(self, *_):
            raise AssertionError('Bundle verification must not read credentials')

    app = None
    window = None
    failed = False

    def idle():
        deadline = time.monotonic() + 180
        while (window._active or window._pending or window._pending_detail or window._render_timer.isActive()
               or window._detail_timer.isActive() or window._settle_timer.isActive()):
            app.processEvents()
            if time.monotonic() > deadline:
                raise TimeoutError('Bundled RAW rendering did not finish')
            time.sleep(.002)
        app.processEvents()

    try:
        app = QApplication.instance() or QApplication([])
        _register_offscreen_windows_fonts(app)
        configure_appearance(app)
        window = MainWindow(settings_store=SettingsStore(output / 'isolated-settings.json'), credentials=NoCredentials())
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        window.network_pool.start = lambda *_: (_ for _ in ()).throw(AssertionError('No network in bundle verification'))
        window.resize(1280, 800)
        window.show()
        report = dict(version=__version__, dependencies=dependency_versions(), frozen=bool(getattr(sys, 'frozen', False)),
                      provider_calls=0, raw_checked=False)
        app.processEvents()
        assert not window.windowIcon().isNull()
        sliders = window.findChildren(EditSlider)
        fields = window.findChildren(SliderValueEdit)
        assert len(fields) == len(sliders) == 40 and {field.slider for field in fields} == set(sliders)
        assert all(
            s.accessibleName() and "F2" in s.accessibleDescription()
            and (sys.platform != "darwin" or "Return" in s.accessibleDescription())
            for s in sliders
        )
        selectors = window.edit_scroll.findChildren(EditComboBox)
        assert len(selectors) == 6
        report.update(precision_fields=len(fields), wheel_safe_selectors=len(selectors))
        assert window.home.isVisible() and not window.editor_page.isVisible()
        sample = window.home.sample
        assert not sample.before.isNull() and sample.before != sample.after
        assert not sample.compare.icon().pixmap(18, 18).isNull()
        assert window.grab().save(str(output / 'startup.png'))
        sample.compare.click()
        sample.setValue(35)
        assert sample.isEnabled() and sample.compare.isChecked() and window.store.current is None
        assert sample.lesson.isVisible() and "midtones" in sample.effect.text()
        assert window.grab().save(str(output / 'comparison.png'))
        sample.compare.click()
        report.update(gallery_checked=True)
        linear = np.repeat(np.linspace(.01, .8, 320, dtype=np.float32)[None, :, None], 240, axis=0)
        linear = np.repeat(linear, 3, axis=2)
        rendered = render_photo(linear, EditValues(detail=DetailControls(sharpening=60)))
        export_image(output / 'export-check.tif', rendered)
        assert np.array_equal(tifffile.imread(output / 'export-check.tif'), quantize_srgb(rendered, bits=16))
        if source is not None:
            digest = sha256_file(source)
            window.open_raw(source); idle()
            assert window.store.current is not None and window.store.current.photo_id == digest
            assert window.editor_page.isVisible() and not window.home.isVisible()
            assert not window.preview.session_thumbnail().isNull()
            width = window.preview.width()
            window.focus_button.click()
            idle()
            assert window.tabs.isHidden() and window.preview.width() > width
            assert window.grab().save(str(output / 'focus-view.png'))
            window.focus_button.click()
            idle()
            assert window.tabs.isVisible() and window.preview.width() == width
            field = window.exposure_label.value
            assert field.isEnabled() and field.slider is window.exposure_slider
            field.setText("0.25")
            app.sendEvent(field, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
            idle()
            assert window.store.current.exposure_ev == .25 and window.light_section.adjusted.isVisible()
            window.undo()
            idle()
            assert window.store.current.exposure_ev == 0.0 and window.light_section.adjusted.isHidden()
            report.update(focus_checked=True, precision_undo=True)
            slider = window.exposure_slider
            for repeat in range(12):
                app.sendEvent(slider, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right,
                                                Qt.KeyboardModifier.NoModifier, "", repeat > 0))
            app.sendEvent(slider, QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
            idle()
            assert window.store.current.exposure_ev == .12 and len(window.store.undo_stack) == 1
            assert not window.store.gesture_active and not slider.isSliderDown()
            window.undo()
            idle()
            assert window.store.current.exposure_ev == 0.0 and not window.store.undo_stack
            report.update(held_key_undo=True)
            window.preview.actual_size(); idle()
            window._locate_control("detail.sharpening")
            idle()
            field = window.detail_editor.labels['sharpening'].value
            field.setText("80")
            app.sendEvent(field, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
            idle()
            assert window.preview.quality == 'Full detail'
            assert window.store.current.detail.sharpening == 80
            viewport = window.edit_scroll.viewport()
            panel = window.edit_scroll.widget()
            hbar = window.edit_scroll.horizontalScrollBar()
            vbar = window.edit_scroll.verticalScrollBar()
            for name, widget in (('field', field), ('field.slider', field.slider)):
                top_left = widget.mapTo(viewport, widget.rect().topLeft())
                bottom_right = widget.mapTo(viewport, widget.rect().bottomRight())
                details = (
                    f"{name}: visible={widget.isVisible()} rect={widget.rect().getRect()} "
                    f"topLeft={top_left.x()},{top_left.y()} bottomRight={bottom_right.x()},{bottom_right.y()} "
                    f"viewport={viewport.rect().getRect()} panel={panel.size().width()}x{panel.size().height()} "
                    f"panel_min_hint_w={panel.minimumSizeHint().width()} "
                    f"hbar={hbar.value()}/{hbar.maximum()} vbar={vbar.value()}/{vbar.maximum()}"
                )
                assert widget.isVisible(), details
                assert viewport.rect().contains(top_left), details
                assert viewport.rect().contains(bottom_right), details
            report.update(sharpening_visible=True)
            assert window.grab().save(str(output / 'raw-detail.png'))
            session = window.store.current
            window.home_button.click()
            assert window.home.isVisible() and window.home.resume.isVisible()
            assert source.name in window.home.resume.accessibleDescription()
            window.home.resume.click()
            assert window.editor_page.isVisible() and window.store.current is session
            window.undo(); idle()
            assert window.store.current.detail == DetailControls()
            assert sha256_file(source) == digest
            report.update(raw_checked=True, source_unchanged=True, sharpening_undo=True, resume_checked=True)
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    except BaseException:
        failed = True
        raise
    finally:
        if window is not None:
            try:
                window._close_approved = True
                window.close()
                if not failed:
                    idle()
                if app is not None:
                    app.processEvents()
            except Exception:
                if not failed:
                    raise
                if sys.stderr is not None:
                    try:
                        traceback.print_exc(file=sys.stderr)
                        sys.stderr.flush()
                    except Exception:
                        pass
        elif app is not None and not failed:
            app.processEvents()
    return 0


def run_self_check_cli(arguments) -> int:
    """Run --self-check and convert failures to clean non-zero exit codes for --windowed builds."""
    try:
        _validate_self_check_args(arguments)
    except ValueError as exc:
        _write_stderr(f"{exc}\n")
        _flush_stream(sys.stdout)
        return 2
    try:
        result = self_check(arguments)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            _flush_stream(sys.stdout)
            _flush_stream(sys.stderr)
            return 0
        if isinstance(code, bool):
            _flush_stream(sys.stdout)
            _flush_stream(sys.stderr)
            return 1 if code else 0
        if isinstance(code, int):
            _flush_stream(sys.stdout)
            _flush_stream(sys.stderr)
            return code
        _write_stderr(f"{code}\n")
        _flush_stream(sys.stdout)
        return 1
    except Exception:
        if sys.stderr is not None:
            try:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
            except Exception:
                pass
        _flush_stream(sys.stdout)
        return 1
    _flush_stream(sys.stdout)
    _flush_stream(sys.stderr)
    if result is None:
        return 0
    if isinstance(result, bool):
        return 1 if result else 0
    if isinstance(result, int):
        return result
    _write_stderr(f"{result}\n")
    return 1


if __name__ == '__main__':
    freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == '--self-check':
        raise SystemExit(run_self_check_cli(sys.argv[2:]))
    from photocoach.app import main
    raise SystemExit(main())
