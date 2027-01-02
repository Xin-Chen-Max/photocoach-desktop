"""Regression tests for packaging/desktop_entry.py self-check geometry and exit handling."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import runpy
import sys
import types

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFontDatabase, QKeyEvent
from PySide6.QtWidgets import QApplication

from photocoach.app import MainWindow, configure_appearance
from photocoach.settings import SettingsStore


_DESKTOP_ENTRY_PATH = Path(__file__).resolve().parents[1] / "packaging" / "desktop_entry.py"


def _load_desktop_entry():
    spec = importlib.util.spec_from_file_location("photocoach_desktop_entry_under_test", _DESKTOP_ENTRY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sharpening_locate_full_containment_and_no_horizontal_overflow(tmp_path: Path, monkeypatch):
    entry = _load_desktop_entry()
    app = QApplication.instance() or QApplication([])
    entry._register_offscreen_windows_fonts(app)
    configure_appearance(app)

    class NoCredentials:
        def read(self, *_):
            raise AssertionError("Self-check must not read credentials")

    window = MainWindow(
        settings_store=SettingsStore(tmp_path / "isolated-settings.json"),
        credentials=NoCredentials(),
    )
    monkeypatch.setattr(window, "request_preview", lambda: None)
    monkeypatch.setattr(window, "request_detail", lambda: None)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.network_pool.start = lambda *_: (_ for _ in ()).throw(AssertionError("No network in self-check"))
    window.resize(1280, 800)
    window.show()
    try:
        window.store.activate(Path("synthetic.NEF"), "photo-r47")
        window._set_controls(True)
        window._show_editor()
        app.processEvents()

        # Passive navigation: locate must reveal detail.sharpening without altering edit state.
        window._locate_control("detail.sharpening")
        app.processEvents()
        app.processEvents()
        assert window.store.current.detail.sharpening == 0.0

        field = window.detail_editor.labels["sharpening"].value
        field.setText("80")
        app.sendEvent(field, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        app.processEvents()
        app.processEvents()
        assert window.store.current.detail.sharpening == 80.0

        viewport = window.edit_scroll.viewport()
        panel = window.edit_scroll.widget()
        hbar = window.edit_scroll.horizontalScrollBar()
        assert hbar.value() == 0 and hbar.maximum() == 0
        assert panel.minimumSizeHint().width() <= viewport.width()

        for widget in (field, field.slider):
            assert widget.isVisible()
            assert viewport.rect().contains(widget.mapTo(viewport, widget.rect().topLeft()))
            assert viewport.rect().contains(widget.mapTo(viewport, widget.rect().bottomRight()))
    finally:
        window._close_approved = True
        window.close()
        window.deleteLater()
        app.processEvents()


def test_register_offscreen_windows_fonts_only_applies_to_windows_offscreen(monkeypatch):
    entry = _load_desktop_entry()

    class FakeApp:
        def __init__(self, name: str):
            self._name = name

        def platformName(self) -> str:
            return self._name

    calls: list[str] = []
    monkeypatch.setattr(QFontDatabase, "addApplicationFont", lambda path: (calls.append(path), 1)[1])

    # Native platform name must be a complete no-op.
    assert entry._register_offscreen_windows_fonts(FakeApp("windows")) == []
    assert calls == []

    # Non-Windows offscreen must be a no-op.
    monkeypatch.setitem(sys.modules, "os", types.SimpleNamespace(name="posix", environ=os.environ))
    assert entry._register_offscreen_windows_fonts(FakeApp("offscreen")) == []
    assert calls == []

    # Windows offscreen with missing font DB raises cleanly instead of weakening assertions.
    monkeypatch.setitem(sys.modules, "os", types.SimpleNamespace(name="nt", environ=os.environ))
    monkeypatch.setattr(QFontDatabase, "families", lambda: [])
    monkeypatch.setattr(QFontDatabase, "addApplicationFont", lambda _path: -1)
    with pytest.raises(RuntimeError, match="could not load Windows UI font"):
        entry._register_offscreen_windows_fonts(FakeApp("offscreen"))


def test_register_offscreen_windows_fonts_is_idempotent(monkeypatch):
    entry = _load_desktop_entry()

    class FakeOffscreenApp:
        def platformName(self) -> str:
            return "offscreen"

    calls: list[str] = []
    monkeypatch.setitem(sys.modules, "os", types.SimpleNamespace(name="nt", environ=os.environ))
    monkeypatch.setattr(QFontDatabase, "families", lambda: ["Segoe UI", "Microsoft YaHei"])
    monkeypatch.setattr(QFontDatabase, "addApplicationFont", lambda path: (calls.append(path), 1)[1])

    assert entry._register_offscreen_windows_fonts(FakeOffscreenApp()) == []
    assert calls == []


@pytest.mark.parametrize("bad_args", [[], [""], ["out", ""], ["out", "raw.NEF", "extra"]])
def test_run_self_check_cli_rejects_invalid_args(bad_args, capsys):
    entry = _load_desktop_entry()
    code = entry.run_self_check_cli(bad_args)
    captured = capsys.readouterr()
    assert code == 2
    assert "Usage: --self-check" in captured.err


def test_run_self_check_cli_missing_raw_fails_fast_without_report(tmp_path: Path, capsys):
    entry = _load_desktop_entry()
    out_dir = tmp_path / "missing-raw-out"
    missing_raw = tmp_path / "does-not-exist.NEF"

    code = entry.run_self_check_cli([str(out_dir), str(missing_raw)])
    captured = capsys.readouterr()

    assert code == 1
    assert "FileNotFoundError" in captured.err
    assert str(missing_raw.resolve()) in captured.err
    assert not (out_dir / "report.json").exists()
    assert not out_dir.exists()


def test_run_self_check_cli_existing_dir_preserves_sentinel(tmp_path: Path, capsys):
    entry = _load_desktop_entry()
    existing = tmp_path / "existing-out"
    existing.mkdir()
    sentinel = existing / "sentinel.txt"
    payload = b"R47 sentinel payload - untouched"
    sentinel.write_bytes(payload)
    mtime_pre = sentinel.stat().st_mtime_ns

    code = entry.run_self_check_cli([str(existing)])
    captured = capsys.readouterr()

    assert code == 1
    assert "FileExistsError" in captured.err
    assert sentinel.read_bytes() == payload
    assert sentinel.stat().st_mtime_ns == mtime_pre
    assert sorted(p.name for p in existing.iterdir()) == ["sentinel.txt"]


@pytest.mark.parametrize(
    "exc_factory, expected_text",
    [
        (lambda: AssertionError("injected self-check assertion"), "AssertionError"),
        (lambda: RuntimeError("injected runtime boom"), "RuntimeError"),
        (lambda: TimeoutError("injected timeout"), "TimeoutError"),
    ],
)
def test_run_self_check_cli_converts_internal_exceptions_to_exit_1(monkeypatch, capsys, tmp_path: Path, exc_factory, expected_text):
    entry = _load_desktop_entry()
    out_dir = tmp_path / "injected-out"

    def boom(_arguments):
        raise exc_factory()

    monkeypatch.setattr(entry, "self_check", boom)
    code = entry.run_self_check_cli([str(out_dir)])
    captured = capsys.readouterr()

    assert code == 1
    assert expected_text in captured.err
    assert not (out_dir / "report.json").exists()


def test_run_self_check_cli_normalizes_system_exit(monkeypatch, capsys):
    entry = _load_desktop_entry()

    monkeypatch.setattr(entry, "self_check", lambda _a: (_ for _ in ()).throw(SystemExit(3)))
    assert entry.run_self_check_cli(["out"]) == 3

    monkeypatch.setattr(entry, "self_check", lambda _a: (_ for _ in ()).throw(SystemExit("fatal message")))
    assert entry.run_self_check_cli(["out"]) == 1
    assert "fatal message" in capsys.readouterr().err

    monkeypatch.setattr(entry, "self_check", lambda _a: (_ for _ in ()).throw(SystemExit(None)))
    assert entry.run_self_check_cli(["out"]) == 0


def test_run_self_check_cli_survives_none_stderr_and_stdout(monkeypatch):
    entry = _load_desktop_entry()
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdout", None)

    assert entry.run_self_check_cli([]) == 2

    def boom(_arguments):
        raise AssertionError("windowed no-stderr failure")

    monkeypatch.setattr(entry, "self_check", boom)
    assert entry.run_self_check_cli(["out"]) == 1


def test_self_check_skips_idle_wait_when_aborting_and_handles_close_error(monkeypatch, tmp_path: Path):
    entry = _load_desktop_entry()
    out_dir = tmp_path / "teardown-out"
    events: list[str] = []

    class FakeWindow:
        def __init__(self, **_kwargs):
            events.append("init")
            self._close_approved = False
            self._active = True  # Would hang idle() if called on abort.
            self._pending = False
            self._pending_detail = False
            self.network_pool = types.SimpleNamespace(start=None)

        def setAttribute(self, *_args):
            pass

        def resize(self, *_args):
            raise RuntimeError("boom during setup")

        def close(self):
            events.append("close")
            raise RuntimeError("close failure during abort")

    import photocoach.app as app_mod

    monkeypatch.setattr(app_mod, "MainWindow", FakeWindow)
    monkeypatch.setattr(app_mod, "configure_appearance", lambda _app: None)

    code = entry.run_self_check_cli([str(out_dir)])
    assert code == 1
    assert events == ["init", "close"]
    assert not (out_dir / "report.json").exists()


def test_self_check_setup_error_before_window_creation_exits_cleanly(monkeypatch, tmp_path: Path):
    entry = _load_desktop_entry()
    out_dir = tmp_path / "pre-window-out"

    import photocoach.app as app_mod

    def fail_window(**_kwargs):
        raise RuntimeError("cannot create MainWindow")

    monkeypatch.setattr(app_mod, "MainWindow", fail_window)
    monkeypatch.setattr(app_mod, "configure_appearance", lambda _app: None)

    code = entry.run_self_check_cli([str(out_dir)])
    assert code == 1
    assert not (out_dir / "report.json").exists()


def test_desktop_entry_normal_gui_launch_delegates_to_app_main(monkeypatch):
    called: list[str] = []
    fake_app = types.ModuleType("photocoach.app")
    fake_app.main = lambda: (called.append("app.main"), 42)[1]
    monkeypatch.setitem(sys.modules, "photocoach.app", fake_app)
    monkeypatch.setattr(sys, "argv", [str(_DESKTOP_ENTRY_PATH)])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(_DESKTOP_ENTRY_PATH), run_name="__main__")

    assert exc_info.value.code == 42
    assert called == ["app.main"]
