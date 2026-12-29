"""Regression tests for centralized platform helpers, shortcut registration, and theme."""
from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QMainWindow

from photocoach import platform_support as ps
from photocoach import shortcuts
from photocoach import theme


def test_app_data_dir_windows_darwin_and_posix(tmp_path):
    win_local = tmp_path / "win-local"
    assert ps.app_data_dir(platform="windows", environ={"LOCALAPPDATA": str(win_local)}) == win_local / "PhotoCoach"
    for bad in ("", "relative/path"):
        with pytest.raises(ps.AppDataLocationError) as caught:
            ps.app_data_dir(platform="windows", environ={"LOCALAPPDATA": bad})
        assert "relative/path" not in str(caught.value)
    with pytest.raises(ps.AppDataLocationError):
        ps.app_data_dir(platform="windows", environ={})

    fake_home = tmp_path / "home"
    assert (
        ps.app_data_dir(platform="darwin", environ={}, home=fake_home)
        == fake_home / "Library" / "Application Support" / "PhotoCoach"
    )

    xdg = tmp_path / "xdg-data"
    # Explicit absolute XDG_DATA_HOME works even when HOME is unset/unavailable.
    assert ps.app_data_dir(platform="posix", environ={"XDG_DATA_HOME": str(xdg)}) == xdg / "PhotoCoach"
    # Relative XDG_DATA_HOME is ignored per XDG spec and falls back to ~/.local/share.
    assert (
        ps.app_data_dir(platform="posix", environ={"XDG_DATA_HOME": "relative"}, home=fake_home)
        == fake_home / ".local" / "share" / "PhotoCoach"
    )


def test_default_models_dir_and_connection_store_without_localappdata(monkeypatch, tmp_path):
    from photocoach.connections import ConnectionStore
    from photocoach.local_runtime import default_models_dir

    fake_home = tmp_path / "mac-home"
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(ps, "current_platform", lambda platform=None: platform or "darwin")

    expected = fake_home / "Library" / "Application Support" / "PhotoCoach"
    assert default_models_dir() == expected / "models"
    assert ConnectionStore().path == expected / "settings.json"


def test_ollama_paths_urls_filters_and_labels(tmp_path):
    mac_paths = ps.ollama_candidate_paths(platform="darwin", environ={}, home=tmp_path)
    assert Path("/Applications/Ollama.app/Contents/Resources/ollama") in mac_paths
    assert Path("/opt/homebrew/bin/ollama") in mac_paths
    assert Path("/usr/local/bin/ollama") in mac_paths
    assert ps.ollama_download_url(platform="darwin") == "https://ollama.com/download/mac"
    assert ps.ollama_download_hint(platform="darwin") == "ollama.com/download/mac"
    assert ps.ollama_download_url(platform="windows") == "https://ollama.com/download/windows"
    assert ps.ollama_executable_filter(platform="darwin") == "Ollama (ollama);;All files (*)"
    assert ps.ollama_executable_filter(platform="windows") == "Ollama (ollama.exe);;All files (*)"

    win_paths = ps.ollama_candidate_paths(platform="windows", environ={"LOCALAPPDATA": str(tmp_path)})
    assert win_paths == (tmp_path / "Programs" / "Ollama" / "ollama.exe",)

    assert ps.device_label(platform="windows") == ("this PC", "本机")
    assert ps.device_label(platform="darwin") == ("this Mac", "本机 Mac")
    assert ps.device_label(platform="posix") == ("this device", "本设备")
    assert ps.credential_store_name(platform="darwin") == ("macOS Keychain", "macOS 钥匙串")
    assert ps.credential_store_name(platform="windows") == ("Windows Credential Manager", "Windows 凭据管理器")


@pytest.mark.parametrize(
    "raw,expected_mac",
    [
        ("Ctrl+Z", "⌘Z"),
        ("Ctrl+Shift+Z / Y", "⇧⌘Z / ⌘Y"),
        ("Ctrl+Shift+Z", "⇧⌘Z"),
        ("Ctrl+Alt+S", "⌥⌘S"),
        ("Ctrl+O", "⌘O"),
        ("Ctrl+S", "⌘S"),
        ("Ctrl+Enter", "⌘Return"),
        ("Arrows / Ctrl+Arrows", "Arrows / ⌘Arrows"),
        ("方向键 / Ctrl+方向键", "方向键 / ⌘方向键"),
        ("Ctrl+Left/Right", "⌘Left/Right"),
        ("Ctrl+←/→", "⌘←/→"),
        ("Ctrl + Wheel", "⌘ + Wheel"),
        ("Ctrl + wheel: zoom", "⌘ + wheel: zoom"),
        ("Ctrl + 滚轮：缩放", "⌘ + 滚轮：缩放"),
        ("按Ctrl+Z撤销", "按⌘Z撤销"),
        ("MyCtrl+Z", "MyCtrl+Z"),
    ],
)
def test_native_shortcut_text(raw, expected_mac):
    assert ps.native_shortcut_text(raw, platform="darwin") == expected_mac
    assert ps.native_shortcut_text(raw, platform="windows") == raw
    assert ps.native_shortcut_text(raw, platform="posix") == raw


def test_theme_icon_and_font_stack_per_platform(tmp_path):
    assert ps.window_icon_filename(platform="darwin") == "PhotoCoach.png"
    assert ps.window_icon_filename(platform="windows") == "PhotoCoach.ico"
    assert ps.ui_font_stack(platform="darwin").startswith("'SF Pro Text','PingFang SC','Helvetica Neue'")
    assert ps.ui_font_stack(platform="windows").startswith("'Segoe UI','Microsoft YaHei'")

    mac_qss = theme.build_stylesheet(tmp_path, platform="darwin")
    win_qss = theme.build_stylesheet(tmp_path, platform="windows")
    assert "font-family:'SF Pro Text','PingFang SC','Helvetica Neue'" in mac_qss
    assert "font-family:'Segoe UI','Microsoft YaHei'" in win_qss
    assert "@fonts@" not in mac_qss and "@assets@" not in mac_qss


def test_register_window_shortcuts_uses_standard_keys_and_deduplicates():
    app = QApplication.instance() or QApplication([])
    win = QMainWindow()
    calls = []
    win.undo = lambda: calls.append("undo")
    win.redo = lambda: calls.append("redo")
    win.save_project = lambda: calls.append("save")
    win.choose_raw = lambda: calls.append("open")
    win._show_shortcuts_help = lambda: calls.append("help")

    registered = shortcuts.register_window_shortcuts(win)
    portable = [s.key().toString(QKeySequence.SequenceFormat.PortableText) for s in registered]
    assert len(portable) == len(set(portable)), portable
    for expected in (
        QKeySequence.StandardKey.Undo,
        QKeySequence.StandardKey.Redo,
        QKeySequence.StandardKey.Save,
        QKeySequence.StandardKey.Open,
    ):
        assert QKeySequence(expected).toString(QKeySequence.SequenceFormat.PortableText) in portable
    assert "F1" in portable
    assert "Ctrl+Shift+Z" in portable and "Ctrl+Y" in portable

    for s in registered:
        s.activated.emit()
    assert "undo" in calls and "save" in calls and "open" in calls and "help" in calls
    assert calls.count("redo") == 2
    win.close()
    win.deleteLater()
    app.processEvents()
