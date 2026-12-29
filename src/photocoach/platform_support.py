"""Central operating-system guards shared by settings, credentials, local AI, theme, and shortcuts.

Every helper accepts an optional ``platform`` override (``"windows"``, ``"darwin"``,
or ``"posix"``) so macOS/Linux behaviour is unit-testable on any host. Nothing here
touches the network, writes files, or reads credentials.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Mapping

APP_DIR_NAME = "PhotoCoach"
WINDOWS = "windows"
DARWIN = "darwin"
POSIX = "posix"
_PLATFORMS = frozenset((WINDOWS, DARWIN, POSIX))


class AppDataLocationError(ValueError):
    """The per-user data folder cannot be resolved safely (message never includes the path)."""

    def __init__(self) -> None:
        super().__init__("The per-user PhotoCoach data folder is unavailable.")


def current_platform(platform: str | None = None) -> str:
    if platform is not None:
        if platform not in _PLATFORMS:
            raise ValueError("Unknown platform.")
        return platform
    if os.name == "nt":
        return WINDOWS
    if sys.platform == "darwin":
        return DARWIN
    return POSIX


def is_windows(platform: str | None = None) -> bool:
    return current_platform(platform) == WINDOWS


def is_macos(platform: str | None = None) -> bool:
    return current_platform(platform) == DARWIN


def app_data_dir(
    *,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | str | None = None,
) -> Path:
    """Return the per-user PhotoCoach folder without creating it.

    - Windows: ``%LOCALAPPDATA%/PhotoCoach`` (must be an absolute path; strict, unchanged).
    - macOS: ``~/Library/Application Support/PhotoCoach``.
    - Linux/other POSIX: ``$XDG_DATA_HOME/PhotoCoach`` (only if absolute, per the XDG spec)
      or ``~/.local/share/PhotoCoach``.
    """
    plat = current_platform(platform)
    env = os.environ if environ is None else environ
    if plat == WINDOWS:
        local = env.get("LOCALAPPDATA", "")
        if not local or not Path(local).is_absolute():
            raise AppDataLocationError()
        return Path(local) / APP_DIR_NAME
    if plat == POSIX:
        xdg = env.get("XDG_DATA_HOME", "")
        if xdg and Path(xdg).is_absolute():
            return Path(xdg) / APP_DIR_NAME
    try:
        base_home = Path(home) if home is not None else Path.home()
    except (RuntimeError, KeyError, OSError):
        raise AppDataLocationError() from None
    if not str(base_home) or not base_home.is_absolute():
        raise AppDataLocationError()
    if plat == DARWIN:
        return base_home / "Library" / "Application Support" / APP_DIR_NAME
    return base_home / ".local" / "share" / APP_DIR_NAME


# ---------------------------------------------------------------------------
# Ollama discovery
# ---------------------------------------------------------------------------

def ollama_candidate_paths(
    *,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | str | None = None,
) -> tuple[Path, ...]:
    """Well-known Ollama install locations checked after ``PATH`` (in priority order)."""
    plat = current_platform(platform)
    env = os.environ if environ is None else environ
    if plat == WINDOWS:
        local = env.get("LOCALAPPDATA", "")
        if local and Path(local).is_absolute():
            return (Path(local) / "Programs" / "Ollama" / "ollama.exe",)
        return ()
    candidates: list[Path] = []
    if plat == DARWIN:
        candidates.append(Path("/Applications/Ollama.app/Contents/Resources/ollama"))
        try:
            base_home = Path(home) if home is not None else Path.home()
            if base_home.is_absolute():
                candidates.append(base_home / "Applications" / "Ollama.app" / "Contents" / "Resources" / "ollama")
        except (RuntimeError, KeyError, OSError):
            pass
        candidates.append(Path("/opt/homebrew/bin/ollama"))
    candidates.append(Path("/usr/local/bin/ollama"))
    if plat == POSIX:
        candidates.append(Path("/usr/bin/ollama"))
    return tuple(candidates)


def macos_ollama_app_installed(*, platform: str | None = None, home: Path | str | None = None) -> bool:
    """True if the menu-bar Ollama.app (which serves 127.0.0.1:11434 itself) is installed."""
    if not is_macos(platform):
        return False
    try:
        if Path("/Applications/Ollama.app").is_dir():
            return True
    except OSError:
        pass
    try:
        base_home = Path(home) if home is not None else Path.home()
        if base_home.is_absolute() and (base_home / "Applications" / "Ollama.app").is_dir():
            return True
    except (RuntimeError, KeyError, OSError):
        pass
    return False


def subprocess_no_window_flags(*, platform: str | None = None) -> int:
    """Return ``subprocess.CREATE_NO_WINDOW`` on Windows, else ``0``."""
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if is_windows(platform) else 0


def ollama_download_url(*, platform: str | None = None) -> str:
    plat = current_platform(platform)
    if plat == WINDOWS:
        return "https://ollama.com/download/windows"
    if plat == DARWIN:
        return "https://ollama.com/download/mac"
    return "https://ollama.com/download/linux"


def ollama_download_hint(*, platform: str | None = None) -> str:
    """Short host-only form used in fixed error text (no scheme)."""
    return ollama_download_url(platform=platform).removeprefix("https://")


def ollama_executable_filter(*, platform: str | None = None) -> str:
    if is_windows(platform):
        return "Ollama (ollama.exe);;All files (*)"
    return "Ollama (ollama);;All files (*)"


# ---------------------------------------------------------------------------
# User-facing wording
# ---------------------------------------------------------------------------

def device_label(*, platform: str | None = None) -> tuple[str, str]:
    """(English, Chinese) noun phrase for the local machine: "this PC" / "this Mac" / "this device"."""
    plat = current_platform(platform)
    if plat == WINDOWS:
        return "this PC", "本机"
    if plat == DARWIN:
        return "this Mac", "本机 Mac"
    return "this device", "本设备"


def credential_store_name(*, platform: str | None = None) -> tuple[str, str]:
    """(English, Chinese) name of the OS secret store used for saved API keys."""
    plat = current_platform(platform)
    if plat == WINDOWS:
        return "Windows Credential Manager", "Windows 凭据管理器"
    if plat == DARWIN:
        return "macOS Keychain", "macOS 钥匙串"
    return "System credential storage", "系统凭据存储"


_REDO_PAIR_PATTERN = re.compile(r"(?<![A-Za-z0-9_])Ctrl\+Shift\+Z / Y(?![A-Za-z0-9_])")
_SHORTCUT_MODS_PATTERN = re.compile(r"(?<![A-Za-z0-9_])Ctrl\+((?:Shift\+|Alt\+)+)")
_SHORTCUT_CTRL_PATTERN = re.compile(r"(?<![A-Za-z0-9_])Ctrl\+")
_SHORTCUT_SPACED_PATTERN = re.compile(r"(?<![A-Za-z0-9_])Ctrl \+")


def native_shortcut_text(text: str, *, platform: str | None = None) -> str:
    """Rewrite ``Ctrl+…`` shortcut labels to the platform-native form.

    Qt maps ``Ctrl`` in key sequences and ``ControlModifier`` to the Command key on
    macOS, so labels must say ``⌘`` there. Windows/Linux text is returned unchanged.
    Examples on macOS: ``Ctrl+Z`` → ``⌘Z``, ``Ctrl+Shift+Z`` → ``⇧⌘Z``,
    ``Ctrl+Shift+Z / Y`` → ``⇧⌘Z / ⌘Y``, ``Ctrl+Enter`` → ``⌘Return``,
    ``Ctrl + wheel`` → ``⌘ + wheel``, ``按Ctrl+Z`` → ``按⌘Z``.
    """
    if not isinstance(text, str) or not is_macos(platform) or "Ctrl" not in text:
        return text

    def _replace_mods(match: re.Match[str]) -> str:
        extra = match.group(1) or ""
        prefix = ""
        if "Alt+" in extra:
            prefix += "⌥"
        if "Shift+" in extra:
            prefix += "⇧"
        return prefix + "⌘"

    converted = _REDO_PAIR_PATTERN.sub("⇧⌘Z / ⌘Y", text)
    converted = _SHORTCUT_MODS_PATTERN.sub(_replace_mods, converted)
    converted = _SHORTCUT_CTRL_PATTERN.sub("⌘", converted)
    converted = _SHORTCUT_SPACED_PATTERN.sub("⌘ +", converted)
    return converted.replace("⌘Enter", "⌘Return")


def shortcut_modifier_label(*, platform: str | None = None) -> str:
    return "⌘" if is_macos(platform) else "Ctrl+"


# ---------------------------------------------------------------------------
# Appearance
# ---------------------------------------------------------------------------

_WINDOWS_FONTS = ("'Segoe UI'", "'Microsoft YaHei'")
_MAC_FONTS = ("'SF Pro Text'", "'PingFang SC'", "'Helvetica Neue'")


def ui_font_stack(*, platform: str | None = None) -> str:
    """CSS font-family stack; native fonts lead on each platform (Windows order unchanged)."""
    if is_macos(platform):
        families = (*_MAC_FONTS, *_WINDOWS_FONTS)
    else:
        families = ("'Segoe UI'", "'Microsoft YaHei'", "'PingFang SC'", "'SF Pro Text'", "'Helvetica Neue'")
    return ",".join((*families, "sans-serif"))


def window_icon_filename(*, platform: str | None = None) -> str:
    return "PhotoCoach.png" if is_macos(platform) else "PhotoCoach.ico"
