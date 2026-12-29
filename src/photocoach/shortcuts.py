"""Platform-aware window shortcut registration and help-dialog opening."""
from __future__ import annotations

from PySide6.QtGui import QKeySequence, QShortcut


def register_window_shortcuts(window) -> list[QShortcut]:
    """Bind Undo/Redo/Save/Open using ``QKeySequence.StandardKey`` plus Redo aliases and F1.

    Duplicate sequences are skipped using portable text so Qt never emits ambiguous
    shortcut errors (for example, macOS maps ``StandardKey.Redo`` to ``⇧⌘Z`` while
    Windows maps it to ``Ctrl+Y``).
    """
    specs: list[tuple[QKeySequence.StandardKey | str, object]] = [
        (QKeySequence.StandardKey.Undo, window.undo),
        (QKeySequence.StandardKey.Redo, window.redo),
        ("Ctrl+Shift+Z", window.redo),
        ("Ctrl+Y", window.redo),
        (QKeySequence.StandardKey.Save, window.save_project),
        (QKeySequence.StandardKey.Open, window.choose_raw),
        ("F1", window._show_shortcuts_help),
    ]
    seen: set[str] = set()
    shortcuts: list[QShortcut] = []
    for spec, callback in specs:
        sequence = QKeySequence(spec)
        portable = sequence.toString(QKeySequence.SequenceFormat.PortableText)
        if not portable or portable in seen:
            continue
        seen.add(portable)
        # A hidden editor page must not receive Undo, Redo or Save from the launcher.
        global_action = spec in (QKeySequence.StandardKey.Open, "F1")
        shortcut = QShortcut(sequence, window if global_action else getattr(window, "editor_page", window))
        shortcut.activated.connect(callback)
        shortcuts.append(shortcut)
    return shortcuts


def show_shortcuts_help(window) -> None:
    """Display and raise the modeless shortcuts sheet in the active UI language."""
    from .i18n import get_language

    window.shortcuts_dialog.set_language(get_language())
    window.shortcuts_dialog.show()
    window.shortcuts_dialog.raise_()
    window.shortcuts_dialog.activateWindow()
