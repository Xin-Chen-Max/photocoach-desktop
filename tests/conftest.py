"""Keep automatic tests away from the user's real connection settings."""

import os
import pytest


@pytest.fixture
def agent_workflow():
    """Minimal valid provider plan for transport tests; no live model judgment."""
    return dict(version=1, decision="recommend", objective="Compare one reversible brightness trial.",
        findings=[dict(region="whole", observation="The supplied preview is dark.",
                       interpretation="Test a modest lift and let the user judge.", category="technical", confidence="medium")],
        checks=[dict(region="whole", metric="visual", direction="visual", expectation="Compare texture and tonal separation.")],
        uncertainty="A reduced preview cannot establish RAW recoverability or aesthetic quality.")


@pytest.fixture(scope="session", autouse=True)
def qt_application_session():
    """Own Qt until every GUI fixture has finished, then destroy it explicitly.

    Leaving QWidget/Python wrappers alive until interpreter finalization can
    abort Windows ucrtbase after pytest has already printed its result.
    Register Windows darkroom fonts once per offscreen session so per-test
    add/removeApplicationFont cycles cannot poison Qt's QFontCache.
    """
    import os
    from pathlib import Path
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QFontDatabase
    from PySide6.QtWidgets import QApplication
    from shiboken6 import delete, isValid
    app = QApplication.instance() or QApplication([])
    session_font_ids: list[int] = []
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        for font_path in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/msyh.ttc"):
            if Path(font_path).is_file():
                fid = QFontDatabase.addApplicationFont(font_path)
                if fid >= 0:
                    session_font_ids.append(fid)
    yield app
    windows = list(app.topLevelWidgets())
    for window in windows:
        if not isValid(window):
            continue
        if hasattr(window, "_close_approved"):
            window._close_approved = True
        window.close()
        for name in ("pool", "network_pool"):
            pool = getattr(window, name, None)
            if pool is not None:
                assert pool.waitForDone(5000), "Test left a background worker running"
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    for window in windows:
        if isValid(window):
            delete(window)
    for fid in session_font_ids:
        QFontDatabase.removeApplicationFont(fid)
    delete(app)


@pytest.fixture(autouse=True)
def _cleanup_orphaned_qt_widgets(qt_application_session):
    """Isolate top-level widgets, global app styling, font, and language between tests."""
    import sys
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QFont, QIcon, QPalette
    from shiboken6 import delete, isValid

    app = qt_application_session
    before_ids = {id(w) for w in app.topLevelWidgets()}
    style_obj = app.style()
    prev_style_name = style_obj.objectName() if style_obj is not None else ""
    prev_stylesheet = app.styleSheet()
    prev_palette = QPalette(app.palette())
    prev_icon = QIcon(app.windowIcon())
    prev_font = QFont(app.font())
    yield
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    orphans = [w for w in app.topLevelWidgets() if id(w) not in before_ids and isValid(w)]
    for widget in orphans:
        if not isValid(widget):
            continue
        if hasattr(widget, "_close_approved"):
            widget._close_approved = True
        for timer_name in (
            "_render_timer",
            "_settle_timer",
            "_detail_timer",
            "_notice_timer",
            "_highlight_timer",
            "_keyboard_commit_timer",
        ):
            timer = getattr(widget, timer_name, None)
            if timer is not None and timer.isActive():
                timer.stop()
        widget.close()
        for pool_name in ("pool", "network_pool"):
            pool = getattr(widget, pool_name, None)
            if pool is not None:
                pool.waitForDone(5000)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    for widget in orphans:
        if isValid(widget):
            delete(widget)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    if app.styleSheet() != prev_stylesheet:
        app.setStyleSheet(prev_stylesheet)
    cur_style_obj = app.style()
    cur_style_name = cur_style_obj.objectName() if cur_style_obj is not None else ""
    if prev_style_name and cur_style_name != prev_style_name:
        app.setStyle(prev_style_name)
    if app.palette() != prev_palette:
        app.setPalette(prev_palette)
    if app.windowIcon().cacheKey() != prev_icon.cacheKey():
        app.setWindowIcon(prev_icon)
    if app.font() != prev_font:
        app.setFont(prev_font)
    i18n_mod = sys.modules.get("photocoach.i18n")
    if i18n_mod is not None and i18n_mod.get_language() != "en":
        i18n_mod.set_global_language("en")


@pytest.fixture(autouse=True)
def isolated_user_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    if os.name != "nt":
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PHOTOCOACH_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PHOTOCOACH_DEV", raising=False)
