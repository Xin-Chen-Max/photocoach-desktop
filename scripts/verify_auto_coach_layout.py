"""Offline automatic-mock controls and Usage screenshots; never calls a model."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QScrollArea
from photocoach.app import MainWindow, configure_appearance
from photocoach.settings import SettingsStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = QApplication([])
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    configure_appearance(app)
    window = MainWindow(settings_store=SettingsStore(args.output / "unused-settings.json"), dev_mode=True)
    window.store.activate(Path("synthetic.ARW"), "mock-layout")
    window._set_controls(True)
    window.show()
    window.coach_collapse.click()
    window.auto_mock.setChecked(True)
    rows = []
    for width, height in ((1280, 800), (1920, 1080)):
        window.resize(width, height)
        for _ in range(5):
            app.processEvents()
        window._show_coach_details()
        scroll = window.coach_details.findChild(QScrollArea)
        scroll.ensureWidgetVisible(window.auto_mock)
        app.processEvents()
        assert scroll.viewport().rect().contains(window.auto_mock.mapTo(scroll.viewport(), window.auto_mock.rect().center()))
        window.coach_details.hide()
        assert window.auto_mock.width() >= window.auto_mock.sizeHint().width()
        assert window.preview.isVisible() and window.preview.width() >= 400 and window.preview.height() >= 260
        name = f"{width}x{height}-auto-enabled.png"
        assert window.grab().save(str(args.output / name))
        window._show_coach_details()
        for _ in range(5):
            app.processEvents()
        dialog = window.coach_details
        body = dialog.findChild(QScrollArea)
        body.ensureWidgetVisible(window.auto_interval)
        app.processEvents()
        for control in (window.auto_idle, window.auto_interval):
            assert body.viewport().rect().contains(control.mapTo(body.viewport(), control.rect().center()))
        buttons = dialog.findChild(QDialogButtonBox)
        assert dialog.rect().contains(buttons.geometry())
        usage_name = f"{width}x{height}-usage.png"
        assert dialog.grab().save(str(args.output / usage_name))
        rows.append({"logical_window": [width, height], "dpr": window.devicePixelRatioF(),
                     "screenshots": [name, usage_name], "api_attempts": window.api_budget.attempts,
                     "mock_calls": window.coach.calls})
        dialog.hide()
    assert window.api_budget.attempts == window.coach.calls == 0
    window.close()
    (args.output / "report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
