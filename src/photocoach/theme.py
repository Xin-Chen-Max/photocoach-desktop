"""Window-wide graphite appearance. No image-processing or persisted preferences."""
from pathlib import Path
from PySide6.QtGui import QColor, QIcon, QPalette

CANVAS = "#202020"
PANEL = "#292929"
TEXT = "#e4e4e4"
MUTED = "#ababab"
ACCENT = "#79afff"


def configure_appearance(app):
    assets = Path(__file__).with_name("assets")
    app.setWindowIcon(QIcon(str(assets / "PhotoCoach.ico")))
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in ((QPalette.ColorRole.Window, PANEL), (QPalette.ColorRole.Base, CANVAS),
                        (QPalette.ColorRole.AlternateBase, "#303030"),
                        (QPalette.ColorRole.Button, "#353535"),
                        (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Text, TEXT),
                        (QPalette.ColorRole.ButtonText, TEXT),
                        (QPalette.ColorRole.Highlight, "#315c91"),
                        (QPalette.ColorRole.HighlightedText, "#ffffff"),
                        (QPalette.ColorRole.ToolTipBase, "#373737"),
                        (QPalette.ColorRole.ToolTipText, TEXT)):
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#898989"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE.replace("@assets@", assets.as_posix()))


STYLE = """
QWidget { color:#e4e4e4; font-family:'Segoe UI','Microsoft YaHei'; font-size:13px; }
QMainWindow, #appBody { background:#242424; }
QLabel { background:transparent; border:0; }
#photoPanel, #photoCanvas { background:#202020; border:0; }
#editPanel { background:#292929; border:0; }
#coachPanel { background:#292929; border:1px solid #363636; border-radius:4px; }
#appTitle { font-weight:600; color:#c5c5c5; }
QPushButton, QToolButton { background:#353535; border:1px solid #4a4a4a;
    border-radius:4px; padding:6px 10px; min-height:18px; }
QPushButton:hover, QToolButton:hover { background:#414141; border-color:#777777; }
QPushButton:pressed, QToolButton:pressed { background:#303b4a; }
QPushButton:checked, QToolButton:checked { background:#30445e; border-color:#79afff; color:white; }
QPushButton:focus, QToolButton:focus { border-color:#79afff; }
QPushButton:checked:focus, QToolButton:checked:focus { background:#354d6d; border-color:#b8d8ff; color:white; }
QPushButton:disabled, QToolButton:disabled { background:#2d2d2d; color:#898989; border-color:#3a3a3a; }
QPushButton#exportAction, QPushButton#askCoach { background:#3566a5; border-color:#5787c6; color:white; font-weight:600; }
QPushButton#exportAction:hover, QPushButton#askCoach:hover { background:#4076b9; }
QPushButton#exportAction:focus, QPushButton#askCoach:focus { background:#3d72b5; border-color:#c6e0ff; }
QPushButton#exportAction:disabled, QPushButton#askCoach:disabled { background:#303944; color:#929aa4; border-color:#424b56; }
QToolButton::menu-button { width:16px; border-left:1px solid #4a4a4a; }
QToolButton[popupMode="1"] { padding-right:24px; }
QToolButton#trialRefineButton { padding-right:20px; }
QToolButton#sectionToggle { text-align:left; background:#2e2e2e; border:1px solid transparent;
    border-top-color:#383838; border-bottom-color:#3d3d3d; border-radius:3px;
    padding:5px 6px; font-size:13px; font-weight:600; color:#eeeeee; }
QToolButton#sectionToggle:focus { border:1px solid #79afff; background:#343b44; }
QToolButton#sectionToggle:hover { background:#363636; }
QToolButton#subsectionToggle { text-align:left; background:#2f2f2f; border:1px solid #424242;
    border-radius:4px; padding:6px 8px; font-size:13px; font-weight:600; color:#e0e0e0; }
QToolButton#subsectionToggle:hover { background:#383838; border-color:#5a5a5a; }
QToolButton#subsectionToggle:focus { border-color:#79afff; background:#343b44; }
QPushButton[compact="true"], QToolButton[compact="true"] { padding:3px 8px; min-height:15px; font-size:12px; }
#photoToolbar QPushButton, #photoToolbar QToolButton { padding:5px 6px; }
#photoToolbar QToolButton#zoomPresetButton, #photoToolbar QToolButton#compareRefButton { padding:5px 2px; min-width:16px; }
#photoToolbar QToolButton#zoomPresetButton::menu-indicator, #photoToolbar QToolButton#compareRefButton::menu-indicator { image:none; width:0px; }
#holdBeforeButton[holding="true"] { background:#30445e; border-color:#79afff; color:white; }
QMenu { background:#303030; border:1px solid #555555; padding:4px; }
QMenu::item { padding:7px 24px 7px 12px; }
QMenu::item:selected { background:#315c91; color:white; }
QMenu::item:disabled { color:#898989; }
QLineEdit, QTextEdit, QPlainTextEdit, QTextBrowser, QComboBox, QDoubleSpinBox, QSpinBox {
    background:#222222; border:1px solid #515151; border-radius:4px; padding:6px;
    selection-background-color:#315c91; }
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QTextBrowser:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus { border-color:#79afff; }
QComboBox::drop-down { border:0; width:24px; }
QComboBox::down-arrow { image:url("@assets@/chevron-down.svg"); width:12px; height:8px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:18px; border:0; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:18px; border:0; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url("@assets@/chevron-up.svg"); width:10px; height:6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url("@assets@/chevron-down.svg"); width:10px; height:6px; }
QCheckBox { spacing:7px; }
QCheckBox:focus { color:#ffffff; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid #828282; border-radius:3px; background:#222222; }
QCheckBox::indicator:checked { background:#3566a5; image:url("@assets@/check.svg"); }
QCheckBox::indicator:focus { border-color:#79afff; }
QTabWidget::pane { border:0; background:#292929; }
QTabBar::tab { background:#242424; color:#ababab; padding:7px 15px; border:1px solid transparent; border-bottom:2px solid transparent; }
QTabBar::tab:selected { color:white; background:#292929; border-bottom-color:#79afff; }
QTabBar::tab:focus { border-color:#79afff; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:#292929; width:10px; margin:0; }
QScrollBar::handle:vertical { background:#666666; border-radius:4px; min-height:28px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:none; }
QScrollBar:horizontal { background:#292929; height:10px; margin:0; }
QScrollBar::handle:horizontal { background:#666666; border-radius:4px; min-width:28px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width:0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background:none; }
QTableView, QTableWidget { background:#222222; alternate-background-color:#262626; border:1px solid #444444;
    border-radius:4px; gridline-color:#343434; selection-background-color:#315c91; selection-color:#ffffff; }
QTableView:focus, QTableWidget:focus { border-color:#79afff; }
QHeaderView::section { background:#2e2e2e; color:#d8d8d8; border:0;
    border-right:1px solid #3c3c3c; border-bottom:1px solid #444444; padding:4px 6px; font-weight:600; }
QSlider { min-height:20px; }
QSlider::groove:horizontal { height:4px; background:#404040; border-radius:2px; }
QSlider::groove:horizontal:focus { background:#556f90; }
QSlider::sub-page:horizontal { background:#404040; border-radius:2px; }
QSlider::handle:horizontal { background:#dcdcdc; border:1px solid #f0f0f0; width:12px; height:12px; margin:-4px 0; border-radius:6px; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { background:#79afff; border-color:#ffffff; }
QSlider::groove:horizontal:disabled, QSlider::sub-page:horizontal:disabled { background:#353535; }
QSlider::handle:horizontal:disabled { background:#666666; border-color:#777777; }
QSlider:disabled { color:#888888; }
QProgressBar { border:0; background:#424242; min-height:5px; }
QProgressBar::chunk { background:#79afff; }
QGroupBox { border:1px solid #464646; border-radius:4px; margin-top:12px; padding:12px 8px 8px; }
QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; }
QWidget[coachTarget="true"] { border:1px solid #79afff; }
QLabel#statusLabel, QLabel[secondary="true"] { color:#ababab; font-size:12px; }
QSplitter::handle { background:#242424; }
QSplitter::handle:hover { background:#59779e; }
QListWidget { background:#292929; border:1px solid transparent; }
QListWidget:focus { border-color:#79afff; }
QListWidget::item { padding:5px; }
QListWidget::item:selected { background:#315c91; }
QToolTip { background:#373737; color:#eeeeee; border:1px solid #777777; padding:5px; font-size:12px; }
"""
