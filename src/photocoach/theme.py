"""Window-wide graphite appearance. No image-processing or persisted preferences."""
from pathlib import Path
from PySide6.QtGui import QColor, QIcon, QPalette

CANVAS = "#202020"
PANEL = "#292929"
TEXT = "#f2f2f2"
MUTED = "#c8c8c8"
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
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#9e9e9e"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE.replace("@assets@", assets.as_posix()))


STYLE = """
QWidget { color:#f2f2f2; font-family:'Segoe UI','Microsoft YaHei','PingFang SC','SF Pro Text','Helvetica Neue',sans-serif; font-size:13px; }
QMainWindow, #appBody { background:#242424; }
QLabel { background:transparent; border:0; color:#f2f2f2; }
QLabel#paramName { color:#f2f2f2; font-weight:500; }
#photoPanel, #photoCanvas { background:#202020; border:0; }
#editPanel { background:#292929; border:0; }
#coachPanel { background:#292929; border:1px solid #3c3c3c; border-radius:4px; }
#appTitle { font-weight:600; color:#ececec; }
QFrame#compareGroup { background:#262626; border:1px solid #484848; border-radius:5px; }
QLabel#compareGroupLabel { color:#d2d6dc; font-size:12px; font-weight:600; padding:0 3px 0 2px; }
QLabel#unsavedBadge { background:#3f2e16; border:1px solid #e0a64b; border-radius:10px;
    padding:2px 9px; color:#ffdf9e; font-size:12px; font-weight:600; }
QPushButton, QToolButton { background:#353535; border:1px solid #525252; color:#f2f2f2;
    border-radius:4px; padding:6px 10px; min-height:18px; }
QPushButton:hover, QToolButton:hover { background:#434343; border-color:#828282; color:#ffffff; }
QPushButton:pressed, QToolButton:pressed { background:#303b4a; }
QPushButton:checked, QToolButton:checked { background:#30445e; border-color:#79afff; color:#ffffff; font-weight:600; }
QPushButton:focus, QToolButton:focus { border-color:#79afff; }
QPushButton:checked:focus, QToolButton:checked:focus { background:#354d6d; border-color:#b8d8ff; color:#ffffff; }
QPushButton:disabled, QToolButton:disabled { background:#2d2d2d; color:#9c9c9c; border-color:#424242; }
QPushButton#coachToggleButton { background:#30445e; border-color:#79afff; color:#ffffff; font-weight:600; }
QPushButton#coachToggleButton:hover { background:#395273; border-color:#9fc6ff; color:#ffffff; }
QPushButton#coachToggleButton:checked { background:#353535; border-color:#525252; color:#f2f2f2; font-weight:normal; }
QPushButton#coachToggleButton:checked:hover { background:#434343; border-color:#828282; color:#ffffff; }
QPushButton#coachToggleButton[unread="true"]:checked { background:#2d3d52; border-color:#79afff; color:#b7d8ff; font-weight:600; }
QPushButton#exportAction, QPushButton#askCoach, QPushButton#primaryAction { background:#3566a5; border-color:#5787c6; color:#ffffff; font-weight:600; }
QPushButton#exportAction:hover, QPushButton#askCoach:hover, QPushButton#primaryAction:hover { background:#4076b9; }
QPushButton#exportAction:focus, QPushButton#askCoach:focus, QPushButton#primaryAction:focus { background:#3d72b5; border-color:#c6e0ff; }
QPushButton#exportAction:disabled, QPushButton#askCoach:disabled, QPushButton#primaryAction:disabled { background:#303944; color:#a4aeb9; border-color:#46505c; }
QToolButton::menu-button { width:16px; border-left:1px solid #525252; }
QToolButton[popupMode="1"] { padding-right:24px; }
QToolButton#trialRefineButton { padding-right:20px; }
QToolButton#sectionToggle { text-align:left; background:#303030; border:1px solid transparent;
    border-top-color:#3f3f3f; border-bottom-color:#444444; border-radius:3px;
    padding:5px 6px; font-size:13px; font-weight:600; color:#f5f5f5; }
QToolButton#sectionToggle:focus { border:1px solid #79afff; background:#343b44; }
QToolButton#sectionToggle:hover { background:#3a3a3a; }
QToolButton#subsectionToggle { text-align:left; background:#303030; border:1px solid #484848;
    border-radius:4px; padding:6px 8px; font-size:13px; font-weight:600; color:#f0f0f0; }
QToolButton#subsectionToggle:hover { background:#3a3a3a; border-color:#626262; }
QToolButton#subsectionToggle:focus { border-color:#79afff; background:#343b44; }
QPushButton[compact="true"], QToolButton[compact="true"] { padding:3px 8px; min-height:15px; font-size:12px; }
#photoToolbar QPushButton, #photoToolbar QToolButton { padding:5px 5px; }
#compareGroup QPushButton, #compareGroup QToolButton { padding:4px 5px; min-height:16px; }
#photoToolbar QToolButton#zoomPresetButton, #photoToolbar QToolButton#compareRefButton { padding:4px 2px; min-width:16px; }
#photoToolbar QToolButton#zoomPresetButton::menu-indicator, #photoToolbar QToolButton#compareRefButton::menu-indicator { image:none; width:0px; }
#holdBeforeButton[holding="true"] { background:#30445e; border-color:#79afff; color:#ffffff; font-weight:600; }
QFrame#emptyDropCard { background:#252525; border:2px dashed #555f6b; border-radius:10px; }
QFrame#emptyDropCard[dragActive="true"] { background:#233042; border:2px dashed #79afff; }
QLabel#emptyDropTitle { color:#f6f6f6; font-size:18px; font-weight:600; }
QLabel#emptyDropSubtitle { color:#d2d6dc; font-size:13px; }
QLabel[formatBadge="true"] { background:#2e333a; border:1px solid #4d5866; border-radius:4px;
    padding:3px 8px; color:#e6eef8; font-size:12px; font-weight:600; }
QLabel#emptyReadOnlyNote { background:#212c26; border:1px solid #3c5b48; border-radius:6px;
    padding:6px 10px; color:#b9e8c8; font-size:12px; }
QMenu { background:#303030; border:1px solid #5c5c5c; padding:4px; }
QMenu::item { padding:7px 24px 7px 12px; color:#f2f2f2; }
QMenu::item:selected { background:#315c91; color:#ffffff; }
QMenu::item:disabled { color:#9c9c9c; }
QLineEdit, QTextEdit, QPlainTextEdit, QTextBrowser, QComboBox, QDoubleSpinBox, QSpinBox {
    background:#222222; border:1px solid #585858; border-radius:4px; padding:6px; color:#f2f2f2;
    selection-background-color:#315c91; }
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QTextBrowser:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus { border-color:#79afff; }
QComboBox::drop-down { border:0; width:24px; }
QComboBox::down-arrow { image:url("@assets@/chevron-down.svg"); width:12px; height:8px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:18px; border:0; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:18px; border:0; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url("@assets@/chevron-up.svg"); width:10px; height:6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url("@assets@/chevron-down.svg"); width:10px; height:6px; }
QCheckBox { spacing:7px; color:#f0f0f0; }
QCheckBox:focus { color:#ffffff; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid #8c8c8c; border-radius:3px; background:#222222; }
QCheckBox::indicator:checked { background:#3566a5; image:url("@assets@/check.svg"); }
QCheckBox::indicator:focus { border-color:#79afff; }
QTabWidget::pane { border:0; background:#292929; }
QTabBar::tab { background:#242424; color:#c6c6c6; padding:7px 15px; border:1px solid transparent; border-bottom:2px solid transparent; }
QTabBar::tab:selected { color:#ffffff; font-weight:600; background:#292929; border-bottom-color:#79afff; }
QTabBar::tab:focus { border-color:#79afff; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:#292929; width:10px; margin:0; }
QScrollBar::handle:vertical { background:#6e6e6e; border-radius:4px; min-height:28px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:none; }
QScrollBar:horizontal { background:#292929; height:10px; margin:0; }
QScrollBar::handle:horizontal { background:#6e6e6e; border-radius:4px; min-width:28px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width:0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background:none; }
QTableView, QTableWidget { background:#222222; alternate-background-color:#262626; border:1px solid #4a4a4a;
    border-radius:4px; gridline-color:#383838; selection-background-color:#315c91; selection-color:#ffffff; }
QTableView:focus, QTableWidget:focus { border-color:#79afff; }
QHeaderView::section { background:#2e2e2e; color:#ececec; border:0;
    border-right:1px solid #3c3c3c; border-bottom:1px solid #444444; padding:4px 6px; font-weight:600; }
QSlider { min-height:20px; }
QSlider::groove:horizontal { height:4px; background:#4c4c4c; border-radius:2px; }
QSlider::groove:horizontal:focus { background:#5c789c; }
QSlider::sub-page:horizontal { background:#4c4c4c; border-radius:2px; }
QSlider::handle:horizontal { background:#ececec; border:1px solid #ffffff; width:12px; height:12px; margin:-4px 0; border-radius:6px; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { background:#79afff; border-color:#ffffff; }
QSlider::groove:horizontal:disabled, QSlider::sub-page:horizontal:disabled { background:#383838; }
QSlider::handle:horizontal:disabled { background:#757575; border-color:#8a8a8a; }
QSlider:disabled { color:#9a9a9a; }
QProgressBar { border:0; background:#454545; min-height:5px; }
QProgressBar::chunk { background:#79afff; }
QGroupBox { border:1px solid #4e4e4e; border-radius:4px; margin-top:12px; padding:12px 8px 8px; }
QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; color:#f0f0f0; font-weight:600; }
QWidget[coachTarget="true"] { border:1px solid #79afff; }
QLabel#statusLabel, QLabel[secondary="true"] { color:#c8c8c8; font-size:12px; }
QSplitter::handle { background:#242424; }
QSplitter::handle:hover { background:#59779e; }
QListWidget { background:#292929; border:1px solid transparent; }
QListWidget:focus { border-color:#79afff; }
QListWidget::item { padding:5px; color:#f0f0f0; }
QListWidget::item:selected { background:#315c91; color:#ffffff; }
QToolTip { background:#373737; color:#f5f5f5; border:1px solid #777777; padding:5px; font-size:12px; }
QPushButton[batchFilterPill="true"] { background:#2c2c2c; border:1px solid #4a4a4a; border-radius:10px; padding:2px 9px; min-height:16px; font-size:12px; color:#e6e6e6; }
QPushButton[batchFilterPill="true"]:hover { background:#383838; border-color:#6a6a6a; }
QPushButton[batchFilterPill="true"][outcomeTone="warn"][hasItems="true"] { color:#f1c58c; border-color:#6b5638; }
QPushButton[batchFilterPill="true"][outcomeTone="error"][hasItems="true"] { color:#f29a95; border-color:#6e4140; }
QPushButton[batchFilterPill="true"]:checked,
QPushButton[batchFilterPill="true"][outcomeTone="warn"][hasItems="true"]:checked,
QPushButton[batchFilterPill="true"][outcomeTone="error"][hasItems="true"]:checked { background:#30445e; border-color:#79afff; color:#ffffff; font-weight:600; }
QPushButton[batchFilterPill="true"]:focus,
QPushButton[batchFilterPill="true"][outcomeTone="warn"][hasItems="true"]:focus,
QPushButton[batchFilterPill="true"][outcomeTone="error"][hasItems="true"]:focus { border-color:#79afff; }
QPushButton[batchFilterPill="true"]:checked:focus,
QPushButton[batchFilterPill="true"][outcomeTone="warn"][hasItems="true"]:checked:focus,
QPushButton[batchFilterPill="true"][outcomeTone="error"][hasItems="true"]:checked:focus { background:#354d6d; border-color:#b8d8ff; color:#ffffff; }
QLabel[batchCountPill="true"] { background:#262626; border:1px solid #424242; border-radius:10px; padding:2px 8px; font-size:11px; color:#c8c8c8; }
QLabel[batchCountPill="true"][outcomeTone="ok"][hasItems="true"] { background:#233128; border-color:#3f634c; color:#98d8b0; }
QLabel[batchCountPill="true"][outcomeTone="warn"][hasItems="true"] { background:#332a1e; border-color:#6b5638; color:#f1c58c; }
QFrame#batchGateDisclosure { background:#222222; border:1px solid #424242; border-radius:4px; }
QTextBrowser#batchGateDisclosureText { background:transparent; border:1px solid transparent; border-radius:3px; padding:2px; font-size:12px; color:#f0f0f0; }
QTextBrowser#batchGateDisclosureText:focus { border:1px solid #79afff; }
"""
