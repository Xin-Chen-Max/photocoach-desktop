"""Window-wide graphite appearance. No image-processing or persisted preferences."""
from pathlib import Path
from PySide6.QtGui import QColor, QIcon, QPalette

from .platform_support import ui_font_stack, window_icon_filename

CANVAS = "#1b1b1b"
PANEL = "#242424"
TEXT = "#f2f2f2"
MUTED = "#c8c8c8"
ACCENT = "#79afff"


def build_stylesheet(assets: Path | str, *, platform: str | None = None) -> str:
    """Render the graphite QSS with platform-appropriate fonts and asset paths."""
    assets_path = Path(assets)
    return (
        _STYLE_TEMPLATE
        .replace("@fonts@", ui_font_stack(platform=platform))
        .replace("@assets@", assets_path.as_posix())
    )


def configure_appearance(app):
    assets = Path(__file__).with_name("assets")
    app.setWindowIcon(QIcon(str(assets / window_icon_filename())))
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in ((QPalette.ColorRole.Window, PANEL), (QPalette.ColorRole.Base, CANVAS),
                        (QPalette.ColorRole.AlternateBase, "#292e36"),
                        (QPalette.ColorRole.Button, "#303641"),
                        (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Text, TEXT),
                        (QPalette.ColorRole.ButtonText, TEXT),
                        (QPalette.ColorRole.PlaceholderText, "#a1aec0"),
                        (QPalette.ColorRole.Highlight, "#315c91"),
                        (QPalette.ColorRole.HighlightedText, "#ffffff"),
                        (QPalette.ColorRole.ToolTipBase, "#29303a"),
                        (QPalette.ColorRole.ToolTipText, TEXT)):
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#9e9e9e"))
    app.setPalette(palette)
    app.setStyleSheet(build_stylesheet(assets))


_STYLE_TEMPLATE = """
QWidget { color:#f2f2f2; font-family:@fonts@; font-size:13px; }
QMainWindow, #appBody, QDialog { background:#16191e; }
QLabel { background:transparent; border:0; color:#f2f2f2; }
QLabel#paramName { color:#e2e7ed; font-weight:500; }
QLabel#sectionAdjusted { color:#a8d1ff; font-size:12px; font-weight:500; }
#photoPanel { background:transparent; border:0; }
#photoCanvas { background:#1b1b1b; border:0; }
QPushButton#focusView { padding:3px 8px; min-height:18px; font-size:12px; color:#d1dfef;
    background:#212832; border:1px solid #3c4755; border-radius:5px; }
QPushButton#focusView:hover { background:#303f50; color:#ffffff; }
QPushButton#focusView:checked { color:#d9eaff; background:#273e5a; border-color:#597fae; }
QPushButton#focusView:focus { border-color:#79afff; }
#editPanel, #historyPanel { background:#20242a; border:0; }
#coachPanel { background:#20242a; border:1px solid #303844; border-radius:8px; }
QLabel#coachTitle { color:#edf3fc; font-weight:600; font-size:16px; }
QLabel#dialogTitle { font-weight:600; font-size:20px; color:#f4f7fc; }
QLabel#connectionNote, QLabel#batchConnectionBanner { background:#212a36; border-radius:6px; padding:9px 11px; color:#d7e6f7; }
QLabel#batchEmptyQueue { color:#aebcce; font-size:14px; }
QLabel#requestNotice { color:#f3cd96; font-size:12px; }
QLabel#exportDimensionsPreview { background:#21324a; padding:12px; border-radius:7px;
    font-size:14px; font-weight:600; color:#c7e1ff; }
QLabel#shortcutKey { background:#2c3541; border:1px solid #465464; border-radius:5px;
    padding:3px 7px; font-weight:600; color:#d8e8fd; }
QProgressBar#modelProgress { border:1px solid #414e60; border-radius:5px; font-size:12px;
    background:#222a35; text-align:center; min-height:18px; }
QProgressBar#modelProgress::chunk { background:#3566a5; }
QProgressBar#batchProgress { background:#354050; border-radius:2px; }
QProgressBar#batchProgress::chunk { background:#99c4ff; border-radius:2px; }
QFrame#coachComposer { background:#171c23; border:1px solid #485462; border-radius:8px; }
QFrame#trialActionsPanel, QFrame#coachActionSelectorPanel {
    background:#20242a; border:1px solid #394350; border-radius:7px; }
#coachComposer QPlainTextEdit { background:transparent; border:1px solid transparent; padding:3px; }
#coachComposer QPlainTextEdit:focus { border-color:#79afff; }
#coachPanel QPushButton#hideCoach { background:transparent; border:1px solid transparent; color:#c9d2de; }
#coachPanel QPushButton#hideCoach:hover { background:#333c49; }
#coachPanel QPushButton#hideCoach:focus { border-color:#79afff; }
QLabel#fileTitle { font-weight:600; color:#e1e8f1; }
QFrame#compareGroup { background:#20242a; border:1px solid #333943; border-radius:7px; }
QLabel#compareGroupLabel { color:#b9c4d2; font-size:12px; font-weight:500; padding:0 4px; }
QLabel#unsavedBadge { background:#382d1e; border:1px solid #775530; border-radius:9px;
    padding:2px 8px; color:#ffdc9f; font-size:12px; font-weight:600; }
QPushButton, QToolButton { background:#2a3039; border:1px solid #424b57; border-radius:6px;
    padding:6px 10px; min-height:18px; color:#edf1f6; }
QPushButton:hover, QToolButton:hover { background:#363f4c; border-color:#67778a; color:#ffffff; }
QPushButton:pressed, QToolButton:pressed { background:#253951; }
QPushButton:checked, QToolButton:checked { background:#2c4566; border-color:#527aa8; color:#e4efff; }
QPushButton:focus, QToolButton:focus { border-color:#79afff; }
QPushButton:checked:focus, QToolButton:checked:focus { background:#354d6d; border-color:#b8d8ff; color:#ffffff; }
QPushButton:disabled, QToolButton:disabled { background:#24282f; color:#949eac; border-color:#303743; }
#editorHeader QPushButton, #editorHeader QToolButton, #coachPanel QToolButton, #photoToolbar QPushButton,
#photoToolbar QToolButton { background:transparent; border:1px solid transparent; color:#d7dfe9; padding:6px 8px; }
#editorHeader QPushButton:hover, #editorHeader QToolButton:hover, #coachPanel QToolButton:hover,
#photoToolbar QPushButton:hover, #photoToolbar QToolButton:hover { background:#2c343f; color:white; }
#editorHeader QPushButton:checked, #editorHeader QToolButton:checked,
#photoToolbar QPushButton:checked, #photoToolbar QToolButton:checked { background:#2b405c; color:#cbe2ff; }
#editorHeader QPushButton:focus, #editorHeader QToolButton:focus, #coachPanel QToolButton:focus,
#photoToolbar QPushButton:focus, #photoToolbar QToolButton:focus { border-color:#79afff; }
#editorHeader QPushButton:disabled, #editorHeader QToolButton:disabled, #coachPanel QToolButton:disabled,
#photoToolbar QPushButton:disabled, #photoToolbar QToolButton:disabled { color:#8390a0; background:transparent; }
#editorHeader QToolButton#homeButton { padding:2px 4px; }
#editorHeader QToolButton[popupMode="1"] { padding-right:23px; }
QPushButton#coachToggleButton, #editorHeader QPushButton#coachToggleButton {
    background:#273d59; color:#d8eaff; font-weight:600; }
#editorHeader QPushButton#coachToggleButton:hover { background:#355071; }
#editorHeader QPushButton#coachToggleButton:checked { background:#222933; color:#b6d6ff; font-weight:normal; }
#editorHeader QPushButton#coachToggleButton[unread="true"] { background:#2b405c; border-color:#79afff; color:#c4dfff; font-weight:600; }
#editorHeader QPushButton#exportAction, QPushButton#exportAction, QPushButton#askCoach, QPushButton#primaryAction {
    background:#a9ceff; border-color:#a9ceff; color:#10243b; font-weight:600; }
#editorHeader QPushButton#exportAction:hover, QPushButton#exportAction:hover, QPushButton#askCoach:hover, QPushButton#primaryAction:hover {
    background:#c2dcff; border-color:#c2dcff; }
#editorHeader QPushButton#exportAction:focus, QPushButton#exportAction:focus, QPushButton#askCoach:focus, QPushButton#primaryAction:focus {
    background:#b4d5ff; border-color:#ffffff; }
#editorHeader QPushButton#exportAction:disabled, QPushButton#exportAction:disabled, QPushButton#askCoach:disabled, QPushButton#primaryAction:disabled {
    background:#2c3745; color:#a4b1c1; border-color:#374455; }
QToolButton::menu-button { width:16px; border-left:1px solid #424b57; }
QToolButton[popupMode="1"] { padding-right:24px; }
QToolButton#trialRefineButton { padding-right:20px; }
QToolButton#sectionToggle, QToolButton#subsectionToggle { text-align:left; background:transparent; border:1px solid transparent;
    border-top-color:#353d48; border-radius:3px; padding:6px 4px; font-size:14px; font-weight:600; color:#e4e9f0; }
QToolButton#sectionToggle:checked, QToolButton#subsectionToggle:checked { color:#b6d6ff; }
QToolButton#sectionToggle { padding:6px 22px 6px 2px; }
QToolButton#sectionToggle:checked { background:#232d39; border-top-color:#3c5066; }
QToolButton#sectionToggle:hover, QToolButton#subsectionToggle:hover { background:#2d3540; }
QToolButton#sectionToggle:focus, QToolButton#subsectionToggle:focus { border-color:#79afff; background:#2a3544; }
QPushButton[compact="true"], QToolButton[compact="true"] { padding:3px 8px; min-height:15px; font-size:12px; }
#photoToolbar QPushButton, #photoToolbar QToolButton { padding:5px 5px; }
#compareGroup QPushButton, #compareGroup QToolButton { padding:4px 5px; min-height:16px; }
#photoToolbar QToolButton#zoomPresetButton, #photoToolbar QToolButton#compareRefButton { padding:4px 2px; min-width:16px; }
#photoToolbar QToolButton#zoomPresetButton::menu-indicator, #photoToolbar QToolButton#compareRefButton::menu-indicator { image:none; width:0px; }
#holdBeforeButton[holding="true"] { background:#30445e; border-color:#79afff; color:#ffffff; font-weight:600; }

/* Gallery launcher */
#homePage, #homePanel, #homeContents, #homeScroll, #homeViewport { background:#15171b; }
QFrame#homePanel { border:2px solid transparent; }
QFrame#homePanel[dragActive="true"] { border-color:#a9ceff; }
QFrame#homeRule, QFrame#headerRule { border:none; background:#333943; }
QLabel#homeBrand { color:white; font-size:21px; font-weight:600; }
QLabel#sampleTitle { font-size:26px; font-weight:600; color:white; }
QLabel#sampleCredit { font-size:14px; color:#e3e9f3; }
QLabel#sampleEffect { font-size:16px; font-weight:600; color:white; }
QLabel#sampleInstruction { font-size:13px; color:#e3e9f3; }
QLabel#homeTitle { font-size:35px; font-weight:600; color:#f5f7fb; }
QLabel#homeSubtitle { font-size:15px; color:#b7c1d0; }
QLabel#homeFormats, QLabel#homeReadonly, QLabel#recentTitle { font-size:14px; color:#aeb9c9; }
QLabel#homeNotice { font-size:14px; color:#f6cb98; padding-bottom:4px; }
QPushButton#homeCompare { background:rgba(18,26,38,180); color:white; border-color:rgba(211,230,252,130);
    font-size:14px; padding:7px 12px; border-radius:7px; }
QPushButton#homeCompare:checked, QPushButton#homeCompare:hover { background:#284366; border-color:#a9ceff; }
QPushButton#homeCompare:focus { border-color:white; }
QToolButton[homeUtility="true"] { background:transparent; color:#d6dee9; padding:7px 9px;
    border:1px solid transparent; border-radius:6px; font-size:14px; }
QToolButton[homeUtility="true"]:hover { color:#ffffff; background:#272d36; }
QToolButton[homeUtility="true"]:focus { border-color:#9bc6ff; }
QToolButton[homeUtility="true"]:pressed { background:#2c3f59; }
QPushButton[homeAction] { padding:0; margin:0; background:transparent; border:1px solid transparent; border-radius:8px; min-height:62px; }
QPushButton[homeAction="recent"] { min-height:34px; }
QPushButton[homeAction]:hover { background:#232931; }
QPushButton[homeAction]:pressed { background:#2a3545; }
QPushButton[homeAction]:focus { border-color:#9bc6ff; }
QLabel[rowTitle] { color:#f3f6fb; font-size:16px; font-weight:600; }
QLabel[rowTitle="recent"] { font-size:14px; font-weight:400; color:#d5dfec; }
QLabel[rowHint] { color:#aeb9c9; font-size:14px; }
QLabel#resumeCaption { color:#b8c6d7; font-size:13px; }
QPushButton[homeAction="primary"] { background:#a9ceff; border-radius:9px; border:2px solid transparent; min-height:52px; }
QPushButton[homeAction="primary"]:hover { background:#c2dcff; }
QPushButton[homeAction="primary"]:pressed { background:#8abaff; }
QPushButton[homeAction="primary"]:focus { border-color:#ecf6ff; }
QLabel[rowTitle="primary"] { color:#12273e; }
QLabel[rowHint="primary"] { color:#223f65; font-size:13px; font-weight:600; padding:3px 9px;
    background:#bedaff; border:1px solid #8aaedc; border-radius:5px; }
QPushButton[homeAction]:disabled { background:#242932; }
QLabel[rowTitle]:disabled, QLabel[rowHint]:disabled { background:transparent; color:#a5b1c2; border-color:transparent; }
QMenu { border-radius:6px; background:#292e36; border:1px solid #535e70; padding:4px; }
QMenu::item { border-radius:4px; padding:7px 24px 7px 12px; color:#f2f2f2; }
QMenu::item:selected { background:#315c91; color:#ffffff; }
QMenu::item:disabled { color:#9c9c9c; }
QLineEdit, QTextEdit, QPlainTextEdit, QTextBrowser, QComboBox, QDoubleSpinBox, QSpinBox {
    background:#181c22; border:1px solid #485462; border-radius:6px; padding:6px; color:#f2f2f2;
    selection-background-color:#315c91; }
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QTextBrowser:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus { border-color:#79afff; }
QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {
    background:#23282f; border-color:#363e4c; color:#959eac; }
QLineEdit#sliderValue { background:#181d24; border:1px solid #323c49; border-radius:4px;
    padding:1px 5px; font-size:13px; min-height:20px; }
QLineEdit#sliderValue:hover { background:#202c3a; border-color:#64778d; }
QLineEdit#sliderValue:focus { background:#101820; border-color:#79afff; }
QLineEdit#sliderValue[invalid="true"] { background:#3a2328; border-color:#ff9999; }
QLineEdit#sliderValue:disabled { background:#23282f; border-color:#363e4c; }
QLabel#sliderLimits { color:#a7c8ee; font-size:12px; }
QComboBox::drop-down { border:0; width:24px; }
QComboBox::down-arrow { image:url("@assets@/chevron-down.svg"); width:12px; height:8px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin:border; subcontrol-position:top right; width:18px; border:0; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin:border; subcontrol-position:bottom right; width:18px; border:0; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url("@assets@/chevron-up.svg"); width:10px; height:6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url("@assets@/chevron-down.svg"); width:10px; height:6px; }
QCheckBox { spacing:7px; color:#f0f0f0; }
QCheckBox:focus { color:#ffffff; }
QCheckBox::indicator { width:14px; height:14px; border:1px solid #8c8c8c; border-radius:3px; background:#181c22; }
QCheckBox::indicator:checked { background:#3566a5; image:url("@assets@/check.svg"); }
QCheckBox::indicator:focus { border-color:#79afff; }
QTabWidget::pane { border:0; background:#20242a; }
QTabBar::tab { background:#16191e; color:#b5bfce; padding:7px 15px; border:1px solid transparent; border-bottom:2px solid transparent; }
QTabBar::tab:selected { color:#ffffff; font-weight:600; background:#20242a; border-bottom-color:#79afff; }
QTabBar::tab:focus { border-color:#79afff; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:#20242a; width:10px; margin:0; }
QScrollBar::handle:vertical { background:#596778; border-radius:4px; min-height:28px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background:none; }
QScrollBar:horizontal { background:#20242a; height:10px; margin:0; }
QScrollBar::handle:horizontal { background:#596778; border-radius:4px; min-width:28px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width:0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background:none; }
QComboBox QAbstractItemView { background:#252d38; color:#eff4fa; selection-background-color:#315c91; selection-color:white; }
QTableView, QTableWidget { background:#181c22; alternate-background-color:#212831; border:1px solid #3c4655;
    border-radius:4px; gridline-color:#333a45; selection-background-color:#315c91; selection-color:#ffffff; }
QTableView:focus, QTableWidget:focus { border-color:#79afff; }
QHeaderView::section { background:#2b313b; color:#ececec; border:0;
    border-right:1px solid #343d49; border-bottom:1px solid #434c59; padding:4px 6px; font-weight:600; }
QSlider { min-height:20px; }
QSlider::groove:horizontal { height:3px; background:#495564; border-radius:2px; }
QSlider::groove:horizontal:focus { background:#5c789c; }
QSlider::sub-page:horizontal { background:#495564; border-radius:2px; }
QSlider::handle:horizontal { background:#e1e9f4; border:1px solid #f9fcff; width:11px; height:11px; margin:-5px 0; border-radius:6px; }
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { background:#79afff; border-color:#ffffff; }
QSlider::groove:horizontal:disabled, QSlider::sub-page:horizontal:disabled { background:#333a45; }
QSlider::handle:horizontal:disabled { background:#757575; border-color:#8a8a8a; }
QSlider:disabled { color:#959eac; }
QSlider::handle:horizontal:pressed { background:#a9ceff; }
QProgressBar { border:0; background:#404b59; min-height:5px; }
QProgressBar::chunk { background:#79afff; }
QGroupBox { border:1px solid #394350; border-radius:8px; margin-top:12px; padding:12px 8px 8px; }
QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; color:#f0f0f0; font-weight:600; }
#batchRetouchDialog QGroupBox { background:#1e232a; margin-top:9px; padding:9px 6px 2px; }
#shortcutsHelpDialog QGroupBox { background:#1e232a; padding:7px 5px 4px; }
#shortcutsHelpDialog QGroupBox::title, #batchRetouchDialog QGroupBox::title { color:#c3daff; }
QWidget[coachTarget="true"] { border:1px solid #79afff; }
QLabel#statusLabel, QLabel[secondary="true"] { color:#b6c0ce; font-size:12px; }
QSplitter::handle { background:#16191e; }
QSplitter::handle:hover { background:#59779e; }
QListWidget { background:#20242a; border:1px solid transparent; }
QListWidget:focus { border-color:#79afff; }
QListWidget#snapshotList, QListWidget#presetList { background:#181c22; border:1px solid #3d4754; border-radius:6px; }
QListWidget#snapshotList:focus, QListWidget#presetList:focus { border-color:#79afff; }
QListWidget::item { padding:6px; border-radius:4px; color:#f0f0f0; }
QListWidget::item:selected { background:#315c91; color:#ffffff; }
QToolTip { background:#29303a; color:#f5f5f5; border:1px solid #777777; padding:5px; font-size:12px; }
QPushButton[batchFilterPill="true"] { background:#272d35; border:1px solid #3c4655; border-radius:10px; padding:2px 9px; min-height:16px; font-size:12px; color:#e6e6e6; }
QPushButton[batchFilterPill="true"]:hover { background:#333a45; border-color:#6a6a6a; }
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
QLabel[batchCountPill="true"] { background:#212831; border:1px solid #3b434f; border-radius:10px; padding:2px 8px; font-size:11px; color:#c8c8c8; }
QLabel[batchCountPill="true"][outcomeTone="ok"][hasItems="true"] { background:#233128; border-color:#3f634c; color:#98d8b0; }
QLabel[batchCountPill="true"][outcomeTone="warn"][hasItems="true"] { background:#332a1e; border-color:#6b5638; color:#f1c58c; }
QFrame#batchGateDisclosure { background:#181c22; border:1px solid #3b434f; border-radius:4px; }
QTextBrowser#batchGateDisclosureText { background:transparent; border:1px solid transparent; border-radius:3px; padding:2px; font-size:12px; color:#f0f0f0; }
QTextBrowser#batchGateDisclosureText:focus { border:1px solid #79afff; }
"""

STYLE = _STYLE_TEMPLATE.replace("@fonts@", ui_font_stack())
