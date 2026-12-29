"""Workspace presentation and widget construction. The window owns business callbacks."""
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QLabel, QToolButton,
    QMenu, QPushButton, QSplitter, QProgressBar, QFrame, QDialog, QDialogButtonBox,
    QFormLayout, QComboBox, QCheckBox, QScrollArea, QTabWidget, QListWidget,
    QLineEdit, QSlider, QSpinBox, QDoubleSpinBox, QSizePolicy, QStackedWidget)
from .i18n import get_language, tr
from .platform_support import native_shortcut_text
from .imaging import (DEFAULT_EXPORT_LONG_EDGE, DEFAULT_JPEG_QUALITY, ExportOptions,
                      MAX_EXPORT_LONG_EDGE, MIN_EXPORT_LONG_EDGE, export_target_size)
from .workspace_widgets import ToolSection, ParameterLabel
from .coach_view import CoachResponsePanel, ElidedLabel, QuestionInput
from .preview_view import ImageView, PhotoToolbar, ZOOM_PRESETS
from .histogram import HistogramView
from .edit_controls import DraftGainSpinBox, EditComboBox, EditSlider
from .color_mixer_ui import ColorMixerEditor
from .color_grading_ui import ColorGradingEditor
from .curve import CurveEditor
from .lens_ui import LensEditor
from .detail_ui import DetailEditor
from .state import EditValues, IDENTITY_CURVE
from .gradient_ui import GradientEditor,GradientController
from .spots_ui import SpotEditor, SpotController
from .snapshots_ui import SnapshotsPanel
from .presets_ui import PresetsPanel
from .home_ui import HomePage
from .ui_icons import brand_icon, icon, label_icon


_SHORTCUT_GROUPS: tuple[tuple[str, str, tuple[tuple[str, str, str, str], ...]], ...] = (
    (
        "Navigation / Comparison",
        "导航与对比",
        (
            ("PhotoCoach", "PhotoCoach", "Use the toolbar logo to return home without closing the current edit.", "点击工具栏图标返回首页，保留当前编辑。"),
            ("Esc", "Esc", "On Home, close the sample comparison or resume the current edit.", "在首页退出样片对比，或继续编辑当前照片。"),
            ("F / Esc", "F / Esc", "Press F on the canvas to hide or restore the side panels. Esc leaves Focus view after active tools are dismissed.", "在画布按 F 隐藏或恢复侧栏。按 Esc 先退出当前工具，再退出专注模式。"),
            ("Hold \\", "长按 \\", "Temporarily peek Before (Baseline or active A/B snapshot) without changing history.", "按住 \\ 键临时查看原片基准（或当前 A/B 对比快照），不产生历史记录。"),
            ("Space + Drag", "空格 + 拖动", "Pan around the canvas while zoomed in (works even during mask or spot editing).", "放大时拖动画布平移（在局部蒙版或污点修复状态下同样可用）。"),
            ("Ctrl + Wheel", "Ctrl + 滚轮", "Zoom in or out centered under the cursor.", "以鼠标指针为中心缩放画面。"),
            ("Double-click canvas", "双击画布", "Toggle between Fit and 100% native detail view.", "在适应窗口与 100% 原生细节视图之间切换。"),
            ("Double-click divider", "双击分屏线", "Reset Split Wipe divider back to 50%.", "将分屏对比分割线复位至 50% 居中位置。"),
            ("Left / Right arrows", "← / → 方向键", "Nudge the Split Wipe divider by 2% while split comparison is active.", "在开启分屏对比时，每次微调分割线 2%。"),
        ),
    ),
    (
        "Editing / History",
        "调色与历史",
        (
            ("F2 / Enter", "F2 / Enter", "Type a value on any editing slider. Enter confirms, Esc cancels. Apply white balance separately.", "选中任意调参滑杆，按 F2 或回车输入数值。回车确认，Esc 取消。白平衡需单独应用。"),
            ("Arrows / PgUp / PgDn", "方向键 / 翻页键", "Hold to adjust a slider in one step. Esc cancels. Tap to make separate changes.", "按住连续调整滑杆，松开算一步。按 Esc 取消，单次点按可逐格微调。"),
            ("Double-click slider", "双击滑块", "Reset one slider. Esc cancels a drag. Only applied edits enter history.", "双击复位一个滑杆，拖动中按 Esc 取消。已应用的调整才记入历史。"),
            ("Ctrl+Z", "Ctrl+Z", "Undo the last committed edit.", "撤销上一步已提交的修改。"),
            ("Ctrl+Shift+Z / Y", "Ctrl+Shift+Z / Y", "Redo the previously undone edit.", "重做已撤销的修改。"),
            ("Ctrl+O", "Ctrl+O", "Open a Sony .ARW or Nikon .NEF RAW photo (read-only).", "打开 Sony .ARW 或 Nikon .NEF 原始照片（严格只读）。"),
            ("Ctrl+S", "Ctrl+S", "Save the non-destructive .photocoach project and audit history.", "保存无损 .photocoach 工程与完整审计历史。"),
            ("F1", "F1", "Open this Keyboard shortcuts and editing help window.", "打开或前置显示此快捷键与编辑说明窗口。"),
        ),
    ),
    (
        "Crop / Masks / Spots / Curve",
        "裁剪、蒙版、污点与曲线",
        (
            ("Arrows / Ctrl+Arrows", "方向键 / Ctrl+方向键", "Nudge or resize the crop box inside Crop and straighten (=/− scales uniformly; Shift uses fine step).", "在“裁剪与拉直”中平移或缩放裁剪框（=/− 等比缩放；按住 Shift 精细微调）。"),
            ("Dbl-click / Insert / +", "双击曲线 / Insert / +", "Add a control point on the shared RGB curve.", "在 RGB 共享曲线上添加控制点。"),
            ("[ / ] / Arrows (curve)", "[ / ] / 方向键（曲线）", "Select and nudge the active RGB curve point ([ / ] or Ctrl+Left/Right cycles points; Home / End jumps to endpoints; Shift uses fine step).", "在 RGB 曲线中选择并微调当前控制点（[ / ] 或 Ctrl+←/→ 切换点位；Home / End 跳至端点；按住 Shift 精细微调）。"),
            ("Delete / Backspace", "Delete / Backspace", "Remove the selected RGB curve point or active Spot removal mark.", "删除选中的 RGB 曲线控制点或当前选中的污点修复标记。"),
            ("Esc", "Esc", "Cancel an active crop/curve/mask/spot/split drag, brush stroke, neutral WB picker, or Coach region selection.", "取消正在进行的裁剪/曲线/蒙版/污点/分屏拖动、画笔涂抹、白平衡吸管，或清除/取消教练选区。"),
        ),
    ),
    (
        "AI Coach",
        "AI 教练",
        (
            ("Ctrl+Enter", "Ctrl+Enter", "Review and submit the Coach question or photo analysis.", "审阅并提交教练提问或当前照片分析请求。"),
            ("Enter", "Enter", "Insert a new line in the Coach question box.", "在教练提问框中换行。"),
        ),
    ),
)

_EDITING_NOTES_EN = (
    "Fit shows the whole photo. 100% uses one image pixel per physical display pixel.\n"
    "Baseline uses camera white balance and neutral tone/color, keeping crop, angle and distortion; "
    "vignetting and lateral CA are neutral. It is not the camera JPEG.\n"
    "SDR sRGB; monitor ICC conversion remains unverified. Lowering exposure cannot recover decoder-clipped RAW data. "
    "Originals stay strictly read-only."
)
_EDITING_NOTES_ZH = (
    "“适应窗口”显示整张照片；“100%”按 1 图像像素对应 1 物理显示像素渲染原生细节。\n"
    "“原片基准”采用相机白平衡与中性影调/色彩（保留当前裁剪、角度与畸变，暗角与色差保持中性），并非相机直出 JPEG。\n"
    "画面按 SDR sRGB 输出（未校验显示器 ICC 配置文件）；降低曝光无法找回解码阶段已溢出的 RAW 高光。原始照片始终严格只读。"
)


def _set_tab_chain(widgets) -> None:
    """Enforce deterministic visual Tab order across a sequence of widgets."""
    ordered = [w for w in widgets if w is not None]
    for first, second in zip(ordered, ordered[1:]):
        QWidget.setTabOrder(first, second)


class ShortcutsHelpDialog(QDialog):
    """Modeless bilingual darkroom shortcuts and editing notes sheet."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("shortcutsHelpDialog")
        self.setModal(False)
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(min(580, max(380, available.width() - 40)), min(560, max(280, available.height() - 60)))
        else:
            self.resize(560, 540)
        self.setMinimumSize(380, 280)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        self.intro_label = QLabel()
        self.intro_label.setProperty("secondary", True)
        self.intro_label.setWordWrap(True)
        self.intro_label.setTextFormat(Qt.TextFormat.PlainText)
        outer.addWidget(self.intro_label)

        self.scroll = QScrollArea()
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll, 1)

        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(8)

        self._group_boxes: list[tuple[QGroupBox, str, str]] = []
        self._shortcut_rows: list[tuple[QLabel, QLabel, tuple[str, str, str, str]]] = []
        for title_en, title_zh, rows in _SHORTCUT_GROUPS:
            group = QGroupBox(title_en)
            grid = QGridLayout(group)
            grid.setContentsMargins(10, 12, 10, 8)
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(6)
            grid.setColumnStretch(0, 0)
            grid.setColumnStretch(1, 1)
            for row_idx, row in enumerate(rows):
                key_label = QLabel()
                key_label.setTextFormat(Qt.TextFormat.PlainText)
                key_label.setWordWrap(True)
                key_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                key_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
                key_label.setObjectName("shortcutKey")
                desc_label = QLabel()
                desc_label.setTextFormat(Qt.TextFormat.PlainText)
                desc_label.setWordWrap(True)
                desc_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(key_label, row_idx, 0, Qt.AlignmentFlag.AlignTop)
                grid.addWidget(desc_label, row_idx, 1)
                self._shortcut_rows.append((key_label, desc_label, row))
            self._group_boxes.append((group, title_en, title_zh))
            body.addWidget(group)

        self.notes_group = QGroupBox("Editing notes")
        notes_layout = QVBoxLayout(self.notes_group)
        notes_layout.setContentsMargins(10, 12, 10, 8)
        self.notes_label = QLabel()
        self.notes_label.setTextFormat(Qt.TextFormat.PlainText)
        self.notes_label.setWordWrap(True)
        self.notes_label.setProperty("secondary", True)
        notes_layout.addWidget(self.notes_label)
        body.addWidget(self.notes_group)
        body.addStretch(1)

        self.scroll.setWidget(content)
        content.setAutoFillBackground(False)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.hide)
        outer.addWidget(buttons)

        self.set_language(get_language())
        if self.close_button is not None:
            self.close_button.installEventFilter(self)
            self.close_button.setFocus()

    def _handle_scroll_key(self, event) -> bool:
        bar = self.scroll.verticalScrollBar()
        key = event.key()
        if key == Qt.Key.Key_Down:
            bar.triggerAction(bar.SliderAction.SliderSingleStepAdd)
            return True
        if key == Qt.Key.Key_Up:
            bar.triggerAction(bar.SliderAction.SliderSingleStepSub)
            return True
        if key == Qt.Key.Key_PageDown:
            bar.triggerAction(bar.SliderAction.SliderPageStepAdd)
            return True
        if key == Qt.Key.Key_PageUp:
            bar.triggerAction(bar.SliderAction.SliderPageStepSub)
            return True
        if key == Qt.Key.Key_Home:
            bar.setValue(bar.minimum())
            return True
        if key == Qt.Key.Key_End:
            bar.setValue(bar.maximum())
            return True
        return False

    def eventFilter(self, watched, event) -> bool:
        if watched is self.close_button and event.type() == QEvent.Type.KeyPress:
            if self._handle_scroll_key(event):
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        if self._handle_scroll_key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def set_language(self, lang: str) -> None:
        zh = str(lang).lower().startswith("zh")
        self.setWindowTitle(tr("Keyboard shortcuts / Editing help", "暗房快捷键与编辑帮助", lang))
        self.setAccessibleName(self.windowTitle())
        self.intro_label.setText(
            tr(
                "Quick darkroom reference. Keep this window open beside the photo while editing.",
                "暗房常用快捷键与操作说明，可保留在照片旁随时对照查看。",
                lang,
            )
        )
        for group, title_en, title_zh in self._group_boxes:
            group.setTitle(title_zh if zh else title_en)
        for key_label, desc_label, (key_en, key_zh, desc_en, desc_zh) in self._shortcut_rows:
            key_label.setText(native_shortcut_text(key_zh if zh else key_en))
            desc_label.setText(native_shortcut_text(desc_zh if zh else desc_en))
        self.notes_group.setTitle(tr("Editing notes", "编辑说明", lang))
        self.notes_label.setText(_EDITING_NOTES_ZH if zh else _EDITING_NOTES_EN)
        if self.close_button is not None:
            self.close_button.setText(tr("Close", "关闭", lang))
            self.close_button.setAccessibleName(
                tr("Close shortcuts help", "关闭快捷键与编辑帮助", lang)
            )


EXPORT_LONG_EDGE_PRESETS = (4096, 2048, 1600, 1200)


class ExportDialog(QDialog):
    """Compact bilingual export settings dialog with live output dimension preview."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        source_size: tuple[int, int] | None = None,
        initial_options: ExportOptions = ExportOptions(),
        initial_format: str = "jpeg",
        lang: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("exportDialog")
        self.setModal(True)
        self._source_size = (
            (int(source_size[0]), int(source_size[1]))
            if source_size is not None and source_size[0] > 0 and source_size[1] > 0
            else None
        )
        self._lang = "zh" if str(lang or get_language()).lower().startswith("zh") else "en"

        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(min(510, max(400, available.width() - 40)), min(500, max(280, available.height() - 60)))
        else:
            self.resize(480, 460)
        self.setMinimumWidth(400)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(14)

        self.dimensions_label = QLabel()
        self.dimensions_label.setObjectName("exportDimensionsPreview")
        self.dimensions_label.setTextFormat(Qt.TextFormat.PlainText)
        self.dimensions_label.setWordWrap(True)
        outer.addWidget(self.dimensions_label)

        self.scroll = QScrollArea()
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll, 1)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 6, 0)
        body_layout.setSpacing(10)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        self._form = form

        self.format_label = QLabel()
        self.format_combo = QComboBox()
        self.format_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.format_combo.setMinimumContentsLength(10)
        self.format_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.format_combo.addItem("JPEG (8-bit sRGB)", "jpeg")
        self.format_combo.addItem("TIFF (16-bit sRGB)", "tiff")
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        form.addRow(self.format_label, self.format_combo)

        self.size_label = QLabel()
        self.size_preset_combo = QComboBox()
        self.size_preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.size_preset_combo.setMinimumContentsLength(10)
        self.size_preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.size_preset_combo.addItem("Original size", "original")
        for px in EXPORT_LONG_EDGE_PRESETS:
            self.size_preset_combo.addItem(f"Long edge · {px} px", str(px))
        self.size_preset_combo.addItem("Custom long edge…", "custom")
        self.size_preset_combo.currentIndexChanged.connect(self._on_size_preset_changed)
        form.addRow(self.size_label, self.size_preset_combo)

        self.long_edge_label = QLabel()
        self.long_edge_spin = QSpinBox()
        self.long_edge_spin.setRange(MIN_EXPORT_LONG_EDGE, MAX_EXPORT_LONG_EDGE)
        self.long_edge_spin.setSingleStep(64)
        self.long_edge_spin.setSuffix(" px")
        self.long_edge_spin.setValue(DEFAULT_EXPORT_LONG_EDGE)
        self.long_edge_spin.valueChanged.connect(self._on_long_edge_changed)
        form.addRow(self.long_edge_label, self.long_edge_spin)

        self.quality_label = QLabel()
        quality_wrap = QWidget()
        quality_layout = QVBoxLayout(quality_wrap)
        quality_layout.setContentsMargins(0, 0, 0, 0)
        quality_layout.setSpacing(4)
        quality_row = QHBoxLayout()
        quality_row.setContentsMargins(0, 0, 0, 0)
        quality_row.setSpacing(8)
        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(1, 100)
        self.quality_slider.setValue(DEFAULT_JPEG_QUALITY)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(DEFAULT_JPEG_QUALITY)
        self.quality_spin.setFixedWidth(68)
        self.quality_slider.valueChanged.connect(self._on_quality_slider_changed)
        self.quality_spin.valueChanged.connect(self._on_quality_spin_changed)
        quality_row.addWidget(self.quality_slider, 1)
        quality_row.addWidget(self.quality_spin)
        self.quality_hint = QLabel()
        self.quality_hint.setProperty("secondary", True)
        self.quality_hint.setWordWrap(True)
        self.quality_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.quality_hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        quality_layout.addLayout(quality_row)
        quality_layout.addWidget(self.quality_hint)
        form.addRow(self.quality_label, quality_wrap)

        self.sharpening_label = QLabel()
        sharp_wrap = QWidget()
        sharp_layout = QVBoxLayout(sharp_wrap)
        sharp_layout.setContentsMargins(0, 0, 0, 0)
        sharp_layout.setSpacing(4)
        self.sharpening_combo = QComboBox()
        self.sharpening_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sharpening_combo.setMinimumContentsLength(10)
        self.sharpening_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.sharpening_combo.addItem("None", "none")
        self.sharpening_combo.addItem("Screen", "screen")
        self.sharpening_combo.addItem("Print", "print")
        self.sharpening_combo.currentIndexChanged.connect(self._update_preview)
        self.sharpening_hint = QLabel()
        self.sharpening_hint.setProperty("secondary", True)
        self.sharpening_hint.setWordWrap(True)
        self.sharpening_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.sharpening_hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        sharp_layout.addWidget(self.sharpening_combo)
        sharp_layout.addWidget(self.sharpening_hint)
        form.addRow(self.sharpening_label, sharp_wrap)

        body_layout.addLayout(form)

        self.safety_label = QLabel()
        self.safety_label.setProperty("secondary", True)
        self.safety_label.setWordWrap(True)
        self.safety_label.setTextFormat(Qt.TextFormat.PlainText)
        self.safety_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        body_layout.addWidget(self.safety_label)
        body_layout.addStretch(1)

        self.scroll.setWidget(body)
        body.setAutoFillBackground(False)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.confirm_button = QPushButton("Choose filename and export…")
        label_icon(self.confirm_button, "export", "#10243b")
        self.confirm_button.setObjectName("exportAction")
        self.confirm_button.setDefault(True)
        self.confirm_button.clicked.connect(self.accept)
        button_row.addWidget(self.cancel_button)
        button_row.addWidget(self.confirm_button)
        outer.addLayout(button_row)

        self.set_export_options(initial_options, file_format=initial_format)
        self.set_language(self._lang)
        _set_tab_chain(
            (
                self.format_combo,
                self.size_preset_combo,
                self.long_edge_spin,
                self.quality_slider,
                self.quality_spin,
                self.sharpening_combo,
                self.cancel_button,
                self.confirm_button,
            )
        )

    def _sync_reserved_heights(self) -> None:
        dim_line = self.dimensions_label.fontMetrics().lineSpacing()
        self.dimensions_label.setMinimumHeight(dim_line * 2 + 18)
        for label in (self.quality_hint, self.sharpening_hint, self.safety_label):
            line_h = label.fontMetrics().lineSpacing()
            label.setMinimumHeight(line_h * 2 + 4)

    def _commit_spinboxes(self) -> None:
        for spin in (self.long_edge_spin, self.quality_spin):
            raw = spin.cleanText().strip()
            if raw:
                try:
                    spin.setValue(max(spin.minimum(), min(spin.maximum(), int(raw))))
                    continue
                except ValueError:
                    pass
            spin.interpretText()

    def accept(self) -> None:
        self._commit_spinboxes()
        super().accept()

    def export_format(self) -> str:
        return str(self.format_combo.currentData() or "jpeg")

    def export_options(self) -> ExportOptions:
        self._commit_spinboxes()
        key = str(self.size_preset_combo.currentData() or "original")
        resize_mode = "original" if key == "original" else "max_long_edge"
        return ExportOptions(
            resize_mode=resize_mode,
            max_long_edge=int(self.long_edge_spin.value()),
            jpeg_quality=int(self.quality_spin.value()),
            output_sharpening=str(self.sharpening_combo.currentData() or "none"),
        )

    def set_export_options(self, options: ExportOptions, *, file_format: str | None = None) -> None:
        if file_format is not None:
            fmt_idx = self.format_combo.findData("tiff" if str(file_format).lower() == "tiff" else "jpeg")
            if fmt_idx >= 0:
                self.format_combo.blockSignals(True)
                self.format_combo.setCurrentIndex(fmt_idx)
                self.format_combo.blockSignals(False)
        for widget in (
            self.size_preset_combo,
            self.long_edge_spin,
            self.quality_slider,
            self.quality_spin,
            self.sharpening_combo,
        ):
            widget.blockSignals(True)
        try:
            self.quality_slider.setValue(options.jpeg_quality)
            self.quality_spin.setValue(options.jpeg_quality)
            self.long_edge_spin.setValue(options.max_long_edge)
            if options.resize_mode == "original":
                self.size_preset_combo.setCurrentIndex(0)
                self.long_edge_spin.setEnabled(False)
            else:
                preset_idx = self.size_preset_combo.findData(str(options.max_long_edge))
                if preset_idx >= 0:
                    self.size_preset_combo.setCurrentIndex(preset_idx)
                else:
                    custom_idx = self.size_preset_combo.findData("custom")
                    self.size_preset_combo.setCurrentIndex(custom_idx if custom_idx >= 0 else 0)
                self.long_edge_spin.setEnabled(True)
            sharp_idx = self.sharpening_combo.findData(options.output_sharpening)
            if sharp_idx >= 0:
                self.sharpening_combo.setCurrentIndex(sharp_idx)
        finally:
            for widget in (
                self.size_preset_combo,
                self.long_edge_spin,
                self.quality_slider,
                self.quality_spin,
                self.sharpening_combo,
            ):
                widget.blockSignals(False)
        self._sync_format_controls()
        self._update_preview()

    def _on_format_changed(self) -> None:
        self._sync_format_controls()
        self._update_preview()

    def _sync_format_controls(self) -> None:
        is_jpeg = self.export_format() == "jpeg"
        self.quality_slider.setEnabled(is_jpeg)
        self.quality_spin.setEnabled(is_jpeg)

    def _on_size_preset_changed(self) -> None:
        key = str(self.size_preset_combo.currentData() or "original")
        if key == "original":
            self.long_edge_spin.setEnabled(False)
        elif key.isdigit():
            self.long_edge_spin.setEnabled(True)
            self.long_edge_spin.blockSignals(True)
            self.long_edge_spin.setValue(int(key))
            self.long_edge_spin.blockSignals(False)
        else:
            self.long_edge_spin.setEnabled(True)
            self.long_edge_spin.setFocus()
        self._update_preview()

    def _on_long_edge_changed(self, value: int) -> None:
        if self.long_edge_spin.isEnabled():
            preset_idx = self.size_preset_combo.findData(str(int(value)))
            target_idx = preset_idx if preset_idx >= 0 else self.size_preset_combo.findData("custom")
            if target_idx >= 0 and target_idx != self.size_preset_combo.currentIndex():
                self.size_preset_combo.blockSignals(True)
                self.size_preset_combo.setCurrentIndex(target_idx)
                self.size_preset_combo.blockSignals(False)
        self._update_preview()

    def _on_quality_slider_changed(self, value: int) -> None:
        if self.quality_spin.value() != value:
            self.quality_spin.blockSignals(True)
            self.quality_spin.setValue(value)
            self.quality_spin.blockSignals(False)
        self._update_preview()

    def _on_quality_spin_changed(self, value: int) -> None:
        if self.quality_slider.value() != value:
            self.quality_slider.blockSignals(True)
            self.quality_slider.setValue(value)
            self.quality_slider.blockSignals(False)
        self._update_preview()

    def _update_preview(self) -> None:
        zh = self._lang == "zh"
        opts = self.export_options()
        is_jpeg = self.export_format() == "jpeg"
        if self._source_size is not None:
            sw, sh = self._source_size
            tw, th = export_target_size((sw, sh), opts)
            mp = (tw * th) / 1_000_000.0
            if opts.resize_mode == "max_long_edge" and max(sw, sh) <= opts.max_long_edge:
                dim_text = (
                    f"导出尺寸：{tw} × {th} px（{mp:.2f} MP · 原图 {sw} × {sh}，不放大）"
                    if zh
                    else f"Output dimensions: {tw} × {th} px ({mp:.2f} MP · original {sw} × {sh}, no upscale)"
                )
            elif opts.resize_mode == "max_long_edge":
                dim_text = (
                    f"导出尺寸：{tw} × {th} px（{mp:.2f} MP · 原尺寸 {sw} × {sh}）"
                    if zh
                    else f"Output dimensions: {tw} × {th} px ({mp:.2f} MP · from {sw} × {sh})"
                )
            else:
                dim_text = (
                    f"导出尺寸：{tw} × {th} px（{mp:.2f} MP · 原始尺寸）"
                    if zh
                    else f"Output dimensions: {tw} × {th} px ({mp:.2f} MP · full size)"
                )
        elif opts.resize_mode == "max_long_edge":
            dim_text = (
                f"导出尺寸：长边 ≤ {opts.max_long_edge} px（不超过原图原生尺寸）"
                if zh
                else f"Output dimensions: Long edge ≤ {opts.max_long_edge} px (never upscales past full size)"
            )
        else:
            dim_text = (
                "导出尺寸：完整原生分辨率（已包含当前裁剪与拉直）"
                if zh
                else "Output dimensions: Full native resolution (after active crop and straighten)"
            )
        self.dimensions_label.setText(dim_text)
        if is_jpeg:
            self.quality_hint.setText(
                "8-bit sRGB JPEG（4:4:4 无色度子采样，内嵌 sRGB ICC）。推荐 90–95，较小数值体积更小。"
                if zh
                else "8-bit sRGB JPEG (4:4:4 chroma, embedded sRGB ICC). 90–95 preserves fine detail."
            )
        else:
            self.quality_hint.setText(
                "16 位无压缩 RGB TIFF，不应用 JPEG 有损压缩。"
                if zh
                else "Uncompressed 16-bit RGB TIFF does not use JPEG quality."
            )
        sharp_hints = {
            "none": (
                "保持已编辑图像与细节面板结果不变。"
                if zh
                else "Keep exact edited pixels with no extra export sharpening."
            ),
            "screen": (
                "针对显示器观看的轻微输出锐化（建议与长边缩放搭配）。"
                if zh
                else "Crisp, halo-guarded luminance sharpening tuned for screen viewing."
            ),
            "print": (
                "针对纸质输出衰减的较强输出锐化，保持纯灰与高光边缘平滑。"
                if zh
                else "Stronger halo-guarded luminance sharpening compensating for print dot gain."
            ),
        }
        self.sharpening_hint.setText(sharp_hints[opts.output_sharpening])

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        self.setWindowTitle("导出设置" if zh else "Export photo")
        self.setAccessibleName(self.windowTitle())

        self.format_label.setText("文件格式" if zh else "Format")
        self.size_label.setText("尺寸预设" if zh else "Output size")
        self.long_edge_label.setText("最长边" if zh else "Max long edge")
        self.quality_label.setText("JPEG 质量" if zh else "JPEG quality")
        self.sharpening_label.setText("输出锐化" if zh else "Output sharpening")

        fmt_texts = (
            ("JPEG（8 位 sRGB）", "TIFF（16 位 sRGB）")
            if zh
            else ("JPEG (8-bit sRGB)", "TIFF (16-bit sRGB)")
        )
        for idx, label in enumerate(fmt_texts):
            self.format_combo.setItemText(idx, label)

        size_texts = (
            (
                "原始全尺寸",
                "长边 · 4096 px（4K / 大尺寸展示）",
                "长边 · 2048 px（网页 / 作品集）",
                "长边 · 1600 px（标准社交分享）",
                "长边 · 1200 px（轻量快速分享）",
                "自定义长边…",
            )
            if zh
            else (
                "Original size",
                "Long edge · 4096 px (4K / Large display)",
                "Long edge · 2048 px (Web / Portfolio)",
                "Long edge · 1600 px (Standard share)",
                "Long edge · 1200 px (Compact share)",
                "Custom long edge…",
            )
        )
        for idx, label in enumerate(size_texts):
            self.size_preset_combo.setItemText(idx, label)

        sharp_texts = (
            ("无（保持当前细节）", "屏幕输出（轻柔清晰）", "打印输出（增强细节）")
            if zh
            else ("None", "Screen", "Print")
        )
        for idx, label in enumerate(sharp_texts):
            self.sharpening_combo.setItemText(idx, label)

        self.safety_label.setText(
            "使用最新已提交调色参数做全尺寸无损渲染；不包含对比叠加或原片 EXIF/GPS；原始 RAW 始终只读。"
            if zh
            else "Renders latest committed edits from full-resolution RAW without comparison overlays or source EXIF/GPS. Originals stay read-only."
        )
        self.cancel_button.setText("取消" if zh else "Cancel")
        self.confirm_button.setText("选择文件名并导出…" if zh else "Choose filename and export…")

        self.format_combo.setAccessibleName("导出格式" if zh else "Export format")
        self.size_preset_combo.setAccessibleName("导出尺寸预设" if zh else "Export size preset")
        self.long_edge_spin.setAccessibleName("导出最长边" if zh else "Export maximum long edge")
        self.quality_slider.setAccessibleName("导出 JPEG 质量滑块" if zh else "Export JPEG quality slider")
        self.quality_spin.setAccessibleName("导出 JPEG 质量数值" if zh else "Export JPEG quality value")
        self.sharpening_combo.setAccessibleName("导出输出锐化" if zh else "Export output sharpening")
        self.confirm_button.setAccessibleName("确认导出设置" if zh else "Confirm export options")
        self.cancel_button.setAccessibleName("取消导出" if zh else "Cancel export")

        self.format_combo.setToolTip(
            "选择导出文件格式（8 位 JPEG 或 16 位未压缩 TIFF）。"
            if zh
            else "Choose output format (8-bit JPEG or 16-bit uncompressed TIFF)."
        )
        self.size_preset_combo.setToolTip(
            "保持完整裁剪后原生像素，或按长边等比缩小（绝不放大）。"
            if zh
            else "Export at full cropped native pixels or downscale by longest edge without upscaling."
        )
        self.long_edge_spin.setToolTip(
            "指定导出长边像素上限（64–32768 px）；若原图更小则保持原尺寸。"
            if zh
            else "Maximum longest-edge dimension in pixels (64–32768 px); smaller images are never upscaled."
        )
        q_tip = (
            "设置 JPEG 压缩质量（1–100，默认 95；16 位 TIFF 不使用此项）。"
            if zh
            else "JPEG encoding quality (1–100, default 95; disabled for 16-bit TIFF)."
        )
        self.quality_slider.setToolTip(q_tip)
        self.quality_spin.setToolTip(q_tip)
        self.sharpening_combo.setToolTip(
            "在最终缩放后施加保护高光与防光晕的亮度输出锐化，不改变编辑历史。"
            if zh
            else "Apply non-destructive halo-guarded luminance sharpening after resize; does not alter edit history."
        )
        self.confirm_button.setToolTip(
            "确认导出设置并选择新文件名（不覆盖已有文件或原始 RAW）。"
            if zh
            else "Confirm export settings and choose a new destination filename."
        )
        self.cancel_button.setToolTip("关闭导出设置，不做任何修改。" if zh else "Close export settings without exporting.")

        self._sync_reserved_heights()
        self._update_preview()


class _CanvasHints(ElidedLabel):
    """Show only complete shortcuts beside the loupe. Keep all of them on hover."""
    def _fit(self):
        visible = self._full_text
        while visible and self.fontMetrics().horizontalAdvance(visible) > self.width():
            visible = visible.rpartition(" · ")[0]
        QLabel.setText(self, visible)


class _CompactHeader(QWidget):
    """Allow jumping directly below 1140 px before resizeEvent hides Open/Batch labels."""
    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())


def build_workspace(self) -> None:
    body = self.editor_page = QWidget()
    body.setObjectName("editorPage")
    layout = QVBoxLayout(body)
    layout.setContentsMargins(12, 10, 12, 8)
    layout.setSpacing(6)
    bar = _CompactHeader()
    bar.setObjectName("editorHeader")
    toolbar = self.header_layout = QHBoxLayout(bar)
    toolbar.setContentsMargins(0, 0, 0, 0)
    toolbar.setSpacing(5)
    self.home_button = QToolButton()
    self.home_button.setObjectName("homeButton")
    self.home_button.setIcon(brand_icon())
    self.home_button.setIconSize(QSize(26, 26))
    self.home_button.setAccessibleName("PhotoCoach home")
    self.home_button.setToolTip("Return home and keep this edit open")
    self.home_button.clicked.connect(self.show_home)
    toolbar.addWidget(self.home_button)
    self.open_button = QToolButton()
    self.open_button.setText("Open")
    self.open_button.setToolTip("Open RAW photo or project")
    label_icon(self.open_button, "folder")
    self.open_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    self.open_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
    open_menu = QMenu(self.open_button)
    self.open_raw_action = open_menu.addAction("Open RAW…", self.choose_raw)
    self.open_project_button = open_menu.addAction("Open project…", self.choose_project)
    self.open_button.setMenu(open_menu)
    self.open_button.clicked.connect(self.choose_raw)
    self.save_project_button = QPushButton("Save project")
    label_icon(self.save_project_button, "save")
    self.save_project_button.setToolTip(native_shortcut_text(
        "Save non-destructive edits, snapshots, and audit history to a .photocoach project file (Ctrl+S). Originals stay read-only."
    ))
    self.save_project_button.clicked.connect(self.save_project)
    self.batch_button = QToolButton()
    self.batch_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    self.batch_button.setText("Batch…")
    label_icon(self.batch_button, "batch")
    self.batch_button.setObjectName("batchRetouchButton")
    self.batch_button.setAccessibleName("Batch auto-retouch and save")
    self.batch_button.setToolTip(
        "Select a folder or multiple photos for automated verified AI retouching and auto-saving (originals stay read-only)."
    )
    self.batch_button.clicked.connect(self.open_batch_retouch)
    self.export_button = QPushButton("Export image")
    label_icon(self.export_button, "export", "#10243b")
    self.export_button.setObjectName("exportAction")
    self.export_button.setToolTip(
        "Render and export a finished JPEG or 16-bit TIFF image to a new file (originals stay read-only)."
    )
    self.export_button.clicked.connect(self.choose_export)
    for button in (self.open_button, self.save_project_button, self.batch_button):
        toolbar.addWidget(button)
    self.filename = ElidedLabel(mode=Qt.TextElideMode.ElideMiddle)
    self.filename.setObjectName("fileTitle")
    self.filename.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self.filename.setText("No photo open")
    toolbar.addWidget(self.filename, 1)
    self.unsaved_label = QLabel("● Unsaved")
    self.unsaved_label.setObjectName("unsavedBadge")
    self.unsaved_label.setAccessibleName("Unsaved project changes")
    self.unsaved_label.setToolTip(native_shortcut_text(
        "This photo has unsaved project changes. Click Save project (Ctrl+S) to save a .photocoach project file."
    ))
    self.unsaved_label.hide()
    toolbar.addWidget(self.unsaved_label)
    self.photo_info_button = QToolButton()
    self.photo_info_button.setText("Info")
    self.photo_info_button.setIcon(icon("info"))
    self.photo_info_button.setAccessibleName("Photo information")
    self.photo_info_button.setToolTip("Dimensions and shooting information")
    self.photo_info_button.setCheckable(True)
    toolbar.addWidget(self.photo_info_button)
    self.lang_button = QPushButton("中文 / EN")
    self.lang_button.setCheckable(True)
    self.lang_button.setToolTip("Switch interface language between Chinese and English (切换中英双语界面)")
    self.lang_button.clicked.connect(self.toggle_language)
    toolbar.addWidget(self.lang_button)
    self.coach_collapse = QPushButton("Open coach")
    label_icon(self.coach_collapse, "coach", "#b4d4ff")
    self.coach_collapse.setObjectName("coachToggleButton")
    self.coach_collapse.setCheckable(True)
    self.coach_collapse.setAccessibleName("Toggle Coach side dock")
    self.coach_collapse.setToolTip("Open or hide the AI Coach right-side dock without shrinking photo height.")
    self.coach_collapse.toggled.connect(self._set_coach_collapsed)
    toolbar.addWidget(self.coach_collapse)
    toolbar.addWidget(self.export_button)
    self.more_button = QToolButton()
    self.more_button.setText("More")
    self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    more_menu = QMenu(self.more_button)
    self.preview_details_action = more_menu.addAction("Preview details…", self._show_preview_details)
    self.shortcuts_action = more_menu.addAction("Keyboard shortcuts…", self._show_shortcuts_help)
    self.report_button = more_menu.addAction("Save diagnostics…", self.save_diagnostics)
    self.more_button.setMenu(more_menu)
    toolbar.addWidget(self.more_button)
    self.connection_label = QLabel("Local processing · Mock coach")
    self.connection_label.setProperty("secondary", True)
    layout.addWidget(bar)
    top_divider = QFrame()
    top_divider.setFrameShape(QFrame.Shape.HLine)
    top_divider.setObjectName("headerRule")
    top_divider.setFixedHeight(1)
    layout.addWidget(top_divider)
    self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
    self.workspace_splitter.setObjectName("workspaceSplitter")
    # Allow the window to cross into the shared-sidebar layout while Coach is
    # open. The minimum of three simultaneous panes would block that resize.
    self.workspace_splitter.setMinimumWidth(840)
    self.workspace_splitter.setChildrenCollapsible(False)
    self.workspace_splitter.setHandleWidth(8)
    splitter = self.editor_splitter = QSplitter()
    splitter.setChildrenCollapsible(False)
    self.preview = ImageView()
    self.preview.setObjectName("photoCanvas")
    self.preview.setAccessibleName("Photo canvas")
    image_panel = QWidget()
    image_panel.setObjectName("photoPanel")
    image_layout = QVBoxLayout(image_panel)
    image_layout.setContentsMargins(0, 0, 0, 0)
    def toolbar_group():
        group = QWidget()
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        return group, row
    navigation, nav_row = toolbar_group()
    comparison = self.compare_group = QFrame()
    comparison.setObjectName("compareGroup")
    comparison.setAccessibleName("Before and After comparison controls")
    compare_row = QHBoxLayout(comparison)
    compare_row.setContentsMargins(5, 2, 3, 2)
    compare_row.setSpacing(2)
    quality, quality_row = toolbar_group()
    self.fit_button = QPushButton("Fit")
    self.fit_button.clicked.connect(self.preview.fit)
    self.fit_button.setCheckable(True)
    self.fit_button.setAccessibleName("Fit photo to canvas")
    self.fit_button.setToolTip("Fit whole photo to the viewport (or double-click canvas).")
    self.fit_button.ensurePolished()
    self.fit_button.setMinimumWidth(max(44, self.fit_button.fontMetrics().horizontalAdvance(self.fit_button.text()) + 22))
    self.actual_size_button = QPushButton("100%")
    self.actual_size_button.clicked.connect(lambda: self.preview.actual_size())
    self.actual_size_button.setCheckable(True)
    self.actual_size_button.setAccessibleName("Zoom to 100%")
    self.actual_size_button.setToolTip("Inspect native 1:1 pixels (100% zoom).")
    self.zoom_label = QLabel("Fit")
    self.zoom_label.setProperty("secondary", True)
    self.zoom_label.ensurePolished()
    zoom_fm = self.zoom_label.fontMetrics()
    self.zoom_label.setFixedWidth(max(zoom_fm.horizontalAdvance('Fit · 800%'), zoom_fm.horizontalAdvance('适应 · 800%')) + 6)
    self.zoom_preset_button = QToolButton()
    self.zoom_preset_button.setObjectName("zoomPresetButton")
    self.zoom_preset_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    self.zoom_preset_button.setArrowType(Qt.ArrowType.DownArrow)
    self.zoom_preset_button.setFixedWidth(24)
    self.zoom_preset_button.setAccessibleName("Zoom presets")
    self.zoom_preset_button.setToolTip("Choose canvas zoom preset (Fit, 50%, 100%, 200%)")
    zoom_menu = self.zoom_preset_menu = QMenu(self.zoom_preset_button)
    self.zoom_preset_actions = {}
    for key, ratio in ZOOM_PRESETS:
        preset_title = "Fit" if ratio is None else f"{round(ratio * 100)}%"
        action = zoom_menu.addAction(preset_title)
        action.setCheckable(True)
        if ratio is None:
            action.triggered.connect(self.preview.fit)
        else:
            action.triggered.connect(lambda checked=False, z=ratio: self.preview.set_zoom(z))
        self.zoom_preset_actions[key] = action
    self.zoom_preset_button.setMenu(zoom_menu)
    self.detail_label = QLabel("Quick preview")
    self.detail_label.setProperty("secondary", True)
    # Keep a stable slot across quality updates, but don't reserve width for the
    # long internal error state. _view_status displays it as "Preview unavailable".
    self.detail_label.ensurePolished()
    status_metrics = self.detail_label.fontMetrics()
    self.detail_label.setFixedWidth(max(status_metrics.horizontalAdvance(text) for text in (
        "Preview unavailable", "Detail unavailable", "Opening photo…",
        "调节预览不可用", "正在打开照片…",
    )) + 8)
    self.clipping=QPushButton('Clipping')
    self.clipping.setCheckable(True)
    self.clipping.setAccessibleName("Show SDR clipping overlay")
    self.clipping.setToolTip(
        "Displayed SDR limits: red = any channel at 255; blue = all channels at 0. "
        "For per-channel R/G/B highlight clipping, use RGB tint on the Histogram header. "
        "Reduced previews can miss small clipped regions. Not RAW clipping or recoverability. "
        "Overlays are never exported or sent to AI."
    )
    self.retry_detail_button = QPushButton("Retry detail")
    self.retry_detail_button.setAccessibleName("Retry full detail render")
    self.retry_detail_button.clicked.connect(self.request_detail)
    self.retry_detail_button.hide()
    for widget in (self.fit_button, self.actual_size_button, self.zoom_label, self.zoom_preset_button):
        nav_row.addWidget(widget)
    self.compare_group_label = QLabel("Compare")
    self.compare_group_label.setObjectName("compareGroupLabel")
    self.compare_group_label.setTextFormat(Qt.TextFormat.PlainText)
    compare_row.addWidget(self.compare_group_label)
    self.compare = QPushButton("Before")
    self.compare.setCheckable(True)
    self.compare.setAccessibleName("Show before reference")
    self.compare.setToolTip(
        "View the Before reference (Camera as-shot embedded JPEG by default, or RAW initial development). "
        "Use the arrow menu to switch reference or view the full uncropped original."
    )
    self.compare.toggled.connect(self.change_compare)
    self.compare_ref_button = QToolButton()
    self.compare_ref_button.setObjectName("compareRefButton")
    self.compare_ref_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    self.compare_ref_button.setArrowType(Qt.ArrowType.DownArrow)
    self.compare_ref_button.setFixedWidth(18)
    self.compare_ref_button.setAccessibleName("Comparison reference options")
    self.compare_ref_button.setToolTip(
        "Switch Before reference between Camera as-shot (embedded JPEG) and RAW initial development, "
        "or view the full uncropped original."
    )
    compare_ref_menu = self.compare_ref_menu = QMenu(self.compare_ref_button)
    self.compare_ref_actions = {}
    for mode_id, title in (
        ("camera_as_shot", "Camera as-shot (embedded JPEG)"),
        ("raw_baseline", "RAW initial development"),
    ):
        act = compare_ref_menu.addAction(title)
        act.setCheckable(True)
        act.setChecked(mode_id == "camera_as_shot")
        act.triggered.connect(lambda checked=False, m=mode_id: self.set_compare_reference_mode(m))
        self.compare_ref_actions[mode_id] = act
    compare_ref_menu.addSeparator()
    self.compare_uncropped_action = compare_ref_menu.addAction("Full uncropped original")
    self.compare_uncropped_action.setCheckable(True)
    self.compare_uncropped_action.setChecked(False)
    self.compare_uncropped_action.toggled.connect(self.set_compare_uncropped)
    self.compare_ref_button.setMenu(compare_ref_menu)
    self.edited_button = QPushButton("After")
    self.edited_button.setCheckable(True)
    self.edited_button.setChecked(True)
    self.edited_button.setAccessibleName("Show after edited photo")
    self.edited_button.setToolTip("Show your current edited photo (After).")
    self.edited_button.clicked.connect(lambda: self.change_compare(False))
    compare_row.addWidget(self.compare)
    compare_row.addWidget(self.compare_ref_button)
    compare_row.addWidget(self.edited_button)
    self.split_compare_button = QPushButton("Split")
    self.split_compare_button.setCheckable(True)
    self.split_compare_button.setAccessibleName("Split wipe comparison")
    self.split_compare_button.setToolTip(
        "Drag the vertical divider on the photo to compare Before (Baseline or active A/B snapshot) against After at any zoom."
    )
    self.split_compare_button.toggled.connect(self.set_split_compare)
    self.hold_before_button = QPushButton("Hold")
    self.hold_before_button.setObjectName("holdBeforeButton")
    self.hold_before_button.setAccessibleName("Hold to peek Before")
    self.hold_before_button.setToolTip(
        "Press and hold (or hold \\ key) to temporarily peek Before (Baseline or active snapshot)."
    )
    self.hold_before_button.pressed.connect(lambda: self._set_hold_before(True))
    self.hold_before_button.released.connect(lambda: self._set_hold_before(False))
    compare_row.addWidget(self.split_compare_button)
    compare_row.addWidget(self.hold_before_button)
    self.composition_button = QPushButton("Crop / Straighten")
    self.composition_button.setAccessibleName("Crop and straighten")
    self.composition_button.setToolTip("Crop and straighten (rotate up to ±15°). Non-destructive; the original RAW is never modified.")
    self.composition_button.clicked.connect(self.open_composition)
    self.detail_busy = QProgressBar()
    self.detail_busy.setRange(0, 0)
    self.detail_busy.setTextVisible(False)
    self.detail_busy.setFixedSize(28, 5)
    busy_policy=self.detail_busy.sizePolicy()
    busy_policy.setRetainSizeWhenHidden(True)
    self.detail_busy.setSizePolicy(busy_policy)
    self.detail_busy.hide()
    for widget in (self.composition_button, self.clipping, self.detail_busy, self.detail_label, self.retry_detail_button):
        quality_row.addWidget(widget)
    self.photo_toolbar = PhotoToolbar(navigation, comparison, quality)
    image_layout.addWidget(self.photo_toolbar)
    image_layout.addWidget(self.preview, 1)
    hint = self.canvas_hint_label = _CanvasHints()
    hint.setText(native_shortcut_text("Ctrl + wheel: zoom · Space + drag: pan · Hold \\: peek Before · Double-click: Fit / 100%"))
    hint.setStyleSheet("color:#c4c4c4;font-size:12px")
    hints = QHBoxLayout()
    hints.setSpacing(10)
    self.focus_button = QPushButton()
    self.focus_button.setObjectName("focusView")
    self.focus_button.setCheckable(True)
    self.focus_button.setCursor(Qt.CursorShape.PointingHandCursor)
    self.focus_button.toggled.connect(self._set_focus_view)
    self._refresh_focus_button()
    hints.addWidget(self.focus_button)
    hints.addWidget(hint, 1)
    self.loupe_container = QWidget()
    self.loupe_container.setObjectName("loupeReadout")
    loupe_row = QHBoxLayout(self.loupe_container)
    loupe_row.setContentsMargins(0, 0, 0, 0)
    loupe_row.setSpacing(5)
    self.loupe_swatch = QFrame()
    self.loupe_swatch.setObjectName("loupeSwatch")
    self.loupe_swatch.setFixedSize(10, 10)
    self.loupe_swatch.setStyleSheet("background:#202020;border:1px solid #555555;border-radius:2px;")
    self.loupe_label = QLabel("")
    self.loupe_label.setObjectName("loupeLabel")
    self.loupe_label.setTextFormat(Qt.TextFormat.PlainText)
    self.loupe_label.setAccessibleName("Pixel RGB and luminance readout")
    self.loupe_label.setStyleSheet("color:#ebebeb;font-size:12px;")
    loupe_row.addWidget(self.loupe_swatch)
    loupe_row.addWidget(self.loupe_label)
    self.loupe_container.hide()
    hints.addWidget(self.loupe_container)
    self.view_notice = QLabel()
    self.view_notice.setTextFormat(Qt.TextFormat.PlainText)
    self.view_notice.setStyleSheet("color:#79afff;font-size:12px")
    hints.addWidget(self.view_notice)
    hint.ensurePolished()
    self.loupe_label.ensurePolished()
    self.view_notice.ensurePolished()
    hint_row_h = max(14, hint.fontMetrics().height(), self.loupe_label.fontMetrics().height(), self.view_notice.fontMetrics().height())
    hint.setFixedHeight(hint_row_h)
    self.loupe_container.setFixedHeight(hint_row_h)
    self.view_notice.setFixedHeight(hint_row_h)
    image_layout.addLayout(hints)
    self.preview.viewChanged.connect(self._view_changed)
    self.preview.statusChanged.connect(self._view_status)
    self.preview.hoverSampleChanged.connect(self._update_loupe_readout)
    self.preview.coachRoiChanged.connect(self._on_coach_roi_changed)
    self.preview.coachRoiModeChanged.connect(self._on_coach_roi_mode_changed)
    splitter.addWidget(image_panel)
    panel = QFrame()
    panel.setObjectName("editPanel")
    panel.setMinimumWidth(0)
    side = QVBoxLayout(panel)
    self.metadata_label = QLabel("Dimensions and shooting information appear after decoding.")
    self.metadata_label.setWordWrap(True)
    self.metadata_label.setTextFormat(Qt.TextFormat.PlainText)
    self.photo_info = QDialog(self)
    self.photo_info.setWindowTitle("Photo information")
    self.photo_info.setAccessibleName("Photo information")
    info_avail = self.screen().availableGeometry() if self.screen() is not None else None
    self.photo_info.resize(
        min(460, max(340, info_avail.width() - 40)) if info_avail is not None else 460,
        min(260, max(200, info_avail.height() - 60)) if info_avail is not None else 260,
    )
    info_layout = QVBoxLayout(self.photo_info)
    info_layout.addWidget(self.metadata_label)
    info_close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    self.photo_info_close = info_close.button(QDialogButtonBox.StandardButton.Close)
    if self.photo_info_close is not None:
        self.photo_info_close.setAccessibleName("Close photo information")
    info_close.rejected.connect(self.photo_info.reject)
    info_layout.addWidget(info_close)
    def show_info(visible):
        self.photo_info.setVisible(visible)
    self.photo_info_button.toggled.connect(show_info)
    self.photo_info.finished.connect(lambda: self.photo_info_button.setChecked(False))
    self.undo_button = QToolButton()
    self.redo_button = QToolButton()
    for button, command, title in ((self.undo_button, "undo", "Undo"), (self.redo_button, "redo", "Redo")):
        button.setIcon(icon(command))
        button.setText(title)
        button.setAccessibleName(title)
        button.setToolTip(title)
        button.setIconSize(QSize(17, 17))
    self.reset_button = QPushButton("Reset edits")
    self.reset_button.setProperty("compact", True)
    self.undo_button.clicked.connect(self.undo)
    self.redo_button.clicked.connect(self.redo)
    self.reset_button.clicked.connect(self.reset_edits)
    toolbar.insertWidget(4, self.undo_button)
    toolbar.insertWidget(5, self.redo_button)
    self.histogram = HistogramView(compact=True)
    self.histogram.channelClippingToggled.connect(self._on_channel_clipping_toggled)
    side.addWidget(self.histogram)
    self.base_rendering = EditComboBox()
    for title, mode in (("Natural / As Shot", "natural_v1"), ("Neutral / Flat", "neutral_v1"), ("Legacy", "legacy_v1")):
        self.base_rendering.addItem(title, mode)
    self.base_rendering.setCurrentIndex(0)
    self.base_rendering.setAccessibleName("Base rendering")
    self.base_rendering.setToolTip("As-shot white balance and camera color conversion; a fixed baseline look, separate from creative sliders.")
    self.base_rendering.currentIndexChanged.connect(self._base_rendering_changed)
    self.base_rendering_label = QLabel("Base rendering")
    base_row = QHBoxLayout()
    base_row.addWidget(self.base_rendering_label)
    base_row.addWidget(self.base_rendering, 1)
    side.addLayout(base_row)
    self.presets_section = ToolSection("Presets")
    self.presets_panel = PresetsPanel()
    self.presets_panel.saveRequested.connect(self.save_look_preset)
    self.presets_panel.applyRequested.connect(self.apply_look_preset)
    self.presets_panel.renameRequested.connect(self._prompt_rename_look_preset)
    self.presets_panel.deleteRequested.connect(self.delete_look_preset)
    self.presets_panel.importRequested.connect(self.choose_import_preset_bundle)
    self.presets_panel.exportRequested.connect(self.choose_export_preset_bundle)
    self.presets_section.content.addWidget(self.presets_panel)
    self.light_section = ToolSection("Light", True)
    # Second entry point to the same crop/straighten dialog as the photo toolbar.
    self.crop_section = ToolSection("Crop and straighten")
    self.crop_summary = QLabel("Full frame · Angle +0.00°")
    self.crop_summary.setProperty("secondary", True)
    self.crop_summary.setTextFormat(Qt.TextFormat.PlainText)
    self.crop_section.content.addWidget(self.crop_summary)
    crop_row = QHBoxLayout()
    self.crop_open_button = QPushButton("Crop and straighten…")
    self.crop_open_button.setProperty("compact", True)
    self.crop_open_button.setAccessibleName("Crop and straighten")
    self.crop_open_button.setToolTip("Open the crop and straighten editor (rotate up to ±15°).")
    self.crop_open_button.clicked.connect(self.open_composition)
    self.crop_reset_button = QPushButton("Reset")
    self.crop_reset_button.setProperty("compact", True)
    self.crop_reset_button.setAccessibleName("Reset crop and straighten")
    self.crop_reset_button.setToolTip("Restore the full frame and 0° angle. One Undo step.")
    self.crop_reset_button.clicked.connect(self.reset_composition)
    crop_row.addWidget(self.crop_open_button, 1)
    crop_row.addWidget(self.crop_reset_button)
    self.crop_section.content.addLayout(crop_row)
    self.lens_section = ToolSection("Lens corrections")
    self.lens_editor = LensEditor()
    self.lens_section.content.addWidget(self.lens_editor)
    self.lens_editor.gestureStarted.connect(lambda: self._begin_parameter_gesture("lens_corrections"))
    self.lens_editor.gestureEnded.connect(self._finish_gesture)
    self.lens_editor.valuesChanged.connect(lambda values: self.change_parameter("lens_corrections", values))
    self.lens_editor.resetRequested.connect(lambda values: self.change_parameter("lens_corrections", values, sync=True))
    self.detail_section = ToolSection("Detail")
    self.detail_editor = DetailEditor()
    self.detail_section.content.addWidget(self.detail_editor)
    self.detail_editor.gestureStarted.connect(lambda: self._begin_parameter_gesture("detail"))
    self.detail_editor.gestureEnded.connect(self._finish_gesture)
    self.detail_editor.valuesChanged.connect(lambda values: self.change_parameter("detail", values))
    self.detail_editor.resetRequested.connect(lambda values: self.change_parameter("detail", values, sync=True))
    self.local_section = ToolSection('Local adjustments')
    self.local_gradients=GradientEditor()
    self.local_section.content.addWidget(self.local_gradients)
    self.local_controller=GradientController(self,self.local_gradients)
    self.spots_section = ToolSection("Spot removal")
    self.spots_editor = SpotEditor()
    self.spots_section.content.addWidget(self.spots_editor)
    self.spots_controller = SpotController(self, self.spots_editor)
    self.color_section = ToolSection("Color")
    self.curve_section = ToolSection("Curve")
    self._section_defaults = EditValues()
    self._section_parameters = {
        self.light_section: ("exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks"),
        self.crop_section: ("composition",),
        self.lens_section: ("lens_corrections",),
        self.detail_section: ("detail",),
        self.local_section: ("local_gradients",),
        self.spots_section: ("spots",),
        self.color_section: ("raw_options", "vibrance", "saturation", "color_mixer", "color_grading"),
        self.curve_section: ("rgb_curve",),
    }
    for section in (self.presets_section, *self._section_parameters):
        side.addWidget(section)
    light = self.light_section.content
    light.setSpacing(1)
    color = self.color_section.content
    curve = self.curve_section.content
    self.exposure_slider = EditSlider(Qt.Orientation.Horizontal)
    self.exposure_slider.setAccessibleName("Exposure")
    self.exposure_slider.setToolTip("Global linear exposure compensation (-5.00 to +5.00 EV). Double-click to reset.")
    self.exposure_slider.setRange(-500, 500)
    self.exposure_label = ParameterLabel(
        "Exposure  +0.00 EV", slider=self.exposure_slider, parameter="exposure_ev", unit=" EV",
    )
    light.addWidget(self.exposure_label)
    self.exposure_slider.sliderPressed.connect(lambda: self._begin_parameter_gesture("exposure_ev"))
    self.exposure_slider.sliderReleased.connect(self._finish_gesture)
    self.exposure_slider.valueChanged.connect(self.change_exposure)
    self.exposure_slider.doubleClicked.connect(lambda: self._reset_slider_parameter("exposure_ev", 0.0))
    light.addWidget(self.exposure_slider)
    form = QFormLayout()
    self.wb_form = form
    self.wb_mode = EditComboBox()
    self.wb_mode.setAccessibleName("White balance mode")
    self.wb_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    self.wb_mode.setMinimumContentsLength(10)
    self.wb_mode.addItems(["Camera", "Custom · sensor RGB gains"])
    self.wb_mode.currentIndexChanged.connect(self._wb_mode_changed)
    self.wb_label = QLabel("White balance")
    form.addRow(self.wb_label, self.wb_mode)
    self.balance_sliders = []
    self.balance_labels = []
    for index, (name, limit) in enumerate((("Warmth", 200), ("Tint", 400))):
        slider = EditSlider(Qt.Orientation.Horizontal)
        slider.setAccessibleName(name)
        slider.setRange(-limit, limit)
        label = ParameterLabel(slider=slider, parameter=name.lower())
        slider.setToolTip("Draft only: apply white balance to process RAW. Relative sensor balance in stops, not calibrated Kelvin. Positive warmth favors red over blue; positive tint favors magenta over green. Double-click to reset.")
        slider.doubleClicked.connect(lambda idx=index: self._reset_balance_draft(idx))
        self.balance_labels.append(label)
        self.balance_sliders.append(slider)
        form.addRow(label)
        form.addRow(slider)
    self.balance_sliders[0].valueChanged.connect(self._balance_draft_changed)
    self.balance_sliders[1].valueChanged.connect(self._balance_draft_changed)
    self.advanced_wb = QCheckBox("Advanced RGB gains")
    form.addRow(self.advanced_wb)
    self.gains = []
    for label, gain_acc in (
        ("Red R", "White balance Red gain"),
        ("Green G", "White balance Green gain"),
        ("Blue B", "White balance Blue gain"),
    ):
        spin = DraftGainSpinBox()
        spin.setAccessibleName(gain_acc)
        spin.setRange(0.25, 4.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.025)
        spin.setValue(1.0)
        spin.setEnabled(False)
        form.addRow(label, spin)
        self.gains.append(spin)
    self.advanced_wb.toggled.connect(self._wb_form_enabled)
    for spin in self.gains:
        spin.valueChanged.connect(self._gain_draft_changed)
    color.addLayout(form)
    self.wb_hint = QLabel()
    self._set_wb_status("choose")
    self.wb_hint.setWordWrap(True)
    self.wb_hint.setFixedHeight(self.wb_hint.fontMetrics().lineSpacing() * 3)
    self.wb_hint.setAlignment(Qt.AlignmentFlag.AlignTop)
    color.addWidget(self.wb_hint)
    self.apply_wb = QPushButton("Apply white balance")
    self.apply_wb.setProperty("compact", True)
    self.apply_wb.setToolTip("A new white balance requires RAW processing. Input changes apply only on click.")
    self.apply_wb.clicked.connect(self.change_wb)
    color.addWidget(self.apply_wb)
    self.pick_wb = QPushButton("Pick neutral white balance")
    self.pick_wb.setProperty("compact", True)
    self.pick_wb.setCheckable(True)
    self.pick_wb.setToolTip("Click an evenly lit matte gray or white patch. Samples original Bayer sensor values, then applies one WB edit. Avoid colored, dark or clipped patches. Esc cancels.")
    self.pick_wb.toggled.connect(self._pick_wb_toggled)
    self.preview.neutralPicked.connect(self._sample_wb)
    self.preview.pickerCancelled.connect(lambda: self.pick_wb.setChecked(False))
    color.addWidget(self.pick_wb)
    self.adjustment_sliders = {}
    self.adjustment_labels = {}
    for name, label, low, high, initial in (("highlights", "Highlights", -100, 100, 0),
                                           ("shadows", "Shadows", -100, 100, 0),
                                           ("whites", "Whites", -100, 100, 0),
                                           ("blacks", "Blacks", -100, 100, 0),
                                           ("contrast", "Contrast", -100, 100, 0),
                                           ("vibrance", "Vibrance", -100, 100, 0),
                                           ("saturation", "Saturation", 0, 200, 100)):
        slider = EditSlider(Qt.Orientation.Horizontal)
        slider.setAccessibleName(label)
        slider.setRange(low, high)
        slider.setValue(initial)
        text = ParameterLabel(f"{label}  {initial / 100:.2f}", slider=slider, parameter=name, default_tick=initial)
        if name in ("highlights", "shadows"):
            slider.setToolTip("Global luminance-weighted adjustment: positive lifts, negative darkens, zero is neutral. Applied before SDR clipping. Cannot recover information already clipped by the RAW decoder. Double-click to reset.")
        elif name in ("whites", "blacks"):
            slider.setToolTip("Shared RGB endpoint shaping: positive lifts, negative darkens. Whites affects upper tones; Blacks lower tones. Zero is neutral. Cannot recover clipped RAW data. Double-click to reset.")
        elif name == "contrast":
            slider.setToolTip("Midtone S-curve contrast around middle gray (-1.00 to +1.00). Zero is neutral. Double-click to reset.")
        elif name == "vibrance":
            slider.setToolTip("Affects muted colors more than already saturated colors. Zero is neutral. No skin detection or masks. Double-click to reset.")
        elif name == "saturation":
            slider.setToolTip("Global color saturation multiplier (0.00 = grayscale, 1.00 = neutral, 2.00 = vivid). Double-click to reset.")
        slider.sliderPressed.connect(lambda name=name: self._begin_parameter_gesture(name))
        slider.sliderReleased.connect(self._finish_gesture)
        slider.valueChanged.connect(lambda value, name=name: self.change_parameter(name, value / 100))
        slider.doubleClicked.connect(lambda name=name, default=initial / 100.0: self._reset_slider_parameter(name, default))
        self.adjustment_sliders[name] = slider
        self.adjustment_labels[name] = text
        group = color if name in ("vibrance", "saturation") else light
        group.addWidget(text)
        group.addWidget(slider)
    for name in ("contrast", "highlights", "shadows", "whites", "blacks"):
        light.addWidget(self.adjustment_labels[name])
        light.addWidget(self.adjustment_sliders[name])
    self.color_mixer = ColorMixerEditor()
    self.color_mixer.color.setAccessibleName("Color Mixer color band")
    self.color_mixer.gestureStarted.connect(lambda: self._begin_parameter_gesture("color_mixer"))
    self.color_mixer.gestureEnded.connect(self._finish_gesture)
    self.color_mixer.valuesChanged.connect(lambda values: self.change_parameter("color_mixer", values))
    self.color_mixer.resetRequested.connect(lambda values: self.change_parameter("color_mixer", values, sync=True))
    color.addWidget(self.color_mixer)
    self.color_grading = ColorGradingEditor()
    self.color_grading.gestureStarted.connect(lambda: self._begin_parameter_gesture("color_grading"))
    self.color_grading.gestureEnded.connect(self._finish_gesture)
    self.color_grading.valuesChanged.connect(lambda values: self.change_parameter("color_grading", values))
    self.color_grading.resetRequested.connect(lambda values: self.change_parameter("color_grading", values, sync=True))
    color.addWidget(self.color_grading)
    self.curve_label = QLabel("Shared RGB curve")
    self.curve_label.setToolTip(
        "Double-click or press Insert / + to add a point; drag or use Arrow keys to adjust (Shift for fine step); "
        "[ / ] cycles points; Delete removes an inner point."
    )
    curve.addWidget(self.curve_label)
    self.curve = CurveEditor()
    self.curve.setAccessibleName("Shared RGB tone curve")
    self.curve.gestureStarted.connect(lambda: self._begin_parameter_gesture("rgb_curve"))
    self.curve.pointsChanged.connect(lambda points: self.change_parameter("rgb_curve", points))
    self.curve.gestureEnded.connect(self._finish_gesture)
    curve.addWidget(self.curve)
    self.reset_curve_button = QPushButton("Reset curve")
    self.reset_curve_button.setProperty("compact", True)
    self.reset_curve_button.setAccessibleName("Reset RGB curve")
    self.reset_curve_button.setToolTip("Restore the shared RGB curve to a neutral straight line (1 Undo step).")
    self.reset_curve_button.clicked.connect(lambda: self.change_parameter("rgb_curve", IDENTITY_CURVE, sync=True))
    curve.addWidget(self.reset_curve_button)
    self.version_label = QLabel("State — / Preview —")
    self.preview_details = QDialog(self)
    self.preview_details.setWindowTitle("Preview details")
    self.preview_details.setAccessibleName("Preview details")
    pd_avail = self.screen().availableGeometry() if self.screen() is not None else None
    if pd_avail is not None:
        self.preview_details.resize(
            min(460, max(320, pd_avail.width() - 40)),
            min(240, max(180, pd_avail.height() - 60)),
        )
    diagnostic_layout = QVBoxLayout(self.preview_details)
    diagnostic_layout.addWidget(self.version_label)
    self.render_details = QLabel("No preview rendered yet.")
    self.render_details.setWordWrap(True)
    diagnostic_layout.addWidget(self.render_details)
    close_details = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    self.preview_details_close = close_details.button(QDialogButtonBox.StandardButton.Close)
    if self.preview_details_close is not None:
        self.preview_details_close.setAccessibleName("Close preview details")
    close_details.rejected.connect(self.preview_details.hide)
    diagnostic_layout.addWidget(close_details)
    side.addStretch()
    divider = QFrame()
    divider.setFrameShape(QFrame.Shape.HLine)
    divider.setStyleSheet("color:#3a3a3a;")
    side.addWidget(divider)
    self.reset_button.setToolTip("Reset all image parameters in one undo step")
    self.shortcuts_dialog = ShortcutsHelpDialog(self)
    help_button = self.help_button = QPushButton("Editing help")
    help_button.setProperty("compact", True)
    help_button.setToolTip("Keyboard shortcuts and editing notes (F1)")
    help_button.clicked.connect(self._show_shortcuts_help)
    side_footer = QHBoxLayout()
    side_footer.setSpacing(6)
    side_footer.addWidget(self.reset_button, 1)
    side_footer.addWidget(help_button, 1)
    side.addLayout(side_footer)
    self.edit_scroll = QScrollArea()
    self.edit_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    self.edit_scroll.setWidgetResizable(True)
    self.edit_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    self.edit_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    self.edit_scroll.setWidget(panel)
    self.tabs = QTabWidget()
    self.tabs.setAccessibleName("Edit and History tabs")
    self.tabs.tabBar().setAccessibleName("Workspace tabs")
    self.tabs.setMinimumWidth(320)
    self.tabs.addTab(self.edit_scroll, "Edit")
    history_panel = QWidget()
    history_layout = QVBoxLayout(history_panel)
    history_layout.setContentsMargins(6, 6, 6, 6)
    history_layout.setSpacing(6)
    self.snapshots_panel = SnapshotsPanel()
    self.snapshots_panel.saveRequested.connect(self.save_named_snapshot)
    self.snapshots_panel.restoreRequested.connect(self.restore_named_snapshot)
    self.snapshots_panel.deleteRequested.connect(self.delete_named_snapshot)
    self.snapshots_panel.compareToggled.connect(self.change_compare_snapshot)
    history_layout.addWidget(self.snapshots_panel)
    history_divider = QFrame()
    history_divider.setFrameShape(QFrame.Shape.HLine)
    history_divider.setStyleSheet("color:#383838;")
    history_layout.addWidget(history_divider)
    history_note = self.history_note = QLabel("Committed actions · Complete audit is saved in the project")
    history_note.setWordWrap(True)
    history_note.setProperty("secondary", True)
    history_layout.addWidget(history_note)
    self.history_list = QListWidget()
    self.history_list.setAccessibleName("Edit history")
    history_layout.addWidget(self.history_list, 1)
    self.history_summary = QLabel("No edits")
    self.history_summary.setProperty("secondary", True)
    history_layout.addWidget(self.history_summary)
    self.tabs.addTab(history_panel, "History")
    splitter.addWidget(self.tabs)
    splitter.setStretchFactor(0, 1)
    splitter.setStretchFactor(1, 0)
    splitter.setSizes([900, 344])
    self.workspace_splitter.addWidget(splitter)
    self.coach_panel = self._build_coach_panel()
    self.workspace_splitter.addWidget(self.coach_panel)
    self.workspace_splitter.handle(1).setToolTip("Drag to resize the Coach side dock.")
    self.workspace_splitter.setStretchFactor(0, 1)
    self.workspace_splitter.setStretchFactor(1, 0)
    self.workspace_splitter.setSizes([920, self._expanded_coach_width])
    layout.addWidget(self.workspace_splitter, 1)
    footer = QHBoxLayout()
    self.status = QLabel("Ready · Originals are read-only. Outputs require a new filename.")
    self.status.setObjectName("statusLabel")
    self.status.setWordWrap(True)
    self.status.setMinimumHeight(self.status.fontMetrics().lineSpacing())
    footer.addWidget(self.status, 1)
    footer.addWidget(self.connection_label)
    layout.addLayout(footer)
    self.output_status = QLabel()
    self.output_status.setTextFormat(Qt.TextFormat.PlainText)
    self.output_status.setWordWrap(True)
    self.output_status.hide()
    layout.addWidget(self.output_status)
    self.pages = QStackedWidget()
    self.pages.setObjectName("appBody")
    self.home = HomePage()
    self.home.open_raw.clicked.connect(self.choose_raw)
    self.home.project.clicked.connect(self.choose_project)
    self.home.batch.clicked.connect(self.open_batch_retouch)
    self.home.coach.clicked.connect(self._show_coach_selection)
    self.home.shortcuts.clicked.connect(self._show_shortcuts_help)
    self.home.language.clicked.connect(self.toggle_language)
    self.home.recentRequested.connect(self._open_recent)
    self.home.clear.clicked.connect(self._clear_recent)
    self.home.resumeRequested.connect(self._show_editor)
    self.pages.addWidget(self.home)
    self.pages.addWidget(body)
    self.setCentralWidget(self.pages)
    self.home.open_raw.setFocus()
    self._balance_labels()
    self._wb_form_enabled()
    _configure_tab_order(self)


def _configure_tab_order(self) -> None:
    """Enforce visual left-to-right, top-to-bottom keyboard tab order across MainWindow."""
    chain: list[QWidget] = [
        self.home_button,
        self.open_button,
        self.save_project_button,
        self.batch_button,
        self.undo_button,
        self.redo_button,
        self.photo_info_button,
        self.lang_button,
        self.coach_collapse,
        self.export_button,
        self.more_button,
        self.fit_button,
        self.actual_size_button,
        self.zoom_preset_button,
        self.compare,
        self.compare_ref_button,
        self.edited_button,
        self.split_compare_button,
        self.hold_before_button,
        self.composition_button,
        self.clipping,
        self.retry_detail_button,
        self.preview,
        self.focus_button,
        self.tabs,
        self.tabs.tabBar(),
        self.histogram.channel_clip_button,
        self.base_rendering,
        self.presets_section.toggle,
        self.presets_panel.name_input,
        self.presets_panel.save_button,
        self.presets_panel.list_widget,
        self.presets_panel.include_wb_checkbox,
        self.presets_panel.include_local_checkbox,
        self.presets_panel.apply_button,
        self.presets_panel.rename_button,
        self.presets_panel.delete_button,
        self.presets_panel.import_button,
        self.presets_panel.export_button,
        self.light_section.toggle,
        self.exposure_slider,
        self.adjustment_sliders["contrast"],
        self.adjustment_sliders["highlights"],
        self.adjustment_sliders["shadows"],
        self.adjustment_sliders["whites"],
        self.adjustment_sliders["blacks"],
        self.crop_section.toggle,
        self.crop_open_button,
        self.crop_reset_button,
        self.lens_section.toggle,
        self.lens_editor.sliders["distortion"],
        self.lens_editor.sliders["vignetting_ev"],
        self.lens_editor.sliders["ca_red"],
        self.lens_editor.sliders["ca_blue"],
        self.lens_editor.reset,
        self.detail_section.toggle,
        self.detail_editor.sliders["sharpening"],
        self.detail_editor.sliders["masking"],
        self.detail_editor.sliders["luminance_nr"],
        self.detail_editor.sliders["chroma_nr"],
        self.detail_editor.preset,
        self.detail_editor.reset,
        self.local_section.toggle,
        self.local_gradients.list,
        self.local_gradients.new_shape,
        self.local_gradients.add,
        self.local_gradients.done,
        self.local_gradients.brush_paint,
        self.local_gradients.brush_erase,
        self.local_gradients.brush_size,
        self.local_gradients.brush_feather,
        self.local_gradients.name,
        self.local_gradients.enabled,
        self.local_gradients.inverted,
        self.local_gradients.sliders["exposure_ev"],
        self.local_gradients.sliders["highlights"],
        self.local_gradients.sliders["shadows"],
        self.local_gradients.sliders["warmth"],
        self.local_gradients.feather,
        self.local_gradients.angle,
        self.local_gradients.edge_aware,
        self.local_gradients.luma_min,
        self.local_gradients.luma_max,
        self.local_gradients.luma_feather,
        self.local_gradients.redraw,
        self.local_gradients.delete,
        self.local_gradients.reset,
        self.local_gradients.edit_on_photo,
        self.local_gradients.show_mask,
        self.coach_light_menu_button,
        self.spots_section.toggle,
        self.spots_editor.list,
        self.spots_editor.edit_on_photo,
        self.spots_editor.enabled,
        self.spots_editor.mode_heal,
        self.spots_editor.mode_clone,
        self.spots_editor.sliders["radius"],
        self.spots_editor.sliders["feather"],
        self.spots_editor.sliders["opacity"],
        self.spots_editor.delete_button,
        self.spots_editor.reset_button,
        self.color_section.toggle,
        self.wb_mode,
        self.balance_sliders[0],
        self.balance_sliders[1],
        self.advanced_wb,
        *self.gains,
        self.apply_wb,
        self.pick_wb,
        self.adjustment_sliders["vibrance"],
        self.adjustment_sliders["saturation"],
        self.color_mixer.toggle,
        self.color_mixer.color,
        *self.color_mixer.sliders,
        self.color_mixer.reset_color,
        self.color_mixer.reset_all,
        self.color_grading.toggle,
        self.color_grading.zone_buttons["shadows"],
        self.color_grading.zone_buttons["midtones"],
        self.color_grading.zone_buttons["highlights"],
        self.color_grading.sliders["hue"],
        self.color_grading.sliders["saturation"],
        self.color_grading.sliders["luminance"],
        self.color_grading.sliders["blend"],
        self.color_grading.sliders["balance"],
        self.color_grading.reset_zone,
        self.color_grading.reset_all,
        self.curve_section.toggle,
        self.curve,
        self.reset_curve_button,
        self.reset_button,
        self.help_button,
        self.snapshots_panel.name_input,
        self.snapshots_panel.save_button,
        self.snapshots_panel.list_widget,
        self.snapshots_panel.compare_button,
        self.snapshots_panel.restore_button,
        self.snapshots_panel.delete_button,
        self.history_list,
        self.coach_menu_button,
        self.coach_dock_close_button,
        self.coach_selector,
        self.coach_response.apply_button,
        self.coach_response.trial_button,
        self.coach_response.select_actions_button,
        self.coach_response.diagnostics_button,
        self.coach_response.budget_settings_button,
        self.coach_response.more_button,
        self.coach_response.panel_select_all,
        self.coach_response.panel_select_none,
        self.coach_response.output,
        self.goal,
        self.question,
        self.analyze_button,
        self.coach_roi_button,
        self.coach_roi_clear_button,
        self.followup_button,
        self.coach_questions_button,
    ]
    for first, second in zip(chain, chain[1:]):
        QWidget.setTabOrder(first, second)

def build_coach(self) -> QWidget:
    coach_panel = QWidget()
    coach_panel.setObjectName("coachPanel")
    coach_panel.setMinimumWidth(280)
    coach_panel.setMaximumWidth(560)
    coach_layout = QVBoxLayout(coach_panel)
    coach_layout.setContentsMargins(10, 8, 10, 8)
    coach_layout.setSpacing(6)
    header = QHBoxLayout()
    header.setContentsMargins(0, 0, 0, 0)
    header.setSpacing(6)
    self.coach_title_label = QLabel("Coach")
    self.coach_title_label.setObjectName("coachTitle")
    header.addWidget(self.coach_title_label)
    header.addStretch(1)
    self.coach_menu_button = QToolButton()
    self.coach_menu_button.setText("More")
    self.coach_menu_button.setProperty("compact", True)
    self.coach_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    coach_menu = QMenu(self.coach_menu_button)
    self.edit_goal_action = coach_menu.addAction("Edit goal")
    self.edit_goal_action.setCheckable(True)
    self.edit_goal_action.toggled.connect(self._toggle_coach_goal)
    self.coach_usage_action = coach_menu.addAction("Usage and diagnostics", self._show_coach_details)
    self.coach_menu_button.setMenu(coach_menu)
    header.addWidget(self.coach_menu_button)
    self.coach_dock_close_button = QPushButton("Hide")
    self.coach_dock_close_button.setProperty("compact", True)
    self.coach_dock_close_button.setObjectName("hideCoach")
    self.coach_dock_close_button.setIcon(icon("close"))
    self.coach_dock_close_button.setIconSize(QSize(15, 15))
    self.coach_dock_close_button.setAccessibleName("Hide Coach side dock")
    self.coach_dock_close_button.setToolTip("Collapse the Coach side dock to maximize photo space.")
    self.coach_dock_close_button.clicked.connect(lambda: self.coach_collapse.setChecked(True))
    header.addWidget(self.coach_dock_close_button)
    coach_layout.addLayout(header)

    selector_row = QHBoxLayout()
    selector_row.setContentsMargins(0, 0, 0, 0)
    selector_row.setSpacing(6)
    self.coach_selector = QPushButton("Choose coach")
    self.coach_selector.setProperty("compact", True)
    self.coach_selector.setMaximumWidth(210)
    self.coach_selector.clicked.connect(self._show_coach_selection)
    selector_row.addWidget(self.coach_selector)
    self.coach_summary = ElidedLabel()
    self.coach_summary.setProperty("secondary", True)
    selector_row.addWidget(self.coach_summary, 1)
    coach_layout.addLayout(selector_row)

    self.coach_body = QWidget()
    body = QVBoxLayout(self.coach_body)
    body.setContentsMargins(0, 0, 0, 0)
    body.setSpacing(6)
    self.coach_response = CoachResponsePanel()
    self.coach_text = self.coach_response.output
    self.coach_text.feedbackAvailable.connect(self._coach_feedback_changed)
    self.coach_response.locateRequested.connect(self._locate_control)
    self.coach_response.applyRequested.connect(self._apply_coach_suggestion)
    self.coach_response.applyOverrideRequested.connect(lambda index: self._apply_coach_suggestion(index, allow_previewed_override=True))
    self.coach_response.applySubsetRequested.connect(self._apply_coach_subset_suggestion)
    self.coach_response.trialSubsetPreviewRequested.connect(self._request_trial_subset_preview)
    self.coach_response.trialSubsetPreviewCancelled.connect(lambda: self._cancel_trial_previews("trial_subset"))
    self.coach_response.trialBeforeSourceCancelled.connect(lambda: self._cancel_trial_previews("trial_before_ref"))
    self.coach_response.trialBeforeSourceRequested.connect(self._request_trial_before_reference)
    self.coach_response.refineRequested.connect(self._prepare_candidate_refine)
    self.coach_response.budgetSettingsRequested.connect(self._open_coach_budget_settings)
    self.coach_text.setPlainText("Open a photo to ask your coach.")
    body.addWidget(self.coach_response, 1)
    self.goal_panel = QWidget()
    goal_row = QVBoxLayout(self.goal_panel)
    goal_row.setContentsMargins(0, 0, 0, 0)
    goal_row.setSpacing(3)
    self.goal_form_label = QLabel("Editing goal")
    self.goal_form_label.setProperty("secondary", True)
    self.goal = QLineEdit()
    self.goal.setAccessibleName("Editing goal")
    self.goal.setMaxLength(2000)
    self.goal.setPlaceholderText("What would you like this photo to express?")
    self.goal.editingFinished.connect(self.change_goal)
    self.goal.textEdited.connect(self._cancel_auto_coach)
    goal_row.addWidget(self.goal_form_label)
    goal_row.addWidget(self.goal)
    self.goal_panel.hide()
    body.addWidget(self.goal_panel)
    composer_box = QFrame()
    composer_box.setObjectName("coachComposer")
    composer = QVBoxLayout(composer_box)
    composer.setContentsMargins(6, 5, 6, 6)
    composer.setSpacing(4)
    self.question = QuestionInput()
    self.question.setPlaceholderText(native_shortcut_text("Ask or leave blank for a review.\nCtrl+Enter to analyze"))
    self.question.submitRequested.connect(self._coach_primary_action)
    self.question.textChanged.connect(self._question_changed)
    composer.addWidget(self.question)
    self.analyze_button = QPushButton("Analyze photo")
    self.analyze_button.setObjectName("askCoach")
    self.analyze_button.clicked.connect(self._coach_primary_action)
    composer.addWidget(self.analyze_button)
    body.addWidget(composer_box)
    roi_row = QHBoxLayout()
    roi_row.setContentsMargins(0, 0, 0, 0)
    roi_row.setSpacing(4)
    self.coach_roi_button = QPushButton("Select region")
    self.coach_roi_button.setObjectName("coachRoiButton")
    label_icon(self.coach_roi_button, "crop")
    self.coach_roi_button.setProperty("compact", True)
    self.coach_roi_button.setCheckable(True)
    self.coach_roi_button.setEnabled(False)
    self.coach_roi_button.setAccessibleName("Select region for Coach")
    self.coach_roi_button.setToolTip(
        "Drag a region of interest on the photo canvas for Coach to diagnose locally. Non-destructive; Esc cancels."
    )
    self.coach_roi_button.toggled.connect(self._toggle_coach_roi_picker)
    roi_row.addWidget(self.coach_roi_button, 1)
    self.coach_roi_clear_button = QPushButton("Clear")
    self.coach_roi_clear_button.setObjectName("coachRoiClearButton")
    self.coach_roi_clear_button.setProperty("compact", True)
    self.coach_roi_clear_button.setAccessibleName("Clear Coach region")
    self.coach_roi_clear_button.setToolTip("Clear the selected Coach region on the photo canvas.")
    self.coach_roi_clear_button.clicked.connect(self.clear_coach_roi)
    self.coach_roi_clear_button.hide()
    roi_row.addWidget(self.coach_roi_clear_button)
    body.addLayout(roi_row)
    secondary_row = QHBoxLayout()
    secondary_row.setContentsMargins(0, 0, 0, 0)
    secondary_row.setSpacing(4)
    self.followup_button = QPushButton("Did it help?")
    self.followup_button.setProperty("compact", True)
    self.followup_button.setEnabled(False)
    self.followup_button.setToolTip(
        "Ask the coach whether your adjustments since its last advice helped. Requires prior advice and a subsequent edit or Undo."
    )
    self.followup_button.clicked.connect(self.ask_follow_up)
    secondary_row.addWidget(self.followup_button, 1)
    self.coach_questions_button = QToolButton()
    self.coach_questions_button.setText("Common questions")
    self.coach_questions_button.setProperty("compact", True)
    self.coach_questions_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    questions = QMenu(self.coach_questions_button)
    self.coach_question_actions = []
    for title, text, is_follow_up in (
        ("Next step", "What should I adjust next, and when should I stop?", False),
        ("Curve help", "How should I use the shared RGB curve on this photo? Suggest a reversible trial only if the evidence supports it.", False),
        ("Local lighting", "Assess the visible light and suggest a local adjustment only if its location and purpose are supported by the photo.", False),
        ("Follow-up: Did it help?", "Did my adjustment help relative to your previous advice and my editing goal? Separate objective preview changes from preference, and tell me if I should stop.", True),
    ):
        action = questions.addAction(title)
        action.setProperty("question_text", text)
        action.setProperty("is_follow_up", is_follow_up)
        action.triggered.connect(
            lambda checked=False, item=action: self._use_coach_question(
                item.property("question_text"), follow_up=bool(item.property("is_follow_up"))
            )
        )
        self.coach_question_actions.append(action)
    self.coach_questions_button.setMenu(questions)
    self.coach_text.promptRequested.connect(lambda index: self.coach_question_actions[index].trigger())
    secondary_row.addWidget(self.coach_questions_button, 1)
    body.addLayout(secondary_row)
    coach_layout.addWidget(self.coach_body, 1)

    self.coach_selection = QDialog(self)
    self.coach_selection.setWindowTitle("Choose coach")
    self.coach_selection.setAccessibleName("Choose coach")
    sel_avail = self.screen().availableGeometry() if self.screen() is not None else None
    self.coach_selection.resize(
        min(640, max(380, sel_avail.width() - 40)) if sel_avail is not None else 640,
        min(370, max(270, sel_avail.height() - 60)) if sel_avail is not None else 370,
    )
    selection = QVBoxLayout(self.coach_selection)
    selection.setContentsMargins(22, 18, 22, 16)
    selection.setSpacing(10)
    self.coach_selection_heading = QLabel("AI Coach settings")
    self.coach_selection_heading.setObjectName("dialogTitle")
    selection.addWidget(self.coach_selection_heading)
    selection_form = QFormLayout()
    selection_form.setVerticalSpacing(8)
    selection_form.setHorizontalSpacing(18)
    self.coach_mode_label = QLabel("Development mode")
    self.coach_mode = QComboBox()
    self.coach_mode.setAccessibleName("Coach mode")
    self.coach_mode.addItems(["Local demo (mock)", "AI coach"])
    self.coach_mode.currentIndexChanged.connect(self.change_coach_mode)
    selection_form.addRow(self.coach_mode_label, self.coach_mode)
    selection_form.setRowVisible(self.coach_mode, self.dev_mode)
    self.coach_provider_label = QLabel("Connection")
    self.coach_provider_picker = QComboBox()
    self.coach_provider_picker.setMinimumContentsLength(18)
    self.coach_provider_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    self.coach_provider_picker.setAccessibleName("Coach connection")
    self.coach_provider_picker.activated.connect(self._choose_coach_provider)
    selection_form.addRow(self.coach_provider_label, self.coach_provider_picker)
    self.coach_model_label = QLabel("Model")
    self.coach_model_picker = QComboBox()
    self.coach_model_picker.setMinimumContentsLength(18)
    self.coach_model_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    self.coach_model_picker.setEditable(False)
    self.coach_model_picker.setAccessibleName("AI model")
    self.coach_model_picker.setMaxVisibleItems(14)
    self.coach_model_picker.activated.connect(self._choose_coach_model)
    selection_form.addRow(self.coach_model_label, self.coach_model_picker)
    selection.addLayout(selection_form)
    model_buttons = QHBoxLayout()
    model_buttons.setSpacing(8)
    self.coach_favorite = QToolButton()
    self.coach_favorite.setText("Favorite")
    self.coach_favorite.setAccessibleName("Favorite selected model")
    self.coach_favorite.setCheckable(True)
    self.coach_favorite.clicked.connect(self._toggle_coach_favorite)
    model_buttons.addWidget(self.coach_favorite)
    self.coach_connection_button = QPushButton("Cloud connections")
    label_icon(self.coach_connection_button, "globe")
    self.coach_connection_button.setAccessibleName("Cloud connections")
    self.coach_connection_button.clicked.connect(self._configure_cloud_coach)
    model_buttons.addWidget(self.coach_connection_button)
    self.local_ai_button = QPushButton("Local models")
    label_icon(self.local_ai_button, "settings")
    self.local_ai_button.setAccessibleName("Local models")
    self.local_ai_button.clicked.connect(self.open_local_models)
    model_buttons.addWidget(self.local_ai_button)
    selection.addLayout(model_buttons)
    self.coach_connection = QLabel()
    self.coach_connection.setObjectName("connectionNote")
    self.coach_connection.setTextFormat(Qt.TextFormat.PlainText)
    self.coach_connection.setWordWrap(True)
    selection.addWidget(self.coach_connection)
    self.coach_catalog_status = QLabel()
    self.coach_catalog_status.setWordWrap(True)
    self.coach_catalog_status.setProperty("secondary", True)
    selection.addWidget(self.coach_catalog_status)
    selection.addStretch(1)
    selection_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    self.coach_selection_close = selection_buttons.button(QDialogButtonBox.StandardButton.Close)
    if self.coach_selection_close is not None:
        self.coach_selection_close.setAccessibleName("Close coach selection")
    selection_buttons.rejected.connect(self.coach_selection.hide)
    selection.addWidget(selection_buttons)
    _set_tab_chain(
        (
            self.coach_mode,
            self.coach_provider_picker,
            self.coach_model_picker,
            self.coach_favorite,
            self.coach_connection_button,
            self.local_ai_button,
            self.coach_selection_close,
        )
    )

    self.coach_light_menu_button = QToolButton()
    self.coach_light_menu_button.setText("Lighting presets")
    self.coach_light_menu_button.setProperty("compact", True)
    self.coach_light_menu_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    self.coach_light_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    self.coach_light_menu_button.setToolTip("Apply a manual lighting preset in one undoable edit")
    light_menu = QMenu(self.coach_light_menu_button)
    from .coach_actions import LIGHTING_RECIPE_META
    self.coach_light_apply_actions = []
    for recipe_id, title, description in LIGHTING_RECIPE_META:
        action = light_menu.addAction(title)
        action.setProperty("recipe_id", recipe_id)
        action.setToolTip(description)
        action.triggered.connect(lambda checked=False, rid=recipe_id: self._apply_lighting_recipe(rid))
        self.coach_light_apply_actions.append(action)
    self.coach_light_menu_button.setMenu(light_menu)
    self.local_section.content.addWidget(self.coach_light_menu_button)

    self.auto_mock = QCheckBox("Auto coach after edits · local mock")
    self.auto_mock.toggled.connect(self._auto_mode_changed)
    self.auto_status = QLabel()
    self.auto_status.setWordWrap(True)
    self.coach_hint = QLabel()
    self.coach_hint.setWordWrap(True)
    self.coach_usage = QLabel()
    self.coach_usage.setWordWrap(True)
    self.pause_coach = QPushButton("Pause coach")
    self.pause_coach.setAccessibleName("Pause coach")
    self.pause_coach.setCheckable(True)
    self.pause_coach.toggled.connect(self.set_coach_paused)
    self.coach_details = QDialog(self)
    self.coach_details.setWindowTitle("Coach usage and troubleshooting")
    self.coach_details.setAccessibleName("Coach usage and troubleshooting")
    det_avail = self.screen().availableGeometry() if self.screen() is not None else None
    self.coach_details.resize(
        min(540, max(380, det_avail.width() - 40)) if det_avail is not None else 540,
        min(430, max(280, det_avail.height() - 60)) if det_avail is not None else 430,
    )
    usage_layout = QVBoxLayout(self.coach_details)
    usage_scroll = self.coach_details_scroll = QScrollArea()
    usage_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    usage_scroll.setWidgetResizable(True)
    usage_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    usage_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    details_content = QWidget()
    details_layout = QVBoxLayout(details_content)
    details_layout.addWidget(self.coach_usage)
    details_layout.addWidget(self.coach_hint)
    details_layout.addWidget(self.pause_coach)
    self.pause_coach.setVisible(self.dev_mode)
    details_layout.addWidget(self.auto_status)
    self.auto_mock.setAccessibleName("Auto coach after edits")
    details_layout.addWidget(self.auto_mock)
    self.coach_count = QLabel()
    self.coach_count.setWordWrap(True)
    details_layout.addWidget(self.coach_count)
    self.restore_review_button = QPushButton("Restore send confirmation")
    self.restore_review_button.setAccessibleName("Restore send confirmation")
    self.restore_review_button.clicked.connect(self.restore_send_confirmation)
    details_layout.addWidget(self.restore_review_button)
    self.style_memory_enabled = QCheckBox("Remember applied style preferences locally")
    self.style_memory_enabled.setAccessibleName("Remember applied style preferences locally")
    self.style_memory_enabled.setChecked(False)
    details_layout.addWidget(self.style_memory_enabled)
    self.clear_style_memory_button = QPushButton("Clear style memory")
    self.clear_style_memory_button.setAccessibleName("Clear style memory")
    details_layout.addWidget(self.clear_style_memory_button)
    self.open_run_diagnostics_button = QPushButton("View recent run diagnostics…")
    self.open_run_diagnostics_button.setAccessibleName("View recent run diagnostics")
    self.open_run_diagnostics_button.setToolTip(
        "Open sanitized per-turn Agent v2, Ollama, and context compaction diagnostics in the Coach reader."
    )
    self.open_run_diagnostics_button.clicked.connect(self.coach_response.open_diagnostics)
    details_layout.addWidget(self.open_run_diagnostics_button)
    self.text_probe_button = QPushButton("Test Gemini text only…")
    self.text_probe_button.setAccessibleName("Test Gemini text only")
    self.text_probe_button.setToolTip("Review one fixed text-generation test. Uses the shared API budget; no photo is needed.")
    self.text_probe_button.setEnabled(False)
    self.text_probe_button.clicked.connect(self.test_text_only)
    details_layout.addWidget(self.text_probe_button)
    self.mock_limit_row = QWidget()
    limit_row = QFormLayout(self.mock_limit_row)
    limit_row.setContentsMargins(0, 0, 0, 0)
    self.coach_limit_label = QLabel("Local mock analysis limit")
    self.coach_limit = QSpinBox()
    self.coach_limit.setAccessibleName("Local mock analysis limit")
    self.coach_limit.setRange(1, 10000)
    self.coach_limit.setValue(100)
    self.coach_limit.valueChanged.connect(lambda value: setattr(self.coach, "limit", value))
    limit_row.addRow(self.coach_limit_label, self.coach_limit)
    details_layout.addWidget(self.mock_limit_row)
    timing = QFormLayout()
    self.auto_idle_label = QLabel("Mock idle delay · seconds")
    self.auto_idle = QDoubleSpinBox()
    self.auto_idle.setAccessibleName("Mock idle delay in seconds")
    self.auto_idle.setRange(.5, 10)
    self.auto_idle.setSingleStep(.1)
    self.auto_idle.setValue(self.auto_schedule.idle_seconds)
    self.auto_interval_label = QLabel("Mock minimum interval · seconds")
    self.auto_interval = QDoubleSpinBox()
    self.auto_interval.setAccessibleName("Mock minimum interval in seconds")
    self.auto_interval.setRange(5, 120)
    self.auto_interval.setValue(self.auto_schedule.interval_seconds)
    self.auto_idle.valueChanged.connect(self._auto_timing_changed)
    self.auto_interval.valueChanged.connect(self._auto_timing_changed)
    timing.addRow(self.auto_idle_label, self.auto_idle)
    timing.addRow(self.auto_interval_label, self.auto_interval)
    details_layout.addLayout(timing)
    info = QLabel("Automatic coaching is local mock only and opt-in for this window. Cloud analysis remains manual. Confirm each cloud send unless you explicitly skip confirmation for this session. No RAW or source EXIF is attached. API keys stay out of projects."
                  if self.dev_mode else
                  "Analysis is always manual: nothing is sent when you restart, change model or switch photos. Confirm each send unless you explicitly skip confirmation for this session. No RAW or source EXIF is attached. API keys stay out of projects.")
    if not self.dev_mode:
        # The local mock coach is a developer tool (--dev / PHOTOCOACH_DEV=1) only.
        timing.setRowVisible(self.auto_idle, False)
        timing.setRowVisible(self.auto_interval, False)
        for hidden in (self.auto_mock,
                       self.auto_status, self.mock_limit_row):
            hidden.hide()
    info.setWordWrap(True)
    self.coach_details_info = info
    details_layout.addWidget(info)
    details_layout.addStretch()
    usage_scroll.setWidget(details_content)
    details_content.setAutoFillBackground(False)
    usage_layout.addWidget(usage_scroll, 1)
    close_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    close_buttons.rejected.connect(self.coach_details.hide)
    self.coach_details_close = close_buttons.button(QDialogButtonBox.StandardButton.Close)
    if self.coach_details_close is not None:
        self.coach_details_close.setAccessibleName("Close coach diagnostics")
    usage_layout.addWidget(close_buttons)
    _set_tab_chain(
        (
            self.pause_coach,
            self.auto_mock,
            self.restore_review_button,
            self.style_memory_enabled,
            self.clear_style_memory_button,
            self.open_run_diagnostics_button,
            self.text_probe_button,
            self.coach_limit,
            self.auto_idle,
            self.auto_interval,
            self.coach_details_close,
        )
    )
    self.coach_text.contentChanged.connect(self._sync_coach_presentation)
    return coach_panel

