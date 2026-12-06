"""Bilingual Batch Auto-Retouch & Auto-Save workspace dialog."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .agent_runtime import MAX_HARD_TURN_LIMIT, auto_turn_limit_for_protocol
from .api_coach import ApiCoach, ApiConfig, ApiError
from .batch_retouch import (
    BatchConfig,
    BatchItemInput,
    BatchItemResult,
    BatchRetouchRunner,
    BatchRunSummary,
    default_batch_output_dir,
    discover_batch_inputs,
)
from .i18n import get_language, tr
from .imaging import ExportOptions
from .presets import EditPreset, builtin_presets, preset_display_name


class _BatchWorkerSignals(QObject):
    itemStarted = Signal(int)
    turnProgress = Signal(int, int, int, str)
    itemFinished = Signal(int, object)
    batchFinished = Signal(object)
    batchError = Signal(str)


class _BatchWorker(QRunnable):
    def __init__(self, runner: BatchRetouchRunner) -> None:
        super().__init__()
        self.runner = runner
        self.signals = _BatchWorkerSignals()

    def run(self) -> None:
        try:
            summary = self.runner.run(
                on_item_start=lambda idx, _item: self.signals.itemStarted.emit(idx),
                on_item_done=lambda idx, res: self.signals.itemFinished.emit(idx, res),
                on_turn_progress=lambda idx, turn, max_t, lbl: self.signals.turnProgress.emit(idx, turn, max_t, lbl),
            )
            self.signals.batchFinished.emit(summary)
        except Exception as exc:
            self.signals.batchError.emit(str(exc))


_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "pending": ("Pending", "待处理"),
    "running": ("Running…", "处理中…"),
    "retouched": ("Retouched ✓", "已精修保存 ✓"),
    "unchanged_verified": ("Balanced (unchanged) ✓", "已核验无需改动 ✓"),
    "skipped": ("Skipped (exists)", "已跳过（已存在）"),
    "needs_review": ("Needs review ⚠", "待复核（未导出）⚠"),
    "failed": ("Failed ✗", "失败 ✗"),
    "cancelled": ("Cancelled", "已取消"),
    "budget_stopped": ("Budget cap reached", "触达预算上限"),
}


class BatchRetouchDialog(QDialog):
    """Dedicated dialog for folder/multi-file automated AI retouching + dual atomic saving."""

    openReviewRequested = Signal(object)  # emits Path (.photocoach or source RAW)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        adapter_factory: Callable[[], tuple[ApiCoach, ApiConfig]] | None = None,
        connection_summary_provider: Callable[[], tuple[bool, bool, str, str]] | None = None,
        user_presets: tuple[EditPreset, ...] = (),
        playbook=None,
        style_memory_snippet: str = "",
        style_profile: dict[str, Any] | None = None,
        initial_export_options: ExportOptions = ExportOptions(),
        initial_export_format: str = "jpeg",
        agent_preferences: dict[str, object] | None = None,
        lang: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("batchRetouchDialog")
        self.setModal(False)
        self._lang = "zh" if str(lang or get_language()).lower().startswith("zh") else "en"
        self._adapter_factory = adapter_factory
        self._connection_summary_provider = connection_summary_provider
        self._user_presets = tuple(user_presets)
        self._playbook = playbook
        self._style_memory_snippet = style_memory_snippet
        self._style_profile = style_profile
        self._agent_preferences = dict(agent_preferences or {})

        self._items: list[BatchItemInput] = []
        self._results: dict[int, BatchItemResult] = {}
        self._active_row_indices: list[int] = []
        self._runner: BatchRetouchRunner | None = None
        self._worker: _BatchWorker | None = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._source_folder: Path | None = None
        self._output_dir_user_edited = False
        self._running = False
        self._last_output_dir: Path | None = None
        self._is_cloud = False
        self._connection_ready = False
        self._active_protocol = "ollama"
        self._connection_desc = ""

        screen = self.screen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None:
            self.resize(min(940, max(640, avail.width() - 80)), min(760, max(500, avail.height() - 80)))
        else:
            self.resize(900, 720)
        self.setMinimumSize(620, 480)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        # Connection status banner
        self.connection_banner = QLabel()
        self.connection_banner.setObjectName("batchConnectionBanner")
        self.connection_banner.setWordWrap(True)
        self.connection_banner.setStyleSheet(
            "background:#222222;border:1px solid #3c3c3c;border-radius:4px;padding:6px 10px;color:#c9d8eb;"
        )
        outer.addWidget(self.connection_banner)

        # Input selection bar
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.add_folder_button = QPushButton()
        self.add_folder_button.clicked.connect(self.choose_folder)
        self.add_files_button = QPushButton()
        self.add_files_button.clicked.connect(self.choose_files)
        self.clear_list_button = QPushButton()
        self.clear_list_button.clicked.connect(self.clear_items)
        self.recursive_checkbox = QCheckBox()
        self.include_projects_checkbox = QCheckBox()
        self.include_projects_checkbox.setChecked(True)
        input_row.addWidget(self.add_folder_button)
        input_row.addWidget(self.add_files_button)
        input_row.addWidget(self.clear_list_button)
        input_row.addSpacing(8)
        input_row.addWidget(self.recursive_checkbox)
        input_row.addWidget(self.include_projects_checkbox)
        input_row.addStretch(1)
        outer.addLayout(input_row)

        # Queue table
        self.queue_table = QTableWidget(0, 5)
        self.queue_table.setObjectName("batchQueueTable")
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.verticalHeader().setVisible(False)
        hdr = self.queue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.queue_table.cellDoubleClicked.connect(self._on_row_double_clicked)
        self.queue_table.itemChanged.connect(lambda *_: self._sync_controls())
        self.queue_table.setMinimumHeight(130)

        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(self.queue_table)

        # Scrollable settings area (keeps dialog compact on High-DPI screens)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings_body = QWidget()
        settings_layout = QVBoxLayout(settings_body)
        settings_layout.setContentsMargins(0, 0, 6, 0)
        settings_layout.setSpacing(8)

        # Retouch strategy group
        self.strategy_group = QGroupBox()
        strat_form = QFormLayout(self.strategy_group)
        strat_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.goal_edit = QLineEdit()
        self.goal_edit.setMaxLength(2000)
        self.preset_combo = QComboBox()
        self._populate_presets()

        turn_row = QHBoxLayout()
        self.turn_policy_combo = QComboBox()
        self.turn_policy_combo.addItem("Auto", "auto")
        self.turn_policy_combo.addItem("Custom", "custom")
        self.advanced_turn_toggle = QPushButton()
        self.advanced_turn_toggle.setCheckable(True)
        self.advanced_turn_toggle.setAutoDefault(False)
        self.restore_auto_button = QPushButton()
        self.restore_auto_button.setAutoDefault(False)
        self.restore_auto_button.clicked.connect(self._restore_auto_turns)
        turn_row.addWidget(self.turn_policy_combo, 1)
        turn_row.addWidget(self.advanced_turn_toggle)
        turn_row.addWidget(self.restore_auto_button)

        self.advanced_turn_box = QWidget()
        adv_row = QHBoxLayout(self.advanced_turn_box)
        adv_row.setContentsMargins(0, 0, 0, 0)
        adv_row.setSpacing(8)
        self.max_turns_label = QLabel()
        self.max_turns_spin = QSpinBox()
        self.max_turns_spin.setRange(1, MAX_HARD_TURN_LIMIT)
        self.max_turns_spin.setValue(int(self._agent_preferences.get("custom_max_turns") or 8))
        self.max_trials_label = QLabel()
        self.max_trials_spin = QSpinBox()
        self.max_trials_spin.setRange(0, 10)
        self.max_trials_spin.setValue(int(self._agent_preferences.get("custom_max_trials") or 5))
        self.timeout_label = QLabel()
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(30, 3600)
        self.timeout_spin.setValue(300)
        self.timeout_spin.setSuffix(" s")
        adv_row.addWidget(self.max_turns_label)
        adv_row.addWidget(self.max_turns_spin)
        adv_row.addWidget(self.max_trials_label)
        adv_row.addWidget(self.max_trials_spin)
        adv_row.addWidget(self.timeout_label)
        adv_row.addWidget(self.timeout_spin)
        adv_row.addStretch(1)
        self.advanced_turn_box.hide()

        self.goal_row_label = QLabel()
        self.preset_row_label = QLabel()
        self.turn_row_label = QLabel()
        strat_form.addRow(self.goal_row_label, self.goal_edit)
        strat_form.addRow(self.preset_row_label, self.preset_combo)
        strat_form.addRow(self.turn_row_label, turn_row)
        strat_form.addRow("", self.advanced_turn_box)

        # Cloud batch hard budget row (shown only for Cloud connections)
        self.cloud_budget_widget = QWidget()
        cb_row = QHBoxLayout(self.cloud_budget_widget)
        cb_row.setContentsMargins(0, 0, 0, 0)
        cb_row.setSpacing(8)
        self.cloud_calls_label = QLabel()
        self.cloud_calls_spin = QSpinBox()
        self.cloud_calls_spin.setRange(1, 5000)
        self.cloud_calls_spin.setValue(30)
        self.cloud_usd_label = QLabel()
        self.cloud_usd_edit = QLineEdit()
        self.cloud_usd_edit.setFixedWidth(90)
        self.cloud_usd_edit.setPlaceholderText("e.g. 2.00")
        cb_row.addWidget(self.cloud_calls_label)
        cb_row.addWidget(self.cloud_calls_spin)
        cb_row.addWidget(self.cloud_usd_label)
        cb_row.addWidget(self.cloud_usd_edit)
        cb_row.addStretch(1)
        self.cloud_budget_row_label = QLabel()
        strat_form.addRow(self.cloud_budget_row_label, self.cloud_budget_widget)
        settings_layout.addWidget(self.strategy_group)

        # Output & saving group
        self.output_group = QGroupBox()
        out_form = QFormLayout(self.output_group)
        out_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        out_dir_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.textEdited.connect(self._mark_output_dir_edited)
        self.output_browse_button = QPushButton()
        self.output_browse_button.clicked.connect(self.choose_output_dir)
        out_dir_row.addWidget(self.output_dir_edit, 1)
        out_dir_row.addWidget(self.output_browse_button)

        artifacts_row = QHBoxLayout()
        self.save_export_checkbox = QCheckBox()
        self.save_export_checkbox.setChecked(True)
        self.save_project_checkbox = QCheckBox()
        self.save_project_checkbox.setChecked(True)
        self.format_combo = QComboBox()
        self.format_combo.addItem("JPEG", "jpeg")
        self.format_combo.addItem("16-bit TIFF", "tiff")
        fmt_idx = self.format_combo.findData("tiff" if str(initial_export_format).lower() == "tiff" else "jpeg")
        if fmt_idx >= 0:
            self.format_combo.setCurrentIndex(fmt_idx)
        self.quality_label = QLabel()
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(int(initial_export_options.jpeg_quality))
        artifacts_row.addWidget(self.save_export_checkbox)
        artifacts_row.addWidget(self.format_combo)
        artifacts_row.addWidget(self.quality_label)
        artifacts_row.addWidget(self.quality_spin)
        artifacts_row.addSpacing(10)
        artifacts_row.addWidget(self.save_project_checkbox)
        artifacts_row.addStretch(1)

        size_row = QHBoxLayout()
        self.resize_combo = QComboBox()
        self.resize_combo.addItem("Original", "original")
        self.resize_combo.addItem("4096 px", "4096")
        self.resize_combo.addItem("2048 px", "2048")
        self.resize_combo.addItem("1600 px", "1600")
        self.sharpen_combo = QComboBox()
        self.sharpen_combo.addItem("None", "none")
        self.sharpen_combo.addItem("Screen", "screen")
        self.sharpen_combo.addItem("Print", "print")
        sh_idx = self.sharpen_combo.findData(initial_export_options.output_sharpening)
        if sh_idx >= 0:
            self.sharpen_combo.setCurrentIndex(sh_idx)
        self.collision_combo = QComboBox()
        self.collision_combo.addItem("Skip existing (resume)", "skip")
        self.collision_combo.addItem("Auto-suffix (never overwrite)", "suffix")
        size_row.addWidget(self.resize_combo)
        size_row.addWidget(self.sharpen_combo)
        size_row.addWidget(self.collision_combo, 1)

        self.out_dir_row_label = QLabel()
        self.artifacts_row_label = QLabel()
        self.export_opts_row_label = QLabel()
        out_form.addRow(self.out_dir_row_label, out_dir_row)
        out_form.addRow(self.artifacts_row_label, artifacts_row)
        out_form.addRow(self.export_opts_row_label, size_row)
        settings_layout.addWidget(self.output_group)

        self.settings_scroll.setWidget(settings_body)
        self.main_splitter.addWidget(self.settings_scroll)
        self.main_splitter.setSizes([190, 390])
        outer.addWidget(self.main_splitter, 1)

        # Progress bar & status
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        outer.addWidget(self.progress_bar)
        outer.addWidget(self.status_label)

        # Action footer
        footer = QHBoxLayout()
        footer.setSpacing(6)
        self.start_button = QPushButton()
        self.start_button.setObjectName("primaryAction")
        self.start_button.clicked.connect(self.start_batch)
        self.pause_button = QPushButton()
        self.pause_button.clicked.connect(self.toggle_pause)
        self.pause_button.setEnabled(False)
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(self.cancel_batch)
        self.cancel_button.setEnabled(False)
        self.retry_failed_button = QPushButton()
        self.retry_failed_button.clicked.connect(self.retry_failed_items)
        self.retry_failed_button.setEnabled(False)
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.close)
        footer.addWidget(self.start_button)
        footer.addWidget(self.pause_button)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.retry_failed_button)
        footer.addStretch(1)
        footer.addWidget(self.close_button)
        outer.addLayout(footer)

        # Wire reactive toggles
        self.turn_policy_combo.currentIndexChanged.connect(self._on_turn_policy_changed)
        self.advanced_turn_toggle.toggled.connect(self.advanced_turn_box.setVisible)
        self.format_combo.currentIndexChanged.connect(self._sync_export_controls)
        self.save_export_checkbox.toggled.connect(self._sync_export_controls)
        self.save_project_checkbox.toggled.connect(self._sync_controls)
        self.output_dir_edit.textChanged.connect(lambda *_: self._sync_controls())

        saved_policy = str(self._agent_preferences.get("turn_policy") or "auto")
        if saved_policy == "custom":
            self.turn_policy_combo.setCurrentIndex(1)
            self.advanced_turn_toggle.setChecked(True)

        self.refresh_connection_status()
        self.set_language(self._lang)
        self._sync_export_controls()
        self._sync_controls()

    def _populate_presets(self) -> None:
        self.preset_combo.clear()
        zh = self._lang == "zh"
        self.preset_combo.addItem("无（从默认基准开始）" if zh else "None (start from default baseline)", None)
        for preset in builtin_presets():
            label = preset_display_name(preset, lang=self._lang)
            self.preset_combo.addItem(f"★ {label}", preset)
        for preset in self._user_presets:
            self.preset_combo.addItem(preset.name, preset)

    def refresh_connection_status(self) -> None:
        if self._connection_summary_provider is not None:
            ready, is_cloud, protocol, desc = self._connection_summary_provider()
            self._connection_ready = bool(ready)
            self._is_cloud = bool(is_cloud)
            self._active_protocol = str(protocol or "ollama")
            self._connection_desc = str(desc or "")
        else:
            self._connection_ready = self._adapter_factory is not None
            self._is_cloud = False
            self._active_protocol = "ollama"
            self._connection_desc = ""
        self.cloud_budget_widget.setVisible(self._is_cloud)
        self.cloud_budget_row_label.setVisible(self._is_cloud)
        self._refresh_connection_banner()
        self._sync_controls()

    def _refresh_connection_banner(self) -> None:
        zh = self._lang == "zh"
        auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
        if not self._connection_ready:
            self.connection_banner.setText(
                "尚未配置 AI 教练连接。请先在主窗口「AI 教练」中配置本地 Ollama 或云端模型后再启动批量自动修图。"
                if zh
                else "No AI coach connection configured. Configure local Ollama or a cloud model in AI Coach first."
            )
        elif self._is_cloud:
            self.connection_banner.setText(
                f"当前连接（云端）：{self._connection_desc} · 自适应 Auto 安全上限 {auto_cap} 轮/张 · "
                "将受下方「批次硬预算上限」保护，原片严格只读。"
                if zh
                else f"Active connection (Cloud): {self._connection_desc} · Auto cap {auto_cap} turns/photo · "
                "Protected by the batch hard budget cap below; originals are strictly read-only."
            )
        else:
            self.connection_banner.setText(
                f"当前连接（本机 Ollama）：{self._connection_desc} · 无 API 费用、不限总次数 · "
                f"自适应 Auto 安全上限 {auto_cap} 轮/张，原片严格只读。"
                if zh
                else f"Active connection (Local Ollama): {self._connection_desc} · Zero API charges, unlimited calls · "
                f"Auto cap {auto_cap} turns/photo; originals are strictly read-only."
            )
        if self.turn_policy_combo.count() >= 1:
            self.turn_policy_combo.setItemText(
                0,
                f"自动适应 Auto（上限 {auto_cap} 轮/张）" if zh else f"Auto (adaptive, up to {auto_cap} turns/photo)",
            )

    def set_style_memory(self, snippet: str = "", profile: dict[str, Any] | None = None) -> None:
        self._style_memory_snippet = str(snippet or "")
        self._style_profile = dict(profile) if isinstance(profile, dict) else None

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        self.setWindowTitle("批量自动修图与保存" if zh else "Batch Auto-Retouch & Save")
        self.setAccessibleName(self.windowTitle())
        self.add_folder_button.setText("选择文件夹…" if zh else "Select folder…")
        self.add_folder_button.setAccessibleName(self.add_folder_button.text())
        self.add_files_button.setText("多选照片…" if zh else "Select photos…")
        self.add_files_button.setAccessibleName(self.add_files_button.text())
        self.clear_list_button.setText("清空列表" if zh else "Clear list")
        self.clear_list_button.setAccessibleName(self.clear_list_button.text())
        self.recursive_checkbox.setText("包含子文件夹" if zh else "Include subfolders")
        self.recursive_checkbox.setAccessibleName(self.recursive_checkbox.text())
        self.include_projects_checkbox.setText("包含 .photocoach 工程" if zh else "Include .photocoach projects")
        self.include_projects_checkbox.setAccessibleName(self.include_projects_checkbox.text())
        self.queue_table.setHorizontalHeaderLabels(
            ["文件（双击复查）", "类型", "状态", "轮次 / 评分", "说明"]
            if zh
            else ["File (double-click to review)", "Type", "Status", "Turns / Score", "Details"]
        )
        self.queue_table.setAccessibleName("批量修图队列" if zh else "Batch retouch queue")
        self.strategy_group.setTitle("修图策略与轮次控制" if zh else "Retouch strategy and turn control")
        self.goal_row_label.setText("统一目标/风格" if zh else "Batch goal / style")
        self.goal_edit.setPlaceholderText(
            "留空则由 AI 逐张自动判断最佳自然出片（例如：自然通透人像，保留高光层次）"
            if zh
            else "Optional shared style brief (leave blank for per-photo natural auto-retouch)"
        )
        self.goal_edit.setAccessibleName(self.goal_row_label.text())
        self.preset_row_label.setText("起始预设（可选）" if zh else "Starting preset")
        self.preset_combo.setAccessibleName(self.preset_row_label.text())
        cur_preset_idx = max(0, self.preset_combo.currentIndex())
        self._populate_presets()
        if cur_preset_idx < self.preset_combo.count():
            self.preset_combo.setCurrentIndex(cur_preset_idx)
        self.turn_row_label.setText("轮次管理" if zh else "Turn management")
        self.turn_policy_combo.setAccessibleName(self.turn_row_label.text())
        self.turn_policy_combo.setItemText(1, "高级自定义上限" if zh else "Custom override")
        self.advanced_turn_toggle.setText("高级设置…" if zh else "Advanced…")
        self.advanced_turn_toggle.setAccessibleName(self.advanced_turn_toggle.text())
        self.restore_auto_button.setText("恢复 Auto" if zh else "Restore Auto")
        self.restore_auto_button.setAccessibleName(self.restore_auto_button.text())
        self.max_turns_label.setText("最大轮次" if zh else "Max turns")
        self.max_turns_spin.setAccessibleName(self.max_turns_label.text())
        self.max_trials_label.setText("试调上限" if zh else "Max trials")
        self.max_trials_spin.setAccessibleName(self.max_trials_label.text())
        self.timeout_label.setText("单张超时" if zh else "Per-photo timeout")
        self.timeout_spin.setAccessibleName(self.timeout_label.text())
        self.cloud_budget_row_label.setText("云端硬预算" if zh else "Cloud hard budget")
        self.cloud_calls_label.setText("最大总调用数" if zh else "Max total calls")
        self.cloud_calls_spin.setAccessibleName(self.cloud_calls_label.text())
        self.cloud_usd_label.setText("最大美元上限（可选）" if zh else "Max USD (optional)")
        self.cloud_usd_edit.setAccessibleName(self.cloud_usd_label.text())
        self.output_group.setTitle("自动保存设置（原片严格只读）" if zh else "Auto-save settings (originals strictly read-only)")
        self.out_dir_row_label.setText("输出目录" if zh else "Output folder")
        self.output_dir_edit.setAccessibleName(self.out_dir_row_label.text())
        self.output_browse_button.setText("浏览…" if zh else "Browse…")
        self.output_browse_button.setAccessibleName("选择输出目录" if zh else "Browse output folder")
        self.artifacts_row_label.setText("保存产物" if zh else "Artifacts")
        self.save_export_checkbox.setText("导出成品图" if zh else "Export image")
        self.save_export_checkbox.setAccessibleName(self.save_export_checkbox.text())
        self.save_project_checkbox.setText("保存 .photocoach 无损工程" if zh else "Save .photocoach project")
        self.save_project_checkbox.setAccessibleName(self.save_project_checkbox.text())
        self.quality_label.setText("画质" if zh else "Quality")
        self.quality_spin.setAccessibleName(self.quality_label.text())
        self.format_combo.setAccessibleName("导出格式" if zh else "Export format")
        self.export_opts_row_label.setText("尺寸与冲突策略" if zh else "Sizing and conflicts")
        self.resize_combo.setItemText(0, "原始尺寸" if zh else "Original size")
        self.resize_combo.setAccessibleName("导出尺寸" if zh else "Export size")
        self.sharpen_combo.setItemText(0, "不锐化" if zh else "No sharpening")
        self.sharpen_combo.setItemText(1, "屏幕锐化" if zh else "Screen sharpening")
        self.sharpen_combo.setItemText(2, "打印锐化" if zh else "Print sharpening")
        self.sharpen_combo.setAccessibleName("输出锐化" if zh else "Output sharpening")
        self.collision_combo.setItemText(0, "跳过已存在文件（断点续跑）" if zh else "Skip existing (resume)")
        self.collision_combo.setItemText(1, "自动加后缀（绝不覆盖）" if zh else "Auto-suffix (never overwrite)")
        self.collision_combo.setAccessibleName("同名文件处理" if zh else "Existing file policy")
        self.start_button.setText("开始批量修图" if zh else "Start batch")
        self.start_button.setAccessibleName(self.start_button.text())
        self.pause_button.setText(
            ("继续" if zh else "Resume")
            if (self._runner is not None and self._runner.is_paused)
            else ("暂停" if zh else "Pause")
        )
        self.pause_button.setAccessibleName(self.pause_button.text())
        self.cancel_button.setText("取消批次" if zh else "Cancel")
        self.cancel_button.setAccessibleName(self.cancel_button.text())
        self.retry_failed_button.setText("重试失败/待复核项" if zh else "Retry failed / review")
        self.retry_failed_button.setAccessibleName(self.retry_failed_button.text())
        self.close_button.setText("关闭" if zh else "Close")
        self.close_button.setAccessibleName(self.close_button.text())
        self._refresh_connection_banner()
        self._refresh_table_texts()

    def _mark_output_dir_edited(self) -> None:
        self._output_dir_user_edited = True

    def _on_turn_policy_changed(self) -> None:
        is_custom = self.turn_policy_combo.currentData() == "custom"
        if is_custom and not self.advanced_turn_toggle.isChecked():
            self.advanced_turn_toggle.setChecked(True)
        self._sync_controls()

    def _restore_auto_turns(self) -> None:
        self.turn_policy_combo.setCurrentIndex(0)
        auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
        self.max_turns_spin.setValue(auto_cap)
        self.max_trials_spin.setValue(min(10, max(3, auto_cap - 1)))
        self._sync_controls()

    def _sync_export_controls(self) -> None:
        exp_on = self.save_export_checkbox.isChecked() and not self._running
        is_jpeg = self.format_combo.currentData() == "jpeg"
        self.format_combo.setEnabled(exp_on)
        self.quality_spin.setEnabled(exp_on and is_jpeg)
        self.resize_combo.setEnabled(exp_on)
        self.sharpen_combo.setEnabled(exp_on)
        self._sync_controls()

    def selected_row_indices(self) -> list[int]:
        indices: list[int] = []
        for row in range(self.queue_table.rowCount()):
            cell = self.queue_table.item(row, 0)
            if cell is not None and cell.checkState() == Qt.CheckState.Checked:
                indices.append(row)
        return indices

    def _failed_row_indices(self) -> list[int]:
        return [
            row
            for row, res in self._results.items()
            if res.status in ("needs_review", "failed", "budget_stopped", "cancelled")
        ]

    def _sync_controls(self) -> None:
        running = self._running
        is_custom = self.turn_policy_combo.currentData() == "custom"
        for w in (
            self.add_folder_button,
            self.add_files_button,
            self.clear_list_button,
            self.recursive_checkbox,
            self.include_projects_checkbox,
            self.goal_edit,
            self.preset_combo,
            self.turn_policy_combo,
            self.advanced_turn_toggle,
            self.output_dir_edit,
            self.output_browse_button,
            self.save_export_checkbox,
            self.save_project_checkbox,
            self.collision_combo,
            self.cloud_calls_spin,
            self.cloud_usd_edit,
        ):
            w.setEnabled(not running)
        self.max_turns_spin.setEnabled((not running) and is_custom)
        self.max_trials_spin.setEnabled((not running) and is_custom)
        self.timeout_spin.setEnabled(not running)
        self.restore_auto_button.setEnabled((not running) and is_custom)
        has_selected = bool(self.selected_row_indices())
        has_output = bool(self.output_dir_edit.text().strip()) and (
            self.save_export_checkbox.isChecked() or self.save_project_checkbox.isChecked()
        )
        self.start_button.setEnabled((not running) and self._connection_ready and has_selected and has_output)
        self.pause_button.setEnabled(running)
        self.cancel_button.setEnabled(running)
        self.retry_failed_button.setEnabled((not running) and self._connection_ready and bool(self._failed_row_indices()) and has_output)

    def set_items(self, items: list[BatchItemInput], *, source_folder: Path | None = None) -> None:
        self._items = list(items)
        self._results.clear()
        self._source_folder = source_folder
        self.queue_table.blockSignals(True)
        self.queue_table.setRowCount(len(self._items))
        zh = self._lang == "zh"
        for row, item in enumerate(self._items):
            name_cell = QTableWidgetItem(item.display_name)
            name_cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            name_cell.setCheckState(Qt.CheckState.Checked)
            type_cell = QTableWidgetItem("工程" if (zh and item.kind == "project") else ("RAW" if item.kind == "raw" else "Project"))
            status_cell = QTableWidgetItem(_STATUS_LABELS["pending"][1 if zh else 0])
            turns_cell = QTableWidgetItem("—")
            detail_cell = QTableWidgetItem("")
            self.queue_table.setItem(row, 0, name_cell)
            self.queue_table.setItem(row, 1, type_cell)
            self.queue_table.setItem(row, 2, status_cell)
            self.queue_table.setItem(row, 3, turns_cell)
            self.queue_table.setItem(row, 4, detail_cell)
        self.queue_table.blockSignals(False)
        if self._items and not self._output_dir_user_edited:
            self.output_dir_edit.setText(str(default_batch_output_dir(self._items, folder=source_folder)))
        if self._is_cloud and self._items:
            auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
            self.cloud_calls_spin.setValue(max(5, min(500, len(self._items) * auto_cap)))
        self.progress_bar.setRange(0, max(1, len(self._items)))
        self.progress_bar.setValue(0)
        self.status_label.setText(
            f"已加载 {len(self._items)} 张待处理项目。" if zh else f"Loaded {len(self._items)} item(s) ready for batch retouching."
        )
        self._sync_controls()

    def _refresh_table_texts(self) -> None:
        zh = self._lang == "zh"
        for row, item in enumerate(self._items):
            if row >= self.queue_table.rowCount():
                break
            type_item = self.queue_table.item(row, 1)
            if type_item is not None:
                type_item.setText("工程" if (zh and item.kind == "project") else ("RAW" if item.kind == "raw" else "Project"))
            res = self._results.get(row)
            status_item = self.queue_table.item(row, 2)
            if status_item is not None:
                key = res.status if res is not None else "pending"
                status_item.setText(_STATUS_LABELS.get(key, (key, key))[1 if zh else 0])

    def choose_folder(self) -> None:
        zh = self._lang == "zh"
        chosen = QFileDialog.getExistingDirectory(
            self, "选择包含照片的文件夹" if zh else "Select folder of photos"
        )
        if not chosen:
            return
        folder = Path(chosen)
        try:
            items = list(
                discover_batch_inputs(
                    folder=folder,
                    recursive=self.recursive_checkbox.isChecked(),
                    include_projects=self.include_projects_checkbox.isChecked(),
                )
            )
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        self.set_items(items, source_folder=folder)

    def choose_files(self) -> None:
        zh = self._lang == "zh"
        filt = (
            "Photos & Projects (*.arw *.ARW *.nef *.NEF *.photocoach)"
            if self.include_projects_checkbox.isChecked()
            else "RAW Photos (*.arw *.ARW *.nef *.NEF)"
        )
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择要批量修图的照片" if zh else "Select photos for batch retouching", "", filt
        )
        if not paths:
            return
        existing = [it.source_path for it in self._items]
        items = list(
            discover_batch_inputs(
                paths=[*existing, *(Path(p) for p in paths)],
                include_projects=self.include_projects_checkbox.isChecked(),
            )
        )
        self.set_items(items, source_folder=self._source_folder)

    def clear_items(self) -> None:
        if self._running:
            return
        self._output_dir_user_edited = False
        self.set_items([], source_folder=None)

    def choose_output_dir(self) -> None:
        zh = self._lang == "zh"
        chosen = QFileDialog.getExistingDirectory(
            self, "选择输出目录" if zh else "Choose output folder", self.output_dir_edit.text().strip()
        )
        if chosen:
            self._output_dir_user_edited = True
            self.output_dir_edit.setText(chosen)

    def build_config(self) -> BatchConfig:
        resize_data = str(self.resize_combo.currentData() or "original")
        export_opts = ExportOptions(
            resize_mode="original" if resize_data == "original" else "max_long_edge",
            max_long_edge=2048 if resize_data == "original" else int(resize_data),
            jpeg_quality=int(self.quality_spin.value()),
            output_sharpening=str(self.sharpen_combo.currentData() or "none"),
        )
        cloud_usd: Decimal | None = None
        cloud_reserve: Decimal | None = None
        if self._is_cloud:
            raw_usd = self.cloud_usd_edit.text().strip()
            if raw_usd:
                try:
                    cloud_usd = Decimal(raw_usd)
                except InvalidOperation as exc:
                    raise ValueError("Enter a valid numeric USD cap or leave it blank.") from exc
                if not cloud_usd.is_finite() or cloud_usd <= 0:
                    raise ValueError("Cloud batch USD cap must be positive.")
                cloud_reserve = min(cloud_usd, Decimal("0.01"))
        turn_policy = str(self.turn_policy_combo.currentData() or "auto")
        return BatchConfig(
            output_dir=Path(self.output_dir_edit.text().strip()),
            export_format=str(self.format_combo.currentData() or "jpeg"),  # type: ignore[arg-type]
            export_options=export_opts,
            save_export=self.save_export_checkbox.isChecked(),
            save_project=self.save_project_checkbox.isChecked(),
            collision_policy=str(self.collision_combo.currentData() or "skip"),  # type: ignore[arg-type]
            goal=self.goal_edit.text().strip(),
            starting_preset=self.preset_combo.currentData(),
            turn_policy=turn_policy,  # type: ignore[arg-type]
            custom_max_turns=int(self.max_turns_spin.value()) if turn_policy == "custom" else None,
            custom_max_trials=int(self.max_trials_spin.value()) if turn_policy == "custom" else None,
            per_photo_timeout_seconds=float(self.timeout_spin.value()),
            cloud_max_calls=int(self.cloud_calls_spin.value()) if self._is_cloud else None,
            cloud_max_usd=cloud_usd,
            cloud_reserve_usd=cloud_reserve,
        )

    def _confirm_batch_start(self, count: int, config: BatchConfig) -> bool:
        zh = self._lang == "zh"
        auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
        turns_desc = (
            (f"自适应 Auto（安全上限 {auto_cap} 轮/张）" if zh else f"Auto adaptive (cap {auto_cap} turns/photo)")
            if config.turn_policy == "auto"
            else (
                f"自定义上限 {config.custom_max_turns} 轮/张"
                if zh
                else f"Custom cap {config.custom_max_turns} turns/photo"
            )
        )
        artifacts = []
        if config.save_export:
            artifacts.append(config.export_format.upper())
        if config.save_project:
            artifacts.append(".photocoach")
        art_str = " + ".join(artifacts)
        if self._is_cloud:
            usd_txt = f" / ${config.cloud_max_usd}" if config.cloud_max_usd is not None else ""
            budget_line = (
                f"云端批次硬预算：最多 {config.cloud_max_calls} 次调用{usd_txt}（到达即安全停住，保留已完成照片）。"
                if zh
                else f"Cloud hard budget: max {config.cloud_max_calls} calls{usd_txt} (stops safely when reached; completed outputs are preserved)."
            )
        else:
            budget_line = (
                "本机 Ollama：无 API 费用，受单张轮次上限、超时与暂停/取消控制。"
                if zh
                else "Local Ollama: zero API charges; governed by per-photo turn ceiling, timeout, and Pause/Cancel."
            )
        body = (
            f"即将批量自动修图 {count} 张照片：\n"
            f"• 连接：{self._connection_desc}\n"
            f"• 轮次：{turns_desc}\n"
            f"• 输出：{config.output_dir}（{art_str}）\n"
            f"• {budget_line}\n\n"
            "仅通过验证闸门的修图会自动保存；验证失败或报错的照片会标为待复核，绝不静默导出未验证结果。原片严格只读。"
            if zh
            else f"Ready to batch auto-retouch {count} photo(s):\n"
            f"• Connection: {self._connection_desc}\n"
            f"• Turns: {turns_desc}\n"
            f"• Output: {config.output_dir} ({art_str})\n"
            f"• {budget_line}\n\n"
            "Only verified edits are auto-saved; blocked/failed items are flagged for review without silently exporting unverified results. Originals remain strictly read-only."
        )
        reply = QMessageBox.question(
            self,
            "确认启动批量自动修图" if zh else "Confirm batch auto-retouch",
            body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        return reply == QMessageBox.StandardButton.Yes

    def start_batch(self, *, row_indices: list[int] | None = None, skip_confirm: bool = False) -> bool:
        if self._running or not self._connection_ready or self._adapter_factory is None:
            return False
        indices = list(row_indices) if row_indices is not None else self.selected_row_indices()
        if not indices:
            return False
        try:
            config = self.build_config()
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return False
        if not skip_confirm and not self._confirm_batch_start(len(indices), config):
            return False
        try:
            adapter, _ = self._adapter_factory()
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return False

        self._active_row_indices = indices
        selected_items = [self._items[row] for row in indices]
        self._last_output_dir = config.output_dir
        self._runner = BatchRetouchRunner(
            selected_items,
            config,
            adapter,
            playbook=self._playbook,
            style_memory_snippet=self._style_memory_snippet,
            style_profile=self._style_profile,
        )
        self._worker = _BatchWorker(self._runner)
        self._worker.signals.itemStarted.connect(self._on_item_started)
        self._worker.signals.turnProgress.connect(self._on_turn_progress)
        self._worker.signals.itemFinished.connect(self._on_item_finished)
        self._worker.signals.batchFinished.connect(self._on_batch_finished)
        self._worker.signals.batchError.connect(self._on_batch_error)

        self._running = True
        self.progress_bar.setRange(0, max(1, len(indices)))
        self.progress_bar.setValue(0)
        zh = self._lang == "zh"
        for row in indices:
            self._results.pop(row, None)
            self.queue_table.item(row, 2).setText(_STATUS_LABELS["pending"][1 if zh else 0])
            self.queue_table.item(row, 3).setText("—")
            self.queue_table.item(row, 4).setText("")
        self.status_label.setText(
            f"正在启动批量修图（0/{len(indices)}）…" if zh else f"Starting batch retouch (0/{len(indices)})…"
        )
        self.pause_button.setText("暂停" if zh else "Pause")
        self._sync_controls()
        self._pool.start(self._worker)
        return True

    def retry_failed_items(self) -> bool:
        failed = self._failed_row_indices()
        if not failed:
            return False
        return self.start_batch(row_indices=failed)

    def toggle_pause(self) -> None:
        if self._runner is None or not self._running:
            return
        zh = self._lang == "zh"
        if self._runner.is_paused:
            self._runner.resume()
            self.pause_button.setText("暂停" if zh else "Pause")
            self.status_label.setText("已继续批量修图…" if zh else "Resumed batch retouching…")
        else:
            self._runner.pause()
            self.pause_button.setText("继续" if zh else "Resume")
            self.status_label.setText(
                "已请求暂停：当前照片完成后将停在队列边界。" if zh else "Pause requested: pausing after current photo completes."
            )

    def cancel_batch(self) -> None:
        if self._runner is None or not self._running:
            return
        zh = self._lang == "zh"
        self._runner.cancel()
        self.status_label.setText("正在取消批次…" if zh else "Cancelling batch…")

    def _on_item_started(self, batch_idx: int) -> None:
        if not (0 <= batch_idx < len(self._active_row_indices)):
            return
        row = self._active_row_indices[batch_idx]
        zh = self._lang == "zh"
        self.queue_table.item(row, 2).setText(_STATUS_LABELS["running"][1 if zh else 0])
        self.queue_table.selectRow(row)
        self.status_label.setText(
            f"正在处理第 {batch_idx + 1}/{len(self._active_row_indices)} 张：{self._items[row].display_name}"
            if zh
            else f"Processing {batch_idx + 1}/{len(self._active_row_indices)}: {self._items[row].display_name}"
        )

    def _on_turn_progress(self, batch_idx: int, turn: int, max_turns: int, label: str) -> None:
        if not (0 <= batch_idx < len(self._active_row_indices)):
            return
        row = self._active_row_indices[batch_idx]
        zh = self._lang == "zh"
        self.queue_table.item(row, 2).setText(
            f"处理中 · 第 {turn}/{max_turns} 轮" if zh else f"Running · Turn {turn}/{max_turns}"
        )
        self.queue_table.item(row, 3).setText(f"{turn}/{max_turns}")
        if label:
            self.queue_table.item(row, 4).setText(label)

    def _on_item_finished(self, batch_idx: int, result: BatchItemResult) -> None:
        if not (0 <= batch_idx < len(self._active_row_indices)):
            return
        row = self._active_row_indices[batch_idx]
        self._results[row] = result
        zh = self._lang == "zh"
        self.queue_table.item(row, 2).setText(
            _STATUS_LABELS.get(result.status, (result.status, result.status))[1 if zh else 0]
        )
        score_str = f" · {result.score:.1f}" if result.score is not None else ""
        turns_str = f"{result.turns_used}{score_str}" if result.turns_used else "—"
        self.queue_table.item(row, 3).setText(turns_str)
        self.queue_table.item(row, 4).setText(result.error or result.summary)
        self.progress_bar.setValue(batch_idx + 1)

    def _on_batch_finished(self, summary: BatchRunSummary) -> None:
        self._running = False
        self._runner = None
        self._worker = None
        zh = self._lang == "zh"
        self.status_label.setText(
            f"批次结束：完成 {summary.completed_count} · 跳过 {summary.skipped_count} · "
            f"待复核/失败 {summary.failed_or_review_count} · 共调用 {summary.total_calls} 次"
            + (f"（{summary.aborted_reason}）" if summary.aborted_reason else "。双击任意行可在主画布复查对比。")
            if zh
            else f"Batch finished: {summary.completed_count} saved · {summary.skipped_count} skipped · "
            f"{summary.failed_or_review_count} review/failed · {summary.total_calls} call(s)"
            + (f" ({summary.aborted_reason})" if summary.aborted_reason else ". Double-click any row to inspect in MainWindow.")
        )
        self.pause_button.setText("暂停" if zh else "Pause")
        self._sync_controls()

    def _on_batch_error(self, message: str) -> None:
        self._running = False
        self._runner = None
        self._worker = None
        zh = self._lang == "zh"
        self.status_label.setText(f"批次异常中止：{message}" if zh else f"Batch error: {message}")
        self._sync_controls()

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if not (0 <= row < len(self._items)):
            return
        res = self._results.get(row)
        target = None
        if res is not None and res.project_path is not None and res.project_path.is_file():
            target = res.project_path
        else:
            target = self._items[row].source_path
        if target is not None:
            self.openReviewRequested.emit(target)

    def closeEvent(self, event) -> None:
        if self._running and self._runner is not None:
            zh = self._lang == "zh"
            ans = QMessageBox.question(
                self,
                self.windowTitle(),
                "批量修图仍在运行，关闭将取消剩余任务。确认取消并关闭吗？"
                if zh
                else "Batch retouching is still running. Closing will cancel remaining items. Cancel and close?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._runner.cancel()
        super().closeEvent(event)
