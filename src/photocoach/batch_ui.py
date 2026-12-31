"""Bilingual Batch Auto-Retouch & Auto-Save workspace dialog."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import html
from pathlib import Path
import re
from typing import Any, Callable
from urllib.parse import urlsplit

from PySide6.QtCore import QEvent, QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, Qt as QtRichText
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QToolButton,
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
    sanitize_batch_text,
)
from .i18n import agent_retry_notice, agent_step_label, get_language, localize_budget_reason, tr
from .imaging import ExportOptions
from .presets import EditPreset, builtin_presets, preset_display_name
from .ui_icons import label_icon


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
            self.signals.batchError.emit(sanitize_batch_text(exc) or "Batch processing failed.")


_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "pending": ("Pending", "待处理"),
    "running": ("Running…", "处理中…"),
    "retouched": ("Retouched", "已精修保存"),
    "unchanged_verified": ("Balanced (saved)", "已核验（未改动）"),
    "skipped": ("Skipped (exists)", "已跳过（已存在）"),
    "needs_review": ("Needs review", "待复核（未导出）"),
    "failed": ("Failed", "失败"),
    "cancelled": ("Cancelled", "已取消"),
    "budget_stopped": ("Budget cap reached", "触达预算上限"),
}

_STATUS_COLORS: dict[str, str] = {
    "retouched": "#8fd1a8",
    "unchanged_verified": "#8fd1a8",
    "needs_review": "#f1c58c",
    "budget_stopped": "#f1c58c",
    "failed": "#f29a95",
    "running": "#9fc6ff",
    "pending": "#ababab",
    "skipped": "#ababab",
    "cancelled": "#ababab",
}

OUTCOME_FILTERS: tuple[str, ...] = ("all", "needs_review", "failed")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _sanitize_disclosure_text(text: object) -> str:
    """Normalize whitespace and strip ASCII control chars from untrusted result/file text."""
    raw = ("" if text is None else str(text)).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = _CONTROL_CHAR_RE.sub("", raw)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _literal_tooltip(text: str) -> str:
    """Render untrusted tooltip text literally even if it contains '<tag>' sequences."""
    clean = str(text or "")
    if QtRichText.mightBeRichText(clean):
        return f"<p style='margin:0;'>{html.escape(clean)}</p>"
    return clean


def _escape_qt_mnemonic(text: str) -> str:
    return str(text).replace("&", "&&")


def _truncate_label(text: str, max_len: int = 36) -> str:
    if len(text) <= max_len:
        return text
    return text[: max(4, max_len - 1)].rstrip() + "…"


def compute_batch_outcome_counts(item_count: int, results: dict[int, BatchItemResult]) -> dict[str, int]:
    """Partition queued items into exact non-overlapping outcome buckets."""
    total = max(0, int(item_count))
    counts = {
        "all": total,
        "completed": 0,
        "needs_review": 0,
        "failed": 0,
        "skipped": 0,
        "stopped": 0,
        "pending": 0,
    }
    for row in range(total):
        res = results.get(row)
        status = res.status if res is not None else "pending"
        if status in ("retouched", "unchanged_verified"):
            counts["completed"] += 1
        elif status == "needs_review":
            counts["needs_review"] += 1
        elif status == "failed":
            counts["failed"] += 1
        elif status == "skipped":
            counts["skipped"] += 1
        elif status in ("cancelled", "budget_stopped"):
            counts["stopped"] += 1
        else:
            counts["pending"] += 1
    return counts


def matches_outcome_filter(result: BatchItemResult | None, filter_key: str) -> bool:
    """Return True if a row's outcome matches the selected filter key."""
    if filter_key not in OUTCOME_FILTERS:
        raise ValueError(f"Unknown outcome filter: {filter_key!r}")
    if filter_key == "all":
        return True
    if result is None:
        return False
    return result.status == filter_key


def format_batch_gate_disclosure(
    item: BatchItemInput | None,
    result: BatchItemResult | None,
    *,
    zh: bool = False,
    progress: str | None = None,
) -> tuple[str, str, str]:
    """Return (raw_toggle_title, plain_summary, sanitized_html) for the selected batch item."""
    if item is None:
        title = "验证闸门与结果详情" if zh else "Verification gate and outcome details"
        plain = (
            "在上方队列中选择任意照片，即可查看验证闸门拦截原因、报错详情、分层核验证据与已保存产物。"
            if zh
            else "Select any queued or finished photo above to inspect verification gate reasons, failure details, evidence breakdown, and saved files."
        )
        html_body = f"<span style='color:#ababab;'>{html.escape(plain)}</span>"
        return title, plain, html_body

    clean_name = _sanitize_disclosure_text(item.display_name) or "photo"
    short_name = _truncate_label(clean_name, 36)
    status_key = result.status if result is not None else ("running" if progress is not None else "pending")
    status_pair = _STATUS_LABELS.get(status_key, (status_key, status_key))
    status_text = status_pair[1 if zh else 0]
    status_color = _STATUS_COLORS.get(status_key, "#ababab")

    if result is None:
        title = (
            f"验证闸门与结果详情 — {short_name}（{status_text}）"
            if zh
            else f"Verification gate details — {short_name} ({status_text})"
        )
        if progress is not None:
            detail = _sanitize_disclosure_text(progress)
        else:
            detail = "该照片仍在队列中等待处理。" if zh else "Queued for processing."
        note = ("仅通过验证的修图会自动保存，原片严格只读。" if zh
                else "Only verified edits are auto-saved. Originals remain strictly read-only.")
        plain = f"{clean_name} · {status_text} · {detail}\n{note}"
        html_body = (
            f"<div><b>{html.escape(clean_name)}</b> · "
            f"<span style='color:{status_color};font-weight:600;'>{html.escape(status_text)}</span></div>"
            f"<div style='margin-top:4px;color:#ababab;'>"
            + html.escape(detail) + "<br>" + html.escape(note)
            + "</div>"
        )
        return title, plain, html_body

    if status_key == "needs_review":
        prefix = "验证闸门详情" if zh else "Verification gate details"
    elif status_key in ("failed", "budget_stopped", "cancelled"):
        prefix = "结果与失败详情" if zh else "Outcome and error details"
    else:
        prefix = "验证与结果详情" if zh else "Verification and outcome details"
    title = f"{prefix} — {short_name}（{status_text}）" if zh else f"{prefix} — {short_name} ({status_text})"

    metrics: list[str] = []
    if result.turns_used:
        metrics.append(f"轮次：{result.turns_used}" if zh else f"Turns: {result.turns_used}")
    if result.trial_renders_used:
        metrics.append(f"试调：{result.trial_renders_used}" if zh else f"Trials: {result.trial_renders_used}")
    if result.score is not None:
        metrics.append(f"评分：{result.score:.1f}" if zh else f"Score: {result.score:.1f}")
    if result.elapsed_seconds > 0:
        metrics.append(f"耗时：{result.elapsed_seconds:.1f}s" if zh else f"Elapsed: {result.elapsed_seconds:.1f}s")
    metrics_str = " · ".join(metrics)

    plain_parts: list[str] = [f"{clean_name} · {status_text}" + (f" ({metrics_str})" if metrics_str else "")]
    html_parts: list[str] = [
        f"<div><b>{html.escape(clean_name)}</b> · "
        f"<span style='color:{status_color};font-weight:600;'>{html.escape(status_text)}</span>"
        + (f" <span style='color:#ababab;'>· {html.escape(metrics_str)}</span>" if metrics_str else "")
        + "</div>"
    ]

    err_clean = _sanitize_disclosure_text(result.error)
    if err_clean:
        if status_key == "needs_review":
            err_label = "门禁原因：" if zh else "Gate reason: "
        elif status_key in ("budget_stopped", "cancelled"):
            err_label = "中止原因：" if zh else "Stop reason: "
        else:
            err_label = "错误详情：" if zh else "Error: "
        err_color = "#f29a95" if status_key == "failed" else "#f1c58c"
        plain_parts.append(f"{err_label}{err_clean}")
        html_parts.append(
            f"<div style='margin-top:4px;'><span style='color:{err_color};font-weight:600;'>"
            f"{html.escape(err_label)}</span>{html.escape(err_clean)}</div>"
        )

    if status_key == "needs_review":
        assurance = (
            "未静默导出未验证产物；原片严格只读。可在主画布复查或手动微调。"
            if zh
            else "Unverified output was not exported; originals remain strictly read-only. Inspect in MainWindow to review or adjust manually."
        )
        plain_parts.append(assurance)
        html_parts.append(f"<div style='margin-top:3px;color:#ababab;'>{html.escape(assurance)}</div>")

    summary_clean = _sanitize_disclosure_text(result.summary)
    if summary_clean and summary_clean != err_clean:
        sum_label = "处理摘要：" if zh else "Summary: "
        plain_parts.append(f"{sum_label}{summary_clean}")
        html_parts.append(
            f"<div style='margin-top:4px;'><span style='color:#9fc6ff;font-weight:600;'>"
            f"{html.escape(sum_label)}</span>{html.escape(summary_clean)}</div>"
        )

    breakdown = result.evidence_breakdown if isinstance(result.evidence_breakdown, dict) else None
    if breakdown:
        ev_specs = (
            ("verified", "Verified", "已验证", "#98d8b0"),
            ("inferred", "Model inferences", "模型推断", "#9fc6ff"),
            ("unverified", "Unverified", "未验证", "#f1c58c"),
        )
        sep = "；" if zh else "; "
        for key, label_en, label_zh, color in ev_specs:
            raw_entries = breakdown.get(key)
            if not isinstance(raw_entries, (list, tuple)):
                continue
            entries = [s for s in (_sanitize_disclosure_text(x) for x in raw_entries) if s]
            if not entries:
                continue
            grp_label = (label_zh + "：") if zh else (label_en + ": ")
            joined = sep.join(entries)
            plain_parts.append(f"{grp_label}{joined}")
            html_parts.append(
                f"<div style='margin-top:3px;'><span style='color:{color};font-weight:600;'>"
                f"{html.escape(grp_label)}</span>{html.escape(joined)}</div>"
            )

    artifacts: list[str] = []
    if result.export_path is not None:
        artifacts.append(_sanitize_disclosure_text(Path(result.export_path).name))
    if result.project_path is not None:
        artifacts.append(_sanitize_disclosure_text(Path(result.project_path).name))
    artifacts = [a for a in artifacts if a]
    if artifacts:
        art_label = "已保存产物：" if zh else "Saved files: "
        art_joined = " · ".join(artifacts)
        plain_parts.append(f"{art_label}{art_joined}")
        html_parts.append(
            f"<div style='margin-top:4px;color:#ababab;'><span style='color:#d8d8d8;font-weight:600;'>"
            f"{html.escape(art_label)}</span>{html.escape(art_joined)}</div>"
        )

    return title, " ".join(plain_parts), "".join(html_parts)


class BatchRetouchDialog(QDialog):
    """Dedicated dialog for folder/multi-file automated AI retouching + dual atomic saving."""

    openReviewRequested = Signal(object)  # emits Path (.photocoach or source RAW)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        adapter_factory: Callable[[], tuple[ApiCoach, ApiConfig]] | None = None,
        connection_summary_provider: Callable[[], tuple[Any, ...]] | None = None,
        runtime_preparer_factory: Callable[[ApiConfig], Callable[[Any], None] | None] | None = None,
        inference_lock: Any | None = None,
        user_presets: tuple[EditPreset, ...] = (),
        playbook=None,
        style_memory_snippet: str = "",
        style_profile: dict[str, Any] | None = None,
        scene_style_snapshot: dict[str, Any] | None = None,
        style_snapshot_provider: Callable[[], dict[str, Any] | None] | None = None,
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
        self._runtime_preparer_factory = runtime_preparer_factory
        self._inference_lock = inference_lock
        self._user_presets = tuple(user_presets)
        self._playbook = playbook
        self._style_memory_snippet = style_memory_snippet
        self._style_profile = style_profile
        self._scene_style_snapshot = dict(scene_style_snapshot) if isinstance(scene_style_snapshot, dict) else None
        self._style_snapshot_provider = style_snapshot_provider
        self._agent_preferences = dict(agent_preferences or {})

        self._items: list[BatchItemInput] = []
        self._results: dict[int, BatchItemResult] = {}
        self._active_row_indices: list[int] = []
        self._current_step: tuple[int, int, int, str] | None = None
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
        self._supports_tools = True
        self._active_protocol = "ollama"
        self._connection_desc = ""
        self._outcome_filter = "all"
        self._last_summary: BatchRunSummary | None = None
        self._last_error_message = ""

        self._clamp_initial_size()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(8)

        self.body_scroll = QScrollArea()
        self.body_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        body_widget = QWidget()
        body_layout = QVBoxLayout(body_widget)
        body_layout.setContentsMargins(0, 0, 4, 0)
        body_layout.setSpacing(9)

        # Connection status banner
        connection_row = QHBoxLayout()
        connection_row.setSpacing(8)
        self.connection_banner = QLabel()
        self.connection_banner.setObjectName("batchConnectionBanner")
        self.connection_banner.setTextFormat(Qt.TextFormat.PlainText)
        self.connection_banner.setWordWrap(True)
        connection_row.addWidget(self.connection_banner, 1)
        self.configure_button = QPushButton()
        label_icon(self.configure_button, "settings")
        self.configure_button.setAutoDefault(False)
        self.configure_button.hide()  # Only a host with a connection chooser exposes this.
        connection_row.addWidget(self.configure_button)
        body_layout.addLayout(connection_row)

        # Input selection bar
        self.input_row = QHBoxLayout()
        self.input_row.setSpacing(8)
        self.add_folder_button = QPushButton()
        label_icon(self.add_folder_button, "folder")
        self.add_folder_button.setAutoDefault(False)
        self.add_folder_button.clicked.connect(self.choose_folder)
        self.add_files_button = QPushButton()
        label_icon(self.add_files_button, "photo")
        self.add_files_button.setAutoDefault(False)
        self.add_files_button.clicked.connect(self.choose_files)
        self.clear_list_button = QPushButton()
        self.clear_list_button.setAutoDefault(False)
        self.clear_list_button.clicked.connect(self.clear_items)
        self.recursive_checkbox = QCheckBox()
        self.include_projects_checkbox = QCheckBox()
        self.include_projects_checkbox.setChecked(True)
        source_buttons = QHBoxLayout()
        source_buttons.setSpacing(8)
        for button in (self.add_folder_button, self.add_files_button, self.clear_list_button):
            source_buttons.addWidget(button)
        source_buttons.addStretch(1)
        source_options = QHBoxLayout()
        source_options.setSpacing(12)
        source_options.addWidget(self.recursive_checkbox)
        source_options.addWidget(self.include_projects_checkbox)
        self.input_row.addLayout(source_buttons, 1)
        self.input_row.addLayout(source_options)
        body_layout.addLayout(self.input_row)

        # Top splitter pane: outcome filter/count pill bar + queue table + expandable gate disclosure
        self.queue_pane = QWidget()
        queue_layout = QVBoxLayout(self.queue_pane)
        queue_layout.setContentsMargins(0, 0, 0, 0)
        queue_layout.setSpacing(5)

        self.outcome_row = QHBoxLayout()
        self.outcome_row.setSpacing(6)
        filters = QHBoxLayout()
        filters.setSpacing(6)
        self.outcome_filter_group = QButtonGroup(self)
        self.outcome_filter_group.setExclusive(True)
        self.filter_all_button = self._make_filter_pill("all")
        self.filter_needs_review_button = self._make_filter_pill("needs_review", tone="warn")
        self.filter_failed_button = self._make_filter_pill("failed", tone="error")
        self.filter_all_button.setChecked(True)
        self._filter_buttons: dict[str, QPushButton] = {
            "all": self.filter_all_button,
            "needs_review": self.filter_needs_review_button,
            "failed": self.filter_failed_button,
        }
        filters.addWidget(self.filter_all_button)
        filters.addWidget(self.filter_needs_review_button)
        filters.addWidget(self.filter_failed_button)
        filters.addStretch(1)
        self.outcome_row.addLayout(filters, 1)

        self.saved_count_label = self._make_count_pill(tone="ok")
        self.skipped_count_label = self._make_count_pill()
        self.stopped_count_label = self._make_count_pill(tone="warn")
        self.stopped_count_label.hide()
        counts = QHBoxLayout()
        counts.setSpacing(6)
        counts.addWidget(self.saved_count_label)
        counts.addWidget(self.skipped_count_label)
        counts.addWidget(self.stopped_count_label)
        self.outcome_row.addLayout(counts)
        queue_layout.addLayout(self.outcome_row)

        # Queue table
        self.queue_table = QTableWidget(0, 5)
        self.queue_table.setObjectName("batchQueueTable")
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setTabKeyNavigation(False)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.setShowGrid(False)
        self.queue_table.verticalHeader().setDefaultSectionSize(32)
        self.empty_queue = QLabel()
        self.empty_queue.setObjectName("batchEmptyQueue")
        self.empty_queue.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.empty_queue.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_queue.setWordWrap(True)
        viewport_layout = QVBoxLayout(self.queue_table.viewport())
        viewport_layout.setContentsMargins(8, 0, 8, 0)
        viewport_layout.addWidget(self.empty_queue)
        self.queue_table.verticalHeader().setVisible(False)
        hdr = self.queue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.queue_table.cellDoubleClicked.connect(self._on_row_double_clicked)
        self.queue_table.itemChanged.connect(lambda *_: self._sync_controls())
        self.queue_table.itemSelectionChanged.connect(self._refresh_gate_disclosure)
        self.queue_table.installEventFilter(self)
        self.queue_table.setMinimumHeight(92)
        queue_layout.addWidget(self.queue_table, 1)

        self.filter_empty_label = QLabel()
        self.filter_empty_label.setProperty("secondary", True)
        self.filter_empty_label.setWordWrap(True)
        self.filter_empty_label.hide()
        queue_layout.addWidget(self.filter_empty_label)

        # Expandable verification gate & outcome disclosure
        self.gate_disclosure_toggle = QToolButton()
        self.gate_disclosure_toggle.setObjectName("subsectionToggle")
        self.gate_disclosure_toggle.setCheckable(True)
        self.gate_disclosure_toggle.setChecked(False)
        self.gate_disclosure_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.gate_disclosure_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.gate_disclosure_toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.gate_disclosure_toggle.toggled.connect(self._on_gate_disclosure_toggled)
        queue_layout.addWidget(self.gate_disclosure_toggle)

        self.gate_disclosure_panel = QFrame()
        self.gate_disclosure_panel.setObjectName("batchGateDisclosure")
        self.gate_disclosure_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        disc_layout = QVBoxLayout(self.gate_disclosure_panel)
        disc_layout.setContentsMargins(8, 6, 8, 6)
        disc_layout.setSpacing(4)
        self.gate_disclosure_text = QTextBrowser()
        self.gate_disclosure_text.setObjectName("batchGateDisclosureText")
        self.gate_disclosure_text.setReadOnly(True)
        self.gate_disclosure_text.setFrameShape(QFrame.Shape.NoFrame)
        self.gate_disclosure_text.setOpenLinks(False)
        self.gate_disclosure_text.setOpenExternalLinks(False)
        self.gate_disclosure_text.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.gate_disclosure_text.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        disc_layout.addWidget(self.gate_disclosure_text)
        disc_actions = QHBoxLayout()
        disc_actions.setContentsMargins(0, 0, 0, 0)
        disc_actions.addStretch(1)
        self.review_selected_button = QPushButton()
        self.review_selected_button.setProperty("compact", True)
        self.review_selected_button.setAutoDefault(False)
        self.review_selected_button.clicked.connect(self._open_selected_for_review)
        disc_actions.addWidget(self.review_selected_button)
        disc_layout.addLayout(disc_actions)
        self.gate_disclosure_panel.hide()
        self._sync_disclosure_box_height()
        queue_layout.addWidget(self.gate_disclosure_panel)

        self.main_splitter = QSplitter(Qt.Orientation.Vertical)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(self.queue_pane)

        # Settings panel inside splitter (wrapped by body_scroll for clean High-DPI scrolling)
        settings_body = QWidget()
        settings_layout = QVBoxLayout(settings_body)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(4)

        # Retouch strategy group
        self.strategy_group = QGroupBox()
        strat_form = QFormLayout(self.strategy_group)
        strat_form.setContentsMargins(6, 8, 6, 6)
        strat_form.setVerticalSpacing(7)
        strat_form.setHorizontalSpacing(8)
        strat_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        strat_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.goal_edit = QLineEdit()
        self.goal_edit.setMaxLength(2000)
        self.preset_combo = QComboBox()
        self.preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(12)
        self.preset_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._populate_presets()

        turn_row = QHBoxLayout()
        turn_row.setSpacing(7)
        self.turn_policy_combo = QComboBox()
        self.turn_policy_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.turn_policy_combo.setMinimumContentsLength(12)
        self.turn_policy_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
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
        adv_row.setSpacing(5)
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
        self.timeout_spin.setSuffix("s")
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
        cb_row.setSpacing(6)
        self.cloud_calls_label = QLabel()
        self.cloud_calls_spin = QSpinBox()
        self.cloud_calls_spin.setRange(1, 5000)
        self.cloud_calls_spin.setValue(30)
        self.cloud_usd_label = QLabel()
        self.cloud_usd_edit = QLineEdit()
        self.cloud_usd_edit.setFixedWidth(78)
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
        out_form.setContentsMargins(6, 8, 6, 6)
        out_form.setVerticalSpacing(7)
        out_form.setHorizontalSpacing(8)
        out_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        out_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        out_dir_row = QHBoxLayout()
        out_dir_row.setSpacing(7)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.textEdited.connect(self._mark_output_dir_edited)
        self.output_browse_button = QPushButton()
        self.output_browse_button.setAutoDefault(False)
        self.output_browse_button.clicked.connect(self.choose_output_dir)
        out_dir_row.addWidget(self.output_dir_edit, 1)
        out_dir_row.addWidget(self.output_browse_button)

        self.artifacts_row = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.artifacts_row.setSpacing(6)
        export_art_row = QHBoxLayout()
        export_art_row.setSpacing(8)
        self.save_export_checkbox = QCheckBox()
        self.save_export_checkbox.setChecked(True)
        self.save_project_checkbox = QCheckBox()
        self.save_project_checkbox.setChecked(True)
        self.format_combo = QComboBox()
        self.format_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.format_combo.setMinimumContentsLength(6)
        self.format_combo.addItem("JPEG", "jpeg")
        self.format_combo.addItem("16-bit TIFF", "tiff")
        fmt_idx = self.format_combo.findData("tiff" if str(initial_export_format).lower() == "tiff" else "jpeg")
        if fmt_idx >= 0:
            self.format_combo.setCurrentIndex(fmt_idx)
        self.quality_label = QLabel()
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(int(initial_export_options.jpeg_quality))
        export_art_row.addWidget(self.save_export_checkbox)
        export_art_row.addWidget(self.format_combo)
        export_art_row.addWidget(self.quality_label)
        export_art_row.addWidget(self.quality_spin)
        export_art_row.addStretch(1)
        project_art_row = QHBoxLayout()
        project_art_row.setSpacing(6)
        project_art_row.addWidget(self.save_project_checkbox)
        project_art_row.addStretch(1)
        self.artifacts_row.addLayout(export_art_row)
        self.artifacts_row.addLayout(project_art_row)

        size_row = QHBoxLayout()
        size_row.setSpacing(7)
        self.resize_combo = QComboBox()
        self.resize_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.resize_combo.setMinimumContentsLength(7)
        self.resize_combo.addItem("Original", "original")
        self.resize_combo.addItem("4096 px", "4096")
        self.resize_combo.addItem("2048 px", "2048")
        self.resize_combo.addItem("1600 px", "1600")
        self.sharpen_combo = QComboBox()
        self.sharpen_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sharpen_combo.setMinimumContentsLength(8)
        self.sharpen_combo.addItem("None", "none")
        self.sharpen_combo.addItem("Screen", "screen")
        self.sharpen_combo.addItem("Print", "print")
        sh_idx = self.sharpen_combo.findData(initial_export_options.output_sharpening)
        if sh_idx >= 0:
            self.sharpen_combo.setCurrentIndex(sh_idx)
        self.collision_combo = QComboBox()
        self.collision_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.collision_combo.setMinimumContentsLength(10)
        self.collision_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.collision_combo.addItem("Skip existing (resume)", "skip")
        self.collision_combo.addItem("Auto-suffix (never overwrite)", "suffix")
        size_row.addWidget(self.resize_combo)
        size_row.addWidget(self.sharpen_combo)
        size_row.addWidget(self.collision_combo, 1)

        self.out_dir_row_label = QLabel()
        self.artifacts_row_label = QLabel()
        self.export_opts_row_label = QLabel()
        out_form.addRow(self.out_dir_row_label, out_dir_row)
        out_form.addRow(self.artifacts_row_label, self.artifacts_row)
        out_form.addRow(self.export_opts_row_label, size_row)
        settings_layout.addWidget(self.output_group)

        self.main_splitter.addWidget(settings_body)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.setSizes([175, 320])
        body_layout.addWidget(self.main_splitter, 1)

        self.body_scroll.setWidget(body_widget)
        body_widget.setAutoFillBackground(False)
        outer.addWidget(self.body_scroll, 1)

        # Progress bar & status
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("batchProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.percentage = QLabel("0%")
        self.percentage.setProperty("secondary", True)
        self.progress_bar.valueChanged.connect(lambda _: self.percentage.setText(self.progress_bar.text()))
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        outer.addWidget(self.progress_bar)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.percentage)
        outer.addLayout(status_row)

        # Action footer
        footer = QHBoxLayout()
        footer.setSpacing(6)
        self.start_button = QPushButton()
        self.start_button.setObjectName("primaryAction")
        self.start_button.setAutoDefault(False)
        self.start_button.clicked.connect(self.start_batch)
        self.pause_button = QPushButton()
        self.pause_button.setAutoDefault(False)
        self.pause_button.clicked.connect(self.toggle_pause)
        self.pause_button.setEnabled(False)
        self.cancel_button = QPushButton()
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.cancel_batch)
        self.cancel_button.setEnabled(False)
        self.retry_failed_button = QPushButton()
        self.retry_failed_button.setAutoDefault(False)
        self.retry_failed_button.clicked.connect(self.retry_failed_items)
        self.retry_failed_button.setEnabled(False)
        self.close_button = QPushButton()
        self.close_button.setAutoDefault(False)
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

        self._setup_tab_order()
        self.refresh_connection_status()
        self.set_language(self._lang)
        self._sync_export_controls()
        self._sync_controls()

    def _clamp_initial_size(self) -> None:
        parent = self.parentWidget()
        screen = parent.screen() if parent is not None and parent.screen() is not None else self.screen()
        if screen is None:
            screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None and avail.width() > 0 and avail.height() > 0:
            min_w = min(580, avail.width())
            min_h = min(340, avail.height())
            self.setMinimumSize(min_w, min_h)
            target_w = min(940, max(min_w, avail.width() - 60), avail.width())
            target_h = min(760, max(min_h, avail.height() - 60), avail.height())
            self.resize(target_w, target_h)
        else:
            self.setMinimumSize(580, 340)
            self.resize(900, 740)

    def _make_filter_pill(self, filter_key: str, *, tone: str = "") -> QPushButton:
        btn = QPushButton()
        btn.setCheckable(True)
        btn.setAutoDefault(False)
        btn.setDefault(False)
        btn.setProperty("batchFilterPill", True)
        if tone:
            btn.setProperty("outcomeTone", tone)
        btn.setProperty("hasItems", False)
        btn.clicked.connect(lambda _=False, key=filter_key: self.set_outcome_filter(key))
        self.outcome_filter_group.addButton(btn)
        return btn

    def _make_count_pill(self, *, tone: str = "") -> QLabel:
        lbl = QLabel()
        lbl.setProperty("batchCountPill", True)
        if tone:
            lbl.setProperty("outcomeTone", tone)
        lbl.setProperty("hasItems", False)
        return lbl

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
        widget.update()

    def _setup_tab_order(self) -> None:
        order = [
            self.configure_button,
            self.add_folder_button,
            self.add_files_button,
            self.clear_list_button,
            self.recursive_checkbox,
            self.include_projects_checkbox,
            self.filter_all_button,
            self.filter_needs_review_button,
            self.filter_failed_button,
            self.queue_table,
            self.gate_disclosure_toggle,
            self.gate_disclosure_text,
            self.review_selected_button,
            self.goal_edit,
            self.preset_combo,
            self.turn_policy_combo,
            self.advanced_turn_toggle,
            self.restore_auto_button,
            self.max_turns_spin,
            self.max_trials_spin,
            self.timeout_spin,
            self.cloud_calls_spin,
            self.cloud_usd_edit,
            self.output_dir_edit,
            self.output_browse_button,
            self.save_export_checkbox,
            self.format_combo,
            self.quality_spin,
            self.save_project_checkbox,
            self.resize_combo,
            self.sharpen_combo,
            self.collision_combo,
            self.start_button,
            self.pause_button,
            self.cancel_button,
            self.retry_failed_button,
            self.close_button,
        ]
        for first, second in zip(order, order[1:]):
            QWidget.setTabOrder(first, second)

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.queue_table
            and event.type() == QEvent.Type.KeyPress
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            if self._open_selected_for_review():
                return True
        return super().eventFilter(watched, event)

    def _populate_presets(self) -> None:
        self.preset_combo.clear()
        zh = self._lang == "zh"
        self.preset_combo.addItem("无（从默认基准开始）" if zh else "None (start from default baseline)", None)
        for preset in builtin_presets():
            label = preset_display_name(preset, lang=self._lang)
            self.preset_combo.addItem(f"★ {label}", preset)
        for preset in self._user_presets:
            self.preset_combo.addItem(preset.name, preset)

    def set_user_presets(self, presets: tuple[EditPreset, ...] = ()) -> None:
        selected = self.preset_combo.currentData()
        selected_id = getattr(selected, "id", None) if selected is not None else None
        self._user_presets = tuple(presets or ())
        self.preset_combo.blockSignals(True)
        try:
            self._populate_presets()
            if selected_id is not None:
                for idx in range(self.preset_combo.count()):
                    data = self.preset_combo.itemData(idx)
                    if getattr(data, "id", None) == selected_id:
                        self.preset_combo.setCurrentIndex(idx)
                        break
        finally:
            self.preset_combo.blockSignals(False)

    def refresh_connection_status(self) -> None:
        if self._connection_summary_provider is not None:
            summary = self._connection_summary_provider()
            ready, is_cloud, protocol, desc = summary[:4]
            supports_tools = bool(summary[4]) if len(summary) >= 5 else True
            self._connection_ready = bool(ready)
            self._is_cloud = bool(is_cloud)
            self._active_protocol = str(protocol or "ollama")
            self._connection_desc = str(desc or "")
            self._supports_tools = supports_tools
        else:
            self._connection_ready = self._adapter_factory is not None
            self._is_cloud = False
            self._active_protocol = "ollama"
            self._connection_desc = ""
            self._supports_tools = True
        if not self._supports_tools and self.turn_policy_combo.currentIndex() != 0:
            self.turn_policy_combo.blockSignals(True)
            self.turn_policy_combo.setCurrentIndex(0)
            self.turn_policy_combo.blockSignals(False)
        self.cloud_budget_widget.setVisible(self._is_cloud)
        self.cloud_budget_row_label.setVisible(self._is_cloud)
        self._refresh_connection_banner()
        self._sync_controls()

    def _refresh_connection_banner(self) -> None:
        zh = self._lang == "zh"
        auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
        if not self._connection_ready:
            self.connection_banner.setText(
                "尚未配置 AI 教练。可先选择照片，开始批量修图前请连接本地 Ollama 或云端模型。"
                if zh
                else "No AI coach connection configured. Select photos now, then connect Ollama or a cloud model before starting."
            )
        elif self._is_cloud:
            self.connection_banner.setText(
                f"当前连接（云端）：{self._connection_desc} · 自适应 Auto 安全上限 {auto_cap} 轮/张 · "
                "将受下方「批次硬预算上限」保护，原片严格只读。"
                if zh
                else f"Active connection (Cloud): {self._connection_desc} · Auto cap {auto_cap} turns/photo · "
                "Protected by the batch hard budget cap below; originals are strictly read-only."
            )
        elif not self._supports_tools:
            self.connection_banner.setText(
                f"当前连接（本机 Ollama）：{self._connection_desc} · 单轮核验模式（1 轮/张，当前模型不支持工具调用）· "
                "无 API 费用，原片严格只读。"
                if zh
                else f"Active connection (Local Ollama): {self._connection_desc} · Single-turn verified mode "
                "(1 turn/photo; model has no tool calling) · Zero API charges; originals are strictly read-only."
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
            if self._connection_ready and not self._is_cloud and not self._supports_tools:
                mode_label = "单轮核验模式（1 轮/张）" if zh else "Single-turn verified (1 turn/photo)"
            else:
                mode_label = f"自动适应 Auto（上限 {auto_cap} 轮/张）" if zh else f"Auto (adaptive, up to {auto_cap} turns/photo)"
            self.turn_policy_combo.setItemText(0, mode_label)

    def set_style_memory(
        self,
        snippet: str = "",
        profile: dict[str, Any] | None = None,
        *,
        scene_style_snapshot: dict[str, Any] | None = None,
    ) -> None:
        self._style_memory_snippet = str(snippet or "")
        self._style_profile = dict(profile) if isinstance(profile, dict) else None
        self._scene_style_snapshot = dict(scene_style_snapshot) if isinstance(scene_style_snapshot, dict) else None

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        self.setWindowTitle("批量自动修图与保存" if zh else "Batch Auto-Retouch & Save")
        self.setAccessibleName(self.windowTitle())
        self.configure_button.setText("教练设置" if zh else "Coach settings")
        self.configure_button.setAccessibleName(self.configure_button.text())
        self.empty_queue.setText("选择照片或文件夹，在这里预览待处理的队列。" if zh
                                 else "Select photos or a folder to preview the queue here.")
        self.progress_bar.setAccessibleName("批量修图进度" if zh else "Batch progress")
        self.add_folder_button.setText("选择文件夹…" if zh else "Select folder…")
        self.add_folder_button.setAccessibleName(self.add_folder_button.text())
        self.add_files_button.setText("多选照片…" if zh else "Select photos…")
        self.add_files_button.setAccessibleName(self.add_files_button.text())
        self.clear_list_button.setText("清空列表" if zh else "Clear list")
        self.clear_list_button.setAccessibleName(self.clear_list_button.text())
        self.recursive_checkbox.setText("包含子文件夹" if zh else "Include subfolders")
        self.recursive_checkbox.setAccessibleName(self.recursive_checkbox.text())
        self.include_projects_checkbox.setText("包含 .photocoach" if zh else "Include .photocoach")
        self.include_projects_checkbox.setAccessibleName(
            "包含 .photocoach 无损工程" if zh else "Include .photocoach projects"
        )
        self.include_projects_checkbox.setToolTip(
            "同时扫描并包含已有的 .photocoach 无损工程文件"
            if zh
            else "Include existing .photocoach project files alongside RAW photos"
        )
        self.queue_table.setHorizontalHeaderLabels(
            ["文件（双击复查）", "类型", "状态", "轮次 / 评分", "说明"]
            if zh
            else ["File (double-click)", "Type", "Status", "Turns / Score", "Details"]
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
        self.timeout_label.setText("超时" if zh else "Timeout")
        self.timeout_spin.setAccessibleName("单张超时" if zh else "Per-photo timeout")
        self.cloud_budget_row_label.setText("云端硬预算" if zh else "Cloud hard budget")
        self.cloud_calls_label.setText("最大调用" if zh else "Max calls")
        self.cloud_calls_spin.setAccessibleName("最大总调用数" if zh else "Max total calls")
        self.cloud_usd_label.setText("美元上限" if zh else "Max USD")
        self.cloud_usd_edit.setAccessibleName("最大美元上限（可选）" if zh else "Max USD (optional)")
        self.output_group.setTitle("自动保存设置（原片严格只读）" if zh else "Auto-save settings (originals strictly read-only)")
        self.out_dir_row_label.setText("输出目录" if zh else "Output folder")
        self.output_dir_edit.setAccessibleName(self.out_dir_row_label.text())
        self.output_browse_button.setText("浏览…" if zh else "Browse…")
        self.output_browse_button.setAccessibleName("选择输出目录" if zh else "Browse output folder")
        self.artifacts_row_label.setText("文件类型" if zh else "Save as")
        self.save_export_checkbox.setText("导出成品图" if zh else "Export image")
        self.save_export_checkbox.setAccessibleName(self.save_export_checkbox.text())
        self.save_project_checkbox.setText("保存 .photocoach" if zh else "Save .photocoach")
        self.save_project_checkbox.setAccessibleName("保存 .photocoach 无损工程" if zh else "Save .photocoach project")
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
        self.review_selected_button.setText("在主画布中复查" if zh else "Open in MainWindow")
        self.review_selected_button.setAccessibleName(
            "在主画布中复查当前选中照片" if zh else "Open selected photo in MainWindow for review"
        )
        self._refresh_connection_banner()
        self._refresh_table_texts()
        self._refresh_outcome_summary()
        self._apply_outcome_filter()
        self._refresh_status_summary_text()

    def outcome_counts(self) -> dict[str, int]:
        return compute_batch_outcome_counts(len(self._items), self._results)

    @property
    def active_outcome_filter(self) -> str:
        return self._outcome_filter

    def set_outcome_filter(self, filter_key: str) -> None:
        if filter_key not in OUTCOME_FILTERS:
            raise ValueError(f"Unknown outcome filter: {filter_key!r}")
        self._outcome_filter = filter_key
        btn = self._filter_buttons[filter_key]
        if not btn.isChecked():
            btn.setChecked(True)
        self._apply_outcome_filter()

    def visible_row_indices(self) -> list[int]:
        return [
            row
            for row in range(self.queue_table.rowCount())
            if not self.queue_table.isRowHidden(row)
        ]

    def is_gate_disclosure_expanded(self) -> bool:
        return self.gate_disclosure_toggle.isChecked()

    def set_gate_disclosure_expanded(self, expanded: bool) -> None:
        self.gate_disclosure_toggle.setChecked(bool(expanded))

    def current_selected_row(self) -> int | None:
        model = self.queue_table.selectionModel()
        if model is None:
            return None
        rows = model.selectedRows()
        if not rows:
            return None
        row = rows[0].row()
        if 0 <= row < len(self._items) and not self.queue_table.isRowHidden(row):
            return row
        return None

    def _clear_table_selection(self) -> None:
        self.queue_table.blockSignals(True)
        self.queue_table.clearSelection()
        self.queue_table.setCurrentCell(-1, -1)
        model = self.queue_table.selectionModel()
        if model is not None:
            model.clearCurrentIndex()
        self.queue_table.blockSignals(False)

    def _sync_disclosure_box_height(self) -> None:
        compact = self.height() < 560
        self.queue_table.setMinimumHeight(64 if compact else 82)
        text_h = 68 if compact else 118
        panel_h = text_h + 38
        self.gate_disclosure_text.setFixedHeight(text_h)
        self.gate_disclosure_panel.setMinimumHeight(panel_h)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        direction = QBoxLayout.Direction.TopToBottom if self.width() < 730 else QBoxLayout.Direction.LeftToRight
        self.input_row.setDirection(direction)
        self.outcome_row.setDirection(direction)
        self.artifacts_row.setDirection(direction)
        self._sync_disclosure_box_height()

    def _ensure_disclosure_visible(self) -> None:
        if not self.gate_disclosure_panel.isVisible():
            return
        self.body_scroll.ensureWidgetVisible(self.gate_disclosure_panel, 0, 0)

    def _on_gate_disclosure_toggled(self, expanded: bool) -> None:
        self.gate_disclosure_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.gate_disclosure_panel.setVisible(expanded)
        self._refresh_gate_disclosure()
        if expanded:
            QTimer.singleShot(0, self, self._ensure_disclosure_visible)

    def _style_status_cell(self, row: int, status_key: str, *, text_override: str | None = None) -> None:
        cell = self.queue_table.item(row, 2)
        if cell is None:
            return
        zh = self._lang == "zh"
        label = text_override or _STATUS_LABELS.get(status_key, (status_key, status_key))[1 if zh else 0]
        cell.setText(label)
        cell.setForeground(QColor(_STATUS_COLORS.get(status_key, "#ababab")))
        font = cell.font()
        font.setBold(status_key in ("needs_review", "failed"))
        cell.setFont(font)

    def _progress_for_row(self, row: int | None) -> str | None:
        if row is None or self._current_step is None:
            return None
        index, turn, max_turns, label = self._current_step
        if not (0 <= index < len(self._active_row_indices)) or self._active_row_indices[index] != row:
            return None
        zh = self._lang == "zh"
        if not turn:
            return "正在准备照片…" if zh else "Preparing photo…"
        prefix = f"第 {turn}/{max_turns} 轮" if zh else f"Turn {turn}/{max_turns}"
        return f"{prefix} · {agent_step_label(label, zh)}"

    def _update_row_tooltips(self, row: int) -> None:
        if not (0 <= row < len(self._items)) or row >= self.queue_table.rowCount():
            return
        zh = self._lang == "zh"
        item = self._items[row]
        res = self._results.get(row)
        name_cell = self.queue_table.item(row, 0)
        status_cell = self.queue_table.item(row, 2)
        detail_cell = self.queue_table.item(row, 4)
        clean_name = _sanitize_disclosure_text(item.display_name)
        if name_cell is not None:
            tip = (
                f"{clean_name}（双击或按 Enter 在主画布中复查）"
                if zh
                else f"{clean_name} (double-click or press Enter to inspect in MainWindow)"
            )
            name_cell.setToolTip(_literal_tooltip(tip))
        _title, plain, _html = format_batch_gate_disclosure(item, res, zh=zh, progress=self._progress_for_row(row))
        safe_plain = _literal_tooltip(plain)
        if status_cell is not None:
            status_cell.setToolTip(safe_plain)
        if detail_cell is not None:
            detail_cell.setToolTip(safe_plain)

    def _refresh_outcome_summary(self) -> None:
        counts = self.outcome_counts()
        zh = self._lang == "zh"
        pills = (
            (
                self.filter_all_button,
                f"全部 ({counts['all']})" if zh else f"All ({counts['all']})",
                f"显示队列中的全部 {counts['all']} 张照片" if zh else f"Show all {counts['all']} queued photos",
                counts["all"] > 0,
            ),
            (
                self.filter_needs_review_button,
                f"待复核 ({counts['needs_review']})" if zh else f"Needs review ({counts['needs_review']})",
                (
                    f"仅筛选 {counts['needs_review']} 张未通过验证闸门的照片"
                    if zh
                    else f"Filter to {counts['needs_review']} item(s) held by verification gate"
                ),
                counts["needs_review"] > 0,
            ),
            (
                self.filter_failed_button,
                f"失败 ({counts['failed']})" if zh else f"Failed ({counts['failed']})",
                (
                    f"仅筛选 {counts['failed']} 张执行失败的照片"
                    if zh
                    else f"Filter to {counts['failed']} failed item(s)"
                ),
                counts["failed"] > 0,
            ),
        )
        for btn, label, tip, has_items in pills:
            btn.setText(label)
            btn.setAccessibleName(label)
            btn.setAccessibleDescription(tip)
            btn.setToolTip(tip)
            if bool(btn.property("hasItems")) != has_items:
                btn.setProperty("hasItems", has_items)
                self._repolish(btn)

        saved_text = f"已保存 {counts['completed']}" if zh else f"Saved {counts['completed']}"
        skipped_text = f"跳过 {counts['skipped']}" if zh else f"Skipped {counts['skipped']}"
        stopped_text = f"中止 {counts['stopped']}" if zh else f"Stopped {counts['stopped']}"
        for lbl, text, has_items in (
            (self.saved_count_label, saved_text, counts["completed"] > 0),
            (self.skipped_count_label, skipped_text, counts["skipped"] > 0),
            (self.stopped_count_label, stopped_text, counts["stopped"] > 0),
        ):
            lbl.setText(text)
            lbl.setAccessibleName(text)
            if bool(lbl.property("hasItems")) != has_items:
                lbl.setProperty("hasItems", has_items)
                self._repolish(lbl)
        self.stopped_count_label.setVisible(counts["stopped"] > 0)

    def _apply_outcome_filter(self) -> None:
        visible: list[int] = []
        for row in range(len(self._items)):
            if row >= self.queue_table.rowCount():
                break
            show = matches_outcome_filter(self._results.get(row), self._outcome_filter)
            self.queue_table.setRowHidden(row, not show)
            if show:
                visible.append(row)

        zh = self._lang == "zh"
        if self._items and not visible:
            filter_name = (
                "待复核" if self._outcome_filter == "needs_review" else "失败"
            ) if zh else (
                "Needs review" if self._outcome_filter == "needs_review" else "Failed"
            )
            self.filter_empty_label.setText(
                f"当前没有「{filter_name}」状态的照片。点击「全部」可恢复查看队列。"
                if zh
                else f"No photos match the \"{filter_name}\" filter. Choose All to inspect every queued photo."
            )
            self.filter_empty_label.show()
        else:
            self.filter_empty_label.hide()

        self.queue_table.setAccessibleDescription(
            f"当前显示 {len(visible)} / {len(self._items)} 行"
            if zh
            else f"Showing {len(visible)} of {len(self._items)} queued item(s)"
        )

        sel_model = self.queue_table.selectionModel()
        selected_rows = {idx.row() for idx in sel_model.selectedRows()} if sel_model is not None else set()
        visible_set = set(visible)
        if not any(r in visible_set for r in selected_rows):
            if visible and (selected_rows or self._outcome_filter != "all"):
                self.queue_table.blockSignals(True)
                self.queue_table.selectRow(visible[0])
                self.queue_table.blockSignals(False)
            else:
                self._clear_table_selection()
        self._refresh_gate_disclosure()

    def _refresh_gate_disclosure(self) -> None:
        zh = self._lang == "zh"
        row = self.current_selected_row()
        item = self._items[row] if row is not None and row < len(self._items) else None
        res = self._results.get(row) if row is not None else None
        title, _plain, html_body = format_batch_gate_disclosure(item, res, zh=zh, progress=self._progress_for_row(row))
        expanded = self.gate_disclosure_toggle.isChecked()
        state_desc = ("已展开" if expanded else "已收起") if zh else ("expanded" if expanded else "collapsed")
        self.gate_disclosure_toggle.setText(_escape_qt_mnemonic(title))
        self.gate_disclosure_toggle.setAccessibleName(title)
        self.gate_disclosure_toggle.setAccessibleDescription(
            f"{title}（{state_desc}）。按下空格键可展开或收起验证闸门与错误详情。"
            if zh
            else f"{title} ({state_desc}). Toggle to inspect verification gate reasons and error details."
        )
        self.gate_disclosure_text.setHtml(html_body)
        self.gate_disclosure_text.setAccessibleName(
            "验证闸门与结果详情内容" if zh else "Verification gate and outcome detail text"
        )
        self.review_selected_button.setEnabled(row is not None)

    def _open_selected_for_review(self) -> bool:
        row = self.current_selected_row()
        if row is None:
            return False
        self._on_row_double_clicked(row, 0)
        return True

    def _refresh_status_summary_text(self) -> None:
        zh = self._lang == "zh"
        if self._running:
            if self._runner is not None and self._runner.cancel_event.is_set():
                self.status_label.setText("正在取消批次…" if zh else "Cancelling batch…")
            elif self._runner is not None and self._runner.is_paused:
                if self._current_step is None:
                    self.status_label.setText("批次已暂停，点击“继续”处理剩余照片。" if zh
                                              else "Batch paused. Select Resume to continue.")
                else:
                    self.status_label.setText("已请求暂停，当前照片完成后将暂停处理。" if zh
                                              else "Pause requested. Pausing after the current photo.")
            elif self._current_step is not None:
                index = self._current_step[0]
                row = self._active_row_indices[index]
                clean_name = _sanitize_disclosure_text(self._items[row].display_name)
                self.status_label.setText(
                    f"正在处理第 {index + 1}/{len(self._active_row_indices)} 张 · {clean_name}"
                    if zh else f"Processing {index + 1}/{len(self._active_row_indices)} · {clean_name}"
                )
            return
        if self._last_summary is not None:
            summary = self._last_summary
            reason = localize_budget_reason(summary.aborted_reason, zh=zh)
            if reason == "cancelled":
                reason = "已取消" if zh else "Cancelled"
            self.status_label.setText(
                f"批次结束：完成 {summary.completed_count} · 跳过 {summary.skipped_count} · "
                f"待复核/失败 {summary.failed_or_review_count} · 共调用 {summary.total_calls} 次"
                + (f"（{reason}）" if reason else "。双击任意行可在主画布复查对比。")
                if zh
                else f"Batch finished: {summary.completed_count} saved · {summary.skipped_count} skipped · "
                f"{summary.failed_or_review_count} review/failed · {summary.total_calls} call(s)"
                + (f" ({reason})" if reason else ". Double-click any row to inspect in MainWindow.")
            )
        elif self._last_error_message:
            self.status_label.setText(
                f"批次异常中止：{self._last_error_message}" if zh else f"Batch error: {self._last_error_message}"
            )
        elif not self._results:
            self.status_label.setText(
                f"队列中有 {len(self._items)} 张照片" if zh else
                ("1 photo in the queue" if len(self._items) == 1 else f"{len(self._items)} photos in the queue")
            )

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
            for row, res in sorted(self._results.items())
            if res.status in ("needs_review", "failed", "budget_stopped", "cancelled")
        ]

    def _sync_controls(self) -> None:
        running = self._running
        self.configure_button.setEnabled(not running)
        self.empty_queue.setVisible(not self._items)
        is_custom = self.turn_policy_combo.currentData() == "custom"
        tools_ok = bool(self._supports_tools)
        for w in (
            self.add_folder_button,
            self.add_files_button,
            self.recursive_checkbox,
            self.include_projects_checkbox,
            self.goal_edit,
            self.preset_combo,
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
        self.clear_list_button.setEnabled(not running and bool(self._items))
        self.turn_policy_combo.setEnabled((not running) and tools_ok)
        self.max_turns_spin.setEnabled((not running) and tools_ok and is_custom)
        self.max_trials_spin.setEnabled((not running) and tools_ok and is_custom)
        self.timeout_spin.setEnabled(not running)
        self.restore_auto_button.setEnabled((not running) and tools_ok and is_custom)
        has_selected = bool(self.selected_row_indices())
        has_output = bool(self.output_dir_edit.text().strip()) and (
            self.save_export_checkbox.isChecked() or self.save_project_checkbox.isChecked()
        )
        self.start_button.setEnabled((not running) and self._connection_ready and has_selected and has_output)
        cancelling = self._runner is not None and self._runner.cancel_event.is_set()
        self.pause_button.setEnabled(running and not cancelling)
        self.cancel_button.setEnabled(running and not cancelling)
        self.retry_failed_button.setEnabled((not running) and self._connection_ready and bool(self._failed_row_indices()) and has_output)

    def set_items(self, items: list[BatchItemInput], *, source_folder: Path | None = None) -> None:
        self._items = list(items)
        self._results.clear()
        self._active_row_indices = []
        self._current_step = None
        self._last_summary = None
        self._last_error_message = ""
        self._source_folder = source_folder
        self._outcome_filter = "all"
        if not self.filter_all_button.isChecked():
            self.filter_all_button.setChecked(True)
        self.queue_table.blockSignals(True)
        self.queue_table.setRowCount(len(self._items))
        zh = self._lang == "zh"
        for row, item in enumerate(self._items):
            name_cell = QTableWidgetItem(_sanitize_disclosure_text(item.display_name) or "photo")
            name_cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            name_cell.setCheckState(Qt.CheckState.Checked)
            type_cell = QTableWidgetItem("工程" if (zh and item.kind == "project") else ("RAW" if item.kind == "raw" else "Project"))
            status_cell = QTableWidgetItem()
            turns_cell = QTableWidgetItem("—")
            detail_cell = QTableWidgetItem("")
            self.queue_table.setItem(row, 0, name_cell)
            self.queue_table.setItem(row, 1, type_cell)
            self.queue_table.setItem(row, 2, status_cell)
            self.queue_table.setItem(row, 3, turns_cell)
            self.queue_table.setItem(row, 4, detail_cell)
            self._style_status_cell(row, "pending")
            self._update_row_tooltips(row)
        self.queue_table.blockSignals(False)
        self._clear_table_selection()
        if self._items and not self._output_dir_user_edited:
            self.output_dir_edit.setText(str(default_batch_output_dir(self._items, folder=source_folder)))
        if self._is_cloud and self._items:
            auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
            self.cloud_calls_spin.setValue(max(5, min(500, len(self._items) * auto_cap)))
        self.progress_bar.setRange(0, max(1, len(self._items)))
        self.progress_bar.setValue(0)
        self._refresh_status_summary_text()
        self._refresh_outcome_summary()
        self._apply_outcome_filter()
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
            key = res.status if res is not None else "pending"
            self._style_status_cell(row, key)
            self._update_row_tooltips(row)
        if self._running and self._current_step is not None:
            self._on_turn_progress(*self._current_step)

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
        turn_policy = str(self.turn_policy_combo.currentData() or "auto") if self._supports_tools else "auto"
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
            custom_max_turns=int(self.max_turns_spin.value()) if (self._supports_tools and turn_policy == "custom") else None,
            custom_max_trials=int(self.max_trials_spin.value()) if (self._supports_tools and turn_policy == "custom") else None,
            per_photo_timeout_seconds=float(self.timeout_spin.value()),
            cloud_max_calls=int(self.cloud_calls_spin.value()) if self._is_cloud else None,
            cloud_max_usd=cloud_usd,
            cloud_reserve_usd=cloud_reserve,
        )

    def _confirm_batch_start(self, count: int, config: BatchConfig) -> bool:
        zh = self._lang == "zh"
        auto_cap = auto_turn_limit_for_protocol(self._active_protocol)
        if not self._is_cloud and not self._supports_tools:
            turns_desc = (
                "单轮核验模式（1 轮/张，不支持多轮工具调用）"
                if zh
                else "Single-turn verified mode (1 turn/photo; no multi-turn tools)"
            )
        else:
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
                else f"Cloud hard budget: max {config.cloud_max_calls} calls{usd_txt} (completed outputs are preserved)."
            )
            if config.turn_policy == "auto" or (config.custom_max_turns or 1) > 1:
                budget_line += " " + agent_retry_notice(self._lang)
                budget_line += " 重试计入总调用次数。" if zh else " Retries count toward this limit."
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
        if not self._is_cloud and self._inference_lock is not None and self._inference_lock.locked():
            zh = self._lang == "zh"
            QMessageBox.warning(
                self,
                self.windowTitle(),
                "另一个本地 AI 任务正在运行，请等待其完成后再启动批量修图。"
                if zh
                else "Another local AI operation is still running. Wait for it to finish before starting a batch.",
            )
            return False
        try:
            adapter, api_cfg = self._adapter_factory()
            # Start and Retry share this boundary. A live opt-out must also suppress static fallbacks.
            if self._style_snapshot_provider is not None:
                snippet, profile, snapshot = "", None, self._style_snapshot_provider()
            else:
                snippet, profile, snapshot = self._style_memory_snippet, self._style_profile, self._scene_style_snapshot
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return False

        prep_fn = (
            self._runtime_preparer_factory(api_cfg)
            if self._runtime_preparer_factory is not None
            else None
        )
        lock_obj = self._inference_lock if getattr(api_cfg, "protocol", "") == "ollama" else None
        self._active_row_indices = indices
        self._current_step = None
        selected_items = [self._items[row] for row in indices]
        self._last_output_dir = config.output_dir
        self._runner = BatchRetouchRunner(
            selected_items,
            config,
            adapter,
            playbook=self._playbook,
            style_memory_snippet=snippet,
            style_profile=profile,
            scene_style_snapshot=snapshot,
            user_presets=self._user_presets,
            prepare_runtime=prep_fn,
            inference_lock=lock_obj,
        )
        self._worker = _BatchWorker(self._runner)
        self._worker.signals.itemStarted.connect(self._on_item_started)
        self._worker.signals.turnProgress.connect(self._on_turn_progress)
        self._worker.signals.itemFinished.connect(self._on_item_finished)
        self._worker.signals.batchFinished.connect(self._on_batch_finished)
        self._worker.signals.batchError.connect(self._on_batch_error)

        self._running = True
        self._last_summary = None
        self._last_error_message = ""
        self._outcome_filter = "all"
        if not self.filter_all_button.isChecked():
            self.filter_all_button.setChecked(True)
        self.progress_bar.setRange(0, max(1, len(indices)))
        self.progress_bar.setValue(0)
        zh = self._lang == "zh"
        for row in indices:
            self._results.pop(row, None)
            self._style_status_cell(row, "pending")
            self.queue_table.item(row, 3).setText("—")
            self.queue_table.item(row, 4).setText("")
            self._update_row_tooltips(row)
        self.status_label.setText(
            f"正在启动批量修图（0/{len(indices)}）…" if zh else f"Starting batch retouch (0/{len(indices)})…"
        )
        self.pause_button.setText("暂停" if zh else "Pause")
        self._refresh_outcome_summary()
        self._apply_outcome_filter()
        self._sync_controls()
        self._pool.start(self._worker)
        return True

    def retry_failed_items(self) -> bool:
        failed = self._failed_row_indices()
        if not failed:
            return False
        return self.start_batch(row_indices=failed)

    def toggle_pause(self) -> None:
        if self._runner is None or not self._running or self._runner.cancel_event.is_set():
            return
        zh = self._lang == "zh"
        if self._runner.is_paused:
            self._runner.resume()
            self.pause_button.setText("暂停" if zh else "Pause")
            self.status_label.setText("已继续批量修图…" if zh else "Resumed batch retouching…")
        else:
            self._runner.pause()
            self.pause_button.setText("继续" if zh else "Resume")
        self.pause_button.setAccessibleName(self.pause_button.text())
        self._refresh_status_summary_text()

    def cancel_batch(self) -> None:
        if self._runner is None or not self._running:
            return
        self._runner.cancel()
        self._sync_controls()
        self._refresh_status_summary_text()

    def _on_item_started(self, batch_idx: int) -> None:
        if not (0 <= batch_idx < len(self._active_row_indices)):
            return
        row = self._active_row_indices[batch_idx]
        if not (0 <= row < len(self._items)) or row >= self.queue_table.rowCount():
            return
        self._on_turn_progress(batch_idx, 0, 0, "")
        if not self.queue_table.isRowHidden(row):
            self.queue_table.selectRow(row)
        if self.current_selected_row() == row and self.is_gate_disclosure_expanded():
            self._refresh_gate_disclosure()

    def _on_turn_progress(self, batch_idx: int, turn: int, max_turns: int, label: str) -> None:
        if not self._running or not (0 <= batch_idx < len(self._active_row_indices)):
            return
        row = self._active_row_indices[batch_idx]
        if not (0 <= row < len(self._items)) or row >= self.queue_table.rowCount() or row in self._results:
            return
        self._current_step = (batch_idx, turn, max_turns, label)
        zh = self._lang == "zh"
        self._refresh_status_summary_text()
        if not turn:
            self._style_status_cell(row, "running")
            self._update_row_tooltips(row)
            return
        self._style_status_cell(
            row,
            "running",
            text_override=f"处理中 · 第 {turn}/{max_turns} 轮" if zh else f"Running · Turn {turn}/{max_turns}",
        )
        turns_cell = self.queue_table.item(row, 3)
        if turns_cell is not None:
            turns_cell.setText(f"{turn}/{max_turns}")
        if label:
            detail_cell = self.queue_table.item(row, 4)
            if detail_cell is not None:
                detail_cell.setText(_sanitize_disclosure_text(agent_step_label(label, zh)))
            self._update_row_tooltips(row)
        if self.current_selected_row() == row:
            self._refresh_gate_disclosure()

    def _on_item_finished(self, batch_idx: int, result: BatchItemResult) -> None:
        if not (0 <= batch_idx < len(self._active_row_indices)):
            return
        row = self._active_row_indices[batch_idx]
        if not (0 <= row < len(self._items)) or row >= self.queue_table.rowCount():
            return
        self._current_step = None
        self._results[row] = result
        self._style_status_cell(row, result.status)
        score_str = f" · {result.score:.1f}" if result.score is not None else ""
        turns_str = f"{result.turns_used}{score_str}" if result.turns_used else "—"
        turns_cell = self.queue_table.item(row, 3)
        if turns_cell is not None:
            turns_cell.setText(turns_str)
        detail_cell = self.queue_table.item(row, 4)
        if detail_cell is not None:
            detail_cell.setText(_sanitize_disclosure_text(result.error or result.summary))
        self._update_row_tooltips(row)
        self.progress_bar.setValue(batch_idx + 1)
        self._refresh_status_summary_text()
        self._refresh_outcome_summary()
        self._apply_outcome_filter()

    def _on_batch_finished(self, summary: BatchRunSummary) -> None:
        self._last_summary = summary
        self._last_error_message = ""
        self._finish_batch()

    def _on_batch_error(self, message: str) -> None:
        self._last_summary = None
        self._last_error_message = sanitize_batch_text(message) or "Batch processing failed."
        # An unexpected worker exit never emits itemFinished for the active photo.
        # Keep earlier results and leave untouched rows available for a later run.
        if self._current_step is not None:
            index, turn, _, _ = self._current_step
            item = self._items[self._active_row_indices[index]]
            self._on_item_finished(index, BatchItemResult(
                item.source_path, item.kind, "failed", turns_used=turn, error=self._last_error_message,
            ))
        self._finish_batch()

    def _finish_batch(self) -> None:
        self._current_step = None
        self._running = False
        self._runner = None
        self._worker = None
        self.pause_button.setText("暂停" if self._lang == "zh" else "Pause")
        self.pause_button.setAccessibleName(self.pause_button.text())
        self._refresh_status_summary_text()
        self._refresh_outcome_summary()
        self._apply_outcome_filter()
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
