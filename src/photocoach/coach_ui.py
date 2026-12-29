"""Local connection settings and explicit preview disclosure before sending."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, InvalidOperation
from functools import lru_cache, partial
import json
import threading
from types import SimpleNamespace
from typing import Callable
from urllib.parse import urlsplit

from PySide6.QtCore import Qt, QObject, QRectF, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QColorSpace, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QScrollArea,
    QSizePolicy, QSpinBox, QTextEdit, QVBoxLayout, QWidget, QPushButton)

from .api_coach import (ApiConfig, ApiCoach, ApiError, request_context, request_endpoint,
                        COACH_INSTRUCTIONS, TRANSPORT_STAGES,
                        GEMINI_ENDPOINT, check_gemini_model, ModelCheckError, ModelCheckResult,
                        GeminiModelsConfig, ProviderModelsConfig, GeminiModelsPage, list_gemini_models)
from .budget import BudgetExceeded, SessionBudget
from .i18n import agent_retry_notice, get_language, localize_budget_reason, tr
from .text_probe import build_text_probe_payload
from .settings import (ApiSettings, SettingsStore, SettingsError, credential_target,
                       resolve_api_key, resolve_key_source)
from .credentials import CredentialError, default_credential_store
from .platform_support import credential_store_name, device_label
from .model_catalog import CatalogError
from .connections import (Connection, ConnectionBook, ConnectionStore, infer_provider,
                          connection_from_settings, settings_for)


_TRANSPORT_STAGES_ZH = {
    "connecting": "连接接口服务器",
    "sending": "发送请求数据",
    "waiting": "等待响应头",
    "receiving": "读取响应体",
    "local_preparing": "准备本地引擎和模型",
    "local_running": "加载本地模型并分析照片",
}


def transport_stage_label(stage: str, *, zh: bool) -> str:
    if zh:
        return _TRANSPORT_STAGES_ZH.get(stage, stage)
    label = TRANSPORT_STAGES.get(stage, stage)
    return label[:1].upper() + label[1:]


def format_model_check_result(result: ModelCheckResult) -> str:
    """Format model metadata probe result in the active UI language."""
    if get_language() != "zh":
        return result.text()
    if result.supports_generation:
        return (
            "模型查询成功（HTTP 200）；元数据声明支持 generateContent。"
            "这仅验证了模型元数据请求，不代表生成配额、图像/结构化输出兼容或教练分析一定成功。"
            "未发送照片或生成请求。"
        )
    return (
        "模型查询成功（HTTP 200），但元数据未声明支持 generateContent。"
        "发送照片前请先选择支持该能力的模型；未发送生成请求。"
    )


def format_ui_error(error: BaseException, *, zh: bool | None = None) -> str:
    """Format sanitized backend/validation exceptions cleanly in EN or ZH."""
    use_zh = (get_language() == "zh") if zh is None else bool(zh)
    if isinstance(error, BudgetExceeded):
        return localize_budget_reason(str(error), zh=use_zh)
    if not use_zh:
        return str(error)
    if isinstance(error, ModelCheckError):
        zh_msgs = {
            "configuration": "请检查所选协议、模型接口地址与 API 密钥。",
            "model": "请输入准确的 Gemini 模型 ID。",
            "authentication": "服务商拒绝了身份验证或访问权限，请检查 API 密钥及项目限制。",
            "rate_limit": "模型查询触发了服务商限流，请稍后再手动重试。",
            "unavailable": "服务商暂不可用，无法查询模型。",
            "http_error": "服务商拒绝了模型查询请求，请检查密钥与模型 ID。",
            "invalid_response": "服务商返回了异常的模型元数据格式。",
            "busy": "上一次连接仍在关闭中，请稍候再试。",
            "cancelled": "已取消模型校验。",
            "timeout": "模型校验超时。",
            "connection": "模型校验过程中安全连接失败。",
        }
        msg = zh_msgs.get(error.code, zh_msgs["connection"])
        if error.http_status == 404:
            msg = "未找到该模型或当前密钥无权访问，请检查模型 ID。"
        if error.http_status is not None:
            msg = f"HTTP {error.http_status}：{msg}"
        return msg + " 未发送照片、编辑数据或生成请求，程序不自动重试。"
    if isinstance(error, ApiError):
        zh_msgs = {
            "configuration": "请检查 API 接口地址、模型、密钥与请求设置。",
            "model": "请输入服务商提供的准确模型 ID，不要填写密钥名称或带空格的显示名。",
            "input": "所选预览图或编辑上下文无效，请重新渲染后再试。",
            "cancelled": "已取消分析；若请求已发出，服务商仍可能计费。",
            "timeout": "分析请求超时，服务商仍可能计费。",
            "authentication": "服务商拒绝了身份验证，请检查 API 密钥与账户权限。",
            "rate_limit": "请求触发了服务商使用量或速率限制。",
            "unavailable": "服务商暂不可用。",
            "http_error": "服务商拒绝了请求，请检查接口地址与模型兼容性。",
            "connection": "安全连接失败，请检查网络与接口地址。",
            "local_connection": "无法连接本机 127.0.0.1 上的 Ollama 服务，请检查本地引擎及端口。",
            "busy": "上一次连接仍在关闭中，请稍候再发起分析。",
            "invalid_response": "服务商返回了不完整或无效的结构化反馈。",
            "output_limit": "在输出完整反馈前已达到输出 Token 上限；请调高上限或更换模型后手动重试。",
        }
        msg = zh_msgs.get(error.code, zh_msgs["connection"])
        if error.transport_stage and error.code in ("timeout", "connection", "cancelled"):
            action = {"timeout": "分析超时", "connection": "连接失败", "cancelled": "已取消分析"}[error.code]
            stage = transport_stage_label(error.transport_stage, zh=True)
            msg = f"{action}（阶段：{stage}）。"
            if error.elapsed_seconds is not None and error.timeout_seconds is not None:
                msg += f" 已用时 {error.elapsed_seconds:.1f}s（总超时上限 {error.timeout_seconds:g}s）。"
            if error.transport_stage == "connecting":
                msg += " 分析请求尚未发出，请检查至 API 主机的直连网络。"
            elif error.transport_stage == "sending":
                msg += " 请求可能已部分发出，服务商处理与计费状态未知。"
            elif error.transport_stage == "waiting":
                msg += " 本地已上传完成，但未收到 HTTP 响应头，服务商处理与计费状态未知。"
            else:
                msg += " 已收到 HTTP 响应头，但未接收完完整反馈，仍可能产生费用。"
        if error.http_status == 400:
            msg = "服务商拒绝了请求参数，请检查所选接口协议与模型选项。"
        elif error.http_status == 404:
            msg = "未找到该模型或接口地址（或当前账户无权限），请核对模型 ID 与地址。"
        if error.http_status is not None:
            msg = f"HTTP {error.http_status}：{msg}"
        if error.local_detail:
            msg += f" 详情：{error.local_detail}"
        return msg
    if isinstance(error, SettingsError):
        return {
            "invalid": "保存的连接设置无效或版本不受支持，请重新配置连接。",
            "location": "本地设置目录不可用，仍可在当前会话中临时使用连接设置。",
            "read": "无法读取连接设置，请在当前会话中重新配置连接。",
            "save": "连接设置保存失败，原有设置未被主动清除。",
            "clear": "无法移除已保存的连接设置。",
        }.get(error.code, "保存的连接设置无效或版本不受支持，请重新配置连接。")
    if isinstance(error, CredentialError):
        store_zh = credential_store_name()[1]
        return {
            "unavailable": f"{store_zh}不可用，请仅在当前会话中使用密钥。",
            "target": "保存密钥的目标地址无效。",
            "key": "请输入不含空格且为可打印 ASCII 字符的非空 API 密钥。",
            "too_long": f"此 API 密钥过长，无法存入{store_zh}，请仅在当前会话中使用。",
            "read": f"无法从{store_zh}读取已保存的 API 密钥。",
            "write": f"无法将 API 密钥保存至{store_zh}。",
            "delete": f"无法从{store_zh}删除已保存的 API 密钥。",
            "invalid": "已保存的 API 密钥无效，请更换或删除它。",
        }.get(error.code, f"{store_zh}不可用，请仅在当前会话中使用密钥。")
    if isinstance(error, CatalogError):
        return "模型缓存保存失败；原有缓存已保留，已加载的模型在当前会话中仍可使用。"
    raw = str(error)
    budget_map = {
        "Unknown budget setting": "包含未知的预算设置字段。",
        "A dollar cap requires a positive per-call reservation": "设置美元预算上限时必须同时配置大于 0 的单次预留金额。",
        "Provide both input and output prices, or leave both unknown": "请同时填写输入与输出单价，或同时留空表示未知。",
    }
    if raw in budget_map:
        return budget_map[raw]
    if "must be a finite dollar amount" in raw:
        return "金额配置必须为有限的数字。"
    if "must be positive and finite" in raw:
        return "单次预留金额必须为大于 0 的有限数字。"
    if "must be nonnegative and finite" in raw:
        return "费用金额必须为非负有限数字。"
    if "must be a nonnegative integer" in raw:
        return "会话请求上限必须为非负整数。"
    if isinstance(error, InvalidOperation):
        return "请输入有效的数字格式。"
    return raw


class _CheckSignals(QObject):
    done = Signal(object, object)


class _ModelCheckWorker(QRunnable):
    def __init__(self, config, api_key, cancel, page_token=None):
        super().__init__()
        self.config, self.api_key, self.cancel = config, api_key, cancel
        self.page_token = page_token
        self.signals = _CheckSignals()

    def run(self):
        result, error = None, None
        try:
            if hasattr(self.config, "protocol") and self.config.protocol != "gemini":
                from .api_coach import list_openai_models
                result = list_openai_models(self.config.endpoint, self.api_key, self.cancel, protocol=self.config.protocol)
            elif self.page_token is None:
                result = check_gemini_model(self.config, self.api_key, self.cancel)
            else:
                result = list_gemini_models(self.config, self.api_key, self.cancel, self.page_token)
        except ModelCheckError as failure:
            error = failure
        except Exception:
            error = ModelCheckError(ApiError("connection"))
        finally:
            self.api_key = ""
        self.signals.done.emit(result, error)


def _set_tab_chain(widgets) -> None:
    """Enforce deterministic visual Tab order across a sequence of widgets."""
    ordered = [w for w in widgets if w is not None]
    for first, second in zip(ordered, ordered[1:]):
        QWidget.setTabOrder(first, second)


class ApiSettingsDialog(QDialog):
    def __init__(self, parent, previous: ApiSettings | None, budget: SessionBudget,
                 *, settings_store=None, credentials=None, connection_book=None, session_only_ids=()):
        super().__init__(parent)
        self.credentials = credentials if credentials is not None else default_credential_store()
        self.settings_store = settings_store
        self._storage_unavailable = False
        self.connection_store = None
        if isinstance(self.settings_store, ConnectionStore):
            self.connection_store = self.settings_store
        elif self.settings_store is not None:
            self.connection_store = ConnectionStore(self.settings_store.path)
        else:
            try:
                self.connection_store = ConnectionStore()
                self.settings_store = SettingsStore(self.connection_store.path)
            except SettingsError:
                self._storage_unavailable = True

        self.connection_book = None
        if self.connection_store is not None:
            try:
                self.connection_book = self.connection_store.load()
            except SettingsError:
                self.connection_book = None
        if connection_book is not None:
            self.connection_book = connection_book
        self._session_only_ids = set(session_only_ids)
        if self.connection_book is None:
            self.connection_book = ConnectionBook()
        if previous is not None:
            existing = next((c for c in self.connection_book.connections
                             if c.credential_target == credential_target(previous.config)), None)
            prev_conn = connection_from_settings(previous, connection_id=existing.id if existing else None)
            if existing:
                prev_conn = replace(prev_conn, favorites=existing.favorites, recent=existing.recent)
            self.connection_book = self.connection_book.with_connection(prev_conn, activate=True)
            if not previous.remember_settings:
                self._session_only_ids.add(prev_conn.id)
        self._delete_target = None
        self._catalog = {}
        self._next_models_page = ""
        self._seen_models_pages = set()
        self.setObjectName("apiSettingsDialog")
        self.setWindowTitle(tr("AI connection settings", "AI 连接与接口设置"))
        self.setAccessibleName(self.windowTitle())
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(min(700, max(400, available.width() - 40)), min(660, max(300, available.height() - 60)))
        else:
            self.resize(700, 660)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        store_en, store_zh = credential_store_name()
        device_en, _device_zh = device_label()
        self._store_names = (store_en, store_zh)
        note = QLabel(tr(
            f"Save your connection for next time. API keys can be kept in {store_en} on {device_en}. Saving or restoring settings sends no network requests.",
            f"保存本次连接配置以便下次使用；API 密钥可安全存入本机{store_zh}。保存或恢复设置均不会发送任何网络请求。",
        ))
        note.setWordWrap(True)
        note.setObjectName("connectionNote")
        layout.addWidget(note)
        scroll = QScrollArea()
        self.settings_scroll = scroll
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(0, 2, 8, 2)
        form.setVerticalSpacing(8)
        form.setHorizontalSpacing(12)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.settings_form = form
        config = previous.config if previous else SimpleNamespace(**{
            name: definition.default for name, definition in ApiConfig.__dataclass_fields__.items()})
        # Session limits/reservations belong to the live ledger, not a provider preset.
        values = dict(previous.budget_settings) if previous else {name: getattr(budget, name) for name in SessionBudget._FIELDS}
        if previous is None:
            values.update(input_usd_per_million=None, output_usd_per_million=None)
        self.protocol = QComboBox()
        self.protocol.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.protocol.setMinimumContentsLength(12)
        self.protocol.setAccessibleName(tr("Provider and API protocol", "服务商与接口协议"))
        self.protocol.addItem(tr("OpenAI · Responses API", "OpenAI · Responses 接口"), "responses")
        self.protocol.addItem(tr("Compatible provider · Chat Completions", "兼容服务商 · Chat Completions 接口"), "chat_completions")
        self.protocol.addItem(tr("Google Gemini · native API", "Google Gemini · 原生接口"), "gemini")
        self.protocol.setCurrentIndex(max(0, self.protocol.findData(config.protocol)))
        form.addRow(tr("Provider / API", "服务商 / 协议"), self.protocol)
        self.endpoint = QLineEdit(config.endpoint)
        self.endpoint.setAccessibleName(tr("API endpoint URL", "接口地址 URL"))
        self.model = QLineEdit(config.model)
        self.model.setAccessibleName(tr("Model ID", "模型 ID"))
        self.model.setPlaceholderText(tr("Enter the model ID from your provider", "输入服务商提供的准确模型 ID"))
        self.model.setToolTip(tr("Use the exact model ID, not the API key's display name.", "请填写准确的模型 ID，而非 API 密钥的显示名称。"))
        form.addRow(tr("Model", "模型"), self.model)
        self.catalog_controls = QWidget()
        catalog_layout = QVBoxLayout(self.catalog_controls)
        catalog_layout.setContentsMargins(0, 0, 0, 0)
        catalog_actions = QHBoxLayout()
        self.load_models_button = QPushButton(tr("Refresh models", "刷新模型列表"))
        self.load_models_button.setAccessibleName(tr("Refresh available models", "刷新可用模型列表"))
        self.more_models_button = QPushButton(tr("Load more", "加载更多"))
        self.more_models_button.setAccessibleName(tr("Load more models", "加载更多模型"))
        self.more_models_button.hide()
        catalog_actions.addWidget(self.load_models_button)
        catalog_actions.addWidget(self.more_models_button)
        catalog_layout.addLayout(catalog_actions)
        self.model_choices = QComboBox()
        self.model_choices.setEditable(False)
        self.model_choices.setMaxVisibleItems(14)
        self.model_choices.setAccessibleName(tr("Listed models", "已列出的模型"))


        self.model_choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_choices.setMinimumContentsLength(15)
        self.model_choices.addItem(tr("Choose a listed model…", "选择已列出的模型…"), None)
        self.model_choices.setEnabled(False)
        catalog_layout.addWidget(self.model_choices)
        self.models_status = QLabel(tr(
            "Load model metadata using the selected key. No photos or generation request; 15-second limit. You can also enter an ID above.",
            "使用所选密钥拉取模型元数据（不发送照片或生成请求，最长等待 15 秒）；也可以直接在上方手动输入模型 ID。",
        ))
        self.models_status.setTextFormat(Qt.TextFormat.PlainText)
        self.models_status.setProperty("secondary", True)
        self.models_status.setWordWrap(True)
        catalog_layout.addWidget(self.models_status)
        form.addRow(self.catalog_controls)
        self.catalog_controls.setVisible(True)
        self.connection_issue = QLabel()
        self.connection_issue.setWordWrap(True)
        self.connection_issue.setTextFormat(Qt.TextFormat.PlainText)
        self.connection_issue.setStyleSheet("color:#f2bf80;")
        form.addRow(self.connection_issue)
        self.key_source = QComboBox()
        self.key_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.key_source.setMinimumContentsLength(12)
        self.key_source.setAccessibleName(tr("Key source", "密钥来源"))
        self.key_source.addItem(tr("Enter a key", "输入会话密钥"), "session")
        self.key_source.addItem(tr(f"Use saved key on {device_en}", "使用本机已保存的密钥"), "saved")
        self.key_source.addItem(tr("Use environment variable", "使用环境变量"), "environment")
        self.key_source.setCurrentIndex(max(0, self.key_source.findData(previous.key_source if previous else "session")))
        form.addRow(tr("Key source", "密钥来源"), self.key_source)
        self.key = QLineEdit(previous.api_key if previous and previous.key_source == "session" else "")
        self.key.setAccessibleName(tr("API key", "API 密钥"))
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText(tr("Paste your API key here", "在此粘贴 API 密钥"))
        form.addRow(tr("API key", "API 密钥"), self.key)
        self.environment = QLineEdit(previous.key_environment if previous else "PHOTOCOACH_API_KEY")
        self.environment.setAccessibleName(tr("Key environment variable", "密钥环境变量名"))
        form.addRow(tr("Key environment variable", "密钥环境变量名"), self.environment)
        self.remember_settings = QCheckBox(tr(f"Remember connection settings on {device_en}", "在本机记住连接设置"))
        self.remember_settings.setAccessibleName(tr(f"Remember connection settings on {device_en}", "在本机记住连接设置"))
        self.remember_settings.setChecked(previous.remember_settings if previous else True)
        self.remember_key = QCheckBox(tr(f"Remember API key on {device_en}", "在本机记住 API 密钥"))
        self.remember_key.setAccessibleName(tr(f"Remember API key on {device_en}", "在本机记住 API 密钥"))
        self.remember_key.setToolTip(tr(
            f"Stores this key in {store_en} for this user account and API destination. It is never saved in settings.json or photo projects.",
            f"将密钥存入当前用户账户的{store_zh}并绑定接口地址，绝不写入 settings.json 或照片工程文件。",
        ))
        form.addRow(self.remember_settings)
        form.addRow(self.remember_key)
        key_actions = QHBoxLayout()
        self.replace_key_button = QPushButton(tr("Replace key", "更换密钥"))
        self.replace_key_button.setAccessibleName(tr("Replace saved or session key", "更换密钥"))
        self.delete_key_button = QPushButton(tr("Delete saved key", "删除已保存密钥"))
        self.delete_key_button.setAccessibleName(tr("Delete saved key", "删除已保存密钥"))
        key_actions.addWidget(self.replace_key_button)
        key_actions.addWidget(self.delete_key_button)
        form.addRow(key_actions)
        self.storage_status = QLabel()
        self.storage_status.setProperty("secondary", True)
        self.storage_status.setWordWrap(True)
        self.storage_status.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(self.storage_status)
        self._check_worker = None
        self._check_cancel = None
        self._metadata_checks = 0
        self.model_check_button = QPushButton(tr("Check key && model · no photos", "校验密钥与模型（不发照片）"))
        self.model_check_button.setAccessibleName(tr("Check key and model without photos", "校验密钥与模型"))
        self.model_check_button.clicked.connect(self.check_model)
        self.model_check_status = QLabel(tr(
            "Sends your key to Google's model metadata endpoint only. No photo, editing data or content generation. It does not use an analysis attempt. Maximum wait: 15 seconds.",
            "仅向 Google 模型元数据接口验证密钥与模型，不发送照片、编辑数据或生成请求，不消耗分析次数，最长等待 15 秒。",
        ))
        self.model_check_status.setTextFormat(Qt.TextFormat.PlainText)
        self.model_check_status.setWordWrap(True)
        self.model_check_button.setVisible(config.protocol == "gemini")
        self.model_check_status.setVisible(config.protocol == "gemini")
        self.calls = QSpinBox()
        self.calls.setAccessibleName(tr("Session API attempt limit", "当前会话 API 请求上限"))
        self.calls.setRange(0, 10000)
        self.calls.setValue(values.get("call_limit", budget.call_limit))
        self.calls.setToolTip(tr(
            "Maximum text tests and photo requests in this app session, including failed attempts. Changing settings keeps the used count.",
            "当前应用会话允许的文本测试与照片请求总上限（含失败尝试）；修改设置不会清零已用次数。",
        ))
        form.addRow(tr("Session API attempt limit", "当前会话 API 请求上限"), self.calls)
        self.connection_details_button = QPushButton(tr("Show connection details", "显示连接详情"))
        self.connection_details_button.setAccessibleName(tr("Toggle connection details", "展开或收起连接详情"))
        self.connection_details_button.setCheckable(True)
        form.addRow(self.connection_details_button)
        self.connection_details = QWidget()
        connection_form = QFormLayout(self.connection_details)
        connection_form.setContentsMargins(0, 0, 0, 0)
        connection_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        connection_form.addRow(tr("HTTPS endpoint / Gemini models base", "HTTPS 接口地址 / Gemini 模型基址"), self.endpoint)
        self.timeout = QSpinBox()
        self.timeout.setAccessibleName(tr("Request timeout in seconds", "请求超时秒数"))
        self.timeout.setRange(5, 120)
        self.timeout.setValue(int(config.timeout_seconds))
        self.timeout.setToolTip(tr(
            "Time allowed for connection, upload and response on each attempt. Changes apply to future requests.",
            "每次请求的连接、上传与等待响应总时限。修改后仅对后续请求生效。",
        ))
        connection_form.addRow(tr("Timeout · seconds", "超时时间（秒）"), self.timeout)
        self.output_tokens = QSpinBox()
        self.output_tokens.setAccessibleName(tr("Maximum output tokens", "最大输出 Token 数"))
        self.output_tokens.setRange(0 if config.protocol == "ollama" else 256, 65536)
        self.output_tokens.setSpecialValueText(tr("Unlimited", "不限"))
        self.output_tokens.setValue(config.max_output_tokens)
        connection_form.addRow(tr("Maximum output tokens", "最大输出 Token 数"), self.output_tokens)
        connection_form.addRow(self.model_check_button)
        connection_form.addRow(self.model_check_status)
        form.addRow(self.connection_details)
        self.connection_details.hide()
        self.connection_details_button.toggled.connect(self._toggle_connection_details)
        self.advanced_button = QPushButton(tr("Show advanced cost settings", "显示高级费用设置"))
        self.advanced_button.setAccessibleName(tr("Toggle advanced cost settings", "展开或收起高级费用设置"))
        self.advanced_button.setCheckable(True)
        form.addRow(self.advanced_button)
        self.advanced_costs = QWidget()
        costs_form = QFormLayout(self.advanced_costs)
        costs_form.setContentsMargins(0, 0, 0, 0)
        self.amounts = {}
        for key, label in (("budget_usd", tr("Optional session USD allocation cap", "可选会话美元预算上限")),
                           ("reserve_usd", tr("Conservative USD reserve per attempt", "每次请求保守预留金额（美元）")),
                           ("input_usd_per_million", tr("Input USD per million tokens", "输入单价（美元 / 百万 Token）")),
                           ("output_usd_per_million", tr("Output USD per million tokens", "输出单价（美元 / 百万 Token）"))):
            value = values.get(key)
            field_widget = QLineEdit("" if value is None else str(value))
            field_widget.setAccessibleName(label)
            field_widget.setPlaceholderText(tr("Not configured", "未配置"))
            costs_form.addRow(label, field_widget)
            self.amounts[key] = field_widget
        costs_note = QLabel(tr(
            "Blank prices mean unknown cost. A USD cap requires a conservative reserve per attempt and cannot guarantee the provider's bill. API billing is separate from a ChatGPT subscription.",
            "留空表示未知费用。启用美元预算上限需填写每次请求保守预留额，且仅供本地估算，不能替代服务商账单；API 计费与 ChatGPT 订阅彼此独立。",
        ))
        costs_note.setWordWrap(True)
        costs_form.addRow(costs_note)
        form.addRow(self.advanced_costs)
        self.advanced_costs.hide()
        self.advanced_button.toggled.connect(self._toggle_advanced)
        scroll.setWidget(content)
        content.setAutoFillBackground(False)
        layout.addWidget(scroll, 1)
        warning = QLabel(tr(
            "Session limits include retries. Changing settings keeps prior usage. Restarting resets local counts only. Failed requests may incur charges.",
            "重试计入会话限额。修改设置会保留已用次数与预留，重启仅重置本地计数。失败请求也可能计费。",
        ) + " " + agent_retry_notice())
        warning.setWordWrap(True)
        warning.setObjectName("requestNotice")
        layout.addWidget(warning)
        self.result_settings = None
        self.result_notice = ""
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save_button.setObjectName("primaryAction")
        self.save_button.setText(tr("Use settings · no request", "应用设置（不发请求）"))
        self.save_button.setAccessibleName(tr("Use connection settings without request", "应用连接设置"))
        cancel_btn = self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(tr("Cancel", "取消"))
            cancel_btn.setAccessibleName(tr("Cancel connection settings", "取消连接设置"))
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _set_tab_chain(
            (
                self.protocol,
                self.model,
                self.load_models_button,
                self.more_models_button,
                self.model_choices,
                self.key_source,
                self.key,
                self.environment,
                self.remember_settings,
                self.remember_key,
                self.replace_key_button,
                self.delete_key_button,
                self.calls,
                self.connection_details_button,
                self.endpoint,
                self.timeout,
                self.output_tokens,
                self.model_check_button,
                self.advanced_button,
                self.amounts["budget_usd"],
                self.amounts["reserve_usd"],
                self.amounts["input_usd_per_million"],
                self.amounts["output_usd_per_million"],
                self.save_button,
                self.cancel_button,
            )
        )
        self.protocol.currentIndexChanged.connect(self.select_protocol)
        self.endpoint.textChanged.connect(self._destination_changed)
        self.key_source.currentIndexChanged.connect(self._key_source_changed)
        self.remember_key.toggled.connect(self._remember_key_changed)
        self.remember_settings.toggled.connect(lambda checked: self.remember_key.setChecked(False) if not checked else None)
        self.replace_key_button.clicked.connect(self._replace_key)
        self.delete_key_button.clicked.connect(self._delete_saved_key)
        for field in (self.endpoint, self.model, self.key, self.environment):
            field.textChanged.connect(self._invalidate_model_check)
        self.endpoint.textChanged.connect(self._update_connection_hint)
        self.model.textChanged.connect(self._update_connection_hint)
        for widget in (self.endpoint, self.key, self.environment):
            widget.textChanged.connect(self._invalidate_catalog)
        self.key_source.currentIndexChanged.connect(self._invalidate_catalog)
        self.load_models_button.clicked.connect(lambda: self.load_models())
        self.more_models_button.clicked.connect(lambda: self.load_models(more=True))
        self.model_choices.activated.connect(self._choose_model)
        self._update_connection_hint()
        self._update_key_controls()
        from .model_catalog import ModelCatalogStore
        self.catalog_store = (ModelCatalogStore(self.connection_store.path.with_name('model_catalog.json'))
                              if self.connection_store is not None else None)
        self._restore_catalog()
        if self._storage_unavailable:
            self.remember_settings.setChecked(False)
            self.remember_settings.setEnabled(False)
            self.remember_key.setEnabled(False)
            self.storage_status.setText(tr(
                "Local settings storage is unavailable. You can use a key for this session.",
                "本地设置存储不可用，当前会话仍可临时使用会话密钥。",
            ))

    def _connection_mismatch(self):
        try:
            host = urlsplit(self.endpoint.text().strip()).hostname
        except ValueError:
            return False  # Full endpoint validation runs when applying settings.
        return host == "api.openai.com" and self.model.text().strip().lower().startswith("gemini-")

    def _update_connection_hint(self):
        mismatch = self._connection_mismatch()
        self.connection_issue.setText(tr(
            "This Gemini model is pointing to OpenAI. Select Google Gemini · native API above, then select your key for that destination.",
            "此 Gemini 模型正指向 OpenAI 接口。请在上方选择“Google Gemini · 原生接口”，然后选择对应的密钥。",
        ) if mismatch else "")
        self.connection_issue.setVisible(mismatch)

    def _toggle_connection_details(self, expanded):
        self.connection_details.setVisible(expanded)
        self.connection_details_button.setText(
            tr("Hide connection details", "隐藏连接详情") if expanded else tr("Show connection details", "显示连接详情")
        )

    def _toggle_advanced(self, expanded):
        self.advanced_costs.setVisible(expanded)
        self.advanced_button.setText(
            tr("Hide advanced cost settings", "隐藏高级费用设置") if expanded else tr("Show advanced cost settings", "显示高级费用设置")
        )

    def _update_key_controls(self):
        source = self.key_source.currentData()
        self.key.setEnabled(source == "session")
        self.environment.setEnabled(source == "environment")
        self.settings_form.setRowVisible(self.key, source == "session")
        self.settings_form.setRowVisible(self.environment, source == "environment")
        self.remember_key.setVisible(source == "session")
        self.remember_key.setEnabled(source == "session" and not self._storage_unavailable)
        if self._delete_target:
            message = tr("Saved key will be deleted when you apply settings. Cancel keeps it.", "应用设置后将删除已保存的密钥；取消则会保留。")
        elif source == "saved":
            message = tr("Saved key selected. Its value is read only when needed and is not displayed here.", "已选择本机保存的密钥，仅在需要时读取且不在此显示。")
        elif source == "environment":
            message = tr("Only the named environment variable supplies the key. PhotoCoach does not change it.", "仅从指定环境变量读取密钥，PhotoCoach 不会修改它。")
        elif self.remember_key.isChecked():
            message = tr(f"This key will be saved in {self._store_names[0]} when you apply settings.", f"应用设置后将把此密钥保存至{self._store_names[1]}。")
        else:
            message = tr("This key stays in memory for this session unless you choose Remember API key.", "除非勾选“记住 API 密钥”，否则此密钥仅在当前会话内存中保留。")
        self.storage_status.setText(message)

    def _key_source_changed(self):
        self.key.clear()
        self.remember_key.setChecked(False)
        self._invalidate_model_check()
        self._update_key_controls()

    def _remember_key_changed(self, checked):
        if checked:
            self.remember_settings.setChecked(True)
        self._update_key_controls()

    def _destination_changed(self):
        self._delete_target = None
        self.delete_key_button.setText(tr("Delete saved key", "删除已保存密钥"))
        self.key_source.setCurrentIndex(self.key_source.findData("session"))
        self.key.clear()
        self.remember_key.setChecked(False)
        self._invalidate_model_check()
        self._update_key_controls()
        self.storage_status.setText(tr(
            "Destination changed. Enter or explicitly select a key for this address.",
            "接口地址已变更，请为该地址重新输入或显式选择密钥。",
        ))

    def _replace_key(self):
        self.key_source.setCurrentIndex(self.key_source.findData("session"))
        self.key.clear()
        self.remember_key.setChecked(not self._storage_unavailable)
        self.key.setFocus()

    def _delete_saved_key(self):
        if self._delete_target:
            self._delete_target = None
            self.delete_key_button.setText(tr("Delete saved key", "删除已保存密钥"))
        else:
            try:
                config = ApiConfig(self.endpoint.text().strip(), self.model.text().strip(), self.protocol.currentData())
                self._delete_target = credential_target(config)
            except (ApiError, SettingsError):
                self.storage_status.setText(tr(
                    "Choose a valid endpoint and model before deleting its saved key.",
                    "请先填写有效的接口地址和模型，再删除其已保存密钥。",
                ))
                return
            self.key_source.setCurrentIndex(self.key_source.findData("session"))
            self.key.clear()
            self.remember_key.setChecked(False)
            self.delete_key_button.setText(tr("Undo deletion", "撤销删除"))
        self._invalidate_model_check()
        self._update_key_controls()

    def _invalidate_model_check(self):
        if self._check_cancel is not None:
            self._check_cancel.set()
        if self._metadata_checks:
            self.model_check_status.setText(tr(
                "Settings changed. Check again to verify the current key and model. No request was sent by this change.",
                "设置已变更，请重新校验当前密钥与模型；此次改动未发送任何请求。",
            ))

    def select_protocol(self):
        self._destination_changed()
        self._invalidate_catalog()
        protocol = self.protocol.currentData()
        self.catalog_controls.setVisible(True)
        self.load_models_button.setText(tr("Refresh models", "刷新模型列表"))
        self.model_check_button.setVisible(protocol == "gemini")
        self.model_check_status.setVisible(protocol == "gemini")
        provider = "gemini" if protocol == "gemini" else ("openai" if protocol == "responses" else "custom")
        saved_conn = self.connection_book.connection_for_provider(provider) if self.connection_book else None
        if saved_conn is not None and saved_conn.config.protocol == protocol:
            self.endpoint.setText(saved_conn.config.endpoint)
            self.model.setText(saved_conn.config.model)
            self.environment.setText(saved_conn.key_environment or ("GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"))
            self.key_source.setCurrentIndex(max(0, self.key_source.findData(saved_conn.key_source)))
            if saved_conn.key_source == "session":
                self.key.clear()
        else:
            if protocol == "gemini":
                self.endpoint.setText(GEMINI_ENDPOINT)
                self.environment.setText("GEMINI_API_KEY")
                self.timeout.setValue(max(60, self.timeout.value()))
                if self.output_tokens.value() <= 1500:
                    self.output_tokens.setValue(8192)
                self.model.setPlaceholderText(tr("Exact Gemini model code from Google AI Studio", "填写 Google AI Studio 中的准确 Gemini 模型 ID"))
            elif self.endpoint.text().rstrip("/") in (GEMINI_ENDPOINT,
                    "https://api.openai.com/v1/responses", "https://api.openai.com/v1/chat/completions"):
                self.endpoint.setText("https://api.openai.com/v1/responses" if protocol == "responses" else "https://api.openai.com/v1/chat/completions")
                self.environment.setText("OPENAI_API_KEY")
                self.model.setPlaceholderText(tr("Enter the model ID from your provider", "输入服务商提供的准确模型 ID"))
        self._restore_catalog()

    def _invalidate_catalog(self):
        if self._check_cancel is not None:
            self._check_cancel.set()
        self._catalog.clear()
        self._next_models_page = ""
        self._seen_models_pages.clear()
        self.model_choices.clear()
        self.model_choices.addItem(tr("Choose a listed model…", "选择已列出的模型…"), None)
        self.model_choices.setEnabled(False)
        self.more_models_button.hide()
        self.models_status.setText(tr(
            "Load model metadata using the selected key. No photos or generation request; 15-second limit. You can also enter an ID above.",
            "使用所选密钥拉取模型元数据（不发送照片或生成请求，最长等待 15 秒）；也可以直接在上方手动输入模型 ID。",
        ))

    def _choose_model(self, index):
        model_id = self.model_choices.itemData(index)
        if model_id in self._catalog:
            self.model.setText(model_id)

    def load_models(self, *, more=False):
        if self._check_worker is not None or (more and not self._next_models_page):
            return
        protocol = self.protocol.currentData()
        try:
            if protocol == "gemini":
                config = GeminiModelsConfig(self.endpoint.text().strip())
            else:
                config = ProviderModelsConfig(self.endpoint.text().strip(), protocol)
            key = resolve_key_source(config, self.key_source.currentData(), self.key.text(),
                                     self.environment.text().strip(), self.credentials)
            if not key:
                raise ApiError("configuration")
        except ApiError as error:
            self.models_status.setText(format_ui_error(ModelCheckError(error)))
            return
        except (CredentialError, SettingsError) as error:
            self.models_status.setText(format_ui_error(error) + tr(" No request was sent.", " 未发送任何请求。"))
            return
        page_token = self._next_models_page if more else ""
        self._check_cancel = threading.Event()
        worker = _ModelCheckWorker(config, key, self._check_cancel, page_token)
        self._check_worker = worker
        self._metadata_checks += 1
        worker.signals.done.connect(self._models_loaded)
        self._set_check_controls(False)
        self.models_status.setText(tr(
            "Loading model metadata… No photos or generation request. Maximum wait: 15 seconds.",
            "正在加载模型元数据… 不发送照片或生成请求，最长等待 15 秒。",
        ))
        QThreadPool.globalInstance().start(worker)

    def _models_loaded(self, result, error):
        worker = self._check_worker
        self._check_worker = None
        self._set_check_controls(True)
        if worker is None or worker.cancel.is_set():
            if self.models_status.text().startswith(("Loading model metadata", "正在加载模型元数据")):
                self.models_status.setText(tr(
                    "Model loading cancelled. No generation request was sent.",
                    "已取消模型加载，未发送生成请求。",
                ))
            return
        if isinstance(error, ModelCheckError):
            self.models_status.setText(format_ui_error(error))
            return
        if isinstance(result, tuple):
            rows = [SimpleNamespace(model_id=mid, display_name=mid) for mid in result]
            next_page = ''
        elif isinstance(result, GeminiModelsPage):
            rows, next_page = result.models, result.next_page_token
        else:
            self.models_status.setText(tr(
                'Unexpected model metadata. Keep your model ID or refresh manually.',
                '模型元数据格式异常，请保留现有模型 ID 或手动刷新。',
            ))
            return
        seen = self._seen_models_pages | {worker.page_token or ''}
        if next_page and next_page in seen:
            self.models_status.setText(tr(
                'Unexpected repeated model page. Existing model selection is unchanged.',
                '返回了重复的模型分页，现有模型选择保持不变。',
            ))
            return
        if not worker.page_token:
            self._catalog.clear()
        self._catalog.update((m.model_id, m) for m in rows)
        self._seen_models_pages, self._next_models_page = seen, next_page
        notice = ''
        if self.catalog_store is not None and self.remember_settings.isChecked():
            try:
                config = self._metadata_config()
                self.catalog_store.update_provider_models(infer_provider(config),
                    [{'id': m.model_id, 'display_name': m.display_name} for m in self._catalog.values()],
                    credential_target(config))
            except (ApiError, SettingsError, CatalogError) as failure:
                notice = format_ui_error(failure)
        self._populate_catalog()
        self.more_models_button.setVisible(bool(next_page))
        sep = " " if (notice and get_language() != "zh") else ""
        self.models_status.setText(
            (tr(f'{len(self._catalog)} models listed. Refreshed just now. ', f'已列出 {len(self._catalog)} 个模型（刚刚刷新）。')
             if self._catalog else tr('No matching models on this page. ', '本页无可用模型。'))
            + (tr('More available; use Load more. ', '还有更多，可点击“加载更多”。') if next_page else '')
            + tr('Listing does not verify image/schema support or quota. Use settings to apply.', '模型列表不代表图像/结构化输出兼容或配额充足；点击“应用设置”后生效。')
            + (tr(' ', '') if not notice else sep)
            + notice
        )

    def _metadata_config(self):
        return (GeminiModelsConfig(self.endpoint.text().strip()) if self.protocol.currentData() == 'gemini'
                else ProviderModelsConfig(self.endpoint.text().strip(), self.protocol.currentData()))

    def _populate_catalog(self):
        from .model_catalog import classify_model, is_ui_selectable_model
        selected = self.model_choices.currentData()
        self.model_choices.clear()
        self.model_choices.addItem(tr('Choose a listed model…', '选择已列出的模型…'), None)
        try:
            provider = infer_provider(self._metadata_config())
        except ApiError:
            provider = 'custom'
        for mid, model in sorted(self._catalog.items()):
            cap = classify_model(provider, mid)
            if not is_ui_selectable_model(provider, mid):
                continue
            tag = tr('Image analysis supported', '支持图像分析') if cap == 'supported' else tr('Needs verification', '待核验')
            label = f'{mid} · {tag}'
            self.model_choices.addItem(label, mid)
            self.model_choices.setItemData(self.model_choices.count()-1, model.display_name, Qt.ItemDataRole.ToolTipRole)
        self.model_choices.setCurrentIndex(max(0, self.model_choices.findData(selected)))
        self.model_choices.setEnabled(self.model_choices.count() > 1)

    def _restore_catalog(self):
        if not getattr(self, 'catalog_store', None):
            return
        try:
            config = self._metadata_config()
            provider, scope = infer_provider(config), credential_target(config)
            rows = self.catalog_store.get_models(provider, scope)
            from .model_catalog import DEFAULT_CURATED, KNOWN_VISION_MODELS
            self._catalog = {m.id: SimpleNamespace(model_id=m.id, display_name=m.display_name) for m in rows}
            for mid in (*DEFAULT_CURATED.get(provider, ()), *KNOWN_VISION_MODELS.get(provider, ())):
                self._catalog.setdefault(mid, SimpleNamespace(model_id=mid, display_name=mid))
            self._populate_catalog()
            stamp = self.catalog_store.get_last_updated(provider, scope)
            self.models_status.setText(
                (tr('Cached model list · Updated ' + stamp[:19], '缓存模型列表 · 更新于 ' + stamp[:19]) if stamp else
                 tr('Models from provider documentation · Account access not checked.', '来自服务商文档的参考模型列表 · 未检查账户权限。'))
                + tr(' Refresh manually using your selected key. No request was sent.', '请使用所选密钥手动刷新；当前未发送请求。')
            )
        except (ApiError, SettingsError):
            pass

    def check_model(self):
        if self._check_worker is not None:
            return
        try:
            config = ApiConfig(endpoint=self.endpoint.text().strip(), model=self.model.text().strip(),
                               protocol=self.protocol.currentData(), timeout_seconds=15)
            if config.protocol != "gemini":
                raise ApiError("configuration")
            pending = ApiSettings(config, {}, self.key.text(), self.environment.text().strip(),
                                  self.key_source.currentData())
            key = resolve_api_key(pending, self.credentials)
            if not key:
                raise ApiError("configuration")
        except ApiError as error:
            self.model_check_status.setText(format_ui_error(ModelCheckError(error)))
            return
        except (CredentialError, SettingsError) as error:
            self.model_check_status.setText(format_ui_error(error) + tr(" No request was sent.", " 未发送任何请求。"))
            return
        self._check_cancel = threading.Event()
        worker = _ModelCheckWorker(config, key, self._check_cancel)
        self._check_worker = worker
        self._metadata_checks += 1
        worker.signals.done.connect(self._model_checked)
        self._set_check_controls(False)
        self.model_check_status.setText(tr(
            f"Checking model metadata with Google… Maximum wait: 15 seconds. Metadata checks in this dialog: {self._metadata_checks}. No generation request.",
            f"正在向 Google 校验模型元数据… 最长等待 15 秒。本弹窗已校验 {self._metadata_checks} 次（未发送生成请求）。",
        ))
        QThreadPool.globalInstance().start(worker)

    def _set_check_controls(self, enabled):
        for control in (self.protocol, self.endpoint, self.model, self.key, self.environment,
                        self.key_source, self.remember_settings, self.remember_key,
                        self.replace_key_button, self.delete_key_button,
                        self.model_check_button, self.save_button, self.load_models_button,
                        self.more_models_button):
            control.setEnabled(enabled)
        self.model_choices.setEnabled(enabled and bool(self._catalog))
        if enabled:
            self._update_key_controls()
            self.remember_settings.setEnabled(not self._storage_unavailable)

    def _model_checked(self, result, error):
        self._check_worker = None
        self._set_check_controls(True)
        if self._check_cancel is None or self._check_cancel.is_set():
            return
        if isinstance(error, ModelCheckError):
            text = format_ui_error(error)
        elif isinstance(result, ModelCheckResult):
            text = format_model_check_result(result)
        else:
            text = tr("Model check failed. No generation request was sent.", "模型校验失败，未发送生成请求。")
        self.model_check_status.setText(text + tr(
            f" Metadata checks in this dialog: {self._metadata_checks}.",
            f" 本弹窗已校验 {self._metadata_checks} 次。",
        ))

    def done(self, result):
        if self._check_cancel is not None:
            self._check_cancel.set()
        super().done(result)

    def validate_and_accept(self):
        try:
            if self._connection_mismatch():
                raise ValueError(self.connection_issue.text())
            config = ApiConfig(endpoint=self.endpoint.text().strip(), model=self.model.text().strip(),
                               protocol=self.protocol.currentData(), timeout_seconds=self.timeout.value(),
                               max_output_tokens=self.output_tokens.value())
            settings = {"call_limit": self.calls.value()}
            for key, widget in self.amounts.items():
                settings[key] = Decimal(widget.text().strip()) if widget.text().strip() else None
            SessionBudget(**settings)  # Validate without resetting the real ledger.
            environment = self.environment.text().strip()
            source = self.key_source.currentData()
            if source == "environment" and (not environment or not all(c.isascii() and (c.isalnum() or c == "_") for c in environment)
                                             or environment[0].isdigit()):
                raise ValueError(tr(
                    "Enter an environment variable name containing letters, numbers or underscores.",
                    "请输入仅包含英文字母、数字或下划线的环境变量名。",
                ))
            entered_key = self.key.text() if source == "session" else ""
            if entered_key or self.remember_key.isChecked():
                ApiCoach(config, entered_key)  # Validation only; no request.
            result = ApiSettings(config, settings, entered_key, environment, source,
                                 self.remember_settings.isChecked())
        except (ValueError, InvalidOperation, ApiError) as error:
            QMessageBox.warning(self, tr("Check settings", "检查设置"), format_ui_error(error))
            return
        try:
            # Only an accepted, validated settings action can alter local storage.
            if self._delete_target is not None:
                self.credentials.delete(self._delete_target)
                self._delete_target = None
                self.delete_key_button.setText(tr("Delete saved key", "删除已保存密钥"))
            if self.remember_key.isChecked():
                self.credentials.write(credential_target(config), entered_key)
                result = replace(result, key_source="saved", api_key="")
            provider = infer_provider(config)
            names = {
                "gemini": tr("Google Gemini", "Google Gemini"),
                "openai": tr("OpenAI", "OpenAI"),
                "custom": tr("Custom service", "自定义服务"),
            }
            existing = next((c for c in self.connection_book.connections
                             if c.credential_target == credential_target(config)), None)
            conn = connection_from_settings(result, connection_id=existing.id if existing else None,
                                             label=existing.label if existing else names[provider])
            if existing:
                conn = replace(conn, favorites=existing.favorites, recent=existing.recent)
            if self.connection_book is None:
                self.connection_book = ConnectionBook()
            self.connection_book = self.connection_book.with_connection(conn, activate=True)
            self.connection_book = replace(self.connection_book, budget_settings=settings)
            if result.remember_settings:
                self._session_only_ids.discard(conn.id)
            else:
                self._session_only_ids.add(conn.id)
            persistent_book = self.connection_book
            for session_id in self._session_only_ids:
                persistent_book = persistent_book.without(session_id)

            if self.settings_store is not None:
                if result.remember_settings:
                    self.connection_store.save(persistent_book)
                else:
                    try:
                        if persistent_book.connections:
                            self.connection_store.save(persistent_book)
                        else:
                            self.connection_store.clear()
                    except SettingsError as error:
                        # A read-only settings folder must not prevent session-only editing.
                        self.result_notice = format_ui_error(error) + tr(
                            " This connection is in use for this session only; the previous saved connection may return on restart.",
                            " 此连接仅在当前会话内生效；重启后可能会恢复先前保存的连接。",
                        )
        except (CredentialError, SettingsError) as error:
            self.storage_status.setText(format_ui_error(error) + tr(
                " Your entries are still here. A completed key action may already have taken effect. You can use a session key with both Remember options off, or cancel and keep editing.",
                " 您输入的内容仍保留在此（已完成的密钥操作可能已生效）。可关闭两个“记住”选项以仅在当前会话使用密钥，或点击取消继续编辑。",
            ))
            return
        self.result_book = self.connection_book
        self.result_session_only_ids = frozenset(self._session_only_ids)
        self.result_settings = result
        self.accept()


def budget_text(budget: SessionBudget) -> str:
    cost = budget.known_cost_usd
    known = tr("Unknown", "未知") if cost is None else tr(f"${cost:.6f} (configured rates)", f"${cost:.6f}（按已配置单价）")
    allocation = tr("Unknown", "未知") if budget.allocated_usd is None else f"${budget.allocated_usd:.6f}"
    cap = tr("off", "未开启") if budget.budget_usd is None else f"${budget.budget_usd:.4f}"
    reserve = tr("not configured", "未配置") if budget.reserve_usd is None else f"${budget.reserve_usd:.4f}"
    attempts_en = (
        f"{budget.attempts} (local unlimited)" if budget.call_limit is None else f"{budget.attempts}/{budget.call_limit}"
    )
    attempts_zh = (
        f"{budget.attempts} 次（本机不限次数）" if budget.call_limit is None else f"{budget.attempts}/{budget.call_limit}"
    )
    return tr(
        f"API attempts: {attempts_en} · In flight: {budget.in_flight} (this app session)\n"
        f"Cost: {known} · Reserved / allocated: {allocation}\n"
        f"USD allocation cap: {cap} · Next attempt reserve: {reserve}\n"
        f"Requests with unknown cost: {budget.unresolved} (including successful requests without pricing).\n"
        "Failed requests may still be charged.",
        f"API 请求次数：{attempts_zh} · 进行中：{budget.in_flight}（当前应用会话）\n"
        f"费用：{known} · 预留 / 已分配：{allocation}\n"
        f"美元预算上限：{cap} · 下次请求预留：{reserve}\n"
        f"未知费用请求数：{budget.unresolved}（含未配置单价的成功请求）。\n"
        "失败的请求仍可能由服务商计费。",
    )


class TextProbeReviewDialog(QDialog):
    """One disclosed generation attempt, independent of photos and edit state."""
    def __init__(self, parent, config, budget):
        super().__init__(parent)
        self.setObjectName("textProbeReviewDialog")
        self.setWindowTitle(tr("Review one text-only Gemini test", "审阅单次 Gemini 纯文本测试"))
        self.setAccessibleName(self.windowTitle())
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(min(680, max(400, available.width() - 40)), min(580, max(300, available.height() - 60)))
        else:
            self.resize(680, 580)
        layout = QVBoxLayout(self)
        heading = QLabel(tr(
            f"Send to: {request_endpoint(config)}\nModel: {config.model}\n"
            f"Timeout: {config.timeout_seconds:g}s · Maximum output tokens: {config.max_output_tokens}",
            f"发送目标：{request_endpoint(config)}\n模型：{config.model}\n"
            f"超时：{config.timeout_seconds:g} 秒 · 最大输出 Token 数：{config.max_output_tokens}",
        ))
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        layout.addWidget(heading)
        description = QLabel(tr(
            "Send the fixed text below to test content generation. This uses one shared API attempt and may incur charges. No photo, goal, question, edit history or JSON feedback schema is sent. Provider thinking defaults are unchanged. Nothing sends until you confirm.",
            "将发送下方固定测试文本以验证生成能力。这会占用 1 次共享 API 请求配额并可能产生费用；不会发送任何照片、编辑目标、提问、编辑历史或 JSON 反馈结构。确认前不会发送任何数据。",
        ))
        description.setWordWrap(True)
        layout.addWidget(description)
        self.payload = QTextEdit()
        self.payload.setReadOnly(True)
        self.payload.setTabChangesFocus(True)
        self.payload.setAccessibleName(tr("Fixed text probe payload", "纯文本测试请求载荷"))
        self.payload.setPlainText(json.dumps(build_text_probe_payload(config), indent=2))
        layout.addWidget(self.payload, 1)
        costs = QLabel(budget_text(budget))
        costs.setWordWrap(True)
        layout.addWidget(costs)
        note = QLabel(tr(
            "Success means this text-only request completed. Photo analysis still needs separate verification. Failed or cancelled requests may be charged; no automatic retries.",
            "成功仅表示纯文本接口可通，照片图像分析仍需单独测试。失败或取消的请求仍可能计费，程序绝不自动重试。",
        ))
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.send_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.send_button.setText(tr("Send text test · may incur charges", "发送文本测试（可能产生费用）"))
        self.send_button.setAccessibleName(tr("Send text test", "发送纯文本测试"))
        cancel_btn = self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(tr("Cancel", "取消"))
            cancel_btn.setAccessibleName(tr("Cancel text test", "取消文本测试"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        _set_tab_chain((self.payload, self.send_button, self.cancel_button))


class SendReviewDialog(QDialog):
    def __init__(self, parent, request, config, budget, *, agent_preferences: dict | None = None,
                 agent_context_builder: Callable[..., dict] | None = None):
        super().__init__(parent)
        self.setObjectName("sendReviewDialog")
        self._config = config
        self._budget = budget
        self.setWindowTitle(tr("Ask coach", "咨询 AI 教练"))
        self.setAccessibleName(self.windowTitle())
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.resize(min(600, max(380, available.width() - 40)), min(540, max(280, available.height() - 60)))
        else:
            self.resize(600, 540)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)
        self.body_scroll = QScrollArea()
        self.body_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.body_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(5)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.body_scroll.setWidget(content)
        content.setAutoFillBackground(False)
        outer.addWidget(self.body_scroll, 1)
        overview = QHBoxLayout()
        text_column = QVBoxLayout()
        text_column.setSpacing(4)
        overview.addLayout(text_column, 1)
        layout.addLayout(overview)
        self.question_view = None
        self.goal_view = None
        for kind, title, value in (
            ("question", tr("Question", "提问"), request.question or tr("Analyze my current edit.", "分析我当前的编辑效果。")),
            ("goal", tr("Goal", "编辑目标"), request.goal or tr("No style goal specified.", "未指定风格目标。")),
        ):
            text_column.addWidget(QLabel(title))
            text = QTextEdit()
            text.setReadOnly(True)
            text.setTabChangesFocus(True)
            text.setAccessibleName(title)
            text.setPlainText(value)
            text.setFixedHeight(52 if kind == "question" else 36)
            text_column.addWidget(text)
            if kind == "question":
                self.question_view = text
            else:
                self.goal_view = text
        current = QLabel()
        current.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixels = request.current_preview
        h, w, _ = pixels.shape
        image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()
        image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
        scaled_pix = QPixmap.fromImage(image).scaled(
            144, 104, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        roi = getattr(request, "roi", None)
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            painter = QPainter(scaled_pix)
            pw, ph = scaled_pix.width(), scaled_pix.height()
            rx0 = roi[0] * pw
            ry0 = roi[1] * ph
            rw = max(2.0, (roi[2] - roi[0]) * pw)
            rh = max(2.0, (roi[3] - roi[1]) * ph)
            painter.fillRect(QRectF(rx0, ry0, rw, rh), QColor(80, 225, 255, 32))
            painter.setPen(QPen(QColor(80, 225, 255, 240), 1.5))
            painter.drawRect(QRectF(rx0, ry0, rw, rh))
            painter.end()
        current.setPixmap(scaled_pix)
        current.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        overview.addWidget(current)
        follow_up = getattr(request, "follow_up", None)
        self.follow_up_note = QLabel()
        self.follow_up_note.setTextFormat(Qt.TextFormat.PlainText)
        self.follow_up_note.setWordWrap(True)
        self.follow_up_note.setStyleSheet("color:#9fc6ff;")
        if isinstance(follow_up, dict):
            prior = follow_up.get("prior_advice") or {}
            prior_v = prior.get("state_version", request.before_state_version)
            deltas_n = len(follow_up.get("parameter_deltas") or ())
            undo_n = int(follow_up.get("undo_count", 0) or 0)
            self.follow_up_note.setText(
                tr(
                    f"Follow-up review: compares prior advice (v{prior_v}) with current edit (v{request.state_version}), "
                    f"including {deltas_n} parameter delta(s) and {undo_n} undo step(s).",
                    f"效果复盘：对比上一轮建议 (v{prior_v}) 与当前编辑 (v{request.state_version})，"
                    f"包含 {deltas_n} 项参数变化与 {undo_n} 次撤销。",
                )
            )
        else:
            self.follow_up_note.hide()
        layout.addWidget(self.follow_up_note)
        self.roi_note = QLabel()
        self.roi_note.setTextFormat(Qt.TextFormat.PlainText)
        self.roi_note.setWordWrap(True)
        self.roi_note.setStyleSheet("color:#80e1ff;")
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            pct_w = max(1, round((roi[2] - roi[0]) * 100))
            pct_h = max(1, round((roi[3] - roi[1]) * 100))
            self.roi_note.setText(
                tr(
                    f"Selected region: normalized box [{roi[0]:.2f}, {roi[1]:.2f}, {roi[2]:.2f}, {roi[3]:.2f}] ({pct_w}%×{pct_h}% of current preview).",
                    f"已选关注区域：归一化坐标 [{roi[0]:.2f}, {roi[1]:.2f}, {roi[2]:.2f}, {roi[3]:.2f}]（占当前预览 {pct_w}%×{pct_h}%）。",
                )
            )
        else:
            self.roi_note.hide()
        layout.addWidget(self.roi_note)
        cand_ref = getattr(request, "candidate_refinement", None)
        self.candidate_refinement_note = QLabel()
        self.candidate_refinement_note.setTextFormat(Qt.TextFormat.PlainText)
        self.candidate_refinement_note.setWordWrap(True)
        self.candidate_refinement_note.setStyleSheet("color:#ffd48a;")
        if isinstance(cand_ref, dict):
            from .coach_actions import CANDIDATE_STEER_LABELS

            steer_id = str(cand_ref.get("steer_id") or "")
            steer_pair = CANDIDATE_STEER_LABELS.get(steer_id, (steer_id, steer_id))
            t_idx = cand_ref.get("trial_index")
            trial_en = f"Trial #{t_idx}" if type(t_idx) is int else "selected candidate"
            trial_zh = f"试调 #{t_idx}" if type(t_idx) is int else "所选候选"
            subset_en = " (checked subset)" if cand_ref.get("selected_subset_only") else ""
            subset_zh = "（已勾选子集）" if cand_ref.get("selected_subset_only") else ""
            self.candidate_refinement_note.setText(
                tr(
                    f"Candidate steering ({trial_en}{subset_en}): '{steer_pair[0]}'. "
                    "The candidate snapshot is uncommitted; live edits remain unchanged until you click Apply.",
                    f"候选定向微调（{trial_zh}{subset_zh}）：「{steer_pair[1]}」。"
                    "该候选快照尚未提交；在你明确点击应用前，当前编辑不会被修改。",
                )
            )
        else:
            self.candidate_refinement_note.hide()
        layout.addWidget(self.candidate_refinement_note)
        self.include_before = QCheckBox(tr("Also send the before preview", "同时发送调整前预览图"))
        self.include_before.setAccessibleName(self.include_before.text())
        self.include_before.setChecked(True)
        layout.addWidget(self.include_before)
        agent_row = QHBoxLayout()
        tools_supported = True
        if config.protocol == "ollama":
            from .ollama_client import DEFAULT_PORT, model_supports_tools, parse_ollama_endpoint_port
            port = parse_ollama_endpoint_port(config.endpoint) or DEFAULT_PORT
            parent_local_cfg = getattr(parent, "local_config", None)
            if parent_local_cfg is not None and getattr(parent_local_cfg, "model", None) == config.model:
                tools_supported = bool(parent_local_cfg.supports_tools) and model_supports_tools(config.model, port=port)
            else:
                tools_supported = model_supports_tools(config.model, port=port)
        self._tools_supported = tools_supported
        from .agent_runtime import MAX_HARD_TURN_LIMIT, agent_request_context, auto_turn_limit_for_protocol

        # Only opening Details performs optional image analysis. Cache the two preview choices.
        self._agent_context = lru_cache(maxsize=2)(
            agent_context_builder or partial(agent_request_context, request)
        )

        prefs = dict(agent_preferences or {})
        self._auto_max_turns = auto_turn_limit_for_protocol(config.protocol) if tools_supported else 1
        saved_policy = str(prefs.get("turn_policy") or "auto")
        if saved_policy not in ("auto", "custom") or not tools_supported:
            saved_policy = "auto"
        saved_turns = prefs.get("custom_max_turns")
        if not isinstance(saved_turns, int) or isinstance(saved_turns, bool) or not 1 <= saved_turns <= MAX_HARD_TURN_LIMIT:
            saved_turns = self._auto_max_turns
        saved_trials = prefs.get("custom_max_trials")
        if not isinstance(saved_trials, int) or isinstance(saved_trials, bool) or not 0 <= saved_trials <= 10:
            saved_trials = min(10, max(3, saved_turns - 1)) if saved_turns > 1 else 0
        saved_retouch = str(prefs.get("retouch_mode") or "full_retouch")

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel(tr("Mode", "模式")))
        self.retouch_mode = QComboBox()
        self.retouch_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.retouch_mode.setMinimumContentsLength(12)
        self.retouch_mode.setAccessibleName(tr("Coach workflow mode", "教练工作模式"))
        self.retouch_mode.addItem(tr("Full retouch (multi-pass look)", "完整出片（多轮看图精修）"), "full_retouch")
        self.retouch_mode.addItem(tr("Teaching coach (single step)", "教学微调（单步指导）"), "coach")
        rm_idx = self.retouch_mode.findData(saved_retouch)
        if rm_idx >= 0:
            self.retouch_mode.setCurrentIndex(rm_idx)
        self.retouch_mode.setEnabled(tools_supported)
        mode_row.addWidget(self.retouch_mode, 1)
        layout.addLayout(mode_row)

        policy_row = QHBoxLayout()
        policy_row.addWidget(QLabel(tr("Turns", "轮次控制")))
        self.turn_policy_combo = QComboBox()
        self.turn_policy_combo.setAccessibleName(tr("Turn management mode", "轮次管理模式"))
        self.turn_policy_combo.addItem(
            tr(f"Auto (adaptive, up to {self._auto_max_turns})", f"自动适应 Auto（上限 {self._auto_max_turns} 轮）"),
            "auto",
        )
        self.turn_policy_combo.addItem(tr("Custom override", "高级自定义上限"), "custom")
        self.turn_policy_combo.setCurrentIndex(1 if saved_policy == "custom" else 0)
        self.turn_policy_combo.setEnabled(tools_supported)
        policy_row.addWidget(self.turn_policy_combo, 1)
        self.advanced_turn_button = QPushButton(tr("Advanced…", "高级设置…"))
        self.advanced_turn_button.setAccessibleName(tr("Toggle advanced turn settings", "展开或收起高级轮次设置"))
        self.advanced_turn_button.setCheckable(True)
        self.advanced_turn_button.setAutoDefault(False)
        self.advanced_turn_button.setChecked(saved_policy == "custom")
        self.advanced_turn_button.setEnabled(tools_supported)
        policy_row.addWidget(self.advanced_turn_button)
        layout.addLayout(policy_row)

        self.advanced_turn_panel = QWidget()
        adv_layout = QVBoxLayout(self.advanced_turn_panel)
        adv_layout.setContentsMargins(8, 4, 4, 4)
        adv_layout.setSpacing(6)
        self.agent_loop_enabled = QCheckBox(tr("Multi-step agent loop", "多轮看图工具循环"))
        self.agent_loop_enabled.setAccessibleName(self.agent_loop_enabled.text())
        self.agent_loop_enabled.setToolTip(
            tr(
                "Allow active 100% crop inspection, color/sensor diagnostics, and visual trial self-check within the selected turn budget.",
                "允许在所选轮次上限内主动查验 100% 原生局部裁剪、色彩与传感器高光余量，并执行试调视觉自检。",
            )
            if tools_supported
            else tr(
                "Single-turn mode only: this local model does not support multi-step agent tool calls.",
                "仅支持单轮模式：当前本地模型不支持多轮智能体工具调用。",
            )
        )
        self.agent_loop_enabled.setChecked(tools_supported)
        self.agent_loop_enabled.setEnabled(tools_supported)
        agent_row.addWidget(self.agent_loop_enabled, 1)
        agent_row.addWidget(QLabel(tr("Max turns", "最大轮次")))
        self.agent_max_turns = QSpinBox()
        self.agent_max_turns.setAccessibleName(tr("Maximum agent turns", "最大轮次"))
        self.agent_max_turns.setRange(1, MAX_HARD_TURN_LIMIT if tools_supported else 1)
        self.agent_max_turns.setValue(saved_turns if tools_supported else 1)
        self.agent_max_turns.setEnabled(tools_supported and saved_policy == "custom")
        self.agent_max_turns.setFixedWidth(72)
        agent_row.addWidget(self.agent_max_turns)
        adv_layout.addLayout(agent_row)

        trials_row = QHBoxLayout()
        trials_row.addWidget(QLabel(tr("Max trial renders", "最大试调渲染次数")))
        self.agent_max_trials = QSpinBox()
        self.agent_max_trials.setAccessibleName(tr("Maximum trial renders", "最大试调渲染次数"))
        self.agent_max_trials.setRange(0, 10 if tools_supported else 0)
        self.agent_max_trials.setValue(saved_trials if tools_supported else 0)
        self.agent_max_trials.setEnabled(tools_supported and saved_policy == "custom")
        self.agent_max_trials.setFixedWidth(72)
        trials_row.addWidget(self.agent_max_trials)
        trials_row.addStretch(1)
        self.restore_auto_button = QPushButton(tr("Restore Auto", "恢复自动"))
        self.restore_auto_button.setAccessibleName(tr("Restore adaptive Auto turn management", "恢复自适应 Auto 轮次管理"))
        self.restore_auto_button.setAutoDefault(False)
        trials_row.addWidget(self.restore_auto_button)
        adv_layout.addLayout(trials_row)
        self.advanced_turn_panel.setVisible(tools_supported and saved_policy == "custom")
        layout.addWidget(self.advanced_turn_panel)

        self._summary_label = QLabel()
        self._summary_label.setTextFormat(Qt.TextFormat.PlainText)
        self._summary_label.setWordWrap(False)
        self._summary_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._summary_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._summary_label.setFixedHeight(self._summary_label.fontMetrics().lineSpacing() * 4 + 6)
        outer.addWidget(self._summary_label)

        def _restore_auto():
            self.turn_policy_combo.setCurrentIndex(0)
            self.agent_loop_enabled.setChecked(self._tools_supported)
            self.agent_max_turns.setValue(self._auto_max_turns)
            self.agent_max_trials.setValue(min(10, max(3, self._auto_max_turns - 1)) if self._auto_max_turns > 1 else 0)
            _refresh_summary()

        def _on_policy_changed():
            is_custom = self.selected_turn_policy() == "custom"
            if is_custom and not self.advanced_turn_button.isChecked():
                self.advanced_turn_button.setChecked(True)
            _refresh_summary()

        def _refresh_summary():
            policy = self.selected_turn_policy()
            turns = self.selected_max_turns()
            is_custom = policy == "custom"
            loop_active = self._tools_supported and self.agent_loop_enabled.isChecked()
            self.agent_max_turns.setEnabled(loop_active and is_custom)
            self.agent_max_trials.setEnabled(is_custom and turns > 1)
            self.restore_auto_button.setEnabled(self._tools_supported and (is_custom or not self.agent_loop_enabled.isChecked()))
            self.retouch_mode.setEnabled(turns > 1)
            if turns <= 1:
                turn_note = tr("Single-shot", "单轮分析")
            elif policy == "auto":
                turn_note = tr(f"Auto (cap {turns} turns)", f"自动 Auto（上限 {turns} 轮）")
            else:
                turn_note = tr(
                    f"Custom (up to {turns} turns · {self.agent_max_trials.value()} trials)",
                    f"自定义（最多 {turns} 轮 · {self.agent_max_trials.value()} 次试调）",
                )
            budget_warn = ""
            if config.protocol == "ollama":
                out_note = (
                    tr("Unlimited output", "不限输出")
                    if config.max_output_tokens <= 0
                    else tr(f"Max {config.max_output_tokens} tok", f"上限 {config.max_output_tokens} tok")
                )
                line2 = tr(
                    f"Local · No API charges · Attempts: {budget.attempts} (unlimited)",
                    f"本机运行 · 无 API 费用 · 已请求 {budget.attempts} 次（不限次）",
                )
                line3 = f"{turn_note} · {out_note}"
            else:
                cap_str = "∞" if budget.call_limit is None else str(budget.call_limit)
                line2 = tr(
                    f"May incur charges · Attempts: {budget.attempts}/{cap_str}",
                    f"可能产生费用 · 已请求 {budget.attempts}/{cap_str} 次",
                )
                budget_warn = localize_budget_reason(budget.can_authorize_turns(turns) or "", zh=get_language() == "zh")
                line3 = turn_note + (tr(" · Budget too low", " · 预算不足") if budget_warn else "")
            self._summary_lines = [f"{config.model} · {urlsplit(config.endpoint).hostname}", line2, line3]
            if turns > 1:
                self._summary_lines.append(agent_retry_notice())
            tooltip = "\n".join(self._summary_lines + ([budget_warn] if budget_warn else []))
            self._summary_label.setToolTip(tooltip)
            self._summary_label.setAccessibleDescription(tooltip)
            self._fit_summary()

        self._refresh_summary = _refresh_summary
        self.turn_policy_combo.currentIndexChanged.connect(lambda *_: _on_policy_changed())
        self.advanced_turn_button.toggled.connect(self.advanced_turn_panel.setVisible)
        self.restore_auto_button.clicked.connect(_restore_auto)
        self.agent_loop_enabled.toggled.connect(lambda *_: _refresh_summary())
        self.agent_max_turns.valueChanged.connect(lambda *_: _refresh_summary())
        self.agent_max_trials.valueChanged.connect(lambda *_: _refresh_summary())
        _refresh_summary()
        disclosure = QLabel(tr(
            "Sends previews, edits and text. Multi-turn mode can also send 100% crops, trials and tool results. No RAW, path or EXIF/GPS.",
            "发送预览、编辑信息和文字。多轮模式还可能发送 100% 局部裁剪、试调图及工具结果。不附带 RAW、源路径或 EXIF/GPS。",
        ))
        disclosure.setWordWrap(True)
        layout.addWidget(disclosure)
        self.skip_session = QCheckBox(tr("Don't ask again for this session", "本次会话不再提示确认"))
        self.skip_session.setAccessibleName(self.skip_session.text())
        self.skip_session.setToolTip(
            tr(
                "Future clicks on Send to coach use this preview selection. Connection/model changes or restarting restore confirmation. Restore it anytime in Usage.",
                "本次会话后续点击分析将沿用此预览发送选项；切换连接/模型或重启后恢复确认，也可随时在“用量与诊断”中恢复。",
            )
        )
        layout.addWidget(self.skip_session)
        self.details_button = QPushButton(tr("Details", "查看发送详情"))
        self.details_button.setAccessibleName(tr("Toggle send payload details", "展开或收起发送详情"))
        self.details_button.setCheckable(True)
        self.details_button.setAutoDefault(False)
        self.details_button.setDefault(False)
        layout.addWidget(self.details_button)
        self.details = QScrollArea()
        self.details.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.details.setWidgetResizable(True)
        self.details.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.details.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.details.setFixedHeight(190)
        detail_content = QWidget()
        detail_layout = QVBoxLayout(detail_content)
        heading = QLabel(
            tr(
                f"Send to: {request_endpoint(config)}\nModel: {config.model} · State v{request.state_version} · Timeout {config.timeout_seconds:g}s\n"
                "Current edit is sent even when the editor is displaying the baseline.",
                f"发送目标：{request_endpoint(config)}\n模型：{config.model} · 状态 v{request.state_version} · 超时 {config.timeout_seconds:g}s\n"
                "即使画布当前显示原片基准，发送的仍是当前编辑效果。",
            )
        )
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        detail_layout.addWidget(heading)
        row = QHBoxLayout()
        self.before_label = None
        self._before_title_label = None
        for name, pixels in (
            (tr(f"Before · v{request.before_state_version}", f"调整前 · v{request.before_state_version}"), request.before_preview),
            (tr(f"Current · v{request.state_version}", f"当前 · v{request.state_version}"), request.current_preview),
        ):
            column = QVBoxLayout()
            title_lbl = QLabel(name)
            column.addWidget(title_lbl)
            label = QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            h, w, _ = pixels.shape
            image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()
            image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
            label.setPixmap(QPixmap.fromImage(image).scaled(230, 100, Qt.AspectRatioMode.KeepAspectRatio,
                                                           Qt.TransformationMode.SmoothTransformation))
            column.addWidget(label)
            row.addLayout(column)
            if self.before_label is None:
                self.before_label = label
                self._before_title_label = title_lbl
        detail_layout.addLayout(row)
        self.context = QTextEdit()
        self.context.setReadOnly(True)
        self.context.setTabChangesFocus(True)
        self.context.setAccessibleName(tr("Outgoing request context and instructions", "待发送请求上下文与指令"))
        self.context.setMinimumHeight(180)
        detail_layout.addWidget(self.context)
        self.request = request
        self.include_before.toggled.connect(self.update_context)
        self.retouch_mode.currentIndexChanged.connect(lambda *_: self.update_context())
        self.agent_loop_enabled.toggled.connect(lambda *_: self.update_context())
        self.turn_policy_combo.currentIndexChanged.connect(lambda *_: self.update_context())
        self.agent_max_turns.valueChanged.connect(lambda *_: self.update_context())
        self.update_context()
        detail_disclosure = QLabel(
            tr(
                "Above are the initial context and instructions. Later turns can include tool results, 100% crops, trial previews and preset or snapshot summaries. No RAW file, source path or EXIF/GPS is attached. Check your text for private details. Provider retention rules apply. PhotoCoach requests store=false where supported.",
                "上方显示首轮上下文和指令。后续轮次可能发送工具结果、100% 局部裁剪、试调预览和预设或快照摘要。不附带 RAW 原片、源路径或 EXIF/GPS。请检查输入文字中的隐私信息。服务商保留策略仍适用，支持时请求 store=false。",
            )
        )
        detail_disclosure.setWordWrap(True)
        detail_layout.addWidget(detail_disclosure)
        costs = QLabel(budget_text(budget))
        costs.setWordWrap(True)
        detail_layout.addWidget(costs)
        self.details.setWidget(detail_content)
        self.details.hide()
        layout.addWidget(self.details)
        layout.addStretch(1)
        self.details_button.toggled.connect(self._toggle_details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        send_button = self.send_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        send_button.setObjectName("primaryAction")
        send_button.setText(tr("Send", "发送"))
        send_button.setAccessibleName(tr("Send analysis request", "发送分析请求"))
        send_button.setDefault(True)
        send_button.setAutoDefault(True)
        cancel_button = self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_button is not None:
            cancel_button.setText(tr("Cancel", "取消"))
            cancel_button.setAccessibleName(tr("Cancel analysis request", "取消分析请求"))
            cancel_button.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        _set_tab_chain(
            (
                self.question_view,
                self.goal_view,
                self.include_before,
                self.retouch_mode,
                self.turn_policy_combo,
                self.advanced_turn_button,
                self.agent_loop_enabled,
                self.agent_max_turns,
                self.agent_max_trials,
                self.restore_auto_button,
                self.skip_session,
                self.details_button,
                self.context,
                self.send_button,
                self.cancel_button,
            )
        )

    def _fit_summary(self) -> None:
        width = self._summary_label.contentsRect().width()
        metrics = self._summary_label.fontMetrics()
        self._summary_label.setText("\n".join(
            metrics.elidedText(line, Qt.TextElideMode.ElideMiddle, width) for line in self._summary_lines
        ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_summary_lines"):
            self._fit_summary()

    def _reveal_details(self) -> None:
        if self.details.isVisible():
            self.body_scroll.ensureWidgetVisible(self.details, 0, 12)

    def _toggle_details(self, expanded: bool) -> None:
        self.details.setVisible(expanded)
        self.details_button.setText(tr("Hide details", "收起发送详情") if expanded else tr("Details", "查看发送详情"))
        if expanded:
            self.update_context()
            QTimer.singleShot(0, self, self._reveal_details)
        else:
            self.body_scroll.verticalScrollBar().setValue(0)

    def selected_turn_policy(self) -> str:
        if not getattr(self, "_tools_supported", True):
            return "auto"
        return str(self.turn_policy_combo.currentData() or "auto")

    def selected_max_turns(self) -> int:
        if not getattr(self, "_tools_supported", True):
            return 1
        if not self.agent_loop_enabled.isChecked():
            return 1
        if self.selected_turn_policy() == "custom":
            return int(self.agent_max_turns.value())
        return int(self._auto_max_turns)

    def selected_max_trials(self) -> int | None:
        if self.selected_max_turns() <= 1:
            return 0
        if self.selected_turn_policy() == "custom":
            return int(self.agent_max_trials.value())
        return None

    def selected_retouch_mode(self) -> str:
        if self.selected_max_turns() <= 1:
            return "coach"
        return str(self.retouch_mode.currentData() or "full_retouch")

    def agent_preferences_snapshot(self) -> dict[str, object]:
        return {
            "turn_policy": self.selected_turn_policy(),
            "custom_max_turns": int(self.agent_max_turns.value()),
            "custom_max_trials": int(self.agent_max_trials.value()),
            "retouch_mode": str(self.retouch_mode.currentData() or "full_retouch"),
        }

    def update_context(self):
        include = self.include_before.isChecked()
        self.before_label.setVisible(include)
        if self._before_title_label is not None:
            self._before_title_label.setVisible(include)
        multi = self.selected_max_turns() > 1
        if multi:
            from .agent_runtime import agent_instructions
            instructions = agent_instructions(self.selected_retouch_mode())
        else:
            instructions = COACH_INSTRUCTIONS
        context = (self._agent_context(include_before=include) if multi and self.details_button.isChecked()
                   else request_context(self.request, include_before=include))
        header = tr("\n\nPhotography coach instructions:\n", "\n\n修图教练系统指令（实际发送原文）：\n")
        self.context.setPlainText(json.dumps(context, indent=2, ensure_ascii=False)
                                  + header + instructions)
