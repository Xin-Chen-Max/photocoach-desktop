"""Readable coach feedback; provider text is always escaped before display."""
from dataclasses import replace
from html import escape
import re
from typing import Any

from PySide6.QtCore import Qt, Signal, QTimer, QPointF, QRectF
from PySide6.QtGui import QTextOption, QColorSpace, QImage, QPixmap, QPainter, QPen, QColor, QFontMetrics
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout,
                              QLabel, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStyle, QStyleOptionButton,
                              QTextBrowser, QVBoxLayout, QWidget, QPlainTextEdit, QMenu, QToolButton)

from .api_coach import ApiError
from .coach import CoachFeedback, validate_candidate_refinement_context
from .coach_actions import (
    ACTION_GROUP_LABELS,
    CANDIDATE_STEER_LABELS,
    CANDIDATE_STEER_ORDER,
    CoachActionItem,
    MaskCapacityError,
    build_candidate_refinement_context,
    build_candidate_steering_question,
    candidate_steer_available,
    candidate_style_drift,
    compose_action_subset,
    extract_action_items,
    format_refine_drift_notice,
    group_action_items,
    steering_header,
    values_after_action,
)
from .coach_agent import AgentReport, region_label
from .coach_scoring import candidate_rank_key, find_near_duplicate
from .budget import BudgetExceeded, SessionBudget
from .color_mixer import COLOR_KEYS, COLOR_NAMES
from .color_grading import WHEEL_FIELDS, WHEEL_NAMES
from .gradients import RadialGradient
from .i18n import (AGENT_FINALIZING, AGENT_REASONING, AGENT_RETRY_WAIT, agent_step_label,
                   get_language, localize_budget_reason, translate_control_title)
from .platform_support import ui_font_stack
from .telemetry import format_run_diagnostics_html, format_run_diagnostics_text, sanitize_trace_value, summarize_trace_diagnostics


class QuestionInput(QPlainTextEdit):
    """A bounded multi-line draft, submitted explicitly with Ctrl+Enter."""
    submitRequested = Signal()
    limit = 2000

    def __init__(self, parent=None):
        super().__init__(parent)
        self._trimming = False
        self.setTabChangesFocus(True)
        self.setAccessibleName("Question for coach")
        self.textChanged.connect(self._trim)
        # Wrapped lines in a pasted or suggested question count, too.
        self.document().documentLayout().documentSizeChanged.connect(self._resize_lines)
        self._resize_lines()

    def text(self):
        return self.toPlainText()

    def setText(self, text):
        self.setPlainText(text[:self.limit])

    def insert(self, text):
        available = self.limit - len(self.text()) + len(self.textCursor().selectedText())
        self.insertPlainText(text[:max(0, available)])

    def insertFromMimeData(self, source):
        self.insert(source.text())

    def _trim(self):
        if self._trimming or len(self.text()) <= self.limit:
            return
        from PySide6.QtGui import QTextCursor
        self._trimming = True
        cursor = self.textCursor()
        cursor.setPosition(len(self.text()[:self.limit].encode("utf-16-le"))//2)
        cursor.movePosition(QTextCursor.MoveOperation.End, QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        self._trimming = False

    def _resize_lines(self, *_):
        lines = min(4, max(2, self.document().lineCount()))
        height = self.fontMetrics().lineSpacing() * lines + 24
        if self.minimumHeight() != height:
            self.setFixedHeight(height)

    def sizeHint(self):
        size = super().sizeHint()
        size.setHeight(self.minimumHeight())
        return size

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.submitRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


def _text(value: str) -> str:
    return escape(value, quote=True).replace("\n", "<br>")


CONTROL_NAMES = {"exposure_ev": "Exposure", "white_balance": "White balance",
                 "raw_options": "White balance", "base_rendering": "Base rendering",
                 "composition": "Crop and straighten",
                 "highlights": "Highlights", "shadows": "Shadows",
                 "whites": "Whites", "blacks": "Blacks", "vibrance": "Vibrance",
                 "contrast": "Contrast", "saturation": "Saturation", "rgb_curve": "RGB curve"}
CONTROL_NAMES.update({'lens_corrections': 'Lens corrections',
                      'lens_corrections.distortion': 'Distortion',
                      'lens_corrections.vignetting_ev': 'Vignetting',
                      'lens_corrections.ca_red': 'CA Red/Cyan',
                      'lens_corrections.ca_blue': 'CA Blue/Yellow',
                      'detail': 'Detail',
                      'detail.sharpening': 'Sharpening',
                      'detail.masking': 'Edge masking',
                      'detail.luminance_nr': 'Luminance NR',
                      'detail.chroma_nr': 'Color NR'})
CONTROL_NAMES["color_mixer"] = "Color Mixer"
CONTROL_NAMES['local_gradients']='Local adjustments'
CONTROL_NAMES["spots"] = "Spot removal"
CONTROL_NAMES["presets"] = "Presets"
CONTROL_NAMES.update({f"color_mixer.{key}": f"Color Mixer · {name}" for key, name in zip(COLOR_KEYS, COLOR_NAMES)})
for _key, _name in zip(COLOR_KEYS, COLOR_NAMES):
    for _axis in ("hue", "saturation", "lightness"):
        CONTROL_NAMES[f"color_mixer.{_key}.{_axis}"] = f"Color Mixer · {_name} {_axis.title()}"
CONTROL_NAMES["color_grading"] = "Color Grading"
CONTROL_NAMES["color_grading.blend"] = "Color Grading · Blend"
CONTROL_NAMES["color_grading.balance"] = "Color Grading · Balance"
for _zone in WHEEL_NAMES:
    CONTROL_NAMES[f"color_grading.{_zone}"] = f"Color Grading · {_zone.title()}"
    for _field in WHEEL_FIELDS:
        CONTROL_NAMES[f"color_grading.{_zone}.{_field}"] = f"Color Grading · {_zone.title()} {_field.title()}"


_DUP_LABEL = re.compile(
    r"\b(Exposure|White balance|RGB curve)\s*\(\s*(exposure_ev|white_balance|rgb_curve|Exposure|White balance|RGB curve)\s*\)",
    re.I,
)
_DISPLAY_KEYS = sorted((k for k in CONTROL_NAMES if "." in k or "_" in k), key=len, reverse=True)
_DISPLAY_KEY_RE = re.compile(r"(?<![\w.])(" + "|".join(re.escape(k) for k in _DISPLAY_KEYS) + r")(?![\w.])")


def _display_text(value: str) -> str:
    # Display labels only; the original reply and request parameter names stay intact.
    def _collapse(match: re.Match[str]) -> str:
        inner = CONTROL_NAMES.get(match[2].lower(), match[2])
        return match[1] if inner.lower() == match[1].lower() else match[0]

    value = _DUP_LABEL.sub(_collapse, value)
    return _DISPLAY_KEY_RE.sub(lambda match: CONTROL_NAMES[match[1]], value)


_MASK_FIELD_NAMES = {
    "exposure_ev": ("Exposure", "曝光 Exposure"),
    "warmth": ("Warmth", "色温 Warmth"),
    "highlights": ("Highlights", "高光 Highlights"),
    "shadows": ("Shadows", "阴影 Shadows"),
    "angle": ("Angle", "角度 Angle"),
    "feather": ("Feather", "羽化 Feather"),
    "luma_min": ("Luma min", "亮度下限 Luma min"),
    "luma_max": ("Luma max", "亮度上限 Luma max"),
    "luma_feather": ("Range feather", "范围羽化 Range feather"),
}


def _display_mask_summary_segment(stripped: str, zh: bool) -> str | None:
    """Translate raw mask summary / fallback strings so Python booleans and English keys never leak."""
    if stripped == "Clear local masks":
        return "清除局部蒙版" if zh else "Clear local masks"
    m_local_list = re.match(r"^Local masks\s*\((\d+)\):\s*(.*)$", stripped)
    if m_local_list:
        return f"局部蒙版 ({m_local_list.group(1)})：{m_local_list.group(2)}" if zh else stripped
    m_mask_sum = re.match(
        r"^(.+?)\s+\((radial|linear)\)(?:\s+(\([^)]+\)\s*→\s*\([^)]+\)))?,\s*(exposure\s+.+)$",
        stripped,
    )
    if not m_mask_sum:
        return None
    name, kind_en, coords, attrs = m_mask_sum.groups()
    kind_text = ("径向" if kind_en == "radial" else "线性") if zh else kind_en
    formatted_attrs: list[str] = []
    for raw_tok in attrs.split(", "):
        tok = raw_tok.strip()
        if tok == "invert True":
            formatted_attrs.append("反向" if zh else "inverted")
        elif tok == "invert False":
            formatted_attrs.append("正向" if zh else "normal")
        elif tok == "edge-aware":
            formatted_attrs.append("边缘贴合" if zh else "edge-aware")
        elif tok.startswith("luma "):
            formatted_attrs.append(("亮度范围 " if zh else "luma ") + tok[5:])
        elif zh:
            for key_en, key_zh in (
                ("exposure ", "曝光 "),
                ("warmth ", "色温 "),
                ("highlights ", "高光 "),
                ("shadows ", "阴影 "),
                ("angle ", "角度 "),
                ("feather ", "羽化 "),
            ):
                if tok.startswith(key_en):
                    formatted_attrs.append(key_zh + tok[len(key_en):])
                    break
            else:
                formatted_attrs.append(tok)
        else:
            formatted_attrs.append(tok)
    coord_part = f" {coords}" if coords else ""
    sep = "，" if zh else ", "
    return f"{name} ({kind_text}){coord_part}{sep}{sep.join(formatted_attrs)}"


def _display_action_label(label: str, zh: bool = False) -> str:
    """Format one CoachAction label with human-readable parameter names while preserving targets."""
    parts: list[str] = []
    for segment in str(label or "").split(" · "):
        stripped = segment.strip()
        m_mask = re.match(r"^local_gradients\.[^.\s]+\.([a-z_]+)\s*(→\s*.*)$", stripped)
        if m_mask:
            field_pair = _MASK_FIELD_NAMES.get(m_mask.group(1))
            if field_pair is not None:
                prefix = "局部蒙版 · " if zh else "Local mask · "
                parts.append(f"{prefix}{field_pair[1 if zh else 0]} {m_mask.group(2)}")
                continue
        m_curve = re.match(r"^RGB curve\s*→\s*\((\(.*\))\)$", stripped)
        if m_curve:
            pts = len(re.findall(r"\([^()]+,\s*[^()]+\)", m_curve.group(1)))
            curve_title = translate_control_title("RGB curve", "zh" if zh else "en")
            parts.append(f"{curve_title}（{pts} 点）" if zh else f"{curve_title} ({pts} pts)")
            continue
        mask_translated = _display_mask_summary_segment(stripped, zh)
        if mask_translated is not None:
            parts.append(mask_translated)
            continue
        m = re.match(r"^([a-z][a-z0-9_.]*)\s*(→\s*.*)$", stripped)
        if m:
            key, rest = m.group(1), m.group(2)
            en_name = CONTROL_NAMES.get(key)
            if en_name is not None:
                display_name = translate_control_title(en_name, "zh" if zh else "en")
                parts.append(f"{display_name} {rest}")
                continue
        if stripped.startswith("RGB curve →"):
            curve_title = translate_control_title("RGB curve", "zh" if zh else "en")
            parts.append(curve_title + stripped[len("RGB curve"):])
            continue
        if stripped.startswith("White balance →"):
            wb_title = translate_control_title("White balance", "zh" if zh else "en")
            parts.append(wb_title + stripped[len("White balance"):])
            continue
        parts.append(_display_text(segment))
    return " · ".join(parts)


def _display_action_item_label(
    item: CoachActionItem,
    zh: bool = False,
    gradients=(),
) -> tuple[str, str]:
    """Return (compact_display_label, full_tooltip) for one CoachActionItem without raw keys."""
    full_tip = _display_action_label(item.label, zh)
    if item.kind == "append_mask" and hasattr(item.target_value, "name"):
        mask = item.target_value
        is_radial = isinstance(mask, RadialGradient)
        kind_text = ("径向" if zh else "radial") if is_radial else ("线性" if zh else "linear")
        ev = float(getattr(mask, "exposure_ev", 0.0))
        warmth = float(getattr(mask, "warmth", 0.0))
        notes = [f"{ev:+.2f} EV"]
        if abs(warmth) >= 0.01:
            notes.append(("色温 " if zh else "Warmth ") + f"{warmth:+.2f}")
        elif abs(float(getattr(mask, "shadows", 0.0))) >= 0.01:
            notes.append(("阴影 " if zh else "Shadows ") + f"{float(mask.shadows):+.2f}")
        elif abs(float(getattr(mask, "highlights", 0.0))) >= 0.01:
            notes.append(("高光 " if zh else "Highlights ") + f"{float(mask.highlights):+.2f}")
        compact = f"{mask.name} ({kind_text}) · {', '.join(notes)}"
        return compact, full_tip
    if item.kind == "patch_mask":
        mask_name = next(
            (g.name for g in gradients if getattr(g, "id", "") == item.mask_id),
            "局部蒙版" if zh else "Local mask",
        )
        prop = item.field_path[0] if item.field_path else ""
        pair = _MASK_FIELD_NAMES.get(prop)
        field_text = pair[1 if zh else 0] if pair is not None else prop
        unit = " EV" if prop == "exposure_ev" else ("°" if prop == "angle" else "")
        val = item.target_value
        val_text = f"{val:g}{unit}" if isinstance(val, (int, float)) and not isinstance(val, bool) else str(val)
        compact = f"{mask_name} · {field_text} → {val_text}"
        return compact, compact
    if item.parameter == "rgb_curve" and isinstance(item.target_value, (tuple, list)):
        pts = len(item.target_value)
        title = translate_control_title("RGB curve", "zh" if zh else "en")
        compact = f"{title}（{pts} 点）" if zh else f"{title} ({pts} pts)"
        return compact, full_tip
    if item.parameter in ("raw_options", "white_balance") and hasattr(item.target_value, "wb_mode"):
        wb = item.target_value
        title = translate_control_title("White balance", "zh" if zh else "en")
        mode_text = ("相机默认" if zh else "camera") if wb.wb_mode == "camera" else ("自定" if zh else "custom")
        compact = f"{title} → {mode_text}"
        return compact, full_tip
    return full_tip, full_tip


def _format_duration(ms: float) -> str:
    ms = max(0.0, float(ms))
    if ms >= 60_000.0:
        mins = int(ms // 60_000.0)
        secs = (ms % 60_000.0) / 1000.0
        return f"{mins}m {secs:.0f}s"
    if ms >= 1000.0:
        return f"{ms / 1000.0:.1f}s"
    return f"{ms:.0f}ms"


def _turn_number(name: str) -> str:
    match = re.search(r"turn_(\d+)", str(name or ""))
    return match.group(1) if match else ""


_TRANSPORT_STAGE_LABELS = {
    "connecting": ("Connecting securely (DNS/TCP/TLS)", "正在建立加密连接（DNS/TCP/TLS）"),
    "sending": ("Uploading photo previews & context", "正在上传照片预览与上下文"),
    "waiting": ("Waiting for model response", "正在等待模型响应"),
    "receiving": ("Receiving structured response", "正在接收模型回复"),
    "local_preparing": ("Preparing local engine and model", "正在准备本地推理引擎与模型"),
    "local_running": ("Loading local model & analyzing photo", "正在加载本地模型并分析照片"),
}


def format_live_agent_step(
    turn: int,
    max_turns: int,
    step_label: str,
    active_detail: str,
    stage: str,
    *,
    zh: bool = False,
) -> tuple[str, str]:
    """Return (active_step_line, stage_hint) for the live Coach activity timeline."""
    stage_pair = _TRANSPORT_STAGE_LABELS.get(stage)
    stage_text = (stage_pair[1] if zh else stage_pair[0]) if stage_pair else str(stage)
    if turn <= 0:
        step = "正在准备照片预览与上下文…" if zh else "Preparing photo previews & context…"
        return step, stage_text
    prefix = f"第 {turn}/{max_turns} 轮 · " if zh else f"Turn {turn}/{max_turns} · "
    if step_label in (AGENT_REASONING, AGENT_FINALIZING, AGENT_RETRY_WAIT):
        return prefix + agent_step_label(step_label, zh) + "…", "" if step_label == AGENT_RETRY_WAIT else stage_text
    if step_label in _TRANSPORT_STAGE_LABELS:
        return stage_text + "…", ""
    if step_label:
        tool_label = agent_step_label(step_label, zh)
        detail = active_detail
        if step_label == "propose_and_preview_trial" and active_detail:
            mapped = [CONTROL_NAMES.get(p.strip(), p.strip()) for p in active_detail.split(",") if p.strip()]
            if zh:
                mapped = [translate_control_title(name, "zh") for name in mapped]
            detail = ", ".join(mapped)
        if zh:
            msg = prefix + f"正在执行{tool_label}" + (f"（{detail}）" if detail else "") + "…"
            hint = "正在本地执行诊断或试调渲染工具…"
        else:
            msg = prefix + f"Running {tool_label}" + (f" ({detail})" if detail else "") + "…"
            hint = "Executing local diagnostic tool & checks…"
        return msg, hint
    return prefix + ("处理中…" if zh else "Working…"), stage_text


_ABORT_CODE_LABELS = {
    "budget_exhausted": ("session budget limit reached", "已达会话预算上限"),
    "rate_limit": ("provider rate limit", "服务商触发限流"),
    "timeout": ("request timed out", "请求超时"),
    "unavailable": ("provider unavailable", "服务商暂不可用"),
    "invalid_response": ("incomplete or invalid response", "返回结构不完整或无效"),
    "output_limit": ("output-token limit reached", "达到输出 Token 上限"),
    "http_error": ("provider HTTP error", "服务商返回 HTTP 错误"),
    "authentication": ("authentication failed", "身份验证失败"),
    "connection": ("connection failed", "连接失败"),
    "local_connection": ("local Ollama unreachable", "无法连接本机 Ollama"),
    "configuration": ("configuration error", "配置错误"),
    "busy": ("previous connection still closing", "上一连接仍在关闭中"),
}


def _extract_abort_info(
    feedback: CoachFeedback | None,
    *,
    forbidden_literals: tuple[str, ...] = (),
) -> tuple[str, str] | None:
    """Return (abort_span_name, sanitized_reason) for the latest abort span on feedback, if any."""
    if feedback is None:
        return None
    for span in reversed(tuple(getattr(feedback, "agent_trace", ()) or ())):
        if str(getattr(span, "node", "") or "") == "abort":
            name = str(getattr(span, "name", "") or "abort")
            detail = getattr(span, "detail", {}) or {}
            raw_reason = str(detail.get("reason") or "") if isinstance(detail, dict) else ""
            safe_reason = str(sanitize_trace_value(raw_reason, forbidden_literals=forbidden_literals)) if raw_reason else ""
            return name, safe_reason.strip()
    return None


def _format_abort_span_label(name: str, zh: bool) -> str:
    cleaned = str(name or "").strip()
    if cleaned == "budget_exhausted":
        return "已达会话预算上限" if zh else "session budget limit reached"
    match_turn = re.match(r"^turn_(\d+)_([a-z_]+)$", cleaned)
    if match_turn:
        t_num, code = match_turn.group(1), match_turn.group(2)
        pair = _ABORT_CODE_LABELS.get(code)
        code_txt = (pair[1] if zh else pair[0]) if pair is not None else code.replace("_", " ")
        return f"第 {t_num} 轮{code_txt}" if zh else f"Turn {t_num} {code_txt}"
    pair = _ABORT_CODE_LABELS.get(cleaned)
    if pair is not None:
        return pair[1] if zh else pair[0]
    return cleaned.replace("_", " ") or ("提前中止" if zh else "stopped early")


def format_abort_reason_text(
    abort_name: str,
    raw_reason: str,
    *,
    zh: bool = False,
    forbidden_literals: tuple[str, ...] = (),
) -> str:
    """Format a sanitized, bilingual explanation for an abort span."""
    safe_reason = str(sanitize_trace_value(raw_reason, forbidden_literals=forbidden_literals)).strip() if raw_reason else ""
    if abort_name == "budget_exhausted" and safe_reason:
        return localize_budget_reason(safe_reason, zh=zh)
    if zh and abort_name and abort_name != "budget_exhausted":
        localized_code = _format_abort_span_label(abort_name, True)
        if abort_name in _ABORT_CODE_LABELS or re.match(r"^turn_\d+_[a-z_]+$", abort_name):
            return localized_code
    if safe_reason:
        return localize_budget_reason(safe_reason, zh=zh)
    return _format_abort_span_label(abort_name, zh)


def build_budget_shortfall_notice(
    reason: str,
    *,
    cancelled: bool = False,
    is_local: bool = False,
    is_text_probe: bool = False,
    show_diagnostics_link: bool = True,
    forbidden_literals: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build a structured bilingual notice for pre-send session budget blocks or shortfall cancellations."""
    safe_raw = str(sanitize_trace_value(str(reason or ""), forbidden_literals=forbidden_literals)).strip()
    detail_en = localize_budget_reason(safe_raw, zh=False) or "Session budget limit reached."
    detail_zh = localize_budget_reason(safe_raw, zh=True) or "已达当前会话预算上限。"
    if cancelled:
        title_en = "Request cancelled · Session budget insufficient"
        title_zh = "已取消发送 · 会话预算不足"
        summary_en = "Cancelled · Session budget insufficient"
        summary_zh = "已取消 · 会话预算不足"
        footer_en = "No API attempt was made. Editing remains available."
        footer_zh = "未发起任何 API 请求，可继续编辑照片。"
        kind = "cancelled"
    else:
        title_en = "Local request limit reached" if is_local else "Session budget limit reached"
        title_zh = "已达本机请求次数上限" if is_local else "已达当前会话预算上限"
        summary_en = "Local limit reached · Adjust settings" if is_local else "Session budget reached · Adjust budget"
        summary_zh = "本机请求已达上限 · 请调整设置" if is_local else "会话预算已满 · 请调整预算"
        footer_en = (
            "No request was sent. Raise the limit in Local AI or continue editing."
            if is_local
            else "No request was sent. Raise your session budget or continue editing."
        )
        footer_zh = (
            "未发送请求，可在本地模型设置中调整上限，或继续编辑照片。"
            if is_local
            else "未发送请求，可在连接设置中提高会话预算，或继续编辑照片。"
        )
        kind = "budget"
    return {
        "kind": kind,
        "title_en": title_en,
        "title_zh": title_zh,
        "detail_en": detail_en,
        "detail_zh": detail_zh,
        "footer_en": footer_en,
        "footer_zh": footer_zh,
        "summary_en": summary_en,
        "summary_zh": summary_zh,
        "show_diagnostics_link": bool(show_diagnostics_link and not is_text_probe),
        "show_budget_link": True,
        "budget_action_kind": "local_ai" if is_local else "budget",
    }


def build_single_photo_error_notice(
    error: BaseException | None,
    *,
    protocol: str = "",
    is_text_probe: bool = False,
    forbidden_literals: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build a sanitized, bilingual structured notice for single-photo Coach failures and budget aborts."""
    from .coach_ui import format_ui_error

    is_local = protocol == "ollama"
    budget_exc: BudgetExceeded | None = None
    if isinstance(error, BudgetExceeded):
        budget_exc = error
    elif isinstance(error, ApiError) and error.code == "rate_limit" and isinstance(error.__cause__, BudgetExceeded):
        budget_exc = error.__cause__

    show_diag = not is_text_probe
    show_budget = False
    budget_kind = "local_ai" if is_local else "budget"
    kind = "error"

    if budget_exc is not None:
        safe_raw = str(sanitize_trace_value(str(budget_exc), forbidden_literals=forbidden_literals)).strip()
        detail_en = localize_budget_reason(safe_raw, zh=False) or "Session budget limit reached."
        detail_zh = localize_budget_reason(safe_raw, zh=True) or "已达当前会话预算上限。"
        title_en = "Local request limit reached" if is_local else "Stopped early · Session budget reached"
        title_zh = "已达本机请求上限" if is_local else "提前中止 · 会话预算已满"
        summary_en = "Budget limit reached · See diagnostics"
        summary_zh = "预算已满 · 可查看诊断"
        kind = "budget"
        show_budget = True
    elif isinstance(error, ApiError):
        detail_zh = str(sanitize_trace_value(format_ui_error(error, zh=True), forbidden_literals=forbidden_literals)).strip()
        if is_local:
            title_en = "Local analysis failed"
            title_zh = "本地模型分析失败"
            summary_en = "Local analysis failed · See diagnostics"
            summary_zh = "本地分析失败 · 可查看诊断"
            detail_en = "Local analysis failed. Open Local AI to check the engine, model verification and request limit. " + str(error)
            detail_zh = "本地分析失败。请打开本地模型检查引擎、模型校验与请求上限。" + detail_zh
            show_budget = True
            budget_kind = "local_ai"
        elif error.code == "authentication":
            title_en = "Authentication failed"
            title_zh = "身份验证失败"
            summary_en = "Authentication failed · Check connection"
            summary_zh = "身份验证失败 · 请检查连接"
            detail_en = "Authentication failed. Check your API key and permissions in Connection settings."
            show_budget = True
            budget_kind = "connection"
        elif error.code == "rate_limit":
            title_en = "Provider rate limit reached"
            title_zh = "服务商触发限流"
            summary_en = "Rate limit reached · Try later"
            summary_zh = "服务商限流 · 请稍后重试"
            detail_en = "Rate limit reached. Please wait a moment before sending another request."
        elif error.code == "timeout":
            title_en = "Request timed out"
            title_zh = "请求超时"
            summary_en = "Request timed out · See diagnostics"
            summary_zh = "请求超时 · 可查看诊断"
            if error.transport_stage:
                detail_en = str(error)
            else:
                limit = f" ({error.timeout_seconds:g}s)" if error.timeout_seconds is not None else ""
                detail_en = f"Request timed out{limit}. Check your internet connection or increase timeout in Connection settings."
            show_budget = True
            budget_kind = "connection"
        elif error.http_status == 503 or error.code == "unavailable":
            status = f"HTTP {error.http_status}: " if error.http_status else ""
            title_en = "Provider temporarily unavailable"
            title_zh = "服务商暂不可用"
            summary_en = "Provider unavailable · Try later"
            summary_zh = "服务商暂不可用 · 请稍后重试"
            detail_en = f"{status}Provider service is temporarily unavailable. Your connection settings are unchanged. Try again later."
        elif error.code in ("output_limit", "invalid_response"):
            kind = "aborted"
            title_en = "Stopped early · Incomplete response"
            title_zh = "提前中止 · 回复不完整"
            summary_en = "Stopped early · Incomplete response"
            summary_zh = "提前中止 · 回复不完整"
            detail_en = str(error)
        else:
            title_en = "Analysis unavailable"
            title_zh = "分析未完成"
            summary_en = "Analysis unavailable · See diagnostics"
            summary_zh = "分析未完成 · 可查看诊断"
            detail_en = str(error)
        detail_en = str(sanitize_trace_value(detail_en, forbidden_literals=forbidden_literals)).strip()
    else:
        # Never expose arbitrary provider/transport exception strings.
        title_en = "Analysis failed"
        title_zh = "分析失败"
        summary_en = "Analysis unavailable · See diagnostics"
        summary_zh = "分析未完成 · 可查看诊断"
        detail_en = "Analysis failed or returned invalid feedback."
        detail_zh = "分析失败或返回了无效反馈。"

    footer_en = "Editing remains available."
    footer_zh = "可继续编辑照片。"
    if is_text_probe:
        detail_en = "Text-only test failed. " + detail_en + " No photo or edit data was sent."
        detail_zh = "纯文本测试失败。" + detail_zh + " 未发送照片或编辑数据。"
        show_diag = False

    return {
        "kind": kind,
        "title_en": title_en,
        "title_zh": title_zh,
        "detail_en": detail_en,
        "detail_zh": detail_zh,
        "footer_en": footer_en,
        "footer_zh": footer_zh,
        "summary_en": summary_en,
        "summary_zh": summary_zh,
        "show_diagnostics_link": show_diag,
        "show_budget_link": show_budget,
        "budget_action_kind": budget_kind,
    }


def format_agent_step_line(span, zh: bool = False, *, include_duration: bool = True) -> str:
    """Format one TraceSpan into a concise, human-readable timeline step line."""
    node = str(getattr(span, "node", "") or "")
    name = str(getattr(span, "name", "") or "")
    status = str(getattr(span, "status", "ok") or "ok")
    duration_ms = float(getattr(span, "duration_ms", 0.0) or 0.0)
    detail = getattr(span, "detail", {}) or {}
    if not isinstance(detail, dict):
        detail = {}

    text = name
    if node == "observe":
        tools_n = detail.get("tools")
        if zh:
            text = "已准备照片预览与编辑上下文" + (f"（{tools_n} 个可用工具）" if tools_n else "")
            if detail.get("is_follow_up"):
                text += " · 效果复盘"
            if detail.get("has_candidate_refinement"):
                text += " · 候选微调"
        else:
            text = "Prepared photo previews & editing context" + (f" ({tools_n} tools)" if tools_n else "")
            if detail.get("is_follow_up"):
                text += " · follow-up"
            if detail.get("has_candidate_refinement"):
                text += " · candidate refine"
    elif node == "reason":
        t_num = _turn_number(name)
        prefix = (f"第 {t_num} 轮 · " if t_num else "") if zh else (f"Turn {t_num} · " if t_num else "")
        calls = detail.get("calls")
        if isinstance(calls, (list, tuple)) and calls:
            joined = ", ".join(agent_step_label(str(c), zh) for c in calls)
            text = prefix + (f"规划调用工具：{joined}" if zh else f"Planned tools: {joined}")
        elif name.endswith("_final"):
            text = prefix + ("生成结构化修图建议" if zh else "Synthesized structured coaching guidance")
        elif name.endswith("_prose"):
            text = prefix + ("回复未符合 JSON 结构，请求重试格式" if zh else "Unstructured reply; requesting strict JSON")
        else:
            text = prefix + ("推理分析" if zh else "Reasoning step")
    elif node in ("tool_call", "trial_render"):
        if name == "inspect_region_100pct":
            x = detail.get("x_norm")
            y = detail.get("y_norm")
            coord = f" ({float(x):.2f}, {float(y):.2f})" if x is not None and y is not None else ""
            text = (f"查验 100% 原生局部细节{coord}" if zh
                    else f"Inspected 100% native RAW crop{' at' + coord if coord else ''}")
        elif name == "inspect_raw_headroom":
            x = detail.get("x_norm")
            y = detail.get("y_norm")
            coord = f" ({float(x):.2f}, {float(y):.2f})" if x is not None and y is not None else ""
            text = (f"检测 Bayer CFA 传感器高光余量{coord}" if zh
                    else f"Checked Bayer CFA highlight headroom{' at' + coord if coord else ''}")
        elif name == "analyze_color_zones":
            region = detail.get("region", "whole")
            text = (f"分析 8 色相带与 CIELAB 色彩分布 ({region})" if zh
                    else f"Analyzed 8-band HSL & CIELAB color zones ({region})")
        elif name == "inspect_region_diagnostics":
            box = detail.get("box")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                coord = f" [{float(box[0]):.2f}, {float(box[1]):.2f}, {float(box[2]):.2f}, {float(box[3]):.2f}]"
            else:
                coord = "（画布选区）" if zh else " (selected region)"
            text = (
                f"诊断局部选区影调、溢出与光晕风险{coord}"
                if zh
                else f"Diagnosed local region luminance, clipping & halo risk{coord}"
            )
        elif name == "detect_scene_lighting_anchors":
            text = "检测画面光源锚点与前景主体 [1..N]" if zh else "Detected lighting anchors & subject boxes [1..N]"
        elif name == "build_lighting_rig":
            recipe = str(detail.get("recipe", "spotlight") or "spotlight")
            direction = str(detail.get("direction", "auto") or "auto")
            text = (f"生成 3D 布光配方（{recipe}, {direction}）" if zh
                    else f"Built 3D lighting rig ({recipe}, {direction})")
        elif name == "search_editing_playbook":
            query = str(detail.get("query", "") or "")
            if zh:
                text = f"检索修图知识库：{query}" if query else "检索修图知识库"
            else:
                text = f"Searched editing playbook: {query}" if query else "Searched editing playbook"
        elif name == "inspect_presets_and_snapshots":
            scope = str(detail.get("scope", "all") or "all")
            scope_zh = {"all": "全部预设与快照", "presets": "调色预设", "snapshots": "历史快照"}.get(scope, scope)
            scope_en = {"all": "presets & snapshots", "presets": "presets", "snapshots": "snapshots"}.get(scope, scope)
            text = (f"查询只读目录（{scope_zh}）" if zh else f"Inspected read-only {scope_en} inventory")
        elif name == "propose_and_preview_trial":
            raw_params = detail.get("params") or ()
            nice_params = [CONTROL_NAMES.get(str(p), str(p)) for p in raw_params]
            joined = ", ".join(nice_params)
            if zh:
                text = f"渲染沙盒试调预览（{joined}）" if joined else "渲染沙盒试调预览"
            else:
                text = f"Rendered sandbox trial preview ({joined})" if joined else "Rendered sandbox trial preview"
        if status != "ok" and detail.get("error"):
            err = str(detail["error"])
            if name == "propose_and_preview_trial" and err == "action_conflict":
                text = "试调渲染前拦截（参数冲突）" if zh else "Trial blocked before rendering (conflicting actions)"
            elif name == "propose_and_preview_trial" and err in ("invalid_arguments", "invalid_proposal"):
                text = "试调参数未通过校验" if zh else "Trial rejected before rendering"
            validation = " · ".join(str(detail[key]) for key in ("validation_field", "validation_reason") if detail.get(key))
            text += f" [{err} · {validation}]" if validation else f" [{err}]"
    elif node == "reflect":
        score_val = detail.get("score")
        score_suffix = f" ({float(score_val):.1f}/100)" if isinstance(score_val, (int, float)) and not isinstance(score_val, bool) else ""
        if name == "backtrack_to_best":
            from_idx = detail.get("from_trial_index")
            to_idx = detail.get("to_trial_index")
            if detail.get("reason") == "final_steering_drift":
                text = f"按微调要求回溯至第 {to_idx} 次试调" if zh else f"Restored Trial #{to_idx} to match your request"
            elif detail.get("reason") == "final_trajectory_drift":
                text = f"回溯至第 {to_idx} 次试调以避免过度调整或风格偏移" if zh else f"Restored Trial #{to_idx} to avoid edit or style drift"
            elif zh:
                text = (
                    f"自动从第 {from_idx} 次试调回溯至更稳健的第 {to_idx} 次试调"
                    if from_idx is not None and to_idx is not None
                    else f"自动选用更稳健的第 {to_idx} 次试调"
                )
            else:
                text = (
                    f"Auto-backtracked from Trial #{from_idx} to stronger Trial #{to_idx}"
                    if from_idx is not None and to_idx is not None
                    else f"Selected stronger Trial #{to_idx}"
                )
        elif name == "reedit_converged":
            best_idx = detail.get("best_trial_index")
            if zh:
                text = (
                    f"参数微调已收敛 · 输出最优第 {best_idx} 次试调"
                    if best_idx is not None
                    else "参数微调已收敛 · 输出最优试调"
                )
            else:
                text = (
                    f"Re-edit converged · Finalizing best verified Trial #{best_idx}"
                    if best_idx is not None
                    else "Re-edit converged · Finalizing best verified trial"
                )
        elif name == "oscillation_detected":
            best_idx = detail.get("best_trial_index")
            if zh:
                text = (
                    f"检测到参数来回振荡 · 收敛至最佳第 {best_idx} 次试调"
                    if best_idx is not None
                    else "检测到参数来回振荡 · 触发最终收敛"
                )
            else:
                text = (
                    f"Parameter oscillation detected · Converging to Trial #{best_idx}"
                    if best_idx is not None
                    else "Parameter oscillation detected · Forcing convergence"
                )
        elif status == "ok":
            text = ("核验试调质量指标 · 通过" if zh else "Verified trial quality checks · Passed") + score_suffix
        else:
            reasons = ", ".join(str(r) for r in (detail.get("reasons") or ())[:2])
            if zh:
                text = (f"试调自检发现问题（{reasons}）· 触发参数自修复" if reasons else "试调自检未通过 · 触发参数自修复") + score_suffix
            else:
                text = (f"Trial self-check flagged issue ({reasons}) · Queued self-repair" if reasons else "Trial self-check flagged issue · Queued self-repair") + score_suffix
    elif node == "finalize":
        text = "完成建议核验并输出" if zh else "Finalized verified coaching advice"
    elif node == "abort":
        reason_label = _format_abort_span_label(name, zh)
        text = f"提前中止（{reason_label}）" if zh else f"Stopped early ({reason_label})"

    if include_duration and duration_ms > 0:
        return f"{text} · {_format_duration(duration_ms)}"
    return text


_TRACE_DISCLOSURE_COLLAPSED = "►"
_TRACE_DISCLOSURE_EXPANDED = "▼"
_TRACE_ICON_OK = "●"
_TRACE_ICON_BLOCKED = "◆"
_TRACE_ICON_ERROR = "!"
_TRACE_ICON_FONT = f"font-family:{ui_font_stack()};"


def _span_icon_and_color(status: str) -> tuple[str, str]:
    if status == "ok":
        return _TRACE_ICON_OK, "#8fd19e"
    if status == "blocked":
        return _TRACE_ICON_BLOCKED, "#f1c58c"
    return _TRACE_ICON_ERROR, "#f08b8b"


def _render_trace_tree_html(spans, zh: bool, *, active_step_line: str = "", stage_hint: str = "") -> str:
    rows: list[str] = []
    for span in spans or ():
        icon, color = _span_icon_and_color(str(getattr(span, "status", "ok") or "ok"))
        body = format_agent_step_line(span, zh, include_duration=False)
        duration_ms = float(getattr(span, "duration_ms", 0.0) or 0.0)
        dur_html = f' <span style="color:#8a8a8a;">· {_text(_format_duration(duration_ms))}</span>' if duration_ms > 0 else ""
        node = str(getattr(span, "node", "") or "")
        indent = "14px" if node in ("tool_call", "trial_render", "reflect") else "0px"
        if icon in (_TRACE_ICON_OK, _TRACE_ICON_BLOCKED):
            icon_html = f'<span style="{_TRACE_ICON_FONT} color:{color}; font-size:10px;">{_text(icon)}</span> '
        else:
            icon_html = f'<span style="{_TRACE_ICON_FONT} color:{color}; font-size:11px; font-weight:bold;">{_text(icon)}&nbsp;</span> '
        rows.append(
            f'<p style="margin:1px 0 2px {indent}; color:#cccccc; font-size:12px;">'
            f'{icon_html}'
            f'{_text(body)}{dur_html}</p>'
        )
    if active_step_line:
        rows.append(
            f'<p style="margin:2px 0 1px 0px; color:#9fc6ff; font-size:12px;">'
            f'<span style="{_TRACE_ICON_FONT} font-size:11px;">{_TRACE_DISCLOSURE_COLLAPSED}</span> {_text(active_step_line)}</p>'
        )
    if stage_hint:
        rows.append(
            f'<p style="margin:1px 0 1px 14px; color:#9a9a9a; font-size:11px;">'
            f'{_text(stage_hint)}</p>'
        )
    if not rows:
        return ""
    return (
        '<table border="0" cellspacing="0" cellpadding="0" style="margin:2px 0 6px 4px;">'
        '<tr>'
        '<td width="2" bgcolor="#435266"></td>'
        '<td style="padding-left:9px;">'
        + "".join(rows)
        + '</td></tr></table>'
    )


def agent_trace_summary(trace, zh: bool = False) -> str:
    """Build a concise one-line Agent v2 badge from TraceSpan records."""
    spans = tuple(trace or ())
    if not spans:
        return ""
    turns = sum(1 for s in spans if getattr(s, "node", "") == "reason")
    raw_tools = [
        str(getattr(s, "name", "") or "tool")
        for s in spans
        if getattr(s, "node", "") in ("tool_call", "trial_render")
    ]
    unique_tools: list[str] = []
    for name in raw_tools:
        friendly = agent_step_label(name, zh)
        if friendly not in unique_tools:
            unique_tools.append(friendly)
    reflect_statuses = [
        str(getattr(s, "status", ""))
        for s in spans
        if getattr(s, "node", "") == "reflect"
    ]
    shown_tools = unique_tools[:4]
    tools_chain = " → ".join(shown_tools)
    if len(unique_tools) > 4:
        tools_chain += f" (+{len(unique_tools) - 4})"
    reflect_label = ""
    if reflect_statuses:
        if reflect_statuses[-1] == "ok" and any(st == "blocked" for st in reflect_statuses[:-1]):
            reflect_label = "试调自检：已自修复" if zh else "Trial self-check: repaired"
        elif reflect_statuses[-1] == "ok":
            reflect_label = "试调自检：通过" if zh else "Trial self-check: passed"
        else:
            reflect_label = "试调自检：需复核" if zh else "Trial self-check: needs review"
    abort_names = [
        str(getattr(s, "name", "") or "")
        for s in spans
        if getattr(s, "node", "") == "abort"
    ]
    abort_label = ""
    if abort_names:
        if abort_names[-1] == "budget_exhausted":
            abort_label = "预算已满提前结束" if zh else "budget limit"
        else:
            abort_label = "提前中止" if zh else "stopped early"
    if zh:
        parts = ["智能体 v2"]
        if turns:
            parts.append(f"{turns} 轮")
        if raw_tools:
            parts.append(f"{len(raw_tools)} 次工具：{tools_chain}")
        else:
            parts.append("0 次工具")
        if reflect_label:
            parts.append(reflect_label)
        if abort_label:
            parts.append(abort_label)
        return " · ".join(parts)
    parts = ["Agent v2"]
    if turns:
        parts.append(f"{turns} turn" if turns == 1 else f"{turns} turns")
    if raw_tools:
        noun = "tool" if len(raw_tools) == 1 else "tools"
        parts.append(f"{len(raw_tools)} {noun}: {tools_chain}")
    else:
        parts.append("0 tools")
    if reflect_label:
        parts.append(reflect_label)
    if abort_label:
        parts.append(abort_label)
    return " · ".join(parts)


def _friendly_follow_up_param(param: str, zh: bool) -> str:
    extra = {
        "base_rendering": ("Base rendering", "基础渲染 Base rendering"),
        "goal": ("Editing goal", "编辑目标"),
        "white_balance": ("White balance", "白平衡 White balance"),
        "composition": ("Crop / Straighten", "裁剪与拉直 Crop"),
        "rgb_curve": ("RGB curve", "RGB 曲线"),
        "local_gradients": ("Local adjustments", "局部蒙版 Local"),
        "spots": ("Spot removal", "污点修复 Spots"),
        "color_mixer": ("Color Mixer", "混色器 Color Mixer"),
        "color_grading": ("Color Grading", "色彩分级 Color Grading"),
    }
    if param in extra:
        return extra[param][1 if zh else 0]
    en_label = CONTROL_NAMES.get(param)
    if en_label is None:
        return param.replace("_", " ").title()
    if zh:
        from .i18n import translate_parameter_name
        return translate_parameter_name(en_label, "zh")
    return en_label


def _format_follow_up_banner(follow_up: dict | None, zh: bool) -> tuple[str, str]:
    if not isinstance(follow_up, dict):
        return "", ""
    prior = follow_up.get("prior_advice") or {}
    prior_v = prior.get("state_version", 0)
    curr_v = follow_up.get("current_state_version", prior_v)
    deltas = follow_up.get("parameter_deltas") or []
    changed_names: list[str] = []
    for item in deltas:
        if isinstance(item, dict) and item.get("parameter"):
            label = _friendly_follow_up_param(str(item["parameter"]), zh)
            if label not in changed_names:
                changed_names.append(label)
    undo_n = int(follow_up.get("undo_count", 0) or 0)
    redo_n = int(follow_up.get("redo_count", 0) or 0)
    reset_n = int(follow_up.get("reset_count", 0) or 0)
    reverted = bool(follow_up.get("reverted_to_prior_parameters"))

    if zh:
        title = f"效果复盘 · v{prior_v} → v{curr_v}"
        if reverted:
            status = "已撤回至上一轮建议前参数"
        elif changed_names:
            more = f" (+{len(changed_names) - 3})" if len(changed_names) > 3 else ""
            status = "变更：" + "、".join(changed_names[:3]) + more
        else:
            status = "无净参数变化"
        ops = []
        if undo_n:
            ops.append(f"撤销 {undo_n} 次")
        if redo_n:
            ops.append(f"重做 {redo_n} 次")
        if reset_n:
            ops.append(f"重置 {reset_n} 次")
        if ops:
            status += " · " + " / ".join(ops)
        prior_desc = str(prior.get("objective") or prior.get("next_step") or "").strip()
        prior_line = f"上一轮建议 (v{prior_v})：{prior_desc}" if prior_desc else ""
    else:
        title = f"Follow-up review · v{prior_v} → v{curr_v}"
        if reverted:
            status = "reverted to prior parameters"
        elif changed_names:
            more = f" (+{len(changed_names) - 3})" if len(changed_names) > 3 else ""
            status = "changed: " + ", ".join(changed_names[:3]) + more
        else:
            status = "no net parameter change"
        ops = []
        if undo_n:
            ops.append(f"{undo_n} undo")
        if redo_n:
            ops.append(f"{redo_n} redo")
        if reset_n:
            ops.append(f"{reset_n} reset")
        if ops:
            status += " · " + ", ".join(ops)
        prior_desc = str(prior.get("objective") or prior.get("next_step") or "").strip()
        prior_line = f"Prior advice (v{prior_v}): {prior_desc}" if prior_desc else ""
    return f"{title} · {status}", prior_line


def _body(value: str) -> str:
    return _text(_display_text(value))


def related_control(next_step: str, gradients=()) -> str | None:
    """Offer navigation only for one unambiguous, supported control name."""
    scan = re.sub(r"\bhigh[- ]contrast\s+b&w\b", "bw_starter_look", next_step, flags=re.I)
    scan_presets = re.sub(
        r"\b(?:camera[ _]raw(?:\s+\w+){0,4}|detail|lighting|zoom)\s+presets?\b|默认细节(?:预设)?|布光预设|缩放预设",
        "",
        scan,
        flags=re.I,
    )
    preset_pattern = (
        r"\b(?:look[ _]presets?|starter[ _]looks?|preset[ _]bundles?|presets?|"
        r"warm[ _]film|crisp[ _]editorial|muted[ _]matte|bw_starter_look|cool[ _]twilight)\b|"
        r"调色预设|内置预设|风格预设|用户预设|暖调胶片|清透纪实|柔和雾感|高反差黑白|冷调蓝时|预设包"
    )
    has_preset_mention = bool(re.search(preset_pattern, scan_presets, re.I))
    if has_preset_mention:
        # Strip non-destructive restraint clauses ("leave Apply WB/masks off",
        # "preserving crop, spots, distortion, CA") so "presets" stays unambiguous
        # without hiding genuine multi-control instructions (", and adjust Sharpening").
        scan = re.sub(
            r"(?:(?:keep(?:ing)?|leav(?:e|ing)|while\s+leav(?:e|ing)|with)\s+)?"
            r"\b(?:apply[ _]+(?:wb|white[ _]balance|masks?)|wb/masks?)\b"
            r"(?:\s*(?:,|/|and|or)\s*(?:apply[ _]+)?(?:wb|white[ _]balance|masks?))*"
            r"[^,.;!\n]{0,55}(?:\bunless\b[^.;!\n]{0,90})?",
            " ",
            scan,
            flags=re.I,
        )
        scan = re.sub(
            r"(?:without\s+(?:altering|changing|modifying|touching|overwriting|affecting|replacing)|"
            r"preserv(?:e|es|ing)|keeps?\s+target|leav(?:e|es|ing)\s+(?:target|existing|photo)|"
            r"does\s+not\s+(?:alter|change|modify|touch|affect|overwrite)|"
            r"never\s+(?:alter|change|modify|touch|overwrite)|stays?\s+intact)"
            r"(?:(?!,\s*(?:then|and)\s+(?:adjust|tweak|lower|raise|set|try|open|add|use|enable|"
            r"increase|decrease|reduce|refine|pull|push|nudge|dial))[^.;!\n]){0,110}",
            " ",
            scan,
            flags=re.I,
        )
        scan = re.sub(
            r"(?:不勾选|不要勾选|保持未勾选|保留(?:照片|原|目标)?|不影响|不改变|不修改|不会改动)"
            r"(?:(?!，(?:然后|再|并|调整|调节|降|升|增|减|加|开启|使用))[^。；！？\n]){0,45}",
            " ",
            scan,
        )
    if re.search(
        r'\b(?:gradient|mask|radial|brush|local adjustment|spotlight|key light|sunbeam|window light|backlight glow|sky filter|foreground fill)s?\b|'
        r'渐变|蒙版|局部|径向|椭圆|画笔|人造光|聚光|主光|丁达尔|耶稣光|窗户光|侧光|逆光',
        scan, re.I
    ):
        matches=[g for g in gradients if re.search(r'(?<!\w)'+re.escape(g.name)+r'(?!\w)',next_step,re.I) or
                 re.search(r'(?<!\w)'+re.escape(g.id)+r'(?!\w)',next_step)]
        early_target = f'local_gradients.{matches[0].id}' if len(matches)==1 else 'local_gradients'
        return None if has_preset_mention else early_target
    if re.search(
        r"\b(?:spot[ _](?:removal|size|feather|opacity)|heal(?:ing)?|sensor[ _]dust|blemish(?:es)?|clone[ _]spot)s?\b|污点|瑕疵",
        scan,
        re.I,
    ):
        return None if has_preset_mention else "spots"
    generic_ca = bool(re.search(
        r'\b(?:chromatic[ _]aberrations?|lateral[ _]ca|(?:color|purple)[ _]fring(?:e|ing)|defring(?:e|ing)|(?:red[/ -]?cyan|blue[/ -]?yellow)[ _]+(?:ca|fring(?:e|ing)|aberration))\b|色差|紫边|彩边',
        scan,
        re.I,
    ))
    generic_lens = bool(re.search(r'\blens[ _]corrections?\b|镜头校正', scan, re.I))
    has_lens_context = generic_ca or generic_lens
    lens_targets = [
        name for name, pattern in (
            ('distortion', r'\bdistortion\b|畸变'),
            ('vignetting_ev', r'\bvignett(?:e|ing)(?:_ev)?\b|暗角'),
            ('ca_red', r'\bca_red\b|\bca[ _]+red[/ -]?cyan\b|红[/ ]?青色差'
                       + (r'|\bred[/ -]?cyan\b' if has_lens_context else '')),
            ('ca_blue', r'\bca_blue\b|\bca[ _]+blue[/ -]?yellow\b|蓝[/ ]?黄色差'
                        + (r'|\bblue[/ -]?yellow\b' if has_lens_context else '')),
        )
        if re.search(pattern, scan, re.I)
    ]
    if lens_targets or has_lens_context:
        if len(lens_targets) == 1 and (not generic_ca or lens_targets[0] in ('ca_red', 'ca_blue')):
            early_target = 'lens_corrections.' + lens_targets[0]
        else:
            early_target = 'lens_corrections'
        return None if has_preset_mention else early_target
    detail_targets = [name for name, pattern in (
        ('sharpening', r'(?<!\btry )\bsharpen(?:ing)?\b|锐化'),
        ('masking', r'\b(?:edge[ _])?masking\b|边缘蒙版'),
        ('luminance_nr', r'\b(?:luminance[ _](?:nr|noise)|luma[ _]nr)\b|明度降噪'),
        ('chroma_nr', r'\b(?:color[ _](?:nr|noise)|chroma[ _](?:nr|noise))\b|彩噪|彩色降噪'))
        if re.search(pattern, scan, re.I)]
    if detail_targets:
        early_target = 'detail.' + detail_targets[0] if len(detail_targets) == 1 else 'detail'
        return None if has_preset_mention else early_target
    if re.search(r"\b(?:color[ _]mixer|hsl)\b|颜色混合器|分色", scan, re.I):
        colors = [key for key in COLOR_KEYS if re.search(rf"\b{key}\b", scan, re.I)]
        chinese_colors = dict(zip(COLOR_KEYS, ("红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "洋红")))
        colors = list(dict.fromkeys(colors + [key for key, text in chinese_colors.items() if text in scan]))
        early_target = f"color_mixer.{colors[0]}" if len(colors) == 1 else "color_mixer"
        return None if has_preset_mention else early_target
    if re.search(r"\b(?:color[ _]grading|split[ _]ton(?:e|ing))\b|色彩分级|分离色调", scan, re.I):
        zones = [
            zone for zone, pat in (
                ("shadows", r"\bshadows?\b|阴影|暗部"),
                ("midtones", r"\bmidtones?\b|中间调|中灰"),
                ("highlights", r"\bhighlights?\b|高光|亮部"),
            )
            if re.search(pat, scan, re.I)
        ]
        shared = [
            key for key, pat in (
                ("blend", r"\bblend\b|混合"),
                ("balance", r"(?<!white[ _])\bbalance\b|(?<!白)平衡"),
            )
            if re.search(pat, scan, re.I)
        ]
        if len(zones) == 1 and not shared:
            early_target = f"color_grading.{zones[0]}"
        elif len(shared) == 1 and not zones:
            early_target = f"color_grading.{shared[0]}"
        else:
            early_target = "color_grading"
        return None if has_preset_mention else early_target
    patterns = {"composition": r"\b(?:crop|straighten|composition)\b",
                "exposure_ev": r"\bexposure(?:_ev)?\b",
                "white_balance": r"\b(?:white[ _]balance|wb)\b",
                "contrast": r"\bcontrast\b", "saturation": r"\bsaturation\b",
                "highlights": r"\bhighlights\b", "shadows": r"\bshadows\b",
                "whites": r"\bwhites\b", "blacks": r"\bblacks\b", "vibrance": r"\bvibrance\b",
                "rgb_curve": r"\b(?:rgb[ _])?curve\b"}
    chinese = {"composition": "裁剪", "exposure_ev": "曝光", "white_balance": "白平衡", "contrast": "对比度",
               "highlights": "高光", "shadows": "阴影",
               "whites": "白色", "blacks": "黑色", "vibrance": "自然饱和度",
               "saturation": "饱和度", "rgb_curve": "曲线"}
    found = [name for name, pattern in patterns.items()
             if re.search(pattern, scan, re.I) or (chinese[name] in scan and
                 not (name == "saturation" and "自然饱和度" in scan))]
    if has_preset_mention:
        found.append("presets")
    return found[0] if len(found) == 1 else None


class ElidedLabel(QLabel):
    """A one-line filename or coach summary with full text in its tooltip."""
    def __init__(self, parent=None, *, mode=Qt.TextElideMode.ElideRight):
        super().__init__(parent)
        self._elide_mode = mode
        self._full_text = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)

    def setText(self, text):
        self._full_text = text
        self.setToolTip(text)
        self._fit()

    def _fit(self):
        super().setText(self.fontMetrics().elidedText(self._full_text, self._elide_mode, max(0, self.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class _ElidedCheckBox(QCheckBox):
    """Single-line checkbox that elides cleanly in narrow panels without horizontal overflow."""

    def __init__(self, text: str = "", parent=None, *, tooltip: str = ""):
        super().__init__(parent)
        self._full_text = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(40)
        self.set_full_text(text, tooltip=tooltip)

    @property
    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str, *, tooltip: str = "") -> None:
        self._full_text = str(text or "")
        self.setToolTip(str(tooltip or self._full_text))
        self._fit()

    def _fit(self) -> None:
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        contents = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxContents, opt, self)
        avail = contents.width() if contents.isValid() and contents.width() > 0 else max(16, self.width() - 24)
        super().setText(self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, max(12, avail - 4)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fit()


class _TrialDialog(QDialog):
    """Non-modal comparison dialog emitting hidden/closed notifications to cancel stale renders."""

    hidden = Signal()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        if not (event.spontaneous() and self.isMinimized()):
            self.hidden.emit()


class CoachOutput(QTextBrowser):
    """Question-bound answers, practical steps and optional supporting observations."""
    feedbackAvailable = Signal(bool)
    promptRequested = Signal(int)
    summaryChanged = Signal(str)
    locateRequested = Signal(str)
    applyRequested = Signal(int)
    diagnosticsRequested = Signal()
    budgetSettingsRequested = Signal()
    contentChanged = Signal()

    def __init__(self, parent=None, *, reading=False):
        super().__init__(parent)
        self._feedback = None
        self._notice_kind = "info"
        self._diagnostic_notice: dict[str, Any] | None = None
        self._budget_action_kind = "budget"
        self._question_draft = None
        self._superseded_question = False
        self._superseded_coach = False
        self.reference_revision = None
        self.evidence_expanded = False
        self.trace_expanded = False
        self._reading = reading
        self._gradients = ()
        self._values = None
        self._preview_pixels = None
        self._actions = ()
        self._applied_subset_action = None
        self._applied_subset_counts: tuple[int, int] | None = None
        self._lang = "en"
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.anchorClicked.connect(self._follow_link)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(18 if reading else 9)
        self.setMinimumHeight(110)
        self.setStyleSheet(
            "QTextBrowser { background:#181c22; color:#edf1f6; border:1px solid #333e4c; border-radius:7px; }"
            "QTextBrowser:focus { border-color:#79afff; }"
        )
        self.setAccessibleName("Photo coach response")

    def _reset_response(self, kind):
        self._notice_kind = kind
        self._diagnostic_notice = None
        self._feedback = None
        self._actions = ()
        self._applied_subset_action = None
        self._applied_subset_counts = None
        self.reference_revision = None
        self.evidence_expanded = False
        self.trace_expanded = False

    def setPlainText(self, text, *, kind="info"):
        self._reset_response(kind)
        super().setPlainText(text)
        self.feedbackAvailable.emit(False)
        self.summaryChanged.emit(text.splitlines()[0] if text else "Coach ready")
        self.contentChanged.emit()

    @property
    def showing_prompts(self):
        return self._notice_kind in ("photo_ready", "project_ready")

    def show_ready(self, *, project=False):
        """Static local prompts. Choosing a question only edits the draft."""
        self._reset_response("project_ready" if project else "photo_ready")
        self._render_ready()
        self.feedbackAvailable.emit(False)

    def _render_ready(self):
        zh = self._lang == "zh"
        title = "照片已就绪" if zh else "Photo ready"
        if self._notice_kind == "project_ready":
            title = "工程已恢复" if zh else "Project ready"
        heading = "想先看看哪里？" if zh else "Where would you like to start?"
        prompts = (
            ("下一步调什么？", "What should I adjust next?"),
            ("怎么用曲线改善明暗？", "How can I use the tone curve?"),
            ("哪些地方适合局部补光？", "Where could I improve the light?"),
        )
        links = "".join(
            f'<p style="margin:12px 0;"><a href="photocoach:prompt/{i}">'
            f'{cn if zh else en}&nbsp; →</a></p>' for i, (cn, en) in enumerate(prompts)
        )
        hint = "点选问题可填入草稿，确认后再分析。" if zh else "Choose a question to fill in a draft. You can edit it before asking."
        self.setHtml(
            '<style>p {margin:0; color:#edf1f6;} a {color:#abd0ff; text-decoration:none;}</style>'
            f'<p style="color:#b1bed0;">{title}</p>'
            f'<p style="font-size:17px; margin:9px 0 17px;"><b>{heading}</b></p>'
            f'{links}<p style="margin-top:18px; color:#afbccd;">{hint}</p>'
        )
        self.summaryChanged.emit(title)
        self.contentChanged.emit()

    def show_diagnostic_notice(
        self,
        *,
        kind: str = "error",
        title_en: str = "",
        title_zh: str = "",
        detail_en: str = "",
        detail_zh: str = "",
        footer_en: str = "",
        footer_zh: str = "",
        summary_en: str = "",
        summary_zh: str = "",
        show_diagnostics_link: bool = False,
        show_budget_link: bool = False,
        budget_action_kind: str = "budget",
    ) -> None:
        """Display a sanitized, darkroom-styled bilingual notice with optional inline diagnostic/budget links."""
        self._notice_kind = str(kind or "error")
        self._diagnostic_notice = {
            "kind": self._notice_kind,
            "title_en": str(title_en or ""),
            "title_zh": str(title_zh or title_en or ""),
            "detail_en": str(detail_en or ""),
            "detail_zh": str(detail_zh or detail_en or ""),
            "footer_en": str(footer_en or ""),
            "footer_zh": str(footer_zh or footer_en or ""),
            "summary_en": str(summary_en or title_en or "Analysis unavailable"),
            "summary_zh": str(summary_zh or title_zh or summary_en or "分析未完成"),
            "show_diagnostics_link": bool(show_diagnostics_link),
            "show_budget_link": bool(show_budget_link),
            "budget_action_kind": str(budget_action_kind or "budget"),
        }
        self._feedback = None
        self._actions = ()
        self._applied_subset_action = None
        self._applied_subset_counts = None
        self.reference_revision = None
        self.evidence_expanded = False
        self.trace_expanded = False
        self._render_diagnostic_notice()
        self.verticalScrollBar().setValue(0)
        self.feedbackAvailable.emit(False)
        zh = self._lang == "zh"
        self.summaryChanged.emit(self._diagnostic_notice["summary_zh" if zh else "summary_en"])
        self.contentChanged.emit()

    def _render_diagnostic_notice(self) -> None:
        notice = self._diagnostic_notice
        if notice is None:
            return
        zh = self._lang == "zh"
        kind = notice["kind"]
        if kind in ("budget", "cancelled"):
            accent = "#e0a64b"
            title_color = "#ffdf9e"
        elif kind in ("error", "aborted"):
            accent = "#d46a6a"
            title_color = "#f6b0ab"
        else:
            accent = "#79afff"
            title_color = "#b8d8ff"
        title = notice["title_zh" if zh else "title_en"]
        detail = notice["detail_zh" if zh else "detail_en"]
        footer = notice["footer_zh" if zh else "footer_en"]
        rows: list[str] = []
        if title:
            rows.append(f'<p style="margin:2px 0 4px; color:{title_color}; font-size:13px;"><b>{_text(title)}</b></p>')
        if detail:
            rows.append(f'<p style="margin:2px 0 4px; color:#f2f2f2;">{_text(detail)}</p>')
        links: list[str] = []
        if notice.get("show_diagnostics_link"):
            links.append(
                f'<a href="photocoach:diagnostics">{"查看运行诊断…" if zh else "View run diagnostics…"}</a>'
            )
        if notice.get("show_budget_link"):
            bkind = notice.get("budget_action_kind", "budget")
            if bkind == "local_ai":
                blabel = "打开本地模型设置…" if zh else "Open Local AI…"
            elif bkind == "connection":
                blabel = "打开连接设置…" if zh else "Open connection settings…"
            else:
                blabel = "调整会话预算…" if zh else "Adjust budget…"
            links.append(f'<a href="photocoach:budget">{_text(blabel)}</a>')
        if links:
            rows.append(f'<p style="margin:4px 0 4px;">{" &nbsp;·&nbsp; ".join(links)}</p>')
        if footer:
            rows.append(f'<p style="margin:2px 0 2px; color:#b8bec6; font-size:12px;">{_text(footer)}</p>')
        self.setHtml(
            '<style>body, p { color:#f2f2f2; margin:2px 0 4px; } a { color:#a8d1ff; text-decoration:none; }</style>'
            '<table border="0" cellspacing="0" cellpadding="0" style="margin:2px 0 4px 2px;">'
            f'<tr><td width="3" bgcolor="{accent}"></td>'
            f'<td style="padding-left:9px;">{"".join(rows)}</td></tr></table>'
        )

    def show_live_progress(
        self,
        headline: str,
        *,
        spans=(),
        active_step: str = "",
        stage_hint: str = "",
        notice: str = "",
        zh: bool = False,
    ) -> None:
        """Render the live step-by-step Coach execution tree while running."""
        self._notice_kind = "info"
        self._diagnostic_notice = None
        self._feedback = None
        self._actions = ()
        self._applied_subset_action = None
        self._applied_subset_counts = None
        self.reference_revision = None
        self.evidence_expanded = False
        self.trace_expanded = False
        vsb = self.verticalScrollBar()
        was_at_bottom = vsb.value() >= vsb.maximum() - 4
        prev_scroll = vsb.value()
        headline_html = f'<p style="margin:3px 0 4px;"><b>{_text(headline)}</b></p>' if headline else ""
        tree_html = _render_trace_tree_html(spans, zh, active_step_line=active_step, stage_hint=stage_hint)
        notice_html = f'<p style="color:#d0d4da; margin-top:8px;">{_text(notice)}</p>' if notice else ""
        self.setHtml(
            "<style>body, p { color:#f2f2f2; margin:2px 0 4px; }</style>"
            f"{headline_html}{tree_html}{notice_html}"
        )
        new_vsb = self.verticalScrollBar()
        if was_at_bottom or new_vsb.maximum() <= 0:
            new_vsb.setValue(new_vsb.maximum())
        else:
            new_vsb.setValue(min(prev_scroll, new_vsb.maximum()))
        self.feedbackAvailable.emit(False)
        self.summaryChanged.emit(headline.splitlines()[0] if headline else "Coach ready")
        self.contentChanged.emit()

    def show_feedback(self, feedback: CoachFeedback):
        self._notice_kind = "info"
        self._diagnostic_notice = None
        self._feedback = feedback
        self._superseded_question = False
        self._superseded_coach = False
        self._actions = feedback.actions
        self._applied_subset_action = None
        self._applied_subset_counts = None
        self.reference_revision = None
        self.evidence_expanded = False
        self.trace_expanded = False
        self._render_feedback()
        self.verticalScrollBar().setValue(0)
        self.feedbackAvailable.emit(True)
        self._summarize()

    def mark_applied_subset(self, action, selected_count: int, total_count: int) -> None:
        self._applied_subset_action = action
        self._applied_subset_counts = (int(selected_count), int(total_count))
        if self._feedback is not None:
            position = self.verticalScrollBar().value()
            self._render_feedback()
            self.verticalScrollBar().setValue(position)
            self._summarize()

    def is_suggestion_applied(self) -> bool:
        if not self._actions or self._values is None:
            return False
        if self._applied_subset_action is not None:
            return bool(self._applied_subset_action.is_applied(self._values))
        return all(a.is_applied(self._values) for a in self._actions)

    def set_question_draft(self, question: str) -> None:
        if self._feedback and question != self._feedback.question:
            self._superseded_question = True
        self._question_draft = question
        if self._feedback is not None:
            position = self.verticalScrollBar().value()
            self._render_feedback()
            self.verticalScrollBar().setValue(position)
            self._summarize()

    def set_edit_values(self, values) -> None:
        gradients = values.local_gradients if values is not None else ()
        if values != self._values or gradients != self._gradients:
            self._values = values
            self._gradients = gradients
            if self._feedback is not None:
                position = self.verticalScrollBar().value()
                self._render_feedback()
                self.verticalScrollBar().setValue(position)
            else:
                self.contentChanged.emit()

    def set_preview_pixels(self, pixels) -> None:
        self._preview_pixels = pixels

    def set_language(self, lang: str) -> None:
        self._lang = lang
        if self.showing_prompts:
            self._render_ready()
        elif self._feedback is not None:
            position = self.verticalScrollBar().value()
            self._render_feedback()
            self.verticalScrollBar().setValue(position)
        elif self._diagnostic_notice is not None:
            position = self.verticalScrollBar().value()
            self._render_diagnostic_notice()
            self.verticalScrollBar().setValue(position)
            self.contentChanged.emit()

    def set_budget_action_kind(self, kind: str) -> None:
        new_kind = str(kind or "budget")
        if new_kind == self._budget_action_kind:
            return
        self._budget_action_kind = new_kind
        if self._feedback is not None and _extract_abort_info(self._feedback) is not None:
            position = self.verticalScrollBar().value()
            self._render_feedback()
            self.verticalScrollBar().setValue(position)

    def _question_changed(self) -> bool:
        return (self._feedback is not None and self._question_draft is not None and
                self._question_draft != self._feedback.question)

    def keep_as_reference(self, photo_id: str, session_id: str, current_revision: int, *, coach_changed=False) -> bool:
        feedback = self._feedback
        if feedback is None or (feedback.photo_id, feedback.session_id) != (photo_id, session_id):
            return False
        self._superseded_coach = self._superseded_coach or coach_changed
        if current_revision == feedback.state_version and not coach_changed:
            return True
        self.reference_revision = current_revision
        position = self.verticalScrollBar().value()
        self._render_feedback()
        self.verticalScrollBar().setValue(position)
        self._summarize()
        return True

    def _summarize(self):
        feedback = self._feedback
        applied = self.is_suggestion_applied()
        earlier = (
            (self.reference_revision is not None and not applied)
            or self._superseded_question
            or self._superseded_coach
            or self._question_changed()
        )
        prefix = f"Earlier advice · v{feedback.state_version}" if earlier else f"State v{feedback.state_version}"
        summary = " ".join(_display_text(feedback.next_step_or_stop).split())
        self.summaryChanged.emit(f"{prefix} · {summary}")

    def _follow_link(self, link):
        # Provider text is escaped. Only our disclosure and navigation links work.
        target = link.toString()
        if self.showing_prompts and target in ("photocoach:prompt/0", "photocoach:prompt/1", "photocoach:prompt/2"):
            self.promptRequested.emit(int(target[-1]))
        elif target == "photocoach:diagnostics":
            self.diagnosticsRequested.emit()
        elif target == "photocoach:budget":
            self.budgetSettingsRequested.emit()
        elif target == "photocoach:evidence" and self._feedback is not None:
            position = self.verticalScrollBar().value()
            self.evidence_expanded = not self.evidence_expanded
            self._render_feedback()
            self.verticalScrollBar().setValue(position)
        elif target == "photocoach:trace" and self._feedback is not None:
            position = self.verticalScrollBar().value()
            self.trace_expanded = not self.trace_expanded
            self._render_feedback()
            self.verticalScrollBar().setValue(position)
        elif self._feedback is not None:
            control = related_control(self._feedback.next_step_or_stop,self._gradients)
            if control and target == f"photocoach:locate/{control}":
                self.locateRequested.emit(control)

    def response_text(self) -> str:
        """Copy the complete structured reply, including hidden observations."""
        feedback = self._feedback
        if feedback is None:
            return self.toPlainText()
        lines = [f"{feedback.source} · State v{feedback.state_version}"]
        if self._superseded_coach:
            lines.append("Coach changed. This reply is reference only.")
        if self.reference_revision is not None and not self.is_suggestion_applied():
            lines.append(f"Earlier advice · based on v{feedback.state_version}. "
                         f"Current edit is v{self.reference_revision}; this advice has not been rechecked.")
        if self._question_changed() or self._superseded_question:
            lines.append("Edit or question changed. This reply answers the question shown below.")
        follow_up_banner, prior_line = _format_follow_up_banner(getattr(feedback, "follow_up_context", None), self._lang == "zh")
        if follow_up_banner:
            lines.append(follow_up_banner)
        if prior_line:
            lines.append(prior_line)
        lines.extend([f"Question sent: {feedback.question}" if feedback.question else "Current edit review · No question was sent."])
        if feedback.action_notice:
            lines.append(feedback.action_notice)
        step_heading = "ORIGINAL SUGGESTION (REFERENCE ONLY)" if feedback.action_notice else "NEXT STEP"
        for heading, value in (("ANSWER", feedback.answer), (step_heading, feedback.next_step_or_stop),
                               ("WATCH / STOP", feedback.observe_and_stop_when),
                               ("WHY THIS HELPS", feedback.reason), ("WHAT CHANGED", feedback.main_change)):
            if value:
                lines.extend(["", heading, _display_text(value)])
        lines.extend(_display_action_label(action.label, self._lang == "zh") for action in self._actions)
        abort_info = _extract_abort_info(feedback)
        if abort_info is not None:
            abort_name, abort_reason = abort_info
            zh = self._lang == "zh"
            reason_txt = format_abort_reason_text(abort_name, abort_reason, zh=zh)
            prefix = "提前中止：" if zh else "Stopped early: "
            lines.append(f"{prefix}{reason_txt}")
        lines.extend(["", *(_display_text(item) for item in feedback.evidence)])
        if feedback.agent_plan:
            plan = feedback.agent_plan
            lines.extend(["", f"WORKFLOW: {plan.decision} · {plan.objective}"])
            lines.extend(f"{f.region}: {f.observation} · {f.interpretation} ({f.category}, {f.confidence})"
                         for f in plan.findings)
            lines.append("Uncertainty: " + plan.uncertainty)
        if feedback.agent_report:
            lines.extend(feedback.agent_report.lines(self._lang == "zh"))
        breakdown = getattr(feedback, "evidence_breakdown", None)
        if isinstance(breakdown, dict):
            zh = self._lang == "zh"
            for key, en_h, zh_h in (
                ("verified", "VERIFIED RESULTS", "已验证结果"),
                ("inferred", "MODEL INFERENCES", "模型推断"),
                ("unverified", "UNVERIFIED ASSUMPTIONS", "未验证假设"),
            ):
                items = breakdown.get(key) or ()
                if items:
                    lines.append("")
                    lines.append(zh_h if zh else en_h)
                    lines.extend(f"- {_display_text(str(it))}" for it in items)
        return "\n".join(lines)

    def _render_feedback(self):
        feedback = self._feedback
        if feedback is None:
            return
        zh = self._lang == "zh"
        def label(en, cn):
            return cn if zh else en
        warning = ""
        applied = self.is_suggestion_applied()
        if self._superseded_coach:
            warning = label("Coach changed. Analyze again before applying suggestions.", "教练已切换，请重新分析后再应用建议。")
        elif self._superseded_question or self._question_changed() or (self.reference_revision is not None and not applied):
            warning = label("Edit or question changed. Analyze again before applying suggestions.",
                            "编辑或提问已变化，请重新分析后再应用建议。")
        notice = f'<p style="color:#f1c58c;">{warning}</p>' if warning else ""
        step_heading = label("Suggestion", "调整建议")
        if feedback.action_notice:
            notice += f'<p style="color:#f1c58c;">{_text(feedback.action_notice)}</p>'
            step_heading = label("Original suggestion · reference only", "原建议 · 仅供参考")
        abort_banner = ""
        abort_info = _extract_abort_info(feedback)
        if abort_info is not None:
            abort_name, abort_reason = abort_info
            abort_txt = format_abort_reason_text(abort_name, abort_reason, zh=zh)
            abort_title = (
                label("Stopped early · Session budget reached", "提前中止 · 会话预算已满")
                if abort_name == "budget_exhausted"
                else label("Stopped early · Partial verified run", "提前中止 · 已保留可核验结果")
            )
            abort_links = [
                f'<a href="photocoach:diagnostics">{label("View run diagnostics…", "查看运行诊断…")}</a>'
            ]
            if abort_name == "budget_exhausted":
                if self._budget_action_kind == "local_ai":
                    blabel = label("Open Local AI…", "打开本地模型设置…")
                else:
                    blabel = label("Adjust budget…", "调整会话预算…")
                abort_links.append(f'<a href="photocoach:budget">{_text(blabel)}</a>')
            abort_banner = (
                '<table border="0" cellspacing="0" cellpadding="0" style="margin:3px 0 6px 2px;">'
                '<tr><td width="3" bgcolor="#e0a64b"></td>'
                '<td style="padding-left:9px;">'
                f'<p style="margin:1px 0 2px; color:#ffdf9e; font-size:12px;"><b>{_text(abort_title)}</b></p>'
                f'<p style="margin:1px 0 2px; color:#f2f2f2; font-size:12px;">{_text(abort_txt)}</p>'
                f'<p style="margin:2px 0 1px; font-size:12px;">{" &nbsp;·&nbsp; ".join(abort_links)}</p>'
                '</td></tr></table>'
            )
        follow_up_banner, prior_line = _format_follow_up_banner(getattr(feedback, "follow_up_context", None), zh)
        follow_up_html = (
            f'<p style="color:#9fc6ff; font-size:12px;"><b>{_text(follow_up_banner)}</b></p>'
            if follow_up_banner else ""
        )
        question = (f'<p style="margin-bottom:3px; color:#a9bad0; font-size:12px;"><b>{label("You", "你的问题")}</b></p>'
                    f'<p style="color:#d5deea; margin-bottom:12px;">{_text(feedback.question)}</p>'
                    if feedback.question and (self._reading or not feedback.agent_plan) else "")
        answer = (f'<a name="answer"></a><p style="color:#b6d6ff; margin-bottom:3px;"><b>{label("Coach", "教练回复")}</b></p>'
                  f'<p style="font-size:14px;">{_body(feedback.answer)}</p>'
                  if feedback.answer else "")
        targets = ""
        if self._actions:
            targets = '<a name="targets"></a><ul>' + "".join(
                f'<li>{_text(_display_action_label(action.label, zh))}</li>' for action in self._actions
            ) + '</ul>'
        workflow = ""
        if feedback.agent_plan and (self._reading or self.evidence_expanded):
            plan = feedback.agent_plan
            decisions = {"recommend": ("Reversible trial", "可撤销试调"), "stop": ("Stop", "停止调整"),
                         "inspect": ("Inspect first", "先检查照片"), "clarify": ("Clarify the goal", "先明确目标")}
            workflow = (f'<p style="color:#9fc6ff;"><b>{label(*decisions[plan.decision])}</b> · {_body(plan.objective)}</p>'
                        + "".join(f'<p>{_text(region_label(f.region, zh))}: {_body(f.observation)}</p>' for f in plan.findings))
            if feedback.agent_report:
                workflow += "".join(f'<p style="color:#bcbcbc;">{_text(line)}</p>'
                                    for line in feedback.agent_report.lines(zh))
            elif self._actions:
                workflow += f'<p>{label("Trial checks pending. Apply is unavailable.", "等待试调检查，暂不能应用。")}</p>'
        control = related_control(feedback.next_step_or_stop, self._gradients)
        navigation = ""
        if control and not feedback.action_notice:
            mask_title = next((g.name for g in self._gradients if control == f"local_gradients.{g.id}"), None)
            if mask_title is not None:
                title = mask_title
            else:
                en_title = CONTROL_NAMES.get(control, "Local adjustments")
                title = translate_control_title(en_title, "zh" if zh else "en")
            navigation = f'<p><a href="photocoach:locate/{control}">{label("Go to", "定位到")} {_text(title)} →</a></p>'
        details = ""
        if self.evidence_expanded:
            prior_html = f'<p style="color:#9fc6ff;">{_text(prior_line)}</p>' if prior_line else ""
            details = (f'<a name="why"></a>{prior_html}<p>{_body(feedback.reason)}</p>'
                       f'<p>{_body(feedback.main_change)}</p>'
                       + "".join(f'<p style="color:#cfd4da;">{_body(item)}</p>' for item in feedback.evidence)
                       + f'<p style="color:#b8bec6;">{_text(feedback.source)} · v{feedback.state_version}</p>')
            if feedback.agent_plan:
                details += "".join(f'<p>{_text(f.region)} · {_text(f.category)} · {_text(f.confidence)}: '
                                   f'{_body(f.interpretation)}</p>' for f in feedback.agent_plan.findings)
                details += f'<p>{label("Uncertainty", "不确定性")}: {_body(feedback.agent_plan.uncertainty)}</p>'
            if feedback.agent_report:
                details += f'<p>{_text(" → ".join(feedback.agent_report.trace))}</p>'
            breakdown = getattr(feedback, "evidence_breakdown", None)
            if isinstance(breakdown, dict):
                sections = []
                for key, en_h, zh_h, col in (
                    ("verified", "Verified results", "已验证结果", "#8fd4a4"),
                    ("inferred", "Model inferences", "模型推断", "#9fc6ff"),
                    ("unverified", "Unverified assumptions", "未验证假设", "#e2b872"),
                ):
                    items = breakdown.get(key) or ()
                    if items:
                        lis = "".join(f'<li>{_body(str(it))}</li>' for it in items)
                        sections.append(
                            f'<p style="color:{col};margin-bottom:2px;"><b>{label(en_h, zh_h)}</b></p>'
                            f'<ul style="margin-top:0;margin-bottom:6px;padding-left:18px;color:#cccccc;">{lis}</ul>'
                        )
                if sections:
                    details += "".join(sections)
            if getattr(feedback, "agent_trace", ()):
                trace_items = []
                for span in feedback.agent_trace:
                    s_name = getattr(span, "name", str(span))
                    s_status = getattr(span, "status", "ok")
                    s_ms = getattr(span, "duration_ms", 0.0)
                    badge = f"{s_name} ({s_status}, {s_ms:.0f}ms)"
                    trace_items.append(_text(badge))
                details += f'<p style="color:#9fc6ff;"><b>{label("Agent trace", "智能体轨迹")}:</b> {" → ".join(trace_items)}</p>'
        trace = tuple(getattr(feedback, "agent_trace", ()) or ())
        agent_summary = agent_trace_summary(trace, zh)
        agent_badge = ""
        if agent_summary:
            total_ms = sum(float(getattr(s, "duration_ms", 0.0) or 0.0) for s in trace)
            worked = (f"耗时 {_format_duration(total_ms)}" if zh else f"Worked for {_format_duration(total_ms)}") if total_ms > 0 else ""
            arrow = _TRACE_DISCLOSURE_EXPANDED if self.trace_expanded else _TRACE_DISCLOSURE_COLLAPSED
            arrow_size = "10px" if self.trace_expanded else "11px"
            text_part = f"{agent_summary}" + (f" · {worked}" if worked else "")
            agent_badge = (
                '<p style="margin:3px 0 5px;">'
                f'<a href="photocoach:trace"><span style="{_TRACE_ICON_FONT} font-size:{arrow_size};">{arrow}</span> '
                f'<b>{_text(text_part)}</b></a></p>'
            )
            if self.trace_expanded:
                agent_badge += _render_trace_tree_html(trace, zh)
        toggle = label("Hide evidence and reasoning", "收起依据与推断") if self.evidence_expanded else label("Evidence and reasoning", "依据与推断")
        p_margin = "5px 0 9px" if self._reading else "3px 0 6px"
        self.setHtml(f"""
            <style>body, p {{ color:#f2f2f2; margin:{p_margin}; }} a {{ color:#a8d1ff; text-decoration:none; }}
            ul {{ margin-top:2px; margin-bottom:4px; }}</style>
            {notice}{abort_banner}{question}{agent_badge}{follow_up_html}{answer}{workflow}
            <a name="steps"></a><p style="margin-top:13px; color:#b6d6ff;"><b>{step_heading}</b></p>
            <p>{_body(feedback.next_step_or_stop)}</p>{targets}{navigation}
            <a name="stop"></a><p style="margin-top:13px; color:#b6d6ff;"><b>{label("Check after editing", "调整后检查")}</b></p>
            <p>{_body(feedback.observe_and_stop_when)}</p>
            <p><a href="photocoach:evidence">{toggle}</a></p>{details}
        """)
        self.contentChanged.emit()


def _trial_rgb_copy(pixels):
    """Own a contiguous, immutable RGB888 snapshot for both comparison caches."""
    import numpy as np

    if (not isinstance(pixels, np.ndarray) or pixels.ndim != 3 or pixels.shape[2] != 3
            or min(pixels.shape[:2]) < 1 or pixels.dtype != np.uint8):
        return None
    result = pixels.copy(order="C")
    result.setflags(write=False)
    return result


def _rgb_qimage(pixels) -> QImage:
    h, w = pixels.shape[:2]
    image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()
    image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    return image


def _set_tab_chain(widgets) -> None:
    """Enforce deterministic visual Tab order across a sequence of widgets."""
    ordered = [w for w in widgets if w is not None]
    for first, second in zip(ordered, ordered[1:]):
        QWidget.setTabOrder(first, second)


class TrialCompareWidget(QWidget):
    """Darkroom-grade Before/Trial comparison viewer with Split Wipe, Hold Before, Side-by-Side, and Zoom/Pan."""

    splitMoved = Signal(float)
    zoomChanged = Signal(float)
    holdingChanged = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._before: QImage | None = None
        self._trial: QImage | None = None
        self._before_title = "Before"
        self._trial_title = "Trial"
        self._mode = "split"  # split | hold | side_by_side
        self._split_ratio = 0.5
        self._zoom_factor = 1.0  # relative to Fit (1.0 == Fit)
        self._pan = QPointF(0.0, 0.0)
        self._holding_before = False
        self._drag_kind = None  # "split" | "pan" | None
        self._last_pos = QPointF(0.0, 0.0)
        self.setMinimumSize(220, 96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Trial comparison viewer")
        self.setCursor(Qt.CursorShape.SplitHCursor)

    def set_images(self, before_pixels, trial_pixels, before_title: str = "Before", trial_title: str = "Trial") -> None:
        self._before = _rgb_qimage(before_pixels) if before_pixels is not None else None
        self._trial = _rgb_qimage(trial_pixels) if trial_pixels is not None else None
        self._before_title = str(before_title or "Before")
        self._trial_title = str(trial_title or "Trial")
        self.set_holding_before(False)
        self.update()

    def set_mode(self, mode: str) -> None:
        if mode not in ("split", "hold", "side_by_side"):
            raise ValueError("Unknown trial comparison mode.")
        self._mode = mode
        if mode == "split":
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif mode == "hold":
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._zoom_factor > 1.01 else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_zoom(self, zoom_factor: float) -> None:
        self._zoom_factor = max(1.0, min(4.0, float(zoom_factor)))
        if self._zoom_factor <= 1.01:
            self._pan = QPointF(0.0, 0.0)
        if self._mode == "side_by_side":
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._zoom_factor > 1.01 else Qt.CursorShape.ArrowCursor)
        self.update()
        self.zoomChanged.emit(self._zoom_factor)

    def set_split_ratio(self, ratio: float) -> None:
        self._split_ratio = max(0.0, min(1.0, float(ratio)))
        self.update()
        self.splitMoved.emit(self._split_ratio)

    def set_holding_before(self, holding: bool) -> None:
        new_state = bool(holding)
        if new_state == self._holding_before:
            return
        self._holding_before = new_state
        self.update()
        self.holdingChanged.emit(new_state)

    def _fit_rect(self, box: QRectF, img: QImage) -> QRectF:
        iw, ih = max(1, img.width()), max(1, img.height())
        base_scale = min(max(1.0, box.width() - 8.0) / iw, max(1.0, box.height() - 8.0) / ih)
        scale = base_scale * self._zoom_factor
        dw, dh = iw * scale, ih * scale
        max_px = max(0.0, (dw - box.width()) / 2.0 + 24.0)
        max_py = max(0.0, (dh - box.height()) / 2.0 + 24.0)
        px = max(-max_px, min(max_px, self._pan.x()))
        py = max(-max_py, min(max_py, self._pan.y()))
        if self._zoom_factor <= 1.01:
            px = py = 0.0
        cx, cy = box.center().x() + px, box.center().y() + py
        return QRectF(cx - dw / 2.0, cy - dh / 2.0, dw, dh)

    @staticmethod
    def _draw_pill(painter: QPainter, x: float, y: float, text: str, *, accent: bool = False) -> None:
        fm = QFontMetrics(painter.font())
        tw, th = fm.horizontalAdvance(text), fm.height()
        rect = QRectF(x, y, tw + 14.0, th + 6.0)
        painter.save()
        painter.setPen(QPen(QColor(110, 175, 255, 210) if accent else QColor(180, 180, 180, 150), 1.0))
        painter.setBrush(QColor(22, 34, 48, 215) if accent else QColor(18, 18, 18, 210))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor(190, 224, 255) if accent else QColor(235, 235, 235))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        outer = QRectF(self.rect())
        painter.fillRect(outer, QColor(20, 20, 20))
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor("#79afff" if self.hasFocus() else "#343434"))
        painter.drawRect(0, 0, max(0, self.width() - 1), max(0, self.height() - 1))
        painter.restore()

        before_img = self._before or self._trial
        trial_img = self._trial or self._before
        if before_img is None or trial_img is None:
            return

        canvas = outer.adjusted(6.0, 6.0, -6.0, -6.0)
        if self._mode == "side_by_side":
            gap = 8.0
            pane_w = max(40.0, (canvas.width() - gap) / 2.0)
            left_box = QRectF(canvas.left(), canvas.top(), pane_w, canvas.height())
            right_box = QRectF(canvas.left() + pane_w + gap, canvas.top(), pane_w, canvas.height())
            fm = QFontMetrics(painter.font())
            max_pane_text_w = max(24, int(pane_w) - 30)
            for box, img, title, is_trial in (
                (left_box, before_img, self._before_title, False),
                (right_box, trial_img, self._trial_title, True),
            ):
                painter.save()
                painter.setClipRect(box)
                painter.fillRect(box, QColor(15, 15, 15))
                painter.drawImage(self._fit_rect(box, img), img)
                pill_text = fm.elidedText(title, Qt.TextElideMode.ElideRight, max_pane_text_w)
                self._draw_pill(painter, box.left() + 8.0, box.top() + 8.0, pill_text, accent=is_trial)
                painter.restore()
            return

        if self._mode == "hold":
            showing_before = self._holding_before
            img = before_img if showing_before else trial_img
            painter.save()
            painter.setClipRect(canvas)
            painter.drawImage(self._fit_rect(canvas, img), img)
            self._draw_pill(
                painter,
                canvas.left() + 10.0,
                canvas.top() + 10.0,
                self._before_title if showing_before else self._trial_title,
                accent=not showing_before,
            )
            painter.restore()
            return

        # Default "split" wipe comparison over one full-sized canvas.
        b_rect = self._fit_rect(canvas, before_img)
        t_rect = self._fit_rect(canvas, trial_img)
        split_x = canvas.left() + canvas.width() * self._split_ratio
        split_x = max(canvas.left(), min(canvas.right(), split_x))

        painter.save()
        painter.setClipRect(QRectF(canvas.left(), canvas.top(), max(0.0, split_x - canvas.left()), canvas.height()))
        painter.drawImage(b_rect, before_img)
        painter.restore()

        painter.save()
        painter.setClipRect(QRectF(split_x, canvas.top(), max(0.0, canvas.right() - split_x), canvas.height()))
        painter.drawImage(t_rect, trial_img)
        painter.restore()

        painter.save()
        painter.setClipRect(canvas)
        painter.setPen(QPen(QColor(255, 255, 255, 225), 1.5))
        painter.drawLine(QPointF(split_x, canvas.top()), QPointF(split_x, canvas.bottom()))
        mid_y = canvas.center().y()
        painter.setBrush(QColor(28, 32, 38, 235))
        painter.drawEllipse(QPointF(split_x, mid_y), 11.0, 11.0)
        painter.setPen(QPen(QColor(240, 240, 240), 1.4))
        painter.drawLine(QPointF(split_x - 5.0, mid_y), QPointF(split_x - 2.0, mid_y - 3.0))
        painter.drawLine(QPointF(split_x - 5.0, mid_y), QPointF(split_x - 2.0, mid_y + 3.0))
        painter.drawLine(QPointF(split_x + 5.0, mid_y), QPointF(split_x + 2.0, mid_y - 3.0))
        painter.drawLine(QPointF(split_x + 5.0, mid_y), QPointF(split_x + 2.0, mid_y + 3.0))
        fm = QFontMetrics(painter.font())
        left_title = self._before_title
        right_title = self._trial_title
        left_w = fm.horizontalAdvance(left_title) + 14.0
        right_w = fm.horizontalAdvance(right_title) + 14.0
        if left_w + right_w + 28.0 > canvas.width():
            max_text_w = max(24, int((canvas.width() - 28.0) / 2.0) - 14)
            left_title = fm.elidedText(left_title, Qt.TextElideMode.ElideRight, max_text_w)
            right_title = fm.elidedText(right_title, Qt.TextElideMode.ElideRight, max_text_w)
            right_w = fm.horizontalAdvance(right_title) + 14.0
        self._draw_pill(painter, canvas.left() + 10.0, canvas.top() + 10.0, left_title, accent=False)
        self._draw_pill(
            painter,
            max(canvas.left() + 10.0, canvas.right() - right_w - 10.0),
            canvas.top() + 10.0,
            right_title,
            accent=True,
        )
        painter.restore()

    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        pos = event.position()
        self._last_pos = pos
        if event.button() == Qt.MouseButton.LeftButton:
            if self._mode == "split":
                self._drag_kind = "split"
                canvas_left, canvas_w = 6.0, max(1.0, float(self.width()) - 12.0)
                self.set_split_ratio((pos.x() - canvas_left) / canvas_w)
            elif self._mode == "hold":
                self._drag_kind = "hold"
                self.set_holding_before(True)
            else:
                self._drag_kind = "pan"
                if self._zoom_factor > 1.01:
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag_kind = "pan"

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag_kind == "split":
            canvas_left, canvas_w = 6.0, max(1.0, float(self.width()) - 12.0)
            self.set_split_ratio((pos.x() - canvas_left) / canvas_w)
        elif self._drag_kind == "pan" and self._zoom_factor > 1.01:
            self._pan += pos - self._last_pos
            self.update()
        self._last_pos = pos

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_kind == "hold":
            self.set_holding_before(False)
        self._drag_kind = None
        if self._mode == "side_by_side":
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._zoom_factor > 1.01 else Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        self._pan = QPointF(0.0, 0.0)
        self.set_zoom(1.0)
        if self._mode == "split":
            self.set_split_ratio(0.5)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta:
            step = 1.18 if delta > 0 else (1.0 / 1.18)
            self.set_zoom(self._zoom_factor * step)
            event.accept()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self._holding_before or self._drag_kind is not None:
                self._drag_kind = None
                if self._holding_before:
                    self.set_holding_before(False)
                event.accept()
                return
            event.ignore()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            delta = -1.0 if key == Qt.Key.Key_Left else 1.0
            if self._mode == "split":
                self.set_split_ratio(self._split_ratio + 0.02 * delta)
                event.accept()
                return
            if self._zoom_factor > 1.01:
                self._pan += QPointF(24.0 * delta, 0.0)
                self.update()
                event.accept()
                return
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and self._zoom_factor > 1.01:
            delta = -1.0 if key == Qt.Key.Key_Up else 1.0
            self._pan += QPointF(0.0, 24.0 * delta)
            self.update()
            event.accept()
            return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.set_zoom(self._zoom_factor * 1.18)
            event.accept()
            return
        if key == Qt.Key.Key_Minus:
            self.set_zoom(self._zoom_factor / 1.18)
            event.accept()
            return
        if key in (Qt.Key.Key_0, Qt.Key.Key_Home):
            self._pan = QPointF(0.0, 0.0)
            self.set_zoom(1.0)
            if self._mode == "split":
                self.set_split_ratio(0.5)
            event.accept()
            return
        if key in (Qt.Key.Key_Backslash, Qt.Key.Key_Space) and self._mode == "hold":
            if not event.isAutoRepeat():
                self.set_holding_before(True)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if (
            event.key() in (Qt.Key.Key_Backslash, Qt.Key.Key_Space)
            and self._mode == "hold"
            and not event.isAutoRepeat()
        ):
            self.set_holding_before(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        self._drag_kind = None
        if self._holding_before:
            self.set_holding_before(False)
        super().focusOutEvent(event)


class CoachResponsePanel(QWidget):
    """Reading, copying, and explicit 1-click applying of coach suggestions."""
    locateRequested = Signal(str)
    applyRequested = Signal(int)
    applyOverrideRequested = Signal(int)
    applySubsetRequested = Signal(int, tuple, bool)
    trialSubsetPreviewRequested = Signal(tuple)
    trialSubsetPreviewCancelled = Signal()
    trialBeforeSourceRequested = Signal(str)
    trialBeforeSourceCancelled = Signal()
    refineRequested = Signal(str, object)
    refineDriftEvaluated = Signal(str)
    budgetSettingsRequested = Signal()

    _SUBSET_PREVIEW_CACHE_MAX = 16

    def __init__(self, parent=None, *, diagnostics_provider=None):
        super().__init__(parent)
        self._diagnostics_provider = diagnostics_provider
        self._diagnostics_records: list[dict] = []
        self._diagnostics_mode = False
        self._action_source_feedback = None
        self._trial_candidates: tuple[Any, ...] = ()
        self._active_trial_index: int | None = None
        self._selected_ids_by_trial: dict[int, set[str]] = {}
        self._trial_candidate_buttons: dict[int, QPushButton] = {}
        self._action_items: tuple[CoachActionItem, ...] = ()
        self._selected_item_ids: set[str] = set()
        self._selection_epoch: int = 0
        self._panel_checkboxes: dict[str, _ElidedCheckBox] = {}
        self._trial_checkboxes: dict[str, _ElidedCheckBox] = {}
        self._subset_preview_cache: dict[tuple[Any, ...], AgentReport] = {}
        self._subset_preview_pending_ids: tuple[str, ...] | None = None
        self._subset_preview_error: str = ""
        self._trial_previews_paused = False
        self._trial_before_source_id: str = "current"
        self._trial_before_ref_cache: dict[str, tuple[Any, dict[str, Any]]] = {}
        self._trial_before_ref_pending: str | None = None
        self._trial_before_ref_error: str = ""
        self._trial_splitter_sized_for = None
        # Pending candidate steer: {"steer", "base", "anchor", "headers"}; never sends anything itself.
        self._pending_refine: dict[str, Any] | None = None
        self._matched_refine_spec: dict[str, Any] | None = None
        self.last_refine_drift: dict[str, Any] | None = None
        self._refine_drift_note: tuple[str, str] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        # Keep the full action and selection counts readable in the narrow dock.
        primary_actions = QHBoxLayout()
        layout.addLayout(primary_actions)
        actions = QHBoxLayout()
        self._lang = "en"
        self.apply_button = QPushButton("Apply suggestion")
        self.apply_button.setProperty("compact", True)
        self.apply_button.setToolTip("Apply the coach's recommended adjustment or local lighting mask in one undoable step.")
        self.apply_button.clicked.connect(lambda: self._emit_apply(0))
        primary_actions.addWidget(self.apply_button)
        self.trial_button = QPushButton("Preview trial")
        self.trial_button.setProperty("compact", True)
        self.trial_button.clicked.connect(self.open_trial)
        primary_actions.addWidget(self.trial_button)
        self.select_actions_button = QPushButton("Select (0/0)")
        self.select_actions_button.setProperty("compact", True)
        self.select_actions_button.setCheckable(True)
        self.select_actions_button.toggled.connect(self._toggle_action_selector)
        self.select_actions_button.hide()
        actions.addWidget(self.select_actions_button)
        self.diagnostics_button = QPushButton("Run diagnostics…")
        self.diagnostics_button.setObjectName("coachDiagnosticsButton")
        self.diagnostics_button.setProperty("compact", True)
        self.diagnostics_button.clicked.connect(self.open_diagnostics)
        self.diagnostics_button.hide()
        actions.addWidget(self.diagnostics_button)
        self.budget_settings_button = QPushButton("Adjust budget…")
        self.budget_settings_button.setObjectName("coachBudgetButton")
        self.budget_settings_button.setProperty("compact", True)
        self.budget_settings_button.clicked.connect(self.budgetSettingsRequested.emit)
        self.budget_settings_button.hide()
        actions.addWidget(self.budget_settings_button)
        self._actions_filler = QWidget()
        self._actions_filler.setFixedHeight(1)
        actions.addWidget(self._actions_filler, 1)
        self.more_button = QToolButton()
        self.more_button.setText("Reply options")
        self.more_button.setProperty("compact", True)
        self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more = QMenu(self.more_button)
        self.changes_action = more.addAction("View changes", self.open_changes)
        self.reader_button = more.addAction("Open reader", self.open_reader)
        self.copy_button = more.addAction("Copy response", self.copy_response)
        self.diagnostics_action = more.addAction("Run diagnostics…", self.open_diagnostics)
        self.more_button.setMenu(more)
        actions.addWidget(self.more_button)
        layout.addLayout(actions)
        self.changes_label = ElidedLabel()
        self.changes_label.setAccessibleName("Suggested edit targets")
        self.changes_label.setProperty("secondary", True)
        self.changes_label.hide()
        layout.addWidget(self.changes_label)

        self.action_selector_panel = QFrame()
        self.action_selector_panel.setObjectName("coachActionSelectorPanel")
        self.action_selector_panel.setMaximumHeight(116)
        panel_sel_layout = QVBoxLayout(self.action_selector_panel)
        panel_sel_layout.setContentsMargins(6, 4, 6, 4)
        panel_sel_layout.setSpacing(3)
        panel_sel_header = QHBoxLayout()
        panel_sel_header.setContentsMargins(0, 0, 0, 0)
        panel_sel_header.setSpacing(4)
        self.panel_selector_title = ElidedLabel()
        self.panel_selector_title.setStyleSheet("font-weight:600; font-size:12px; color:#d8d8d8;")
        panel_sel_header.addWidget(self.panel_selector_title, 1)
        self.panel_select_all = QPushButton("All")
        self.panel_select_all.setProperty("compact", True)
        self.panel_select_all.clicked.connect(self.select_all_action_items)
        panel_sel_header.addWidget(self.panel_select_all)
        self.panel_select_none = QPushButton("None")
        self.panel_select_none.setProperty("compact", True)
        self.panel_select_none.clicked.connect(self.clear_action_items)
        panel_sel_header.addWidget(self.panel_select_none)
        panel_sel_layout.addLayout(panel_sel_header)
        self.panel_actions_scroll = QScrollArea()
        self.panel_actions_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.panel_actions_scroll.setWidgetResizable(True)
        self.panel_actions_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.panel_actions_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.panel_actions_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.panel_actions_container = QWidget()
        self.panel_actions_layout = QVBoxLayout(self.panel_actions_container)
        self.panel_actions_layout.setContentsMargins(2, 0, 2, 2)
        self.panel_actions_layout.setSpacing(2)
        self.panel_actions_scroll.setWidget(self.panel_actions_container)
        self.panel_actions_container.setAutoFillBackground(False)
        panel_sel_layout.addWidget(self.panel_actions_scroll, 1)
        self.action_selector_panel.hide()
        layout.addWidget(self.action_selector_panel)

        self.output = CoachOutput()
        self.output.locateRequested.connect(self.locateRequested)
        self.output.applyRequested.connect(self._emit_apply)
        self.output.diagnosticsRequested.connect(self.open_diagnostics)
        self.output.budgetSettingsRequested.connect(self.budgetSettingsRequested)
        layout.addWidget(self.output, 1)

        # Modeless and window-local: updates never move the splitter or steal
        # focus. No reply/history/credential persistence is added here.
        self.reader = QDialog(self)
        self.reader.setObjectName("coachReaderDialog")
        self.reader.setWindowTitle("PhotoCoach · Coach reader")
        self.reader.setAccessibleName(self.reader.windowTitle())
        reader_screen = self.screen()
        reader_avail = reader_screen.availableGeometry() if reader_screen is not None else None
        if reader_avail is not None:
            self.reader.resize(
                min(780, max(360, reader_avail.width() - 32)),
                min(650, max(280, reader_avail.height() - 64)),
            )
        else:
            self.reader.resize(780, 650)
        reader_layout = QVBoxLayout(self.reader)
        reader_navigation = QHBoxLayout()
        reader_navigation.setSpacing(5)
        self.reader_sections = []
        for title, anchor in (("Answer", "answer"), ("Steps", "steps"), ("Stop", "stop"), ("Why", "why")):
            button = QPushButton(title)
            button.setProperty("compact", True)
            button.setToolTip(f"Jump to {title.lower()} in this response")
            button.setAccessibleName(f"Jump to {title.lower()}")
            button.clicked.connect(lambda checked=False, target=anchor: self._jump_reader_section(target))
            reader_navigation.addWidget(button)
            self.reader_sections.append(button)
        reader_navigation.addStretch()
        self.reader_diagnostics_button = QPushButton("Diagnostics")
        self.reader_diagnostics_button.setCheckable(True)
        self.reader_diagnostics_button.setProperty("compact", True)
        self.reader_diagnostics_button.clicked.connect(self._set_reader_diagnostics_mode)
        reader_navigation.addWidget(self.reader_diagnostics_button)
        reader_layout.addLayout(reader_navigation)
        self.reader_output = CoachOutput(reading=True)
        self.reader_output.setAccessibleName("Full photo coach response")
        self.reader_output.locateRequested.connect(self._locate_from_reader)
        self.reader_output.applyRequested.connect(self._apply_from_reader)
        self.reader_output.diagnosticsRequested.connect(self.open_diagnostics)
        self.reader_output.budgetSettingsRequested.connect(self._budget_from_reader)
        reader_layout.addWidget(self.reader_output, 1)

        self.reader_diagnostics_panel = QWidget()
        diag_layout = QVBoxLayout(self.reader_diagnostics_panel)
        diag_layout.setContentsMargins(0, 0, 0, 0)
        diag_layout.setSpacing(6)
        diag_header = QHBoxLayout()
        diag_header.setContentsMargins(0, 0, 0, 0)
        diag_header.setSpacing(6)
        self.reader_diagnostics_summary = QLabel()
        self.reader_diagnostics_summary.setProperty("secondary", True)
        self.reader_diagnostics_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.reader_diagnostics_summary.setWordWrap(True)
        diag_header.addWidget(self.reader_diagnostics_summary, 1)
        self.reader_diagnostics_refresh = QPushButton("Refresh")
        self.reader_diagnostics_refresh.setProperty("compact", True)
        self.reader_diagnostics_refresh.clicked.connect(self.refresh_diagnostics)
        diag_header.addWidget(self.reader_diagnostics_refresh)
        self.reader_diagnostics_copy = QPushButton("Copy diagnostics")
        self.reader_diagnostics_copy.setProperty("compact", True)
        self.reader_diagnostics_copy.clicked.connect(self.copy_diagnostics)
        diag_header.addWidget(self.reader_diagnostics_copy)
        diag_layout.addLayout(diag_header)
        self.reader_diagnostics_view = QTextBrowser()
        self.reader_diagnostics_view.setOpenLinks(False)
        self.reader_diagnostics_view.setOpenExternalLinks(False)
        self.reader_diagnostics_view.setTabChangesFocus(True)
        self.reader_diagnostics_view.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.reader_diagnostics_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.reader_diagnostics_view.document().setDocumentMargin(14)
        self.reader_diagnostics_view.setMinimumHeight(110)
        diag_layout.addWidget(self.reader_diagnostics_view, 1)
        self.reader_diagnostics_panel.hide()
        reader_layout.addWidget(self.reader_diagnostics_panel, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.reader_close = buttons.button(QDialogButtonBox.StandardButton.Close)
        self.reader_apply = buttons.addButton("Apply suggestion", QDialogButtonBox.ButtonRole.ActionRole)
        self.reader_apply.clicked.connect(lambda: self._apply_from_reader(0))
        self.reader_copy = buttons.addButton("Copy response", QDialogButtonBox.ButtonRole.ActionRole)
        self.reader_copy.clicked.connect(self.copy_response)
        buttons.rejected.connect(self.reader.hide)
        reader_layout.addWidget(buttons)
        _set_tab_chain(
            (
                *self.reader_sections,
                self.reader_diagnostics_button,
                self.reader_output,
                self.reader_diagnostics_refresh,
                self.reader_diagnostics_copy,
                self.reader_diagnostics_view,
                self.reader_copy,
                self.reader_apply,
                self.reader_close,
            )
        )
        self.output.contentChanged.connect(self._sync_reader)
        self.output.feedbackAvailable.connect(self._on_output_feedback_available)
        self._trial_feedback = None
        self._trial_sized_once = False
        self.trial = _TrialDialog(self)
        self.trial.hidden.connect(self._cancel_trial_requests)
        self.trial.setObjectName("trialDialog")
        self.trial.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowMinMaxButtonsHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.trial.setWindowTitle("PhotoCoach · Proposed edit")
        self.trial.setAccessibleName(self.trial.windowTitle())
        trial_layout = QVBoxLayout(self.trial)
        trial_layout.setContentsMargins(10, 8, 10, 10)
        trial_layout.setSpacing(6)
        self.trial_notice = QLabel()
        self.trial_notice.setWordWrap(True)
        trial_layout.addWidget(self.trial_notice)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(4)
        self._trial_mode_group = QButtonGroup(self.trial)
        self.trial_mode_buttons = {}
        for mode_id, mode_label in (("split", "Split wipe"), ("hold", "Hold Before"), ("side_by_side", "Side by side")):
            btn = QPushButton(mode_label)
            btn.setCheckable(True)
            btn.setProperty("compact", True)
            btn.setChecked(mode_id == "split")
            btn.clicked.connect(lambda checked=False, m=mode_id: self._set_trial_mode(m))
            self._trial_mode_group.addButton(btn)
            top_bar.addWidget(btn)
            self.trial_mode_buttons[mode_id] = btn

        self.trial_hold_toggle = QPushButton("Show Before")
        self.trial_hold_toggle.setCheckable(True)
        self.trial_hold_toggle.setProperty("compact", True)
        self.trial_hold_toggle.toggled.connect(lambda on: self.trial_compare.set_holding_before(on))
        self.trial_hold_toggle.hide()
        top_bar.addWidget(self.trial_hold_toggle)

        self.trial_before_source = QComboBox(self.trial)
        self.trial_before_source.setObjectName("trialBeforeSource")
        self.trial_before_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.trial_before_source.setMinimumContentsLength(3)
        self.trial_before_source.setMinimumWidth(0)
        self.trial_before_source.setMaximumWidth(210)
        self.trial_before_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.trial_before_source.addItem("Current edit", "current")
        self.trial_before_source.addItem("Camera as-shot", "camera_as_shot")
        self.trial_before_source.addItem("RAW baseline", "raw_baseline")
        self.trial_before_source.currentIndexChanged.connect(self._on_trial_before_source_changed)
        top_bar.addWidget(self.trial_before_source, 1)

        top_bar.addStretch()

        self._trial_zoom_group = QButtonGroup(self.trial)
        self.trial_zoom_buttons = {}
        for factor, zlabel in ((1.0, "Fit"), (2.0, "2x"), (3.0, "3x")):
            zbtn = QPushButton(zlabel)
            zbtn.setCheckable(True)
            zbtn.setProperty("compact", True)
            zbtn.setChecked(factor == 1.0)
            zbtn.clicked.connect(lambda checked=False, z=factor: self.trial_compare.set_zoom(z))
            self._trial_zoom_group.addButton(zbtn)
            top_bar.addWidget(zbtn)
            self.trial_zoom_buttons[factor] = zbtn
        trial_layout.addLayout(top_bar)

        self.trial_before_note = ElidedLabel()
        self.trial_before_note.setProperty("secondary", True)
        self.trial_before_note.setStyleSheet("color:#d9b36c; font-size:12px;")
        self.trial_before_note.hide()
        trial_layout.addWidget(self.trial_before_note)

        self.trial_candidate_bar = QWidget(self.trial)
        self.trial_candidate_bar.setObjectName("trialCandidateBar")
        self.trial_candidate_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.trial_candidate_bar.setMinimumWidth(0)
        cand_bar_layout = QHBoxLayout(self.trial_candidate_bar)
        cand_bar_layout.setContentsMargins(0, 0, 0, 0)
        cand_bar_layout.setSpacing(6)
        self._trial_candidate_group = QButtonGroup(self.trial)
        self._trial_candidate_btn_layout = QHBoxLayout()
        self._trial_candidate_btn_layout.setContentsMargins(0, 0, 0, 0)
        self._trial_candidate_btn_layout.setSpacing(4)
        cand_bar_layout.addLayout(self._trial_candidate_btn_layout)
        self.trial_candidate_meta = ElidedLabel()
        self.trial_candidate_meta.setProperty("secondary", True)
        self.trial_candidate_meta.setStyleSheet("color:#b6c6da; font-size:12px;")
        self.trial_candidate_meta.setAccessibleName("Selected trial candidate score")
        cand_bar_layout.addWidget(self.trial_candidate_meta, 1)
        self.trial_candidate_bar.hide()
        trial_layout.addWidget(self.trial_candidate_bar)

        self.trial_splitter = QSplitter(Qt.Orientation.Horizontal, self.trial)
        self.trial_splitter.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.trial_splitter.setChildrenCollapsible(False)
        self.trial_compare = TrialCompareWidget(self.trial_splitter)
        self.trial_compare.zoomChanged.connect(self._sync_trial_zoom_buttons)
        self.trial_compare.holdingChanged.connect(self._sync_trial_hold_toggle)
        self.trial_splitter.addWidget(self.trial_compare)

        self.trial_actions_panel = QFrame(self.trial_splitter)
        self.trial_actions_panel.setObjectName("trialActionsPanel")
        self.trial_actions_panel.setMinimumSize(160, 96)
        self.trial_actions_panel.setMaximumWidth(360)
        trial_actions_box = QVBoxLayout(self.trial_actions_panel)
        trial_actions_box.setContentsMargins(8, 6, 8, 6)
        trial_actions_box.setSpacing(4)
        trial_actions_header = QHBoxLayout()
        trial_actions_header.setContentsMargins(0, 0, 0, 0)
        trial_actions_header.setSpacing(4)
        self.trial_actions_title = ElidedLabel()
        self.trial_actions_title.setStyleSheet("font-weight:600; font-size:12px; color:#e4e4e4;")
        trial_actions_header.addWidget(self.trial_actions_title, 1)
        self.trial_select_all = QPushButton("All")
        self.trial_select_all.setProperty("compact", True)
        self.trial_select_all.clicked.connect(self.select_all_action_items)
        trial_actions_header.addWidget(self.trial_select_all)
        self.trial_select_none = QPushButton("None")
        self.trial_select_none.setProperty("compact", True)
        self.trial_select_none.clicked.connect(self.clear_action_items)
        trial_actions_header.addWidget(self.trial_select_none)
        trial_actions_box.addLayout(trial_actions_header)

        self.trial_subset_status = ElidedLabel()
        self.trial_subset_status.setProperty("secondary", True)
        trial_actions_box.addWidget(self.trial_subset_status)

        self.trial_actions_scroll = QScrollArea()
        self.trial_actions_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.trial_actions_scroll.setWidgetResizable(True)
        self.trial_actions_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.trial_actions_scroll.setMinimumHeight(32)
        self.trial_actions_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.trial_actions_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.trial_actions_container = QWidget()
        self.trial_actions_layout = QVBoxLayout(self.trial_actions_container)
        self.trial_actions_layout.setContentsMargins(2, 0, 2, 2)
        self.trial_actions_layout.setSpacing(2)
        self.trial_actions_scroll.setWidget(self.trial_actions_container)
        self.trial_actions_container.setAutoFillBackground(False)
        trial_actions_box.addWidget(self.trial_actions_scroll, 1)
        self.trial_actions_panel.hide()
        self.trial_splitter.addWidget(self.trial_actions_panel)
        if self.trial_splitter.handle(1) is not None:
            self.trial_splitter.handle(1).setFocusPolicy(Qt.FocusPolicy.NoFocus)
        trial_layout.addWidget(self.trial_splitter, 1)

        # Compatibility holders for scripts/tests inspecting labels directly
        self.trial_titles = [QLabel(), QLabel()]
        self.trial_images = [QLabel(), QLabel()]

        self.trial_crop_box = QWidget()
        crop_layout = QHBoxLayout(self.trial_crop_box)
        crop_layout.setContentsMargins(0, 0, 0, 0)
        self.trial_crop_label = QLabel()
        self.trial_crop_label.setWordWrap(True)
        self.trial_crop_image = QLabel()
        self.trial_crop_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.trial_crop_image.setFixedSize(56, 56)
        crop_layout.addWidget(self.trial_crop_image)
        crop_layout.addWidget(self.trial_crop_label, 1)
        self.trial_crop_box.hide()
        trial_layout.addWidget(self.trial_crop_box)
        self.trial_report = QTextBrowser()
        self.trial_report.setTabChangesFocus(True)
        self.trial_report.setMinimumHeight(36)
        self.trial_report.setMaximumHeight(96)
        trial_layout.addWidget(self.trial_report)

        trial_footer = QHBoxLayout()
        trial_footer.setSpacing(8)
        self.trial_apply = QPushButton("Apply suggestion (1 Undo)")
        self.trial_apply.clicked.connect(self._apply_from_trial)
        trial_footer.addWidget(self.trial_apply)
        self.trial_refine_button = QToolButton()
        self.trial_refine_button.setObjectName("trialRefineButton")
        self.trial_refine_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.trial_refine_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.trial_refine_menu = QMenu(self.trial_refine_button)
        self.trial_refine_actions = {}
        for steer_id in CANDIDATE_STEER_ORDER:
            act = self.trial_refine_menu.addAction(CANDIDATE_STEER_LABELS[steer_id][0])
            act.triggered.connect(lambda checked=False, sid=steer_id: self.request_candidate_refine(sid))
            self.trial_refine_actions[steer_id] = act
        self.trial_refine_button.setMenu(self.trial_refine_menu)
        self.trial_refine_button.hide()
        trial_footer.addWidget(self.trial_refine_button)
        trial_footer.addStretch()
        self.trial_close = QPushButton("Close")
        self.trial_close.clicked.connect(self.trial.hide)
        trial_footer.addWidget(self.trial_close)
        trial_layout.addLayout(trial_footer)
        self._rebuild_trial_tab_chain()
        self.trial.resize(1280, 820)
        self._copied_timer = QTimer(self)
        self._copied_timer.setSingleShot(True)
        self._copied_timer.timeout.connect(self._reset_copy_label)
        self._diag_copied_timer = QTimer(self)
        self._diag_copied_timer.setSingleShot(True)
        self._diag_copied_timer.timeout.connect(self._reset_diagnostics_copy_label)
        self._update_reader_chrome_texts()
        self._update_trial_chrome_texts()
        self._update_action_selector_texts()
        self._sync_reader()

    @property
    def active_trial_index(self) -> int | None:
        return self._active_trial_index

    def active_trial_candidate(self):
        if self._active_trial_index is None:
            return None
        return next((c for c in self._trial_candidates if c.trial_index == self._active_trial_index), None)

    def selected_trial_action(self) -> tuple[Any | None, Any | None, int | None]:
        """Return (active_action, active_report, active_trial_index) for apply & subset previews."""
        cand = self.active_trial_candidate()
        if cand is not None and getattr(cand, "actions", ()):
            return cand.actions[0], cand.report, cand.trial_index
        feedback = self.output._feedback
        if feedback is None:
            return None, None, None
        actions = getattr(feedback, "actions", ()) or ()
        return (actions[0] if actions else None), feedback.agent_report, None

    def _best_trial_candidate(self):
        valid = [c for c in self._trial_candidates if getattr(c, "can_apply", False)]
        if not valid:
            return None
        return max(valid, key=candidate_rank_key)

    def select_trial_candidate(self, trial_index: int) -> None:
        if not any(c.trial_index == trial_index for c in self._trial_candidates):
            raise ValueError(f"Unknown trial candidate: {trial_index}")
        if trial_index == self._active_trial_index:
            btn = self._trial_candidate_buttons.get(trial_index)
            if btn is not None and not btn.isChecked():
                btn.blockSignals(True)
                btn.setChecked(True)
                btn.blockSignals(False)
            return
        if self._active_trial_index is not None:
            self._selected_ids_by_trial[self._active_trial_index] = set(self._selected_item_ids)
        self._active_trial_index = int(trial_index)
        self._selection_epoch += 1
        cand = self.active_trial_candidate()
        if cand is not None and len(cand.actions) == 1:
            self._action_items = extract_action_items(cand.actions[0], self.output._values)
        else:
            self._action_items = ()
        saved = self._selected_ids_by_trial.get(self._active_trial_index)
        valid_ids = {item.id for item in self._action_items}
        self._selected_item_ids = set(saved & valid_ids) if saved is not None else valid_ids
        self._subset_preview_pending_ids = None
        self._subset_preview_error = ""
        self.trialSubsetPreviewCancelled.emit()
        for tid, btn in self._trial_candidate_buttons.items():
            want = tid == self._active_trial_index
            if btn.isChecked() != want:
                btn.blockSignals(True)
                btn.setChecked(want)
                btn.blockSignals(False)
        self._rebuild_action_checklists()
        self._update_trial_candidate_meta()
        self._update_trial_report_text()
        if self.trial.isVisible():
            self.trial_actions_panel.setVisible(bool(self._action_items) and not self._is_policy_blocked())
        self._sync_reader()
        self._refresh_trial_preview_for_selection()

    def _update_trial_candidate_meta(self) -> None:
        cand = self.active_trial_candidate()
        if cand is None or len(self._trial_candidates) < 2 or self._is_policy_blocked():
            self.trial_candidate_meta.setText("")
            return
        zh = getattr(self, "_lang", "en") == "zh"
        best = self._best_trial_candidate()
        score_val = float(cand.score.total)
        if zh:
            status_str = "通过核验" if cand.can_apply else "未通过/需注意"
            note = f"试调 {cand.trial_index}：{score_val:.1f}/100（{status_str}）"
            if best is not None and best.trial_index == cand.trial_index:
                note += " · 最佳候选"
            elif best is not None:
                gap = float(best.score.total) - score_val
                note += f" · 较试调 {best.trial_index} 低 {gap:.1f} 分" if gap > 0.05 else f" · 最佳为试调 {best.trial_index}"
            if cand.can_apply and best is not None and best.trial_index != cand.trial_index:
                higher = [c for c in self._trial_candidates if getattr(c, "can_apply", False) and candidate_rank_key(c) > candidate_rank_key(cand)]
                near_dup, _ = find_near_duplicate(cand, higher)
                if near_dup is not None:
                    note += f" · 与试调 {near_dup} 相近"
        else:
            status_str = "valid" if cand.can_apply else "held"
            note = f"Trial {cand.trial_index}: {score_val:.1f}/100 ({status_str})"
            if best is not None and best.trial_index == cand.trial_index:
                note += " · Best candidate"
            elif best is not None:
                gap = float(best.score.total) - score_val
                note += f" · -{gap:.1f} vs Trial {best.trial_index}" if gap > 0.05 else f" · Best: Trial {best.trial_index}"
            if cand.can_apply and best is not None and best.trial_index != cand.trial_index:
                higher = [c for c in self._trial_candidates if getattr(c, "can_apply", False) and candidate_rank_key(c) > candidate_rank_key(cand)]
                near_dup, _ = find_near_duplicate(cand, higher)
                if near_dup is not None:
                    note += f" · similar to Trial {near_dup}"
        self.trial_candidate_meta.setText(note)

    def _rebuild_trial_candidate_bar(self) -> None:
        while self._trial_candidate_btn_layout.count():
            child = self._trial_candidate_btn_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                self._trial_candidate_group.removeButton(widget)
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self._trial_candidate_buttons.clear()

        show_bar = len(self._trial_candidates) >= 2 and not self._is_policy_blocked()
        self.trial_candidate_bar.setVisible(show_bar)
        if not show_bar:
            self.trial_candidate_meta.setText("")
            return

        zh = getattr(self, "_lang", "en") == "zh"
        best = self._best_trial_candidate()
        best_idx = best.trial_index if best is not None else None
        compact_names = len(self._trial_candidates) >= 5
        for cand in self._trial_candidates:
            is_best = best_idx is not None and cand.trial_index == best_idx
            star = " ★" if is_best else ""
            if compact_names:
                text = f"#{cand.trial_index}{star}"
            else:
                text = f"试调 {cand.trial_index}{star}" if zh else f"Trial {cand.trial_index}{star}"
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setProperty("compact", True)
            btn.setChecked(cand.trial_index == self._active_trial_index)
            score_val = float(cand.score.total)
            action_text = _display_action_label(getattr(cand, "action_label", ""), zh)
            if zh:
                best_note = "，推荐最佳" if is_best else ""
                acc = f"切换到第 {cand.trial_index} 次试调候选（客观分 {score_val:.1f}/100{best_note}）"
                tip = f"第 {cand.trial_index} 次试调 · {score_val:.1f}/100{best_note}" + (f" · {action_text}" if action_text else "")
            else:
                best_note = ", best candidate" if is_best else ""
                acc = f"Switch to Trial {cand.trial_index} candidate (score {score_val:.1f}/100{best_note})"
                tip = f"Trial #{cand.trial_index} · {score_val:.1f}/100{best_note}" + (f" · {action_text}" if action_text else "")
            btn.setAccessibleName(acc)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, tid=cand.trial_index: self.select_trial_candidate(tid))
            self._trial_candidate_group.addButton(btn)
            self._trial_candidate_btn_layout.addWidget(btn)
            self._trial_candidate_buttons[cand.trial_index] = btn
        self._update_trial_candidate_meta()

    def _update_trial_report_text(self) -> None:
        feedback = self.output._feedback
        active_action, _, _ = self.selected_trial_action()
        report = self.selection_report()
        if feedback is None or report is None:
            self.trial_report.setPlainText("")
            return
        zh = self._lang == "zh"
        report_lines = list(report.lines(zh))
        summary = agent_trace_summary(getattr(feedback, "agent_trace", ()), zh)
        if summary:
            report_lines.insert(0, summary)
        drift_note: str | None = None
        spec = self._matched_refine_spec
        if spec is not None and spec.get("feedback") is feedback:
            cand_action = None if self._is_policy_blocked() else active_action
            cand_drift = candidate_style_drift(
                spec["steer"],
                spec["base"],
                spec["anchor"],
                values_after_action(self.output._values, cand_action),
            )
            drift_note = format_refine_drift_notice(cand_drift, zh=zh)
        elif self._refine_drift_note is not None:
            drift_note = self._refine_drift_note[1 if zh else 0]
        if drift_note:
            report_lines.insert(0, drift_note)
        self.trial_report.setPlainText("\n".join(report_lines))

    def selected_action_item_ids(self) -> tuple[str, ...]:
        """Return currently checked CoachActionItem IDs in canonical item order."""
        return tuple(item.id for item in self._action_items if item.id in self._selected_item_ids)

    def set_action_item_selected(self, item_id: str, checked: bool) -> None:
        if not any(item.id == item_id for item in self._action_items):
            raise ValueError(f"Unknown coach action item: {item_id}")
        self._on_action_item_toggled(item_id, bool(checked))

    def select_all_action_items(self) -> None:
        if not self._action_items:
            return
        self._selected_item_ids = {item.id for item in self._action_items}
        self._sync_checkbox_widgets()
        self._after_selection_changed()

    def clear_action_items(self) -> None:
        if not self._action_items:
            return
        self._selected_item_ids.clear()
        self._sync_checkbox_widgets()
        self._after_selection_changed()

    def _toggle_action_selector(self, expanded: bool) -> None:
        can_show = bool(expanded) and bool(self._action_items) and not self._is_policy_blocked() and not self.output.is_suggestion_applied()
        self.action_selector_panel.setVisible(can_show)
        if self.select_actions_button.isChecked() != can_show:
            self.select_actions_button.blockSignals(True)
            self.select_actions_button.setChecked(can_show)
            self.select_actions_button.blockSignals(False)

    def _is_policy_blocked(self) -> bool:
        feedback = self.output._feedback
        if feedback is None:
            return False
        plan = feedback.agent_plan
        return bool(feedback.action_notice) or (plan is not None and plan.decision != "recommend")

    def _sync_checkbox_widgets(self) -> None:
        for mapping in (self._panel_checkboxes, self._trial_checkboxes):
            for item_id, cb in mapping.items():
                want = item_id in self._selected_item_ids
                if cb.isChecked() != want:
                    cb.blockSignals(True)
                    cb.setChecked(want)
                    cb.blockSignals(False)

    def _on_action_item_toggled(self, item_id: str, checked: bool) -> None:
        if checked:
            self._selected_item_ids.add(item_id)
        else:
            self._selected_item_ids.discard(item_id)
        self._selection_epoch += 1
        self._sync_checkbox_widgets()
        self._after_selection_changed()

    def _after_selection_changed(self) -> None:
        self._subset_preview_error = ""
        self._update_action_selector_texts()
        self._sync_reader()
        self._refresh_trial_preview_for_selection()

    @staticmethod
    def _clear_layout(box: QVBoxLayout) -> None:
        while box.count():
            child = box.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild_trial_tab_chain(self, ordered_trial_cbs: tuple[_ElidedCheckBox, ...] = ()) -> None:
        cand_buttons = tuple(
            self._trial_candidate_buttons[c.trial_index]
            for c in self._trial_candidates
            if c.trial_index in self._trial_candidate_buttons
        )
        _set_tab_chain(
            (
                self.trial_mode_buttons["split"],
                self.trial_mode_buttons["hold"],
                self.trial_mode_buttons["side_by_side"],
                self.trial_hold_toggle,
                self.trial_before_source,
                self.trial_zoom_buttons[1.0],
                self.trial_zoom_buttons[2.0],
                self.trial_zoom_buttons[3.0],
                *cand_buttons,
                self.trial_compare,
                self.trial_select_all,
                self.trial_select_none,
                *ordered_trial_cbs,
                self.trial_report,
                self.trial_apply,
                self.trial_refine_button,
                self.trial_close,
            )
        )

    def _rebuild_action_checklists(self) -> None:
        self._clear_layout(self.panel_actions_layout)
        self._clear_layout(self.trial_actions_layout)
        self._panel_checkboxes.clear()
        self._trial_checkboxes.clear()

        if not self._action_items:
            self.panel_select_all.setEnabled(False)
            self.panel_select_none.setEnabled(False)
            self.trial_select_all.setEnabled(False)
            self.trial_select_none.setEnabled(False)
            self._rebuild_trial_tab_chain()
            self._update_action_selector_texts()
            return

        zh = self._lang == "zh"
        gradients = self.output._gradients
        grouped = group_action_items(self._action_items)
        ordered_panel_cbs: list[_ElidedCheckBox] = []
        ordered_trial_cbs: list[_ElidedCheckBox] = []

        for group_key, group_items in grouped:
            group_pair = ACTION_GROUP_LABELS.get(group_key, ("Adjustments", "调整项"))
            group_title = group_pair[1 if zh else 0]
            for target_layout, cb_map, ordered_list in (
                (self.panel_actions_layout, self._panel_checkboxes, ordered_panel_cbs),
                (self.trial_actions_layout, self._trial_checkboxes, ordered_trial_cbs),
            ):
                header = QLabel(group_title)
                header.setProperty("secondary", True)
                header.setStyleSheet("color:#b6d6ff; font-weight:600; font-size:12px; margin-top:4px;")
                header.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                target_layout.addWidget(header)
                for item in group_items:
                    compact, full_tip = _display_action_item_label(item, zh, gradients)
                    cb = _ElidedCheckBox(compact, tooltip=full_tip)
                    cb.setAccessibleName(f"{group_title}: {full_tip}")
                    cb.setChecked(item.id in self._selected_item_ids)
                    cb.toggled.connect(lambda checked, iid=item.id: self._on_action_item_toggled(iid, checked))
                    target_layout.addWidget(cb)
                    cb_map[item.id] = cb
                    ordered_list.append(cb)

        self.panel_actions_layout.addStretch(1)
        self.trial_actions_layout.addStretch(1)
        _set_tab_chain((self.panel_select_all, self.panel_select_none, *ordered_panel_cbs, self.output))
        self._rebuild_trial_tab_chain(tuple(ordered_trial_cbs))
        self._update_action_selector_texts()

    def _update_action_selector_texts(self) -> None:
        zh = getattr(self, "_lang", "en") == "zh"
        total = len(self._action_items)
        selected_count = sum(1 for item in self._action_items if item.id in self._selected_item_ids)
        self.select_actions_button.setText(
            f"选择项 ({selected_count}/{total})" if zh else f"Select ({selected_count}/{total})"
        )
        self.select_actions_button.setAccessibleName(
            f"选择要应用的教练建议项，当前已选 {selected_count} / {total} 项"
            if zh
            else f"Select coach action items ({selected_count} of {total} selected)"
        )
        self.select_actions_button.setToolTip(
            "展开或折叠逐项勾选列表，自由组合需要应用的调整步骤。"
            if zh
            else "Toggle per-action checklist to apply or preview a subset of recommendations."
        )
        self.panel_selector_title.setText(
            f"已选 {selected_count}/{total} 项" if zh else f"Selected {selected_count}/{total}"
        )
        self.trial_actions_title.setText(
            f"调整项 ({selected_count}/{total})" if zh else f"Actions ({selected_count}/{total})"
        )
        all_text = "全选" if zh else "All"
        none_text = "清空" if zh else "None"
        for btn, acc, tip in (
            (
                self.panel_select_all,
                "全选所有建议调整项" if zh else "Select all suggested adjustments",
                "勾选当前建议中的全部调整项" if zh else "Check every adjustment in this recommendation",
            ),
            (
                self.trial_select_all,
                "全选所有试调调整项" if zh else "Select all trial adjustments",
                "勾选全部调整项并显示完整试调结果" if zh else "Check all adjustments to preview the full trial",
            ),
        ):
            btn.setText(all_text)
            btn.setAccessibleName(acc)
            btn.setToolTip(tip)
            btn.setEnabled(total > 0 and selected_count < total)
        for btn, acc, tip in (
            (
                self.panel_select_none,
                "清空已选建议调整项" if zh else "Clear all selected adjustments",
                "取消勾选所有调整项" if zh else "Uncheck all adjustments",
            ),
            (
                self.trial_select_none,
                "清空试调调整项" if zh else "Clear trial adjustments",
                "取消勾选所有调整项并对比当前状态" if zh else "Uncheck all items to compare with current edit",
            ),
        ):
            btn.setText(none_text)
            btn.setAccessibleName(acc)
            btn.setToolTip(tip)
            btn.setEnabled(total > 0 and selected_count > 0)

    def _set_trial_subset_status(self, state: str, selected_count: int = 0, total_count: int = 0, detail: str = "") -> None:
        zh = getattr(self, "_lang", "en") == "zh"
        if state == "full":
            msg = "完整试调 · 已全部勾选" if zh else "Full trial · all items checked"
        elif state == "empty":
            msg = "未勾选项目 · 画布显示原样" if zh else "0 items checked · showing current edit"
        elif state == "rendering":
            msg = f"正在离线渲染 {selected_count}/{total_count} 项预览…" if zh else f"Rendering {selected_count}/{total_count} subset preview…"
        elif state == "cached":
            msg = f"子集预览就绪 · {selected_count}/{total_count} 项" if zh else f"Subset preview ready · {selected_count}/{total_count}"
        elif state == "held":
            msg = f"所选 {selected_count}/{total_count} 项未通过检查" if zh else f"Selected edits held · {selected_count}/{total_count}"
        elif state == "error":
            msg = f"子集预览失败：{detail}" if zh else f"Subset preview failed: {detail}"
        else:
            msg = ""
        self.trial_subset_status.setText(msg)

    def _selection_evaluation(self) -> tuple[bool, bool]:
        """Return (has_effective_selection, is_partial_selection)."""
        if not self._action_items:
            return bool(self.output._actions), False
        selected = self.selected_action_item_ids()
        if not selected:
            return False, True
        is_partial = len(selected) < len(self._action_items)
        values = self.output._values
        base_action, _, _ = self.selected_trial_action()
        if values is not None and base_action is not None:
            try:
                composed = compose_action_subset(base_action, selected, values)
            except (ValueError, MaskCapacityError):
                return False, is_partial
            return composed is not None, is_partial
        return True, is_partial

    def selection_report(self) -> AgentReport | None:
        """Only the report for the exact checked items may authorize a partial edit."""
        _, full, idx = self.selected_trial_action()
        selected = self.selected_action_item_ids()
        if len(selected) == len(self._action_items):
            return full
        key = self._subset_cache_key(self.output._feedback, idx, selected)
        return self._subset_preview_cache.get(key)

    def can_apply_selection(self, selected: tuple[str, ...] | None) -> bool:
        """Match the requested items to the live candidate and its exact preview."""
        if self._trial_previews_paused:
            return False
        current = self.selected_action_item_ids()
        if selected is None:
            return len(current) == len(self._action_items)
        if not selected or current != tuple(selected):
            return False
        if len(current) == len(self._action_items):
            return True
        return not self._subset_preview_error and self.selection_report() is not None

    def _emit_apply(self, index: int = 0, *, override: bool = False) -> None:
        if index == 0 and self._action_items:
            selected = self.selected_action_item_ids()
            if not self.can_apply_selection(selected):
                return
            if len(selected) < len(self._action_items):
                self.applySubsetRequested.emit(0, selected, bool(override))
                return
        if override:
            self.applyOverrideRequested.emit(index)
        else:
            self.applyRequested.emit(index)

    def _sync_action_state(self) -> None:
        feedback = self.output._feedback
        if feedback is self._action_source_feedback:
            return
        self._action_source_feedback = feedback
        self._subset_preview_cache.clear()
        self._subset_preview_pending_ids = None
        self._subset_preview_error = ""
        self._trial_before_source_id = "current"
        self._trial_before_ref_cache.clear()
        self._trial_before_ref_pending = None
        self._trial_before_ref_error = ""
        if hasattr(self, "trial_before_source"):
            self.trial_before_source.blockSignals(True)
            self.trial_before_source.setCurrentIndex(0)
            self.trial_before_source.blockSignals(False)
        if hasattr(self, "trial_before_note"):
            self.trial_before_note.setText("")
            self.trial_before_note.hide()
        self._trial_splitter_sized_for = None
        self._selected_ids_by_trial.clear()
        self.trialSubsetPreviewCancelled.emit()
        self.trialBeforeSourceCancelled.emit()
        raw_cands = getattr(feedback, "trial_candidates", ()) or () if feedback is not None else ()
        valid_cands = tuple(
            c for c in raw_cands
            if getattr(c, "report", None) is not None and c.report.trial_preview is not None
        )
        self._trial_candidates = valid_cands
        actions = feedback.actions if feedback is not None else ()
        active_idx: int | None = None
        if len(valid_cands) >= 2:
            if actions:
                same_edits = [c for c in valid_cands if getattr(c, "actions", ()) == actions]
                matched = next((c for c in same_edits if c.report is feedback.agent_report), None)
                if matched is None and same_edits:
                    matched = same_edits[0]
                if matched is not None:
                    active_idx = matched.trial_index
            if active_idx is None:
                best = self._best_trial_candidate()
                active_idx = best.trial_index if best is not None else valid_cands[-1].trial_index
        elif len(valid_cands) == 1:
            active_idx = valid_cands[0].trial_index
        self._active_trial_index = active_idx
        self._selection_epoch += 1

        active_cand = self.active_trial_candidate()
        source_actions = active_cand.actions if active_cand is not None else actions
        if feedback is not None and len(source_actions) == 1:
            self._action_items = extract_action_items(source_actions[0], self.output._values)
        else:
            self._action_items = ()
        self._selected_item_ids = {item.id for item in self._action_items}
        self.select_actions_button.blockSignals(True)
        self.select_actions_button.setChecked(False)
        self.select_actions_button.blockSignals(False)
        self.action_selector_panel.hide()
        self._rebuild_trial_candidate_bar()
        self._rebuild_action_checklists()

    def _sync_reader(self, *, force=False):
        self._sync_action_state()
        output, reader = self.output, self.reader_output
        available = output._feedback is not None
        for button in (self.reader_button, self.copy_button, self.reader_copy, *self.reader_sections):
            button.setEnabled(available)
        zh = getattr(self, "_lang", "en") == "zh"
        active_action, active_report, _ = self.selected_trial_action()
        actions = (active_action,) if active_action is not None else (output._actions if available else ())
        action_texts = [_display_action_label(action.label, zh) for action in actions]
        self.changes_label.setText(" · ".join(action_texts))
        self.changes_label.setVisible(bool(actions))
        diag_notice = output._diagnostic_notice if not available else None
        show_diag_btn = bool(diag_notice and diag_notice.get("show_diagnostics_link"))
        show_budget_btn = bool(diag_notice and diag_notice.get("show_budget_link"))
        self.diagnostics_button.setVisible(show_diag_btn)
        self.diagnostics_button.setEnabled(show_diag_btn)
        self.diagnostics_button.setText("运行诊断…" if zh else "Run diagnostics…")
        self.diagnostics_button.setAccessibleName("打开运行诊断视图" if zh else "Open run diagnostics view")
        self.diagnostics_button.setToolTip(
            "查看脱敏后的最近运行诊断与中止原因。" if zh else "Inspect sanitized recent run diagnostics and abort reason."
        )
        bkind = str(diag_notice.get("budget_action_kind") or "budget") if diag_notice else "budget"
        if bkind == "local_ai":
            btext = "本地模型…" if zh else "Local AI…"
            bacc = "打开本地模型设置" if zh else "Open Local AI settings"
            btip = "检查本地引擎、模型校验与请求上限。" if zh else "Check the local engine, model verification, and request limit."
        elif bkind == "connection":
            btext = "连接设置…" if zh else "Connection…"
            bacc = "打开连接设置" if zh else "Open connection settings"
            btip = "检查 API 密钥、地址与超时设置。" if zh else "Check API key, endpoint, and timeout settings."
        else:
            btext = "调整预算…" if zh else "Adjust budget…"
            bacc = "打开预算与连接设置" if zh else "Open budget and connection settings"
            btip = "调整当前会话的请求次数或金额预算上限。" if zh else "Adjust session request or dollar allocation limits."
        self.budget_settings_button.setVisible(show_budget_btn)
        self.budget_settings_button.setEnabled(show_budget_btn)
        self.budget_settings_button.setText(btext)
        self.budget_settings_button.setAccessibleName(bacc)
        self.budget_settings_button.setToolTip(btip)
        self._actions_filler.setVisible(available or show_diag_btn or show_budget_btn)
        self.more_button.setVisible(available)
        self.changes_action.setEnabled(bool(actions))
        applied = output.is_suggestion_applied()
        report = active_report if active_report is not None else (output._feedback.agent_report if available else None)
        selected_report = self.selection_report()
        checked = not (available and output._feedback.agent_plan) or bool(selected_report and selected_report.can_apply)
        stale = (
            output.reference_revision is not None
            or output._superseded_question
            or output._superseded_coach
            or output._question_changed()
        )
        blocked_by_policy = self._is_policy_blocked()
        total_items = len(self._action_items)
        selected_ids = self.selected_action_item_ids()
        selected_count = len(selected_ids)
        has_effective, is_partial = self._selection_evaluation()
        ready = self.can_apply_selection(selected_ids if is_partial else None)
        show_select_btn = (
            available
            and not applied
            and not blocked_by_policy
            and not stale
            and (total_items >= 2 or is_partial)
        )
        self.select_actions_button.setVisible(show_select_btn)
        if not show_select_btn:
            self._toggle_action_selector(False)
        can_apply = (
            available
            and bool(actions)
            and not applied
            and not blocked_by_policy
            and checked
            and not stale
            and has_effective
            and ready
        )
        trial_available = bool(report and report.trial_preview is not None)
        self.trial_button.setVisible(trial_available)
        self.trial_button.setEnabled(trial_available and not stale)
        if hasattr(self, "trial") and (not self.trial_button.isEnabled() or self._trial_feedback is not output._feedback):
            self.trial.hide()

        if available and applied:
            btn_text = self._applied_label()
        elif total_items > 0 and is_partial:
            btn_text = (
                f"应用已选 ({selected_count}/{total_items})"
                if zh
                else f"Apply selected ({selected_count}/{total_items})"
            )
        else:
            btn_text = "应用建议" if zh else "Apply suggestion"

        if total_items > 0 and selected_count == 0:
            btn_tip = (
                "请至少勾选一项调整后再应用。"
                if zh
                else "Select at least one adjustment item to apply."
            )
        elif total_items > 0 and is_partial and not has_effective:
            btn_tip = (
                "当前勾选项目相对编辑状态无净变化。"
                if zh
                else "Selected items produce no net parameter change against the current state."
            )
        elif is_partial and not ready:
            btn_tip = ("等待所选调整的预览。若预览失败，请重新打开试调窗口。" if zh else
                       "Wait for the selected preview. Reopen Preview trial to retry if it fails.")
        elif is_partial and not checked:
            btn_tip = "所选调整未通过检查，请打开试调查看原因。" if zh else "Open Preview trial to review the failed checks."
        elif action_texts:
            btn_tip = f"单步可撤销应用：{action_texts[0]}" if zh else f"Apply in one undoable step: {action_texts[0]}"
        else:
            btn_tip = (
                "单步可撤销应用教练推荐的调整或局部蒙版。"
                if zh
                else "Apply the coach's recommended adjustment or local lighting mask in one undoable step."
            )

        for btn in (self.apply_button, self.reader_apply):
            btn.setVisible(bool(actions))
            btn.setEnabled(can_apply)
            btn.setText(btn_text)
            btn.setToolTip(btn_tip)
        self.apply_button.setAccessibleName(btn_text)
        self.reader_apply.setAccessibleName(f"{btn_text}（阅读器）" if zh else f"{btn_text} (reader)")
        self._copied_timer.stop()
        self._reset_copy_label()
        if hasattr(self, "trial_apply"):
            self._sync_trial_apply_button()
        # Editing can invalidate a reply many times per gesture. Do not lay
        # out a second long document until the reader is actually being used.
        # Clearing/changing photos still clears any hidden old response.
        if available and not (force or self.reader.isVisible()):
            return
        same_reply = output._feedback is reader._feedback
        scroll = reader.verticalScrollBar().value() if same_reply else 0
        if output._feedback is None:
            if output._diagnostic_notice is not None:
                reader._diagnostic_notice = dict(output._diagnostic_notice)
                reader._notice_kind = output._notice_kind
                reader._feedback = None
                reader._actions = ()
                reader._render_diagnostic_notice()
            else:
                reader.setPlainText(output.toPlainText())
        else:
            reader._feedback = output._feedback
            reader._question_draft = output._question_draft
            reader._superseded_question = output._superseded_question
            reader._superseded_coach = output._superseded_coach
            reader.reference_revision = output.reference_revision
            reader._gradients = output._gradients
            reader._values = output._values
            reader._preview_pixels = output._preview_pixels
            reader._budget_action_kind = output._budget_action_kind
            reader._actions = output._actions
            reader._applied_subset_action = output._applied_subset_action
            reader._applied_subset_counts = output._applied_subset_counts
            if not same_reply:
                reader.evidence_expanded = False
                reader.trace_expanded = False
            reader._render_feedback()
        reader.verticalScrollBar().setValue(scroll)

    def _sync_trial_hold_toggle(self, holding: bool) -> None:
        self.trial_hold_toggle.blockSignals(True)
        self.trial_hold_toggle.setChecked(bool(holding))
        self.trial_hold_toggle.blockSignals(False)

    def _sync_trial_zoom_buttons(self, zoom_factor: float) -> None:
        self._trial_zoom_group.setExclusive(False)
        for factor, zbtn in self.trial_zoom_buttons.items():
            zbtn.setChecked(abs(zoom_factor - factor) < 1e-3)
        self._trial_zoom_group.setExclusive(True)

    def _set_trial_mode(self, mode: str) -> None:
        self.trial_compare.set_mode(mode)
        self.trial_hold_toggle.setVisible(mode == "hold")
        if mode != "hold":
            self.trial_hold_toggle.setChecked(False)
            self.trial_compare.set_holding_before(False)

    def _update_reader_chrome_texts(self) -> None:
        zh = getattr(self, "_lang", "en") == "zh"
        title = "PhotoCoach · 教练阅读器" if zh else "PhotoCoach · Coach reader"
        self.reader.setWindowTitle(title)
        self.reader.setAccessibleName(title)
        sections = (
            ("解答", "跳转到回复中的解答部分"),
            ("步骤", "跳转到回复中的调整步骤"),
            ("停止条件", "跳转到回复中的停止检查条件"),
            ("原因", "跳转到回复中的原理与依据"),
        ) if zh else (
            ("Answer", "Jump to answer in this response"),
            ("Steps", "Jump to steps in this response"),
            ("Stop", "Jump to stop in this response"),
            ("Why", "Jump to why in this response"),
        )
        for btn, (label, tip) in zip(self.reader_sections, sections):
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setAccessibleName(tip)
        self.reader_diagnostics_button.setText("运行诊断" if zh else "Diagnostics")
        self.reader_diagnostics_button.setToolTip(
            "切换查看最近本地智能体 v2 的脱敏运行、Ollama 与上下文压缩诊断"
            if zh
            else "Toggle sanitized recent Agent v2 Ollama and compaction run diagnostics"
        )
        self.reader_diagnostics_button.setAccessibleName("切换运行诊断视图" if zh else "Toggle run diagnostics view")
        self.reader_diagnostics_summary.setText(
            "已脱敏：绝不显示本地路径、API 密钥或原始推理文本"
            if zh
            else "Sanitized local trace: file paths, API keys & raw thinking text omitted"
        )
        self.reader_diagnostics_refresh.setText("刷新" if zh else "Refresh")
        self.reader_diagnostics_refresh.setAccessibleName("刷新最近运行诊断" if zh else "Refresh recent run diagnostics")
        self.reader_diagnostics_refresh.setToolTip(
            "重新从本地脱敏遥测中加载最近的 Coach 运行记录" if zh else "Reload recent sanitized Coach runs from local telemetry"
        )
        self._reset_diagnostics_copy_label()
        self.reader_diagnostics_copy.setAccessibleName("复制运行诊断摘要" if zh else "Copy run diagnostics summary")
        self.reader_diagnostics_view.setAccessibleName(
            "脱敏后的本地智能体运行诊断" if zh else "Sanitized agent run diagnostics"
        )
        self.reader_output.setAccessibleName("完整 AI 教练回复" if zh else "Full photo coach response")
        self.reader_apply.setAccessibleName("在阅读窗口应用教练建议" if zh else "Apply suggestion from reader")
        self.reader_copy.setAccessibleName("复制完整教练回复" if zh else "Copy full coach response")
        self.reader_close.setText("关闭" if zh else "Close")
        self.reader_close.setAccessibleName("关闭教练阅读器" if zh else "Close coach reader")

    def _update_trial_chrome_texts(self) -> None:
        zh = getattr(self, "_lang", "en") == "zh"
        self.trial.setWindowTitle("PhotoCoach · 试调对比" if zh else "PhotoCoach · Proposed edit")
        self.trial.setAccessibleName(self.trial.windowTitle())
        mode_labels = {
            "split": ("卷帘对比" if zh else "Split wipe"),
            "hold": ("按住对比" if zh else "Hold Before"),
            "side_by_side": ("左右并排" if zh else "Side by side"),
        }
        mode_acc = {
            "split": ("卷帘分屏对比模式" if zh else "Split wipe comparison mode"),
            "hold": ("按住查看原图模式" if zh else "Hold Before comparison mode"),
            "side_by_side": ("左右并排对比模式" if zh else "Side by side comparison mode"),
        }
        for mode_id, btn in self.trial_mode_buttons.items():
            btn.setText(mode_labels[mode_id])
            btn.setAccessibleName(mode_acc[mode_id])
        self.trial_hold_toggle.setText("显示原图" if zh else "Show Before")
        self.trial_hold_toggle.setAccessibleName("切换显示原图" if zh else "Toggle showing Before image")
        self.trial_zoom_buttons[1.0].setText("适配" if zh else "Fit")
        for factor, zbtn in self.trial_zoom_buttons.items():
            zname = zbtn.text()
            zbtn.setAccessibleName(f"试调对比缩放 {zname}" if zh else f"Trial comparison zoom {zname}")
        if hasattr(self, "trial_before_label"):
            self.trial_before_label.setText("对比基准" if zh else "Before")
        if hasattr(self, "trial_before_source"):
            self.trial_before_source.setAccessibleName("试调对比基准参考源" if zh else "Trial comparison before reference")
            before_labels = {
                "current": ("当前编辑" if zh else "Current edit"),
                "camera_as_shot": ("机内直出" if zh else "Camera as-shot"),
                "raw_baseline": ("RAW 初始显影" if zh else "RAW baseline"),
            }
            for i in range(self.trial_before_source.count()):
                key = str(self.trial_before_source.itemData(i) or "")
                if key in before_labels:
                    self.trial_before_source.setItemText(i, before_labels[key])
            self.trial_before_source.setToolTip(
                "可对比当前编辑、机内嵌入的 JPEG 或 RAW 初始显影。" if zh else
                "Compare with the current edit, the camera's embedded JPEG or the initial RAW development."
            )
        self.trial_compare.setAccessibleName(
            "试调对比画布（左右键微调分屏，加减号或滚轮缩放，0 键复位）"
            if zh
            else "Trial comparison viewer (Left/Right nudge split, +/- or wheel zoom, 0 reset)"
        )
        self.trial_actions_panel.setAccessibleName("教练建议子集勾选项" if zh else "Selectable trial action items")
        self.trial_candidate_meta.setAccessibleName("当前候选试调客观评分" if zh else "Selected trial candidate score")
        self.trial_report.setAccessibleName("试调自检报告与工作流" if zh else "Trial verification report")
        self.trial_close.setText("关闭" if zh else "Close")
        self.trial_close.setAccessibleName("关闭试调对比" if zh else "Close trial comparison")
        self.trial_refine_button.setText("继续微调…" if zh else "Refine…")
        self.trial_refine_button.setAccessibleName(
            "基于所选候选继续微调（仅填入问题，不会发送）" if zh else "Refine selected candidate (prefills a question; nothing is sent)"
        )
        self.trial_refine_button.setToolTip(
            "为当前选中的试调候选填写一条定向追问；需要你确认后才会发送，且不会自动应用。"
            if zh
            else "Prefill a scoped follow-up question for the selected candidate. Nothing is sent until you confirm, and nothing is applied automatically."
        )
        for steer_id, act in self.trial_refine_actions.items():
            act.setText(CANDIDATE_STEER_LABELS[steer_id][1 if zh else 0])

    def _applied_label(self) -> str:
        text = "已应用" if self._lang == "zh" else "Applied"
        counts = self.output._applied_subset_counts
        return f"{text} ({counts[0]}/{counts[1]})" if counts and counts[0] < counts[1] else text

    def _sync_trial_apply_button(self) -> None:
        try:
            self._sync_trial_apply_button_state()
        finally:
            self._sync_trial_refine_button()

    def _effective_refine_items(self) -> tuple[CoachActionItem, ...]:
        if not self._action_items:
            return ()
        selected_ids = set(self.selected_action_item_ids())
        if not selected_ids:
            return ()
        if len(selected_ids) < len(self._action_items):
            return tuple(item for item in self._action_items if item.id in selected_ids)
        return self._action_items

    def _sync_trial_refine_button(self) -> None:
        # Steering is offered only for uncommitted, unblocked proposals with a rendered trial.
        output = self.output
        feedback = output._feedback
        show = (
            not self.trial_apply.isHidden()
            and feedback is not None
            and not output.is_suggestion_applied()
        )
        self.trial_refine_button.setVisible(show)
        if not show:
            return
        stale = output.reference_revision is not None or output._superseded_coach
        has_effective, _ = self._selection_evaluation()
        enabled = (not stale) and has_effective
        self.trial_refine_button.setEnabled(enabled)
        items = self._effective_refine_items()
        for steer_id, act in self.trial_refine_actions.items():
            act.setEnabled(enabled and candidate_steer_available(steer_id, items))

    def _sync_trial_apply_button_state(self) -> None:
        output = self.output
        feedback = output._feedback
        zh = getattr(self, "_lang", "en") == "zh"
        if feedback is None:
            self.trial_apply.hide()
            return
        active_action, active_report, _ = self.selected_trial_action()
        actions = (active_action,) if active_action is not None else output._actions
        report = active_report if active_report is not None else feedback.agent_report
        plan = feedback.agent_plan
        applied = output.is_suggestion_applied()
        stale = (
            output.reference_revision is not None
            or output._superseded_question
            or output._superseded_coach
            or output._question_changed()
        )
        blocked_by_policy = bool(feedback.action_notice) or (plan is not None and plan.decision != "recommend")
        if not actions or blocked_by_policy or report is None or report.trial_preview is None:
            self.trial_apply.hide()
            return
        self.trial_apply.show()
        if applied:
            self.trial_apply.setEnabled(False)
            self.trial_apply.setStyleSheet("")
            self.trial_apply.setText(self._applied_label())
            self.trial_apply.setAccessibleName(self.trial_apply.text())
            return
        has_effective, is_partial = self._selection_evaluation()
        total_items = len(self._action_items)
        selected_count = len(self.selected_action_item_ids())
        ready = self.can_apply_selection(self.selected_action_item_ids() if is_partial else None)
        self.trial_apply.setEnabled(not stale and has_effective and ready)
        selection = self.selection_report()
        if selection is None or selection.can_apply:
            self.trial_apply.setStyleSheet(
                "QPushButton { background:#3566a5; border:1px solid #5787c6; color:#ffffff; padding:4px 12px; font-weight:600; }"
                "QPushButton:hover { background:#4076b9; }"
                "QPushButton:focus { background:#3d72b5; border-color:#c6e0ff; }"
                "QPushButton:disabled { background:#303944; color:#929aa4; border-color:#424b56; }"
            )
            if total_items > 0 and is_partial:
                self.trial_apply.setText(
                    f"应用已选 ({selected_count}/{total_items} · 可撤销)"
                    if zh
                    else f"Apply selected ({selected_count}/{total_items} · 1 Undo)"
                )
            else:
                self.trial_apply.setText("应用建议（可撤销）" if zh else "Apply suggestion (1 Undo)")
        else:
            self.trial_apply.setStyleSheet(
                "QPushButton { background:#4b3316; border:1px solid #d48b35; color:#ffe0b3; padding:4px 10px; font-weight:600; }"
                "QPushButton:hover { background:#63431c; }"
                "QPushButton:focus { border-color:#79afff; }"
                "QPushButton:disabled { background:#3a2b1a; color:#9c8870; border-color:#6d5130; }"
            )
            if total_items > 0 and is_partial:
                self.trial_apply.setText(
                    f"仍要应用已选 ({selected_count}/{total_items})"
                    if zh
                    else f"Apply selected anyway ({selected_count}/{total_items})"
                )
            else:
                self.trial_apply.setText("仍要应用（可一步撤销）" if zh else "Apply anyway (1 Undo)")
        self.trial_apply.setAccessibleName(self.trial_apply.text())

    def _apply_from_trial(self) -> None:
        feedback = self.output._feedback
        if feedback is None or not self.trial_apply.isEnabled():
            return
        report = self.selection_report()
        has_fg_conflict = bool(report is not None and not report.can_apply and report.foreground_conflict is not None)
        if not has_fg_conflict:
            self.trial.hide()
        self._emit_apply(0, override=bool(report is not None and not report.can_apply))

    def _refine_target_labels(self, action, zh: bool, items: tuple[CoachActionItem, ...] | None = None) -> list[str]:
        use_items = self._action_items if items is None else items
        labels = [
            _display_action_item_label(item, zh, self.output._gradients)[0]
            for item in use_items
        ]
        if not labels and action is not None:
            labels = [seg for seg in _display_action_label(getattr(action, "label", ""), zh).split(" · ") if seg.strip()]
        return labels

    def request_candidate_refine(self, steer_id: str) -> str:
        """Compose a scoped follow-up for the selected candidate and hand it to the question box.

        Never sends a request or mutates edits: MainWindow only prefills the question and holds
        the uncommitted candidate snapshot until explicit Ask/SendReviewDialog confirmation.
        """
        output = self.output
        feedback = output._feedback
        if feedback is None or self._is_policy_blocked() or output.is_suggestion_applied():
            return ""
        stale = output.reference_revision is not None or output._superseded_coach
        if stale:
            return ""
        has_effective, is_partial = self._selection_evaluation()
        if not has_effective:
            return ""
        action, active_report, trial_idx = self.selected_trial_action()
        effective_items = self._effective_refine_items()
        if action is None or not candidate_steer_available(steer_id, effective_items):
            return ""
        base = output._values
        effective_action = action
        selected_subset_only = False
        if self._action_items and is_partial:
            if base is None:
                return ""
            try:
                subset_action = compose_action_subset(action, self.selected_action_item_ids(), base)
            except (ValueError, MaskCapacityError):
                return ""
            if subset_action is None:
                return ""
            effective_action = subset_action
            selected_subset_only = True
        cand = self.active_trial_candidate()
        report = active_report if active_report is not None else feedback.agent_report
        score = float(cand.score.total) if cand is not None else (
            float(report.score.total) if (report is not None and getattr(report, "score", None) is not None) else None
        )
        can_apply = bool(cand.can_apply) if cand is not None else (
            bool(report.can_apply) if report is not None else None
        )
        zh = self._lang == "zh"
        target_labels = self._refine_target_labels(effective_action, zh, effective_items if selected_subset_only else self._action_items)
        en_target_labels = self._refine_target_labels(effective_action, False, effective_items if selected_subset_only else self._action_items)
        question = build_candidate_steering_question(
            steer_id,
            trial_index=trial_idx,
            score=score,
            can_apply=can_apply,
            target_labels=target_labels,
            lang="zh" if zh else "en",
        )
        anchor = values_after_action(base, effective_action)
        ref_ctx: dict[str, Any] | None = None
        self._pending_refine = None
        if base is not None and anchor is not None:
            raw_ref_ctx = build_candidate_refinement_context(
                steer_id,
                base,
                anchor,
                trial_index=trial_idx,
                candidate_score=score,
                candidate_can_apply=can_apply,
                selected_subset_only=selected_subset_only,
                target_labels=en_target_labels,
            )
            try:
                ref_ctx = validate_candidate_refinement_context(raw_ref_ctx)
            except ValueError:
                # Large BrushMask stroke payloads may exceed the strict 24 KiB context cap;
                # fall back gracefully to the bounded text question rather than failing at Ask time.
                ref_ctx = None
            # Both language headers are accepted so a mid-flight language switch still matches.
            self._pending_refine = {
                "steer": steer_id,
                "base": base,
                "anchor": anchor,
                "headers": tuple(
                    steering_header(trial_idx, score, can_apply, lang=lang) for lang in ("en", "zh")
                ),
            }
        self.trial.hide()
        self.refineRequested.emit(question, ref_ctx)
        return question

    @property
    def pending_refine_steer(self) -> str | None:
        return self._pending_refine["steer"] if self._pending_refine else None

    def clear_pending_refine(self) -> None:
        self._pending_refine = None
        self._matched_refine_spec = None
        self._refine_drift_note = None
        self.last_refine_drift = None

    def _on_output_feedback_available(self, available: bool) -> None:
        if not available:
            return
        # Any new reply retires the previous reply's drift note.
        self._matched_refine_spec = None
        self._refine_drift_note = None
        self.last_refine_drift = None
        pending = self._pending_refine
        self._pending_refine = None
        feedback = self.output._feedback
        if pending is None or feedback is None:
            return
        first_line = str(getattr(feedback, "question", "") or "").split("\n", 1)[0]
        if not any(first_line.startswith(h) for h in pending["headers"]):
            return
        self._matched_refine_spec = {
            "steer": pending["steer"],
            "base": pending["base"],
            "anchor": pending["anchor"],
            "feedback": feedback,
        }
        action = feedback.actions[0] if len(feedback.actions) == 1 else None
        if self._is_policy_blocked():
            action = None
        refined = values_after_action(self.output._values, action)
        report = candidate_style_drift(pending["steer"], pending["base"], pending["anchor"], refined)
        self.last_refine_drift = report
        self._refine_drift_note = (
            format_refine_drift_notice(report, zh=False),
            format_refine_drift_notice(report, zh=True),
        )
        self._update_trial_report_text()
        self.refineDriftEvaluated.emit(self._refine_drift_note[1 if self._lang == "zh" else 0])

    def _update_trial_compat_pixmaps(self, before_px, trial_px) -> None:
        for label, pixels in zip(self.trial_images, (before_px, trial_px)):
            label.setPixmap(
                QPixmap.fromImage(_rgb_qimage(pixels)).scaled(
                    max(100, (self.trial.width() - 60) // 2),
                    max(80, self.trial.height() - 250),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def _set_trial_before_note(self, text: str) -> None:
        self.trial_before_note.setText(text)
        self.trial_before_note.setVisible(bool(text))

    def _cancel_trial_requests(self) -> None:
        self._subset_preview_pending_ids = None
        self._trial_before_ref_pending = None
        self.trialSubsetPreviewCancelled.emit()
        self.trialBeforeSourceCancelled.emit()

    def set_trial_previews_paused(self, paused: bool) -> None:
        if self._trial_previews_paused == paused:
            return
        self._trial_previews_paused = paused
        if paused:
            self._cancel_trial_requests()
        self._sync_reader()
        if not paused and self.trial_button.isEnabled():
            self._refresh_trial_preview_for_selection()

    def _on_trial_before_source_changed(self, index: int) -> None:
        source_id = str(self.trial_before_source.itemData(index) or "current")
        if source_id not in ("current", "camera_as_shot", "raw_baseline"):
            source_id = "current"
        if self._trial_before_ref_pending is not None:
            self.trialBeforeSourceCancelled.emit()
            self._trial_before_ref_pending = None
        self._trial_before_source_id = source_id
        self._trial_before_ref_error = ""
        self._refresh_trial_preview_for_selection()

    def set_trial_before_reference(self, feedback, source_id: str, pixels, info: dict[str, Any] | None = None) -> None:
        if feedback is not self.output._feedback or source_id != self._trial_before_source_id:
            return
        arr = _trial_rgb_copy(pixels)
        if arr is None or (info is not None and not isinstance(info, dict)):
            self.set_trial_before_reference_error(feedback, source_id, "Invalid preview")
            return
        self._trial_before_ref_cache[source_id] = (arr, dict(info or {}))
        if self._trial_before_ref_pending == source_id:
            self._trial_before_ref_pending = None
        self._trial_before_ref_error = ""
        self._refresh_trial_preview_for_selection()

    def set_trial_before_reference_error(self, feedback, source_id: str, message: str) -> None:
        if feedback is not self.output._feedback or source_id != self._trial_before_source_id:
            return
        if self._trial_before_ref_pending == source_id:
            self._trial_before_ref_pending = None
        self._trial_before_ref_error = str(message or "Unavailable")
        self._refresh_trial_preview_for_selection()

    def _resolve_trial_before_image(self, feedback, report) -> tuple[Any, str]:
        zh = self._lang == "zh"
        default_title = ("当前编辑" if zh else "Current edit") + f" · v{feedback.state_version}"
        default_px = report.current_preview if report.current_preview is not None else report.trial_preview
        source_id = getattr(self, "_trial_before_source_id", "current")
        if source_id == "current":
            self._set_trial_before_note("")
            return default_px, default_title
        cached = self._trial_before_ref_cache.get(source_id)
        if cached is None:
            if self._trial_before_ref_error:
                self._set_trial_before_note(
                    f"暂显示当前编辑。参考源加载失败，{self._trial_before_ref_error}" if zh else
                    f"Showing current edit. Reference unavailable: {self._trial_before_ref_error}"
                )
            elif self.trial.isVisible() and not self._trial_previews_paused:
                self._set_trial_before_note("正在加载对比基准…" if zh else "Loading reference…")
                if self._trial_before_ref_pending != source_id:
                    self._trial_before_ref_pending = source_id
                    self.trialBeforeSourceRequested.emit(source_id)
            return default_px, default_title
        ref_px, info = cached
        resolved = str(info.get("compare_source") or "")
        if source_id == "camera_as_shot":
            if resolved == "raw_baseline_fallback":
                self._set_trial_before_note(
                    "无相机内嵌预览，已回退到 RAW 初始显影" if zh else "No embedded camera preview; fell back to RAW baseline"
                )
                return ref_px, ("RAW 初始显影（回退）" if zh else "RAW baseline (fallback)")
            self._set_trial_before_note("")
            return ref_px, ("拍照原片（机内直出）" if zh else "Camera as-shot")
        self._set_trial_before_note("")
        return ref_px, ("RAW 初始显影" if zh else "RAW baseline")

    def _refresh_trial_preview_for_selection(self) -> None:
        feedback = self.output._feedback
        if feedback is None or self._trial_previews_paused or not self.trial_button.isEnabled():
            return
        _, active_report, active_idx = self.selected_trial_action()
        report = active_report if active_report is not None else feedback.agent_report
        if report is None or report.trial_preview is None:
            return
        self._update_trial_report_text()
        zh = self._lang == "zh"
        before_px, before_title = self._resolve_trial_before_image(feedback, report)
        selected = self.selected_action_item_ids()
        total = len(self._action_items)
        current_px = report.current_preview if report.current_preview is not None else before_px
        trial_prefix = (f"试调 {active_idx}" if zh else f"Trial {active_idx}") if active_idx is not None else ("试调" if zh else "Trial")

        if not self._action_items or len(selected) == total or self._is_policy_blocked():
            self._subset_preview_pending_ids = None
            self._subset_preview_error = ""
            self.trialSubsetPreviewCancelled.emit()
            trial_title = f"{trial_prefix} · 尚未应用" if zh else f"{trial_prefix} · Not applied"
            self.trial_titles[0].setText(before_title)
            self.trial_titles[1].setText(trial_title)
            self.trial_compare.set_images(before_px, report.trial_preview, before_title, trial_title)
            self._update_trial_compat_pixmaps(before_px, report.trial_preview)
            if self._action_items:
                self._set_trial_subset_status("full", total, total)
            else:
                self._set_trial_subset_status("")
            return

        if not selected:
            self._subset_preview_pending_ids = None
            self._subset_preview_error = ""
            self.trialSubsetPreviewCancelled.emit()
            trial_title = "无调整 · 0 项已选" if zh else "No edits · 0 selected"
            self.trial_titles[0].setText(before_title)
            self.trial_titles[1].setText(trial_title)
            self.trial_compare.set_images(before_px, current_px, before_title, trial_title)
            self._update_trial_compat_pixmaps(before_px, current_px)
            self._set_trial_subset_status("empty", 0, total)
            return

        cache_key = self._subset_cache_key(feedback, active_idx, selected)
        cached = self._subset_preview_cache.get(cache_key)
        if cached is not None:
            if self._subset_preview_pending_ids is not None:
                self.trialSubsetPreviewCancelled.emit()
            self._subset_preview_pending_ids = None
            self._subset_preview_error = ""
            trial_title = (
                f"{trial_prefix} 子集 · {len(selected)}/{total}"
                if zh
                else f"{trial_prefix} subset · {len(selected)}/{total}"
            )
            self.trial_titles[0].setText(before_title)
            self.trial_titles[1].setText(trial_title)
            self.trial_compare.set_images(before_px, cached.trial_preview, before_title, trial_title)
            self._update_trial_compat_pixmaps(before_px, cached.trial_preview)
            self._set_trial_subset_status("cached" if cached.can_apply else "held", len(selected), total)
            return

        trial_title = (
            f"子集渲染中 · {len(selected)}/{total}…"
            if zh
            else f"Rendering subset · {len(selected)}/{total}…"
        )
        if self._subset_preview_error:
            trial_title = "预览失败 · 当前编辑" if zh else "Preview failed · current edit"
        self.trial_titles[0].setText(before_title)
        self.trial_titles[1].setText(trial_title)
        self.trial_compare.set_images(before_px, current_px, before_title, trial_title)
        self._update_trial_compat_pixmaps(before_px, current_px)
        if self._subset_preview_error:
            self._set_trial_subset_status("error", detail=self._subset_preview_error)
            return
        self._set_trial_subset_status("rendering", len(selected), total)
        if self._subset_preview_pending_ids != selected:
            self._subset_preview_pending_ids = selected
            self.trialSubsetPreviewRequested.emit(selected)

    @staticmethod
    def _subset_cache_key(feedback, active_idx: int | None, selected_ids: tuple[str, ...]) -> tuple[Any, ...]:
        cands = getattr(feedback, "trial_candidates", ()) or ()
        if len(cands) > 1:
            return (id(feedback), active_idx, tuple(selected_ids))
        return (id(feedback), tuple(selected_ids))

    def set_trial_subset_preview(
        self,
        feedback,
        selected_ids: tuple[str, ...],
        report: AgentReport,
        *,
        trial_index: int | None = None,
    ) -> None:
        if feedback is not self.output._feedback or feedback is None or feedback.agent_report is None:
            return
        eff_idx = self._active_trial_index if trial_index is None else trial_index
        key = self._subset_cache_key(feedback, eff_idx, tuple(selected_ids))
        arr = _trial_rgb_copy(report.trial_preview) if isinstance(report, AgentReport) else None
        if arr is None:
            detail = (report.notices[0][self._lang == "zh"] if isinstance(report, AgentReport) and report.notices
                      else "Invalid preview")
            self.set_trial_subset_preview_error(selected_ids, detail, trial_index=eff_idx)
            return
        if key not in self._subset_preview_cache and len(self._subset_preview_cache) >= self._SUBSET_PREVIEW_CACHE_MAX:
            oldest = next(iter(self._subset_preview_cache))
            del self._subset_preview_cache[oldest]
        # Cache the verdict and its pixels together. The full report owns the shared baseline.
        self._subset_preview_cache[key] = replace(report, current_preview=None, trial_preview=arr)
        if (
            eff_idx == self._active_trial_index
            and tuple(selected_ids) == self.selected_action_item_ids()
        ):
            self._subset_preview_pending_ids = None
            self._subset_preview_error = ""
            if self.trial.isVisible():
                self._refresh_trial_preview_for_selection()
            self._sync_reader()

    def set_trial_subset_preview_error(
        self,
        selected_ids: tuple[str, ...],
        message: str,
        *,
        trial_index: int | None = None,
    ) -> None:
        eff_idx = self._active_trial_index if trial_index is None else trial_index
        if (
            eff_idx == self._active_trial_index
            and tuple(selected_ids) == self.selected_action_item_ids()
        ):
            self._subset_preview_pending_ids = None
            detail = str(message or "Unavailable")
            # A failed refresh must not discard a verified image for these exact items.
            key = self._subset_cache_key(self.output._feedback, eff_idx, tuple(selected_ids))
            if key not in self._subset_preview_cache:
                self._subset_preview_error = detail
                if self.trial.isVisible():
                    self._refresh_trial_preview_for_selection()
            self._set_trial_subset_status("error", detail=detail)
            self._sync_reader()

    def open_trial(self):
        if not self.trial_button.isEnabled():
            return
        feedback = self.output._feedback
        if feedback is None:
            return
        self._trial_feedback = feedback
        self._sync_action_state()
        if not self.trial.isVisible():
            self._trial_before_ref_error = ""
            self._subset_preview_error = ""
        _, active_report, _ = self.selected_trial_action()
        report = active_report if active_report is not None else feedback.agent_report
        if report is None or report.trial_preview is None:
            return
        zh = self._lang == "zh"
        self._rebuild_trial_candidate_bar()
        self._update_trial_chrome_texts()
        self._update_action_selector_texts()
        self._rebuild_trial_tab_chain(tuple(self._trial_checkboxes.values()))
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            max_w = max(360, available.width() - 32)
            max_h = max(300, available.height() - 48)
            if not self._trial_sized_once:
                width = min(1440, max_w)
                height = min(900, max_h)
                self.trial.resize(width, height)
                self._trial_sized_once = True
            else:
                self.trial.resize(min(self.trial.width(), max_w), min(self.trial.height(), max_h))
        elif not self._trial_sized_once:
            self.trial.resize(1024, 720)
            self._trial_sized_once = True
        self.trial.setWindowTitle("PhotoCoach · 试调对比" if zh else "PhotoCoach · Proposed edit")
        self.trial.setAccessibleName(self.trial.windowTitle())
        self.trial_notice.setText(
            ("试调尚未应用。可在上方切换多轮候选并按分类勾选实时预览，或拖拽分割线/缩放比较后再决定是否应用。" if zh else
             "This trial has not been applied. Switch candidates above or toggle items for live offline preview before deciding.")
        )
        show_checklist = bool(self._action_items) and not self._is_policy_blocked()
        self.trial_actions_panel.setVisible(show_checklist)
        if show_checklist and self._trial_splitter_sized_for is not feedback:
            self._trial_splitter_sized_for = feedback
            w_total = max(420, self.trial.width() - 24)
            side_w = min(340, max(220, w_total // 3))
            self.trial_splitter.setSizes([max(220, w_total - side_w), side_w])
        crops = getattr(feedback, "inspected_crops", ())
        if crops:
            crop_title, crop_pixels = crops[-1]
            self.trial_crop_image.setPixmap(QPixmap.fromImage(_rgb_qimage(crop_pixels)).scaled(
                56, 56, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            prefix = "智能体核验的 100% 原生局部图" if zh else "100% native crop inspected by agent"
            self.trial_crop_label.setText(f"{prefix}: {crop_title}")
            self.trial_crop_box.show()
        else:
            self.trial_crop_box.hide()
        self._update_trial_report_text()
        self._sync_trial_apply_button()
        self.trial.show()
        self.trial.raise_()
        self._refresh_trial_preview_for_selection()

    def set_diagnostics_provider(self, provider) -> None:
        self._diagnostics_provider = provider
        if self._diagnostics_mode:
            self.refresh_diagnostics()

    @property
    def diagnostics_visible(self) -> bool:
        return bool(self._diagnostics_mode)

    def _fit_reader_to_screen(self) -> None:
        # Fit inside the actual available screen, retaining the chosen size
        # between openings. No forced resize when a new response arrives.
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None:
            self.reader.resize(
                min(self.reader.width(), max(320, available.width() - 32)),
                min(self.reader.height(), max(240, available.height() - 64)),
            )

    def _render_diagnostics_view(self) -> None:
        zh = getattr(self, "_lang", "en") == "zh"
        self.reader_diagnostics_view.setHtml(format_run_diagnostics_html(self._diagnostics_records, zh=zh))
        self.reader_diagnostics_view.verticalScrollBar().setValue(0)

    def refresh_diagnostics(self) -> list[dict]:
        raw_items = ()
        if callable(self._diagnostics_provider):
            try:
                raw_items = self._diagnostics_provider() or ()
            except Exception:
                raw_items = ()
        cleaned: list[dict] = []
        for item in raw_items:
            if isinstance(item, dict):
                try:
                    cleaned.append(summarize_trace_diagnostics(item))
                except (ValueError, TypeError, OverflowError, RecursionError):
                    continue
        self._diagnostics_records = cleaned
        self._render_diagnostics_view()
        self._diag_copied_timer.stop()
        self._reset_diagnostics_copy_label()
        return list(self._diagnostics_records)

    def _set_reader_diagnostics_mode(self, enabled: bool) -> None:
        self._diagnostics_mode = bool(enabled)
        self.reader_diagnostics_button.blockSignals(True)
        self.reader_diagnostics_button.setChecked(self._diagnostics_mode)
        self.reader_diagnostics_button.blockSignals(False)
        self.reader_output.setVisible(not self._diagnostics_mode)
        self.reader_diagnostics_panel.setVisible(self._diagnostics_mode)
        if self._diagnostics_mode:
            self.refresh_diagnostics()

    def _jump_reader_section(self, anchor: str) -> None:
        if self._diagnostics_mode:
            self._set_reader_diagnostics_mode(False)
        self.reader_output.scrollToAnchor(anchor)

    def open_reader(self):
        if self.output._feedback is None:
            return
        self._set_reader_diagnostics_mode(False)
        self._sync_reader(force=True)
        self._fit_reader_to_screen()
        self.reader.show()
        self.reader.raise_()

    def open_diagnostics(self):
        self._sync_reader(force=True)
        self._set_reader_diagnostics_mode(True)
        self._fit_reader_to_screen()
        self.reader.show()
        self.reader.raise_()

    def open_changes(self):
        self.open_reader()
        self.reader_output.scrollToAnchor("targets")

    def copy_diagnostics(self):
        zh = getattr(self, "_lang", "en") == "zh"
        text = format_run_diagnostics_text(self._diagnostics_records, zh=zh)
        QApplication.clipboard().setText(text)
        self.reader_diagnostics_copy.setText("已复制" if zh else "Copied")
        self._diag_copied_timer.start(1500)

    def _reset_diagnostics_copy_label(self):
        zh = getattr(self, "_lang", "en") == "zh"
        if hasattr(self, "reader_diagnostics_copy"):
            self.reader_diagnostics_copy.setText("复制诊断" if zh else "Copy diagnostics")

    def copy_response(self):
        if self.output._feedback is not None:
            QApplication.clipboard().setText(self.output.response_text())
            copied = "已复制" if self._lang == "zh" else "Copied"
            for button in (self.copy_button, self.reader_copy):
                button.setText(copied)
            self._copied_timer.start(1500)

    def _reset_copy_label(self):
        zh = getattr(self, "_lang", "en") == "zh"
        for button in (self.copy_button, self.reader_copy):
            button.setText("复制回复" if zh else "Copy response")

    def set_language(self, lang: str) -> None:
        self._lang = lang
        zh = lang == "zh"
        self.output.setAccessibleName("AI 教练回复" if zh else "Photo coach response")
        self.changes_label.setAccessibleName("建议调整目标" if zh else "Suggested edit targets")
        self._update_reader_chrome_texts()
        self.more_button.setText("回复选项" if zh else "Reply options")
        self.more_button.setAccessibleName("教练回复选项" if zh else "Coach reply options")
        self.changes_action.setText("查看修改清单" if zh else "View changes")
        self.reader_button.setText("阅读窗口" if zh else "Open reader")
        self.copy_button.setText("复制回复" if zh else "Copy response")
        self.diagnostics_action.setText("运行诊断…" if zh else "Run diagnostics…")
        self.trial_button.setText("预览试调" if zh else "Preview trial")
        self.trial_button.setAccessibleName("预览试调对比" if zh else "Preview trial comparison")
        self.apply_button.setAccessibleName("应用教练建议" if zh else "Apply coach suggestion")
        self._rebuild_trial_candidate_bar()
        self._rebuild_action_checklists()
        self._update_trial_chrome_texts()
        self._update_trial_report_text()
        self._sync_trial_apply_button()
        self.output.set_language(lang)
        self.reader_output.set_language(lang)
        self._sync_reader(force=True)
        if self._diagnostics_mode:
            self._render_diagnostics_view()
        if self.trial.isVisible():
            self.open_trial()

    def _locate_from_reader(self, control):
        self.reader.hide()
        self.locateRequested.emit(control)

    def _apply_from_reader(self, index: int = 0):
        self.reader.hide()
        self._emit_apply(index)

    def _budget_from_reader(self):
        self.reader.hide()
        self.budgetSettingsRequested.emit()


def usage_summary(budget: SessionBudget, mock_calls: int, cloud: bool, *, zh: bool | None = None) -> str:
    use_zh = (get_language() == "zh") if zh is None else bool(zh)
    if not cloud and not budget.attempts:
        return (
            f"本地演示 · {mock_calls} 次分析 · 无云端请求"
            if use_zh
            else f"Local demo · {mock_calls} analyses · No cloud requests"
        )
    cost = budget.known_cost_usd
    if use_zh:
        amount = "费用未知" if cost is None else f"估算 ${cost:.4f}"
        active = " · 发送中" if budget.in_flight else ""
        if budget.call_limit is None:
            return f"当前会话已请求 {budget.attempts} 次（本机不限次）· {amount}{active}"
        return f"当前会话已请求 {budget.attempts}/{budget.call_limit} 次 · {amount}{active}"
    amount = "Cost unknown" if cost is None else f"Est. ${cost:.4f}"
    active = " · Sending" if budget.in_flight else ""
    if budget.call_limit is None:
        return f"{budget.attempts} local attempts this session (unlimited) · {amount}{active}"
    return f"{budget.attempts}/{budget.call_limit} API attempts this session · {amount}{active}"
