"""Sampled final-SDR histogram; not a sensor histogram or recovery estimate."""
from concurrent.futures import CancelledError
import math
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QPainter, QColor, QPolygonF, QFontMetrics
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QToolButton, QSizePolicy, QStyleOption

from .adjustments import render_edit
from .imaging import quantize_srgb
from .composition import Composition, output_size, sample_composition
from .render_timing import timed
from .gradients import RenderGeometry
from .scratch import Scratch


NEAR_WHITE_THRESHOLD = 250
NEAR_BLACK_THRESHOLD = 5

_CHANNEL_INDICATOR_HEX: dict[tuple[bool, bool, bool], str] = {
    (False, False, False): "#48545a",
    (True, False, False): "#ff5f5a",
    (False, True, False): "#52d67a",
    (False, False, True): "#5ea6ff",
    (True, True, False): "#f5cf54",
    (True, False, True): "#ea6de6",
    (False, True, True): "#56dce4",
    (True, True, True): "#f0f0f0",
}


def _fmt_channel_pct(value: float) -> str:
    val = float(value)
    if val <= 0.0:
        return "0.0%"
    if val < 0.05:
        return "<0.1%"
    return f"{val:.1f}%"


def _num_or_zero(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if math.isfinite(f):
            return f
    return 0.0


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def channel_clipping_stats(data: dict | None) -> dict | None:
    """Return normalized per-channel clipping stats, deriving cleanly from legacy dicts."""
    if not isinstance(data, dict):
        return None
    ch_keys = ("r", "g", "b")
    has_modern = all(
        isinstance(data.get(field), dict)
        and all(k in data[field] and _is_finite_num(data[field][k]) for k in ch_keys)
        for field in (
            "channel_white_percent",
            "channel_black_percent",
            "channel_near_white_percent",
            "channel_near_black_percent",
        )
    )
    if has_modern:
        cw = {k: float(data["channel_white_percent"][k]) for k in ch_keys}
        cb = {k: float(data["channel_black_percent"][k]) for k in ch_keys}
        cnw = {k: float(data["channel_near_white_percent"][k]) for k in ch_keys}
        cnb = {k: float(data["channel_near_black_percent"][k]) for k in ch_keys}
    else:
        rgb = data.get("rgb")
        samples = data.get("samples")
        if (
            isinstance(rgb, (list, tuple))
            and len(rgb) == 3
            and _is_finite_num(samples)
            and float(samples) > 0.0
            and all(isinstance(ch, (list, tuple)) and len(ch) >= 256 for ch in rgb)
        ):
            total = float(samples)
            cw = {k: _num_or_zero(rgb[i][255]) * 100.0 / total for i, k in enumerate(ch_keys)}
            cb = {k: _num_or_zero(rgb[i][0]) * 100.0 / total for i, k in enumerate(ch_keys)}
            cnw = {
                k: sum(_num_or_zero(v) for v in rgb[i][NEAR_WHITE_THRESHOLD:256]) * 100.0 / total
                for i, k in enumerate(ch_keys)
            }
            cnb = {
                k: sum(_num_or_zero(v) for v in rgb[i][: NEAR_BLACK_THRESHOLD + 1]) * 100.0 / total
                for i, k in enumerate(ch_keys)
            }
        else:
            zeros = {"r": 0.0, "g": 0.0, "b": 0.0}
            cw, cb, cnw, cnb = dict(zeros), dict(zeros), dict(zeros), dict(zeros)
    all_white = data.get("all_white_percent")
    return {
        "channel_white_percent": cw,
        "channel_black_percent": cb,
        "channel_near_white_percent": cnw,
        "channel_near_black_percent": cnb,
        "all_white_percent": float(all_white) if _is_finite_num(all_white) else None,
        "white_percent": _num_or_zero(data.get("white_percent")),
        "black_percent": _num_or_zero(data.get("black_percent")),
    }


def highlight_indicator_color(data: dict | None) -> str:
    """Return channel-coded hex color for the top-right histogram highlight indicator."""
    stats = channel_clipping_stats(data)
    if stats is None:
        return "#48545a"
    cw = stats["channel_white_percent"]
    return _CHANNEL_INDICATOR_HEX[(cw["r"] > 0.0, cw["g"] > 0.0, cw["b"] > 0.0)]


def shadow_indicator_color(data: dict | None) -> tuple[str, bool]:
    """Return (hex_color, solid_fill) for the top-left histogram shadow indicator."""
    stats = channel_clipping_stats(data)
    if stats is None:
        return ("#48545a", True)
    if stats["black_percent"] > 0.0:
        return ("#5ea6ff", True)
    cb = stats["channel_black_percent"]
    key = (cb["r"] > 0.0, cb["g"] > 0.0, cb["b"] > 0.0)
    if any(key):
        return (_CHANNEL_INDICATOR_HEX[key], False)
    return ("#48545a", True)


def histogram_from_pixels(
    pixels: np.ndarray,
    *,
    max_edge: int | None = None,
    stride: int | None = None,
    timer=None,
) -> dict:
    """Compute final 8-bit SDR RGB histogram directly from an existing uint8 RGB frame."""
    if not isinstance(pixels, np.ndarray) or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Histogram input must be an H x W x 3 uint8 RGB array.")
    if pixels.shape[0] < 1 or pixels.shape[1] < 1 or pixels.dtype != np.uint8:
        raise ValueError("Histogram input must be a non-empty uint8 RGB image.")
    if max_edge is not None:
        if isinstance(max_edge, bool) or not isinstance(max_edge, int) or max_edge < 1:
            raise ValueError("Histogram max_edge must be a positive integer.")
        step = max(1, math.ceil(max(pixels.shape[0], pixels.shape[1]) / max_edge))
        sampled = pixels[::step, ::step]
        effective_stride = step if stride is None else stride
    else:
        sampled = pixels
        effective_stride = 1 if stride is None else stride
    if isinstance(effective_stride, bool) or not isinstance(effective_stride, int) or effective_stride < 1:
        raise ValueError("Histogram stride must be a positive integer.")
    with timed(timer, "histogram"):
        r, g, b = sampled[..., 0], sampled[..., 1], sampled[..., 2]
        count = sampled.shape[0] * sampled.shape[1]
        black = int(np.count_nonzero((r | g | b) == 0))
        white = int(np.count_nonzero(np.maximum(np.maximum(r, g), b) == 255))
        all_white = int(np.count_nonzero((r & g & b) == 255))
        rgb = [np.bincount(ch.ravel(), minlength=256).tolist() for ch in (r, g, b)]
        ch_names = ("r", "g", "b")
        return {
            "rgb": rgb,
            "samples": count,
            "stride": effective_stride,
            "black_percent": float(black * 100 / count),
            "white_percent": float(white * 100 / count),
            "all_white_percent": float(all_white * 100 / count),
            "channel_white_percent": {
                name: float(bins[255] * 100 / count) for name, bins in zip(ch_names, rgb)
            },
            "channel_black_percent": {
                name: float(bins[0] * 100 / count) for name, bins in zip(ch_names, rgb)
            },
            "channel_near_white_percent": {
                name: float(sum(bins[NEAR_WHITE_THRESHOLD:]) * 100 / count)
                for name, bins in zip(ch_names, rgb)
            },
            "channel_near_black_percent": {
                name: float(sum(bins[: NEAR_BLACK_THRESHOLD + 1]) * 100 / count)
                for name, bins in zip(ch_names, rgb)
            },
        }


def sampled_histogram(linear, values, *, timer=None, source_size=None, cancel=None):
    """Worker-only whole-image grid sampling, <=512 pixels on the longest edge.

    Sample before the pointwise edit pipeline, without interpolation. Percentages
    refer to final 8-bit display levels, not exact exported or sensor clipping.
    """
    with timed(timer, "histogram"):
        return _sampled_histogram(linear, values, source_size=source_size, cancel=cancel)


def _sampled_histogram(linear, values, *, source_size=None, cancel=None):
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    source_size = source_size or (linear.shape[1], linear.shape[0])
    size = output_size((linear.shape[1], linear.shape[0]), values.composition)
    step = max(1, math.ceil(max(size) / 512))
    target_size = (math.ceil(size[0] / step), math.ceil(size[1] / step))
    scratch = Scratch()
    needs_spatial = (
        any(g.active for g in values.local_gradients)
        or any(s.active for s in values.spots)
        or values.lens_corrections.active
    )
    if needs_spatial:
        sampled = sample_composition(
            linear,
            values.composition,
            source_size=source_size,
            target_size=target_size,
            distortion=values.lens_corrections.distortion,
            scratch=scratch,
        )
    elif values.composition == Composition():
        sampled = linear[::step, ::step]
    else:
        sampled = sample_composition(
            linear,
            values.composition,
            target_size=target_size,
            scratch=scratch,
        )
    rendered = render_edit(
        sampled,
        values,
        cancel=cancel,
        scratch=scratch,
        geometry=RenderGeometry.full(
            source_size,
            values.composition,
            (sampled.shape[1], sampled.shape[0]),
            values.lens_corrections.distortion,
        ),
        source_linear=linear,
    )
    pixels = quantize_srgb(rendered, scratch=scratch)
    return histogram_from_pixels(pixels, stride=step)


class HistogramPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("histogramPlot")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAccessibleName("RGB histogram plot")
        self.data = None
        self.setMinimumHeight(84)
        self.setMaximumHeight(100)

    def focusInEvent(self, event):
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.update()
        super().focusOutEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1d1d1d"))
        w, h = self.width(), self.height()
        painter.setPen(QColor("#2c2c2c"))
        for quarter in (1, 2, 3):
            gx = round(3 + (w - 6) * quarter / 4)
            painter.drawLine(gx, 1, gx, h - 2)
        if self.data is not None:
            counts = np.log1p(np.asarray(self.data["rgb"]))
            scale = max(1.0, float(counts.max()))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            base_y = h - 3
            for channel, color in zip(counts, ("#ee8b81", "#8dcfa0", "#86b9ef")):
                pts = [QPointF(3 + i*(w-6)/255, base_y - v/scale*(h-6)) for i, v in enumerate(channel)]
                fill = QColor(color)
                fill.setAlpha(34)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill)
                painter.drawPolygon(QPolygonF([QPointF(3, base_y), *pts, QPointF(w - 3, base_y)]))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QColor(color))
                painter.drawPolyline(QPolygonF(pts))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            shadow_hex, shadow_solid = shadow_indicator_color(self.data)
            if shadow_solid:
                painter.fillRect(4, 4, 7, 7, QColor(shadow_hex))
            else:
                painter.fillRect(4, 4, 7, 7, QColor("#232629"))
                painter.setPen(QColor(shadow_hex))
                painter.drawRect(4, 4, 6, 6)
            high_hex = highlight_indicator_color(self.data)
            painter.fillRect(w - 11, 4, 7, 7, QColor(high_hex))
            if high_hex == "#f0f0f0":
                painter.setPen(QColor("#808080"))
                painter.drawRect(w - 11, 4, 6, 6)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor("#79afff" if self.hasFocus() else "#3b3b3b"))
        painter.drawRect(0, 0, max(0, w - 1), max(0, h - 1))


class _ElidedTitleLabel(QLabel):
    """Single-line label that visually elides right overflow while preserving .text()."""

    def paintEvent(self, event):
        painter = QPainter(self)
        opt = QStyleOption()
        opt.initFrom(self)
        elided = self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, max(0, self.width())
        )
        self.style().drawItemText(
            painter,
            self.rect(),
            int(self.alignment() | Qt.AlignmentFlag.AlignVCenter),
            opt.palette,
            self.isEnabled(),
            elided,
            self.foregroundRole(),
        )


class HistogramView(QWidget):
    channelClippingToggled = Signal(bool)
    EMPTY_LIMITS = (
        "Black — · Highlight —\n"
        "RGB 255  R —  G —  B —\n"
        "Whole photo · sampled SDR"
    )
    _TITLE_ZH = {
        "No photo": "未打开照片",
        "Opening photo…": "正在打开照片…",
        "Opening project…": "正在打开工程…",
        "Unavailable": "不可用",
        "Updating…": "更新中…",
        "Baseline": "原片基准",
        "Edited": "编辑效果",
    }
    _TOOLTIP_EN = (
        "Whole-photo RGB histogram with a logarithmic count axis. Sampled final 8-bit SDR output, "
        "independent of zoom. Black floor: all channels at 0. Highlight ceiling: at least one channel at 255. "
        "Top-right indicator shows which R/G/B highlight channels hit 255; top-left shows all-0 black floor or "
        "single-channel 0 border. These may be intentional; they do not prove RAW clipping or recoverability. "
        "Small regions may be missed by sampling."
    )
    _TOOLTIP_ZH = (
        "全图对数纵轴 RGB 直方图（基于最终 8-bit SDR 采样，与画布缩放比例无关）。"
        "暗部截断：三通道均为 0；高光截断：至少一个通道达到 255。"
        "右上角指示灯显示触发 255 截断的 R/G/B 通道组合；左上角实心蓝表示全通道 0，空心色框表示单/双通道触及 0。"
        "截断可能出于刻意影调处理，不代表 RAW 原片必然溢出或不可恢复；小面积细节可能未被采样覆盖。"
    )
    _RGB_BTN_TOOLTIP_EN = (
        "Toggle per-channel SDR clipping tint directly from cached display buffers (no re-render): "
        "R=Red, G=Green, B=Blue, R+G=Yellow, R+B=Magenta, G+B=Cyan, all 255=Slate, all 0=Blue. "
        "Overlays are never exported or sent to AI, and do not prove RAW clipping."
    )
    _RGB_BTN_TOOLTIP_ZH = (
        "直接基于已缓存的 SDR 预览切换分通道溢出着色（不触发后台重算）："
        "R=红、G=绿、B=蓝、R+G=黄、R+B=品红、G+B=青、全255=深灰、全0=蓝。"
        "叠加层不会导出或发送给 AI，亦不代表 RAW 原片硬件溢出。"
    )

    def __init__(self, compact=False):
        super().__init__()
        self.compact = compact
        self._lang = "en"
        self._state_kind = "clear"
        self._state_message = "No photo"
        self._state_data = None
        self._state_baseline = False
        self._state_snapshot_name: str | None = None
        self._updating = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.title = _ElidedTitleLabel("Histogram · No photo")
        self.title.setStyleSheet("color:#c8c8c8;font-size:12px;font-weight:600;")
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.title.setFixedHeight(22)
        self.channel_clip_button = QToolButton()
        self.channel_clip_button.setObjectName("channelClipButton")
        self.channel_clip_button.setProperty("compact", True)
        self.channel_clip_button.setCheckable(True)
        self.channel_clip_button.setFixedHeight(22)
        self.channel_clip_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.channel_clip_button.toggled.connect(self.channelClippingToggled.emit)
        header.addWidget(self.title, 1)
        header.addWidget(self.channel_clip_button)
        self.plot = HistogramPlot()
        if compact:
            self.plot.setMinimumHeight(64)
            self.plot.setMaximumHeight(64)
        # Always reserve the exact same vertical height across EN/ZH and updates
        # so toggling language or dragging sliders never shifts controls underneath.
        self.limits = QLabel(self._limits_text())
        self.limits.setProperty("secondary", True)
        self.limits.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.limits.ensurePolished()
        fm = QFontMetrics(self.limits.font())
        en_h = fm.boundingRect(0, 0, 2000, 2000, 0, self._limits_text_for("en", None)).height()
        zh_h = fm.boundingRect(0, 0, 2000, 2000, 0, self._limits_text_for("zh", None)).height()
        self.limits.setFixedHeight(max(en_h, zh_h))
        layout.addLayout(header)
        layout.addWidget(self.plot)
        layout.addWidget(self.limits)
        self._apply_chrome_language()
        self._sync_accessible_description()

    def _apply_chrome_language(self) -> None:
        zh = self._lang == "zh"
        self.setAccessibleName("RGB 直方图" if zh else "RGB histogram")
        self.title.setAccessibleName("直方图状态" if zh else "Histogram status")
        self.plot.setAccessibleName("RGB 直方图波形" if zh else "RGB histogram plot")
        self.limits.setAccessibleName("SDR 暗部、高光及分通道截断读数" if zh else "SDR shadow, highlight, and per-channel clipping readout")
        self.channel_clip_button.setText("分通道" if zh else "RGB tint")
        self.channel_clip_button.setAccessibleName("切换分通道 SDR 溢出着色" if zh else "Toggle per-channel SDR clipping overlay")
        self.channel_clip_button.setToolTip(self._RGB_BTN_TOOLTIP_ZH if zh else self._RGB_BTN_TOOLTIP_EN)

    def _sync_accessible_description(self) -> None:
        summary = " · ".join(self.limits.text().splitlines())
        desc = f"{self.title.text()} · {summary}"
        self.setAccessibleDescription(desc)
        self.plot.setAccessibleDescription(desc)

    def set_channel_clipping_checked(self, checked: bool) -> None:
        target = bool(checked)
        if self.channel_clip_button.isChecked() == target:
            return
        self.channel_clip_button.blockSignals(True)
        self.channel_clip_button.setChecked(target)
        self.channel_clip_button.blockSignals(False)

    def _tooltip_text(self, data=None) -> str:
        zh = self._lang == "zh"
        base = self._TOOLTIP_ZH if zh else self._TOOLTIP_EN
        stats = channel_clipping_stats(data)
        if stats is None:
            return base
        cw = stats["channel_white_percent"]
        cb = stats["channel_black_percent"]
        cnw = stats["channel_near_white_percent"]
        cnb = stats["channel_near_black_percent"]
        all_w = stats["all_white_percent"]
        if zh:
            all_line = (
                f"三通道同为 255（纯白截断）：{all_w:.2f}%"
                if all_w is not None
                else "三通道同为 255：—"
            )
            lines = (
                f"通道 255 溢出：R {cw['r']:.2f}% · G {cw['g']:.2f}% · B {cw['b']:.2f}%",
                f"接近高光 (>=250)：R {cnw['r']:.2f}% · G {cnw['g']:.2f}% · B {cnw['b']:.2f}%",
                f"通道 0 暗部：R {cb['r']:.2f}% · G {cb['g']:.2f}% · B {cb['b']:.2f}%",
                f"接近暗部 (<=5)：R {cnb['r']:.2f}% · G {cnb['g']:.2f}% · B {cnb['b']:.2f}%",
                all_line,
                base,
            )
        else:
            all_line = (
                f"All channels at 255 (neutral ceiling): {all_w:.2f}%"
                if all_w is not None
                else "All channels at 255: —"
            )
            lines = (
                f"Channels at 255: R {cw['r']:.2f}% · G {cw['g']:.2f}% · B {cw['b']:.2f}%",
                f"Near ceiling (>=250): R {cnw['r']:.2f}% · G {cnw['g']:.2f}% · B {cnw['b']:.2f}%",
                f"Channels at 0: R {cb['r']:.2f}% · G {cb['g']:.2f}% · B {cb['b']:.2f}%",
                f"Near floor (<=5): R {cnb['r']:.2f}% · G {cnb['g']:.2f}% · B {cnb['b']:.2f}%",
                all_line,
                base,
            )
        return "\n".join(lines)

    def _render_texts(self) -> None:
        zh = self._lang == "zh"
        prefix = "直方图 · " if zh else "Histogram · "
        if self._updating:
            if self.plot.data is not None:
                self.title.setText("直方图 · 更新中…（上一帧）" if zh else "Histogram · Updating… (previous)")
            else:
                self.title.setText("直方图 · 更新中…" if zh else "Histogram · Updating…")
            self.limits.setText(self._limits_text(self._state_data))
            tip = self._tooltip_text(self._state_data)
            for target in (self, self.plot, self.limits):
                target.setToolTip(tip)
            self._sync_accessible_description()
            return
        if self._state_kind == "clear":
            msg = self._TITLE_ZH.get(self._state_message, self._state_message) if zh else self._state_message
            self.title.setText(prefix + msg)
            self.limits.setText(self._limits_text())
            tip = self._tooltip_text(None)
            for target in (self, self.plot, self.limits):
                target.setToolTip(tip)
            self._sync_accessible_description()
            return
        if self._state_baseline:
            label = "原片基准" if zh else "Baseline"
        elif self._state_snapshot_name:
            short = self._state_snapshot_name if len(self._state_snapshot_name) <= 22 else self._state_snapshot_name[:21] + "…"
            label = f"A/B ({short})"
        else:
            label = "编辑效果" if zh else "Edited"
        self.title.setText(prefix + label)
        self.limits.setText(self._limits_text(self._state_data))
        tip = self._tooltip_text(self._state_data)
        for target in (self, self.plot, self.limits):
            target.setToolTip(tip)
        self._sync_accessible_description()

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        self._apply_chrome_language()
        self._render_texts()

    def clear(self, message="Updating…"):
        self._state_kind = "clear"
        self._state_message = message
        self._state_data = None
        self._state_baseline = False
        self._state_snapshot_name = None
        self._updating = False
        self.plot.data = None
        self.plot.update()
        self._render_texts()

    def mark_updating(self):
        # Preserve the previous plot until an accepted render arrives; only
        # photo switches and failures clear it. The old statistics are labeled.
        self._updating = True
        self._render_texts()

    def display(self, data, *, baseline=False, snapshot_name: str | None = None):
        if data is None:
            self.clear("Unavailable")
            return
        self._state_kind = "display"
        self._state_data = data
        self._state_baseline = bool(baseline)
        self._state_snapshot_name = snapshot_name
        self._updating = False
        self.plot.data = data
        self.plot.update()
        self._render_texts()

    def _limits_text_for(self, lang: str, data=None) -> str:
        zh = lang == "zh"
        stats = channel_clipping_stats(data)
        if stats is not None:
            black = f"{stats['black_percent']:.2f}%"
            white = f"{stats['white_percent']:.2f}%"
            cw = stats["channel_white_percent"]
            r_s = _fmt_channel_pct(cw["r"])
            g_s = _fmt_channel_pct(cw["g"])
            b_s = _fmt_channel_pct(cw["b"])
        else:
            black = "—"
            white = "—"
            r_s = g_s = b_s = "—"
        if zh:
            if self.compact:
                return f"暗部 {black} · 高光 {white}\n通道255  R {r_s}  G {g_s}  B {b_s}\n全图 · 采样 SDR"
            return f"暗部截断 {black}\n高光截断 {white}\n通道255  R {r_s}  G {g_s}  B {b_s}\n全图 · 采样 SDR"
        if self.compact:
            return f"Black {black} · Highlight {white}\nRGB 255  R {r_s}  G {g_s}  B {b_s}\nWhole photo · sampled SDR"
        return f"Black floor {black}\nHighlight ceiling {white}\nRGB 255  R {r_s}  G {g_s}  B {b_s}\nWhole photo · sampled SDR"

    def _limits_text(self, data=None):
        return self._limits_text_for(self._lang, data)
