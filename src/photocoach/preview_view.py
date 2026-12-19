"""A source-coordinate photo canvas. All raster processing stays in workers."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
from PySide6.QtCore import Qt, Signal, QRectF, QPointF, QEvent
from PySide6.QtGui import QImage, QColorSpace, QPainter, QColor, QPen, QFontMetrics
from PySide6.QtWidgets import (
    QWidget, QApplication, QGridLayout, QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox,
    QVBoxLayout, QHBoxLayout, QFrame, QLabel, QPushButton,
)

from .coach import MIN_COACH_ROI_SPAN, validate_coach_roi
from .gradients import clipping_overlay_rgba
from .preview import DISPLAY_CACHE_BYTES, DetailRequest, visible_region
from .composition import Composition, output_size


MAX_DETAIL_LAYERS = 6
MAX_DETAIL_LAYER_BYTES = 48 * 1024 * 1024
MAX_COMPARE_LAYERS = 4
MAX_COMPARE_LAYER_BYTES = 24 * 1024 * 1024
MAX_COMBINED_DISPLAY_BYTES = DISPLAY_CACHE_BYTES
MAX_CHANNEL_CLIP_CACHE = 4
MAX_CHANNEL_CLIP_IMAGE_BYTES = 36 * 1024 * 1024
CHANNEL_CLIPPING_MODES = ("off", "rgb")
SPLIT_MIN_RATIO = 0.05
SPLIT_MAX_RATIO = 0.95
SPLIT_HANDLE_RADIUS = 11.0
SPLIT_HIT_HALF_WIDTH = 14.0
ZOOM_PRESETS: tuple[tuple[str, float | None], ...] = (
    ("fit", None),
    ("50", 0.5),
    ("100", 1.0),
    ("200", 2.0),
)


@dataclass(frozen=True)
class LoupeSample:
    """Immutable pixel RGB/luminance sample read strictly from displayed QImages."""

    r: int
    g: int
    b: int
    luma_pct: float
    x: int
    y: int
    side: str = "primary"


def _rects_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@dataclass(frozen=True)
class _DetailLayer:
    rect: tuple[int, int, int, int]
    image: QImage
    temporary: bool
    step: int
    epoch: int
    is_backdrop: bool = False
    seq: int = 0
    generation: int | None = None


def display_image(pixels) -> QImage:
    pixels = np.ascontiguousarray(pixels)
    height, width, _ = pixels.shape
    image = QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888).copy()
    image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    return image


class PhotoToolbar(QWidget):
    """Keep navigation/comparison visible; move quality to a second row if narrow."""
    def __init__(self, navigation, comparison, status):
        super().__init__()
        self.setObjectName("photoToolbar")
        self.parts = (navigation, comparison, status)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(5)
        self.two_rows = None
        self._arrange()

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        nav, compare, status = (part.minimumSizeHint().width() for part in self.parts)
        # Always allow the splitter to reach a width where wrapping is useful.
        # Otherwise the active one-row grid's minimum blocks further shrinkage.
        hint.setWidth(max(status, nav + compare + self.grid.horizontalSpacing()))
        return hint

    def _arrange(self):
        required = (
            sum(part.minimumSizeHint().width() for part in self.parts)
            + 2 * self.grid.horizontalSpacing()
        )
        narrow = self.width() < max(740,required)
        if narrow == self.two_rows:
            return
        self.two_rows = narrow
        for part in self.parts:
            self.grid.removeWidget(part)
        self.grid.addWidget(self.parts[0], 0, 0, Qt.AlignmentFlag.AlignLeft)
        self.grid.addWidget(self.parts[1], 0, 1, Qt.AlignmentFlag.AlignLeft)
        self.grid.setColumnStretch(2, 1)
        if narrow:
            self.grid.addWidget(self.parts[2], 1, 0, 1, 3, Qt.AlignmentFlag.AlignLeft)
        else:
            self.grid.addWidget(self.parts[2], 0, 2, Qt.AlignmentFlag.AlignRight)

    def refresh_layout(self):
        self.two_rows = None
        self._arrange()
        self.updateGeometry()

    def event(self, event):
        handled = super().event(event)
        # The retry control can appear without a toolbar resize.
        if event.type() == QEvent.Type.LayoutRequest:
            self._arrange()
        return handled

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange()


DEFAULT_EMPTY_MESSAGE = "Open a Sony .ARW or Nikon .NEF to begin"


class ImageView(QWidget):
    viewChanged = Signal()
    statusChanged = Signal()
    neutralPicked = Signal(object)
    pickerCancelled = Signal()
    splitRatioChanged = Signal(float)
    holdBeforeChanged = Signal(bool)
    hoverSampleChanged = Signal(object)
    coachRoiChanged = Signal(object)
    coachRoiModeChanged = Signal(bool)
    openRawRequested = Signal()
    openProjectRequested = Signal()
    fileDropped = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 260)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.full_size = (0, 0)
        self.source_size = (0, 0)
        self.composition = Composition()
        self.distortion = 0.
        self.center = (0.0, 0.0)
        self.zoom = 1.0
        self.fit_mode = True
        self.view_generation = 0
        self.quality = "Quick preview"
        self.quick_current = False
        self._quick = QImage()
        self._detail = QImage()
        self._detail_temporary = False
        self._detail_rect = (0, 0, 0, 0)
        self._detail_layers: list[_DetailLayer] = []
        self._edit_epoch = 0
        self._layer_epoch = 0
        self._layer_seq = 0
        self._detail_layers_stale = False
        self._compare_mode = "single"
        self._split_ratio = 0.5
        self._hold_before = False
        self._hold_before_key = False
        self._dragging_split = False
        self._hover_split = False
        self._before_label = "Baseline"
        self._after_label = "Edited"
        self._compare_loading_label = "Loading Baseline…"
        self._compare_quick = QImage()
        self._compare_detail_layers: list[_DetailLayer] = []
        self._compare_epoch = 0
        self._compare_layer_epoch = 0
        self._compare_layers_stale = False
        self._compare_detail_generation: int | None = None
        self._message = DEFAULT_EMPTY_MESSAGE
        self._space = False
        self._drag = None
        self.picking_neutral = False
        self.selecting_coach_roi = False
        self._coach_roi: tuple[float, float, float, float] | None = None
        self._roi_drag_origin: tuple[float, float] | None = None
        self._roi_drag_current: tuple[float, float] | None = None
        self._coach_roi_label = "Coach ROI"
        self._dpr = self.devicePixelRatioF()
        self.gradient_layer = None
        self.spot_layer = None
        self.overlay_generation = 0
        self._overlay = QImage()
        self._overlay_rect = (0,0,0,0)
        self._channel_clipping_mode: str = "off"
        self._channel_clip_cache: OrderedDict[tuple[int, str], QImage] = OrderedDict()
        # Observe Space and Backslash without consuming them in text fields. This also
        # permits Space+click immediately after adjusting a slider, without a focus click.
        self._observing_keys = False
        self._hover_pos: QPointF | None = None
        self._hover_sample: LoupeSample | None = None
        self._build_empty_drop_card()
        self._sync_empty_hero()

    def _build_empty_drop_card(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(1)
        center_row = QHBoxLayout()
        center_row.addStretch(1)

        card = self.empty_drop_card = QFrame(self)
        card.setObjectName("emptyDropCard")
        card.setProperty("dragActive", False)
        card.setMinimumWidth(360)
        card.setMaximumWidth(520)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(28, 26, 28, 24)
        card_layout.setSpacing(14)

        self.empty_title_label = QLabel("Drop a RAW photo here or click Open")
        self.empty_title_label.setObjectName("emptyDropTitle")
        self.empty_title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_title_label.setWordWrap(True)
        card_layout.addWidget(self.empty_title_label)

        self.empty_subtitle_label = QLabel(
            "Start non-destructive RAW editing with live histogram, comparison tools, and optional AI coaching."
        )
        self.empty_subtitle_label.setObjectName("emptyDropSubtitle")
        self.empty_subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_subtitle_label.setWordWrap(True)
        card_layout.addWidget(self.empty_subtitle_label)

        button_row = QHBoxLayout()
        button_row.setSpacing(10)
        button_row.addStretch(1)
        self.empty_open_raw_button = QPushButton("Open RAW photo… (Ctrl+O)")
        self.empty_open_raw_button.setObjectName("primaryAction")
        self.empty_open_raw_button.setMinimumHeight(36)
        self.empty_open_raw_button.setAccessibleName("Open RAW photo")
        self.empty_open_raw_button.setToolTip("Open a Sony .ARW or Nikon .NEF RAW file (read-only).")
        self.empty_open_raw_button.clicked.connect(self.openRawRequested.emit)
        button_row.addWidget(self.empty_open_raw_button)
        self.empty_open_project_button = QPushButton("Open project…")
        self.empty_open_project_button.setMinimumHeight(36)
        self.empty_open_project_button.setAccessibleName("Open PhotoCoach project")
        self.empty_open_project_button.setToolTip("Reopen a saved .photocoach project with full edit history.")
        self.empty_open_project_button.clicked.connect(self.openProjectRequested.emit)
        button_row.addWidget(self.empty_open_project_button)
        button_row.addStretch(1)
        card_layout.addLayout(button_row)

        formats_row = QHBoxLayout()
        formats_row.setSpacing(8)
        formats_row.addStretch(1)
        self.empty_formats_label = QLabel("Supported formats:")
        self.empty_formats_label.setProperty("secondary", True)
        formats_row.addWidget(self.empty_formats_label)
        self.empty_format_badges: list[QLabel] = []
        for badge_text in ("Sony .ARW", "Nikon .NEF", ".photocoach"):
            badge = QLabel(badge_text)
            badge.setProperty("formatBadge", True)
            badge.setTextFormat(Qt.TextFormat.PlainText)
            formats_row.addWidget(badge)
            self.empty_format_badges.append(badge)
        formats_row.addStretch(1)
        card_layout.addLayout(formats_row)

        self.empty_readonly_label = QLabel(
            "Originals stay strictly read-only — PhotoCoach never modifies or overwrites your RAW files."
        )
        self.empty_readonly_label.setObjectName("emptyReadOnlyNote")
        self.empty_readonly_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_readonly_label.setWordWrap(True)
        card_layout.addWidget(self.empty_readonly_label)

        center_row.addWidget(card)
        center_row.addStretch(1)
        outer.addLayout(center_row)
        outer.addStretch(1)

    def _set_drag_active(self, active: bool) -> None:
        if bool(self.empty_drop_card.property("dragActive")) == bool(active):
            return
        self.empty_drop_card.setProperty("dragActive", bool(active))
        self.empty_drop_card.style().unpolish(self.empty_drop_card)
        self.empty_drop_card.style().polish(self.empty_drop_card)
        self.empty_drop_card.update()

    def _sync_empty_hero(self) -> None:
        if hasattr(self, "empty_drop_card"):
            self.empty_drop_card.setVisible(self._message == DEFAULT_EMPTY_MESSAGE)

    def set_language(self, lang: str) -> None:
        zh = str(lang).lower().startswith("zh")
        self.empty_title_label.setText(
            "拖入 RAW 照片，或点击打开" if zh else "Drop a RAW photo here or click Open"
        )
        self.empty_subtitle_label.setText(
            "开启无损 RAW 调色，实时查看直方图与前后对比，并可随时使用 AI 教练。"
            if zh
            else "Start non-destructive RAW editing with live histogram, comparison tools, and optional AI coaching."
        )
        self.empty_open_raw_button.setText(
            "打开 RAW 照片… (Ctrl+O)" if zh else "Open RAW photo… (Ctrl+O)"
        )
        self.empty_open_raw_button.setAccessibleName("打开 RAW 照片" if zh else "Open RAW photo")
        self.empty_open_raw_button.setToolTip(
            "打开只读的 Sony .ARW 或 Nikon .NEF 原始照片。"
            if zh
            else "Open a Sony .ARW or Nikon .NEF RAW file (read-only)."
        )
        self.empty_open_project_button.setText("打开工程…" if zh else "Open project…")
        self.empty_open_project_button.setAccessibleName("打开工程文件" if zh else "Open PhotoCoach project")
        self.empty_open_project_button.setToolTip(
            "重新打开已保存的 .photocoach 工程及完整编辑历史。"
            if zh
            else "Reopen a saved .photocoach project with full edit history."
        )
        self.empty_formats_label.setText("支持格式：" if zh else "Supported formats:")
        self.empty_readonly_label.setText(
            "原始 RAW 严格只读 — PhotoCoach 绝不会修改或覆盖您的原始照片。"
            if zh
            else "Originals stay strictly read-only — PhotoCoach never modifies or overwrites your RAW files."
        )

    @staticmethod
    def _first_dropped_path(event) -> Path | None:
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return None
        for url in mime.urls():
            if url.isLocalFile():
                local = url.toLocalFile()
                if local:
                    return Path(local)
        return None

    def dragEnterEvent(self, event) -> None:
        path = self._first_dropped_path(event)
        if path is not None:
            self._set_drag_active(True)
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragLeaveEvent(self, event) -> None:
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_drag_active(False)
        path = self._first_dropped_path(event)
        if path is not None:
            event.acceptProposedAction()
            self.fileDropped.emit(path)
            return
        super().dropEvent(event)

    @property
    def hover_sample(self) -> LoupeSample | None:
        return self._hover_sample

    @property
    def coach_roi(self) -> tuple[float, float, float, float] | None:
        return self._coach_roi

    def set_coach_roi_label(self, label: str) -> None:
        text = str(label or "Coach ROI")
        if text == self._coach_roi_label:
            return
        self._coach_roi_label = text
        if self._active_roi_preview() is not None:
            self.update()

    def _active_roi_preview(self) -> tuple[float, float, float, float] | None:
        if self._roi_drag_origin is not None and self._roi_drag_current is not None:
            l = round(min(self._roi_drag_origin[0], self._roi_drag_current[0]), 4)
            t = round(min(self._roi_drag_origin[1], self._roi_drag_current[1]), 4)
            r = round(max(self._roi_drag_origin[0], self._roi_drag_current[0]), 4)
            b = round(max(self._roi_drag_origin[1], self._roi_drag_current[1]), 4)
            return (l, t, r, b)
        return self._coach_roi

    def _normalized_preview_point(self, position: QPointF) -> tuple[float, float] | None:
        if not all(self.full_size):
            return None
        sx, sy = self.source_at(position)
        fw, fh = self.full_size
        if fw <= 0 or fh <= 0:
            return None
        return (max(0.0, min(1.0, sx / fw)), max(0.0, min(1.0, sy / fh)))

    def _cancel_coach_roi_drag(self) -> None:
        if self._roi_drag_origin is not None or self._roi_drag_current is not None:
            self._roi_drag_origin = None
            self._roi_drag_current = None
            self.update()

    def set_coach_roi_mode(self, enabled: bool) -> None:
        target = bool(enabled) and not self._message and all(self.full_size)
        if target == self.selecting_coach_roi:
            if not target:
                self._cancel_coach_roi_drag()
            return
        self.selecting_coach_roi = target
        if target:
            if self.picking_neutral:
                self.picking_neutral = False
            self._dragging_split = False
            self._hover_split = False
            self._drag = None
        else:
            self._cancel_coach_roi_drag()
        self.setCursor(self._active_tool_cursor())
        self.update()
        self.coachRoiModeChanged.emit(target)

    def set_coach_roi(self, roi) -> tuple[float, float, float, float] | None:
        cleaned = validate_coach_roi(roi)
        self._cancel_coach_roi_drag()
        if cleaned == self._coach_roi:
            return self._coach_roi
        self._coach_roi = cleaned
        self.update()
        self.coachRoiChanged.emit(self._coach_roi)
        return self._coach_roi

    def clear_coach_roi(self) -> None:
        self._cancel_coach_roi_drag()
        if self._coach_roi is not None:
            self._coach_roi = None
            self.update()
            self.coachRoiChanged.emit(None)
        if self.selecting_coach_roi:
            self.set_coach_roi_mode(False)

    @property
    def compare_mode(self) -> str:
        return self._compare_mode

    @property
    def split_ratio(self) -> float:
        return self._split_ratio

    @property
    def hold_before(self) -> bool:
        return self._hold_before

    @property
    def zoom_text(self):
        return ("Fit · " if self.fit_mode else "") + f"{self.zoom * 100:.0f}%"

    @property
    def has_quick(self):
        return not self._quick.isNull()

    @property
    def detail_layer_bytes(self) -> int:
        return sum(layer.image.sizeInBytes() for layer in self._detail_layers)

    @property
    def compare_layer_bytes(self) -> int:
        return sum(layer.image.sizeInBytes() for layer in self._compare_detail_layers)

    @property
    def retained_display_bytes(self) -> int:
        seen: dict[int, int] = {}
        images = [
            self._quick,
            self._detail,
            self._compare_quick,
            self._overlay,
            *self._channel_clip_cache.values(),
            *(layer.image for layer in self._detail_layers),
            *(layer.image for layer in self._compare_detail_layers),
        ]
        for image in images:
            if image is not None and not image.isNull():
                seen.setdefault(image.cacheKey(), image.sizeInBytes())
        return sum(seen.values())

    @property
    def channel_clipping_mode(self) -> str:
        return self._channel_clipping_mode

    def set_channel_clipping_mode(self, mode: str) -> None:
        if mode not in CHANNEL_CLIPPING_MODES:
            raise ValueError(f"Unsupported channel clipping mode: {mode!r}")
        if mode == self._channel_clipping_mode:
            return
        self._channel_clipping_mode = mode
        if mode == "off":
            self._channel_clip_cache.clear()
        self.update()

    def _prune_channel_clip_cache(self) -> None:
        if not self._channel_clip_cache:
            return
        live_keys = {
            img.cacheKey()
            for img in (
                self._quick,
                self._detail,
                *(layer.image for layer in self._detail_layers),
            )
            if not img.isNull()
        }
        for key in list(self._channel_clip_cache):
            if key[0] not in live_keys or key[1] != self._channel_clipping_mode:
                del self._channel_clip_cache[key]

    def _channel_clip_image_for(self, image: QImage) -> QImage | None:
        if self._channel_clipping_mode == "off" or image.isNull():
            return None
        w, h = image.width(), image.height()
        if w <= 0 or h <= 0:
            return None
        key = (image.cacheKey(), self._channel_clipping_mode)
        cached = self._channel_clip_cache.get(key)
        if cached is not None:
            self._channel_clip_cache.move_to_end(key)
            return cached
        self._prune_channel_clip_cache()
        needed_1x1 = h * w * 4
        while self._channel_clip_cache and (
            len(self._channel_clip_cache) >= MAX_CHANNEL_CLIP_CACHE
            or MAX_COMBINED_DISPLAY_BYTES - self.retained_display_bytes < min(MAX_CHANNEL_CLIP_IMAGE_BYTES, needed_1x1)
        ):
            self._channel_clip_cache.popitem(last=False)
        target_cap = min(MAX_CHANNEL_CLIP_IMAGE_BYTES, max(0, MAX_COMBINED_DISPLAY_BYTES - self.retained_display_bytes))
        if target_cap < 4096:
            return None
        step = 1
        if needed_1x1 > target_cap:
            step = max(2, math.ceil(math.sqrt(needed_1x1 / target_cap)))
            while math.ceil(h / step) * math.ceil(w / step) * 4 > target_cap:
                step += 1
        src = (
            image
            if image.format() == QImage.Format.Format_RGB888
            else image.convertToFormat(QImage.Format.Format_RGB888)
        )
        bpl = src.bytesPerLine()
        raw = np.frombuffer(src.constBits(), dtype=np.uint8, count=h * bpl).reshape(h, bpl)
        rgb = raw[:, : w * 3].reshape(h, w, 3)
        if step > 1:
            rgb = rgb[::step, ::step]
        rgba = clipping_overlay_rgba(rgb, mode=self._channel_clipping_mode, check_budget=False)
        ov = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
        if self.retained_display_bytes + ov.sizeInBytes() <= MAX_COMBINED_DISPLAY_BYTES:
            self._channel_clip_cache[key] = ov
        return ov

    def set_quality(self, text):
        self.quality = text
        self.statusChanged.emit()

    def setText(self, text):
        self._message = text
        if self._message:
            self._clear_hover_sample()
        self._sync_empty_hero()
        self.update()

    def set_comparison_labels(self, before: str, after: str, loading: str = "") -> None:
        self._before_label = str(before or "Baseline")
        self._after_label = str(after or "Edited")
        self._compare_loading_label = str(loading or f"Loading {self._before_label}…")
        if self._compare_mode == "split" or self._hold_before:
            self.update()

    def _sync_detail_fallback(self) -> None:
        if self._detail.isNull():
            return
        live_keys = {layer.image.cacheKey() for layer in self._detail_layers}
        if self._detail.cacheKey() not in live_keys:
            self._detail = QImage()
            self._detail_rect = (0, 0, 0, 0)
            self._detail_temporary = False

    def _sync_compare_detail_generation(self) -> None:
        if self._compare_detail_generation is None:
            return
        gen = self._compare_detail_generation
        if not any(
            l.epoch == self._compare_layer_epoch
            and not l.is_backdrop
            and not l.temporary
            and l.generation == gen
            for l in self._compare_detail_layers
        ):
            self._compare_detail_generation = None

    def _trim_idle_compare_layers(self) -> None:
        if self._compare_mode == "split" or self._hold_before or not self._compare_detail_layers:
            return
        if self._compare_layers_stale:
            self._compare_detail_layers.clear()
            self._compare_detail_generation = None
            return
        if len(self._compare_detail_layers) <= 1:
            self._sync_compare_detail_generation()
            return
        current = [
            layer for layer in self._compare_detail_layers
            if layer.epoch == self._compare_layer_epoch
        ]
        pool = current or self._compare_detail_layers
        gen = self._compare_detail_generation
        best = max(
            pool,
            key=lambda l: (
                1 if (gen is not None and l.generation == gen) else 0,
                1 if self._is_full_rect(l.rect) else 0,
                0 if l.is_backdrop else 1,
                0 if l.temporary else 1,
                l.seq,
            ),
        )
        self._compare_detail_layers = [best]
        self._sync_compare_detail_generation()

    def set_compare_mode(self, mode: str) -> None:
        mode = "split" if mode == "split" else "single"
        if mode == self._compare_mode:
            return
        self._compare_mode = mode
        if mode != "split":
            self._dragging_split = False
            self._hover_split = False
            self._trim_idle_compare_layers()
        self.setCursor(self._active_tool_cursor())
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()

    def set_split_ratio(self, ratio: float) -> None:
        clamped = max(SPLIT_MIN_RATIO, min(SPLIT_MAX_RATIO, float(ratio)))
        if abs(clamped - self._split_ratio) < 1e-6:
            return
        self._split_ratio = clamped
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()
        self.splitRatioChanged.emit(clamped)

    def set_hold_before(self, active: bool) -> None:
        active = bool(active)
        if not active:
            self._hold_before_key = False
        if active == self._hold_before:
            self._trim_idle_compare_layers()
            return
        self._hold_before = active
        if active:
            self._dragging_split = False
            self._hover_split = False
            self._cancel_coach_roi_drag()
            if self.gradient_layer is not None and getattr(self.gradient_layer, "drag", None) is not None:
                self.gradient_layer.finish()
            if self.spot_layer is not None and getattr(self.spot_layer, "drag", None) is not None:
                self.spot_layer.finish()
        else:
            self._trim_idle_compare_layers()
        self.setCursor(self._active_tool_cursor())
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()

    def has_comparison_image(self) -> bool:
        return not self._compare_quick.isNull() or bool(self._compare_detail_layers)

    def has_comparison_full_frame(self) -> bool:
        if self._compare_layers_stale or not all(self.full_size):
            return False
        full_rect = (0, 0, self.full_size[0], self.full_size[1])
        return any(l.rect == full_rect and l.epoch == self._compare_layer_epoch for l in self._compare_detail_layers)

    def has_comparison_detail(self, generation: int) -> bool:
        if self._compare_layers_stale or self._compare_detail_generation != generation:
            return False
        return any(
            l.epoch == self._compare_layer_epoch
            and not l.is_backdrop
            and not l.temporary
            and l.generation == generation
            for l in self._compare_detail_layers
        )

    def clear_comparison_buffers(self) -> None:
        self._compare_quick = QImage()
        self._compare_detail_layers.clear()
        self._compare_layers_stale = False
        self._compare_epoch += 1
        self._compare_layer_epoch = self._compare_epoch
        self._compare_detail_generation = None
        if self._compare_mode == "split" or self._hold_before:
            self.update()
            if self._hover_pos is not None:
                self._update_hover_sample()

    def invalidate_comparison_buffers(self) -> None:
        self._compare_epoch += 1
        self._compare_layers_stale = True
        self._compare_detail_generation = None
        if self._compare_mode == "split" or self._hold_before:
            self.update()

    def display_comparison(self, pixels, *, keep_detail: bool = False) -> None:
        self._compare_quick = display_image(pixels)
        if not keep_detail or self._compare_layers_stale:
            self._compare_detail_layers.clear()
            self._compare_layers_stale = False
            self._compare_epoch += 1
            self._compare_layer_epoch = self._compare_epoch
            self._compare_detail_generation = None
        self._enforce_combined_display_budget(protect_primary=True)
        if self._compare_mode == "split" or self._hold_before:
            self.update()
            if self._hover_pos is not None:
                self._update_hover_sample()

    def display_comparison_detail(self, pixels, request) -> bool:
        if request.generation != self.view_generation or request.full_size != self.full_size:
            return False
        image = display_image(pixels)
        self._compare_detail_layers, self._compare_layer_epoch, self._compare_layers_stale = self._store_layer_into(
            self._compare_detail_layers,
            request.rect,
            image,
            temporary=False,
            step=request.step,
            is_backdrop=False,
            generation=request.generation,
            edit_epoch=self._compare_epoch,
            layer_epoch=self._compare_layer_epoch,
            stale=self._compare_layers_stale,
            max_layers=MAX_COMPARE_LAYERS,
            max_bytes=MAX_COMPARE_LAYER_BYTES,
        )
        newest_compare = self._preferred_layer(self._compare_detail_layers)
        self._compare_detail_generation = newest_compare.generation if newest_compare is not None else None
        self._enforce_combined_display_budget(protect_primary=False, newest_compare=newest_compare)
        self._sync_compare_detail_generation()
        self._sync_detail_fallback()
        self._prune_channel_clip_cache()
        if self._compare_mode == "split" or self._hold_before:
            self.update()
            if self._hover_pos is not None:
                self._update_hover_sample()
        return any(
            l.epoch == self._compare_layer_epoch and l.generation == request.generation and not l.is_backdrop
            for l in self._compare_detail_layers
        )

    def clear_photo(self):
        self.set_neutral_picker(False)
        self.clear_coach_roi()
        self._release_hold_before()
        self._clear_hover_sample()
        self._dragging_split = False
        self._hover_split = False
        self._channel_clip_cache.clear()
        self.clear_comparison_buffers()
        self.set_quality("Opening photo…")
        # Retain the previous image and geometry until opening actually succeeds.
        self.setText("Reading RAW…")
        self.view_generation += 1

    def _is_full_rect(self, rect) -> bool:
        return bool(all(self.full_size)) and tuple(rect) == (0, 0, self.full_size[0], self.full_size[1])

    def has_current_full_frame(self) -> bool:
        if self._detail_layers_stale or not all(self.full_size):
            return False
        full_rect = (0, 0, self.full_size[0], self.full_size[1])
        return any(l.rect == full_rect and l.epoch == self._layer_epoch for l in self._detail_layers)

    @staticmethod
    def _preferred_layer(
        layers: list[_DetailLayer],
        *,
        preferred: _DetailLayer | None = None,
    ) -> _DetailLayer | None:
        if not layers:
            return None
        if preferred is not None and preferred in layers and not preferred.is_backdrop:
            return preferred
        non_backdrops = [layer for layer in layers if not layer.is_backdrop]
        if non_backdrops:
            return max(non_backdrops, key=lambda l: (0 if l.temporary else 1, l.seq))
        if preferred is not None and preferred in layers:
            return preferred
        return max(layers, key=lambda l: (0 if l.temporary else 1, l.seq))

    def _eviction_key(
        self,
        layer: _DetailLayer,
        index: int,
        *,
        ref_rect: tuple[int, int, int, int] | None,
    ) -> tuple[int, ...]:
        if not self._is_full_rect(layer.rect):
            overlaps = 1 if (ref_rect is not None and _rects_intersect(layer.rect, ref_rect)) else 0
            return (
                0,
                layer.epoch,
                0 if layer.temporary else 1,
                overlaps,
                layer.seq,
                index,
            )
        return (
            1,
            layer.epoch,
            0 if layer.is_backdrop else 1,
            0 if layer.temporary else 1,
            layer.seq,
            index,
        )

    def _pop_eviction_victim(
        self,
        layers: list[_DetailLayer],
        *,
        protected: tuple[_DetailLayer, ...] | _DetailLayer | None,
        ref_rect: tuple[int, int, int, int] | None,
    ) -> bool:
        if protected is None:
            protected_ids: set[int] = set()
        elif isinstance(protected, tuple):
            protected_ids = {id(layer) for layer in protected}
        else:
            protected_ids = {id(protected)}
        candidates = [i for i, layer in enumerate(layers) if id(layer) not in protected_ids]
        if not candidates:
            return False
        victim = min(
            candidates,
            key=lambda i: self._eviction_key(layers[i], i, ref_rect=ref_rect),
        )
        layers.pop(victim)
        return True

    def _prune_layers(
        self,
        layers: list[_DetailLayer],
        newest: _DetailLayer,
        *,
        max_layers: int,
        max_bytes: int,
    ) -> None:
        if newest.is_backdrop:
            active = self._preferred_layer([l for l in layers if l is not newest and not l.is_backdrop])
            protected = (newest, active) if active is not None else newest
            ref_rect = active.rect if active is not None else newest.rect
            while len(layers) > max_layers or sum(l.image.sizeInBytes() for l in layers) > max_bytes:
                if not self._pop_eviction_victim(layers, protected=protected, ref_rect=ref_rect):
                    if newest in layers:
                        layers.remove(newest)
                    break
            return
        while len(layers) > max_layers or sum(l.image.sizeInBytes() for l in layers) > max_bytes:
            if not self._pop_eviction_victim(layers, protected=newest, ref_rect=newest.rect):
                break

    def _enforce_combined_display_budget(
        self,
        *,
        protect_primary: bool,
        newest_primary: _DetailLayer | None = None,
        newest_compare: _DetailLayer | None = None,
    ) -> None:
        anchor_primary = self._preferred_layer(self._detail_layers, preferred=newest_primary)
        anchor_compare = self._preferred_layer(self._compare_detail_layers, preferred=newest_compare)
        primary_ref = anchor_primary.rect if anchor_primary is not None else None
        compare_ref = anchor_compare.rect if anchor_compare is not None else None
        while self.retained_display_bytes > MAX_COMBINED_DISPLAY_BYTES:
            if self._channel_clip_cache:
                self._channel_clip_cache.popitem(last=False)
                continue
            if protect_primary:
                if self._compare_mode != "split" and not self._hold_before and self._compare_detail_layers:
                    if self._pop_eviction_victim(self._compare_detail_layers, protected=None, ref_rect=compare_ref):
                        continue
                if len(self._compare_detail_layers) > 1:
                    prot_comp = self._preferred_layer(self._compare_detail_layers)
                    if self._pop_eviction_victim(self._compare_detail_layers, protected=prot_comp, ref_rect=compare_ref):
                        continue
                if len(self._detail_layers) > 1:
                    prot_prim = self._preferred_layer(self._detail_layers, preferred=newest_primary)
                    if self._pop_eviction_victim(self._detail_layers, protected=prot_prim, ref_rect=primary_ref):
                        continue
                if self._compare_detail_layers and not self._compare_quick.isNull():
                    self._compare_detail_layers.clear()
                    continue
                if len(self._detail_layers) == 1 and not self._quick.isNull():
                    self._detail_layers.clear()
                    continue
                break
            else:
                if len(self._compare_detail_layers) > 1:
                    prot_comp = self._preferred_layer(self._compare_detail_layers, preferred=newest_compare)
                    if self._pop_eviction_victim(self._compare_detail_layers, protected=prot_comp, ref_rect=compare_ref):
                        continue
                if len(self._detail_layers) > 1:
                    prot_prim = self._preferred_layer(self._detail_layers)
                    if self._pop_eviction_victim(self._detail_layers, protected=prot_prim, ref_rect=primary_ref):
                        continue
                if self._detail_layers and not self._quick.isNull():
                    self._detail_layers.clear()
                    continue
                if len(self._compare_detail_layers) == 1 and not self._compare_quick.isNull():
                    self._compare_detail_layers.clear()
                    continue
                break
        self._sync_compare_detail_generation()
        self._sync_detail_fallback()
        self._prune_channel_clip_cache()

    def _store_layer_into(
        self,
        layers: list[_DetailLayer],
        rect,
        image: QImage,
        *,
        temporary: bool,
        step: int,
        is_backdrop: bool,
        generation: int | None = None,
        edit_epoch: int,
        layer_epoch: int,
        stale: bool,
        max_layers: int,
        max_bytes: int,
    ) -> tuple[list[_DetailLayer], int, bool]:
        rect = tuple(rect)
        eff_step = max(1, int(step))
        if not is_backdrop and stale:
            layer_epoch = edit_epoch
            stale = False
            # Keep at most the single best previous full-frame layer as a temporary fallback
            full_candidates = [l for l in layers if self._is_full_rect(l.rect)]
            if full_candidates:
                best_full = max(
                    full_candidates,
                    key=lambda l: (l.epoch, 0 if l.is_backdrop else 1, 0 if l.temporary else 1, -l.step),
                )
                layers = [best_full]
            else:
                layers = []

        if self._is_full_rect(rect) and not is_backdrop:
            # Current formal/adjusting full frame supersedes older fallbacks and backdrops
            layers = [
                l for l in layers
                if l.epoch == layer_epoch and not l.is_backdrop and l.rect != rect
            ]

        l0, t0, r0, b0 = rect
        filtered: list[_DetailLayer] = []
        for old in layers:
            if old.rect == rect:
                replace_same = False
                if layer_epoch > old.epoch:
                    replace_same = True
                elif not is_backdrop and old.is_backdrop:
                    replace_same = True
                elif is_backdrop == old.is_backdrop and (not temporary or old.temporary):
                    replace_same = True
                elif eff_step <= old.step and (not temporary or old.temporary):
                    replace_same = True
                if replace_same:
                    continue
            if not is_backdrop and old.epoch == layer_epoch:
                ol, ot, or_, ob = old.rect
                if ol >= l0 and ot >= t0 and or_ <= r0 and ob <= b0 and old.step >= eff_step:
                    if not temporary or old.temporary:
                        continue
            filtered.append(old)
        layers = filtered

        self._layer_seq += 1
        newest = _DetailLayer(rect, image, temporary, eff_step, layer_epoch, is_backdrop, self._layer_seq, generation)
        layers.append(newest)
        self._prune_layers(layers, newest, max_layers=max_layers, max_bytes=max_bytes)
        layers.sort(
            key=lambda l: (
                l.epoch,
                -(l.rect[2] - l.rect[0]) * (l.rect[3] - l.rect[1]),
                -l.step,
                0 if l.is_backdrop else 1,
                0 if l.temporary else 1,
            )
        )
        return layers, layer_epoch, stale

    def _store_detail_layer(
        self,
        rect,
        image: QImage,
        *,
        temporary: bool,
        step: int,
        is_backdrop: bool = False,
        generation: int | None = None,
    ) -> bool:
        self._detail_layers, self._layer_epoch, self._detail_layers_stale = self._store_layer_into(
            self._detail_layers,
            rect,
            image,
            temporary=temporary,
            step=step,
            is_backdrop=is_backdrop,
            generation=generation,
            edit_epoch=self._edit_epoch,
            layer_epoch=self._layer_epoch,
            stale=self._detail_layers_stale,
            max_layers=MAX_DETAIL_LAYERS,
            max_bytes=MAX_DETAIL_LAYER_BYTES,
        )
        target_seq = self._layer_seq
        newest_primary = next((l for l in self._detail_layers if l.seq == target_seq), None)
        self._enforce_combined_display_budget(protect_primary=True, newest_primary=newest_primary)
        return any(l.seq == target_seq for l in self._detail_layers)

    def configure_photo(self, size):
        self.clear_overlay()
        self.clear_coach_roi()
        self._clear_hover_sample()
        self.full_size = tuple(size)
        self.source_size = tuple(size)
        self.composition = Composition()
        self.distortion = 0.
        self._quick = QImage()
        self._detail = QImage()
        self._detail_layers.clear()
        self._detail_layers_stale = False
        self._edit_epoch += 1
        self._layer_epoch = self._edit_epoch
        self._dragging_split = False
        self._hover_split = False
        self._release_hold_before()
        self._channel_clip_cache.clear()
        self.clear_comparison_buffers()
        self.quick_current = False
        self._message = ""
        self._sync_empty_hero()
        self.fit_mode = True
        self._changed()

    def set_composition(self, composition, *, distortion=0.):
        if (composition == self.composition and distortion == self.distortion) or not all(self.source_size):
            return
        composition_changed = composition != self.composition
        self.composition = composition
        self.distortion = distortion
        self.clear_overlay()
        self.clear_coach_roi()
        self.full_size = output_size(self.source_size, composition)
        self._edit_epoch += 1
        if composition_changed:
            self._quick = QImage()
            self._detail = QImage()
            self._detail_layers.clear()
            self._detail_layers_stale = False
            self._layer_epoch = self._edit_epoch
            self._channel_clip_cache.clear()
            self.clear_comparison_buffers()
            self._message = "Updating composition…"
            self._sync_empty_hero()
        else:
            self._detail_layers_stale = True
            self.invalidate_comparison_buffers()
        # Distortion keeps output dimensions: retain the prior raster until its
        # replacement arrives. Its quality is marked Adjusting/Refining.
        self.quick_current = False
        self.fit_mode = True
        self._changed()

    def display(self, pixels):
        self.clear_overlay()
        self._quick = display_image(pixels)
        self._detail = QImage()
        self._detail_layers.clear()
        self._detail_layers_stale = False
        self._edit_epoch += 1
        self._layer_epoch = self._edit_epoch
        self._message = ""
        self._sync_empty_hero()
        if not all(self.full_size):
            self.configure_photo((pixels.shape[1], pixels.shape[0]))
            self._quick = display_image(pixels)
        self._prune_channel_clip_cache()
        self.quick_current = True
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()

    def display_detail(self, pixels, request):
        if request.generation != self.view_generation or request.full_size != self.full_size:
            return False
        image = display_image(pixels)
        self._detail = image
        self._message = ""
        self._sync_empty_hero()
        self._detail_temporary = False
        self.clear_overlay()
        self._detail_rect = request.rect
        self._store_detail_layer(request.rect, image, temporary=False, step=request.step, is_backdrop=False, generation=request.generation)
        self._prune_channel_clip_cache()
        self.set_quality("Full detail")
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()
        return True

    def display_adjusting(self, pixels, request):
        """Replace only the visible ROI; retain source geometry and old background."""
        if request.generation != self.view_generation or request.full_size != self.full_size:
            return False
        image = display_image(pixels)
        self._detail = image
        self._message = ""
        self._sync_empty_hero()
        self._detail_temporary = True
        self.clear_overlay()
        self._detail_rect = request.rect
        rw = max(1, request.rect[2] - request.rect[0])
        rh = max(1, request.rect[3] - request.rect[1])
        eff_step = max(request.step, math.ceil(max(rw, rh) / max(1, pixels.shape[1], pixels.shape[0])))
        self._store_detail_layer(request.rect, image, temporary=True, step=eff_step, is_backdrop=False, generation=request.generation)
        self._prune_channel_clip_cache()
        self.set_quality("Adjusting")
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()
        return True

    def display_backdrop(self, pixels, full_size) -> bool:
        """Store a same-revision full-frame backdrop layer without altering active detail status."""
        if tuple(full_size) != self.full_size or not all(self.full_size) or self._detail_layers_stale:
            return False
        full_rect = (0, 0, self.full_size[0], self.full_size[1])
        if any(l.rect == full_rect and l.epoch == self._layer_epoch and not l.is_backdrop for l in self._detail_layers):
            return False
        image = display_image(pixels)
        step = max(1, math.ceil(max(self.full_size) / max(1, pixels.shape[1], pixels.shape[0])))
        self._detail_layers = [
            l for l in self._detail_layers
            if l.epoch == self._layer_epoch and not l.is_backdrop
        ]
        stored = self._store_detail_layer(full_rect, image, temporary=False, step=step, is_backdrop=True)
        self._prune_channel_clip_cache()
        if stored:
            self.update()
            if self._hover_pos is not None:
                self._update_hover_sample()
        return stored

    def invalidate_edit(self, quality="Refining"):
        self.clear_overlay()
        # Keep the previous frame while updating; display() replaces it if a
        # new quick frame arrives before full detail. The quality label is explicit.
        self._edit_epoch += 1
        self._detail_layers_stale = True
        self.set_quality(quality)
        self.quick_current = False
        self.update()

    def fit(self):
        self.fit_mode = True
        self._changed()

    def set_zoom(self, zoom: float, position=None) -> None:
        if not all(self.full_size) or isinstance(zoom, bool):
            return
        try:
            target = float(zoom)
        except (TypeError, ValueError):
            return
        if not math.isfinite(target):
            return
        target = min(8.0, max(0.01, target))
        if position is not None:
            self.center = self.source_at(position)
        self.fit_mode = False
        self.zoom = target
        self._changed()

    def actual_size(self, position=None):
        self.set_zoom(1.0, position)

    def source_at(self, position):
        dpr = self.devicePixelRatioF()
        return (self.center[0] + (position.x() - self.width() / 2) * dpr / self.zoom,
                self.center[1] + (position.y() - self.height() / 2) * dpr / self.zoom)

    def zoom_at(self, factor, position):
        if not all(self.full_size):
            return
        before = self.source_at(position)
        self.fit_mode = False
        self.zoom = min(8.0, max(0.01, self.zoom * factor))
        after = self.source_at(position)
        self.center = (self.center[0] + before[0] - after[0], self.center[1] + before[1] - after[1])
        self._changed()

    def pan(self, dx, dy):
        if not all(self.full_size) or self.fit_mode:
            return
        scale = self.devicePixelRatioF() / self.zoom
        self.center = (self.center[0] - dx * scale, self.center[1] - dy * scale)
        self._changed()

    def _changed(self):
        if not all(self.full_size):
            return
        dpr = self.devicePixelRatioF()
        self._dpr = dpr
        width, height = self.full_size
        if self.fit_mode:
            self.zoom = min(self.width() * dpr / width, self.height() * dpr / height)
            self.center = (width / 2, height / 2)
        else:
            center = []
            for length, viewport, value in zip(self.full_size, (self.width(), self.height()), self.center):
                half = viewport * dpr / self.zoom / 2
                value = length / 2 if half >= length / 2 else max(half, min(length - half, value))
                # Snap the image origin, not its center, to physical pixels at 1:1.
                if abs(self.zoom - 1.0) < 1e-9:
                    value = viewport * dpr / 2 - round(viewport * dpr / 2 - value)
                center.append(value)
            self.center = tuple(center)
        self.view_generation += 1
        self.set_quality("Quick preview")
        self.viewChanged.emit()
        self.update()
        if self._hover_pos is not None:
            self._update_hover_sample()

    def needs_detail(self):
        if self._message or self._quick.isNull() or not all(self.full_size):
            return False
        return (not self.fit_mode and self.zoom >= 1) or self.zoom > min(
            self._quick.width() / self.full_size[0], self._quick.height() / self.full_size[1]) * 1.01

    def detail_request(self):
        rect = visible_region(self.full_size, (self.width(), self.height()), self.center,
                              self.zoom, self.devicePixelRatioF())
        return DetailRequest(self.view_generation, self.full_size, rect,
                             max(1, math.ceil(1 / self.zoom)), self.source_size)

    def photo_viewport_rect(self) -> QRectF:
        if not all(self.full_size):
            return QRectF()
        dpr = self.devicePixelRatioF()
        scale = self.zoom / dpr
        ox = self.width() / 2.0 - self.center[0] * scale
        oy = self.height() / 2.0 - self.center[1] * scale
        full_rect = QRectF(ox, oy, self.full_size[0] * scale, self.full_size[1] * scale)
        return full_rect.intersected(QRectF(0.0, 0.0, float(self.width()), float(self.height())))

    def split_x(self) -> float:
        box = self.photo_viewport_rect()
        if box.isEmpty() or box.width() <= 0.0:
            raw_x = float(self.width()) * self._split_ratio
        else:
            raw_x = box.left() + box.width() * self._split_ratio
        dpr = max(1.0, self.devicePixelRatioF())
        return round(raw_x * dpr) / dpr

    def _hit_split_divider(self, pos: QPointF) -> bool:
        if self._compare_mode != "split" or self._hold_before or self._message:
            return False
        box = self.photo_viewport_rect()
        if box.isEmpty():
            return False
        return (box.top() - 4.0) <= pos.y() <= (box.bottom() + 4.0) and abs(pos.x() - self.split_x()) <= SPLIT_HIT_HALF_WIDTH

    @staticmethod
    def _draw_pill(painter: QPainter, x: float, y: float, text: str, *, accent: bool = False) -> None:
        fm = QFontMetrics(painter.font())
        tw, th = fm.horizontalAdvance(text), fm.height()
        rect = QRectF(x, y, tw + 14.0, th + 6.0)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(110, 175, 255, 210) if accent else QColor(180, 180, 180, 150), 1.0))
        painter.setBrush(QColor(22, 34, 48, 215) if accent else QColor(18, 18, 18, 210))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor(190, 224, 255) if accent else QColor(235, 235, 235))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _paint_image_stack(
        self,
        painter: QPainter,
        quick: QImage,
        layers_list: list[_DetailLayer],
        layer_epoch: int,
        *,
        fallback_detail: QImage | None = None,
        fallback_rect: tuple[int, int, int, int] = (0, 0, 0, 0),
        fallback_temp: bool = False,
        paint_channel_clipping: bool = False,
    ) -> None:
        full_cover = None
        if layers_list:
            desired_step = max(1, math.ceil(1.0 / max(self.zoom, 1e-6)))
            full_cover = next(
                (
                    l for l in reversed(layers_list)
                    if self._is_full_rect(l.rect)
                    and l.epoch == layer_epoch
                    and not l.is_backdrop
                    and not l.temporary
                    and l.step <= desired_step * 1.05
                ),
                None,
            )
        if not quick.isNull() and full_cover is None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            quick_rect = QRectF(0, 0, *self.full_size)
            painter.drawImage(quick_rect, quick)
            if paint_channel_clipping and self._channel_clipping_mode != "off":
                ov = self._channel_clip_image_for(quick)
                if ov is not None:
                    painter.drawImage(quick_rect, ov)
        if layers_list:
            layers = (full_cover,) if full_cover is not None else layers_list
            for layer in layers:
                left, top, right, bottom = layer.rect
                # Nearest at >=100% preserves native pixels. DPR is applied once by Qt.
                smooth = layer.temporary or self.zoom < 1 or layer.step > 1
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
                layer_rect = QRectF(left, top, right - left, bottom - top)
                painter.drawImage(layer_rect, layer.image)
                if paint_channel_clipping and self._channel_clipping_mode != "off":
                    ov = self._channel_clip_image_for(layer.image)
                    if ov is not None:
                        if not smooth and ov.size() != layer.image.size():
                            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                        painter.drawImage(layer_rect, ov)
        elif fallback_detail is not None and not fallback_detail.isNull():
            left, top, right, bottom = fallback_rect
            smooth = fallback_temp or self.zoom < 1
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
            fb_rect = QRectF(left, top, right - left, bottom - top)
            painter.drawImage(fb_rect, fallback_detail)
            if paint_channel_clipping and self._channel_clipping_mode != "off":
                ov = self._channel_clip_image_for(fallback_detail)
                if ov is not None:
                    if not smooth and ov.size() != fallback_detail.size():
                        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    painter.drawImage(fb_rect, ov)

    def _sample_image_stack(
        self,
        sx: float,
        sy: float,
        quick: QImage,
        layers_list: list[_DetailLayer],
        layer_epoch: int,
        *,
        fallback_detail: QImage | None = None,
        fallback_rect: tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> tuple[int, int, int] | None:
        def _read_from_rect(img: QImage, rect: tuple[int, int, int, int]) -> tuple[int, int, int] | None:
            if img.isNull() or img.width() <= 0 or img.height() <= 0:
                return None
            left, top, right, bottom = rect
            span_w = right - left
            span_h = bottom - top
            if span_w <= 0 or span_h <= 0 or not (left <= sx < right and top <= sy < bottom):
                return None
            if img.width() == span_w:
                raw_ix = math.floor(sx) - left
            else:
                raw_ix = math.floor(((sx - left) * img.width()) / span_w)
            if img.height() == span_h:
                raw_iy = math.floor(sy) - top
            else:
                raw_iy = math.floor(((sy - top) * img.height()) / span_h)
            ix = min(img.width() - 1, max(0, raw_ix))
            iy = min(img.height() - 1, max(0, raw_iy))
            color = img.pixelColor(ix, iy)
            return (color.red(), color.green(), color.blue())

        if layers_list:
            desired_step = max(1, math.ceil(1.0 / max(self.zoom, 1e-6)))
            full_cover = next(
                (
                    l for l in reversed(layers_list)
                    if self._is_full_rect(l.rect)
                    and l.epoch == layer_epoch
                    and not l.is_backdrop
                    and not l.temporary
                    and l.step <= desired_step * 1.05
                ),
                None,
            )
            layers = (full_cover,) if full_cover is not None else layers_list
            for layer in reversed(layers):
                sampled = _read_from_rect(layer.image, layer.rect)
                if sampled is not None:
                    return sampled
        elif fallback_detail is not None and not fallback_detail.isNull():
            sampled = _read_from_rect(fallback_detail, fallback_rect)
            if sampled is not None:
                return sampled
        if not quick.isNull():
            return _read_from_rect(quick, (0, 0, self.full_size[0], self.full_size[1]))
        return None

    def sample_displayed_pixel(self, position: QPointF) -> LoupeSample | None:
        """Read displayed RGB and Rec.709 luma strictly from already-rendered QImages."""
        if self._message or not all(self.full_size):
            return None
        if self._quick.isNull() and self._detail.isNull() and not self._detail_layers:
            return None
        if not (0.0 <= position.x() < float(self.width()) and 0.0 <= position.y() < float(self.height())):
            return None
        sx, sy = self.source_at(position)
        full_w, full_h = self.full_size
        if not (0.0 <= sx < float(full_w) and 0.0 <= sy < float(full_h)):
            return None

        want_before = self._hold_before or (
            self._compare_mode == "split" and position.x() < self.split_x()
        )
        rgb: tuple[int, int, int] | None = None
        actual_side = "primary"
        if want_before and self.has_comparison_image():
            rgb = self._sample_image_stack(
                sx,
                sy,
                self._compare_quick,
                self._compare_detail_layers,
                self._compare_layer_epoch,
            )
            if rgb is not None:
                actual_side = "before"
        if rgb is None:
            rgb = self._sample_image_stack(
                sx,
                sy,
                self._quick,
                self._detail_layers,
                self._layer_epoch,
                fallback_detail=self._detail,
                fallback_rect=self._detail_rect,
            )
        if rgb is None:
            return None
        r, g, b = rgb
        luma_pct = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0 * 100.0
        px = min(full_w - 1, max(0, math.floor(sx)))
        py = min(full_h - 1, max(0, math.floor(sy)))
        return LoupeSample(r=r, g=g, b=b, luma_pct=luma_pct, x=px, y=py, side=actual_side)

    def _emit_hover_sample(self, sample: LoupeSample | None) -> None:
        if sample == self._hover_sample:
            return
        self._hover_sample = sample
        self.hoverSampleChanged.emit(sample)

    def _update_hover_sample(self) -> None:
        if self._hover_pos is None:
            self._emit_hover_sample(None)
            return
        self._emit_hover_sample(self.sample_displayed_pixel(self._hover_pos))

    def _clear_hover_sample(self) -> None:
        self._hover_pos = None
        self._emit_hover_sample(None)

    def _paint_primary_stack(self, painter: QPainter, *, paint_channel_clipping: bool = True) -> None:
        self._paint_image_stack(
            painter,
            self._quick,
            self._detail_layers,
            self._layer_epoch,
            fallback_detail=self._detail,
            fallback_rect=self._detail_rect,
            fallback_temp=self._detail_temporary,
            paint_channel_clipping=paint_channel_clipping,
        )

    def _paint_before_stack(self, painter: QPainter) -> None:
        if not self.has_comparison_image():
            self._paint_primary_stack(painter, paint_channel_clipping=False)
            return
        if self._compare_quick.isNull() and not self.has_comparison_full_frame():
            # Keep primary pixels visible behind uncovered edges while a partial tile awaits quick backdrop.
            self._paint_primary_stack(painter, paint_channel_clipping=False)
        self._paint_image_stack(
            painter,
            self._compare_quick,
            self._compare_detail_layers,
            self._compare_layer_epoch,
            paint_channel_clipping=False,
        )

    def _paint_primary_overlays(self, painter: QPainter) -> None:
        painter.setClipRect(QRectF(0, 0, *self.full_size), Qt.ClipOperation.IntersectClip)
        if not self._overlay.isNull():
            l, t, r, b = self._overlay_rect
            painter.drawImage(QRectF(l, t, r - l, b - t), self._overlay)
        if self.gradient_layer is not None:
            self.gradient_layer.paint(painter)
        if self.spot_layer is not None:
            self.spot_layer.paint(painter)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e1e1e"))
        w, h = self.width(), self.height()
        if self._message:
            if not (hasattr(self, "empty_drop_card") and self.empty_drop_card.isVisible()):
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                cw, ch = min(380, max(220, w - 40)), 54
                card = QRectF((w - cw) / 2, (h - ch) / 2, cw, ch)
                painter.setPen(QColor("#444444"))
                painter.setBrush(QColor("#252525"))
                painter.drawRoundedRect(card, 6, 6)
                painter.setPen(QColor("#ececec"))
                painter.drawText(card, Qt.AlignmentFlag.AlignCenter, self._message)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QColor("#79afff" if self.hasFocus() else "#303030"))
            painter.drawRect(0, 0, w - 1, h - 1)
            return
        if self._quick.isNull() and self._detail.isNull() and not self._detail_layers:
            return
        scale = self.zoom / self.devicePixelRatioF()
        ox = self.width() / 2 - self.center[0] * scale
        oy = self.height() / 2 - self.center[1] * scale
        has_comp = self.has_comparison_image()

        if self._hold_before:
            painter.save()
            painter.translate(ox, oy)
            painter.scale(scale, scale)
            self._paint_before_stack(painter)
            painter.restore()
            box = self.photo_viewport_rect()
            if not box.isEmpty() and box.height() >= 40:
                pill = self._before_label if has_comp else self._compare_loading_label
                pill_w = QFontMetrics(painter.font()).horizontalAdvance(pill) + 14.0
                if box.width() >= pill_w + 16.0:
                    self._draw_pill(painter, box.left() + 10.0, box.top() + 10.0, pill, accent=False)
        elif self._compare_mode == "split":
            sx = self.split_x()
            painter.save()
            painter.setClipRect(QRectF(0.0, 0.0, max(0.0, sx), float(h)))
            painter.translate(ox, oy)
            painter.scale(scale, scale)
            self._paint_before_stack(painter)
            painter.restore()

            painter.save()
            painter.setClipRect(QRectF(sx, 0.0, max(0.0, float(w) - sx), float(h)))
            painter.translate(ox, oy)
            painter.scale(scale, scale)
            self._paint_primary_stack(painter)
            self._paint_primary_overlays(painter)
            painter.restore()

            box = self.photo_viewport_rect()
            if not box.isEmpty():
                painter.save()
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(QPen(QColor(12, 12, 12, 185), 3.0))
                painter.drawLine(QPointF(sx, box.top()), QPointF(sx, box.bottom()))
                painter.setPen(QPen(QColor(255, 255, 255, 232), 1.5))
                painter.drawLine(QPointF(sx, box.top()), QPointF(sx, box.bottom()))
                if box.height() >= 36:
                    mid_y = box.center().y()
                    border_color = QColor("#79afff") if (self._dragging_split or self._hover_split) else QColor(240, 240, 240, 220)
                    painter.setPen(QPen(border_color, 1.5))
                    painter.setBrush(QColor(24, 28, 34, 235))
                    painter.drawEllipse(QPointF(sx, mid_y), SPLIT_HANDLE_RADIUS, SPLIT_HANDLE_RADIUS)
                    painter.setPen(QPen(QColor(245, 245, 245), 1.4))
                    painter.drawLine(QPointF(sx - 5.0, mid_y), QPointF(sx - 2.0, mid_y - 3.0))
                    painter.drawLine(QPointF(sx - 5.0, mid_y), QPointF(sx - 2.0, mid_y + 3.0))
                    painter.drawLine(QPointF(sx + 5.0, mid_y), QPointF(sx + 2.0, mid_y - 3.0))
                    painter.drawLine(QPointF(sx + 5.0, mid_y), QPointF(sx + 2.0, mid_y + 3.0))
                if box.width() >= 120 and box.height() >= 60:
                    fm = QFontMetrics(painter.font())
                    left_text = self._before_label if has_comp else self._compare_loading_label
                    left_w = fm.horizontalAdvance(left_text) + 14.0
                    right_text = self._after_label
                    right_w = fm.horizontalAdvance(right_text) + 14.0
                    if sx - box.left() >= left_w + 14.0:
                        self._draw_pill(painter, box.left() + 10.0, box.top() + 10.0, left_text, accent=False)
                    if box.right() - sx >= right_w + 14.0:
                        self._draw_pill(
                            painter,
                            max(box.left() + 10.0, box.right() - right_w - 10.0),
                            box.top() + 10.0,
                            right_text,
                            accent=True,
                        )
                painter.restore()
        else:
            painter.save()
            painter.translate(ox, oy)
            painter.scale(scale, scale)
            self._paint_primary_stack(painter)
            self._paint_primary_overlays(painter)
            painter.restore()

        self._paint_coach_roi(painter, ox, oy, scale)
        painter.setClipping(False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor("#79afff" if self.hasFocus() else "#303030"))
        painter.drawRect(0, 0, w - 1, h - 1)

    def _paint_coach_roi(self, painter: QPainter, ox: float, oy: float, scale: float) -> None:
        if self._hold_before or self._message or not all(self.full_size):
            return
        roi = self._active_roi_preview()
        if roi is None:
            return
        box = self.photo_viewport_rect()
        if box.isEmpty():
            return
        left, top, right, bottom = roi
        fw, fh = self.full_size
        rx0 = ox + left * fw * scale
        ry0 = oy + top * fh * scale
        rx1 = ox + right * fw * scale
        ry1 = oy + bottom * fh * scale
        rw = max(2.0, rx1 - rx0)
        rh = max(2.0, ry1 - ry0)
        rect = QRectF(rx0, ry0, rw, rh)

        painter.save()
        painter.setClipRect(box)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(rect, QColor(80, 225, 255, 24))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(12, 16, 22, 210), 3.0))
        painter.drawRect(rect)
        painter.setPen(QPen(QColor(80, 225, 255, 242), 1.5))
        painter.drawRect(rect)

        tick = min(8.0, rw * 0.25, rh * 0.25)
        if tick >= 3.0:
            painter.setPen(QPen(QColor(210, 246, 255, 248), 2.0))
            for cx, cy, sx_sign, sy_sign in (
                (rect.left(), rect.top(), 1.0, 1.0),
                (rect.right(), rect.top(), -1.0, 1.0),
                (rect.left(), rect.bottom(), 1.0, -1.0),
                (rect.right(), rect.bottom(), -1.0, -1.0),
            ):
                painter.drawLine(QPointF(cx, cy), QPointF(cx + sx_sign * tick, cy))
                painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy_sign * tick))

        if box.width() >= 96.0 and box.height() >= 48.0:
            pct_w = max(1, round((right - left) * 100))
            pct_h = max(1, round((bottom - top) * 100))
            pill = f"{self._coach_roi_label} · {pct_w}%×{pct_h}%"
            fm = QFontMetrics(painter.font())
            pill_w = fm.horizontalAdvance(pill) + 14.0
            pill_h = fm.height() + 6.0
            if box.width() >= pill_w + 8.0 and box.height() >= pill_h + 8.0:
                px = max(box.left() + 4.0, min(box.right() - pill_w - 4.0, rect.left()))
                py = rect.top() - pill_h - 4.0
                if py < box.top() + 4.0:
                    py = min(box.bottom() - pill_h - 4.0, rect.top() + 4.0)
                self._draw_pill(painter, px, py, pill, accent=True)
        painter.restore()

    def clear_overlay(self):
        self._overlay=QImage()
        self.update()

    def accept_overlay(self,frame):
        self.clear_overlay()
        if frame is not None:
            pixels,rect=frame
            h,w,_=pixels.shape
            self._overlay=QImage(pixels.data,w,h,pixels.strides[0],QImage.Format.Format_RGBA8888).copy()
            self._overlay_rect=rect
            self._enforce_combined_display_budget(protect_primary=True)
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._changed()

    def event(self, event):
        if event.type() == QEvent.Type.DevicePixelRatioChange and hasattr(self, "full_size"):
            self._changed()
        return super().event(event)

    def _can_hold_before_from_widget(self, watched) -> bool:
        if self._message or not all(self.full_size) or not self.isEnabled():
            return False
        if QApplication.activeModalWidget() is not None:
            return False
        win = self.window()
        if isinstance(watched, QWidget):
            if watched.window() is not win:
                return False
        elif win is not None and win.windowHandle() is not watched:
            return False
        focus = QApplication.focusWidget()
        if focus is not None:
            if focus.window() is not win:
                return False
            if isinstance(focus, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)):
                return False
        return True

    def _release_hold_before(self) -> None:
        if self._hold_before_key or self._hold_before:
            self._hold_before_key = False
            self.set_hold_before(False)
            self.holdBeforeChanged.emit(False)

    def eventFilter(self, watched, event):
        try:
            kind = event.type()
            if kind == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Space:
                self._space = True
            elif (kind == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_Space
                  and not event.isAutoRepeat()):
                self._stop_pan()
            elif kind == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Backslash:
                if (
                    not event.isAutoRepeat()
                    and not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
                    and self._can_hold_before_from_widget(watched)
                ):
                    if not self._hold_before_key:
                        self._hold_before_key = True
                        self.set_hold_before(True)
                        self.holdBeforeChanged.emit(True)
                    return True
            elif (
                kind == QEvent.Type.KeyRelease
                and event.key() == Qt.Key.Key_Backslash
                and not event.isAutoRepeat()
            ):
                if self._hold_before_key:
                    self._release_hold_before()
                    return True
            elif kind == QEvent.Type.WindowDeactivate and watched is self.window():
                self._stop_pan()
                self._cancel_coach_roi_drag()
                self._release_hold_before()
        except RuntimeError:
            return False
        return False

    def showEvent(self, event):
        if not self._observing_keys:
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self)
                self._observing_keys = True
        super().showEvent(event)

    def hideEvent(self, event):
        if self._observing_keys:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            self._observing_keys = False
        self._stop_pan()
        self._cancel_coach_roi_drag()
        self._release_hold_before()
        self._clear_hover_sample()
        super().hideEvent(event)

    def closeEvent(self, event):
        if self._observing_keys:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            self._observing_keys = False
        self._stop_pan()
        self._cancel_coach_roi_drag()
        self._release_hold_before()
        self._clear_hover_sample()
        super().closeEvent(event)

    def leaveEvent(self, event):
        if self._hover_split:
            self._hover_split = False
            if self._drag is None and not self._dragging_split:
                self.setCursor(self._active_tool_cursor())
        self._clear_hover_sample()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y() or event.pixelDelta().y()
            self.zoom_at(1.25 ** (delta / 120), event.position())
            event.accept()
        else:
            event.ignore()

    def mouseDoubleClickEvent(self, event):
        if (
            self._hold_before
            or self.picking_neutral
            or self.selecting_coach_roi
            or (self.spot_layer is not None and self.spot_layer.is_active())
        ):
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._hit_split_divider(event.position()):
                self.set_split_ratio(0.5)
                event.accept()
                return
            if self.fit_mode:
                self.actual_size(event.position())
            else:
                self.fit()
            event.accept()

    def _update_split_from_pos(self, pos: QPointF) -> None:
        box = self.photo_viewport_rect()
        if box.width() > 1.0:
            self.set_split_ratio((pos.x() - box.left()) / box.width())

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self._space and event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        elif self._hold_before:
            event.accept()
        elif (
            self._compare_mode == "split"
            and event.button() == Qt.MouseButton.LeftButton
            and self._hit_split_divider(event.position())
        ):
            self._dragging_split = True
            self._hover_split = True
            self.setCursor(Qt.CursorShape.SplitHCursor)
            self._update_split_from_pos(event.position())
            event.accept()
        elif self.picking_neutral and event.button() == Qt.MouseButton.LeftButton:
            point = self.source_at(event.position())
            if 0 <= point[0] < self.full_size[0] and 0 <= point[1] < self.full_size[1]:
                self.set_neutral_picker(False)
                self.neutralPicked.emit(point)
            event.accept()
        elif self.selecting_coach_roi and event.button() == Qt.MouseButton.LeftButton:
            point = self.source_at(event.position())
            if 0 <= point[0] <= self.full_size[0] and 0 <= point[1] <= self.full_size[1]:
                norm = self._normalized_preview_point(event.position())
                if norm is not None:
                    self._roi_drag_origin = norm
                    self._roi_drag_current = norm
                    self.update()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._hover_pos = event.position()
        if self._drag is not None:
            delta = event.position() - self._drag
            self._drag = event.position()
            self.pan(delta.x(), delta.y())
            self._update_hover_sample()
            event.accept()
            return
        if self._dragging_split:
            self._update_split_from_pos(event.position())
            self._update_hover_sample()
            event.accept()
            return
        if self._roi_drag_origin is not None:
            norm = self._normalized_preview_point(event.position())
            if norm is not None:
                self._roi_drag_current = norm
                self.update()
            self._update_hover_sample()
            event.accept()
            return
        if self._compare_mode == "split" and not self._hold_before:
            hit = self._hit_split_divider(event.position())
            if hit != self._hover_split:
                self._hover_split = hit
                self.setCursor(self._active_tool_cursor())
                self.update()
        elif self._hover_split:
            self._hover_split = False
            self.setCursor(self._active_tool_cursor())
        self._update_hover_sample()

    def _active_tool_cursor(self):
        if self._space:
            return Qt.CursorShape.OpenHandCursor
        if self._hold_before:
            return Qt.CursorShape.ArrowCursor
        if self._dragging_split or (self._compare_mode == "split" and self._hover_split):
            return Qt.CursorShape.SplitHCursor
        if self.picking_neutral or self.selecting_coach_roi or (self.spot_layer is not None and self.spot_layer.is_active()):
            return Qt.CursorShape.CrossCursor
        return Qt.CursorShape.ArrowCursor

    def mouseReleaseEvent(self, event):
        self._drag = None
        hover_changed = False
        if self._dragging_split:
            self._dragging_split = False
            next_hover = self._hit_split_divider(event.position())
            hover_changed = next_hover != self._hover_split
            self._hover_split = next_hover
        if self._roi_drag_origin is not None and event.button() == Qt.MouseButton.LeftButton:
            norm = self._normalized_preview_point(event.position()) or self._roi_drag_current
            origin = self._roi_drag_origin
            self._roi_drag_origin = None
            self._roi_drag_current = None
            if norm is not None:
                left = round(min(origin[0], norm[0]), 4)
                top = round(min(origin[1], norm[1]), 4)
                right = round(max(origin[0], norm[0]), 4)
                bottom = round(max(origin[1], norm[1]), 4)
                if (right - left) >= MIN_COACH_ROI_SPAN and (bottom - top) >= MIN_COACH_ROI_SPAN:
                    self._coach_roi = (left, top, right, bottom)
                    self.set_coach_roi_mode(False)
                    self.coachRoiChanged.emit(self._coach_roi)
                else:
                    self.update()
            else:
                self.update()
        self.setCursor(self._active_tool_cursor())
        if hover_changed:
            self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._dragging_split:
            self._dragging_split = False
            self._hover_split = False
            self.setCursor(self._active_tool_cursor())
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and self._roi_drag_origin is not None:
            self._cancel_coach_roi_drag()
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and self.selecting_coach_roi:
            self.set_coach_roi_mode(False)
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and self.picking_neutral:
            self.set_neutral_picker(False)
            self.pickerCancelled.emit()
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and self._coach_roi is not None:
            self.clear_coach_roi()
            event.accept()
        elif event.key() == Qt.Key.Key_Space:
            self._space = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
        elif (
            event.key() == Qt.Key.Key_Backslash
            and not event.isAutoRepeat()
            and not (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier)
            and not self._message
            and all(self.full_size)
            and self.isEnabled()
            and QApplication.activeModalWidget() is None
        ):
            if not self._hold_before_key:
                self._hold_before_key = True
                self.set_hold_before(True)
                self.holdBeforeChanged.emit(True)
            event.accept()
        elif self._compare_mode == "split" and not self._hold_before and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            delta = -0.02 if event.key() == Qt.Key.Key_Left else 0.02
            self.set_split_ratio(self._split_ratio + delta)
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._stop_pan()
            event.accept()
        elif event.key() == Qt.Key.Key_Backslash and not event.isAutoRepeat() and self._hold_before_key:
            self._release_hold_before()
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def _stop_pan(self):
        self._space = False
        self._drag = None
        self.setCursor(self._active_tool_cursor())

    def set_neutral_picker(self, enabled):
        self.picking_neutral = bool(enabled)
        self._drag = None
        if enabled:
            self._dragging_split = False
            self._hover_split = False
            self.set_coach_roi_mode(False)
        self.setCursor(self._active_tool_cursor())

    def focusInEvent(self, event):
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._stop_pan()
        self._dragging_split = False
        self._cancel_coach_roi_drag()
        self._release_hold_before()
        self.update()
        super().focusOutEvent(event)
