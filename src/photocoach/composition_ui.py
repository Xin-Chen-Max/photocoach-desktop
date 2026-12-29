"""Local crop drafts; only Apply commits to the editor's state manager."""
from dataclasses import replace
import math
from PySide6.QtCore import Qt, Signal, QObject, QRunnable, QThreadPool, QTimer, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QDoubleSpinBox,
    QPushButton,
    QDialogButtonBox,
    QSizePolicy,
)
from .composition import Composition, canvas_size, output_size
from .adjustments import render_photo
from .i18n import get_language
from .platform_support import native_shortcut_text
from .imaging import quantize_srgb
from .preview_view import display_image

CROP_NUDGE_STEP = 0.01
CROP_FINE_STEP = 0.002
_MIN_CROP_SPAN = 0.02


def _stabilize_crop(l: float, t: float, r: float, b: float) -> tuple[float, float, float, float]:
    """Clamp and round crop bounds to 12 decimals while preserving >= 0.02 span against float roundoff."""
    cl = round(max(0.0, min(1.0, l)), 12)
    ct = round(max(0.0, min(1.0, t)), 12)
    cr = round(max(0.0, min(1.0, r)), 12)
    cb = round(max(0.0, min(1.0, b)), 12)
    if cr - cl < _MIN_CROP_SPAN:
        if cl + _MIN_CROP_SPAN <= 1.0:
            cr = round(min(1.0, cl + _MIN_CROP_SPAN), 12)
            if cr - cl < _MIN_CROP_SPAN:
                cr = round(min(1.0, cl + _MIN_CROP_SPAN + 1e-12), 12)
        else:
            cl = round(max(0.0, cr - _MIN_CROP_SPAN), 12)
            if cr - cl < _MIN_CROP_SPAN:
                cl = round(max(0.0, cr - _MIN_CROP_SPAN - 1e-12), 12)
    if cb - ct < _MIN_CROP_SPAN:
        if ct + _MIN_CROP_SPAN <= 1.0:
            cb = round(min(1.0, ct + _MIN_CROP_SPAN), 12)
            if cb - ct < _MIN_CROP_SPAN:
                cb = round(min(1.0, ct + _MIN_CROP_SPAN + 1e-12), 12)
        else:
            ct = round(max(0.0, cb - _MIN_CROP_SPAN), 12)
            if cb - ct < _MIN_CROP_SPAN:
                ct = round(max(0.0, cb - _MIN_CROP_SPAN - 1e-12), 12)
    return (cl, ct, cr, cb)


def _set_tab_chain(widgets) -> None:
    """Enforce deterministic visual Tab order across a sequence of widgets."""
    ordered = [w for w in widgets if w is not None]
    for first, second in zip(ordered, ordered[1:]):
        QWidget.setTabOrder(first, second)


class CropCanvas(QWidget):
    cropChanged = Signal(object)

    def __init__(self):
        super().__init__()
        self.setObjectName("cropCanvas")
        self.setMinimumSize(240, 100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Crop and straighten canvas")
        self.image = None
        self.crop = (0., 0., 1., 1.)
        self.aspect = None  # normalized width / height
        self._drag = None
        self.setMouseTracking(True)

    def image_rect(self):
        if self.image is None or self.image.width() <= 0 or self.image.height() <= 0:
            return QRectF()
        avail_w = max(1, self.width() - 24)
        avail_h = max(1, self.height() - 24)
        scale = min(avail_w / self.image.width(), avail_h / self.image.height())
        w, h = self.image.width() * scale, self.image.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def set_crop(self, crop):
        self.crop = tuple(crop)
        self.update()
        self.cropChanged.emit(self.crop)

    def crop_rect(self):
        box = self.image_rect()
        l, t, r, b = self.crop
        return QRectF(box.left()+l*box.width(), box.top()+t*box.height(),
                      (r-l)*box.width(), (b-t)*box.height())

    def nudge_crop(self, dx: float, dy: float) -> bool:
        """Pan the normalized crop box within [0, 1] bounds without changing its size."""
        if self.image is None or not self.isEnabled():
            return False
        if (
            isinstance(dx, bool)
            or isinstance(dy, bool)
            or not isinstance(dx, (int, float))
            or not isinstance(dy, (int, float))
            or not math.isfinite(dx)
            or not math.isfinite(dy)
        ):
            return False
        l, t, r, b = self.crop
        dx = max(-l, min(1.0 - r, float(dx)))
        dy = max(-t, min(1.0 - b, float(dy)))
        crop = _stabilize_crop(l + dx, t + dy, r + dx, b + dy)
        try:
            Composition(crop)
        except ValueError:
            return False
        if crop == self.crop:
            return False
        self.set_crop(crop)
        return True

    def resize_crop(self, dw: float, dh: float, *, uniform: bool = False) -> bool:
        """Resize the normalized crop box around its center while honoring aspect and bounds."""
        if self.image is None or not self.isEnabled():
            return False
        if (
            isinstance(dw, bool)
            or isinstance(dh, bool)
            or not isinstance(dw, (int, float))
            or not isinstance(dh, (int, float))
            or not math.isfinite(dw)
            or not math.isfinite(dh)
        ):
            return False
        dw = float(dw)
        dh = float(dh)
        l, t, r, b = self.crop
        w, h = r - l, b - t
        cx, cy = (l + r) / 2.0, (t + b) / 2.0
        if self.aspect is not None:
            aspect = self.aspect
            if (
                isinstance(aspect, bool)
                or not isinstance(aspect, (int, float))
                or not math.isfinite(aspect)
                or aspect <= 0.0
            ):
                return False
            aspect = float(aspect)
            min_w = max(_MIN_CROP_SPAN, _MIN_CROP_SPAN * aspect)
            max_w = min(1.0, aspect)
            if min_w > max_w:
                return False
            ds = dw if dw != 0.0 else dh
            shrinking = (ds < 0.0) if uniform else (dw < 0.0 or dh < 0.0)
            if uniform:
                target_w = (w + ds) if aspect >= 1.0 else ((h + ds) * aspect)
            elif dw != 0.0:
                target_w = w + dw
            else:
                target_w = (h + dh) * aspect
            new_w = max(min_w, min(max_w, target_w))
            if shrinking and new_w > w + 1e-12:
                return False
            new_h = new_w / aspect
        elif uniform:
            ds = dw if dw != 0.0 else dh
            cur_aspect = w / max(h, 1e-12)
            min_w = max(_MIN_CROP_SPAN, _MIN_CROP_SPAN * cur_aspect)
            max_w = min(1.0, cur_aspect)
            if min_w <= max_w:
                target_w = (w + ds) if cur_aspect >= 1.0 else ((h + ds) * cur_aspect)
                new_w = max(min_w, min(max_w, target_w))
                new_h = new_w / cur_aspect
            else:
                new_w = max(_MIN_CROP_SPAN, min(1.0, w + ds))
                new_h = max(_MIN_CROP_SPAN, min(1.0, h + ds))
            if ds < 0.0 and (new_w > w + 1e-12 or new_h > h + 1e-12):
                return False
        else:
            new_w = max(_MIN_CROP_SPAN, min(1.0, w + dw))
            new_h = max(_MIN_CROP_SPAN, min(1.0, h + dh))
        cx = max(new_w / 2.0, min(1.0 - new_w / 2.0, cx))
        cy = max(new_h / 2.0, min(1.0 - new_h / 2.0, cy))
        crop = _stabilize_crop(cx - new_w / 2.0, cy - new_h / 2.0, cx + new_w / 2.0, cy + new_h / 2.0)
        try:
            Composition(crop)
        except ValueError:
            return False
        if crop == self.crop:
            return False
        self.set_crop(crop)
        return True

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#202020"))
        if self.image is not None:
            box, crop = self.image_rect(), self.crop_rect()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(box, self.image)
            shade = QColor(0, 0, 0, 150)
            for rect in (QRectF(box.left(), box.top(), box.width(), crop.top()-box.top()),
                         QRectF(box.left(), crop.bottom(), box.width(), box.bottom()-crop.bottom()),
                         QRectF(box.left(), crop.top(), crop.left()-box.left(), crop.height()),
                         QRectF(crop.right(), crop.top(), box.right()-crop.right(), crop.height())):
                p.fillRect(rect, shade)
            p.setPen(QPen(QColor("#79afff"), 1))
            p.drawRect(crop)
            for fraction in (1/3, 2/3):
                p.drawLine(QPointF(crop.left()+crop.width()*fraction, crop.top()),
                           QPointF(crop.left()+crop.width()*fraction, crop.bottom()))
                p.drawLine(QPointF(crop.left(), crop.top()+crop.height()*fraction),
                           QPointF(crop.right(), crop.top()+crop.height()*fraction))
            for point in (crop.topLeft(), crop.topRight(), crop.bottomLeft(), crop.bottomRight()):
                p.fillRect(QRectF(point.x()-4, point.y()-4, 8, 8), QColor("#eeeeee"))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QColor("#79afff" if self.hasFocus() else "#383838"))
        p.drawRect(0, 0, max(0, self.width() - 1), max(0, self.height() - 1))

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.image is None or not self.isEnabled():
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        rect = self.crop_rect()
        points = (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight())
        corner = next((i for i, p in enumerate(points) if (p-event.position()).manhattanLength() <= 18), None)
        if corner is not None or rect.contains(event.position()):
            self._drag = (event.position(), self.crop, corner)
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag is None:
            if self.image is None or not self.isEnabled():
                self.unsetCursor()
                return
            rect = self.crop_rect()
            points = (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight())
            corner = next((i for i, p in enumerate(points) if (p-event.position()).manhattanLength() <= 18), None)
            if corner in (0, 3):
                self.setCursor(Qt.CursorShape.SizeFDiagCursor)
            elif corner in (1, 2):
                self.setCursor(Qt.CursorShape.SizeBDiagCursor)
            elif rect.contains(event.position()):
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        point, original, corner = self._drag
        box = self.image_rect()
        if box.width() <= 0 or box.height() <= 0:
            return
        dx, dy = (event.position().x()-point.x())/box.width(), (event.position().y()-point.y())/box.height()
        l, t, r, b = original
        if corner is None:
            dx, dy = max(-l, min(1-r, dx)), max(-t, min(1-b, dy))
            crop = _stabilize_crop(l+dx, t+dy, r+dx, b+dy)
        else:
            left, top = corner in (0, 2), corner in (0, 1)
            anchor_x, anchor_y = (r if left else l), (b if top else t)
            w = max(0.020001, min(anchor_x if left else 1-anchor_x, r-l + (-dx if left else dx)))
            h = max(0.020001, min(anchor_y if top else 1-anchor_y, b-t + (-dy if top else dy)))
            if self.aspect:
                max_w = min(anchor_x if left else 1-anchor_x,
                            (anchor_y if top else 1-anchor_y)*self.aspect)
                w = min(max_w, max(0.020001, 0.020001*self.aspect, min(w, h*self.aspect)))
                h = w/self.aspect
            crop = _stabilize_crop(
                anchor_x-w if left else anchor_x,
                anchor_y-h if top else anchor_y,
                anchor_x if left else anchor_x+w,
                anchor_y if top else anchor_y+h,
            )
        try:
            Composition(crop)
        except ValueError:
            return
        self.set_crop(crop)

    def mouseReleaseEvent(self, event):
        self._drag = None

    def leaveEvent(self, event):
        if self._drag is None:
            self.unsetCursor()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        if self._drag is not None:
            original = self._drag[1]
            self._drag = None
            self.set_crop(original)
        self.unsetCursor()
        self.update()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self._drag is not None:
                original = self._drag[1]
                self._drag = None
                self.set_crop(original)
                event.accept()
                return
            event.ignore()
            return
        if self.image is None or not self.isEnabled():
            super().keyPressEvent(event)
            return
        if self._drag is not None:
            event.accept()
            return
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.AltModifier:
            super().keyPressEvent(event)
            return
        has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        step = CROP_FINE_STEP if has_shift else CROP_NUDGE_STEP
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            if has_ctrl:
                dw = step if key == Qt.Key.Key_Right else (-step if key == Qt.Key.Key_Left else 0.0)
                dh = step if key == Qt.Key.Key_Up else (-step if key == Qt.Key.Key_Down else 0.0)
                self.resize_crop(dw, dh)
            else:
                dx = step if key == Qt.Key.Key_Right else (-step if key == Qt.Key.Key_Left else 0.0)
                dy = step if key == Qt.Key.Key_Down else (-step if key == Qt.Key.Key_Up else 0.0)
                self.nudge_crop(dx, dy)
            event.accept()
            return
        if not has_ctrl and key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            delta = CROP_FINE_STEP if has_shift else CROP_NUDGE_STEP
            self.resize_crop(delta, delta, uniform=True)
            event.accept()
            return
        if not has_ctrl and key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            is_fine = key == Qt.Key.Key_Underscore or has_shift
            delta = CROP_FINE_STEP if is_fine else CROP_NUDGE_STEP
            self.resize_crop(-delta, -delta, uniform=True)
            event.accept()
            return
        super().keyPressEvent(event)


class _Signals(QObject):
    ready = Signal(object, object)


class _Render(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.ready.emit(self.function(), None)
        except Exception as error:
            self.signals.ready.emit(None, str(error))


class CompositionDialog(QDialog):
    def __init__(self, parent, linear, source_size, values, *, lang: str | None = None):
        super().__init__(parent)
        self.setObjectName("compositionDialog")
        self._lang = "zh" if str(lang if lang is not None else get_language()).lower().startswith("zh") else "en"
        self.linear, self.source_size, self.values = linear, source_size, values
        self._worker = None
        self._generation = 0
        self._closing_result = None
        self._rendered_angle = None
        self._last_error: str | None = None
        self._focus_canvas_on_first_ready = True
        self._user_interacted_before_ready = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self.instruction_label = QLabel()
        self.instruction_label.setProperty("secondary", True)
        self.instruction_label.setTextFormat(Qt.TextFormat.PlainText)
        self.instruction_label.setWordWrap(True)
        layout.addWidget(self.instruction_label)

        self.canvas = CropCanvas()
        self.canvas.crop = values.composition.crop
        layout.addWidget(self.canvas, 1)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.aspect_label = QLabel()
        self.aspect_label.setTextFormat(Qt.TextFormat.PlainText)
        self.ratio = QComboBox()
        self.ratio.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ratio.setMinimumContentsLength(6)
        self.ratio.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for name, ratio in (("Free", None), ("Original", source_size[0]/source_size[1]),
                            ("3:2", 3/2), ("4:3", 4/3), ("1:1", 1.), ("16:9", 16/9),
                            ("2:3", 2/3), ("3:4", 3/4), ("9:16", 9/16)):
            self.ratio.addItem(name, ratio)
        self.angle_label = QLabel()
        self.angle_label.setTextFormat(Qt.TextFormat.PlainText)
        self.angle = QDoubleSpinBox()
        self.angle.setRange(-15, 15)
        self.angle.setDecimals(2)
        self.angle.setSingleStep(.1)
        self.angle.setSuffix("°")
        self.angle.setMinimumWidth(78)
        self.angle.setValue(values.composition.angle)
        self.angle.setKeyboardTracking(False)
        for widget in (self.aspect_label, self.ratio, self.angle_label, self.angle):
            row.addWidget(widget)
        layout.addLayout(row)

        self.info = QLabel()
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.note_label = QLabel()
        self.note_label.setProperty("secondary", True)
        self.note_label.setTextFormat(Qt.TextFormat.PlainText)
        self.note_label.setWordWrap(True)
        layout.addWidget(self.note_label)

        self.button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel)
        self.apply_button = self.button_box.button(QDialogButtonBox.StandardButton.Apply)
        self.cancel_button = self.button_box.button(QDialogButtonBox.StandardButton.Cancel)
        if self.apply_button is not None:
            self.apply_button.setObjectName("exportAction")
            self.apply_button.setAutoDefault(False)
            self.apply_button.setDefault(False)
            self.apply_button.clicked.connect(lambda: self.done(QDialog.DialogCode.Accepted))
        if self.cancel_button is not None:
            self.cancel_button.setAutoDefault(False)
            self.cancel_button.setDefault(False)
        self.button_box.rejected.connect(self.reject)
        self.reset_button = QPushButton("Reset crop and angle")
        self.reset_button.setAutoDefault(False)
        self.reset_button.setDefault(False)
        self.button_box.addButton(self.reset_button, QDialogButtonBox.ButtonRole.ResetRole)
        self.reset_button.clicked.connect(self.reset)
        layout.addWidget(self.button_box)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._start_render)
        self.angle.valueChanged.connect(self._schedule)
        self.ratio.currentIndexChanged.connect(self._aspect_changed)
        self.ratio.activated.connect(self._mark_user_interacted)
        self.angle.valueChanged.connect(self._mark_user_interacted)
        self.canvas.cropChanged.connect(self._update_info)

        self.set_language(self._lang)
        _set_tab_chain((
            self.canvas,
            self.ratio,
            self.angle,
            self.reset_button,
            self.cancel_button,
            self.apply_button,
        ))
        self._clamp_initial_size()
        self._schedule()

    def _mark_user_interacted(self, *_args) -> None:
        self._user_interacted_before_ready = True

    def _clamp_initial_size(self) -> None:
        parent = self.parentWidget()
        screen = parent.screen() if parent is not None and parent.screen() is not None else self.screen()
        if screen is None:
            screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        if available is not None and available.width() > 0 and available.height() > 0:
            min_w = min(360, available.width())
            min_h = min(320, available.height())
            self.setMinimumSize(min_w, min_h)
            target_w = min(900, max(min_w, available.width() - 40), available.width())
            target_h = min(680, max(min_h, available.height() - 60), available.height())
            self.resize(target_w, target_h)
        else:
            self.setMinimumSize(360, 320)
            self.resize(900, 680)

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        title = "裁剪与拉直" if zh else "Crop and straighten"
        self.setWindowTitle(title)
        self.setAccessibleName(title)
        self.instruction_label.setText(native_shortcut_text(
            "拖动角点缩放、拖动框内平移；聚焦画布后可用方向键平移、Ctrl+方向键调整大小、=/− 等比缩放（Shift 精细微调）。点击“应用”记为 1 步可撤销操作。"
            if zh
            else "Drag a corner to resize or drag inside to move. Focus the canvas to pan with Arrows, resize with Ctrl+Arrows, or scale with =/− (Shift: fine step). Apply makes one undoable edit."
        ))
        self.canvas.setAccessibleName("裁剪与拉直画布" if zh else "Crop and straighten canvas")
        self.canvas.setToolTip(native_shortcut_text(
            "拖动角点缩放，拖动框内平移。聚焦后：方向键平移，Ctrl+方向键缩放，=/− 等比缩放（按住 Shift 精细微调），Esc 取消当前拖动。"
            if zh
            else "Drag corners to resize or drag inside to move. When focused: Arrows pan, Ctrl+Arrows resize, =/− scale uniformly (Shift for fine step), Esc cancels active drag."
        ))
        self.aspect_label.setText("比例" if zh else "Aspect")
        self.ratio.setItemText(0, "自由" if zh else "Free")
        self.ratio.setItemText(1, "原始比例" if zh else "Original")
        self.ratio.setAccessibleName("裁剪宽高比" if zh else "Crop aspect ratio")
        self.ratio.setToolTip("锁定裁剪宽高比，或选择“自由”任意比例裁剪。" if zh else "Lock crop aspect ratio, or choose Free.")
        self.angle_label.setText("拉直" if zh else "Straighten")
        self.angle.setAccessibleName("拉直旋转角度" if zh else "Straighten angle")
        self.angle.setToolTip(
            "正值顺时针旋转。空角区域会自动裁齐。"
            if zh
            else "Positive rotates clockwise. Empty corners are trimmed automatically."
        )
        self.note_label.setText(
            "预览已按比例缩小 · 拉直会裁去边缘空角并重采样像素，原始 RAW 文件始终只读。"
            if zh
            else "Reduced preview · Straightening trims edges and resamples pixels. Originals stay untouched."
        )
        if self.apply_button is not None:
            self.apply_button.setText("应用" if zh else "Apply")
            self.apply_button.setAccessibleName("应用裁剪与拉直" if zh else "Apply crop and straighten")
            self.apply_button.setToolTip("提交当前裁剪与拉直修改（记为 1 步可撤销操作）。" if zh else "Apply crop and straighten edits (one Undo step).")
        if self.cancel_button is not None:
            self.cancel_button.setText("取消" if zh else "Cancel")
            self.cancel_button.setAccessibleName("取消裁剪与拉直" if zh else "Cancel crop and straighten")
            self.cancel_button.setToolTip("放弃未提交的裁剪草稿并关闭窗口。" if zh else "Discard draft changes and close.")
        self.reset_button.setText("重置裁剪与角度" if zh else "Reset crop and angle")
        self.reset_button.setAccessibleName("重置裁剪与拉直角度" if zh else "Reset crop and angle")
        self.reset_button.setToolTip("在草稿窗口中恢复全图裁剪与 0° 角度。" if zh else "Restore full frame and 0° angle in this draft.")
        self._update_info()

    @property
    def composition(self):
        return Composition(self.canvas.crop, self.angle.value())

    def _aspect_changed(self):
        ratio = self.ratio.currentData()
        cw, ch = canvas_size(self.source_size, self.angle.value())
        if ratio is None:
            self.canvas.aspect = None
            return
        aspect = ratio * ch / cw
        min_w = max(0.020001, 0.020001 * aspect)
        max_w = min(1.0, aspect)
        if not math.isfinite(aspect) or aspect <= 0.0 or min_w > max_w:
            self.canvas.aspect = None
            self.ratio.blockSignals(True)
            self.ratio.setCurrentIndex(0)
            self.ratio.blockSignals(False)
            return
        self.canvas.aspect = aspect
        l, t, r, b = self.canvas.crop
        cx, cy = (l + r) / 2, (t + b) / 2
        w = max(min_w, min(max_w, min(r - l, (b - t) * aspect)))
        h = w / aspect
        cx, cy = max(w / 2, min(1 - w / 2, cx)), max(h / 2, min(1 - h / 2, cy))
        crop = _stabilize_crop(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        try:
            Composition(crop)
        except ValueError:
            return
        self.canvas.set_crop(crop)

    def _update_info(self):
        zh = self._lang == "zh"
        if self._closing_result is not None:
            self.info.setText("正在等待当前预览完成后关闭…" if zh else "Waiting for preview render to finish…")
            return
        if self._last_error is not None:
            self.info.setText(f"预览生成失败：{self._last_error}" if zh else f"Preview failed: {self._last_error}")
            return
        w, h = output_size(self.source_size, self.composition)
        if self._rendered_angle == self.angle.value():
            self.info.setText(f"输出尺寸：{w} × {h} 像素" if zh else f"Output: {w} × {h} pixels")
        else:
            self.info.setText("正在更新裁剪与拉直预览…" if zh else "Updating composition preview…")

    def reset(self):
        self.ratio.setCurrentIndex(0)
        self.canvas.set_crop((0., 0., 1., 1.))
        if self.angle.value() != 0.0:
            self.angle.setValue(0.)
        elif not (self._rendered_angle == 0.0 and self._last_error is None and self._worker is None and not self.timer.isActive()):
            self._schedule()
        else:
            self._update_info()

    def _schedule(self):
        self._generation += 1
        self._last_error = None
        if self.apply_button is not None:
            self.apply_button.setEnabled(False)
        self.canvas.setEnabled(False)
        self._aspect_changed()
        self._update_info()
        self.timer.start()

    def _start_render(self):
        if self._worker is not None or self._closing_result is not None:
            return
        self.timer.stop()
        generation = self._generation
        angle = self.angle.value()
        values = replace(self.values, composition=Composition(angle=angle))
        worker = _Render(lambda: quantize_srgb(render_photo(self.linear, values,
                                  source_size=self.source_size, max_edge=1000)))
        self._worker = worker
        worker.signals.ready.connect(lambda pixels, error: self._ready(generation, angle, pixels, error))
        QThreadPool.globalInstance().start(worker)

    def _ready(self, generation, angle, pixels, error):
        self._worker = None
        if self._closing_result is not None:
            super().done(self._closing_result)
            return
        if generation != self._generation:
            self._start_render()
            return
        if error:
            self._last_error = str(error)
            self._update_info()
            return
        self._last_error = None
        self.canvas.image = display_image(pixels)
        self.canvas.setEnabled(True)
        self.canvas.update()
        self._rendered_angle = angle
        if self.apply_button is not None:
            self.apply_button.setEnabled(True)
        if self._focus_canvas_on_first_ready:
            self._focus_canvas_on_first_ready = False
            focus_w = self.focusWidget()
            if not self._user_interacted_before_ready and focus_w in (None, self, self.ratio):
                self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self._update_info()

    def done(self, result):
        if result == QDialog.DialogCode.Accepted and (self.apply_button is None or not self.apply_button.isEnabled()):
            return
        self.timer.stop()
        if self._worker is not None:
            self._closing_result = result
            self.setEnabled(False)
            self._update_info()
            return
        super().done(result)

    def closeEvent(self, event):
        event.ignore()
        self.reject()
