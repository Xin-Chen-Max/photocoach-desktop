"""Scrollable editing controls. Sliders remain the single source of input."""
import re
from decimal import Decimal

from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QLineEdit, QSlider, QStyle, QStyleOptionSlider


# A neutral backdrop around the photograph, with hue reserved for color axes.
_TRACKS = {
    "exposure_ev": ("#67717b", "#949da6", "#eef1f5"),
    "contrast": ("#848b94", "#a3abb3", "#e0e6ef"),
    "highlights": ("#727c87", "#aeb8c3", "#f7f8fa"),
    "shadows": ("#66717e", "#798694", "#a3afbc"),
    "whites": ("#87919e", "#c6cdd5", "#ffffff"),
    "blacks": ("#666f7c", "#6c7784", "#8793a0"),
    "warmth": ("#77b6ff", "#a6a6a3", "#f5b96b"),
    "tint": ("#6cc090", "#a6a6a3", "#e897cb"),
    "vibrance": ("#66717e", "#7797b4", "#86b8ef"),
    "saturation": ("#9099a5", "#9e99b7", "#dc8eaf"),
    "grading.hue": ("#ed8884", "#e8cf65", "#82c988", "#79cbd1", "#8197ef", "#d690dc", "#ed8884"),
    "lens.ca_red": ("#7ad2d8", "#a1a9b5", "#e78f87"),
    "lens.ca_blue": ("#e3ca77", "#a1a9b5", "#85aaff"),
}


class EditComboBox(QComboBox):
    """Closed editor selectors must let the sidebar scroll without changing the edit."""
    def wheelEvent(self, event):
        event.ignore()


class EditSlider(QSlider):
    doubleClicked = Signal()
    precisionRequested = Signal()
    dragCancelled = Signal(int)
    parameter = None
    default_tick = 0
    track_colors = None
    _STEP_KEYS = (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
                  Qt.Key.Key_PageUp, Qt.Key.Key_PageDown)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._held_key = None
        self._press_tick = self.value()
        self._track_press = None
        self._drag_from_track = False
        self._page = QTimer(self)
        self._page.setSingleShot(True)
        self._page.setTimerType(Qt.TimerType.PreciseTimer)
        self._page.timeout.connect(self._apply_page)
        self.sliderPressed.connect(self._remember_tick)
        self.valueChanged.connect(self._drop_page)
        self.actionTriggered.connect(self._begin_key_step)

    def _begin_key_step(self):
        # Qt has computed the next position but has not emitted valueChanged.
        # At a limit there is no edit, so even Before view stays untouched.
        target = self.sliderPosition()
        if self._held_key is not None and not self.isSliderDown() and target != self.value():
            self.setSliderDown(True)
            # Starting a gesture refreshes masks and spots from the old edit.
            # Keep Qt's proposed first step across that refresh.
            if self.isSliderDown() and self.sliderPosition() != target:
                self.setSliderPosition(target)

    def _finish_key_step(self):
        if self._held_key is not None:
            self._held_key = None
            self.setSliderDown(False)

    def release_drag(self) -> None:
        """Disarm an active press/drag without emitting sliderReleased."""
        self._drop_page()
        self._held_key = None
        self._drag_from_track = False
        if self.isSliderDown():
            with QSignalBlocker(self):
                self.setSliderDown(False)

    def _remember_tick(self):
        self._press_tick = self.value()

    def _drop_page(self):
        self._page.stop()
        self._track_press = None

    def _apply_page(self):
        if self._track_press is not None:
            _, action, _ = self._track_press
            self._drop_page()
            if self.isEnabled() and self.isVisible():
                self.triggerAction(action)

    def _handle(self, option):
        self.initStyleOption(option)
        return self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self,
        )

    def mousePressEvent(self, event):
        self._finish_key_step()
        self._apply_page()
        self._drag_from_track = False
        if event.button() == Qt.MouseButton.LeftButton:
            option = QStyleOptionSlider()
            handle = self._handle(option)
            pos = event.position().toPoint()
            if not handle.contains(pos):
                # Qt normally writes a page step on the first press of a double
                # click. Wait only for an isolated groove click, never a drag.
                add = (pos.x() > handle.center().x()) != option.upsideDown
                action = self.SliderAction.SliderPageStepAdd if add else self.SliderAction.SliderPageStepSub
                self._track_press = (pos, action, event.timestamp())
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            if self._track_press is not None:
                point = event.position().toPoint()
                if (point - self._track_press[0]).manhattanLength() < QApplication.startDragDistance():
                    event.accept()
                    return
                self._drop_page()
                self._drag_from_track = True
                self.setSliderDown(True)
            if not self.isSliderDown():
                # A canceled or defocused thumb can still receive moves until
                # the button is physically released. Do not reopen the edit.
                event.accept()
                return
            if self._drag_from_track:
                option = QStyleOptionSlider()
                handle = self._handle(option)
                self.setSliderPosition(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), round(event.position().x() - handle.width() / 2),
                    self.width() - handle.width(), option.upsideDown,
                ))
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._track_press is not None:
            # A deliberate pause before dragging must never commit a page step.
            elapsed = max(0, event.timestamp() - self._track_press[2])
            wait = QApplication.doubleClickInterval() - elapsed
            if wait > 0:
                self._page.start(wait)
            else:
                self._apply_page()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drag_from_track:
            self._drag_from_track = False
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def focusOutEvent(self, event):
        self._apply_page()
        self._held_key = None
        self.setSliderDown(False)
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self._drop_page()
        self._finish_key_step()
        super().hideEvent(event)

    def event(self, event):
        # A shortcut such as Save or Undo can bypass keyPressEvent altogether.
        if event.type() == QEvent.Type.ShortcutOverride and event.key() != Qt.Key.Key_Escape:
            self._apply_page()
            if event.key() != self._held_key and not event.isAutoRepeat():
                self._finish_key_step()
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and (
                self.isSliderDown() or self._track_press is not None or self._held_key is not None):
            self._held_key = None
            self._drop_page()
            if self.isSliderDown():
                self.dragCancelled.emit(self._press_tick)
                self.setSliderDown(False)
            event.accept()
            return
        self._apply_page()
        if self.parameter and event.key() in self._STEP_KEYS:
            if event.isAutoRepeat() and event.key() != self._held_key:
                # A canceled or defocused key can repeat until physical release.
                event.accept()
                return
            if not self.isSliderDown():
                self._held_key = event.key()
        if (self.parameter and not event.modifiers()
                and event.key() in (Qt.Key.Key_F2, Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            self.precisionRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == self._held_key:
            if not event.isAutoRepeat():
                self._finish_key_step()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def paintEvent(self, event):
        if self.parameter is None:
            super().paintEvent(event)
            return
        # Follow the real Qt handle's hit target, including at fractional DPI.
        option = QStyleOptionSlider()
        handle = self._handle(option)
        start = handle.width() / 2
        end = self.width() - start
        if end <= start:
            return
        x, y = handle.x() + start, self.height() / 2
        # The neutral position is the reset value, not always the center.
        origin = start + QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), self.default_tick, self.width() - handle.width(), option.upsideDown,
        )
        ramp = QLinearGradient(end if option.upsideDown else start, y,
                               start if option.upsideDown else end, y)
        colors = self.track_colors or _TRACKS.get(self.parameter.removeprefix("local."), ("#697784", "#8795a3"))
        for stop, color in enumerate(colors):
            ramp.setColorAt(stop / (len(colors) - 1), QColor(color))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ramp)
        painter.drawRoundedRect(QRectF(start, y - 2, end - start, 4), 2, 2)
        if abs(x - origin) > 0.5:
            if self.parameter != "grading.hue" and not self.track_colors:
                painter.fillRect(QRectF(min(origin, x), y - 2, abs(x - origin), 4), QColor("#78b5ff"))
            painter.fillRect(QRectF(origin - 0.75, y - 5, 1.5, 10), QColor("#e0ebf8"))
        center = QPointF(x, y)
        active = self.isSliderDown() or self.hasFocus()
        painter.setBrush(QColor("#97caff" if active or self.underMouse() else "#e1e9f4"))
        painter.setPen(QPen(QColor("#182330"), 1.5))
        painter.drawEllipse(center, 6.5, 6.5)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#79afff"), 1.5))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 4, 4)
        painter.end()

    def wheelEvent(self, event):
        # Drag or use arrow keys to edit. Ignore so Qt bubbles to the scroll area.
        event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drop_page()
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class SliderValueEdit(QLineEdit):
    """Enter the displayed units. Only confirmed, representable ticks reach the slider."""
    editingChanged = Signal(bool)
    hintChanged = Signal(str)

    def __init__(self, slider: EditSlider, parameter: str, *, decimals: int, default_tick: int, unit: str):
        super().__init__()
        self.slider = slider
        slider.parameter = parameter
        slider.default_tick = default_tick
        self.decimals = decimals
        self.scale = 10 ** decimals
        self.unit = unit
        slider.precisionRequested.connect(self.begin_edit)
        self._display = ""
        self._editing = False
        self._first_click = False
        self.setObjectName("sliderValue")
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setFixedWidth(80)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setAcceptDrops(False)
        self.textEdited.connect(self._clear_error)

    def refresh_language(self, name):
        from .i18n import tr
        from .platform_support import is_macos
        self.setAccessibleName(name)
        low, high = self.slider.minimum() / self.scale, self.slider.maximum() / self.scale
        self._range = f"{low:g} … {high:g}{self.unit}"
        self._precision = (
            tr("Whole numbers", "请输入整数"),
            tr("Max 1 decimal", "最多一位小数"),
            tr("Max 2 decimals", "最多两位小数"),
        )[self.decimals]
        if is_macos():
            self._hint = tr(f"{self._range}   Return", f"{self._range}   回车")
            self._help = self._range + " · " + tr(
                "Hold an arrow key to adjust. Esc cancels. Click the value or press Return or F2 to type. "
                "Return confirms. Esc or leaving the field cancels. ",
                "按住方向键微调，Esc 取消。点击数值或选中滑杆按 Return 或 F2 输入。回车确认，Esc 或移开焦点取消。",
            ) + self._precision
        else:
            self._hint = tr(f"{self._range}   Enter", f"{self._range}   回车")
            self._help = self._range + " · " + tr(
                "Hold an arrow key to adjust. Esc cancels. Click the value or press F2 to type. "
                "Enter confirms. Esc or leaving the field cancels. ",
                "按住方向键微调，Esc 取消。点击数值或选中滑杆按 F2 输入。回车确认，Esc 或移开焦点取消。",
            ) + self._precision
        self.setToolTip(self._help)
        self.setAccessibleDescription(self._help)
        self.slider.setAccessibleDescription(self._help)
        self.hintChanged.emit(self._hint)

    def set_display(self, text):
        self.slider._drop_page()
        self._display = text
        if self._editing:
            # An external undo, file change or control sync supersedes this draft.
            self._end_edit()
        if self.text() != text:
            self.setText(text)

    def begin_edit(self):
        if self.slider.isEnabled():
            self.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.selectAll()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._editing = True
        self._first_click = event.reason() == Qt.FocusReason.MouseFocusReason
        self.setText(f"{self.slider.value() / self.scale:.{self.decimals}f}")
        self.selectAll()
        self.editingChanged.emit(True)

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if self._first_click and event.button() == Qt.MouseButton.LeftButton:
            self.selectAll()
        self._first_click = False

    def _clear_error(self):
        if self.property("invalid"):
            self.setProperty("invalid", False)
            self.style().polish(self)
            self.setAccessibleDescription(self._help)
            self.hintChanged.emit(self._hint)

    def _end_edit(self):
        self._editing = False
        self._clear_error()
        self.setText(self._display)
        self.editingChanged.emit(False)
        if self.hasFocus():
            self.slider.setFocus(Qt.FocusReason.OtherFocusReason)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if self._editing:
            self._end_edit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._end_edit()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            from .i18n import tr
            event.accept()
            raw = self.text().strip().replace(",", ".").replace("−", "-")
            if self.unit:
                raw = raw.removesuffix(self.unit.strip()).strip()
            if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", raw):
                hint = tr("Enter a number", "请输入数字")
            elif len(raw.partition(".")[2]) > self.decimals:
                hint = self._precision
            else:
                value = Decimal(raw) * self.scale
                if self.slider.minimum() <= value <= self.slider.maximum() and self.slider.isEnabled():
                    self._end_edit()
                    self.slider.setValue(int(value))
                    return
                hint = tr(f"Range {self._range}", f"范围 {self._range}")
            self.setProperty("invalid", True)
            self.style().polish(self)
            self.setAccessibleDescription(hint)
            self.hintChanged.emit(hint)
            self.selectAll()
            return
        super().keyPressEvent(event)


class DraftGainSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()
