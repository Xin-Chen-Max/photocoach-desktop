"""Reusable editor sections, parameter readouts and optional precision entry."""
import re
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QToolButton, QSizePolicy

from .edit_controls import SliderValueEdit
from .ui_icons import label_icon


_SECTION_ICONS = {
    "Presets": "presets", "Light": "light", "Crop and straighten": "crop",
    "Lens corrections": "lens", "Detail": "detail", "Local adjustments": "mask",
    "Spot removal": "heal", "Color": "color", "Curve": "curve",
}


class _SectionToggle(QToolButton):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width() - 14, self.height() / 2)
        if self.isChecked():
            painter.rotate(90)
        pen = QPen(QColor("#b6d6ff" if self.isChecked() else "#a4afbd"), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(-2, -4), QPointF(2, 0))
        painter.drawLine(QPointF(2, 0), QPointF(-2, 4))
        painter.end()


class ToolSection(QWidget):
    def __init__(self, title, expanded=False):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.toggle = _SectionToggle()
        self.toggle.setObjectName("sectionToggle")
        self.toggle.setText(title)
        if title in _SECTION_ICONS:
            label_icon(self.toggle, _SECTION_ICONS[title], "#b4c5d8", size=17)
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.adjusted = QLabel()
        self.adjusted.setObjectName("sectionAdjusted")
        self.adjusted.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.adjusted.hide()
        status = QHBoxLayout(self.toggle)
        status.setContentsMargins(0, 0, 28, 0)
        status.addStretch()
        status.addWidget(self.adjusted)
        self.body = QWidget()
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(0, 2, 0, 6)
        self.content.setSpacing(4)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)
        self.toggle.toggled.connect(self.body.setVisible)
        self.set_expanded(expanded)

    def set_expanded(self, expanded=True):
        self.toggle.setChecked(expanded)
        self.body.setVisible(expanded)

    def set_adjusted(self, adjusted):
        from .i18n import tr
        text = tr("Adjusted", "已调整") if adjusted else ""
        if text != self.adjusted.text():
            self.adjusted.setText(text)
            self.adjusted.setVisible(adjusted)
            self.toggle.setAccessibleDescription(text)


_NEUTRAL_VALUES = {"0", "+0", "-0", "0.00", "+0.00", "-0.00", "+0.00 EV", "0.00 EV", "+0°", "0°", "1.00"}


class ParameterLabel(QWidget):
    """Keep the precision field in display units and reset positions in slider ticks."""
    def __init__(self, text="", *, slider=None, parameter=None, decimals=2, default_tick=0, unit=""):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 0)
        self.name = QLabel()
        self.name.setObjectName("paramName")
        row.addWidget(self.name, 1)
        if slider is None:
            self.value = QLabel()
            self.value.setObjectName("paramValue")
        else:
            self.value = SliderValueEdit(slider, parameter, decimals=decimals, default_tick=default_tick, unit=unit)
            self.limits = QLabel()
            self.limits.setObjectName("sliderLimits")
            self.limits.hide()
            row.addWidget(self.limits)
            self.value.editingChanged.connect(self._show_limits)
            self.value.hintChanged.connect(self._update_hint)
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.value.setMinimumWidth(64)
        row.addWidget(self.value)
        self.setText(text)

    def _update_hint(self, text):
        self.limits.setText(text)
        if not self.limits.isHidden():
            self._show_limits(True)

    def _show_limits(self, editing):
        # Reserve room for the range in the narrow sidebar. Keep the full
        # bilingual name for assistive technology and restore it on exit.
        title = self.value.accessibleName()
        needed = (self.name.fontMetrics().horizontalAdvance(title) + self.value.width()
                  + self.limits.sizeHint().width() + 2 * self.layout().spacing() + 3)
        if editing and needed > self.width() and not title.isascii():
            title = title.split(" ", 1)[0]
        self.name.setText(title)
        self.limits.setVisible(editing)

    def setText(self, text):
        from .i18n import translate_parameter_name
        self._text = text
        match = re.match(r"^(.*?)\s+([+−-]?\d.*)$", text)
        name_text = match[1] if match else text
        val_text = match[2] if match else ""
        title = translate_parameter_name(name_text)
        if isinstance(self.value, SliderValueEdit):
            self.value.set_display(val_text)
            if self.value.accessibleName() != title or not self.value.toolTip():
                self.value.refresh_language(title)
            # A controller can send a readout before synchronizing the thumb.
            # Compare it to this specific control's reset point (e.g. 0%, 50%,
            # 100% and 1.00 mean different things on different axes).
            number = re.match(r"[+−-]?\d+(?:\.\d+)?", val_text)
            is_neutral = not number or (
                float(number[0].replace("−", "-")) == self.value.slider.default_tick / self.value.scale
            )
        else:
            self.value.setText(val_text)
            is_neutral = self._readout_neutral(name_text, val_text)
        self.name.setText(title)
        style = "color:#cfd4da;font-weight:500;" if is_neutral else "color:#a8d1ff;font-weight:700;"
        if self.value.styleSheet() != style:
            self.value.setStyleSheet(style)
        self.setAccessibleName(text)

    @staticmethod
    def _readout_neutral(name_text, val_text):
        return (
            (val_text in _NEUTRAL_VALUES)
            or (name_text == "Saturation" and val_text in ("1.00", "0%"))
            or (name_text == "Brush size" and val_text == "6.0%")
            or (name_text == "Spot size" and val_text == "2.5%")
            or (name_text == "Opacity" and val_text == "100%")
            or (name_text in ("Feather", "Blend", "Brush feather") and val_text == "50%")
            or (name_text == "Luma min" and val_text == "0%")
            or (name_text == "Luma max" and val_text == "100%")
            or (name_text == "Range feather" and val_text == "15%")
        )

    def refresh_language(self):
        if hasattr(self, "_text"):
            self.setText(self._text)

    def text(self):
        return self._text
