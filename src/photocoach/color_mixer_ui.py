"""Compact Color Mixer; selection and expansion are window-local view choices."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QWidget, QVBoxLayout, QPushButton, QToolButton, QSizePolicy

from .color_mixer import ColorMixer, COLOR_NAMES, AXES, CENTERS
from .edit_controls import EditComboBox, EditSlider
from .i18n import tr
from .workspace_widgets import ParameterLabel


class ColorMixerEditor(QWidget):
    gestureStarted = Signal()
    gestureEnded = Signal()
    valuesChanged = Signal(object)
    resetRequested = Signal(object)

    def __init__(self):
        super().__init__()
        self.values = ColorMixer()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toggle = QToolButton()
        self.toggle.setObjectName("subsectionToggle")
        self.toggle.setText("Color Mixer")
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toggle.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(self.toggle)
        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 4, 0, 4)
        self.color = EditComboBox()
        self.band_names = COLOR_NAMES
        for name, center in zip(COLOR_NAMES, CENTERS):
            swatch = QPixmap(32, 32)
            swatch.setDevicePixelRatio(2)
            swatch.fill(Qt.GlobalColor.transparent)
            painter = QPainter(swatch)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor.fromHsl(round(float(center) * 360), 165, 155))
            painter.drawEllipse(2, 2, 12, 12)
            painter.end()
            self.color.addItem(QIcon(swatch), name)
        body.addWidget(self.color)
        self.sliders, self.labels = [], []
        axis_tips = {
            "hue": "Shift hue of the selected color band (-30° to +30°). Double-click to reset.",
            "saturation": "Adjust saturation of the selected color band (-100 to +100). Double-click to reset.",
            "lightness": "Adjust HSL lightness of the selected color band (-100 to +100). Double-click to reset.",
        }
        for axis, limit in zip(AXES, (30, 100, 100)):
            slider = EditSlider(Qt.Orientation.Horizontal)
            slider.setRange(-limit, limit)
            label = ParameterLabel(slider=slider, parameter=f"mixer.{axis}", decimals=0,
                                   unit="°" if axis == "hue" else "")
            slider.setAccessibleName(f"Color Mixer {axis.title()}")
            slider.setToolTip(axis_tips[axis])
            slider.sliderPressed.connect(self.gestureStarted)
            slider.sliderReleased.connect(self.gestureEnded)
            slider.valueChanged.connect(lambda value, index=len(self.sliders): self._change(index, value))
            slider.doubleClicked.connect(lambda index=len(self.sliders): self._reset_axis(index))
            self.labels.append(label)
            self.sliders.append(slider)
            body.addWidget(label)
            body.addWidget(slider)
        self.reset_color = QPushButton("Reset selected color")
        self.reset_all = QPushButton("Reset Color Mixer")
        self.reset_color.setProperty("compact", True)
        self.reset_all.setProperty("compact", True)
        # Separate rows remain readable in the existing narrow edit panel.
        body.addWidget(self.reset_color)
        body.addWidget(self.reset_all)
        self.reset_color.clicked.connect(self._reset_color)
        self.reset_all.clicked.connect(lambda: self.resetRequested.emit(ColorMixer()))
        self.toggle.setToolTip("Adjusts matching colors across the whole photo. Lightness affects the selected HSL band.")
        layout.addWidget(self.body)
        self.body.hide()
        self.toggle.toggled.connect(self._expand)
        self.color.currentIndexChanged.connect(self._select)
        self._set_band_tracks()
        self.set_values(self.values)

    def _set_band_tracks(self):
        # Show the selected color's ±30° neighborhood, saturation and lightness.
        hue = round(float(CENTERS[self.color.currentIndex()]) * 360)
        color = QColor.fromHsl(hue, 150, 155)
        self.sliders[0].track_colors = tuple(
            QColor.fromHsl((hue + delta) % 360, 165, 155) for delta in (-30, 0, 30)
        )
        self.sliders[1].track_colors = ("#989fa9", color, QColor.fromHsl(hue, 240, 155))
        self.sliders[2].track_colors = ("#596571", color, "#eef3fa")
        for slider in self.sliders:
            slider.update()

    def _expand(self, expanded):
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)

    def _select(self):
        self.gestureEnded.emit()
        self._set_band_tracks()
        self.set_values(self.values)

    def _change(self, axis, value):
        self.values = self.values.with_value(self.color.currentIndex(), axis, value)
        self.set_values(self.values)
        self.valuesChanged.emit(self.values)

    def _reset_axis(self, axis: int) -> None:
        slider = self.sliders[axis]
        if slider.isSliderDown():
            slider.setSliderDown(False)
            self.gestureEnded.emit()
        color_idx = self.color.currentIndex()
        if self.values.bands[color_idx][axis] != 0.0:
            self.resetRequested.emit(self.values.with_value(color_idx, axis, 0.0))

    def _reset_color(self):
        bands = list(self.values.bands)
        bands[self.color.currentIndex()] = (0., 0., 0.)
        self.resetRequested.emit(ColorMixer(bands))

    def set_values(self, values):
        self.values = values
        for index, (name, axes) in enumerate(zip(self.band_names, values.bands)):
            text = name + (tr(" · Adjusted", " · 已调整") if any(axes) else "")
            if self.color.itemText(index) != text:
                self.color.setItemText(index, text)
        band = values.bands[self.color.currentIndex()]
        for axis, slider, label, value in zip(AXES, self.sliders, self.labels, band):
            blocked = slider.blockSignals(True)
            slider.setValue(round(value))
            slider.blockSignals(blocked)
            unit = "°" if axis == "hue" else ""
            label.setText(f"{axis.title()}  {value:+g}{unit}")

    def locate(self, color=None):
        if color in tuple(name.lower() for name in COLOR_NAMES):
            self.color.setCurrentIndex(tuple(name.lower() for name in COLOR_NAMES).index(color))
        self.toggle.setChecked(True)
