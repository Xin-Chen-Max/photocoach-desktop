"""Manual lens controls; all image changes are delegated to the state manager."""
from dataclasses import replace
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton
from .edit_controls import EditSlider
from .workspace_widgets import ParameterLabel
from .lens import LensCorrections

_SLIDER_SPECS = (
    ("distortion", "Distortion", 100),
    ("vignetting_ev", "Vignetting", 200),
    ("ca_red", "CA Red/Cyan", 100),
    ("ca_blue", "CA Blue/Yellow", 100),
)
_TITLES = {name: title for name, title, _ in _SLIDER_SPECS}


class LensEditor(QWidget):
    gestureStarted = Signal()
    gestureEnded = Signal()
    valuesChanged = Signal(object)
    resetRequested = Signal(object)

    def __init__(self):
        super().__init__()
        self.values = LensCorrections()
        self._lang = "en"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.note = QLabel()
        self.note.setProperty("secondary", True)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.sliders, self.labels = {}, {}
        for name, title, limit in _SLIDER_SPECS:
            slider = EditSlider(Qt.Orientation.Horizontal)
            slider.setAccessibleName(title)
            slider.setRange(-limit, limit)
            ev = name == "vignetting_ev"
            label = ParameterLabel(slider=slider, parameter=f"lens.{name}",
                                   decimals=2 if ev else 0, unit=" EV" if ev else "")
            slider.sliderPressed.connect(self.gestureStarted)
            slider.sliderReleased.connect(self.gestureEnded)
            slider.valueChanged.connect(lambda value, name=name: self._change(name, value))
            slider.doubleClicked.connect(lambda name=name: self._reset_slider(name))
            self.sliders[name], self.labels[name] = slider, label
            layout.addWidget(label)
            layout.addWidget(slider)
        self.reset = QPushButton()
        self.reset.setProperty("compact", True)
        self.reset.clicked.connect(lambda: self.resetRequested.emit(LensCorrections()))
        layout.addWidget(self.reset)
        self.set_language("en")

    def _change(self, name, value):
        scaled = value / 100 if name == "vignetting_ev" else value
        self.set_values(replace(self.values, **{name: scaled}))
        self.valuesChanged.emit(self.values)

    def _reset_slider(self, name: str) -> None:
        if self.sliders[name].isSliderDown():
            self.sliders[name].setSliderDown(False)
            self.gestureEnded.emit()
        if getattr(self.values, name) != 0.0:
            self.resetRequested.emit(replace(self.values, **{name: 0.0}))

    def set_values(self, values):
        self.values = values
        for name, slider in self.sliders.items():
            value = getattr(values, name)
            blocked = slider.blockSignals(True)
            slider.setValue(round(value * 100 if name == "vignetting_ev" else value))
            slider.blockSignals(blocked)
            title = _TITLES[name]
            formatted = f"{value:+.2f} EV" if name == "vignetting_ev" else f"{value:+g}"
            self.labels[name].setText(f"{title}  {formatted}")

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        self.note.setText("手动畸变、暗角与横向色差校正" if zh else "Manual distortion, vignetting & lateral CA")
        self.note.setToolTip(
            "无自动镜头配置文件校正。畸变采用居中安全裁剪，横向色差按绿通道为基准径向缩放红/蓝通道。"
            if zh
            else "No lens profile or automatic calibration. Distortion trims edges with a centered safe scale; lateral CA radially scales Red/Blue channels relative to Green."
        )
        tooltips = (
            {
                "distortion": "负值：桶形畸变校正；正值：枕形畸变校正（应用后重置为适应窗口）。双击滑块归零。",
                "vignetting_ev": "线性光空间边角曝光补偿：正值提亮边角，负值压暗，保持当前缩放位置。双击滑块归零。",
                "ca_red": "横向红/青色差校正（±0.5% 径向缩放红通道）：消除高反差边缘红边或青边，请在 100% 边角查看。双击滑块归零。",
                "ca_blue": "横向蓝/黄色差校正（±0.5% 径向缩放蓝通道）：消除高反差边缘蓝紫边或黄边，请在 100% 边角查看。双击滑块归零。",
            }
            if zh
            else {
                "distortion": "Negative: barrel correction. Positive: pincushion correction. Resets the photo to Fit. Double-click to reset.",
                "vignetting_ev": "Corner exposure in linear light. Positive brightens corners; negative darkens. Preserves your viewing position. Double-click to reset.",
                "ca_red": "Lateral Red/Cyan fringe correction (±0.5% radial Red scaling relative to Green). Inspect high-contrast corners at 100%. Double-click to reset.",
                "ca_blue": "Lateral Blue/Yellow fringe correction (±0.5% radial Blue scaling relative to Green). Inspect high-contrast corners at 100%. Double-click to reset.",
            }
        )
        for name, tip in tooltips.items():
            self.sliders[name].setToolTip(tip)
        self.reset.setText("重置镜头校正" if zh else "Reset lens corrections")
        self.set_values(self.values)
