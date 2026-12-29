"""Detail controls UI; all image changes are delegated to the state manager."""
from __future__ import annotations

from dataclasses import replace
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from .detail import CAMERA_RAW_DETAIL, DetailControls
from .edit_controls import EditSlider
from .workspace_widgets import ParameterLabel

DETAIL_SLIDERS = (
    (
        "sharpening",
        "Sharpening",
        "Luminance unsharp mask amount (0 to 100). Enhances edge contrast without adding color fringes. Inspect at 100%. Double-click to reset.",
        "明度锐化强度（0 至 100）：增强边缘反差且不引入色边，请在 100% 视图下检查。双击滑块归零。",
    ),
    (
        "masking",
        "Edge masking",
        "Restricts sharpening to stronger edges (0 to 100). Increase to protect smooth sky, water, or skin from grain amplification. Double-click to reset.",
        "边缘蒙版（0 至 100）：将锐化限制在较强边缘，增大可保护平滑天空、水面与皮肤免受颗粒放大。双击滑块归零。",
    ),
    (
        "luminance_nr",
        "Luminance NR",
        "Conservative edge-preserving luma smoothing (0 to 100). Reduces fine sensor grain while retaining structural edges. Double-click to reset.",
        "明度降噪（0 至 100）：保守的保边亮度平滑，减弱细碎噪点同时保留结构细节。双击滑块归零。",
    ),
    (
        "chroma_nr",
        "Color NR",
        "Opponent chroma noise reduction (0 to 100). Suppresses Bayer color mottling and shadow color speckles without softening detail. Double-click to reset.",
        "彩色降噪（0 至 100）：抑制传感器色斑与暗部彩噪，同时避免柔化画面锐度。双击滑块归零。",
    ),
)


class DetailEditor(QWidget):
    gestureStarted = Signal()
    gestureEnded = Signal()
    valuesChanged = Signal(object)
    resetRequested = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.values = DetailControls()
        self._lang = "en"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.note = QLabel()
        self.note.setProperty("secondary", True)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.sliders: dict[str, EditSlider] = {}
        self.labels: dict[str, ParameterLabel] = {}
        for name, title, _tip_en, _tip_zh in DETAIL_SLIDERS:
            slider = EditSlider(Qt.Orientation.Horizontal)
            slider.setAccessibleName(title)
            slider.setRange(0, 100)
            label = ParameterLabel(slider=slider, parameter=f"detail.{name}", decimals=0)
            slider.sliderPressed.connect(self.gestureStarted)
            slider.sliderReleased.connect(self.gestureEnded)
            slider.valueChanged.connect(lambda value, name=name: self._change(name, value))
            slider.doubleClicked.connect(lambda name=name: self._reset_slider(name))
            self.sliders[name] = slider
            self.labels[name] = label
            layout.addWidget(label)
            layout.addWidget(slider)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.preset = QPushButton("Camera Raw preset")
        self.preset.setProperty("compact", True)
        self.preset.clicked.connect(lambda: self.resetRequested.emit(CAMERA_RAW_DETAIL))
        self.reset = QPushButton("Reset detail")
        self.reset.setProperty("compact", True)
        self.reset.clicked.connect(lambda: self.resetRequested.emit(DetailControls()))
        actions.addWidget(self.preset, 1)
        actions.addWidget(self.reset, 1)
        layout.addLayout(actions)
        self.set_language("en")

    def _change(self, name: str, value: int) -> None:
        self.set_values(replace(self.values, **{name: float(value)}))
        self.valuesChanged.emit(self.values)

    def _reset_slider(self, name: str) -> None:
        slider = self.sliders[name]
        if slider.isSliderDown():
            slider.setSliderDown(False)
            self.gestureEnded.emit()
        if getattr(self.values, name) != 0.0:
            self.resetRequested.emit(replace(self.values, **{name: 0.0}))

    def set_values(self, values: DetailControls) -> None:
        self.values = values
        if values.masking and not values.sharpening:
            note = "先提高锐化，边缘蒙版才会生效。" if self._lang == "zh" else "Raise Sharpening to use Edge masking."
        else:
            note = "在 100% 视图下检查锐化与降噪。" if self._lang == "zh" else "Check sharpening and noise at 100%."
        self.note.setText(note)
        titles = {name: title for name, title, _tip_en, _tip_zh in DETAIL_SLIDERS}
        for name, slider in self.sliders.items():
            value = getattr(values, name)
            blocked = slider.blockSignals(True)
            slider.setValue(round(value))
            slider.blockSignals(blocked)
            self.labels[name].setText(f"{titles[name]}  {round(value):d}")

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        self.note.setToolTip(
            "细节控件在编码亮度与对立色度通道运行，并带 20 像素条带重叠边界，确保 100% 预览与导出完全一致。"
            if zh
            else "Detail controls operate on encoded luminance and opponent chroma with 20-pixel strip halo padding so 100% previews and exports match."
        )
        for name, _title, tip_en, tip_zh in DETAIL_SLIDERS:
            self.sliders[name].setToolTip(tip_zh if zh else tip_en)
        self.preset.setText("Camera Raw 预设" if zh else "Camera Raw preset")
        self.preset.setToolTip(
            "应用校准的基础细节预设（锐化 40、边缘蒙版 10、彩色降噪 25）。单步可撤销。"
            if zh
            else "Apply calibrated baseline detail (Sharpening 40, Edge masking 10, Color NR 25). One Undo step."
        )
        self.reset.setText("重置细节" if zh else "Reset detail")
        self.reset.setToolTip(
            "将所有锐化与降噪滑块重置为 0。单步可撤销。"
            if zh
            else "Reset all detail and noise reduction sliders to 0. One Undo step."
        )
        self.set_values(self.values)
