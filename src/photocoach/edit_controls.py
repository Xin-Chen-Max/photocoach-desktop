"""Controls inside a scrollable editor must not steal its wheel navigation."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QSlider, QDoubleSpinBox


class EditSlider(QSlider):
    doubleClicked = Signal()

    def wheelEvent(self, event):
        # Drag or use arrow keys to edit. Ignore so Qt bubbles to the scroll area.
        event.ignore()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class DraftGainSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()
