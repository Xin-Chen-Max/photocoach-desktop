"""PhotoCoach launcher. The example and its divider are independent of the editing session."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QImageReader, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpacerItem, QToolButton, QVBoxLayout, QWidget,
)

from .adjustments import apply_rgb_curve
from .platform_support import native_shortcut_text
from .settings import MAX_RECENT_PROJECTS
from .ui_icons import ASSETS, brand_icon, icon, label_icon


_SAMPLE_CURVE = ((0., 0.), (.18, .22), (.48, .59), (.77, .86), (1., 1.))


@lru_cache(maxsize=1)
def _example() -> tuple[QImage, QImage]:
    """Decode the bundled NPS JPEG once, at display size. No RAW load or network."""
    reader = QImageReader(str(ASSETS / "denali.jpg"))
    reader.setScaledSize(reader.size().scaled(1920, 1440, Qt.AspectRatioMode.KeepAspectRatio))
    before = reader.read().convertToFormat(QImage.Format.Format_RGB888)
    if before.isNull():
        return before, before
    # The editor's shared RGB curve acts independently on each encoded sRGB channel.
    # For this 8-bit sample a 256-entry table is equivalent to applying it to all pixels.
    table = np.linspace(0, 1, 256, dtype=np.float32)
    apply_rgb_curve(table, _SAMPLE_CURVE)
    after = before.copy()
    pixels = np.frombuffer(after.bits(), dtype=np.uint8).reshape(after.height(), after.bytesPerLine())
    rgb = pixels[:, :after.width() * 3]
    rgb[:] = np.rint(table * 255).astype(np.uint8)[rgb]
    return before, after


class _CurveDiagram(QWidget):
    """The actual piecewise-linear sample curve against an unchanged diagonal."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(48, 48)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(219, 231, 248, 130), 1))
        painter.setBrush(QColor(14, 22, 34, 180))
        painter.drawRoundedRect(QRectF(0.5, 0.5, 47, 47), 5, 5)
        points = [QPointF(5 + x * 38, 43 - y * 38) for x, y in _SAMPLE_CURVE]
        painter.drawLine(points[0], points[-1])
        painter.setPen(QPen(QColor("#a9ceff"), 2))
        for start, end in zip(points, points[1:]):
            painter.drawLine(start, end)
        painter.setBrush(QColor("#a9ceff"))
        painter.drawEllipse(points[2], 1.5, 1.5)
        painter.end()


class SampleComparison(QSlider):
    """A real accessible slider with a split preview, never an editable document."""

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setObjectName("sampleComparison")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setRange(0, 100)
        self.setValue(50)
        self.valueChanged.connect(self.update)
        self.zh = False
        self.before, self.after = _example()
        self.compare = QPushButton()
        self.compare.setObjectName("homeCompare")
        label_icon(self.compare, "split", "#ffffff", size=18)
        self.compare.setCheckable(True)
        self.compare.toggled.connect(self._compare)
        self.compare.setVisible(not self.before.isNull())
        self.content = QVBoxLayout(self)
        self.content.setContentsMargins(42, 28, 42, 36)
        row = QHBoxLayout()
        row.setSpacing(11)
        mark = QLabel()
        mark.setPixmap(brand_icon().pixmap(QSize(34, 34), self.devicePixelRatioF()))
        name = QLabel("PhotoCoach")
        name.setObjectName("homeBrand")
        row.addWidget(mark)
        row.addWidget(name)
        row.addStretch()
        self.content.addLayout(row)
        self.content.addStretch(1)
        self.lesson = QWidget()
        self.lesson.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        explanation = QHBoxLayout(self.lesson)
        explanation.setContentsMargins(0, 0, 0, 16)
        explanation.setSpacing(12)
        explanation.addWidget(_CurveDiagram())
        lines = QVBoxLayout()
        lines.setSpacing(3)
        self.effect = QLabel()
        self.effect.setObjectName("sampleEffect")
        self.instruction = QLabel()
        self.instruction.setObjectName("sampleInstruction")
        lines.addWidget(self.effect)
        lines.addWidget(self.instruction)
        explanation.addLayout(lines, 1)
        self.content.addWidget(self.lesson)
        self.caption = QLabel()
        self.caption.setObjectName("sampleTitle")
        self.credit = QLabel("NPS Photo / Mary Lewandowski")
        self.credit.setObjectName("sampleCredit")
        self.credit.setWordWrap(True)
        for label in (mark, name, self.caption, self.credit):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.content.addWidget(self.caption)
        foot = QHBoxLayout()
        foot.addWidget(self.credit, 1)
        foot.addWidget(self.compare)
        self.content.addLayout(foot)
        self._compare(False)

    def _compare(self, checked):
        if not checked:
            self.setSliderDown(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if checked else Qt.FocusPolicy.NoFocus)
        self.lesson.setVisible(checked)
        self.setCursor(Qt.CursorShape.SplitHCursor if checked else Qt.CursorShape.PointingHandCursor)
        if self.before.isNull():
            self.unsetCursor()
        if checked:
            self.setValue(50)
            self.setFocus(Qt.FocusReason.OtherFocusReason)
        self.set_language(self.zh)
        self.update()

    def set_language(self, zh: bool):
        self.zh = zh
        self.caption.setText("德纳里山的晨光" if zh else "Morning Alpenglow")
        self.effect.setText("RGB 曲线提亮了中间调" if zh else "The RGB curve lifts the midtones")
        self.instruction.setText("拖动分隔线或按 ← →，观察山体的明暗变化。" if zh
                                 else "Drag the divider or press ← → to compare the mountain.")
        self.compare.setText(
            ("结束对比" if zh else "Close comparison") if self.compare.isChecked()
            else ("对比样片" if zh else "Compare sample")
        )
        self.setAccessibleName("样片修图前后对比" if zh else "Sample before and after")
        description = self.effect.text() + ("。拖动或按左右方向键对比。双击回到中间。"
                       if zh else ". Drag or use arrow keys to compare. Double-click to center.")
        self.setAccessibleDescription(description)
        self.compare.setToolTip(description)
        if self.before.isNull():
            self.caption.hide()
            self.credit.hide()
        self.update()

    def mousePressEvent(self, event):
        if not self.before.isNull() and event.button() == Qt.MouseButton.LeftButton:
            self.compare.setChecked(True)
            self.setSliderDown(True)
            self._move_to(event.position().x())
            event.accept()
        else:
            event.ignore()

    def _move_to(self, x):
        self.setValue(round(100 * x / max(1, self.width())))

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move_to(event.position().x())
            event.accept()
        else:
            event.ignore()

    def mouseReleaseEvent(self, event):
        if self.isSliderDown() and event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(False)
            self._move_to(event.position().x())
            event.accept()
        else:
            event.ignore()

    def mouseDoubleClickEvent(self, event):
        if self.compare.isChecked() and event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(False)
            self.setValue(50)
            event.accept()
        else:
            event.ignore()

    def wheelEvent(self, event):
        event.ignore()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.compare.isChecked():
            self.compare.setChecked(False)
            self.compare.setFocus()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        if self.before.isNull() or not w or not h:
            painter.fillRect(self.rect(), QColor("#222934"))
            return
        target = QRectF(self.rect())
        source = QRectF(self.before.rect())
        scale = max(w / source.width(), h / source.height())
        source.setSize(target.size() / scale)
        source.moveCenter(QRectF(self.before.rect()).center())
        # Keep the sunlit summit in view even when this column is tall and narrow.
        source.moveLeft((self.before.width() - source.width()) * .96)
        painter.drawImage(target, self.after, source)
        divider = round(w * self.value() / 100)
        if self.compare.isChecked():
            painter.save()
            painter.setClipRect(0, 0, divider, h)
            painter.drawImage(target, self.before, source)
            painter.restore()
        shade = QLinearGradient(0, 0, 0, h)
        for offset, alpha in ((0, 110), (.23, 0), (.66, 0), (1, 180)):
            shade.setColorAt(offset, QColor(6, 11, 20, alpha))
        painter.fillRect(target, shade)
        if not self.compare.isChecked():
            return
        # Fade before the wordmark and lesson at every divider position.
        top = self.content.contentsMargins().top() + 40
        bottom = max(h / 2 + 18, self.lesson.y() - 10)
        line = QLinearGradient(0, top, 0, bottom)
        for offset, alpha in ((0, 0), (.12, 255), (.85, 255), (1, 0)):
            line.setColorAt(offset, QColor(255, 255, 255, alpha))
        painter.fillRect(QRectF(divider - 1, 0, 2, h), line)
        painter.setPen(QPen(QColor("#ffffff"), 2))
        knob = max(15, min(w - 15, divider))
        painter.setBrush(QColor("#162333"))
        painter.drawEllipse(QRectF(knob - 14, h / 2 - 14, 28, 28))
        for side in (-1, 1):
            for dy in (-4, 4):
                painter.drawLine(knob + side * 8, h // 2, knob + side * 4, h // 2 + dy)
        for x, text, visible in ((20, "原图" if self.zh else "Before", divider > 116),
                                  (w - 96, "修后" if self.zh else "After", divider < w - 116)):
            if visible:
                badge = QRectF(x, h / 2 - 15, 76, 30)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(12, 18, 26, 200))
                painter.drawRoundedRect(badge, 6, 6)
                painter.setPen(QColor("#ffffff"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#a9ceff"), 2))
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))


class _RowTitle(QLabel):
    """Elide on actual label geometry, including changes to adjacent translated text."""

    _title = ""

    def set_title(self, title):
        self._title = title
        self.setText(self.fontMetrics().elidedText(title, Qt.TextElideMode.ElideMiddle, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.set_title(self._title)


class _ActionRow(QPushButton):
    """One keyboard-accessible control, with a name, a secondary label and an icon."""

    def __init__(self, symbol, kind="action"):
        super().__init__()
        self.setProperty("homeAction", kind)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        primary = kind == "primary"
        self._height = {"primary": 56, "action": 64, "recent": 36}[kind]
        row = QHBoxLayout(self)
        row.setContentsMargins(18 if primary else 6, 0, 18 if primary else 6, 0)
        row.setSpacing(13)
        self.glyph = glyph = QLabel()
        size = 18 if kind == "recent" else 22
        glyph.setPixmap(icon(symbol, "#12273e" if primary else "#ccd6e3").pixmap(QSize(size, size), self.devicePixelRatioF()))
        row.addWidget(glyph)
        self.name = _RowTitle()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.name.setProperty("rowTitle", kind)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if symbol == "resume":
            titles = QVBoxLayout()
            titles.setSpacing(1)
            titles.addStretch()
            titles.addWidget(self.name)
            self.caption = _RowTitle()
            self.caption.setObjectName("resumeCaption")
            self.caption.setTextFormat(Qt.TextFormat.PlainText)
            self.caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            titles.addWidget(self.caption)
            titles.addStretch()
            row.addLayout(titles, 1)
        else:
            row.addWidget(self.name, 1)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setProperty("rowHint", kind)
        row.addWidget(self.detail, 0, Qt.AlignmentFlag.AlignVCenter)
        if not primary:
            arrow = QLabel()
            arrow.setPixmap(icon("right", "#abb5c4").pixmap(QSize(15, 15), self.devicePixelRatioF()))
            row.addWidget(arrow)
        for child in self.findChildren(QLabel):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setHeight(max(self._height, self.layout().minimumSize().height()))
        return hint

    def set_content(self, title, detail="", tooltip=""):
        self.setAccessibleName(title)
        self.setAccessibleDescription(detail)
        self.setToolTip(tooltip or title)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        self.name.set_title(title)


def _rule():
    line = QFrame()
    line.setObjectName("homeRule")
    line.setFixedHeight(1)
    return line


class HomePage(QWidget):
    """Independent launcher. Only MainWindow can open a project or change the active photo."""

    recentRequested = Signal(object)
    resumeRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("homePage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._recent: tuple[Path, ...] = ()
        self._busy = False
        self._resumable = False
        self._dirty = False
        self._notice = ("", "")
        self.zh = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sample = SampleComparison()
        layout.addWidget(self.sample, 1)
        self.panel = QFrame()
        self.panel.setObjectName("homePanel")
        layout.addWidget(self.panel)
        column = QVBoxLayout(self.panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.header = QHBoxLayout()
        self.header.setSpacing(5)
        self.header.addStretch(1)
        self.coach = self._utility("settings")
        self.shortcuts = self._utility("keyboard")
        self.language = self._utility("globe")
        self.header.addWidget(self.coach)
        self.header.addWidget(self.shortcuts)
        divider = QFrame()
        divider.setObjectName("homeRule")
        divider.setFixedSize(1, 17)
        self.header.addWidget(divider)
        self.header.addWidget(self.language)
        column.addLayout(self.header)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("homeScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll.viewport().setObjectName("homeViewport")
        contents = QWidget()
        contents.setObjectName("homeContents")
        self.stack = QVBoxLayout(contents)
        self.stack.setSpacing(0)
        self.stack.addStretch(1)
        self.title = QLabel()
        self.title.setObjectName("homeTitle")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("homeSubtitle")
        self.subtitle.setWordWrap(True)
        self.stack.addWidget(self.title)
        self.stack.addSpacing(12)
        self.stack.addWidget(self.subtitle)
        self.lead_gap = QSpacerItem(0, 28)
        self.stack.addSpacerItem(self.lead_gap)
        self.resume = _ActionRow("resume")
        self.resume.clicked.connect(self.resumeRequested)
        self.stack.addWidget(self.resume)
        self.open_raw = _ActionRow("photo", "primary")
        self.stack.addWidget(self.open_raw)
        self.formats = QLabel("Sony .ARW     /     Nikon .NEF")
        self.formats.setObjectName("homeFormats")
        self.formats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack.addSpacing(14)
        self.stack.addWidget(self.formats)
        self.rule_gap = QSpacerItem(0, 28)
        self.stack.addSpacerItem(self.rule_gap)
        self.stack.addWidget(_rule())
        self.project = _ActionRow("folder")
        self.batch = _ActionRow("batch")
        self.stack.addWidget(self.project)
        self.stack.addWidget(_rule())
        self.stack.addWidget(self.batch)
        self.recent_panel = QWidget()
        recent = QVBoxLayout(self.recent_panel)
        recent.setContentsMargins(0, 14, 0, 0)
        recent.setSpacing(1)
        recent.addWidget(_rule())
        heading = QHBoxLayout()
        self.recent_title = QLabel()
        self.recent_title.setObjectName("recentTitle")
        heading.addWidget(self.recent_title, 1)
        self.clear = self._utility()
        heading.addWidget(self.clear)
        recent.addLayout(heading)
        self.recents = []
        for i in range(MAX_RECENT_PROJECTS):
            button = _ActionRow("history", "recent")
            button.clicked.connect(lambda checked=False, n=i: self._choose_recent(n))
            self.recents.append(button)
            recent.addWidget(button)
        self.stack.addWidget(self.recent_panel)
        self.stack.addStretch(1)
        self.scroll.setWidget(contents)
        column.addWidget(self.scroll, 1)
        self.footer = QVBoxLayout()
        self.notice = QLabel()
        self.notice.setObjectName("homeNotice")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.footer.addWidget(self.notice)
        lock = QLabel()
        lock.setPixmap(icon("lock", "#aeb9c9").pixmap(QSize(16, 16), self.devicePixelRatioF()))
        bottom = QHBoxLayout()
        bottom.setSpacing(7)
        bottom.addWidget(lock)
        self.readonly = QLabel()
        self.readonly.setObjectName("homeReadonly")
        self.readonly.setWordWrap(True)
        bottom.addWidget(self.readonly, 1)
        self.footer.addLayout(bottom)
        column.addLayout(self.footer)
        self.set_language("en")
        self.set_recent(())
        self.set_session(False, False)
        self._resize_columns()
        # MainWindow focuses Open or Resume explicitly. A proxy to Open would
        # trap Tab inside the action list, skipping the sample and utilities.
        chain = (self.sample, self.sample.compare, self.coach, self.shortcuts, self.language,
                 self.resume, self.open_raw, self.project, self.batch, self.clear, *self.recents)
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    @staticmethod
    def _utility(symbol=None):
        button = QToolButton()
        button.setProperty("homeUtility", True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if symbol:
            label_icon(button, symbol, size=18)
        return button

    def _resize_columns(self):
        w = self.width()
        width = min(660, max(420, round(w * .407)))
        self.panel.setFixedWidth(width)
        pad = max(30, (width - min(458, round(width * .76))) // 2)
        margin = min(58, max(24, round(w * .033)))
        edge = min(margin, max(14, (self.height() - 600) // 5))
        self.header.setContentsMargins(4, edge - 6, min(margin, width - 394), 8)
        compact = self.height() < 760
        self.lead_gap.changeSize(0, 14 if compact else 28)
        self.rule_gap.changeSize(0, 14 if compact else 28)
        self.stack.setContentsMargins(pad, 4 if compact else 12, pad, 4 if compact else 12)
        self.stack.invalidate()
        self.footer.setContentsMargins(pad, 8, pad, edge)
        self.sample.content.setContentsMargins(margin, margin - 14, margin, margin - 6)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_columns()

    def set_recent(self, paths):
        self._recent = tuple(paths[:MAX_RECENT_PROJECTS])
        self.recent_panel.setVisible(bool(self._recent))
        for i, button in enumerate(self.recents):
            if i < len(self._recent):
                path = self._recent[i]
                button.set_content(path.name, tooltip=str(path))
            else:
                button.set_content("")
            button.setVisible(i < len(self._recent))

    def _choose_recent(self, index):
        if not self._busy and index < len(self._recent):
            self.recentRequested.emit(self._recent[index])

    def set_resume_photo(self, filename="", thumbnail=None):
        """Only the live session has a thumbnail. Recent projects stay text-only."""
        self._resume_filename = filename
        self.resume.caption.set_title(filename)
        self.resume.caption.setVisible(bool(filename))
        dpr = self.devicePixelRatioF()
        glyph = self.resume.glyph
        if thumbnail is None or thumbnail.isNull():
            glyph.setPixmap(icon("resume", "#ccd6e3").pixmap(QSize(22, 22), dpr))
        else:
            pixmap = QPixmap.fromImage(thumbnail.scaled(
                QSize(56, 40) * dpr, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            pixmap.setDevicePixelRatio(dpr)
            glyph.setPixmap(pixmap)
        self._update_resume_text()

    def set_session(self, active: bool, dirty: bool):
        self._resumable = active
        self._dirty = dirty
        self.resume.setVisible(active)
        if not active:
            self.set_resume_photo()
        else:
            self._update_resume_text()

    def _update_resume_text(self):
        title = "继续编辑" if self.zh else "Resume editing"
        detail = ("未保存" if self.zh else "Unsaved") if self._dirty else "Esc"
        description = " · ".join(filter(None, (self._resume_filename, detail)))
        self.resume.set_content(title, detail, f"{title} · {description}")
        self.resume.setAccessibleDescription(description)
        self.resume.detail.setStyleSheet("color:#ffd493;" if self._dirty else "")

    def set_notice(self, english="", chinese=""):
        self._notice = (english, chinese)
        self.notice.setText(chinese if self.zh else english)
        self.notice.setVisible(bool(self.notice.text()))

    def set_busy(self, busy: bool):
        self._busy = busy
        for button in (self.open_raw, self.project, self.batch, self.resume, self.recent_panel):
            button.setEnabled(not busy)
        self.set_drag_active(False)
        if busy:
            self.set_notice("Opening file…", "正在打开文件…")
        else:
            self.set_notice()
        if not busy and self.isVisible():
            self.open_raw.setFocus()

    def set_drag_active(self, active: bool):
        self.panel.setProperty("dragActive", active and not self._busy)
        self.panel.style().unpolish(self.panel)
        self.panel.style().polish(self.panel)
        self.panel.update()
        if active and not self._busy:
            self.subtitle.setText("松开即可打开文件" if self.zh else "Release to open the file")
        else:
            self.subtitle.setText("可直接拖入 RAW 照片或工程文件。" if self.zh
                                  else "Drop a RAW photo or project here.")

    def set_language(self, lang):
        self.zh = zh = lang == "zh"
        self.sample.set_language(zh)
        self.setAccessibleName("PhotoCoach 首页" if zh else "PhotoCoach home")
        self.title.setText("开始修图" if zh else "Start editing")
        self.set_drag_active(False)
        self.readonly.setText("原片只读，保存工程即可保留调整。" if zh else "Originals stay read-only. Save edits in a project.")
        self.open_raw.set_content(
            "打开 RAW 照片" if zh else "Open RAW photo", native_shortcut_text("Ctrl+O"),
            "以只读方式打开 Sony .ARW 或 Nikon .NEF。" if zh else "Open a Sony .ARW or Nikon .NEF file read-only.",
        )
        self.project.set_content(
            "打开工程" if zh else "Open project", ".photocoach",
            "恢复调整、快照和编辑历史。" if zh else "Restore edits, snapshots and edit history.",
        )
        self.batch.set_content("批量修图" if zh else "Batch edit", "多张照片或文件夹" if zh else "Photos or a folder")
        self.set_session(self._resumable, self._dirty)
        self.coach.setText("AI 教练设置" if zh else "AI Coach settings")
        self.shortcuts.setText("快捷键" if zh else "Shortcuts")
        self.shortcuts.setToolTip("键盘快捷键 (F1)" if zh else "Keyboard shortcuts (F1)")
        self.language.setText("English" if zh else "中文")
        self.language.setAccessibleName("Switch to English" if zh else "切换为中文")
        self.recent_title.setText("最近工程" if zh else "Recent projects")
        self.clear.setText("清空列表" if zh else "Clear list")
        self.clear.setToolTip("只清空本地记录，不删除文件。" if zh else "Clear local history. Project files stay on disk.")
        self.set_notice(*self._notice)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.sample.compare.isChecked():
            self.sample.compare.setChecked(False)
            self.sample.compare.setFocus()
            return
        if event.key() == Qt.Key.Key_Escape and self._resumable and not self._busy:
            self.resumeRequested.emit()
            return
        super().keyPressEvent(event)
