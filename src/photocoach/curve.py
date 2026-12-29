"""A shared RGB curve with explicit drag transactions, keyboard nudging, and linear interpolation."""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QLabel, QWidget

from .platform_support import native_shortcut_text
from .state import IDENTITY_CURVE, validate_curve

CURVE_NUDGE_STEP = 0.01
CURVE_FINE_STEP = 0.002
_MIN_POINT_GAP = 0.005
MAX_CURVE_POINTS = 16
_KEYBOARD_COMMIT_MS = 450


class CurveEditor(QWidget):
    gestureStarted = Signal()
    pointsChanged = Signal(object)
    gestureEnded = Signal()

    _TOOLTIP_EN = (
        "Input / Output use 0–1 values. Hover near a point for its exact values; elsewhere shows cursor coordinates. "
        "Double-click or press Insert / + to add a point. Drag or use Arrow keys to move (Shift for fine step). "
        "[ / ], Ctrl+Left/Right, or Home/End selects points. Delete removes an inner point. Escape cancels an active move or clears selection."
    )
    _TOOLTIP_ZH = (
        "输入 / 输出采用 0–1 归一化数值。悬停在控制点附近显示该点精确坐标，其他位置显示光标坐标。"
        "双击曲线或按 Insert / + 添加控制点；拖动或按方向键微调（按住 Shift 精细微调）。"
        "按 [ / ]、Ctrl+方向键或 Home/End 切换选中控制点；Delete 删除内部控制点；Esc 取消当前微调或清除选中。"
    )

    def __init__(self, parent=None, *, lang: str | None = None):
        super().__init__(parent)
        self.setObjectName("curveEditor")
        self._lang = "zh" if lang is not None and str(lang).lower().startswith("zh") else "en"
        self.points = IDENTITY_CURVE
        self.selected = -1
        self._dragging = False
        self._start_points = self.points
        self._keyboard_gesture = False
        self._keyboard_start_points = self.points
        self._hover_position = None
        self._keyboard_readout_active = False
        self._keyboard_commit_timer = QTimer(self)
        self._keyboard_commit_timer.setSingleShot(True)
        self._keyboard_commit_timer.setInterval(_KEYBOARD_COMMIT_MS)
        self._keyboard_commit_timer.timeout.connect(self.finish)
        self.setMouseTracking(True)
        self.readout = QLabel(self)
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.readout.setWordWrap(True)
        self.readout.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.readout.setStyleSheet(
            "background: #1d1d1d; color: #e4e4e4; border: 1px solid #383838; "
            "border-radius: 3px; padding: 2px 5px; font-size: 11px;"
        )
        self.readout.move(6, 6)
        self.readout.hide()
        self.setMinimumSize(240, 155)
        self.setMaximumHeight(210)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._apply_language_texts()

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        self._apply_language_texts()
        self._update_readout()
        self.update()

    def _apply_language_texts(self) -> None:
        zh = self._lang == "zh"
        self.setAccessibleName("RGB 共享色调曲线" if zh else "Shared RGB tone curve")
        self.readout.setAccessibleName("RGB 曲线坐标读数" if zh else "RGB curve coordinate readout")
        self.setToolTip(native_shortcut_text(self._TOOLTIP_ZH if zh else self._TOOLTIP_EN))
        self._update_accessible_description()

    def _format_readout(self, kind: str, x: float, y: float) -> str:
        if self._lang == "zh":
            label = "控制点" if kind == "point" else "光标"
            return f"{label} · 输入 {x:.3f} / 输出 {y:.3f}"
        label = "Point" if kind == "point" else "Cursor"
        return f"{label} · Input {x:.3f} / Output {y:.3f}"

    def _update_accessible_description(self) -> None:
        zh = self._lang == "zh"
        count = len(self.points)
        if 0 <= self.selected < count:
            x, y = self.points[self.selected]
            if self.selected == 0:
                role = "黑场端点" if zh else "black endpoint"
            elif self.selected == count - 1:
                role = "白场端点" if zh else "white endpoint"
            else:
                role = "内部控制点" if zh else "inner point"
            if zh:
                desc = (
                    f"共 {count} 个控制点；已选中第 {self.selected + 1} 个（{role}），"
                    f"输入 {x:.3f}，输出 {y:.3f}。方向键微调，Shift 精细微调。"
                )
            else:
                desc = (
                    f"{count} points; selected point {self.selected + 1} of {count} ({role}) at "
                    f"Input {x:.3f}, Output {y:.3f}. Arrow keys nudge; Shift uses fine step."
                )
        elif zh:
            desc = f"共 {count} 个控制点；按 [ / ] 选择控制点，或按 Insert / + 添加控制点。"
        else:
            desc = f"{count} points; press [ / ] to select a point or Insert / + to add a point."
        self.setAccessibleDescription(desc)

    def clear_selection(self) -> None:
        self.selected = -1
        self._keyboard_readout_active = False
        self._update_accessible_description()
        self._update_readout()
        self.update()

    def set_points(self, points):
        prev_len = len(self.points)
        self.points = validate_curve(points)
        if len(self.points) < prev_len or self.selected >= len(self.points):
            self.selected = -1
            self._keyboard_readout_active = False
        self._update_accessible_description()
        self._update_readout()
        self.update()

    def _update_readout(self):
        if not self.isEnabled():
            self.readout.hide()
            return
        kind: str | None = None
        coords: tuple[float, float] | None = None
        if self._dragging and 0 <= self.selected < len(self.points):
            kind = "point"
            coords = self.points[self.selected]
        elif self._keyboard_readout_active and 0 <= self.selected < len(self.points):
            kind = "point"
            coords = self.points[self.selected]
        elif self._hover_position is not None:
            index = self._nearest(self._hover_position)
            if index >= 0:
                kind = "point"
                coords = self.points[index]
            else:
                kind = "cursor"
                coords = self._value(self._hover_position)
        if kind is None or coords is None:
            self.readout.hide()
            return
        x, y = coords
        text = self._format_readout(kind, x, y)
        max_w = max(1, self.width() - 12)
        self.readout.setText(text)
        self.readout.ensurePolished()
        single_line_w = self.readout.fontMetrics().horizontalAdvance(text) + 14
        self.readout.setWordWrap(single_line_w > max_w)
        self.readout.setMaximumWidth(max_w)
        self.readout.adjustSize()
        rx, ry = 6, 6
        if kind == "point":
            pt_screen = self._screen(coords)
            if (
                pt_screen.x() <= self.readout.width() + 14
                and pt_screen.y() <= self.readout.height() + 14
            ):
                rx = max(6, self.width() - self.readout.width() - 6)
                ry = max(6, self.height() - self.readout.height() - 6)
        self.readout.move(rx, ry)
        self.readout.show()

    def _update_hover_cursor(self) -> None:
        if not self.isEnabled():
            self.unsetCursor()
            return
        if self._dragging:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._hover_position is None:
            self.unsetCursor()
            return
        if self._nearest(self._hover_position) >= 0:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        in_grid = (
            12.0 <= self._hover_position.x() <= max(12.0, self.width() - 12.0)
            and 12.0 <= self._hover_position.y() <= max(12.0, self.height() - 12.0)
        )
        self.setCursor(Qt.CursorShape.CrossCursor if in_grid else Qt.CursorShape.ArrowCursor)

    def leaveEvent(self, event):
        self._hover_position = None
        if not self._keyboard_gesture:
            self._keyboard_readout_active = False
        self._update_hover_cursor()
        self._update_readout()
        self.update()
        super().leaveEvent(event)

    def resizeEvent(self, event):
        self._update_readout()
        super().resizeEvent(event)

    def _screen(self, point):
        return QPointF(12 + point[0] * (self.width() - 24), 12 + (1 - point[1]) * (self.height() - 24))

    def _value(self, point):
        return (
            max(0.0, min(1.0, (point.x() - 12) / max(1, self.width() - 24))),
            max(0.0, min(1.0, 1.0 - (point.y() - 12) / max(1, self.height() - 24))),
        )

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        enabled = self.isEnabled()
        painter.fillRect(self.rect(), QColor("#1d1d1d"))
        painter.setPen(QPen(QColor("#2c2c2c"), 1))
        for i in range(5):
            v = i / 4
            painter.drawLine(self._screen((v, 0)), self._screen((v, 1)))
            painter.drawLine(self._screen((0, v)), self._screen((1, v)))
        painter.setPen(QPen(QColor("#555555" if enabled else "#3c3c3c"), 1, Qt.PenStyle.DashLine))
        painter.drawLine(self._screen((0, 0)), self._screen((1, 1)))

        if (
            enabled
            and 0 <= self.selected < len(self.points)
            and (self._dragging or self._keyboard_readout_active)
        ):
            sel_screen = self._screen(self.points[self.selected])
            origin = self._screen((0, 0))
            guide_pen = QPen(QColor(121, 175, 255, 85), 1, Qt.PenStyle.DotLine)
            painter.setPen(guide_pen)
            painter.drawLine(QPointF(sel_screen.x(), origin.y()), sel_screen)
            painter.drawLine(QPointF(origin.x(), sel_screen.y()), sel_screen)

        curve_color = QColor("#79afff" if enabled else "#556b88")
        painter.setPen(QPen(curve_color, 2))
        painter.drawPolyline(QPolygonF([self._screen(p) for p in self.points]))

        hover_idx = (
            self._nearest(self._hover_position)
            if (enabled and not self._dragging and self._hover_position is not None)
            else -1
        )
        for index, point in enumerate(self.points):
            pos = self._screen(point)
            if index == self.selected:
                if enabled:
                    halo = QColor(121, 175, 255, 75 if self.hasFocus() else 45)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(halo)
                    painter.drawEllipse(pos, 7.5, 7.5)
                painter.setPen(QPen(QColor("#79afff" if enabled else "#6b7c93"), 1.5))
                painter.setBrush(QColor("#ffffff" if enabled else "#b8b8b8"))
                painter.drawEllipse(pos, 4.5, 4.5)
            else:
                if index == hover_idx:
                    painter.setPen(QPen(QColor("#9fc6ff"), 1.25))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(pos, 6.5, 6.5)
                painter.setPen(QPen(QColor("#79afff" if enabled else "#556b88"), 1))
                painter.setBrush(QColor("#79afff" if enabled else "#6b7c93"))
                painter.drawEllipse(pos, 4.0, 4.0)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        border_color = "#79afff" if (enabled and self.hasFocus()) else ("#3b3b3b" if enabled else "#323232")
        painter.setPen(QColor(border_color))
        painter.drawRect(0, 0, max(0, self.width() - 1), max(0, self.height() - 1))

    def _nearest(self, position):
        distances = [
            ((self._screen(p).x() - position.x()) ** 2 + (self._screen(p).y() - position.y()) ** 2, i)
            for i, p in enumerate(self.points)
        ]
        distance, index = min(distances)
        return index if distance <= 144 else -1

    def select_point(self, index: int, *, show_readout: bool = True) -> int:
        """Select a curve control point by index without altering curve state or Undo."""
        if not self.isEnabled() or not self.points:
            if not self.points:
                self.selected = -1
            return -1
        target = max(0, min(len(self.points) - 1, int(index)))
        if self._keyboard_gesture and target != self.selected:
            self.finish()
        self.selected = target
        self._keyboard_readout_active = bool(show_readout)
        self._update_accessible_description()
        self._update_readout()
        self.update()
        return self.selected

    def select_next_point(self, step: int = 1) -> int:
        """Cycle the active curve point forward (+1) or backward (-1) without mutating points."""
        if not self.points:
            return -1
        direction = 1 if int(step) >= 0 else -1
        if self.selected < 0:
            target = 0 if direction > 0 else len(self.points) - 1
        else:
            target = (self.selected + direction) % len(self.points)
        return self.select_point(target, show_readout=True)

    def add_point_near_selected(self) -> bool:
        """Insert a midpoint control point near the selected point (or widest span) in 1 Undo step."""
        if not self.isEnabled() or len(self.points) >= MAX_CURVE_POINTS:
            return False
        self.finish()
        min_span = 2.0 * _MIN_POINT_GAP
        seg: int | None = None
        if 0 <= self.selected < len(self.points) - 1:
            if self.points[self.selected + 1][0] - self.points[self.selected][0] >= min_span:
                seg = self.selected
        if seg is None and self.selected == len(self.points) - 1 and len(self.points) >= 2:
            if self.points[self.selected][0] - self.points[self.selected - 1][0] >= min_span:
                seg = self.selected - 1
        if seg is None:
            best_i, best_span = max(
                ((i, b[0] - a[0]) for i, (a, b) in enumerate(zip(self.points, self.points[1:]))),
                key=lambda item: item[1],
            )
            if best_span < min_span:
                return False
            seg = best_i
        x0, y0 = self.points[seg]
        x1, y1 = self.points[seg + 1]
        mx = round((x0 + x1) / 2.0, 12)
        my = round((y0 + y1) / 2.0, 12)
        if not (x0 < mx < x1):
            return False
        candidate = tuple((*self.points[: seg + 1], (mx, my), *self.points[seg + 1 :]))
        try:
            validated = validate_curve(candidate)
        except ValueError:
            return False
        self.gestureStarted.emit()
        self.selected = seg + 1
        self._keyboard_readout_active = True
        self.set_points(validated)
        self.pointsChanged.emit(self.points)
        self.gestureEnded.emit()
        return True

    def nudge_selected(self, dx: float, dy: float) -> bool:
        """Nudge the selected point in normalized [0, 1] curve coordinates, grouping consecutive steps."""
        if not self.isEnabled() or not (0 <= self.selected < len(self.points)):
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
        dx_f = float(dx)
        dy_f = float(dy)
        i = self.selected
        cur_x, cur_y = self.points[i]
        if i == 0:
            nx = 0.0
        elif i == len(self.points) - 1:
            nx = 1.0
        elif dx_f == 0.0:
            nx = cur_x
        else:
            lower = self.points[i - 1][0]
            upper = self.points[i + 1][0]
            gap = min(_MIN_POINT_GAP, (upper - lower) / 3.0)
            min_x = lower + gap
            max_x = upper - gap
            nx = round(max(min_x, min(max_x, cur_x + dx_f)), 12)
            if not (lower < nx < upper):
                mid = round((lower + upper) / 2.0, 12)
                nx = mid if lower < mid < upper else cur_x
        ny = cur_y if dy_f == 0.0 else round(max(0.0, min(1.0, cur_y + dy_f)), 12)
        points = list(self.points)
        points[i] = (nx, ny)
        try:
            validated = validate_curve(points)
        except ValueError:
            return False
        if validated == self.points:
            self._keyboard_readout_active = True
            self._update_readout()
            self.update()
            return False
        if not self._dragging and not self._keyboard_gesture:
            self._keyboard_start_points = self.points
            self._keyboard_gesture = True
            self.gestureStarted.emit()
        self._keyboard_readout_active = True
        self.set_points(validated)
        self.pointsChanged.emit(self.points)
        self._keyboard_commit_timer.start()
        return True

    def _cancel_active_gesture(self) -> None:
        self._keyboard_commit_timer.stop()
        was_keyboard = self._keyboard_gesture and not self._dragging
        target = self._start_points if self._dragging else self._keyboard_start_points
        self._keyboard_readout_active = was_keyboard
        if target != self.points:
            self.set_points(target)
            self.pointsChanged.emit(self.points)
        self.finish()

    def mousePressEvent(self, event):
        if not self.isEnabled():
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.finish()
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._hover_position = event.position()
            self._keyboard_readout_active = False
            self.selected = self._nearest(event.position())
            if self.selected >= 0:
                self._start_points = self.points
                self._dragging = True
                self.gestureStarted.emit()
            self._update_hover_cursor()
            self._update_accessible_description()
            self._update_readout()
            self.update()

    def mouseMoveEvent(self, event):
        self._hover_position = event.position()
        self._keyboard_readout_active = False
        if not self._dragging:
            self._update_hover_cursor()
            self._update_readout()
            self.update()
            return
        x, y = self._value(event.position())
        i = self.selected
        if i == 0:
            x = 0.0
        elif i == len(self.points) - 1:
            x = 1.0
        else:
            lower, upper = self.points[i - 1][0], self.points[i + 1][0]
            gap = min(_MIN_POINT_GAP, (upper - lower) / 3.0)
            x = max(lower + gap, min(upper - gap, x))
            if not (lower < x < upper):
                mid = (lower + upper) / 2.0
                x = mid if lower < mid < upper else self.points[i][0]
        points = list(self.points)
        points[i] = (x, y)
        self.set_points(points)
        self.pointsChanged.emit(self.points)

    def finish(self):
        self._keyboard_commit_timer.stop()
        was_active = self._dragging or self._keyboard_gesture
        self._dragging = False
        self._keyboard_gesture = False
        if was_active:
            self.gestureEnded.emit()
        self._update_hover_cursor()
        self._update_readout()
        self.update()

    def mouseReleaseEvent(self, event):
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self.finish()

    def focusInEvent(self, event):
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self._keyboard_readout_active = False
        self.finish()
        self._update_readout()
        self.update()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        if not event.spontaneous():
            self._keyboard_readout_active = False
            self.finish()
            self._update_readout()
        super().hideEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled():
            self._keyboard_commit_timer.stop()
            self._hover_position = None
            self._keyboard_readout_active = False
            self.finish()
            self.unsetCursor()
            self._update_readout()
            self.update()
        super().changeEvent(event)

    def mouseDoubleClickEvent(self, event):
        if not self.isEnabled():
            return
        self.finish()
        self._keyboard_readout_active = False
        if event.button() != Qt.MouseButton.LeftButton or len(self.points) >= MAX_CURVE_POINTS:
            return
        x, y = self._value(event.position())
        if min(abs(x - point[0]) for point in self.points) < _MIN_POINT_GAP:
            return
        self.gestureStarted.emit()
        points = sorted((*self.points, (x, y)))
        self.selected = points.index((x, y))
        self.set_points(points)
        self.pointsChanged.emit(self.points)
        self.gestureEnded.emit()

    def remove_selected(self):
        if not self.isEnabled():
            return
        self.finish()
        if 0 < self.selected < len(self.points) - 1:
            self.gestureStarted.emit()
            points = list(self.points)
            del points[self.selected]
            self.selected = -1
            self._keyboard_readout_active = False
            self.set_points(points)
            self.pointsChanged.emit(self.points)
            self.gestureEnded.emit()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self._dragging or self._keyboard_gesture:
                self._cancel_active_gesture()
                event.accept()
                return
            if self.selected >= 0:
                self.selected = -1
                self._keyboard_readout_active = False
                self._update_accessible_description()
                self._update_readout()
                self.update()
                event.accept()
                return
            super().keyPressEvent(event)
            return
        if not self.isEnabled():
            super().keyPressEvent(event)
            return
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.AltModifier:
            super().keyPressEvent(event)
            return
        if self._dragging:
            event.accept()
            return
        has_ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        has_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if key == Qt.Key.Key_BracketLeft and not has_ctrl:
            self.select_next_point(-1)
            event.accept()
            return
        if key == Qt.Key.Key_BracketRight and not has_ctrl:
            self.select_next_point(1)
            event.accept()
            return
        if has_ctrl and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.select_next_point(-1 if key == Qt.Key.Key_Left else 1)
            event.accept()
            return
        if not has_ctrl and key == Qt.Key.Key_Home:
            self.select_point(0, show_readout=True)
            event.accept()
            return
        if not has_ctrl and key == Qt.Key.Key_End:
            self.select_point(len(self.points) - 1, show_readout=True)
            event.accept()
            return
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove_selected()
            event.accept()
            return
        if not has_ctrl and key in (Qt.Key.Key_Insert, Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.add_point_near_selected()
            event.accept()
            return
        if not has_ctrl and key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            if self.selected < 0:
                if key == Qt.Key.Key_Left:
                    target = len(self.points) - 1
                elif key == Qt.Key.Key_Right:
                    target = 0
                else:
                    target = len(self.points) // 2 if len(self.points) > 2 else 0
                self.select_point(target, show_readout=True)
                event.accept()
                return
            step = CURVE_FINE_STEP if has_shift else CURVE_NUDGE_STEP
            dx = step if key == Qt.Key.Key_Right else (-step if key == Qt.Key.Key_Left else 0.0)
            dy = step if key == Qt.Key.Key_Up else (-step if key == Qt.Key.Key_Down else 0.0)
            self.nudge_selected(dx, dy)
            event.accept()
            return
        super().keyPressEvent(event)
