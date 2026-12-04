"""Darkroom local look presets panel and bilingual rename dialog."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .presets import (
    EditPreset,
    MAX_PRESETS,
    MAX_PRESET_NAME_LENGTH,
    builtin_presets,
    find_preset,
    format_preset_error,
    preset_description,
    preset_display_name,
    preset_summary_text,
    validate_preset_name,
)


class PresetRenameDialog(QDialog):
    """Compact bilingual dialog to rename an existing local look preset."""

    def __init__(self, parent: QWidget | None, current_name: str, *, lang: str = "en") -> None:
        super().__init__(parent)
        self.setObjectName("presetRenameDialog")
        self.setModal(True)
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"

        self.setWindowTitle("重命名调色预设" if zh else "Rename look preset")
        self.setAccessibleName(self.windowTitle())
        screen = self.screen()
        available = screen.availableGeometry() if screen is not None else None
        min_w = min(340, max(280, available.width() - 40)) if available is not None else 340
        self.setMinimumWidth(min_w)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.prompt_label = QLabel("预设名称" if zh else "Preset name")
        layout.addWidget(self.prompt_label)

        self.name_input = QLineEdit(current_name)
        self.name_input.setMaxLength(MAX_PRESET_NAME_LENGTH)
        self.name_input.setAccessibleName("重命名预设输入框" if zh else "Preset rename input")
        self.name_input.selectAll()
        layout.addWidget(self.name_input)

        self.error_label = QLabel()
        self.error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color:#ef9a9a; font-size:12px;")
        self.error_label.hide()
        layout.addWidget(self.error_label)
        self.name_input.textEdited.connect(lambda *_: self.error_label.hide())

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if self.ok_button is not None:
            self.ok_button.setText("保存" if zh else "Save")
            self.ok_button.setAccessibleName("保存调色预设名称" if zh else "Save preset name")
            self.ok_button.setDefault(True)
        if self.cancel_button is not None:
            self.cancel_button.setText("取消" if zh else "Cancel")
            self.cancel_button.setAccessibleName("取消重命名调色预设" if zh else "Cancel preset rename")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        ordered = [self.name_input, *[w for w in (self.ok_button, self.cancel_button) if w is not None]]
        for first, second in zip(ordered, ordered[1:]):
            QWidget.setTabOrder(first, second)
        self.name_input.setFocus()

    def accept(self) -> None:
        try:
            validate_preset_name(self.name_input.text())
        except ValueError as error:
            self.error_label.setText(format_preset_error(error, lang=self._lang))
            self.error_label.show()
            self.name_input.setFocus()
            self.name_input.selectAll()
            return
        super().accept()

    def new_name(self) -> str:
        return self.name_input.text()


class PresetsPanel(QWidget):
    """Save, apply, rename, delete, import, and export reusable local look presets."""

    saveRequested = Signal(str)
    applyRequested = Signal(str, bool, bool)
    renameRequested = Signal(str)
    deleteRequested = Signal(str)
    importRequested = Signal()
    exportRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._lang = "en"
        self._photo_open = False
        self._presets: tuple[EditPreset, ...] = ()
        self._builtin_presets: tuple[EditPreset, ...] = builtin_presets()
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.header_label = QLabel("Look presets")
        self.header_label.setStyleSheet("font-weight:600; color:#eeeeee;")
        self.count_label = QLabel(f"0 / {MAX_PRESETS}")
        self.count_label.setProperty("secondary", True)
        header.addWidget(self.header_label, 1)
        header.addWidget(self.count_label)
        layout.addLayout(header)

        create_row = QHBoxLayout()
        create_row.setContentsMargins(0, 0, 0, 0)
        create_row.setSpacing(6)
        self.name_input = QLineEdit()
        self.name_input.setMinimumWidth(0)
        self.name_input.setMaxLength(MAX_PRESET_NAME_LENGTH)
        self.name_input.setPlaceholderText("Preset name (e.g. Warm film)")
        self.name_input.setAccessibleName("Look preset name")
        self.name_input.returnPressed.connect(self._emit_save)
        self.name_input.textEdited.connect(lambda *_: self.set_feedback(""))
        self.save_button = QPushButton("Save")
        self.save_button.setProperty("compact", True)
        self.save_button.clicked.connect(self._emit_save)
        create_row.addWidget(self.name_input, 1)
        create_row.addWidget(self.save_button)
        layout.addLayout(create_row)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumHeight(112)
        self.list_widget.setMaximumHeight(196)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_widget.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list_widget.setAccessibleName("Saved look presets")
        self.list_widget.setStyleSheet(
            "QListWidget { background:#222222; border:1px solid #3c3c3c; border-radius:4px; }"
            "QListWidget:focus { border-color:#79afff; }"
            "QListWidget::item { padding:5px 7px; border-radius:2px; }"
            "QListWidget::item:selected { background:#315c91; color:#ffffff; }"
        )
        self.list_widget.currentItemChanged.connect(self._selection_changed)
        self.list_widget.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.list_widget)

        options_row = QHBoxLayout()
        options_row.setContentsMargins(0, 0, 0, 0)
        options_row.setSpacing(10)
        self.include_wb_checkbox = QCheckBox("Apply WB")
        self.include_local_checkbox = QCheckBox("Apply masks")
        options_row.addWidget(self.include_wb_checkbox)
        options_row.addWidget(self.include_local_checkbox)
        options_row.addStretch(1)
        layout.addLayout(options_row)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        self.apply_button = QPushButton("Apply")
        self.apply_button.setProperty("compact", True)
        self.apply_button.clicked.connect(self._emit_apply)

        self.rename_button = QPushButton("Rename")
        self.rename_button.setProperty("compact", True)
        self.rename_button.clicked.connect(self._emit_rename)

        self.delete_button = QPushButton("Delete")
        self.delete_button.setProperty("compact", True)
        self.delete_button.clicked.connect(self._emit_delete)

        actions.addWidget(self.apply_button, 1)
        actions.addWidget(self.rename_button, 1)
        actions.addWidget(self.delete_button, 1)
        layout.addLayout(actions)

        transfer_row = QHBoxLayout()
        transfer_row.setContentsMargins(0, 0, 0, 0)
        transfer_row.setSpacing(6)
        self.import_button = QPushButton("Import…")
        self.import_button.setProperty("compact", True)
        self.import_button.clicked.connect(self._emit_import)

        self.export_button = QPushButton("Export…")
        self.export_button.setProperty("compact", True)
        self.export_button.clicked.connect(self._emit_export)

        transfer_row.addWidget(self.import_button, 1)
        transfer_row.addWidget(self.export_button, 1)
        layout.addLayout(transfer_row)

        self.detail_label = QLabel()
        self.detail_label.setProperty("secondary", True)
        self.detail_label.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        self.feedback_label = QLabel()
        self.feedback_label.setProperty("secondary", True)
        self.feedback_label.setTextFormat(Qt.TextFormat.PlainText)
        self.feedback_label.setWordWrap(True)
        self.feedback_label.hide()
        layout.addWidget(self.feedback_label)

        self.set_presets(())
        self.set_language("en")
        self._update_buttons()

    def selected_preset_id(self) -> str | None:
        item = self.list_widget.currentItem()
        if item is None:
            return None
        value = item.data(Qt.ItemDataRole.UserRole)
        return value if isinstance(value, str) and value else None

    def selected_preset(self) -> EditPreset | None:
        preset_id = self.selected_preset_id()
        if preset_id is None:
            return None
        return find_preset(self._presets, preset_id, include_builtin=True)

    def set_photo_open(self, photo_open: bool) -> None:
        self._photo_open = bool(photo_open)
        self._update_buttons()

    def _style_user_item(self, item: QListWidgetItem, preset: EditPreset) -> None:
        stamp = preset.created_utc[:19].replace("T", " ") + " UTC"
        summary = preset_summary_text(preset, lang=self._lang)
        item.setText(preset.name)
        item.setToolTip(f"{preset.name}\n{summary}\n{stamp}")

    def _style_header_item(self, item: QListWidgetItem) -> None:
        zh = self._lang == "zh"
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setForeground(QColor("#9a9a9a"))
        item.setText("── 内置起步预设（只读）──" if zh else "── Starter looks (read-only) ──")
        item.setToolTip(
            "内置起步预设不占用 64 个自定义预设名额，可一键应用并在单步撤销内调整。"
            if zh
            else "Built-in starter looks never count toward your 64 saved user preset slots."
        )

    def _style_builtin_item(self, item: QListWidgetItem, preset: EditPreset) -> None:
        zh = self._lang == "zh"
        display_name = preset_display_name(preset, lang=self._lang)
        badge = "[内置]" if zh else "[Built-in]"
        desc = preset_description(preset, lang=self._lang)
        summary = preset_summary_text(preset, lang=self._lang)
        item.setForeground(QColor("#d4e4f7"))
        item.setText(f"{badge} {display_name}")
        item.setToolTip(f"{badge} {display_name}\n{desc}\n{summary}")

    def set_presets(self, presets, *, selected_id: str | None = None) -> None:
        previous_selected = selected_id if selected_id is not None else self.selected_preset_id()
        self._presets = tuple(presets)

        self._syncing = True
        try:
            self.list_widget.clear()
            target_row = -1
            for index, preset in enumerate(self._presets):
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, preset.id)
                item.setData(Qt.ItemDataRole.UserRole + 1, "user")
                self._style_user_item(item, preset)
                self.list_widget.addItem(item)
                if preset.id == previous_selected:
                    target_row = index

            if self._builtin_presets:
                header_item = QListWidgetItem()
                header_item.setData(Qt.ItemDataRole.UserRole, None)
                header_item.setData(Qt.ItemDataRole.UserRole + 1, "header")
                self._style_header_item(header_item)
                self.list_widget.addItem(header_item)

                for offset, preset in enumerate(self._builtin_presets):
                    row = len(self._presets) + 1 + offset
                    item = QListWidgetItem()
                    item.setData(Qt.ItemDataRole.UserRole, preset.id)
                    item.setData(Qt.ItemDataRole.UserRole + 1, "builtin")
                    self._style_builtin_item(item, preset)
                    self.list_widget.addItem(item)
                    if preset.id == previous_selected:
                        target_row = row

            if target_row < 0:
                if self._presets:
                    target_row = len(self._presets) - 1
                elif self._builtin_presets:
                    target_row = len(self._presets) + 1
            if target_row >= 0:
                self.list_widget.setCurrentRow(target_row)
        finally:
            self._syncing = False

        self.count_label.setText(f"{len(self._presets)} / {MAX_PRESETS}")
        self._update_detail()
        self._update_buttons()

    def set_feedback(self, text: str, *, error: bool = False) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            self.feedback_label.clear()
            self.feedback_label.hide()
            return
        self.feedback_label.setStyleSheet(
            "color:#ef9a9a; font-size:12px;" if error else "color:#79afff; font-size:12px;"
        )
        self.feedback_label.setText(cleaned)
        self.feedback_label.show()

    def clear_name_input(self) -> None:
        self.name_input.clear()

    def _update_detail(self) -> None:
        zh = self._lang == "zh"
        selected = self.selected_preset()
        if selected is not None:
            summary = preset_summary_text(selected, lang=self._lang)
            if selected.is_builtin:
                desc = preset_description(selected, lang=self._lang)
                self.detail_label.setText(
                    f"内置起步预设 · {desc} · {summary}（保留裁剪、污点、畸变/色差与目标）"
                    if zh
                    else f"Built-in starter · {desc} · {summary} (keeps crop, spots, distortion/CA & goal)"
                )
            else:
                self.detail_label.setText(
                    f"包含：{summary}（保留裁剪、污点、畸变/色差与目标）"
                    if zh
                    else f"Look: {summary} (keeps crop, spots, distortion/CA & goal)"
                )
        elif self._presets or self._builtin_presets:
            self.detail_label.setText("请选择预设。" if zh else "Select a preset.")
        else:
            self.detail_label.setText(
                "保存当前影调/色彩/曲线/细节为本地可复用预设，绝不影响原始 RAW。"
                if zh
                else "Save current tone, color, curve & detail as a local preset (never alters RAWs)."
            )

    def set_language(self, lang: str) -> None:
        self._lang = "zh" if str(lang).lower().startswith("zh") else "en"
        zh = self._lang == "zh"
        self.header_label.setText("调色预设" if zh else "Look presets")
        self.count_label.setToolTip(
            f"已保存的用户预设数量（最多 {MAX_PRESETS} 个；内置起步预设不占名额）。"
            if zh
            else f"Saved user presets (up to {MAX_PRESETS}; built-in starter looks do not count toward the limit)."
        )
        self.name_input.setPlaceholderText(
            "输入预设名称（如：暖调胶片）" if zh else "Preset name (e.g. Warm film)"
        )
        self.name_input.setAccessibleName("调色预设名称" if zh else "Look preset name")
        self.save_button.setText("保存" if zh else "Save")
        self.save_button.setAccessibleName("保存调色预设" if zh else "Save look preset")
        self.save_button.setToolTip(
            "将当前照片的影调、色彩、曲线、混色器、色彩分级、细节与暗角保存为本地可复用预设（不含裁剪、污点、畸变与色差）。"
            if zh
            else "Save current look (tone, color, curve, HSL, grading, detail, vignette) as a reusable local preset without crop, spots, distortion, or CA."
        )
        self.list_widget.setAccessibleName("已保存与内置调色预设列表" if zh else "Saved and built-in look presets")
        self.include_wb_checkbox.setText("应用白平衡" if zh else "Apply WB")
        self.include_wb_checkbox.setAccessibleName("应用预设中的白平衡" if zh else "Apply white balance from preset")
        self.include_wb_checkbox.setToolTip(
            "勾选后同时应用预设记录的白平衡设置（默认保留目标照片当前白平衡）。"
            if zh
            else "Also apply white balance stored in the preset (default keeps the active photo's white balance)."
        )
        self.include_local_checkbox.setText("应用局部蒙版" if zh else "Apply masks")
        self.include_local_checkbox.setAccessibleName("应用预设中的局部蒙版" if zh else "Apply local masks from preset")
        self.include_local_checkbox.setToolTip(
            "勾选后同时应用预设记录的局部蒙版（默认保留目标照片当前蒙版）。"
            if zh
            else "Also apply local gradient/brush masks stored in the preset (default keeps existing masks)."
        )
        self.apply_button.setText("应用" if zh else "Apply")
        self.apply_button.setAccessibleName("应用选中调色预设" if zh else "Apply selected look preset")
        self.apply_button.setToolTip(
            "将选中预设的非破坏性调色外观应用到当前照片（单步 Ctrl+Z 可撤销）。"
            if zh
            else "Apply the selected look preset to the open photo in one Undo step."
        )
        self.rename_button.setText("重命名" if zh else "Rename")
        self.rename_button.setAccessibleName("重命名选中预设" if zh else "Rename selected preset")
        self.rename_button.setToolTip(
            "修改选中用户预设的显示名称（内置起步预设为只读；不改动当前照片参数）。"
            if zh
            else "Rename the selected user preset without changing photo edits (built-in starter looks are read-only)."
        )
        self.delete_button.setText("删除" if zh else "Delete")
        self.delete_button.setAccessibleName("删除选中预设" if zh else "Delete selected preset")
        self.delete_button.setToolTip(
            "从本地预设库移除选中用户预设（内置起步预设为只读；不改动当前照片参数）。"
            if zh
            else "Delete the selected user preset from your local library without changing photo edits (built-in starter looks are read-only)."
        )
        self.import_button.setText("导入…" if zh else "Import…")
        self.import_button.setAccessibleName("导入预设包" if zh else "Import preset bundle")
        self.import_button.setToolTip(
            "从便携 JSON 预设包文件导入用户预设（同名自动编号，绝不覆盖现有预设）。"
            if zh
            else "Import look presets from a portable JSON preset bundle file (auto-numbers duplicates without overwriting)."
        )
        self.export_button.setText("导出…" if zh else "Export…")
        self.export_button.setAccessibleName("导出预设包" if zh else "Export preset bundle")
        self.export_button.setToolTip(
            "将当前所有用户预设导出为便携 JSON 预设包文件（绝不覆盖 RAW 或内部配置文件）。"
            if zh
            else "Export your saved user presets to a portable JSON preset bundle file."
        )
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if item is None:
                continue
            kind = item.data(Qt.ItemDataRole.UserRole + 1)
            preset_id = item.data(Qt.ItemDataRole.UserRole)
            if kind == "header":
                self._style_header_item(item)
            elif kind == "builtin" and isinstance(preset_id, str):
                preset = find_preset(self._presets, preset_id, include_builtin=True)
                if preset is not None:
                    self._style_builtin_item(item, preset)
            elif kind == "user" and isinstance(preset_id, str):
                preset = find_preset(self._presets, preset_id, include_builtin=False)
                if preset is not None:
                    self._style_user_item(item, preset)
        self._update_detail()
        self._update_buttons()

    def _update_buttons(self) -> None:
        panel_enabled = self.isEnabled()
        selected = self.selected_preset()
        has_selection = selected is not None
        is_user_selection = selected is not None and not selected.is_builtin
        at_limit = len(self._presets) >= MAX_PRESETS
        can_save = panel_enabled and self._photo_open and not at_limit
        self.name_input.setEnabled(panel_enabled and self._photo_open)
        self.save_button.setEnabled(can_save)
        self.list_widget.setEnabled(panel_enabled)
        self.include_wb_checkbox.setEnabled(panel_enabled and self._photo_open)
        self.include_local_checkbox.setEnabled(panel_enabled and self._photo_open)
        self.apply_button.setEnabled(panel_enabled and self._photo_open and has_selection)
        self.rename_button.setEnabled(panel_enabled and is_user_selection)
        self.delete_button.setEnabled(panel_enabled and is_user_selection)
        self.import_button.setEnabled(panel_enabled and not at_limit)
        self.export_button.setEnabled(panel_enabled and bool(self._presets))

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._update_buttons()

    def _selection_changed(self, _current, _previous) -> None:
        self._update_detail()
        self._update_buttons()

    def _on_item_double_clicked(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        preset_id = item.data(Qt.ItemDataRole.UserRole)
        if not (isinstance(preset_id, str) and preset_id):
            return
        if self.isEnabled() and self._photo_open:
            self.applyRequested.emit(
                preset_id,
                self.include_wb_checkbox.isChecked(),
                self.include_local_checkbox.isChecked(),
            )

    def _emit_save(self) -> None:
        if self.isEnabled() and self._photo_open:
            self.saveRequested.emit(self.name_input.text())

    def _emit_apply(self) -> None:
        preset_id = self.selected_preset_id()
        if self.isEnabled() and self._photo_open and preset_id:
            self.applyRequested.emit(
                preset_id,
                self.include_wb_checkbox.isChecked(),
                self.include_local_checkbox.isChecked(),
            )

    def _emit_rename(self) -> None:
        preset_id = self.selected_preset_id()
        if self.isEnabled() and preset_id:
            self.renameRequested.emit(preset_id)

    def _emit_delete(self) -> None:
        preset_id = self.selected_preset_id()
        if self.isEnabled() and preset_id:
            self.deleteRequested.emit(preset_id)

    def _emit_import(self) -> None:
        if self.isEnabled():
            self.importRequested.emit()

    def _emit_export(self) -> None:
        if self.isEnabled() and self._presets:
            self.exportRequested.emit()
