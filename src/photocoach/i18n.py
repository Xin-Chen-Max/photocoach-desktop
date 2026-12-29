"""Bilingual (Chinese / English) UI localization and parameter label translation."""
from __future__ import annotations

import re

from .platform_support import native_shortcut_text

_CURRENT_LANG = "en"

WB_HINTS = {
    "choose": ("Choose Camera WB, or adjust Warmth and Tint then Apply.",
               "选择相机白平衡，或调节色温、色调后点击“应用白平衡”。"),
    "camera": ("Draft · Apply to restore camera white balance.",
               "草稿 · 点击“应用白平衡”恢复相机白平衡。"),
    "custom": ("Draft · Apply white balance to update the photo. Warmth and Tint are relative sensor adjustments.",
               "草稿 · 点击“应用白平衡”更新画面。色温和色调反映相对增益。"),
    "invalid": ("Draft out of range · Reduce Warmth or Tint toward zero before applying.",
                "草稿超出增益范围 · 请将色温或色调往 0 调，再应用白平衡。"),
    "sample": ("Sample applied · Undo to restore the previous balance. Check that the patch was neutral.",
               "采样已应用 · 确认采样区为中性灰白，撤销可恢复上一次白平衡。"),
    "applied": ("White balance applied · Warmth and Tint show relative changes. Click Apply after editing.",
                "白平衡已应用 · 色温和色调为相对值。修改后请点击“应用白平衡”。"),
}

_BUDGET_REASON_EXACT_ZH: dict[str, str] = {
    "Session request limit reached (failed and in-flight calls count).":
        "当前会话请求次数已达上限（失败和进行中的请求均计入次数）。",
    "Earlier session costs are unknown; a dollar cap cannot authorize another request.":
        "本会话此前请求的费用未知，金额上限无法授权新的请求。",
    "Session dollar allocation limit reached. Actual provider charges may differ.":
        "当前会话金额预算上限已达（实际服务商计费可能不同）。",
    "Run dollar allocation limit reached. Actual provider charges may differ.":
        "本次运行已达金额预算上限（实际服务商计费可能不同）。",
    "A run dollar limit requires a positive per-call reservation.":
        "设置单次运行预算前，请先设置大于零的每次请求预留金额。",
}
_BUDGET_CALLS_SHORTFALL_RE = re.compile(
    r"^Session request limit allows (\d+) more calls?, fewer than the selected (\d+) agent turns\.$"
)
_BUDGET_USD_SHORTFALL_RE = re.compile(
    r"^Session dollar allocation limit cannot cover up to (\d+) agent turns\. Reduce max turns or raise the budget\.$"
)


def localize_budget_reason(reason: str, *, zh: bool) -> str:
    """Translate known SessionBudget limit messages cleanly while keeping unknown text literal."""
    cleaned = str(reason or "").strip()
    if not zh or not cleaned:
        return cleaned
    exact = _BUDGET_REASON_EXACT_ZH.get(cleaned)
    if exact is not None:
        return exact
    match_calls = _BUDGET_CALLS_SHORTFALL_RE.match(cleaned)
    if match_calls is not None:
        return (
            f"当前会话剩余额度仅允许再发起 {match_calls.group(1)} 次请求，"
            f"少于所选的 {match_calls.group(2)} 轮智能体上限。"
        )
    match_usd = _BUDGET_USD_SHORTFALL_RE.match(cleaned)
    if match_usd is not None:
        return (
            f"当前会话金额预算上限不足以覆盖最多 {match_usd.group(1)} 轮智能体请求，"
            "请减少轮数上限或提高预算。"
        )
    return cleaned

PARAM_NAMES_ZH: dict[str, str] = {
    "Exposure": "曝光 Exposure",
    "Contrast": "对比度 Contrast",
    "Highlights": "高光 Highlights",
    "Shadows": "阴影 Shadows",
    "Whites": "白色 Whites",
    "Blacks": "黑色 Blacks",
    "Vibrance": "自然饱和度 Vibrance",
    "Saturation": "饱和度 Saturation",
    "Warmth": "色温 Warmth",
    "Tint": "色调 Tint",
    "Feather": "羽化 Feather",
    "Angle": "角度 Angle",
    "Brush size": "画笔大小 Brush size",
    "Brush feather": "画笔羽化 Brush feather",
    "Luma min": "亮度下限 Luma min",
    "Luma max": "亮度上限 Luma max",
    "Range feather": "范围羽化 Range feather",
    "Spot size": "污点大小 Spot size",
    "Opacity": "不透明度 Opacity",
    "Distortion": "畸变 Distortion",
    "Vignetting": "暗角 Vignetting",
    "CA Red/Cyan": "红青色差 CA Red/Cyan",
    "CA Blue/Yellow": "蓝黄色差 CA Blue/Yellow",
    "Sharpening": "锐化 Sharpening",
    "Edge masking": "边缘蒙版 Edge masking",
    "Luminance NR": "明度降噪 Luminance NR",
    "Color NR": "彩色降噪 Color NR",
    "Hue": "色相 Hue",
    "Lightness": "明度 Lightness",
    "Luminance": "明度 Luminance",
    "Blend": "混合 Blend",
    "Balance": "平衡 Balance",
    "Midtones": "中间调 Midtones",
    "White balance": "白平衡 White balance",
    "Crop and straighten": "裁剪与拉直 Crop & straighten",
    "RGB curve": "RGB 曲线 RGB curve",
    "Lens corrections": "镜头校正 Lens corrections",
    "Detail": "细节与降噪 Detail",
    "Color Mixer": "混色器 Color Mixer",
    "Color Grading": "色彩分级 Color Grading",
    "Local adjustments": "局部蒙版与光束 Local",
    "Spot removal": "污点修复 Spots",
    "Presets": "调色预设 Presets",
    "Base rendering": "基础渲染 Base rendering",
}

_GROUP_SUBJECT_ZH: dict[str, str] = {
    "Shadows": "阴影",
    "Midtones": "中间调",
    "Highlights": "高光",
    "Red": "红色",
    "Orange": "橙色",
    "Yellow": "黄色",
    "Green": "绿色",
    "Aqua": "浅绿",
    "Blue": "蓝色",
    "Purple": "紫色",
    "Magenta": "洋红",
}

_GROUP_FIELD_ZH: dict[str, str] = {
    "Hue": "色相",
    "Saturation": "饱和度",
    "Lightness": "明度",
    "Luminance": "明度",
    "Blend": "混合",
    "Balance": "平衡",
}

SLIDER_TOOLTIPS_ZH: dict[str, str] = {
    "Exposure": "全局线性曝光补偿（-5.00 至 +5.00 EV）。双击滑块归零。",
    "Highlights": "全局亮度加权高光调节（正提亮、负压暗，0 为中性；无法找回 RAW 硬件溢出）。双击滑块归零。",
    "Shadows": "全局亮度加权阴影调节（正提亮、负压暗，0 为中性；无法恢复死黑噪点外细节）。双击滑块归零。",
    "Whites": "共享 RGB 白点边界塑形（正提亮、负压暗，0 为中性）。双击滑块归零。",
    "Blacks": "共享 RGB 黑点边界塑形（正提亮、负压暗，0 为中性）。双击滑块归零。",
    "Contrast": "中灰轴 S 曲线对比度（-1.00 至 +1.00，0 为中性）。双击滑块归零。",
    "Warmth": "色温正值偏暖，负值偏冷。双击只将色温草稿归零。点击“应用白平衡”后生效。",
    "Tint": "色调正值偏品红，负值偏绿。双击只将色调草稿归零。点击“应用白平衡”后生效。",
    "Vibrance": "优先提升低饱和色彩，保护已高饱和区域（无皮肤选区；0 为中性）。双击滑块归零。",
    "Saturation": "全局色彩饱和度乘数（0.00 灰度、1.00 中性、2.00 鲜艳）。双击恢复默认（1.00）。",
    "Brush size": "下一笔的画笔半径，占画面短边的 0.5% 至 35%。双击恢复默认值 6%。",
    "Brush feather": "画笔边缘柔化羽化（0% 硬边，100% 中心渐隐）。双击恢复默认（50%）。",
    "Local gradient Exposure": "当前选中蒙版内的局部曝光偏移（-3.00 至 +3.00 EV）。双击滑块归零。",
    "Local gradient Highlights": "当前选中蒙版内的局部高光调节（-1.00 至 +1.00）。双击滑块归零。",
    "Local gradient Shadows": "当前选中蒙版内的局部阴影调节（-1.00 至 +1.00）。双击滑块归零。",
    "Local gradient Warmth": "当前选中蒙版内的局部冷暖色调偏移（-1.00 至 +1.00）。双击滑块归零。",
    "Radial feather": "径向椭圆边缘柔化过渡（0% 硬边，100% 中心渐隐）。双击恢复默认（50%）。",
    "Radial angle": "径向光束倾斜角度（-90° 至 +90°）。双击滑块归零。",
    "Mask luma minimum": "蒙版生效的最低感知亮度阈值（0% 阴影，100% 高白）。双击滑块归零。",
    "Mask luma maximum": "蒙版生效的最高感知亮度阈值（调低可避开明亮天空光晕）。双击恢复默认（100%）。",
    "Mask luma feather": "亮度范围上下界限的平滑羽化宽度。双击恢复默认（15%）。",
    "Color Mixer Hue": "调整所选色带的色相偏移（-30° 至 +30°）。双击滑块归零。",
    "Color Mixer Saturation": "调整所选色带的饱和度（-100 至 +100）。双击滑块归零。",
    "Color Mixer Lightness": "调整所选色带的 HSL 明度（-100 至 +100）。双击滑块归零。",
    "Color Grading Hue": "当前调色分区的色相角度（0° 至 359°；饱和度 > 0% 时可见）。双击滑块归零。",
    "Color Grading Saturation": "当前调色分区的着色浓度（0% 至 100%，0% 为中性）。双击滑块归零。",
    "Color Grading Luminance": "当前调色分区的显示明度偏移（-100 至 +100）。双击滑块归零。",
    "Color Grading Blend": "阴影、中间调与高光分区的过渡融合宽度（0% 至 100%，默认 50%）。双击恢复默认（50%）。",
    "Color Grading Balance": "控制分区重心偏向高光（正值）或阴影（负值），0 为中性。双击滑块归零。",
}


def get_language() -> str:
    return _CURRENT_LANG


def set_global_language(lang: str) -> str:
    global _CURRENT_LANG
    _CURRENT_LANG = "zh" if str(lang).lower().startswith("zh") else "en"
    return _CURRENT_LANG


def translate_parameter_name(name: str, lang: str | None = None) -> str:
    active = lang or _CURRENT_LANG
    if active == "zh":
        return PARAM_NAMES_ZH.get(name, name)
    return name


def translate_control_title(name: str, lang: str | None = None) -> str:
    """Translate control/history titles cleanly, including Color Mixer and Color Grading sub-controls."""
    active = lang or _CURRENT_LANG
    if active != "zh":
        return name
    if name in PARAM_NAMES_ZH:
        return PARAM_NAMES_ZH[name]
    for prefix, zh_prefix in (("Color Grading · ", "色彩分级"), ("Color Mixer · ", "混色器")):
        if name.startswith(prefix):
            rest = name.removeprefix(prefix)
            parts = rest.split(" ", 1)
            if len(parts) == 2 and parts[0] in _GROUP_SUBJECT_ZH and parts[1] in _GROUP_FIELD_ZH:
                return f"{zh_prefix} · {_GROUP_SUBJECT_ZH[parts[0]]}{_GROUP_FIELD_ZH[parts[1]]} {rest}"
            if rest in _GROUP_SUBJECT_ZH:
                return f"{zh_prefix} · {_GROUP_SUBJECT_ZH[rest]} {rest}"
            if rest in _GROUP_FIELD_ZH:
                return f"{zh_prefix} · {_GROUP_FIELD_ZH[rest]} {rest}"
            return f"{zh_prefix} · {rest}"
    return translate_parameter_name(name, active)


def tr(en_text: str, zh_text: str, lang: str | None = None) -> str:
    active = lang or _CURRENT_LANG
    return zh_text if active == "zh" else en_text


AGENT_REASONING = "Reasoning and selecting tools"
AGENT_FINALIZING = "Finalizing structured guidance"
AGENT_RETRY_WAIT = "Waiting to retry after a rate limit"
_AGENT_STEPS = {
    AGENT_REASONING: (AGENT_REASONING, "正在推理并选择工具"),
    AGENT_FINALIZING: (AGENT_FINALIZING, "正在生成结构化修图建议"),
    AGENT_RETRY_WAIT: (AGENT_RETRY_WAIT, "请求触发限流，正在等待重试"),
    "Single-turn verified analysis": ("Single-turn verified analysis", "单轮分析与本地验证"),
    "inspect_region_100pct": ("100% crop", "100% 局部查验"),
    "inspect_raw_headroom": ("RAW headroom", "RAW 高光余量"),
    "analyze_color_zones": ("color zones", "色彩分区"),
    "inspect_region_diagnostics": ("region diagnostics", "局部区域诊断"),
    "detect_scene_lighting_anchors": ("lighting anchors", "光源锚点"),
    "build_lighting_rig": ("3D lighting rig", "3D 布光配方"),
    "search_editing_playbook": ("playbook search", "知识库检索"),
    "inspect_presets_and_snapshots": ("presets & snapshots", "预设与快照目录"),
    "propose_and_preview_trial": ("sandbox trial", "沙盒试调"),
}


def agent_step_label(name: str, zh: bool) -> str:
    pair = _AGENT_STEPS.get(name)
    return pair[1 if zh else 0] if pair else str(name)


def agent_retry_notice(lang: str | None = None) -> str:
    return tr(
        "From turn 2, each rate-limited turn may retry once.",
        "从第 2 轮起，遇到限流时每轮最多重试 1 次。",
        lang,
    )


def apply_workspace_language(window, lang: str) -> None:
    """Switch all MainWindow controls between English ('en') and Chinese ('zh')."""
    active = set_global_language(lang)
    zh = active == "zh"

    if hasattr(window, "home"):
        window.home.set_language(active)
        window.home_button.setAccessibleName("PhotoCoach 首页" if zh else "PhotoCoach home")
        window.home_button.setToolTip("返回首页并保留当前编辑" if zh else "Return home and keep this edit open")
    if hasattr(window, "lang_button"):
        window.lang_button.blockSignals(True)
        window.lang_button.setChecked(zh)
        window.lang_button.setText("EN / 中文" if zh else "中文 / EN")
        window.lang_button.setToolTip(
            "切换界面与教练语言为英文 (Switch UI & Coach to English)"
            if zh
            else "Switch UI & Coach language between Chinese and English (切换中英双语)"
        )
        window.lang_button.blockSignals(False)

    # Top Toolbar
    window.open_button.setText("打开" if zh else "Open")
    window.open_button.setAccessibleName("打开 RAW 照片" if zh else "Open RAW photo")
    window.open_button.setToolTip("打开 RAW 照片或工程" if zh else "Open RAW photo or project")
    if hasattr(window, "open_raw_action"):
        window.open_raw_action.setText("打开 RAW 照片…" if zh else "Open RAW…")
    if hasattr(window, "open_project_button"):
        window.open_project_button.setText("打开工程…" if zh else "Open project…")
    if hasattr(window, "open_batch_action"):
        window.open_batch_action.setText("批量自动修图与保存…" if zh else "Batch auto-retouch…")
    if hasattr(window, "batch_button"):
        window.batch_button.setText("批量修图…" if zh else "Batch…")
        window.batch_button.setAccessibleName("批量自动修图与保存" if zh else "Batch auto-retouch and save")
        window.batch_button.setToolTip(
            "选择文件夹或多张照片，执行带验证闸门的批量自动修图并同时保存成品图与 .photocoach 工程（原片只读）。"
            if zh
            else "Select a folder or multiple photos for automated verified AI retouching and auto-saving (originals stay read-only)."
        )
    if getattr(window, "_batch_dialog", None) is not None:
        window._batch_dialog.set_language(lang)
    window.undo_button.setText("撤销" if zh else "Undo")
    window.redo_button.setText("重做" if zh else "Redo")
    for button in (window.undo_button, window.redo_button):
        button.setAccessibleName(button.text())
        button.setToolTip(button.text())
    window.save_project_button.setText("保存工程" if zh else "Save project")
    window.save_project_button.setToolTip(native_shortcut_text(
        "将无损编辑参数、快照与审计历史保存为 .photocoach 工程文件（Ctrl+S）。原始照片保持只读。"
        if zh
        else "Save non-destructive edits, snapshots, and audit history to a .photocoach project file (Ctrl+S). Originals stay read-only."
    ))
    window.photo_info_button.setText("信息" if zh else "Info")
    window.photo_info_button.setAccessibleName("照片信息" if zh else "Photo information")
    window.photo_info_button.setToolTip("尺寸与拍摄信息" if zh else "Dimensions and shooting information")
    window.export_button.setText("导出成片" if zh else "Export image")
    window.export_button.setToolTip(
        "渲染并导出最终 JPEG 或 16 位 TIFF 成片至新文件（原始照片保持只读）"
        if zh
        else "Render and export a finished JPEG or 16-bit TIFF image to a new file (originals stay read-only)."
    )
    window.more_button.setText("更多" if zh else "More")
    if hasattr(window, "preview_details_action"):
        window.preview_details_action.setText("预览与渲染详情…" if zh else "Preview details…")
    if hasattr(window, "shortcuts_action"):
        window.shortcuts_action.setText("快捷键与编辑帮助…" if zh else "Keyboard shortcuts…")
    if hasattr(window, "report_button"):
        window.report_button.setText("保存诊断报告…" if zh else "Save diagnostics…")
    if not window.store.current or window.filename.text() in ("No photo open", "未打开照片"):
        window.filename.setText("未打开照片" if zh else "No photo open")
    if hasattr(window, "unsaved_label"):
        window.unsaved_label.setText("● 未保存" if zh else "● Unsaved")
        window.unsaved_label.setAccessibleName("存在未保存的工程修改" if zh else "Unsaved project changes")
        window.unsaved_label.setToolTip(native_shortcut_text(
            "当前照片有未保存的工程修改，点击“保存工程”(Ctrl+S) 保存 .photocoach 工程文件。"
            if zh
            else "This photo has unsaved project changes. Click Save project (Ctrl+S) to save a .photocoach project file."
        ))
    if hasattr(window, "coach_dock_close_button"):
        window.coach_dock_close_button.setText("收起" if zh else "Hide")
        window.coach_dock_close_button.setAccessibleName("收起右侧 AI 教练栏" if zh else "Hide Coach side dock")
        window.coach_dock_close_button.setToolTip(
            "收起右侧 AI 教练栏以释放更多照片显示空间。"
            if zh
            else "Collapse the Coach side dock to maximize photo space."
        )

    # Canvas Toolbar
    fit_text = "适应窗口" if zh else "Fit"
    window.fit_button.setText(fit_text)
    fit_w = max(44, window.fit_button.fontMetrics().horizontalAdvance(fit_text) + 22)
    window.fit_button.setMinimumWidth(fit_w)
    window.fit_button.updateGeometry()
    window.fit_button.setAccessibleName("适应窗口" if zh else "Fit photo to canvas")
    window.fit_button.setToolTip(
        "将整张照片缩放至适应当前视口（或双击画布切换）。"
        if zh
        else "Fit whole photo to the viewport (or double-click canvas)."
    )
    window.actual_size_button.setAccessibleName("缩放到 100%" if zh else "Zoom to 100%")
    window.actual_size_button.setToolTip(
        "按 1:1 物理像素查看原生细节（100% 缩放）。"
        if zh
        else "Inspect native 1:1 pixels (100% zoom)."
    )
    if hasattr(window, "zoom_preset_button"):
        window.zoom_preset_button.setAccessibleName("缩放预设" if zh else "Zoom presets")
        window.zoom_preset_button.setToolTip(
            "选择画布缩放预设（适应窗口、50%、100%、200%）"
            if zh
            else "Choose canvas zoom preset (Fit, 50%, 100%, 200%)"
        )
    if hasattr(window, "preview"):
        window.preview.setAccessibleName("照片画布" if zh else "Photo canvas")
    if hasattr(window, "loupe_label"):
        window.loupe_label.setAccessibleName("像素 RGB 与亮度读数" if zh else "Pixel RGB and luminance readout")
    if hasattr(window, "base_rendering"):
        window.base_rendering.setAccessibleName("基础渲染" if zh else "Base rendering")
    if hasattr(window, "wb_mode"):
        window.wb_mode.setAccessibleName("白平衡模式" if zh else "White balance mode")
    if hasattr(window, "color_mixer"):
        window.color_mixer.color.setAccessibleName("混色器颜色通道" if zh else "Color Mixer color band")
    if hasattr(window, "curve"):
        window.curve.set_language(active)
    if hasattr(window, "history_list"):
        window.history_list.setAccessibleName("编辑历史" if zh else "Edit history")
    if hasattr(window, "tabs"):
        window.tabs.setAccessibleName("调色编辑与历史记录选项卡" if zh else "Edit and History tabs")
        window.tabs.tabBar().setAccessibleName("工作区选项卡" if zh else "Workspace tabs")
    if hasattr(window, "snapshots_panel"):
        window.snapshots_panel.name_input.setAccessibleName("快照名称" if zh else "Snapshot name")
        window.snapshots_panel.list_widget.setAccessibleName("已保存快照列表" if zh else "Saved snapshots")
    if hasattr(window, "local_gradients"):
        window.local_gradients.list.setAccessibleName("局部蒙版列表" if zh else "Selected local mask")
        window.local_gradients.new_shape.setAccessibleName("新建蒙版形状" if zh else "New mask shape")
        window.local_gradients.name.setAccessibleName("蒙版名称" if zh else "Gradient name")
    if hasattr(window, "spots_editor"):
        window.spots_editor.list.setAccessibleName("污点修复列表" if zh else "Selected spot")
    if hasattr(window, "gains"):
        gain_acc_names = (
            ("白平衡红通道增益", "白平衡绿通道增益", "白平衡蓝通道增益")
            if zh
            else ("White balance Red gain", "White balance Green gain", "White balance Blue gain")
        )
        for spin, acc_name in zip(window.gains, gain_acc_names):
            spin.setAccessibleName(acc_name)
    if hasattr(window, "goal"):
        window.goal.setAccessibleName("编辑目标" if zh else "Editing goal")
    if hasattr(window, "question"):
        window.question.setAccessibleName("向 AI 教练提问" if zh else "Question for coach")
    if hasattr(window, "zoom_preset_actions") and "fit" in window.zoom_preset_actions:
        window.zoom_preset_actions["fit"].setText("适应窗口" if zh else "Fit")
    window.clipping.setText("溢出警告" if zh else "Clipping")
    window.clipping.setAccessibleName("显示 SDR 溢出警示覆盖层" if zh else "Show SDR clipping overlay")
    window.clipping.setToolTip(
        "显示 SDR 溢出警示：红色表示任意通道达到 255，蓝色表示三通道均为 0。若需区分 R/G/B 单通道高光溢出，请开启直方图右上角“分通道”。缩小预览可能漏检微小区域；不代表 RAW 原片硬件溢出或不可恢复。叠加层不会导出或发送给 AI。"
        if zh
        else "Displayed SDR limits: red = any channel at 255; blue = all channels at 0. "
        "For per-channel R/G/B highlight clipping, use RGB tint on the Histogram header. "
        "Reduced previews can miss small clipped regions. Not RAW clipping or recoverability. "
        "Overlays are never exported or sent to AI."
    )
    if hasattr(window, "compare_group_label"):
        window.compare_group_label.setText("对比" if zh else "Compare")
    if hasattr(window, "compare_group"):
        window.compare_group.setAccessibleName("前后对比工具组" if zh else "Before and After comparison controls")
    window.compare.setText("原片" if zh else "Before")
    window.compare.setAccessibleName("查看原片对比基准" if zh else "Show before reference")
    window.compare.setToolTip(
        "查看对比基准（默认显示拍照原片机内直出图，也可通过右侧下拉菜单切换为 RAW 初始显影或查看完整未裁剪原片）。"
        if zh
        else "View the Before reference (Camera as-shot embedded JPEG by default, or RAW initial development). "
        "Use the arrow menu to switch reference or view the full uncropped original."
    )
    if hasattr(window, "compare_ref_button"):
        window.compare_ref_button.setAccessibleName("对比基准选项" if zh else "Comparison reference options")
        window.compare_ref_button.setToolTip(
            "切换对比参考源（拍照原片机内直出 / RAW 初始显影），或切换查看完整未裁剪原片。"
            if zh
            else "Switch Before reference between Camera as-shot (embedded JPEG) and RAW initial development, "
            "or view the full uncropped original."
        )
    if hasattr(window, "compare_ref_actions"):
        if "camera_as_shot" in window.compare_ref_actions:
            window.compare_ref_actions["camera_as_shot"].setText(
                "拍照原片（机内直出）" if zh else "Camera as-shot (embedded JPEG)"
            )
        if "raw_baseline" in window.compare_ref_actions:
            window.compare_ref_actions["raw_baseline"].setText(
                "RAW 初始显影" if zh else "RAW initial development"
            )
    if hasattr(window, "compare_uncropped_action"):
        window.compare_uncropped_action.setText(
            "查看完整未裁剪原片" if zh else "Full uncropped original"
        )
    window.edited_button.setText("修后" if zh else "After")
    window.edited_button.setAccessibleName("查看编辑后效果" if zh else "Show after edited photo")
    window.edited_button.setToolTip("查看当前调色后的照片效果。" if zh else "Show your current edited photo (After).")
    if hasattr(window, "split_compare_button"):
        window.split_compare_button.setText("分屏" if zh else "Split")
        window.split_compare_button.setAccessibleName("分屏对比" if zh else "Split comparison")
        window.split_compare_button.setToolTip(
            "在任意缩放下拖动分割线，实时对比原片（或当前快照）与修后效果。"
            if zh
            else "Drag the vertical divider on the photo to compare Before (Baseline or active A/B snapshot) against After at any zoom."
        )
    if hasattr(window, "hold_before_button"):
        window.hold_before_button.setText("按住" if zh else "Hold")
        window.hold_before_button.setToolTip(
            "按住按钮（或长按 \\ 键）临时查看原片或当前参考快照。"
            if zh
            else "Press and hold (or hold \\ key) to temporarily peek Before (Baseline or active snapshot)."
        )
    window.composition_button.setText("裁剪 / 拉直" if zh else "Crop / Straighten")
    window.composition_button.setAccessibleName("裁剪与拉直" if zh else "Crop and straighten")
    window.composition_button.setToolTip(
        "裁剪与拉直（可旋转 ±15°）。无损非破坏性编辑，原始 RAW 始终只读。"
        if zh
        else "Crop and straighten (rotate up to ±15°). Non-destructive; the original RAW is never modified."
    )
    if hasattr(window, "canvas_hint_label"):
        window._refresh_focus_button()
        window.canvas_hint_label.setText(native_shortcut_text(
            "Ctrl + 滚轮：缩放 · 空格 + 拖动：平移 · 长按 \\：看原片 · 双击：适应 / 100%"
            if zh
            else "Ctrl + wheel: zoom · Space + drag: pan · Hold \\: peek Before · Double-click: Fit / 100%"
        ))

    # Tabs & Sections
    window.tabs.setTabText(0, "调色编辑" if zh else "Edit")
    window.tabs.setTabText(1, "历史记录" if zh else "History")
    window.base_rendering_label.setText("基础渲染" if zh else "Base rendering")
    for index, title in enumerate(("自然 / 拍摄时白平衡", "中性 / 平直", "旧版") if zh else ("Natural / As Shot", "Neutral / Flat", "Legacy")):
        window.base_rendering.setItemText(index, title)
    if hasattr(window, "presets_section"):
        window.presets_section.toggle.setText("调色预设 Presets" if zh else "Presets")
    if hasattr(window, "presets_panel"):
        window.presets_panel.set_language(active)
        fpair = getattr(window, "_preset_feedback_pair", None)
        if fpair is not None and window.presets_panel.feedback_label.text() in fpair[:2]:
            window.presets_panel.set_feedback(fpair[1] if zh else fpair[0], error=bool(fpair[2]))
        elif getattr(window, "_presets_load_error", False) and hasattr(window, "_presets_load_error_text"):
            window.presets_panel.set_feedback(window._presets_load_error_text(zh), error=True)
    window.light_section.toggle.setText("光效 Light" if zh else "Light")
    window.crop_section.toggle.setText("裁剪与拉直 Crop" if zh else "Crop and straighten")
    window.lens_section.toggle.setText("镜头校正 Lens" if zh else "Lens corrections")
    window.detail_section.toggle.setText("细节与降噪 Detail" if zh else "Detail")
    window.local_section.toggle.setText("局部蒙版与光束 Local" if zh else "Local adjustments")
    if hasattr(window, "spots_section"):
        window.spots_section.toggle.setText("污点修复 Spots" if zh else "Spot removal")
    window.color_section.toggle.setText("色彩 Color" if zh else "Color")
    window.curve_section.toggle.setText("曲线 Curve" if zh else "Curve")

    # Crop & Footer buttons
    window.crop_open_button.setText("裁剪与拉直…" if zh else "Crop and straighten…")
    window.crop_open_button.setAccessibleName("裁剪与拉直" if zh else "Crop and straighten")
    window.crop_open_button.setToolTip(
        "打开裁剪与拉直窗口（支持快捷键微调与 ±15° 旋转）。"
        if zh
        else "Open the crop and straighten editor (rotate up to ±15°)."
    )
    window.crop_reset_button.setText("重置" if zh else "Reset")
    window.crop_reset_button.setAccessibleName("重置裁剪与拉直" if zh else "Reset crop and straighten")
    window.crop_reset_button.setToolTip(
        "恢复全图构图与 0° 角度（记为 1 步可撤销操作）。"
        if zh
        else "Restore the full frame and 0° angle. One Undo step."
    )
    if hasattr(window, "wb_label"):
        window.wb_label.setText("白平衡" if zh else "White balance")
    if hasattr(window, "wb_mode") and window.wb_mode.count() >= 2:
        window.wb_mode.setItemText(0, "相机默认" if zh else "Camera")
        window.wb_mode.setItemText(1, "自定义 · 传感器 RGB 增益" if zh else "Custom · sensor RGB gains")
    if hasattr(window, "wb_hint"):
        window.wb_hint.setText(tr(*WB_HINTS[window._wb_status], lang=active))
    window.advanced_wb.setText("高级 RGB 增益" if zh else "Advanced RGB gains")
    if hasattr(window, "gains") and hasattr(window, "wb_form"):
        gain_names = ("红通道 R", "绿通道 G", "蓝通道 B") if zh else ("Red R", "Green G", "Blue B")
        for spin, g_label in zip(window.gains, gain_names):
            lbl = window.wb_form.labelForField(spin)
            if lbl is not None:
                lbl.setText(g_label)
            if window.store.current:
                val = spin.value()
                spin.setToolTip(
                    f"当前已应用相对增益：{val:.12g}。草稿数值仅在点击“应用白平衡”后生效。"
                    if zh else f"Applied relative gain: {val:.12g}. Draft input applies only on click."
                )
    window.apply_wb.setText("应用白平衡" if zh else "Apply white balance")
    window.pick_wb.setText(
        ("取消白平衡吸管" if zh else "Cancel white balance picker")
        if window.pick_wb.isChecked()
        else ("吸取中性灰白平衡" if zh else "Pick neutral white balance")
    )
    window.curve_label.setText("RGB 共享曲线" if zh else "Shared RGB curve")
    window.curve_label.setToolTip(
        "双击曲线或按 Insert / + 添加控制点；拖动或按方向键微调（按住 Shift 精细微调）；按 [ / ] 切换控制点；Delete 删除内部控制点。"
        if zh
        else "Double-click or press Insert / + to add a point; drag or use Arrow keys to adjust (Shift for fine step); "
        "[ / ] cycles points; Delete removes an inner point."
    )
    window.reset_curve_button.setText("重置曲线" if zh else "Reset curve")
    window.reset_curve_button.setAccessibleName("重置 RGB 曲线" if zh else "Reset RGB curve")
    window.reset_curve_button.setToolTip(
        "将 RGB 共享曲线恢复为中性直线（记为 1 步可撤销操作）。"
        if zh
        else "Restore the shared RGB curve to a neutral straight line (1 Undo step)."
    )
    window.reset_button.setText("重置全部修改" if zh else "Reset edits")
    if hasattr(window, "help_button"):
        window.help_button.setText("编辑帮助" if zh else "Editing help")
        window.help_button.setToolTip("快捷键与编辑说明 (F1)" if zh else "Keyboard shortcuts and editing notes (F1)")
    if hasattr(window, "shortcuts_dialog"):
        window.shortcuts_dialog.set_language(active)
    if hasattr(window, "photo_info"):
        window.photo_info.setWindowTitle("照片信息" if zh else "Photo information")
        window.photo_info.setAccessibleName(window.photo_info.windowTitle())
        if hasattr(window, "_render_metadata_label"):
            window._render_metadata_label()
        if getattr(window, "photo_info_close", None) is not None:
            window.photo_info_close.setText("关闭" if zh else "Close")
            window.photo_info_close.setAccessibleName("关闭照片信息" if zh else "Close photo information")
    if hasattr(window, "preview_details"):
        window.preview_details.setWindowTitle("预览与渲染详情" if zh else "Preview details")
        window.preview_details.setAccessibleName(window.preview_details.windowTitle())
        if hasattr(window, "_render_preview_details_labels"):
            window._render_preview_details_labels()
        if getattr(window, "preview_details_close", None) is not None:
            window.preview_details_close.setText("关闭" if zh else "Close")
            window.preview_details_close.setAccessibleName("关闭预览与渲染详情" if zh else "Close preview details")
    if hasattr(window, "history_note"):
        window.history_note.setText(
            "已提交的操作 · 完整审计记录保存在工程中"
            if zh
            else "Committed actions · Complete audit is saved in the project"
        )
    if hasattr(window, "snapshots_panel"):
        window.snapshots_panel.set_language(active)
    if hasattr(window, "retry_detail_button"):
        window.retry_detail_button.setText("重试细节" if zh else "Retry detail")
    if hasattr(window, "histogram"):
        window.histogram.set_language(active)
    if hasattr(window, "_update_crop_summary"):
        window._update_crop_summary()
    if hasattr(window, "_view_status"):
        window._view_status()
    if hasattr(window, "_sync_compare_labels"):
        window._sync_compare_labels()
    if hasattr(window, "_refresh_view_notice"):
        window._refresh_view_notice()
    if hasattr(window, "_update_loupe_readout"):
        window._update_loupe_readout(getattr(window, "_loupe_sample", None))
    if hasattr(window, "photo_toolbar") and hasattr(window.photo_toolbar, "refresh_layout"):
        window.photo_toolbar.refresh_layout()
    ready_en = "Ready · Originals are read-only. Outputs require a new filename."
    ready_zh = "就绪 · 原始照片只读，导出需指定新文件名。"
    if hasattr(window, "status"):
        if window.status.text() in (ready_en, ready_zh):
            window.status.setText(ready_zh if zh else ready_en)
        else:
            spair = getattr(window, "_preset_status_pair", None)
            if spair is not None and window.status.text() in spair:
                window.status.setText(spair[1] if zh else spair[0])
            rpair = getattr(window, "_roi_status_pair", None)
            if rpair is not None and window.status.text() in rpair:
                window.status.setText(rpair[1] if zh else rpair[0])
    if window.store.current and window.store.current.compare_snapshot is not None:
        snap_name = window.store.current.compare_snapshot.name
        window.status.setText(f"A/B 对比：{snap_name}" if zh else f"Comparing A/B: {snap_name}")

    # Sub-editors
    window.detail_editor.set_language(active)

    window.lens_editor.set_language(active)

    window.color_mixer.toggle.setText("混色器 Color Mixer" if zh else "Color Mixer")
    window.color_mixer.toggle.setToolTip(
        "调整整张照片中匹配所选色带的颜色。明度只影响该色带。" if zh
        else "Adjusts matching colors across the whole photo. Lightness affects the selected HSL band."
    )
    from .color_mixer import COLOR_NAMES
    window.color_mixer.band_names = tuple(f"{_GROUP_SUBJECT_ZH[color]} {color}" for color in COLOR_NAMES) if zh else COLOR_NAMES
    window.color_mixer.reset_color.setText("重置当前颜色" if zh else "Reset selected color")
    window.color_mixer.reset_all.setText("重置混色器" if zh else "Reset Color Mixer")
    window.color_mixer.set_values(window.color_mixer.values)

    cg = window.color_grading
    cg.toggle.setText("色彩分级 Color Grading" if zh else "Color Grading")
    for zone_key, zh_label, en_label in (
        ("shadows", "阴影", "Shadows"),
        ("midtones", "中间调", "Midtones"),
        ("highlights", "高光", "Highlights"),
    ):
        cg.zone_buttons[zone_key].setText(zh_label if zh else en_label)
    cg.reset_zone.setText("重置当前分区" if zh else "Reset zone")
    cg.reset_all.setText("重置色彩分级" if zh else "Reset Color Grading")
    cg.set_values(cg.values)

    # Local Gradients Editor
    ge = window.local_gradients
    ge.new_mask_label.setText("新建蒙版" if zh else "New mask")
    for idx, shape_label in enumerate(("线性 Linear", "径向 Radial", "画笔 Brush") if zh else ("Linear", "Radial", "Brush")):
        ge.new_shape.setItemText(idx, shape_label)
    ge.name.setPlaceholderText("蒙版名称" if zh else "Gradient name")
    ge.add.setText("添加蒙版" if zh else "Add mask")
    ge.done.setText("完成" if zh else "Done")
    ge.brush_paint.setText("涂抹" if zh else "Paint")
    ge.brush_erase.setText("擦除" if zh else "Erase")
    ge.enabled.setText("启用" if zh else "Enabled")
    ge.inverted.setText("反向" if zh else "Invert")
    ge.edge_aware.setText("边缘贴合" if zh else "Edge-aware")
    ge.redraw.setText("重绘蒙版" if zh else "Redraw mask")
    ge.delete.setText("删除蒙版" if zh else "Delete mask")
    ge.reset.setText("重置蒙版参数" if zh else "Reset adjustments")
    ge.edit_on_photo.setText("在画面上编辑" if zh else "Edit on photo")
    ge.show_mask.setText("显示蒙版范围" if zh else "Show selected mask")
    ge.set_values(ge.values)
    window.local_controller.sync()

    if hasattr(window, "spots_editor"):
        window.spots_editor.set_language(active)
        window.spots_controller.sync()

    # Refresh ParameterLabels and shared slider tooltips on MainWindow
    for label in (window.exposure_label, *window.balance_labels, *window.adjustment_labels.values()):
        label.refresh_language()

    from .edit_controls import EditSlider

    for slider in window.findChildren(EditSlider):
        key = slider.accessibleName()
        if key not in SLIDER_TOOLTIPS_ZH:
            continue
        en_tip = slider.property("_en_tooltip")
        if not en_tip:
            en_tip = slider.toolTip()
            slider.setProperty("_en_tooltip", en_tip)
        slider.setToolTip(SLIDER_TOOLTIPS_ZH[key] if zh else en_tip)

    # Coach controls share their state, while labels follow the window language.
    window.coach_title_label.setText("AI 教练" if zh else "Coach")
    window.coach_menu_button.setText("更多" if zh else "More")
    window.edit_goal_action.setText("编辑目标" if zh else "Edit goal")
    window.coach_usage_action.setText("用量与诊断" if zh else "Usage and diagnostics")
    window.coach_selection.setWindowTitle("选择教练" if zh else "Choose coach")
    window.coach_selection_heading.setText("AI 教练设置" if zh else "AI Coach settings")
    window.coach_selection.setAccessibleName(window.coach_selection.windowTitle())
    window.coach_details.setWindowTitle("教练用量与诊断" if zh else "Coach usage and diagnostics")
    window.coach_details.setAccessibleName(window.coach_details.windowTitle())
    window.coach_selection_close.setText("关闭" if zh else "Close")
    window.coach_selection_close.setAccessibleName("关闭教练选择" if zh else "Close coach selection")
    window.coach_details_close.setText("关闭" if zh else "Close")
    window.coach_details_close.setAccessibleName("关闭教练诊断" if zh else "Close coach diagnostics")
    window.coach_provider_label.setText("连接" if zh else "Connection")
    window.coach_model_label.setText("模型" if zh else "Model")
    if hasattr(window, "coach_provider_picker"):
        window.coach_provider_picker.setAccessibleName("教练连接" if zh else "Coach connection")
    if hasattr(window, "coach_model_picker"):
        window.coach_model_picker.setAccessibleName("AI 模型" if zh else "AI model")
    if hasattr(window, "coach_favorite"):
        window.coach_favorite.setAccessibleName("收藏当前模型" if zh else "Favorite selected model")
    window.coach_connection_button.setText("云端连接" if zh else "Cloud connections")
    window.coach_connection_button.setAccessibleName("云端连接设置" if zh else "Cloud connections")
    if hasattr(window, "local_ai_button"):
        window.local_ai_button.setAccessibleName("本地模型管理" if zh else "Local models")
    window.goal_form_label.setText("编辑目标" if zh else "Editing goal")
    window.goal.setPlaceholderText("希望这张照片表达什么？" if zh else "What would you like this photo to express?")
    window.question.setPlaceholderText(native_shortcut_text(
        "输入问题，或留空点评照片。\nCtrl+Enter 分析" if zh else
        "Ask or leave blank for a review.\nCtrl+Enter to analyze"
    ))
    window.question._resize_lines()
    window.coach_questions_button.setText("常用问题" if zh else "Common questions")
    questions = (
        ("下一步建议", "结合当前画面与参数，下一步最该调整什么？什么时候该停下？"),
        ("曲线指导", "这张照片该如何使用 RGB 共享曲线？有充分依据时给出一个可撤销的试调建议。"),
        ("局部布光", "评估画面可见光线，仅在位置和目的有图像依据时建议局部调整。"),
        ("效果复盘：调整有效吗？", "结合上一轮教练建议和我的编辑目标，这次调整有帮助吗？请区分客观画面变化与主观偏好，并说明是否该停下。"),
    ) if zh else (
        ("Next step", "What should I adjust next, and when should I stop?"),
        ("Curve help", "How should I use the shared RGB curve on this photo? Suggest a reversible trial only if the evidence supports it."),
        ("Local lighting", "Assess the visible light and suggest a local adjustment only if its location and purpose are supported by the photo."),
        ("Follow-up: Did it help?", "Did my adjustment help relative to your previous advice and my editing goal? Separate objective preview changes from preference, and tell me if I should stop."),
    )
    for action, (title, question) in zip(window.coach_question_actions, questions):
        action.setText(title)
        action.setProperty("question_text", question)
    window.coach_light_menu_button.setText("布光预设" if zh else "Lighting presets")
    titles = ("山体光束与环境压暗", "主体聚光与环境压暗", "顶部光晕", "侧向窗户光", "逆光轮廓", "天空渐变压暗", "前景补光")
    from .coach_actions import LIGHTING_RECIPE_META
    for action, title, (_, english, _) in zip(window.coach_light_apply_actions, titles, LIGHTING_RECIPE_META):
        action.setText(title if zh else english)
    window.pause_coach.setText(("恢复教练" if window.coach.paused else "暂停教练") if zh else
                               ("Resume coach" if window.coach.paused else "Pause coach"))
    window.pause_coach.setAccessibleName(window.pause_coach.text())
    if hasattr(window, "coach_mode_label"):
        window.coach_mode_label.setText("开发模式" if zh else "Development mode")
    if hasattr(window, "coach_mode") and window.coach_mode.count() >= 2:
        window.coach_mode.setItemText(0, "本地演示（模拟）" if zh else "Local demo (mock)")
        window.coach_mode.setItemText(1, "AI 教练" if zh else "AI coach")
        window.coach_mode.setAccessibleName("教练模式" if zh else "Coach mode")
    if hasattr(window, "auto_mock"):
        window.auto_mock.setText("编辑后自动建议 · 本地模拟" if zh else "Auto coach after edits · local mock")
        window.auto_mock.setAccessibleName("编辑后自动建议" if zh else "Auto coach after edits")
    if hasattr(window, "coach_limit_label"):
        window.coach_limit_label.setText("本地模拟分析次数上限" if zh else "Local mock analysis limit")
    if hasattr(window, "coach_limit"):
        window.coach_limit.setAccessibleName("本地模拟分析次数上限" if zh else "Local mock analysis limit")
    if hasattr(window, "auto_idle_label"):
        window.auto_idle_label.setText("模拟空闲触发延迟（秒）" if zh else "Mock idle delay · seconds")
    if hasattr(window, "auto_idle"):
        window.auto_idle.setAccessibleName("模拟空闲触发延迟秒数" if zh else "Mock idle delay in seconds")
    if hasattr(window, "auto_interval_label"):
        window.auto_interval_label.setText("模拟最小间隔（秒）" if zh else "Mock minimum interval · seconds")
    if hasattr(window, "auto_interval"):
        window.auto_interval.setAccessibleName("模拟最小间隔秒数" if zh else "Mock minimum interval in seconds")
    if hasattr(window, "restore_review_button"):
        window.restore_review_button.setText("恢复发送前确认弹窗" if zh else "Restore send confirmation")
        window.restore_review_button.setAccessibleName(window.restore_review_button.text())
    if hasattr(window, "text_probe_button"):
        window.text_probe_button.setText("仅测试 Gemini 文本请求…" if zh else "Test Gemini text only…")
        window.text_probe_button.setAccessibleName("仅测试 Gemini 文本请求" if zh else "Test Gemini text only")
    if hasattr(window, "coach_details_info"):
        window.coach_details_info.setText(
            ("自动教练仅限本地模拟演示且需手动开启；云端分析始终需要手动确认（除非本次会话显式跳过）。"
             "不附带 RAW 或源 EXIF，API 密钥绝不写入工程文件。"
             if window.dev_mode else
             "分析始终手动触发：重启、切换模型或切换照片均不会自动发送请求；每次发送前需确认"
             "（除非本次会话显式跳过）。不附带 RAW 或源 EXIF，API 密钥绝不写入工程文件。")
            if zh else
            ("Automatic coaching is local mock only and opt-in for this window. Cloud analysis remains manual. "
             "Confirm each cloud send unless you explicitly skip confirmation for this session. "
             "No RAW or source EXIF is attached. API keys stay out of projects."
             if window.dev_mode else
             "Analysis is always manual: nothing is sent when you restart, change model or switch photos. "
             "Confirm each send unless you explicitly skip confirmation for this session. "
             "No RAW or source EXIF is attached. API keys stay out of projects.")
        )
    if hasattr(window, "style_memory_enabled"):
        window.style_memory_enabled.setText("在本地记住已采纳的风格偏好" if zh else "Remember applied style preferences locally")
        window.style_memory_enabled.setAccessibleName(window.style_memory_enabled.text())
    if hasattr(window, "clear_style_memory_button"):
        window.clear_style_memory_button.setText("清空风格记忆" if zh else "Clear style memory")
        window.clear_style_memory_button.setAccessibleName(window.clear_style_memory_button.text())
    if hasattr(window, "open_run_diagnostics_button"):
        window.open_run_diagnostics_button.setText("查看最近运行诊断…" if zh else "View recent run diagnostics…")
        window.open_run_diagnostics_button.setAccessibleName("查看最近运行诊断" if zh else "View recent run diagnostics")
        window.open_run_diagnostics_button.setToolTip(
            "在教练阅读窗口查看脱敏后的分轮次智能体 v2、Ollama 与上下文压缩诊断。"
            if zh
            else "Open sanitized per-turn Agent v2, Ollama, and context compaction diagnostics in the Coach reader."
        )
    window.coach_response.set_language(active)
    if hasattr(window, "_sync_coach_roi_ui"):
        window._sync_coach_roi_ui()
    if getattr(window, "_composition_dialog", None) is not None and hasattr(window._composition_dialog, "set_language"):
        window._composition_dialog.set_language(active)
    if getattr(window, "_local_dialog", None) is not None and hasattr(window._local_dialog, "set_language"):
        window._local_dialog.set_language(active)
    window._coach_toggle_text()
    window._update_coach_status()
