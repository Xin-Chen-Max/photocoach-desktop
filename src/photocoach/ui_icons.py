"""Small original line icons for the native Qt controls, at a common optical weight."""
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ASSETS = Path(__file__).with_name("assets")

_DRAWINGS = {
    "photo": '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/>'
             '<path d="m4 19 5-5 2.8 2.8L17 11.5l4 4"/>',
    "folder": '<path d="M3 18V6a2 2 0 0 1 2-2h4l2.5 2.5H19a2 2 0 0 1 2 2v1M3 19l2.2-7a1.5 1.5 0 0 1 1.5-1H21a1 1 0 0 1 1 1.4L20 19a1.5 1.5 0 0 1-1.5 1H4a1 1 0 0 1-1-1Z"/>',
    "batch": '<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
    "keyboard": '<rect x="2" y="5" width="20" height="14" rx="2"/>'
                '<path d="M5.7 9h.2m4 0h.2m4 0h.2m4 0h.2M5.7 12h.2m4 0h.2m4 0h.2m4 0h.2M8.5 15.2h7"/>',
    "right": '<path d="m9 5 7 7-7 7"/>',
    "globe": '<circle cx="12" cy="12" r="9.5"/><path d="M2.5 12h19M12 2.5c5 5 5 14 0 19-5-5-5-14 0-19"/>',
    "lock": '<rect x="4.5" y="10" width="15" height="11" rx="2.5"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
    "settings": '<path d="M2 7h5m5 0h10M2 17h10m5 0h5"/><circle cx="9.5" cy="7" r="2.5"/><circle cx="14.5" cy="17" r="2.5"/>',
    "split": '<rect x="2" y="5" width="20" height="14" rx="2"/><path d="M12 2v20M6 12h2m8 0h2"/>',
    "history": '<path d="M4 10a8.4 8.4 0 1 1 .4 6M3 5v5h5m4-3v5l3 2"/>',
    "resume": '<path d="M3 12h18m-7-7 7 7-7 7"/>',
    "undo": '<path d="M8 4 3 9l5 5M3 9h11a6 6 0 0 1 0 12h-3"/>',
    "redo": '<path d="m16 4 5 5-5 5m5-5H10a6 6 0 0 0 0 12h3"/>',
    "info": '<circle cx="12" cy="12" r="9.5"/><path d="M11 11h1v5m-1 0h2M12 7v.5"/>',
    "export": '<path d="M12 3v12M7 8l5-5 5 5M4 14v5q0 2 2 2h12q2 0 2-2v-5"/>',
    "coach": '<path d="M6 4h12q3 0 3 3v8q0 3-3 3h-8l-5 3v-3q-2 0-2-3V7q0-3 3-3zm1.5 5h9m-9 4h6"/>',
    "save": '<path d="M4 3h12l5 5v12q0 1-1 1H4q-1 0-1-1V4q0-1 1-1ZM7 3v6h9V3M7 21v-7h10v7"/>',
    "crop": '<path d="M6 2v14q0 2 2 2h14M2 6h14q2 0 2 2v14"/>',
    "close": '<path d="m6 6 12 12M6 18 18 6"/>',
    "focus": '<path d="M3 9V4h5M16 4h5v5M3 15v5h5M16 20h5v-5"/><rect x="7" y="8" width="10" height="8" rx="1"/>',
    "panels": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M14 4v16m3-12h1m-1 4h1"/>',
    "light": '<circle cx="12" cy="12" r="4.5"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
    "lens": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5.5"/><path d="M9.5 12a2.5 2.5 0 0 1 2.5-2.5"/>',
    "detail": '<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5 5M8 10.5h5M10.5 8v5"/>',
    "mask": '<circle cx="12" cy="12" r="9" stroke-dasharray="2 3"/><path d="M12 3a9 9 0 0 1 0 18Z" fill="currentColor" fill-opacity=".24"/>',
    "heal": '<rect x="2" y="8" width="20" height="8" rx="4" transform="rotate(-45 12 12)"/><path d="m7 11 6 6m-2-10 6 6"/>',
    "color": '<circle cx="12" cy="8" r="5"/><circle cx="8" cy="15" r="5"/><circle cx="16" cy="15" r="5"/>',
    "curve": '<path d="M3 3v18h18M5 17c9 0 4-12 15-12"/><circle cx="12" cy="11" r="1.6"/>',
    "presets": '<rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/>'
               '<rect x="3" y="14" width="7" height="7" rx="1.4"/><path d="M14 17.5h7m-3.5-3.5v7"/>',
}


@lru_cache(maxsize=64)
def icon(name: str, color: str = "#d6dee9", *, beside_text: bool = False) -> QIcon:
    """Qt picks the closest raster for the screen, including fractional Windows DPI."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" stroke="{color}" '
           f'stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round">'
           f'{_DRAWINGS[name]}</svg>')
    renderer = QSvgRenderer(svg.encode())
    result = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64):
        pixmap = QPixmap(size + round(size / 4) if beside_text else size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter, QRectF(0, 0, size, size))
        painter.end()
        result.addPixmap(pixmap)
    return result


def label_icon(button, name: str, color: str = "#d6dee9", *, size: int = 16) -> None:
    """Leave breathing room between glyph and label even with Qt's tight Fusion style."""
    button.setIcon(icon(name, color, beside_text=True))
    button.setIconSize(QSize(size + round(size / 4), size))


@lru_cache(maxsize=1)
def brand_icon() -> QIcon:
    """Keep the launcher artwork's rounded silhouette crisp across UI sizes and DPIs."""
    source = QPixmap(str(ASSETS / "PhotoCoach.png"))
    result = QIcon()
    if source.isNull():
        return result
    for size in (16, 24, 28, 32, 34, 48, 64, 128):
        result.addPixmap(source.scaled(
            size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))
    return result
