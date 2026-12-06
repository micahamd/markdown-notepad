"""Theme palettes, persistent settings I/O, Qt QSS builder, and TipTap theme bridge."""

from __future__ import annotations

import copy
import getpass
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

SETTINGS_PATH = Path.home() / ".markitdown_notepad_settings.json"
_ICONS_DIR = Path(__file__).resolve().parent / "assets" / "icons"

THEME_PALETTES: Dict[str, Dict[str, str]] = {
    "Royal Purple": {
        "theme_name": "Royal Purple",
        "visual_bg": "#ffffff",
        "visual_fg": "#1e293b",
        "source_bg": "#ffffff",
        "source_fg": "#1e293b",
        "desk_bg": "#e4dff0",
        "ribbon_bg": "#f5f2fb",
        "status_bg": "#3b1d6e",
        "status_fg": "#f5f3ff",
        "accent": "#5b21b6",
        "accent_purple": "#5b21b6",
    },
    "Classic Blue": {
        "theme_name": "Classic Blue",
        "visual_bg": "#ffffff",
        "visual_fg": "#0f172a",
        "source_bg": "#ffffff",
        "source_fg": "#0f172a",
        "desk_bg": "#e5ebf5",
        "ribbon_bg": "#f3f6fc",
        "status_bg": "#1e40af",
        "status_fg": "#eff6ff",
        "accent": "#2563eb",
        "accent_purple": "#2563eb",
    },
    "Emerald Academic": {
        "theme_name": "Emerald Academic",
        "visual_bg": "#ffffff",
        "visual_fg": "#0f172a",
        "source_bg": "#ffffff",
        "source_fg": "#0f172a",
        "desk_bg": "#e2ebe7",
        "ribbon_bg": "#f1f7f4",
        "status_bg": "#065f46",
        "status_fg": "#ecfdf5",
        "accent": "#059669",
        "accent_purple": "#059669",
    },
    "Warm Paper": {
        "theme_name": "Warm Paper",
        "visual_bg": "#fdfbf7",
        "visual_fg": "#292524",
        "source_bg": "#fdfbf7",
        "source_fg": "#292524",
        "desk_bg": "#e8e2d5",
        "ribbon_bg": "#f6f2e9",
        "status_bg": "#78350f",
        "status_fg": "#fef3c7",
        "accent": "#b45309",
        "accent_purple": "#b45309",
    },
    "Midnight Slate": {
        "theme_name": "Midnight Slate",
        "visual_bg": "#1b2230",
        "visual_fg": "#e2e8f0",
        "source_bg": "#151b26",
        "source_fg": "#e2e8f0",
        "desk_bg": "#11161f",
        "ribbon_bg": "#1e2636",
        "status_bg": "#0f172a",
        "status_fg": "#e2e8f0",
        "accent": "#60a5fa",
        "accent_purple": "#60a5fa",
    },
    "Obsidian Charcoal": {
        "theme_name": "Obsidian Charcoal",
        "visual_bg": "#1e1e22",
        "visual_fg": "#e4e4e7",
        "source_bg": "#18181b",
        "source_fg": "#e4e4e7",
        "desk_bg": "#141417",
        "ribbon_bg": "#25252b",
        "status_bg": "#09090b",
        "status_fg": "#e4e4e7",
        "accent": "#a78bfa",
        "accent_purple": "#a78bfa",
    },
}


def _default_author() -> str:
    try:
        return getpass.getuser() or "User"
    except Exception:
        return "User"


DEFAULT_SETTINGS: Dict[str, Any] = {
    **THEME_PALETTES["Royal Purple"],
    "visual_font": "Calibri",
    "visual_font_size": 11,
    "source_font": "Consolas",
    "source_font_size": 11,
    "page_size": "Letter",
    "page_margin": "Normal",
    "page_orientation": "portrait",
    "line_spacing": 1.15,
    "comment_author": _default_author(),
    "zoom_pct": 100,
    "header_text": "",
    "footer_text": "",
    "show_page_numbers": True,
    "view_mode": "print",
}


def _parse_hex_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse a #RGB or #RRGGBB string into an (r, g, b) tuple."""
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return (255, 255, 255)
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return (255, 255, 255)


def _hex_luminance(hex_color: str) -> float:
    """Return relative perceptual luminance in [0, 255]."""
    r, g, b = _parse_hex_rgb(hex_color)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _shade_hex(hex_color: str, factor: float) -> str:
    """Lighten (factor > 0) or darken (factor < 0) a hex color cleanly."""
    r, g, b = _parse_hex_rgb(hex_color)
    if factor >= 0:
        nr = round(r + (255 - r) * min(1.0, factor))
        ng = round(g + (255 - g) * min(1.0, factor))
        nb = round(b + (255 - b) * min(1.0, factor))
    else:
        scale = max(0.0, 1.0 + factor)
        nr = round(r * scale)
        ng = round(g * scale)
        nb = round(b * scale)
    return f"#{max(0, min(255, nr)):02x}{max(0, min(255, ng)):02x}{max(0, min(255, nb)):02x}"


def is_dark_theme(settings: Dict[str, Any]) -> bool:
    """Detect whether the settings describe a dark theme."""
    if not isinstance(settings, dict):
        return False
    theme_name = str(settings.get("theme_name") or "").strip().lower()
    if any(tok in theme_name for tok in ("dark", "midnight", "nocturne", "night", "obsidian", "charcoal")):
        return True
    if any(tok in theme_name for tok in ("light", "royal purple", "classic blue", "paper", "emerald", "warm paper")):
        # Still verify visual_bg in case the user customized background manually
        vbg = str(settings.get("visual_bg") or "").strip()
        if vbg.startswith("#"):
            return _hex_luminance(vbg) < 128.0
        return False
    vbg = str(settings.get("visual_bg") or "#ffffff").strip()
    return _hex_luminance(vbg) < 128.0


def load_app_settings(settings_path: Path | None = None) -> Dict[str, Any]:
    """Load and merge ~/.markitdown_notepad_settings.json safely with defaults."""
    merged = copy.deepcopy(DEFAULT_SETTINGS)
    target = Path(settings_path) if settings_path else SETTINGS_PATH
    if target.is_file():
        try:
            with open(target, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                for key, val in raw.items():
                    if key in ("visual_font", "source_font") and not str(val or "").strip():
                        continue
                    if val is not None:
                        merged[key] = val
        except Exception:
            pass

    # Normalize essential fields without dropping unknown legacy keys
    if not str(merged.get("visual_font") or "").strip():
        merged["visual_font"] = DEFAULT_SETTINGS["visual_font"]
    if not str(merged.get("source_font") or "").strip():
        merged["source_font"] = DEFAULT_SETTINGS["source_font"]
    try:
        merged["visual_font_size"] = max(8, min(72, int(merged.get("visual_font_size", 11))))
    except (TypeError, ValueError):
        merged["visual_font_size"] = 11
    try:
        merged["zoom_pct"] = max(25, min(300, int(merged.get("zoom_pct", 100))))
    except (TypeError, ValueError):
        merged["zoom_pct"] = 100
    try:
        merged["line_spacing"] = float(merged.get("line_spacing", 1.15))
    except (TypeError, ValueError):
        merged["line_spacing"] = 1.15

    ori = str(merged.get("page_orientation") or "portrait").strip().lower()
    merged["page_orientation"] = "landscape" if ori == "landscape" else "portrait"

    if not str(merged.get("accent") or "").strip():
        merged["accent"] = str(merged.get("accent_purple") or DEFAULT_SETTINGS["accent"])
    if not str(merged.get("theme_name") or "").strip():
        merged["theme_name"] = "Midnight Slate" if is_dark_theme(merged) else "Royal Purple"
    return merged


def save_app_settings(settings: Dict[str, Any], settings_path: Path | None = None) -> None:
    """Persist settings cleanly to ~/.markitdown_notepad_settings.json."""
    target = Path(settings_path) if settings_path else SETTINGS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {}
    if target.is_file():
        try:
            with open(target, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if isinstance(existing, dict):
                payload.update(existing)
        except Exception:
            pass

    if isinstance(settings, dict):
        payload.update(settings)

    tmp_path = target.with_suffix(".json.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, target)
    except Exception:
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)


def apply_palette(settings: Dict[str, Any], palette_name: str) -> Dict[str, Any]:
    """Apply a named palette ('Royal Purple', 'Classic Blue', 'Midnight Slate') to settings."""
    palette = THEME_PALETTES.get(palette_name)
    if palette is None:
        return settings
    updated = dict(settings)
    updated.update(palette)
    return updated


def toggle_theme_mode(settings: Dict[str, Any], light_preset: str = "Royal Purple") -> Dict[str, Any]:
    """Switch between Light ('Royal Purple' / 'Classic Blue') and Dark ('Midnight Slate')."""
    if is_dark_theme(settings):
        target = light_preset if light_preset in THEME_PALETTES else "Royal Purple"
        return apply_palette(settings, target)
    return apply_palette(settings, "Midnight Slate")


def build_web_theme_payload(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Build the dictionary consumed by window.editorAPI.setTheme(...)."""
    dark = is_dark_theme(settings)
    fallback = THEME_PALETTES["Midnight Slate"] if dark else THEME_PALETTES["Royal Purple"]
    visual_bg = str(settings.get("visual_bg") or fallback["visual_bg"])
    visual_fg = str(settings.get("visual_fg") or fallback["visual_fg"])
    desk_bg = str(settings.get("desk_bg") or fallback["desk_bg"])
    accent = str(settings.get("accent") or settings.get("accent_purple") or fallback["accent"])
    visual_font = str(settings.get("visual_font") or DEFAULT_SETTINGS["visual_font"])
    try:
        visual_font_size = int(settings.get("visual_font_size") or DEFAULT_SETTINGS["visual_font_size"])
    except (TypeError, ValueError):
        visual_font_size = 11

    r, g, b = _parse_hex_rgb(accent)
    accent_soft = _shade_hex(accent, 0.88) if not dark else f"rgba({r}, {g}, {b}, 0.22)"
    desk_border = _shade_hex(desk_bg, -0.15 if not dark else 0.16)
    border = _shade_hex(desk_bg, -0.14 if not dark else 0.22)
    muted = "#94a3b8" if dark else "#64748b"
    table_header_bg = _shade_hex(accent, 0.90) if not dark else _shade_hex(visual_bg, 0.10)
    table_stripe_bg = _shade_hex(accent, 0.95) if not dark else _shade_hex(visual_bg, 0.05)
    table_border = _shade_hex(desk_bg, -0.18) if not dark else "#334155"
    table_selected_bg = f"rgba({r}, {g}, {b}, 0.18)"
    blockquote_bg = _shade_hex(accent, 0.95) if not dark else f"rgba({r}, {g}, {b}, 0.10)"
    selection_bg = f"rgba({r}, {g}, {b}, 0.28)" if dark else f"rgba({r}, {g}, {b}, 0.22)"

    return {
        "mode": "dark" if dark else "light",
        "visual_bg": visual_bg,
        "visual_fg": visual_fg,
        "desk_bg": desk_bg,
        "accent": accent,
        "visual_font": visual_font,
        "visual_font_size": visual_font_size,
        # Aliases expected by frontend/src/main.ts tokenMap
        "page_bg": visual_bg,
        "page_fg": visual_fg,
        # Derived palette tokens
        "accent_soft": accent_soft,
        "desk_border": desk_border,
        "border": border,
        "muted": muted,
        "table_header_bg": table_header_bg,
        "table_stripe_bg": table_stripe_bg,
        "table_border": table_border,
        "table_selected_bg": table_selected_bg,
        "blockquote_bg": blockquote_bg,
        "selection_bg": selection_bg,
    }


def build_qt_stylesheet(settings: Dict[str, Any]) -> str:
    """Generate a modern Qt QSS stylesheet matching the active Light/Dark palette."""
    dark = is_dark_theme(settings)
    fallback = THEME_PALETTES["Midnight Slate"] if dark else THEME_PALETTES["Royal Purple"]

    ribbon_bg = str(settings.get("ribbon_bg") or fallback["ribbon_bg"])
    desk_bg = str(settings.get("desk_bg") or fallback["desk_bg"])
    surface_bg = str(settings.get("visual_bg") or fallback["visual_bg"])
    fg = str(settings.get("visual_fg") or fallback["visual_fg"])
    accent = str(settings.get("accent") or settings.get("accent_purple") or fallback["accent"])
    status_bg = str(settings.get("status_bg") or fallback["status_bg"])
    status_fg = str(settings.get("status_fg") or fallback["status_fg"])

    if dark:
        panel_bg = _shade_hex(ribbon_bg, -0.06)
        input_bg = _shade_hex(surface_bg, -0.08)
        hover_bg = _shade_hex(ribbon_bg, 0.12)
        pressed_bg = _shade_hex(accent, -0.35)
        border = _shade_hex(ribbon_bg, 0.22)
        muted_fg = "#94a3b8"
        checked_bg = _shade_hex(accent, -0.45)
        checked_border = accent
        scroll_track = _shade_hex(desk_bg, 0.05)
        scroll_thumb = _shade_hex(ribbon_bg, 0.28)
        table_alt = _shade_hex(surface_bg, 0.05)
        table_hdr = _shade_hex(ribbon_bg, 0.08)
    else:
        panel_bg = _shade_hex(ribbon_bg, 0.35)
        input_bg = "#ffffff"
        hover_bg = _shade_hex(accent, 0.86)
        pressed_bg = _shade_hex(accent, 0.74)
        border = _shade_hex(desk_bg, -0.14)
        muted_fg = "#64748b"
        checked_bg = _shade_hex(accent, 0.82)
        checked_border = accent
        scroll_track = _shade_hex(desk_bg, 0.25)
        scroll_thumb = _shade_hex(desk_bg, -0.22)
        table_alt = _shade_hex(ribbon_bg, 0.45)
        table_hdr = ribbon_bg

    chevron_icon = (_ICONS_DIR / ("chevron-down-light.png" if dark else "chevron-down-dark.png")).as_posix()
    dropdown_bg = _shade_hex(ribbon_bg, 0.14 if dark else -0.06)
    dropdown_hover_bg = hover_bg
    status_hover_bg = _shade_hex(status_bg, 0.14 if _hex_luminance(status_bg) < 128.0 else -0.10)

    return f"""
QMainWindow, QDialog {{
    background-color: {desk_bg};
    color: {fg};
    font-family: "Segoe UI", "Calibri", sans-serif;
    font-size: 9.5pt;
}}

QWidget#RibbonHost {{
    background-color: {ribbon_bg};
    border-bottom: 1px solid {border};
}}

QWidget#QuickAccessBar {{
    background-color: {ribbon_bg};
    border-bottom: 1px solid {border};
}}

QTabWidget::pane {{
    border: none;
    border-top: 1px solid {border};
    background-color: {panel_bg};
}}

QTabBar::tab {{
    background-color: transparent;
    color: {fg};
    padding: 5px 14px;
    margin: 2px 2px 0px 2px;
    border: 1px solid transparent;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    font-weight: 500;
}}

QTabBar::tab:hover {{
    background-color: {hover_bg};
}}

QTabBar::tab:selected {{
    background-color: {panel_bg};
    color: {accent};
    border: 1px solid {border};
    border-bottom: 2px solid {accent};
    font-weight: 600;
}}

QTabBar::close-button {{
    margin: 2px;
}}

QLabel#RibbonGroupCaption {{
    font-size: 7.5pt;
    color: {muted_fg};
    background: transparent;
}}

QFrame#RibbonGroupDivider {{
    color: {border};
    background-color: {border};
    max-width: 1px;
    margin: 4px 2px;
}}

QToolButton {{
    background-color: transparent;
    color: {fg};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 3px 6px;
    min-height: 20px;
    spacing: 4px;
}}

QToolButton:hover {{
    background-color: {hover_bg};
    border-color: {border};
}}

QToolButton:pressed {{
    background-color: {pressed_bg};
}}

QToolButton:checked {{
    background-color: {checked_bg};
    border: 1px solid {checked_border};
    color: {accent if not dark else "#ffffff"};
    font-weight: 600;
}}

QToolButton:disabled {{
    color: {muted_fg};
}}

QToolButton[ribbonSize="large"] {{
    padding: 4px 7px 2px 7px;
    min-width: 48px;
    min-height: 54px;
    font-size: 8.5pt;
    spacing: 2px;
}}

QToolButton[ribbonSize="large"][popupMode="2"] {{
    padding-right: 12px;
}}

QToolButton[ribbonSize="compact"] {{
    padding: 2px 6px;
    min-height: 22px;
    font-size: 8.5pt;
    spacing: 4px;
}}

QToolButton[ribbonSize="icon"] {{
    padding: 3px;
    min-width: 24px;
    min-height: 22px;
    spacing: 0px;
}}

QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}

QToolButton[popupMode="1"] {{
    padding-right: 22px;
}}

QToolButton::menu-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    background-color: {dropdown_bg};
    border-left: 1px solid {border};
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}}

QToolButton::menu-button:hover {{
    background-color: {dropdown_hover_bg};
}}

QToolButton::menu-arrow {{
    image: url("{chevron_icon}");
    width: 9px;
    height: 9px;
}}

QPushButton {{
    background-color: {panel_bg};
    color: {fg};
    border: 1px solid {border};
    border-radius: 5px;
    padding: 5px 12px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {hover_bg};
    border-color: {accent};
}}

QPushButton:pressed {{
    background-color: {pressed_bg};
}}

QPushButton:checked {{
    background-color: {checked_bg};
    border-color: {checked_border};
    color: {accent if not dark else "#ffffff"};
}}

QPushButton#PrimaryButton {{
    background-color: {accent};
    color: #ffffff;
    border: 1px solid {accent};
    font-weight: 600;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {_shade_hex(accent, 0.12 if dark else -0.12)};
}}

QDockWidget {{
    background-color: {panel_bg};
    color: {fg};
}}

QDockWidget::title {{
    background-color: {ribbon_bg};
    color: {fg};
    padding: 6px 10px;
    border-bottom: 1px solid {border};
    font-weight: 600;
    text-align: left;
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background-color: {input_bg};
    color: {fg};
    border: 1px solid {border};
    border-radius: 4px;
    padding: 4px 7px;
    selection-background-color: {accent};
    selection-color: #ffffff;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border: 1px solid {accent};
}}

QComboBox {{
    background-color: {input_bg};
    color: {fg};
    border: 1px solid {border};
    border-radius: 4px;
    padding: 2px 26px 2px 7px;
    min-height: 22px;
}}

QComboBox:hover {{
    border-color: {accent};
}}

QComboBox::drop-down {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    background-color: {dropdown_bg};
    border-left: 1px solid {border};
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}}

QComboBox::drop-down:hover {{
    background-color: {dropdown_hover_bg};
}}

QComboBox::down-arrow {{
    image: url("{chevron_icon}");
    width: 10px;
    height: 10px;
}}

QComboBox QAbstractItemView {{
    background-color: {input_bg};
    color: {fg};
    border: 1px solid {border};
    selection-background-color: {accent};
    selection-color: #ffffff;
    outline: 0;
}}

QMenu {{
    background-color: {input_bg};
    color: {fg};
    border: 1px solid {border};
    border-radius: 6px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 20px 6px 12px;
    border-radius: 4px;
}}

QMenu::item:selected {{
    background-color: {accent};
    color: #ffffff;
}}

QMenu::separator {{
    height: 1px;
    background-color: {border};
    margin: 4px 8px;
}}

QStatusBar {{
    background-color: {status_bg};
    color: {status_fg};
    border-top: 1px solid {border};
    font-size: 9pt;
}}

QStatusBar::item {{
    border: none;
}}

QStatusBar QLabel {{
    color: {status_fg};
    padding: 0px 6px;
}}

QStatusBar QPushButton {{
    background-color: transparent;
    color: {status_fg};
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 1px 8px;
}}

QStatusBar QPushButton:hover {{
    background-color: {status_hover_bg};
    color: {status_fg};
    border-color: {border};
}}

QStatusBar QPushButton:pressed {{
    background-color: {pressed_bg};
    color: {status_fg};
}}

QScrollBar:vertical {{
    background-color: {scroll_track};
    width: 10px;
    margin: 0px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical {{
    background-color: {scroll_thumb};
    min-height: 24px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {accent};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: none;
}}

QScrollBar:horizontal {{
    background-color: {scroll_track};
    height: 10px;
    margin: 0px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal {{
    background-color: {scroll_thumb};
    min-width: 24px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {accent};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    width: 0px;
    background: none;
}}

QTableView {{
    background-color: {surface_bg};
    alternate-background-color: {table_alt};
    color: {fg};
    gridline-color: {border};
    border: 1px solid {border};
    selection-background-color: {accent};
    selection-color: #ffffff;
}}

QTableView QHeaderView::section {{
    background-color: {table_hdr};
    color: {fg};
    border: none;
    border-right: 1px solid {border};
    border-bottom: 1px solid {border};
    padding: 4px 8px;
    font-weight: 600;
}}

QListWidget, QTreeWidget {{
    background-color: {surface_bg};
    color: {fg};
    border: 1px solid {border};
    border-radius: 4px;
    outline: 0;
}}

QListWidget::item, QTreeWidget::item {{
    padding: 4px 6px;
    border-radius: 3px;
}}

QListWidget::item:hover, QTreeWidget::item:hover {{
    background-color: {hover_bg};
}}

QListWidget::item:selected, QTreeWidget::item:selected {{
    background-color: {checked_bg};
    color: {accent if not dark else "#ffffff"};
    font-weight: 600;
}}

QCheckBox, QRadioButton {{
    color: {fg};
    spacing: 6px;
    background: transparent;
}}

QCheckBox:disabled, QRadioButton:disabled {{
    color: {muted_fg};
}}

QGroupBox {{
    color: {fg};
    border: 1px solid {border};
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
}}

QGroupBox::title {{
    color: {fg};
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
"""


class ThemeCustomizerDialog(QDialog):
    """Dialog for selecting a theme preset or customizing individual palette colors."""

    _COLOR_FIELDS = (
        ("accent", "Accent Color"),
        ("desk_bg", "Desk Background"),
        ("visual_bg", "Page Background"),
        ("visual_fg", "Page Text"),
        ("ribbon_bg", "Ribbon Background"),
        ("status_bg", "Status Bar"),
    )

    def __init__(
        self,
        settings: Optional[Dict[str, Any]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        if isinstance(settings, QWidget):
            if isinstance(parent, dict):
                settings, parent = parent, settings
            elif parent is None:
                parent = settings
                settings = None
        super().__init__(parent)
        self.setWindowTitle("Theme & Palette Customizer")
        self.setMinimumWidth(380)

        self._working: Dict[str, Any] = copy.deepcopy(DEFAULT_SETTINGS)
        if isinstance(settings, dict):
            self._working.update(copy.deepcopy(settings))
        if not str(self._working.get("accent") or "").strip():
            self._working["accent"] = str(
                self._working.get("accent_purple") or DEFAULT_SETTINGS["accent"]
            )
        self._working["accent_purple"] = self._working["accent"]

        self._color_buttons: Dict[str, QPushButton] = {}
        self._setup_ui()
        self._sync_preset_combo_from_working()
        self._refresh_color_buttons()

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        preset_row.addWidget(QLabel("Preset:", self))

        self.preset_combo = QComboBox(self)
        self.preset_combo.addItems(list(THEME_PALETTES.keys()) + ["Custom"])
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self.preset_combo, 1)
        root.addLayout(preset_row)

        group = QGroupBox("Palette Colors", self)
        form = QFormLayout(group)
        form.setSpacing(8)
        for key, label in self._COLOR_FIELDS:
            btn = QPushButton(group)
            btn.setMinimumWidth(130)
            btn.clicked.connect(lambda _checked=False, k=key, lbl=label: self._pick_color(k, lbl))
            self._color_buttons[key] = btn
            form.addRow(f"{label}:", btn)
        root.addWidget(group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _sync_preset_combo_from_working(self) -> None:
        theme_name = str(self._working.get("theme_name") or "").strip()
        target = theme_name if theme_name in THEME_PALETTES else "Custom"
        self.preset_combo.blockSignals(True)
        try:
            self.preset_combo.setCurrentText(target)
        finally:
            self.preset_combo.blockSignals(False)

    def _refresh_color_buttons(self) -> None:
        for key, _label in self._COLOR_FIELDS:
            btn = self._color_buttons[key]
            hex_val = str(self._working.get(key) or DEFAULT_SETTINGS.get(key) or "#ffffff").strip()
            if not QColor(hex_val).isValid():
                hex_val = str(DEFAULT_SETTINGS.get(key) or "#ffffff")
            fg = "#ffffff" if _hex_luminance(hex_val) < 128.0 else "#0f172a"
            btn.setText(hex_val.upper())
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {hex_val}; color: {fg}; "
                "border: 1px solid #888888; border-radius: 4px; padding: 4px 10px; "
                "font-weight: 600; }}"
            )

    def _on_preset_changed(self, preset_name: str) -> None:
        if preset_name in THEME_PALETTES:
            self._working = apply_palette(self._working, preset_name)
            self._refresh_color_buttons()
        else:
            vbg = str(self._working.get("visual_bg") or "#ffffff")
            self._working["theme_name"] = "Custom Dark" if _hex_luminance(vbg) < 128.0 else "Custom Light"

    def _pick_color(self, key: str, label: str) -> None:
        cur_hex = str(self._working.get(key) or DEFAULT_SETTINGS.get(key) or "#ffffff")
        chosen = QColorDialog.getColor(QColor(cur_hex), self, f"Select {label}")
        if not chosen.isValid():
            return
        self._apply_custom_color(key, chosen.name().lower())

    def _apply_custom_color(self, key: str, hex_color: str) -> None:
        self._working[key] = hex_color
        if key == "accent":
            self._working["accent_purple"] = hex_color
        elif key == "status_bg":
            self._working["status_fg"] = "#f8fafc" if _hex_luminance(hex_color) < 128.0 else "#0f172a"

        vbg = str(self._working.get("visual_bg") or "#ffffff")
        self._working["theme_name"] = "Custom Dark" if _hex_luminance(vbg) < 128.0 else "Custom Light"

        self.preset_combo.blockSignals(True)
        try:
            self.preset_combo.setCurrentText("Custom")
        finally:
            self.preset_combo.blockSignals(False)
        self._refresh_color_buttons()

    def updated_settings(self) -> Dict[str, Any]:
        """Return a deep copy of the updated theme settings."""
        return copy.deepcopy(self._working)
