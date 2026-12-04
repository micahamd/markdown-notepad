"""Theme palettes, persistent settings I/O, Qt QSS builder, and TipTap theme bridge."""

from __future__ import annotations

import copy
import getpass
import json
import os
from pathlib import Path
from typing import Any, Dict

SETTINGS_PATH = Path.home() / ".markitdown_notepad_settings.json"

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
    if any(tok in theme_name for tok in ("dark", "midnight", "nocturne", "night")):
        return True
    if any(tok in theme_name for tok in ("light", "royal purple", "classic blue", "paper")):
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

QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}

QToolButton[popupMode="1"] {{
    padding-right: 16px;
}}

QToolButton::menu-button {{
    width: 14px;
    border-left: 1px solid {border};
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
}}

QToolButton::menu-button:hover {{
    background-color: {hover_bg};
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
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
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
    padding: 2px 6px;
    min-height: 22px;
}}

QComboBox:hover {{
    border-color: {accent};
}}

QComboBox::drop-down {{
    border: none;
    width: 18px;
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

QGroupBox {{
    border: 1px solid {border};
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
"""
