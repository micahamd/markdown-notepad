"""
MarkItDown Notepad - A lightweight markdown notepad using Microsoft's MarkItDown package
Supports opening any file type and converting it to markdown for viewing/editing.

Features:
- Source Mode: Edit raw markdown text
- Visual Mode: Rendered markdown view (also editable)
- Open any file type via MarkItDown conversion
- Standard notepad operations (new, open, save, save as)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext, font, simpledialog, colorchooser
from tkinter import font as tkfont
import bisect
import difflib
import inspect
import re
import os
import io
import base64
import hashlib
import tempfile
import zipfile
import threading
import queue
import time
import json
import shutil
import getpass
import webbrowser
from collections import OrderedDict
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any, Callable, Set, Union


def _normalize_anchor_key(label: str) -> str:
    """Normalize an anchor or reference label for cross-reference matching."""
    if not label:
        return ''
    return re.sub(r'\s+', ' ', label.strip().lower())

# Try to import PIL for image handling
try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("Warning: Pillow not installed. Install with: pip install Pillow")

# Try to import markitdown
try:
    from markitdown import MarkItDown
    MARKITDOWN_AVAILABLE = True
except ImportError:
    MARKITDOWN_AVAILABLE = False
    print("Warning: markitdown not installed. Install with: pip install 'markitdown[all]'")

# File extensions supported for MarkItDown document conversion
MARKITDOWN_DOCUMENT_EXTENSIONS = {
    '.pdf', '.epub', '.docx', '.pptx', '.xlsx', '.xls',
    '.html', '.htm', '.msg', '.jpg', '.jpeg', '.png',
    '.gif', '.bmp', '.wav', '.mp3'
}

# Try to import tkhtmlview for visual rendering
try:
    from tkhtmlview import HTMLLabel
    HTMLVIEW_AVAILABLE = True
except ImportError:
    HTMLVIEW_AVAILABLE = False

# Try to import markdown for HTML conversion
try:
    import markdown
    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False

# Import session manager for document caching
try:
    from session_manager import get_session_manager, TabState
    SESSION_MANAGER_AVAILABLE = True
except ImportError:
    SESSION_MANAGER_AVAILABLE = False
    print("Warning: session_manager not found. Session persistence disabled.")

# Import AI chat module
try:
    from ai_chat import ChatSidebar, AISettingsDialog, get_ai_settings
    AI_CHAT_AVAILABLE = True
except ImportError:
    AI_CHAT_AVAILABLE = False
    print("Warning: ai_chat not found. AI features disabled.")

# Import text cleaner for algorithmic cleanup & reflow
try:
    from text_cleaner import clean_document, TextCleanerOptions, sanitize_markdown_tables
    TEXT_CLEANER_AVAILABLE = True
except ImportError:
    TEXT_CLEANER_AVAILABLE = False
    sanitize_markdown_tables = None

# Import document image extractor
try:
    from document_image_extractor import DocumentImageExtractor, extract_document_images
    DOC_IMAGE_EXTRACTOR_AVAILABLE = True
except ImportError:
    DOC_IMAGE_EXTRACTOR_AVAILABLE = False

# Import diff panel
try:
    from diff_panel import DiffPanel
    DIFF_PANEL_AVAILABLE = True
except ImportError:
    DIFF_PANEL_AVAILABLE = False
    print("Warning: diff_panel module not found. Diff panel disabled.")

# Import comments manager
try:
    from comments_manager import (
        CommentsPanel,
        _DOC_COMMENTS_RE,
        _INLINE_COMMENT_ANY_RE,
        parse_document_comments,
        serialize_document_comments_line,
        update_document_comments_store,
        strip_comment_markers,
        extract_docx_comments,
        integrate_docx_comments_into_markdown,
        find_comment_anchor_line,
        next_comment_id,
        make_initials,
        now_iso_utc,
    )
    COMMENTS_AVAILABLE = True
except ImportError:
    COMMENTS_AVAILABLE = False
    _DOC_COMMENTS_RE = re.compile(r'^\s*<!--\s*doc-comments\s*:\s*(\{.*?\})\s*-->\s*$', re.IGNORECASE)
    _INLINE_COMMENT_ANY_RE = re.compile(r'<!--\s*(/?)c:([A-Za-z0-9_-]+)\s*-->')

# Import export manager
try:
    from export_manager import (
        export_to_pdf, export_to_html, export_to_docx,
        get_available_export_formats, WEASYPRINT_AVAILABLE, DOCX_AVAILABLE,
        MARKDOWN_AVAILABLE as EXPORT_MARKDOWN_AVAILABLE
    )
    EXPORT_AVAILABLE = True
except ImportError:
    EXPORT_AVAILABLE = False
    WEASYPRINT_AVAILABLE = False
    DOCX_AVAILABLE = False
    EXPORT_MARKDOWN_AVAILABLE = False
    print("Warning: export_manager module not found. Export disabled.")

# Import spreadsheet module
try:
    from spreadsheet_tab import (
        SpreadsheetTab, SpreadsheetDiffDialog, open_spreadsheet_file,
        save_spreadsheet_file, SpreadsheetPatchParser, parse_cell_ref, cell_to_ref
    )
    SPREADSHEET_AVAILABLE = True
except ImportError as e:
    SPREADSHEET_AVAILABLE = False
    print(f"Warning: spreadsheet_tab module not found ({e}). Spreadsheet tabs disabled.")

# Import local TTS dictation manager
try:
    from tts_manager import get_tts_manager, DictationPropertiesDialog, REVERB_TTS_AVAILABLE
    TTS_AVAILABLE = True
except ImportError as e:
    get_tts_manager = None
    DictationPropertiesDialog = None
    REVERB_TTS_AVAILABLE = False
    TTS_AVAILABLE = False
    print(f"Warning: tts_manager not available ({e}). Dictation features disabled.")


def _fit_and_center_dialog(dialog: tk.Toplevel, parent: tk.Misc, min_w: int = 400, min_h: int = 300):
    """Ensure dialog is resizable in both X and Y, auto-fits without clipping, and is centered."""
    dialog.resizable(True, True)
    dialog.update_idletasks()
    req_w = max(min_w, dialog.winfo_reqwidth() + 24)
    req_h = max(min_h, dialog.winfo_reqheight() + 24)
    dialog.minsize(req_w, req_h)
    try:
        px = parent.winfo_rootx() + max(0, (parent.winfo_width() - req_w) // 2)
        py = parent.winfo_rooty() + max(0, (parent.winfo_height() - req_h) // 2)
        dialog.geometry(f"{req_w}x{req_h}+{max(10, px)}+{max(10, py)}")
    except Exception:
        dialog.geometry(f"{req_w}x{req_h}")


# =============================================================================
# Font Detection Utilities
# =============================================================================

def get_available_fonts():
    """Get list of available system fonts for tkinter"""
    try:
        return sorted(font.families())
    except Exception as e:
        # This can fail if called before Tkinter root window exists
        return []

def select_best_font(preferred_fonts, fallback="TkDefaultFont"):
    """
    Select the first available font from a list of preferences.
    
    Args:
        preferred_fonts: List of font names in order of preference
        fallback: Default font to use if none are available
    
    Returns:
        Name of the first available font, or fallback
    """
    available = get_available_fonts()
    if not available:  # If no fonts available, return fallback
        return fallback
    
    available_lower = [f.lower() for f in available]
    
    for font_name in preferred_fonts:
        if font_name.lower() in available_lower:
            # Return the properly cased version from the system
            idx = available_lower.index(font_name.lower())
            return available[idx]
    
    return fallback

# Define cross-platform font preferences
SANS_SERIF_FONTS = ["Segoe UI", "SF Pro Display", "Ubuntu", "DejaVu Sans", "Arial", "Helvetica"]
MONOSPACE_FONTS = ["Consolas", "SF Mono", "Monaco", "Ubuntu Mono", "DejaVu Sans Mono", "Courier New"]
VISUAL_FONTS = ["Calibri", "Segoe UI", "SF Pro Display", "Ubuntu", "DejaVu Sans", "Arial", "Helvetica"]

# Font selection will be done after Tkinter root window is created
SANS_FONT = None
MONO_FONT = None
VISUAL_FONT = None


def _shade_color(hex_color, amount):
    """Darken (amount < 0) or lighten (amount > 0) a #rrggbb colour by a 0..1 fraction."""
    c = (hex_color or '').lstrip('#')
    if len(c) != 6:
        return hex_color
    try:
        rgb = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return hex_color
    if amount >= 0:
        rgb = [int(v + (255 - v) * amount) for v in rgb]
    else:
        rgb = [int(v * (1 + amount)) for v in rgb]
    return '#%02x%02x%02x' % tuple(max(0, min(255, v)) for v in rgb)


def _is_dark_color(hex_color):
    """Return True if a #rrggbb colour is perceptually dark."""
    c = (hex_color or '').lstrip('#')
    if len(c) == 6:
        try:
            r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
            return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0 < 0.5
        except ValueError:
            pass
    return False


_ALIGN_SINGLE_RE = re.compile(
    r'^(\s*<div\s+align=["\'](left|center|right)["\']\s*>)(.*?)(</div>\s*)$',
    re.IGNORECASE,
)
_ALIGN_OPEN_RE = re.compile(
    r'^\s*<div\s+align=["\'](left|center|right)["\']\s*>\s*$',
    re.IGNORECASE,
)
_ALIGN_CLOSE_RE = re.compile(r'^\s*</div>\s*$', re.IGNORECASE)


def _normalize_line_spacing(value: Any) -> float:
    """Normalize document line spacing to supported values: 1.0, 1.5, or 2.0."""
    try:
        v = float(value)
    except (ValueError, TypeError):
        return 1.0
    if v >= 1.75:
        return 2.0
    if v >= 1.25:
        return 1.5
    return 1.0


def _calc_line_spacing_px(px_size: int, line_spacing: Any) -> Tuple[int, int, int]:
    """Return Tkinter Text (spacing1, spacing2, spacing3) scaled for pixel height & line spacing."""
    sp = _normalize_line_spacing(line_spacing)
    px = max(8, int(abs(px_size)))
    if sp >= 2.0:
        return (max(3, round(px * 0.25)), max(10, round(px * 1.05)), max(11, round(px * 1.15)))
    if sp >= 1.5:
        return (max(2, round(px * 0.20)), max(5, round(px * 0.55)), max(7, round(px * 0.65)))
    return (max(1, round(px * 0.12)), max(2, round(px * 0.18)), max(4, round(px * 0.35)))


def _normalize_hex_color(val: Optional[str]) -> Optional[str]:
    """Normalize a #rgb or #rrggbb hex color string to lowercase #rrggbb, or return None."""
    if not val or not isinstance(val, str):
        return None
    m = re.match(r'^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$', val.strip())
    if not m:
        return None
    h = m.group(1).lower()
    if len(h) == 3:
        h = ''.join(ch * 2 for ch in h)
    return f'#{h}'


_DOC_FONT_PALETTE = [
    ("Black", "#000000"),
    ("Charcoal", "#333333"),
    ("Slate", "#64748b"),
    ("Dark Red", "#991b1b"),
    ("Crimson Red", "#dc2626"),
    ("Burnt Orange", "#ea580c"),
    ("Amber", "#d97706"),
    ("Gold", "#ca8a04"),
    ("Forest Green", "#15803d"),
    ("Emerald", "#059669"),
    ("Teal", "#0d9488"),
    ("Royal Blue", "#2563eb"),
    ("Navy", "#1e3a8a"),
    ("Indigo", "#4f46e5"),
    ("Violet", "#7c3aed"),
    ("Magenta", "#c026d3"),
    ("Rose", "#e11d48"),
    ("Brown", "#78350f"),
    ("Olive", "#65a30d"),
    ("Cyan", "#0891b2"),
]

_COLOR_SPAN_RE = re.compile(
    r'<span\s+style=["\']color\s*:\s*(#[0-9a-fA-F]{3,6})\s*;?["\']\s*>(.*?)</span>',
    re.IGNORECASE,
)
_COLOR_OPEN_TAG_RE = re.compile(
    r'^<span\s+style=["\']color\s*:\s*(#[0-9a-fA-F]{3,6})\s*;?["\']\s*>',
    re.IGNORECASE,
)
_COLOR_ANY_OPEN_RE = re.compile(
    r'<span\s+style=["\']color\s*:\s*#[0-9a-fA-F]{3,6}\s*;?["\']\s*>',
    re.IGNORECASE,
)
_COLOR_CLOSE_RE = re.compile(r'</span>', re.IGNORECASE)

_SAFE_FONT_FAMILY_RE = re.compile(r'^[A-Za-z0-9 _\-]{1,60}$')
_STYLE_SPAN_RE = re.compile(
    r'<span\s+style=(?P<q>["\'])(?P<style>(?:(?!(?P=q))[^\n])+)(?P=q)\s*>(?P<body>.*?)</span>',
    re.IGNORECASE,
)
_STYLE_ANY_OPEN_RE = re.compile(
    r'<span\s+style=(?P<q>["\'])(?:(?!(?P=q))[^\n])+(?P=q)\s*>',
    re.IGNORECASE,
)


def _parse_inline_span_style(style_str: str) -> Dict[str, Any]:
    """Strictly parse inline <span style="..."> CSS declarations into canonical properties."""
    props: Dict[str, Any] = {}
    if not style_str:
        return props
    for decl in style_str.split(';'):
        if ':' not in decl:
            continue
        k, v = decl.split(':', 1)
        key = k.strip().lower()
        val = v.strip()
        if not val:
            continue
        if key == 'color':
            norm = _normalize_hex_color(val)
            if norm:
                props['color'] = norm
        elif key == 'font-family':
            fam = val.strip().strip('\'"').strip()
            if _SAFE_FONT_FAMILY_RE.match(fam):
                props['font_family'] = fam
        elif key == 'font-size':
            m_sz = re.match(r'^(\d+)\s*pt$', val, re.IGNORECASE)
            if m_sz:
                props['font_size'] = max(6, min(72, int(m_sz.group(1))))
        elif key == 'text-decoration':
            tokens = val.lower().split()
            if 'underline' in tokens:
                props['underline'] = True
            if 'line-through' in tokens:
                props['strike'] = True
    return props


def _format_inline_span_style(props: Dict[str, Any]) -> str:
    """Emit canonical CSS declarations for inline <span style="..."> properties."""
    if not props:
        return ""
    parts: List[str] = []
    if props.get('color'):
        norm = _normalize_hex_color(props['color'])
        if norm:
            parts.append(f"color:{norm}")
    if props.get('font_family'):
        fam = str(props['font_family']).strip().strip('\'"').strip()
        if _SAFE_FONT_FAMILY_RE.match(fam):
            parts.append(f"font-family:'{fam}'")
    if props.get('font_size') is not None:
        try:
            sz = max(6, min(72, int(props['font_size'])))
            parts.append(f"font-size:{sz}pt")
        except (ValueError, TypeError):
            pass
    decos: List[str] = []
    if props.get('underline'):
        decos.append("underline")
    if props.get('strike'):
        decos.append("line-through")
    if decos:
        parts.append(f"text-decoration:{' '.join(decos)}")
    return ";".join(parts)


def _atomic_text_replace(editor: tk.Text, start_idx: str, end_idx: str, new_text: str):
    """Replace text in *editor* as a single atomic undoable operation."""
    resolved_start = editor.index(start_idx)
    resolved_end = editor.index(end_idx)
    orig_auto = editor.cget('autoseparators')
    editor.config(autoseparators=False)
    try:
        editor.edit_separator()
        if editor.compare(resolved_start, '<', resolved_end):
            editor.delete(resolved_start, resolved_end)
        if new_text:
            editor.insert(resolved_start, new_text)
        editor.edit_separator()
    finally:
        editor.config(autoseparators=orig_auto)


def _is_widget_descendant(widget: Optional[tk.Misc], ancestor: Optional[tk.Misc]) -> bool:
    """Return True if *widget* is *ancestor* or any descendant of *ancestor*."""
    if widget is None or ancestor is None:
        return False
    cur = widget
    while cur is not None:
        if cur is ancestor:
            return True
        cur = getattr(cur, 'master', None)
    return False


class _DocColorPalettePopup(tk.Toplevel):
    """Borderless floating font color swatch picker anchored to a toolbar or mini-toolbar button."""

    def __init__(self, master, anchor_widget, on_select, on_close=None, initial_color="#dc2626"):
        super().__init__(master)
        self.anchor_widget = anchor_widget
        self.on_select = on_select
        self.on_close = on_close
        self.initial_color = _normalize_hex_color(initial_color) or "#dc2626"
        self._outside_binds = []
        self._choosing_custom = False
        self._closed = False

        self.wm_overrideredirect(True)
        try:
            self.attributes("-topmost", True)
        except Exception:
            pass
        self.configure(bg="#4c1d95", padx=1, pady=1)

        outer = tk.Frame(self, bg="#faf5ff", padx=6, pady=6)
        outer.pack(fill=tk.BOTH, expand=True)

        auto_btn = tk.Button(
            outer, text="Automatic (Default)", font=(SANS_FONT or "Segoe UI", 8),
            bg="#ede9fe", fg="#2e1065", activebackground="#ddd6fe",
            relief=tk.FLAT, bd=0, padx=6, pady=3, cursor="hand2", takefocus=0,
            command=lambda: self._pick(None),
        )
        auto_btn.pack(fill=tk.X, pady=(0, 5))

        grid = tk.Frame(outer, bg="#faf5ff")
        grid.pack()
        cols = 5
        for idx, (name, hex_c) in enumerate(_DOC_FONT_PALETTE):
            r, c = divmod(idx, cols)
            sw = tk.Button(
                grid, bg=hex_c, activebackground=hex_c,
                width=2, height=1, relief=tk.SOLID, bd=1,
                cursor="hand2", takefocus=0,
                command=lambda hc=hex_c: self._pick(hc),
            )
            sw.grid(row=r, column=c, padx=2, pady=2)
            ToolTip(sw, f"{name} ({hex_c})", delay=300)

        more_btn = tk.Button(
            outer, text="More Colors...", font=(SANS_FONT or "Segoe UI", 8),
            bg="#ede9fe", fg="#2e1065", activebackground="#ddd6fe",
            relief=tk.FLAT, bd=0, padx=6, pady=3, cursor="hand2", takefocus=0,
            command=self._choose_custom,
        )
        more_btn.pack(fill=tk.X, pady=(5, 0))

        self.update_idletasks()
        win_w = self.winfo_reqwidth()
        win_h = self.winfo_reqheight()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        try:
            ax = anchor_widget.winfo_rootx()
            ay = anchor_widget.winfo_rooty() + anchor_widget.winfo_height() + 2
        except Exception:
            ax, ay = 100, 100
        tx = max(8, min(screen_w - win_w - 8, ax))
        ty = ay
        if ty + win_h > screen_h - 8:
            try:
                ty = max(8, anchor_widget.winfo_rooty() - win_h - 2)
            except Exception:
                ty = max(8, screen_h - win_h - 8)
        self.geometry(f"+{tx}+{ty}")

        self.bind("<Escape>", lambda e: self.close())
        self.focus_set()

        seen_wins = []
        for src_w in (master, anchor_widget):
            if src_w is None:
                continue
            try:
                top = src_w.winfo_toplevel()
            except Exception:
                top = None
            if top is not None and top not in seen_wins:
                seen_wins.append(top)
        for win in seen_wins:
            try:
                fid = win.bind("<ButtonPress-1>", self._on_outside_click, add="+")
                if fid:
                    self._outside_binds.append((win, fid))
            except Exception:
                pass

    def _pick(self, hex_c: Optional[str]):
        cb = self.on_select
        self.close(invoke_on_close=False)
        if cb:
            cb(hex_c)

    def _choose_custom(self):
        self._choosing_custom = True
        try:
            parent_win = self.anchor_widget.winfo_toplevel()
            res = colorchooser.askcolor(color=self.initial_color, title="Choose Font Color", parent=parent_win)
        finally:
            self._choosing_custom = False
        if res and res[1]:
            norm = _normalize_hex_color(res[1])
            if norm:
                self._pick(norm)
                return
        self.close()

    def _on_outside_click(self, event=None):
        if self._choosing_custom or self._closed:
            return
        w = getattr(event, 'widget', None)
        if _is_widget_descendant(w, self) or _is_widget_descendant(w, self.anchor_widget):
            return
        self.close()

    def close(self, invoke_on_close: bool = True):
        if self._closed:
            return
        self._closed = True
        for win, fid in self._outside_binds:
            try:
                win.unbind("<ButtonPress-1>", fid)
            except Exception:
                pass
        self._outside_binds.clear()
        try:
            if self.winfo_exists():
                self.destroy()
        except Exception:
            pass
        if invoke_on_close and self.on_close:
            try:
                self.on_close()
            except Exception:
                pass


# =============================================================================
# UI Components
# =============================================================================

class ToolTip:
    """Rich, screen-edge-clamped tooltip widget with multi-line wrap and dynamic text updates."""
    
    def __init__(self, widget, text, delay=400):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.tooltip_window = None
        self.scheduled_id = None
        self.label = None
        
        widget.bind('<Enter>', self._on_enter, add=True)
        widget.bind('<Leave>', self._on_leave, add=True)
        widget.bind('<Button>', self._on_leave, add=True)
    
    def set_text(self, text):
        """Dynamically update tooltip text while widget is alive."""
        self.text = text
        if self.label and self.tooltip_window and self.tooltip_window.winfo_exists():
            self.label.config(text=text)
    
    def _on_enter(self, event=None):
        self._cancel_scheduled()
        self.scheduled_id = self.widget.after(self.delay, self._show_tooltip)
    
    def _on_leave(self, event=None):
        self._cancel_scheduled()
        self._hide_tooltip()
    
    def _cancel_scheduled(self):
        if self.scheduled_id:
            try:
                self.widget.after_cancel(self.scheduled_id)
            except Exception:
                pass
            self.scheduled_id = None
    
    def _show_tooltip(self):
        if self.tooltip_window or not self.widget.winfo_exists():
            return
        
        try:
            wx = self.widget.winfo_rootx()
            wy = self.widget.winfo_rooty()
            ww = self.widget.winfo_width()
            wh = self.widget.winfo_height()
        except Exception:
            return

        self.tooltip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        
        # Word 2010 Royal Purple / Plum themed tooltip with high contrast
        self.label = tk.Label(
            tw, text=self.text, justify=tk.LEFT,
            background="#2e1065", foreground="#faf5ff",
            relief=tk.SOLID, borderwidth=1,
            font=(SANS_FONT, 9), padx=8, pady=5,
            wraplength=340
        )
        self.label.pack()
        tw.update_idletasks()
        
        tip_w = tw.winfo_reqwidth()
        tip_h = tw.winfo_reqheight()
        
        x = wx + (ww - tip_w) // 2
        y = wy + wh + 6
        
        screen_w = tw.winfo_screenwidth()
        screen_h = tw.winfo_screenheight()
        
        if x + tip_w > screen_w - 12:
            x = screen_w - tip_w - 12
        if x < 12:
            x = 12
        
        if y + tip_h > screen_h - 12:
            y = wy - tip_h - 6
            if y < 12:
                y = 12
        
        tw.wm_geometry(f"+{x}+{y}")
    
    def _hide_tooltip(self):
        if self.tooltip_window:
            try:
                self.tooltip_window.destroy()
            except Exception:
                pass
            self.tooltip_window = None
            self.label = None


class FloatingMiniToolbar:
    """
    Floating Word-style mini selection toolbar that appears above selected text.
    Provides fast inline formatting (Bold, Italic, Highlight, Code, Link, Font Color, Ask AI).
    """
    def __init__(self, tab):
        self.tab = tab
        self.editor = tab.source_editor
        self.window = None
        self._check_job = None
        self._hide_job = None
        self._color_popup = None

        self.editor.bind("<ButtonPress-1>", lambda e: self.hide(), add=True)
        self.editor.bind("<MouseWheel>", lambda e: self.hide(), add=True)
        self.editor.bind("<ButtonRelease-1>", self._on_mouse_release, add=True)
        self.editor.bind("<KeyPress>", self._on_key_press, add=True)
        self.editor.bind("<FocusOut>", self._on_editor_focus_out, add=True)

    def _on_mouse_release(self, event=None):
        if self._check_job:
            try:
                self.editor.after_cancel(self._check_job)
            except Exception:
                pass
        self._check_job = self.editor.after(120, self._check_and_show)

    def _on_key_press(self, event=None):
        self.hide()

    def _on_editor_focus_out(self, event=None):
        if self._hide_job:
            try:
                self.editor.after_cancel(self._hide_job)
            except Exception:
                pass
        self._hide_job = self.editor.after(120, self._hide_if_unfocused)

    def _hide_if_unfocused(self):
        self._hide_job = None
        if not self.window or not self.window.winfo_exists():
            return
        try:
            focused = self.editor.focus_get()
        except Exception:
            focused = None
        if focused is self.editor or _is_widget_descendant(focused, self.window):
            return
        cp = getattr(self, '_color_popup', None)
        if cp is not None:
            try:
                if cp.winfo_exists():
                    return
            except Exception:
                pass
        self.hide()

    def _position_window(self, win, bx, by, bh):
        win.update_idletasks()
        win_w = win.winfo_reqwidth()
        win_h = win.winfo_reqheight() or 32
        screen_w = self.editor.winfo_screenwidth()
        screen_h = self.editor.winfo_screenheight()
        root_x = self.editor.winfo_rootx() + bx
        raw_y = self.editor.winfo_rooty() + by - 36
        if raw_y < 10:
            target_y = self.editor.winfo_rooty() + by + bh + 6
        else:
            target_y = raw_y
        target_y = max(10, min(screen_h - win_h - 8, target_y))
        target_x = max(8, min(screen_w - win_w - 8, root_x - (win_w // 4)))
        win.geometry(f"+{target_x}+{target_y}")

    def _check_and_show(self):
        self._check_job = None
        try:
            if not self.editor.tag_ranges(tk.SEL):
                self.hide()
                return

            sel_text = self.editor.get(tk.SEL_FIRST, tk.SEL_LAST)
            if not sel_text or len(sel_text.strip()) == 0:
                self.hide()
                return

            bbox = self.editor.bbox(tk.SEL_FIRST)
            if not bbox:
                return

            bx, by, bw, bh = bbox

            if self.window and self.window.winfo_exists():
                self._position_window(self.window, bx, by, bh)
                return

            self.window = win = tk.Toplevel(self.editor)
            win.wm_overrideredirect(True)
            win.configure(bg="#3b1d6e", padx=2, pady=2)

            frame = tk.Frame(win, bg="#f3effa", bd=1, relief=tk.SOLID)
            frame.pack(fill=tk.BOTH, expand=True)

            def _wrap_fmt(prefix, suffix):
                try:
                    notepad = self.editor.winfo_toplevel()
                    if hasattr(notepad, '_insert_format'):
                        notepad._insert_format(prefix, suffix)
                finally:
                    self.hide()
                    try:
                        self.editor.focus_set()
                    except Exception:
                        pass

            def _ask_ai():
                try:
                    notepad = self.editor.winfo_toplevel()
                    if hasattr(notepad, '_transfer_to_chat'):
                        notepad._transfer_to_chat(self.editor)
                        sb = getattr(notepad, 'ai_sidebar', None)
                        if sb is not None and hasattr(sb, 'input_text'):
                            try:
                                sb.input_text.focus_set()
                            except Exception:
                                pass
                finally:
                    self.hide()

            def _snap_sel():
                try:
                    f_i = self.editor.index(tk.SEL_FIRST)
                    l_i = self.editor.index(tk.SEL_LAST)
                    if self.editor.compare(f_i, "<", l_i):
                        return (f_i, l_i)
                except tk.TclError:
                    pass
                return None

            def _toggle_underline():
                sel_r = _snap_sel()
                try:
                    notepad = self.editor.winfo_toplevel()
                    if hasattr(notepad, 'toggle_document_underline'):
                        notepad.toggle_document_underline(sel_range=sel_r)
                finally:
                    self.hide()
                    try:
                        self.editor.focus_set()
                    except Exception:
                        pass

            def _step_font_size(delta):
                sel_r = _snap_sel()
                notepad = self.editor.winfo_toplevel()
                if hasattr(notepad, 'step_document_font_size'):
                    notepad.step_document_font_size(delta, sel_range=sel_r)
                try:
                    self.editor.focus_set()
                except Exception:
                    pass
                self._check_and_show()

            btn_defs = [
                ("𝐁", lambda: _wrap_fmt("**", "**"), "Bold (Ctrl+B)"),
                ("𝐼", lambda: _wrap_fmt("*", "*"), "Italic (Ctrl+I)"),
                ("U", _toggle_underline, "Underline (Ctrl+U)"),
                ("🖍", lambda: _wrap_fmt("==", "=="), "Highlight (Ctrl+Shift+H)"),
                ("`", lambda: _wrap_fmt("`", "`"), "Inline Code (Ctrl+`)"),
                ("🔗", lambda: _wrap_fmt("[", "](url)"), "Insert Link (Ctrl+K)"),
            ]

            for text, cmd, tip in btn_defs:
                b_font = (SANS_FONT, 9, "bold") if text == "𝐁" else ((SANS_FONT, 9, "underline") if text == "U" else (SANS_FONT, 9))
                b = tk.Button(
                    frame, text=text, command=cmd, font=b_font,
                    bg="#f3effa", fg="#2e1065", activebackground="#ede9fe", activeforeground="#4c1d95",
                    relief=tk.FLAT, bd=0, padx=5, pady=2, cursor="hand2", takefocus=0
                )
                b.pack(side=tk.LEFT, padx=1, pady=1)
                ToolTip(b, tip, delay=250)

            for sz_lbl, sz_delta, sz_tip in (
                ("A-", -2, "Decrease font size (-2pt)"),
                ("A+", 2, "Increase font size (+2pt)"),
            ):
                sb = tk.Button(
                    frame, text=sz_lbl, command=lambda d=sz_delta: _step_font_size(d),
                    font=(SANS_FONT, 8, "bold"),
                    bg="#f3effa", fg="#2e1065", activebackground="#ede9fe", activeforeground="#4c1d95",
                    relief=tk.FLAT, bd=0, padx=4, pady=2, cursor="hand2", takefocus=0,
                )
                sb.pack(side=tk.LEFT, padx=1, pady=1)
                ToolTip(sb, sz_tip, delay=250)

            color_btn = tk.Button(
                frame, text="A", font=(SANS_FONT, 9, "bold"),
                bg="#f3effa", fg="#dc2626", activebackground="#ede9fe", activeforeground="#4c1d95",
                relief=tk.FLAT, bd=0, padx=5, pady=2, cursor="hand2", takefocus=0
            )
            color_btn.pack(side=tk.LEFT, padx=1, pady=1)
            ToolTip(color_btn, "Font Color for selected text", delay=250)

            def _open_color_picker():
                notepad = self.editor.winfo_toplevel()
                if not hasattr(notepad, 'set_document_font_color'):
                    return
                if self._color_popup and self._color_popup.winfo_exists():
                    self._color_popup.close(invoke_on_close=False)
                    self._color_popup = None
                    return

                sel_range = _snap_sel()

                def _on_pick(hex_c):
                    self._color_popup = None
                    try:
                        notepad.set_document_font_color(hex_c, sel_range=sel_range)
                    finally:
                        self.hide()
                        try:
                            self.editor.focus_set()
                        except Exception:
                            pass

                def _on_close():
                    self._color_popup = None
                    try:
                        if self.editor.winfo_exists():
                            self.editor.focus_set()
                    except Exception:
                        pass

                self._color_popup = _DocColorPalettePopup(
                    self.editor,
                    anchor_widget=color_btn,
                    on_select=_on_pick,
                    on_close=_on_close,
                    initial_color=getattr(notepad, '_last_doc_font_color', '#dc2626'),
                )

            color_btn.config(command=_open_color_picker)

            ai_btn = tk.Button(
                frame, text="💬 AI", command=_ask_ai, font=(SANS_FONT, 9, "bold"),
                bg="#f3effa", fg="#2e1065", activebackground="#ede9fe", activeforeground="#4c1d95",
                relief=tk.FLAT, bd=0, padx=5, pady=2, cursor="hand2", takefocus=0
            )
            ai_btn.pack(side=tk.LEFT, padx=1, pady=1)
            ToolTip(ai_btn, "Ask AI about this selection", delay=250)

            self._position_window(win, bx, by, bh)
        except Exception:
            pass

    def hide(self):
        if self._check_job:
            try:
                self.editor.after_cancel(self._check_job)
            except Exception:
                pass
            self._check_job = None
        if self._hide_job:
            try:
                self.editor.after_cancel(self._hide_job)
            except Exception:
                pass
            self._hide_job = None
        if self._color_popup:
            try:
                self._color_popup.close(invoke_on_close=False)
            except Exception:
                pass
            self._color_popup = None
        if self.window:
            try:
                self.window.destroy()
            except Exception:
                pass
            self.window = None


class DocumentStatisticsDialog(tk.Toplevel):
    """Comprehensive Document Statistics dialog displaying counts, structure, and reading times."""
    
    def __init__(self, parent, tab):
        super().__init__(parent)
        self.parent = parent
        self.tab = tab
        
        self.title("Document Statistics")
        self.transient(parent)
        self.grab_set()
        self.configure(bg="#f8f7fc")
        
        self._build_ui()
        _fit_and_center_dialog(self, parent, 480, 560)
        self.bind("<Escape>", lambda e: self.destroy())

    def _build_ui(self):
        if getattr(self.tab, 'tab_type', 'document') == 'spreadsheet':
            # Header banner
            header = tk.Frame(self, bg="#3b1d6e", padx=16, pady=14)
            header.pack(fill=tk.X)
            tk.Label(
                header, text="Spreadsheet Statistics", font=(SANS_FONT, 13, "bold"),
                bg="#3b1d6e", fg="#ffffff"
            ).pack(anchor=tk.W)
            doc_name = self.tab.get_display_name() if self.tab else "Current Spreadsheet"
            tk.Label(
                header, text=f"Grid overview and aggregates for {doc_name}", font=(SANS_FONT, 9),
                bg="#3b1d6e", fg="#ddd6fe"
            ).pack(anchor=tk.W, pady=(2, 0))

            body = ttk.Frame(self, padding=16)
            body.pack(fill=tk.BOTH, expand=True)

            engine = self.tab.engine
            populated_cells = len(engine.raw_cells)
            numeric_cells = 0
            text_cells = 0
            formula_cells = 0
            for (r, c), raw in engine.raw_cells.items():
                if raw.startswith("="):
                    formula_cells += 1
                v = engine.get_value(r, c)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric_cells += 1
                elif raw and not raw.startswith("="):
                    text_cells += 1

            (min_r, min_c), (max_r, max_c) = self.tab.grid_widget.get_selected_range()
            sel_count = (max_r - min_r + 1) * (max_c - min_c + 1)
            sel_nums = []
            for r in range(min_r, max_r + 1):
                for c in range(min_c, max_c + 1):
                    v = engine.get_value(r, c)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        sel_nums.append(float(v))

            sel_sum = f"{sum(sel_nums):,.2f}" if sel_nums else "N/A"
            sel_avg = f"{sum(sel_nums)/len(sel_nums):,.2f}" if sel_nums else "N/A"
            sel_min = f"{min(sel_nums):,.2f}" if sel_nums else "N/A"
            sel_max = f"{max(sel_nums):,.2f}" if sel_nums else "N/A"

            cell_frame = ttk.LabelFrame(body, text="Cell Composition", padding=10)
            cell_frame.pack(fill=tk.X, pady=(0, 10))

            rows = [
                ("Total Populated Cells:", f"{populated_cells:,}"),
                ("Formula Cells:", f"{formula_cells:,}"),
                ("Numeric Cells:", f"{numeric_cells:,}"),
                ("Text / Label Cells:", f"{text_cells:,}"),
                ("Grid Extents:", f"{self.tab.grid_widget.total_rows} Rows × {self.tab.grid_widget.total_cols} Columns"),
            ]
            for idx, (lbl, val) in enumerate(rows):
                ttk.Label(cell_frame, text=lbl).grid(row=idx, column=0, sticky=tk.W, pady=2)
                ttk.Label(cell_frame, text=val, font=(SANS_FONT, 9, "bold")).grid(row=idx, column=1, sticky=tk.E, padx=20, pady=2)

            agg_frame = ttk.LabelFrame(body, text="Active Selection Aggregates", padding=10)
            agg_frame.pack(fill=tk.X, pady=(0, 10))

            agg_rows = [
                ("Selected Cells Range:", f"{cell_to_ref(min_r, min_c)}:{cell_to_ref(max_r, max_c)} ({sel_count} cells)"),
                ("Sum (numeric cells):", sel_sum),
                ("Average:", sel_avg),
                ("Min Value:", sel_min),
                ("Max Value:", sel_max),
            ]
            for idx, (lbl, val) in enumerate(agg_rows):
                ttk.Label(agg_frame, text=lbl).grid(row=idx, column=0, sticky=tk.W, pady=2)
                ttk.Label(agg_frame, text=val, font=(SANS_FONT, 9, "bold")).grid(row=idx, column=1, sticky=tk.E, padx=20, pady=2)
            return

        content = self.tab.get_content() if self.tab else ""
        sel_text = ""
        try:
            if self.tab.source_editor.tag_ranges(tk.SEL):
                sel_text = self.tab.source_editor.get(tk.SEL_FIRST, tk.SEL_LAST)
        except Exception:
            pass
        
        # Header banner in Royal Purple Word style
        header = tk.Frame(self, bg="#3b1d6e", padx=16, pady=14)
        header.pack(fill=tk.X)
        tk.Label(
            header, text="Document Statistics", font=(SANS_FONT, 13, "bold"),
            bg="#3b1d6e", fg="#ffffff"
        ).pack(anchor=tk.W)
        doc_name = self.tab.get_display_name() if self.tab else "Current Document"
        tk.Label(
            header, text=f"Overview metrics for {doc_name}", font=(SANS_FONT, 9),
            bg="#3b1d6e", fg="#ddd6fe"
        ).pack(anchor=tk.W, pady=(2, 0))

        body = ttk.Frame(self, padding=16)
        body.pack(fill=tk.BOTH, expand=True)

        def calc_metrics(txt):
            words = len(txt.split())
            chars_with_spaces = len(txt)
            chars_no_spaces = len(re.sub(r'\s+', '', txt))
            lines = len(txt.splitlines()) if txt else 0
            paras = len([p for p in txt.split('\n\n') if p.strip()]) if txt else 0
            headings = len(re.findall(r'(?m)^#{1,6}\s+.+$', txt))
            tables = len(re.findall(r'(?m)^\|(?:\s*:?-+:?\s*\|)+$', txt))
            figures = len(re.findall(r'!\[[^\]]*\]\([^)]+\)', txt))
            read_mins = max(1, round(words / 200)) if words > 100 else (1 if words > 0 else 0)
            speak_mins = max(1, round(words / 130)) if words > 60 else (1 if words > 0 else 0)
            return {
                'words': words, 'chars_ws': chars_with_spaces, 'chars_ns': chars_no_spaces,
                'lines': lines, 'paras': paras, 'headings': headings,
                'tables': tables, 'figures': figures,
                'read_time': f"~{read_mins} min" if read_mins else "0 min",
                'speak_time': f"~{speak_mins} min" if speak_mins else "0 min"
            }

        full_m = calc_metrics(content)
        has_sel = bool(sel_text.strip())
        sel_m = calc_metrics(sel_text) if has_sel else None

        stats_frame = ttk.LabelFrame(body, text="Counts & Proportions", padding=10)
        stats_frame.pack(fill=tk.X, pady=(0, 10))

        rows = [
            ("Words:", full_m['words'], sel_m['words'] if has_sel else None),
            ("Characters (no spaces):", full_m['chars_ns'], sel_m['chars_ns'] if has_sel else None),
            ("Characters (with spaces):", full_m['chars_ws'], sel_m['chars_ws'] if has_sel else None),
            ("Paragraphs:", full_m['paras'], sel_m['paras'] if has_sel else None),
            ("Lines:", full_m['lines'], sel_m['lines'] if has_sel else None),
        ]

        ttk.Label(stats_frame, text="Metric", font=(SANS_FONT, 9, "bold")).grid(row=0, column=0, sticky=tk.W, pady=2)
        if has_sel:
            ttk.Label(stats_frame, text="Selection", font=(SANS_FONT, 9, "bold")).grid(row=0, column=1, sticky=tk.E, padx=12, pady=2)
            ttk.Label(stats_frame, text="Full Document", font=(SANS_FONT, 9, "bold")).grid(row=0, column=2, sticky=tk.E, pady=2)
        else:
            ttk.Label(stats_frame, text="Full Document", font=(SANS_FONT, 9, "bold")).grid(row=0, column=1, sticky=tk.E, padx=20, pady=2)

        for idx, (label, full_val, sel_val) in enumerate(rows, start=1):
            ttk.Label(stats_frame, text=label).grid(row=idx, column=0, sticky=tk.W, pady=2)
            if has_sel:
                ttk.Label(stats_frame, text=f"{sel_val:,}").grid(row=idx, column=1, sticky=tk.E, padx=12, pady=2)
                ttk.Label(stats_frame, text=f"{full_val:,}").grid(row=idx, column=2, sticky=tk.E, pady=2)
            else:
                ttk.Label(stats_frame, text=f"{full_val:,}").grid(row=idx, column=1, sticky=tk.E, padx=20, pady=2)

        # Structure & Reading Time Frame
        more_frame = ttk.LabelFrame(body, text="Structure & Reading Estimates", padding=10)
        more_frame.pack(fill=tk.X, pady=(0, 10))

        struct_rows = [
            ("Section Headings:", f"{full_m['headings']}"),
            ("Embedded Tables:", f"{full_m['tables']}"),
            ("Figures & Images:", f"{full_m['figures']}"),
            ("Estimated Reading Time (200 wpm):", f"{full_m['read_time']}"),
            ("Estimated Speaking Time (130 wpm):", f"{full_m['speak_time']}"),
        ]

        for idx, (label, val_str) in enumerate(struct_rows):
            ttk.Label(more_frame, text=label).grid(row=idx, column=0, sticky=tk.W, pady=2)
            ttk.Label(more_frame, text=val_str, font=(SANS_FONT, 9, "bold")).grid(row=idx, column=1, sticky=tk.E, padx=20, pady=2)

        btn_row = ttk.Frame(body)
        btn_row.pack(fill=tk.X, side=tk.BOTTOM)
        close_btn = ttk.Button(btn_row, text="Close", command=self.destroy, width=10)
        close_btn.pack(side=tk.RIGHT)
        close_btn.focus_set()


class ImageExtractor:
    """
    Extracts images from documents alongside MarkItDown conversion.
    Supports: PDF, EPUB, DOCX, PPTX, XLSX.
    """
    
    @staticmethod
    def can_extract(filepath):
        """Check if we can extract images from this file type"""
        if DOC_IMAGE_EXTRACTOR_AVAILABLE:
            return DocumentImageExtractor.can_extract(filepath)
        ext = Path(filepath).suffix.lower()
        return ext in {'.pdf', '.epub', '.docx', '.pptx', '.xlsx'}
    
    @staticmethod
    def extract_images(filepath, output_dir, raw_markdown=""):
        """Extract images from document and return dict of extracted image paths."""
        if DOC_IMAGE_EXTRACTOR_AVAILABLE:
            _, extracted, _ = DocumentImageExtractor.extract_and_integrate(
                filepath, output_dir=output_dir, raw_markdown=raw_markdown
            )
            return extracted
        return {}
    
    @staticmethod
    def insert_image_references(markdown_text, extracted_images, output_dir):
        """Append extracted image references if not already present."""
        if not extracted_images:
            return markdown_text
        
        # If references already exist in markdown_text, return as is
        if re.search(r'!\[.*?\]\(.*?\)', markdown_text):
            return markdown_text

        # Otherwise add a section for extracted images
        image_section = "\n\n---\n\n## Extracted Images\n\n"
        for orig_path, local_path in extracted_images.items():
            filename = os.path.basename(local_path)
            image_section += f"![{filename}]({filename})\n\n"
        
        return markdown_text + image_section


class ImageHandler:
    """
    Handles safe image detection, validation, and rendering in markdown.
    
    Supports:
    - Base64 data URIs with strict validation
    - Local file paths (relative and absolute)
    - Thumbnail generation for memory efficiency
    - Click-to-expand functionality
    """
    
    # Supported image MIME types
    SUPPORTED_MIMES = {
        'image/png': 'png',
        'image/jpeg': 'jpeg', 
        'image/jpg': 'jpg',
        'image/gif': 'gif',
        'image/webp': 'webp',
        'image/bmp': 'bmp',
    }
    
    # Regex for valid markdown image syntax with data URI
    # Must match: ![alt](data:image/TYPE;base64,DATA)
    BASE64_IMAGE_PATTERN = re.compile(
        r'!\[([^\]]*)\]\(data:(image/(?:png|jpeg|jpg|gif|webp|bmp));base64,([A-Za-z0-9+/]+=*)\)',
        re.IGNORECASE
    )
    
    # Regex for file path images: ![alt](path/to/image.ext)
    # Also captures optional HTML-style attributes or size suffix
    FILE_IMAGE_PATTERN = re.compile(
        r'!\[([^\]]*)\]\(([^)\s]+\.(?:png|jpe?g|gif|webp|bmp))(?:\s*["\']([^"\']*)["\'])?\)',
        re.IGNORECASE
    )
    
    # Regex for HTML img tags (commonly used for sizing)
    HTML_IMG_PATTERN = re.compile(
        r'<img\s+[^>]*src=["\']([^"\']+)["\'][^>]*>',
        re.IGNORECASE
    )
    
    # Regex to extract width/height from HTML attributes
    WIDTH_PATTERN = re.compile(r'width\s*[=:]\s*["\']?(\d+)(?:px)?["\']?', re.IGNORECASE)
    HEIGHT_PATTERN = re.compile(r'height\s*[=:]\s*["\']?(\d+)(?:px)?["\']?', re.IGNORECASE)
    
    # Size limits for safety
    MAX_BASE64_LENGTH = 10 * 1024 * 1024  # 10MB max decoded size
    MIN_BASE64_LENGTH = 100  # Minimum viable image size
    
    # Thumbnail settings
    THUMBNAIL_SIZE = (150, 150)
    
    def __init__(self, base_path=None):
        """
        Initialize the image handler.
        
        Args:
            base_path: Base directory for resolving relative image paths
        """
        self.base_path = base_path or os.getcwd()
        self.image_cache = {}  # Cache for loaded images (keyed by hash)
        self.thumbnail_cache = {}  # Cache for thumbnails
        self._photo_refs = []  # Keep references to prevent garbage collection
    
    def clear_caches(self):
        """Clear image caches to free memory"""
        self.image_cache.clear()
        self.thumbnail_cache.clear()
        self._photo_refs.clear()
    
    def find_images(self, markdown_text):
        """
        Find all valid images in markdown text.
        Supports:
        - Standard markdown: ![alt](path)
        - HTML img tags: <img src="path" width="200">
        - Size hints in alt: ![alt|200x100](path)
        
        Returns a list of dicts with image info including optional width/height.
        """
        images = []
        
        # Find base64 images
        for match in self.BASE64_IMAGE_PATTERN.finditer(markdown_text):
            alt_text = match.group(1)
            mime_type = match.group(2)
            base64_data = match.group(3)
            
            # Parse size from alt text (format: "alt|200x100" or "alt|200")
            alt_text, width, height = self._parse_alt_size(alt_text)
            
            # Validate the base64 data
            if self._validate_base64(base64_data):
                images.append({
                    'start': match.start(),
                    'end': match.end(),
                    'full_match': match.group(0),
                    'alt': alt_text,
                    'type': 'base64',
                    'mime': mime_type,
                    'data': base64_data,
                    'width': width,
                    'height': height
                })
        
        # Find file path images (markdown syntax)
        for match in self.FILE_IMAGE_PATTERN.finditer(markdown_text):
            # Skip if this overlaps with a base64 match
            if any(img['start'] <= match.start() < img['end'] for img in images):
                continue
                
            alt_text = match.group(1)
            file_path = match.group(2)
            title = match.group(3) if match.lastindex >= 3 else None
            
            # Skip data URIs that might have been partially matched
            if file_path.startswith('data:'):
                continue
            
            # Parse extended parameters from alt text
            alt_info = self._parse_extended_alt(alt_text)
            alt_text = alt_info['alt']
            width = alt_info['width']
            height = alt_info['height']
            align = alt_info['align']
            caption = alt_info['caption']
            
            # Also check title for size hints if not already found
            if title and not width:
                w, h = self._parse_size_string(title)
                if w:
                    width, height = w, h
            
            images.append({
                'start': match.start(),
                'end': match.end(),
                'full_match': match.group(0),
                'alt': alt_text,
                'type': 'file',
                'path': file_path,
                'width': width,
                'height': height,
                'align': align,
                'caption': caption
            })
        
        # Find HTML img tags
        for match in self.HTML_IMG_PATTERN.finditer(markdown_text):
            # Skip if overlaps with existing matches
            if any(img['start'] <= match.start() < img['end'] for img in images):
                continue
            
            full_tag = match.group(0)
            src = match.group(1)
            
            # Skip data URIs
            if src.startswith('data:'):
                continue
            
            # Extract width and height from tag
            width_match = self.WIDTH_PATTERN.search(full_tag)
            height_match = self.HEIGHT_PATTERN.search(full_tag)
            
            width = int(width_match.group(1)) if width_match else None
            height = int(height_match.group(1)) if height_match else None
            
            # Try to find alt attribute
            alt_match = re.search(r'alt\s*=\s*["\']([^"\']*)["\']', full_tag, re.IGNORECASE)
            alt_text = alt_match.group(1) if alt_match else ''
            
            images.append({
                'start': match.start(),
                'end': match.end(),
                'full_match': full_tag,
                'alt': alt_text,
                'type': 'file',
                'path': src,
                'width': width,
                'height': height,
                'align': 'center',
                'caption': None,
                'is_html': True
            })
        
        return sorted(images, key=lambda x: x['start'])
    
    def _parse_extended_alt(self, alt_text):
        """
        Parse extended image syntax from alt text:
        Supports:
        - "description|width=450,align=center,caption='Figure 1'"
        - "description|400x300|center"
        - "description|400"
        - "description"
        Returns dict with: alt, width, height, align, caption
        """
        result = {
            'alt': alt_text,
            'width': None,
            'height': None,
            'align': 'center',
            'caption': None
        }
        if not alt_text or '|' not in alt_text:
            return result
        
        parts = alt_text.split('|')
        result['alt'] = parts[0].strip()
        param_str = '|'.join(parts[1:]).strip()

        # Check for key=value parameters
        kv_pattern = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^,;|]+))')
        kv_matches = list(kv_pattern.finditer(param_str))
        remaining_str = param_str

        if kv_matches:
            for m in kv_matches:
                k = m.group(1).lower()
                v = (m.group(2) or m.group(3) or m.group(4) or '').strip()
                if k == 'width':
                    dim = re.match(r'(\d+)', v)
                    if dim:
                        result['width'] = int(dim.group(1))
                elif k == 'height':
                    dim = re.match(r'(\d+)', v)
                    if dim:
                        result['height'] = int(dim.group(1))
                elif k == 'align':
                    if v.lower() in ('left', 'right', 'center'):
                        result['align'] = v.lower()
                elif k == 'caption':
                    result['caption'] = v
            remaining_str = kv_pattern.sub('', param_str)

        # Check for positional shorthand in remaining tokens
        tokens = [t.strip() for t in re.split(r'[,|]', remaining_str) if t.strip()]
        for token in tokens:
            m_dim = re.match(r'^(\d+)\s*[xX×]\s*(\d+)$', token)
            if m_dim:
                if result['width'] is None:
                    result['width'] = int(m_dim.group(1))
                if result['height'] is None:
                    result['height'] = int(m_dim.group(2))
                continue
            m_w = re.match(r'^(\d+)(?:px)?$', token)
            if m_w:
                if result['width'] is None:
                    result['width'] = int(m_w.group(1))
                continue
            if token.lower() in ('left', 'right', 'center'):
                result['align'] = token.lower()
                continue
            if not result['caption']:
                result['caption'] = token

        return result

    def _parse_alt_size(self, alt_text):
        """Backward compatibility helper returning (alt, width, height)"""
        info = self._parse_extended_alt(alt_text)
        return info['alt'], info['width'], info['height']
    
    def _parse_size_string(self, size_str):
        """Parse a size string like '200x100' or '200'"""
        if not size_str:
            return None, None
        
        # Try "WIDTHxHEIGHT" format
        match = re.match(r'(\d+)\s*[xX×]\s*(\d+)', size_str)
        if match:
            return int(match.group(1)), int(match.group(2))
        
        # Try just width
        match = re.match(r'(\d+)', size_str)
        if match:
            return int(match.group(1)), None
        
        return None, None
    
    def _validate_base64(self, data):
        """
        Validate base64 data for safety and correctness.
        
        Returns True if the data is valid and within safe limits.
        """
        if not data:
            return False
        
        # Check length bounds
        if len(data) < self.MIN_BASE64_LENGTH:
            return False
        
        # Estimate decoded size (base64 is ~4/3 of original)
        estimated_size = len(data) * 3 // 4
        if estimated_size > self.MAX_BASE64_LENGTH:
            return False
        
        # Check for valid base64 characters only
        if not re.match(r'^[A-Za-z0-9+/]*={0,2}$', data):
            return False
        
        # Check proper padding
        if len(data) % 4 != 0:
            return False
        
        return True
    
    def load_image(self, image_info):
        """
        Load an image from the given image info dict.
        
        Returns a PIL Image object or None if loading fails.
        """
        if not PIL_AVAILABLE:
            return None
        
        try:
            if image_info['type'] == 'base64':
                return self._load_base64_image(image_info['data'])
            elif image_info['type'] == 'file':
                return self._load_file_image(image_info['path'])
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
    
    def _load_base64_image(self, base64_data):
        """Load image from base64 data"""
        # Check cache first
        data_hash = hashlib.md5(base64_data.encode()).hexdigest()
        if data_hash in self.image_cache:
            return self.image_cache[data_hash]
        
        try:
            image_data = base64.b64decode(base64_data)
            image = Image.open(io.BytesIO(image_data))
            
            # Verify it's a valid image by accessing properties
            image.verify()
            
            # Reopen after verify (verify() leaves file in unusable state)
            image = Image.open(io.BytesIO(image_data))
            
            self.image_cache[data_hash] = image
            return image
        except Exception:
            return None
    
    def _load_file_image(self, file_path):
        """Load image from file path with robust fallback resolution."""
        resolved_path = None
        
        # Check direct path
        if os.path.isabs(file_path) and os.path.exists(file_path):
            resolved_path = file_path
        else:
            # Try relative to base_path
            candidate = os.path.normpath(os.path.join(self.base_path, file_path))
            if os.path.exists(candidate):
                resolved_path = candidate
            else:
                # Try just filename in base_path
                base_candidate = os.path.normpath(os.path.join(self.base_path, os.path.basename(file_path)))
                if os.path.exists(base_candidate):
                    resolved_path = base_candidate
                elif os.path.isdir(self.base_path):
                    # Search inside any _assets or images subfolders in base_path
                    filename = os.path.basename(file_path)
                    try:
                        for entry in os.scandir(self.base_path):
                            if entry.is_dir() and (entry.name.endswith('_assets') or entry.name in ('assets', 'images', 'Images', 'media')):
                                sub_candidate = os.path.join(entry.path, filename)
                                if os.path.exists(sub_candidate):
                                    resolved_path = sub_candidate
                                    break
                    except Exception:
                        pass

        if not resolved_path or not os.path.exists(resolved_path):
            return None

        file_path = os.path.normpath(resolved_path)

        # Check cache
        if file_path in self.image_cache:
            return self.image_cache[file_path]
        
        try:
            image = Image.open(file_path)
            image.load()  # Force load to catch errors early
            self.image_cache[file_path] = image
            return image
        except Exception:
            return None
    
    def create_thumbnail(self, image, max_size=None):
        """
        Create a thumbnail from a PIL Image.
        
        Returns a new PIL Image sized to fit within max_size.
        """
        if not PIL_AVAILABLE or image is None:
            return None
        
        max_size = max_size or self.THUMBNAIL_SIZE
        
        try:
            # Create a copy to avoid modifying original
            thumb = image.copy()
            thumb.thumbnail(max_size, Image.Resampling.LANCZOS)
            return thumb
        except Exception:
            return None
    
    def get_photo_image(self, image, thumbnail=True, max_size=None):
        """
        Convert PIL Image to Tkinter PhotoImage.
        
        Args:
            image: PIL Image object
            thumbnail: If True, create thumbnail; if False, use original size
            max_size: Maximum size tuple (width, height)
        
        Returns a PhotoImage suitable for use in Tkinter widgets.
        """
        if not PIL_AVAILABLE or image is None:
            return None
        
        try:
            if thumbnail:
                display_image = self.create_thumbnail(image, max_size)
            else:
                display_image = image
            
            if display_image is None:
                return None
            
            # Convert to RGB if necessary (for PNG with transparency, etc.)
            if display_image.mode in ('RGBA', 'P'):
                # Create white background
                background = Image.new('RGB', display_image.size, (255, 255, 255))
                if display_image.mode == 'P':
                    display_image = display_image.convert('RGBA')
                background.paste(display_image, mask=display_image.split()[-1] if display_image.mode == 'RGBA' else None)
                display_image = background
            elif display_image.mode != 'RGB':
                display_image = display_image.convert('RGB')
            
            photo = ImageTk.PhotoImage(display_image)
            self._photo_refs.append(photo)  # Keep reference
            return photo
        except Exception as e:
            print(f"Error creating PhotoImage: {e}")
            return None


class ImageViewerWindow(tk.Toplevel):
    """Popup window for viewing full-size images"""
    
    def __init__(self, parent, image, title="Image Viewer"):
        super().__init__(parent)
        self.title(title)
        self.image = image
        self.photo = None
        
        # Get screen dimensions
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        
        # Calculate appropriate window size (max 80% of screen)
        max_width = int(screen_width * 0.8)
        max_height = int(screen_height * 0.8)
        
        if PIL_AVAILABLE and image:
            # Resize image if too large
            img_width, img_height = image.size
            
            scale = min(max_width / img_width, max_height / img_height, 1.0)
            
            if scale < 1.0:
                new_size = (int(img_width * scale), int(img_height * scale))
                display_image = image.copy()
                display_image.thumbnail(new_size, Image.Resampling.LANCZOS)
            else:
                display_image = image
            
            # Convert to PhotoImage
            if display_image.mode in ('RGBA', 'P'):
                background = Image.new('RGB', display_image.size, (255, 255, 255))
                if display_image.mode == 'P':
                    display_image = display_image.convert('RGBA')
                background.paste(display_image, mask=display_image.split()[-1] if display_image.mode == 'RGBA' else None)
                display_image = background
            elif display_image.mode != 'RGB':
                display_image = display_image.convert('RGB')
            
            self.photo = ImageTk.PhotoImage(display_image)
            
            # Create canvas with scrollbars
            canvas_frame = ttk.Frame(self)
            canvas_frame.pack(fill=tk.BOTH, expand=True)
            
            canvas = tk.Canvas(canvas_frame, bg='#2d2d2d')
            canvas.pack(fill=tk.BOTH, expand=True)
            
            canvas.create_image(
                display_image.size[0] // 2,
                display_image.size[1] // 2,
                image=self.photo,
                anchor=tk.CENTER
            )
            
            # Set window size
            win_width = min(display_image.size[0] + 20, max_width)
            win_height = min(display_image.size[1] + 50, max_height)
            self.geometry(f"{win_width}x{win_height}")
        else:
            ttk.Label(self, text="Image could not be displayed").pack(pady=20)
            self.geometry("300x100")
        
        # Close button
        ttk.Button(self, text="Close", command=self.destroy).pack(pady=5)
        
        # Center window
        self.update_idletasks()
        x = (screen_width - self.winfo_width()) // 2
        y = (screen_height - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")
        
        # Bind Escape to close
        self.bind("<Escape>", lambda e: self.destroy())


class PageView(tk.Frame):
    """
    A 'desk' with a fixed-width, centred 'sheet' (Word-style page) on top of it.

    The caller creates a tk.Text whose parent is `self.sheet` and registers it with
    `attach_text`. Page width, margins and the scrollbar are managed here; zoom scales
    the page width and margins so wrapping stays identical at every zoom level.
    """

    PAGE_INCHES = {'Letter': 8.5, 'A4': 8.27, 'Legal': 8.5, 'Narrow': 7.0, 'Wide': 10.0}
    PAGE_DIMENSIONS = {
        'Letter': (8.5, 11.0),
        'A4': (8.27, 11.69),
        'Legal': (8.5, 14.0),
        'Narrow': (7.0, 11.0),
        'Wide': (10.0, 11.0),
    }
    MARGIN_INCHES = {'Normal': 1.0, 'Narrow': 0.5, 'Wide': 1.5}
    GUTTER = 24    # minimum desk space left/right of the sheet (px at 96 dpi)
    TOP_GAP = 16   # desk space above/below the sheet (px at 96 dpi)

    def __init__(self, parent, desk_bg, page_bg, on_zoom_wheel=None, max_margin_in=None, **kwargs):
        super().__init__(parent, bg=desk_bg, **kwargs)
        self.on_zoom_wheel = on_zoom_wheel
        self.max_margin_in = max_margin_in
        self.on_resized = None        # callback fired when the text column width changes
        self.zoom = 1.0
        self.page_size = 'Letter'
        self.margin = 'Normal'
        self.orientation = 'portrait'
        self.enabled = True
        self.text = None
        self.content_width = 600
        self._last_layout = None

        self.scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Shadow is created before the sheet so the sheet stacks above it
        self.shadow = tk.Frame(self, bg=_shade_color(desk_bg, -0.18))
        self.sheet = tk.Frame(self, bg=page_bg, highlightthickness=1,
                              highlightbackground=_shade_color(page_bg, -0.12))
        self.hbar = ttk.Scrollbar(self.sheet, orient=tk.HORIZONTAL)

        self.bind('<Configure>', self._relayout)
        for w in (self, self.sheet, self.shadow):
            w.bind('<MouseWheel>', self._wheel)
            w.bind('<Control-MouseWheel>', self._ctrl_wheel)

    def attach_text(self, text_widget):
        """Place an already-created Text widget (child of self.sheet) on the page."""
        self.text = text_widget
        text_widget.config(relief=tk.FLAT, borderwidth=0, highlightthickness=0,
                           yscrollcommand=self.scrollbar.set)
        text_widget.pack(fill=tk.BOTH, expand=True)
        self.scrollbar.config(command=text_widget.yview)
        self.hbar.config(command=text_widget.xview)

    def dpi(self):
        try:
            return self.winfo_fpixels('1i')
        except tk.TclError:
            return 96.0

    def page_size_inches(self) -> Tuple[float, float]:
        """Return (width_in, height_in) accounting for portrait/landscape orientation."""
        w, h = self.PAGE_DIMENSIONS.get(
            self.page_size,
            (self.PAGE_INCHES.get(self.page_size, 8.5), 11.0),
        )
        if self.orientation == 'landscape':
            return (h, w)
        return (w, h)

    def page_height_px(self) -> int:
        """Pixel height of one page at the current DPI, zoom, and orientation."""
        return int(self.page_size_inches()[1] * self.dpi() * self.zoom)

    def set_hscroll(self, enabled):
        """Show a horizontal scrollbar inside the sheet (used when word wrap is off)."""
        if not self.text:
            return
        if enabled:
            self.text.config(xscrollcommand=self.hbar.set)
            self.hbar.pack(side=tk.BOTTOM, fill=tk.X, before=self.text)
        else:
            self.text.config(xscrollcommand='')
            self.hbar.pack_forget()

    def set_zoom(self, zoom):
        self.zoom = zoom
        self._relayout()

    def set_page(self, size=None, margin=None, enabled=None, orientation=None):
        if size is not None:
            self.page_size = size
        if margin is not None:
            self.margin = margin
        if enabled is not None:
            self.enabled = enabled
        if orientation is not None:
            ori = str(orientation).strip().lower()
            self.orientation = 'landscape' if ori == 'landscape' else 'portrait'
        self._relayout()

    def set_colors(self, desk_bg, page_bg):
        self.config(bg=desk_bg)
        self.shadow.config(bg=_shade_color(desk_bg, -0.4 if _is_dark_color(desk_bg) else -0.18))
        border = _shade_color(page_bg, 0.15 if _is_dark_color(page_bg) else -0.12)
        self.sheet.config(bg=page_bg, highlightbackground=border)

    def max_page_width(self):
        """Pixel width the sheet would have at the current zoom if the window were unlimited."""
        return int(self.page_size_inches()[0] * self.dpi() * self.zoom)

    def fit_zoom(self):
        """Zoom factor at which the sheet exactly fills the desk (minus gutters)."""
        dpi = self.dpi()
        avail = self.winfo_width() - self.scrollbar.winfo_reqwidth() - 2 * int(self.GUTTER * dpi / 96)
        base = self.page_size_inches()[0] * dpi
        return max(0.25, avail / base) if avail > 0 else 1.0

    def _wheel(self, event):
        if self.text is not None:
            delta = int(-event.delta / 40) if event.delta else 0
            if delta:
                self.text.yview_scroll(delta, 'units')
        return 'break'

    def _ctrl_wheel(self, event):
        if self.on_zoom_wheel:
            return self.on_zoom_wheel(event)
        return 'break'

    def _relayout(self, event=None):
        dw, dh = self.winfo_width(), self.winfo_height()
        if dw < 60 or dh < 60:
            return
        dpi = self.dpi()
        avail = max(100, dw - self.scrollbar.winfo_reqwidth())
        if self.enabled:
            gutter = int(self.GUTTER * dpi / 96)
            gap = int(self.TOP_GAP * dpi / 96)
            page_w = max(int(2 * dpi), min(self.max_page_width(), avail - 2 * gutter))
            x = (avail - page_w) // 2
            h = max(50, dh - 2 * gap)
            self.shadow.place(x=x + 3, y=gap + 3, width=page_w, height=h)
            self.sheet.place(x=x, y=gap, width=page_w, height=h)
            margin_in = self.MARGIN_INCHES.get(self.margin, 1.0)
            if self.max_margin_in is not None:
                margin_in = min(margin_in, self.max_margin_in)
            pad = max(int(0.15 * dpi), min(int(margin_in * dpi * self.zoom), page_w // 4))
        else:
            page_w = avail
            self.shadow.place_forget()
            self.sheet.place(x=0, y=0, width=avail, height=dh)
            pad = int(0.25 * dpi)
        self.content_width = max(100, page_w - 2 * pad)
        if self.text is not None:
            self.text.config(padx=pad, pady=int(pad * 0.6))
        layout = (page_w, pad, self.orientation)
        if layout != self._last_layout:
            self._last_layout = layout
            if self.on_resized:
                self.on_resized()


ARTICLE_TYPES = OrderedDict([
    ('continuous', {
        'id': 'continuous',
        'label': 'Continuous Scroll',
        'paginated': False,
        'page_size': 'Letter',
        'margin': 'Normal',
        'line_spacing': 1.0,
        'visual_font': 'Segoe UI',
    }),
    ('article', {
        'id': 'article',
        'label': 'Article (A4)',
        'paginated': True,
        'page_size': 'A4',
        'margin': 'Normal',
        'line_spacing': 1.5,
        'visual_font': 'Georgia',
    }),
    ('academic', {
        'id': 'academic',
        'label': 'Academic Paper',
        'paginated': True,
        'page_size': 'Letter',
        'margin': 'Normal',
        'line_spacing': 2.0,
        'visual_font': 'Times New Roman',
    }),
    ('brief', {
        'id': 'brief',
        'label': 'Executive Brief',
        'paginated': True,
        'page_size': 'Letter',
        'margin': 'Narrow',
        'line_spacing': 1.0,
        'visual_font': 'Calibri',
    }),
    ('manuscript', {
        'id': 'manuscript',
        'label': 'Manuscript (Legal)',
        'paginated': True,
        'page_size': 'Legal',
        'margin': 'Wide',
        'line_spacing': 2.0,
        'visual_font': 'Courier New',
    }),
])

_DOC_LAYOUT_RE = re.compile(r'^\s*<!--\s*doc-layout\s*:\s*(.*?)\s*-->\s*$', re.IGNORECASE)
_PAGEBREAK_RE = re.compile(r'^\s*<!--\s*page-?break(?:\s*[:\s]\s*(.*?))?\s*-->\s*$', re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r'^\s*(`{3,}|~{3,})')

_PAGE_SIZE_CANON = {'letter': 'Letter', 'a4': 'A4', 'legal': 'Legal', 'narrow': 'Narrow', 'wide': 'Wide'}
_MARGIN_CANON = {'normal': 'Normal', 'narrow': 'Narrow', 'wide': 'Wide'}
_ORIENT_CANON = {'portrait': 'portrait', 'landscape': 'landscape'}


def _match_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if *line* closes an active fenced code block."""
    return bool(re.match(rf'^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$', line))


def _normalize_layout_dict(layout: Dict[str, Any], default_page_size: str = 'Letter',
                           default_margin: str = 'Normal') -> Dict[str, Any]:
    """Normalize layout dictionary fields to canonical casing and allowed values."""
    def_ps = _PAGE_SIZE_CANON.get(str(default_page_size or 'Letter').strip().lower(), 'Letter')
    def_mg = _MARGIN_CANON.get(str(default_margin or 'Normal').strip().lower(), 'Normal')
    raw_type = str((layout or {}).get('type', 'continuous')).strip().lower()
    t = raw_type if raw_type in ARTICLE_TYPES else 'continuous'
    ps = _PAGE_SIZE_CANON.get(str((layout or {}).get('page_size', def_ps)).strip().lower(), def_ps)
    mg = _MARGIN_CANON.get(str((layout or {}).get('margin', def_mg)).strip().lower(), def_mg)
    ori = _ORIENT_CANON.get(str((layout or {}).get('orientation', 'portrait')).strip().lower(), 'portrait')
    pag = bool((layout or {}).get('paginated', False))
    return {
        'type': t,
        'page_size': ps,
        'margin': mg,
        'orientation': ori,
        'paginated': pag,
    }


def parse_doc_layout_header(content: str, default_page_size: str = 'Letter',
                            default_margin: str = 'Normal') -> Dict[str, Any]:
    """Parse optional line-1 `<!-- doc-layout: ... -->` directive from Markdown content."""
    def_ps = _PAGE_SIZE_CANON.get(str(default_page_size or 'Letter').strip().lower(), 'Letter')
    def_mg = _MARGIN_CANON.get(str(default_margin or 'Normal').strip().lower(), 'Normal')
    result: Dict[str, Any] = {
        'type': 'continuous',
        'page_size': def_ps,
        'margin': def_mg,
        'orientation': 'portrait',
        'paginated': False,
        'has_header': False,
    }
    lines = (content or '').split('\n')
    if not lines:
        return result
    m = _DOC_LAYOUT_RE.match(lines[0])
    if not m:
        return result

    result['has_header'] = True
    body = m.group(1) or ''
    explicit_paginated = None
    for km in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^,;\s]+))', body):
        key = km.group(1).strip().lower()
        val = (km.group(2) if km.group(2) is not None else (km.group(3) if km.group(3) is not None else (km.group(4) or ''))).strip()
        val_l = val.lower()
        if key in ('type', 'article_type'):
            if val_l in ARTICLE_TYPES:
                result['type'] = val_l
        elif key in ('page_size', 'size'):
            if val_l in _PAGE_SIZE_CANON:
                result['page_size'] = _PAGE_SIZE_CANON[val_l]
        elif key == 'margin':
            if val_l in _MARGIN_CANON:
                result['margin'] = _MARGIN_CANON[val_l]
        elif key == 'orientation':
            if val_l in _ORIENT_CANON:
                result['orientation'] = _ORIENT_CANON[val_l]
        elif key == 'paginated':
            if val_l in ('true', '1', 'yes'):
                explicit_paginated = True
            elif val_l in ('false', '0', 'no'):
                explicit_paginated = False

    if explicit_paginated is not None:
        result['paginated'] = explicit_paginated
    else:
        result['paginated'] = bool(ARTICLE_TYPES[result['type']]['paginated'])
    return result


def build_doc_layout_directive(layout: Dict[str, Any]) -> str:
    """Build canonical line-1 `<!-- doc-layout: ... -->` directive."""
    norm = _normalize_layout_dict(layout)
    pag_str = 'true' if norm['paginated'] else 'false'
    return (
        f"<!-- doc-layout: type={norm['type']}, page_size={norm['page_size']}, "
        f"margin={norm['margin']}, orientation={norm['orientation']}, paginated={pag_str} -->"
    )


def parse_pagebreak_directive(line: str) -> Optional[Dict[str, Any]]:
    """Parse a standalone `<!-- pagebreak ... -->` line, returning {'orientation': ...} or None."""
    m = _PAGEBREAK_RE.match(line or '')
    if not m:
        return None
    arg_str = (m.group(1) or '').strip()
    orientation: Optional[str] = None
    if arg_str:
        om = re.search(r'orientation\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s,;]+))', arg_str, re.IGNORECASE)
        if om:
            raw_ori = (om.group(1) or om.group(2) or om.group(3) or '').strip().lower()
            if raw_ori in _ORIENT_CANON:
                orientation = _ORIENT_CANON[raw_ori]
        else:
            bm = re.search(r'\b(portrait|landscape)\b', arg_str, re.IGNORECASE)
            if bm:
                orientation = _ORIENT_CANON[bm.group(1).lower()]
    return {'orientation': orientation}


def build_pagebreak_directive(orientation: Optional[str] = None) -> str:
    """Build canonical standalone `<!-- pagebreak -->` directive."""
    if orientation is not None:
        ori = str(orientation).strip().lower()
        if ori in _ORIENT_CANON:
            return f'<!-- pagebreak orientation="{ori}" -->'
    return '<!-- pagebreak -->'


def _summarize_page_metadata(page_num: int, start_line: int, end_line: int,
                             break_line: Optional[int], orientation: str,
                             page_size: str, page_lines: List[str],
                             skip_first_directive: bool = False) -> Dict[str, Any]:
    """Compute structural metadata for a single parsed document page."""
    title = ""
    word_count = 0
    has_table = False
    has_image = False
    has_code = False

    fence_state: Optional[Tuple[str, int]] = None
    in_tbl = False
    tbl_lines: List[str] = []

    for idx, line in enumerate(page_lines):
        if skip_first_directive and idx == 0 and _DOC_LAYOUT_RE.match(line):
            continue
        stripped = line.strip()
        if fence_state is None:
            mf = _FENCE_OPEN_RE.match(line)
            if mf:
                if in_tbl and any(re.match(r'^\|(\s*:?-+:?\s*\|)+$', tl.strip()) for tl in tbl_lines):
                    has_table = True
                in_tbl = False
                tbl_lines = []
                fence_state = (mf.group(1)[0], len(mf.group(1)))
                has_code = True
                continue
        else:
            if _match_fence_close(line, fence_state[0], fence_state[1]):
                fence_state = None
                continue
            word_count += len(re.findall(r'\S+', line))
            continue

        if stripped.startswith('|') and stripped.endswith('|'):
            in_tbl = True
            tbl_lines.append(line)
        else:
            if in_tbl:
                if any(re.match(r'^\|(\s*:?-+:?\s*\|)+$', tl.strip()) for tl in tbl_lines):
                    has_table = True
                in_tbl = False
                tbl_lines = []

        if re.search(r'!\[[^\]]*\]\([^)]+\)|<img\s+[^>]*src\s*=', line, re.IGNORECASE):
            has_image = True

        if (parse_pagebreak_directive(line) is None
                and not _DOC_LAYOUT_RE.match(line)
                and not _DOC_COMMENTS_RE.match(line)):
            clean_for_wc = _INLINE_COMMENT_ANY_RE.sub('', line)
            word_count += len(re.findall(r'\S+', clean_for_wc))
            stripped_clean = _INLINE_COMMENT_ANY_RE.sub('', stripped).strip()
            if not title and stripped_clean:
                hm = re.match(r'^#{1,6}\s+(.+)$', stripped_clean)
                if hm:
                    clean_t = re.sub(r'[*_`~]+', '', hm.group(1)).strip()
                    title = clean_t[:48]
                elif stripped_clean not in ('---', '***', '___') and not stripped_clean.startswith('<div'):
                    clean_t = re.sub(r'[*_`~]+', '', stripped_clean).strip()
                    if clean_t:
                        title = (clean_t[:45] + '…') if len(clean_t) > 48 else clean_t

    if in_tbl and any(re.match(r'^\|(\s*:?-+:?\s*\|)+$', tl.strip()) for tl in tbl_lines):
        has_table = True

    return {
        'page_num': page_num,
        'start_line': start_line,
        'end_line': end_line,
        'break_line': break_line,
        'orientation': orientation,
        'page_size': page_size,
        'title': title,
        'word_count': word_count,
        'has_table': has_table,
        'has_image': has_image,
        'has_code': has_code,
        'lines': list(page_lines),
    }


def parse_document_pages(content: str, default_page_size: str = 'Letter',
                         default_margin: str = 'Normal') -> Dict[str, Any]:
    """Parse layout header and page breaks (ignoring fenced code blocks) into structured page records."""
    layout = parse_doc_layout_header(content, default_page_size=default_page_size, default_margin=default_margin)
    raw_lines = (content or '').split('\n')
    pages: List[Dict[str, Any]] = []

    fence_state: Optional[Tuple[str, int]] = None
    cur_start = 2 if (layout['has_header'] and len(raw_lines) >= 2) else 1
    cur_break_line: Optional[int] = None
    cur_orient = layout['orientation']
    cur_lines: List[str] = []
    page_num = 1

    for lineno, line in enumerate(raw_lines, start=1):
        if fence_state is None:
            mf = _FENCE_OPEN_RE.match(line)
            if mf:
                fence_state = (mf.group(1)[0], len(mf.group(1)))
                cur_lines.append(line)
                continue
        else:
            if _match_fence_close(line, fence_state[0], fence_state[1]):
                fence_state = None
            cur_lines.append(line)
            continue

        pb = parse_pagebreak_directive(line)
        if pb is not None:
            end_line = max(cur_start - 1, lineno - 1)
            pages.append(_summarize_page_metadata(
                page_num=page_num,
                start_line=cur_start,
                end_line=end_line,
                break_line=cur_break_line,
                orientation=cur_orient,
                page_size=layout['page_size'],
                page_lines=cur_lines,
                skip_first_directive=(page_num == 1 and layout['has_header']),
            ))
            page_num += 1
            cur_start = lineno + 1
            cur_break_line = lineno
            cur_orient = pb['orientation'] or layout['orientation']
            cur_lines = []
        else:
            cur_lines.append(line)

    pages.append(_summarize_page_metadata(
        page_num=page_num,
        start_line=cur_start,
        end_line=len(raw_lines),
        break_line=cur_break_line,
        orientation=cur_orient,
        page_size=layout['page_size'],
        page_lines=cur_lines,
        skip_first_directive=(page_num == 1 and layout['has_header']),
    ))

    return {'layout': layout, 'pages': pages}


def remove_all_page_breaks(content: str) -> str:
    """Remove all standalone `<!-- pagebreak ... -->` lines outside fenced code blocks."""
    raw_lines = (content or '').split('\n')
    out: List[str] = []
    fence_state: Optional[Tuple[str, int]] = None
    for line in raw_lines:
        if fence_state is None:
            mf = _FENCE_OPEN_RE.match(line)
            if mf:
                fence_state = (mf.group(1)[0], len(mf.group(1)))
                out.append(line)
                continue
            if parse_pagebreak_directive(line) is not None:
                continue
            out.append(line)
        else:
            if _match_fence_close(line, fence_state[0], fence_state[1]):
                fence_state = None
            out.append(line)
    return '\n'.join(out)


def auto_paginate_markdown(content: str, page_size: str = 'A4', margin: str = 'Normal',
                           orientation: str = 'portrait', font_size: int = 11,
                           line_spacing: float = 1.5) -> str:
    """Idempotently insert `<!-- pagebreak -->` directives at natural block boundaries."""
    stripped_content = remove_all_page_breaks(content or '')
    if not stripped_content.strip():
        return stripped_content

    ps = _PAGE_SIZE_CANON.get(str(page_size or 'A4').strip().lower(), 'A4')
    mg = _MARGIN_CANON.get(str(margin or 'Normal').strip().lower(), 'Normal')
    ori = _ORIENT_CANON.get(str(orientation or 'portrait').strip().lower(), 'portrait')
    w_in, h_in = PageView.PAGE_DIMENSIONS.get(ps, (8.27, 11.69))
    if ori == 'landscape':
        w_in, h_in = h_in, w_in
    m_in = PageView.MARGIN_INCHES.get(mg, 1.0)
    usable_w = max(2.5, w_in - 2.0 * m_in)
    usable_h = max(3.0, h_in - 2.0 * m_in)
    pt = max(8, min(24, int(font_size or 11)))
    ls = max(1.0, min(2.5, float(line_spacing or 1.5)))
    chars_per_line = max(28, int(usable_w * 72.0 / (pt * 0.52)))
    lines_per_page = max(10, int(usable_h * 72.0 / (pt * ls * 1.25)))

    raw_lines = stripped_content.split('\n')
    n = len(raw_lines)
    # Build blocks: (lines_list, est_visual_lines, is_heading, is_blank, is_header, is_atomic)
    blocks: List[Tuple[List[str], int, bool, bool, bool, bool]] = []
    i = 0
    while i < n:
        line = raw_lines[i]
        if i == 0 and _DOC_LAYOUT_RE.match(line):
            blocks.append(([line], 0, False, False, True, True))
            i += 1
            continue

        mf = _FENCE_OPEN_RE.match(line)
        if mf:
            fc, fl = mf.group(1)[0], len(mf.group(1))
            blk = [line]
            i += 1
            while i < n:
                blk.append(raw_lines[i])
                if _match_fence_close(raw_lines[i], fc, fl):
                    i += 1
                    break
                i += 1
            est = sum(max(1, (len(x) + chars_per_line - 1) // chars_per_line) for x in blk) + 1
            blocks.append((blk, est, False, False, False, True))
            continue

        s = line.strip()
        if s.startswith('|') and s.endswith('|'):
            j = i
            tbl_blk: List[str] = []
            while j < n and raw_lines[j].strip().startswith('|') and raw_lines[j].strip().endswith('|'):
                tbl_blk.append(raw_lines[j])
                j += 1
            if any(re.match(r'^\|(\s*:?-+:?\s*\|)+$', tl.strip()) for tl in tbl_blk):
                est = len(tbl_blk) + 2
                blocks.append((tbl_blk, est, False, False, False, True))
                i = j
                continue

        if not s:
            blocks.append(([line], 1, False, True, False, False))
            i += 1
            continue

        if re.match(r'^#{1,6}\s+', s):
            est = max(2, (len(line) + chars_per_line - 1) // chars_per_line + 1)
            blocks.append(([line], est, True, False, False, True))
            i += 1
            continue

        if re.match(r'^\s*(!\[[^\]]*\]\([^)]+\)|<img\s+[^>]*>)\s*$', line, re.IGNORECASE):
            blocks.append(([line], 10, False, False, False, True))
            i += 1
            continue

        # Contiguous prose / list block separated by blank lines, headings, tables, fences, or images
        para: List[str] = []
        while i < n:
            cl = raw_lines[i]
            cs = cl.strip()
            if (not cs or _FENCE_OPEN_RE.match(cl) or re.match(r'^#{1,6}\s+', cs)
                    or (cs.startswith('|') and cs.endswith('|'))
                    or re.match(r'^\s*(!\[[^\]]*\]\([^)]+\)|<img\s+[^>]*>)\s*$', cl, re.IGNORECASE)):
                break
            para.append(cl)
            i += 1
        est = sum(max(1, (len(x) + chars_per_line - 1) // chars_per_line) for x in para)
        blocks.append((para, est, False, False, False, False))

    out_lines: List[str] = []
    cur_used = 0
    has_substantive_on_page = False

    for b_idx, (blk_lines, est, is_heading, is_blank, is_header, is_atomic) in enumerate(blocks):
        if is_header:
            out_lines.extend(blk_lines)
            continue

        if is_blank:
            out_lines.extend(blk_lines)
            if has_substantive_on_page:
                cur_used += est
            continue

        # Break cleanly before this non-blank block when page capacity is exceeded,
        # or before a heading that sits near the bottom of a page.
        should_break = False
        if has_substantive_on_page:
            if cur_used + est > lines_per_page:
                should_break = True
            elif is_heading and cur_used >= int(lines_per_page * 0.72):
                should_break = True

        if should_break:
            out_lines.append('<!-- pagebreak -->')
            cur_used = 0
            has_substantive_on_page = False

        # Never split fenced code blocks or Markdown tables; only split oversized prose blocks at line level
        if not is_heading and not is_atomic and len(blk_lines) > 1 and est > lines_per_page:
            for pl in blk_lines:
                pl_est = max(1, (len(pl) + chars_per_line - 1) // chars_per_line)
                if has_substantive_on_page and cur_used + pl_est > lines_per_page:
                    out_lines.append('<!-- pagebreak -->')
                    cur_used = 0
                    has_substantive_on_page = False
                out_lines.append(pl)
                cur_used += pl_est
                has_substantive_on_page = True
        else:
            out_lines.extend(blk_lines)
            cur_used += est
            has_substantive_on_page = True

    return '\n'.join(out_lines)


def set_doc_layout_in_content(content: str, layout_updates: Dict[str, Any],
                              default_page_size: str = 'Letter',
                              default_margin: str = 'Normal') -> str:
    """Update or insert line-1 `<!-- doc-layout: ... -->`, or remove it if back to plain default."""
    cur = parse_doc_layout_header(content, default_page_size=default_page_size, default_margin=default_margin)
    merged = {
        'type': cur['type'],
        'page_size': cur['page_size'],
        'margin': cur['margin'],
        'orientation': cur['orientation'],
        'paginated': cur['paginated'],
    }
    if layout_updates:
        merged.update(layout_updates)
    norm = _normalize_layout_dict(merged, default_page_size=default_page_size, default_margin=default_margin)

    lines = (content or '').split('\n')
    has_header = bool(lines and _DOC_LAYOUT_RE.match(lines[0]))
    pages_info = parse_document_pages(content, default_page_size=default_page_size, default_margin=default_margin)
    has_breaks = len(pages_info['pages']) > 1

    is_plain_default = (
        norm['type'] == 'continuous'
        and not norm['paginated']
        and norm['orientation'] == 'portrait'
        and not has_breaks
    )

    if is_plain_default:
        if has_header:
            lines.pop(0)
        return '\n'.join(lines)

    directive = build_doc_layout_directive(norm)
    if has_header:
        lines[0] = directive
    else:
        if lines == ['']:
            lines = [directive]
        else:
            lines.insert(0, directive)
    return '\n'.join(lines)


def set_page_orientation_in_content(content: str, page_num: int, new_orientation: str,
                                    default_page_size: str = 'Letter',
                                    default_margin: str = 'Normal') -> str:
    """Update Page 1 (`<!-- doc-layout: ... -->`) or Page >= 2 (`<!-- pagebreak ... -->`) orientation."""
    ori = 'landscape' if str(new_orientation or '').strip().lower() == 'landscape' else 'portrait'
    info = parse_document_pages(content, default_page_size=default_page_size, default_margin=default_margin)

    if int(page_num) <= 1:
        old_ori = info['layout']['orientation']
        working_content = content or ''
        if old_ori != ori and len(info['pages']) > 1:
            lines = working_content.split('\n')
            changed_breaks = False
            for p in info['pages'][1:]:
                b_ln = p.get('break_line')
                if b_ln is not None:
                    idx = b_ln - 1
                    if 0 <= idx < len(lines):
                        pb = parse_pagebreak_directive(lines[idx])
                        if pb is not None and pb.get('orientation') is None:
                            lines[idx] = build_pagebreak_directive(old_ori)
                            changed_breaks = True
            if changed_breaks:
                working_content = '\n'.join(lines)
        layout = dict(info['layout'])
        layout['orientation'] = ori
        layout['paginated'] = True
        return set_doc_layout_in_content(
            working_content, layout, default_page_size=default_page_size, default_margin=default_margin
        )

    target_page = next((p for p in info['pages'] if p['page_num'] == int(page_num)), None)
    if not target_page or target_page.get('break_line') is None:
        return content

    lines = (content or '').split('\n')
    idx = target_page['break_line'] - 1
    if 0 <= idx < len(lines):
        lines[idx] = build_pagebreak_directive(ori)
        return '\n'.join(lines)
    return content


_LATEX_SYMBOLS = {
    r'\alpha': 'α', r'\beta': 'β', r'\gamma': 'γ', r'\delta': 'δ',
    r'\epsilon': 'ε', r'\varepsilon': 'ε', r'\zeta': 'ζ', r'\eta': 'η',
    r'\theta': 'θ', r'\vartheta': 'ϑ', r'\iota': 'ι', r'\kappa': 'κ',
    r'\lambda': 'λ', r'\mu': 'μ', r'\nu': 'ν', r'\xi': 'ξ',
    r'\pi': 'π', r'\rho': 'ρ', r'\sigma': 'σ', r'\tau': 'τ',
    r'\upsilon': 'υ', r'\phi': 'φ', r'\varphi': 'ϕ', r'\chi': 'χ',
    r'\psi': 'ψ', r'\omega': 'ω',
    r'\Gamma': 'Γ', r'\Delta': 'Δ', r'\Theta': 'Θ', r'\Lambda': 'Λ',
    r'\Xi': 'Ξ', r'\Pi': 'Π', r'\Sigma': 'Σ', r'\Upsilon': 'Υ',
    r'\Phi': 'Φ', r'\Psi': 'Ψ', r'\Omega': 'Ω',
    r'\pm': '±', r'\mp': '∓', r'\times': '×', r'\div': '÷',
    r'\cdot': '⋅', r'\ast': '∗', r'\star': '⋆', r'\circ': '∘',
    r'\bullet': '∙', r'\oplus': '⊕', r'\otimes': '⊗',
    r'\leq': '≤', r'\le': '≤', r'\geq': '≥', r'\ge': '≥',
    r'\neq': '≠', r'\ne': '≠', r'\approx': '≈', r'\equiv': '≡',
    r'\sim': '∼', r'\simeq': '≃', r'\cong': '≅', r'\propto': '∝',
    r'\ll': '≪', r'\gg': '≫', r'\infty': '∞', r'\partial': '∂',
    r'\nabla': '∇', r'\sum': '∑', r'\prod': '∏', r'\coprod': '∐',
    r'\int': '∫', r'\iint': '∬', r'\iiint': '∭', r'\oint': '∮',
    r'\in': '∈', r'\notin': '∉', r'\ni': '∋',
    r'\subset': '⊂', r'\supset': '⊃', r'\subseteq': '⊆', r'\supseteq': '⊇',
    r'\cup': '∪', r'\cap': '∩', r'\emptyset': '∅', r'\varnothing': '∅',
    r'\forall': '∀', r'\exists': '∃', r'\nexists': '∄',
    r'\neg': '¬', r'\lnot': '¬', r'\land': '∧', r'\lor': '∨',
    r'\Rightarrow': '⇒', r'\Leftarrow': '⇐', r'\Leftrightarrow': '⇔',
    r'\iff': '⇔', r'\implies': '⇒',
    r'\rightarrow': '→', r'\to': '→', r'\leftarrow': '←',
    r'\leftrightarrow': '↔', r'\mapsto': '↦',
    r'\uparrow': '↑', r'\downarrow': '↓',
    r'\therefore': '∴', r'\because': '∵', r'\angle': '∠',
    r'\perp': '⊥', r'\parallel': '∥', r'\degree': '°', r'\prime': '′',
}

_SUPERSCRIPT_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SUBSCRIPT_MAP = str.maketrans("0123456789+-=()ijknm", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ᵢⱼₖₙₘ")


def _latex_to_unicode(expr: str) -> str:
    """Convert common LaTeX math commands, fractions, roots, and sub/superscripts into readable Unicode."""
    if not expr:
        return expr
    out = expr.strip()
    # Replace \frac{a}{b} -> (a)/(b) or a/b
    out = re.sub(
        r'\\frac\{([^{}]+)\}\{([^{}]+)\}',
        lambda m: f"{m.group(1)}/{m.group(2)}" if len(m.group(1)) == 1 and len(m.group(2)) == 1 else f"({m.group(1)})/({m.group(2)})",
        out
    )
    # Replace \sqrt{x} -> √(x) or √x
    out = re.sub(
        r'\\sqrt\{([^{}]+)\}',
        lambda m: f"√{m.group(1)}" if len(m.group(1)) == 1 else f"√({m.group(1)})",
        out
    )
    # Replace known control words (longest first so \Leftrightarrow beats \Leftarrow)
    for cmd in sorted(_LATEX_SYMBOLS.keys(), key=len, reverse=True):
        out = re.sub(re.escape(cmd) + r'(?![a-zA-Z])', _LATEX_SYMBOLS[cmd], out)
    # Convert ^{...} and ^x when all characters have Unicode superscript equivalents
    def _sup_repl(m):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        if all(ch in "0123456789+-=()ni" for ch in inner):
            return inner.translate(_SUPERSCRIPT_MAP)
        return f"^({inner})" if len(inner) > 1 else f"^{inner}"

    def _sub_repl(m):
        inner = m.group(1) if m.group(1) is not None else m.group(2)
        if all(ch in "0123456789+-=()ijknm" for ch in inner):
            return inner.translate(_SUBSCRIPT_MAP)
        return f"_({inner})" if len(inner) > 1 else f"_{inner}"

    out = re.sub(r'\^\{([^{}]+)\}|\^([0-9+\-=ni])', _sup_repl, out)
    out = re.sub(r'_\{([^{}]+)\}|_([0-9+\-=ijknm])', _sub_repl, out)
    # Strip leftover braces from simple groupings
    out = out.replace('{', '').replace('}', '')
    return out


# =============================================================================
# Markdown Table & Spreadsheet Conversion Helpers
# =============================================================================

def _split_md_table_row(row_str: str) -> List[str]:
    """Split a Markdown table row into cells, respecting escaped pipes (\\|)."""
    s = row_str.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|') and not s.endswith(r'\|'):
        s = s[:-1]
    cells = [c.strip() for c in re.split(r'(?<!\\)\|', s)]
    return cells


def _is_md_table_sep_row(cells: List[str]) -> bool:
    """Return True iff cells form a valid non-empty GFM table separator row."""
    trimmed = list(cells)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    return bool(trimmed) and all(bool(re.match(r'^:?-+:?$', c.strip())) for c in trimmed)


def format_markdown_table_lines(lines: List[str]) -> Tuple[List[str], List[str]]:
    """Format, pad, and align Markdown pipe table lines. Returns (formatted_lines, col_alignments)."""
    parsed_rows = []
    sep_indices = set()
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        cells = _split_md_table_row(s)
        if not sep_indices and len(parsed_rows) == 1 and _is_md_table_sep_row(cells):
            sep_indices.add(len(parsed_rows))
        parsed_rows.append(cells)

    if not parsed_rows:
        return lines, []

    num_cols = max(len(r) for r in parsed_rows)
    for r in parsed_rows:
        while len(r) < num_cols:
            r.append('')

    col_alignments = ['left'] * num_cols
    for sep_idx in sep_indices:
        for c_idx, cell in enumerate(parsed_rows[sep_idx]):
            c_str = cell.strip()
            if c_str.startswith(':') and c_str.endswith(':'):
                col_alignments[c_idx] = 'center'
            elif c_str.endswith(':'):
                col_alignments[c_idx] = 'right'
            else:
                col_alignments[c_idx] = 'left'

    # If no separator row was in the input, synthesize one after row 0
    if not sep_indices:
        sep_row = []
        for al in col_alignments:
            if al == 'center':
                sep_row.append(':---:')
            elif al == 'right':
                sep_row.append('---:')
            else:
                sep_row.append(':---')
        parsed_rows.insert(1, sep_row)
        sep_indices.add(1)

    # Calculate column widths across all non-separator rows
    col_widths = [3] * num_cols
    for r_idx, row in enumerate(parsed_rows):
        if r_idx in sep_indices:
            continue
        for c_idx in range(num_cols):
            col_widths[c_idx] = max(col_widths[c_idx], len(row[c_idx]))

    formatted_lines = []
    for r_idx, row in enumerate(parsed_rows):
        cells_out = []
        if r_idx in sep_indices:
            for c_idx in range(num_cols):
                w = max(3, col_widths[c_idx])
                al = col_alignments[c_idx]
                if al == 'center':
                    cells_out.append(':' + '-' * max(1, w - 2) + ':')
                elif al == 'right':
                    cells_out.append('-' * max(1, w - 1) + ':')
                else:
                    cells_out.append(':' + '-' * max(1, w - 1) if row[c_idx].startswith(':') else '-' * w)
        else:
            for c_idx in range(num_cols):
                w = col_widths[c_idx]
                val = row[c_idx]
                al = col_alignments[c_idx]
                if al == 'center':
                    cells_out.append(val.center(w))
                elif al == 'right':
                    cells_out.append(val.rjust(w))
                else:
                    cells_out.append(val.ljust(w))
        formatted_lines.append("| " + " | ".join(cells_out) + " |")

    return formatted_lines, col_alignments


def _sanitize_markdown_tables_fallback(text: str) -> str:
    """Fence-aware fallback to normalize contiguous GFM pipe-table blocks."""
    if not text:
        return text or ""
    lines = text.splitlines()
    had_trailing_nl = text.endswith('\n')
    out_lines: List[str] = []
    fence_state: Optional[Tuple[str, int]] = None
    tbl_buf: List[str] = []

    def _flush_tbl():
        if not tbl_buf:
            return
        if len(tbl_buf) >= 2 and _is_md_table_sep_row(_split_md_table_row(tbl_buf[1])):
            formatted, _ = format_markdown_table_lines(tbl_buf)
            out_lines.extend(formatted)
        else:
            out_lines.extend(tbl_buf)
        tbl_buf.clear()

    for line in lines:
        if fence_state is None:
            mf = _FENCE_OPEN_RE.match(line)
            if mf:
                _flush_tbl()
                fence_state = (mf.group(1)[0], len(mf.group(1)))
                out_lines.append(line)
                continue
        else:
            if _match_fence_close(line, fence_state[0], fence_state[1]):
                fence_state = None
            out_lines.append(line)
            continue

        s = line.strip()
        if s.startswith('|') and s.endswith('|') and len(s) >= 2:
            tbl_buf.append(line)
        else:
            _flush_tbl()
            out_lines.append(line)

    _flush_tbl()
    result = '\n'.join(out_lines)
    if had_trailing_nl and result and not result.endswith('\n'):
        result += '\n'
    return result


def parse_spreadsheet_tsv_to_markdown(tsv_text: str) -> Optional[str]:
    """Convert spreadsheet clipboard text (Excel, Google Sheets, Calc TSV) into a formatted Markdown table."""
    if not tsv_text or '\t' not in tsv_text:
        return None
    raw_lines = [ln for ln in tsv_text.splitlines() if ln.strip()]
    if not raw_lines:
        return None
    tab_count = sum(1 for ln in raw_lines if '\t' in ln)
    if tab_count < 2 and not (len(raw_lines) == 1 and raw_lines[0].count('\t') >= 2):
        return None

    import csv
    import io
    try:
        use_csv_reader = (tsv_text.count('"') % 2 == 0) and ('"' in tsv_text)
        rows = []
        if use_csv_reader:
            try:
                reader = csv.reader(io.StringIO(tsv_text.strip()), delimiter='\t', quotechar='"')
                for raw_row in reader:
                    cleaned_row = [re.sub(r'[\r\n]+', ' ', c).replace('|', '\\|').strip() for c in raw_row]
                    if any(cleaned_row):
                        rows.append(cleaned_row)
            except Exception:
                rows = []

        if not rows:
            for ln in raw_lines:
                cleaned_row = [c.replace('|', '\\|').strip() for c in ln.split('\t')]
                if any(cleaned_row):
                    rows.append(cleaned_row)

        if not rows:
            return None

        max_cols = max(len(r) for r in rows)
        while max_cols > 0 and all(len(r) <= max_cols - 1 or not r[max_cols - 1] for r in rows):
            max_cols -= 1
        if max_cols < 1:
            return None

        for r in rows:
            while len(r) < max_cols:
                r.append('')
            if len(r) > max_cols:
                del r[max_cols:]

        col_align = []
        num_pattern = re.compile(r'^[\$\€\£\¥]?\s*[-+]?\d[\d,]*(\.\d+)?\s*%?$')
        for c in range(max_cols):
            vals = [rows[r][c] for r in range(1 if len(rows) > 1 else 0, len(rows)) if rows[r][c]]
            if vals and all(num_pattern.match(v) for v in vals):
                col_align.append('---:')
            else:
                col_align.append(':---')

        header = rows[0]
        data = rows[1:] if len(rows) > 1 else []
        table_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(col_align) + " |"
        ]
        for d in data:
            table_lines.append("| " + " | ".join(d) + " |")

        formatted, _ = format_markdown_table_lines(table_lines)
        return "\n" + "\n".join(formatted) + "\n"
    except Exception:
        return None


def parse_html_table_to_markdown(html_text: str) -> Optional[str]:
    """Convert HTML <table> markup from clipboard into a clean Markdown table."""
    if not html_text or '<table' not in html_text.lower() or '</table>' not in html_text.lower():
        return None
    try:
        row_matches = re.findall(r'<tr[^>]*>(.*?)</tr>', html_text, re.IGNORECASE | re.DOTALL)
        if not row_matches:
            return None
        rows = []
        for r_html in row_matches:
            cells = re.findall(r'<(?:td|th)[^>]*>(.*?)</(?:td|th)>', r_html, re.IGNORECASE | re.DOTALL)
            cleaned_cells = []
            for c in cells:
                c = re.sub(r'<(?:b|strong)[^>]*>(.*?)</(?:b|strong)>', r'**\1**', c, flags=re.IGNORECASE | re.DOTALL)
                c = re.sub(r'<(?:i|em)[^>]*>(.*?)</(?:i|em)>', r'*\1*', c, flags=re.IGNORECASE | re.DOTALL)
                c = re.sub(r'<(?:code)[^>]*>(.*?)</(?:code)>', r'`\1`', c, flags=re.IGNORECASE | re.DOTALL)
                c = re.sub(r'<[^>]+>', '', c)
                c = re.sub(r'[\r\n]+', ' ', c).replace('|', '\\|').strip()
                cleaned_cells.append(c)
            if any(cleaned_cells):
                rows.append(cleaned_cells)
        if not rows:
            return None
        num_cols = max(len(r) for r in rows)
        if num_cols < 1:
            return None
        for r in rows:
            while len(r) < num_cols:
                r.append('')

        num_pattern = re.compile(r'^[\$\€\£\¥]?\s*[-+]?\d[\d,]*(\.\d+)?\s*%?$')
        col_align = []
        for c in range(num_cols):
            vals = [rows[r][c] for r in range(1 if len(rows) > 1 else 0, len(rows)) if rows[r][c]]
            if vals and all(num_pattern.match(v) for v in vals):
                col_align.append('---:')
            else:
                col_align.append(':---')

        header = rows[0]
        data = rows[1:] if len(rows) > 1 else []
        table_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(col_align) + " |"
        ]
        for d in data:
            table_lines.append("| " + " | ".join(d) + " |")
        formatted, _ = format_markdown_table_lines(table_lines)
        return "\n" + "\n".join(formatted) + "\n"
    except Exception:
        return None


def format_existing_pipe_table_on_paste(text: str) -> Optional[str]:
    """If clipboard text is already a Markdown pipe table, align and pad it cleanly."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and all(ln.startswith('|') and ln.endswith('|') for ln in lines):
        if any(re.match(r'^\|(\s*:?-+:?\s*\|)+$', ln) for ln in lines):
            formatted, _ = format_markdown_table_lines(lines)
            return "\n" + "\n".join(formatted) + "\n"
    return None


def _bind_scroll_passthrough(widget: tk.Misc, scroll_target: Optional[tk.Misc]):
    """Forward MouseWheel, Linux Button-4/5, and Ctrl+MouseWheel from embedded child widgets to scroll_target."""
    if scroll_target is None or not hasattr(scroll_target, 'yview_scroll'):
        return

    def _on_wheel(event):
        if scroll_target.winfo_exists():
            d = getattr(event, 'delta', 0)
            if d:
                units = int(-d / 40)
                if units == 0:
                    units = -1 if d > 0 else 1
            elif getattr(event, 'num', None) == 4:
                units = -3
            elif getattr(event, 'num', None) == 5:
                units = 3
            else:
                units = 0
            if units:
                scroll_target.yview_scroll(units, 'units')
        return 'break'

    def _on_ctrl_wheel(event):
        try:
            top = widget.winfo_toplevel()
            if hasattr(top, '_on_ctrl_mousewheel'):
                return top._on_ctrl_mousewheel(event)
        except Exception:
            pass
        return 'break'

    stack = [widget]
    while stack:
        w = stack.pop()
        try:
            w.bind('<MouseWheel>', _on_wheel, add='+')
            w.bind('<Button-4>', _on_wheel, add='+')
            w.bind('<Button-5>', _on_wheel, add='+')
            w.bind('<Control-MouseWheel>', _on_ctrl_wheel, add='+')
            stack.extend(w.winfo_children())
        except Exception:
            pass


TABLE_STYLE_PRESETS = {
    'Default (Auto Theme)': {
        'table_header_bg': '',
        'table_header_fg': '',
        'table_row_bg': '',
        'table_row_alt_bg': '',
        'table_cell_fg': '',
        'table_border_color': '',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
    'Royal Purple': {
        'table_header_bg': '#5b21b6',
        'table_header_fg': '#ffffff',
        'table_row_bg': '#ffffff',
        'table_row_alt_bg': '#f5f3ff',
        'table_cell_fg': '#1e1b4b',
        'table_border_color': '#c4b5fd',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
    'Classic Blue (Word)': {
        'table_header_bg': '#2563eb',
        'table_header_fg': '#ffffff',
        'table_row_bg': '#ffffff',
        'table_row_alt_bg': '#eff6ff',
        'table_cell_fg': '#0f172a',
        'table_border_color': '#93c5fd',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
    'Academic (Booktabs)': {
        'table_header_bg': '#f8fafc',
        'table_header_fg': '#0f172a',
        'table_row_bg': '#ffffff',
        'table_row_alt_bg': '#ffffff',
        'table_cell_fg': '#1e293b',
        'table_border_color': '#334155',
        'table_striped': False,
        'table_border_style': 'horizontal',
        'table_cell_pad_y': 4,
        'table_header_bold': True,
    },
    'Emerald Slate': {
        'table_header_bg': '#047857',
        'table_header_fg': '#ffffff',
        'table_row_bg': '#ffffff',
        'table_row_alt_bg': '#ecfdf5',
        'table_cell_fg': '#064e3b',
        'table_border_color': '#6ee7b7',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
    'Warm Amber': {
        'table_header_bg': '#b45309',
        'table_header_fg': '#ffffff',
        'table_row_bg': '#fffbeb',
        'table_row_alt_bg': '#fef3c7',
        'table_cell_fg': '#451a03',
        'table_border_color': '#fcd34d',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
    'Minimal Light': {
        'table_header_bg': '#f1f5f9',
        'table_header_fg': '#0f172a',
        'table_row_bg': '#ffffff',
        'table_row_alt_bg': '#f8fafc',
        'table_cell_fg': '#334155',
        'table_border_color': '#e2e8f0',
        'table_striped': False,
        'table_border_style': 'minimal',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
    'Midnight Dark': {
        'table_header_bg': '#1e1b4b',
        'table_header_fg': '#e0e7ff',
        'table_row_bg': '#0f172a',
        'table_row_alt_bg': '#1e293b',
        'table_cell_fg': '#e2e8f0',
        'table_border_color': '#334155',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    },
}


def _resolve_table_style(theme: Optional[dict], is_dark: bool) -> dict:
    """Resolve effective table styling from theme overrides and active light/dark mode."""
    t = theme or {}
    defaults = {
        'border': '#475569' if is_dark else '#cbd5e1',
        'header_bg': '#334155' if is_dark else '#f1f5f9',
        'header_fg': '#f8fafc' if is_dark else '#0f172a',
        'row_bg': '#1e293b' if is_dark else '#ffffff',
        'row_alt_bg': '#0f172a' if is_dark else '#f8fafc',
        'cell_fg': '#e2e8f0' if is_dark else '#1e293b',
    }
    key_map = {
        'border': 'table_border_color',
        'header_bg': 'table_header_bg',
        'header_fg': 'table_header_fg',
        'row_bg': 'table_row_bg',
        'row_alt_bg': 'table_row_alt_bg',
        'cell_fg': 'table_cell_fg',
    }
    resolved = {}
    for out_key, theme_key in key_map.items():
        norm = _normalize_hex_color(t.get(theme_key))
        resolved[out_key] = norm if norm else defaults[out_key]

    border_style = t.get('table_border_style', 'grid')
    if border_style not in ('grid', 'horizontal', 'minimal'):
        border_style = 'grid'

    try:
        cell_pad_y = max(1, min(10, int(t.get('table_cell_pad_y', 3) or 3)))
    except (ValueError, TypeError):
        cell_pad_y = 3

    resolved['striped'] = bool(t.get('table_striped', True))
    resolved['border_style'] = border_style
    resolved['cell_pad_y'] = cell_pad_y
    resolved['header_bold'] = bool(t.get('table_header_bold', True))
    return resolved


_UNICODE_CB_RE = re.compile(r'[\u2610\u2611\u2612]')  # ☐, ☑, ☒
_ASCII_CB_RE = re.compile(r'\[([ xX])\]')  # [ ], [x], [X]
_ANY_CB_RE = re.compile(r'([\u2610\u2611\u2612]|\[[ xX]\])')


def detect_checkbox_representation(text: str) -> Optional[str]:
    """Return 'unicode' or 'ascii' for the first checkbox token in text, or None."""
    s = text or ''
    if _UNICODE_CB_RE.search(s):
        return 'unicode'
    if _ASCII_CB_RE.search(s):
        return 'ascii'
    return None


def detect_table_checkbox_representation(headers: List[str], data_rows: List[List[str]]) -> str:
    """Detect dominant checkbox representation ('ascii' or 'unicode') across a table."""
    unicode_count = 0
    ascii_count = 0
    for cell in (headers or []):
        s = cell or ''
        unicode_count += len(_UNICODE_CB_RE.findall(s))
        ascii_count += len(_ASCII_CB_RE.findall(s))
    for row in (data_rows or []):
        for cell in (row or []):
            s = cell or ''
            unicode_count += len(_UNICODE_CB_RE.findall(s))
            ascii_count += len(_ASCII_CB_RE.findall(s))
    if ascii_count > unicode_count and ascii_count > 0:
        return 'ascii'
    return 'unicode'


def is_checkbox_checked(token: str) -> bool:
    """Return True if token represents a checked checkbox state."""
    return token in ('\u2611', '\u2612', '[x]', '[X]')


def toggle_checkbox_token(token: str, preferred_checked: Optional[str] = None) -> str:
    """Toggle a single Unicode or ASCII checkbox token while preserving representation."""
    if token == '\u2610':
        return preferred_checked if preferred_checked in ('\u2611', '\u2612') else '\u2611'
    if token in ('\u2611', '\u2612'):
        return '\u2610'
    if token == '[ ]':
        return preferred_checked if preferred_checked in ('[x]', '[X]') else '[x]'
    if token in ('[x]', '[X]'):
        return '[ ]'
    return token


def parse_cell_checkbox_layout(text: str) -> dict:
    """Classify a table cell's checkbox layout as 'none', 'standalone', 'leading', or 'inline'."""
    s = (text or '').strip()
    matches = list(_ANY_CB_RE.finditer(s))
    if not matches:
        return {'kind': 'none', 'style': None}
    if len(matches) == 1 and matches[0].start() == 0 and matches[0].end() == len(s):
        tok = matches[0].group(0)
        return {
            'kind': 'standalone',
            'token': tok,
            'style': detect_checkbox_representation(tok),
            'checked': is_checkbox_checked(tok),
        }
    if len(matches) == 1 and matches[0].start() == 0 and s[matches[0].end():].lstrip():
        tok = matches[0].group(0)
        return {
            'kind': 'leading',
            'token': tok,
            'style': detect_checkbox_representation(tok),
            'checked': is_checkbox_checked(tok),
            'label': s[matches[0].end():].lstrip(),
        }
    return {
        'kind': 'inline',
        'matches': [(m.start(), m.end(), m.group(0)) for m in matches],
        'style': detect_checkbox_representation(matches[0].group(0)),
    }


def toggle_checkbox_in_text(
    text: str,
    cursor_idx: Optional[int] = None,
    match_index: Optional[int] = None,
    default_style: str = 'unicode',
    preferred_checked: Optional[str] = None,
) -> str:
    """Toggle a targeted checkbox in text, or insert an unchecked one if none exist."""
    src = text or ''
    matches = list(_ANY_CB_RE.finditer(src))
    if matches:
        if match_index is not None and 0 <= match_index < len(matches):
            target = matches[match_index]
        elif cursor_idx is not None:
            target = min(matches, key=lambda m: max(0, m.start() - cursor_idx, cursor_idx - m.end()))
        else:
            target = matches[0]
        new_tok = toggle_checkbox_token(target.group(0), preferred_checked=preferred_checked)
        return src[:target.start()] + new_tok + src[target.end():]
    tok = '\u2610' if default_style != 'ascii' else '[ ]'
    return tok if not src.strip() else f"{tok} {src.lstrip()}"


class VisualTableWidget(tk.Frame):
    """
    Interactive, styled MS Word-like grid widget embedded into the document canvas.
    Supports in-place cell editing, Tab/Shift-Tab cell navigation, auto-row appending on last Tab,
    context menu for inserting/deleting rows & columns, column alignment, and copying as TSV.
    """
    def __init__(self, parent, on_change_callback, table_lines: List[str], is_dark: bool = False,
                 visual_font: str = None, visual_font_size: int = 11, content_width: int = 600,
                 theme: Optional[dict] = None, **kwargs):
        super().__init__(parent, bd=1, relief=tk.SOLID, **kwargs)
        self.on_change_callback = on_change_callback
        self.raw_table_lines = list(table_lines)
        self.is_dark = is_dark
        self.visual_font = visual_font or VISUAL_FONT or SANS_FONT
        self.visual_font_size = visual_font_size
        self.content_width = content_width
        self.theme = theme

        # Styling
        ts = _resolve_table_style(theme, is_dark)
        self.tbl_border = ts['border']
        self.header_bg = ts['header_bg']
        self.header_fg = ts['header_fg']
        self.row_bg = ts['row_bg']
        self.row_alt_bg = ts['row_alt_bg']
        self.cell_fg = ts['cell_fg']
        self.table_striped = ts['striped']
        self.table_border_style = ts['border_style']
        self.table_cell_pad_y = ts['cell_pad_y']
        self.table_header_bold = ts['header_bold']
        self.config(bg=self.tbl_border)

        self._cell_checked_prefs: Dict[Tuple[int, int], str] = {}
        self._force_text_edit_cells: set = set()
        self._cell_var_map: Dict[Tuple[int, int], tk.StringVar] = {}
        self._cell_checkbox_btns: Dict[Tuple[int, int], tk.Button] = {}
        self._table_cb_style: str = 'unicode'

        self._build_table_ui()

    def _build_table_ui(self):
        for w in self.winfo_children():
            w.destroy()

        parsed_rows = []
        sep_indices = set()
        for i, row in enumerate(self.raw_table_lines):
            cells = _split_md_table_row(row)
            if not sep_indices and len(parsed_rows) == 1 and _is_md_table_sep_row(cells):
                sep_indices.add(len(parsed_rows))
            parsed_rows.append(cells)

        if not parsed_rows:
            return

        num_cols = max(len(row) for row in parsed_rows)
        for r in parsed_rows:
            while len(r) < num_cols:
                r.append('')

        self.col_alignments = ['left'] * num_cols
        for sep_idx in sep_indices:
            for c_idx, cell in enumerate(parsed_rows[sep_idx]):
                c_str = cell.strip()
                if c_str.startswith(':') and c_str.endswith(':'):
                    self.col_alignments[c_idx] = 'center'
                elif c_str.endswith(':'):
                    self.col_alignments[c_idx] = 'right'
                else:
                    self.col_alignments[c_idx] = 'left'

        non_sep_rows = [r for idx, r in enumerate(parsed_rows) if idx not in sep_indices]
        if not non_sep_rows:
            return

        self.headers = non_sep_rows[0]
        self.data_rows = non_sep_rows[1:] if len(non_sep_rows) > 1 else []
        self._table_cb_style = detect_table_checkbox_representation(self.headers, self.data_rows)

        # Action strip atop the table
        self.top_strip = tk.Frame(self, bg=self.header_bg)
        self.top_strip.pack(side=tk.TOP, fill=tk.X)

        strip_lbl = tk.Label(
            self.top_strip, text=f" ⊞ Table ({len(self.headers)} cols × {len(self.data_rows)} rows)",
            font=(self.visual_font, max(8, int(self.visual_font_size * 0.8)), "bold"),
            bg=self.header_bg, fg=self.header_fg
        )
        strip_lbl.pack(side=tk.LEFT, padx=4, pady=2)

        def _make_strip_btn(txt, cmd, tip):
            b = tk.Button(
                self.top_strip, text=txt, command=cmd,
                font=(self.visual_font, max(8, int(self.visual_font_size * 0.8))),
                bg=self.header_bg, fg=self.header_fg, activebackground=self.row_alt_bg,
                relief=tk.FLAT, bd=0, padx=4, pady=1, cursor="hand2"
            )
            b.pack(side=tk.RIGHT, padx=2, pady=1)
            ToolTip(b, tip, delay=300)
            return b

        _make_strip_btn("📋 TSV", self.copy_table_tsv, "Copy table data as TSV (tab-separated values) to clipboard for Excel or Sheets.")
        _make_strip_btn("⇄ Align", self.cycle_all_alignment, "Cycle table column alignment between left, center, and right.")
        _make_strip_btn("+ Col", lambda: self.insert_column(len(self.headers)), "Insert a new blank column to the right side of the table.")
        _make_strip_btn("+ Row", lambda: self.insert_row(len(self.data_rows)), "Append a new blank row at the end of the table.")

        self.table_body = tk.Frame(self, bg=self.tbl_border)
        self.table_body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        cell_font = (self.visual_font, max(8, int(self.visual_font_size * 0.95)))
        head_font = (
            (self.visual_font, max(8, int(self.visual_font_size * 0.95)), "bold")
            if self.table_header_bold
            else (self.visual_font, max(8, int(self.visual_font_size * 0.95)))
        )

        col_weights = []
        for c in range(num_cols):
            h_len = len(self.headers[c].strip()) if c < len(self.headers) else 0
            data_lens = [len(r[c].strip()) for r in self.data_rows if c < len(r) and r[c].strip()]
            if not data_lens and h_len == 0:
                col_weights.append(14)
            elif not data_lens:
                col_weights.append(max(12, min(28, h_len)))
            else:
                col_weights.append(max(4, min(28, max([h_len] + data_lens))))

        for col_idx, weight in enumerate(col_weights):
            self.table_body.grid_columnconfigure(col_idx, weight=weight)

        justify_map = {'left': tk.LEFT, 'center': tk.CENTER, 'right': tk.RIGHT}
        cb_checked_fg = "#34d399" if self.is_dark else "#047857"

        def _clean_for_display(val: str) -> str:
            v = val.strip().replace(r'\|', '|')
            v = re.sub(r'^\*\*(.*?)\*\*$', r'\1', v)
            v = re.sub(r'^\*(.*?)\*$', r'\1', v)
            v = re.sub(r'^`(.*?)`$', r'\1', v)
            return v

        self.cell_entries = []
        self._cell_vars = []
        self._cell_orig_display = {}
        self._cell_var_map = {}
        self._cell_checkbox_btns = {}

        if self.table_border_style == 'horizontal':
            hdr_padx, hdr_pady = 0, (1, 2)
            dat_padx, dat_pady = 0, (0, 1)
        elif self.table_border_style == 'minimal':
            hdr_padx, hdr_pady = 0, (0, 1)
            dat_padx, dat_pady = 0, 0
        else:
            hdr_padx, hdr_pady = 1, 1
            dat_padx, dat_pady = 1, 1

        def _cb_font(base_font, checked: bool):
            if checked:
                if len(base_font) >= 3 and "bold" in str(base_font[2]):
                    return base_font
                return (base_font[0], base_font[1], "bold")
            return base_font

        def _build_cell_widget(r, c, raw_cell, bg_color, base_fg, base_font, padx, pady):
            disp_val = _clean_for_display(raw_cell)
            self._cell_orig_display[(r, c)] = disp_val
            cb_info = None if (r, c) in self._force_text_edit_cells else parse_cell_checkbox_layout(disp_val)

            if cb_info and cb_info['kind'] == 'standalone':
                is_chk = cb_info['checked']
                if is_chk:
                    self._cell_checked_prefs[(r, c)] = cb_info['token']
                cell_var = tk.StringVar(value=cb_info['token'])
                self._cell_vars.append((r, c, cell_var))
                self._cell_var_map[(r, c)] = cell_var
                chk_fg = cb_checked_fg if is_chk else base_fg
                btn = tk.Button(
                    self.table_body, text=cb_info['token'],
                    font=_cb_font(base_font, is_chk), fg=chk_fg, activeforeground=chk_fg,
                    bg=bg_color, activebackground=bg_color,
                    takefocus=1, relief=tk.FLAT, bd=0,
                    highlightthickness=1, highlightbackground=bg_color,
                    highlightcolor=self.tbl_border, cursor="hand2"
                )

                def _toggle_standalone():
                    new_tok = toggle_checkbox_token(
                        cell_var.get(),
                        preferred_checked=self._cell_checked_prefs.get((r, c))
                    )
                    now_chk = is_checkbox_checked(new_tok)
                    if now_chk:
                        self._cell_checked_prefs[(r, c)] = new_tok
                    cell_var.set(new_tok)
                    fg_now = cb_checked_fg if now_chk else base_fg
                    btn.config(
                        text=new_tok, fg=fg_now, activeforeground=fg_now,
                        font=_cb_font(base_font, now_chk)
                    )
                    self._on_cell_commit(r, c, new_tok)

                btn.config(command=_toggle_standalone)
                btn.bind("<space>", lambda e: (_toggle_standalone(), "break")[1])
                btn.bind("<Button-3>", lambda e, rr=r, cc=c: self._show_context_menu(e, rr, cc))
                btn.grid(row=r, column=c, sticky="nsew", padx=padx, pady=pady, ipady=self.table_cell_pad_y)
                self._cell_checkbox_btns[(r, c)] = btn
                return btn

            if cb_info and cb_info['kind'] == 'leading':
                is_chk = cb_info['checked']
                if is_chk:
                    self._cell_checked_prefs[(r, c)] = cb_info['token']
                full_var = tk.StringVar(value=disp_val)
                self._cell_vars.append((r, c, full_var))
                self._cell_var_map[(r, c)] = full_var
                cb_state = {'token': cb_info['token']}
                label_var = tk.StringVar(value=cb_info['label'])

                cell_frame = tk.Frame(self.table_body, bg=bg_color)
                cell_frame.grid(row=r, column=c, sticky="nsew", padx=padx, pady=pady)

                chk_fg = cb_checked_fg if is_chk else base_fg
                cb_btn = tk.Button(
                    cell_frame, text=cb_state['token'],
                    font=_cb_font(base_font, is_chk), fg=chk_fg, activeforeground=chk_fg,
                    bg=bg_color, activebackground=bg_color,
                    takefocus=0, relief=tk.FLAT, bd=0, padx=3, pady=0, cursor="hand2"
                )
                cb_btn.pack(side=tk.LEFT, fill=tk.Y)

                entry = tk.Entry(
                    cell_frame, textvariable=label_var, font=base_font,
                    bg=bg_color, fg=base_fg, insertbackground=base_fg,
                    relief=tk.FLAT, bd=0,
                    justify=justify_map.get(self.col_alignments[c], tk.LEFT),
                    width=max(4, col_weights[c])
                )
                entry.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, ipady=self.table_cell_pad_y)

                def _sync_full_var(*_args):
                    lbl = label_var.get().strip()
                    full_var.set(f"{cb_state['token']} {lbl}" if lbl else cb_state['token'])

                label_var.trace_add('write', _sync_full_var)

                def _toggle_leading():
                    new_tok = toggle_checkbox_token(
                        cb_state['token'],
                        preferred_checked=self._cell_checked_prefs.get((r, c))
                    )
                    cb_state['token'] = new_tok
                    now_chk = is_checkbox_checked(new_tok)
                    if now_chk:
                        self._cell_checked_prefs[(r, c)] = new_tok
                    fg_now = cb_checked_fg if now_chk else base_fg
                    cb_btn.config(
                        text=new_tok, fg=fg_now, activeforeground=fg_now,
                        font=_cb_font(base_font, now_chk)
                    )
                    _sync_full_var()
                    self._on_cell_commit(r, c, full_var.get())

                cb_btn.config(command=_toggle_leading)
                entry.bind("<FocusOut>", lambda e, rr=r, cc=c, v=full_var: self._on_cell_commit(rr, cc, v.get()))
                entry.bind("<Control-space>", lambda e, b=cb_btn: (b.invoke(), "break")[1])
                for w_ctx in (cell_frame, cb_btn, entry):
                    w_ctx.bind("<Button-3>", lambda e, rr=r, cc=c: self._show_context_menu(e, rr, cc))
                self._cell_checkbox_btns[(r, c)] = cb_btn
                return entry

            cell_var = tk.StringVar(value=disp_val)
            self._cell_vars.append((r, c, cell_var))
            self._cell_var_map[(r, c)] = cell_var
            entry = tk.Entry(
                self.table_body, textvariable=cell_var, font=base_font,
                bg=bg_color, fg=base_fg, insertbackground=base_fg,
                relief=tk.FLAT, bd=0,
                justify=justify_map.get(self.col_alignments[c], tk.LEFT),
                width=max(4, min(28, col_weights[c]))
            )
            entry.grid(row=r, column=c, sticky="nsew", padx=padx, pady=pady, ipady=self.table_cell_pad_y)
            entry.bind("<FocusOut>", lambda e, rr=r, cc=c, v=cell_var: self._on_cell_commit(rr, cc, v.get()))
            entry.bind("<Control-space>", lambda e, rr=r, cc=c: (self.toggle_cell_checkbox(rr, cc), "break")[1])
            entry.bind("<Button-3>", lambda e, rr=r, cc=c: self._show_context_menu(e, rr, cc))
            return entry

        # Header row
        header_row_entries = []
        for col_idx, h in enumerate(self.headers):
            header_row_entries.append(
                _build_cell_widget(0, col_idx, h, self.header_bg, self.header_fg, head_font, hdr_padx, hdr_pady)
            )
        self.cell_entries.append(header_row_entries)

        # Data rows
        for row_idx, row in enumerate(self.data_rows):
            while len(row) < num_cols:
                row.append('')
            c_bg = self.row_alt_bg if (self.table_striped and row_idx % 2 == 1) else self.row_bg
            row_entries = []
            for col_idx, cell in enumerate(row):
                row_entries.append(
                    _build_cell_widget(row_idx + 1, col_idx, cell, c_bg, self.cell_fg, cell_font, dat_padx, dat_pady)
                )
            self.cell_entries.append(row_entries)

        total_r = len(self.cell_entries)
        for r in range(total_r):
            for c in range(num_cols):
                def _make_nav(curr_r, curr_c, curr_var):
                    def _commit_curr():
                        self._on_cell_commit(curr_r, curr_c, curr_var.get())

                    def _focus_cell(tr, tc, select_all=False):
                        _commit_curr()
                        if 0 <= tr < len(self.cell_entries) and 0 <= tc < len(self.cell_entries[tr]):
                            e = self.cell_entries[tr][tc]
                            e.focus_set()
                            if isinstance(e, tk.Entry):
                                e.icursor(tk.END)
                                if select_all:
                                    e.selection_range(0, tk.END)

                    def _nav_tab(e):
                        if curr_c + 1 < num_cols:
                            _focus_cell(curr_r, curr_c + 1, select_all=True)
                        elif curr_r + 1 < total_r:
                            _focus_cell(curr_r + 1, 0, select_all=True)
                        else:
                            _commit_curr()
                            self.insert_row(len(self.data_rows), focus_col=0)
                        return "break"

                    def _nav_shift_tab(e):
                        if curr_c > 0:
                            _focus_cell(curr_r, curr_c - 1, select_all=True)
                        elif curr_r > 0:
                            _focus_cell(curr_r - 1, num_cols - 1, select_all=True)
                        return "break"

                    def _nav_return(e):
                        if curr_r + 1 < total_r:
                            _focus_cell(curr_r + 1, curr_c)
                        else:
                            _commit_curr()
                        return "break"

                    def _nav_shift_return(e):
                        if curr_r > 0:
                            _focus_cell(curr_r - 1, curr_c)
                        else:
                            _commit_curr()
                        return "break"

                    def _nav_ctrl_left(e):
                        if curr_c > 0:
                            _focus_cell(curr_r, curr_c - 1)
                        return "break"

                    def _nav_ctrl_right(e):
                        if curr_c + 1 < num_cols:
                            _focus_cell(curr_r, curr_c + 1)
                        return "break"

                    def _nav_ctrl_up(e):
                        if curr_r > 0:
                            _focus_cell(curr_r - 1, curr_c)
                        return "break"

                    def _nav_ctrl_down(e):
                        if curr_r + 1 < total_r:
                            _focus_cell(curr_r + 1, curr_c)
                        return "break"

                    ent = self.cell_entries[curr_r][curr_c]
                    ent.bind("<Tab>", _nav_tab)
                    ent.bind("<Shift-Tab>", _nav_shift_tab)
                    try:
                        ent.bind("<ISO_Left_Tab>", _nav_shift_tab)
                    except tk.TclError:
                        pass
                    ent.bind("<Return>", _nav_return)
                    ent.bind("<Shift-Return>", _nav_shift_return)
                    try:
                        ent.bind("<KP_Enter>", _nav_return)
                        ent.bind("<Shift-KP_Enter>", _nav_shift_return)
                    except tk.TclError:
                        pass
                    ent.bind("<Control-Left>", _nav_ctrl_left)
                    ent.bind("<Control-Right>", _nav_ctrl_right)
                    ent.bind("<Control-Up>", _nav_ctrl_up)
                    ent.bind("<Control-Down>", _nav_ctrl_down)

                _make_nav(r, c, self._cell_var_map[(r, c)])

        _bind_scroll_passthrough(self, self.master)

    def _sync(self):
        def _esc_pipe(s: str) -> str:
            return re.sub(r'(?<!\\)\|', r'\\|', s)

        lines = ["| " + " | ".join(_esc_pipe(h) for h in self.headers) + " |"]
        seps = []
        for al in self.col_alignments:
            if al == 'center': seps.append(':---:')
            elif al == 'right': seps.append('---:')
            else: seps.append(':---')
        lines.append("| " + " | ".join(seps) + " |")
        for row in self.data_rows:
            lines.append("| " + " | ".join(_esc_pipe(c) for c in row) + " |")

        formatted, _ = format_markdown_table_lines(lines)
        old_str = "\n".join(self.raw_table_lines)
        new_str = "\n".join(formatted)
        if old_str != new_str:
            self.raw_table_lines[:] = formatted
            if self.on_change_callback:
                self.on_change_callback(old_str, new_str)

    def _flush_all_cells(self):
        """Synchronize any in-progress cell entry edits into headers/data_rows and canonical markdown."""
        changed = False
        orig_map = getattr(self, '_cell_orig_display', {})
        for r, c, var in getattr(self, '_cell_vars', []):
            raw_val = var.get()
            if (r, c) in orig_map and raw_val == orig_map[(r, c)]:
                continue
            clean_val = raw_val.strip()
            if r == 0:
                if c < len(self.headers) and self.headers[c] != clean_val:
                    self.headers[c] = clean_val
                    orig_map[(r, c)] = raw_val
                    changed = True
            else:
                d_idx = r - 1
                if 0 <= d_idx < len(self.data_rows) and c < len(self.data_rows[d_idx]) and self.data_rows[d_idx][c] != clean_val:
                    self.data_rows[d_idx][c] = clean_val
                    orig_map[(r, c)] = raw_val
                    changed = True
        if changed:
            self._sync()

    def _on_cell_commit(self, r, c, val):
        orig_map = getattr(self, '_cell_orig_display', {})
        if (r, c) in orig_map and val == orig_map[(r, c)]:
            return
        clean_val = val.strip()
        if r == 0:
            if c < len(self.headers) and self.headers[c] != clean_val:
                self.headers[c] = clean_val
                orig_map[(r, c)] = val
                self._sync()
        else:
            d_idx = r - 1
            if 0 <= d_idx < len(self.data_rows) and c < len(self.data_rows[d_idx]) and self.data_rows[d_idx][c] != clean_val:
                self.data_rows[d_idx][c] = clean_val
                orig_map[(r, c)] = val
                self._sync()

    def insert_row(self, insert_idx, focus_col: int = 0):
        self._flush_all_cells()
        insert_idx = max(0, min(len(self.data_rows), insert_idx))
        new_row = ['' for _ in self.headers]
        self.data_rows.insert(insert_idx, new_row)
        self._sync()
        self._build_table_ui()
        target_r = min(len(self.cell_entries) - 1, insert_idx + 1)
        target_c = max(0, min(focus_col, max(0, len(self.headers) - 1)))
        if 0 <= target_r < len(self.cell_entries) and target_c < len(self.cell_entries[target_r]):
            self.cell_entries[target_r][target_c].focus_set()

    def delete_row(self, row_idx):
        self._flush_all_cells()
        if 0 <= row_idx < len(self.data_rows):
            del self.data_rows[row_idx]
            self._sync()
            self._build_table_ui()

    def insert_column(self, col_idx):
        self._flush_all_cells()
        self.headers.insert(col_idx, f"Header {len(self.headers) + 1}")
        self.col_alignments.insert(col_idx, 'left')
        for r in self.data_rows:
            r.insert(col_idx, '')
        self._sync()
        self._build_table_ui()

    def delete_column(self, col_idx):
        self._flush_all_cells()
        if len(self.headers) > 1 and 0 <= col_idx < len(self.headers):
            del self.headers[col_idx]
            del self.col_alignments[col_idx]
            for r in self.data_rows:
                if col_idx < len(r):
                    del r[col_idx]
            self._sync()
            self._build_table_ui()

    def cycle_all_alignment(self):
        """Cycle column alignments across left, center, and right."""
        self._flush_all_cells()
        curr = self.col_alignments[0] if self.col_alignments else 'left'
        nxt = 'center' if curr == 'left' else ('right' if curr == 'center' else 'left')
        self.col_alignments = [nxt] * len(self.headers)
        self._sync()
        self._build_table_ui()

    def set_column_alignment(self, col_idx, align):
        self._flush_all_cells()
        if 0 <= col_idx < len(self.col_alignments):
            self.col_alignments[col_idx] = align
            self._sync()
            self._build_table_ui()

    def copy_table_tsv(self):
        self._flush_all_cells()
        rows = [self.headers] + self.data_rows
        tsv = "\n".join(["\t".join(r) for r in rows])
        self.clipboard_clear()
        self.clipboard_append(tsv)

    def sanitize_table(self):
        """Flush edits, re-align/pad canonical Markdown table lines, and rebuild UI."""
        self._flush_all_cells()
        self._sync()
        self._build_table_ui()

    def edit_cell_as_text(self, r, c):
        """Force a cell into raw text Entry mode for direct editing."""
        self._force_text_edit_cells.add((r, c))
        self._flush_all_cells()
        self._build_table_ui()
        if 0 <= r < len(self.cell_entries) and 0 <= c < len(self.cell_entries[r]):
            w = self.cell_entries[r][c]
            w.focus_set()
            if isinstance(w, tk.Entry):
                w.icursor(tk.END)

    def toggle_cell_checkbox(self, r, c, match_index: Optional[int] = None):
        """Toggle a checkbox in cell (r, c), or insert one if none are present."""
        if match_index is None and (r, c) in self._cell_checkbox_btns:
            self._cell_checkbox_btns[(r, c)].invoke()
            return
        cell_var = self._cell_var_map.get((r, c))
        if cell_var is None:
            return
        w = self.cell_entries[r][c] if (0 <= r < len(self.cell_entries) and 0 <= c < len(self.cell_entries[r])) else None
        cursor_idx = None
        if isinstance(w, tk.Entry) and match_index is None:
            try:
                cursor_idx = w.index(tk.INSERT)
            except tk.TclError:
                cursor_idx = None
        old_val = cell_var.get()
        old_matches = list(_ANY_CB_RE.finditer(old_val))
        new_val = toggle_checkbox_in_text(
            old_val,
            cursor_idx=cursor_idx,
            match_index=match_index,
            default_style=self._table_cb_style,
            preferred_checked=self._cell_checked_prefs.get((r, c)),
        )
        if old_matches:
            if match_index is not None and 0 <= match_index < len(old_matches):
                t_idx = match_index
            elif cursor_idx is not None:
                t_idx = min(
                    range(len(old_matches)),
                    key=lambda i: max(0, old_matches[i].start() - cursor_idx, cursor_idx - old_matches[i].end()),
                )
            else:
                t_idx = 0
            new_matches = list(_ANY_CB_RE.finditer(new_val))
            if t_idx < len(new_matches):
                toggled_tok = new_matches[t_idx].group(0)
                if is_checkbox_checked(toggled_tok):
                    self._cell_checked_prefs[(r, c)] = toggled_tok
        cell_var.set(new_val)
        self._on_cell_commit(r, c, new_val)
        if (r, c) not in self._force_text_edit_cells and parse_cell_checkbox_layout(new_val)['kind'] in ('standalone', 'leading'):
            self._build_table_ui()
            if 0 <= r < len(self.cell_entries) and 0 <= c < len(self.cell_entries[r]):
                nw = self.cell_entries[r][c]
                nw.focus_set()
                if isinstance(nw, tk.Entry):
                    nw.icursor(tk.END)

    def _show_context_menu(self, event, r, c):
        menu = tk.Menu(self, tearoff=0)
        cur_var = self._cell_var_map.get((r, c))
        cur_val = cur_var.get() if cur_var is not None else ''
        cb_info = parse_cell_checkbox_layout(cur_val)
        cb_kind = cb_info.get('kind')
        if cb_kind == 'standalone':
            menu.add_command(label="Toggle Checkbox", command=lambda: self.toggle_cell_checkbox(r, c))
            menu.add_command(label="Edit Cell as Text", command=lambda: self.edit_cell_as_text(r, c))
            menu.add_separator()
        elif cb_kind == 'leading':
            menu.add_command(label="Toggle Checkbox (Ctrl+Space)", command=lambda: self.toggle_cell_checkbox(r, c))
            menu.add_separator()
        elif cb_kind == 'inline':
            matches = cb_info.get('matches', [])
            if len(matches) <= 1:
                menu.add_command(label="Toggle Checkbox (Ctrl+Space)", command=lambda: self.toggle_cell_checkbox(r, c))
            else:
                for i, (_, _, tok) in enumerate(matches):
                    menu.add_command(
                        label=f"Toggle Checkbox {i + 1} ({tok})",
                        command=lambda idx=i: self.toggle_cell_checkbox(r, c, match_index=idx)
                    )
            menu.add_separator()
        else:
            ins_tok = '\u2610' if self._table_cb_style == 'unicode' else '[ ]'
            menu.add_command(label=f"Insert Checkbox ({ins_tok})", command=lambda: self.toggle_cell_checkbox(r, c))
            menu.add_separator()

        menu.add_command(label="Insert Row Above", command=lambda: self.insert_row(max(0, r - 1)))
        menu.add_command(label="Insert Row Below", command=lambda: self.insert_row(r))
        menu.add_separator()
        menu.add_command(label="Insert Column Left", command=lambda: self.insert_column(c))
        menu.add_command(label="Insert Column Right", command=lambda: self.insert_column(c + 1))
        menu.add_separator()
        if r > 0:
            menu.add_command(label="Delete Row", command=lambda: self.delete_row(r - 1))
        if len(self.headers) > 1:
            menu.add_command(label="Delete Column", command=lambda: self.delete_column(c))
        menu.add_separator()
        menu.add_command(label="Align Column Left", command=lambda: self.set_column_alignment(c, 'left'))
        menu.add_command(label="Align Column Center", command=lambda: self.set_column_alignment(c, 'center'))
        menu.add_command(label="Align Column Right", command=lambda: self.set_column_alignment(c, 'right'))
        menu.add_separator()
        menu.add_command(label="Sanitize / Pad Table", command=self.sanitize_table)
        menu.add_command(label="Copy Table as TSV (Excel)", command=self.copy_table_tsv)
        menu.tk_popup(event.x_root, event.y_root)


class VisualFigureWidget(tk.Frame):
    """
    Interactive figure widget with image thumbnail, corner-drag resizing, alignment,
    academic caption, and context menu. Updates canonical markdown or HTML <img> syntax in-place.
    """
    HANDLE_PAD = 6

    def __init__(self, parent, on_change_callback, raw_match: str, img_info: dict, image_handler,
                 is_dark: bool = False, visual_font: str = None, visual_font_size: int = 11,
                 content_width: int = 600, editor_line: Optional[int] = None, **kwargs):
        super().__init__(parent, **kwargs)
        self.on_change_callback = on_change_callback
        self.raw_match = raw_match
        self.img_info = dict(img_info)
        self.image_handler = image_handler
        self.is_dark = is_dark
        self.visual_font = visual_font or VISUAL_FONT or SANS_FONT
        self.visual_font_size = visual_font_size
        self.content_width = content_width
        self.editor_line = editor_line

        bg_col = "#1e293b" if is_dark else "#ffffff"
        self.config(bg=bg_col)
        self._photo = None
        self._pil_image = None
        self._pil_rgb = None
        self._img_canvas = None
        self._outline_id = None
        self._handle_ids: Dict[str, int] = {}
        self._cur_w = 0
        self._cur_h = 0
        self._max_w = max(80, content_width - 30)
        self._orig_w = 0
        self._orig_h = 0
        self._selected = False
        self._drag_state = None
        self._drag_photo = None
        self._build_figure_ui()

    def _build_figure_ui(self):
        for w in self.winfo_children():
            w.destroy()

        image = self.image_handler.load_image(self.img_info)
        self._pil_image = image
        self._pil_rgb = None
        if PIL_AVAILABLE and image is not None:
            try:
                if image.mode in ('RGBA', 'LA') or (
                    image.mode == 'P' and 'transparency' in getattr(image, 'info', {})
                ):
                    rgba = image.convert('RGBA')
                    white_bg = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
                    self._pil_rgb = Image.alpha_composite(white_bg, rgba).convert('RGB')
                elif image.mode != 'RGB':
                    self._pil_rgb = image.convert('RGB')
                else:
                    self._pil_rgb = image
            except Exception:
                self._pil_rgb = None
        self._img_canvas = None
        self._outline_id = None
        self._handle_ids = {}
        self._drag_state = None
        self._drag_photo = None

        align = self.img_info.get('align', 'center')
        if align not in ('left', 'center', 'right'):
            align = 'center'

        align_anchor = {'left': 'w', 'center': 'center', 'right': 'e'}.get(align, 'center')
        bg_col = "#1e293b" if self.is_dark else "#ffffff"
        cap_fg = "#94a3b8" if self.is_dark else "#64748b"

        container = tk.Frame(self, bg=bg_col)
        container.pack(anchor=align_anchor, padx=12, pady=6)

        if image:
            orig_w, orig_h = image.size
            self._orig_w = max(1, int(orig_w))
            self._orig_h = max(1, int(orig_h))
            disp_w = self.img_info.get('width')
            disp_h = self.img_info.get('height')

            if disp_w and disp_h:
                target_w, target_h = disp_w, disp_h
            elif disp_w:
                target_w = disp_w
                target_h = max(1, int(orig_h * disp_w / orig_w))
            elif disp_h:
                target_h = disp_h
                target_w = max(1, int(orig_w * disp_h / orig_h))
            else:
                target_w = min(orig_w, 550)
                target_h = max(1, int(orig_h * target_w / orig_w))

            max_w = max(80, self.content_width - 30)
            self._max_w = max_w
            if target_w > max_w:
                target_h = max(1, int(target_h * max_w / target_w))
                target_w = max_w

            self._cur_w = max(1, int(target_w))
            self._cur_h = max(1, int(target_h))

            display = image
            if (self._cur_w, self._cur_h) != image.size:
                try:
                    display = image.resize((self._cur_w, self._cur_h), Image.Resampling.LANCZOS)
                except Exception:
                    display = image

            self._photo = self.image_handler.get_photo_image(display, thumbnail=False)
            if self._photo:
                PAD = self.HANDLE_PAD
                canvas = tk.Canvas(
                    container,
                    width=self._cur_w + 2 * PAD,
                    height=self._cur_h + 2 * PAD,
                    bg=bg_col,
                    highlightthickness=0,
                    bd=0,
                )
                canvas.pack(anchor=align_anchor)
                self._img_canvas = canvas

                canvas.create_image(PAD, PAD, anchor='nw', image=self._photo, tags=('figure_img',))
                self._draw_resize_chrome(self._cur_w, self._cur_h)

                canvas.bind('<Enter>', self._on_canvas_enter)
                canvas.bind('<Leave>', self._on_canvas_leave)
                canvas.tag_bind('figure_img', '<Button-1>', self._on_image_click)
                canvas.bind('<Button-3>', self._show_context_menu)
                canvas.tag_bind(
                    'figure_img',
                    '<Double-Button-1>',
                    lambda e: ImageViewerWindow(self.winfo_toplevel(), image, self.img_info.get('alt', 'Image')),
                )
                self._bind_handle_events()
        else:
            self._orig_w = 0
            self._orig_h = 0
            self._cur_w = 0
            self._cur_h = 0
            self._max_w = max(80, self.content_width - 30)
            alt = self.img_info.get('alt', 'Image')
            ph_lbl = tk.Label(container, text=f"[🖼️ {alt}]", bg=bg_col, fg=cap_fg, font=(self.visual_font, 10, 'italic'))
            ph_lbl.pack(anchor=align_anchor)
            ph_lbl.bind("<Button-3>", self._show_context_menu)

        cap = self.img_info.get('caption')
        if not cap:
            alt_text = self.img_info.get('alt', '')
            if alt_text and alt_text.lower() not in ('image', 'img', 'figure', 'pic'):
                cap = alt_text

        if cap:
            cap_lbl = tk.Label(
                container, text=cap, bg=bg_col, fg=cap_fg,
                font=(self.visual_font, max(8, int(self.visual_font_size * 0.85)), 'italic'),
                justify=tk.CENTER
            )
            cap_lbl.pack(anchor=align_anchor, pady=(3, 0))
            cap_lbl.bind("<Button-3>", self._show_context_menu)

        _bind_scroll_passthrough(self, self.master)

    def _draw_resize_chrome(self, w: int, h: int):
        """Draw the selection outline and 9x9 corner handles once on self._img_canvas."""
        canvas = self._img_canvas
        if not canvas:
            return
        PAD = self.HANDLE_PAD
        canvas.delete('resize_chrome')
        accent = '#8b5cf6' if self.is_dark else '#7c3aed'
        init_state = 'normal' if (self._selected or self._drag_state) else 'hidden'
        self._outline_id = canvas.create_rectangle(
            PAD - 1, PAD - 1, PAD + w + 1, PAD + h + 1,
            outline=accent, width=2,
            tags=('resize_chrome', 'outline_rect'),
            state=init_state,
        )
        self._handle_ids = {}
        corners = {
            'nw': (PAD, PAD),
            'ne': (PAD + w, PAD),
            'sw': (PAD, PAD + h),
            'se': (PAD + w, PAD + h),
        }
        for corner, (cx, cy) in corners.items():
            self._handle_ids[corner] = canvas.create_rectangle(
                cx - 4, cy - 4, cx + 5, cy + 5,
                fill='#ffffff', outline=accent, width=1.5,
                tags=('resize_chrome', f'handle_{corner}'),
                state=init_state,
            )

    def _update_resize_chrome(self, w: int, h: int):
        """Reposition existing outline and corner handle items without recreating them."""
        canvas = self._img_canvas
        if not canvas:
            return
        if not self._outline_id or not self._handle_ids:
            self._draw_resize_chrome(w, h)
            return
        PAD = self.HANDLE_PAD
        try:
            canvas.coords(self._outline_id, PAD - 1, PAD - 1, PAD + w + 1, PAD + h + 1)
            corners = {
                'nw': (PAD, PAD),
                'ne': (PAD + w, PAD),
                'sw': (PAD, PAD + h),
                'se': (PAD + w, PAD + h),
            }
            for corner, (cx, cy) in corners.items():
                hid = self._handle_ids.get(corner)
                if hid:
                    canvas.coords(hid, cx - 4, cy - 4, cx + 5, cy + 5)
            canvas.tag_raise('resize_chrome')
        except tk.TclError:
            self._draw_resize_chrome(w, h)

    def _bind_handle_events(self):
        canvas = self._img_canvas
        if not canvas:
            return
        cursor_map = {
            'nw': 'size_nw_se',
            'se': 'size_nw_se',
            'ne': 'size_ne_sw',
            'sw': 'size_ne_sw',
        }
        for corner, cur_name in cursor_map.items():
            tag = f'handle_{corner}'

            def _set_cur(e, cn=cur_name):
                try:
                    canvas.config(cursor=cn)
                except tk.TclError:
                    try:
                        canvas.config(cursor='fleur')
                    except tk.TclError:
                        pass

            canvas.tag_bind(tag, '<Enter>', _set_cur)
            canvas.tag_bind(tag, '<Leave>', lambda e: self._reset_canvas_cursor())
            canvas.tag_bind(tag, '<ButtonPress-1>', lambda e, c=corner: self._on_handle_press(e, c))
        canvas.bind('<B1-Motion>', self._on_handle_drag)
        canvas.bind('<ButtonRelease-1>', self._on_handle_release)

    def _reset_canvas_cursor(self):
        if self._img_canvas and not self._drag_state:
            try:
                self._img_canvas.config(cursor='')
            except tk.TclError:
                pass

    def _set_chrome_visible(self, visible: bool):
        if not self._img_canvas:
            return
        try:
            self._img_canvas.itemconfigure('resize_chrome', state='normal' if visible else 'hidden')
        except tk.TclError:
            pass

    def _on_canvas_enter(self, event=None):
        self._set_chrome_visible(True)

    def _on_canvas_leave(self, event=None):
        if not self._selected and not self._drag_state:
            self._set_chrome_visible(False)

    def _on_image_click(self, event=None):
        self._selected = not self._selected
        self._set_chrome_visible(True)

    def _compute_drag_dimensions(self, corner: str, dx: int, dy: int,
                                 start_w: int, start_h: int,
                                 freeform: bool = False) -> Tuple[int, int]:
        """Compute clamped (new_w, new_h) for a corner drag delta."""
        c = (corner or 'se').lower()
        if c == 'se':
            dw, dh = dx, dy
        elif c == 'sw':
            dw, dh = -dx, dy
        elif c == 'ne':
            dw, dh = dx, -dy
        elif c == 'nw':
            dw, dh = -dx, -dy
        else:
            dw, dh = dx, dy

        max_w = max(64, int(self._max_w or 600))
        if freeform:
            w = max(48, min(max_w, int(round(start_w + dw))))
            h = max(24, min(1600, int(round(start_h + dh))))
            return w, h

        aspect = max(0.05, float(self._orig_w or start_w or 1) / max(1, int(self._orig_h or start_h or 1)))
        if abs(dw) >= abs(dh) * aspect:
            w = max(48, min(max_w, int(round(start_w + dw))))
            h = max(24, int(round(w / aspect)))
        else:
            h = max(24, min(1600, int(round(start_h + dh))))
            w = max(48, min(max_w, int(round(h * aspect))))
            h = max(24, int(round(w / aspect)))
        if h > 1600:
            h = 1600
            w = max(48, min(max_w, int(round(h * aspect))))
        return int(w), int(h)

    def _on_handle_press(self, event, corner: str):
        self._selected = True
        self._drag_state = {
            'corner': corner,
            'start_x': event.x_root,
            'start_y': event.y_root,
            'start_w': self._cur_w,
            'start_h': self._cur_h,
            'new_w': self._cur_w,
            'new_h': self._cur_h,
            'freeform': False,
            'last_preview_ts': 0.0,
        }
        self._set_chrome_visible(True)
        return 'break'

    def _on_handle_drag(self, event):
        if not self._drag_state or not self._img_canvas:
            return
        dx = event.x_root - self._drag_state['start_x']
        dy = event.y_root - self._drag_state['start_y']
        freeform = bool(getattr(event, 'state', 0) & 0x0001)
        new_w, new_h = self._compute_drag_dimensions(
            self._drag_state['corner'], dx, dy,
            self._drag_state['start_w'], self._drag_state['start_h'],
            freeform=freeform,
        )
        self._drag_state['new_w'] = new_w
        self._drag_state['new_h'] = new_h
        self._drag_state['freeform'] = freeform

        PAD = self.HANDLE_PAD
        canvas = self._img_canvas
        canvas.config(width=new_w + 2 * PAD, height=new_h + 2 * PAD)

        src_pil = self._pil_rgb or self._pil_image
        if PIL_AVAILABLE and src_pil is not None:
            now = time.monotonic()
            if (now - self._drag_state.get('last_preview_ts', 0.0)) >= 0.025:
                self._drag_state['last_preview_ts'] = now
                try:
                    preview = src_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
                    self._drag_photo = ImageTk.PhotoImage(preview)
                    canvas.itemconfigure('figure_img', image=self._drag_photo)
                except Exception:
                    pass

        self._update_resize_chrome(new_w, new_h)
        self._set_chrome_visible(True)

        canvas.delete('dim_badge')
        pct = round(100 * new_w / max(1, self._orig_w or new_w))
        badge_txt = f"{new_w} × {new_h} px ({pct}%)" + (" [Free]" if freeform else "")
        bx = PAD + new_w // 2
        by = PAD + max(14, new_h - 14)
        txt_id = canvas.create_text(
            bx, by, text=badge_txt, fill='#ffffff',
            font=(self.visual_font, 8, 'bold'), tags=('dim_badge',),
        )
        bbox = canvas.bbox(txt_id)
        if bbox:
            bg_id = canvas.create_rectangle(
                bbox[0] - 6, bbox[1] - 2, bbox[2] + 6, bbox[3] + 2,
                fill='#1e1b4b', outline='#7c3aed', width=1, tags=('dim_badge',),
            )
            canvas.tag_raise(txt_id, bg_id)
        return 'break'

    def _on_handle_release(self, event):
        if not self._drag_state:
            return
        st = self._drag_state
        self._drag_state = None
        self._reset_canvas_cursor()
        if self._img_canvas:
            self._img_canvas.delete('dim_badge')
        if (st['new_w'], st['new_h']) != (st['start_w'], st['start_h']):
            self._set_dimensions(st['new_w'], st['new_h'] if st['freeform'] else None)
        elif self._img_canvas and self._photo:
            try:
                self._img_canvas.itemconfigure('figure_img', image=self._photo)
            except Exception:
                pass
        return 'break'

    def resize_by_corner(self, corner: str, dx: int, dy: int, freeform: bool = False) -> Tuple[int, int]:
        """Programmatically apply a corner-drag resize delta and commit updated dimensions."""
        start_w = self._cur_w or self._orig_w or 100
        start_h = self._cur_h or self._orig_h or 100
        new_w, new_h = self._compute_drag_dimensions(corner, dx, dy, start_w, start_h, freeform=freeform)
        self._set_dimensions(new_w, new_h if freeform else None)
        return new_w, new_h

    @staticmethod
    def _parse_html_attrs(attrs_str: str) -> List[Tuple[str, str]]:
        """Parse HTML tag attributes preserving order as (name_lower, value) pairs."""
        attrs: List[Tuple[str, str]] = []
        for am in re.finditer(r'([a-zA-Z_:][\w:.-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'>]+))', attrs_str):
            k = am.group(1).lower()
            v = am.group(2) if am.group(2) is not None else (am.group(3) if am.group(3) is not None else (am.group(4) or ''))
            attrs.append((k, v))
        return attrs

    def _rebuild_html_img_tag(self, full_match: str, width: Optional[int],
                              height: Optional[int], align: str, caption: Optional[str]) -> Optional[str]:
        m_html = re.match(r'^<img\s+([^>]*?)(/?)>$', full_match.strip(), re.IGNORECASE)
        if not m_html:
            return None
        attrs_raw, self_close = m_html.group(1), m_html.group(2)
        attrs_list = self._parse_html_attrs(attrs_raw)
        attr_map = OrderedDict(attrs_list)

        if width is not None:
            attr_map['width'] = str(int(width))
        else:
            attr_map.pop('width', None)

        if height is not None:
            attr_map['height'] = str(int(height))
        else:
            attr_map.pop('height', None)

        if align and align != 'center':
            attr_map['align'] = align
        else:
            attr_map.pop('align', None)

        if caption:
            attr_map['caption'] = caption
        else:
            attr_map.pop('caption', None)

        rendered_attrs = ' '.join(f'{k}="{v}"' for k, v in attr_map.items())
        return f'<img {rendered_attrs}{" /" if self_close else ""}>'

    def _commit_parsed_update(self, parsed: Dict[str, Any], new_match: str):
        old_match = self.raw_match
        self.raw_match = new_match
        self.img_info['width'] = parsed.get('width')
        self.img_info['height'] = parsed.get('height')
        self.img_info['align'] = parsed.get('align', 'center')
        self.img_info['caption'] = parsed.get('caption')
        self._build_figure_ui()
        if self.on_change_callback and new_match != old_match:
            try:
                sig = inspect.signature(self.on_change_callback)
                if 'target_line' in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    self.on_change_callback(old_match, new_match, target_line=self.editor_line)
                else:
                    self.on_change_callback(old_match, new_match)
            except (ValueError, TypeError):
                try:
                    self.on_change_callback(old_match, new_match, target_line=self.editor_line)
                except TypeError:
                    self.on_change_callback(old_match, new_match)

    def _set_dimensions(self, width: Optional[int], height: Optional[int] = None):
        """Atomically update image width and optional height on Markdown or HTML <img> syntax."""
        full_match = self.raw_match
        m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', full_match.strip())
        if m:
            meta_str = m.group(1)
            path = m.group(2)
            parsed = self.image_handler._parse_extended_alt(meta_str)
            parsed['width'] = int(width) if width is not None else None
            parsed['height'] = int(height) if height is not None else None

            base_alt = parsed.get('alt', '')
            params = []
            if parsed.get('width'):
                params.append(f"width={parsed['width']}")
            if parsed.get('height'):
                params.append(f"height={parsed['height']}")
            if parsed.get('align') and parsed['align'] != 'center':
                params.append(f"align={parsed['align']}")
            if parsed.get('caption'):
                params.append(f'caption="{parsed["caption"]}"')
            new_match = f"![{base_alt}|{','.join(params)}]({path})" if params else f"![{base_alt}]({path})"
            self._commit_parsed_update(parsed, new_match)
            return

        new_w = int(width) if width is not None else None
        new_h = int(height) if height is not None else None
        cur_align = self.img_info.get('align', 'center')
        cur_cap = self.img_info.get('caption')
        new_html = self._rebuild_html_img_tag(full_match, new_w, new_h, cur_align, cur_cap)
        if new_html is not None:
            parsed = {
                'width': new_w,
                'height': new_h,
                'align': cur_align,
                'caption': cur_cap,
            }
            self._commit_parsed_update(parsed, new_html)

    def _set_prop(self, prop, val):
        full_match = self.raw_match
        m = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', full_match.strip())
        if m:
            meta_str = m.group(1)
            path = m.group(2)
            parsed = self.image_handler._parse_extended_alt(meta_str)

            if prop == 'width':
                parsed['width'] = int(val) if val is not None else None
                if val is None:
                    parsed['height'] = None
            elif prop == 'height':
                parsed['height'] = int(val) if val is not None else None
            elif prop == 'align':
                parsed['align'] = str(val) if val else 'center'
            elif prop == 'caption':
                parsed['caption'] = str(val).strip() if val else None

            base_alt = parsed.get('alt', '')
            params = []
            if parsed.get('width'):
                params.append(f"width={parsed['width']}")
            if parsed.get('height'):
                params.append(f"height={parsed['height']}")
            if parsed.get('align') and parsed['align'] != 'center':
                params.append(f"align={parsed['align']}")
            if parsed.get('caption'):
                params.append(f'caption="{parsed["caption"]}"')

            new_match = f"![{base_alt}|{','.join(params)}]({path})" if params else f"![{base_alt}]({path})"
            self._commit_parsed_update(parsed, new_match)
            return

        w = self.img_info.get('width')
        h = self.img_info.get('height')
        align = self.img_info.get('align', 'center')
        cap = self.img_info.get('caption')
        if prop == 'width':
            w = int(val) if val is not None else None
            if val is None:
                h = None
        elif prop == 'height':
            h = int(val) if val is not None else None
        elif prop == 'align':
            align = str(val) if val else 'center'
        elif prop == 'caption':
            cap = str(val).strip() if val else None
        new_html = self._rebuild_html_img_tag(full_match, w, h, align, cap)
        if new_html is not None:
            self._commit_parsed_update({'width': w, 'height': h, 'align': align, 'caption': cap}, new_html)

    def _prompt_dimensions(self):
        init_val = f"{self._cur_w}x{self._cur_h}" if (self._cur_w and self._cur_h) else str(self._cur_w or '')
        spec = simpledialog.askstring(
            "Custom Dimensions",
            "Enter width (e.g. 400) or width x height (e.g. 400x300):",
            initialvalue=init_val,
            parent=self,
        )
        if not spec:
            return
        s = spec.strip()
        max_w = max(64, int(self._max_w or 600))
        m_wh = re.fullmatch(r'(\d+)\s*[xX×]\s*(\d+)', s)
        if m_wh:
            w = max(48, min(max_w, int(m_wh.group(1))))
            h = max(24, min(1600, int(m_wh.group(2))))
            self._set_dimensions(w, h)
            return
        m_w = re.fullmatch(r'(\d+)(?:px)?', s, re.IGNORECASE)
        if m_w:
            w = max(48, min(max_w, int(m_w.group(1))))
            self._set_dimensions(w, None)

    def _prompt_caption(self):
        curr_cap = self.img_info.get('caption') or self.img_info.get('alt', '')
        new_cap = simpledialog.askstring("Figure Caption", "Enter figure caption:", initialvalue=curr_cap, parent=self)
        if new_cap is not None:
            self._set_prop('caption', new_cap.strip())

    def _show_context_menu(self, event):
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label="Align Left", command=lambda: self._set_prop('align', 'left'))
        menu.add_command(label="Align Center", command=lambda: self._set_prop('align', 'center'))
        menu.add_command(label="Align Right", command=lambda: self._set_prop('align', 'right'))
        menu.add_separator()
        menu.add_command(label="Size: 25%", command=lambda: self._set_dimensions(max(48, int(self.content_width * 0.25)), None))
        menu.add_command(label="Size: 50%", command=lambda: self._set_dimensions(max(48, int(self.content_width * 0.50)), None))
        menu.add_command(label="Size: 75%", command=lambda: self._set_dimensions(max(48, int(self.content_width * 0.75)), None))
        menu.add_command(label="Size: 100% (Full Width)", command=lambda: self._set_dimensions(max(48, int(self.content_width)), None))
        menu.add_command(label="Size: Original", command=lambda: self._set_dimensions(None, None))
        menu.add_command(label="Custom Dimensions...", command=self._prompt_dimensions)
        menu.add_separator()
        menu.add_command(label="Edit Caption...", command=self._prompt_caption)
        menu.tk_popup(event.x_root, event.y_root)


class VisualPageBreakWidget(tk.Frame):
    """
    Embedded visual page break boundary widget showing page end, desk-colored gap,
    next page metadata strip, orientation toggle button, and delete button.
    """
    def __init__(self, parent, prev_page: int, next_page: int, page_size: str = 'Letter',
                 orientation: str = 'portrait', desk_bg: str = '#dcd6e8', page_bg: str = '#ffffff',
                 is_dark: bool = False, content_width: int = 600,
                 prev_orientation: str = 'portrait', next_orientation: Optional[str] = None,
                 prev_width: Optional[int] = None, next_width: Optional[int] = None,
                 on_toggle_orientation: Optional[Callable[[], None]] = None,
                 on_delete: Optional[Callable[[], None]] = None, **kwargs):
        full_w = max(240, int(content_width or 600))
        super().__init__(parent, bg=desk_bg, width=full_w, bd=0, highlightthickness=0, **kwargs)
        self.prev_page = prev_page
        self.next_page = next_page
        eff_next_ori = next_orientation if next_orientation is not None else orientation
        self.prev_orientation = 'landscape' if str(prev_orientation).lower() == 'landscape' else 'portrait'
        self.orientation = 'landscape' if str(eff_next_ori).lower() == 'landscape' else 'portrait'
        self._on_toggle_orientation = on_toggle_orientation
        self._on_delete = on_delete

        top_w = min(full_w, max(180, int(prev_width or full_w)))
        bot_w = min(full_w, max(180, int(next_width or full_w)))
        muted_fg = '#94a3b8' if is_dark else '#64748b'
        hdr_fg = '#e2e8f0' if is_dark else '#334155'
        edge_col = _shade_color(desk_bg, 0.2 if is_dark else -0.18)
        btn_bg = '#2d2440' if is_dark else '#ede9fe'
        btn_fg = '#e9d5ff' if is_dark else '#4c1d95'

        body = tk.Frame(self, bg=desk_bg, width=full_w, bd=0, highlightthickness=0)
        body.pack(fill=tk.X, expand=True)

        # Page N end sub-frame (centered at prev_width)
        top_card = tk.Frame(body, bg=page_bg, bd=0, highlightthickness=0)
        top_card.pack(anchor='center')
        tk.Frame(top_card, bg=page_bg, width=top_w, height=1).pack(side=tk.TOP)
        tk.Frame(top_card, bg=edge_col, height=1).pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(
            top_card,
            text=f"Page {prev_page}  end",
            bg=page_bg, fg=muted_fg,
            font=(SANS_FONT or 'Segoe UI', 8, 'italic'),
            padx=6, pady=2,
        ).pack(side=tk.RIGHT)

        # Middle 16px desk-colored visual gap spanning full_w
        gap = tk.Frame(body, bg=desk_bg, height=16, width=full_w)
        gap.pack(fill=tk.X)
        gap.pack_propagate(False)

        # Next page header sub-frame (centered at next_width)
        bot_card = tk.Frame(body, bg=page_bg, bd=0, highlightthickness=0)
        bot_card.pack(anchor='center')
        tk.Frame(bot_card, bg=edge_col, height=1, width=bot_w).pack(side=tk.TOP, fill=tk.X)
        hdr_strip = tk.Frame(bot_card, bg=page_bg)
        hdr_strip.pack(fill=tk.X, pady=(2, 2))
        orient_label = 'Landscape' if self.orientation == 'landscape' else 'Portrait'
        tk.Label(
            hdr_strip,
            text=f"Page {next_page}  •  {page_size}  •  {orient_label}",
            bg=page_bg, fg=hdr_fg,
            font=(SANS_FONT or 'Segoe UI', 8, 'bold'),
            padx=6, pady=2,
        ).pack(side=tk.LEFT)

        del_btn = tk.Button(
            hdr_strip, text="✕",
            bg=page_bg, fg=muted_fg, activeforeground='#dc2626',
            activebackground=page_bg, relief=tk.FLAT, bd=0, padx=5, pady=1,
            font=(SANS_FONT or 'Segoe UI', 8, 'bold'), cursor='hand2', takefocus=0,
            command=lambda: self._on_delete() if self._on_delete else None,
        )
        del_btn.pack(side=tk.RIGHT, padx=(2, 4))
        ToolTip(del_btn, f"Remove page break before Page {next_page}.")

        toggle_txt = "⟳ Portrait" if self.orientation == 'landscape' else "⟳ Landscape"
        ori_btn = tk.Button(
            hdr_strip, text=toggle_txt,
            bg=btn_bg, fg=btn_fg,
            activebackground=_shade_color(btn_bg, -0.08), activeforeground=btn_fg,
            relief=tk.FLAT, bd=0, padx=7, pady=1,
            font=(SANS_FONT or 'Segoe UI', 8), cursor='hand2', takefocus=0,
            command=lambda: self._on_toggle_orientation() if self._on_toggle_orientation else None,
        )
        ori_btn.pack(side=tk.RIGHT, padx=4)
        ToolTip(ori_btn, f"Toggle Page {next_page} orientation between Portrait and Landscape.")

        _bind_scroll_passthrough(self, self.master)


class VisualHorizontalRuleWidget(tk.Frame):
    """
    Embedded clean horizontal rule widget in Visual Mode with right-click options
    to convert to a Page Break or delete the horizontal rule.
    """
    def __init__(self, parent, is_dark: bool = False, content_width: int = 600,
                 page_bg: str = '#ffffff',
                 on_convert_to_pagebreak: Optional[Callable[[], None]] = None,
                 on_delete: Optional[Callable[[], None]] = None, **kwargs):
        w_px = max(200, int(content_width or 600))
        super().__init__(parent, bg=page_bg, height=12, width=w_px,
                         bd=0, highlightthickness=0, **kwargs)
        self.pack_propagate(False)
        self._on_convert = on_convert_to_pagebreak
        self._on_delete = on_delete

        rule_col = '#475569' if is_dark else '#cbd5e1'
        line_frame = tk.Frame(self, bg=rule_col, height=2)
        line_frame.pack(fill=tk.X, expand=True, padx=8, pady=5)

        self.bind('<Button-3>', self._show_context_menu)
        line_frame.bind('<Button-3>', self._show_context_menu)
        _bind_scroll_passthrough(self, self.master)

    def _show_context_menu(self, event):
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(
            label="Convert to Page Break",
            command=lambda: self._on_convert() if self._on_convert else None,
        )
        menu.add_command(
            label="Delete Horizontal Rule",
            command=lambda: self._on_delete() if self._on_delete else None,
        )
        menu.tk_popup(event.x_root, event.y_root)



class MarkdownVisualWidget(tk.Frame):
    """
    A widget for rendering markdown visually with image support.
    Editable - changes sync back to source.
    Optimized for performance with large documents using a single Text widget.
    """
    
    # Chunk size for progressive rendering
    RENDER_CHUNK_SIZE = 100  # lines per chunk
    
    def __init__(self, parent, base_path=None, on_content_change=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.content = ""
        self.base_path = base_path or os.getcwd()
        self.image_handler = ImageHandler(self.base_path)
        self.embedded_images = {}  # Track embedded images by text index
        self._render_job = None  # For cancelling pending renders
        self.on_content_change = on_content_change  # Callback for content changes
        self._last_rendered_hash = ''
        self.current_theme = None
        self.zoom = 1.0
        self._rerender_job = None
        self._pending_yview = None
        self._rendered_width = None
        self._hr_color = "#cbd5e1"
        self.on_zoom_wheel = None
        self._anchor_marks = {}
        self._anchor_occurrence_marks = {}
        self._heading_marks = {}
        self._footnotes = {}
        self._footnote_def_marks = {}
        self._footnote_ref_marks = {}
        self._footnote_occurrence_marks = {}
        self._fn_tooltip = None
        self._nav_history = []
        self._link_counter = 0
        self._setup_widget()
    
    def _setup_widget(self):
        """Setup the visual rendering widget - read-only presentation on a page"""
        self.page_view = PageView(self, desk_bg="#d9dce1", page_bg="#ffffff")
        self.page_view.pack(fill=tk.BOTH, expand=True)
        self.page_view.on_resized = self._on_page_resized
        
        self.text_widget = tk.Text(
            self.page_view.sheet,
            wrap=tk.WORD,
            font=("Segoe UI", 11),
            padx=40,
            pady=24,
            bg="#ffffff",
            fg="#1a1a1a",
            cursor="xterm",
            selectbackground="#b3d9ff",
            selectforeground="#000000",
            inactiveselectbackground="#b3d9ff",
            spacing1=2,  # Space above lines
            spacing2=3,  # Proportional space between wrapped lines  
            spacing3=6,  # Space below lines
            state=tk.DISABLED  # Strictly read-only presentation
        )
        self.page_view.attach_text(self.text_widget)
        # Backwards-compatible alias
        self.scrollbar = self.page_view.scrollbar
        
        # Setup text tags for styling
        self._setup_text_tags()
        
        # Bind mousewheel, zoom, and navigation
        self.text_widget.bind("<MouseWheel>", self._on_mousewheel)
        self.text_widget.bind("<Control-MouseWheel>", self._on_ctrl_mousewheel)
        self.text_widget.bind("<Alt-Left>", lambda e: self.navigate_back())
        self.bind("<Alt-Left>", lambda e: self.navigate_back())

        # Right-click context menu for selection and copying
        self._setup_context_menu()
        
        self.render_mode = "text"
    
    def _setup_context_menu(self):
        """Create right-click context menu for copying selected text"""
        self.context_menu = tk.Menu(self, tearoff=0)
        self.context_menu.add_command(label="Copy", command=self._copy_selection, accelerator="Ctrl+C")
        self.context_menu.add_command(label="Select All", command=self._select_all, accelerator="Ctrl+A")
        self.text_widget.bind("<Button-3>", self._show_context_menu)

    def _show_context_menu(self, event):
        try:
            has_sel = bool(self.text_widget.tag_ranges(tk.SEL))
        except Exception:
            has_sel = False
        self.context_menu.entryconfigure("Copy", state=tk.NORMAL if has_sel else tk.DISABLED)
        self.context_menu.tk_popup(event.x_root, event.y_root)

    def _copy_selection(self):
        try:
            sel_text = self.text_widget.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.clipboard_clear()
            self.clipboard_append(sel_text)
        except tk.TclError:
            pass

    def _select_all(self):
        self.text_widget.tag_add(tk.SEL, "1.0", tk.END)
        return "break"

    # --- zoom / page helpers -------------------------------------------------

    def _px(self, pt, scale=1.0):
        """Font size in pixels (negative = pixels in Tk) for a point size at the current zoom."""
        return -max(4, round(pt * scale * self.page_view.dpi() / 72.0 * self.zoom))

    def _s(self, n):
        """Scale a pixel measurement (defined at 96 dpi, 100% zoom) to the current zoom/dpi."""
        return max(0, int(n * self.page_view.dpi() / 96.0 * self.zoom))

    def content_width_px(self):
        return self.page_view.content_width

    def set_zoom(self, zoom):
        """Apply a zoom factor: text styling immediately, embedded widgets after a short debounce."""
        self.zoom = zoom
        self.page_view.set_zoom(zoom)
        self._apply_base_font()
        self._update_tags_for_theme(self.current_theme or {})
        self._schedule_rerender()

    def _apply_base_font(self):
        theme = self.current_theme or {}
        family = theme.get('visual_font') or VISUAL_FONT or 'Segoe UI'
        self.text_widget.config(font=(family, self._px(theme.get('visual_font_size', 11))))

    def set_page(self, size=None, margin=None, enabled=None, orientation=None):
        self.page_view.set_page(size=size, margin=margin, enabled=enabled, orientation=orientation)

    def _on_page_resized(self):
        """The text column changed width; rebuild width-dependent content (tables, images, rules)."""
        width = self.content_width_px()
        if self._rendered_width is not None and abs(width - self._rendered_width) <= 8:
            return
        self._schedule_rerender()

    def _schedule_rerender(self):
        if not self.content:
            return
        if self._rerender_job:
            self.after_cancel(self._rerender_job)
        self._rerender_job = self.after(150, self.rerender)

    def rerender(self):
        """Force a re-render of the current content, keeping the scroll position."""
        self._rerender_job = None
        if not self.content:
            return
        first = self.text_widget.index('@0,0')  # top visible logical line is stable across zoom/resize
        self._last_rendered_hash = ''
        self._pending_yview = first
        self.set_content(self.content)
        if self._render_job is None:
            self._restore_yview()

    def _restore_yview(self):
        if self._pending_yview is not None:
            self.text_widget.update_idletasks()
            self.text_widget.yview(self._pending_yview)
            self._pending_yview = None

    def _on_mousewheel(self, event):
        """Handle mousewheel scrolling"""
        delta = int(-event.delta / 40) if event.delta else 0
        if delta:
            self.text_widget.yview_scroll(delta, "units")
        return "break"
    
    def _on_ctrl_mousewheel(self, event):
        """Handle Ctrl+MouseWheel for zoom"""
        if self.on_zoom_wheel:
            return self.on_zoom_wheel(event)
        return
    
    def set_base_path(self, path):
        """Set the base path for resolving relative image paths"""
        self.base_path = path
        self.image_handler.base_path = path
    
    def set_content(self, markdown_text):
        """Set and render markdown content with images in read-only presentation mode"""
        import hashlib as _hl
        content_hash = _hl.md5(markdown_text.encode()).hexdigest()
        if content_hash == self._last_rendered_hash and self.text_widget.get('1.0', tk.END).strip():
            return
        self._last_rendered_hash = content_hash

        # Cancel any pending render
        if self._render_job:
            self.after_cancel(self._render_job)
            self._render_job = None
        
        self.content = markdown_text
        self._rendered_width = self.content_width_px()
        
        # Enable text widget temporarily to replace content
        self.text_widget.config(state=tk.NORMAL)
        self.text_widget.delete(1.0, tk.END)
        self.embedded_images.clear()
        self.image_handler.clear_caches()
        self._anchor_marks.clear()
        self._anchor_occurrence_marks.clear()
        self._heading_marks.clear()
        self._footnotes.clear()
        self._footnote_def_marks.clear()
        self._footnote_ref_marks.clear()
        self._footnote_occurrence_marks.clear()
        self._link_counter = 0

        # Pre-scan footnote definitions so hover tooltips work regardless of position
        for fn_match in re.finditer(r'^\[\^([^\]]+)\]:\s*(.+)$', markdown_text, re.MULTILINE):
            self._footnotes[fn_match.group(1).strip()] = fn_match.group(2).strip()
        
        # Find all images in the text
        images = self.image_handler.find_images(markdown_text)
        
        line_count = markdown_text.count('\n')
        if line_count < 500:
            self._render_content(markdown_text, images)
            self.text_widget.config(state=tk.DISABLED)
        else:
            # Progressive rendering for large documents
            self._render_progressive(markdown_text, images, 0)
    
    def _render_progressive(self, full_text, images, start_line):
        """Render content progressively to avoid UI freeze"""
        self.text_widget.config(state=tk.NORMAL)
        lines = full_text.split('\n')
        end_line = min(start_line + self.RENDER_CHUNK_SIZE, len(lines))
        
        # Render this chunk
        chunk = '\n'.join(lines[start_line:end_line])
        chunk_lines_text = '\n'.join(lines[start_line:end_line])
        chunk_images = [img for img in images 
                        if img.get('full_match') and img['full_match'] in chunk_lines_text]
        
        self._render_content(chunk, chunk_images, is_chunk=True)
        
        if end_line < len(lines):
            self._render_job = self.after(10, 
                lambda: self._render_progressive(full_text, images, end_line))
        else:
            self._render_job = None
            self.text_widget.config(state=tk.DISABLED)
            self._restore_yview()
    
    # Inline markdown pattern: captures bold, italic, highlight, style span, underline, strike, code, math, footnotes, anchors, links in order
    _INLINE_RE = re.compile(
        r'(\*\*|__)(?P<bold>.+?)\1'        # **bold** or __bold__
        r'|(?<!\*)\*(?!\*)(?P<italic>.+?)(?<!\*)\*(?!\*)'  # *italic*
        r'|(?<!_)_(?!_)(?P<italic2>.+?)(?<!_)_(?!_)'       # _italic_
        r'|==(?P<highlight>[^=\n]+)=='     # ==highlight==
        r'|<mark>(?P<mark_text>.*?)</mark>' # <mark>highlight</mark>
        r'|<span\s+style=(?P<span_q>["\'])(?P<span_style>(?:(?!(?P=span_q))[^\n])+)(?P=span_q)\s*>(?P<span_text>.*?)</span>'
        r'|<u>(?P<uline>.*?)</u>'          # <u>underline</u>
        r'|~~(?P<strike>[^~\n]+?)~~'       # ~~strikethrough~~
        r'|`(?P<code>[^`]+)`'              # `code`
        r'|(?<!\$)\$(?!\$)(?P<math_inline>[^$\n]+?)(?<!\$)\$(?!\$)' # $math$
        r'|\[\^(?P<footnote_ref>[^\]\n]+)\]' # [^1]
        r'|\[@(?:anchor|def):\s*(?P<anchor_name>[^\]\n]+)\]' # [@anchor: point]
        r'|\[@(?!(?:anchor|def):)(?P<ref_name>[^\]\n]+)\]'   # [@point]
        r'|\[(?P<link_label>[^\]]+)\]\((?P<link_url>[^\)]+)\)', # [label](url)
        re.IGNORECASE,
    )

    def _insert_inline(self, text, base_tags=()):
        """Parse inline markdown in *text* and insert it into the text widget with tags.

        Markers are stripped; the plain content is inserted with the appropriate
        inline tag plus any *base_tags* passed in (e.g. a block-level tag like
        "blockquote" or "list_item").
        """
        tw = self.text_widget
        pos = 0
        for m in self._INLINE_RE.finditer(text):
            # Insert any plain text before this match
            if m.start() > pos:
                tw.insert(tk.END, text[pos:m.start()], base_tags if base_tags else '')
            # Determine matched group and inline tag
            if m.group('bold') is not None:
                tw.insert(tk.END, m.group('bold'), base_tags + ('bold',) if base_tags else 'bold')
            elif m.group('italic') is not None:
                tw.insert(tk.END, m.group('italic'), base_tags + ('italic',) if base_tags else 'italic')
            elif m.group('italic2') is not None:
                tw.insert(tk.END, m.group('italic2'), base_tags + ('italic',) if base_tags else 'italic')
            elif m.group('highlight') is not None:
                tw.insert(tk.END, m.group('highlight'), base_tags + ('highlight',) if base_tags else 'highlight')
            elif m.group('mark_text') is not None:
                tw.insert(tk.END, m.group('mark_text'), base_tags + ('highlight',) if base_tags else 'highlight')
            elif m.group('span_style') is not None:
                props = _parse_inline_span_style(m.group('span_style'))
                inner = m.group('span_text') or ''
                if props:
                    if set(props.keys()) == {'color'}:
                        norm_c = props['color']
                        ctag = f"color_{norm_c}"
                        tw.tag_configure(ctag, foreground=norm_c)
                        tw.tag_raise(ctag)
                        self._insert_inline(inner, base_tags + (ctag,))
                    else:
                        theme = self.current_theme or {}
                        base_fam = theme.get('visual_font') or VISUAL_FONT or SANS_FONT or "Segoe UI"
                        base_sz = theme.get('visual_font_size', 11)
                        eff_fam = props.get('font_family') or base_fam
                        eff_sz = props.get('font_size') or base_sz
                        stag = (
                            f"style_{props.get('color', '')}_{eff_fam}_{eff_sz}"
                            f"_{int(bool(props.get('underline')))}_{int(bool(props.get('strike')))}"
                        )
                        kw = {}
                        if props.get('color'):
                            kw['foreground'] = props['color']
                        if 'font_family' in props or 'font_size' in props:
                            kw['font'] = (eff_fam, self._px(eff_sz))
                        if props.get('underline'):
                            kw['underline'] = True
                        if props.get('strike'):
                            kw['overstrike'] = True
                        tw.tag_configure(stag, **kw)
                        tw.tag_raise(stag)
                        self._insert_inline(inner, base_tags + (stag,))
                else:
                    self._insert_inline(inner, base_tags)
            elif m.group('uline') is not None:
                self._insert_inline(m.group('uline'), base_tags + ('underline',))
            elif m.group('strike') is not None:
                self._insert_inline(m.group('strike'), base_tags + ('strike',))
            elif m.group('code') is not None:
                tw.insert(tk.END, m.group('code'), base_tags + ('code',) if base_tags else 'code')
            elif m.group('math_inline') is not None:
                rendered_math = _latex_to_unicode(m.group('math_inline'))
                tw.insert(tk.END, rendered_math, base_tags + ('math_inline',) if base_tags else 'math_inline')
            elif m.group('footnote_ref') is not None:
                fn_id = m.group('footnote_ref').strip()
                fn_key = fn_id.lower()
                self._link_counter += 1
                ref_mark = f"fnref_{self._link_counter}"
                tw.mark_set(ref_mark, "end-1c")
                tw.mark_gravity(ref_mark, tk.LEFT)
                if fn_id not in self._footnote_ref_marks:
                    self._footnote_ref_marks[fn_id] = ref_mark
                fn_occs = self._footnote_occurrence_marks.setdefault(fn_key, [])
                fn_occ_mark = f"fnocc_{self._link_counter}"
                tw.mark_set(fn_occ_mark, "end-1c")
                tw.mark_gravity(fn_occ_mark, tk.LEFT)
                fn_occs.append(fn_occ_mark)
                fn_tag = f"fn_ref_tag_{self._link_counter}"
                tw.insert(tk.END, f"[{fn_id}]", base_tags + ('footnote_ref', fn_tag) if base_tags else ('footnote_ref', fn_tag))
                for seq in ("<Button-1>", "<Control-Button-1>", "<Shift-Button-1>", "<Control-Shift-Button-1>"):
                    tw.tag_bind(fn_tag, seq, lambda e, fid=fn_id, om=fn_occ_mark: self._cycle_footnote_occurrence(fid, om, reverse=bool(e.state & 0x0001)))
                tw.tag_bind(fn_tag, "<Enter>", lambda e, fid=fn_id: self._show_footnote_tooltip(e, fid))
                tw.tag_bind(fn_tag, "<Leave>", lambda e: self._hide_footnote_tooltip())
            elif m.group('anchor_name') is not None:
                raw_anchor = m.group('anchor_name').strip()
                key = _normalize_anchor_key(raw_anchor)
                self._link_counter += 1
                mark_name = f"anc_{self._link_counter}"
                tw.mark_set(mark_name, "end-1c")
                tw.mark_gravity(mark_name, tk.LEFT)
                self._anchor_marks[key] = mark_name
                occ_list = self._anchor_occurrence_marks.setdefault(key, [])
                occ_mark = f"occ_{self._link_counter}"
                tw.mark_set(occ_mark, "end-1c")
                tw.mark_gravity(occ_mark, tk.LEFT)
                occ_list.append(occ_mark)
                anc_tag = f"anc_badge_{self._link_counter}"
                tw.insert(tk.END, f"⚓ {raw_anchor}", base_tags + ('anchor_badge', anc_tag) if base_tags else ('anchor_badge', anc_tag))
                for seq in ("<Button-1>", "<Control-Button-1>", "<Shift-Button-1>", "<Control-Shift-Button-1>"):
                    tw.tag_bind(anc_tag, seq, lambda e, k=key, r=raw_anchor, om=occ_mark: self._cycle_anchor_occurrence(k, r, om, reverse=bool(e.state & 0x0001)))
                tw.tag_bind(anc_tag, "<Button-3>", lambda e, r=raw_anchor: self._copy_anchor_ref(r))
                tw.tag_bind(anc_tag, "<Enter>", lambda e: tw.config(cursor="hand2"))
                tw.tag_bind(anc_tag, "<Leave>", lambda e: tw.config(cursor=""))
            elif m.group('ref_name') is not None:
                raw_ref = m.group('ref_name').strip()
                key = _normalize_anchor_key(raw_ref)
                self._link_counter += 1
                occ_list = self._anchor_occurrence_marks.setdefault(key, [])
                occ_mark = f"occ_{self._link_counter}"
                tw.mark_set(occ_mark, "end-1c")
                tw.mark_gravity(occ_mark, tk.LEFT)
                occ_list.append(occ_mark)
                tag_id = f"link_ref_{self._link_counter}"
                tw.insert(tk.END, f"[@{raw_ref}]", base_tags + ('link', tag_id) if base_tags else ('link', tag_id))
                for seq in ("<Button-1>", "<Control-Button-1>", "<Shift-Button-1>", "<Control-Shift-Button-1>"):
                    tw.tag_bind(tag_id, seq, lambda e, k=key, r=raw_ref, om=occ_mark: self._cycle_anchor_occurrence(k, r, om, reverse=bool(e.state & 0x0001)))
                tw.tag_bind(tag_id, "<Button-3>", lambda e, r=raw_ref: self._copy_anchor_ref(r))
                tw.tag_bind(tag_id, "<Enter>", lambda e: tw.config(cursor="hand2"))
                tw.tag_bind(tag_id, "<Leave>", lambda e: tw.config(cursor=""))
            elif m.group('link_label') is not None:
                label = m.group('link_label')
                url = (m.group('link_url') or '').strip()
                self._link_counter += 1
                tag_id = f"link_url_{self._link_counter}"
                if url.startswith(('#', '@')):
                    raw_target = url.lstrip('#@').strip()
                    target_key = _normalize_anchor_key(raw_target)
                    occ_list = self._anchor_occurrence_marks.setdefault(target_key, [])
                    occ_mark = f"occ_{self._link_counter}"
                    tw.mark_set(occ_mark, "end-1c")
                    tw.mark_gravity(occ_mark, tk.LEFT)
                    occ_list.append(occ_mark)
                    tw.insert(tk.END, label, base_tags + ('link', tag_id) if base_tags else ('link', tag_id))
                    for seq in ("<Button-1>", "<Control-Button-1>", "<Shift-Button-1>", "<Control-Shift-Button-1>"):
                        tw.tag_bind(tag_id, seq, lambda e, k=target_key, r=raw_target, om=occ_mark: self._cycle_anchor_occurrence(k, r, om, reverse=bool(e.state & 0x0001)))
                else:
                    tw.insert(tk.END, label, base_tags + ('link', tag_id) if base_tags else ('link', tag_id))
                    tw.tag_bind(tag_id, "<Button-1>", lambda e, u=url: self._open_external_link(u))
                tw.tag_bind(tag_id, "<Enter>", lambda e: tw.config(cursor="hand2"))
                tw.tag_bind(tag_id, "<Leave>", lambda e: tw.config(cursor=""))
            pos = m.end()
        # Insert any remaining plain text
        if pos < len(text):
            tw.insert(tk.END, text[pos:], base_tags if base_tags else '')

    def _render_content(self, markdown_text, images, is_chunk=False):
        """Render markdown content efficiently into the single text widget"""
        if not is_chunk:
            self._anchor_marks.clear()
            self._anchor_occurrence_marks.clear()
            self._heading_marks.clear()
            self._footnote_def_marks.clear()
            self._footnote_ref_marks.clear()
            self._footnote_occurrence_marks.clear()
            self._link_counter = 0
        # Build a map of image positions
        image_positions = {img['start']: img for img in images}
        
        lines = markdown_text.split('\n')
        in_code_block = False
        code_block_content = []
        in_math_block = False
        math_block_content = []
        in_table = False
        table_rows = []
        active_align = None
        
        for i, line in enumerate(lines):
            # Handle code blocks
            if line.strip().startswith('```'):
                # Flush any pending table
                if in_table and table_rows:
                    self._render_table(table_rows)
                    table_rows = []
                    in_table = False
                
                if in_code_block:
                    code_text = '\n'.join(code_block_content) + '\n'
                    self.text_widget.insert(tk.END, code_text, "code_block")
                    self.text_widget.insert(tk.END, '\n')
                    code_block_content = []
                    in_code_block = False
                else:
                    in_code_block = True
                continue
            
            if in_code_block:
                code_block_content.append(line)
                continue

            # Handle alignment wrapper tags outside code/math blocks
            if not in_math_block:
                m_aopen = _ALIGN_OPEN_RE.match(line)
                if m_aopen:
                    if in_table and table_rows:
                        self._render_table(table_rows)
                        table_rows = []
                        in_table = False
                    active_align = m_aopen.group(1).lower()
                    continue
                if active_align is not None and _ALIGN_CLOSE_RE.match(line):
                    if in_table and table_rows:
                        self._render_table(table_rows)
                        table_rows = []
                        in_table = False
                    active_align = None
                    continue

            single_align = None
            work_line = line
            if not in_math_block:
                m_asingle = _ALIGN_SINGLE_RE.match(line)
                if m_asingle:
                    single_align = m_asingle.group(2).lower()
                    work_line = m_asingle.group(3)
            line_align = single_align or active_align
            align_extra = (f"align_{line_align}",) if line_align else ()

            # Check if this line contains an image
            img_match = re.search(r'!\[.*?\]\(.*?\)|<img\s+[^>]*src=.*?>', work_line.strip(), re.IGNORECASE)

            # Handle display math blocks ($$ ... $$)
            stripped_line = work_line.strip()
            if stripped_line.startswith('$$'):
                if in_table and table_rows:
                    self._render_table(table_rows)
                    table_rows = []
                    in_table = False
                # Single-line $$ ... $$
                if not in_math_block and stripped_line.endswith('$$') and len(stripped_line) > 4:
                    expr = stripped_line[2:-2].strip()
                    self.text_widget.insert(tk.END, _latex_to_unicode(expr) + '\n', "math_block")
                    continue
                elif in_math_block:
                    tail = stripped_line[:-2].strip() if stripped_line.endswith('$$') else stripped_line[2:].strip()
                    if tail:
                        math_block_content.append(tail)
                    expr = '\n'.join(math_block_content).strip()
                    self.text_widget.insert(tk.END, _latex_to_unicode(expr) + '\n', "math_block")
                    math_block_content = []
                    in_math_block = False
                    continue
                else:
                    in_math_block = True
                    head = stripped_line[2:].strip()
                    if head:
                        math_block_content.append(head)
                    continue

            if in_math_block:
                if stripped_line.endswith('$$'):
                    tail = stripped_line[:-2].strip()
                    if tail:
                        math_block_content.append(tail)
                    expr = '\n'.join(math_block_content).strip()
                    self.text_widget.insert(tk.END, _latex_to_unicode(expr) + '\n', "math_block")
                    math_block_content = []
                    in_math_block = False
                else:
                    math_block_content.append(work_line)
                continue
            
            # Handle tables - collect consecutive table rows
            if '|' in work_line and work_line.strip().startswith('|'):
                if not in_table:
                    in_table = True
                table_rows.append(work_line)
                continue
            else:
                # End of table - render it
                if in_table and table_rows:
                    self._render_table(table_rows)
                    table_rows = []
                    in_table = False
            
            # Handle footnote definition: [^id]: text
            fn_def_match = re.match(r'^\[\^([^\]]+)\]:\s*(.+)$', work_line.strip())
            if fn_def_match:
                fn_id = fn_def_match.group(1).strip()
                fn_key = fn_id.lower()
                fn_body = fn_def_match.group(2).strip()
                self._footnotes[fn_id] = fn_body
                self._link_counter += 1
                def_mark = f"fndef_{self._link_counter}"
                self.text_widget.mark_set(def_mark, "end-1c")
                self.text_widget.mark_gravity(def_mark, tk.LEFT)
                self._footnote_def_marks[fn_id] = def_mark
                fn_occs = self._footnote_occurrence_marks.setdefault(fn_key, [])
                fn_occ_mark = f"fnocc_{self._link_counter}"
                self.text_widget.mark_set(fn_occ_mark, "end-1c")
                self.text_widget.mark_gravity(fn_occ_mark, tk.LEFT)
                fn_occs.append(fn_occ_mark)
                back_tag = f"fn_back_{self._link_counter}"
                self.text_widget.insert(tk.END, f"[{fn_id}] ", ('footnote_def', 'footnote_badge', back_tag) + align_extra)
                self._insert_inline(fn_body, ('footnote_def',) + align_extra)
                self.text_widget.insert(tk.END, " ↩\n", ('footnote_def', 'link', back_tag) + align_extra)
                for seq in ("<Button-1>", "<Control-Button-1>", "<Shift-Button-1>", "<Control-Shift-Button-1>"):
                    self.text_widget.tag_bind(back_tag, seq, lambda e, fid=fn_id, om=fn_occ_mark: self._cycle_footnote_occurrence(fid, om, reverse=bool(e.state & 0x0001)))
                self.text_widget.tag_bind(back_tag, "<Enter>", lambda e: self.text_widget.config(cursor="hand2"))
                self.text_widget.tag_bind(back_tag, "<Leave>", lambda e: self.text_widget.config(cursor=""))
                continue

            # Handle images - insert placeholder with embedded image
            if img_match and PIL_AVAILABLE:
                matched_img = None
                for img in images:
                    if img.get('full_match') and img['full_match'] in work_line:
                        matched_img = img
                        break

                if matched_img:
                    full_match = matched_img['full_match']
                    before, _, after = work_line.partition(full_match)
                    if before.strip():
                        self._insert_inline(before, ('paragraph',) + align_extra)
                    self._insert_image_inline(matched_img)
                    if after.strip():
                        self._insert_inline(after, ('paragraph',) + align_extra)
                    self.text_widget.insert(tk.END, '\n')
                else:
                    self._insert_inline(work_line, ('paragraph',) + align_extra)
                    self.text_widget.insert(tk.END, '\n', ('paragraph',) + align_extra)
                continue
            
            # Headers
            if work_line.startswith('######'):
                self._register_heading(work_line[6:].strip())
                self._insert_inline(work_line[6:].strip(), ('h6',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('h6',) + align_extra)
            elif work_line.startswith('#####'):
                self._register_heading(work_line[5:].strip())
                self._insert_inline(work_line[5:].strip(), ('h5',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('h5',) + align_extra)
            elif work_line.startswith('####'):
                self._register_heading(work_line[4:].strip())
                self._insert_inline(work_line[4:].strip(), ('h4',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('h4',) + align_extra)
            elif work_line.startswith('###'):
                self._register_heading(work_line[3:].strip())
                self._insert_inline(work_line[3:].strip(), ('h3',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('h3',) + align_extra)
            elif work_line.startswith('##'):
                self._register_heading(work_line[2:].strip())
                self._insert_inline(work_line[2:].strip(), ('h2',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('h2',) + align_extra)
            elif work_line.startswith('#'):
                self._register_heading(work_line[1:].strip())
                self._insert_inline(work_line[1:].strip(), ('h1',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('h1',) + align_extra)
            
            # Horizontal rule
            elif work_line.strip() in ['---', '***', '___']:
                self._insert_hr()
            
            # Blockquote
            elif work_line.startswith('>'):
                self.text_widget.insert(tk.END, '▌ ', ('blockquote', 'quote_bar') + align_extra)
                self._insert_inline(work_line[1:].strip(), ('blockquote',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('blockquote',) + align_extra)
            
            # List items (nesting by leading whitespace)
            elif re.match(r'^[\*\-\+]\s', work_line.strip()):
                depth = self._list_depth(work_line)
                bullet = ('•', '◦', '▪', '▪')[depth]
                tags = ('list_item', f'list_d{depth}') + align_extra
                self.text_widget.insert(tk.END, bullet + ' ', tags)
                self._insert_inline(work_line.strip()[2:], tags)
                self.text_widget.insert(tk.END, '\n', tags)
            elif re.match(r'^\d+\.\s', work_line.strip()):
                m_li = re.match(r'^(\d+\.\s)', work_line.strip())
                tags = ('list_item', f'list_d{self._list_depth(work_line)}') + align_extra
                self.text_widget.insert(tk.END, m_li.group(1), tags)
                self._insert_inline(work_line.strip()[m_li.end():], tags)
                self.text_widget.insert(tk.END, '\n', tags)
            
            # Normal text
            else:
                self._insert_inline(work_line, ('paragraph',) + align_extra)
                self.text_widget.insert(tk.END, '\n', ('paragraph',) + align_extra)
        
        # Flush any remaining table at end of content
        if in_table and table_rows:
            self._render_table(table_rows)

    @staticmethod
    def _list_depth(line):
        """Nesting depth (0-3) of a list item from its leading whitespace."""
        expanded = line.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip(' '))
        return max(0, min(3, indent // 2))

    def _insert_hr(self):
        """Insert a thin rule spanning the text column (rebuilt on zoom/resize)."""
        rule = tk.Frame(self.text_widget, bg=self._hr_color, height=max(1, self._s(1)),
                        width=self.content_width_px())
        self.text_widget.window_create(tk.END, window=rule, pady=self._s(8))
        self.text_widget.insert(tk.END, '\n', 'hr')
    
    def _is_dark(self, hex_color):
        """Helper to determine if a background color is dark"""
        if not hex_color or not isinstance(hex_color, str):
            return False
        c = hex_color.lstrip('#')
        if len(c) == 6:
            try:
                r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
                lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                return lum < 0.5
            except ValueError:
                pass
        return False

    def _render_table(self, table_rows):
        """Render a markdown table as an interactive, styled MS Word-like grid frame inside the text widget."""
        if not table_rows:
            return
        is_dark = self._is_dark(self.text_widget.cget('bg'))
        font_family = (self.current_theme.get('visual_font') if self.current_theme else None) or VISUAL_FONT or SANS_FONT
        font_size = self.current_theme.get('visual_font_size', 11) if self.current_theme else 11

        tbl_widget = VisualTableWidget(
            self.text_widget,
            on_change_callback=lambda old, new: self.on_content_change(old, new) if self.on_content_change else None,
            table_lines=table_rows,
            is_dark=is_dark,
            visual_font=font_family,
            visual_font_size=font_size,
            content_width=self.content_width_px(),
            theme=self.current_theme
        )
        self.text_widget.insert(tk.END, '\n')
        self.text_widget.window_create(tk.END, window=tbl_widget, padx=self._s(6), pady=self._s(8))
        self.text_widget.insert(tk.END, '\n\n')

    def _insert_image_inline(self, img_info):
        """Insert an image inline in the text widget with true alignment, academic captions, and context controls"""
        raw_match = img_info.get('full_match', '')
        is_dark = self._is_dark(self.text_widget.cget('bg'))
        font_family = (self.current_theme.get('visual_font') if self.current_theme else None) or VISUAL_FONT or SANS_FONT
        font_size = self.current_theme.get('visual_font_size', 11) if self.current_theme else 11

        fig_widget = VisualFigureWidget(
            self.text_widget,
            on_change_callback=lambda old, new: self.on_content_change(old, new) if self.on_content_change else None,
            raw_match=raw_match,
            img_info=img_info,
            image_handler=self.image_handler,
            is_dark=is_dark,
            visual_font=font_family,
            visual_font_size=font_size,
            content_width=self.content_width_px()
        )
        self.text_widget.insert(tk.END, '\n')
        self.text_widget.window_create(tk.END, window=fig_widget, padx=self._s(6), pady=self._s(8))
        self.text_widget.insert(tk.END, '\n\n')

    
    def _on_image_click(self, event):
        """Handle click on embedded image"""
        index = self.text_widget.index(f"@{event.x},{event.y}")
        for img_index, (photo, full_image, alt) in self.embedded_images.items():
            if self.text_widget.compare(index, ">=", img_index + "-1c") and \
               self.text_widget.compare(index, "<=", img_index + "+1c"):
                self._show_full_image(full_image, alt)
                break
    
    def _show_full_image(self, image, alt_text=""):
        """Show full-size image in popup window"""
        title = f"Image: {alt_text}" if alt_text else "Image Viewer"
        ImageViewerWindow(self.winfo_toplevel(), image, title)
    
    def _setup_text_tags(self):
        """Setup text tags for markdown styling on the main text widget"""
        self._update_tags_for_theme(self.current_theme or {})

    def _update_tags_for_theme(self, theme):
        """Update tag colors and fonts dynamically according to active theme"""
        tw = self.text_widget
        bg_col = theme.get('visual_bg', '#ffffff')
        fg_col = theme.get('visual_fg', '#1a1a1a')
        font_family = theme.get('visual_font') or VISUAL_FONT or SANS_FONT or "TkDefaultFont"
        font_size = theme.get('visual_font_size', 11)

        is_dark = self._is_dark(bg_col)

        if is_dark:
            h1_fg = "#f8fafc"
            h2_fg = "#f1f5f9"
            h3_fg = "#e2e8f0"
            h4_fg = "#cbd5e1"
            h5_fg = "#94a3b8"
            h6_fg = "#94a3b8"
            code_bg = "#1e1e2e"
            code_fg = "#cdd6f4"
            inline_code_bg = "#282a36"
            inline_code_fg = "#f38ba8"
            quote_bg = "#181825"
            quote_fg = "#a6adc8"
            link_fg = "#89b4fa"
            hr_fg = "#45475a"
            cap_fg = "#94a3b8"
        else:
            h1_fg = "#0f172a"
            h2_fg = "#1e293b"
            h3_fg = "#334155"
            h4_fg = "#475569"
            h5_fg = "#64748b"
            h6_fg = "#64748b"
            code_bg = "#282c34"
            code_fg = "#abb2bf"
            inline_code_bg = "#f1f5f9"
            inline_code_fg = "#be185d"
            quote_bg = "#f8fafc"
            quote_fg = "#475569"
            link_fg = "#2563eb"
            hr_fg = "#e2e8f0"
            cap_fg = "#64748b"

        self._hr_color = hr_fg if is_dark else "#cbd5e1"
        bpx = abs(self._px(font_size))  # body font height in pixels at the current zoom
        mono = (theme.get('source_font') or MONO_FONT)

        # Heading styles (Word-like scale relative to the body size)
        heading_specs = (
            ("h1", 2.0,  24, 10, h1_fg, "bold"),
            ("h2", 1.6,  18, 8,  h2_fg, "bold"),
            ("h3", 1.3,  14, 6,  h3_fg, "bold"),
            ("h4", 1.15, 10, 4,  h4_fg, "bold"),
            ("h5", 1.0,  8,  3,  h5_fg, "bold"),
            ("h6", 1.0,  6,  3,  h6_fg, "bold italic"),
        )
        for name, mult, sp1, sp3, color, weight in heading_specs:
            tw.tag_configure(name, font=(font_family, self._px(font_size, mult), *weight.split()),
                             spacing1=self._s(sp1), spacing3=self._s(sp3), foreground=color)

        # Inline styles
        tw.tag_configure("bold", font=(font_family, self._px(font_size), "bold"))
        tw.tag_configure("italic", font=(font_family, self._px(font_size), "italic"))
        tw.tag_configure("underline", underline=True)
        tw.tag_configure("strike", overstrike=True)
        hl_bg = "#713f12" if is_dark else "#fef08a"
        hl_fg = "#fef9c3" if is_dark else "#1a1a1a"
        tw.tag_configure("highlight", background=hl_bg, foreground=hl_fg)
        tw.tag_configure("code", font=(mono, self._px(font_size, 0.9)), background=inline_code_bg,
                         foreground=inline_code_fg, relief=tk.FLAT)
        tw.tag_configure("code_block", font=(mono, self._px(font_size, 0.9)), background=code_bg, foreground=code_fg,
                         spacing1=self._s(3), spacing3=self._s(3), lmargin1=self._s(16), lmargin2=self._s(16),
                         rmargin=self._s(16))
        
        # Block styles (customizable single blockquote)
        bq_font = theme.get('blockquote_font') or font_family
        bq_size_val = theme.get('blockquote_size')
        try:
            bq_size = int(bq_size_val) if bq_size_val and int(bq_size_val) > 0 else font_size
        except (ValueError, TypeError):
            bq_size = font_size
        bq_style = theme.get('blockquote_style', 'italic')
        bq_style_parts = tuple(bq_style.split()) if bq_style and bq_style != 'normal' else ()
        bq_fg = theme.get('blockquote_fg') or quote_fg
        bq_bg = theme.get('blockquote_bg') or quote_bg
        bq_bar_fg = theme.get('blockquote_bar_fg') or link_fg
        try:
            bq_pad = int(theme.get('blockquote_padding', 16))
        except (ValueError, TypeError):
            bq_pad = 16
        try:
            bq_space = int(theme.get('blockquote_spacing', 4))
        except (ValueError, TypeError):
            bq_space = 4
        bq_justify = theme.get('blockquote_justify', 'left')
        if bq_justify not in ('left', 'center', 'right'):
            bq_justify = 'left'

        tw.tag_configure(
            "blockquote",
            font=(bq_font, self._px(bq_size), *bq_style_parts),
            foreground=bq_fg,
            background=bq_bg,
            lmargin1=self._s(bq_pad),
            lmargin2=self._s(bq_pad + 16),
            rmargin=self._s(bq_pad),
            spacing1=self._s(bq_space),
            spacing3=self._s(bq_space),
            justify=bq_justify,
        )
        tw.tag_configure("quote_bar", foreground=bq_bar_fg, font=(bq_font, self._px(bq_size)))
        tw.tag_configure("list_item", spacing1=self._s(1), spacing3=self._s(3))
        for depth in range(4):
            first = self._s(16 + 22 * depth)
            tw.tag_configure(f"list_d{depth}", lmargin1=first, lmargin2=first + self._s(16))
        tw.tag_configure("link", foreground=link_fg, underline=True)
        # Anchor badge styling
        anc_bg = "#2e1065" if is_dark else "#ede9fe"
        anc_fg = "#c4b5fd" if is_dark else "#6d28d9"
        tw.tag_configure("anchor_badge", font=(font_family, self._px(font_size, 0.85), "bold"),
                         foreground=anc_fg, background=anc_bg)
        # Footnote and Math styles
        fn_bg = "#1e3a8a" if is_dark else "#dbeafe"
        fn_fg = "#93c5fd" if is_dark else "#1d4ed8"
        tw.tag_configure("footnote_ref", font=(font_family, self._px(font_size, 0.78), "bold"),
                         offset=self._s(4), foreground=fn_fg, background=fn_bg)
        tw.tag_configure("footnote_def", font=(font_family, self._px(font_size, 0.9)),
                         foreground=quote_fg, lmargin1=self._s(16), lmargin2=self._s(32),
                         spacing1=self._s(2), spacing3=self._s(2))
        tw.tag_configure("footnote_badge", font=(font_family, self._px(font_size, 0.9), "bold"),
                         foreground=link_fg)
        math_font = "Cambria Math" if os.name == "nt" else font_family
        math_fg = "#5eead4" if is_dark else "#0f766e"
        tw.tag_configure("math_inline", font=(math_font, self._px(font_size, 1.05), "italic"),
                         foreground=math_fg, background=inline_code_bg)
        tw.tag_configure("math_block", font=(math_font, self._px(font_size, 1.15)),
                         foreground=math_fg, background=quote_bg, justify="center",
                         lmargin1=self._s(24), rmargin=self._s(24),
                         spacing1=self._s(8), spacing3=self._s(8))
        flash_bg = "#854d0e" if is_dark else "#fef08a"
        flash_fg = "#fef9c3" if is_dark else "#1a1a1a"
        tw.tag_configure("flash_target", background=flash_bg, foreground=flash_fg)
        tw.tag_configure("hr", font=(font_family, -2), foreground=hr_fg, spacing1=0, spacing3=self._s(4))

        # Image alignment and caption styles
        tw.tag_configure("image_caption", font=(font_family, self._px(font_size, 0.85), "italic"), foreground=cap_fg,
                         spacing1=self._s(4), spacing3=self._s(10), justify="center")
        tw.tag_configure("image_center", justify="center")
        tw.tag_configure("image_left", justify="left")
        tw.tag_configure("image_right", justify="right")
        tw.tag_configure("image_placeholder", font=(font_family, self._px(font_size)), foreground=cap_fg,
                         background=quote_bg, lmargin1=self._s(24), spacing1=self._s(6), spacing3=self._s(6))

        # Paragraph spacing (scaled by active document line spacing 1.0 / 1.5 / 2.0)
        s1, s2, s3 = _calc_line_spacing_px(bpx, theme.get('line_spacing', 1.0))
        tw.tag_configure("paragraph", spacing1=s1, spacing2=s2, spacing3=s3)

        # Explicit paragraph/selection alignment overrides
        tw.tag_configure("align_left", justify="left")
        tw.tag_configure("align_center", justify="center")
        tw.tag_configure("align_right", justify="right")
        tw.tag_raise("align_left")
        tw.tag_raise("align_center")
        tw.tag_raise("align_right")

    def get_content(self):
        """Get the current content"""
        return self.content
    
    def apply_theme(self, theme):
        """Apply theme settings to the visual widget while preserving customization"""
        self.current_theme = theme
        bg = theme.get('visual_bg', '#ffffff')
        fg = theme.get('visual_fg', '#1a1a1a')
        font_family = theme.get('visual_font') or VISUAL_FONT or 'Segoe UI'
        font_size = theme.get('visual_font_size', 11)

        self.text_widget.config(
            bg=bg,
            fg=fg,
            font=(font_family, self._px(font_size)),
            insertbackground=fg,
        )
        self.page_view.set_colors(theme.get('desk_bg', '#d9dce1'), bg)
        self._update_tags_for_theme(theme)
        self._schedule_rerender()

    def _register_heading(self, text: str):
        """Register a heading as an internal jump mark and cyclic occurrence."""
        clean = text.strip()
        key = _normalize_anchor_key(clean)
        if key:
            mark_name = f"head_{len(self._heading_marks)}"
            self.text_widget.mark_set(mark_name, "end-1c")
            self.text_widget.mark_gravity(mark_name, tk.LEFT)
            self._heading_marks[key] = mark_name
            occ_list = self._anchor_occurrence_marks.setdefault(key, [])
            occ_mark = f"occ_h_{len(self._heading_marks)}_{len(occ_list)}"
            self.text_widget.mark_set(occ_mark, "end-1c")
            self.text_widget.mark_gravity(occ_mark, tk.LEFT)
            occ_list.append(occ_mark)

    def _cycle_anchor_occurrence(self, key: str, raw_label: str = "", from_mark: str = "", reverse: bool = False):
        """Cycle forward or backward through all visual occurrences of a reference/anchor."""
        tw = self.text_widget
        marks = self._anchor_occurrence_marks.get(key, [])
        if len(marks) > 1 and from_mark in marks:
            try:
                curr_idx = tw.index("@0,0")
                if not self._nav_history or self._nav_history[-1] != curr_idx:
                    self._nav_history.append(curr_idx)
                    if len(self._nav_history) > 50:
                        self._nav_history.pop(0)
            except Exception:
                pass
            idx = marks.index(from_mark)
            next_idx = (idx - 1) % len(marks) if reverse else (idx + 1) % len(marks)
            target_mark = marks[next_idx]
            if target_mark in tw.mark_names():
                tw.see(target_mark)
                self._flash_target(target_mark)
                notepad = self._get_notepad()
                if notepad and hasattr(notepad, '_set_status'):
                    disp = raw_label or key
                    notepad._set_status(
                        f"[@{disp}] — occurrence {next_idx + 1} of {len(marks)}  (Click: next | Shift+Click: prev | Alt+Left: return)"
                    )
                return
        elif len(marks) == 1 and from_mark in marks:
            self._flash_target(from_mark)
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                disp = raw_label or key
                notepad._set_status(f"[@{disp}] — only 1 occurrence in document")
            return
        self._jump_to_anchor(key, raw_label)

    def _cycle_footnote_occurrence(self, fn_id: str, from_mark: str = "", reverse: bool = False):
        """Cycle forward or backward through all footnote citations and definition in visual mode."""
        self._hide_footnote_tooltip()
        tw = self.text_widget
        marks = self._footnote_occurrence_marks.get(fn_id.lower(), [])
        if len(marks) > 1 and from_mark in marks:
            try:
                curr_idx = tw.index("@0,0")
                if not self._nav_history or self._nav_history[-1] != curr_idx:
                    self._nav_history.append(curr_idx)
                    if len(self._nav_history) > 50:
                        self._nav_history.pop(0)
            except Exception:
                pass
            idx = marks.index(from_mark)
            next_idx = (idx - 1) % len(marks) if reverse else (idx + 1) % len(marks)
            target_mark = marks[next_idx]
            if target_mark in tw.mark_names():
                tw.see(target_mark)
                self._flash_target(target_mark)
                notepad = self._get_notepad()
                if notepad and hasattr(notepad, '_set_status'):
                    notepad._set_status(
                        f"Footnote [^{fn_id}] — occurrence {next_idx + 1} of {len(marks)}  (Click: next | Shift+Click: prev | Alt+Left: return)"
                    )
                return
        self._jump_to_footnote_def(fn_id)

    def _jump_to_anchor(self, key: str, label: str = ""):
        """Jump smoothly to an anchor or heading target mark."""
        tw = self.text_widget
        target_mark = None
        if key in self._anchor_marks:
            target_mark = self._anchor_marks[key]
        elif key in self._heading_marks:
            target_mark = self._heading_marks[key]
        elif self._anchor_occurrence_marks.get(key):
            target_mark = self._anchor_occurrence_marks[key][0]
        else:
            # Fallback: check without non-alphanumeric chars
            slug = re.sub(r'[^a-z0-9]', '', key)
            for k, m in self._anchor_marks.items():
                if re.sub(r'[^a-z0-9]', '', k) == slug:
                    target_mark = m
                    break
            if not target_mark:
                for k, m in self._heading_marks.items():
                    if re.sub(r'[^a-z0-9]', '', k) == slug:
                        target_mark = m
                        break
        
        if target_mark and target_mark in tw.mark_names():
            try:
                curr_idx = tw.index("@0,0")
                if not self._nav_history or self._nav_history[-1] != curr_idx:
                    self._nav_history.append(curr_idx)
                    if len(self._nav_history) > 50:
                        self._nav_history.pop(0)
            except Exception:
                pass
            
            tw.see(target_mark)
            self._flash_target(target_mark)
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                notepad._set_status(f"Jumped to [@{label}]  (Alt+Left to return)")
        else:
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                notepad._set_status(f"Reference '[@{label}]' not found in document")

    def _show_footnote_tooltip(self, event, fn_id: str):
        """Display a hover tooltip previewing the footnote definition text."""
        self.text_widget.config(cursor="hand2")
        self._hide_footnote_tooltip()
        fn_body = self._footnotes.get(fn_id, f"(Footnote [^{fn_id}] not yet defined)")
        try:
            self._fn_tooltip = tk.Toplevel(self)
            self._fn_tooltip.wm_overrideredirect(True)
            self._fn_tooltip.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 16}")
            is_dark = self._is_dark((self.current_theme or {}).get('visual_bg', '#ffffff'))
            bg = "#1e293b" if is_dark else "#0f172a"
            fg = "#f8fafc"
            lbl = tk.Label(
                self._fn_tooltip,
                text=f"[^{fn_id}]: {fn_body}",
                justify=tk.LEFT,
                wraplength=360,
                background=bg,
                foreground=fg,
                relief=tk.SOLID,
                borderwidth=1,
                font=(SANS_FONT, 9),
                padx=8,
                pady=5,
            )
            lbl.pack()
        except Exception:
            self._fn_tooltip = None

    def _hide_footnote_tooltip(self):
        """Hide any active footnote tooltip."""
        self.text_widget.config(cursor="")
        if self._fn_tooltip is not None:
            try:
                self._fn_tooltip.destroy()
            except Exception:
                pass
            self._fn_tooltip = None

    def _jump_to_footnote_def(self, fn_id: str):
        """Jump from an inline footnote badge [^id] to its definition."""
        self._hide_footnote_tooltip()
        tw = self.text_widget
        mark = self._footnote_def_marks.get(fn_id)
        if mark and mark in tw.mark_names():
            try:
                curr_idx = tw.index("@0,0")
                if not self._nav_history or self._nav_history[-1] != curr_idx:
                    self._nav_history.append(curr_idx)
            except Exception:
                pass
            tw.see(mark)
            self._flash_target(mark)
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                notepad._set_status(f"Jumped to footnote [^{fn_id}]  (Click ↩ or Alt+Left to return)")
        else:
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                notepad._set_status(f"Footnote definition '[^{fn_id}]:' not found")

    def _jump_to_footnote_ref(self, fn_id: str):
        """Jump from a footnote definition back to its inline citation."""
        tw = self.text_widget
        mark = self._footnote_ref_marks.get(fn_id)
        if mark and mark in tw.mark_names():
            tw.see(mark)
            self._flash_target(mark)
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                notepad._set_status(f"Returned to citation [^{fn_id}]")

    def _flash_target(self, mark_name: str):
        """Briefly highlight the target anchor/line for visual confirmation."""
        tw = self.text_widget
        try:
            line_start = tw.index(f"{mark_name} linestart")
            line_end = tw.index(f"{mark_name} lineend+1c")
            tw.tag_add("flash_target", line_start, line_end)
            tw.tag_raise("flash_target")
            self.after(1200, lambda w=tw: w.winfo_exists() and w.tag_remove("flash_target", "1.0", tk.END))
        except tk.TclError:
            pass

    def cleanup(self):
        """Cancel pending jobs, close tooltips, and clear image caches."""
        for attr in ('_render_job', '_rerender_job'):
            job = getattr(self, attr, None)
            if job:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)
        try:
            self._hide_footnote_tooltip()
        except Exception:
            pass
        try:
            self.embedded_images.clear()
            self.image_handler.clear_caches()
        except Exception:
            pass

    def _open_external_link(self, url: str):
        """Open an external web URL or mailto link if validated by urlparse."""
        from urllib.parse import urlparse
        if not url or not isinstance(url, str):
            return
        u = url.strip()
        try:
            parsed = urlparse(u)
            scheme = (parsed.scheme or '').lower()
            if (scheme in ('http', 'https') and parsed.netloc) or (scheme == 'mailto' and (parsed.path or parsed.netloc)):
                webbrowser.open(u)
        except Exception:
            pass

    def _copy_anchor_ref(self, label: str):
        """Copy the reference shorthand [@label] to clipboard on anchor badge click."""
        try:
            ref_text = f"[@{label}]"
            self.clipboard_clear()
            self.clipboard_append(ref_text)
            notepad = self._get_notepad()
            if notepad and hasattr(notepad, '_set_status'):
                notepad._set_status(f"Copied '{ref_text}' to clipboard")
        except Exception:
            pass

    def navigate_back(self):
        """Navigate back to the previous jump location (Alt+Left)."""
        if self._nav_history:
            prev_idx = self._nav_history.pop()
            try:
                self.text_widget.see(prev_idx)
                notepad = self._get_notepad()
                if notepad and hasattr(notepad, '_set_status'):
                    notepad._set_status("Returned to previous location")
                return "break"
            except Exception:
                pass
        return None

    def _get_notepad(self):
        """Find the top-level MarkdownNotepad instance if available."""
        top = self.winfo_toplevel()
        return top if hasattr(top, '_set_status') else None


class DocumentTab(ttk.Frame):
    """
    Represents a single document tab with its own editor state.
    Encapsulates the source editor, visual viewer, and document state.
    Inherits from ttk.Frame so it can be added directly to a Notebook.
    """
    
    def __init__(self, parent, theme, on_modified_callback=None, on_content_change=None):
        super().__init__(parent)
        self.theme = theme
        self.on_modified = on_modified_callback
        self.on_content_change_callback = on_content_change
        
        # Document state
        self.tab_type = "document"
        self.file_path = None
        self.source_file_path = None
        self.is_modified = False
        self.current_mode = "visual"
        self.word_wrap = True
        self.zoom = 1.0
        self.snapshots = []
        self._embedded_windows = []
        self._updating_from_widget = False
        self._last_active_line = None
        self._target_counts = {}
        self._nav_history = []
        self._color_tags = set()
        self._style_tags = set()
        self._style_tags_configured = set()
        self.on_page_bar_action = None
        self._page_bar_visible = False
        
        desk_bg = theme.get('desk_bg', '#d9dce1')
        
        # Source mode editor (a Text on a Word-style page)
        self.source_frame = ttk.Frame(self)
        self._build_page_bar(theme)
        self.source_page = PageView(self.source_frame, desk_bg=desk_bg, page_bg=theme['source_bg'],
                                    max_margin_in=0.75)
        self.source_editor = tk.Text(
            self.source_page.sheet,
            wrap=tk.WORD,
            font=self._source_font(),
            undo=True,
            exportselection=False,
            padx=15,
            pady=12,
            bg=theme.get('visual_bg', '#ffffff'),
            fg=theme.get('visual_fg', '#1a1a1a'),
            insertbackground=theme.get('visual_fg', '#1a1a1a'),
            insertwidth=2,
            selectbackground="#b3d9ff",
            selectforeground="#000000",
            inactiveselectbackground="#b3d9ff",
            spacing1=2,
            spacing2=3,
            spacing3=6,
        )
        self.source_page.attach_text(self.source_editor)
        self._resize_embed_job = None
        self._active_desk_bg = desk_bg
        self._has_mixed_orientations = False
        self._active_pages_info = None
        self.source_page.on_resized = self._on_source_page_resized
        self.source_page.pack(fill=tk.BOTH, expand=True)
        self._setup_syntax_tags()
        self.source_frame.pack(fill=tk.BOTH, expand=True)
        
        # Visual mode viewer (retained for backward compatibility and image handler)
        self.visual_frame = ttk.Frame(self)
        self.visual_viewer = MarkdownVisualWidget(
            self.visual_frame,
            base_path=os.getcwd(),
            on_content_change=self._on_visual_edit
        )
        self.visual_viewer.pack(fill=tk.BOTH, expand=True)
        self.visual_viewer.apply_theme(theme)
        self.apply_page_settings()
        
        # Setup modification tracking, Ctrl+Click navigation, autocomplete, active line elision, and table Tab navigation
        self._ac_job = None
        self._ac_popup = None
        self._ac_listbox = None
        self._ac_items = []
        self.source_editor.bind("<<Modified>>", self._on_text_modified)
        self.source_editor.bind("<Control-Button-1>", self._on_source_ctrl_click)
        self.source_editor.bind("<Control-Shift-Button-1>", self._on_source_ctrl_click)
        self.source_editor.bind("<KeyRelease>", self._on_autocomplete_key_release, add='+')
        self.source_editor.bind("<KeyRelease>", self._update_active_line_elision, add='+')
        self.source_editor.bind("<ButtonRelease-1>", self._update_active_line_elision, add='+')
        self.source_editor.bind("<Down>", self._on_ac_down)
        self.source_editor.bind("<Up>", self._on_ac_up)
        self.source_editor.bind("<Return>", self._on_ac_return)
        self.source_editor.bind("<Escape>", self._on_ac_escape)
        self.source_editor.bind("<Button-1>", lambda e: self._close_autocomplete(), add='+')
        self.source_editor.bind("<FocusOut>", lambda e: self.after(150, self._check_ac_focus), add='+')
        self.source_editor.bind("<Tab>", self._on_source_tab)
        self.source_editor.bind("<Shift-Tab>", self._on_source_shift_tab)
        try:
            self.source_editor.bind("<ISO_Left_Tab>", self._on_source_shift_tab)
        except tk.TclError:
            pass
        self.source_editor.bind("<BackSpace>", self._on_visual_backspace)
        self.source_editor.bind("<Delete>", self._on_visual_delete)
        self._last_embedded_sig = None
        self._mini_toolbar = FloatingMiniToolbar(self)

    def _get_notepad(self):
        """Find the top-level MarkdownNotepad instance if available."""
        top = self.winfo_toplevel()
        return top if hasattr(top, '_set_status') else None

    # --- page / zoom -----------------------------------------------------------

    def _build_page_bar(self, theme: dict):
        """Create compact collapsible page-context bar packed above source_page when paginated."""
        bar_bg = theme.get('ribbon_bg', '#f3effa')
        dark = _is_dark_color(bar_bg)
        fg = '#f3e8ff' if dark else '#1e1b4b'
        muted = '#cbd5e1' if dark else '#475569'
        btn_bg = '#3b2459' if dark else '#ede9fe'
        btn_fg = '#f3e8ff' if dark else '#4c1d95'

        self.page_bar = tk.Frame(self.source_frame, bg=bar_bg, height=28, bd=0, highlightthickness=0)
        self._page_bar_sep = tk.Frame(self.page_bar, bg=_shade_color(bar_bg, -0.15), height=1)
        self._page_bar_sep.pack(side=tk.BOTTOM, fill=tk.X)

        self._page_bar_type_lbl = tk.Label(
            self.page_bar, text="Continuous Scroll", bg=bar_bg, fg=fg,
            font=(SANS_FONT or 'Segoe UI', 8, 'bold'), padx=8, pady=3,
        )
        self._page_bar_type_lbl.pack(side=tk.LEFT)

        self._page_bar_num_lbl = tk.Label(
            self.page_bar, text="Page 1 of 1", bg=bar_bg, fg=muted,
            font=(SANS_FONT or 'Segoe UI', 8), padx=6, pady=3,
        )
        self._page_bar_num_lbl.pack(side=tk.LEFT)

        self._page_bar_size_lbl = tk.Label(
            self.page_bar, text="Letter", bg=bar_bg, fg=muted,
            font=(SANS_FONT or 'Segoe UI', 8), padx=4, pady=3,
        )
        self._page_bar_size_lbl.pack(side=tk.LEFT)

        self._page_bar_orient_btn = tk.Button(
            self.page_bar, text="Portrait", bg=btn_bg, fg=btn_fg,
            activebackground=_shade_color(btn_bg, -0.08), activeforeground=btn_fg,
            relief=tk.FLAT, bd=0, padx=7, pady=1, cursor="hand2", takefocus=0,
            font=(SANS_FONT or 'Segoe UI', 8),
            command=lambda: self._dispatch_page_bar_action('toggle_orientation'),
        )
        self._page_bar_orient_btn.pack(side=tk.LEFT, padx=4, pady=2)
        ToolTip(self._page_bar_orient_btn, "Toggle current page orientation between Portrait and Landscape.")

        self._page_bar_pages_btn = tk.Button(
            self.page_bar, text="◧ Pages", bg=btn_bg, fg=btn_fg,
            activebackground=_shade_color(btn_bg, -0.08), activeforeground=btn_fg,
            relief=tk.FLAT, bd=0, padx=7, pady=1, cursor="hand2", takefocus=0,
            font=(SANS_FONT or 'Segoe UI', 8),
            command=lambda: self._dispatch_page_bar_action('toggle_pages_drawer'),
        )
        self._page_bar_pages_btn.pack(side=tk.RIGHT, padx=(2, 6), pady=2)
        ToolTip(self._page_bar_pages_btn, "Toggle the Page Preview Navigator sidebar (Ctrl+Shift+G).")

        self._page_bar_break_btn = tk.Button(
            self.page_bar, text="+ Break", bg=btn_bg, fg=btn_fg,
            activebackground=_shade_color(btn_bg, -0.08), activeforeground=btn_fg,
            relief=tk.FLAT, bd=0, padx=7, pady=1, cursor="hand2", takefocus=0,
            font=(SANS_FONT or 'Segoe UI', 8),
            command=lambda: self._dispatch_page_bar_action('insert_break'),
        )
        self._page_bar_break_btn.pack(side=tk.RIGHT, padx=2, pady=2)
        ToolTip(self._page_bar_break_btn, "Insert an explicit page break at cursor (Ctrl+Enter).")

    def _style_page_bar(self, theme: dict):
        if not hasattr(self, 'page_bar'):
            return
        bar_bg = theme.get('ribbon_bg', '#f3effa')
        dark = _is_dark_color(bar_bg)
        fg = '#f3e8ff' if dark else '#1e1b4b'
        muted = '#cbd5e1' if dark else '#475569'
        btn_bg = '#3b2459' if dark else '#ede9fe'
        btn_fg = '#f3e8ff' if dark else '#4c1d95'
        try:
            self.page_bar.config(bg=bar_bg)
            self._page_bar_sep.config(bg=_shade_color(bar_bg, -0.15))
            self._page_bar_type_lbl.config(bg=bar_bg, fg=fg)
            self._page_bar_num_lbl.config(bg=bar_bg, fg=muted)
            self._page_bar_size_lbl.config(bg=bar_bg, fg=muted)
            for b in (self._page_bar_orient_btn, self._page_bar_pages_btn, self._page_bar_break_btn):
                b.config(bg=btn_bg, fg=btn_fg, activebackground=_shade_color(btn_bg, -0.08), activeforeground=btn_fg)
        except Exception:
            pass

    def _dispatch_page_bar_action(self, action: str, arg: Any = None):
        if self.on_page_bar_action:
            self.on_page_bar_action(action, arg)
            return
        top = self._get_notepad()
        if not top:
            return
        if action == 'toggle_orientation':
            top.set_current_page_orientation(None)
        elif action == 'insert_break':
            top.insert_page_break()
        elif action == 'toggle_pages_drawer':
            top._toggle_page_nav_panel()

    def update_page_bar(self, page_info: Dict[str, Any], active_page_num: int):
        """Show or hide the compact page bar and sync its labels with parsed page metadata."""
        if not hasattr(self, 'page_bar'):
            return
        layout = page_info.get('layout', {})
        pages = page_info.get('pages', [])
        total_pages = max(1, len(pages))
        show = bool(layout.get('paginated') or total_pages > 1 or layout.get('type', 'continuous') != 'continuous')

        if show:
            t_id = layout.get('type', 'continuous')
            t_label = ARTICLE_TYPES.get(t_id, {}).get('label', t_id.title())
            active_page = next((p for p in pages if p['page_num'] == active_page_num), pages[0] if pages else {})
            ori = active_page.get('orientation', layout.get('orientation', 'portrait'))
            psize = active_page.get('page_size', layout.get('page_size', 'Letter'))
            self._page_bar_type_lbl.config(text=t_label)
            self._page_bar_num_lbl.config(text=f"Page {active_page_num} of {total_pages}")
            self._page_bar_size_lbl.config(text=psize)
            self._page_bar_orient_btn.config(text="Landscape" if ori == 'landscape' else "Portrait")
            if not self._page_bar_visible:
                self.page_bar.pack(side=tk.TOP, fill=tk.X, before=self.source_page)
                self._page_bar_visible = True
        else:
            if self._page_bar_visible:
                self.page_bar.pack_forget()
                self._page_bar_visible = False

    def _source_font(self):
        """Source editor font as (family, -pixels) for the current zoom."""
        family = self.theme.get('source_font') or MONO_FONT
        size = self.theme.get('source_font_size', 11)
        px = max(4, round(size * self.source_page.dpi() / 72.0 * self.zoom))
        return (family, -px)

    def apply_page_settings(self):
        """Push page size / margin / layout preferences from the theme (and doc-layout header) to both pages."""
        size = self.theme.get('page_size', 'Letter')
        margin = self.theme.get('page_margin', 'Normal')
        layout = bool(self.theme.get('page_layout', True))
        orientation = getattr(self.source_page, 'orientation', 'portrait')
        if hasattr(self, 'source_editor'):
            try:
                content = self.source_editor.get("1.0", "end-1c").replace("\ufffc", "")
                info = parse_document_pages(content, default_page_size=size, default_margin=margin)
                hdr = info['layout']
                if hdr.get('has_header'):
                    size = hdr['page_size']
                    margin = hdr['margin']
                if any(p['orientation'] == 'landscape' for p in info['pages']):
                    orientation = 'landscape'
                elif info['pages']:
                    orientation = hdr['orientation']
            except Exception:
                pass
        self.source_page.set_page(size=size, margin=margin, enabled=layout and self.word_wrap, orientation=orientation)
        self.visual_viewer.set_page(size=size, margin=margin, enabled=layout, orientation=orientation)

    def _on_source_page_resized(self):
        """Debounced handler fired when source_page width/orientation changes."""
        if getattr(self, '_resize_embed_job', None):
            try:
                self.after_cancel(self._resize_embed_job)
            except Exception:
                pass
            self._resize_embed_job = None

        def _run():
            self._resize_embed_job = None
            if self.current_mode == "visual" and not getattr(self, '_updating_from_widget', False):
                self._apply_page_orientation_tags()
                self._render_embedded_blocks()

        try:
            self._resize_embed_job = self.after(60, _run)
        except Exception:
            pass

    def _compute_page_widths(self, page_size: str, has_mixed: bool) -> Tuple[int, int, int]:
        """Return (full_w, portrait_w, inset_px) for the active sheet width and mixed-orientation state."""
        full_w = max(240, int(getattr(self.source_page, 'content_width', 600)))
        if not has_mixed:
            return (full_w, full_w, 0)
        w_in, h_in = PageView.PAGE_DIMENSIONS.get(page_size, (8.5, 11.0))
        ratio = min(w_in, h_in) / max(w_in, h_in)
        portrait_w = max(220, int(round(full_w * ratio)))
        inset_px = max(24, (full_w - portrait_w) // 2)
        return (full_w, portrait_w, inset_px)

    def _apply_page_orientation_tags(self, page_info: Optional[Dict[str, Any]] = None):
        """Apply simultaneous Portrait sheet insets over a Landscape-wide Text canvas when mixed."""
        if not hasattr(self, 'source_editor'):
            return
        editor = self.source_editor
        for tag in ('page_portrait_inset', 'page_portrait_bq', 'page_portrait_code'):
            editor.tag_remove(tag, '1.0', tk.END)
        if self.current_mode != 'visual':
            return

        if page_info is None:
            content = editor.get("1.0", "end-1c").replace("\ufffc", "")
            page_info = parse_document_pages(
                content,
                default_page_size=self.theme.get('page_size', 'Letter'),
                default_margin=self.theme.get('page_margin', 'Normal'),
            )
        pages = page_info.get('pages', [])
        layout = page_info.get('layout', {})
        has_landscape = any(p['orientation'] == 'landscape' for p in pages)
        has_portrait = any(p['orientation'] == 'portrait' for p in pages)
        if not (has_landscape and has_portrait):
            return

        _, _, inset_px = self._compute_page_widths(layout.get('page_size', 'Letter'), True)
        desk_bg = getattr(self, '_active_desk_bg', None) or self.theme.get('desk_bg', '#dcd6e8')
        k96 = self.source_page.dpi() / 96.0 * self.zoom
        try:
            bq_pad = int(self.theme.get('blockquote_padding', 16))
        except (ValueError, TypeError):
            bq_pad = 16
        bq_l1 = int(max(12, bq_pad) * k96)
        bq_l2 = int(max(20, bq_pad + 12) * k96)
        bq_r = int(max(12, bq_pad) * k96)
        code_m = int(20 * k96)

        editor.tag_configure(
            'page_portrait_inset',
            lmargin1=inset_px, lmargin2=inset_px, rmargin=inset_px,
            lmargincolor=desk_bg, rmargincolor=desk_bg,
        )
        editor.tag_configure(
            'page_portrait_bq',
            lmargin1=inset_px + bq_l1, lmargin2=inset_px + bq_l2, rmargin=inset_px + bq_r,
            lmargincolor=desk_bg, rmargincolor=desk_bg,
        )
        editor.tag_configure(
            'page_portrait_code',
            lmargin1=inset_px + code_m, lmargin2=inset_px + code_m, rmargin=inset_px + code_m,
            lmargincolor=desk_bg, rmargincolor=desk_bg,
        )

        # Z-order: page_portrait_inset above base text & below syn_blockquote/syn_code_block;
        # page_portrait_bq and page_portrait_code above syn_blockquote/syn_code_block; find/sel highest.
        editor.tag_raise('page_portrait_inset')
        for btag in ('syn_blockquote', 'syn_code_block'):
            try:
                editor.tag_raise(btag, 'page_portrait_inset')
            except tk.TclError:
                pass
        for otag in ('page_portrait_bq', 'page_portrait_code'):
            editor.tag_raise(otag)
        for htag in ('find_match', 'find_active', 'sel'):
            try:
                editor.tag_raise(htag)
            except tk.TclError:
                pass

        total_lines = int(editor.index('end-1c').split('.')[0])
        has_line1_header = bool(total_lines >= 1 and _DOC_LAYOUT_RE.match(editor.get("1.0", "1.end")))
        for p in pages:
            if p.get('orientation') != 'portrait':
                continue
            s_ln = max(1, int(p.get('start_line', 1)))
            e_ln = min(total_lines, int(p.get('end_line', 0)))
            if s_ln > e_ln:
                continue
            b_ln = p.get('break_line')
            for ln in range(s_ln, e_ln + 1):
                if b_ln is not None and ln == b_ln:
                    continue
                if ln == 1 and has_line1_header:
                    continue
                rng_start = f"{ln}.0"
                rng_end = f"{ln + 1}.0" if ln < total_lines else f"{ln}.end"
                editor.tag_add('page_portrait_inset', rng_start, rng_end)
                if editor.tag_nextrange('syn_blockquote', f"{ln}.0", f"{ln}.end"):
                    editor.tag_add('page_portrait_bq', rng_start, rng_end)
                if editor.tag_nextrange('syn_code_block', f"{ln}.0", f"{ln}.end"):
                    editor.tag_add('page_portrait_code', rng_start, rng_end)

    def set_wrap(self, word_wrap):
        """Word wrap on/off for the source editor (off = full-width page + horizontal scrollbar)."""
        self.word_wrap = word_wrap
        self.source_editor.config(wrap=tk.WORD if word_wrap else tk.NONE)
        self.source_page.set_hscroll(not word_wrap)
        self.apply_page_settings()

    def set_zoom(self, zoom):
        """Apply a zoom factor (1.0 = 100%) to both the source page and the visual page."""
        self.zoom = zoom
        self.source_page.set_zoom(zoom)
        if self.current_mode == "visual":
            v_font = self.theme.get('visual_font') or VISUAL_FONT or SANS_FONT or 'Segoe UI'
            v_sz = self.theme.get('visual_font_size', 11)
            px = max(4, round(v_sz * self.source_page.dpi() / 72.0 * self.zoom))
            s1, s2, s3 = _calc_line_spacing_px(px, self.theme.get('line_spacing', 1.0))
            self.source_editor.config(font=(v_font, -px), spacing1=s1, spacing2=s2, spacing3=s3)
        else:
            self.source_editor.config(font=self._source_font())
        self._setup_syntax_tags()
        self._apply_syntax_highlighting()
        self.visual_viewer.set_zoom(zoom)

    def apply_desk_color(self, desk_bg):
        self._active_desk_bg = desk_bg
        self.source_page.set_colors(desk_bg, self.theme['source_bg'])
        self.visual_viewer.page_view.set_colors(desk_bg, self.theme.get('visual_bg', '#ffffff'))
        self._apply_page_orientation_tags()
    
    def _on_text_modified(self, event=None):
        """Handle text modification"""
        if getattr(self, '_updating_from_widget', False):
            self.source_editor.edit_modified(False)
            return
        if self.source_editor.edit_modified():
            self.is_modified = True
            self.source_editor.edit_modified(False)
            if self.on_modified:
                self.on_modified()
    
    def clear_embedded_widgets(self):
        """Remove any embedded visual table/figure widgets from source_editor without polluting undo stack."""
        if not getattr(self, '_embedded_windows', None):
            try:
                self.source_editor.tag_remove("syn_block_elide", "1.0", tk.END)
            except tk.TclError:
                pass
            self._last_embedded_sig = None
            return
        prev_undo = self.source_editor.cget('undo')
        self.source_editor.config(undo=False)
        try:
            for win in list(self._embedded_windows):
                try:
                    idx = self.source_editor.index(str(win))
                    self.source_editor.delete(idx)
                except tk.TclError:
                    pass
                try:
                    win.destroy()
                except Exception:
                    pass
            self._embedded_windows.clear()
            self._last_embedded_sig = None
            try:
                self.source_editor.tag_remove("syn_block_elide", "1.0", tk.END)
            except tk.TclError:
                pass
        finally:
            self.source_editor.config(undo=prev_undo)

    def cleanup(self):
        """Cancel pending timers, hide floating popups/toolbars, and release embedded resources."""
        if getattr(self, '_resize_embed_job', None):
            try:
                self.after_cancel(self._resize_embed_job)
            except Exception:
                pass
            self._resize_embed_job = None
        if getattr(self, '_ac_job', None):
            try:
                self.after_cancel(self._ac_job)
            except Exception:
                pass
            self._ac_job = None
        try:
            self._close_autocomplete()
        except Exception:
            pass
        if getattr(self, '_mini_toolbar', None):
            try:
                self._mini_toolbar.hide()
            except Exception:
                pass
        try:
            self.clear_embedded_widgets()
        except Exception:
            pass
        if getattr(self, 'visual_viewer', None) and hasattr(self.visual_viewer, 'cleanup'):
            try:
                self.visual_viewer.cleanup()
            except Exception:
                pass

    def _on_embedded_block_edit(self, old_text, new_text, target_line: Optional[int] = None):
        """Handle cell edits, structural changes, or figure edits from embedded widgets."""
        self._updating_from_widget = True
        try:
            pos = None
            if target_line is not None:
                try:
                    total = int(self.source_editor.index('end-1c').split('.')[0])
                    if 1 <= int(target_line) <= total:
                        found = self.source_editor.search(
                            old_text, f"{int(target_line)}.0", f"{int(target_line)}.end", elide=True
                        )
                        if found:
                            pos = found
                except Exception:
                    pos = None
            if not pos:
                pos = self.source_editor.search(old_text, "1.0", tk.END, elide=True)
            if pos:
                end_pos = f"{pos} + {len(old_text)}c"
                _atomic_text_replace(self.source_editor, pos, end_pos, new_text)
                new_end_pos = f"{pos} + {len(new_text)}c"
                self.source_editor.tag_add("syn_block_elide", pos, new_end_pos)
                self.is_modified = True
                if self.on_modified:
                    self.on_modified()
                if self.on_content_change_callback:
                    self.on_content_change_callback(self.get_content())
        finally:
            self._updating_from_widget = False

    def _delete_embedded_line_at(self, lineno: int, expected_raw: str, status_msg: str = ""):
        """Safely delete a single directive or HR line backing an embedded widget."""
        self._updating_from_widget = True
        try:
            self.clear_embedded_widgets()
            total = int(self.source_editor.index('end-1c').split('.')[0])
            exp_stripped = (expected_raw or '').strip()
            target_ln = None
            if 1 <= lineno <= total and self.source_editor.get(f"{lineno}.0", f"{lineno}.end").strip() == exp_stripped:
                target_ln = lineno
            else:
                for ln in range(1, total + 1):
                    if self.source_editor.get(f"{ln}.0", f"{ln}.end").strip() == exp_stripped:
                        target_ln = ln
                        break
            if target_ln is not None:
                if target_ln < total:
                    _atomic_text_replace(self.source_editor, f"{target_ln}.0", f"{target_ln + 1}.0", "")
                elif target_ln > 1:
                    _atomic_text_replace(self.source_editor, f"{target_ln - 1}.end", f"{target_ln}.end", "")
                else:
                    _atomic_text_replace(self.source_editor, "1.0", "1.end", "")
                self.is_modified = True
                if self.on_modified:
                    self.on_modified()
        finally:
            self._updating_from_widget = False
        self._apply_syntax_highlighting()
        top = self._get_notepad()
        if top:
            if status_msg:
                top._set_status(status_msg)
            if hasattr(top, '_sync_active_page_ui'):
                top._sync_active_page_ui(self)
            if hasattr(top, '_schedule_outline_update'):
                top._schedule_outline_update()

    def _convert_hr_line_to_pagebreak(self, lineno: int, expected_raw: str):
        """Convert an embedded horizontal rule line into a canonical <!-- pagebreak -->."""
        self._updating_from_widget = True
        try:
            self.clear_embedded_widgets()
            total = int(self.source_editor.index('end-1c').split('.')[0])
            exp_stripped = (expected_raw or '').strip()
            target_ln = None
            if 1 <= lineno <= total and self.source_editor.get(f"{lineno}.0", f"{lineno}.end").strip() == exp_stripped:
                target_ln = lineno
            else:
                for ln in range(1, total + 1):
                    if self.source_editor.get(f"{ln}.0", f"{ln}.end").strip() == exp_stripped:
                        target_ln = ln
                        break
            if target_ln is not None:
                _atomic_text_replace(self.source_editor, f"{target_ln}.0", f"{target_ln}.end", build_pagebreak_directive())
                self.is_modified = True
                if self.on_modified:
                    self.on_modified()
        finally:
            self._updating_from_widget = False
        self._apply_syntax_highlighting()
        top = self._get_notepad()
        if top:
            top._set_status("Converted horizontal rule to page break")
            if hasattr(top, '_sync_active_page_ui'):
                top._sync_active_page_ui(self)
            if hasattr(top, '_schedule_outline_update'):
                top._schedule_outline_update()

    def _request_toggle_page_orientation(self, page_num: int, cur_orientation: str):
        """Toggle orientation for *page_num* via parent MarkdownNotepad (or in-place fallback)."""
        top = self._get_notepad()
        if top and hasattr(top, 'set_current_page_orientation'):
            top.set_current_page_orientation(None, page_num=page_num)
            return
        new_ori = 'portrait' if str(cur_orientation).lower() == 'landscape' else 'landscape'
        self.clear_embedded_widgets()
        content = self.get_content()
        updated = set_page_orientation_in_content(
            content, page_num, new_ori,
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        _atomic_text_replace(self.source_editor, "1.0", tk.END, updated)
        self.is_modified = True
        if self.on_modified:
            self.on_modified()
        self._apply_syntax_highlighting()

    def _render_embedded_blocks(self):
        """Embed interactive VisualTableWidget, VisualFigureWidget, VisualPageBreakWidget, and VisualHorizontalRuleWidget in visual mode."""
        if self.current_mode != "visual" or getattr(self, '_updating_from_widget', False):
            return

        content = self.source_editor.get("1.0", tk.END)
        lines = content.split('\n')
        has_line2 = int(self.source_editor.index('end-1c').split('.')[0]) > 1
        dark = _is_dark_color(self.theme.get('visual_bg', '#ffffff'))
        font_family = self.theme.get('visual_font') or VISUAL_FONT or SANS_FONT
        font_size = self.theme.get('visual_font_size', 11)
        base_path = getattr(self.visual_viewer, 'base_path', None)
        desk_bg = getattr(self, '_active_desk_bg', None) or self.theme.get('desk_bg', '#dcd6e8')
        page_bg = self.theme.get('visual_bg', '#ffffff')

        pages_info = parse_document_pages(
            content.replace("\ufffc", ""),
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        layout_info = pages_info['layout']
        pages_list = pages_info['pages']
        has_landscape = any(p['orientation'] == 'landscape' for p in pages_list)
        has_portrait = any(p['orientation'] == 'portrait' for p in pages_list)
        has_mixed = has_landscape and has_portrait
        page_size = layout_info['page_size']
        full_w, portrait_w, inset_px = self._compute_page_widths(page_size, has_mixed)
        content_w = full_w
        layout_header_sig = (
            layout_info['type'],
            layout_info['page_size'],
            layout_info['margin'],
            layout_info['orientation'],
            layout_info['paginated'],
        )

        # Build candidate signature of blocks to render
        candidate_blocks = []
        in_tbl = False
        cur_tbl = []
        tbl_start = 0
        fence_state = None
        page_num = 1
        cur_orientation = layout_info['orientation']

        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if fence_state is None:
                mf = _FENCE_OPEN_RE.match(line)
                if mf:
                    if in_tbl:
                        if any(_is_md_table_sep_row(_split_md_table_row(tl)) for tl in cur_tbl):
                            candidate_blocks.append(('table', tbl_start, lineno - 1, tuple(cur_tbl), cur_orientation))
                        in_tbl = False
                        cur_tbl = []
                    fence_state = (mf.group(1)[0], len(mf.group(1)))
                    continue
            else:
                if _match_fence_close(line, fence_state[0], fence_state[1]):
                    fence_state = None
                continue

            if lineno == 1 and _DOC_LAYOUT_RE.match(line):
                if in_tbl:
                    if any(_is_md_table_sep_row(_split_md_table_row(tl)) for tl in cur_tbl):
                        candidate_blocks.append(('table', tbl_start, lineno - 1, tuple(cur_tbl), cur_orientation))
                    in_tbl = False
                    cur_tbl = []
                candidate_blocks.append(('doc_layout', lineno))
                continue

            pb = parse_pagebreak_directive(line)
            if pb is not None:
                if in_tbl:
                    if any(_is_md_table_sep_row(_split_md_table_row(tl)) for tl in cur_tbl):
                        candidate_blocks.append(('table', tbl_start, lineno - 1, tuple(cur_tbl), cur_orientation))
                    in_tbl = False
                    cur_tbl = []
                prev_page = page_num
                prev_orientation = cur_orientation
                page_num += 1
                cur_orientation = pb['orientation'] or layout_info['orientation']
                candidate_blocks.append(('pagebreak', lineno, prev_page, page_num, prev_orientation, cur_orientation, line))
                continue

            if stripped.startswith('|') and stripped.endswith('|'):
                if not in_tbl:
                    in_tbl = True
                    cur_tbl = [line]
                    tbl_start = lineno
                else:
                    cur_tbl.append(line)
            else:
                if in_tbl:
                    if any(_is_md_table_sep_row(_split_md_table_row(tl)) for tl in cur_tbl):
                        candidate_blocks.append(('table', tbl_start, lineno - 1, tuple(cur_tbl), cur_orientation))
                    in_tbl = False
                    cur_tbl = []

            if not in_tbl:
                if stripped in ('---', '***', '___'):
                    candidate_blocks.append(('hr', lineno, line, cur_orientation))
                    continue

                m_img = re.match(r'^\s*(!\[([^\]]*)\]\(([^)]+)\))\s*$', line)
                if m_img:
                    raw_match, alt_meta, img_path = m_img.group(1), m_img.group(2), m_img.group(3)
                    if img_path.startswith('data:image/'):
                        m_b64 = ImageHandler.BASE64_IMAGE_PATTERN.match(raw_match)
                        if m_b64 and self.visual_viewer.image_handler._validate_base64(m_b64.group(3)):
                            candidate_blocks.append(('image', lineno, raw_match, 'base64', m_b64.group(1), m_b64.group(2), m_b64.group(3), cur_orientation))
                    else:
                        candidate_blocks.append(('image', lineno, raw_match, 'file', alt_meta, img_path, '', cur_orientation))
                else:
                    m_html = re.match(r'^\s*(<img\s+[^>]*src=["\']([^"\']+)["\'][^>]*>)\s*$', line, re.IGNORECASE)
                    if m_html and not m_html.group(2).startswith('data:'):
                        candidate_blocks.append(('image', lineno, m_html.group(1), 'html', m_html.group(1), m_html.group(2), '', cur_orientation))

        if in_tbl and any(_is_md_table_sep_row(_split_md_table_row(tl)) for tl in cur_tbl):
            candidate_blocks.append(('table', tbl_start, len(lines), tuple(cur_tbl), cur_orientation))

        tbl_style_sig = tuple(sorted(_resolve_table_style(self.theme, dark).items()))
        new_sig = (
            tuple(candidate_blocks), dark, font_family, font_size,
            content_w, base_path, tbl_style_sig, desk_bg, page_size, layout_header_sig,
            has_mixed, inset_px,
        )
        if getattr(self, '_last_embedded_sig', None) == new_sig:
            for blk in candidate_blocks:
                if blk[0] == 'table':
                    _, s_line, e_line, _, _ = blk
                    self.source_editor.tag_add("syn_block_elide", f"{s_line}.1", f"{e_line}.end")
                elif blk[0] == 'doc_layout':
                    lineno = blk[1]
                    elide_end = '2.0' if (lineno == 1 and has_line2) else f"{lineno}.end"
                    self.source_editor.tag_add("syn_block_elide", f"{lineno}.0", elide_end)
                elif blk[0] in ('image', 'pagebreak', 'hr'):
                    lineno = blk[1]
                    self.source_editor.tag_add("syn_block_elide", f"{lineno}.1", f"{lineno}.end")
            return

        self._updating_from_widget = True
        was_modified = self.is_modified
        prev_undo = self.source_editor.cget('undo')
        self.source_editor.config(undo=False)
        try:
            self.clear_embedded_widgets()
            for blk in candidate_blocks:
                if blk[0] == 'doc_layout':
                    lineno = blk[1]
                    elide_end = '2.0' if (lineno == 1 and has_line2) else f"{lineno}.end"
                    self.source_editor.tag_add("syn_block_elide", f"{lineno}.0", elide_end)
                elif blk[0] == 'pagebreak':
                    _, lineno, prev_pg, next_pg, prev_ori, next_ori, raw_line = blk
                    self.source_editor.tag_add("syn_block_elide", f"{lineno}.0", f"{lineno}.end")
                    prev_w = portrait_w if (has_mixed and prev_ori == 'portrait') else full_w
                    next_w = portrait_w if (has_mixed and next_ori == 'portrait') else full_w
                    pb_widget = VisualPageBreakWidget(
                        self.source_editor,
                        prev_page=prev_pg,
                        next_page=next_pg,
                        page_size=page_size,
                        orientation=next_ori,
                        desk_bg=desk_bg,
                        page_bg=page_bg,
                        is_dark=dark,
                        content_width=full_w,
                        prev_orientation=prev_ori,
                        next_orientation=next_ori,
                        prev_width=prev_w,
                        next_width=next_w,
                        on_toggle_orientation=lambda p=next_pg, o=next_ori: self._request_toggle_page_orientation(p, o),
                        on_delete=lambda ln=lineno, raw=raw_line: self._delete_embedded_line_at(ln, raw, "Page break removed"),
                    )
                    self.source_editor.window_create(f"{lineno}.0", window=pb_widget)
                    self._embedded_windows.append(pb_widget)
                elif blk[0] == 'hr':
                    _, lineno, raw_line, blk_ori = blk
                    blk_content_w = portrait_w if (has_mixed and blk_ori == 'portrait') else full_w
                    self.source_editor.tag_add("syn_block_elide", f"{lineno}.0", f"{lineno}.end")
                    hr_widget = VisualHorizontalRuleWidget(
                        self.source_editor,
                        is_dark=dark,
                        content_width=blk_content_w,
                        page_bg=page_bg,
                        on_convert_to_pagebreak=lambda ln=lineno, raw=raw_line: self._convert_hr_line_to_pagebreak(ln, raw),
                        on_delete=lambda ln=lineno, raw=raw_line: self._delete_embedded_line_at(ln, raw, "Horizontal rule deleted"),
                    )
                    self.source_editor.window_create(f"{lineno}.0", window=hr_widget)
                    self._embedded_windows.append(hr_widget)
                elif blk[0] == 'table':
                    _, s_line, e_line, t_lines, blk_ori = blk
                    blk_content_w = portrait_w if (has_mixed and blk_ori == 'portrait') else full_w
                    self.source_editor.tag_add("syn_block_elide", f"{s_line}.0", f"{e_line}.end")
                    tbl_widget = VisualTableWidget(
                        self.source_editor,
                        on_change_callback=self._on_embedded_block_edit,
                        table_lines=list(t_lines),
                        is_dark=dark,
                        visual_font=font_family,
                        visual_font_size=font_size,
                        content_width=blk_content_w,
                        theme=self.theme
                    )
                    self.source_editor.window_create(f"{s_line}.0", window=tbl_widget)
                    self._embedded_windows.append(tbl_widget)
                elif blk[0] == 'image':
                    _, lineno, raw_match, kind, alt_or_tag, path_or_mime, b64_data, blk_ori = blk
                    blk_content_w = portrait_w if (has_mixed and blk_ori == 'portrait') else full_w
                    ih = self.visual_viewer.image_handler
                    if kind == 'base64':
                        img_info = ih._parse_extended_alt(alt_or_tag)
                        img_info.update({
                            'type': 'base64',
                            'mime': path_or_mime,
                            'data': b64_data,
                            'full_match': raw_match,
                        })
                    elif kind == 'html':
                        wm = ImageHandler.WIDTH_PATTERN.search(alt_or_tag)
                        hm = ImageHandler.HEIGHT_PATTERN.search(alt_or_tag)
                        am = re.search(r'alt\s*=\s*["\']([^"\']*)["\']', alt_or_tag, re.IGNORECASE)
                        alm = re.search(r'align\s*=\s*["\']?(left|center|right)["\']?', alt_or_tag, re.IGNORECASE)
                        cm = re.search(r'(?:caption|title)\s*=\s*["\']([^"\']*)["\']', alt_or_tag, re.IGNORECASE)
                        img_info = {
                            'alt': am.group(1) if am else '',
                            'width': int(wm.group(1)) if wm else None,
                            'height': int(hm.group(1)) if hm else None,
                            'align': alm.group(1).lower() if alm else 'center',
                            'caption': cm.group(1) if cm else None,
                            'type': 'file',
                            'path': path_or_mime,
                            'full_match': raw_match,
                            'is_html': True,
                        }
                    else:
                        img_info = ih._parse_extended_alt(alt_or_tag)
                        img_info.update({
                            'path': path_or_mime,
                            'type': 'file',
                            'full_match': raw_match,
                        })

                    self.source_editor.tag_add("syn_block_elide", f"{lineno}.0", f"{lineno}.end")
                    fig_widget = VisualFigureWidget(
                        self.source_editor,
                        on_change_callback=self._on_embedded_block_edit,
                        raw_match=raw_match,
                        img_info=img_info,
                        image_handler=ih,
                        is_dark=dark,
                        visual_font=font_family,
                        visual_font_size=font_size,
                        content_width=blk_content_w,
                        editor_line=lineno,
                    )
                    self.source_editor.window_create(f"{lineno}.0", window=fig_widget)
                    self._embedded_windows.append(fig_widget)
            self._last_embedded_sig = new_sig
        finally:
            self.source_editor.config(undo=prev_undo)
            self.is_modified = was_modified
            self.source_editor.edit_modified(False)
            self._updating_from_widget = False

    def _is_in_fenced_code_block(self, lineno: int) -> bool:
        """Return True if 1-based *lineno* is a fence line or inside a fenced ``` or ~~~ code block."""
        fence_state = None
        for ln in range(1, max(1, lineno) + 1):
            raw = self.source_editor.get(f"{ln}.0", f"{ln}.end")
            if fence_state is None:
                mf = _FENCE_OPEN_RE.match(raw)
                if mf:
                    if ln == lineno:
                        return True
                    fence_state = (mf.group(1)[0], len(mf.group(1)))
            else:
                if ln == lineno:
                    return True
                if _match_fence_close(raw, fence_state[0], fence_state[1]):
                    fence_state = None
        return fence_state is not None

    def _update_active_line_elision(self, event=None):
        """Reveal syn_delimiter on the active cursor line and elide it on other lines in visual mode."""
        if self.current_mode != "visual":
            return
        try:
            editor = self.source_editor
            curr_line = editor.index(tk.INSERT).split('.')[0]
            if curr_line == '1' and not editor.tag_ranges(tk.SEL):
                if _DOC_LAYOUT_RE.match(editor.get('1.0', '1.end')):
                    total_lines = int(editor.index('end-1c').split('.')[0])
                    if total_lines >= 2:
                        editor.mark_set(tk.INSERT, '2.0')
                        curr_line = '2'
            if getattr(self, '_last_active_line', None) != curr_line:
                old_line = getattr(self, '_last_active_line', None)
                self._last_active_line = curr_line
                if old_line:
                    old_num = int(old_line)
                    if not self._is_in_fenced_code_block(old_num):
                        line_start = f'{old_line}.0'
                        line_end = f'{old_line}.end'
                        line_text = self.source_editor.get(line_start, line_end)
                        m_al = _ALIGN_SINGLE_RE.match(line_text)
                        scan_text = m_al.group(3) if m_al else line_text
                        col_off = m_al.start(3) if m_al else 0

                        bq_m = re.match(r'^(>\s?)', scan_text)
                        if bq_m:
                            self.source_editor.tag_add('syn_delimiter', f'{old_line}.{col_off}', f'{old_line}.{col_off + len(bq_m.group(1))}')
                        for m in re.finditer(r'`([^`\n]+)`', scan_text):
                            self.source_editor.tag_add('syn_delimiter', f'{old_line}.{col_off + m.start()}', f'{old_line}.{col_off + m.start() + 1}')
                            self.source_editor.tag_add('syn_delimiter', f'{old_line}.{col_off + m.end() - 1}', f'{old_line}.{col_off + m.end()}')

                self.source_editor.tag_remove('syn_delimiter', f'{curr_line}.0', f'{curr_line}.end')
        except Exception:
            pass

    def switch_mode(self, mode, theme=None):
        """Switch between unified visual mode and raw source mode."""
        if mode == self.current_mode:
            return
        self.current_mode = mode
        if mode == "source":
            self.clear_embedded_widgets()
        if theme:
            self.apply_theme(theme)
        else:
            self.apply_theme(self.theme)

    def _on_visual_edit(self, old_or_new, new_text=None, rerender=False):
        """Handle visual editor changes: replaces old_text with new_text in canonical source."""
        if new_text is not None:
            old_text = old_or_new
            curr = self.source_editor.get("1.0", "end-1c")
            if old_text in curr:
                pos = self.source_editor.search(old_text, "1.0", tk.END, elide=True)
                if pos:
                    end_pos = f"{pos} + {len(old_text)}c"
                    _atomic_text_replace(self.source_editor, pos, end_pos, new_text)
                else:
                    updated = curr.replace(old_text, new_text, 1)
                    _atomic_text_replace(self.source_editor, "1.0", tk.END, updated)
                self.is_modified = True
                if self.on_modified:
                    self.on_modified()
        else:
            self.set_content(old_or_new)
            self.is_modified = True
            if self.on_modified:
                self.on_modified()
        if self.on_content_change_callback:
            self.on_content_change_callback(self.get_content())
        if rerender:
            self._apply_syntax_highlighting()

    def get_display_name(self):
        """Get display title for tab"""
        if self.file_path:
            return os.path.basename(self.file_path)
        if getattr(self, 'source_file_path', None):
            return os.path.basename(self.source_file_path)
        return "Untitled"

    def get_content(self):
        """Get canonical document content from source editor after flushing any active table edits."""
        for win in list(getattr(self, '_embedded_windows', [])):
            if hasattr(win, '_flush_all_cells'):
                try:
                    win._flush_all_cells()
                except Exception:
                    pass
        return self.source_editor.get("1.0", "end-1c").replace("\ufffc", "").rstrip()

    def set_content(self, content):
        """Set document content and refresh visual viewer if active"""
        self.clear_embedded_widgets()
        _atomic_text_replace(self.source_editor, "1.0", tk.END, content)
        self.source_editor.edit_modified(False)
        self.is_modified = False
        self._apply_syntax_highlighting()
        self.visual_viewer.set_content(content)

    def apply_theme(self, theme):
        """Apply theme to this tab"""
        self.theme = theme
        self._active_desk_bg = theme.get('desk_bg', '#d9dce1')
        is_visual = (self.current_mode == "visual")
        if is_visual:
            v_font = theme.get('visual_font') or VISUAL_FONT or SANS_FONT or 'Segoe UI'
            v_sz = theme.get('visual_font_size', 11)
            px = max(4, round(v_sz * self.source_page.dpi() / 72.0 * self.zoom))
            s1, s2, s3 = _calc_line_spacing_px(px, theme.get('line_spacing', 1.0))
            self.source_editor.config(
                bg=theme.get('visual_bg', '#ffffff'),
                fg=theme.get('visual_fg', '#1a1a1a'),
                insertbackground=theme.get('visual_fg', '#1a1a1a'),
                font=(v_font, -px),
                spacing1=s1,
                spacing2=s2,
                spacing3=s3,
            )
            self.source_page.set_colors(theme.get('desk_bg', '#d9dce1'), theme.get('visual_bg', '#ffffff'))
        else:
            self.source_editor.config(
                bg=theme['source_bg'],
                fg=theme['source_fg'],
                insertbackground=theme['source_fg'],
                font=self._source_font(),
                spacing1=1,
                spacing2=2,
                spacing3=2,
            )
            self.source_page.set_colors(theme.get('desk_bg', '#d9dce1'), theme['source_bg'])

        self._setup_syntax_tags()
        self._apply_syntax_highlighting()
        self.visual_viewer.apply_theme(theme)
        self._style_page_bar(theme)
        self.apply_page_settings()

    def _setup_syntax_tags(self):
        """Configure colour/font tags for visual or source mode syntax highlighting (zoom aware)."""
        is_visual = (self.current_mode == "visual")
        editor = self.source_editor

        if is_visual:
            sz = self.theme.get('visual_font_size', 11)
            font_family = self.theme.get('visual_font') or VISUAL_FONT or SANS_FONT or 'Segoe UI'
            bg_col = self.theme.get('visual_bg', '#ffffff')
            fg_col = self.theme.get('visual_fg', '#1a1a1a')
        else:
            sz = self.theme.get('source_font_size', 11)
            font_family = self.theme.get('source_font') or MONO_FONT
            bg_col = self.theme.get('source_bg', '#ffffff')
            fg_col = self.theme.get('source_fg', '#1a1a1a')

        dpi_k = self.source_page.dpi() / 72.0 * self.zoom
        def px(pt):
            return -max(4, round(pt * dpi_k))

        k96 = self.source_page.dpi() / 96.0 * self.zoom
        dark = _is_dark_color(bg_col)

        if dark:
            heads = ('#f8fafc', '#e2e8f0', '#cbd5e1', '#cbd5e1')
            bold_fg, italic_fg, link_fg, quote_fg, hr_fg = '#ff7b72', '#d2a8ff', '#79c0ff', '#9ca3af', '#6b7280'
            code_bg, code_fg = '#2d2f3a', '#f38ba8'
            hl_bg, hl_fg = '#713f12', '#fef9c3'
        else:
            heads = ('#2e1065', '#3b0764', '#4c1d95', '#5b21b6')
            bold_fg, italic_fg, link_fg, quote_fg, hr_fg = '#d73a49', '#6f42c1', '#6d28d9', '#6c757d', '#aaaaaa'
            code_bg, code_fg = '#f0f0f0', '#c7254e'
            hl_bg, hl_fg = '#fef08a', '#1a1a1a'

        # Delimiters, permanent formatting elision, and block elision tags
        editor.tag_configure('syn_delimiter', elide=is_visual, foreground='#94a3b8')
        editor.tag_configure('syn_fmt_elide', elide=is_visual, foreground='#94a3b8')
        editor.tag_configure('syn_block_elide', elide=is_visual)
        editor.tag_configure('syn_align_tag', elide=is_visual, foreground='#94a3b8')

        # 1. Block-level tags configured BEFORE inline/heading tags so inline formatting wins inside blocks
        b_font = font_family
        mono_font = self.theme.get('source_font') or MONO_FONT
        bq_font = self.theme.get('blockquote_font') or b_font
        bq_size_val = self.theme.get('blockquote_size')
        try:
            bq_sz = int(bq_size_val) if bq_size_val and int(bq_size_val) > 0 else sz
        except (ValueError, TypeError):
            bq_sz = sz
        bq_style = self.theme.get('blockquote_style', 'italic')
        bq_style_parts = tuple(bq_style.split()) if bq_style and bq_style != 'normal' else ()
        bq_fg = self.theme.get('blockquote_fg') or quote_fg
        bq_bg = self.theme.get('blockquote_bg') or ''
        try:
            bq_pad = int(self.theme.get('blockquote_padding', 16))
        except (ValueError, TypeError):
            bq_pad = 16
        bq_justify = self.theme.get('blockquote_justify', 'left')
        if bq_justify not in ('left', 'center', 'right'):
            bq_justify = 'left'
        bq_kwargs = {
            'font': (bq_font, px(bq_sz), *bq_style_parts),
            'foreground': bq_fg,
            'lmargin1': int(max(12, bq_pad) * k96),
            'lmargin2': int(max(20, bq_pad + 12) * k96),
            'rmargin': int(max(12, bq_pad) * k96),
            'justify': bq_justify,
            'spacing1': 4 if is_visual else 1,
            'spacing3': 4 if is_visual else 1,
        }
        if bq_bg:
            bq_kwargs['background'] = bq_bg
        editor.tag_configure('syn_blockquote', **bq_kwargs)
        editor.tag_configure('syn_code_block', font=(mono_font, px(sz * 0.95)), background='#282c34', foreground='#abb2bf',
                             lmargin1=int(20 * k96), lmargin2=int(20 * k96), rmargin=int(20 * k96),
                             spacing1=4, spacing3=4)
        editor.tag_configure('syn_list_marker', font=(b_font, px(sz), 'bold'), foreground=link_fg)
        editor.tag_configure('syn_hr', foreground=hr_fg)

        # Alignment tags raised after block tags
        editor.tag_configure('syn_align_left', justify='left')
        editor.tag_configure('syn_align_center', justify='center')
        editor.tag_configure('syn_align_right', justify='right')
        for _atag in ('syn_align_left', 'syn_align_center', 'syn_align_right'):
            editor.tag_raise(_atag)

        # 2. Heading tags (and bold-italic heading variants)
        h_font = font_family if is_visual else (self.theme.get('source_font') or MONO_FONT)
        h_specs = (
            ('syn_h1', 'syn_h1_italic', 10 if is_visual else 8, 8 if is_visual else 1, 4 if is_visual else 1, heads[0]),
            ('syn_h2', 'syn_h2_italic', 7 if is_visual else 5, 6 if is_visual else 1, 3 if is_visual else 1, heads[1]),
            ('syn_h3', 'syn_h3_italic', 4 if is_visual else 3, 4 if is_visual else 1, 2 if is_visual else 1, heads[2]),
            ('syn_h4', 'syn_h4_italic', 2 if is_visual else 1, 3 if is_visual else 1, 2 if is_visual else 1, heads[3]),
        )
        for h_tag, hi_tag, delta, sp1, sp3, h_col in h_specs:
            editor.tag_configure(h_tag, font=(h_font, px(sz + delta), 'bold'),
                                 foreground=h_col, spacing1=sp1, spacing3=sp3)
            editor.tag_configure(hi_tag, font=(h_font, px(sz + delta), 'bold italic'),
                                 foreground=h_col, spacing1=sp1, spacing3=sp3)

        # 3. Inline styles (in Visual Mode, leave foreground empty so text/heading/font-color shines through)
        editor.tag_configure('syn_bold', font=(b_font, px(sz), 'bold'),
                             foreground='' if is_visual else bold_fg)
        editor.tag_configure('syn_italic', font=(b_font, px(sz), 'italic'),
                             foreground='' if is_visual else italic_fg)
        editor.tag_configure('syn_bold_italic', font=(b_font, px(sz), 'bold italic'),
                             foreground='' if is_visual else bold_fg)
        editor.tag_configure('syn_underline', underline=True)
        editor.tag_configure('syn_strike', overstrike=True)
        editor.tag_configure('syn_highlight', background=hl_bg, foreground=hl_fg)
        editor.tag_configure('syn_code_inline', font=(mono_font, px(sz * 0.95)), background=code_bg, foreground=code_fg)
        editor.tag_configure('syn_link', foreground=link_fg, underline=True)
        anc_fg = '#c084fc' if dark else '#7c3aed'
        editor.tag_configure('syn_anchor', foreground=anc_fg, font=(b_font, px(sz), 'bold'), underline=True)
        editor.tag_configure('syn_footnote', foreground='#38bdf8' if dark else '#0284c7', font=(b_font, px(sz), 'bold'))
        math_font = "Cambria Math" if os.name == "nt" else font_family
        editor.tag_configure('syn_math', foreground='#5eead4' if dark else '#0f766e', background=code_bg, font=(math_font, px(sz), 'italic'))
        editor.tag_configure('syn_flash', background=hl_bg, foreground=hl_fg)
        editor.tag_configure('syn_comment', background='#422006' if dark else '#fef3c7', underline=True)
        editor.tag_configure('syn_comment_resolved', background='#1e293b' if dark else '#f1f5f9')

        self._style_tags_configured = set()
        # Raise active font color/style tags above inline/heading/blockquote tags, and keep sel on top
        for ctag in getattr(self, '_color_tags', ()):
            try:
                editor.tag_raise(ctag)
            except tk.TclError:
                pass
        for stag in getattr(self, '_style_tags', ()):
            try:
                editor.tag_raise(stag)
            except tk.TclError:
                pass
        editor.tag_raise('sel')

    def _apply_syntax_highlighting(self):
        """Apply markdown syntax highlighting and visual elision/widgets to the source editor."""
        editor = self.source_editor
        # NOTE: Do NOT remove 'syn_block_elide' here; _render_embedded_blocks owns it.
        tags_to_clear = [
            'syn_h1', 'syn_h2', 'syn_h3', 'syn_h4',
            'syn_h1_italic', 'syn_h2_italic', 'syn_h3_italic', 'syn_h4_italic',
            'syn_bold', 'syn_italic', 'syn_bold_italic', 'syn_underline', 'syn_strike',
            'syn_highlight',
            'syn_code_inline', 'syn_code_block', 'syn_link', 'syn_anchor',
            'syn_footnote', 'syn_math', 'syn_flash', 'syn_blockquote',
            'syn_list_marker', 'syn_hr', 'syn_delimiter', 'syn_fmt_elide',
            'syn_align_left', 'syn_align_center', 'syn_align_right', 'syn_align_tag',
            'syn_comment', 'syn_comment_resolved',
        ]
        tags_to_clear.extend(list(getattr(self, '_color_tags', ())))
        tags_to_clear.extend(list(getattr(self, '_style_tags', ())))
        for tag in tags_to_clear:
            editor.tag_remove(tag, '1.0', tk.END)

        is_visual = (self.current_mode == "visual")
        if is_visual:
            sz = self.theme.get('visual_font_size', 11)
            b_font = self.theme.get('visual_font') or VISUAL_FONT or SANS_FONT or 'Segoe UI'
            h_font = b_font
        else:
            sz = self.theme.get('source_font_size', 11)
            b_font = self.theme.get('source_font') or MONO_FONT
            h_font = b_font
        dpi_k = self.source_page.dpi() / 72.0 * self.zoom
        def _px(pt):
            return -max(4, round(pt * dpi_k))
        h_deltas = {
            1: 10 if is_visual else 8,
            2: 7 if is_visual else 5,
            3: 4 if is_visual else 3,
            4: 2 if is_visual else 1,
        }
        if not hasattr(self, '_style_tags'):
            self._style_tags = set()
        if not hasattr(self, '_style_tags_configured'):
            self._style_tags_configured = set()

        def _overlaps(s: int, e: int, spans: List[Tuple[int, int]]) -> bool:
            return any(s < se and ss < e for ss, se in spans)

        content = editor.get('1.0', tk.END)
        lines = content.split('\n')
        has_line2 = int(editor.index('end-1c').split('.')[0]) > 1
        fence_state = None
        active_align = None
        _comment_resolved_map = (
            {t['id']: bool(t.get('resolved')) for t in parse_document_comments(content)}
            if COMMENTS_AVAILABLE else {}
        )
        active_comments: Dict[str, bool] = {}

        for lineno, line in enumerate(lines, start=1):
            line_start = f'{lineno}.0'
            line_end = f'{lineno}.end'

            if fence_state is None:
                mf = _FENCE_OPEN_RE.match(line)
                if mf:
                    fence_state = (mf.group(1)[0], len(mf.group(1)))
                    editor.tag_add('syn_code_block', line_start, line_end)
                    continue
            else:
                editor.tag_add('syn_code_block', line_start, line_end)
                if _match_fence_close(line, fence_state[0], fence_state[1]):
                    fence_state = None
                continue

            if _DOC_LAYOUT_RE.match(line):
                elide_end = '2.0' if (lineno == 1 and has_line2) else line_end
                editor.tag_add('syn_fmt_elide', line_start, elide_end)
                continue

            if _DOC_COMMENTS_RE.match(line):
                editor.tag_add('syn_fmt_elide' if is_visual else 'syn_delimiter', line_start, line_end)
                continue

            if parse_pagebreak_directive(line) is not None:
                editor.tag_add('syn_hr', line_start, line_end)
                continue

            m_single = _ALIGN_SINGLE_RE.match(line)
            if m_single:
                a_mode = m_single.group(2).lower()
                editor.tag_add('syn_align_tag', f'{lineno}.0', f'{lineno}.{m_single.end(1)}')
                editor.tag_add('syn_align_tag', f'{lineno}.{m_single.start(4)}', line_end)
                editor.tag_add(f'syn_align_{a_mode}', line_start, line_end)
                scan_line = m_single.group(3)
                col_off = m_single.start(3)
                scan_start = f'{lineno}.{col_off}'
                scan_end = f'{lineno}.{m_single.end(3)}'
            else:
                m_open = _ALIGN_OPEN_RE.match(line)
                if m_open:
                    active_align = m_open.group(1).lower()
                    elide_end = f'{lineno + 1}.0' if lineno < len(lines) else line_end
                    editor.tag_add('syn_align_tag', line_start, elide_end)
                    continue
                if active_align is not None and _ALIGN_CLOSE_RE.match(line):
                    active_align = None
                    elide_end = f'{lineno + 1}.0' if lineno < len(lines) else line_end
                    editor.tag_add('syn_align_tag', line_start, elide_end)
                    continue
                if active_align:
                    editor.tag_add(f'syn_align_{active_align}', line_start, line_end)
                scan_line = line
                col_off = 0
                scan_start = line_start
                scan_end = line_end

            h_lvl = None
            h_match = re.match(r'^(#{1,6}\s+)(.*)$', scan_line)
            if h_match:
                pfx_len = len(h_match.group(1))
                h_lvl = min(len(h_match.group(1).strip()), 4)
                editor.tag_add('syn_fmt_elide', scan_start, f'{lineno}.{col_off + pfx_len}')
                editor.tag_add(f'syn_h{h_lvl}', f'{lineno}.{col_off + pfx_len}', scan_end)
            elif scan_line.strip() in ('---', '***', '___'):
                editor.tag_add('syn_hr', scan_start, scan_end)
            elif scan_line.startswith('>'):
                bq_match = re.match(r'^(>\s?)(.*)$', scan_line)
                if bq_match:
                    pfx_len = len(bq_match.group(1))
                    editor.tag_add('syn_delimiter', scan_start, f'{lineno}.{col_off + pfx_len}')
                editor.tag_add('syn_blockquote', scan_start, scan_end)
            else:
                m = re.match(r'^(\s*)([-*+]|\d+\.)\s', scan_line)
                if m:
                    editor.tag_add('syn_list_marker', scan_start, f'{lineno}.{col_off + m.end()}')

            # Detect inline backtick code spans first so other inline patterns skip inside them
            code_spans: List[Tuple[int, int]] = []
            for m in re.finditer(r'`([^`\n]+)`', scan_line):
                code_spans.append((m.start(), m.end()))
                editor.tag_add('syn_delimiter', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start() + 1}')
                editor.tag_add('syn_code_inline', f'{lineno}.{col_off + m.start() + 1}', f'{lineno}.{col_off + m.end() - 1}')
                editor.tag_add('syn_delimiter', f'{lineno}.{col_off + m.end() - 1}', f'{lineno}.{col_off + m.end()}')

            bi_spans: List[Tuple[int, int]] = []
            for m in re.finditer(r'(\*\*\*|___)(.+?)\1', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                bi_spans.append((m.start(), m.end()))
                p_len = len(m.group(1))
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start() + p_len}')
                bi_tag = f'syn_h{h_lvl}_italic' if h_lvl else 'syn_bold_italic'
                editor.tag_add(bi_tag, f'{lineno}.{col_off + m.start() + p_len}', f'{lineno}.{col_off + m.end() - p_len}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end() - p_len}', f'{lineno}.{col_off + m.end()}')

            bold_spans: List[Tuple[int, int]] = []
            for pat in (r'(?<!\*)\*\*([^\*\n]+?)\*\*(?!\*)', r'(?<![\w_])__([^_\n]+?)__(?![\w_])'):
                for m in re.finditer(pat, scan_line):
                    if _overlaps(m.start(), m.end(), code_spans) or _overlaps(m.start(), m.end(), bi_spans):
                        continue
                    editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start() + 2}')
                    bold_spans.append((m.start() + 2, m.end() - 2))
                    if not h_lvl:
                        editor.tag_add('syn_bold', f'{lineno}.{col_off + m.start() + 2}', f'{lineno}.{col_off + m.end() - 2}')
                    editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end() - 2}', f'{lineno}.{col_off + m.end()}')

            italic_spans: List[Tuple[int, int]] = []
            for pat in (r'(?<!\*)\*([^\*\n]+?)\*(?!\*)', r'(?<![\w_])_([^_\n]+?)_(?![\w_])'):
                for m in re.finditer(pat, scan_line):
                    if _overlaps(m.start(), m.end(), code_spans) or _overlaps(m.start(), m.end(), bi_spans):
                        continue
                    editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start() + 1}')
                    italic_spans.append((m.start() + 1, m.end() - 1))
                    it_tag = f'syn_h{h_lvl}_italic' if h_lvl else 'syn_italic'
                    editor.tag_add(it_tag, f'{lineno}.{col_off + m.start() + 1}', f'{lineno}.{col_off + m.end() - 1}')
                    editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end() - 1}', f'{lineno}.{col_off + m.end()}')

            if not h_lvl and bold_spans and italic_spans:
                for bs, be in bold_spans:
                    for is_, ie in italic_spans:
                        os_ = max(bs, is_)
                        oe_ = min(be, ie)
                        if os_ < oe_:
                            editor.tag_add('syn_bold_italic', f'{lineno}.{col_off + os_}', f'{lineno}.{col_off + oe_}')

            for m in re.finditer(r'==([^=\n]+)==', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start() + 2}')
                editor.tag_add('syn_highlight', f'{lineno}.{col_off + m.start() + 2}', f'{lineno}.{col_off + m.end() - 2}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end() - 2}', f'{lineno}.{col_off + m.end()}')

            for m in re.finditer(r'<mark>(.*?)</mark>', scan_line, re.IGNORECASE):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start(1)}')
                editor.tag_add('syn_highlight', f'{lineno}.{col_off + m.start(1)}', f'{lineno}.{col_off + m.end(1)}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end(1)}', f'{lineno}.{col_off + m.end()}')

            for m in re.finditer(r'~~([^~\n]+?)~~', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start() + 2}')
                editor.tag_add('syn_strike', f'{lineno}.{col_off + m.start() + 2}', f'{lineno}.{col_off + m.end() - 2}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end() - 2}', f'{lineno}.{col_off + m.end()}')

            for m in re.finditer(r'<u>(.*?)</u>', scan_line, re.IGNORECASE):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.start(1)}')
                editor.tag_add('syn_underline', f'{lineno}.{col_off + m.start(1)}', f'{lineno}.{col_off + m.end(1)}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.end(1)}', f'{lineno}.{col_off + m.end()}')

            for m in _STYLE_SPAN_RE.finditer(scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                props = _parse_inline_span_style(m.group('style'))
                if not props:
                    continue
                s_i, e_i = m.start('body'), m.end('body')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + s_i}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + e_i}', f'{lineno}.{col_off + m.end()}')
                if s_i >= e_i:
                    continue
                if set(props.keys()) == {'color'}:
                    norm_hex = props['color']
                    ctag = f'syn_color_{norm_hex}'
                    if ctag not in self._color_tags:
                        self._color_tags.add(ctag)
                        editor.tag_configure(ctag, foreground=norm_hex)
                    editor.tag_raise(ctag)
                    editor.tag_add(ctag, f'{lineno}.{col_off + s_i}', f'{lineno}.{col_off + e_i}')
                elif 'font_family' in props or 'font_size' in props:
                    pts = {s_i, e_i}
                    for sp_list in (bi_spans, bold_spans, italic_spans):
                        for ss, se in sp_list:
                            if s_i < ss < e_i:
                                pts.add(ss)
                            if s_i < se < e_i:
                                pts.add(se)
                    sorted_pts = sorted(pts)
                    for seg_s, seg_e in zip(sorted_pts, sorted_pts[1:]):
                        if seg_s >= seg_e:
                            continue
                        in_bi = any(ss <= seg_s and seg_e <= se for ss, se in bi_spans)
                        is_b = in_bi or bool(h_lvl) or any(ss <= seg_s and seg_e <= se for ss, se in bold_spans)
                        is_i = in_bi or any(ss <= seg_s and seg_e <= se for ss, se in italic_spans)
                        eff_fam = props.get('font_family') or (h_font if h_lvl else b_font)
                        eff_sz = props.get('font_size') or ((sz + h_deltas.get(h_lvl, 0)) if h_lvl else sz)
                        ws = []
                        if is_b:
                            ws.append('bold')
                        if is_i:
                            ws.append('italic')
                        stag = (
                            f"syn_style_{props.get('color', '')}_{eff_fam}_{eff_sz}"
                            f"_{int(is_b)}_{int(is_i)}_{int(bool(props.get('underline')))}"
                            f"_{int(bool(props.get('strike')))}"
                        )
                        if stag not in self._style_tags or stag not in self._style_tags_configured:
                            self._style_tags.add(stag)
                            self._style_tags_configured.add(stag)
                            kw = {'font': (eff_fam, _px(eff_sz), *ws)}
                            if props.get('color'):
                                kw['foreground'] = props['color']
                            if props.get('underline'):
                                kw['underline'] = True
                            if props.get('strike'):
                                kw['overstrike'] = True
                            editor.tag_configure(stag, **kw)
                        editor.tag_raise(stag)
                        editor.tag_add(stag, f'{lineno}.{col_off + seg_s}', f'{lineno}.{col_off + seg_e}')
                else:
                    stag = (
                        f"syn_style_{props.get('color', '')}___0_0"
                        f"_{int(bool(props.get('underline')))}_{int(bool(props.get('strike')))}"
                    )
                    if stag not in self._style_tags or stag not in self._style_tags_configured:
                        self._style_tags.add(stag)
                        self._style_tags_configured.add(stag)
                        kw = {}
                        if props.get('color'):
                            kw['foreground'] = props['color']
                        if props.get('underline'):
                            kw['underline'] = True
                        if props.get('strike'):
                            kw['overstrike'] = True
                        editor.tag_configure(stag, **kw)
                    editor.tag_raise(stag)
                    editor.tag_add(stag, f'{lineno}.{col_off + s_i}', f'{lineno}.{col_off + e_i}')

            for m in re.finditer(r'\$\$(.+?)\$\$|(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_math', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.end()}')
            for m in re.finditer(r'\[\^([^\]\n]+)\]', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_footnote', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.end()}')
            for m in re.finditer(r'\[@(?:anchor|def):\s*([^\]\n]+)\]', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_anchor', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.end()}')
            for m in re.finditer(r'\[@(?!(?:anchor|def):)([^\]\n]+)\]', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_link', f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.end()}')
            for m in re.finditer(r'(?<!!)(\[)([^\]\n]+)(\])\(([^\)\n]+)\)', scan_line):
                if _overlaps(m.start(), m.end(), code_spans):
                    continue
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start(1)}', f'{lineno}.{col_off + m.end(1)}')
                editor.tag_add('syn_link', f'{lineno}.{col_off + m.start(2)}', f'{lineno}.{col_off + m.end(2)}')
                editor.tag_add('syn_fmt_elide', f'{lineno}.{col_off + m.start(3)}', f'{lineno}.{col_off + m.end()}')

            c_matches = [
                m for m in _INLINE_COMMENT_ANY_RE.finditer(scan_line)
                if not _overlaps(m.start(), m.end(), code_spans)
            ]
            if c_matches or active_comments:
                c_tag_marker = 'syn_fmt_elide' if is_visual else 'syn_delimiter'
                pos = 0
                for m in c_matches:
                    if m.start() > pos and active_comments:
                        c_tag = 'syn_comment' if any(not res for res in active_comments.values()) else 'syn_comment_resolved'
                        editor.tag_add(c_tag, f'{lineno}.{col_off + pos}', f'{lineno}.{col_off + m.start()}')
                    editor.tag_add(c_tag_marker, f'{lineno}.{col_off + m.start()}', f'{lineno}.{col_off + m.end()}')
                    if m.group(1):
                        active_comments.pop(m.group(2), None)
                    else:
                        active_comments[m.group(2)] = _comment_resolved_map.get(m.group(2), False)
                    pos = m.end()
                if pos < len(scan_line) and active_comments:
                    c_tag = 'syn_comment' if any(not res for res in active_comments.values()) else 'syn_comment_resolved'
                    editor.tag_add(c_tag, f'{lineno}.{col_off + pos}', f'{lineno}.{col_off + len(scan_line)}')

        editor.tag_raise('sel')

        if self.current_mode == "visual":
            try:
                curr_line = editor.index(tk.INSERT).split('.')[0]
                editor.tag_remove('syn_delimiter', f'{curr_line}.0', f'{curr_line}.end')
                self._last_active_line = curr_line
            except Exception:
                pass
            self._render_embedded_blocks()
        self._apply_page_orientation_tags()

    @staticmethod
    def _prune_empty_inline_markers_in_text(line_text: str, cur_col: int) -> Tuple[str, int]:
        """Remove empty inline marker wrappers from *line_text* and adjust *cur_col*."""
        empty_pats = (
            re.compile(r'<span\s+style=(?P<q>["\'])(?:(?!(?P=q))[^\n])+(?P=q)\s*></span>', re.IGNORECASE),
            re.compile(r'<u></u>', re.IGNORECASE),
            re.compile(r'~~~~'),
            re.compile(r'<mark></mark>', re.IGNORECASE),
            re.compile(r'===='),
            re.compile(r'(?<!\*)\*\*\*\*\*\*(?!\*)'),
            re.compile(r'(?<!\*)\*\*\*\*(?!\*)'),
            re.compile(r'(?<!_)______(?!_)'),
            re.compile(r'(?<!_)____(?!_)'),
            re.compile(r'(?<!!)\[\]\([^)\n]+\)'),
        )
        changed = True
        while changed:
            changed = False
            for pat in empty_pats:
                m = pat.search(line_text)
                if m:
                    ms, me = m.start(), m.end()
                    line_text = line_text[:ms] + line_text[me:]
                    if cur_col >= me:
                        cur_col -= (me - ms)
                    elif cur_col > ms:
                        cur_col = ms
                    changed = True
                    break
        return line_text, max(0, min(len(line_text), cur_col))

    def _delete_visible_char_and_prune(self, lineno: int, vis_col: int, target_col_after: int):
        """Delete character at *vis_col* on *lineno*, collapse empty single-char wrappers, and prune."""
        editor = self.source_editor
        line_text = editor.get(f"{lineno}.0", f"{lineno}.end")
        if vis_col < 0 or vis_col >= len(line_text):
            return
        # Check if vis_col is the sole char inside a single-* or single-_ italic wrapper
        collapse_single = False
        if 0 < vis_col < len(line_text) - 1:
            ch_l = line_text[vis_col - 1]
            ch_r = line_text[vis_col + 1]
            if ch_l in ('*', '_') and ch_r == ch_l:
                tags_l = editor.tag_names(f"{lineno}.{vis_col - 1}")
                tags_r = editor.tag_names(f"{lineno}.{vis_col + 1}")
                if 'syn_fmt_elide' in tags_l and 'syn_fmt_elide' in tags_r:
                    left_ok = (vis_col - 2 < 0 or line_text[vis_col - 2] != ch_l)
                    right_ok = (vis_col + 2 >= len(line_text) or line_text[vis_col + 2] != ch_l)
                    if left_ok and right_ok:
                        collapse_single = True

        if collapse_single:
            new_line = line_text[:vis_col - 1] + line_text[vis_col + 2:]
            adj_col = target_col_after
            if adj_col >= vis_col + 2:
                adj_col -= 3
            elif adj_col > vis_col - 1:
                adj_col = vis_col - 1
        else:
            new_line = line_text[:vis_col] + line_text[vis_col + 1:]
            adj_col = target_col_after - 1 if target_col_after > vis_col else target_col_after

        new_line, adj_col = self._prune_empty_inline_markers_in_text(new_line, adj_col)
        _atomic_text_replace(editor, f"{lineno}.0", f"{lineno}.end", new_line)
        editor.mark_set(tk.INSERT, f"{lineno}.{max(0, min(len(new_line), adj_col))}")
        self.is_modified = True
        if self.on_modified:
            self.on_modified()
        self._apply_syntax_highlighting()
        top = self.winfo_toplevel()
        if hasattr(top, '_refresh_active_visual_view'):
            top._refresh_active_visual_view()

    def _on_visual_backspace(self, event=None):
        """Boundary-safe BackSpace in Visual Mode that skips elided markers and prunes empty wrappers."""
        if self.current_mode != "visual":
            return None
        editor = self.source_editor
        try:
            if editor.tag_ranges(tk.SEL):
                return None
            ins = editor.index(tk.INSERT)
            lineno, col = map(int, ins.split('.'))
        except Exception:
            return None
        if self._is_in_fenced_code_block(lineno):
            return None

        line_text = editor.get(f"{lineno}.0", f"{lineno}.end")
        if lineno == 1 and _DOC_LAYOUT_RE.match(line_text):
            total_lines = int(editor.index('end-1c').split('.')[0])
            if total_lines >= 2:
                editor.mark_set(tk.INSERT, '2.0')
            return "break"
        if lineno == 2 and col == 0 and _DOC_LAYOUT_RE.match(editor.get("1.0", "1.end")):
            return "break"
        if col == 0 and lineno > 1 and not self._is_in_fenced_code_block(lineno - 1):
            prev_line = editor.get(f"{lineno - 1}.0", f"{lineno - 1}.end")
            if parse_pagebreak_directive(prev_line) is not None or prev_line.strip() in ('---', '***', '___'):
                self._delete_embedded_line_at(lineno - 1, prev_line, "")
                try:
                    total_after = int(editor.index('end-1c').split('.')[0])
                    target_ln = max(1, min(total_after, lineno - 1))
                    editor.mark_set(tk.INSERT, f"{target_ln}.0")
                except Exception:
                    pass
                return "break"

        m_al = _ALIGN_SINGLE_RE.match(line_text)
        col_off = m_al.start(3) if m_al else 0
        scan_text = m_al.group(3) if m_al else line_text

        # Demote heading if cursor sits immediately after elided '# ' prefix
        h_m = re.match(r'^(#{1,6}\s+)', scan_text)
        if h_m and col == col_off + len(h_m.group(1)):
            _atomic_text_replace(editor, f"{lineno}.{col_off}", f"{lineno}.{col}", "")
            editor.mark_set(tk.INSERT, f"{lineno}.{col_off}")
            self.is_modified = True
            if self.on_modified:
                self.on_modified()
            self._apply_syntax_highlighting()
            top = self.winfo_toplevel()
            if hasattr(top, '_refresh_active_visual_view'):
                top._refresh_active_visual_view()
            return "break"

        if col <= 0:
            return None

        prev_tags = editor.tag_names(f"{lineno}.{col - 1}")
        if 'syn_fmt_elide' in prev_tags:
            c = col - 1
            while c >= 0 and 'syn_fmt_elide' in editor.tag_names(f"{lineno}.{c}"):
                c -= 1
            if c < 0:
                return None
            self._delete_visible_char_and_prune(lineno, c, c + 1)
            return "break"

        # If cursor is right before a closing elided marker (e.g. **X|**), delete X and prune dead wrapper
        if col < len(line_text) and 'syn_fmt_elide' in editor.tag_names(f"{lineno}.{col}"):
            if 'syn_align_tag' not in prev_tags:
                self._delete_visible_char_and_prune(lineno, col - 1, col)
                return "break"

        return None

    def _on_visual_delete(self, event=None):
        """Boundary-safe Delete in Visual Mode that skips elided markers and prunes empty wrappers."""
        if self.current_mode != "visual":
            return None
        editor = self.source_editor
        try:
            if editor.tag_ranges(tk.SEL):
                return None
            ins = editor.index(tk.INSERT)
            lineno, col = map(int, ins.split('.'))
        except Exception:
            return None
        if self._is_in_fenced_code_block(lineno):
            return None

        line_text = editor.get(f"{lineno}.0", f"{lineno}.end")
        if lineno == 1 and _DOC_LAYOUT_RE.match(line_text):
            return "break"
        line_len = len(line_text)
        if col >= line_len:
            total = int(editor.index('end-1c').split('.')[0])
            if lineno < total and not self._is_in_fenced_code_block(lineno + 1):
                next_line = editor.get(f"{lineno + 1}.0", f"{lineno + 1}.end")
                if parse_pagebreak_directive(next_line) is not None or next_line.strip() in ('---', '***', '___'):
                    self._delete_embedded_line_at(lineno + 1, next_line, "")
                    try:
                        editor.mark_set(tk.INSERT, f"{lineno}.{col}")
                    except Exception:
                        pass
                    return "break"
            return None

        cur_tags = editor.tag_names(f"{lineno}.{col}")
        if 'syn_fmt_elide' in cur_tags:
            c = col
            while c < line_len and 'syn_fmt_elide' in editor.tag_names(f"{lineno}.{c}"):
                c += 1
            if c >= line_len:
                return None
            self._delete_visible_char_and_prune(lineno, c, col)
            return "break"

        # If cursor sits immediately before the last visible char inside an inline wrapper (e.g. **|X**), prune on delete
        if col > 0 and 'syn_fmt_elide' in editor.tag_names(f"{lineno}.{col - 1}"):
            if col + 1 < line_len and 'syn_fmt_elide' in editor.tag_names(f"{lineno}.{col + 1}"):
                self._delete_visible_char_and_prune(lineno, col, col)
                return "break"

        return None

    def _find_all_ref_occurrences(self, content: str, ref_norm: str) -> list:
        """Find all unified cross-reference, anchor, internal link, and heading occurrences for *ref_norm* in document order.

        Returns a list of tuples: (lineno, col_start, col_end, display_label, kind)
        where *lineno* is 1-based and *col_start* / *col_end* are 0-based line column offsets.
        """
        if not ref_norm:
            return []
        occurrences = []
        in_code = False
        tag_pat = re.compile(r'\[@(?:(?:anchor|def):\s*)?([^\]\n]+)\]', re.IGNORECASE)
        link_pat = re.compile(r'(?<!!)\[([^\]]+)\]\(([@#][^)\s]+)\)')
        head_pat = re.compile(r'^(#{1,6})\s+(.+)$')

        for lineno, line in enumerate(content.split('\n'), start=1):
            if line.strip().startswith('```'):
                in_code = not in_code
                continue
            if in_code:
                continue

            line_hits = []
            # 1. Unified [@label] and legacy [@anchor: label] / [@def: label]
            for m in tag_pat.finditer(line):
                raw_lbl = m.group(1).strip()
                if _normalize_anchor_key(raw_lbl) == ref_norm:
                    line_hits.append((lineno, m.start(), m.end(), raw_lbl, 'tag'))

            # 2. Markdown internal links [text](#label) or [text](@label)
            for m in link_pat.finditer(line):
                raw_lbl = m.group(2).lstrip('#@').strip()
                if _normalize_anchor_key(raw_lbl) == ref_norm:
                    # Avoid double-counting if span overlaps a tag hit
                    if not any(s <= m.start() < e or m.start() <= s < m.end() for _, s, e, _, _ in line_hits):
                        line_hits.append((lineno, m.start(), m.end(), raw_lbl, 'link'))

            # 3. Markdown headings (# Heading)
            hm = head_pat.match(line.strip())
            if hm and not line_hits:
                raw_lbl = hm.group(2).strip()
                if _normalize_anchor_key(raw_lbl) == ref_norm:
                    h_pos = line.find('#')
                    line_hits.append((lineno, max(0, h_pos), len(line), raw_lbl, 'heading'))

            line_hits.sort(key=lambda item: item[1])
            occurrences.extend(line_hits)

        return occurrences

    def _find_all_footnote_occurrences(self, content: str, fn_norm: str) -> list:
        """Find all footnote definitions [^id]: and inline citations [^id] for *fn_norm* in document order."""
        if not fn_norm:
            return []
        occurrences = []
        in_code = False
        fn_pat = re.compile(r'\[\^([^\]\n]+)\](:)?')

        for lineno, line in enumerate(content.split('\n'), start=1):
            if line.strip().startswith('```'):
                in_code = not in_code
                continue
            if in_code:
                continue

            line_hits = []
            for m in fn_pat.finditer(line):
                fid = m.group(1).strip()
                if fid.lower() == fn_norm:
                    is_def = bool(m.group(2)) and line.lstrip().startswith('[^')
                    line_hits.append((lineno, m.start(), m.end(), fid, 'def' if is_def else 'ref'))
            occurrences.extend(line_hits)

        return occurrences

    def _flash_source_line(self, idx_str: str):
        """Flash the line containing *idx_str* in source_editor."""
        editor = self.source_editor
        line_start = editor.index(f"{idx_str} linestart")
        line_end = editor.index(f"{idx_str} lineend+1c")
        editor.tag_remove('syn_flash', '1.0', tk.END)
        editor.tag_add('syn_flash', line_start, line_end)
        self.after(900, lambda w=editor: w.winfo_exists() and w.tag_remove('syn_flash', '1.0', tk.END))

    def _jump_to_source_occurrence(self, occurrences: list, cur_line: int, cur_col: int, reverse: bool, label: str, is_footnote: bool = False):
        """Cycle to the next (or previous if *reverse*) occurrence and update status."""
        editor = self.source_editor
        if not occurrences:
            return None

        # Locate the occurrence currently under/nearest the click
        cur_i = 0
        exact_hit = None
        for idx, (lineno, col_s, col_e, _, _) in enumerate(occurrences):
            if lineno == cur_line and col_s <= cur_col <= col_e:
                exact_hit = idx
                break
        if exact_hit is not None:
            cur_i = exact_hit
        else:
            cur_i = min(
                range(len(occurrences)),
                key=lambda i: (abs(occurrences[i][0] - cur_line), abs(occurrences[i][1] - cur_col))
            )

        prefix = f"Footnote [^{label}]" if is_footnote else f"[@{label}]"
        top = self.winfo_toplevel()

        if len(occurrences) == 1:
            only_line, only_col, _, _, _ = occurrences[0]
            only_idx = f"{only_line}.{only_col}"
            self._flash_source_line(only_idx)
            if hasattr(top, '_set_status'):
                hint = "" if is_footnote else f" Add another [@{label}] to cycle."
                top._set_status(f"{prefix} — only 1 occurrence in document (Line {only_line}).{hint}")
            return "break"

        # Record pre-jump cursor position for Alt+Left back navigation
        try:
            curr_ins = editor.index(tk.INSERT)
            if not self._nav_history or self._nav_history[-1] != curr_ins:
                self._nav_history.append(curr_ins)
                if len(self._nav_history) > 50:
                    self._nav_history.pop(0)
        except Exception:
            pass

        next_i = (cur_i - 1) % len(occurrences) if reverse else (cur_i + 1) % len(occurrences)
        target_line, target_col, _, _, _ = occurrences[next_i]
        found_idx = f"{target_line}.{target_col}"

        # Guard against rare column shift on lines containing an embedded widget
        try:
            preview_ch = editor.get(found_idx, f"{found_idx}+2c")
            if preview_ch and preview_ch[0] not in ('[', '#'):
                searched = editor.search(r'\[@|\[\^|\[|#', f"{target_line}.0", f"{target_line}.end", regexp=True, elide=True)
                if searched:
                    found_idx = searched
        except tk.TclError:
            pass

        editor.mark_set(tk.INSERT, found_idx)
        editor.see(found_idx)
        editor.focus_set()
        self._flash_source_line(found_idx)

        if hasattr(top, '_set_status'):
            top._set_status(
                f"{prefix} — occurrence {next_i + 1} of {len(occurrences)} (Line {target_line})  "
                f"[Ctrl+Click: next | Ctrl+Shift+Click: prev]"
            )
        return "break"

    def _on_source_ctrl_click(self, event):
        """Handle Ctrl+Click (and Ctrl+Shift+Click) to cycle through all occurrences of a ref, anchor, heading, or footnote."""
        editor = self.source_editor
        click_idx = editor.index(f"@{event.x},{event.y}")
        try:
            line_num, col_num = map(int, click_idx.split('.'))
        except (ValueError, TypeError):
            return None
        line = editor.get(f"{line_num}.0", f"{line_num}.end")
        reverse = bool(getattr(event, 'state', 0) & 0x0001)
        content = editor.get("1.0", "end-1c")

        # Case A: Footnote [^id] or [^id]:
        for m in re.finditer(r'\[\^([^\]\n]+)\]:?', line):
            if m.start() <= col_num <= m.end():
                fn_id = m.group(1).strip()
                occurrences = self._find_all_footnote_occurrences(content, fn_id.lower())
                if occurrences:
                    return self._jump_to_source_occurrence(occurrences, line_num, col_num, reverse, fn_id, is_footnote=True)

        # Case B: Unified [@label], legacy [@anchor: label] / [@def: label], internal links, or Headings
        target_ref = None
        for m in re.finditer(r'\[@(?:(?:anchor|def):\s*)?([^\]\n]+)\]', line, re.IGNORECASE):
            if m.start() <= col_num <= m.end():
                target_ref = m.group(1).strip()
                break

        if not target_ref:
            for m in re.finditer(r'(?<!!)\[([^\]]+)\]\(([^)\s]+)\)', line):
                if m.start() <= col_num <= m.end():
                    u = m.group(2).strip()
                    if u.startswith(('#', '@')):
                        target_ref = u.lstrip('#@').strip()
                    elif u.lower().startswith(('http://', 'https://', 'mailto:')):
                        self.visual_viewer._open_external_link(u)
                        return "break"
                    break

        if not target_ref:
            hm = re.match(r'^(#{1,6})\s+(.+)$', line.strip())
            if hm:
                cand = hm.group(2).strip()
                if len(self._find_all_ref_occurrences(content, _normalize_anchor_key(cand))) >= 2:
                    target_ref = cand

        if target_ref:
            ref_norm = _normalize_anchor_key(target_ref)
            occurrences = self._find_all_ref_occurrences(content, ref_norm)
            if occurrences:
                return self._jump_to_source_occurrence(occurrences, line_num, col_num, reverse, target_ref, is_footnote=False)
            top = self.winfo_toplevel()
            if hasattr(top, '_set_status'):
                top._set_status(f"Reference '[@{target_ref}]' not found in document")
        return None

    def center_cursor_vertically(self):
        """Keep the active cursor line near the vertical center (~45%) of the source editor viewport."""
        editor = self.source_editor
        try:
            bbox = editor.bbox(tk.INSERT)
            if not bbox:
                editor.see(tk.INSERT)
                return
            _, y, _, line_h = bbox
            vh = editor.winfo_height()
            if vh < 80:
                return
            target_y = int(vh * 0.45)
            diff_px = (y + line_h // 2) - target_y
            threshold = max(20, int(line_h * 1.4))
            if abs(diff_px) > threshold:
                lines_to_scroll = int(round(diff_px / max(12, line_h)))
                if lines_to_scroll != 0:
                    editor.yview_scroll(lines_to_scroll, "units")
        except Exception:
            pass

    # --- Cross-Reference Autocomplete ([@ trigger with 1s delay) ---------------

    def _on_autocomplete_key_release(self, event=None):
        """Schedule or update cross-reference autocomplete popup after 1s delay when typing [@..."""
        if event and event.keysym in (
            'Up', 'Down', 'Return', 'Escape', 'Tab', 'ISO_Left_Tab',
            'Shift_L', 'Shift_R', 'Control_L', 'Control_R', 'Alt_L', 'Alt_R',
            'Left', 'Right', 'Home', 'End', 'Prior', 'Next'
        ):
            return

        if self._ac_job:
            try:
                self.after_cancel(self._ac_job)
            except Exception:
                pass
            self._ac_job = None

        line_prefix = self.source_editor.get("insert linestart", tk.INSERT)
        m = re.search(r'\[@(?!(?:anchor|def):)([^\]\n]*)$', line_prefix)
        if m:
            if self._ac_popup and self._ac_popup.winfo_exists():
                # Already open: filter live as user types
                self._show_anchor_autocomplete()
            else:
                # Wait 1000ms (1 second) before showing popup
                self._ac_job = self.after(1000, self._show_anchor_autocomplete)
        else:
            self._close_autocomplete()

    def _collect_document_targets(self):
        """Collect all unified [@...] tags, legacy [@anchor: ...] tags, and # headings in the document with occurrence counts."""
        content = self.source_editor.get("1.0", "end-1c")
        self._target_counts = {}
        first_names = {}
        order = []

        try:
            cur_line, cur_col = map(int, self.source_editor.index(tk.INSERT).split('.'))
        except Exception:
            cur_line, cur_col = -1, -1

        tag_pat = re.compile(r'\[@(?:(?:anchor|def):\s*)?([^\]\n]+)\]', re.IGNORECASE)
        in_code = False
        lines = content.split('\n')

        # 1. Unified [@label] & legacy [@anchor: label] tags outside code blocks
        for lineno, line in enumerate(lines, start=1):
            if line.strip().startswith('```'):
                in_code = not in_code
                continue
            if in_code:
                continue
            for m in tag_pat.finditer(line):
                # Skip a token actively being edited at cursor
                if lineno == cur_line and m.start() <= cur_col <= m.end():
                    continue
                name = m.group(1).strip()
                norm = _normalize_anchor_key(name)
                if name and norm:
                    if norm not in first_names:
                        first_names[norm] = name
                        order.append(norm)
                    self._target_counts[norm] = self._target_counts.get(norm, 0) + 1

        targets = []
        for norm in order:
            name = first_names[norm]
            cnt = self._target_counts.get(norm, 1)
            occ_str = f"  ({cnt}x)"
            targets.append((f"\u2693 {name}{occ_str}", name))

        # 2. Document headings (outside code blocks)
        in_code = False
        seen_norms = set(first_names.keys())
        for line in lines:
            if line.strip().startswith('```'):
                in_code = not in_code
                continue
            if in_code:
                continue
            hm = re.match(r'^(#{1,6})\s+(.+)', line)
            if hm:
                h_text = hm.group(2).strip()
                norm = _normalize_anchor_key(h_text)
                if h_text and norm not in seen_norms:
                    seen_norms.add(norm)
                    lvl = len(hm.group(1))
                    targets.append((f"H{lvl}: {h_text}  (Heading)", h_text))

        return targets

    def _show_anchor_autocomplete(self):
        """Display or refresh the floating cross-reference autocomplete popup."""
        self._ac_job = None
        editor = self.source_editor
        line_prefix = editor.get("insert linestart", tk.INSERT)
        m = re.search(r'\[@(?!(?:anchor|def):)([^\]\n]*)$', line_prefix)
        if not m:
            self._close_autocomplete()
            return

        query = m.group(1).strip().lower()
        all_targets = self._collect_document_targets()
        filtered = [item for item in all_targets if not query or query in item[1].lower()]

        # Always offer an option to insert a new unified reference/anchor tag at cursor
        new_label = m.group(1).strip() or "point"
        filtered.append((f"\u2795 Insert new reference [@{new_label}]", f"__NEW__:{new_label}"))

        self._ac_items = filtered

        bbox = editor.bbox(tk.INSERT)
        if not bbox:
            self._close_autocomplete()
            return
        bx, by, bw, bh = bbox
        x = editor.winfo_rootx() + bx
        y = editor.winfo_rooty() + by + bh + 4

        bg = self.theme.get('source_bg', '#ffffff')
        fg = self.theme.get('source_fg', '#1a1a1a')
        is_dark = _is_dark_color(bg)
        pop_bg = "#252526" if is_dark else "#ffffff"
        pop_fg = "#e2e8f0" if is_dark else "#1e293b"
        sel_bg = "#3b82f6" if is_dark else "#2563eb"
        border_col = "#475569" if is_dark else "#cbd5e1"

        if not self._ac_popup or not self._ac_popup.winfo_exists():
            self._ac_popup = tk.Toplevel(self)
            self._ac_popup.wm_overrideredirect(True)
            self._ac_popup.attributes("-topmost", True)
            frame = tk.Frame(self._ac_popup, bg=border_col, bd=1, relief=tk.SOLID)
            frame.pack(fill=tk.BOTH, expand=True)
            hdr = tk.Label(
                frame, text=" Cross-Reference Target (Enter/Click to insert, Esc to close)",
                font=(SANS_FONT, 8, "bold"), bg= border_col, fg=pop_fg, anchor="w", padx=4, pady=2
            )
            hdr.pack(fill=tk.X)
            self._ac_listbox = tk.Listbox(
                frame, font=(SANS_FONT, 9), bg=pop_bg, fg=pop_fg,
                selectbackground=sel_bg, selectforeground="#ffffff",
                activestyle="none", highlightthickness=0, bd=0,
                width=42, height=min(8, max(2, len(filtered)))
            )
            self._ac_listbox.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
            self._ac_listbox.bind("<ButtonRelease-1>", self._on_ac_click)
            self._ac_listbox.bind("<Return>", self._on_ac_return)
            self._ac_listbox.bind("<Escape>", self._on_ac_escape)

        self._ac_listbox. configure(height=min(8, max(2, len(filtered))), bg=pop_bg, fg=pop_fg)
        self._ac_listbox.delete(0, tk.END)
        for display_text, _ in filtered:
            self._ac_listbox.insert(tk.END, f" {display_text}")
        self._ac_listbox.selection_set(0)
        self._ac_listbox.activate(0)
        self._ac_popup.wm_geometry(f"+{x}+{y}")

    def _check_ac_focus(self):
        if not self._ac_popup or not self._ac_popup.winfo_exists():
            return
        try:
            focused = self.focus_get()
            if focused is not self.source_editor and focused is not self._ac_listbox:
                self._close_autocomplete()
        except Exception:
            self._close_autocomplete()

    def _close_autocomplete(self):
        if self._ac_job:
            try:
                self.after_cancel(self._ac_job)
            except Exception:
                pass
            self._ac_job = None
        if self._ac_popup and self._ac_popup.winfo_exists():
            try:
                self._ac_popup.destroy()
            except Exception:
                pass
        self._ac_popup = None
        self._ac_listbox = None
        self._ac_items = []

    def _on_ac_down(self, event=None):
        if self._ac_popup and self._ac_popup.winfo_exists() and self._ac_listbox:
            cur = self._ac_listbox.curselection()
            idx = (cur[0] + 1) % len(self._ac_items) if cur else 0
            self._ac_listbox.selection_clear(0, tk.END)
            self._ac_listbox.selection_set(idx)
            self._ac_listbox.activate(idx)
            self._ac_listbox.see(idx)
            return "break"
        return None

    def _on_ac_up(self, event=None):
        if self._ac_popup and self._ac_popup.winfo_exists() and self._ac_listbox:
            cur = self._ac_listbox.curselection()
            idx = (cur[0] - 1) % len(self._ac_items) if cur else 0
            self._ac_listbox.selection_clear(0, tk.END)
            self._ac_listbox.selection_set(idx)
            self._ac_listbox.activate(idx)
            self._ac_listbox.see(idx)
            return "break"
        return None

    def _on_ac_return(self, event=None):
        if self._ac_popup and self._ac_popup.winfo_exists() and self._ac_listbox:
            self._accept_autocomplete()
            return "break"
        return None

    def _on_ac_escape(self, event=None):
        if self._ac_popup and self._ac_popup.winfo_exists():
            self._close_autocomplete()
            return "break"
        return None

    def _on_ac_click(self, event=None):
        if self._ac_popup and self._ac_popup.winfo_exists():
            self._accept_autocomplete()
            self.source_editor.focus_set()

    def _accept_autocomplete(self):
        if not self._ac_listbox or not self._ac_items:
            self._close_autocomplete()
            return
        cur = self._ac_listbox.curselection()
        idx = cur[0] if cur else 0
        if not (0 <= idx < len(self._ac_items)):
            self._close_autocomplete()
            return
        _, value = self._ac_items[idx]
        self._close_autocomplete()

        editor = self.source_editor
        line_prefix = editor.get("insert linestart", tk.INSERT)
        m = re.search(r'\[@(?!(?:anchor|def):)([^\]\n]*)$', line_prefix)
        if not m:
            return

        match_len = len(m.group(0))
        start_pos = editor.index(f"insert - {match_len}c")
        end_pos = editor.index(tk.INSERT)
        # If the character immediately after cursor is a closing bracket, consume it too
        if editor.get(end_pos, f"{end_pos}+1c") == "]":
            end_pos = editor.index(f"{end_pos}+1c")

        if value.startswith("__NEW__:"):
            new_name = value.split(":", 1)[1]
            replacement = f"[@{new_name}]"
        else:
            replacement = f"[@{value}]"

        editor.delete(start_pos, end_pos)
        editor.insert(start_pos, replacement)
        editor.mark_set(tk.INSERT, f"{start_pos}+{len(replacement)}c")
        self.is_modified = True
        if self.on_modified:
            self.on_modified()
        self._apply_syntax_highlighting()

    # --- Markdown Table Auto-Formatter & Cell Navigation (Tab / Shift+Tab) -----

    def _on_source_tab(self, event=None):
        """Handle Tab in source editor: accept autocomplete if open, or auto-format/advance in Markdown tables."""
        if self._ac_popup and self._ac_popup.winfo_exists():
            self._accept_autocomplete()
            return "break"
        if self._handle_table_tab(direction=1):
            return "break"
        return None

    def _on_source_shift_tab(self, event=None):
        """Handle Shift+Tab in source editor: navigate backward and auto-format in Markdown tables."""
        if self._handle_table_tab(direction=-1):
            return "break"
        return None

    @staticmethod
    def _is_table_line(line: str) -> bool:
        s = line.strip()
        return s.startswith('|') and '|' in s[1:]

    @staticmethod
    def _parse_table_row(line: str):
        s = line.strip()
        if s.startswith('|'):
            s = s[1:]
        if s.endswith('|'):
            s = s[:-1]
        return [cell.strip() for cell in s.split('|')]

    @staticmethod
    def _is_separator_row(cells) -> bool:
        return bool(cells) and all(bool(re.match(r'^:?-+:?$', c.strip())) for c in cells if c.strip()) and any(c.strip() for c in cells)

    def _handle_table_tab(self, direction: int = 1) -> bool:
        """If cursor is inside a Markdown table, auto-pad/align all columns and jump to next/previous cell."""
        editor = self.source_editor
        try:
            insert_idx = editor.index(tk.INSERT)
            curr_line_no, curr_col_char = map(int, insert_idx.split('.'))
        except Exception:
            return False

        curr_line = editor.get(f"{curr_line_no}.0", f"{curr_line_no}.end")
        if not self._is_table_line(curr_line):
            return False

        total_lines = int(editor.index("end-1c").split('.')[0])
        first_line = curr_line_no
        while first_line > 1 and self._is_table_line(editor.get(f"{first_line - 1}.0", f"{first_line - 1}.end")):
            first_line -= 1
        last_line = curr_line_no
        while last_line < total_lines and self._is_table_line(editor.get(f"{last_line + 1}.0", f"{last_line + 1}.end")):
            last_line += 1

        raw_lines = [editor.get(f"{ln}.0", f"{ln}.end") for ln in range(first_line, last_line + 1)]
        parsed_rows = [self._parse_table_row(ln) for ln in raw_lines]
        num_cols = max((len(r) for r in parsed_rows), default=1)
        if num_cols < 1:
            return False

        sep_indices = set()
        col_alignments = ['left'] * num_cols
        for r_idx, row in enumerate(parsed_rows):
            while len(row) < num_cols:
                row.append('')
            if self._is_separator_row(row):
                sep_indices.add(r_idx)
                for c_idx, cell in enumerate(row):
                    c_str = cell.strip()
                    if c_str.startswith(':') and c_str.endswith(':'):
                        col_alignments[c_idx] = 'center'
                    elif c_str.endswith(':'):
                        col_alignments[c_idx] = 'right'
                    else:
                        col_alignments[c_idx] = 'left'

        # Determine active cell (rel_row, curr_col)
        rel_row = curr_line_no - first_line
        pipes_before = curr_line[:curr_col_char].count('|')
        curr_col = max(0, min(num_cols - 1, pipes_before - 1))

        # Compute target cell
        target_row = rel_row
        target_col = curr_col + direction

        if direction > 0:
            while target_col >= num_cols or target_row in sep_indices:
                if target_col >= num_cols:
                    target_col = 0
                    target_row += 1
                if target_row in sep_indices:
                    target_row += 1
            if target_row >= len(parsed_rows):
                parsed_rows.append(['' for _ in range(num_cols)])
                target_row = len(parsed_rows) - 1
                target_col = 0
        else:
            while target_col < 0 or target_row in sep_indices:
                if target_col < 0:
                    if target_row > 0:
                        target_row -= 1
                        target_col = num_cols - 1
                    else:
                        target_row = 0
                        target_col = 0
                        break
                if target_row in sep_indices:
                    if target_row > 0:
                        target_row -= 1
                    else:
                        target_row = 0
                        break

        # Calculate column widths across all non-separator rows
        col_widths = [3] * num_cols
        for r_idx, row in enumerate(parsed_rows):
            if r_idx in sep_indices:
                continue
            for c_idx in range(num_cols):
                col_widths[c_idx] = max(col_widths[c_idx], len(row[c_idx]))

        # Build formatted table lines
        formatted_lines = []
        for r_idx, row in enumerate(parsed_rows):
            cells_out = []
            if r_idx in sep_indices:
                for c_idx in range(num_cols):
                    w = max(3, col_widths[c_idx])
                    al = col_alignments[c_idx]
                    if al == 'center':
                        cells_out.append(':' + '-' * max(1, w - 2) + ':')
                    elif al == 'right':
                        cells_out.append('-' * max(1, w - 1) + ':')
                    else:
                        cells_out.append(':' + '-' * max(1, w - 1) if row[c_idx].startswith(':') else '-' * w)
            else:
                for c_idx in range(num_cols):
                    w = col_widths[c_idx]
                    val = row[c_idx]
                    al = col_alignments[c_idx]
                    if al == 'center':
                        cells_out.append(val.center(w))
                    elif al == 'right':
                        cells_out.append(val.rjust(w))
                    else:
                        cells_out.append(val.ljust(w))
            formatted_lines.append("| " + " | ".join(cells_out) + " |")

        new_table_text = "\n".join(formatted_lines)
        editor.delete(f"{first_line}.0", f"{last_line}.end")
        editor.insert(f"{first_line}.0", new_table_text)

        # Place cursor in target cell and highlight its text if non-empty
        target_doc_line = first_line + target_row
        cell_start_col = 2 + sum(col_widths[c] + 3 for c in range(target_col))
        cell_val = parsed_rows[target_row][target_col]
        al = col_alignments[target_col]
        w = col_widths[target_col]
        if al == 'center':
            leading_pad = (w - len(cell_val)) // 2
        elif al == 'right':
            leading_pad = w - len(cell_val)
        else:
            leading_pad = 0

        val_start = f"{target_doc_line}.{cell_start_col + leading_pad}"
        val_end = f"{target_doc_line}.{cell_start_col + leading_pad + len(cell_val)}"
        editor.tag_remove(tk.SEL, "1.0", tk.END)
        if cell_val:
            editor.tag_add(tk.SEL, val_start, val_end)
        editor.mark_set(tk.INSERT, val_end)
        editor.see(val_end)

        self.is_modified = True
        if self.on_modified:
            self.on_modified()
        self._apply_syntax_highlighting()
        return True


class OutlinePanel(ttk.Frame):
    """Multi-faceted Document Navigator — filterable by All, Headings, Anchors, Media/Tables, and Footnotes."""

    LEVEL_FG = {
        1: '#1a1a2e', 2: '#16213e', 3: '#1f4068',
        4: '#555555', 5: '#777777', 6: '#999999',
    }
    DARK_LEVEL_FG = {
        1: '#f8fafc', 2: '#e2e8f0', 3: '#cbd5e1',
        4: '#94a3b8', 5: '#64748b', 6: '#64748b',
    }

    CATEGORIES = (
        ('all', 'All'),
        ('headings', '§ H'),
        ('anchors', '⚓ Anc'),
        ('media', '⊞ Media'),
        ('footnotes', 'ᵃ Fn'),
    )

    def __init__(self, parent, on_heading_click=None, **kwargs):
        super().__init__(parent, **kwargs)
        self._on_heading_click = on_heading_click
        self._item_linenos = {}
        self._last_content = ""
        self._update_job = None
        self.category_var = tk.StringVar(value='all')
        self.filter_var = tk.StringVar(value='')
        self._setup_ui()

    def _setup_ui(self):
        header = ttk.Frame(self)
        header.pack(fill=tk.X, padx=4, pady=(6, 2))
        ttk.Label(header, text='Navigator', font=(SANS_FONT, 10, 'bold')).pack(side=tk.LEFT, padx=4)

        # Category filter bar with uniform columns to prevent clipping
        cat_bar = ttk.Frame(self)
        cat_bar.pack(fill=tk.X, padx=4, pady=(0, 3))
        for i in range(len(self.CATEGORIES)):
            cat_bar.columnconfigure(i, weight=1, uniform='nav_cats')
        cat_tips = {
            'all': "Display all structural items in the document including headings, anchors, tables, media, and footnotes.",
            'headings': "Filter navigator to only show Markdown headings (levels H1 through H6).",
            'anchors': "Filter navigator to display explicit cross-reference anchors and reference links.",
            'media': "Filter navigator to show tables, diagrams, and embedded image figures.",
            'footnotes': "Filter navigator to list all footnote references and footnote definitions."
        }
        for i, (key, label) in enumerate(self.CATEGORIES):
            rb = ttk.Radiobutton(
                cat_bar,
                text=label,
                value=key,
                variable=self.category_var,
                style='Toolbar.Toolbutton',
                command=self._refresh_from_cache,
            )
            rb.grid(row=0, column=i, sticky='ew', padx=1)
            ToolTip(rb, cat_tips.get(key, ""))

        # Live filter search entry
        filter_row = ttk.Frame(self)
        filter_row.pack(fill=tk.X, padx=6, pady=(0, 4))
        ttk.Label(filter_row, text='🔍', font=(SANS_FONT, 9)).pack(side=tk.LEFT, padx=(0, 3))
        self.filter_entry = ttk.Entry(filter_row, textvariable=self.filter_var)
        self.filter_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        clear_btn = ttk.Button(
            filter_row, text='✕', width=2, style='Toolbar.TButton',
            command=lambda: (self.filter_var.set(''), self._refresh_from_cache())
        )
        clear_btn.pack(side=tk.RIGHT, padx=(2, 0))
        ToolTip(clear_btn, "Clear search filter and display all items in active category.")
        self.filter_var.trace_add('write', lambda *_: self._refresh_from_cache())

        tree_frame = ttk.Frame(self)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        vsb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree = ttk.Treeview(tree_frame, show='tree',
                                  selectmode='browse', yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.config(command=self.tree.yview)

        self._configure_tags(is_dark=False)
        self.tree.bind('<<TreeviewSelect>>', self._on_select)

    def _configure_tags(self, is_dark=False):
        fg_map = self.DARK_LEVEL_FG if is_dark else self.LEVEL_FG
        for lvl in range(1, 7):
            self.tree.tag_configure(
                f'h{lvl}',
                foreground=fg_map.get(lvl, '#999999'),
                font=(SANS_FONT, max(11 - lvl + 1, 9),
                      'bold' if lvl <= 3 else 'normal')
            )
        self.tree.tag_configure(
            'anchor',
            foreground='#c4b5fd' if is_dark else '#6d28d9',
            font=(SANS_FONT, 9, 'bold')
        )
        self.tree.tag_configure(
            'ref',
            foreground='#93c5fd' if is_dark else '#2563eb',
            font=(SANS_FONT, 9)
        )
        self.tree.tag_configure(
            'media',
            foreground='#5eead4' if is_dark else '#0f766e',
            font=(SANS_FONT, 9)
        )
        self.tree.tag_configure(
            'footnote',
            foreground='#fcd34d' if is_dark else '#b45309',
            font=(SANS_FONT, 9)
        )
        self.tree.tag_configure(
            'empty',
            foreground='#94a3b8' if is_dark else '#aaaaaa',
            font=(SANS_FONT, 9, 'italic')
        )

    def apply_theme(self, theme: dict):
        """Synchronize navigator colors with active theme."""
        bg = theme.get('source_bg', '#ffffff')
        is_dark = _is_dark_color(bg)
        self._configure_tags(is_dark=is_dark)

    def schedule_update(self, content: str):
        """Debounced rebuild (400 ms)."""
        self._last_content = content
        if self._update_job:
            self.after_cancel(self._update_job)
        self._update_job = self.after(400, lambda: self.update(content))

    def _refresh_from_cache(self):
        self.update(self._last_content)

    def update(self, content: str):
        """Immediately rebuild the navigator tree from document content."""
        self._update_job = None
        self._last_content = content or ""
        self.tree.delete(*self.tree.get_children())
        self._item_linenos.clear()

        cat = self.category_var.get()
        query = self.filter_var.get().strip().lower()

        items = []  # (lineno, category, tag, level_or_0, label)
        in_code_block = False
        in_table = False
        table_start_line = 0
        table_rows_count = 0
        table_cols_count = 0

        lines = self._last_content.split('\n')
        # Pre-count unified & legacy cross-reference/anchor tags outside code blocks
        anc_totals: Dict[str, int] = {}
        anc_seen_counts: Dict[str, int] = {}
        _in_code_pre = False
        _tag_pat_pre = re.compile(r'\[@(?:(?:anchor|def):\s*)?([^\]\n]+)\]', re.IGNORECASE)
        for _ln in lines:
            if _ln.strip().startswith('```'):
                _in_code_pre = not _in_code_pre
                continue
            if _in_code_pre:
                continue
            for _m in _tag_pat_pre.finditer(_ln):
                _nm = _m.group(1).strip()
                if _nm:
                    _nk = _normalize_anchor_key(_nm)
                    anc_totals[_nk] = anc_totals.get(_nk, 0) + 1

        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith('```'):
                if in_table:
                    items.append((table_start_line, 'media', 'media', 0, f"⊞ Table ({table_rows_count}×{table_cols_count})  [L{table_start_line}]"))
                    in_table = False
                in_code_block = not in_code_block
                continue
            if in_code_block:
                continue

            # Tables
            if '|' in line and stripped.startswith('|'):
                cells = [c.strip() for c in stripped.strip('|').split('|')]
                if not in_table:
                    in_table = True
                    table_start_line = lineno
                    table_rows_count = 1
                    table_cols_count = len(cells)
                else:
                    if not _is_md_table_sep_row(cells):
                        table_rows_count += 1
                    table_cols_count = max(table_cols_count, len(cells))
            else:
                if in_table:
                    items.append((table_start_line, 'media', 'media', 0, f"⊞ Table ({table_rows_count}×{table_cols_count})  [L{table_start_line}]"))
                    in_table = False

            # Headings
            m_h = re.match(r'^(#{1,6})\s+(.+)', line)
            if m_h:
                lvl = len(m_h.group(1))
                text = m_h.group(2).strip()
                items.append((lineno, 'headings', f'h{lvl}', lvl, f"{'#' * lvl} {text}"))

            # Anchors & References (unified ring)
            for m_tag in re.finditer(r'\[@(?:(anchor|def):\s*)?([^\]\n]+)\]', line, re.IGNORECASE):
                is_legacy_def = bool(m_tag.group(1))
                name = m_tag.group(2).strip()
                if not name:
                    continue
                norm = _normalize_anchor_key(name)
                anc_seen_counts[norm] = anc_seen_counts.get(norm, 0) + 1
                occ_idx = anc_seen_counts[norm]
                total_cnt = anc_totals.get(norm, 1)
                count_badge = f" ({occ_idx}/{total_cnt})" if total_cnt > 1 else ""
                tag_style = 'anchor' if (is_legacy_def or occ_idx == 1) else 'ref'
                items.append((lineno, 'anchors', tag_style, 0, f"⚓ [@{name}]{count_badge}  [L{lineno}]"))

            # Images & Display Math
            for m_img in re.finditer(r'!\[([^\]]*)\]\(([^)]+)\)', line):
                alt = m_img.group(1).strip() or os.path.basename(m_img.group(2).strip()) or "image"
                items.append((lineno, 'media', 'media', 0, f"🖼 Image: {alt}  [L{lineno}]"))
            if stripped.startswith('$$'):
                items.append((lineno, 'media', 'media', 0, f"∑ Math Block  [L{lineno}]"))

            # Footnotes
            m_fndef = re.match(r'^\[\^([^\]]+)\]:\s*(.+)$', stripped)
            if m_fndef:
                fid = m_fndef.group(1).strip()
                fbody = m_fndef.group(2).strip()
                preview = (fbody[:28] + '…') if len(fbody) > 28 else fbody
                items.append((lineno, 'footnotes', 'footnote', 0, f"ᵃ [^{fid}]: {preview}"))
            else:
                for m_fnref in re.finditer(r'\[\^([^\]\n]+)\](?!:)', line):
                    fid = m_fnref.group(1).strip()
                    items.append((lineno, 'footnotes', 'ref', 0, f"ᵃ Cite [^{fid}]  [L{lineno}]"))

        if in_table:
            items.append((table_start_line, 'media', 'media', 0, f"⊞ Table ({table_rows_count}×{table_cols_count})  [L{table_start_line}]"))

        # Filter by category and search query
        filtered = [
            it for it in items
            if (cat == 'all' or it[1] == cat) and (not query or query in it[4].lower())
        ]

        if not filtered:
            self.tree.insert('', tk.END, text='(no matching items)', tags=('empty',))
            return

        # Hierarchical tree when showing Headings (or All without search filter)
        if cat == 'headings' and not query:
            stack = []
            for lineno, _, tag, level, label in filtered:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                indent = '  ' * (level - 1)
                parent_iid = stack[-1][1] if stack else ''
                iid = self.tree.insert(parent_iid, tk.END, text=f"{indent}{label}",
                                       tags=(tag,), open=True)
                stack.append((level, iid))
                self._item_linenos[iid] = lineno
        else:
            for lineno, item_cat, tag, level, label in filtered:
                indent = '  ' * max(0, level - 1) if item_cat == 'headings' else ''
                iid = self.tree.insert('', tk.END, text=f"{indent}{label}", tags=(tag,), open=True)
                self._item_linenos[iid] = lineno

    def _on_select(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        lineno = self._item_linenos.get(sel[0])
        if lineno and self._on_heading_click:
            self._on_heading_click(lineno)


class PageNavigatorPanel(ttk.Frame):
    """Toggleable sidebar displaying proportional page thumbnail previews and page actions."""

    def __init__(self, parent, on_page_select=None, on_toggle_orientation=None,
                 on_insert_break=None, on_remove_break=None, on_auto_paginate=None, **kwargs):
        super().__init__(parent, **kwargs)
        self._on_page_select = on_page_select
        self._on_toggle_orientation = on_toggle_orientation
        self._on_insert_break = on_insert_break
        self._on_remove_break = on_remove_break
        self._on_auto_paginate = on_auto_paginate

        self._theme: Dict[str, Any] = {}
        self._last_content: str = ""
        self._last_active_line: int = 1
        self._update_job = None
        self._active_page: int = 1
        self._card_refs: Dict[int, Dict[str, Any]] = {}
        self._last_render_sig = None

        self._setup_ui()

    def _setup_ui(self):
        hdr = ttk.Frame(self)
        hdr.pack(fill=tk.X, padx=6, pady=(6, 2))
        self._header_lbl = ttk.Label(hdr, text="Pages (1)", font=(SANS_FONT or 'Segoe UI', 10, 'bold'))
        self._header_lbl.pack(side=tk.LEFT)
        self._subtitle_lbl = ttk.Label(
            self, text="Continuous Scroll", font=(SANS_FONT or 'Segoe UI', 8), foreground='#64748b'
        )
        self._subtitle_lbl.pack(fill=tk.X, padx=6, pady=(0, 4))

        act_bar = ttk.Frame(self)
        act_bar.pack(fill=tk.X, padx=4, pady=(0, 4))
        for i in range(3):
            act_bar.columnconfigure(i, weight=1, uniform='pg_act')

        b_brk = ttk.Button(
            act_bar, text="+ Break", style='Toolbar.TButton',
            command=lambda: self._on_insert_break() if self._on_insert_break else None,
        )
        b_brk.grid(row=0, column=0, sticky='ew', padx=1)
        ToolTip(b_brk, "Insert a page break at cursor (Ctrl+Enter).")

        b_ori = ttk.Button(
            act_bar, text="⟳ Orient", style='Toolbar.TButton',
            command=lambda: self._on_toggle_orientation(None) if self._on_toggle_orientation else None,
        )
        b_ori.grid(row=0, column=1, sticky='ew', padx=1)
        ToolTip(b_ori, "Toggle active page between Portrait and Landscape.")

        b_auto = ttk.Button(
            act_bar, text="Auto-Split", style='Toolbar.TButton',
            command=lambda: self._on_auto_paginate() if self._on_auto_paginate else None,
        )
        b_auto.grid(row=0, column=2, sticky='ew', padx=1)
        ToolTip(b_auto, "Automatically split document into pages based on active page size and margins.")

        list_wrap = ttk.Frame(self)
        list_wrap.pack(fill=tk.BOTH, expand=True)

        self._vsb = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL)
        self._vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self._canvas = tk.Canvas(
            list_wrap, highlightthickness=0, bd=0, yscrollcommand=self._vsb.set,
            bg='#e2e8f0',
        )
        self._canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._vsb.config(command=self._canvas.yview)

        self._cards_frame = tk.Frame(self._canvas, bg='#e2e8f0')
        self._canvas_win = self._canvas.create_window((0, 0), window=self._cards_frame, anchor='nw')

        self._cards_frame.bind(
            '<Configure>',
            lambda e: self._canvas.configure(scrollregion=self._canvas.bbox('all')),
        )
        self._canvas.bind(
            '<Configure>',
            lambda e: self._canvas.itemconfigure(self._canvas_win, width=max(160, e.width)),
        )
        self._bind_wheel(self._canvas)
        self._bind_wheel(self._cards_frame)

    def _bind_wheel(self, widget: tk.Misc):
        def _on_wheel(event):
            d = getattr(event, 'delta', 0)
            if d:
                units = int(-d / 40)
                if units == 0:
                    units = -1 if d > 0 else 1
            elif getattr(event, 'num', None) == 4:
                units = -3
            elif getattr(event, 'num', None) == 5:
                units = 3
            else:
                units = 0
            if units:
                self._canvas.yview_scroll(units, 'units')
            return 'break'

        widget.bind('<MouseWheel>', _on_wheel, add='+')
        widget.bind('<Button-4>', _on_wheel, add='+')
        widget.bind('<Button-5>', _on_wheel, add='+')

    def apply_theme(self, theme: dict):
        self._theme = dict(theme or {})
        desk_bg = self._theme.get('desk_bg', '#dcd6e8')
        dark = _is_dark_color(desk_bg)
        panel_bg = _shade_color(desk_bg, -0.08 if dark else -0.04)
        try:
            self._canvas.config(bg=panel_bg)
            self._cards_frame.config(bg=panel_bg)
            self._subtitle_lbl.config(foreground='#94a3b8' if dark else '#64748b')
        except Exception:
            pass
        if self._last_content:
            self._last_render_sig = None
            self.update(self._last_content, self._theme, active_line=self._last_active_line)

    def schedule_update(self, content: str, theme: Optional[dict] = None, active_line: int = 1):
        self._last_content = content or ""
        if theme is not None:
            self._theme = dict(theme)
        self._last_active_line = active_line
        if self._update_job:
            try:
                self.after_cancel(self._update_job)
            except Exception:
                pass
        self._update_job = self.after(250, lambda: self.update(self._last_content, self._theme, self._last_active_line))

    @staticmethod
    def _resolve_active_page_num(pages: List[Dict[str, Any]], active_line: int) -> int:
        if not pages:
            return 1
        line = max(1, int(active_line or 1))
        for p in reversed(pages):
            anchor_ln = p['break_line'] if p.get('break_line') is not None else p['start_line']
            if line >= anchor_ln:
                return p['page_num']
        return pages[0]['page_num']

    def highlight_active_page(self, page_num: int):
        """Highlight the active page card border/badge without rebuilding all thumbnails."""
        self._active_page = int(page_num or 1)
        accent = self._theme.get('accent_purple', '#5b21b6')
        desk_bg = self._theme.get('desk_bg', '#dcd6e8')
        dark = _is_dark_color(desk_bg)
        panel_bg = _shade_color(desk_bg, -0.08 if dark else -0.04)
        idle_border = '#475569' if dark else '#94a3b8'
        active_card_bg = '#2a1f3d' if dark else '#ede9fe'
        idle_fg = '#e2e8f0' if dark else '#334155'
        active_fg = '#e9d5ff' if dark else accent

        for pnum, ref in self._card_refs.items():
            is_act = (pnum == self._active_page)
            try:
                ref['card'].config(bg=active_card_bg if is_act else panel_bg)
                ref['footer'].config(bg=active_card_bg if is_act else panel_bg)
                ref['lbl'].config(
                    bg=active_card_bg if is_act else panel_bg,
                    fg=active_fg if is_act else idle_fg,
                    font=(SANS_FONT or 'Segoe UI', 8, 'bold' if is_act else 'normal'),
                )
                ref['wc_lbl'].config(bg=active_card_bg if is_act else panel_bg)
                ref['canvas'].config(bg=active_card_bg if is_act else panel_bg)
                ref['canvas'].itemconfigure(
                    ref['border_id'],
                    outline=accent if is_act else idle_border,
                    width=2 if is_act else 1,
                )
            except Exception:
                pass

    def _draw_thumbnail_vectors(self, canvas: tk.Canvas, cw: int, ch: int,
                                page: Dict[str, Any], is_dark_page: bool, accent: str) -> int:
        pad = 6
        sx0, sy0, sx1, sy1 = pad, pad, cw - pad, ch - pad
        page_bg = self._theme.get('visual_bg', '#ffffff')
        desk_bg = self._theme.get('desk_bg', '#dcd6e8')
        shadow_col = _shade_color(desk_bg, -0.35 if _is_dark_color(desk_bg) else -0.22)
        canvas.create_rectangle(sx0 + 2, sy0 + 2, sx1 + 2, sy1 + 2, fill=shadow_col, outline='')
        border_id = canvas.create_rectangle(sx0, sy0, sx1, sy1, fill=page_bg, outline='#94a3b8', width=1)

        ix0, ix1 = sx0 + 8, sx1 - 8
        iw = max(20, ix1 - ix0)
        y = sy0 + 9
        max_y = sy1 - 7

        head_col = '#e2e8f0' if is_dark_page else '#3b0764'
        text_col = '#64748b' if is_dark_page else '#94a3b8'
        code_bg = '#1e293b' if is_dark_page else '#e2e8f0'
        tbl_col = '#475569' if is_dark_page else '#cbd5e1'
        img_bg = '#334155' if is_dark_page else '#f1f5f9'

        fence_state = None
        active_align = 'left'
        in_tbl = False
        tbl_rows = 0

        for line in page.get('lines', []):
            if y >= max_y:
                break
            s = line.strip()
            if _DOC_LAYOUT_RE.match(line) or parse_pagebreak_directive(line) is not None:
                continue

            if fence_state is None:
                mf = _FENCE_OPEN_RE.match(line)
                if mf:
                    fence_state = (mf.group(1)[0], len(mf.group(1)))
                    if y + 12 <= max_y:
                        canvas.create_rectangle(ix0, y, ix1, y + 11, fill=code_bg, outline='')
                        canvas.create_line(ix0 + 3, y + 4, ix0 + iw * 0.55, y + 4, fill=text_col, width=1)
                        canvas.create_line(ix0 + 3, y + 8, ix0 + iw * 0.4, y + 8, fill=text_col, width=1)
                        y += 14
                    continue
            else:
                if _match_fence_close(line, fence_state[0], fence_state[1]):
                    fence_state = None
                continue

            m_single = _ALIGN_SINGLE_RE.match(line)
            if m_single:
                line_align = m_single.group(2).lower()
                scan = m_single.group(3).strip()
            else:
                m_open = _ALIGN_OPEN_RE.match(line)
                if m_open:
                    active_align = m_open.group(1).lower()
                    continue
                if _ALIGN_CLOSE_RE.match(line):
                    active_align = 'left'
                    continue
                line_align = active_align
                scan = s

            if scan.startswith('|') and scan.endswith('|'):
                in_tbl = True
                tbl_rows += 1
                continue
            elif in_tbl:
                th = min(22, max(12, tbl_rows * 4))
                if y + th <= max_y:
                    canvas.create_rectangle(ix0, y, ix1, y + th, outline=tbl_col, fill='')
                    for gx in (0.33, 0.66):
                        canvas.create_line(ix0 + iw * gx, y, ix0 + iw * gx, y + th, fill=tbl_col)
                    canvas.create_line(ix0, y + th * 0.45, ix1, y + th * 0.45, fill=tbl_col)
                    y += th + 4
                in_tbl = False
                tbl_rows = 0
                if y >= max_y:
                    break

            if not scan:
                y += 3
                continue

            if scan in ('---', '***', '___'):
                canvas.create_line(ix0, y + 2, ix1, y + 2, fill=tbl_col, width=1)
                y += 6
                continue

            if re.search(r'!\[[^\]]*\]\([^)]+\)|<img\s+[^>]*src\s*=', scan, re.IGNORECASE):
                ih_px = 20
                if y + ih_px <= max_y:
                    rw = int(iw * 0.7)
                    rx0 = ix0 + (iw - rw) // 2
                    canvas.create_rectangle(rx0, y, rx0 + rw, y + ih_px, fill=img_bg, outline=tbl_col)
                    canvas.create_line(rx0 + 4, y + ih_px - 3, rx0 + rw * 0.4, y + 7, fill=accent)
                    canvas.create_line(rx0 + rw * 0.4, y + 7, rx0 + rw * 0.65, y + ih_px - 5, fill=accent)
                    canvas.create_line(rx0 + rw * 0.65, y + ih_px - 5, rx0 + rw - 4, y + 10, fill=accent)
                    y += ih_px + 4
                continue

            hm = re.match(r'^(#{1,6})\s+(.+)$', scan)
            if hm:
                lvl = len(hm.group(1))
                frac = min(0.92, max(0.35, len(hm.group(2)) / 36.0))
                bw = int(iw * frac)
                if line_align == 'center':
                    bx0 = ix0 + (iw - bw) // 2
                elif line_align == 'right':
                    bx0 = ix1 - bw
                else:
                    bx0 = ix0
                bar_h = 3 if lvl <= 2 else 2
                canvas.create_rectangle(bx0, y, bx0 + bw, y + bar_h, fill=head_col, outline='')
                y += bar_h + 4
                continue

            frac = min(1.0, max(0.28, len(scan) / 55.0))
            bw = int(iw * frac)
            if line_align == 'center':
                bx0 = ix0 + (iw - bw) // 2
            elif line_align == 'right':
                bx0 = ix1 - bw
            else:
                bx0 = ix0
            canvas.create_line(bx0, y + 1, bx0 + bw, y + 1, fill=text_col, width=1.5)
            y += 4

        if in_tbl and y + 12 <= max_y:
            th = min(22, max(12, tbl_rows * 4))
            canvas.create_rectangle(ix0, y, ix1, y + th, outline=tbl_col, fill='')
            for gx in (0.33, 0.66):
                canvas.create_line(ix0 + iw * gx, y, ix0 + iw * gx, y + th, fill=tbl_col)
            canvas.create_line(ix0, y + th * 0.45, ix1, y + th * 0.45, fill=tbl_col)

        return border_id

    def _show_card_context_menu(self, event, page_num: int, orientation: str):
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(
            label=f"Jump to Page {page_num}",
            command=lambda p=page_num: self._on_page_select(p) if self._on_page_select else None,
        )
        target_ori = 'portrait' if orientation == 'landscape' else 'landscape'
        menu.add_command(
            label=f"Switch to {target_ori.title()}",
            command=lambda p=page_num, o=target_ori: (
                self._on_toggle_orientation(p, o) if self._on_toggle_orientation else None
            ),
        )
        menu.add_command(
            label="Insert Page Break After",
            command=lambda p=page_num: self._on_insert_break(p) if self._on_insert_break else None,
        )
        if page_num >= 2:
            menu.add_separator()
            menu.add_command(
                label="Remove Page Break",
                command=lambda p=page_num: self._on_remove_break(p) if self._on_remove_break else None,
            )
        menu.tk_popup(event.x_root, event.y_root)

    def update(self, content: str, theme: Optional[dict] = None, active_line: int = 1):
        self._update_job = None
        self._last_content = content or ""
        self._last_active_line = active_line
        if theme is not None:
            self._theme = dict(theme)

        def_ps = self._theme.get('page_size', 'Letter')
        def_mg = self._theme.get('page_margin', 'Normal')
        info = parse_document_pages(self._last_content, default_page_size=def_ps, default_margin=def_mg)
        layout = info['layout']
        pages = info['pages']
        active_p = self._resolve_active_page_num(pages, active_line)

        self._header_lbl.config(text=f"Pages ({len(pages)})")
        t_label = ARTICLE_TYPES.get(layout['type'], {}).get('label', layout['type'].title())
        self._subtitle_lbl.config(text=f"{t_label}  •  {layout['page_size']}  •  {layout['margin']}")

        desk_bg = self._theme.get('desk_bg', '#dcd6e8')
        page_bg = self._theme.get('visual_bg', '#ffffff')
        accent = self._theme.get('accent_purple', '#5b21b6')
        dark_desk = _is_dark_color(desk_bg)
        dark_page = _is_dark_color(page_bg)
        panel_bg = _shade_color(desk_bg, -0.08 if dark_desk else -0.04)

        render_sig = (
            tuple(
                (p['page_num'], p['orientation'], p['page_size'], p['word_count'], tuple(p['lines'][:30]))
                for p in pages
            ),
            desk_bg, page_bg, accent, layout['type'], layout['page_size'], layout['margin'],
        )
        if render_sig == self._last_render_sig and self._card_refs:
            self.highlight_active_page(active_p)
            return
        self._last_render_sig = render_sig

        for w in self._cards_frame.winfo_children():
            w.destroy()
        self._card_refs.clear()

        muted_fg = '#94a3b8' if dark_desk else '#64748b'
        badge_bg = '#3b2459' if dark_desk else '#e0e7ff'
        badge_fg = '#e9d5ff' if dark_desk else '#3730a3'

        for p in pages:
            pnum = p['page_num']
            ori = p['orientation']
            cw, ch = (146, 104) if ori == 'landscape' else (108, 146)

            card = tk.Frame(self._cards_frame, bg=panel_bg, padx=6, pady=6, cursor='hand2')
            card.pack(fill=tk.X, padx=6, pady=4)

            cv = tk.Canvas(card, width=cw, height=ch, bg=panel_bg, highlightthickness=0, bd=0, cursor='hand2')
            cv.pack(anchor=tk.CENTER)
            border_id = self._draw_thumbnail_vectors(cv, cw, ch, p, dark_page, accent)

            footer = tk.Frame(card, bg=panel_bg)
            footer.pack(fill=tk.X, pady=(4, 0))

            pg_lbl = tk.Label(
                footer, text=f"Page {pnum}", bg=panel_bg,
                fg='#e2e8f0' if dark_desk else '#334155',
                font=(SANS_FONT or 'Segoe UI', 8),
            )
            pg_lbl.pack(side=tk.LEFT)

            target_ori = 'portrait' if ori == 'landscape' else 'landscape'
            ori_badge = tk.Button(
                footer,
                text="L" if ori == 'landscape' else "P",
                bg=badge_bg, fg=badge_fg,
                activebackground=_shade_color(badge_bg, -0.08), activeforeground=badge_fg,
                relief=tk.FLAT, bd=0, padx=5, pady=0, cursor='hand2', takefocus=0,
                font=(SANS_FONT or 'Segoe UI', 7, 'bold'),
                command=lambda pn=pnum, to=target_ori: (
                    self._on_toggle_orientation(pn, to) if self._on_toggle_orientation else None
                ),
            )
            ori_badge.pack(side=tk.RIGHT, padx=(3, 0))
            ToolTip(ori_badge, f"Page {pnum} is {ori.title()}. Click to switch to {target_ori.title()}.")

            wc_lbl = tk.Label(
                footer, text=f"{p['word_count']}w", bg=panel_bg, fg=muted_fg,
                font=(SANS_FONT or 'Segoe UI', 7),
            )
            wc_lbl.pack(side=tk.RIGHT, padx=(2, 2))

            for w in (card, cv, footer, pg_lbl, wc_lbl):
                w.bind('<Button-1>', lambda e, pn=pnum: self._on_page_select(pn) if self._on_page_select else None)
                w.bind('<Button-3>', lambda e, pn=pnum, o=ori: self._show_card_context_menu(e, pn, o))
                self._bind_wheel(w)
            ori_badge.bind('<Button-3>', lambda e, pn=pnum, o=ori: self._show_card_context_menu(e, pn, o))
            self._bind_wheel(ori_badge)

            self._card_refs[pnum] = {
                'card': card,
                'canvas': cv,
                'border_id': border_id,
                'footer': footer,
                'lbl': pg_lbl,
                'wc_lbl': wc_lbl,
            }

        self.highlight_active_page(active_p)


class DockedFindReplaceBar(ttk.Frame):
    """Non-blocking docked Find & Replace bar at the top of the editor area.
    Operates seamlessly across both Source Mode and Visual Mode with live match
    highlighting, match counter, case/regex toggles, and Replace / Replace All.
    """

    def __init__(self, parent, notepad, **kwargs):
        super().__init__(parent, padding=(6, 4), **kwargs)
        self.notepad = notepad
        self.is_visible = False
        self.replace_visible = False
        self.find_var = tk.StringVar()
        self.replace_var = tk.StringVar()
        self.case_var = tk.BooleanVar(value=False)
        self.regex_var = tk.BooleanVar(value=False)
        self._matches = []  # List of (start_idx, end_idx)
        self._active_idx = -1
        self._setup_ui()

    def _setup_ui(self):
        # Row 1: Find controls (close button packed right first to avoid occlusion)
        self.find_row = ttk.Frame(self)
        self.find_row.pack(fill=tk.X, pady=1)

        close_btn = ttk.Button(self.find_row, text="✕", width=3, style="Toolbar.TButton", command=self.hide)
        close_btn.pack(side=tk.RIGHT, padx=2)
        ToolTip(close_btn, "Close Find & Replace bar (Escape).")

        ttk.Label(self.find_row, text="Find:", width=6).pack(side=tk.LEFT)
        self.find_entry = ttk.Entry(self.find_row, textvariable=self.find_var, width=22)
        self.find_entry.pack(side=tk.LEFT, padx=(0, 4))

        prev_btn = ttk.Button(self.find_row, text="▲", width=3, style="Toolbar.TButton", command=self.find_prev)
        prev_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(prev_btn, "Navigate to previous search match in document (Shift+Enter).")

        next_btn = ttk.Button(self.find_row, text="▼", width=3, style="Toolbar.TButton", command=self.find_next)
        next_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(next_btn, "Navigate to next search match in document (Enter / F3).")

        case_cb = ttk.Checkbutton(self.find_row, text="Aa", variable=self.case_var,
                                  style="Toolbar.Toolbutton", command=self._on_query_change)
        case_cb.pack(side=tk.LEFT, padx=2)
        ToolTip(case_cb, "Toggle case-sensitive search matching.")

        regex_cb = ttk.Checkbutton(self.find_row, text=".*", variable=self.regex_var,
                                   style="Toolbar.Toolbutton", command=self._on_query_change)
        regex_cb.pack(side=tk.LEFT, padx=2)
        ToolTip(regex_cb, "Enable regular expression search pattern matching.")

        self.toggle_rep_btn = ttk.Button(
            self.find_row, text="⇄ Replace", style="Toolbar.TButton",
            command=self.toggle_replace_row
        )
        self.toggle_rep_btn.pack(side=tk.LEFT, padx=4)
        ToolTip(self.toggle_rep_btn, "Expand or collapse the text replacement input row.")

        self.count_label = ttk.Label(self.find_row, text="", foreground="#64748b", font=(SANS_FONT, 9))
        self.count_label.pack(side=tk.LEFT, padx=8)

        # Row 2: Replace controls (packed when replace_visible is True)
        self.replace_row = ttk.Frame(self)
        ttk.Label(self.replace_row, text="Replace:", width=8).pack(side=tk.LEFT)
        self.replace_entry = ttk.Entry(self.replace_row, textvariable=self.replace_var, width=22)
        self.replace_entry.pack(side=tk.LEFT, padx=(0, 4))

        rep_btn = ttk.Button(self.replace_row, text="Replace", style="Toolbar.TButton", command=self.replace_one)
        rep_btn.pack(side=tk.LEFT, padx=2)
        ToolTip(rep_btn, "Replace the currently focused match with replacement text.")

        rep_all_btn = ttk.Button(self.replace_row, text="Replace All", style="Toolbar.TButton", command=self.replace_all)
        rep_all_btn.pack(side=tk.LEFT, padx=2)
        ToolTip(rep_all_btn, "Replace all occurrences throughout the entire document.")

        # Bindings
        self.find_var.trace_add("write", lambda *_: self._on_query_change())
        self.find_entry.bind("<Return>", lambda e: self.find_next())
        self.find_entry.bind("<Shift-Return>", lambda e: self.find_prev())
        self.find_entry.bind("<Escape>", lambda e: self.hide())
        self.replace_entry.bind("<Return>", lambda e: self.replace_one())
        self.replace_entry.bind("<Escape>", lambda e: self.hide())

    def _active_text_widget(self):
        tab = self.notepad.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            return None
        return getattr(tab, 'source_editor', None)

    def _ensure_highlight_tags(self, widget):
        if not widget:
            return
        dark = _is_dark_color(self.notepad.theme.get('source_bg', '#ffffff'))
        match_bg = "#78350f" if dark else "#fde68a"
        match_fg = "#fef3c7" if dark else "#1e293b"
        active_bg = "#ea580c" if dark else "#f97316"
        active_fg = "#ffffff"
        widget.tag_configure("find_match", background=match_bg, foreground=match_fg)
        widget.tag_configure("find_active", background=active_bg, foreground=active_fg)
        widget.tag_raise("find_match")
        widget.tag_raise("find_active")
        try:
            widget.tag_raise("sel")
        except tk.TclError:
            pass

    def clear_highlights(self):
        for tab in getattr(self.notepad, 'tabs', ()):
            if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
                continue
            for w in (getattr(tab, 'source_editor', None), getattr(getattr(tab, 'visual_viewer', None), 'text_widget', None)):
                if w:
                    try:
                        w.tag_remove("find_match", "1.0", tk.END)
                        w.tag_remove("find_active", "1.0", tk.END)
                    except Exception:
                        pass

    def show(self, replace_mode=False):
        if not self.is_visible:
            self.pack(before=self.notepad.notebook, fill=tk.X, padx=2, pady=(2, 2))
            self.is_visible = True
        if replace_mode and not self.replace_visible:
            self.replace_row.pack(fill=tk.X, pady=(2, 1))
            self.replace_visible = True
        elif not replace_mode and self.replace_visible:
            self.replace_row.pack_forget()
            self.replace_visible = False

        # Pre-populate search with selected text if short single-line selection exists
        w = self._active_text_widget()
        if w:
            try:
                if w.tag_ranges(tk.SEL):
                    sel = w.get(tk.SEL_FIRST, tk.SEL_LAST)
                    if sel and '\n' not in sel and len(sel) <= 120:
                        self.find_var.set(sel)
            except tk.TclError:
                pass

        self.find_entry.focus_set()
        self.find_entry.selection_range(0, tk.END)
        self._on_query_change()

    def toggle_replace_row(self):
        if self.replace_visible:
            self.replace_row.pack_forget()
            self.replace_visible = False
        else:
            self.replace_row.pack(fill=tk.X, pady=(2, 1))
            self.replace_visible = True
            self.replace_entry.focus_set()

    def hide(self):
        self.clear_highlights()
        if self.is_visible:
            self.pack_forget()
            self.is_visible = False
        self.notepad._focus_active_editor()
        return "break"

    def _on_query_change(self):
        self.clear_highlights()
        self._matches.clear()
        self._active_idx = -1

        query = self.find_var.get()
        tab = self.notepad.current_tab
        if not query or not tab:
            self.count_label.config(text="")
            return

        flags = 0 if self.case_var.get() else re.IGNORECASE
        try:
            pattern = query if self.regex_var.get() else re.escape(query)
            compiled = re.compile(pattern, flags)
        except re.error:
            self.count_label.config(text="Invalid regex")
            return

        # Spreadsheet Tab Search
        if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            for (r, c) in sorted(tab.engine.raw_cells.keys()):
                raw_val = tab.engine.get_raw(r, c)
                comp_val = str(tab.engine.get_value(r, c))
                if (raw_val and compiled.search(raw_val)) or (comp_val and compiled.search(comp_val)):
                    self._matches.append((r, c))

            if not self._matches:
                self.count_label.config(text="No matches")
                return

            self._active_idx = 0
            self._highlight_active_match()
            return

        # Document Tab Search
        w = self._active_text_widget()
        if not w:
            self.count_label.config(text="")
            return

        self._ensure_highlight_tags(w)
        content = w.get("1.0", "end-1c")

        # Map character offsets to line.column, adjusting for embedded windows and skipping elided spans in Visual Mode
        lines = content.split('\n')
        line_starts = []
        offset = 0
        for ln in lines:
            line_starts.append(offset)
            offset += len(ln) + 1

        win_cols_by_line: Dict[int, List[int]] = {}
        for win in getattr(tab, '_embedded_windows', ()):
            try:
                w_idx = w.index(str(win))
                wl, wc = map(int, w_idx.split('.'))
                win_cols_by_line.setdefault(wl, []).append(wc)
            except Exception:
                pass
        for wc_list in win_cols_by_line.values():
            wc_list.sort()

        is_visual = (getattr(tab, 'current_mode', 'source') == 'visual')
        elide_tags = {'syn_fmt_elide', 'syn_align_tag', 'syn_block_elide', 'syn_delimiter'}

        for m in compiled.finditer(content):
            if m.start() == m.end():
                continue
            s_line_idx = bisect.bisect_right(line_starts, m.start()) - 1
            e_line_idx = bisect.bisect_right(line_starts, max(m.start(), m.end() - 1)) - 1
            s_col = m.start() - line_starts[s_line_idx]
            e_col = m.end() - line_starts[e_line_idx]
            s_ln = s_line_idx + 1
            e_ln = e_line_idx + 1
            if s_ln in win_cols_by_line and '\ufffc' not in lines[s_line_idx]:
                s_col += sum(1 for wc in win_cols_by_line[s_ln] if wc <= s_col)
            if e_ln in win_cols_by_line and '\ufffc' not in lines[e_line_idx]:
                e_col += sum(1 for wc in win_cols_by_line[e_ln] if wc <= e_col)
            s_idx = f"{s_ln}.{s_col}"
            e_idx = f"{e_ln}.{e_col}"
            if is_visual:
                try:
                    if (elide_tags & set(w.tag_names(s_idx))) or any(w.tag_nextrange(et, s_idx, e_idx) for et in elide_tags):
                        continue
                except tk.TclError:
                    pass
            self._matches.append((s_idx, e_idx))
            w.tag_add("find_match", s_idx, e_idx)

        if not self._matches:
            self.count_label.config(text="No matches")
            return

        self._active_idx = 0
        self._highlight_active_match()

    def _highlight_active_match(self):
        tab = self.notepad.current_tab
        if not tab or not self._matches or self._active_idx < 0:
            return

        if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            r, c = self._matches[self._active_idx]
            tab.grid_widget.active_cell = (r, c)
            tab.grid_widget.sel_start = (r, c)
            tab.grid_widget.sel_end = (r, c)
            tab.grid_widget._ensure_cell_visible(r, c)
            tab.grid_widget._notify_select()
            tab.grid_widget.redraw()
            ref = cell_to_ref(r, c) if SPREADSHEET_AVAILABLE else f"R{r+1}C{c+1}"
            self.count_label.config(text=f"{self._active_idx + 1} of {len(self._matches)} (Cell {ref})")
            return

        w = self._active_text_widget()
        if not w:
            return
        w.tag_remove("find_active", "1.0", tk.END)
        s_idx, e_idx = self._matches[self._active_idx]
        w.tag_add("find_active", s_idx, e_idx)
        w.see(s_idx)
        if w is getattr(self.notepad.current_tab, 'source_editor', None):
            w.mark_set(tk.INSERT, e_idx)
        self.count_label.config(text=f"{self._active_idx + 1} of {len(self._matches)}")

    def find_next(self):
        if not self._matches:
            self._on_query_change()
            return "break"
        self._active_idx = (self._active_idx + 1) % len(self._matches)
        self._highlight_active_match()
        return "break"

    def find_prev(self):
        if not self._matches:
            self._on_query_change()
            return "break"
        self._active_idx = (self._active_idx - 1) % len(self._matches)
        self._highlight_active_match()
        return "break"

    def replace_one(self):
        tab = self.notepad.current_tab
        if not tab:
            return "break"
        if not self._matches or self._active_idx < 0:
            self._on_query_change()
            return "break"

        query = self.find_var.get()
        rep_text = self.replace_var.get()
        flags = 0 if self.case_var.get() else re.IGNORECASE
        try:
            pattern = query if self.regex_var.get() else re.escape(query)
            compiled = re.compile(pattern, flags)
        except re.error:
            return "break"

        if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            r, c = self._matches[self._active_idx]
            raw = tab.engine.get_raw(r, c)
            new_raw = compiled.sub(rep_text, raw, count=1)
            if new_raw != raw:
                tab.grid_widget._save_undo_state({"type": "set_cell", "r": r, "c": c, "old": raw, "new": new_raw})
                tab.engine.set_cell(r, c, new_raw)
                tab.engine.recalculate_all()
                tab.grid_widget.redraw()
                tab.is_modified = True
                self.notepad._update_tab_title(tab)
            self._on_query_change()
            return "break"

        editor = getattr(tab, 'source_editor', None)
        if not editor:
            return "break"
        s_idx, e_idx = self._matches[self._active_idx]
        matched_str = editor.get(s_idx, e_idx)
        actual_rep = rep_text
        if self.regex_var.get():
            try:
                actual_rep = compiled.sub(rep_text, matched_str, count=1)
            except re.error:
                actual_rep = rep_text
        _atomic_text_replace(editor, s_idx, e_idx, actual_rep)
        tab.is_modified = True
        self.notepad._update_tab_title(tab)
        tab._apply_syntax_highlighting()
        self.notepad._refresh_active_visual_view()
        self._on_query_change()
        return "break"

    def replace_all(self):
        tab = self.notepad.current_tab
        query = self.find_var.get()
        if not tab or not query:
            return "break"
        rep_text = self.replace_var.get()
        flags = 0 if self.case_var.get() else re.IGNORECASE
        try:
            pattern = query if self.regex_var.get() else re.escape(query)
            compiled = re.compile(pattern, flags)
        except re.error:
            return "break"

        if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            old_cells = {}
            new_cells = {}
            count = 0
            for (r, c) in list(tab.engine.raw_cells.keys()):
                raw = tab.engine.get_raw(r, c)
                new_raw, n = compiled.subn(rep_text, raw)
                if n > 0:
                    old_cells[(r, c)] = raw
                    new_cells[(r, c)] = new_raw
                    tab.engine.set_cell(r, c, new_raw)
                    count += n
            if count > 0:
                tab.grid_widget._save_undo_state({"type": "batch_cells", "old_cells": old_cells, "new_cells": new_cells})
                tab.engine.recalculate_all()
                tab.grid_widget.redraw()
                tab.is_modified = True
                self.notepad._update_tab_title(tab)
                self.notepad._set_status(f"Replaced {count} occurrence(s) in spreadsheet")
            self._on_query_change()
            return "break"

        content = tab.get_content()
        new_content, count = compiled.subn(rep_text, content)
        if count > 0:
            tab.set_content(new_content)
            tab.is_modified = True
            self.notepad._update_tab_title(tab)
            self.notepad._schedule_syntax_highlight()
            self.notepad._set_status(f"Replaced {count} occurrence(s)")
        self._on_query_change()
        return "break"


class MarkdownNotepad(tk.Tk):
    """Main application window"""
    
    # Default theme settings. Font entries are resolved in __init__ once a Tk root exists.
    DEFAULT_THEME = {
        'source_bg': '#ffffff',
        'source_fg': '#1a1a1a',
        'source_font': None,
        'source_font_size': 11,
        'visual_bg': '#ffffff',
        'visual_fg': '#1a1a1a',
        'visual_font': None,
        'visual_font_size': 11,
        # Page layout / zoom / Royal Purple Word 2010 theme
        'desk_bg': '#dcd6e8',
        'ribbon_bg': '#f3effa',
        'status_bg': '#3b1d6e',
        'status_fg': '#f5f3ff',
        'accent_purple': '#5b21b6',
        'page_layout': True,
        'page_size': 'Letter',
        'page_margin': 'Normal',
        'zoom_pct': 100,
        'line_spacing': 1.0,
        'typewriter_scrolling': False,
        # Blockquote customization (empty strings/0 mean inherit from active theme)
        'blockquote_font': '',
        'blockquote_size': 0,
        'blockquote_style': 'italic',
        'blockquote_fg': '',
        'blockquote_bg': '',
        'blockquote_bar_fg': '',
        'blockquote_padding': 16,
        'blockquote_spacing': 4,
        'blockquote_justify': 'left',
        # Table customization (empty strings mean inherit from active theme)
        'table_preset': 'Default (Auto Theme)',
        'table_header_bg': '',
        'table_header_fg': '',
        'table_row_bg': '',
        'table_row_alt_bg': '',
        'table_cell_fg': '',
        'table_border_color': '',
        'table_striped': True,
        'table_border_style': 'grid',
        'table_cell_pad_y': 3,
        'table_header_bold': True,
    }

    ZOOM_STEPS = [25, 50, 75, 90, 100, 110, 125, 150, 175, 200, 250, 300, 400]
    
    def __init__(self):
        super().__init__()
        
        # Initialize fonts now that Tkinter root exists
        global SANS_FONT, MONO_FONT, VISUAL_FONT
        if SANS_FONT is None:
            SANS_FONT = select_best_font(SANS_SERIF_FONTS, "TkDefaultFont")
        if MONO_FONT is None:
            MONO_FONT = select_best_font(MONOSPACE_FONTS, "TkFixedFont")
        if VISUAL_FONT is None:
            VISUAL_FONT = select_best_font(VISUAL_FONTS, SANS_FONT)
        
        self.title("MarkItDown Notepad")
        ui_scale = max(1.0, self.winfo_fpixels('1i') / 96.0)
        self.geometry(f"{int(1280 * ui_scale)}x{int(820 * ui_scale)}")
        self.minsize(int(760 * ui_scale), int(520 * ui_scale))
        self.configure(bg=self.DEFAULT_THEME.get('desk_bg', '#d9dce1'))
        
        # Application state - now tab-based
        self.tabs = []  # List of DocumentTab instances
        self.current_tab = None  # Currently active tab
        self.word_wrap = True  # Word wrap toggle (global setting)
        self.extracted_images_dir = None  # Directory for extracted images
        
        # Session manager for document caching
        self.session_manager = get_session_manager() if SESSION_MANAGER_AVAILABLE else None
        self._auto_save_job = None
        
        # Focus / full-screen mode state
        self.focus_mode_active = False
        self.focus_escape_binding = None
        self._pre_fs = None
        self._fs_hint = None
        
        # Recent files
        self.recent_files = []
        self.max_recent_files = 10
        self._load_recent_files()
        
        # Theme settings
        self.theme = self.DEFAULT_THEME.copy()
        self.theme['source_font'] = MONO_FONT
        self.theme['visual_font'] = VISUAL_FONT
        self._load_theme()
        
        # Zoom state (global, percent)
        self.zoom_pct = self._clamp_zoom(self.theme.get('zoom_pct', 100))
        self._zoom_updating = False
        self._zoom_save_job = None
        
        # Initialize MarkItDown
        if MARKITDOWN_AVAILABLE:
            self.md_converter = MarkItDown(enable_plugins=False)
        else:
            self.md_converter = None
        
        self.live_render_var = tk.BooleanVar(value=self.theme.get('live_render_enabled', True))
        self.page_layout_var = tk.BooleanVar(value=bool(self.theme.get('page_layout', True)))
        self.page_size_var = tk.StringVar(value=self.theme.get('page_size', 'Letter'))
        self.page_margin_var = tk.StringVar(value=self.theme.get('page_margin', 'Normal'))
        self.article_type_var = tk.StringVar(value='continuous')
        self.page_orient_var = tk.StringVar(value='portrait')
        self.typewriter_var = tk.BooleanVar(value=bool(self.theme.get('typewriter_scrolling', False)))
        self.line_spacing_var = tk.StringVar(
            value=f"{_normalize_line_spacing(self.theme.get('line_spacing', 1.0)):.1f}"
        )
        self.source_view_var = tk.BooleanVar(value=False)
        self.mode_var = tk.StringVar(value="visual")
        self._last_doc_font_color = "#dc2626"
        self._doc_font_color_popup = None
        self._pending_doc_sel = None
        self._setup_ui()
        self._init_tts_listeners()
        self._setup_bindings()
        self._restore_session()
        self._update_title()
        
        # Start auto-save timer for session
        self._start_auto_save()
    
    def _load_theme(self):
        """Load theme from settings file"""
        settings_path = Path.home() / '.markitdown_notepad_settings.json'
        if settings_path.exists():
            try:
                with open(settings_path, 'r') as f:
                    saved_theme = json.load(f)
                if isinstance(saved_theme, dict):
                    # Ignore empty font names so defaults survive
                    for key in ('source_font', 'visual_font'):
                        if not saved_theme.get(key):
                            saved_theme.pop(key, None)
                    self.theme.update(saved_theme)
            except Exception:
                pass
    
    def _save_theme(self):
        """Save theme to settings file"""
        settings_path = Path.home() / '.markitdown_notepad_settings.json'
        try:
            with open(settings_path, 'w') as f:
                json.dump(self.theme, f, indent=2)
        except:
            pass
    
    def _load_recent_files(self):
        """Load recent files list from settings"""
        recent_path = Path.home() / '.markitdown_recent_files.json'
        if recent_path.exists():
            try:
                with open(recent_path, 'r') as f:
                    self.recent_files = json.load(f)
            except:
                self.recent_files = []
    
    def _save_recent_files(self):
        """Save recent files list to settings"""
        recent_path = Path.home() / '.markitdown_recent_files.json'
        try:
            with open(recent_path, 'w') as f:
                json.dump(self.recent_files, f, indent=2)
        except:
            pass
    
    def _add_to_recent_files(self, filepath):
        """Add a file to the recent files list"""
        # Normalize path
        filepath = os.path.normpath(filepath)
        
        # Remove if already exists (will re-add at top)
        if filepath in self.recent_files:
            self.recent_files.remove(filepath)
        
        # Add to beginning
        self.recent_files.insert(0, filepath)
        
        # Trim to max
        self.recent_files = self.recent_files[:self.max_recent_files]
        
        # Save and update menu
        self._save_recent_files()
        self._update_recent_files_menu()
    
    def _update_recent_files_menu(self):
        """Update the recent files submenu"""
        # Clear existing items
        self.recent_menu.delete(0, tk.END)
        
        if self.recent_files:
            for filepath in self.recent_files:
                # Show just filename with full path in a truncated form
                display_name = os.path.basename(filepath)
                # Use lambda with default arg to capture filepath correctly
                self.recent_menu.add_command(
                    label=display_name,
                    command=lambda f=filepath: self._open_recent_file(f)
                )
            
            self.recent_menu.add_separator()
            self.recent_menu.add_command(label="Clear Recent Files", command=self._clear_recent_files)
        else:
            self.recent_menu.add_command(label="(No recent files)", state=tk.DISABLED)
    
    def _open_recent_file(self, filepath):
        """Open a file from the recent files list"""
        if not os.path.exists(filepath):
            if messagebox.askyesno("File Not Found", 
                                   f"File no longer exists:\n{filepath}\n\nRemove from recent files?"):
                if filepath in self.recent_files:
                    self.recent_files.remove(filepath)
                    self._save_recent_files()
                    self._update_recent_files_menu()
            return
        
        self.open_file(filepath)
    
    def _clear_recent_files(self):
        """Clear the recent files list"""
        self.recent_files = []
        self._save_recent_files()
        self._update_recent_files_menu()
        self._set_status("Recent files cleared")
    
    def _setup_ui(self):
        """Setup the user interface"""
        self._setup_styles()
        
        # Menu bar
        self._create_menu()
        
        # Toolbar
        self._create_toolbar()
        
        # Main content area with PanedWindow for editor and AI sidebar
        # Outer paned: [outline?] | [main_paned]
        self.outer_paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        self.outer_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.outline_panel   = OutlinePanel(self.outer_paned,
                                             on_heading_click=self._jump_to_line,
                                             width=220)
        self.outline_panel.apply_theme(self.theme)
        self.outline_visible = False
        # outline_panel is NOT added to outer_paned until first toggle

        self.page_nav_panel = PageNavigatorPanel(
            self.outer_paned,
            on_page_select=self._jump_to_page,
            on_toggle_orientation=lambda p=None, o=None: self.set_current_page_orientation(o, page_num=p),
            on_insert_break=lambda p=None: self.insert_page_break(after_page=p),
            on_remove_break=self.delete_page_break_at_page,
            on_auto_paginate=self.auto_paginate_current_document,
            width=225,
        )
        self.page_nav_panel.apply_theme(self.theme)
        self.page_nav_visible = False
        # page_nav_panel is NOT added to outer_paned until first toggle

        if COMMENTS_AVAILABLE:
            self.comments_panel = CommentsPanel(
                self.outer_paned,
                on_jump_to_comment=self._jump_to_comment,
                on_add_comment=self.add_comment_to_selection,
                on_reply_comment=self._on_reply_comment,
                on_toggle_resolve=self._on_toggle_resolve_comment,
                on_delete_thread=self._on_delete_comment_thread,
                on_delete_reply=self._on_delete_comment_reply,
                get_author_name=self._get_comment_author,
                set_author_name=self._set_comment_author,
                width=270,
            )
            self.comments_panel.apply_theme(self.theme)
        else:
            self.comments_panel = None
        self.comments_visible = False
        # comments_panel is NOT added to outer_paned until first toggle

        # Inner paned: editor | AI sidebar (unchanged)
        self.main_paned = ttk.PanedWindow(self.outer_paned, orient=tk.HORIZONTAL)
        self.outer_paned.add(self.main_paned, weight=1)
        
        # Left pane: Editor content with tabs
        self.content_frame = ttk.Frame(self.main_paned)
        self.main_paned.add(self.content_frame, weight=1)

        # Docked non-blocking Find & Replace bar (packed above notebook when active)
        self.find_bar = DockedFindReplaceBar(self.content_frame, notepad=self)
        
        # Notebook widget for tabs
        self.notebook = ttk.Notebook(self.content_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Configure tab events
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self.notebook.bind("<Button-3>", self._show_tab_context_menu)
        self.notebook.bind("<Button-2>", self._on_tab_middle_click)
        
        # Right pane: AI Sidebar (initially hidden)
        self.ai_sidebar = None
        self.ai_sidebar_visible = False
        self._setup_ai_sidebar()
        
        # Status bar (packed before the paned area so it is never squeezed out)
        self._create_status_bar()
        self._update_zoom_widgets()
    
    def _setup_styles(self):
        """Configure ttk look & feel with MS Word 2010 Royal Purple styling."""
        style = ttk.Style()
        if 'clam' in style.theme_names():
            try:
                style.theme_use('clam')
            except Exception:
                pass

        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont'):
            try:
                tkfont.nametofont(name).configure(family=SANS_FONT, size=10)
            except Exception:
                pass

        ribbon_bg = self.theme.get('ribbon_bg', '#f3effa')
        desk_bg = self.theme.get('desk_bg', '#dcd6e8')
        status_bg = self.theme.get('status_bg', '#3b1d6e')
        status_fg = self.theme.get('status_fg', '#f5f3ff')
        accent_purple = self.theme.get('accent_purple', '#5b21b6')

        style.configure("Ribbon.TFrame", background=ribbon_bg)
        style.configure("RibbonDeck.TFrame", background=ribbon_bg)
        style.configure("Toolbar.TButton", background=ribbon_bg, relief='flat', padding=(6, 3), width=0)
        style.map("Toolbar.TButton",
            background=[('pressed', '#ddd6fe'), ('active', '#ede9fe')],
            relief=[('pressed', 'groove'), ('!pressed', 'flat')]
        )
        style.configure("Toolbar.Toolbutton", background=ribbon_bg, padding=(8, 3))
        style.map("Toolbar.Toolbutton",
            background=[('selected', '#ddd6fe'), ('active', '#ede9fe')]
        )
        style.configure("TNotebook", background=desk_bg)
        style.configure("TNotebook.Tab", background=ribbon_bg, padding=(14, 5))
        style.map("TNotebook.Tab",
            background=[('selected', '#ffffff'), ('active', '#ede9fe')]
        )
        style.configure("StatusBar.TFrame", background=status_bg)
        style.configure("Status.TLabel", background=status_bg, foreground=status_fg, font=(SANS_FONT, 9))
        style.configure("StatusPill.TButton", background='#4c1d95', foreground='#ffffff', relief='flat', padding=(6, 1))
        style.map("StatusPill.TButton",
            background=[('pressed', '#6d28d9'), ('active', '#5b21b6')]
        )
        style.configure("Zoom.TButton", background=status_bg, foreground=status_fg, padding=(4, 0), width=2)
        style.map("Zoom.TButton",
            background=[('pressed', '#6d28d9'), ('active', '#4c1d95')]
        )
        style.configure('Vertical.TScrollbar', arrowsize=12)

    def _create_menu(self):
        """Create the menu bar"""
        self.menubar = tk.Menu(self)
        self.config(menu=self.menubar)
        menubar = self.menubar  # Keep local reference for compatibility
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New Document Tab", command=self.new_document_tab, accelerator="Ctrl+N")
        file_menu.add_command(label="New Spreadsheet Tab", command=self.new_spreadsheet_tab, accelerator="Ctrl+Shift+N")
        file_menu.add_command(label="Open...", command=self.open_file, accelerator="Ctrl+O")
        file_menu.add_command(label="Open as Spreadsheet...", command=self.open_as_spreadsheet, accelerator="Ctrl+Alt+O")
        file_menu.add_command(label="Open with MarkItDown...", command=self.open_with_markitdown, accelerator="Ctrl+Shift+O")
        
        # Recent files submenu
        self.recent_menu = tk.Menu(file_menu, tearoff=0)
        file_menu.add_cascade(label="Open Recent", menu=self.recent_menu)
        self._update_recent_files_menu()
        
        file_menu.add_separator()
        file_menu.add_command(label="Close Tab", command=self.close_tab, accelerator="Ctrl+W")
        file_menu.add_separator()
        file_menu.add_command(label="Save", command=self.save_file, accelerator="Ctrl+S")
        file_menu.add_command(label="Save As...", command=self.save_file_as, accelerator="Ctrl+Shift+S")
        file_menu.add_separator()
        file_menu.add_command(label="Save Quick Snapshot (Checkpoint)", command=self.create_quick_snapshot, accelerator="Ctrl+Alt+S")
        file_menu.add_command(label="Document Snapshots (Checkpoints)...", command=self.open_snapshots_dialog, accelerator="Ctrl+Shift+P")
        file_menu.add_separator()
        
        # Export submenu
        export_menu = tk.Menu(file_menu, tearoff=0)
        file_menu.add_cascade(label="Export As", menu=export_menu)
        if EXPORT_AVAILABLE and WEASYPRINT_AVAILABLE:
            export_menu.add_command(label="PDF...", command=self._export_pdf, accelerator="Ctrl+Shift+E")
        else:
            export_menu.add_command(label="PDF... (install weasyprint)", state=tk.DISABLED)
        if EXPORT_AVAILABLE and EXPORT_MARKDOWN_AVAILABLE:
            export_menu.add_command(label="HTML...", command=self._export_html)
        else:
            export_menu.add_command(label="HTML... (install markdown)", state=tk.DISABLED)
        if EXPORT_AVAILABLE and DOCX_AVAILABLE:
            export_menu.add_command(label="DOCX (Word)...", command=self._export_docx)
        else:
            export_menu.add_command(label="DOCX... (install python-docx)", state=tk.DISABLED)
        
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.quit_app, accelerator="Alt+F4")
        
        # Edit menu
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Undo", command=self.undo, accelerator="Ctrl+Z")
        edit_menu.add_command(label="Redo", command=self.redo, accelerator="Ctrl+Y")
        edit_menu.add_separator()
        edit_menu.add_command(label="Cut", command=self.cut, accelerator="Ctrl+X")
        edit_menu.add_command(label="Copy", command=self.copy, accelerator="Ctrl+C")
        edit_menu.add_command(label="Paste", command=self.paste, accelerator="Ctrl+V")
        edit_menu.add_separator()
        edit_menu.add_command(label="Select All", command=self.select_all, accelerator="Ctrl+A")
        edit_menu.add_separator()
        edit_menu.add_command(label="Find...", command=self.find_text, accelerator="Ctrl+F")
        edit_menu.add_command(label="Find & Replace...", command=self.find_replace, accelerator="Ctrl+H")
        edit_menu.add_command(label="Go to Line...", command=self.goto_line, accelerator="Ctrl+G")
        edit_menu.add_separator()
        edit_menu.add_command(label="Clean & Reflow Document", command=self.clean_current_document, accelerator="Ctrl+Shift+R")
        edit_menu.add_command(label="Clean & Reflow Selection", command=self.clean_selected_text)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_checkbutton(label="Source View", variable=self.source_view_var,
                                  command=self._on_source_view_toggle, accelerator="Ctrl+E")
        view_menu.add_separator()
        
        # Word wrap toggle
        self.wrap_var = tk.BooleanVar(value=True)
        view_menu.add_checkbutton(label="Word Wrap", variable=self.wrap_var, 
                                   command=self._toggle_word_wrap, accelerator="Ctrl+Shift+W")
        
        # Typewriter scrolling toggle
        view_menu.add_checkbutton(label="Typewriter Scrolling (Keep Cursor Centered)",
                                   variable=self.typewriter_var,
                                   command=self._toggle_typewriter_scrolling,
                                   accelerator="Ctrl+Shift+T")
        
        # Large file mode
        self.large_file_var = tk.BooleanVar(value=False)
        view_menu.add_checkbutton(label="Large File Mode (faster)", variable=self.large_file_var,
                                   command=self._toggle_large_file_mode)
        
        view_menu.add_separator()
        view_menu.add_command(label="Zoom In", command=self.zoom_in, accelerator="Ctrl++")
        view_menu.add_command(label="Zoom Out", command=self.zoom_out, accelerator="Ctrl+-")
        view_menu.add_command(label="Reset Zoom", command=self.zoom_reset, accelerator="Ctrl+0")
        view_menu.add_command(label="Zoom to Fit Width", command=self.zoom_fit_width, accelerator="Ctrl+Shift+0")
        
        view_menu.add_separator()
        
        # Page layout (Word-style sheet on a desk)
        view_menu.add_checkbutton(label="Page Layout", variable=self.page_layout_var,
                                  command=self._apply_page_settings)
        article_menu = tk.Menu(view_menu, tearoff=0)
        for tid, spec in ARTICLE_TYPES.items():
            article_menu.add_radiobutton(
                label=spec['label'], value=tid, variable=self.article_type_var,
                command=lambda t=tid: self.apply_article_type(t),
            )
        view_menu.add_cascade(label="Article Type", menu=article_menu)

        orient_menu = tk.Menu(view_menu, tearoff=0)
        orient_menu.add_radiobutton(
            label="Portrait", value="portrait", variable=self.page_orient_var,
            command=lambda: self.set_current_page_orientation("portrait"),
        )
        orient_menu.add_radiobutton(
            label="Landscape", value="landscape", variable=self.page_orient_var,
            command=lambda: self.set_current_page_orientation("landscape"),
        )
        view_menu.add_cascade(label="Current Page Orientation", menu=orient_menu)

        size_menu = tk.Menu(view_menu, tearoff=0)
        for name in PageView.PAGE_INCHES:
            size_menu.add_radiobutton(label=name, value=name, variable=self.page_size_var,
                                      command=self._apply_page_settings)
        view_menu.add_cascade(label="Page Size", menu=size_menu)
        margin_menu = tk.Menu(view_menu, tearoff=0)
        for name in PageView.MARGIN_INCHES:
            margin_menu.add_radiobutton(label=name, value=name, variable=self.page_margin_var,
                                        command=self._apply_page_settings)
        view_menu.add_cascade(label="Page Margins", menu=margin_menu)
        
        view_menu.add_separator()
        
        # Document caching toggle
        self.cache_var = tk.BooleanVar(value=True)
        if self.session_manager:
            self.cache_var.set(self.session_manager.is_caching_enabled())
        view_menu.add_checkbutton(
            label="Cache Documents (restore on restart)", 
            variable=self.cache_var,
            command=self._toggle_caching
        )
        
        view_menu.add_separator()
        
        # Focus Mode
        view_menu.add_command(label="Full Screen / Focus Mode", command=self._toggle_focus_mode, accelerator="F11")
        
        view_menu.add_separator()
        
        # AI Sidebar
        view_menu.add_command(label="AI Sidebar", command=self._toggle_ai_sidebar, accelerator="Ctrl+Shift+A")
        view_menu.add_command(label="AI Settings...", command=self._open_ai_settings)
        view_menu.add_separator()
        view_menu.add_command(label='Document Navigator & Outline',
                              command=self._toggle_outline_panel,
                              accelerator='Ctrl+Shift+L')
        view_menu.add_command(label='Page Preview Navigator',
                              command=self._toggle_page_nav_panel,
                              accelerator='Ctrl+Shift+G')
        view_menu.add_command(label='Comments Panel',
                              command=self._toggle_comments_panel,
                              accelerator='Ctrl+Alt+C')
        view_menu.add_separator()
        view_menu.add_checkbutton(
            label='Live Re-render in Visual Mode',
            variable=self.live_render_var,
            command=self._toggle_live_render
        )
        
        # Format menu (for source mode)
        format_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Format", menu=format_menu)
        format_menu.add_command(label="Bold", command=lambda: self._insert_format("**", "**"), accelerator="Ctrl+B")
        format_menu.add_command(label="Italic", command=lambda: self._insert_format("*", "*"), accelerator="Ctrl+I")
        format_menu.add_command(label="Underline", command=self.toggle_document_underline, accelerator="Ctrl+U")
        format_menu.add_command(label="Strikethrough", command=self.toggle_document_strikethrough, accelerator="Ctrl+Shift+X")
        format_menu.add_command(label="Highlight", command=lambda: self._insert_format("==", "=="), accelerator="Ctrl+Shift+H")
        format_menu.add_command(label="Inline Code", command=lambda: self._insert_format("`", "`"), accelerator="Ctrl+`")

        font_color_menu = tk.Menu(format_menu, tearoff=0)
        font_color_menu.add_command(label="Automatic (Default)", command=lambda: self.set_document_font_color(None))
        font_color_menu.add_separator()
        for _cname, _chex in _DOC_FONT_PALETTE:
            font_color_menu.add_command(
                label=f"{_cname} ({_chex})",
                command=lambda hc=_chex: self.set_document_font_color(hc),
            )
        font_color_menu.add_separator()
        font_color_menu.add_command(label="More Colors...", command=self._choose_document_font_color)
        format_menu.add_cascade(label="Font Color", menu=font_color_menu)

        font_family_menu = tk.Menu(format_menu, tearoff=0)
        font_family_menu.add_command(label="Default", command=lambda: self.set_document_font_family(None))
        font_family_menu.add_separator()
        for _ffam in ('Segoe UI', 'Arial', 'Calibri', 'Georgia', 'Times New Roman', 'Verdana', 'Trebuchet MS', 'Consolas', 'Courier New'):
            font_family_menu.add_command(
                label=_ffam,
                command=lambda f=_ffam: self.set_document_font_family(f),
            )
        format_menu.add_cascade(label="Font Family", menu=font_family_menu)

        font_size_menu = tk.Menu(format_menu, tearoff=0)
        font_size_menu.add_command(label="Auto (Default)", command=lambda: self.set_document_font_size(None))
        font_size_menu.add_separator()
        for _fsz in (8, 9, 10, 11, 12, 14, 16, 18, 20, 24, 28, 36):
            font_size_menu.add_command(
                label=f"{_fsz} pt",
                command=lambda s=_fsz: self.set_document_font_size(s),
            )
        format_menu.add_cascade(label="Font Size", menu=font_size_menu)
        format_menu.add_command(label="Clear Font Style", command=self.clear_document_selection_formatting)

        format_menu.add_separator()

        line_spacing_menu = tk.Menu(format_menu, tearoff=0)
        for sp_lbl, sp_val in (("1.0 (Single)", 1.0), ("1.5 (1.5x)", 1.5), ("2.0 (Double)", 2.0)):
            line_spacing_menu.add_radiobutton(
                label=sp_lbl,
                variable=self.line_spacing_var,
                value=f"{sp_val:.1f}",
                command=lambda v=sp_val: self.set_document_line_spacing(v),
            )
        format_menu.add_cascade(label="Line Spacing", menu=line_spacing_menu)

        align_menu = tk.Menu(format_menu, tearoff=0)
        align_menu.add_command(label="Left", command=lambda: self.set_document_alignment("left"))
        align_menu.add_command(label="Center", command=lambda: self.set_document_alignment("center"))
        align_menu.add_command(label="Right", command=lambda: self.set_document_alignment("right"))
        align_menu.add_separator()
        align_menu.add_command(label="None (Default)", command=lambda: self.set_document_alignment("none"))
        format_menu.add_cascade(label="Alignment", menu=align_menu)

        format_menu.add_separator()
        format_menu.add_command(label="Heading 1", command=lambda: self._insert_line_prefix("# "))
        format_menu.add_command(label="Heading 2", command=lambda: self._insert_line_prefix("## "))
        format_menu.add_command(label="Heading 3", command=lambda: self._insert_line_prefix("### "))
        format_menu.add_command(label="Heading 4", command=lambda: self._insert_line_prefix("#### "))
        format_menu.add_separator()
        format_menu.add_command(label="Bullet List", command=lambda: self._insert_line_prefix("- "))
        format_menu.add_command(label="Numbered List", command=lambda: self._insert_line_prefix("1. "))
        format_menu.add_command(label="Blockquote", command=lambda: self._insert_line_prefix("> "), accelerator="Ctrl+Shift+Q")
        format_menu.add_command(label="Customize Blockquote Style...", command=self.open_blockquote_style_dialog)
        format_menu.add_command(label="Customize Table Style...", command=self.open_table_style_dialog)
        format_menu.add_separator()
        format_menu.add_command(label="Insert Table...", command=self.insert_table, accelerator="Alt+T")
        format_menu.add_command(label="Code Block", command=lambda: self._insert_text("\n```\n\n```\n"), accelerator="Ctrl+Shift+K")
        format_menu.add_command(label="Horizontal Rule", command=lambda: self._insert_text("\n---\n"))
        format_menu.add_command(label="Insert Page Break", command=self.insert_page_break, accelerator="Ctrl+Enter")
        format_menu.add_command(label="Insert Landscape Page Break", command=lambda: self.insert_page_break("landscape"))
        format_menu.add_command(label="Auto-Split into Pages", command=self.auto_paginate_current_document)
        format_menu.add_command(label="Remove All Page Breaks", command=self.remove_all_document_page_breaks)
        format_menu.add_separator()
        format_menu.add_command(label="Link", command=lambda: self._insert_format("[", "](url)"), accelerator="Ctrl+K")
        format_menu.add_command(label="Insert Reference / Anchor [@...]", command=lambda: self._insert_format("[@", "]"), accelerator="Ctrl+Shift+M")
        format_menu.add_command(label="Insert Footnote", command=self.insert_footnote, accelerator="Ctrl+Shift+F")
        format_menu.add_command(label="Add Comment...", command=self.add_comment_to_selection, accelerator="Ctrl+Alt+M")
        format_menu.add_command(label="Math & Symbols...", command=self.open_math_symbol_picker, accelerator="Ctrl+Shift+Y")
        format_menu.add_separator()
        format_menu.add_command(label="Insert Image...", command=self.insert_image, accelerator="Ctrl+Shift+I")
        format_menu.add_command(label="Manage Images...", command=self.manage_images)

        # Dictation menu
        dictation_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Dictation", menu=dictation_menu)
        dictation_menu.add_command(
            label="Read Selection / Document",
            command=self.start_dictation_read,
            accelerator="Ctrl+Alt+D",
        )
        dictation_menu.add_command(label="Read Last AI Reply", command=self.read_last_ai_reply)
        dictation_menu.add_command(label="Stop Dictation", command=self.stop_dictation)
        dictation_menu.add_separator()
        dictation_menu.add_command(label="Dictation Properties...", command=self.open_dictation_properties)

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="MarkItDown Info", command=self.show_markitdown_info)
    
    def _create_toolbar(self):
        """Create the MS Word 2010 style two-deck ribbon toolbar with grouped tools and 1-2 sentence tooltips."""
        self.toolbar_frame = ttk.Frame(self, style="Ribbon.TFrame")
        self.toolbar_frame.pack(fill=tk.X, padx=5, pady=(4, 2))
        
        # Two distinct decks: Top Deck (Workflow & Workspace) and Bottom Deck (Typography & Formatting)
        self.ribbon_top_deck = ttk.Frame(self.toolbar_frame, style="RibbonDeck.TFrame")
        self.ribbon_top_deck.pack(fill=tk.X, padx=2, pady=(0, 2))
        
        self.ribbon_bottom_deck = ttk.Frame(self.toolbar_frame, style="RibbonDeck.TFrame")
        self.ribbon_bottom_deck.pack(fill=tk.X, padx=2, pady=(0, 2))
        self._ribbon_collapsed = False

        # -------------------------------------------------------------
        # DECK 1 (Top Deck): File, Workflow, View Mode, Panels
        # -------------------------------------------------------------
        top = self.ribbon_top_deck

        new_doc_btn = ttk.Button(top, text="\U0001f5cb New Doc", command=self.new_document_tab, style="Toolbar.TButton")
        new_doc_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(new_doc_btn, "Create a new blank Markdown document tab (Ctrl+N).")

        new_sheet_btn = ttk.Button(top, text="\u229e New Sheet", command=self.new_spreadsheet_tab, style="Toolbar.TButton")
        new_sheet_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(new_sheet_btn, "Create a new Excel-style spreadsheet tab (Ctrl+Shift+N) with formula evaluation and AI integration.")

        open_btn = ttk.Button(top, text="\U0001f4c2 Open", command=self.open_file, style="Toolbar.TButton")
        open_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(open_btn, "Open an existing Markdown (.md, .txt) file from your local disk (Ctrl+O).")

        open_sheet_btn = ttk.Button(top, text="\U0001f4ca Open Sheet", command=self.open_as_spreadsheet, style="Toolbar.TButton")
        open_sheet_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(open_sheet_btn, "Open a CSV, TSV, XLSX, or Markdown table file directly as an interactive spreadsheet (Ctrl+Alt+O).")

        convert_btn = ttk.Button(top, text="\u26a1 Convert", command=self.open_with_markitdown, style="Toolbar.TButton")
        convert_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(convert_btn, "Convert document formats (PDF, DOCX, PPTX, EPUB, XLSX) to clean Markdown using MarkItDown (Ctrl+Shift+O).")

        save_btn = ttk.Button(top, text="\U0001f4be Save", command=self.save_file, style="Toolbar.TButton")
        save_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(save_btn, "Save the current document to disk (Ctrl+S). If untitled, prompts for a destination file path.")

        snap_btn = ttk.Button(top, text="\U0001f552 Snapshots", command=self.open_snapshots_dialog, style="Toolbar.TButton")
        snap_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(snap_btn, "Open Document Snapshots / Checkpoints dialog (Ctrl+Alt+S / Ctrl+Shift+P) to compare, review diffs, or restore prior versions.")

        reflow_btn = ttk.Button(top, text="\u21bb Reflow", command=self.clean_current_document, style="Toolbar.TButton")
        reflow_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(reflow_btn, "Clean and reflow lines, fixing artificial line breaks, hyphenated breaks, and soft wrapped prose (Ctrl+Shift+R).")

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=6, fill=tk.Y)

        self.source_view_cb = ttk.Checkbutton(
            top, text="Source View", variable=self.source_view_var, style="Toolbar.Toolbutton",
            command=self._on_source_view_toggle
        )
        self.source_view_cb.pack(side=tk.LEFT, padx=2)
        ToolTip(self.source_view_cb, "Toggle raw Markdown syntax view (Ctrl+E). When unticked, displays a seamless Word-like visual canvas with embedded tables and figures.")

        self.layout_menu_btn = ttk.Menubutton(top, text="\U0001f4c4 Layout \u25be", style="Toolbar.TButton")
        layout_tb_menu = tk.Menu(self.layout_menu_btn, tearoff=0)
        for tid, spec in ARTICLE_TYPES.items():
            layout_tb_menu.add_radiobutton(
                label=spec['label'], value=tid, variable=self.article_type_var,
                command=lambda t=tid: self.apply_article_type(t),
            )
        layout_tb_menu.add_separator()
        layout_size_menu = tk.Menu(layout_tb_menu, tearoff=0)
        for ps_name in PageView.PAGE_INCHES:
            layout_size_menu.add_radiobutton(
                label=ps_name, value=ps_name, variable=self.page_size_var,
                command=self._apply_page_settings,
            )
        layout_tb_menu.add_cascade(label="Page Size", menu=layout_size_menu)
        layout_tb_menu.add_radiobutton(
            label="Current Page: Portrait", value="portrait", variable=self.page_orient_var,
            command=lambda: self.set_current_page_orientation("portrait"),
        )
        layout_tb_menu.add_radiobutton(
            label="Current Page: Landscape", value="landscape", variable=self.page_orient_var,
            command=lambda: self.set_current_page_orientation("landscape"),
        )
        layout_tb_menu.add_separator()
        layout_tb_menu.add_command(label="Insert Page Break", command=self.insert_page_break, accelerator="Ctrl+Enter")
        layout_tb_menu.add_command(label="Insert Landscape Page Break", command=lambda: self.insert_page_break("landscape"))
        layout_tb_menu.add_command(label="Auto-Split into Pages", command=self.auto_paginate_current_document)
        layout_tb_menu.add_command(label="Remove All Page Breaks", command=self.remove_all_document_page_breaks)
        self.layout_menu_btn.config(menu=layout_tb_menu)
        self.layout_menu_btn.pack(side=tk.LEFT, padx=2)
        ToolTip(self.layout_menu_btn, "Choose Article Type presets, Page Size, per-page Portrait/Landscape orientation, and page break tools.")

        self.page_nav_btn = ttk.Button(top, text="\u25e7 Pages", command=self._toggle_page_nav_panel, style="Toolbar.TButton")
        self.page_nav_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(self.page_nav_btn, "Toggle the Page Preview Navigator sidebar (Ctrl+Shift+G) to preview, jump, and re-orient pages.")

        self.comments_btn = ttk.Button(top, text="💬 Comments", command=self._toggle_comments_panel, style="Toolbar.TButton")
        self.comments_btn.pack(side=tk.LEFT, padx=1)
        ToolTip(self.comments_btn, "Toggle the Comments sidebar (Ctrl+Alt+C) to view, add, reply to, and resolve document comments.")

        # Right-aligned controls in Deck 1
        self.ai_sidebar_btn = ttk.Button(top, text="\U0001f4ac AI Chat", command=self._toggle_ai_sidebar, style="Toolbar.TButton")
        self.ai_sidebar_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(self.ai_sidebar_btn, "Toggle the AI assistant sidebar (Ctrl+Shift+A) for drafting, rewriting, grammar correction, and document Q&A.")

        self.dictation_menu_btn = ttk.Menubutton(top, text="\U0001f50a Dictation \u25be", style="Toolbar.TButton")
        dictation_tb_menu = tk.Menu(self.dictation_menu_btn, tearoff=0)
        dictation_tb_menu.add_command(label="\u25b6 Read Selection / Document", command=self.start_dictation_read, accelerator="Ctrl+Alt+D")
        dictation_tb_menu.add_command(label="\u25b6 Read Last AI Reply", command=self.read_last_ai_reply)
        dictation_tb_menu.add_command(label="\u23f9 Stop Dictation", command=self.stop_dictation)
        dictation_tb_menu.add_separator()
        dictation_tb_menu.add_command(label="\u2699 Dictation Properties...", command=self.open_dictation_properties)
        self.dictation_menu_btn.config(menu=dictation_tb_menu)
        self.dictation_menu_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(self.dictation_menu_btn, "Open Dictation menu and Dictation Properties to configure Reverb-TTS speakers, languages, and voice cloning.")

        self.dictation_btn = ttk.Button(top, text="\U0001f50a Read", command=self.toggle_dictation_read, style="Toolbar.TButton")
        self.dictation_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(self.dictation_btn, "Start or stop local Reverb-TTS dictation of selected text or current document (Ctrl+Alt+D).")

        fullscreen_btn = ttk.Button(top, text="\u26f6 Full Screen", command=self._toggle_focus_mode, style="Toolbar.TButton")
        fullscreen_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(fullscreen_btn, "Toggle full-screen focus distraction-free writing mode (F11). Press Escape to exit.")

        outline_btn = ttk.Button(top, text="\U0001f4d1 Navigator", command=self._toggle_outline_panel, style="Toolbar.TButton")
        outline_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(outline_btn, "Toggle the Document Navigator sidebar (Ctrl+Shift+L) to browse headings, anchors, tables, and citations.")

        theme_btn = ttk.Button(top, text="\U0001f3a8 Theme", command=self.open_theme_dialog, style="Toolbar.TButton")
        theme_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(theme_btn, "Customize editor theme, fonts, margins, desk background color, and blockquote styling.")

        find_btn = ttk.Button(top, text="\U0001f50d Find", command=self.find_text, style="Toolbar.TButton")
        find_btn.pack(side=tk.RIGHT, padx=1)
        ToolTip(find_btn, "Open the docked search and replace bar (Ctrl+F / Ctrl+H) for fast in-document navigation.")

        self.ribbon_toggle_btn = ttk.Button(top, text="▲", width=3, command=self._toggle_ribbon_collapse, style="Toolbar.TButton")
        self.ribbon_toggle_btn.pack(side=tk.RIGHT, padx=2)
        self._ribbon_toggle_tip = ToolTip(self.ribbon_toggle_btn, "Collapse formatting ribbon deck (Ctrl+F1) to maximize writing area.")

        # -------------------------------------------------------------
        # DECK 2 (Bottom Deck): Typography, Structure, Insert Elements
        # -------------------------------------------------------------
        btm = self.ribbon_bottom_deck
        self._format_buttons = []

        def add_format_button(text, command, tip, width=None):
            kwargs = {'text': text, 'command': command, 'style': "Toolbar.TButton"}
            if width is not None and width > 0:
                kwargs['width'] = width
            btn = ttk.Button(btm, **kwargs)
            btn.pack(side=tk.LEFT, padx=1)
            ToolTip(btn, tip)
            self._format_buttons.append(btn)
            return btn

        # Typography
        add_format_button("\U0001d401", lambda: self._insert_format("**", "**"), "Format selected text as bold (**text**) (Ctrl+B).", width=3)
        add_format_button("\U0001d43c", lambda: self._insert_format("*", "*"), "Format selected text as italic (*text*) (Ctrl+I).", width=3)
        add_format_button("U", self.toggle_document_underline, "Toggle underline on selected text (Ctrl+U).", width=3)
        add_format_button("S", self.toggle_document_strikethrough, "Toggle strikethrough on selected text (~~text~~) (Ctrl+Shift+X).", width=3)
        add_format_button("\U0001f58d HL", lambda: self._insert_format("==", "=="), "Format selected text with a highlight marker (==text==) (Ctrl+Shift+H).")
        add_format_button("</>", lambda: self._insert_format("`", "`"), "Format selected text as inline code (`code`) (Ctrl+`).")

        # Font Color split button (A + swatch bar + dropdown palette)
        ribbon_bg = self.theme.get('ribbon_bg', '#f3effa')
        self._doc_font_color_group = tk.Frame(btm, bg=ribbon_bg)
        self._doc_font_color_group.pack(side=tk.LEFT, padx=2)
        a_wrap = tk.Frame(self._doc_font_color_group, bg=ribbon_bg)
        a_wrap.pack(side=tk.LEFT)
        self._doc_font_apply_btn = tk.Button(
            a_wrap, text="A", font=(SANS_FONT, 9, "bold"),
            bg=ribbon_bg, fg="#1e1b4b", activebackground="#ede9fe",
            relief=tk.FLAT, bd=0, padx=5, pady=0, cursor="hand2", takefocus=0,
            command=lambda: self.set_document_font_color(self._last_doc_font_color, sel_range=self._pending_doc_sel),
        )
        self._doc_font_apply_btn.pack(side=tk.TOP, fill=tk.X)
        self._doc_font_swatch = tk.Frame(a_wrap, bg=self._last_doc_font_color, height=3)
        self._doc_font_swatch.pack(side=tk.TOP, fill=tk.X, padx=2)
        self._doc_font_drop_btn = tk.Button(
            self._doc_font_color_group, text="\u25be", font=(SANS_FONT, 8),
            bg=ribbon_bg, fg="#1e1b4b", activebackground="#ede9fe",
            relief=tk.FLAT, bd=0, padx=2, pady=2, cursor="hand2", takefocus=0,
            command=self._open_ribbon_font_color_popup,
        )
        self._doc_font_drop_btn.pack(side=tk.LEFT, fill=tk.Y)
        self._doc_font_apply_btn.bind(
            "<ButtonPress-1>", lambda e: setattr(self, '_pending_doc_sel', self._capture_doc_selection()), add="+"
        )
        self._doc_font_drop_btn.bind(
            "<ButtonPress-1>", lambda e: setattr(self, '_pending_doc_sel', self._capture_doc_selection()), add="+"
        )
        ToolTip(self._doc_font_apply_btn, "Apply the active font color to selected text.")
        ToolTip(self._doc_font_drop_btn, "Choose a font color for selected text.")
        self._format_buttons.extend([self._doc_font_apply_btn, self._doc_font_drop_btn])

        self._doc_font_family_var = tk.StringVar(value='Default')
        self._doc_font_family_combo = ttk.Combobox(
            btm,
            textvariable=self._doc_font_family_var,
            values=('Default', 'Segoe UI', 'Arial', 'Calibri', 'Georgia', 'Times New Roman', 'Verdana', 'Trebuchet MS', 'Consolas', 'Courier New'),
            state='readonly',
            width=12,
        )
        self._doc_font_family_combo.pack(side=tk.LEFT, padx=(2, 1))
        ToolTip(self._doc_font_family_combo, "Set font family for selected text.")

        self._doc_font_size_var = tk.StringVar(value='Auto')
        self._doc_font_size_combo = ttk.Combobox(
            btm,
            textvariable=self._doc_font_size_var,
            values=('Auto', '8', '9', '10', '11', '12', '14', '16', '18', '20', '24', '28', '36'),
            width=5,
        )
        self._doc_font_size_combo.pack(side=tk.LEFT, padx=(1, 2))
        ToolTip(self._doc_font_size_combo, "Set font size (pt) for selected text.")

        def _capture_pending_sel(event=None):
            self._pending_doc_sel = self._capture_doc_selection()

        def _on_font_family_selected(event=None):
            fam = self._doc_font_family_var.get()
            sel = self._pending_doc_sel or self._capture_doc_selection()
            self.set_document_font_family(None if fam == 'Default' else fam, sel_range=sel)
            self._focus_active_editor()

        def _on_font_size_selected(event=None):
            sz = self._doc_font_size_var.get()
            sel = self._pending_doc_sel or self._capture_doc_selection()
            self.set_document_font_size(None if sz == 'Auto' else sz, sel_range=sel)
            self._focus_active_editor()

        self._doc_font_family_combo.bind("<ButtonPress-1>", _capture_pending_sel, add="+")
        self._doc_font_family_combo.bind("<<ComboboxSelected>>", _on_font_family_selected)
        self._doc_font_size_combo.bind("<ButtonPress-1>", _capture_pending_sel, add="+")
        self._doc_font_size_combo.bind("<<ComboboxSelected>>", _on_font_size_selected)
        self._doc_font_size_combo.bind("<Return>", _on_font_size_selected)
        self._format_buttons.extend([self._doc_font_family_combo, self._doc_font_size_combo])

        # Line Spacing (1 / 1.5 / 2) and Selected-Text Alignment (Left / Center / Right / None)
        ls_init = _normalize_line_spacing(self.theme.get('line_spacing', 1.0))
        self.line_spacing_mb = ttk.Menubutton(btm, text=f"\u2195 {ls_init:.1f} \u25be", style="Toolbar.TButton")
        ls_tb_menu = tk.Menu(self.line_spacing_mb, tearoff=0)
        for sp_lbl, sp_val in (("1.0 (Single)", 1.0), ("1.5 (1.5x)", 1.5), ("2.0 (Double)", 2.0)):
            ls_tb_menu.add_radiobutton(
                label=sp_lbl,
                variable=self.line_spacing_var,
                value=f"{sp_val:.1f}",
                command=lambda v=sp_val: self.set_document_line_spacing(v),
            )
        self.line_spacing_mb.config(menu=ls_tb_menu)
        self.line_spacing_mb.pack(side=tk.LEFT, padx=1)
        ToolTip(self.line_spacing_mb, "Set document paragraph line spacing (1.0, 1.5, or 2.0).")
        self._format_buttons.append(self.line_spacing_mb)

        self.align_mb = ttk.Menubutton(btm, text="\u2261 Align \u25be", style="Toolbar.TButton")
        align_tb_menu = tk.Menu(self.align_mb, tearoff=0)
        align_tb_menu.add_command(label="Align Left", command=lambda: self.set_document_alignment("left"))
        align_tb_menu.add_command(label="Align Center", command=lambda: self.set_document_alignment("center"))
        align_tb_menu.add_command(label="Align Right", command=lambda: self.set_document_alignment("right"))
        align_tb_menu.add_separator()
        align_tb_menu.add_command(label="None (Default)", command=lambda: self.set_document_alignment("none"))
        self.align_mb.config(menu=align_tb_menu)
        self.align_mb.pack(side=tk.LEFT, padx=1)
        ToolTip(self.align_mb, "Align selected text or active paragraph(s): Left, Center, Right, or None (Default).")
        self._format_buttons.append(self.align_mb)

        ttk.Separator(btm, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=6, fill=tk.Y)

        # Headings & Blocks
        heading_mb = ttk.Menubutton(btm, text="H\u25be", style="Toolbar.TButton")
        heading_menu = tk.Menu(heading_mb, tearoff=0)
        heading_menu.add_command(label="H1 — Heading 1 (#)", command=lambda: self._insert_line_prefix("# "))
        heading_menu.add_command(label="H2 — Heading 2 (##)", command=lambda: self._insert_line_prefix("## "))
        heading_menu.add_command(label="H3 — Heading 3 (###)", command=lambda: self._insert_line_prefix("### "))
        heading_menu.add_command(label="H4 — Heading 4 (####)", command=lambda: self._insert_line_prefix("#### "))
        heading_mb.config(menu=heading_menu)
        heading_mb.pack(side=tk.LEFT, padx=1)
        ToolTip(heading_mb, "Insert a markdown section heading (levels H1 through H4) at the active cursor line.")
        self._format_buttons.append(heading_mb)

        quote_btn = add_format_button("\u275d Quote", lambda: self._insert_line_prefix("> "), "Insert a blockquote prefix (> text) on the active line (Ctrl+Shift+Q). Right-click to configure custom colors and styling.")
        quote_btn.bind("<Button-3>", lambda e: self.open_blockquote_style_dialog())

        add_format_button("\u2022 List", lambda: self._insert_line_prefix("- "), "Insert a bulleted list item (- item) at the current line.")
        add_format_button("1. List", lambda: self._insert_line_prefix("1. "), "Insert a numbered list item (1. item) at the current line.")
        add_format_button("\u229e Table", self.insert_table, "Insert a structured Markdown table (Alt+T). You can specify columns, rows, and header text.")
        add_format_button("{ }", lambda: self._insert_text("\n```\n\n```\n"), "Insert a fenced code block with optional syntax highlighting language tag (Ctrl+Shift+K).")
        add_format_button("\u2015 HR", lambda: self._insert_text("\n---\n"), "Insert a thematic horizontal divider rule (---) separating document sections.")
        add_format_button("\U0001f4c4+ Break", lambda: self.insert_page_break(), "Insert an explicit page break (<!-- pagebreak -->) at the cursor (Ctrl+Enter).")

        ttk.Separator(btm, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=6, fill=tk.Y)

        # Cross-References & Media
        add_format_button("\u2693 Anchor", lambda: self._insert_format("[@", "]"), "Insert a cross-reference / anchor tag [@name] (Ctrl+Shift+M). Ctrl+Click any [@name] tag to cycle through all occurrences in the document.")
        add_format_button("\U0001f517 Link", lambda: self._insert_format("[", "](url)"), "Insert a markdown hyperlink [text](url) (Ctrl+K) around the selected text or at cursor.")
        add_format_button("[^] Note", self.insert_footnote, "Insert a footnote reference marker [^1] and generate a footnote definition stub (Ctrl+Shift+F).")
        add_format_button("\u2211 Math", self.open_math_symbol_picker, "Open the mathematical symbol and Greek alphabet picker (Ctrl+Shift+Y) to insert Unicode math notation.")
        add_format_button("\U0001f5bc Image", self.insert_image, "Insert an image tag with optional extended caption and alignment metadata (Ctrl+Shift+I).")

    def _toggle_ribbon_collapse(self):
        """Toggle bottom ribbon deck collapse/expand state (Ctrl+F1)."""
        if getattr(self, '_ribbon_collapsed', False):
            self.ribbon_bottom_deck.pack(fill=tk.X, padx=2, pady=(0, 2))
            self._ribbon_collapsed = False
            self.ribbon_toggle_btn.config(text="▲")
            self._ribbon_toggle_tip.set_text("Collapse formatting ribbon deck (Ctrl+F1) to maximize writing area.")
        else:
            self.ribbon_bottom_deck.pack_forget()
            self._ribbon_collapsed = True
            self.ribbon_toggle_btn.config(text="▼")
            self._ribbon_toggle_tip.set_text("Expand formatting ribbon deck (Ctrl+F1) to show typography and insert tools.")

    def _set_format_buttons_enabled(self, enabled=True):
        """Formatting buttons remain active across both Source View and Visual View."""
        for btn in getattr(self, '_format_buttons', []):
            try:
                btn.state(['!disabled'])
            except Exception:
                pass
    
    def _create_status_bar(self):
        """Create the MS Word 2010 Royal Purple status bar with interactive pills and tooltips."""
        self.status_bar = ttk.Frame(self, style="StatusBar.TFrame")
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM, before=self.outer_paned)
        
        self.status_label = ttk.Label(self.status_bar, text="Ready", style="Status.TLabel")
        self.status_label.pack(side=tk.LEFT, padx=10)
        
        # Zoom controls (right-aligned): [-] slider [+] 100%
        self.zoom_label = ttk.Menubutton(self.status_bar, text="100%", width=6)
        self.zoom_label.pack(side=tk.RIGHT, padx=(2, 8), pady=1)
        zoom_menu = tk.Menu(self.zoom_label, tearoff=0)
        for pct in (50, 75, 100, 125, 150, 200):
            zoom_menu.add_command(label=f"{pct}%", command=lambda p=pct: self._set_zoom(p))
        zoom_menu.add_separator()
        zoom_menu.add_command(label="Fit Width", command=self.zoom_fit_width)
        self.zoom_label.config(menu=zoom_menu)
        ToolTip(self.zoom_label, "Current canvas zoom level. Click to select a preset zoom percentage or fit width (Ctrl+0 to reset).")
        
        zoom_in_btn = ttk.Button(self.status_bar, text="+", style="Zoom.TButton", command=self.zoom_in)
        zoom_in_btn.pack(side=tk.RIGHT, pady=1)
        ToolTip(zoom_in_btn, "Zoom in the document canvas by 10% (Ctrl++).")

        self.zoom_scale = ttk.Scale(self.status_bar, from_=25, to=300, orient=tk.HORIZONTAL, length=110,
                                    command=self._on_zoom_scale)
        self.zoom_scale.pack(side=tk.RIGHT, padx=4)
        ToolTip(self.zoom_scale, "Drag to adjust zoom between 25% and 400% of standard letter width. You can also hold Ctrl and scroll your mouse wheel.")

        zoom_out_btn = ttk.Button(self.status_bar, text="−", style="Zoom.TButton", command=self.zoom_out)
        zoom_out_btn.pack(side=tk.RIGHT, pady=1)
        ToolTip(zoom_out_btn, "Zoom out the document canvas by 10% (Ctrl+-).")
        
        ttk.Separator(self.status_bar, orient=tk.VERTICAL).pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=3)
        
        self.mode_label = ttk.Label(self.status_bar, text="Visual View", style="Status.TLabel", cursor="hand2")
        self.mode_label.pack(side=tk.RIGHT, padx=8)
        self.mode_label.bind("<Button-1>", lambda e: self._on_status_mode_click())
        ToolTip(self.mode_label, "Current document editing mode. Click to toggle between Visual View and raw Markdown Source View (Ctrl+E).")
        
        self.wrap_label = ttk.Label(self.status_bar, text="Wrap: On", style="Status.TLabel", cursor="hand2")
        self.wrap_label.pack(side=tk.RIGHT, padx=8)
        self.wrap_label.bind("<Button-1>", lambda e: self._toggle_word_wrap())
        ToolTip(self.wrap_label, "Soft word wrap status. Click to toggle between visual line wrapping and unwrapped continuous lines.")
        
        # Word and character count
        self.word_count_label = ttk.Label(self.status_bar, text="Words: 0 | Chars: 0", style="Status.TLabel", cursor="hand2")
        self.word_count_label.pack(side=tk.RIGHT, padx=8)
        self.word_count_label.bind("<Button-1>", lambda e: self.open_statistics_dialog())
        ToolTip(self.word_count_label, "Document word and character counts. Click to open comprehensive Document Statistics with reading time and structure analysis.")
        
        self.position_label = ttk.Label(self.status_bar, text="Line 1, Col 1", style="Status.TLabel", cursor="hand2")
        self.position_label.pack(side=tk.RIGHT, padx=8)
        self.position_label.bind("<Button-1>", lambda e: self.goto_line())
        ToolTip(self.position_label, "Current cursor line and column position. Click to jump to a specific line number (Ctrl+G).")
        
        # MarkItDown status
        md_status = "MarkItDown: ✓" if MARKITDOWN_AVAILABLE else "MarkItDown: ✗"
        self.md_status_label = ttk.Label(self.status_bar, text=md_status, style="Status.TLabel", cursor="hand2")
        self.md_status_label.pack(side=tk.RIGHT, padx=8)
        self.md_status_label.bind("<Button-1>", lambda e: self.show_markitdown_info())
        ToolTip(self.md_status_label, "MarkItDown document conversion engine availability. Click for supported format information and installation instructions.")

    def open_statistics_dialog(self):
        """Open comprehensive document statistics dialog."""
        if self.current_tab:
            DocumentStatisticsDialog(self, self.current_tab)

    def _on_status_mode_click(self):
        """Toggle source view from status bar click."""
        self.source_view_var.set(not self.source_view_var.get())
        self._on_source_view_toggle()

    def _setup_bindings(self):
        """Setup keyboard bindings"""
        self.bind("<Control-F1>", lambda e: self._toggle_ribbon_collapse())
        # Neutralize conflicting default Text class bindings (Ctrl+I tab, Ctrl+H backspace, Ctrl+O open line)
        for _seq in ("<Control-Key-i>", "<Control-i>", "<Control-Key-h>", "<Control-h>", "<Control-Key-o>", "<Control-o>"):
            try:
                self.unbind_class("Text", _seq)
            except Exception:
                pass

        self.bind("<Control-n>", lambda e: self.new_document_tab())
        self.bind("<Control-N>", lambda e: self.new_spreadsheet_tab())
        self.bind("<Control-Shift-N>", lambda e: self.new_spreadsheet_tab())
        self.bind("<Control-Shift-Key-N>", lambda e: self.new_spreadsheet_tab())
        self.bind("<Control-o>", lambda e: self.open_file())
        self.bind("<Control-Alt-o>", lambda e: self.open_as_spreadsheet())
        self.bind("<Control-Alt-O>", lambda e: self.open_as_spreadsheet())
        self.bind("<Control-O>", lambda e: self.open_with_markitdown())  # Ctrl+Shift+O
        self.bind("<Control-s>", lambda e: self.save_file())
        self.bind("<Control-S>", lambda e: self.save_file_as())  # Ctrl+Shift+S
        self.bind("<Control-Alt-s>", self._doc_shortcut(self.create_quick_snapshot))
        self.bind("<Control-Alt-S>", self._doc_shortcut(self.create_quick_snapshot))
        self.bind("<Control-P>", self._doc_shortcut(self.open_snapshots_dialog))
        self.bind("<Control-Shift-P>", self._doc_shortcut(self.open_snapshots_dialog))
        self.bind("<Control-I>", lambda e: self.insert_image())  # Ctrl+Shift+I
        self.bind("<Control-w>", lambda e: self.close_tab())  # Close tab
        self.bind("<Control-W>", lambda e: self._toggle_word_wrap())  # Ctrl+Shift+W for word wrap
        self.bind("<Control-T>", lambda e: self._toggle_typewriter_shortcut())  # Ctrl+Shift+T
        self.bind("<Control-Shift-T>", lambda e: self._toggle_typewriter_shortcut())
        self.bind("<Control-z>", self._doc_shortcut(self.undo))
        self.bind("<Control-y>", self._doc_shortcut(self.redo))
        self.bind("<Control-a>", self._doc_shortcut(self.select_all))
        self.bind("<Control-c>", self._spreadsheet_shortcut(self.copy))
        self.bind("<Control-x>", self._spreadsheet_shortcut(self.cut))
        self.bind("<Control-v>", self._doc_shortcut(self.paste))
        self.bind("<Control-V>", self._doc_shortcut(self.paste))
        self.bind("<Control-f>", lambda e: self.find_text())
        self.bind("<Control-h>", lambda e: self.find_replace())
        self.bind("<Control-g>", lambda e: self.goto_line())
        self.bind("<Control-G>", lambda e: self._toggle_page_nav_panel())
        self.bind("<Control-Shift-G>", lambda e: self._toggle_page_nav_panel())
        self.bind("<Control-Shift-Key-G>", lambda e: self._toggle_page_nav_panel())
        self.bind("<Control-Return>", self._doc_shortcut(self.insert_page_break))
        self.bind("<Control-b>", self._doc_shortcut(lambda: self._insert_format("**", "**")))
        self.bind("<Control-B>", self._doc_shortcut(lambda: self._insert_format("**", "**")))
        self.bind("<Control-i>", self._doc_shortcut(lambda: self._insert_format("*", "*")))
        self.bind("<Control-Key-i>", self._doc_shortcut(lambda: self._insert_format("*", "*")))
        self.bind("<Control-u>", self._doc_shortcut(self.toggle_document_underline))
        self.bind("<Control-U>", self._doc_shortcut(self.toggle_document_underline))
        self.bind("<Control-X>", self._doc_shortcut(self.toggle_document_strikethrough))
        self.bind("<Control-Shift-X>", self._doc_shortcut(self.toggle_document_strikethrough))
        self.bind("<Control-Shift-Key-X>", self._doc_shortcut(self.toggle_document_strikethrough))
        self.bind("<Control-grave>", self._doc_shortcut(lambda: self._insert_format("`", "`")))
        self.bind("<Control-H>", self._doc_shortcut(lambda: self._insert_format("==", "==")))
        self.bind("<Control-Shift-H>", self._doc_shortcut(lambda: self._insert_format("==", "==")))
        self.bind("<Control-Shift-h>", self._doc_shortcut(lambda: self._insert_format("==", "==")))
        self.bind("<Control-Shift-Key-H>", self._doc_shortcut(lambda: self._insert_format("==", "==")))
        self.bind("<Control-k>", self._doc_shortcut(lambda: self._insert_format("[", "](url)")))
        self.bind("<Control-K>", self._doc_shortcut(lambda: self._insert_text("\n```\n\n```\n")))
        self.bind("<Control-Q>", self._doc_shortcut(lambda: self._insert_line_prefix("> ")))
        self.bind("<Control-M>", self._doc_shortcut(lambda: self._insert_format("[@", "]")))
        self.bind("<Control-F>", self._doc_shortcut(self.insert_footnote))
        self.bind("<Control-Y>", self._doc_shortcut(self.open_math_symbol_picker))
        self.bind("<Alt-t>", self._doc_shortcut(self.insert_table))
        self.bind("<Alt-T>", self._doc_shortcut(self.insert_table))
        self.bind("<Control-Key-1>", lambda e: self._show_source_mode())
        self.bind("<Control-Key-2>", lambda e: self._show_visual_mode())
        self.bind("<Control-e>", lambda e: self._toggle_mode())
        self.bind("<F3>", lambda e: self._find_next_f3())
        
        # Tab navigation
        self.bind("<Control-Tab>", lambda e: self._next_tab())
        self.bind("<Control-Shift-Tab>", lambda e: self._prev_tab())
        
        # Zoom bindings
        self.bind("<Control-plus>", lambda e: self.zoom_in())
        self.bind("<Control-equal>", lambda e: self.zoom_in())  # For keyboards without numpad
        self.bind("<Control-minus>", lambda e: self.zoom_out())
        self.bind("<Control-0>", lambda e: self.zoom_reset())
        self.bind("<Control-parenright>", lambda e: self.zoom_fit_width())  # Ctrl+Shift+0
        self.bind("<Control-Shift-Key-0>", lambda e: self.zoom_fit_width())
        
        # AI sidebar toggle
        self.bind("<Control-A>", lambda e: self._toggle_ai_sidebar())  # Ctrl+Shift+A
        
        # Document Outline toggle
        self.bind("<Control-L>", lambda e: self._toggle_outline_panel())
        
        # Export shortcut
        self.bind("<Control-E>", lambda e: self._export_pdf())  # Ctrl+Shift+E

        # Clean & Reflow shortcut
        self.bind("<Control-R>", lambda e: self.clean_current_document())  # Ctrl+Shift+R

        # Dictation toggle shortcut
        self.bind("<Control-Alt-d>", lambda e: (self.toggle_dictation_read(), "break")[1])
        self.bind("<Control-Alt-D>", lambda e: (self.toggle_dictation_read(), "break")[1])

        # Comments shortcuts (Ctrl+Alt+C to toggle panel, Ctrl+Alt+M to add comment)
        self.bind("<Control-Alt-c>", lambda e: (self._toggle_comments_panel(), "break")[1])
        self.bind("<Control-Alt-C>", lambda e: (self._toggle_comments_panel(), "break")[1])
        self.bind("<Control-Alt-m>", self._doc_shortcut(lambda: (self.add_comment_to_selection(), "break")[1]))
        self.bind("<Control-Alt-M>", self._doc_shortcut(lambda: (self.add_comment_to_selection(), "break")[1]))
        
        # Focus mode toggle
        self.bind("<F11>", lambda e: self._toggle_focus_mode())
        
        # Navigation back (Alt+Left)
        self.bind("<Alt-Left>", lambda e: self._navigate_back())
        self.bind("<Alt-Key-Left>", lambda e: self._navigate_back())
        
        # Position update state
        self._position_update_pending = False
        
        # Handle window close
        self.protocol("WM_DELETE_WINDOW", self.quit_app)

    def _schedule_syntax_highlight(self, event=None):
        if not getattr(self, '_syntax_hl_pending', False):
            self._syntax_hl_pending = True
            self.after(300, self._do_syntax_highlight)

    def _do_syntax_highlight(self):
        self._syntax_hl_pending = False
        if self.current_tab:
            self.current_tab._apply_syntax_highlighting()

    def _navigate_back(self):
        """Navigate back to previous jump location (Alt+Left) in source/visual mode."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            return None
        nav_hist = getattr(tab, '_nav_history', None)
        if nav_hist and hasattr(tab, 'source_editor'):
            prev_idx = nav_hist.pop()
            try:
                editor = tab.source_editor
                editor.mark_set(tk.INSERT, prev_idx)
                editor.see(prev_idx)
                editor.focus_set()
                tab._flash_source_line(prev_idx)
                self._set_status("Returned to previous location")
                return "break"
            except Exception:
                pass
        if hasattr(tab, 'visual_viewer') and hasattr(tab.visual_viewer, 'navigate_back'):
            return tab.visual_viewer.navigate_back()
        return None

    def _jump_to_line(self, lineno: int):
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return
        editor = getattr(self.current_tab, 'source_editor', None)
        if not editor:
            return
        try:
            editor.see(f'{lineno}.0')
            editor.mark_set(tk.INSERT, f'{lineno}.0')
            editor.focus_set()
            self._sync_active_page_ui(self.current_tab)
        except Exception:
            pass

    def _toggle_outline_panel(self):
        if self.outline_visible:
            self.outer_paned.forget(self.outline_panel)
            self.outline_visible = False
        else:
            self.outer_paned.insert(0, self.outline_panel, weight=0)
            try:
                self.outer_paned.paneconfig(self.outline_panel, minsize=240, width=255)
            except Exception:
                pass
            self.outline_visible = True
            self._schedule_outline_update()

    def _schedule_outline_update(self):
        if self.outline_visible and self.current_tab:
            self.outline_panel.schedule_update(self.current_tab.get_content())
        self._schedule_page_nav_update()
        self._schedule_comments_update()

    def _toggle_page_nav_panel(self):
        """Toggle the Page Preview Navigator sidebar inside outer_paned."""
        if getattr(self, 'page_nav_visible', False):
            try:
                self.outer_paned.forget(self.page_nav_panel)
            except Exception:
                pass
            self.page_nav_visible = False
            self._set_status("Page Preview Navigator hidden")
        else:
            panes = list(self.outer_paned.panes())
            idx = panes.index(str(self.main_paned)) if str(self.main_paned) in panes else len(panes)
            self.outer_paned.insert(idx, self.page_nav_panel, weight=0)
            try:
                self.outer_paned.paneconfig(self.page_nav_panel, minsize=205, width=230)
            except Exception:
                pass
            self.page_nav_visible = True
            self._schedule_page_nav_update()
            self._set_status("Page Preview Navigator shown")

    def _schedule_page_nav_update(self):
        if getattr(self, 'page_nav_visible', False) and self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'document':
                try:
                    cur_line = int(self.current_tab.source_editor.index(tk.INSERT).split('.')[0])
                except Exception:
                    cur_line = 1
                self.page_nav_panel.schedule_update(
                    self.current_tab.get_content(), self.theme, active_line=cur_line
                )

    # === Comments Sidebar & Thread Handlers ===

    def _get_comment_author(self) -> str:
        """Return configured comment author name or current OS username."""
        author = (self.theme.get('comment_author') or '').strip()
        if author:
            return author
        try:
            return getpass.getuser() or "User"
        except Exception:
            return "User"

    def _set_comment_author(self, name: str):
        """Persist preferred comment author name and refresh comments sidebar."""
        cleaned = (name or '').strip()
        if cleaned:
            self.theme['comment_author'] = cleaned
        else:
            self.theme.pop('comment_author', None)
        self._save_theme()
        self._schedule_comments_update()

    def _toggle_comments_panel(self):
        """Toggle the Comments sidebar on the right side of outer_paned."""
        if not COMMENTS_AVAILABLE or getattr(self, 'comments_panel', None) is None:
            messagebox.showwarning(
                "Comments Unavailable",
                "The comments_manager module is not available.",
                parent=self,
            )
            return
        if getattr(self, 'comments_visible', False):
            try:
                self.outer_paned.forget(self.comments_panel)
            except Exception:
                pass
            self.comments_visible = False
            self._set_status("Comments panel hidden")
        else:
            self.outer_paned.add(self.comments_panel, weight=0)
            try:
                self.outer_paned.paneconfig(self.comments_panel, minsize=230, width=285)
            except Exception:
                pass
            self.comments_visible = True
            self._schedule_comments_update()
            self._set_status("Comments panel shown")

    def _schedule_comments_update(self):
        """Update toolbar comment badge and refresh CommentsPanel if visible."""
        tab = getattr(self, 'current_tab', None)
        is_doc = bool(tab and getattr(tab, 'tab_type', 'document') == 'document')
        content = tab.get_content() if is_doc else ""

        if COMMENTS_AVAILABLE and hasattr(self, 'comments_btn'):
            open_cnt = 0
            if content:
                try:
                    threads = parse_document_comments(content)
                    open_cnt = sum(1 for t in threads if not t.get('resolved'))
                except Exception:
                    open_cnt = 0
            lbl = f"\U0001f4ac Comments ({open_cnt})" if open_cnt > 0 else "\U0001f4ac Comments"
            try:
                self.comments_btn.config(text=lbl)
            except Exception:
                pass

        if getattr(self, 'comments_visible', False) and getattr(self, 'comments_panel', None) is not None:
            if hasattr(self.comments_panel, 'schedule_update'):
                self.comments_panel.schedule_update(content)
            elif hasattr(self.comments_panel, 'update'):
                self.comments_panel.update(content)

    @staticmethod
    def _is_line_in_code_fence(content: str, target_line: int) -> bool:
        """Return True if 1-indexed *target_line* is inside or on a fenced code block."""
        fence_state: Optional[Tuple[str, int]] = None
        for lineno, line in enumerate((content or '').split('\n'), start=1):
            if fence_state is None:
                mf = _FENCE_OPEN_RE.match(line)
                if mf:
                    fence_state = (mf.group(1)[0], len(mf.group(1)))
                    if lineno == target_line:
                        return True
            else:
                if lineno == target_line:
                    return True
                if _match_fence_close(line, fence_state[0], fence_state[1]):
                    fence_state = None
        return False

    def _apply_comment_store_update(self, tab, threads, target_remove_id: Optional[str] = None):
        """Surgically apply comment metadata and optional inline marker removal to *tab*."""
        if not COMMENTS_AVAILABLE or not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        editor = getattr(tab, 'source_editor', None)
        if not editor:
            return
        try:
            ypos = editor.yview()[0]
        except Exception:
            ypos = None

        old_content = tab.get_content()
        updated = old_content
        if target_remove_id:
            updated = strip_comment_markers(updated, remove_store=False, target_id=target_remove_id)
        updated = update_document_comments_store(updated, threads)

        if updated != old_content:
            old_lines = old_content.split('\n')
            new_lines = updated.split('\n')
            opcodes = difflib.SequenceMatcher(None, old_lines, new_lines).get_opcodes()
            orig_auto = editor.cget('autoseparators')
            editor.config(autoseparators=False)
            try:
                editor.edit_separator()
                for tag, i1, i2, j1, j2 in reversed(opcodes):
                    if tag == 'equal':
                        continue
                    if tag == 'replace':
                        s_idx = editor.index(f"{i1 + 1}.0")
                        e_idx = editor.index(f"{i2}.end")
                        rep = "\n".join(new_lines[j1:j2])
                        if editor.compare(s_idx, "<", e_idx):
                            editor.delete(s_idx, e_idx)
                        if rep:
                            editor.insert(s_idx, rep)
                    elif tag == 'delete':
                        if i1 == 0:
                            s_idx = editor.index("1.0")
                            e_idx = editor.index(f"{i2 + 1}.0") if i2 < len(old_lines) else editor.index(f"{i2}.end")
                        else:
                            s_idx = editor.index(f"{i1}.end")
                            e_idx = editor.index(f"{i2}.end")
                        if editor.compare(s_idx, "<", e_idx):
                            editor.delete(s_idx, e_idx)
                    elif tag == 'insert':
                        ins = "\n".join(new_lines[j1:j2])
                        if i1 == 0:
                            editor.insert("1.0", ins + ("\n" if old_lines else ""))
                        else:
                            editor.insert(f"{i1}.end", "\n" + ins)
                editor.edit_separator()
            finally:
                editor.config(autoseparators=orig_auto)

        if ypos is not None:
            try:
                editor.yview_moveto(ypos)
            except Exception:
                pass

        tab.is_modified = True
        self._update_tab_title(tab)
        self._update_title()
        tab._apply_syntax_highlighting()
        self._schedule_comments_update()

    def add_comment_to_selection(self, sel_range: Optional[Tuple[str, str]] = None):
        """Prompt for a comment and attach it to the current selection or cursor context."""
        if not COMMENTS_AVAILABLE:
            messagebox.showwarning(
                "Comments Unavailable",
                "The comments_manager module is not available.",
                parent=self,
            )
            return
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            messagebox.showinfo("Add Comment", "Comments can only be added to document tabs.", parent=self)
            return
        editor = getattr(tab, 'source_editor', None)
        if not editor:
            return

        # Resolve selection before modal dialog so focus loss cannot clear it
        s_idx: Optional[str] = None
        e_idx: Optional[str] = None
        if sel_range is not None:
            try:
                rs = editor.index(sel_range[0])
                re_ = editor.index(sel_range[1])
                if editor.compare(rs, "<", re_):
                    s_idx, e_idx = rs, re_
            except tk.TclError:
                pass
        if s_idx is None:
            cap = self._capture_doc_selection()
            if cap is not None:
                s_idx, e_idx = cap
            else:
                cur = editor.index(tk.INSERT)
                w_start = editor.index(f"{cur} wordstart")
                w_end = editor.index(f"{cur} wordend")
                if not editor.get(w_start, w_end).strip():
                    prev_pos = editor.index(f"{cur} - 1c")
                    if editor.compare(prev_pos, "<", cur):
                        pw_s = editor.index(f"{prev_pos} wordstart")
                        pw_e = editor.index(f"{prev_pos} wordend")
                        if editor.get(pw_s, pw_e).strip():
                            w_start, w_end = pw_s, pw_e
                if editor.get(w_start, w_end).strip():
                    s_idx, e_idx = w_start, w_end
                else:
                    l_start = editor.index(f"{cur} linestart")
                    l_end = editor.index(f"{cur} lineend")
                    if editor.get(l_start, l_end).strip():
                        s_idx, e_idx = l_start, l_end
                    else:
                        s_idx, e_idx = cur, cur

        comment_text = simpledialog.askstring("Add Comment", "Enter comment:", parent=self)
        if not comment_text or not comment_text.strip():
            return
        comment_text = comment_text.strip()

        content = tab.get_content()
        threads = parse_document_comments(content)
        cid = next_comment_id(threads)
        author = self._get_comment_author()

        start_line = int(s_idx.split('.')[0])
        end_line = int(e_idx.split('.')[0])
        selected_raw = editor.get(s_idx, e_idx).replace('\ufffc', '') if editor.compare(s_idx, "<", e_idx) else ""
        quote_text = strip_comment_markers(selected_raw, remove_store=True).strip()

        line_str = editor.get(f"{start_line}.0", f"{start_line}.end").replace('\ufffc', '')
        is_pipe_row = line_str.lstrip().startswith('|')
        is_directive = bool(
            _DOC_LAYOUT_RE.match(line_str)
            or _DOC_COMMENTS_RE.match(line_str)
            or parse_pagebreak_directive(line_str) is not None
            or _ALIGN_OPEN_RE.match(line_str)
            or _ALIGN_CLOSE_RE.match(line_str)
        )
        in_fence = self._is_line_in_code_fence(content, start_line)
        safe_inline = (
            start_line == end_line
            and editor.compare(s_idx, "<", e_idx)
            and bool(quote_text)
            and not is_pipe_row
            and not is_directive
            and not in_fence
        )

        if safe_inline:
            orig_auto = editor.cget('autoseparators')
            editor.config(autoseparators=False)
            try:
                editor.edit_separator()
                editor.insert(e_idx, f"<!-- /c:{cid} -->")
                editor.insert(s_idx, f"<!-- c:{cid} -->")
                editor.edit_separator()
            finally:
                editor.config(autoseparators=orig_auto)

        threads.append({
            'id': cid,
            'author': author,
            'initials': make_initials(author),
            'date': now_iso_utc(),
            'text': comment_text,
            'quote': quote_text,
            'resolved': False,
            'in_table': bool(is_pipe_row) if not safe_inline else False,
            'replies': [],
        })

        self._apply_comment_store_update(tab, threads)
        if not getattr(self, 'comments_visible', False):
            self._toggle_comments_panel()

    def _on_reply_comment(self, thread_id: str, reply_text: str):
        """Append a reply to comment thread *thread_id*."""
        if not COMMENTS_AVAILABLE:
            return
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        cleaned = (reply_text or '').strip()
        if not cleaned:
            return
        threads = parse_document_comments(tab.get_content())
        author = self._get_comment_author()
        updated = False
        for t in threads:
            if str(t.get('id')) == str(thread_id):
                replies = t.setdefault('replies', [])
                replies.append({
                    'id': next_comment_id(replies, 'r'),
                    'author': author,
                    'initials': make_initials(author),
                    'date': now_iso_utc(),
                    'text': cleaned,
                })
                updated = True
                break
        if updated:
            self._apply_comment_store_update(tab, threads)

    def _on_toggle_resolve_comment(self, thread_id: str):
        """Toggle the resolved state of comment thread *thread_id*."""
        if not COMMENTS_AVAILABLE:
            return
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        threads = parse_document_comments(tab.get_content())
        updated = False
        for t in threads:
            if str(t.get('id')) == str(thread_id):
                t['resolved'] = not bool(t.get('resolved'))
                updated = True
                break
        if updated:
            self._apply_comment_store_update(tab, threads)

    def _on_delete_comment_thread(self, thread_id: str):
        """Delete comment thread *thread_id* and strip its inline markers."""
        if not COMMENTS_AVAILABLE:
            return
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        threads = parse_document_comments(tab.get_content())
        remaining = [t for t in threads if str(t.get('id')) != str(thread_id)]
        self._apply_comment_store_update(tab, remaining, target_remove_id=str(thread_id))

    def _on_delete_comment_reply(self, thread_id: str, reply_id: str):
        """Delete reply *reply_id* from comment thread *thread_id*."""
        if not COMMENTS_AVAILABLE:
            return
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        threads = parse_document_comments(tab.get_content())
        updated = False
        for t in threads:
            if str(t.get('id')) == str(thread_id):
                old_replies = t.get('replies', [])
                new_replies = [r for r in old_replies if str(r.get('id')) != str(reply_id)]
                if len(new_replies) != len(old_replies):
                    t['replies'] = new_replies
                    updated = True
                break
        if updated:
            self._apply_comment_store_update(tab, threads)

    def _jump_to_comment(self, thread: Dict[str, Any]):
        """Jump cursor to the anchored line of *thread* and flash-highlight it."""
        if not COMMENTS_AVAILABLE:
            return
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        line = find_comment_anchor_line(tab.get_content(), thread)
        if not line or line < 1:
            self._set_status("Comment anchor not found in document")
            return
        self._jump_to_line(line)
        try:
            tab._flash_source_line(f"{line}.0")
        except Exception:
            pass

    def _jump_to_page(self, page_num: int):
        """Move cursor to the start of *page_num* in the active DocumentTab."""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return
        tab = self.current_tab
        content = tab.get_content()
        info = parse_document_pages(
            content,
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        target = next((p for p in info['pages'] if p['page_num'] == int(page_num)), None)
        if not target:
            return
        try:
            total_lines = int(tab.source_editor.index('end-1c').split('.')[0])
            ln = max(1, min(total_lines, target['start_line']))
            tab.source_editor.see(f'{ln}.0')
            tab.source_editor.mark_set(tk.INSERT, f'{ln}.0')
            tab.source_editor.focus_set()
            self._sync_active_page_ui(tab)
        except Exception:
            pass

    def _replace_tab_content_clean(self, tab, new_content: str, preserve_cursor: bool = True):
        """Replace a DocumentTab's source content atomically while keeping embedded widgets clean."""
        editor = tab.source_editor
        saved_idx = "1.0"
        saved_yview = 0.0
        had_header = False
        try:
            saved_yview = editor.yview()[0]
        except Exception:
            saved_yview = 0.0
        try:
            had_header = bool(_DOC_LAYOUT_RE.match(editor.get("1.0", "1.end")))
        except Exception:
            had_header = False
        if preserve_cursor:
            try:
                saved_idx = editor.index(tk.INSERT)
            except Exception:
                saved_idx = "1.0"
        tab.clear_embedded_widgets()
        old_content = editor.get("1.0", "end-1c")
        if old_content != new_content:
            old_lines = old_content.split('\n')
            new_lines = new_content.split('\n')
            opcodes = [
                op for op in difflib.SequenceMatcher(None, old_lines, new_lines).get_opcodes()
                if op[0] != 'equal'
            ]
            if len(opcodes) <= 24:
                orig_auto = editor.cget('autoseparators')
                editor.config(autoseparators=False)
                try:
                    editor.edit_separator()
                    for tag, i1, i2, j1, j2 in reversed(opcodes):
                        if tag == 'insert':
                            ins_text = '\n'.join(new_lines[j1:j2])
                            if i1 < len(old_lines):
                                editor.insert(f"{i1 + 1}.0", ins_text + '\n')
                            elif old_lines:
                                editor.insert(f"{len(old_lines)}.end", '\n' + ins_text)
                            else:
                                editor.insert("1.0", ins_text)
                        elif tag == 'delete':
                            if i2 < len(old_lines):
                                editor.delete(f"{i1 + 1}.0", f"{i2 + 1}.0")
                            elif i1 > 0:
                                editor.delete(f"{i1}.end", f"{i2}.end")
                            else:
                                editor.delete("1.0", "end-1c")
                        else:  # replace (i1 < i2 and j1 < j2)
                            editor.delete(f"{i1 + 1}.0", f"{i2}.end")
                            editor.insert(f"{i1 + 1}.0", '\n'.join(new_lines[j1:j2]))
                    if editor.get("1.0", "end-1c") != new_content:
                        editor.delete("1.0", "end-1c")
                        if new_content:
                            editor.insert("1.0", new_content)
                    editor.edit_separator()
                finally:
                    editor.config(autoseparators=orig_auto)
            else:
                _atomic_text_replace(editor, "1.0", "end-1c", new_content)
        if preserve_cursor:
            try:
                total_lines = int(editor.index('end-1c').split('.')[0])
                has_header_now = bool(_DOC_LAYOUT_RE.match(editor.get("1.0", "1.end")))
                ln_s, col_s = saved_idx.split('.')
                ln = int(ln_s)
                if not had_header and has_header_now:
                    ln += 1
                elif had_header and not has_header_now:
                    ln -= 1
                ln = max(1, min(total_lines, ln))
                if getattr(tab, 'current_mode', 'visual') == "visual" and has_header_now and total_lines >= 2:
                    ln = max(2, ln)
                line_len = len(editor.get(f'{ln}.0', f'{ln}.end'))
                col = max(0, min(line_len, int(col_s)))
                editor.mark_set(tk.INSERT, f'{ln}.{col}')
            except Exception:
                pass
        tab.is_modified = True
        self._update_tab_title(tab)
        self._update_title()
        tab._apply_syntax_highlighting()
        self._refresh_active_visual_view()
        self._sync_active_page_ui(tab)
        self._schedule_outline_update()
        try:
            editor.update_idletasks()
            editor.yview_moveto(saved_yview)
        except Exception:
            pass
        if getattr(self, 'page_nav_visible', False):
            try:
                cur_line = int(editor.index(tk.INSERT).split('.')[0])
            except Exception:
                cur_line = 1
            self.page_nav_panel.update(tab.get_content(), self.theme, active_line=cur_line)

    def apply_article_type(self, type_id: str):
        """Apply an ARTICLE_TYPES preset to theme/editor and update line-1 doc-layout directive."""
        spec = ARTICLE_TYPES.get(str(type_id or '').lower()) or ARTICLE_TYPES['continuous']
        self.article_type_var.set(spec['id'])
        self.theme['page_size'] = spec['page_size']
        self.theme['page_margin'] = spec['margin']
        self.theme['line_spacing'] = _normalize_line_spacing(spec['line_spacing'])
        if spec.get('visual_font'):
            self.theme['visual_font'] = spec['visual_font']
        if hasattr(self, 'page_size_var'):
            self.page_size_var.set(spec['page_size'])
        if hasattr(self, 'page_margin_var'):
            self.page_margin_var.set(spec['margin'])
        sp = self.theme['line_spacing']
        if hasattr(self, 'line_spacing_var'):
            self.line_spacing_var.set(f"{sp:.1f}")
        if hasattr(self, 'line_spacing_mb'):
            self.line_spacing_mb.config(text=f"\u2195 {sp:.1f} \u25be")

        tab = self.current_tab
        if tab and getattr(tab, 'tab_type', 'document') == 'document':
            tab.apply_theme(self.theme)
            content = tab.get_content()
            cur_hdr = parse_doc_layout_header(
                content, default_page_size=spec['page_size'], default_margin=spec['margin']
            )
            new_content = set_doc_layout_in_content(
                content,
                {
                    'type': spec['id'],
                    'page_size': spec['page_size'],
                    'margin': spec['margin'],
                    'orientation': cur_hdr['orientation'],
                    'paginated': spec['paginated'],
                },
                default_page_size=spec['page_size'],
                default_margin=spec['margin'],
            )
            if new_content != content:
                self._replace_tab_content_clean(tab, new_content)
            else:
                self._sync_active_page_ui(tab)
        self._save_theme()
        self._set_status(f"Layout preset applied: {spec['label']}")

    def set_current_page_orientation(self, orientation: Optional[str] = None, page_num: Optional[int] = None):
        """Set or toggle Portrait/Landscape orientation for the active or specified page."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        content = tab.get_content()
        info = parse_document_pages(
            content,
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        pages = info['pages']
        if page_num is None:
            try:
                cur_line = int(tab.source_editor.index(tk.INSERT).split('.')[0])
            except Exception:
                cur_line = 1
            page_num = PageNavigatorPanel._resolve_active_page_num(pages, cur_line)
        target_p = next((p for p in pages if p['page_num'] == int(page_num)), pages[0])
        if orientation is None:
            new_ori = 'landscape' if target_p['orientation'] == 'portrait' else 'portrait'
        else:
            new_ori = 'landscape' if str(orientation).strip().lower() == 'landscape' else 'portrait'
        if target_p['page_num'] >= 2 and target_p.get('break_line') is not None:
            editor = tab.source_editor
            b_ln = int(target_p['break_line'])
            total_lines = int(editor.index('end-1c').split('.')[0])
            if 1 <= b_ln <= total_lines:
                new_directive = build_pagebreak_directive(new_ori)
                cur_line_txt = editor.get(f"{b_ln}.0", f"{b_ln}.end")
                if cur_line_txt.strip() != new_directive:
                    try:
                        saved_yview = editor.yview()[0]
                    except Exception:
                        saved_yview = 0.0
                    tab.clear_embedded_widgets()
                    _atomic_text_replace(editor, f"{b_ln}.0", f"{b_ln}.end", new_directive)
                    tab.is_modified = True
                    self._update_tab_title(tab)
                    self._update_title()
                    tab._apply_syntax_highlighting()
                    self._refresh_active_visual_view()
                    self._sync_active_page_ui(tab)
                    self._schedule_outline_update()
                    try:
                        editor.update_idletasks()
                        editor.yview_moveto(saved_yview)
                    except Exception:
                        pass
                    if getattr(self, 'page_nav_visible', False):
                        try:
                            cur_line = int(editor.index(tk.INSERT).split('.')[0])
                        except Exception:
                            cur_line = 1
                        self.page_nav_panel.update(tab.get_content(), self.theme, active_line=cur_line)
                else:
                    self._sync_active_page_ui(tab)
                self._set_status(f"Page {target_p['page_num']} orientation: {new_ori.title()}")
                return
        new_content = set_page_orientation_in_content(
            content,
            target_p['page_num'],
            new_ori,
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        if new_content != content:
            self._replace_tab_content_clean(tab, new_content)
        else:
            self._sync_active_page_ui(tab)
        self._set_status(f"Page {target_p['page_num']} orientation: {new_ori.title()}")

    def insert_page_break(self, orientation: Optional[str] = None, after_page: Optional[int] = None):
        """Insert a canonical `<!-- pagebreak -->` directive at cursor or after *after_page*."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return "break"
        editor = tab.source_editor
        tab.clear_embedded_widgets()
        directive = build_pagebreak_directive(orientation)

        if after_page is not None:
            content = tab.get_content()
            info = parse_document_pages(
                content,
                default_page_size=self.theme.get('page_size', 'Letter'),
                default_margin=self.theme.get('page_margin', 'Normal'),
            )
            target_p = next((p for p in info['pages'] if p['page_num'] == int(after_page)), None)
            if target_p:
                total_lines = int(editor.index('end-1c').split('.')[0])
                end_ln = max(1, min(total_lines, target_p['end_line']))
                _atomic_text_replace(editor, f"{end_ln}.end", f"{end_ln}.end", f"\n{directive}")
        else:
            try:
                ins = editor.index(tk.INSERT)
                lineno, col = map(int, ins.split('.'))
            except Exception:
                lineno, col = 1, 0
                ins = "1.0"
            line_txt = editor.get(f"{lineno}.0", f"{lineno}.end")
            if lineno == 1 and _DOC_LAYOUT_RE.match(line_txt):
                total_lines = int(editor.index('end-1c').split('.')[0])
                if total_lines < 2:
                    _atomic_text_replace(editor, "1.end", "1.end", "\n")
                lineno, col = 2, 0
                ins = "2.0"
                line_txt = editor.get("2.0", "2.end")
            if not line_txt.strip():
                _atomic_text_replace(editor, f"{lineno}.0", f"{lineno}.end", f"{directive}\n")
                editor.mark_set(tk.INSERT, f"{lineno + 1}.0")
            elif col == 0:
                _atomic_text_replace(editor, f"{lineno}.0", f"{lineno}.0", f"{directive}\n")
                editor.mark_set(tk.INSERT, f"{lineno + 1}.0")
            elif col >= len(line_txt):
                _atomic_text_replace(editor, f"{lineno}.end", f"{lineno}.end", f"\n{directive}\n")
                editor.mark_set(tk.INSERT, f"{lineno + 2}.0")
            else:
                _atomic_text_replace(editor, ins, ins, f"\n{directive}\n")
                editor.mark_set(tk.INSERT, f"{lineno + 2}.0")

        tab.is_modified = True
        self._update_tab_title(tab)
        self._update_title()
        tab._apply_syntax_highlighting()
        self._refresh_active_visual_view()
        try:
            editor.see(tk.INSERT)
            editor.focus_set()
        except Exception:
            pass
        self._sync_active_page_ui(tab)
        self._schedule_outline_update()
        if getattr(self, 'page_nav_visible', False):
            try:
                cur_line = int(editor.index(tk.INSERT).split('.')[0])
            except Exception:
                cur_line = 1
            self.page_nav_panel.update(tab.get_content(), self.theme, active_line=cur_line)
        self._set_status("Page break inserted")
        return "break"

    def delete_page_break_at_page(self, page_num: int):
        """Remove the page break preceding *page_num* (>= 2)."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') != 'document' or int(page_num) < 2:
            return
        info = parse_document_pages(
            tab.get_content(),
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        target_p = next((p for p in info['pages'] if p['page_num'] == int(page_num)), None)
        if target_p and target_p.get('break_line') is not None:
            self.delete_page_break_at_line(target_p['break_line'])

    def delete_page_break_at_line(self, lineno: int):
        """Delete the standalone pagebreak directive on 1-based *lineno*."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        editor = tab.source_editor
        tab.clear_embedded_widgets()
        total = int(editor.index('end-1c').split('.')[0])
        if 1 <= lineno <= total and parse_pagebreak_directive(editor.get(f"{lineno}.0", f"{lineno}.end")) is not None:
            if lineno < total:
                _atomic_text_replace(editor, f"{lineno}.0", f"{lineno + 1}.0", "")
            elif lineno > 1:
                _atomic_text_replace(editor, f"{lineno - 1}.end", f"{lineno}.end", "")
            else:
                _atomic_text_replace(editor, "1.0", "1.end", "")
            tab.is_modified = True
            self._update_tab_title(tab)
            self._update_title()
            tab._apply_syntax_highlighting()
            self._refresh_active_visual_view()
            self._sync_active_page_ui(tab)
            self._schedule_outline_update()
            self._set_status("Page break removed")

    def auto_paginate_current_document(self):
        """Auto-split current document into pages based on active page size, margins, and typography."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        content = tab.get_content()
        info = parse_document_pages(
            content,
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        lay = info['layout']
        new_content = auto_paginate_markdown(
            content,
            page_size=lay['page_size'],
            margin=lay['margin'],
            orientation=lay['orientation'],
            font_size=self.theme.get('visual_font_size', 11),
            line_spacing=self.theme.get('line_spacing', 1.5),
        )
        new_pages = parse_document_pages(
            new_content, default_page_size=lay['page_size'], default_margin=lay['margin']
        )['pages']
        if len(new_pages) > 1 and not lay['paginated']:
            new_content = set_doc_layout_in_content(
                new_content,
                {'paginated': True},
                default_page_size=self.theme.get('page_size', 'Letter'),
                default_margin=self.theme.get('page_margin', 'Normal'),
            )
        if new_content != content:
            self._replace_tab_content_clean(tab, new_content)
        else:
            self._sync_active_page_ui(tab)
        self._set_status(f"Auto-split document into {len(new_pages)} page(s)")

    def remove_all_document_page_breaks(self):
        """Remove all explicit page break directives outside fenced code blocks."""
        tab = self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return
        content = tab.get_content()
        new_content = remove_all_page_breaks(content)
        if new_content != content:
            self._replace_tab_content_clean(tab, new_content)
        else:
            self._sync_active_page_ui(tab)
        self._set_status("Removed all page breaks")

    def _sync_active_page_ui(self, tab=None):
        """Synchronize PageView orientation/size, page_bar, status bar, and PageNavigatorPanel highlight."""
        target = tab if tab is not None else self.current_tab
        if not target or getattr(target, 'tab_type', 'document') != 'document':
            return
        try:
            raw_content = target.source_editor.get("1.0", "end-1c").replace("\ufffc", "")
            pos = target.source_editor.index(tk.INSERT)
            line_s, col_s = pos.split('.')
            cur_line = int(line_s)
            cur_col = int(col_s) + 1
        except Exception:
            return

        info = parse_document_pages(
            raw_content,
            default_page_size=self.theme.get('page_size', 'Letter'),
            default_margin=self.theme.get('page_margin', 'Normal'),
        )
        layout = info['layout']
        pages = info['pages']
        active_num = PageNavigatorPanel._resolve_active_page_num(pages, cur_line)
        active_page = next((p for p in pages if p['page_num'] == active_num), pages[0])
        layout_on = bool(self.theme.get('page_layout', True))
        has_landscape = any(p['orientation'] == 'landscape' for p in pages)
        has_portrait = any(p['orientation'] == 'portrait' for p in pages)
        sheet_orient = 'landscape' if has_landscape else 'portrait'

        target.source_page.set_page(
            size=active_page['page_size'],
            margin=layout['margin'],
            enabled=layout_on and target.word_wrap,
            orientation=sheet_orient,
        )
        target.visual_viewer.set_page(
            size=active_page['page_size'],
            margin=layout['margin'],
            enabled=layout_on,
            orientation=sheet_orient,
        )
        target._has_mixed_orientations = (has_landscape and has_portrait)
        target._active_pages_info = info
        target._apply_page_orientation_tags(info)
        target.update_page_bar(info, active_num)

        if target is self.current_tab:
            if hasattr(self, 'article_type_var'):
                self.article_type_var.set(layout['type'])
            if hasattr(self, 'page_orient_var'):
                self.page_orient_var.set(active_page['orientation'])
            if hasattr(self, 'position_label'):
                if layout['paginated'] or len(pages) > 1 or layout['type'] != 'continuous':
                    self.position_label.config(text=f"Page {active_num}/{len(pages)} \u2022 Line {cur_line}, Col {cur_col}")
                else:
                    self.position_label.config(text=f"Line {cur_line}, Col {cur_col}")
            if getattr(self, 'page_nav_visible', False):
                self.page_nav_panel.highlight_active_page(active_num)
    
    # === Session Management Methods ===
    
    def _restore_session(self):
        """Restore session from previous run, or create empty tab"""
        restored = False
        
        if self.session_manager and self.session_manager.has_saved_session():
            state = self.session_manager.load_session()
            
            if state.caching_enabled and state.tabs:
                # Restore window geometry
                if state.window_geometry:
                    try:
                        self.geometry(state.window_geometry)
                    except:
                        pass
                
                # Restore all tabs
                for tab_state in state.tabs:
                    t_type = getattr(tab_state, 'tab_type', 'document')
                    if t_type == 'spreadsheet' and SPREADSHEET_AVAILABLE:
                        tab_ref = []
                        tab = SpreadsheetTab(
                            self.notebook,
                            theme=self.theme,
                            on_modified_callback=lambda r=tab_ref: self._on_tab_modified(r[0] if r else None),
                            on_selection_change=self._schedule_position_update
                        )
                        tab_ref.append(tab)
                        tab.on_modified_callback = lambda t=tab: self._on_tab_modified(t)
                        tab.file_path = tab_state.file_path
                        tab.set_content(tab_state.content)
                        tab.is_modified = tab_state.is_modified
                        tab.snapshots = list(getattr(tab_state, 'snapshots', []) or [])
                        tab_name = tab.get_display_name()
                        if tab.is_modified:
                            tab_name = f"*{tab_name}"
                        self.notebook.add(tab, text=tab_name)
                        self.tabs.append(tab)
                        continue

                    tab_ref = []
                    tab = DocumentTab(
                        self.notebook,
                        theme=self.theme,
                        on_modified_callback=lambda r=tab_ref: self._on_tab_modified(r[0] if r else None),
                        on_content_change=lambda c: self._on_visual_edit(c)
                    )
                    tab_ref.append(tab)
                    tab.on_modified = lambda t=tab: self._on_tab_modified(t)

                    # Set base_path BEFORE set_content so images resolve on initial render
                    tab.file_path = tab_state.file_path
                    if tab.file_path:
                        tab.visual_viewer.set_base_path(os.path.dirname(tab.file_path))
                    tab.set_content(tab_state.content)
                    tab.is_modified = tab_state.is_modified
                    tab.snapshots = list(getattr(tab_state, 'snapshots', []) or [])

                    # Add to notebook
                    tab_name = tab.get_display_name()
                    if tab.is_modified:
                        tab_name = f"*{tab_name}"
                    self.notebook.add(tab, text=tab_name)
                    self.tabs.append(tab)

                    # Setup bindings
                    self._setup_tab_bindings(tab)
                    tab.set_zoom(self.zoom_pct / 100.0)

                    # Restore cursor position
                    try:
                        tab.source_editor.mark_set(tk.INSERT, tab_state.cursor_position)
                        tab.source_editor.see(tab_state.cursor_position)
                    except:
                        pass

                    # Restore scroll position
                    try:
                        tab.source_editor.yview_moveto(tab_state.scroll_position)
                    except:
                        pass

                    tab.visual_viewer.live_render_enabled = self.theme.get('live_render_enabled', True)

                    # Show correct mode (do not overwrite tab.current_mode beforehand)
                    target_mode = "visual" if tab_state.current_mode == "visual" else "source"
                    if tab.current_mode != target_mode:
                        tab.switch_mode(target_mode, self.theme)
                    else:
                        tab.apply_theme(self.theme)

                # Select the active tab
                if state.active_tab_index < len(self.tabs):
                    self.notebook.select(self.tabs[state.active_tab_index])
                    self.current_tab = self.tabs[state.active_tab_index]
                elif self.tabs:
                    self.current_tab = self.tabs[0]

                # Update cache checkbox and status displays
                self.cache_var.set(state.caching_enabled)
                self._update_mode_display()
                self._update_position()
                self._update_word_count()
                self._schedule_outline_update()
                if self.current_tab and getattr(self.current_tab, 'tab_type', 'document') == 'document':
                    self._sync_active_page_ui(self.current_tab)

                restored = True
                self._set_status(f"Restored {len(self.tabs)} tab(s) from previous session")
        
        # If no session restored, create empty tab
        if not restored:
            self.new_tab()
    
    def _save_session(self):
        """Save current session state"""
        if not self.session_manager:
            return
        
        # Clear existing tabs in session
        self.session_manager.state.tabs = []
        
        # Save each tab's state
        for i, tab in enumerate(self.tabs):
            t_type = getattr(tab, 'tab_type', 'document')
            if t_type == 'spreadsheet':
                tab_state = TabState(
                    file_path=tab.file_path,
                    content=tab.get_content(),
                    cursor_position="A1",
                    scroll_position=0.0,
                    current_mode="spreadsheet",
                    is_modified=tab.is_modified,
                    snapshots=getattr(tab, 'snapshots', []),
                    tab_type="spreadsheet"
                )
            else:
                tab_state = TabState(
                    file_path=tab.file_path,
                    content=tab.get_content(),
                    cursor_position=tab.source_editor.index(tk.INSERT),
                    scroll_position=tab.source_editor.yview()[0],
                    current_mode=tab.current_mode,
                    is_modified=tab.is_modified,
                    snapshots=getattr(tab, 'snapshots', []),
                    tab_type="document"
                )
            self.session_manager.state.tabs.append(tab_state)
        
        # Save active tab index
        if self.current_tab and self.current_tab in self.tabs:
            self.session_manager.set_active_tab(self.tabs.index(self.current_tab))
        
        # Save window geometry
        self.session_manager.set_window_geometry(self.geometry())
        
        # Save to file
        self.session_manager.save_session()
    
    def _start_auto_save(self):
        """Start periodic auto-save of session"""
        def auto_save():
            if self.session_manager and self.session_manager.is_caching_enabled():
                self._save_session()
            # Schedule next auto-save (every 30 seconds)
            self._auto_save_job = self.after(30000, auto_save)
        
        # Start the auto-save cycle
        self._auto_save_job = self.after(30000, auto_save)
    
    def _toggle_caching(self):
        """Toggle document caching on/off"""
        if self.session_manager:
            enabled = self.cache_var.get()
            self.session_manager.set_caching_enabled(enabled)
            
            if enabled:
                self._save_session()
                self._set_status("Document caching enabled - session will be restored on restart")
            else:
                self._set_status("Document caching disabled - documents will not be cached")
    
    # === AI Sidebar Methods ===
    
    def _setup_ai_sidebar(self):
        """Setup the AI chat sidebar"""
        if not AI_CHAT_AVAILABLE:
            return
        
        # Create sidebar frame (will be added to paned window when shown)
        self.ai_sidebar_frame = ttk.Frame(self.main_paned)
        
        # Create the chat sidebar widget
        self.ai_sidebar = ChatSidebar(
            self.ai_sidebar_frame,
            get_document_content_callback=self._get_current_document_content,
            get_document_images_callback=self._get_current_document_images,
            apply_edit_callback=self._on_apply_edit_from_chat,
            insert_at_cursor_callback=self._insert_ai_text_at_cursor,
        )
        self.ai_sidebar.pack(fill=tk.BOTH, expand=True)
        self.ai_sidebar.apply_theme(self.theme)

    def _focus_in_chat(self):
        """True when keyboard focus is inside the AI chat sidebar."""
        sb = getattr(self, 'ai_sidebar', None)
        if sb is None:
            return False
        try:
            w = self.focus_get()
        except (KeyError, tk.TclError):
            return False
        while w is not None:
            if w is sb:
                return True
            w = getattr(w, 'master', None)
        return False

    def _focused_aux_widget(self):
        """Return the focused auxiliary input widget if focus is outside the main document editor or grid."""
        try:
            w = self.focus_get()
        except (KeyError, tk.TclError):
            return None
        if w is None:
            return None
        doc_editor = getattr(self.current_tab, 'source_editor', None) if self.current_tab else None
        grid_widget = getattr(self.current_tab, 'grid_widget', None) if self.current_tab else None
        if w is doc_editor or w is grid_widget:
            return None
        if isinstance(w, (tk.Entry, ttk.Entry, tk.Text, ttk.Combobox, ttk.Spinbox)):
            return w
        return None

    def _focus_in_auxiliary_input(self):
        """True when keyboard focus is inside chat sidebar or any secondary Entry/Text input widget."""
        return self._focus_in_chat() or (self._focused_aux_widget() is not None)

    def _doc_shortcut(self, func):
        """Wrap a document-level shortcut so it is ignored while chat or auxiliary inputs hold focus."""
        def handler(event=None):
            if self._focus_in_auxiliary_input():
                return None
            return func()
        return handler

    def _spreadsheet_shortcut(self, func):
        """Route root shortcut only when current tab is a spreadsheet and auxiliary inputs do not hold focus."""
        def handler(event=None):
            if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'spreadsheet':
                return None
            if self._focus_in_auxiliary_input():
                return None
            return func()
        return handler
    
    def _toggle_ai_sidebar(self):
        """Toggle AI sidebar visibility"""
        if not AI_CHAT_AVAILABLE:
            messagebox.showwarning("AI Chat Unavailable", 
                "AI chat module not available.\nEnsure ai_chat.py is present and anthropic is installed.")
            return
        
        if self.ai_sidebar_visible:
            # Hide sidebar (save any in-progress Edit Chat session first)
            if self.ai_sidebar:
                self.ai_sidebar.commit_edit_mode()
            self.main_paned.forget(self.ai_sidebar_frame)
            self.ai_sidebar_visible = False
            self.ai_sidebar_btn.config(text="AI Chat")
            self._set_status("AI sidebar hidden")
        else:
            # Show sidebar
            self.main_paned.add(self.ai_sidebar_frame, weight=0)
            # Set initial width for sidebar (about 350 pixels)
            self.update_idletasks()
            total_width = self.main_paned.winfo_width()
            if total_width > 400:
                sash_pos = total_width - 380
                try:
                    self.main_paned.sashpos(0, sash_pos)
                except:
                    pass
            self.ai_sidebar_visible = True
            self.ai_sidebar_btn.config(text="AI Chat [ON]")
            self._set_status("AI sidebar shown - Configure API key in Settings")
            
            # Update sidebar with current document context
            self._update_ai_sidebar_context()
    
    def _update_ai_sidebar_context(self):
        """Update AI sidebar with current document context"""
        if not self.ai_sidebar or not self.ai_sidebar_visible:
            return
        
        # Get current document ID for chat history
        doc_id = None
        if self.current_tab and self.current_tab.file_path:
            doc_id = self.current_tab.file_path
        elif self.current_tab:
            # Use a deterministic MD5 hash of content for unsaved documents
            content = self.current_tab.get_content()
            if content:
                digest = hashlib.md5(content[:100].encode('utf-8', errors='replace')).hexdigest()[:12]
                doc_id = f"unsaved_{digest}"
        
        self.ai_sidebar.set_document_id(doc_id)
        if hasattr(self.ai_sidebar, 'refresh_context_summary'):
            self.ai_sidebar.refresh_context_summary()
    
    def _get_current_document_content(self):
        """Get current document content for AI context"""
        if not self.current_tab:
            return ""
        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return self.current_tab.get_ai_context()
        return self.current_tab.get_content()
    
    def _get_current_document_images(self):
        """Get images from current document for AI context"""
        images = []
        if not self.current_tab or not PIL_AVAILABLE:
            return images
        
        content = self.current_tab.get_content()
        
        # Extract base64 images
        base64_pattern = r'!\[([^\]]*)\]\(data:image/([^;]+);base64,([^)]+)\)'
        for match in re.finditer(base64_pattern, content):
            alt_text = match.group(1)
            img_type = match.group(2)
            img_data = match.group(3)
            try:
                img_bytes = base64.b64decode(img_data)
                img = Image.open(io.BytesIO(img_bytes))
                images.append({'image': img, 'alt': alt_text, 'type': img_type})
            except:
                pass
        
        # Extract file path images
        file_pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
        base_path = ""
        if self.current_tab.file_path:
            base_path = os.path.dirname(self.current_tab.file_path)
        
        for match in re.finditer(file_pattern, content):
            alt_text = match.group(1)
            path = match.group(2)
            
            # Skip base64 images (already handled)
            if path.startswith('data:'):
                continue
            
            # Resolve relative paths
            if base_path and not os.path.isabs(path):
                path = os.path.join(base_path, path)
            
            if os.path.exists(path):
                try:
                    img = Image.open(path)
                    ext = os.path.splitext(path)[1].lower()
                    img_type = ext.lstrip('.') if ext else 'png'
                    if img_type == 'jpg':
                        img_type = 'jpeg'
                    images.append({'image': img, 'alt': alt_text, 'type': img_type})
                except:
                    pass
        
        return images
    
    def _open_ai_settings(self):
        """Open AI settings dialog"""
        if not AI_CHAT_AVAILABLE:
            messagebox.showwarning("AI Chat Unavailable", 
                "AI chat module not available.\nEnsure ai_chat.py is present.")
            return

        def _on_settings_saved():
            if self.ai_sidebar:
                self.ai_sidebar.reload_settings()

        AISettingsDialog(self, on_save=_on_settings_saved)

    # === Right-Click Context Menu ===

    def _show_editor_context_menu(self, event):
        """Show context menu on right-click in the editor"""
        menu = tk.Menu(self, tearoff=0)
        
        # Determine which widget was clicked
        widget = event.widget
        
        # Standard editing actions
        menu.add_command(label="Cut", command=self.cut, accelerator="Ctrl+X")
        menu.add_command(label="Copy", command=self.copy, accelerator="Ctrl+C")
        menu.add_command(label="Paste", command=self.paste, accelerator="Ctrl+V")
        menu.add_separator()
        menu.add_command(label="Select All", command=self.select_all, accelerator="Ctrl+A")
        
        # Check if there's a text selection
        has_selection = False
        selected_text = ""
        try:
            selected_text = widget.get(tk.SEL_FIRST, tk.SEL_LAST)
            has_selection = bool(selected_text.strip())
        except tk.TclError:
            pass
        
        # Formatting actions
        if has_selection and self.current_tab:
            ctx_sel = self._capture_doc_selection()
            menu.add_separator()
            menu.add_command(label="Bold", command=lambda: self._insert_format("**", "**"), accelerator="Ctrl+B")
            menu.add_command(label="Italic", command=lambda: self._insert_format("*", "*"), accelerator="Ctrl+I")
            menu.add_command(label="Underline", command=lambda sr=ctx_sel: self.toggle_document_underline(sel_range=sr), accelerator="Ctrl+U")
            menu.add_command(label="Strikethrough", command=lambda sr=ctx_sel: self.toggle_document_strikethrough(sel_range=sr), accelerator="Ctrl+Shift+X")
            menu.add_command(label="Highlight", command=lambda: self._insert_format("==", "=="), accelerator="Ctrl+Shift+H")
            if getattr(self.current_tab, 'tab_type', 'document') == 'document':
                color_ctx = tk.Menu(menu, tearoff=0)
                color_ctx.add_command(label="Automatic (Default)", command=lambda sr=ctx_sel: self.set_document_font_color(None, sel_range=sr))
                color_ctx.add_separator()
                for _cname, _chex in _DOC_FONT_PALETTE:
                    color_ctx.add_command(
                        label=f"{_cname} ({_chex})",
                        command=lambda hc=_chex, sr=ctx_sel: self.set_document_font_color(hc, sel_range=sr),
                    )
                color_ctx.add_separator()
                color_ctx.add_command(label="More Colors...", command=self._choose_document_font_color)
                menu.add_cascade(label="Font Color", menu=color_ctx)

                fam_ctx = tk.Menu(menu, tearoff=0)
                fam_ctx.add_command(label="Default", command=lambda sr=ctx_sel: self.set_document_font_family(None, sel_range=sr))
                fam_ctx.add_separator()
                for _ffam in ('Segoe UI', 'Arial', 'Calibri', 'Georgia', 'Times New Roman', 'Verdana', 'Trebuchet MS', 'Consolas', 'Courier New'):
                    fam_ctx.add_command(
                        label=_ffam,
                        command=lambda f=_ffam, sr=ctx_sel: self.set_document_font_family(f, sel_range=sr),
                    )
                menu.add_cascade(label="Font Family", menu=fam_ctx)

                sz_ctx = tk.Menu(menu, tearoff=0)
                sz_ctx.add_command(label="Auto (Default)", command=lambda sr=ctx_sel: self.set_document_font_size(None, sel_range=sr))
                sz_ctx.add_separator()
                for _fsz in (8, 9, 10, 11, 12, 14, 16, 18, 20, 24, 28, 36):
                    sz_ctx.add_command(
                        label=f"{_fsz} pt",
                        command=lambda s=_fsz, sr=ctx_sel: self.set_document_font_size(s, sel_range=sr),
                    )
                menu.add_cascade(label="Font Size", menu=sz_ctx)
                menu.add_command(label="Clear Font Style", command=lambda sr=ctx_sel: self.clear_document_selection_formatting(sel_range=sr))

        if self.current_tab and getattr(self.current_tab, 'tab_type', 'document') == 'document':
            ctx_sel_comment = self._capture_doc_selection()
            align_ctx = tk.Menu(menu, tearoff=0)
            align_ctx.add_command(label="Left", command=lambda: self.set_document_alignment("left"))
            align_ctx.add_command(label="Center", command=lambda: self.set_document_alignment("center"))
            align_ctx.add_command(label="Right", command=lambda: self.set_document_alignment("right"))
            align_ctx.add_separator()
            align_ctx.add_command(label="None (Default)", command=lambda: self.set_document_alignment("none"))
            if not has_selection:
                menu.add_separator()
            menu.add_cascade(label="Alignment", menu=align_ctx)
            menu.add_command(
                label="💬 Add Comment...",
                command=lambda sr=ctx_sel_comment: self.add_comment_to_selection(sel_range=sr),
                accelerator="Ctrl+Alt+M",
            )

        # AI-powered actions (only when text is selected and AI is available)
        if has_selection and AI_CHAT_AVAILABLE:
            menu.add_separator()
            
            # Get enabled context actions from settings
            ai_settings = get_ai_settings()
            actions = ai_settings.get_enabled_context_actions()
            
            for action in actions:
                name = action.get('name', '')
                prompt = action.get('prompt', '')
                
                if name == 'Transfer to Chat':
                    menu.add_command(
                        label=f"\U0001f4ac {name}",
                        command=lambda w=widget: self._transfer_to_chat(w)
                    )
                elif prompt:
                    menu.add_command(
                        label=f"\U0001f916 {name}",
                        command=lambda w=widget, n=name, p=prompt: self._run_context_action(w, n, p)
                    )

        if TTS_AVAILABLE:
            menu.add_separator()
            read_lbl = "\U0001f50a Read Selection Aloud" if has_selection else "\U0001f50a Read Document Aloud"
            menu.add_command(label=read_lbl, command=self.start_dictation_read)
            if get_tts_manager().is_speaking:
                menu.add_command(label="\u23f9 Stop Dictation", command=self.stop_dictation)
            menu.add_command(label="\u2699 Dictation Properties...", command=self.open_dictation_properties)

        # Show the menu
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _get_selection_info(self, widget):
        """Get the selected text and its indices from a text widget"""
        try:
            start = widget.index(tk.SEL_FIRST)
            end = widget.index(tk.SEL_LAST)
            text = widget.get(tk.SEL_FIRST, tk.SEL_LAST)
            return text, start, end
        except tk.TclError:
            return None, None, None

    def _transfer_to_chat(self, widget):
        """Transfer selected text to the AI chat sidebar"""
        text, start, end = self._get_selection_info(widget)
        if not text:
            return
        
        # Open sidebar if not visible
        if not self.ai_sidebar_visible:
            self._toggle_ai_sidebar()
        
        # Set pending selection in the sidebar
        if self.ai_sidebar:
            self.ai_sidebar.set_pending_selection(text, start, end)
            self._set_status(f"Selection transferred to chat ({len(text)} chars)")

    def _run_context_action(self, widget, action_name: str, prompt_template: str):
        """Run an AI context menu action on selected text"""
        text, start, end = self._get_selection_info(widget)
        if not text:
            return
        
        if not AI_CHAT_AVAILABLE:
            messagebox.showwarning("AI Unavailable", "AI chat module is not available.")
            return
        
        ai_settings = get_ai_settings()
        if not ai_settings.is_configured():
            messagebox.showwarning("AI Not Configured",
                "Please configure your AI provider and API key in AI Settings first.")
            return
        
        # Build the prompt
        prompt = prompt_template.replace('{selection}', text)
        
        # Get or create LLM client
        from ai_chat import get_llm_client
        llm_client = get_llm_client(ai_settings)
        if not llm_client:
            messagebox.showerror("Error", "Could not initialize AI client.")
            return
        
        # Build messages
        messages = [{"role": "user", "content": prompt}]
        
        # Open the diff panel
        if DIFF_PANEL_AVAILABLE:
            orig_tab = self.current_tab
            DiffPanel(
                self,
                original_text=text,
                start_index=start,
                end_index=end,
                action_name=action_name,
                on_accept=lambda rep, s, e, orig, mode="replace", t=orig_tab: self._apply_diff(rep, s, e, orig, mode, target_tab=t),
                llm_client=llm_client,
                settings=ai_settings,
                messages=messages,
                theme=self.theme,
            )
        else:
            messagebox.showwarning("Unavailable", "Diff panel module not found.")

    def _apply_diff(self, replacement_text, start_index, end_index, original_text, apply_mode="replace", target_tab=None):
        """Apply a diff replacement or insertion to *target_tab* (defaults to current_tab)."""
        tab = target_tab if target_tab is not None else self.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            return
        try:
            if not tab.winfo_exists():
                return
        except Exception:
            return

        editor = tab.source_editor
        if tab.current_mode == "visual":
            tab.clear_embedded_widgets()

        if apply_mode == "cursor":
            insert_pos = editor.index(tk.INSERT)
            editor.insert(insert_pos, replacement_text)
            action_desc = f"Inserted at cursor ({len(replacement_text)} chars)"
        elif apply_mode == "append":
            existing = editor.get('1.0', 'end-1c')
            prefix = "\n\n" if existing.strip() else ""
            editor.insert(tk.END, prefix + replacement_text)
            action_desc = f"Appended to document ({len(replacement_text)} chars)"
        elif apply_mode == "full":
            _atomic_text_replace(editor, '1.0', tk.END, replacement_text)
            action_desc = f"Replaced entire document ({len(replacement_text)} chars)"
        else:
            # Default: replace target range
            start_idx = start_index or '1.0'
            end_idx = end_index or tk.END
            try:
                current_text = editor.get(start_idx, end_idx)
                if end_idx == tk.END:
                    current_text = current_text.rstrip('\n')
            except tk.TclError:
                messagebox.showwarning("Warning", "Could not locate the original text position.")
                return

            if original_text and current_text.rstrip('\n') != original_text.rstrip('\n'):
                if not messagebox.askyesno("Text Changed",
                    "The original text has been modified since the suggestion was generated.\n\n"
                    "Apply the replacement anyway?"):
                    return

            _atomic_text_replace(editor, start_idx, end_idx, replacement_text)
            action_desc = f"Applied edit ({len(replacement_text)} chars)"

        # Mark as modified and refresh UI state
        tab.is_modified = True
        self._update_tab_title(tab)
        if tab is self.current_tab:
            self._update_title()
            self._schedule_syntax_highlight()
            self._schedule_outline_update()
        else:
            tab._apply_syntax_highlighting()

        # Update visual viewer if in visual mode
        if tab.current_mode == "visual":
            content = tab.source_editor.get('1.0', tk.END).rstrip()
            tab.visual_viewer.set_content(content)

        self._set_status(action_desc)

    def _on_apply_edit_from_chat(self, original_text, replacement_text, start_index, end_index):
        """Callback from ChatSidebar 'Apply to Document' or 'Review & Apply' — opens diff panel or spreadsheet dialog."""
        if not self.current_tab:
            return

        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            patches = SpreadsheetPatchParser.parse_patches(replacement_text)
            if patches:
                def _do_apply_patches(selected):
                    old_cells = {}
                    new_cells = {}
                    for coord_str, val in selected.items():
                        pos = parse_cell_ref(coord_str)
                        if pos:
                            r, c = pos
                            old_cells[(r, c)] = self.current_tab.engine.get_raw(r, c)
                            new_cells[(r, c)] = val
                            self.current_tab.engine.set_cell(r, c, val)
                    self.current_tab.grid_widget._save_undo_state({"type": "batch_cells", "old_cells": old_cells, "new_cells": new_cells})
                    self.current_tab.engine.recalculate_all()
                    self.current_tab.grid_widget.recompute_bounds()
                    self.current_tab.grid_widget.redraw()
                    self.current_tab.is_modified = True
                    self._update_tab_title(self.current_tab)
                    self._set_status(f"Applied {len(selected)} spreadsheet cell changes from AI")

                SpreadsheetDiffDialog(self, self.current_tab, patches, on_apply=_do_apply_patches)
                return
            else:
                messagebox.showinfo(
                    "Spreadsheet Edits",
                    "No structured cell edits (e.g. C3: value or spreadsheet-edits block) were found in this AI message.",
                    parent=self
                )
                self._set_status("No structured spreadsheet patches found in AI message")
                return

        default_mode = "replace"
        if original_text is None or start_index is None:
            # Check if the user currently has text selected in the active editor
            editor = self.current_tab.source_editor
            sel_text, sel_start, sel_end = self._get_selection_info(editor)
            if sel_text:
                original_text = sel_text
                start_index = sel_start
                end_index = sel_end
                default_mode = "replace"
            else:
                original_text = self.current_tab.get_content()
                start_index = "1.0"
                end_index = tk.END
                default_mode = "replace" if original_text.strip() else "cursor"
        
        orig_tab = self.current_tab
        if not DIFF_PANEL_AVAILABLE:
            self._apply_diff(replacement_text, start_index, end_index, original_text, default_mode, target_tab=orig_tab)
            return

        panel = DiffPanel(
            self,
            original_text=original_text,
            start_index=start_index,
            end_index=end_index,
            action_name="Review & Apply from Chat",
            on_accept=lambda rep, s, e, orig, mode="replace", t=orig_tab: self._apply_diff(rep, s, e, orig, mode, target_tab=t),
            theme=self.theme,
            default_apply_mode=default_mode,
        )
        panel.set_suggestion(replacement_text)

    def _insert_ai_text_at_cursor(self, text: str) -> bool:
        """Insert AI-generated text directly at the current cursor/selection or active spreadsheet cell."""
        tab = self.current_tab
        if not tab or not text or not str(text):
            self._set_status("No active document or text to insert")
            return False

        if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            grid = getattr(tab, 'grid_widget', None)
            active = getattr(grid, 'active_cell', None)
            engine = getattr(tab, 'engine', None)
            if not active or not engine:
                return False
            r, c = active
            old_raw = engine.get_raw(r, c)
            new_raw = str(text).strip()
            grid._save_undo_state({"type": "set_cell", "r": r, "c": c, "old": old_raw, "new": new_raw})
            engine.set_cell(r, c, new_raw)
            engine.recalculate_all()
            if hasattr(grid, 'recompute_bounds'):
                grid.recompute_bounds()
            tab.is_modified = True
            self._update_tab_title(tab)
            self._update_title()
            grid.redraw()
            if hasattr(grid, '_notify_select'):
                grid._notify_select()
            try:
                grid.focus_set()
            except tk.TclError:
                pass
            self._set_status("Inserted AI text into cell")
            return True

        editor = getattr(tab, 'source_editor', None)
        if not editor:
            return False

        if getattr(tab, 'current_mode', None) == "visual" and hasattr(tab, 'clear_embedded_widgets'):
            tab.clear_embedded_widgets()

        insert_text = str(text)
        if editor.tag_ranges(tk.SEL):
            _atomic_text_replace(editor, tk.SEL_FIRST, tk.SEL_LAST, insert_text)
        else:
            _atomic_text_replace(editor, tk.INSERT, tk.INSERT, insert_text)

        tab.is_modified = True
        self._update_tab_title(tab)
        self._update_title()
        self._schedule_syntax_highlight()
        self._schedule_outline_update()
        if getattr(tab, 'current_mode', None) == "visual" and getattr(tab, 'visual_viewer', None):
            content = editor.get('1.0', tk.END).rstrip()
            tab.visual_viewer.set_content(content)
        try:
            editor.see(tk.INSERT)
        except tk.TclError:
            pass
        self._set_status("Inserted AI text at cursor")
        return True

    # === Document Snapshots (Checkpoints) Methods ===

    def create_quick_snapshot(self, name: Optional[str] = None, tab=None):
        """Create a named snapshot checkpoint of *tab* (defaults to current_tab)."""
        target_tab = tab if tab is not None else self.current_tab
        if not target_tab:
            return
        from datetime import datetime
        content = target_tab.get_content()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        short_time = datetime.now().strftime("%H:%M:%S")
        if not hasattr(target_tab, 'snapshots') or target_tab.snapshots is None:
            target_tab.snapshots = []
        idx = len(target_tab.snapshots) + 1
        snap_name = name.strip() if (name and name.strip()) else f"Checkpoint #{idx} ({short_time})"
        word_count = len(content.split()) if content.strip() else 0
        snapshot = {
            'name': snap_name,
            'timestamp': now_str,
            'content': content,
            'word_count': word_count,
        }
        target_tab.snapshots.append(snapshot)
        if self.session_manager and self.session_manager.is_caching_enabled():
            self._save_session()
        self._set_status(f"Saved snapshot: '{snap_name}' ({word_count} words)")
        return snapshot

    def open_snapshots_dialog(self):
        """Open the Document Snapshots / Checkpoints manager dialog."""
        if not self.current_tab:
            return
        SnapshotDialog(self, self.current_tab)

    # === Export Methods ===

    def _export_base_path(self, tab) -> str:
        vv_base = getattr(getattr(tab, 'visual_viewer', None), 'base_path', None)
        if vv_base:
            return vv_base
        fpath = getattr(tab, 'file_path', None) or getattr(tab, 'source_file_path', None)
        return os.path.dirname(fpath) if fpath else os.getcwd()

    def _build_export_page_settings(self) -> Dict[str, Any]:
        """Build normalized page_settings dict for PDF, HTML, and DOCX exporters."""
        _ps_map = {
            'Letter': 'letter',
            'A4': 'A4',
            'Legal': 'legal',
            'Narrow': '7in 11in',
            'Wide': '10in 11in',
        }
        _pm_map = {'Normal': '1in', 'Narrow': '0.5in', 'Wide': '1.5in'}
        ps_name = self.theme.get('page_size', 'Letter')
        pm_name = self.theme.get('page_margin', 'Normal')
        if self.current_tab and getattr(self.current_tab, 'tab_type', 'document') == 'document':
            try:
                hdr = parse_doc_layout_header(
                    self.current_tab.get_content(),
                    default_page_size=ps_name,
                    default_margin=pm_name,
                )
                if hdr.get('has_header'):
                    ps_name = hdr['page_size']
                    pm_name = hdr['margin']
            except Exception:
                pass
        return {
            'page_size': _ps_map.get(ps_name, 'letter'),
            'margin': _pm_map.get(pm_name, '1in'),
            'page_size_name': ps_name,
            'margin_name': pm_name,
        }

    @staticmethod
    def _supports_kwarg(fn, kwarg_name: str) -> bool:
        try:
            sig = inspect.signature(fn)
            if kwarg_name in sig.parameters:
                return True
            return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        except Exception:
            return False

    def _export_pdf(self):
        """Export current document to PDF"""
        if not self.current_tab:
            return
        if not EXPORT_AVAILABLE or not WEASYPRINT_AVAILABLE:
            messagebox.showwarning("Unavailable",
                "PDF export requires 'weasyprint' and 'markdown'.\n"
                "Install with: pip install weasyprint markdown")
            return

        default_name = "document.pdf"
        ref_path = self.current_tab.file_path or getattr(self.current_tab, 'source_file_path', None)
        if ref_path:
            default_name = os.path.splitext(os.path.basename(ref_path))[0] + ".pdf"

        filepath = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf")],
            initialfile=default_name
        )
        if not filepath:
            return

        self._set_status("Exporting to PDF...")
        self.update_idletasks()

        try:
            content = self.current_tab.to_markdown_document() if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet' else self.current_tab.get_content()
            base_path = self._export_base_path(self.current_tab)
            page_settings = self._build_export_page_settings()
            export_to_pdf(content, filepath, theme=self.theme, page_settings=page_settings, base_path=base_path)
            self._set_status(f"Exported to: {filepath}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export PDF:\n{e}")
            self._set_status("Export failed")

    def _export_html(self):
        """Export current document to HTML"""
        if not self.current_tab:
            return
        if not EXPORT_AVAILABLE or not EXPORT_MARKDOWN_AVAILABLE:
            messagebox.showwarning("Unavailable",
                "HTML export requires 'markdown'.\nInstall with: pip install markdown")
            return

        default_name = "document.html"
        ref_path = self.current_tab.file_path or getattr(self.current_tab, 'source_file_path', None)
        if ref_path:
            default_name = os.path.splitext(os.path.basename(ref_path))[0] + ".html"

        filepath = filedialog.asksaveasfilename(
            defaultextension=".html",
            filetypes=[("HTML files", "*.html *.htm")],
            initialfile=default_name
        )
        if not filepath:
            return

        try:
            content = self.current_tab.to_markdown_document() if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet' else self.current_tab.get_content()
            base_path = self._export_base_path(self.current_tab)
            page_settings = self._build_export_page_settings()
            if self._supports_kwarg(export_to_html, 'page_settings'):
                export_to_html(content, filepath, theme=self.theme, page_settings=page_settings, base_path=base_path)
            else:
                export_to_html(content, filepath, theme=self.theme, base_path=base_path)
            self._set_status(f"Exported to: {filepath}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export HTML:\n{e}")
            self._set_status("Export failed")

    def _export_docx(self):
        """Export current document to DOCX"""
        if not self.current_tab:
            return
        if not EXPORT_AVAILABLE or not DOCX_AVAILABLE:
            messagebox.showwarning("Unavailable",
                "DOCX export requires 'python-docx'.\nInstall with: pip install python-docx")
            return

        default_name = "document.docx"
        ref_path = self.current_tab.file_path or getattr(self.current_tab, 'source_file_path', None)
        if ref_path:
            default_name = os.path.splitext(os.path.basename(ref_path))[0] + ".docx"

        filepath = filedialog.asksaveasfilename(
            defaultextension=".docx",
            filetypes=[("Word documents", "*.docx")],
            initialfile=default_name
        )
        if not filepath:
            return

        try:
            content = self.current_tab.to_markdown_document() if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet' else self.current_tab.get_content()
            base_path = self._export_base_path(self.current_tab)
            page_settings = self._build_export_page_settings()
            if self._supports_kwarg(export_to_docx, 'page_settings'):
                export_to_docx(content, filepath, theme=self.theme, page_settings=page_settings, base_path=base_path)
            else:
                export_to_docx(content, filepath, theme=self.theme, base_path=base_path)
            self._set_status(f"Exported to: {filepath}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export DOCX:\n{e}")
            self._set_status("Export failed")

    # === Tab Management Methods ===

    def new_document_tab(self, file_path=None, content=""):
        """Create a new Markdown document tab (Ctrl+N)."""
        return self.new_tab(file_path=file_path, content=content)

    def new_spreadsheet_tab(self, file_path=None, content=""):
        """Create a new Excel-style spreadsheet tab (Ctrl+Shift+N)."""
        if not SPREADSHEET_AVAILABLE:
            messagebox.showwarning("Unavailable", "Spreadsheet module could not be loaded.", parent=self)
            return None

        tab_ref = []
        tab = SpreadsheetTab(
            self.notebook,
            theme=self.theme,
            on_modified_callback=lambda r=tab_ref: self._on_tab_modified(r[0] if r else None),
            on_selection_change=self._schedule_position_update
        )
        tab_ref.append(tab)
        tab.on_modified_callback = lambda t=tab: self._on_tab_modified(t)
        if file_path:
            tab.file_path = file_path
        if content:
            tab.set_content(content)

        tab_name = tab.get_display_name() if not file_path else os.path.basename(file_path)
        self.notebook.add(tab, text=tab_name)
        self.tabs.append(tab)
        self.notebook.select(tab)
        self.current_tab = tab
        self._update_title()
        self._set_status("Created new spreadsheet tab")
        return tab

    def open_as_spreadsheet(self, filepath=None):
        """Open a CSV, TSV, XLSX, or Markdown table file in an interactive Spreadsheet tab."""
        if not SPREADSHEET_AVAILABLE:
            messagebox.showwarning("Unavailable", "Spreadsheet module could not be loaded.", parent=self)
            return

        if not filepath:
            filetypes = [
                ("Spreadsheet files", "*.csv *.tsv *.xlsx *.xls *.mdsheet"),
                ("CSV files", "*.csv"),
                ("Excel files", "*.xlsx *.xls"),
                ("Tab-separated files", "*.tsv"),
                ("MarkItDown Spreadsheet", "*.mdsheet"),
                ("Markdown files (extract table)", "*.md *.markdown *.txt"),
                ("All files", "*.*")
            ]
            filepath = filedialog.askopenfilename(title="Open as Spreadsheet", filetypes=filetypes)
            if not filepath:
                return

        filepath = os.path.normpath(filepath)

        # Check if already open
        for tab in self.tabs:
            if tab.file_path and os.path.normpath(tab.file_path) == filepath:
                self.notebook.select(tab)
                self._set_status(f"Spreadsheet already open: {os.path.basename(filepath)}")
                return

        tab = self.new_spreadsheet_tab(file_path=filepath)
        if not tab:
            return

        ok = open_spreadsheet_file(filepath, tab)
        if ok:
            self._update_tab_title(tab)
            self._set_status(f"Opened spreadsheet: {filepath}")
            self._add_to_recent_files(filepath)
        else:
            # Check if file has Markdown pipe table
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                if "|" in content:
                    tab.set_content(content)
                    tab.file_path = filepath
                    self._update_tab_title(tab)
                    self._set_status(f"Opened Markdown table as spreadsheet: {filepath}")
                    self._add_to_recent_files(filepath)
                else:
                    self.close_tab(tab)
                    messagebox.showerror("Error", f"Could not parse '{os.path.basename(filepath)}' as a spreadsheet.", parent=self)
            except Exception as e:
                self.close_tab(tab)
                messagebox.showerror("Error", f"Could not open spreadsheet:\n{e}", parent=self)

    def new_tab(self, file_path=None, content=""):
        """Create a new tab"""
        tab_ref = []
        tab = DocumentTab(
            self.notebook,
            theme=self.theme,
            on_modified_callback=lambda r=tab_ref: self._on_tab_modified(r[0] if r else None),
            on_content_change=lambda c: self._on_visual_edit(c)
        )
        tab_ref.append(tab)
        tab.on_modified = lambda t=tab: self._on_tab_modified(t)

        # Add to notebook
        tab_name = tab.get_display_name() if not file_path else os.path.basename(file_path)
        self.notebook.add(tab, text=tab_name)
        self.tabs.append(tab)

        # Set file path and base_path BEFORE set_content so images resolve
        if file_path:
            tab.file_path = file_path
            tab.visual_viewer.set_base_path(os.path.dirname(file_path))

        # Set content if provided
        if content:
            tab.set_content(content)

        # Setup bindings for this tab
        self._setup_tab_bindings(tab)
        tab.set_zoom(self.zoom_pct / 100.0)
        if not self.word_wrap:
            tab.set_wrap(False)

        tab.visual_viewer.live_render_enabled = self.theme.get('live_render_enabled', True)

        # Select the new tab
        self.notebook.select(tab)
        self.current_tab = tab

        self._update_title()
        self._do_syntax_highlight()
        self._schedule_outline_update()
        self._sync_active_page_ui(tab)
        return tab

    def _setup_tab_bindings(self, tab):
        """Setup bindings for a specific tab"""
        # Mouse wheel zoom (text widgets and the desk around the page)
        tab.source_editor.bind("<Control-MouseWheel>", self._on_ctrl_mousewheel)
        tab.visual_viewer.text_widget.bind("<Control-MouseWheel>", self._on_ctrl_mousewheel)
        tab.source_page.on_zoom_wheel = self._on_ctrl_mousewheel
        tab.visual_viewer.page_view.on_zoom_wheel = self._on_ctrl_mousewheel
        tab.visual_viewer.on_zoom_wheel = self._on_ctrl_mousewheel

        # Position & selection tracking (both source and visual modes)
        tab.source_editor.bind("<KeyRelease>", self._schedule_position_update, add='+')
        tab.source_editor.bind("<KeyRelease>", self._schedule_syntax_highlight, add='+')
        tab.source_editor.bind("<ButtonRelease-1>", self._schedule_position_update, add='+')
        tab.source_editor.bind("<<Selection>>", self._schedule_position_update)
        tab.visual_viewer.text_widget.bind("<ButtonRelease>", self._schedule_position_update)
        tab.visual_viewer.text_widget.bind("<KeyRelease>", self._schedule_position_update)
        tab.visual_viewer.text_widget.bind("<<Selection>>", self._schedule_position_update)
        
        # Right-click context menu on editor
        tab.source_editor.bind("<Button-3>", self._show_editor_context_menu)
        tab.visual_viewer.text_widget.bind("<Button-3>", self._show_editor_context_menu)

        # Handle clipboard, undo/redo, and select-all at widget level with "break" so
        # built-in Text class defaults and root bindings never double-fire (e.g. double paste 'XX').
        tab.source_editor.bind("<<Paste>>", lambda e: self.paste())
        tab.source_editor.bind("<Control-v>", lambda e: self.paste())
        tab.source_editor.bind("<Control-V>", lambda e: self.paste())
        tab.source_editor.bind("<<Undo>>", lambda e: self.undo())
        tab.source_editor.bind("<Control-z>", lambda e: self.undo())
        tab.source_editor.bind("<<Redo>>", lambda e: self.redo())
        tab.source_editor.bind("<Control-y>", lambda e: self.redo())
        tab.source_editor.bind("<Control-a>", lambda e: self.select_all())

        # Formatting keyboard shortcuts (direct on source editor with propagation break)
        for seq, pfx, sfx in (
            ("<Control-b>", "**", "**"),
            ("<Control-B>", "**", "**"),
            ("<Control-i>", "*", "*"),
            ("<Control-Key-i>", "*", "*"),
            ("<Control-grave>", "`", "`"),
            ("<Control-H>", "==", "=="),
            ("<Control-Shift-H>", "==", "=="),
            ("<Control-Shift-h>", "==", "=="),
            ("<Control-Shift-Key-H>", "==", "=="),
            ("<Control-k>", "[", "](url)"),
            ("<Control-M>", "[@", "]"),
        ):
            tab.source_editor.bind(seq, lambda e, p=pfx, s=sfx: self._insert_format(p, s))
        tab.source_editor.bind("<Control-u>", lambda e: self.toggle_document_underline())
        tab.source_editor.bind("<Control-U>", lambda e: self.toggle_document_underline())
        tab.source_editor.bind("<Control-X>", lambda e: self.toggle_document_strikethrough())
        tab.source_editor.bind("<Control-Shift-X>", lambda e: self.toggle_document_strikethrough())
        tab.source_editor.bind("<Control-Shift-Key-X>", lambda e: self.toggle_document_strikethrough())
        tab.source_editor.bind("<Control-Return>", lambda e: self.insert_page_break())
        tab.source_editor.bind("<Control-Alt-m>", lambda e: (self.add_comment_to_selection(), "break")[1])
        tab.source_editor.bind("<Control-Alt-M>", lambda e: (self.add_comment_to_selection(), "break")[1])
    
    def close_tab(self, tab=None):
        """Close a tab"""
        if tab is None:
            tab = self.current_tab
        
        if tab is None:
            return
        
        # Check if modified
        if tab.is_modified:
            response = messagebox.askyesnocancel(
                "Unsaved Changes",
                f"'{tab.get_display_name()}' has unsaved changes.\n\nDo you want to save before closing?",
                parent=self
            )
            if response is None:  # Cancel
                return
            if response:  # Yes - save
                self.current_tab = tab
                if not self.save_file():
                    return  # Save was cancelled
        
        # Get tab index
        tab_index = self.tabs.index(tab)

        # Remove from notebook and clean up resources
        self.notebook.forget(tab)
        self.tabs.remove(tab)
        if hasattr(tab, 'cleanup'):
            try:
                tab.cleanup()
            except Exception:
                pass
        try:
            tab.destroy()
        except Exception:
            pass

        # If no tabs left, create new empty tab
        if not self.tabs:
            self.new_tab()
        else:
            # Select adjacent tab
            new_index = min(tab_index, len(self.tabs) - 1)
            self.notebook.select(self.tabs[new_index])

        self._update_title()
    
    def _on_tab_changed(self, event=None):
        """Handle tab selection change"""
        try:
            current = self.notebook.select()
            if current:
                # Find the tab widget
                for tab in self.tabs:
                    if str(tab) == current:
                        self.current_tab = tab
                        is_sheet = getattr(tab, 'tab_type', 'document') == 'spreadsheet'
                        if is_sheet:
                            if not getattr(self, '_ribbon_collapsed', False):
                                self.ribbon_bottom_deck.pack_forget()
                        else:
                            if not getattr(self, '_ribbon_collapsed', False):
                                self.ribbon_bottom_deck.pack(fill=tk.X, padx=2, pady=(0, 2))
                        self._update_title()
                        self._update_mode_display()
                        self._update_position()
                        self._update_word_count()
                        # Update AI sidebar context for new tab
                        self._update_ai_sidebar_context()
                        if not is_sheet:
                            self._do_syntax_highlight()
                            self._schedule_outline_update()
                            self._sync_active_page_ui(tab)
                        self._schedule_comments_update()
                        if getattr(self, 'find_bar', None) and self.find_bar.is_visible:
                            self.find_bar._on_query_change()
                        break
        except:
            pass
    
    def _on_tab_modified(self, tab=None):
        """Called when any tab is modified"""
        target = tab if tab is not None else self.current_tab
        if target:
            # Update tab title to show modified indicator
            self._update_tab_title(target)
            if target is self.current_tab:
                self._update_title()
                self._schedule_comments_update()
    
    def _update_tab_title(self, tab):
        """Update the tab title in the notebook"""
        try:
            tab_id = self.tabs.index(tab)
            name = tab.get_display_name()
            if tab.is_modified:
                name = f"● {name}"
            self.notebook.tab(tab, text=name)
        except:
            pass
    
    def _next_tab(self):
        """Switch to next tab"""
        if len(self.tabs) > 1:
            current_idx = self.tabs.index(self.current_tab)
            next_idx = (current_idx + 1) % len(self.tabs)
            self.notebook.select(self.tabs[next_idx])
    
    def _prev_tab(self):
        """Switch to previous tab"""
        if len(self.tabs) > 1:
            current_idx = self.tabs.index(self.current_tab)
            prev_idx = (current_idx - 1) % len(self.tabs)
            self.notebook.select(self.tabs[prev_idx])
    
    def _show_tab_context_menu(self, event):
        """Show context menu for tab"""
        # Find which tab was clicked
        try:
            clicked_tab_idx = self.notebook.index(f"@{event.x},{event.y}")
            if clicked_tab_idx >= 0 and clicked_tab_idx < len(self.tabs):
                clicked_tab = self.tabs[clicked_tab_idx]
                
                menu = tk.Menu(self, tearoff=0)
                menu.add_command(label="Close Tab", command=lambda: self.close_tab(clicked_tab))
                menu.add_command(label="Close Other Tabs", command=lambda: self._close_other_tabs(clicked_tab))
                menu.add_separator()
                menu.add_command(label="🗋 New Document Tab", command=self.new_document_tab)
                menu.add_command(label="⊞ New Spreadsheet Tab", command=self.new_spreadsheet_tab)
                menu.tk_popup(event.x_root, event.y_root)
        except:
            pass
    
    def _on_tab_middle_click(self, event):
        """Middle-click on a tab closes it"""
        try:
            clicked_tab_idx = self.notebook.index(f"@{event.x},{event.y}")
            if 0 <= clicked_tab_idx < len(self.tabs):
                self.close_tab(self.tabs[clicked_tab_idx])
        except Exception:
            pass
    
    def _close_other_tabs(self, keep_tab):
        """Close all tabs except the specified one"""
        tabs_to_close = [t for t in self.tabs if t != keep_tab]
        for tab in tabs_to_close:
            self.close_tab(tab)
    
    def _schedule_position_update(self, event=None):
        """Schedule position update with debouncing for performance"""
        if not self._position_update_pending:
            self._position_update_pending = True
            self.after(50, self._do_position_update)
        self._schedule_outline_update()
    
    def _do_position_update(self):
        """Actually update position after debounce"""
        self._position_update_pending = False
        self._update_position()
        self._update_word_count()
        if self.typewriter_var.get() and self.current_tab:
            self.current_tab.center_cursor_vertically()
    
    def _on_modified(self, event=None):
        """Handle text modification - called by tab's source editor"""
        if self.current_tab and hasattr(self.current_tab, 'source_editor'):
            if self.current_tab.source_editor.edit_modified():
                self.current_tab.is_modified = True
                self._update_tab_title(self.current_tab)
                self._update_title()
                self.current_tab.source_editor.edit_modified(False)
    
    def _update_position(self, event=None):
        """Update cursor position and active page state in status bar and page controls."""
        try:
            if self.current_tab:
                if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                    self.position_label.config(text=f"Cell {self.current_tab.coord_var.get()}")
                else:
                    self._sync_active_page_ui(self.current_tab)
        except:
            pass
    
    def _update_word_count(self):
        """Update word and character count in status bar, including highlighted selection counts"""
        try:
            if self.current_tab:
                if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                    cell_count = len(self.current_tab.engine.raw_cells)
                    (min_r, min_c), (max_r, max_c) = self.current_tab.grid_widget.get_selected_range()
                    sel_cells = (max_r - min_r + 1) * (max_c - min_c + 1)
                    if sel_cells > 1:
                        s_nums = []
                        for r in range(min_r, max_r + 1):
                            for c in range(min_c, max_c + 1):
                                v = self.current_tab.engine.get_value(r, c)
                                if isinstance(v, (int, float)) and not isinstance(v, bool):
                                    s_nums.append(float(v))
                        if s_nums:
                            s_sum = sum(s_nums)
                            s_avg = s_sum / len(s_nums)
                            self.word_count_label.config(text=f"Sel: {sel_cells} | Sum: {s_sum:,.2f} | Avg: {s_avg:,.2f}")
                        else:
                            self.word_count_label.config(text=f"Selected: {sel_cells} cells | Populated: {cell_count}")
                    else:
                        self.word_count_label.config(text=f"Cells: {cell_count} populated")
                else:
                    content = self.current_tab.get_content()
                    char_count = len(content)
                    words = content.split()
                    word_count = len(words)
                    
                    # Check if there is a highlighted selection in the active view
                    active_widget = self.current_tab.source_editor
                    sel_text = ""
                    try:
                        if active_widget.tag_ranges(tk.SEL):
                            sel_text = active_widget.get(tk.SEL_FIRST, tk.SEL_LAST)
                    except tk.TclError:
                        sel_text = ""
                    
                    if sel_text:
                        sel_words = len(sel_text.split())
                        sel_chars = len(sel_text)
                        self.word_count_label.config(
                            text=f"Words: {sel_words} / {word_count} | Chars: {sel_chars} / {char_count}"
                        )
                    else:
                        self.word_count_label.config(text=f"Words: {word_count} | Chars: {char_count}")
            else:
                self.word_count_label.config(text="Words: 0 | Chars: 0")
        except Exception:
            pass
    
    def _update_title(self):
        """Update window title"""
        title = "MarkItDown Notepad"
        if self.current_tab:
            if self.current_tab.file_path:
                title = f"{os.path.basename(self.current_tab.file_path)} - {title}"
            else:
                title = f"{self.current_tab.get_display_name()} - {title}"
            if self.current_tab.is_modified:
                title = f"*{title}"
        self.title(title)
    
    def _update_mode_display(self):
        """Update mode display in status bar for current tab"""
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.mode_var.set("spreadsheet")
                self.source_view_var.set(False)
                self.mode_label.config(text="Spreadsheet View")
                if hasattr(self, 'source_view_cb'):
                    self.source_view_cb.config(state="disabled")
            else:
                if hasattr(self, 'source_view_cb'):
                    self.source_view_cb.config(state="normal")
                mode = self.current_tab.current_mode
                self.mode_var.set(mode)
                self.source_view_var.set(mode == "source")
                self.mode_label.config(text="Source View" if mode == "source" else "Visual View")
                self._set_format_buttons_enabled(True)
    
    def _set_status(self, message):
        """Set status bar message"""
        self.status_label.config(text=message)
    
    # === View Mode Methods ===
    
    def _toggle_word_wrap(self):
        """Toggle word wrap in source editor"""
        self.word_wrap = not self.word_wrap
        self.wrap_var.set(self.word_wrap)
        
        for tab in self.tabs:
            tab.set_wrap(self.word_wrap)
        
        # Update status bar
        self.wrap_label.config(text=f"Wrap: {'On' if self.word_wrap else 'Off'}")
        status = "Word wrap enabled" if self.word_wrap else "Word wrap disabled (horizontal scroll)"
        self._set_status(status)

    def _toggle_typewriter_shortcut(self):
        """Flip typewriter_var and toggle typewriter scrolling for Ctrl+Shift+T."""
        self.typewriter_var.set(not self.typewriter_var.get())
        self._toggle_typewriter_scrolling()
        return "break"

    def _toggle_typewriter_scrolling(self):
        """Toggle typewriter scrolling (keep cursor line vertically centered)"""
        enabled = bool(self.typewriter_var.get())
        self.theme['typewriter_scrolling'] = enabled
        self._save_theme()
        if enabled and self.current_tab:
            self.current_tab.center_cursor_vertically()
        self._set_status(
            "Typewriter scrolling enabled (cursor centered)"
            if enabled else "Typewriter scrolling disabled"
        )
    
    def _toggle_large_file_mode(self):
        """Toggle large file mode for better performance with big files"""
        is_large = self.large_file_var.get()
        
        if self.current_tab and hasattr(self.current_tab, 'source_editor'):
            if is_large:
                # Disable expensive operations
                self.current_tab.source_editor.config(undo=False)
                self._set_status("Large file mode: undo disabled for performance")
            else:
                # Re-enable
                self.current_tab.source_editor.config(undo=True)
                self._set_status("Normal mode: full features enabled")
    
    def _toggle_live_render(self):
        enabled = self.live_render_var.get()
        for tab in self.tabs:
            if hasattr(tab, 'visual_viewer'):
                tab.visual_viewer.live_render_enabled = enabled
        self.theme['live_render_enabled'] = enabled
        self._save_theme()
    
    # === Zoom & Page Layout ===
    
    @staticmethod
    def _clamp_zoom(pct):
        try:
            return max(25, min(400, int(pct)))
        except (TypeError, ValueError):
            return 100
    
    def _on_ctrl_mousewheel(self, event):
        """Handle Ctrl+MouseWheel for zoom"""
        if event.delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()
        return "break"  # Prevent default scrolling
    
    def _set_zoom(self, pct, save=True):
        """Set the global zoom (percent) and apply it to every tab."""
        pct = self._clamp_zoom(pct)
        self.zoom_pct = pct
        self.theme['zoom_pct'] = pct
        for tab in self.tabs:
            tab.set_zoom(pct / 100.0)
        self._update_zoom_widgets()
        if save:
            if self._zoom_save_job:
                self.after_cancel(self._zoom_save_job)
            self._zoom_save_job = self.after(500, self._save_theme)
    
    def zoom_in(self):
        """Move to the next zoom step"""
        for step in self.ZOOM_STEPS:
            if step > self.zoom_pct:
                self._set_zoom(step)
                return
    
    def zoom_out(self):
        """Move to the previous zoom step"""
        for step in reversed(self.ZOOM_STEPS):
            if step < self.zoom_pct:
                self._set_zoom(step)
                return
    
    def zoom_reset(self):
        """Reset zoom to 100%"""
        self._set_zoom(100)
    
    def zoom_fit_width(self):
        """Zoom so the page exactly fills the available width"""
        if not self.current_tab:
            return
        tab = self.current_tab
        if getattr(tab, 'tab_type', 'document') == 'spreadsheet':
            self._set_zoom(100)
            return
        page = tab.source_page
        self._set_zoom(int(page.fit_zoom() * 100))
    
    def _update_zoom_widgets(self):
        """Sync the status-bar zoom controls with the current zoom"""
        if not hasattr(self, 'zoom_label'):
            return
        self._zoom_updating = True
        try:
            self.zoom_label.config(text=f"{self.zoom_pct}%")
            self.zoom_scale.set(self.zoom_pct)
        finally:
            self._zoom_updating = False
    
    def _on_zoom_scale(self, value):
        if self._zoom_updating:
            return
        pct = int(round(float(value) / 5.0) * 5)
        if pct != self.zoom_pct:
            self._set_zoom(pct)
    
    def _apply_page_settings(self):
        """Persist page layout choices from the View menu and push them to every tab"""
        self.theme['page_layout'] = bool(self.page_layout_var.get())
        self.theme['page_size'] = self.page_size_var.get()
        self.theme['page_margin'] = self.page_margin_var.get()
        cur = self.current_tab
        if cur and getattr(cur, 'tab_type', 'document') == 'document' and hasattr(cur, 'source_editor'):
            try:
                line1 = cur.source_editor.get("1.0", "1.end")
                if _DOC_LAYOUT_RE.match(line1):
                    content = cur.source_editor.get("1.0", "end-1c").replace("\ufffc", "")
                    updated = set_doc_layout_in_content(
                        content,
                        {
                            'page_size': self.theme['page_size'],
                            'margin': self.theme['page_margin'],
                        },
                        default_page_size=self.theme['page_size'],
                        default_margin=self.theme['page_margin'],
                    )
                    new_line1 = updated.split('\n', 1)[0]
                    if new_line1 != line1 and _DOC_LAYOUT_RE.match(new_line1):
                        _atomic_text_replace(cur.source_editor, "1.0", "1.end", new_line1)
                        cur.is_modified = True
                        self._update_tab_title(cur)
                        self._update_title()
                        cur._apply_syntax_highlighting()
            except Exception:
                pass
        for tab in self.tabs:
            tab.apply_page_settings()
        if self.current_tab and getattr(self.current_tab, 'tab_type', 'document') == 'document':
            self._sync_active_page_ui(self.current_tab)
        self._schedule_page_nav_update()
        self._save_theme()
    
    def _show_source_mode(self):
        """Switch current tab to raw Markdown source editing view"""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return

        self.current_tab.switch_mode("source", self.theme)
        self.source_view_var.set(True)
        self.mode_var.set("source")
        if hasattr(self, 'mode_label'):
            self.mode_label.config(text="Source View")
        self._set_format_buttons_enabled(True)
        self.current_tab.source_editor.focus_set()
        if getattr(self, 'find_bar', None) and self.find_bar.is_visible:
            self.find_bar._on_query_change()
        self._set_status("Source View — raw Markdown syntax")

    def _show_visual_mode(self):
        """Switch current tab to formatted visual presentation view"""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return

        self.current_tab.switch_mode("visual", self.theme)
        self.source_view_var.set(False)
        self.mode_var.set("visual")
        if hasattr(self, 'mode_label'):
            self.mode_label.config(text="Visual View")
        self._set_format_buttons_enabled(True)
        self.current_tab.source_editor.focus_set()
        if getattr(self, 'find_bar', None) and self.find_bar.is_visible:
            self.find_bar._on_query_change()
        self._set_status("Visual View — formatted document canvas")

    def _on_source_view_toggle(self):
        """Toggle callback for the Source View checkbox"""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return
        if self.source_view_var.get():
            self._show_source_mode()
        else:
            self._show_visual_mode()

    def toggle_source_view(self):
        """Shortcut action for Ctrl+E"""
        self.source_view_var.set(not self.source_view_var.get())
        self._on_source_view_toggle()
        return "break"

    def _toggle_mode(self):
        """Toggle between source view and visual view"""
        return self.toggle_source_view()

    def _refresh_active_visual_view(self):
        """Refresh visual viewer content if currently in visual mode"""
        if self.current_tab and self.current_tab.current_mode == "visual":
            try:
                ypos = self.current_tab.visual_viewer.text_widget.yview()[0]
            except Exception:
                ypos = 0.0
            content = self.current_tab.source_editor.get("1.0", tk.END).rstrip()
            self.current_tab.visual_viewer.set_content(content)
            try:
                self.current_tab.visual_viewer.text_widget.yview_moveto(ypos)
            except Exception:
                pass

    def _on_visual_edit(self, content):
        """Called when visual editor content changes"""
        pass
    
    # === Focus Mode ===
    
    def _toggle_focus_mode(self):
        """Toggle focus mode on/off"""
        if self.focus_mode_active:
            self._exit_focus_mode()
        else:
            self._enter_focus_mode()
    
    def _fullscreen_desk_color(self):
        """Darker desk colour used while in full-screen focus mode."""
        return _shade_color(self.theme.get('desk_bg', '#d9dce1'), -0.55)

    def _focus_active_editor(self):
        if not self.current_tab:
            return
        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            self.current_tab.grid_widget.focus_set()
        elif hasattr(self.current_tab, 'source_editor'):
            self.current_tab.source_editor.focus_set()

    def _enter_focus_mode(self):
        """Enter distraction-free full screen: hide all chrome and show the same page widgets on a dark desk."""
        if self.focus_mode_active or not self.current_tab:
            return
        self.focus_mode_active = True
        self._pre_fs = {
            'geometry': self.geometry(),
            'state': self.state(),
            'outline': self.outline_visible,
            'page_nav': getattr(self, 'page_nav_visible', False),
            'comments': getattr(self, 'comments_visible', False),
            'ai': self.ai_sidebar_visible,
        }

        # Hide side panels, then the chrome
        if self.outline_visible:
            self._toggle_outline_panel()
        if getattr(self, 'page_nav_visible', False):
            self._toggle_page_nav_panel()
        if getattr(self, 'comments_visible', False):
            self._toggle_comments_panel()
        if self.ai_sidebar_visible:
            self._toggle_ai_sidebar()
        self.config(menu="")
        self.toolbar_frame.pack_forget()
        self.status_bar.pack_forget()
        self.outer_paned.pack_configure(padx=0, pady=0)

        # Hide the tab strip but keep the notebook (and every tab widget) intact
        style = ttk.Style()
        style.layout('Hidden.TNotebook.Tab', [])
        style.configure('Hidden.TNotebook', borderwidth=0, tabmargins=0)
        self.notebook.configure(style='Hidden.TNotebook')

        desk = self._fullscreen_desk_color()
        self.configure(bg=desk)
        for tab in self.tabs:
            tab.apply_desk_color(desk)

        self.attributes('-fullscreen', True)
        self.focus_escape_binding = self.bind("<Escape>", self._on_fullscreen_escape)
        self._show_fullscreen_hint()
        self.after(100, self._focus_active_editor)

    def _on_fullscreen_escape(self, event=None):
        """Escape leaves full screen, unless a dialog window has the focus."""
        widget = self.focus_get()
        if widget is not None and widget.winfo_toplevel() is not self:
            return
        self._exit_focus_mode()

    def _show_fullscreen_hint(self):
        self._hide_fullscreen_hint()
        self._fs_hint = tk.Label(self, text="Press Esc or F11 to exit full screen", bg="#222222", fg="#f0f0f0",
                                 font=(SANS_FONT, 10), padx=14, pady=6)
        self._fs_hint.place(relx=0.5, rely=0.96, anchor='s')
        self._fs_hint_job = self.after(2500, self._hide_fullscreen_hint)

    def _hide_fullscreen_hint(self):
        job = getattr(self, '_fs_hint_job', None)
        if job:
            try:
                self.after_cancel(job)
            except Exception:
                pass
            self._fs_hint_job = None
        if self._fs_hint is not None:
            self._fs_hint.destroy()
            self._fs_hint = None

    def _exit_focus_mode(self):
        """Leave full screen and restore the normal window chrome."""
        if not self.focus_mode_active:
            return
        self.focus_mode_active = False
        self._hide_fullscreen_hint()

        if self.focus_escape_binding:
            self.unbind("<Escape>", self.focus_escape_binding)
            self.focus_escape_binding = None

        self.attributes('-fullscreen', False)

        # Restore chrome in pack order: toolbar (top), status bar (bottom), then the paned area
        self.configure(bg=self.theme.get('desk_bg', '#dcd6e8'))
        self.config(menu=self.menubar)
        self.toolbar_frame.pack(fill=tk.X, padx=5, pady=2, before=self.outer_paned)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X, before=self.outer_paned)
        self.outer_paned.pack_configure(padx=5, pady=5)
        self.notebook.configure(style='TNotebook')
        for tab in self.tabs:
            tab.apply_desk_color(self.theme.get('desk_bg', '#d9dce1'))

        pre = self._pre_fs or {}
        self.update_idletasks()
        if pre.get('state') == 'zoomed':
            self.state('zoomed')
        elif pre.get('geometry'):
            self.geometry(pre['geometry'])

        if pre.get('outline') and not self.outline_visible:
            self._toggle_outline_panel()
        if pre.get('page_nav') and not getattr(self, 'page_nav_visible', False):
            self._toggle_page_nav_panel()
        if pre.get('comments') and not getattr(self, 'comments_visible', False):
            self._toggle_comments_panel()
        if pre.get('ai') and not self.ai_sidebar_visible:
            self._toggle_ai_sidebar()
        self._pre_fs = None

        self._focus_active_editor()
        self._set_status("Ready")
    
    # === File Operations ===

    def new_file(self):
        """Create a new file - now creates a new tab"""
        self.new_tab()
        self._set_status("New file created")
    
    def open_file(self, filepath=None):
        """Open a markdown, text, or converted document in a new tab"""
        if not filepath:
            filetypes = [
                ("All Supported Files", "*.md *.markdown *.txt *.pdf *.epub *.docx *.pptx *.xlsx *.xls *.html *.htm *.csv *.json *.xml *.msg *.py *.js *.wav *.mp3"),
                ("Markdown & Text files", "*.md *.markdown *.txt *.csv *.json *.xml *.py *.js"),
                ("PDF documents", "*.pdf"),
                ("EPUB eBooks", "*.epub"),
                ("Microsoft Word", "*.docx"),
                ("Microsoft PowerPoint", "*.pptx"),
                ("Microsoft Excel", "*.xlsx *.xls"),
                ("HTML files", "*.html *.htm"),
                ("All files", "*.*")
            ]
            filepath = filedialog.askopenfilename(filetypes=filetypes)
            if not filepath:
                return

        filepath = os.path.normpath(filepath)

        # Check if already open in a tab
        for tab in self.tabs:
            existing_p = tab.file_path or getattr(tab, 'source_file_path', None)
            if existing_p and os.path.normpath(existing_p) == filepath:
                self.notebook.select(tab)
                self._set_status(f"File already open: {os.path.basename(filepath)}")
                return

        ext = Path(filepath).suffix.lower()

        # If it's a spreadsheet format, route directly to open_as_spreadsheet
        if ext in ('.csv', '.tsv', '.xlsx', '.xls', '.mdsheet') and SPREADSHEET_AVAILABLE:
            self.open_as_spreadsheet(filepath)
            return

        # If it's a binary/document format supported by MarkItDown, route directly to MarkItDown
        if MARKITDOWN_AVAILABLE and ext in MARKITDOWN_DOCUMENT_EXTENSIONS:
            self.open_with_markitdown(filepath)
            return

        # Attempt reading as plain text / markdown
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            tab = self.new_tab(file_path=filepath)
            tab.visual_viewer.set_base_path(os.path.dirname(filepath))
            tab.set_content(content)
            tab.is_modified = False
            self._update_tab_title(tab)
            self._sync_active_page_ui(tab)
            self._schedule_outline_update()
            self._set_status(f"Opened: {filepath}")
            self._add_to_recent_files(filepath)
        except UnicodeDecodeError:
            # Fallback to MarkItDown if available
            if MARKITDOWN_AVAILABLE:
                self.open_with_markitdown(filepath)
            else:
                messagebox.showerror("Error", f"Could not decode file '{os.path.basename(filepath)}' as text/UTF-8.")
        except Exception as e:
            messagebox.showerror("Error", f"Could not open file:\n{e}")

    def open_with_markitdown(self, filepath=None):
        """Open any file and convert with MarkItDown in a background thread."""
        if not MARKITDOWN_AVAILABLE or self.md_converter is None:
            messagebox.showwarning(
                "MarkItDown Not Available",
                "MarkItDown is not installed.\n\nInstall with:\npip install 'markitdown[all]'"
            )
            return
        
        if not filepath:
            filetypes = [
                ("All Supported Files", "*.pdf *.epub *.docx *.pptx *.xlsx *.xls *.html *.htm *.csv *.json *.xml *.msg *.jpg *.jpeg *.png *.gif *.bmp *.wav *.mp3 *.md *.txt"),
                ("PDF documents", "*.pdf"),
                ("EPUB eBooks", "*.epub"),
                ("Word documents", "*.docx"),
                ("PowerPoint", "*.pptx"),
                ("Excel files", "*.xlsx *.xls"),
                ("HTML files", "*.html *.htm"),
                ("Images", "*.jpg *.jpeg *.png *.gif *.bmp"),
                ("Audio", "*.wav *.mp3"),
                ("All files", "*.*")
            ]
            filepath = filedialog.askopenfilename(filetypes=filetypes)
            if not filepath:
                return

        filepath = os.path.normpath(filepath)

        # Check if already open in a tab
        for tab in self.tabs:
            existing_p = tab.file_path or getattr(tab, 'source_file_path', None)
            if existing_p and os.path.normpath(existing_p) == filepath:
                self.notebook.select(tab)
                self._set_status(f"File already open: {os.path.basename(filepath)}")
                return

        # Check image extraction before starting background thread to avoid UI dialog races
        extract_images = False
        default_assets_dir = DocumentImageExtractor.get_default_assets_dir(filepath) if DOC_IMAGE_EXTRACTOR_AVAILABLE else os.path.join(os.path.dirname(filepath), "assets")
        output_dir = default_assets_dir

        if ImageExtractor.can_extract(filepath):
            extract_images = messagebox.askyesno(
                "Extract & Display Images?",
                "This document contains embedded images.\n\n"
                f"Would you like to extract them inline to:\n{os.path.basename(default_assets_dir)}/\n\n"
                "Images will be displayed inline throughout the markdown text.",
                default=messagebox.YES
            )
            if not extract_images:
                output_dir = None

        # Create non-blocking progress dialog
        progress_dialog = tk.Toplevel(self)
        progress_dialog.title("Converting Document")
        progress_dialog.geometry("400x140")
        progress_dialog.transient(self)
        progress_dialog.grab_set()
        progress_dialog.resizable(False, False)
        
        frame = ttk.Frame(progress_dialog, padding=15)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text=f"Converting with MarkItDown:\n{os.path.basename(filepath)}", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 10))
        pbar = ttk.Progressbar(frame, mode="indeterminate")
        pbar.pack(fill=tk.X, pady=(0, 8))
        pbar.start(10)
        
        status_lbl = ttk.Label(frame, text="Processing document in background...", foreground="gray")
        status_lbl.pack(anchor=tk.W)

        self._set_status(f"Converting: {os.path.basename(filepath)}...")

        conv_queue = queue.Queue()

        def worker():
            try:
                result = self.md_converter.convert(filepath)
                raw_content = str(getattr(result, 'text_content', None) or getattr(result, 'markdown', '') or "")
                extracted = {}

                if extract_images and output_dir and DOC_IMAGE_EXTRACTOR_AVAILABLE:
                    content, extracted, assets_path = DocumentImageExtractor.extract_and_integrate(
                        filepath, output_dir=output_dir, raw_markdown=raw_content, clean_text=True
                    )
                else:
                    if TEXT_CLEANER_AVAILABLE:
                        content = clean_document(raw_content)
                    else:
                        content = _sanitize_markdown_tables_fallback(raw_content)

                if COMMENTS_AVAILABLE and Path(filepath).suffix.lower() == '.docx':
                    docx_threads = extract_docx_comments(filepath)
                    if docx_threads:
                        content = integrate_docx_comments_into_markdown(content, docx_threads)

                conv_queue.put(('success', content, extracted, output_dir if extract_images else None, filepath))
            except Exception as e:
                conv_queue.put(('error', str(e), filepath))

        def poll_queue():
            try:
                msg_type, *args = conv_queue.get_nowait()
                try:
                    pbar.stop()
                    progress_dialog.destroy()
                except Exception:
                    pass

                if msg_type == 'success':
                    content, extracted, out_dir, fpath = args
                    ext_low = Path(fpath).suffix.lower()
                    is_non_md = (ext_low in MARKITDOWN_DOCUMENT_EXTENSIONS) or (ext_low not in ('.md', '.markdown', '.txt'))
                    tab = self.new_tab(file_path=None if is_non_md else fpath)
                    if is_non_md:
                        tab.source_file_path = fpath
                    tab.visual_viewer.set_base_path(out_dir if out_dir else os.path.dirname(fpath))
                    tab.set_content(content)
                    tab.is_modified = False
                    self._update_tab_title(tab)
                    self._update_title()

                    self._add_to_recent_files(fpath)

                    imported_comments = parse_document_comments(content) if COMMENTS_AVAILABLE else []
                    comment_suffix = f" ({len(imported_comments)} comment thread(s))" if imported_comments else ""

                    img_count = len(extracted)
                    if img_count > 0:
                        self._set_status(f"Converted: {os.path.basename(fpath)} ({img_count} images extracted){comment_suffix}")
                        messagebox.showinfo(
                            "Conversion Complete",
                            f"Successfully converted '{os.path.basename(fpath)}' to Markdown.\n\n"
                            f"Extracted {img_count} image(s) to: {out_dir}"
                        )
                    else:
                        self._set_status(f"Converted: {os.path.basename(fpath)}{comment_suffix}")

                    self._schedule_comments_update()
                    if imported_comments and not getattr(self, 'comments_visible', False):
                        self._toggle_comments_panel()
                elif msg_type == 'error':
                    err_msg, fpath = args
                    messagebox.showerror("Conversion Error", f"Could not convert '{os.path.basename(fpath)}':\n{err_msg}")
                    self._set_status("Conversion failed")
            except queue.Empty:
                if progress_dialog.winfo_exists():
                    self.after(50, poll_queue)

        threading.Thread(target=worker, daemon=True).start()
        self.after(50, poll_queue)
    
    def save_file(self):
        """Save the current tab's file"""
        if not self.current_tab:
            return False

        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            if self.current_tab.file_path:
                ok = save_spreadsheet_file(self.current_tab, self.current_tab.file_path)
                if ok:
                    self.current_tab.is_modified = False
                    self._update_tab_title(self.current_tab)
                    self._update_title()
                    self._set_status(f"Saved spreadsheet: {self.current_tab.file_path}")
                return ok
            else:
                return self.save_file_as()
            
        if self.current_tab.file_path:
            if Path(self.current_tab.file_path).suffix.lower() in MARKITDOWN_DOCUMENT_EXTENSIONS:
                return self.save_file_as()
            try:
                content = self.current_tab.get_content()
                with open(self.current_tab.file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                self.current_tab.is_modified = False
                self._update_tab_title(self.current_tab)
                self._update_title()
                self._set_status(f"Saved: {self.current_tab.file_path}")
                return True
            except Exception as e:
                messagebox.showerror("Error", f"Could not save file:\n{e}")
                return False
        else:
            return self.save_file_as()
    
    def save_file_as(self):
        """Save the current tab's file with a new name"""
        if not self.current_tab:
            return False

        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            filetypes = [
                ("CSV files", "*.csv"),
                ("Excel files", "*.xlsx"),
                ("Tab-separated files", "*.tsv"),
                ("MarkItDown Spreadsheet", "*.mdsheet"),
                ("All files", "*.*")
            ]
            filepath = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=filetypes
            )
            if filepath:
                ok = save_spreadsheet_file(self.current_tab, filepath)
                if ok:
                    self.current_tab.file_path = filepath
                    self.current_tab.is_modified = False
                    self._update_tab_title(self.current_tab)
                    self._update_title()
                    self._set_status(f"Saved spreadsheet: {filepath}")
                    self._add_to_recent_files(filepath)
                return ok
            return False
            
        filetypes = [
            ("Markdown files", "*.md"),
            ("Text files", "*.txt"),
            ("All files", "*.*")
        ]

        save_kwargs = {"defaultextension": ".md", "filetypes": filetypes}
        ref_src = getattr(self.current_tab, 'source_file_path', None)
        if not self.current_tab.file_path and ref_src:
            save_kwargs["initialfile"] = Path(ref_src).stem + ".md"
            save_kwargs["initialdir"] = os.path.dirname(ref_src)
        elif self.current_tab.file_path and Path(self.current_tab.file_path).suffix.lower() in MARKITDOWN_DOCUMENT_EXTENSIONS:
            save_kwargs["initialfile"] = Path(self.current_tab.file_path).stem + ".md"
            save_kwargs["initialdir"] = os.path.dirname(self.current_tab.file_path)

        filepath = filedialog.asksaveasfilename(**save_kwargs)
        
        if filepath:
            try:
                content = self.current_tab.get_content()
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                self.current_tab.file_path = filepath
                self.current_tab.is_modified = False
                self._update_tab_title(self.current_tab)
                self._update_title()
                self._set_status(f"Saved: {filepath}")
                
                # Update visual viewer base path
                self.current_tab.visual_viewer.set_base_path(os.path.dirname(filepath))
                
                # Add to recent files
                self._add_to_recent_files(filepath)
                return True
            except Exception as e:
                messagebox.showerror("Error", f"Could not save file:\n{e}")
                return False
        return False
    
    def _confirm_discard(self):
        """Ask user to confirm discarding changes - returns True if OK to proceed"""
        if not self.current_tab or not self.current_tab.is_modified:
            return True
            
        result = messagebox.askyesnocancel(
            "Unsaved Changes",
            "You have unsaved changes. Do you want to save them?"
        )
        if result is None:  # Cancel
            return False
        if result:  # Yes
            return self.save_file()
        return True  # No
    
    # === Edit Operations ===
    
    def undo(self):
        """Undo last action"""
        aux = self._focused_aux_widget()
        if aux is not None:
            try:
                if hasattr(aux, 'edit_undo'):
                    aux.edit_undo()
                else:
                    aux.event_generate("<<Undo>>")
            except tk.TclError:
                pass
            return "break"
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.current_tab.grid_widget.undo()
            elif hasattr(self.current_tab, 'source_editor'):
                try:
                    self.current_tab.source_editor.edit_undo()
                    self.current_tab.is_modified = True
                    self._update_tab_title(self.current_tab)
                    self._schedule_syntax_highlight()
                    self._refresh_active_visual_view()
                    self._sync_active_page_ui(self.current_tab)
                    self._schedule_outline_update()
                    self._schedule_page_nav_update()
                except tk.TclError:
                    pass
        return "break"
    
    def redo(self):
        """Redo last undone action"""
        aux = self._focused_aux_widget()
        if aux is not None:
            try:
                if hasattr(aux, 'edit_redo'):
                    aux.edit_redo()
                else:
                    aux.event_generate("<<Redo>>")
            except tk.TclError:
                pass
            return "break"
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.current_tab.grid_widget.redo()
            elif hasattr(self.current_tab, 'source_editor'):
                try:
                    self.current_tab.source_editor.edit_redo()
                    self.current_tab.is_modified = True
                    self._update_tab_title(self.current_tab)
                    self._schedule_syntax_highlight()
                    self._refresh_active_visual_view()
                    self._sync_active_page_ui(self.current_tab)
                    self._schedule_outline_update()
                    self._schedule_page_nav_update()
                except tk.TclError:
                    pass
        return "break"
    
    def cut(self):
        """Cut selected text or cells"""
        aux = self._focused_aux_widget()
        if aux is not None:
            try:
                aux.event_generate("<<Cut>>")
            except tk.TclError:
                pass
            return "break"
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.current_tab.cut()
            elif hasattr(self.current_tab, 'source_editor'):
                self.current_tab.source_editor.event_generate("<<Cut>>")
        return "break"
    
    def copy(self):
        """Copy selected text or cells"""
        aux = self._focused_aux_widget()
        if aux is not None:
            try:
                aux.event_generate("<<Copy>>")
            except tk.TclError:
                pass
            return "break"
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.current_tab.grid_widget.copy_selection()
            elif hasattr(self.current_tab, 'source_editor'):
                self.current_tab.source_editor.event_generate("<<Copy>>")
        return "break"
    
    def paste(self):
        """Paste from clipboard with smart detection of tables and images"""
        aux = self._focused_aux_widget()
        if aux is not None:
            try:
                aux.event_generate("<<Paste>>")
            except tk.TclError:
                pass
            return "break"
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.current_tab.grid_widget.paste_clipboard()
                return "break"
            return self._handle_smart_paste()
        return "break"

    def _insert_smart_pasted_text(self, editor, text_to_insert):
        try:
            if editor.tag_ranges(tk.SEL):
                editor.delete(tk.SEL_FIRST, tk.SEL_LAST)
        except Exception:
            pass
        editor.insert(tk.INSERT, text_to_insert)
        self.current_tab.is_modified = True
        self._update_tab_title(self.current_tab)
        self._schedule_syntax_highlight()
        self._refresh_active_visual_view()
        editor.see(tk.INSERT)

    def _get_document_assets_dir(self):
        if self.current_tab and self.current_tab.file_path:
            doc_dir = os.path.dirname(self.current_tab.file_path)
            stem = os.path.splitext(os.path.basename(self.current_tab.file_path))[0]
            return os.path.join(doc_dir, f"{stem}_assets")
        home = os.path.expanduser("~")
        return os.path.join(home, ".markitdown_assets")

    def _compute_relative_asset_path(self, fpath):
        if self.current_tab and self.current_tab.file_path:
            doc_dir = os.path.dirname(self.current_tab.file_path)
            try:
                return os.path.relpath(fpath, doc_dir).replace('\\', '/')
            except ValueError:
                pass
        return fpath.replace('\\', '/')

    def _handle_smart_paste(self, event=None):
        """Smart paste: converts Excel/Sheets/Calc TSV tables, HTML tables, pipe tables, or clipboard images."""
        if not self.current_tab:
            return "break"
        editor = self.current_tab.source_editor

        # 1. Try clipboard text first
        clip_text = None
        try:
            clip_text = self.clipboard_get()
        except tk.TclError:
            pass

        if clip_text:
            # HTML table detection
            html_table = parse_html_table_to_markdown(clip_text)
            if html_table:
                self._insert_smart_pasted_text(editor, html_table)
                self._set_status("Pasted formatted table from HTML")
                return "break"

            # Spreadsheet TSV detection (Excel / Google Sheets / Calc)
            tsv_table = parse_spreadsheet_tsv_to_markdown(clip_text)
            if tsv_table:
                self._insert_smart_pasted_text(editor, tsv_table)
                self._set_status("Pasted spreadsheet cells as Markdown table")
                return "break"

            # Existing messy pipe table detection
            pipe_table = format_existing_pipe_table_on_paste(clip_text)
            if pipe_table:
                self._insert_smart_pasted_text(editor, pipe_table)
                self._set_status("Pasted and auto-aligned Markdown table")
                return "break"

            # Standard text paste
            self._insert_smart_pasted_text(editor, clip_text)
            return "break"

        # 2. Check for clipboard image (screenshots)
        if PIL_AVAILABLE:
            try:
                from PIL import ImageGrab
                img = ImageGrab.grabclipboard()
                if img is not None:
                    if hasattr(img, 'save'):
                        assets_dir = self._get_document_assets_dir()
                        os.makedirs(assets_dir, exist_ok=True)
                        import time
                        ts = int(time.time() * 1000)
                        fname = f"figure_{ts}.png"
                        fpath = os.path.join(assets_dir, fname)
                        img.save(fpath, format="PNG")
                        rel_path = self._compute_relative_asset_path(fpath)
                        img_md = f"\n![Figure|width=550,align=center]({rel_path})\n\n"
                        self._insert_smart_pasted_text(editor, img_md)
                        self._set_status("Pasted image from clipboard into document assets")
                        return "break"
                    elif isinstance(img, list) and img:
                        inserted_any = False
                        for p in img:
                            if isinstance(p, str) and os.path.splitext(p)[1].lower() in ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'):
                                rel_p = self._compute_relative_asset_path(p)
                                stem = os.path.splitext(os.path.basename(p))[0]
                                img_md = f"\n![{stem}|width=550,align=center]({rel_p})\n\n"
                                self._insert_smart_pasted_text(editor, img_md)
                                inserted_any = True
                        if inserted_any:
                            self._set_status("Pasted image file(s) as Markdown figure(s)")
                            return "break"
            except Exception as e:
                print(f"Error grabbing clipboard image: {e}")

        return "break"
    
    def select_all(self):
        """Select all text or all populated spreadsheet cells"""
        aux = self._focused_aux_widget()
        if aux is not None:
            try:
                if isinstance(aux, tk.Text):
                    aux.tag_add(tk.SEL, "1.0", "end-1c")
                elif hasattr(aux, 'selection_range'):
                    aux.selection_range(0, tk.END)
            except Exception:
                pass
            return "break"
        if self.current_tab:
            if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
                self.current_tab.select_all()
            elif hasattr(self.current_tab, 'source_editor'):
                self.current_tab.source_editor.tag_add(tk.SEL, "1.0", "end-1c")
        return "break"

    def clean_current_document(self):
        """Clean and reflow the current tab's markdown text using algorithmic normalization."""
        if not self.current_tab:
            return
        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            old_cells = {}
            new_cells = {}
            for (r, c), val in list(self.current_tab.engine.raw_cells.items()):
                if isinstance(val, str) and not val.startswith("="):
                    trimmed = val.strip()
                    if trimmed != val:
                        old_cells[(r, c)] = val
                        new_cells[(r, c)] = trimmed
                        self.current_tab.engine.set_cell(r, c, trimmed)
            if old_cells:
                self.current_tab.grid_widget._save_undo_state({"type": "batch_cells", "old_cells": old_cells, "new_cells": new_cells})
                self.current_tab.engine.recalculate_all()
                self.current_tab.grid_widget.redraw()
                self.current_tab.is_modified = True
                self._update_tab_title(self.current_tab)
                self._set_status(f"Trimmed whitespace in {len(old_cells)} spreadsheet cell(s)")
            else:
                self._set_status("Spreadsheet cells are already clean")
            return

        if not TEXT_CLEANER_AVAILABLE:
            messagebox.showwarning("Feature Unavailable", "Text cleaner module is not available.")
            return

        current_content = self.current_tab.get_content()
        if not current_content.strip():
            return

        cleaned = clean_document(current_content)
        if cleaned != current_content:
            self.current_tab.set_content(cleaned)
            self.current_tab.is_modified = True
            self._update_tab_title(self.current_tab)
            self._set_status("Document text cleaned and reflowed")
        else:
            self._set_status("Document text is already clean")

    def clean_selected_text(self):
        """Clean and reflow only the currently selected text in the active tab."""
        if not self.current_tab:
            return
        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            (min_r, min_c), (max_r, max_c) = self.current_tab.grid_widget.get_selected_range()
            old_cells = {}
            new_cells = {}
            for r in range(min_r, max_r + 1):
                for c in range(min_c, max_c + 1):
                    val = self.current_tab.engine.get_raw(r, c)
                    if isinstance(val, str) and not val.startswith("="):
                        trimmed = val.strip()
                        if trimmed != val:
                            old_cells[(r, c)] = val
                            new_cells[(r, c)] = trimmed
                            self.current_tab.engine.set_cell(r, c, trimmed)
            if old_cells:
                self.current_tab.grid_widget._save_undo_state({"type": "batch_cells", "old_cells": old_cells, "new_cells": new_cells})
                self.current_tab.engine.recalculate_all()
                self.current_tab.grid_widget.redraw()
                self.current_tab.is_modified = True
                self._update_tab_title(self.current_tab)
                self._set_status(f"Trimmed whitespace in {len(old_cells)} selected cell(s)")
            else:
                self._set_status("Selected cells are already clean")
            return

        if not TEXT_CLEANER_AVAILABLE:
            messagebox.showwarning("Feature Unavailable", "Text cleaner module is not available.")
            return

        # Canonical editor widget
        text_widget = getattr(self.current_tab, 'source_editor', None)
        if not text_widget:
            return

        try:
            sel_start = text_widget.index(tk.SEL_FIRST)
            sel_end = text_widget.index(tk.SEL_LAST)
            selected_text = text_widget.get(sel_start, sel_end)
        except tk.TclError:
            messagebox.showinfo("No Selection", "Please select text to clean and reflow.")
            return

        if not selected_text.strip():
            return

        cleaned = clean_document(selected_text)
        _atomic_text_replace(text_widget, sel_start, sel_end, cleaned)
        self.current_tab.is_modified = True
        self._update_tab_title(self.current_tab)
        self._schedule_syntax_highlight()
        self._set_status("Selected text cleaned and reflowed")
    
    def find_text(self):
        """Show the non-blocking docked Find bar (works in Source and Visual mode)"""
        if self.current_tab and getattr(self, 'find_bar', None):
            self.find_bar.show(replace_mode=False)
        return "break"
    
    # === Format Operations ===
    
    def _insert_format(self, prefix, suffix):
        """Insert formatting around selected text, or toggle formatting if already applied."""
        if not self.current_tab:
            return "break"

        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            if prefix == "**":
                self.current_tab.toggle_bold_selection()
            elif prefix == "*":
                self.current_tab.toggle_italic_selection()
            return "break"

        tab = self.current_tab
        editor = tab.source_editor
        p_len = len(prefix)
        s_len = len(suffix)

        try:
            first = editor.index(tk.SEL_FIRST)
            last = editor.index(tk.SEL_LAST)
            selected = editor.get(first, last)

            # Case A: Selection itself starts with prefix and ends with suffix (toggle off)
            is_wrapped_inside = False
            if prefix == "*":
                if selected.startswith("***") and selected.endswith("***") and len(selected) > 6:
                    is_wrapped_inside = True
                elif (selected.startswith("**") or selected.endswith("**")):
                    is_wrapped_inside = False
                elif len(selected) >= p_len + s_len and selected.startswith(prefix) and selected.endswith(suffix):
                    is_wrapped_inside = True
            elif len(selected) >= p_len + s_len and selected.startswith(prefix) and selected.endswith(suffix):
                is_wrapped_inside = True

            if is_wrapped_inside:
                inner = selected[p_len:-s_len]
                _atomic_text_replace(editor, first, last, inner)
                new_last = f"{first}+{len(inner)}c"
                editor.tag_add(tk.SEL, first, new_last)
                editor.mark_set(tk.INSERT, new_last)
                tab.is_modified = True
                self._update_tab_title(tab)
                tab._apply_syntax_highlighting()
                self._refresh_active_visual_view()
                return "break"

            # Case B: Prefix and suffix are immediately outside the selection (toggle off)
            can_unwrap_outside = False
            before = editor.get(f"{first}-{p_len}c", first)
            after = editor.get(last, f"{last}+{s_len}c")
            if before == prefix and after == suffix:
                can_unwrap_outside = True
                if prefix in ("*", "**"):
                    left_ctx = editor.get(f"{first} linestart", first)
                    right_ctx = editor.get(last, f"{last} lineend")
                    left_stars = len(left_ctx) - len(left_ctx.rstrip("*"))
                    right_stars = len(right_ctx) - len(right_ctx.lstrip("*"))
                    if prefix == "*":
                        can_unwrap_outside = (left_stars in (1, 3) and right_stars in (1, 3))
                    else:
                        can_unwrap_outside = (left_stars >= 2 and right_stars >= 2)

            if can_unwrap_outside:
                new_first = editor.index(f"{first}-{p_len}c")
                _atomic_text_replace(editor, new_first, f"{last}+{s_len}c", selected)
                new_last = f"{new_first}+{len(selected)}c"
                editor.tag_add(tk.SEL, new_first, new_last)
                editor.mark_set(tk.INSERT, new_last)
                tab.is_modified = True
                self._update_tab_title(tab)
                tab._apply_syntax_highlighting()
                self._refresh_active_visual_view()
                return "break"

            # Case C: Apply formatting around selected text
            _atomic_text_replace(editor, first, last, f"{prefix}{selected}{suffix}")
            new_sel_first = f"{first}+{p_len}c"
            new_sel_last = f"{first}+{p_len + len(selected)}c"
            editor.tag_add(tk.SEL, new_sel_first, new_sel_last)
            editor.mark_set(tk.INSERT, new_sel_last)
            editor.see(new_sel_last)
            tab.is_modified = True
            self._update_tab_title(tab)
            tab._apply_syntax_highlighting()
            self._refresh_active_visual_view()
            return "break"

        except tk.TclError:
            # No selection: handle cursor-only format toggle or insert marker pair
            insert_pos = editor.index(tk.INSERT)
            if prefix == suffix and prefix in ("**", "*", "==", "`", "~~"):
                line_no, col = map(int, insert_pos.split('.'))
                line_text = editor.get(f"{line_no}.0", f"{line_no}.end")
                left_ctx = line_text[:col]
                right_ctx = line_text[col:]

                # 1. Empty-pair removal
                l_stars = len(left_ctx) - len(left_ctx.rstrip('*'))
                r_stars = len(right_ctx) - len(right_ctx.lstrip('*'))
                del_start = del_end = None
                if prefix == "**" and l_stars in (2, 3) and r_stars in (2, 3):
                    del_start = f"{line_no}.{col - 2}"
                    del_end = f"{line_no}.{col + 2}"
                elif prefix == "*" and l_stars in (1, 3) and r_stars in (1, 3):
                    del_start = f"{line_no}.{col - 1}"
                    del_end = f"{line_no}.{col + 1}"
                elif prefix in ("==", "`", "~~") and left_ctx.endswith(prefix) and right_ctx.startswith(suffix):
                    del_start = f"{line_no}.{col - p_len}"
                    del_end = f"{line_no}.{col + s_len}"

                if del_start is not None:
                    _atomic_text_replace(editor, del_start, del_end, "")
                    editor.mark_set(tk.INSERT, del_start)
                    editor.see(del_start)
                    tab.is_modified = True
                    self._update_tab_title(tab)
                    tab._apply_syntax_highlighting()
                    self._refresh_active_visual_view()
                    return "break"

                # 2. Close-and-step-out toggle-off
                if prefix in ("*", "**"):
                    clean_left = re.sub(r'`[^`\n]*`', '', left_ctx)
                    bold_open = False
                    italic_open = False
                    idx = 0
                    n_cl = len(clean_left)
                    while idx < n_cl:
                        if clean_left[idx] == '*':
                            run_end = idx
                            while run_end < n_cl and clean_left[run_end] == '*':
                                run_end += 1
                            run_len = run_end - idx
                            if run_len >= 3:
                                bold_open = not bold_open
                                italic_open = not italic_open
                            elif run_len == 2:
                                bold_open = not bold_open
                            elif run_len == 1:
                                italic_open = not italic_open
                            idx = run_end
                        else:
                            idx += 1
                    if (prefix == "**" and bold_open and r_stars >= 2) or (prefix == "*" and italic_open and r_stars in (1, 3)):
                        step_col = col + (2 if prefix == "**" else 1)
                        new_pos = f"{line_no}.{step_col}"
                        editor.mark_set(tk.INSERT, new_pos)
                        editor.see(new_pos)
                        tab._update_active_line_elision()
                        return "break"
                else:
                    scan_left = left_ctx if prefix == "`" else re.sub(r'`[^`\n]*`', '', left_ctx)
                    occ_count = scan_left.count(prefix)
                    if right_ctx.startswith(suffix) and (occ_count % 2 == 1):
                        new_pos = f"{line_no}.{col + s_len}"
                        editor.mark_set(tk.INSERT, new_pos)
                        editor.see(new_pos)
                        tab._update_active_line_elision()
                        return "break"

            editor.insert(insert_pos, f"{prefix}{suffix}")
            new_pos = f"{insert_pos}+{p_len}c"
            editor.mark_set(tk.INSERT, new_pos)
            editor.see(new_pos)
            tab.is_modified = True
            self._update_tab_title(tab)
            tab._apply_syntax_highlighting()
            self._refresh_active_visual_view()
            return "break"

    def _capture_doc_selection(self) -> Optional[Tuple[str, str]]:
        """Capture current non-empty selection range in the active document tab."""
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return None
        editor = getattr(tab, 'source_editor', None)
        if not editor:
            return None
        try:
            first = editor.index(tk.SEL_FIRST)
            last = editor.index(tk.SEL_LAST)
            if editor.compare(first, "<", last):
                return (first, last)
        except tk.TclError:
            pass
        return None

    def _open_ribbon_font_color_popup(self):
        """Open the Font Color palette anchored to the ribbon Deck 2 color group."""
        anchor = getattr(self, '_doc_font_color_group', None) or self
        if getattr(self, '_doc_font_color_popup', None) and self._doc_font_color_popup.winfo_exists():
            self._doc_font_color_popup.close(invoke_on_close=False)
            self._doc_font_color_popup = None
            return

        sel_range = self._capture_doc_selection() or getattr(self, '_pending_doc_sel', None)

        def _on_pick(hex_c):
            self._doc_font_color_popup = None
            self.set_document_font_color(hex_c, sel_range=sel_range)
            self._focus_active_editor()

        def _on_close():
            self._doc_font_color_popup = None
            self._focus_active_editor()

        self._doc_font_color_popup = _DocColorPalettePopup(
            self,
            anchor_widget=anchor,
            on_select=_on_pick,
            on_close=_on_close,
            initial_color=self._last_doc_font_color,
        )

    def _choose_document_font_color(self, sel_range: Optional[Tuple[str, str]] = None):
        """Open OS color chooser and apply chosen color to selected document text."""
        snap = sel_range or self._capture_doc_selection() or getattr(self, '_pending_doc_sel', None)
        res = colorchooser.askcolor(color=self._last_doc_font_color, title="Choose Font Color", parent=self)
        if res and res[1]:
            self.set_document_font_color(res[1], sel_range=snap)

    @staticmethod
    def _apply_style_to_single_line(
        line_text: str, s_col: int, e_col: int, props_update: Dict[str, Any]
    ) -> Tuple[str, int, int]:
        """Apply or update <span style="..."> on [s_col, e_col] of *line_text*, keeping block prefixes outside."""
        m_al = _ALIGN_SINGLE_RE.match(line_text)
        c_min = m_al.start(3) if m_al else 0
        c_max = m_al.end(3) if m_al else len(line_text)
        inner_slice = line_text[c_min:c_max]
        m_pfx = re.match(r'^(\s*(?:#{1,6}\s+|>\s?|[-*+]\s+|\d+\.\s+))', inner_slice)
        pfx_end = c_min + (len(m_pfx.group(1)) if m_pfx else 0)

        s_c = max(pfx_end, min(c_max, s_col))
        e_c = max(s_c, min(c_max, e_col))
        if s_c >= e_c:
            return line_text, s_c, e_c

        strip_u = props_update.get('underline') is False
        u_tag_re = re.compile(r'</?u>', re.IGNORECASE)

        def _clean_inner(txt: str) -> str:
            out = _COLOR_CLOSE_RE.sub('', _STYLE_ANY_OPEN_RE.sub('', txt))
            if strip_u:
                out = u_tag_re.sub('', out)
            return out

        # Case 1: Wholly inside an existing <span style="...">...</span>
        for m in _STYLE_SPAN_RE.finditer(line_text):
            span_s, span_e = m.start(), m.end()
            inner_s, inner_e = m.start('body'), m.end('body')
            old_props = _parse_inline_span_style(m.group('style'))
            if span_s <= s_c and e_c <= span_e and max(s_c, inner_s) < min(e_c, inner_e) and old_props:
                eff_s = max(s_c, inner_s)
                eff_e = min(e_c, inner_e)
                before_txt = line_text[inner_s:eff_s]
                mid_txt = _clean_inner(line_text[eff_s:eff_e])
                after_txt = line_text[eff_e:inner_e]
                old_css = _format_inline_span_style(old_props)
                merged = dict(old_props)
                for k, v in props_update.items():
                    if v is None or v is False:
                        merged.pop(k, None)
                    else:
                        merged[k] = v
                new_css = _format_inline_span_style(merged)
                parts = []
                if before_txt:
                    parts.append(f'<span style="{old_css}">{before_txt}</span>' if old_css else before_txt)
                mid_offset = sum(len(p) for p in parts)
                if new_css and mid_txt:
                    open_tag = f'<span style="{new_css}">'
                    parts.append(f'{open_tag}{mid_txt}</span>')
                    sel_s = span_s + mid_offset + len(open_tag)
                    sel_e = sel_s + len(mid_txt)
                else:
                    parts.append(mid_txt)
                    sel_s = span_s + mid_offset
                    sel_e = sel_s + len(mid_txt)
                if after_txt:
                    parts.append(f'<span style="{old_css}">{after_txt}</span>' if old_css else after_txt)
                new_line = line_text[:span_s] + "".join(parts) + line_text[span_e:]
                return new_line, sel_s, sel_e

        # Case 2: General / partial-overlap selection
        prefix = line_text[:s_c]
        sel_raw = line_text[s_c:e_c]
        suffix = line_text[e_c:]

        # Fix left partial overlap if s_c falls inside an existing span
        for m in _STYLE_SPAN_RE.finditer(line_text):
            span_s, span_e = m.start(), m.end()
            inner_s, inner_e = m.start('body'), m.end('body')
            if span_s < s_c < inner_e and e_c > inner_e:
                if s_c <= inner_s:
                    prefix = line_text[:span_s]
                else:
                    prefix = prefix + '</span>'
                break

        # Fix right partial overlap if e_c falls inside an existing span
        for m in _STYLE_SPAN_RE.finditer(line_text):
            span_s, span_e = m.start(), m.end()
            inner_s, inner_e = m.start('body'), m.end('body')
            old_props = _parse_inline_span_style(m.group('style'))
            old_css = _format_inline_span_style(old_props)
            if span_s < e_c < span_e and s_c < span_s:
                if e_c >= inner_e:
                    suffix = line_text[span_e:]
                elif old_css:
                    suffix = f'<span style="{old_css}">' + suffix
                break

        sel_clean = _clean_inner(sel_raw)
        new_props = {k: v for k, v in props_update.items() if v is not None and v is not False}
        new_css = _format_inline_span_style(new_props)
        if new_css and sel_clean:
            open_tag = f'<span style="{new_css}">'
            wrapped = f'{open_tag}{sel_clean}</span>'
            sel_s = len(prefix) + len(open_tag)
            sel_e = sel_s + len(sel_clean)
        else:
            wrapped = sel_clean
            sel_s = len(prefix)
            sel_e = sel_s + len(sel_clean)

        return prefix + wrapped + suffix, sel_s, sel_e

    @staticmethod
    def _apply_color_to_single_line(line_text: str, s_col: int, e_col: int, norm: Optional[str]) -> Tuple[str, int, int]:
        """Apply or strip <span style="color:..."> on [s_col, e_col] of *line_text*, keeping block prefixes outside."""
        return MarkdownNotepad._apply_style_to_single_line(line_text, s_col, e_col, {'color': norm})

    def _resolve_doc_selection(
        self, sel_range: Optional[Tuple[str, str]] = None
    ) -> Optional[Tuple[str, str]]:
        """Resolve live selection in active document editor, falling back to *sel_range*."""
        tab = getattr(self, 'current_tab', None)
        if not tab or getattr(tab, 'tab_type', 'document') != 'document':
            return None
        editor = tab.source_editor
        try:
            first = editor.index(tk.SEL_FIRST)
            last = editor.index(tk.SEL_LAST)
            if editor.compare(first, "<", last):
                return (first, last)
        except tk.TclError:
            pass
        if sel_range and len(sel_range) == 2:
            try:
                f_idx = editor.index(sel_range[0])
                l_idx = editor.index(sel_range[1])
                if editor.compare(f_idx, "<", l_idx):
                    return (f_idx, l_idx)
            except tk.TclError:
                pass
        return None

    def set_document_text_style(
        self,
        props_update: Dict[str, Any],
        sel_range: Optional[Tuple[str, str]] = None,
        status_msg: Optional[str] = None,
    ):
        """Apply inline <span style="..."> updates to the selected text in the active document tab."""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return "break"

        resolved = self._resolve_doc_selection(sel_range)
        if not resolved:
            self._set_status("Select text to format")
            return "break"

        first, last = resolved
        tab = self.current_tab
        editor = tab.source_editor
        s_line, s_col = map(int, first.split('.'))
        e_line, e_col = map(int, last.split('.'))
        if s_line == e_line and s_col == e_col:
            return "break"

        if s_line == e_line:
            line_text = editor.get(f"{s_line}.0", f"{s_line}.end")
            new_line, sel_s, sel_e = self._apply_style_to_single_line(line_text, s_col, e_col, props_update)
            _atomic_text_replace(editor, f"{s_line}.0", f"{s_line}.end", new_line)
            new_first = f"{s_line}.{sel_s}"
            new_last = f"{s_line}.{sel_e}"
        else:
            last_full = (e_col == 0)
            eff_e_line = e_line - 1 if (last_full and e_line > s_line) else e_line
            new_lines = []
            first_sel_s = 0
            last_sel_e = 0
            for ln in range(s_line, eff_e_line + 1):
                raw = editor.get(f"{ln}.0", f"{ln}.end")
                if not raw.strip() or _ALIGN_OPEN_RE.match(raw) or _ALIGN_CLOSE_RE.match(raw):
                    new_lines.append(raw)
                    if ln == s_line:
                        first_sel_s = len(raw)
                    if ln == eff_e_line:
                        last_sel_e = len(raw)
                    continue
                ls = s_col if ln == s_line else 0
                le = len(raw) if (ln < eff_e_line or last_full) else e_col
                nl, ns, ne = self._apply_style_to_single_line(raw, ls, le, props_update)
                new_lines.append(nl)
                if ln == s_line:
                    first_sel_s = ns
                if ln == eff_e_line:
                    last_sel_e = ne
            replacement = "\n".join(new_lines)
            _atomic_text_replace(editor, f"{s_line}.0", f"{eff_e_line}.end", replacement)
            new_first = f"{s_line}.{first_sel_s}"
            new_last = f"{eff_e_line}.{last_sel_e}"

        editor.tag_remove(tk.SEL, "1.0", tk.END)
        editor.tag_add(tk.SEL, new_first, new_last)
        editor.mark_set(tk.INSERT, new_last)
        editor.see(new_last)
        self._pending_doc_sel = None
        tab.is_modified = True
        self._update_tab_title(tab)
        tab._apply_syntax_highlighting()
        self._refresh_active_visual_view()
        if status_msg:
            self._set_status(status_msg)
        return "break"

    def set_document_font_color(self, color: Optional[str], sel_range: Optional[Tuple[str, str]] = None):
        """Apply or reset font color on selected text in the active document or spreadsheet tab."""
        if not self.current_tab:
            return "break"
        if getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            self.current_tab.set_cell_fg_color(color)
            return "break"

        norm = _normalize_hex_color(color) if color is not None else None
        if color is not None and norm is None:
            return "break"

        if norm is not None:
            self._last_doc_font_color = norm
            if hasattr(self, '_doc_font_swatch') and self._doc_font_swatch.winfo_exists():
                self._doc_font_swatch.config(bg=norm)

        msg = f"Font color set to {norm}" if norm else "Font color reset to default"
        return self.set_document_text_style({'color': norm}, sel_range=sel_range, status_msg=msg)

    def _get_selection_span_props(self, sel_range: Optional[Tuple[str, str]] = None) -> Dict[str, Any]:
        """Inspect the active line's <span style="..."> covering the selection start/center."""
        resolved = self._resolve_doc_selection(sel_range)
        if not resolved:
            return {}
        editor = self.current_tab.source_editor
        first, last = resolved
        s_line, s_col = map(int, first.split('.'))
        e_line, e_col = map(int, last.split('.'))
        line_text = editor.get(f"{s_line}.0", f"{s_line}.end")
        probe = (s_col + e_col) // 2 if s_line == e_line else s_col
        for m in _STYLE_SPAN_RE.finditer(line_text):
            if m.start() <= probe <= m.end():
                return _parse_inline_span_style(m.group('style'))
        return {}

    def set_document_font_family(self, family: Optional[str], sel_range: Optional[Tuple[str, str]] = None):
        """Apply or clear font family on selected text in the active document tab."""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return "break"
        if family is None or str(family).strip() in ("", "Default"):
            return self.set_document_text_style(
                {'font_family': None}, sel_range=sel_range, status_msg="Font family reset to default"
            )
        fam = str(family).strip().strip('\'"').strip()
        if not _SAFE_FONT_FAMILY_RE.match(fam):
            return "break"
        return self.set_document_text_style(
            {'font_family': fam}, sel_range=sel_range, status_msg=f"Font family set to {fam}"
        )

    def set_document_font_size(self, size: Optional[Any], sel_range: Optional[Tuple[str, str]] = None):
        """Apply or clear font size (6..72 pt) on selected text in the active document tab."""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return "break"
        if size is None or str(size).strip() in ("", "Auto", "Default"):
            return self.set_document_text_style(
                {'font_size': None}, sel_range=sel_range, status_msg="Font size reset to auto"
            )
        raw_s = str(size).strip().lower()
        if raw_s.endswith('pt'):
            raw_s = raw_s[:-2].strip()
        try:
            sz = max(6, min(72, int(raw_s)))
        except (ValueError, TypeError):
            return "break"
        return self.set_document_text_style(
            {'font_size': sz}, sel_range=sel_range, status_msg=f"Font size set to {sz}pt"
        )

    def step_document_font_size(self, delta: int, sel_range: Optional[Tuple[str, str]] = None):
        """Step selection font size by *delta* points (clamped 6..72)."""
        props = self._get_selection_span_props(sel_range=sel_range)
        base = props.get('font_size')
        if base is None:
            base = self.theme.get('visual_font_size', 11)
        try:
            base_int = int(base)
        except (ValueError, TypeError):
            base_int = 11
        return self.set_document_font_size(max(6, min(72, base_int + int(delta))), sel_range=sel_range)

    def toggle_document_underline(self, sel_range: Optional[Tuple[str, str]] = None):
        """Toggle underline on selected text in the active document tab."""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return "break"
        resolved = self._resolve_doc_selection(sel_range)
        if not resolved:
            self._set_status("Select text to format")
            return "break"
        props = self._get_selection_span_props(sel_range=resolved)
        if props.get('underline'):
            return self.set_document_text_style(
                {'underline': False}, sel_range=resolved, status_msg="Underline removed"
            )
        tab = self.current_tab
        editor = tab.source_editor
        first, last = resolved
        selected = editor.get(first, last)
        if len(selected) >= 7 and selected[:3].lower() == '<u>' and selected[-4:].lower() == '</u>':
            inner = selected[3:-4]
            _atomic_text_replace(editor, first, last, inner)
            new_last = f"{first}+{len(inner)}c"
            editor.tag_remove(tk.SEL, "1.0", tk.END)
            editor.tag_add(tk.SEL, first, new_last)
            editor.mark_set(tk.INSERT, new_last)
            tab.is_modified = True
            self._update_tab_title(tab)
            tab._apply_syntax_highlighting()
            self._refresh_active_visual_view()
            self._set_status("Underline removed")
            return "break"
        if editor.get(f"{first}-3c", first).lower() == '<u>' and editor.get(last, f"{last}+4c").lower() == '</u>':
            new_first = editor.index(f"{first}-3c")
            _atomic_text_replace(editor, new_first, f"{last}+4c", selected)
            new_last = f"{new_first}+{len(selected)}c"
            editor.tag_remove(tk.SEL, "1.0", tk.END)
            editor.tag_add(tk.SEL, new_first, new_last)
            editor.mark_set(tk.INSERT, new_last)
            tab.is_modified = True
            self._update_tab_title(tab)
            tab._apply_syntax_highlighting()
            self._refresh_active_visual_view()
            self._set_status("Underline removed")
            return "break"
        return self.set_document_text_style(
            {'underline': True}, sel_range=resolved, status_msg="Underline applied"
        )

    def toggle_document_strikethrough(self, sel_range: Optional[Tuple[str, str]] = None):
        """Toggle strikethrough (~~text~~) on selected text or at cursor in the active document tab."""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return "break"
        editor = self.current_tab.source_editor
        if not editor.tag_ranges(tk.SEL) and sel_range and len(sel_range) == 2:
            try:
                f_idx = editor.index(sel_range[0])
                l_idx = editor.index(sel_range[1])
                if editor.compare(f_idx, "<", l_idx):
                    editor.tag_add(tk.SEL, f_idx, l_idx)
            except tk.TclError:
                pass
        return self._insert_format("~~", "~~")

    def clear_document_selection_formatting(self, sel_range: Optional[Tuple[str, str]] = None):
        """Strip inline font color, family, size, underline, and strikethrough span styles from selection."""
        return self.set_document_text_style(
            {'color': None, 'font_family': None, 'font_size': None, 'underline': False, 'strike': False},
            sel_range=sel_range,
            status_msg="Font formatting cleared",
        )

    def set_document_line_spacing(self, spacing: Any):
        """Apply global document line spacing (1.0, 1.5, or 2.0) to all DocumentTabs and save theme."""
        sp = _normalize_line_spacing(spacing)
        self.theme['line_spacing'] = sp
        if hasattr(self, 'line_spacing_var'):
            self.line_spacing_var.set(f"{sp:.1f}")
        if hasattr(self, 'line_spacing_mb'):
            self.line_spacing_mb.config(text=f"\u2195 {sp:.1f} \u25be")
        for tab in self.tabs:
            if getattr(tab, 'tab_type', 'document') == 'document':
                tab.apply_theme(self.theme)
        self._save_theme()
        self._set_status(f"Document line spacing set to {sp:.1f}")

    def set_document_alignment(self, align: str):
        """Apply text alignment ('left', 'center', 'right', or 'none') to selected text or active paragraph."""
        align_norm = (align or 'none').strip().lower()
        if align_norm not in ('left', 'center', 'right', 'none'):
            return "break"
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') != 'document':
            return "break"

        tab = self.current_tab
        editor = tab.source_editor
        had_selection = False
        sel_s_line = sel_s_col = sel_e_line = sel_e_col = 0
        try:
            s_idx = editor.index(tk.SEL_FIRST)
            e_idx = editor.index(tk.SEL_LAST)
            had_selection = True
            sel_s_line, sel_s_col = map(int, s_idx.split('.'))
            sel_e_line, sel_e_col = map(int, e_idx.split('.'))
            start_line = sel_s_line
            end_line = sel_e_line - 1 if (sel_e_col == 0 and sel_e_line > start_line) else sel_e_line
        except tk.TclError:
            cur_idx = editor.index(tk.INSERT)
            sel_s_line, sel_s_col = map(int, cur_idx.split('.'))
            start_line = end_line = sel_s_line

        total_lines = int(editor.index('end-1c').split('.')[0])
        if start_line > 1 and end_line < total_lines:
            prev_line = editor.get(f'{start_line - 1}.0', f'{start_line - 1}.end')
            next_line = editor.get(f'{end_line + 1}.0', f'{end_line + 1}.end')
            if _ALIGN_OPEN_RE.match(prev_line) and _ALIGN_CLOSE_RE.match(next_line):
                start_line -= 1
                end_line += 1

        raw_lines = [editor.get(f'{ln}.0', f'{ln}.end') for ln in range(start_line, end_line + 1)]
        clean_lines = []
        old_prefix_len_single = 0
        for raw in raw_lines:
            if _ALIGN_OPEN_RE.match(raw) or _ALIGN_CLOSE_RE.match(raw):
                continue
            m_s = _ALIGN_SINGLE_RE.match(raw)
            if m_s:
                if len(raw_lines) == 1:
                    old_prefix_len_single = len(m_s.group(1))
                clean_lines.append(m_s.group(3))
            else:
                clean_lines.append(raw)
        if not clean_lines:
            clean_lines = [""]

        if align_norm == 'none':
            replacement = "\n".join(clean_lines)
        elif len(clean_lines) == 1:
            replacement = f'<div align="{align_norm}">{clean_lines[0]}</div>'
        else:
            replacement = f'<div align="{align_norm}">\n' + "\n".join(clean_lines) + "\n</div>"

        _atomic_text_replace(editor, f'{start_line}.0', f'{end_line}.end', replacement)

        # Restore cursor / selection cleanly inside the resulting aligned or unwrapped content
        new_open_len = len(f'<div align="{align_norm}">') if (align_norm != 'none' and len(clean_lines) == 1) else 0
        if len(clean_lines) == 1:
            content_len = len(clean_lines[0])
            if had_selection and sel_s_line == sel_e_line:
                c0 = max(0, min(content_len, sel_s_col - old_prefix_len_single))
                c1 = max(c0, min(content_len, sel_e_col - old_prefix_len_single))
                new_first = f'{start_line}.{new_open_len + c0}'
                new_last = f'{start_line}.{new_open_len + c1}'
                editor.tag_add(tk.SEL, new_first, new_last)
                editor.mark_set(tk.INSERT, new_last)
            else:
                col_offset = max(0, min(content_len, sel_s_col - old_prefix_len_single))
                new_cur = f'{start_line}.{new_open_len + col_offset}'
                if had_selection:
                    editor.tag_add(tk.SEL, f'{start_line}.{new_open_len}', f'{start_line}.{new_open_len + content_len}')
                editor.mark_set(tk.INSERT, new_cur)
        else:
            first_c_line = start_line + (1 if align_norm != 'none' else 0)
            last_c_line = first_c_line + len(clean_lines) - 1
            if had_selection:
                editor.tag_add(tk.SEL, f'{first_c_line}.0', f'{last_c_line}.end')
            editor.mark_set(tk.INSERT, f'{first_c_line}.0')

        tab.is_modified = True
        self._update_tab_title(tab)
        tab._apply_syntax_highlighting()
        self._refresh_active_visual_view()
        label = "Default (None)" if align_norm == 'none' else align_norm.capitalize()
        self._set_status(f"Text alignment set to {label}")
        return "break"
    
    def _insert_line_prefix(self, prefix):
        """Insert prefix at the beginning of the current line (with toggle/replace support)"""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return "break"

        editor = self.current_tab.source_editor
        pos = editor.index(tk.INSERT)
        line = pos.split('.')[0]
        line_text = editor.get(f"{line}.0", f"{line}.end")
        m_al = _ALIGN_SINGLE_RE.match(line_text)
        col_off = m_al.start(3) if m_al else 0
        scan_text = m_al.group(3) if m_al else line_text

        heading_match = re.match(r'^(#{1,6}\s+)(.*)$', scan_text)
        if prefix.startswith('#'):
            if heading_match:
                old_prefix, _rest = heading_match.groups()
                if old_prefix == prefix:
                    _atomic_text_replace(editor, f"{line}.{col_off}", f"{line}.{col_off + len(old_prefix)}", "")
                else:
                    _atomic_text_replace(editor, f"{line}.{col_off}", f"{line}.{col_off + len(old_prefix)}", prefix)
            else:
                editor.insert(f"{line}.{col_off}", prefix)
        elif prefix in ("> ", "- ", "1. "):
            if scan_text.startswith(prefix):
                _atomic_text_replace(editor, f"{line}.{col_off}", f"{line}.{col_off + len(prefix)}", "")
            else:
                editor.insert(f"{line}.{col_off}", prefix)
        else:
            editor.insert(f"{line}.{col_off}", prefix)

        self.current_tab.is_modified = True
        self._update_tab_title(self.current_tab)
        self.current_tab._apply_syntax_highlighting()
        self._refresh_active_visual_view()
        return "break"
    
    def _insert_text(self, text):
        """Insert text at cursor position"""
        if not self.current_tab or getattr(self.current_tab, 'tab_type', 'document') == 'spreadsheet':
            return "break"
        self.current_tab.source_editor.insert(tk.INSERT, text)
        self.current_tab.is_modified = True
        self._update_tab_title(self.current_tab)
        self._schedule_syntax_highlight()
        self._refresh_active_visual_view()
        return "break"

    def insert_table(self):
        """Open dialog to insert a formatted Markdown table with configurable rows, columns, and header."""
        if not self.current_tab or not hasattr(self.current_tab, 'source_editor'):
            return "break"
        InsertTableDialog(self, self.current_tab.source_editor, self._on_table_inserted)
        return "break"

    def _on_table_inserted(self):
        if self.current_tab:
            self.current_tab.is_modified = True
            self._update_tab_title(self.current_tab)
            self._schedule_syntax_highlight()
            self._schedule_outline_update()
            self._refresh_active_visual_view()
            self._set_status("Markdown table inserted (use Tab / Shift+Tab to navigate & align cells)")

    def insert_footnote(self):
        """Insert a numbered footnote citation [^n] at cursor and append [^n]: definition at bottom."""
        if not self.current_tab or not hasattr(self.current_tab, 'source_editor'):
            return "break"
        editor = self.current_tab.source_editor
        content = editor.get("1.0", tk.END)
        existing = [int(m) for m in re.findall(r'\[\^(\d+)\]', content)]
        next_num = (max(existing) + 1) if existing else 1
        ref_token = f"[^{next_num}]"

        # If selection exists, place citation immediately after selection
        try:
            insert_pos = editor.index(tk.SEL_LAST)
        except tk.TclError:
            insert_pos = editor.index(tk.INSERT)

        editor.insert(insert_pos, ref_token)
        # Append footnote definition at the end of the document
        end_text = editor.get("1.0", "end-1c")
        prefix = "\n\n" if not end_text.endswith("\n\n") else ""
        if end_text.endswith("\n") and not end_text.endswith("\n\n"):
            prefix = "\n"
        def_token = f"{prefix}[^{next_num}]: "
        editor.insert("end-1c", def_token)
        editor.mark_set(tk.INSERT, "end-1c")
        editor.see(tk.INSERT)
        self.current_tab.is_modified = True
        self._update_tab_title(self.current_tab)
        self._schedule_syntax_highlight()
        self._schedule_outline_update()
        self._refresh_active_visual_view()
        self._set_status(f"Inserted footnote {ref_token} — enter footnote text below")
        return "break"

    def open_math_symbol_picker(self):
        """Open the non-modal Math & Unicode Symbol palette."""
        if not self.current_tab:
            return "break"
        if hasattr(self, '_math_picker_win') and self._math_picker_win and self._math_picker_win.winfo_exists():
            self._math_picker_win.lift()
            self._math_picker_win.focus_set()
            return "break"
        self._math_picker_win = MathSymbolDialog(self)
        return "break"
    
    # === Image Management ===
    
    def _get_assets_folder(self):
        """Get or create the assets folder for the current document"""
        if not self.current_tab or not self.current_tab.file_path:
            return None
        
        doc_dir = os.path.dirname(self.current_tab.file_path)
        doc_name = os.path.splitext(os.path.basename(self.current_tab.file_path))[0]
        assets_folder = os.path.join(doc_dir, f"{doc_name}_assets")
        
        if not os.path.exists(assets_folder):
            os.makedirs(assets_folder)
        
        return assets_folder
    
    def insert_image(self):
        """Insert an image into the document with proper asset management"""
        if not self.current_tab or not hasattr(self.current_tab, 'source_editor'):
            return
        
        # Open image insert dialog
        InsertImageDialog(self, self.current_tab.source_editor, self.current_tab.file_path, self._get_assets_folder)
    
    def manage_images(self):
        """Open image manager dialog"""
        if not self.current_tab or not self.current_tab.file_path or not hasattr(self.current_tab, 'source_editor'):
            messagebox.showinfo(
                "Save Required",
                "Please save your document first to manage images.\n\n"
                "Images are stored in a folder alongside your document."
            )
            return
        
        ImageManagerDialog(self, self.current_tab.file_path, self.current_tab.source_editor)
    
    def _find_document_images(self):
        """Find all image references in the current document"""
        if not self.current_tab or not hasattr(self.current_tab, 'source_editor'):
            return []
            
        content = self.current_tab.source_editor.get(1.0, tk.END)
        
        # Find markdown image syntax: ![alt](path)
        pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
        matches = re.findall(pattern, content)
        
        images = []
        doc_dir = os.path.dirname(self.current_tab.file_path) if self.current_tab.file_path else os.getcwd()
        
        for alt, path in matches:
            # Skip base64 images
            if path.startswith('data:'):
                images.append({
                    'alt': alt,
                    'path': path[:50] + '...',
                    'type': 'embedded',
                    'exists': True
                })
            else:
                # Check if file exists
                if os.path.isabs(path):
                    full_path = path
                else:
                    full_path = os.path.join(doc_dir, path)
                
                images.append({
                    'alt': alt,
                    'path': path,
                    'full_path': full_path,
                    'type': 'file',
                    'exists': os.path.exists(full_path)
                })
        
        return images

    # === Search Methods ===
    
    def find_replace(self):
        """Show the non-blocking docked Find & Replace bar"""
        if self.current_tab and getattr(self, 'find_bar', None):
            self.find_bar.show(replace_mode=True)
        return "break"
    
    def goto_line(self):
        """Open go to line dialog"""
        if self.current_tab and hasattr(self.current_tab, 'source_editor'):
            GoToLineDialog(self, self.current_tab.source_editor)
    
    def _find_next_f3(self):
        """Find next using F3 (uses docked find bar)"""
        if getattr(self, 'find_bar', None):
            if not self.find_bar.is_visible:
                self.find_bar.show(replace_mode=False)
            else:
                self.find_bar.find_next()
            return "break"
        self.find_text()
    
    # === Local TTS Dictation Methods ===

    def _init_tts_listeners(self):
        """Subscribe UI controls and status bar to background Reverb-TTS state/status events."""
        if not TTS_AVAILABLE or not get_tts_manager:
            return
        mgr = get_tts_manager()
        self._tts_state_cb = self._on_tts_state_change
        self._tts_status_cb = self._on_tts_status_change
        mgr.add_state_listener(self._tts_state_cb)
        mgr.add_status_listener(self._tts_status_cb)

    def _on_tts_state_change(self, speaking: bool):
        def _upd():
            if hasattr(self, "dictation_btn") and self.dictation_btn.winfo_exists():
                self.dictation_btn.configure(text="\u23f9 Stop" if speaking else "\U0001f50a Read")
        try:
            if self.winfo_exists():
                self.after(0, _upd)
        except Exception:
            pass

    def _on_tts_status_change(self, message: str):
        try:
            if self.winfo_exists():
                self.after(0, lambda m=message: self.winfo_exists() and self._set_status(m))
        except Exception:
            pass

    def _get_dictation_target_text(self) -> Tuple[str, bool]:
        """Extract selected text or active tab text and whether Markdown cleaning applies."""
        if not self.current_tab:
            return "", True
        if getattr(self.current_tab, "tab_type", "document") == "spreadsheet":
            grid = getattr(self.current_tab, "grid_widget", None)
            if grid is None:
                return "", False
            (r1, c1), (r2, c2) = grid.get_selected_range()
            vals = []
            for r in range(r1, r2 + 1):
                row_items = []
                for c in range(c1, c2 + 1):
                    v = self.current_tab.engine.get_value(r, c)
                    if v is not None and str(v).strip():
                        row_items.append(str(v).strip())
                if row_items:
                    vals.append(", ".join(row_items))
            return ". ".join(vals), False

        ed = getattr(self.current_tab, "source_editor", None)
        if ed is not None:
            try:
                if ed.tag_ranges(tk.SEL):
                    sel = ed.get(tk.SEL_FIRST, tk.SEL_LAST).strip()
                    if sel:
                        return sel, True
            except tk.TclError:
                pass
        return (self.current_tab.get_content() or ""), True

    def open_dictation_properties(self):
        """Open Dictation Properties configuration dialog."""
        if not TTS_AVAILABLE or not DictationPropertiesDialog:
            messagebox.showwarning(
                "Dictation Unavailable",
                "Local TTS module could not be loaded.\nEnsure 'reverb-tts', 'sounddevice', and 'soundfile' are installed.",
                parent=self,
            )
            return
        DictationPropertiesDialog(self, manager=get_tts_manager(), theme=self.theme)

    def start_dictation_read(self):
        """Start dictating current selection or document (restarting any active playback)."""
        if not TTS_AVAILABLE or not get_tts_manager:
            messagebox.showwarning(
                "Dictation Unavailable",
                "Local TTS module is unavailable.",
                parent=self,
            )
            return
        if not REVERB_TTS_AVAILABLE:
            messagebox.showwarning(
                "Reverb-TTS Missing",
                "The 'reverb-tts' package is not installed.\nInstall it via: pip install reverb-tts",
                parent=self,
            )
            return
        text, clean_md = self._get_dictation_target_text()
        if not text.strip():
            self._set_status("Nothing selected or written to dictate")
            return
        get_tts_manager().speak(text, clean_markdown=clean_md, tag="editor")

    def toggle_dictation_read(self):
        """Start dictating selection/document, or stop ongoing dictation."""
        if not TTS_AVAILABLE or not get_tts_manager:
            messagebox.showwarning(
                "Dictation Unavailable",
                "Local TTS module is unavailable.",
                parent=self,
            )
            return
        mgr = get_tts_manager()
        if mgr.is_speaking:
            mgr.stop()
            return
        self.start_dictation_read()

    def read_last_ai_reply(self):
        """Speak the latest assistant message from the AI chat sidebar."""
        if not TTS_AVAILABLE or not get_tts_manager:
            return
        if not REVERB_TTS_AVAILABLE:
            messagebox.showwarning(
                "Reverb-TTS Missing",
                "The 'reverb-tts' package is not installed.\nInstall it via: pip install reverb-tts",
                parent=self,
            )
            return
        sb = getattr(self, "ai_sidebar", None)
        if not sb or not getattr(sb, "_messages", None):
            self._set_status("No AI response available to dictate")
            return
        last_ai = next((m for m in reversed(sb._messages) if m.role == "assistant" and m.content.strip()), None)
        if last_ai is None:
            self._set_status("No AI response available to dictate")
            return
        mgr = get_tts_manager()
        if mgr.is_speaking:
            mgr.stop()
        mgr.speak(last_ai.content, clean_markdown=True, tag="ai_reply")

    def stop_dictation(self):
        """Stop any active TTS playback."""
        if TTS_AVAILABLE and get_tts_manager:
            get_tts_manager().stop()

    # === Application Methods ===
    
    def quit_app(self):
        """Exit the application"""
        # Save session state before checking for unsaved changes
        if getattr(self, 'ai_sidebar', None):
            self.ai_sidebar.commit_edit_mode()
        self._save_session()
        
        # Check all tabs for unsaved changes (only if caching is disabled)
        # If caching is enabled, documents will be restored on next launch
        if not (self.session_manager and self.session_manager.is_caching_enabled()):
            for tab in self.tabs:
                if tab.is_modified:
                    response = messagebox.askyesnocancel(
                        "Unsaved Changes",
                        f"'{tab.get_display_name()}' has unsaved changes.\n\nDo you want to save before exiting?",
                        parent=self
                    )
                    if response is None:  # Cancel
                        return
                    if response:  # Yes - save
                        self.current_tab = tab
                        self.notebook.select(tab)
                        if not self.save_file():
                            return  # Save was cancelled
        
        # Stop auto-save and pending UI timers
        if self._auto_save_job:
            try:
                self.after_cancel(self._auto_save_job)
            except Exception:
                pass
            self._auto_save_job = None
        if getattr(self, '_zoom_save_job', None):
            try:
                self.after_cancel(self._zoom_save_job)
            except Exception:
                pass
            self._zoom_save_job = None
        self._hide_fullscreen_hint()
        op = getattr(self, 'outline_panel', None)
        if op is not None and getattr(op, '_update_job', None):
            try:
                op.after_cancel(op._update_job)
            except Exception:
                pass
            op._update_job = None
        pnp = getattr(self, 'page_nav_panel', None)
        if pnp is not None and getattr(pnp, '_update_job', None):
            try:
                pnp.after_cancel(pnp._update_job)
            except Exception:
                pass
            pnp._update_job = None
        if getattr(self, '_doc_font_color_popup', None):
            try:
                self._doc_font_color_popup.close(invoke_on_close=False)
            except Exception:
                pass
            self._doc_font_color_popup = None
        for tab in list(self.tabs):
            if hasattr(tab, 'cleanup'):
                try:
                    tab.cleanup()
                except Exception:
                    pass

        if TTS_AVAILABLE and get_tts_manager:
            try:
                mgr = get_tts_manager()
                if hasattr(self, "_tts_state_cb"):
                    mgr.remove_state_listener(self._tts_state_cb)
                if hasattr(self, "_tts_status_cb"):
                    mgr.remove_status_listener(self._tts_status_cb)
                mgr.shutdown()
            except Exception:
                pass
        
        self.destroy()
    
    def show_about(self):
        """Show about dialog"""
        messagebox.showinfo(
            "About MarkItDown Notepad",
            "MarkItDown Notepad v1.0\n\n"
            "A lightweight markdown editor using Microsoft's MarkItDown package.\n\n"
            "Features:\n"
            "• Open any file type via MarkItDown conversion\n"
            "• Source and Visual editing modes\n"
            "• Standard notepad operations\n\n"
            "Built with Python and Tkinter"
        )
    
    def show_markitdown_info(self):
        """Show MarkItDown information"""
        if MARKITDOWN_AVAILABLE:
            info = (
                "MarkItDown is available!\n\n"
                "Supported file types:\n"
                "• PDF files\n"
                "• Word documents (.docx)\n"
                "• PowerPoint presentations (.pptx)\n"
                "• Excel spreadsheets (.xlsx, .xls)\n"
                "• HTML files\n"
                "• Images (with EXIF/OCR)\n"
                "• Audio files (with transcription)\n"
                "• CSV, JSON, XML\n"
                "• ZIP files\n"
                "• YouTube URLs\n"
                "• EPub books\n"
                "• Outlook messages (.msg)\n\n"
                "Use 'Open with MarkItDown' to convert any of these files to Markdown."
            )
        else:
            info = (
                "MarkItDown is NOT installed.\n\n"
                "Install with:\n"
                "pip install 'markitdown[all]'\n\n"
                "Or install specific features:\n"
                "pip install 'markitdown[pdf,docx,pptx]'"
            )
        
        messagebox.showinfo("MarkItDown Info", info)
    
    def open_theme_dialog(self):
        """Open theme settings dialog"""
        ThemeDialog(self, self.theme, self._apply_theme)

    def open_blockquote_style_dialog(self):
        """Open blockquote customization dialog"""
        BlockquoteStyleDialog(self, self.theme, self._apply_theme)

    def open_table_style_dialog(self):
        """Open table style customization dialog"""
        TableStyleDialog(self, self.theme, self._apply_theme)
    
    def _apply_theme(self, new_theme):
        """Apply a new theme to the application"""
        self.theme = new_theme
        sp = _normalize_line_spacing(self.theme.get('line_spacing', 1.0))
        self.theme['line_spacing'] = sp
        self.theme['zoom_pct'] = self.zoom_pct
        if hasattr(self, 'line_spacing_var'):
            self.line_spacing_var.set(f"{sp:.1f}")
        if hasattr(self, 'line_spacing_mb'):
            self.line_spacing_mb.config(text=f"\u2195 {sp:.1f} \u25be")
        self.configure(bg=self.theme.get('desk_bg', '#d9dce1'))

        # Apply to all tabs (each tab re-styles its source editor, syntax tags and visual page)
        for tab in self.tabs:
            tab.apply_theme(self.theme)
            tab.set_zoom(self.zoom_pct / 100.0)

        if getattr(self, 'ai_sidebar', None):
            self.ai_sidebar.apply_theme(self.theme)
        if getattr(self, 'outline_panel', None):
            try:
                self.outline_panel.apply_theme(self.theme)
            except Exception:
                pass
        if getattr(self, 'page_nav_panel', None):
            try:
                self.page_nav_panel.apply_theme(self.theme)
            except Exception:
                pass
        if getattr(self, 'comments_panel', None):
            try:
                self.comments_panel.apply_theme(self.theme)
            except Exception:
                pass
        if self.current_tab and getattr(self.current_tab, 'tab_type', 'document') == 'document':
            self._sync_active_page_ui(self.current_tab)
        self._setup_styles()
        ribbon_bg = self.theme.get('ribbon_bg', '#f3effa')
        if hasattr(self, '_doc_font_color_group'):
            try:
                self._doc_font_color_group.config(bg=ribbon_bg)
                self._doc_font_apply_btn.master.config(bg=ribbon_bg)
                self._doc_font_apply_btn.config(bg=ribbon_bg)
                self._doc_font_drop_btn.config(bg=ribbon_bg)
            except Exception:
                pass
        self._save_theme()

        self._set_status("Theme applied")


class ThemeDialog(tk.Toplevel):
    """Dialog for customizing theme settings"""
    
    # Preset themes
    PRESETS = {
        'Royal Purple (Word)': {
            'source_bg': '#ffffff', 'source_fg': '#1a1a1a',
            'visual_bg': '#ffffff', 'visual_fg': '#1a1a1a',
            'desk_bg': '#dcd6e8', 'ribbon_bg': '#f3effa',
            'status_bg': '#3b1d6e', 'status_fg': '#f5f3ff',
            'accent_purple': '#5b21b6',
        },
        'Royal Nocturne': {
            'source_bg': '#191124', 'source_fg': '#e9d5ff',
            'visual_bg': '#221533', 'visual_fg': '#f3e8ff',
            'desk_bg': '#120b1a', 'ribbon_bg': '#2a1a40',
            'status_bg': '#3b1d6e', 'status_fg': '#f5f3ff',
            'accent_purple': '#9333ea',
        },
        'Light': {
            'source_bg': '#fefefe', 'source_fg': '#1a1a1a',
            'visual_bg': '#ffffff', 'visual_fg': '#1a1a1a',
            'desk_bg': '#d9dce1', 'ribbon_bg': '#eef1f6',
            'status_bg': '#334155', 'status_fg': '#f8fafc',
            'accent_purple': '#2563eb',
        },
        'Paper (Word)': {
            'source_bg': '#ffffff', 'source_fg': '#000000',
            'visual_bg': '#ffffff', 'visual_fg': '#000000',
            'desk_bg': '#e6e6e6', 'ribbon_bg': '#f5f5f5',
            'status_bg': '#2b579a', 'status_fg': '#ffffff',
            'accent_purple': '#2b579a',
        },
        'Dark': {
            'source_bg': '#1e1e1e', 'source_fg': '#d4d4d4',
            'visual_bg': '#252526', 'visual_fg': '#cccccc',
            'desk_bg': '#141414', 'ribbon_bg': '#2d2d30',
            'status_bg': '#007acc', 'status_fg': '#ffffff',
            'accent_purple': '#3794ff',
        },
        'Sepia': {
            'source_bg': '#f4ecd8', 'source_fg': '#5b4636',
            'visual_bg': '#f9f5eb', 'visual_fg': '#5b4636',
            'desk_bg': '#cdbf9f', 'ribbon_bg': '#efe4cd',
            'status_bg': '#5b4636', 'status_fg': '#f9f5eb',
            'accent_purple': '#8b5e34',
        },
        'Solarized Light': {
            'source_bg': '#fdf6e3', 'source_fg': '#657b83',
            'visual_bg': '#fdf6e3', 'visual_fg': '#657b83',
            'desk_bg': '#eee8d5', 'ribbon_bg': '#e6dfc8',
            'status_bg': '#073642', 'status_fg': '#fdf6e3',
            'accent_purple': '#268bd2',
        },
        'Solarized Dark': {
            'source_bg': '#002b36', 'source_fg': '#839496',
            'visual_bg': '#073642', 'visual_fg': '#93a1a1',
            'desk_bg': '#001f27', 'ribbon_bg': '#003847',
            'status_bg': '#002b36', 'status_fg': '#93a1a1',
            'accent_purple': '#2aa198',
        },
    }
    
    def __init__(self, parent, current_theme, on_apply):
        super().__init__(parent)
        self.parent = parent
        self.theme = current_theme.copy()
        self.on_apply = on_apply
        
        self.title("Theme Settings")
        self.transient(parent)
        
        self._setup_ui()
        _fit_and_center_dialog(self, parent, 860, 720)
        
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda e: self.destroy())
    
    def _setup_ui(self):
        """Setup two-column Theme dialog with MS Word 2003-style live template preview."""
        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill=tk.BOTH, expand=True)

        content_row = ttk.Frame(main_frame)
        content_row.pack(fill=tk.BOTH, expand=True)

        controls_col = ttk.Frame(content_row)
        controls_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        preview_col = ttk.Frame(content_row)
        preview_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        
        # Presets section
        preset_frame = ttk.LabelFrame(controls_col, text="Presets", padding=10)
        preset_frame.pack(fill=tk.X, pady=(0, 10))
        
        preset_btn_frame = ttk.Frame(preset_frame)
        preset_btn_frame.pack(fill=tk.X)
        
        for col in range(3):
            preset_btn_frame.columnconfigure(col, weight=1, uniform="preset_btn")
        for i, (name, _) in enumerate(self.PRESETS.items()):
            btn = ttk.Button(preset_btn_frame, text=name,
                           command=lambda n=name: self._apply_preset(n))
            btn.grid(row=i//3, column=i%3, padx=3, pady=3, sticky="ew")
        
        # Source Editor section
        source_frame = ttk.LabelFrame(controls_col, text="Source Editor", padding=10)
        source_frame.pack(fill=tk.X, pady=5)
        
        # Background color
        bg_frame = ttk.Frame(source_frame)
        bg_frame.pack(fill=tk.X, pady=2)
        ttk.Label(bg_frame, text="Background:", width=12).pack(side=tk.LEFT)
        self.source_bg_var = tk.StringVar(value=self.theme['source_bg'])
        self.source_bg_preview = tk.Label(bg_frame, width=3, bg=self.theme['source_bg'], relief=tk.SUNKEN)
        self.source_bg_preview.pack(side=tk.LEFT, padx=5)
        ttk.Entry(bg_frame, textvariable=self.source_bg_var, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(bg_frame, text="Choose...", command=lambda: self._choose_color('source_bg')).pack(side=tk.LEFT, padx=2)
        
        # Foreground color
        fg_frame = ttk.Frame(source_frame)
        fg_frame.pack(fill=tk.X, pady=2)
        ttk.Label(fg_frame, text="Text Color:", width=12).pack(side=tk.LEFT)
        self.source_fg_var = tk.StringVar(value=self.theme['source_fg'])
        self.source_fg_preview = tk.Label(fg_frame, width=3, bg=self.theme['source_fg'], relief=tk.SUNKEN)
        self.source_fg_preview.pack(side=tk.LEFT, padx=5)
        ttk.Entry(fg_frame, textvariable=self.source_fg_var, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(fg_frame, text="Choose...", command=lambda: self._choose_color('source_fg')).pack(side=tk.LEFT, padx=2)
        
        # Font
        font_frame = ttk.Frame(source_frame)
        font_frame.pack(fill=tk.X, pady=2)
        ttk.Label(font_frame, text="Font:", width=12).pack(side=tk.LEFT)
        self.source_font_var = tk.StringVar(value=self.theme.get('source_font') or MONO_FONT or 'Consolas')
        self.source_font_combo = ttk.Combobox(font_frame, textvariable=self.source_font_var, width=16,
                                  values=['Consolas', 'Courier New', 'Cascadia Code', 'Fira Code', 
                                         'Source Code Pro', 'Monaco', 'Menlo'])
        self.source_font_combo.pack(side=tk.LEFT, padx=2)
        
        # Font size
        ttk.Label(font_frame, text="Size:").pack(side=tk.LEFT, padx=(10, 2))
        self.source_size_var = tk.IntVar(value=self.theme['source_font_size'])
        size_spin = ttk.Spinbox(font_frame, from_=8, to=24, width=5, textvariable=self.source_size_var)
        size_spin.pack(side=tk.LEFT, padx=2)
        
        # Visual Mode section
        visual_frame = ttk.LabelFrame(controls_col, text="Visual Mode", padding=10)
        visual_frame.pack(fill=tk.X, pady=5)
        
        # Background color
        vbg_frame = ttk.Frame(visual_frame)
        vbg_frame.pack(fill=tk.X, pady=2)
        ttk.Label(vbg_frame, text="Background:", width=12).pack(side=tk.LEFT)
        self.visual_bg_var = tk.StringVar(value=self.theme['visual_bg'])
        self.visual_bg_preview = tk.Label(vbg_frame, width=3, bg=self.theme['visual_bg'], relief=tk.SUNKEN)
        self.visual_bg_preview.pack(side=tk.LEFT, padx=5)
        ttk.Entry(vbg_frame, textvariable=self.visual_bg_var, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(vbg_frame, text="Choose...", command=lambda: self._choose_color('visual_bg')).pack(side=tk.LEFT, padx=2)
        
        # Foreground color
        vfg_frame = ttk.Frame(visual_frame)
        vfg_frame.pack(fill=tk.X, pady=2)
        ttk.Label(vfg_frame, text="Text Color:", width=12).pack(side=tk.LEFT)
        self.visual_fg_var = tk.StringVar(value=self.theme['visual_fg'])
        self.visual_fg_preview = tk.Label(vfg_frame, width=3, bg=self.theme['visual_fg'], relief=tk.SUNKEN)
        self.visual_fg_preview.pack(side=tk.LEFT, padx=5)
        ttk.Entry(vfg_frame, textvariable=self.visual_fg_var, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(vfg_frame, text="Choose...", command=lambda: self._choose_color('visual_fg')).pack(side=tk.LEFT, padx=2)
        
        # Visual Font
        vfont_frame = ttk.Frame(visual_frame)
        vfont_frame.pack(fill=tk.X, pady=2)
        ttk.Label(vfont_frame, text="Font:", width=12).pack(side=tk.LEFT)
        self.visual_font_var = tk.StringVar(value=self.theme.get('visual_font') or VISUAL_FONT or 'Segoe UI')
        self.visual_font_combo = ttk.Combobox(vfont_frame, textvariable=self.visual_font_var, width=16,
                                   values=['Segoe UI', 'Arial', 'Calibri', 'Georgia', 'Times New Roman',
                                          'Verdana', 'Trebuchet MS'])
        self.visual_font_combo.pack(side=tk.LEFT, padx=2)
        
        # Visual Font size
        ttk.Label(vfont_frame, text="Size:").pack(side=tk.LEFT, padx=(10, 2))
        self.visual_size_var = tk.IntVar(value=self.theme['visual_font_size'])
        vsize_spin = ttk.Spinbox(vfont_frame, from_=8, to=24, width=5, textvariable=self.visual_size_var)
        vsize_spin.pack(side=tk.LEFT, padx=2)

        # Document Line Spacing
        vls_frame = ttk.Frame(visual_frame)
        vls_frame.pack(fill=tk.X, pady=2)
        ttk.Label(vls_frame, text="Line Spacing:", width=12).pack(side=tk.LEFT)
        self.line_spacing_var = tk.StringVar(
            value=f"{_normalize_line_spacing(self.theme.get('line_spacing', 1.0)):.1f}"
        )
        vls_combo = ttk.Combobox(
            vls_frame, textvariable=self.line_spacing_var,
            values=("1.0", "1.5", "2.0"), state="readonly", width=6,
        )
        vls_combo.pack(side=tk.LEFT, padx=2)
        
        # Desk (background behind the page)
        desk_frame = ttk.LabelFrame(controls_col, text="Page Layout, Blockquote & Table", padding=10)
        desk_frame.pack(fill=tk.X, pady=5)
        
        dbg_frame = ttk.Frame(desk_frame)
        dbg_frame.pack(fill=tk.X, pady=2)
        ttk.Label(dbg_frame, text="Desk colour:", width=12).pack(side=tk.LEFT)
        self.desk_bg_var = tk.StringVar(value=self.theme.get('desk_bg', '#d9dce1'))
        self.desk_bg_preview = tk.Label(dbg_frame, width=3, bg=self.desk_bg_var.get(), relief=tk.SUNKEN)
        self.desk_bg_preview.pack(side=tk.LEFT, padx=5)
        ttk.Entry(dbg_frame, textvariable=self.desk_bg_var, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(dbg_frame, text="Choose...", command=lambda: self._choose_color('desk_bg')).pack(side=tk.LEFT, padx=2)

        bq_btn_row = ttk.Frame(desk_frame)
        bq_btn_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(
            bq_btn_row,
            text="❝ Customize Blockquote Style...",
            command=lambda: BlockquoteStyleDialog(self, self.theme, self._on_blockquote_updated)
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(
            bq_btn_row,
            text="⊞ Customize Table Style...",
            command=lambda: TableStyleDialog(self, self.theme, self._on_table_style_updated)
        ).pack(side=tk.LEFT)
        
        # Font Detection Section
        detect_frame = ttk.Frame(controls_col)
        detect_frame.pack(fill=tk.X, pady=(8, 0))
        detect_btn = ttk.Button(detect_frame, text="🔍 Detect System Fonts", 
                                command=self._detect_fonts)
        detect_btn.pack(anchor=tk.CENTER)
        ttk.Label(detect_frame, text="Populates font lists with all available system fonts",
                 font=(SANS_FONT, 8), foreground="#666666").pack(anchor=tk.CENTER, pady=(2, 0))

        # Right Pane: MS Word 2003-style Live Document Template Preview
        preview_frame = ttk.LabelFrame(preview_col, text="Document Template Preview", padding=10)
        preview_frame.pack(fill=tk.BOTH, expand=True)

        self.preview_canvas = tk.Canvas(
            preview_frame, width=340, height=490,
            relief=tk.SUNKEN, bd=2, highlightthickness=0, bg="#ffffff"
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", self._update_template_preview)
        ttk.Label(
            preview_frame,
            text="Live preview of Ribbon, Desk, Visual Document Page, Blockquote, Source Code Inset, and Status Bar.",
            font=(SANS_FONT, 8), foreground="#666666", wraplength=330, justify=tk.LEFT
        ).pack(fill=tk.X, pady=(6, 0))

        # Wire live updates on variable changes
        for var in (
            self.source_bg_var, self.source_fg_var, self.source_font_var, self.source_size_var,
            self.visual_bg_var, self.visual_fg_var, self.visual_font_var, self.visual_size_var,
            self.desk_bg_var, self.line_spacing_var,
        ):
            var.trace_add("write", self._update_template_preview)

        self._update_template_preview()
        
        # Buttons
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(12, 0))
        
        ttk.Button(btn_frame, text="Apply", command=self._apply, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Reset to Default", command=self._reset).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy, width=10).pack(side=tk.RIGHT, padx=5)

    @staticmethod
    def _safe_hex(color_val: str, fallback: str) -> str:
        val = (color_val or "").strip()
        if re.match(r'^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$', val):
            return val
        return fallback

    @staticmethod
    def _safe_int(var, fallback: int, lo: int = 8, hi: int = 24) -> int:
        try:
            v = int(var.get())
            return max(lo, min(hi, v))
        except Exception:
            return fallback

    @staticmethod
    def _is_dark_hex(hex_color: str) -> bool:
        try:
            h = hex_color.lstrip('#')
            if len(h) == 3:
                h = ''.join(ch * 2 for ch in h)
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (0.299 * r + 0.587 * g + 0.114 * b) < 128
        except Exception:
            return False

    def _update_template_preview(self, *args):
        """Render MS Word 2003-style live mini document & source template preview."""
        if not hasattr(self, "preview_canvas"):
            return
        c = self.preview_canvas
        c.delete("all")

        default = MarkdownNotepad.DEFAULT_THEME
        s_bg = self._safe_hex(self.source_bg_var.get(), default['source_bg'])
        s_fg = self._safe_hex(self.source_fg_var.get(), default['source_fg'])
        v_bg = self._safe_hex(self.visual_bg_var.get(), default['visual_bg'])
        v_fg = self._safe_hex(self.visual_fg_var.get(), default['visual_fg'])
        d_bg = self._safe_hex(self.desk_bg_var.get(), default.get('desk_bg', '#dcd6e8'))

        # Keep swatch indicators synchronized cleanly when typing hex codes
        swatch_map = (
            (self.source_bg_preview, s_bg),
            (self.source_fg_preview, s_fg),
            (self.visual_bg_preview, v_bg),
            (self.visual_fg_preview, v_fg),
            (self.desk_bg_preview, d_bg),
        )
        for sw, hex_col in swatch_map:
            try:
                sw.config(bg=hex_col)
            except tk.TclError:
                pass

        s_font = (self.source_font_var.get() or MONO_FONT or 'Consolas').strip()
        v_font = (self.visual_font_var.get() or VISUAL_FONT or 'Segoe UI').strip()
        s_size_raw = self._safe_int(self.source_size_var, 11)
        v_size_raw = self._safe_int(self.visual_size_var, 11)

        # Scaled font sizes suited for the 340x490 mini template canvas
        v_scaled = max(7, min(13, int(round(v_size_raw * 0.78))))
        v_h1_scaled = max(10, min(17, v_scaled + 3))
        s_scaled = max(7, min(12, int(round(s_size_raw * 0.75))))

        rib_bg = self._safe_hex(self.theme.get('ribbon_bg', default['ribbon_bg']), '#f3effa')
        stat_bg = self._safe_hex(self.theme.get('status_bg', default['status_bg']), '#3b1d6e')
        stat_fg = self._safe_hex(self.theme.get('status_fg', default['status_fg']), '#f5f3ff')
        accent = self._safe_hex(self.theme.get('accent_purple', default['accent_purple']), '#5b21b6')
        rib_fg = "#f3e8ff" if self._is_dark_hex(rib_bg) else "#1e1b4b"
        rib_btn_bg = "#3b235a" if self._is_dark_hex(rib_bg) else "#ffffff"
        rib_border = "#6b21a8" if self._is_dark_hex(rib_bg) else "#d8b4fe"

        cw = max(340, c.winfo_width())
        ch = max(490, c.winfo_height())
        sb_y0 = ch - 28
        page_w = min(cw - 32, 340)
        px0 = max(16, (cw - page_w) // 2)
        px1 = px0 + page_w
        py0 = 46
        page_h = max(250, min(320, ch - 208))
        py1 = py0 + page_h

        # 1. Mini Word Ribbon Bar (y=0..32)
        c.create_rectangle(0, 0, cw, 32, fill=rib_bg, outline="", tags="preview_ribbon")
        c.create_line(0, 32, cw, 32, fill=accent, width=2, tags="preview_ribbon")
        px = 10
        for pill_lbl in ("New", "Save", "B", "I", "Theme"):
            pw = max(22, len(pill_lbl) * 6 + 10)
            c.create_rectangle(px, 6, px + pw, 25, fill=rib_btn_bg, outline=rib_border, width=1, tags="preview_ribbon")
            c.create_text(
                px + pw // 2, 16, text=pill_lbl,
                font=("Segoe UI", 7, "bold" if pill_lbl == "B" else "normal"),
                fill=rib_fg, tags="preview_ribbon"
            )
            px += pw + 6

        # 2. Desk Surface (y=33..sb_y0)
        c.create_rectangle(0, 33, cw, sb_y0, fill=d_bg, outline="", tags="preview_desk")

        # 3. Visual Document Page with Drop Shadow
        c.create_rectangle(px0 + 4, py0 + 4, px1 + 4, py1 + 4, fill="#555555", outline="", tags="preview_page")
        c.create_rectangle(px0, py0, px1, py1, fill=v_bg, outline="#888888", width=1, tags="preview_page")

        # Classic MS Word 2003 Margin Crop Marks (18px inner margins)
        ml, mr, mt, mb = px0 + 18, px1 - 18, py0 + 18, py1 - 18
        text_wrap_w = max(180, (mr - ml) - 10)
        crop_col = "#94a3b8"
        c.create_line(ml - 7, mt, ml, mt, ml, mt - 7, fill=crop_col, width=1, tags="preview_page")
        c.create_line(mr + 7, mt, mr, mt, mr, mt - 7, fill=crop_col, width=1, tags="preview_page")
        c.create_line(ml - 7, mb, ml, mb, ml, mb + 7, fill=crop_col, width=1, tags="preview_page")
        c.create_line(mr + 7, mb, mr, mb, mr, mb + 7, fill=crop_col, width=1, tags="preview_page")

        # Document H1 Title + Horizontal Rule
        h1_col = accent if not self._is_dark_hex(v_bg) else v_fg
        c.create_text(
            ml + 4, mt + 6, text="Document Template",
            font=(v_font, v_h1_scaled, "bold"), fill=h1_col, anchor="nw", tags="preview_page"
        )
        c.create_line(ml + 4, mt + 28, mr - 4, mt + 28, fill=accent, width=1, tags="preview_page")

        # Body Prose Paragraph (reflects active line_spacing setting in preview)
        ls_val = _normalize_line_spacing(self.line_spacing_var.get() if hasattr(self, 'line_spacing_var') else 1.0)
        body_lines = [
            "The quick brown fox jumps over the lazy dog.",
            "Preview typography, margins, and spacing on page.",
        ]
        line_gap = int(round(v_scaled * (1.25 if ls_val < 1.25 else (1.55 if ls_val < 1.75 else 1.85))))
        for bi, bline in enumerate(body_lines):
            c.create_text(
                ml + 4, mt + 36 + bi * line_gap, text=bline,
                font=(v_font, v_scaled), fill=v_fg, anchor="nw", tags="preview_page"
            )

        # Blockquote Sample Box inside Page
        bq_bg = self._safe_hex(self.theme.get('blockquote_bg', ''), "#2d1d42" if self._is_dark_hex(v_bg) else "#f5f3ff")
        bq_fg = self._safe_hex(self.theme.get('blockquote_fg', ''), v_fg)
        bq_bar = self._safe_hex(self.theme.get('blockquote_bar_fg', ''), accent)
        bq_font = (self.theme.get('blockquote_font') or v_font).strip()
        bq_raw_sz = int(self.theme.get('blockquote_size') or 0)
        bq_scaled = max(7, min(13, int(round((bq_raw_sz if bq_raw_sz > 0 else v_size_raw) * 0.78))))
        bq_style = self.theme.get('blockquote_style') or 'italic'
        bq_justify = self.theme.get('blockquote_justify') or 'left'
        bq_y0 = mt + 35 + line_gap * 2 + 8
        bq_y1 = bq_y0 + 34
        c.create_rectangle(ml + 6, bq_y0, mr - 6, bq_y1, fill=bq_bg, outline="", tags="preview_page")
        c.create_line(ml + 8, bq_y0, ml + 8, bq_y1, fill=bq_bar, width=4, tags="preview_page")
        bq_tx = ml + 18 if bq_justify == 'left' else ((ml + mr) // 2 if bq_justify == 'center' else mr - 14)
        bq_anc = 'w' if bq_justify == 'left' else ('center' if bq_justify == 'center' else 'e')
        c.create_text(
            bq_tx, (bq_y0 + bq_y1) // 2,
            text="\"Blockquote style & indentation preview.\"",
            font=(bq_font, bq_scaled, bq_style), fill=bq_fg, anchor=bq_anc,
            width=max(160, text_wrap_w - 30), tags="preview_page"
        )

        # Mini-Table Preview inside Page
        tbl_y0 = bq_y1 + 10
        avail_tbl_h = mb - tbl_y0 - 4
        if avail_tbl_h >= 42:
            ts = _resolve_table_style(self.theme, self._is_dark_hex(v_bg))
            row_h = min(20, max(14, avail_tbl_h // 3))
            tx0, tx1 = ml + 6, mr - 6
            t_mid = (tx0 + tx1) // 2
            tbl_y1 = tbl_y0 + row_h * 3
            tbl_font_sz = max(7, min(10, v_scaled - 1))
            hdr_font = (v_font, tbl_font_sz, "bold") if ts['header_bold'] else (v_font, tbl_font_sz)
            cell_font = (v_font, tbl_font_sz)

            c.create_rectangle(tx0, tbl_y0, tx1, tbl_y0 + row_h, fill=ts['header_bg'], outline="", tags="preview_page")
            c.create_rectangle(tx0, tbl_y0 + row_h, tx1, tbl_y0 + row_h * 2, fill=ts['row_bg'], outline="", tags="preview_page")
            r2_bg = ts['row_alt_bg'] if ts['striped'] else ts['row_bg']
            c.create_rectangle(tx0, tbl_y0 + row_h * 2, tx1, tbl_y1, fill=r2_bg, outline="", tags="preview_page")

            bcol = ts['border']
            bstyle = ts['border_style']
            if bstyle == 'grid':
                c.create_rectangle(tx0, tbl_y0, tx1, tbl_y1, fill="", outline=bcol, width=1, tags="preview_page")
                c.create_line(t_mid, tbl_y0, t_mid, tbl_y1, fill=bcol, width=1, tags="preview_page")
                c.create_line(tx0, tbl_y0 + row_h, tx1, tbl_y0 + row_h, fill=bcol, width=1, tags="preview_page")
                c.create_line(tx0, tbl_y0 + row_h * 2, tx1, tbl_y0 + row_h * 2, fill=bcol, width=1, tags="preview_page")
            elif bstyle == 'horizontal':
                c.create_line(tx0, tbl_y0, tx1, tbl_y0, fill=bcol, width=1, tags="preview_page")
                c.create_line(tx0, tbl_y0 + row_h, tx1, tbl_y0 + row_h, fill=bcol, width=2, tags="preview_page")
                c.create_line(tx0, tbl_y0 + row_h * 2, tx1, tbl_y0 + row_h * 2, fill=bcol, width=1, tags="preview_page")
                c.create_line(tx0, tbl_y1, tx1, tbl_y1, fill=bcol, width=1, tags="preview_page")
            else:
                c.create_line(tx0, tbl_y0 + row_h, tx1, tbl_y0 + row_h, fill=bcol, width=1, tags="preview_page")

            tbl_rows_txt = [
                ("Column A", "Column B", hdr_font, ts['header_fg']),
                ("Alpha", f"Spacing {ls_val:.1f}x", cell_font, ts['cell_fg']),
                ("Beta", "Sample cell", cell_font, ts['cell_fg']),
            ]
            for r_i, (c1_t, c2_t, fnt, fg_c) in enumerate(tbl_rows_txt):
                ry_mid = tbl_y0 + r_i * row_h + row_h // 2
                c.create_text(tx0 + 8, ry_mid, text=c1_t, font=fnt, fill=fg_c, anchor="w", tags="preview_page")
                c.create_text(t_mid + 8, ry_mid, text=c2_t, font=fnt, fill=fg_c, anchor="w", tags="preview_page")

        # 4. Source Editor Template Card
        sy0 = py1 + 12
        sy1 = min(sb_y0 - 12, sy0 + 110)
        c.create_rectangle(px0 + 4, sy0 + 4, px1 + 4, sy1 + 4, fill="#555555", outline="", tags="preview_source")
        c.create_rectangle(px0, sy0, px1, sy1, fill=s_bg, outline="#888888", width=1, tags="preview_source")
        c.create_rectangle(px0, sy0, px0 + 155, sy0 + 18, fill=accent, outline="", tags="preview_source")
        c.create_text(
            px0 + 8, sy0 + 9, text="Source View (Markdown)",
            font=("Segoe UI", 7, "bold"), fill="#ffffff", anchor="w", tags="preview_source"
        )
        c.create_text(
            px0 + 12, sy0 + 28,
            text="# Heading 1\n**Bold text** and `inline_code`\n> Markdown source preview",
            font=(s_font, s_scaled), fill=s_fg, anchor="nw", tags="preview_source"
        )

        # 5. Mini Status Bar
        c.create_rectangle(0, sb_y0, cw, ch, fill=stat_bg, outline="", tags="preview_status")
        c.create_text(
            12, ch - 14, text="Page 1  |  142 words  |  Visual View",
            font=("Segoe UI", 8), fill=stat_fg, anchor="w", tags="preview_status"
        )

    def _on_blockquote_updated(self, updated_theme):
        """Merge blockquote updates from BlockquoteStyleDialog into ThemeDialog's working theme."""
        self.theme.update(updated_theme)
        self._update_template_preview()
        self.on_apply(self.theme)

    def _on_table_style_updated(self, updated_theme):
        """Merge table style updates from TableStyleDialog into ThemeDialog's working theme."""
        self.theme.update(updated_theme)
        self._update_template_preview()
        self.on_apply(self.theme)
    
    def _detect_fonts(self):
        """Detect all available system fonts and populate the comboboxes"""
        fonts = get_available_fonts()
        
        if not fonts:
            messagebox.showwarning(
                "Font Detection",
                "Could not detect system fonts. Using default font lists.",
                parent=self
            )
            return
        
        # Get current selections
        current_source = self.source_font_var.get()
        current_visual = self.visual_font_var.get()
        
        # Update combobox values with detected fonts
        self.source_font_combo['values'] = fonts
        self.visual_font_combo['values'] = fonts
        
        # Restore selections if they exist in the new list
        if current_source in fonts:
            self.source_font_var.set(current_source)
        if current_visual in fonts:
            self.visual_font_var.set(current_visual)
        
        messagebox.showinfo(
            "Font Detection",
            f"Successfully detected {len(fonts)} system fonts!\n\n"
            f"Font lists have been updated. You can now select any installed font.",
            parent=self
        )
    
    def _choose_color(self, key):
        """Open color chooser for the specified key"""
        targets = {
            'source_bg': (self.source_bg_var, self.source_bg_preview),
            'source_fg': (self.source_fg_var, self.source_fg_preview),
            'visual_bg': (self.visual_bg_var, self.visual_bg_preview),
            'visual_fg': (self.visual_fg_var, self.visual_fg_preview),
            'desk_bg': (self.desk_bg_var, self.desk_bg_preview),
        }
        var, preview = targets[key]
        color = colorchooser.askcolor(color=var.get(), title=f"Choose {key.replace('_', ' ').title()}")
        if color[1]:
            var.set(color[1])
            preview.config(bg=color[1])
            self._update_template_preview()
    
    def _apply_preset(self, preset_name):
        """Apply a preset theme including chrome keys and update preview."""
        preset = self.PRESETS[preset_name]
        default = MarkdownNotepad.DEFAULT_THEME

        for chrome_key in ('ribbon_bg', 'status_bg', 'status_fg', 'accent_purple'):
            self.theme[chrome_key] = preset.get(chrome_key, default[chrome_key])

        self.source_bg_var.set(preset['source_bg'])
        self.source_bg_preview.config(bg=preset['source_bg'])
        self.source_fg_var.set(preset['source_fg'])
        self.source_fg_preview.config(bg=preset['source_fg'])
        self.visual_bg_var.set(preset['visual_bg'])
        self.visual_bg_preview.config(bg=preset['visual_bg'])
        self.visual_fg_var.set(preset['visual_fg'])
        self.visual_fg_preview.config(bg=preset['visual_fg'])
        if 'desk_bg' in preset:
            self.desk_bg_var.set(preset['desk_bg'])
            self.desk_bg_preview.config(bg=preset['desk_bg'])
        self._update_template_preview()
    
    def _apply(self):
        """Apply the current settings (merged into the existing theme so other keys survive)"""
        default = MarkdownNotepad.DEFAULT_THEME
        self.theme = {
            **self.theme,
            'source_bg': self._safe_hex(self.source_bg_var.get(), default['source_bg']),
            'source_fg': self._safe_hex(self.source_fg_var.get(), default['source_fg']),
            'source_font': self.source_font_var.get() or MONO_FONT,
            'source_font_size': self._safe_int(self.source_size_var, 11),
            'visual_bg': self._safe_hex(self.visual_bg_var.get(), default['visual_bg']),
            'visual_fg': self._safe_hex(self.visual_fg_var.get(), default['visual_fg']),
            'visual_font': self.visual_font_var.get() or VISUAL_FONT,
            'visual_font_size': self._safe_int(self.visual_size_var, 11),
            'line_spacing': _normalize_line_spacing(self.line_spacing_var.get()),
            'desk_bg': self._safe_hex(self.desk_bg_var.get(), default.get('desk_bg', '#dcd6e8')),
        }
        self.on_apply(self.theme)
        self.destroy()
    
    def _reset(self):
        """Reset to default theme"""
        default = MarkdownNotepad.DEFAULT_THEME

        for chrome_key in ('ribbon_bg', 'status_bg', 'status_fg', 'accent_purple'):
            self.theme[chrome_key] = default[chrome_key]

        for tbl_key in (
            'table_preset', 'table_header_bg', 'table_header_fg',
            'table_row_bg', 'table_row_alt_bg', 'table_cell_fg',
            'table_border_color', 'table_striped', 'table_border_style',
            'table_cell_pad_y', 'table_header_bold',
        ):
            self.theme[tbl_key] = default[tbl_key]

        self.source_bg_var.set(default['source_bg'])
        self.source_bg_preview.config(bg=default['source_bg'])
        self.source_fg_var.set(default['source_fg'])
        self.source_fg_preview.config(bg=default['source_fg'])
        self.source_font_var.set(default['source_font'] or MONO_FONT)
        self.source_size_var.set(default['source_font_size'])
        self.visual_bg_var.set(default['visual_bg'])
        self.visual_bg_preview.config(bg=default['visual_bg'])
        self.visual_fg_var.set(default['visual_fg'])
        self.visual_fg_preview.config(bg=default['visual_fg'])
        self.visual_font_var.set(default['visual_font'] or VISUAL_FONT)
        self.visual_size_var.set(default['visual_font_size'])
        self.line_spacing_var.set(f"{_normalize_line_spacing(default.get('line_spacing', 1.0)):.1f}")
        self.desk_bg_var.set(default['desk_bg'])
        self.desk_bg_preview.config(bg=default['desk_bg'])
        self._update_template_preview()


class BlockquoteStyleDialog(tk.Toplevel):
    """Dialog for customizing the single Blockquote (>) appearance:
    font family, size, style, text color, background color, bar color,
    padding, vertical spacing, and justification.
    """

    def __init__(self, parent, current_theme, on_apply):
        super().__init__(parent)
        self.parent = parent
        self.theme = current_theme.copy()
        self.on_apply = on_apply

        self.title("Customize Blockquote Style (>)")
        self.transient(parent)
        self.grab_set()

        self._setup_ui()
        _fit_and_center_dialog(self, parent, 500, 520)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda e: self.destroy())

    def _setup_ui(self):
        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        # Typography group
        typo = ttk.LabelFrame(frame, text="Typography", padding=10)
        typo.pack(fill=tk.X, pady=(0, 8))

        r1 = ttk.Frame(typo)
        r1.pack(fill=tk.X, pady=3)
        ttk.Label(r1, text="Font Family:", width=15).pack(side=tk.LEFT)
        self.font_var = tk.StringVar(value=self.theme.get('blockquote_font', ''))
        fonts = ['', 'Georgia', 'Times New Roman', 'Segoe UI', 'Calibri', 'Arial', 'Consolas', 'Verdana']
        ttk.Combobox(r1, textvariable=self.font_var, values=fonts, width=22).pack(side=tk.LEFT, padx=4)
        ttk.Label(r1, text="(blank = theme)", foreground="#64748b", font=(SANS_FONT, 8)).pack(side=tk.LEFT)

        r2 = ttk.Frame(typo)
        r2.pack(fill=tk.X, pady=3)
        ttk.Label(r2, text="Font Size (pt):", width=15).pack(side=tk.LEFT)
        self.size_var = tk.IntVar(value=int(self.theme.get('blockquote_size') or 0))
        ttk.Spinbox(r2, from_=0, to=36, textvariable=self.size_var, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Label(r2, text="(0 = inherit body size)", foreground="#64748b", font=(SANS_FONT, 8)).pack(side=tk.LEFT)

        r3 = ttk.Frame(typo)
        r3.pack(fill=tk.X, pady=3)
        ttk.Label(r3, text="Font Style:", width=15).pack(side=tk.LEFT)
        self.style_var = tk.StringVar(value=self.theme.get('blockquote_style', 'italic'))
        ttk.Combobox(
            r3, textvariable=self.style_var,
            values=['italic', 'normal', 'bold', 'bold italic'],
            state='readonly', width=16
        ).pack(side=tk.LEFT, padx=4)

        # Colors group
        col_frame = ttk.LabelFrame(frame, text="Colors (leave blank for automatic theme colors)", padding=10)
        col_frame.pack(fill=tk.X, pady=6)

        self.fg_var = tk.StringVar(value=self.theme.get('blockquote_fg', ''))
        self.bg_var = tk.StringVar(value=self.theme.get('blockquote_bg', ''))
        self.bar_var = tk.StringVar(value=self.theme.get('blockquote_bar_fg', ''))

        for label_text, var in (
            ("Text Color:", self.fg_var),
            ("Background:", self.bg_var),
            ("Accent Bar Color:", self.bar_var),
        ):
            row = ttk.Frame(col_frame)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label_text, width=15).pack(side=tk.LEFT)
            ent = ttk.Entry(row, textvariable=var, width=12)
            ent.pack(side=tk.LEFT, padx=4)
            ttk.Button(
                row, text="Pick...", width=8,
                command=lambda v=var: self._pick_color(v)
            ).pack(side=tk.LEFT, padx=2)
            ttk.Button(
                row, text="Auto", width=6,
                command=lambda v=var: v.set('')
            ).pack(side=tk.LEFT, padx=2)

        # Layout & Justification group
        layout = ttk.LabelFrame(frame, text="Padding, Spacing & Justification", padding=10)
        layout.pack(fill=tk.X, pady=6)

        l1 = ttk.Frame(layout)
        l1.pack(fill=tk.X, pady=3)
        ttk.Label(l1, text="Side Padding (px):", width=15).pack(side=tk.LEFT)
        self.pad_var = tk.IntVar(value=int(self.theme.get('blockquote_padding', 16)))
        ttk.Spinbox(l1, from_=4, to=80, textvariable=self.pad_var, width=6).pack(side=tk.LEFT, padx=4)

        ttk.Label(l1, text="Vertical Space:", width=13).pack(side=tk.LEFT, padx=(12, 0))
        self.space_var = tk.IntVar(value=int(self.theme.get('blockquote_spacing', 4)))
        ttk.Spinbox(l1, from_=0, to=32, textvariable=self.space_var, width=6).pack(side=tk.LEFT, padx=4)

        l2 = ttk.Frame(layout)
        l2.pack(fill=tk.X, pady=3)
        ttk.Label(l2, text="Justification:", width=15).pack(side=tk.LEFT)
        self.justify_var = tk.StringVar(value=self.theme.get('blockquote_justify', 'left'))
        for val, lbl in (('left', 'Left'), ('center', 'Center'), ('right', 'Right')):
            ttk.Radiobutton(l2, text=lbl, value=val, variable=self.justify_var).pack(side=tk.LEFT, padx=6)

        # Action buttons
        btns = ttk.Frame(frame)
        btns.pack(fill=tk.X, pady=(14, 0))
        ttk.Button(btns, text="Apply", command=self._apply, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Reset Defaults", command=self._reset).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Cancel", command=self.destroy, width=10).pack(side=tk.RIGHT, padx=4)

    def _pick_color(self, var: tk.StringVar):
        initial = var.get().strip() or "#475569"
        color = colorchooser.askcolor(color=initial, parent=self)
        if color and color[1]:
            var.set(color[1])

    def _reset(self):
        self.font_var.set('')
        self.size_var.set(0)
        self.style_var.set('italic')
        self.fg_var.set('')
        self.bg_var.set('')
        self.bar_var.set('')
        self.pad_var.set(16)
        self.space_var.set(4)
        self.justify_var.set('left')

    def _apply(self):
        def _safe_bq_int(var, fallback, lo=0, hi=80):
            try:
                return max(lo, min(hi, int(var.get())))
            except Exception:
                return fallback

        def _safe_opt_hex(val: str) -> str:
            s = (val or '').strip()
            return ThemeDialog._safe_hex(s, '') if s else ''

        self.theme.update({
            'blockquote_font': self.font_var.get().strip(),
            'blockquote_size': _safe_bq_int(self.size_var, 0, 0, 36),
            'blockquote_style': self.style_var.get(),
            'blockquote_fg': _safe_opt_hex(self.fg_var.get()),
            'blockquote_bg': _safe_opt_hex(self.bg_var.get()),
            'blockquote_bar_fg': _safe_opt_hex(self.bar_var.get()),
            'blockquote_padding': _safe_bq_int(self.pad_var, 16, 4, 80),
            'blockquote_spacing': _safe_bq_int(self.space_var, 4, 0, 32),
            'blockquote_justify': self.justify_var.get(),
        })
        if self.on_apply:
            self.on_apply(self.theme)
        self.destroy()


class TableStyleDialog(tk.Toplevel):
    """Dialog for customizing Markdown table visual appearance:
    style presets, header/row/border colors, border style, striping, header bold, and cell padding.
    """

    def __init__(self, parent, current_theme, on_apply):
        super().__init__(parent)
        self.parent = parent
        self.theme = current_theme.copy()
        self.on_apply = on_apply

        self.title("Customize Table Style")
        self.transient(parent)
        self.grab_set()

        self._setup_ui()
        _fit_and_center_dialog(self, parent, 560, 640)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda e: self.destroy())

    def _setup_ui(self):
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill=tk.BOTH, expand=True)

        # Preset selector
        preset_frame = ttk.LabelFrame(frame, text="Table Style Preset", padding=8)
        preset_frame.pack(fill=tk.X, pady=(0, 8))

        p_row = ttk.Frame(preset_frame)
        p_row.pack(fill=tk.X)
        ttk.Label(p_row, text="Preset:", width=14).pack(side=tk.LEFT)
        preset_names = list(TABLE_STYLE_PRESETS.keys())
        cur_preset = self.theme.get('table_preset', 'Default (Auto Theme)')
        if cur_preset not in TABLE_STYLE_PRESETS:
            cur_preset = 'Default (Auto Theme)'
        self.preset_var = tk.StringVar(value=cur_preset)
        preset_cb = ttk.Combobox(
            p_row, textvariable=self.preset_var,
            values=preset_names, state='readonly', width=26
        )
        preset_cb.pack(side=tk.LEFT, padx=4)
        preset_cb.bind("<<ComboboxSelected>>", self._on_preset_selected)

        # Colors group
        col_frame = ttk.LabelFrame(frame, text="Colors (leave blank for automatic theme colors)", padding=8)
        col_frame.pack(fill=tk.X, pady=(0, 8))

        self.color_vars = {
            'table_header_bg': tk.StringVar(value=self.theme.get('table_header_bg', '')),
            'table_header_fg': tk.StringVar(value=self.theme.get('table_header_fg', '')),
            'table_row_bg': tk.StringVar(value=self.theme.get('table_row_bg', '')),
            'table_row_alt_bg': tk.StringVar(value=self.theme.get('table_row_alt_bg', '')),
            'table_cell_fg': tk.StringVar(value=self.theme.get('table_cell_fg', '')),
            'table_border_color': tk.StringVar(value=self.theme.get('table_border_color', '')),
        }
        self._color_swatches = {}

        color_specs = (
            ("Header Bg:", 'table_header_bg'),
            ("Header Text:", 'table_header_fg'),
            ("Row Bg:", 'table_row_bg'),
            ("Alt Row Bg:", 'table_row_alt_bg'),
            ("Cell Text:", 'table_cell_fg'),
            ("Border Color:", 'table_border_color'),
        )
        for label_text, key in color_specs:
            var = self.color_vars[key]
            row = ttk.Frame(col_frame)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label_text, width=14).pack(side=tk.LEFT)
            swatch = tk.Label(row, width=3, relief=tk.SUNKEN, bg="#ffffff")
            swatch.pack(side=tk.LEFT, padx=(0, 6))
            self._color_swatches[key] = swatch
            ttk.Entry(row, textvariable=var, width=12).pack(side=tk.LEFT, padx=2)
            ttk.Button(
                row, text="Pick...", width=7,
                command=lambda k=key, v=var: self._pick_color(k, v)
            ).pack(side=tk.LEFT, padx=3)
            ttk.Button(
                row, text="Auto", width=6,
                command=lambda v=var: v.set('')
            ).pack(side=tk.LEFT, padx=2)

        # Layout & Border Options
        opt_frame = ttk.LabelFrame(frame, text="Borders, Striping & Padding", padding=8)
        opt_frame.pack(fill=tk.X, pady=(0, 8))

        o1 = ttk.Frame(opt_frame)
        o1.pack(fill=tk.X, pady=2)
        ttk.Label(o1, text="Border Style:", width=14).pack(side=tk.LEFT)
        cur_bstyle = self.theme.get('table_border_style', 'grid')
        if cur_bstyle not in ('grid', 'horizontal', 'minimal'):
            cur_bstyle = 'grid'
        self.border_style_var = tk.StringVar(value=cur_bstyle)
        ttk.Combobox(
            o1, textvariable=self.border_style_var,
            values=['grid', 'horizontal', 'minimal'], state='readonly', width=14
        ).pack(side=tk.LEFT, padx=4)

        ttk.Label(o1, text="Cell padding Y (px):").pack(side=tk.LEFT, padx=(14, 4))
        try:
            init_pad = max(1, min(10, int(self.theme.get('table_cell_pad_y', 3) or 3)))
        except (ValueError, TypeError):
            init_pad = 3
        self.pad_y_var = tk.IntVar(value=init_pad)
        ttk.Spinbox(o1, from_=1, to=10, textvariable=self.pad_y_var, width=5).pack(side=tk.LEFT)

        o2 = ttk.Frame(opt_frame)
        o2.pack(fill=tk.X, pady=(4, 0))
        self.striped_var = tk.BooleanVar(value=bool(self.theme.get('table_striped', True)))
        ttk.Checkbutton(o2, text="Striped alternating rows", variable=self.striped_var).pack(side=tk.LEFT, padx=(0, 14))
        self.header_bold_var = tk.BooleanVar(value=bool(self.theme.get('table_header_bold', True)))
        ttk.Checkbutton(o2, text="Bold header text", variable=self.header_bold_var).pack(side=tk.LEFT)

        # Live mini-table preview
        prev_frame = ttk.LabelFrame(frame, text="Live Table Preview", padding=8)
        prev_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.preview_canvas = tk.Canvas(
            prev_frame, height=130, bg="#ffffff",
            relief=tk.SUNKEN, bd=1, highlightthickness=0
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.preview_canvas.bind("<Configure>", self._update_preview)

        # Wire live updates
        for var in list(self.color_vars.values()) + [
            self.border_style_var, self.pad_y_var, self.striped_var, self.header_bold_var
        ]:
            var.trace_add("write", self._update_preview)

        self._update_preview()

        # Action buttons
        btns = ttk.Frame(frame)
        btns.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btns, text="Apply", command=self._apply, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Reset Defaults", command=self._reset).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Cancel", command=self.destroy, width=10).pack(side=tk.RIGHT, padx=4)

    def _collect_preview_theme(self) -> dict:
        def _safe_pad() -> int:
            try:
                return max(1, min(10, int(self.pad_y_var.get())))
            except Exception:
                return 3

        def _safe_opt_hex(val: str) -> str:
            s = (val or '').strip()
            return ThemeDialog._safe_hex(s, '') if s else ''

        return {
            **self.theme,
            'table_preset': self.preset_var.get(),
            'table_header_bg': _safe_opt_hex(self.color_vars['table_header_bg'].get()),
            'table_header_fg': _safe_opt_hex(self.color_vars['table_header_fg'].get()),
            'table_row_bg': _safe_opt_hex(self.color_vars['table_row_bg'].get()),
            'table_row_alt_bg': _safe_opt_hex(self.color_vars['table_row_alt_bg'].get()),
            'table_cell_fg': _safe_opt_hex(self.color_vars['table_cell_fg'].get()),
            'table_border_color': _safe_opt_hex(self.color_vars['table_border_color'].get()),
            'table_striped': bool(self.striped_var.get()),
            'table_border_style': self.border_style_var.get(),
            'table_cell_pad_y': _safe_pad(),
            'table_header_bold': bool(self.header_bold_var.get()),
        }

    def _on_preset_selected(self, event=None):
        name = self.preset_var.get()
        preset = TABLE_STYLE_PRESETS.get(name)
        if not preset:
            return
        for key, var in self.color_vars.items():
            var.set(preset.get(key, ''))
        self.striped_var.set(bool(preset.get('table_striped', True)))
        self.border_style_var.set(preset.get('table_border_style', 'grid'))
        self.pad_y_var.set(int(preset.get('table_cell_pad_y', 3)))
        self.header_bold_var.set(bool(preset.get('table_header_bold', True)))
        self._update_preview()

    def _pick_color(self, key: str, var: tk.StringVar):
        is_dark = ThemeDialog._is_dark_hex(self.theme.get('visual_bg', '#ffffff'))
        resolved = _resolve_table_style(self._collect_preview_theme(), is_dark)
        swatch_key_map = {
            'table_header_bg': 'header_bg',
            'table_header_fg': 'header_fg',
            'table_row_bg': 'row_bg',
            'table_row_alt_bg': 'row_alt_bg',
            'table_cell_fg': 'cell_fg',
            'table_border_color': 'border',
        }
        initial = ThemeDialog._safe_hex(var.get(), '') or resolved[swatch_key_map[key]]
        color = colorchooser.askcolor(color=initial, parent=self)
        if color and color[1]:
            var.set(color[1])

    def _update_preview(self, *args):
        if not hasattr(self, 'preview_canvas'):
            return
        v_bg = ThemeDialog._safe_hex(self.theme.get('visual_bg', '#ffffff'), '#ffffff')
        is_dark = ThemeDialog._is_dark_hex(v_bg)
        preview_theme = self._collect_preview_theme()
        ts = _resolve_table_style(preview_theme, is_dark)

        swatch_key_map = {
            'table_header_bg': ts['header_bg'],
            'table_header_fg': ts['header_fg'],
            'table_row_bg': ts['row_bg'],
            'table_row_alt_bg': ts['row_alt_bg'],
            'table_cell_fg': ts['cell_fg'],
            'table_border_color': ts['border'],
        }
        for key, col in swatch_key_map.items():
            sw = self._color_swatches.get(key)
            if sw is not None:
                try:
                    sw.config(bg=col)
                except tk.TclError:
                    pass

        c = self.preview_canvas
        c.delete("all")
        c.config(bg=v_bg)
        cw = max(320, c.winfo_width())
        ch = max(120, c.winfo_height())

        pad_y = ts['cell_pad_y']
        row_h = max(18, min(28, 16 + pad_y * 2))
        total_h = row_h * 4
        if total_h > ch - 12:
            row_h = max(16, (ch - 12) // 4)
            total_h = row_h * 4

        x0 = 14
        x1 = cw - 14
        y0 = max(6, (ch - total_h) // 2)
        y1 = y0 + total_h
        col_w = (x1 - x0) // 3
        cx1 = x0 + col_w
        cx2 = x0 + col_w * 2

        c.create_rectangle(x0, y0, x1, y0 + row_h, fill=ts['header_bg'], outline="")
        for r_idx in range(3):
            ry0 = y0 + (r_idx + 1) * row_h
            r_bg = ts['row_alt_bg'] if (ts['striped'] and r_idx % 2 == 1) else ts['row_bg']
            c.create_rectangle(x0, ry0, x1, ry0 + row_h, fill=r_bg, outline="")

        bcol = ts['border']
        bstyle = ts['border_style']
        if bstyle == 'grid':
            c.create_rectangle(x0, y0, x1, y1, fill="", outline=bcol, width=1)
            for cx in (cx1, cx2):
                c.create_line(cx, y0, cx, y1, fill=bcol, width=1)
            for r_i in range(1, 4):
                ry = y0 + r_i * row_h
                c.create_line(x0, ry, x1, ry, fill=bcol, width=1)
        elif bstyle == 'horizontal':
            c.create_line(x0, y0, x1, y0, fill=bcol, width=1)
            c.create_line(x0, y0 + row_h, x1, y0 + row_h, fill=bcol, width=2)
            for r_i in (2, 3):
                ry = y0 + r_i * row_h
                c.create_line(x0, ry, x1, ry, fill=bcol, width=1)
            c.create_line(x0, y1, x1, y1, fill=bcol, width=1)
        else:
            c.create_line(x0, y0 + row_h, x1, y0 + row_h, fill=bcol, width=1)

        v_font = (self.theme.get('visual_font') or VISUAL_FONT or SANS_FONT or 'Segoe UI')
        hdr_font = (v_font, 9, 'bold') if ts['header_bold'] else (v_font, 9)
        cell_font = (v_font, 9)

        sample_rows = [
            ("Item", "Category", "Value"),
            ("Alpha", "Primary", "12.4"),
            ("Beta", "Secondary", "27.8"),
            ("Gamma", "Tertiary", "41.0"),
        ]
        xs = (x0 + 8, cx1 + 8, cx2 + 8)
        for r_i, vals in enumerate(sample_rows):
            ry_mid = y0 + r_i * row_h + row_h // 2
            fnt = hdr_font if r_i == 0 else cell_font
            fg_c = ts['header_fg'] if r_i == 0 else ts['cell_fg']
            for c_i, txt in enumerate(vals):
                c.create_text(xs[c_i], ry_mid, text=txt, font=fnt, fill=fg_c, anchor="w")

    def _reset(self):
        default = MarkdownNotepad.DEFAULT_THEME
        self.preset_var.set(default.get('table_preset', 'Default (Auto Theme)'))
        for key, var in self.color_vars.items():
            var.set(default.get(key, ''))
        self.striped_var.set(bool(default.get('table_striped', True)))
        self.border_style_var.set(default.get('table_border_style', 'grid'))
        self.pad_y_var.set(int(default.get('table_cell_pad_y', 3)))
        self.header_bold_var.set(bool(default.get('table_header_bold', True)))
        self._update_preview()

    def _apply(self):
        self.theme.update(self._collect_preview_theme())
        if self.on_apply:
            self.on_apply(self.theme)
        self.destroy()


class InsertImageDialog(tk.Toplevel):
    """Dialog for inserting images with size options"""
    
    def __init__(self, parent, text_widget, current_file, get_assets_folder_func):
        super().__init__(parent)
        self.parent = parent
        self.text_widget = text_widget
        self.current_file = current_file
        self.get_assets_folder = get_assets_folder_func
        self.image_path = None
        self.original_size = (0, 0)
        
        self.title("Insert Image")
        self.transient(parent)
        
        self._setup_ui()
        _fit_and_center_dialog(self, parent, 540, 440)
        
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda e: self.destroy())
    
    def _setup_ui(self):
        """Setup the dialog UI"""
        main_frame = ttk.Frame(self, padding=15)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # File selection
        file_frame = ttk.LabelFrame(main_frame, text="Image File", padding=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.file_var = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.file_var, width=50)
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        ttk.Button(file_frame, text="Browse...", command=self._browse_image).pack(side=tk.LEFT)
        
        # Preview area
        preview_frame = ttk.LabelFrame(main_frame, text="Preview", padding=10)
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.preview_label = ttk.Label(preview_frame, text="No image selected", anchor="center")
        self.preview_label.pack(fill=tk.BOTH, expand=True)
        
        self.size_info_label = ttk.Label(preview_frame, text="")
        self.size_info_label.pack()
        
        # Options
        options_frame = ttk.LabelFrame(main_frame, text="Options", padding=10)
        options_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Alt text
        alt_frame = ttk.Frame(options_frame)
        alt_frame.pack(fill=tk.X, pady=2)
        ttk.Label(alt_frame, text="Alt text:", width=12).pack(side=tk.LEFT)
        self.alt_var = tk.StringVar()
        ttk.Entry(alt_frame, textvariable=self.alt_var, width=40).pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # Size options
        size_frame = ttk.Frame(options_frame)
        size_frame.pack(fill=tk.X, pady=2)
        ttk.Label(size_frame, text="Display size:", width=12).pack(side=tk.LEFT)
        
        self.size_mode = tk.StringVar(value="original")
        ttk.Radiobutton(size_frame, text="Original", variable=self.size_mode, 
                       value="original", command=self._update_size_preview).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(size_frame, text="Custom", variable=self.size_mode,
                       value="custom", command=self._update_size_preview).pack(side=tk.LEFT, padx=5)
        
        # Custom size inputs
        custom_frame = ttk.Frame(options_frame)
        custom_frame.pack(fill=tk.X, pady=2)
        ttk.Label(custom_frame, text="", width=12).pack(side=tk.LEFT)
        
        ttk.Label(custom_frame, text="Width:").pack(side=tk.LEFT)
        self.width_var = tk.StringVar()
        self.width_entry = ttk.Entry(custom_frame, textvariable=self.width_var, width=6)
        self.width_entry.pack(side=tk.LEFT, padx=2)
        
        ttk.Label(custom_frame, text="Height:").pack(side=tk.LEFT, padx=(10, 0))
        self.height_var = tk.StringVar()
        self.height_entry = ttk.Entry(custom_frame, textvariable=self.height_var, width=6)
        self.height_entry.pack(side=tk.LEFT, padx=2)
        
        ttk.Label(custom_frame, text="(leave blank to auto-calculate)").pack(side=tk.LEFT, padx=5)
        
        # Syntax choice
        syntax_frame = ttk.Frame(options_frame)
        syntax_frame.pack(fill=tk.X, pady=2)
        ttk.Label(syntax_frame, text="Syntax:", width=12).pack(side=tk.LEFT)
        
        self.syntax_mode = tk.StringVar(value="markdown")
        ttk.Radiobutton(syntax_frame, text="Markdown ![alt|size](path)", 
                       variable=self.syntax_mode, value="markdown").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(syntax_frame, text="HTML <img>", 
                       variable=self.syntax_mode, value="html").pack(side=tk.LEFT, padx=5)
        
        # Buttons
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X)
        
        ttk.Button(btn_frame, text="Insert", command=self._insert_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=5)
    
    def _browse_image(self):
        """Browse for an image file"""
        filetypes = [
            ("Image files", "*.png *.jpg *.jpeg *.gif *.bmp *.webp"),
            ("All files", "*.*")
        ]
        
        path = filedialog.askopenfilename(title="Select Image", filetypes=filetypes)
        if path:
            self.file_var.set(path)
            self.image_path = path
            self.alt_var.set(os.path.splitext(os.path.basename(path))[0])
            self._load_preview()
    
    def _load_preview(self):
        """Load and display image preview"""
        if not self.image_path or not PIL_AVAILABLE:
            return
        
        try:
            img = Image.open(self.image_path)
            self.original_size = img.size
            
            # Create thumbnail for preview
            preview_size = (200, 150)
            img.thumbnail(preview_size, Image.Resampling.LANCZOS)
            
            photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=photo, text="")
            self.preview_label.image = photo  # Keep reference
            
            self.size_info_label.config(
                text=f"Original size: {self.original_size[0]} × {self.original_size[1]} pixels"
            )
            
            # Set default custom size
            self.width_var.set(str(self.original_size[0]))
            self.height_var.set(str(self.original_size[1]))
            
        except Exception as e:
            self.preview_label.config(image="", text=f"Error loading image: {e}")
            self.size_info_label.config(text="")
    
    def _update_size_preview(self):
        """Update size entry states based on mode"""
        if self.size_mode.get() == "custom":
            self.width_entry.config(state="normal")
            self.height_entry.config(state="normal")
        else:
            self.width_entry.config(state="disabled")
            self.height_entry.config(state="disabled")
    
    def _insert_image(self):
        """Insert the image into the document"""
        if not self.image_path:
            messagebox.showwarning("No Image", "Please select an image file first.")
            return
        
        alt_text = self.alt_var.get()
        
        # Determine the path to use
        if self.current_file:
            # Copy to assets folder
            assets_folder = self.get_assets_folder()
            if assets_folder:
                image_filename = os.path.basename(self.image_path)
                dest_path = os.path.join(assets_folder, image_filename)
                counter = 1
                while os.path.exists(dest_path):
                    name, ext = os.path.splitext(image_filename)
                    dest_path = os.path.join(assets_folder, f"{name}_{counter}{ext}")
                    counter += 1
                
                shutil.copy2(self.image_path, dest_path)
                doc_dir = os.path.dirname(self.current_file)
                rel_path = os.path.relpath(dest_path, doc_dir).replace('\\', '/')
            else:
                rel_path = self.image_path.replace('\\', '/')
        else:
            # No saved document - use absolute path with warning
            if not messagebox.askyesno("Unsaved Document",
                    "Document not saved. Image will use absolute path which may break "
                    "if you move files. Continue?"):
                return
            rel_path = self.image_path.replace('\\', '/')
        
        # Build the markdown/HTML
        if self.size_mode.get() == "custom":
            width = self.width_var.get().strip()
            height = self.height_var.get().strip()
        else:
            width = height = ""
        
        if self.syntax_mode.get() == "html":
            # HTML img tag
            attrs = [f'src="{rel_path}"']
            if alt_text:
                attrs.append(f'alt="{alt_text}"')
            if width:
                attrs.append(f'width="{width}"')
            if height:
                attrs.append(f'height="{height}"')
            
            markdown = f'<img {" ".join(attrs)}>'
        else:
            # Markdown syntax with optional size in alt text
            if width or height:
                if width and height:
                    size_str = f"{width}x{height}"
                elif width:
                    size_str = width
                else:
                    size_str = f"height={height}"
                markdown = f"![{alt_text}|{size_str}]({rel_path})"
            else:
                markdown = f"![{alt_text}]({rel_path})"
        
        # Insert into editor
        self.text_widget.insert(tk.INSERT, markdown)
        if hasattr(self.parent, '_schedule_syntax_highlight'):
            self.parent._schedule_syntax_highlight()
        if hasattr(self.parent, '_refresh_active_visual_view'):
            self.parent._refresh_active_visual_view()
        
        # Update status
        if hasattr(self.parent, '_set_status'):
            self.parent._set_status(f"Image inserted: {rel_path}")
        
        self.destroy()


class ImageManagerDialog(tk.Toplevel):
    """Dialog for managing document images"""
    
    def __init__(self, parent, document_path, text_widget):
        super().__init__(parent)
        self.parent = parent
        self.document_path = document_path
        self.text_widget = text_widget
        self.doc_dir = os.path.dirname(document_path)
        
        self.title("Image Manager")
        self.geometry("600x450")
        self.resizable(True, True)
        self.transient(parent)
        
        self._setup_ui()
        self._load_images()
        
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda e: self.destroy())
    
    def _setup_ui(self):
        """Setup the dialog UI"""
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Info label
        info_text = f"Document: {os.path.basename(self.document_path)}"
        ttk.Label(main_frame, text=info_text, font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        
        # Image list
        list_frame = ttk.Frame(main_frame)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Treeview for images
        columns = ("alt", "path", "status")
        self.tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=12)
        self.tree.heading("alt", text="Alt Text")
        self.tree.heading("path", text="Path")
        self.tree.heading("status", text="Status")
        self.tree.column("alt", width=150)
        self.tree.column("path", width=300)
        self.tree.column("status", width=80)
        
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Buttons
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(btn_frame, text="Add Image...", command=self._add_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Remove Selected", command=self._remove_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Fix Broken Paths", command=self._fix_broken).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Open Assets Folder", command=self._open_assets_folder).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Refresh", command=self._load_images).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=2)
        
        # Stats
        self.stats_label = ttk.Label(main_frame, text="")
        self.stats_label.pack(anchor=tk.W, pady=(10, 0))
    
    def _load_images(self):
        """Load and display images from the document"""
        # Clear existing
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._item_raw_matches = {}

        # Find images in document
        content = self.text_widget.get(1.0, tk.END)
        pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
        matches = list(pattern.finditer(content))

        total = len(matches)
        found = 0
        missing = 0
        embedded = 0

        for m in matches:
            alt, path = m.group(1), m.group(2)
            full_match = m.group(0)
            if path.startswith('data:'):
                iid = self.tree.insert("", tk.END, values=(alt or "(no alt)", "Embedded base64", "✓ Embedded"))
                embedded += 1
            else:
                # Check if file exists
                if os.path.isabs(path):
                    full_path = path
                else:
                    full_path = os.path.join(self.doc_dir, path)

                if os.path.exists(full_path):
                    iid = self.tree.insert("", tk.END, values=(alt or "(no alt)", path, "✓ Found"))
                    found += 1
                else:
                    iid = self.tree.insert("", tk.END, values=(alt or "(no alt)", path, "✗ Missing"), tags=("missing",))
                    missing += 1
            self._item_raw_matches[iid] = full_match

        # Style missing items
        self.tree.tag_configure("missing", foreground="red")

        # Update stats
        self.stats_label.config(
            text=f"Total: {total} images | Found: {found} | Missing: {missing} | Embedded: {embedded}"
        )

    def _add_image(self):
        """Add a new image to the document"""
        self.parent.insert_image()
        self._load_images()

    def _remove_image(self):
        """Remove selected image reference from document"""
        selection = self.tree.selection()
        if not selection:
            messagebox.showinfo("No Selection", "Please select an image to remove.")
            return

        item = selection[0]
        values = self.tree.item(item, "values")
        alt, path, status = values

        if messagebox.askyesno("Confirm Removal",
                               f"Remove this image reference from the document?\n\n"
                               f"Alt: {alt}\nPath: {path}\n\n"
                               "Note: This only removes the reference, not the actual file."):
            content = self.text_widget.get("1.0", "end-1c")
            raw_match = getattr(self, '_item_raw_matches', {}).get(item)
            if raw_match and raw_match in content:
                new_content = content.replace(raw_match, '', 1)
            else:
                escaped_alt = re.escape(alt) if alt != "(no alt)" else r"[^\]]*"
                if path == "Embedded base64":
                    pattern = rf'!\[{escaped_alt}\]\(data:image/[^)]+\)'
                else:
                    escaped_path = re.escape(path)
                    pattern = rf'!\[{escaped_alt}\]\({escaped_path}\)'
                new_content = re.sub(pattern, '', content, count=1)

            _atomic_text_replace(self.text_widget, "1.0", tk.END, new_content.rstrip())
            if hasattr(self.parent, 'current_tab') and self.parent.current_tab:
                self.parent.current_tab.is_modified = True
                self.parent._update_tab_title(self.parent.current_tab)
            if hasattr(self.parent, '_schedule_syntax_highlight'):
                self.parent._schedule_syntax_highlight()
            if hasattr(self.parent, '_refresh_active_visual_view'):
                self.parent._refresh_active_visual_view()

            self._load_images()
    
    def _fix_broken(self):
        """Try to fix broken image paths"""
        content = self.text_widget.get(1.0, tk.END)
        pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
        
        fixed_count = 0
        
        def fix_match(match):
            nonlocal fixed_count
            alt = match.group(1)
            path = match.group(2)
            
            # Skip embedded images
            if path.startswith('data:'):
                return match.group(0)
            
            # Check if file exists
            if os.path.isabs(path):
                full_path = path
            else:
                full_path = os.path.join(self.doc_dir, path)
            
            if os.path.exists(full_path):
                return match.group(0)
            
            # Try to find the file
            filename = os.path.basename(path)
            
            # Search in document directory and assets folder
            search_locations = [
                self.doc_dir,
                os.path.join(self.doc_dir, f"{os.path.splitext(os.path.basename(self.document_path))[0]}_assets"),
            ]
            
            for location in search_locations:
                if os.path.exists(location):
                    for root, dirs, files in os.walk(location):
                        if filename in files:
                            found_path = os.path.join(root, filename)
                            rel_path = os.path.relpath(found_path, self.doc_dir).replace('\\', '/')
                            fixed_count += 1
                            return f"![{alt}]({rel_path})"
            
            return match.group(0)
        
        new_content = re.sub(pattern, fix_match, content)
        
        if fixed_count > 0:
            _atomic_text_replace(self.text_widget, "1.0", tk.END, new_content.rstrip())
            if hasattr(self.parent, 'current_tab') and self.parent.current_tab:
                self.parent.current_tab.is_modified = True
                self.parent._update_tab_title(self.parent.current_tab)
            if hasattr(self.parent, '_schedule_syntax_highlight'):
                self.parent._schedule_syntax_highlight()
            if hasattr(self.parent, '_refresh_active_visual_view'):
                self.parent._refresh_active_visual_view()
            messagebox.showinfo("Fixed", f"Fixed {fixed_count} broken image path(s).")
            self._load_images()
        else:
            messagebox.showinfo("No Fixes", "No broken paths could be automatically fixed.")
    
    def _open_assets_folder(self):
        """Open the assets folder in file explorer"""
        doc_name = os.path.splitext(os.path.basename(self.document_path))[0]
        assets_folder = os.path.join(self.doc_dir, f"{doc_name}_assets")
        
        if not os.path.exists(assets_folder):
            if messagebox.askyesno("Create Folder?", 
                                   f"Assets folder doesn't exist:\n{assets_folder}\n\nCreate it?"):
                os.makedirs(assets_folder)
            else:
                return
        
        # Open in file explorer (Windows)
        os.startfile(assets_folder)


class FindReplaceDialog(tk.Toplevel):
    """Advanced Find & Replace dialog with regex support"""
    
    def __init__(self, parent, text_widget):
        super().__init__(parent)
        self.text_widget = text_widget
        self.parent = parent
        self.title("Find & Replace")
        self.transient(parent)
        
        # Track state
        self.search_pos = "1.0"
        self.match_count = 0
        self.all_matches = []
        
        self._setup_ui()
        self._setup_bindings()
        _fit_and_center_dialog(self, parent, 520, 260)
        
        # Clear highlights when dialog closes
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        
        # Focus search entry
        self.search_entry.focus()
    
    def _on_close(self):
        """Handle dialog close - clear highlights"""
        self.clear_highlights()
        self.destroy()
    
    def _setup_ui(self):
        """Setup the dialog UI"""
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Search field
        search_frame = ttk.Frame(main_frame)
        search_frame.pack(fill=tk.X, pady=2)
        ttk.Label(search_frame, text="Find:", width=10).pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(search_frame, textvariable=self.search_var, width=40)
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        # Replace field
        replace_frame = ttk.Frame(main_frame)
        replace_frame.pack(fill=tk.X, pady=2)
        ttk.Label(replace_frame, text="Replace:", width=10).pack(side=tk.LEFT)
        self.replace_var = tk.StringVar()
        self.replace_entry = ttk.Entry(replace_frame, textvariable=self.replace_var, width=40)
        self.replace_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        # Options frame
        options_frame = ttk.Frame(main_frame)
        options_frame.pack(fill=tk.X, pady=10)
        
        self.case_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(options_frame, text="Match case", variable=self.case_var).pack(side=tk.LEFT, padx=5)
        
        self.regex_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(options_frame, text="Regex", variable=self.regex_var).pack(side=tk.LEFT, padx=5)
        
        self.whole_word_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(options_frame, text="Whole word", variable=self.whole_word_var).pack(side=tk.LEFT, padx=5)
        
        # Buttons frame
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(btn_frame, text="Find Next", command=self.find_next, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Find All", command=self.find_all, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Replace", command=self.replace, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Replace All", command=self.replace_all, width=12).pack(side=tk.LEFT, padx=2)
        
        # Second row of buttons
        btn_frame2 = ttk.Frame(main_frame)
        btn_frame2.pack(fill=tk.X, pady=2)
        
        ttk.Button(btn_frame2, text="Clear Highlights", command=self.clear_highlights, width=14).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame2, text="Close", command=self._on_close, width=12).pack(side=tk.RIGHT, padx=2)
        
        # Status label
        self.status_var = tk.StringVar(value="")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var, foreground="gray")
        self.status_label.pack(fill=tk.X, pady=5)
    
    def _setup_bindings(self):
        """Setup keyboard bindings"""
        self.search_entry.bind("<Return>", lambda e: self.find_next())
        self.replace_entry.bind("<Return>", lambda e: self.replace())
        self.bind("<Escape>", lambda e: self._on_close())
        self.bind("<F3>", lambda e: self.find_next())
        self.search_var.trace_add("write", lambda *args: self._on_search_change())
    
    def _on_search_change(self):
        """Reset search position when search text changes"""
        self.search_pos = "1.0"
        self.status_var.set("")
    
    def _get_search_pattern(self):
        """Build search pattern based on options"""
        pattern = self.search_var.get()
        if not pattern:
            return None
        
        if not self.regex_var.get():
            pattern = re.escape(pattern)
        
        if self.whole_word_var.get():
            pattern = r'\b' + pattern + r'\b'
        
        flags = 0 if self.case_var.get() else re.IGNORECASE
        
        try:
            return re.compile(pattern, flags)
        except re.error as e:
            self.status_var.set(f"Regex error: {e}")
            return None
    
    def find_next(self):
        """Find the next occurrence"""
        pattern = self._get_search_pattern()
        if not pattern:
            return
        
        # Clear previous highlight
        self.text_widget.tag_remove("search_current", "1.0", tk.END)
        
        # Get text from current position to end
        content = self.text_widget.get(self.search_pos, tk.END)
        match = pattern.search(content)
        
        if match:
            # Calculate absolute position
            start_idx = self.text_widget.index(f"{self.search_pos}+{match.start()}c")
            end_idx = self.text_widget.index(f"{self.search_pos}+{match.end()}c")
            
            # Highlight current match
            self.text_widget.tag_add("search_current", start_idx, end_idx)
            self.text_widget.tag_config("search_current", background="#ffff00", foreground="#000000")
            
            # Move cursor and scroll
            self.text_widget.mark_set(tk.INSERT, start_idx)
            self.text_widget.see(start_idx)
            
            # Update position for next search
            self.search_pos = end_idx
            self.status_var.set(f"Found at line {start_idx.split('.')[0]}")
        else:
            # Try from beginning
            if self.search_pos != "1.0":
                self.search_pos = "1.0"
                self.status_var.set("Wrapped to beginning...")
                self.find_next()
            else:
                self.status_var.set("No matches found")
    
    def find_all(self):
        """Find and highlight all occurrences"""
        pattern = self._get_search_pattern()
        if not pattern:
            return
        
        # Clear previous highlights
        self.text_widget.tag_remove("search", "1.0", tk.END)
        self.text_widget.tag_remove("search_current", "1.0", tk.END)
        
        # Search entire content
        content = self.text_widget.get("1.0", tk.END)
        self.all_matches = list(pattern.finditer(content))
        
        # Highlight all matches
        for match in self.all_matches:
            start_idx = f"1.0+{match.start()}c"
            end_idx = f"1.0+{match.end()}c"
            self.text_widget.tag_add("search", start_idx, end_idx)
        
        self.text_widget.tag_config("search", background="#90EE90")
        
        count = len(self.all_matches)
        self.status_var.set(f"Found {count} occurrence{'s' if count != 1 else ''}")
        self.match_count = count
    
    def replace(self):
        """Replace current occurrence"""
        # Check if there's a current selection matching search
        try:
            sel_start = self.text_widget.index(tk.SEL_FIRST)
            sel_end = self.text_widget.index(tk.SEL_LAST)
            selected = self.text_widget.get(sel_start, sel_end)
            
            pattern = self._get_search_pattern()
            if pattern and pattern.fullmatch(selected):
                # Replace the selection
                replacement = self.replace_var.get()
                if self.regex_var.get():
                    replacement = pattern.sub(replacement, selected)
                
                self.text_widget.delete(sel_start, sel_end)
                self.text_widget.insert(sel_start, replacement)
                self.status_var.set("Replaced")
        except tk.TclError:
            pass
        
        # Find next
        self.find_next()
    
    def replace_all(self):
        """Replace all occurrences"""
        pattern = self._get_search_pattern()
        if not pattern:
            return
        
        replacement = self.replace_var.get()
        content = self.text_widget.get("1.0", tk.END)
        
        # Count and replace
        new_content, count = pattern.subn(replacement, content)
        
        if count > 0:
            # Remember cursor position
            cursor_pos = self.text_widget.index(tk.INSERT)
            
            # Replace all content
            self.text_widget.delete("1.0", tk.END)
            self.text_widget.insert("1.0", new_content.rstrip('\n'))
            
            # Try to restore cursor
            try:
                self.text_widget.mark_set(tk.INSERT, cursor_pos)
            except:
                pass
            
            self.status_var.set(f"Replaced {count} occurrence{'s' if count != 1 else ''}")
        else:
            self.status_var.set("No matches found")
    
    def clear_highlights(self):
        """Clear all search highlights"""
        self.text_widget.tag_remove("search", "1.0", tk.END)
        self.text_widget.tag_remove("search_current", "1.0", tk.END)
        self.status_var.set("Highlights cleared")


class GoToLineDialog(tk.Toplevel):
    """Simple go-to-line dialog"""
    
    def __init__(self, parent, text_widget):
        super().__init__(parent)
        self.text_widget = text_widget
        self.title("Go to Line")
        self.transient(parent)
        
        # Get current line count
        self.max_line = int(text_widget.index('end-1c').split('.')[0])
        
        frame = ttk.Frame(self, padding=15)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text=f"Line number (1-{self.max_line}):").pack(anchor=tk.W)
        
        self.line_var = tk.StringVar()
        self.line_entry = ttk.Entry(frame, textvariable=self.line_var, width=20)
        self.line_entry.pack(fill=tk.X, pady=5)
        self.line_entry.focus()
        
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X)
        ttk.Button(btn_frame, text="Go", command=self.goto, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy, width=10).pack(side=tk.LEFT, padx=2)
        
        self.line_entry.bind("<Return>", lambda e: self.goto())
        self.bind("<Escape>", lambda e: self.destroy())
        _fit_and_center_dialog(self, parent, 300, 140)
    
    def goto(self):
        """Go to the specified line"""
        try:
            line = int(self.line_var.get())
            if 1 <= line <= self.max_line:
                self.text_widget.mark_set(tk.INSERT, f"{line}.0")
                self.text_widget.see(f"{line}.0")
                self.destroy()
            else:
                messagebox.showwarning("Invalid Line", f"Line must be between 1 and {self.max_line}")
        except ValueError:
            messagebox.showwarning("Invalid Input", "Please enter a valid line number")


class ProgressDialog(tk.Toplevel):
    """Progress dialog for long operations"""
    
    def __init__(self, parent, title="Loading...", message="Please wait..."):
        super().__init__(parent)
        self.title(title)
        self.geometry("350x120")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        
        # Prevent closing
        self.protocol("WM_DELETE_WINDOW", lambda: None)
        
        frame = ttk.Frame(self, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        
        self.message_var = tk.StringVar(value=message)
        ttk.Label(frame, textvariable=self.message_var).pack(pady=5)
        
        self.progress = ttk.Progressbar(frame, mode='determinate', length=300)
        self.progress.pack(pady=10)
        
        self.detail_var = tk.StringVar(value="")
        ttk.Label(frame, textvariable=self.detail_var, foreground="gray").pack()
        
        # Center on parent
        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - self.winfo_width()) // 2
        y = parent.winfo_y() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")
    
    def update_progress(self, value, message=None, detail=None):
        """Update progress bar and messages"""
        self.progress['value'] = value
        if message:
            self.message_var.set(message)
        if detail:
            self.detail_var.set(detail)
        self.update()


class FindDialog(tk.Toplevel):
    """Find dialog for searching text"""
    
    def __init__(self, parent, text_widget):
        super().__init__(parent)
        self.text_widget = text_widget
        self.title("Find")
        
        # Search field
        frame = ttk.Frame(self, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="Find:").grid(row=0, column=0, padx=5, pady=5)
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(frame, textvariable=self.search_var, width=30)
        self.search_entry.grid(row=0, column=1, padx=5, pady=5)
        self.search_entry.focus()
        
        # Buttons
        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=1, column=0, columnspan=2, pady=10)
        
        ttk.Button(btn_frame, text="Find Next", command=self.find_next).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Close", command=self._on_close).pack(side=tk.LEFT, padx=5)
        
        # Bind Enter and Escape keys
        self.search_entry.bind("<Return>", lambda e: self.find_next())
        self.bind("<Escape>", lambda e: self._on_close())
        _fit_and_center_dialog(self, parent, 380, 140)
        
        # Clear highlights when dialog closes
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        
        # Track search position
        self.search_pos = "1.0"
    
    def _on_close(self):
        """Handle dialog close - clear highlights"""
        self.text_widget.tag_remove("search", "1.0", tk.END)
        self.destroy()
    
    def find_next(self):
        """Find the next occurrence"""
        search_text = self.search_var.get()
        if not search_text:
            return
        
        # Remove previous highlight
        self.text_widget.tag_remove("search", "1.0", tk.END)
        
        # Search from current position
        pos = self.text_widget.search(search_text, self.search_pos, tk.END, nocase=True)
        
        if pos:
            # Highlight found text
            end_pos = f"{pos}+{len(search_text)}c"
            self.text_widget.tag_add("search", pos, end_pos)
            self.text_widget.tag_config("search", background="yellow")
            
            # Move cursor and scroll to position
            self.text_widget.mark_set(tk.INSERT, pos)
            self.text_widget.see(pos)
            
            # Update search position for next search
            self.search_pos = end_pos
        else:
            # Wrap around to beginning
            self.search_pos = "1.0"
            messagebox.showinfo("Find", "Reached end of document. Search will continue from beginning.")


class InsertTableDialog(tk.Toplevel):
    """Dialog for inserting a formatted Markdown table with rows, columns, header, and alignment."""

    def __init__(self, parent, text_widget, on_inserted=None):
        super().__init__(parent)
        self.parent = parent
        self.text_widget = text_widget
        self.on_inserted = on_inserted

        self.title("Insert Markdown Table")
        self.transient(parent)
        self.grab_set()

        self._setup_ui()
        _fit_and_center_dialog(self, parent, 400, 300)

        self.bind("<Return>", lambda e: self._insert())
        self.bind("<Escape>", lambda e: self.destroy())

    def _setup_ui(self):
        frame = ttk.Frame(self, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Configure Table Dimensions", font=(SANS_FONT, 10, "bold")).pack(anchor=tk.W, pady=(0, 10))

        grid = ttk.Frame(frame)
        grid.pack(fill=tk.X, pady=4)

        ttk.Label(grid, text="Columns:", width=16).grid(row=0, column=0, sticky=tk.W, pady=4)
        self.cols_var = tk.IntVar(value=3)
        cols_spin = ttk.Spinbox(grid, from_=1, to=12, textvariable=self.cols_var, width=8)
        cols_spin.grid(row=0, column=1, sticky=tk.W, pady=4)

        ttk.Label(grid, text="Data Rows:", width=16).grid(row=1, column=0, sticky=tk.W, pady=4)
        self.rows_var = tk.IntVar(value=3)
        rows_spin = ttk.Spinbox(grid, from_=1, to=50, textvariable=self.rows_var, width=8)
        rows_spin.grid(row=1, column=1, sticky=tk.W, pady=4)

        ttk.Label(grid, text="Column Alignment:", width=16).grid(row=2, column=0, sticky=tk.W, pady=4)
        self.align_var = tk.StringVar(value="Left")
        align_combo = ttk.Combobox(grid, textvariable=self.align_var, values=["Left", "Center", "Right"], state="readonly", width=10)
        align_combo.grid(row=2, column=1, sticky=tk.W, pady=4)

        self.header_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Include Header Row", variable=self.header_var).pack(anchor=tk.W, pady=(8, 4))

        ttk.Label(frame, text="Tip: Use Tab and Shift+Tab inside tables to jump cells and auto-align.",
                  font=(SANS_FONT, 8), foreground="#666666").pack(anchor=tk.W, pady=(2, 10))

        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Button(btn_frame, text="Insert Table", command=self._insert, width=14).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_frame, text="Cancel", command=self.destroy, width=10).pack(side=tk.RIGHT)

        cols_spin.focus_set()

    def _insert(self):
        try:
            cols = max(1, min(12, int(self.cols_var.get())))
        except (ValueError, tk.TclError):
            cols = 3
        try:
            rows = max(1, min(50, int(self.rows_var.get())))
        except (ValueError, tk.TclError):
            rows = 3

        include_header = bool(self.header_var.get())
        align = self.align_var.get()

        col_width = 10
        if align == "Center":
            sep_cell = ":" + "-" * (col_width - 2) + ":"
        elif align == "Right":
            sep_cell = "-" * (col_width - 1) + ":"
        else:
            sep_cell = ":" + "-" * (col_width - 1)

        lines = []
        if include_header:
            headers = [f"Header {c+1}".ljust(col_width) for c in range(cols)]
            lines.append("| " + " | ".join(headers) + " |")
        else:
            blank_top = [" " * col_width for _ in range(cols)]
            lines.append("| " + " | ".join(blank_top) + " |")

        seps = [sep_cell for _ in range(cols)]
        lines.append("| " + " | ".join(seps) + " |")

        data_row_count = rows if include_header else max(0, rows - 1)
        for _ in range(data_row_count):
            cells = [" " * col_width for _ in range(cols)]
            lines.append("| " + " | ".join(cells) + " |")

        table_md = "\n" + "\n".join(lines) + "\n\n"
        insert_idx = self.text_widget.index(tk.INSERT)
        self.text_widget.insert(insert_idx, table_md)

        # Place cursor inside the first cell
        first_cell_start = f"{insert_idx}+1l linestart+2c"
        first_cell_end = f"{first_cell_start}+{col_width if not include_header else len('Header 1')}c"
        try:
            self.text_widget.mark_set(tk.INSERT, first_cell_start)
            if include_header:
                self.text_widget.tag_remove(tk.SEL, "1.0", tk.END)
                self.text_widget.tag_add(tk.SEL, first_cell_start, first_cell_end)
            self.text_widget.see(first_cell_start)
            self.text_widget.focus_set()
        except tk.TclError:
            pass

        if self.on_inserted:
            self.on_inserted()
        self.destroy()


class MathSymbolDialog(tk.Toplevel):
    """Non-modal palette for inserting Unicode mathematical symbols, Greek letters, and LaTeX templates."""

    CATEGORIES = {
        "Greek": [
            ("α", "alpha"), ("β", "beta"), ("γ", "gamma"), ("δ", "delta"),
            ("ε", "epsilon"), ("ζ", "zeta"), ("η", "eta"), ("θ", "theta"),
            ("ι", "iota"), ("κ", "kappa"), ("λ", "lambda"), ("μ", "mu"),
            ("ν", "nu"), ("ξ", "xi"), ("π", "pi"), ("ρ", "rho"),
            ("σ", "sigma"), ("τ", "tau"), ("υ", "upsilon"), ("φ", "phi"),
            ("χ", "chi"), ("ψ", "psi"), ("ω", "omega"), ("Γ", "Gamma"),
            ("Δ", "Delta"), ("Θ", "Theta"), ("Λ", "Lambda"), ("Ξ", "Xi"),
            ("Π", "Pi"), ("Σ", "Sigma"), ("Φ", "Phi"), ("Ψ", "Psi"), ("Ω", "Omega")
        ],
        "Operators": [
            ("±", "Plus-minus"), ("∓", "Minus-plus"), ("×", "Multiply"), ("÷", "Divide"),
            ("√", "Square root"), ("∛", "Cube root"), ("∞", "Infinity"), ("∂", "Partial derivative"),
            ("∇", "Nabla / Del"), ("∑", "Summation"), ("∏", "Product"), ("∫", "Integral"),
            ("∬", "Double integral"), ("∮", "Contour integral"), ("≈", "Approximately equal"), ("≠", "Not equal"),
            ("≡", "Identical to"), ("≤", "Less than or equal"), ("≥", "Greater than or equal"), ("≪", "Much less than"),
            ("≫", "Much greater than"), ("∝", "Proportional to"), ("∠", "Angle"), ("°", "Degree"),
            ("′", "Prime"), ("″", "Double prime"), ("‰", "Per mille"), ("⋅", "Dot operator")
        ],
        "Sets & Logic": [
            ("∈", "Element of"), ("∉", "Not element of"), ("∋", "Contains"), ("⊂", "Subset"),
            ("⊃", "Superset"), ("⊆", "Subset or equal"), ("⊇", "Superset or equal"), ("∪", "Union"),
            ("∩", "Intersection"), ("∅", "Empty set"), ("∀", "For all"), ("∃", "There exists"),
            ("∄", "Does not exist"), ("¬", "Logical NOT"), ("∧", "Logical AND"), ("∨", "Logical OR"),
            ("⊕", "XOR / Direct sum"), ("⇒", "Implies"), ("⇔", "If and only if"), ("→", "Right arrow"),
            ("←", "Left arrow"), ("↔", "Left-right arrow"), ("↦", "Maps to"), ("∴", "Therefore"),
            ("∵", "Because"), ("ℕ", "Natural numbers"), ("ℤ", "Integers"), ("ℝ", "Real numbers")
        ],
        "Sub & Super": [
            ("⁰", "^0"), ("¹", "^1"), ("²", "^2"), ("³", "^3"), ("⁴", "^4"),
            ("⁵", "^5"), ("⁶", "^6"), ("⁷", "^7"), ("⁸", "^8"), ("⁹", "^9"),
            ("⁺", "^+"), ("⁻", "^-"), ("⁼", "^="), ("⁽", "^("), ("⁾", "^)"),
            ("ⁿ", "^n"), ("ⁱ", "^i"), ("₀", "_0"), ("₁", "_1"), ("₂", "_2"),
            ("₃", "_3"), ("₄", "_4"), ("₅", "_5"), ("₆", "_6"), ("₇", "_7"),
            ("₈", "_8"), ("₉", "_9"), ("₊", "_+"), ("₋", "_-"), ("₌", "_="),
            ("ᵢ", "_i"), ("ⱼ", "_j"), ("ₖ", "_k"), ("ₙ", "_n")
        ],
    }

    LATEX_TEMPLATES = [
        ("Inline $...$", "$", "$", "Wrap inline math $...$"),
        ("Block $$...$$", "\n$$\n", "\n$$\n", "Insert display math block $$...$$"),
        ("\\frac{a}{b}", "\\frac{", "}{b}", "LaTeX fraction"),
        ("\\sqrt{x}", "\\sqrt{", "}", "LaTeX square root"),
        ("\\sum_{i=1}^{n}", "\\sum_{i=1}^{n} ", "", "LaTeX summation"),
        ("\\int_{a}^{b}", "\\int_{a}^{b} ", "", "LaTeX integral"),
    ]

    def __init__(self, notepad: MarkdownNotepad):
        super().__init__(notepad)
        self.notepad = notepad
        self.title("Math & Symbol Palette")
        self.transient(notepad)

        self._setup_ui()
        _fit_and_center_dialog(self, notepad, 480, 360)
        self.bind("<Escape>", lambda e: self.destroy())

    def _setup_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        nb = ttk.Notebook(main)
        nb.pack(fill=tk.BOTH, expand=True)

        for cat_name, symbols in self.CATEGORIES.items():
            page = ttk.Frame(nb, padding=6)
            nb.add(page, text=cat_name)
            cols = 7
            for idx, (sym, desc) in enumerate(symbols):
                r, c = divmod(idx, cols)
                btn = ttk.Button(
                    page, text=sym, width=4,
                    command=lambda s=sym: self._insert_symbol(s)
                )
                btn.grid(row=r, column=c, padx=2, pady=2, sticky="nsew")
                ToolTip(btn, f"{sym} — {desc}")

        # LaTeX templates tab
        latex_page = ttk.Frame(nb, padding=8)
        nb.add(latex_page, text="LaTeX Math")
        ttk.Label(
            latex_page,
            text="Insert LaTeX math (rendered with Unicode symbols in Visual Mode):",
            font=(SANS_FONT, 8), foreground="#555555"
        ).pack(anchor=tk.W, pady=(0, 6))
        t_grid = ttk.Frame(latex_page)
        t_grid.pack(fill=tk.BOTH, expand=True)
        for idx, (label, pfx, sfx, tip) in enumerate(self.LATEX_TEMPLATES):
            r, c = divmod(idx, 2)
            btn = ttk.Button(
                t_grid, text=label, width=18,
                command=lambda p=pfx, s=sfx: self._insert_template(p, s)
            )
            btn.grid(row=r, column=c, padx=4, pady=4, sticky="ew")
            ToolTip(btn, tip)

        footer = ttk.Frame(main)
        footer.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(footer, text="Click any symbol to insert at cursor", font=(SANS_FONT, 8), foreground="gray").pack(side=tk.LEFT)
        ttk.Button(footer, text="Close", command=self.destroy, width=8).pack(side=tk.RIGHT)

    def _insert_symbol(self, sym: str):
        tab = self.notepad.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') == 'spreadsheet' or not hasattr(tab, 'source_editor'):
            return
        editor = tab.source_editor
        editor.insert(tk.INSERT, sym)
        tab.is_modified = True
        self.notepad._update_tab_title(tab)
        self.notepad._schedule_syntax_highlight()
        self.notepad._refresh_active_visual_view()
        editor.focus_set()

    def _insert_template(self, prefix: str, suffix: str):
        tab = self.notepad.current_tab
        if not tab or getattr(tab, 'tab_type', 'document') == 'spreadsheet' or not hasattr(tab, 'source_editor'):
            return
        if suffix:
            self.notepad._insert_format(prefix, suffix)
        else:
            self.notepad._insert_text(prefix)
        tab.source_editor.focus_set()


class SnapshotDialog(tk.Toplevel):
    """
    Dialog for creating, previewing, comparing (via DiffPanel), and restoring
    named document snapshots (Git-like version checkpoints).
    """

    def __init__(self, notepad: 'MarkdownNotepad', tab: 'DocumentTab'):
        super().__init__(notepad)
        self.notepad = notepad
        self.tab = tab
        if not hasattr(self.tab, 'snapshots') or self.tab.snapshots is None:
            self.tab.snapshots = []

        self.title(f"Document Snapshots — {self.tab.get_display_name()}")
        self.geometry("760x520")
        self.minsize(600, 380)
        self.transient(notepad)

        self._setup_ui()
        self._refresh_list()

        # Center on parent
        self.update_idletasks()
        x = notepad.winfo_rootx() + (notepad.winfo_width() - self.winfo_width()) // 2
        y = notepad.winfo_rooty() + (notepad.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{max(0, x)}+{max(0, y)}")
        self.bind("<Escape>", lambda e: self.destroy())
        self.name_entry.focus_set()

    def _setup_ui(self):
        main = ttk.Frame(self, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # Create new snapshot bar
        top_bar = ttk.LabelFrame(main, text="Create New Checkpoint Snapshot", padding=(8, 6))
        top_bar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(top_bar, text="Checkpoint Label:", font=(SANS_FONT, 9)).pack(side=tk.LEFT, padx=(0, 6))
        self.name_var = tk.StringVar()
        self.name_entry = ttk.Entry(top_bar, textvariable=self.name_var, font=(SANS_FONT, 9))
        self.name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.name_entry.bind("<Return>", lambda e: self._on_create())

        ttk.Button(
            top_bar, text="\u2795 Save Snapshot", command=self._on_create
        ).pack(side=tk.RIGHT)

        # Paned window: snapshot list on top, content preview on bottom
        paned = ttk.PanedWindow(main, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        list_frame = ttk.LabelFrame(paned, text="Saved Snapshots (Newest at Bottom)", padding=4)
        paned.add(list_frame, weight=1)

        cols = ("idx", "name", "timestamp", "words", "delta")
        self.tree = ttk.Treeview(list_frame, columns=cols, show="headings", selectmode="browse", height=7)
        self.tree.heading("idx", text="#")
        self.tree.heading("name", text="Checkpoint Name")
        self.tree.heading("timestamp", text="Timestamp")
        self.tree.heading("words", text="Words")
        self.tree.heading("delta", text="Delta vs Current")

        self.tree.column("idx", width=40, anchor="center", stretch=False)
        self.tree.column("name", width=260, anchor="w")
        self.tree.column("timestamp", width=155, anchor="center", stretch=False)
        self.tree.column("words", width=75, anchor="e", stretch=False)
        self.tree.column("delta", width=120, anchor="center", stretch=False)

        vbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.bind("<Double-1>", lambda e: self._on_compare())

        preview_frame = ttk.LabelFrame(paned, text="Snapshot Content Preview", padding=4)
        paned.add(preview_frame, weight=1)

        bg = self.notepad.theme.get('source_bg', '#ffffff')
        fg = self.notepad.theme.get('source_fg', '#1a1a1a')
        self.preview_text = scrolledtext.ScrolledText(
            preview_frame, wrap=tk.WORD, font=(MONO_FONT, 9),
            bg=bg, fg=fg, state=tk.DISABLED, relief=tk.FLAT, padx=6, pady=4, height=8
        )
        self.preview_text.pack(fill=tk.BOTH, expand=True)

        # Action buttons
        btn_bar = ttk.Frame(main)
        btn_bar.pack(fill=tk.X)

        self.compare_btn = ttk.Button(
            btn_bar, text="\u21c4 Compare & Review in Diff Panel",
            command=self._on_compare, state=tk.DISABLED
        )
        self.compare_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.restore_btn = ttk.Button(
            btn_bar, text="\u23ea Restore Snapshot",
            command=self._on_restore, state=tk.DISABLED
        )
        self.restore_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.delete_btn = ttk.Button(
            btn_bar, text="\U0001f5d1 Delete",
            command=self._on_delete, state=tk.DISABLED
        )
        self.delete_btn.pack(side=tk.LEFT)

        ttk.Button(btn_bar, text="Close", command=self.destroy, width=9).pack(side=tk.RIGHT)

    def _refresh_list(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        curr_content = self.tab.get_content()
        curr_words = len(curr_content.split()) if curr_content.strip() else 0

        for idx, snap in enumerate(self.tab.snapshots):
            snap_words = snap.get('word_count', len(snap.get('content', '').split()))
            diff_w = snap_words - curr_words
            if snap.get('content', '') == curr_content:
                delta_str = "Identical"
            elif diff_w > 0:
                delta_str = f"+{diff_w} words"
            elif diff_w < 0:
                delta_str = f"{diff_w} words"
            else:
                delta_str = "Modified (0w net)"

            self.tree.insert(
                "", tk.END, iid=str(idx),
                values=(idx + 1, snap.get('name', f"Checkpoint #{idx + 1}"),
                        snap.get('timestamp', ''), snap_words, delta_str)
            )

        children = self.tree.get_children()
        if children:
            last_id = children[-1]
            self.tree.selection_set(last_id)
            self.tree.see(last_id)
            self._on_select()
        else:
            self._clear_preview()

    def _clear_preview(self):
        self.preview_text.config(state=tk.NORMAL)
        self.preview_text.delete('1.0', tk.END)
        self.preview_text.config(state=tk.DISABLED)
        self.compare_btn.config(state=tk.DISABLED)
        self.restore_btn.config(state=tk.DISABLED)
        self.delete_btn.config(state=tk.DISABLED)

    def _get_selected_index(self) -> Optional[int]:
        sel = self.tree.selection()
        if not sel:
            return None
        try:
            idx = int(sel[0])
            if 0 <= idx < len(self.tab.snapshots):
                return idx
        except ValueError:
            pass
        return None

    def _on_select(self, event=None):
        idx = self._get_selected_index()
        if idx is None:
            self._clear_preview()
            return
        snap = self.tab.snapshots[idx]
        self.preview_text.config(state=tk.NORMAL)
        self.preview_text.delete('1.0', tk.END)
        content_to_show = snap.get('content', '')
        if getattr(self.tab, 'tab_type', 'document') == 'spreadsheet' and content_to_show.strip().startswith('{'):
            try:
                data = json.loads(content_to_show)
                cells = data.get("cells", {})
                preview_lines = [f"Spreadsheet Snapshot: {len(cells)} cells populated\n"]
                for k, v in list(cells.items())[:35]:
                    r, c = map(int, k.split(','))
                    ref = cell_to_ref(r, c) if SPREADSHEET_AVAILABLE else f"R{r+1}C{c+1}"
                    preview_lines.append(f"{ref}: {v}")
                if len(cells) > 35:
                    preview_lines.append(f"... ({len(cells) - 35} more cells)")
                content_to_show = "\n".join(preview_lines)
            except Exception:
                pass
        self.preview_text.insert('1.0', content_to_show)
        self.preview_text.config(state=tk.DISABLED)
        self.compare_btn.config(state=tk.NORMAL if getattr(self.tab, 'tab_type', 'document') != 'spreadsheet' else tk.DISABLED)
        self.restore_btn.config(state=tk.NORMAL)
        self.delete_btn.config(state=tk.NORMAL)

    def _on_create(self):
        label = self.name_var.get().strip()
        self.notepad.create_quick_snapshot(label if label else None, tab=self.tab)
        self.name_var.set("")
        self._refresh_list()

    def _on_compare(self):
        """Open DiffPanel comparing current document (Original) with the selected snapshot (Suggested)."""
        idx = self._get_selected_index()
        if idx is None or not DIFF_PANEL_AVAILABLE:
            return
        if getattr(self.tab, 'tab_type', 'document') == 'spreadsheet':
            messagebox.showinfo("Comparison Unavailable", "Side-by-side text diff is available for Markdown documents.", parent=self)
            return
        snap = self.tab.snapshots[idx]
        snap_name = snap.get('name', f"Checkpoint #{idx + 1}")
        current_text = self.tab.get_content()
        snap_text = snap.get('content', '')

        panel = DiffPanel(
            self.notepad,
            original_text=current_text,
            start_index="1.0",
            end_index=tk.END,
            action_name=f"Snapshot Comparison: {snap_name}",
            on_accept=lambda rep, s, e, orig, mode="full", t=self.tab: self.notepad._apply_diff(rep, s, e, orig, mode, target_tab=t),
            theme=self.notepad.theme,
            default_apply_mode="full",
        )
        panel.set_suggestion(snap_text)

    def _on_restore(self):
        """Restore the selected snapshot after creating an automatic safety backup checkpoint."""
        idx = self._get_selected_index()
        if idx is None:
            return
        snap = self.tab.snapshots[idx]
        snap_name = snap.get('name', f"Checkpoint #{idx + 1}")
        snap_text = snap.get('content', '')
        current_text = self.tab.get_content()

        if snap_text == current_text:
            messagebox.showinfo("Snapshot Identical", "The document already matches this snapshot.", parent=self)
            return

        if not messagebox.askyesno(
            "Restore Snapshot",
            f"Restore document to '{snap_name}'?\n\n"
            "An automatic backup snapshot of your current text will be saved first.",
            parent=self
        ):
            return

        self.notepad.create_quick_snapshot(f"Auto-backup before restoring '{snap_name}'", tab=self.tab)
        if getattr(self.tab, 'tab_type', 'document') == 'spreadsheet':
            self.tab.set_content(snap_text)
            self.tab.is_modified = True
            self.notepad._update_tab_title(self.tab)
        else:
            self.notepad._apply_diff(snap_text, "1.0", tk.END, current_text, apply_mode="full", target_tab=self.tab)
        self._refresh_list()
        self.notepad._set_status(f"Restored snapshot: '{snap_name}'")

    def _on_delete(self):
        idx = self._get_selected_index()
        if idx is None:
            return
        snap = self.tab.snapshots[idx]
        snap_name = snap.get('name', f"Checkpoint #{idx + 1}")
        if not messagebox.askyesno("Delete Snapshot", f"Delete snapshot '{snap_name}'?", parent=self):
            return
        del self.tab.snapshots[idx]
        if self.notepad.session_manager and self.notepad.session_manager.is_caching_enabled():
            self.notepad._save_session()
        self._refresh_list()


def main():
    """Main entry point"""
    if os.name == 'nt':
        # Crisp text on scaled displays
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    app = MarkdownNotepad()
    import sys
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            if os.path.exists(arg):
                app.open_file(arg)
    app.mainloop()


if __name__ == "__main__":
    main()
