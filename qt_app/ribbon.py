"""Microsoft Word-style tabbed Ribbon toolbar for the PySide6 + TipTap shell."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QColorDialog,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

try:
    from qt_app.theme import THEME_PALETTES
except ImportError:
    from .theme import THEME_PALETTES


_COMMON_WORD_FONTS = [
    "Calibri",
    "Segoe UI",
    "Arial",
    "Times New Roman",
    "Georgia",
    "Cambria",
    "Garamond",
    "Verdana",
    "Trebuchet MS",
    "Consolas",
    "Courier New",
]

_FONT_SIZES = ["8", "9", "10", "11", "12", "14", "16", "18", "20", "24", "28", "36", "48"]
_LINE_SPACINGS = ["1.0", "1.15", "1.5", "2.0"]
_ZOOM_LEVELS = ["50%", "75%", "90%", "100%", "110%", "125%", "150%", "175%", "200%"]

_HIGHLIGHT_SWATCHES = [
    ("Yellow", "#fef08a"),
    ("Lime", "#bbf7d0"),
    ("Cyan", "#a5f3fc"),
    ("Pink", "#fbcfe8"),
    ("Lavender", "#ddd6fe"),
    ("Peach", "#fed7aa"),
]

_TABLE_STYLES = (
    ("Modern Styled", "modern"),
    ("APA (Academic)", "apa"),
    ("Standard Word Grid", "word-grid"),
    ("Banded / Striped", "striped"),
    ("Theme Accent Header", "accent-header"),
)


def _color_swatch_icon(hex_color: str, size: int = 14) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QColor("#64748b"))
    painter.setBrush(QColor(hex_color))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 2, 2)
    painter.end()
    return QIcon(pix)


_QA_READ_TOOLTIP = (
    "Read Selection Aloud — click to read selected text, or click arrow for Document / AI Reply / Properties"
)


class _TableGridPicker(QWidget):
    """Interactive 8x8 grid selector embedded inside a QMenu for Insert Table."""

    tableSelected = Signal(int, int)

    def __init__(self, max_rows: int = 8, max_cols: int = 8, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._max_rows = max_rows
        self._max_cols = max_cols
        self._hover_r = 3
        self._hover_c = 3
        self._accent = "#5b21b6"
        self._accent_border = "#4c1d95"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self._label = QLabel("3 x 3 Table", self)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._label)

        grid_host = QWidget(self)
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)

        self._cells: list[list[QToolButton]] = []
        for r in range(1, max_rows + 1):
            row_btns: list[QToolButton] = []
            for c in range(1, max_cols + 1):
                btn = QToolButton(grid_host)
                btn.setFixedSize(18, 18)
                btn.setMouseTracking(True)
                btn.setToolTip(f"{r} x {c} Table")
                btn.installEventFilter(self)
                btn.setProperty("grid_rc", (r, c))
                btn.clicked.connect(lambda _chk=False, rr=r, cc=c: self._pick(rr, cc))
                grid.addWidget(btn, r - 1, c - 1)
                row_btns.append(btn)
            self._cells.append(row_btns)

        layout.addWidget(grid_host)
        self._refresh_highlight(3, 3)

    def eventFilter(self, watched: Any, event: Any) -> bool:
        if event.type() == event.Type.Enter and isinstance(watched, QToolButton):
            rc = watched.property("grid_rc")
            if rc:
                self._refresh_highlight(rc[0], rc[1])
        return super().eventFilter(watched, event)

    def set_accent(self, accent_hex: str) -> None:
        """Update grid picker highlight accent color to match the active theme."""
        cleaned = (accent_hex or "").strip()
        if not cleaned:
            return
        col = QColor(cleaned)
        if not col.isValid():
            return
        self._accent = col.name()
        self._accent_border = col.darker(125).name()
        self._refresh_highlight(self._hover_r, self._hover_c)

    def _refresh_highlight(self, rows: int, cols: int) -> None:
        self._hover_r = rows
        self._hover_c = cols
        self._label.setText(f"{rows} x {cols} Table")
        for r_idx, row_btns in enumerate(self._cells, start=1):
            for c_idx, btn in enumerate(row_btns, start=1):
                active = r_idx <= rows and c_idx <= cols
                if active:
                    btn.setStyleSheet(
                        f"QToolButton {{ background-color: {self._accent}; "
                        f"border: 1px solid {self._accent_border}; border-radius: 2px; }}"
                    )
                else:
                    btn.setStyleSheet(
                        "QToolButton { background-color: rgba(148, 163, 184, 0.18); "
                        "border: 1px solid rgba(148, 163, 184, 0.45); border-radius: 2px; }"
                    )

    def _pick(self, rows: int, cols: int) -> None:
        self.tableSelected.emit(rows, cols)


class _RibbonGroup(QWidget):
    """Labeled vertical group box inside a Ribbon tab with bottom caption and right divider."""

    def __init__(self, title: str, parent: Optional[QWidget] = None, show_divider: bool = True):
        super().__init__(parent)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(1, 2, 1, 2)
        outer.setSpacing(2)

        col = QVBoxLayout()
        col.setContentsMargins(4, 2, 4, 2)
        col.setSpacing(4)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(4)
        col.addWidget(self.body, 1)

        caption = QLabel(title, self)
        caption.setObjectName("RibbonGroupCaption")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addWidget(caption)

        outer.addLayout(col)

        if show_divider:
            div = QFrame(self)
            div.setFrameShape(QFrame.Shape.VLine)
            div.setFrameShadow(QFrame.Shadow.Plain)
            div.setStyleSheet("color: rgba(148, 163, 184, 0.35);")
            outer.addWidget(div)


class WordRibbon(QWidget):
    """Microsoft Word-style tabbed Ribbon with Quick Access bar and live state sync."""

    commandTriggered = Signal(str, object)
    actionTriggered = Signal(str, object)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("RibbonHost")
        self._collapsed = False
        self._current_font_color = "#dc2626"
        self._current_highlight_color = "#fef08a"
        self._expanded_tab_height = 136

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._quick_bar = self._build_quick_access_bar()
        root.addWidget(self._quick_bar)

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.tabs.tabBarClicked.connect(self._on_tab_bar_clicked)

        # Right-side collapse toggle button in tab corner
        self._collapse_btn = QToolButton(self.tabs)
        self._collapse_btn.setText("▲")
        self._collapse_btn.setToolTip("Collapse / Expand Ribbon")
        self._collapse_btn.setCheckable(True)
        self._collapse_btn.clicked.connect(self.toggle_collapsed)
        self.tabs.setCornerWidget(self._collapse_btn, Qt.Corner.TopRightCorner)

        self._build_home_tab()
        self._build_insert_tab()
        self._build_layout_tab()
        self._build_review_tab()
        self._build_view_tab()
        self._build_ai_dictation_tab()

        self.tabs.setFixedHeight(self._expanded_tab_height)
        root.addWidget(self.tabs)

    # ------------------------------------------------------------------ Helpers

    def _make_btn(
        self,
        text: str,
        tooltip: str = "",
        checkable: bool = False,
        bold: bool = False,
        italic: bool = False,
        underline: bool = False,
        strike: bool = False,
        shortcut: str = "",
        min_width: int = 0,
    ) -> QToolButton:
        btn = QToolButton(self)
        btn.setText(text)
        btn.setCheckable(checkable)
        btn.setAutoRaise(False)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setMinimumHeight(24)
        if tooltip:
            if shortcut and f"({shortcut})" not in tooltip:
                btn.setToolTip(f"{tooltip} ({shortcut})")
            else:
                btn.setToolTip(tooltip)
        if min_width > 0:
            btn.setMinimumWidth(min_width)
        font = btn.font()
        font.setBold(bold)
        font.setItalic(italic)
        font.setUnderline(underline)
        font.setStrikeOut(strike)
        btn.setFont(font)
        return btn

    def _wrap_tab_page(self) -> tuple[QWidget, QHBoxLayout]:
        page = QWidget(self.tabs)
        layout = QHBoxLayout(page)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(2)
        return page, layout

    def _make_section_break_btn(self) -> QToolButton:
        btn = self._make_btn(
            "▭ Section Break ▾",
            "Insert Next-Page Section Break — starts a new section with Portrait or Landscape orientation",
        )
        btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(btn)
        menu.setToolTipsVisible(True)
        menu.addAction(
            "Next Page (Portrait)",
            lambda: self.actionTriggered.emit("insert_section_break", "portrait"),
        )
        menu.addAction(
            "Next Page (Landscape)",
            lambda: self.actionTriggered.emit("insert_section_break", "landscape"),
        )
        btn.setMenu(menu)
        return btn

    # ------------------------------------------------------------------ Quick Access Bar

    def _build_quick_access_bar(self) -> QWidget:
        bar = QWidget(self)
        bar.setObjectName("QuickAccessBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(4)

        btn_new = self._make_btn("New Doc", "New Document (Ctrl+N)", shortcut="Ctrl+N")
        btn_new.clicked.connect(lambda: self.actionTriggered.emit("new_doc", None))
        lay.addWidget(btn_new)

        btn_sheet = self._make_btn("New Sheet", "New Spreadsheet Tab", shortcut="Ctrl+Shift+N")
        btn_sheet.clicked.connect(lambda: self.actionTriggered.emit("new_sheet", None))
        lay.addWidget(btn_sheet)

        btn_open = self._make_btn("Open", "Open File (Ctrl+O)", shortcut="Ctrl+O")
        btn_open.clicked.connect(lambda: self.actionTriggered.emit("open", None))
        lay.addWidget(btn_open)

        btn_save = self._make_btn("Save", "Save Document (Ctrl+S)", shortcut="Ctrl+S")
        btn_save.clicked.connect(lambda: self.actionTriggered.emit("save", None))
        lay.addWidget(btn_save)

        btn_export = self._make_btn("Save As / Export ▾", "Save As DOCX/MD or Export PDF/HTML")
        btn_export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        export_menu = QMenu(btn_export)
        export_menu.setToolTipsVisible(True)
        export_menu.addAction("Save As Word (.docx)...", lambda: self.actionTriggered.emit("save_as_docx", None))
        export_menu.addAction("Save As Markdown (.md)...", lambda: self.actionTriggered.emit("save_as_md", None))
        export_menu.addSeparator()
        export_menu.addAction("Export PDF...", lambda: self.actionTriggered.emit("export_pdf", None))
        export_menu.addAction("Export HTML...", lambda: self.actionTriggered.emit("export_html", None))
        btn_export.setMenu(export_menu)
        lay.addWidget(btn_export)

        sep = QFrame(bar)
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: rgba(148, 163, 184, 0.4);")
        lay.addWidget(sep)

        self._qa_undo_btn = self._make_btn("↶ Undo", "Undo", shortcut="Ctrl+Z")
        self._qa_undo_btn.clicked.connect(lambda: self.commandTriggered.emit("undo", None))
        lay.addWidget(self._qa_undo_btn)

        self._qa_redo_btn = self._make_btn("↷ Redo", "Redo", shortcut="Ctrl+Y")
        self._qa_redo_btn.clicked.connect(lambda: self.commandTriggered.emit("redo", None))
        lay.addWidget(self._qa_redo_btn)

        lay.addStretch(1)

        self._qa_ai_btn = self._make_btn("💬 AI Chat", "Toggle AI Assistant Sidebar", checkable=True)
        self._qa_ai_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_ai_dock", bool(checked))
        )
        lay.addWidget(self._qa_ai_btn)

        btn_qa_read = self._make_btn("🔊 Read", _QA_READ_TOOLTIP)
        btn_qa_read.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        btn_qa_read.clicked.connect(lambda: self.actionTriggered.emit("tts_read_selection", None))
        qa_read_menu = QMenu(btn_qa_read)
        qa_read_menu.setToolTipsVisible(True)
        qa_read_menu.addAction("Read Selection", lambda: self.actionTriggered.emit("tts_read_selection", None))
        qa_read_menu.addAction("Read Document", lambda: self.actionTriggered.emit("tts_read_doc", None))
        qa_read_menu.addAction("Read Last AI Reply", lambda: self.actionTriggered.emit("tts_read_ai", None))
        qa_read_menu.addSeparator()
        qa_read_menu.addAction("Dictation Properties...", lambda: self.actionTriggered.emit("tts_properties", None))
        btn_qa_read.setMenu(qa_read_menu)
        lay.addWidget(btn_qa_read)
        self._qa_read_btn = btn_qa_read

        btn_qa_stop = self._make_btn("⏹ Stop", "Stop active voice dictation")
        btn_qa_stop.clicked.connect(lambda: self.actionTriggered.emit("tts_stop", None))
        lay.addWidget(btn_qa_stop)
        self._qa_stop_btn = btn_qa_stop

        self._qa_theme_btn = self._make_btn(
            "Theme: Light",
            "Toggle Light / Dark Theme — click to toggle mode, or click arrow for presets & customizer",
        )
        self._qa_theme_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._qa_theme_btn.clicked.connect(lambda: self.actionTriggered.emit("toggle_theme", None))
        theme_menu = QMenu(self._qa_theme_btn)
        theme_menu.setToolTipsVisible(True)
        for preset_name in THEME_PALETTES.keys():
            theme_menu.addAction(
                preset_name.replace("&", "&&"),
                lambda _chk=False, p=preset_name: self.actionTriggered.emit("apply_theme_preset", p),
            )
        theme_menu.addSeparator()
        theme_menu.addAction("Customize Theme Colors...", lambda: self.actionTriggered.emit("customize_theme", None))
        self._qa_theme_btn.setMenu(theme_menu)
        lay.addWidget(self._qa_theme_btn)

        btn_find = self._make_btn("Find", "Find & Replace (Ctrl+F)", shortcut="Ctrl+F")
        btn_find.clicked.connect(lambda: self.actionTriggered.emit("find_replace", None))
        lay.addWidget(btn_find)

        return bar

    # ------------------------------------------------------------------ Home Tab

    def _build_home_tab(self) -> None:
        page, lay = self._wrap_tab_page()

        # Group 1: History / Clipboard
        grp_hist = _RibbonGroup("History", page)
        row_h = QHBoxLayout()
        row_h.setSpacing(2)
        self._home_undo_btn = self._make_btn("↶ Undo", "Undo (Ctrl+Z)")
        self._home_undo_btn.clicked.connect(lambda: self.commandTriggered.emit("undo", None))
        self._home_redo_btn = self._make_btn("↷ Redo", "Redo (Ctrl+Y)")
        self._home_redo_btn.clicked.connect(lambda: self.commandTriggered.emit("redo", None))
        row_h.addWidget(self._home_undo_btn)
        row_h.addWidget(self._home_redo_btn)
        grp_hist.body_layout.addLayout(row_h)

        self._clear_fmt_btn = self._make_btn("Clear Format", "Clear all formatting on selection")
        self._clear_fmt_btn.clicked.connect(lambda: self.commandTriggered.emit("clearFormatting", None))
        grp_hist.body_layout.addWidget(self._clear_fmt_btn)
        lay.addWidget(grp_hist)

        # Group 2: Font
        grp_font = _RibbonGroup("Font", page)
        font_top = QHBoxLayout()
        font_top.setSpacing(2)

        self._font_family_cb = QComboBox(page)
        self._font_family_cb.setEditable(True)
        self._font_family_cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._font_family_cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._font_family_cb.setMinimumContentsLength(10)
        self._font_family_cb.addItems(_COMMON_WORD_FONTS)
        self._font_family_cb.setFixedHeight(26)
        self._font_family_cb.setFixedWidth(144)
        self._font_family_cb.setToolTip("Font Family")
        self._font_family_cb.textActivated.connect(
            lambda fam: self.commandTriggered.emit("setFontFamily", {"fontFamily": fam.strip()})
        )
        font_top.addWidget(self._font_family_cb)

        self._font_size_cb = QComboBox(page)
        self._font_size_cb.setEditable(True)
        self._font_size_cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._font_size_cb.addItems(_FONT_SIZES)
        self._font_size_cb.setCurrentText("11")
        self._font_size_cb.setFixedHeight(26)
        self._font_size_cb.setFixedWidth(68)
        self._font_size_cb.setToolTip("Font Size (pt)")
        self._font_size_cb.textActivated.connect(self._on_font_size_selected)
        font_top.addWidget(self._font_size_cb)
        grp_font.body_layout.addLayout(font_top)

        font_bot = QHBoxLayout()
        font_bot.setSpacing(2)

        self._bold_btn = self._make_btn("B", "Bold", checkable=True, bold=True, shortcut="Ctrl+B")
        self._bold_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleBold", None))
        font_bot.addWidget(self._bold_btn)

        self._italic_btn = self._make_btn("I", "Italic", checkable=True, italic=True, shortcut="Ctrl+I")
        self._italic_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleItalic", None))
        font_bot.addWidget(self._italic_btn)

        self._underline_btn = self._make_btn(
            "U", "Underline", checkable=True, underline=True, shortcut="Ctrl+U"
        )
        self._underline_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleUnderline", None))
        font_bot.addWidget(self._underline_btn)

        self._strike_btn = self._make_btn("S", "Strikethrough", checkable=True, strike=True)
        self._strike_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleStrike", None))
        font_bot.addWidget(self._strike_btn)

        self._sub_btn = self._make_btn("x₂", "Subscript", checkable=True)
        self._sub_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleSubscript", None))
        font_bot.addWidget(self._sub_btn)

        self._sup_btn = self._make_btn("x²", "Superscript", checkable=True)
        self._sup_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleSuperscript", None))
        font_bot.addWidget(self._sup_btn)

        for fmt_btn in (
            self._bold_btn,
            self._italic_btn,
            self._underline_btn,
            self._strike_btn,
            self._sub_btn,
            self._sup_btn,
        ):
            fmt_btn.setFixedSize(22, 24)

        self._color_btn = self._make_btn(
            "A",
            "Font Color — click to choose color, or click arrow to reset",
        )
        self._color_btn.setIcon(_color_swatch_icon(self._current_font_color))
        self._color_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._color_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._color_btn.clicked.connect(self._pick_font_color)
        color_menu = QMenu(self._color_btn)
        color_menu.addAction("Choose Font Color...", self._pick_font_color)
        color_menu.addAction("Automatic (Reset Color)", lambda: self.commandTriggered.emit("unsetColor", None))
        self._color_btn.setMenu(color_menu)
        font_bot.addWidget(self._color_btn)

        self._highlight_btn = self._make_btn(
            "Highlight",
            "Text Highlight Color — click to apply active swatch, or click arrow for colors",
        )
        self._highlight_btn.setIcon(_color_swatch_icon(self._current_highlight_color))
        self._highlight_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._highlight_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._highlight_btn.clicked.connect(
            lambda: self.commandTriggered.emit("setHighlight", {"color": self._current_highlight_color})
        )
        hl_menu = QMenu(self._highlight_btn)
        for name, hex_c in _HIGHLIGHT_SWATCHES:
            act = QAction(_color_swatch_icon(hex_c), name, hl_menu)
            act.triggered.connect(lambda _chk=False, col=hex_c: self._apply_highlight(col))
            hl_menu.addAction(act)
        hl_menu.addSeparator()
        hl_menu.addAction("Custom Highlight...", self._pick_highlight_color)
        hl_menu.addAction("No Highlight", lambda: self.commandTriggered.emit("unsetHighlight", None))
        self._highlight_btn.setMenu(hl_menu)
        font_bot.addWidget(self._highlight_btn)

        grp_font.body_layout.addLayout(font_bot)
        lay.addWidget(grp_font)

        # Group 3: Paragraph & Lists
        grp_para = _RibbonGroup("Paragraph", page)
        para_top = QHBoxLayout()
        para_top.setSpacing(2)

        self._bullet_btn = self._make_btn("• List", "Bulleted List", checkable=True)
        self._bullet_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleBulletList", None))
        para_top.addWidget(self._bullet_btn)

        self._ordered_btn = self._make_btn("1. List", "Numbered List", checkable=True)
        self._ordered_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleOrderedList", None))
        para_top.addWidget(self._ordered_btn)

        self._task_btn = self._make_btn("☑ List", "Checklist", checkable=True)
        self._task_btn.clicked.connect(lambda: self.commandTriggered.emit("toggleTaskList", None))
        para_top.addWidget(self._task_btn)

        lbl_spacing = QLabel("↕ Spacing:", page)
        lbl_spacing.setToolTip("Paragraph Line Spacing (1.0 = Single, 1.15 = Default, 1.5, 2.0 = Double)")
        para_top.addWidget(lbl_spacing)

        self._line_spacing_cb = QComboBox(page)
        self._line_spacing_cb.addItems(_LINE_SPACINGS)
        self._line_spacing_cb.setCurrentText("1.15")
        self._line_spacing_cb.setFixedHeight(26)
        self._line_spacing_cb.setFixedWidth(74)
        self._line_spacing_cb.setToolTip("Paragraph Line Spacing (1.0 = Single, 1.15 = Default, 1.5, 2.0 = Double)")
        self._line_spacing_cb.textActivated.connect(self._on_line_spacing_selected)
        para_top.addWidget(self._line_spacing_cb)
        grp_para.body_layout.addLayout(para_top)

        para_bot = QHBoxLayout()
        para_bot.setSpacing(2)
        self._align_group = QButtonGroup(self)
        self._align_group.setExclusive(True)
        self._align_buttons: Dict[str, QToolButton] = {}
        for key, label, tip in (
            ("left", "Left", "Align Left"),
            ("center", "Center", "Center"),
            ("right", "Right", "Align Right"),
            ("justify", "Justify", "Justify"),
        ):
            abtn = self._make_btn(label, tip, checkable=True)
            abtn.clicked.connect(lambda _chk=False, al=key: self.commandTriggered.emit("setTextAlign", {"align": al}))
            self._align_group.addButton(abtn)
            self._align_buttons[key] = abtn
            para_bot.addWidget(abtn)
        self._align_buttons["left"].setChecked(True)

        grp_para.body_layout.addLayout(para_bot)
        lay.addWidget(grp_para)

        # Group 4: Styles
        grp_styles = _RibbonGroup("Styles", page, show_divider=True)
        style_top = QHBoxLayout()
        style_top.setSpacing(2)
        lbl_style = QLabel("Style:", page)
        lbl_style.setToolTip("Paragraph / Heading Style")
        style_top.addWidget(lbl_style)
        self._style_cb = QComboBox(page)
        self._style_cb.addItems(["Normal", "Heading 1", "Heading 2", "Heading 3", "Heading 4"])
        self._style_cb.setFixedHeight(26)
        self._style_cb.setFixedWidth(118)
        self._style_cb.setToolTip("Paragraph / Heading Style")
        self._style_cb.textActivated.connect(self._on_style_selected)
        style_top.addWidget(self._style_cb, 1)
        grp_styles.body_layout.addLayout(style_top)

        quick_styles = QHBoxLayout()
        quick_styles.setSpacing(2)
        for lvl in (1, 2, 3):
            hb = self._make_btn(f"H{lvl}", f"Toggle Heading {lvl}")
            hb.clicked.connect(lambda _chk=False, lv=lvl: self.commandTriggered.emit("setHeading", {"level": lv}))
            quick_styles.addWidget(hb)
        nb = self._make_btn("Normal", "Set Normal Paragraph")
        nb.clicked.connect(lambda: self.commandTriggered.emit("setParagraph", None))
        quick_styles.addWidget(nb)
        grp_styles.body_layout.addLayout(quick_styles)
        lay.addWidget(grp_styles)

        # Group 5: Review
        grp_review = _RibbonGroup("Review", page)
        self._home_tc_btn = self._make_btn("Track Changes", "Toggle Track Changes recording", checkable=True)
        self._home_tc_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_track_changes", bool(checked))
        )
        grp_review.body_layout.addWidget(self._home_tc_btn)

        rev_bot = QHBoxLayout()
        rev_bot.setSpacing(2)
        btn_home_comment = self._make_btn("💬 Comment", "Add Comment on Selection")
        btn_home_comment.clicked.connect(lambda: self.actionTriggered.emit("add_comment", None))
        rev_bot.addWidget(btn_home_comment)

        self._home_comments_btn = self._make_btn(
            "Reviews", "Toggle Comments & Track Changes Sidebar", checkable=True
        )
        self._home_comments_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_comments_dock", bool(checked))
        )
        rev_bot.addWidget(self._home_comments_btn)
        grp_review.body_layout.addLayout(rev_bot)
        lay.addWidget(grp_review)

        # Group 6: AI & Voice
        grp_ai_voice = _RibbonGroup("AI & Voice", page, show_divider=False)
        ai_top = QHBoxLayout()
        ai_top.setSpacing(2)
        self._home_ai_btn = self._make_btn("💬 AI Chat", "Show / Hide AI Assistant Sidebar", checkable=True)
        self._home_ai_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_ai_dock", bool(checked))
        )
        ai_top.addWidget(self._home_ai_btn)

        btn_home_rewrite = self._make_btn("✍ Rewrite", "Suggest AI rewrite as Track Changes")
        btn_home_rewrite.clicked.connect(lambda: self.actionTriggered.emit("ai_suggest_rewrite", None))
        ai_top.addWidget(btn_home_rewrite)
        grp_ai_voice.body_layout.addLayout(ai_top)

        ai_bot = QHBoxLayout()
        ai_bot.setSpacing(2)
        btn_home_read = self._make_btn("🔊 Read", "Read selected text aloud")
        btn_home_read.clicked.connect(lambda: self.actionTriggered.emit("tts_read_selection", None))
        ai_bot.addWidget(btn_home_read)
        self._home_read_btn = btn_home_read

        btn_home_stop = self._make_btn("⏹ Stop", "Stop active dictation")
        btn_home_stop.clicked.connect(lambda: self.actionTriggered.emit("tts_stop", None))
        ai_bot.addWidget(btn_home_stop)
        self._home_stop_btn = btn_home_stop
        grp_ai_voice.body_layout.addLayout(ai_bot)
        lay.addWidget(grp_ai_voice)

        lay.addStretch(1)
        self.tabs.addTab(page, "Home")

    # ------------------------------------------------------------------ Insert Tab

    def _build_insert_tab(self) -> None:
        page, lay = self._wrap_tab_page()

        # Tables
        grp_tbl = _RibbonGroup("Tables", page)
        tbl_row = QHBoxLayout()
        tbl_row.setSpacing(4)

        btn_table = self._make_btn(
            "⊞ Insert Table ▾",
            "Insert Table — pick grid dimensions or specify a custom table size",
        )
        btn_table.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tbl_menu = QMenu(btn_table)
        tbl_menu.setToolTipsVisible(True)
        picker = _TableGridPicker(8, 8, tbl_menu)
        self._table_picker = picker
        picker.tableSelected.connect(
            lambda r, c, m=tbl_menu: (m.close(), self.actionTriggered.emit("insert_table", {"rows": r, "cols": c}))
        )
        wact = QWidgetAction(tbl_menu)
        wact.setDefaultWidget(picker)
        tbl_menu.addAction(wact)
        tbl_menu.addSeparator()
        tbl_menu.addAction("Custom Table Size...", lambda: self.actionTriggered.emit("insert_table", None))
        btn_table.setMenu(tbl_menu)
        tbl_row.addWidget(btn_table)

        self._table_style_group = QActionGroup(self)
        self._table_style_group.setExclusive(True)
        self._table_style_actions: Dict[str, QAction] = {}
        for label, style_key in _TABLE_STYLES:
            act = QAction(label, self)
            act.setCheckable(True)
            if style_key == "modern":
                act.setChecked(True)
            act.triggered.connect(
                lambda _chk=False, sk=style_key: self.commandTriggered.emit("setTableStyle", {"tableStyle": sk})
            )
            self._table_style_group.addAction(act)
            self._table_style_actions[style_key] = act

        btn_tbl_edit = self._make_btn(
            "Table Tools ▾",
            "Table Tools — insert or delete rows/columns, merge/split cells, toggle header row, or set table style",
        )
        btn_tbl_edit.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tedit_menu = QMenu(btn_tbl_edit)
        tedit_menu.setToolTipsVisible(True)
        tedit_menu.addAction("Add Row Below", lambda: self.commandTriggered.emit("tableAddRowAfter", None))
        tedit_menu.addAction("Add Row Above", lambda: self.commandTriggered.emit("tableAddRowBefore", None))
        tedit_menu.addAction("Delete Row", lambda: self.commandTriggered.emit("tableDeleteRow", None))
        tedit_menu.addSeparator()
        tedit_menu.addAction("Add Column Right", lambda: self.commandTriggered.emit("tableAddColAfter", None))
        tedit_menu.addAction("Add Column Left", lambda: self.commandTriggered.emit("tableAddColBefore", None))
        tedit_menu.addAction("Delete Column", lambda: self.commandTriggered.emit("tableDeleteCol", None))
        tedit_menu.addSeparator()
        tedit_menu.addAction("Merge Cells", lambda: self.commandTriggered.emit("tableMergeCells", None))
        tedit_menu.addAction("Split Cell", lambda: self.commandTriggered.emit("tableSplitCell", None))
        tedit_menu.addAction("Toggle Header Row", lambda: self.commandTriggered.emit("tableToggleHeaderRow", None))
        tedit_menu.addSeparator()
        style_sub = tedit_menu.addMenu("Table Style")
        style_sub.setToolTipsVisible(True)
        for _, style_key in _TABLE_STYLES:
            style_sub.addAction(self._table_style_actions[style_key])
        btn_tbl_edit.setMenu(tedit_menu)
        tbl_row.addWidget(btn_tbl_edit)

        self._table_style_btn = self._make_btn(
            "Table Style ▾",
            "Table Style — apply a Word-compatible table visual preset (Modern, APA, Grid, Striped, Accent)",
        )
        self._table_style_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tstyle_menu = QMenu(self._table_style_btn)
        tstyle_menu.setToolTipsVisible(True)
        for _, style_key in _TABLE_STYLES:
            tstyle_menu.addAction(self._table_style_actions[style_key])
        self._table_style_btn.setMenu(tstyle_menu)
        tbl_row.addWidget(self._table_style_btn)

        grp_tbl.body_layout.addLayout(tbl_row)
        lay.addWidget(grp_tbl)

        # Illustrations & Pages
        grp_media = _RibbonGroup("Illustrations & Breaks", page)
        media_row = QHBoxLayout()
        media_row.setSpacing(4)

        btn_img = self._make_btn("🖼 Picture", "Insert Picture — embed an image file into the document")
        btn_img.clicked.connect(lambda: self.actionTriggered.emit("insert_image", None))
        media_row.addWidget(btn_img)

        btn_pb = self._make_btn("📄 Page Break", "Insert Page Break — starts a new page in the current section")
        btn_pb.clicked.connect(lambda: self.actionTriggered.emit("insert_page_break", None))
        media_row.addWidget(btn_pb)

        btn_sb = self._make_section_break_btn()
        media_row.addWidget(btn_sb)

        btn_hr = self._make_btn("― Horizontal Rule", "Insert Horizontal Rule — adds a full-width horizontal divider line")
        btn_hr.clicked.connect(lambda: self.commandTriggered.emit("setHorizontalRule", None))
        media_row.addWidget(btn_hr)

        grp_media.body_layout.addLayout(media_row)
        lay.addWidget(grp_media)

        # Links, Math & Comments
        grp_extra = _RibbonGroup("Links, Equations & Notes", page)
        extra_row = QHBoxLayout()
        extra_row.setSpacing(4)

        btn_link = self._make_btn("🔗 Hyperlink", "Insert or Edit Hyperlink (Ctrl+K)", shortcut="Ctrl+K")
        btn_link.clicked.connect(lambda: self.actionTriggered.emit("insert_link", None))
        extra_row.addWidget(btn_link)

        btn_math = self._make_btn(
            "∑ Equation",
            "Insert KaTeX Math Equation — click for inline ($...$), or click arrow for display block ($$...$$)",
        )
        btn_math.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        btn_math.clicked.connect(lambda: self.actionTriggered.emit("insert_math", {"block": False}))
        math_menu = QMenu(btn_math)
        math_menu.setToolTipsVisible(True)
        math_menu.addAction("Inline Equation ($...$)", lambda: self.actionTriggered.emit("insert_math", {"block": False}))
        math_menu.addAction("Display Block Equation ($$...$$)", lambda: self.actionTriggered.emit("insert_math", {"block": True}))
        btn_math.setMenu(math_menu)
        extra_row.addWidget(btn_math)

        btn_comment = self._make_btn(
            "💬 + Comment",
            "Add Comment on Selection — start a new comment thread anchored to selected text",
        )
        btn_comment.clicked.connect(lambda: self.actionTriggered.emit("add_comment", None))
        extra_row.addWidget(btn_comment)

        grp_extra.body_layout.addLayout(extra_row)
        lay.addWidget(grp_extra)

        # Captions & Cross-References
        grp_refs = _RibbonGroup("References", page, show_divider=False)
        refs_row = QHBoxLayout()
        refs_row.setSpacing(4)

        btn_caption = self._make_btn(
            "🏷 Caption",
            "Insert Caption — add a numbered Figure, Table, or Equation caption",
        )
        btn_caption.clicked.connect(lambda: self.actionTriggered.emit("insert_caption", None))
        refs_row.addWidget(btn_caption)

        btn_xref = self._make_btn(
            "↗ Cross-Ref",
            "Insert Cross-Reference — link dynamically to an existing Figure, Table, or Equation caption",
        )
        btn_xref.clicked.connect(lambda: self.actionTriggered.emit("insert_cross_ref", None))
        refs_row.addWidget(btn_xref)

        grp_refs.body_layout.addLayout(refs_row)
        lay.addWidget(grp_refs)

        lay.addStretch(1)
        self.tabs.addTab(page, "Insert")

    # ------------------------------------------------------------------ Layout Tab

    def _build_layout_tab(self) -> None:
        page, lay = self._wrap_tab_page()

        grp_setup = _RibbonGroup("Page Setup", page)
        row = QHBoxLayout()
        row.setSpacing(8)

        lbl_size = QLabel("Size:", page)
        lbl_size.setToolTip("Paper Size (Letter, A4, Legal, Executive)")
        row.addWidget(lbl_size)
        self._page_size_cb = QComboBox(page)
        self._page_size_cb.addItems(["Letter", "A4", "Legal", "Executive"])
        self._page_size_cb.setFixedHeight(26)
        self._page_size_cb.setToolTip("Paper Size (Letter, A4, Legal, Executive)")
        self._page_size_cb.textActivated.connect(
            lambda val: self.actionTriggered.emit("page_size_changed", val)
        )
        row.addWidget(self._page_size_cb)

        lbl_ori = QLabel("Orientation:", page)
        lbl_ori.setToolTip("Page Orientation (Portrait or Landscape)")
        row.addWidget(lbl_ori)
        self._orientation_cb = QComboBox(page)
        self._orientation_cb.addItems(["Portrait", "Landscape"])
        self._orientation_cb.setFixedHeight(26)
        self._orientation_cb.setToolTip("Page Orientation (Portrait or Landscape)")
        self._orientation_cb.textActivated.connect(
            lambda val: self.actionTriggered.emit("page_orientation_changed", val.lower())
        )
        row.addWidget(self._orientation_cb)

        lbl_margin = QLabel("Margins:", page)
        lbl_margin.setToolTip("Page Margins (Normal 1 in, Narrow 0.5 in, Wide 1.5 in)")
        row.addWidget(lbl_margin)
        self._margin_cb = QComboBox(page)
        self._margin_cb.addItems(["Normal", "Narrow", "Wide"])
        self._margin_cb.setFixedHeight(26)
        self._margin_cb.setToolTip("Page Margins (Normal 1 in, Narrow 0.5 in, Wide 1.5 in)")
        self._margin_cb.textActivated.connect(
            lambda val: self.actionTriggered.emit("page_margin_changed", val)
        )
        row.addWidget(self._margin_cb)

        lbl_cols = QLabel("Columns:", page)
        lbl_cols.setToolTip("Page Text Columns (1, 2, or 3 columns)")
        row.addWidget(lbl_cols)
        self._columns_cb = QComboBox(page)
        self._columns_cb.addItem("1 Column", 1)
        self._columns_cb.addItem("2 Columns", 2)
        self._columns_cb.addItem("3 Columns", 3)
        self._columns_cb.setFixedHeight(26)
        self._columns_cb.setToolTip("Page Text Columns (1, 2, or 3 columns)")
        self._columns_cb.currentIndexChanged.connect(self._on_columns_selected)
        row.addWidget(self._columns_cb)

        grp_setup.body_layout.addLayout(row)
        lay.addWidget(grp_setup)

        grp_hf = _RibbonGroup("Header & Footer", page, show_divider=True)
        btn_hf = self._make_btn("Header / Footer && Page Numbers...", "Configure Page Header, Footer, and Page Numbers")
        btn_hf.clicked.connect(lambda: self.actionTriggered.emit("header_footer_dialog", None))
        grp_hf.body_layout.addWidget(btn_hf)
        lay.addWidget(grp_hf)

        grp_bv = _RibbonGroup("Breaks & View", page, show_divider=False)
        bv_row = QHBoxLayout()
        bv_row.setSpacing(4)

        btn_l_pb = self._make_btn("📄 Page Break", "Insert Page Break — starts a new page in the current section")
        btn_l_pb.clicked.connect(lambda: self.actionTriggered.emit("insert_page_break", None))
        bv_row.addWidget(btn_l_pb)

        bv_row.addWidget(self._make_section_break_btn())

        lbl_view = QLabel("View:", page)
        lbl_view.setToolTip("Document View Mode — Paginated Print Layout or Continuous scroll")
        bv_row.addWidget(lbl_view)

        self._layout_view_mode_cb = QComboBox(page)
        self._layout_view_mode_cb.addItems(["Print Layout", "Continuous"])
        self._layout_view_mode_cb.setFixedHeight(26)
        self._layout_view_mode_cb.setToolTip("Document View Mode — Paginated Print Layout or Continuous scroll")
        self._layout_view_mode_cb.textActivated.connect(
            lambda val: self.actionTriggered.emit(
                "view_mode_changed", "print" if val == "Print Layout" else "continuous"
            )
        )
        bv_row.addWidget(self._layout_view_mode_cb)

        grp_bv.body_layout.addLayout(bv_row)
        lay.addWidget(grp_bv)

        lay.addStretch(1)
        self.tabs.addTab(page, "Layout")

    # ------------------------------------------------------------------ Review Tab

    def _build_review_tab(self) -> None:
        page, lay = self._wrap_tab_page()

        grp_tc = _RibbonGroup("Tracking", page)
        tc_row = QHBoxLayout()
        tc_row.setSpacing(4)

        self._track_changes_btn = self._make_btn("Track Changes", "Toggle Track Changes recording", checkable=True)
        self._track_changes_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_track_changes", bool(checked))
        )
        tc_row.addWidget(self._track_changes_btn)

        btn_acc_one = self._make_btn("✓ Accept", "Accept current tracked change")
        btn_acc_one.clicked.connect(lambda: self.actionTriggered.emit("accept_change", None))
        tc_row.addWidget(btn_acc_one)

        btn_rej_one = self._make_btn("✕ Reject", "Reject current tracked change")
        btn_rej_one.clicked.connect(lambda: self.actionTriggered.emit("reject_change", None))
        tc_row.addWidget(btn_rej_one)

        btn_acc_all = self._make_btn("✓ Accept All", "Accept all tracked changes")
        btn_acc_all.clicked.connect(lambda: self.actionTriggered.emit("accept_all_changes", None))
        tc_row.addWidget(btn_acc_all)

        btn_rej_all = self._make_btn("✕ Reject All", "Reject all tracked changes")
        btn_rej_all.clicked.connect(lambda: self.actionTriggered.emit("reject_all_changes", None))
        tc_row.addWidget(btn_rej_all)

        grp_tc.body_layout.addLayout(tc_row)
        lay.addWidget(grp_tc)

        grp_comm = _RibbonGroup("Comments & Revisions", page)
        comm_row = QHBoxLayout()
        comm_row.setSpacing(4)

        btn_new_c = self._make_btn("💬 + New Comment", "Add Comment on Selection")
        btn_new_c.clicked.connect(lambda: self.actionTriggered.emit("add_comment", None))
        comm_row.addWidget(btn_new_c)

        self._comments_dock_btn = self._make_btn(
            "Show Comments && Changes", "Toggle Comments & Track Changes Sidebar", checkable=True
        )
        self._comments_dock_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_comments_dock", bool(checked))
        )
        comm_row.addWidget(self._comments_dock_btn)

        btn_prev_c = self._make_btn("◀ Prev Comment", "Jump to previous comment thread in document")
        btn_prev_c.clicked.connect(lambda: self.actionTriggered.emit("prev_comment", None))
        comm_row.addWidget(btn_prev_c)

        btn_next_c = self._make_btn("Next Comment ▶", "Jump to next comment thread in document")
        btn_next_c.clicked.connect(lambda: self.actionTriggered.emit("next_comment", None))
        comm_row.addWidget(btn_next_c)

        btn_del_c = self._make_btn("🗑 Delete Comment", "Delete the active comment thread")
        btn_del_c.clicked.connect(lambda: self.actionTriggered.emit("delete_active_comment", None))
        comm_row.addWidget(btn_del_c)

        grp_comm.body_layout.addLayout(comm_row)
        lay.addWidget(grp_comm)

        grp_proof = _RibbonGroup("Proofing", page, show_divider=False)
        self._spellcheck_btn = self._make_btn(
            "ABC Spellcheck",
            "Toggle live inline spellchecking and spelling suggestions",
            checkable=True,
        )
        self._spellcheck_btn.setChecked(True)
        self._spellcheck_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_spellcheck", bool(checked))
        )
        grp_proof.body_layout.addWidget(self._spellcheck_btn)
        lay.addWidget(grp_proof)

        lay.addStretch(1)
        self.tabs.addTab(page, "Review")

    # ------------------------------------------------------------------ View Tab

    def _build_view_tab(self) -> None:
        page, lay = self._wrap_tab_page()

        grp_show = _RibbonGroup("Workspace & Theme", page)
        show_row = QHBoxLayout()
        show_row.setSpacing(4)

        self._view_theme_btn = self._make_btn("🌗 Light / Dark", "Toggle Light / Dark Theme")
        self._view_theme_btn.clicked.connect(lambda: self.actionTriggered.emit("toggle_theme", None))
        show_row.addWidget(self._view_theme_btn)

        self._source_split_btn = self._make_btn(
            "Source Markdown Split", "Toggle synchronized Markdown source split pane", checkable=True
        )
        self._source_split_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_source_split", bool(checked))
        )
        show_row.addWidget(self._source_split_btn)

        self._navigator_btn = self._make_btn(
            "Navigator Pane", "Toggle Document Outline Navigator", checkable=True
        )
        self._navigator_btn.setChecked(True)
        self._navigator_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_navigator_dock", bool(checked))
        )
        show_row.addWidget(self._navigator_btn)

        self._view_mode_btn = self._make_btn(
            "📄 Print Layout",
            "Toggle between Paginated Print Layout and Continuous View",
            checkable=True,
        )
        self._view_mode_btn.setChecked(True)
        self._view_mode_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("view_mode_changed", "print" if checked else "continuous")
        )
        show_row.addWidget(self._view_mode_btn)

        self._ruler_btn = self._make_btn(
            "📏 Ruler",
            "Toggle interactive horizontal page margin ruler",
            checkable=True,
        )
        self._ruler_btn.setChecked(False)
        self._ruler_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_ruler", bool(checked))
        )
        show_row.addWidget(self._ruler_btn)

        grp_show.body_layout.addLayout(show_row)
        lay.addWidget(grp_show)

        grp_zoom = _RibbonGroup("Zoom", page)
        z_row = QHBoxLayout()
        z_row.setSpacing(3)

        btn_zout = self._make_btn("−", "Zoom Out (-10%)", min_width=24)
        btn_zout.clicked.connect(lambda: self._step_zoom(-10))
        z_row.addWidget(btn_zout)

        self._zoom_cb = QComboBox(page)
        self._zoom_cb.setEditable(True)
        self._zoom_cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._zoom_cb.addItems(_ZOOM_LEVELS)
        self._zoom_cb.setCurrentText("100%")
        self._zoom_cb.setFixedHeight(26)
        self._zoom_cb.setFixedWidth(84)
        self._zoom_cb.setToolTip("Document Zoom Level — pick a preset or type 50%–200%")
        self._zoom_cb.textActivated.connect(self._on_zoom_selected)
        if self._zoom_cb.lineEdit() is not None:
            self._zoom_cb.lineEdit().returnPressed.connect(self._on_zoom_selected)
        z_row.addWidget(self._zoom_cb)

        btn_zin = self._make_btn("+", "Zoom In (+10%)", min_width=24)
        btn_zin.clicked.connect(lambda: self._step_zoom(10))
        z_row.addWidget(btn_zin)

        grp_zoom.body_layout.addLayout(z_row)
        lay.addWidget(grp_zoom)

        grp_find = _RibbonGroup("Search & Commands", page, show_divider=False)
        find_row = QHBoxLayout()
        find_row.setSpacing(4)
        btn_find = self._make_btn(
            "🔍 Find && Replace",
            "Find & Replace text in document (Ctrl+F)",
            shortcut="Ctrl+F",
        )
        btn_find.clicked.connect(lambda: self.actionTriggered.emit("find_replace", None))
        find_row.addWidget(btn_find)

        btn_commands = self._make_btn(
            "⌘ Commands",
            "Open Command Palette (Ctrl+K)",
            shortcut="Ctrl+K",
        )
        btn_commands.clicked.connect(lambda: self.actionTriggered.emit("open_command_palette", None))
        find_row.addWidget(btn_commands)
        grp_find.body_layout.addLayout(find_row)
        lay.addWidget(grp_find)

        lay.addStretch(1)
        self.tabs.addTab(page, "View")

    # ------------------------------------------------------------------ AI & Dictation Tab

    def _build_ai_dictation_tab(self) -> None:
        page, lay = self._wrap_tab_page()

        grp_ai = _RibbonGroup("AI Assistant", page)
        ai_row = QHBoxLayout()
        ai_row.setSpacing(4)

        self._ai_dock_btn = self._make_btn("✨ Toggle AI Chat", "Show / Hide AI Assistant Dock", checkable=True)
        self._ai_dock_btn.clicked.connect(
            lambda checked: self.actionTriggered.emit("toggle_ai_dock", bool(checked))
        )
        ai_row.addWidget(self._ai_dock_btn)

        btn_rewrite = self._make_btn(
            "✍ Suggest Selection Rewrite",
            "Ask AI to suggest a rewrite as Track Changes on selected text",
        )
        btn_rewrite.clicked.connect(lambda: self.actionTriggered.emit("ai_suggest_rewrite", None))
        ai_row.addWidget(btn_rewrite)

        btn_ai_cfg = self._make_btn("⚙ AI Settings...", "Configure AI provider, model, and prompt settings")
        btn_ai_cfg.clicked.connect(lambda: self.actionTriggered.emit("ai_settings", None))
        ai_row.addWidget(btn_ai_cfg)

        grp_ai.body_layout.addLayout(ai_row)
        lay.addWidget(grp_ai)

        grp_tts = _RibbonGroup("Voice Dictation (Reverb-TTS)", page, show_divider=False)
        tts_row = QHBoxLayout()
        tts_row.setSpacing(4)

        btn_read_sel = self._make_btn("🔊 Read Selection", "Read selected text aloud")
        btn_read_sel.clicked.connect(lambda: self.actionTriggered.emit("tts_read_selection", None))
        tts_row.addWidget(btn_read_sel)
        self._tts_read_sel_btn = btn_read_sel

        btn_read_doc = self._make_btn("📖 Read Document", "Read entire document aloud")
        btn_read_doc.clicked.connect(lambda: self.actionTriggered.emit("tts_read_doc", None))
        tts_row.addWidget(btn_read_doc)
        self._tts_read_doc_btn = btn_read_doc

        btn_read_ai = self._make_btn("💬 Read AI Reply", "Read latest AI reply aloud")
        btn_read_ai.clicked.connect(lambda: self.actionTriggered.emit("tts_read_ai", None))
        tts_row.addWidget(btn_read_ai)
        self._tts_read_ai_btn = btn_read_ai

        btn_stop = self._make_btn("⏹ Stop", "Stop active voice dictation")
        btn_stop.clicked.connect(lambda: self.actionTriggered.emit("tts_stop", None))
        tts_row.addWidget(btn_stop)
        self._tts_stop_btn = btn_stop

        btn_props = self._make_btn("⚙ Dictation Properties...", "Configure TTS voice, cloning (.npz), speed, and device")
        btn_props.clicked.connect(lambda: self.actionTriggered.emit("tts_properties", None))
        tts_row.addWidget(btn_props)

        grp_tts.body_layout.addLayout(tts_row)
        lay.addWidget(grp_tts)

        lay.addStretch(1)
        self.tabs.addTab(page, "AI && Dictation")

    # ------------------------------------------------------------------ Internal Slots

    def _on_tab_bar_clicked(self, _index: int) -> None:
        if self._collapsed:
            self.set_collapsed(False)

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self._collapse_btn.blockSignals(True)
        self._collapse_btn.setChecked(self._collapsed)
        self._collapse_btn.setText("▼" if self._collapsed else "▲")
        self._collapse_btn.blockSignals(False)

        if self._collapsed:
            bar_h = max(28, self.tabs.tabBar().sizeHint().height() + 2)
            self.tabs.setFixedHeight(bar_h)
        else:
            self.tabs.setFixedHeight(self._expanded_tab_height)

    def _on_font_size_selected(self, text: str) -> None:
        cleaned = (text or "").strip().lower().rstrip("pt").strip()
        if not cleaned:
            return
        try:
            pts = max(6, min(144, int(float(cleaned))))
        except ValueError:
            return
        self.commandTriggered.emit("setFontSize", {"fontSize": f"{pts}pt"})

    def _on_line_spacing_selected(self, text: str) -> None:
        try:
            val = float((text or "").strip())
        except ValueError:
            return
        self.commandTriggered.emit("setLineHeight", {"lineHeight": val})

    def _on_style_selected(self, text: str) -> None:
        label = (text or "").strip()
        if label == "Normal":
            self.commandTriggered.emit("setParagraph", None)
        elif label.startswith("Heading "):
            try:
                lvl = int(label.split()[-1])
                self.commandTriggered.emit("setHeading", {"level": lvl})
            except ValueError:
                pass

    def _pick_font_color(self) -> None:
        col = QColorDialog.getColor(QColor(self._current_font_color), self, "Select Font Color")
        if col.isValid():
            hex_c = col.name()
            self._current_font_color = hex_c
            self._color_btn.setIcon(_color_swatch_icon(hex_c))
            self.commandTriggered.emit("setColor", {"color": hex_c})

    def _apply_highlight(self, hex_color: str) -> None:
        self._current_highlight_color = hex_color
        self._highlight_btn.setIcon(_color_swatch_icon(hex_color))
        self.commandTriggered.emit("setHighlight", {"color": hex_color})

    def _pick_highlight_color(self) -> None:
        col = QColorDialog.getColor(QColor(self._current_highlight_color), self, "Select Highlight Color")
        if col.isValid():
            self._apply_highlight(col.name())

    def _on_zoom_selected(self, text: Optional[str] = None) -> None:
        raw = self._zoom_cb.currentText() if text is None else text
        cleaned = (raw or "").strip().rstrip("%").strip()
        try:
            pct = max(25, min(300, int(float(cleaned))))
        except ValueError:
            return
        self.syncZoom(pct)
        self.actionTriggered.emit("zoom_changed", pct)

    def _step_zoom(self, delta: int) -> None:
        cur = (self._zoom_cb.currentText() or "100%").rstrip("%").strip()
        try:
            pct = int(float(cur))
        except ValueError:
            pct = 100
        new_pct = max(50, min(200, pct + delta))
        self.syncZoom(new_pct)
        self.actionTriggered.emit("zoom_changed", new_pct)

    def _on_columns_selected(self, index: int) -> None:
        data = self._columns_cb.itemData(index)
        try:
            cols = int(data) if data is not None else 1
        except (TypeError, ValueError):
            cols = 1
        cols = cols if cols in (1, 2, 3) else 1
        self.actionTriggered.emit("columns_changed", int(cols))

    # ------------------------------------------------------------------ Live State Sync

    def syncSelectionState(self, state: Dict[str, Any]) -> None:
        """Synchronize ribbon formatting & track changes controls without emitting signals."""
        if not isinstance(state, dict):
            return

        toggle_map = (
            (self._bold_btn, bool(state.get("bold", False))),
            (self._italic_btn, bool(state.get("italic", False))),
            (self._underline_btn, bool(state.get("underline", False))),
            (self._strike_btn, bool(state.get("strike", False))),
            (self._sup_btn, bool(state.get("superscript", False))),
            (self._sub_btn, bool(state.get("subscript", False))),
            (self._bullet_btn, bool(state.get("bulletList", False))),
            (self._ordered_btn, bool(state.get("orderedList", False))),
            (self._task_btn, bool(state.get("taskList", False))),
            (self._track_changes_btn, bool(state.get("trackChangesEnabled", False))),
            (self._home_tc_btn, bool(state.get("trackChangesEnabled", False))),
        )
        for btn, checked in toggle_map:
            btn.blockSignals(True)
            try:
                btn.setChecked(checked)
            finally:
                btn.blockSignals(False)

        align = str(state.get("textAlign") or "left").lower()
        for key, abtn in self._align_buttons.items():
            abtn.blockSignals(True)
            try:
                abtn.setChecked(key == align)
            finally:
                abtn.blockSignals(False)

        heading_lvl = int(state.get("headingLevel") or 0)
        style_label = f"Heading {heading_lvl}" if 1 <= heading_lvl <= 4 else "Normal"
        self._style_cb.blockSignals(True)
        try:
            idx = self._style_cb.findText(style_label)
            if idx >= 0:
                self._style_cb.setCurrentIndex(idx)
        finally:
            self._style_cb.blockSignals(False)

        raw_family = str(state.get("fontFamily") or "").strip().strip("'\"")
        primary_family = raw_family.split(",")[0].strip().strip("'\"") if raw_family else "Calibri"
        self._font_family_cb.blockSignals(True)
        try:
            self._font_family_cb.setCurrentText(primary_family or "Calibri")
        finally:
            self._font_family_cb.blockSignals(False)

        raw_size = str(state.get("fontSize") or "").strip().lower()
        num_str = raw_size.replace("pt", "").replace("px", "").strip() if raw_size else ""
        self._font_size_cb.blockSignals(True)
        try:
            self._font_size_cb.setCurrentText(num_str or "11")
        finally:
            self._font_size_cb.blockSignals(False)

        raw_lh = state.get("lineHeight")
        lh_str = str(raw_lh).strip() if raw_lh is not None else ""
        if not lh_str:
            lh_str = "1.15"
        self._line_spacing_cb.blockSignals(True)
        try:
            idx = self._line_spacing_cb.findText(lh_str)
            if idx >= 0:
                self._line_spacing_cb.setCurrentIndex(idx)
        finally:
            self._line_spacing_cb.blockSignals(False)

        if "canUndo" in state:
            can_undo = bool(state.get("canUndo"))
            self._qa_undo_btn.setEnabled(can_undo)
            self._home_undo_btn.setEnabled(can_undo)
        if "canRedo" in state:
            can_redo = bool(state.get("canRedo"))
            self._qa_redo_btn.setEnabled(can_redo)
            self._home_redo_btn.setEnabled(can_redo)

        if "tableStyle" in state:
            tstyle = str(state.get("tableStyle") or "").strip()
            self._table_style_group.blockSignals(True)
            self._table_style_group.setExclusive(False)
            try:
                for sk, act in self._table_style_actions.items():
                    act.blockSignals(True)
                    try:
                        act.setChecked(sk == tstyle)
                    finally:
                        act.blockSignals(False)
            finally:
                self._table_style_group.setExclusive(True)
                self._table_style_group.blockSignals(False)

        if "viewMode" in state:
            self.syncViewMode(str(state["viewMode"]))

    def syncPageSetup(self, setup: Dict[str, Any]) -> None:
        """Synchronize Layout tab combos from a page_setup dictionary."""
        if not isinstance(setup, dict):
            return
        size = str(setup.get("page_size") or "Letter")
        ori = "Landscape" if str(setup.get("orientation") or setup.get("page_orientation") or "").lower() == "landscape" else "Portrait"
        margin = str(setup.get("margin") or setup.get("page_margin") or "Normal")

        for cb, val in (
            (self._page_size_cb, size),
            (self._orientation_cb, ori),
            (self._margin_cb, margin),
        ):
            cb.blockSignals(True)
            try:
                idx = cb.findText(val, Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    cb.setCurrentIndex(idx)
            finally:
                cb.blockSignals(False)

        if "columns" in setup:
            try:
                cols_val = int(setup.get("columns") or 1)
            except (TypeError, ValueError):
                cols_val = 1
            self.syncColumns(cols_val)

    def syncColumns(self, cols: int) -> None:
        """Synchronize Layout tab Columns dropdown without emitting signals."""
        try:
            norm = int(cols)
        except (TypeError, ValueError):
            norm = 1
        norm = norm if norm in (1, 2, 3) else 1
        self._columns_cb.blockSignals(True)
        try:
            idx = self._columns_cb.findData(norm)
            if idx >= 0:
                self._columns_cb.setCurrentIndex(idx)
        finally:
            self._columns_cb.blockSignals(False)

    def syncSpellcheck(self, enabled: bool) -> None:
        """Synchronize Review tab Spellcheck toggle without emitting signals."""
        self._spellcheck_btn.blockSignals(True)
        try:
            self._spellcheck_btn.setChecked(bool(enabled))
        finally:
            self._spellcheck_btn.blockSignals(False)

    def syncRuler(self, visible: bool) -> None:
        """Synchronize View tab Ruler toggle without emitting signals."""
        self._ruler_btn.blockSignals(True)
        try:
            self._ruler_btn.setChecked(bool(visible))
        finally:
            self._ruler_btn.blockSignals(False)

    def syncZoom(self, zoom_pct: int) -> None:
        """Synchronize the View tab Zoom dropdown."""
        label = f"{int(zoom_pct)}%"
        self._zoom_cb.blockSignals(True)
        try:
            idx = self._zoom_cb.findText(label)
            if idx >= 0:
                self._zoom_cb.setCurrentIndex(idx)
            self._zoom_cb.setCurrentText(label)
        finally:
            self._zoom_cb.blockSignals(False)

    def syncTheme(self, is_dark: bool, theme_name: str = "", accent: str = "") -> None:
        """Update theme toggle button caption and picker accent to match active mode."""
        label = theme_name or ("Dark" if is_dark else "Light")
        self._qa_theme_btn.setText(f"Theme: {label}")
        if accent and hasattr(self, "_table_picker"):
            self._table_picker.set_accent(accent)

    def syncViewMode(self, mode: str) -> None:
        """Synchronize Layout and View tab document view mode controls without emitting signals."""
        is_print = str(mode or "print").strip().lower() != "continuous"
        self._layout_view_mode_cb.blockSignals(True)
        try:
            self._layout_view_mode_cb.setCurrentIndex(0 if is_print else 1)
        finally:
            self._layout_view_mode_cb.blockSignals(False)

        self._view_mode_btn.blockSignals(True)
        try:
            self._view_mode_btn.setChecked(is_print)
        finally:
            self._view_mode_btn.blockSignals(False)

    def syncDockToggles(
        self,
        *,
        navigator: Optional[bool] = None,
        comments: Optional[bool] = None,
        ai: Optional[bool] = None,
        source_split: Optional[bool] = None,
    ) -> None:
        """Synchronize dock/split toggle button states without emitting signals."""
        pairs = (
            (self._navigator_btn, navigator),
            (self._comments_dock_btn, comments),
            (self._home_comments_btn, comments),
            (self._ai_dock_btn, ai),
            (self._qa_ai_btn, ai),
            (self._home_ai_btn, ai),
            (self._source_split_btn, source_split),
        )
        for btn, val in pairs:
            if val is None:
                continue
            btn.blockSignals(True)
            try:
                btn.setChecked(bool(val))
            finally:
                btn.blockSignals(False)

    def setDictationState(self, active: bool, stage_text: str = "") -> None:
        """Update ribbon dictation indicators, tooltips, and stop-button emphasis."""
        stop_buttons = (self._qa_stop_btn, self._home_stop_btn, self._tts_stop_btn)
        if active:
            self._qa_read_btn.setText("🔊 Dictating...")
            if stage_text:
                for btn in (self._qa_read_btn, self._home_read_btn, self._tts_read_sel_btn):
                    btn.setToolTip(stage_text)
            for stop_btn in stop_buttons:
                stop_btn.setStyleSheet("QToolButton { color: #dc2626; font-weight: 700; }")
        else:
            self._qa_read_btn.setText("🔊 Read")
            self._qa_read_btn.setToolTip(_QA_READ_TOOLTIP)
            self._home_read_btn.setToolTip("Read selected text aloud")
            self._tts_read_sel_btn.setToolTip("Read selected text aloud")
            for stop_btn in stop_buttons:
                stop_btn.setStyleSheet("")
