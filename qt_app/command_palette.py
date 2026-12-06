"""Quick-launch Command Palette dialog for MarkItDown Notepad."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

_logger = logging.getLogger(__name__)


@dataclass
class CommandEntry:
    """Single executable entry displayed in the Command Palette."""

    id: str
    title: str
    category: str
    shortcut: str = ""
    callback: Optional[Callable[[], None]] = None
    keywords: str = ""


def _subsequence_score(needle: str, haystack: str) -> int:
    """Return a positive fuzzy subsequence score if all chars of needle appear in haystack in order."""
    if not needle:
        return 1
    idx = 0
    first_pos = -1
    prev_pos = -1
    total_gap = 0
    consecutive = 0

    for ch in needle:
        pos = haystack.find(ch, idx)
        if pos == -1:
            return 0
        if first_pos == -1:
            first_pos = pos
        if prev_pos != -1:
            gap = pos - prev_pos - 1
            total_gap += gap
            if gap == 0:
                consecutive += 1
        prev_pos = pos
        idx = pos + 1

    return max(10, 260 + consecutive * 18 - total_gap * 8 - first_pos * 2)


def _score_entry(query: str, entry: CommandEntry) -> int:
    """Score how well `entry` matches `query` (0 = no match, higher = better)."""
    q = (query or "").strip().lower()
    if not q:
        return 1

    title = (entry.title or "").lower()
    category = (entry.category or "").lower()
    keywords = (entry.keywords or "").lower()
    shortcut = (entry.shortcut or "").lower()
    combined = f"{category} {title} {keywords} {shortcut}".strip()

    if q == title:
        return 1000
    if title.startswith(q):
        return 900 - min(80, len(title))
    if f" {q}" in f" {title}":
        return 800 - title.find(q)
    if q in title:
        return 700 - title.find(q)
    if q in category:
        return 550
    if q in keywords or q in shortcut:
        return 500

    tokens = [tok for tok in q.split() if tok]
    if len(tokens) > 1 and all(tok in combined for tok in tokens):
        title_hits = sum(1 for tok in tokens if tok in title)
        return 420 + title_hits * 30

    compact_q = q.replace(" ", "")
    title_fuzzy = _subsequence_score(compact_q, title)
    if title_fuzzy > 0:
        return 250 + title_fuzzy

    combined_fuzzy = _subsequence_score(compact_q, combined)
    if combined_fuzzy > 0:
        return combined_fuzzy

    return 0


class _CommandItemDelegate(QStyledItemDelegate):
    """Custom item delegate rendering [Category]  Title and right-aligned shortcut hint."""

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._dark = False
        self._accent = QColor("#5b21b6")

    def set_theme(self, dark: bool, accent: str) -> None:
        self._dark = bool(dark)
        col = QColor(accent or ("#60a5fa" if dark else "#5b21b6"))
        if not col.isValid():
            col = QColor("#60a5fa" if dark else "#5b21b6")
        self._accent = col

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        return QSize(max(120, option.rect.width()), 34)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        entry = index.data(Qt.ItemDataRole.UserRole)
        if not isinstance(entry, CommandEntry):
            super().paint(painter, option, index)
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = option.rect.adjusted(4, 2, -4, -2)
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)

        if is_selected:
            sel_bg = QColor(self._accent)
            sel_bg.setAlpha(46 if self._dark else 30)
            painter.setBrush(sel_bg)
            border_col = QColor(self._accent)
            border_col.setAlpha(150 if self._dark else 130)
            painter.setPen(QPen(border_col, 1.0))
            painter.drawRoundedRect(rect, 6, 6)
        elif is_hovered:
            hov_bg = QColor("#2a3242" if self._dark else "#f1f5f9")
            painter.setBrush(hov_bg)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect, 6, 6)

        text_rect = rect.adjusted(10, 0, -10, 0)
        base_font = QFont(option.font)
        painter.setFont(base_font)
        fm = QFontMetrics(base_font)

        # Right-aligned shortcut hint
        shortcut_text = (entry.shortcut or "").strip()
        right_edge = text_rect.right()
        if shortcut_text:
            sc_font = QFont(base_font)
            sc_font.setPointSize(max(8, base_font.pointSize() - 1))
            sc_fm = QFontMetrics(sc_font)
            sc_w = sc_fm.horizontalAdvance(shortcut_text) + 12
            sc_h = min(20, rect.height() - 8)
            sc_rect = QRect(
                text_rect.right() - sc_w,
                rect.center().y() - sc_h // 2,
                sc_w,
                sc_h,
            )
            pill_bg = QColor("#232a38" if self._dark else "#e2e8f0")
            pill_border = QColor("#3a4559" if self._dark else "#cbd5e1")
            painter.setBrush(pill_bg)
            painter.setPen(QPen(pill_border, 1.0))
            painter.drawRoundedRect(sc_rect, 4, 4)

            painter.setFont(sc_font)
            painter.setPen(QColor("#cbd5e1" if self._dark else "#475569"))
            painter.drawText(sc_rect, Qt.AlignmentFlag.AlignCenter, shortcut_text)
            right_edge = sc_rect.left() - 10

        # [Category] prefix
        cat_label = f"[{entry.category}]  "
        cat_w = fm.horizontalAdvance(cat_label)
        painter.setFont(base_font)
        if is_selected:
            cat_color = self._accent.lighter(135) if self._dark else self._accent
        else:
            cat_color = QColor("#94a3b8" if self._dark else "#64748b")
        painter.setPen(cat_color)
        cat_rect = QRect(text_rect.left(), text_rect.top(), cat_w, text_rect.height())
        painter.drawText(
            cat_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            cat_label,
        )

        # Command title
        title_left = text_rect.left() + cat_w
        title_avail = max(0, right_edge - title_left)
        if title_avail > 0:
            title_color = QColor("#f8fafc" if self._dark else "#0f172a")
            painter.setPen(title_color)
            elided_title = fm.elidedText(
                entry.title or "",
                Qt.TextElideMode.ElideRight,
                title_avail,
            )
            title_rect = QRect(title_left, text_rect.top(), title_avail, text_rect.height())
            painter.drawText(
                title_rect,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                elided_title,
            )

        painter.restore()


class CommandPaletteDialog(QDialog):
    """Modal quick-launch Command Palette dialog with instant fuzzy filtering."""

    _score_entry = staticmethod(_score_entry)

    def __init__(
        self,
        entries: Optional[Sequence[CommandEntry]] = None,
        parent: Optional[QWidget] = None,
        dark: bool = False,
        accent: Optional[str] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.setModal(True)
        self.resize(480, 420)
        self.setMinimumSize(400, 320)

        self.entries: List[CommandEntry] = list(entries or [])
        self.selected_entry: Optional[CommandEntry] = None
        self._dark = bool(dark)
        self._accent = accent or ("#60a5fa" if self._dark else "#5b21b6")

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 10)
        root.setSpacing(8)

        self.search_input = QLineEdit(self)
        self.search_input.setObjectName("CommandPaletteSearch")
        self.search_input.setPlaceholderText("Type a command or keyword...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.installEventFilter(self)
        root.addWidget(self.search_input)

        self.list_widget = QListWidget(self)
        self.list_widget.setObjectName("CommandPaletteList")
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_widget.setUniformItemSizes(True)
        self.list_widget.setMouseTracking(True)
        self._delegate = _CommandItemDelegate(self.list_widget)
        self.list_widget.setItemDelegate(self._delegate)
        root.addWidget(self.list_widget, 1)

        self.hint_label = QLabel(self)
        self.hint_label.setObjectName("CommandPaletteHint")
        root.addWidget(self.hint_label)

        self.search_input.textChanged.connect(self._refresh_results)
        self.list_widget.itemActivated.connect(self._on_item_activated)

        self._activated = False
        self.apply_theme(self._dark, self._accent)
        self._refresh_results("")
        self.search_input.setFocus()

    def set_entries(self, entries: Sequence[CommandEntry]) -> None:
        """Replace the available command entries and refresh the filtered list."""
        self.entries = list(entries or [])
        self._refresh_results(self.search_input.text())

    def apply_theme(self, dark: bool, accent: Optional[str] = None) -> None:
        """Apply dark or light styling with the specified accent color."""
        self._dark = bool(dark)
        default_accent = "#60a5fa" if self._dark else "#5b21b6"
        candidate = (accent or default_accent).strip()
        self._accent = candidate if QColor(candidate).isValid() else default_accent

        self._delegate.set_theme(self._dark, self._accent)

        if self._dark:
            dlg_bg = "#181c24"
            dlg_border = "#2d3545"
            input_bg = "#11151c"
            input_fg = "#f1f5f9"
            input_border = "#334155"
            list_bg = "#141821"
            hint_fg = "#94a3b8"
        else:
            dlg_bg = "#ffffff"
            dlg_border = "#cbd5e1"
            input_bg = "#f8fafc"
            input_fg = "#0f172a"
            input_border = "#cbd5e1"
            list_bg = "#ffffff"
            hint_fg = "#64748b"

        self.setStyleSheet(
            f"""
            QDialog {{
                background-color: {dlg_bg};
                border: 1px solid {dlg_border};
            }}
            QLineEdit#CommandPaletteSearch {{
                background-color: {input_bg};
                color: {input_fg};
                border: 1.5px solid {input_border};
                border-radius: 6px;
                padding: 8px 10px;
                font-size: 13px;
            }}
            QLineEdit#CommandPaletteSearch:focus {{
                border-color: {self._accent};
            }}
            QListWidget#CommandPaletteList {{
                background-color: {list_bg};
                border: 1px solid {dlg_border};
                border-radius: 6px;
                padding: 4px;
                outline: none;
            }}
            QLabel#CommandPaletteHint {{
                color: {hint_fg};
                font-size: 11px;
                padding: 0px 2px;
            }}
            """
        )
        self.list_widget.viewport().update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.search_input.setFocus()
        self.search_input.selectAll()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.search_input and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            count = self.list_widget.count()

            if key == Qt.Key.Key_Down:
                if count > 0:
                    cur = self.list_widget.currentRow()
                    self.list_widget.setCurrentRow(min(count - 1, cur + 1 if cur >= 0 else 0))
                return True

            if key == Qt.Key.Key_Up:
                if count > 0:
                    cur = self.list_widget.currentRow()
                    self.list_widget.setCurrentRow(max(0, cur - 1 if cur >= 0 else 0))
                return True

            if key == Qt.Key.Key_PageDown:
                if count > 0:
                    cur = max(0, self.list_widget.currentRow())
                    self.list_widget.setCurrentRow(min(count - 1, cur + 8))
                return True

            if key == Qt.Key.Key_PageUp:
                if count > 0:
                    cur = max(0, self.list_widget.currentRow())
                    self.list_widget.setCurrentRow(max(0, cur - 8))
                return True

            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._activate_selected()
                return True

            if key == Qt.Key.Key_Escape:
                self.reject()
                return True

        return super().eventFilter(obj, event)

    def _refresh_results(self, query: str) -> None:
        scored: List[Tuple[int, int, CommandEntry]] = []
        for idx, entry in enumerate(self.entries):
            score = _score_entry(query, entry)
            if score > 0:
                scored.append((score, idx, entry))

        scored.sort(key=lambda item: (-item[0], item[1]))

        self.list_widget.clear()
        for _, _, entry in scored:
            item = QListWidgetItem(f"[{entry.category}]  {entry.title}")
            item.setData(Qt.ItemDataRole.UserRole, entry)
            tip = f"[{entry.category}] {entry.title}"
            if entry.shortcut:
                tip += f"  ({entry.shortcut})"
            item.setToolTip(tip)
            self.list_widget.addItem(item)

        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)
            self.hint_label.setText(
                f"{self.list_widget.count()} matching command(s)  •  ↑↓ Navigate  •  Enter Run  •  Esc Close"
            )
        else:
            self.hint_label.setText("No matching commands  •  Esc Close")

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        if item is not None:
            self.list_widget.setCurrentItem(item)
        self._activate_selected()

    def _activate_selected(self) -> None:
        if self._activated:
            return
        item = self.list_widget.currentItem()
        if item is None and self.list_widget.count() > 0:
            item = self.list_widget.item(0)
        if item is None:
            return

        entry = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(entry, CommandEntry):
            return

        self._activated = True
        self.selected_entry = entry
        self.accept()
        if callable(entry.callback):
            try:
                entry.callback()
            except Exception:
                _logger.exception("Command palette callback failed for %r", entry.id)
