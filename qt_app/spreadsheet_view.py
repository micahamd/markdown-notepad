"""PySide6 Spreadsheet View, Virtualized Formula Table Model, and AI Patch Preview.

Reuses the headless ``FormulaEngine``, coordinate utilities, and
``SpreadsheetPatchParser`` from ``spreadsheet_tab.py`` along with
``core.spreadsheet_io`` for Excel/CSV/TSV/mdsheet persistence.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import (
    QAbstractTableModel,
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# Ensure project root is importable when running from qt_app/ or root.
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from core.spreadsheet_io import (  # noqa: E402
    engine_to_markdown_table,
    load_spreadsheet_to_engine,
    save_engine_to_spreadsheet,
)
from spreadsheet_tab import (  # noqa: E402
    FormulaEngine,
    SpreadsheetPatchParser,
    _adjust_formula_for_structural_edit,
    _normalize_hex_color,
    cell_to_ref,
    col_index_to_letter,
    col_letter_to_index,
    parse_cell_ref,
    shift_formula_references,
)


def format_cell_display(val: Any, style: Optional[Dict[str, Any]] = None) -> str:
    """Format an evaluated cell value according to ``FormulaEngine.cell_styles``."""
    if val is None or val == "":
        return ""
    st = style or {}
    fmt = st.get("format", "general")
    dec_places = st.get("decimal_places")

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if fmt == "currency":
            dp = int(dec_places) if isinstance(dec_places, int) and dec_places >= 0 else 2
            if val < 0:
                return f"-${abs(val):,.{dp}f}"
            return f"${val:,.{dp}f}"
        if fmt == "percent":
            dp = int(dec_places) if isinstance(dec_places, int) and dec_places >= 0 else 1
            return f"{val * 100:.{dp}f}%"
        if fmt == "fixed2":
            return f"{val:,.2f}"
        if isinstance(dec_places, int) and dec_places >= 0:
            return f"{val:,.{dec_places}f}"
        if isinstance(val, float):
            if val.is_integer():
                return str(int(val))
            formatted = f"{val:.4f}".rstrip("0").rstrip(".")
            return "0" if formatted == "-0" else formatted
        return str(val)

    return str(val)


# =============================================================================
# Virtualized Formula Table Model
# =============================================================================


class FormulaTableModel(QAbstractTableModel):
    """QAbstractTableModel backed by ``FormulaEngine`` with Undo/Redo support."""

    sheetModified = Signal()

    MAX_UNDO = 100

    def __init__(
        self,
        engine: Optional[FormulaEngine] = None,
        rows: int = 200,
        cols: int = 26,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.engine: FormulaEngine = engine if engine is not None else FormulaEngine()
        self._rows: int = max(1, int(rows))
        self._cols: int = max(1, int(cols))
        self._undo_stack: List[Dict[str, Any]] = []
        self._redo_stack: List[Dict[str, Any]] = []
        self._is_dark: bool = False
        if self.engine.raw_cells and not self.engine.computed_values:
            self.engine.recalculate_all()

    # --------------------------------------------------------- Qt Model API

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return self._rows

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return self._cols

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return col_index_to_letter(section)
        return str(section + 1)

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return (
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsEditable
        )

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        r, c = index.row(), index.column()
        if r < 0 or c < 0 or r >= self._rows or c >= self._cols:
            return None

        style = self.engine.cell_styles.get((r, c), {})

        if role == Qt.ItemDataRole.EditRole:
            return self.engine.get_raw(r, c)

        if role == Qt.ItemDataRole.DisplayRole:
            val = self.engine.get_value(r, c)
            return format_cell_display(val, style)

        if role == Qt.ItemDataRole.ToolTipRole:
            raw = self.engine.get_raw(r, c)
            if isinstance(raw, str) and raw.startswith("="):
                val = self.engine.get_value(r, c)
                return f"{cell_to_ref(r, c)}: {raw} → {format_cell_display(val, style)}"
            return None

        if role == Qt.ItemDataRole.TextAlignmentRole:
            align = style.get("align")
            if align == "center":
                return int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
            if align == "right":
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if align == "left":
                return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            val = self.engine.get_value(r, c)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        if role == Qt.ItemDataRole.BackgroundRole:
            bg_hex = _normalize_hex_color(style.get("bg"))
            if bg_hex:
                return QBrush(QColor(bg_hex))
            return None

        if role == Qt.ItemDataRole.ForegroundRole:
            val = self.engine.get_value(r, c)
            if isinstance(val, str) and val in FormulaEngine._ALL_ERRORS:
                return QBrush(QColor("#f87171" if self._is_dark else "#dc2626"))
            fg_hex = _normalize_hex_color(style.get("fg"))
            if fg_hex:
                return QBrush(QColor(fg_hex))
            return None

        if role == Qt.ItemDataRole.FontRole:
            bold = bool(style.get("bold", False))
            italic = bool(style.get("italic", False))
            underline = bool(style.get("underline", False))
            if bold or italic or underline:
                font = QFont()
                font.setBold(bold)
                font.setItalic(italic)
                font.setUnderline(underline)
                return font
            return None

        return None

    def setData(
        self,
        index: QModelIndex,
        value: Any,
        role: int = Qt.ItemDataRole.EditRole,
    ) -> bool:
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        r, c = index.row(), index.column()
        new_raw = str(value) if value is not None else ""
        old_raw = self.engine.get_raw(r, c)
        if new_raw == old_raw:
            return False

        snap_before = self._snapshot()
        self.engine.set_cell(r, c, new_raw)
        self.engine.recalculate_all()
        self._push_undo(snap_before)
        self._emit_all_data_changed()
        self.sheetModified.emit()
        return True

    # --------------------------------------------------------- Undo / Redo

    def _snapshot(self) -> Dict[str, Any]:
        return {
            "raw": dict(self.engine.raw_cells),
            "styles": {k: dict(v) for k, v in self.engine.cell_styles.items()},
            "rows": self._rows,
            "cols": self._cols,
        }

    def _restore(self, snap: Dict[str, Any]) -> None:
        dim_changed = snap["rows"] != self._rows or snap["cols"] != self._cols
        if dim_changed:
            self.beginResetModel()
        self.engine.raw_cells = dict(snap["raw"])
        self.engine.cell_styles = {k: dict(v) for k, v in snap["styles"].items()}
        self._rows = snap["rows"]
        self._cols = snap["cols"]
        self.engine.recalculate_all()
        if dim_changed:
            self.endResetModel()
        else:
            self._emit_all_data_changed()
        self.sheetModified.emit()

    def _push_undo(self, snap_before: Dict[str, Any]) -> None:
        snap_before["after"] = self._snapshot()
        self._undo_stack.append(snap_before)
        if len(self._undo_stack) > self.MAX_UNDO:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        entry = self._undo_stack.pop()
        self._redo_stack.append(entry)
        self._restore(entry)
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        entry = self._redo_stack.pop()
        self._undo_stack.append(entry)
        self._restore(entry["after"])
        return True

    # --------------------------------------------------------- Batch & Style Ops

    def _emit_all_data_changed(self) -> None:
        if self._rows > 0 and self._cols > 0:
            tl = self.index(0, 0)
            br = self.index(self._rows - 1, self._cols - 1)
            self.dataChanged.emit(tl, br)

    def ensure_dimensions(self, min_rows: int, min_cols: int) -> None:
        target_r = max(self._rows, int(min_rows))
        target_c = max(self._cols, int(min_cols))
        if target_r == self._rows and target_c == self._cols:
            return
        self.beginResetModel()
        self._rows = target_r
        self._cols = target_c
        self.endResetModel()

    def reset_sheet(
        self,
        engine: Optional[FormulaEngine] = None,
        rows: int = 100,
        cols: int = 26,
    ) -> None:
        self.beginResetModel()
        self.engine = engine if engine is not None else FormulaEngine()
        self._rows = max(1, int(rows))
        self._cols = max(1, int(cols))
        self._undo_stack.clear()
        self._redo_stack.clear()
        if self.engine.raw_cells:
            self.engine.recalculate_all()
        self.endResetModel()

    def set_cells_batch(self, updates: Dict[Tuple[int, int], str]) -> int:
        if not updates:
            return 0
        max_r = max((r for r, _ in updates), default=0)
        max_c = max((c for _, c in updates), default=0)
        snap_before = self._snapshot()
        dim_changed = (max_r + 1 > self._rows) or (max_c + 1 > self._cols)
        if dim_changed:
            self.beginResetModel()
            self._rows = max(self._rows, max_r + 1)
            self._cols = max(self._cols, max_c + 1)

        changed = 0
        for (r, c), val in updates.items():
            new_raw = str(val) if val is not None else ""
            if self.engine.get_raw(r, c) != new_raw:
                self.engine.set_cell(r, c, new_raw)
                changed += 1
        self.engine.recalculate_all()

        if dim_changed:
            self.endResetModel()
        if changed:
            self._push_undo(snap_before)
            if not dim_changed:
                self._emit_all_data_changed()
            self.sheetModified.emit()
        return changed

    def apply_style_to_cells(
        self,
        coords: List[Tuple[int, int]],
        key: str,
        value: Any,
        toggle: bool = False,
    ) -> None:
        if not coords:
            return
        snap_before = self._snapshot()
        if toggle:
            first_val = bool(self.engine.cell_styles.get(coords[0], {}).get(key, False))
            eff_val = not first_val
        else:
            eff_val = value

        for r, c in coords:
            st = dict(self.engine.cell_styles.get((r, c), {}))
            if eff_val is None or (toggle and not eff_val):
                st.pop(key, None)
            else:
                st[key] = eff_val
            if st:
                self.engine.cell_styles[(r, c)] = st
            else:
                self.engine.cell_styles.pop((r, c), None)

        self._push_undo(snap_before)
        self._emit_all_data_changed()
        self.sheetModified.emit()

    # --------------------------------------------------------- Structural Ops

    def structural_edit(self, axis: str, boundary: int, delta: int) -> None:
        """Insert (``delta > 0``) or delete (``delta < 0``) rows/cols at *boundary*."""
        if delta == 0:
            return
        if axis == "row" and delta < 0 and self._rows + delta < 1:
            return
        if axis == "col" and delta < 0 and self._cols + delta < 1:
            return

        snap_before = self._snapshot()
        old_raw = dict(self.engine.raw_cells)
        old_styles = {k: dict(v) for k, v in self.engine.cell_styles.items()}
        del_end = boundary + (-delta) - 1 if delta < 0 else None

        def _map_coord(coord: Tuple[int, int]) -> Optional[Tuple[int, int]]:
            r, c = coord
            v = r if axis == "row" else c
            if delta < 0:
                if boundary <= v <= del_end:
                    return None
                nv = v + delta if v > del_end else v
            else:
                nv = v + delta if v >= boundary else v
            return (nv, c) if axis == "row" else (r, nv)

        new_cells: Dict[Tuple[int, int], str] = {}
        for coord, val in old_raw.items():
            nc = _map_coord(coord)
            if nc is None:
                continue
            if isinstance(val, str) and val.startswith("="):
                val = _adjust_formula_for_structural_edit(val, axis, boundary, delta)
            new_cells[nc] = val

        new_styles: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for coord, st in old_styles.items():
            nc = _map_coord(coord)
            if nc is not None:
                new_styles[nc] = dict(st)

        self.beginResetModel()
        self.engine.raw_cells = new_cells
        self.engine.cell_styles = new_styles
        if axis == "row":
            self._rows = max(1, self._rows + delta)
        else:
            self._cols = max(1, self._cols + delta)
        self.engine.recalculate_all()
        self.endResetModel()

        self._push_undo(snap_before)
        self.sheetModified.emit()

    def sort_by_column(
        self,
        active_col: int,
        ascending: bool = True,
        bounds: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        freeze_top_row: bool = False,
    ) -> bool:
        """Sort rows on *active_col* while preserving row integrity, styles, and undo history."""
        if bounds is not None and bounds[1][0] > bounds[0][0]:
            (sort_start_r, col_min), (sort_end_r, col_max) = bounds
            col_span = (col_min, col_max)
        else:
            populated = list(self.engine.raw_cells.keys())
            if not populated:
                return False
            sort_start_r = min(r for r, _ in populated)
            sort_end_r = max(r for r, _ in populated)
            col_span = (min(c for _, c in populated), max(c for _, c in populated))

        if sort_end_r <= sort_start_r:
            return False

        if not (col_span[0] <= active_col <= col_span[1]):
            col_span = (min(col_span[0], active_col), max(col_span[1], active_col))

        has_header = False
        if freeze_top_row and sort_start_r == 0:
            has_header = True
        else:
            v0 = self.engine.get_value(sort_start_r, active_col)
            v1 = self.engine.get_value(sort_start_r + 1, active_col)
            st0 = self.engine.cell_styles.get((sort_start_r, active_col), {})
            if st0.get("bold", False):
                has_header = True
            elif isinstance(v0, str) and not isinstance(v1, str):
                has_header = True

        first_data_r = sort_start_r + 1 if has_header else sort_start_r
        if sort_end_r <= first_data_r:
            return False

        rows_data = []
        for r in range(first_data_r, sort_end_r + 1):
            val = self.engine.get_value(r, active_col)
            raw_map = {c: self.engine.get_raw(r, c) for c in range(col_span[0], col_span[1] + 1)}
            style_map = {
                c: dict(self.engine.cell_styles.get((r, c), {}))
                for c in range(col_span[0], col_span[1] + 1)
            }
            rows_data.append((r, val, raw_map, style_map))

        def _sort_key(item):
            v = item[1]
            if isinstance(v, bool):
                return (1, 0.0, "true" if v else "false")
            if isinstance(v, (int, float)):
                return (0, float(v), "")
            if isinstance(v, str):
                s = v.strip().replace("$", "").replace(",", "")
                if s.endswith("%"):
                    try:
                        return (0, float(s[:-1].strip()) / 100.0, "")
                    except ValueError:
                        pass
                try:
                    return (0, float(s), "")
                except ValueError:
                    pass
            return (1, 0.0, str(v).lower())

        non_blank = [it for it in rows_data if it[1] is not None and it[1] != ""]
        blank_rows = [it for it in rows_data if it[1] is None or it[1] == ""]
        rows_sorted = sorted(non_blank, key=_sort_key, reverse=not ascending) + blank_rows

        if all(orig_r == first_data_r + idx for idx, (orig_r, _, _, _) in enumerate(rows_sorted)):
            return False

        snap_before = self._snapshot()
        new_cells = dict(self.engine.raw_cells)
        new_styles = {k: dict(v) for k, v in self.engine.cell_styles.items()}

        for target_idx, (orig_r, _, raw_map, style_map) in enumerate(rows_sorted):
            target_r = first_data_r + target_idx
            dr = target_r - orig_r
            for c in range(col_span[0], col_span[1] + 1):
                raw_val = raw_map.get(c, "")
                if isinstance(raw_val, str) and raw_val.startswith("=") and dr != 0:
                    shifted_val = shift_formula_references(raw_val, dr, 0)
                else:
                    shifted_val = raw_val
                if shifted_val == "" or shifted_val is None:
                    new_cells.pop((target_r, c), None)
                else:
                    new_cells[(target_r, c)] = shifted_val
                if style_map.get(c):
                    new_styles[(target_r, c)] = dict(style_map[c])
                else:
                    new_styles.pop((target_r, c), None)

        self.engine.raw_cells = new_cells
        self.engine.cell_styles = new_styles
        self.engine.recalculate_all()
        self._push_undo(snap_before)
        self._emit_all_data_changed()
        self.sheetModified.emit()
        return True


# =============================================================================
# AI Spreadsheet Patch Confirmation Dialog
# =============================================================================


class _SpreadsheetDiffQtDialog(QDialog):
    """Qt preview & confirmation dialog before applying AI cell patches."""

    def __init__(
        self,
        parent: Optional[QWidget],
        engine: FormulaEngine,
        patches: Dict[str, str],
    ):
        super().__init__(parent)
        self.setWindowTitle("Preview AI Spreadsheet Changes")
        self.setMinimumSize(680, 440)
        self.resize(740, 480)
        self._engine = engine
        self._patches = patches
        self._rows_meta: List[Tuple[str, str, str]] = []
        self._selected: Dict[str, str] = {}

        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.addWidget(
            QLabel(f"Proposed {len(self._patches)} cell edit(s). Review and confirm:", self)
        )
        hdr.addStretch(1)
        self.empty_only_cb = QCheckBox("Target empty cells only", self)
        self.empty_only_cb.toggled.connect(self._apply_empty_only_filter)
        hdr.addWidget(self.empty_only_cb)
        layout.addLayout(hdr)

        # Compute preview values on a temporary FormulaEngine
        preview_eng = FormulaEngine()
        preview_eng.raw_cells = dict(self._engine.raw_cells)
        preview_eng.cell_styles = {k: dict(v) for k, v in self._engine.cell_styles.items()}
        for coord_str, val in self._patches.items():
            pos = parse_cell_ref(coord_str)
            if pos:
                preview_eng.set_cell(pos[0], pos[1], val)
        preview_eng.recalculate_all()

        def _sort_key(item: Tuple[str, str]) -> Tuple[int, int]:
            pos = parse_cell_ref(item[0])
            return pos if pos else (999999, 999999)

        sorted_items = sorted(self._patches.items(), key=_sort_key)

        self.table = QTableWidget(len(sorted_items), 5, self)
        self.table.setHorizontalHeaderLabels(
            ["Apply", "Cell", "Current", "Proposed", "Computed Preview"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)

        for r_idx, (coord_str, new_val) in enumerate(sorted_items):
            pos = parse_cell_ref(coord_str)
            old_raw = self._engine.get_raw(pos[0], pos[1]) if pos else ""
            comp_val = preview_eng.get_value(pos[0], pos[1]) if pos else ""
            comp_str = format_cell_display(
                comp_val, preview_eng.cell_styles.get(pos, {}) if pos else None
            )

            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk_item.setCheckState(
                Qt.CheckState.Checked if old_raw != new_val else Qt.CheckState.Unchecked
            )
            self.table.setItem(r_idx, 0, chk_item)
            self.table.setItem(r_idx, 1, QTableWidgetItem(coord_str))
            self.table.setItem(r_idx, 2, QTableWidgetItem(old_raw))
            self.table.setItem(r_idx, 3, QTableWidgetItem(new_val))
            self.table.setItem(r_idx, 4, QTableWidgetItem(comp_str))
            self._rows_meta.append((coord_str, old_raw, new_val))

        layout.addWidget(self.table, 1)

        btn_row = QHBoxLayout()
        sel_all_btn = QPushButton("Select All", self)
        sel_all_btn.clicked.connect(lambda: self._set_all_checked(True))
        btn_row.addWidget(sel_all_btn)

        clr_all_btn = QPushButton("Clear All", self)
        clr_all_btn.clicked.connect(lambda: self._set_all_checked(False))
        btn_row.addWidget(clr_all_btn)

        btn_row.addStretch(1)

        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        apply_btn = QPushButton("Apply Selected", self)
        apply_btn.setObjectName("PrimaryButton")
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._accept_selected)
        btn_row.addWidget(apply_btn)

        layout.addLayout(btn_row)

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            if item is not None:
                item.setCheckState(state)

    def _apply_empty_only_filter(self, only_empty: bool) -> None:
        for r, (_coord, old_raw, new_val) in enumerate(self._rows_meta):
            item = self.table.item(r, 0)
            if item is not None:
                should_check = (old_raw == "") if only_empty else (old_raw != new_val)
                item.setCheckState(Qt.CheckState.Checked if should_check else Qt.CheckState.Unchecked)

    def _accept_selected(self) -> None:
        chosen: Dict[str, str] = {}
        for r, (coord_str, _old_raw, new_val) in enumerate(self._rows_meta):
            item = self.table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                chosen[coord_str] = new_val
        self._selected = chosen
        self.accept()

    def selected_patches(self) -> Dict[str, str]:
        return dict(self._selected)


# =============================================================================
# Interactive TableView with Spreadsheet Keyboard Navigation
# =============================================================================


class _SpreadsheetTableView(QTableView):
    """QTableView supporting Enter/Tab navigation, Delete clear, and clipboard ops."""

    deleteRequested = Signal()
    copyRequested = Signal()
    cutRequested = Signal()
    pasteRequested = Signal()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        mods = event.modifiers()

        if event.matches(QKeySequence.StandardKey.Copy):
            self.copyRequested.emit()
            return
        if event.matches(QKeySequence.StandardKey.Cut):
            self.cutRequested.emit()
            return
        if event.matches(QKeySequence.StandardKey.Paste):
            self.pasteRequested.emit()
            return

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.state() != QAbstractItemView.State.EditingState:
            self.deleteRequested.emit()
            return

        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.state() == QAbstractItemView.State.EditingState:
                super().keyPressEvent(event)
            dr = -1 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
            self._move_current(dr, 0)
            return

        if key == Qt.Key.Key_Tab:
            if self.state() == QAbstractItemView.State.EditingState:
                super().keyPressEvent(event)
            self._move_current(0, 1)
            return

        if key == Qt.Key.Key_Backtab:
            if self.state() == QAbstractItemView.State.EditingState:
                super().keyPressEvent(event)
            self._move_current(0, -1)
            return

        super().keyPressEvent(event)

    def _move_current(self, dr: int, dc: int) -> None:
        model = self.model()
        if model is None:
            return
        cur = self.currentIndex()
        r = cur.row() if cur.isValid() else 0
        c = cur.column() if cur.isValid() else 0
        nr = max(0, min(model.rowCount() - 1, r + dr))
        nc = max(0, min(model.columnCount() - 1, c + dc))
        nxt = model.index(nr, nc)
        self.setCurrentIndex(nxt)
        self.scrollTo(nxt)


# =============================================================================
# Qt Spreadsheet Tab Widget
# =============================================================================


class QtSpreadsheetTab(QWidget):
    """Standalone PySide6 spreadsheet editor tab backed by ``FormulaEngine``."""

    modifiedChanged = Signal(bool)
    selectionInfoChanged = Signal(str)

    DEFAULT_COL_WIDTH = 92
    DEFAULT_ROW_HEIGHT = 24

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.file_path: Optional[str] = None
        self.meta: Dict[str, Any] = {}
        self._modified: bool = False
        self._is_dark: bool = False
        self._accent: Optional[str] = None
        self._separators: List[QLabel] = []
        self._clipboard_origin: Optional[Tuple[int, int]] = None
        self._clipboard_text: str = ""
        self._clipboard_is_cut: bool = False

        self.model = FormulaTableModel(rows=200, cols=26, parent=self)
        self.model.sheetModified.connect(self._on_model_modified)
        self.model.dataChanged.connect(self._on_model_data_changed)

        self._setup_ui()
        self._setup_shortcuts()
        self._select_initial_cell()

    @property
    def engine(self) -> FormulaEngine:
        return self.model.engine

    def is_modified(self) -> bool:
        return self._modified

    # ------------------------------------------------------------------ UI

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # ---- Top Formatting & Structure Toolbar ------------------------
        tb = QHBoxLayout()
        tb.setSpacing(3)

        self.bold_btn = self._tb_btn("B", "Bold (toggle)", bold=True)
        self.bold_btn.clicked.connect(lambda: self._apply_style("bold", True, toggle=True))
        tb.addWidget(self.bold_btn)

        self.italic_btn = self._tb_btn("I", "Italic (toggle)", italic=True)
        self.italic_btn.clicked.connect(lambda: self._apply_style("italic", True, toggle=True))
        tb.addWidget(self.italic_btn)

        self._add_vsep(tb)

        for label, align in (("L", "left"), ("C", "center"), ("R", "right")):
            btn = self._tb_btn(label, f"Align {align}")
            btn.clicked.connect(lambda _c=False, a=align: self._apply_style("align", a))
            tb.addWidget(btn)

        self._add_vsep(tb)

        fill_btn = self._tb_btn("Fill", "Cell background color")
        fill_btn.clicked.connect(self._pick_fill_color)
        tb.addWidget(fill_btn)

        fg_btn = self._tb_btn("Text", "Cell text color")
        fg_btn.clicked.connect(self._pick_text_color)
        tb.addWidget(fg_btn)

        self._add_vsep(tb)

        curr_btn = self._tb_btn("$", "Format as Currency ($)")
        curr_btn.clicked.connect(lambda: self._apply_style("format", "currency"))
        tb.addWidget(curr_btn)

        pct_btn = self._tb_btn("%", "Format as Percent (%)")
        pct_btn.clicked.connect(lambda: self._apply_style("format", "percent"))
        tb.addWidget(pct_btn)

        dec_btn = self._tb_btn(".00", "Format with 2 decimal places")
        dec_btn.clicked.connect(lambda: self._apply_style("format", "fixed2"))
        tb.addWidget(dec_btn)

        self._add_vsep(tb)

        add_row_btn = self._tb_btn("+ Row", "Insert row below active cell")
        add_row_btn.clicked.connect(self._insert_row_below)
        tb.addWidget(add_row_btn)

        del_row_btn = self._tb_btn("- Row", "Delete selected row(s)")
        del_row_btn.clicked.connect(self._delete_selected_rows)
        tb.addWidget(del_row_btn)

        add_col_btn = self._tb_btn("+ Col", "Insert column right of active cell")
        add_col_btn.clicked.connect(self._insert_col_right)
        tb.addWidget(add_col_btn)

        del_col_btn = self._tb_btn("- Col", "Delete selected column(s)")
        del_col_btn.clicked.connect(self._delete_selected_cols)
        tb.addWidget(del_col_btn)

        self._add_vsep(tb)

        sort_az_btn = self._tb_btn("Sort A-Z", "Sort rows ascending by active column")
        sort_az_btn.clicked.connect(lambda: self.sort_active_column(ascending=True))
        tb.addWidget(sort_az_btn)

        sort_za_btn = self._tb_btn("Sort Z-A", "Sort rows descending by active column")
        sort_za_btn.clicked.connect(lambda: self.sort_active_column(ascending=False))
        tb.addWidget(sort_za_btn)

        self._add_vsep(tb)

        copy_md_btn = self._tb_btn("Copy Markdown Table", "Copy sheet as a Markdown table")
        copy_md_btn.clicked.connect(self._copy_markdown_table)
        tb.addWidget(copy_md_btn)

        tb.addStretch(1)
        root.addLayout(tb)

        # ---- Formula Bar -----------------------------------------------
        fx_row = QHBoxLayout()
        fx_row.setSpacing(6)

        self.cell_ref_label = QLabel("A1", self)
        self.cell_ref_label.setMinimumWidth(54)
        self.cell_ref_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        fx_row.addWidget(self.cell_ref_label)

        self._fx_badge = QLabel("fx", self)
        fx_row.addWidget(self._fx_badge)

        self.formula_edit = QLineEdit(self)
        self.formula_edit.setPlaceholderText("Enter value or formula (e.g. =SUM(A1:A10))")
        self.formula_edit.returnPressed.connect(self._commit_formula_bar)
        self.formula_edit.installEventFilter(self)
        fx_row.addWidget(self.formula_edit, 1)

        root.addLayout(fx_row)

        # ---- Inline Find Bar (Ctrl+F) ----------------------------------
        self.find_bar = QWidget(self)
        find_layout = QHBoxLayout(self.find_bar)
        find_layout.setContentsMargins(0, 2, 0, 2)
        find_layout.setSpacing(6)

        self._find_label = QLabel("Find:", self.find_bar)
        find_layout.addWidget(self._find_label)

        self.find_input = QLineEdit(self.find_bar)
        self.find_input.setPlaceholderText("Find value or formula...")
        self.find_input.returnPressed.connect(self._find_next)
        self.find_input.installEventFilter(self)
        find_layout.addWidget(self.find_input, 1)

        self.find_next_btn = QPushButton("Find Next", self.find_bar)
        self.find_next_btn.clicked.connect(self._find_next)
        find_layout.addWidget(self.find_next_btn)

        self.find_status_label = QLabel("", self.find_bar)
        find_layout.addWidget(self.find_status_label)

        self.find_close_btn = QToolButton(self.find_bar)
        self.find_close_btn.setText("×")
        self.find_close_btn.setToolTip("Close Find Bar (Esc)")
        self.find_close_btn.setAutoRaise(True)
        self.find_close_btn.clicked.connect(self.hide_find_bar)
        find_layout.addWidget(self.find_close_btn)

        self.find_bar.setVisible(False)
        esc_sc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self.find_bar)
        esc_sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        esc_sc.activated.connect(self.hide_find_bar)
        root.addWidget(self.find_bar)

        # ---- Main QTableView Grid --------------------------------------
        self.table_view = _SpreadsheetTableView(self)
        self.table_view.setModel(self.model)
        self.table_view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table_view.setAlternatingRowColors(False)
        self.table_view.horizontalHeader().setDefaultSectionSize(self.DEFAULT_COL_WIDTH)
        self.table_view.verticalHeader().setDefaultSectionSize(self.DEFAULT_ROW_HEIGHT)
        self.table_view.horizontalHeader().setSectionsClickable(True)
        self.table_view.verticalHeader().setSectionsClickable(True)

        sel_model = self.table_view.selectionModel()
        if sel_model is not None:
            sel_model.currentChanged.connect(self._on_selection_changed)
            sel_model.selectionChanged.connect(lambda _s, _d: self._emit_selection_info())

        self.table_view.deleteRequested.connect(self._clear_selected_cells)
        self.table_view.copyRequested.connect(self._copy_selection)
        self.table_view.cutRequested.connect(self._cut_selection)
        self.table_view.pasteRequested.connect(self._paste_clipboard)

        root.addWidget(self.table_view, 1)
        self.apply_theme(self._is_dark)

    def _tb_btn(
        self,
        text: str,
        tooltip: str,
        bold: bool = False,
        italic: bool = False,
    ) -> QToolButton:
        btn = QToolButton(self)
        btn.setText(text)
        btn.setToolTip(tooltip)
        btn.setAutoRaise(True)
        if bold or italic:
            f = btn.font()
            f.setBold(bold)
            f.setItalic(italic)
            btn.setFont(f)
        return btn

    def apply_theme(self, dark: bool, accent: Optional[str] = None) -> None:
        """Apply light or dark theme styling to spreadsheet formula bar and separators."""
        self._is_dark = bool(dark)
        self.model._is_dark = self._is_dark
        self._accent = (accent or "").strip() or None
        acc = self._accent
        if self._is_dark:
            ref_border = acc or "#334155"
            ref_fg = (
                acc
                if (acc and QColor(acc).isValid() and QColor(acc).lightness() >= 110)
                else "#e2e8f0"
            )
            self.cell_ref_label.setStyleSheet(
                f"QLabel {{ border: 1px solid {ref_border}; border-radius: 3px; padding: 2px 6px; "
                f"font-weight: bold; background: #1e293b; color: {ref_fg}; }}"
            )
            self._fx_badge.setStyleSheet("color: #94a3b8; font-style: italic; font-weight: bold;")
            sep_style = "color: #475569; padding: 0px 2px;"
        else:
            ref_border = acc or "#cbd5e1"
            ref_fg = (
                acc
                if (acc and QColor(acc).isValid() and QColor(acc).lightness() <= 145)
                else "#0f172a"
            )
            self.cell_ref_label.setStyleSheet(
                f"QLabel {{ border: 1px solid {ref_border}; border-radius: 3px; padding: 2px 6px; "
                f"font-weight: bold; background: #f8fafc; color: {ref_fg}; }}"
            )
            self._fx_badge.setStyleSheet("color: #64748b; font-style: italic; font-weight: bold;")
            sep_style = "color: #cbd5e1; padding: 0px 2px;"
        if acc:
            focus_css = f"QLineEdit:focus {{ border: 1px solid {acc}; }}"
            self.formula_edit.setStyleSheet(focus_css)
            self.find_input.setStyleSheet(focus_css)
        else:
            self.formula_edit.setStyleSheet("")
            self.find_input.setStyleSheet("")
        self.find_status_label.setStyleSheet(
            "color: #94a3b8;" if self._is_dark else "color: #64748b;"
        )
        for sep in self._separators:
            sep.setStyleSheet(sep_style)

    def _add_vsep(self, layout: QHBoxLayout) -> None:
        sep = QLabel("|", self)
        sep.setStyleSheet("color: #cbd5e1; padding: 0px 2px;")
        self._separators.append(sep)
        layout.addWidget(sep)

    def _setup_shortcuts(self) -> None:
        pass

    def _select_initial_cell(self) -> None:
        idx = self.model.index(0, 0)
        self.table_view.setCurrentIndex(idx)
        self._sync_formula_bar_from_current()
        self._emit_selection_info()

    # --------------------------------------------------------- Selection & Formula Bar

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            if obj is self.formula_edit:
                self._sync_formula_bar_from_current()
                self.table_view.setFocus()
                return True
            if obj is self.find_input:
                self.hide_find_bar()
                return True
        return super().eventFilter(obj, event)

    def show_find_bar(self) -> None:
        """Show and focus the inline Find Bar."""
        self.find_bar.setVisible(True)
        self.find_input.setFocus()
        self.find_input.selectAll()

    def hide_find_bar(self) -> None:
        """Hide the inline Find Bar and return focus to the table grid."""
        self.find_bar.setVisible(False)
        self.find_status_label.setText("")
        self.table_view.setFocus()

    def _find_next(self) -> None:
        """Jump to the next populated cell whose display value or raw formula matches query."""
        query = self.find_input.text().strip().lower()
        if not query:
            self.find_status_label.setText("")
            return

        matches: List[Tuple[int, int]] = []
        for r, c in sorted(self.engine.raw_cells.keys()):
            raw = self.engine.get_raw(r, c).lower()
            val = self.engine.get_value(r, c)
            st = self.engine.cell_styles.get((r, c), {})
            disp = format_cell_display(val, st).lower()
            if query in disp or query in raw:
                matches.append((r, c))

        if not matches:
            self.find_status_label.setText("No match")
            return

        cur = self.table_view.currentIndex()
        cur_pos = (cur.row(), cur.column()) if cur.isValid() else (-1, -1)
        target = next((coord for coord in matches if coord > cur_pos), None)
        wrapped = False
        if target is None:
            target = matches[0]
            wrapped = True

        self._restore_current_cell(target[0], target[1])
        self.table_view.scrollTo(self.model.index(target[0], target[1]))
        ref = cell_to_ref(target[0], target[1])
        self.find_status_label.setText(f"{ref} (wrapped)" if wrapped else ref)

    def _selected_coords(self) -> List[Tuple[int, int]]:
        sel_model = self.table_view.selectionModel()
        if sel_model is None:
            return [(0, 0)]
        indexes = sel_model.selectedIndexes()
        if indexes:
            return sorted({(i.row(), i.column()) for i in indexes})
        cur = self.table_view.currentIndex()
        if cur.isValid():
            return [(cur.row(), cur.column())]
        return [(0, 0)]

    def _selected_bounds(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        coords = self._selected_coords()
        min_r = min(r for r, _ in coords)
        max_r = max(r for r, _ in coords)
        min_c = min(c for _, c in coords)
        max_c = max(c for _, c in coords)
        return (min_r, min_c), (max_r, max_c)

    def _on_selection_changed(self, _current: QModelIndex, _previous: QModelIndex) -> None:
        self._sync_formula_bar_from_current()
        self._emit_selection_info()

    def _sync_formula_bar_from_current(self) -> None:
        cur = self.table_view.currentIndex()
        if not cur.isValid():
            self.cell_ref_label.setText("A1")
            self.formula_edit.setText("")
            return
        r, c = cur.row(), cur.column()
        self.cell_ref_label.setText(cell_to_ref(r, c))
        self.formula_edit.setText(self.engine.get_raw(r, c))

    def _emit_selection_info(self) -> None:
        (min_r, min_c), (max_r, max_c) = self._selected_bounds()
        if (min_r, min_c) == (max_r, max_c):
            ref = cell_to_ref(min_r, min_c)
            val = self.engine.get_value(min_r, min_c)
            st = self.engine.cell_styles.get((min_r, min_c), {})
            disp = format_cell_display(val, st)
            info = f"{ref}: {disp}" if disp else ref
        else:
            ref = f"{cell_to_ref(min_r, min_c)}:{cell_to_ref(max_r, max_c)}"
            nums: List[float] = []
            for r in range(min_r, max_r + 1):
                for c in range(min_c, max_c + 1):
                    v = self.engine.get_value(r, c)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        nums.append(float(v))
            if nums:
                total = sum(nums)
                avg = total / len(nums)
                info = f"{ref} | Count: {len(nums)} | Sum: {total:,.4g} | Avg: {avg:,.4g}"
            else:
                count = (max_r - min_r + 1) * (max_c - min_c + 1)
                info = f"{ref} ({count} cells)"
        self.selectionInfoChanged.emit(info)

    def _commit_formula_bar(self) -> None:
        cur = self.table_view.currentIndex()
        if not cur.isValid():
            cur = self.model.index(0, 0)
        self.model.setData(cur, self.formula_edit.text(), Qt.ItemDataRole.EditRole)
        self.table_view.setFocus()

    def _on_model_modified(self) -> None:
        if not self._modified:
            self._modified = True
            self.modifiedChanged.emit(True)
        self._sync_formula_bar_from_current()
        self._emit_selection_info()

    def _on_model_data_changed(self, _tl: QModelIndex, _br: QModelIndex, _roles=None) -> None:
        self._sync_formula_bar_from_current()
        self._emit_selection_info()

    # --------------------------------------------------------- Formatting & Structure

    def _apply_style(self, key: str, value: Any, toggle: bool = False) -> None:
        coords = self._selected_coords()
        self.model.apply_style_to_cells(coords, key, value, toggle=toggle)

    def _pick_fill_color(self) -> None:
        color = QColorDialog.getColor(QColor("#fef08a"), self, "Select Cell Fill Color")
        if color.isValid():
            self._apply_style("bg", color.name())

    def _pick_text_color(self) -> None:
        color = QColorDialog.getColor(QColor("#0f172a"), self, "Select Cell Text Color")
        if color.isValid():
            self._apply_style("fg", color.name())

    def _restore_current_cell(self, row: int, col: int) -> None:
        """Restore active index and selection to *(row, col)* and re-sync the formula bar."""
        r = max(0, min(self.model.rowCount() - 1, row))
        c = max(0, min(self.model.columnCount() - 1, col))
        idx = self.model.index(r, c)
        self.table_view.setCurrentIndex(idx)
        sel_model = self.table_view.selectionModel()
        if sel_model is not None:
            sel_model.select(idx, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        self._sync_formula_bar_from_current()
        self._emit_selection_info()

    def _insert_row_below(self) -> None:
        cur = self.table_view.currentIndex()
        r = cur.row() if cur.isValid() else (self.model.rowCount() - 1)
        c = cur.column() if cur.isValid() else 0
        self.model.structural_edit("row", r + 1, 1)
        self._restore_current_cell(r, c)

    def _delete_selected_rows(self) -> None:
        cur = self.table_view.currentIndex()
        r = cur.row() if cur.isValid() else 0
        c = cur.column() if cur.isValid() else 0
        (min_r, _), (max_r, _) = self._selected_bounds()
        count = max_r - min_r + 1
        self.model.structural_edit("row", min_r, -count)
        target_r = r if r < min_r else (min_r if r <= max_r else r - count)
        self._restore_current_cell(target_r, c)

    def _insert_col_right(self) -> None:
        cur = self.table_view.currentIndex()
        r = cur.row() if cur.isValid() else 0
        c = cur.column() if cur.isValid() else (self.model.columnCount() - 1)
        self.model.structural_edit("col", c + 1, 1)
        self._restore_current_cell(r, c)

    def _delete_selected_cols(self) -> None:
        cur = self.table_view.currentIndex()
        r = cur.row() if cur.isValid() else 0
        c = cur.column() if cur.isValid() else 0
        (_, min_c), (_, max_c) = self._selected_bounds()
        count = max_c - min_c + 1
        self.model.structural_edit("col", min_c, -count)
        target_c = c if c < min_c else (min_c if c <= max_c else c - count)
        self._restore_current_cell(r, target_c)

    def sort_active_column(self, ascending: bool = True) -> bool:
        """Sort rows on the active column ascending (*A-Z*) or descending (*Z-A*)."""
        cur = self.table_view.currentIndex()
        active_col = cur.column() if cur.isValid() else 0
        bounds = self._selected_bounds()
        freeze_top = bool(self.meta.get("freeze_top_row", False))
        return self.model.sort_by_column(
            active_col=active_col,
            ascending=ascending,
            bounds=bounds,
            freeze_top_row=freeze_top,
        )

    def _copy_markdown_table(self) -> None:
        md = engine_to_markdown_table(
            self.engine,
            max_rows=self.model.rowCount(),
            max_cols=self.model.columnCount(),
        )
        if not md:
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(md)

    # --------------------------------------------------------- Clipboard & Undo

    def undo(self) -> None:
        self.model.undo()

    def redo(self) -> None:
        self.model.redo()

    def _clear_selected_cells(self) -> None:
        coords = self._selected_coords()
        updates = {coord: "" for coord in coords}
        self.model.set_cells_batch(updates)

    def _copy_selection(self) -> None:
        (min_r, min_c), (max_r, max_c) = self._selected_bounds()
        lines = []
        for r in range(min_r, max_r + 1):
            row_vals = [self.engine.get_raw(r, c) for c in range(min_c, max_c + 1)]
            lines.append("\t".join(row_vals))
        copied_text = "\n".join(lines)
        self._clipboard_origin = (min_r, min_c)
        self._clipboard_text = copied_text
        self._clipboard_is_cut = False
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(copied_text)

    def _cut_selection(self) -> None:
        self._copy_selection()
        self._clipboard_is_cut = True
        self._clear_selected_cells()

    def _paste_clipboard(self) -> None:
        cb = QApplication.clipboard()
        if cb is None:
            return
        text = cb.text()
        if not text:
            return
        norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
        if norm_text.endswith("\n"):
            norm_text = norm_text[:-1]
        cur = self.table_view.currentIndex()
        start_r = cur.row() if cur.isValid() else 0
        start_c = cur.column() if cur.isValid() else 0

        is_internal_copy = (
            self._clipboard_origin is not None
            and norm_text == self._clipboard_text
            and not self._clipboard_is_cut
        )
        rows_lines = norm_text.split("\n")
        updates: Dict[Tuple[int, int], str] = {}

        if is_internal_copy and len(rows_lines) == 1 and "\t" not in rows_lines[0]:
            coords = self._selected_coords()
            src_r, src_c = self._clipboard_origin
            raw_val = rows_lines[0]
            if len(coords) > 1:
                for r, c in coords:
                    val = (
                        shift_formula_references(raw_val, r - src_r, c - src_c)
                        if raw_val.startswith("=")
                        else raw_val
                    )
                    updates[(r, c)] = val
            else:
                dr = start_r - src_r
                dc = start_c - src_c
                val = (
                    shift_formula_references(raw_val, dr, dc)
                    if raw_val.startswith("=") and (dr != 0 or dc != 0)
                    else raw_val
                )
                updates[(start_r, start_c)] = val
        else:
            if is_internal_copy:
                dr = start_r - self._clipboard_origin[0]
                dc = start_c - self._clipboard_origin[1]
            else:
                dr, dc = 0, 0
            for r_off, line in enumerate(rows_lines):
                for c_off, val in enumerate(line.split("\t")):
                    if isinstance(val, str) and val.startswith("=") and (dr != 0 or dc != 0):
                        val = shift_formula_references(val, dr, dc)
                    updates[(start_r + r_off, start_c + c_off)] = val

        if self._clipboard_is_cut and norm_text == self._clipboard_text:
            self._clipboard_is_cut = False
        self.model.set_cells_batch(updates)

    def _reset_header_sizes(self) -> None:
        """Reset all horizontal and vertical header section sizes to defaults."""
        h_hdr = self.table_view.horizontalHeader()
        v_hdr = self.table_view.verticalHeader()
        h_hdr.setDefaultSectionSize(self.DEFAULT_COL_WIDTH)
        v_hdr.setDefaultSectionSize(self.DEFAULT_ROW_HEIGHT)
        for c in range(self.model.columnCount()):
            h_hdr.resizeSection(c, self.DEFAULT_COL_WIDTH)
        for r in range(self.model.rowCount()):
            v_hdr.resizeSection(r, self.DEFAULT_ROW_HEIGHT)

    # --------------------------------------------------------- Public File & AI API

    def load_file(self, filepath: str) -> bool:
        """Load ``.xlsx/.csv/.tsv/.mdsheet`` into the model."""
        try:
            engine, meta = load_spreadsheet_to_engine(filepath)
        except Exception as exc:
            QMessageBox.critical(self, "Load Spreadsheet Failed", str(exc))
            return False

        _, _, max_r, max_c = engine.get_bounding_box()
        rows = max(200, max_r + 25)
        cols = max(26, max_c + 6)
        self.meta = dict(meta or {})
        self.file_path = filepath
        self.model.reset_sheet(engine, rows=rows, cols=cols)
        self._reset_header_sizes()

        # Apply saved column widths / row heights
        h_hdr = self.table_view.horizontalHeader()
        for c_idx, px in (self.meta.get("col_widths") or {}).items():
            try:
                ci = int(c_idx)
                if 0 <= ci < cols and int(px) > 10:
                    h_hdr.resizeSection(ci, int(px))
            except (TypeError, ValueError):
                pass
        v_hdr = self.table_view.verticalHeader()
        for r_idx, px in (self.meta.get("row_heights") or {}).items():
            try:
                ri = int(r_idx)
                if 0 <= ri < rows and int(px) > 10:
                    v_hdr.resizeSection(ri, int(px))
            except (TypeError, ValueError):
                pass

        self._modified = False
        self.modifiedChanged.emit(False)
        self._select_initial_cell()
        return True

    def save_file(self, filepath: str) -> bool:
        """Save the spreadsheet model to ``.xlsx/.csv/.tsv/.mdsheet``."""
        h_hdr = self.table_view.horizontalHeader()
        v_hdr = self.table_view.verticalHeader()
        col_widths = {}
        for c in range(self.model.columnCount()):
            w = h_hdr.sectionSize(c)
            if w != h_hdr.defaultSectionSize():
                col_widths[c] = w
        row_heights = {}
        for r in range(self.model.rowCount()):
            h = v_hdr.sectionSize(r)
            if h != v_hdr.defaultSectionSize():
                row_heights[r] = h

        self.meta["col_widths"] = col_widths
        self.meta["row_heights"] = row_heights

        try:
            ok = save_engine_to_spreadsheet(self.engine, filepath, self.meta)
        except Exception as exc:
            QMessageBox.critical(self, "Save Spreadsheet Failed", str(exc))
            return False

        if ok:
            self.file_path = filepath
            self._modified = False
            self.modifiedChanged.emit(False)
        return bool(ok)

    def new_empty(self, rows: int = 100, cols: int = 26) -> None:
        """Reset to an empty spreadsheet of size ``rows`` x ``cols``."""
        self.file_path = None
        self.meta = {}
        self.model.reset_sheet(FormulaEngine(), rows=rows, cols=cols)
        self._reset_header_sizes()
        self.find_status_label.setText("")
        self._modified = False
        self.modifiedChanged.emit(False)
        self._select_initial_cell()

    def get_ai_context(self) -> str:
        """Serialize active spreadsheet cells, formulas, and selection for AI context."""
        name = os.path.basename(self.file_path) if self.file_path else "Untitled Sheet"
        lines = [f"# Spreadsheet: {name}"]

        (sel_min_r, sel_min_c), (sel_max_r, sel_max_c) = self._selected_bounds()
        sel_coord = f"{cell_to_ref(sel_min_r, sel_min_c)}:{cell_to_ref(sel_max_r, sel_max_c)}"
        lines.append(f"Active Selection: {sel_coord}")

        populated = list(self.engine.raw_cells.keys())
        if not populated:
            lines.append("[Spreadsheet is currently empty]")
        else:
            _, _, max_r, max_c = self.engine.get_bounding_box()
            lines.append(
                f"Dimensions: Rows 1 to {max_r + 1}, Columns A to {col_index_to_letter(max_c)}"
            )
            lines.append("")
            md_table = engine_to_markdown_table(self.engine, max_rows=200, max_cols=26)
            if md_table:
                lines.append(md_table)

            formula_lines = []
            for r, c in sorted(populated):
                raw = self.engine.get_raw(r, c)
                if isinstance(raw, str) and raw.startswith("="):
                    val = self.engine.get_value(r, c)
                    formula_lines.append(f"- {cell_to_ref(r, c)}: `{raw}` => {val}")
            if formula_lines:
                lines.append("")
                lines.append("### Active Formulas:")
                lines.extend(formula_lines)

        lines.append("")
        lines.append("### Instructions for Editing or Populating the Spreadsheet:")
        lines.append("Provide updates inside a fenced `spreadsheet-edits` block as `CELL: VALUE_OR_FORMULA`.")
        lines.append("```spreadsheet-edits")
        lines.append("C3: 0.8")
        lines.append("D3: =AVERAGE(C2:C10)")
        lines.append("```")
        return "\n".join(lines)

    def apply_ai_patch(self, ai_text: str) -> Tuple[int, str]:
        """Parse AI cell patches with ``SpreadsheetPatchParser`` and confirm via Qt dialog."""
        patches = SpreadsheetPatchParser.parse_patches(ai_text or "")
        if not patches:
            return 0, "No spreadsheet cell edits found in AI reply."

        dlg = _SpreadsheetDiffQtDialog(self, self.engine, patches)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return 0, "Cancelled."

        selected = dlg.selected_patches()
        if not selected:
            return 0, "No edits selected."

        updates: Dict[Tuple[int, int], str] = {}
        for coord, val in selected.items():
            pos = parse_cell_ref(coord)
            if pos is not None:
                updates[pos] = val

        if not updates:
            return 0, "No valid cell coordinates selected."

        applied = self.model.set_cells_batch(updates)
        return applied, f"Applied {applied} cell edit(s)."
