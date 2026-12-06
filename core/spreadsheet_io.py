"""Headless spreadsheet I/O helpers reusing FormulaEngine and coordinate utilities."""

import csv
import io
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple


def _st_module():
    """Import spreadsheet_tab symbols lazily to keep module import headless and conflict-free."""
    import spreadsheet_tab as st
    return st


def _normalize_hex_color(val: Optional[str]) -> Optional[str]:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    if not s.startswith('#'):
        return None
    body = s[1:]
    if len(body) == 3 and re.fullmatch(r'[0-9a-fA-F]{3}', body):
        body = ''.join(ch * 2 for ch in body)
    if len(body) == 6 and re.fullmatch(r'[0-9a-fA-F]{6}', body):
        return f'#{body.lower()}'
    return None


def _extract_xlsx_rgb(color_obj) -> Optional[str]:
    if color_obj is None or getattr(color_obj, 'type', None) != 'rgb':
        return None
    rgb = str(getattr(color_obj, 'rgb', '') or '').strip()
    if len(rgb) == 8 and rgb != '00000000':
        return _normalize_hex_color('#' + rgb[2:])
    if len(rgb) == 6:
        return _normalize_hex_color('#' + rgb)
    return None


_XLSX_NUMBER_RE = re.compile(r'^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$')


def _xlsx_value_from_raw(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    if raw.startswith('='):
        return raw
    if raw.startswith("'"):
        return raw[1:]
    txt = raw.strip()
    if _XLSX_NUMBER_RE.match(txt):
        try:
            if re.fullmatch(r'-?(0|[1-9][0-9]*)', txt):
                return int(txt)
            val = float(txt)
            return val if math.isfinite(val) else raw
        except ValueError:
            return raw
    return raw


def _split_md_pipe_row(line: str) -> List[str]:
    s = line.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|') and not s.endswith('\\|'):
        s = s[:-1]
    return [c.strip().replace(r'\|', '|') for c in re.split(r'(?<!\\)\|', s)]


def _is_md_pipe_sep(line: str) -> bool:
    if '|' not in line:
        return False
    cells = _split_md_pipe_row(line)
    while cells and not cells[-1].strip():
        cells.pop()
    return bool(cells) and all(bool(re.fullmatch(r':?-{1,}:?', c.strip())) for c in cells)


def _format_cell_display(val: Any, style: Optional[Dict[str, Any]] = None) -> str:
    if val is None or val == '':
        return ''
    st = style or {}
    fmt = st.get('format', 'general')
    dec_places = st.get('decimal_places')

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if fmt == 'currency':
            dp = int(dec_places) if isinstance(dec_places, int) and dec_places >= 0 else 2
            if val < 0:
                return f'-${abs(val):,.{dp}f}'
            return f'${val:,.{dp}f}'
        if fmt == 'percent':
            dp = int(dec_places) if isinstance(dec_places, int) and dec_places >= 0 else 1
            return f'{val * 100:.{dp}f}%'
        if fmt == 'fixed2':
            return f'{val:,.2f}'
        if isinstance(dec_places, int) and dec_places >= 0:
            return f'{val:,.{dec_places}f}'
        if isinstance(val, float):
            if val.is_integer():
                return str(int(val))
            formatted = f'{val:.4f}'.rstrip('0').rstrip('.')
            return '0' if formatted == '-0' else formatted
        return str(val)
    return str(val)


def load_spreadsheet_to_engine(filepath: str) -> Tuple[Any, Dict[str, Any]]:
    """Load .xlsx/.xls/.csv/.tsv/.mdsheet into a FormulaEngine and metadata dict."""
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f'Spreadsheet file not found: {filepath}')

    st_mod = _st_module()
    FormulaEngine = st_mod.FormulaEngine
    col_letter_to_index = st_mod.col_letter_to_index
    parse_cell_ref = st_mod.parse_cell_ref
    OPENPYXL_AVAILABLE = st_mod.OPENPYXL_AVAILABLE

    engine = FormulaEngine()
    meta: Dict[str, Any] = {
        'col_widths': {},
        'row_heights': {},
        'freeze_top_row': False,
        'freeze_panes': None,
        'frozen_row': 0,
        'frozen_col': 0,
        'default_wrap': False,
        'sheet_name': 'Sheet1',
    }

    ext = os.path.splitext(filepath)[1].lower()

    if ext == '.xls':
        raise ValueError("Legacy binary .xls format is not supported; save as .xlsx or .csv.")

    if ext in ('.xlsx', '.xlsm'):
        if not OPENPYXL_AVAILABLE:
            raise RuntimeError('openpyxl is required to load Excel spreadsheets.')
        import openpyxl
        try:
            from openpyxl.worksheet.formula import ArrayFormula
        except Exception:
            ArrayFormula = None

        wb = openpyxl.load_workbook(filepath, data_only=False)
        try:
            sheet = wb.active
            meta['sheet_name'] = sheet.title or 'Sheet1'

            for r_idx, row in enumerate(sheet.iter_rows(values_only=False)):
                for c_idx, cell in enumerate(row):
                    if cell.value is not None:
                        raw_cell_val = cell.value
                        if ArrayFormula is not None and isinstance(raw_cell_val, ArrayFormula):
                            cell_str = getattr(raw_cell_val, 'text', str(raw_cell_val))
                            if not isinstance(cell_str, str):
                                cell_str = str(cell_str)
                        elif hasattr(raw_cell_val, 'text') and not isinstance(raw_cell_val, str):
                            cell_str = str(getattr(raw_cell_val, 'text', str(raw_cell_val)))
                        else:
                            cell_str = str(raw_cell_val)
                        if getattr(cell, 'data_type', None) == 's' and isinstance(raw_cell_val, str):
                            s_stripped = raw_cell_val.strip()
                            if raw_cell_val.startswith(('=', "'")) or re.fullmatch(
                                r'[+-]?0[0-9]+(?:\.[0-9]+)?', s_stripped
                            ):
                                cell_str = "'" + raw_cell_val
                        engine.set_cell(r_idx, c_idx, cell_str)
                    st: Dict[str, Any] = {}
                    fill = getattr(cell, 'fill', None)
                    if fill is not None and getattr(fill, 'fill_type', None) == 'solid':
                        bg_hex = (
                            _extract_xlsx_rgb(getattr(fill, 'fgColor', None))
                            or _extract_xlsx_rgb(getattr(fill, 'start_color', None))
                        )
                        if bg_hex:
                            st['bg'] = bg_hex
                    fnt = getattr(cell, 'font', None)
                    if fnt is not None:
                        if getattr(fnt, 'bold', False):
                            st['bold'] = True
                        if getattr(fnt, 'italic', False):
                            st['italic'] = True
                        ul = getattr(fnt, 'underline', None)
                        if ul and ul != 'none':
                            st['underline'] = True
                        fg_hex = _extract_xlsx_rgb(getattr(fnt, 'color', None))
                        if fg_hex:
                            st['fg'] = fg_hex
                    al = getattr(cell, 'alignment', None)
                    if al is not None:
                        horiz = getattr(al, 'horizontal', None)
                        if horiz in ('left', 'center', 'right'):
                            st['align'] = horiz
                        if getattr(al, 'wrap_text', False):
                            st['wrap'] = True
                    nf = str(getattr(cell, 'number_format', '') or '')
                    if '$' in nf:
                        st['format'] = 'currency'
                    elif '%' in nf:
                        st['format'] = 'percent'
                    elif '0.00' in nf:
                        st['format'] = 'fixed2'
                    if st:
                        engine.cell_styles[(r_idx, c_idx)] = st

            for col_key, dim in sheet.column_dimensions.items():
                if dim.width is None:
                    continue
                px = max(36, min(600, int(round(float(dim.width) * 7.5))))
                c_min = getattr(dim, 'min', None)
                c_max = getattr(dim, 'max', None)
                if isinstance(c_min, int) and isinstance(c_max, int) and c_min >= 1 and c_max >= c_min:
                    for c_one in range(c_min, min(c_max + 1, c_min + 256)):
                        meta['col_widths'][c_one - 1] = px
                else:
                    try:
                        c_idx = col_letter_to_index(str(col_key))
                        meta['col_widths'][c_idx] = px
                    except ValueError:
                        pass

            for row_idx_1, dim in sheet.row_dimensions.items():
                if dim.height is not None and isinstance(row_idx_1, int) and row_idx_1 >= 1:
                    meta['row_heights'][row_idx_1 - 1] = max(16, min(400, int(round(float(dim.height) * 96.0 / 72.0))))

            fp = sheet.freeze_panes
            if fp:
                fp_str = fp if isinstance(fp, str) else getattr(fp, 'coordinate', str(fp))
                meta['freeze_panes'] = fp_str
                pos = parse_cell_ref(fp_str)
                if pos:
                    meta['frozen_row'], meta['frozen_col'] = pos
                    meta['freeze_top_row'] = pos[0] >= 1
        finally:
            wb.close()

        engine.recalculate_all()
        return engine, meta

    if ext in ('.csv', '.tsv'):
        delim = '\t' if ext == '.tsv' else ','
        with open(filepath, 'r', encoding='utf-8-sig', errors='replace') as f:
            reader = csv.reader(f, delimiter=delim)
            for r_idx, row in enumerate(reader):
                for c_idx, val in enumerate(row):
                    if val != '':
                        engine.set_cell(r_idx, c_idx, val)
        engine.recalculate_all()
        return engine, meta

    if ext == '.mdsheet':
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        stripped = content.strip()
        if stripped.startswith('{'):
            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict) and data.get('type') == 'spreadsheet':
                for k, val in data.get('cells', {}).items():
                    r_s, c_s = str(k).split(',')
                    engine.set_cell(int(r_s), int(c_s), val)
                for k, s in data.get('styles', {}).items():
                    r_s, c_s = str(k).split(',')
                    engine.cell_styles[(int(r_s), int(c_s))] = dict(s)
                meta['sheet_name'] = str(data.get('sheet_name') or 'Sheet1')
                meta['col_widths'] = {int(k): v for k, v in data.get('col_widths', {}).items()}
                meta['row_heights'] = {int(k): v for k, v in data.get('row_heights', {}).items()}
                meta['freeze_top_row'] = bool(data.get('freeze_top_row', False))
                meta['frozen_row'] = max(0, int(data.get('frozen_row') or (1 if meta['freeze_top_row'] else 0)))
                meta['frozen_col'] = max(0, int(data.get('frozen_col') or 0))
                if data.get('freeze_panes'):
                    meta['freeze_panes'] = str(data.get('freeze_panes'))
                elif meta['frozen_row'] > 0 or meta['frozen_col'] > 0:
                    meta['freeze_panes'] = st_mod.cell_to_ref(meta['frozen_row'], meta['frozen_col'])
                meta['default_wrap'] = bool(data.get('default_wrap', False))
                engine.recalculate_all()
                return engine, meta

        # Markdown pipe table fallback
        lines = [ln for ln in stripped.splitlines() if ln.strip()]
        if lines and '|' in lines[0]:
            r_out = 0
            for idx, ln in enumerate(lines):
                if idx == 1 and _is_md_pipe_sep(ln):
                    continue
                if '|' not in ln:
                    continue
                for c_idx, val in enumerate(_split_md_pipe_row(ln)):
                    if val != '':
                        engine.set_cell(r_out, c_idx, val)
                r_out += 1
            engine.recalculate_all()
            return engine, meta

        # CSV/TSV fallback inside .mdsheet
        delim = '\t' if '\t' in content and content.count('\t') >= content.count(',') else ','
        for r_idx, row in enumerate(csv.reader(io.StringIO(content), delimiter=delim)):
            for c_idx, val in enumerate(row):
                if val != '':
                    engine.set_cell(r_idx, c_idx, val)
        engine.recalculate_all()
        return engine, meta

    raise ValueError(f'Unsupported spreadsheet extension: {ext}')


def save_engine_to_spreadsheet(
    engine: Any,
    filepath: str,
    meta: Optional[Dict[str, Any]] = None,
) -> bool:
    """Save FormulaEngine and metadata to .xlsx, .csv, .tsv, or .mdsheet."""
    st_mod = _st_module()
    col_index_to_letter = st_mod.col_index_to_letter
    cell_to_ref = st_mod.cell_to_ref
    OPENPYXL_AVAILABLE = st_mod.OPENPYXL_AVAILABLE

    eff_meta = meta or {}
    ext = os.path.splitext(filepath)[1].lower()

    if ext == '.xlsx':
        if not OPENPYXL_AVAILABLE:
            raise RuntimeError('openpyxl is required to save Excel spreadsheets.')
        import openpyxl
        from openpyxl.styles import Alignment as OpenpyxlAlignment
        from openpyxl.styles import Font as OpenpyxlFont
        from openpyxl.styles import PatternFill

        wb = openpyxl.Workbook()
        ws = wb.active
        if eff_meta.get('sheet_name'):
            ws.title = str(eff_meta['sheet_name'])[:31]

        all_coords = set(engine.raw_cells.keys()) | set(engine.cell_styles.keys())
        for r, c in sorted(all_coords):
            ws_cell = ws.cell(row=r + 1, column=c + 1)
            if (r, c) in engine.raw_cells:
                raw_val = engine.raw_cells[(r, c)]
                if isinstance(raw_val, str) and raw_val.startswith("'"):
                    ws_cell.value = raw_val[1:]
                    ws_cell.data_type = 's'
                    ws_cell.quotePrefix = True
                else:
                    ws_cell.value = _xlsx_value_from_raw(raw_val)
            st = engine.cell_styles.get((r, c), {})
            if not st:
                continue
            bg_hex = _normalize_hex_color(st.get('bg'))
            if bg_hex:
                bg8 = 'FF' + bg_hex[1:].upper()
                ws_cell.fill = PatternFill(fill_type='solid', start_color=bg8, end_color=bg8)
            font_kwargs: Dict[str, Any] = {}
            if st.get('bold'):
                font_kwargs['bold'] = True
            if st.get('italic'):
                font_kwargs['italic'] = True
            if st.get('underline'):
                font_kwargs['underline'] = 'single'
            fg_hex = _normalize_hex_color(st.get('fg'))
            if fg_hex:
                font_kwargs['color'] = 'FF' + fg_hex[1:].upper()
            if font_kwargs:
                ws_cell.font = OpenpyxlFont(**font_kwargs)
            align_kwargs: Dict[str, Any] = {}
            if st.get('align') in ('left', 'center', 'right'):
                align_kwargs['horizontal'] = st['align']
            if st.get('wrap'):
                align_kwargs['wrap_text'] = True
            if align_kwargs:
                ws_cell.alignment = OpenpyxlAlignment(**align_kwargs)
            fmt = st.get('format')
            dp = st.get('decimal_places')
            dp_int = int(dp) if isinstance(dp, int) and dp >= 0 else None
            if fmt == 'currency':
                dec_s = f'.{"0" * dp_int}' if (dp_int is not None and dp_int > 0) else ('' if dp_int == 0 else '.00')
                ws_cell.number_format = f'$#,##0{dec_s}'
            elif fmt == 'percent':
                dec_s = f'.{"0" * dp_int}' if (dp_int is not None and dp_int > 0) else ('' if dp_int == 0 else '.0')
                ws_cell.number_format = f'0{dec_s}%'
            elif fmt == 'fixed2':
                ws_cell.number_format = '#,##0.00'
            elif dp_int is not None:
                dec_s = f'.{"0" * dp_int}' if dp_int > 0 else ''
                ws_cell.number_format = f'#,##0{dec_s}'

        for c_idx, px in (eff_meta.get('col_widths') or {}).items():
            try:
                ci = int(c_idx)
                if ci >= 0 and px:
                    ws.column_dimensions[col_index_to_letter(ci)].width = round(float(px) / 7.5, 2)
            except (TypeError, ValueError):
                pass

        for r_idx, px in (eff_meta.get('row_heights') or {}).items():
            try:
                ri = int(r_idx)
                if ri >= 0 and px:
                    ws.row_dimensions[ri + 1].height = round(float(px) * 72.0 / 96.0, 1)
            except (TypeError, ValueError):
                pass

        freeze_panes = eff_meta.get('freeze_panes')
        if freeze_panes:
            ws.freeze_panes = str(freeze_panes)
        elif eff_meta.get('frozen_row') or eff_meta.get('frozen_col'):
            fr = max(0, int(eff_meta.get('frozen_row') or 0))
            fc = max(0, int(eff_meta.get('frozen_col') or 0))
            if fr > 0 or fc > 0:
                ws.freeze_panes = cell_to_ref(fr, fc)
        elif eff_meta.get('freeze_top_row'):
            ws.freeze_panes = 'A2'

        wb.save(filepath)
        return True

    if ext in ('.csv', '.tsv'):
        delim = '\t' if ext == '.tsv' else ','
        populated = list(engine.raw_cells.keys())
        max_r = max((r for r, _ in populated), default=0)
        max_c = max((c for _, c in populated), default=0)
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=delim)
            for r in range(max_r + 1):
                writer.writerow([engine.get_raw(r, c) for c in range(max_c + 1)])
        return True

    if ext == '.mdsheet':
        data = {
            'type': 'spreadsheet',
            'sheet_name': str(eff_meta.get('sheet_name') or 'Sheet1'),
            'cells': {f'{r},{c}': val for (r, c), val in engine.raw_cells.items()},
            'col_widths': eff_meta.get('col_widths') or {},
            'row_heights': eff_meta.get('row_heights') or {},
            'styles': {f'{r},{c}': s for (r, c), s in engine.cell_styles.items()},
            'freeze_top_row': bool(eff_meta.get('freeze_top_row', False)),
            'frozen_row': max(0, int(eff_meta.get('frozen_row') or 0)),
            'frozen_col': max(0, int(eff_meta.get('frozen_col') or 0)),
            'freeze_panes': eff_meta.get('freeze_panes'),
            'default_wrap': bool(eff_meta.get('default_wrap', False)),
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(json.dumps(data, indent=2))
        return True

    return False


def engine_to_markdown_table(
    engine: Any,
    max_rows: int = 200,
    max_cols: int = 26,
) -> str:
    """Render evaluated FormulaEngine cells as a formatted Markdown pipe table."""
    if not engine or not getattr(engine, 'raw_cells', None):
        return ''
    if not engine.computed_values and engine.raw_cells:
        engine.recalculate_all()

    min_r, min_c, max_r, max_c = engine.get_bounding_box()
    end_r = min(max_r, min_r + max(0, max_rows - 1))
    end_c = min(max_c, min_c + max(0, max_cols - 1))

    rows_text: List[List[str]] = []
    for r in range(min_r, end_r + 1):
        row_cells: List[str] = []
        for c in range(min_c, end_c + 1):
            val = engine.get_value(r, c)
            st = engine.cell_styles.get((r, c))
            cell_str = _format_cell_display(val, st).replace('\n', ' ').replace('|', r'\|').strip()
            row_cells.append(cell_str)
        rows_text.append(row_cells)

    if not rows_text:
        return ''

    num_cols = end_c - min_c + 1
    col_widths = [
        max(3, max(len(row[c]) for row in rows_text))
        for c in range(num_cols)
    ]

    lines: List[str] = []
    for r_idx, row in enumerate(rows_text):
        padded = [row[c].ljust(col_widths[c]) for c in range(num_cols)]
        lines.append('| ' + ' | '.join(padded) + ' |')
        if r_idx == 0:
            seps = ['-' * col_widths[c] for c in range(num_cols)]
            lines.append('| ' + ' | '.join(seps) + ' |')
    return '\n'.join(lines)
