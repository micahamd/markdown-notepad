"""Headless core package for document ASTs, DOCX/Markdown conversion, AI suggestions, and spreadsheet I/O."""

from core.ai_suggestions import (
    compute_track_change_hunks,
    extract_ai_rewrite_text,
)
from core.docx_ast import (
    DEFAULT_PAGE_SETUP,
    MARGIN_INCHES,
    PAGE_DIMENSIONS,
    docx_to_prosemirror,
    prosemirror_to_docx,
)
from core.markdown_ast import (
    import_any_document_to_prosemirror,
    markdown_to_prosemirror,
    prosemirror_to_markdown,
)
from core.spreadsheet_io import (
    engine_to_markdown_table,
    load_spreadsheet_to_engine,
    save_engine_to_spreadsheet,
)

__all__ = [
    'DEFAULT_PAGE_SETUP',
    'MARGIN_INCHES',
    'PAGE_DIMENSIONS',
    'docx_to_prosemirror',
    'prosemirror_to_docx',
    'markdown_to_prosemirror',
    'prosemirror_to_markdown',
    'import_any_document_to_prosemirror',
    'extract_ai_rewrite_text',
    'compute_track_change_hunks',
    'load_spreadsheet_to_engine',
    'save_engine_to_spreadsheet',
    'engine_to_markdown_table',
]
