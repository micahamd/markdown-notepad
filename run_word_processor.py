"""Launcher script for the PySide6 MarkItDown Word & Spreadsheet Processor."""

from pathlib import Path
import sys

_ROOT_DIR = str(Path(__file__).resolve().parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from qt_app.main import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
