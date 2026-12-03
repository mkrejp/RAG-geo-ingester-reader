"""Open PDFs from a filesystem path or in-memory bytes without a forced copy."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

PdfSource = Union[bytes, bytearray, memoryview, str, Path]


def is_pdf_bytes(source: PdfSource) -> bool:
    """Return whether ``source`` is in-memory PDF bytes."""
    return isinstance(source, (bytes, bytearray, memoryview))


def open_pymupdf(source: PdfSource) -> Any:
    """Open a PDF with PyMuPDF from a path (preferred) or a bytes buffer.

    Path opens use ``fitz.open(path)`` so the library can memory-map the file
    instead of duplicating the whole document in RAM.
    """
    try:
        import pymupdf as fitz
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "PyMuPDF (pymupdf) is required for PDF image extraction"
        ) from exc
    if isinstance(source, (bytes, bytearray, memoryview)):
        return fitz.open(stream=bytes(source), filetype="pdf")
    return fitz.open(str(source))
