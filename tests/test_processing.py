"""Tests for document extraction and chunking."""

from __future__ import annotations

from pathlib import Path

from rag.processing import (
    chunk_text,
    extract_pdf_text,
    is_supported_filename,
    process_document,
    process_document_path,
)


def test_supported_filenames() -> None:
    """PDF and common text extensions should be accepted."""
    assert is_supported_filename("doc.pdf")
    assert is_supported_filename("notes.txt")
    assert is_supported_filename("readme.md")
    assert not is_supported_filename("image.png")


def test_process_text_document() -> None:
    """Plain text should yield fulltext and at least one chunk."""
    fulltext, chunks = process_document("hello.txt", b"alpha beta gamma")
    assert "alpha beta gamma" in fulltext
    assert len(chunks) >= 1
    assert chunks[0]["text"]


def test_chunk_text_respects_size() -> None:
    """Chunking should split long strings near the requested size."""
    text = "x" * 2500
    chunks = chunk_text(text, chunk_size=1000)
    assert len(chunks) == 3
    assert all(len(c["text"]) <= 1000 for c in chunks)


def test_process_document_path_reads_text_from_disk(tmp_path: Path) -> None:
    """Path ingest should not require the caller to hold file bytes."""
    path = tmp_path / "hello.txt"
    path.write_text("alpha beta gamma", encoding="utf-8")
    fulltext, chunks = process_document_path("hello.txt", path)
    assert "alpha beta gamma" in fulltext
    assert chunks


def test_extract_pdf_text_opens_path(tmp_path: Path) -> None:
    """PDF extraction should open a file path instead of ``BytesIO(data)``."""
    pdf_data = (
        b"%PDF-1.0\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/MediaBox[0 0 3 3]>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
        b"0000000052 00000 n \n0000000101 00000 n \n"
        b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n149\n%%EOF\n"
    )
    path = tmp_path / "blank.pdf"
    path.write_bytes(pdf_data)
    fulltext, pages = extract_pdf_text(path)
    assert isinstance(fulltext, str)
    assert pages
