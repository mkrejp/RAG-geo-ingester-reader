"""Unit tests for search-hit source_url fallback and page aliases."""

from __future__ import annotations

from typing import Any

from rag.search_hits import (
    attach_source_url_and_page,
    resolved_page_number,
    resolved_source_url,
)


def test_resolved_source_url_prefers_item_then_document() -> None:
    """Item-specific source_url wins; empty falls back to the document."""
    assert (
        resolved_source_url(
            {"source_url": "https://kramerius.example/page"},
            {"source_url": "https://kramerius.example/doc"},
        )
        == "https://kramerius.example/page"
    )
    assert (
        resolved_source_url(
            {"source_url": ""},
            {"source_url": "https://kramerius.example/doc"},
        )
        == "https://kramerius.example/doc"
    )
    assert resolved_source_url({}, {"source_url": "https://kramerius.example/doc"}) == (
        "https://kramerius.example/doc"
    )
    assert resolved_source_url({}, {"source_url": "  "}) is None


def test_resolved_page_number_accepts_page_alias() -> None:
    """Chunks store ``page``; Qdrant stores ``page_number``."""
    assert resolved_page_number({"page_number": 3}) == 3
    assert resolved_page_number({"page": 0}) == 0
    assert resolved_page_number({"page_number": "2"}) == 2
    assert resolved_page_number({}) is None


def test_attach_source_url_and_page_sets_aliases() -> None:
    """Hits expose both ``page`` and ``page_number`` plus fallback source_url."""
    item: dict[str, Any] = {}
    attach_source_url_and_page(
        item,
        {"page": 4},
        document_fallback={"source_url": "https://kramerius.example/uuid"},
    )
    assert item["page"] == 4
    assert item["page_number"] == 4
    assert item["source_url"] == "https://kramerius.example/uuid"
