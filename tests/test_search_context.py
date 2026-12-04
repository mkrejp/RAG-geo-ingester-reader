"""Unit tests for reader-local search context helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from qdrant_client import QdrantClient

from rag.document_replace import save_version_snapshot
from rag.search_context import (
    build_document_context,
    catalog_entry_for_doc,
    neighbor_chunks_for_hit,
    search_catalog,
    strip_czech_possessive,
    tokenize_search_text,
)
from rag.storage import DocumentMeta, RagStorage
from rag.vectorstore import ensure_locality_links_collection, upsert_locality_links


@pytest.fixture()
def storage(rag_root: Path) -> RagStorage:
    """Initialized storage under the temp RAG root."""
    store = RagStorage(rag_root)
    store.ensure_layout()
    return store


@pytest.fixture()
def qdrant(rag_storage: RagStorage) -> Iterator[QdrantClient]:
    """Local Qdrant client with locality_links ready."""
    client = QdrantClient(path=str(rag_storage.qdrant_dir))
    ensure_locality_links_collection(client)
    try:
        yield client
    finally:
        client.close()


def _write_doc(
    storage: RagStorage, doc_id: str, *, filename: str = "note.txt"
) -> DocumentMeta:
    """Persist a small multi-chunk document for context tests."""
    chunks = [
        {"index": 0, "text": "alpha chunk about Prague", "page": 0},
        {"index": 1, "text": "beta chunk about timers", "page": 0},
        {"index": 2, "text": "gamma chunk about RAG", "page": 1},
    ]
    return storage.write_processed(
        doc_id=doc_id,
        filename=filename,
        mime="text/plain",
        sha256="abc123",
        fulltext="alpha chunk about Prague\nbeta chunk about timers\ngamma chunk about RAG",
        chunks=chunks,
    )


def test_catalog_and_neighbor_helpers(storage: RagStorage) -> None:
    """Catalog summary and neighbor chunks come from disk without embeddings."""
    doc_id = "11111111-1111-1111-1111-111111111111"
    _write_doc(storage, doc_id, filename="prague-timer.txt")

    catalog = catalog_entry_for_doc(storage, doc_id)
    assert catalog is not None
    assert catalog["filename"] == "prague-timer.txt"
    assert catalog["chunk_count"] == 3

    neighbors = neighbor_chunks_for_hit(storage, doc_id, 1, radius=1)
    assert [item["chunk_index"] for item in neighbors] == [0, 2]
    assert "Prague" in neighbors[0]["text"]
    assert "RAG" in neighbors[1]["text"]


def test_search_catalog_substring(storage: RagStorage) -> None:
    """Catalog search matches filename substrings and respects limit."""
    _write_doc(
        storage,
        "22222222-2222-2222-2222-222222222222",
        filename="prague-guide.txt",
    )
    _write_doc(
        storage,
        "33333333-3333-3333-3333-333333333333",
        filename="brno-notes.txt",
    )
    hits = search_catalog(storage, query="prague", limit=10)
    assert len(hits) == 1
    assert hits[0]["filename"] == "prague-guide.txt"


def test_czech_possessive_suffix_strip() -> None:
    """Colloquial and genitive Mahler forms collapse to the same stem."""
    assert tokenize_search_text("mahlerova") == ["mahler"]
    assert tokenize_search_text("Mahlerů") == ["mahler"]
    assert tokenize_search_text("Mahlerových") == ["mahler"]
    assert strip_czech_possessive("vila") == "vila"


def _write_mahler_villa(
    storage: RagStorage, *, include_extra_title: bool = True
) -> DocumentMeta:
    """Persist Vila bratří Mahlerů with colloquial aliases and a Wikidata filename."""
    doc_id = "c790f465-43a7-4889-9850-b75adfcf2091"
    meta = storage.write_processed(
        doc_id=doc_id,
        filename="secese_stavba_Q31958159.md",
        mime="text/markdown",
        sha256="mahler-sha",
        fulltext="# Vila bratří Mahlerů\nSecese vila v Havlíčkově Brodě.",
        chunks=[
            {
                "index": 0,
                "text": "Vila bratří Mahlerů v Havlíčkově Brodě.",
                "page": 0,
            }
        ],
    )
    if include_extra_title:
        meta.extra["title"] = "Vila bratří Mahlerů"
    meta.extra["aliases"] = ["Mahlerova vila", "Vila bratrů Mahlerových"]
    meta.extra["tags"] = ["secese"]
    storage.write_meta(meta)
    return meta


def test_search_catalog_mahlerova_vila_lexical_hits(storage: RagStorage) -> None:
    """Filename without mahler still hits via title aliases and Czech suffixes."""
    meta = _write_mahler_villa(storage)
    for query in ("Mahlerova vila", "mahlerova vila", "Vila bratří Mahlerů"):
        hits = search_catalog(storage, query=query, limit=10)
        assert len(hits) == 1, query
        assert hits[0]["doc_id"] == meta.doc_id
        assert hits[0]["filename"] == "secese_stavba_Q31958159.md"
        assert hits[0]["title"] == "Vila bratří Mahlerů"


def test_search_catalog_old_index_entry_without_title_keys(
    storage: RagStorage,
) -> None:
    """Old ``index.json`` rows without title/tags/aliases still match filename."""
    _write_doc(
        storage,
        "66666666-6666-4666-8666-666666666666",
        filename="legacy-prague.txt",
    )
    catalog = storage.list_documents()
    stripped = [
        {
            key: value
            for key, value in entry.items()
            if key not in {"title", "tags", "aliases"}
        }
        for entry in catalog
    ]
    storage._write_index(stripped)
    hits = search_catalog(storage, query="legacy-prague", limit=10)
    assert len(hits) == 1
    assert hits[0]["filename"] == "legacy-prague.txt"


def test_search_catalog_write_meta_without_extra_title(storage: RagStorage) -> None:
    """write_meta without extra.title still matches heading and colloquial queries."""
    meta = _write_mahler_villa(storage, include_extra_title=False)
    assert not str(meta.extra.get("title") or "").strip()
    heading_hits = search_catalog(storage, query="Vila bratří Mahlerů", limit=10)
    colloquial_hits = search_catalog(storage, query="mahlerova vila", limit=10)
    assert [hit["doc_id"] for hit in heading_hits] == [meta.doc_id]
    assert [hit["doc_id"] for hit in colloquial_hits] == [meta.doc_id]
    assert heading_hits[0]["title"] == "Vila bratří Mahlerů"

    blanked = [{**entry, "title": ""} for entry in storage.list_documents()]
    storage._write_index(blanked)
    blank_heading = search_catalog(storage, query="Vila bratří Mahlerů", limit=10)
    blank_colloquial = search_catalog(storage, query="mahlerova vila", limit=10)
    assert [hit["doc_id"] for hit in blank_heading] == [meta.doc_id]
    assert [hit["doc_id"] for hit in blank_colloquial] == [meta.doc_id]
    assert blank_heading[0]["title"] == "Vila bratří Mahlerů"


def test_search_catalog_lazy_fills_markdown_title_without_rewriting_index(
    storage: RagStorage,
) -> None:
    """Missing index title is filled from meta/markdown, not written back."""
    doc_id = "c790f465-43a7-4889-9850-b75adfcf2091"
    storage.write_processed(
        doc_id=doc_id,
        filename="secese_stavba_Q31958159.md",
        mime="text/markdown",
        sha256="villa-sha",
        fulltext="# Vila bratří Mahlerů\nSecese.",
        chunks=[{"index": 0, "text": "Vila bratří Mahlerů", "page": 0}],
    )
    catalog = storage.list_documents()
    stripped = [
        {
            key: value
            for key, value in entry.items()
            if key not in {"title", "tags", "aliases"}
        }
        for entry in catalog
    ]
    storage._write_index(stripped)
    before = storage.index_path.read_text(encoding="utf-8")
    hits = search_catalog(storage, query="mahlerova vila", limit=10)
    after = storage.index_path.read_text(encoding="utf-8")
    assert before == after
    assert len(hits) == 1
    assert hits[0]["doc_id"] == doc_id
    assert hits[0]["title"] == "Vila bratří Mahlerů"


def test_build_document_context_includes_versions_and_locality(
    storage: RagStorage,
    qdrant: QdrantClient,
) -> None:
    """Document context bundles versions and locality links from reader data."""
    doc_id = "44444444-4444-4444-4444-444444444444"
    meta = _write_doc(storage, doc_id, filename="linked.txt")
    save_version_snapshot(
        storage,
        meta=meta,
        fulltext="archived body",
        author="tester",
        reason="unit-test",
        created_at="2024-01-01T00:00:00+00:00",
        generation=1,
    )
    upsert_locality_links(
        qdrant,
        [
            {
                "obec_id": "554782",
                "name": "Praha",
                "doc_id": doc_id,
                "chunk_index": 0,
                "matched_text": "Prague",
                "char_start": 0,
                "char_end": 6,
                "source_type": "text_chunk",
                "method": "exact",
            }
        ],
    )

    context = build_document_context(
        storage,
        qdrant,
        doc_id,
        chunk_index=1,
        neighbor_radius=1,
    )
    assert context is not None
    assert context["catalog"]["filename"] == "linked.txt"
    assert context["versions"]["count"] == 1
    assert context["locality_links"]["returned"] == 1
    assert context["locality_links"]["links"][0]["obec_id"] == "554782"
    assert [item["chunk_index"] for item in context["neighbor_chunks"]] == [0, 2]


def test_search_catalog_cache_invalidates_on_release_refresh(
    storage: RagStorage,
) -> None:
    """A new release_id in release.json drops lazily cached catalog fields."""
    import json as _json

    from rag.search_context import _CATALOG_ENRICH_CACHE

    doc_id = "d1d1d1d1-0000-4000-8000-000000000001"
    storage.write_processed(
        doc_id=doc_id,
        filename="vila.md",
        mime="text/markdown",
        sha256="vila-sha-1",
        fulltext="# Vila Tugendhat\nFunkcionalismus.",
        chunks=[{"index": 0, "text": "Vila Tugendhat", "page": 0}],
    )
    stripped = [
        {k: v for k, v in entry.items() if k not in {"title", "tags", "aliases"}}
        for entry in storage.list_documents()
    ]
    storage._write_index(stripped)
    release_path = storage.root / "release.json"
    release_path.write_text(_json.dumps({"release_id": "r1"}), encoding="utf-8")

    hits = search_catalog(storage, query="tugendhat", limit=10)
    assert [hit["title"] for hit in hits] == ["Vila Tugendhat"]
    assert (str(storage.root), "r1", doc_id) in _CATALOG_ENRICH_CACHE

    # Release refresh rewrites the document title on disk.
    storage.write_processed(
        doc_id=doc_id,
        filename="vila.md",
        mime="text/markdown",
        sha256="vila-sha-2",
        fulltext="# Vila Stiassni\nFunkcionalismus.",
        chunks=[{"index": 0, "text": "Vila Stiassni", "page": 0}],
    )
    storage._write_index(
        [
            {k: v for k, v in entry.items() if k not in {"title", "tags", "aliases"}}
            for entry in storage.list_documents()
        ]
    )
    # Same release: the cached (old) title still answers.
    assert search_catalog(storage, query="stiassni", limit=10) == []

    release_path.write_text(_json.dumps({"release_id": "r2"}), encoding="utf-8")
    hits = search_catalog(storage, query="stiassni", limit=10)
    assert [hit["title"] for hit in hits] == ["Vila Stiassni"]
    assert (str(storage.root), "r1", doc_id) not in _CATALOG_ENRICH_CACHE
    assert search_catalog(storage, query="tugendhat", limit=10) == []


def test_current_release_id_reads_release_json(storage: RagStorage) -> None:
    """current_release_id is None without release.json and tolerates junk."""
    assert storage.current_release_id() is None
    path = storage.root / "release.json"
    path.write_text("not json", encoding="utf-8")
    assert storage.current_release_id() is None
    path.write_text('{"release_id": " rel-42 "}', encoding="utf-8")
    assert storage.current_release_id() == "rel-42"
