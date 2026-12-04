"""Ingest marks catalog ready only after every Qdrant upsert batch succeeds."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue

from rag.ingest import INGEST_FAILED_STATUS, INGEST_READY_STATUS, ingest_bytes
from rag.processing import process_document
from rag.storage import RagStorage
from tests.fixtures.pdf_figure_factory import build_figure_caption_pdf

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch
    from qdrant_client import QdrantClient

_COLLECTION = "client_domain_knowledge"
_BATCH_SIZE = 2
_INJECTED = "injected batch 2 failure"


def _multi_chunk_payload() -> bytes:
    """Return text that splits into more than one upsert batch of size 2."""
    return ("Timer facade sentence for batched ingest. " * 150).encode("utf-8")


def _count_doc_points(client: QdrantClient, doc_id: str) -> int:
    """Return how many Qdrant points currently carry ``doc_id``."""
    selector = Filter(
        must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
    )
    return int(
        client.count(
            collection_name=_COLLECTION,
            count_filter=selector,
            exact=True,
        ).count
    )


def test_ingest_batch_two_failure_cleans_points_and_is_retryable(
    rag_storage: RagStorage,
    qdrant_client: QdrantClient,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """A failed second upsert batch must not leave the catalog ready.

    Partial points are filter-deleted (never ``delete_collection``). Re-ingest
    of the same bytes repairs the document instead of returning ``exists``.
    """
    monkeypatch.setenv("RAG_QDRANT_UPSERT_BATCH", str(_BATCH_SIZE))
    data = _multi_chunk_payload()
    _fulltext, chunks = process_document("batched.txt", data)
    assert len(chunks) > _BATCH_SIZE

    calls = {"n": 0}
    fail_second = {"on": True}
    original_upsert = qdrant_client.upsert

    def _fail_on_second_batch(*args: Any, **kwargs: Any) -> Any:
        """Pass the first upsert through, then raise on batch 2."""
        calls["n"] += 1
        if fail_second["on"] and calls["n"] >= 2:
            raise RuntimeError(_INJECTED)
        return original_upsert(*args, **kwargs)

    monkeypatch.setattr(qdrant_client, "upsert", _fail_on_second_batch)

    with pytest.raises(RuntimeError, match=_INJECTED):
        ingest_bytes(
            storage=rag_storage,
            qdrant=qdrant_client,
            collection_name=_COLLECTION,
            filename="batched.txt",
            data=data,
            embed_fn=fake_embed,
        )

    assert calls["n"] >= 2
    catalog = rag_storage.list_documents()
    assert len(catalog) == 1
    doc_id = str(catalog[0]["doc_id"])
    meta = rag_storage.read_meta(doc_id)
    assert meta is not None
    assert meta.status == INGEST_FAILED_STATUS
    assert _count_doc_points(qdrant_client, doc_id) == 0

    fail_second["on"] = False
    calls["n"] = 0
    repaired = ingest_bytes(
        storage=rag_storage,
        qdrant=qdrant_client,
        collection_name=_COLLECTION,
        filename="batched.txt",
        data=data,
        embed_fn=fake_embed,
    )
    assert repaired["reused"] is False
    assert repaired["status"] == "Success"
    assert repaired["doc_id"] == doc_id
    ready = rag_storage.read_meta(doc_id)
    assert ready is not None
    assert ready.status == INGEST_READY_STATUS
    assert _count_doc_points(qdrant_client, doc_id) == len(chunks)

    skipped = ingest_bytes(
        storage=rag_storage,
        qdrant=qdrant_client,
        collection_name=_COLLECTION,
        filename="batched.txt",
        data=data,
        embed_fn=fake_embed,
    )
    assert skipped["reused"] is True
    assert skipped["doc_id"] == doc_id


def test_embedding_failure_before_upsert_drops_figure_points(
    rag_storage: RagStorage,
    qdrant_client: QdrantClient,
    monkeypatch: MonkeyPatch,
) -> None:
    """Novita/embed failure after figures must mark failed and drop orphans."""
    pdf_bytes = build_figure_caption_pdf()

    def _fake_figures(texts: list[str], **_kwargs: object) -> list[list[float]]:
        """Deterministic vectors so figure upserts can land before the failure."""
        from rag.embeddings import TEXT_EMBEDDING_DIM

        return [[0.01] * TEXT_EMBEDDING_DIM for _ in texts]

    def _boom(texts: list[str], **_kwargs: object) -> list[list[float]]:
        """Simulate an ingest embedding backend outage."""
        raise RuntimeError("novita embedding failed")

    monkeypatch.setattr("rag.figure_index.get_ingest_embeddings", _fake_figures)
    monkeypatch.setattr("rag.ingest.get_ingest_embeddings", _boom)

    with pytest.raises(RuntimeError, match="novita embedding failed"):
        ingest_bytes(
            storage=rag_storage,
            qdrant=qdrant_client,
            collection_name=_COLLECTION,
            filename="figures.pdf",
            data=pdf_bytes,
        )

    catalog = rag_storage.list_documents()
    assert len(catalog) == 1
    doc_id = str(catalog[0]["doc_id"])
    meta = rag_storage.read_meta(doc_id)
    assert meta is not None
    assert meta.status == INGEST_FAILED_STATUS
    assert "novita embedding failed" in str(meta.extra.get("ingest_error"))
    assert _count_doc_points(qdrant_client, doc_id) == 0
