"""Ingest write parity: identical ids, payloads, and vectors on both backends."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from rag.embeddings import EMBEDDING_DIM
from rag.image_embed import IMAGE_EMBEDDING_DIM
from rag.ingest import ingest_bytes
from rag.qdrant_backend import (
    knowledge_collection_kwargs,
    make_qdrant_server_client,
    normalize_named_vectors,
)
from rag.qdrant_scan import iter_scrolled_points
from rag.storage import RagStorage
from rag.vectorstore import IMAGE_VECTOR_NAME, TEXT_VECTOR_NAME

if TYPE_CHECKING:
    from pathlib import Path

    from _pytest.monkeypatch import MonkeyPatch

_QDRANT_TEST_URL = os.getenv("QDRANT_TEST_URL", "").strip()

requires_qdrant_server = pytest.mark.skipif(
    not _QDRANT_TEST_URL,
    reason="QDRANT_TEST_URL is not set",
)

_FIXED_DOC_UUID = uuid.UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
_SAMPLE_TEXT = b"Parity ingest of a timer facade sentence for both backends."


def _scroll_sorted(client: QdrantClient, collection: str) -> list[Any]:
    """Return all points in ``collection`` sorted by id."""
    points = list(
        iter_scrolled_points(
            client,
            collection,
            with_payload=True,
            with_vectors=True,
        )
    )
    return sorted(points, key=lambda point: str(point.id))


def _vector_map(point: Any) -> dict[str, list[float]]:
    """Return named vectors with dummy image vectors dropped."""
    raw = point.vector
    mapping: Mapping[str, Any]
    if isinstance(raw, Mapping):
        mapping = raw
    else:
        mapping = dict(raw or {})
    normalized = normalize_named_vectors(mapping, drop_placeholder_image=True)
    out: dict[str, list[float]] = {}
    for name, value in normalized.items():
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            out[name] = [float(item) for item in value]
    return out


def _payload_map(point: Any) -> dict[str, Any]:
    """Return a JSON-comparable payload dict."""
    return dict(point.payload or {})


def _ingest_with_fixed_doc_id(
    storage: RagStorage,
    client: QdrantClient,
    *,
    collection_name: str,
    fake_embed: Callable[[str], list[float]],
    data: bytes = _SAMPLE_TEXT,
    filename: str = "parity.txt",
) -> list[Any]:
    """Ingest ``data`` with a stable ``doc_id`` and return sorted points."""
    with patch("rag.ingest.uuid.uuid4", return_value=_FIXED_DOC_UUID):
        result = ingest_bytes(
            storage=storage,
            qdrant=client,
            collection_name=collection_name,
            filename=filename,
            data=data,
            embed_fn=fake_embed,
            skip_duplicate=False,
        )
    assert result["status"] == "Success"
    assert result["doc_id"] == str(_FIXED_DOC_UUID)
    return _scroll_sorted(client, collection_name)


def _assert_points_equal(left: Sequence[Any], right: Sequence[Any]) -> None:
    """Assert two point lists share ids, payloads, and named vectors."""
    assert [str(point.id) for point in left] == [str(point.id) for point in right]
    assert len(left) >= 1
    for left_point, right_point in zip(left, right, strict=True):
        assert _payload_map(left_point) == _payload_map(right_point)
        left_vectors = _vector_map(left_point)
        right_vectors = _vector_map(right_point)
        assert set(left_vectors) == set(right_vectors)
        for name in left_vectors:
            assert left_vectors[name] == pytest.approx(right_vectors[name])


def test_ingest_writes_stable_ids_payloads_vectors_embedded(
    rag_storage: RagStorage,
    qdrant_client: QdrantClient,
    fake_embed: Callable[[str], list[float]],
    tmp_path: Path,
) -> None:
    """Two embedded ingests of the same bytes produce identical Qdrant points."""
    other_root = tmp_path / "rag-b"
    other_root.mkdir()
    other_storage = RagStorage(other_root)
    other_storage.ensure_layout()
    other_client = QdrantClient(path=str(other_storage.qdrant_dir))
    other_client.create_collection(
        collection_name="client_domain_knowledge",
        vectors_config={
            TEXT_VECTOR_NAME: VectorParams(
                size=EMBEDDING_DIM, distance=Distance.COSINE
            ),
            IMAGE_VECTOR_NAME: VectorParams(
                size=IMAGE_EMBEDDING_DIM, distance=Distance.COSINE
            ),
        },
    )
    try:
        left = _ingest_with_fixed_doc_id(
            rag_storage,
            qdrant_client,
            collection_name="client_domain_knowledge",
            fake_embed=fake_embed,
        )
        right = _ingest_with_fixed_doc_id(
            other_storage,
            other_client,
            collection_name="client_domain_knowledge",
            fake_embed=fake_embed,
        )
        _assert_points_equal(left, right)
    finally:
        other_client.close()


@requires_qdrant_server
def test_ingest_write_parity_embedded_vs_server(
    rag_storage: RagStorage,
    qdrant_client: QdrantClient,
    fake_embed: Callable[[str], list[float]],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Same document yields identical ids, payloads, and vectors on HTTP Qdrant."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", _QDRANT_TEST_URL)
    collection = f"rag_parity_{uuid.uuid4().hex[:12]}"
    server = make_qdrant_server_client(_QDRANT_TEST_URL)
    server_root = tmp_path / "rag-server"
    server_root.mkdir()
    server_storage = RagStorage(server_root)
    server_storage.ensure_layout()
    try:
        server.create_collection(
            collection_name=collection,
            **knowledge_collection_kwargs(server=True),
        )
        embedded_points = _ingest_with_fixed_doc_id(
            rag_storage,
            qdrant_client,
            collection_name="client_domain_knowledge",
            fake_embed=fake_embed,
        )
        server_points = _ingest_with_fixed_doc_id(
            server_storage,
            server,
            collection_name=collection,
            fake_embed=fake_embed,
        )
        _assert_points_equal(embedded_points, server_points)
    finally:
        if server.collection_exists(collection):
            server.delete_collection(collection)
        server.close()
