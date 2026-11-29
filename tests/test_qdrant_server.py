"""Live Qdrant server tests. Skipped unless ``QDRANT_TEST_URL`` is set."""

from __future__ import annotations

import os
import uuid
from typing import TYPE_CHECKING

import pytest
from qdrant_client.models import PointStruct

from rag.qdrant_backend import knowledge_collection_kwargs, make_qdrant_server_client
from rag.qdrant_synth import (
    SYNTH_COLLECTION,
    format_report,
    run_scale_bench,
    unit_vector,
)
from rag.vectorstore import TEXT_VECTOR_NAME, search_similar

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch

_QDRANT_TEST_URL = os.getenv("QDRANT_TEST_URL", "").strip()

requires_qdrant_server = pytest.mark.skipif(
    not _QDRANT_TEST_URL,
    reason="QDRANT_TEST_URL is not set",
)


@requires_qdrant_server
def test_live_server_search_and_never_deletes_knowledge(
    monkeypatch: MonkeyPatch,
) -> None:
    """HTTP client can search a scratch collection and must not drop knowledge."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", _QDRANT_TEST_URL)
    client = make_qdrant_server_client(_QDRANT_TEST_URL)
    name = f"rag_ci_{uuid.uuid4().hex[:12]}"
    try:
        client.create_collection(
            collection_name=name, **knowledge_collection_kwargs(server=True)
        )
        vector = unit_vector(1)
        client.upsert(
            collection_name=name,
            points=[
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={TEXT_VECTOR_NAME: vector},
                    payload={"doc_id": "ci", "source_type": "pdf_chunk"},
                )
            ],
            wait=True,
        )
        hits = search_similar(
            client,
            query_vector=vector,
            limit=1,
            collection_name=name,
        )
        assert hits
        assert abs(float(hits[0].score) - 1.0) < 1e-3
        knowledge_existed = client.collection_exists("client_domain_knowledge")
        client.delete_collection(name)
        if knowledge_existed:
            assert client.collection_exists("client_domain_knowledge")
    finally:
        if client.collection_exists(name):
            client.delete_collection(name)
        client.close()


@requires_qdrant_server
def test_live_synth_1x_2x_5x_reports_rss_and_qdrant_ms() -> None:
    """K7a helper reports anon RSS and qdrant_ms at 1x/2x/5x on a live server."""
    collection = f"{SYNTH_COLLECTION}_{uuid.uuid4().hex[:8]}"
    client = make_qdrant_server_client(_QDRANT_TEST_URL)
    try:
        result = run_scale_bench(
            client,
            base_count=8,
            collection=collection,
            queries=2,
            keep=False,
            server=True,
        )
        rows = result["rows"]
        assert [row["scale"] for row in rows] == [1, 2, 5]
        assert [row["points"] for row in rows] == [8, 16, 40]
        for row in rows:
            assert row["qdrant_ms"] >= 0.0
            assert row["qdrant_ms_p50"] >= 0.0
            assert row["qdrant_ms_p95"] >= row["qdrant_ms_p50"]
            assert row["valid"] is True
            assert row["recall_at_10"] >= 0.9
            assert row["index_wait_timed_out"] is False
            assert row["python_rss_anon_kb"] >= 0
        table = format_report(result)
        assert "qdrant_ms_p95" in table
        assert "recall_at_10" in table
        assert "5x" in table
        assert not client.collection_exists(collection)
    finally:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.close()
