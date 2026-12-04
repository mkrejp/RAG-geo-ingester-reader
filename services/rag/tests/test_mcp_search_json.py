"""MCP search JSON format and page_image_id headers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.fixtures.pdf_page_factory import build_text_layer_pdf
from tests.test_mcp_search import _call_tool, _initialize


@pytest.fixture()
def client(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> Iterator[TestClient]:
    """Build a TestClient with temp storage and mocked embeddings."""
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as test_client:
            yield test_client


def test_search_text_output_includes_page_image_id(client: TestClient) -> None:
    """Default text format adds page_image_id without removing legacy fields."""
    upload = client.post(
        "/upload",
        files={
            "file": (
                "domain.pdf",
                build_text_layer_pdf(phrase="Timer domain knowledge chunk."),
                "application/pdf",
            )
        },
    )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]

    _initialize(client)
    text = _call_tool(
        client,
        "search_domain_knowledge",
        {"query": "Timer domain", "limit": 2},
        call_id=2,
    )
    assert "page_image_id=page:" in text
    assert f"doc_id={doc_id}" in text
    assert "Content:" in text

    plain = client.post(
        "/upload",
        files={
            "file": (
                "plain.txt",
                b"UniquePlainTextOnlyPhrase for non-PDF hits.",
                "text/plain",
            )
        },
    )
    assert plain.status_code == 200
    json_plain = _call_tool(
        client,
        "search_domain_knowledge",
        {
            "query": "UniquePlainTextOnlyPhrase",
            "limit": 3,
            "format": "json",
        },
        call_id=3,
    )
    for hit in json.loads(json_plain):
        if "UniquePlainTextOnlyPhrase" in str(hit.get("content", "")):
            assert hit.get("page_image_id") is None


def test_search_domain_knowledge_json_format(client: TestClient) -> None:
    """format=json returns structured hits with page_image_id and score."""
    upload = client.post(
        "/upload",
        files={
            "file": (
                "json.pdf",
                build_text_layer_pdf(phrase="Structured JSON search phrase."),
                "application/pdf",
            )
        },
    )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]

    _initialize(client)
    raw = _call_tool(
        client,
        "search_domain_knowledge",
        {"query": "Structured JSON", "limit": 1, "format": "json"},
        call_id=2,
    )
    hits: list[dict[str, Any]] = json.loads(raw)
    assert len(hits) >= 1
    hit = hits[0]
    assert hit["doc_id"] == doc_id
    assert hit["page_image_id"] == f"page:{doc_id}:1"
    assert hit["content"]
    assert hit["score"] is not None


def test_search_domain_knowledge_json_include_figures_true(
    client: TestClient,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``include_figures=true`` JSON search still returns ``pdf_figure`` hits."""
    from qdrant_client.models import PointStruct

    from rag.vectorstore import build_named_vector

    upload = client.post(
        "/upload",
        files={
            "file": (
                "json-villa.txt",
                b"Structured villa chunk used as the text hit.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]
    query = "Structured villa"
    query_vector = fake_embed(query)
    qdrant = client.app.state.qdrant
    qdrant.upsert(
        collection_name="client_domain_knowledge",
        points=[
            PointStruct(
                id="dddddddd-dddd-4ddd-8ddd-dddddddddddd",
                vector=build_named_vector(text_vector=query_vector),
                payload={
                    "doc_id": doc_id,
                    "text": "figure of the villa facade",
                    "content_summary": "figure of the villa facade",
                    "source_type": "pdf_figure",
                    "parent_document": "json-villa.txt",
                    "verification_status": "verified",
                    "image_id": "0123456789abcdef",
                },
            )
        ],
        wait=True,
    )
    _initialize(client)
    raw = _call_tool(
        client,
        "search_domain_knowledge",
        {
            "query": query,
            "limit": 5,
            "format": "json",
            "include_figures": True,
        },
        call_id=2,
    )
    hits: list[dict[str, Any]] = json.loads(raw)
    types = {str(hit.get("source_type")) for hit in hits}
    assert "pdf_figure" in types
