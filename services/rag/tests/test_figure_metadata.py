"""Tests for bulk per-figure metadata PATCH and search source_url/page."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

from rag.image_visibility import IMAGE_BINARY_DENIED_DETAIL
from rag.ingest import ingest_bytes
from rag.storage import RagStorage
from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.fixtures.pdf_factory import build_image_rich_pdf
from tests.fixtures.pdf_figure_factory import build_figure_caption_pdf
from tests.test_image_http import _ingest_fixture_pdf
from tests.test_mcp_search import _call_tool, _initialize

COLLECTION = "client_domain_knowledge"
UNKNOWN_IMAGE_ID = "aaaaaaaaaaaaaaaa"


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


def _scroll_points(qdrant: Any, doc_id: str, image_id: str) -> list[Any]:
    """Return Qdrant records for one document image/figure."""
    points, _offset = qdrant.scroll(
        collection_name=COLLECTION,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="image_id", match=MatchValue(value=image_id)),
            ]
        ),
        limit=8,
        with_payload=True,
        with_vectors=True,
    )
    return list(points)


def _scroll_image(client: TestClient, doc_id: str, image_id: str) -> list[Any]:
    """Return Qdrant records for one document image/figure via the app client."""
    return _scroll_points(client.app.state.qdrant, doc_id, image_id)


def _write_catalog_source_url(rag_root: Path, doc_id: str, source_url: str) -> None:
    """Set document-level ``source_url`` on the catalog extra block."""
    storage = RagStorage(str(rag_root))
    catalog = storage.read_meta(doc_id)
    assert catalog is not None
    catalog.extra["source_url"] = source_url
    storage.write_meta(catalog)


def test_bulk_figure_metadata_patch_is_idempotent(client: TestClient) -> None:
    """Repeating the same per-figure PATCH must be a no-op on payloads/vectors."""
    doc_id, image_id = _ingest_fixture_pdf(client)
    before = _scroll_image(client, doc_id, image_id)
    assert before
    before_vectors = {point.id: point.vector for point in before}
    body = {
        "figures": [
            {
                "image_id": image_id,
                "source_url": "https://kramerius.example/uuid/page-1",
                "license_id": "PD",
                "attribution_text": "Volné směry, Kramerius NKP",
                "license_status": "published",
                "caption": "Obr. 1 backfill",
            }
        ]
    }
    first = client.patch(f"/documents/{doc_id}/figures/metadata", json=body)
    assert first.status_code == 200, first.text
    data = first.json()
    assert data["status"] == "updated"
    assert data["updated"] == 1
    assert data["unchanged"] == 0
    assert data["not_found"] == 0
    assert data["figures"][0]["status"] == "updated"
    assert "source_url" in data["figures"][0]["updated_fields"]

    after = _scroll_image(client, doc_id, image_id)
    assert after
    payload = after[0].payload or {}
    assert payload["source_url"] == "https://kramerius.example/uuid/page-1"
    assert payload["license_id"] == "PD"
    assert payload["attribution_text"] == "Volné směry, Kramerius NKP"
    assert payload["license_status"] == "published"
    assert payload["caption"] == "Obr. 1 backfill"
    assert after[0].vector == before_vectors[after[0].id]

    second = client.patch(f"/documents/{doc_id}/figures/metadata", json=body)
    assert second.status_code == 200, second.text
    replay = second.json()
    assert replay["updated"] == 0
    assert replay["unchanged"] == 1
    assert replay["figures"][0]["status"] == "unchanged"
    replay_points = _scroll_image(client, doc_id, image_id)
    assert replay_points[0].vector == before_vectors[replay_points[0].id]
    assert (replay_points[0].payload or {})["source_url"] == payload["source_url"]


def test_bulk_figure_metadata_unknown_image_id(client: TestClient) -> None:
    """Unknown image_id is reported per item; known ids in the same batch still apply."""
    doc_id, image_id = _ingest_fixture_pdf(client)
    response = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": UNKNOWN_IMAGE_ID,
                    "source_url": "https://kramerius.example/missing",
                },
                {
                    "image_id": image_id,
                    "source_url": "https://kramerius.example/known",
                },
            ]
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["not_found"] == 1
    assert data["updated"] == 1
    by_id = {item["image_id"]: item for item in data["figures"]}
    assert by_id[UNKNOWN_IMAGE_ID]["status"] == "not_found"
    assert by_id[image_id]["status"] == "updated"
    payload = _scroll_image(client, doc_id, image_id)[0].payload or {}
    assert payload["source_url"] == "https://kramerius.example/known"


def test_bulk_figure_metadata_page_mismatch(client: TestClient) -> None:
    """Optional page matcher rejects figures on a different page."""
    doc_id, image_id = _ingest_fixture_pdf(client)
    meta = client.get(f"/documents/{doc_id}").json()
    stored_page = int(meta["images"][0]["page_number"])
    response = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": image_id,
                    "page": stored_page + 9,
                    "source_url": "https://kramerius.example/wrong-page",
                }
            ]
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["not_found"] == 1
    assert data["figures"][0]["detail"] == "page does not match"
    payload = _scroll_image(client, doc_id, image_id)[0].payload or {}
    assert payload.get("source_url") != "https://kramerius.example/wrong-page"


def test_bulk_figure_metadata_missing_document(client: TestClient) -> None:
    """Unknown document ids return 404."""
    missing = "00000000-0000-0000-0000-000000000000"
    response = client.patch(
        f"/documents/{missing}/figures/metadata",
        json={
            "figures": [
                {"image_id": UNKNOWN_IMAGE_ID, "source_url": "https://example.test"}
            ]
        },
    )
    assert response.status_code == 404


def test_figure_metadata_restricted_still_403(client: TestClient) -> None:
    """Restricted stays 403; attributed ``Unknown`` may be served after unrestrict."""
    doc_id, image_id = _ingest_fixture_pdf(client)
    published = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": image_id,
                    "source_url": "https://kramerius.example/uuid",
                    "license_id": "CC0-1.0",
                    "attribution_text": "fixture",
                    "license_status": "published",
                }
            ]
        },
    )
    assert published.status_code == 200, published.text
    assert client.get(f"/images/{doc_id}/{image_id}").status_code == 200

    restricted = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": image_id,
                    "source_url": "https://kramerius.example/uuid",
                    "license_status": "restricted",
                }
            ]
        },
    )
    assert restricted.status_code == 200, restricted.text
    denied = client.get(f"/images/{doc_id}/{image_id}")
    assert denied.status_code == 403
    assert IMAGE_BINARY_DENIED_DETAIL in denied.json().get("detail", "")

    unknown = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": image_id,
                    "license_id": "Unknown",
                    "license_status": "published",
                }
            ]
        },
    )
    assert unknown.status_code == 200, unknown.text
    allowed_unknown = client.get(f"/images/{doc_id}/{image_id}")
    assert allowed_unknown.status_code == 200
    assert allowed_unknown.headers["content-type"].startswith("image/")

    missing_attr = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": image_id,
                    "license_id": "Unknown",
                    "license_status": "published",
                    "attribution_text": "",
                }
            ]
        },
    )
    assert missing_attr.status_code == 200, missing_attr.text
    denied_unknown = client.get(f"/images/{doc_id}/{image_id}")
    assert denied_unknown.status_code == 403
    assert IMAGE_BINARY_DENIED_DETAIL in denied_unknown.json().get("detail", "")


def test_search_source_url_fallback_and_page(
    client: TestClient, rag_root: Path
) -> None:
    """Search JSON hits expose ``page`` and document-level ``source_url`` fallback."""
    upload = client.post(
        "/upload",
        files={
            "file": (
                "volne-smery.txt",
                b"Volne smery 1897 figure discussion for search fallback.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]
    _write_catalog_source_url(
        rag_root, doc_id, "https://kramerius.example/uuid/periodical"
    )

    _initialize(client)
    raw = _call_tool(
        client,
        "search_domain_knowledge",
        {
            "query": "Volne smery 1897 figure",
            "limit": 2,
            "format": "json",
        },
        call_id=2,
    )
    hits: list[dict[str, Any]] = json.loads(raw)
    assert hits
    hit = next(item for item in hits if item.get("doc_id") == doc_id)
    assert hit.get("source_url") == "https://kramerius.example/uuid/periodical"
    assert hit.get("page") == hit.get("page_number")
    assert hit.get("page") is not None

    chunks_raw = _call_tool(
        client,
        "get_document_chunks",
        {"doc_id": doc_id},
        call_id=3,
    )
    chunks: list[dict[str, Any]] = json.loads(chunks_raw)
    assert chunks
    assert chunks[0].get("source_url") == "https://kramerius.example/uuid/periodical"
    assert chunks[0].get("page") is not None


def test_pdf_figure_search_gets_source_url_and_page(
    client: TestClient,
    rag_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """pdf_figure hits pick up document source_url fallback and page aliases."""

    def fake_many(texts: list[str], **_kwargs: object) -> list[list[float]]:
        return [fake_embed(text) for text in texts]

    with (
        patch("rag.figure_index.get_ingest_embeddings", side_effect=fake_many),
        patch(
            "rag.pdf_figures.ocr_pil_image",
            return_value=("", "", None, 0, "none"),
        ),
    ):
        upload = client.post(
            "/upload",
            files={
                "file": (
                    "figure.pdf",
                    build_figure_caption_pdf(),
                    "application/pdf",
                )
            },
        )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]
    _write_catalog_source_url(rag_root, doc_id, "https://kramerius.example/uuid/volume")
    catalog = RagStorage(str(rag_root)).read_meta(doc_id)
    assert catalog is not None

    images_dir = rag_root / "processed" / doc_id / "images"
    meta_ids = {item.image_id for item in catalog.images}
    on_disk = [path.stem for path in images_dir.glob("*") if path.is_file()]
    figure_ids = [image_id for image_id in on_disk if image_id not in meta_ids]
    assert figure_ids
    figure_id = figure_ids[0]

    patched = client.patch(
        f"/documents/{doc_id}/figures/metadata",
        json={
            "figures": [
                {
                    "image_id": figure_id,
                    "page": 0,
                    "source_url": "https://kramerius.example/uuid/page-1",
                    "license_id": "PD",
                    "attribution_text": "Volné směry",
                    "media_asset_id": "11111111-1111-1111-1111-111111111111",
                }
            ]
        },
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["updated"] == 1

    _initialize(client)
    listed = json.loads(
        _call_tool(
            client,
            "get_document_images",
            {"doc_id": doc_id, "include_figures": True},
            call_id=2,
        )
    )
    figure_hit = next(item for item in listed if item.get("image_id") == figure_id)
    assert figure_hit.get("source_url") == "https://kramerius.example/uuid/page-1"
    assert figure_hit.get("page") == 0 or figure_hit.get("page_number") == 0
    assert figure_hit.get("media_asset_id") == "11111111-1111-1111-1111-111111111111"


def test_ingest_bytes_figure_patch_does_not_reembed(
    rag_storage: RagStorage,
    qdrant_client: QdrantClient,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """Library helper patches Qdrant payload without rewriting vectors."""
    from rag.figure_metadata import patch_figures_metadata

    with patch(
        "rag.ingest.ocr_image_file",
        return_value=("placeholder ocr text long enough", 90.0),
    ):
        ingested = ingest_bytes(
            storage=rag_storage,
            qdrant=qdrant_client,
            collection_name=COLLECTION,
            filename="fixture.pdf",
            data=build_image_rich_pdf(),
            embed_fn=fake_embed,
        )
    doc_id = str(ingested["doc_id"])
    meta = rag_storage.read_meta(doc_id)
    assert meta is not None
    image_id = meta.images[0].image_id
    before = _scroll_points(qdrant_client, doc_id, image_id)
    assert before
    vector_before = before[0].vector
    result = patch_figures_metadata(
        storage=rag_storage,
        qdrant=qdrant_client,
        collection_name=COLLECTION,
        doc_id=doc_id,
        figures=[
            {
                "image_id": image_id,
                "source_url": "https://kramerius.example/uuid",
                "license_id": "PD",
            }
        ],
    )
    assert result["updated"] == 1
    after = _scroll_points(qdrant_client, doc_id, image_id)
    assert after[0].vector == vector_before
    assert (after[0].payload or {}).get("source_url") == (
        "https://kramerius.example/uuid"
    )
