"""Live Diff Push coverage for metadata PATCH, figure PATCH, and reindex_figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from rag.publish.diff import (
    FIGURES_CONTENT_FINGERPRINT_KEY,
    FIGURES_METADATA_FINGERPRINT_KEY,
    build_file_diff,
    document_catalog_fingerprint,
    document_content_fingerprint,
)
from rag.storage import RagStorage
from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.test_image_http import _ingest_fixture_pdf
from tests.test_mcp_search import _call_tool, _initialize

SYNC_RESULT = {"pushed": True, "reason": "ok"}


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


def _ingest_txt(client: TestClient) -> str:
    """Upload a plain-text document and return its ``doc_id``."""
    upload = client.post(
        "/upload",
        files={"file": ("meta.txt", b"Metadata sync push target.", "text/plain")},
    )
    assert upload.status_code == 200
    return str(upload.json()["doc_id"])


def _fingerprints(storage: RagStorage, doc_id: str) -> tuple[str, str]:
    """Return ``(catalog_fp, content_fp)`` for ``doc_id``."""
    meta = storage.read_meta(doc_id)
    assert meta is not None
    return document_catalog_fingerprint(meta), document_content_fingerprint(meta)


def _metadata_only_diff(
    storage: RagStorage,
    *,
    reader_catalog: dict[str, str],
    reader_content: dict[str, str],
) -> Any:
    """Build an incremental file diff against a captured reader catalog."""
    return build_file_diff(
        storage,
        parent_release_id="r0",
        reader_catalog=reader_catalog,
        reader_content_catalog=reader_content,
    )


def test_patch_document_metadata_source_url_sync_push(
    client: TestClient,
) -> None:
    """``source_url`` PATCH changes catalog fp, stays payload_only, returns sync_push."""
    storage: RagStorage = client.app.state.storage
    doc_id = _ingest_txt(client)
    catalog_before, content_before = _fingerprints(storage, doc_id)

    with patch(
        "rag.publish.diff_push.maybe_push_after_ingest",
        return_value=SYNC_RESULT,
    ) as push:
        patched = client.patch(
            f"/documents/{doc_id}/metadata",
            json={
                "source_url": "https://example.test/doc",
                "license_id": "CC-BY-4.0",
                "attribution_text": "Example author",
            },
        )
    assert patched.status_code == 200, patched.text
    body = patched.json()
    assert body["status"] == "updated"
    assert "source_url" in body["updated_fields"]
    assert body["sync_push"] == SYNC_RESULT
    push.assert_called_once()

    catalog_after, content_after = _fingerprints(storage, doc_id)
    assert catalog_after != catalog_before
    assert content_after == content_before
    delta = _metadata_only_diff(
        storage,
        reader_catalog={doc_id: catalog_before},
        reader_content={doc_id: content_before},
    )
    assert doc_id in delta.catalog_doc_ids_upserted
    assert doc_id in delta.catalog_doc_ids_metadata_only


def test_patch_figures_metadata_sync_push_and_dry_run(
    client: TestClient,
) -> None:
    """Live figure metadata PATCH is payload_only; dry-run skips Diff Push."""
    storage: RagStorage = client.app.state.storage
    doc_id, image_id = _ingest_fixture_pdf(client)
    catalog_before, content_before = _fingerprints(storage, doc_id)
    body: dict[str, Any] = {
        "figures": [
            {
                "image_id": image_id,
                "source_url": "https://kramerius.example/uuid/page-1",
                "license_id": "PD",
                "attribution_text": "Volné směry",
                "license_status": "published",
            }
        ]
    }

    with patch(
        "rag.publish.diff_push.maybe_push_after_ingest",
        return_value=SYNC_RESULT,
    ) as dry_push:
        dry = client.patch(
            f"/documents/{doc_id}/figures/metadata",
            json={**body, "dry_run": True},
        )
    assert dry.status_code == 200, dry.text
    dry_body = dry.json()
    assert dry_body["updated"] == 1
    assert dry_body.get("sync_push") is None
    dry_push.assert_not_called()
    dry_meta = storage.read_meta(doc_id)
    assert dry_meta is not None
    assert FIGURES_METADATA_FINGERPRINT_KEY not in dry_meta.extra
    assert _fingerprints(storage, doc_id) == (catalog_before, content_before)

    with patch(
        "rag.publish.diff_push.maybe_push_after_ingest",
        return_value=SYNC_RESULT,
    ) as live_push:
        live = client.patch(f"/documents/{doc_id}/figures/metadata", json=body)
    assert live.status_code == 200, live.text
    live_body = live.json()
    assert live_body["updated"] == 1
    assert live_body["sync_push"] == SYNC_RESULT
    live_push.assert_called_once()

    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert updated.extra.get(FIGURES_METADATA_FINGERPRINT_KEY)
    catalog_after, content_after = _fingerprints(storage, doc_id)
    assert catalog_after != catalog_before
    assert content_after == content_before
    delta = _metadata_only_diff(
        storage,
        reader_catalog={doc_id: catalog_before},
        reader_content={doc_id: content_before},
    )
    assert doc_id in delta.catalog_doc_ids_metadata_only


def test_mcp_reindex_figures_sync_push_and_dry_run(client: TestClient) -> None:
    """Live ``reindex_figures`` is a full upsert; dry-run skips Diff Push."""
    storage: RagStorage = client.app.state.storage
    doc_id, _image_id = _ingest_fixture_pdf(client)
    catalog_before, content_before = _fingerprints(storage, doc_id)
    _initialize(client)

    with patch(
        "rag.publish.diff_push.maybe_push_after_ingest",
        return_value=SYNC_RESULT,
    ) as dry_push:
        dry_text = _call_tool(
            client,
            "reindex_figures",
            {"doc_id": doc_id, "dry_run": True, "force": True},
            call_id=2,
        )
    dry = json.loads(dry_text)
    assert dry["status"] == "dry_run"
    assert int(dry["figures_reindexed"]) > 0
    assert "sync_push" not in dry
    dry_push.assert_not_called()
    dry_meta = storage.read_meta(doc_id)
    assert dry_meta is not None
    assert FIGURES_CONTENT_FINGERPRINT_KEY not in dry_meta.extra

    with patch(
        "rag.publish.diff_push.maybe_push_after_ingest",
        return_value=SYNC_RESULT,
    ) as live_push:
        live_text = _call_tool(
            client,
            "reindex_figures",
            {"doc_id": doc_id, "dry_run": False, "force": True},
            call_id=3,
        )
    live = json.loads(live_text)
    assert live["status"] == "ok"
    assert int(live["figures_reindexed"]) > 0
    assert live["sync_push"] == SYNC_RESULT
    live_push.assert_called_once()

    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert updated.extra.get(FIGURES_CONTENT_FINGERPRINT_KEY)
    catalog_after, content_after = _fingerprints(storage, doc_id)
    assert catalog_after != catalog_before
    assert content_after != content_before
    delta = _metadata_only_diff(
        storage,
        reader_catalog={doc_id: catalog_before},
        reader_content={doc_id: content_before},
    )
    assert doc_id in delta.catalog_doc_ids_upserted
    assert doc_id not in delta.catalog_doc_ids_metadata_only


def test_mcp_reindex_figures_all_attaches_sync_push(client: TestClient) -> None:
    """``reindex_figures(all=true)`` pushes once when any PDF was reindexed."""
    _ingest_fixture_pdf(client)
    _initialize(client)
    with patch(
        "rag.publish.diff_push.maybe_push_after_ingest",
        return_value=SYNC_RESULT,
    ) as live_push:
        live_text = _call_tool(
            client,
            "reindex_figures",
            {"all": True, "dry_run": False, "force": True},
            call_id=2,
        )
    live = json.loads(live_text)
    assert live["status"] == "ok"
    assert int(live["figures_reindexed"]) > 0
    assert live["sync_push"] == SYNC_RESULT
    live_push.assert_called_once()
