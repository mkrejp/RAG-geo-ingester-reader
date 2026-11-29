"""Tests for optional Qdrant server mode, scan caps, and fail-closed deletes."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    KeywordIndexParams,
    Memory,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from rag.config import COLLECTION_NAME
from rag.embeddings import TEXT_EMBEDDING_DIM
from rag.image_embed import IMAGE_EMBEDDING_DIM
from rag.qdrant_backend import (
    DEFAULT_INDEXING_THRESHOLD_KB,
    DEFAULT_MAX_SEGMENT_SIZE_KB,
    DEFAULT_MEMMAP_THRESHOLD_KB,
    DEFAULT_OPTIMIZATION_THREADS,
    DEFAULT_QDRANT_HNSW_EF,
    DEFAULT_SCAN_BATCH,
    DEFAULT_SCAN_MAX_POINTS,
    DEFAULT_SEGMENT_NUMBER,
    QDRANT_V20_STORAGE_ENV_KEYS,
    QdrantSchemaMismatchError,
    is_placeholder_image_vector,
    knowledge_collection_kwargs,
    payload_index_schema,
    prefetch_qdrant_page_cache,
    qdrant_mode,
    qdrant_prefer_grpc,
    resolve_qdrant_hnsw_ef,
    resolve_qdrant_quantization,
    resolve_qdrant_url,
    startup_backfill_enabled,
)
from rag.qdrant_migrate import migrate
from rag.qdrant_scan import iter_scrolled_points
from rag.qdrant_synth import parse_rss_anon_kb, run_scale_bench, unit_vector
from rag.vectorstore import TEXT_VECTOR_NAME, open_qdrant
from tests.conftest import AUTH_HEADERS, patched_embeddings

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


def test_qdrant_env_defaults(monkeypatch: MonkeyPatch) -> None:
    """Embedded mode, no quantization, no gRPC, no startup backfill."""
    for name in (
        "QDRANT_MODE",
        "QDRANT_URL",
        "QDRANT_HNSW_EF",
        "QDRANT_QUANTIZATION",
        "QDRANT_PREFER_GRPC",
        "RAG_STARTUP_BACKFILL",
    ):
        monkeypatch.delenv(name, raising=False)
    assert qdrant_mode() == "embedded"
    assert resolve_qdrant_url() == "http://127.0.0.1:6333"
    assert resolve_qdrant_hnsw_ef() == DEFAULT_QDRANT_HNSW_EF
    assert resolve_qdrant_quantization() == "none"
    assert qdrant_prefer_grpc() is False
    assert startup_backfill_enabled() is False
    assert DEFAULT_SCAN_BATCH == 64
    assert DEFAULT_SCAN_MAX_POINTS == 100_000
    assert "QDRANT__STORAGE__ON_DISK_PAYLOAD" in QDRANT_V20_STORAGE_ENV_KEYS
    assert "QDRANT__STORAGE__OPTIMIZERS__MEMMAP_THRESHOLD_KB" not in (
        QDRANT_V20_STORAGE_ENV_KEYS
    )


def test_knowledge_collection_kwargs_mmap_and_optimizer_limits() -> None:
    """Server collections mmap vectors/HNSW/payload and cap segment size."""
    kwargs = knowledge_collection_kwargs(server=True)
    text = kwargs["vectors_config"][TEXT_VECTOR_NAME]
    assert text.on_disk is True
    assert text.memory == Memory.COLD
    assert text.hnsw_config.on_disk is True
    assert text.hnsw_config.memory == Memory.COLD
    assert kwargs["on_disk_payload"] is True
    assert "quantization_config" not in kwargs
    optimizers = kwargs["optimizers_config"]
    assert optimizers.default_segment_number == DEFAULT_SEGMENT_NUMBER
    assert optimizers.max_optimization_threads == DEFAULT_OPTIMIZATION_THREADS
    assert optimizers.max_segment_size == DEFAULT_MAX_SEGMENT_SIZE_KB
    assert optimizers.memmap_threshold == DEFAULT_MEMMAP_THRESHOLD_KB
    assert optimizers.indexing_threshold == DEFAULT_INDEXING_THRESHOLD_KB


def test_payload_index_schema_on_disk_in_server() -> None:
    """Payload indexes mmap in server mode and stay typed in embedded."""
    embedded = payload_index_schema(PayloadSchemaType.KEYWORD, server=False)
    assert embedded == PayloadSchemaType.KEYWORD
    server = payload_index_schema(PayloadSchemaType.KEYWORD, server=True)
    assert isinstance(server, KeywordIndexParams)
    assert server.on_disk is True
    assert server.memory == Memory.COLD


def test_placeholder_image_vector_detection() -> None:
    """Local-mode dummy ones(512) is recognized so server writes can omit it."""
    assert is_placeholder_image_vector([1.0] * IMAGE_EMBEDDING_DIM) is True
    assert is_placeholder_image_vector([0.1] * IMAGE_EMBEDDING_DIM) is False
    assert is_placeholder_image_vector(None) is True


def test_open_qdrant_server_refuses_delete_on_mismatch(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    """Server mode raises and never calls ``delete_collection`` on mismatch."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("QDRANT_SERVER_DIR", str(tmp_path / "qdrant-server"))
    client = MagicMock()
    client.collection_exists.return_value = True
    info = MagicMock()
    info.config.params.vectors = VectorParams(size=1536, distance=Distance.COSINE)
    client.get_collection.return_value = info
    with patch("rag.vectorstore.make_qdrant_client", return_value=client):
        with pytest.raises(
            QdrantSchemaMismatchError, match="refusing delete_collection"
        ):
            open_qdrant(tmp_path / "qdrant")
    client.delete_collection.assert_not_called()


def test_iter_scrolled_points_honors_max_points(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Full-collection scroll stops at ``RAG_SCAN_MAX_POINTS``."""
    monkeypatch.setenv("RAG_SCAN_MAX_POINTS", "2")
    monkeypatch.setenv("RAG_SCAN_BATCH", "1")
    qdir = tmp_path / "qdrant"
    client = QdrantClient(path=str(qdir))
    try:
        client.create_collection(
            collection_name="scan_cap",
            vectors_config=VectorParams(size=4, distance=Distance.COSINE),
        )
        client.upsert(
            collection_name="scan_cap",
            points=[
                PointStruct(id=i, vector=[0.1, 0.2, 0.3, 0.4], payload={"n": i})
                for i in range(5)
            ],
            wait=True,
        )
        got = list(iter_scrolled_points(client, "scan_cap"))
        assert len(got) == 2
    finally:
        client.close()


def test_prefetch_qdrant_page_cache_respects_cap(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Prefetch reads mmap files sequentially and stops at the MiB cap."""
    root = tmp_path / "storage"
    root.mkdir()
    (root / "a.bin").write_bytes(b"x" * 2_000_000)
    (root / "b.bin").write_bytes(b"y" * 2_000_000)
    monkeypatch.setenv("RAG_QDRANT_PREFETCH_MAX_MB", "1")
    stats = prefetch_qdrant_page_cache(root)
    assert stats["files"] >= 1
    assert stats["bytes"] <= 1024 * 1024
    assert stats["bytes"] > 0


def test_migrate_default_is_dry_run(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """Migration without ``--apply`` does not create collections or upsert."""
    source = tmp_path / "points.jsonl"
    source.write_text(
        json.dumps(
            {
                "collection": COLLECTION_NAME,
                "id": "00000000-0000-0000-0000-000000000001",
                "vector": {TEXT_VECTOR_NAME: [0.1] * TEXT_EMBEDDING_DIM},
                "payload": {"doc_id": "d1"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    client = MagicMock()
    client.collection_exists.return_value = False
    monkeypatch.setattr(
        "rag.qdrant_migrate.make_qdrant_server_client", lambda _url: client
    )
    result = migrate(source, "http://127.0.0.1:6333")
    assert result["dry_run"] is True
    assert result["points_upserted"] == 0
    client.create_collection.assert_not_called()
    client.upsert.assert_not_called()
    assert inspect.signature(migrate).parameters["apply"].default is False


def test_embedded_synth_1x_2x_5x(tmp_path: Path) -> None:
    """Embedded synth upserts 1x/2x/5x points and reports qdrant_ms."""
    client = QdrantClient(path=str(tmp_path / "synth"))
    try:
        result = run_scale_bench(
            client,
            base_count=4,
            queries=1,
            keep=False,
            server=False,
        )
        rows = result["rows"]
        assert [row["scale"] for row in rows] == [1, 2, 5]
        assert [row["points"] for row in rows] == [4, 8, 20]
        for row in rows:
            assert row["qdrant_ms"] >= 0.0
            assert int(row["python_rss_anon_kb"]) >= 0
        assert not client.collection_exists(result["collection"])
    finally:
        client.close()


def test_health_reports_backend_and_warm(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``GET /health`` includes qdrant backend and warm flags in embedded mode."""
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as client:
            response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["qdrant_backend"] == "embedded"
    assert body["qdrant_ready"] is True
    assert body["warm"] is True


def test_health_503_when_warmup_required_and_cold(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """When warmup is on and the store is not warm, ``/health`` is 503."""
    monkeypatch.setenv("RAG_QDRANT_WARMUP", "1")
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        app.state.qdrant_warm = False
        with TestClient(app, headers=AUTH_HEADERS) as client:
            response = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["warm"] is False


def test_parse_rss_anon_and_unit_vector() -> None:
    """Synth helpers parse RssAnon and emit unit-length vectors."""
    status = "Name:\tpython\nRssAnon:\t1234 kB\nVmRSS:\t9999 kB\n"
    assert parse_rss_anon_kb(status) == 1234
    vector = unit_vector(3, dim=8)
    assert len(vector) == 8
    norm = sum(value * value for value in vector) ** 0.5
    assert abs(norm - 1.0) < 1e-6
