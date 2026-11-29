"""Tests for optional Qdrant server mode, scan caps, and fail-closed deletes."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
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
    DEFAULT_UPSERT_BATCH,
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
    resolve_qdrant_upsert_batch,
    resolve_qdrant_url,
    resolve_scan_max_points,
    startup_backfill_enabled,
    upsert_points_batched,
)
from rag.qdrant_migrate import migrate
from rag.qdrant_scan import (
    SCAN_CAP_HIT_LIMIT,
    iter_scrolled_points,
    record_scan_cap_hit,
    reset_scan_cap_hits,
    scan_cap_hit_stats,
)
from rag.qdrant_synth import (
    DEFAULT_BASE_COUNT,
    DEFAULT_INDEX_WAIT_S,
    QUERY_NOISE,
    STORED_JITTER,
    SYNTH_COLLECTION,
    SynthCollectionError,
    cluster_count,
    clustered_vector,
    invalid_row_exit_code,
    measure_search,
    noisy_query_vector,
    parse_rss_anon_kb,
    recall_at_k,
    require_synth_collection,
    resolve_synth_clusters,
    run_scale_bench,
    unit_vector,
    wait_for_collection_indexed,
)
from rag.vectorstore import TEXT_VECTOR_NAME, open_qdrant
from tests.conftest import AUTH_HEADERS, patched_embeddings

if TYPE_CHECKING:
    from _pytest.logging import LogCaptureFixture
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
        "RAG_SCAN_MAX_POINTS",
        "RAG_QDRANT_UPSERT_BATCH",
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
    assert DEFAULT_UPSERT_BATCH == 128
    assert resolve_qdrant_upsert_batch() == 128
    assert resolve_scan_max_points() == 0
    assert "QDRANT__STORAGE__ON_DISK_PAYLOAD" in QDRANT_V20_STORAGE_ENV_KEYS
    assert "QDRANT__STORAGE__WAL__WAL_CAPACITY_MB" in QDRANT_V20_STORAGE_ENV_KEYS
    assert (
        "QDRANT__STORAGE__OPTIMIZERS__FLUSH_INTERVAL_SEC" in QDRANT_V20_STORAGE_ENV_KEYS
    )
    assert "QDRANT__SERVICE__MAX_REQUEST_SIZE_MB" in QDRANT_V20_STORAGE_ENV_KEYS
    assert "QDRANT__STORAGE__OPTIMIZERS__MEMMAP_THRESHOLD_KB" not in (
        QDRANT_V20_STORAGE_ENV_KEYS
    )


def test_startup_backfill_ignored_in_server_mode(monkeypatch: MonkeyPatch) -> None:
    """Server mode never runs start-up payload backfill, even if env is 1."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.setenv("RAG_STARTUP_BACKFILL", "1")
    assert startup_backfill_enabled() is False


def test_upsert_points_batched_honours_wait_and_batch_size(
    monkeypatch: MonkeyPatch,
) -> None:
    """Write helper splits points and always passes wait=True."""
    monkeypatch.setenv("RAG_QDRANT_UPSERT_BATCH", "2")
    client = MagicMock()
    points = [object(), object(), object(), object(), object()]
    written = upsert_points_batched(client, collection_name="c", points=points)
    assert written == 5
    assert client.upsert.call_count == 3
    sizes = [len(call.kwargs["points"]) for call in client.upsert.call_args_list]
    assert sizes == [2, 2, 1]
    assert all(call.kwargs["wait"] is True for call in client.upsert.call_args_list)
    assert all(
        call.kwargs["collection_name"] == "c" for call in client.upsert.call_args_list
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
    tmp_path: Path, monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    """Full-collection scroll stops at ``RAG_SCAN_MAX_POINTS`` and records a hit."""
    reset_scan_cap_hits()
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
        with caplog.at_level("WARNING"):
            got = list(iter_scrolled_points(client, "scan_cap"))
        assert len(got) == 2
        assert "RAG_SCAN_MAX_POINTS=2" in caplog.text
        assert "incomplete" in caplog.text
        stats = scan_cap_hit_stats()
        assert stats["scan_capped"] is True
        assert stats["scan_cap_hits"] == 1
        assert stats["scan_cap_collections"] == ["scan_cap"]
        assert stats["scan_max_points"] == 2
    finally:
        client.close()
        reset_scan_cap_hits()


def test_scan_cap_hits_are_bounded() -> None:
    """Scan-cap event list keeps the last N hits and a lifetime total."""
    reset_scan_cap_hits()
    extra = 10
    try:
        for index in range(SCAN_CAP_HIT_LIMIT + extra):
            record_scan_cap_hit(f"cap_{index}", cap=1, yielded=1)
        stats = scan_cap_hit_stats()
        assert stats["scan_cap_hit_limit"] == SCAN_CAP_HIT_LIMIT
        assert stats["scan_cap_hits"] == SCAN_CAP_HIT_LIMIT + extra
        assert stats["scan_cap_hits_retained"] == SCAN_CAP_HIT_LIMIT
        collections = stats["scan_cap_collections"]
        assert isinstance(collections, list)
        assert "cap_0" in collections
        assert f"cap_{SCAN_CAP_HIT_LIMIT + extra - 1}" in collections
        assert stats["scan_capped"] is True
    finally:
        reset_scan_cap_hits()


def test_iter_scrolled_points_embedded_default_is_unlimited(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Embedded mode with unset ``RAG_SCAN_MAX_POINTS`` yields every point."""
    reset_scan_cap_hits()
    monkeypatch.delenv("RAG_SCAN_MAX_POINTS", raising=False)
    monkeypatch.delenv("QDRANT_MODE", raising=False)
    qdir = tmp_path / "qdrant"
    client = QdrantClient(path=str(qdir))
    try:
        client.create_collection(
            collection_name="scan_all",
            vectors_config=VectorParams(size=4, distance=Distance.COSINE),
        )
        client.upsert(
            collection_name="scan_all",
            points=[
                PointStruct(id=i, vector=[0.1, 0.2, 0.3, 0.4], payload={"n": i})
                for i in range(5)
            ],
            wait=True,
        )
        got = list(iter_scrolled_points(client, "scan_all"))
        assert len(got) == 5
        assert scan_cap_hit_stats()["scan_capped"] is False
    finally:
        client.close()
        reset_scan_cap_hits()


def test_resolve_scan_max_points_server_default(monkeypatch: MonkeyPatch) -> None:
    """Server mode still defaults the scroll cap to 100000."""
    monkeypatch.setenv("QDRANT_MODE", "server")
    monkeypatch.delenv("RAG_SCAN_MAX_POINTS", raising=False)
    assert resolve_scan_max_points() == DEFAULT_SCAN_MAX_POINTS
    monkeypatch.setenv("RAG_SCAN_MAX_POINTS", "off")
    assert resolve_scan_max_points() == 0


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


def test_synth_rejects_knowledge_collection_before_writes() -> None:
    """``--collection client_domain_knowledge`` must not create, upsert, or delete."""
    client = MagicMock()
    with pytest.raises(SynthCollectionError, match="rag_synth_"):
        run_scale_bench(client, collection=COLLECTION_NAME, server=False)
    client.collection_exists.assert_not_called()
    client.create_collection.assert_not_called()
    client.upsert.assert_not_called()
    client.delete_collection.assert_not_called()
    require_synth_collection(SYNTH_COLLECTION)
    with pytest.raises(SynthCollectionError):
        require_synth_collection("rag_synth")


def test_synth_cli_rejects_knowledge_collection() -> None:
    """``rag-qdrant-synth.py --collection`` must reject names without ``rag_synth_``."""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "rag-qdrant-synth.py"),
            "--collection",
            COLLECTION_NAME,
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "RAG_SKIP_DEFAULT_APP": "1"},
    )
    assert result.returncode == 2
    assert "rag_synth_" in result.stderr
    assert COLLECTION_NAME in result.stderr


def test_embedded_synth_1x_2x_5x(tmp_path: Path) -> None:
    """Embedded synth upserts 1x/2x/5x points and reports latency plus recall."""
    client = QdrantClient(path=str(tmp_path / "synth"))
    try:
        result = run_scale_bench(
            client,
            base_count=4,
            queries=4,
            keep=False,
            server=False,
        )
        rows = result["rows"]
        assert [row["scale"] for row in rows] == [1, 2, 5]
        assert [row["points"] for row in rows] == [4, 8, 20]
        for row in rows:
            assert row["qdrant_ms"] >= 0.0
            assert row["qdrant_ms_p50"] >= 0.0
            assert row["qdrant_ms_p95"] >= row["qdrant_ms_p50"]
            assert row["valid"] is True
            assert row["recall_at_10"] == 1.0
            assert row["clusters"] == cluster_count(4)
            assert row["index_wait_timed_out"] is False
            assert int(row["python_rss_anon_kb"]) >= 0
        assert not client.collection_exists(result["collection"])
    finally:
        client.close()


def _health_payload(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> dict[str, object]:
    """Return a 200 ``/health`` JSON body from a fresh embedded app."""
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as client:
            response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload, dict)
    return payload


def test_health_reports_backend_and_warm(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``GET /health`` includes qdrant backend and warm flags in embedded mode."""
    reset_scan_cap_hits()
    body = _health_payload(rag_root, accnt_root, fake_embed)
    assert body["qdrant_backend"] == "embedded"
    assert body["qdrant_ready"] is True
    assert body["warm"] is True
    assert body["ingest_busy"] is False
    assert body["scan_capped"] is False
    assert body["scan_cap_hits"] == 0
    assert body["scan_max_points"] == 0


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


def test_health_exposes_scan_cap_hit(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``/health`` reports truncated full-collection scrolls without going 503."""
    reset_scan_cap_hits()
    record_scan_cap_hit(COLLECTION_NAME, cap=2, yielded=2)
    try:
        body = _health_payload(rag_root, accnt_root, fake_embed)
        assert body["scan_capped"] is True
        assert body["scan_cap_hits"] == 1
        collections = body["scan_cap_collections"]
        assert isinstance(collections, list)
        assert COLLECTION_NAME in collections
    finally:
        reset_scan_cap_hits()


def test_parse_rss_anon_and_unit_vector() -> None:
    """Synth helpers parse RssAnon and emit non-degenerate unit vectors."""
    status = "Name:\tpython\nRssAnon:\t1234 kB\nVmRSS:\t9999 kB\n"
    assert parse_rss_anon_kb(status) == 1234
    vector = unit_vector(3, dim=8)
    assert len(vector) == 8
    norm = sum(value * value for value in vector) ** 0.5
    assert abs(norm - 1.0) < 1e-6
    left = unit_vector(1, dim=64)
    right = unit_vector(2, dim=64)
    cosine = sum(a * b for a, b in zip(left, right, strict=True))
    assert abs(cosine) < 0.5
    assert recall_at_k(["a", "b", "c"], ["b", "c", "d"], k=3) == pytest.approx(2 / 3)
    assert recall_at_k(["a", "b"], ["a", "b"], k=10) == 1.0


def test_clustered_vectors_and_noisy_queries() -> None:
    """Same-cluster neighbors beat other clusters; query noise stays nearest."""
    assert STORED_JITTER == 0.03
    assert QUERY_NOISE < STORED_JITTER
    assert cluster_count(4) == 8
    assert cluster_count(8) == 8
    assert cluster_count(119) == 8
    assert cluster_count(150) == 10
    assert cluster_count(256) == 17
    assert cluster_count(41_000) == 2_733
    assert resolve_synth_clusters(None, None) == cluster_count(DEFAULT_BASE_COUNT)
    assert resolve_synth_clusters(None, 41_000) == 2_733
    assert resolve_synth_clusters(None, 256) == 17
    assert resolve_synth_clusters(None, 256) != cluster_count(256 * 5)
    assert resolve_synth_clusters(99, 41_000) == 99
    dim = 32
    clusters = 4
    same_a = clustered_vector(0, clusters=clusters, dim=dim)
    same_b = clustered_vector(4, clusters=clusters, dim=dim)
    other = clustered_vector(1, clusters=clusters, dim=dim)

    def cosine(left: list[float], right: list[float]) -> float:
        """Return the dot product of two unit vectors."""
        return sum(a * b for a, b in zip(left, right, strict=True))

    assert cosine(same_a, same_b) > cosine(same_a, other)
    query = noisy_query_vector(0, clusters=clusters, dim=dim)
    stored_match = clustered_vector(0, clusters=clusters, dim=dim)
    stored_same_cluster = clustered_vector(4, clusters=clusters, dim=dim)
    stored_other = clustered_vector(1, clusters=clusters, dim=dim)
    assert cosine(query, stored_match) > cosine(query, stored_same_cluster)
    assert cosine(query, stored_match) > cosine(query, stored_other)


def test_wait_for_collection_indexed_until_green() -> None:
    """Index wait polls until status is green, then returns indexed counts."""
    client = MagicMock()
    client.collection_exists.return_value = True
    client.get_collection.side_effect = [
        SimpleNamespace(
            status="yellow",
            optimizer_status="ok",
            points_count=10,
            indexed_vectors_count=0,
        ),
        SimpleNamespace(
            status="green",
            optimizer_status="ok",
            points_count=10,
            indexed_vectors_count=10,
        ),
    ]
    info = wait_for_collection_indexed(
        client, SYNTH_COLLECTION, timeout_s=1.0, poll_s=0.0
    )
    assert info["ready"] is True
    assert info["timed_out"] is False
    assert info["status"] == "green"
    assert info["indexed_vectors_count"] == 10
    assert client.get_collection.call_count == 2


def test_index_timeout_marks_row_invalid() -> None:
    """Index wait timeout skips search and leaves recall unset."""
    client = MagicMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        status="yellow",
        optimizer_status="ok",
        points_count=10,
        indexed_vectors_count=0,
    )
    result = measure_search(
        client,
        collection=SYNTH_COLLECTION,
        queries=4,
        timeout_s=0.0,
        clusters=8,
    )
    assert result["valid"] is False
    assert result["reason"] == "index_wait_timeout"
    assert result["recall_at_10"] is None
    assert result["qdrant_ms"] is None
    assert result["qdrant_ms_p50"] is None
    assert result["qdrant_ms_p95"] is None
    assert result["index_wait_timed_out"] is True
    client.query_points.assert_not_called()
    client.count.assert_not_called()
    timed_out = measure_search(
        client,
        collection=SYNTH_COLLECTION,
        queries=4,
        timeout_s=0.0,
    )
    assert timed_out["clusters"] == cluster_count(DEFAULT_BASE_COUNT)
    assert inspect.getsource(measure_search).count("cluster_count(point_count)") == 0


def test_invalid_row_exit_code() -> None:
    """CLI must exit 1 when any synth row is invalid."""
    assert invalid_row_exit_code({"rows": [{"valid": True}]}) == 0
    assert invalid_row_exit_code({"rows": []}) == 0
    assert (
        invalid_row_exit_code(
            {"rows": [{"valid": False, "reason": "index_wait_timeout"}]}
        )
        == 1
    )


def test_index_timeout_default_is_ten_minutes() -> None:
    """Synth bench and CLI default index wait is 600 seconds."""
    assert DEFAULT_INDEX_WAIT_S == 600.0
    assert inspect.signature(run_scale_bench).parameters["timeout_s"].default == 600.0
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "rag-qdrant-synth.py").read_text(encoding="utf-8")
    assert "--index-timeout" in script
    assert "DEFAULT_INDEX_WAIT_S" in script
