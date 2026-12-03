"""Subprocess ingest worker, memory cap, staging sweep, and async complete."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from rag.config import (
    INGEST_WORKER_INLINE,
    INGEST_WORKER_SUBPROCESS,
    resolve_embed_batch,
    resolve_ingest_worker_max_mb,
    resolve_upload_staging_ttl_sec,
)
from rag.ingest import INGEST_FAILED_STATUS, INGEST_READY_STATUS, ingest_path
from rag.ingest_lock import reset_ingest_gate
from rag.ingest_worker import (
    ALLOW_EMBEDDED_ENV,
    FAKE_EMBED_ENV,
    TEST_HOOK_ENV,
    WorkerCrashed,
    WorkerMemoryExceeded,
    parse_status_rss_mb,
    resolve_ingest_worker_mode,
    run_ingest_worker_process,
)
from rag.storage import RagStorage
from tests.conftest import AUTH_HEADERS, patched_embeddings

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch

_COLLECTION = "client_domain_knowledge"


def _sha256(data: bytes) -> str:
    """Return hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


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


def test_worker_defaults_inline_for_embedded(monkeypatch: MonkeyPatch) -> None:
    """Embedded Qdrant keeps inline ingest so SQLite is not double-opened."""
    monkeypatch.delenv("RAG_INGEST_WORKER", raising=False)
    monkeypatch.delenv("QDRANT_MODE", raising=False)
    monkeypatch.delenv(ALLOW_EMBEDDED_ENV, raising=False)
    assert resolve_ingest_worker_mode() == INGEST_WORKER_INLINE


def test_worker_subprocess_falls_back_in_embedded(monkeypatch: MonkeyPatch) -> None:
    """``RAG_INGEST_WORKER=subprocess`` warns and stays inline in embedded mode."""
    monkeypatch.setenv("RAG_INGEST_WORKER", "subprocess")
    monkeypatch.delenv("QDRANT_MODE", raising=False)
    monkeypatch.delenv(ALLOW_EMBEDDED_ENV, raising=False)
    assert resolve_ingest_worker_mode() == INGEST_WORKER_INLINE


def test_worker_subprocess_default_in_server_mode(monkeypatch: MonkeyPatch) -> None:
    """Server-mode Qdrant defaults to a per-document subprocess worker."""
    monkeypatch.delenv("RAG_INGEST_WORKER", raising=False)
    monkeypatch.setenv("QDRANT_MODE", "server")
    assert resolve_ingest_worker_mode() == INGEST_WORKER_SUBPROCESS


def test_worker_max_mb_default(monkeypatch: MonkeyPatch) -> None:
    """Default worker memory cap is 1536 MiB; ``0`` disables it."""
    monkeypatch.delenv("RAG_INGEST_WORKER_MAX_MB", raising=False)
    assert resolve_ingest_worker_max_mb() == 1536
    monkeypatch.setenv("RAG_INGEST_WORKER_MAX_MB", "0")
    assert resolve_ingest_worker_max_mb() == 0


def test_embed_batch_default(monkeypatch: MonkeyPatch) -> None:
    """Default ingest embedding batch is 32."""
    monkeypatch.delenv("RAG_EMBED_BATCH", raising=False)
    assert resolve_embed_batch() == 32


def test_parse_status_prefers_rss_anon() -> None:
    """Watchdog reads RssAnon, not address-space ``VmSize``."""
    blob = "VmSize:\t999999 kB\nVmRSS:\t204800 kB\nRssAnon:\t102400 kB\n"
    assert parse_status_rss_mb(blob) == pytest.approx(100.0)


def test_subprocess_worker_happy_path_pid_exits(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Worker process exits after ingest so the OS reclaims PyMuPDF RAM."""
    import subprocess

    rag_root = tmp_path / "rag"
    storage = RagStorage(rag_root)
    storage.ensure_layout()
    source = tmp_path / "note.txt"
    source.write_text("subprocess worker happy path", encoding="utf-8")
    monkeypatch.setenv(FAKE_EMBED_ENV, "1")
    monkeypatch.delenv(TEST_HOOK_ENV, raising=False)
    monkeypatch.setenv("RAG_INGEST_WORKER_MAX_MB", "0")
    job = {
        "rag_data_root": str(rag_root),
        "collection_name": _COLLECTION,
        "filename": "note.txt",
        "source_path": str(source),
        "sha256": _sha256(source.read_bytes()),
        "doc_id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "source_url": None,
        "metadata": None,
    }
    seen: dict[str, int] = {}
    real_popen = subprocess.Popen

    def _record_popen(*args: Any, **kwargs: Any) -> Any:
        """Capture the worker PID from Popen."""
        proc = real_popen(*args, **kwargs)
        seen["pid"] = int(proc.pid)
        return proc

    monkeypatch.setattr(subprocess, "Popen", _record_popen)
    result = run_ingest_worker_process(job)
    assert result["status"] == "Success"
    assert result["doc_id"] == job["doc_id"]
    assert "pid" in seen
    assert not Path(f"/proc/{seen['pid']}").exists()
    client = QdrantClient(path=str(storage.qdrant_dir))
    try:
        assert _count_doc_points(client, str(result["doc_id"])) >= 1
        meta = storage.read_meta(str(result["doc_id"]))
        assert meta is not None
        assert meta.status == INGEST_READY_STATUS
    finally:
        client.close()


def test_worker_sigkill_parent_marks_failed_and_retry_succeeds(
    rag_storage: RagStorage,
    qdrant_client: QdrantClient,
    fake_embed: Callable[[str], list[float]],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Simulated worker SIGKILL must not take down the parent process."""
    monkeypatch.setattr(
        "rag.ingest.resolve_ingest_worker_mode",
        lambda: INGEST_WORKER_SUBPROCESS,
    )

    def _crash(_job: dict[str, Any]) -> dict[str, Any]:
        """Pretend the worker was SIGKILL'd by the cgroup OOM killer."""
        raise WorkerCrashed("ingest worker killed by signal 9", reason="worker_signal")

    monkeypatch.setattr("rag.ingest.run_ingest_worker_process", _crash)
    source = tmp_path / "boom.txt"
    source.write_text("worker crash payload", encoding="utf-8")
    monkeypatch.setattr(
        "rag.ingest.get_ingest_embeddings",
        lambda texts, **_k: [fake_embed(text) for text in texts],
    )
    with pytest.raises(WorkerCrashed, match="signal 9"):
        ingest_path(
            storage=rag_storage,
            qdrant=qdrant_client,
            collection_name=_COLLECTION,
            filename="boom.txt",
            path=source,
        )
    catalog = rag_storage.list_documents()
    assert len(catalog) == 1
    doc_id = str(catalog[0]["doc_id"])
    meta = rag_storage.read_meta(doc_id)
    assert meta is not None
    assert meta.status == INGEST_FAILED_STATUS
    assert _count_doc_points(qdrant_client, doc_id) == 0

    monkeypatch.setattr(
        "rag.ingest.resolve_ingest_worker_mode",
        lambda: INGEST_WORKER_INLINE,
    )
    repaired = ingest_path(
        storage=rag_storage,
        qdrant=qdrant_client,
        collection_name=_COLLECTION,
        filename="boom.txt",
        path=source,
    )
    assert repaired["status"] == "Success"
    assert repaired["doc_id"] == doc_id
    ready = rag_storage.read_meta(doc_id)
    assert ready is not None
    assert ready.status == INGEST_READY_STATUS
    assert _count_doc_points(qdrant_client, doc_id) >= 1


def test_worker_memory_cap_kills_worker(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    """Watchdog SIGTERM/SIGKILL a worker that exceeds RssAnon cap."""
    rag_root = tmp_path / "rag"
    storage = RagStorage(rag_root)
    storage.ensure_layout()
    source = tmp_path / "alloc.txt"
    source.write_text("alloc", encoding="utf-8")
    monkeypatch.setenv(TEST_HOOK_ENV, "alloc")
    monkeypatch.setenv(FAKE_EMBED_ENV, "1")
    monkeypatch.setenv("RAG_INGEST_WORKER_MAX_MB", "32")
    job = {
        "rag_data_root": str(rag_root),
        "collection_name": _COLLECTION,
        "filename": "alloc.txt",
        "source_path": str(source),
        "sha256": _sha256(b"alloc"),
        "doc_id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
        "source_url": None,
        "metadata": None,
    }
    with pytest.raises(WorkerMemoryExceeded, match="RAG_INGEST_WORKER_MAX_MB"):
        run_ingest_worker_process(job)


def test_startup_sweeps_stale_staging_sessions(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """Crashed upload sessions must not leak on ``/data/rag/uploads``."""
    monkeypatch.setenv("RAG_UPLOAD_STAGING_TTL_SEC", "3600")
    stale = rag_root / "uploads" / "11111111-1111-1111-1111-111111111111"
    stale.mkdir(parents=True)
    (stale / "leftover.bin").write_bytes(b"x" * 64)
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        create_app(str(rag_root), accnt_data_root=str(accnt_root))
    assert not stale.exists()
    assert resolve_upload_staging_ttl_sec() == 3600


def test_upload_pdf_and_upload_use_ingest_path(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """Multipart uploads ingest from a disk path, not ``file.read()`` bytes."""
    seen: dict[str, int] = {"path": 0}
    real = None

    def _wrap(*args: Any, **kwargs: Any) -> Any:
        """Count path-based ingest calls."""
        seen["path"] += 1
        assert kwargs.get("path") is not None or (len(args) >= 1)
        return real(*args, **kwargs)

    with patched_embeddings(fake_embed):
        from rag.app import create_app
        from rag.routes import ingest_path as routes_ingest_path

        real = routes_ingest_path
        with patch("rag.routes.ingest_path", side_effect=_wrap):
            app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
            with TestClient(app, headers=AUTH_HEADERS) as client:
                up = client.post(
                    "/upload",
                    files={"file": ("note.txt", b"streamed path ingest", "text/plain")},
                )
                pdf = client.post(
                    "/upload-pdf",
                    files={
                        "file": (
                            "blank.pdf",
                            (
                                b"%PDF-1.0\n"
                                b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
                                b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
                                b"3 0 obj<</Type/Page/MediaBox[0 0 3 3]>>endobj\n"
                                b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
                                b"0000000052 00000 n \n0000000101 00000 n \n"
                                b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n149\n%%EOF\n"
                            ),
                            "application/pdf",
                        )
                    },
                )
    assert up.status_code == 200
    assert pdf.status_code == 200
    assert seen["path"] >= 2


def test_chunked_complete_does_not_read_assembled_bytes(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``POST /upload/{id}/complete`` must ingest the assembled path on disk."""
    payload = b"assembled path ingest " * 50
    digest = _sha256(payload)
    called = {"path": 0}

    def _wrap(*args: Any, **kwargs: Any) -> Any:
        """Require a filesystem path argument."""
        called["path"] += 1
        path = kwargs.get("path")
        assert path is not None
        assert Path(path).is_file()
        from rag.ingest import ingest_path as real_ingest_path

        return real_ingest_path(*args, **kwargs)

    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with (
            patch("rag.routes.ingest_path", side_effect=_wrap),
            TestClient(app, headers=AUTH_HEADERS) as client,
        ):
            init = client.post(
                "/upload/init",
                json={
                    "filename": "notes.txt",
                    "size": len(payload),
                    "sha256": digest,
                    "chunk_size": len(payload),
                },
            )
            upload_id = init.json()["upload_id"]
            assert (
                client.put(f"/upload/{upload_id}/chunks/0", content=payload).status_code
                == 200
            )
            complete = client.post(f"/upload/{upload_id}/complete")
    assert complete.status_code == 200
    assert called["path"] == 1
    assert not (rag_root / "uploads" / upload_id).exists()


def test_async_complete_returns_202_and_polls_ready(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``?async=1`` returns 202; polling reaches ``ready`` with the ingest result."""
    payload = b"async complete body"
    digest = _sha256(payload)
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with TestClient(app, headers=AUTH_HEADERS) as client:
            init = client.post(
                "/upload/init",
                json={
                    "filename": "async.txt",
                    "size": len(payload),
                    "sha256": digest,
                    "chunk_size": len(payload),
                },
            )
            upload_id = init.json()["upload_id"]
            client.put(f"/upload/{upload_id}/chunks/0", content=payload)
            complete = client.post(f"/upload/{upload_id}/complete?async=1")
            assert complete.status_code == 202
            body = complete.json()
            assert body["status"] == "processing"
            assert body["job_id"]
            status_url = body["status_url"]
            deadline = time.monotonic() + 8
            polled: dict[str, Any] = {}
            while time.monotonic() < deadline:
                polled = client.get(status_url).json()
                if polled.get("status") in {"ready", "failed"}:
                    break
                time.sleep(0.05)
            assert polled.get("status") == "ready"
            assert polled["result"]["status"] == "Success"
            assert not (rag_root / "uploads" / upload_id).exists()


def test_health_stays_fast_during_upload(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """``GET /health`` must not wait on a blocking ``/upload`` event-loop task."""
    import asyncio

    import httpx

    from rag.ingest import ingest_path as real_ingest_path

    started = Event()

    def _slow(*args: Any, **kwargs: Any) -> Any:
        """Hold ingest long enough for a concurrent health probe."""
        started.set()
        time.sleep(0.4)
        return real_ingest_path(*args, **kwargs)

    monkeypatch.setenv("RAG_INGEST_WAIT_SEC", "0")
    reset_ingest_gate()
    with patched_embeddings(fake_embed):
        from rag.app import create_app

        app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
        with patch("rag.routes.ingest_path", side_effect=_slow):

            async def _probe() -> tuple[int, float]:
                """Upload concurrently with a health probe on one ASGI app."""
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://test",
                    headers=AUTH_HEADERS,
                ) as client:
                    upload_task = asyncio.create_task(
                        client.post(
                            "/upload",
                            files={
                                "file": (
                                    "slow.txt",
                                    b"event loop probe",
                                    "text/plain",
                                )
                            },
                        )
                    )
                    deadline = time.monotonic() + 2
                    while not started.is_set() and time.monotonic() < deadline:
                        await asyncio.sleep(0.01)
                    t0 = time.perf_counter()
                    health = await client.get("/health")
                    elapsed = time.perf_counter() - t0
                    await upload_task
                    return health.status_code, elapsed

            status_code, elapsed = asyncio.run(_probe())
    assert status_code == 200
    assert elapsed < 0.2
