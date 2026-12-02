"""Tests for the global ingest semaphore and ``/health`` ``ingest_busy``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING

from fastapi.testclient import TestClient

from rag.ingest_lock import (
    IngestBusyError,
    ingest_busy,
    ingest_slot,
    reset_ingest_gate,
    resolve_ingest_concurrency,
)
from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.test_qdrant_backend import _health_payload

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


def test_ingest_concurrency_default_is_one(monkeypatch: MonkeyPatch) -> None:
    """Default ``RAG_INGEST_CONCURRENCY`` is 1."""
    monkeypatch.delenv("RAG_INGEST_CONCURRENCY", raising=False)
    reset_ingest_gate()
    assert resolve_ingest_concurrency() == 1


def test_ingest_wait_zero_raises_when_busy(monkeypatch: MonkeyPatch) -> None:
    """``RAG_INGEST_WAIT_SEC=0`` fails immediately when a slot is held."""
    monkeypatch.setenv("RAG_INGEST_WAIT_SEC", "0")
    reset_ingest_gate()
    with ingest_slot():
        assert ingest_busy() is True
        try:
            with ingest_slot():
                raise AssertionError("second slot should not be acquired")
        except IngestBusyError as exc:
            assert "busy" in str(exc)


def test_health_reports_ingest_busy(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
) -> None:
    """``GET /health`` includes ``ingest_busy`` while an ingest slot is held."""
    reset_ingest_gate()
    with ingest_slot():
        body = _health_payload(rag_root, accnt_root, fake_embed)
        assert body["ingest_busy"] is True
    assert ingest_busy() is False


def test_upload_returns_429_when_ingest_busy(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """HTTP ingest returns 429 when ``RAG_INGEST_WAIT_SEC=0`` and a slot is held."""
    monkeypatch.setenv("RAG_INGEST_WAIT_SEC", "0")
    reset_ingest_gate()
    holding = Event()
    released = Event()

    def _hold() -> None:
        with ingest_slot():
            holding.set()
            released.wait(timeout=8)

    worker = Thread(target=_hold, daemon=True)
    worker.start()
    assert holding.wait(timeout=2)
    try:
        with patched_embeddings(fake_embed):
            from rag.app import create_app

            app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
            with TestClient(app, headers=AUTH_HEADERS) as client:
                response = client.post(
                    "/upload",
                    files={"file": ("note.txt", b"blocked ingest", "text/plain")},
                )
        assert response.status_code == 429
        assert response.headers.get("retry-after") == "5"
    finally:
        released.set()
        worker.join(timeout=5)
    assert ingest_busy() is False
