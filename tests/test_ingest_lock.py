"""Tests for the global ingest semaphore and ``/health`` ``ingest_busy``."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any

from fastapi.testclient import TestClient

from rag.ingest_lock import (
    DEFAULT_INGEST_WAIT_SEC,
    IngestBusyError,
    ingest_busy,
    ingest_slot,
    reset_ingest_gate,
    resolve_ingest_concurrency,
    resolve_ingest_wait_sec,
)
from tests.conftest import AUTH_HEADERS, patched_embeddings
from tests.test_mcp_read_token import (
    MCP_HOST_HEADERS,
    _initialize,
    _sse_or_json_payload,
)
from tests.test_qdrant_backend import _health_payload

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


def _occupy_ingest_slot() -> tuple[Thread, Event]:
    """Hold one ingest slot on a daemon thread until the Event is set."""
    holding = Event()
    released = Event()

    def _hold() -> None:
        with ingest_slot():
            holding.set()
            released.wait(timeout=8)

    worker = Thread(target=_hold, daemon=True)
    worker.start()
    assert holding.wait(timeout=2)
    return worker, released


def _mcp_tool_text(payload: dict[str, Any]) -> str:
    """Return the first text content block from an MCP tools/call result."""
    result = payload.get("result")
    assert isinstance(result, dict)
    content = result.get("content")
    assert isinstance(content, list)
    assert content
    block = content[0]
    assert isinstance(block, dict)
    text = block.get("text")
    assert isinstance(text, str)
    return text


@contextmanager
def _busy_app_client(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> Iterator[TestClient]:
    """Hold an ingest slot and yield a TestClient with embeddings patched."""
    monkeypatch.setenv("RAG_INGEST_WAIT_SEC", "0")
    reset_ingest_gate()
    worker, released = _occupy_ingest_slot()
    try:
        with patched_embeddings(fake_embed):
            from rag.app import create_app

            app = create_app(str(rag_root), accnt_data_root=str(accnt_root))
            with TestClient(app, headers=AUTH_HEADERS) as client:
                yield client
    finally:
        released.set()
        worker.join(timeout=5)
    assert ingest_busy() is False


def test_ingest_concurrency_default_is_one(monkeypatch: MonkeyPatch) -> None:
    """Default ``RAG_INGEST_CONCURRENCY`` is 1."""
    monkeypatch.delenv("RAG_INGEST_CONCURRENCY", raising=False)
    reset_ingest_gate()
    assert resolve_ingest_concurrency() == 1


def test_ingest_wait_default_is_thirty_seconds(monkeypatch: MonkeyPatch) -> None:
    """Unset ``RAG_INGEST_WAIT_SEC`` waits 30 seconds, not forever."""
    monkeypatch.delenv("RAG_INGEST_WAIT_SEC", raising=False)
    reset_ingest_gate()
    assert resolve_ingest_wait_sec() == DEFAULT_INGEST_WAIT_SEC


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
    with _busy_app_client(rag_root, accnt_root, fake_embed, monkeypatch) as client:
        response = client.post(
            "/upload",
            files={"file": ("note.txt", b"blocked ingest", "text/plain")},
        )
        pdf = client.post(
            "/upload-pdf",
            files={
                "file": (
                    "x.pdf",
                    b"%PDF-1.0\ntrailer<</Size 0>>\n%%EOF\n",
                    "application/pdf",
                )
            },
        )
    assert response.status_code == 429
    assert response.headers.get("retry-after") == "30"
    detail = response.json()["detail"]
    assert detail["error"] == "ingest_busy"
    assert detail["retry_after"] == 30
    assert detail["status"] == "busy"
    assert pdf.status_code == 429
    assert pdf.headers.get("retry-after") == "30"


def test_mcp_ingest_text_returns_structured_busy(
    rag_root: Path,
    accnt_root: Path,
    fake_embed: Callable[[str], list[float]],
    monkeypatch: MonkeyPatch,
) -> None:
    """MCP ingest_text returns JSON busy + retry_after instead of plain text."""
    with _busy_app_client(rag_root, accnt_root, fake_embed, monkeypatch) as client:
        _initialize(client, AUTH_HEADERS)
        response = client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "ingest_text",
                    "arguments": {
                        "filename": "note.txt",
                        "content": "blocked mcp ingest",
                    },
                },
            },
            headers={**MCP_HOST_HEADERS, **AUTH_HEADERS},
        )
    assert response.status_code == 200
    payload = _sse_or_json_payload(response)
    body = json.loads(_mcp_tool_text(payload))
    assert body["error"] == "ingest_busy"
    assert body["status"] == "busy"
    assert body["retry_after"] == 30
    assert "Error ingesting text" not in json.dumps(payload)
