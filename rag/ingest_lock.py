"""Process-wide ingest concurrency gate.

``RAG_INGEST_CONCURRENCY`` (default 1) bounds overlapping ``ingest_bytes``
work so peak RAM does not multiply. ``/health`` reports ``ingest_busy`` from
the in-flight count.

``RAG_INGEST_WAIT_SEC`` controls what a blocked caller does:

- unset / empty / negative: wait until a slot is free (default)
- ``0``: fail immediately with ``IngestBusyError`` (HTTP 429)
- positive: wait that many seconds, then ``IngestBusyError``
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore, Lock

DEFAULT_INGEST_CONCURRENCY = 1

_state_lock = Lock()
_in_flight = 0
_semaphore: BoundedSemaphore | None = None
_semaphore_n: int | None = None


class IngestBusyError(RuntimeError):
    """Raised when the ingest semaphore cannot be acquired in time."""


def _positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment variable."""
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        return default
    return value if value > 0 else default


def resolve_ingest_concurrency() -> int:
    """Return max overlapping ingests (``RAG_INGEST_CONCURRENCY``, default 1)."""
    return _positive_int_env("RAG_INGEST_CONCURRENCY", DEFAULT_INGEST_CONCURRENCY)


def resolve_ingest_wait_sec() -> float | None:
    """Return acquire timeout in seconds, or ``None`` to wait forever.

    ``0`` means non-blocking. Unset / empty / negative means wait forever.
    """
    raw = os.getenv("RAG_INGEST_WAIT_SEC")
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    if value < 0:
        return None
    return value


def ingest_busy() -> bool:
    """Return whether at least one ingest currently holds a slot."""
    with _state_lock:
        return _in_flight > 0


def ingest_in_flight() -> int:
    """Return how many ingest slots are currently held."""
    with _state_lock:
        return _in_flight


def reset_ingest_gate() -> None:
    """Drop the semaphore and in-flight counter (tests only)."""
    global _semaphore, _semaphore_n, _in_flight
    with _state_lock:
        _semaphore = None
        _semaphore_n = None
        _in_flight = 0


def _semaphore_for(limit: int) -> BoundedSemaphore:
    """Return the process semaphore, recreating it when the limit changes."""
    global _semaphore, _semaphore_n
    with _state_lock:
        if _semaphore is None or _semaphore_n != limit:
            _semaphore = BoundedSemaphore(limit)
            _semaphore_n = limit
        return _semaphore


@contextmanager
def ingest_slot() -> Iterator[None]:
    """Hold one ingest slot until the ``with`` block exits.

    Raises:
        IngestBusyError: When ``RAG_INGEST_WAIT_SEC`` expires without a slot.
    """
    global _in_flight
    limit = resolve_ingest_concurrency()
    wait = resolve_ingest_wait_sec()
    semaphore = _semaphore_for(limit)
    acquired = semaphore.acquire(timeout=wait)
    if not acquired:
        raise IngestBusyError("ingest busy")
    with _state_lock:
        _in_flight += 1
    try:
        yield
    finally:
        with _state_lock:
            _in_flight = max(0, _in_flight - 1)
        semaphore.release()
