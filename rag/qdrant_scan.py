"""Capped, batched Qdrant scrolling so full-collection reads stay bounded."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Filter

from rag.logging_setup import get_logger
from rag.qdrant_backend import resolve_scan_batch, resolve_scan_max_points

logger = get_logger("rag.qdrant_scan")


def iter_scrolled_points(
    client: QdrantClient,
    collection_name: str,
    *,
    scroll_filter: Filter | None = None,
    with_payload: bool | list[str] = True,
    with_vectors: bool | list[str] = False,
    batch_size: int | None = None,
    max_points: int | None = None,
) -> Iterator[Any]:
    """Yield points from ``collection_name`` in batches, stopping at ``max_points``.

    ``RAG_SCAN_BATCH`` and ``RAG_SCAN_MAX_POINTS`` supply the defaults. Logs a
    warning when the cap is hit so callers can tell a truncated scan from EOF.
    """
    if not client.collection_exists(collection_name):
        return
    batch = resolve_scan_batch() if batch_size is None else max(1, int(batch_size))
    cap = resolve_scan_max_points() if max_points is None else max(0, int(max_points))
    if cap <= 0:
        return
    yielded = 0
    offset: Any = None
    while yielded < cap:
        take = min(batch, cap - yielded)
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=take,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
        )
        if not points:
            break
        for point in points:
            yield point
            yielded += 1
            if yielded >= cap:
                logger.warning(
                    "RAG_SCAN_MAX_POINTS=%s reached for collection %s",
                    cap,
                    collection_name,
                )
                return
        if offset is None:
            break
