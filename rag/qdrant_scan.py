"""Capped, batched Qdrant scrolling so full-collection reads stay bounded."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterator
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Filter

from rag.logging_setup import get_logger
from rag.qdrant_backend import resolve_scan_batch, resolve_scan_max_points

logger = get_logger("rag.qdrant_scan")

SCAN_CAP_HIT_LIMIT = 32
SCAN_CAP_COLLECTION_LIMIT = 256
_scan_cap_hits: deque[dict[str, Any]] = deque(maxlen=SCAN_CAP_HIT_LIMIT)
_scan_cap_collections: OrderedDict[str, int] = OrderedDict()
_scan_cap_hit_total = 0


def reset_scan_cap_hits() -> None:
    """Clear recorded scan-cap events (tests and process start)."""
    global _scan_cap_hit_total
    _scan_cap_hits.clear()
    _scan_cap_collections.clear()
    _scan_cap_hit_total = 0


def record_scan_cap_hit(
    collection_name: str, *, cap: int, yielded: int
) -> dict[str, Any]:
    """Record that a full-collection scroll stopped at ``cap`` points.

    Keeps the last ``SCAN_CAP_HIT_LIMIT`` events so a hot process cannot grow
    the list without bound. ``scan_cap_hits`` is the lifetime total.
    Collection names live in a separate bounded counter so ``/health`` still
    lists every collection that has ever been truncated (up to
    ``SCAN_CAP_COLLECTION_LIMIT``), not only those in the last 32 events.
    """
    global _scan_cap_hit_total
    event = {
        "collection": collection_name,
        "cap": int(cap),
        "yielded": int(yielded),
    }
    _scan_cap_hit_total += 1
    _scan_cap_hits.append(event)
    name = str(collection_name).strip()
    if name:
        _scan_cap_collections[name] = _scan_cap_collections.get(name, 0) + 1
        _scan_cap_collections.move_to_end(name)
        while len(_scan_cap_collections) > SCAN_CAP_COLLECTION_LIMIT:
            _scan_cap_collections.popitem(last=False)
    return event


def scan_cap_hit_stats() -> dict[str, Any]:
    """Return process-wide scan truncation counters for ``/health``."""
    return {
        "scan_capped": _scan_cap_hit_total > 0,
        "scan_cap_hits": _scan_cap_hit_total,
        "scan_cap_hits_retained": len(_scan_cap_hits),
        "scan_cap_hit_limit": SCAN_CAP_HIT_LIMIT,
        "scan_cap_collections": sorted(_scan_cap_collections),
        "scan_cap_collection_limit": SCAN_CAP_COLLECTION_LIMIT,
        "scan_max_points": resolve_scan_max_points(),
    }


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

    ``RAG_SCAN_BATCH`` and ``RAG_SCAN_MAX_POINTS`` supply the defaults. A cap of
    ``0`` means unlimited (the embedded-mode default). Logs a warning and records
    a process-wide hit when a positive cap truncates the scan, so callers can
    tell a truncated geo/figure/trails rebuild from EOF.
    """
    if not client.collection_exists(collection_name):
        return
    batch = resolve_scan_batch() if batch_size is None else max(1, int(batch_size))
    if max_points is None:
        cap = resolve_scan_max_points()
    else:
        cap = max(0, int(max_points))
    yielded = 0
    offset: Any = None
    while True:
        take = batch if cap <= 0 else min(batch, cap - yielded)
        if take <= 0:
            break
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
            if cap > 0 and yielded >= cap:
                logger.warning(
                    "RAG_SCAN_MAX_POINTS=%s reached for collection %s; "
                    "geo/figure/trails indexes may be incomplete",
                    cap,
                    collection_name,
                )
                record_scan_cap_hit(collection_name, cap=cap, yielded=yielded)
                return
        if offset is None:
            break
