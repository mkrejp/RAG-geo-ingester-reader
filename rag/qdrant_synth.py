"""Synthetic 1x / 2x / 5x Qdrant load for mmap RSS vs search latency (K7a)."""

from __future__ import annotations

import math
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, SearchParams, VectorParams

from rag.config import COLLECTION_NAME
from rag.embeddings import TEXT_EMBEDDING_DIM
from rag.logging_setup import get_logger
from rag.qdrant_backend import (
    DEFAULT_QDRANT_URL,
    knowledge_collection_kwargs,
    make_qdrant_server_client,
    resolve_qdrant_hnsw_ef,
    resolve_qdrant_url,
    upsert_points_batched,
)
from rag.vectorstore import TEXT_VECTOR_NAME

logger = get_logger("rag.qdrant_synth")

SCALE_FACTORS: tuple[int, ...] = (1, 2, 5)
DEFAULT_BASE_COUNT = 256
DEFAULT_SEARCH_LIMIT = 10
DEFAULT_QUERIES = 8
SYNTH_COLLECTION_PREFIX = "rag_synth_"
SYNTH_COLLECTION = "rag_synth_k7a"


class SynthCollectionError(ValueError):
    """Raised when a synth helper is pointed at a non-scratch collection."""


def require_synth_collection(name: str) -> str:
    """Return ``name`` if it starts with ``rag_synth_``; otherwise raise.

    Must run before any create, upsert, search, or ``delete_collection`` so a
    mistyped ``--collection client_domain_knowledge`` cannot wipe production.
    """
    stripped = str(name or "").strip()
    if not stripped.startswith(SYNTH_COLLECTION_PREFIX):
        raise SynthCollectionError(
            f"synth collection must start with {SYNTH_COLLECTION_PREFIX!r}, "
            f"got {name!r} (refusing write/delete of {COLLECTION_NAME})"
        )
    return stripped


def parse_rss_anon_kb(status_text: str) -> int:
    """Return ``RssAnon`` kilobytes from a ``/proc/*/status`` blob."""
    for line in status_text.splitlines():
        if line.startswith("RssAnon:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return 0
            return 0
    return 0


def anonymous_rss_kb(pid: int | None = None) -> int:
    """Read anonymous RSS in KiB from ``/proc/<pid>/status`` (0 if missing)."""
    target = os.getpid() if pid is None else int(pid)
    path = Path(f"/proc/{target}/status")
    if not path.is_file():
        return 0
    try:
        return parse_rss_anon_kb(path.read_text(encoding="utf-8"))
    except OSError:
        return 0


def qdrant_server_pid() -> int | None:
    """Return the Qdrant server pid from ``QDRANT_PID`` or ``/proc``.

    Best-effort: prefers ``QDRANT_PID``, then a process whose comm is
    ``qdrant``. Returns ``None`` when nothing matches.
    """
    raw = os.getenv("QDRANT_PID", "").strip()
    if raw:
        try:
            pid = int(raw)
        except ValueError:
            pid = 0
        if pid > 0 and Path(f"/proc/{pid}/status").is_file():
            return pid
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        comm = entry / "comm"
        try:
            name = comm.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if name == "qdrant":
            return int(entry.name)
    return None


def unit_vector(index: int, dim: int = TEXT_EMBEDDING_DIM) -> list[float]:
    """Return a deterministic non-degenerate unit vector for ``index``.

    Independent Gaussian coordinates (seeded by ``index``) avoid the near-tie
    clusters of a shared sine lattice, which made HNSW recall@10 collapse.
    """
    rng = random.Random(int(index) * 1_000_003 + 17)
    values = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0.0:
        values[0] = 1.0
        return values
    return [value / norm for value in values]


def percentile(values: Sequence[float], pct: float) -> float:
    """Return a linear-interpolation percentile of ``values``."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def recall_at_k(left: Sequence[str], right: Sequence[str], *, k: int) -> float:
    """Return overlap of two top-k id lists over the size of ``left``'s top-k.

    Using ``|intersection| / |exact top-k|`` stays 1.0 when the collection has
    fewer than ``k`` points but both searches return the same ids. A fixed
    denominator of ``k`` would report 0.4 at 4 points even for identical lists.
    """
    if k <= 0:
        return 0.0
    left_ids = [str(item) for item in list(left)[:k]]
    right_ids = [str(item) for item in list(right)[:k]]
    if not left_ids:
        return 0.0
    return len(set(left_ids) & set(right_ids)) / float(len(left_ids))


def _point_id(index: int) -> str:
    """Return a stable UUID for synthetic point ``index``."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"rag-synth:{index}"))


def _count_points(client: QdrantClient, collection: str) -> int:
    """Return the exact point count, or 0 when the collection is missing."""
    if not client.collection_exists(collection):
        return 0
    return int(client.count(collection_name=collection, exact=True).count)


def ensure_synth_collection(
    client: QdrantClient,
    *,
    collection: str = SYNTH_COLLECTION,
    server: bool = True,
) -> None:
    """Create the synthetic collection if it is missing (never recreates)."""
    collection = require_synth_collection(collection)
    if client.collection_exists(collection):
        return
    if server:
        client.create_collection(
            collection_name=collection, **knowledge_collection_kwargs(server=True)
        )
        return
    client.create_collection(
        collection_name=collection,
        vectors_config={
            TEXT_VECTOR_NAME: VectorParams(
                size=TEXT_EMBEDDING_DIM, distance=Distance.COSINE
            )
        },
    )


def upsert_synth_points(
    client: QdrantClient,
    *,
    start: int,
    count: int,
    collection: str = SYNTH_COLLECTION,
    batch_size: int = 64,
) -> int:
    """Insert ``count`` synthetic points starting at ``start``. Returns inserted."""
    collection = require_synth_collection(collection)
    if count <= 0:
        return 0
    written = 0
    batch: list[PointStruct] = []
    for index in range(start, start + count):
        batch.append(
            PointStruct(
                id=_point_id(index),
                vector={TEXT_VECTOR_NAME: unit_vector(index)},
                payload={"doc_id": f"synth-{index}", "source_type": "pdf_chunk"},
            )
        )
        if len(batch) >= batch_size:
            written += upsert_points_batched(
                client,
                collection_name=collection,
                points=batch,
                wait=True,
                batch_size=batch_size,
            )
            batch = []
    if batch:
        written += upsert_points_batched(
            client,
            collection_name=collection,
            points=batch,
            wait=True,
            batch_size=batch_size,
        )
    return written


def _query_ids(
    client: QdrantClient,
    collection: str,
    vector: Sequence[float],
    *,
    limit: int,
    exact: bool,
    hnsw_ef: int,
) -> tuple[list[str], float]:
    """Return top-id list and elapsed milliseconds for one query."""
    params = SearchParams(exact=True) if exact else SearchParams(hnsw_ef=hnsw_ef)
    started = time.perf_counter()
    response = client.query_points(
        collection_name=collection,
        query=list(vector),
        using=TEXT_VECTOR_NAME,
        limit=limit,
        with_payload=False,
        search_params=params,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return [str(point.id) for point in response.points], elapsed_ms


def measure_search(
    client: QdrantClient,
    *,
    collection: str = SYNTH_COLLECTION,
    queries: int = DEFAULT_QUERIES,
    limit: int = DEFAULT_SEARCH_LIMIT,
    hnsw_ef: int | None = None,
) -> dict[str, float]:
    """Return HNSW latency (mean/p50/p95) and recall@10 versus exact search."""
    collection = require_synth_collection(collection)
    if queries <= 0:
        return {
            "qdrant_ms": 0.0,
            "qdrant_ms_p50": 0.0,
            "qdrant_ms_p95": 0.0,
            "recall_at_10": 0.0,
        }
    ef = resolve_qdrant_hnsw_ef() if hnsw_ef is None else hnsw_ef
    latencies: list[float] = []
    recalls: list[float] = []
    # Offset query seeds from stored-point indices so queries are independent.
    for index in range(queries):
        vector = unit_vector(10_000 + index)
        exact_ids, _ = _query_ids(
            client,
            collection,
            vector,
            limit=limit,
            exact=True,
            hnsw_ef=ef,
        )
        hnsw_ids, hnsw_ms = _query_ids(
            client,
            collection,
            vector,
            limit=limit,
            exact=False,
            hnsw_ef=ef,
        )
        latencies.append(hnsw_ms)
        recalls.append(recall_at_k(exact_ids, hnsw_ids, k=limit))
    return {
        "qdrant_ms": round(sum(latencies) / float(len(latencies)), 3),
        "qdrant_ms_p50": round(percentile(latencies, 50), 3),
        "qdrant_ms_p95": round(percentile(latencies, 95), 3),
        "recall_at_10": round(sum(recalls) / float(len(recalls)), 4),
    }


def measure_search_ms(
    client: QdrantClient,
    *,
    collection: str = SYNTH_COLLECTION,
    queries: int = DEFAULT_QUERIES,
    limit: int = DEFAULT_SEARCH_LIMIT,
    hnsw_ef: int | None = None,
) -> float:
    """Return mean HNSW ``query_points`` latency in milliseconds."""
    return float(
        measure_search(
            client,
            collection=collection,
            queries=queries,
            limit=limit,
            hnsw_ef=hnsw_ef,
        )["qdrant_ms"]
    )


def snapshot_rss() -> dict[str, int | None]:
    """Return anonymous RSS for this process and, when found, Qdrant."""
    qdrant_pid = qdrant_server_pid()
    return {
        "python_rss_anon_kb": anonymous_rss_kb(),
        "qdrant_pid": qdrant_pid,
        "qdrant_rss_anon_kb": (
            anonymous_rss_kb(qdrant_pid) if qdrant_pid is not None else None
        ),
    }


def run_scale_bench(
    client: QdrantClient,
    *,
    base_count: int = DEFAULT_BASE_COUNT,
    scales: Sequence[int] = SCALE_FACTORS,
    collection: str = SYNTH_COLLECTION,
    queries: int = DEFAULT_QUERIES,
    keep: bool = False,
    server: bool = True,
) -> dict[str, Any]:
    """Grow the synth collection to 1x / 2x / 5x ``base_count`` and measure.

    Reports anonymous RSS, HNSW mean/p50/p95 ``qdrant_ms``, and recall@10
    versus exact search at each scale. Deletes the synth collection afterwards
    unless ``keep`` is true. Refuses any name that does not start with
    ``rag_synth_`` before create, upsert, or delete.
    """
    collection = require_synth_collection(collection)
    target_base = max(1, int(base_count))
    ensure_synth_collection(client, collection=collection, server=server)
    existing = _count_points(client, collection)
    rows: list[dict[str, Any]] = []
    try:
        for factor in scales:
            want = target_base * int(factor)
            missing = want - existing
            if missing > 0:
                upsert_synth_points(
                    client, start=existing, count=missing, collection=collection
                )
                existing = want
            search = measure_search(client, collection=collection, queries=queries)
            rss = snapshot_rss()
            row: dict[str, Any] = {
                "scale": int(factor),
                "points": existing,
                "qdrant_ms": search["qdrant_ms"],
                "qdrant_ms_p50": search["qdrant_ms_p50"],
                "qdrant_ms_p95": search["qdrant_ms_p95"],
                "recall_at_10": search["recall_at_10"],
                "python_rss_anon_kb": rss["python_rss_anon_kb"],
                "qdrant_pid": rss["qdrant_pid"],
                "qdrant_rss_anon_kb": rss["qdrant_rss_anon_kb"],
            }
            rows.append(row)
            logger.info(
                "synth scale=%sx points=%s qdrant_ms=%.3f p50=%.3f p95=%.3f "
                "recall@10=%.4f python_rss_anon_kb=%s qdrant_rss_anon_kb=%s",
                factor,
                existing,
                search["qdrant_ms"],
                search["qdrant_ms_p50"],
                search["qdrant_ms_p95"],
                search["recall_at_10"],
                rss["python_rss_anon_kb"],
                rss["qdrant_rss_anon_kb"],
            )
    finally:
        if not keep and client.collection_exists(collection):
            client.delete_collection(collection)
    return {
        "collection": collection,
        "base_count": target_base,
        "scales": list(scales),
        "rows": rows,
    }


def open_synth_client(
    url: str | None = None,
    *,
    embedded_dir: Path | str | None = None,
) -> QdrantClient:
    """Open a server client, or an embedded store when ``embedded_dir`` is set."""
    if embedded_dir is not None:
        path = Path(embedded_dir)
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path))
    return make_qdrant_server_client(url or resolve_qdrant_url() or DEFAULT_QDRANT_URL)


def format_report(result: Mapping[str, Any]) -> str:
    """Return a TSV of scale / points / latency percentiles / recall / RSS."""
    lines = [
        "scale\tpoints\tqdrant_ms\tqdrant_ms_p50\tqdrant_ms_p95\t"
        "recall_at_10\tpython_rss_anon_kb\tqdrant_rss_anon_kb",
    ]
    for row in result.get("rows") or []:
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "\t".join(
                [
                    f"{row.get('scale')}x",
                    str(row.get("points")),
                    str(row.get("qdrant_ms")),
                    str(row.get("qdrant_ms_p50")),
                    str(row.get("qdrant_ms_p95")),
                    str(row.get("recall_at_10")),
                    str(row.get("python_rss_anon_kb")),
                    str(row.get("qdrant_rss_anon_kb")),
                ]
            )
        )
    return "\n".join(lines) + "\n"
