"""Synthetic 1x / 2x / 5x Qdrant load for mmap RSS vs search latency (K7a)."""

from __future__ import annotations

import math
import os
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, SearchParams, VectorParams

from rag.embeddings import TEXT_EMBEDDING_DIM
from rag.logging_setup import get_logger
from rag.qdrant_backend import (
    DEFAULT_QDRANT_URL,
    knowledge_collection_kwargs,
    make_qdrant_server_client,
    resolve_qdrant_hnsw_ef,
    resolve_qdrant_url,
)
from rag.vectorstore import TEXT_VECTOR_NAME

logger = get_logger("rag.qdrant_synth")

SCALE_FACTORS: tuple[int, ...] = (1, 2, 5)
DEFAULT_BASE_COUNT = 256
DEFAULT_SEARCH_LIMIT = 10
DEFAULT_QUERIES = 8
SYNTH_COLLECTION = "rag_synth_k7a"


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
    """Return a deterministic unit vector derived from ``index``."""
    values = [math.sin((index + 1) * (offset + 1) * 0.017) for offset in range(dim)]
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0.0:
        values[0] = 1.0
        return values
    return [value / norm for value in values]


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
            client.upsert(collection_name=collection, points=batch, wait=True)
            written += len(batch)
            batch = []
    if batch:
        client.upsert(collection_name=collection, points=batch, wait=True)
        written += len(batch)
    return written


def measure_search_ms(
    client: QdrantClient,
    *,
    collection: str = SYNTH_COLLECTION,
    queries: int = DEFAULT_QUERIES,
    limit: int = DEFAULT_SEARCH_LIMIT,
    hnsw_ef: int | None = None,
) -> float:
    """Return mean ``query_points`` latency in milliseconds over ``queries``."""
    if queries <= 0:
        return 0.0
    ef = resolve_qdrant_hnsw_ef() if hnsw_ef is None else hnsw_ef
    params = SearchParams(hnsw_ef=ef)
    total_ms = 0.0
    for index in range(queries):
        started = time.perf_counter()
        client.query_points(
            collection_name=collection,
            query=unit_vector(index),
            using=TEXT_VECTOR_NAME,
            limit=limit,
            with_payload=False,
            search_params=params,
        )
        total_ms += (time.perf_counter() - started) * 1000.0
    return total_ms / float(queries)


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

    Reports anonymous RSS and mean ``qdrant_ms`` at each scale. Deletes the
    synth collection afterwards unless ``keep`` is true. Never touches
    ``client_domain_knowledge``.
    """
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
            qdrant_ms = measure_search_ms(
                client, collection=collection, queries=queries
            )
            rss = snapshot_rss()
            row: dict[str, Any] = {
                "scale": int(factor),
                "points": existing,
                "qdrant_ms": round(qdrant_ms, 3),
                "python_rss_anon_kb": rss["python_rss_anon_kb"],
                "qdrant_pid": rss["qdrant_pid"],
                "qdrant_rss_anon_kb": rss["qdrant_rss_anon_kb"],
            }
            rows.append(row)
            logger.info(
                "synth scale=%sx points=%s qdrant_ms=%.3f python_rss_anon_kb=%s "
                "qdrant_rss_anon_kb=%s",
                factor,
                existing,
                qdrant_ms,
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
    """Return a one-block text table of scale / points / RSS / qdrant_ms."""
    lines = [
        "scale\tpoints\tqdrant_ms\tpython_rss_anon_kb\tqdrant_rss_anon_kb",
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
                    str(row.get("python_rss_anon_kb")),
                    str(row.get("qdrant_rss_anon_kb")),
                ]
            )
        )
    return "\n".join(lines) + "\n"
