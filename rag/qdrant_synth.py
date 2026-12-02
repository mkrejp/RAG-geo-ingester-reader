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
MIN_CLUSTER_COUNT = 8
POINTS_PER_CLUSTER = 15
STORED_JITTER = 0.03
QUERY_NOISE = 0.015
DEFAULT_INDEX_WAIT_S = 600.0
DEFAULT_INDEX_POLL_S = 0.05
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


def _normalize(values: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of ``values`` (fallback to e1 if zero)."""
    nums = [float(value) for value in values]
    if not nums:
        return nums
    norm = math.sqrt(sum(value * value for value in nums))
    if norm <= 0.0:
        nums[0] = 1.0
        return nums
    return [value / norm for value in nums]


def unit_vector(index: int, dim: int = TEXT_EMBEDDING_DIM) -> list[float]:
    """Return a deterministic isotropic unit vector for ``index``."""
    rng = random.Random(int(index) * 1_000_003 + 17)
    return _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


def cluster_count(n: int) -> int:
    """Return how many Gaussian centers to use for ``n`` 1x-base points.

    ``max(8, base_N // 15)`` is computed from the 1x size and held fixed
    across 1x/2x/5x. Deriving from the 5x size left only ~3 points per
    cluster at 1x and collapsed HNSW recall.
    """
    points = max(0, int(n))
    return max(MIN_CLUSTER_COUNT, points // POINTS_PER_CLUSTER)


def resolve_synth_clusters(clusters: int | None, base_count: int | None = None) -> int:
    """Return an explicit cluster count, or ``cluster_count`` of the 1x base.

    Never uses the live collection size. ``base_count`` defaults to
    ``DEFAULT_BASE_COUNT``.
    """
    if clusters is not None:
        return max(1, int(clusters))
    n = DEFAULT_BASE_COUNT if base_count is None else max(1, int(base_count))
    return cluster_count(n)


def cluster_center(cluster: int, dim: int = TEXT_EMBEDDING_DIM) -> list[float]:
    """Return a deterministic unit centroid for Gaussian cluster ``cluster``."""
    return unit_vector(10_000_000 + int(cluster), dim=dim)


def clustered_vector(
    index: int,
    *,
    clusters: int,
    dim: int = TEXT_EMBEDDING_DIM,
    jitter: float = STORED_JITTER,
) -> list[float]:
    """Return a unit vector in one of ``clusters`` Gaussian blobs.

    Point ``index`` belongs to ``index % clusters``. Intra-cluster jitter is
    ``STORED_JITTER``; query noise must stay smaller so the source point wins.
    """
    n_clusters = max(1, int(clusters))
    center = cluster_center(int(index) % n_clusters, dim=dim)
    rng = random.Random(int(index) * 1_000_033 + 91)
    return _normalize([value + rng.gauss(0.0, jitter) for value in center])


def noisy_query_vector(
    index: int,
    *,
    clusters: int,
    dim: int = TEXT_EMBEDDING_DIM,
    noise: float = QUERY_NOISE,
) -> list[float]:
    """Return a noisy copy of stored point ``index`` (same cluster, extra noise).

    ``noise`` defaults to ``QUERY_NOISE``, which is smaller than
    ``STORED_JITTER`` so the query stays closer to its source than to other
    members of the same cluster.
    """
    base = clustered_vector(index, clusters=clusters, dim=dim, jitter=STORED_JITTER)
    rng = random.Random(int(index) * 1_000_049 + 5)
    return _normalize([value + rng.gauss(0.0, noise) for value in base])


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


def _enum_text(value: Any) -> str:
    """Return a lowercased enum or string value."""
    if value is None:
        return ""
    raw = getattr(value, "value", None)
    if isinstance(raw, str):
        return raw.lower()
    if isinstance(value, str):
        return value.lower()
    return str(value).lower()


def _index_snapshot(info: Any) -> dict[str, Any]:
    """Return status / indexed counts and whether the collection is ready."""
    status_s = _enum_text(getattr(info, "status", None))
    points = int(getattr(info, "points_count", 0) or 0)
    indexed_raw = getattr(info, "indexed_vectors_count", None)
    indexed = None if indexed_raw is None else int(indexed_raw)
    optimizer = getattr(info, "optimizer_status", None)
    error = getattr(optimizer, "error", None) if optimizer is not None else None
    has_error = isinstance(error, str) and bool(error.strip())
    ready = status_s == "green" and not has_error
    return {
        "status": status_s or None,
        "indexed_vectors_count": indexed,
        "points_count": points,
        "ready": ready,
        "timed_out": False,
    }


def wait_for_collection_indexed(
    client: QdrantClient,
    collection: str,
    *,
    timeout_s: float = DEFAULT_INDEX_WAIT_S,
    poll_s: float = DEFAULT_INDEX_POLL_S,
) -> dict[str, Any]:
    """Block until collection status is green or ``timeout_s`` elapses.

    Qdrant reports ``yellow`` while the optimizer is still building HNSW.
    Measuring recall before that understates HNSW quality. Small collections
    below the indexing threshold stay unindexed; green still means complete.
    """
    collection = require_synth_collection(collection)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    last: dict[str, Any] = {
        "status": None,
        "indexed_vectors_count": None,
        "points_count": 0,
        "ready": False,
        "timed_out": False,
    }
    while True:
        if not client.collection_exists(collection):
            last["status"] = "missing"
            last["timed_out"] = True
            return last
        last = _index_snapshot(client.get_collection(collection))
        if last["ready"]:
            return last
        if time.monotonic() >= deadline:
            last["timed_out"] = True
            logger.warning(
                "synth index wait timed out collection=%s status=%s "
                "indexed_vectors_count=%s points_count=%s",
                collection,
                last["status"],
                last["indexed_vectors_count"],
                last["points_count"],
            )
            return last
        time.sleep(max(0.0, float(poll_s)))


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
    clusters: int,
) -> int:
    """Insert ``count`` synthetic points starting at ``start``. Returns inserted."""
    collection = require_synth_collection(collection)
    if count <= 0:
        return 0
    n_clusters = max(1, int(clusters))
    written = 0
    batch: list[PointStruct] = []
    for index in range(start, start + count):
        batch.append(
            PointStruct(
                id=_point_id(index),
                vector={TEXT_VECTOR_NAME: clustered_vector(index, clusters=n_clusters)},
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


def _search_result(
    *,
    valid: bool,
    index_info: Mapping[str, Any],
    clusters: int,
    qdrant_ms: float | None = None,
    qdrant_ms_p50: float | None = None,
    qdrant_ms_p95: float | None = None,
    recall_at_10: float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Return a measure_search payload; invalid rows keep metrics as ``None``."""
    timed_out = bool(index_info.get("timed_out"))
    return {
        "valid": valid,
        "reason": reason,
        "qdrant_ms": qdrant_ms,
        "qdrant_ms_p50": qdrant_ms_p50,
        "qdrant_ms_p95": qdrant_ms_p95,
        "recall_at_10": recall_at_10,
        "clusters": int(clusters),
        "collection_status": index_info.get("status"),
        "indexed_vectors_count": index_info.get("indexed_vectors_count"),
        "index_wait_timed_out": timed_out,
    }


def measure_search(
    client: QdrantClient,
    *,
    collection: str = SYNTH_COLLECTION,
    queries: int = DEFAULT_QUERIES,
    limit: int = DEFAULT_SEARCH_LIMIT,
    hnsw_ef: int | None = None,
    wait: bool = True,
    timeout_s: float = DEFAULT_INDEX_WAIT_S,
    clusters: int | None = None,
    base_count: int | None = None,
) -> dict[str, Any]:
    """Return HNSW latency (mean/p50/p95) and recall@10 versus exact search.

    Queries are noisy copies of stored clustered points. Waits for collection
    status green before searching. A timeout does not report a recall number;
    the row is marked ``valid=False``. Cluster count is the 1x base
    (``max(8, base_N // 15)``), never the current point count.
    """
    collection = require_synth_collection(collection)
    n_clusters = resolve_synth_clusters(clusters, base_count)
    index_info = (
        wait_for_collection_indexed(client, collection, timeout_s=timeout_s)
        if wait
        else {
            "status": None,
            "indexed_vectors_count": None,
            "timed_out": False,
        }
    )
    if bool(index_info.get("timed_out")):
        return _search_result(
            valid=False,
            index_info=index_info,
            clusters=n_clusters,
            reason="index_wait_timeout",
        )
    point_count = _count_points(client, collection)
    if queries <= 0:
        return _search_result(
            valid=False,
            index_info=index_info,
            clusters=n_clusters,
            reason="no_queries",
        )
    if point_count <= 0:
        return _search_result(
            valid=False,
            index_info=index_info,
            clusters=n_clusters,
            reason="empty_collection",
        )
    ef = resolve_qdrant_hnsw_ef() if hnsw_ef is None else hnsw_ef
    latencies: list[float] = []
    recalls: list[float] = []
    for query_i in range(queries):
        source = query_i % point_count
        vector = noisy_query_vector(source, clusters=n_clusters)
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
    return _search_result(
        valid=True,
        index_info=index_info,
        clusters=n_clusters,
        qdrant_ms=round(sum(latencies) / float(len(latencies)), 3),
        qdrant_ms_p50=round(percentile(latencies, 50), 3),
        qdrant_ms_p95=round(percentile(latencies, 95), 3),
        recall_at_10=round(sum(recalls) / float(len(recalls)), 4),
    )


def measure_search_ms(
    client: QdrantClient,
    *,
    collection: str = SYNTH_COLLECTION,
    queries: int = DEFAULT_QUERIES,
    limit: int = DEFAULT_SEARCH_LIMIT,
    hnsw_ef: int | None = None,
) -> float:
    """Return mean HNSW ``query_points`` latency in milliseconds."""
    value = measure_search(
        client,
        collection=collection,
        queries=queries,
        limit=limit,
        hnsw_ef=hnsw_ef,
    )["qdrant_ms"]
    return float(value or 0.0)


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
    timeout_s: float = DEFAULT_INDEX_WAIT_S,
) -> dict[str, Any]:
    """Grow the synth collection to 1x / 2x / 5x ``base_count`` and measure.

    Reports anonymous RSS, HNSW mean/p50/p95 ``qdrant_ms``, and recall@10
    versus exact search at each scale after collection status is green.
    Cluster count is ``max(8, base_N // 15)`` from the 1x size, held fixed
    across 1x/2x/5x. Query noise is smaller than intra-cluster jitter
    (``STORED_JITTER=0.03``). An index wait timeout marks the row
    ``valid=False`` and leaves recall unset. Deletes the synth collection
    afterwards unless ``keep`` is true.
    """
    collection = require_synth_collection(collection)
    target_base = max(1, int(base_count))
    scale_values = [int(factor) for factor in scales]
    clusters = cluster_count(target_base)
    ensure_synth_collection(client, collection=collection, server=server)
    existing = _count_points(client, collection)
    rows: list[dict[str, Any]] = []
    try:
        for factor in scale_values:
            want = target_base * int(factor)
            missing = want - existing
            if missing > 0:
                upsert_synth_points(
                    client,
                    start=existing,
                    count=missing,
                    collection=collection,
                    clusters=clusters,
                )
                existing = want
            search = measure_search(
                client,
                collection=collection,
                queries=queries,
                timeout_s=timeout_s,
                clusters=clusters,
                base_count=target_base,
            )
            rss = snapshot_rss()
            row: dict[str, Any] = {
                "scale": int(factor),
                "points": existing,
                "valid": search["valid"],
                "reason": search["reason"],
                "qdrant_ms": search["qdrant_ms"],
                "qdrant_ms_p50": search["qdrant_ms_p50"],
                "qdrant_ms_p95": search["qdrant_ms_p95"],
                "recall_at_10": search["recall_at_10"],
                "clusters": search["clusters"],
                "collection_status": search["collection_status"],
                "indexed_vectors_count": search["indexed_vectors_count"],
                "index_wait_timed_out": search["index_wait_timed_out"],
                "python_rss_anon_kb": rss["python_rss_anon_kb"],
                "qdrant_pid": rss["qdrant_pid"],
                "qdrant_rss_anon_kb": rss["qdrant_rss_anon_kb"],
            }
            rows.append(row)
            if search["valid"]:
                logger.info(
                    "synth scale=%sx points=%s clusters=%s qdrant_ms=%.3f "
                    "p50=%.3f p95=%.3f recall@10=%.4f status=%s "
                    "indexed_vectors_count=%s python_rss_anon_kb=%s "
                    "qdrant_rss_anon_kb=%s",
                    factor,
                    existing,
                    search["clusters"],
                    search["qdrant_ms"],
                    search["qdrant_ms_p50"],
                    search["qdrant_ms_p95"],
                    search["recall_at_10"],
                    search["collection_status"],
                    search["indexed_vectors_count"],
                    rss["python_rss_anon_kb"],
                    rss["qdrant_rss_anon_kb"],
                )
            else:
                logger.warning(
                    "synth scale=%sx points=%s INVALID reason=%s status=%s "
                    "indexed_vectors_count=%s",
                    factor,
                    existing,
                    search["reason"],
                    search["collection_status"],
                    search["indexed_vectors_count"],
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
        "scale\tpoints\tvalid\tclusters\tqdrant_ms\tqdrant_ms_p50\t"
        "qdrant_ms_p95\trecall_at_10\tcollection_status\t"
        "indexed_vectors_count\tpython_rss_anon_kb\tqdrant_rss_anon_kb",
    ]
    for row in result.get("rows") or []:
        if not isinstance(row, Mapping):
            continue
        lines.append(
            "\t".join(
                [
                    f"{row.get('scale')}x",
                    str(row.get("points")),
                    str(row.get("valid")),
                    str(row.get("clusters")),
                    str(row.get("qdrant_ms")),
                    str(row.get("qdrant_ms_p50")),
                    str(row.get("qdrant_ms_p95")),
                    str(row.get("recall_at_10")),
                    str(row.get("collection_status")),
                    str(row.get("indexed_vectors_count")),
                    str(row.get("python_rss_anon_kb")),
                    str(row.get("qdrant_rss_anon_kb")),
                ]
            )
        )
    return "\n".join(lines) + "\n"


def invalid_row_exit_code(result: Mapping[str, Any]) -> int:
    """Return 1 if any bench row is invalid, otherwise 0."""
    for row in result.get("rows") or []:
        if isinstance(row, Mapping) and not row.get("valid", True):
            return 1
    return 0
