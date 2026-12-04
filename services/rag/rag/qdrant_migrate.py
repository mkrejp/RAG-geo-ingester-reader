"""Copy embedded Qdrant (or points.jsonl) onto a Qdrant server without re-embedding.

Embedded sources are streamed from local-mode SQLite (``points`` table). This
module never constructs ``QdrantClient(path=...)``.
"""

from __future__ import annotations

import heapq
import math
import random
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SearchParams

from rag.config import COLLECTION_NAME, LOCALITY_LINKS_COLLECTION
from rag.logging_setup import get_logger
from rag.publish.qdrant_sync import DEFAULT_SYNC_COLLECTIONS, iter_points_jsonl
from rag.qdrant_backend import (
    knowledge_collection_kwargs,
    locality_links_collection_kwargs,
    make_qdrant_server_client,
    normalize_named_vectors,
    upsert_points_batched,
)
from rag.qdrant_local_store import (
    count_embedded_collection_points,
    iter_embedded_collection_records,
)
from rag.vectorstore import (
    IMAGE_VECTOR_NAME,
    TEXT_VECTOR_NAME,
    _locality_point_vector,
    ensure_locality_links_collection,
    ensure_payload_indexes,
)

logger = get_logger("rag.qdrant_migrate")

DEFAULT_BATCH_SIZE = 256
DEFAULT_SAMPLE_IDS = 500
DEFAULT_COMPARE_N = 30
COSINE_MATCH_MIN = 0.999999


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity of two equal-length vectors."""
    if len(left) != len(right) or not left:
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a_val, b_val in zip(left, right, strict=True):
        a_f = float(a_val)
        b_f = float(b_val)
        dot += a_f * b_f
        left_norm += a_f * a_f
        right_norm += b_f * b_f
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def is_jsonl_source(path: Path) -> bool:
    """Return whether ``path`` looks like a points JSONL file."""
    return path.is_file() and path.suffix.lower() in {".jsonl", ".json"}


def _as_vector_list(raw: Any) -> list[float] | None:
    """Coerce a Qdrant vector value to a float list."""
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        return [float(x) for x in raw.tolist()]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [float(x) for x in raw]
    return None


def _record_named_vectors(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the named-vector map from a serialized point record."""
    raw = record.get("vector")
    return raw if isinstance(raw, Mapping) else {}


def _reservoir_keep(
    bucket: list[Any],
    item: Any,
    *,
    seen: int,
    limit: int,
    rng: random.Random,
) -> None:
    """Keep ``item`` in a reservoir of size ``limit`` (mutates ``bucket``)."""
    if limit <= 0:
        return
    if len(bucket) < limit:
        bucket.append(item)
        return
    swap = rng.randrange(seen)
    if swap < limit:
        bucket[swap] = item


def iter_source_records(
    source: Path,
    *,
    collections: Sequence[str] = DEFAULT_SYNC_COLLECTIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Iterator[dict[str, Any]]:
    """Yield serialized points from JSONL or local-mode SQLite (no ``path=``)."""
    if is_jsonl_source(source):
        yield from iter_points_jsonl(source)
        return
    if not source.exists():
        raise FileNotFoundError(f"embedded Qdrant source missing: {source}")
    for collection_name in collections:
        yield from iter_embedded_collection_records(
            source,
            collection_name,
            batch_size=batch_size,
        )


def count_source_points(
    source: Path,
    *,
    collections: Sequence[str] = DEFAULT_SYNC_COLLECTIONS,
) -> dict[str, int]:
    """Return per-collection counts; SQLite uses ``COUNT(*)`` (no BLOB load)."""
    if is_jsonl_source(source):
        counts: Counter[str] = Counter()
        for record in iter_points_jsonl(source):
            counts[str(record.get("collection") or COLLECTION_NAME)] += 1
        return dict(counts)
    if not source.exists():
        raise FileNotFoundError(f"embedded Qdrant source missing: {source}")
    return {
        collection_name: count_embedded_collection_points(source, collection_name)
        for collection_name in collections
    }


def _point_from_record(
    client: QdrantClient,
    record: Mapping[str, Any],
) -> tuple[str, PointStruct]:
    """Build a ``PointStruct`` for server upsert; drop dummy image vectors."""
    collection = str(record.get("collection") or COLLECTION_NAME)
    raw_vector = record.get("vector")
    if collection == LOCALITY_LINKS_COLLECTION:
        vector: Any = _locality_point_vector(client)
    elif collection == COLLECTION_NAME:
        vector = normalize_named_vectors(
            raw_vector if isinstance(raw_vector, Mapping) else None,
            drop_placeholder_image=True,
        )
    else:
        vector = raw_vector if raw_vector is not None else {}
    point_id = record.get("id")
    if point_id is None:
        raise ValueError("point record missing id")
    return collection, PointStruct(
        id=str(point_id),
        vector=vector,
        payload=dict(record.get("payload") or {}),
    )


def ensure_target_collections(
    client: QdrantClient,
    *,
    apply: bool,
) -> dict[str, Any]:
    """Create empty collections with on-disk config; never recreate non-empty."""
    plan: dict[str, Any] = {}
    for name, kwargs_fn in (
        (COLLECTION_NAME, lambda: knowledge_collection_kwargs(server=True)),
        (
            LOCALITY_LINKS_COLLECTION,
            lambda: locality_links_collection_kwargs(server=True),
        ),
    ):
        exists = client.collection_exists(name)
        count = 0
        if exists:
            count = int(client.count(collection_name=name, exact=True).count)
        action = "keep"
        if not exists:
            action = "create" if apply else "would_create"
            if apply:
                client.create_collection(collection_name=name, **kwargs_fn())
        elif count > 0:
            action = "keep_nonempty"
        plan[name] = {"exists": exists, "points": count, "action": action}
    if apply:
        ensure_payload_indexes(client, collection_name=COLLECTION_NAME)
        ensure_locality_links_collection(client)
    return plan


def upsert_records(
    client: QdrantClient,
    records: Iterable[Mapping[str, Any]],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Upsert records in ``batch_size`` chunks with ``wait=True``."""
    written = 0
    buckets: dict[str, list[PointStruct]] = {}
    for record in records:
        collection, point = _point_from_record(client, record)
        buckets.setdefault(collection, []).append(point)
        chunk = buckets[collection]
        if len(chunk) >= batch_size:
            if not client.collection_exists(collection):
                raise RuntimeError(f"missing Qdrant collection: {collection}")
            written += upsert_points_batched(
                client,
                collection_name=collection,
                points=chunk,
                wait=True,
                batch_size=batch_size,
            )
            buckets[collection] = []
    for collection, chunk in buckets.items():
        if not chunk:
            continue
        if not client.collection_exists(collection):
            raise RuntimeError(f"missing Qdrant collection: {collection}")
        written += upsert_points_batched(
            client,
            collection_name=collection,
            points=chunk,
            wait=True,
            batch_size=batch_size,
        )
    return written


def migrate(
    source: Path,
    target_url: str,
    *,
    apply: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Copy points from ``source`` to ``target_url``. Dry-run unless ``apply``."""
    source = source.resolve()
    source_counts = count_source_points(source)
    client = make_qdrant_server_client(target_url)
    try:
        collections = ensure_target_collections(client, apply=apply)
        written = 0
        if apply:
            written = upsert_records(
                client,
                iter_source_records(source, batch_size=batch_size),
                batch_size=batch_size,
            )
        return {
            "dry_run": not apply,
            "source": str(source),
            "target": target_url,
            "source_counts": source_counts,
            "collections": collections,
            "points_upserted": written,
        }
    finally:
        client.close()


def _payload_index_names(client: QdrantClient, collection_name: str) -> list[str]:
    """Return payload index field names on ``collection_name``."""
    if not client.collection_exists(collection_name):
        return []
    info = client.get_collection(collection_name)
    schema = getattr(info, "payload_schema", None)
    if not isinstance(schema, Mapping):
        return []
    return sorted(str(name) for name in schema)


def _count_by_doc_id(client: QdrantClient, collection_name: str) -> Counter[str]:
    """Histogram ``doc_id`` values by scrolling payload only."""
    counts: Counter[str] = Counter()
    if not client.collection_exists(collection_name):
        return counts
    offset: Any = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            limit=DEFAULT_BATCH_SIZE,
            offset=offset,
            with_payload=["doc_id"],
            with_vectors=False,
        )
        if not batch:
            break
        for point in batch:
            payload = point.payload if isinstance(point.payload, Mapping) else {}
            doc_id = str(payload.get("doc_id") or "")
            if doc_id:
                counts[doc_id] += 1
        if offset is None:
            break
    return counts


def _retrieve_vector_map(
    client: QdrantClient,
    *,
    collection_name: str,
    ids: Sequence[Any],
) -> dict[str, Any]:
    """Retrieve points keyed by string id."""
    if not ids:
        return {}
    points = client.retrieve(
        collection_name=collection_name,
        ids=list(ids),
        with_payload=True,
        with_vectors=True,
    )
    return {str(point.id): point for point in points}


def _named_vector(point: Any, name: str) -> list[float] | None:
    """Extract one named vector from a retrieved point."""
    raw = point.vector
    if isinstance(raw, Mapping):
        return _as_vector_list(raw.get(name))
    if name == TEXT_VECTOR_NAME:
        return _as_vector_list(raw)
    return None


def verify_migration(
    source: Path,
    target_url: str,
    *,
    sample_ids: int = DEFAULT_SAMPLE_IDS,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Compare source vs server: counts, doc_id histogram, sampled vectors."""
    source = source.resolve()
    source_counts = count_source_points(source)
    client = make_qdrant_server_client(target_url)
    try:
        target_counts: dict[str, int] = {}
        for name in DEFAULT_SYNC_COLLECTIONS:
            if client.collection_exists(name):
                target_counts[name] = int(
                    client.count(collection_name=name, exact=True).count
                )
            else:
                target_counts[name] = 0
        doc_source, source_images, sample_rows = _scan_source_knowledge(
            source,
            sample_ids=sample_ids,
            rng=rng or random.Random(0),
        )
        doc_target = _count_by_doc_id(client, COLLECTION_NAME)
        image_count = _count_real_image_vectors(client)
        return {
            "source_counts": source_counts,
            "target_counts": target_counts,
            "counts_match": source_counts.get(COLLECTION_NAME, 0)
            == target_counts.get(COLLECTION_NAME, 0)
            and source_counts.get(LOCALITY_LINKS_COLLECTION, 0)
            == target_counts.get(LOCALITY_LINKS_COLLECTION, 0),
            "doc_ids_source": len(doc_source),
            "doc_ids_target": len(doc_target),
            "doc_id_counts_match": doc_source == doc_target,
            "image_vector_points": image_count,
            "source_image_vector_points": source_images,
            "payload_indexes": {
                COLLECTION_NAME: _payload_index_names(client, COLLECTION_NAME),
                LOCALITY_LINKS_COLLECTION: _payload_index_names(
                    client, LOCALITY_LINKS_COLLECTION
                ),
            },
            "sample": _sample_id_report(sample_rows, client),
        }
    finally:
        client.close()


def _scan_source_knowledge(
    source: Path,
    *,
    sample_ids: int,
    rng: random.Random,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[Counter[str], int, list[dict[str, Any]]]:
    """Histogram ``doc_id``, count real image vectors, reservoir-sample ids."""
    counts: Counter[str] = Counter()
    images = 0
    sample: list[dict[str, Any]] = []
    seen = 0
    limit = max(0, int(sample_ids))
    for record in iter_source_records(
        source, collections=(COLLECTION_NAME,), batch_size=batch_size
    ):
        payload = (
            record.get("payload") if isinstance(record.get("payload"), Mapping) else {}
        )
        doc_id = str((payload or {}).get("doc_id") or "")
        if doc_id:
            counts[doc_id] += 1
        if _record_named_vectors(record).get(IMAGE_VECTOR_NAME):
            images += 1
        if not record.get("id"):
            continue
        seen += 1
        _reservoir_keep(sample, record, seen=seen, limit=limit, rng=rng)
    return counts, images, sample


def _count_real_image_vectors(client: QdrantClient) -> int:
    """Count knowledge points that store a non-placeholder ``image_vector``."""
    if not client.collection_exists(COLLECTION_NAME):
        return 0
    found = 0
    offset: Any = None
    while True:
        batch, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=DEFAULT_BATCH_SIZE,
            offset=offset,
            with_payload=False,
            with_vectors=[IMAGE_VECTOR_NAME],
        )
        if not batch:
            break
        for point in batch:
            vector = _named_vector(point, IMAGE_VECTOR_NAME)
            if vector:
                found += 1
        if offset is None:
            break
    return found


def _sample_id_report(
    chosen: Sequence[Mapping[str, Any]],
    target: QdrantClient,
) -> dict[str, Any]:
    """Compare payload + text_vector for a reservoir sample of source ids."""
    if not chosen:
        return {"sampled": 0, "payload_matches": 0, "vector_matches": 0}
    ids = [str(rec["id"]) for rec in chosen]
    retrieved = _retrieve_vector_map(target, collection_name=COLLECTION_NAME, ids=ids)
    payload_ok = 0
    vector_ok = 0
    missing = 0
    for rec in chosen:
        point = retrieved.get(str(rec["id"]))
        if point is None:
            missing += 1
            continue
        src_payload = dict(rec.get("payload") or {})
        dst_payload = dict(point.payload or {})
        if {k: src_payload.get(k) for k in src_payload} == {
            k: dst_payload.get(k) for k in src_payload
        }:
            payload_ok += 1
        src_vec = _as_vector_list(_record_named_vectors(rec).get(TEXT_VECTOR_NAME))
        dst_vec = _named_vector(point, TEXT_VECTOR_NAME)
        if (
            src_vec
            and dst_vec
            and cosine_similarity(src_vec, dst_vec) >= COSINE_MATCH_MIN
        ):
            vector_ok += 1
    return {
        "sampled": len(chosen),
        "missing": missing,
        "payload_matches": payload_ok,
        "vector_matches": vector_ok,
    }


def _load_query_vectors(path: Path, limit: int) -> list[list[float]]:
    """Load query vectors from ``.npy`` (no remote embedding)."""
    import numpy as np

    loaded = np.load(path)
    if loaded.ndim == 1:
        loaded = loaded.reshape(1, -1)
    return [[float(x) for x in row] for row in loaded[:limit]]


def sample_stored_text_vectors(
    source: Path,
    *,
    max_queries: int,
    collection_name: str = COLLECTION_NAME,
    seed: int = 0,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[list[list[float]], list[str]]:
    """Reservoir-sample stored ``text_vector`` values (no Novita/remote embed)."""
    rng = random.Random(seed)
    sampled: list[tuple[list[float], str]] = []
    seen = 0
    limit = max(0, int(max_queries))
    if limit == 0:
        return [], []
    for record in iter_source_records(
        source, collections=(collection_name,), batch_size=batch_size
    ):
        text = _as_vector_list(_record_named_vectors(record).get(TEXT_VECTOR_NAME))
        if not text:
            continue
        seen += 1
        _reservoir_keep(
            sampled,
            (text, str(record.get("id") or "")),
            seen=seen,
            limit=limit,
            rng=rng,
        )
    return [row[0] for row in sampled], [row[1] for row in sampled]


def exact_top_ids_from_source(
    source: Path,
    queries: Sequence[Sequence[float]],
    *,
    limit: int = 10,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[str]]:
    """Exact cosine top-k over streamed source points; memory O(batch + N*k)."""
    if not queries:
        return []
    k = max(1, int(limit))
    heaps: list[list[tuple[float, str]]] = [[] for _ in queries]
    for record in iter_source_records(
        source, collections=(collection_name,), batch_size=batch_size
    ):
        text = _as_vector_list(_record_named_vectors(record).get(TEXT_VECTOR_NAME))
        point_id = str(record.get("id") or "")
        if not text or not point_id:
            continue
        for index, query in enumerate(queries):
            score = cosine_similarity(query, text)
            heap = heaps[index]
            item = (score, point_id)
            if len(heap) < k:
                heapq.heappush(heap, item)
            elif score > heap[0][0]:
                heapq.heapreplace(heap, item)
    return [
        [point_id for _score, point_id in sorted(heap, reverse=True)] for heap in heaps
    ]


def _search_ids(
    client: QdrantClient,
    vector: Sequence[float],
    *,
    exact: bool,
    hnsw_ef: int,
    limit: int = 10,
) -> tuple[list[str], float]:
    """Return top-id list and elapsed milliseconds for one query."""
    params = SearchParams(exact=True) if exact else SearchParams(hnsw_ef=hnsw_ef)
    started = time.perf_counter()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=list(vector),
        using=TEXT_VECTOR_NAME,
        limit=limit,
        with_payload=False,
        search_params=params,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return [str(point.id) for point in response.points], elapsed_ms


def _percentile(values: Sequence[float], pct: float) -> float:
    """Return a linear-interpolation percentile of ``values``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def compare_queries(
    source: Path,
    target_url: str,
    *,
    queries_path: Path | None = None,
    limit: int = 10,
    hnsw_ef: int = 128,
    max_queries: int = DEFAULT_COMPARE_N,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Compare streamed source exact top-k vs server HNSW.

    Query vectors come from ``queries_path`` (``.npy``) or, when omitted, from
    N reservoir-sampled stored ``text_vector`` values. Never opens
    ``QdrantClient(path=...)`` and never calls a remote embedder.
    """
    source = source.resolve()
    source_ids: list[str] = []
    if queries_path is not None and Path(queries_path).is_file():
        vectors = _load_query_vectors(Path(queries_path), max_queries)
        query_source = "npy"
    else:
        vectors, source_ids = sample_stored_text_vectors(
            source,
            max_queries=max_queries,
            batch_size=batch_size,
        )
        query_source = "stored_points"
    if not vectors:
        raise ValueError(
            "no query vectors: pass --queries npy or use a source with "
            "stored text_vector values"
        )
    started_exact = time.perf_counter()
    exact_ids = exact_top_ids_from_source(
        source,
        vectors,
        limit=limit,
        batch_size=batch_size,
    )
    source_exact_ms = (time.perf_counter() - started_exact) * 1000.0
    server = make_qdrant_server_client(target_url)
    try:
        overlaps: list[float] = []
        top1 = 0
        self_hits: list[bool] = []
        server_ms: list[float] = []
        for index, vector in enumerate(vectors):
            left_ids = exact_ids[index] if index < len(exact_ids) else []
            right_ids, right_ms = _search_ids(
                server, vector, exact=False, hnsw_ef=hnsw_ef, limit=limit
            )
            server_ms.append(right_ms)
            if left_ids and right_ids and left_ids[0] == right_ids[0]:
                top1 += 1
            if left_ids:
                overlap = len(set(left_ids) & set(right_ids)) / float(len(left_ids))
            else:
                overlap = 0.0
            overlaps.append(overlap)
            if index < len(source_ids) and source_ids[index]:
                self_hits.append(source_ids[index] in set(right_ids))
        n = len(vectors) or 1
        result: dict[str, Any] = {
            "queries": len(vectors),
            "query_source": query_source,
            "overlap_at_10": sum(overlaps) / n if overlaps else 0.0,
            "top1_match_ratio": top1 / n,
            "source_exact_ms": source_exact_ms,
            "server_ms_p50": _percentile(server_ms, 50),
            "server_ms_p95": _percentile(server_ms, 95),
        }
        if self_hits:
            result["self_hit_at_10"] = sum(self_hits) / float(len(self_hits))
        return result
    finally:
        server.close()
