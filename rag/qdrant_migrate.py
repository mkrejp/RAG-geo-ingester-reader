"""Copy embedded Qdrant (or points.jsonl) onto a Qdrant server without re-embedding."""

from __future__ import annotations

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
from rag.publish.qdrant_sync import (
    DEFAULT_SYNC_COLLECTIONS,
    iter_points_jsonl,
    serialize_point_record,
)
from rag.qdrant_backend import (
    knowledge_collection_kwargs,
    locality_links_collection_kwargs,
    make_qdrant_server_client,
    normalize_named_vectors,
    upsert_points_batched,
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


def open_embedded_source(path: Path) -> QdrantClient:
    """Open a local embedded Qdrant directory (never a server URL)."""
    if not path.exists():
        raise FileNotFoundError(f"embedded Qdrant source missing: {path}")
    return QdrantClient(path=str(path))


def _as_vector_list(raw: Any) -> list[float] | None:
    """Coerce a Qdrant vector value to a float list."""
    if raw is None:
        return None
    if hasattr(raw, "tolist"):
        return [float(x) for x in raw.tolist()]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [float(x) for x in raw]
    return None


def iter_source_records(
    source: Path,
    *,
    collections: Sequence[str] = DEFAULT_SYNC_COLLECTIONS,
) -> Iterator[dict[str, Any]]:
    """Yield serialized point records from JSONL or an embedded directory."""
    if is_jsonl_source(source):
        yield from iter_points_jsonl(source)
        return
    client = open_embedded_source(source)
    try:
        for collection_name in collections:
            if not client.collection_exists(collection_name):
                continue
            offset: Any = None
            with_vectors = collection_name != LOCALITY_LINKS_COLLECTION
            while True:
                batch, offset = client.scroll(
                    collection_name=collection_name,
                    limit=DEFAULT_BATCH_SIZE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=with_vectors,
                )
                if not batch:
                    break
                for point in batch:
                    yield serialize_point_record(collection_name, point)
                if offset is None:
                    break
    finally:
        client.close()


def count_source_points(
    source: Path,
    *,
    collections: Sequence[str] = DEFAULT_SYNC_COLLECTIONS,
) -> dict[str, int]:
    """Return per-collection point counts from JSONL or embedded storage."""
    counts: Counter[str] = Counter()
    if is_jsonl_source(source):
        for record in iter_points_jsonl(source):
            counts[str(record.get("collection") or COLLECTION_NAME)] += 1
        return dict(counts)
    client = open_embedded_source(source)
    try:
        for collection_name in collections:
            if not client.collection_exists(collection_name):
                counts[collection_name] = 0
                continue
            counts[collection_name] = int(
                client.count(collection_name=collection_name, exact=True).count
            )
        return dict(counts)
    finally:
        client.close()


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
                iter_source_records(source),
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
        doc_source = _source_doc_histogram(source)
        doc_target = _count_by_doc_id(client, COLLECTION_NAME)
        image_count = _count_real_image_vectors(client)
        sample_report = _sample_id_report(
            source, client, sample_ids=sample_ids, rng=rng or random.Random(0)
        )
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
            "payload_indexes": {
                COLLECTION_NAME: _payload_index_names(client, COLLECTION_NAME),
                LOCALITY_LINKS_COLLECTION: _payload_index_names(
                    client, LOCALITY_LINKS_COLLECTION
                ),
            },
            "sample": sample_report,
        }
    finally:
        client.close()


def _source_doc_histogram(source: Path) -> Counter[str]:
    """Count ``doc_id`` values on the knowledge collection in ``source``."""
    counts: Counter[str] = Counter()
    for record in iter_source_records(source, collections=(COLLECTION_NAME,)):
        payload = (
            record.get("payload") if isinstance(record.get("payload"), Mapping) else {}
        )
        doc_id = str((payload or {}).get("doc_id") or "")
        if doc_id:
            counts[doc_id] += 1
    return counts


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
    source: Path,
    target: QdrantClient,
    *,
    sample_ids: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Compare payload + text_vector for a random sample of source ids."""
    records = [
        rec
        for rec in iter_source_records(source, collections=(COLLECTION_NAME,))
        if rec.get("id")
    ]
    if not records:
        return {"sampled": 0, "payload_matches": 0, "vector_matches": 0}
    chosen = records if len(records) <= sample_ids else rng.sample(records, sample_ids)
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
        src_vec_map = (
            rec.get("vector") if isinstance(rec.get("vector"), Mapping) else {}
        )
        src_vec = _as_vector_list((src_vec_map or {}).get(TEXT_VECTOR_NAME))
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
    queries_path: Path,
    limit: int = 10,
    hnsw_ef: int = 128,
    max_queries: int = DEFAULT_COMPARE_N,
) -> dict[str, Any]:
    """Shadow-compare top-10 embedded exact vs server HNSW for stored queries."""
    if is_jsonl_source(source):
        raise ValueError(
            "--compare-queries requires an embedded Qdrant directory source"
        )
    vectors = _load_query_vectors(queries_path, max_queries)
    embedded = open_embedded_source(source)
    server = make_qdrant_server_client(target_url)
    try:
        overlaps: list[float] = []
        top1 = 0
        embedded_ms: list[float] = []
        server_ms: list[float] = []
        for vector in vectors:
            left_ids, left_ms = _search_ids(
                embedded, vector, exact=True, hnsw_ef=hnsw_ef, limit=limit
            )
            right_ids, right_ms = _search_ids(
                server, vector, exact=False, hnsw_ef=hnsw_ef, limit=limit
            )
            embedded_ms.append(left_ms)
            server_ms.append(right_ms)
            if left_ids and right_ids and left_ids[0] == right_ids[0]:
                top1 += 1
            if left_ids:
                overlap = len(set(left_ids) & set(right_ids)) / float(len(left_ids))
            else:
                overlap = 0.0
            overlaps.append(overlap)
        n = len(vectors) or 1
        return {
            "queries": len(vectors),
            "overlap_at_10": sum(overlaps) / n if overlaps else 0.0,
            "top1_match_ratio": top1 / n,
            "embedded_ms_p50": _percentile(embedded_ms, 50),
            "embedded_ms_p95": _percentile(embedded_ms, 95),
            "server_ms_p50": _percentile(server_ms, 50),
            "server_ms_p95": _percentile(server_ms, 95),
        }
    finally:
        embedded.close()
        server.close()
