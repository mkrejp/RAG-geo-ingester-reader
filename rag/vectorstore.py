"""Local Qdrant vector store helpers."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.models import ScoredPoint
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    SearchParams,
)

from rag.config import COLLECTION_NAME, LOCALITY_LINKS_COLLECTION
from rag.embeddings import (
    BGE_M3_MODEL_FAMILY,
    TEXT_EMBEDDING_DIM,
    provider_text_dim,
    provider_text_model,
    resolve_embedding_provider_ingest,
)
from rag.image_embed import (
    CLIP_TEXT_MODEL,
    CLIP_VISION_MODEL,
    IMAGE_EMBEDDING_DIM,
    image_embedding_enabled,
)
from rag.logging_setup import get_logger
from rag.payloads import (
    LOCALITY_LEVELS,
    LOCALITY_VERIFICATION_STATUSES,
    LocalityLinkNotFoundError,
    LocalityLinkPayloadError,
    apply_locality_link_verification,
    build_locality_link_payload,
    chunk_text_sha256,
    knowledge_point_id_for_link,
)
from rag.qdrant_backend import (
    QdrantSchemaMismatchError,
    backend_marker_path_for_mode,
    knowledge_collection_kwargs,
    locality_links_collection_kwargs,
    make_qdrant_client,
    payload_index_schema,
    qdrant_mode_is_server,
    resolve_qdrant_hnsw_ef,
    resolve_qdrant_server_dir,
    resolve_qdrant_warmup_n,
    resolve_warmup_vectors_path,
    startup_backfill_enabled,
    upsert_points_batched,
)
from rag.qdrant_scan import iter_scrolled_points

BACKEND_MARKER_NAME = "embedding_backend.json"
MARKER_SCHEMA_VERSION = 2
TEXT_VECTOR_NAME = "text_vector"
IMAGE_VECTOR_NAME = "image_vector"
MAX_LOCALITY_LIST_LIMIT = 200
DEFAULT_LOCALITY_LIST_LIMIT = 50
_LOCALITY_LINK_INDEXES: tuple[tuple[str, PayloadSchemaType], ...] = (
    ("doc_id", PayloadSchemaType.KEYWORD),
    ("obec_id", PayloadSchemaType.KEYWORD),
    ("verification_status", PayloadSchemaType.KEYWORD),
    ("ambiguous", PayloadSchemaType.BOOL),
    ("locality_level", PayloadSchemaType.KEYWORD),
    ("cast_obce_kod", PayloadSchemaType.KEYWORD),
    ("cast_obce", PayloadSchemaType.KEYWORD),
)
KNOWLEDGE_PAYLOAD_INDEXES: tuple[tuple[str, PayloadSchemaType], ...] = (
    ("source_type", PayloadSchemaType.KEYWORD),
    ("doc_id", PayloadSchemaType.KEYWORD),
    ("chunk_sha256", PayloadSchemaType.KEYWORD),
    ("localities", PayloadSchemaType.KEYWORD),
    ("cast_obce", PayloadSchemaType.KEYWORD),
    ("verification_status", PayloadSchemaType.KEYWORD),
    ("source_key", PayloadSchemaType.KEYWORD),
    ("reliability", PayloadSchemaType.INTEGER),
    ("figure_number", PayloadSchemaType.KEYWORD),
    ("page_number", PayloadSchemaType.INTEGER),
    ("verified", PayloadSchemaType.BOOL),
    ("image_id", PayloadSchemaType.KEYWORD),
    ("geo_refined.precision", PayloadSchemaType.KEYWORD),
    ("geo_refined.status", PayloadSchemaType.KEYWORD),
    ("geo_refined.confidence_level", PayloadSchemaType.KEYWORD),
    ("geo_refined.needs_refinement", PayloadSchemaType.BOOL),
    ("geo_refined.verified", PayloadSchemaType.BOOL),
    ("doc_status", PayloadSchemaType.KEYWORD),
)
DEFAULT_TOP_OBCE = 20

logger = get_logger("rag.vectorstore")


def backend_marker_path(qdrant_dir: Path | str) -> Path:
    """Return the sidecar file that records the provider used for this index."""
    return backend_marker_path_for_mode(qdrant_dir)


def expected_marker_payload() -> dict[str, Any]:
    """Build the marker body that matches the active configuration."""
    ingest = resolve_embedding_provider_ingest()
    return {
        "schema_version": MARKER_SCHEMA_VERSION,
        "text_model_family": BGE_M3_MODEL_FAMILY,
        "ingest_provider": ingest,
        "ingest_model": provider_text_model(ingest),
        "text_dim": TEXT_EMBEDDING_DIM,
        "text_vector": TEXT_VECTOR_NAME,
        "image_vector": IMAGE_VECTOR_NAME,
        "image_dim": IMAGE_EMBEDDING_DIM,
        "image_vision_model": CLIP_VISION_MODEL,
        "image_text_model": CLIP_TEXT_MODEL,
        "image_embedding_enabled": image_embedding_enabled(),
        # Duplicate provider/model/dim keys for marker readers that use those names.
        "provider": ingest,
        "model": provider_text_model(ingest),
        "dim": TEXT_EMBEDDING_DIM,
    }


def _read_backend_marker(path: Path) -> dict[str, Any] | None:
    """Load the embedding backend marker, or ``None`` if missing/invalid."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _write_backend_marker(path: Path, payload: dict[str, Any]) -> None:
    """Persist the active embedding backend next to the Qdrant directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _collection_vector_layout(
    client: QdrantClient, collection_name: str
) -> tuple[bool, dict[str, int] | None]:
    """Return whether the collection uses a single unnamed vector, plus named-vector sizes."""
    if not client.collection_exists(collection_name):
        return False, None
    collection = client.get_collection(collection_name)
    vectors = collection.config.params.vectors
    if isinstance(vectors, dict):
        sizes = {
            str(name): int(params.size)
            for name, params in vectors.items()
            if getattr(params, "size", None) is not None
        }
        return False, sizes
    size = getattr(vectors, "size", None)
    if size is not None:
        return True, {"default": int(size)}
    return True, None


def _expected_named_sizes() -> dict[str, int]:
    """Return required named vector dimensions."""
    return {
        TEXT_VECTOR_NAME: TEXT_EMBEDDING_DIM,
        IMAGE_VECTOR_NAME: IMAGE_EMBEDDING_DIM,
    }


def _backend_mismatch(marker: dict[str, Any] | None) -> bool:
    """Return whether the on-disk marker differs from the active schema."""
    expected = expected_marker_payload()
    if marker is None:
        # Layout checks handle unnamed single-vector stores; a missing marker
        # does not force a recreate when named vectors already match.
        return False
    try:
        schema_version = int(marker.get("schema_version", 0))
    except (TypeError, ValueError):
        schema_version = 0
    if schema_version < MARKER_SCHEMA_VERSION:
        return True
    ingest = str(marker.get("ingest_provider") or marker.get("provider") or "")
    if ingest and ingest != expected["ingest_provider"]:
        # Ingest provider switches (novita↔fastembed) do not require recreate.
        pass
    text_dim = marker.get("text_dim", marker.get("dim"))
    try:
        stored_text_dim = int(text_dim) if text_dim is not None else None
    except (TypeError, ValueError):
        stored_text_dim = None
    if stored_text_dim != expected["text_dim"]:
        return True
    if str(marker.get("text_model_family") or "") != BGE_M3_MODEL_FAMILY:
        return True
    if int(marker.get("image_dim") or 0) != IMAGE_EMBEDDING_DIM:
        return True
    if str(marker.get("image_vision_model") or "") != CLIP_VISION_MODEL:
        return True
    if bool(marker.get("image_embedding_enabled")) != image_embedding_enabled():
        # Toggling IMAGE_EMBEDDING_ENABLED does not require recreate; only schema.
        pass
    return False


def _layout_mismatch(named_sizes: dict[str, int] | None) -> bool:
    """Return whether named vector sizes differ from the expected schema."""
    if named_sizes is None:
        return True
    expected = _expected_named_sizes()
    for name, size in expected.items():
        if named_sizes.get(name) != size:
            return True
    return set(named_sizes.keys()) != set(expected.keys())


def _existing_payload_index_names(
    client: QdrantClient, collection_name: str
) -> set[str]:
    """Return payload field names already indexed on ``collection_name``."""
    try:
        info = client.get_collection(collection_name)
    except Exception:  # noqa: BLE001 - treat lookup failure as no indexes
        return set()
    schema = getattr(info, "payload_schema", None)
    if not isinstance(schema, Mapping):
        return set()
    return {str(name) for name in schema}


def ensure_payload_indexes(
    client: QdrantClient,
    *,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Create filter indexes used by search and RAGloader tooling.

    Idempotent: existing indexes are skipped. Does not re-embed, delete
    points, or rewrite payloads.
    """
    if not client.collection_exists(collection_name):
        return
    existing = _existing_payload_index_names(client, collection_name)
    for field_name, schema in KNOWLEDGE_PAYLOAD_INDEXES:
        if field_name in existing:
            logger.debug(
                "Payload index %s on %s already exists; skip",
                field_name,
                collection_name,
            )
            continue
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=payload_index_schema(schema),
            )
        except Exception as exc:  # noqa: BLE001 - index may already exist
            logger.debug(
                "Payload index %s on %s skipped: %s",
                field_name,
                collection_name,
                exc,
            )


def ensure_locality_links_collection(client: QdrantClient) -> None:
    """Create the payload-only ``locality_links`` collection if it is missing.

    Never deletes or recreates an existing collection. Indexes are best-effort
    (no-ops on embedded Qdrant). No embedding vectors are stored or queried.
    """
    if not client.collection_exists(LOCALITY_LINKS_COLLECTION):
        client.create_collection(
            collection_name=LOCALITY_LINKS_COLLECTION,
            **locality_links_collection_kwargs(),
        )
        logger.info(
            "Created payload-only collection %s (no vectors)",
            LOCALITY_LINKS_COLLECTION,
        )
    _ensure_locality_link_indexes(client)


def _ensure_locality_link_indexes(client: QdrantClient) -> None:
    """Create filter indexes on ``locality_links`` when the backend supports them."""
    if not client.collection_exists(LOCALITY_LINKS_COLLECTION):
        return
    for field_name, field_schema in _LOCALITY_LINK_INDEXES:
        try:
            client.create_payload_index(
                collection_name=LOCALITY_LINKS_COLLECTION,
                field_name=field_name,
                field_schema=payload_index_schema(field_schema),
            )
        except Exception as exc:  # noqa: BLE001 - index may already exist
            logger.debug(
                "Payload index %s on %s skipped: %s",
                field_name,
                LOCALITY_LINKS_COLLECTION,
                exc,
            )


def _as_keyword_list(value: object) -> list[str]:
    """Normalize a payload value into a de-duplicated list of strings."""
    items: list[str] = []
    if isinstance(value, list):
        raw_items: Sequence[object] = value
    elif value in (None, ""):
        raw_items = []
    else:
        raw_items = [value]
    for item in raw_items:
        text = str(item).strip()
        if text and text not in items:
            items.append(text)
    return items


def _merge_keyword_list(existing: object, value: str) -> list[str]:
    """Append ``value`` to ``existing`` without duplicates."""
    merged = _as_keyword_list(existing)
    text = value.strip()
    if text and text not in merged:
        merged.append(text)
    return merged


def backfill_chunk_payload_fields(
    client: QdrantClient,
    *,
    collection_name: str = COLLECTION_NAME,
    dry_run: bool = False,
) -> dict[str, int]:
    """Fill missing ``chunk_sha256`` / ``localities`` / ``cast_obce`` via set_payload.

    Does not upsert vectors, re-embed, or delete points. Existing non-empty
    locality lists and hashes are left unchanged. ``dry_run=True`` counts
    patches without writing (admin script default).
    """
    if not client.collection_exists(collection_name):
        return {"scanned": 0, "updated": 0, "dry_run": int(dry_run)}
    scanned = 0
    updated = 0
    for point in iter_scrolled_points(
        client,
        collection_name,
        with_payload=True,
        with_vectors=False,
    ):
        scanned += 1
        payload = point.payload or {}
        patch: dict[str, Any] = {}
        if "localities" not in payload or payload.get("localities") is None:
            patch["localities"] = []
        if "cast_obce" not in payload or payload.get("cast_obce") is None:
            patch["cast_obce"] = []
        if not payload.get("chunk_sha256"):
            text = payload.get("text") or payload.get("content_summary") or ""
            if text:
                patch["chunk_sha256"] = chunk_text_sha256(str(text))
        if not patch:
            continue
        if not dry_run:
            client.set_payload(
                collection_name=collection_name,
                payload=patch,
                points=[point.id],
                wait=True,
            )
        updated += 1
    if updated:
        logger.info(
            "Backfilled chunk payload fields on %s: scanned=%s updated=%s dry_run=%s",
            collection_name,
            scanned,
            updated,
            dry_run,
        )
    return {"scanned": scanned, "updated": updated, "dry_run": int(dry_run)}


def _as_chunk_index(value: object) -> int | None:
    """Return ``chunk_index`` as int, or ``None`` when missing/invalid."""
    if isinstance(value, bool) or value is None or value == "":
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def retrieve_knowledge_point_for_link(
    client: QdrantClient,
    payload: Mapping[str, Any],
    *,
    collection_name: str = COLLECTION_NAME,
) -> Any | None:
    """Resolve a locality link to a knowledge chunk point.

    Tries ``point_id`` / ingest-time ``stable_point_id`` first, then
    ``doc_id`` + ``chunk_index`` payload match so generation-scoped
    replacement ids still resolve.
    """
    if not client.collection_exists(collection_name):
        return None
    point_id = knowledge_point_id_for_link(payload)
    if point_id:
        found = client.retrieve(
            collection_name=collection_name,
            ids=[point_id],
            with_payload=True,
            with_vectors=False,
        )
        if found:
            return found[0]
    doc_id = str(payload.get("doc_id") or "").strip()
    wanted = _as_chunk_index(payload.get("chunk_index"))
    if not doc_id or wanted is None:
        return None
    for point in iter_scrolled_points(
        client,
        collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="doc_id",
                    match=MatchValue(value=doc_id),
                )
            ]
        ),
        with_payload=True,
        with_vectors=False,
    ):
        item = point.payload or {}
        if str(item.get("source_type") or "") != "pdf_chunk":
            continue
        if _as_chunk_index(item.get("chunk_index")) == wanted:
            return point
    return None


def denormalize_knowledge_localities(
    client: QdrantClient,
    payloads: Sequence[Mapping[str, Any]],
    *,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Merge obec_id / cast_obce onto matching knowledge points via set_payload.

    Missing knowledge points are skipped. Vectors are never rewritten.
    After content replace, ingest-time point ids may miss; lookup then
    falls back to ``doc_id`` + ``chunk_index``.
    """
    if not payloads or not client.collection_exists(collection_name):
        return 0
    updated = 0
    for payload in payloads:
        found_point = retrieve_knowledge_point_for_link(
            client, payload, collection_name=collection_name
        )
        if found_point is None:
            continue
        existing = dict(found_point.payload or {})
        obec_id = str(payload.get("obec_id") or "").strip()
        if not obec_id:
            continue
        patch: dict[str, Any] = {
            "localities": _merge_keyword_list(existing.get("localities"), obec_id),
        }
        kod = str(
            payload.get("cast_obce_kod") or payload.get("cast_obce") or ""
        ).strip()
        if kod:
            patch["cast_obce"] = _merge_keyword_list(existing.get("cast_obce"), kod)
        elif "cast_obce" not in existing or existing.get("cast_obce") is None:
            patch["cast_obce"] = _as_keyword_list(existing.get("cast_obce"))
        if not existing.get("chunk_sha256"):
            text = existing.get("text") or existing.get("content_summary") or ""
            if text:
                patch["chunk_sha256"] = chunk_text_sha256(str(text))
        client.set_payload(
            collection_name=collection_name,
            payload=patch,
            points=[found_point.id],
            wait=True,
        )
        updated += 1
    return updated


def knowledge_locality_filter(
    *,
    obec_id: str | None = None,
    cast_obce: str | None = None,
) -> Filter | None:
    """Build a payload filter for ``search_domain_knowledge`` locality args."""
    must: list[FieldCondition] = []
    if obec_id:
        must.append(FieldCondition(key="localities", match=MatchValue(value=obec_id)))
    if cast_obce:
        must.append(FieldCondition(key="cast_obce", match=MatchValue(value=cast_obce)))
    if not must:
        return None
    return Filter(must=must)


FIGURE_SOURCE_TYPES: tuple[str, ...] = ("pdf_figure", "pdf_image")


def source_type_filter(*, exclude_figures: bool) -> Filter | None:
    """Exclude figure-like ``source_type`` values before Qdrant top-K.

    Reuses the existing KEYWORD index on ``source_type``. When
    ``exclude_figures`` is true, ``pdf_figure`` and ``pdf_image`` points are
    omitted from ``query_points`` rather than dropped after fetch.
    """
    if not exclude_figures:
        return None
    return Filter(
        must_not=[
            FieldCondition(key="source_type", match=MatchValue(value=source_type))
            for source_type in FIGURE_SOURCE_TYPES
        ]
    )


def document_lifecycle_filter(*, include_superseded: bool = False) -> Filter | None:
    """Exclude ``doc_status`` superseded/retracted points unless opted in.

    Points without ``doc_status`` are treated as active and remain visible.
    """
    if include_superseded:
        return None
    return Filter(
        must_not=[
            FieldCondition(key="doc_status", match=MatchValue(value="superseded")),
            FieldCondition(key="doc_status", match=MatchValue(value="retracted")),
        ]
    )


def _condition_list(value: object) -> list[Any]:
    """Normalize a Qdrant filter clause to a list of conditions."""
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


def merge_query_filters(*filters: Filter | None) -> Filter | None:
    """AND ``must`` / ``must_not`` / ``should`` clauses from ``filters``."""
    must: list[Any] = []
    must_not: list[Any] = []
    should: list[Any] = []
    for flt in filters:
        if flt is None:
            continue
        must.extend(_condition_list(flt.must))
        must_not.extend(_condition_list(flt.must_not))
        should.extend(_condition_list(flt.should))
    if not must and not must_not and not should:
        return None
    return Filter(
        must=must or None,
        must_not=must_not or None,
        should=should or None,
    )


def _locality_point_vector(
    client: QdrantClient,
) -> Mapping[str, Sequence[float]] | list[float] | dict[str, Any]:
    """Return the vector payload required by the existing ``locality_links`` layout.

    Payload-only collections (the default) use ``{}``. A dummy 1-dim collection
    that already exists is written with a zero vector and is never queried by
    similarity. Existing collections are never deleted to change layout.
    """
    _legacy, named_sizes = _collection_vector_layout(client, LOCALITY_LINKS_COLLECTION)
    empty: dict[str, Any] = {}
    if not named_sizes:
        return empty
    if set(named_sizes.keys()) == {"default"} and named_sizes["default"] == 1:
        return [0.0]
    if len(named_sizes) == 1:
        name, size = next(iter(named_sizes.items()))
        if size == 1:
            return {name: [0.0]}
    return empty


def _locality_links_filter(query: Mapping[str, Any]) -> Filter | None:
    """Build a Qdrant payload filter for ``list_locality_links``."""
    must: list[FieldCondition] = []
    doc_id = query.get("doc_id")
    obec_id = query.get("obec_id")
    status = query.get("status")
    ambiguous = query.get("ambiguous")
    locality_level = query.get("locality_level")
    cast_obce = query.get("cast_obce")
    if doc_id:
        must.append(FieldCondition(key="doc_id", match=MatchValue(value=str(doc_id))))
    if obec_id:
        must.append(FieldCondition(key="obec_id", match=MatchValue(value=str(obec_id))))
    if status:
        status_text = str(status)
        if status_text not in LOCALITY_VERIFICATION_STATUSES:
            allowed = ", ".join(sorted(LOCALITY_VERIFICATION_STATUSES))
            raise LocalityLinkPayloadError(f"status must be one of: {allowed}")
        must.append(
            FieldCondition(
                key="verification_status",
                match=MatchValue(value=status_text),
            )
        )
    if ambiguous is not None:
        must.append(
            FieldCondition(
                key="ambiguous",
                match=MatchValue(value=bool(ambiguous)),
            )
        )
    if locality_level:
        level_text = str(locality_level)
        if level_text not in LOCALITY_LEVELS:
            allowed = ", ".join(sorted(LOCALITY_LEVELS))
            raise LocalityLinkPayloadError(f"locality_level must be one of: {allowed}")
        must.append(
            FieldCondition(
                key="locality_level",
                match=MatchValue(value=level_text),
            )
        )
    if cast_obce:
        must.append(
            FieldCondition(
                key="cast_obce_kod",
                match=MatchValue(value=str(cast_obce)),
            )
        )
    if not must:
        return None
    return Filter(must=must)


def upsert_locality_links(
    client: QdrantClient,
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Upsert locality-link payloads into ``locality_links`` (no embeddings)."""
    if not items:
        raise LocalityLinkPayloadError("at least one link is required")
    ensure_locality_links_collection(client)
    raw_items: list[Mapping[str, Any]] = []
    tentative_ids: list[str] = []
    for raw in items:
        if not isinstance(raw, Mapping):
            raise LocalityLinkPayloadError("each link must be a JSON object")
        link_id, _payload = build_locality_link_payload(raw)
        raw_items.append(raw)
        tentative_ids.append(link_id)
    existing_points = client.retrieve(
        collection_name=LOCALITY_LINKS_COLLECTION,
        ids=tentative_ids,
        with_payload=True,
        with_vectors=False,
    )
    existing_by_id = {str(point.id): (point.payload or {}) for point in existing_points}
    points: list[PointStruct] = []
    ids: list[str] = []
    built_payloads: list[dict[str, Any]] = []
    inserted = 0
    updated = 0
    vector = _locality_point_vector(client)
    for raw, tentative_id in zip(raw_items, tentative_ids, strict=True):
        existing = existing_by_id.get(tentative_id)
        link_id, payload = build_locality_link_payload(raw, existing=existing)
        if existing:
            updated += 1
        else:
            inserted += 1
        points.append(PointStruct(id=link_id, vector=vector, payload=payload))
        ids.append(link_id)
        built_payloads.append(payload)
    upsert_points_batched(
        client,
        collection_name=LOCALITY_LINKS_COLLECTION,
        points=points,
        wait=True,
    )
    chunks_updated = denormalize_knowledge_localities(client, built_payloads)
    return {
        "status": "ok",
        "inserted": inserted,
        "updated": updated,
        "upserted": len(ids),
        "ids": ids,
        "chunks_updated": chunks_updated,
    }


def list_locality_links(
    client: QdrantClient,
    *,
    doc_id: str | None = None,
    obec_id: str | None = None,
    status: str | None = None,
    ambiguous: bool | None = None,
    locality_level: str | None = None,
    cast_obce: str | None = None,
    limit: int = DEFAULT_LOCALITY_LIST_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """Return a page of locality links matching the given payload filters."""
    ensure_locality_links_collection(client)
    try:
        limit_n = int(limit)
    except (TypeError, ValueError) as exc:
        raise LocalityLinkPayloadError("limit must be an integer") from exc
    try:
        offset_n = int(offset)
    except (TypeError, ValueError) as exc:
        raise LocalityLinkPayloadError("offset must be an integer") from exc
    limit_n = min(max(limit_n, 1), MAX_LOCALITY_LIST_LIMIT)
    offset_n = max(offset_n, 0)
    scroll_filter = _locality_links_filter(
        {
            "doc_id": doc_id or None,
            "obec_id": obec_id or None,
            "status": status or None,
            "ambiguous": ambiguous,
            "locality_level": locality_level or None,
            "cast_obce": cast_obce or None,
        }
    )
    gathered: list[Any] = []
    target = offset_n + limit_n + 1
    for point in iter_scrolled_points(
        client,
        LOCALITY_LINKS_COLLECTION,
        scroll_filter=scroll_filter,
        with_payload=True,
        with_vectors=False,
        max_points=target,
    ):
        gathered.append(point)
        if len(gathered) >= target:
            break
    page = gathered[offset_n : offset_n + limit_n]
    links: list[dict[str, Any]] = []
    for point in page:
        payload = dict(point.payload or {})
        payload.setdefault("link_id", str(point.id))
        links.append(payload)
    return {
        "links": links,
        "limit": limit_n,
        "offset": offset_n,
        "returned": len(links),
        "has_more": len(gathered) > offset_n + limit_n,
    }


def _iter_locality_link_points(
    client: QdrantClient,
) -> Iterator[Any]:
    """Yield locality_links points (payload only, no vectors), with scan caps."""
    ensure_locality_links_collection(client)
    yield from iter_scrolled_points(
        client,
        LOCALITY_LINKS_COLLECTION,
        with_payload=True,
        with_vectors=False,
    )


def verify_locality_link(
    client: QdrantClient,
    *,
    link_id: str,
    status: str,
    verified_by: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Set verification fields on an existing locality_links point."""
    trimmed = str(link_id).strip()
    if not trimmed:
        raise LocalityLinkPayloadError("link_id is required")
    ensure_locality_links_collection(client)
    found = client.retrieve(
        collection_name=LOCALITY_LINKS_COLLECTION,
        ids=[trimmed],
        with_payload=True,
        with_vectors=False,
    )
    if not found:
        raise LocalityLinkNotFoundError(f"link not found: {trimmed}")
    point = found[0]
    existing = dict(point.payload or {})
    existing.setdefault("link_id", str(point.id))
    payload = apply_locality_link_verification(
        existing,
        status=status,
        verified_by=verified_by,
        notes=notes,
    )
    upsert_points_batched(
        client,
        collection_name=LOCALITY_LINKS_COLLECTION,
        points=[
            PointStruct(
                id=str(point.id),
                vector=_locality_point_vector(client),
                payload=payload,
            )
        ],
        wait=True,
    )
    return {"status": "ok", "link": payload}


def locality_link_stats(
    client: QdrantClient,
    *,
    top_obce: int = DEFAULT_TOP_OBCE,
) -> dict[str, Any]:
    """Aggregate locality_links counts by status, method, obec, and ambiguous."""
    ensure_locality_links_collection(client)
    try:
        top_n = int(top_obce)
    except (TypeError, ValueError) as exc:
        raise LocalityLinkPayloadError("top_obce must be an integer") from exc
    top_n = min(max(top_n, 1), 100)
    by_status: Counter[str] = Counter()
    by_method: Counter[str] = Counter()
    by_level: Counter[str] = Counter()
    ambiguous_true = 0
    obec_counts: Counter[str] = Counter()
    obec_names: dict[str, str] = {}
    docs: set[str] = set()
    total = 0
    for point in _iter_locality_link_points(client):
        payload = point.payload or {}
        total += 1
        status = str(payload.get("verification_status") or "unverified")
        by_status[status] += 1
        method = str(payload.get("method") or "")
        if method:
            by_method[method] += 1
        level = str(payload.get("locality_level") or "obec")
        by_level[level] += 1
        if payload.get("ambiguous"):
            ambiguous_true += 1
        obec_id = str(payload.get("obec_id") or "")
        if obec_id and status != "rejected":
            obec_counts[obec_id] += 1
            name = payload.get("name")
            if isinstance(name, str) and name and obec_id not in obec_names:
                obec_names[obec_id] = name
        doc_id = payload.get("doc_id")
        if doc_id and status != "rejected":
            docs.add(str(doc_id))
    ranked = obec_counts.most_common(top_n)
    return {
        "total": total,
        "by_status": {
            "unverified": by_status.get("unverified", 0),
            "verified": by_status.get("verified", 0),
            "rejected": by_status.get("rejected", 0),
        },
        "by_method": dict(by_method),
        "by_locality_level": {
            "obec": by_level.get("obec", 0),
            "cast_obce": by_level.get("cast_obce", 0),
        },
        "ambiguous": {
            "true": ambiguous_true,
            "false": total - ambiguous_true,
        },
        "docs_covered": len(docs),
        "top_obce": [
            {
                "obec_id": obec_id,
                "name": obec_names.get(obec_id, ""),
                "count": count,
            }
            for obec_id, count in ranked
        ],
    }


def open_qdrant(
    qdrant_dir: Path | str,
    *,
    collection_name: str = COLLECTION_NAME,
) -> QdrantClient:
    """Open or create the local collection with named ``text_vector`` + ``image_vector``.

    Embedded mode: collections with a single unnamed vector are recreated.
    Server mode: layout or marker mismatch **raises** and never calls
    ``delete_collection``. Also ensures the payload-only ``locality_links``
    collection exists (never deletes it). Existing knowledge points missing
    ``chunk_sha256`` / ``localities`` / ``cast_obce`` are updated with
    ``set_payload`` only when ``RAG_STARTUP_BACKFILL`` is enabled.
    """
    if qdrant_mode_is_server():
        resolve_qdrant_server_dir().mkdir(parents=True, exist_ok=True)
    marker_path = backend_marker_path(qdrant_dir)
    marker = _read_backend_marker(marker_path)
    expected_marker = expected_marker_payload()

    client = make_qdrant_client(qdrant_dir)
    if collection_name == LOCALITY_LINKS_COLLECTION:
        ensure_locality_links_collection(client)
        return client
    legacy_layout = False
    named_sizes: dict[str, int] | None = None
    if (
        client.collection_exists(collection_name)
        and collection_name != LOCALITY_LINKS_COLLECTION
    ):
        legacy_layout, named_sizes = _collection_vector_layout(client, collection_name)
        provider_mismatch = _backend_mismatch(marker)
        layout_bad = legacy_layout or _layout_mismatch(named_sizes)
        if layout_bad or provider_mismatch:
            if qdrant_mode_is_server():
                logger.error(
                    "Refusing to delete Qdrant collection %s in server mode "
                    "(legacy=%s layout=%s marker_mismatch=%s)",
                    collection_name,
                    legacy_layout,
                    named_sizes,
                    provider_mismatch,
                )
                raise QdrantSchemaMismatchError(
                    "Qdrant collection "
                    f"{collection_name} layout/marker mismatch in server mode; "
                    "refusing delete_collection"
                )
            logger.warning(
                "Recreating Qdrant collection %s (legacy=%s layout=%s marker_mismatch=%s)",
                collection_name,
                legacy_layout,
                named_sizes,
                provider_mismatch,
            )
            client.delete_collection(collection_name)

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            **knowledge_collection_kwargs(),
        )
        logger.warning(
            "Created named-vector collection %s (%s=%s, %s=%s). Re-ingest required.",
            collection_name,
            TEXT_VECTOR_NAME,
            TEXT_EMBEDDING_DIM,
            IMAGE_VECTOR_NAME,
            IMAGE_EMBEDDING_DIM,
        )
    _write_backend_marker(marker_path, expected_marker)
    ensure_payload_indexes(client, collection_name=collection_name)
    if startup_backfill_enabled():
        backfill_chunk_payload_fields(client, collection_name=collection_name)
    ensure_locality_links_collection(client)
    return client


def search_similar(
    client: QdrantClient,
    *,
    query_vector: Sequence[float],
    limit: int = 3,
    collection_name: str = COLLECTION_NAME,
    vector_name: str = TEXT_VECTOR_NAME,
    query_filter: Filter | None = None,
    include_superseded: bool = False,
) -> list[ScoredPoint]:
    """Return nearest points for ``query_vector`` on ``vector_name``.

    By default excludes points whose ``doc_status`` is ``superseded`` or
    ``retracted``. Missing ``doc_status`` counts as active. Pass
    ``include_superseded=True`` to return them.
    """
    search_params = None
    if qdrant_mode_is_server():
        search_params = SearchParams(hnsw_ef=resolve_qdrant_hnsw_ef())
    started = time.perf_counter()
    response = client.query_points(
        collection_name=collection_name,
        query=list(query_vector),
        using=vector_name,
        limit=limit,
        with_payload=True,
        search_params=search_params,
        query_filter=merge_query_filters(
            query_filter,
            document_lifecycle_filter(include_superseded=include_superseded),
        ),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.info(
        "qdrant_ms=%.2f collection=%s limit=%s vector=%s",
        elapsed_ms,
        collection_name,
        limit,
        vector_name,
    )
    return list(response.points)


def build_named_vector(
    *,
    text_vector: Sequence[float] | None = None,
    image_vector: Sequence[float] | None = None,
) -> Mapping[str, Sequence[float]]:
    """Build a Qdrant named-vector payload for upsert."""
    payload: dict[str, Sequence[float]] = {}
    if text_vector is not None:
        if len(text_vector) != TEXT_EMBEDDING_DIM:
            raise ValueError(
                f"text_vector length {len(text_vector)} != {TEXT_EMBEDDING_DIM}"
            )
        payload[TEXT_VECTOR_NAME] = list(text_vector)
    if image_vector is not None:
        if len(image_vector) != IMAGE_EMBEDDING_DIM:
            raise ValueError(
                f"image_vector length {len(image_vector)} != {IMAGE_EMBEDDING_DIM}"
            )
        payload[IMAGE_VECTOR_NAME] = list(image_vector)
    if not payload:
        raise ValueError("At least one named vector is required")
    return payload


def ingest_text_dim() -> int:
    """Return ingest-side text dimension (BGE-M3 family)."""
    return provider_text_dim(resolve_embedding_provider_ingest())


def _vectors_from_npy(path: Path, limit: int) -> list[list[float]]:
    """Load up to ``limit`` query vectors from a ``.npy`` file."""
    import numpy as np

    loaded = np.load(path)
    if loaded.ndim == 1:
        loaded = loaded.reshape(1, -1)
    rows = loaded[:limit]
    return [[float(value) for value in row] for row in rows]


def _vectors_from_collection(
    client: QdrantClient,
    *,
    collection_name: str,
    limit: int,
) -> list[list[float]]:
    """Scroll stored ``text_vector`` values for warm-up (no remote embed)."""
    if not client.collection_exists(collection_name):
        return []
    batch, _offset = client.scroll(
        collection_name=collection_name,
        limit=limit,
        with_payload=False,
        with_vectors=[TEXT_VECTOR_NAME],
    )
    out: list[list[float]] = []
    for point in batch:
        raw = point.vector
        vector: Any = None
        if isinstance(raw, Mapping):
            vector = raw.get(TEXT_VECTOR_NAME)
        elif raw is not None:
            vector = raw
        if vector is None:
            continue
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        out.append([float(value) for value in vector])
    return out


def load_warmup_vectors(
    client: QdrantClient,
    *,
    collection_name: str = COLLECTION_NAME,
    limit: int | None = None,
) -> list[list[float]]:
    """Load warm-up query vectors from npy, else from stored points.

    Never calls Novita or any remote embedding API.
    """
    count = resolve_qdrant_warmup_n() if limit is None else limit
    path = resolve_warmup_vectors_path()
    if path.is_file():
        try:
            loaded = _vectors_from_npy(path, count)
            if loaded:
                return loaded
        except Exception:  # noqa: BLE001 - fall back to stored points
            logger.warning("Failed to load warmup vectors from %s", path, exc_info=True)
    return _vectors_from_collection(
        client, collection_name=collection_name, limit=count
    )


def warmup_qdrant(
    client: QdrantClient,
    *,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Run stored-vector searches so mmap'd payload pages enter page cache.

    Returns ``warm=True`` when queries ran, or when the collection is empty
    (nothing to cache). Does not call remote embedding APIs.
    """
    vectors = load_warmup_vectors(client, collection_name=collection_name)
    if not vectors:
        logger.info("Qdrant warmup skipped: no stored vectors")
        return {"warm": True, "queries": 0, "reason": "empty"}
    for vector in vectors:
        search_similar(
            client,
            query_vector=vector,
            limit=10,
            collection_name=collection_name,
        )
    logger.info("Qdrant warmup completed queries=%s", len(vectors))
    return {"warm": True, "queries": len(vectors)}
