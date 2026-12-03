"""Shared helpers for MCP search hit formatting."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from rag.geo_refined import attach_preferred_geo, preferred_geo
from rag.page_ids import page_image_id_from_payload_page
from rag.provenance_meta import PROVENANCE_KEYS, attach_image_api_fields
from rag.storage import RagStorage

_LIFECYCLE_HIT_KEYS = (
    "doc_status",
    "superseded_by",
    "supersedes",
    "correction_note",
)
_KNOWLEDGE_SOURCE_TYPES = frozenset({"pdf_chunk", "pdf_figure"})
_IMAGE_SOURCE_TYPES = frozenset({"pdf_image", "pdf_figure"})


def _attach_lifecycle_fields(hit: dict[str, Any], payload: dict[str, Any]) -> None:
    """Copy document lifecycle fields onto a search hit when present."""
    for key in _LIFECYCLE_HIT_KEYS:
        if key in payload and payload[key] not in (None, ""):
            hit[key] = payload[key]


def page_image_id_for_hit(
    storage: RagStorage,
    payload: dict[str, Any],
    *,
    allowed_source_types: frozenset[str],
) -> str | None:
    """Return ``page:{doc_id}:{page}`` for PDF hits when a page is known."""
    source_type = str(payload.get("source_type") or "")
    if source_type not in allowed_source_types:
        return None
    doc_id = str(payload.get("doc_id") or "")
    if not doc_id or not storage.document_is_pdf(doc_id):
        return None
    page_number = payload.get("page_number")
    if page_number is None:
        return None
    try:
        page_zb = int(page_number)
    except (TypeError, ValueError):
        return None
    return page_image_id_from_payload_page(doc_id, page_zb)


def resolved_source_url(
    payload: Mapping[str, Any],
    document_fallback: Mapping[str, Any] | None = None,
) -> str | None:
    """Return item ``source_url``, falling back to document-level ``source_url``.

    Empty strings are treated as missing so catalog/document provenance can
    fill Kramerius (or other) URLs on already-ingested chunks and figures.
    """
    for source in (payload, document_fallback):
        if not source:
            continue
        value = source.get("source_url")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def resolved_page_number(payload: Mapping[str, Any]) -> int | None:
    """Return the 0-based page from ``page_number`` or ``page``."""
    raw = payload.get("page_number", payload.get("page"))
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def attach_source_url_and_page(
    item: dict[str, Any],
    payload: Mapping[str, Any],
    *,
    document_fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy ``source_url`` (with document fallback) and ``page`` onto ``item``."""
    page_number = resolved_page_number(payload)
    if page_number is not None:
        item["page_number"] = page_number
        item["page"] = page_number
    source_url = resolved_source_url(payload, document_fallback)
    if source_url:
        item["source_url"] = source_url
    return item


def geo_fallback_payload(
    payload: dict[str, Any],
    document_fallback: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge document-level geo under point payload (payload wins)."""
    merged = dict(document_fallback or {})
    merged.update(payload)
    return merged


def geo_header_suffix(
    payload: dict[str, Any],
    *,
    document_fallback: dict[str, Any] | None = None,
) -> str:
    """Return ``lat=... lon=... geo_source=...`` when coordinates exist."""
    geo = preferred_geo(payload, fallback=document_fallback)
    if geo["lat"] is None or geo["lon"] is None:
        return ""
    return f" lat={geo['lat']} lon={geo['lon']} geo_source={geo['geo_source']}"


def _figure_hit_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return figure-only fields copied onto a search hit."""
    extra: dict[str, Any] = {
        "verification_status": payload.get("verification_status"),
        "confidence": payload.get("confidence"),
    }
    if payload.get("caption"):
        extra["caption"] = payload.get("caption")
    return extra


def _search_hit_core(
    storage: RagStorage,
    payload: dict[str, Any],
    opts: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the shared identity fields for one search hit."""
    doc_id = str(payload.get("doc_id") or "")
    image_id_str = str(payload.get("image_id") or "")
    image_url_fn: Callable[..., str | None] = opts["image_url_fn"]
    source_type = str(
        payload.get("source_type") or opts.get("default_source_type") or ""
    )
    url = (
        image_url_fn(doc_id, image_id_str, payload) if doc_id and image_id_str else None
    )
    return {
        "doc_id": doc_id or None,
        "parent_document": payload.get("parent_document") or payload.get("source"),
        "source_type": source_type,
        "page_number": payload.get("page_number"),
        "page": payload.get("page_number", payload.get("page")),
        "page_image_id": page_image_id_for_hit(
            storage, payload, allowed_source_types=opts["allowed_source_types"]
        ),
        "image_id": image_id_str or None,
        "url": url,
        "score": opts.get("score"),
        "content": str(opts.get("text") or ""),
        "_doc_id": doc_id,
        "_image_id": image_id_str,
        "_source_type": source_type,
    }


def _build_search_hit(
    storage: RagStorage,
    payload: dict[str, Any],
    **opts: Any,
) -> dict[str, Any]:
    """Build one structured search hit for JSON MCP output."""
    document_fallback = opts.get("document_fallback")
    hit = _search_hit_core(storage, payload, opts)
    doc_id = str(hit.pop("_doc_id") or "")
    image_id_str = str(hit.pop("_image_id") or "")
    source_type = str(hit.pop("_source_type") or "")
    for key in PROVENANCE_KEYS:
        if key in payload:
            hit[key] = payload[key]
    attach_source_url_and_page(hit, payload, document_fallback=document_fallback)
    if source_type in _IMAGE_SOURCE_TYPES and image_id_str and doc_id:
        hit = attach_image_api_fields(
            hit,
            doc_id=doc_id,
            image_id=image_id_str,
            provenance=payload,
        )
    _attach_lifecycle_fields(hit, payload)
    if source_type == "pdf_figure":
        hit.update(_figure_hit_fields(payload))
    return attach_preferred_geo(
        hit, fallback=geo_fallback_payload(payload, document_fallback)
    )


def build_knowledge_hit(
    storage: RagStorage, payload: dict[str, Any], **kwargs: Any
) -> dict[str, Any]:
    """Build one structured hit for ``search_domain_knowledge`` JSON output."""
    kwargs.update(
        allowed_source_types=_KNOWLEDGE_SOURCE_TYPES,
        default_source_type="pdf_chunk",
    )
    return _build_search_hit(storage, payload, **kwargs)


def build_image_search_hit(
    storage: RagStorage, payload: dict[str, Any], **kwargs: Any
) -> dict[str, Any]:
    """Build one structured hit for ``search_images`` JSON output."""
    return _build_search_hit(
        storage,
        payload,
        allowed_source_types=_IMAGE_SOURCE_TYPES,
        default_source_type="",
        **kwargs,
    )
