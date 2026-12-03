"""Bulk per-figure metadata updates without re-embedding or re-ingest."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from qdrant_client import QdrantClient

from rag.doc_locks import doc_lock
from rag.document_delete import DocumentNotFoundError
from rag.figure_index import list_figure_payloads_for_doc
from rag.image_visibility import (
    ImageNotFoundError,
    resolve_image_provenance,
    set_payload_image_points,
)
from rag.logging_setup import get_logger
from rag.provenance_meta import PROVENANCE_KEYS, normalize_provenance_metadata
from rag.publish.diff import FIGURES_METADATA_FINGERPRINT_KEY, canonical_json_digest
from rag.storage import DocumentMeta, ImageMeta, RagStorage
from rag.verification_meta import DocumentMetadataError

logger = get_logger("rag.figure_metadata")

ALLOWED_FIGURE_METADATA_FIELDS = frozenset(
    {
        "source_url",
        "license_id",
        "attribution_text",
        "license_status",
        "media_asset_id",
        "caption",
    }
)
MAX_FIGURE_METADATA_BATCH = 200
MAX_CAPTION_LEN = 4000
MATCHER_KEYS = frozenset({"image_id", "page", "page_number", "figure_id", "crop_index"})


class FigureMetadataError(ValueError):
    """Raised when a bulk figure metadata patch is empty or invalid."""


def _optional_page(raw: Mapping[str, Any]) -> int | None:
    """Return a 0-based page matcher, or ``None`` when unset."""
    page = raw.get("page")
    page_number = raw.get("page_number")
    if page is not None and page_number is not None and int(page) != int(page_number):
        raise FigureMetadataError("page and page_number must match when both are set")
    value = page_number if page_number is not None else page
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise FigureMetadataError("page must be an integer") from exc
    if parsed < 0:
        raise FigureMetadataError("page must be >= 0 (0-based page_number)")
    return parsed


def _crop_order_key(payload: Mapping[str, Any]) -> tuple[float, float, str]:
    """Sort key for figures on one page (top-left, then ``image_id``)."""
    bbox = payload.get("bbox") or (0, 0, 0, 0)
    try:
        y0 = float(bbox[1])
        x0 = float(bbox[0])
    except (TypeError, ValueError, IndexError):
        y0, x0 = 0.0, 0.0
    return (y0, x0, str(payload.get("image_id") or ""))


def _figures_by_page(
    payloads: Sequence[Mapping[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Group figure payloads by 0-based ``page_number``, crop-sorted."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for payload in payloads:
        try:
            page = int(payload.get("page_number") or 0)
        except (TypeError, ValueError):
            page = 0
        grouped[page].append(dict(payload))
    for items in grouped.values():
        items.sort(key=_crop_order_key)
    return grouped


def _current_page_number(
    *,
    image_meta: ImageMeta | None,
    qdrant_payloads: Sequence[Mapping[str, Any]],
) -> int | None:
    """Return the stored 0-based page for a resolved image, if known."""
    if image_meta is not None:
        return int(image_meta.page_number)
    for payload in qdrant_payloads:
        raw = payload.get("page_number")
        if raw is None or raw == "":
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return None


def _not_found_item(image_id: str, detail: str) -> dict[str, Any]:
    """Return a per-item ``not_found`` result."""
    return {
        "image_id": image_id,
        "status": "not_found",
        "detail": detail,
        "updated_fields": [],
        "points_updated": 0,
        "catalog_updated": False,
    }


def _normalize_caption(value: object) -> str:
    """Validate and return a caption string."""
    if not isinstance(value, str):
        raise FigureMetadataError("caption must be a string")
    if len(value) > MAX_CAPTION_LEN:
        raise FigureMetadataError(
            f"caption must be at most {MAX_CAPTION_LEN} characters"
        )
    return value


def _optional_crop_index(raw: Mapping[str, Any]) -> int | None:
    """Return a 0-based crop index matcher, or ``None`` when unset."""
    crop_index = raw.get("crop_index")
    if crop_index is None:
        return None
    if isinstance(crop_index, bool) or not isinstance(crop_index, int):
        raise FigureMetadataError("crop_index must be an integer")
    if crop_index < 0:
        raise FigureMetadataError("crop_index must be >= 0")
    return crop_index


def _optional_figure_id(raw: Mapping[str, Any]) -> str | None:
    """Return a figure_id matcher, or ``None`` when unset."""
    figure_id = raw.get("figure_id")
    if figure_id is None:
        return None
    if not isinstance(figure_id, str):
        raise FigureMetadataError("figure_id must be a string")
    return figure_id.strip() or None


def _normalize_fields(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate metadata fields and return the payload patch."""
    fields = {key: raw[key] for key in ALLOWED_FIGURE_METADATA_FIELDS if key in raw}
    if not fields:
        allowed = ", ".join(sorted(ALLOWED_FIGURE_METADATA_FIELDS))
        raise FigureMetadataError(
            "at least one metadata field is required; allowed: " + allowed
        )
    for key, value in fields.items():
        if value is None:
            raise FigureMetadataError(f"{key} must not be null")
    caption = fields.get("caption")
    if caption is not None:
        caption = _normalize_caption(caption)
    provenance_raw = {
        key: value for key, value in fields.items() if key in PROVENANCE_KEYS
    }
    try:
        provenance, _truncated = normalize_provenance_metadata(
            provenance_raw if provenance_raw else None
        )
    except DocumentMetadataError as exc:
        raise FigureMetadataError(str(exc)) from exc
    out = dict(provenance)
    if caption is not None:
        out["caption"] = caption
    return out


def _validate_item(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one batch item into matcher + metadata fields."""
    if not isinstance(raw, Mapping):
        raise FigureMetadataError("each figure update must be an object")
    unknown = [
        str(key)
        for key in raw
        if key not in ALLOWED_FIGURE_METADATA_FIELDS and key not in MATCHER_KEYS
    ]
    if unknown:
        raise FigureMetadataError(
            "unknown figure metadata fields: " + ", ".join(sorted(unknown))
        )
    image_id = str(raw.get("image_id") or "").strip()
    if not image_id:
        raise FigureMetadataError("image_id is required")
    return {
        "image_id": image_id,
        "page": _optional_page(raw),
        "figure_id": _optional_figure_id(raw),
        "crop_index": _optional_crop_index(raw),
        "fields": _normalize_fields(raw),
    }


def _apply_catalog_image_fields(
    meta_images: list[ImageMeta],
    image_id: str,
    fields: Mapping[str, Any],
) -> bool:
    """Merge ``fields`` onto the matching catalog image row. Returns if changed."""
    for index, image in enumerate(meta_images):
        if image.image_id != image_id:
            continue
        row = image.to_dict()
        changed = False
        for key, value in fields.items():
            if row.get(key) != value:
                row[key] = value
                changed = True
        if changed:
            meta_images[index] = ImageMeta.from_dict(row)
        return changed
    return False


def _crop_index_mismatch(
    item: Mapping[str, Any],
    *,
    stored_page: int | None,
    page_figures: Mapping[int, Sequence[Mapping[str, Any]]],
) -> str | None:
    """Return a crop_index mismatch reason, or ``None`` when it matches."""
    crop_index = item.get("crop_index")
    if crop_index is None:
        return None
    match_page = item.get("page") if item.get("page") is not None else stored_page
    if match_page is None:
        return "crop_index requires a known page"
    ordered = list(page_figures.get(int(match_page)) or [])
    if int(crop_index) >= len(ordered):
        return "crop_index does not match"
    expected = str(ordered[int(crop_index)].get("image_id") or "")
    if expected != str(item["image_id"]):
        return "crop_index does not match"
    return None


def _item_matches(
    item: Mapping[str, Any],
    *,
    image_meta: ImageMeta | None,
    qdrant_payloads: Sequence[Mapping[str, Any]],
    page_figures: Mapping[int, Sequence[Mapping[str, Any]]],
) -> str | None:
    """Return a mismatch reason, or ``None`` when matchers succeed."""
    stored_page = _current_page_number(
        image_meta=image_meta, qdrant_payloads=qdrant_payloads
    )
    page = item.get("page")
    if page is not None and stored_page is not None and page != stored_page:
        return "page does not match"
    figure_id = item.get("figure_id")
    payload_ids = {str(payload.get("figure_id") or "") for payload in qdrant_payloads}
    if figure_id and figure_id not in payload_ids:
        return "figure_id does not match"
    return _crop_index_mismatch(
        item, stored_page=stored_page, page_figures=page_figures
    )


def _unchanged(current: Mapping[str, Any], fields: Mapping[str, Any]) -> bool:
    """Return whether every patch field already equals ``current``."""
    for key, value in fields.items():
        if current.get(key) != value:
            return False
    return True


def _figure_metadata_subset(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return the provenance/caption fields hashed into the figure digest."""
    subset: dict[str, Any] = {}
    image_id = str(row.get("image_id") or "").strip()
    if image_id:
        subset["image_id"] = image_id
    for key in sorted(ALLOWED_FIGURE_METADATA_FIELDS):
        if key in row:
            subset[key] = row[key]
    return subset


def compute_figures_metadata_fingerprint(
    meta: DocumentMeta,
    figure_payloads: Sequence[Mapping[str, Any]] | None = None,
    field_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Return a deterministic digest of per-figure provenance metadata.

    Catalog image rows, Qdrant ``pdf_figure`` payloads, and optional per-image
    overrides (just-applied PATCH fields) are merged by ``image_id``. The
    stored ``figures_metadata_fingerprint`` extra key is not part of the input.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for image in meta.images:
        subset = _figure_metadata_subset(image.to_dict())
        image_id = str(subset.get("image_id") or image.image_id)
        if not image_id:
            continue
        subset["image_id"] = image_id
        by_id[image_id] = subset
    for payload in figure_payloads or ():
        subset = _figure_metadata_subset(payload)
        image_id = str(subset.get("image_id") or "")
        if not image_id:
            continue
        current = dict(by_id.get(image_id) or {"image_id": image_id})
        current.update(subset)
        by_id[image_id] = current
    for image_id, fields in (field_overrides or {}).items():
        key = str(image_id).strip()
        if not key:
            continue
        current = dict(by_id.get(key) or {"image_id": key})
        current.update(
            {name: value for name, value in fields.items() if name != "image_id"}
        )
        by_id[key] = current
    items = [by_id[key] for key in sorted(by_id)]
    return canonical_json_digest(items)


@dataclass
class _PatchCtx:
    """In-lock context for one bulk figure metadata request."""

    storage: RagStorage
    qdrant: QdrantClient
    collection_name: str
    doc_id: str
    meta: DocumentMeta
    page_figures: dict[int, list[dict[str, Any]]]
    dry_run: bool


def _resolve_target(
    ctx: _PatchCtx, image_id: str
) -> tuple[ImageMeta | None, list[dict[str, Any]]] | dict[str, Any]:
    """Return ``(image_meta, payloads)`` or a not_found result dict."""
    try:
        ctx.storage.validate_image_id(image_id)
    except ValueError:
        return _not_found_item(image_id, "Unknown image id")
    try:
        _, image_meta, qdrant_payloads = resolve_image_provenance(
            ctx.storage,
            ctx.qdrant,
            collection_name=ctx.collection_name,
            doc_id=ctx.doc_id,
            image_id=image_id,
        )
    except ImageNotFoundError as exc:
        return _not_found_item(image_id, str(exc))
    return image_meta, qdrant_payloads


def _write_figure_fields(
    ctx: _PatchCtx,
    image_id: str,
    image_meta: ImageMeta | None,
    qdrant_payloads: Sequence[Mapping[str, Any]],
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Write catalog + Qdrant fields for one image, or report unchanged."""
    catalog_same = image_meta is None or _unchanged(image_meta.to_dict(), fields)
    qdrant_same = all(_unchanged(payload, fields) for payload in qdrant_payloads)
    has_store = image_meta is not None or bool(qdrant_payloads)
    if has_store and catalog_same and qdrant_same:
        return {
            "image_id": image_id,
            "status": "unchanged",
            "updated_fields": [],
            "points_updated": 0,
            "catalog_updated": False,
        }
    catalog_updated = False
    if image_meta is not None:
        catalog_updated = _apply_catalog_image_fields(ctx.meta.images, image_id, fields)
    points_updated = 0
    if fields and not ctx.dry_run:
        points_updated = set_payload_image_points(
            ctx.qdrant,
            collection_name=ctx.collection_name,
            doc_id=ctx.doc_id,
            image_id=image_id,
            payload=fields,
        )
    elif fields and ctx.dry_run:
        points_updated = len(qdrant_payloads)
    return {
        "image_id": image_id,
        "status": "updated",
        "updated_fields": sorted(fields),
        "points_updated": points_updated,
        "catalog_updated": catalog_updated,
    }


def _apply_one_figure(ctx: _PatchCtx, item: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve, match, and patch one validated figure item."""
    image_id = str(item["image_id"])
    resolved = _resolve_target(ctx, image_id)
    if isinstance(resolved, dict):
        return resolved
    image_meta, qdrant_payloads = resolved
    mismatch = _item_matches(
        item,
        image_meta=image_meta,
        qdrant_payloads=qdrant_payloads,
        page_figures=ctx.page_figures,
    )
    if mismatch:
        return _not_found_item(image_id, mismatch)
    return _write_figure_fields(
        ctx, image_id, image_meta, qdrant_payloads, dict(item["fields"])
    )


def _load_patch_ctx(
    storage: RagStorage,
    qdrant: QdrantClient,
    collection_name: str,
    doc_id: str,
    dry_run: bool,
) -> _PatchCtx:
    """Load catalog + figure index while ``doc_lock(doc_id)`` is held."""
    try:
        storage.validate_doc_id(doc_id)
    except ValueError as exc:
        raise DocumentNotFoundError(doc_id) from exc
    meta = storage.read_meta(doc_id)
    if meta is None:
        raise DocumentNotFoundError(doc_id)
    return _PatchCtx(
        storage=storage,
        qdrant=qdrant,
        collection_name=collection_name,
        doc_id=doc_id,
        meta=meta,
        page_figures=_figures_by_page(
            list_figure_payloads_for_doc(
                qdrant, collection_name=collection_name, doc_id=doc_id
            )
        ),
        dry_run=dry_run,
    )


def _persist_figures_metadata_fingerprint(
    ctx: _PatchCtx,
    items: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> None:
    """Write ``figures_metadata_fingerprint`` onto ``meta.json`` after a live patch."""
    overrides: dict[str, Mapping[str, Any]] = {}
    for item, result in zip(items, results, strict=True):
        if result.get("status") != "updated":
            continue
        image_id = str(result.get("image_id") or item.get("image_id") or "").strip()
        fields = item.get("fields")
        if image_id and isinstance(fields, Mapping):
            overrides[image_id] = fields
    extra = dict(ctx.meta.extra)
    extra[FIGURES_METADATA_FINGERPRINT_KEY] = compute_figures_metadata_fingerprint(
        ctx.meta,
        figure_payloads=[
            payload
            for page_figures in ctx.page_figures.values()
            for payload in page_figures
        ],
        field_overrides=overrides,
    )
    ctx.meta.extra = extra
    ctx.storage.write_meta(ctx.meta)


def _run_figure_metadata_patch(
    ctx: _PatchCtx, items: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Apply validated figure patches against an already-loaded context."""
    results = [_apply_one_figure(ctx, item) for item in items]
    catalog_dirty = any(item.get("catalog_updated") for item in results)
    updated = sum(1 for item in results if item["status"] == "updated")
    unchanged = sum(1 for item in results if item["status"] == "unchanged")
    not_found = sum(1 for item in results if item["status"] == "not_found")
    if not ctx.dry_run and updated > 0:
        _persist_figures_metadata_fingerprint(ctx, items, results)
    elif catalog_dirty and not ctx.dry_run:
        ctx.storage.write_meta(ctx.meta)
    logger.info(
        "Patched figure metadata doc_id=%s updated=%s unchanged=%s "
        "not_found=%s dry_run=%s",
        ctx.doc_id,
        updated,
        unchanged,
        not_found,
        ctx.dry_run,
    )
    return {
        "status": "updated",
        "doc_id": ctx.doc_id,
        "dry_run": ctx.dry_run,
        "updated": updated,
        "unchanged": unchanged,
        "not_found": not_found,
        "count": len(results),
        "figures": results,
    }


def patch_figures_metadata(
    storage: RagStorage,
    qdrant: QdrantClient,
    collection_name: str,
    doc_id: str,
    **job: Any,
) -> dict[str, Any]:
    """Patch per-figure provenance fields in catalog and Qdrant payloads.

    Matches each item by ``image_id`` (required). Optional ``page`` /
    ``page_number`` (0-based), ``figure_id``, and ``crop_index`` are extra
    constraints. Does not re-embed, upsert vectors, or delete points.
    Unknown ``image_id`` values are reported per item (HTTP 200) rather
    than failing the batch. Missing documents raise ``DocumentNotFoundError``.

    Extra keyword arguments: ``figures`` (required sequence) and
    ``dry_run`` (default ``False``).
    """
    figures = job.get("figures")
    dry_run = bool(job.get("dry_run", False))
    if not figures:
        raise FigureMetadataError("figures must be a non-empty list")
    if len(figures) > MAX_FIGURE_METADATA_BATCH:
        raise FigureMetadataError(
            f"figures may contain at most {MAX_FIGURE_METADATA_BATCH} items"
        )
    items = [_validate_item(raw) for raw in figures]
    with doc_lock(doc_id):
        ctx = _load_patch_ctx(storage, qdrant, collection_name, doc_id, dry_run)
        return _run_figure_metadata_patch(ctx, items)
