"""Ingest documents into persistent storage and the vector index."""

from __future__ import annotations

import hashlib
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from rag.config import (
    FIGURE_INDEX_VERSION,
    INGEST_WORKER_SUBPROCESS,
    figure_index_enabled,
)
from rag.document_delete import delete_qdrant_points_for_doc
from rag.document_patch import write_verification_payload
from rag.embeddings import get_ingest_embeddings
from rag.figure_index import index_pdf_figures, reindex_figures_for_doc
from rag.image_embed import embed_image_paths, image_embedding_enabled
from rag.ingest_lock import ingest_slot
from rag.ingest_worker import (
    IngestWorkerError,
    resolve_ingest_worker_mode,
    run_ingest_worker_process,
)
from rag.logging_setup import get_logger
from rag.ocr import build_content_summary, ocr_image_file
from rag.payloads import build_chunk_payload, build_image_payload
from rag.pdf_images import extract_pdf_images
from rag.processing import guess_mime, is_supported_filename, process_document_path
from rag.provenance_meta import (
    figure_extra_from_document,
    inherit_provenance_for_extracted,
    merge_ingest_metadata,
)
from rag.qdrant_backend import upsert_points_batched
from rag.storage import DocumentMeta, ImageMeta, RagStorage
from rag.vectorstore import build_named_vector, open_qdrant
from rag.verification_meta import chunk_payload_fields

EmbedFn = Callable[[str], list[float]]
logger = get_logger("rag.ingest")

INGEST_READY_STATUS = "ready"
INGEST_INDEXING_STATUS = "indexing"
INGEST_FAILED_STATUS = "failed"


def content_sha256(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def content_sha256_path(path: Path) -> str:
    """Return the hex SHA-256 digest of a file without loading it all at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def stable_point_id(doc_id: str, chunk_index: int) -> str:
    """Build a stable UUID point id for a document chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{chunk_index}"))


def stable_image_point_id(doc_id: str, image_id: str) -> str:
    """Build a stable UUID point id for a PDF image OCR hit."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:img:{image_id}"))


def _is_pdf_filename(filename: str) -> bool:
    """Return whether ``filename`` refers to a PDF upload."""
    return Path(filename).suffix.lower() == ".pdf"


def drop_partial_points(
    qdrant: QdrantClient,
    *,
    collection_name: str,
    doc_id: str,
) -> None:
    """Delete vector points for ``doc_id`` after a failed ingest write.

    Uses a payload filter delete. Never calls ``delete_collection``.
    """
    try:
        removed = delete_qdrant_points_for_doc(
            qdrant,
            collection_name=collection_name,
            doc_id=doc_id,
        )
        logger.warning(
            "Removed %s partial Qdrant points for failed ingest doc_id=%s",
            removed,
            doc_id,
        )
    except Exception:  # noqa: BLE001 - still mark the catalog failed
        logger.exception(
            "Failed to remove partial Qdrant points for doc_id=%s",
            doc_id,
        )


_drop_partial_points = drop_partial_points


def mark_ingest_failed(
    storage: RagStorage,
    qdrant: QdrantClient,
    *,
    collection_name: str,
    doc_id: str,
    filename: str,
    sha256: str,
    reason: str,
) -> DocumentMeta:
    """Mark a document ``failed``, drop partial points, and record ``reason``."""
    drop_partial_points(
        qdrant,
        collection_name=collection_name,
        doc_id=doc_id,
    )
    meta = storage.read_meta(doc_id)
    if meta is None:
        meta = storage.write_processed(
            doc_id=doc_id,
            filename=filename,
            mime=guess_mime(filename),
            sha256=sha256,
            fulltext="",
            chunks=[],
            status=INGEST_FAILED_STATUS,
        )
    else:
        meta.status = INGEST_FAILED_STATUS
    extra = dict(meta.extra)
    extra["ingest_error"] = reason
    meta.extra = extra
    storage.write_meta(meta)
    return meta


def _process_pdf_images(
    *,
    storage: RagStorage,
    doc_id: str,
    pdf_path: Path,
    skip_page_xrefs: set[tuple[int, int]] | None = None,
) -> list[ImageMeta]:
    """Extract, store, and OCR embedded PDF images from a file path."""
    images_meta: list[ImageMeta] = []
    try:
        extracted = extract_pdf_images(pdf_path, skip_page_xrefs=skip_page_xrefs)
    except Exception as exc:  # noqa: BLE001 - PDF images are optional enrichment
        logger.warning("PDF image extraction failed doc_id=%s: %s", doc_id, exc)
        return images_meta

    for item in extracted:
        dest = storage.save_image_bytes(
            doc_id,
            image_id=item.image_id,
            extension=item.extension,
            data=item.data,
        )
        rel_path = storage.relative_to_root(dest)
        ocr_text, ocr_confidence = ocr_image_file(dest)
        images_meta.append(
            ImageMeta(
                image_id=item.image_id,
                sha256=item.sha256,
                file_path=rel_path,
                page_number=item.page_number,
                width=item.width,
                height=item.height,
                mime=item.mime,
                ocr_text=ocr_text or None,
                ocr_confidence=ocr_confidence,
            )
        )
    return images_meta


def _image_point(
    *,
    doc_id: str,
    filename: str,
    img: ImageMeta,
    summary: str,
    extra_payload: Mapping[str, Any] | None,
    text_vector: list[float] | None = None,
    image_vector: list[float] | None = None,
) -> PointStruct:
    """Build a named-vector point for one extracted PDF image."""
    return PointStruct(
        id=stable_image_point_id(doc_id, img.image_id),
        vector=build_named_vector(
            text_vector=text_vector,
            image_vector=image_vector,
        ),
        payload=build_image_payload(
            doc_id=doc_id,
            parent_document=filename,
            page_number=img.page_number,
            file_path=img.file_path,
            image_id=img.image_id,
            image_sha256=img.sha256,
            content_summary=summary,
            extra_payload=extra_payload,
        ),
    )


def _embed_pdf_images(
    storage: RagStorage,
    doc_id: str,
    images: list[ImageMeta],
) -> dict[str, list[float]]:
    """Return ``image_id`` → CLIP vision vector for on-disk images."""
    if not image_embedding_enabled() or not images:
        return {}
    paths: list[Path] = []
    ids: list[str] = []
    for img in images:
        path = storage.image_file_path(doc_id, img)
        if path.is_file():
            paths.append(path)
            ids.append(img.image_id)
    if not paths:
        return {}
    try:
        vectors = embed_image_paths(paths)
    except Exception as exc:  # noqa: BLE001 - visual embed is optional enrichment
        logger.warning("CLIP image embedding failed doc_id=%s: %s", doc_id, exc)
        return {}
    return dict(zip(ids, vectors, strict=True))


def _reuse_ready_document(
    *,
    existing: DocumentMeta,
    storage: RagStorage,
    qdrant: QdrantClient,
    collection_name: str,
    source_url: str | None,
    reprocess_figures: bool,
) -> dict[str, Any]:
    """Return the duplicate-skip payload, optionally refreshing figures."""
    reused = {
        "status": "exists",
        "doc_id": existing.doc_id,
        "filename": existing.filename,
        "chunks_indexed": existing.chunk_count,
        "sha256": existing.sha256,
        "reused": True,
    }
    if source_url:
        reused["source_url"] = source_url
    needs_figures = (
        reprocess_figures or existing.figure_index_version < FIGURE_INDEX_VERSION
    )
    if needs_figures and _is_pdf_filename(existing.filename) and figure_index_enabled():
        try:
            result = reindex_figures_for_doc(
                storage=storage,
                qdrant=qdrant,
                collection_name=collection_name,
                doc_id=existing.doc_id,
                force=reprocess_figures,
            )
            reused["figures_reindexed"] = result.get("figures_reindexed", 0)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Figure reindex on duplicate failed doc_id=%s: %s",
                existing.doc_id,
                exc,
            )
    logger.info(
        "Ingest reused existing doc_id=%s filename=%s chunks=%s",
        existing.doc_id,
        existing.filename,
        existing.chunk_count,
    )
    return reused


def _embed_texts(
    embed_inputs: list[str], embed_fn: EmbedFn | None
) -> list[list[float]]:
    """Embed ingest texts with the injected fn or batched ingest backend."""
    if not embed_inputs:
        return []
    if embed_fn is not None:
        return [embed_fn(text) for text in embed_inputs]
    return get_ingest_embeddings(embed_inputs)


def _ingest_inline(
    *,
    storage: RagStorage,
    qdrant: QdrantClient,
    collection_name: str,
    filename: str,
    source_path: Path,
    digest: str,
    doc_id: str,
    embed_fn: EmbedFn | None = None,
    source_url: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run extract/figures/embed/upsert/verify from an on-disk file.

    The document stays ``indexing`` until every phase succeeds. Failures
    filter-delete points by ``doc_id`` (never ``delete_collection``) and set
    ``status=failed``.
    """
    verification_fields, truncated = merge_ingest_metadata(
        metadata, apply_verification_defaults=True
    )
    chunk_fields = chunk_payload_fields(verification_fields)
    figure_fields = figure_extra_from_document(verification_fields)
    logger.info(
        "Ingesting filename=%s path=%s source_url=%s doc_id=%s",
        filename,
        source_path,
        source_url,
        doc_id,
    )
    original = storage.save_original_from_path(doc_id, filename, source_path)
    try:
        fulltext, chunks = process_document_path(filename, original)
        mime = guess_mime(filename)
        skip_page_xrefs: set[tuple[int, int]] = set()
        figures_indexed = 0
        images: list[ImageMeta] = []
        meta = storage.write_processed(
            doc_id=doc_id,
            filename=filename,
            mime=mime,
            sha256=digest,
            fulltext=fulltext,
            chunks=chunks,
            images=images,
            status=INGEST_INDEXING_STATUS,
        )
        meta.extra = {**meta.extra, **verification_fields}
        storage.write_meta(meta)

        if _is_pdf_filename(filename) and figure_index_enabled():
            figures_indexed, skip_page_xrefs = index_pdf_figures(
                storage=storage,
                qdrant=qdrant,
                collection_name=collection_name,
                doc_id=doc_id,
                parent_document=filename,
                doc_sha256=digest,
                pdf=original,
                chunks=chunks,
                preserve_existing=False,
                document_provenance=verification_fields,
            )
        if _is_pdf_filename(filename):
            images = _process_pdf_images(
                storage=storage,
                doc_id=doc_id,
                pdf_path=original,
                skip_page_xrefs=skip_page_xrefs,
            )
            meta.images = images
            storage.write_meta(meta)
        if figures_indexed:
            meta.figure_index_version = FIGURE_INDEX_VERSION
            meta.figures_count = figures_indexed
            meta.figures_status = "done"
            storage.write_meta(meta)

        texts = [str(chunk["text"]) for chunk in chunks]
        image_summaries: list[tuple[ImageMeta, str]] = []
        for img in images:
            if img.ocr_text:
                image_summaries.append(
                    (img, build_content_summary(img.page_number, img.ocr_text))
                )

        embed_inputs = texts + [summary for _, summary in image_summaries]
        vectors = _embed_texts(embed_inputs, embed_fn)
        chunk_vectors = vectors[: len(texts)]
        image_text_vectors = vectors[len(texts) :]
        visual_vectors = _embed_pdf_images(storage, doc_id, images)

        points: list[PointStruct] = []
        for chunk, text, vector in zip(chunks, texts, chunk_vectors, strict=True):
            page_number = int(chunk.get("page", 0))
            points.append(
                PointStruct(
                    id=stable_point_id(doc_id, int(chunk["index"])),
                    vector=build_named_vector(text_vector=vector),
                    payload=build_chunk_payload(
                        doc_id=doc_id,
                        parent_document=filename,
                        page_number=page_number,
                        doc_sha256=digest,
                        text=text,
                        chunk_index=int(chunk["index"]),
                        source_url=source_url,
                        extra_payload=chunk_fields,
                    ),
                )
            )

        indexed_images = 0
        for (img, summary), text_vector in zip(
            image_summaries, image_text_vectors, strict=True
        ):
            img_prov = inherit_provenance_for_extracted(
                verification_fields,
                image_sha256=img.sha256,
                content_type="image",
                modifications="extracted from PDF",
            )
            points.append(
                _image_point(
                    doc_id=doc_id,
                    filename=filename,
                    img=img,
                    summary=summary,
                    extra_payload={**figure_fields, **img_prov},
                    text_vector=text_vector,
                    image_vector=visual_vectors.get(img.image_id),
                )
            )
            indexed_images += 1

        ocr_image_ids = {img.image_id for img, _ in image_summaries}
        for img in images:
            if img.image_id in ocr_image_ids:
                continue
            image_vector = visual_vectors.get(img.image_id)
            if image_vector is None:
                continue
            img_prov = inherit_provenance_for_extracted(
                verification_fields,
                image_sha256=img.sha256,
                content_type="image",
                modifications="extracted from PDF",
            )
            points.append(
                _image_point(
                    doc_id=doc_id,
                    filename=filename,
                    img=img,
                    summary=build_content_summary(img.page_number, img.ocr_text or ""),
                    extra_payload={**figure_fields, **img_prov},
                    image_vector=image_vector,
                )
            )
            indexed_images += 1

        if points:
            upsert_points_batched(
                qdrant,
                collection_name=collection_name,
                points=points,
                wait=True,
            )
        write_verification_payload(
            qdrant,
            collection_name=collection_name,
            doc_id=doc_id,
            fields=verification_fields,
        )
    except Exception as exc:
        logger.exception(
            "Ingest failed doc_id=%s; dropping partial points",
            doc_id,
        )
        mark_ingest_failed(
            storage,
            qdrant,
            collection_name=collection_name,
            doc_id=doc_id,
            filename=filename,
            sha256=digest,
            reason=str(exc),
        )
        raise

    meta.status = INGEST_READY_STATUS
    storage.write_meta(meta)
    result = {
        "status": "Success",
        "doc_id": meta.doc_id,
        "filename": meta.filename,
        "chunks_indexed": meta.chunk_count,
        "images_indexed": indexed_images,
        "images_extracted": len(images),
        "figures_indexed": figures_indexed,
        "figure_index_version": meta.figure_index_version,
        "sha256": meta.sha256,
        "reused": False,
        "truncated": truncated,
    }
    if source_url:
        result["source_url"] = source_url
    logger.info(
        "Ingest complete doc_id=%s filename=%s chunks_indexed=%s images_indexed=%s",
        meta.doc_id,
        meta.filename,
        meta.chunk_count,
        indexed_images,
    )
    return result


def ingest_job_inline(job: Mapping[str, Any]) -> dict[str, Any]:
    """Run an ingest job in this process (worker entry; no ingest slot)."""
    storage = RagStorage(str(job["rag_data_root"]))
    storage.ensure_layout()
    collection_name = str(job.get("collection_name") or "client_domain_knowledge")
    qdrant = open_qdrant(storage.qdrant_dir, collection_name=collection_name)
    try:
        return _ingest_inline(
            storage=storage,
            qdrant=qdrant,
            collection_name=collection_name,
            filename=str(job["filename"]),
            source_path=Path(str(job["source_path"])),
            digest=str(job["sha256"]),
            doc_id=str(job["doc_id"]),
            source_url=job.get("source_url"),
            metadata=job.get("metadata"),
        )
    finally:
        try:
            qdrant.close()
        except Exception:  # noqa: BLE001 - worker is exiting
            logger.debug("Worker Qdrant close failed", exc_info=True)


def _prepare_ingest(
    *,
    storage: RagStorage,
    filename: str,
    digest: str,
    skip_duplicate: bool,
) -> tuple[str, DocumentMeta | None]:
    """Validate filename and return ``(doc_id, existing_non_ready_or_none)``."""
    if not filename:
        raise ValueError("filename is required")
    if not is_supported_filename(filename):
        raise ValueError(
            "Only PDF, TXT, Markdown, JSON, and GeoJSON files are supported."
        )
    existing = storage.find_by_sha256(digest) if skip_duplicate else None
    if existing is not None and existing.status != INGEST_READY_STATUS:
        return existing.doc_id, existing
    if existing is not None:
        return existing.doc_id, existing
    return str(uuid.uuid4()), None


def ingest_path(
    *,
    storage: RagStorage,
    qdrant: QdrantClient,
    collection_name: str,
    filename: str,
    path: str | Path,
    embed_fn: EmbedFn | None = None,
    skip_duplicate: bool = True,
    source_url: str | None = None,
    reprocess_figures: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist, process, and index a document already on disk.

    Holds the process-wide ingest slot (``RAG_INGEST_CONCURRENCY``). PDFs are
    opened from ``path`` (no full-file ``read_bytes()``).
    """
    source = Path(path)
    with ingest_slot():
        digest = content_sha256_path(source)
        doc_id, existing = _prepare_ingest(
            storage=storage,
            filename=filename,
            digest=digest,
            skip_duplicate=skip_duplicate,
        )
        if existing is not None and existing.status == INGEST_READY_STATUS:
            return _reuse_ready_document(
                existing=existing,
                storage=storage,
                qdrant=qdrant,
                collection_name=collection_name,
                source_url=source_url,
                reprocess_figures=reprocess_figures,
            )
        if existing is not None:
            drop_partial_points(
                qdrant,
                collection_name=collection_name,
                doc_id=doc_id,
            )
        mode = resolve_ingest_worker_mode()
        if mode == INGEST_WORKER_SUBPROCESS and embed_fn is not None:
            logger.warning(
                "RAG_INGEST_WORKER=subprocess cannot use an in-process embed_fn; "
                "running inline"
            )
            mode = "inline"
        if mode == INGEST_WORKER_SUBPROCESS:
            job = {
                "rag_data_root": str(storage.root),
                "collection_name": collection_name,
                "filename": filename,
                "source_path": str(source),
                "sha256": digest,
                "doc_id": doc_id,
                "source_url": source_url,
                "metadata": dict(metadata) if metadata else None,
            }
            try:
                return run_ingest_worker_process(job)
            except IngestWorkerError as exc:
                mark_ingest_failed(
                    storage,
                    qdrant,
                    collection_name=collection_name,
                    doc_id=doc_id,
                    filename=filename,
                    sha256=digest,
                    reason=str(exc),
                )
                raise
        return _ingest_inline(
            storage=storage,
            qdrant=qdrant,
            collection_name=collection_name,
            filename=filename,
            source_path=source,
            digest=digest,
            doc_id=doc_id,
            embed_fn=embed_fn,
            source_url=source_url,
            metadata=metadata,
        )


def ingest_bytes(
    *,
    storage: RagStorage,
    qdrant: QdrantClient,
    collection_name: str,
    filename: str,
    data: bytes,
    embed_fn: EmbedFn | None = None,
    skip_duplicate: bool = True,
    source_url: str | None = None,
    reprocess_figures: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist, process, and index a document from raw bytes.

    Bytes are written to a temporary file and ingested via ``ingest_path`` so
    PDF parsers open a path. HTTP uploads should stream to disk and call
    ``ingest_path`` directly.
    """
    suffix = Path(filename).suffix or ".bin"
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(handle.name)
    try:
        handle.write(data)
        handle.close()
        return ingest_path(
            storage=storage,
            qdrant=qdrant,
            collection_name=collection_name,
            filename=filename,
            path=tmp_path,
            embed_fn=embed_fn,
            skip_duplicate=skip_duplicate,
            source_url=source_url,
            reprocess_figures=reprocess_figures,
            metadata=metadata,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def meta_to_public(meta: DocumentMeta) -> dict[str, Any]:
    """Shape document metadata for HTTP/MCP responses."""
    return meta.to_dict()
