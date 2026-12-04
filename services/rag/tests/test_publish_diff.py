"""Tests for incremental publish file diffs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rag.publish.apply import apply_file_release
from rag.publish.diff import (
    FIGURES_CONTENT_FINGERPRINT_KEY,
    FIGURES_METADATA_FINGERPRINT_KEY,
    build_file_diff,
    catalog_fingerprint,
    document_catalog_fingerprint,
    document_content_fingerprint,
    summarize_diff,
)
from rag.publish.manifest import FileChange
from rag.storage import DocumentMeta, RagStorage

_LEGACY_FINGERPRINT_META_KEYS = (
    "filename",
    "doc_status",
    "superseded_by",
    "supersedes",
    "correction_note",
    "verification_status",
    "reliability",
    "source_key",
    "source_axis",
    "verification_checks",
    "evidence_source_type",
    "tags",
)
_LEGACY_TOP_LEVEL_KEYS = ("lat", "lon", "geo_refined", "geo_refined_history")


def _canonical_digest(payload: object) -> str:
    """Return SHA-256 of canonical JSON used by catalog fingerprints."""
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _legacy_catalog_fingerprint(meta: DocumentMeta) -> str:
    """Reproduce the pre-fix catalog fingerprint (narrow extra whitelist)."""
    extra = meta.extra if isinstance(meta.extra, Mapping) else {}
    payload: dict[str, Any] = {
        "sha256": str(meta.sha256 or ""),
        "filename": str(meta.filename or ""),
    }
    for key in _LEGACY_TOP_LEVEL_KEYS:
        value = getattr(meta, key, None)
        if key == "geo_refined_history":
            if value:
                payload[key] = value
        elif value is not None:
            payload[key] = value
    for key in _LEGACY_FINGERPRINT_META_KEYS:
        if key in {"sha256", "filename"}:
            continue
        if key in extra:
            payload[key] = extra[key]
    return _canonical_digest(payload)


def _legacy_content_fingerprint(meta: DocumentMeta) -> str:
    """Reproduce the pre-fix content fingerprint (sha256 only)."""
    return _canonical_digest({"sha256": str(meta.sha256 or "")})


def _seed_plain_doc(
    storage: RagStorage,
    doc_id: str,
    *,
    extra: dict[str, Any] | None = None,
) -> DocumentMeta:
    """Write a ready text document and return its metadata."""
    storage.save_original(doc_id, "n.txt", b"note")
    storage.write_processed(
        doc_id=doc_id,
        filename="n.txt",
        mime="text/plain",
        sha256="note-sha",
        fulltext="note",
        chunks=[{"index": 0, "page": 0, "text": "note"}],
        images=[],
        status="ready",
    )
    meta = storage.read_meta(doc_id)
    assert meta is not None
    if extra:
        meta.extra.update(extra)
        storage.write_meta(meta)
        loaded = storage.read_meta(doc_id)
        assert loaded is not None
        return loaded
    return meta


def test_baseline_then_incremental_diff(tmp_path: Path) -> None:
    """Empty reader catalog yields baseline; second pass only changed docs."""
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_a = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    doc_b = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
    storage.save_original(doc_a, "a.txt", b"alpha")
    storage.write_processed(
        doc_id=doc_a,
        filename="a.txt",
        mime="text/plain",
        sha256="aaa",
        fulltext="alpha",
        chunks=[{"index": 0, "page": 0, "text": "alpha"}],
        images=[],
        status="ready",
    )

    baseline = build_file_diff(storage, parent_release_id=None, reader_catalog=None)
    assert baseline.full_baseline is True
    assert doc_a in baseline.catalog_doc_ids_upserted
    assert any(
        f.path == "index.json" or f.path.startswith("originals/")
        for f in baseline.files_added
    )
    summary = summarize_diff(baseline)
    assert summary["files_added"] >= 1

    writer_fp = catalog_fingerprint(storage)
    # Reader already has doc-a at same fingerprint → empty upsert set.
    empty = build_file_diff(
        storage,
        parent_release_id=baseline.release_id,
        reader_catalog=writer_fp,
    )
    assert empty.full_baseline is False
    assert empty.catalog_doc_ids_upserted == []
    assert empty.catalog_doc_ids_deleted == []
    # V2: catalog parity must not list index.json (or any file) as a change.
    assert empty.files_added == []
    assert empty.files_deleted == []
    assert summarize_diff(empty)["files_added"] == 0
    assert summarize_diff(empty)["bytes_added"] == 0

    storage.save_original(doc_b, "b.txt", b"beta")
    storage.write_processed(
        doc_id=doc_b,
        filename="b.txt",
        mime="text/plain",
        sha256="bbb",
        fulltext="beta",
        chunks=[{"index": 0, "page": 0, "text": "beta"}],
        images=[],
        status="ready",
    )

    delta = build_file_diff(
        storage,
        parent_release_id=baseline.release_id,
        reader_catalog={doc_a: writer_fp[doc_a]},
    )
    assert delta.catalog_doc_ids_upserted == [doc_b]
    assert all((f.doc_id == doc_b) or f.path == "index.json" for f in delta.files_added)


def test_v2_catalog_parity_excludes_index_json(tmp_path: Path) -> None:
    """V2 regression: parity with index.json on disk must yield an empty diff.

    Incremental ``build_file_diff`` used to always append ``index.json``, so
    ``files_added=1`` / ``bytes_added>0`` even when catalogs matched — which
    made a no-change cron open a new release.
    """
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_id = "dddddddd-dddd-dddd-dddd-dddddddddddd"
    storage.save_original(doc_id, "d.txt", b"delta")
    storage.write_processed(
        doc_id=doc_id,
        filename="d.txt",
        mime="text/plain",
        sha256="ddd",
        fulltext="delta",
        chunks=[{"index": 0, "page": 0, "text": "delta"}],
        images=[],
        status="ready",
    )
    assert (root / "index.json").is_file()
    reader_fp = catalog_fingerprint(storage)

    parity = build_file_diff(
        storage,
        parent_release_id="rel-parity",
        reader_catalog=reader_fp,
    )
    assert parity.full_baseline is False
    assert parity.catalog_doc_ids_upserted == []
    assert parity.catalog_doc_ids_deleted == []
    assert parity.files_added == []
    assert parity.files_deleted == []
    assert not any(f.path == "index.json" for f in parity.files_added)
    summary = summarize_diff(parity)
    assert summary["files_added"] == 0
    assert summary["bytes_added"] == 0
    assert summary["docs_upserted"] == 0
    assert summary["docs_deleted"] == 0


def test_metadata_only_change_produces_catalog_diff(tmp_path: Path) -> None:
    """Reliability / lifecycle edits change the composite fingerprint."""
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_id = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    storage.save_original(doc_id, "c.txt", b"content")
    storage.write_processed(
        doc_id=doc_id,
        filename="c.txt",
        mime="text/plain",
        sha256="ccc",
        fulltext="content",
        chunks=[{"index": 0, "page": 0, "text": "content"}],
        images=[],
        status="ready",
    )
    meta = storage.read_meta(doc_id)
    assert meta is not None
    before = document_catalog_fingerprint(meta)
    reader_fp = {doc_id: before}

    empty = build_file_diff(storage, parent_release_id="r0", reader_catalog=reader_fp)
    assert empty.catalog_doc_ids_upserted == []

    meta.extra["reliability"] = 3
    storage.write_meta(meta)
    updated = storage.read_meta(doc_id)
    assert updated is not None
    after = document_catalog_fingerprint(updated)
    assert after != before

    delta = build_file_diff(storage, parent_release_id="r0", reader_catalog=reader_fp)
    assert delta.catalog_doc_ids_upserted == [doc_id]
    assert any(f.path.startswith(f"processed/{doc_id}/") for f in delta.files_added)


def test_tag_only_change_produces_catalog_diff(tmp_path: Path) -> None:
    """Tags live in catalog extra and must change the composite fingerprint."""
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_id = "11111111-1111-1111-1111-111111111111"
    storage.save_original(doc_id, "t.txt", b"tagged")
    storage.write_processed(
        doc_id=doc_id,
        filename="t.txt",
        mime="text/plain",
        sha256="tag-sha",
        fulltext="tagged",
        chunks=[{"index": 0, "page": 0, "text": "tagged"}],
        images=[],
        status="ready",
    )
    meta = storage.read_meta(doc_id)
    assert meta is not None
    reader_fp = {doc_id: document_catalog_fingerprint(meta)}

    meta.extra["tags"] = ["secese"]
    storage.write_meta(meta)
    delta = build_file_diff(storage, parent_release_id="r0", reader_catalog=reader_fp)
    assert delta.catalog_doc_ids_upserted == [doc_id]


def test_geo_refined_change_produces_catalog_diff(tmp_path: Path) -> None:
    """``geo_refined`` on meta.json is included in the catalog fingerprint."""
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_id = "22222222-2222-2222-2222-222222222222"
    storage.save_original(doc_id, "g.txt", b"geo")
    storage.write_processed(
        doc_id=doc_id,
        filename="g.txt",
        mime="text/plain",
        sha256="geo-sha",
        fulltext="geo",
        chunks=[{"index": 0, "page": 0, "text": "geo"}],
        images=[],
        status="ready",
    )
    meta = storage.read_meta(doc_id)
    assert meta is not None
    reader_fp = {doc_id: document_catalog_fingerprint(meta)}

    meta.geo_refined = {
        "lat": 50.08,
        "lon": 14.42,
        "precision": "building",
        "status": "refined",
        "confidence_level": "high",
        "needs_refinement": False,
        "verified": True,
    }
    storage.write_meta(meta)
    delta = build_file_diff(storage, parent_release_id="r0", reader_catalog=reader_fp)
    assert delta.catalog_doc_ids_upserted == [doc_id]


def test_metadata_only_when_reader_content_matches(tmp_path: Path) -> None:
    """Same content digest → metadata_only list (no originals in file diff)."""
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_id = "33333333-3333-3333-3333-333333333333"
    storage.save_original(doc_id, "m.txt", b"meta")
    storage.write_processed(
        doc_id=doc_id,
        filename="m.txt",
        mime="text/plain",
        sha256="meta-sha",
        fulltext="meta",
        chunks=[{"index": 0, "page": 0, "text": "meta"}],
        images=[],
        status="ready",
    )
    meta = storage.read_meta(doc_id)
    assert meta is not None
    reader_fp = {doc_id: document_catalog_fingerprint(meta)}
    reader_content = {doc_id: document_content_fingerprint(meta)}

    meta.extra["reliability"] = 2
    storage.write_meta(meta)

    delta = build_file_diff(
        storage,
        parent_release_id="r0",
        reader_catalog=reader_fp,
        reader_content_catalog=reader_content,
    )
    assert doc_id in delta.catalog_doc_ids_metadata_only
    paths = {change.path for change in delta.files_added}
    assert f"processed/{doc_id}/meta.json" in paths
    assert not any(p.startswith(f"originals/{doc_id}") for p in paths)


def test_unchanged_doc_produces_empty_diff(tmp_path: Path) -> None:
    """Identical catalog fingerprint must not open a release diff."""
    root = tmp_path / "rag"
    storage = RagStorage(str(root))
    storage.ensure_layout()
    doc_id = "44444444-4444-4444-4444-444444444444"
    storage.save_original(doc_id, "u.txt", b"same")
    storage.write_processed(
        doc_id=doc_id,
        filename="u.txt",
        mime="text/plain",
        sha256="same-sha",
        fulltext="same",
        chunks=[{"index": 0, "page": 0, "text": "same"}],
        images=[],
        status="ready",
    )
    meta = storage.read_meta(doc_id)
    assert meta is not None
    meta.extra["tags"] = ["praha"]
    storage.write_meta(meta)
    fp = catalog_fingerprint(storage)
    empty = build_file_diff(storage, parent_release_id="r0", reader_catalog=fp)
    assert empty.catalog_doc_ids_upserted == []
    assert empty.files_added == []


def test_source_url_changes_catalog_not_content_fingerprint(tmp_path: Path) -> None:
    """Provenance fields must open a metadata-only catalog diff."""
    storage = RagStorage(str(tmp_path / "rag"))
    storage.ensure_layout()
    doc_id = "55555555-5555-5555-5555-555555555555"
    meta = _seed_plain_doc(
        storage,
        doc_id,
        extra={"reliability": 1, "verification_status": "nejiste"},
    )
    catalog_before = document_catalog_fingerprint(meta)
    content_before = document_content_fingerprint(meta)
    reader_fp = {doc_id: catalog_before}
    reader_content = {doc_id: content_before}

    meta.extra["source_url"] = "https://example.test/source"
    meta.extra["license_id"] = "CC-BY-4.0"
    storage.write_meta(meta)
    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert document_catalog_fingerprint(updated) != catalog_before
    assert document_content_fingerprint(updated) == content_before

    delta = build_file_diff(
        storage,
        parent_release_id="r0",
        reader_catalog=reader_fp,
        reader_content_catalog=reader_content,
    )
    assert delta.catalog_doc_ids_upserted == [doc_id]
    assert delta.catalog_doc_ids_metadata_only == [doc_id]


def test_patch_extra_key_changes_catalog_fingerprint(tmp_path: Path) -> None:
    """Custom PATCH /documents extra keys must change the catalog fingerprint."""
    storage = RagStorage(str(tmp_path / "rag"))
    storage.ensure_layout()
    doc_id = "66666666-6666-6666-6666-666666666666"
    meta = _seed_plain_doc(storage, doc_id)
    before = document_catalog_fingerprint(meta)
    content_before = document_content_fingerprint(meta)
    meta.extra["akon_id"] = "AK110_057"
    storage.write_meta(meta)
    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert document_catalog_fingerprint(updated) != before
    assert document_content_fingerprint(updated) == content_before


def test_figures_metadata_fingerprint_is_catalog_only(tmp_path: Path) -> None:
    """Per-figure metadata digest must not change the content fingerprint."""
    storage = RagStorage(str(tmp_path / "rag"))
    storage.ensure_layout()
    doc_id = "77777777-7777-7777-7777-777777777777"
    meta = _seed_plain_doc(storage, doc_id)
    catalog_before = document_catalog_fingerprint(meta)
    content_before = document_content_fingerprint(meta)
    meta.extra[FIGURES_METADATA_FINGERPRINT_KEY] = "abc123"
    storage.write_meta(meta)
    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert document_catalog_fingerprint(updated) != catalog_before
    assert document_content_fingerprint(updated) == content_before
    delta = build_file_diff(
        storage,
        parent_release_id="r0",
        reader_catalog={doc_id: catalog_before},
        reader_content_catalog={doc_id: content_before},
    )
    assert delta.catalog_doc_ids_metadata_only == [doc_id]


def test_figures_content_fingerprint_triggers_full_upsert(tmp_path: Path) -> None:
    """Figure reindex digest must change content fingerprint (full upsert)."""
    storage = RagStorage(str(tmp_path / "rag"))
    storage.ensure_layout()
    doc_id = "88888888-8888-8888-8888-888888888888"
    meta = _seed_plain_doc(storage, doc_id)
    catalog_before = document_catalog_fingerprint(meta)
    content_before = document_content_fingerprint(meta)
    meta.extra[FIGURES_CONTENT_FINGERPRINT_KEY] = "fig-points-1"
    storage.write_meta(meta)
    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert document_catalog_fingerprint(updated) != catalog_before
    assert document_content_fingerprint(updated) != content_before
    delta = build_file_diff(
        storage,
        parent_release_id="r0",
        reader_catalog={doc_id: catalog_before},
        reader_content_catalog={doc_id: content_before},
    )
    assert delta.catalog_doc_ids_upserted == [doc_id]
    assert delta.catalog_doc_ids_metadata_only == []


def test_untouched_docs_keep_legacy_fingerprints(tmp_path: Path) -> None:
    """Docs without new optional extra keys must not drift from the old digest."""
    storage = RagStorage(str(tmp_path / "rag"))
    storage.ensure_layout()
    empty_id = "99999999-9999-9999-9999-999999999999"
    default_id = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    tagged_id = "bbbbbbbb-cccc-dddd-eeee-ffffffffffff"
    empty_meta = _seed_plain_doc(storage, empty_id)
    default_meta = _seed_plain_doc(
        storage,
        default_id,
        extra={"reliability": 1, "verification_status": "nejiste"},
    )
    tagged_meta = _seed_plain_doc(storage, tagged_id, extra={"tags": ["praha"]})
    for meta in (empty_meta, default_meta, tagged_meta):
        assert document_catalog_fingerprint(meta) == _legacy_catalog_fingerprint(meta)
        assert document_content_fingerprint(meta) == _legacy_content_fingerprint(meta)
        assert FIGURES_METADATA_FINGERPRINT_KEY not in meta.extra
        assert FIGURES_CONTENT_FINGERPRINT_KEY not in meta.extra


def test_ingest_error_extra_does_not_change_catalog_fingerprint(
    tmp_path: Path,
) -> None:
    """Transient ingest_error extra must not open a catalog diff."""
    storage = RagStorage(str(tmp_path / "rag"))
    storage.ensure_layout()
    doc_id = "cccccccc-dddd-eeee-ffff-000000000000"
    meta = _seed_plain_doc(storage, doc_id)
    before = document_catalog_fingerprint(meta)
    meta.extra["ingest_error"] = "worker crashed"
    storage.write_meta(meta)
    updated = storage.read_meta(doc_id)
    assert updated is not None
    assert document_catalog_fingerprint(updated) == before


def test_apply_file_release_copies_blobs(tmp_path: Path) -> None:
    """Apply copies staged blobs and writes release.json."""
    rag_root = tmp_path / "reader"
    blob_root = tmp_path / "blobs"
    (blob_root / "originals" / "x").mkdir(parents=True)
    payload = b"hello"
    (blob_root / "originals" / "x" / "f.txt").write_bytes(payload)

    from rag.publish.manifest import ReleaseManifest, new_release_id
    from rag.storage import utc_now_iso

    manifest = ReleaseManifest(
        release_id=new_release_id(),
        parent_release_id=None,
        created_at=utc_now_iso(),
        files_added=[
            FileChange(
                path="originals/x/f.txt",
                sha256="unused",
                size=len(payload),
                doc_id="x",
            )
        ],
        full_baseline=True,
    )
    state = apply_file_release(rag_root, manifest=manifest, blob_root=blob_root)
    assert state["release_id"] == manifest.release_id
    assert (rag_root / "originals" / "x" / "f.txt").read_bytes() == payload
    assert (rag_root / "release.json").is_file()
