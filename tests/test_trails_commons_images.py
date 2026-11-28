"""Tests for Wikimedia Commons extraction on Trails forward payloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.storage import DocumentMeta
from rag.trails_commons_images import (
    extract_commons_images,
    has_licensed_commons_image,
    is_brno_layer_object_candidate,
)
from rag.trails_layer_objects import (
    PR_STAV_BUDOVA,
    build_layer_object_ops,
    object_fingerprint,
)


def _geo() -> dict[str, object]:
    """Qualifying building ``geo_refined``."""
    return {
        "lat": 49.195,
        "lon": 16.608,
        "precision": "building",
        "precision_m": 12.0,
        "confidence": 0.92,
        "confidence_level": "high",
        "status": "overeno",
        "needs_refinement": False,
        "verified": True,
        "sources": [{"type": "manual"}],
    }


def _doc_meta(
    tmp_path: Path,
    *,
    doc_id: str = "BRNO-Palackeho-832",
    filename: str = "BRNO-Palackeho-832 Semilasso.md",
    extra: dict[str, object] | None = None,
) -> DocumentMeta:
    """Minimal building meta for Brno commons gate tests."""
    return DocumentMeta(
        doc_id=doc_id,
        filename=filename,
        mime="text/markdown",
        sha256="abc",
        uploaded_at="2026-01-01T00:00:00+00:00",
        chunk_count=1,
        status="ready",
        original_path=str(tmp_path / "original.md"),
        fulltext_path=str(tmp_path / "fulltext.txt"),
        chunks_path=str(tmp_path / "chunks.json"),
        images=[],
        geo_refined=_geo(),
        extra=dict(extra or {}),
    )


def test_extract_commons_from_markdown_with_license(tmp_path: Path) -> None:
    """Markdown File: link plus CC line yields one ``images[]`` entry."""
    markdown = (
        "Semilasso, Palackého.\n\n"
        "![divadlo](https://commons.wikimedia.org/wiki/File:"
        "Pardubice%2C%20V%C3%BDchodo%C4%8Desk%C3%A9%20divadlo%20Pardubice.jpg)\n\n"
        "Licence: CC BY-SA 4.0\nAuthor: Jan Novák\n"
    )
    meta = _doc_meta(tmp_path)
    images = extract_commons_images(meta, markdown=markdown)
    assert len(images) == 1
    row = images[0]
    assert row["commons_file"].startswith("Pardubice")
    assert row["source_url"].startswith("https://commons.wikimedia.org/wiki/File:")
    assert row["license"] == "CC BY-SA 4.0"
    assert row["author"] == "Jan Novák"
    assert row["license_url"] == "https://creativecommons.org/licenses/by-sa/4.0/"


def test_extract_skips_without_license(tmp_path: Path) -> None:
    """Commons link without licence metadata is not forwarded."""
    markdown = "See File:Some_Building.jpg for illustration."
    meta = _doc_meta(tmp_path)
    assert extract_commons_images(meta, markdown=markdown) == []


def test_extract_uses_extra_source_url(tmp_path: Path) -> None:
    """``source_url`` + ``license_id`` on meta.extra are enough without markdown."""
    meta = _doc_meta(
        tmp_path,
        extra={
            "source_url": "https://commons.wikimedia.org/wiki/File:Brno_Test.jpg",
            "license_id": "CC-BY-SA-4.0",
            "author": "Foto Místní",
        },
    )
    images = extract_commons_images(meta, markdown=None)
    assert len(images) == 1
    assert images[0]["commons_file"] == "Brno_Test.jpg"
    assert images[0]["license"] == "CC BY-SA 4.0"


def test_build_ops_includes_images_and_fingerprint(tmp_path: Path) -> None:
    """Secese building ops carry ``images`` and fingerprint reflects them."""
    markdown = (
        "[photo](https://commons.wikimedia.org/wiki/File:Facade.jpg)\n"
        "CC BY-SA 4.0 — Karel Dvořák\n"
    )
    meta = _doc_meta(
        tmp_path,
        doc_id="doc-secese",
        filename="secese-house.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    upserts = [
        op
        for op in ops
        if op["op"] == "upsert" and op["pr_stav_nazev"] == PR_STAV_BUDOVA
    ]
    assert len(upserts) == 1
    assert "images" in upserts[0]
    assert upserts[0]["images"][0]["commons_file"] == "Facade.jpg"
    assert upserts[0]["fingerprint"] == object_fingerprint(upserts[0])


def test_build_ops_no_images_field_without_commons(tmp_path: Path) -> None:
    """Plain docs without Commons references omit ``images``."""
    meta = _doc_meta(
        tmp_path,
        doc_id="doc-secese",
        filename="secese-plain.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    ops = build_layer_object_ops(meta, previously_acked={}, markdown="No photos here.")
    upserts = [op for op in ops if op["op"] == "upsert"]
    assert upserts
    assert "images" not in upserts[0]


def test_fingerprint_changes_when_images_added(tmp_path: Path) -> None:
    """Adding Commons images must change fingerprint so acks refresh."""
    meta = _doc_meta(
        tmp_path,
        doc_id="doc-secese",
        filename="secese.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    plain = build_layer_object_ops(meta, previously_acked={}, markdown="text only")
    rich = build_layer_object_ops(
        meta,
        previously_acked={},
        markdown="File:Change.jpg\nCC BY 4.0\nAuthor: X\n",
    )
    fp_plain = next(op["fingerprint"] for op in plain if op["op"] == "upsert")
    fp_rich = next(op["fingerprint"] for op in rich if op["op"] == "upsert")
    assert fp_plain != fp_rich


def test_brno_gate_off_without_secese(tmp_path: Path) -> None:
    """Default: Brno + Commons without secese tag does not upsert."""
    markdown = "File:Semilasso.jpg\nCC BY-SA 4.0\n"
    meta = _doc_meta(
        tmp_path, extra={"tags": ["funkcionalismus"], "doc_status": "active"}
    )
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    assert not any(op["op"] == "upsert" for op in ops)


def test_brno_gate_on_forwards_commons_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opt-in gate forwards Brno docs with geo + licensed Commons image."""
    monkeypatch.setenv("TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE", "1")
    markdown = "File:Semilasso.jpg\nAuthor: Eva\nCC BY-SA 4.0\n"
    meta = _doc_meta(tmp_path, extra={"tags": [], "doc_status": "active"})
    assert is_brno_layer_object_candidate(meta)
    assert has_licensed_commons_image(meta, markdown=markdown)
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    upserts = [op for op in ops if op["op"] == "upsert"]
    assert len(upserts) == 1
    assert upserts[0]["images"][0]["commons_file"] == "Semilasso.jpg"


def test_brno_gate_on_still_requires_geo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Brno gate does not bypass geo qualification."""
    monkeypatch.setenv("TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE", "1")
    markdown = "File:Semilasso.jpg\nCC BY-SA 4.0\n"
    meta = _doc_meta(tmp_path, extra={"doc_status": "active"})
    meta.geo_refined = dict(_geo(), confidence=0.4)
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    assert not any(op["op"] == "upsert" for op in ops)
