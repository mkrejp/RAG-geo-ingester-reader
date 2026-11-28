"""Tests for Wikimedia Commons extraction on Trails forward payloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.storage import DocumentMeta
from rag.trails_commons_images import (
    AUTHOR_ATTRIBUTION_MAX_LEN,
    commons_file_page_url,
    extract_commons_images,
    has_licensed_commons_image,
    is_brno_layer_object_candidate,
    normalize_attribution,
    normalize_commons_filename,
    parse_commons_from_markdown,
)
from rag.trails_layer_objects import (
    PR_STAV_BUDOVA,
    build_layer_object_ops,
    object_fingerprint,
)
from tests.fixtures.commons_secese_samples import (
    CSWIKI_NOISE,
    QA_EXPECTED,
    SECESE_STAVBA_MARKDOWN,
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
    doc_id: str,
    filename: str,
    extra: dict[str, object] | None = None,
) -> DocumentMeta:
    """Minimal building meta for commons gate tests."""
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


def test_normalize_parentheses_in_filename() -> None:
    """Parentheses and ``.jpg`` stay intact (Trails ``normalize_commons_filename``)."""
    raw = "Půlpecen, Vila Löw-Beer (1).jpg"
    assert normalize_commons_filename(raw) == "Půlpecen,_Vila_Löw-Beer_(1).jpg"
    url = "https://commons.wikimedia.org/wiki/File:" "Půlpecen,_Vila_Löw-Beer_(1).jpg"
    assert normalize_commons_filename(url) == "Půlpecen,_Vila_Löw-Beer_(1).jpg"


@pytest.mark.parametrize("stem", list(QA_EXPECTED))
def test_qa_doc_matches_trails_backfill(tmp_path: Path, stem: str) -> None:
    """Four secese stavba docs match Trails #73 ``object_images_sync`` output."""
    markdown = SECESE_STAVBA_MARKDOWN[stem]
    meta = _doc_meta(
        tmp_path,
        doc_id=stem,
        filename=f"{stem}.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    images = extract_commons_images(meta, markdown=markdown)
    assert len(images) == 1
    assert images[0] == QA_EXPECTED[stem]


def test_cswiki_summary_does_not_steal_licence(tmp_path: Path) -> None:
    """Licence comes from ``Autor / licence:``, not unrelated CC text in summary."""
    stem = "secese_stavba_Q20851803"
    markdown = SECESE_STAVBA_MARKDOWN[stem] + CSWIKI_NOISE
    meta = _doc_meta(tmp_path, doc_id=stem, filename=f"{stem}.md")
    row = extract_commons_images(meta, markdown=markdown)[0]
    assert row["license"] == "Public domain"
    assert row["author"] == "Jana Batelková"


def test_missing_licence_line_omits_image(tmp_path: Path) -> None:
    """No ``Autor / licence`` (or fallback) → no forward row."""
    markdown = (
        "## Obrázek\n"
        "- Commons: Praha.jpg\n"
        "- URL: https://commons.wikimedia.org/wiki/File:Praha.jpg\n"
    )
    meta = _doc_meta(tmp_path, doc_id="doc-x", filename="x.md")
    assert extract_commons_images(meta, markdown=markdown) == []


def test_build_ops_includes_images_and_fingerprint(tmp_path: Path) -> None:
    """Secese building ops carry ``images`` and fingerprint reflects them."""
    stem = "secese_stavba_Q12039406"
    markdown = SECESE_STAVBA_MARKDOWN[stem]
    meta = _doc_meta(
        tmp_path,
        doc_id=stem,
        filename=f"{stem}.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    upserts = [
        op
        for op in ops
        if op["op"] == "upsert" and op["pr_stav_nazev"] == PR_STAV_BUDOVA
    ]
    assert len(upserts) == 1
    assert upserts[0]["images"] == [QA_EXPECTED[stem]]
    assert upserts[0]["fingerprint"] == object_fingerprint(upserts[0])


def test_fingerprint_changes_when_images_added(tmp_path: Path) -> None:
    """Adding Commons images must change fingerprint so acks refresh."""
    stem = "doc-secese"
    meta = _doc_meta(
        tmp_path,
        doc_id=stem,
        filename="secese.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    plain = build_layer_object_ops(meta, previously_acked={}, markdown="text only")
    rich = build_layer_object_ops(
        meta,
        previously_acked={},
        markdown=SECESE_STAVBA_MARKDOWN["secese_stavba_Q11863302"],
    )
    fp_plain = next(op["fingerprint"] for op in plain if op["op"] == "upsert")
    fp_rich = next(op["fingerprint"] for op in rich if op["op"] == "upsert")
    assert fp_plain != fp_rich


def test_brno_gate_off_without_secese(tmp_path: Path) -> None:
    """Default: Brno + Commons without secese tag does not upsert."""
    markdown = SECESE_STAVBA_MARKDOWN["secese_stavba_Q11863302"]
    meta = _doc_meta(
        tmp_path,
        doc_id="BRNO-Palackeho-832",
        filename="BRNO-Palackeho-832 Semilasso.md",
        extra={"tags": ["funkcionalismus"], "doc_status": "active"},
    )
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    assert not any(op["op"] == "upsert" for op in ops)


def test_brno_gate_on_forwards_commons_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opt-in gate forwards Brno docs with geo + licensed Commons image."""
    monkeypatch.setenv("TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE", "1")
    markdown = SECESE_STAVBA_MARKDOWN["secese_stavba_Q11863302"]
    meta = _doc_meta(
        tmp_path,
        doc_id="BRNO-Palackeho-832",
        filename="BRNO-Palackeho-832 Semilasso.md",
        extra={"tags": [], "doc_status": "active"},
    )
    assert is_brno_layer_object_candidate(meta)
    assert has_licensed_commons_image(meta, markdown=markdown)
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=markdown)
    upserts = [op for op in ops if op["op"] == "upsert"]
    assert len(upserts) == 1
    assert upserts[0]["images"][0]["commons_file"] == "Praha_dům_u_Vejvodů_1.jpg"


def test_separate_author_and_licence_lines() -> None:
    """Fallback ``- Autor:`` / ``- Licence:`` lines (Trails parity)."""
    markdown = "- Commons: Test_File.jpg\n" "- Autor: Eva Nová\n" "- Licence: CC0 1.0\n"
    ref = parse_commons_from_markdown(markdown)
    assert ref is not None
    assert ref.filename == "Test_File.jpg"
    assert ref.attribution == "Eva Nová"
    assert ref.license == "CC0 1.0"
    assert commons_file_page_url(ref.filename) == ref.page_url


@pytest.mark.parametrize(
    ("raw", "expected_author"),
    [
        ("User:ŠJů", "ŠJů"),
        ("cs:User:Pernak", "Pernak"),
        ("en:User:Example", "Example"),
        ("[[cs:User:Foo|Bar Baz]]", "Bar Baz"),
        ("''Miloslav Rejha''", "Miloslav Rejha"),
    ],
)
def test_normalize_attribution_prefixes(raw: str, expected_author: str) -> None:
    """Shared attribution rules (Trails ``commons_ref`` parity)."""
    assert normalize_attribution(raw) == expected_author


def test_normalize_attribution_truncates_long_credit() -> None:
    """Long NGO / boilerplate credits cap at 80 chars with ellipsis."""
    long_ngo = (
        "Společnost pro ochranu historické architektury v České republice "
        "a zahraničí zapsaná u městského soudu v Praze pod spisovou značkou "
        "12345 delší než osmdesát znaků"
    )
    out = normalize_attribution(f"User:{long_ngo}")
    assert out is not None
    assert len(out) <= AUTHOR_ATTRIBUTION_MAX_LEN + 1
    assert out.endswith("…")
    rejha = (
        "Miloslav Rejha, fotoarchiv Národního památkového ústavu, "
        "půjčeno pro výzkumné a vzdělávací účely bez komerčního využití "
        "podle smlouvy uzavřené v roce 1998 a doplněné v roce 2005"
    )
    short = normalize_attribution(rejha)
    assert short is not None
    assert short.endswith("…")
    assert "Miloslav Rejha" in short


def test_wrapped_licence_continuation_line() -> None:
    """CC BY-SA on the next line under ``Autor / licence:`` is included."""
    markdown = (
        "- Commons: Example.jpg\n"
        "- Autor / licence: cs:User:Pernak\n"
        "  CC BY-SA 4.0\n"
        "- GPS: 50.0, 14.0\n"
    )
    ref = parse_commons_from_markdown(markdown)
    assert ref is not None
    assert ref.license == "CC BY-SA 4.0"
    assert ref.attribution == "Pernak"


def test_wrapped_licence_slash_then_continuation() -> None:
    """Licence continuation after an author slash fragment."""
    markdown = (
        "- Commons: Example.jpg\n" "- Autor / licence: VitVit /\n" "  CC BY-SA 4.0\n"
    )
    ref = parse_commons_from_markdown(markdown)
    assert ref is not None
    assert ref.license == "CC BY-SA 4.0"
    assert ref.attribution == "VitVit"


def test_continuation_does_not_absorb_next_bullet(tmp_path: Path) -> None:
    """Next ``-`` bullet ends the wrap; licence may still come from ``- Licence:``."""
    markdown = (
        "- Commons: Example.jpg\n"
        "- Autor / licence: Someone\n"
        "- Licence: CC BY-SA 4.0\n"
    )
    meta = _doc_meta(tmp_path, doc_id="doc-x", filename="x.md")
    images = extract_commons_images(meta, markdown=markdown)
    assert images[0]["license"] == "CC BY-SA 4.0"
    assert images[0]["author"] == "Someone"


def test_fingerprint_changes_when_author_normalized(tmp_path: Path) -> None:
    """Normalised author/licence in ``images[]`` refreshes forward fingerprint."""
    wrapped = (
        "- Commons: Example.jpg\n" "- Autor / licence: User:ŠJů\n" "  Public domain\n"
    )
    meta = _doc_meta(
        tmp_path,
        doc_id="doc-secese",
        filename="secese.md",
        extra={"tags": ["secese"], "doc_status": "active"},
    )
    ops = build_layer_object_ops(meta, previously_acked={}, markdown=wrapped)
    upsert = next(op for op in ops if op["op"] == "upsert")
    assert upsert["images"][0]["author"] == "ŠJů"
    body = dict(upsert)
    body["images"] = [
        {**body["images"][0], "author": "User:ŠJů", "license": None},
    ]
    assert object_fingerprint(upsert) != object_fingerprint(body)
