"""Shared attribution fixtures (byte-identical with TrailsAssemblage PR #74)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag.storage import DocumentMeta
from rag.trails_commons_images import (
    extract_commons_images,
    normalize_author,
    parse_commons_from_markdown,
)

_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "commons_attribution_cases.json"
)


def _load_cases() -> dict[str, object]:
    """Load shared JSON cases."""
    return json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _meta() -> DocumentMeta:
    """Minimal meta for ``extract_commons_images`` (metadata not used for parsing)."""
    return DocumentMeta(
        doc_id="fixture-doc",
        filename="fixture.md",
        mime="text/markdown",
        sha256="x",
        uploaded_at="2026-01-01T00:00:00+00:00",
        chunk_count=1,
        status="ready",
        original_path="/tmp/o",
        fulltext_path="/tmp/f",
        chunks_path="/tmp/c",
    )


@pytest.mark.parametrize(
    "case",
    _load_cases()["markdown"],
    ids=[str(c["id"]) for c in _load_cases()["markdown"]],
)
def test_fixture_markdown_parses_like_trails(case: dict[str, object]) -> None:
    """All 20 markdown cases match Trails #74 licence/author/public semantics."""
    markdown = str(case["markdown"])
    ref = parse_commons_from_markdown(markdown)
    assert ref is not None
    assert ref.filename == case["commons_file"]
    assert ref.license == case["license"]
    assert ref.attribution == case["author"]
    images = extract_commons_images(_meta(), markdown=markdown)
    if case["public"]:
        assert len(images) == 1
        assert images[0]["commons_file"] == case["commons_file"]
        assert images[0]["license"] == case["license"]
        assert images[0]["author"] == case["author"]
    else:
        assert images == []


@pytest.mark.parametrize(
    "case",
    _load_cases()["author"],
    ids=[str(i) for i in range(len(_load_cases()["author"]))],
)
def test_fixture_author_normalization(case: dict[str, object]) -> None:
    """All 19 author normalization cases match Trails #74."""
    assert normalize_author(str(case.get("input") or "")) == case["author"]
