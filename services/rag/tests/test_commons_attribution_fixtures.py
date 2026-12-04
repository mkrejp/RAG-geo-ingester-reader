"""Shared attribution fixtures (byte-identical with TrailsAssemblage PR #74)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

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


def _load_cases() -> dict[str, Any]:
    """Load shared JSON cases."""
    return cast(dict[str, Any], json.loads(_FIXTURE_PATH.read_text(encoding="utf-8")))


_CASES = _load_cases()
_MARKDOWN_CASES: list[dict[str, Any]] = _CASES["markdown"]
_AUTHOR_CASES: list[dict[str, Any]] = _CASES["author"]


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
    _MARKDOWN_CASES,
    ids=[str(c["id"]) for c in _MARKDOWN_CASES],
)
def test_fixture_markdown_parses_like_trails(case: dict[str, Any]) -> None:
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
    _AUTHOR_CASES,
    ids=[str(i) for i in range(len(_AUTHOR_CASES))],
)
def test_fixture_author_normalization(case: dict[str, Any]) -> None:
    """All 19 author normalization cases match Trails #74."""
    assert normalize_author(str(case.get("input") or "")) == case["author"]
