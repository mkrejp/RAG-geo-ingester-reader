"""Extract Wikimedia Commons images from RAG markdown (Trails ``commons_ref`` parity).

Parsing and normalization intentionally mirror
``src/trails_assemblage/services/commons_ref.py`` on TrailsAssemblage PR #73 so
``commons_file``, ``license``, and ``author`` match the importer backfill.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, unquote, urlparse

from rag.storage import DocumentMeta

COMMONS_FILE_PAGE_PREFIX = "https://commons.wikimedia.org/wiki/File:"

_COMMONS_LINE_RE = re.compile(
    r"^\s*[-*]\s*Commons:\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_FILE_URL_RE = re.compile(
    r"https?://commons\.wikimedia\.org/wiki/File:([^\s\]\|<>]+)",
    re.IGNORECASE,
)
_FILE_WIKI_RE = re.compile(r"\[\[(?:File|Soubor):([^\]|]+)", re.IGNORECASE)
_AUTHOR_LICENCE_LINE_RE = re.compile(
    r"^\s*[-*]\s*Autor\s*/\s*licen[cs]e:\s*(.*)\s*$",
    re.IGNORECASE,
)
_BULLET_LINE_RE = re.compile(r"^\s*[-*]\s+")
_LICENCE_ONLY_RE = re.compile(
    r"^\s*[-*]\s*Licen[cs]e:\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_AUTHOR_ONLY_RE = re.compile(
    r"^\s*[-*]\s*(?:Autor|Author):\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_LICENCE_TEXT_RE = re.compile(
    r"^(?:CC0\b|CC[\s-]*BY\b|PD\b|PD-|public\s+domain|volné\s+dílo|GFDL\b)",
    re.IGNORECASE,
)
_CC_LICENCE_RE = re.compile(
    r"^CC[\s-]*BY((?:[\s-]*(?:SA|NC|ND))*)[\s-]*(\d(?:\.\d)?)\s*$",
    re.IGNORECASE,
)
_IMAGE_EXT_RE = re.compile(
    r"\.(?:jpe?g|png|webp|gif|tif{1,2}|svg)$",
    re.IGNORECASE,
)
_USER_PREFIX_RE = re.compile(r"^(?:[a-z]{2,3}:)?User:", re.IGNORECASE)
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]+\|)?([^\]]+)\]\]")
_WIKI_EMPH_RE = re.compile(r"''+|''")
_LICENCE_TAIL_RE = re.compile(
    r"\s+(CC0(?:\s+1\.0)?|"
    r"CC[\s-]*BY(?:[\s-]*(?:SA|NC|ND))*(?:[\s-]*\d(?:\.\d)?)?|"
    r"Public\s+domain|PD(?:-\S+)?|volné\s+dílo)\s*$",
    re.IGNORECASE,
)
AUTHOR_ATTRIBUTION_MAX_LEN = 80


@dataclass(frozen=True, slots=True)
class CommonsRef:
    """A Commons file reference aligned with Trails ``CommonsRef``."""

    filename: str
    page_url: str
    license: str | None = None
    attribution: str | None = None


def normalize_commons_filename(value: str) -> str | None:
    """Return a Commons File: basename, or None when the value is not a file."""
    raw = unicodedata.normalize("NFC", unquote((value or "").strip()))
    if not raw:
        return None
    raw = raw.replace("\\", "/")
    raw = raw.rsplit("/", 1)[-1]
    lowered = raw.casefold()
    for prefix in ("file:", "soubor:"):
        if lowered.startswith(prefix):
            raw = raw[len(prefix) :].lstrip()
            lowered = raw.casefold()
    raw = raw.replace("_", " ").strip()
    raw = raw.replace(" ", "_")
    if not raw or ".." in raw:
        return None
    if not _IMAGE_EXT_RE.search(raw):
        return None
    return raw


def commons_file_page_url(filename: str) -> str:
    """Return the canonical Commons File: page URL."""
    return COMMONS_FILE_PAGE_PREFIX + quote(filename, safe=":(),'-")


def _collapse_ws(text: str) -> str:
    """Collapse internal whitespace to single spaces."""
    return " ".join(text.split())


def strip_wiki_markup(text: str) -> str:
    """Remove common wiki link/emphasis markup from attribution text."""
    out = _WIKI_LINK_RE.sub(r"\1", text)
    out = _WIKI_EMPH_RE.sub("", out)
    return out.strip()


def normalize_attribution(raw: str | None) -> str | None:
    """Normalise author for Trails forward (shared rules with ``commons_ref``).

    Strip ``User:`` / ``cs:User:`` / ``<lang>:User:`` prefixes, wiki markup,
    trim, and cap at :data:`AUTHOR_ATTRIBUTION_MAX_LEN` on a word boundary with ``…``.
    """
    text = (raw or "").strip()
    if not text:
        return None
    text = strip_wiki_markup(text)
    text = _USER_PREFIX_RE.sub("", text).strip()
    if not text:
        return None
    if len(text) <= AUTHOR_ATTRIBUTION_MAX_LEN:
        return text
    cut = text[:AUTHOR_ATTRIBUTION_MAX_LEN]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    trimmed = cut.rstrip()
    return f"{trimmed}…" if trimmed else text[:AUTHOR_ATTRIBUTION_MAX_LEN] + "…"


def _extract_autor_licence_block(body: str) -> str | None:
    """Read ``- Autor / licence:`` plus wrapped continuation lines."""
    lines = body.splitlines()
    for index, line in enumerate(lines):
        match = _AUTHOR_LICENCE_LINE_RE.match(line)
        if not match:
            continue
        parts = [match.group(1).rstrip()]
        cursor = index + 1
        while cursor < len(lines):
            next_line = lines[cursor]
            if not next_line.strip():
                break
            if _BULLET_LINE_RE.match(next_line):
                break
            parts.append(next_line.strip())
            cursor += 1
        return " ".join(part for part in parts if part)
    return None


def split_author_licence(raw: str | None) -> tuple[str | None, str | None]:
    """Split ``Author / CC BY-SA 4.0`` into attribution and licence."""
    text = _collapse_ws((raw or "").strip())
    if not text:
        return None, None
    if " / " in text:
        left, right = text.rsplit(" / ", 1)
        author_out = left.strip() or None
        licence_out = right.strip() or None
        return author_out, licence_out
    if "/" in text:
        author, licence = text.rsplit("/", 1)
        return (author.strip() or None, licence.strip() or None)
    tail = _LICENCE_TAIL_RE.search(text)
    if tail:
        licence_part = tail.group(1).strip()
        author_part = text[: tail.start()].strip() or None
        return author_part, licence_part
    if looks_like_licence(text):
        return None, text
    return text, None


def looks_like_licence(text: str | None) -> bool:
    """True when ``text`` reads as a licence (CC BY-SA 4.0, CC0, PD, …)."""
    return bool(text and _LICENCE_TEXT_RE.match(text.strip()))


def licence_url(licence: str | None) -> str | None:
    """Return the canonical deed URL for CC / CC0 / PD-mark licences, or None."""
    text = (licence or "").strip()
    if not text:
        return None
    folded = text.casefold()
    if folded.startswith("cc0"):
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    if folded in {"pd", "public domain", "volné dílo"} or folded.startswith("pd-"):
        return "https://creativecommons.org/publicdomain/mark/1.0/"
    match = _CC_LICENCE_RE.match(text)
    if match is None:
        return None
    modifiers = re.findall(r"SA|NC|ND", match.group(1).upper())
    version = match.group(2)
    if "." not in version:
        version = f"{version}.0"
    slug = "-".join(["by", *(part.lower() for part in modifiers)])
    return f"https://creativecommons.org/licenses/{slug}/{version}/"


def parse_commons_from_markdown(
    text: str | None,
    *,
    filename: str | None = None,
) -> CommonsRef | None:
    """Extract the first Commons file + attribution from RAG building markdown."""
    del filename  # reserved for wikidata id parity; not used in RAG forward path
    body = text or ""
    filename_norm = None
    line_match = _COMMONS_LINE_RE.search(body)
    if line_match:
        filename_norm = normalize_commons_filename(line_match.group(1))
    if filename_norm is None:
        url_match = _FILE_URL_RE.search(body)
        if url_match:
            filename_norm = normalize_commons_filename(url_match.group(1))
    if filename_norm is None:
        wiki_match = _FILE_WIKI_RE.search(body)
        if wiki_match:
            filename_norm = normalize_commons_filename(wiki_match.group(1))
    if filename_norm is None:
        return None
    author = None
    licence = None
    block = _extract_autor_licence_block(body)
    if block:
        author, licence = split_author_licence(block)
    if licence is None:
        licence_match = _LICENCE_ONLY_RE.search(body)
        if licence_match:
            licence = licence_match.group(1).strip() or None
    if author is None:
        only_author = _AUTHOR_ONLY_RE.search(body)
        if only_author:
            author = only_author.group(1).strip() or None
    author_norm = normalize_attribution(author)
    return CommonsRef(
        filename=filename_norm,
        page_url=commons_file_page_url(filename_norm),
        license=licence,
        attribution=author_norm,
    )


def _forward_image_row(ref: CommonsRef) -> dict[str, Any]:
    """Map ``CommonsRef`` to the Trails ``POST /catalog/objects`` ``images[]`` shape."""
    return {
        "commons_file": ref.filename,
        "source_url": ref.page_url,
        "license": ref.license,
        "author": ref.attribution,
        "license_url": licence_url(ref.license),
    }


def extract_commons_images(
    meta: DocumentMeta,
    *,
    markdown: str | None = None,
) -> list[dict[str, Any]]:
    """Return forwardable Commons images (licensed primary only, Trails parity).

    Uses the same primary-image rules as ``parse_commons_from_markdown``.
    Images without a licence on the ``Autor / licence:`` (or fallback) line are
    omitted (Trails would not show them).
    """
    ref = parse_commons_from_markdown(markdown, filename=meta.filename)
    if ref is None or not ref.license:
        return []
    return [_forward_image_row(ref)]


def is_brno_layer_object_candidate(meta: DocumentMeta) -> bool:
    """Return True when ``doc_id`` or ``filename`` uses the Brno ingest prefix."""
    for raw in (meta.doc_id, meta.filename):
        text = str(raw or "").strip()
        if not text:
            continue
        folded = unicodedata.normalize("NFKC", text).casefold()
        if folded.startswith(("brno-", "brno_")):
            return True
    return False


def has_licensed_commons_image(
    meta: DocumentMeta,
    *,
    markdown: str | None = None,
) -> bool:
    """Return True when at least one licensable Commons image was extracted."""
    return bool(extract_commons_images(meta, markdown=markdown))


def commons_ref_from_upload_url(url: str) -> CommonsRef | None:
    """Build a partial ref from ``upload.wikimedia.org`` (filename only; no licence)."""
    path = urlparse(url).path
    if not path:
        return None
    name = path.rsplit("/", 1)[-1]
    filename_norm = normalize_commons_filename(name)
    if filename_norm is None:
        return None
    return CommonsRef(
        filename=filename_norm,
        page_url=commons_file_page_url(filename_norm),
    )
