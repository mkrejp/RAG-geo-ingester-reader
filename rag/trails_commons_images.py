"""Extract Wikimedia Commons images from RAG markdown (Trails ``commons_ref`` parity).

Parsing and normalization mirror ``src/trails_assemblage/services/commons_ref.py``
(TrailsAssemblage PR #74, commit ``7aa995e``) so forward payload fields match the
importer backfill byte-for-byte.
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
_AUTHOR_LICENCE_RE = re.compile(
    r"^\s*[-*]\s*Autor\s*/\s*licen[cs]e:[ \t]*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_START_RE = re.compile(r"^(?:[-*]\s|#)")
_BULLET_PREFIX_RE = re.compile(r"^[-*]\s+")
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
_LICENCE_TOKEN_RE = re.compile(
    r"(?<![\w-])(?:CC0|CC[\s-]*BY|PD-|PD(?![\w-])|public\s+domain|volné\s+dílo|GFDL)",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]*>")
_WIKI_LINK_LABEL_RE = re.compile(r"\[\[[^\]|]*\|([^\]]*)\]\]")
_WIKI_LINK_RE = re.compile(r"\[\[:?([^\]]*)\]\]")
_EXT_LINK_LABEL_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+\s+([^\]]*)\]")
_EXT_LINK_RE = re.compile(r"\[(?:https?:)?//[^\s\]]+\]")
_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
_BOLD_ITALIC_RE = re.compile(r"'{2,}")
_USER_PREFIX_RE = re.compile(
    r"^:?(?:[a-z]{2,3}(?:-[a-z]{2,8})?:)?User:\s*",
    re.IGNORECASE,
)
AUTHOR_MAX_CHARS = 80
_IMAGE_EXT_RE = re.compile(
    r"\.(?:jpe?g|png|webp|gif|tif{1,2}|svg)$",
    re.IGNORECASE,
)

# Backwards-compatible alias for older tests/docs.
AUTHOR_ATTRIBUTION_MAX_LEN = AUTHOR_MAX_CHARS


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
    """NFC-normalize, collapse whitespace runs to one space, strip."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def strip_wiki_markup(text: str | None) -> str:
    """Drop HTML tags, templates and bold/italic; keep wiki/external link labels."""
    out = text or ""
    out = _HTML_TAG_RE.sub(" ", out)
    out = _TEMPLATE_RE.sub("", out)
    out = _WIKI_LINK_LABEL_RE.sub(r"\1", out)
    out = _WIKI_LINK_RE.sub(r"\1", out)
    out = _EXT_LINK_LABEL_RE.sub(r"\1", out)
    out = _EXT_LINK_RE.sub("", out)
    out = _BOLD_ITALIC_RE.sub("", out)
    return _collapse_ws(out)


def normalize_author(raw: str | None) -> str | None:
    """Return a display credit: no markup, no ``[lang:]User:`` prefix, max 80 characters."""
    text = strip_wiki_markup(raw)
    while True:
        stripped = _USER_PREFIX_RE.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    text = text.strip(" ,;")
    if len(text) > AUTHOR_MAX_CHARS:
        head = text[: AUTHOR_MAX_CHARS - 1]
        if (
            text[AUTHOR_MAX_CHARS - 1] != " "
            and head.rfind(" ") >= AUTHOR_MAX_CHARS // 2
        ):
            head = head[: head.rindex(" ")]
        text = head.rstrip(" ,;:-–—/(") + "…"
    return text or None


normalize_attribution = normalize_author


def normalize_licence(raw: str | None) -> str | None:
    """Return a licence label without markup, collapsed whitespace, no trailing ``.,;``."""
    text = strip_wiki_markup(raw).rstrip(" .,;")
    return text or None


def attribution_block(body: str | None) -> str | None:
    """Return the ``- Autor / licence:`` value joined with its continuation lines."""
    text = body or ""
    match = _AUTHOR_LICENCE_RE.search(text)
    if match is None:
        return None
    parts = [match.group(1)]
    for line in text[match.end() :].split("\n")[1:]:
        if not line.strip():
            break
        if not line[0].isspace() and _ITEM_START_RE.match(line):
            break
        parts.append(_BULLET_PREFIX_RE.sub("", line.strip()))
    joined = _collapse_ws(" ".join(parts))
    return joined or None


def split_author_licence(raw: str | None) -> tuple[str | None, str | None]:
    """Split raw ``Autor / licence`` block into author and licence (not normalized)."""
    text = _collapse_ws(raw or "")
    if not text:
        return None, None
    if " / " in text:
        author, licence = text.rsplit(" / ", 1)
        return author.strip() or None, licence.strip() or None
    if "/" in text:
        author, licence = text.rsplit("/", 1)
        if looks_like_licence(licence):
            return author.strip() or None, licence.strip()
    token = _LICENCE_TOKEN_RE.search(text)
    if token is None:
        return text, None
    if token.start() == 0:
        return None, text
    author = text[: token.start()].rstrip(" ,;:-–—")
    licence = text[token.start() :].strip()
    if author.endswith("(") and licence.endswith(")") and "(" not in licence:
        author = author[:-1].rstrip(" ,;:-–—")
        licence = licence[:-1].rstrip()
    return author or None, licence or None


def looks_like_licence(text: str | None) -> bool:
    """True when ``text`` reads as a licence (CC BY-SA 4.0, CC0, PD, …), not an author."""
    return bool(text and _LICENCE_TEXT_RE.match(text.strip()))


def licence_allows_forward(licence: str | None) -> bool:
    """Fail-closed forward gate (matches Trails ``public`` fixture semantics)."""
    if not licence:
        return False
    if licence.strip().casefold() == "copyright":
        return False
    return True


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
    del filename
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
    author, licence = split_author_licence(attribution_block(body))
    if licence is None:
        licence_match = _LICENCE_ONLY_RE.search(body)
        if licence_match:
            licence = licence_match.group(1)
    if author is None:
        only_author = _AUTHOR_ONLY_RE.search(body)
        if only_author:
            author = only_author.group(1)
    author = normalize_author(author)
    licence = normalize_licence(licence)
    return CommonsRef(
        filename=filename_norm,
        page_url=commons_file_page_url(filename_norm),
        license=licence,
        attribution=author,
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
    """Return forwardable Commons images (licensed primary only, Trails parity)."""
    ref = parse_commons_from_markdown(markdown, filename=meta.filename)
    if ref is None or not licence_allows_forward(ref.license):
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


# Backwards-compatible names used in older tests.
_extract_autor_licence_block = attribution_block
