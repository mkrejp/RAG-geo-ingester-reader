"""Extract Wikimedia Commons images from document markdown and metadata."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from rag.storage import DocumentMeta

_COMMONS_FILE_PAGE_RE = re.compile(
    r"(?:https?://)?(?:commons\.wikimedia\.org/wiki/|"
    r"commons\.wikimedia\.org/w/index\.php\?title=)"
    r"File:([^\s\]\)\"'<>]+)",
    re.IGNORECASE,
)
_COMMONS_FILE_MARKDOWN_RE = re.compile(
    r"(?<![\w/])File:([^\s\]\)\"'<>]+)",
    re.IGNORECASE,
)
_UPLOAD_WIKIMEDIA_RE = re.compile(
    r"https?://upload\.wikimedia\.org/wikipedia/commons/[^\s\]\)\"'<>]+",
    re.IGNORECASE,
)
_LICENSE_LINE_RE = re.compile(
    r"\bCC\s*BY(?:-SA|-NC|-ND)?(?:\s+(?:SA|NC|ND))?\s*[\d.]+\b",
    re.IGNORECASE,
)
_AUTHOR_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:Author|Autor|By)\s*:\s*([^\n,;]+)",
    re.IGNORECASE | re.MULTILINE,
)

_LICENSE_ID_TO_DISPLAY: dict[str, str] = {
    "CC-BY-SA-4.0": "CC BY-SA 4.0",
    "CC-BY-4.0": "CC BY 4.0",
    "CC-BY-SA-3.0": "CC BY-SA 3.0",
    "CC-BY-3.0": "CC BY 3.0",
    "CC0-1.0": "CC0 1.0",
}


def _normalize_commons_filename(raw: str) -> str:
    """Return a decoded Commons file title (spaces preserved)."""
    text = unquote(raw.strip())
    text = text.removeprefix("File:")
    return text.strip()


def _commons_wiki_url(filename: str) -> str:
    """Return the canonical Commons File: page URL."""
    safe = filename.replace(" ", "_")
    return f"https://commons.wikimedia.org/wiki/File:{safe}"


def _license_url(license_display: str | None) -> str | None:
    """Map a human licence string to a canonical URL when known."""
    if not license_display:
        return None
    folded = license_display.upper().replace(" ", "")
    if folded == "CCBY-SA4.0" or license_display == "CC BY-SA 4.0":
        return "https://creativecommons.org/licenses/by-sa/4.0/"
    if folded == "CCBY4.0" or license_display == "CC BY 4.0":
        return "https://creativecommons.org/licenses/by/4.0/"
    if folded == "CCBY-SA3.0" or license_display == "CC BY-SA 3.0":
        return "https://creativecommons.org/licenses/by-sa/3.0/"
    if folded == "CCBY3.0" or license_display == "CC BY 3.0":
        return "https://creativecommons.org/licenses/by/3.0/"
    if license_display.startswith("CC0"):
        return "https://creativecommons.org/publicdomain/zero/1.0/"
    return None


def _license_from_extra(extra: Mapping[str, Any] | None) -> str | None:
    """Read licence text from document ``extra`` provenance keys."""
    if not isinstance(extra, Mapping):
        return None
    license_id = str(extra.get("license_id") or "").strip()
    if license_id in _LICENSE_ID_TO_DISPLAY:
        return _LICENSE_ID_TO_DISPLAY[license_id]
    for key in ("license", "licence"):
        value = extra.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _license_from_text(text: str) -> str | None:
    """Find the first CC-style licence mention in ``text``."""
    if not text:
        return None
    match = _LICENSE_LINE_RE.search(text)
    if not match:
        return None
    raw = match.group(0)
    collapsed = re.sub(r"\s+", " ", raw.strip())
    collapsed = re.sub(r"(?i)CC\s+BY\s+SA", "CC BY-SA", collapsed)
    collapsed = re.sub(r"(?i)CC\s+BY\s+NC", "CC BY-NC", collapsed)
    collapsed = re.sub(r"(?i)CC\s+BY\s+ND", "CC BY-ND", collapsed)
    return collapsed


def _author_from_extra(extra: Mapping[str, Any] | None) -> str | None:
    """Return author from provenance metadata when present."""
    if not isinstance(extra, Mapping):
        return None
    for key in ("author", "creator", "photographer"):
        value = extra.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    attribution = str(extra.get("attribution_text") or "").strip()
    if attribution and "," in attribution:
        head = attribution.split(",", 1)[0].strip()
        if head and not head.upper().startswith("CC"):
            return head
    return None


def _author_from_text(text: str) -> str | None:
    """Parse ``Author:`` / ``Autor:`` lines from markdown."""
    if not text:
        return None
    match = _AUTHOR_LABEL_RE.search(text)
    if match:
        return match.group(1).strip()
    return None


def _upload_path_to_filename(url: str) -> str | None:
    """Derive a Commons filename from an ``upload.wikimedia.org`` URL."""
    path = urlparse(url).path
    if not path:
        return None
    name = Path(path).name
    if not name or "." not in name:
        return None
    return _normalize_commons_filename(name)


def _discover_filenames(*text_blobs: str | None) -> list[str]:
    """Collect unique Commons file names from markdown / metadata strings."""
    seen: set[str] = set()
    ordered: list[str] = []
    for blob in text_blobs:
        if not blob:
            continue
        for match in _COMMONS_FILE_PAGE_RE.finditer(blob):
            filename = _normalize_commons_filename(match.group(1))
            key = filename.casefold()
            if filename and key not in seen:
                seen.add(key)
                ordered.append(filename)
        for match in _COMMONS_FILE_MARKDOWN_RE.finditer(blob):
            filename = _normalize_commons_filename(match.group(1))
            key = filename.casefold()
            if filename and key not in seen:
                seen.add(key)
                ordered.append(filename)
        for match in _UPLOAD_WIKIMEDIA_RE.finditer(blob):
            upload_name = _upload_path_to_filename(match.group(0))
            if not upload_name:
                continue
            key = upload_name.casefold()
            if key not in seen:
                seen.add(key)
                ordered.append(upload_name)
    return ordered


def _meta_blob(meta: DocumentMeta) -> str:
    """Serialize selected metadata fields for link discovery."""
    extra = meta.extra if isinstance(meta.extra, dict) else {}
    parts: list[str] = []
    for key in (
        "source_url",
        "attribution_text",
        "title",
        "caption",
        "description",
    ):
        value = extra.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    root = meta.to_dict()
    for key in ("source_url", "attribution_text", "title"):
        value = root.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n".join(parts)


def extract_commons_images(
    meta: DocumentMeta,
    *,
    markdown: str | None = None,
) -> list[dict[str, Any]]:
    """Return forwardable Commons images (licensed entries only).

    Each item matches the Trails ``images[]`` contract:
    ``commons_file``, ``source_url``, ``license``, ``author``, ``license_url``.
    Images without a licence are omitted (Trails would not display them).
    """
    extra = meta.extra if isinstance(meta.extra, dict) else {}
    meta_text = _meta_blob(meta)
    combined = "\n".join(part for part in (markdown, meta_text) if part)
    filenames = _discover_filenames(markdown, meta_text)
    if not filenames:
        return []

    license_val = _license_from_extra(extra) or _license_from_text(combined)
    author_val = _author_from_extra(extra) or _author_from_text(combined)
    license_url = _license_url(license_val)

    out: list[dict[str, Any]] = []
    for filename in filenames:
        entry: dict[str, Any] = {
            "commons_file": filename,
            "source_url": _commons_wiki_url(filename),
            "license": license_val,
            "author": author_val,
            "license_url": license_url,
        }
        if not license_val:
            continue
        out.append(entry)
    return out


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
