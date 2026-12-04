"""Pick the pack for an incoming request from its hostname or path."""

from __future__ import annotations

from collections.abc import Container, Mapping

# Path prefixes that carry the pack slug as their next segment.
PACK_PATH_PREFIXES = ("v1", "mcp", "p")


def _host_only(host: str | None) -> str:
    if not host:
        return ""
    host = host.strip().lower()
    if host.startswith("["):  # IPv6 literal
        return host.split("]", 1)[0] + "]"
    return host.split(":", 1)[0].rstrip(".")


def slug_from_path(path: str) -> str | None:
    """``/v1/topic-a/search`` -> ``topic-a``; ``/mcp/topic-a`` -> ``topic-a``; else ``None``."""
    parts = [p for p in path.split("?", 1)[0].split("/") if p]
    if len(parts) >= 2 and parts[0] in PACK_PATH_PREFIXES:
        return parts[1]
    return None


def resolve_pack(
    host: str | None,
    path: str,
    *,
    hosts: Mapping[str, str],
    known: Container[str],
) -> str | None:
    """Return the pack slug for a request, or ``None`` (caller answers 404).

    The hostname map wins. If both the hostname and the path name a pack and
    they disagree, the request is ambiguous and ``None`` is returned.
    """
    by_host = hosts.get(_host_only(host))
    by_path = slug_from_path(path)
    if by_host and by_path and by_host != by_path:
        return None
    slug = by_host or by_path
    return slug if slug and slug in known else None
