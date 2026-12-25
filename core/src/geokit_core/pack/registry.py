"""Registry of the packs one deployment serves: lazy load, cache, reload on change."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

from geokit_core.pack.loader import MANIFEST_FILE, Pack, load_pack, pack_files


class UnknownPackError(KeyError):
    """The slug is not a pack this registry serves."""


def _fingerprint(root: Path) -> tuple[int, int, int]:
    """Cheap change detector: file count, total size, newest mtime."""
    files = pack_files(root)
    stats = [f.stat() for f in files]
    return (
        len(files),
        sum(s.st_size for s in stats),
        max((s.st_mtime_ns for s in stats), default=0),
    )


class PackRegistry:
    """Serves packs from ``packs_dir``. Thread-safe; loads a pack on first use.

    ``enabled`` limits the registry to those slugs (from ``packs.yaml``); ``None``
    serves every folder that has a ``domain.yaml``.
    """

    def __init__(self, packs_dir: Path | str, *, enabled: Iterable[str] | None = None):
        self.packs_dir = Path(packs_dir)
        self._enabled = frozenset(enabled) if enabled is not None else None
        self._cache: dict[str, tuple[tuple[int, int, int], Pack]] = {}
        self._lock = threading.Lock()

    def slugs(self) -> list[str]:
        """Return the slugs of registered packs."""
        if not self.packs_dir.is_dir():
            return []
        found = sorted(
            p.name for p in self.packs_dir.iterdir() if p.is_dir() and (p / MANIFEST_FILE).is_file()
        )
        if self._enabled is None:
            return found
        return [s for s in found if s in self._enabled]

    def __contains__(self, slug: object) -> bool:
        return isinstance(slug, str) and slug in self.slugs()

    def get(self, slug: str) -> Pack:
        """Return the pack, loading it or reloading it if its files changed."""
        if slug not in self:
            raise UnknownPackError(slug)
        root = self.packs_dir / slug
        fp = _fingerprint(root)
        with self._lock:
            cached = self._cache.get(slug)
            if cached and cached[0] == fp:
                return cached[1]
            pack = load_pack(root, expected_slug=slug)
            self._cache[slug] = (fp, pack)
            return pack

    def clear(self) -> None:
        """Forget all loaded packs."""
        with self._lock:
            self._cache.clear()
