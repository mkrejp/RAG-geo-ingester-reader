"""Read qdrant-client local-mode SQLite storage without loading it into RAM.

Opening a local-mode store through the official client constructor
pickle-loads every row of ``points`` into RAM (ops dry-run OOM at 8 GiB).
This module streams ``collection/<name>/storage.sqlite`` with ``SELECT`` +
``fetchmany``, decodes one local-mode pickle blob at a time, and never
constructs a local-mode client.
"""

from __future__ import annotations

import builtins
import io
import json
import pickle
import sqlite3
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from rag.publish.qdrant_sync import serialize_point_record
from rag.qdrant_backend import is_placeholder_image_vector
from rag.vectorstore import IMAGE_VECTOR_NAME

LOCAL_STORAGE_FILE_NAME = "storage.sqlite"
LOCAL_META_FILENAME = "meta.json"
DEFAULT_SQLITE_BATCH_SIZE = 256

_SAFE_BUILTIN_NAMES: frozenset[str] = frozenset(
    {
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
        "type",
    }
)
_ALLOWED_EXACT: frozenset[tuple[str, str]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("copyreg", "_reconstructor"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("uuid", "UUID"),
    }
)
_ALLOWED_MODULE_PREFIXES: tuple[str, ...] = (
    "qdrant_client.http.models",
    "numpy",
)


class LocalModeUnpicklingError(pickle.UnpicklingError):
    """Raised when a local-mode point blob is not a safe PointStruct pickle."""


class _LocalModeUnpickler(pickle.Unpickler):
    """Allow only qdrant-client local-mode point globals (no ``os.system``)."""

    def find_class(self, module: str, name: str) -> Any:
        """Resolve a pickle GLOBAL if it is on the local-mode allow-list."""
        if module == "builtins":
            if name in _SAFE_BUILTIN_NAMES:
                return getattr(builtins, name)
            raise LocalModeUnpicklingError(f"refused pickle builtin {module}.{name}")
        if (module, name) in _ALLOWED_EXACT:
            return super().find_class(module, name)
        if any(
            module == prefix or module.startswith(f"{prefix}.")
            for prefix in _ALLOWED_MODULE_PREFIXES
        ):
            if name.startswith("_") and name not in {"_reconstruct"}:
                raise LocalModeUnpicklingError(f"refused pickle global {module}.{name}")
            return super().find_class(module, name)
        raise LocalModeUnpicklingError(f"refused pickle global {module}.{name}")


def loads_local_mode_point(blob: bytes) -> Any:
    """Decode one ``points.point`` BLOB written by qdrant-client local mode."""
    if not blob:
        raise LocalModeUnpicklingError("empty local-mode point blob")
    try:
        loaded = _LocalModeUnpickler(io.BytesIO(blob)).load()
    except pickle.UnpicklingError:
        raise
    except Exception as exc:  # noqa: BLE001 — surface any decode failure
        raise LocalModeUnpicklingError(
            f"local-mode point pickle failed: {exc}"
        ) from exc
    if not hasattr(loaded, "id"):
        raise LocalModeUnpicklingError(
            f"local-mode blob decoded to {type(loaded)!r}, not a point"
        )
    return loaded


def list_embedded_collections(store_root: Path) -> list[str]:
    """Return collection names from ``meta.json``, else ``collection/*/``."""
    meta_path = store_root / LOCAL_META_FILENAME
    if meta_path.is_file():
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        collections = raw.get("collections") if isinstance(raw, Mapping) else None
        if isinstance(collections, Mapping) and collections:
            return [str(name) for name in collections]
    base = store_root / "collection"
    if not base.is_dir():
        return []
    names = [
        path.name
        for path in sorted(base.iterdir())
        if path.is_dir() and (path / LOCAL_STORAGE_FILE_NAME).is_file()
    ]
    return names


def embedded_collection_sqlite(store_root: Path, collection_name: str) -> Path:
    """Return ``store/collection/<name>/storage.sqlite``; reject path escape."""
    name = str(collection_name).strip()
    if not name or name.startswith("/") or ".." in Path(name).parts:
        raise ValueError(f"invalid collection name: {collection_name!r}")
    base = (store_root / "collection").resolve()
    sqlite_path = (base / name / LOCAL_STORAGE_FILE_NAME).resolve()
    try:
        sqlite_path.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"collection path escapes store: {collection_name!r}") from exc
    return sqlite_path


def connect_local_sqlite(sqlite_path: Path) -> sqlite3.Connection:
    """Open a local-mode ``storage.sqlite`` read-only."""
    resolved = sqlite_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"local-mode sqlite missing: {resolved}")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def count_embedded_collection_points(store_root: Path, collection_name: str) -> int:
    """Return ``COUNT(*)`` from ``points`` without reading BLOBs."""
    sqlite_path = embedded_collection_sqlite(store_root, collection_name)
    if not sqlite_path.is_file():
        return 0
    with connect_local_sqlite(sqlite_path) as conn:
        try:
            row = conn.execute("SELECT COUNT(*) FROM points").fetchone()
        except sqlite3.DatabaseError:
            return 0
    return int(row[0] if row else 0)


def _drop_placeholder_image_vector(record: dict[str, Any]) -> dict[str, Any]:
    """Omit dummy ``ones(512)`` ``image_vector``; never invent a replacement."""
    raw = record.get("vector")
    if not isinstance(raw, dict) or IMAGE_VECTOR_NAME not in raw:
        return record
    if not is_placeholder_image_vector(raw.get(IMAGE_VECTOR_NAME)):
        return record
    vector = dict(raw)
    vector.pop(IMAGE_VECTOR_NAME, None)
    out = dict(record)
    out["vector"] = vector
    return out


def iter_embedded_collection_records(
    store_root: Path,
    collection_name: str,
    *,
    batch_size: int = DEFAULT_SQLITE_BATCH_SIZE,
) -> Iterator[dict[str, Any]]:
    """Yield serialized points from one collection; memory is O(``batch_size``)."""
    sqlite_path = embedded_collection_sqlite(store_root, collection_name)
    if not sqlite_path.is_file():
        return
    chunk = max(1, int(batch_size))
    with connect_local_sqlite(sqlite_path) as conn:
        cursor = conn.execute("SELECT id, point FROM points ORDER BY rowid DESC")
        try:
            while True:
                rows = cursor.fetchmany(chunk)
                if not rows:
                    break
                for _key, blob in rows:
                    point = loads_local_mode_point(blob)
                    record = serialize_point_record(collection_name, point)
                    yield _drop_placeholder_image_vector(record)
        finally:
            cursor.close()
