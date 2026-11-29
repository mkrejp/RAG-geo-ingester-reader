"""Qdrant client backend switch: embedded (default) or HTTP server.

``QDRANT_MODE=embedded`` keeps ``QdrantClient(path=...)`` so a merge does not
change runtime behaviour. ``QDRANT_MODE=server`` talks to a Qdrant process
bound to localhost (see ``deploy/qdrant-reader.yaml`` /
``deploy/qdrant-ingester.yaml``).

Server collections mmap vectors, HNSW, and payload (``on_disk=true``) so RSS
does not grow with the corpus. Each placement is overridable via env.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from qdrant_client import QdrantClient

from rag.image_embed import IMAGE_EMBEDDING_DIM
from rag.logging_setup import get_logger

QDRANT_MODE_EMBEDDED = "embedded"
QDRANT_MODE_SERVER = "server"
DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_QDRANT_SERVER_DIR = "/data/qdrant-server"
DEFAULT_QDRANT_TIMEOUT_SECONDS = 30
DEFAULT_QDRANT_HNSW_EF = 128
DEFAULT_WARMUP_N = 30
DEFAULT_SCAN_BATCH = 64
DEFAULT_SCAN_MAX_POINTS = 100_000
DEFAULT_PREFETCH_MAX_MB = 512
DEFAULT_MAX_SEGMENT_SIZE_KB = 204_800  # ~200 MiB
DEFAULT_MEMMAP_THRESHOLD_KB = 10_000
DEFAULT_INDEXING_THRESHOLD_KB = 10_000
DEFAULT_SEARCH_THREADS = 2
DEFAULT_SEGMENT_NUMBER = 2
DEFAULT_OPTIMIZATION_THREADS = 1
DEFAULT_UPSERT_BATCH = 128
QDRANT_SERVER_IMAGE = "qdrant/qdrant:v1.20.0"
WARMUP_VECTORS_NAME = "warmup_vectors.npy"
BACKEND_MARKER_NAME = "embedding_backend.json"
# Process-level keys verified against qdrant v1.20.0 config/config.yaml.
# There is no QDRANT__STORAGE__OPTIMIZERS__MEMMAP_THRESHOLD_KB in 1.20;
# mmap is on_disk / payload.memory plus collection OptimizersConfigDiff.
QDRANT_V20_STORAGE_ENV_KEYS: tuple[str, ...] = (
    "QDRANT__STORAGE__ON_DISK_PAYLOAD",
    "QDRANT__STORAGE__STORAGE_PATH",
    "QDRANT__STORAGE__SNAPSHOTS_PATH",
    "QDRANT__STORAGE__PAYLOAD__MEMORY",
    "QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS",
    "QDRANT__STORAGE__OPTIMIZERS__MAX_SEGMENT_SIZE_KB",
    "QDRANT__STORAGE__OPTIMIZERS__INDEXING_THRESHOLD_KB",
    "QDRANT__STORAGE__OPTIMIZERS__MAX_OPTIMIZATION_THREADS",
    "QDRANT__STORAGE__OPTIMIZERS__FLUSH_INTERVAL_SEC",
    "QDRANT__STORAGE__WAL__WAL_CAPACITY_MB",
    "QDRANT__STORAGE__HNSW_INDEX__ON_DISK",
    "QDRANT__STORAGE__COLLECTION__VECTORS__ON_DISK",
    "QDRANT__SERVICE__MAX_REQUEST_SIZE_MB",
)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

logger = get_logger("rag.qdrant_backend")


class QdrantSchemaMismatchError(RuntimeError):
    """Server-mode layout/marker mismatch; refuse rather than delete data."""


def _env_stripped(name: str, default: str = "") -> str:
    """Return a stripped environment value or ``default``."""
    raw = os.getenv(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment flag."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


def qdrant_mode() -> str:
    """Return ``embedded`` (default) or ``server``.

    Unknown values raise ``ValueError`` so a typo cannot silently change
    the storage backend.
    """
    raw = _env_stripped("QDRANT_MODE", QDRANT_MODE_EMBEDDED).lower()
    if raw in {QDRANT_MODE_EMBEDDED, "local", "path"}:
        return QDRANT_MODE_EMBEDDED
    if raw == QDRANT_MODE_SERVER:
        return QDRANT_MODE_SERVER
    raise ValueError("QDRANT_MODE must be embedded or server")


def qdrant_mode_is_server() -> bool:
    """Return whether the process uses a Qdrant HTTP/gRPC server."""
    return qdrant_mode() == QDRANT_MODE_SERVER


def resolve_qdrant_url() -> str:
    """Return the Qdrant HTTP URL (``QDRANT_URL``, default localhost:6333)."""
    return _env_stripped("QDRANT_URL", DEFAULT_QDRANT_URL).rstrip("/")


def resolve_qdrant_api_key() -> str | None:
    """Return optional ``QDRANT_API_KEY``. Callers must never log the value."""
    value = _env_stripped("QDRANT_API_KEY")
    return value or None


def resolve_qdrant_timeout() -> int:
    """Return client timeout in seconds (``QDRANT_TIMEOUT``, default 30)."""
    raw = _env_stripped("QDRANT_TIMEOUT")
    if not raw:
        return DEFAULT_QDRANT_TIMEOUT_SECONDS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_QDRANT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_QDRANT_TIMEOUT_SECONDS


def qdrant_prefer_grpc() -> bool:
    """Return whether the client prefers gRPC (``QDRANT_PREFER_GRPC``, default off)."""
    return _bool_env("QDRANT_PREFER_GRPC", False)


def resolve_qdrant_hnsw_ef() -> int:
    """Return ``SearchParams.hnsw_ef`` (``QDRANT_HNSW_EF``, default 128)."""
    raw = _env_stripped("QDRANT_HNSW_EF")
    if not raw:
        return DEFAULT_QDRANT_HNSW_EF
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_QDRANT_HNSW_EF
    return value if value > 0 else DEFAULT_QDRANT_HNSW_EF


def qdrant_vectors_on_disk(*, server: bool | None = None) -> bool:
    """Return whether named vectors are mmap'd (``QDRANT_VECTORS_ON_DISK``).

    Default true in server mode so RSS does not track corpus size.
    """
    use_server = qdrant_mode_is_server() if server is None else server
    return _bool_env("QDRANT_VECTORS_ON_DISK", use_server)


def qdrant_hnsw_on_disk(*, server: bool | None = None) -> bool:
    """Return whether the HNSW graph is mmap'd (``QDRANT_HNSW_ON_DISK``)."""
    use_server = qdrant_mode_is_server() if server is None else server
    return _bool_env("QDRANT_HNSW_ON_DISK", use_server)


def qdrant_payload_on_disk(*, server: bool | None = None) -> bool:
    """Return whether payload (and payload indexes) are mmap'd."""
    use_server = qdrant_mode_is_server() if server is None else server
    return _bool_env("QDRANT_PAYLOAD_ON_DISK", use_server)


def resolve_qdrant_quantization() -> str:
    """Return quantization mode: ``none`` (default) or ``int8``.

    Enable with ``QDRANT_QUANTIZATION=int8``. Quantized vectors never pin RAM
    (``always_ram=false``).
    """
    raw = _env_stripped("QDRANT_QUANTIZATION", "none").lower()
    if raw in _FALSY or raw in {"off", "none", ""}:
        return "none"
    if raw in {"int8", "scalar"}:
        return "int8"
    raise ValueError("QDRANT_QUANTIZATION must be none or int8")


def resolve_qdrant_server_dir() -> Path:
    """Return the on-disk Qdrant server data root (``QDRANT_SERVER_DIR``)."""
    return Path(_env_stripped("QDRANT_SERVER_DIR", DEFAULT_QDRANT_SERVER_DIR))


def resolve_warmup_vectors_path() -> Path:
    """Return the npy file of stored query vectors used for start warm-up."""
    override = _env_stripped("RAG_QDRANT_WARMUP_VECTORS")
    if override:
        return Path(override)
    return resolve_qdrant_server_dir() / WARMUP_VECTORS_NAME


def startup_backfill_enabled() -> bool:
    """Return whether start-up payload backfill runs (``RAG_STARTUP_BACKFILL``).

    Default **off**. Enable with ``RAG_STARTUP_BACKFILL=1`` in embedded mode
    when a store still needs ``chunk_sha256`` / locality backfill.

    Server mode is always off (a full payload scan at boot is unbounded);
    use ``scripts/rag-qdrant-backfill.py`` instead.
    """
    if qdrant_mode_is_server():
        if _bool_env("RAG_STARTUP_BACKFILL", False):
            logger.warning(
                "RAG_STARTUP_BACKFILL is ignored in server mode; "
                "run scripts/rag-qdrant-backfill.py"
            )
        return False
    return _bool_env("RAG_STARTUP_BACKFILL", False)


def qdrant_warmup_enabled() -> bool:
    """Return whether post-start Qdrant warm-up should run.

    Default on in server mode (so ``/health`` waits for page-cache warm-up)
    and off in embedded mode.
    """
    default = qdrant_mode_is_server()
    return _bool_env("RAG_QDRANT_WARMUP", default)


def resolve_qdrant_warmup_n() -> int:
    """Return how many stored vectors to search during warm-up (default 30)."""
    raw = _env_stripped("RAG_QDRANT_WARMUP_N")
    if not raw:
        return DEFAULT_WARMUP_N
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_WARMUP_N
    return value if value > 0 else DEFAULT_WARMUP_N


def _positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment variable."""
    raw = _env_stripped(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def resolve_qdrant_upsert_batch() -> int:
    """Return upsert batch size (``RAG_QDRANT_UPSERT_BATCH``, default 128)."""
    return _positive_int_env("RAG_QDRANT_UPSERT_BATCH", DEFAULT_UPSERT_BATCH)


def upsert_points_batched(
    client: QdrantClient,
    *,
    collection_name: str,
    points: Sequence[Any],
    wait: bool = True,
    batch_size: int | None = None,
) -> int:
    """Upsert ``points`` in batches with ``wait=True`` by default.

    ``batch_size`` defaults to ``RAG_QDRANT_UPSERT_BATCH`` (128). Empty
    ``points`` is a no-op. Returns the number of points written.
    """
    if not points:
        return 0
    if batch_size is None:
        size = resolve_qdrant_upsert_batch()
    else:
        size = int(batch_size)
    if size < 1:
        size = DEFAULT_UPSERT_BATCH
    written = 0
    sequence = list(points)
    for start in range(0, len(sequence), size):
        chunk = sequence[start : start + size]
        client.upsert(
            collection_name=collection_name,
            points=chunk,
            wait=wait,
        )
        written += len(chunk)
    return written


def resolve_scan_batch() -> int:
    """Return Qdrant scroll batch size (``RAG_SCAN_BATCH``, default 64)."""
    return _positive_int_env("RAG_SCAN_BATCH", DEFAULT_SCAN_BATCH)


def resolve_scan_max_points() -> int:
    """Return max points a full-collection scroll may load.

    ``0`` / ``off`` / ``unlimited`` means no cap. Default is unlimited in
    embedded mode so geo/figure/trails rebuilds are not silently truncated,
    and ``DEFAULT_SCAN_MAX_POINTS`` (100000) in server mode.
    """
    raw = _env_stripped("RAG_SCAN_MAX_POINTS")
    if not raw:
        return 0 if not qdrant_mode_is_server() else DEFAULT_SCAN_MAX_POINTS
    lowered = raw.lower()
    if lowered in _FALSY or lowered in {"off", "unlimited", "none"}:
        return 0
    try:
        value = int(raw)
    except ValueError:
        return 0 if not qdrant_mode_is_server() else DEFAULT_SCAN_MAX_POINTS
    return value if value >= 0 else 0


def qdrant_prefetch_enabled() -> bool:
    """Return whether mmap files are sequentially read into page cache."""
    default = qdrant_mode_is_server()
    return _bool_env("RAG_QDRANT_PREFETCH", default)


def resolve_qdrant_prefetch_max_mb() -> int:
    """Return page-cache prefetch cap in MiB (``RAG_QDRANT_PREFETCH_MAX_MB``)."""
    return _positive_int_env("RAG_QDRANT_PREFETCH_MAX_MB", DEFAULT_PREFETCH_MAX_MB)


def prefetch_qdrant_page_cache(root: Path | str | None = None) -> dict[str, int]:
    """Sequentially read Qdrant storage files up to the prefetch cap.

    Page cache is reclaimable; this does not pin anonymous RSS. Stops after
    ``RAG_QDRANT_PREFETCH_MAX_MB``.
    """
    base = Path(root) if root is not None else resolve_qdrant_server_dir()
    storage = base / "storage" if (base / "storage").is_dir() else base
    if not storage.is_dir():
        return {"bytes": 0, "files": 0}
    budget = resolve_qdrant_prefetch_max_mb() * 1024 * 1024
    read_bytes = 0
    files = 0
    chunk = 1024 * 1024
    for path in sorted(storage.rglob("*")):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as handle:
                while read_bytes < budget:
                    data = handle.read(min(chunk, budget - read_bytes))
                    if not data:
                        break
                    read_bytes += len(data)
            files += 1
        except OSError:
            logger.debug("Prefetch skipped %s", path, exc_info=True)
        if read_bytes >= budget:
            break
    logger.info(
        "Qdrant prefetch bytes=%s files=%s cap_mb=%s",
        read_bytes,
        files,
        resolve_qdrant_prefetch_max_mb(),
    )
    return {"bytes": read_bytes, "files": files}


def qdrant_data_dir(embedded_dir: Path | str) -> Path:
    """Return the directory whose size represents live Qdrant data."""
    if qdrant_mode_is_server():
        return resolve_qdrant_server_dir()
    return Path(embedded_dir)


def backend_marker_path_for_mode(qdrant_dir: Path | str) -> Path:
    """Return the embedding-backend marker path for the active mode.

    Embedded: ``{qdrant_dir}/../embedding_backend.json`` (unchanged).
    Server: ``{QDRANT_SERVER_DIR}/embedding_backend.json``.
    """
    if qdrant_mode_is_server():
        return resolve_qdrant_server_dir() / BACKEND_MARKER_NAME
    return Path(qdrant_dir).resolve().parent / BACKEND_MARKER_NAME


def is_placeholder_image_vector(vector: Sequence[Any] | None) -> bool:
    """Return whether ``vector`` is the local-mode dummy ``ones(512)`` filler.

    qdrant-client embedded storage materializes a missing ``image_vector`` as
    all-ones. Server mode must omit that named vector instead of allocating it.
    """
    if vector is None:
        return True
    if len(vector) != IMAGE_EMBEDDING_DIM:
        return False
    try:
        return all(abs(float(value) - 1.0) < 1e-6 for value in vector)
    except (TypeError, ValueError):
        return False


def make_qdrant_client(qdrant_dir: Path | str) -> QdrantClient:
    """Build a Qdrant client for the configured backend.

    Embedded: ``QdrantClient(path=qdrant_dir)``.
    Server: ``QdrantClient(url=QDRANT_URL, ...)``; ``qdrant_dir`` is ignored
    for the connection (marker/data paths still use ``QDRANT_SERVER_DIR``).
    """
    if qdrant_mode_is_server():
        url = resolve_qdrant_url()
        _assert_localhost_url(url)
        kwargs: dict[str, Any] = {
            "url": url,
            "timeout": resolve_qdrant_timeout(),
            "prefer_grpc": qdrant_prefer_grpc(),
        }
        api_key = resolve_qdrant_api_key()
        if api_key:
            kwargs["api_key"] = api_key
        logger.info(
            "Opening Qdrant server client url=%s prefer_grpc=%s timeout=%s",
            url,
            kwargs["prefer_grpc"],
            kwargs["timeout"],
        )
        return QdrantClient(**kwargs)
    path = Path(qdrant_dir)
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def make_qdrant_server_client(url: str | None = None) -> QdrantClient:
    """Build an HTTP/gRPC client for ``url`` (migration / bench, not mode-based)."""
    target = (url or resolve_qdrant_url()).rstrip("/")
    kwargs: dict[str, Any] = {
        "url": target,
        "timeout": resolve_qdrant_timeout(),
        "prefer_grpc": qdrant_prefer_grpc(),
    }
    api_key = resolve_qdrant_api_key()
    if api_key:
        kwargs["api_key"] = api_key
    return QdrantClient(**kwargs)


def _assert_localhost_url(url: str) -> None:
    """Warn when the server URL is not loopback (reader binds 127.0.0.1)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in {"127.0.0.1", "localhost", "::1"}:
        return
    logger.warning(
        "QDRANT_URL host %s is not loopback; reader config binds 127.0.0.1 only",
        host,
    )


def _quantization_config() -> Any | None:
    """Return optional scalar quantization with ``always_ram=false``."""
    if resolve_qdrant_quantization() == "none":
        return None
    from qdrant_client.models import (
        Memory,
        ScalarQuantization,
        ScalarQuantizationConfig,
        ScalarType,
    )

    return ScalarQuantization(
        scalar=ScalarQuantizationConfig(
            type=ScalarType.INT8,
            always_ram=False,
            memory=Memory.COLD,
        )
    )


def knowledge_collection_kwargs(*, server: bool | None = None) -> dict[str, Any]:
    """Return ``create_collection`` kwargs for ``client_domain_knowledge``.

    Embedded keeps the historical named-vector layout (rollback). Server mmaps
    vectors, HNSW, and payload so anonymous RSS stays flat as the corpus grows.
    """
    from qdrant_client.models import (
        Distance,
        HnswConfigDiff,
        Memory,
        OptimizersConfigDiff,
        VectorParams,
    )

    from rag.embeddings import TEXT_EMBEDDING_DIM
    from rag.vectorstore import IMAGE_VECTOR_NAME, TEXT_VECTOR_NAME

    use_server = qdrant_mode_is_server() if server is None else server
    if not use_server:
        return {
            "vectors_config": {
                TEXT_VECTOR_NAME: VectorParams(
                    size=TEXT_EMBEDDING_DIM, distance=Distance.COSINE
                ),
                IMAGE_VECTOR_NAME: VectorParams(
                    size=IMAGE_EMBEDDING_DIM, distance=Distance.COSINE
                ),
            }
        }
    vectors_on_disk = qdrant_vectors_on_disk(server=True)
    hnsw_on_disk = qdrant_hnsw_on_disk(server=True)
    hnsw_kwargs: dict[str, Any] = {
        "m": 16,
        "ef_construct": 128,
        "on_disk": hnsw_on_disk,
    }
    if hnsw_on_disk:
        hnsw_kwargs["memory"] = Memory.COLD
    hnsw = HnswConfigDiff(**hnsw_kwargs)
    text_vector_kwargs: dict[str, Any] = {
        "size": TEXT_EMBEDDING_DIM,
        "distance": Distance.COSINE,
        "on_disk": vectors_on_disk,
        "hnsw_config": hnsw,
    }
    image_vector_kwargs: dict[str, Any] = {
        "size": IMAGE_EMBEDDING_DIM,
        "distance": Distance.COSINE,
        "on_disk": True,
        "hnsw_config": hnsw,
    }
    if vectors_on_disk:
        text_vector_kwargs["memory"] = Memory.COLD
    image_vector_kwargs["memory"] = Memory.COLD
    kwargs: dict[str, Any] = {
        "vectors_config": {
            TEXT_VECTOR_NAME: VectorParams(**text_vector_kwargs),
            IMAGE_VECTOR_NAME: VectorParams(**image_vector_kwargs),
        },
        "hnsw_config": hnsw,
        "on_disk_payload": qdrant_payload_on_disk(server=True),
        "optimizers_config": OptimizersConfigDiff(
            default_segment_number=DEFAULT_SEGMENT_NUMBER,
            max_optimization_threads=DEFAULT_OPTIMIZATION_THREADS,
            max_segment_size=DEFAULT_MAX_SEGMENT_SIZE_KB,
            memmap_threshold=DEFAULT_MEMMAP_THRESHOLD_KB,
            indexing_threshold=DEFAULT_INDEXING_THRESHOLD_KB,
        ),
    }
    quantization = _quantization_config()
    if quantization is not None:
        kwargs["quantization_config"] = quantization
    return kwargs


def locality_links_collection_kwargs(*, server: bool | None = None) -> dict[str, Any]:
    """Return ``create_collection`` kwargs for payload-only ``locality_links``."""
    use_server = qdrant_mode_is_server() if server is None else server
    kwargs: dict[str, Any] = {"vectors_config": {}}
    if use_server:
        kwargs["on_disk_payload"] = qdrant_payload_on_disk(server=True)
    return kwargs


def payload_index_schema(schema: Any, *, server: bool | None = None) -> Any:
    """Return a payload index schema; server mode follows payload on-disk."""
    from qdrant_client.models import (
        BoolIndexParams,
        IntegerIndexParams,
        KeywordIndexParams,
        Memory,
        PayloadSchemaType,
    )

    use_server = qdrant_mode_is_server() if server is None else server
    if not use_server:
        return schema
    on_disk = qdrant_payload_on_disk(server=True)
    memory = Memory.COLD if on_disk else None
    if schema == PayloadSchemaType.KEYWORD:
        return KeywordIndexParams(type="keyword", on_disk=on_disk, memory=memory)
    if schema == PayloadSchemaType.INTEGER:
        return IntegerIndexParams(
            type="integer", on_disk=on_disk, lookup=True, memory=memory
        )
    if schema == PayloadSchemaType.BOOL:
        return BoolIndexParams(type="bool", on_disk=on_disk, memory=memory)
    return schema


def normalize_named_vectors(
    raw: Mapping[str, Any] | None,
    *,
    drop_placeholder_image: bool | None = None,
) -> dict[str, Any]:
    """Copy named vectors, omitting local-mode dummy ``image_vector`` on server."""
    from rag.vectorstore import IMAGE_VECTOR_NAME, TEXT_VECTOR_NAME

    if drop_placeholder_image is None:
        drop_placeholder_image = qdrant_mode_is_server()
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(
            "knowledge point export missing named vectors; "
            "re-export with scroll with_vectors=True"
        )
    out: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key)
        if value is None:
            if drop_placeholder_image and name == IMAGE_VECTOR_NAME:
                continue
            out[name] = None
            continue
        coerced: Any
        if hasattr(value, "tolist"):
            coerced = [float(x) for x in value.tolist()]
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            coerced = [float(x) for x in value]
        else:
            coerced = value
        if (
            drop_placeholder_image
            and name == IMAGE_VECTOR_NAME
            and isinstance(coerced, list)
            and is_placeholder_image_vector(coerced)
        ):
            continue
        out[name] = coerced
    if TEXT_VECTOR_NAME not in out and IMAGE_VECTOR_NAME not in out:
        raise ValueError("knowledge point has neither text_vector nor image_vector")
    return out
