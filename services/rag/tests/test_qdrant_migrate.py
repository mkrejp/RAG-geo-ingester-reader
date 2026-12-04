"""Tests for SQLite-streamed Qdrant migration (no local-mode RAM load)."""

from __future__ import annotations

import gc
import inspect
import json
import os
import pickle
import subprocess
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag.config import COLLECTION_NAME, LOCALITY_LINKS_COLLECTION
from rag.image_embed import IMAGE_EMBEDDING_DIM
from rag.qdrant_local_store import (
    embedded_collection_sqlite,
    iter_embedded_collection_records,
    list_embedded_collections,
    loads_local_mode_point,
)
from rag.qdrant_migrate import (
    compare_queries,
    count_source_points,
    iter_source_records,
    migrate,
)
from rag.vectorstore import IMAGE_VECTOR_NAME, TEXT_VECTOR_NAME

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _point_id(index: int) -> str:
    """Return a deterministic UUID-shaped point id."""
    return f"00000000-0000-0000-0000-{index:012d}"


def _text_vector(index: int, dim: int) -> list[float]:
    """Return a sparse one-hot-ish vector so sampled queries stay distinct."""
    values = [0.0] * dim
    values[index % dim] = 1.0
    values[(index + 1) % dim] = 0.25
    return values


def write_local_mode_store(
    root: Path,
    *,
    count: int,
    dim: int = 8,
    include_placeholder_image: bool = False,
    include_real_image: bool = False,
) -> Path:
    """Create a qdrant-client local-mode directory and close the client."""
    client = QdrantClient(path=str(root))
    try:
        vectors_config: dict[str, VectorParams] = {
            TEXT_VECTOR_NAME: VectorParams(size=dim, distance=Distance.COSINE),
            IMAGE_VECTOR_NAME: VectorParams(
                size=IMAGE_EMBEDDING_DIM, distance=Distance.COSINE
            ),
        }
        client.create_collection(COLLECTION_NAME, vectors_config=vectors_config)
        points: list[PointStruct] = []
        for index in range(count):
            named: dict[str, Any] = {TEXT_VECTOR_NAME: _text_vector(index, dim)}
            if include_placeholder_image and index == 0:
                named[IMAGE_VECTOR_NAME] = [1.0] * IMAGE_EMBEDDING_DIM
            elif include_real_image and index == 1:
                named[IMAGE_VECTOR_NAME] = [0.0] * (IMAGE_EMBEDDING_DIM - 1) + [0.5]
            points.append(
                PointStruct(
                    id=_point_id(index),
                    vector=named,
                    payload={"doc_id": f"d{index % 3}"},
                )
            )
        if points:
            client.upsert(COLLECTION_NAME, points=points, wait=True)
    finally:
        client.close()
    return root


def test_local_store_module_never_constructs_qdrant_client() -> None:
    """The SQLite reader must not mention ``QdrantClient`` construction."""
    from rag import qdrant_local_store as module

    source = inspect.getsource(module)
    assert "QdrantClient(" not in source


def test_stream_local_mode_sqlite_without_path_client(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Generated local-mode points stream from SQLite without ``path=``."""
    store = write_local_mode_store(tmp_path / "qdrant", count=5, dim=8)
    assert COLLECTION_NAME in list_embedded_collections(store)

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"QdrantClient({args!r}, {kwargs!r})")

    monkeypatch.setattr("rag.qdrant_migrate.QdrantClient", _boom)
    monkeypatch.setattr("qdrant_client.QdrantClient", _boom)
    records = list(iter_source_records(store, collections=(COLLECTION_NAME,)))
    assert len(records) == 5
    ids = {str(row["id"]) for row in records}
    assert _point_id(0) in ids
    for row in records:
        vector = row["vector"]
        assert TEXT_VECTOR_NAME in vector
        assert IMAGE_VECTOR_NAME not in vector


def test_placeholder_image_vector_is_dropped(tmp_path: Path) -> None:
    """Dummy ``ones(512)`` image vectors are omitted; real images are kept."""
    store = write_local_mode_store(
        tmp_path / "qdrant",
        count=3,
        dim=8,
        include_placeholder_image=True,
        include_real_image=True,
    )
    by_id = {
        str(row["id"]): row
        for row in iter_embedded_collection_records(store, COLLECTION_NAME)
    }
    assert IMAGE_VECTOR_NAME not in by_id[_point_id(0)]["vector"]
    assert IMAGE_VECTOR_NAME not in by_id[_point_id(2)]["vector"]
    real = by_id[_point_id(1)]["vector"][IMAGE_VECTOR_NAME]
    assert real[-1] == pytest.approx(0.5)
    assert len(real) == IMAGE_EMBEDDING_DIM


def test_count_source_points_does_not_decode_blobs(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Dry-run counts use ``SELECT COUNT(*)`` and never unpickle BLOBs."""
    store = write_local_mode_store(tmp_path / "qdrant", count=7, dim=8)

    def _boom(blob: bytes) -> None:
        raise AssertionError("decoded local-mode blob during count")

    monkeypatch.setattr("rag.qdrant_local_store.loads_local_mode_point", _boom)
    counts = count_source_points(store)
    assert counts[COLLECTION_NAME] == 7
    assert counts[LOCALITY_LINKS_COLLECTION] == 0


def test_loads_local_mode_point_rejects_os_system() -> None:
    """Restricted unpickler must not run ``os.system`` reduce payloads."""

    class _Boom:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            return os.system, ("true",)

    with pytest.raises(pickle.UnpicklingError):
        loads_local_mode_point(pickle.dumps(_Boom()))


def test_embedded_collection_sqlite_rejects_path_escape(tmp_path: Path) -> None:
    """Collection names cannot walk out of ``collection/``."""
    with pytest.raises(ValueError, match="invalid collection"):
        embedded_collection_sqlite(tmp_path, "../etc")


def test_migrate_sqlite_dry_run_and_apply_never_deletes(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Default is dry-run; ``--apply`` upserts and never ``delete_collection``."""
    store = write_local_mode_store(tmp_path / "qdrant", count=4, dim=8)
    client = MagicMock()
    client.collection_exists.return_value = True
    client.count.return_value = SimpleNamespace(count=0)
    monkeypatch.setattr(
        "rag.qdrant_migrate.make_qdrant_server_client", lambda _url: client
    )
    dry = migrate(store, "http://127.0.0.1:6333")
    assert dry["dry_run"] is True
    assert dry["points_upserted"] == 0
    client.upsert.assert_not_called()
    client.delete_collection.assert_not_called()
    applied = migrate(store, "http://127.0.0.1:6333", apply=True, batch_size=2)
    assert applied["dry_run"] is False
    assert applied["points_upserted"] == 4
    assert client.upsert.called
    client.delete_collection.assert_not_called()


def test_compare_queries_samples_stored_vectors(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """``--compare-queries`` uses stored ``text_vector`` samples, not Novita."""
    store = write_local_mode_store(tmp_path / "qdrant", count=6, dim=8)
    captured: list[list[float]] = []

    def _fake_search(
        _client: object,
        vector: list[float],
        *,
        exact: bool,
        hnsw_ef: int,
        limit: int = 10,
    ) -> tuple[list[str], float]:
        captured.append(list(vector))
        return [_point_id(0)], 1.5

    monkeypatch.setattr("rag.qdrant_migrate._search_ids", _fake_search)
    monkeypatch.setattr(
        "rag.qdrant_migrate.make_qdrant_server_client", lambda _url: MagicMock()
    )
    result = compare_queries(store, "http://127.0.0.1:6333", max_queries=3, limit=10)
    assert result["query_source"] == "stored_points"
    assert result["queries"] == 3
    assert len(captured) == 3
    assert "self_hit_at_10" in result
    assert "overlap_at_10" in result


def test_sqlite_stream_memory_is_batch_sized(tmp_path: Path) -> None:
    """Streaming a generated local-mode store stays O(batch), not O(N)."""
    dim = 256
    count = 400
    store = write_local_mode_store(tmp_path / "qdrant", count=count, dim=dim)
    gc.collect()
    tracemalloc.start()
    seen = 0
    for record in iter_embedded_collection_records(
        store, COLLECTION_NAME, batch_size=32
    ):
        seen += 1
        vector = record.get("vector") or {}
        assert TEXT_VECTOR_NAME in vector
        assert IMAGE_VECTOR_NAME not in vector
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert seen == count
    full_list_bytes = count * dim * 32
    assert peak < max(4 * 1024 * 1024, full_list_bytes // 2)

    env = os.environ.copy()
    env["RAG_SKIP_DEFAULT_APP"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import gc, json, sys\n"
                "from pathlib import Path\n"
                "from rag.config import COLLECTION_NAME\n"
                "from rag.qdrant_local_store import "
                "iter_embedded_collection_records\n"
                "from rag.qdrant_synth import anonymous_rss_kb\n"
                "gc.collect()\n"
                "before = anonymous_rss_kb()\n"
                "n = 0\n"
                "root = Path(sys.argv[1])\n"
                "for rec in iter_embedded_collection_records("
                "root, COLLECTION_NAME, batch_size=32):\n"
                "    n += 1\n"
                "gc.collect()\n"
                "after = anonymous_rss_kb()\n"
                "print(json.dumps({'n': n, 'before': before, "
                "'after': after, 'delta': after - before}))\n"
            ),
            str(store),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    payload = json.loads(child.stdout.strip().splitlines()[-1])
    assert payload["n"] == count
    if payload["before"] or payload["after"]:
        assert payload["delta"] < 96_000


def test_cli_compare_queries_does_not_require_npy() -> None:
    """CLI help documents stored-vector queries without ``--queries``."""
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "rag-qdrant-migrate.py"),
            "--help",
        ],
        cwd=str(REPO_ROOT),
        env={**os.environ, "RAG_SKIP_DEFAULT_APP": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "sample stored" in completed.stdout
    assert "required with --compare-queries" not in completed.stdout
