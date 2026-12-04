"""Ingester image, start scripts, and Qdrant v1.20 write-config checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_qdrant_ingester_yaml_has_v20_wal_flush_and_request_size() -> None:
    """Ingester config uses verified Qdrant v1.20.0 key names."""
    text = (ROOT / "deploy" / "qdrant-ingester.yaml").read_text(encoding="utf-8")
    assert "wal_capacity_mb: 32" in text
    assert "flush_interval_sec: 5" in text
    assert "max_request_size_mb: 32" in text
    assert "snapshots_path: /data/qdrant-server/snapshots" in text
    assert "max_search_threads: 2" in text
    assert "max_optimization_threads: 1" in text
    assert "max_segment_size_kb: 204800" in text
    assert "indexing_threshold_kb: 10000" in text
    assert "QDRANT__STORAGE__WAL__WAL_CAPACITY_MB" in text
    assert "QDRANT__SERVICE__MAX_REQUEST_SIZE_MB" in text


def test_ingester_dockerfile_copies_qdrant_v120_and_ldd_check() -> None:
    """Ingester image matches the reader Qdrant runtime install pattern."""
    text = (ROOT / "Dockerfile.ingester").read_text(encoding="utf-8")
    assert "FROM qdrant/qdrant:v1.20.0 AS qdrant-bin" in text
    assert "deploy/install-qdrant-runtime.sh" in text
    assert "QDRANT_MODE=embedded" in text
    assert "RAG_NODE_ENTRY=ingester_main.py" in text
    assert "qdrant-ingester.yaml" in text
    assert 'CMD ["/app/deploy/node-start.sh"]' in text
    install = (ROOT / "deploy" / "install-qdrant-runtime.sh").read_text(
        encoding="utf-8"
    )
    assert "libunwind8" in install
    assert "not found" in install


def test_docker_ci_builds_ingester_image() -> None:
    """Monorepo CI builds Dockerfile.ingester (from services/rag) without pushing."""
    text = (ROOT.parents[1] / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    assert "Dockerfile.ingester" in text
    assert "context: services/rag" in text
    assert "push: false" in text


def test_node_start_and_reader_wrapper_are_valid_bash() -> None:
    """Generic supervisor accepts RAG_NODE_ENTRY; reader-start.sh execs it."""
    node = ROOT / "deploy" / "node-start.sh"
    reader = ROOT / "deploy" / "reader-start.sh"
    node_text = node.read_text(encoding="utf-8")
    reader_text = reader.read_text(encoding="utf-8")
    assert "RAG_NODE_ENTRY" in node_text
    assert "reader_main.py|ingester_main.py|main.py" in node_text
    assert "qdrant-ingester.yaml" in node_text
    assert "exec " in reader_text
    assert "node-start.sh" in reader_text
    assert 'RAG_NODE_ENTRY="${RAG_NODE_ENTRY:-reader_main.py}"' in reader_text
    subprocess.run(["bash", "-n", str(node)], check=True)
    subprocess.run(["bash", "-n", str(reader)], check=True)


def test_backfill_admin_script_is_dry_run_by_default() -> None:
    """Manual backfill script requires --apply to write."""
    source = (ROOT / "scripts" / "rag-qdrant-backfill.py").read_text(encoding="utf-8")
    assert "--apply" in source
    assert "dry_run=not bool(args.apply)" in source
    assert "RAG_SKIP_DEFAULT_APP" in source
