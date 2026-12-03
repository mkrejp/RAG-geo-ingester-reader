#!/usr/bin/env python3
"""Copy embedded Qdrant (SQLite) or points.jsonl onto a Qdrant server.

Default is dry-run. Pass ``--apply`` to write. Vectors are copied 1:1 (no
re-embed). Dummy local-mode ``ones(512)`` image vectors are omitted.

The embedded source is streamed from ``collection/*/storage.sqlite`` (the
``points`` table). This never opens ``QdrantClient(path=...)``.

Example::

    RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-migrate.py \\
        --source /data/qdrant-migrate/src --target http://127.0.0.1:6333

    RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-migrate.py \\
        --source /data/qdrant-migrate/src --target http://127.0.0.1:6333 \\
        --apply --verify --compare-queries
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.qdrant_backend import DEFAULT_QDRANT_URL, resolve_qdrant_hnsw_ef  # noqa: E402
from rag.qdrant_migrate import compare_queries, migrate, verify_migration  # noqa: E402


def main() -> int:
    """CLI entry: dry-run (default), apply, verify, and/or compare queries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        help="Embedded Qdrant directory or points.jsonl",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_QDRANT_URL,
        help="Qdrant HTTP URL (default QDRANT_URL or 127.0.0.1:6333)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write points to the target (default is dry-run)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare point counts, doc_id histogram, and sampled vectors",
    )
    parser.add_argument(
        "--compare-queries",
        action="store_true",
        dest="compare_queries",
        help=(
            "Compare streamed source exact top-10 vs server HNSW. "
            "Queries default to N stored text_vector samples (no Novita)"
        ),
    )
    parser.add_argument(
        "--queries",
        default="",
        help="optional warmup_vectors.npy; omitted = sample stored text_vector",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--sample-ids", type=int, default=500)
    args = parser.parse_args()

    source = Path(args.source)
    result: dict[str, object] = migrate(
        source,
        args.target,
        apply=bool(args.apply),
        batch_size=int(args.batch_size),
    )
    if args.verify:
        result["verify"] = verify_migration(
            source,
            args.target,
            sample_ids=int(args.sample_ids),
        )
    if args.compare_queries:
        queries = Path(args.queries) if args.queries else None
        if queries is not None and not queries.is_file():
            raise SystemExit(f"--queries file not found: {queries}")
        result["compare"] = compare_queries(
            source,
            args.target,
            queries_path=queries,
            hnsw_ef=resolve_qdrant_hnsw_ef(),
            batch_size=int(args.batch_size),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
