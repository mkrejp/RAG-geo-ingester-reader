#!/usr/bin/env python3
"""Generate 1x / 2x / 5x synthetic Qdrant points and report RSS + latency.

Test K7a: anonymous RSS should stay roughly flat while search latency is
logged at each scale. Default target is ``QDRANT_URL`` (server). Pass
``--embedded-dir`` to use local-mode Qdrant instead.

Example::

    RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-synth.py \\
        --url http://127.0.0.1:6333 --base-count 256

    RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-synth.py \\
        --embedded-dir /tmp/rag-synth --base-count 64 --keep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.qdrant_backend import DEFAULT_QDRANT_URL, resolve_qdrant_url  # noqa: E402
from rag.qdrant_synth import (  # noqa: E402
    DEFAULT_BASE_COUNT,
    DEFAULT_INDEX_WAIT_S,
    DEFAULT_QUERIES,
    SCALE_FACTORS,
    SYNTH_COLLECTION,
    SYNTH_COLLECTION_PREFIX,
    SynthCollectionError,
    format_report,
    invalid_row_exit_code,
    open_synth_client,
    require_synth_collection,
    run_scale_bench,
)


def main() -> int:
    """CLI entry: upsert synthetic points at 1x/2x/5x and print RSS + latency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="",
        help="Qdrant HTTP URL (default QDRANT_URL or 127.0.0.1:6333)",
    )
    parser.add_argument(
        "--embedded-dir",
        default="",
        help="Use embedded Qdrant at this path instead of --url",
    )
    parser.add_argument(
        "--base-count",
        type=int,
        default=DEFAULT_BASE_COUNT,
        help="Point count at 1x (2x and 5x multiply this)",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=DEFAULT_QUERIES,
        help="Search queries for mean/p50/p95 qdrant_ms and recall@10",
    )
    parser.add_argument(
        "--collection",
        default=SYNTH_COLLECTION,
        help=f"Scratch collection (must start with {SYNTH_COLLECTION_PREFIX})",
    )
    parser.add_argument(
        "--index-timeout",
        type=float,
        default=DEFAULT_INDEX_WAIT_S,
        help="Seconds to wait for collection status green (default 600)",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Do not delete the scratch collection when finished",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print JSON instead of the TSV table",
    )
    args = parser.parse_args()
    try:
        collection = require_synth_collection(str(args.collection))
    except SynthCollectionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    embedded = Path(args.embedded_dir) if args.embedded_dir else None
    url = args.url or resolve_qdrant_url() or DEFAULT_QDRANT_URL
    client = open_synth_client(url, embedded_dir=embedded)
    try:
        result = run_scale_bench(
            client,
            base_count=int(args.base_count),
            scales=SCALE_FACTORS,
            collection=collection,
            queries=int(args.queries),
            keep=bool(args.keep),
            server=embedded is None,
            timeout_s=float(args.index_timeout),
        )
    except SynthCollectionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    finally:
        client.close()
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_report(result), end="")
    code = invalid_row_exit_code(result)
    if code != 0:
        print("synth bench has invalid rows", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
