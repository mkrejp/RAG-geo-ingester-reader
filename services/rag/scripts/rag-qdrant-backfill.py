#!/usr/bin/env python3
"""Backfill chunk payload fields (``chunk_sha256`` / ``localities`` / ``cast_obce``).

Default is dry-run (scan and count, no ``set_payload``). Pass ``--apply`` to
write. Does not upsert vectors, re-embed, or delete points.

Start-up backfill is off in ``QDRANT_MODE=server``; this script is the
supported manual path.

Example::

    RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-backfill.py \\
        --qdrant-dir /data/rag/qdrant

    RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-backfill.py \\
        --url http://127.0.0.1:6333 --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import COLLECTION_NAME, resolve_rag_data_root  # noqa: E402
from rag.qdrant_backend import (  # noqa: E402
    DEFAULT_QDRANT_URL,
    make_qdrant_client,
    make_qdrant_server_client,
    qdrant_mode_is_server,
    resolve_qdrant_url,
)
from rag.storage import RagStorage  # noqa: E402
from rag.vectorstore import backfill_chunk_payload_fields  # noqa: E402


def main() -> int:
    """CLI entry: dry-run (default) or apply payload-only backfill."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qdrant-dir",
        default="",
        help="Embedded Qdrant directory (default {RAG_DATA_ROOT}/qdrant)",
    )
    parser.add_argument(
        "--url",
        default="",
        help="Qdrant HTTP URL (default QDRANT_URL when QDRANT_MODE=server)",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help=f"Collection name (default {COLLECTION_NAME})",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write set_payload patches (default is dry-run)",
    )
    args = parser.parse_args()

    url = str(args.url or "").strip()
    qdrant_dir = str(args.qdrant_dir or "").strip()
    use_server = bool(url) or qdrant_mode_is_server()
    if use_server:
        client = make_qdrant_server_client(
            url or resolve_qdrant_url() or DEFAULT_QDRANT_URL
        )
    else:
        path = (
            Path(qdrant_dir)
            if qdrant_dir
            else RagStorage(resolve_rag_data_root()).qdrant_dir
        )
        client = make_qdrant_client(path)
    try:
        result = backfill_chunk_payload_fields(
            client,
            collection_name=str(args.collection),
            dry_run=not bool(args.apply),
        )
    finally:
        client.close()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
