# Bounded ingest worker (INFRA-2 PR B)

Per-document subprocess isolation, streamed uploads, batched embeddings, and
pollable complete. Default **embedded** behaviour is unchanged.

## Worker mode (`RAG_INGEST_WORKER`)

| `QDRANT_MODE` | Default `RAG_INGEST_WORKER` | Why |
| --- | --- | --- |
| `embedded` (default) | `inline` | Local-mode SQLite holds a process file lock |
| `server` | `subprocess` | Worker talks HTTP Qdrant; parent stays alive if the worker OOMs |

Set `RAG_INGEST_WORKER=inline` or `subprocess` to override. If `subprocess` is
requested while `QDRANT_MODE=embedded`, the process **falls back to inline** and
logs a warning (SQLite cannot be opened by parent and child together). Tests may
set `RAG_INGEST_WORKER_ALLOW_EMBEDDED=1` to force a child with its own Qdrant
path.

Each subprocess:

- Runs `python -m rag.ingest_worker` for **one** document (fresh interpreter;
  `maxtasksperchild=1` semantics)
- Sets `OMP_THREAD_LIMIT=1` for Tesseract/OpenMP
- Forces `RAG_INGEST_WORKER=inline` in the child so it cannot recurse
- Exits after the document so the OS reclaims PyMuPDF, Pillow, Tesseract, and `pypdf` RSS

## Memory cap (`RAG_INGEST_WORKER_MAX_MB`)

Default **1536**. `0` disables the watchdog. The parent samples
`/proc/<pid>/status` **RssAnon** (falls back to VmRSS). It does **not** use
`RLIMIT_AS` (that breaks mmap / OpenBLAS virtual reservations).

On cap, timeout (`RAG_INGEST_WORKER_TIMEOUT_SEC`, default `0` = off), SIGKILL,
or non-zero exit:

1. The **main ingester process survives**
2. Catalog `status=failed` with `extra.ingest_error`
3. Partial Qdrant points are filter-deleted by `doc_id` (**never** `delete_collection`)
4. Upload staging is removed
5. The same SHA-256 can be retried (duplicate skip applies only to `ready` docs)

## Streamed path ingest

`POST /upload`, `POST /upload-pdf`, and chunked `POST /upload/{id}/complete`
stream bytes to disk (512 MiB cap via `RAG_UPLOAD_MAX_BYTES`) and call
`ingest_path`. PDFs are opened with `fitz.open(path)` / `PdfReader(path)` — no
assembled-file `read_bytes()`.

`/upload`, `/upload-pdf`, and `/upload/{id}/complete` offload ingest to a
threadpool so the FastAPI event loop stays free (`GET /health` during ingest).

## Async complete

`POST /upload/{id}/complete?async=1` or header `Prefer: respond-async` returns
**202 Accepted**:

```json
{"job_id": "...", "doc_id": "", "status": "processing", "status_url": "/upload/jobs/{job_id}"}
```

`RAG_UPLOAD_COMPLETE_ASYNC=1` makes 202 the default (still `0` for compatibility).

Poll `GET /upload/jobs/{job_id}` for `processing` / `ready` / `failed`. Ready
includes the full ingest result; failed includes `error`.

## Batched embeddings

`RAG_EMBED_BATCH` (default **32**) slices ingest embedding calls. Novita sends
each slice as one OpenAI-style `input` array. FastEmbed encodes each slice
locally. Qdrant upserts stay `RAG_QDRANT_UPSERT_BATCH=128` with `wait=True`.

The catalog stays `indexing` until extract, figures, embed, upsert, and
verification all succeed, then `ready`. Embedding or figure failure drops
points by `doc_id` and sets `failed`.

## Staging cleanup

Staging under `{RAG_DATA_ROOT}/uploads/` is deleted on ingest success **and**
failure (including worker crash). On startup, sessions older than
`RAG_UPLOAD_STAGING_TTL_SEC` (default **3600**) are swept so a killed container
does not leak hundreds of MB.

## Env vars

| Name | Default | Role |
| --- | --- | --- |
| `RAG_INGEST_WORKER` | `inline` embedded / `subprocess` server | Per-document worker |
| `RAG_INGEST_WORKER_MAX_MB` | `1536` | Worker RssAnon cap; `0` off |
| `RAG_INGEST_WORKER_TIMEOUT_SEC` | `0` | Worker wall clock; `0` off |
| `RAG_EMBED_BATCH` | `32` | Ingest embedding batch |
| `RAG_UPLOAD_COMPLETE_ASYNC` | `0` | Default 202 on chunked complete |
| `RAG_UPLOAD_STAGING_TTL_SEC` | `3600` | Startup stale-staging sweep |
| `RAG_INGEST_WAIT_SEC` | `30` | Busy wait then HTTP 429 + `Retry-After`; `0` immediate; negative wait forever |
| `RAG_INGEST_CONCURRENCY` | `1` | Overlapping ingest slots |

Out of scope: streamed export/publish (PR C), HF backups (PR D).
