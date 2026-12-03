# Architecture

## Purpose and scope

This document describes **fastmcp-rag-timer** as implemented in this repository.

The service is a single-process **FastAPI + FastMCP** application per container. Deploy it as a monolith (`APP_MODE=all`) or as split **reader** (ČTENÍ) / **ingester** (ZÁPIS) roles sharing one codebase. Each process:

- Accepts PDF, TXT, Markdown, and JSON/GeoJSON over HTTP (FastAPI), including multipart upload, chunked upload with server-side reassembly, remote GeoJSON by URL via bearer-authenticated `POST /ingest-json`, and optional plain-text ingest over MCP.
- Persists originals, processed fulltext/chunks/images, content-version snapshots, and chunked-upload staging under a data root (default `/data/rag`).
- Embeds ingest text with Novita `baai/bge-m3` or local FastEmbed `BAAI/bge-m3` (`EMBEDDING_PROVIDER_INGEST`), and embeds search queries via `EMBEDDING_PROVIDER_QUERY` (`novita` or `fastembed`; reader mode defaults query to Novita when unset).
- Indexes named vectors in Qdrant (`text_vector` 1024, `image_vector` 512). Default is embedded `QdrantClient(path=…)`. Optional reader `QDRANT_MODE=server` talks to a localhost Qdrant 1.20 process with mmap'd vectors, HNSW, payload, and payload indexes.
- Exposes catalog/text HTTP APIs, a Google-authenticated console, Streamable HTTP MCP tools (including similarity search), and per-day accounting under `/data/accnt`.

**Sources of truth:** `main.py`, `reader_main.py`, `ingester_main.py`, `Dockerfile`,
`Dockerfile.reader`, `Dockerfile.ingester`, `deploy/`, `scripts/rag-publish.py`,
`scripts/rag-apply-release.sh`, `rag/` (`app.py`, `app_mode.py`, `config.py`, `embeddings.py`,
`image_embed.py`, `ingest.py`, `document_delete.py`, `document_patch.py`,
`document_replace.py`, `document_supersede.py`, `verification_meta.py`,
`mcp_tools.py`, `processing.py`, `routes.py`, `admin_routes.py`,
`google_oauth.py`, `chunked_upload.py`, `asgi_shutdown.py`, `storage.py`,
`vectorstore.py`, `auth.py`, `publish/`), `README.md`, `docs/SPLIT_DEPLOY.md`,
`docs/embedding-provider.md`, `docs/AI_AGENTS.md`, `docs/agents.json`,
`docs/adr/inference-roles.md`, `static/`, and `tests/`.
Human/agent coordination (who may ingest in production vs `APP_MODE` in code): [AI_AGENTS.md](./AI_AGENTS.md).
`pyproject.toml` lists runtime dependencies (including `fastembed`, `pymupdf`, `pillow`, `pytesseract`).
There is no `requirements.txt`, lockfile, or `railway.toml`. Example VPS layout: `deploy/vps/docker-compose.yml`.
CI lives under `.github/workflows/` (Super Linter, pytest on Python 3.11 with Qdrant 1.20, Docker image build including `Dockerfile.reader` and `Dockerfile.ingester`).

Statements below are taken from those files unless labeled **Assumption**.

Embedding request details (endpoint, auth, timeouts, privacy, cost) live in [Embedding connectivity](./CONNECTIVITY.md#embedding-connectivity) and [Embedding provider](./embedding-provider.md). Who may use Grok vs Novita/HF, that **GitHub is the application repository**, and that **Hugging Face volumes are the long-term backup target**: [ADR: Inference roles](./adr/inference-roles.md).

## Process roles (`APP_MODE`)

Resolved by `rag/app_mode.py` from `APP_MODE` or `RAG_APP_MODE` (default `all`). Aliases: `readonly`/`read`/`cteni` → `reader`; `ingest`/`writer`/`zapis` → `ingester`.

| Mode | Entry | Image | Writes | Default node role (`RAG_NODE_ROLE` unset) | Query embed default |
| --- | --- | --- | --- | --- | --- |
| `all` | `main.py` | `Dockerfile` | allowed (unless `RAG_ENFORCE_NODE_ROLE=1` and catalog says ČTENÍ) | from `RAG_NODES` / Railway match | `EMBEDDING_PROVIDER` |
| `reader` | `reader_main.py` | `Dockerfile.reader` | **blocked** (HTTP 403 + no write MCP tools) | ČTENÍ | **novita** |
| `ingester` | `ingester_main.py` | `Dockerfile.ingester` | allowed | ZÁPIS+ČTENÍ | `EMBEDDING_PROVIDER` (image sets ingest/query novita) |

Write gating uses `rag/node_info.py`: `enforce_node_role()` is **always true** in `reader` mode. `NodeWriteGuard` rejects `POST`/`PUT`/`PATCH`/`DELETE` on upload, `/ingest-json`, and mutating `/documents/*` paths. In `all`/`ingester`, optional `RAG_ENFORCE_NODE_ROLE=1` applies the same guard from the node catalog role.

Incremental replication (volumes are not live-shared):

```mermaid
flowchart LR
  ingester["Ingester APP_MODE=ingester"]
  live["POST /sync/v1/* Bearer RAG_SYNC_TOKEN<br/>in-process Qdrant apply"]
  cli["scripts/rag-publish.py + rag-apply-release.sh<br/>DR / baseline"]
  reader["Reader APP_MODE=reader"]

  ingester -->|"happy path"| live --> reader
  ingester -->|"DR escape"| cli --> reader
```

**Happy path:** `rag/publish/diff_push.py` + reader `rag/publish/sync_api.py` — chunked manifest/blobs/points, then `apply_qdrant_release_with_client` on the reader's open client (no second `QdrantClient(path=)`). **DR:** stop reader, `apply.py` with `qdrant/points.jsonl`, or full `qdrant/` rsync after both processes exit. Details: [SPLIT_DEPLOY.md](./SPLIT_DEPLOY.md).

**Assumption:** Split production hostnames (`art-nouveau-rag*.animarium.ai`) in deploy docs are planned targets, not necessarily routed in DNS today.

## System context

```mermaid
flowchart TB
  subgraph clients["Clients"]
    agents["MCP agents Bearer"]
    httpW["HTTP writers Bearer/Google"]
    httpR["HTTP readers no auth"]
    ui["Browser Google session"]
  end

  subgraph ingester["Ingester or monolith APP_MODE ingester|all"]
    I["FastAPI + FastMCP<br/>writes enabled"]
  end

  subgraph reader["Reader APP_MODE reader"]
    R["FastAPI + FastMCP<br/>read tools only"]
  end

  novita["api.novita.ai embeddings"]
  hf["Hugging Face ONNX"]
  google["Google OAuth"]
  diskW[("Writer /data/rag")]
  diskR[("Reader /data/rag")]

  httpW --> I
  agents --> I
  agents --> R
  httpR --> R
  ui --> I
  ui --> R
  I --> novita
  I --> hf
  R --> novita
  R --> hf
  I --> google
  R --> google
  I --> diskW
  R --> diskR
```

**Assumption:** An HTTPS edge (Railway or similar reverse proxy) sits in front of the listen port in production. Nothing in the repository terminates TLS. README says to mount a Railway volume at `/data`; there is no Railway config file in the repository.

## Component and module overview

```text
main.py                 # monolith entrypoint (APP_MODE=all)
reader_main.py          # sets APP_MODE=reader before create_app()
ingester_main.py        # sets APP_MODE=ingester before create_app()
rag/
  app_mode.py           # APP_MODE, health flags, mcp_include_write_tools
  app.py                # FastAPI factory, FastMCP mount, UI, Google session, lifespan
  routes.py             # HTTP API
  admin_routes.py       # /api/admin (Google session)
  google_oauth.py       # /auth/* (login page includes Czech node-info block)
  node_info.py          # RAG_NODES catalog, /node-info payload, optional write guard
  mcp_tools.py          # FastMCP tools
  chunked_upload.py     # uploads/{upload_id} staging
  asgi_shutdown.py      # complete MCP SSE responses on shutdown
  storage.py            # originals + processed + index.json
  processing.py         # PDF/text/GeoJSON extract + chunk
  pdf_images.py         # PyMuPDF embedded image extraction
  ocr.py                # local Tesseract OCR
  geojson.py            # generic GeoJSON → RAG text
  remote.py             # fetch remote JSON (GitHub blob → raw)
  auth.py               # inbound bearer for /ingest-json, /mcp, embedding REST
  embeddings.py         # Novita HTTP ingest and/or local FastEmbed BGE-M3
  image_embed.py        # local CLIP for image_vector
  ingest.py             # persist + embed + upsert pipeline
  geo_refined.py        # geo_refined Pydantic schema and prefer-refined helpers
  geo_index.py          # refine_geo / refine_geo_batch persistence
  document_delete.py    # remove one document from disk + Qdrant
  doc_locks.py          # process-local per-doc_id lock (sorted unique IDs)
  document_replace.py   # in-place text replace + versions/{doc_id} snapshots
  vectorstore.py        # local Qdrant open/create named vectors
  accounting.py         # /data/accnt rollups
  logging_setup.py      # rag logger + ring buffer
  config.py             # constants and env helpers
  publish/              # release manifest, file diff, apply (no Qdrant upsert yet)
scripts/rag-publish.py  # CLI: build release from ingester root
scripts/rag-apply-release.sh  # CLI: apply release on reader (stop process first)
static/                 # RAG console
```

| Component | Where | Role |
| --- | --- | --- |
| FastAPI app `Lightweight RAG Engine` | `rag.app.create_app()` | HTTP API (see [HTTP API](#http-api)). FastAPI also exposes default `/docs`, `/redoc`, `/openapi.json` (not disabled). |
| FastMCP server `Client RAG Node` | `rag.app.create_app()` | `stateless_http=True`, `streamable_http_path="/"`, mounted at `/mcp` behind `McpBearerAuth` and `CompleteResponseOnExit`. FastAPI lifespan enters the MCP app lifespan and closes Qdrant on shutdown. |
| RAG console | `static/` + `google_oauth.py` + `admin_routes.py` | Google-gated UI at `/ui/`; admin JSON under `/api/admin`. |
| `get_ingest_embeddings()` / `get_query_embedding()` | `rag/embeddings.py` | Ingest: Novita or FastEmbed BGE-M3. Query: Novita or FastEmbed per `EMBEDDING_PROVIDER_QUERY` (reader defaults to Novita). Startup calls `validate_embedding_configuration()`. |
| CLIP `embed_image_paths` / `embed_image_query` | `rag/image_embed.py` | Optional `image_vector` (512-dim) when `IMAGE_EMBEDDING_ENABLED=true`. |
| `RagStorage` | `rag/storage.py` | Filesystem catalog under `RAG_DATA_ROOT` (originals, processed, versions, Qdrant path). |
| `ChunkedUploadStore` | `rag/chunked_upload.py` | Staging under `{RAG_DATA_ROOT}/uploads`. |
| Qdrant | `rag/vectorstore.py`, `rag/qdrant_backend.py` | Default embedded `QdrantClient(path=storage.qdrant_dir)`. `QDRANT_MODE=server` uses `QDRANT_URL` (default `http://127.0.0.1:6333`). Collection `client_domain_knowledge`, cosine, named vectors `text_vector` (1024) and `image_vector` (512). Server mmap: vectors/HNSW/payload/indexes `on_disk` + `memory=cold`. |
| Uvicorn | `main.py` `__main__` and Docker `CMD` | `host=HOST` (`0.0.0.0`), `port=PORT` (`os.getenv("PORT", "8080")`), `proxy_headers=True`, `timeout_graceful_shutdown=15`. |
| Tests | `tests/` | pytest; `RAG_SKIP_DEFAULT_APP=1` so `main.py` does not lock the production Qdrant path. |
| Container images | `Dockerfile`, `Dockerfile.reader`, `Dockerfile.ingester` | Monolith: Tesseract + FastEmbed. Reader: no Tesseract/FastEmbed, `APP_MODE=reader`, default Novita query. Ingester: Tesseract + FastEmbed, `APP_MODE=ingester`. All `EXPOSE 8080`, `ENV RAG_DATA_ROOT=/data/rag`. No `VOLUME` instruction. |

```mermaid
flowchart TB
  subgraph process["OS process: python main.py"]
    uvicorn["uvicorn 0.0.0.0:PORT"]
    fastapi["FastAPI: Lightweight RAG Engine"]
    mcp["FastMCP: Client RAG Node<br/>mounted at /mcp"]
    routes["rag.routes"]
    admin["rag.admin_routes"]
    oauth["rag.google_oauth"]
    tools["rag.mcp_tools"]
    ingest["rag.ingest"]
    deleteDoc["rag.document_delete"]
    replaceDoc["rag.document_replace"]
    chunks["rag.chunked_upload"]
    proc["rag.processing"]
    embed["rag.embeddings"]
    clip["rag.image_embed"]
    storage["rag.storage.RagStorage"]
    qdrant["QdrantClient path= or url="]
    uvicorn --> fastapi
    fastapi --> routes
    fastapi --> admin
    fastapi --> oauth
    fastapi --> mcp
    mcp --> tools
    routes --> ingest
    routes --> deleteDoc
    routes --> replaceDoc
    routes --> chunks
    replaceDoc --> storage
    replaceDoc --> qdrant
    deleteDoc --> storage
    deleteDoc --> qdrant
    tools --> ingest
    tools --> storage
    tools --> embed
    tools --> clip
    tools --> qdrant
    ingest --> proc
    ingest --> storage
    ingest --> embed
    ingest --> clip
    ingest --> qdrant
    chunks --> storage
  end
  disk[("/data/rag and /data/accnt")]
  novita["https://api.novita.ai/openai/v1/embeddings"]
  hf["Hugging Face Hub ONNX"]
  storage --> disk
  qdrant --> disk
  embed -->|"HTTPS POST when ingest=novita"| novita
  embed -->|"local ONNX query always"| hf
  clip -->|"local ONNX if enabled"| hf
```

`mcp` and FastAPI share one process, one `RagStorage`, one `ChunkedUploadStore`, one accounting store, and one Qdrant client created in `create_app()`. There is no separate database container. Qdrant is opened once at app construction so uvicorn does not take the local-path lock twice (`main.py` comment). Lifespan closes the Qdrant client on shutdown.

## HTTP API

**By mode:** Reader serves all **GET** catalog/health/node-info routes and authenticated read paths (`GET /images/...`, versions list). Mutating routes (`POST`/`PUT`/`PATCH`/`DELETE` upload, `/ingest-json`, `/documents/...` writes) return **403** on `APP_MODE=reader`. Ingester and `all` expose the full table below (subject to bearer/Google auth and optional `RAG_ENFORCE_NODE_ROLE`).

From `rag/routes.py`, `rag/app.py`, `rag/google_oauth.py`, and `rag/admin_routes.py`:

| Method | Path | Auth | Behavior |
| --- | --- | --- | --- |
| `GET` | `/health` | None | Liveness JSON: `status`, data root, embeddings, `app_mode`, `release_id`, `catalog_doc_count`, `qdrant_points`, `qdrant_backend`, `qdrant_ready`, `warm`, `scan_capped`, helper flags. **503** `degraded` when Qdrant is not ready or warmup is on and `warm` is false. No Novita/NVIDIA/OpenRouter calls or key material |
| `GET` | `/node-info` | None | This instance (name, public URL, optional Railway service/region/environment), catalog of nodes with Czech roles (`ZÁPIS` / `ČTENÍ` / `STOP`). No secrets |
| `POST` | `/upload` | Bearer MCP/RAG or Google | PDF, TXT, Markdown, JSON, or GeoJSON → persist + index |
| `POST` | `/upload/init` | same as `/upload` | Start chunked session; returns `upload_id`, `chunk_size`, `chunk_count`, `expires_at` |
| `PUT` | `/upload/{upload_id}/chunks/{index}` | same | Store one raw chunk; idempotent for identical bytes; optional `X-Chunk-SHA256` |
| `GET` | `/upload/{upload_id}` | same | Progress (`received_indexes`, `bytes_received`, `complete`) |
| `POST` | `/upload/{upload_id}/complete` | same | Verify whole-file SHA-256, assemble, ingest from the on-disk path, delete staging. `?async=1` or `Prefer: respond-async` → **202** `{job_id, status, status_url}` |
| `GET` | `/upload/jobs/{job_id}` | same | Poll async complete: `processing` / `ready` / `failed` |
| `DELETE` | `/upload/{upload_id}` | same | Abort staging; `204` or `404` |
| `POST` | `/upload-pdf` | same as `/upload` | PDF-only alias |
| `POST` | `/upload-media` | Bearer MCP/RAG (410 by default) | Legacy store under `originals/{uuid}/`; **not** indexed; 50 MiB cap when enabled |
| `POST` | `/ingest-json` | Bearer `RAG_API_TOKEN` | Body `{"url": "..."}`; fetch remote GeoJSON/JSON and index feature attributes (coordinates skipped) |
| `GET` | `/documents` | Bearer MCP/RAG or `MCP_READ_TOKEN` | Catalog from `index.json`; 401/503 without token |
| `GET` | `/documents/{doc_id}` | same | Metadata |
| `GET` | `/documents/{doc_id}/text` | same | Processed full text from disk (no re-parse, no embedding call) |
| `PUT` | `/documents/{doc_id}/content` | same as `/upload` | Replace indexed text in place (same `doc_id`), archive previous version, re-chunk/re-embed. Required `reason`. `dry_run` previews. Identical content is a no-op. `200` / `400` / `404`; `401`/`503` |
| `GET` | `/documents/{doc_id}/versions` | Bearer MCP/RAG or `MCP_READ_TOKEN` | List archived versions (no full text unless `include_text=true`). `200` / `404`; `401`/`503` |
| `POST` | `/documents/{doc_id}/versions/{n}/restore` | same as `/upload` | Restore version `n` via the same safe replace path (archives current first). Required `reason`. `200` / `400` / `404`; `401`/`503` |
| `PATCH` | `/documents/{doc_id}` | same as `/upload` | In-place metadata edit (`filename`, `extra`). Catalog + Qdrant `set_payload` only. `200` updated; `400`/`404`; `401`/`503` |
| `PATCH` | `/documents/{doc_id}/metadata` | same as `/upload` | Verification fields (`set_payload` / JSON `null` delete). Lifecycle field is `doc_status` (catalog ingest `status` stays `ready`). Link fields are **400**. `doc_status` null/`active` while linked is **400**. `200` includes `updated_fields`, `deleted_fields`, `truncated`; `400`/`404`; `401`/`503` |
| `PATCH` | `/documents/{doc_id}/figures/metadata` | same as `/upload` | Bulk per-figure provenance via `set_payload`. Match by `image_id`; optional page / `figure_id` / `crop_index`. Unknown IDs are `not_found`. No re-embed. `200` / `400` / `404`; `401`/`503` |
| `POST` | `/documents/{doc_id}/supersede` | same as `/upload` | Atomic both-sides link: old `superseded_by` + `doc_status=superseded`, new `supersedes` list. Optional `correction_note` (truncated at 500). Cycles/self/overwrite/hidden replacement **400**; missing new ID **404**. Second-write failure rolls back the first. No re-embed |
| `POST` | `/documents/{doc_id}/unsupersede` | same as `/upload` | Atomic unlink: clear old `superseded_by` and remove old from new `supersedes`. Deletes `doc_status` only when it is `superseded` (keeps `retracted`). Leaves `correction_note` and verification. Idempotent |
| `DELETE` | `/documents/{doc_id}` | same as `/upload` | Remove files (including `images/` and `versions/{doc_id}/`), catalog row, and Qdrant points. `200` `{"status":"deleted","doc_id","filename","chunks_removed"}`; `409` `{message, linked_ids}` if supersession links remain; `404` if missing; `401`/`503` if unauthorized |
| `GET` | `/images/{doc_id}/{image_id}` | same as `/upload` | PDF image bytes. Policy: [ADR §2.2](./adr/media-server-provenance.md) (2026-12-03). **Gap:** **403** if `license_status` empty/hidden or `license_id` Copyright/Unknown (`image_visibility.py`); `413` if >50 MiB |
| `GET` | `/` | None | Redirect to `/ui/` |
| `GET` | `/ui/` | Google session | RAG console; redirects to `/auth/login` if unsigned-in, or `?error=not_configured` if OAuth env is missing |
| `GET` | `/auth/*` | mixed | Google OAuth login, callback, logout, `/auth/me` (session), `/auth/status` (public) |
| `GET` | `/api/admin/status` | Google session | Service, volume sizes, MCP tools, embedding providers, Qdrant stats |
| `GET` | `/api/admin/documents` | Google session | Catalog with disk sizes |
| `GET` | `/api/admin/documents/{doc_id}` | Google session | Metadata, text/chunk previews |
| `GET` | `/api/admin/volume` | Google session | Top-level data-root listing |
| `GET` | `/api/admin/mcp` | Google session | MCP mount + tool descriptions |
| `GET` | `/api/admin/logs` | Google session | In-memory log ring buffer |
| `GET` | `/api/admin/accounts` | Google session | Daily accounting rollups |
| `GET` | `/api/admin/accounts/{date}` | Google session | One UTC day; optional `include_events` |

Chunked-upload errors: `400` validation, `404` unknown session, `409` chunk conflict, `410` expired.

There is **no REST search** endpoint. Similarity search is MCP-only
(`search_domain_knowledge`, `search_images`, `chat_helper`). Those tools, plus
`list_image_records` and `list_geo_refinements`, omit
`doc_status=superseded` / `retracted` by default (`include_superseded=true` includes them;
missing `doc_status` counts as active). Direct `GET /documents/{doc_id}` and `get_document_text` still
return superseded/retracted documents. There is no HTTP reindex route. In-place text replace is
`PUT /documents/{doc_id}/content` (not a full PDF re-extract).
`rag.document_delete.delete_document` rejects with `DocumentLinkedError` when
`superseded_by` / `supersedes` still reference the ID, otherwise deletes Qdrant
points by `payload.doc_id` then calls `RagStorage.remove_document_files` (including
`versions/{doc_id}/`). Concurrent supersede/unsupersede, `PATCH /metadata`, DELETE, and
content replace/restore take `rag.doc_locks.doc_lock(*doc_ids)` (sorted per-ID
`threading.RLock`).
`rag.document_replace.replace_document_content` archives processed fulltext under
`{RAG_DATA_ROOT}/versions/{doc_id}/`, inserts new `pdf_chunk` points, then deletes the old
text-chunk points (rollback deletes the new points on embed/upsert failure). Leftover old
IDs after commit return `cleanup_pending` instead of 500. `pdf_image` / `pdf_figure` points
and `locality_links` rows are preserved (`affected_locality_links`; re-link needed).
`restore_document_version` uses the same path. Version snapshots are **not** replicated
between RAG nodes. `doc_lock(*doc_ids)` in `rag/doc_locks.py` serializes replace, restore,
metadata PATCH, and DELETE **inside one process**.
`rag.document_patch.patch_document` updates catalog metadata and matching Qdrant payloads with
`set_payload` only (no re-embedding). `patch_document_metadata` writes RAGloader verification
fields the same way (chunks get full fields including `verification[]`; `pdf_figure` /
`pdf_image` points get only `figure_payload_fields` — flat keys, no nested `verification[]`).
`rag.figure_metadata.patch_figures_metadata` (`PATCH /documents/{doc_id}/figures/metadata`,
MCP `update_figure_metadata`) patches per-figure provenance (`source_url`, `license_id`,
`attribution_text`, `license_status`, `media_asset_id`, `caption`) by `image_id` without
re-embedding. Unknown `image_id` values are per-item `not_found` (HTTP 200); repeating the
same body is `unchanged`. Fail-closed binary serving is unchanged.

**JSON `null` deletes (HTTP and MCP `update_document_metadata`).** Non-null values use
`set_payload` on chunk/image and figure points and merge into catalog `extra`. A JSON `null` on a
whitelist key (`DELETABLE_VERIFICATION_FIELDS` in `rag/verification_meta.py`) runs Qdrant
`delete_payload` on all points for that `doc_id` and `pop`s the key from catalog `extra`. Whitelist:
`verification`, `verification_status`, `verified_by`, `verified_at`, `verified_source_url`,
`verified_quote`, `reliability`, `source_axis`, `source_key`, `content_hash`, `overeni_souhrn`,
`qg_trida`, `qg_flagy`, `qg_verze`, `doc_status`, `correction_note`.
`source_key` and `content_hash` may be nulled only in the same body as `verification: null` (full
verification rollback); otherwise **400**. `qg_trida` / `qg_flagy` / `qg_verze` / `doc_status` /
`correction_note` are plain deletes (`doc_status=superseded` still requires `superseded_by`;
`doc_status=retracted` requires `correction_note`; `doc_status` null/`active` while
`superseded_by` is set is **400**, use unsupersede). `superseded_by` / `supersedes` (set or `null`)
are **400** pointing at `POST /documents/{doc_id}/supersede` and `POST /documents/{doc_id}/unsupersede`.
Null on any other field (including `tags`, `obec_kod`, `gps_presnost`, `extrakce_model`, `fakt_ref`)
is **400**. Success responses
include `deleted_fields`; vectors and `doc_id` are untouched. Same Bearer MCP/RAG or Google session
as `POST /upload` / `DELETE`. Operating convention (outside this repository): RAGloader logs each deletion
to `rag-changes.jsonl` with action `metadata_unset` and the field list.

```json
PATCH /documents/{doc_id}/metadata
{"verified_by": null}

→ {"status":"updated","doc_id":"…","deleted_fields":["verified_by"],"updated_fields":[],"points_updated":3,"figures_updated":0,"truncated":[],"meta":{…}}
```

## Exposed MCP tools, resources, and prompts

From `rag/mcp_tools.py`, registered in `create_app()` and served at **`/mcp`** (Streamable HTTP).
`streamable_http_path="/"` so the MCP endpoint is the mount root `/mcp`, not `/mcp/mcp`.
Every `/mcp` HTTP request requires Bearer `MCP_API_TOKEN` or fallback `RAG_API_TOKEN`
(`McpBearerAuth`; 401 invalid, 503 unset). When `MCP_READ_TOKEN` is set, that Bearer is also
accepted as read-only: `tools/list` matches the Reader column below and write `tools/call` is a
JSON-RPC error with HTTP 403 (even if `APP_MODE` is `ingester` / `all`).
`MCP_READ_TOKEN` never authorizes HTTP write routes.

`register_mcp_tools(..., include_write_tools=...)` omits write tools entirely when `APP_MODE=reader` (`mcp_include_write_tools()`). `/api/admin/mcp` and `app.state.mcp_tools` list only registered names.

| Tool | Reader | Ingester / `all` |
| --- | --- | --- |
| `list_documents`, `get_document_text`, `get_document_chunks`, `get_document_images` | Yes | Yes |
| `get_image`, `get_page_image`, `get_page_highlights` | Yes | Yes |
| `search_domain_knowledge`, `search_images`, `chat_helper` | Yes | Yes |
| `search_with_context`, `get_document_context`, `search_catalog_documents` | Yes | Yes |
| `list_links`, `link_stats`, `list_image_records`, `list_geo_refinements`, `image_record_stats` | Yes | Yes |
| `ingest_text`, `update_document`, `update_document_metadata`, `update_figure_metadata` | **No** | Yes |
| `supersede_document`, `unsupersede_document` | **No** | Yes |
| `link_locality`, `verify_link`, `sync_links_to_trails` | **No** | Yes |
| `verify_image_record`, `reindex_figures` | **No** | Yes |
| `refine_geo`, `refine_geo_batch` | **No** | Yes |

Resources and prompts: none.

HTTP mutating routes follow the same split: reader returns **403** before handlers run (except `/sync/v1/*` with `RAG_SYNC_TOKEN` when sync is enabled); ingester and monolith accept Bearer/Google on write routes unless `RAG_ENFORCE_NODE_ROLE` blocks a ČTENÍ catalog match.

Tool behavior:

- `list_documents`: JSON of `storage.list_documents(since=)`, or `"No documents stored."` when the catalog is empty and `since` is omitted. `since` is an ISO-8601 timestamp compared inclusively to `uploaded_at`.
- `get_document_text` / `get_document_chunks`: disk reads of processed artifacts; missing ID returns a not-found string
- `get_document_images`: JSON of `DocumentMeta.images` plus optional public URL from `PUBLIC_BASE_URL`
- `get_image`: inline MCP image up to 5 MiB; larger files return a fetch hint (`PUBLIC_BASE_URL/images/...` or a relative path)
- `ingest_text`: if the filename is not a supported suffix, appends `.txt`; calls `ingest_bytes`; returns JSON, a structured `{error: ingest_busy, retry_after}` object when the ingest slot is full, or `"Error ingesting text: ..."`
- `update_document`: calls `patch_document`; empty `filename` leaves the name unchanged; `extra` merges custom keys (`null` removes). Missing ID or invalid fields return `"Error update_document: ..."`
- `update_document_metadata`: calls `patch_document_metadata`; writes `reliability` /
  `verification[]` / `qg_verze` / `overeni_souhrn` / `doc_status` / `correction_note`.
  `overeni_souhrn` is a GPS verification log (max 300 characters). Trails visitor blurbs
  read `## Shrnutí` / `## Popisek` / prose instead. JSON `null`
  on a whitelist key deletes it (`deleted_fields`). `superseded_by` / `supersedes` are rejected.
  Response JSON includes `truncated` field paths when values were clipped.
  Missing ID or invalid fields return an error string.
- `update_figure_metadata`: calls `patch_figures_metadata`; matches by `image_id` (optional
  0-based `page` / `page_number`, `figure_id`, `crop_index`). Allowed fields:
  `source_url`, `license_id`, `attribution_text`, `license_status`, `media_asset_id`,
  `caption`. Unknown IDs are `not_found` items; missing documents return an error string.
  No re-embed.
- `supersede_document` / `unsupersede_document`: atomic both-sides link / unlink with rollback if
  the second write fails; replacement must not be superseded/retracted; unsupersede keeps
  `doc_status=retracted`; no reverse-link auto-write beyond the pair; no re-embed.
- `search_domain_knowledge`: `get_query_embedding` (Novita or FastEmbed per query provider) → `search_similar` on
  `text_vector` with optional `obec_id` / `cast_obce` payload filter on denormalized
  `localities` / `cast_obce` arrays and a default `doc_status` must_not filter for
  superseded/retracted → format `Source:` / `Content:` blocks (OCR image hits included
  when they have text vectors); empty → `"No relevant facts found."`; exceptions →
  `"Error executing RAG search: ..."` JSON hits include `page` (alias of 0-based
  `page_number`) and `source_url`, falling back to document-level `source_url`
  when the chunk or `pdf_figure` payload has none.
- `chat_helper`: async MCP JSON helper. Retrieve (same `text_vector` path as
  `search_domain_knowledge`) → prepaid Novita `baai/bge-reranker-v2-m3` when
  configured → leftover neighbors as `related_facts`. Optional Gateway
  `vmc/cheap` phrasing is off unless `CHAT_HELPER_CHAT=1` and `use_chat=true`.
  Runs off the event loop. No REST route. Empty query still returns JSON
  `status=ok` with empty hits.
- `search_images`: requires `IMAGE_EMBEDDING_ENABLED=true`; CLIP text tower → `image_vector`; `hybrid=true` RRF-merges CLIP hits with `pdf_image` text hits; same `doc_status` default exclusion
- `search_with_context`: same vector path as `search_domain_knowledge`, always JSON; each hit adds optional catalog, versions index (no fulltext), locality links, supersession-related docs, and neighbor chunks from disk (`rag/search_context.py`)
- `get_document_context` / `search_catalog_documents`: reader-local only (no embeddings); catalog substring search optionally wraps the same context bundle
- `link_locality` / `verify_link`: when `TRAILS_API_URL` and `TRAILS_API_TOKEN` are set, forward to TrailsAssemblage `POST /locality-links` and `PATCH /locality-links/{id}/verify`. Failures retry with backoff then land in `{RAG_DATA_ROOT}/trails_outbox.json`; MCP tools still succeed. Unset env leaves tools unchanged.
- `sync_links_to_trails`: idempotent backfill of all `locality_links` points; `dry_run` counts without HTTP.
- `refine_geo`: validates a `geo_refined` object (Pydantic, `extra=forbid`) and `set_payload`s it onto document metadata and/or Qdrant image/chunk points.
  The model has `note` and the coordinate fields; it has no `ulice` or `address` key.
  Never writes original `lat`/`lon`.
  `dry_run=true` (default) returns old vs new.
  Repeat writes of the same object are idempotent; a changed object is appended to `geo_refined_history`.
  Same `/mcp` bearer as `link_locality`.
  Not forwarded to Trails.
  Trails may read a street-like `note` when `precision` is `building` or `street` ([caption consumer](#trails-caption-consumer)).
- `refine_geo_batch`: pages of ≤200 `{doc_id, chunk_index?, image_id?, geo_refined}` items; per-item `ok` / `would_change` / `changed` / `error`. One invalid item does not abort the rest. Whole-call error if empty or oversize.
- `list_geo_refinements`: scroll Qdrant + document catalog for stored `geo_refined`; filter precision/status/confidence_level/needs_refinement/verified/doc_id; `limit`/`offset` pagination.

No stdio MCP entrypoint (`mcp.run()` is not called). Tests post JSON-RPC `initialize` / `tools/list` to `/mcp/`.

### Trails caption consumer

TrailsAssemblage [#63](https://github.com/mkrejp/TrailsAssemblage/pull/63) / [#64](https://github.com/mkrejp/TrailsAssemblage/pull/64), live on `https://trail.animarium.ai`, builds trail stop captions on the Trails side. `POST /catalog/objects/captions` GETs this process:

- `GET /documents/{doc_id}` (catalog metadata, including `geo_refined` when stored)
- `GET /documents/{doc_id}/text` (processed full text)

Auth on those routes is none, so the reader can serve them with `RAG_READER_URL` and no MCP token.
Street text is `**Ulice:**` / `**Adresa:**` in that Markdown, or a street-like `geo_refined.note` when `precision` is `building` or `street`.
Method notes (Wikidata P625) and Wikidata `Q…` IDs are not streets.
The short description is Trails-side extractive text from `## Shrnutí`, then `## Popisek` / `## Popis`, then the first prose sentence (`**Popis:**` wins when the Markdown has it).
`overeni_souhrn` stays the GPS verification log.

Search hits keep `lat` / `lon` / `geo_source` / `geo_refined`. This repository does not add `street_address`, `short_description`, `ulice`, or `address` to hits or to `GeoRefined`. Optional Trails sentence ranking (`TRAILS_CAPTION_EMBED=1`) is a Novita `baai/bge-m3` call inside Trails. Search and Ask do not call the caption route. Detail: [README](../README.md#trails-caption-consumer).

## RAG pipeline

Indexed text is **retrieval + embedding**.
Production embeddings and `chat_helper` rerank stay prepaid Novita (or local FastEmbed ONNX for embeddings).
Two chat calls exist and stay off unless configured: Gateway `vmc/cheap` phrasing inside `chat_helper`, and ingester `pdf_figure` summaries (`FIGURE_SUMMARY_LLM`, default `off`).
Neither call writes vectors.
Trails captions are computed in Trails from the document GET above.
See [Embedding connectivity](./CONNECTIVITY.md#embedding-connectivity).
Cursor-hosted Grok is used **outside** this process (GitHub PRs, hunting, ingester loads).
Reader search, Trails search, and GeoServer stay on Novita or Hugging Face ONNX ([inference roles](./adr/inference-roles.md)).

### Ingestion

Shared path: `rag.ingest.ingest_path` (HTTP `/upload`, `/upload-pdf`, chunked `/upload/{id}/complete`) and `ingest_bytes` (MCP `ingest_text`, `/ingest-json`). See [ingest worker](./ingest-worker.md).

1. Require a filename; reject unsupported types (`ValueError` → HTTP 400 on REST). Stream uploads to disk (512 MiB cap).
2. SHA-256 the file (streaming). If `skip_duplicate` (default true) and a **ready** digest is already in the catalog, return `status: exists` with `reused: true` and **do not** re-embed. Failed ingests of the same bytes repair in place.
3. Allocate `doc_id = uuid4()` (or reuse the failed row). Catalog `status=indexing` until every phase succeeds.
4. `save_original_from_path`: copy under `originals/{doc_id}/{Path(filename).name}` (basename only).
5. `process_document_path`: extract + chunk (~1000 characters, page-aware for PDFs opened from path).
6. For PDFs: extract embedded images (skip smaller than 64×64 px or 4 KiB), OCR, write under `processed/{doc_id}/images/`.
7. Write `processed/{doc_id}/fulltext.txt`, `chunks.json`, `meta.json`; upsert `index.json`.
8. Embed chunk texts and OCR summaries with `get_ingest_embeddings` (Novita/FastEmbed in `RAG_EMBED_BATCH=32` slices).
9. Optional CLIP vision vectors when `IMAGE_EMBEDDING_ENABLED=true`.
10. Upsert named-vector `PointStruct`s. Chunk point id: `uuid5(NAMESPACE_URL, f"{doc_id}:{chunk_index}")`. Image point id: `uuid5(NAMESPACE_URL, f"{doc_id}:img:{image_id}")`.
11. Chunk payload: `source_type=pdf_chunk`, `text`/`content_summary`, `source`/`parent_document`, `doc_id`, `page_number`, `chunk_index`, `sha256`, optional `source_url`. Image payload: `source_type=pdf_image` plus `image_id`, `file_path`, `page_number`.

Supported types (`rag/processing.py`): `.pdf`; `.txt`, `.md`, `.markdown`, `.text`; `.json`, `.geojson`. PDFs use `pypdf.PdfReader(path)` / `fitz.open(path)`. Text is decoded as utf-8, utf-8-sig, then latin-1, then utf-8 with replacement. JSON/GeoJSON is turned into per-feature text records via `rag.geojson` (attributes only; coordinate rings are omitted).

Chunking: page segments are concatenated until over `DEFAULT_CHUNK_SIZE` (1000 characters); oversize segments are sliced at 1000 chars. No overlap, no token counting. Each chunk stores the page index of the segment currently being accumulated. Empty extractable text yields zero chunks and no upsert (HTTP still `status: Success`).

### In-place content replace

`rag.document_replace.replace_document_content` (HTTP `PUT /documents/{doc_id}/content` and restore):

1. Reject unknown `doc_id` (404) and empty `reason` / `content` (400).
2. Re-chunk the new UTF-8 text with the same `process_document` / `DEFAULT_CHUNK_SIZE` path. PDFs are processed as `.txt` so restore of extracted fulltext does not need valid PDF bytes. JSON/GeoJSON is parsed when valid.
3. Identical processed-text SHA-256 returns `status: unchanged` (no version, no writes).
4. `dry_run=true` returns old/new hashes, chunk counts, `next_version`, `dropped_chunk_fields`, and `affected_locality_links` without writing.
5. Archive current fulltext under `{RAG_DATA_ROOT}/versions/{doc_id}/vNNNN/` (`manifest.json` + `fulltext.txt`) and append `versions/{doc_id}/index.json`. Snapshots live only on this node's `{RAG_DATA_ROOT}` volume (not copied to the peer node).
6. Embed with `get_ingest_embeddings` (same ingest backend as upload). Insert new `pdf_chunk` points with IDs `uuid5(NAMESPACE_URL, f"{doc_id}:g{generation}:{chunk_index}")`. These IDs are **not** `stable_point_id(doc_id, chunk_index)`; geo refine and locality denormalize fall back to payload `doc_id` + `chunk_index`.
7. Write processed fulltext/chunks/meta (`content_hash` + `updated_at`). Overwrite text/JSON originals; leave PDF originals and `images/` in place.
8. Delete the previous text-chunk point IDs (retry, then `cleanup_pending` + leftover IDs on failure). `pdf_image` / `pdf_figure` points stay; `content_hash` and `updated_at` (figure `sha256` too) are `set_payload`'d. `locality_links` are counted, not deleted.
9. On embed/upsert/processed-write failure: delete the new point IDs, restore previous processed files, drop the unused version snapshot.
10. Payload preservation: catalog `meta.extra` plus keys identical on every old chunk. Differing per-chunk keys are listed as `dropped_chunk_fields` and are not copied from the first chunk.
11. Holds `doc_lock(doc_id)` (process-local, shared with `PATCH /documents/{doc_id}/metadata` and `DELETE /documents/{doc_id}`).

`POST /documents/{doc_id}/versions/{n}/restore` archives the live text first, then runs this path with the saved fulltext. Version authorship is the Google session email when present, otherwise `bearer`.

`POST /upload-media` assigns a new `doc_id`, saves the original, and returns path + ID. It does not call `ingest_bytes` and does not add a catalog row.

Chunked upload (`POST /upload/init` … `complete`) stages parts under `{RAG_DATA_ROOT}/uploads/{upload_id}/`, verifies the client-supplied whole-file SHA-256 on complete, then calls `ingest_path` on the assembled file (deleted on success and failure). `?async=1` returns 202; poll `GET /upload/jobs/{job_id}`.

### Embeddings

See [Embedding connectivity](./CONNECTIVITY.md#embedding-connectivity) and [Embedding provider](./embedding-provider.md).

- Text collection size is always BGE-M3 **1024** (`text_vector`). CLIP `image_vector` is **512**.
- Query embeddings use `EMBEDDING_PROVIDER_QUERY` / `EMBEDDING_PROVIDER_SEARCH`: `novita` (HTTP, default in `reader` when unset) or `fastembed` (local ONNX). `validate_embedding_configuration()` requires both ingest and query providers to be supported 1024-dim backends.
- Missing Novita credentials on a Novita ingest or query call raise `ValueError` naming `BGE_M3_NOVITA_API_KEY`.
- FastEmbed needs no API key; first use downloads ~2.3GB ONNX.
- HTTP `_ingest_upload` maps any `ValueError` to **400** (filename/type checks and missing credentials).
- Other ingest failures become HTTP **500** `"Ingest failed: ..."`.
- MCP search and ingest tools catch exceptions and return error strings.

**Figure summaries (ingest only).** `rag/figure_summary.py` builds extractive `pdf_figure` summaries when `FIGURE_SUMMARY_LLM=off` (the default).
`novita` POSTs `https://api.novita.ai/openai/v1/chat/completions` with `NOVITA_API_KEY` (this path does not use the embedding key resolver).
`openrouter` POSTs OpenRouter chat with `OPENROUTER_API_KEY`, `provider.only` set from `FIGURE_SUMMARY_LLM_PROVIDER` (`novita` or `nvidia`, default `novita`), and model `FIGURE_SUMMARY_LLM_MODEL`, else `OPENROUTER_MODEL`, else `z-ai/glm-4.6`.
A missing key, HTTP error, or unparseable JSON returns the extractive summary.
Summaries do not write vectors.
[#68](https://github.com/mkrejp/fastmcp-rag-timer/pull/68) is lint-only on this path.
Leave the flag `off` on the production ingester unless Marek enables it.
Prepaid Novita `baai/bge-m3` remains the ingest/query embedding, and `baai/bge-reranker-v2-m3` remains `chat_helper` rerank.
NVIDIA NIM (`NVIDIA_NIM_API`, fallback `NVIDIA_API_KEY` / `NVIDIA_NIM_APU`) and OpenRouter BYOK (`scripts/openrouter_byok_sync.py` with `OPENROUTER_MANAGEMENT_KEY`, providers `nvidia` and `novita`) are development credentials.
They are not the embedding path.

### Vector store

- Default: `QdrantClient(path=str(storage.qdrant_dir))` — embedded on-disk (`QDRANT_MODE=embedded`).
- Optional server: `QDRANT_MODE=server` → `QdrantClient(url=QDRANT_URL)` (default
  `http://127.0.0.1:6333`, `QDRANT_PREFER_GRPC=0`). Reader and ingester images copy
  `qdrant/qdrant:v1.20.0`. `deploy/node-start.sh` starts it with `deploy/qdrant-reader.yaml`
  or `deploy/qdrant-ingester.yaml` when mode is `server`. `deploy/reader-start.sh` wraps the
  generic supervisor with `RAG_NODE_ENTRY=reader_main.py`.
- Default directory: `{RAG_DATA_ROOT}/qdrant` → `/data/rag/qdrant` in the image. Server data:
  `QDRANT_SERVER_DIR` (default `/data/qdrant-server`).
- Collection name (hardcoded): `client_domain_knowledge`.
- Named vectors: `text_vector` (1024, cosine) and `image_vector` (512, cosine). Server collections
  mmap vectors, HNSW, payload, and payload indexes (`on_disk` / `memory=cold`). Optimizer limits:
  2 segments, 1 optimizer thread, `max_segment_size` ~200 MB, `memmap_threshold` /
  `indexing_threshold` 10000 KB. Quantization default `none`; `QDRANT_QUANTIZATION=int8` uses
  `always_ram=false`. Search uses `SearchParams.hnsw_ef` (`QDRANT_HNSW_EF=128`). Dummy local-mode
  `ones(512)` `image_vector` values are omitted on server writes.
- Payload indexes on
  `source_type`, `doc_id`, `chunk_sha256`, `localities`, `cast_obce`, `image_id`, `source_key`
  (keyword), `verification_status` (keyword), `doc_status` (keyword), `reliability` (integer), and nested
  `geo_refined.{precision,status,confidence_level,needs_refinement,verified}`. Indexes are created
  idempotently at collection init (skip if the field already exists; no re-embed, no deletes). New
  ingests store empty `localities` / `cast_obce` arrays and `chunk_sha256` (hash of chunk text).
  Existing points are backfilled with `set_payload` only when `RAG_STARTUP_BACKFILL=1` (default off).
  `link_locality` denormalizes `obec_id` /
  `cast_obce` onto matching knowledge points. Optional `geo_refined` is written the same way (no
  collection recreate, no migration).
- Full-collection Python scrolls use `rag.qdrant_scan.iter_scrolled_points` with `RAG_SCAN_BATCH`
  (64). `RAG_SCAN_MAX_POINTS` is unlimited in embedded mode and 100000 in server mode. Hitting the
  cap logs a WARNING and sets `/health` `scan_capped`.
- Created in `open_qdrant()` if missing. Embedded: unnamed single-vector collections, or a marker /
  `embedding_backend.json` whose schema/dimensions do not match, are **deleted and recreated**
  (vectors in it are lost; files on disk are not). Server mode **raises** `QdrantSchemaMismatchError`
  and never calls `delete_collection`. Switching ingest provider (`novita` ↔ `fastembed`)
  at 1024-dim BGE-M3 does **not** recreate. Toggling `IMAGE_EMBEDDING_ENABLED` does not recreate.
- In-memory mode (`:memory:`) is not used.

### Retrieval

- `search_domain_knowledge`: query embedding (Novita or FastEmbed) → cosine search on `text_vector` with `limit` (default 3). Default Qdrant `must_not` on `doc_status` in `{superseded, retracted}`; `include_superseded=true` disables it.
  Optional `obec_id` / `cast_obce` filters on payload arrays. Hits may be PDF chunks or OCR image
  points. Citations use `parent_document`/`source`, `source_type`, `doc_id`, optional `page_number` /
  `image_id` / URL. When coordinates exist, JSON hits include preferred `lat`/`lon`, `geo_source`
  (`refined` if `geo_refined` is present else `original`), `geo_original`, and `geo_refined`.
- `search_images`: CLIP query → `image_vector` (default limit 5); optional hybrid RRF with OCR text hits. Optional `precision` / `needs_refinement` filters on `geo_refined`. Disabled unless `IMAGE_EMBEDDING_ENABLED=true`.
- Optional locality payload filters on search; no REST search. MCP
  `chat_helper` adds prepaid Novita rerank (and optional off-by-default
  Gateway phrasing). Geo write tools are MCP-only (same as `link_locality`).

### Timer / scheduling

**None.** There is no scheduler, cron, background task, or interval job. The repository name includes `timer`; that behavior is not implemented. Chunked-upload TTL is enforced when a session is read or written; `cleanup_expired()` also runs when a **new** session is created. There is no background sweeper.

Dockerfile installs `curl` (comment: healthchecks) and Tesseract. `GET /health` exists. There is no Docker `HEALTHCHECK` instruction.

## Runtime and request flow

Startup (`python main.py` or Docker `CMD`):

1. Unless `RAG_SKIP_DEFAULT_APP=1`, `main.py` calls `create_app()`.
2. `validate_embedding_configuration()` (ingest and query providers must both be `novita` or `fastembed` at 1024-dim).
3. Resolve `RAG_DATA_ROOT` (default `/data/rag`; Dockerfile sets the same) and `ACCNT_DATA_ROOT`.
4. `RagStorage.ensure_layout()` creates `originals/`, `processed/`, `qdrant/`, `versions/`, and empty `index.json`. `ChunkedUploadStore.ensure_layout()` creates `uploads/` and sweeps staging older than `RAG_UPLOAD_STAGING_TTL_SEC`.
5. Open Qdrant (`embedded` or `server`); create the named-vector collection if needed. Embedded may recreate on layout mismatch; server refuses `delete_collection`. Optional page-cache prefetch then stored-vector warmup; `/health` reports `warm`.
6. Build FastMCP with DNS-rebinding Host allow-list, register tools, `mcp.streamable_http_app()`.
7. FastAPI lifespan enters the MCP app’s lifespan; on exit it closes Qdrant.
8. Session middleware, HTTP routers, static `/ui`, mount `/mcp` with bearer + SSE-complete wrappers.
9. Uvicorn binds `0.0.0.0`:`PORT` (default 8080).

`uvicorn main:app` uses the module-level `app` so Qdrant is not opened a second time.

### HTTP: document ingest

```mermaid
sequenceDiagram
  actor Client
  participant Uvicorn
  participant Routes as rag.routes
  participant Ingest as ingest_bytes
  participant Storage as RagStorage
  participant Embed as get_ingest_embeddings
  participant Novita as api.novita.ai
  participant Qdrant

  Client->>Uvicorn: POST /upload multipart Bearer or Google
  Uvicorn->>Routes: upload_document()
  alt unsupported filename
    Routes-->>Client: 400
  else supported
    Routes->>Ingest: ingest_bytes(filename, data)
    Ingest->>Storage: sha256 lookup
    alt duplicate digest
      Ingest-->>Client: 200 status exists reused true
    else new document
      Ingest->>Storage: save_original + write_processed
      Ingest->>Embed: get_ingest_embeddings(chunks and OCR)
      alt ingest provider novita
        Embed->>Novita: POST /openai/v1/embeddings per text
        Novita-->>Embed: data[0].embedding length 1024
      else ingest provider fastembed
        Embed-->>Ingest: local BGE-M3 ONNX batch
      end
      Ingest->>Qdrant: upsert named-vector PointStruct
      Ingest-->>Client: 200 status Success doc_id chunks_indexed
    end
  end
```

### Typical MCP search

```mermaid
sequenceDiagram
  actor Agent as MCP client
  participant Auth as McpBearerAuth
  participant MCP as FastMCP /mcp
  participant Tool as search_domain_knowledge
  participant Embed as get_query_embedding
  participant FE as FastEmbed BGE-M3
  participant Novita as api.novita.ai
  participant Qdrant

  Agent->>Auth: Streamable HTTP tools/call Bearer
  alt missing or wrong token
    Auth-->>Agent: 401 or 503
  else authorized
    Auth->>MCP: pass
    MCP->>Tool: invoke query, limit=3
    Tool->>Embed: get_query_embedding(query)
    alt query provider fastembed
      Embed->>FE: local ONNX BAAI/bge-m3
      FE-->>Embed: 1024-dim vector
    else query provider novita
      Embed->>Novita: POST /openai/v1/embeddings
      Novita-->>Embed: 1024-dim vector
    end
    Tool->>Qdrant: query_points using text_vector
    Qdrant-->>Tool: points with payload
    alt hits
      Tool-->>Agent: Source/Content blocks joined by ---
    else no hits
      Tool-->>Agent: No relevant facts found.
    else exception
      Tool-->>Agent: Error executing RAG search: ...
    end
  end
```

`list_documents`, `get_document_text`, `get_document_chunks`, and `get_document_images` do not embed; they only read disk. `search_domain_knowledge` calls Novita only when `EMBEDDING_PROVIDER_QUERY=novita`.

## Configuration and environment variables

See the table in [README.md](../README.md#configuration) for every env var and default. Highlights:

| Name | Default / value | Used for |
| --- | --- | --- |
| `PORT` | `8080` | `uvicorn.run(..., port=PORT)` |
| `RAG_DATA_ROOT` | `/data/rag` | Originals, processed artifacts, Qdrant, uploads, caches, `index.json` |
| `QDRANT_MODE` | `embedded` | `embedded` (default, rollback) or `server` (localhost Qdrant 1.20) |
| `QDRANT_URL` | `http://127.0.0.1:6333` | HTTP URL when `QDRANT_MODE=server` |
| `QDRANT_HNSW_EF` | `128` | `SearchParams.hnsw_ef` in server mode |
| `QDRANT_QUANTIZATION` | `none` | `none` or `int8` (`always_ram=false`) |
| `QDRANT_PREFER_GRPC` | `0` | Client gRPC preference |
| `RAG_STARTUP_BACKFILL` | `0` | Payload `set_payload` backfill at start |
| `RAG_SCAN_BATCH` / `RAG_SCAN_MAX_POINTS` | `64` / unlimited embedded, `100000` server | Scroll batch / optional cap (`0`/`off` = unlimited). Cap hits log WARNING and `/health` `scan_capped` |
| `RAG_QDRANT_PREFETCH` / `RAG_QDRANT_PREFETCH_MAX_MB` | server on / `512` | Sequential mmap prefetch into page cache |
| `RAG_QDRANT_WARMUP` / `RAG_QDRANT_WARMUP_N` | server on / `30` | Stored-vector search warmup; `/health` `warm` |
| `ACCNT_DATA_ROOT` | `/data/accnt` | Accounting rollups |
| `EMBEDDING_PROVIDER` | unset → `novita` | Default for ingest/query when overrides are unset |
| `EMBEDDING_PROVIDER_INGEST` | falls back to default | `novita` or `fastembed` |
| `EMBEDDING_PROVIDER_QUERY` | `EMBEDDING_PROVIDER`, or **novita** when `APP_MODE=reader` and unset | Search (alias `EMBEDDING_PROVIDER_SEARCH`): `novita` or `fastembed` |
| `APP_MODE` / `RAG_APP_MODE` | `all` | `all` \| `reader` \| `ingester` (see [Process roles](#process-roles-app_mode)) |
| `RAG_API_TOKEN` | unset | Required for `/ingest-json`; fallback MCP/embed token |
| `MCP_API_TOKEN` | unset | Preferred token for `/mcp` and embedding REST |
| `MCP_READ_TOKEN` | unset | Optional read-only Bearer for `/mcp` only |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | unset | Enable `/ui` and `/api/admin` |

Not configurable without code changes:

| Item | Value |
| --- | --- |
| HTTP bind host | `HOST = "0.0.0.0"` |
| Collection | `client_domain_knowledge` |
| Vector layout | `text_vector` 1024 cosine + `image_vector` 512 cosine |
| Ingest embed model | Novita `baai/bge-m3` or FastEmbed `BAAI/bge-m3` |
| Query embed model | Novita `baai/bge-m3` or FastEmbed `BAAI/bge-m3` (env-selected) |
| CLIP models | `Qdrant/clip-ViT-B-32-vision` / `Qdrant/clip-ViT-B-32-text` |
| Novita embed URL | hardcoded `https://api.novita.ai/openai/v1/embeddings` |
| Novita embed timeout | 60 seconds |
| Chunk size | `DEFAULT_CHUNK_SIZE = 1000` characters |
| MCP server name | `Client RAG Node` |
| FastAPI title | `Lightweight RAG Engine` |
| MCP mount | `/mcp` |

There is no `.env` file, `.env.example`, or secret manager integration in the repository.

**Assumption:** If deployed on Railway, `PORT` is injected and honored, `BGE_M3_NOVITA_API_KEY` / `RAG_API_TOKEN` / `MCP_API_TOKEN` / `MCP_READ_TOKEN` / Google OAuth vars are service variables, a volume is mounted at `/data`, and public HTTPS is mapped to the container port.

## Build and deployment

| Artifact | `CMD` | Notes |
| --- | --- | --- |
| `Dockerfile` | `python main.py` | `ENV APP_MODE=all`; Tesseract + FastEmbed |
| `Dockerfile.reader` | `/app/deploy/reader-start.sh` | No Tesseract/FastEmbed; copies `qdrant/qdrant:v1.20.0`; `deploy/install-qdrant-runtime.sh` installs every `ldd` runtime lib and fails on `not found`; `QDRANT_MODE=embedded` by default; `EMBEDDING_PROVIDER_QUERY=novita` |
| `Dockerfile.ingester` | `/app/deploy/node-start.sh` | Tesseract + FastEmbed; copies `qdrant/qdrant:v1.20.0` with the same `ldd` runtime check; `QDRANT_MODE=embedded` by default; `RAG_NODE_ENTRY=ingester_main.py`; Novita ingest/query defaults |

Split deploy: [SPLIT_DEPLOY.md](./SPLIT_DEPLOY.md), [deploy/railway/README.md](../deploy/railway/README.md), [deploy/vps/docker-compose.yml](../deploy/vps/docker-compose.yml).

`Dockerfile` (monolith):

- Base: `python:3.11-slim-bookworm`
- Copies `uv` / `uvx` from `ghcr.io/astral-sh/uv:latest`
- `WORKDIR /app`
- `apt-get install curl tesseract-ocr tesseract-ocr-ces tesseract-ocr-eng`
- `uv pip install --system`: `fastapi`, `uvicorn`, `"mcp[cli]<2"` (comment: FastMCP lives in mcp 1.x; 2.x renames it to MCPServer), `pypdf`, `pymupdf`, `pillow`, `pytesseract`, `"qdrant-client>=1.12,<2"`, `requests`, `python-multipart`, `itsdangerous`, `fastembed`
- `COPY main.py reader_main.py ingester_main.py ./`, `COPY rag ./rag`, `COPY static ./static`, `COPY scripts ./scripts`
- `EXPOSE 8080`
- No `VOLUME` instruction (comment: Railway rejects Dockerfile `VOLUME`; use the service volume mount)
- `ENV RAG_DATA_ROOT=/data/rag`
- `CMD ["python", "main.py"]`

No multi-stage build, no non-root user, no image pin for `uv:latest`. Aside from `mcp[cli]<2` and `qdrant-client>=1.12,<2`, Python packages are unpinned.

CI:

- `.github/workflows/super-linter.yml` — Super Linter v4 on changed files vs `main`
- `.github/workflows/docker-image.yml` — build (and on push to `main`, push) `ghcr.io/<repository>`; also build `Dockerfile.reader` and `Dockerfile.ingester` (no push)
- `.github/workflows/pytest.yml` — pytest on Python 3.11 with a `qdrant/qdrant:v1.20.0` service (`QDRANT_TEST_URL`)

Local run and pytest install lines: [README.md](../README.md#local-run).

**Assumption:** Production is this Docker image on Railway with a volume at `/data` and HTTP routed to the process listen port.

## Security

| Topic | What the code does |
| --- | --- |
| HTTP auth | `POST /ingest-json` needs Bearer `RAG_API_TOKEN` (503 if unset).<br>Uploads, images, document PATCH/DELETE, content PUT, version restore: MCP/RAG bearer or Google session.<br>Catalog GET, `/openapi.json`, `/docs`, `/redoc`: MCP/RAG or `MCP_READ_TOKEN` (503 if none configured).<br>`/health`, `/node-info` unauthenticated. Reader mode returns 403 on HTTP writes. |
| MCP auth | Bearer on every `/mcp` request (`McpBearerAuth`): `MCP_API_TOKEN` / fallback `RAG_API_TOKEN` for full access; optional `MCP_READ_TOKEN` is read-only (filtered `tools/list`, write `tools/call` → JSON-RPC 403). Host allow-list via FastMCP `TransportSecuritySettings` (`MCP_ALLOWED_HOSTS`). |
| Console auth | `/ui/` and `/api/admin/*` require Google OAuth (`GOOGLE_CLIENT_ID` + `GOOGLE_CLIENT_SECRET`) and optional email/domain allow-lists. Cookie session via `SESSION_SECRET`. |
| Secrets | Embedding key from `BGE_M3_NOVITA_API_KEY`, then `NOVITA_API_KEY`, `OPENAI_TOKEN`, `OPENAI_API_KEY`; sent as `Authorization: Bearer` to Novita. Inbound tokens compared with `hmac.compare_digest`. Not read from a file or vault. |
| TLS | Not implemented in-app. uvicorn `proxy_headers=True` + `forwarded_allow_ips=*`. |
| Upload path | Originals use `Path(filename).name` (directory components stripped). |
| Upload size / type | `/upload` allows PDF/TXT/Markdown/JSON/GeoJSON. `/upload-pdf` requires `.pdf`. `/upload-media` is 410 by default; when re-enabled, write bearer and 50 MiB cap. Chunked uploads cap per-chunk and whole-file size via env. `/ingest-json` caps remote body size and rejects private/loopback URLs. No multipart size quota on `POST /upload`. |
| Bind address | `0.0.0.0`. |
| Container user | Default root of `python:3.11-slim-bookworm`. |
| Dependency supply chain | Unpinned packages except `mcp[cli]<2` and `qdrant-client>=1.12,<2`; `uv:latest`. |

Unauthenticated callers can still hit `/health` and `/node-info` (no document bodies). Catalog text, OpenAPI UI, ingest, delete, MCP, and image bytes require a bearer or Google session where applicable.

## Observability

- Application logger `rag.*` with StreamHandler plus an in-memory ring buffer (`rag/logging_setup.py`, 500 entries) exposed at `GET /api/admin/logs` (Google session).
- Uvicorn default access/error logs.
- `GET /health` returns liveness, data root, embedding provider status,
  `app_mode` / `writes_enabled`, `release_id`, `catalog_doc_count`, `qdrant_points`,
  `qdrant_backend`, `qdrant_ready`, `warm`, `chat_helper` flags
  (prepaid billing, rerank/chat configured), and `nvidia_nim` / `openrouter`
  status objects (`configured`, optional catalog `model`; OpenRouter also
  `management_configured`). It does not call Novita, NVIDIA, or OpenRouter, and it
  does not return key material. When `RAG_QDRANT_WARMUP` is on and `warm` is false
  (or Qdrant is not ready), status is `degraded` with HTTP 503.
- `GET /node-info` returns the public node catalog and this instance's Railway identity fields; it does not include secrets.
- MCP tool failures are returned as strings and recorded in accounting; they are also logged on the search path.
- Accounting under `ACCNT_DATA_ROOT`: daily JSON rollups and JSONL events for embeddings, MCP tools, HTTP routes, and outbound fetches. No budgets or dollar conversion.
- Embedding HTTP failures: `raise_for_status()` then JSON parse and dimension check; HTTP ingest → 400 or 500; MCP tools → error string.

## Limitations

Current gaps (not a history of old bugs):

1. **No timer/scheduler** despite the repository name. Upload TTL is enforced on session access, new-session create, ingest completion (success or failure), and a startup sweep of staging older than `RAG_UPLOAD_STAGING_TTL_SEC`.
2. **No MCP resources or prompts.**
3. **No REST search** — similarity search is MCP-only.
4. **Generator calls are opt-in.** Production embeddings and rerank stay prepaid Novita.
   `chat_helper` Gateway phrasing and `FIGURE_SUMMARY_LLM` default off; figure summaries fall back to extractive text and do not write vectors.
   Trails street lines and visitor blurbs are extracted in Trails from `GET /documents/{id}` and `/text`.
   Development/hunting LLMs are Cursor-hosted Grok against **GitHub** ([inference roles](./adr/inference-roles.md)).
5. **Railway tokens (names only).** Both nodes need at least one of `MCP_API_TOKEN`, `RAG_API_TOKEN`, or `MCP_READ_TOKEN` so catalog GET and OpenAPI do not return 503.
   Prefer `MCP_READ_TOKEN` on reader `00002` for Trails and read-only HTTP clients; `MCP_API_TOKEN` (or `RAG_API_TOKEN`) for MCP and writes.
   Ingester `00001`: also `RAG_API_TOKEN` for `POST /ingest-json`.
   Live sync: `RAG_SYNC_TOKEN` on reader; same on ingester when push is enabled.
   Multipart `POST /upload` / `/upload-pdf` stream to disk and enforce `RAG_UPLOAD_MAX_BYTES` (default 512 MiB).
6. **`/upload-media`** returns **410** by default; when `RAG_UPLOAD_MEDIA_DEPRECATED=0`, it requires a write bearer, does not index, and caps uploads at 50 MiB.
7. **No HTTP reindex** of PDF bytes — `PUT /documents/{doc_id}/content` replaces indexed text only (no image/figure re-extract). To replace a PDF file entirely, delete then re-upload.
8. **No lockfile**; most Docker deps unpinned. CI runs Super Linter, pytest (Python 3.11), and the Docker image build.
9. **No Docker HEALTHCHECK** despite `curl` and `/health`.
10. **Novita ingest** batches up to `RAG_EMBED_BATCH` (default 32) strings per HTTP `input` array. Query embeddings are still one string per call. No retries or 429 handling. FastEmbed ingest/query batches locally.
11. Recreating a Qdrant collection on schema mismatch **drops existing vectors** in **embedded** mode. Server mode raises `QdrantSchemaMismatchError` and never calls `delete_collection`.
12. **Novita HTTP vs FastEmbed ONNX BGE-M3 vectors can drift** across ingest/query provider mixes.
13. **CLIP + BGE-M3 together** can exceed 8GB RAM. Visual search stays off unless `IMAGE_EMBEDDING_ENABLED=true`.
14. **`SESSION_SECRET` unset** yields an ephemeral cookie secret (sessions reset on restart).
15. Process runs as **root** in the published image.
16. **Chunked `POST /upload/{id}/complete`** ingests the assembled path on disk (no `read_bytes()` of the whole PDF). Optional `?async=1` avoids the Railway edge-proxy timeout.
