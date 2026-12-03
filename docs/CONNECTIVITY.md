# Connectivity

This document inventories inbound, outbound, and in-process connections for **fastmcp-rag-timer**.

**Sources of truth:** `main.py`, `rag/` (especially `app.py`, `embeddings.py`, `image_embed.py`,
`figure_summary.py`, `openrouter.py`, `nim.py`,
`routes.py`, `admin_routes.py`, `google_oauth.py`, `mcp_tools.py`, `auth.py`, `config.py`,
`storage.py`, `chunked_upload.py`, `vectorstore.py`, `remote.py`), `scripts/openrouter_byok_sync.py`,
and `Dockerfile`. There is no
reverse-proxy config, TLS cert, compose network, or firewall rules in the repository. Anything about
an edge proxy or Railway routing is labeled **Assumption**.

Related: [ARCHITECTURE.md](./ARCHITECTURE.md), [SPLIT_DEPLOY.md](./SPLIT_DEPLOY.md),
[Embedding provider](./embedding-provider.md), [ADR: Inference roles](./adr/inference-roles.md).
Embedding API details are in [Embedding connectivity](#embedding-connectivity).
Application source of truth is **GitHub** (this repository and `mkrejp/TrailsAssemblage`).
**Hugging Face volumes** are the long-term backup target (not a live origin).
Railway is runtime; Hugging Face Hub ONNX is embedding weights only.

## Clients, tokens, and target modes

`APP_MODE` (`rag/app_mode.py`) chooses whether a process accepts writes. Operators usually run **ingester** for uploads and **reader** for public search; **all** keeps both on one host (local dev / legacy Railway).

| Client | Typical target | Auth | Reader | Ingester / `all` |
| --- | --- | --- | --- | --- |
| MCP search agents | Reader URL | Bearer `MCP_API_TOKEN` or `RAG_API_TOKEN` (or `MCP_READ_TOKEN` for read-only `/mcp`) | Read MCP tools + search embeddings (Novita default) | Same |
| Trails web `GET /catalog/search` | Reader MCP (`RAG_READER_URL`) and GeoServer WFS | `MCP_READ_TOKEN` on RAG; GeoServer WFS unauthenticated from Trails | Novita/HF retrieval only — never Grok / xAI | **Do not** point Trails at the ingester |
| Trails `POST /catalog/objects/captions` | Reader `GET /documents/{id}` and `GET /documents/{id}/text` | None on those RAG GETs (Trails authenticates its own route with `TRAILS_API_TOKEN`) | Returns stored metadata and full text. Trails extracts the street and the short description | Point `RAG_READER_URL` at the reader that holds the text. Caption columns stay in Trails |
| Cursor agents + Cursor-hosted Grok | GitHub PRs + ingester URL | GitHub; Bearer or Google on ingest | **403** / not a search backend | Development, hunting, `POST /upload` / MCP ingest |
| MCP / HTTP ingest | Ingester URL | Bearer or Google session | **403** / write tools absent | Upload, ingest, MCP writes |
| `POST /ingest-json` | Ingester | Bearer `RAG_API_TOKEN` only | **403** | Fetch remote JSON + index |
| Catalog `GET /documents*` | Reader (often) | None | OK | OK |
| Google console `/ui` | Either | Google OAuth | Read-only on reader if writes blocked | Full console on writer |
| Publish automation | Ingester host shell | n/a | Runs `rag-publish.py` on writer `RAG_DATA_ROOT` | — |
| Release apply | Reader host shell | n/a | `rag-apply-release.sh` (stop reader first) | — |

**Assumption:** Production may point `RAG_NODES` at separate ingester and reader public URLs; example Animarium hostnames in deploy docs are not confirmed live DNS.

## Writer → reader data flow

**Happy path (live):** ingester → `POST /sync/v1/*` with Bearer `RAG_SYNC_TOKEN` (see [SPLIT_DEPLOY.md](./SPLIT_DEPLOY.md)) → reader applies files + `points.jsonl` in-process.

**DR path (CLI):** stop reader → `rag-publish.py` / transport → `rag-apply-release.sh` → start reader.

```mermaid
sequenceDiagram
  participant Ing as Ingester
  participant Sync as Reader /sync/v1
  participant R as Reader Qdrant in-process

  Ing->>Sync: push/begin chunk commit (RAG_SYNC_TOKEN)
  Sync->>R: apply files + upsert points (live path)
```

```mermaid
sequenceDiagram
  participant Op as Operator
  participant Pub as rag-publish.py
  participant A as rag-apply-release.sh
  participant R as Reader volume

  Note over Op,R: DR only — reader stopped
  Op->>Pub: --stage-blobs --stage-qdrant
  Op->>A: apply manifest + points.jsonl
  A->>R: files + qdrant point upsert via CLI client
```

## Trust boundaries

```mermaid
flowchart TB
  subgraph internet["Trust boundary: untrusted network"]
    httpClient["HTTP client"]
    mcpClient["MCP client / agent"]
    browser["Browser / Google user"]
    novita["api.novita.ai:443<br/>embeddings + rerank"]
    gateway["ai-gateway.vercel.sh:443<br/>optional vmc/cheap"]
    hf["huggingface.co<br/>ONNX model files"]
    google["accounts.google.com<br/>oauth2.googleapis.com"]
    remoteJson["Public http(s) JSON URLs"]
  end

  subgraph edge["Trust boundary: platform edge — ASSUMPTION"]
    tls["HTTPS terminator / reverse proxy"]
  end

  subgraph host["Trust boundary: container or host"]
    port["TCP PORT / 0.0.0.0"]
    subgraph process["Trust boundary: python process"]
      uvicorn["uvicorn"]
      fastapi["FastAPI REST + /ui"]
      mcp["FastMCP Streamable HTTP /mcp"]
      embed["embeddings ingest/query"]
      clip["CLIP image_embed"]
      qdrant["QdrantClient embedded"]
      storage["RagStorage"]
      uploads["ChunkedUploadStore"]
      accnt["AccountingStore"]
    end
    vol["/data/rag and /data/accnt"]
  end

  httpClient -->|"HTTPS ASSUMPTION"| tls
  mcpClient -->|"HTTPS ASSUMPTION"| tls
  browser -->|"HTTPS ASSUMPTION"| tls
  tls -->|"HTTP cleartext to app"| port
  httpClient -->|"HTTP if no edge"| port
  mcpClient -->|"HTTP if no edge"| port
  browser -->|"HTTP if no edge"| port
  port --> uvicorn --> fastapi
  fastapi --> mcp
  fastapi --> embed
  mcp --> embed
  mcp --> clip
  fastapi --> clip
  fastapi --> qdrant
  mcp --> qdrant
  fastapi --> storage
  fastapi --> uploads
  fastapi --> accnt
  mcp --> storage
  qdrant --> vol
  storage --> vol
  uploads --> vol
  accnt --> vol
  embed -->|"TLS + Bearer when ingest=novita"| novita
  mcp -->|"TLS prepaid rerank / optional chat"| novita
  mcp -.->|"TLS optional vmc/cheap"| gateway
  embed -->|"TLS first BGE-M3 load"| hf
  clip -->|"TLS first CLIP load"| hf
  fastapi -->|"TLS OAuth token/userinfo"| google
  fastapi -->|"TLS/HTTP public JSON"| remoteJson
```

Trust notes from code:

- Catalog (`GET /documents*`), `/upload-media`, `/health`, FastAPI OpenAPI UI, and `/auth/status` have **no authentication**. Trails caption backfill depends on that: `POST /catalog/objects/captions` on Trails GETs `/documents/{id}` and `/documents/{id}/text` on the reader.
- `POST /ingest-json` requires inbound `Authorization: Bearer` matching `RAG_API_TOKEN` (503 if that env var is unset).
- `/mcp` requires Bearer `MCP_API_TOKEN` or fallback `RAG_API_TOKEN` (401 invalid, 503 unset). Optional `MCP_READ_TOKEN` is also accepted on `/mcp` as read-only (write `tools/call` → JSON-RPC 403). FastMCP also checks `Host` against `MCP_ALLOWED_HOSTS` (421 on mismatch) unless `MCP_DISABLE_DNS_REBINDING_PROTECTION` is set.
- `POST /upload`, chunked upload routes, `POST /upload-pdf`, `GET /images/...`, and `PATCH`/`DELETE /documents/{doc_id}` require that same MCP/RAG bearer **or** a signed-in Google session.
- `/ui/` and `/api/admin/*` require Google OAuth (`GOOGLE_CLIENT_ID` + `GOOGLE_CLIENT_SECRET`) and optional email/domain allow-lists.
- Secrets: outbound Novita embedding key (`BGE_M3_NOVITA_API_KEY`, then `NOVITA_API_KEY`, `OPENAI_TOKEN`, `OPENAI_API_KEY`).
  Optional figure-summary keys are `NOVITA_API_KEY` and `OPENROUTER_API_KEY`.
  Development keys are `NVIDIA_NIM_API` (fallback `NVIDIA_NIM_APU`, `NVIDIA_API_KEY`) and `OPENROUTER_MANAGEMENT_KEY` (BYOK script only).
  Inbound tokens are `RAG_API_TOKEN` / `MCP_API_TOKEN` / `MCP_READ_TOKEN`, plus the Google client secret and `SESSION_SECRET`.
  Optional Trails Bearer is `TRAILS_API_TOKEN` (never logged).
  Health reports configured booleans and optional model IDs only.
- Embedded Qdrant (`QDRANT_MODE=embedded`, default) does **not** listen on a network port; it uses `{RAG_DATA_ROOT}/qdrant`.
- Server mode (`QDRANT_MODE=server`) binds Qdrant 1.20 on `127.0.0.1:6333` / `6334` inside the reader or ingester container (`deploy/qdrant-reader.yaml` / `deploy/qdrant-ingester.yaml`). It is not published on the public HTTP port.
- The process binds `0.0.0.0`, so it is reachable on every container/host interface.

## Inbound path

```text
Client
  → (optional) HTTPS edge  [Assumption: Railway or other platform TLS]
    → TCP PORT on the service (default 8080)
      → uvicorn (proxy_headers=True, forwarded_allow_ips=*)
        → FastAPI
          → REST routes (rag.routes)
          → /auth/* (google_oauth)
          → /api/admin (admin_routes, Google session)
          → /ui static console
          → mount /mcp → McpBearerAuth → CompleteResponseOnExit → FastMCP Streamable HTTP
```

```mermaid
sequenceDiagram
  actor Client
  participant Edge as Edge HTTPS (assumption)
  participant Port as TCP 0.0.0.0 PORT
  participant UV as uvicorn
  participant API as FastAPI

  Client->>Edge: TLS HTTP
  Edge->>Port: HTTP proxy
  Port->>UV: accept
  UV->>API: ASGI
  alt GET /health
    API-->>Client: 200 status ok embeddings app_mode writes_enabled release_id
  else POST /upload or chunked upload or /upload-pdf
    API-->>Client: 403 on reader else 401/503 without token else 400 or 200
  else POST /ingest-json
    API-->>Client: 401/503 without RAG_API_TOKEN, else fetch+index
  else GET /documents...
    API-->>Client: 200 or 404
  else PATCH /documents/{doc_id}
    API-->>Client: 401/503 without token, else 200, 400, 422, or 404
  else DELETE /documents/{doc_id}
    API-->>Client: 401/503 without token, else 200 or 404
  else GET /images/{doc_id}/{image_id}
    API-->>Client: 401/503 without token, else 200 404 or 413
  else /ui or /api/admin
    API-->>Client: redirect to Google login, or console JSON
  else /mcp Streamable HTTP
    API-->>Client: 401/503 without bearer, else tools list omits writes on reader
  else other path
    API-->>Client: FastAPI default 404 or /docs
  end
```

Facts:

- Listen host is `HOST = "0.0.0.0"`; port is `PORT = int(os.getenv("PORT", "8080"))` in `rag/config.py`; `uvicorn.run(..., host=HOST, port=PORT, proxy_headers=True, forwarded_allow_ips="*", timeout_graceful_shutdown=15)`.
- Docker `EXPOSE 8080` (image metadata; runtime `PORT` can differ).
- MCP: `FastMCP(..., stateless_http=True, streamable_http_path="/")` mounted at `/mcp`. FastAPI lifespan enters `mcp_app.router.lifespan_context(mcp_app)` and closes Qdrant on exit. `CompleteResponseOnExit` finishes SSE bodies if uvicorn stops mid-stream.
- No MCP stdio (`mcp.run()` is not called).
- No HTTP/2, gRPC, or unix-socket server is configured in this repository.
- `python-multipart` is installed so FastAPI can parse `UploadFile` bodies. Chunked upload uses the raw request body, not multipart.
- There is no CORS middleware (Starlette/FastAPI defaults).
- `GET /health` exists for liveness. There is no Docker `HEALTHCHECK` instruction.

**Assumption:** On Railway, public HTTPS (443) is mapped to the service listen port (`PORT`, often 8080). The repository does not set a Railway port or domain.

## Outbound connections

Runtime network clients in application code:

1. `requests.post` in `rag.embeddings` when **ingest** uses Novita (`EMBEDDING_PROVIDER_INGEST` unset/`novita`) — see [Embedding connectivity](#embedding-connectivity).
2. `requests.post` to Novita when **query** uses `EMBEDDING_PROVIDER_QUERY=novita` (default in `APP_MODE=reader` when unset) — same endpoint as ingest embeddings.
3. Hugging Face Hub download via FastEmbed on the **first** FastEmbed query or FastEmbed ingest, cached under `{RAG_DATA_ROOT}/fastembed` or `FASTEMBED_CACHE_PATH`.
4. Hugging Face Hub download for CLIP vision/text towers when `IMAGE_EMBEDDING_ENABLED=true`, cached under `{RAG_DATA_ROOT}/clip` or `IMAGE_EMBEDDING_CACHE_PATH`.
5. `requests.get` in `rag.remote.fetch_remote_bytes()` — used by `POST /ingest-json` to download public http(s) JSON/GeoJSON (GitHub blob URLs rewritten to `raw.githubusercontent.com`). Private/loopback/link-local/metadata destinations are rejected. Max 5 redirects; size cap `RAG_MAX_REMOTE_JSON_BYTES`.
6. `requests.post` / `requests.get` in `rag.google_oauth` to `oauth2.googleapis.com/token` and `openidconnect.googleapis.com/v1/userinfo` during console sign-in. The browser is redirected to `accounts.google.com/o/oauth2/v2/auth`.
7. Optional `requests` to TrailsAssemblage when `TRAILS_API_URL` and `TRAILS_API_TOKEN` are set (locality links; write MCP tools / ingester only). Trails caption backfill is the reverse direction: Trails GETs this service's unauthenticated document routes. This process does not POST captions.
   With `TRAILS_LAYER_OBJECTS_FORWARD=1`, also `POST /catalog/objects` `{items:[…]}` for curated layer_objects (parallel to Diff Push; separate `trails_objects_outbox.json`).
8. Optional figure-summary chat during PDF ingest when `FIGURE_SUMMARY_LLM=novita` (`POST https://api.novita.ai/openai/v1/chat/completions`, header key `NOVITA_API_KEY`) or `FIGURE_SUMMARY_LLM=openrouter` (`POST https://openrouter.ai/api/v1/chat/completions`, `OPENROUTER_API_KEY`, `provider.only` `novita` or `nvidia`).
   Default is `off`.
   Replies do not become vectors.
   Embeddings and `chat_helper` rerank stay prepaid Novita `baai/bge-m3` and `baai/bge-reranker-v2-m3`.
9. Operator script `scripts/openrouter_byok_sync.py` (not the HTTP server) can `POST` OpenRouter BYOK with `OPENROUTER_MANAGEMENT_KEY` to attach provider keys `nvidia` (`NVIDIA_NIM_API`, also `NVIDIA_NIM_APU` / `NVIDIA_API_KEY`) and `novita` (`BGE_M3_NOVITA_API_KEY` / `NOVITA_API_KEY`). That registration is development/planning. Production embed and rerank stay direct prepaid Novita HTTP.
10. `rag/nim.py` can `GET https://integrate.api.nvidia.com/v1/models` when a development caller invokes `list_nim_models()`. Request handling only copies `nvidia_nim` / `openrouter` status onto `GET /health` (configured flags and optional model ID).

No code talks to a remote Qdrant URL, PostgreSQL, Redis, SMTP, or webhooks.

Image **build-time** outbound (not runtime):

- Base image `python:3.11-slim-bookworm`
- `ghcr.io/astral-sh/uv:latest`
- Debian apt (`curl`, Tesseract `ces` + `eng`)
- PyPI via `uv pip install --system`

The console HTML also references Google Fonts; that fetch is from the **browser**, not the Python process.

## Internal I/O (not network)

Default RAG root: `RAG_DATA_ROOT` → `/data/rag` (Dockerfile `ENV`; overridable).
Default accounting root: `ACCNT_DATA_ROOT` → `/data/accnt`.

| Path | Mechanism | Notes |
| --- | --- | --- |
| `{root}/originals/{doc_id}/<basename>` | `Path.write_bytes` | Raw uploads; basename via `Path(filename).name` |
| `{root}/processed/{doc_id}/meta.json`, `fulltext.txt`, `chunks.json`, `images/` | UTF-8 files + image bytes | Written on ingest |
| `{root}/uploads/{upload_id}/` | chunk parts + `meta.json` | Chunked-upload staging; TTL `RAG_UPLOAD_TTL_SECONDS` |
| `{root}/index.json` | JSON catalog; atomic replace via `.json.tmp` | SHA-256 duplicate lookup |
| `{root}/embedding_backend.json` | JSON marker | Named-vector schema version 2 |
| `{root}/qdrant/` | Embedded Qdrant | No listen port |
| `{root}/fastembed/`, `{root}/clip/` | ONNX caches | Unless cache path env overrides |
| `{ACCNT_DATA_ROOT}/YYYY-MM-DD.json` and `events/` | JSON / JSONL | Accounting |

README: on Railway, mount a volume at `/data` (the app creates `/data/rag` and `/data/accnt`). Dockerfile does not declare `VOLUME`.

No second container is required for the vector store.

## Transports, ports, and auth points

| Interface | Transport | Port | Auth in repository |
| --- | --- | --- | --- |
| FastAPI REST (catalog, fulltext, `/upload-media`, `/health`, OpenAPI) | HTTP/1.1 via uvicorn | **`PORT` (default 8080)/tcp** | **None** |
| `POST /upload`, chunked upload, `POST /upload-pdf`, `GET /images/...`, `PATCH`/`DELETE /documents/{doc_id}` | HTTP/1.1 via uvicorn | `PORT` | Bearer `MCP_API_TOKEN`/`RAG_API_TOKEN` or Google session |
| `POST /ingest-json` | HTTP/1.1 via uvicorn | `PORT` | Bearer `RAG_API_TOKEN` |
| `/ui/` and `/api/admin/*` | HTTP | `PORT` | Google session |
| `/auth/*` | HTTP | `PORT` | Public login/status; `/auth/me` requires session |
| MCP Streamable HTTP | HTTP on `/mcp` | `PORT` | Bearer `MCP_API_TOKEN`/`RAG_API_TOKEN`, or read-only `MCP_READ_TOKEN`; Host allow-list |
| MCP stdio | — | — | Not started |
| Embedded Qdrant | in-process + disk | no listen port | n/a |
| Novita embeddings | HTTPS | 443 | Bearer `BGE_M3_NOVITA_API_KEY` or fallbacks (outbound; **ingest and/or query** when provider is `novita`) |
| FastEmbed / CLIP model download | HTTPS | 443 | none (Hugging Face Hub, first load) |
| Google OAuth | HTTPS | 443 | OAuth client id/secret |
| Remote JSON fetch | HTTPS/HTTP | 443/80 | None (public URLs only; SSRF guards) |

Auth points that exist: outbound Novita Bearer; inbound Bearer on `/ingest-json`; inbound Bearer or Google session on embedding REST; inbound Bearer on `/mcp`; Google OAuth on the console.

Auth points that do not exist: JWT (other than Google session cookie), mTLS, MCP OAuth, auth on catalog/fulltext/`/upload-media`, network policies in the repository.

## Connection inventory

| Source | Destination | Protocol | Port | Auth | Direction |
| --- | --- | --- | --- | --- | --- |
| External HTTP client | uvicorn / FastAPI | HTTP | `PORT` | None on catalog/media/health | Inbound |
| External HTTP client | `POST /ingest-json` | HTTP | `PORT` | Bearer `RAG_API_TOKEN` | Inbound |
| External HTTP client | upload / delete / images | HTTP | `PORT` | Bearer or Google session | Inbound |
| MCP client | FastMCP at `/mcp` | HTTP (Streamable HTTP) | `PORT` | Bearer MCP/RAG token | Inbound |
| Browser | `/ui`, `/auth`, `/api/admin` | HTTP | `PORT` | Google OAuth session | Inbound |
| Platform edge (**assumption**) | uvicorn | HTTP (TLS already terminated) | `PORT` | None at app | Inbound |
| `get_ingest_embeddings()` (`requests`) | `https://api.novita.ai/openai/v1/embeddings` | HTTPS | 443 | Bearer `BGE_M3_NOVITA_API_KEY` or fallbacks | Outbound (Novita ingest) |
| `get_query_embeddings()` (`requests`) when query=novita | same Novita URL | HTTPS | 443 | Bearer (same resolver) | Outbound (search on reader default) |
| FastEmbed `TextEmbedding` | Hugging Face `BAAI/bge-m3` ONNX | HTTPS | 443 | none | Outbound on first FastEmbed query or FastEmbed ingest |
| CLIP `ImageEmbedding` / text tower | Hugging Face CLIP ViT-B/32 ONNX | HTTPS | 443 | none | Outbound on first visual embed |
| `google_oauth` (`requests`) | Google token + userinfo | HTTPS | 443 | OAuth client secret | Outbound |
| `fetch_remote_bytes()` (`requests`) | caller-supplied public http(s) JSON URL | HTTP/HTTPS | 80/443 | None | Outbound |
| Trails caption backfill | `GET /documents/{id}` and `/text` | HTTP | `PORT` | None | Inbound from Trails |
| `build_figure_summary` when `FIGURE_SUMMARY_LLM=novita` | `https://api.novita.ai/openai/v1/chat/completions` | HTTPS | 443 | Bearer `NOVITA_API_KEY` | Outbound (opt-in; default off) |
| `build_figure_summary` when `FIGURE_SUMMARY_LLM=openrouter` | `https://openrouter.ai/api/v1/chat/completions` | HTTPS | 443 | Bearer `OPENROUTER_API_KEY` | Outbound (opt-in; provider pin `novita` or `nvidia`) |
| `scripts/openrouter_byok_sync.py` | OpenRouter BYOK API | HTTPS | 443 | Bearer `OPENROUTER_MANAGEMENT_KEY` | Operator script, not the server |
| `list_nim_models()` | `https://integrate.api.nvidia.com/v1/models` | HTTPS | 443 | Bearer `NVIDIA_NIM_API` (fallback `NVIDIA_NIM_APU`, `NVIDIA_API_KEY`) | Development helper; health does not call it |
| `RagStorage` / uploads / accounting | `{RAG_DATA_ROOT}` / `{ACCNT_DATA_ROOT}` | filesystem | n/a | OS file perms only | Internal read/write |
| `QdrantClient` | `{RAG_DATA_ROOT}/qdrant` | embedded Qdrant / filesystem | n/a | none | Internal read/write |
| Docker build | `ghcr.io`, Debian apt, PyPI | HTTPS | 443 | registry/public | Build-time outbound |
| Operator healthcheck using image `curl` (**assumption**) | `GET /health` on listen port | HTTP | `PORT` | None | Inbound to self |

## Data that crosses boundaries

| Flow | Data |
| --- | --- |
| Inbound `/upload`, chunked complete, `/upload-pdf` | File bytes; originals stored; extracted text embedded (Novita and/or FastEmbed); vectors + payloads on disk |
| Inbound `/ingest-json` | Remote GeoJSON/JSON bytes fetched by the service; feature attributes indexed (coordinates skipped) |
| Inbound `/upload-media` | Arbitrary bytes; stored under `originals/{uuid}/` only |
| Inbound `GET /documents*` | Catalog metadata and processed full text from disk (unauthenticated). Trails caption backfill reads these routes; the paragraph under this table states the street and blurb rules. |
| Inbound `PATCH /documents/{doc_id}` | Authenticated in-place catalog + Qdrant payload metadata update (no re-embed) |
| Inbound `DELETE /documents/{doc_id}` | Authenticated removal of originals, processed files, catalog row, and Qdrant points |
| Inbound `/mcp` | Tool arguments and return strings (including document text/chunks); optional inline image bytes up to 5 MiB |
| Inbound `/ui` and `/api/admin` | Google profile in session; volume listings, log buffer, accounting rollups |
| Outbound Novita embedding | Chunk **plaintext** plus the API key — ingest and query; see [Embedding connectivity](#embedding-connectivity) |
| Outbound Novita rerank | Query + hit plaintext to `/openai/v1/rerank` (`baai/bge-reranker-v2-m3`) on prepaid credits from `BGE_M3_NOVITA_API_KEY` / `NOVITA_API_KEY` only |
| Outbound AI Gateway chat | Optional helper phrasing to `vmc/cheap` with `only: ["novita"]`; off by default; `AI_GATEWAY_API_KEY` only |
| Outbound figure-summary chat | Span plaintext when `FIGURE_SUMMARY_LLM` is `novita` or `openrouter` (default `off`). The reply is a figure summary, not a vector. Missing key or a bad response keeps the extractive summary |
| Outbound TrailsAssemblage | Locality-link JSON to `TRAILS_API_URL` (`POST /locality-links`, verify PATCH) with Bearer `TRAILS_API_TOKEN`. Failures → `trails_outbox.json`. Opt-in `TRAILS_LAYER_OBJECTS_FORWARD=1` → `POST /catalog/objects` `{items:[…]}`; failures → `trails_objects_outbox.json`. Readers never forward. |
| Outbound FastEmbed/CLIP | Model weights from Hugging Face; query plaintext stays local after download |
| Disk Qdrant | Named vectors and payloads (`source_type`, `text`/`content_summary`, `source`/`parent_document`, `doc_id`, `page_number`, `chunk_index`, `image_id`, `file_path`, `sha256`) |

Trails `POST /catalog/objects/captions` uses `GET /documents/{id}` plus `/text`.
It extracts the street from `**Ulice:**` / `**Adresa:**`, or from a street-like `geo_refined.note` when precision is `building` or `street`.
The short description comes from `## Shrnutí` / `## Popisek` / the first prose.
`GeoRefined` stays `extra=forbid` (no `ulice` / `address` on the RAG object).
`overeni_souhrn` stays a GPS verification log on the RAG record.
Search hits keep coordinates and `geo_refined`.

No encryption-at-rest is configured in this repository. Volume confidentiality is whatever the host provides.

**Assumption:** Production operators will restrict who can reach the listen port (private network, platform auth, or an API gateway) in addition to the app’s bearer/Google checks. Unauthenticated catalog/fulltext remain reachable to anyone who can hit the port.

## Embedding connectivity

Ingest embeddings default to Novita (`EMBEDDING_PROVIDER` / `EMBEDDING_PROVIDER_INGEST`). Search
calls `get_query_embedding` / `get_query_embeddings` with `EMBEDDING_PROVIDER_QUERY` (alias
`EMBEDDING_PROVIDER_SEARCH`): **`novita`** or **`fastembed`**. Unset query env on **`APP_MODE=reader`**
defaults to Novita so the slim reader image avoids local BGE-M3 ONNX.

Set `EMBEDDING_PROVIDER_INGEST=fastembed` to skip Novita on ingest. The first FastEmbed call downloads
ONNX weights from Hugging Face (~2.3GB). A FastEmbed query path needs that download; a Novita query path
does not.

The Novita HTTP API is OpenAI-compatible (`/openai/v1/embeddings` and
`/openai/v1/rerank`); the host is **Novita**, not `api.openai.com`. Optional
helper phrasing uses Vercel AI Gateway `vmc/cheap` (fail-closed, off by
default). Billing is **prepaid Novita credits**, not the Coding Plan.

### APIs, endpoints, and models

| Kind | Used? | Evidence |
| --- | --- | --- |
| Embeddings (ingest) | **Yes** | Novita: `NOVITA_EMBEDDING_URL`, model `baai/bge-m3`, dim 1024, **or** FastEmbed `BAAI/bge-m3` ONNX dim 1024. Selected by `EMBEDDING_PROVIDER_INGEST`. |
| Embeddings (query) | **Yes** | Novita `baai/bge-m3` or FastEmbed `BAAI/bge-m3` 1024 per `EMBEDDING_PROVIDER_QUERY`. |
| Image embeddings | **Optional** | CLIP `Qdrant/clip-ViT-B-32-vision` / `-text`, dim 512, when `IMAGE_EMBEDDING_ENABLED=true`. |
| Chat / Completions / Responses | **Optional** | MCP `chat_helper` may call Gateway `vmc/cheap` when `CHAT_HELPER_CHAT=1` and `use_chat=true`. Separate opt-in: `FIGURE_SUMMARY_LLM=novita` or `openrouter` for `pdf_figure` summaries only (default `off`; no vectors) |
| Azure OpenAI or a configurable base URL | **No** | Novita URL is a module constant; provider is selected by env |

`open_qdrant()` creates named vectors `text_vector` (1024) and `image_vector` (512). Ingest/query helpers reject vectors whose length is not the active dimension.

### Base URL and configuration

The Novita embeddings URL is **hardcoded**. There is no `OPENAI_BASE_URL` or Novita base-URL override, and no organization or project header.

```text
POST https://api.novita.ai/openai/v1/embeddings
```

Host `api.novita.ai`, path `/openai/v1/embeddings`, scheme HTTPS. Used only when ingest provider is Novita.

### Auth and secret handling

`resolve_api_key()` checks, in order:

1. `BGE_M3_NOVITA_API_KEY`
2. `NOVITA_API_KEY`
3. `OPENAI_TOKEN`
4. `OPENAI_API_KEY`

- Sent as `Authorization: Bearer {key}` plus `Content-Type: application/json`.
- If all are missing/empty on a Novita ingest call: `ValueError("Missing Novita credentials. Set BGE_M3_NOVITA_API_KEY.")`.
- Not loaded from a file, Docker secret path, or vault. Application code does not log the key.
- Callers may pass `api_key=` into ingest helpers; production HTTP/MCP paths do not.
- FastEmbed and CLIP paths send no API key.

**Assumption:** In production the Novita token is a Railway (or other host) environment variable. README’s local example is `export BGE_M3_NOVITA_API_KEY=...` plus `EMBEDDING_PROVIDER_QUERY=fastembed`.

### Request / response flow (Novita ingest)

```mermaid
sequenceDiagram
  participant Caller as ingest_bytes
  participant GE as get_ingest_embeddings
  participant Env as process environment
  participant NV as api.novita.ai:443

  Caller->>GE: list of chunk/OCR texts
  GE->>Env: BGE_M3_NOVITA_API_KEY then NOVITA_API_KEY then OPENAI_TOKEN then OPENAI_API_KEY
  alt no key
    GE-->>Caller: ValueError
  else key present
    loop each text
      GE->>NV: POST /openai/v1/embeddings timeout=60<br/>Bearer + {"input": text, "model": "baai/bge-m3"}
      alt HTTP error
        NV-->>GE: non-2xx
        GE-->>Caller: requests.HTTPError
      else 2xx JSON with wrong length
        NV-->>GE: embedding length not 1024
        GE-->>Caller: ValueError expected 1024
      else 2xx JSON
        NV-->>GE: {"data":[{"embedding":[...1024...]}]}
      end
    end
    GE-->>Caller: list of vectors
  end
```

Request body is a JSON object with string `input` (one text, not a batch array) and `model`. Response handling is `response.json()["data"][0]["embedding"]` after `raise_for_status()`, then a length check. `usage.prompt_tokens` / `usage.total_tokens` are recorded in accounting when present.

TLS certificate verification is the `requests` default (verify on). It is not disabled in code.

**Assumption:** `HTTP_PROXY` / `HTTPS_PROXY` would be honored by `requests` if set in the environment; the app does not configure proxies.

Query path when `EMBEDDING_PROVIDER_QUERY=fastembed`: `get_query_embedding` → FastEmbed ONNX (no Novita). When query is `novita`, the same Novita POST sequence as ingest applies per query string.

### Egress

- Novita protocol: HTTPS port **443**, host `api.novita.ai`
- Frequency on Novita ingest: **one POST per text** (chunk or OCR summary); FastEmbed ingest batches locally
- Frequency on search: **zero Novita calls** when query provider is FastEmbed; **one Novita POST per query** when query provider is Novita (plus CLIP if `search_images`)

### Timeouts, retries, rate limits, error handling

| Concern | Implemented? |
| --- | --- |
| Timeout | **Yes:** `timeout=60` seconds on Novita `requests.post`; Google OAuth uses 30s; remote JSON uses `RAG_REMOTE_FETCH_TIMEOUT` (default 120) |
| Retries / backoff | **No** |
| Rate-limit handling (HTTP 429, `Retry-After`) | **No** |
| HTTP status check | **Yes:** `response.raise_for_status()` |
| Dimension check | **Yes:** length must equal the provider dimension (1024 text / 512 CLIP) |
| JSON shape validation | **No** beyond `data[0].embedding` |
| Circuit breaker / cache | **No** (ONNX models stay loaded in-process after first use) |
| Duplicate ingest | **Yes (app-level):** identical SHA-256 skips re-embed |

Error mapping:

- Missing key or unexpected dimension: `ValueError`. HTTP `_ingest_upload` maps **any** `ValueError` to **HTTP 400**.
- Other embedding failures (`requests.HTTPError`, JSON/KeyError): HTTP **500** `"Ingest failed: ..."`. Catalog `status=failed`; partial Qdrant points are deleted by `doc_id`.
- HTTP ingest slot full: **429** with `Retry-After` and JSON `detail.error=ingest_busy` (`RAG_INGEST_WAIT_SEC` default 30s).
- MCP `search_domain_knowledge` / `search_images`: any exception → tool result string.
- MCP `ingest_text` when the ingest slot is full: structured JSON `{error: ingest_busy, retry_after}`; other ingest exceptions stay `"Error ingesting text: ..."`.
- MCP `chat_helper`: retrieve failures return `"Error executing chat_helper: retrieve_failed"` (no exception text). Rerank/chat HTTP failures stay inside the JSON envelope as coarse `rerank.status` / `chat.status` codes.

### Data sent to Novita (privacy)

Sent on every **ingest** Novita call:

- The **plaintext** of a chunk or OCR summary
- The API key in the Authorization header
- Model name `baai/bge-m3`

Not sent: original PDF/binary (only extracted text), `doc_id`, filenames, and Qdrant vectors. **Search query plaintext is sent to Novita** when `EMBEDDING_PROVIDER_QUERY=novita`; it stays local when query uses FastEmbed. Filenames are not in the embedding JSON body.

Processed fulltext and chunks remain on local disk. Novita also stores whatever their API terms specify for API inputs.

**Assumption:** Operators treating documents as confidential should treat Novita as a third-party processor of extracted ingest text. This repository has no redaction or PII filter.

### Cost considerations

The application meters embedding and communications usage into durable **UTC per-day** files under `ACCNT_DATA_ROOT` (default `/data/accnt`):

- `YYYY-MM-DD.json` — daily rollups (embedding calls/tokens/chars by source, MCP by tool, HTTP routes, outbound)
- `events/YYYY-MM-DD.jsonl` — append-only per-call audit lines

`_get_novita_embedding()` records Novita `usage.prompt_tokens` / `usage.total_tokens` when the API returns them; otherwise it records `input_chars` and marks the call as not API-tokenized (`tokens_estimated`). FastEmbed records `input_chars` with `count_outbound=false`.
Sources are attributed via context (`ingest_http`, `ingest_mcp`, `search_mcp`).
Each call is also appended to the day's JSONL event log.
The Google-gated Accounts console tab reads `/api/admin/accounts` and `/api/admin/accounts/{date}?include_events=true&event_kind=embedding` to show per-source rollups and per-call prompt/total tokens.

There are still **no budgets**, spend caps, or dollar conversion.

- Novita ingest sends up to `RAG_EMBED_BATCH` (default 32) strings per request (`input` array). FastEmbed ingest batches those strings locally.
- Duplicate files with the same SHA-256 skip embedding (exact-byte duplicates only).
- `/documents/{id}/text`, `PATCH /documents/{id}`, `PATCH /documents/{id}/metadata`,
  `PATCH /documents/{id}/figures/metadata`, `list_documents`, `get_document_chunks`,
  `update_document`, `update_document_metadata`, and `update_figure_metadata` do
  **not** embed.
- Every `search_domain_knowledge` call embeds the query (Novita HTTP or local FastEmbed per env; no query-embedding cache).
- `/upload-media` does not embed.

**Assumption:** Billing follows Novita’s published pricing for `baai/bge-m3` on ingest. Exact rates are not in this repository. Empty-text documents create zero embedding calls.

### Gaps

- Production embeddings and rerank are prepaid Novita (`baai/bge-m3`, `baai/bge-reranker-v2-m3`). Optional chat is `chat_helper` Gateway phrasing and `FIGURE_SUMMARY_LLM` (default `off`). Trails street and visitor text are extracted in Trails from document Markdown. NVIDIA NIM and OpenRouter BYOK are development credentials ([AI agents](./AI_AGENTS.md)).
- Novita base URL and model are not environment-configurable.
- No retries or 429 handling on Novita HTTP. Ingest embeddings are batched (`RAG_EMBED_BATCH`).
- Unauthenticated callers cannot drive Novita spend via `/upload` or MCP (those require a token or Google session) but **can** read catalog/fulltext and write `/upload-media`. `/ingest-json` requires `RAG_API_TOKEN` and still triggers ingest embedding spend once authorized.
- Novita timeout is 60s per request with no overall ingest deadline.
- No per-MCP-client identity (stateless HTTP); accounting is process-wide totals only.
- `search_mcp` accounting source is recorded for local FastEmbed queries even though they do not bill Novita.
