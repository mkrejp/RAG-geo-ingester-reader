# fastmcp-rag-timer

Combines FastAPI (web endpoints and a Google-authenticated console), FastMCP
(tools over Streamable HTTP), and an on-disk Qdrant Client. It extracts
PDF/text/GeoJSON, stores originals and processed artifacts, and indexes named
vectors for semantic retrieval. Search is retrieve + optional prepaid Novita
rerank (`chat_helper`); generator phrasing is off by default. There is no
scheduler despite the repository name.

**Inference roles** (2026-11-24): reader and Trails/GeoServer search use
**prepaid Novita + Hugging Face ONNX**. Optional Gateway `vmc/cheap` is
phrasing only, off by default. **Cursor agents + Cursor-hosted Grok** are for
development, content hunting, and loading the **ingester**. **GitHub** is the
application repository. **Hugging Face volumes** are the long-term backup
target. Details: [docs/adr/inference-roles.md](docs/adr/inference-roles.md).

## Process roles (`APP_MODE`)

One codebase, three deploy shapes. Set `APP_MODE` or `RAG_APP_MODE` (`all` default), or use role-specific entrypoints and Dockerfiles.

| Mode | Entry | Typical use |
| --- | --- | --- |
| `all` | `main.py`, root `Dockerfile` | Local dev and legacy single-node deploys (ingest + search on one volume) |
| `reader` | `reader_main.py`, `Dockerfile.reader` | Public ČTENÍ node: search and catalog; HTTP/MCP writes blocked |
| `ingester` | `ingester_main.py`, `Dockerfile.ingester` | ZÁPIS node: upload/OCR/ingest; builds incremental releases for readers |

Cross-host data: volumes are **not** shared live. The ingester publishes file/catalog diffs with `scripts/rag-publish.py`; the reader applies them with `scripts/rag-apply-release.sh` (stop the reader first). Qdrant point-level sync is still a follow-up — see [Split deploy](docs/SPLIT_DEPLOY.md).

Detail: [Architecture — process roles](docs/ARCHITECTURE.md#process-roles-app_mode) · [Connectivity — which clients hit which mode](docs/CONNECTIVITY.md#clients-tokens-and-target-modes) · [Railway notes](deploy/railway/README.md).

**Assumption:** Example hostnames in split-deploy docs (`art-nouveau-rag*.animarium.ai`) are targets, not necessarily live DNS yet.

## Persistent storage

All RAG server data lives under **`/data/rag`** (override with `RAG_DATA_ROOT`):

```text
/data/rag/
  originals/{doc_id}/...
  processed/{doc_id}/meta.json, fulltext.txt, chunks.json, images/{image_id}.{ext}
  versions/{doc_id}/index.json, v0001/manifest.json, v0001/fulltext.txt
  uploads/{upload_id}/          # chunked-upload staging (TTL)
  qdrant/
  index.json
  embedding_backend.json
  fastembed/                    # BGE-M3 ONNX cache (or FASTEMBED_CACHE_PATH)
  clip/                         # CLIP ONNX cache when visual search is on

/data/accnt/
  YYYY-MM-DD.json          # daily rollups (embeddings, MCP, HTTP, outbound)
  events/YYYY-MM-DD.jsonl  # per-call audit lines
```

On Railway, mount a volume at `/data`. The app creates `/data/rag` and `/data/accnt` at startup. Dockerfile does not declare `VOLUME`.

`versions/{doc_id}/` lives only on that node's volume. Nodes `00001` and `00002` do
**not** replicate version snapshots (or Qdrant) to each other. Include `versions/`
in any backup or restore of `/data/rag`. Long-term backup **target** is Hugging Face volumes
([inference roles](docs/adr/inference-roles.md)); there is no backup job in this repository.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8080` | uvicorn listen port (`HOST` is always `0.0.0.0`) |
| `APP_MODE` / `RAG_APP_MODE` | `all` | Process role: `all` (monolith), `reader` (ČTENÍ, writes blocked), `ingester` (ZÁPIS). Portable to Railway or VPS — see [Split deploy](docs/SPLIT_DEPLOY.md) |
| `RAG_DATA_ROOT` | `/data/rag` | Persistent originals, processed text, Qdrant, upload staging |
| `ACCNT_DATA_ROOT` | `/data/accnt` | Per-day token/comms accounting rollups and event logs |
| `EMBEDDING_PROVIDER` | `novita` (when unset) | Default for ingest/query when the path-specific vars are unset |
| `EMBEDDING_PROVIDER_INGEST` | falls back to `EMBEDDING_PROVIDER` | Ingest / OCR indexing (`novita` or `fastembed`, BGE-M3 1024) |
| `EMBEDDING_PROVIDER_QUERY` | falls back to `EMBEDDING_PROVIDER` (reader → `novita`) | Search: `novita` or `fastembed` (alias: `EMBEDDING_PROVIDER_SEARCH`). Prefer `novita` on &lt;4GB readers |
| `FASTEMBED_CACHE_PATH` | `{RAG_DATA_ROOT}/fastembed` | ONNX cache for local BGE-M3 (query always uses this backend) |
| `IMAGE_EMBEDDING_ENABLED` | `false` | Load CLIP and index/search `image_vector` (adds RAM beside BGE-M3) |
| `IMAGE_EMBEDDING_CACHE_PATH` | `{RAG_DATA_ROOT}/clip` | ONNX cache for CLIP ViT-B/32 vision + text towers |
| `NVIDIA_NIM_API` | unset | Hosted NVIDIA NIM key (ingester / Cloud Agent development and planning). Not used for BGE-M3 embeddings. Fallback: `NVIDIA_API_KEY` |
| `NVIDIA_NIM_MODEL` | unset | Optional NIM catalog model ID for development calls |
| `OPENROUTER_API_KEY` | unset | OpenRouter inference key (Cloud Agent development and planning). Not used for BGE-M3 embeddings |
| `OPENROUTER_MANAGEMENT_KEY` | unset | OpenRouter management key for attaching NVIDIA / Novita BYOK. Not used for chat or embeddings |
| `OPENROUTER_MODEL` | unset | Optional OpenRouter catalog model ID for development calls |
| `FIGURE_SUMMARY_LLM` | `off` | RAGloader/ingester figure captions: `off` (default), `novita`, or `openrouter` (richer grounded visitor caption). Does not change BGE-M3 ingest embeddings |
| `FIGURE_SUMMARY_LLM_PROVIDER` | `novita` | OpenRouter `provider.only` when figure LLM is `openrouter`: `novita` or `nvidia` |
| `FIGURE_SUMMARY_LLM_MODEL` | unset | Optional catalog ID for figure LLM (`z-ai/glm-4.6` when OpenRouter mode is on and this is unset) |
| `BGE_M3_NOVITA_API_KEY` | unset | Preferred Novita API credential for ingest embeddings |
| `NOVITA_API_KEY` | unset | Embedding/rerank credential if `BGE_M3_NOVITA_API_KEY` is empty (prepaid Model API; not Coding Plan) |
| `CHAT_HELPER_RERANK` | `1` | Reader MCP `chat_helper` calls prepaid Novita `baai/bge-reranker-v2-m3` |
| `CHAT_HELPER_CHAT` | `0` | Set `1` to allow optional Gateway `vmc/cheap` phrasing (`use_chat=true` still required) |
| `AI_GATEWAY_API_KEY` | unset | Dedicated reader Gateway key for optional helper phrasing (not `OPENAI_API_KEY`) |
| `CHAT_HELPER_DAILY_RERANK_CALLS` | `3000` | In-process daily cap for Novita rerank HTTP calls |
| `CHAT_HELPER_DAILY_CHAT_CALLS` | `300` | In-process daily cap for Gateway chat HTTP calls |
| `OPENAI_TOKEN` | unset | Embedding credential if both Novita-named vars are empty |
| `OPENAI_API_KEY` | unset | Embedding credential checked last |
| `RAG_SKIP_DEFAULT_APP` | unset | Set to `1` to skip module-level `create_app()` (used by tests) |
| `RAG_API_TOKEN` | unset | Required Bearer token for `POST /ingest-json`; fallback token for `/mcp` and embedding REST routes |
| `MCP_API_TOKEN` | unset | Preferred Bearer token for `/mcp` and embedding REST routes (wins over `RAG_API_TOKEN`) |
| `MCP_READ_TOKEN` | unset | Optional read-only Bearer for `/mcp` only (`tools/list` omits write tools; write `tools/call` is JSON-RPC 403). Does not authorize HTTP write routes |
| `RAG_SYNC_TOKEN` | unset | Bearer for reader live diff-push API (`/sync/v1/*`); unset → routes return 404 |
| `RAG_SYNC_TOKEN_PREVIOUS` | unset | Optional previous Bearer accepted during token rotation |
| `RAG_SYNC_URL` | unset | Reader origin for ingester live push (e.g. `https://reader.example.com`) |
| `RAG_SYNC_PUSH_ENABLED` / `RAG_SYNC_PUSH_ON_INGEST` | off (default) | Opt-in post-ingest auto-push (`1`/`true`); still needs URL+token |
| `RAG_SYNC_NIGHTLY_OFFLINE` | unset | Set `1` to suppress live push (quiet hours / offline window) |
| `RAG_SYNC_DRY_RUN_ONLY` | unset | Force every reader push session into dry-run (no watermark advance) |
| `MCP_ALLOWED_HOSTS` | production Railway host + localhost | Comma-separated Host allow-list for MCP DNS-rebinding protection |
| `MCP_DISABLE_DNS_REBINDING_PROTECTION` | unset | Set to `1`/`true`/`yes` to accept any Host |
| `RAG_MAX_REMOTE_JSON_BYTES` | `134217728` (128 MiB) | Remote GeoJSON download cap (`obce.json` is ~95 MiB) |
| `RAG_REMOTE_FETCH_TIMEOUT` | `120` | Remote fetch timeout in seconds |
| `RAG_UPLOAD_CHUNK_SIZE` | `52428800` (50 MiB) | Default chunk size for `POST /upload/init` |
| `RAG_UPLOAD_MAX_CHUNK_SIZE` | `52428800` (50 MiB) | Maximum accepted per-chunk body |
| `RAG_UPLOAD_MAX_BYTES` | `536870912` (512 MiB) | Maximum whole-file size for chunked uploads |
| `RAG_UPLOAD_TTL_SECONDS` | `86400` | Staging lifetime for chunked-upload sessions |
| `OCR_ENABLED` | `true` | Run local Tesseract OCR on PDF images during ingest |
| `OCR_LANGS` | `ces+eng` | Tesseract language pack string |
| `OCR_MIN_CONFIDENCE` | `60` | Drop OCR words below this confidence (0–100) |
| `OCR_MIN_CHARS` | `20` | Minimum cleaned OCR length to index a `pdf_image` text vector |
| `PUBLIC_BASE_URL` | unset | Public origin for Google OAuth redirects, MCP image URLs (`/images/...`), and the login-page node address |
| `RAG_NODES` | two production nodes (see below) | Catalog of RAG nodes: JSON array of `{name,url,role}` or a list of `name\|url\|role` entries. Roles: `ZÁPIS`, `ČTENÍ`, `STOP` (also `write`/`read`/`primary`/`replica`). Extra JSON keys are ignored |
| `RAG_NODE_ROLE` | inferred | Role of **this** process (`ZÁPIS+ČTENÍ`, `ČTENÍ`, `STOP`, …). Wins over the catalog match |
| `RAG_NODE_NAME` | inferred | Optional catalog name for this process when URL / Railway service name would not match |
| `RAG_ENFORCE_NODE_ROLE` | unset (off) | Set to `1`/`true`/`yes` to reject HTTP and MCP **writes** on a ČTENÍ or STOP node (403). Off by default |
| `SESSION_SECRET` | ephemeral per process | Cookie session secret; regenerate on restart if unset |
| `GOOGLE_CLIENT_ID` | unset | Google OAuth client ID (required with secret to enable `/ui`) |
| `GOOGLE_CLIENT_SECRET` | unset | Google OAuth client secret |
| `GOOGLE_ALLOWED_EMAILS` | empty (allow all) | Comma-separated Google emails allowed into the console |
| `GOOGLE_ALLOWED_DOMAINS` | empty (allow all) | Comma-separated email domains allowed into the console |

**RAG nodes (login page + `/node-info`):** When `RAG_NODES` is unset, the catalog is `rag-timer-00001`
(`https://rag-timer-00001-production.up.railway.app`, **ZÁPIS+ČTENÍ**) and `rag-timer-00002`
(`https://rag-artnouveau.up.railway.app`, **ČTENÍ**). This process is matched by `RAG_NODE_NAME`,
`RAILWAY_SERVICE_NAME` (including `fastmcp-rag-timer-00002` → `00002`), `PUBLIC_BASE_URL`, or the
request host. Railway-provided `RAILWAY_SERVICE_NAME`, `RAILWAY_REPLICA_REGION`, and
`RAILWAY_ENVIRONMENT_NAME` are shown when present. Other env values are never returned. Write
blocking stays off until `RAG_ENFORCE_NODE_ROLE=1`.

**Split ingest vs query:** Ingest may use Novita or local FastEmbed (`BAAI/bge-m3`, 1024-dim). Search uses
`EMBEDDING_PROVIDER_QUERY` / `EMBEDDING_PROVIDER_SEARCH` — either `novita` or `fastembed` (both must stay
1024-dim BGE-M3). `APP_MODE=reader` defaults query to **novita** when unset (slim image, no local ONNX).
`APP_MODE=all` with default `EMBEDDING_PROVIDER=novita` still needs an explicit query override unless you
set query to `novita` too. Low-RAM readers: `EMBEDDING_PROVIDER_QUERY=novita`; heavier local search:
`EMBEDDING_PROVIDER_QUERY=fastembed` (~4GB+ peak). Novita HTTP vs local ONNX can differ slightly; re-check
recall after provider changes (`scripts/golden_recall_smoke.py`).

**Named vectors:** Qdrant collection `client_domain_knowledge` uses `text_vector` (BGE-M3 1024) and `image_vector` (CLIP `Qdrant/clip-ViT-B-32-vision`, 512). Collections with a single unnamed vector are recreated on startup; **re-ingest all documents** after that recreate. Enable visual search with `IMAGE_EMBEDDING_ENABLED=true` (lazy CLIP load; extra RAM on top of BGE-M3 — risky on 8GB hosts).

The FastEmbed BGE-M3 ONNX download is ~2.3GB on the first FastEmbed query or FastEmbed ingest (~4GB+ RAM peak; 8GB preferred for BGE-M3 alone). A Novita query path does not download it. Production embeddings and `chat_helper` rerank stay prepaid Novita `baai/bge-m3` and `baai/bge-reranker-v2-m3`. `FIGURE_SUMMARY_LLM` defaults to `off` and does not write vectors.
See [embedding provider](docs/embedding-provider.md).
Keep Novita keys in runtime variables; never commit them.

### PDF images and OCR

During PDF ingest, embedded images are extracted with PyMuPDF, deduplicated by SHA-256, and stored
under `processed/{doc_id}/images/`. Images smaller than 64×64 px or 4 KiB are skipped. Local Tesseract
OCR (`ces+eng` in Docker) fills `DocumentMeta.images[]` with optional `ocr_text` / `ocr_confidence`.
When OCR text is long enough, a **`pdf_image`** point gets a `text_vector` (BGE-M3 ingest backend).
With `IMAGE_EMBEDDING_ENABLED=true`, each kept image also receives an `image_vector` (CLIP vision),
including images without OCR. Payloads include `source_type`, `doc_id`, `parent_document`,
`page_number`, `file_path`, `image_id`, `sha256`, and `content_summary` (no image blobs in Qdrant).

Toggling CLIP does not recreate the collection; re-ingest PDFs to backfill `image_vector`.

**Delete:** `DELETE /documents/{doc_id}` (and `rag.document_delete.delete_document`) removes originals, processed files including `images/`, the catalog row, and all Qdrant points with matching `doc_id` (chunks and images). If another document still references this ID via `superseded_by` / `supersedes`, DELETE returns **409** with `linked_ids` (unlink first).

## HTTP API

Embedding REST routes (multipart upload, chunked upload, PDF alias, images, delete, metadata patch, in-place content replace, versions) require `Authorization: Bearer $MCP_API_TOKEN` (or `$RAG_API_TOKEN` if MCP token is unset) or a signed-in Google session. Missing both tokens fail closed with **503**.

- `POST /upload` — PDF, TXT, Markdown, JSON, or GeoJSON → persist + index (small files)
- `POST /upload/init` — start a chunked upload (large files; same auth as `/upload`)
- `PUT /upload/{upload_id}/chunks/{index}` — one raw chunk body (optional `X-Chunk-SHA256`)
- `POST /upload/{upload_id}/complete` — verify SHA-256, assemble on disk, ingest, remove staging
- `GET /upload/{upload_id}` — chunk progress
- `DELETE /upload/{upload_id}` — abort and delete staging (`204`; `404` if unknown)
- `POST /upload-pdf` — PDF-only alias
- `POST /upload-media` — store bytes under `originals/` (not indexed; **no inbound auth**)
- `POST /ingest-json` — Bearer `RAG_API_TOKEN` only; fetch remote GeoJSON/JSON by URL → persist + index
- `GET /documents` — catalog (**no inbound auth**)
- `GET /documents/{doc_id}` — metadata (**no inbound auth**)
- `GET /documents/{doc_id}/text` — processed full text, no re-parse (**no inbound auth**)
- `PUT /documents/{doc_id}/content` — replace indexed text in place (same `doc_id`), archive the previous version, re-chunk and re-embed; same auth as `DELETE`. Required `reason`; `dry_run=true` previews hashes/counts. Process-local `doc_lock` shared with metadata PATCH and DELETE (not cross-process / cross-node)
- `GET /documents/{doc_id}/versions` — list archived versions (no full text by default; `include_text=true` adds it). Same auth as `PUT /documents/{doc_id}/content`
- `POST /documents/{doc_id}/versions/{n}/restore` — restore version `n` through the same safe replace path (archives current first). Same auth; required `reason`
- `PATCH /documents/{doc_id}` — update catalog metadata and matching Qdrant payloads in place (no re-embed; same auth as `DELETE`)
- `PATCH /documents/{doc_id}/metadata` — write or delete verification fields (`set_payload` / JSON
  `null` on whitelist keys; no re-embed; same auth as `DELETE`). Lifecycle field is `doc_status`
  (`active` / `superseded` / `retracted`); `superseded_by` / `supersedes` are rejected here
- `PATCH /documents/{doc_id}/figures/metadata` — bulk per-figure provenance (`source_url`,
  `license_id`, `attribution_text`, `license_status`, `media_asset_id`, `caption`) matched by
  `image_id` (optional `page` / `crop_index`); no re-embed; same auth as `DELETE`. Unknown
  `image_id` values are reported per item. Approved policy (ADR §2.2, 2026-12-03): image bytes may be served when
  attribution is complete, including `license_id=Copyright`. **Implementation gap:** `GET /images/...` still returns
  **403** for `license_id` `Copyright` / `Unknown` and empty/hidden `license_status` ([`image_visibility.py`](rag/image_visibility.py)).
- `POST /documents/{doc_id}/supersede` — atomically link this document as superseded by `new_doc_id`
  (sets both sides + `doc_status=superseded`; optional `correction_note`)
- `POST /documents/{doc_id}/unsupersede` — atomically remove that link from both documents (`doc_status` is deleted only when it is `superseded`)
- `DELETE /documents/{doc_id}` — remove originals, processed files (including `images/` and version history), catalog row, and Qdrant points; **409** if supersession links remain
- `GET /images/{doc_id}/{image_id}` — extracted PDF image bytes (same auth as `POST /upload`; `413` if larger than 50 MiB).
  **Policy:** binaries allowed when provenance/attribution is complete (ADR §2.2, 2026-12-03). **Today:** **403** when
  `license_status` is empty/hidden or `license_id` is `Copyright`/`Unknown` — legacy fail-closed gate, not the approved rule.
- `GET /health` — liveness (`status`, `rag_data_root`, ingest/query embedding providers, `image_embedding_enabled`, `app_mode`, `writes_enabled`, `mcp_write_tools`, `release_id`, `nvidia_nim.configured`, `openrouter.configured`, `openrouter.management_configured`)
- `GET /node-info` — public JSON: this instance (name, public URL, Railway service/region when present), catalog of nodes with Czech roles (`ZÁPIS` / `ČTENÍ` / `STOP`). No secrets
- `GET /` — redirect to `/ui/`
- `GET /ui/` — Google-authenticated RAG console (static shell under `static/`)
- `GET /auth/login`, `/auth/google`, `/auth/callback`, `/auth/logout`, `/auth/me`, `/auth/status` — Google OAuth
- `GET /api/admin/status`, `/documents`, `/documents/{doc_id}`, `/volume`, `/mcp`, `/logs`, `/accounts`, `/accounts/{date}` — console APIs (Google session required)

Listen address is `0.0.0.0` and port `PORT` (default 8080). uvicorn trusts `X-Forwarded-*` (`proxy_headers=True`, `forwarded_allow_ips=*`) and uses `timeout_graceful_shutdown=15`. FastAPI’s `/docs`, `/redoc`, and `/openapi.json` are enabled and unauthenticated.

### Chunked upload (large files)

Use when a single `POST /upload` would exceed proxy or worker limits. Compute the whole-file SHA-256
client-side, split into fixed-size chunks, then complete to run the same ingest path as `/upload`.
Staging lives under `uploads/{upload_id}/` inside `RAG_DATA_ROOT`. Expired sessions return **410**; a
resent chunk with different bytes returns **409**. Complete loads the assembled file into memory
before ingest.

```bash
export MCP_API_TOKEN=your-token
FILE=large.pdf
SIZE=$(wc -c < "$FILE" | tr -d ' ')
SHA=$(sha256sum "$FILE" | awk '{print $1}')
CHUNK=52428800

INIT=$(curl -sS -X POST http://127.0.0.1:8080/upload/init \
  -H "Authorization: Bearer $MCP_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"filename\":\"$(basename "$FILE")\",\"size\":$SIZE,\"sha256\":\"$SHA\",\"chunk_size\":$CHUNK}")
UPLOAD_ID=$(echo "$INIT" | python3 -c "import sys,json; print(json.load(sys.stdin)['upload_id'])")

INDEX=0
OFFSET=0
while [ "$OFFSET" -lt "$SIZE" ]; do
  COUNT=$(( SIZE - OFFSET < CHUNK ? SIZE - OFFSET : CHUNK ))
  dd if="$FILE" bs=1 skip="$OFFSET" count="$COUNT" 2>/dev/null | \
    curl -sS -X PUT "http://127.0.0.1:8080/upload/$UPLOAD_ID/chunks/$INDEX" \
      -H "Authorization: Bearer $MCP_API_TOKEN" \
      --data-binary @-
  INDEX=$((INDEX + 1))
  OFFSET=$((OFFSET + COUNT))
done

curl -sS -X POST "http://127.0.0.1:8080/upload/$UPLOAD_ID/complete" \
  -H "Authorization: Bearer $MCP_API_TOKEN"
```

### Remote GeoJSON (`POST /ingest-json`)

Body is `{"url": "<http(s) URL>"}`. GitHub blob pages are rewritten to `raw.githubusercontent.com`. Any similar GeoJSON is accepted (FeatureCollection, Feature, geometry, or a list of those). Feature attributes (`name`, `id`, `nationalCode`, `properties`, …) are indexed; coordinate rings are not. Private/loopback/metadata hosts are rejected.

```bash
export RAG_API_TOKEN=your-api-token

curl -sS -X POST http://127.0.0.1:8080/ingest-json \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://github.com/siwekm/czech-geojson/blob/master/kraje.json"}'
```

`obce.json` is large (~95 MiB); ingest embeds attribute chunks and may take several minutes.

### Delete a document (`DELETE /documents/{doc_id}`)

Removes the original file, processed artifacts (including `images/`), version history under
`versions/{doc_id}/`, catalog entry, and Qdrant vectors (chunks and image points) for one `doc_id`.
Auth matches `POST /upload`.

Success: `{"status":"deleted","doc_id":"...","filename":"...","chunks_removed":N}`.
Unknown ID: `404` `{"detail":"Document not found"}`. Missing/invalid token: `401`. Tokens unset: `503`.

```bash
export RAG_API_TOKEN=your-api-token

curl -sS -X DELETE \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  http://127.0.0.1:8080/documents/{doc_id}
```

### Replace document content (`PUT /documents/{doc_id}/content`)

Replace the indexed text of an existing document **without changing `doc_id`**. The previous
processed fulltext is archived under `{RAG_DATA_ROOT}/versions/{doc_id}/vNNNN/` (manifest + text),
then the new text is chunked and embedded with the same ingest pipeline / embedding model as
`POST /upload`. Qdrant has no transactions: **new `pdf_chunk` points are inserted first** (generation-
scoped IDs so they cannot overwrite the live points), processed files are updated, then the old
text-chunk points are deleted. If embed or upsert fails, the new points are deleted, processed files
are restored, the unused version snapshot is dropped, and the live document is unchanged. If
deleting the old points fails after the new generation is committed, the call still returns
**200** with `cleanup_pending=true`, leftover IDs/count, and a loud error log (retries first).

Document-level metadata from catalog `extra` (and payload keys identical across every old
chunk) is copied onto the new points. Per-chunk keys that differ between old chunks are **not**
smeared from the first chunk; their names are returned as `dropped_chunk_fields`. Only
`content_hash` and `updated_at` are always rewritten. **`pdf_image` and `pdf_figure` points are
kept** (same vectors and image files); their `content_hash` / `updated_at` (and figure `sha256`)
are updated in place. **`locality_links` rows are not deleted**; the response includes
`affected_locality_links`. Those links still point at ingest-time chunk UUIDs, so they need a
later re-link. After replace, live chunk IDs are `uuid5(doc_id:g{generation}:{chunk_index})` and
no longer equal `stable_point_id(doc_id, chunk_index)`. PDF originals stay on disk; this endpoint
replaces extracted/indexed text, not PDF bytes. Text and successfully parsed JSON originals are
overwritten to match the new content.

Replace, restore, `PATCH /documents/{doc_id}/metadata`, and `DELETE /documents/{doc_id}` share a
**process-local** `doc_lock` (`rag/doc_locks.py`). It does not coordinate across processes or
between nodes `00001`/`00002`. Version snapshots live only on the node volume and are not
replicated.

Required: same Bearer (or Google session) as `POST /upload` / `DELETE`, and a non-empty `reason`
(JSON body or query param). `dry_run=true` returns old/new hashes, chunk counts, `next_version`,
`dropped_chunk_fields`, and `affected_locality_links` without writing. Identical content returns
`{"status":"unchanged",...}` and does not create a version. Unknown `doc_id`: **404**. Missing
reason: **400**. Missing/invalid token: **401**.

```bash
export RAG_API_TOKEN=your-api-token

curl -sS -X PUT \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content":"Corrected full text…","reason":"OCR fix"}' \
  http://127.0.0.1:8080/documents/{doc_id}/content

curl -sS -X PUT \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content":"Corrected full text…","reason":"OCR fix","dry_run":true}' \
  http://127.0.0.1:8080/documents/{doc_id}/content
```

List versions with `GET /documents/{doc_id}/versions` (same auth). Full text is omitted unless
`include_text=true`. Restore with `POST /documents/{doc_id}/versions/{n}/restore` and a `reason`;
that path archives the live text first, then runs the same safe replace.

```bash
curl -sS -H "Authorization: Bearer $RAG_API_TOKEN" \
  "http://127.0.0.1:8080/documents/{doc_id}/versions"

curl -sS -X POST \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"reason":"undo last edit"}' \
  http://127.0.0.1:8080/documents/{doc_id}/versions/1/restore
```

### Patch document metadata (`PATCH /documents/{doc_id}`)

Rename a stored document or merge custom `extra` keys without re-uploading or re-embedding. Auth
matches `DELETE /documents/{doc_id}`. Allowed JSON fields: `filename` (same suffix as the stored file)
and `extra` (object; JSON `null` removes a key). Unknown fields are rejected. Vectors are left
untouched; Qdrant payloads are updated with `set_payload` (`parent_document` / `source` / nested
`extra`).

Success: `{"status":"updated","doc_id","filename","updated_fields","points_updated","locality_links_updated","meta"}`.
Unknown ID: `404` `{"detail":"Document not found"}`. Invalid body: `400` or `422`. Missing/invalid
token: `401`. Tokens unset: `503`.

```bash
export RAG_API_TOKEN=your-api-token

curl -sS -X PATCH \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"filename":"renamed.txt","extra":{"akon_id":"AK110_057"}}' \
  http://127.0.0.1:8080/documents/{doc_id}
```

### Patch verification fields (`PATCH /documents/{doc_id}/metadata`)

Write RAGloader verification fields onto catalog `extra` and matching Qdrant payloads (`set_payload`
for non-null values; JSON `null` deletes whitelist keys via `delete_payload`). No re-embed; `doc_id`,
stored text, embeddings, and Qdrant points are unchanged. Same auth as `DELETE` (Bearer
`MCP_API_TOKEN` / `RAG_API_TOKEN` or Google session). MCP `update_document_metadata` mirrors this
behavior.

Non-null patches apply full fields on text/image chunk points (including `verification[]`). Figure
and page-image points receive only `figure_payload_fields` (flat keys; nested `verification[]` is not
written there). New uploads also store these fields when the optional `metadata` JSON form field (or
MCP `ingest_text` `metadata`) is provided; `reliability` defaults to `1`. `overeni_souhrn` is
a GPS verification log, truncated to 300 characters; quotes are truncated to 500. The response
includes `truncated` with every clipped field path. Trails visitor blurbs do not read
`overeni_souhrn` ([Trails caption consumer](#trails-caption-consumer)). Each `verification[]` item may include `method`, `compared_value`, `found_value`,
`threshold`, and `evidence_type`.

**Deleting fields with JSON `null`.** Only these keys accept `null` (defined in code as
`DELETABLE_VERIFICATION_FIELDS`): `verification`, `verification_status`, `verified_by`,
`verified_at`, `verified_source_url`, `verified_quote`, `reliability`, `source_axis`, `source_key`,
`content_hash`, `overeni_souhrn`, `qg_trida`, `qg_flagy`, `qg_verze`, `doc_status`,
`correction_note`. `source_key` and `content_hash`
may be nulled only in the same request as `verification: null` (full verification rollback); otherwise
the API returns **400**. `qg_trida`, `qg_flagy`, and `qg_verze` are plain deletes. `doc_status` and `correction_note` are
also plain deletes, with invariants: `doc_status=superseded` requires an existing `superseded_by`
link (only the supersede endpoint creates that link); `doc_status=retracted` requires a non-empty
`correction_note`; `doc_status: null` or `doc_status: active` while `superseded_by` is set is
**400** (use unsupersede). `null` on any other field — for example `tags`, `obec_kod`, `gps_presnost`,
`extrakce_model`, `fakt_ref`, `superseded_by`, `supersedes` — returns **400**. Direct writes of
`superseded_by` / `supersedes` (including `null`) point at `POST /documents/{doc_id}/supersede` and
`POST /documents/{doc_id}/unsupersede`. Successful responses list removals in `deleted_fields`
alongside `updated_fields`, `points_updated`, and `figures_updated`. Operating convention (outside
this repo): RAGloader logs each deletion to `rag-changes.jsonl` with action `metadata_unset` and the
list of fields.

```bash
curl -sS -X PATCH \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"reliability":2,"qg_verze":"2026-11-12:abcd","overeni_souhrn":"wiki strop 2"}' \
  http://127.0.0.1:8080/documents/{doc_id}/metadata

curl -sS -X PATCH \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"verified_by":null}' \
  http://127.0.0.1:8080/documents/{doc_id}/metadata
# → {"status":"updated","deleted_fields":["verified_by"],…}
```

### Patch per-figure metadata (`PATCH /documents/{doc_id}/figures/metadata`)

Backfill Kramerius (or other) provenance onto already-ingested `pdf_figure` / `pdf_image`
records without re-embedding. Same auth as `DELETE`. Each item is matched by `image_id`.
Optional 0-based `page` / `page_number`, `figure_id`, and `crop_index` (index among figures
on that page) are extra constraints. Allowed fields: `source_url`, `license_id`,
`attribution_text`, `license_status`, `media_asset_id`, `caption`. Unknown `image_id` values
are returned as `not_found` items; the rest of the batch still applies. Repeating the same
body is idempotent (`unchanged`). Setting provenance does not by itself change §2.2 policy (attributed `Copyright` may be
hostable). **Implementation gap:** `GET /images/{doc_id}/{image_id}` still returns **403** for empty/hidden
`license_status` or `license_id` `Copyright` / `Unknown` until `image_binary_serving_allowed()` matches ADR §2.2.

MCP `update_figure_metadata` mirrors this. Search hits (`search_domain_knowledge` JSON,
`search_with_context`, `get_document_chunks`, `get_document_images` figures) always expose
`page` / `page_number` and `source_url`, falling back to document-level `source_url` when
the chunk or figure has none.

```bash
curl -sS -X PATCH \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"figures":[{"image_id":"9981e4e524e1b54c","page":0,"source_url":"https://kramerius.example/uuid","license_id":"PD","attribution_text":"Volné směry","license_status":"published"}]}' \
  http://127.0.0.1:8080/documents/{doc_id}/figures/metadata
```

### Supersede a document (`POST /documents/{doc_id}/supersede`)

When a fact is replaced by a new upload, link the old document to the new one **atomically**. The
path ID is the old document. The body is `{"new_doc_id":"…","correction_note":"…"}` (`correction_note`
optional, truncated at 500 characters like other quote fields). The server sets:

- old: `superseded_by=new_doc_id`, `doc_status=superseded`, optional `correction_note`
- new: `supersedes` list containing the old ID (append, no duplicates)

It does **not** change `new.doc_status`, auto-write other documents, re-embed, or delete points.
Self-links, missing IDs, cycles (`A→B→A` and longer), and a replacement that is itself
`superseded` / `retracted` return **400**. If the old document is
already superseded by a different ID, unlink first (**400**). Repeat of the same pair is idempotent.
If the second document write fails, the first document is rolled back so the pair stays consistent.
`GET /documents/{doc_id}` shows `doc_status` (lifecycle) beside catalog ingest `status` (`ready`). Search
(`search_domain_knowledge`, `search_images`, `list_image_records`, `list_geo_refinements`) omits
`superseded` / `retracted` by default; pass `include_superseded=true` to include them. Direct GET by
ID and `get_document_text` keep working.

```bash
curl -sS -X POST \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"new_doc_id":"NEW_DOC_ID","correction_note":"year was 1920, not 1923"}' \
  http://127.0.0.1:8080/documents/{old_doc_id}/supersede

curl -sS -X POST \
  -H "Authorization: Bearer $RAG_API_TOKEN" \
  http://127.0.0.1:8080/documents/{old_doc_id}/unsupersede
```

To retract without a replacement, `PATCH /documents/{doc_id}/metadata` with
`{"doc_status":"retracted","correction_note":"…"}`.

## MCP (AI clients)

Streamable HTTP MCP is mounted at **`/mcp`** (`stateless_http=True`, `streamable_http_path="/"` so the endpoint is `/mcp`, not `/mcp/mcp`). The mount is wrapped with bearer auth and an ASGI helper that finishes SSE responses on process shutdown. Tools:

- `list_documents` (optional `since=` ISO timestamp vs `uploaded_at`)
- `get_document_text`
- `get_document_chunks`
- `get_document_images`
- `get_image` (inline image up to 5 MiB, otherwise a URL hint; accepts extracted `image_id` or full-page ID `page:{doc_id}:{page}`)
- `get_page_image` (`doc_id`, 1-based `page`) — lazy JPEG render from stored PDF (`PAGE_RENDER_DPI`, `PAGE_RENDER_QUALITY`)
- `get_page_highlights` (`doc_id`, `page`, `query`) — JSON boxes `{page_width, page_height, highlights:[{x0,y0,x1,y1,text,method}]}` (normalized 0–1)
- `ingest_text`
- `update_document` (`doc_id`, optional `filename`, optional `extra`) — patch catalog + Qdrant payloads, no re-embed
- `update_document_metadata` (`doc_id`, optional `metadata`) — patch verification payload fields (`null` deletes whitelist keys), no re-embed. Rejects `superseded_by` / `supersedes`
- `supersede_document` (`old_doc_id`, `new_doc_id`, optional `correction_note`) — atomic both-sides link + `doc_status=superseded`
- `unsupersede_document` (`old_doc_id`) — atomic unlink
- `search_domain_knowledge` (text `text_vector` only; optional `obec_id` / `cast_obce` payload filter; PDF hits add `page_image_id`; optional `format=json`; optional `include_superseded=true`)
- `chat_helper` (retrieve + prepaid Novita rerank; optional Gateway `vmc/cheap` phrasing off by default; JSON hits plus related neighbor facts; read-only)
- `search_images` (CLIP `image_vector`; optional `hybrid=true`; PDF hits add `page_image_id`; optional `format=json`; optional `precision` / `needs_refinement` filters on `geo_refined`; optional `include_superseded=true`)
- `link_locality` (upsert document-municipality links into payload-only `locality_links`; forwards to Trails when configured; no embeddings)
- `list_links` (filter `doc_id` / `obec_id` / `status` / `ambiguous` / `locality_level` / `cast_obce`, paginate with `limit` / `offset`)
- `verify_link` (set `verification_status` / verifier / notes on an existing locality_links point; forwards to Trails when configured)
- `link_stats` (counts by status, method, obec, ambiguous, locality_level)
- `sync_links_to_trails` (idempotent backfill of `locality_links` to TrailsAssemblage; `dry_run` option)
- `sync_layer_objects_to_trails` (idempotent backfill of curated Trails `layer_objects` from `geo_refined` metadata; `dry_run` option; needs `TRAILS_LAYER_OBJECTS_FORWARD=1`)
- `refine_geo` (`doc_id`, optional `chunk_index` / `image_id`, `geo_refined`, `dry_run=true`) — store refined GPS **beside** original `lat`/`lon` (never overwritten); writes append `geo_refined_history` and are idempotent; on write, best-effort Diff Push + Trails layer_objects forward (parallel)
- `refine_geo_batch` (`items: [{doc_id, chunk_index?, image_id?, geo_refined}]`, `dry_run=true`) — same guarantees, per-item `ok` / `would_change` / `changed` / `error`; max **200** items per call
- `list_image_records` (optional `doc_id` / verification `status` / geo filters; optional `include_superseded=true`)
- `list_geo_refinements` (`filter` or individual `precision` / `status` / `confidence_level` / `needs_refinement` / `verified` / `doc_id`, paginated; optional `include_superseded=true`)

No MCP resources or prompts. `/mcp` requires bearer auth (see below). There is no stdio MCP entrypoint.

### Refined GPS (`geo_refined`)

Original coordinates stay on the record (`lat`/`lon`, or a GeoJSON `geom` Point). An optional `geo_refined` object is stored on document metadata (`meta.json`), chunk JSON, and Qdrant image/chunk payloads via `set_payload` (no re-embed, no schema migration). Existing documents without the field keep working.

```json
{
  "lat": 49.1951,
  "lon": 16.6080,
  "precision": "building",
  "precision_m": 15,
  "confidence": 0.86,
  "confidence_level": "high",
  "status": "zpresneno",
  "sources": [{"type": "wikidata_p625", "url": "https://www.wikidata.org/wiki/Q123", "distance_m": 12.4}],
  "method": "wikidata_p625",
  "distance_m": 6120,
  "needs_refinement": false,
  "verified": false,
  "refined_by": "gps-review",
  "refined_at": "2026-11-09T18:00:00+00:00",
  "note": "Deutsches Haus"
}
```

`precision` is `municipality|cast_obce|street|building`. `status` is `overeno|zpresneno|priblizne|rozpor`. `confidence_level` is `high|medium|low`. Source `type` is `ruian_adresni_misto|wikidata_p625|commons_camera|nominatim|osm_building|manual`. `needs_refinement` defaults to true for medium/low or `rozpor`. `dry_run=true` (the default) returns old vs new without writing.

`GeoRefined` (`rag/geo_refined.py`) sets `extra=forbid`. The object has `note` and the fields above. It has no `ulice` or `address` key. Trails may treat a street-like `note` as the street line when `precision` is `building` or `street`. Method notes (Wikidata P625) and Wikidata `Q…` IDs are not streets.

Search hits, `list_image_records`, and `get_document_images` / `get_document_chunks` prefer `geo_refined` when present, else original, and expose both plus `geo_source: refined|original`.
`list_image_records` and `search_images` accept optional `precision` and `needs_refinement` filters.
Those payloads stay coordinates and `geo_refined`.
Street lines and visitor blurbs are Trails fields, derived after the document GET.

Backfill after deploy: call `refine_geo_batch` in pages of ≤200 (try `dry_run=true` first). Same bearer auth as `link_locality`.

### Trails curated `layer_objects` (opt-in)

When `TRAILS_API_URL`, `TRAILS_API_TOKEN`, and **`TRAILS_LAYER_OBJECTS_FORWARD=1`** are set on an **ingester** (never on a reader), post-mutate hooks call `maybe_forward_layer_objects` **in parallel with Diff Push** (neither waits on the other). Payload is metadata-only (no Qdrant vector export):

- Qualify: `geo_refined.status ∈ {overeno, zpresneno}`, `confidence >= 0.8`, `precision ∈ {building, street}`, v1 content = secese buildings + facades
- Buildings → `pr_stav_nazev=budova` (doc-level); facades → one object per image (`rag_doc_id` + `rag_image_id`, `fasáda`)
- `POST /catalog/objects` body `{items:[{op, rag_doc_id, rag_image_id?, lon, lat, hlavni_prvek, pr_stav_nazev, geo_*, fingerprint, images?}]}` (Trails #44). Ack per `items[].status`; failures → `{RAG_DATA_ROOT}/trails_objects_outbox.json` (separate lock)
- Optional `images[]` on building upserts: licensed Commons files parsed from markdown/metadata (`commons_file`, `source_url`, `license`, `author`, `license_url`). `fingerprint` includes `images` so backfill refreshes already-acked rows
- Optional `TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE=1` (default off): also forward **`BRNO-…`** building docs with qualifying `geo_refined` and a licensed Commons photo when they fail the secese tag gate (operator choice whether to enable)
- Soft-absent (`op=absent`) when deleted/retracted/superseded/falls below gate; Trails home map must hide soft-removed rows
- Backfill: MCP `sync_layer_objects_to_trails(dry_run=true|false)` or `python scripts/rag-sync-layer-objects.py --dry-run`

### Trails caption consumer

Live on `https://trail.animarium.ai` (TrailsAssemblage [#63](https://github.com/mkrejp/TrailsAssemblage/pull/63) and [#64](https://github.com/mkrejp/TrailsAssemblage/pull/64)). Trails owns the caption columns. This service keeps the existing document and `geo_refined` shapes.

Trails `POST /catalog/objects/captions` (Bearer `TRAILS_API_TOKEN` on the Trails host) reads the **reader**:

- `GET /documents/{doc_id}`
- `GET /documents/{doc_id}/text`

Both routes are unauthenticated. Facades of one document share one text fetch. The call leaves RAG geometry, vectors, and catalog rows unchanged.

| Trails display | Where Trails reads it |
| --- | --- |
| Street | `**Ulice:**` or `**Adresa:**` in the full text, or a street-like `geo_refined.note` when `precision` is `building` or `street`. Method notes (Wikidata P625) and Wikidata `Q…` IDs are not streets. |
| Short description | Trails-side extractive text: an explicit `**Popis:**` when present, then the first sentence under `## Shrnutí`, then `## Popisek` / `## Popis`, then the first other prose sentence. Optional Novita `baai/bge-m3` ranking runs in Trails when `TRAILS_CAPTION_EMBED=1`. |

`overeni_souhrn` stays the GPS verification log on metadata PATCH (300 characters). It is the verification record, and Trails leaves it out of the visitor blurb.

Search JSON (`format=json`) keeps `lat`, `lon`, `geo_source`, and `geo_refined`. `street_address` and `short_description` stay on the Trails catalog row. Production embeddings and rerank stay prepaid Novita. Caption generation is a Trails read of stored Markdown.

### Frontend contract (`fastmcp-rag-timer-frontend`)

Search hits can show the PDF page with query highlights without re-ingest. Qdrant payloads still use **0-based** `page_number`; page image IDs use **1-based** human page numbers.

| Field | Meaning |
| --- | --- |
| `page_image_id` | `page:{doc_id}:{page}` where `{page}` is 1-based (e.g. payload `page_number=0` → `page:…:1`) |
| `page_url` | Text citations only: absolute URL when `PUBLIC_BASE_URL` is set |

**Page image HTTP (same Bearer as upload):**

```http
GET /images/{doc_id}/page:{doc_id}:1
Authorization: Bearer $RAG_API_TOKEN
```

The frontend may proxy this as `GET /api/images/{page_image_id}` (URL-encode colons).

**Highlights (MCP):**

```json
// tools/call get_page_highlights
{"doc_id": "…", "page": 1, "query": "Praha", "max_hits": 20}
```

**Structured search (optional):**

```json
// search_domain_knowledge format=json
[
  {
    "doc_id": "…",
    "parent_document": "report.pdf",
    "source_type": "pdf_chunk",
    "page_number": 0,
    "page_image_id": "page:…:1",
    "image_id": null,
    "url": null,
    "score": 0.82,
    "content": "…",
    "lat": 49.1951,
    "lon": 16.6080,
    "geo_source": "refined",
    "geo_original": {"lat": 49.2, "lon": 16.6},
    "geo_refined": {"lat": 49.1951, "lon": 16.6080, "precision": "building"}
  }
]
```

Default `format=text` leaves legacy `Source:` / `Content:` blocks unchanged and only appends `page_image_id` / `page_url` on PDF `pdf_chunk` / `pdf_figure` hits (`search_images`: `pdf_image` / `pdf_figure`). When coordinates exist, text headers also append `lat` / `lon` / `geo_source`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — process roles (`APP_MODE`), split deploy, components, MCP/HTTP by mode, RAG pipeline, configuration, security.
- [Split deploy](docs/SPLIT_DEPLOY.md) — reader vs ingester images, env defaults, incremental publish.
- [Connectivity](docs/CONNECTIVITY.md) — trust boundaries, clients vs modes, publish path, ports, auth, embedding egress.
- [Embedding connectivity](docs/CONNECTIVITY.md#embedding-connectivity) — Novita embeddings API, auth, egress, timeouts, privacy, and cost.
- [Embedding provider](docs/embedding-provider.md) — split ingest/query providers, named vectors, and Qdrant layout.
- [AI agents](docs/AI_AGENTS.md) — Marek's agent roles, cooperation rules, and [agents.json](docs/agents.json) for cloud agents.
- [Trails caption consumer](#trails-caption-consumer) — reader `GET /documents/{id}` and `/text`; street and blurb stay on Trails.

## Package layout

```text
main.py                 # monolith entrypoint (APP_MODE=all)
reader_main.py          # reader entrypoint (defaults APP_MODE=reader)
ingester_main.py        # ingester entrypoint (defaults APP_MODE=ingester)
Dockerfile              # monolith image
Dockerfile.reader       # slim reader (Novita query default; no Tesseract/fastembed)
Dockerfile.ingester     # writer image (Tesseract + fastembed; Novita ingest default)
scripts/rag-publish.py  # incremental release manifest from writer root
scripts/rag-apply-release.sh  # apply release on reader (stop app first)
rag/
  app_mode.py           # APP_MODE resolution, health flags, MCP write gating
  publish/              # release manifest, diff, apply (files only)
  app.py                # create_app() — FastAPI, FastMCP mount, UI, lifespan
  routes.py             # HTTP API (upload, ingest-json, documents, images)
  admin_routes.py       # Google-gated /api/admin
  google_oauth.py       # /auth/* Google login
  mcp_tools.py          # FastMCP tools
  chunked_upload.py     # server-side chunk staging and reassembly
  asgi_shutdown.py      # finish MCP SSE responses on SIGTERM
  storage.py            # /data/rag originals + processed + index
  processing.py         # PDF/text/GeoJSON extract + chunk
  pdf_images.py         # PyMuPDF embedded image extraction
  pdf_pages.py          # lazy full-page JPEG render + highlight boxes
  page_ids.py           # page:{doc_id}:{page} identifiers
  ocr.py                # local Tesseract OCR for extracted images
  payloads.py           # Qdrant payload builders
  geo_refined.py        # geo_refined schema, prefer-refined helpers
  geo_index.py          # refine_geo / refine_geo_batch / list_geo_refinements
  document_delete.py    # remove one document from disk + Qdrant
  doc_locks.py          # process-local per-doc_id lock (sorted unique IDs)
  document_replace.py   # in-place text replace + versions/{doc_id} snapshots
  geojson.py            # generic GeoJSON → RAG text
  remote.py             # fetch remote JSON (GitHub blob → raw, SSRF guards)
  auth.py               # inbound bearer for /ingest-json, /mcp, embedding REST
  embeddings.py         # Novita ingest and/or local FastEmbed BGE-M3
  image_embed.py        # local CLIP for image_vector
  accounting.py         # per-day token/comms accounting under /data/accnt
  ingest.py             # persist + index pipeline
  vectorstore.py        # local Qdrant named vectors
  trails_sync.py        # TrailsAssemblage locality-link HTTP forward + outbox
  trails_layer_objects.py  # curated layer_objects forward (parallel to Diff Push)
  logging_setup.py      # rag logger + in-memory ring buffer
  config.py             # env defaults
static/                 # RAG console (index.html, app.js, styles.css)
scripts/golden_recall_smoke.py
scripts/rag-sync-layer-objects.py
```

## Local run

Startup validates ingest and query are both supported BGE-M3 1024-dim providers. For a local monolith with Novita ingest only, set `EMBEDDING_PROVIDER_QUERY=fastembed` or `novita`.

```bash
export RAG_DATA_ROOT=./data/rag
export EMBEDDING_PROVIDER_QUERY=fastembed
export BGE_M3_NOVITA_API_KEY=your-novita-key
export RAG_API_TOKEN=your-api-token
python main.py

# Local ONNX for ingest as well as query (first embed downloads ~2.3GB):
# export EMBEDDING_PROVIDER=fastembed

# Optional TrailsAssemblage locality-link forward (both required; unset = off):
# export TRAILS_API_URL=https://trail.animarium.ai
# export TRAILS_API_TOKEN=...
# Optional curated layer_objects forward (default off; ingester only):
# export TRAILS_LAYER_OBJECTS_FORWARD=1
```

## Tests

```bash
pip install pytest pytest-mock 'mcp[cli]<2' fastapi uvicorn pypdf pymupdf pillow pytesseract 'qdrant-client>=1.12,<2' requests python-multipart itsdangerous fastembed
pytest -q
```

Optional integration tests (phrase-only-in-image search) require the Tesseract binary (`tesseract-ocr`, `tesseract-ocr-ces`, `tesseract-ocr-eng`). They are marked `integration` and skip when Tesseract is missing.

CI (`.github/workflows/`) runs Super Linter on changed files, pytest on Python 3.11 (same interpreter as the Dockerfile), and builds the Docker image.

## Connecting MCP clients

Endpoint: `https://rag-timer-00001-production.up.railway.app/mcp/` (Streamable HTTP, stateless; keep the trailing slash).

Auth: the **whole `/mcp` endpoint** requires `Authorization: Bearer <token>`.
The write token comes from `MCP_API_TOKEN`; if that is unset, `RAG_API_TOKEN` is used.
When `MCP_READ_TOKEN` is set, `/mcp` also accepts that token as **read-only**: `tools/list` returns only read tools, and `tools/call` of any write tool is a JSON-RPC error with HTTP **403**, including on `APP_MODE=ingester`. `MCP_READ_TOKEN` does not authorize HTTP write routes (`/upload`, `/upload-pdf`, document mutations, `/ingest-json`, `/sync/v1/*`, `/api/admin/*`).
If neither write token is set and `MCP_READ_TOKEN` is also unset, `/mcp` and the embedding REST routes (`/upload`, chunked upload, `/upload-pdf`, `GET /images/...`, `PATCH`/`DELETE /documents/{doc_id}`, `PUT /documents/{doc_id}/content`, versions) fail closed with 503 and log a warning.
Those embedding REST routes also accept a signed-in Google session, which the console uses.
`POST /ingest-json` requires `RAG_API_TOKEN` specifically (not the MCP token, unless they are the same value). Tokens are compared in constant time and are never logged.

Host allow-list (MCP DNS-rebinding protection): `MCP_ALLOWED_HOSTS` takes a comma-separated list. The default is `rag-timer-00001-production.up.railway.app` plus localhost/127.0.0.1 (including `localhost:*` / `127.0.0.1:*`). Set `MCP_DISABLE_DNS_REBINDING_PROTECTION=1` to accept any Host.

Cursor `mcp.json`:

```json
{ "mcpServers": { "rag-timer": {
  "url": "https://rag-timer-00001-production.up.railway.app/mcp/",
  "headers": { "Authorization": "Bearer ${env:MCP_API_TOKEN}" } } } }
```

Claude Desktop (via mcp-remote):

```json
{ "mcpServers": { "rag-timer": {
  "command": "npx",
  "args": ["-y", "mcp-remote", "https://rag-timer-00001-production.up.railway.app/mcp/",
           "--header", "Authorization:Bearer ${MCP_API_TOKEN}"],
  "env": { "MCP_API_TOKEN": "<token>" } } } }
```
