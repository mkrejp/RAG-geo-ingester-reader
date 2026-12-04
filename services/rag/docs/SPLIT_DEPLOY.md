# Reader / ingester split deploy

One repository, two roles. Either role can run on **Railway, Coolify, or a raw VPS**.

| Role | `APP_MODE` | Typical RAM | DNS (example) |
| --- | --- | --- | --- |
| Reader (ČTENÍ) | `reader` | ~0.5–1.5 GB (Novita query) | `art-nouveau-rag.animarium.ai` **(Assumption — not live until deployed)** |
| Ingester (ZÁPIS) | `ingester` | ~1.5–3 GB (Novita ingest + OCR) | `art-nouveau-rag-ingest.animarium.ai` **(Assumption)** |
| Monolith | `all` (default) | as before | existing Railway hosts (`rag-timer-00001`, etc.) |

Aliases: `APP_MODE` or `RAG_APP_MODE`. Shortcuts: `readonly`→reader, `ingest`→ingester.

## Decided topology (2026-11-18)

**Warm reader + cold ingester.**

| Piece | Where (now) | State | Notes |
| --- | --- | --- | --- |
| Reader | **Railway** | Always running (warm) | Public read/MCP; ~4 GB+ plan with Novita query; custom domain when cut over |
| Ingester | **Railway** | **Stopped** most of the time (cold) | Start only to ingest → publish → apply on reader → stop again; volume kept |
| Hetzner / Coolify | — | **Deferred** | No VPS, no Coolify apps, no Hostinger DNS until Marek calls the system stable / release-ready |

Coolify/VPS contract below stays valid for later migration; **do not** provision it yet.

---

## Behaviour by mode

**Reader**

- `enforce_node_role()` is always on: `NodeWriteGuard` returns **403** on HTTP write paths (except `/sync/v1/*` when `RAG_SYNC_TOKEN` is configured); mutating MCP tools are **not registered** (`mcp_write_tools=false` on `/health`).
- `resolve_node_role_override()` defaults this instance to **ČTENÍ** when `RAG_NODE_ROLE` is unset.
- Defaults `EMBEDDING_PROVIDER_QUERY` to `novita` when unset (no local BGE-M3 in `Dockerfile.reader`).
- Prefer `IMAGE_EMBEDDING_ENABLED=false` (CLIP is heavy).
- Keeps serving reads/MCP while the ingester is stopped.
- Unauthenticated `GET /documents/{doc_id}` and `GET /documents/{doc_id}/text` are what Trails `POST /catalog/objects/captions` reads (`RAG_READER_URL` on the Trails host).
  Trails reads the street from `**Ulice:**` / `**Adresa:**`, or from a street-like `geo_refined.note` when precision is `building` or `street` (Wikidata P625 method notes and `Q…` IDs are verification notes).
  The short description is Trails-side extractive text from `## Shrnutí` / `## Popisek` / the first prose.
  The reader stores `geo_refined` as implemented (`extra=forbid`, no `ulice` / `address`) and keeps `overeni_souhrn` as the GPS verification log.
  Search hits stay coordinates plus `geo_refined`.
  Query embeddings and `chat_helper` rerank stay prepaid Novita.

**Ingester**

- Defaults role to ZÁPIS+ČTENÍ when `RAG_NODE_ROLE` unset.
- Runs upload/ingest/OCR; builds incremental releases via `scripts/rag-publish.py`.
- `FIGURE_SUMMARY_LLM` stays `off` unless Marek enables it.
  `openrouter` needs `OPENROUTER_API_KEY` and pins `FIGURE_SUMMARY_LLM_PROVIDER` to `novita` or `nvidia`.
  `novita` chat uses `NOVITA_API_KEY`.
  Either mode falls back to extractive text and does not write vectors.
  Ingest embeddings stay `EMBEDDING_PROVIDER_INGEST=novita` (`baai/bge-m3`).
  `NVIDIA_NIM_API` and `OPENROUTER_MANAGEMENT_KEY` are development credentials (BYOK script `scripts/openrouter_byok_sync.py`).
  Embed and rerank stay direct prepaid Novita.

**All**

- Historical single-process behaviour (`main.py` / root `Dockerfile`).

## Images

| Mode | Dockerfile | Build context | Entrypoint / CMD | Listen port | Health |
| --- | --- | --- | --- | --- | --- |
| Reader | `Dockerfile.reader` | repository root (`.`) | `/app/deploy/reader-start.sh` (`RAG_NODE_ENTRY=reader_main.py`) | `8080` (`PORT` override) | `GET /health` |
| Ingester | `Dockerfile.ingester` | repository root (`.`) | `/app/deploy/node-start.sh` (`RAG_NODE_ENTRY=ingester_main.py`) | `8080` (`PORT` override) | `GET /health` |
| Monolith | `Dockerfile` | repository root (`.`) | `python main.py` | `8080` (`PORT` override) | `GET /health` |

Examples: `deploy/vps/docker-compose.yml`, `deploy/railway/README.md`.

Orchestrator healthcheck: path `/health`, port matching the container listen port (default **8080**). Images do not bake a Docker `HEALTHCHECK`.

---

## Railway (current priority)

Same images and env contract as Coolify; two Railway services, **two volumes** (never shared).

### Services

| Service | Image | `APP_MODE` | Domain (when configured) | Runtime |
| --- | --- | --- | --- | --- |
| Reader | `Dockerfile.reader` | `reader` | `art-nouveau-rag.animarium.ai` (later) / Railway URL now | Always on |
| Ingester | `Dockerfile.ingester` | `ingester` | `art-nouveau-rag-ingest.animarium.ai` (optional) / Railway URL | Start on demand, then stop |

Volume each: mount at `/data`, `RAG_DATA_ROOT=/data/rag`. Observed size ~**39 GB** per full copy → plan **≥ 50–60 GB** volume capacity on the reader (smallest sensible: enough for current seed + ~20% headroom; do not shrink below used bytes).

Memory: reader **≥ 4 GB** with Novita + CLIP off (2 GB previously OOMed under load). Ingester **≥ 4 GB** while running (Novita + Tesseract); no need to keep it allocated when stopped.

### (a) Cold ingester: start / stop / where it lives

**Recommendation: keep the cold ingester on Railway** (volume attached, service stopped). That matches Marek’s cost goal and avoids a second always-on host. CoolifyHoster does **not** need to manage this unless Marek asks.

Operator loop (Railway dashboard or API — whoever Marek designates):

1. **Start** the ingester service; wait until `GET /health` on the ingest URL returns `status=ok`, `app_mode=ingester`.
2. Perform uploads / OCR / ingest against the **ingester** URL only (Bearer `MCP_API_TOKEN` / `RAG_API_TOKEN`).
3. **Live push** to the reader (post-ingest hook or `scripts/rag-diff-push.py`) when `RAG_SYNC_URL` + `RAG_SYNC_TOKEN` are set. Fall back to CLI stop-apply only for DR (see below).
4. Confirm reader `/health` and a sample search.
5. **Stop** the ingester service again; leave its volume attached (billed storage only).

While cold: clients must not send writes to the reader (they get 403). Writes to the ingest hostname fail at the edge (connection refused / Railway offline) until the service is started — that is expected.

### (b) Incremental publish (ingester → reader) in practice

Volumes are independent. There is **no** shared live Qdrant between services. Vectors travel with each publish (reader does **not** re-embed).

#### Happy path: live diff push (Option A)

After a successful ingest batch, the **ingester** pushes a delta to the warm **reader** over an authenticated sync API. Apply runs **in-process** on the reader using the already-open `QdrantClient` (never open a second `QdrantClient(path=)` beside the app).

| Piece | Detail |
| --- | --- |
| Chunk target | **32 MiB** (soft max 64 MiB, hard reject > 96 MiB) |
| Staging | Reader writes under `.sync/incoming/<release_id>/` |
| Watermark | Reader `release.json` (`rag.publish.release_state`) |
| Diff | `build_file_diff` + `catalog_fingerprint` |
| Auth | Bearer **`RAG_SYNC_TOKEN`** (or **`RAG_SYNC_TOKEN_PREVIOUS`** during rotation); separate from MCP / `RAG_API_TOKEN` |
| Triggers | Opt-in post-ingest hook (`RAG_SYNC_PUSH_ENABLED=1`); optional `scripts/rag-diff-push.py`; cron as future safety-net |
| Soft rollback | Before apply, snapshot touched docs under `.sync/rollback/<release_id>/`; `POST /sync/v1/rollback/{release_id}` |
| Locality links | `locality_links` fingerprints on `/sync/v1/catalog`; link-only pushes export payload-only points (no knowledge vectors); MCP `link_locality` / `verify_link` call the same post-mutation sync hook as REST |
| Dry-run | `dry_run` on begin (body/query) or `RAG_SYNC_DRY_RUN_ONLY=1`; commit → `dry_run_ok` / `dry_run_failed` (no mutations) |

**Reader sync routes** (active only when `APP_MODE=reader` **and** `RAG_SYNC_TOKEN` set; otherwise **404**):

- `GET /sync/v1/watermark`
- `GET /sync/v1/catalog` (`doc_id→sha256`)
- `POST /sync/v1/push/begin` (manifest; `parent_release_id` must match watermark; optional `dry_run`)
- `PUT /sync/v1/push/chunk?release_id=…` (idempotent `(release_id, stage, seq)`)
- `POST /sync/v1/push/validate` (assemble + integrity; does **not** advance watermark)
- `POST /sync/v1/push/commit` / `abort`
- `GET /sync/v1/push/status`

Normal write routes (`/upload`, `/ingest-json`, document mutate, …) stay **403** on the reader. Sync is excluded from that write guard and uses `RAG_SYNC_TOKEN` only.

**Env names (values never in docs/chat):**

| Name | Where | Role |
| --- | --- | --- |
| `RAG_SYNC_TOKEN` | Reader **and** ingester | Shared Bearer for `/sync/v1/*` (unset → 404) |
| `RAG_SYNC_TOKEN_PREVIOUS` | Reader (optional) | Previous Bearer accepted during rotation |
| `RAG_SYNC_URL` | Ingester | Reader public origin (e.g. `https://reader.example.com`) |
| `RAG_SYNC_PUSH_ENABLED` / `RAG_SYNC_PUSH_ON_INGEST` | Ingester | **Default off**; set `1` to enable post-ingest auto-push |
| `RAG_SYNC_NIGHTLY_OFFLINE` | Ingester | Set `1` to suppress live push (quiet hours) |
| `RAG_SYNC_DRY_RUN_ONLY` | Reader | Force every push session into dry-run |
| `RAG_DATA_ROOT` | Both | Default `/data/rag` |
| `MCP_API_TOKEN` / `RAG_API_TOKEN` | Ingester (and reader MCP) | **Not** used for sync |
| `BGE_M3_NOVITA_API_KEY` (or fallbacks) | Ingester | Ingest embeddings while ingester runs |

Operator loop with live push:

1. **Start** ingester → ingest against the ingest URL.
2. With `RAG_SYNC_PUSH_ENABLED=1` (+ URL/token), the post-ingest hook pushes; or run `RAG_SKIP_DEFAULT_APP=1 python scripts/rag-diff-push.py --rag-root "$RAG_DATA_ROOT"` manually.
3. Confirm reader `/health` (`release_id`, `sync_enabled`, `catalog_doc_count`) and a sample search.
4. **Stop** the ingester again.

**Cron (future / safety-net):** a scheduled `rag-diff-push.py` (or equivalent) can catch missed hooks; not required for the happy path. Prefer setting `RAG_SYNC_NIGHTLY_OFFLINE=1` during quiet windows if auto-push is enabled.

#### DR escape hatch: CLI stop-apply

Keep `scripts/rag-publish.py` + `scripts/rag-apply-release.sh` for disaster recovery, first-time seed helpers, or when the sync API is unavailable. That path still needs the reader process **stopped** (embedded Qdrant single-writer lock).

**Env for CLI path:**

| Name | Role |
| --- | --- |
| `RAG_SKIP_DEFAULT_APP` | Set `1` when running publish/apply scripts so they do not boot the HTTP app |

**Qdrant sync design (verified against Qdrant 1.20 / qdrant-client 1.20 local mode):**

- Snapshots are **not** available for `QdrantClient(path=…)` (`NotImplementedError`).
- No WAL / incremental replication between two embedded stores — scroll+filter+upsert (our JSONL by `doc_id`) is the intended pattern.
- Baseline / disaster recovery: **stop both processes**, then **rsync** the data dir (`meta.json`, `.lock`, `collection/*/storage.sqlite`, …). Never copy while a client is open.
- Routine deltas: live push (above) or CLI JSONL (`--stage-qdrant`). Upserts must resend every named vector present on the point (omitted named vector ⇒ nulled).
- Lock: second opener gets `RuntimeError` … already accessed…; lockfile `{qdrant_dir}/.lock`. Live push avoids a second opener by reusing the reader's client.

**Optional Qdrant server (reader and ingester, mmap):** default remains `QDRANT_MODE=embedded` so a merge does not change behaviour. Set `QDRANT_MODE=server` to run `qdrant/qdrant:v1.20.0` on `127.0.0.1` inside the container (`deploy/qdrant-reader.yaml` or `deploy/qdrant-ingester.yaml`, `deploy/node-start.sh`). `deploy/reader-start.sh` is a thin wrapper that sets `RAG_NODE_ENTRY=reader_main.py`.

`Dockerfile.reader` and `Dockerfile.ingester` copy the binary and run `deploy/install-qdrant-runtime.sh`. That script `ldd`s `/usr/local/bin/qdrant`, installs every missing Debian runtime package (including `libunwind8`), and fails the build on any remaining `not found`. Ingester YAML additionally sets WAL 32 MB, `flush_interval_sec=5`, `service.max_request_size_mb=32`, and `snapshots_path=/data/qdrant-server/snapshots`.

Vectors, HNSW, payload, and payload indexes are mmap'd (`on_disk` / `memory=cold`).

Process keys verified against v1.20 `config.yaml`:

- `QDRANT__STORAGE__ON_DISK_PAYLOAD`
- `QDRANT__STORAGE__PAYLOAD__MEMORY`
- `QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS`
- `QDRANT__STORAGE__OPTIMIZERS__MAX_SEGMENT_SIZE_KB`
- `QDRANT__STORAGE__OPTIMIZERS__INDEXING_THRESHOLD_KB`
- `QDRANT__STORAGE__OPTIMIZERS__MAX_OPTIMIZATION_THREADS`
- `QDRANT__STORAGE__OPTIMIZERS__FLUSH_INTERVAL_SEC` (ingester)
- `QDRANT__STORAGE__WAL__WAL_CAPACITY_MB` (ingester)
- `QDRANT__STORAGE__HNSW_INDEX__ON_DISK`
- `QDRANT__STORAGE__COLLECTION__VECTORS__ON_DISK`
- `QDRANT__SERVICE__MAX_REQUEST_SIZE_MB` (ingester)

There is **no** `QDRANT__STORAGE__OPTIMIZERS__MEMMAP_THRESHOLD_KB` in 1.20; collection create sets `OptimizersConfigDiff.memmap_threshold=10000`.

| Name | Default | Role |
| --- | --- | --- |
| `QDRANT_MODE` | `embedded` | Rollback: leave unset / `embedded`. Server: `server` |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Client URL in server mode |
| `QDRANT_HNSW_EF` | `128` | Search `hnsw_ef` |
| `QDRANT_QUANTIZATION` | `none` | Optional `int8` with `always_ram=false` |
| `QDRANT_PREFER_GRPC` | `0` | Client gRPC off by default |
| `RAG_STARTUP_BACKFILL` | `0` | Payload backfill at start. Always off in server mode; use `scripts/rag-qdrant-backfill.py` (dry-run by default) |
| `RAG_QDRANT_UPSERT_BATCH` | `128` | Upsert batch size with `wait=True` on write paths |
| `RAG_INGEST_CONCURRENCY` | `1` | Global ingest slots; `/health` `ingest_busy`. `RAG_INGEST_WAIT_SEC` default 30s then HTTP 429 + `Retry-After`; `0` fails immediately |
| `RAG_INGEST_WORKER` | `inline` embedded / `subprocess` server | Per-document subprocess so PDF RAM is reclaimed. See [ingest worker](./ingest-worker.md) |
| `RAG_INGEST_WORKER_MAX_MB` | `1536` | Worker RssAnon watchdog; `0` off. Never `RLIMIT_AS` |
| `RAG_EMBED_BATCH` | `32` | Ingest embedding batch size |
| `RAG_UPLOAD_COMPLETE_ASYNC` | `0` | `1` makes chunked complete return 202 by default |
| `RAG_UPLOAD_STAGING_TTL_SEC` | `3600` | Startup sweep of leftover `{RAG_DATA_ROOT}/uploads/` sessions |
| `RAG_SCAN_BATCH` / `RAG_SCAN_MAX_POINTS` | `64` / unlimited embedded, `100000` server | Scroll batch; `0`/`off` = unlimited. Cap hits warn and `/health` `scan_capped` |
| `RAG_QDRANT_PREFETCH` / `RAG_QDRANT_PREFETCH_MAX_MB` | on in server / `512` | Page-cache prefetch cap |
| `RAG_QDRANT_WARMUP` / `RAG_QDRANT_WARMUP_N` | on in server / `30` | Stored-vector warmup; `/health` `warm` |

Migration (embedded SQLite or `points.jsonl` → server) is **dry-run by default**:

```bash
RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-migrate.py \
  --source /data/qdrant-migrate/src --target http://127.0.0.1:6333
# write only with --apply; then --verify --compare-queries --queries warmup_vectors.npy
```

Synthetic 1x / 2x / 5x RSS vs latency (K7a):

```bash
RAG_SKIP_DEFAULT_APP=1 python scripts/rag-qdrant-synth.py \
  --url http://127.0.0.1:6333 --base-count 256
```

Server mode **never** calls `delete_collection` on layout/marker mismatch (raises `QdrantSchemaMismatchError`). Rollback: set `QDRANT_MODE=embedded` (and keep `{RAG_DATA_ROOT}/qdrant`).

CLI stop-apply sequence (DR only):

1. On **ingester**, free the Qdrant lock (HTTP app must not hold `path=`). Then:  
   `RAG_SKIP_DEFAULT_APP=1 python scripts/rag-publish.py --rag-root "$RAG_DATA_ROOT" --out /tmp/release --reader-catalog /path/to/reader-fp.json --stage-blobs --stage-qdrant`  
   (`reader-fp.json` = reader `doc_id→sha256` catalog snapshot; baseline if omitted / empty.)
2. **Transport** `/tmp/release` (`manifest.json`, `blobs/`, `qdrant/points.jsonl`) to the reader volume. Prefer object store or `scp` between hosts. Auth is infrastructure (SSH keys / bucket credentials), **not** app Bearer tokens.
3. On **reader**: free Qdrant lock →  
   `scripts/rag-apply-release.sh --release-dir /path/to/release --rag-root "$RAG_DATA_ROOT"` → start reader again.
4. Optional on writer: `--mark-published` after a successful apply.

**Railway volume limits (verified 2026-11-18):**

- Hobby volume max is **5 GB** — a ~39 GB tree needs **Pro** (default 50 GB, resize up to 1 TB).
- Volume storage bills ~$0.15/GB/mo even when the service is stopped.
- One volume ↔ one service; replicas cannot use volumes.
- Does **not** work for `/data` scripts: `railway run` (local env only), pre-deploy,
  `railway ssh` / `railway volume files` against a **stopped** deployment.

**Preferred ops recipe: temporary `sleep infinity` + `railway ssh`**

1. Clear / disable the HTTP healthcheck first (`sleep` never returns 2xx; default
   healthcheck timeout is 300 s). Ensure `railway.json` does not pin
   `deploy.startCommand` / `healthcheckPath` (config-as-code overrides the UI).
2. Set Custom Start Command to `sleep infinity` (UI Settings, or
   `railway environment edit --service-config <svc> deploy.startCommand "sleep infinity"`)
   and redeploy. There is no `RAILWAY_START_COMMAND` env var.
3. `railway ssh --service <svc> -- <cmd>` with `RAG_SKIP_DEFAULT_APP=1` for
   publish/apply (Qdrant unlocked because the HTTP app is not running).
4. Restore the normal start command + healthcheck and redeploy.
5. For the cold ingester, finish with `railway down --service <ingester> --yes`
   (volume stays attached and billed).

Caveat: volume services take cutover downtime on every deploy, so the **warm reader
is down for the whole sleep window**. Keep that window short.

**Alternatives (ranked):**

| Rank | Approach | When |
| --- | --- | --- |
| 2 | One-shot start command = the script; restart policy not Always | Ingester publish when inputs already on `/data` |
| 3 | Cron service (`railway cron run`) with volume | Not on the warm reader |
| 4 | Detach/attach volume to a temporary ops service | Same region; original service loses the volume |
| 5 | Backups/restore | Recovery only; manual backup cap is 50% of volume size |

**Suggested publish/apply runbook (deltas):**

1. Put **both** services on `sleep infinity` (healthchecks cleared) so volumes mount
   and Qdrant locks are free.
2. On ingester: run `rag-publish.py --stage-blobs --stage-qdrant`.
3. Copy the release dir to the reader (`scp` via `ssh.railway.com`, or
   `railway volume files` download/upload through local disk).
4. On reader: run `rag-apply-release.sh`.
5. Restore reader start command + healthcheck → redeploy (warm again).
6. `railway down` the ingester (cold).

First-time seed (or disaster recovery): stop source → copy entire `/data/rag`
(including `qdrant/`) onto the reader volume → start reader only.
Prefer that over `--force-baseline` JSONL for ~39 GB trees.

### (c) Reader survival across restarts

| Need | Value |
| --- | --- |
| Volume mount | `/data` |
| Data path | `/data/rag` (`RAG_DATA_ROOT`) |
| Must persist | `originals/`, `processed/`, `versions/`, `index.json`, `qdrant/`, optional `qdrant-server/`, `release.json`, optional caches |
| Smallest sensible disk | **≥ used size of current RAG tree + ~20%** (today that means planning **~50–60 GB** if the seed is ~39 GB). Do not provision a volume smaller than the seed. |
| RAM | **4 GB** minimum for warm Novita reader in production |

Ephemeral container filesystem is not enough; without the volume, Qdrant and catalog are lost.

### (d) When the ingester is stopped

| Path | Behaviour |
| --- | --- |
| Reader searches / MCP read tools / `/health` | Keep working |
| HTTP writes on **reader** (`POST /upload`, `/ingest-json`, document mutate, …) | **403** JSON: `detail` like `Writes are disabled on this node (ČTENÍ).`, plus `role`, `write_nodes` from `RAG_NODES` |
| MCP write tools on **reader** | Not registered / blocked with a clear error string |
| Calls to **ingester** URL while service stopped | Fail at network / platform layer (not a RAG 403) until started |

Set `RAG_NODES` so `write_nodes` in the 403 body points at the ingest URL (even when cold), so clients know where writes belong.

### Railway env (names only)

Same tables as Coolify §4 below.
Reader must have: `APP_MODE=reader`, `RAG_DATA_ROOT`, `MCP_API_TOKEN` or `RAG_API_TOKEN`, Novita key if query is Novita, `PUBLIC_BASE_URL`, `MCP_ALLOWED_HOSTS`, `RAG_NODES`, `IMAGE_EMBEDDING_ENABLED=false`, `EMBEDDING_PROVIDER_QUERY=novita`.
The reader does not need `OPENROUTER_API_KEY` or `NVIDIA_NIM_API`.
Trails caption GETs use the public document routes on this reader.

### Railway cutover / standby notes

- Custom Hostinger DNS for `art-nouveau-rag.animarium.ai` waits until Marek moves off Railway or wants the Railway service behind that name.
- Google OAuth redirect: `{PUBLIC_BASE_URL}/auth/callback`.
- Do **not** delete volumes when stopping the ingester or the old monolith.
- CoolifyHoster: **no Railway action required** from the Coolify side unless Marek asks.

### Post-deploy validation (Railway)

1. Reader `/health` → `status=ok`, `app_mode=reader`.
2. Write to reader → **403** with writes-disabled detail.
3. MCP on reader → read tools work; no write tools (or writes error clearly).
4. Start ingester → `/health` `app_mode=ingester` → ingest one doc → live push (or CLI publish/apply) → reader search sees it → stop ingester → reader still healthy.
5. With `RAG_SYNC_TOKEN` set on reader: `GET /sync/v1/watermark` with Bearer returns JSON (401 without/wrong token; **404** when token unset).
6. `/health` includes `sync_enabled`, `sync_push_on_ingest`, `catalog_doc_count`, `qdrant_points`, `qdrant_backend`, `qdrant_ready`, `warm`.

---

## Coolify / Hetzner contract (deferred — documentation only)

**Do not** create the VPS, Coolify apps, or Hostinger DNS until Marek says the Railway split is stable and release-ready. The following is the migration contract when that happens.

### Topology then

| Service | Where | When | RAM | Disk |
| --- | --- | --- | --- | --- |
| **Reader** | Coolify on Hetzner VPS (public IPv4) | Always on (warm) | **4 GB** with Novita + CLIP off | **≥ 60 GB** for ~39 GB seed + headroom |
| **Ingester** | Prefer remain **cold on Railway** (volume only) **or** second Coolify app stopped when idle | Start only to ingest + publish | **4 GB** while running | Separate volume **≥ 60 GB** if full copy kept |

Public hostname: **`art-nouveau-rag.animarium.ai`** → Coolify reader. Ingester may keep Railway URL or get `art-nouveau-rag-ingest.animarium.ai`.

**Not recommended:** shared volume between reader and ingester; monolith 8 GB public box once the split is proven.

### Per-mode Coolify app settings

| Setting | Reader | Ingester (if on Coolify) |
| --- | --- | --- |
| Dockerfile | `Dockerfile.reader` | `Dockerfile.ingester` |
| Build context | repository root | repository root |
| Start command | image `CMD` (`/app/deploy/reader-start.sh`) | image `CMD` (`/app/deploy/node-start.sh`) |
| Port | **8080** (`PORT`) | **8080** |
| Healthcheck | `GET /health` | `GET /health` |
| Domain | `art-nouveau-rag.animarium.ai` | optional ingest hostname |
| Volume | Coolify volume → `/data` | **different** volume → `/data` |
| `RAG_DATA_ROOT` | `/data/rag` | `/data/rag` on its volume |

### Volumes and baseline seed (Coolify reader)

1. Stop Railway source process that owns the canonical `/data/rag`.
2. Stop Coolify reader.
3. `rsync -aH` entire `/data/rag/` (including `qdrant/`) onto Coolify `/data/rag/`.
4. Start Coolify reader only; check `/health`.
5. Later deltas: same publish/apply flow as Railway §(b).

### Environment variable names

**Secrets** (masked collection only; never commit values):

| Name | Required? | Secret? | Notes |
| --- | --- | --- | --- |
| `MCP_API_TOKEN` | **yes** (or `RAG_API_TOKEN`) | **yes** | Preferred Bearer for `/mcp` + embed REST |
| `MCP_READ_TOKEN` | optional | **yes** | Read-only Bearer for `/mcp` only (not HTTP writes, not sync) |
| `RAG_API_TOKEN` | **yes** if MCP unset | **yes** | `POST /ingest-json`; MCP fallback |
| `RAG_SYNC_TOKEN` | **yes** for live push | **yes** | Bearer for reader `/sync/v1/*` (not MCP); unset → 404 |
| `RAG_SYNC_TOKEN_PREVIOUS` | optional (rotation) | **yes** | Previous sync Bearer |

| `BGE_M3_NOVITA_API_KEY` | **yes** when Novita used | **yes** | Preferred Novita key |
| `NOVITA_API_KEY` | optional | **yes** | Fallback |
| `OPENAI_TOKEN` / `OPENAI_API_KEY` | optional | **yes** | Last-resort embedding fallbacks |
| `SESSION_SECRET` | recommended | **yes** | Cookie sessions |
| `GOOGLE_CLIENT_SECRET` | if Google UI | **yes** | With `GOOGLE_CLIENT_ID` |
| `TRAILS_API_TOKEN` | if Trails sync | **yes** | With `TRAILS_API_URL`. Trails caption backfill uses this on the **Trails** host, then GETs the reader with no RAG bearer |
| `TRAILS_LAYER_OBJECTS_FORWARD` | optional | no | Default off; set `1` on **ingester** only for curated `layer_objects` |
| `TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE` | optional | no | Default off; set `1` to also forward `BRNO-…` building docs with licensed Commons photos but no secese tag |
| `NVIDIA_NIM_API` | optional (dev) | **yes** | Hosted NIM. Fallback names `NVIDIA_NIM_APU`, `NVIDIA_API_KEY`. Not embeddings |
| `OPENROUTER_API_KEY` | optional | **yes** | Development chat, and figure summaries only when `FIGURE_SUMMARY_LLM=openrouter`. Not embeddings |
| `OPENROUTER_MANAGEMENT_KEY` | optional (dev) | **yes** | BYOK script only (`nvidia` and `novita` providers). Not chat and not embeddings |

**Non-secret:**

| Name | Required? | Reader default | Notes |
| --- | --- | --- | --- |
| `APP_MODE` | yes | `reader` | |
| `RAG_DATA_ROOT` | yes | `/data/rag` | |
| `ACCNT_DATA_ROOT` | optional | `/data/accnt` | |
| `PORT` | optional | `8080` | |
| `PUBLIC_BASE_URL` | **yes** on public host | `https://art-nouveau-rag.animarium.ai` | |
| `MCP_ALLOWED_HOSTS` | **yes** | hostname + localhost variants | Host allow-list (**not** CORS) |
| `RAG_NODES` | **yes** after catalog cutover | JSON write+read URLs | |
| `RAG_NODE_NAME` | recommended | stable name | |
| `RAG_NODE_ROLE` | optional | omit on reader | |
| `EMBEDDING_PROVIDER` / `_QUERY` / `_INGEST` | as needed | query `novita` | |
| `IMAGE_EMBEDDING_ENABLED` | recommended | `false` | |
| `OCR_ENABLED` / `OCR_LANGS` | ingester | `true` / `ces+eng` | |
| `GOOGLE_CLIENT_ID` / `GOOGLE_ALLOWED_*` | optional | | |
| `TRAILS_API_URL` | optional | | |
| `FASTEMBED_CACHE_PATH` / `IMAGE_EMBEDDING_CACHE_PATH` | only if local models | | |
| `MCP_DISABLE_DNS_REBINDING_PROTECTION` | avoid in prod | unset | |
| `RAG_SKIP_DEFAULT_APP` | scripts only | unset in prod | |
| `RAG_SYNC_URL` | ingester (live push) | reader origin URL | |
| `RAG_SYNC_PUSH_ENABLED` / `RAG_SYNC_PUSH_ON_INGEST` | ingester optional | default **off**; set `1` to opt in | |
| `RAG_SYNC_NIGHTLY_OFFLINE` | ingester optional | `1` suppresses push | |
| `RAG_SYNC_DRY_RUN_ONLY` | reader optional | force dry-run commits |
| `FIGURE_SUMMARY_LLM` | ingester optional | `off` | `off` (default), `novita`, or `openrouter`. Does not change BGE-M3 embeddings |
| `FIGURE_SUMMARY_LLM_PROVIDER` | when OpenRouter figure LLM | `novita` | `novita` or `nvidia` |
| `FIGURE_SUMMARY_LLM_MODEL` | optional | unset | OpenRouter default model `z-ai/glm-4.6` when unset in OpenRouter mode |
| `NVIDIA_NIM_MODEL` / `OPENROUTER_MODEL` | optional dev | unset | Catalog IDs for development calls | |

### Domain / clients (when DNS is created)

No CORS middleware. Set:

```text
PUBLIC_BASE_URL=https://art-nouveau-rag.animarium.ai
MCP_ALLOWED_HOSTS=art-nouveau-rag.animarium.ai,localhost,localhost:*,127.0.0.1,127.0.0.1:*
```

OAuth redirect: `https://art-nouveau-rag.animarium.ai/auth/callback`.

Hostinger `A` → Hetzner IPv4 only after the VPS exists. Clients (e.g. **mcp-chat-tester**)
must switch MCP base URL to the public reader; this repository does not own those clients.

### CoolifyHoster action now

**None.** No Coolify server, no apps, no DNS. Wait for Marek. Railway service changes are
owned by the repository/Railway operator (Marek / this project agent), not CoolifyHoster,
unless Marek explicitly asks.

---

## Incremental publish (summary)

**Happy path (live push):** ingest on ingester → auto/manual `diff_push` → reader `/sync/v1` commit (in-process) → `/health` shows new `release_id`.

**DR escape hatch (CLI):**

1. Stop **ingester** (Qdrant lock) → `rag-publish.py --stage-blobs --stage-qdrant`
2. Transport release dir
3. Stop **reader** → `rag-apply-release.sh` → start reader
4. Health: `app_mode`, `release_id`

Apply deletes then upserts points for touched `doc_id`s in `client_domain_knowledge` and `locality_links`. After baseline, do not rsync whole `qdrant/` for routine sync.

## Environment highlights by mode

Compact index; full sync env tables are in §(b) and Coolify §4 above.

| Variable | `reader` | `ingester` | `all` |
| --- | --- | --- | --- |
| `APP_MODE` | `reader` | `ingester` | `all` (default) |
| `EMBEDDING_PROVIDER_QUERY` | `novita` (default if unset) | often `novita` in image | set explicitly if ingest is Novita |
| `EMBEDDING_PROVIDER_INGEST` | unused (no ingest) | `novita` (image default) | optional split |
| `IMAGE_EMBEDDING_ENABLED` | `false` recommended | usually `false` on small VMs | optional |
| `RAG_SYNC_TOKEN` / `RAG_SYNC_URL` | token on reader; URL n/a | URL + token for live push | optional |
| `BGE_M3_NOVITA_API_KEY` | when query=novita | when ingest/query=novita | as configured |
| `MCP_API_TOKEN` / `RAG_API_TOKEN` | MCP + optional Google UI | ingest + MCP writes | both |
| `MCP_READ_TOKEN` | optional read-only `/mcp` | optional read-only `/mcp` | optional |
| `RAG_ENFORCE_NODE_ROLE` | implicit (always on) | optional extra guard | optional |
| `PUBLIC_BASE_URL` / `MCP_ALLOWED_HOSTS` | reader hostname | ingester hostname | service URL |
| `FIGURE_SUMMARY_LLM` | `off` (no PDF ingest) | `off` unless Marek enables `novita` or `openrouter` | `off` |
| `NVIDIA_NIM_API` / `OPENROUTER_*` | unset | optional development secrets; not embed/rerank | optional dev |

Shared: `RAG_DATA_ROOT`, volume at `/data`, `RAG_NODES` catalog (writer + reader URLs).

## Query embeddings

| `EMBEDDING_PROVIDER_QUERY` | Use when |
| --- | --- |
| `novita` | Low-RAM readers / portable deploys (default in reader mode) |
| `fastembed` | Local ONNX (~4GB+ peak); 8GB preferred |

Ingest may stay on Novita independently via `EMBEDDING_PROVIDER_INGEST`.

**Consistency:** prefer **Novita ingest + Novita query** on the warm reader. Mixing Novita ingest with local FastEmbed query is **unsafe until measured** (BGE-M3 is 1024-d, but bit-exact / cross-runtime parity is not guaranteed; FastEmbed’s built-in catalog may not list `BAAI/bge-m3`). Point sync copies existing vectors — it does not re-embed.

## Reader context search tools

On reader hosts, prefer tools that reuse disk/catalog data instead of loading more models:

| Tool | Embeddings? | Attaches |
| --- | --- | --- |
| `search_with_context` | yes (query provider only) | catalog, versions index, locality links, related docs, neighbor chunks |
| `get_document_context` | no | same context bundle for one `doc_id` |
| `search_catalog_documents` | no | filename/doc_id/sha256 substring; optional full context |

Keep `IMAGE_EMBEDDING_ENABLED=false` on ≤4GB readers. Context attachment is payload + filesystem only.
