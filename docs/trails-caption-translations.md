# Trails Variant A caption translations (Novita)

Trails Assemblage owns translated visitor text on `layer_objects`. This RAG service
does **not** machine-translate Qdrant chunks, re-embed the ~41k-chunk index, or call
paid Novita from this repository for captions.

## Storage contract (Trails)

- Field: `layer_objects.translations[locale]` (Variant A at ingest).
- Provider: Novita **Llama 3.1 8B Instruct** (Trails-side).
- Hard cap: **$5 USD total** spend on caption translation (enforced in Trails).
- Translated keys: `short_description`, `snippet` only.
- **Not translated:** place names, work titles, personal names (stay Czech).

RAG continues to store and search Czech source text; English UI reads Trails
`translations`, not translated vectors.

## Backfill and production runs (Trails repository)

After the Trails i18n and Variant A PRs merge, the **RAG writer agent** runs the
Trails backfill from **TrailsAssemblage** (not from fastmcp-rag-timer):

```bash
# Dry-run first (no writes / no paid calls)
uv run python -m importers.translate_captions --dry-run

# Apply when dry-run looks good
uv run python -m importers.translate_captions --apply --allow-production
```

Requirements:

- Run from the Trails repository checkout.
- `DATABASE_URL` and `NOVITA_API_KEY` must already be in the environment.
- Never print or log API keys.

### Optional HTTP trigger (Trails API)

`POST {TRAILS_API_URL}/catalog/objects/translations` with `Authorization: Bearer`
`TRAILS_API_TOKEN` (Trails service token, not Novita):

```json
{ "dry_run": true }
```

Then, when ready and under the $5 cap:

```json
{ "dry_run": false, "allow_production": true }
```

## RAG ingest hook (this repository, default off)

After a successful `POST /catalog/objects` forward, this service may call the same
Trails translations endpoint **only** when explicitly enabled:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TRAILS_TRANSLATE_AFTER_INGEST` | off (`0`) | Opt in to POST `/catalog/objects/translations` after ingest |
| `TRAILS_TRANSLATE_ALLOW_PRODUCTION` | off (`0`) | When set, body includes `allow_production: true` and `dry_run: false` |

With only `TRAILS_TRANSLATE_AFTER_INGEST=1`, the hook sends `{"dry_run": true}` so
operators can validate Trails behavior without production spend. Requires
`TRAILS_API_URL` and `TRAILS_API_TOKEN` (same as layer_objects forward).

Implementation: `rag/trails_caption_translations.py` (invoked from
`maybe_forward_layer_objects` after at least one object was acked).

**Do not** enable production translation on every ingest unless Trails cap and ops
runbooks allow it; prefer Trails CLI backfill for bulk work.

## Ask / chat helper (English answers)

Short **ask essays** are generated at query time, not precomputed at ingest. Stored
RAG chunks must not be machine-translated for search.

`chat_helper` already instructs the model to answer in the query language. A dedicated
`locale` parameter (`cs` \| `en`) on HTTP and MCP surfaces is a **follow-up** (UI,
routes, MCP schema, and prompt wiring)—not part of the caption translation hook.

## Merge order (operator)

1. Trails i18n PR [#75](https://github.com/mkrejp/TrailsAssemblage/pull/75)
2. Trails Variant A caption translation PR
3. This fastmcp-rag-timer hook + docs PR (draft until Trails endpoints are live)

After merge: RAG writer runs Trails `translate_captions` dry-run, then `--apply
--allow-production`, from merged Trails code.