# RAG-geo-ingester-reader (GeoKit)

Content-agnostic geo-RAG stack: AI-assisted ingest, place linking and a public map, driven by **content packs**. Adding a pack adds data and disk, not code or RAM.

## Status

| WP | Status |
| --- | --- |
| 1. Workspace, content pack system, `geokit` CLI, demo pack, topic-leak guard | merged |
| 2a. RAG engine imported into `services/rag` with history, its tests and images in CI | merged (#2, 2026-12-04) |
| 2b. Art-nouveau constants moved into `packs/art-nouveau` | next |

## Where it fits

```mermaid
flowchart LR
  core[core/ geokit_core<br/>pack schema, loader, rules] --> cli[cli/ geokit]
  packs[packs/<slug>/<br/>data, vocab, prompts] --> core
  rag[services/rag<br/>RAG reader + ingester<br/>subtree of fastmcp-rag-timer] --> core
  leak[scripts/check_topic_leak.py<br/>CI guard] -.-> rag
```

The CLI and packs are used by operators and CI. `services/rag` serves search clients (reader) and loader agents (ingester); see [its README](services/rag/README.md).

## Run locally

```bash
uv sync --all-packages
uv run geokit pack validate --all
uv run pytest
```

## Configuration

`core`, `cli` and `scripts` read no environment variables; packs are configured by `domain.yaml` ([content packs](docs/content-packs.md)). Variables of the RAG reader and ingester: [`services/rag/README.md`](services/rag/README.md#configuration).

## Deploy

Nothing is deployed from this repository yet: [`fastmcp-rag-timer`](https://github.com/mkrejp/fastmcp-rag-timer) still runs production. CI (`.github/workflows/ci.yml`) runs lint, tests, pack checks and image builds.

## Operations

No service of this repository is in production, so there is no health check, log or backup duty here. Common CI failures: stale schema (`geokit pack schema`), topic words in engine code (`scripts/check_topic_leak.py`).

## Security

Config files carry secret names only. Merges, deploys and secrets need Marek's approval. Only the loader role writes the live RAG.

## Related repos and ADRs

`services/rag/` is a subtree copy of [`fastmcp-rag-timer`](https://github.com/mkrejp/fastmcp-rag-timer) taken on 2026-12-04 (up to its #95). `fastmcp-rag-timer` still runs production, so later commits there (for example #97–#101: fleet pace, R2 rollback retention, Cloud agent env) are **not** in this repo until the next `git subtree pull` (command in `AGENTS.md`). Treat `services/rag/docs/` as a snapshot and prefer the docs in `fastmcp-rag-timer` for production behaviour. *Assumption:* based on the commit lists of both repos on 2026-12-10.

- ADRs: [`docs/adr/`](docs/adr/), [`services/rag/docs/adr/`](services/rag/docs/adr/).
- Agent rules: [`AGENTS.md`](AGENTS.md).
