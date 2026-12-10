# RAG-geo-ingester-reader (GeoKit)

Content-agnostic geo-RAG stack: AI-assisted ingest, place linking and a public map,
driven by **content packs** (art-nouveau, baroko, literatura, ...). Adding a pack adds
data and disk, not code or RAM.

## Status

| WP | Status |
| --- | --- |
| 1. Workspace, content pack system, `geokit` CLI, demo pack, topic-leak guard | merged |
| 2a. RAG engine imported into `services/rag` with history, its tests and images in CI | merged (#2, 2026-12-04) |
| 2b. Art-nouveau constants moved into `packs/art-nouveau` | next |

## Quick start

```bash
uv sync --all-packages
uv run geokit pack validate --all
uv run pytest
```

## A content pack

```text
packs/<slug>/
  domain.yaml            # manifest, see schemas/domain.schema.json
  vocab/                 # aliases.json, gate_terms.txt, protected_entities.json
  prompts/               # Jinja system prompts (pack-level variables only)
  importers/             # SPARQL / GeoJSON / CSV source definitions
  fixtures/              # sample documents for tests
  golden_queries.yaml    # recall regression set
```

Inclusion rules decide what reaches the public map. They are data, not code:

```yaml
inclusion_rules:
  publish_to_map_when:
    all:
      - precision_in: [building, street]
      - status_in: [verified, refined]
      - min_confidence: 0.8
      - terms_match: vocab/gate_terms.txt
```

`services/rag/` is a subtree copy of [`fastmcp-rag-timer`](https://github.com/mkrejp/fastmcp-rag-timer) taken on 2026-12-04 (up to its #95). `fastmcp-rag-timer` still runs production, so later commits there (for example #97–#101: fleet pace, R2 rollback retention, Cloud agent env) are **not** in this repo until the next `git subtree pull` (command in `AGENTS.md`). Treat `services/rag/docs/` as a snapshot and prefer the docs in `fastmcp-rag-timer` for production behaviour. *Assumption:* based on the commit lists of both repos on 2026-12-10.

```mermaid
flowchart LR
  core[core/ geokit_core<br/>pack schema, loader, rules] --> cli[cli/ geokit]
  packs[packs/<slug>/<br/>data, vocab, prompts] --> core
  rag[services/rag<br/>RAG reader + ingester<br/>subtree of fastmcp-rag-timer] --> core
  leak[scripts/check_topic_leak.py<br/>CI guard] -.-> rag
```

See `AGENTS.md` for the rules agents follow in this repo.
