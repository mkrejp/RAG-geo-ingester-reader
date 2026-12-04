# Agent guide

Fresh-agent entrypoint for this repository. Keep context small: read this, then only the
doc or package your task touches.

## What this repo is

GeoKit: one content-agnostic geo-RAG engine plus **content packs**. Engine code knows no
topic; everything topic-specific (terms, prompts, aliases, importers, inclusion rules) is
data in `packs/<slug>/`, validated against `schemas/domain.schema.json`.

## Layout

| Path | What |
| --- | --- |
| `core/` | `geokit_core`: pack schema, loader, registry, resolver, rules, prompts |
| `cli/` | `geokit` CLI |
| `packs/demo/` | Neutral test pack; keep it topic-free |
| `schemas/` | Generated JSON Schema for `domain.yaml` (`geokit pack schema`) |
| `scripts/check_topic_leak.py` | CI guard: no topic words in engine code |
| `services/rag/` | RAG reader + ingester, imported from `fastmcp-rag-timer` with history (WP2a); own tests in CI |
| `scripts/topic_leak_baseline.json` | Known topic words in legacy code per file; may only shrink |

## Legacy import (until cutover)

`fastmcp-rag-timer` still runs production. Until Marek freezes it, bring its new commits in with:

```bash
git fetch https://github.com/mkrejp/fastmcp-rag-timer main
git subtree pull --prefix=services/rag https://github.com/mkrejp/fastmcp-rag-timer main
```

`services/rag` is excluded from root ruff until it is refactored; do not reformat it wholesale.

## Commands

```bash
uv sync --all-packages
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run geokit pack validate --all
uv run geokit pack schema --check
uv run python scripts/check_topic_leak.py
```

## Rules

- Gates: Plan → Lock → Scaffold → Build → Ship. One work package per PR.
- Merges, deploys and secrets need Marek's approval in his own words.
- Never commit or paste secrets; config files carry secret *names* only.
- Engine code must pass the topic-leak check. Need a topic word? It belongs in a pack.
- Only the loader role writes the live RAG; others propose through the job queue.
- Corrections are new documents with supersede links; deletes need Marek's OK.
