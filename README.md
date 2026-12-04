# RAG-geo-ingester-reader (GeoKit)

Content-agnostic geo-RAG stack: AI-assisted ingest, place linking and a public map,
driven by **content packs** (art-nouveau, baroko, literatura, ...). Adding a pack adds
data and disk, not code or RAM.

## Status

Work package 1 of 11: workspace skeleton and the content pack system.

| Done | Next |
| --- | --- |
| `geokit_core.pack`: manifest schema, loader with checksum, registry, request resolver, inclusion rules, prompt rendering | WP2: import the RAG engine, extract the art-nouveau pack |
| `geokit` CLI: `pack list / validate / show / schema` | |
| Neutral `demo` pack, topic-leak CI guard | |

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

See `AGENTS.md` for the rules agents follow in this repo.
