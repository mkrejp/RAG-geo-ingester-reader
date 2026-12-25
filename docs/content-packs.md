# Content packs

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
