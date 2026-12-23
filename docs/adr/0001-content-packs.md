# 0001. Topic knowledge lives in content packs

## Status

Accepted (recorded 2026-12-23 from code and history).

## Context

One engine must serve several topics without code or RAM growth per topic.

## Decision

Terms, prompts, aliases, importers and inclusion rules are data in `packs/<slug>/`, validated against `schemas/domain.schema.json` (#1).

## Consequences

A CI guard rejects new topic words in engine code; legacy hits are baselined and may only shrink.
