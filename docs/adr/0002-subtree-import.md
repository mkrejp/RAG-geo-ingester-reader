# 0002. Import the RAG engine as a git subtree

## Status

Accepted (recorded 2026-12-23 from code and history).

## Context

`fastmcp-rag-timer` runs production and keeps changing until cutover.

## Decision

`services/rag` is a subtree copy with history (#2); updates arrive by `git subtree pull`.

## Consequences

Local edits to `services/rag` cause merge conflicts, so keep them minimal until cutover.
