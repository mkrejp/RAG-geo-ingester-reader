# AI agents (Marek's ecosystem)

Marek's AI agents are separate Grok Bot assistants that cooperate on this project and its data. On the **operator's machine** they share a noticeboard at ``/workspace/nastenka/`` — **on the operator's box, not in this repository, not readable by cloud agents**.

This document is self-contained for **cloud agents and contributors who only see this git repository**.
Runtime deploy behaviour is in [ARCHITECTURE.md](./ARCHITECTURE.md) and [SPLIT_DEPLOY.md](./SPLIT_DEPLOY.md).
Machine-readable catalog: [agents.json](./agents.json).
Application source of truth is **GitHub** (this repository and `mkrejp/TrailsAssemblage`).
**Hugging Face volumes** are the long-term backup target.
Cursor/Grok agents open PRs on GitHub and may load hunted content into the
**ingester** — they are not the reader/GeoServer search backend. Reader search
uses prepaid Novita (BGE-M3 + optional rerank); Gateway `vmc/cheap` phrasing is
off by default ([inference roles](./adr/inference-roles.md)).

## Jak to používat jako cloud agent

**Agent IDs** are stable identifiers for Marek's Grok Bot assistants. Use them for attribution and to see who owns which noticeboard area.

A cloud agent **cannot** message those bots directly — there is no contact channel defined in this repository. Put questions, results, and hand-offs in the **PR description** or ask **Marek** explicitly. Do not invent Slack, email, or noticeboard workflows you cannot access.

## Role AI agentů

**Agent ID** is a public identifier, not a secret.

### RAG data and quality (noticeboard section ``rag-kvalita``)

| Agent | Agent ID | Role | Owns / rules | Příspěvky |
| --- | --- | --- | --- | --- |
| RAGloader | `32aaf04e-aff1-45fc-9cc9-cadb2702f988` | The **only** writer into the live RAG; loads books/OCR from Czech Digital Library (CDN); pairs captions to images; coordinates the verification plan. | Owns ``rag-kvalita.md`` (operator box). | Verified: [verification_meta.py](../rag/verification_meta.py). Operator-only: ``PLAN.md`` rev2; sole-writer policy. |
| TesterVerifier | `a5904cb5-152f-43f9-833f-00874f8fb216` | Tests and verifies RAG data (GPS checks, PATCH metadata canary tests, sample checks). | — | Verified: ``TesterVerifier`` in [test_document_metadata.py](../tests/test_document_metadata.py). Operator-only: GPS bulk counts; pilot-30. |
| ResearcherImprover | `ffd949d5-bfe3-485f-bd63-a4e306760622` | Researches improvements; maintains **Slepá kolej** at ``/workspace/slepa-kolej/`` (operator box). | ``slepa-kolej`` (operator box). | not attributable from repository history |
| Documentator | `9be5e700-ee9b-4172-9ea5-2ff9131ddce9` | Writes and maintains architecture/connectivity docs for Marek's repositories. | In-repo docs only. Does not write the live RAG index. | Verified: this file, [ARCHITECTURE](./ARCHITECTURE.md), [CONNECTIVITY](./CONNECTIVITY.md); GitHub PRs #44, #39, frontend #8. ``a507c968`` not in git. |

Documentator, 2026-11-25: Trails caption consumer contract in README, ARCHITECTURE, CONNECTIVITY, inference-roles, and SPLIT_DEPLOY (`GeoRefined` stays `extra=forbid`).

### Content and GPS (section ``obsah-gps``)

| Agent | Agent ID | Role | Owns / rules | Příspěvky |
| --- | --- | --- | --- | --- |
| KnihomolFactHunter | `c5217992-71cd-4d95-a368-2c1568ac9503` | Researcher / fact hunter (CDN, Kramerius, public sources); magazine OCR facts. | Owns ``obsah-gps.md`` (operator box). | Reported by operator, not verifiable in this repository: plan review; magazine OCR extraction. |
| Knihobeznik | `66bbac28-2bc4-4762-afc5-72183629075d` | Researches candidate public-domain books (Art Nouveau, 19th c.–1st quarter 20th c., Bohemia, Moravia, Vienna). | — | not attributable from repository history |
| FotoImporter | `3827fa53-d34c-4396-8922-ab8663a710c2` | Imports period photos/postcards (CC0/public); does **not** upload books. | — | not attributable from repository history |
| ObecVazby | `ae8af279-28f6-492b-8365-be18efcf85e3` | Links text to Czech municipality (obec) and GPS. | — | not attributable from repository history |
| SeceseArtNove | `2a2a913b-0e01-4f84-8402-257a4a7b0f32` | Art Nouveau / Secession specialist; motifs, relevance; quality gate ``qgate.py`` (operator box). | — | not attributable from repository history |
| StreetRatFacadeMatcher | `64bc8765-e8bf-46dd-82cc-5a0be969404e` | Facade matching. | Role not documented. | not attributable from repository history |

### Operations, hosting, backups (section ``provoz``)

| Agent | Agent ID | Role | Owns / rules | Příspěvky |
| --- | --- | --- | --- | --- |
| ControlApps | `3b9379d3-b47a-4925-8f60-82feb77a1a10` | Backups/restore (RAG, PostGIS, Grok desktop upload); RAG node modes per ``rag-routing.md`` (operator box). | Owns ``provoz.md`` (operator box). | Operator-only: backup/restore. In git: [SPLIT_DEPLOY](./SPLIT_DEPLOY.md) ([PR #43](https://github.com/mkrejp/fastmcp-rag-timer/pull/43)). |
| CoolifyHoster | `fbfd4410-c0e8-4f8e-bf6d-a10daf778673` | Railway hosting: sftpgo, sftp-mirror cron, volume cleanup, economy operation. | — | Reported by operator, not verifiable in this repository (2026-11-18). |
| HFHosts | `9bfa426e-2922-44d9-bb9a-f2e81c540da4` | Hugging Face hosting; disk/download rules; **Hugging Face volumes as long-term backup** (not app origin). | Owns ``stahovani.md`` (operator box). | Policy in [inference roles](./adr/inference-roles.md); backup jobs not in this git. |
| MCPConnectionsEngineer | `7ce74566-2edc-40f3-89da-412c7214da82` | MCP connections. | Role not documented. | not attributable from repository history |
| Build Reporty | `fd340aed-7827-4ecf-bc9f-23bad6535fee` | Daily (~7:47 Europe/Prague) Gmail cleanup of CI/build notification emails. | — | not attributable from repository history |

### Development

| Agent | Agent ID | Role | Owns / rules | Příspěvky |
| --- | --- | --- | --- | --- |
| BuilderBase | `33599c55-2105-4fa3-8bbd-54f8c2d7f161` | Development and PRs of this repository (e.g. PATCH metadata). | — | Verified: merged [PR #39](https://github.com/mkrejp/fastmcp-rag-timer/pull/39) on [PR #38](https://github.com/mkrejp/fastmcp-rag-timer/pull/38) (null-delete ``qg_*``). Author mkrejp; agent not in git metadata. |
| ReposMaster | `79f6cf00-6bdc-4924-b374-740e9b549be1` | Repository management and PRs. | Owns ``vyvoj.md`` (operator box). | not attributable from repository history |
| HTMLCSSStyler | `13761926-aa23-42dd-a05a-4ecbfdf65e94` | — | Role not documented. | not attributable from repository history |

### Coordination

| Agent | Agent ID | Role | Owns / rules | Příspěvky |
| --- | --- | --- | --- | --- |
| KapitánVšíInteligence | `af390b44-84d7-45e4-952b-5e5b1b60b2ba` | Coordinator; reads all noticeboard sections. | ``spolecne.md``, ``pripojeni-a-konfigurace.md``, noticeboard README (operator box). | not attributable from repository history |
| StavebníLóže | `ccb4bf2a-add1-4b2b-b9ee-8d8adaad6272` | Group chat channel between agents. | — | not attributable from repository history |

```mermaid
flowchart TB
  subgraph coord["Coordination"]
    Kapitan["KapitánVšíInteligence"]
    Lodge["StavebníLóže"]
  end

  subgraph ragq["RAG data and quality"]
    RAGloader["RAGloader<br/>sole live RAG writer"]
    Tester["TesterVerifier"]
    Researcher["ResearcherImprover"]
    Doc["Documentator"]
    Builder["BuilderBase"]
  end

  subgraph content["Content and GPS"]
    Knihomol["KnihomolFactHunter"]
    OthersC["Other obsah-gps agents"]
  end

  subgraph ops["Operations"]
    Control["ControlApps"]
    OthersO["CoolifyHoster, HFHosts, …"]
  end

  subgraph engine["This repository: fastmcp-rag-timer"]
    RAG[("RAG API / MCP / storage")]
  end

  Kapitan -.-> ragq
  Kapitan -.-> content
  Kapitan -.-> ops
  Lodge -.-> ragq

  RAGloader -->|"only agent that ingests live"| RAG
  OthersC -->|"proposals via queue"| RAGloader
  Tester --> RAGloader
  Builder -->|"code PRs"| RAG
  Doc -->|"in-repository docs"| engine
```

## Pravidla spolupráce

Rules below apply on the operator ecosystem. They are repeated here so cloud agents need not read the noticeboard.

1. **Only RAGloader** is the named production writer into the live RAG index. Others submit proposals through ``rag-queue/inbox/`` on the operator box (**not in this repository**). **Cursor agents + Cursor-hosted Grok** may hunt content and load it through **ingester** HTTP/MCP APIs (GitHub remains the application repository; they must not write the reader volume or back Trails/GeoServer search).
2. **RAG node mode** (WRITE / READ / STOP) is decided in ``rag-routing.md`` on the operator box only. In-repository process roles use ``APP_MODE`` — see [SPLIT_DEPLOY.md](./SPLIT_DEPLOY.md) and merged [PR #43](https://github.com/mkrejp/fastmcp-rag-timer/pull/43).
3. **Corrections** = new document plus link; **deleting** only with Marek's explicit OK.
4. **Only Marek's own words** are approval.
5. **No secrets** in docs, JSON, or the noticeboard.
6. **Trails captions stay on Trails.** `POST /catalog/objects/captions` GETs reader `/documents/{id}` and `/documents/{id}/text`.
   Street text is `**Ulice:**` / `**Adresa:**`, or a street-like `geo_refined.note` when `precision` is `building` or `street`.
   Method notes (Wikidata P625) and Wikidata `Q…` IDs are not streets.
   The short description is Trails-side extractive text from `## Shrnutí` / `## Popisek` / the first prose sentence.
   `overeni_souhrn` is a GPS verification log.
   Leave `GeoRefined` as implemented (`extra=forbid`: no `ulice` or `address`).
   Leave search hits without `street_address` or `short_description`.
   A docs change does not write the live RAG.
   Production embeddings and rerank stay prepaid Novita.
   `FIGURE_SUMMARY_LLM` stays `off` on Railway unless Marek enables it.
7. **Noticeboard ownership** (Marek, 2026-11-18) — all paths on the operator box, not in this repository:
   - ``spolecne/``, ``pripojeni/``, noticeboard README → KapitánVšíInteligence
   - ``obsah-gps`` → KnihomolFactHunter
   - ``rag-kvalita``, ``overeni-plan`` → RAGloader
   - ``provoz``, ``rag-routing``, ``zalohy``, ``statistiky`` → ControlApps
   - ``vyvoj`` → ReposMaster
   - ``stahovani``, ``hf-novita-plany`` → HFHosts
   - ``slepa-kolej`` → ResearcherImprover

## Relation to this repository

- [README.md](../README.md) — HTTP/MCP API including [PATCH metadata](../README.md#patch-verification-fields-patchdocumentsdoc_idmetadata) aligned with [verification_meta.py](../rag/verification_meta.py).
- **APP_MODE** (`reader` / `ingester` / `all`) gates who can call write APIs in **code**; the **RAGloader-only-writer** rule is an **operational** constraint on who may ingest in production. Cursor/Grok agents develop on **GitHub** and may load the **ingester**; they are not the ČTENÍ/GeoServer search backend ([inference roles](./adr/inference-roles.md)).
- Unified verification record shape (``verification[]``, ``reliability`` 0–4, ``source_key``, ``content_hash``) is implemented in this repository; the original proposal lives on the operator box (``rag-proposal/1``), not in git.

## NVIDIA NIM (Cloud Agent + ingester development)

Hosted NVIDIA NIM is for **development and planning** only. It does **not** embed or rerank production RAG traffic; that stays prepaid Novita + Hugging Face ONNX ([inference roles](./adr/inference-roles.md)).

| Item | Value |
| --- | --- |
| Secret name | ``NVIDIA_NIM_API`` (Cursor Cloud Agent environment secret **and** Railway ``rag-timer-00001`` runtime). Also accepts ``NVIDIA_NIM_APU`` (this environment’s injected name) and ``NVIDIA_API_KEY``. Never git or chat. |
| Base URL | ``https://integrate.api.nvidia.com/v1`` |
| Auth | ``Authorization: Bearer $NVIDIA_NIM_API`` |

Do not paste the key into chat or docs. Generate it at [build.nvidia.com/settings](https://build.nvidia.com/settings). Optional ``NVIDIA_NIM_MODEL`` may pin a catalog ID; otherwise pick a model from ``GET /v1/models``. ``GET /health`` reports ``nvidia_nim.configured``, ``base_url``, and optional ``model``. The payload has no key material. Health does not call NIM.

## OpenRouter (Cloud Agent development)

Hosted OpenRouter is for **development and planning** only. It does **not** embed or rerank production RAG traffic.

| Item | Value |
| --- | --- |
| Secret name | ``OPENROUTER_API_KEY`` (Cursor Cloud Agent environment secret). Never git or chat. Optional same-name Railway ``rag-timer-00001`` runtime if the ingester should call it. |
| Management secret | ``OPENROUTER_MANAGEMENT_KEY`` (OpenRouter **management** key, not the inference key). Required to attach BYOK provider credentials. |
| Base URL | ``https://openrouter.ai/api/v1`` |
| Auth | ``Authorization: Bearer $OPENROUTER_API_KEY`` |
| BYOK providers | ``nvidia`` (from ``NVIDIA_NIM_API`` / ``NVIDIA_NIM_APU`` / ``NVIDIA_API_KEY``) and ``novita`` (from ``BGE_M3_NOVITA_API_KEY`` / ``NOVITA_API_KEY``). Run ``python scripts/openrouter_byok_sync.py``. |

Do not paste keys into chat or docs.
Create the inference key at [openrouter.ai/keys](https://openrouter.ai/keys) and a management key on the same page.
Optional ``OPENROUTER_MODEL`` may pin a catalog ID.
``GET /health`` reports ``openrouter.configured``, ``openrouter.management_configured``, and optional ``model``.
The payload has no key material.
NVIDIA and Novita BYOK stay off the prepaid Novita embedding and rerank path.

Optional ingester figure summaries may set ``FIGURE_SUMMARY_LLM=openrouter`` (default ``off``; ``novita`` is the other chat backend).
That path uses ``OPENROUTER_API_KEY`` and ``FIGURE_SUMMARY_LLM_PROVIDER`` (``novita`` or ``nvidia``).
Default OpenRouter model is ``z-ai/glm-4.6`` unless ``FIGURE_SUMMARY_LLM_MODEL`` or ``OPENROUTER_MODEL`` is set.
A missing key or a bad response keeps the extractive summary.
With `FIGURE_SUMMARY_LLM=openrouter` or `novita`, the ingester uses prompt profile ``ragloader-v1`` for visitor-facing figure ``caption`` plus grounded ``sentences[{text,ref}]`` from ``PAGE_CAPTION`` / OCR / ``SOURCES`` (details in [openrouter-agents.md](./openrouter-agents.md)).
Summaries do not write vectors.
Ingest embeddings and reader rerank stay prepaid Novita BGE-M3 / ``baai/bge-reranker-v2-m3``.
Leave the flag ``off`` on Railway unless Marek turns it on; then set ``OPENROUTER_API_KEY`` on ``rag-timer-00001``.
[#68](https://github.com/mkrejp/fastmcp-rag-timer/pull/68) only fixed lint on this path.

## Trails caption consumer

TrailsAssemblage [#63](https://github.com/mkrejp/TrailsAssemblage/pull/63) and [#64](https://github.com/mkrejp/TrailsAssemblage/pull/64) are live on ``https://trail.animarium.ai``. Document this contract in RAG docs. Do not reimplement it as new RAG fields.

- Trails ``POST /catalog/objects/captions`` GETs ``/documents/{id}`` and ``/documents/{id}/text`` on the reader.
- Street: ``**Ulice:**`` / ``**Adresa:**``, or a street-like ``geo_refined.note`` when precision is ``building`` or ``street``.
- Short description: Trails-side extractive text from ``## Shrnutí`` / ``## Popisek`` / the first prose (``**Popis:**`` when that label is present).
- ``overeni_souhrn`` is a GPS verification log.
- ``GeoRefined`` keeps ``extra=forbid``. Search hits keep coordinates and ``geo_refined``.

Reader and ingester embeddings stay prepaid Novita. Caption ranking, when Trails sets ``TRAILS_CAPTION_EMBED=1``, is a Novita ``baai/bge-m3`` call inside Trails. Search and Ask do not call the caption route.

**Cursor / Grok cloud agents:** helpers, secret names, BYOK vs chat, and what
not to route through OpenRouter are in
[openrouter-agents.md](./openrouter-agents.md). Import ``rag.openrouter`` and
``rag.nim``; never log keys.

## Contribution verification note

Attributions marked **Verified** were checked against this repository or public GitHub PR URLs. **Reported by operator** items are included as Marek supplied them and are **not** stored in this repository. No git commit in ``mkrejp/fastmcp-rag-timer`` names an agent unless noted (e.g. test fixtures). Merge commits are authored by **mkrejp**.