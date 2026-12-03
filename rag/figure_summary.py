"""Extractive and optional LLM summaries for ``pdf_figure`` records.

Default is free extractive text. Optional ``FIGURE_SUMMARY_LLM=openrouter``
(or ``novita``) is for **RAGloader / ingester** richer visitor-facing captions
grounded in on-page caption, OCR, and related spans. Summaries never write
vectors. Production search embeddings stay Novita / FastEmbed BGE-M3.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from rag.config import (
    FIGURE_INDEX_VERSION,
    resolve_figure_llm_max_calls_per_doc,
    resolve_figure_llm_max_input_tokens,
    resolve_figure_summary_llm,
    resolve_figure_summary_llm_model,
    resolve_figure_summary_llm_provider,
    resolve_figure_summary_max_chars,
    resolve_figure_summary_top_k,
    resolve_rag_data_root,
)
from rag.logging_setup import get_logger
from rag.openrouter import OPENROUTER_FIGURE_MODEL, openrouter_chat_completion

logger = get_logger("rag.figure_summary")

# Bump when OpenRouter / Novita prompt or JSON schema changes (cache bust).
FIGURE_LLM_PROMPT_VERSION = "ragloader-v1"

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_OPENROUTER_MAX_TOKENS = 400
_CAPTION_GROUNDING_MIN = 0.25
_SENTENCE_GROUNDING_MIN = 0.35


def _normalize_space(text: str) -> str:
    """Collapse whitespace for dedup and overlap checks."""
    return re.sub(r"\s+", " ", text.strip())


def _token_overlap(a: str, b: str) -> float:
    """Return Jaccard-like token overlap between two strings."""
    ta = {t.lower() for t in re.findall(r"\w+", a) if len(t) > 2}
    tb = {t.lower() for t in re.findall(r"\w+", b) if len(t) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _split_sentences(text: str) -> list[str]:
    """Split text into sentence-like spans."""
    text = text.strip()
    if not text:
        return []
    parts = _SENTENCE_SPLIT.split(text)
    return [part.strip() for part in parts if part.strip()]


def build_extractive_summary(
    *,
    caption: str | None,
    related_text_refs: Sequence[Mapping[str, Any]],
    span_texts: Sequence[str],
    ocr_text: str | None,
) -> tuple[str, list[dict[str, Any]], str]:
    """Build caption + top-K sentences with ref indices (extractive, free).

    ``span_texts`` aligns with ``related_text_refs`` by index.
    Returns ``(summary, summary_sentences, summary_method)``.
    """
    scored: list[tuple[float, str, int]] = []
    kind_weights = {
        "explicit_ref": 1.0,
        "caption": 0.95,
        "same_page": 0.6,
        "adjacent_page": 0.5,
    }
    for ref_index, text in enumerate(span_texts):
        ref = related_text_refs[ref_index] if ref_index < len(related_text_refs) else {}
        kind = str(ref.get("kind") or "same_page")
        base = kind_weights.get(kind, 0.4)
        score = base * float(ref.get("score") or 1.0)
        for sentence in _split_sentences(text):
            if caption and _normalize_space(sentence) == _normalize_space(caption):
                continue
            if ocr_text and _token_overlap(sentence, ocr_text) > 0.6:
                continue
            scored.append((score, sentence, ref_index))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_k = resolve_figure_summary_top_k()
    chosen: list[tuple[str, int]] = []
    seen: set[str] = set()
    for _score, sentence, ref_index in scored:
        norm = _normalize_space(sentence)
        if norm in seen:
            continue
        if caption and _token_overlap(sentence, caption) > 0.85:
            continue
        seen.add(norm)
        chosen.append((sentence, ref_index))
        if len(chosen) >= top_k:
            break

    parts: list[str] = []
    sentences_out: list[dict[str, Any]] = []
    if caption:
        parts.append(caption)
        cap_ref = next(
            (
                i
                for i, ref in enumerate(related_text_refs)
                if ref.get("kind") == "caption"
            ),
            None,
        )
        if cap_ref is not None:
            sentences_out.append({"text": caption, "ref": cap_ref})
    for sentence, ref_index in chosen:
        parts.append(sentence)
        sentences_out.append({"text": sentence, "ref": ref_index})

    summary = " ".join(parts).strip()
    max_chars = resolve_figure_summary_max_chars()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return summary, sentences_out, "extractive"


def _cache_path(image_sha256: str, input_hash: str) -> Path:
    """Return the on-disk LLM cache file for a figure summary."""
    root = Path(resolve_rag_data_root()) / "figure_cache"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{image_sha256}_{input_hash}.json"


def _input_hash(
    spans: Sequence[str],
    *,
    mode: str,
    model: str,
    provider: str,
    caption: str | None,
    ocr_text: str | None,
) -> str:
    """Hash summary inputs + prompt version for cache lookup."""
    payload = {
        "v": FIGURE_LLM_PROMPT_VERSION,
        "mode": mode,
        "model": model,
        "provider": provider,
        "caption": caption or "",
        "ocr": ocr_text or "",
        "spans": list(spans),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _prefer_czech(
    caption: str | None, ocr_text: str | None, spans: Sequence[str]
) -> bool:
    """Heuristic: prefer Czech captions when source text looks Czech."""
    sample = " ".join(
        part
        for part in ((caption or ""), (ocr_text or ""), " ".join(spans[:3]))
        if part
    ).lower()
    if not sample:
        return True
    czech_markers = (
        "ě",
        "š",
        "č",
        "ř",
        "ž",
        "ý",
        "á",
        "í",
        "é",
        "ú",
        "ů",
        "ď",
        "ť",
        "ň",
        "obr.",
        "obr ",
        "strana",
        "praha",
    )
    return any(marker in sample for marker in czech_markers)


def _format_source_block(
    *,
    caption: str | None,
    ocr_text: str | None,
    related_text_refs: Sequence[Mapping[str, Any]],
    span_texts: Sequence[str],
) -> str:
    """Build a labeled, budget-truncated source block for the LLM."""
    budget_chars = resolve_figure_llm_max_input_tokens() * 4
    lines: list[str] = []
    if caption:
        lines.append(f"PAGE_CAPTION: {caption.strip()}")
    if ocr_text:
        lines.append(f"OCR: {_normalize_space(ocr_text)[:800]}")
    lines.append("SOURCES:")
    for index, text in enumerate(span_texts):
        ref = related_text_refs[index] if index < len(related_text_refs) else {}
        kind = str(ref.get("kind") or "same_page")
        score = ref.get("score")
        score_bit = f" score={score}" if score is not None else ""
        snippet = _normalize_space(str(text or ""))
        if not snippet:
            continue
        lines.append(f"[{index}] (kind={kind}{score_bit}): {snippet}")
    body = "\n".join(lines)
    if len(body) > budget_chars:
        body = body[:budget_chars]
    return body


def _ragloader_system_prompt(*, prefer_czech: bool) -> str:
    """System prompt for richer, grounded RAGloader figure captions."""
    lang = (
        "Write the caption in Czech when the sources are Czech; otherwise English."
        if prefer_czech
        else "Write the caption in the same language as the sources (Czech or English)."
    )
    return (
        "You write short visitor-facing captions for figures in historical "
        "books (Art Nouveau / Czech periodicals). "
        f"{lang} "
        "Use ONLY the provided PAGE_CAPTION, OCR, and SOURCES. "
        "Do not invent place names, people, dates, or architecture not present "
        "in those sources. Paraphrase is allowed; hallucination is not. "
        "Return a single JSON object (no markdown) with keys: "
        '"caption" (string, 1–2 sentences, richer than a bare page label), '
        '"sentences" (array of {"text": string, "ref": integer} grounding '
        "claims to SOURCES indices, 0-based). "
        "If evidence is thin, keep caption short and sentences empty."
    )


def _figure_llm_messages(
    *,
    caption: str | None,
    ocr_text: str | None,
    related_text_refs: Sequence[Mapping[str, Any]],
    span_texts: Sequence[str],
) -> list[dict[str, str]]:
    """Build the RAGloader figure-summary chat payload."""
    prefer_czech = _prefer_czech(caption, ocr_text, span_texts)
    return [
        {
            "role": "system",
            "content": _ragloader_system_prompt(prefer_czech=prefer_czech),
        },
        {
            "role": "user",
            "content": _format_source_block(
                caption=caption,
                ocr_text=ocr_text,
                related_text_refs=related_text_refs,
                span_texts=span_texts,
            ),
        },
    ]


def _strip_code_fence(content: str) -> str:
    """Remove optional markdown fences around JSON."""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, count=1, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text, count=1)
    return text.strip()


def _grounded_sentences(
    items: Sequence[Mapping[str, Any]],
    spans: Sequence[str],
    *,
    related_text_refs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Keep sentence objects with valid refs and minimum source overlap."""
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        ref = item.get("ref")
        if not text or ref is None:
            continue
        try:
            ref_i = int(ref)
        except (TypeError, ValueError):
            continue
        if ref_i < 0 or ref_i >= len(related_text_refs):
            continue
        source = spans[ref_i] if ref_i < len(spans) else ""
        if _token_overlap(text, source) < _SENTENCE_GROUNDING_MIN:
            continue
        out.append({"text": text, "ref": ref_i})
    return out


def _parse_llm_payload(
    content: str,
    spans: Sequence[str],
    *,
    related_text_refs: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]] | None:
    """Parse RAGloader object schema or legacy JSON list of sentences.

    Returns ``(caption_or_none, sentences)`` or ``None`` when unusable.
    """
    try:
        parsed = json.loads(_strip_code_fence(content))
    except json.JSONDecodeError:
        return None

    corpus = " ".join(str(span) for span in spans if span)

    if isinstance(parsed, list):
        legacy = _grounded_sentences(parsed, spans, related_text_refs=related_text_refs)
        if not legacy:
            return None
        return None, legacy

    if not isinstance(parsed, dict):
        return None

    caption_raw = str(parsed.get("caption") or "").strip() or None
    raw_sentences = parsed.get("sentences")
    grounded: list[dict[str, Any]] = []
    if isinstance(raw_sentences, list):
        grounded = _grounded_sentences(
            raw_sentences, spans, related_text_refs=related_text_refs
        )

    if caption_raw:
        if corpus and _token_overlap(caption_raw, corpus) < _CAPTION_GROUNDING_MIN:
            caption_raw = None

    if not caption_raw and not grounded:
        return None
    return caption_raw, grounded


def _compose_summary(
    caption: str | None,
    sentences: Sequence[Mapping[str, Any]],
) -> str:
    """Build the stored summary string from caption + grounded sentences."""
    parts: list[str] = []
    if caption:
        parts.append(caption)
    for item in sentences:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        if caption and _token_overlap(text, caption) > 0.85:
            continue
        parts.append(text)
    summary = " ".join(parts).strip()
    max_chars = resolve_figure_summary_max_chars()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return summary


def _resolve_openrouter_figure_model() -> str:
    """Return the OpenRouter catalog ID for figure LLM summaries."""
    return (
        resolve_figure_summary_llm_model()
        or os.getenv("OPENROUTER_MODEL", "").strip()
        or OPENROUTER_FIGURE_MODEL
    )


def _llm_summary_via_backend(
    backend: str,
    *,
    caption: str | None,
    ocr_text: str | None,
    span_texts: Sequence[str],
    related_text_refs: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[dict[str, Any]], str] | None:
    """Call Novita or OpenRouter for RAGloader figure caption JSON."""
    messages = _figure_llm_messages(
        caption=caption,
        ocr_text=ocr_text,
        related_text_refs=related_text_refs,
        span_texts=span_texts,
    )
    if backend == "openrouter":
        model = _resolve_openrouter_figure_model()
        content = openrouter_chat_completion(
            messages,
            model=model,
            provider_only=resolve_figure_summary_llm_provider(),
            temperature=0.2,
            max_tokens=_OPENROUTER_MAX_TOKENS,
        )
        if not content:
            return None
        parsed = _parse_llm_payload(
            content, span_texts, related_text_refs=related_text_refs
        )
        if parsed is None:
            return None
        return parsed[0], parsed[1], model

    api_key = os.getenv("NOVITA_API_KEY", "").strip()
    if not api_key:
        return None
    model = (
        resolve_figure_summary_llm_model()
        or os.getenv("NOVITA_EMBEDDING_MODEL", "").strip()
        or "meta-llama/Meta-Llama-3-8B-Instruct"
    )
    import requests

    try:
        response = requests.post(
            "https://api.novita.ai/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": _OPENROUTER_MAX_TOKENS,
            },
            timeout=60,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        parsed = _parse_llm_payload(
            str(content or ""), span_texts, related_text_refs=related_text_refs
        )
        if parsed is None:
            return None
        return parsed[0], parsed[1], model
    except Exception as exc:  # noqa: BLE001
        logger.warning("Figure LLM summary failed: %s", exc)
        return None


class FigureLlmBudget:
    """Per-document LLM call counter for figure summaries."""

    def __init__(self) -> None:
        """Initialize with configured per-doc cap."""
        self.remaining = resolve_figure_llm_max_calls_per_doc()

    def consume(self) -> bool:
        """Return whether a call is allowed and decrement the budget."""
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        return True


def build_figure_summary(
    *,
    caption: str | None,
    related_text_refs: Sequence[Mapping[str, Any]],
    span_texts: Sequence[str],
    ocr_text: str | None,
    image_sha256: str,
    llm_budget: FigureLlmBudget | None = None,
) -> tuple[str, list[dict[str, Any]], str, str | None]:
    """Return summary text, sentences, method, and optional model id.

    OpenRouter / Novita modes produce a richer visitor caption for RAGloader
    while keeping grounded ``summary_sentences``. Failures and ``off`` fall
    back to extractive text. Cache hits do not consume the per-doc LLM budget.
    """
    extractive_summary, extractive_sentences, _ = build_extractive_summary(
        caption=caption,
        related_text_refs=related_text_refs,
        span_texts=span_texts,
        ocr_text=ocr_text,
    )
    mode = resolve_figure_summary_llm()
    if mode not in ("novita", "openrouter") or llm_budget is None:
        return extractive_summary, extractive_sentences, "extractive", None

    if mode == "openrouter":
        model_hint = _resolve_openrouter_figure_model()
        provider = resolve_figure_summary_llm_provider()
    else:
        model_hint = (
            resolve_figure_summary_llm_model() or "meta-llama/Meta-Llama-3-8B-Instruct"
        )
        provider = "novita"

    input_hash = _input_hash(
        span_texts,
        mode=mode,
        model=model_hint,
        provider=provider,
        caption=caption,
        ocr_text=ocr_text,
    )
    cache_file = _cache_path(image_sha256, input_hash)
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("prompt_version") == FIGURE_LLM_PROMPT_VERSION:
                sentences = cached.get("summary_sentences") or []
                summary = str(cached.get("summary") or extractive_summary)
                return summary, sentences, "llm", cached.get("summary_model")
        except (OSError, json.JSONDecodeError):
            pass

    if not llm_budget.consume():
        return extractive_summary, extractive_sentences, "extractive", None

    llm_result = _llm_summary_via_backend(
        mode,
        caption=caption,
        ocr_text=ocr_text,
        span_texts=span_texts,
        related_text_refs=related_text_refs,
    )
    if llm_result is None:
        return extractive_summary, extractive_sentences, "extractive", None

    llm_caption, llm_sentences, model = llm_result
    summary = _compose_summary(llm_caption, llm_sentences)
    if not summary:
        return extractive_summary, extractive_sentences, "extractive", None
    if not llm_sentences and llm_caption:
        llm_sentences = [{"text": llm_caption, "ref": 0}] if span_texts else []

    try:
        cache_file.write_text(
            json.dumps(
                {
                    "summary": summary,
                    "summary_sentences": llm_sentences,
                    "summary_model": model,
                    "summary_caption": llm_caption,
                    "figure_index_version": FIGURE_INDEX_VERSION,
                    "prompt_version": FIGURE_LLM_PROMPT_VERSION,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return summary, llm_sentences, "llm", model
