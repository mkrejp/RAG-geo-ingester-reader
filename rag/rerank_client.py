"""Reranker client for the reader chat helper.

Default backend is the private ``bge-reranker`` service reached over the
Railway private network (``RERANK_BASE_URL``, e.g.
``http://bge-reranker.railway.internal:8080``)::

    POST {base}/rerank
    {"query": str, "documents": [str, ...], "top_n": int | null}
    -> {"results": [{"index": int, "relevance_score": float}, ...]}

No API key is required. ``Authorization: Bearer {RERANK_API_KEY}`` is sent
only when ``RERANK_API_KEY`` is explicitly set. ``BGE_M3_NOVITA_API_KEY``
is never used on this path.

The service sleeps when idle (``sleepApplication=true``), so the first call
after a quiet period can hit a cold start. The client therefore uses short
per-attempt timeouts, a few quick retries on 502/503/504/connect/timeout,
a hard total budget per Ask, and a short circuit breaker (seconds, not
minutes). Every failure falls back to the caller's vector order; nothing
here raises to the request handler.

Legacy Novita ``/v1/rerank`` is available only as an explicit opt-in
(``RERANK_PROVIDER=novita``); it is never the default.

Logs carry only coarse codes (HTTP status class, ``timeout``,
``connect``). Query text, document text, response bodies and keys are
never logged.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import requests

from rag.accounting import get_global_store
from rag.logging_setup import get_logger

PRIVATE_RERANK_MODEL = "bge-reranker-v2-m3-int8"
PROVIDER_PRIVATE = "private"
PROVIDER_NOVITA = "novita"

MIN_RERANK_DOCUMENTS = 1
MAX_RERANK_DOCUMENTS = 40
RERANK_DOC_CHARS = 512
RERANK_QUERY_CHARS = 512

DEFAULT_ATTEMPT_TIMEOUT_SECONDS = 4.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_TOTAL_BUDGET_SECONDS = 10.0
DEFAULT_BREAKER_SECONDS = 25.0
RETRY_BACKOFF_SECONDS = 0.5
MIN_ATTEMPT_SECONDS = 0.5
RETRYABLE_STATUS = frozenset({502, 503, 504})

STATUS_APPLIED = "applied"
STATUS_DISABLED = "disabled"
STATUS_NO_BACKEND = "skipped_no_key"
STATUS_EMPTY = "skipped_empty"
STATUS_NO_BUDGET = "skipped_deadline"
STATUS_COLD_START = "cold_start_fallback"
STATUS_CIRCUIT_OPEN = "circuit_open"
STATUS_HTTP_4XX = "http_4xx"
STATUS_HTTP_5XX = "http_5xx"
STATUS_BAD_JSON = "bad_json"
STATUS_EMPTY_RESPONSE = "empty_response"

logger = get_logger("rag.rerank_client")

# Indirection so tests can drive time without sleeping.
_monotonic = time.monotonic
_sleep = time.sleep


def _env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    """Read a bounded float from the environment."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    """Read a bounded int from the environment."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def resolve_rerank_base_url() -> str | None:
    """Return ``RERANK_BASE_URL`` without a trailing slash, or ``None``."""
    value = (os.getenv("RERANK_BASE_URL") or "").strip().rstrip("/")
    return value or None


def resolve_rerank_api_key() -> str | None:
    """Return ``RERANK_API_KEY`` only when explicitly set (optional)."""
    value = (os.getenv("RERANK_API_KEY") or "").strip()
    return value or None


def resolve_provider() -> str | None:
    """Return the active backend: private, explicit novita opt-in, or None."""
    explicit = (os.getenv("RERANK_PROVIDER") or "").strip().lower()
    if explicit == PROVIDER_NOVITA:
        from rag.novita_rerank import rerank_configured as novita_configured

        return PROVIDER_NOVITA if novita_configured() else None
    if resolve_rerank_base_url():
        return PROVIDER_PRIVATE
    return None


def resolve_rerank_model() -> str:
    """Return the model id for the active backend."""
    if resolve_provider() == PROVIDER_NOVITA:
        from rag.novita_rerank import NOVITA_RERANK_MODEL

        return NOVITA_RERANK_MODEL
    return PRIVATE_RERANK_MODEL


def rerank_enabled() -> bool:
    """Return whether ``CHAT_HELPER_RERANK`` allows reranking."""
    value = os.getenv("CHAT_HELPER_RERANK", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def rerank_configured() -> bool:
    """Return whether a rerank backend is configured."""
    return resolve_provider() is not None


def attempt_timeout_seconds() -> float:
    """Per-attempt HTTP timeout (warm path), default 4 s."""
    return _env_float(
        "RERANK_ATTEMPT_TIMEOUT_SECONDS",
        DEFAULT_ATTEMPT_TIMEOUT_SECONDS,
        minimum=1.0,
        maximum=5.0,
    )


def max_attempts() -> int:
    """Total attempts including the first (1 + retries), default 3."""
    return _env_int("RERANK_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS, minimum=1, maximum=4)


def total_budget_seconds() -> float:
    """Hard cap on rerank wall time per Ask, default 10 s (max 12 s)."""
    return _env_float(
        "RERANK_TOTAL_BUDGET_SECONDS",
        DEFAULT_TOTAL_BUDGET_SECONDS,
        minimum=1.0,
        maximum=12.0,
    )


def breaker_seconds() -> float:
    """How long the breaker stays open after a cold-start failure (20–30 s)."""
    return _env_float(
        "RERANK_BREAKER_SECONDS",
        DEFAULT_BREAKER_SECONDS,
        minimum=20.0,
        maximum=30.0,
    )


@dataclass
class _Breaker:
    """Process-local circuit breaker; opens for a few seconds only."""

    open_until: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def is_open(self) -> bool:
        """Return whether calls should be skipped right now."""
        with self.lock:
            return _monotonic() < self.open_until

    def trip(self) -> None:
        """Open the breaker for ``breaker_seconds()``."""
        with self.lock:
            self.open_until = _monotonic() + breaker_seconds()

    def reset(self) -> None:
        """Close the breaker after a success."""
        with self.lock:
            self.open_until = 0.0


_BREAKER = _Breaker()


def reset_breaker() -> None:
    """Close the circuit breaker (tests / admin)."""
    _BREAKER.reset()


def rerank_status() -> dict[str, Any]:
    """Public health flags (no URLs, no secrets)."""
    provider = resolve_provider()
    return {
        "provider": provider or PROVIDER_PRIVATE,
        "model": resolve_rerank_model(),
        "configured": provider is not None,
        "enabled": rerank_enabled(),
        "auth_header": resolve_rerank_api_key() is not None,
        "circuit_open": _BREAKER.is_open(),
    }


@dataclass
class RerankOutcome:
    """Result of one rerank call: ordered results plus a public status."""

    status: str
    results: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0


def _record_outbound(*, ok: bool, latency_ms: int, error: str | None = None) -> None:
    """Record one private rerank call when accounting is configured."""
    store = get_global_store()
    if store is None:
        return
    store.record_outbound(
        target="bge_rerank",
        ok=ok,
        latency_ms=latency_ms,
        error=error,
    )


def _parse_results(payload: Mapping[str, Any], *, count: int) -> list[dict[str, Any]]:
    """Normalize ``{"results": [{"index", "relevance_score"}]}``."""
    raw = payload.get("results")
    if not isinstance(raw, list):
        return []
    parsed: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if index < 0 or index >= count:
            continue
        score_raw = item.get("relevance_score", item.get("score"))
        try:
            score = float(score_raw) if score_raw is not None else None
        except (TypeError, ValueError):
            score = None
        parsed.append({"index": index, "score": score})
    return parsed


def _prepare_documents(documents: Sequence[str]) -> list[str]:
    """Cap document count and truncate each text to fit ``MAX_LENGTH=512``."""
    return [str(item)[:RERANK_DOC_CHARS] for item in documents[:MAX_RERANK_DOCUMENTS]]


def _rerank_private(
    query: str,
    texts: list[str],
    *,
    budget_seconds: float,
) -> RerankOutcome:
    """Call the private service with retries inside ``budget_seconds``."""
    base = resolve_rerank_base_url()
    if not base:
        return RerankOutcome(STATUS_NO_BACKEND)
    if _BREAKER.is_open():
        return RerankOutcome(STATUS_CIRCUIT_OPEN)
    url = f"{base}/rerank"
    headers = {"Content-Type": "application/json"}
    key = resolve_rerank_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "query": query.strip()[:RERANK_QUERY_CHARS],
        "documents": texts,
        "top_n": len(texts),
    }
    started = _monotonic()
    deadline = started + budget_seconds
    per_attempt = attempt_timeout_seconds()
    attempts_allowed = max_attempts()
    attempts = 0
    last_code = "timeout"
    while attempts < attempts_allowed:
        remaining = deadline - _monotonic()
        if remaining < MIN_ATTEMPT_SECONDS:
            break
        attempts += 1
        attempt_started = _monotonic()
        try:
            response = requests.post(
                url,
                json=body,
                headers=headers,
                timeout=min(per_attempt, remaining),
            )
        except requests.Timeout:
            last_code = "timeout"
        except requests.ConnectionError:
            last_code = "connect"
        except requests.RequestException:
            last_code = "request_error"
        else:
            status = int(getattr(response, "status_code", 0) or 0)
            latency_ms = int((_monotonic() - attempt_started) * 1000)
            if status in RETRYABLE_STATUS:
                last_code = f"http_{status}"
            elif 400 <= status < 500:
                _record_outbound(ok=False, latency_ms=latency_ms, error="http_4xx")
                logger.warning("rerank failed: http_%s", status)
                return RerankOutcome(STATUS_HTTP_4XX, attempts=attempts)
            elif status >= 500 or status < 200 or status >= 300:
                _record_outbound(ok=False, latency_ms=latency_ms, error="http_5xx")
                logger.warning("rerank failed: http_%s", status)
                return RerankOutcome(STATUS_HTTP_5XX, attempts=attempts)
            else:
                try:
                    payload = response.json()
                except ValueError:
                    payload = None
                if not isinstance(payload, dict):
                    _record_outbound(ok=False, latency_ms=latency_ms, error="bad_json")
                    logger.warning("rerank failed: bad_json")
                    return RerankOutcome(STATUS_BAD_JSON, attempts=attempts)
                results = _parse_results(payload, count=len(texts))
                _record_outbound(ok=True, latency_ms=latency_ms)
                _BREAKER.reset()
                if not results:
                    return RerankOutcome(STATUS_EMPTY_RESPONSE, attempts=attempts)
                return RerankOutcome(STATUS_APPLIED, results, attempts=attempts)
        latency_ms = int((_monotonic() - attempt_started) * 1000)
        _record_outbound(ok=False, latency_ms=latency_ms, error=last_code)
        logger.info("rerank attempt %s/%s: %s", attempts, attempts_allowed, last_code)
        if attempts < attempts_allowed:
            pause = min(RETRY_BACKOFF_SECONDS, deadline - _monotonic())
            if pause > 0:
                _sleep(pause)
    _BREAKER.trip()
    logger.warning(
        "rerank cold_start_fallback after %s attempts: %s", attempts, last_code
    )
    return RerankOutcome(STATUS_COLD_START, attempts=attempts)


def _rerank_novita(query: str, texts: list[str]) -> RerankOutcome:
    """Explicit legacy opt-in: prepaid Novita rerank."""
    from rag.novita_rerank import rerank_texts as novita_rerank_texts

    try:
        results = novita_rerank_texts(query, texts, top_n=len(texts))
    except RuntimeError as exc:
        return RerankOutcome(str(exc), attempts=1)
    except Exception:  # noqa: BLE001 - keep vector order
        return RerankOutcome("upstream_error", attempts=1)
    if not results:
        return RerankOutcome(STATUS_EMPTY_RESPONSE, attempts=1)
    return RerankOutcome(STATUS_APPLIED, results, attempts=1)


def rerank(
    query: str,
    documents: Sequence[str],
    *,
    budget_seconds: float | None = None,
) -> RerankOutcome:
    """Rerank ``documents`` for ``query``; never raises.

    ``budget_seconds`` is the caller's remaining time for rerank (e.g.
    Ask deadline minus the time reserved for chat). The effective budget
    is ``min(budget_seconds, RERANK_TOTAL_BUDGET_SECONDS)``.
    """
    texts = _prepare_documents(documents)
    if not query.strip() or len(texts) < MIN_RERANK_DOCUMENTS:
        return RerankOutcome(STATUS_EMPTY)
    if not rerank_enabled():
        return RerankOutcome(STATUS_DISABLED)
    provider = resolve_provider()
    if provider is None:
        return RerankOutcome(STATUS_NO_BACKEND)
    if provider == PROVIDER_NOVITA:
        return _rerank_novita(query, texts)
    budget = total_budget_seconds()
    if budget_seconds is not None:
        budget = min(budget, budget_seconds)
    if budget < MIN_ATTEMPT_SECONDS:
        return RerankOutcome(STATUS_NO_BUDGET)
    try:
        return _rerank_private(query, texts, budget_seconds=budget)
    except Exception:  # noqa: BLE001 - never surface a 5xx from rerank
        logger.warning("rerank failed: unexpected_error")
        return RerankOutcome(STATUS_COLD_START)
