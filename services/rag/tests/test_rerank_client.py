"""Private BGE rerank client: auth, retries, budget, breaker, fallback."""

from __future__ import annotations

import logging
from typing import Any, Iterator
from unittest.mock import Mock, patch

import pytest
import requests
from _pytest.monkeypatch import MonkeyPatch

from rag import rerank_client
from rag.rerank_client import (
    MAX_RERANK_DOCUMENTS,
    PRIVATE_RERANK_MODEL,
    RERANK_DOC_CHARS,
    rerank,
    rerank_status,
    reset_breaker,
)

BASE = "http://bge-reranker.railway.internal:8080"
QUERY = "secret-ish user query about Prague"


class FakeClock:
    """Deterministic monotonic clock; ``sleep`` and timeouts advance it."""

    def __init__(self) -> None:
        """Start at an arbitrary non-zero time."""
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        """Return the current fake time."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Advance time instead of blocking."""
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _env(monkeypatch: MonkeyPatch) -> Iterator[FakeClock]:
    """Clean env, private base URL, fake clock, closed breaker."""
    for name in (
        "RERANK_BASE_URL",
        "RERANK_API_KEY",
        "RERANK_PROVIDER",
        "RERANK_ATTEMPT_TIMEOUT_SECONDS",
        "RERANK_MAX_ATTEMPTS",
        "RERANK_TOTAL_BUDGET_SECONDS",
        "RERANK_BREAKER_SECONDS",
        "CHAT_HELPER_RERANK",
        "BGE_M3_NOVITA_API_KEY",
        "NOVITA_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RERANK_BASE_URL", BASE + "/")
    clock = FakeClock()
    monkeypatch.setattr(rerank_client, "_monotonic", clock.monotonic)
    monkeypatch.setattr(rerank_client, "_sleep", clock.sleep)
    reset_breaker()
    yield clock
    reset_breaker()


def _ok(results: list[dict[str, Any]]) -> Mock:
    """Build a 200 response with ``results``."""
    response = Mock()
    response.status_code = 200
    response.json = Mock(return_value={"results": results})
    return response


def _status(code: int) -> Mock:
    """Build a bare response with ``code``."""
    response = Mock()
    response.status_code = code
    response.json = Mock(return_value={"detail": "x"})
    return response


def test_warm_success_reorders_and_sends_contract() -> None:
    """Warm call posts to {base}/rerank with top_n=len(docs), no auth header."""
    docs = ["alpha", "Prague facade", "beta"]
    response = _ok(
        [
            {"index": 1, "relevance_score": 0.97},
            {"index": 0, "relevance_score": 0.4},
            {"index": 2, "relevance_score": 0.1},
        ]
    )
    with patch("rag.rerank_client.requests.post", return_value=response) as posted:
        outcome = rerank(QUERY, docs)
    assert outcome.status == "applied"
    assert [item["index"] for item in outcome.results] == [1, 0, 2]
    assert outcome.results[0]["score"] == pytest.approx(0.97)
    posted.assert_called_once()
    args, kwargs = posted.call_args
    assert args[0] == f"{BASE}/rerank"
    assert kwargs["json"] == {"query": QUERY, "documents": docs, "top_n": 3}
    assert "Authorization" not in kwargs["headers"]
    assert kwargs["timeout"] <= 5.0


def test_auth_header_only_when_rerank_api_key_set(monkeypatch: MonkeyPatch) -> None:
    """RERANK_API_KEY adds a bearer header; nothing else does."""
    monkeypatch.setenv("BGE_M3_NOVITA_API_KEY", "novita-key")
    with patch(
        "rag.rerank_client.requests.post", return_value=_ok([{"index": 0}])
    ) as posted:
        rerank(QUERY, ["a"])
    assert "Authorization" not in posted.call_args.kwargs["headers"]

    monkeypatch.setenv("RERANK_API_KEY", "private-key")
    with patch(
        "rag.rerank_client.requests.post", return_value=_ok([{"index": 0}])
    ) as posted:
        rerank(QUERY, ["a"])
    assert posted.call_args.kwargs["headers"]["Authorization"] == "Bearer private-key"


def test_novita_key_alone_is_not_a_backend(monkeypatch: MonkeyPatch) -> None:
    """Without RERANK_BASE_URL, a Novita key does not enable rerank."""
    monkeypatch.delenv("RERANK_BASE_URL")
    monkeypatch.setenv("BGE_M3_NOVITA_API_KEY", "novita-key")
    with patch("rag.rerank_client.requests.post") as posted:
        outcome = rerank(QUERY, ["a", "b"])
    posted.assert_not_called()
    assert outcome.status == "skipped_no_key"
    assert rerank_status()["configured"] is False
    assert rerank_status()["model"] == PRIVATE_RERANK_MODEL


def test_documents_are_capped_and_truncated() -> None:
    """At most 40 documents, each cut to fit MAX_LENGTH=512."""
    docs = ["x" * 2000 for _ in range(60)]
    with patch(
        "rag.rerank_client.requests.post", return_value=_ok([{"index": 0}])
    ) as posted:
        rerank(QUERY, docs)
    sent = posted.call_args.kwargs["json"]
    assert len(sent["documents"]) == MAX_RERANK_DOCUMENTS
    assert sent["top_n"] == MAX_RERANK_DOCUMENTS
    assert all(len(doc) == RERANK_DOC_CHARS for doc in sent["documents"])


@pytest.mark.parametrize("code", [502, 503, 504])
def test_retries_on_gateway_errors_then_succeeds(code: int) -> None:
    """A 502/503/504 cold start is retried and then applied."""
    responses = [_status(code), _ok([{"index": 1}, {"index": 0}])]
    with patch("rag.rerank_client.requests.post", side_effect=responses) as posted:
        outcome = rerank(QUERY, ["a", "b"])
    assert outcome.status == "applied"
    assert outcome.attempts == 2
    assert posted.call_count == 2


def test_connect_error_is_retried() -> None:
    """Connection refused while waking is retryable."""
    responses: list[Any] = [
        requests.ConnectionError("refused"),
        _ok([{"index": 0}]),
    ]
    with patch("rag.rerank_client.requests.post", side_effect=responses):
        outcome = rerank(QUERY, ["a"])
    assert outcome.status == "applied"
    assert outcome.attempts == 2


def test_exhausted_retries_fall_back_without_raising() -> None:
    """Three 503s return cold_start_fallback, never an exception."""
    with patch(
        "rag.rerank_client.requests.post",
        side_effect=[_status(503), _status(503), _status(503)],
    ) as posted:
        outcome = rerank(QUERY, ["a", "b"])
    assert outcome.status == "cold_start_fallback"
    assert outcome.results == []
    assert posted.call_count == 3


def test_total_budget_caps_timeouts(_env: FakeClock) -> None:
    """Hanging attempts never exceed the total budget (default 10 s)."""
    clock = _env
    started = clock.now
    timeouts: list[float] = []

    def _hang(*_args: object, **kwargs: Any) -> Mock:
        """Consume the whole per-attempt timeout, then time out."""
        timeouts.append(kwargs["timeout"])
        clock.now += kwargs["timeout"]
        raise requests.Timeout("slow")

    with patch("rag.rerank_client.requests.post", side_effect=_hang):
        outcome = rerank(QUERY, ["a", "b"])
    assert outcome.status == "cold_start_fallback"
    assert clock.now - started <= 10.0 + 1e-9
    assert all(timeout <= 5.0 for timeout in timeouts)
    assert 1 <= len(timeouts) <= 3


def test_caller_budget_leaves_room_for_chat(_env: FakeClock) -> None:
    """A small caller budget shrinks per-attempt timeouts to fit."""
    clock = _env
    started = clock.now
    timeouts: list[float] = []

    def _hang(*_args: object, **kwargs: Any) -> Mock:
        """Time out after the allowed timeout."""
        timeouts.append(kwargs["timeout"])
        clock.now += kwargs["timeout"]
        raise requests.Timeout("slow")

    with patch("rag.rerank_client.requests.post", side_effect=_hang):
        outcome = rerank(QUERY, ["a"], budget_seconds=2.0)
    assert outcome.status == "cold_start_fallback"
    assert clock.now - started <= 2.0 + 1e-9
    assert timeouts[0] == pytest.approx(2.0)


def test_no_budget_skips_call() -> None:
    """Under half a second left: skip rerank, no HTTP call."""
    with patch("rag.rerank_client.requests.post") as posted:
        outcome = rerank(QUERY, ["a"], budget_seconds=0.2)
    posted.assert_not_called()
    assert outcome.status == "skipped_deadline"


def test_breaker_opens_briefly_then_recovers(_env: FakeClock) -> None:
    """After a cold-start fallback the breaker skips calls for ~25 s only."""
    clock = _env
    with patch(
        "rag.rerank_client.requests.post",
        side_effect=[_status(503)] * 3,
    ):
        assert rerank(QUERY, ["a"]).status == "cold_start_fallback"
    assert rerank_status()["circuit_open"] is True

    with patch("rag.rerank_client.requests.post") as posted:
        assert rerank(QUERY, ["a"]).status == "circuit_open"
    posted.assert_not_called()

    clock.now += 31.0
    with patch(
        "rag.rerank_client.requests.post", return_value=_ok([{"index": 0}])
    ) as posted:
        assert rerank(QUERY, ["a"]).status == "applied"
    posted.assert_called_once()
    assert rerank_status()["circuit_open"] is False


def test_4xx_is_not_retried_and_does_not_trip_breaker() -> None:
    """A 400/404 is a contract error: one call, keep vector order."""
    with patch("rag.rerank_client.requests.post", return_value=_status(404)) as posted:
        outcome = rerank(QUERY, ["a"])
    assert outcome.status == "http_4xx"
    posted.assert_called_once()
    assert rerank_status()["circuit_open"] is False


def test_bad_json_falls_back() -> None:
    """Non-object JSON returns bad_json without raising."""
    response = _status(200)
    response.json = Mock(side_effect=ValueError("not json"))
    with patch("rag.rerank_client.requests.post", return_value=response):
        assert rerank(QUERY, ["a"]).status == "bad_json"


def test_out_of_range_indexes_are_dropped() -> None:
    """Indexes outside the sent documents are ignored."""
    with patch(
        "rag.rerank_client.requests.post",
        return_value=_ok([{"index": 9}, {"index": True}, {"index": 0}]),
    ):
        outcome = rerank(QUERY, ["a"])
    assert [item["index"] for item in outcome.results] == [0]


def test_unexpected_error_never_raises() -> None:
    """Any unexpected exception becomes a fallback status."""
    with patch("rag.rerank_client.requests.post", side_effect=RuntimeError("boom")):
        assert rerank(QUERY, ["a"]).status == "cold_start_fallback"


def test_disabled_flag_skips(monkeypatch: MonkeyPatch) -> None:
    """CHAT_HELPER_RERANK=0 disables rerank with no HTTP call."""
    monkeypatch.setenv("CHAT_HELPER_RERANK", "0")
    with patch("rag.rerank_client.requests.post") as posted:
        assert rerank(QUERY, ["a"]).status == "disabled"
    posted.assert_not_called()


def test_logs_never_contain_query_or_body(
    caplog: pytest.LogCaptureFixture, monkeypatch: MonkeyPatch
) -> None:
    """Failure logs carry only coarse codes, no query, key or body."""
    monkeypatch.setenv("RERANK_API_KEY", "private-key")
    caplog.set_level(logging.DEBUG)
    response = _status(503)
    response.text = "upstream body with " + QUERY
    with patch("rag.rerank_client.requests.post", side_effect=[response] * 3):
        rerank(QUERY, ["document text"])
    joined = "\n".join(record.getMessage() for record in caplog.records)
    assert "http_503" in joined
    assert QUERY not in joined
    assert "document text" not in joined
    assert "private-key" not in joined
    assert BASE not in joined


def test_status_reports_no_url_or_secret(monkeypatch: MonkeyPatch) -> None:
    """Health flags expose booleans, not the URL or key."""
    monkeypatch.setenv("RERANK_API_KEY", "private-key")
    status = rerank_status()
    assert status["configured"] is True
    assert status["auth_header"] is True
    assert status["model"] == PRIVATE_RERANK_MODEL
    rendered = repr(status)
    assert "private-key" not in rendered
    assert "railway.internal" not in rendered
