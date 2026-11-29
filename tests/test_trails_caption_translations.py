"""Trails ``/catalog/objects/translations`` hook (default off, mocked HTTP)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from _pytest.monkeypatch import MonkeyPatch

from rag.trails_caption_translations import (
    CATALOG_TRANSLATIONS_PATH,
    build_catalog_translations_body,
    maybe_trigger_caption_translations_after_ingest,
    post_catalog_object_translations,
)


def test_build_catalog_translations_body_shapes() -> None:
    """Dry-run and production bodies match Trails contract."""
    assert build_catalog_translations_body(dry_run=True, allow_production=False) == {
        "dry_run": True,
        "allow_production": False,
    }
    assert build_catalog_translations_body(
        dry_run=False, allow_production=True
    ) == {
        "dry_run": False,
        "allow_production": True,
    }


def test_maybe_trigger_disabled_by_default(monkeypatch: MonkeyPatch) -> None:
    """Flag off must not call HTTP."""
    monkeypatch.delenv("TRAILS_TRANSLATE_AFTER_INGEST", raising=False)
    with patch("rag.trails_caption_translations._http_request") as mocked:
        out = maybe_trigger_caption_translations_after_ingest(forwarded_count=3)
    assert out == {"enabled": False}
    mocked.assert_not_called()


def test_maybe_trigger_skips_zero_forwarded(monkeypatch: MonkeyPatch) -> None:
    """No catalog acks → no translations POST."""
    monkeypatch.setenv("TRAILS_TRANSLATE_AFTER_INGEST", "1")
    monkeypatch.setenv("TRAILS_API_URL", "https://trails.example")
    monkeypatch.setenv("TRAILS_API_TOKEN", "test-token")
    with patch("rag.trails_caption_translations._http_request") as mocked:
        out = maybe_trigger_caption_translations_after_ingest(forwarded_count=0)
    assert out["enabled"] is False
    assert out.get("reason") == "no_objects_forwarded"
    mocked.assert_not_called()


def test_post_catalog_object_translations_dry_run_default(
    monkeypatch: MonkeyPatch,
) -> None:
    """Opt-in ingest uses dry_run unless allow-production flag is on."""
    monkeypatch.setenv("TRAILS_API_URL", "https://trails.example")
    monkeypatch.setenv("TRAILS_API_TOKEN", "secret")
    monkeypatch.delenv("TRAILS_TRANSLATE_ALLOW_PRODUCTION", raising=False)

    def fake_http(
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None,
        token: str,
    ) -> dict[str, Any]:
        assert method == "POST"
        assert url == f"https://trails.example{CATALOG_TRANSLATIONS_PATH}"
        assert token == "secret"
        assert json_body == {"dry_run": True, "allow_production": False}
        return {"status": "dry_run", "estimated": 0}

    with patch(
        "rag.trails_caption_translations._http_request",
        side_effect=fake_http,
    ):
        out = post_catalog_object_translations()
    assert out["request"]["dry_run"] is True
    assert out["response"]["status"] == "dry_run"


def test_post_catalog_object_translations_allow_production(
    monkeypatch: MonkeyPatch,
) -> None:
    """Production body only when explicit flag and not dry_run."""
    monkeypatch.setenv("TRAILS_API_URL", "https://trails.example")
    monkeypatch.setenv("TRAILS_API_TOKEN", "secret")
    monkeypatch.setenv("TRAILS_TRANSLATE_ALLOW_PRODUCTION", "1")

    calls: list[dict[str, Any] | None] = []

    def fake_http(
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None,
        token: str,
    ) -> dict[str, Any]:
        calls.append(json_body)
        return {"applied": 1}

    with patch(
        "rag.trails_caption_translations._http_request",
        side_effect=fake_http,
    ):
        post_catalog_object_translations()
    assert calls == [{"dry_run": False, "allow_production": True}]


def test_maybe_trigger_calls_trails_when_enabled(
    monkeypatch: MonkeyPatch,
) -> None:
    """Enabled flag POSTs after positive forward count."""
    monkeypatch.setenv("TRAILS_TRANSLATE_AFTER_INGEST", "1")
    monkeypatch.setenv("TRAILS_API_URL", "https://trails.example")
    monkeypatch.setenv("TRAILS_API_TOKEN", "secret")

    response = MagicMock()
    response.json.return_value = {"status": "dry_run"}

    with patch(
        "rag.trails_caption_translations._http_request",
        return_value={"status": "dry_run"},
    ) as mocked:
        out = maybe_trigger_caption_translations_after_ingest(forwarded_count=2)
    assert out["enabled"] is True
    assert out["ok"] is True
    assert out["dry_run"] is True
    mocked.assert_called_once()
    _args, kwargs = mocked.call_args
    assert _args[0] == "POST"
    assert _args[1].endswith(CATALOG_TRANSLATIONS_PATH)
    assert kwargs["json_body"] == {
        "dry_run": True,
        "allow_production": False,
    }
    assert kwargs["token"] == "secret"