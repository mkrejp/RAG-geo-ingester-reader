"""Opt-in POST to Trails ``/catalog/objects/translations`` after layer_objects ingest.

Trails owns Novita Llama caption translation, the $5 cap, and
``layer_objects.translations``. This module only triggers the Trails HTTP job;
it never calls Novita or mutates the RAG vector index.
"""

from __future__ import annotations

from typing import Any, Mapping

from rag.app_mode import is_reader_mode
from rag.config import (
    resolve_trails_api_token,
    resolve_trails_api_url,
    trails_forwarding_enabled,
    trails_translate_after_ingest_enabled,
    trails_translate_allow_production_enabled,
)
from rag.logging_setup import get_logger
from rag.trails_layer_objects import TrailsLayerObjectsError, _http_request

logger = get_logger("rag.trails_caption_translations")

TRAILS_TRANSLATIONS_DISABLED: dict[str, Any] = {"enabled": False}

CATALOG_TRANSLATIONS_PATH = "/catalog/objects/translations"


def build_catalog_translations_body(
    *,
    dry_run: bool,
    allow_production: bool,
) -> dict[str, bool]:
    """Request body for Trails ``POST /catalog/objects/translations``."""
    return {
        "dry_run": bool(dry_run),
        "allow_production": bool(allow_production),
    }


def post_catalog_object_translations(
    *,
    dry_run: bool | None = None,
    allow_production: bool | None = None,
) -> dict[str, Any]:
    """POST translations job to Trails. Raises ``TrailsLayerObjectsError`` on failure."""
    base = resolve_trails_api_url()
    token = resolve_trails_api_token()
    if not base or not token:
        raise TrailsLayerObjectsError("Trails API URL or token is not configured")
    if dry_run is None:
        dry_run = not trails_translate_allow_production_enabled()
    if allow_production is None:
        allow_production = trails_translate_allow_production_enabled() and not dry_run
    if dry_run:
        allow_production = False
    body = build_catalog_translations_body(
        dry_run=dry_run,
        allow_production=allow_production,
    )
    url = f"{base.rstrip('/')}{CATALOG_TRANSLATIONS_PATH}"
    result = _http_request("POST", url, json_body=body, token=token)
    return {
        "url_path": CATALOG_TRANSLATIONS_PATH,
        "request": body,
        "response": result if isinstance(result, Mapping) else {},
    }


def maybe_trigger_caption_translations_after_ingest(
    *,
    forwarded_count: int,
) -> dict[str, Any]:
    """Best-effort Trails translations trigger after catalog objects ack (never raises)."""
    if is_reader_mode():
        return {**TRAILS_TRANSLATIONS_DISABLED, "reason": "reader_mode"}
    if not trails_translate_after_ingest_enabled():
        return dict(TRAILS_TRANSLATIONS_DISABLED)
    if forwarded_count <= 0:
        return {
            **TRAILS_TRANSLATIONS_DISABLED,
            "reason": "no_objects_forwarded",
        }
    if not trails_forwarding_enabled():
        return {
            **TRAILS_TRANSLATIONS_DISABLED,
            "reason": "missing_trails_api_config",
        }
    try:
        outcome = post_catalog_object_translations()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Trails caption translations trigger failed: %s",
            exc,
        )
        return {
            "enabled": True,
            "ok": False,
            "error": str(exc)[:500],
        }
    return {
        "enabled": True,
        "ok": True,
        "dry_run": bool(outcome.get("request", {}).get("dry_run")),
        "trigger": outcome,
    }
