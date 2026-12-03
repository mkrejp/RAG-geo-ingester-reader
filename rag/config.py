"""Runtime configuration for the RAG service."""

from __future__ import annotations

import os
import secrets

DEFAULT_RAG_DATA_ROOT = "/data/rag"
DEFAULT_ACCNT_DATA_ROOT = "/data/accnt"
COLLECTION_NAME = "client_domain_knowledge"
LOCALITY_LINKS_COLLECTION = "locality_links"
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "8080"))

DEFAULT_MCP_ALLOWED_HOSTS = (
    "rag-timer-00001-production.up.railway.app",
    "localhost",
    "localhost:*",
    "127.0.0.1",
    "127.0.0.1:*",
)


def mcp_allowed_hosts() -> list[str]:
    """Hosts accepted by MCP DNS-rebinding protection (``MCP_ALLOWED_HOSTS``, comma-separated)."""
    raw = os.getenv("MCP_ALLOWED_HOSTS", "")
    hosts = [h.strip() for h in raw.split(",") if h.strip()]
    return hosts or list(DEFAULT_MCP_ALLOWED_HOSTS)


def mcp_dns_rebinding_protection() -> bool:
    """Set ``MCP_DISABLE_DNS_REBINDING_PROTECTION=1`` to accept any Host header."""
    return os.getenv("MCP_DISABLE_DNS_REBINDING_PROTECTION", "").lower() not in (
        "1",
        "true",
        "yes",
    )


DEFAULT_MAX_REMOTE_JSON_BYTES = 128 * 1024 * 1024
DEFAULT_REMOTE_FETCH_TIMEOUT_SECONDS = 120
DEFAULT_UPLOAD_CHUNK_SIZE = 52_428_800  # 50 MiB
DEFAULT_UPLOAD_MAX_CHUNK_SIZE = 52_428_800
DEFAULT_UPLOAD_MAX_BYTES = 512 * 1024 * 1024
DEFAULT_UPLOAD_TTL_SECONDS = 86_400
MAX_REMOTE_REDIRECTS = 5
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
GOOGLE_SCOPES = "openid email profile"


def resolve_rag_data_root(override: str | None = None) -> str:
    """Resolve the persistent RAG data root directory."""
    if override:
        return override
    return os.getenv("RAG_DATA_ROOT", DEFAULT_RAG_DATA_ROOT)


def resolve_accnt_data_root(override: str | None = None) -> str:
    """Resolve the persistent per-day accounting root directory."""
    if override:
        return override
    return os.getenv("ACCNT_DATA_ROOT", DEFAULT_ACCNT_DATA_ROOT)


def should_skip_default_app() -> bool:
    """Return whether module-level app construction should be skipped."""
    return os.getenv("RAG_SKIP_DEFAULT_APP") == "1"


def resolve_api_token() -> str | None:
    """Return the inbound HTTP bearer token, if configured."""
    token = os.getenv("RAG_API_TOKEN")
    if token is None:
        return None
    stripped = token.strip()
    return stripped or None


def resolve_max_remote_json_bytes() -> int:
    """Return the maximum allowed remote JSON download size in bytes."""
    raw = os.getenv("RAG_MAX_REMOTE_JSON_BYTES")
    if not raw:
        return DEFAULT_MAX_REMOTE_JSON_BYTES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_REMOTE_JSON_BYTES
    return value if value > 0 else DEFAULT_MAX_REMOTE_JSON_BYTES


def resolve_remote_fetch_timeout() -> int:
    """Return the remote JSON fetch timeout in seconds."""
    raw = os.getenv("RAG_REMOTE_FETCH_TIMEOUT")
    if not raw:
        return DEFAULT_REMOTE_FETCH_TIMEOUT_SECONDS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_REMOTE_FETCH_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_REMOTE_FETCH_TIMEOUT_SECONDS


def resolve_session_secret() -> str:
    """Return the cookie session secret, generating an ephemeral one if unset."""
    configured = os.getenv("SESSION_SECRET", "").strip()
    if configured:
        return configured
    # Ephemeral secret: sessions reset on process restart.
    return secrets.token_urlsafe(32)


def resolve_public_base_url() -> str | None:
    """Return the public base URL used for OAuth redirect URIs, if set."""
    value = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    return value or None


def resolve_media_public_base_url() -> str | None:
    """Return the media service public base URL for thumb/large JSON links."""
    value = os.getenv("MEDIA_PUBLIC_BASE_URL", "").strip().rstrip("/")
    return value or None


def upload_media_deprecated() -> bool:
    """Return whether ``POST /upload-media`` is closed (410 Gone)."""
    raw = os.getenv("RAG_UPLOAD_MEDIA_DEPRECATED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_google_client_id() -> str | None:
    """Return the Google OAuth client id."""
    value = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    return value or None


def resolve_google_client_secret() -> str | None:
    """Return the Google OAuth client secret."""
    value = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    return value or None


def resolve_google_allowed_emails() -> set[str]:
    """Return the optional allowlist of Google account emails."""
    raw = os.getenv("GOOGLE_ALLOWED_EMAILS", "")
    return {part.strip().lower() for part in raw.split(",") if part.strip()}


def resolve_google_allowed_domains() -> set[str]:
    """Return the optional allowlist of Google account email domains."""
    raw = os.getenv("GOOGLE_ALLOWED_DOMAINS", "")
    return {part.strip().lower().lstrip("@") for part in raw.split(",") if part.strip()}


def google_oauth_configured() -> bool:
    """Return whether Google OAuth client credentials are present."""
    return bool(resolve_google_client_id() and resolve_google_client_secret())


def resolve_ocr_enabled() -> bool:
    """Return whether OCR runs during PDF ingest (default true)."""
    raw = os.getenv("OCR_ENABLED", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_ocr_langs() -> str:
    """Return Tesseract language string (default ``ces+eng``)."""
    raw = os.getenv("OCR_LANGS", "ces+eng").strip()
    return raw or "ces+eng"


def resolve_ocr_min_confidence() -> int:
    """Minimum per-word OCR confidence to keep (default 60)."""
    raw = os.getenv("OCR_MIN_CONFIDENCE", "60").strip()
    try:
        value = int(raw)
    except ValueError:
        return 60
    return max(0, min(100, value))


def resolve_ocr_min_chars() -> int:
    """Minimum cleaned OCR length required to index an image point (default 20)."""
    raw = os.getenv("OCR_MIN_CHARS", "20").strip()
    try:
        value = int(raw)
    except ValueError:
        return 20
    return max(0, value)


def _positive_int_env(name: str, default: int) -> int:
    """Parse a positive integer environment variable."""
    raw = os.getenv(name, "")
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def resolve_upload_chunk_size_default() -> int:
    """Default chunk size for ``POST /upload/init`` (``RAG_UPLOAD_CHUNK_SIZE``)."""
    return _positive_int_env("RAG_UPLOAD_CHUNK_SIZE", DEFAULT_UPLOAD_CHUNK_SIZE)


def resolve_upload_max_chunk_size() -> int:
    """Maximum allowed per-chunk body size (``RAG_UPLOAD_MAX_CHUNK_SIZE``)."""
    return _positive_int_env("RAG_UPLOAD_MAX_CHUNK_SIZE", DEFAULT_UPLOAD_MAX_CHUNK_SIZE)


def resolve_upload_max_bytes() -> int:
    """Maximum whole-file size for chunked uploads (``RAG_UPLOAD_MAX_BYTES``)."""
    return _positive_int_env("RAG_UPLOAD_MAX_BYTES", DEFAULT_UPLOAD_MAX_BYTES)


def resolve_upload_ttl_seconds() -> int:
    """Staging TTL for chunked uploads in seconds (``RAG_UPLOAD_TTL_SECONDS``)."""
    return _positive_int_env("RAG_UPLOAD_TTL_SECONDS", DEFAULT_UPLOAD_TTL_SECONDS)


DEFAULT_UPLOAD_STAGING_TTL_SEC = 3600
DEFAULT_EMBED_BATCH = 32
DEFAULT_INGEST_WORKER_MAX_MB = 1536
INGEST_WORKER_INLINE = "inline"
INGEST_WORKER_SUBPROCESS = "subprocess"


def _non_negative_int_env(name: str, default: int) -> int:
    """Parse a non-negative integer environment variable (``0`` is allowed)."""
    raw = os.getenv(name, "")
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def resolve_upload_staging_ttl_sec() -> int:
    """Startup sweep age for leftover upload staging (``RAG_UPLOAD_STAGING_TTL_SEC``).

    Defaults to 3600 seconds. ``0`` disables the age-based sweep (expired
    sessions from ``RAG_UPLOAD_TTL_SECONDS`` are still removed).
    """
    return _non_negative_int_env(
        "RAG_UPLOAD_STAGING_TTL_SEC", DEFAULT_UPLOAD_STAGING_TTL_SEC
    )


def resolve_embed_batch() -> int:
    """Batch size for ingest embedding calls (``RAG_EMBED_BATCH``, default 32)."""
    return _positive_int_env("RAG_EMBED_BATCH", DEFAULT_EMBED_BATCH)


def resolve_ingest_worker_max_mb() -> int:
    """Worker RSS/RssAnon cap in MiB (``RAG_INGEST_WORKER_MAX_MB``).

    Default 1536. ``0`` disables the watchdog (do not use ``RLIMIT_AS``).
    """
    return _non_negative_int_env(
        "RAG_INGEST_WORKER_MAX_MB", DEFAULT_INGEST_WORKER_MAX_MB
    )


def resolve_ingest_worker_timeout_sec() -> float:
    """Worker wall-clock timeout in seconds. ``0`` disables the timeout."""
    raw = os.getenv("RAG_INGEST_WORKER_TIMEOUT_SEC", "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if value > 0 else 0.0


def resolve_upload_complete_async() -> bool:
    """Default async complete when the request does not opt in or out.

    ``RAG_UPLOAD_COMPLETE_ASYNC=1`` makes ``POST /upload/{id}/complete``
    return 202 unless the caller forces a blocking response.
    """
    return _bool_env_default_false("RAG_UPLOAD_COMPLETE_ASYNC")


DEFAULT_TRAILS_API_TIMEOUT_SECONDS = 20
TRAILS_LINKS_BATCH_MAX = 500
TRAILS_OBJECTS_BATCH_MAX = 100
# Opt-in: Trails curated layer_objects forward (default off).
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def resolve_trails_api_url() -> str | None:
    """Return TrailsAssemblage base URL (no trailing slash), or ``None``."""
    value = os.getenv("TRAILS_API_URL", "").strip().rstrip("/")
    return value or None


def resolve_trails_api_token() -> str | None:
    """Return the Trails service Bearer token, or ``None``.

    Callers must never log the return value.
    """
    value = os.getenv("TRAILS_API_TOKEN", "").strip()
    return value or None


def trails_forwarding_enabled() -> bool:
    """Forward locality links only when both URL and token are set."""
    return bool(resolve_trails_api_url() and resolve_trails_api_token())


def trails_layer_objects_flag_enabled() -> bool:
    """Return whether ``TRAILS_LAYER_OBJECTS_FORWARD`` is explicitly on."""
    raw = (os.getenv("TRAILS_LAYER_OBJECTS_FORWARD") or "").strip().lower()
    return raw in _TRUTHY


def trails_layer_objects_forwarding_enabled() -> bool:
    """Forward layer_objects when URL+token set and the opt-in flag is on.

    Readers must never forward (enforced by callers via ``APP_MODE``).
    """
    return trails_forwarding_enabled() and trails_layer_objects_flag_enabled()


def trails_layer_objects_brno_commons_gate_enabled() -> bool:
    """Opt-in: forward Brno docs with geo + licensed Commons image (no secese tag).

    ``TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE`` defaults off; when on, building-level
    upserts also qualify for ``BRNO-…`` ids that have ``geo_refined`` and a Commons
    photo in markdown/metadata but fail the secese content gate.
    """
    raw = (os.getenv("TRAILS_LAYER_OBJECTS_BRNO_COMMONS_GATE") or "").strip().lower()
    return raw in _TRUTHY


def trails_translate_after_ingest_enabled() -> bool:
    """Opt-in: after ``/catalog/objects`` ack, POST ``/catalog/objects/translations``.

    ``TRAILS_TRANSLATE_AFTER_INGEST`` defaults off. Does not enable Novita in RAG.
    """
    raw = (os.getenv("TRAILS_TRANSLATE_AFTER_INGEST") or "").strip().lower()
    return raw in _TRUTHY


def trails_translate_allow_production_enabled() -> bool:
    """When set with ``TRAILS_TRANSLATE_AFTER_INGEST``, send non-dry-run to Trails.

    ``TRAILS_TRANSLATE_ALLOW_PRODUCTION`` defaults off (Trails $5 cap still applies).
    """
    raw = (os.getenv("TRAILS_TRANSLATE_ALLOW_PRODUCTION") or "").strip().lower()
    return raw in _TRUTHY


def resolve_mcp_token() -> str | None:
    """Bearer token for ``/mcp`` writes and embedding REST routes.

    ``MCP_API_TOKEN`` wins; falls back to ``RAG_API_TOKEN``. ``None`` means fail closed
    for write-capable MCP and HTTP embed routes.
    """
    for name in ("MCP_API_TOKEN", "RAG_API_TOKEN"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return None


def resolve_mcp_read_token() -> str | None:
    """Optional read-only Bearer for ``/mcp`` (``MCP_READ_TOKEN``).

    When set, ``/mcp`` also accepts this token with tools/list limited to read
    tools and tools/call of write tools rejected. It never authorizes HTTP
    write routes. Callers must never log the return value.
    """
    value = (os.getenv("MCP_READ_TOKEN") or "").strip()
    return value or None


def resolve_sync_token() -> str | None:
    """Bearer token for reader live sync API (``RAG_SYNC_TOKEN``).

    Separate from MCP/API tokens. ``None`` means sync routes are inactive (404).
    """
    value = (os.getenv("RAG_SYNC_TOKEN") or "").strip()
    return value or None


def resolve_sync_token_previous() -> str | None:
    """Previous sync Bearer for rotation (``RAG_SYNC_TOKEN_PREVIOUS``)."""
    value = (os.getenv("RAG_SYNC_TOKEN_PREVIOUS") or "").strip()
    return value or None


def accepted_sync_tokens() -> tuple[str, ...]:
    """Return current and previous sync tokens (deduped, non-empty)."""
    tokens: list[str] = []
    for value in (resolve_sync_token(), resolve_sync_token_previous()):
        if value and value not in tokens:
            tokens.append(value)
    return tuple(tokens)


def sync_api_enabled() -> bool:
    """Return whether the reader sync API is configured (any accepted token)."""
    return bool(accepted_sync_tokens())


def resolve_sync_url() -> str | None:
    """Reader base URL for ingester live push (``RAG_SYNC_URL``).

    Example: ``https://reader.example.com`` (no path suffix required).
    """
    value = (os.getenv("RAG_SYNC_URL") or "").strip().rstrip("/")
    return value or None


def _bool_env_default_false(name: str) -> bool:
    """Return whether an env flag is enabled (default false)."""
    raw = os.getenv(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def sync_push_on_ingest_enabled() -> bool:
    """Return whether post-ingest auto-push is opted in.

    Default **off**. Enable with ``RAG_SYNC_PUSH_ENABLED=1`` or
    ``RAG_SYNC_PUSH_ON_INGEST=1``. Still requires URL + token and is skipped
    during nightly offline windows.
    """
    if _bool_env_default_false("RAG_SYNC_PUSH_ENABLED"):
        return True
    if _bool_env_default_false("RAG_SYNC_PUSH_ON_INGEST"):
        return True
    return False


def sync_nightly_offline() -> bool:
    """Return whether live push is suppressed (``RAG_SYNC_NIGHTLY_OFFLINE=1``)."""
    return _bool_env_default_false("RAG_SYNC_NIGHTLY_OFFLINE")


def sync_dry_run_only() -> bool:
    """When true, reader forces every push session into dry-run mode."""
    return _bool_env_default_false("RAG_SYNC_DRY_RUN_ONLY")


FIGURE_INDEX_VERSION = 1


def _float_env(name: str, default: float) -> float:
    """Parse a float environment variable with a default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bool_env_default_true(name: str) -> bool:
    """Return whether an env flag is enabled (default true)."""
    raw = os.getenv(name, "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def figure_index_enabled() -> bool:
    """Return whether the ``pdf_figure`` pipeline runs during PDF ingest."""
    return _bool_env_default_true("FIGURE_INDEX_ENABLED")


def resolve_figure_min_area_ratio() -> float:
    """Minimum on-page area ratio to index as ``pdf_figure`` (default 0.25)."""
    return _float_env("FIGURE_MIN_AREA_RATIO", 0.25)


def resolve_figure_render_dpi() -> int:
    """DPI for figure clip renders stored on disk and CLIP (default 200)."""
    return _positive_int_env("FIGURE_RENDER_DPI", 200)


def resolve_figure_ocr_dpi() -> int:
    """DPI for OCR renders (default 300)."""
    return _positive_int_env("FIGURE_OCR_DPI", 300)


def resolve_figure_ocr_accept_confidence() -> float:
    """Mean OCR confidence required for ``ocr_ok`` (default 70)."""
    return _float_env("FIGURE_OCR_ACCEPT_CONFIDENCE", 70.0)


def resolve_figure_caption_max_gap() -> float:
    """Max vertical gap caption↔bbox as fraction of page height (default 0.12)."""
    return _float_env("FIGURE_CAPTION_MAX_GAP", 0.12)


def resolve_figure_context_max_chars() -> int:
    """Maximum surrounding text chars per figure candidate (default 4000)."""
    return _positive_int_env("FIGURE_CONTEXT_MAX_CHARS", 4000)


def resolve_figure_summary_top_k() -> int:
    """Extractive summary sentence count excluding caption (default 3)."""
    return _positive_int_env("FIGURE_SUMMARY_TOP_K", 3)


def resolve_figure_summary_max_chars() -> int:
    """Maximum summary length in characters (default 600)."""
    return _positive_int_env("FIGURE_SUMMARY_MAX_CHARS", 600)


def resolve_figure_summary_llm() -> str:
    """LLM backend for figure summaries.

    Allowed values: ``off`` (default), ``novita``, ``openrouter``. Unknown
    values fail closed to ``off``. This does not change ingest embeddings.
    """
    raw = os.getenv("FIGURE_SUMMARY_LLM", "off").strip().lower()
    return raw if raw in ("off", "novita", "openrouter") else "off"


def resolve_figure_summary_llm_provider() -> str:
    """OpenRouter ``provider.only`` slug for figure LLM (``novita`` or ``nvidia``).

    Defaults to ``novita``. Unknown values fail closed to ``novita``.
    """
    raw = os.getenv("FIGURE_SUMMARY_LLM_PROVIDER", "novita").strip().lower()
    return raw if raw in ("novita", "nvidia") else "novita"


def resolve_figure_summary_llm_model() -> str:
    """Optional catalog ID for figure LLM summaries."""
    return os.getenv("FIGURE_SUMMARY_LLM_MODEL", "").strip()


def resolve_figure_llm_max_input_tokens() -> int:
    """Token budget for one figure LLM summary call (default 1500)."""
    return _positive_int_env("FIGURE_LLM_MAX_INPUT_TOKENS", 1500)


def resolve_figure_llm_max_calls_per_doc() -> int:
    """Maximum LLM calls per document during figure ingest (default 50)."""
    return _positive_int_env("FIGURE_LLM_MAX_CALLS_PER_DOC", 50)


def resolve_figure_auto_check_min_confidence() -> float:
    """Minimum aggregate confidence for ``auto_checked`` (default 0.7)."""
    return _float_env("FIGURE_AUTO_CHECK_MIN_CONFIDENCE", 0.7)


def resolve_figure_batch_size() -> int:
    """Batch size for CLIP / text embed / Qdrant upsert (default 16)."""
    return _positive_int_env("FIGURE_BATCH_SIZE", 16)


def resolve_figure_max_per_doc() -> int:
    """Safety cap on figures indexed per document (default 1500)."""
    return _positive_int_env("FIGURE_MAX_PER_DOC", 1500)


def resolve_page_render_dpi() -> int:
    """DPI for full-page JPEG renders (default 150)."""
    return _positive_int_env("PAGE_RENDER_DPI", 150)


def resolve_page_render_quality() -> int:
    """JPEG quality for page renders (default 85)."""
    raw = os.getenv("PAGE_RENDER_QUALITY", "85").strip()
    try:
        value = int(raw)
    except ValueError:
        return 85
    return max(40, min(95, value))


def resolve_page_render_max_pixels() -> int:
    """Cap longest edge of rendered page images in pixels (default 2400)."""
    return _positive_int_env("PAGE_RENDER_MAX_PIXELS", 2400)
