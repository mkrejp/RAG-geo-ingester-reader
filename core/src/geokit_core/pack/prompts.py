"""Pack prompt templates: sandboxed Jinja with a fixed set of pack-level variables.

Prompts are system prompts. They may only use variables derived from the
manifest (:data:`PROMPT_VARIABLES`); request data such as the user's query goes
into the user message, never into the template.
"""

from __future__ import annotations

from typing import Any

from jinja2 import StrictUndefined, TemplateSyntaxError, meta
from jinja2.sandbox import SandboxedEnvironment

from geokit_core.pack.manifest import PackManifest

PROMPT_VARIABLES = frozenset(
    {"domain", "entity_kinds", "entity_fields", "link_roles", "language", "languages"}
)

_env = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True)


def template_variables(source: str) -> set[str]:
    """Undeclared variables a template uses. Raises ``TemplateSyntaxError`` on bad syntax."""
    return set(meta.find_undeclared_variables(_env.parse(source)))


def prompt_context(manifest: PackManifest, language: str | None = None) -> dict[str, Any]:
    """Variables available to every prompt of a pack, in ``language`` (default: primary)."""
    lang = language or manifest.primary_language

    def text(localized: dict[str, str] | None, fallback: str = "") -> str:
        """Load a prompt template and return its rendered text."""
        if not localized:
            return fallback
        return localized.get(lang) or localized.get(manifest.primary_language) or fallback

    return {
        "domain": {
            "slug": manifest.slug,
            "title": text(manifest.title, manifest.slug),
            "description": text(manifest.description),
        },
        "entity_kinds": [
            {"id": k.id, "label": text(k.label, k.id), "geometry": k.geometry}
            for k in manifest.entity_kinds
        ],
        "entity_fields": [
            {"id": f.id, "label": text(f.label, f.id), "type": f.type}
            for f in manifest.entity_fields
        ],
        "link_roles": list(manifest.link_roles),
        "language": lang,
        "languages": list(manifest.languages),
    }


def render(source: str, manifest: PackManifest, language: str | None = None) -> str:
    """Render a prompt template for ``manifest``."""
    return _env.from_string(source).render(**prompt_context(manifest, language))


__all__ = [
    "PROMPT_VARIABLES",
    "TemplateSyntaxError",
    "prompt_context",
    "render",
    "template_variables",
]
