"""Content packs: everything topic-specific, as validated data.

Typical use in a service::

    registry = PackRegistry("packs", enabled=["topic-a", "topic-b"])
    slug = resolve_pack(request.host, request.path, hosts=hosts_map, known=registry)
    pack = registry.get(slug)
"""

from geokit_core.pack.loader import (
    Pack,
    PackValidationError,
    ValidationIssue,
    load_pack,
    pack_checksum,
    validate_pack,
)
from geokit_core.pack.manifest import API_VERSION, PackManifest, manifest_json_schema
from geokit_core.pack.registry import PackRegistry, UnknownPackError
from geokit_core.pack.resolve import resolve_pack, slug_from_path
from geokit_core.pack.rules import RuleContext, RuleError, evaluate, validate_rule

__all__ = [
    "API_VERSION",
    "Pack",
    "PackManifest",
    "PackRegistry",
    "PackValidationError",
    "RuleContext",
    "RuleError",
    "UnknownPackError",
    "ValidationIssue",
    "evaluate",
    "load_pack",
    "manifest_json_schema",
    "pack_checksum",
    "resolve_pack",
    "slug_from_path",
    "validate_pack",
    "validate_rule",
]
