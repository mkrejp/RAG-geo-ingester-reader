"""Inclusion rules: a small, safe expression language for "does this reach the map?".

A rule is a mapping with exactly one key:

* ``all: [rule, ...]``  every sub-rule holds
* ``any: [rule, ...]``  at least one sub-rule holds
* ``not: rule``          the sub-rule does not hold
* ``<predicate>: value`` one of :data:`PREDICATES`

Rules are data in the pack, never code, so a pack cannot run anything.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


class RuleError(ValueError):
    """Raised when a rule is malformed."""


@dataclass(frozen=True)
class RuleContext:
    """Facts about one candidate object, gathered by the engine before evaluation."""

    doc_id: str = ""
    title: str = ""
    filename: str = ""
    tags: Sequence[str] = ()
    document_level: bool = False
    geo_refined: Mapping[str, Any] | None = None
    wikidata_instance_of: Sequence[str] = ()
    has_licensed_image: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)


def _strings(value: Any, name: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value and all(isinstance(v, str) and v for v in value):
        return list(value)
    raise RuleError(f"{name} expects a non-empty string or list of strings")


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise RuleError(f"{name} expects true or false")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuleError(f"{name} expects a number")
    if not 0 <= float(value) <= 1:
        raise RuleError(f"{name} expects a number between 0 and 1")
    return float(value)


def fold(text: str) -> str:
    """Case- and accent-insensitive form used for term matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.casefold()


# predicate name -> argument checker
PREDICATES: dict[str, Callable[[Any, str], Any]] = {
    "precision_in": _strings,
    "status_in": _strings,
    "min_confidence": _number,
    "document_level": _bool,
    "has_geo_refined": _bool,
    "has_licensed_image": _bool,
    "terms_match": _strings,  # literal terms, or "vocab/<file>" references resolved by the loader
    "filename_prefix": _strings,
    "id_prefix": _strings,
    "wikidata_instance_of": _strings,
}

COMBINATORS = ("all", "any", "not")


def validate_rule(rule: Any, path: str = "rule") -> None:
    """Raise :class:`RuleError` if ``rule`` is not a well-formed rule."""
    if not isinstance(rule, Mapping) or len(rule) != 1:
        raise RuleError(f"{path} must be a mapping with exactly one key")
    ((key, value),) = rule.items()
    if key in ("all", "any"):
        if not isinstance(value, list) or not value:
            raise RuleError(f"{path}.{key} expects a non-empty list of rules")
        for i, sub in enumerate(value):
            validate_rule(sub, f"{path}.{key}[{i}]")
    elif key == "not":
        validate_rule(value, f"{path}.not")
    elif key in PREDICATES:
        PREDICATES[key](value, f"{path}.{key}")
    else:
        known = ", ".join(sorted([*COMBINATORS, *PREDICATES]))
        raise RuleError(f"{path}: unknown key {key!r} (known: {known})")


def term_references(rule: Mapping[str, Any]) -> Iterable[str]:
    """Yield every ``vocab/...`` file referenced by ``terms_match`` predicates."""
    ((key, value),) = rule.items()
    if key in ("all", "any"):
        for sub in value:
            yield from term_references(sub)
    elif key == "not":
        yield from term_references(value)
    elif key == "terms_match":
        for item in _strings(value, key):
            if item.startswith("vocab/"):
                yield item


TermsResolver = Callable[[str], Sequence[str]]


def evaluate(rule: Mapping[str, Any], ctx: RuleContext, resolve_terms: TermsResolver) -> bool:
    """Evaluate a validated rule against one candidate object."""
    ((key, value),) = rule.items()
    if key == "all":
        return all(evaluate(sub, ctx, resolve_terms) for sub in value)
    if key == "any":
        return any(evaluate(sub, ctx, resolve_terms) for sub in value)
    if key == "not":
        return not evaluate(value, ctx, resolve_terms)

    geo = ctx.geo_refined or {}
    if key == "precision_in":
        return geo.get("precision") in _strings(value, key)
    if key == "status_in":
        return geo.get("status") in _strings(value, key)
    if key == "min_confidence":
        conf = geo.get("confidence")
        return isinstance(conf, int | float) and float(conf) >= float(value)
    if key == "document_level":
        return ctx.document_level is value
    if key == "has_geo_refined":
        return bool(ctx.geo_refined) is value
    if key == "has_licensed_image":
        return ctx.has_licensed_image is value
    if key == "terms_match":
        terms: list[str] = []
        for item in _strings(value, key):
            terms.extend(resolve_terms(item) if item.startswith("vocab/") else [item])
        haystack = fold(" ".join([ctx.title, ctx.filename, *ctx.tags]))
        return any(fold(t) in haystack for t in terms if t.strip())
    if key == "filename_prefix":
        name = fold(ctx.filename)
        return any(name.startswith(fold(p)) for p in _strings(value, key))
    if key == "id_prefix":
        return any(ctx.doc_id.startswith(p) for p in _strings(value, key))
    if key == "wikidata_instance_of":
        wanted = {q.upper() for q in _strings(value, key)}
        return any(q.upper() in wanted for q in ctx.wikidata_instance_of)
    raise RuleError(f"unknown key {key!r}")
