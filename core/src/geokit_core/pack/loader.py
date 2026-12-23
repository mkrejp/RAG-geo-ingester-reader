"""Load and validate a content pack folder.

``validate_pack`` returns every problem it finds (for CI and the CLI);
``load_pack`` raises :class:`PackValidationError` unless the pack is clean.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from geokit_core.pack.manifest import PackManifest
from geokit_core.pack.prompts import PROMPT_VARIABLES, TemplateSyntaxError, template_variables
from geokit_core.pack.rules import term_references

MANIFEST_FILE = "domain.yaml"
GOLDEN_FILE = "golden_queries.yaml"
_SKIP_PARTS = {"__pycache__", ".git", ".DS_Store"}


@dataclass(frozen=True)
class ValidationIssue:
    """One problem in a pack: where it is and what is wrong."""

    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.where}: {self.message}"


class PackValidationError(Exception):
    """A pack failed validation. ``issues`` lists every problem found."""

    def __init__(self, root: Path, issues: Sequence[ValidationIssue]):
        self.root = root
        self.issues = list(issues)
        lines = "\n".join(f"  - {i}" for i in self.issues)
        super().__init__(f"pack {root.name!r} is invalid:\n{lines}")


def pack_files(root: Path) -> list[Path]:
    """All regular files of a pack, sorted, ignoring caches and hidden files."""
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and not any(
            part in _SKIP_PARTS or part.startswith(".") for part in p.relative_to(root).parts
        )
    ]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def pack_checksum(root: Path) -> str:
    """sha256 over every file's relative path and bytes. Changes when any file changes."""
    digest = hashlib.sha256()
    for path in pack_files(root):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def _inside(root: Path, rel: str) -> Path | None:
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _read_manifest(root: Path) -> tuple[PackManifest | None, list[ValidationIssue]]:
    path = root / MANIFEST_FILE
    if not path.is_file():
        return None, [ValidationIssue(MANIFEST_FILE, "file not found")]
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return None, [ValidationIssue(MANIFEST_FILE, f"invalid YAML: {exc}")]
    if not isinstance(raw, dict):
        return None, [ValidationIssue(MANIFEST_FILE, "top level must be a mapping")]
    try:
        return PackManifest.model_validate(raw), []
    except ValidationError as exc:
        issues = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"]) or "(root)"
            issues.append(ValidationIssue(f"{MANIFEST_FILE}:{loc}", err["msg"]))
        return None, issues


def _check_vocab(root: Path, manifest: PackManifest) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if manifest.vocab.aliases and (p := _inside(root, manifest.vocab.aliases)) and p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(ValidationIssue(manifest.vocab.aliases, f"invalid JSON: {exc}"))
        else:
            if not isinstance(data, dict) or not all(
                isinstance(k, str) and isinstance(v, list) and all(isinstance(s, str) for s in v)
                for k, v in data.items()
            ):
                issues.append(
                    ValidationIssue(manifest.vocab.aliases, "must map a name to a list of aliases")
                )
    if (
        manifest.vocab.gate_terms
        and (p := _inside(root, manifest.vocab.gate_terms))
        and p.is_file()
        and not read_terms(p)
    ):
        issues.append(ValidationIssue(manifest.vocab.gate_terms, "no terms in file"))
    return issues


def _check_prompts(root: Path, manifest: PackManifest) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for name, rel in manifest.prompts.model_dump().items():
        if not rel or not (p := _inside(root, rel)) or not p.is_file():
            continue
        try:
            used = template_variables(p.read_text(encoding="utf-8"))
        except TemplateSyntaxError as exc:
            issues.append(
                ValidationIssue(rel, f"template syntax error on line {exc.lineno}: {exc}")
            )
            continue
        unknown = sorted(used - PROMPT_VARIABLES)
        if unknown:
            allowed = ", ".join(sorted(PROMPT_VARIABLES))
            issues.append(
                ValidationIssue(
                    rel,
                    f"prompts.{name} uses unknown variables {unknown}; allowed: {allowed}",
                )
            )
    return issues


def _check_golden(root: Path) -> list[ValidationIssue]:
    path = root / GOLDEN_FILE
    if not path.is_file():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [ValidationIssue(GOLDEN_FILE, f"invalid YAML: {exc}")]
    items = data.get("queries") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        return [ValidationIssue(GOLDEN_FILE, "expected a non-empty 'queries' list")]
    issues = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("query"), str):
            issues.append(ValidationIssue(f"{GOLDEN_FILE}:queries[{i}]", "needs a 'query' string"))
        elif not isinstance(item.get("expect", {}), dict):
            issues.append(
                ValidationIssue(f"{GOLDEN_FILE}:queries[{i}]", "'expect' must be a mapping")
            )
    return issues


def validate_pack(root: Path | str, *, expected_slug: str | None = None) -> list[ValidationIssue]:
    """Return every problem found in the pack at ``root`` (empty list = valid)."""
    root = Path(root)
    if not root.is_dir():
        return [ValidationIssue(str(root), "pack folder not found")]
    manifest, issues = _read_manifest(root)
    if manifest is None:
        return issues

    slug = expected_slug or root.name
    if manifest.slug != slug:
        issues.append(
            ValidationIssue(
                f"{MANIFEST_FILE}:slug", f"{manifest.slug!r} must match folder {slug!r}"
            )
        )

    refs = dict(manifest.referenced_files())
    rules = [manifest.inclusion_rules.publish_to_map_when] + [
        alt.when for alt in manifest.inclusion_rules.alternatives.values()
    ]
    for rule in rules:
        for ref in term_references(rule):
            refs.setdefault(f"inclusion_rules.terms_match.{ref}", ref)
    for where, rel in refs.items():
        target = _inside(root, rel)
        if target is None:
            issues.append(
                ValidationIssue(f"{MANIFEST_FILE}:{where}", f"{rel!r} points outside the pack")
            )
        elif not target.is_file():
            issues.append(ValidationIssue(f"{MANIFEST_FILE}:{where}", f"file {rel!r} not found"))
    if manifest.map and manifest.map.styles:
        styles = _inside(root, manifest.map.styles)
        if styles is None or not styles.is_dir():
            issues.append(
                ValidationIssue(
                    f"{MANIFEST_FILE}:map.styles", f"folder {manifest.map.styles!r} not found"
                )
            )

    issues += _check_vocab(root, manifest)
    issues += _check_prompts(root, manifest)
    issues += _check_golden(root)
    return issues


def read_terms(path: Path) -> list[str]:
    """One term per line; blank lines and ``#`` comments are ignored."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


@dataclass(frozen=True)
class Pack:
    """A validated content pack."""

    root: Path
    manifest: PackManifest
    checksum: str

    @property
    def slug(self) -> str:
        """Pack slug from the manifest."""
        return self.manifest.slug

    def path(self, rel: str) -> Path:
        """Resolve a path relative to the pack directory."""
        target = _inside(self.root, rel)
        if target is None:
            raise ValueError(f"{rel!r} points outside the pack")
        return target

    def read_text(self, rel: str) -> str:
        """Read a UTF-8 file from the pack."""
        return self.path(rel).read_text(encoding="utf-8")

    @cached_property
    def aliases(self) -> dict[str, list[str]]:
        """Alias map from the pack vocabulary."""
        rel = self.manifest.vocab.aliases
        return json.loads(self.read_text(rel)) if rel else {}

    @cached_property
    def gate_terms(self) -> list[str]:
        """Gate terms from the pack vocabulary."""
        rel = self.manifest.vocab.gate_terms
        return read_terms(self.path(rel)) if rel else []

    def terms(self, ref: str) -> list[str]:
        """Resolve a ``vocab/...`` reference used in inclusion rules."""
        return read_terms(self.path(ref))

    def prompt_source(self, name: str) -> str | None:
        """Raw template source of a named prompt."""
        rel = getattr(self.manifest.prompts, name)
        return self.read_text(rel) if rel else None

    def golden_queries(self) -> list[dict[str, Any]]:
        """Golden queries for recall regression."""
        path = self.root / GOLDEN_FILE
        if not path.is_file():
            return []
        return list(yaml.safe_load(path.read_text(encoding="utf-8"))["queries"])


def load_pack(root: Path | str, *, expected_slug: str | None = None) -> Pack:
    """Load a pack, raising :class:`PackValidationError` if anything is wrong."""
    root = Path(root)
    issues = validate_pack(root, expected_slug=expected_slug)
    if issues:
        raise PackValidationError(root, issues)
    manifest, _ = _read_manifest(root)
    assert manifest is not None  # validated above
    return Pack(root=root, manifest=manifest, checksum=pack_checksum(root))
