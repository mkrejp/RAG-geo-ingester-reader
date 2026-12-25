"""Content pack manifest (``domain.yaml``) as a strict Pydantic model.

The manifest is pure data. It names the topic's entity kinds, fields, link
roles, inclusion rules, vocabulary files, prompts and importers. Paths are
relative to the pack folder and are checked by :mod:`geokit_core.pack.loader`.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from geokit_core.pack.rules import RuleError, validate_rule

API_VERSION = "geokit/v1"

Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{1,39}$")]
Ident = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
Lang = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}$")]
RelPath = Annotated[str, StringConstraints(min_length=1, max_length=200)]
LocalizedText = dict[Lang, Annotated[str, StringConstraints(min_length=1, max_length=300)]]

# Generic precision ladder used by every pack. A gazetteer pack maps its own
# administrative levels onto these values.
Precision = Literal[
    "country",
    "region",
    "municipality",
    "municipality_part",
    "street",
    "building",
    "point",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class EntityKind(_Strict):
    """A kind of thing the topic is about (building, person, work, ...)."""

    id: Ident
    label: LocalizedText
    geometry: Literal["point", "area", "none"] = "point"
    precision_target: Precision | None = None


class EntityField(_Strict):
    """A field the answer service reports for an entity."""

    id: Ident
    label: LocalizedText
    type: Literal["text", "year", "year_range", "date", "person", "place", "url"] = "text"


class CollectionType(_Strict):
    """A kind of user collection (trail, route, literary walk, ...)."""

    id: Ident
    label: LocalizedText | None = None
    ordered: bool = True
    user_owned: bool = True


class Alternative(_Strict):
    """An extra, switchable way for an object to qualify for the map."""

    enabled: bool = False
    when: dict[str, Any]


class InclusionRules(_Strict):
    """Which objects reach the public map. See :mod:`geokit_core.pack.rules`."""

    publish_to_map_when: dict[str, Any]
    alternatives: dict[Ident, Alternative] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_rules(self) -> InclusionRules:
        problems: list[str] = []
        for label, rule in [("publish_to_map_when", self.publish_to_map_when)] + [
            (f"alternatives.{name}.when", alt.when) for name, alt in self.alternatives.items()
        ]:
            try:
                validate_rule(rule)
            except RuleError as exc:
                problems.append(f"{label}: {exc}")
        if problems:
            raise ValueError("; ".join(problems))
        return self


# Vocabulary file locations of a pack.
class Vocab(_Strict):
    aliases: RelPath | None = None
    gate_terms: RelPath | None = None
    protected_entities: RelPath | None = None


# Prompt template locations of a pack.
class Prompts(_Strict):
    figure_caption: RelPath | None = None
    answer_synthesis: RelPath | None = None
    entity_extract: RelPath | None = None
    geo_refine: RelPath | None = None


# One source importer definition.
class Importer(_Strict):
    id: Ident
    kind: Literal["sparql", "geojson", "csv"]
    query: RelPath
    page_size: Annotated[int, Field(ge=1, le=10_000)] = 500


# Public map settings of a pack.
class MapConfig(_Strict):
    center: tuple[Annotated[float, Field(ge=-90, le=90)], Annotated[float, Field(ge=-180, le=180)]]
    zoom: Annotated[int, Field(ge=1, le=20)] = 7
    styles: RelPath | None = None


class SourceSearch(_Strict):
    """Brief for the source-scout role: what to look for and where."""

    period: tuple[int, int] | None = None
    regions: list[str] = Field(default_factory=list)
    languages: list[Lang] = Field(default_factory=list)
    subject_terms: list[str] = Field(default_factory=list)
    connectors: list[Ident] = Field(default_factory=list)

    @model_validator(mode="after")
    def _period_order(self) -> SourceSearch:
        if self.period and self.period[0] > self.period[1]:
            raise ValueError("period must be [from, to] with from <= to")
        return self


# Requirements a pack places on the engine.
class Requires(_Strict):
    geokit: str = ">=0.1,<1"


class PackManifest(_Strict):
    """Top-level ``domain.yaml``."""

    api_version: Literal["geokit/v1"] = Field(alias="apiVersion")
    slug: Slug
    title: LocalizedText
    description: LocalizedText | None = None
    languages: Annotated[list[Lang], Field(min_length=1)]
    primary_language: Lang
    gazetteer: Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+@\d+$")] | None = None
    requires: Requires = Field(default_factory=Requires)

    entity_kinds: Annotated[list[EntityKind], Field(min_length=1)]
    entity_fields: list[EntityField] = Field(default_factory=list)
    link_roles: Annotated[list[Ident], Field(min_length=1)]
    collection_types: list[CollectionType] = Field(default_factory=list)
    inclusion_rules: InclusionRules

    geo_sources_priority: list[Ident] = Field(default_factory=list)
    media_sources: list[Ident] = Field(default_factory=list)
    vocab: Vocab = Field(default_factory=Vocab)
    prompts: Prompts = Field(default_factory=Prompts)
    importers: list[Importer] = Field(default_factory=list)
    map: MapConfig | None = None
    source_search: SourceSearch | None = None

    @model_validator(mode="after")
    def _consistency(self) -> PackManifest:
        problems: list[str] = []
        if self.primary_language not in self.languages:
            problems.append("primary_language must be listed in languages")
        if self.primary_language not in self.title:
            problems.append("title needs a text in primary_language")
        for name, ids in (
            ("entity_kinds", [k.id for k in self.entity_kinds]),
            ("entity_fields", [f.id for f in self.entity_fields]),
            ("link_roles", list(self.link_roles)),
            ("collection_types", [c.id for c in self.collection_types]),
            ("importers", [i.id for i in self.importers]),
        ):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            if dupes:
                problems.append(f"{name} has duplicate ids: {', '.join(dupes)}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def referenced_files(self) -> dict[str, str]:
        """Map of manifest location -> relative path for every file it points at."""
        refs: dict[str, str] = {}
        for key, value in self.vocab.model_dump().items():
            if value:
                refs[f"vocab.{key}"] = value
        for key, value in self.prompts.model_dump().items():
            if value:
                refs[f"prompts.{key}"] = value
        for imp in self.importers:
            refs[f"importers.{imp.id}.query"] = imp.query
        return refs


def manifest_json_schema() -> dict[str, Any]:
    """JSON Schema for ``domain.yaml`` (by alias, so ``apiVersion`` appears as written)."""
    schema = PackManifest.model_json_schema(by_alias=True)
    schema["$id"] = "https://github.com/mkrejp/rag-geo-ingester-reader/schemas/domain.schema.json"
    schema["title"] = "GeoKit content pack manifest"
    return schema
