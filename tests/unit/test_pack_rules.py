from __future__ import annotations

import pytest

from geokit_core.pack import RuleContext, RuleError, evaluate, validate_rule
from geokit_core.pack.rules import fold, term_references

GOOD = {
    "all": [
        {"precision_in": ["building", "street"]},
        {"status_in": ["verified", "refined"]},
        {"min_confidence": 0.8},
        {"any": [{"terms_match": "vocab/gate_terms.txt"}, {"filename_prefix": ["topic_"]}]},
    ]
}

TERMS = {"vocab/gate_terms.txt": ["fountain", "kašna"]}


def _ctx(**kw) -> RuleContext:
    base = dict(
        doc_id="d1",
        title="Old fountain",
        filename="x.md",
        geo_refined={"precision": "building", "status": "verified", "confidence": 0.9},
    )
    base.update(kw)
    return RuleContext(**base)


def _eval(rule, ctx) -> bool:
    return evaluate(rule, ctx, lambda ref: TERMS[ref])


def test_valid_rule_passes_validation():
    validate_rule(GOOD)


@pytest.mark.parametrize(
    "rule, message",
    [
        ({}, "exactly one key"),
        ({"all": []}, "non-empty list"),
        ({"precision_in": []}, "non-empty string or list"),
        ({"min_confidence": 2}, "between 0 and 1"),
        ({"min_confidence": True}, "expects a number"),
        ({"document_level": "yes"}, "true or false"),
        ({"exec": "x"}, "unknown key"),
        ({"all": [{"any": [{"nope": 1}]}]}, "rule.all[0].any[0]"),
    ],
)
def test_invalid_rules(rule, message):
    with pytest.raises(RuleError, match=message.replace("[", r"\[").replace("]", r"\]")):
        validate_rule(rule)


def test_rule_holds_for_good_object():
    assert _eval(GOOD, _ctx())


def test_rule_fails_on_low_confidence():
    geo = {"precision": "building", "status": "verified", "confidence": 0.5}
    assert not _eval(GOOD, _ctx(geo_refined=geo))


def test_rule_fails_without_geo():
    assert not _eval(GOOD, _ctx(geo_refined=None))


def test_terms_match_ignores_case_and_accents():
    assert _eval({"terms_match": "vocab/gate_terms.txt"}, _ctx(title="Stará KASNA"))
    assert not _eval({"terms_match": "vocab/gate_terms.txt"}, _ctx(title="bridge"))


def test_terms_match_reads_tags_and_filename():
    assert _eval({"terms_match": ["spring"]}, _ctx(title="", tags=["Spring water"]))
    assert _eval({"terms_match": ["spring"]}, _ctx(title="", filename="spring_01.md"))


def test_filename_and_id_prefix():
    assert _eval({"filename_prefix": ["topic_"]}, _ctx(filename="Topic_123.md"))
    assert _eval({"id_prefix": ["CITY-"]}, _ctx(doc_id="CITY-7"))
    assert not _eval({"id_prefix": ["CITY-"]}, _ctx(doc_id="city-7"))


def test_not_and_booleans():
    assert _eval({"not": {"has_licensed_image": True}}, _ctx())
    assert _eval({"has_geo_refined": True}, _ctx())
    assert _eval({"document_level": False}, _ctx())


def test_wikidata_instance_of_is_case_insensitive():
    assert _eval({"wikidata_instance_of": ["Q1"]}, _ctx(wikidata_instance_of=["q1", "Q2"]))


def test_term_references_are_collected():
    assert list(term_references(GOOD)) == ["vocab/gate_terms.txt"]


def test_fold():
    assert fold("ŽluťOUČký") == "zlutoucky"
