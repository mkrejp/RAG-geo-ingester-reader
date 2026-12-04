from __future__ import annotations

import pytest

from geokit_core.pack import PackValidationError, load_pack, pack_checksum, validate_pack
from tests.conftest import DEMO, edit_manifest


def _messages(issues) -> str:
    return "\n".join(str(i) for i in issues)


def test_demo_pack_is_valid():
    assert validate_pack(DEMO) == []
    pack = load_pack(DEMO)
    assert pack.slug == "demo"
    assert pack.checksum.startswith("sha256:")
    assert "fountain" in pack.gate_terms
    assert pack.aliases["fountain"] == ["well", "spring"]
    assert len(pack.golden_queries()) == 3


def test_slug_must_match_folder(demo_copy):
    edit_manifest(demo_copy, lambda d: d.update(slug="other"))
    assert "must match folder" in _messages(validate_pack(demo_copy))


def test_missing_referenced_file_is_reported(demo_copy):
    (demo_copy / "prompts" / "figure_caption.md").unlink()
    assert "prompts.figure_caption" in _messages(validate_pack(demo_copy))


def test_path_outside_pack_is_rejected(demo_copy):
    edit_manifest(demo_copy, lambda d: d["prompts"].update(figure_caption="../../etc/passwd"))
    assert "points outside the pack" in _messages(validate_pack(demo_copy))


def test_unknown_prompt_variable_is_reported(demo_copy):
    (demo_copy / "prompts" / "figure_caption.md").write_text("Hello {{ user_query }}")
    assert "unknown variables ['user_query']" in _messages(validate_pack(demo_copy))


def test_prompt_syntax_error_is_reported(demo_copy):
    (demo_copy / "prompts" / "figure_caption.md").write_text("{% for x in %}")
    assert "template syntax error" in _messages(validate_pack(demo_copy))


def test_duplicate_ids_are_reported(demo_copy):
    edit_manifest(demo_copy, lambda d: d["link_roles"].append("located_at"))
    assert "duplicate ids: located_at" in _messages(validate_pack(demo_copy))


def test_primary_language_must_be_listed(demo_copy):
    edit_manifest(demo_copy, lambda d: d.update(primary_language="de"))
    assert "primary_language must be listed" in _messages(validate_pack(demo_copy))


def test_unknown_fields_are_rejected(demo_copy):
    edit_manifest(demo_copy, lambda d: d.update(colour="green"))
    assert "colour" in _messages(validate_pack(demo_copy))


def test_bad_inclusion_rule_is_reported(demo_copy):
    edit_manifest(
        demo_copy,
        lambda d: d["inclusion_rules"].update(publish_to_map_when={"run_python": "rm -rf"}),
    )
    assert "unknown key 'run_python'" in _messages(validate_pack(demo_copy))


def test_terms_match_reference_must_exist(demo_copy):
    (demo_copy / "vocab" / "gate_terms.txt").unlink()
    msgs = _messages(validate_pack(demo_copy))
    assert "vocab.gate_terms" in msgs
    assert "inclusion_rules.terms_match" not in msgs or "not found" in msgs


def test_aliases_must_map_to_lists(demo_copy):
    (demo_copy / "vocab" / "aliases.json").write_text('{"a": "b"}')
    assert "list of aliases" in _messages(validate_pack(demo_copy))


def test_golden_queries_shape(demo_copy):
    (demo_copy / "golden_queries.yaml").write_text("queries: []")
    assert "non-empty 'queries'" in _messages(validate_pack(demo_copy))


def test_load_pack_raises_with_all_issues(demo_copy):
    edit_manifest(demo_copy, lambda d: d.update(slug="other", primary_language="de"))
    with pytest.raises(PackValidationError) as exc:
        load_pack(demo_copy)
    assert "demo" in str(exc.value)


def test_checksum_changes_with_content(demo_copy):
    before = pack_checksum(demo_copy)
    (demo_copy / "vocab" / "gate_terms.txt").write_text("fountain\nspring\n")
    assert pack_checksum(demo_copy) != before


def test_checksum_ignores_caches(demo_copy):
    before = pack_checksum(demo_copy)
    (demo_copy / "__pycache__").mkdir()
    (demo_copy / "__pycache__" / "x.pyc").write_bytes(b"junk")
    (demo_copy / ".hidden").write_text("x")
    assert pack_checksum(demo_copy) == before
