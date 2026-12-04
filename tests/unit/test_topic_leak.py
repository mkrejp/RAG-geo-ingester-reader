from __future__ import annotations

import shutil

from scripts.check_topic_leak import collect_terms, main, scan

from tests.conftest import REPO


def _mini_repo(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(REPO / "scripts" / "topic_leak_terms.txt", tmp_path / "scripts")
    pack = tmp_path / "packs" / "topic-x"
    (pack / "vocab").mkdir(parents=True)
    (pack / "domain.yaml").write_text("vocab: {gate_terms: vocab/gate_terms.txt}\n")
    (pack / "vocab" / "gate_terms.txt").write_text("# comment\nwidget-terms\n")
    inst = tmp_path / "instances" / "box"
    inst.mkdir(parents=True)
    (inst / "packs.yaml").write_text("packs:\n  - {slug: topic-x, hosts: [x.example.org]}\n")
    (tmp_path / "core").mkdir()
    return tmp_path


def test_real_engine_code_is_clean():
    assert scan(REPO) == []


def test_terms_include_pack_slugs_gate_terms_and_hosts(tmp_path):
    terms = collect_terms(_mini_repo(tmp_path))
    assert {"topic-x", "widget-terms", "x.example.org", "secese", "praha"} <= terms


def test_hits_are_found_ignoring_accents(tmp_path):
    root = _mini_repo(tmp_path)
    (root / "core" / "a.py").write_text('CITY = "Praha"\nOK = "praharmonic"\nX = "widget-terms"\n')
    hits = scan(root)
    assert [(h.line, h.term) for h in hits] == [(1, "praha"), (3, "widget-terms")]


def test_ignore_marker(tmp_path):
    root = _mini_repo(tmp_path)
    (root / "core" / "a.py").write_text('X = "praha"  # topic-leak: ignore (test fixture)\n')
    assert scan(root) == []


def test_main_exit_code(tmp_path, capsys):
    root = _mini_repo(tmp_path)
    assert main(["--root", str(root)]) == 0
    (root / "core" / "b.py").write_text("brno = 1\n")
    assert main(["--root", str(root)]) == 1
    assert "topic word 'brno'" in capsys.readouterr().out
