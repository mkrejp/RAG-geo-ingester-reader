from __future__ import annotations

import json
import shutil

from geokit_cli.main import SCHEMA_PATH, main
from geokit_core.pack import manifest_json_schema
from tests.conftest import DEMO, edit_manifest


def test_committed_schema_is_current():
    committed = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(manifest_json_schema(), sort_keys=True))


def test_schema_validates_demo_manifest():
    import jsonschema
    import yaml

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    data = yaml.safe_load((DEMO / "domain.yaml").read_text(encoding="utf-8"))
    jsonschema.validate(data, schema)


def test_cli_validate_all_ok(repo_root, capsys):
    assert main(["--packs-dir", str(repo_root / "packs"), "pack", "validate", "--all"]) == 0
    assert "ok   demo" in capsys.readouterr().out


def test_cli_validate_reports_failure(tmp_path, capsys):
    target = tmp_path / "packs" / "demo"
    shutil.copytree(DEMO, target)
    edit_manifest(target, lambda d: d.update(slug="wrong"))
    assert main(["--packs-dir", str(tmp_path / "packs"), "pack", "validate", "demo"]) == 1
    assert "FAIL demo" in capsys.readouterr().out


def test_cli_show(repo_root, capsys):
    assert main(["--packs-dir", str(repo_root / "packs"), "pack", "show", "demo"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["slug"] == "demo"
    assert summary["golden_queries"] == 3


def test_cli_schema_check_detects_drift(tmp_path):
    stale = tmp_path / "schema.json"
    stale.write_text("{}")
    assert main(["pack", "schema", "--check", "--output", str(stale)]) == 1
    assert main(["pack", "schema", "--output", str(stale)]) == 0
    assert main(["pack", "schema", "--check", "--output", str(stale)]) == 0
