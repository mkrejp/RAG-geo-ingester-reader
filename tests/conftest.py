from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "packs" / "demo"


@pytest.fixture
def repo_root() -> Path:
    return REPO


@pytest.fixture
def demo_copy(tmp_path: Path) -> Path:
    """A writable copy of the demo pack at ``tmp/packs/demo``."""
    target = tmp_path / "packs" / "demo"
    shutil.copytree(DEMO, target)
    return target


def edit_manifest(pack: Path, change) -> None:
    """Load domain.yaml, let ``change`` mutate the dict, write it back."""
    path = pack / "domain.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
