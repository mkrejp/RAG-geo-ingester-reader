from __future__ import annotations

import os
import shutil
import time

import pytest

from geokit_core.pack import PackRegistry, UnknownPackError, resolve_pack, slug_from_path
from tests.conftest import DEMO


@pytest.fixture
def packs_dir(tmp_path):
    root = tmp_path / "packs"
    shutil.copytree(DEMO, root / "demo")
    (root / "not-a-pack").mkdir()
    return root


def test_lists_only_folders_with_manifest(packs_dir):
    assert PackRegistry(packs_dir).slugs() == ["demo"]


def test_enabled_filter(packs_dir):
    assert PackRegistry(packs_dir, enabled=[]).slugs() == []
    assert "demo" in PackRegistry(packs_dir, enabled=["demo"])


def test_unknown_pack_raises(packs_dir):
    with pytest.raises(UnknownPackError):
        PackRegistry(packs_dir).get("nope")


def test_get_caches_and_reloads_on_change(packs_dir):
    registry = PackRegistry(packs_dir)
    first = registry.get("demo")
    assert registry.get("demo") is first

    terms = packs_dir / "demo" / "vocab" / "gate_terms.txt"
    terms.write_text("fountain\nspring\nbrook\n", encoding="utf-8")
    later = time.time() + 5
    os.utime(terms, (later, later))
    second = registry.get("demo")
    assert second is not first
    assert second.checksum != first.checksum
    assert "brook" in second.gate_terms


@pytest.mark.parametrize(
    "path, slug",
    [
        ("/v1/demo/search", "demo"),
        ("/mcp/demo", "demo"),
        ("/mcp/demo/?x=1", "demo"),
        ("/p/demo/map", "demo"),
        ("/health", None),
        ("/v1", None),
        ("/static/demo/x.js", None),
    ],
)
def test_slug_from_path(path, slug):
    assert slug_from_path(path) == slug


HOSTS = {"demo.example.org": "demo", "other.example.org": "other"}
KNOWN = {"demo", "other"}


@pytest.mark.parametrize(
    "host, path, expected",
    [
        ("demo.example.org", "/", "demo"),
        ("DEMO.example.org:443", "/v1/demo/x", "demo"),
        ("demo.example.org.", "/", "demo"),
        ("api.example.org", "/v1/other/search", "other"),
        ("demo.example.org", "/v1/other/search", None),  # host and path disagree
        ("api.example.org", "/v1/unknown/search", None),
        (None, "/mcp/demo", "demo"),
        ("api.example.org", "/health", None),
    ],
)
def test_resolve_pack(host, path, expected):
    assert resolve_pack(host, path, hosts=HOSTS, known=KNOWN) == expected
