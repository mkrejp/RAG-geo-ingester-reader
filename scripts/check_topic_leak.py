#!/usr/bin/env python3
"""Fail if topic words appear in engine code.

Engine code (``core/``, ``cli/``, ``services/``) must work for any content pack.
Terms come from ``scripts/topic_leak_terms.txt`` plus every pack's slug and gate
terms and every hostname in ``instances/*/packs.yaml``. A line may opt out with
the marker ``topic-leak: ignore`` and a reason.

Usage: python scripts/check_topic_leak.py [--root PATH]
Exit code 1 when anything is found.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

ENGINE_DIRS = ("core", "cli", "services")
SCANNED_SUFFIXES = {".py", ".js", ".ts", ".toml", ".yaml", ".yml", ".json", ".sql", ".html", ".css"}
IGNORE_MARKER = "topic-leak: ignore"
# Generic words that are fine as pack slugs but not leaks on their own.
GENERIC_SLUGS = {"demo"}


@dataclass(frozen=True)
class Hit:
    path: Path
    line: int
    term: str
    text: str


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _read_terms(path: Path) -> list[str]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def collect_terms(root: Path) -> set[str]:
    terms = set(_read_terms(root / "scripts" / "topic_leak_terms.txt"))
    packs = root / "packs"
    if packs.is_dir():
        for pack in packs.iterdir():
            manifest = pack / "domain.yaml"
            if not manifest.is_file() or pack.name in GENERIC_SLUGS:
                continue
            terms.add(pack.name)
            data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
            gate = (data.get("vocab") or {}).get("gate_terms")
            if gate:
                terms.update(_read_terms(pack / gate))
    for packs_yaml in (root / "instances").glob("*/packs.yaml"):
        data = yaml.safe_load(packs_yaml.read_text(encoding="utf-8")) or {}
        for entry in data.get("packs", []) or []:
            terms.update(entry.get("hosts", []) or [])
    return {fold(t) for t in terms if len(t.strip()) >= 3}


def _pattern(terms: Iterable[str]) -> re.Pattern[str]:
    alternatives = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(" + "|".join(alternatives) + r")(?![a-z0-9])")


def engine_files(root: Path) -> Iterator[Path]:
    for name in ENGINE_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if (
                path.is_file()
                and path.suffix in SCANNED_SUFFIXES
                and "__pycache__" not in path.parts
            ):
                yield path


def scan(root: Path) -> list[Hit]:
    terms = collect_terms(root)
    if not terms:
        return []
    pattern = _pattern(terms)
    hits: list[Hit] = []
    for path in engine_files(root):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if IGNORE_MARKER in line:
                continue
            match = pattern.search(fold(line))
            if match:
                hits.append(Hit(path.relative_to(root), number, match.group(1), line.strip()))
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    hits = scan(args.root)
    for hit in hits:
        print(f"{hit.path}:{hit.line}: topic word {hit.term!r}: {hit.text[:120]}")
    if hits:
        print(
            f"\n{len(hits)} topic word(s) in engine code. Move them into a pack.", file=sys.stderr
        )
        return 1
    print("ok   no topic words in engine code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
