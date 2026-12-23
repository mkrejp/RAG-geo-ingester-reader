#!/usr/bin/env python3
"""Fail if topic words appear in engine code.

Engine code (``core/``, ``cli/``, ``services/``) must work for any content pack.
Terms come from ``scripts/topic_leak_terms.txt`` plus every pack's slug and gate
terms and every hostname in ``instances/*/packs.yaml``. A line may opt out with
the marker ``topic-leak: ignore`` and a reason.

``core/`` and ``cli/`` must be clean. Imported legacy services have a per-file
baseline in ``scripts/topic_leak_baseline.json`` that may only shrink.

Usage: python scripts/check_topic_leak.py [--root PATH] [--update-baseline]
Exit code 1 when a strict folder has a hit or a file exceeds its baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

ENGINE_DIRS = ("core", "cli", "services")
# New engine code: no topic words at all, never baselined.
STRICT_DIRS = ("core", "cli")
# Legacy code (imported services) may keep its recorded hits while it is cleaned
# up; the count per file can only go down.
BASELINE_FILE = "topic_leak_baseline.json"
SCANNED_SUFFIXES = {".py", ".js", ".ts", ".toml", ".yaml", ".yml", ".json", ".sql", ".html", ".css"}
IGNORE_MARKER = "topic-leak: ignore"
# Generic words that are fine as pack slugs but not leaks on their own.
GENERIC_SLUGS = {"demo"}


@dataclass(frozen=True)
class Hit:
    """One topic word found in an engine file."""

    path: Path
    line: int
    term: str
    text: str


def fold(text: str) -> str:
    """Normalize text for matching."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _read_terms(path: Path) -> list[str]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def collect_terms(root: Path) -> set[str]:
    """Collect the topic terms to search for."""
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
    """List the engine files to scan."""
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
    """Return topic-word hits in the given files."""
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


def load_baseline(path: Path) -> dict[str, int]:
    """Load the allowed per-file counts."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data.items()}


def count_by_file(hits: Iterable[Hit]) -> dict[str, int]:
    """Count hits per file."""
    counts: dict[str, int] = {}
    for hit in hits:
        key = hit.path.as_posix()
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def check(hits: list[Hit], baseline: Mapping[str, int]) -> tuple[list[Hit], list[str]]:
    """Return (hits that fail the check, files that improved on the baseline).

    Files under :data:`STRICT_DIRS` must have no hits at all. Any other file may
    keep up to its baseline count while legacy code is being cleaned up.
    """
    counts = count_by_file(hits)
    failing: list[Hit] = []
    for hit in hits:
        key = hit.path.as_posix()
        strict = hit.path.parts[0] in STRICT_DIRS
        if strict or counts[key] > baseline.get(key, 0):
            failing.append(hit)
    improved = sorted(k for k, v in baseline.items() if counts.get(k, 0) < v)
    return failing, improved


def main(argv: list[str] | None = None) -> int:
    """Run the guard; non-zero exit on new leaks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help=f"rewrite {BASELINE_FILE} with today's counts (only after removing words)",
    )
    args = parser.parse_args(argv)
    baseline_path = args.root / "scripts" / BASELINE_FILE
    hits = scan(args.root)

    if args.update_baseline:
        counts = {
            k: v for k, v in count_by_file(hits).items() if Path(k).parts[0] not in STRICT_DIRS
        }
        old = load_baseline(baseline_path)
        grew = sorted(k for k, v in counts.items() if v > old.get(k, 0))
        if grew and old:
            print("refusing to raise the baseline for:", *grew, sep="\n  ", file=sys.stderr)
            return 1
        baseline_path.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {baseline_path.name}: {sum(counts.values())} hits in {len(counts)} files")
        return 0

    baseline = load_baseline(baseline_path)
    failing, improved = check(hits, baseline)
    for hit in failing:
        print(f"{hit.path}:{hit.line}: topic word {hit.term!r}: {hit.text[:120]}")
    known = len(hits) - len(failing)
    if failing:
        print(
            f"\n{len(failing)} topic word(s) in engine code beyond the baseline. "
            "Move them into a pack.",
            file=sys.stderr,
        )
        return 1
    if improved:
        print(
            f"note: fewer hits than the baseline in {len(improved)} file(s); run with "
            "--update-baseline to lock in the progress"
        )
    print(f"ok   no new topic words in engine code ({known} legacy hits left in the baseline)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
