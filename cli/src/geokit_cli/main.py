"""``geokit`` CLI.

geokit pack list                 packs found in the packs folder
geokit pack validate SLUG|PATH   validate one pack (exit 1 on problems)
geokit pack validate --all       validate every pack
geokit pack show SLUG            print a short JSON summary
geokit pack schema [--check]     write or check core's domain.schema.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from geokit_core.pack import PackRegistry, load_pack, manifest_json_schema, validate_pack

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "domain.schema.json"


def _pack_dir(target: str, packs_dir: Path) -> Path:
    path = Path(target)
    return path if path.is_dir() else packs_dir / target


def _cmd_list(args: argparse.Namespace) -> int:
    registry = PackRegistry(args.packs_dir)
    for slug in registry.slugs():
        print(slug)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    if args.all:
        targets = [args.packs_dir / s for s in PackRegistry(args.packs_dir).slugs()]
        if not targets:
            print(f"no packs found in {args.packs_dir}", file=sys.stderr)
            return 1
    elif args.target:
        targets = [_pack_dir(args.target, args.packs_dir)]
    else:
        print("give a pack slug or path, or --all", file=sys.stderr)
        return 2

    failed = 0
    for root in targets:
        issues = validate_pack(root)
        if issues:
            failed += 1
            print(f"FAIL {root.name}")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print(f"ok   {root.name}")
    return 1 if failed else 0


def _cmd_show(args: argparse.Namespace) -> int:
    pack = load_pack(_pack_dir(args.target, args.packs_dir))
    m = pack.manifest
    summary = {
        "slug": m.slug,
        "title": m.title,
        "checksum": pack.checksum,
        "languages": m.languages,
        "gazetteer": m.gazetteer,
        "entity_kinds": [k.id for k in m.entity_kinds],
        "link_roles": m.link_roles,
        "collection_types": [c.id for c in m.collection_types],
        "prompts": [k for k, v in m.prompts.model_dump().items() if v],
        "importers": [i.id for i in m.importers],
        "golden_queries": len(pack.golden_queries()),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _schema_text() -> str:
    return json.dumps(manifest_json_schema(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _cmd_schema(args: argparse.Namespace) -> int:
    path: Path = args.output
    text = _schema_text()
    if args.check:
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if current != text:
            print(f"{path} is out of date; run: geokit pack schema", file=sys.stderr)
            return 1
        print(f"ok   {path}")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the `geokit` argument parser."""
    parser = argparse.ArgumentParser(prog="geokit", description="GeoKit content pack tools")
    parser.add_argument(
        "--packs-dir", type=Path, default=Path("packs"), help="packs folder (default: ./packs)"
    )
    groups = parser.add_subparsers(dest="group", required=True)
    pack = groups.add_parser("pack", help="content pack commands")
    cmds = pack.add_subparsers(dest="command", required=True)

    cmds.add_parser("list", help="list packs").set_defaults(func=_cmd_list)

    v = cmds.add_parser("validate", help="validate a pack")
    v.add_argument("target", nargs="?", help="pack slug or folder")
    v.add_argument("--all", action="store_true", help="validate every pack")
    v.set_defaults(func=_cmd_validate)

    s = cmds.add_parser("show", help="print a pack summary")
    s.add_argument("target", help="pack slug or folder")
    s.set_defaults(func=_cmd_show)

    sc = cmds.add_parser("schema", help="write or check the manifest JSON Schema")
    sc.add_argument("--check", action="store_true", help="fail if the file is out of date")
    sc.add_argument("--output", type=Path, default=SCHEMA_PATH)
    sc.set_defaults(func=_cmd_schema)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
