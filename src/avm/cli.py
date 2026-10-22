"""Command-line entry point for locked, offline AVM reproduction."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m avm")
    commands = parser.add_subparsers(dest="command", required=True)
    reproduce = commands.add_parser(
        "reproduce", help="reproduce one frozen historical anchor offline"
    )
    reproduce.add_argument("--anchor", type=Path, required=True)
    reproduce.add_argument("--offline", action="store_true", required=True)
    reproduce.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "reproduce" or not args.offline:
        parser.error("only offline reproduction is supported")
    try:
        from avm.experiments.runner import reproduce_anchor

        result = reproduce_anchor(
            anchor_path=args.anchor,
            repo_root=Path(__file__).resolve().parents[2],
            output_dir=args.output,
            offline=True,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"avm: reproduction failed: {exc}", file=sys.stderr)
        return 2
    print(f"{result.status}: {result.run_id} -> {result.output_dir}")
    return 0 if result.status == "fresh_reproduced" else 1
