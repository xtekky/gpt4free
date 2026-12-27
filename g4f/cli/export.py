"""``g4f export`` / ``g4f stats``: optional conversation-export addon CLI.

Opt-in only; nothing here runs unless invoked explicitly, and nothing
is recorded by this addon. Input defaults to the existing opt-in
request store (``store_request=True`` / ``G4F_STORE_REQUESTS=1``);
pass files/directories to convert other JSONL/JSON conversations.
Examples::

    g4f export --format md --out chats.md
    g4f export ~/.g4f/cache/.requests/2026-12-27.jsonl --format html --out chats.html
    g4f stats
    g4f stats --format json
    g4f stats --format rich     # needs pip install "g4f[export]"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from ..conversation_export import (
    FORMATS,
    ExportError,
    LoadResult,
    default_input_dir,
    export_records,
    format_stats_rich,
    format_stats_text,
    load_records,
    usage_stats,
)


def _add_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "inputs",
        nargs="*",
        help="JSONL/JSON files or directories (default: the opt-in request store)",
    )


def get_export_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f export",
        description=(
            "Export stored conversations (opt-in addon). "
            "Example: g4f export --format md --out chats.md"
        ),
        exit_on_error=exit_on_error,
    )
    _add_inputs(parser)
    parser.add_argument("--format", choices=list(FORMATS), default="md", help="Output format (default: md)")
    parser.add_argument("--out", default=None, help="Write to this file instead of stdout")
    parser.add_argument("--no-reasoning", action="store_true", help="Omit reasoning_content from the export")
    return parser


def get_stats_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f stats",
        description=(
            "Usage stats over stored requests (opt-in addon). "
            "Example: g4f stats --format json"
        ),
        exit_on_error=exit_on_error,
    )
    _add_inputs(parser)
    parser.add_argument(
        "--format",
        choices=["text", "json", "rich"],
        default="text",
        help="Output format (default: text; rich needs 'pip install \"g4f[export]\"')",
    )
    return parser


def _load(inputs: List[str]) -> LoadResult:
    paths = [Path(item) for item in inputs] if inputs else [default_input_dir()]
    result = load_records(paths)
    if not result.records:
        raise ExportError(
            "No stored requests found. Recording is opt-in: enable it with "
            "store_request=True or G4F_STORE_REQUESTS=1, or pass a "
            "JSONL/JSON conversation file."
        )
    if result.skipped:
        print(f"Warning: skipped {result.skipped} unreadable record(s)", file=sys.stderr)
    return result


def run_export_args(args: argparse.Namespace) -> int:
    try:
        result = _load(args.inputs)
        output = export_records(
            result.records,
            format=args.format,
            include_reasoning=not args.no_reasoning,
        )
    except (ExportError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if args.out:
        Path(args.out).expanduser().write_text(output, encoding="utf-8")
        print(f"Exported {len(result.records)} conversation(s) to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(output)
    return 0


def run_stats_args(args: argparse.Namespace) -> int:
    try:
        result = _load(args.inputs)
        stats = usage_stats(result.records)
        if args.format == "json":
            output = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
        elif args.format == "rich":
            output = format_stats_rich(stats)
        else:
            output = format_stats_text(stats)
    except (ExportError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(output)
    return 0
