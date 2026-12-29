"""``g4f prompt``: optional prompt-template addon CLI.

Opt-in only (``pip install "g4f[prompts]"`` for rendering); nothing here
runs unless the user invokes this mode explicitly. Examples::

    g4f prompt list
    g4f prompt show summarize
    g4f prompt render summarize --var text="Long text ..."
    g4f prompt render translate --var language=German --var-file vars.json
    g4f prompt render explain --var topic=DNS --out prompt.txt

User templates live in ``~/.g4f/prompts/`` (override with ``--dir``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..prompt_templates import (
    PromptTemplateError,
    get_template,
    list_templates,
    render_template,
)


def get_prompt_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f prompt",
        description=(
            "Optional prompt templates (opt-in addon, "
            "'pip install \"g4f[prompts]\"' to render). "
            "Example: g4f prompt render summarize --var text=..."
        ),
        exit_on_error=exit_on_error,
    )
    sub = parser.add_subparsers(dest="action", required=True)

    list_parser = sub.add_parser("list", help="List built-in and user templates")
    list_parser.add_argument("--dir", default=None, help="User template directory (default: ~/.g4f/prompts)")
    list_parser.add_argument("--json", action="store_true", help="Output JSON")

    show_parser = sub.add_parser("show", help="Show one template's text")
    show_parser.add_argument("name", help="Template name, e.g. summarize")
    show_parser.add_argument("--dir", default=None, help="User template directory (default: ~/.g4f/prompts)")

    render_parser = sub.add_parser("render", help="Render a template with variables")
    render_parser.add_argument("name", help="Template name, e.g. summarize")
    render_parser.add_argument(
        "--var",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Template variable (repeatable)",
    )
    render_parser.add_argument(
        "--var-file",
        default=None,
        help="JSON file with template variables (object); --var wins on conflicts",
    )
    render_parser.add_argument("--dir", default=None, help="User template directory (default: ~/.g4f/prompts)")
    render_parser.add_argument("--out", default=None, help="Write to this file instead of stdout")
    return parser


def _directory(value: Optional[str]) -> Optional[Path]:
    return Path(value).expanduser() if value else None


def _variables(args: argparse.Namespace) -> Dict[str, Any]:
    variables: Dict[str, Any] = {}
    if getattr(args, "var_file", None):
        data = json.loads(Path(args.var_file).expanduser().read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise PromptTemplateError("--var-file must contain a JSON object")
        variables.update(data)
    for item in getattr(args, "var", []) or []:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise PromptTemplateError(f"Invalid --var {item!r}, expected KEY=VALUE")
        variables[key.strip()] = value
    return variables


def run_prompt_args(args: argparse.Namespace) -> int:
    try:
        if args.action == "list":
            templates = list_templates(_directory(args.dir))
            if args.json:
                print(json.dumps([
                    {
                        "name": t.name,
                        "description": t.description,
                        "source": t.source,
                        "variables": list(t.variables),
                    }
                    for t in templates
                ], indent=2, ensure_ascii=False))
            else:
                for t in templates:
                    variables = ", ".join(t.variables) or "-"
                    print(f"{t.name}\t{t.description}\t[{variables}]")
            return 0
        if args.action == "show":
            template = get_template(args.name, _directory(args.dir))
            print(f"# {template.name} ({template.source})")
            print(f"# {template.description}")
            print(template.text, end="" if template.text.endswith("\n") else "\n")
            return 0
        if args.action == "render":
            rendered = render_template(args.name, _variables(args), _directory(args.dir))
            if args.out:
                Path(args.out).expanduser().write_text(rendered, encoding="utf-8")
            else:
                sys.stdout.write(rendered)
            return 0
    except (PromptTemplateError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 2


def main(argv: Optional[List[str]] = None) -> int:
    return run_prompt_args(get_prompt_parser().parse_args(argv))
