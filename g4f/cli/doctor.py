"""``g4f doctor``: read-only installation diagnostics CLI.

Examples::

    g4f doctor              # human-readable report
    g4f doctor --json       # machine-readable report
    g4f doctor --providers  # also import every registered provider
    g4f doctor --strict     # warnings also fail (exit 1)

Exit codes: 0 = no errors, 1 = errors found (or warnings with
``--strict``), 2 = invalid arguments. Environment values are never
printed, only their presence; proxy credentials are masked.
"""

from __future__ import annotations

import argparse
import json
import sys

from ..doctor import exit_code, format_report, run_doctor


def get_doctor_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f doctor",
        description=(
            "Diagnose the g4f installation: Python/g4f version, core and "
            "optional dependencies, provider registry, environment and "
            "proxy presence (values hidden), config paths. Read-only, "
            "no network. Exit 0 = healthy, 1 = problems found."
        ),
        exit_on_error=exit_on_error,
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    parser.add_argument(
        "--providers",
        action="store_true",
        help="Also import every registered provider (slow; reports import failures)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on warnings too, not only on errors",
    )
    return parser


def run_doctor_args(args: argparse.Namespace) -> int:
    report = run_doctor(load_providers=bool(getattr(args, "providers", False)))
    if getattr(args, "json", False):
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        sys.stdout.write(format_report(report))
    return exit_code(report, strict=bool(getattr(args, "strict", False)))
