#!/usr/bin/env python3
"""Suggest README updates from a git diff, using g4f itself (model="auto").

Usage:
    python etc/tool/diff_docs.py --base origin/main --head HEAD
    python etc/tool/diff_docs.py --diff-file pr.diff --dry-run
    git diff origin/main...HEAD | python etc/tool/diff_docs.py --diff-file -

Prints a Markdown suggestion (or "No README update needed."). It never
edits the README itself: a human (or the PR author) applies the change.
The same script runs locally (e.g. from a pre-commit/pre-push hook) and
in CI (.github/workflows/diff-docs.yml posts the output as a PR comment).

No GitPython/PyGithub dependency: the diff comes from `git diff` via
subprocess, so this works in a bare checkout.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_DIFF_CHARS = 24_000
# Files whose changes never need a README update on their own.
SKIP_SUFFIXES = (".lock", ".min.js", ".map", ".png", ".jpg", ".svg", ".ico")
SKIP_PARTS = ("__pycache__", "node_modules")

SYSTEM_PROMPT = """You review a git diff for the gpt4free project and decide
whether README.md needs an update because of it.

Rules:
- Only suggest a README change for user-visible behaviour: new/removed
  features, providers, models, CLI flags, API changes, install changes.
- Internal refactors, tests, CI and formatting need no README change.
- Reply with exactly "No README update needed." if none is needed.
- Otherwise reply with Markdown: a one-line summary, then the exact
  README section to change and the replacement text in a code block.
- Never invent features that are not in the diff. Keep it short."""


def extract_diff(base: str, head: str, cwd: Path = ROOT) -> str:
    """Unified diff between two refs (merge-base style, like a PR)."""
    result = subprocess.run(
        ["git", "diff", f"{base}...{head}"],
        cwd=cwd, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git diff {base}...{head} failed: {result.stderr.strip()}")
    return result.stdout


def filter_diff(diff: str, max_chars: int = MAX_DIFF_CHARS) -> str:
    """Drop binary/lockfile/generated file sections, truncate the rest."""
    sections = re.split(r"(?=^diff --git )", diff, flags=re.MULTILINE)
    kept = []
    for section in sections:
        if not section.startswith("diff --git "):
            continue
        path = section.splitlines()[0].split(" b/")[-1]
        if path.endswith(SKIP_SUFFIXES) or any(p in path for p in SKIP_PARTS):
            continue
        if "Binary files" in section:
            continue
        kept.append(section)
    text = "".join(kept)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... [diff truncated]\n"
    return text


def build_prompt(diff: str, readme_headings: str = "") -> list[dict]:
    user = f"Git diff:\n```diff\n{diff}\n```"
    if readme_headings:
        user += f"\n\nCurrent README headings:\n{readme_headings}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def readme_headings(path: Path) -> str:
    if not path.exists():
        return ""
    return "\n".join(
        line for line in path.read_text(errors="ignore").splitlines()
        if line.startswith("#")
    )


def suggest(diff: str, readme: Path = ROOT / "README.md", client=None) -> str:
    """Ask g4f (model="auto") for a README suggestion for this diff."""
    filtered = filter_diff(diff)
    if not filtered.strip():
        return "No README update needed."
    if client is None:
        sys.path.insert(0, str(ROOT))
        from g4f.client import Client

        client = Client()
    response = client.chat.completions.create(
        model="auto",
        messages=build_prompt(filtered, readme_headings(readme)),
    )
    return response.choices[0].message.content.strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--diff-file", help="read diff from file ('-' = stdin)")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the prompt instead of calling g4f")
    args = parser.parse_args(argv)

    if args.diff_file:
        diff = sys.stdin.read() if args.diff_file == "-" else Path(args.diff_file).read_text()
    else:
        diff = extract_diff(args.base, args.head)

    if args.dry_run:
        for message in build_prompt(filter_diff(diff), readme_headings(args.readme)):
            print(f"[{message['role']}]\n{message['content']}\n")
        return 0
    print(suggest(diff, readme=args.readme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
