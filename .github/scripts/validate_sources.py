#!/usr/bin/env python3
"""Validate tracked source files and pyproject.toml files (stdlib only).

Usage:
    validate_sources.py pyproject [FILE ...]   # TOML parse + metadata sanity
    validate_sources.py python    [FILE ...]   # syntax-check .py files
    validate_sources.py json      [FILE ...]   # parse .json files

Without FILE arguments, files are discovered via ``git ls-files`` so
untracked checkouts (e.g. a local g4f.dev clone) are never validated.
Explicit FILE arguments are validated as given, which also makes the
script usable on a single changed file.

Exit code is 1 if any file fails, with one ``ERROR <file>: ...`` line
per problem. No third-party packages are required; the pyproject check
needs Python 3.11+ for ``tomllib``.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

# PEP 508 requirement, simplified: name, optional extras, then either a
# direct reference (@ url) or a version specifier set, optional marker.
_NAME = r"[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]"
_VERSION = r"[A-Za-z0-9][A-Za-z0-9.!+*_-]*"
_SPECIFIER = rf"(?:===|==|!=|<=|>=|<|>|~=)\s*{_VERSION}"
REQUIREMENT_RE = re.compile(
    rf"^\s*(?:{_NAME})\s*"
    rf"(?:\[[A-Za-z0-9._,-]+\])?\s*"
    rf"(?:@\s*\S+|(?:{_SPECIFIER}(?:\s*,\s*{_SPECIFIER})*)?)?"
    rf"\s*(?:;.*)?$"
)
# PEP 440 version specifier set, as used by requires-python.
SPECIFIER_SET_RE = re.compile(rf"^\s*{_SPECIFIER}(?:\s*,\s*{_SPECIFIER})*\s*$")
# Entry point: "module.submodule:callable" (callable may be dotted).
ENTRY_POINT_RE = re.compile(r"^[\w.]+:[\w.]+$")


def tracked_files(*patterns: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-files", "--", *patterns], text=True
    )
    return [line for line in out.splitlines() if line]


def check_python(files: list[str]) -> list[str]:
    errors = []
    for name in files:
        try:
            source = Path(name).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{name}: cannot read as UTF-8: {exc}")
            continue
        try:
            ast.parse(source, filename=name)
        except SyntaxError as exc:
            errors.append(f"{name}:{exc.lineno}: SyntaxError: {exc.msg}")
    return errors


def check_json(files: list[str]) -> list[str]:
    errors = []
    for name in files:
        try:
            json.loads(Path(name).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{name}: invalid JSON: {exc}")
    return errors


def _check_requirement_list(errors: list[str], where: str, value) -> None:
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        errors.append(f"{where}: must be a list of strings")
        return
    for item in value:
        if not REQUIREMENT_RE.match(item):
            errors.append(f"{where}: not a valid PEP 508 requirement: {item!r}")


def check_pyproject(files: list[str]) -> list[str]:
    try:
        import tomllib
    except ModuleNotFoundError:
        return ["pyproject check needs Python 3.11+ (tomllib)"]

    errors: list[str] = []
    for name in files:
        prefix = name
        try:
            data = tomllib.loads(Path(name).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{prefix}: cannot read as UTF-8: {exc}")
            continue
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"{prefix}: invalid TOML: {exc}")
            continue

        build = data.get("build-system")
        if not isinstance(build, dict):
            errors.append(f"{prefix}: missing [build-system] table")
        else:
            _check_requirement_list(
                errors, f"{prefix}: build-system.requires", build.get("requires")
            )
            if not build.get("requires"):
                errors.append(f"{prefix}: build-system.requires must not be empty")
            backend = build.get("build-backend")
            if backend is not None and not isinstance(backend, str):
                errors.append(f"{prefix}: build-system.build-backend must be a string")

        project = data.get("project")
        if not isinstance(project, dict):
            errors.append(f"{prefix}: missing [project] table")
            continue
        if not isinstance(project.get("name"), str) or not project["name"]:
            errors.append(f"{prefix}: project.name must be a non-empty string")
        dynamic = project.get("dynamic", [])
        if not isinstance(dynamic, list) or not all(
            isinstance(item, str) for item in dynamic
        ):
            errors.append(f"{prefix}: project.dynamic must be a list of strings")
            dynamic = []
        if not isinstance(project.get("version"), str) and "version" not in dynamic:
            errors.append(
                f"{prefix}: project.version missing and not listed in project.dynamic"
            )
        requires_python = project.get("requires-python")
        if requires_python is not None and (
            not isinstance(requires_python, str)
            or not SPECIFIER_SET_RE.match(requires_python)
        ):
            errors.append(
                f"{prefix}: project.requires-python is not a valid "
                f"version specifier: {requires_python!r}"
            )
        if "dependencies" in project:
            _check_requirement_list(
                errors, f"{prefix}: project.dependencies", project["dependencies"]
            )
        optional = project.get("optional-dependencies", {})
        if not isinstance(optional, dict):
            errors.append(f"{prefix}: project.optional-dependencies must be a table")
        else:
            for extra, deps in optional.items():
                _check_requirement_list(
                    errors,
                    f"{prefix}: project.optional-dependencies.{extra}",
                    deps,
                )
        scripts = project.get("scripts", {})
        if not isinstance(scripts, dict):
            errors.append(f"{prefix}: project.scripts must be a table")
        else:
            for script, target in scripts.items():
                if not isinstance(target, str) or not ENTRY_POINT_RE.match(target):
                    errors.append(
                        f"{prefix}: project.scripts.{script} is not a "
                        f"'module:callable' entry point: {target!r}"
                    )
        readme = project.get("readme")
        if isinstance(readme, dict) and isinstance(readme.get("file"), str):
            readme_path = Path(name).parent / readme["file"]
            if not readme_path.is_file():
                errors.append(f"{prefix}: project.readme file not found: {readme['file']}")
    return errors


#: Package roots: every directory below one that holds .py files must be a
#: regular package. setuptools' packages.find skips directories without an
#: __init__.py, so their modules import from a checkout but are missing from
#: the installed wheel (g4f/Provider/extra once shipped as "__ini__.py").
PACKAGE_ROOTS = ("g4f", "tools", "projects/remote-desktop/remote_desktop")


def check_packages(files: list[str]) -> list[str]:
    errors = []
    dirs = set()
    for name in files:
        path = Path(name)
        if path.suffix != ".py":
            continue
        for root in PACKAGE_ROOTS:
            root_path = Path(root)
            if path == root_path or root_path in path.parents:
                parent = path.parent
                while parent != root_path.parent:
                    dirs.add(parent)
                    parent = parent.parent
                break
    for directory in sorted(dirs):
        if not (directory / "__init__.py").is_file():
            errors.append(f"{directory}: missing __init__.py (package would be left out of the wheel)")
    return errors


CHECKS = {
    "pyproject": (check_pyproject, ("*pyproject.toml",)),
    "packages": (check_packages, ("*.py",)),
    "python": (check_python, ("*.py",)),
    "json": (check_json, ("*.json",)),
}


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in CHECKS:
        print(__doc__, file=sys.stderr)
        return 2
    check, patterns = CHECKS[argv[1]]
    files = argv[2:] or tracked_files(*patterns)
    errors = check(files)
    for error in errors:
        print(f"ERROR {error}")
    print(f"{argv[1]}: checked {len(files)} file(s), {len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
