"""Run the unit test suite in parallel.

    python -m etc.unittest.run            # all files, one worker per CPU
    python -m etc.unittest.run -k gemini  # extra arguments go to pytest
    python -m etc.unittest.run --list     # print the test files and exit

etc.unittest.__main__ defines the test set (a curated subset of
etc/unittest). This runner collects the modules it imports, drops those
whose optional dependencies are missing, and runs exactly those files with
pytest-xdist. ``--dist loadfile`` keeps each file's tests in one worker, so
module-level state and per-file setup stay intact while files run in
parallel. ``--import-mode=importlib`` is needed for the relative imports in
the test modules (etc/ is a namespace package without __init__).

Without pytest and pytest-xdist it falls back to the serial runner
(``python -m etc.unittest``). Install them with:

    pip install pytest pytest-xdist
"""

from __future__ import annotations

import ast
import importlib
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAIN = ROOT / "etc" / "unittest" / "__main__.py"


def test_modules() -> list[str]:
    """Module names imported by etc/unittest/__main__.py, in order."""
    tree = ast.parse(MAIN.read_text())
    modules: list[str] = []
    for node in tree.body:
        nodes = node.body if isinstance(node, ast.Try) else [node]
        for child in nodes:
            if isinstance(child, ast.ImportFrom) and child.level == 1 and child.module:
                modules.append(child.module)
    return modules


def test_files() -> list[str]:
    """Paths of the test modules that import in this environment."""
    import g4f.debug

    g4f.debug.version_check = False
    files: list[str] = []
    for module in test_modules():
        try:
            importlib.import_module(f"etc.unittest.{module}")
        except ImportError as error:
            print(f"Skipping {module}: {error}", file=sys.stderr)
            continue
        files.append(f"etc/unittest/{module}.py")
    return files


def has_xdist() -> bool:
    try:
        import pytest  # noqa: F401
        import xdist  # noqa: F401
    except ImportError:
        return False
    return True


def main(argv: list[str]) -> int:
    os.chdir(ROOT)
    if "--list" in argv:
        print("\n".join(test_files()))
        return 0
    if not has_xdist():
        print(
            "pytest-xdist is not installed; running serially. "
            "Install it for parallel runs: pip install pytest pytest-xdist",
            file=sys.stderr,
        )
        return subprocess.call([sys.executable, "-m", "etc.unittest"])
    command = [
        sys.executable, "-m", "pytest", *test_files(),
        "-n", os.environ.get("G4F_TEST_WORKERS", "auto"),
        "--dist", "loadfile", "--import-mode=importlib",
        "-q", "-p", "no:cacheprovider", *argv,
    ]
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
