"""Every ``test_*.py`` file here must be collected by CI.

CI does not discover test files by glob: ``etc/unittest/run.py``
collects exactly the modules imported by ``etc/unittest/__main__.py``
(and skips the ones whose optional dependencies are missing). A test
file that is never imported there therefore never runs in CI, however
green it is locally -- which is how the #3653 secret-binding, #3654
/api/logs and HAR log-guard regression tests sat uncollected. This
guard fails when a ``test_*.py`` file is missing from ``__main__.py``
so the next one cannot slip through the same way.
"""

from __future__ import annotations

import ast
import unittest
from collections import Counter
from pathlib import Path

UNITTEST_DIR = Path(__file__).resolve().parent


def registered_modules(main_text: str) -> list[str]:
    """Module names imported by ``__main__.py``, in order.

    Mirrors ``etc/unittest/run.py``: top-level relative imports, plus
    the ones inside top-level ``try`` blocks (the optional-dependency
    registrations). Commented-out imports do not count.
    """
    modules: list[str] = []
    for node in ast.parse(main_text).body:
        nodes = node.body if isinstance(node, ast.Try) else [node]
        for child in nodes:
            if isinstance(child, ast.ImportFrom) and child.level == 1 and child.module:
                modules.append(child.module)
    return modules


def unregistered_test_files(main_text: str, filenames: list[str]) -> list[str]:
    """``test_*.py`` filenames not registered in ``__main__.py``."""
    registered = set(registered_modules(main_text))
    return sorted(
        name
        for name in filenames
        if name.startswith("test_")
        and name.endswith(".py")
        and name[: -len(".py")] not in registered
    )


class TestCiCollection(unittest.TestCase):
    def test_every_test_file_is_registered(self):
        main_text = (UNITTEST_DIR / "__main__.py").read_text()
        filenames = [path.name for path in UNITTEST_DIR.glob("*.py")]
        self.assertEqual(unregistered_test_files(main_text, filenames), [])

    def test_no_duplicate_registrations(self):
        modules = registered_modules((UNITTEST_DIR / "__main__.py").read_text())
        duplicates = [name for name, count in Counter(modules).items() if count > 1]
        self.assertEqual(duplicates, [])

    def test_registered_modules_exist(self):
        modules = registered_modules((UNITTEST_DIR / "__main__.py").read_text())
        missing = [
            name for name in modules if not (UNITTEST_DIR / f"{name}.py").is_file()
        ]
        self.assertEqual(missing, [])

    def test_guard_detects_unregistered_file(self):
        # Negative case: a plain registration and a try/except
        # registration count; a commented-out one does not.
        main_text = (
            "from .test_plain import *\n"
            "try:\n"
            "    from .test_optional import *\n"
            "except ImportError:\n"
            "    pass\n"
            "# from .test_commented import *\n"
        )
        filenames = [
            "test_plain.py",
            "test_optional.py",
            "test_commented.py",
            "test_missing.py",
            "helpers.py",
        ]
        self.assertEqual(
            unregistered_test_files(main_text, filenames),
            ["test_commented.py", "test_missing.py"],
        )


if __name__ == "__main__":
    unittest.main()
