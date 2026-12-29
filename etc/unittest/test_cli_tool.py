"""g4f tool: the helper scripts of the project on the command line."""
from __future__ import annotations

import ast
import subprocess
import sys
import unittest

from g4f.cli import tool


def run(*args: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run([sys.executable, "-m", "g4f", "tool", *args], cwd=tool.ROOT,
                          capture_output=True, text=True, timeout=120)


class TestCliTool(unittest.TestCase):
    def test_every_listed_script_exists(self):
        for name in (*tool.TOOLS, *tool.PROJECT_TOOLS):
            ast.parse(tool._script(name).read_text(encoding="utf-8"))
            self.assertIn(f"  {name} ", tool.list_tools())

    def test_commit_gets_its_options(self):
        result = run("commit", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("usage: g4f tool commit", result.stdout)
        self.assertIn("--no-commit", result.stdout)

    def test_unknown_tool(self):
        result = run("nope")
        self.assertEqual(result.returncode, 2)
        self.assertIn("commit", result.stderr)


if __name__ == "__main__":
    unittest.main()
