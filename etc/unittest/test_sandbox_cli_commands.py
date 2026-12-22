"""sandbox-cli runs unknown commands and knows Claude Code as `claude`."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


CLI = Path(__file__).resolve().parents[2] / "bin" / "sandbox-cli"


class TestSandboxCliCommands(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        (self.dir / "home").mkdir()
        (self.dir / "system-bin").mkdir()
        self.env = os.environ.copy()
        self.env.update({
            "PATH": f"{self.bin}:{self.env['PATH']}",
            "HOME": str(self.dir / "home"),
            "SANDBOX_SYSTEM_BIN_DIR": str(self.dir / "system-bin"),
            "G4F_SANDBOX_ENV": str(self.dir / "settings.env"),
        })
        self.env.pop("G4F_PROXY", None)

    def tearDown(self):
        self._tmp.cleanup()

    def fake(self, name: str) -> None:
        path = self.bin / name
        path.write_text(f'#!/bin/sh\nprintf "{name}: %s\\n" "$*"\n', encoding="utf-8")
        path.chmod(0o755)

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(CLI), *args], env=self.env, capture_output=True,
            text=True, timeout=10, stdin=subprocess.DEVNULL,
        )

    def test_unknown_command_runs_as_is(self):
        self.fake("my-tool")
        result = self.run_cli("my-tool", "--flag", "value")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "my-tool: --flag value\n")

    def test_missing_command_fails(self):
        result = self.run_cli("no-such-command-g4f")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown tool or command", result.stderr)

    def test_install_does_not_run_unknown_command(self):
        self.fake("my-tool")
        result = self.run_cli("install", "my-tool")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("my-tool:", result.stdout)

    def test_claude_and_claude_code_launch_claude(self):
        self.fake("claude")
        for name in ("claude", "claude-code"):
            with self.subTest(name=name):
                result = self.run_cli(name, "--version")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "claude: --version\n")

    def test_harness_lists_claude_and_keeps_claude_code_model(self):
        (self.dir / "settings.env").write_text(
            "HARNESS_CLAUDE_CODE=Pollinations:openai\n", encoding="utf-8")
        result = self.run_cli("harness", "list")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = {line.split()[0]: line for line in result.stdout.splitlines() if line.strip()}
        self.assertIn("claude", lines)
        self.assertNotIn("claude-code", lines)
        self.assertIn("Pollinations:openai", lines["claude"])

    def test_list_shows_claude(self):
        result = self.run_cli("list")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"\n  claude +Anthropic Claude Code")


if __name__ == "__main__":
    unittest.main()
