"""sandbox-cli gives OpenCode the g4f MCP server's tools (configure_opencode_g4f)."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "bin" / "sandbox-cli"


def extract(name: str) -> str:
    text = CLI.read_text(encoding="utf-8")
    start = text.index(f"\n{name}() {{") + 1
    return text[start:text.index("\n}\n", start) + 3]


# have() and log() are one-liners in the script.
FUNCTIONS = "have() { command -v \"$1\" >/dev/null 2>&1; }\nlog() { printf '==> %s\\n' \"$*\" >&2; }\n" + "\n".join(
    extract(name) for name in ("opencode_g4f_tools_config", "configure_opencode_g4f"))


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
class TestOpenCodeTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name)

    def stub_g4f(self, config: dict) -> None:
        """A g4f command whose `harness ... --json` returns this opencode.json."""
        plan = {"files": {"opencode.json": json.dumps(config)}}
        script = self.bin / "g4f"
        script.write_text(
            "#!/bin/sh\n"
            f"echo \"$@\" > {self.bin}/args\n"
            f"cat <<'EOF'\n{json.dumps(plan)}\nEOF\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)

    def run_configure(self, previous: str = "", env: dict = None, path: str = None) -> dict:
        script = FUNCTIONS + '\nconfigure_opencode_g4f\nprintf "%s" "$OPENCODE_CONFIG_CONTENT"\n'
        environment = {
            "PATH": path if path is not None else f"{self.bin}:{os.environ['PATH']}",
            "HOME": self.tmp.name,
            "G4F_API_BASE_URL": "http://localhost:1337/v1",
            "G4F_API_KEY": "key",
            "G4F_AUTO_MODEL": "auto",
            "G4F_PROVIDER_MODEL": "",
            "SANDBOX_MODEL_SET": "0",
            **({"OPENCODE_CONFIG_CONTENT": previous} if previous else {}),
            **(env or {}),
        }
        result = subprocess.run([shutil.which("bash"), "-c", script], capture_output=True, text=True,
                                env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_mcp_tools_replace_builtins(self):
        mcp = {"servers": {"g4f": {"type": "local", "command": ["g4f", "mcp"], "codemode": False}}}
        rules = [{"action": "read", "resource": "*", "effect": "deny"}]
        self.stub_g4f({"provider": {}, "model": "g4f/auto", "mcp": mcp, "permissions": rules})
        config = self.run_configure()
        self.assertEqual(config["mcp"], mcp)
        self.assertEqual(config["permissions"], rules)
        self.assertIn("g4f", config["provider"])
        args = (self.bin / "args").read_text().split()
        self.assertEqual(args[:4], ["harness", "opencode", "--tools", "g4f"])
        self.assertIn("http://localhost:1337", args, "the server root, without /v1")

    def test_user_rules_come_after_ours_and_still_win(self):
        rules = [{"action": "shell", "resource": "*", "effect": "deny"}]
        self.stub_g4f({"mcp": {"servers": {}}, "permissions": rules})
        mine = [{"action": "shell", "resource": "*", "effect": "allow"}]
        config = self.run_configure(json.dumps({"permissions": mine, "model": "x/y"}))
        self.assertEqual(config["permissions"], rules + mine)
        self.assertEqual(config["model"], "x/y")

    def test_native_mode_keeps_opencode_tools(self):
        self.stub_g4f({"mcp": {"servers": {"g4f": {}}}, "permissions": []})
        config = self.run_configure(env={"G4F_OPENCODE_TOOLS": "native"})
        self.assertNotIn("mcp", config)
        self.assertNotIn("permissions", config)
        self.assertFalse((self.bin / "args").exists())

    def test_without_g4f_opencode_still_starts(self):
        # No g4f command and no importable g4f: only the provider is set.
        jq = shutil.which("jq")
        (self.bin / "jq").symlink_to(jq)
        config = self.run_configure(path=str(self.bin))
        self.assertNotIn("mcp", config)
        self.assertIn("g4f", config["provider"])

    def test_real_harness_output(self):
        # The real `python3 -m g4f harness` from this checkout, in a sandbox.
        script = self.bin / "g4f"
        script.write_text(f"#!/bin/sh\nPYTHONPATH={ROOT} exec {sys.executable} -m g4f \"$@\"\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        # The real HOME keeps user site-packages importable (--json writes nothing).
        config = self.run_configure(env={"G4F_SANDBOX": "1", "G4F_MCP_SAFE_MODE": "0",
                                         "HOME": str(Path.home())})
        server = (config["mcp"].get("servers") or config["mcp"])["g4f"]
        self.assertEqual(server["command"][-2:], ["g4f", "mcp"])
        self.assertEqual(server["environment"]["G4F_DIR"], "{env:PWD}")
        denied = {rule["action"] for rule in config.get("permissions", [])} or {
            name for name, on in config.get("tools", {}).items() if not on}
        self.assertTrue({"read", "edit", "grep", "glob"} <= denied)
        self.assertTrue({"shell", "bash"} & denied, "the sandbox's MCP shell replaces OpenCode's")


if __name__ == "__main__":
    unittest.main()
