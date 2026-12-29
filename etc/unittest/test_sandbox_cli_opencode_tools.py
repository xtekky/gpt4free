"""sandbox-cli registers g4f in OpenCode, which keeps its own tools (configure_opencode_g4f)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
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
FUNCTIONS = "have() { command -v \"$1\" >/dev/null 2>&1; }\nlog() { printf '==> %s\\n' \"$*\" >&2; }\n" + extract("configure_opencode_g4f")


@unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
class TestOpenCodeTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name)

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

    def test_only_the_provider_is_added(self):
        config = self.run_configure()
        self.assertEqual(set(config), {"$schema", "provider"})
        self.assertEqual(config["provider"]["g4f"]["options"],
                         {"baseURL": "http://localhost:1337/v1", "apiKey": "key"})

    def test_own_config_is_kept(self):
        mine = {"permissions": [{"action": "shell", "resource": "*", "effect": "allow"}],
                "mcp": {"servers": {"x": {"type": "local"}}}, "model": "x/y"}
        config = self.run_configure(json.dumps(mine))
        for key, value in mine.items():
            self.assertEqual(config[key], value)

    def test_a_chosen_model_becomes_the_default(self):
        config = self.run_configure(env={"SANDBOX_MODEL_SET": "1", "G4F_PROVIDER_MODEL": "P:m"})
        self.assertEqual(config["model"], "g4f/P:m")


if __name__ == "__main__":
    unittest.main()
