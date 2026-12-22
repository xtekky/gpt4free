"""OpenCode's tools come from the g4f MCP server (g4f harness opencode --tools)."""
from __future__ import annotations

import json
import sys
import unittest
from unittest.mock import patch

from g4f import harness as H


def opencode_config(tools: str = "g4f", major=2, local_shell=False, remote_shell=False) -> dict:
    with patch.object(H, "_opencode_major_version", return_value=major), \
            patch.object(H, "_local_mcp_shell", return_value=local_shell), \
            patch.object(H, "_remote_mcp_shell", return_value=remote_shell):
        plan = H.build_plan(H.get_harness("opencode"), "http://localhost:1337", api_key="key", tools=tools)
    config = json.loads(plan.files["opencode.json"])
    assert json.loads(plan.env["OPENCODE_CONFIG_CONTENT"]) == config
    return config


def denied(config: dict) -> set:
    if "permissions" in config:
        return {rule["action"] for rule in config["permissions"] if rule["effect"] == "deny"}
    return {name for name, enabled in config.get("tools", {}).items() if not enabled}


class TestOpenCodeTools(unittest.TestCase):
    def test_local_mcp_replaces_file_search_and_web_tools(self):
        config = opencode_config()
        server = config["mcp"]["servers"]["g4f"]
        self.assertEqual(server["type"], "local")
        self.assertEqual(server["command"], [sys.executable, "-m", "g4f", "mcp"])
        self.assertEqual(server["environment"]["G4F_DIR"], "{env:PWD}", "tools work in the project")
        self.assertIs(server["codemode"], False, "MCP tools are called directly")
        self.assertEqual(denied(config), set(H.OPENCODE_REPLACED_TOOLS))
        self.assertEqual(config["model"], "g4f/auto")

    def test_host_keeps_the_opencode_shell(self):
        # Outside a sandbox the g4f MCP server has no shell_execute.
        self.assertFalse({"shell", "bash"} & denied(opencode_config(local_shell=False)))

    def test_sandbox_shell_replaces_the_opencode_shell(self):
        config = opencode_config(local_shell=True)
        self.assertTrue({"shell", "bash"} <= denied(config))
        # The shell is enabled by an explicit opt-in written into the
        # local stdio server's environment, never by container detection
        # inside the server itself (#3652).
        server = config["mcp"]["servers"]["g4f"]
        self.assertEqual(server["environment"]["G4F_MCP_SHELL"], "1")

    def test_sandbox_mode_uses_the_server_mcp(self):
        config = opencode_config("sandbox", remote_shell=True)
        server = config["mcp"]["servers"]["g4f"]
        self.assertEqual(server["type"], "remote")
        self.assertEqual(server["url"], "http://localhost:1337/mcp")
        self.assertEqual(server["headers"], {"Authorization": "Bearer key"})
        self.assertIs(server["oauth"], False)
        self.assertIn("shell", denied(config))
        # A server without shell_execute leaves the OpenCode shell in place.
        self.assertNotIn("shell", denied(opencode_config("sandbox", remote_shell=False)))

    def test_native_mode_changes_nothing(self):
        config = opencode_config("native")
        self.assertNotIn("mcp", config)
        self.assertNotIn("permissions", config)
        self.assertNotIn("tools", config)

    def test_opencode_1_config_shape(self):
        config = opencode_config(major=1, local_shell=True)
        self.assertEqual(config["mcp"]["g4f"]["enabled"], True)
        self.assertNotIn("codemode", config["mcp"]["g4f"])
        self.assertNotIn("permissions", config)
        self.assertEqual(config["tools"]["read"], False)
        self.assertEqual(config["tools"]["bash"], False)

    def test_unknown_version_uses_opencode_2(self):
        self.assertIn("servers", opencode_config(major=None)["mcp"])

    def test_cli_option(self):
        args = H.parse_harness_args(["opencode", "--tools", "sandbox", "--json"])
        self.assertEqual(args.tools, "sandbox")
        self.assertEqual(H.parse_harness_args(["opencode"]).tools, "g4f")
        with patch.dict("os.environ", {"G4F_HARNESS_TOOLS": "native"}):
            self.assertEqual(H.parse_harness_args(["opencode"]).tools, "native")

    def test_remote_shell_probe_is_quiet_when_unreachable(self):
        ctx = H.HarnessContext(server="http://127.0.0.1:9", provider=None, model=None, api_key="k")
        self.assertFalse(H._remote_mcp_shell(ctx))


if __name__ == "__main__":
    unittest.main()
