"""OpenCode keeps its own tools when it uses g4f models (g4f harness opencode)."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

from g4f import harness as H


class TestOpenCodeHarness(unittest.TestCase):
    def test_only_the_provider_is_configured(self):
        plan = H.build_plan(H.get_harness("opencode"), "http://localhost:1337", api_key="key")
        config = json.loads(plan.files["opencode.json"])
        self.assertEqual(json.loads(plan.env["OPENCODE_CONFIG_CONTENT"]), config)
        self.assertEqual(set(config), {"$schema", "provider", "model"})
        self.assertEqual(config["model"], "g4f/auto")
        self.assertEqual(config["provider"]["g4f"]["options"]["apiKey"], "key")
        self.assertIs(config["provider"]["g4f"]["models"]["auto"]["tool_call"], True)

    def test_there_is_no_tools_option(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            H.parse_harness_args(["opencode", "--tools", "g4f"])


if __name__ == "__main__":
    unittest.main()
