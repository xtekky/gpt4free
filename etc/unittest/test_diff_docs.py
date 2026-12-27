"""diff_docs tool: diff filtering, prompt shape, g4f call (faked)."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "diff_docs", ROOT / "etc" / "tool" / "diff_docs.py")
diff_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diff_docs)

DIFF = """diff --git a/g4f/cli.py b/g4f/cli.py
--- a/g4f/cli.py
+++ b/g4f/cli.py
@@ -1 +1,2 @@
+    parser.add_argument("--new-flag")
diff --git a/package-lock.json b/package-lock.json
--- a/package-lock.json
+++ b/package-lock.json
@@ -1 +1 @@
-{}
+{"x": 1}
diff --git a/logo.png b/logo.png
Binary files a/logo.png and b/logo.png differ
"""


class TestDiffDocs(unittest.TestCase):
    def test_filter_drops_binary_and_lockfiles(self):
        # package-lock.json has no .lock suffix; png is binary+skipped.
        filtered = diff_docs.filter_diff(DIFF)
        self.assertIn("--new-flag", filtered)
        self.assertNotIn("logo.png", filtered)

    def test_filter_truncates(self):
        big = "diff --git a/x.py b/x.py\n" + "+" + "x" * 5000 + "\n"
        self.assertIn("[diff truncated]", diff_docs.filter_diff(big, max_chars=100))

    def test_prompt_has_system_rules_and_diff(self):
        messages = diff_docs.build_prompt(DIFF, "# Title")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("No README update needed.", messages[0]["content"])
        self.assertIn("--new-flag", messages[1]["content"])
        self.assertIn("# Title", messages[1]["content"])

    def test_suggest_uses_model_auto(self):
        calls = {}

        class FakeCompletions:
            def create(self, model, messages):
                calls["model"] = model
                calls["messages"] = messages
                msg = SimpleNamespace(content="No README update needed.")
                return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        self.assertEqual(diff_docs.suggest(DIFF, client=client),
                         "No README update needed.")
        self.assertEqual(calls["model"], "auto")

    def test_suggest_empty_diff_skips_call(self):
        self.assertEqual(diff_docs.suggest("", client=None),
                         "No README update needed.")

    def test_workflow_yaml_shape(self):
        text = (ROOT / ".github" / "workflows" / "diff-docs.yml").read_text()
        self.assertIn("pull_request:", text)
        self.assertIn("pull-requests: write", text)
        self.assertIn("etc/tool/diff_docs.py", text)
        # No duplicate top-level keys (GitHub rejects those at startup).
        keys = [line.split(":")[0] for line in text.splitlines()
                if line and not line[0].isspace() and ":" in line]
        self.assertEqual(len(keys), len(set(keys)), keys)


if __name__ == "__main__":
    unittest.main()
