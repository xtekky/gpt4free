"""`g4f cmd`: describe the expected result, a local AI runs an executable.

The model is faked here; a real own-local-model (GPT4All) run needs the
gpt4all package plus a downloaded GGUF model and is not covered.
"""
from __future__ import annotations

import io
import os
import tempfile
import unittest

from g4f.cli.cmd import (
    DEFAULT_MODEL,
    extract_command,
    get_cmd_parser,
    resolve_cmd_model,
    run_cmd_args,
)
from g4f.locals.models import (
    format_models,
    get_model_name,
    migrate_models,
    resolve_model_name,
)

__all__ = [
    "TestExtractCommand",
    "TestCmdFlow",
    "TestLocalModelNames",
    "TestCmdDefaultModel",
]


class TestExtractCommand(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_command("ls -la"), "ls -la")

    def test_fenced_with_explanation(self):
        reply = "Here is the command:\n```bash\nls -la\n```\nThat lists files."
        self.assertEqual(extract_command(reply), "ls -la")

    def test_prompt_marker_and_label(self):
        self.assertEqual(extract_command("$ ls"), "ls")
        self.assertEqual(extract_command("Command: ls"), "ls")

    def test_empty(self):
        self.assertEqual(extract_command(""), "")
        self.assertEqual(extract_command("  \n "), "")


class TestCmdFlow(unittest.TestCase):
    def run_cmd(self, argv, replies, answers=()):
        args = get_cmd_parser().parse_args(argv)
        prompts = []
        answers = iter(answers)

        def ask_model(messages):
            prompts.append(messages)
            return replies[len(prompts) - 1]

        def input_fn(prompt):
            return next(answers)

        out = io.StringIO()
        code = run_cmd_args(args, ask_model=ask_model, input_fn=input_fn, out=out)
        return code, out.getvalue(), prompts

    def test_show_directory_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "marker.txt"), "w").close()
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                code, out, prompts = self.run_cmd(
                    ["show", "directory"], ["ls"], answers=["y"]
                )
            finally:
                os.chdir(cwd)
        self.assertEqual(code, 0)
        self.assertIn("$ ls", out)
        self.assertIn("Expected result: show directory", prompts[0][1]["content"])

    def test_declined_does_not_execute(self):
        code, out, _ = self.run_cmd(["show directory"], ["echo should-not-run"], ["n"])
        self.assertEqual(code, 130)
        self.assertIn("Aborted.", out)

    def test_yes_skips_confirmation(self):
        code, _, _ = self.run_cmd(["--yes", "greet"], ["echo hello-from-cmd"])
        self.assertEqual(code, 0)

    def test_failure_retry_with_corrected_command(self):
        code, out, prompts = self.run_cmd(
            ["--yes", "greet"],
            ["false", "echo recovered"],
        )
        self.assertEqual(code, 0)
        self.assertIn("previous command failed", prompts[1][1]["content"])
        self.assertIn("false", prompts[1][1]["content"])

    def test_no_retry_passes_exit_code(self):
        code, _, prompts = self.run_cmd(["--yes", "--no-retry", "fail"], ["false"])
        self.assertNotEqual(code, 0)
        self.assertEqual(len(prompts), 1)

    def test_default_provider_is_own_local_model(self):
        args = get_cmd_parser().parse_args(["show directory"])
        if "G4F_CMD_PROVIDER" not in os.environ:
            self.assertEqual(args.provider, "Local")


CATALOG = [
    {"filename": "qwen2.5-coder-7b-instruct-q4_0.gguf", "ramrequired": "8"},
    {"filename": "Llama-3.2-3B-Instruct-Q4_0.gguf", "ramrequired": "4"},
    {"filename": "Llama-3.2-1B-Instruct-Q4_0.gguf", "ramrequired": "2"},
]


class TestLocalModelNames(unittest.TestCase):
    def test_dotted_names_keep_full_name(self):
        self.assertEqual(
            get_model_name("qwen2.5-coder-7b-instruct-q4_0.gguf"),
            "qwen2.5-coder-7b-instruct-q4_0",
        )
        self.assertEqual(
            get_model_name("Llama-3.2-3B-Instruct-Q4_0.gguf"),
            "Llama-3.2-3B-Instruct-Q4_0",
        )

    def test_no_collision_3b_vs_1b(self):
        models = format_models(CATALOG)
        self.assertEqual(len(models), 3)
        self.assertIn("Llama-3.2-3B-Instruct-Q4_0", models)
        self.assertIn("Llama-3.2-1B-Instruct-Q4_0", models)
        self.assertEqual(
            models["Llama-3.2-1B-Instruct-Q4_0"]["path"],
            "Llama-3.2-1B-Instruct-Q4_0.gguf",
        )

    def test_legacy_cache_migrates(self):
        legacy = {
            "qwen2": {"path": "qwen2.5-coder-7b-instruct-q4_0.gguf", "ram": "8"},
            "Llama-3": {"path": "Llama-3.2-3B-Instruct-Q4_0.gguf", "ram": "4"},
        }
        migrated, changed = migrate_models(legacy)
        self.assertTrue(changed)
        self.assertEqual(
            set(migrated),
            {"qwen2.5-coder-7b-instruct-q4_0", "Llama-3.2-3B-Instruct-Q4_0"},
        )
        # Migrating an already-current cache is a no-op.
        again, changed = migrate_models(migrated)
        self.assertFalse(changed)
        self.assertEqual(again, migrated)

    def test_legacy_alias_resolves(self):
        models = format_models(CATALOG)
        self.assertEqual(
            resolve_model_name(models, "qwen2"),
            "qwen2.5-coder-7b-instruct-q4_0",
        )
        self.assertEqual(
            resolve_model_name(models, "llama-3.2-1b-instruct-q4_0"),
            "Llama-3.2-1B-Instruct-Q4_0",
        )
        self.assertIsNone(resolve_model_name(models, "no-such-model"))


class TestCmdDefaultModel(unittest.TestCase):
    def test_default_is_llama_3_2_3b(self):
        self.assertEqual(DEFAULT_MODEL, "Llama-3.2-3B-Instruct-Q4_0")
        model, note = resolve_cmd_model("Local", None, catalog=format_models(CATALOG))
        self.assertEqual(model, "Llama-3.2-3B-Instruct-Q4_0")
        self.assertIsNone(note)

    def test_explicit_model_and_other_provider_win(self):
        catalog = format_models(CATALOG)
        self.assertEqual(
            resolve_cmd_model("Local", "custom", catalog=catalog), ("custom", None)
        )
        self.assertEqual(resolve_cmd_model("Ollama", None, catalog=catalog), (None, None))

    def test_fallback_to_first_catalog_entry(self):
        catalog = format_models(CATALOG[:1])  # no Llama 3.2 3B
        model, note = resolve_cmd_model("Local", None, catalog=catalog)
        self.assertEqual(model, "qwen2.5-coder-7b-instruct-q4_0")
        self.assertIn("falling back", note)


if __name__ == "__main__":
    unittest.main()
