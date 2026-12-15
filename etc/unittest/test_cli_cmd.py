"""`g4f cmd`: describe the expected result, a local AI runs an executable.

The model is faked here; a real own-local-model (GPT4All) run needs the
gpt4all package plus a downloaded GGUF model and is not covered.
"""
from __future__ import annotations

import io
import os
import tempfile
import unittest

from g4f.cli.cmd import extract_command, get_cmd_parser, run_cmd_args

__all__ = ["TestExtractCommand", "TestCmdFlow"]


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


if __name__ == "__main__":
    unittest.main()
