"""Optional prompt-template addon (g4f[prompts]).

Listing/showing must work without jinja2 (minimum-requirements CI);
rendering tests skip when it is absent, and the missing-dependency
error is tested by hiding the module. No network.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from g4f.cli.prompt import get_prompt_parser, run_prompt_args
from g4f.prompt_templates import (
    PromptDependencyError,
    PromptTemplateError,
    get_template,
    is_available,
    list_templates,
    render_template,
    render_text,
)

__all__ = ["TestPromptTemplates", "TestPromptCli"]


class TestPromptTemplates(unittest.TestCase):
    def test_builtins_listed_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = [t.name for t in list_templates(Path(tmp))]
        self.assertEqual(names, sorted(names))
        for expected in ("summarize", "translate", "explain", "rewrite", "code-review", "brainstorm"):
            self.assertIn(expected, names)

    def test_user_template_overrides_builtin(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "summarize.md").write_text("Mine: {{ text }}", encoding="utf-8")
            Path(tmp, "standup.md.j2").write_text("Today: {{ today }}", encoding="utf-8")
            Path(tmp, "ignored.py").write_text("nope", encoding="utf-8")
            templates = {t.name: t for t in list_templates(Path(tmp))}
        self.assertEqual(templates["summarize"].text, "Mine: {{ text }}")
        self.assertIn("standup", templates)
        self.assertNotIn("ignored", templates)
        self.assertEqual(templates["standup"].variables, ("today",))

    def test_unknown_and_traversal_names_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PromptTemplateError):
                get_template("nope", Path(tmp))
            with self.assertRaises(PromptTemplateError):
                get_template("../secret", Path(tmp))

    @unittest.skipUnless(is_available(), "jinja2 (g4f[prompts]) not installed")
    def test_render_builtin_with_defaults(self):
        out = render_template("summarize", {"text": "Hello world."})
        self.assertIn("Hello world.", out)
        self.assertIn("English", out)

    @unittest.skipUnless(is_available(), "jinja2 (g4f[prompts]) not installed")
    def test_render_missing_variable_is_error(self):
        with self.assertRaises(PromptTemplateError):
            render_template("translate", {"text": "Hello"})

    @unittest.skipUnless(is_available(), "jinja2 (g4f[prompts]) not installed")
    def test_render_is_sandboxed(self):
        with self.assertRaises(PromptTemplateError):
            render_text("{{ ''.__class__.__mro__ }}", {})

    def test_render_without_jinja2_gives_install_hint(self):
        with patch.dict(sys.modules, {"jinja2": None, "jinja2.sandbox": None}):
            with self.assertRaises(PromptDependencyError) as ctx:
                render_text("Hi {{ name }}", {"name": "x"})
        self.assertIn('g4f[prompts]', str(ctx.exception))


class TestPromptCli(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = run_prompt_args(get_prompt_parser().parse_args(argv))
        return code, out.getvalue(), err.getvalue()

    def test_list_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_cli(["list", "--json", "--dir", tmp])
        self.assertEqual(code, 0)
        names = [item["name"] for item in json.loads(out)]
        self.assertIn("summarize", names)

    def test_show_unknown_returns_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = self.run_cli(["show", "nope", "--dir", tmp])
        self.assertEqual(code, 1)
        self.assertIn("Unknown template", err)

    @unittest.skipUnless(is_available(), "jinja2 (g4f[prompts]) not installed")
    def test_render_var_and_var_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            var_file = Path(tmp, "vars.json")
            var_file.write_text(json.dumps({"topic": "DNS", "level": "beginner"}), encoding="utf-8")
            code, out, _ = self.run_cli(
                ["render", "explain", "--dir", tmp, "--var-file", str(var_file), "--var", "level=expert"]
            )
        self.assertEqual(code, 0)
        self.assertIn("DNS", out)
        self.assertIn("expert", out)

    def test_render_bad_var_returns_1(self):
        code, _, err = self.run_cli(["render", "explain", "--var", "noequals"])
        self.assertEqual(code, 1)
        self.assertIn("KEY=VALUE", err)
