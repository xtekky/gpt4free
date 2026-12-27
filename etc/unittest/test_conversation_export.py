"""Optional conversation-export / usage-stats addon (g4f[export]).

Standard-library paths must work without rich (minimum-requirements
CI); the rich format skips when absent and its missing-dependency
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

from g4f.cli.export import (
    get_export_parser,
    get_stats_parser,
    run_export_args,
    run_stats_args,
)
from g4f.conversation_export import (
    ExportDependencyError,
    ExportError,
    export_records,
    format_stats_rich,
    format_stats_text,
    is_available,
    load_records,
    usage_stats,
)

__all__ = ["TestConversationExport", "TestExportCli"]

RECORDS = [
    {
        "id": "1",
        "created": 1766880000,
        "provider": "PollinationsAI",
        "model": "openai",
        "messages": [{"role": "user", "content": "Hi <script>alert(1)</script>"}],
        "response": {"role": "assistant", "content": "Hello!", "reasoning_content": "thinking"},
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "duration": 1.5,
    },
    {
        "id": "2",
        "created": 1766883600,
        "provider": "PollinationsAI",
        "model": "openai",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Pic?"}, {"type": "image_url", "image_url": {"url": "x"}}]}],
        "response": {"role": "assistant", "content": ""},
        "error": {"type": "RuntimeError", "message": "boom"},
        "usage": {"input_tokens": 3, "output_tokens": 0},
        "duration": 0.5,
    },
]


def write_jsonl(directory):
    path = Path(directory, "2026-12-27.jsonl")
    lines = [json.dumps(r) for r in RECORDS] + ["not json", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class TestConversationExport(unittest.TestCase):
    def test_load_jsonl_skips_bad_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = load_records([write_jsonl(tmp)])
        self.assertEqual(len(result.records), 2)
        self.assertEqual(result.skipped, 1)

    def test_load_plain_conversation_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "chat.json")
            path.write_text(json.dumps([{"role": "user", "content": "hey"}]), encoding="utf-8")
            result = load_records([path])
        self.assertEqual(result.records[0]["messages"][0]["content"], "hey")

    def test_load_missing_input_raises(self):
        with self.assertRaises(ExportError):
            load_records([Path("/nonexistent/nope.jsonl")])

    def test_export_markdown_and_reasoning_flag(self):
        md = export_records(RECORDS, format="md")
        self.assertIn("## user", md)
        self.assertIn("Hello!", md)
        self.assertIn("[reasoning]", md)
        self.assertIn("[image]", md)
        self.assertNotIn("[reasoning]", export_records(RECORDS, format="md", include_reasoning=False))

    def test_export_html_escapes_content(self):
        html = export_records(RECORDS, format="html")
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_export_json_and_txt_and_bad_format(self):
        data = json.loads(export_records(RECORDS, format="json"))
        self.assertEqual(data[0]["messages"][-1]["content"].split("\n")[0], "Hello!")
        self.assertIn("assistant:", export_records(RECORDS, format="txt"))
        with self.assertRaises(ExportError):
            export_records(RECORDS, format="pdf")
        with self.assertRaises(ExportError):
            export_records([], format="md")

    def test_usage_stats(self):
        stats = usage_stats(RECORDS)
        self.assertEqual(stats["requests"], 2)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["tokens"], {"prompt": 13, "completion": 5, "total": 18, "records_with_usage": 2})
        self.assertEqual(stats["by_provider"]["PollinationsAI"]["requests"], 2)
        self.assertEqual(stats["duration_seconds"]["average"], 1.0)
        self.assertIn("Requests: 2", format_stats_text(stats))

    @unittest.skipUnless(is_available(), "rich (g4f[export]) not installed")
    def test_stats_rich(self):
        self.assertIn("PollinationsAI", format_stats_rich(usage_stats(RECORDS)))

    def test_stats_rich_without_rich_gives_install_hint(self):
        with patch.dict(sys.modules, {"rich": None, "rich.console": None, "rich.table": None}):
            with self.assertRaises(ExportDependencyError) as ctx:
                format_stats_rich(usage_stats(RECORDS))
        self.assertIn("g4f[export]", str(ctx.exception))


class TestExportCli(unittest.TestCase):
    def run_cli(self, runner, parser, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = runner(parser().parse_args(argv))
        return code, out.getvalue(), err.getvalue()

    def test_export_and_stats_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(write_jsonl(tmp))
            code, out, err = self.run_cli(run_export_args, get_export_parser, [path, "--format", "md"])
            self.assertEqual(code, 0)
            self.assertIn("Hello!", out)
            self.assertIn("skipped 1", err)
            code, out, _ = self.run_cli(run_stats_args, get_stats_parser, [path, "--format", "json"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["requests"], 2)

    def test_cli_no_records_returns_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp, "empty.jsonl")
            empty.write_text("", encoding="utf-8")
            code, _, err = self.run_cli(run_stats_args, get_stats_parser, [str(empty)])
        self.assertEqual(code, 1)
        self.assertIn("opt-in", err)
