from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from g4f.cli import get_api_parser, run_api_args
from g4f.config import AppConfig
import g4f.cookies as cookies_mod


class TestCLI(unittest.TestCase):
    def test_api_parser_includes_cookies_dir(self):
        parser = get_api_parser(exit_on_error=False)
        args = parser.parse_args(["--cookies-dir", "/tmp/foo"])
        self.assertEqual(args.cookies_dir, "/tmp/foo")

    def test_run_api_args_sets_cookies_dir(self):
        # create a temporary directory to simulate user input
        tmpdir = tempfile.mkdtemp()
        parser = get_api_parser(exit_on_error=False)
        args = parser.parse_args(["--cookies-dir", tmpdir])

        called = {}

        # patch run_api so we don't actually start uvicorn
        with patch(
            "g4f.api.run_api",
            side_effect=lambda **kwargs: called.setdefault("ran", True),
        ), patch.object(
            cookies_mod,
            "set_cookies_dir",
            side_effect=lambda d: called.setdefault("dir", d),
        ):
            run_api_args(args)

        self.assertTrue(called.get("ran"), "run_api should have been called")
        self.assertEqual(
            called.get("dir"),
            tmpdir,
            "cookies directory should be passed to set_cookies_dir",
        )

    def test_run_api_args_exports_api_key_for_reload_and_workers(self):
        parser = get_api_parser(exit_on_error=False)
        args = parser.parse_args(
            [
                "--g4f-api-key",
                "reload-key",
                "--reload",
                "--disable-pa-auto-download",
            ]
        )

        with patch("g4f.api.run_api"), patch.object(
            AppConfig, "g4f_api_key", None
        ), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("G4F_API_KEY", None)
            run_api_args(args)
            self.assertEqual(os.environ.get("G4F_API_KEY"), "reload-key")


if __name__ == "__main__":
    unittest.main()
