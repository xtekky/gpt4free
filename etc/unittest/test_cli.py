from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from g4f.cli import get_api_parser, run_api_args
from g4f.config import AppConfig
import g4f.cookies as cookies_mod

try:
    import fastapi  # noqa: F401
    import uvicorn  # noqa: F401

    has_api_deps = True
except ImportError:
    has_api_deps = False


@contextmanager
def _preserve_app_config():
    """run_api_args applies the CLI config to the global AppConfig (gui
    defaults to on); restore it so later tests in the same process do not
    inherit e.g. a GUI-mounted app."""
    saved = {
        name: value
        for name, value in vars(AppConfig).items()
        if not name.startswith("_")
        and not isinstance(value, (classmethod, staticmethod))
    }
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(AppConfig, name, value)


class TestCLI(unittest.TestCase):
    def test_api_parser_includes_cookies_dir(self):
        parser = get_api_parser(exit_on_error=False)
        args = parser.parse_args(["--cookies-dir", "/tmp/foo"])
        self.assertEqual(args.cookies_dir, "/tmp/foo")

    @unittest.skipUnless(has_api_deps, "uvicorn/fastapi not installed")
    def test_run_api_args_sets_cookies_dir(self):
        # create a temporary directory to simulate user input
        tmpdir = tempfile.mkdtemp()
        parser = get_api_parser(exit_on_error=False)
        # --disable-pa-auto-download: run_api_args would otherwise really
        # download PA providers from GitHub into the workspace (network +
        # filesystem side effect leaking out of this test).
        args = parser.parse_args(
            ["--cookies-dir", tmpdir, "--disable-pa-auto-download"]
        )

        called = {}

        # patch run_api so we don't actually start uvicorn
        with _preserve_app_config(), patch(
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

    @unittest.skipUnless(has_api_deps, "uvicorn/fastapi not installed")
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

        with _preserve_app_config(), patch("g4f.api.run_api"), patch.object(
            AppConfig, "g4f_api_key", None
        ), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("G4F_API_KEY", None)
            run_api_args(args)
            self.assertEqual(os.environ.get("G4F_API_KEY"), "reload-key")

    @unittest.skipUnless(has_api_deps, "uvicorn/fastapi not installed")
    def test_run_api_args_mcp_safe_mode(self):
        parser = get_api_parser(exit_on_error=False)
        self.assertIsNone(parser.parse_args([]).mcp_safe_mode)
        for value, expected, env in (("off", False, "0"), ("on", True, "1"), ("auto", None, None)):
            args = parser.parse_args(["--mcp-safe-mode", value, "--disable-pa-auto-download"])
            with _preserve_app_config(), patch("g4f.api.run_api"), patch.object(
                AppConfig, "mcp_safe_mode", None
            ), patch.dict(os.environ, {"G4F_MCP_SAFE_MODE": "x"}, clear=False):
                run_api_args(args)
                self.assertIs(AppConfig.mcp_safe_mode, expected)
                self.assertEqual(os.environ.get("G4F_MCP_SAFE_MODE"), env)

    @unittest.skipUnless(has_api_deps, "uvicorn/fastapi not installed")
    def test_api_mcp_server_respects_safe_mode(self):
        from g4f.api import Api
        from fastapi import FastAPI

        for demo, setting, expected in ((False, False, False), (False, True, True), (True, False, True)):
            with patch.object(AppConfig, "demo", demo), patch.object(AppConfig, "mcp_safe_mode", setting):
                api = Api(FastAPI())
                self.assertIs(api.get_mcp_server().safe_mode, expected)


if __name__ == "__main__":
    unittest.main()
