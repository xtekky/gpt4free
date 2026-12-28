from __future__ import annotations

import contextlib
import io
import os
import socket
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import g4f.cli as cli_mod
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


class TestWindowsDefault(unittest.TestCase):
    def run_main(self, platform, *argv):
        """Runs main(); returns the API args, the opened ports and the output."""
        calls = []
        out = io.StringIO()
        with patch.object(cli_mod.sys, "platform", platform), patch.object(
            cli_mod.sys, "argv", ["g4f", *argv]
        ), patch.object(
            cli_mod, "open_browser_when_ready", side_effect=lambda port: calls.append(port)
        ), patch.object(cli_mod, "run_api_args") as run, contextlib.redirect_stdout(out):
            cli_mod.main()
        return run.call_args.args[0], calls, out.getvalue()

    def test_windows_without_arguments(self):
        args, opened, out = self.run_main("win32")
        self.assertEqual((args.port, args.debug), ("8080", True))
        self.assertEqual(opened, [8080])
        self.assertIn("--no-gui", out)

    def test_other_starts_are_unchanged(self):
        for platform, argv in (("linux", ()), ("win32", ("api",)), ("win32", ("--no-gui",))):
            with self.subTest(platform=platform, argv=argv):
                args, opened, out = self.run_main(platform, *argv)
                self.assertEqual((args.port, args.debug), (None, False))
                self.assertEqual((opened, out), ([], ""))

    def test_browser_opens_once_the_server_listens(self):
        with socket.socket() as server, patch.object(cli_mod.webbrowser, "open") as opened:
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
            thread = cli_mod.open_browser_when_ready(port, timeout=10)
            opened.assert_not_called()
            server.listen()
            thread.join(10)
            opened.assert_called_once_with(f"http://127.0.0.1:{port}/chat/")
            # Now the port is taken: do not open somebody else's server.
            self.assertIsNone(cli_mod.open_browser_when_ready(port))


if __name__ == "__main__":
    unittest.main()
