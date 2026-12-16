from __future__ import annotations

import asyncio
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import g4f.requests as requests_module
from g4f.errors import MissingRequirementsError

__all__ = ["TestLazyImports"]


class TestLazyImports(unittest.TestCase):
    """``import g4f`` must not load the heavy optional backends.

    It used to drag in aiohttp, curl_cffi, the CDP browser stack and
    the MCP server (via ``g4f.requests``' eager imports and the client
    factory's provider-template import) before any user code ran.
    """

    def test_import_g4f_loads_no_heavy_backends(self) -> None:
        code = (
            "import sys\n"
            "import g4f\n"
            "heavy = [m for m in ('aiohttp', 'curl_cffi', 'g4f.mcp',"
            " 'g4f.requests.cdp', 'g4f.requests.cdp_browser', 'webview')"
            " if m in sys.modules]\n"
            "assert not heavy, f'heavy modules loaded on import g4f: {heavy}'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_requests_names_resolve_on_demand(self) -> None:
        self.assertIsInstance(requests_module.has_curl_cffi, bool)
        self.assertIsInstance(requests_module.has_cdp, bool)
        self.assertTrue(callable(requests_module.StreamSession))
        self.assertTrue(callable(requests_module.raise_for_status))
        self.assertIn("accept", requests_module.DEFAULT_HEADERS)
        self.assertIs(requests_module.Browser, requests_module.CDPBrowser)
        self.assertIn("StreamSession", dir(requests_module))
        with self.assertRaises(AttributeError):
            requests_module.no_such_attribute  # type: ignore[attr-defined]

    def test_patched_has_cdp_is_honoured(self) -> None:
        with patch.object(requests_module, "has_cdp", False):
            with self.assertRaises(MissingRequirementsError):
                asyncio.run(requests_module.get_nodriver())

    def test_cookie_helpers_still_work(self) -> None:
        params = requests_module.get_cookie_params_from_dict(
            {"session": "abc"}, url="https://example.com"
        )
        self.assertEqual(len(params), 1)
        self.assertEqual(params[0].name, "session")

    def test_factory_lazy_names(self) -> None:
        import requests

        import g4f.client.factory as factory
        from g4f import create_custom_provider

        self.assertIs(factory.requests, requests)
        provider = create_custom_provider(
            base_url="https://example.com/v1", name="LazyImportTest"
        )
        self.assertEqual(provider.base_url, "https://example.com/v1")
        self.assertTrue(issubclass(provider, factory.OpenaiTemplate))


if __name__ == "__main__":
    unittest.main()
