from __future__ import annotations

import unittest
import asyncio
import socket
from unittest.mock import MagicMock, patch
from g4f.errors import MissingRequirementsError

try:
    from g4f.gui.server.backend_api import Backend_Api

    has_requirements = True
except Exception:
    has_requirements = False
try:
    from g4f.tools.web_search import search

    has_search = True
except Exception:
    has_search = False
try:
    from ddgs.exceptions import DDGSException
except ImportError:

    class DDGSException(Exception):
        pass


class TestProviderLoaderCache(unittest.TestCase):
    """The provider list is imported once and reused across GUI requests."""

    def setUp(self):
        from g4f.Provider import ProviderLoader

        self.loader = ProviderLoader
        self._saved_cache = ProviderLoader._providers_cache
        self._saved_key = ProviderLoader._providers_cache_key
        self._saved_ignored = list(ProviderLoader.ignored)
        ProviderLoader._providers_cache = None
        ProviderLoader._providers_cache_key = None
        ProviderLoader.ignored = []

    def tearDown(self):
        ProviderLoader = self.loader
        ProviderLoader._providers_cache = self._saved_cache
        ProviderLoader._providers_cache_key = self._saved_key
        ProviderLoader.ignored = self._saved_ignored

    def test_all_caches_provider_list(self):
        with patch.object(
            self.loader, "from_name", side_effect=lambda name: name
        ) as from_name:
            first = self.loader.all()
            second = self.loader.all()
            expected = len(self.loader.names)
            self.assertEqual(from_name.call_count, expected)
            self.assertIs(first, second)

    def test_all_invalidates_when_ignored_changes(self):
        with patch.object(
            self.loader, "from_name", side_effect=lambda name: name
        ) as from_name:
            self.loader.all()
            first_count = from_name.call_count
            self.loader.ignored = [self.loader.names[0]]
            providers = self.loader.all()
            self.assertEqual(from_name.call_count, first_count * 2 - 1)
            self.assertNotIn(self.loader.names[0], providers)


class TestCorsProxy(unittest.TestCase):
    def setUp(self):
        if not has_requirements:
            self.skipTest("gui is not installed")
        from flask import Flask

        app = Flask(__name__)
        app.testing = True
        app.url_map.merge_slashes = False
        with patch("g4f.gui.server.backend_api.has_crypto", False), patch(
            "g4f.gui.server.backend_api._get_webmcp_server"
        ):
            Backend_Api(app)
        self.client = app.test_client()

    @patch("g4f.gui.server.backend_api.requests.request")
    @patch("g4f.gui.server.backend_api._is_safe_url", return_value=True)
    def test_allowed_hosts_are_forwarded(self, safe_url, upstream):
        upstream.return_value.headers = {"Content-Type": "application/json"}
        upstream.return_value.status_code = 200
        for host in ("api.kilo.ai", "api.openai.com", "generativelanguage.googleapis.com"):
            with self.subTest(host=host):
                upstream.return_value.iter_content.return_value = iter([b'{"ok":true}'])
                response = self.client.post(
                    f"/api/https://{host}/v1/chat?stream=true", json={"model": "test"}
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json, {"ok": True})
                safe_url.assert_called_with(f"https://{host}/v1/chat")
                self.assertEqual(upstream.call_args.args[:2], (
                    "POST", f"https://{host}/v1/chat?stream=true"
                ))
                self.assertFalse(upstream.call_args.kwargs["allow_redirects"])

    @patch("g4f.gui.server.backend_api.requests.request")
    @patch("g4f.gui.server.backend_api._is_safe_url", return_value=True)
    def test_unrelated_hosts_are_rejected(self, safe_url, upstream):
        for host in ("kilo.ai", "api.kilo.ai.example.com", "notapi.kilo.ai"):
            with self.subTest(host=host):
                response = self.client.get(f"/api/https://{host}/v1")
                self.assertEqual(response.status_code, 400)
        safe_url.assert_not_called()
        upstream.assert_not_called()

    @patch("g4f.gui.server.backend_api.requests.request")
    @patch("g4f.gui.server.backend_api._is_safe_url", return_value=False)
    def test_allowed_host_still_requires_safe_url(self, safe_url, upstream):
        response = self.client.get("/api/https://api.kilo.ai/v1")
        self.assertEqual(response.status_code, 400)
        safe_url.assert_called_once_with("https://api.kilo.ai/v1")
        upstream.assert_not_called()


class TestBackendApi(unittest.TestCase):
    def setUp(self):
        if not has_requirements:
            self.skipTest("gui is not installed")
        self.app = MagicMock()
        self.api = Backend_Api(self.app)

    def test_version(self):
        response = self.api.get_version()
        self.assertIn("version", response)
        self.assertIn("latest_version", response)

    # A rebuilt list (it depends on the installed extras) would otherwise
    # overwrite the packaged g4f/providers.json.
    @patch("g4f.gui.server.api.Api._write_providers_cache", new=MagicMock(return_value=False))
    def test_get_providers(self):
        response = self.api.get_providers()
        self.assertIsInstance(response, list)
        self.assertTrue(len(response) > 0)

    @patch("g4f.image.socket.getaddrinfo")
    def test_is_safe_url_with_backslash_confusion(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))
        ]
        from g4f.gui.server.backend_api import _is_safe_url

        self.assertFalse(_is_safe_url("http://127.0.0.1:6666\\@www.baidu.com"))

    @patch("g4f.image.socket.getaddrinfo")
    def test_is_safe_url_blocks_private(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))
        ]
        from g4f.gui.server.backend_api import _is_safe_url

        self.assertFalse(_is_safe_url("http://127.0.0.1"))

    @patch("g4f.image.socket.getaddrinfo")
    def test_is_safe_url_allows_public(self, mock_getaddrinfo):
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", 0))
        ]
        from g4f.gui.server.backend_api import _is_safe_url

        self.assertTrue(_is_safe_url("http://example.com"))

    def test_search(self):
        if not has_search:
            self.skipTest("import error")
            return
        try:
            result = asyncio.run(search("Hello"))
        except DDGSException as e:
            self.skipTest(e)
        except MissingRequirementsError:
            self.skipTest("search is not installed")
        self.assertGreater(len(result), 0)
