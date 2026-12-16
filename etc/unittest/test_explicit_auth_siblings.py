"""Explicit auth for Grok, HailuoAI and HuggingChat must not launch a browser.

Sibling pattern of the DeepSeek explicit-auth fix, adapted per provider
because the credential shapes differ:

- Grok: cookie-only auth (``sso``/``sso_rw`` cookies authenticate the mgw
  WebSocket; there is no bearer <redacted>). Explicit cookies carrying ``sso``
  or an ``api_key``/``token`` taken as the ``sso`` cookie value go straight
  through. Cookies without ``sso`` still use the browser login.
- HailuoAI: a ``token`` header (localStorage ``_token``) plus a signed
  ``yy`` header over ``path_and_query``/``timestamp`` captured in the
  browser. An explicit ``token``/``api_key`` goes straight through; the
  signed query is synthesized like the browser callback does unless the
  caller supplies both ``path_and_query`` and ``timestamp``. Cookies alone
  cannot authenticate (the token is not a cookie), so they still use the
  browser login.
- HuggingChat: cookie-session auth, so explicit cookies alone are the
  credential and go straight through; ``api_key``/``token`` or an
  ``authorization`` header become a bearer header alongside them.

In all cases explicit credentials are per-request only: no browser, and
the persisted auth cache is neither read (a stale login must not shadow
them) nor written/reset (they must not leak into later requests, and a
rejection propagates instead of silently falling back to the browser).

All browser/session doubles here are fakes (labeled as such): no real
account, login, or network request is involved. The fake browser entry
points only record that they were called and hand back fake credentials,
which proves which auth path was taken.
"""
from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

from g4f.errors import MissingAuthError
from g4f.Provider.needs_auth.Grok import Grok
from g4f.Provider.needs_auth.hf.HuggingChat import HuggingChat
from g4f.Provider.needs_auth.mini_max.HailuoAI import HailuoAI
from g4f.providers.response import AuthResult, RequestLogin

HAILUO_MODULE = importlib.import_module(
    "g4f.Provider.needs_auth.mini_max.HailuoAI"
)
HUGGINGCHAT_MODULE = importlib.import_module(
    "g4f.Provider.needs_auth.hf.HuggingChat"
)
MESSAGES = [{"role": "user", "content": "hi"}]


def fake_create_authed(captured, error=None):
    """Fake create_authed: captures the AuthResult instead of networking."""

    async def _create_authed(cls, model, messages, auth_result, **kwargs):
        captured["auth_result"] = auth_result
        captured["kwargs"] = kwargs
        if error is not None:
            raise error
        yield "hello"

    return classmethod(_create_authed)


class ExplicitAuthSiblingsTestCase(unittest.IsolatedAsyncioTestCase):
    provider = None

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cookies_dir = patch(
            "g4f.providers.base_provider.get_cookies_dir",
            return_value=self.tmp.name,
        )
        self.cookies_dir.start()
        self.captured = {}

    def tearDown(self):
        self.cookies_dir.stop()
        self.tmp.cleanup()

    async def collect(self, error=None, **kwargs):
        with patch.object(
            self.provider, "create_authed", fake_create_authed(self.captured, error)
        ):
            return [
                chunk
                async for chunk in self.provider.create_async_generator(
                    "model", MESSAGES, **kwargs
                )
            ]

    def write_stale_cache(self, auth_result):
        cache_file = Path(self.provider.get_cache_file())
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(auth_result.get_dict()))
        return cache_file


class TestGrokExplicitAuth(ExplicitAuthSiblingsTestCase):
    provider = Grok

    def setUp(self):
        super().setUp()
        # Fake browser: records launches, returns fake login cookies.
        self.browser_auth = AsyncMock(
            return_value=AuthResult(
                headers={"referer": "https://grok.com/"},
                cookies={"sso": "browser-sso", "x-userid": "browser-user"},
                impersonate="chrome",
            )
        )
        self.browser = patch.object(Grok, "_browser_auth", self.browser_auth)
        self.browser.start()

    def tearDown(self):
        self.browser.stop()
        super().tearDown()

    async def test_explicit_sso_cookies_skip_browser_and_cache(self):
        chunks = await self.collect(
            cookies={"sso": "explicit-sso", "x-userid": "explicit-user"}
        )
        self.assertEqual(chunks, ["hello"])
        self.browser_auth.assert_not_called()
        auth = self.captured["auth_result"]
        self.assertEqual(auth.cookies["sso"], "explicit-sso")
        self.assertEqual(auth.cookies["x-userid"], "explicit-user")
        self.assertEqual(auth.headers["referer"], "https://grok.com/")
        self.assertEqual(auth.impersonate, "chrome")
        # Explicit credentials are per-request: nothing is persisted.
        self.assertFalse(Path(Grok.get_cache_file()).exists())

    async def test_explicit_token_becomes_sso_cookie(self):
        for kwargs in ({"token": "tok"}, {"api_key": "tok"}):
            with self.subTest(kwargs=kwargs):
                self.captured = {}
                self.assertEqual(await self.collect(**kwargs), ["hello"])
                self.browser_auth.assert_not_called()
                self.assertEqual(
                    self.captured["auth_result"].cookies["sso"], "tok"
                )

    async def test_explicit_auth_not_shadowed_by_stale_cache(self):
        cache_file = self.write_stale_cache(
            AuthResult(
                headers={},
                cookies={"sso": "stale-sso"},
                impersonate="chrome",
            )
        )
        before = cache_file.read_text()
        await self.collect(cookies={"sso_rw": "explicit-sso-rw"})
        self.browser_auth.assert_not_called()
        self.assertEqual(
            self.captured["auth_result"].cookies, {"sso_rw": "explicit-sso-rw"}
        )
        # Cache neither rewritten nor deleted by the explicit request.
        self.assertEqual(cache_file.read_text(), before)

    async def test_explicit_rejection_propagates_without_browser(self):
        cache_file = self.write_stale_cache(
            AuthResult(headers={}, cookies={"sso": "stale"}, impersonate="chrome")
        )
        before = cache_file.read_text()
        with self.assertRaises(MissingAuthError):
            await self.collect(
                error=MissingAuthError("401"),
                cookies={"sso": "rejected-sso"},
            )
        self.browser_auth.assert_not_called()
        self.assertEqual(cache_file.read_text(), before)

    async def test_cookies_without_sso_still_use_browser(self):
        # Grok has no bearer <redacted>: cookies that do not carry the login
        # session cannot authenticate, so the browser path stays in charge.
        chunks = await self.collect(cookies={"cf_clearance": "abc"})
        # Unchanged browser path: RequestLogin progress, then content.
        self.assertIsInstance(chunks[0], RequestLogin)
        self.assertEqual(chunks[1:], ["hello"])
        self.browser_auth.assert_called_once()
        self.assertEqual(
            self.captured["auth_result"].cookies["sso"], "browser-sso"
        )

    async def test_no_auth_still_uses_browser(self):
        chunks = await self.collect()
        self.assertIsInstance(chunks[0], RequestLogin)
        self.assertEqual(chunks[1:], ["hello"])
        self.browser_auth.assert_called_once()
        self.assertEqual(
            self.captured["auth_result"].cookies["sso"], "browser-sso"
        )

    async def test_on_auth_async_yields_explicit_without_browser(self):
        chunks = [
            chunk
            async for chunk in Grok.on_auth_async(cookies={"sso": "explicit"})
        ]
        self.browser_auth.assert_not_called()
        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], AuthResult)
        self.assertNotIsInstance(chunks[0], RequestLogin)
        self.assertEqual(chunks[0].cookies["sso"], "explicit")


class TestHailuoAIExplicitAuth(ExplicitAuthSiblingsTestCase):
    provider = HailuoAI

    def setUp(self):
        super().setUp()
        # Fake browser: records launches, returns fake captured args.
        self.browser_args = AsyncMock(
            return_value={
                "impersonate": "chrome",
                "cookies": {"browser": "cookie"},
                "headers": {"user-agent": "fake-browser"},
            }
        )
        self.browser = patch.object(
            HAILUO_MODULE, "get_args_from_nodriver", self.browser_args
        )
        self.browser.start()
        self.callback = patch.object(
            HAILUO_MODULE,
            "get_browser_callback",
            AsyncMock(return_value=lambda page: None),
        )
        self.callback.start()

    def tearDown(self):
        self.callback.stop()
        self.browser.stop()
        super().tearDown()

    async def test_explicit_token_skips_browser_and_cache(self):
        chunks = await self.collect(token="explicit-token")
        self.assertEqual(chunks, ["hello"])
        self.browser_args.assert_not_called()
        auth = self.captured["auth_result"]
        self.assertEqual(auth.token, "explicit-token")
        self.assertEqual(auth.impersonate, "chrome")
        # The signed query is synthesized like the browser callback does:
        # same API path, and the unix param matches the yy timestamp.
        parsed = urlparse(auth.path_and_query)
        self.assertEqual(parsed.path, "/v4/api/chat/msg")
        self.assertEqual(
            parse_qs(parsed.query)["unix"], [str(auth.timestamp)]
        )
        self.assertFalse(Path(HailuoAI.get_cache_file()).exists())

    async def test_explicit_api_key_and_cookies(self):
        await self.collect(
            api_key="key-token", cookies={"session": "abc"}
        )
        self.browser_args.assert_not_called()
        auth = self.captured["auth_result"]
        self.assertEqual(auth.token, "key-token")
        self.assertEqual(auth.cookies, {"session": "abc"})

    async def test_caller_supplied_signed_query_passes_through(self):
        await self.collect(
            token="explicit-token",
            path_and_query="/v4/api/chat/msg?unix=123&uuid=captured",
            timestamp=123,
        )
        self.browser_args.assert_not_called()
        auth = self.captured["auth_result"]
        self.assertEqual(
            auth.path_and_query, "/v4/api/chat/msg?unix=123&uuid=captured"
        )
        self.assertEqual(auth.timestamp, 123)

    async def test_explicit_auth_not_shadowed_by_stale_cache(self):
        cache_file = self.write_stale_cache(
            AuthResult(
                impersonate="chrome",
                cookies={},
                headers={},
                token="stale-token",
                path_and_query="/v4/api/chat/msg?unix=1",
                timestamp=1,
            )
        )
        before = cache_file.read_text()
        await self.collect(token="explicit-token")
        self.browser_args.assert_not_called()
        self.assertEqual(self.captured["auth_result"].token, "explicit-token")
        self.assertEqual(cache_file.read_text(), before)

    async def test_explicit_rejection_propagates_without_browser(self):
        with self.assertRaises(MissingAuthError):
            await self.collect(
                error=MissingAuthError("401"), token="rejected-token"
            )
        self.browser_args.assert_not_called()

    async def test_cookies_alone_still_use_browser(self):
        # The Hailuo token lives in localStorage, not in a cookie, so
        # cookies alone cannot authenticate; browser stays in charge.
        chunks = await self.collect(cookies={"session": "abc"})
        self.assertEqual(chunks, ["hello"])
        self.browser_args.assert_called_once()

    async def test_no_auth_still_uses_browser(self):
        chunks = await self.collect()
        self.assertEqual(chunks, ["hello"])
        self.browser_args.assert_called_once()

    async def test_on_auth_async_yields_explicit_without_browser(self):
        chunks = [
            chunk async for chunk in HailuoAI.on_auth_async(token="explicit")
        ]
        self.browser_args.assert_not_called()
        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], AuthResult)
        self.assertEqual(chunks[0].token, "explicit")


class TestHuggingChatExplicitAuth(ExplicitAuthSiblingsTestCase):
    provider = HuggingChat

    def setUp(self):
        super().setUp()
        # Fake browser: records launches, returns fake captured args.
        self.browser_args = AsyncMock(
            return_value={
                "impersonate": "chrome",
                "cookies": {"token": "browser-cookie"},
                "headers": {"user-agent": "fake-browser"},
            }
        )
        self.browser = patch.object(
            HUGGINGCHAT_MODULE, "get_args_from_nodriver", self.browser_args
        )
        self.browser.start()
        # Fake local-browser-profile cookie read.
        self.profile_cookies = patch.object(
            HUGGINGCHAT_MODULE,
            "get_cookies",
            return_value={"token": "profile-cookie"},
        )
        self.profile_cookies.start()

    def tearDown(self):
        self.profile_cookies.stop()
        self.browser.stop()
        super().tearDown()

    async def test_explicit_cookies_alone_skip_browser_and_cache(self):
        # HuggingChat is cookie-session auth: cookies are the credential.
        chunks = await self.collect(cookies={"token": "explicit-cookie"})
        self.assertEqual(chunks, ["hello"])
        self.browser_args.assert_not_called()
        auth = self.captured["auth_result"]
        self.assertEqual(auth.cookies, {"token": "explicit-cookie"})
        self.assertEqual(auth.impersonate, "chrome")
        self.assertFalse(Path(HuggingChat.get_cache_file()).exists())

    async def test_explicit_api_key_becomes_bearer_header(self):
        for kwargs, expected in (
            ({"api_key": "hf_fake"}, "Bearer hf_fake"),
            ({"token": "Bearer hf_fake"}, "Bearer hf_fake"),
            (
                {"headers": {"Authorization": "Bearer hf_fake"}},
                "Bearer hf_fake",
            ),
        ):
            with self.subTest(kwargs=kwargs):
                self.captured = {}
                self.assertEqual(await self.collect(**kwargs), ["hello"])
                self.browser_args.assert_not_called()
                headers = {
                    key.lower(): value
                    for key, value in self.captured["auth_result"].headers.items()
                }
                self.assertEqual(headers["authorization"], expected)

    async def test_explicit_auth_not_shadowed_by_stale_cache(self):
        cache_file = self.write_stale_cache(
            AuthResult(
                impersonate="chrome",
                cookies={"token": "stale-cookie"},
                headers={},
            )
        )
        before = cache_file.read_text()
        await self.collect(cookies={"token": "explicit-cookie"})
        self.browser_args.assert_not_called()
        self.assertEqual(
            self.captured["auth_result"].cookies, {"token": "explicit-cookie"}
        )
        self.assertEqual(cache_file.read_text(), before)

    async def test_explicit_rejection_propagates_without_browser(self):
        cache_file = self.write_stale_cache(
            AuthResult(
                impersonate="chrome",
                cookies={"token": "stale-cookie"},
                headers={},
            )
        )
        before = cache_file.read_text()
        with self.assertRaises(MissingAuthError):
            await self.collect(
                error=MissingAuthError("401"),
                cookies={"token": "rejected-cookie"},
            )
        self.browser_args.assert_not_called()
        self.assertEqual(cache_file.read_text(), before)

    async def test_no_auth_still_uses_browser(self):
        chunks = await self.collect()
        self.assertIsInstance(chunks[0], RequestLogin)
        self.assertEqual(chunks[1:], ["hello"])
        self.browser_args.assert_called_once()
        self.assertEqual(
            self.captured["auth_result"].cookies, {"token": "browser-cookie"}
        )

    async def test_on_auth_async_yields_explicit_without_browser(self):
        chunks = [
            chunk
            async for chunk in HuggingChat.on_auth_async(
                cookies={"token": "explicit-cookie"}
            )
        ]
        self.browser_args.assert_not_called()
        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], AuthResult)
        self.assertNotIsInstance(chunks[0], RequestLogin)
        self.assertEqual(chunks[0].cookies, {"token": "explicit-cookie"})


if __name__ == "__main__":
    unittest.main()
