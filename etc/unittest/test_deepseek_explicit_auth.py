"""DeepSeek explicit auth must not launch the CDP browser.

All browser/session doubles here are fakes (labeled as such): no real
DeepSeek account, login, or network request is involved. The fake
CDPSession only records that it was constructed and hands back a fake
browser token, which proves which auth path was taken.
"""
from __future__ import annotations

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from g4f.errors import MissingAuthError
from g4f.Provider.needs_auth.DeepSeek import DeepSeek
from g4f.providers.response import AuthResult, RequestLogin

DEEPSEEK_MODULE = importlib.import_module("g4f.Provider.needs_auth.DeepSeek")
MESSAGES = [{"role": "user", "content": "hi"}]


class FakeCDPSession:
    """Fake browser: records launches, returns a fake login token."""

    launched = 0

    def __init__(self, *args, **kwargs):
        type(self).launched += 1

    async def start(self):
        pass

    def add_event_handler(self, *args):
        pass

    async def navigate(self, url):
        pass

    async def get_cookies_list(self, urls):
        return [{"name": "browser_cookie", "value": "from-browser"}]

    async def evaluate_js(self, script):
        return "browser-token"

    async def get_user_agent(self):
        return "fake-user-agent"

    async def close(self):
        pass


def fake_create_authed(captured):
    async def _create_authed(cls, model, messages, auth_result, **kwargs):
        captured["auth_result"] = auth_result
        captured["kwargs"] = kwargs
        yield "hello"

    return classmethod(_create_authed)


class DeepSeekExplicitAuthTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cookies_dir = patch(
            "g4f.providers.base_provider.get_cookies_dir",
            return_value=self.tmp.name,
        )
        self.cookies_dir.start()
        FakeCDPSession.launched = 0
        self.browser = patch("g4f.requests.cdp.CDPSession", FakeCDPSession)
        self.browser.start()
        self.captured = {}

    def tearDown(self):
        self.browser.stop()
        self.cookies_dir.stop()
        self.tmp.cleanup()

    async def collect(self, **kwargs):
        with patch.object(
            DeepSeek, "create_authed", fake_create_authed(self.captured)
        ):
            return [
                chunk
                async for chunk in DeepSeek.create_async_generator(
                    "deepseek-chat", MESSAGES, **kwargs
                )
            ]

    async def test_explicit_api_key_skips_browser_and_cache(self):
        chunks = await self.collect(
            api_key="explicit-token", cookies={"session": "abc"}
        )
        self.assertEqual(chunks, ["hello"])
        self.assertEqual(FakeCDPSession.launched, 0)
        auth = self.captured["auth_result"]
        self.assertEqual(auth.headers["authorization"], "Bearer explicit-token")
        self.assertEqual(auth.cookies, {"session": "abc"})
        # Explicit credentials are per-request: nothing is persisted.
        self.assertFalse(Path(DeepSeek.get_cache_file()).exists())

    async def test_explicit_token_and_header_forms_skip_browser(self):
        for kwargs, expected in (
            ({"token": "Bearer abc"}, "Bearer abc"),
            ({"token": "abc"}, "Bearer abc"),
            ({"headers": {"Authorization": "Bearer abc"}}, "Bearer abc"),
            ({"headers": {"AUTHORIZATION": "Bearer abc"}}, "Bearer abc"),
        ):
            with self.subTest(kwargs=kwargs):
                self.captured = {}
                self.assertEqual(await self.collect(**kwargs), ["hello"])
                self.assertEqual(FakeCDPSession.launched, 0)
                self.assertEqual(
                    self.captured["auth_result"].headers["authorization"],
                    expected,
                )

    async def test_explicit_auth_shadows_stale_cache(self):
        cache_file = Path(DeepSeek.get_cache_file())
        cache_file.write_text(
            json.dumps(
                {
                    "headers": {"authorization": "Bearer stale-token"},
                    "cookies": {"session": "stale"},
                    "impersonate": "chrome",
                }
            )
        )
        self.assertEqual(await self.collect(api_key="fresh-token"), ["hello"])
        self.assertEqual(FakeCDPSession.launched, 0)
        self.assertEqual(
            self.captured["auth_result"].headers["authorization"],
            "Bearer fresh-token",
        )
        # The cache is left untouched by an explicit-auth request.
        self.assertIn("stale-token", cache_file.read_text())

    async def test_no_auth_uses_browser_path(self):
        chunks = await self.collect()
        self.assertEqual(FakeCDPSession.launched, 1)
        self.assertIsInstance(chunks[0], RequestLogin)
        self.assertEqual(chunks[-1], "hello")
        auth = self.captured["auth_result"]
        self.assertEqual(auth.headers["authorization"], "Bearer browser-token")
        self.assertEqual(auth.cookies, {"browser_cookie": "from-browser"})
        # Browser login is still persisted for later requests.
        self.assertTrue(Path(DeepSeek.get_cache_file()).exists())

    async def test_cookies_alone_still_use_browser_path(self):
        # Cookies cannot authenticate the DeepSeek web API without the
        # bearer token, so they do not short-circuit the login.
        await self.collect(cookies={"session": "abc"})
        self.assertEqual(FakeCDPSession.launched, 1)

    async def test_on_auth_async_explicit_auth_skips_browser(self):
        chunks = [
            chunk
            async for chunk in DeepSeek.on_auth_async(api_key="explicit-token")
        ]
        self.assertEqual(FakeCDPSession.launched, 0)
        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], AuthResult)
        self.assertEqual(
            chunks[0].headers["authorization"], "Bearer explicit-token"
        )

    async def test_explicit_auth_failure_does_not_fall_back_to_browser(self):
        async def failing_create_authed(cls, model, messages, auth_result, **kwargs):
            raise MissingAuthError("rejected")
            yield  # pragma: no cover - makes this an async generator

        with patch.object(
            DeepSeek, "create_authed", classmethod(failing_create_authed)
        ):
            with self.assertRaises(MissingAuthError):
                [
                    chunk
                    async for chunk in DeepSeek.create_async_generator(
                        "deepseek-chat", MESSAGES, api_key="bad-token"
                    )
                ]
        self.assertEqual(FakeCDPSession.launched, 0)

    async def test_get_quota_honors_explicit_api_key(self):
        self.assertEqual(
            await DeepSeek.get_quota(api_key="explicit-token"),
            {"success": True},
        )
        with self.assertRaises(MissingAuthError):
            await DeepSeek.get_quota()


class FakeStreamResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status = 200
        self.ok = True
        self.headers = {"content-type": "application/json"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self):
        return self.payload


class FakeStreamSession:
    """Fake HTTP session capturing the headers/cookies it was built with."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        type(self).instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, url, **kwargs):
        return FakeStreamResponse(
            {"code": 0, "data": {"biz_code": 0, "biz_data": {"id": "session-1"}}}
        )


class DeepSeekCreateAuthedCookiesTest(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_cookies_override_cached_cookies(self):
        FakeStreamSession.instances = []

        async def fake_pow(cls, session, target_path):
            return "fake-pow"

        async def fake_stream(cls, session, conversation, payload, headers=None, **kwargs):
            yield "hello"

        auth_result = AuthResult(
            headers={"authorization": "Bearer cached-token"},
            cookies={"session": "cached", "keep": "yes"},
            impersonate="chrome",
        )
        with patch.object(DEEPSEEK_MODULE, "StreamSession", FakeStreamSession), \
                patch.object(DeepSeek, "create_pow_response", classmethod(fake_pow)), \
                patch.object(DeepSeek, "iter_chat_stream", classmethod(fake_stream)):
            chunks = [
                chunk
                async for chunk in DeepSeek.create_authed(
                    "deepseek-chat",
                    MESSAGES,
                    auth_result=auth_result,
                    api_key="explicit-token",
                    cookies={"session": "explicit"},
                )
            ]
        self.assertIn("hello", chunks)
        self.assertTrue(FakeStreamSession.instances)
        for instance in FakeStreamSession.instances:
            self.assertEqual(
                instance.kwargs["cookies"],
                {"session": "explicit", "keep": "yes"},
            )
            self.assertEqual(
                instance.kwargs["headers"]["authorization"],
                "Bearer explicit-token",
            )
