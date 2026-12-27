"""Base classes of the providers and the request helpers they share."""
from __future__ import annotations

import asyncio
import importlib
import json
import sys
import tempfile
import time
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

from aiohttp import web

from g4f import requests as g4f_requests
from g4f.errors import MissingAuthError, RateLimitError, ResponseError
from g4f.providers.base_provider import (
    AsyncAuthedProvider,
    ExplicitAuthMixin,
    ProviderModelMixin,
    RaiseErrorMixin,
    get_async_provider_method,
)
from g4f.providers.create_images import CreateImagesProvider
from g4f.providers.response import AuthResult, FinishReason
from g4f.requests.aiohttp import StreamSession

try:
    from g4f.requests import cdp_browser
    from g4f.requests.cdp import CDPSession

    has_cdp = True
except ImportError:
    has_cdp = False

MESSAGES = [{"role": "user", "content": "Hi"}]


class ErrorBodyTest(unittest.TestCase):
    def test_answers_with_an_empty_error_field(self) -> None:
        for body in ({"error": None}, {"error": False}, {"error": {}}, {"error_message": None}, {}):
            with self.subTest(body):
                RaiseErrorMixin.raise_error(body)
                RaiseErrorMixin.raise_error(body, 200)

    def test_error_messages(self) -> None:
        for body, message in (
            ({"error": "text"}, "Error: text"),
            ({"error_message": "text"}, "Error: text"),
            ({"error": {"message": "text"}}, "Error: text"),
            ({"error": {"code": 5, "message": "text"}}, "Error: Error 5: text"),
            ({"error": {"code": 5}}, "Error: Error 5: {'code': 5}"),
            ({"error": {"code": 5, "message": "a", "failed_generation": "b"}}, "Error: Error 5: a\nb"),
            ({"error": ["text"]}, "Error: ['text']"),
            ({"error": True}, "Error: {'error': True}"),
        ):
            with self.subTest(body), self.assertRaises(ResponseError) as raised:
                RaiseErrorMixin.raise_error(body)
            self.assertEqual(str(raised.exception), message)
        with self.assertRaises(RateLimitError):
            RaiseErrorMixin.raise_error({"error": {"message": "busy"}}, 429)


class ModelNameTest(unittest.TestCase):
    def test_the_exact_name_wins(self) -> None:
        class Provider(ProviderModelMixin):
            default_model = "other"
            models = ["proxy/gpt-4o", "gpt-4o", "vendor/llama"]

        self.assertEqual(Provider.get_model("gpt-4o"), "gpt-4o")
        self.assertEqual(Provider.get_model("proxy/gpt-4o"), "proxy/gpt-4o")
        self.assertEqual(Provider.get_model("llama"), "vendor/llama")
        self.assertEqual(Provider.get_model(""), "other")


class BlockingProviderTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_blocking_provider_does_not_stop_the_server(self) -> None:
        closed: list[bool] = []

        class Blocking:
            @staticmethod
            def create_completion(model: str, messages: Any) -> Any:
                try:
                    for part in ("a", "b"):
                        time.sleep(0.2)
                        yield part
                finally:
                    closed.append(True)

        longest = 0.0

        async def watch() -> None:
            nonlocal longest
            while True:
                start = time.monotonic()
                await asyncio.sleep(0.01)
                longest = max(longest, time.monotonic() - start)

        watcher = asyncio.ensure_future(watch())
        method = get_async_provider_method(Blocking)
        self.assertEqual([chunk async for chunk in method("m", MESSAGES)], ["a", "b"])
        watcher.cancel()
        self.assertLess(longest, 0.15)

        stream: Any = method("m", MESSAGES)
        await stream.__anext__()
        await stream.aclose()
        self.assertEqual(closed, [True, True])


class Login(AsyncAuthedProvider):
    """Logs in once more when a login has expired."""

    supports_stream = True
    logins = 0
    closed = 0
    fail_after_text = False
    pause = 0.0

    @classmethod
    async def on_auth_async(cls, **kwargs: Any) -> Any:
        cls.logins += 1
        yield AuthResult(token="new")

    @classmethod
    async def create_authed(
        cls, model: str, messages: Any, auth_result: AuthResult, **kwargs: Any
    ) -> Any:
        try:
            if auth_result.token == "old" and not cls.fail_after_text:
                raise MissingAuthError("expired")
            yield "half "
            if auth_result.token == "old":
                raise MissingAuthError("expired")
            await asyncio.sleep(cls.pause)
            yield "answer"
        finally:
            cls.closed += 1


class LoginTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        Login.logins = Login.closed = 0
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = patch("g4f.providers.base_provider.get_cookies_dir", lambda: tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cache = Login.get_cache_file()

    async def ask(self, provider: Any = Login, **kwargs: Any) -> str:
        return "".join([c async for c in provider.create_async_generator("m", MESSAGES, **kwargs)])

    async def test_an_expired_login_is_renewed_and_saved(self) -> None:
        self.cache.write_text('{"token": "old"}')
        self.assertEqual(await self.ask(), "half answer")
        self.assertEqual(await self.ask(), "half answer")
        self.assertEqual(Login.logins, 1)
        self.assertEqual(json.loads(self.cache.read_text()), {"token": "new"})
        self.assertEqual([path.name for path in self.cache.parent.iterdir()], [self.cache.name])

    async def test_a_half_answer_is_not_sent_again(self) -> None:
        self.cache.write_text('{"token": "old"}')
        text = ""
        with patch.object(Login, "fail_after_text", True), self.assertRaises(MissingAuthError):
            async for chunk in Login.create_async_generator("m", MESSAGES):
                text += chunk
        self.assertEqual(text, "half ")
        self.assertFalse(self.cache.exists())  # The next request logs in.

    async def test_a_damaged_file_leads_to_a_login(self) -> None:
        for content in ("[1]", '{"token": "o', "\"text\""):
            with self.subTest(content):
                self.cache.write_text(content)
                self.assertEqual(await self.ask(), "half answer")

    async def test_the_timeout_also_counts_after_a_login(self) -> None:
        class Explicit(ExplicitAuthMixin, Login):
            @classmethod
            def _explicit_auth(cls, kwargs: Any) -> AuthResult:
                return AuthResult(token="caller")

        with patch.object(Login, "pause", 5):
            for provider in (Login, Explicit):
                with self.subTest(provider.__name__):
                    start = time.monotonic()
                    with self.assertRaisesRegex(TimeoutError, "after 0.1 seconds in"):
                        await self.ask(provider, stream_timeout=0.1)
                    self.assertLess(time.monotonic() - start, 2)

    async def test_leaving_early_stops_the_provider(self) -> None:
        stream = Login.create_async_generator("m", MESSAGES)
        await stream.__anext__()
        await stream.aclose()
        self.assertEqual(Login.closed, 1)


class RequestTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        async def events(request: Any) -> Any:
            return web.Response(
                body=b'data:{"a": 1}\n\ndata: {"b": 2}\r\n\r\ndata: no json\n\ndata:[DONE]\n\ndata: {}\n'
            )

        async def slow(request: Any) -> Any:
            await asyncio.sleep(0.4)
            return web.Response(text="ok")

        app = web.Application()
        app.router.add_get("/", events)
        app.router.add_get("/slow", slow)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.addAsyncCleanup(runner.cleanup)
        self.url = f"http://127.0.0.1:{runner.addresses[0][1]}/"

    async def test_events_without_a_space(self) -> None:
        sessions: list[Any] = [StreamSession]
        if g4f_requests.has_curl_cffi:
            sessions.append(g4f_requests.StreamSession)
        for session_class in sessions:
            with self.subTest(session_class.__module__):
                async with session_class() as session, session.get(self.url) as response:
                    self.assertEqual([e async for e in response.sse()], [{"a": 1}, {"b": 2}])

    async def test_timeout_for_connecting_and_reading(self) -> None:
        # (0.2, 5) was used as 0.2 seconds for the whole request.
        async with StreamSession(timeout=(0.2, 5)) as session:
            async with session.get(self.url + "slow") as response:
                self.assertEqual(await response.text(), "ok")

    async def test_headers_of_the_caller_stay_the_same(self) -> None:
        headers = {"accept-encoding": "gzip, br"}
        with patch("g4f.requests.aiohttp.has_brotli", False):
            async with StreamSession(headers=headers) as session:
                self.assertEqual(session.headers["accept-encoding"], "gzip, deflate")
        self.assertEqual(headers, {"accept-encoding": "gzip, br"})


@unittest.skipUnless(has_cdp, "the browser packages are not installed")
class BrowserTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        test = self
        self.calls: list[tuple[str, Any]] = []
        self.ready = True

        class Session:
            def __init__(self, **kwargs: Any) -> None:
                pass

            async def start(self) -> None:
                pass

            async def navigate(self, url: str) -> None:
                pass

            async def close(self) -> None:
                pass

            async def evaluate_js(self, expression: str) -> Any:
                return True

            async def call(self, method: str, **params: Any) -> Any:
                test.calls.append((method, params))
                if method == "Runtime.evaluate":
                    ready = test.ready or "querySelector" not in params["expression"]
                    return {"result": {"value": ready}}
                if method == "Network.getAllCookies":
                    return {"cookies": [
                        {"name": "session", "domain": ".example.com", "path": "/"},
                        {"name": "cf_clearance", "domain": ".example.com", "path": "/"},
                        {"name": "host", "domain": "www.example.com", "path": "/"},
                        {"name": "other", "domain": "other.com", "path": "/"},
                    ]}
                # Like Chrome: only the cookies of the open page.
                return {"cookies": []}

        patcher = patch.object(cdp_browser, "CDPSession", Session)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_cookies_are_cleared_except_some(self) -> None:
        await g4f_requests.get_args_from_nodriver(
            "https://www.example.com/", browser=cdp_browser.CDPBrowser(),
            clear_cookies_except=["cf_clearance"],
        )
        deleted = [p for method, p in self.calls if method == "Network.deleteCookies"]
        self.assertEqual(deleted, [
            {"name": "session", "domain": ".example.com", "path": "/"},
            {"name": "host", "domain": "www.example.com", "path": "/"},
        ])

    async def test_a_page_that_never_gets_ready(self) -> None:
        self.ready = False
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(
                g4f_requests.get_args_from_nodriver(
                    "https://www.example.com/", browser=cdp_browser.CDPBrowser(), timeout=0
                ),
                10,
            )

    async def test_closing_a_tab_ends_its_event_handlers(self) -> None:
        with patch.object(
            cdp_browser.CDPSession, "add_event_handler", lambda *args: None, create=True
        ):
            tab = await cdp_browser.CDPBrowser().get("about:blank")
            before = len(asyncio.all_tasks())
            tab.add_handler("Network.requestWillBeSent", lambda *args, **kwargs: None)
            tab.add_handler("Network.webSocketCreated", lambda *args, **kwargs: None)
        await tab.close()
        await asyncio.sleep(0)
        self.assertEqual(len(asyncio.all_tasks()), before)

    async def test_calls_fail_when_the_browser_is_gone(self) -> None:
        class Socket:
            closed = False

            def __aiter__(self) -> Any:
                return self

            async def __anext__(self) -> Any:
                await asyncio.sleep(0.05)
                raise StopAsyncIteration

            async def send_json(self, data: Any) -> None:
                pass

        session: Any = CDPSession()
        session.ws = Socket()
        receiver = asyncio.ensure_future(session._receiver_loop())
        start = time.monotonic()
        results = await asyncio.gather(
            session.call("Page.enable"), session.wait_for_event("Page.loadEventFired"),
            return_exceptions=True,
        )
        await receiver
        self.assertEqual([type(result) for result in results], [ConnectionError] * 2)
        self.assertLess(time.monotonic() - start, 5)


class LocalModelTest(unittest.TestCase):
    def setUp(self) -> None:
        test = self
        self.loaded: list[str] = []

        class GPT4All:
            def __init__(self, model_name: str, **kwargs: Any) -> None:
                test.loaded.append(model_name)

            def chat_session(self, *args: Any) -> Any:
                return nullcontext()

            def generate(self, prompt: str, streaming: bool = False, **kwargs: Any) -> Any:
                return iter(["a", "b"]) if streaming else "ab"

        fake: Any = types.ModuleType("gpt4all")
        fake.GPT4All = GPT4All
        patcher = patch.dict(sys.modules, {"gpt4all": fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("g4f.locals.provider", None)
        self.addCleanup(sys.modules.pop, "g4f.locals.provider", None)
        self.provider: Any = importlib.import_module("g4f.locals.provider")
        self.provider.MODEL_LIST = {"one": {"path": "one.gguf"}, "two": {"path": "two.gguf"}}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name in ("one.gguf", "two.gguf"):
            (Path(tmp.name) / name).touch()
        patcher = patch.object(self.provider, "find_model_dir", lambda name: tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def ask(self, model: str, stream: bool = False) -> Any:
        return self.provider.LocalProvider.create_completion(model, MESSAGES, stream=stream)

    def test_the_model_stays_loaded(self) -> None:
        self.assertEqual(list(self.ask("one")), ["ab"])
        self.assertEqual(list(self.ask("one", stream=True)), ["a", "b"])
        self.assertEqual(self.loaded, ["one.gguf"])
        list(self.ask("two"))
        self.assertEqual(len(self.provider._idle_models), 1)
        self.assertEqual(self.loaded, ["one.gguf", "two.gguf"])

    def test_two_answers_at_once_use_two_models(self) -> None:
        first = self.ask("one", stream=True)
        self.assertEqual(next(first), "a")
        self.assertEqual(list(self.ask("one")), ["ab"])
        self.assertEqual(list(first), ["b"])
        self.assertEqual(self.loaded, ["one.gguf", "one.gguf"])
        self.assertEqual(len(self.provider._idle_models), 1)

    def test_a_server_does_not_wait_for_an_answer(self) -> None:
        self.provider.MODEL_LIST["three"] = {"path": "three.gguf"}
        with patch.object(sys, "stdin", None), self.assertRaisesRegex(ValueError, "Download it"):
            list(self.ask("three"))


class CreateImagesTest(unittest.TestCase):
    def test_text_after_an_open_bracket_is_kept(self) -> None:
        class Provider:
            url = "https://example.com"
            working = supports_stream = True

            @staticmethod
            def create_completion(model: str, messages: Any, stream: bool, **kwargs: Any) -> Any:
                yield "if a "
                yield "< b"
                yield FinishReason("stop")

        provider: Any = CreateImagesProvider(Provider, lambda p: [], lambda p: p)
        messages = list(MESSAGES)
        chunks = list(provider.create_completion("m", messages))
        self.assertEqual("".join(c for c in chunks if isinstance(c, str)), "if a < b")
        self.assertEqual(messages, MESSAGES)


if __name__ == "__main__":
    unittest.main()
