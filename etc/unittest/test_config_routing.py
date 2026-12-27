"""Routing by config.yaml, and the relay to the browser extension."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

from g4f.providers import config_provider
from g4f.providers.base_provider import AsyncGeneratorProvider, ProviderModelMixin
from g4f.providers.config_provider import (
    ConfigModelProvider,
    ErrorCounter,
    ModelRouteConfig,
    ProviderRouteConfig,
    QuotaCache,
    RouterConfig,
    evaluate_condition,
)

try:
    from fastapi import FastAPI, WebSocketDisconnect
    from fastapi.testclient import TestClient

    from g4f import debug
    from g4f.api import cdp_relay

    has_api = True
except ImportError:
    has_api = False

MESSAGES = [{"role": "user", "content": "Hi"}]


class Good(AsyncGeneratorProvider, ProviderModelMixin):
    working = True
    quota: Any = {"balance": 5}
    quota_requests = 0
    closed = 0

    @classmethod
    async def get_quota(cls, **kwargs: Any) -> Any:
        cls.quota_requests += 1
        return cls.quota

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        try:
            yield "good "
            yield "answer"
        finally:
            cls.closed += 1


class Breaks(Good):
    text = "half "

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        if cls.text:
            yield cls.text
        raise ConnectionError("lost")


class RoutingCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        for cache in (QuotaCache, ErrorCounter, RouterConfig):
            cache.clear()
            self.addCleanup(cache.clear)
        Good.quota_requests = Good.closed = 0
        providers = {"Good": Good, "Breaks": Breaks}
        patcher = patch.object(config_provider, "_resolve_provider", providers.__getitem__)
        patcher.start()
        self.addCleanup(patcher.stop)

    def route(self, *providers: tuple[str, Any]) -> Any:
        return ConfigModelProvider(ModelRouteConfig("m", [
            ProviderRouteConfig(name, "m", condition) for name, condition in providers
        ])).create_async_generator("m", MESSAGES)

    async def test_a_broken_answer_is_not_continued_by_another_provider(self) -> None:
        text = ""
        with self.assertRaises(ConnectionError):
            async for chunk in self.route(("Breaks", None), ("Good", None)):
                text += chunk if isinstance(chunk, str) else ""
        self.assertEqual(text, "half ")

    async def test_the_next_provider_answers_when_nothing_was_sent(self) -> None:
        with patch.object(Breaks, "text", ""):
            chunks = [c async for c in self.route(("Breaks", None), ("Good", None))]
        self.assertEqual("".join(c for c in chunks if isinstance(c, str)), "good answer")

    async def test_the_quota_is_only_requested_for_a_condition_with_it(self) -> None:
        for condition, requests in ((None, 0), ("error_count < 3", 0), ("balance > 1", 1)):
            with self.subTest(condition):
                chunks = [c async for c in self.route(("Good", condition))]
                self.assertIn("answer", chunks)
                self.assertEqual(Good.quota_requests, requests)

    async def test_a_quota_of_another_shape_skips_the_provider(self) -> None:
        for quota in ({"balance": None}, {"balance": {"usd": 1}}, {"balance": "none"}):
            with self.subTest(quota), patch.object(Good, "quota", quota):
                QuotaCache.clear()
                with self.assertRaises(RuntimeError):
                    [c async for c in self.route(("Good", "balance > 1"))]
        self.assertTrue(evaluate_condition("error_count < 3", {"balance": "none"}, 0))

    async def test_leaving_early_stops_the_provider(self) -> None:
        stream = self.route(("Good", None))
        async for chunk in stream:
            if chunk == "good ":
                break
        await stream.aclose()
        self.assertEqual(Good.closed, 1)

    def test_unknown_text_in_a_condition_is_an_error(self) -> None:
        # Everything after "&&" was ignored.
        for condition in ("balance > 0 && error_count < 3", "balance > 0 error_count", "balance > $5"):
            with self.subTest(condition), self.assertRaises(ValueError):
                evaluate_condition(condition, {"balance": 1}, 9)
        self.assertTrue(evaluate_condition(" not (balance > 5 or error_count > 1) ", {"balance": 1}, 0))

    @unittest.skipUnless(config_provider.has_yaml, "PyYAML is not installed")
    def test_empty_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.yaml")
            with open(path, "w", encoding="utf-8") as f:
                f.write("models:\nmodel_aliases:\n  fast: some-model\n")
            RouterConfig.load(path)
            self.assertEqual(RouterConfig.model_aliases, {"fast": "some-model"})
            with open(path, "w", encoding="utf-8") as f:
                f.write("models:\n  - name: a\n    providers:\n  - name: b\n    providers: [{provider: Good}]\n")
            RouterConfig.load(path)
            self.assertEqual(list(RouterConfig.routes), ["b"])


class Socket:
    """The server side of a WebSocket: gives *messages*, then disconnects."""

    def __init__(self, *messages: Any) -> None:
        self.messages = [json.dumps(message) for message in messages]
        self.sent: list[Any] = []
        self.closed = False

    async def accept(self) -> None:
        pass

    async def receive_text(self) -> str:
        await asyncio.sleep(0)
        if not self.messages:
            raise WebSocketDisconnect()
        return self.messages.pop(0)

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def close(self, *args: Any, **kwargs: Any) -> None:
        self.closed = True


@unittest.skipUnless(has_api, "the API packages are not installed")
class RelayTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.relay = cdp_relay.CdpRelay()
        for patcher in (
            patch.object(cdp_relay, "relay", self.relay),
            patch.object(cdp_relay.CdpRelay, "_set_extension_mode", staticmethod(lambda on: None)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def connect(self, name: str) -> tuple[Any, Socket]:
        socket: Any = Socket()
        return await self.relay.register(socket, name), socket

    async def test_a_session_ends_with_its_connection(self) -> None:
        # A task and the socket stayed in memory for every browser session.
        await self.connect("one")
        socket: Any = Socket()
        await asyncio.wait_for(cdp_relay.cdp_ws_endpoint(socket, "one:1"), 2)

    async def test_requests_fail_when_the_extension_disconnects(self) -> None:
        agent, socket = await self.connect("one")
        request = asyncio.ensure_future(self.relay.call("one:1", "Page.enable"))
        while not socket.sent:
            await asyncio.sleep(0)
        await self.relay.unregister(agent)
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            await asyncio.wait_for(request, 2)

    async def test_a_replaced_connection_keeps_the_tabs(self) -> None:
        old, old_socket = await self.connect("one")
        self.relay.known["one:1"] = {"title": "T", "url": "u"}
        self.relay.targets["one:1"] = ("one", 1)
        new, _ = await self.connect("one")
        self.assertTrue(old_socket.closed)
        await self.relay.unregister(old)
        self.assertIn("one:1", self.relay.known)
        self.assertIn("one:1", self.relay.targets)
        self.assertIs(self.relay.get_agent("one"), new)

    async def test_commands_never_reach_another_browser(self) -> None:
        # Tab 1 of "two" is not tab 1 of "one".
        _, other = await self.connect("two")
        with self.assertRaises(RuntimeError):
            await self.relay.call("one:1", "Page.reload")
        self.assertEqual(other.sent, [])
        self.assertEqual(self.relay.get_agent().client_id, "two")

    def test_debug_button_of_a_tab_the_user_opened(self) -> None:
        seen: list[str] = []

        async def evaluate(target_id: str, expression: str, timeout: float = 30) -> None:
            seen.append(target_id)

        app = FastAPI()
        cdp_relay.register_cdp_relay(app)
        self.relay.known["one:1"] = {"title": "T", "url": "u"}
        with patch.object(debug, "logging", True), patch.object(self.relay, "evaluate", evaluate):
            response = TestClient(app).post("/browser/one:1/debug", follow_redirects=False)
        self.assertEqual((response.status_code, seen), (303, ["one:1"]))


if __name__ == "__main__":
    unittest.main()
