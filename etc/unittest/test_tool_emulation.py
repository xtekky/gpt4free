"""Tool calls for providers without them, and the native protocol streams."""
from __future__ import annotations

import asyncio
import datetime
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from g4f.api.protocols import AnthropicStreamEncoder, ResponsesStreamEncoder
from g4f.client import AsyncClient, Client
from g4f.providers.base_provider import AsyncGeneratorProvider, ProviderModelMixin
from g4f.providers.provider_router import ProviderRouter
from g4f.providers.response import Sources

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "", "parameters": {}}}
]
IMAGE = "data:image/png;base64,iVBORw0KGgo="


class WebProvider(AsyncGeneratorProvider, ProviderModelMixin):
    """A web chat: takes text and media, knows nothing about tools."""

    working = True
    needs_auth = True
    default_model = "web"
    calls: list[dict[str, Any]] = []
    answer = '{"tool_calls": [{"name": "read", "arguments": {"path": "a.txt"}}]}'

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        cls.calls.append({"messages": messages, **kwargs})
        yield cls.answer


class EmulationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        WebProvider.calls = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patcher = patch(
            "g4f.tools.run_tools.get_cache_path", lambda name: str(self.dir / name)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def ask(self, kind: str, messages: Any, **kwargs: Any) -> Any:
        WebProvider.calls = []
        client: Any = Client(WebProvider) if kind == "sync" else AsyncClient(WebProvider)
        result = client.chat.completions.create(messages, "web", tools=TOOLS, **kwargs)
        return result if kind == "sync" else await result

    async def test_images_reach_the_provider(self) -> None:
        messages = [
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {"url": IMAGE}},
                ],
            },
        ]
        for kind in ("sync", "async"):
            with self.subTest(kind):
                result = await self.ask(kind, messages)
                self.assertEqual(result.choices[0].message.tool_calls[0].function.name, "read")
                [call] = WebProvider.calls
                self.assertEqual([item[0] for item in call["media"]], [IMAGE])
                self.assertIn("What is this?", call["messages"][-1]["content"])

    async def test_attached_media_reach_the_provider(self) -> None:
        for kind in ("sync", "async"):
            with self.subTest(kind):
                await self.ask(
                    kind, [{"role": "user", "content": "What is this?"}],
                    media=[(IMAGE, "a.png")],
                )
                [call] = WebProvider.calls
                self.assertEqual(call["media"], [(IMAGE, "a.png")])

    async def test_stored_key_search_and_usage(self) -> None:
        async def search(prompt: str, *args: Any, **kwargs: Any) -> Any:
            return f"RESULTS {prompt}", Sources([{"url": "https://example.com", "title": "E"}])

        for kind in ("sync", "async"):
            with self.subTest(kind), patch.dict(
                os.environ, {"WEBPROVIDER_API_KEY": "from-env"}
            ), patch("g4f.tools.run_tools.do_search", search):
                await self.ask(kind, [{"role": "user", "content": "news?"}], web_search=True)
                [call] = WebProvider.calls
                self.assertEqual(call.get("api_key"), "from-env")
                self.assertIn("RESULTS news?", call["messages"][-1]["content"])
                usage = self.dir / ".usage" / f"{datetime.date.today()}.jsonl"
                [line] = usage.read_text().splitlines()
                self.assertEqual(json.loads(line)["provider"], "WebProvider")
                usage.unlink()

    async def test_text_answer(self) -> None:
        with patch.object(WebProvider, "answer", "Just text."):
            for kind in ("sync", "async"):
                with self.subTest(kind):
                    result = await self.ask(kind, [{"role": "user", "content": "Hi"}])
                    self.assertEqual(result.choices[0].message.content, "Just text.")
                    self.assertEqual(result.choices[0].finish_reason, "stop")


class AnthropicStreamTest(unittest.TestCase):
    @staticmethod
    def call(index: int, arguments: str, name: str = "") -> dict[str, Any]:
        fragment: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
        if name:
            fragment.update(id=f"call_{index}", type="function")
            fragment["function"]["name"] = name
        return {"choices": [{"index": 0, "delta": {"tool_calls": [fragment]}, "finish_reason": None}]}

    def blocks(self, *chunks: Any) -> list[tuple[str, Any]]:
        encoder = AnthropicStreamEncoder("m")
        events = [e for chunk in chunks for e in encoder.feed(chunk)] + list(encoder.finish())
        found: dict[int, list[str]] = {}
        open_index = None
        for event in events:
            data = json.loads(event.split("data: ", 1)[1])
            if data["type"] == "content_block_start":
                self.assertIsNone(open_index)
                open_index = data["index"]
                found[open_index] = [data["content_block"].get("name", ""), ""]
            elif data["type"] == "content_block_delta":
                self.assertEqual(data["index"], open_index)
                found[open_index][1] += data["delta"]["partial_json"]
            elif data["type"] == "content_block_stop":
                open_index = None
        return [(name, json.loads(text)) for name, text in found.values()]

    def test_calls_one_after_the_other(self) -> None:
        blocks = self.blocks(
            self.call(0, "", "one"), self.call(0, '{"a":'), self.call(0, "1}"),
            self.call(1, "", "two"), self.call(1, '{"b":2}'),
        )
        self.assertEqual(blocks, [("one", {"a": 1}), ("two", {"b": 2})])

    def test_mixed_calls(self) -> None:
        # Each call must stay one block: clients parse a block as JSON.
        blocks = self.blocks(
            self.call(0, "", "one"), self.call(1, "", "two"), self.call(0, '{"a":'),
            self.call(1, '{"b":'), self.call(0, "1}"), self.call(1, "2}"),
        )
        self.assertEqual(blocks, [("one", {"a": 1}), ("two", {"b": 2})])


class ResponsesStreamTest(unittest.TestCase):
    def test_mixed_calls(self) -> None:
        call = AnthropicStreamTest.call
        encoder = ResponsesStreamEncoder("m", {}, 0)
        chunks = [
            call(0, "", "one"), call(1, "", "two"), call(0, '{"a":'),
            call(1, '{"b":'), call(0, "1}"), call(1, "2}"),
        ]
        done = [
            json.loads(event.split("data: ", 1)[1])
            for events in [*map(encoder.feed, chunks), encoder.finish()]
            for event in events
            if "event: response.function_call_arguments.done" in event
        ]
        self.assertEqual([event["arguments"] for event in done], ['{"a":1}', '{"b":2}'])


class RouterTest(unittest.TestCase):
    def test_model_list_requested_from_two_threads(self) -> None:
        # The GUI runs every request in its own event loop.
        class Slow(AsyncGeneratorProvider, ProviderModelMixin):
            working = True
            default_model = "one"

            @classmethod
            async def get_models(cls, **kwargs: Any) -> list[str]:
                await asyncio.sleep(0.2)
                return ["one", "two"]

            @classmethod
            async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
                yield ""

        results: list[Any] = []

        def ask() -> None:
            try:
                results.append(tuple(asyncio.run(ProviderRouter.get_provider_models(Slow))))
            except BaseException as error:
                results.append(error)

        with patch.object(ProviderRouter, "_models_cache", {}), patch.object(
            ProviderRouter, "_models_refresh_tasks", {}
        ), patch.object(ProviderRouter, "save_caches", lambda: None):
            threads = [threading.Thread(target=ask) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(results, [("one", "two")] * 3)


class ExtensionRelayTest(unittest.IsolatedAsyncioTestCase):
    async def test_relay_in_the_same_process(self) -> None:
        """The relay runs in the API server, which also opens the sessions."""
        try:
            from aiohttp import WSMsgType, web

            from g4f.requests.cdp import CDPSession
        except ImportError as error:
            self.skipTest(str(error))
        closed: list[str] = []
        keys: set[Any] = set()

        async def new(request: Any) -> Any:
            keys.add(request.headers.get("g4f-api-key"))
            return web.json_response({"id": "tab1"})

        async def close(request: Any) -> Any:
            keys.add(request.headers.get("g4f-api-key"))
            closed.append(request.match_info["id"])
            return web.Response(text="ok")

        async def socket(request: Any) -> Any:
            keys.add(request.headers.get("g4f-api-key"))
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            async for message in ws:
                if message.type == WSMsgType.TEXT:
                    await ws.send_json({"id": json.loads(message.data)["id"], "result": {}})
            return ws

        app = web.Application()
        app.router.add_put("/json/new", new)
        app.router.add_get("/json/close/{id}", close)
        app.router.add_get("/v1/cdp/ws/{id}", socket)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.addAsyncCleanup(runner.cleanup)
        port = runner.addresses[0][1]
        from g4f.config import AppConfig

        with patch.dict(
            os.environ, {"G4F_API_PORT": str(port), "NO_PROXY": "*", "no_proxy": "*"}
        ), patch.object(AppConfig, "g4f_api_key", "server-key"):
            session = CDPSession()
            await asyncio.wait_for(session._start_via_extension(), 8)
            await asyncio.wait_for(session.close(), 8)
        self.assertEqual(closed, ["tab1"])
        self.assertEqual(keys, {"server-key"})


if __name__ == "__main__":
    unittest.main()
