"""A client that goes away must stop the provider loop.

Runs a real uvicorn server, because the ASGI test clients do not model a
connection that is dropped in the middle of a request.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
import unittest
import urllib.request
from typing import Any, AsyncIterator
from unittest.mock import patch

from g4f.providers.base_provider import AsyncGeneratorProvider

try:
    import aiohttp
    import uvicorn
    from g4f.api import create_app
    from g4f.config import AppConfig

    has_api = True
except ImportError:
    has_api = False


class EndlessProvider(AsyncGeneratorProvider):
    """Yields until closed; ``silent`` waits forever before the first chunk."""

    working = True
    supports_stream = True
    silent = False
    chunks = 0
    started = threading.Event()
    stopped = threading.Event()

    @classmethod
    def reset(cls, silent: bool) -> None:
        cls.silent = silent
        cls.chunks = 0
        cls.started = threading.Event()
        cls.stopped = threading.Event()

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> AsyncIterator[str]:
        started, stopped = cls.started, cls.stopped
        started.set()
        try:
            if cls.silent:
                await asyncio.sleep(3600)
            while True:
                cls.chunks += 1
                yield "chunk "
                await asyncio.sleep(0.01)
        finally:
            # Cleanup that awaits must be able to finish as well.
            await asyncio.sleep(0)
            stopped.set()


@unittest.skipUnless(has_api, "api requirements not installed")
class TestClientDisconnect(unittest.TestCase):
    server: Any
    thread: threading.Thread
    port: int
    patches: list[Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.patches = [
            patch("g4f.client.factory.AbstractClientFactory.create_provider", return_value=EndlessProvider),
            patch.object(AppConfig, "gui", True),
            patch.object(AppConfig, "g4f_api_key", None),
            patch.object(AppConfig, "demo", False),
        ]
        for item in cls.patches:
            item.start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cls.port = sock.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(
            create_app(), host="127.0.0.1", port=cls.port, log_level="critical", lifespan="off"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 20
        while not cls.server.started and time.time() < deadline:
            time.sleep(0.05)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.server.force_exit = True
        cls.thread.join(10)
        for item in cls.patches:
            item.stop()

    def abort(self, path: str, stream: bool, silent: bool, padding: int = 0) -> None:
        EndlessProvider.reset(silent)
        body = json.dumps({
            "model": "test", "provider": "EndlessProvider", "stream": stream,
            "messages": [{"role": "user", "content": f"hello {time.time()}"}],
            "max_tokens": 1000000, "padding": "x" * padding,
        }).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as sock:
            sock.sendall(
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            if not EndlessProvider.started.wait(10):
                self.fail(f"provider was not called: {sock.recv(4096)!r}")
            if stream and not silent:
                self.assertIn(b" 200 ", sock.recv(4096))
            time.sleep(0.3)
            self.assertFalse(EndlessProvider.stopped.is_set())
        self.assertTrue(EndlessProvider.stopped.wait(5), "provider kept running after the client left")
        count = EndlessProvider.chunks
        time.sleep(0.1)
        self.assertEqual(EndlessProvider.chunks, count)

    def test_backend_api_streaming(self) -> None:
        self.abort("/backend-api/v2/conversation", stream=True, silent=False)

    def test_backend_api_waiting_for_first_chunk(self) -> None:
        self.abort("/backend-api/v2/conversation", stream=True, silent=True)

    def test_backend_api_large_request(self) -> None:
        self.abort("/backend-api/v2/conversation", stream=True, silent=True, padding=2_000_000)

    def test_backend_api_serves_after_many_aborts(self) -> None:
        # a2wsgi has 10 worker threads; none may stay blocked.
        for _ in range(12):
            self.abort("/backend-api/v2/conversation", stream=True, silent=False)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/backend-api/v2/version?cache=true", timeout=10) as response:
            self.assertEqual(response.status, 200)

    def socket_abort(self, silent: bool, how: str) -> None:
        async def run() -> None:
            EndlessProvider.reset(silent)
            async with aiohttp.ClientSession() as session:
                ws = await session.ws_connect(f"http://127.0.0.1:{self.port}/backend-api/v2/ws")
                await ws.send_json({"type": "hello", "headers": {}})
                self.assertEqual((await ws.receive_json())["type"], "hello")
                await ws.send_json({
                    "type": "request", "id": "1", "method": "POST", "path": "/backend-api/v2/conversation",
                    "headers": {"content-type": "application/json"},
                    "body": json.dumps({"model": "test", "provider": "EndlessProvider",
                                        "messages": [{"role": "user", "content": f"hi {time.time()}"}]}),
                })
                self.assertTrue(await asyncio.to_thread(EndlessProvider.started.wait, 10))
                await asyncio.sleep(0.3)
                self.assertFalse(EndlessProvider.stopped.is_set())
                if how == "cancel":
                    await ws.send_json({"type": "cancel", "id": "1"})
                elif how == "close":
                    await ws.close()
                else:  # the network is gone: no close frame
                    transport = ws.get_extra_info("socket") and ws._writer.transport
                    transport.abort()
                self.assertTrue(await asyncio.to_thread(EndlessProvider.stopped.wait, 5),
                                f"provider kept running after {how}")
                if how == "cancel":
                    # The socket stays usable for the next request.
                    await ws.send_json({"type": "ping"})
                    while (await ws.receive_json(timeout=5))["type"] != "pong":
                        pass
                    await ws.close()

        asyncio.run(run())

    def test_backend_socket(self) -> None:
        for how in ("cancel", "close", "drop"):
            for silent in (False, True):
                with self.subTest(how=how, silent=silent):
                    self.socket_abort(silent, how)

    def test_backend_socket_serves_after_many_aborts(self) -> None:
        # a2wsgi has 10 worker threads; none may stay blocked.
        for _ in range(12):
            self.socket_abort(False, "cancel")

    def test_chat_completions_streaming(self) -> None:
        self.abort("/v1/chat/completions", stream=True, silent=False)

    def test_chat_completions_waiting_for_first_chunk(self) -> None:
        self.abort("/v1/chat/completions", stream=True, silent=True)

    def test_chat_completions_without_streaming(self) -> None:
        self.abort("/v1/chat/completions", stream=False, silent=False)

    def test_messages_waiting_for_first_chunk(self) -> None:
        self.abort("/v1/messages", stream=True, silent=True)

    def test_messages_without_streaming(self) -> None:
        self.abort("/v1/messages", stream=False, silent=False)


if __name__ == "__main__":
    unittest.main()
