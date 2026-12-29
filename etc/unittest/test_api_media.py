"""API server: media files, converted pages, speech and conversations."""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

import g4f.api
from g4f.config import AppConfig
from g4f.providers.base_provider import AsyncGeneratorProvider, ProviderModelMixin
from g4f.providers.response import JsonConversation


class Speaker(AsyncGeneratorProvider, ProviderModelMixin):
    """A provider that answers with text only and remembers its conversation."""

    working = True
    default_model = "speaker"
    seen: list[Any] = []
    closed = 0

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        conversation = kwargs.get("conversation")
        cls.seen.append(getattr(conversation, "turn", None))
        try:
            yield "text"
            yield " and more"
            yield JsonConversation(turn=(getattr(conversation, "turn", None) or 0) + 1)
        finally:
            cls.closed += 1


class ApiCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        Speaker.seen = []
        for patcher in (
            patch.object(AppConfig, "gui", False),
            patch.object(AppConfig, "g4f_api_key", None),
            patch.object(g4f.api, "get_media_dir", lambda: str(self.dir)),
            patch.object(
                g4f.api.AbstractClientFactory, "create_provider", return_value=Speaker
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(g4f.api.create_app(), raise_app_exceptions=False),
            base_url="http://localhost",
        )
        self.addAsyncCleanup(self.client.aclose)


class MediaTest(ApiCase):
    async def test_part_of_a_video(self) -> None:
        # Browsers seek with Range requests; Safari plays no video without them.
        (self.dir / "1_cat.mp4").write_bytes(bytes(range(100)))
        response = await self.client.get("/media/1_cat.mp4", headers={"Range": "bytes=10-19"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, bytes(range(10, 20)))
        self.assertEqual(response.headers["content-range"], "bytes 10-19/100")
        self.assertEqual(response.headers["content-type"], "video/mp4")

    async def test_whole_file_and_cache(self) -> None:
        (self.dir / "1_cat.mp4").write_bytes(b"x" * 70000)
        response = await self.client.get("/media/1_cat.mp4")
        self.assertEqual((response.status_code, len(response.content)), (200, 70000))
        self.assertEqual(response.headers["content-length"], "70000")
        self.assertEqual(response.headers["accept-ranges"], "bytes")
        self.assertNotIn("attachment", response.headers.get("content-disposition", ""))
        again = await self.client.get(
            "/media/1_cat.mp4", headers={"If-None-Match": response.headers["etag"]}
        )
        self.assertEqual(again.status_code, 304)

    async def test_screenshot_of_the_browser_tool(self) -> None:
        # The address that browser_screenshot returns.
        (self.dir / "screenshots").mkdir()
        (self.dir / "screenshots" / "mcp_1_example.com.png").write_bytes(b"png")
        response = await self.client.get("/screenshot/mcp_1_example.com.png")
        self.assertEqual((response.status_code, response.content), (200, b"png"))
        self.assertEqual(response.headers["content-type"], "image/png")

    async def test_missing_file(self) -> None:
        self.assertEqual((await self.client.get("/media/1_dog.mp4")).status_code, 404)


class PageTest(ApiCase):
    async def test_a_slow_page_does_not_stop_the_server(self) -> None:
        class Slow:
            def __init__(self, **options: Any) -> None:
                pass

            def convert_url(self, url: str) -> Any:
                time.sleep(0.5)
                return type("Result", (), {"text_content": "text", "title": "T"})()

        converter = types.ModuleType("g4f.integration.markitdown")
        setattr(converter, "MarkItDown", Slow)
        with patch.dict(sys.modules, {converter.__name__: converter}), patch.object(
            g4f.api, "is_safe_url", lambda url: True
        ):
            for path in ("/text/https://example.com", "/markitdown/https://example.com"):
                with self.subTest(path):
                    page = asyncio.ensure_future(self.client.get(path))
                    await asyncio.sleep(0.1)
                    start = time.monotonic()
                    await self.client.get("/v1")
                    self.assertLess(time.monotonic() - start, 0.3)
                    self.assertFalse(page.done())
                    self.assertEqual((await page).status_code, 200)


class SpeechTest(ApiCase):
    async def test_answer_without_audio_is_an_error(self) -> None:
        response = await self.client.post("/v1/audio/speech", json={"input": "Hi"})
        self.assertEqual(response.status_code, 500)
        self.assertIn("audio", response.json()["error"]["message"])


class KeyTest(ApiCase):
    async def test_key_with_other_letters_is_refused(self) -> None:
        with patch.object(AppConfig, "g4f_api_key", "secret"):
            for headers in (
                {"g4f-api-key": "ключ".encode()}, {"x-api-key": "ключ".encode()},
                {"Authorization": "Bearer ключ".encode()},
            ):
                with self.subTest(headers):
                    response = await self.client.get("/v1/providers", headers=headers)
                    self.assertIn(response.status_code, (401, 403))


class ConversationTest(ApiCase):
    async def chat(self, stream: bool, **kwargs: Any) -> None:
        response = await self.client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": stream, "provider": "Speaker", **kwargs,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)

    async def test_conversation_id_continues_the_conversation(self) -> None:
        for stream in (False, True):
            with self.subTest(stream=stream):
                Speaker.seen = []
                for _ in range(3):
                    await self.chat(stream, conversation_id=f"c-{stream}")
                await self.chat(stream, conversation_id=f"other-{stream}")
                self.assertEqual(Speaker.seen, [None, 1, 2, None])


class StreamTest(ApiCase):
    async def test_closing_the_stream_stops_the_provider(self) -> None:
        captured: list[Any] = []
        real = g4f.api.StreamingResponse

        def capture(content: Any, *args: Any, **kwargs: Any) -> Any:
            captured.append(content)
            return real(iter([]), *args, **kwargs)

        async def connected(request: Any) -> bool:
            return False

        for reads in (1, 2):
            with self.subTest(reads=reads), patch.object(
                g4f.api, "StreamingResponse", capture
            ), patch.object(g4f.api.Request, "is_disconnected", connected):
                Speaker.closed = 0
                await self.client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
                )
                stream = captured[-1]
                for _ in range(reads):
                    self.assertTrue((await stream.__anext__()).startswith("data: {"))
                # Raised "async generator ignored GeneratorExit".
                await stream.aclose()
                self.assertEqual(Speaker.closed, 1)


if __name__ == "__main__":
    unittest.main()
