from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any
from unittest import mock

from g4f.Provider.needs_auth import GeminiCLI as gemini_cli_module
from g4f.Provider.needs_auth.GeminiCLI import GeminiCLIProvider
from g4f.providers.response import ImageResponse


class TestGeminiCLIMediaUrl(unittest.TestCase):
    def test_string_media_uses_its_own_url(self) -> None:
        # Previously the fileUri was taken from an unrelated local `image_url`,
        # raising UnboundLocalError when no image_url message part was seen.
        result = GeminiCLIProvider._messages_to_gemini_format(
            [{"role": "user", "content": "describe"}],
            [("https://example.com/cat.png", None)],
        )
        self.assertEqual(
            result[-1]["parts"][-1],
            {"fileData": {"mimeType": "image/png", "fileUri": "https://example.com/cat.png"}},
        )

    def test_string_media_ignores_earlier_image_url(self) -> None:
        messages = [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/other.jpg"}}],
        }]
        result = GeminiCLIProvider._messages_to_gemini_format(
            messages, [("https://example.com/dog.png", None)]
        )
        self.assertEqual(result[-1]["parts"][-1]["fileData"]["fileUri"], "https://example.com/dog.png")


class _FakeContent:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_any(self) -> Any:
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self.content = _FakeContent(chunks)

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeSession:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    def post(self, *args: Any, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(self._chunks)


class TestGeminiCLIFileData(unittest.TestCase):
    def test_file_data_part_yields_image_response(self) -> None:
        # ImageResponse(url) without alt raised TypeError.
        event = {"response": {"candidates": [{"content": {"parts": [
            {"fileData": {"fileUri": "https://example.com/out.png"}}
        ]}}]}}
        chunks = [f"data: {json.dumps(event)}\n\n".encode()]
        auth = mock.MagicMock()
        auth.initialize_auth = mock.AsyncMock()
        auth.get_access_token.return_value = "token"
        provider = GeminiCLIProvider(env={}, auth_manager=auth)

        async def run() -> list[Any]:
            with mock.patch.object(provider, "discover_project_id", mock.AsyncMock(return_value="p")), \
                 mock.patch.object(gemini_cli_module, "ClientSession", lambda **kw: _FakeSession(chunks)), \
                 mock.patch.object(gemini_cli_module, "raise_for_status", mock.AsyncMock()):
                return [item async for item in provider.stream_content(
                    "gemini-2.5-pro", [{"role": "user", "content": "draw"}]
                )]

        items = asyncio.run(run())
        images = [item for item in items if isinstance(item, ImageResponse)]
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].urls, "https://example.com/out.png")


if __name__ == "__main__":
    unittest.main()
