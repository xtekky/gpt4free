"""Regression tests for bugs found while making misc providers mypy --strict clean."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from g4f.providers.response import ImageResponse

try:
    from g4f.Provider.needs_auth import Antigravity as antigravity_module
    from g4f.Provider.needs_auth.Antigravity import AntigravityProvider
    has_antigravity = True
except ImportError:  # pragma: no cover - optional dependencies missing
    has_antigravity = False


class _FakeStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def iter_any(self) -> Any:
        for chunk in self._chunks:
            yield chunk


class _FakeResponse:
    ok = True
    status = 200

    def __init__(self, chunks: list[bytes]) -> None:
        self.content = _FakeStream(chunks)

    async def __aenter__(self) -> "_FakeResponse":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


class _FakeSession:
    def __init__(self, response: _FakeResponse, *args: Any, **kwargs: Any) -> None:
        self._response = response

    async def __aenter__(self) -> "_FakeSession":
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    def post(self, url: str, json: Any = None) -> _FakeResponse:
        return self._response


@unittest.skipUnless(has_antigravity, "Antigravity dependencies are not installed")
class TestAntigravityFileDataImage(unittest.IsolatedAsyncioTestCase):
    async def test_file_data_part_yields_image_response(self) -> None:
        # ImageResponse needs an alt text; it used to be created with only the
        # URL, so every fileData part raised TypeError mid-stream.
        event = {
            "response": {
                "candidates": [{
                    "content": {"parts": [{"fileData": {"fileUri": "https://example.com/a.png"}}]},
                    "finishReason": "STOP",
                }]
            }
        }
        response = _FakeResponse([f"data: {json.dumps(event)}\n\n".encode()])
        manager = MagicMock()
        manager.initialize_auth = AsyncMock()
        manager.get_access_token.return_value = "token"
        manager.get_working_base_url.return_value = "https://example.invalid/v1internal"
        provider = AntigravityProvider(
            env={"ANTIGRAVITY_PROJECT_ID": "project"}, auth_manager=manager
        )
        messages = [{"role": "user", "content": "draw a cat"}]
        with patch.object(
            antigravity_module, "ClientSession",
            side_effect=lambda *a, **k: _FakeSession(response),
        ), patch.object(antigravity_module, "get_connector", return_value=None):
            chunks = [
                chunk async for chunk in provider.stream_content(
                    "gemini-3-flash", messages  # type: ignore[arg-type]
                )
            ]
        images = [chunk for chunk in chunks if isinstance(chunk, ImageResponse)]
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].urls, "https://example.com/a.png")
        self.assertEqual(images[0].alt, "draw a cat")


if __name__ == "__main__":
    unittest.main()
