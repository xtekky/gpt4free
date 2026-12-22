"""CreateImagesProvider replaces each <img data-prompt> tag with its image."""
from __future__ import annotations

import unittest

from g4f.providers.create_images import CreateImagesProvider


class FakeChatProvider:
    __name__ = "FakeChat"
    url = "https://example.invalid"
    working = True
    supports_stream = False

    @staticmethod
    async def create_async(model, messages, **kwargs):
        return 'One <img data-prompt="cat"> and <img data-prompt="dog">.'


class TestCreateImagesAsync(unittest.IsolatedAsyncioTestCase):
    async def test_each_prompt_gets_its_own_image(self):
        async def create_image(prompt: str) -> str:
            return f"[{prompt}.png]"

        provider = CreateImagesProvider(
            FakeChatProvider, lambda prompt: [], create_image, include_placeholder=False
        )
        response = await provider.create_async("model", [{"role": "user", "content": "hi"}])
        self.assertEqual(response, "One [cat.png] and [dog.png].")
