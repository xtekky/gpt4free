import unittest
from unittest.mock import AsyncMock, patch

import importlib

media_module = importlib.import_module(
    "g4f.Provider.needs_auth.hf.HuggingFaceMedia"
)
from g4f.Provider.needs_auth.hf.HuggingFaceMedia import HuggingFaceMedia
from g4f.providers.response import ImageResponse


class FakeResponse:
    status = 200
    ok = True
    headers = {"Content-Type": "application/json"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self):
        return {"images": ["https://example.com/image.png"]}


class FakeSession:
    calls = []

    def __init__(self, headers=None, proxy=None, timeout=None):
        self.headers = headers

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, url, json=None):
        FakeSession.calls.append(
            {"url": url, "json": json, "headers": self.headers}
        )
        return FakeResponse()


class TestHuggingFaceMediaRouter(unittest.IsolatedAsyncioTestCase):
    async def test_hf_inference_uses_router_endpoint(self):
        """api-inference.huggingface.co is decommissioned; HF Inference
        media calls must go to router.huggingface.co/hf-inference with
        the same inputs/parameters payload."""
        FakeSession.calls = []
        mapping = {
            "hf-inference": {
                "task": "text-to-image",
                "providerId": "org/model",
                "status": "live",
            }
        }
        with patch.object(
            HuggingFaceMedia, "get_mapping", new=AsyncMock(return_value=mapping)
        ), patch.object(media_module, "StreamSession", FakeSession):
            items = [
                item
                async for item in HuggingFaceMedia.create_async_generator(
                    "org/model:hf-inference",
                    [{"role": "user", "content": "a cat"}],
                    api_key="hf-test-token",
                )
            ]
        self.assertTrue(any(isinstance(item, ImageResponse) for item in items))
        self.assertEqual(len(FakeSession.calls), 1)
        call = FakeSession.calls[0]
        self.assertEqual(
            call["url"],
            "https://router.huggingface.co/hf-inference/models/org/model",
        )
        self.assertNotIn("api-inference.huggingface.co", call["url"])
        self.assertEqual(call["json"]["inputs"], "a cat")
        self.assertIn("seed", call["json"]["parameters"])
        self.assertEqual(
            call["headers"]["Authorization"], "Bearer hf-test-token"
        )


if __name__ == "__main__":
    unittest.main()
