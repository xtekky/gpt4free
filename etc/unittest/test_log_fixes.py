"""Regression tests for bugs found in a production g4f.log (9.2.x)."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import g4f.api
from g4f.client import AsyncImages
from g4f.client.stubs import ChatCompletionMessage
from g4f.errors import RateLimitError


class TestQuotaNotSupported(unittest.TestCase):
    def test_base_get_quota_answers_501_without_traceback(self):
        class NoQuota:
            async def get_quota(self, api_key=None):
                raise NotImplementedError("Quota URL is not defined for this provider.")

        client = TestClient(g4f.api.create_app())
        with patch("g4f.api.AbstractClientFactory.create_provider", return_value=NoQuota()), \
                patch("g4f.api._log_exception") as log_exception:
            response = client.get("/api/NoQuota/quota")
        self.assertEqual(response.status_code, 501)
        log_exception.assert_not_called()


class TestImageProviderInBody(unittest.TestCase):
    def test_provider_in_body_is_not_passed_twice(self):
        seen = {}

        async def fake_generate(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop")

        client = TestClient(g4f.api.create_app())
        with patch("g4f.api.AbstractClientFactory.create_provider", return_value=object()), \
                patch.object(AsyncImages, "generate", side_effect=fake_generate):
            client.post("/v1/images/generations", json={"prompt": "cat", "provider": "Dummy"})
        # Before the fix this raised TypeError ("multiple values for keyword
        # argument 'provider'") before generate() was reached.
        self.assertIn("provider", seen)
        self.assertEqual(seen["prompt"], "cat")


class TestNullContent(unittest.TestCase):
    def test_none_content_serializes_as_null(self):
        message = ChatCompletionMessage.model_construct(None)
        self.assertIn('"content":null', message.model_dump_json())


class FakeResponse:
    status = 402
    headers = {"content-type": "application/json; charset=utf-8"}
    url = "https://image.pollinations.ai/prompt/cat"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, *args, **kwargs):
        return FakeResponse()


class TestPollinationsImageError(unittest.IsolatedAsyncioTestCase):
    async def test_fetch_error_is_the_error_raised(self):
        from g4f.Provider.free import Pollinations as module

        async def raise_limit(response):
            raise RateLimitError("Free limit reached: 1 image every 45 seconds per IP.")

        # The old code also queued "Unexpected content type" for the error's
        # JSON body; set ordering decided which one was raised. Repeat so the
        # old behaviour fails reliably.
        real_sleep = asyncio.sleep

        async def fast_sleep(_delay, *args, **kwargs):
            # Must still yield, or the polling loop starves get_image().
            await real_sleep(0)

        for _ in range(8):
            with patch.object(module, "ClientSession", FakeSession), \
                    patch.object(module, "raise_for_status", raise_limit), \
                    patch("asyncio.sleep", fast_sleep):
                with self.assertRaises(RateLimitError):
                    async for _chunk in module.Pollinations._generate_image(
                        model="flux", alias="flux", prompt="cat", media=None, proxy=None,
                        aspect_ratio=None, width=None, height=None, seed=None, cache=None,
                        nologo=True, private=False, enhance=False, safe=False,
                        transparent=False, n=1, api_key=None,
                    ):
                        pass


if __name__ == "__main__":
    unittest.main()
