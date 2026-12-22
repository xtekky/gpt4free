"""AsyncAuthedProvider logs in with the default on_auth_async."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from g4f.errors import MissingAuthError
from g4f.providers.base_provider import AsyncAuthedProvider
from g4f.providers.response import AuthResult


class KeyProvider(AsyncAuthedProvider):
    working = True
    calls: list = []

    @classmethod
    async def create_authed(cls, model, messages, auth_result, **kwargs):
        cls.calls.append(auth_result)
        yield "hello"


class NoCredentialsProvider(AsyncAuthedProvider):
    working = True

    @classmethod
    async def on_auth_async(cls, **kwargs):
        yield "logging in"

    @classmethod
    async def create_authed(cls, model, messages, auth_result, **kwargs):
        yield "unreachable"


class TestAsyncAuthedProvider(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = patch(
            "g4f.providers.base_provider.get_cookies_dir", return_value=self.tmp.name
        )
        self.dir.start()
        KeyProvider.calls = []

    def tearDown(self):
        self.dir.stop()
        self.tmp.cleanup()

    async def collect(self, provider, **kwargs):
        return [
            chunk
            async for chunk in provider.create_async_generator(
                "model", [{"role": "user", "content": "hi"}], **kwargs
            )
        ]

    async def test_default_login_with_api_key(self):
        self.assertEqual(await self.collect(KeyProvider, api_key="key"), ["hello"])
        self.assertEqual(len(KeyProvider.calls), 1)
        self.assertIsInstance(KeyProvider.calls[0], AuthResult)
        self.assertTrue(Path(KeyProvider.get_cache_file()).exists())

    async def test_default_login_without_api_key(self):
        with self.assertRaises(MissingAuthError):
            await self.collect(KeyProvider)

    async def test_login_without_credentials(self):
        with self.assertRaises(MissingAuthError):
            await self.collect(NoCredentialsProvider)
