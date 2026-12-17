"""Meta Muse provider (official Model API, api.meta.ai).

The muse.ai agent has no official public API; this provider talks
to Meta's OpenAI-compatible Model API with the user's own key.
All transport is faked; no network access, no live generation.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from g4f.Provider import ProviderLoader
from g4f.errors import MissingAuthError
from g4f.tools.auth import AuthManager

OPENAI_TEMPLATE_MODULE = importlib.import_module("g4f.Provider.template.OpenaiTemplate")
Muse = ProviderLoader.from_name("Muse")


class TestMuseProvider(unittest.TestCase):
    def test_registration(self):
        self.assertIn("Muse", ProviderLoader.names)
        self.assertIs(ProviderLoader.from_name("muse"), Muse)
        self.assertEqual(Muse.base_url, "https://api.meta.ai/v1")
        self.assertTrue(Muse.needs_auth)
        self.assertTrue(Muse.models_needs_auth)
        self.assertEqual(Muse.default_model, "muse-spark-1.3")

    def test_static_models_and_aliases(self):
        models = Muse.get_models()
        self.assertEqual(
            models,
            [
                "muse-spark-1.3",
                "muse-wonder-1.0",
                "muse-spark-1.2",
                "muse-spark-1.1",
                "muse-ember-1.1",
                "muse-ember-1.0",
            ],
        )
        # Contributor variants were removed from Model API 2026-12-16.
        for alias, target in Muse.model_aliases.items():
            self.assertIn(target, models, alias)
        self.assertNotIn("muse-spark-1.3-contributor", models)

    def test_environment_keys(self):
        with patch.dict(os.environ, {"MODEL_API_KEY": "sk-model"}, clear=True):
            self.assertEqual(AuthManager.load_api_key(Muse), "sk-model")
        with patch.dict(os.environ, {"MUSE_API_KEY": "sk-muse"}, clear=True):
            self.assertEqual(AuthManager.load_api_key(Muse), "sk-muse")

    def test_generation_requires_a_key(self):
        async def collect():
            return [
                chunk
                async for chunk in Muse.create_async_generator(
                    Muse.default_model,
                    [{"role": "user", "content": "hi"}],
                )
            ]

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingAuthError):
                asyncio.run(collect())

    @patch.object(OPENAI_TEMPLATE_MODULE, "StreamSession")
    def test_generation_posts_to_model_api(self, session_type):
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        response = MagicMock(status=200, headers={"content-type": "application/json"})
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        response.json = AsyncMock(
            return_value={
                "model": "muse-spark-1.3",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        session.post.return_value = response
        session_type.return_value = session

        async def collect():
            return [
                chunk
                async for chunk in Muse.create_async_generator(
                    "muse-spark-1.3-contributor",
                    [{"role": "user", "content": "Reply OK"}],
                    api_key="sk-test",
                    stream=False,
                )
            ]

        chunks = asyncio.run(collect())
        self.assertTrue(chunks)
        self.assertEqual(
            session.post.call_args.args[0],
            "https://api.meta.ai/v1/chat/completions",
        )
        # Dead contributor ID is rewritten to the Standard model.
        self.assertEqual(
            session.post.call_args.kwargs["json"]["model"], "muse-spark-1.3"
        )


if __name__ == "__main__":
    unittest.main()
