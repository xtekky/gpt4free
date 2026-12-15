"""Regressions found while typing the providers."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from g4f.providers.response import RawResponse


class TestRawResponse(unittest.TestCase):
    def test_str_is_empty(self):
        response = RawResponse(type="usage", total_tokens=3)
        self.assertEqual(str(response), "")
        self.assertEqual(response.get_dict(), {"type": "usage", "total_tokens": 3})


class TestCohereModels(unittest.TestCase):
    def test_get_models_loads_stored_api_key(self):
        from g4f.Provider.needs_auth.Cohere import Cohere

        reply = MagicMock()
        reply.json.return_value = {
            "models": [{"name": "command-a", "endpoints": ["chat"], "supports_vision": True}]
        }
        with patch.object(Cohere, "models", []), \
             patch.object(Cohere, "vision_models", []), \
             patch("g4f.Provider.needs_auth.Cohere.AuthManager.load_api_key", return_value="stored") as load, \
             patch("g4f.Provider.needs_auth.Cohere.requests.get", return_value=reply) as get:
            self.assertEqual(Cohere.get_models(), ["command-a"])
            self.assertEqual(Cohere.vision_models, ["command-a"])
        load.assert_called_once()
        self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer stored"})
