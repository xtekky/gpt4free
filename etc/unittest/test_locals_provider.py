"""LocalProvider (gpt4all) keeps the caller's system message."""
from __future__ import annotations

import contextlib
import importlib
import sys
import types
import unittest
from unittest.mock import patch


class FakeGPT4All:
    sessions: list = []
    templates: list = []
    conversations: list = []
    generate_kwargs: list = []

    def __init__(self, **kwargs):
        pass

    @contextlib.contextmanager
    def chat_session(self, system_message, prompt_template):
        FakeGPT4All.sessions.append(system_message)
        FakeGPT4All.templates.append(prompt_template)
        yield

    def generate(self, conversation, streaming=False, callback=None, **kwargs):
        FakeGPT4All.conversations.append(conversation)
        FakeGPT4All.generate_kwargs.append(kwargs)
        return "ok"


class TestLocalProviderSystemMessage(unittest.TestCase):
    def setUp(self):
        FakeGPT4All.sessions = []
        FakeGPT4All.templates = []
        FakeGPT4All.conversations = []
        FakeGPT4All.generate_kwargs = []
        fake = types.ModuleType("gpt4all")
        fake.GPT4All = FakeGPT4All
        self.modules = patch.dict(sys.modules, {"gpt4all": fake})
        self.modules.start()
        sys.modules.pop("g4f.locals.provider", None)
        self.provider = importlib.import_module("g4f.locals.provider")
        self.provider.MODEL_LIST = {"tiny": {"path": "tiny.gguf"}}

    def tearDown(self):
        sys.modules.pop("g4f.locals.provider", None)
        self.modules.stop()

    def run_completion(self, messages):
        with patch.object(self.provider.os.path, "isfile", return_value=True):
            return list(self.provider.LocalProvider.create_completion("tiny", messages))

    def test_own_system_message_is_used(self):
        self.run_completion([
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "Hi"},
        ])
        self.assertEqual(FakeGPT4All.sessions, ["Answer in French."])

    def test_default_system_message_without_one(self):
        self.assertEqual(self.run_completion([{"role": "user", "content": "Hi"}]), ["ok"])
        self.assertIn("curious user", FakeGPT4All.sessions[0])


class TestSyncRaiseForStatus(unittest.TestCase):
    """Sync responses: ok must not raise (catalog load regression)."""

    def _response(self, status_code, text="[]"):
        response = types.SimpleNamespace(
            status_code=status_code,
            ok=status_code < 400,
            headers={"content-type": "application/json"},
            text=text,
        )
        return response

    def test_ok_response_does_not_raise(self):
        from g4f.requests.raise_for_status import raise_for_status

        self.assertIsNone(raise_for_status(self._response(200)))

    def test_error_response_raises(self):
        from g4f.errors import ResponseStatusError
        from g4f.requests.raise_for_status import raise_for_status

        with self.assertRaises(ResponseStatusError):
            raise_for_status(self._response(500, "boom"))


class TestLocalProviderCatalogTemplate(unittest.TestCase):
    """Catalog prompt template (Llama headers) must be used, not USER:."""

    def setUp(self):
        FakeGPT4All.sessions = []
        FakeGPT4All.templates = []
        FakeGPT4All.conversations = []
        FakeGPT4All.generate_kwargs = []
        fake = types.ModuleType("gpt4all")
        fake.GPT4All = FakeGPT4All
        self.modules = patch.dict(sys.modules, {"gpt4all": fake})
        self.modules.start()
        sys.modules.pop("g4f.locals.provider", None)
        self.provider = importlib.import_module("g4f.locals.provider")
        self.provider.MODEL_LIST = {
            "llama": {
                "path": "llama.gguf",
                "prompt": "<|start_header_id|>user<|end_header_id|>\n\n%1"
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n%2",
                "system": "<|start_header_id|>system<|end_header_id|>\n"
                "You are a helpful assistant.<|eot_id|>",
            }
        }

    def tearDown(self):
        sys.modules.pop("g4f.locals.provider", None)
        self.modules.stop()

    def test_catalog_template_and_system_framing(self):
        with patch.object(self.provider.os.path, "isfile", return_value=True):
            result = list(
                self.provider.LocalProvider.create_completion(
                    "llama",
                    [
                        {"role": "system", "content": "Reply with one command."},
                        {"role": "user", "content": "Expected result: show directory"},
                    ],
                    temperature=0.1,
                    max_tokens=64,
                )
            )
        self.assertEqual(result, ["ok"])
        self.assertIn("{0}", FakeGPT4All.templates[0])
        self.assertIn("start_header_id", FakeGPT4All.templates[0])
        self.assertNotIn("USER:", FakeGPT4All.templates[0])
        # Single user turn passed raw, no ROLE: prefix double-wrap.
        self.assertEqual(
            FakeGPT4All.conversations, ["Expected result: show directory"]
        )
        # Caller instruction inside the model's system framing.
        self.assertIn("Reply with one command.", FakeGPT4All.sessions[0])
        self.assertIn("start_header_id|>system", FakeGPT4All.sessions[0])
        self.assertEqual(
            FakeGPT4All.generate_kwargs, [{"temp": 0.1, "max_tokens": 64}]
        )
