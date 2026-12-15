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

    def __init__(self, **kwargs):
        pass

    @contextlib.contextmanager
    def chat_session(self, system_message, prompt_template):
        FakeGPT4All.sessions.append(system_message)
        yield

    def generate(self, conversation, streaming=False, callback=None):
        return "ok"


class TestLocalProviderSystemMessage(unittest.TestCase):
    def setUp(self):
        FakeGPT4All.sessions = []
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
