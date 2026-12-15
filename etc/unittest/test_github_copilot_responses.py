"""GitHub Copilot: per-model API paths and the Responses API client."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from g4f.Provider.github.GithubCopilot import GithubCopilot
from g4f.Provider.template import OpenaiTemplate
from g4f.Provider.template.responses_api import (
    build_responses_request,
    read_responses_stream,
)
from g4f.errors import ResponseError
from g4f.providers.response import FinishReason, Reasoning, ToolCalls, Usage

MODELS = {
    "gpt-4.1": {"id": "gpt-4.1", "capabilities": {"type": "chat"}},
    "claude-x": {"id": "claude-x", "capabilities": {"type": "chat"},
                 "supported_endpoints": ["/v1/messages", "/chat/completions"]},
    "gpt-new": {"id": "gpt-new", "capabilities": {"type": "chat"},
                "supported_endpoints": ["/responses", "ws:/responses"]},
    "image-x": {"id": "image-x", "capabilities": {"type": "image"},
                "supported_endpoints": ["/v1/images/generations", "/v1/images/edits"]},
    "decide": {"id": "decide", "capabilities": {"type": "decisions"},
               "supported_endpoints": ["/v1/decisions"]},
    "text-embedding-3-small": {"id": "text-embedding-3-small",
                               "capabilities": {"type": "embeddings"}},
}


async def events(*items):
    for item in items:
        yield item


async def collect(generator):
    return [chunk async for chunk in generator]


class TestCopilotModelEndpoints(unittest.TestCase):
    def setUp(self):
        self._saved = GithubCopilot.models, GithubCopilot.image_models
        GithubCopilot.models = {}

    def tearDown(self):
        GithubCopilot.models, GithubCopilot.image_models = self._saved

    def load(self):
        def fake_get_models(cls, api_key=None, base_url=None, timeout=None):
            cls.models = {key: dict(value) for key, value in MODELS.items()}
            return cls.models
        with patch.object(OpenaiTemplate, "get_models", classmethod(fake_get_models)):
            return GithubCopilot.get_models(api_key="token", base_url="https://api.test")

    def test_non_chat_models_are_dropped(self):
        models = self.load()
        self.assertEqual(set(models), {"gpt-4.1", "claude-x", "gpt-new", "image-x"})
        self.assertEqual(GithubCopilot.image_models, ["image-x"])

    def test_undeclared_models_are_dropped(self):
        # /models lists models the account cannot call; both signals were
        # observed to answer 400 model_not_supported.
        def fake_get_models(cls, api_key=None, base_url=None, timeout=None):
            cls.models = {
                "usable": {"id": "usable", "capabilities": {"type": "chat"}},
                "hidden-but-usable": {
                    "id": "hidden-but-usable", "capabilities": {"type": "chat"},
                    "model_picker_enabled": False, "vendor": "OpenAI"},
                "policy-off": {
                    "id": "policy-off", "capabilities": {"type": "chat"},
                    "policy": {"state": "disabled"}, "vendor": "OpenAI"},
                "experimental": {
                    "id": "experimental", "capabilities": {"type": "chat"},
                    "model_picker_enabled": False, "vendor": "Experimental"},
            }
            return cls.models
        with patch.object(OpenaiTemplate, "get_models", classmethod(fake_get_models)):
            models = GithubCopilot.get_models(api_key="token", base_url="https://api.test")
        self.assertEqual(set(models), {"usable", "hidden-but-usable"})

    def test_endpoint_per_model(self):
        self.load()
        self.assertEqual(GithubCopilot.model_endpoint("gpt-4.1"), "/chat/completions")
        self.assertEqual(GithubCopilot.model_endpoint("claude-x"), "/chat/completions")
        self.assertEqual(GithubCopilot.model_endpoint("gpt-new"), "/responses")
        self.assertEqual(GithubCopilot.model_endpoint("image-x"), "/v1/images/generations")
        self.assertEqual(GithubCopilot.model_endpoint("unknown"), "/chat/completions")


class TestResponsesRequest(unittest.TestCase):
    def test_messages_tools_and_options(self):
        data = build_responses_request(
            "gpt-new",
            [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                ]},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "look", "arguments": {"q": 1}}},
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "a cat"},
            ],
            max_tokens=100,
            tools=[{"type": "function", "function": {
                "name": "look", "description": "Look", "parameters": {"type": "object"}}}],
            tool_choice={"type": "function", "function": {"name": "look"}},
            reasoning_effort="low",
            conversation=None,
        )
        self.assertEqual(data["instructions"], "Be brief.")
        self.assertEqual(data["input"], [
            {"role": "user", "content": [
                {"type": "input_text", "text": "What is this?"},
                {"type": "input_image", "image_url": "data:image/png;base64,AA"},
            ]},
            {"type": "function_call", "call_id": "call_1", "name": "look",
             "arguments": '{"q": 1}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "a cat"},
        ])
        self.assertEqual(data["tools"], [{"type": "function", "name": "look",
                                          "description": "Look",
                                          "parameters": {"type": "object"}}])
        self.assertEqual(data["tool_choice"], {"type": "function", "name": "look"})
        self.assertEqual(data["max_output_tokens"], 100)
        self.assertEqual(data["reasoning"], {"effort": "low"})
        self.assertTrue(data["stream"])
        self.assertFalse(data["store"])
        self.assertNotIn("conversation", data)


class TestResponsesStream(unittest.IsolatedAsyncioTestCase):
    async def test_text_reasoning_usage(self):
        chunks = await collect(read_responses_stream(events(
            {"type": "response.created"},
            {"type": "response.reasoning_summary_text.delta", "delta": "thinking"},
            {"type": "response.output_text.delta", "delta": "Hi"},
            {"type": "response.output_text.delta", "delta": " there"},
            {"type": "response.completed", "response": {
                "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}}},
            {"type": "response.output_text.delta", "delta": "ignored"},
        )))
        self.assertEqual("".join(c for c in chunks if isinstance(c, str)), "Hi there")
        self.assertEqual([c.token for c in chunks if isinstance(c, Reasoning) and c.token],
                         ["thinking"])
        usage = next(c for c in chunks if isinstance(c, Usage))
        self.assertEqual(usage.get_dict()["total_tokens"], 7)
        self.assertEqual(chunks[-1].reason, "stop")

    async def test_tool_calls(self):
        chunks = await collect(read_responses_stream(events(
            {"type": "response.output_item.done", "item": {
                "type": "function_call", "call_id": "call_9", "name": "get_weather",
                "arguments": '{"city":"Berlin"}'}},
            {"type": "response.completed", "response": {}},
        )))
        calls = next(c for c in chunks if isinstance(c, ToolCalls)).get_list()
        self.assertEqual(calls, [{"id": "call_9", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city":"Berlin"}'}}])
        self.assertEqual(next(c for c in chunks if isinstance(c, FinishReason)).reason,
                         "tool_calls")

    async def test_failed_raises(self):
        with self.assertRaisesRegex(ResponseError, "quota exceeded"):
            await collect(read_responses_stream(events(
                {"type": "response.failed", "response": {"error": {"message": "quota exceeded"}}},
            )))


if __name__ == "__main__":
    unittest.main()
