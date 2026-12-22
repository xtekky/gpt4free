"""Regression tests: non-streaming tool calls and empty reasoning markers.

Providers stream tool calls as OpenAI style fragments.  The non-streaming
client used to keep only the *last* fragment, so the harness APIs returned
tool calls without a name and with truncated arguments.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from g4f.client import AsyncClient, Client
from g4f.client.helper import merge_tool_calls
from g4f.providers.base_provider import AsyncGeneratorProvider
from g4f.providers.response import FinishReason, Reasoning, ToolCalls, Usage


class FragmentedToolCallProvider(AsyncGeneratorProvider):
    working = True
    supports_native_tools = True
    use_stream_timeout = False

    @classmethod
    async def create_async_generator(cls, model, messages, stream=True, **kwargs):
        yield Reasoning("Thinking.")
        yield Reasoning(status="")  # end-of-thinking marker (OpenaiTemplate)
        yield "Running it."
        yield ToolCalls([{"index": 0, "id": "call_1", "type": "function",
                          "function": {"name": "Bash", "arguments": ""}}])
        yield ToolCalls([{"index": 0, "function": {"arguments": "{\"command\""}}])
        yield ToolCalls([{"index": 0, "function": {"arguments": ": \"ls\"}"}}])
        yield ToolCalls([{"index": 1, "id": "call_2", "type": "function",
                          "function": {"name": "Read", "arguments": "{\"path\": \"a\"}"}}])
        yield Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7)
        yield FinishReason("tool_calls")


class TestMergeToolCalls(unittest.TestCase):
    def test_fragments_are_joined(self):
        calls = merge_tool_calls(None, [{"index": 0, "id": "a", "function": {"name": "f", "arguments": ""}}])
        calls = merge_tool_calls(calls, [{"index": 0, "function": {"arguments": "{\"x\":"}}])
        calls = merge_tool_calls(calls, [{"index": 0, "function": {"arguments": "1}"}}])
        calls = merge_tool_calls(calls, [{"index": 1, "id": "b", "function": {"name": "g", "arguments": {"y": 2}}}])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["function"], {"name": "f", "arguments": "{\"x\":1}"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"y": 2})

    def test_complete_calls_without_index_are_appended(self):
        calls = merge_tool_calls(None, [{"id": "a", "function": {"name": "f", "arguments": "{}"}}])
        calls = merge_tool_calls(calls, [{"id": "b", "function": {"name": "g", "arguments": "{}"}}])
        self.assertEqual([c["id"] for c in calls], ["a", "b"])

    def test_cumulative_provider_replaces(self):
        first = [{"index": 0, "id": "a", "function": {"name": "f", "arguments": "{\"x\":"}}]
        final = [{"index": 0, "id": "a", "function": {"name": "f", "arguments": "{\"x\":1}"}}]
        calls = merge_tool_calls(merge_tool_calls(None, first), final)
        self.assertEqual(calls, final)

    def test_single_complete_list_is_unchanged(self):
        full = [{"index": 0, "id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"index": 1, "id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]
        self.assertEqual(merge_tool_calls(None, full), full)


    def test_late_id_fills_the_same_index_without_mutating_prior_call(self):
        first = [{"index": 2, "function": {"name": "sample", "arguments": "{"}}]
        merged = merge_tool_calls(first, [{
            "index": 2, "id": "late", "type": "function", "function": {"arguments": "}"},
        }])
        self.assertEqual(first[0]["function"]["arguments"], "{")
        self.assertNotIn("id", first[0])
        self.assertEqual(merged, [{
            "index": 2, "id": "late", "type": "function",
            "function": {"name": "sample", "arguments": "{}"},
        }])

    def test_incremental_update_does_not_change_the_prior_message(self):
        first = [{"index": 0, "id": "one", "function": {"name": "f", "arguments": "{"}}]
        merged = merge_tool_calls(first, [{"index": 0, "function": {"arguments": "}"}}])
        self.assertEqual(merged[0]["function"]["arguments"], "{}")
        self.assertEqual(first[0]["function"]["arguments"], "{")

    def test_cumulative_update_keeps_index_and_type(self):
        first = [{"index": 2, "id": "a", "type": "function",
                  "function": {"name": "f", "arguments": "{"}}]
        final = [{"id": "a", "function": {"name": "f", "arguments": "{}"}}]
        merged = merge_tool_calls(first, final)
        self.assertEqual(merged, [{"index": 2, "type": "function", **final[0]}])


class TestToolCallDeltas(unittest.IsolatedAsyncioTestCase):
    async def test_fragmented_header_and_empty_deltas(self):
        class Provider(AsyncGeneratorProvider):
            working = True

            @classmethod
            async def create_async_generator(cls, **kwargs):
                yield ToolCalls([])
                yield ToolCalls([{"id": "a", "index": 0, "type": "function"}])
                yield ToolCalls([{"index": 0, "function": {"name": "sample", "arguments": "{}"}}])

        for client in (Client, AsyncClient):
            with self.subTest(client=client.__name__):
                stream = client(provider=Provider).chat.completions.stream("test", "mock")
                chunks = [c async for c in stream] if client is AsyncClient else list(stream)
                header, body, final = [chunk.choices[0] for chunk in chunks]
                self.assertEqual(header.delta.tool_calls[0].id, "a")
                self.assertIsNone(header.delta.tool_calls[0].function)
                self.assertEqual(body.delta.tool_calls[0].function.name, "sample")
                self.assertEqual(final.finish_reason, "tool_calls")

    async def test_explicit_terminal_reason_wins_and_payload_is_unchanged(self):
        class Provider(AsyncGeneratorProvider):
            working = True

            @classmethod
            async def create_async_generator(cls, **kwargs):
                yield ToolCalls([{"index": 0, "id": "a", "type": "function", "function": fn}])
                yield FinishReason("length")

        for client in (Client, AsyncClient):
            for value in (False, 0, []):
                with self.subTest(client=client.__name__, value=value):
                    fn = {"name": "sample", "arguments": value}
                    stream = client(provider=Provider).chat.completions.stream("test", "mock")
                    chunks = [c async for c in stream] if client is AsyncClient else list(stream)
                    call = chunks[0].choices[0].delta.tool_calls[0]
                    self.assertEqual(call.function.arguments, json.dumps(value))
                    self.assertIs(fn["arguments"], value)
                    self.assertEqual(chunks[-1].choices[0].finish_reason, "length")


class TestClientNonStreamToolCalls(unittest.TestCase):
    def check(self, result):
        message = result.choices[0].message
        calls = [(tc.function.name, json.loads(tc.function.arguments)) for tc in message.tool_calls]
        self.assertEqual(calls, [("Bash", {"command": "ls"}), ("Read", {"path": "a"})])
        self.assertEqual(result.choices[0].finish_reason, "tool_calls")
        self.assertEqual(message.reasoning, "Thinking.")

    def test_sync_client(self):
        result = Client(provider=FragmentedToolCallProvider).chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}])
        self.check(result)

    def test_async_client(self):
        import asyncio

        async def run():
            return await AsyncClient(provider=FragmentedToolCallProvider).chat.completions.create(
                model="m", messages=[{"role": "user", "content": "hi"}])
        self.check(asyncio.run(run()))

    def test_stream_has_no_empty_reasoning_delta(self):
        chunks = list(Client(provider=FragmentedToolCallProvider).chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}], stream=True))
        reasoning = [c.choices[0].delta.reasoning for c in chunks
                     if getattr(c.choices[0].delta, "reasoning", None) is not None]
        self.assertEqual(reasoning, ["Thinking."])


try:
    from fastapi.testclient import TestClient
    from g4f.api import create_app
    from g4f.config import AppConfig
    has_api = True
except ImportError:  # requirements-min: no fastapi
    has_api = False


@unittest.skipUnless(has_api, "fastapi is not installed")
class TestHarnessApiNonStreamToolCalls(unittest.TestCase):
    def setUp(self):
        for name, value in (("provider", FragmentedToolCallProvider), ("g4f_api_key", None)):
            p = patch.object(AppConfig, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(create_app())

    def test_messages(self):
        data = self.client.post("/v1/messages", json={
            "model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "Bash", "input_schema": {"type": "object"}}]}).json()
        tools = [(b["name"], b["input"]) for b in data["content"] if b["type"] == "tool_use"]
        self.assertEqual(tools, [("Bash", {"command": "ls"}), ("Read", {"path": "a"})])
        self.assertEqual(data["stop_reason"], "tool_use")
        thinking = [b["thinking"] for b in data["content"] if b["type"] == "thinking"]
        self.assertEqual(thinking, ["Thinking."])

    def test_responses(self):
        data = self.client.post("/v1/responses", json={
            "model": "m", "input": "hi",
            "tools": [{"type": "function", "name": "Bash", "parameters": {"type": "object"}}]}).json()
        calls = [(o["name"], json.loads(o["arguments"])) for o in data["output"] if o["type"] == "function_call"]
        self.assertEqual(calls, [("Bash", {"command": "ls"}), ("Read", {"path": "a"})])

    def test_gemini(self):
        data = self.client.post("/v1beta/models/m:generateContent", json={
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}]}).json()
        calls = [(p["functionCall"]["name"], p["functionCall"]["args"])
                 for p in data["candidates"][0]["content"]["parts"] if "functionCall" in p]
        self.assertEqual(calls, [("Bash", {"command": "ls"}), ("Read", {"path": "a"})])

    def test_chat_completions(self):
        data = self.client.post("/v1/chat/completions", json={
            "model": "m", "messages": [{"role": "user", "content": "hi"}]}).json()
        calls = [(c["function"]["name"], json.loads(c["function"]["arguments"]))
                 for c in data["choices"][0]["message"]["tool_calls"]]
        self.assertEqual(calls, [("Bash", {"command": "ls"}), ("Read", {"path": "a"})])

    def test_stream_thinking_has_no_stray_newline(self):
        text = self.client.post("/v1/messages", json={
            "model": "m", "max_tokens": 50, "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}).text
        deltas = [json.loads(line[6:])["delta"] for line in text.splitlines()
                  if line.startswith("data: ") and "thinking_delta" in line]
        self.assertEqual([d["thinking"] for d in deltas], ["Thinking."])
