from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from g4f.api import protocols as P
from g4f.api.model_routing import claude_tier, resolve_model, split_target
from g4f.providers.base_provider import AsyncGeneratorProvider
from g4f.providers.response import Reasoning, ToolCalls, FinishReason, Usage

try:
    from fastapi.testclient import TestClient
    from g4f.api import create_app
    from g4f.client.factory import AbstractClientFactory
    has_api = True
except ImportError:  # pragma: no cover - minimal installs
    has_api = False


class HarnessProviderMock(AsyncGeneratorProvider):
    """Streams interleaved reasoning, text and a tool call."""

    working = True
    use_stream_timeout = False
    supports_native_tools = True
    calls: list = []

    @classmethod
    async def create_async_generator(cls, model, messages, stream=True, **kwargs):
        cls.calls.append({"model": model, "messages": messages, **kwargs})
        yield Reasoning("Let me think.")
        yield "Hello"
        yield Reasoning(" Checking the file.")
        yield " world"
        yield ToolCalls([{
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": {"path": "README.md"}},
        }])
        yield Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18)
        yield FinishReason("stop")


def _sse_events(text: str) -> list:
    events = []
    for block in text.strip().split("\n\n"):
        data = [line[6:] for line in block.split("\n") if line.startswith("data: ")]
        if data:
            events.append(json.loads(data[0]))
    return events


class TestProtocolRequests(unittest.TestCase):
    def test_anthropic_request_translation(self):
        body = {
            "model": "claude-sonnet-4-5",
            "system": [{"type": "text", "text": "Be brief."}],
            "max_tokens": 100,
            "thinking": {"type": "enabled", "budget_tokens": 4000},
            "tools": [{"name": "read_file", "description": "Read", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "Read it"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "x"},
                    {"type": "text", "text": "Sure"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "data"}]},
                    {"type": "text", "text": "Thanks"},
                ]},
            ],
        }
        chat = P.anthropic_request_to_chat(body)
        messages = chat["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "Be brief."})
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["arguments"], '{"path": "a"}')
        self.assertEqual(messages[2]["reasoning_content"], "hmm")
        self.assertEqual(messages[3], {"role": "tool", "tool_call_id": "toolu_1", "content": "data"})
        self.assertEqual(messages[4], {"role": "user", "content": "Thanks"})
        self.assertEqual(chat["tools"][0]["function"]["name"], "read_file")
        self.assertEqual(chat["tool_choice"], "required")
        self.assertEqual(chat["reasoning_effort"], "medium")

    def test_responses_request_translation(self):
        body = {
            "instructions": "sys",
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev"}]},
                {"role": "user", "content": [{"type": "input_text", "text": "hi"},
                                             {"type": "input_image", "image_url": "data:image/png;base64,AA"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
                {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call", "call_id": "c2", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
            ],
            "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "shell"},
            "reasoning": {"effort": "minimal"},
            "max_output_tokens": 50,
        }
        chat = P.responses_request_to_chat(body)
        m = chat["messages"]
        self.assertEqual(m[0]["role"], "system")
        self.assertEqual(m[1], {"role": "system", "content": "dev"})
        self.assertEqual(m[2]["content"][1]["type"], "image_url")
        self.assertEqual([c["id"] for c in m[3]["tool_calls"]], ["c1", "c2"])
        self.assertEqual(m[3]["reasoning_content"], "plan")
        self.assertEqual(m[4]["role"], "tool")
        self.assertEqual(chat["tools"][0]["function"]["name"], "shell")
        self.assertEqual(chat["tool_choice"], {"type": "function", "function": {"name": "shell"}})
        self.assertEqual(chat["reasoning_effort"], "low")
        self.assertEqual(chat["max_tokens"], 50)

    def test_gemini_request_translation(self):
        body = {
            "systemInstruction": {"parts": [{"text": "sys"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "weather?"}]},
                {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Kyiv"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"output": "sunny"}}}]},
            ],
            "tools": [{"functionDeclarations": [{"name": "get_weather", "parameters": {
                "type": "OBJECT", "properties": {"city": {"type": "STRING"}}}}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
            "generationConfig": {"maxOutputTokens": 64, "thinkingConfig": {"thinkingBudget": 0}},
        }
        chat = P.gemini_request_to_chat(body)
        m = chat["messages"]
        call_id = m[2]["tool_calls"][0]["id"]
        self.assertEqual(m[3], {"role": "tool", "tool_call_id": call_id, "content": "sunny"})
        self.assertEqual(chat["tools"][0]["function"]["parameters"]["properties"]["city"]["type"], "string")
        self.assertEqual(chat["tool_choice"], "required")
        self.assertEqual(chat["reasoning_effort"], "none")
        self.assertEqual(chat["max_tokens"], 64)


def _chunks():
    return [
        {"text": None, "reasoning": "think", "tool_calls": [], "finish_reason": None, "usage": None},
        {"text": "Hi", "reasoning": None, "tool_calls": [], "finish_reason": None, "usage": None},
        {"text": None, "reasoning": "again", "tool_calls": [], "finish_reason": None, "usage": None},
        {"text": None, "reasoning": None, "finish_reason": None, "usage": None,
         "tool_calls": [{"index": 0, "id": "call_a", "name": "ls", "arguments": "{\"pa"}]},
        {"text": None, "reasoning": None, "finish_reason": None, "usage": None,
         "tool_calls": [{"index": 0, "id": None, "name": None, "arguments": "th\":1}"}]},
        {"text": None, "reasoning": None, "tool_calls": [], "finish_reason": "stop",
         "usage": {"prompt_tokens": 5, "completion_tokens": 9}},
    ]


class TestStreamEncoders(unittest.TestCase):
    def test_anthropic_stream(self):
        enc = P.AnthropicStreamEncoder("claude-x")
        out = "".join(e for c in _chunks() for e in enc.feed(c)) + "".join(enc.finish())
        events = _sse_events(out)
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "message_start")
        starts = [e["content_block"]["type"] for e in events if e["type"] == "content_block_start"]
        self.assertEqual(starts, ["thinking", "text", "thinking", "tool_use"])
        self.assertEqual(types.count("content_block_start"), types.count("content_block_stop"))
        partial = "".join(e["delta"]["partial_json"] for e in events
                          if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
        self.assertEqual(json.loads(partial), {"path": 1})
        delta = [e for e in events if e["type"] == "message_delta"][0]
        self.assertEqual(delta["delta"]["stop_reason"], "tool_use")
        self.assertEqual(delta["usage"]["output_tokens"], 9)
        self.assertEqual(types[-1], "message_stop")

    def test_responses_stream(self):
        enc = P.ResponsesStreamEncoder("gpt-x")
        out = "".join(e for c in _chunks() for e in enc.feed(c)) + "".join(enc.finish())
        events = _sse_events(out)
        seq = [e["sequence_number"] for e in events]
        self.assertEqual(seq, list(range(len(seq))))
        added = [e["item"]["type"] for e in events if e["type"] == "response.output_item.added"]
        self.assertEqual(added, ["reasoning", "message", "reasoning", "function_call"])
        done = events[-1]
        self.assertEqual(done["type"], "response.completed")
        call = done["response"]["output"][-1]
        self.assertEqual((call["call_id"], call["arguments"]), ("call_a", "{\"path\":1}"))
        self.assertEqual(done["response"]["output_text"], "Hi")
        self.assertEqual(done["response"]["usage"]["input_tokens"], 5)

    def test_gemini_stream(self):
        enc = P.GeminiStreamEncoder("gemini-x", sse=True)
        out = "".join(e for c in _chunks() for e in enc.feed(c)) + "".join(enc.finish())
        events = _sse_events(out)
        parts = [p for e in events for p in e["candidates"][0]["content"]["parts"]]
        self.assertEqual(parts[0], {"text": "think", "thought": True})
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["args"], {"path": 1})
        self.assertEqual(events[-1]["candidates"][0]["finishReason"], "STOP")
        self.assertIn("usageMetadata", events[-1])

    def test_gemini_json_array_stream(self):
        enc = P.GeminiStreamEncoder("gemini-x", sse=False)
        out = "".join(e for c in _chunks() for e in enc.feed(c)) + "".join(enc.finish())
        data = json.loads(out)
        self.assertIsInstance(data, list)
        self.assertEqual(data[-1]["candidates"][0]["finishReason"], "STOP")


class TestModelRouting(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(claude_tier("claude-opus-4-1-20250805"), "opus")
        self.assertEqual(claude_tier("claude-3-5-haiku-latest"), "haiku")
        self.assertEqual(claude_tier("claude-fable-5"), "fable")
        self.assertIsNone(claude_tier("gpt-4o"))

    def test_env_routes(self):
        env = {"G4F_CLAUDE_OPUS_MODEL": "Pollinations:openai", "G4F_CLAUDE_HAIKU_MODEL": "qwen3",
               "G4F_CLAUDE_HAIKU_PROVIDER": "Ollama"}
        with patch.dict(os.environ, env):
            self.assertEqual(resolve_model("claude-opus-4-1"), ("openai", "Pollinations"))
            self.assertEqual(resolve_model("claude-3-5-haiku"), ("qwen3", "Ollama"))
            # An explicit provider wins.
            self.assertEqual(resolve_model("claude-opus-4-1", "Ollama"), ("openai", "Ollama"))
        self.assertEqual(resolve_model("claude-sonnet-4-5"), ("claude-sonnet-4-5", None))

    def test_provider_prefix(self):
        self.assertEqual(split_target("Pollinations:openai"), ("openai", "Pollinations"))
        self.assertEqual(split_target("llama3:8b"), ("llama3:8b", None))
        self.assertEqual(resolve_model("Pollinations:openai"), ("openai", "Pollinations"))

    def test_aliases(self):
        with patch.dict(os.environ, {"G4F_MODEL_ALIASES": json.dumps({"gpt-5-codex": "Ollama:qwen3-coder"})}):
            self.assertEqual(resolve_model("gpt-5-codex"), ("qwen3-coder", "Ollama"))


class TestHarnessCLI(unittest.TestCase):
    def test_all_harnesses_build(self):
        from g4f.harness import HARNESSES, build_plan, format_plan

        self.assertEqual(len(HARNESSES), 12)
        for harness in HARNESSES.values():
            plan = build_plan(harness, "http://localhost:1337", "Pollinations", "openai", None,
                              {"opus": "openai"})
            self.assertIn("1337", format_plan(harness, plan))

    def test_claude_code_plan(self):
        from g4f.harness import get_harness, build_plan

        plan = build_plan(get_harness("claude"), "http://h:1", None, None, "k",
                          {"opus": "A:x", "sonnet": "B:y", "haiku": "C:z", "fable": "D:w"})
        self.assertEqual(plan.env["ANTHROPIC_BASE_URL"], "http://h:1")
        self.assertEqual(plan.env["ANTHROPIC_DEFAULT_FABLE_MODEL"], "D:w")
        self.assertEqual(plan.env["ANTHROPIC_SMALL_FAST_MODEL"], "C:z")

    def test_parse_args_passthrough(self):
        from g4f.harness import parse_harness_args

        args = parse_harness_args(["aider", "-m", "x", "--run", "--", "--yes"])
        self.assertEqual((args.harness, args.model, args.action, args.extra), ("aider", "x", "run", ["--yes"]))


@unittest.skipUnless(has_api, "fastapi not installed")
class TestProtocolEndpoints(unittest.TestCase):
    def setUp(self):
        HarnessProviderMock.calls = []
        original = AbstractClientFactory.create_provider.__func__

        def create_provider(cls, name, provider, *args, **kwargs):
            if provider == "HarnessMock":
                return HarnessProviderMock
            return original(cls, name, provider, *args, **kwargs)

        patcher = patch.object(AbstractClientFactory, "create_provider", classmethod(create_provider))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app())

    def test_messages_stream(self):
        r = self.client.post("/api/HarnessMock/v1/messages", json={
            "model": "claude-opus-4-1", "max_tokens": 1000, "stream": True,
            "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(r.status_code, 200)
        events = _sse_events(r.text)
        starts = [e["content_block"]["type"] for e in events if e["type"] == "content_block_start"]
        self.assertEqual(starts, ["thinking", "text", "thinking", "text", "tool_use"])
        tool_json = "".join(e["delta"].get("partial_json", "") for e in events if e["type"] == "content_block_delta")
        self.assertEqual(json.loads(tool_json), {"path": "README.md"})
        self.assertEqual([e for e in events if e["type"] == "message_delta"][0]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(HarnessProviderMock.calls[0]["tools"][0]["function"]["name"], "read_file")

    def test_messages_non_stream_and_count(self):
        r = self.client.post("/v1/messages", json={
            "model": "x", "provider": "HarnessMock", "max_tokens": 1000,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(r.status_code, 200, r.text)
        data = r.json()
        self.assertEqual([b["type"] for b in data["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(data["content"][1]["text"], "Hello world")
        self.assertEqual(data["stop_reason"], "tool_use")
        r = self.client.post("/v1/messages/count_tokens", json={"model": "x", "messages": [{"role": "user", "content": "hello"}]})
        self.assertGreater(r.json()["input_tokens"], 0)

    def test_messages_claude_tier_routing(self):
        with patch.dict(os.environ, {"G4F_CLAUDE_HAIKU_MODEL": "tiny", "G4F_CLAUDE_HAIKU_PROVIDER": "HarnessMock"}):
            r = self.client.post("/v1/messages", json={
                "model": "claude-3-5-haiku-20241022", "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
            })
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(HarnessProviderMock.calls[-1]["model"], "tiny")
        self.assertEqual(r.json()["model"], "claude-3-5-haiku-20241022")

    def test_messages_validation_error(self):
        r = self.client.post("/v1/messages", json={"model": "x"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["type"], "error")

    def test_responses_stream_and_previous_id(self):
        r = self.client.post("/api/HarnessMock/v1/responses", json={
            "model": "gpt-5", "input": "hi", "stream": True,
        })
        self.assertEqual(r.status_code, 200)
        events = _sse_events(r.text)
        self.assertEqual(events[0]["type"], "response.created")
        self.assertEqual(events[-1]["type"], "response.completed")
        response_id = events[-1]["response"]["id"]
        r = self.client.post("/api/HarnessMock/responses", json={
            "model": "gpt-5", "previous_response_id": response_id,
            "input": [{"type": "function_call_output", "call_id": "call_1", "output": "content"}],
        })
        self.assertEqual(r.status_code, 200, r.text)
        history = HarnessProviderMock.calls[-1]["messages"]
        self.assertEqual(history[0], {"role": "user", "content": "hi"})
        self.assertEqual(history[-1]["role"], "tool")
        self.assertTrue(any(m.get("tool_calls") for m in history))
        r = self.client.post("/v1/responses", json={"model": "x", "input": "x", "previous_response_id": "nope"})
        self.assertEqual(r.status_code, 404)

    def test_gemini_generate_and_stream(self):
        body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        r = self.client.post("/api/HarnessMock/v1beta/models/gemini-2.5-pro:generateContent", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        parts = r.json()["candidates"][0]["content"]["parts"]
        self.assertTrue(parts[0]["thought"])
        self.assertTrue(any("functionCall" in p for p in parts))
        r = self.client.post("/api/HarnessMock/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse", json=body)
        self.assertEqual(r.status_code, 200)
        events = _sse_events(r.text)
        self.assertEqual(events[-1]["candidates"][0]["finishReason"], "STOP")
        r = self.client.post("/api/HarnessMock/v1beta/models/gemini-2.5-pro:streamGenerateContent", json=body)
        self.assertIsInstance(json.loads(r.text), list)
        r = self.client.post("/v1beta/models/gemini-2.5-pro:countTokens", json=body)
        self.assertGreater(r.json()["totalTokens"], 0)
        self.assertEqual(self.client.get("/v1beta/models").status_code, 200)

    def test_harness_routes_endpoint(self):
        r = self.client.get("/v1/harness/routes")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["harnesses"]), 12)


    def test_chat_completions_harness_paths(self):
        aliases = json.dumps({"alias-x": {"provider": "HarnessMock", "model": "m1"}})
        for path, model in (("/api/HarnessMock/v1/chat/completions", "m1"), ("/v1/chat/completions", "alias-x")):
            body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
            with patch.dict(os.environ, {"G4F_MODEL_ALIASES": aliases}):
                r = self.client.post(path, json=body)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["choices"][0]["message"]["content"], "Hello world")
            self.assertEqual(HarnessProviderMock.calls[-1]["model"], "m1")


@unittest.skipUnless(has_api, "fastapi not installed")
class TestHarnessAuthHeaders(unittest.TestCase):
    def setUp(self):
        from g4f.config import AppConfig

        patcher = patch.object(AppConfig, "g4f_api_key", "secret-key")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app())

    def test_native_key_headers(self):
        body = {"model": "x", "messages": []}
        self.assertEqual(self.client.post("/v1/messages/count_tokens", json=body).status_code, 401)
        for headers, path in (
            ({"x-api-key": "secret-key"}, "/v1/messages/count_tokens"),
            ({"authorization": "Bearer secret-key"}, "/v1/messages/count_tokens"),
            ({"x-goog-api-key": "secret-key"}, "/v1beta/models/m:countTokens"),
            ({}, "/v1beta/models/m:countTokens?key=secret-key"),
        ):
            r = self.client.post(path, json={**body, "contents": []}, headers=headers)
            self.assertEqual(r.status_code, 200, (headers, path, r.text))
        r = self.client.post("/v1/messages/count_tokens", json=body, headers={"x-api-key": "wrong"})
        self.assertEqual(r.status_code, 401)
