"""Caches in the cache dir, ClaudePlan client tools, OpenCode model list."""

import asyncio
import importlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from g4f.cookies import CookiesConfig, get_cache_path
from g4f.Provider.needs_auth import ClaudePlan as claude_plan
from g4f.Provider.needs_auth.ClaudePlan import ClaudePlan, ToolServer, _history
from g4f.Provider.needs_auth.OpenCode import OpenCode
from g4f.Provider.local import OpenCodeFree as opencode_free
from g4f.Provider.local.OpenCodeFree import ClientTools, OpenCodeFree
from g4f.errors import RateLimitError

# The template package exports the class under the module's name, so a
# dotted patch target resolves to the class on some Python versions.
OPENAI_TEMPLATE_MODULE = importlib.import_module("g4f.Provider.template.OpenaiTemplate")
from g4f.providers.response import FinishReason, ToolCalls


class TestCachePath(unittest.TestCase):
    def test_moves_legacy_entry_from_cookies_dir(self):
        with tempfile.TemporaryDirectory() as root:
            cookies = os.path.join(root, "cookies")
            cache = os.path.join(root, "cache")
            os.makedirs(os.path.join(cookies, ".usage"))
            with open(os.path.join(cookies, ".usage", "2026-12-01.jsonl"), "w") as f:
                f.write("{}\n")
            with patch.object(CookiesConfig, "cookies_dir", cookies), \
                    patch.dict(os.environ, {"G4F_CACHE_DIR": cache}):
                path = get_cache_path(".usage")
                self.assertEqual(path, os.path.join(cache, ".usage"))
                self.assertTrue(os.path.isfile(os.path.join(path, "2026-12-01.jsonl")))
                self.assertFalse(os.path.exists(os.path.join(cookies, ".usage")))
                # nothing to move: plain path in the cache dir
                self.assertEqual(get_cache_path(".logging"), os.path.join(cache, ".logging"))


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}}]


class FakeProcess:
    """Stands in for the CLI: replays stream-json events on stdout."""

    def __init__(self, events):
        self.stdout = asyncio.StreamReader()
        for event in events:
            self.stdout.feed_data((json.dumps(event) + "\n").encode())
        self.stdout.feed_eof()
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_eof()
        self.returncode = 0

    async def wait(self):
        return 0


def stream(event):
    return {"type": "stream_event", "event": event}


class TestClaudePlanTools(unittest.IsolatedAsyncioTestCase):
    async def test_tool_server_lists_tools(self):
        async with ToolServer(TOOLS) as server:
            config = json.loads(server.mcp_config())
            self.assertEqual(config["mcpServers"]["g4f"]["url"], server.url)
            port = int(server.url.split(":")[2].split("/")[0])
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            for message in (
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            ):
                body = json.dumps(message).encode()
                writer.write(b"POST /mcp HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                             + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                await writer.drain()
                status = await reader.readline()
                length = 0
                while (line := await reader.readline()) not in (b"\r\n", b""):
                    if line.lower().startswith(b"content-length:"):
                        length = int(line.split(b":")[1])
                payload = json.loads(await reader.readexactly(length)) if length else None
                if "id" not in message:
                    self.assertIn(b"202", status)
            writer.close()
        self.assertEqual(payload["result"]["tools"][0]["name"], "get_weather")
        self.assertEqual(payload["result"]["tools"][0]["inputSchema"]["properties"]["city"]["type"], "string")

    async def test_tool_use_becomes_tool_calls(self):
        proc = FakeProcess([
            stream({"type": "message_start", "message": {}}),
            stream({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            stream({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking."}}),
            stream({"type": "content_block_start", "index": 1, "content_block": {
                "type": "tool_use", "id": "toolu_1", "name": "mcp__g4f__get_weather", "input": {}}}),
            stream({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city": '}}),
            stream({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '"Paris"}'}}),
            stream({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
        ])
        chunks = [chunk async for chunk in ClaudePlan._read_events(proc, 5)]
        self.assertEqual(chunks[0], "Checking.")
        calls = next(c for c in chunks if isinstance(c, ToolCalls)).get_list()
        self.assertEqual(calls, [{"id": "toolu_1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Paris"}'}}])
        self.assertEqual(chunks[-1].reason, "tool_calls")

    def test_history_spells_out_tool_calls_and_results(self):
        history = _history([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "17C"},
        ])
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "tool"])
        self.assertIn('[called tool get_weather with {"city":"Paris"} (call id c1)]', history[1]["content"])
        self.assertEqual(history[2]["content"], "[result of get_weather (call id c1)]\n17C")

    async def test_tools_passed_to_cli_as_mcp_server(self):
        seen = {}

        async def fake_run(cls, args, request, timeout):
            seen["args"] = args
            yield FinishReason("stop")

        with patch.object(claude_plan, "get_cli_path", return_value="/bin/claude"), \
                patch.object(ClaudePlan, "_run", classmethod(fake_run)):
            [c async for c in ClaudePlan.create_async_generator(
                "sonnet", [{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="required")]
            args = seen["args"]
            self.assertIn("--mcp-config", args)
            self.assertEqual(args[args.index("--allowedTools") + 1], "mcp__g4f")
            self.assertIn("calling one of the available tools", args[args.index("--system-prompt") + 1])
            [c async for c in ClaudePlan.create_async_generator(
                "sonnet", [{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="none")]
            self.assertNotIn("--mcp-config", seen["args"])


class TestOpenCodeModels(unittest.TestCase):
    def test_lists_chat_completions_models(self):
        data = {"data": [
            {"id": "big-pickle", "api": {"chat-completions": {}}, "modalities": {"input": ["text"]},
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
            {"id": "mimo-flash-free", "api": {"chat-completions": {}}, "modalities": {"input": ["text", "image/png"]},
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
            {"id": "claude-sonnet-5-5", "api": {"messages": {}}},
            {"id": "gpt-6-sol", "api": {"responses": {}}},
        ]}

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return data

        with tempfile.TemporaryDirectory() as cache_dir, \
                patch.dict(os.environ, {"G4F_MODELS_CACHE_FILE": os.path.join(cache_dir, "models.json")}), \
                patch.object(OpenCode, "models", []), patch.object(OpenCode, "vision_models", []), \
                patch.object(OpenCode, "model_aliases", {}), \
                patch.object(OPENAI_TEMPLATE_MODULE.requests, "get", return_value=Response()):
            OPENAI_TEMPLATE_MODULE.clear_models_cache()
            models = OpenCode.get_models()
            self.assertEqual(list(models), ["big-pickle", "mimo-flash-free"])
            self.assertEqual(OpenCode.vision_models, ["mimo-flash-free"])
            self.assertEqual(OpenCode.get_model("mimo-flash"), "mimo-flash-free")


class TestOpenCodeFree(unittest.IsolatedAsyncioTestCase):
    async def test_events_to_chunks(self):
        proc = FakeProcess([
            {"type": "step_start", "part": {"type": "step-start"}},
            {"type": "reasoning", "part": {"type": "reasoning", "text": "thinking"}},
            {"type": "tool_use", "part": {"type": "tool", "tool": "bash", "state": {"status": "error"}}},
            {"type": "text", "part": {"type": "text", "text": "42"}},
            {"type": "step_finish", "part": {"type": "step-finish", "reason": "stop", "tokens": {
                "input": 100, "output": 4, "reasoning": 6, "cache": {"read": 20, "write": 0}}}},
        ])
        chunks = [c async for c in OpenCodeFree._read_events(proc, "big-pickle", 5)]
        self.assertIn("42", chunks)
        self.assertEqual(str(next(c for c in chunks if type(c).__name__ == "Reasoning")), "thinking")
        usage = next(c for c in chunks if type(c).__name__ == "Usage").get_dict()
        self.assertEqual(usage["prompt_tokens"], 120)
        self.assertEqual(usage["completion_tokens"], 10)
        self.assertEqual(chunks[-1].reason, "stop")

    async def test_free_limit_is_rate_limit_with_retry_after(self):
        proc = FakeProcess([{"type": "error", "error": {
            "type": "provider.free-limit", "message": "Free usage limit reached.",
            "status": 429, "retryAfterMs": 4177000}}])
        with self.assertRaises(RateLimitError) as raised:
            [c async for c in OpenCodeFree._read_events(proc, "big-pickle", 5)]
        self.assertEqual(raised.exception.retry_after, 4177.0)

    def test_cli_runs_tools_only_with_ask_permission(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENCODE_CONFIG_CONTENT", None)
            env = opencode_free._cli_env()
        self.assertEqual(json.loads(env["OPENCODE_CONFIG_CONTENT"])["permission"], {"*": "ask"})

    def test_config_from_env(self):
        custom = {"permission": {"webfetch": "allow"}, "share": "manual", "model": "opencode/big-pickle"}
        with patch.dict(os.environ, {"OPENCODE_CONFIG_CONTENT": json.dumps(custom),
                                     "OPENCODE_CONFIG": "/etc/opencode.json"}):
            env = opencode_free._cli_env()
            config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
            self.assertEqual(config["permission"], {"*": "ask", "webfetch": "allow"})
            self.assertEqual(config["share"], "manual")
            self.assertEqual(config["autoupdate"], False)
            self.assertEqual(env["OPENCODE_CONFIG"], "/etc/opencode.json")
            with patch.dict(os.environ, {"OPENCODE_CONFIG_CONTENT": "{bad"}), self.assertRaises(ValueError):
                opencode_free._cli_env()

    async def test_client_tools_become_tool_calls(self):
        async with ClientTools(TOOLS) as server:
            for number, city in enumerate(("Paris", "Köln")):
                answer = await server._call({"id": number, "method": "tools/call", "params": {
                    "name": "get_weather", "arguments": {"city": city}}})
                self.assertEqual(answer["id"], number)
            proc = FakeProcess([
                {"type": "text", "part": {"text": "Checking."}},
                {"type": "step_finish", "part": {"reason": "tool-calls", "tokens": {"input": 10, "output": 2}}},
                {"type": "text", "part": {"text": "next step"}},
            ])
            chunks = [c async for c in OpenCodeFree._read_events(proc, "big-pickle", 5, server.calls)]
        self.assertIn("Checking.", chunks)
        self.assertNotIn("next step", chunks)
        calls = next(c for c in chunks if isinstance(c, ToolCalls)).get_list()
        self.assertEqual([json.loads(c["function"]["arguments"])["city"] for c in calls], ["Paris", "Köln"])
        self.assertEqual({c["function"]["name"] for c in calls}, {"get_weather"})
        self.assertEqual(len({c["id"] for c in calls}), 2)
        self.assertEqual(next(c for c in chunks if type(c).__name__ == "Usage").get_dict()["prompt_tokens"], 10)
        self.assertEqual(chunks[-1].reason, "tool_calls")

    async def test_tools_reach_the_cli(self):
        seen = {}

        async def fake_run(cls, cli, model, prompt, media, timeout, env, calls=None):
            seen.update(prompt=prompt, config=json.loads(env["OPENCODE_CONFIG_CONTENT"]))
            yield FinishReason("stop")

        async def run(major, **kwargs):
            with patch.object(opencode_free, "get_cli_path", return_value="/bin/opencode"), \
                    patch.object(opencode_free, "_cli_major_version", return_value=major), \
                    patch.dict(os.environ, {"OPENCODE_CONFIG_CONTENT": ""}), \
                    patch.object(OpenCodeFree, "models", ["big-pickle"]), \
                    patch.object(OpenCodeFree, "_run", classmethod(fake_run)):
                [c async for c in OpenCodeFree.create_async_generator("big-pickle", [
                    {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
                        "name": "get_weather", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "17C"},
                ], tools=TOOLS, **kwargs)]
            return seen["config"]

        config = await run(2)
        self.assertEqual(config["mcp"]["servers"]["client"]["type"], "remote")
        self.assertEqual(config["permission"], {"*": "ask", "client_*": "allow"}, "only the client's tools")
        self.assertIn("[result of get_weather (call id c1)]\n17C", seen["prompt"])
        self.assertIn("start with client_", seen["prompt"])
        self.assertTrue((await run(1))["mcp"]["client"]["enabled"])
        self.assertNotIn("mcp", await run(2, tool_choice="none"))

    async def test_paid_models_are_refused(self):
        with patch.object(opencode_free, "get_cli_path", return_value="/bin/opencode"), \
                patch.object(OpenCodeFree, "models", ["big-pickle"]):
            with self.assertRaises(Exception) as raised:
                [c async for c in OpenCodeFree.create_async_generator(
                    "claude-sonnet-5-5", [{"role": "user", "content": "hi"}])]
            self.assertIn("not one of OpenCode's free models", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
