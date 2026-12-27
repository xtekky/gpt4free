"""MCP over stdio and WebSocket, and the providers of the workspace."""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from g4f.mcp import pa_provider
from g4f.mcp.server import MCPConnection, MCPRequest, MCPServer

try:
    from fastapi.testclient import TestClient

    from g4f.api import Api, create_app

    has_api = True
except ImportError:
    has_api = False


class Tool:
    description = ""
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    finished = 0
    cancelled = 0

    async def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if arguments.get("fail"):
            raise ValueError("no such file")
        try:
            await asyncio.sleep(arguments.get("sleep", 0))
        except asyncio.CancelledError:
            Tool.cancelled += 1
            raise
        Tool.finished += 1
        return {"echo": arguments.get("text")}


def call(request_id: Any, **arguments: Any) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
        "params": {"name": "tool", "arguments": arguments},
    }


def ping(request_id: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "method": "ping"}


class ServerCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        Tool.finished = Tool.cancelled = 0
        self.server = MCPServer(safe_mode=True)
        self.server.tools["tool"] = Tool()
        self.sent: list[Any] = []

    def connect(self) -> MCPConnection:
        async def send(message: str) -> None:
            self.sent.append(json.loads(message))

        return MCPConnection(
            self.server, send,
            lambda data: MCPRequest(
                id=data.get("id"), method=data.get("method"), params=data.get("params")
            ),
        )


class ConnectionTest(ServerCase):
    async def test_a_slow_tool_does_not_hold_up_the_others(self) -> None:
        connection = self.connect()
        for message in (call(1, sleep=0.3), ping(2), call(3, text="x")):
            connection.receive(json.dumps(message))
        await connection.finish()
        self.assertEqual([message["id"] for message in self.sent], [2, 3, 1])

    async def test_a_cancelled_request(self) -> None:
        connection = self.connect()
        connection.receive(json.dumps(call("a", sleep=30)))
        await asyncio.sleep(0.01)
        connection.receive(json.dumps({
            "jsonrpc": "2.0", "method": "notifications/cancelled",
            "params": {"requestId": "a", "reason": "stop"},
        }))
        await asyncio.wait_for(connection.finish(), 5)
        self.assertEqual((self.sent, Tool.cancelled), ([], 1))

    async def test_requests_stop_when_the_client_is_gone(self) -> None:
        connection = self.connect()
        connection.receive(json.dumps(call(1, sleep=30)))
        await asyncio.sleep(0.01)
        await asyncio.wait_for(connection.close(), 5)
        self.assertEqual((self.sent, Tool.cancelled), ([], 1))

    async def test_messages_that_are_no_requests(self) -> None:
        connection = self.connect()
        for message in (b"{", b"\xff", b"[" * 100000, b"[1]", b"null"):
            connection.receive(message)
        await connection.finish()
        self.assertEqual(
            [(m["id"], m["error"]["code"]) for m in self.sent],
            [(None, -32700)] * 3 + [(None, -32600)] * 2,
        )

    async def test_arguments_and_errors_of_tools(self) -> None:
        async def result(params: Any) -> Any:
            response = await self.server.handle_request(
                MCPRequest(id=1, method="tools/call", params=params)
            )
            assert response is not None
            return response

        empty = await result({"name": "tool", "arguments": None})
        self.assertFalse(empty.result["isError"])
        self.assertEqual((await result({"name": "tool", "arguments": [1]})).error["code"], -32602)
        self.assertEqual((await result([1])).error["code"], -32602)
        failed = await result({"name": "tool", "arguments": {"fail": True}})
        self.assertIsNone(failed.error)
        self.assertTrue(failed.result["isError"])
        self.assertIn("no such file", failed.result["content"][0]["text"])


class StdioTest(ServerCase):
    async def run_with(self, *lines: Any) -> list[Any]:
        data = b"".join(
            line if isinstance(line, bytes) else json.dumps(line, ensure_ascii=False).encode() + b"\n"
            for line in lines
        )
        # Windows opens stdin with the code page of the system.
        stdin = io.TextIOWrapper(io.BytesIO(data), encoding="cp1252")
        stdout = io.StringIO()
        with patch.object(sys, "stdin", stdin), patch.object(sys, "stdout", stdout), patch.object(
            sys, "stderr", io.StringIO()
        ):
            await asyncio.wait_for(self.server.run(), 10)
        return [json.loads(line) for line in stdout.getvalue().splitlines()]

    async def test_answers_are_complete_at_the_end_of_the_input(self) -> None:
        answers = await self.run_with(call(1, sleep=0.2, text="Привіт"), b"\n", b"{no json\n", ping(2))
        self.assertEqual({answer["id"] for answer in answers}, {None, 1, 2})
        self.assertEqual(answers[-1]["id"], 1)
        self.assertEqual(answers[-1]["result"]["structuredContent"], {"echo": "Привіт"})


@unittest.skipUnless(has_api, "the API packages are not installed")
class WebSocketTest(ServerCase):
    async def test_ping_while_a_tool_is_running(self) -> None:
        with patch.object(Api, "get_mcp_server", lambda api: self.server):
            client = TestClient(create_app(), client=("127.0.0.1", 5000))
            with client.websocket_connect("/mcp") as ws:
                ws.send_json(call(1, sleep=0.3))
                ws.send_json(ping(2))
                self.assertEqual([ws.receive_json()["id"], ws.receive_json()["id"]], [2, 1])
                ws.send_json(call(3, sleep=30))
                ws.send_json(ping(4))
                self.assertEqual(ws.receive_json()["id"], 4)
        for _ in range(50):
            if Tool.cancelled:
                break
            time.sleep(0.02)
        self.assertEqual(Tool.cancelled, 1)


PROVIDER = """
import shared
runs = []
class Provider:
    label = "{label} " + shared.NAME
    logins = 0
    @classmethod
    def create_completion(cls, model, messages, **kwargs):
        yield "x"
"""


class WorkspaceCase(unittest.TestCase):
    edits = 0

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        for name, value in (("get_workspace_dir", lambda: self.dir), ("SECRET_DIR", self.dir / "s")):
            patcher = patch.object(pa_provider, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, name: str, content: str) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        # Two edits within one tick of the clock would have the same time.
        self.edits += 1
        os.utime(path, (self.edits, self.edits))
        return path


class WorkspaceProviderTest(WorkspaceCase):
    def test_each_provider_gets_the_module_beside_it(self) -> None:
        for folder in ("a", "b"):
            self.write(f"{folder}/shared.py", f"NAME = 'from {folder}'")
            path = self.write(f"{folder}/{folder}.pa.py", PROVIDER.format(label=folder))
            provider: Any = pa_provider.load_pa_provider(path)
            self.assertEqual(provider.label, f"{folder} from {folder}")
        self.write("b/shared.py", "NAME = 'edited'")
        provider = pa_provider.load_pa_provider(path)
        self.assertEqual(provider.label, "b edited")

    def test_module_beside_an_init_file_is_no_package(self) -> None:
        self.write("lib/__init__.py", "")
        self.write("lib/helper_x.py", "PACKAGE = __package__")
        result = pa_provider.execute_safe_code("import helper_x\nresult = helper_x.PACKAGE")
        self.assertEqual((result.error, result.result), (None, ""))

    def test_a_file_runs_once_until_it_is_edited(self) -> None:
        self.write("shared.py", "NAME = 'x'")
        path = self.write("a.pa.py", PROVIDER.format(label="one"))
        registry = pa_provider.PaProviderRegistry()
        provider_id = registry._make_id(path)
        provider: Any = registry.get_provider_class(provider_id)
        provider.logins = 1  # Kept for the next request.
        self.assertIs(registry.get_provider_class(provider_id), provider)
        self.assertEqual([p["label"] for p in registry.list_providers()], ["one x"])
        self.assertIs(registry.get_provider_class(provider_id), provider)
        self.write("a.pa.py", PROVIDER.format(label="edited"))
        provider = registry.get_provider_class(provider_id)
        self.assertEqual((provider.label, provider.__name__), ("edited x", f"pa:{provider_id}"))

    def test_new_and_deleted_files_are_noticed(self) -> None:
        self.write("shared.py", "NAME = 'x'")
        self.write("a.pa.py", PROVIDER.format(label="one"))
        registry = pa_provider.PaProviderRegistry()
        registry.TTL = 0
        registry.index()
        path = self.write("b.pa.py", PROVIDER.format(label="two"))
        provider_id = registry._make_id(path)
        self.assertIsNotNone(registry.get_provider_class(provider_id))
        path.unlink()
        self.assertIsNone(registry.get_provider_class(provider_id))


class SecretWorkspaceTest(WorkspaceCase):
    def test_a_conversation_cannot_replace_the_list(self) -> None:
        self.assertTrue(pa_provider.save_secret_conversation("u", {"id": "a", "items": None})["saved"])
        invalid: list[Any] = [{"id": "index"}, {"id": "index/"}, {}, None, "text"]
        for conversation in invalid:
            with self.subTest(conversation):
                self.assertIn("error", pa_provider.save_secret_conversation("u", conversation))
        self.assertEqual([c["id"] for c in pa_provider.list_secret_conversations("u")], ["a"])

    def test_an_expired_request_is_not_confirmed(self) -> None:
        for later, expected in ((0, "confirmed"), (301, "error")):
            with self.subTest(expected):
                request = pa_provider.create_secret_request("u", "phone")
                clock = types.SimpleNamespace(time=lambda later=later: time.time() + later)
                with patch.object(pa_provider, "_time_module", clock):
                    self.assertIn(
                        expected, pa_provider.confirm_secret_request("u", request["request_id"], "s")
                    )


if __name__ == "__main__":
    unittest.main()
