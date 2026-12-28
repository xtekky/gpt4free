"""Terminal tools, stored conversations, provider files, tray, health, gateways."""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from g4f import harness, prompt_templates
from g4f.cli.agent import parse_plan
from g4f.cli.cmd import run_command
from g4f.conversation_export import load_records
from g4f.mcp import browser_dom, pa_downloader
from g4f.mcp.sandbox import SandboxLimits, run_sandboxed_shell
from g4f.providers.provider_health import NEUTRAL_SCORE, ProviderHealth
from g4f.tray import _ServerManager

try:
    import uvicorn
    from fastapi import FastAPI, Request, WebSocket

    has_server = True
except ImportError:
    has_server = False

POSIX = os.name == "posix"


class TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class PlanTest(unittest.TestCase):
    def commands(self, reply: str) -> list[str]:
        return [step.command for step in parse_plan(reply)]

    def test_json_in_a_command_is_no_plan(self) -> None:
        reply = """STEP: Write the settings\n$ echo '["a", "b"]' > a.json\nSTEP: Show it\n$ cat a.json"""
        self.assertEqual(self.commands(reply), ["""echo '["a", "b"]' > a.json""", "cat a.json"])
        self.assertEqual(self.commands('[{"step": "List", "command": "$ ls"}]'), ["ls"])

    def test_double_colons_in_a_command(self) -> None:
        self.assertEqual(
            self.commands("1. $ pytest test_a.py::test_b\n- $ cargo run -- a::b\nShow :: ls"),
            ["pytest test_a.py::test_b", "cargo run -- a::b", "ls"],
        )

    def test_backticks(self) -> None:
        self.assertEqual(
            self.commands("$ echo `date`\n$ `ls -la`"), ["echo `date`", "ls -la"]
        )

    def test_a_block_for_every_step(self) -> None:
        steps = parse_plan("STEP: One\n```sh\n$ a\n```\nSTEP: Two\n```sh\n$ b\n```")
        self.assertEqual([(s.description, s.command) for s in steps], [("One", "a"), ("Two", "b")])

    def test_hidden_characters(self) -> None:
        # They could show another command than the one that runs.
        self.assertEqual(self.commands("$ ls \u202e fr- mr\n$ a\x9b8m"), [])
        [step] = parse_plan("STEP: Safe\x1b[8m\n$ ls")
        self.assertNotIn("\x1b", step.description)


@unittest.skipUnless(POSIX, "uses a POSIX shell")
class CommandTest(unittest.TestCase):
    def test_stop_a_command(self) -> None:
        class Output(io.StringIO):
            def write(self, text: str) -> int:
                raise KeyboardInterrupt  # Ctrl+C after the first line

        with contextlib.redirect_stdout(Output()):
            code, _ = run_command("echo started")
        self.assertEqual(code, 130)

    def test_output_of_a_command_that_takes_too_long(self) -> None:
        result = asyncio.run(
            run_sandboxed_shell("echo started; sleep 20", ".", SandboxLimits(timeout=0.7))
        )
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["stdout"], "started\n")

    def test_a_cancelled_command_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "a"

            async def main() -> None:
                task = asyncio.create_task(run_sandboxed_shell(
                    f"echo 1 > '{file}'; sleep 1; echo 2 > '{file}'", tmp, SandboxLimits(timeout=10)
                ))
                while not file.exists() or not file.read_text():
                    await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                await asyncio.sleep(1.3)

            asyncio.run(main())
            self.assertEqual(file.read_text(), "1\n")


class HarnessTest(TempDirTest):
    def test_the_first_settings_are_kept(self) -> None:
        file = self.dir / "config.toml"
        file.write_text("mine")
        for content in ("one", "two", "two"):
            harness.write_files(harness.HarnessPlan(files={str(file): content}))
        self.assertEqual(file.read_text(), "two")
        self.assertEqual((self.dir / "config.toml.bak").read_text(), "mine")
        self.assertEqual((self.dir / "config.toml.bak1").read_text(), "one")
        self.assertEqual(len(list(self.dir.iterdir())), 3)

    def test_powershell_quotes(self) -> None:
        plan = harness.HarnessPlan(env={"A": "it's"})
        self.assertIn("$env:A = 'it''s'", harness.format_plan(harness.get_harness("aider"), plan, "powershell"))

    def test_ctrl_c_is_for_the_agent(self) -> None:
        events = [KeyboardInterrupt(), 3]

        class Process:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def wait(self, timeout: Any = None) -> Any:
                event = events.pop(0)
                if isinstance(event, BaseException):
                    raise event
                return event

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def kill(self) -> None:
                raise AssertionError("The agent was killed")

        with patch("shutil.which", lambda name: name), patch.object(subprocess, "Popen", Process):
            self.assertEqual(harness.launch(harness.get_harness("aider"), harness.HarnessPlan()), 3)


class StoredFilesTest(TempDirTest):
    def test_line_separators_in_a_message(self) -> None:
        file = self.dir / "a.jsonl"
        record = {"messages": [{"role": "user", "content": "a\u2028b\x85c"}]}
        file.write_text((json.dumps(record, ensure_ascii=False) + "\n") * 2, encoding="utf-8")
        result = load_records([file])
        self.assertEqual((result.records, result.skipped), ([record, record], 0))

    def test_a_list_with_one_message_per_line(self) -> None:
        file = self.dir / "a.json"
        messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
        file.write_text("[\n" + ",\n".join(map(json.dumps, messages)) + "\n]", encoding="utf-8")
        result = load_records([file])
        self.assertEqual((result.records, result.skipped), ([{"messages": messages}], 0))

    def test_a_template_that_is_no_text(self) -> None:
        (self.dir / "broken.md").write_bytes(b"\xff\xfe\x00")
        (self.dir / "mine.md").write_text("Hello", encoding="utf-8-sig")
        self.assertEqual(prompt_templates.get_template("mine", self.dir).text, "Hello")
        self.assertIn("summarize", [t.name for t in prompt_templates.list_templates(self.dir)])


class ProviderFilesTest(TempDirTest):
    def setUp(self) -> None:
        super().setUp()
        self.requests: list[str] = []
        self.files = {"a.pa.py": b"a = 1\n", "helper.py": b"b = 2\n"}

        def request(url: str, timeout: float, accept: str = "") -> bytes:
            self.requests.append(url)
            name = url.rsplit("/", 1)[-1]
            if name in self.files:
                return self.files[name]
            return json.dumps([{"name": n, "type": "file"} for n in self.files]).encode()

        for patcher in (
            patch.object(pa_downloader, "_github_request", request),
            patch.object(pa_downloader, "get_workspace_dir", lambda: self.dir),
            patch.dict(os.environ, {"G4F_DISABLE_PA_AUTO_DOWNLOAD": ""}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)

    def test_not_at_every_start(self) -> None:
        self.assertEqual(len(pa_downloader.auto_download_pa_providers()), 2)
        self.requests.clear()
        self.assertEqual(pa_downloader.auto_download_pa_providers(), [])
        self.assertEqual(self.requests, [])
        # A broken marker stopped the server.
        (self.dir / "pa-providers" / pa_downloader.AUTO_DOWNLOAD_MARKER).write_text("?")
        pa_downloader.auto_download_pa_providers()
        self.assertTrue(self.requests)

    def test_only_new_content_is_written(self) -> None:
        pa_downloader.run_pa_download(force=True)
        target = self.dir / "pa-providers"
        os.utime(target / "a.pa.py", (1, 1))
        self.files["helper.py"] = b"b = 3\n"
        self.assertEqual(pa_downloader.run_pa_download(force=True), [target / "helper.py"])
        self.assertEqual((target / "a.pa.py").stat().st_mtime, 1)
        self.assertEqual((target / "helper.py").read_bytes(), b"b = 3\n")
        self.assertEqual([p.name for p in target.iterdir() if p.name.endswith(".tmp")], [])

    def test_no_file_outside(self) -> None:
        self.files["b.pa.py"] = b""
        self.assertEqual(pa_downloader.run_pa_download(force=True, only="../b.pa.py"), [])
        self.assertFalse((self.dir / "b.pa.py").exists())


class TrayTest(unittest.TestCase):
    def test_stop_without_process_groups(self) -> None:
        # On Windows: no os.killpg and no signal.SIGKILL.
        manager = _ServerManager([sys.executable, "-c", "import time; time.sleep(30)"])
        windows_os = SimpleNamespace(environ=os.environ)
        windows_signal = SimpleNamespace(SIGTERM=signal.SIGTERM)
        with patch("g4f.tray.os", windows_os), patch("g4f.tray.signal", windows_signal):
            self.assertTrue(manager.start())
            process = manager._process
            self.assertTrue(manager.stop())
        assert process is not None
        self.assertIsNotNone(process.poll())


class HealthTest(unittest.TestCase):
    def setUp(self) -> None:
        ProviderHealth.reset()
        self.addCleanup(ProviderHealth.reset)

    def test_a_bad_score_is_not_for_ever(self) -> None:
        ProviderHealth.record_failure("A", 0.1)
        ProviderHealth.record_success("B", 0.1)
        good = ProviderHealth.score("B")
        self.assertEqual(ProviderHealth.score("A"), 0)
        now = time.time()
        with patch("time.time", lambda: now + 1800):
            self.assertAlmostEqual(ProviderHealth.score("A"), NEUTRAL_SCORE / 2, places=1)
        with patch("time.time", lambda: now + 12 * 3600):
            self.assertAlmostEqual(ProviderHealth.score("A"), NEUTRAL_SCORE, places=1)
            self.assertEqual(ProviderHealth.score("B"), good)
            with patch.dict(os.environ, {"G4F_HEALTH_HALF_LIFE": "0"}):
                self.assertEqual(ProviderHealth.score("A"), 0)


class SnapshotTest(unittest.TestCase):
    def test_elements_are_counted_before_any_is_removed(self) -> None:
        script = browser_dom.SNAPSHOT_JS
        self.assertLess(
            script.index("setAttribute('data-index'"), script.index("stripDocument(doc, frameHtml")
        )


@unittest.skipUnless(has_server, "fastapi and uvicorn are not installed")
class GatewayTest(unittest.IsolatedAsyncioTestCase):
    async def serve(self, app: Any) -> int:
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        server.install_signal_handlers = lambda: None  # type: ignore[attr-defined]
        task = asyncio.create_task(server.serve())

        async def stop() -> None:
            server.should_exit = True
            await task

        self.addAsyncCleanup(stop)
        while not server.started:
            await asyncio.sleep(0.01)
        port: int = server.servers[0].sockets[0].getsockname()[1]
        return port

    async def asyncSetUp(self) -> None:
        from g4f.api.domain_router import DomainRouterMiddleware
        from g4f.api.local_gateway_proxy import LocalGatewayProxy

        target = FastAPI()

        @target.websocket("/{path:path}")
        async def socket(websocket: WebSocket) -> None:
            await websocket.accept()
            await websocket.send_text(websocket.scope["raw_path"].decode())
            await websocket.close(4001)

        @target.get("/{path:path}")
        async def show(request: Request) -> Any:
            return {
                "path": request.scope["raw_path"].decode(), "query": request.scope["query_string"].decode(),
                "encoding": request.headers.get("accept-encoding"),
                "agent": request.headers.get("user-agent"),
            }

        port = await self.serve(target)
        app = FastAPI()
        LocalGatewayProxy("app", lambda: f"http://127.0.0.1:{port}").register(app)
        app.add_middleware(DomainRouterMiddleware)
        env = patch.dict(os.environ, {"LITELLM_BASE_URL": f"http://127.0.0.1:{port}"})
        env.start()
        self.addCleanup(env.stop)
        self.port = await self.serve(app)

    async def test_paths_stay_as_they_are(self) -> None:
        import aiohttp
        from yarl import URL

        query = "a=%2Fb&c=1%2C2+3"
        async with aiohttp.ClientSession() as session:
            for path in ("a%2Fb/c", "what%3F.txt", "a%23b.txt", "100%25", "%D1%97%20b", "a//b", ""):
                for prefix, headers in (("/app", {}), ("", {"Host": "litellm.g4f.local"})):
                    with self.subTest(path=path, prefix=prefix):
                        url = URL(f"http://127.0.0.1:{self.port}{prefix}/{path}?{query}", encoded=True)
                        async with session.get(url, headers=headers) as response:
                            data = await response.json()
                        self.assertEqual((data["path"], data["query"]), (f"/{path}", query))

    async def test_headers_are_not_added(self) -> None:
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        writer.write(b"GET /app/a HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        answer = (await reader.read()).decode()
        writer.close()
        # The client does not know gzip, but the target was told so.
        data = json.loads(answer[answer.index("{") : answer.rindex("}") + 1])
        self.assertEqual((data["encoding"], data["agent"]), (None, None))

    @unittest.skipUnless(
        any(importlib.util.find_spec(name) for name in ("websockets", "wsproto")),
        "uvicorn needs a package for WebSockets",
    )
    async def test_the_reason_of_a_closed_socket(self) -> None:
        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(
                f"http://127.0.0.1:{self.port}/a%20b", headers={"Host": "litellm.g4f.local"}
            ) as websocket:
                self.assertEqual(await websocket.receive_str(), "/a%20b")
                await websocket.receive()
                self.assertEqual(websocket.close_code, 4001)


if __name__ == "__main__":
    unittest.main()
