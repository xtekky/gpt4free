"""On-device models: the LlamaCpp provider and `sandbox-cli llamacpp`."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from g4f.Provider.local import LlamaCpp as llamacpp_module
from g4f.Provider.local.LlamaCpp import LlamaCpp

CLI = Path(__file__).resolve().parents[2] / "bin" / "sandbox-cli"


class FakeLlamaServer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json({"object": "list", "data": [{"id": "gemma-3-1b-it", "object": "model"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length))
        self._json({
            "model": request["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "Hello from the phone"}}],
        })


class TestLlamaCppProvider(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved = LlamaCpp.models, LlamaCpp.default_model, LlamaCpp.base_url
        LlamaCpp.models = []
        # Keep the OpenaiTemplate models cache out of the real cache dir.
        cache_dir = tempfile.TemporaryDirectory()
        self.addCleanup(cache_dir.cleanup)
        env = patch.dict(
            os.environ,
            {"G4F_MODELS_CACHE_FILE": os.path.join(cache_dir.name, "models.json")},
        )
        env.start()
        self.addCleanup(env.stop)
        module = importlib.import_module("g4f.Provider.template.OpenaiTemplate")
        module.clear_models_cache()
        self.addCleanup(module.clear_models_cache)

    def tearDown(self):
        LlamaCpp.models, LlamaCpp.default_model, LlamaCpp.base_url = self.saved

    def test_base_url_from_env(self):
        with patch.dict(os.environ, {"LLAMACPP_BASE_URL": "http://10.0.0.2:9000/"}, clear=False):
            self.assertEqual(llamacpp_module.get_base_url(), "http://10.0.0.2:9000/v1")
        with patch.dict(os.environ, {"LLAMACPP_PORT": "1234"}, clear=False):
            os.environ.pop("LLAMACPP_BASE_URL", None)
            os.environ.pop("LLAMACPP_HOST", None)
            self.assertEqual(llamacpp_module.get_base_url(), "http://127.0.0.1:1234/v1")

    def test_not_running_is_quiet(self):
        LlamaCpp.base_url = "http://127.0.0.1:9/v1"
        self.assertEqual(LlamaCpp.get_models(), ["local"])

    async def test_models_and_chat(self):
        server = HTTPServer(("127.0.0.1", 0), FakeLlamaServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            LlamaCpp.base_url = f"http://127.0.0.1:{server.server_port}/v1"
            self.assertEqual(LlamaCpp.get_models(), ["gemma-3-1b-it"])
            chunks = [
                chunk async for chunk in LlamaCpp.create_async_generator(
                    "", [{"role": "user", "content": "hi"}], stream=False)
            ]
            self.assertIn("Hello from the phone", [c for c in chunks if isinstance(c, str)])
        finally:
            server.shutdown()
            server.server_close()


class FakeLocalLlm:
    """Stands in for dev.g4f.android.LocalLlm (Java, through Chaquopy)."""

    MODEL_NAME = "qwen3-0.6b"

    def __init__(self, socket_path: str):
        self.socket_path = socket_path
        self.started = 0

    def isAvailable(self):
        return True

    def downloadPercent(self):
        return -1

    def ensureRunning(self):
        self.started += 1
        return self.socket_path


class TestLlamaCppOnAndroid(unittest.IsolatedAsyncioTestCase):
    """In the app, llama-server listens on a Unix socket started by LocalLlm."""

    async def asyncSetUp(self):
        from aiohttp import web

        self.requests = []

        async def completions(request):
            self.requests.append(await request.json())
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for chunk in (
                {"choices": [{"index": 0, "delta": {"reasoning_content": "thinking"}}]},
                {"choices": [{"index": 0, "delta": {"content": "Hel"}}]},
                {"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
            ):
                await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            return response

        app = web.Application()
        async def health(request):
            return web.Response(text="ok")

        app.router.add_get("/health", health)
        app.router.add_post("/v1/chat/completions", completions)
        self.tmp = tempfile.TemporaryDirectory()
        self.socket_path = os.path.join(self.tmp.name, "llama.sock")
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.UnixSite(self.runner, self.socket_path).start()
        self.local_llm = FakeLocalLlm(self.socket_path)
        self.default_model = LlamaCpp.default_model
        LlamaCpp.models = []

    async def asyncTearDown(self):
        await self.runner.cleanup()
        self.tmp.cleanup()
        LlamaCpp.models = []
        LlamaCpp.default_model = self.default_model

    async def test_models_without_starting(self):
        with patch.object(llamacpp_module, "android_local_llm", return_value=self.local_llm):
            self.assertEqual(LlamaCpp.get_models(), ["qwen3-0.6b"])
        self.assertEqual(self.local_llm.started, 0)

    async def test_chat_over_the_unix_socket(self):
        from g4f.providers.response import FinishReason, Reasoning, Usage

        with patch.object(llamacpp_module, "android_local_llm", return_value=self.local_llm):
            chunks = [chunk async for chunk in LlamaCpp.create_async_generator(
                "qwen3-0.6b", [{"role": "user", "content": "hi"}], temperature=0.2)]
        self.assertEqual("".join(c for c in chunks if isinstance(c, str)), "Hello")
        self.assertTrue(any(isinstance(c, Reasoning) and c.token == "thinking" for c in chunks))
        self.assertTrue(any(isinstance(c, FinishReason) for c in chunks))
        self.assertTrue(any(isinstance(c, Usage) for c in chunks))
        self.assertEqual(self.local_llm.started, 1)
        self.assertEqual(self.requests[0]["model"], "qwen3-0.6b")
        self.assertEqual(self.requests[0]["temperature"], 0.2)
        self.assertTrue(self.requests[0]["stream"])


class TestLlamaCppInContainer(TestLlamaCppOnAndroid):
    """Container backend: socket bind-mounted from the app, MCP trigger."""

    async def test_socket_env_models_and_chat(self):
        env = {"LLAMACPP_SOCKET": self.socket_path, "LLAMACPP_MODEL": "qwen3-0.6b"}
        with patch.dict(os.environ, env), \
                patch.object(llamacpp_module, "android_local_llm", return_value=None), \
                patch.object(llamacpp_module, "_trigger_android_start") as trigger:
            self.assertEqual(LlamaCpp.get_models(), ["qwen3-0.6b"])
            chunks = [chunk async for chunk in LlamaCpp.create_async_generator(
                "1.7b", [{"role": "user", "content": "hi"}])]
        self.assertEqual("".join(c for c in chunks if isinstance(c, str)), "Hello")
        trigger.assert_called_once_with()
        self.assertEqual(self.requests[0]["model"], "qwen3-0.6b")

    def test_bonsai_alias_resolves_to_local(self):
        from g4f.Provider import ProviderLoader

        for name in ("bonsai", "Bonsai", "bonsai2", "webgpu", "chromeai"):
            self.assertIs(ProviderLoader.from_name(name), LlamaCpp)


class TestSandboxCliLlamaCpp(unittest.TestCase):
    def run_cli(self, *args):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "home").mkdir()
            (root / "bin").mkdir()
            fake = root / "bin" / "llama-server"
            fake.write_text('#!/bin/sh\nprintf "llama-server %s\\n" "$*"\n', encoding="utf-8")
            fake.chmod(0o755)
            env = os.environ.copy()
            env.update({
                "PATH": f"{root / 'bin'}:{env['PATH']}",
                "HOME": str(root / "home"),
                "SANDBOX_SYSTEM_BIN_DIR": str(root / "bin"),
                "G4F_SANDBOX_ENV": str(root / "settings.env"),
            })
            env.pop("LLAMACPP_DEFAULT_MODEL", None)
            env.pop("LLAMACPP_PORT", None)
            return subprocess.run([str(CLI), "llamacpp", *args], env=env, capture_output=True,
                                  text=True, timeout=10, stdin=subprocess.DEVNULL)

    def test_default_model(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().splitlines()[-1],
                         "llama-server --host 127.0.0.1 --port 11435 -hf ggml-org/gemma-3-1b-it-GGUF")

    def test_own_model_is_kept(self):
        for args in (("-m", "/models/x.gguf"), ("--hf-repo=org/repo",), ("-hf", "org/repo")):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                command = result.stdout.strip().splitlines()[-1]
                self.assertNotIn("gemma", command)
                self.assertTrue(command.endswith(" ".join(args)))


if __name__ == "__main__":
    unittest.main()
