from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from g4f.api import litellm_proxy


def setUpModule() -> None:
    # Ignore a litellm.yaml in the user's own config directory.
    empty = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(empty.cleanup)
    config_dir = mock.patch("g4f.config.CONFIG_DIR", empty.name)
    config_dir.start()
    unittest.addModuleCleanup(config_dir.stop)


def _reset_state() -> None:
    litellm_proxy._initialized = False
    litellm_proxy._init_error = None
    litellm_proxy._init_lock = None
    litellm_proxy._litellm_asgi = None


def _fake_litellm(calls: list[dict]) -> dict[str, types.ModuleType]:
    """A minimal stand-in for litellm.proxy.proxy_server."""
    inner = FastAPI()

    @inner.get("/v1/models")
    async def models() -> dict:
        return {"data": [{"id": "fake-model"}], "object": "list"}

    @inner.post("/key/generate")
    async def key_generate() -> dict:
        return {"key": "sk-fake"}

    async def initialize(**kwargs: object) -> None:
        calls.append(dict(kwargs))

    package = types.ModuleType("litellm")
    proxy_pkg = types.ModuleType("litellm.proxy")
    server = types.ModuleType("litellm.proxy.proxy_server")
    server.app = inner  # type: ignore[attr-defined]
    server.initialize = initialize  # type: ignore[attr-defined]
    return {
        "litellm": package,
        "litellm.proxy": proxy_pkg,
        "litellm.proxy.proxy_server": server,
    }


class TestLiteLLMProxyMount(unittest.TestCase):
    def setUp(self) -> None:
        _reset_state()
        self._modules = {
            name: sys.modules.get(name)
            for name in ("litellm", "litellm.proxy", "litellm.proxy.proxy_server")
        }

    def tearDown(self) -> None:
        _reset_state()
        for name, previous in self._modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

    def test_disabled_by_default(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(litellm_proxy.litellm_enabled())
            app = FastAPI()
            self.assertFalse(litellm_proxy.register_litellm_proxy(app))
            mounts = [getattr(r, "path", None) for r in app.routes]
            self.assertNotIn("/litellm", mounts)

    def test_falsy_flag_wins_over_config(self) -> None:
        env = {"G4F_LITELLM": "0", "G4F_LITELLM_CONFIG": "/tmp/litellm.yaml"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(litellm_proxy.litellm_enabled())

    def test_missing_package_is_not_mounted(self) -> None:
        for name in self._modules:
            sys.modules.pop(name, None)
        with (
            mock.patch.dict(os.environ, {"G4F_LITELLM": "1"}, clear=True),
            mock.patch.object(litellm_proxy, "litellm_installed", return_value=False),
        ):
            app = FastAPI()
            self.assertFalse(litellm_proxy.register_litellm_proxy(app))

    def test_mounted_at_prefix_and_initialized_with_config(self) -> None:
        calls: list[dict] = []
        sys.modules.update(_fake_litellm(calls))
        env = {"G4F_LITELLM": "1", "G4F_LITELLM_CONFIG": "/tmp/litellm.yaml"}
        with mock.patch.dict(os.environ, env, clear=True):
            app = FastAPI()
            self.assertTrue(litellm_proxy.register_litellm_proxy(app))
            client = TestClient(app)
            response = client.get("/litellm/v1/models")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["data"][0]["id"], "fake-model")
        self.assertEqual(
            calls, [{"attach_coordination_redis": False, "config": "/tmp/litellm.yaml"}]
        )

    def test_same_route_combining(self) -> None:
        # /v1/* is LiteLLM's public namespace; LiteLLM-only paths (/key/*)
        # are served by LiteLLM at the root; /litellm/* works too.
        calls: list[dict] = []
        sys.modules.update(_fake_litellm(calls))
        env = {"G4F_LITELLM": "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            app = FastAPI()

            @app.get("/v1/models")
            async def g4f_models() -> dict:
                return {"data": [{"id": "g4f-model"}], "object": "list"}

            self.assertTrue(litellm_proxy.register_litellm_proxy(app))
            client = TestClient(app)
            self.assertEqual(
                client.get("/v1/models").json()["data"][0]["id"], "fake-model"
            )
            self.assertEqual(
                client.post("/key/generate").json()["key"], "sk-fake"
            )
            self.assertEqual(
                client.get("/litellm/v1/models").json()["data"][0]["id"],
                "fake-model",
            )

    def test_config_path_envs(self) -> None:
        with mock.patch.dict(os.environ, {"LITELLM_CONFIG": "a.yaml"}, clear=True):
            self.assertEqual(litellm_proxy.config_path(), "a.yaml")
            self.assertTrue(litellm_proxy.litellm_enabled())
        env = {"G4F_LITELLM_CONFIG": "b.yaml", "LITELLM_CONFIG": "a.yaml"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(litellm_proxy.config_path(), "b.yaml")


    def _guarded_app(self, master_key: str | None) -> TestClient:
        """An app with g4f's own authorization in front of a fake LiteLLM."""
        from g4f.api import Api
        from g4f.api.domain_router import register_domain_router

        modules = _fake_litellm([])
        modules["litellm.proxy.proxy_server"].master_key = master_key  # type: ignore[attr-defined]
        sys.modules.update(modules)
        app = FastAPI()

        @app.get("/api/private")
        async def private() -> dict:
            return {"private": True}

        self.assertTrue(litellm_proxy.register_litellm_proxy(app))
        register_domain_router(app)
        Api(app).register_authorization()
        return TestClient(app)

    def test_authenticates_once(self) -> None:
        from g4f.api import AppConfig

        paths = ("/v1/models", "/litellm/v1/models")
        with (
            mock.patch.dict(os.environ, {"G4F_LITELLM": "1"}, clear=True),
            mock.patch.object(AppConfig, "g4f_api_key", "g4f-secret"),
        ):
            # LiteLLM has a master key: it checks its requests, g4f does not.
            client = self._guarded_app("sk-master")
            for path in paths:
                self.assertEqual(client.get(path).status_code, 200, path)
            host = {"host": "litellm.g4f.local"}
            self.assertEqual(client.get("/v1/models", headers=host).status_code, 200)
            # Everything LiteLLM does not serve still needs g4f's key, also
            # the same path on the host of another app.
            self.assertIn(client.get("/api/private").status_code, (401, 403))
            for name in ("ollama", "omniroute", "desktop"):
                response = client.get(
                    "/v1/models", headers={"host": f"{name}.g4f.local"}
                )
                self.assertIn(response.status_code, (401, 403), name)

            # Without a master key LiteLLM accepts anyone: g4f checks.
            _reset_state()
            client = self._guarded_app(None)
            for path in paths:
                self.assertIn(client.get(path).status_code, (401, 403), path)
                response = client.get(
                    path, headers={"Authorization": "Bearer g4f-secret"}
                )
                self.assertEqual(response.status_code, 200, path)

    @unittest.skipUnless(
        importlib.util.find_spec("flask") is not None, "flask not installed"
    )
    def test_gui_paths_stay_with_g4f(self) -> None:
        from flask import Flask

        from g4f.api.disconnect import AbortableWSGIMiddleware

        modules = _fake_litellm([])
        inner = modules["litellm.proxy.proxy_server"].app
        inner.post("/chat/completions")(lambda: {})
        sys.modules.update(modules)
        gui = Flask("gui")
        gui.add_url_rule("/chat/", "chat", lambda: "gui chat")
        with mock.patch.dict(os.environ, {"G4F_LITELLM": "1"}, clear=True):
            app = FastAPI()
            self.assertTrue(litellm_proxy.register_litellm_proxy(app))
            app.mount("/", AbortableWSGIMiddleware(gui))
            client = TestClient(app)
            self.assertEqual(client.get("/chat/").text, "gui chat")
            self.assertEqual(client.post("/key/generate").json()["key"], "sk-fake")


@unittest.skipUnless(
    importlib.util.find_spec("litellm") is not None, "litellm not installed"
)
class TestLiteLLMProxyReal(unittest.TestCase):
    def setUp(self) -> None:
        _reset_state()
        # This directory holds an ``mcp.py`` stub that shadows the real
        # ``mcp`` package LiteLLM imports; drop it so the real import works.
        sys.path[:] = [
            p for p in sys.path if not p.rstrip("/").endswith("etc/unittest")
        ]
        cached = sys.modules.get("mcp")
        if cached is not None and "etc/unittest" in getattr(
            cached, "__file__", ""
        ).replace(os.sep, "/"):
            del sys.modules["mcp"]

    def tearDown(self) -> None:
        _reset_state()
        # LiteLLM keeps the key of the last config in its module globals.
        server = sys.modules.get("litellm.proxy.proxy_server")
        if server is not None:
            server.master_key = None  # type: ignore[attr-defined]
            server.general_settings.clear()  # type: ignore[attr-defined]

    def test_real_proxy_serves_configured_models_on_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "litellm.yaml")
            with open(config, "w", encoding="utf-8") as file:
                file.write(
                    "model_list:\n"
                    "  - model_name: g4f-test-model\n"
                    "    litellm_params:\n"
                    "      model: openai/gpt-4o-mini\n"
                )
            with mock.patch.dict(
                os.environ, {"G4F_LITELLM_CONFIG": config}, clear=True
            ):
                self.assertTrue(litellm_proxy.litellm_enabled())
                app = FastAPI()
                self.assertTrue(litellm_proxy.register_litellm_proxy(app))
                response = TestClient(app).get("/litellm/v1/models")
            self.assertEqual(response.status_code, 200)
            ids = [m["id"] for m in response.json()["data"]]
            self.assertIn("g4f-test-model", ids)

    def test_admin_ui_assets_are_served(self) -> None:
        with mock.patch.dict(os.environ, {"G4F_LITELLM": "1"}, clear=True):
            app = FastAPI()
            self.assertTrue(litellm_proxy.register_litellm_proxy(app))
            client = TestClient(app)
            page = client.get("/ui/")
            self.assertEqual(page.status_code, 200)
            assets = set(re.findall(r'(?:src|href)="(/[^"]+\.(?:js|css))', page.text))
            self.assertTrue(assets)
            for asset in assets:
                self.assertEqual(client.get(asset).status_code, 200, asset)

    def test_g4f_provider_through_litellm_v1_route(self) -> None:
        # POST /v1/chat/completions with model g4f/<model> is LiteLLM's
        # route, answered by g4f as its custom provider (in-process).
        seen: dict[str, object] = {}

        async def fake_create(model: str, messages: object, stream: bool = False, **kwargs: object) -> object:
            seen["model"] = model
            seen["messages"] = messages
            return {
                "choices": [
                    {
                        "message": {"content": "hello from g4f"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                    "total_tokens": 7,
                },
            }

        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "litellm.yaml")
            with open(config, "w", encoding="utf-8") as file:
                file.write("model_list: []\n")
            with (
                mock.patch.dict(os.environ, {"G4F_LITELLM_CONFIG": config}, clear=True),
                mock.patch.object(litellm_proxy, "_g4f_create", fake_create),
            ):
                app = FastAPI()
                self.assertTrue(litellm_proxy.register_litellm_proxy(app))
                response = TestClient(app, raise_server_exceptions=False).post(
                    "/v1/chat/completions",
                    json={
                        "model": "g4f/some-model",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
            self.assertEqual(response.status_code, 200, response.text[:500])
            content = response.json()["choices"][0]["message"]["content"]
            self.assertEqual(content, "hello from g4f")
            self.assertEqual(seen["model"], "some-model")

    def _post_g4f(self, stream: bool, config_text: str = "model_list: []\n") -> object:
        """Ask for a tool call through LiteLLM, from a fake g4f provider."""
        from g4f.client import AsyncClient
        from g4f.providers.base_provider import AsyncGeneratorProvider
        from g4f.providers.response import Reasoning, ToolCalls, Usage

        seen = self.seen = {}

        class FakeProvider(AsyncGeneratorProvider):
            working = True
            supports_native_tools = True

            @classmethod
            async def create_async_generator(cls, model, messages, **kwargs):  # type: ignore[no-untyped-def, override]
                seen.update(kwargs)
                yield Reasoning("thinking")
                yield "let me look"
                yield ToolCalls([
                    {
                        "id": f"call_{index}",
                        "index": index,
                        "type": "function",
                        "function": {"name": "look", "arguments": '{"n": %d}' % index},
                    }
                    for index in range(2)
                ])
                yield Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7)

        def client() -> AsyncClient:
            return AsyncClient(provider=FakeProvider)

        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "litellm.yaml")
            with open(config, "w", encoding="utf-8") as file:
                file.write(config_text)
            with open(os.path.join(tmp, "own_llm.py"), "w", encoding="utf-8") as file:
                file.write("from litellm import CustomLLM\nhandler = CustomLLM()\n")
            with (
                mock.patch.dict(os.environ, {"G4F_LITELLM_CONFIG": config}, clear=True),
                mock.patch.object(litellm_proxy, "_config_with_g4f_model", lambda c: c)
                if "own_llm" in config_text
                else mock.patch.dict(os.environ, {}),
                mock.patch("g4f.client.AsyncClient", client),
            ):
                app = FastAPI()
                self.assertTrue(litellm_proxy.register_litellm_proxy(app))
                response = TestClient(app, raise_server_exceptions=False).post(
                    "/v1/chat/completions",
                    json={
                        "model": "g4f/some-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": stream,
                        "stream_options": {"include_usage": True} if stream else None,
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "look",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            }
                        ],
                    },
                )
        self.assertEqual(response.status_code, 200, response.text[:500])
        return response

    def test_tool_calls_usage_and_reasoning(self) -> None:
        data = self._post_g4f(stream=False).json()  # type: ignore[attr-defined]
        choice = data["choices"][0]
        self.assertEqual(self.seen["tools"][0]["function"]["name"], "look")
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "let me look")
        self.assertEqual(choice["message"]["reasoning_content"], "thinking")
        self.assertEqual(
            [c["function"]["arguments"] for c in choice["message"]["tool_calls"]],
            ['{"n": 0}', '{"n": 1}'],
        )
        self.assertEqual(data["usage"]["total_tokens"], 7)

    def test_streamed_tool_calls_usage_and_reasoning(self) -> None:
        response = self._post_g4f(stream=True)
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()  # type: ignore[attr-defined]
            if line.startswith("data: {")
        ]
        choices = [c for event in events for c in event.get("choices") or []]
        deltas = [c["delta"] for c in choices]
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "let me look")
        self.assertEqual(
            "".join(d.get("reasoning_content") or "" for d in deltas), "thinking"
        )
        calls = [c for d in deltas for c in d.get("tool_calls") or []]
        self.assertEqual(
            [(c["index"], c["id"], c["function"]["arguments"]) for c in calls],
            [(0, "call_0", '{"n": 0}'), (1, "call_1", '{"n": 1}')],
        )
        self.assertEqual(
            [c["finish_reason"] for c in choices if c.get("finish_reason")],
            ["tool_calls"],
        )
        usages = [e["usage"] for e in events if e.get("usage")]
        self.assertEqual(usages[-1]["total_tokens"], 7)

    def test_g4f_survives_a_configured_provider_map(self) -> None:
        self._post_g4f(
            stream=False,
            config_text=(
                "model_list:\n"
                "  - model_name: g4f/*\n"
                "    litellm_params:\n"
                "      model: g4f/*\n"
                "litellm_settings:\n"
                "  custom_provider_map:\n"
                "    - provider: own\n"
                "      custom_handler: own_llm.handler\n"
            ),
        )

    def test_master_key_is_the_only_key_asked_for(self) -> None:
        from g4f.api import Api, AppConfig

        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "litellm.yaml")
            with open(config, "w", encoding="utf-8") as file:
                file.write("general_settings:\n  master_key: sk-master\n")
            with (
                mock.patch.dict(os.environ, {"G4F_LITELLM_CONFIG": config}, clear=True),
                mock.patch.object(AppConfig, "g4f_api_key", "g4f-secret"),
            ):
                app = FastAPI()
                self.assertTrue(litellm_proxy.register_litellm_proxy(app))
                Api(app).register_authorization()
                client = TestClient(app, raise_server_exceptions=False)
                good = {"Authorization": "Bearer sk-master"}
                bad = {"Authorization": "Bearer sk-wrong"}
                self.assertEqual(client.get("/v1/models", headers=good).status_code, 200)
                self.assertGreaterEqual(client.get("/v1/models").status_code, 400)
                self.assertGreaterEqual(
                    client.get("/v1/models", headers=bad).status_code, 400
                )


if __name__ == "__main__":
    unittest.main()
