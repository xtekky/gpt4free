"""Provider login fixes: Kilo OAuth routing, Ollama/Grok browser login."""
from __future__ import annotations

import base64
import json
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

from g4f.Provider.free.KiloCode import KiloCode, OAUTH_BASE_URL, is_oauth_token
from g4f.Provider.needs_auth.Grok import Grok
from g4f.Provider.free import Copilot as copilot_module
from g4f.Provider.free.Copilot import Copilot
from g4f.Provider.local.Ollama import Ollama

# The module itself: on Python 3.10 a dotted patch target resolves
# g4f.Provider.local.Ollama through the package attribute, the Local class.
ollama_module = sys.modules[Ollama.__module__]
from g4f.errors import MissingAuthError
from g4f.providers.response import AuthResult


def jwt(claims: dict) -> str:
    part = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"eyJhbGciOiJFZERTQSJ9.{part}.sig"


class TestKiloOAuth(unittest.IsolatedAsyncioTestCase):
    def test_detects_kilo_oauth_tokens(self):
        self.assertTrue(is_oauth_token(jwt({"iss": "https://uts.kiloapps.io"})))
        self.assertFalse(is_oauth_token(jwt({"iss": "https://example.com"})))
        self.assertFalse(is_oauth_token("sk-kilo-123"))
        self.assertFalse(is_oauth_token("a.b.c"))
        self.assertFalse(is_oauth_token(None))

    async def test_oauth_token_uses_ai_gateway(self):
        seen = {}

        async def fake_create(cls, model, messages, api_key=None, base_url=None, **kwargs):
            seen["base_url"] = base_url
            yield "ok"

        token = jwt({"iss": "https://uts.kiloapps.io"})
        parent = KiloCode.__mro__[1]
        with patch.object(parent, "create_async_generator", classmethod(fake_create)):
            chunks = [c async for c in KiloCode.create_async_generator("m", [], api_key=token)]
            self.assertEqual(chunks, ["ok"])
            self.assertEqual(seen["base_url"], OAUTH_BASE_URL)
            [c async for c in KiloCode.create_async_generator("m", [], api_key="sk-kilo-123")]
            self.assertIsNone(seen["base_url"])


class FakePage:
    def __init__(self, signed_in, cookies):
        self.signed_in = signed_in
        self.cookies = cookies

    async def send(self, _command):
        return {"cookies": self.cookies}

    async def evaluate(self, *_args, **_kwargs):
        return self.signed_in

    async def close(self):
        pass


class FakeBrowser:
    def __init__(self, page):
        self.page = page

    async def get(self, _url):
        return self.page


class TestProviderSubmoduleAttributes(unittest.TestCase):
    def test_submodule_names_are_not_shadowed_by_providers(self):
        # g4f.Provider.local is the subpackage, g4f.Provider.Local the
        # provider.  Returning the class for the lowercase name breaks
        # dotted traversal such as the mock.patch target below on
        # Python 3.10 (same for glm/GLM and qwen/Qwen).
        import g4f.Provider as provider_pkg

        for submodule, provider in [
            ("local", "Local"),
            ("glm", "GLM"),
            ("qwen", "Qwen"),
        ]:
            module = getattr(provider_pkg, submodule)
            self.assertIsInstance(module, types.ModuleType, submodule)
            self.assertIs(module, sys.modules[f"g4f.Provider.{submodule}"])
            self.assertEqual(getattr(provider_pkg, provider).__name__, provider)
        with patch("g4f.Provider.local.Ollama.get_cookies_dir"):
            pass


class TestOllamaLogin(unittest.IsolatedAsyncioTestCase):
    async def test_login_updates_live_cookie_cache(self):
        page = FakePage(True, [
            {"name": "wos-session", "value": "s", "domain": "ollama.com"},
            {"name": "aid", "value": "a", "domain": "ollama.com"},
        ])
        with patch("g4f.requests.get_nodriver", new_callable=AsyncMock,
                   return_value=(FakeBrowser(page), AsyncMock())), \
                patch.object(ollama_module, "get_cookies_dir") as cookies_dir, \
                patch.object(ollama_module, "set_cookies") as set_cookies:
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                cookies_dir.return_value = tmp
                result = await Ollama.login(timeout=1)
        self.assertTrue(result["success"])
        set_cookies.assert_called_once_with("ollama.com", {"wos-session": "s", "aid": "a"})


class TestGrokLogin(unittest.IsolatedAsyncioTestCase):
    async def test_login_saves_auth_cache(self):
        auth = AuthResult(cookies={"sso": "x"}, headers={})
        with patch.object(Grok, "_browser_auth", new_callable=AsyncMock, return_value=auth) as browser_auth, \
                patch.object(Grok, "write_cache_file") as write:
            result = await Grok.login()
        self.assertTrue(result["success"])
        self.assertFalse(browser_auth.await_args.kwargs["headless"])
        write.assert_called_once()
        self.assertIs(write.call_args.args[1], auth)

    async def test_login_without_sso_cookie_fails(self):
        with patch.object(Grok, "_browser_auth", new_callable=AsyncMock,
                          return_value=AuthResult(cookies={})), \
                patch.object(Grok, "write_cache_file") as write:
            with self.assertRaises(MissingAuthError):
                await Grok.login(timeout=0)
        write.assert_not_called()


class FakeCDPSession:
    def __init__(self, results, **kwargs):
        self.results = list(results)
        self.kwargs = kwargs
        self.navigated = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def navigate(self, url):
        self.navigated = url

    async def evaluate_js(self, _expression):
        result = self.results.pop(0) if self.results else False
        if isinstance(result, Exception):
            raise result
        return result


class TestCopilotLogin(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_account_token(self):
        sessions = []

        def factory(**kwargs):
            sessions.append(FakeCDPSession([RuntimeError("navigating"), False, True], **kwargs))
            return sessions[-1]

        with patch.object(copilot_module, "CDPSession", side_effect=factory), \
                patch("asyncio.sleep", new_callable=AsyncMock):
            result = await Copilot.login()
        self.assertTrue(result["success"])
        self.assertFalse(sessions[0].kwargs["headless"])
        self.assertEqual(sessions[0].navigated, Copilot.url)

    async def test_times_out_without_sign_in(self):
        with patch.object(copilot_module, "CDPSession",
                          side_effect=lambda **kw: FakeCDPSession([], **kw)):
            with self.assertRaises(MissingAuthError):
                await Copilot.login(timeout=0)



class FakeChatCDPSession:
    """Replays websocket events into the queue the provider registers."""

    def __init__(self, events, **kwargs):
        self.events = events
        self.kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def set_event_filter(self, _methods):
        pass

    def add_event_handler(self, method, queue):
        if method == "Network.webSocketCreated":
            for event in self.events:
                queue.put_nowait(event)

    def remove_event_handler(self, _method, _queue):
        pass

    async def navigate(self, url):
        self.navigated = url

    async def evaluate_js(self, _expression):
        return True

    async def insert_text_and_submit(self, prompt):
        self.prompt = prompt


class TestCopilotChatSocket(unittest.IsolatedAsyncioTestCase):
    CHAT_WS = "wss://copilot.microsoft.com/c/api/chat?api-version=2"
    EVENTS = [
        {"_method": "Network.webSocketCreated", "requestId": "chat", "url": CHAT_WS},
        {"_method": "Network.webSocketCreated", "requestId": "other", "url": "wss://example.invalid/ws"},
        {"_method": "Network.webSocketFrameReceived", "requestId": "other",
         "response": {"payloadData": json.dumps({"event": "appendText", "text": "noise "})}},
        {"_method": "Network.webSocketFrameReceived", "requestId": "chat",
         "response": {"payloadData": json.dumps({"event": "appendText", "text": "hello"})}},
        {"_method": "Network.webSocketFrameReceived", "requestId": "chat",
         "response": {"payloadData": json.dumps({"event": "done"})}},
    ]

    async def collect_text(self, provider):
        with patch.object(copilot_module, "CDPSession",
                          side_effect=lambda **kw: FakeChatCDPSession(self.EVENTS, **kw)):
            chunks = [
                chunk async for chunk in provider.create_async_generator(
                    "Copilot", [{"role": "user", "content": "hi"}], timeout=1
                )
            ]
        return "".join(chunk for chunk in chunks if isinstance(chunk, str))

    async def test_session_pins_the_consumer_chat_socket(self):
        from g4f.Provider.free.CopilotSession import CopilotSession

        self.assertEqual(await self.collect_text(CopilotSession), "hello")

    async def test_copilot_reads_every_socket(self):
        self.assertEqual(await self.collect_text(Copilot), "noise hello")

    def test_only_copilot_offers_login(self):
        from g4f.Provider.free.CopilotSession import CopilotSession

        self.assertTrue(hasattr(Copilot, "login"))
        self.assertFalse(hasattr(CopilotSession, "login"))


class TestCopilotSignalRStream(unittest.TestCase):
    def test_signalr_record_separator_frames_do_not_leak_raw_json(self):
        samples = [
            ("{}\x1e", []),
            (
                '{"type":1,"target":"update","arguments":[{"writeAtCursor":"Hello"}]}\x1e',
                [{"event": "appendText", "text": "Hello"}],
            ),
            (
                '{"type":2,"invocationId":"0","item":{"result":{"value":"Success"}}}\x1e',
                [{"event": "done"}],
            ),
            ('{"type":3,"invocationId":"0"}\x1e', []),
            ('{"type":6}\x1e', []),
            ('{"type":7,"sequenceId":1}\x1e', []),
        ]
        for payload, expected in samples:
            with self.subTest(payload=payload):
                self.assertEqual(
                    list(copilot_module.iter_stream_events(payload, allow_plain_text=True)),
                    expected,
                )

    def test_multiple_signalr_frames_in_single_payload(self):
        payload = (
            "{}\x1e"
            '{"type":1,"target":"update","arguments":[{"conversationId":"cid-1","writeAtCursor":"Hi "}]}\x1e'
            '{"type":1,"target":"update","arguments":[{"writeAtCursor":"there"}]}\x1e'
            '{"type":2,"invocationId":"0","item":{"result":{"value":"Success"}}}\x1e'
        )
        self.assertEqual(
            list(copilot_module.iter_stream_events(payload, allow_plain_text=True)),
            [
                {"event": "startMessage", "conversationId": "cid-1"},
                {"event": "appendText", "text": "Hi "},
                {"event": "appendText", "text": "there"},
                {"event": "done"},
            ],
        )

    def test_skips_noise_message_types_throttling_and_malformed_json(self):
        noise_frames = [
            '{"type":1,"target":"update","arguments":[{"messages":[{"messageType":"NetworkInfo","text":"net"},{"messageType":"TypingIndicator","text":"..."}]}]}\x1e',
            '{"type":1,"target":"update","arguments":[{"throttling":{"maxNumUserMessagesInConversation":30}}]}\x1e',
            '{"throttling":{"maxNumUserMessagesInConversation":30}}\x1e',
            '{"type":5}\x1e',
            '{"truncated": true\x1e',
            '{"truncated": true',
        ]
        for payload in noise_frames:
            with self.subTest(payload=payload):
                self.assertEqual(
                    list(copilot_module.iter_stream_events(payload, allow_plain_text=True)),
                    [],
                )

    def test_type_5_with_error_yields_error_event(self):
        payload = '{"type":5,"error":"Connection closed with an error."}\x1e'
        self.assertEqual(
            list(copilot_module.iter_stream_events(payload, allow_plain_text=True)),
            [{"event": "error", "error": "Connection closed with an error."}],
        )

    def test_plain_text_still_emitted_when_allowed(self):
        self.assertEqual(
            list(copilot_module.iter_stream_events("plain chunk", allow_plain_text=True)),
            [{"event": "appendText", "text": "plain chunk"}],
        )
        self.assertEqual(
            list(copilot_module.iter_stream_events("plain chunk", allow_plain_text=False)),
            [],
        )


if __name__ == "__main__":
    unittest.main()
