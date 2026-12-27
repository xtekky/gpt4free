"""Meta Muse providers.

``Muse`` drives the muse.ai web client in the CDP browser and reads
replies from its encrypted-websocket tunnel; ``MuseAPI`` talks to
Meta's OpenAI-compatible Model API with the user's own key.
All transport is faked; no browser, no network access.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from g4f.Provider import ProviderLoader
from g4f.errors import MissingAuthError
from g4f.tools.auth import AuthManager

OPENAI_TEMPLATE_MODULE = importlib.import_module("g4f.Provider.template.OpenaiTemplate")
MUSE_MODULE = importlib.import_module("g4f.Provider.needs_auth.Muse")
MuseBrowser = ProviderLoader.from_name("Muse")
Muse = ProviderLoader.from_name("MuseAPI")


class TestMuseProvider(unittest.TestCase):
    def test_registration(self):
        self.assertIn("MuseAPI", ProviderLoader.names)
        self.assertIs(ProviderLoader.from_name("museapi"), Muse)
        self.assertEqual(Muse.get_parent(), "Muse")
        self.assertEqual(Muse.base_url, "https://api.meta.ai/v1")
        self.assertTrue(Muse.needs_auth)
        self.assertTrue(Muse.models_needs_auth)
        self.assertEqual(Muse.default_model, "muse-spark-1.3")

    def test_static_models_and_aliases(self):
        models = Muse.get_models()
        self.assertEqual(
            models,
            [
                "muse-spark-1.3",
                "muse-wonder-1.0",
                "muse-spark-1.2",
                "muse-spark-1.1",
                "muse-ember-1.1",
                "muse-ember-1.0",
            ],
        )
        # Contributor variants were removed from Model API 2026-12-16.
        for alias, target in Muse.model_aliases.items():
            self.assertIn(target, models, alias)
        self.assertNotIn("muse-spark-1.3-contributor", models)

    def test_environment_keys(self):
        with patch.dict(os.environ, {"MODEL_API_KEY": "sk-model"}, clear=True):
            self.assertEqual(AuthManager.load_api_key(Muse), "sk-model")
        with patch.dict(os.environ, {"MUSE_API_KEY": "sk-muse"}, clear=True):
            self.assertEqual(AuthManager.load_api_key(Muse), "sk-muse")

    def test_generation_requires_a_key(self):
        async def collect():
            return [
                chunk
                async for chunk in Muse.create_async_generator(
                    Muse.default_model,
                    [{"role": "user", "content": "hi"}],
                )
            ]

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(MissingAuthError):
                asyncio.run(collect())

    @patch.object(OPENAI_TEMPLATE_MODULE, "StreamSession")
    def test_generation_posts_to_model_api(self, session_type):
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        response = MagicMock(status=200, headers={"content-type": "application/json"})
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        response.json = AsyncMock(
            return_value={
                "model": "muse-spark-1.3",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        session.post.return_value = response
        session_type.return_value = session

        async def collect():
            return [
                chunk
                async for chunk in Muse.create_async_generator(
                    "muse-spark-1.3-contributor",
                    [{"role": "user", "content": "Reply OK"}],
                    api_key="sk-test",
                    stream=False,
                )
            ]

        chunks = asyncio.run(collect())
        self.assertTrue(chunks)
        self.assertEqual(
            session.post.call_args.args[0],
            "https://api.meta.ai/v1/chat/completions",
        )
        # Dead contributor ID is rewritten to the Standard model.
        self.assertEqual(
            session.post.call_args.kwargs["json"]["model"], "muse-spark-1.3"
        )


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_bytes(number: int, value: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def _field_int(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def _envelope(response: bytes) -> bytes:
    return (
        _field_int(1, 0) + _field_int(3, 1)
        + _field_bytes(4, _field_bytes(1, response))
    )


def _head(stream_id: int, headers: dict) -> bytes:
    head = _field_int(1, 200) + b"".join(
        _field_bytes(2, _field_bytes(1, k.encode()) + _field_bytes(2, v.encode()))
        for k, v in headers.items()
    )
    return _envelope(_field_int(1, stream_id) + _field_bytes(3, head))


def _chunk(stream_id: int, data: bytes) -> bytes:
    return _envelope(_field_int(1, stream_id) + _field_bytes(4, _field_bytes(1, data)))


def _end(stream_id: int) -> bytes:
    return _envelope(_field_int(1, stream_id) + _field_bytes(4, _field_int(2, 1)))


class TestMuseTunnelDecoder(unittest.TestCase):
    def test_plain_ndjson_split_across_frames(self):
        decoder = MUSE_MODULE.TunnelDecoder()
        events = []
        for frame in (
            b"\x01\x02junk",  # handshake frame, not an envelope
            _head(10, {"content-type": "application/x-ndjson"}),
            _chunk(10, b'{"event":"a","payload":{}}\n{"event":'),
            _chunk(10, b'"b","payload":{"text":"x"}}\n'),
            _end(10),
        ):
            events.extend(decoder.feed(frame))
        self.assertEqual([e["event"] for e in events], ["a", "b"])
        self.assertEqual(events[1]["payload"]["text"], "x")

    def test_non_ndjson_streams_are_ignored(self):
        decoder = MUSE_MODULE.TunnelDecoder()
        events = list(decoder.feed(_head(2, {"content-type": "image/png"})))
        events += list(decoder.feed(_chunk(2, b'{"event":"nope"}\n')))
        self.assertEqual(events, [])

    def test_zstd_stream(self):
        try:
            from compression import zstd
        except ImportError:
            try:
                import zstandard as zstd
            except ImportError:
                self.skipTest("no zstd codec")
        data = zstd.compress(b'{"event":"delta.text_append","payload":{"text":"Hi"}}\n')
        decoder = MUSE_MODULE.TunnelDecoder()
        events = list(decoder.feed(_head(10, {
            "content-type": "application/x-ndjson", "content-encoding": "zstd",
        })))
        half = len(data) // 2
        events += list(decoder.feed(_chunk(10, data[:half])))
        events += list(decoder.feed(_chunk(10, data[half:])))
        self.assertEqual(events[0]["payload"]["text"], "Hi")


class TestMuseBrowserFlow(unittest.TestCase):
    CHAT = "chat-1"
    AGENT = "agent-1"

    def _events(self, prompt):
        def ev(name, **payload):
            return {"event": name, "payload": payload, "type": "event"}

        backlog_user = ev(
            "message.user", display_text="older message",
            chat_context={"chat_id": self.CHAT}, parent_agent_id=self.AGENT,
        )
        return [
            [backlog_user],
            [
                ev("delta.text_append", session_id=self.CHAT,
                   message_id="assistant-msg-old", text="stale"),
                ev("message.user", display_text=prompt,
                   chat_context={"chat_id": self.CHAT}, parent_agent_id=self.AGENT),
                ev("agent.status", session_id=self.CHAT,
                   activity_code="working", activity_text="working"),
                ev("delta.message_start", session_id=self.CHAT,
                   message_id="assistant-msg-1", metadata={"model": "Muse Spark"}),
                ev("delta.text_append", session_id="other-chat",
                   message_id="assistant-msg-1", text="WRONG"),
                ev("delta.text_append", session_id=self.CHAT,
                   message_id="assistant-msg-1", text="Rot, "),
                ev("delta.text_append", session_id=self.CHAT,
                   message_id="assistant-msg-1", text="Blau"),
                ev("delta.message_done", session_id=self.CHAT,
                   message_id="assistant-msg-1", status="completed"),
                ev("task.status", session_id=self.CHAT,
                   task_id=self.AGENT, status="completed"),
            ],
        ]

    def test_streams_only_the_reply_to_our_message(self):
        prompt = "Two colours?"
        batches = self._events(prompt)

        sent = []

        async def drain(*args):
            # Nothing new arrives before the prompt is sent.
            return batches.pop(0) if sent and batches else []

        async def fake_send(session, text):
            sent.append(text)

        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)

        async def collect():
            return [
                chunk
                async for chunk in MuseBrowser.create_async_generator(
                    "muse-spark", [{"role": "user", "content": prompt}],
                )
            ]

        with patch.object(MUSE_MODULE, "CDPSession", return_value=session), \
                patch.object(MuseBrowser, "_open_chat", AsyncMock()), \
                patch.object(MuseBrowser, "_send", side_effect=fake_send), \
                patch.object(MuseBrowser, "_drain", side_effect=drain), \
                patch.object(MUSE_MODULE.asyncio, "sleep", AsyncMock()):
            chunks = asyncio.run(collect())

        self.assertEqual(sent, [prompt])
        text = "".join(c for c in chunks if isinstance(c, str))
        self.assertEqual(text, "Rot, Blau")
        from g4f.providers.response import FinishReason, ProviderInfo
        self.assertIsInstance(chunks[-1], FinishReason)
        self.assertEqual(chunks[-1].reason, "stop")
        info = [c for c in chunks if isinstance(c, ProviderInfo)]
        self.assertEqual(info[0].get_dict()["model"], "Muse Spark")


if __name__ == "__main__":
    unittest.main()
