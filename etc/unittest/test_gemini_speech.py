"""Speech of the Gemini web app: message format and WebChannel stream."""

from __future__ import annotations

import base64
import json
import unittest
from unittest.mock import patch

from aiohttp import web

from g4f.errors import ResponseError
from g4f.Provider.needs_auth import gemini_speech
from g4f.Provider.needs_auth.Gemini import Gemini
from g4f.Provider.needs_auth.gemini_speech import (
    FrameReader,
    _field,
    build_messages,
    extract_audio,
    stream_speech,
)

__all__ = ["TestGeminiSpeechFormat", "TestGeminiSpeechStream"]


def frame(*messages) -> bytes:
    body = json.dumps(messages)
    return f"{len(body)}\n{body}".encode()


def audio_message(audio: bytes) -> list[str]:
    part = _field(1, audio) + _field(3, b"\x08\xc0\xbb\x01")
    return [base64.b64encode(_field(5, 2) + _field(28599812, part)).decode()]


class TestGeminiSpeechFormat(unittest.TestCase):
    def test_messages_match_the_web_app(self):
        # Captured from gemini.google.com.
        settings, text, end = build_messages(
            "Hi! How can I help you today?", "en-DE", "vega")
        self.assertEqual(
            base64.b64encode(settings).decode(),
            "ChNiZXlvbmQtYTJhLW5hcnJhdG9yEADCiI8BCxIJCgVlbi1ERRABgsePARESBGJhcmSC"
            "AQhiYXJkLXdlYuKAxYYODRoFZW4tREUiBHZlZ2E=")
        self.assertEqual(
            base64.b64encode(text).decode(),
            "4vqGai4KHUhpISBIb3cgY2FuIEkgaGVscCB5b3UgdG9kYXk/GgVlbi1ERSIEdmVnYVAI")
        self.assertEqual(base64.b64encode(end).decode(), "GAE=")

    def test_extract_audio(self):
        self.assertEqual(extract_audio(audio_message(b"\xff\xf3abc")[0]), b"\xff\xf3abc")
        self.assertEqual(extract_audio("CAEocA=="), b"")
        with self.assertRaises(ResponseError):
            extract_audio(base64.b64encode(b"\x0a\x7fshort").decode())

    def test_frames_for_any_chunk_size(self):
        data = frame([1, ["noop"]]) + frame([2, ["a"]], [3, ["ü"]]) + frame([4, ["close"]])
        for size in (1, 7, len(data)):
            reader = FrameReader()
            result = [m for i in range(0, len(data), size) for m in reader.feed(data[i:i + size])]
            self.assertEqual(result, [(1, ["noop"]), (2, ["a"]), (3, ["ü"]), (4, ["close"])])


class TestGeminiSpeechStream(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.streams: list[bytes] = []
        self.requests: list[dict[str, str]] = []

        async def opened(request):
            self.form = dict(await request.post())
            self.assertIn("X-Goog-Api-Key:", request.query["$httpHeaders"])
            return web.Response(
                body=frame([0, ["c", "sid", "", 8]]), headers={"X-HTTP-Session-Id": "gsid"})

        async def stream(request):
            self.requests.append(dict(request.query))
            return web.Response(body=self.streams.pop(0))

        app = web.Application()
        app.add_routes([web.post("/channel", opened), web.get("/channel", stream)])
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        self.addAsyncCleanup(self.runner.cleanup)
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = self.runner.addresses[0][1]
        patcher = patch.object(gemini_speech, "CHANNEL_URL", f"http://127.0.0.1:{port}/channel")
        patcher.start()
        self.addCleanup(patcher.stop)

    async def collect(self, text="hi", **kwargs):
        return [chunk async for chunk in stream_speech(text, **kwargs)]

    async def test_stream(self):
        self.streams = [frame([1, ["noop"]]) + frame([2, audio_message(b"one")])
                        + frame([3, audio_message(b"two")], [4, ["CAEocA=="]], [5, ["close"]])]
        chunks = [c async for c in Gemini.synthesize({"text": "hi", "voice": "lyra", "language": "de-DE"})]
        self.assertEqual(chunks, [b"one", b"two"])
        self.assertEqual(self.requests[0]["SID"], "sid")
        self.assertEqual(self.requests[0]["gsessionid"], "gsid")
        self.assertIn(b"lyra", base64.b64decode(self.form["req1___data__"]))
        self.assertIn(b"de-DE", base64.b64decode(self.form["req1___data__"]))

    async def test_continues_a_cut_stream(self):
        self.streams = [frame([1, audio_message(b"one")]) + b"99\n[[2,",
                        frame([1, audio_message(b"one")], [2, audio_message(b"two")], [3, ["close"]])]
        self.assertEqual(await self.collect(), [b"one", b"two"])
        self.assertEqual([r["AID"] for r in self.requests], ["0", "1"])

    async def test_errors(self):
        self.streams = [frame([1, ["close"]])]
        with self.assertRaisesRegex(ResponseError, "no audio"):
            await self.collect()
        self.streams = [b""] * 4
        with self.assertRaisesRegex(ResponseError, "too early"):
            await self.collect()
        with self.assertRaises(ValueError):
            await self.collect(" ")


if __name__ == "__main__":
    unittest.main()
