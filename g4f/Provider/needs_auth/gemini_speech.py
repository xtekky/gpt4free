"""Speech synthesis of the Gemini web app (its "Listen" button).

The app streams MP3 from Google's speech service over a WebChannel:

1. POST opens a session and carries all request messages: the settings, the
   text and an end marker, each a base64 encoded protobuf message.
2. GET with the returned session id streams numbered messages back as
   ``<length>\\n<json>`` frames, until the message ``["close"]``.

No Google login is needed. The field numbers were taken from the web app's
requests, there is no public schema.
"""

from __future__ import annotations

import base64
import codecs
import json
import random
import string
from typing import Any, AsyncIterator, Iterator, Optional

from aiohttp import ClientSession, ClientTimeout

from ...errors import ResponseError
from ...requests.aiohttp import get_connector
from ...requests.raise_for_status import raise_for_status

__all__ = ["DEFAULT_LANGUAGE", "DEFAULT_VOICE", "FrameReader", "extract_audio", "stream_speech"]

CHANNEL_URL = "https://speechs3proto2-pa.clients6.google.com/s3web/prod/streaming/channel"
# Public key of the web app, the same for every visitor.
WEB_API_KEY = "AIzaSyD6n9asBjvx1yBHfhFhfw_kpS9Faq0BZHM"
DEFAULT_LANGUAGE = "en-US"
DEFAULT_VOICE = "vega"
# The server sends a noop every 30 seconds while the channel is idle.
READ_TIMEOUT = 60
MAX_RECONNECTS = 3

HEADERS = {
    "accept": "*/*",
    "origin": "https://gemini.google.com",
    "referer": "https://gemini.google.com/",
    "user-agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/156.0.0.0 Safari/537.36"
    ),
}
# WebChannel sends the headers of the call as a query parameter.
CHANNEL_HEADERS = {
    "X-Goog-Api-Key": WEB_API_KEY,
    "X-Server-Timeout": "600",
    "X-Goog-Encode-Response-If-Executable": "base64",
    "X-WebChannel-Content-Type": "application/x-protobuf",
}


def _varint(value: int) -> bytes:
    result = bytearray()
    while value > 127:
        result.append(value & 127 | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _field(number: int, value: int | str | bytes) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    data = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _read_fields(data: bytes) -> Iterator[tuple[int, int | bytes]]:
    position = 0

    def varint() -> int:
        nonlocal position
        result = shift = 0
        while True:
            byte = data[position]
            position += 1
            result |= (byte & 127) << shift
            if byte < 128:
                return result
            shift += 7

    try:
        while position < len(data):
            tag = varint()
            wire_type = tag & 7
            if wire_type == 0:
                yield tag >> 3, varint()
                continue
            if wire_type not in (1, 2, 5):
                raise ValueError(f"wire type {wire_type}")
            size = varint() if wire_type == 2 else 8 if wire_type == 1 else 4
            if position + size > len(data):
                raise ValueError("truncated field")
            yield tag >> 3, data[position:position + size]
            position += size
    except (IndexError, ValueError) as e:
        raise ResponseError(f"Gemini speech: invalid message: {e}") from e


def build_messages(text: str, language: str, voice: str) -> list[bytes]:
    voice_settings = _field(3, language) + _field(4, voice)
    return [
        _field(1, "beyond-a2a-narrator")
        + _field(2, 0)
        + _field(293000, _field(2, _field(1, language) + _field(2, 1)))
        + _field(294000, _field(2, "bard") + _field(16, "bard-web"))
        + _field(471476236, voice_settings),
        # 8 is the output format, MP3 with 24 kHz.
        _field(27801516, _field(1, text) + voice_settings + _field(10, 8)),
        _field(3, 1),
    ]


def extract_audio(message: str) -> bytes:
    """Audio of one message; other messages (status, end marker) have none."""
    audio = b""
    for number, value in _read_fields(base64.b64decode(message)):
        if number == 28599812 and isinstance(value, bytes):
            for part, chunk in _read_fields(value):
                if part == 1 and isinstance(chunk, bytes):
                    audio += chunk
    return audio


class FrameReader:
    """Splits the response into its numbered messages, for any chunk size."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._buffer = ""

    def feed(self, chunk: bytes) -> Iterator[tuple[int, Any]]:
        self._buffer += self._decoder.decode(chunk)
        while True:
            length, separator, rest = self._buffer.partition("\n")
            if not separator:
                return
            try:
                size = int(length)
                if len(rest) < size:
                    return
                messages = json.loads(rest[:size])
            except ValueError as e:
                raise ResponseError(f"Gemini speech: invalid frame: {e}") from e
            self._buffer = rest[size:]
            for number, message in messages:
                yield number, message


def _unique() -> str:
    """The "zx" parameter, which keeps proxies from caching the request."""
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=12))


async def stream_speech(
    text: str,
    language: Optional[str] = None,
    voice: Optional[str] = None,
    proxy: Optional[str] = None,
) -> AsyncIterator[bytes]:
    """Yield the MP3 audio of *text* while it is generated."""
    if not text or not text.strip():
        raise ValueError("Missing parameter text")
    messages = build_messages(text, language or DEFAULT_LANGUAGE, voice or DEFAULT_VOICE)
    form = {"count": str(len(messages)), "ofs": "0"}
    for index, message in enumerate(messages):
        form[f"req{index}___data__"] = base64.b64encode(message).decode()

    async with ClientSession(
        headers=HEADERS,
        connector=get_connector(proxy=proxy),
        timeout=ClientTimeout(total=None, sock_connect=30, sock_read=READ_TIMEOUT),
    ) as session:
        async with session.post(CHANNEL_URL, data=form, params={
            "VER": "8",
            "RID": str(random.randint(10000, 99999)),
            "CVER": "22",
            "X-HTTP-Session-Id": "gsessionid",
            "$httpHeaders": "".join(f"{key}:{value}\r\n" for key, value in CHANNEL_HEADERS.items()),
            "zx": _unique(),
            "t": "1",
        }) as response:
            await raise_for_status(response)
            opened = [message for _, message in FrameReader().feed(await response.read())]
            session_ids = [m[1] for m in opened if m and m[0] == "c" and len(m) > 1]
            if not session_ids:
                raise ResponseError("Gemini speech: no session was opened")
            gsessionid = response.headers.get("X-HTTP-Session-Id", "")

        last = 0
        has_audio = False
        for _ in range(MAX_RECONNECTS + 1):
            reader = FrameReader()
            async with session.get(CHANNEL_URL, params={
                "VER": "8",
                "RID": "rpc",
                "SID": session_ids[0],
                "gsessionid": gsessionid,
                # Continues after the last message, if the stream was cut.
                "AID": str(last),
                "CI": "0",
                "TYPE": "xmlhttp",
                "zx": _unique(),
                "t": "1",
            }) as response:
                await raise_for_status(response)
                async for chunk in response.content.iter_any():
                    for number, message in reader.feed(chunk):
                        if number <= last:
                            continue
                        last = number
                        if message == ["close"]:
                            if not has_audio:
                                raise ResponseError("Gemini speech: the response has no audio")
                            return
                        if message and isinstance(message[0], str) and message != ["noop"]:
                            audio = extract_audio(message[0])
                            if audio:
                                has_audio = True
                                yield audio
        raise ResponseError("Gemini speech: the stream ended too early")
