from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any, Iterator, Optional

from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import get_last_user_message
from ..template import OpenaiTemplate
from ...errors import MissingAuthError, MissingRequirementsError
from ...providers.response import FinishReason, ProviderInfo, Reasoning
from ...requests.cdp import CDPSession
from ...requests.login_lock import browser_login, raise_if_closed
from ...typing import AsyncResult, Messages
from ... import debug


def _zstd_decompressor() -> Any:
    """Streaming zstd decoder: stdlib on 3.14+, else ``zstandard``."""
    try:
        from compression import zstd

        return zstd.ZstdDecompressor()
    except ImportError:
        pass
    try:
        import zstandard

        return zstandard.ZstdDecompressor().decompressobj()
    except ImportError:
        raise MissingRequirementsError(
            'Muse needs a zstd decoder: install "zstandard" (or use Python 3.14+)'
        )


# --- muse.ai tunnel framing ------------------------------------------------
#
# muse.ai (web client "hatch-web") runs its whole API over one websocket.
# Every frame is AES-GCM encrypted in the page; the plaintext is protobuf:
#
#   Envelope { 1: id, 2, 3, 4: Payload }
#   Payload  { 1: Response, 2: Request }
#   Request  { 1: stream_id, 2: { 1: method, 2: path, 3: [header], 4: body } }
#   Response { 1: stream_id, 3: Head { 1: status, 2: [Header {1: k, 2: v}] },
#                            4: Body { 1: chunk | 2: end } }
#
# Bodies are zstd streams (``content-encoding: zstd``).  Chat replies are
# not in the ``POST /chat/stream`` response (that is only an ack) but in
# the long-lived ``POST /chat/subscribe`` ndjson stream, opened at page
# load: ``message.user``, ``delta.message_start``, ``delta.text_append``,
# ``delta.message_done``, ``agent.status`` and ``task.status`` events.
# The frames are read by hooking ``crypto.subtle.decrypt`` in the page;
# the page itself sends the message, so no key or crypto is reimplemented.


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return result, pos


def parse_protobuf(data: bytes) -> list[tuple[int, Any]]:
    """Decode one protobuf message into ``(field, value)`` pairs."""
    fields: list[tuple[int, Any]] = []
    pos = 0
    while pos < len(data):
        key, pos = _read_varint(data, pos)
        number, wire = key >> 3, key & 7
        value: Any
        if wire == 0:
            value, pos = _read_varint(data, pos)
        elif wire == 2:
            length, pos = _read_varint(data, pos)
            if pos + length > len(data):
                raise ValueError("truncated field")
            value = data[pos:pos + length]
            pos += length
        elif wire == 1:
            value, pos = data[pos:pos + 8], pos + 8
        elif wire == 5:
            value, pos = data[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        fields.append((number, value))
    return fields


def _field(fields: list[tuple[int, Any]], number: int) -> Any:
    for key, value in fields:
        if key == number:
            return value
    return None


class TunnelDecoder:
    """Turn decrypted tunnel frames into ndjson events.

    Only streams answered with an ndjson content type are decoded; image
    and JSON responses are skipped without decompressing them.
    """

    def __init__(self) -> None:
        self._streams: dict[int, dict[str, Any]] = {}

    def feed(self, frame: bytes) -> Iterator[dict[str, Any]]:
        try:
            payload = _field(parse_protobuf(frame), 4)
            items = parse_protobuf(payload) if isinstance(payload, bytes) else []
        except ValueError:
            return  # handshake / keepalive frames are not envelopes
        for number, value in items:
            if number != 1 or not isinstance(value, bytes):
                continue
            try:
                response = parse_protobuf(value)
            except ValueError:
                continue
            stream_id = _field(response, 1)
            head = _field(response, 3)
            if isinstance(head, bytes):
                self._open(stream_id, head)
                continue
            body = _field(response, 4)
            if not isinstance(body, bytes):
                continue
            yield from self._body(stream_id, body)

    def _open(self, stream_id: int, head: bytes) -> None:
        headers: dict[str, str] = {}
        try:
            for number, value in parse_protobuf(head):
                if number == 2 and isinstance(value, bytes):
                    header = parse_protobuf(value)
                    name, val = _field(header, 1), _field(header, 2)
                    if isinstance(name, bytes) and isinstance(val, bytes):
                        headers[name.decode().lower()] = val.decode(errors="replace")
        except ValueError:
            return
        if "ndjson" not in headers.get("content-type", ""):
            self._streams.pop(stream_id, None)
            return
        self._streams[stream_id] = {
            "zstd": _zstd_decompressor()
            if headers.get("content-encoding") == "zstd" else None,
            "buffer": "",
        }

    def _body(self, stream_id: int, body: bytes) -> Iterator[dict[str, Any]]:
        stream = self._streams.get(stream_id)
        if stream is None:
            return
        try:
            chunk = _field(parse_protobuf(body), 1)
        except ValueError:
            return
        if not isinstance(chunk, bytes):
            # End of the response stream.
            self._streams.pop(stream_id, None)
            return
        if stream["zstd"] is not None:
            try:
                chunk = stream["zstd"].decompress(chunk)
            except Exception as error:
                debug.error(f"Muse: zstd stream {stream_id} broke: {error}")
                self._streams.pop(stream_id, None)
                return
        stream["buffer"] += chunk.decode("utf-8", errors="replace")
        *lines, stream["buffer"] = stream["buffer"].split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                yield event


# Records decrypted websocket plaintext in call order. A slot is reserved
# when decrypt() is called and filled when it resolves, and the reader
# only drains filled slots, so frames are never reordered.
HOOK_JS = r"""
(() => {
  if (window.__g4fMuse) return;
  const frames = window.__g4fMuse = [];
  const subtle = crypto && crypto.subtle;
  if (!subtle || !subtle.decrypt) return;
  const decrypt = subtle.decrypt.bind(subtle);
  const toBase64 = (bytes) => {
    let out = "";
    for (let i = 0; i < bytes.length; i += 0x8000)
      out += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(out);
  };
  subtle.decrypt = function (...args) {
    const slot = frames.length;
    frames.push(null);
    const result = decrypt(...args);
    result.then(
      (plain) => { try { frames[slot] = toBase64(new Uint8Array(plain)); } catch (e) { frames[slot] = ""; } },
      () => { frames[slot] = ""; }
    );
    return result;
  };
})();
"""

DRAIN_JS = """
(() => {
  const frames = window.__g4fMuse;
  if (!frames) return null;
  // Cap one reply well below the CDP socket's message size limit.
  let n = 0, size = 0;
  while (n < frames.length && frames[n] !== null && (n === 0 || size + frames[n].length < 524288)) {
    size += frames[n].length;
    n++;
  }
  return frames.splice(0, n);
})()
"""

COMPOSER = "textarea[aria-label]"
HAS_COMPOSER_JS = f"!!document.querySelector({json.dumps(COMPOSER)})"
_COMPOSER_BUTTONS = f"""
  let root = document.querySelector({json.dumps(COMPOSER)});
  for (let i = 0; root && i < 6; i++) root = root.parentElement;
  const buttons = root ? [...root.querySelectorAll("button")] : [];
"""
# Focus the composer and remember its buttons: the send button only
# appears once there is text, and its label is localized.
FOCUS_COMPOSER_JS = f"""
(() => {{
  const box = document.querySelector({json.dumps(COMPOSER)});
  if (!box) return false;
  {_COMPOSER_BUTTONS}
  window.__g4fMuseButtons = new Set(buttons);
  box.focus();
  box.select();
  return true;
}})()
"""
COMPOSER_VALUE_JS = f"document.querySelector({json.dumps(COMPOSER)})?.value ?? ''"
CLICK_SEND_JS = f"""
(() => {{
  {_COMPOSER_BUTTONS}
  const known = window.__g4fMuseButtons || new Set();
  const send = buttons.filter((b) => !known.has(b) && !b.disabled).pop();
  if (!send) return false;
  send.click();
  return true;
}})()
"""


def _same_text(a: Any, b: str) -> bool:
    return isinstance(a, str) and " ".join(a.split()) == " ".join(b.split())


# Task states that end a turn; "running" and others keep it open.
_DONE_STATES = {"completed", "failed", "error", "cancelled", "canceled", "stopped"}


class Muse(AsyncGeneratorProvider, ProviderModelMixin):
    """Chat with the muse.ai personal agent through the shared browser.

    muse.ai has no public API for the agent; the web client tunnels its
    HTTP API through an encrypted websocket.  This provider drives the
    signed-in muse.ai page in the CDP browser: it types the prompt into
    the chat composer and reads the reply from the decrypted
    ``/chat/subscribe`` event stream.  Muse keeps one persistent agent
    chat per account, so only the last user message is sent; history
    lives on muse.ai.  Sign in once in the visible browser window.

    For Meta's key-based Model API use ``MuseAPI``.
    """

    label = "Meta Muse"
    url = "https://muse.ai"
    login_url = "https://muse.ai"
    working = True
    use_nodriver = True
    needs_auth = True
    use_stream_timeout = False

    default_model = "muse-spark"
    models = [default_model]
    model_aliases = {
        "Muse Spark": default_model,
        "muse-spark-1.3": default_model,
    }

    login_timeout = 120
    send_timeout = 30

    @classmethod
    async def _drain(cls, session: CDPSession, decoder: TunnelDecoder) -> list[dict[str, Any]]:
        frames = await session.evaluate_js(DRAIN_JS)
        events: list[dict[str, Any]] = []
        for frame in frames or []:
            if frame:
                events.extend(decoder.feed(base64.b64decode(frame)))
        return events

    @classmethod
    async def _open_chat(cls, session: CDPSession, decoder: TunnelDecoder) -> None:
        await session.call("Page.addScriptToEvaluateOnNewDocument", source=HOOK_JS)
        await session.navigate(cls.url)
        # The login form is on muse.ai itself and the browser is visible,
        # so a manual sign-in also completes this wait.
        deadline = time.monotonic() + cls.login_timeout
        while time.monotonic() < deadline:
            try:
                if await session.evaluate_js(HAS_COMPOSER_JS):
                    break
                await cls._drain(session, decoder)  # keep the zstd streams in step
            except MissingRequirementsError:
                raise
            except Exception:
                pass  # page is navigating
            await asyncio.sleep(0.5)
        else:
            raise MissingAuthError(
                "Muse: sign in to muse.ai in the browser window (no chat composer found)"
            )
        if await session.evaluate_js("window.__g4fMuse === undefined"):
            raise RuntimeError("Muse: websocket hook was not installed")

    @classmethod
    async def _send(cls, session: CDPSession, prompt: str) -> None:
        if not await session.evaluate_js(FOCUS_COMPOSER_JS):
            raise RuntimeError("Muse: chat composer disappeared")
        await session.call("Input.insertText", text=prompt)
        await asyncio.sleep(0.3)
        if not _same_text(await session.evaluate_js(COMPOSER_VALUE_JS), prompt):
            raise RuntimeError("Muse: could not type into the chat composer")
        await session.call(
            "Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter",
            windowsVirtualKeyCode=13, nativeVirtualKeyCode=13, text="\r",
        )
        await session.call(
            "Input.dispatchKeyEvent", type="keyUp", key="Enter", code="Enter",
            windowsVirtualKeyCode=13, nativeVirtualKeyCode=13,
        )
        for _ in range(10):
            await asyncio.sleep(0.3)
            if not (await session.evaluate_js(COMPOSER_VALUE_JS)).strip():
                return
        # Enter did not send (e.g. the composer treats it as a newline).
        if not await session.evaluate_js(CLICK_SEND_JS):
            raise RuntimeError("Muse: send button not found")

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        proxy: Optional[str] = None,
        timeout: Optional[int] = None,
        prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        if prompt is None:
            prompt = get_last_user_message(messages, False)
        if not prompt or not prompt.strip():
            raise ValueError("Muse: empty prompt")
        idle_timeout = timeout or 300
        decoder = TunnelDecoder()
        async with CDPSession(proxy=proxy, headless=False) as session:
            await cls._open_chat(session, decoder)
            # Let the page finish hydrating and replaying its backlog;
            # input typed earlier can be dropped by the composer.
            for _ in range(6):
                await asyncio.sleep(0.5)
                await cls._drain(session, decoder)
            await cls._send(session, prompt)

            chat_id: Optional[str] = None
            task_id: Optional[str] = None
            message_ids: set[str] = set()
            current_message: Optional[str] = None
            emitted = False
            done_message = False
            sent_at = last_event = time.monotonic()

            while True:
                events = await cls._drain(session, decoder)
                now = time.monotonic()
                if events:
                    last_event = now
                for event in events:
                    name = event.get("event")
                    payload = event.get("payload") or {}
                    if not isinstance(payload, dict):
                        continue
                    if chat_id is None:
                        # Wait for our own message to be echoed back; the
                        # subscription also replays older user messages.
                        inner = payload.get("payload") or {}
                        if (
                            name == "message.user"
                            and not payload.get("is_thread")
                            and (
                                _same_text(payload.get("display_text"), prompt)
                                or _same_text(inner.get("content"), prompt)
                            )
                        ):
                            context = payload.get("chat_context") or {}
                            chat_id = context.get("chat_id") or payload.get("session_id")
                            task_id = payload.get("parent_agent_id")
                        continue
                    session_id = payload.get("session_id")
                    if session_id and session_id != chat_id:
                        continue
                    if name == "delta.message_start":
                        message_id = payload.get("message_id")
                        if message_id:
                            message_ids.add(message_id)
                            if emitted and message_id != current_message:
                                yield "\n\n"
                            current_message = message_id
                        model_name = (payload.get("metadata") or {}).get("model")
                        if model_name:
                            yield ProviderInfo(**cls.get_dict(), model=model_name)
                    elif name == "delta.text_append":
                        if payload.get("message_id") in message_ids and payload.get("text"):
                            emitted = True
                            yield payload["text"]
                    elif name == "delta.message_done":
                        if payload.get("message_id") in message_ids:
                            done_message = True
                            status = payload.get("status")
                            if status and status != "completed":
                                debug.log(f"Muse: message ended with status {status}")
                    elif name == "agent.status":
                        text = payload.get("activity_text")
                        if text and payload.get("activity_code") not in ("online", "responding"):
                            yield Reasoning(status=text)
                    elif name == "task.status":
                        if task_id and payload.get("task_id") not in (None, task_id):
                            continue
                        status = payload.get("status")
                        if status in _DONE_STATES:
                            if status != "completed" and not emitted:
                                raise RuntimeError(f"Muse: task {status}")
                            yield FinishReason("stop" if status == "completed" else "error")
                            return
                if chat_id is None and now - sent_at > cls.send_timeout:
                    raise RuntimeError("Muse: the message was not sent (no echo from muse.ai)")
                if done_message and now - last_event > 10:
                    # Message finished but no task.status arrived.
                    yield FinishReason("stop")
                    return
                if now - (sent_at if chat_id is None else last_event) > idle_timeout:
                    if emitted:
                        yield FinishReason("length")
                        return
                    raise TimeoutError("Muse: no reply from muse.ai")
                await asyncio.sleep(0.2)

    @classmethod
    @browser_login
    async def login(cls, proxy: Optional[str] = None, timeout: int = 300) -> dict[str, Any]:
        """Wait until the user is signed in to muse.ai in the visible browser."""
        async with CDPSession(proxy=proxy, headless=False) as session:
            await session.navigate(cls.url)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    if await session.evaluate_js(HAS_COMPOSER_JS):
                        return {"success": True, "message": "Login successful"}
                except Exception:
                    raise_if_closed(session, "Muse")
                await asyncio.sleep(2)
        raise MissingAuthError("Muse: login was not completed in the browser window in time")


class MuseAPI(OpenaiTemplate):
    """Meta Muse models via the official Meta Model API.

    OpenAI-compatible Chat Completions at ``api.meta.ai/v1`` serving the
    Muse model family behind the agent: Muse Wonder, Muse Spark and Muse
    Ember, all multimodal (text/image/video/audio/PDF in, text out) with
    a 1,048,576-token context window.

    Needs a Model API key from the dev.meta.ai dashboard, passed as
    ``api_key`` or via ``MODEL_API_KEY`` (Meta's documented variable;
    ``MUSE_API_KEY`` also works).  Pay-as-you-go, Standard mode only:
    the ``-contributor`` Spark variants were removed from Model API
    on 2026-12-16, so they alias to the Standard IDs.  Model list
    verified 2026-12-17 against dev.meta.ai/docs/models and
    /docs/choose-a-model; live generation is untested (no key).
    """

    label = "Meta Muse (Model API)"
    parent = "Muse"
    url = "https://muse.ai"
    login_url = "https://dev.meta.ai"
    base_url = "https://api.meta.ai/v1"
    working = True
    needs_auth = True
    models_needs_auth = True
    default_model = "muse-spark-1.3"
    models = [
        default_model,
        "muse-wonder-1.0",
        "muse-spark-1.2",
        "muse-spark-1.1",
        "muse-ember-1.1",
        "muse-ember-1.0",
    ]
    vision_models = list(models)
    model_aliases = {
        "muse-spark": default_model,
        "muse-wonder": "muse-wonder-1.0",
        "muse-ember": "muse-ember-1.1",
        # Removed from Model API 2026-12-16; Meta's docs say to
        # change the ID to the Standard variant.
        "muse-spark-1.3-contributor": "muse-spark-1.3",
        "muse-spark-1.2-contributor": "muse-spark-1.2",
    }
