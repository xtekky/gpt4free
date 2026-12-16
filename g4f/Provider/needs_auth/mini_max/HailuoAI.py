from __future__ import annotations

import os
import asyncio
import json
import time
import uuid
from typing import Any, Optional, AsyncIterator, Union
from urllib.parse import urlencode
from aiohttp import ClientSession, FormData

from ....errors import MissingAuthError
from ....typing import AsyncResult, Messages
from ...base_provider import AsyncAuthedProvider, ProviderModelMixin, format_prompt
from ..mini_max.crypt import (
    API_PATH,
    CallbackResults,
    get_browser_callback,
    generate_yy_header,
    get_body_to_yy,
)
from ....requests import DEFAULT_HEADERS, get_args_from_nodriver, raise_for_status
from ....providers.response import (
    AuthResult,
    JsonConversation,
    RequestLogin,
    TitleGeneration,
)
from ...helper import get_last_user_message
from .... import debug


class Conversation(JsonConversation):
    def __init__(self, token: str, chatID: str, characterID: Union[str, int] = 1) -> None:
        self.token = token
        self.chatID = chatID
        self.characterID = characterID


class HailuoAI(AsyncAuthedProvider, ProviderModelMixin):
    label = "Hailuo AI"
    url = "https://www.hailuo.ai"
    working = True
    use_nodriver = True
    needs_auth = True
    supports_stream = True
    default_model = "minimax"

    @classmethod
    def _explicit_auth(cls, kwargs: dict[str, Any]) -> Optional[AuthResult]:
        """Build an AuthResult from caller-supplied credentials, if any.

        Hailuo authenticates with a ``token`` header (the browser's
        localStorage ``_token``) plus a signed ``yy`` header computed over
        ``path_and_query`` and ``timestamp``. An explicit ``token`` (or
        ``api_key``, with or without a ``Bearer`` prefix) therefore goes
        straight through: ``path_and_query``/``timestamp`` are taken from
        the caller when both are supplied (e.g. captured from a browser
        session), otherwise the query is synthesized the same way the
        browser callback builds it, with fresh device ids. Returns None
        without a token -- cookies alone cannot authenticate, since the
        token is not a cookie, so the browser login stays in charge.
        """
        token = kwargs.get("token") or kwargs.get("api_key")
        if not isinstance(token, str) or not token.strip():
            return None
        token = token.strip()
        if token.lower().startswith("bearer "):
            token = token[len("bearer "):].strip()
        if not token:
            return None
        path_and_query = kwargs.get("path_and_query")
        timestamp = kwargs.get("timestamp")
        if not (
            isinstance(path_and_query, str)
            and path_and_query
            and isinstance(timestamp, (int, float))
            and not isinstance(timestamp, bool)
        ):
            timestamp = int(time.time() * 1000)
            params = {
                "device_platform": "web",
                "biz_id": 2,
                "app_id": 3001,
                "version_code": 22201,
                "lang": "en",
                "uuid": kwargs.get("uuid") or str(uuid.uuid4()),
                "device_id": kwargs.get("device_id") or str(uuid.uuid4()),
                "os_name": "Windows",
                "browser_name": "chrome",
                "cpu_core_num": 8,
                "browser_language": "en",
                "browser_platform": "Win32",
                "screen_width": 1920,
                "screen_height": 1080,
                "unix": timestamp,
            }
            path_and_query = f"{API_PATH}?{urlencode(params)}"
        headers = dict(DEFAULT_HEADERS)
        headers.update(
            {
                str(key).lower(): value
                for key, value in (kwargs.get("headers") or {}).items()
            }
        )
        auth_result = AuthResult(
            impersonate="chrome",
            cookies=dict(kwargs.get("cookies") or {}),
            headers=headers,
            token=token,
            path_and_query=path_and_query,
            timestamp=int(timestamp),
        )
        if kwargs.get("proxy"):
            auth_result.proxy = kwargs["proxy"]
        return auth_result

    @classmethod
    async def create_async_generator(
        cls, model: str, messages: Messages, **kwargs: Any
    ) -> AsyncResult:
        auth_result = cls._explicit_auth(kwargs)
        if auth_result is None:
            async for chunk in super().create_async_generator(
                model, messages, **kwargs
            ):
                yield chunk
            return
        # Caller-supplied credentials are used only for this request: no
        # browser launch, and the persisted auth cache is neither read
        # (a stale cached login must not shadow them) nor written/reset
        # (they must not leak into later requests, and a rejection
        # propagates instead of silently falling back to the browser).
        # Mirrors the DeepSeek explicit-auth pattern.
        response = cls.create_authed(
            model, messages, auth_result=auth_result, **kwargs
        )
        timeout = (
            kwargs.get("stream_timeout")
            if cls.use_stream_timeout
            else kwargs.get("timeout")
        )
        try:
            while True:
                try:
                    yield await asyncio.wait_for(response.__anext__(), timeout=timeout)
                except TimeoutError as error:
                    raise TimeoutError(
                        "The operation timed out after {} seconds in {}".format(
                            timeout, cls.__name__
                        )
                    ) from error
                except StopAsyncIteration:
                    break
        finally:
            # create_authed is an async generator; AsyncIterator has no aclose().
            await getattr(response, "aclose")()

    @classmethod
    async def on_auth_async(cls, proxy: Optional[str] = None, **kwargs: Any) -> AsyncIterator[Any]:
        # Explicit credentials are yielded as-is; the browser is only
        # launched when the caller provided no token of their own.
        explicit_auth = cls._explicit_auth(kwargs)
        if explicit_auth is not None:
            yield explicit_auth
            return
        login_url = os.environ.get("G4F_LOGIN_URL")
        if login_url:
            yield RequestLogin(cls.label, login_url)
        callback_results = CallbackResults()
        yield AuthResult(
            **await get_args_from_nodriver(
                cls.url,
                proxy=proxy,
                callback=await get_browser_callback(callback_results),
            ),
            **callback_results.get_dict(),
        )

    @classmethod
    async def create_authed(
        cls,
        model: str,
        messages: Messages,
        auth_result: AuthResult,
        return_conversation: bool = True,
        conversation: Optional[Conversation] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        args = auth_result.get_dict().copy()
        args.pop("impersonate", None)
        token = args.pop("token", None)
        path_and_query = args.pop("path_and_query", None)
        timestamp = args.pop("timestamp", None)
        if not token or not path_and_query or not timestamp:
            # Incomplete cached auth: MissingAuthError lets the base class
            # re-run the browser login instead of dying on a KeyError. On
            # the explicit path it propagates to the caller as-is.
            raise MissingAuthError(
                "HailuoAI: auth result is missing token/path_and_query/timestamp"
            )
        # Explicit caller cookies override the captured ones instead of
        # being dropped (relevant when cached auth serves the request).
        args["cookies"] = {
            **(args.get("cookies") or {}),
            **(kwargs.get("cookies") or {}),
        }

        async with ClientSession(**args) as session:
            if conversation is not None and conversation.token != token:
                conversation = None
            form_data = {
                "characterID": 1
                if conversation is None
                else getattr(conversation, "characterID", 1),
                "msgContent": format_prompt(messages)
                if conversation is None
                else get_last_user_message(messages),
                "chatID": 0
                if conversation is None
                else getattr(conversation, "chatID", 0),
                "searchMode": 0,
            }
            data = FormData(default_to_multipart=True)
            for name, value in form_data.items():
                form_data[name] = str(value)
                data.add_field(name, str(value))
            headers = {
                "token": token,
                "yy": generate_yy_header(
                    getattr(auth_result, "path_and_query"), get_body_to_yy(form_data), timestamp
                ),
            }
            async with session.post(
                f"{cls.url}{path_and_query}", data=data, headers=headers
            ) as response:
                await raise_for_status(response)
                event = None
                yield_content_len = 0
                async for line in response.content:
                    if not line:
                        continue
                    if line.startswith(b"event:"):
                        event = line[6:].decode(errors="replace").strip()
                        if event == "close_chunk":
                            break
                    if line.startswith(b"data:"):
                        try:
                            data = json.loads(line[5:])
                        except json.JSONDecodeError as e:
                            debug.log(f"Failed to decode JSON: {line.decode(errors='replace')}, error: {e}")
                            continue
                        if event == "send_result":
                            send_result = data["data"]["sendResult"]
                            if "chatTitle" in send_result:
                                yield TitleGeneration(send_result["chatTitle"])
                            if "chatID" in send_result and return_conversation:
                                yield Conversation(token, send_result["chatID"])
                        elif event == "message_result":
                            message_result = data["data"]["messageResult"]
                            if "content" in message_result:
                                yield message_result["content"][yield_content_len:]
                                yield_content_len = len(message_result["content"])
