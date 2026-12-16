from __future__ import annotations

import asyncio
import json
import os
import requests
import base64
from typing import Any, Optional, AsyncIterator

try:
    from curl_cffi.requests import Response, Session
    from curl_cffi import CurlMime

    has_curl_cffi = True
except ImportError:
    has_curl_cffi = False

from ...base_provider import ProviderModelMixin, AsyncAuthedProvider
from ....providers.response import AuthResult
from ...helper import format_prompt, format_media_prompt, get_last_user_message
from ....typing import AsyncResult, Messages, Cookies, MediaListType
from ....errors import MissingRequirementsError, MissingAuthError, ResponseError
from ....image import to_bytes
from ....requests import get_args_from_nodriver, DEFAULT_HEADERS
from ....requests.raise_for_status import raise_for_status
from ....providers.response import (
    JsonConversation,
    ImageResponse,
    Sources,
    TitleGeneration,
    Reasoning,
    RequestLogin,
    FinishReason,
)
from ....cookies import get_cookies
from ....tools.media import merge_media
from .... import debug


class Conversation(JsonConversation):
    def __init__(self, models: dict[str, Any]) -> None:
        self.models: dict[str, Any] = models


class HuggingChat(AsyncAuthedProvider, ProviderModelMixin):
    domain = "huggingface.co"
    text_models: list[str] = []
    origin = f"https://{domain}"
    url = f"{origin}/chat"

    working = True
    active_by_default = True
    use_nodriver = True
    supports_stream = True
    needs_auth = True

    @classmethod
    def get_models(cls, **kwargs: Any) -> list[str]:
        if not cls.models:
            try:
                models = (
                    requests.get(
                        f"{cls.url}/api/v2/models", timeout=kwargs.get("timeout", 15)
                    )
                    .json()
                    .get("json")
                )
                cls.text_models = [model["id"] for model in models]
                cls.models = cls.text_models + cls.image_models
                cls.vision_models = [
                    model["id"] for model in models if model["multimodal"]
                ]
            except Exception as e:
                debug.error(
                    f"{cls.__name__}: Error reading models: {type(e).__name__}: {e}"
                )
        return cls.models

    @classmethod
    def _explicit_auth(
        cls, kwargs: dict[str, Any], cookies: Optional[Cookies] = None
    ) -> Optional[AuthResult]:
        """Build an AuthResult from caller-supplied credentials, if any.

        HuggingChat is cookie-session auth, so explicit ``cookies`` alone
        are the credential and go straight through (unlike DeepSeek,
        whose web API additionally requires a bearer <redacted>). An
        ``api_key``/``token`` (with or without the ``Bearer`` prefix) or
        an ``authorization`` header (any casing) is carried as a bearer
        header alongside the cookies. Returns None when neither cookies
        nor an authorization source is present, so the browser login
        (with its local-profile cookie fallback) stays in charge.
        """
        cookies = dict(cookies or kwargs.get("cookies") or {})
        token = kwargs.get("token") or kwargs.get("api_key")
        authorization = None
        if isinstance(token, str) and token.strip():
            token = token.strip()
            authorization = (
                token if token.lower().startswith("bearer ") else f"Bearer {token}"
            )
        caller_headers = {
            str(key).lower(): value
            for key, value in (kwargs.get("headers") or {}).items()
        }
        if not authorization:
            header_auth = caller_headers.get("authorization")
            if isinstance(header_auth, str) and header_auth.strip():
                authorization = header_auth.strip()
        if not cookies and not authorization:
            return None
        headers = dict(DEFAULT_HEADERS)
        headers["referer"] = f"{cls.url}/"
        headers.update(caller_headers)
        if authorization:
            headers["authorization"] = authorization
        auth_result = AuthResult(
            cookies=cookies, headers=headers, impersonate="chrome"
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
    async def on_auth_async(
        cls, cookies: Optional[Cookies] = None, proxy: Optional[str] = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        # Explicit credentials are yielded as-is; the browser (and the
        # local-profile cookie read) only happens when the caller
        # provided no cookies/authorization of their own.
        explicit_auth = cls._explicit_auth({**kwargs, "proxy": proxy}, cookies)
        if explicit_auth is not None:
            yield explicit_auth
            return
        if cookies is None:
            cookies = get_cookies(
                cls.domain, raise_requirements_error=False, single_browser=True
            )
        try:
            yield RequestLogin(cls.__name__, os.environ.get("G4F_LOGIN_URL") or "")
            yield AuthResult(
                **await get_args_from_nodriver(
                    cls.url, proxy=proxy, wait_for="div div nav div div img"
                )
            )
        except MissingRequirementsError:
            yield AuthResult(
                cookies=cookies, headers=DEFAULT_HEADERS, impersonate="chrome"
            )

    @classmethod
    async def create_authed(
        cls,
        model: str,
        messages: Messages,
        auth_result: AuthResult,
        prompt: Optional[str] = None,
        media: Optional[MediaListType] = None,
        return_conversation: bool = True,
        conversation: Optional[Conversation] = None,
        web_search: bool = False,
        **kwargs: Any,
    ) -> AsyncResult:
        if not has_curl_cffi:
            raise MissingRequirementsError(
                'Install "curl_cffi" package | pip install -U curl_cffi'
            )
        model = cls.get_model(model)

        # Explicit caller cookies override the captured ones instead of
        # being dropped (relevant when cached auth serves the request).
        auth_dict = auth_result.get_dict()
        auth_dict["cookies"] = {
            **(auth_dict.get("cookies") or {}),
            **(kwargs.get("cookies") or {}),
        }
        session = Session(**auth_dict)

        if conversation is None or not hasattr(conversation, "models"):
            conversation = Conversation({})

        if model not in conversation.models:
            conversationId = cls.create_conversation(session, model)
            if not conversationId:
                raise ResponseError(f"No conversation created for model {model}")
            debug.log(f"Conversation created: {json.dumps(conversationId[8:] + '...')}")
            messageId = cls.fetch_message_id(session, conversationId)
            conversation.models[model] = {
                "conversationId": conversationId,
                "messageId": messageId,
            }
            inputs = format_prompt(messages)
        else:
            conversationId = conversation.models[model]["conversationId"]
            conversation.models[model]["messageId"] = cls.fetch_message_id(
                session, conversationId
            )
            inputs = get_last_user_message(messages)
        if return_conversation:
            yield conversation
        settings = {
            "inputs": inputs,
            "id": conversation.models[model]["messageId"],
            "is_retry": False,
            "is_continue": False,
            "web_search": web_search,
            "tools": ["000000000000000000000001"] if model in cls.image_models else [],
        }

        headers = {
            "accept": "*/*",
            "origin": cls.origin,
            "referer": f"{cls.url}/conversation/{conversationId}",
        }
        data = CurlMime()
        data.addpart("data", data=json.dumps(settings, separators=(",", ":")).encode())
        for image, filename in merge_media(media or [], messages):
            data.addpart(
                "files",
                filename=f"base64;{filename}",
                data=base64.b64encode(to_bytes(image)),
            )

        response = session.post(
            f"{cls.url}/conversation/{conversationId}",
            headers=headers,
            multipart=data,
            stream=True,
        )
        raise_for_status(response)

        sources = None
        for line in response.iter_lines():
            if not line:
                continue
            try:
                line = json.loads(line)
            except json.JSONDecodeError as e:
                debug.error(f"Failed to decode JSON: {line}, error: {e}")
                continue
            if "type" not in line:
                raise RuntimeError(f"Response: {line}")
            elif line["type"] == "stream":
                yield line["token"].replace("\u0000", "")
            elif line["type"] == "finalAnswer":
                if sources is not None:
                    yield sources
                yield FinishReason("stop")
                break
            elif line["type"] == "file":
                url = f"{cls.url}/conversation/{conversationId}/output/{line['sha']}"
                yield ImageResponse(
                    url,
                    format_media_prompt(messages, prompt),
                    options={"cookies": getattr(auth_result, "cookies", None)},
                )
            elif line["type"] == "webSearch" and "sources" in line:
                sources = Sources(line["sources"])
            elif line["type"] == "title":
                yield TitleGeneration(line["title"])
            elif line["type"] == "reasoning":
                yield Reasoning(line.get("token"), status=line.get("status"))

    @classmethod
    def create_conversation(cls, session: Session[Response], model: str) -> Optional[str]:
        if model in cls.image_models:
            model = cls.default_model or model
        json_data = {
            "model": model,
        }
        response = session.post(f"{cls.url}/conversation", json=json_data)
        if response.status_code == 401:
            raise MissingAuthError(response.text)
        if response.status_code == 400:
            raise ResponseError(f"{response.text}: Model: {model}")
        raise_for_status(response)
        try:
            conversation_id: Optional[str] = response.json().get("conversationId")
            return conversation_id
        except json.JSONDecodeError as e:
            raise MissingAuthError(f"Failed to decode JSON: {e}") from e

    @classmethod
    def fetch_message_id(cls, session: Session[Response], conversation_id: str) -> Optional[str]:
        response = session.get(f"{cls.url}/api/v2/conversations/{conversation_id}")
        raise_for_status(response)

        try:
            data = response.json()["json"]
        except json.JSONDecodeError as e:
            debug.error(f"Failed to decode JSON: {e}")
            return None

        messages_data_list = data.get("messages", [])
        return str(messages_data_list[-1]["id"]) if messages_data_list else None
