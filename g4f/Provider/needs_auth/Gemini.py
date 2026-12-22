from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import time
import uuid

from pathlib import Path
from urllib.parse import quote, quote_plus, unquote_plus

from aiohttp import BaseConnector, ClientError, ClientResponse, ClientSession, StreamReader

from ...providers.retry_after import parse_retry_after
from ...requests.cdp_browser import cdp
from ... import debug
from ...typing import Messages, Cookies, MediaListType, AsyncResult, AsyncIterator
from ...providers.response import (
    AudioResponse,
    ImageResponse,
    JsonConversation,
    JsonResponse,
    Reasoning,
    RequestLogin,
    TitleGeneration,
    YouTubeResponse,
    ProviderInfo,
    VideoResponse,
)
from ...requests.raise_for_status import raise_for_status
from ...requests.aiohttp import get_connector
from ...requests import get_nodriver
from ...image.copy_images import get_filename, get_media_dir, ensure_media_dir
from ...errors import (
    MissingAuthError,
    RateLimitError,
    ResponseError,
    ResponseStatusError,
)
from ...image import to_bytes
from ...cookies import get_cookies_dir
from ...tools.media import merge_media
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import (
    format_media_prompt,
    format_prompt,
    get_cookies,
    get_cookies_async,
    get_last_user_message,
)
from .gemini_utils import (
    ACCOUNT_STATUS_AVAILABLE,
    ACCOUNT_STATUS_UNAUTHENTICATED,
    ANONYMOUS_MODELS,
    BARD_ERROR_PATTERN,
    MODEL_FAMILIES,
    MODEL_HEADER_KEY,
    build_model_headers as _build_model_headers,
    extract_candidate_content as _extract_candidate_content,
    extract_candidate_state as _extract_candidate_state,
    extract_gemini_error_code as _extract_gemini_error_code,
    extract_reasoning as _extract_reasoning,
    extract_rich_media as _extract_rich_media,
    get_nested_value as _get_nested_value,
    iter_wrb_payloads as _iter_wrb_payloads,
    parse_account_models as _parse_account_models,
    parse_google_frames as _parse_google_frames,
    raise_gemini_error as _raise_gemini_error,
)
from typing import Any, Iterable, Iterator, Optional, TypedDict, Union

REQUEST_HEADERS = {
    "accept": "*/*",
    "authority": "gemini.google.com",
    "origin": "https://gemini.google.com",
    "referer": "https://gemini.google.com/",
    "user-agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36"
    ),
    "x-same-domain": "1",
}
# Gemini responses occasionally include very large header values (e.g. Set-Cookie
# chains or x-goog-* metadata) that exceed aiohttp's default 8190-byte limit.
# Raise both the per-line and per-field limits so these responses parse cleanly.
class _ResponseHeaderLimits(TypedDict):
    max_line_size: int
    max_field_size: int


RESPONSE_HEADER_LIMITS: _ResponseHeaderLimits = {
    "max_line_size": 64 * 1024,
    "max_field_size": 64 * 1024,
}
REQUEST_BL_PARAM = "boq_assistant-bard-web-server_20260525.09_p0"
REQUEST_PATH = "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate"
UPLOAD_IMAGE_URL = "https://content-push.googleapis.com/upload/"
UPLOAD_IMAGE_HEADERS = {
    "authority": "content-push.googleapis.com",
    "accept": "*/*",
    "accept-language": "en-US,en;q=0.7",
    "authorization": "Basic c2F2ZXM6cyNMdGhlNmxzd2F2b0RsN3J1d1U=",
    "content-type": "application/x-www-form-urlencoded;charset=UTF-8",
    "origin": "https://gemini.google.com",
    "push-id": "feeds/mcudyrk2a4khkz",
    "referer": "https://gemini.google.com/",
    "x-goog-upload-command": "start",
    "x-goog-upload-header-content-length": "",
    "x-goog-upload-protocol": "resumable",
    "x-tenant-id": "bard-storage",
}
GOOGLE_COOKIE_DOMAIN = ".google.com"
ROTATE_COOKIES_URL = "https://accounts.google.com/RotateCookies"
GOOGLE_SID_COOKIE = "__Secure-1PSID"
GOOGLE_SIDTS_COOKIE = "__Secure-1PSIDTS"
BUILD_LABEL_PATTERN = re.compile(r"boq_assistant-bard-web-server_[A-Za-z0-9_.-]+")
XSRF_PATTERN = re.compile(r'SNlM0e(?:\\?"|"):\\?"(.*?)(?:\\?"|")')
SID_PATTERN = re.compile(r'FdrFJe(?:\\?"|"):\\?"([\d-]+)(?:\\?"|")')
PUSH_ID_PATTERN = re.compile(r'qKIAYe(?:\\?"|"):\\?"(.*?)(?:\\?"|")')
PCTX_PATTERN = re.compile(r'Ylro7b(?:\\?"|"):\\?"(.*?)(?:\\?"|")')
INTERNAL_CODE_PATTERN = re.compile(
    r"```(?:python|javascript|text)\?"
    r"code_(?:reference|stdout)&code_event_index=\d+\n"
    r".*?```\n?",
    flags=re.DOTALL,
)
METADATA_CACHE_SECONDS = 60 * 60
MODEL_CACHE_SECONDS = 15 * 60
MAX_PROMPT_CHARACTERS = 1_000_000
MAX_CONCURRENT_UPLOADS = 4
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
# Longest Retry-After waited out in place; longer ones are raised.
MAX_INLINE_RETRY_WAIT = 30.0

models = {
    # Values captured from authenticated Gemini Web requests. The model is
    # selected by field 79; expanded thinking is an independent field 80.
    "gemini-3.6-flash": {"mode": 1},
    "gemini-3.5-flash-lite": {"mode": 6},
    "gemini-3.1-pro": {"mode": 3},
    "gemini-3.7-flash": {"mode": 1},
    "gemini-3.8-flash": {"mode": 1},
    "gemini-3.8-pro": {"mode": 3},
}
MODEL_ALIASES = {
    "gemini-2.0": "gemini-3.6-flash",
    "gemini-2.0-flash": "gemini-3.6-flash",
    "gemini-2.0-flash-thinking": "gemini-3.6-flash",
    "gemini-2.0-flash-thinking-with-apps": "gemini-3.6-flash",
    "gemini-2.5-flash": "gemini-3.6-flash",
    "gemini-2.5-pro": "gemini-3.1-pro",
    "gemini-3.1-flash-lite": "gemini-3.5-flash-lite",
    "gemini-3.5-flash": "gemini-3.6-flash",
    "gemini-3.5-flash-thinking": "gemini-3.6-flash",
    "gemini-3.6-flash-thinking": "gemini-3.6-flash",
    "gemini-auto": "gemini-3.6-flash",
    "gemini-3.5-flash-thinking-lite": "gemini-3.5-flash-lite",
    "gemini-3.5-flash-lite-thinking": "gemini-3.5-flash-lite",
    "gemini-flash-lite": "gemini-3.5-flash-lite",
    **{key: key for key in models.keys()},
}
EXPANDED_MODEL_ALIASES = {
    "gemini-2.0-flash-thinking",
    "gemini-2.0-flash-thinking-with-apps",
    "gemini-3.5-flash-thinking",
    "gemini-3.6-flash-thinking",
    "gemini-3.5-flash-thinking-lite",
    "gemini-3.5-flash-lite-thinking",
}


def _account_prefix(auth_user: int | str | None) -> str:
    if auth_user is None or auth_user == "":
        return ""
    return f"/u/{quote(str(auth_user), safe='')}"


def _merge_response_cookies(
    cookies: Cookies, response: ClientResponse
) -> dict[str, str]:
    """Copy Set-Cookie values of *response* into *cookies*.

    Returns the cookies that changed.
    """
    updated: dict[str, str] = {}
    for name, morsel in getattr(response, "cookies", {}).items():
        if morsel.value and cookies.get(name) != morsel.value:
            updated[name] = morsel.value
    cookies.update(updated)
    return updated


def _make_sapisid_hash(cookies: Cookies) -> str | None:
    sapisid = cookies.get("SAPISID") or cookies.get("__Secure-1PAPISID")
    if not sapisid:
        return None
    timestamp = int(time.time())
    digest = hashlib.sha1(
        f"{timestamp} {sapisid} https://gemini.google.com".encode()
    ).hexdigest()
    return f"SAPISIDHASH {timestamp}_{digest}"


def _extract_response_content(response_part: list[Any]) -> str | None:
    try:
        parts = response_part[4]
    except (IndexError, TypeError):
        return None
    if not isinstance(parts, list):
        return None
    snapshots = []
    for part in parts:
        if not isinstance(part, list) or len(part) <= 1:
            continue
        values = part[1]
        if isinstance(values, str):
            snapshots.append(values)
        elif isinstance(values, list):
            snapshots.extend(value for value in values if isinstance(value, str))
    return snapshots[-1] if snapshots else None


def _extract_response_part(value: Any) -> list[Any] | None:
    response_parts: list[list[Any]] = []
    for payload in _iter_wrb_payloads(value):
        try:
            response_part = json.loads(payload)
        except (TypeError, ValueError):
            continue
        if isinstance(response_part, list):
            response_parts.append(response_part)
    for candidate_part in response_parts[::-1]:
        if _extract_response_content(candidate_part) is not None:
            return candidate_part
    return response_parts[-1] if response_parts else None


async def _iter_response_lines(
    content: StreamReader,
    idle_timeout: float | None = None,
) -> AsyncIterator[str]:
    buffer = b""
    iterator = content.iter_any().__aiter__()
    while True:
        try:
            next_chunk = iterator.__anext__()
            chunk = (
                await asyncio.wait_for(next_chunk, timeout=idle_timeout)
                if idle_timeout is not None
                else await next_chunk
            )
        except StopAsyncIteration:
            break
        except asyncio.TimeoutError as exc:
            raise ResponseError(
                f"Gemini stream was idle for {idle_timeout:g} seconds"
            ) from exc
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            yield line.decode("utf-8", errors="replace")
    if buffer:
        yield buffer.decode("utf-8", errors="replace")


def _resolve_model(model: str, think_override: Optional[int] = None) -> tuple[str, bool]:
    requested_model = model
    think_mode = think_override
    if "@think=" in model:
        model, think_value = model.rsplit("@think=", 1)
        requested_model = model
        try:
            think_mode = int(think_value)
        except ValueError as exc:
            raise ValueError(f"Invalid thinking mode: {think_value!r}") from exc
    if think_mode is not None:
        if not isinstance(think_mode, int) or not 0 <= think_mode <= 4:
            raise ValueError("Thinking mode must be an integer between 0 and 4")

    if think_mode is None:
        expanded_thinking = (
            requested_model in EXPANDED_MODEL_ALIASES
            or "thinking" in requested_model.lower()
        )
    else:
        expanded_thinking = think_mode <= 2

    # Check explicit model aliases (e.g. gemini-auto -> gemini-3.6-flash)
    if model in MODEL_ALIASES:
        model = MODEL_ALIASES[model]
    elif expanded_thinking and "thinking" in model.lower():
        cleaned = re.sub(r"-thinking(-with-apps)?", "", model, flags=re.IGNORECASE)
        cleaned = re.sub(r"-lite-thinking", "-lite", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"-thinking-lite", "-lite", cleaned, flags=re.IGNORECASE)
        model = MODEL_ALIASES.get(cleaned, cleaned)

    return model, expanded_thinking


def _normalize_messages(messages: Messages | None) -> Messages:
    if messages is None:
        return []
    if not isinstance(messages, list):
        raise TypeError("messages must be a list")
    return messages


def _resolve_gemini_prompt(
    messages: Messages,
    prompt: str | None,
    conversation: Any,
) -> str:
    if prompt is not None:
        return prompt
    if not messages:
        return ""
    if conversation is None:
        return format_prompt(messages)
    return get_last_user_message(messages)


def _has_authenticated_session(cookies: Cookies) -> bool:
    return bool(cookies.get(GOOGLE_SID_COOKIE))


def _resolve_gemini_conversation(
    conversation: Any,
    model: str,
    cookies: Cookies,
) -> Any:
    if conversation is None:
        return None
    model = MODEL_ALIASES.get(model, model)
    conversation_model = getattr(conversation, "model", None)
    if MODEL_ALIASES.get(str(conversation_model), conversation_model) != model:
        return None
    # Gemini currently returns conversation identifiers to anonymous sessions,
    # but rejects those identifiers with BardErrorInfo 1096 when they are used
    # on the next turn. Keep the full message history for anonymous requests.
    if not _has_authenticated_session(cookies):
        return None
    return conversation


def _is_xsrf_error(error: Exception, status: int | None) -> bool:
    return status == 400 and "xsrf" in str(error).lower()


class Gemini(AsyncGeneratorProvider, ProviderModelMixin):
    label = "Google Gemini"
    url = "https://gemini.google.com"
    screenshot_url = f"{url}/app?q=Hello"

    needs_auth = False
    working = True
    active_by_default = True
    use_nodriver = True

    default_model = "gemini-3.6-flash"
    default_image_model = default_model
    default_vision_model = default_model
    image_models = [default_image_model]
    models = [*models, *MODEL_ALIASES]
    model_aliases: Optional[dict[str, Union[str, list[str]]]] = {**MODEL_ALIASES}

    synthesize_content_type = "audio/vnd.wav"

    _cookies: Optional[Cookies] = None
    _snlm0e: Optional[str] = None
    _sid: Optional[str] = None
    _bl: str = REQUEST_BL_PARAM
    _upload_push_id: str = UPLOAD_IMAGE_HEADERS["push-id"]
    _pctx: str = ""
    _metadata_fetched_at: float = 0
    _metadata_cookie_key: tuple[str | None, str | None] | None = None
    _metadata_auth_user: int | str | None = None
    _account_status: int | None = None
    _account_models: dict[str, dict[str, Any]] = {}
    _account_models_fetched_at: float = 0

    auto_refresh = True
    refresh_interval = 60 * 15  # 15 minutes
    rotate_tasks: dict[str, asyncio.Task[None]] = {}

    @classmethod
    def _remember_response_cookies(
        cls, cookies: Cookies, response: ClientResponse
    ) -> dict[str, str]:
        """Keep Set-Cookie rotations from a Gemini response (#3623).

        Google rotates session cookies (notably ``__Secure-1PSIDTS``) on
        ordinary 200 responses, not only on redirects. Requests pass
        explicit per-request cookies and use a fresh session each time, so
        a rotation that is not merged here is lost: the next request
        replays the superseded cookies and Gemini rejects it with
        BardErrorInfo 1097, while the first request still succeeded.
        Merge into the in-flight request cookies and, for the same
        account, into the cached class cookies the next request reuses.
        A rotated session cookie also expires the cached page metadata
        and account models, which were fetched for the old session.
        """
        account = cookies.get(GOOGLE_SID_COOKIE)
        updated = _merge_response_cookies(cookies, response)
        if not updated:
            return updated
        current = cls._cookies
        if current is not None and current is not cookies:
            if current.get(GOOGLE_SID_COOKIE) in (None, account):
                current.update(updated)
        if GOOGLE_SID_COOKIE in updated or GOOGLE_SIDTS_COOKIE in updated:
            cls._metadata_fetched_at = 0
            cls._account_models_fetched_at = 0
        return updated

    @classmethod
    def _auth_redirect_error(
        cls, response: ClientResponse
    ) -> MissingAuthError | None:
        """MissingAuthError if *response* is a redirect, else None.

        Every Gemini request passes explicit per-request cookies, which
        win over Set-Cookie updates on each hop, so following Google's
        login redirect for stale or rotated cookies loops until aiohttp
        raises TooManyRedirects (#3607). Callers therefore request with
        ``allow_redirects=False``, remember any cookie rotation from the
        response first (see _remember_response_cookies, #3623), and turn
        a redirect into this clear auth error instead. The Location
        query string is dropped: it carries continue/state parameters
        that do not belong in logs or API error responses.
        """
        if not 300 <= response.status < 400:
            return None
        location = response.headers.get("Location", "")
        return MissingAuthError(
            "Gemini redirected the request"
            + (f" to {location.split('?', 1)[0]}" if location else "")
            + ": the Google cookies are expired or invalid."
            " Log in to gemini.google.com again and export"
            " fresh cookies or a new .har file."
        )

    @classmethod
    def _raise_stream_error(cls, code: int, model: str) -> None:
        # 1096/1097 mean the session state behind the cached page
        # metadata (SNlM0e/f.sid) and account models no longer matches
        # Google's side (#3623). Expire both caches so the next request
        # refetches them instead of replaying the desynchronized state
        # for up to METADATA_CACHE_SECONDS. The old values stay as a
        # fallback if that refetch fails.
        if code in (1096, 1097):
            cls._metadata_fetched_at = 0
            cls._account_models_fetched_at = 0
        _raise_gemini_error(code, model)

    @classmethod
    def _cdp_login_available(cls) -> bool:
        """Whether a user-visible CDP browser can be opened for login.

        True in the Android app (WebView automation, auto-detected) and
        with the browser-extension relay. On a plain desktop/server there
        is no window to ask the user to log in with, so the anonymous
        flow must not block waiting for one. ``G4F_GEMINI_CDP_LOGIN=1``
        forces it (e.g. a visible local Chrome via CDP).
        """
        if os.environ.get("G4F_GEMINI_CDP_LOGIN", "").lower() in ("1", "true", "yes"):
            return True
        if os.environ.get("G4F_BROWSER_MODE", "").lower() in ("webview", "extension"):
            return True
        try:
            from ...requests.cdp import _webview_auto_detect

            return bool(_webview_auto_detect())
        except Exception:
            return False

    @classmethod
    def _persist_cookies(cls, cookie_list: list[Any]) -> None:
        """Save captured Google cookies as a JSON cookie file.

        ``read_cookie_files`` picks ``*.json`` exports up on the next
        start, so the login survives restarts (in the Android app the
        WebView cookie store persists as well).
        """
        try:
            entries = [
                {
                    "domain": c.get("domain") or GOOGLE_COOKIE_DOMAIN,
                    "name": c["name"],
                    "value": c["value"],
                    "path": c.get("path") or "/",
                    "secure": bool(c.get("secure")),
                    "httpOnly": bool(c.get("httpOnly")),
                }
                for c in cookie_list
                if c.get("name") and c.get("value")
                and "google.com" in (c.get("domain") or "")
            ]
            if not entries:
                return
            cookies_dir = Path(get_cookies_dir())
            cookies_dir.mkdir(parents=True, exist_ok=True)
            path = cookies_dir / "gemini.google.com.json"
            path.write_text(json.dumps(entries), encoding="utf-8")
            try:
                path.chmod(0o600)
            except OSError:
                pass
        except Exception as e:
            debug.error(f"Gemini: failed to persist cookies: {e}")

    @classmethod
    async def _login_via_cdp(cls, proxy: Optional[str] = None, timeout: int = 300) -> Cookies:
        """Ask the user to log in with Google in the CDP browser.

        ``get_nodriver`` is the CDP browser (it emulates the nodriver API
        on top of CDP, including the Android app's WebView automation
        target), so this is the same browser the login always used —
        opened visible, with the address bar showing which Google page
        is asking for credentials. Waits until the session is actually
        authenticated (the composer alone also exists anonymously),
        then captures and persists the Google cookies.
        """
        browser, stop_browser = await get_nodriver(
            proxy=proxy, user_data_dir="gemini", headless=False
        )
        try:
            page = await browser.get(f"{cls.url}/app")
            deadline = time.time() + timeout
            while True:
                result = await page.send(
                    cdp.network.get_cookies([cls.url, "https://accounts.google.com"])
                )
                cookie_list = result.get("cookies", [])
                cookies = {c["name"]: c["value"] for c in cookie_list}
                if _has_authenticated_session(cookies):
                    cls._cookies = cookies
                    cls._persist_cookies(cookie_list)
                    cls._metadata_fetched_at = 0
                    cls._account_models_fetched_at = 0
                    debug.log("Gemini: Google login captured via CDP")
                    return cookies
                if time.time() > deadline:
                    raise MissingAuthError(
                        "Gemini: Google login was not completed in the "
                        "browser window in time"
                    )
                debug.log("Gemini: Waiting for Google login in the browser...")
                await asyncio.sleep(2)
        finally:
            await stop_browser()

    @classmethod
    async def login_generator(cls, proxy: Optional[str] = None) -> AsyncIterator[RequestLogin]:
        yield RequestLogin(cls.label, os.environ.get("G4F_LOGIN_URL", ""))
        await cls._login_via_cdp(proxy)

    @classmethod
    async def login(cls, proxy: Optional[str] = None) -> dict[str, Any]:
        async for _ in cls.login_generator(proxy):
            pass
        return {"success": True, "message": "Login successful"}

    @classmethod
    async def start_auto_refresh(
        cls,
        proxy: Optional[str] = None,
        cookies: Optional[Cookies] = None,
    ) -> None:
        """
        Start the background task to automatically refresh cookies.
        """
        refresh_cookies = dict(cookies or {})
        secure_1psid = refresh_cookies.get(GOOGLE_SID_COOKIE)
        if not secure_1psid:
            return

        while True:
            # Rotating immediately invalidates the XSRF token fetched for the
            # request that started this task. Refresh only between intervals.
            await asyncio.sleep(cls.refresh_interval)
            new_1psidts = None
            try:
                new_1psidts = await rotate_1psidts(
                    cls.url,
                    refresh_cookies,
                    proxy,
                )
            except Exception as e:
                debug.error(f"Failed to refresh cookies: {e}")
                debug.error(
                    "Failed to refresh cookies. Background auto refresh task stopped."
                )
                return

            debug.log("Gemini: Cookies refreshed successfully")
            if new_1psidts:
                refresh_cookies[GOOGLE_SIDTS_COOKIE] = new_1psidts
                current_cookies = cls._cookies
                if (
                    current_cookies
                    and current_cookies.get(GOOGLE_SID_COOKIE) == secure_1psid
                ):
                    current_cookies.update(refresh_cookies)
                    cls._metadata_fetched_at = 0
                    cls._account_models_fetched_at = 0

    @classmethod
    async def fetch_account_models(
        cls,
        session: ClientSession,
        cookies: Cookies,
        auth_user: int | str | None = None,
    ) -> None:
        prefix = _account_prefix(auth_user)
        params = {
            "rpcids": "otAQ7b",
            "hl": "en",
            "_reqid": random.randint(100_000, 999_999),
            "rt": "c",
            "source-path": f"{prefix}/app" if prefix else "/app",
            "bl": cls._bl,
        }
        if cls._sid:
            params["f.sid"] = cls._sid
        headers = {
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
            "Referer": f"{cls.url}{prefix}/app",
            MODEL_HEADER_KEY: "[1,null,null,null,null,null,null,null,[4]]",
            "x-goog-ext-73010989-jspb": "[0]",
        }
        if prefix:
            headers["X-Goog-AuthUser"] = str(auth_user)
        authorization = _make_sapisid_hash(cookies)
        if authorization:
            headers["Authorization"] = authorization
        data = {"f.req": json.dumps([[["otAQ7b", "[]", None, "generic"]]])}
        if cls._snlm0e:
            data["at"] = cls._snlm0e
        # Stop at redirects (#3607): retry once if the redirect rotated
        # the cookies, else surface a clear auth error. Callers log it
        # and let StreamGenerate produce the final error.
        for attempt in range(2):
            async with session.post(
                f"{cls.url}{prefix}/_/BardChatUi/data/batchexecute",
                params=params,
                headers=headers,
                data=data,
                cookies=cookies,
                # Anonymous requests carry no stale session cookie that
                # could loop, and may legitimately redirect; only stop
                # at redirects for authenticated requests (#3607).
                allow_redirects=GOOGLE_SID_COOKIE not in cookies,
            ) as response:
                updated = cls._remember_response_cookies(cookies, response)
                redirect_error = cls._auth_redirect_error(response)
                if redirect_error is not None:
                    if updated and attempt == 0:
                        continue
                    raise redirect_error
                await raise_for_status(response)
                status, registry = _parse_account_models(await response.text())
            break
        cls._account_status = status
        cls._account_models = registry
        cls._account_models_fetched_at = time.time()

    @classmethod
    def get_model_mode(cls, model: str) -> int:
        if model in cls._account_models:
            return int(cls._account_models[model]["mode"])
        if model in models:
            return models[model]["mode"]
        name = model.lower()
        if "pro" in name:
            return 3
        if "lite" in name:
            return 6
        return 1

    @classmethod
    def get_model_family(cls, model: str) -> str:
        if model in cls._account_models:
            return str(cls._account_models[model].get("family", "flash"))
        if model in MODEL_FAMILIES:
            return MODEL_FAMILIES[model]
        name = model.lower()
        if "pro" in name:
            return "pro"
        return "flash"

    @classmethod
    def get_model_headers(cls, model: str) -> dict[str, str]:
        if model in cls._account_models:
            headers: dict[str, str] = cls._account_models[model].get("headers", {})
            return headers
        family = cls.get_model_family(model)
        # Request field 79 selects the model. Pro additionally needs the
        # account-specific model header or Google silently routes it to Flash.
        if family != "pro":
            return {}
        for model_data in cls._account_models.values():
            if model_data.get("family") == family and model_data.get("available"):
                family_headers: dict[str, str] = model_data.get("headers", {})
                return family_headers
        return {}

    @classmethod
    def validate_model_access(
        cls,
        model: str,
        allow_model_fallback: bool = False,
    ) -> None:
        if model in cls._account_models:
            return
        model = MODEL_ALIASES.get(model, model)
        if allow_model_fallback or cls._account_status is None:
            return
        family = cls.get_model_family(model)
        if cls._account_status == ACCOUNT_STATUS_UNAUTHENTICATED:
            if model not in ANONYMOUS_MODELS and family == "pro":
                raise MissingAuthError(
                    f"Gemini session is unauthenticated; model {model!r} would fall back to Flash"
                )
            return
        if cls._account_status != ACCOUNT_STATUS_AVAILABLE:
            raise ResponseError(
                f"Gemini account is unavailable (status {cls._account_status})"
            )
        if family != "pro" or not cls._account_models:
            return
        if not any(
            item.get("family") == family and item.get("available")
            for item in cls._account_models.values()
        ):
            raise ResponseError(
                f"Gemini model {model!r} is unavailable for this account"
            )

    @classmethod
    async def get_quota(cls, **kwargs: Any) -> dict[str, Any]:
        if not cls._cookies:
            cls._cookies = await get_cookies_async(GOOGLE_COOKIE_DOMAIN, False, True)
        if not cls._cookies:
            raise MissingAuthError('Missing or invalid "__Secure-1PSID" cookie')
        async with ClientSession(
            headers=REQUEST_HEADERS,
            **RESPONSE_HEADER_LIMITS,
        ) as session:
            await cls.fetch_snlm0e(session, cls._cookies)
        return {"sid": cls._sid, "bl": cls._bl, "push_id": cls._upload_push_id, "pctx": cls._pctx}

    @classmethod
    async def get_models(  # type: ignore[override]  # async: callers await it
        cls,
        proxy: str | None = None,
        cookies: Cookies | None = None,
        connector: BaseConnector | None = None,
        auth_user: int | str | None = None,
        **kwargs: Any,
    ) -> dict[str, dict[str, Any]]:
        if cookies is not None:
            cls._cookies = cookies
        elif cls._cookies is None:
            cls._cookies = await get_cookies_async(GOOGLE_COOKIE_DOMAIN, False, True)
        request_cookies = dict(cls._cookies or {})
        base_connector = get_connector(connector, proxy)

        async with ClientSession(
            headers=REQUEST_HEADERS,
            connector=base_connector,
            **RESPONSE_HEADER_LIMITS,
        ) as session:
            metadata_expired = (
                time.time() - cls._metadata_fetched_at >= METADATA_CACHE_SECONDS
            )
            if not cls._metadata_fetched_at or metadata_expired:
                try:
                    await cls.fetch_snlm0e(session, request_cookies, auth_user)
                except (ClientError, MissingAuthError, ResponseError) as error:
                    cls._metadata_fetched_at = time.time()
                    debug.log(f"Gemini metadata discovery failed: {error}")
            models_expired = (
                time.time() - cls._account_models_fetched_at >= MODEL_CACHE_SECONDS
            )
            if not cls._account_models_fetched_at or models_expired:
                try:
                    await cls.fetch_account_models(session, request_cookies, auth_user)
                except (ClientError, MissingAuthError, ResponseError, ValueError) as error:
                    cls._account_models_fetched_at = time.time()
                    debug.log(f"Gemini model discovery failed: {error}")
        return {key: value for key, value in cls._account_models.items()}

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        proxy: str | None = None,
        cookies: Cookies | None = None,
        connector: BaseConnector | None = None,
        media: Optional[MediaListType] = None,
        return_conversation: bool = True,
        conversation: Optional[Conversation] = None,
        language: str = "en",
        prompt: Optional[str] = None,
        audio: Optional[dict[str, Any]] = None,
        auth_user: Optional[int | str] = None,
        think_override: Optional[int] = None,
        expanded_thinking: Optional[bool] = None,
        temporary: Optional[bool] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        if temporary is None:
            temporary = kwargs.get("action") is not None and kwargs.get("conversation_id") is None
        messages = _normalize_messages(messages)
        model = model or cls.default_model
        if audio is not None or model == "gemini-audio":
            prompt = format_media_prompt(messages, prompt)
            filename = get_filename(["gemini"], prompt, ".ogx", prompt)
            ensure_media_dir()
            path = os.path.join(get_media_dir(), filename)
            with open(path, "wb") as f:
                async for chunk in cls.synthesize({"text": prompt}, proxy):
                    f.write(chunk)
            yield AudioResponse(f"/media/{filename}", text=prompt)
            return
        if expanded_thinking is not None:
            if not isinstance(expanded_thinking, bool):
                raise TypeError("expanded_thinking must be a boolean")
            think_override = 0 if expanded_thinking else 4
        elif think_override is None:
            think_override = {
                "none": 4,
                "minimal": 4,
                "low": 3,
                "medium": 2,
                "high": 1,
                "xhigh": 0,
            }.get(str(kwargs.get("reasoning_effort")))
        if cookies is not None:
            cls._cookies = cookies
        elif cls._cookies is None:
            cls._cookies = await get_cookies_async(GOOGLE_COOKIE_DOMAIN, False, True)
        request_cookies = dict(cls._cookies or {})
        authenticated_session = _has_authenticated_session(request_cookies)
        # Continuing a conversation needs the Google account session it
        # was created with: anonymous sessions cannot reuse conversation
        # ids (BardErrorInfo 1096). If the login was lost, ask the user
        # to log in with Google in the CDP browser (Android WebView)
        # instead of silently dropping the conversation. An explicit
        # login=True / G4F_GEMINI_LOGIN=1 asks even for a first turn.
        want_login = bool(kwargs.get("login")) or os.environ.get(
            "G4F_GEMINI_LOGIN", ""
        ).lower() in ("1", "true", "yes")
        if not authenticated_session and (
            want_login or (conversation is not None and cls._cdp_login_available())
        ):
            yield RequestLogin(cls.label, os.environ.get("G4F_LOGIN_URL", ""))
            try:
                request_cookies = await cls._login_via_cdp(proxy)
                authenticated_session = _has_authenticated_session(request_cookies)
            except Exception as e:
                # Keep the anonymous fallback: full history is resent
                # below instead of failing the request outright.
                debug.error(f"Gemini: CDP login failed, continuing anonymously: {e}")
        conversation = _resolve_gemini_conversation(
            conversation,
            model,
            request_cookies,
        )
        if conversation is not None and getattr(conversation, "temporary", False):
            temporary = True
        prompt = _resolve_gemini_prompt(messages, prompt, conversation)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        if len(prompt) > MAX_PROMPT_CHARACTERS:
            raise ValueError(
                f"Prompt exceeds the {MAX_PROMPT_CHARACTERS}-character limit"
            )
        base_connector = get_connector(connector, proxy)

        async with ClientSession(
            headers=REQUEST_HEADERS,
            connector=base_connector,
            **RESPONSE_HEADER_LIMITS,
        ) as session:
            cookie_key = (
                request_cookies.get(GOOGLE_SID_COOKIE),
                request_cookies.get(GOOGLE_SIDTS_COOKIE),
            )
            if (
                cookie_key != cls._metadata_cookie_key
                or auth_user != cls._metadata_auth_user
            ):
                cls._snlm0e = None
                cls._sid = None
                cls._metadata_fetched_at = 0
                cls._metadata_cookie_key = cookie_key
                cls._metadata_auth_user = auth_user
                cls._account_status = None
                cls._account_models = {}
                cls._account_models_fetched_at = 0
            metadata_expired = (
                time.time() - cls._metadata_fetched_at >= METADATA_CACHE_SECONDS
            )
            if not cls._metadata_fetched_at or metadata_expired:
                try:
                    await cls.fetch_snlm0e(session, request_cookies, auth_user)
                except (ClientError, MissingAuthError, ResponseError) as error:
                    cls._metadata_fetched_at = time.time()
                    debug.log(f"Gemini metadata discovery failed: {error}")
            models_expired = (
                time.time() - cls._account_models_fetched_at >= MODEL_CACHE_SECONDS
            )
            if not cls._account_models_fetched_at or models_expired:
                try:
                    await cls.fetch_account_models(session, request_cookies, auth_user)
                except (ClientError, MissingAuthError, ResponseError, ValueError) as error:
                    cls._account_models_fetched_at = time.time()
                    debug.log(f"Gemini model discovery failed: {error}")
            if model not in cls._account_models:
                model, expanded_thinking = _resolve_model(model, think_override)
            else:
                yield ProviderInfo(**cls.get_dict(), model=cls._account_models[model]["label"])
                expanded_thinking = (
                    model in EXPANDED_MODEL_ALIASES
                    if think_override is None
                    else think_override <= 2
                )
            cls.validate_model_access(
                model,
                allow_model_fallback=bool(kwargs.get("allow_model_fallback", False)),
            )
            if cls.auto_refresh and GOOGLE_SID_COOKIE in request_cookies:
                secure_1psid = request_cookies[GOOGLE_SID_COOKIE]
                task = cls.rotate_tasks.get(secure_1psid)
                if task is None or task.done():
                    cls.rotate_tasks[secure_1psid] = asyncio.create_task(
                        cls.start_auto_refresh(
                            proxy=proxy,
                            cookies=request_cookies,
                        )
                    )

            uploads = await cls.upload_images(
                session,
                merge_media(media or [], messages),
                request_cookies,
            )
            params = {
                "bl": cls._bl,
                "hl": language,
                "_reqid": random.randint(100_000, 999_999),
                "rt": "c",
            }
            if cls._sid:
                params["f.sid"] = cls._sid
            request_uuid = str(uuid.uuid4()).upper()
            data = {
                "f.req": json.dumps(
                    [
                        None,
                        json.dumps(
                            cls.build_request(
                                prompt,
                                model=model,
                                expanded_thinking=expanded_thinking,
                                language=language,
                                conversation=conversation,
                                uploads=uploads,
                                tools=kwargs.get("tools"),
                                request_uuid=request_uuid,
                                temporary=temporary,
                                gem_id=kwargs.get("gem_id"),
                            )
                        ),
                    ]
                )
            }
            if cls._snlm0e:
                data["at"] = cls._snlm0e
            request_headers = {}
            prefix = _account_prefix(auth_user)
            request_headers["Referer"] = f"{cls.url}{prefix}/app"
            if prefix:
                request_headers["X-Goog-AuthUser"] = str(auth_user)
            authorization = _make_sapisid_hash(request_cookies)
            if authorization:
                request_headers["Authorization"] = authorization
            model_headers = cls.get_model_headers(model)
            if model_headers:
                request_headers.update(model_headers)
                request_headers["x-goog-ext-525005358-jspb"] = f'["{request_uuid}",1]'
            max_retries = max(0, int(kwargs.get("max_retries", 2)))
            stream_timeout = kwargs.get("stream_timeout", 120)
            if stream_timeout is not None:
                try:
                    stream_timeout = float(stream_timeout)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "stream_timeout must be a positive number or None"
                    ) from exc
                if stream_timeout <= 0:
                    raise ValueError("stream_timeout must be a positive number or None")
            response = None
            redirected = False
            for attempt in range(max_retries + 1):
                try:
                    # Don't follow redirects: Google answers stale or rotated
                    # cookies with a redirect loop (TooManyRedirects, #3607),
                    # because the per-request cookies win over the Set-Cookie
                    # updates on every hop.
                    response = await session.post(
                        f"{cls.url}{prefix}{REQUEST_PATH}",
                        data=data,
                        params=params,
                        headers=request_headers or None,
                        cookies=request_cookies,
                        allow_redirects=False,
                    )
                    # Remember rotations from every response, not only
                    # redirects: a 200 that rotates __Secure-1PSIDTS would
                    # otherwise leave the next request with superseded
                    # cookies and BardErrorInfo 1097 (#3623).
                    updated = cls._remember_response_cookies(
                        request_cookies, response
                    )
                    redirect_error = cls._auth_redirect_error(response)
                    if redirect_error is not None:
                        response.release()
                        response = None
                        if redirected or not updated or attempt >= max_retries:
                            raise redirect_error
                        redirected = True
                        debug.log("Gemini: redirect with rotated cookies, retrying")
                        continue
                    await raise_for_status(response)
                    break
                except (ClientError, RateLimitError, ResponseStatusError) as error:
                    status = response.status if response is not None else None
                    xsrf_error = _is_xsrf_error(error, status)
                    retryable = (
                        isinstance(error, ClientError)
                        or status in RETRYABLE_STATUS_CODES
                        or xsrf_error
                    )
                    if response is not None:
                        response.release()
                    if not retryable or attempt >= max_retries:
                        raise
                    if xsrf_error:
                        cls._snlm0e = None
                        cls._sid = None
                        cls._metadata_fetched_at = 0
                        await cls.fetch_snlm0e(
                            session,
                            request_cookies,
                            auth_user,
                        )
                        params["bl"] = cls._bl
                        if cls._sid:
                            params["f.sid"] = cls._sid
                        else:
                            params.pop("f.sid", None)
                        if cls._snlm0e:
                            data["at"] = cls._snlm0e
                        else:
                            data.pop("at", None)
                        response = None
                        continue
                    retry_after = (
                        parse_retry_after(response.headers) if response is not None else None
                    )
                    if retry_after is not None and retry_after > MAX_INLINE_RETRY_WAIT:
                        # Don't hold the request for minutes: hand the wait to
                        # the caller (fallback providers, API Retry-After).
                        # ClientError has no retry_after attribute; callers
                        # read it via getattr (providers.retry_after).
                        setattr(error, "retry_after", retry_after)
                        raise
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(2**attempt, 30)
                    )
                    await asyncio.sleep(
                        delay + random.uniform(0, 0.25 * max(delay, 0.01))
                    )
            if response is None:
                raise ResponseError("Gemini request failed without a response")
            async with response:
                image_prompt = response_part = None
                last_content = ""
                last_reasoning = ""
                youtube_ids = []
                images_yielded = False
                web_images_yielded = False
                media_yielded = False
                error_buffer = ""
                routed_model = None
                last_state = 0
                conversation_meta = None
                async for line_text in _iter_response_lines(
                    response.content, stream_timeout
                ):
                    line_text = line_text.strip()
                    error_buffer = (error_buffer + line_text)[-4096:]
                    error_match = BARD_ERROR_PATTERN.search(error_buffer)
                    if error_match:
                        cls._raise_stream_error(
                            int(error_match.group(1)), model
                        )
                    try:
                        try:
                            line = json.loads(line_text)
                        except ValueError:
                            continue
                        if not isinstance(line, list):
                            continue
                        error_code = _extract_gemini_error_code(line)
                        if error_code is not None:
                            cls._raise_stream_error(error_code, model)
                        yield JsonResponse(data=line, model=model)
                        response_part = _extract_response_part(line)
                        if response_part is None:
                            continue
                        yield JsonResponse(data=response_part, model=model)
                        if (
                            len(response_part) > 2
                            and isinstance(response_part[2], dict)
                            and response_part[2].get("11")
                        ):
                            yield TitleGeneration(str(response_part[2].get("11")))
                        if len(response_part) < 5:
                            continue
                        if return_conversation and authenticated_session:
                            try:
                                conversation_meta = Conversation(
                                    response_part[1][0],
                                    response_part[1][1],
                                    response_part[4][0][0],
                                    model,
                                    turn_index=(
                                        getattr(conversation, "turn_index", 0) + 1
                                        if conversation is not None
                                        else 1
                                    ),
                                    temporary=bool(kwargs.get("temporary", False)),
                                )
                                yield conversation_meta
                            except (IndexError, TypeError):
                                pass

                        def find_youtube_ids(content: str) -> Iterator[str]:
                            pattern = re.compile(
                                r"https?://www.youtube.com/watch\?v=([\w-]+)"
                            )
                            for match in pattern.finditer(content):
                                if match.group(1) not in youtube_ids:
                                    yield match.group(1)

                        content = _extract_response_content(response_part)
                        candidate = _get_nested_value(response_part, [4, 0])
                        if isinstance(candidate, list):
                            last_candidate = candidate
                            last_state, last_busy = _extract_candidate_state(candidate)
                        if content is None:
                            continue
                        if routed_model is None:
                            current_routed_model = _get_nested_value(
                                response_part, [42]
                            )
                            if isinstance(current_routed_model, str):
                                routed_model = current_routed_model
                                if (
                                    model == "gemini-3.1-pro"
                                    and "flash" in routed_model.lower()
                                ):
                                    debug.log(
                                        f"Gemini routed {model!r} to {routed_model!r}"
                                    )
                        reasoning = _extract_reasoning(response_part)
                        if reasoning:
                            reasoning = re.sub(r"<b>|</b>", "**", reasoning)

                            def replace_image(match: re.Match[str]) -> str:
                                return f"![](https:{match.group(0)})"

                            reasoning = re.sub(
                                r"//yt3.(?:ggpht.com|googleusercontent.com/ytc)/[\w=-]+",
                                replace_image,
                                reasoning,
                            )
                            reasoning = re.sub(r"\nyoutube\n", "\n\n\n", reasoning)
                            reasoning = re.sub(r"\nyoutube_tool\n", "\n\n", reasoning)
                            reasoning = re.sub(r"\nYouTube\n", "\nYouTube ", reasoning)
                            reasoning = reasoning.replace(
                                "\nhttps://www.gstatic.com/images/branding/productlogos/youtube/v9/192px.svg",
                                '<i class="fa-brands fa-youtube"></i>',
                            )
                            reasoning_youtube_ids = list(find_youtube_ids(reasoning))
                            youtube_ids.extend(reasoning_youtube_ids)
                            if reasoning.startswith(last_reasoning):
                                reasoning_delta = reasoning[len(last_reasoning) :]
                            elif last_reasoning.startswith(reasoning):
                                reasoning_delta = ""
                            else:
                                reasoning_delta = reasoning
                            if reasoning_delta:
                                yield Reasoning(reasoning_delta, status="🤔")
                            last_reasoning = reasoning
                            if reasoning_youtube_ids:
                                yield YouTubeResponse(reasoning_youtube_ids)
                    except (ValueError, KeyError, TypeError, IndexError) as e:
                        if kwargs.get("debug_mode", False):
                            raise e
                        debug.error(f"{cls.__name__} {type(e).__name__}: {e}")
                        continue
                    match = re.search(r"\[Imagen of (.*?)\]", content)
                    if match:
                        image_prompt = match.group(1)
                        content = content.replace(match.group(0), "")
                    pattern = r"http://googleusercontent.com/(?:image_generation|youtube|map)_content/\d+"
                    content = re.sub(pattern, "", content)
                    content = content.replace("<!-- end list -->", "")
                    content = content.replace("<ctrl94>thought", "<think>").replace(
                        "<ctrl95>", "</think>"
                    )
                    content = INTERNAL_CODE_PATTERN.sub("", content)

                    def replace_link(match: re.Match[str]) -> str:
                        return f"(https://{quote_plus(unquote_plus(match.group(1)), '/?&=#')})"

                    content = re.sub(
                        r"\(https://www.google.com/(?:search\?q=|url\?sa=E&source=gmail&q=)https?://(.+?)\)",
                        replace_link,
                        content,
                    )

                    if last_content and content.startswith(last_content):
                        yield content[len(last_content) :]
                    else:
                        yield content
                    last_content = content

                    if isinstance(candidate, list):
                        rich_media = _extract_rich_media(candidate)
                        images = rich_media.get("generated_images", [])
                        if not images_yielded and (image_prompt or images):
                            if images:
                                prompt_text = (
                                    image_prompt.replace("a fake image", "")
                                    if image_prompt
                                    else "Generated Image"
                                )
                                yield ImageResponse(
                                    [img + "=s2048" if "googleusercontent.com" in img and "=s" not in img else img for img in images],
                                    prompt_text,
                                    {"cookies": request_cookies},
                                )
                                image_prompt = None
                                images_yielded = True
                        web_images = rich_media.get("web_images", [])
                        if not web_images_yielded and web_images:
                            # Yield web images as a separate ImageResponse with sources
                            urls = [item["url"] for item in web_images if item.get("url")]
                            alts = [item.get("alt") or "Web image" for item in web_images if item.get("url")]
                            if urls:
                                yield ImageResponse(urls, " / ".join(alts[:3]), {"cookies": request_cookies, "web_images": web_images})
                                web_images_yielded = True
                        if not media_yielded:
                            for video in rich_media.get("videos", []):
                                if video.get("url"):
                                    yield VideoResponse(
                                        video["url"],
                                        "Generated media",
                                        {"cookies": request_cookies, "thumbnail": video.get("thumb", "")},
                                    )
                                    media_yielded = True
                            for audio in rich_media.get("audio", []):
                                if audio.get("url"):
                                    yield AudioResponse(audio["url"], "", cookies=request_cookies, thumbnail=audio.get("thumb", ""), video_url=audio.get("video_url", ""))
                                    media_yielded = True

                    new_youtube_ids = list(find_youtube_ids(content))
                    if new_youtube_ids:
                        youtube_ids.extend(new_youtube_ids)
                        yield YouTubeResponse(new_youtube_ids)

                # If stream ended without a final answer but we have conversation IDs, try history read-back
                if (not last_content or (last_state == 1 and not images_yielded and not media_yielded)) and conversation_meta is not None and not getattr(conversation, "temporary", False):
                    recovered = await cls._recover_late_answer(
                        session=session,
                        cookies=request_cookies,
                        auth_user=auth_user,
                        conversation_id=conversation_meta.conversation_id,
                        response_id=conversation_meta.response_id,
                        language=language,
                    )
                    if recovered:
                        candidate = recovered
                        text, thoughts = _extract_candidate_content(candidate)
                        if thoughts and not last_reasoning:
                            yield Reasoning(thoughts, status="🤔")
                        if text and not last_content:
                            yield text
                            last_content = text
                        rich_media = _extract_rich_media(candidate)
                        images = rich_media.get("generated_images", [])
                        if images and not images_yielded:
                            yield ImageResponse(
                                [img + "=s2048" if "googleusercontent.com" in img and "=s" not in img else img for img in images],
                                "Generated Image",
                                {"cookies": request_cookies},
                            )
                            images_yielded = True
                        web_images = rich_media.get("web_images", [])
                        if web_images and not web_images_yielded:
                            urls = [item["url"] for item in web_images if item.get("url")]
                            alts = [item.get("alt") or "Web image" for item in web_images if item.get("url")]
                            if urls:
                                yield ImageResponse(urls, " / ".join(alts[:3]), {"cookies": request_cookies, "web_images": web_images})
                                web_images_yielded = True
                        if not media_yielded:
                            for video in rich_media.get("videos", []):
                                if video.get("url"):
                                    yield VideoResponse(video["url"], "Generated media", {"cookies": request_cookies, "thumbnail": video.get("thumb", "")})
                                    media_yielded = True
                            for audio in rich_media.get("audio", []):
                                if audio.get("url"):
                                    yield AudioResponse(audio["url"], "", cookies=request_cookies, thumbnail=audio.get("thumb", ""), video_url=audio.get("video_url", ""))
                                    media_yielded = True

                if not last_content and not images_yielded and not web_images_yielded and not media_yielded:
                    if last_state == 1:
                        raise ResponseError("Gemini is still generating the answer (state pending)")
                    raise ResponseError("Gemini stream ended without a response")

    @classmethod
    async def synthesize(cls, params: dict[str, Any], proxy: Optional[str] = None) -> AsyncIterator[bytes]:
        if "text" not in params:
            raise ValueError("Missing parameter text")
        async with ClientSession(
            cookies=cls._cookies,
            headers=REQUEST_HEADERS,
            connector=get_connector(proxy=proxy),
            **RESPONSE_HEADER_LIMITS,
        ) as session:
            if not cls._snlm0e:
                await cls.fetch_snlm0e(session, cls._cookies) if cls._cookies else None
            inner_data = json.dumps([None, params["text"], "en-US", None, 2])
            async with session.post(
                "https://gemini.google.com/_/BardChatUi/data/batchexecute",
                data={
                    "f.req": json.dumps([[["XqA3Ic", inner_data, None, "generic"]]]),
                    "at": cls._snlm0e,
                },
                params={
                    "rpcids": "XqA3Ic",
                    "source-path": "/app/2704fb4aafcca926",
                    "bl": "boq_assistant-bard-web-server_20241119.00_p1",
                    "f.sid": "" if cls._sid is None else cls._sid,
                    "hl": "de",
                    "_reqid": random.randint(1111, 9999),
                    "rt": "c",
                },
                allow_redirects=False,
            ) as response:
                if cls._cookies:
                    cls._remember_response_cookies(cls._cookies, response)
                redirect_error = cls._auth_redirect_error(response)
                if redirect_error is not None:
                    raise redirect_error
                await raise_for_status(response)
                iter_base64_response = iter_filter_base64(
                    response.content.iter_chunked(1024)
                )
                async for chunk in iter_base64_decode(iter_base64_response):
                    yield chunk

    @classmethod
    def build_request(
        cls,
        prompt: str,
        language: str,
        model: str,
        expanded_thinking: bool = False,
        conversation: Optional[Conversation] = None,
        uploads: Optional[list[list[str]]] = None,
        tools: Optional[list[list[str]]] = None,
        request_uuid: Optional[str] = None,
        temporary: bool = False,
        gem_id: Optional[str] = None,
    ) -> list[Any]:
        image_list: list[Any] = []
        if uploads:
            for image_url, image_name in uploads:
                # Prefer the form observed in rev bridge.js ([[ref, 1], name]).
                # Keep compatibility with existing callers that pass plain refs.
                image_list.append([[image_url, 1], image_name])
        turn_index = (
            getattr(conversation, "turn_index", 0) if conversation is not None else 0
        )
        request: list[Any] = [None] * 97
        request[0] = [prompt, 0, None, image_list or None, None, None, 0]
        request[1] = [language]
        request[2] = [
            "" if conversation is None else conversation.conversation_id,
            "" if conversation is None else conversation.response_id,
            "" if conversation is None else conversation.choice_id,
            None,
            None,
            None,
            None,
            None,
            None,
            "",
        ]
        request[6] = [1]
        request[7] = 1
        if tools:
            request[9] = tools
        request[10] = 1
        request[11] = 0
        request[17] = [[turn_index]]
        request[18] = 0
        if gem_id:
            request[19] = gem_id
        request[27] = 1
        request[30] = [4]
        request[41] = [1]
        if temporary:
            request[45] = 1
        request[53] = 0
        request[59] = request_uuid or str(uuid.uuid4())
        request[61] = []
        request[68] = 2
        request[79] = cls.get_model_mode(model)
        request[80] = 2 if expanded_thinking else 1
        request[91] = 0
        # Gemini Web marks the first turn with 1 and follow-up turns with 0.
        request[96] = int(conversation is None)
        return request

    @classmethod
    async def upload_images(
        cls,
        session: ClientSession,
        media: Iterable[tuple[Any, Optional[str]]],
        cookies: Optional[Cookies] = None,
    ) -> list[Any]:
        request_cookies = cookies if cookies is not None else cls._cookies
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)

        def _valid_identifier(text: str) -> bool:
            return bool(text) and text.startswith("/") and "<" not in text and "\n" not in text

        async def upload_form(
            image: bytes, image_name: Optional[str] = None
        ) -> list[Optional[str]]:
            form_url = "https://content-push.googleapis.com/upload"
            name = image_name or "file"
            boundary = f"----gemini{uuid.uuid4().hex}"
            body = (
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="file"; filename="{name.replace(chr(34), "")}"\r\n'
                    f"Content-Type: application/octet-stream\r\n\r\n"
                ).encode()
                + image
                + f"\r\n--{boundary}--\r\n".encode()
            )
            headers = {
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Push-ID": cls._upload_push_id,
                "X-Tenant-Id": "bard-storage",
                "Origin": "https://gemini.google.com",
                "Referer": "https://gemini.google.com/",
                "User-Agent": REQUEST_HEADERS["user-agent"],
            }
            async with session.post(form_url, headers=headers, data=body, cookies=request_cookies) as response:
                await raise_for_status(response)
                identifier = (await response.text()).strip()
                if not _valid_identifier(identifier):
                    raise ResponseError(f"Gemini form upload returned an invalid identifier: {identifier[:160]}")
                return [identifier, image_name]

        async def upload_image(
            image: Any, image_name: Optional[str] = None
        ) -> list[Optional[str]]:
            async with semaphore:
                image = to_bytes(image)
                upload_headers = {
                    **UPLOAD_IMAGE_HEADERS,
                    "push-id": cls._upload_push_id,
                    "x-goog-upload-header-content-length": str(len(image)),
                }
                if cls._pctx:
                    upload_headers["x-client-pctx"] = cls._pctx

                try:
                    async with session.options(
                        UPLOAD_IMAGE_URL,
                        headers=upload_headers,
                        cookies=request_cookies,
                    ) as response:
                        await raise_for_status(response)

                    headers = {
                        **upload_headers,
                        "size": str(len(image)),
                        "x-goog-upload-command": "start",
                    }
                    data = f"File name: {image_name}" if image_name else None
                    async with session.post(
                        UPLOAD_IMAGE_URL,
                        headers=headers,
                        data=data,
                        cookies=request_cookies,
                    ) as response:
                        await raise_for_status(response)
                        upload_url = response.headers.get("X-Goog-Upload-Url")
                        if not upload_url:
                            raise ResponseError(
                                "Gemini upload did not return an upload URL"
                            )

                    async with session.options(
                        upload_url,
                        headers=headers,
                        cookies=request_cookies,
                    ) as response:
                        await raise_for_status(response)

                    headers["x-goog-upload-command"] = "upload, finalize"
                    headers["X-Goog-Upload-Offset"] = "0"
                    async with session.post(
                        upload_url,
                        headers=headers,
                        data=image,
                        cookies=request_cookies,
                    ) as response:
                        await raise_for_status(response)
                        identifier = (await response.text()).strip()
                        if not _valid_identifier(identifier):
                            raise ResponseError(
                                f"Gemini upload returned an invalid identifier: {identifier[:160]}"
                            )
                        return [identifier, image_name]
                except Exception:
                    # Fallback to the one-request form upload used by rev/Transfer.java.
                    return await upload_form(image, image_name)

        return await asyncio.gather(
            *[upload_image(image, image_name) for image, image_name in media]
        )

    @classmethod
    async def fetch_snlm0e(
        cls,
        session: ClientSession,
        cookies: Cookies,
        auth_user: Optional[int | str] = None,
    ) -> None:
        response_text = ""
        prefix = _account_prefix(auth_user)
        # Stop at redirects (#3607): with stale cookies Google redirects
        # /app to the login page and following it loops (TooManyRedirects)
        # or lands on login HTML without any metadata. Retry once if the
        # redirect rotated the cookies, else raise a clear auth error;
        # discovery callers log it and StreamGenerate reports it finally.
        for attempt in range(2):
            async with session.get(
                f"{cls.url}{prefix}/app",
                cookies=cookies,
                # Anonymous requests carry no stale session cookie that
                # could loop, and may legitimately redirect; only stop
                # at redirects for authenticated requests (#3607).
                allow_redirects=GOOGLE_SID_COOKIE not in cookies,
            ) as response:
                updated = cls._remember_response_cookies(cookies, response)
                redirect_error = cls._auth_redirect_error(response)
                if redirect_error is not None:
                    if updated and attempt == 0:
                        continue
                    raise redirect_error
                await raise_for_status(response)
                response_text = await response.text()
            break
        match = XSRF_PATTERN.search(response_text)
        if match:
            cls._snlm0e = match.group(1)
        build_match = BUILD_LABEL_PATTERN.search(response_text)
        if build_match:
            cls._bl = build_match.group(0)
        push_id_match = PUSH_ID_PATTERN.search(response_text)
        if push_id_match:
            cls._upload_push_id = push_id_match.group(1)
        pctx_match = PCTX_PATTERN.search(response_text)
        if pctx_match:
            cls._pctx = pctx_match.group(1)
        sid_match = SID_PATTERN.search(response_text)
        if sid_match:
            cls._sid = sid_match.group(1)
            cls.active_by_default = True
        elif cookies:
            cls.active_by_default = False
        cls._metadata_fetched_at = time.time()

    @classmethod
    async def _recover_late_answer(
        cls,
        session: ClientSession,
        cookies: Cookies,
        auth_user: int | str | None,
        conversation_id: str,
        response_id: str,
        language: str = "en",
        max_attempts: int = 8,
        gap_seconds: float = 2.0,
    ) -> Optional[list[Any]]:
        """Read a finished answer from Gemini history (hNvQHb) when the stream ended pending."""
        if not conversation_id:
            return None
        prefix = _account_prefix(auth_user)
        headers = {
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
            "Referer": f"{cls.url}{prefix}/app",
        }
        if prefix:
            headers["X-Goog-AuthUser"] = str(auth_user)
        authorization = _make_sapisid_hash(cookies)
        if authorization:
            headers["Authorization"] = authorization
        for _ in range(max(1, max_attempts)):
            params = {
                "rpcids": "hNvQHb",
                "hl": language,
                "_reqid": random.randint(100_000, 999_999),
                "rt": "c",
                "source-path": f"{prefix}/app" if prefix else "/app",
                "bl": cls._bl,
            }
            if cls._sid:
                params["f.sid"] = cls._sid
            payload = [conversation_id, 3, None, 1, [1], [4], None, 1]
            data = {"f.req": json.dumps([[["hNvQHb", json.dumps(payload), None, "generic"]]])}
            if cls._snlm0e:
                data["at"] = cls._snlm0e
            try:
                async with session.post(
                    f"{cls.url}{prefix}/_/BardChatUi/data/batchexecute",
                    params=params,
                    headers=headers,
                    data=data,
                    cookies=cookies,
                    allow_redirects=False,
                ) as response:
                    cls._remember_response_cookies(cookies, response)
                    redirect_error = cls._auth_redirect_error(response)
                    if redirect_error is not None:
                        raise redirect_error
                    await raise_for_status(response)
                    body = await response.text()
            except MissingAuthError:
                # Cookies expired mid-stream (#3607): history read-back
                # cannot succeed, so do not burn the remaining attempts.
                return None
            except Exception:
                await asyncio.sleep(gap_seconds)
                continue

            result = None
            for frame in _parse_google_frames(body)[0]:
                if _get_nested_value(frame, [1]) != "hNvQHb":
                    continue
                inner = _get_nested_value(frame, [2])
                if isinstance(inner, str):
                    try:
                        result = json.loads(inner)
                    except Exception:
                        result = None
                break
            if result is None:
                # also try generic WRB payload parsing
                for payload_str in _iter_wrb_payloads(_parse_google_frames(body)[0]):
                    try:
                        parsed = json.loads(payload_str)
                    except Exception:
                        continue
                    if isinstance(parsed, list) and _get_nested_value(parsed, [0]) is not None:
                        result = parsed
                        break
            turns = _get_nested_value(result, [0], [])
            candidate = None
            if isinstance(turns, list):
                for turn in turns:
                    if response_id and _get_nested_value(turn, [0, 1]) == response_id:
                        candidate = _get_nested_value(turn, [3, 0, 0])
                        break
                if candidate is None and not response_id and turns:
                    candidate = _get_nested_value(turns[0], [3, 0, 0])
            if isinstance(candidate, list):
                state, busy = _extract_candidate_state(candidate)
                rich = _extract_rich_media(candidate)
                has_media = bool(rich.get("generated_images") or rich.get("web_images") or rich.get("videos") or rich.get("audio"))
                text, _ = _extract_candidate_content(candidate)
                if has_media or state == 2 or (text and not busy):
                    return candidate
            await asyncio.sleep(gap_seconds)
        return None

    @classmethod
    async def _rpc(
        cls,
        session: ClientSession,
        cookies: Cookies,
        auth_user: int | str | None,
        rpcid: str,
        payload: Any,
        language: str = "en",
        source_path: str = "/app",
    ) -> Any:
        prefix = _account_prefix(auth_user)
        params = {
            "rpcids": rpcid,
            "hl": language,
            "_reqid": random.randint(100_000, 999_999),
            "rt": "c",
            "source-path": f"{prefix}{source_path}" if prefix else source_path,
            "bl": cls._bl,
        }
        if cls._sid:
            params["f.sid"] = cls._sid
        headers = {
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
            "Referer": f"{cls.url}{prefix}/app",
        }
        if prefix:
            headers["X-Goog-AuthUser"] = str(auth_user)
        authorization = _make_sapisid_hash(cookies)
        if authorization:
            headers["Authorization"] = authorization
        data = {"f.req": json.dumps([[ [rpcid, json.dumps(payload), None, "generic"] ]])}
        if cls._snlm0e:
            data["at"] = cls._snlm0e
        async with session.post(
            f"{cls.url}{prefix}/_/BardChatUi/data/batchexecute",
            params=params,
            headers=headers,
            data=data,
            cookies=cookies,
            allow_redirects=False,
        ) as response:
            cls._remember_response_cookies(cookies, response)
            redirect_error = cls._auth_redirect_error(response)
            if redirect_error is not None:
                raise redirect_error
            await raise_for_status(response)
            body = await response.text()
        for frame in _parse_google_frames(body)[0]:
            if _get_nested_value(frame, [1]) != rpcid:
                continue
            inner = _get_nested_value(frame, [2])
            if isinstance(inner, str):
                try:
                    return json.loads(inner)
                except Exception:
                    return None
            return None
        return None

    @classmethod
    async def create_gem(
        cls,
        name: str,
        prompt: str,
        proxy: Optional[str] = None,
        cookies: Optional[Cookies] = None,
        auth_user: Optional[int | str] = None,
        language: str = "en",
    ) -> str:
        """Create a Gemini Gem and return its id."""
        if cookies is not None:
            cls._cookies = cookies
        elif cls._cookies is None:
            cls._cookies = await get_cookies_async(GOOGLE_COOKIE_DOMAIN, False, True)
        request_cookies = dict(cls._cookies or {})
        async with ClientSession(headers=REQUEST_HEADERS, connector=get_connector(proxy=proxy), **RESPONSE_HEADER_LIMITS) as session:
            if not cls._snlm0e:
                await cls.fetch_snlm0e(session, request_cookies, auth_user)
            fields: list[Any] = [name, "", prompt, None, None, None, None, None, 0, None, 1, None, None, None, []]
            result = await cls._rpc(session, request_cookies, auth_user, "oMH3Zd", [fields], language=language)
            gem_id = _get_nested_value(result, [0])
            if not isinstance(gem_id, str) or not gem_id:
                raise ResponseError("Gem was not created")
            return gem_id

    @classmethod
    async def update_gem(
        cls,
        gem_id: str,
        name: str,
        prompt: str,
        proxy: Optional[str] = None,
        cookies: Optional[Cookies] = None,
        auth_user: Optional[int | str] = None,
        language: str = "en",
    ) -> str:
        """Update an existing Gemini Gem, falling back to create if update fails."""
        if cookies is not None:
            cls._cookies = cookies
        elif cls._cookies is None:
            cls._cookies = await get_cookies_async(GOOGLE_COOKIE_DOMAIN, False, True)
        request_cookies = dict(cls._cookies or {})
        async with ClientSession(headers=REQUEST_HEADERS, connector=get_connector(proxy=proxy), **RESPONSE_HEADER_LIMITS) as session:
            if not cls._snlm0e:
                await cls.fetch_snlm0e(session, request_cookies, auth_user)
            fields: list[Any] = [name, "", prompt, None, None, None, None, None, 0, None, 1, None, None, None, []]
            try:
                await cls._rpc(session, request_cookies, auth_user, "kHv0Vd", [gem_id, fields + [0]], language=language)
                return gem_id
            except Exception:
                return await cls.create_gem(name, prompt, proxy=proxy, cookies=request_cookies, auth_user=auth_user, language=language)


class Conversation(JsonConversation):
    def __init__(
        self,
        conversation_id: str,
        response_id: str,
        choice_id: str,
        model: str,
        turn_index: int = 0,
        temporary: bool = False,
    ) -> None:
        self.conversation_id = conversation_id
        self.response_id = response_id
        self.choice_id = choice_id
        self.model = model
        self.turn_index = turn_index
        self.temporary = temporary


async def iter_filter_base64(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    search_for = b'[["wrb.fr","XqA3Ic","[\\"'
    end_with = b"\\"
    buffer = b""
    is_started = False
    async for chunk in chunks:
        buffer += chunk
        if not is_started:
            marker_index = buffer.find(search_for)
            if marker_index < 0:
                buffer = buffer[-(len(search_for) - 1) :]
                continue
            is_started = True
            buffer = buffer[marker_index + len(search_for) :]
        end_index = buffer.find(end_with)
        if end_index >= 0:
            if end_index:
                yield buffer[:end_index]
            return
        if buffer:
            yield buffer
            buffer = b""
    if not is_started:
        raise ResponseError("Gemini audio response did not contain audio data")


async def iter_base64_decode(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    buffer = b""
    async for chunk in chunks:
        chunk = buffer + chunk
        rest = len(chunk) % 4
        if rest:
            buffer = chunk[-rest:]
            chunk = chunk[:-rest]
        else:
            buffer = b""
        if chunk:
            yield base64.b64decode(chunk)
    if buffer:
        yield base64.b64decode(buffer + (-len(buffer) % 4) * b"=")


async def rotate_1psidts(
    url: str, cookies: dict[str, Any], proxy: str | None = None
) -> str | None:
    path = Path(get_cookies_dir())
    path.mkdir(parents=True, exist_ok=True)
    filename = "auth_Gemini.json"
    path = path / filename

    # Check if the cache file was modified in the last minute to avoid 429 Too Many Requests
    if not (path.is_file() and time.time() - os.path.getmtime(path) <= 60):
        async with ClientSession(proxy=proxy, **RESPONSE_HEADER_LIMITS) as client:
            async with client.post(
                url=ROTATE_COOKIES_URL,
                headers={
                    "Content-Type": "application/json",
                },
                cookies=cookies,
                data='[000,"-0000000000000000000"]',
                allow_redirects=False,
            ) as response:
                if response.status == 401 or 300 <= response.status < 400:
                    # A redirect here is Google sending stale cookies to
                    # the login page; following it loops (#3607).
                    raise MissingAuthError(
                        "Invalid cookies: the Google cookies are expired"
                        " or invalid. Log in to gemini.google.com again"
                        " and export fresh cookies or a new .har file."
                    )
                response.raise_for_status()
                for key, cookie in response.cookies.items():
                    cookies[key] = cookie.value
                new_1psidts = response.cookies.get("__Secure-1PSIDTS")
                path.write_text(
                    json.dumps(
                        [
                            {
                                "name": key,
                                "value": value,
                                "domain": GOOGLE_COOKIE_DOMAIN,
                            }
                            for key, value in cookies.items()
                        ]
                    )
                )
                if new_1psidts:
                    return str(new_1psidts.value)
    return None
