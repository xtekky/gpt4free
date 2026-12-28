from __future__ import annotations
from typing import Any, Optional, AsyncIterator

"""
GLM (z.ai) provider — faithful Python port of the TypeScript reference.

Reference files:
  - glm/spoofing.ts   — fingerprint params, headers, signature, variables
  - glm/session.ts    — user validation, chat session creation
  - glm/pipeline.ts   — full request pipeline with captcha integration
  - glm/stream.ts     — three-phase SSE stream parser
  - glm/captcha-solver.ts — Aliyun Captcha V3 solver

Key design decisions matching the TS reference:
  - x-signature: HMAC-SHA256 with empty key over sorted URL params
    (requestId, timestamp, user_id) — NOT SHA-256 of the body
  - Fingerprint: Linux/Chrome 152/Europe/Berlin timezone (from HAR)
  - x-fe-version: prod-fe-1.1.98
  - Session flow: validate JWT via /api/v1/auths/, then create chat
  - Body: full messages array, signature_prompt = first 500 chars
  - Stream: phase-based parsing (thinking/answer/other/done)
"""

import os
import json
import time
import hmac
import hashlib
import uuid
import random
import string
import requests
import urllib.parse
from datetime import datetime, timezone

from ...typing import AsyncResult, Messages
from ...providers.helper import format_prompt
from ...providers.response import Usage, Reasoning, JsonConversation
from ...requests import StreamSession, raise_for_status
from ...requests.login_lock import browser_login, raise_if_closed
from ...errors import MissingAuthError, ModelNotFoundError, ProviderException
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin, AuthFileMixin
from .api import GLMApi
from .captcha_solver import (
    SOLVE_RETRIES,
    get_captcha_verify_param,
    invalidate_captcha_token,
    is_available as captcha_solver_available,
)


GLM_BASE_URL = "https://chat.z.ai"
GLM_FE_VERSION = "prod-fe-1.2.115"
GLM_QUERY_VERSION = "0.0.1"
GLM_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36"
)
GLM_PAGE_TITLE = "Z.ai - Advanced AI Chatbot & Agent powered by GLM-5.3-Flash"


def _generate_device_id() -> str:
    """Generate a stable x-device-id: ``uid_`` + 16 lowercase alphanumeric chars."""
    return "uid_" + "".join(random.choices(string.ascii_lowercase + string.digits, k=16))


WEEKDAYS = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
]

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


class _CaptchaRequired(Exception):
    """Raised from the SSE stream when the server rejects the captcha token.

    The error arrives as a ``chat:completion`` chunk with ``done: True`` and an
    ``error`` field containing ``FRONTEND_CAPTCHA_REQUIRED`` — not as an HTTP
    403 — so it must be detected while iterating the stream.
    """


class GLM(AsyncGeneratorProvider, ProviderModelMixin, AuthFileMixin):
    url = GLM_BASE_URL
    screenshot_url = f"{GLM_BASE_URL}/#q=Hello"
    login_url = GLMApi.login_url
    api_endpoint = f"{GLM_BASE_URL}/api/v2/chat/completions"
    working = True
    active_by_default = True
    # Live guest catalog (chat.z.ai/api/models, probed 2026-12-27):
    # GLM-5.4, GLM-5.3-Flash and GLM-5.3.
    # The Flash model is the free guest default; GLM-5.4 is the paid
    # flagship.  These lists are only a fallback: get_models() replaces
    # them with the live catalog on first use.
    default_model = "GLM-5.3-Flash"
    models = ["GLM-5.4", "GLM-5.3-Flash", "GLM-5.3"]
    model_aliases = {
        "GLM-5.4": "glm-5.4",
        "GLM-5.3-Flash": "glm-5.3-flash",
        "GLM-5.3": "glm-5.3",
    }
    # Captcha solving requires zendriver (browser automation).
    use_nodriver = captcha_solver_available()

    api_key = None
    auth_user_id = None
    auth_user_name = None

    # ── Signature (spoofing.ts: computeSignature) ──────────────────────────

    @staticmethod
    def _compute_signature(request_id: str, timestamp: str, user_id: str) -> str:
        """Compute x-signature from sorted URL param key=value pairs.

        HMAC-SHA256 with empty key (browser's key is unknown — best effort,
        matching the TS reference exactly).
        """
        params = {"requestId": request_id, "timestamp": timestamp, "user_id": user_id}
        sorted_str = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
        return hmac.new(b"", sorted_str.encode("utf-8"), hashlib.sha256).hexdigest()

    # ── Fingerprint params (spoofing.ts: buildFingerprintParams) ────────────

    @classmethod
    def _build_url_params(cls, token: str, user_id: str, chat_id: str = "") -> dict[str, Any]:
        """Build the fingerprint query params for GLM chat completion.

        Matches the browser's URL query params exactly (spoofing.ts).
        Returns a plain dict suitable for urllib.parse.urlencode().
        """
        ts = str(int(time.time() * 1000))
        request_id = str(uuid.uuid4())

        # Browser is on the chat page: https://chat.z.ai/c/{chat_id}
        current_url = f"{GLM_BASE_URL}/c/{chat_id}" if chat_id else f"{GLM_BASE_URL}/"
        pathname = f"/c/{chat_id}" if chat_id else "/"

        # local_time: ISO 8601 with ms + Z (e.g. 2026-10-01T06:38:58.813Z)
        now_utc = datetime.now(timezone.utc)
        local_time = now_utc.strftime("%Y-%m-%dT%H:%M:%S") + f".{now_utc.microsecond // 1000:03d}Z"
        # utc_time: RFC 7231 (e.g. Thu, 01 Oct 2026 06:38:58 GMT)
        utc_time = now_utc.strftime("%a, %d %b %Y %H:%M:%S GMT")

        # timezone_offset in minutes, matching JS getTimezoneOffset() sign
        # convention (UTC+2 → -120). tm_gmtoff is seconds east of UTC.
        timezone_offset = -int(time.localtime().tm_gmtoff / 60)

        return {
            "timestamp": ts,
            "requestId": request_id,
            "user_id": user_id or "",
            "version": GLM_QUERY_VERSION,
            "platform": "web",
            "token": token,
            "user_agent": GLM_USER_AGENT,
            "language": "en-US",
            "languages": "en-US,en",
            "timezone": "Europe/Berlin",
            "cookie_enabled": "true",
            "screen_width": "1920",
            "screen_height": "1080",
            "screen_resolution": "1920x1080",
            "viewport_height": "947",
            "viewport_width": "1920",
            "viewport_size": "1920x1080",
            "color_depth": "30",
            "pixel_ratio": "1",
            "current_url": current_url,
            "pathname": pathname,
            "host": "chat.z.ai",
            "hostname": "chat.z.ai",
            "protocol": "https:",
            "search": "",
            "hash": "",
            "referrer": "",
            "title": GLM_PAGE_TITLE,
            "timezone_offset": str(timezone_offset),
            "local_time": local_time,
            "utc_time": utc_time,
            "is_mobile": "false",
            "is_touch": "false",
            "max_touch_points": "0",
            "browser_name": "Chrome",
            "os_name": "Linux",
            "signature_timestamp": ts,
        }

    # ── Headers (spoofing.ts: buildGlmHeaders) ──────────────────────────────

    @classmethod
    def _build_headers(
        cls, token: str, body_str: str, request_id: str, timestamp: str, user_id: str
    ) -> dict[str, Any]:
        """Build the full set of headers for a GLM API call.

        Matches the browser's request headers exactly (spoofing.ts).
        """
        signature = cls._compute_signature(request_id, timestamp, user_id)
        return {
            "authorization": f"Bearer {token}",
            "content-type": "application/json",
            "accept-language": "en-US",
            "x-fe-version": GLM_FE_VERSION,
            "x-device-id": _generate_device_id(),
            "user-agent": GLM_USER_AGENT,
            "x-region": "overseas",
            "accept": "*/*",
            "connection": "keep-alive",
            "host": "chat.z.ai",
            "origin": GLM_BASE_URL,
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "sec-fetch-site": "same-origin",
            "sec-gpc": "1",
            "x-signature": signature,
        }

    # ── Variables (spoofing.ts: buildGlmVariables) ──────────────────────────

    @classmethod
    def _build_variables(cls, user_name: str = "User") -> dict[str, Any]:
        """Build the variables object for the chat completion body.

        Includes {{USER_NAME}}, {{CURRENT_DATETIME}}, etc. (spoofing.ts).
        """
        now = datetime.now()

        def pad(n: int) -> str:
            return str(n).zfill(2)

        return {
            "{{USER_NAME}}": user_name or "User",
            "{{USER_LOCATION}}": "Unknown",
            "{{CURRENT_DATETIME}}": f"{now.year}-{pad(now.month)}-{pad(now.day)} {pad(now.hour)}:{pad(now.minute)}:{pad(now.second)}",
            "{{CURRENT_DATE}}": f"{now.year}-{pad(now.month)}-{pad(now.day)}",
            "{{CURRENT_TIME}}": f"{pad(now.hour)}:{pad(now.minute)}:{pad(now.second)}",
            "{{CURRENT_WEEKDAY}}": WEEKDAYS[now.weekday()],
            "{{CURRENT_TIMEZONE}}": "Europe/Berlin",
            "{{USER_LANGUAGE}}": "en-US",
        }

    # ── Auth cache (AuthFileMixin) ──────────────────────────────────────────

    @classmethod
    def get_auth_from_cache(cls) -> Optional[dict[str, Any]]:
        cache_file_path = cls.get_cache_file()
        if cache_file_path.is_file():
            file_mtime = cache_file_path.stat().st_mtime
            if time.time() - file_mtime < 5 * 60:
                try:
                    with open(cache_file_path, "r") as f:
                        data: dict[str, Any] = json.load(f)
                        return data
                except (json.JSONDecodeError, IOError):
                    try:
                        os.remove(cache_file_path)
                    except OSError:
                        pass
        return None

    @classmethod
    def save_auth_to_cache(cls, data: Any) -> None:
        cache_file_path = cls.get_cache_file()
        with cache_file_path.open("w") as f:
            json.dump(data, f)

    @classmethod
    @browser_login
    async def login(cls, proxy: Optional[str] = None, timeout: int = 300) -> dict[str, Any]:
        """Log in to the z.ai (GLM) account in the CDP browser.

        Wired to the chat UI's Login button: opens chat.z.ai visible,
        waits for the account token the web app stores in localStorage,
        validates it against /api/v1/auths/ and keeps it as the
        provider token (instead of the anonymous guest token).
        """
        import asyncio

        from ...requests import get_nodriver
        from ...errors import MissingAuthError
        from ... import debug

        browser, stop_browser = await get_nodriver(
            proxy=proxy, user_data_dir="glm", headless=False
        )
        try:
            page = await browser.get(cls.url)
            deadline = time.time() + timeout
            while True:
                try:
                    token = await page.evaluate(
                        "localStorage.getItem('token')", return_by_value=True
                    )
                except Exception:
                    raise_if_closed(page, "GLM")
                    token = None
                if token:
                    try:
                        response = requests.get(
                            f"{cls.url}/api/v1/auths/",
                            headers={"Authorization": f"Bearer {token}"},
                            timeout=15,
                        )
                        auth_data = response.json()
                    except Exception:
                        auth_data = {}
                    user = auth_data.get("user") or auth_data
                    user_id = str(user.get("id", "") or "")
                    role = str(user.get("role", "") or "").lower()
                    if user_id and role not in ("guest", "anonymous"):
                        cls.api_key = token
                        cls.auth_user_id = user_id
                        cls.auth_user_name = (
                            user.get("name") or user.get("nickname") or "User"
                        )
                        cls.save_auth_to_cache(
                            {
                                "token": token,
                                "id": user_id,
                                "name": cls.auth_user_name,
                            }
                        )
                        debug.log("GLM: login captured via CDP")
                        return {"success": True, "message": "Login successful"}
                if time.time() > deadline:
                    raise MissingAuthError(
                        "GLM: login was not completed in the browser "
                        "window in time"
                    )
                await asyncio.sleep(2)
        finally:
            await stop_browser()

    # ── Models ──────────────────────────────────────────────────────────────

    @staticmethod
    def _is_glm5(model: str) -> bool:
        # GLM-5.3-Flash has been served under the opaque id "x-preview-l",
        # which contains no "glm-5" substring to match on.
        return "glm-5" in model or model == "x-preview-l"

    @classmethod
    def get_models(cls, **kwargs: Any) -> list[Any]:
        if not cls.models_loaded:
            try:
                if not cls.api_key:
                    # Anonymous guest token; a token captured by login()
                    # must not be overwritten with a guest one.
                    response = requests.get(
                        f"{cls.url}/api/v1/auths/",
                        timeout=kwargs.get("timeout", 15),
                    )
                    auth_data = response.json()
                    cls.api_key = auth_data.get("token")
                    cls.auth_user_id = str(auth_data.get("id", ""))
                    cls.auth_user_name = (
                        auth_data.get("name")
                        or auth_data.get("nickname")
                        or "User"
                    )
                response = requests.get(
                    f"{cls.url}/api/models",
                    headers={"Authorization": f"Bearer {cls.api_key}"},
                    timeout=kwargs.get("timeout", 15),
                )
                items = response.json().get("data", [])
                aliases = {
                    item.get("name", "").replace(
                        "\u4efb\u52a1\u4e13\u7528", "ChatGLM"
                    ): item.get("id")
                    for item in items
                    if item.get("name") and item.get("id")
                }
                if aliases:
                    cls.model_aliases = aliases
                    cls.models = list(aliases.keys())
                    cls.models_loaded = True
            except Exception:
                # Keep the static fallback list; a later call retries
                # the live catalog because models_loaded stays False.
                pass
        return cls.models

    # ── Session (session.ts: getOrCreateChatSession) ────────────────────────

    @classmethod
    async def _get_or_create_chat_session(cls, session: Any, model: str, user_message: str = "") -> str:
        """Create a new chat session via /api/v1/chats/new (session.ts).

        The HAR shows the browser sends ``id: ""`` (server assigns the id) and
        includes the user message in ``history.messages`` plus the 5-entry MCP
        features array. Returns the chat_id string.
        """
        msg_id = str(uuid.uuid4())
        timestamp = int(time.time())
        chat_body = {
            "chat": {
                "id": "",
                "title": "New Chat",
                "models": [model],
                "params": {},
                "history": {
                    "messages": {
                        msg_id: {
                            "id": msg_id,
                            "parentId": None,
                            "childrenIds": [],
                            "role": "user",
                            "content": user_message,
                            "timestamp": timestamp,
                            "models": [model],
                        }
                    },
                    "currentId": msg_id,
                },
                "tags": [],
                "flags": [],
                "features": [
                    {"server": "vibe-coding", "status": "hidden", "type": "mcp"},
                    {"server": "ppt-maker", "status": "hidden", "type": "mcp"},
                    {"server": "image-search", "status": "hidden", "type": "mcp"},
                    {"server": "deep-research", "status": "hidden", "type": "mcp"},
                    {"server": "tool_selector", "status": "hidden", "type": "tool_selector"},
                ],
                "mcp_servers": [],
                "enable_thinking": cls._is_glm5(model) or "glm-4" in model,
                "reasoning_effort": "max" if cls._is_glm5(model) else "",
                "auto_web_search": False,
                "message_version": 1,
                "extra": {},
                "timestamp": int(time.time() * 1000),
                "type": "default",
            }
        }
        async with session.post(
            f"{GLM_BASE_URL}/api/v1/chats/new",
            json=chat_body,
            headers={
                "Authorization": f"Bearer {cls.api_key}",
                "Content-Type": "application/json",
            },
        ) as response:
            if response.status >= 400:
                raise ProviderException(
                    f"Cannot create GLM chat session (status {response.status})"
                )
            chat_data = await response.json()
            return chat_data.get("id") or chat_data.get("chat", {}).get("id") or msg_id

    # ── Captcha ─────────────────────────────────────────────────────────────

    @classmethod
    async def _get_captcha_verify_param(cls) -> str:
        """Resolve a captcha_verify_param, falling back to an empty string when
        the browser-based solver is unavailable (e.g. zendriver not installed)
        or switched off (SOLVE_RETRIES = 0)."""
        if SOLVE_RETRIES < 1 or not captcha_solver_available():
            return ""
        try:
            return await get_captcha_verify_param()
        except Exception:
            # No token: send the request without one — the server's
            # captcha error then produces the actionable MissingAuthError
            # (pointing at GLM_API_KEY) instead of a solver traceback.
            return ""

    @staticmethod
    def _is_official_key(api_key: Any) -> bool:
        """True for a key of the official API, not a g4f key or a web token (JWT)."""
        return (
            isinstance(api_key, str)
            and bool(api_key.strip())
            and not api_key.startswith(("g4f_", "gfs_"))
            and api_key.count(".") != 2
        )

    # ── Main entry point (pipeline.ts: proxyViaGlmWebChat) ──────────────────

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        proxy: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        web_search: bool = False,
        conversation: Optional[JsonConversation] = None,
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        if not api_key:
            from ...tools.auth import AuthManager

            api_key = AuthManager.load_api_key(cls)
        if cls._is_official_key(api_key):
            model = model or cls.default_model
            if model in ("auto", "default", "x-preview-l"):
                model = GLMApi.default_model
            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            async for chunk in GLMApi.create_async_generator(
                model.lower(), messages, proxy=proxy, api_key=api_key, **kwargs
            ):
                yield chunk
            return
        cls.get_models()
        try:
            model = cls.get_model(model)
        except ModelNotFoundError:
            pass
        # get_model may return a display name (e.g. "GLM-4.7") when given the
        # API id or "auto" — map it back to the API id the endpoint expects.
        if cls.model_aliases and model in cls.model_aliases:
            alias = cls.model_aliases[model]
            model = alias if isinstance(alias, str) else random.choice(alias)
        if conversation is None:
            conversation = JsonConversation(
                chat_id=None, message_id=None, parent_id=None, completion_id=None
            )

        if not cls.api_key:
            raise ProviderException(
                "Failed to obtain API key from Z.ai authentication endpoint"
            )

        conversation.parent_id = conversation.completion_id
        conversation.completion_id = str(uuid.uuid4())
        conversation.message_id = str(uuid.uuid4())

        # signature_prompt: first 500 chars of all message contents joined (pipeline.ts)
        last_message = messages[-1]
        if conversation.chat_id is None and len(messages) > 1:
            # A new web chat knows nothing of the earlier messages.
            last_message = {"role": "user", "content": format_prompt(messages)}
        last_message_content = last_message.get("content", "")
        signature_prompt = (
            last_message_content if isinstance(last_message_content, str) else ""
        )[:500]

        # Determine model-specific features (pipeline.ts)
        is_glm5 = cls._is_glm5(model)
        glm_features = {
            "image_generation": False,
            "web_search": web_search,
            "auto_web_search": False,
            "preview_mode": True,
            "flags": [],
            "vlm_tools_enable": False,
            "vlm_web_search_enable": False,
            "vlm_website_mode": False,
            "enable_thinking": bool(reasoning_effort) and reasoning_effort != "none",
            "reasoning_effort": "max" if is_glm5 else "",
        }

        async with StreamSession(
            impersonate="chrome",
            proxy=proxy,
        ) as session:
            # 1. Validate JWT and get user info (session.ts: getCurrentUser)
            user_id = cls.auth_user_id or ""
            user_name = cls.auth_user_name or "User"
            try:
                async with session.get(
                    f"{GLM_BASE_URL}/api/v1/auths/",
                    headers={
                        "Authorization": f"Bearer {cls.api_key}",
                        "Content-Type": "application/json",
                    },
                ) as response:
                    if response.status < 400:
                        auth_data = await response.json()
                        user = auth_data.get("user") or auth_data
                        if user and user.get("id"):
                            user_id = str(user["id"])
                            user_name = (
                                user.get("name") or user.get("nickname") or "User"
                            )
                            cls.auth_user_id = user_id
                            cls.auth_user_name = user_name
            except Exception:
                pass  # Best effort — continue with cached values

            # 2. Create chat session (session.ts: getOrCreateChatSession)
            if conversation.chat_id is None:
                last_content = last_message_content if isinstance(last_message_content, str) else ""
                conversation.chat_id = await cls._get_or_create_chat_session(
                    session, model, last_content
                )

            yield conversation

            # 3. Build the request body (pipeline.ts)
            data = {
                "stream": True,
                "model": model,
                "messages": [last_message],
                "signature_prompt": signature_prompt,
                "params": {},
                "extra": {},
                "features": glm_features,
                "variables": cls._build_variables(user_name),
                "chat_id": conversation.chat_id,
                "id": conversation.completion_id,
                "current_user_message_id": conversation.message_id,
                "current_user_message_parent_id": conversation.parent_id,
                "background_tasks": {
                    "title_generation": True,
                    "tags_generation": True,
                },
                "captcha_verify_param": await cls._get_captcha_verify_param(),
            }

            # 4. Build fingerprint query string and URL (spoofing.ts)
            url_params = cls._build_url_params(cls.api_key, user_id, conversation.chat_id)
            query_string = urllib.parse.urlencode(url_params)
            endpoint = f"{GLM_BASE_URL}/api/v2/chat/completions?{query_string}"

            # Extract request_id and timestamp for signature
            request_id = url_params.get("requestId", str(uuid.uuid4()))
            timestamp = url_params.get("timestamp", str(int(time.time() * 1000)))

            # 5. Retry loop for captcha errors (pipeline.ts + handler.ts)
            max_captcha_retries = 2 if data["captcha_verify_param"] else 0
            for attempt in range(max_captcha_retries + 1):
                body_str = json.dumps(data, separators=(",", ":"))
                headers = cls._build_headers(
                    cls.api_key, body_str, request_id, timestamp, user_id
                )

                async with session.post(
                    endpoint,
                    data=body_str,
                    headers=headers,
                ) as response:
                    # HTTP-level captcha rejection (pipeline.ts)
                    if response.status == 403 and attempt < max_captcha_retries:
                        body = await response.text()
                        if "FRONTEND_CAPTCHA" in body or "captcha" in body.lower():
                            invalidate_captcha_token()
                            data[
                                "captcha_verify_param"
                            ] = await cls._get_captcha_verify_param()
                            continue
                        await raise_for_status(response)

                    await raise_for_status(response)

                    # 6. Parse SSE stream (stream.ts: parseGlmSseLine)
                    try:
                        async for chunk in cls._iter_completion(response):
                            yield chunk
                        return
                    except _CaptchaRequired as e:
                        if attempt >= max_captcha_retries:
                            raise MissingAuthError(
                                "Z.ai asks for a captcha on its web chat. Use an "
                                f"API key from {cls.login_url} instead: set "
                                "GLM_API_KEY or add it in the provider settings."
                            ) from e
                        invalidate_captcha_token()
                        data[
                            "captcha_verify_param"
                        ] = await cls._get_captcha_verify_param()
                        continue

    # ── SSE stream parser (stream.ts: parseGlmSseLine) ──────────────────────

    @staticmethod
    async def _iter_completion(response: Any) -> AsyncIterator[Any]:
        """Yield Usage / Reasoning / content chunks from a chat completion SSE stream.

        Implements the three-phase SSE parser from stream.ts:
          - thinking → Reasoning delta
          - answer   → content delta
          - other    → usage stats
          - done     → completion

        Raises ``_CaptchaRequired`` if the server emits a captcha verification
        error inside the stream (FRONTEND_CAPTCHA_REQUIRED).
        """
        usage = None
        async for chunk in response.sse():
            if chunk.get("type") != "chat:completion":
                continue

            chunk_data = chunk.get("data", {})

            # Detect captcha errors embedded in the SSE stream (pipeline.ts)
            error = chunk_data.get("error")
            if error:
                error_code = error.get("code") or error.get("error_code") or ""
                if "CAPTCHA" in str(error_code):
                    raise _CaptchaRequired(error.get("detail", error_code))
                raise ProviderException(json.dumps(error))

            phase = chunk_data.get("phase", "")
            delta_content = chunk_data.get("delta_content", "")

            if phase == "thinking":
                # Strip summary tags and yield reasoning
                if delta_content:
                    cleaned = delta_content.split("</summary>\n>")[-1]
                    if cleaned:
                        yield Reasoning(cleaned)

            elif phase == "answer":
                # Yield content, stripping details tags
                edit_content = chunk_data.get("edit_content")
                if edit_content:
                    yield edit_content.split("\n</details>\n")[-1]
                elif delta_content:
                    yield delta_content

            elif phase == "other":
                # Extract usage stats
                if not usage and chunk_data.get("usage"):
                    usage = chunk_data.get("usage")
                    yield Usage(**usage)

            elif phase == "done":
                if usage:
                    yield Usage(**usage)
                return

            else:
                # Unrecognized phase — emit delta_content as content if present
                if delta_content:
                    yield delta_content
