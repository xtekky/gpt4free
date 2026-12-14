from __future__ import annotations

import re
import json
import requests
import os
from typing import Optional

from ..template import OpenaiTemplate
from ...requests import StreamSession, raise_for_status
from ...cookies import get_cookies, get_cookies_dir
from ...typing import AsyncResult, Messages
from ...config import AppConfig
from ...errors import MissingAuthError
from ...tools.auth import AuthManager


class Ollama(OpenaiTemplate):
    label = "Ollama 🦙"
    url = "https://ollama.com"
    backup_url = "https://g4f.space/api/ollama"
    login_url = "https://ollama.com/settings/keys"
    working = True
    active_by_default = True
    local_models: list[str] = []
    model_aliases = {"gpt-oss-120b": "gpt-oss:120b", "gpt-oss-20b": "gpt-oss:20b"}
    default_reasoning_effort = False

    @classmethod
    async def login(cls, proxy: str = None, timeout: int = 300) -> dict:
        """Log in to the ollama.com account in the CDP browser.

        Wired to the chat UI's Login button: opens ollama.com visible,
        waits for the ``__Secure-session`` cookie (the same cookie
        ``get_quota`` reads) and persists the ollama.com cookies to the
        cookies dir. An API key from ollama.com/settings/keys in the
        api_key field remains the alternative.
        """
        import asyncio
        import time
        from pathlib import Path

        from ...requests import get_nodriver
        from ...requests.cdp_browser import cdp
        from ... import debug

        browser, stop_browser = await get_nodriver(
            proxy=proxy, user_data_dir="ollama", headless=False
        )
        try:
            page = await browser.get("https://ollama.com/signin")
            deadline = time.time() + timeout
            while True:
                result = await page.send(
                    cdp.network.get_cookies(["https://ollama.com"])
                )
                cookie_list = result.get("cookies", [])
                if any(
                    c.get("name") == "__Secure-session" and c.get("value")
                    for c in cookie_list
                ):
                    entries = [
                        {
                            "domain": c.get("domain") or ".ollama.com",
                            "name": c["name"],
                            "value": c["value"],
                            "path": c.get("path") or "/",
                            "secure": bool(c.get("secure")),
                            "httpOnly": bool(c.get("httpOnly")),
                        }
                        for c in cookie_list
                        if c.get("name") and c.get("value")
                        and "ollama.com" in (c.get("domain") or "")
                    ]
                    path = Path(get_cookies_dir()) / "ollama.com.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(entries), encoding="utf-8")
                    try:
                        path.chmod(0o600)
                    except OSError:
                        pass
                    debug.log("Ollama: login captured via CDP")
                    return {"success": True, "message": "Login successful"}
                if time.time() > deadline:
                    raise MissingAuthError(
                        "Ollama: login was not completed in the browser "
                        "window in time"
                    )
                await asyncio.sleep(2)
        finally:
            await stop_browser()

    @classmethod
    async def get_quota(cls, api_key: Optional[str] = None) -> Optional[dict]:
        session_cookie = get_cookies("ollama.com", cache_result=False).get(
            "__Secure-session"
        )
        if not session_cookie:
            return await super().get_quota(api_key=api_key, reasoning_effort=cls.default_reasoning_effort)
        quota = {}
        try:
            async with StreamSession() as session:
                async with session.get(
                    "https://ollama.com/settings",
                    cookies={"__Secure-session": session_cookie},
                    headers={
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                        "Accept-Language": "en-US,en;q=0.9",
                    },
                ) as response:
                    await raise_for_status(response)
                    html = await response.text()
                    lower = html.lower()
                    has_sign_in = (
                        "sign in to ollama" in lower or "log in to ollama" in lower
                    )
                    has_auth_endpoint = (
                        "/api/auth/signin" in lower
                        or "/auth/signin" in lower
                        or 'href="/signin"' in lower
                        or 'href="/login"' in lower
                    )
                    has_form = "<form" in lower
                    has_password = (
                        'type="password"' in lower or 'name="password"' in lower
                    )
                    has_email = 'type="email"' in lower or 'name="email"' in lower
                    if (
                        (
                            has_sign_in
                            and has_form
                            and (has_email or has_password or has_auth_endpoint)
                        )
                        or (has_form and has_auth_endpoint)
                        or (has_form and has_password and has_email)
                    ):
                        raise MissingAuthError(
                            "Ollama session cookie is invalid or expired."
                        )
                    for label in ("Session usage", "Hourly usage", "Weekly usage"):
                        idx = html.find(label)
                        if idx == -1:
                            continue
                        section = html[idx + len(label) : idx + len(label) + 800]
                        pct_match = re.search(r"(\d+(?:\.\d+)?)%\s*used", section)
                        if not pct_match:
                            width_match = re.search(
                                r"width:\s*(\d+(?:\.\d+)?)%", section
                            )
                            if width_match:
                                pct_match = width_match
                        pct = float(pct_match.group(1)) if pct_match else None
                        reset_match = re.search(
                            r'data-time=["\']([^"\']+)["\']', section
                        )
                        reset_time = reset_match.group(1) if reset_match else None
                        key = label.lower().replace(" ", "_")
                        quota[key] = {
                            "used_percent": pct,
                            "reset_time": reset_time,
                        }
                    match = re.search(
                        r'<span class="text-sm">Premium requests</span>\s*<span class="text-sm">(\d+)/(\d+) used</span>\s*</div>',
                        html,
                    )
                    if match:
                        used = int(match.group(1))
                        total = int(match.group(2))
                        pct = (used / total) * 100 if total > 0 else None
                        quota["premium_requests"] = {
                            "used": used,
                            "total": total,
                            "used_percent": pct,
                        }
        except Exception as e:
            raise RuntimeError(f"Failed to get quota information from Ollama: {e}")
        if not quota:
            raise RuntimeError(
                "Failed to find quota information in Ollama settings page."
            )
        return quota

    @classmethod
    def get_local_base_url(cls) -> str:
        host = os.getenv("OLLAMA_HOST", "localhost")
        port = os.getenv("OLLAMA_PORT", "11434")
        if "://" not in host:
            host = f"http://{host}"
        if ":" not in host.split("://", 1)[1]:
            host = f"{host}:{port}"
        return f"{host.rstrip('/')}/v1"

    @classmethod
    def get_models(cls, api_key: str = None, base_url: str = None, **kwargs):
        if not cls.models:
            cls.models = []
            if not api_key or AppConfig.disable_custom_api_key:
                api_key = AuthManager.load_api_key(cls)
            models = requests.get(
                "https://ollama.com/api/tags", timeout=kwargs.get("timeout", 15)
            ).json()["models"]
            if models:
                cls.live += 1
            cls.models = [model["name"] for model in models]
            if base_url is None:
                url = cls.get_local_base_url().replace("/v1", "/api/tags")
            else:
                url = base_url.replace("/v1", "/api/tags")
            try:
                models = requests.get(url, timeout=kwargs.get("timeout", 15)).json()[
                    "models"
                ]
            except requests.exceptions.RequestException as e:
                return cls.models
            if cls.live == 0 and models:
                cls.live += 1
            cls.local_models = [model["name"] for model in models]
            cls.models = cls.models.copy() + cls.local_models
            cls.default_model = next(iter(cls.models), None)
        return cls.models

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        api_key: str = None,
        base_url: str = None,
        **kwargs,
    ) -> AsyncResult:
        if not cls.models:
            cls.get_models(api_key=api_key, base_url=base_url)
        if model in cls.local_models:
            if base_url is None:
                base_url = cls.get_local_base_url()
        else:
            base_url = cls.backup_url
        async for chunk in super().create_async_generator(
            model, messages, api_key=api_key, base_url=base_url, **kwargs
        ):
            yield chunk
