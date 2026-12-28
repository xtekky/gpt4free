from __future__ import annotations

import asyncio
import re
import json
import requests
import os
from typing import Any, Optional, cast
from pathlib import Path

from ..template import OpenaiTemplate
from ...requests import StreamSession, raise_for_status
from ...requests.login_lock import browser_login
from ...cookies import get_cookies, get_cookies_dir, set_cookies
from ...typing import AsyncResult, Messages
from ...config import AppConfig
from ...errors import MissingAuthError
from ...tools.auth import AuthManager
from ... import debug


# Plan named on ollama.com/settings ("Free", "Pro", "Max", ...), or null.
OLLAMA_PLAN_JS = r"""
(() => {
    const text = document.body ? document.body.innerText : "";
    const match = text.match(/\b(free|pro|max|turbo|team|business|enterprise)\s+plan\b/i)
        || text.match(/\bplan\b[\s:]*\b(free|pro|max|turbo|team|business|enterprise)\b/i);
    return match ? match[1] : null;
})()
"""

# Click "Create API key" on ollama.com/settings/keys, name the key, confirm,
# and return the key the page shows once: {key} or {error}.
OLLAMA_CREATE_KEY_JS = r"""
(async () => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const visible = (el) => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
    const tokens = () => new Set([...document.querySelectorAll("input, textarea, code, pre, span, div, p")]
        .filter(visible)
        .map((el) => (el.value !== undefined ? el.value : (el.children.length ? "" : el.textContent)) || "")
        .map((t) => t.trim())
        .filter((t) => /^[A-Za-z0-9][A-Za-z0-9._-]{31,}$/.test(t)));
    const buttons = (re) => [...document.querySelectorAll("button, a, [role=button], input[type=submit]")]
        .filter((el) => visible(el) && re.test((el.textContent || el.value || "").trim()));
    const before = tokens();
    const opener = buttons(/^(\+\s*)?(add|create|new|generate)( an?)?( new)?( api)? key$/i)[0];
    if (!opener) return { error: "no create-key button" };
    opener.click();
    await sleep(1500);
    const name = [...document.querySelectorAll("input[type=text], input:not([type])")]
        .find((el) => visible(el) && !el.value);
    if (name) {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
        setter.call(name, "g4f");
        name.dispatchEvent(new Event("input", { bubbles: true }));
        name.dispatchEvent(new Event("change", { bubbles: true }));
    }
    // The confirm button of the dialog is rendered after the opener.
    const confirm = buttons(/^(add|create|generate|save)( an?)?( new)?( api)?( key)?$/i)
        .filter((el) => el !== opener).pop();
    if (confirm) confirm.click();
    for (let i = 0; i < 30; i++) {
        await sleep(500);
        for (const t of tokens()) if (!before.has(t)) return { key: t };
    }
    return { error: "no new key shown" };
})()
"""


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
    @browser_login
    async def login(cls, proxy: Optional[str] = None, timeout: int = 300) -> dict[str, Any]:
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
                if await cls._signed_in(page):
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
                    # The file is only read at startup: update the live
                    # cookie cache too, so get_quota sees the session now.
                    set_cookies("ollama.com", {c["name"]: c["value"] for c in entries})
                    debug.log("Ollama: login captured via CDP")
                    result = {"success": True, "message": "Login successful"}
                    try:
                        api_key = await cls._create_api_key(page)
                    except Exception as e:
                        api_key = None
                        debug.error(f"Ollama: could not create an API key: {e}")
                    if api_key:
                        result["api_key"] = api_key
                        result["message"] = "Login successful, API key created"
                    return result
                if time.time() > deadline:
                    raise MissingAuthError(
                        "Ollama: login was not completed in the browser "
                        "window in time"
                    )
                await asyncio.sleep(2)
        finally:
            await stop_browser()

    @classmethod
    def _api_key_file(cls) -> Path:
        return Path(get_cookies_dir()) / "ollama.api_key"

    @classmethod
    def load_stored_api_key(cls) -> Optional[str]:
        """API key created by :meth:`login` (used by AuthManager)."""
        try:
            return cls._api_key_file().read_text(encoding="utf-8").strip() or None
        except OSError:
            return None

    @classmethod
    async def _create_api_key(cls, page: Any) -> Optional[str]:
        """Create an ollama.com API key in the signed-in browser tab.

        Only for accounts with a plan: the plan named on ollama.com/settings
        must not be "Free". ollama.com has no API for this, so the
        settings/keys page is driven like a user would, and the key it
        shows once is read from the page. Returns None when that fails.
        """
        if cls.load_stored_api_key():
            return cls.load_stored_api_key()
        await page.get("https://ollama.com/settings")
        await asyncio.sleep(2)
        plan = await page.evaluate(OLLAMA_PLAN_JS, return_by_value=True)
        debug.log(f"Ollama: plan {plan!r}")
        if not plan or str(plan).lower() == "free":
            return None
        await page.get("https://ollama.com/settings/keys")
        await asyncio.sleep(2)
        result = await page.evaluate(
            OLLAMA_CREATE_KEY_JS, return_by_value=True, await_promise=True
        )
        if hasattr(result, "value"):
            result = result.value
        if not isinstance(result, dict) or not result.get("key"):
            debug.log(f"Ollama: API key not created: {result!r}")
            return None
        api_key = result["key"]
        path = cls._api_key_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(api_key, encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
        debug.log("Ollama: API key created")
        return str(api_key)

    @staticmethod
    async def _signed_in(page: Any) -> bool:
        """True once ollama.com/settings opens without a redirect to sign-in.

        Independent of the session cookie's name, which changed with the
        move of ollama.com's sign-in to WorkOS.
        """
        try:
            return bool(await page.evaluate(
                "location.hostname === 'ollama.com' && "
                "fetch('/settings', {redirect: 'manual', credentials: 'include'})"
                ".then(r => r.ok && r.type !== 'opaqueredirect').catch(() => false)",
                return_by_value=True,
                await_promise=True,
            ))
        except Exception:
            return False

    @classmethod
    async def get_quota(  # type: ignore[override]  # None: no signed-in session
        cls, api_key: Optional[str] = None, **kwargs: Any
    ) -> Optional[dict[str, Any]]:
        session_cookies = get_cookies("ollama.com", cache_result=False)
        # Only a signed-in session counts ("__Secure-session" before,
        # "wos-session" since WorkOS), not e.g. the anonymous "aid" cookie.
        if not any("session" in name.lower() for name in session_cookies or {}):
            return await super().get_quota(api_key=api_key, reasoning_effort=cls.default_reasoning_effort)
        quota = {}
        try:
            async with StreamSession() as session:
                async with session.get(
                    "https://ollama.com/settings",
                    cookies=session_cookies,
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
    def get_models(cls, api_key: Optional[str] = None, base_url: Optional[str] = None, **kwargs: Any) -> list[str]:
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
                return cast("list[str]", cls.models)
            if cls.live == 0 and models:
                cls.live += 1
            cls.local_models = [model["name"] for model in models]
            cls.models = cls.models.copy() + cls.local_models
            cls.default_model = next(iter(cls.models), None)
        return cast("list[str]", cls.models)

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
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
