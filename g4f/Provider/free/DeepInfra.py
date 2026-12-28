from __future__ import annotations

import asyncio
import requests

from ...requests.cdp import CDPSession
from ... import debug
from ..template import OpenaiTemplate
from ...typing import AsyncResult, Messages
from typing import Any, Optional


async def _get_turnstile_token_async(model: str) -> str:
    """
    Async Turnstile token retrieval using CDPSession with retries.
    Navigates to the DeepInfra model page, injects a fetch blocker,
    enters text, and polls for the Cloudflare Turnstile token.
    """

    async with CDPSession(headless=False, window="offscreen") as session:
        url = f"https://deepinfra.com/{model}"
        await session.navigate(url)

        get_status_js = "const [navEntry] = performance.getEntriesByType('navigation'); navEntry.responseStatus;"
        response_status = await session.evaluate_js(get_status_js)
        if response_status != 200:
            raise RuntimeError(f"Failed to load DeepInfra model page, status: {response_status}")

        # Inject completions request blocker
        fetch_blocker_js = """
        const origFetch = window.fetch;
        window.fetch = async function(...args) {
            let url = args[0];
            if (typeof url === 'string' && url.includes('/chat/completions')) {
                return new Response('{}', {status: 200});
            }
            return origFetch.apply(this, args);
        };
        """
        await session.evaluate_js(fetch_blocker_js)

        # Try to click "Accept" on cookies consent popup if present
        await session.click_button_by_text()

        # Click on an empty page area to give window focus — signals Cloudflare that
        # a real user is present, which speeds up Turnstile token generation significantly.
        await session.click(200, 400)

        # Wait for textarea readiness, then focus and input text
        debug.log("[DeepInfra] Waiting for active textarea...")
        text_entered = False
        for _ in range(80):  # Up to 40 seconds
            if not session.is_alive:
                debug.log("[DeepInfra] Browser session lost, aborting textarea wait.")
                break
            try:
                ready = await session.evaluate_js(
                    """
                (() => {
                    const ta = document.querySelector('textarea');
                    const ts = document.querySelector('[name=cf-turnstile-response]');
                    if (!ta) return 'no_textarea';
                    if (ta.disabled) return 'disabled';
                    if (!ts) return 'no_turnstile';
                    ta.click();
                    ta.focus();
                    ta.scrollIntoView({ block: 'center' });
                    return 'ready';
                })()
                """
                )

                if ready == "ready":
                    debug.log(
                        "[DeepInfra] Textarea and Turnstile found, focusing and entering text..."
                    )

                    # Retrieve textarea nodeId for native focusing
                    doc = await session.call("DOM.getDocument")
                    root_id = doc["root"]["nodeId"]
                    textarea = await session.call(
                        "DOM.querySelector", nodeId=root_id, selector="textarea"
                    )

                    # Native focus via CDP
                    await session.call("DOM.focus", nodeId=textarea["nodeId"])

                    # Enter text via native CDP command
                    import random

                    test_prompt = random.choice(
                        [
                            "Hello",
                            "Hi",
                            "Hey there",
                            "Testing",
                            "Ping",
                            "What's up?",
                            "Can you hear me?",
                        ]
                    )
                    await session.call("Input.insertText", text=test_prompt)

                    await asyncio.sleep(0.5)

                    await session.evaluate_js("Array.from(document.querySelectorAll('button')).find(el => el.textContent.trim() === 'Send message')?.click();");
                    break
            except (ConnectionError, RuntimeError) as e:
                debug.log(f"[DeepInfra] Error during textarea interaction: {e}")
                if not session.is_alive:
                    debug.log(f"[DeepInfra] Browser session lost during textarea wait: {e}")
                    break
            except Exception:
                pass
            await asyncio.sleep(0.5)

        # Poll page for Turnstile token
        debug.log("[DeepInfra] Waiting for Cloudflare Turnstile solve...")
        token_js = "document.querySelector('[name=cf-turnstile-response]') ? document.querySelector('[name=cf-turnstile-response]').value : ''"
        token = ""
        for i in range(60):  # Up to 30 seconds per attempt
            if not session.is_alive:
                debug.log("[DeepInfra] Browser session lost, aborting Turnstile token poll.")
                break
            try:
                token = await session.evaluate_js(token_js)
                if token:
                    debug.log(f"[DeepInfra] Token generated on check {i+1}!")
                    return str(token)
            except (ConnectionError, RuntimeError) as e:
                if not session.is_alive:
                    debug.log(f"[DeepInfra] Browser session lost during token poll: {e}")
                    break
            except Exception:
                pass
            await asyncio.sleep(0.5)

    return ""


async def get_turnstile_token_async(model: Optional[str] = None) -> str:
    """Obtain a Cloudflare Turnstile token for DeepInfra."""
    if not model:
        model = DeepInfra.default_model
    return await _get_turnstile_token_async(model)


class DeepInfra(OpenaiTemplate):
    url = "https://deepinfra.com"
    login_url = "https://deepinfra.com/dash/api_keys"
    base_url = "https://api.deepinfra.com/v1/openai"

    working = True
    active_by_default = True

    default_model = "zai-org/GLM-5.2"

    @classmethod
    async def get_quota(cls, **kwargs: Any) -> dict[str, Any]:
        return {}

    @classmethod
    def get_models(cls, **kwargs: Any) -> Any:
        if not cls.models:
            url = "https://api.deepinfra.com/models/featured"
            response = requests.get(url, timeout=kwargs.get("timeout", 15))
            models = response.json()

            cls.models = {  # type: ignore[assignment]  # model details keyed by id
                model["model_name"]: {"id": model["model_name"], **model}
                for model in models
                if model.get("type") == "text-generation"
                or model.get("reported_type") == "text-to-image"
            }
            cls.image_models = [
                model["model_name"]
                for model in models
                if model.get("reported_type") == "text-to-image"
            ]
            if cls.live == 0 and cls.models:
                cls.live += 1

        return cls.models

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        api_key: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        if not api_key or not cls.is_provider_api_key(api_key):
            api_key = None # Ensure no API key is sent for web-page requests
            # Generate a Turnstile token for each request (required without an API key)
            token = await get_turnstile_token_async(model)
            if token:
                if headers is None:
                    headers = {}
                headers["X-DeepInfra-Turnstile"] = token
            else:
                raise ValueError(
                    "Failed to obtain Turnstile token for DeepInfra request."
                )

        async for chunk in super().create_async_generator(
            model, messages, api_key=api_key, headers=headers, **kwargs
        ):
            yield chunk

    @classmethod
    def get_headers(
        cls, stream: bool, api_key: Optional[str] = None, headers: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        if not api_key or not cls.is_provider_api_key(api_key):
            if headers is None:
                headers = {}
            headers["X-DeepInfra-Source"] = "web-page"
            headers["Origin"] = "https://deepinfra.com"
            headers["Referer"] = "https://deepinfra.com/"
            api_key = None
        return super().get_headers(stream, api_key, headers)
