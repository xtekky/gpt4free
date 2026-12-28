from __future__ import annotations
from typing import Any

"""
Aliyun Captcha V3 solver for the GLM (z.ai) provider.

Faithful Python port of the TypeScript reference implementation
``providers/glm/captcha-solver.ts``.

Loads the AliyunCaptcha.js SDK into a headless Chromium page with stealth
mitigations, then calls ``startTracelessVerification()`` to obtain a
``captcha_verify_param``. Tokens are cached for 45 seconds and the browser
instance is reused across solves.

The gpt4free stack standardises on ``zendriver`` (aliased as ``nodriver``) for
all browser automation, so this module uses the same CDP-based driver via
``get_nodriver`` instead of pulling in Playwright as an extra dependency.
Request interception is performed with the CDP ``Fetch`` domain, which is the
CDP equivalent of Playwright's ``page.route()`` used by the TS reference.
"""

import asyncio
import inspect
import base64
import json
import time
from pathlib import Path
from typing import Optional

from ... import debug

from ...requests import get_nodriver_session
from ...requests.cdp_browser import cdp


# z.ai Aliyun Captcha config (from window.AliyunCaptchaConfig on the page)
CAPTCHA_CONFIG = {
    "region": "sgp",
    "prefix": "no8xfe",
    "sceneId": "didk33e0",
}

# Bundled copy of the Aliyun captcha SDK — embedded directly in the page HTML,
# exactly like the TS reference (NOT loaded from alicdn via <script src>).
_BUNDLED_SDK_PATH = Path(__file__).parent / "AliyunCaptcha.js.txt"

TOKEN_TTL_S = 45  # captcha_verify_param is cached for 45 seconds
SOLVE_RETRIES = 3
SOLVE_TIMEOUT_MS = 40_000  # hard cap for a single solve attempt
SDK_LOAD_TIMEOUT_MS = 20_000

# The live frontend (popupCaptcha-*.js in prod-fe-1.2.x) loads the Aliyun
# Captcha SDK from this CDN URL — the bundled AliyunCaptcha.js.txt copy is
# outdated and its traceless verification is rejected (verifyCode F001).
ALIYUN_SDK_URL = "https://o.alicdn.com/captcha-frontend/aliyunCaptcha/AliyunCaptcha.js"

LAUNCH_ARGS = [
    "--no-sandbox",
    "--disable-blink-features=AutomationControlled",
    "--disable-features=ChromeWhatsNewUI",
    "--no-first-run",
    "--no-default-browser-check",
]

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36"
)

# In-process cache for the solved captcha token.
_cached_token: dict[str, Any] = {"verify_param": None, "expires_at": 0.0}
# Serialises concurrent solves so we never launch more than one browser solve
# at the same time for the same process.
_solve_lock: Optional[asyncio.Lock] = None

def _get_solve_lock() -> asyncio.Lock:
    """Return a process-wide solve lock, creating it lazily."""
    global _solve_lock
    if _solve_lock is None:
        _solve_lock = asyncio.Lock()
    return _solve_lock

def _load_bundled_sdk() -> str:
    """Return the bundled Aliyun captcha SDK source (fallback only)."""
    return _BUNDLED_SDK_PATH.read_text(encoding="utf-8")


def _build_page_html() -> str:
    """Build the minimal HTML page that hosts the Aliyun captcha SDK.

    Loads the live SDK from the Aliyun CDN, exactly like the current
    chat.z.ai frontend (popupCaptcha bundle). The bundled copy is kept
    only as a fallback if the CDN copy fails to load.
    """
    return f"""<!DOCTYPE html><html><head></head><body>
<div id="captcha-element"></div>
<button id="captcha-button"></button>
<script src="{ALIYUN_SDK_URL}"></script>
</body></html>"""


async def _intercept_and_fulfill(page: Any, page_url: str, html: str) -> None:
    """Intercept navigation to ``page_url`` and serve ``html`` for the document.

    Uses the CDP ``Fetch`` domain. Only the top-level document request is
    fulfilled; every other request is allowed to continue to the network.

    This is the CDP equivalent of Playwright's ``page.route()`` used by the
    TS reference.
    """
    await page.send(
        cdp.fetch.enable(
            patterns=[
                cdp.fetch.RequestPattern(
                    request_stage=cdp.fetch.RequestStage.REQUEST,
                )
            ],
        )
    )

    async def on_request_paused(event: Any, page: Any = None) -> None:
        request = event.request
        url = request.url
        # Only fulfil the top-level document navigation to chat.z.ai.
        is_document = url == page_url or url == page_url.rstrip("/")
        resource_type = getattr(event, "resource_type", None) or getattr(
            event, "resourceType", None
        )
        if is_document and resource_type == cdp.network.ResourceType.DOCUMENT:
            await page.send(
                cdp.fetch.fulfill_request(
                    request_id=event.request_id,
                    response_code=200,
                    response_headers=[
                        cdp.fetch.HeaderEntry(
                            name="Content-Type", value="text/html; charset=utf-8"
                        ),
                    ],
                    body=base64.b64encode(html.encode("utf-8")).decode("ascii"),
                )
            )
        else:
            await page.send(cdp.fetch.continue_request(request_id=event.request_id))

    def on_request_paused_safe(event: Any, page: Any = None) -> Any:
        # Never let handler errors strand a paused request — a request left in
        # "paused" state blocks navigation forever (Page.navigate timeout).
        try:
            result = on_request_paused(event, page=page)
            if inspect.iscoroutine(result):
                return result
        except Exception as err:
            debug.error(f"GLM captcha: request handler error: {err}")
            request_id = getattr(event, "request_id", None) or getattr(
                event, "requestId", None
            )
            if request_id and page is not None:
                try:
                    return page.send(
                        cdp.fetch.continue_request(request_id=request_id)
                    )
                except Exception:
                    pass
            return None

    page.add_handler(cdp.fetch.RequestPaused, on_request_paused_safe)


async def _solve_once() -> str:
    """Solve the captcha once and return the captcha_verify_param string.

    Mirrors ``solveInBrowser()`` from the TS reference.
    """
    # headless=False: forces a real Chrome/Chromium window — headless mode
    # would auto-start Lightpanda, which cannot run the Aliyun captcha
    # (no Fetch interception / traceless verification support). Same
    # pattern as the other providers that need a real browser.
    async with get_nodriver_session(
        user_data_dir="glm-captcha",
        browser_args=LAUNCH_ARGS,
        headless=False,
        window="offscreen",
    ) as browser:
        page_url = "https://chat.z.ai/"
        html = _build_page_html()

        # Open a new tab for this solve.
        tab = await browser.get("about:blank")

        # Install the Fetch interceptor before navigating so we catch the
        # initial document request.
        await _intercept_and_fulfill(tab, page_url, html)
        debug.info("Intercept and fulfill setup complete")
        # Navigate to the intercepted page.
        await tab.get(page_url)
        debug.info("Navigated to page URL")

        # Set the captcha config the same way the z.ai bundle does.
        await tab.evaluate(
            f"window.AliyunCaptchaConfig = {{region: {CAPTCHA_CONFIG['region']!r}, "
            f"prefix: {CAPTCHA_CONFIG['prefix']!r}}};",
            await_promise=False,
        )
        debug.info("Captcha config set on page")

        # Wait for the SDK to expose initAliyunCaptcha.
        # The SDK is embedded directly in the HTML, so it should be available
        # immediately after the page loads.
        waited = 0
        while True:
            ready = await tab.evaluate(
                "typeof window.initAliyunCaptcha === 'function'",
                await_promise=False,
            )
            if ready:
                debug.info("Aliyun captcha SDK is ready")
                break
            debug.info("Waiting for Aliyun captcha SDK to be ready...")
            if waited >= SDK_LOAD_TIMEOUT_MS:
                raise TimeoutError("Aliyun captcha SDK failed to load")
            await asyncio.sleep(0.5)
            waited += 500

        # Solve the captcha. Fire-and-forget: store the outcome on
        # window.__glmCaptcha and poll it — a single await_promise
        # evaluate would hit the CDP call timeout (30s) before the SDK's
        # own 40s timeout. Like the current frontend, trigger the popup
        # by clicking the button (startTracelessVerification() alone is
        # rejected with verifyCode F001 by the live SDK).
        cfg = CAPTCHA_CONFIG
        start_js = f"""
        window.__glmCaptcha = {{state: 'pending'}};
        window.initAliyunCaptcha({{
            SceneId: {cfg['sceneId']!r},
            mode: 'popup',
            region: {cfg['region']!r},
            prefix: {cfg['prefix']!r},
            language: 'en',
            element: '#captcha-element',
            button: '#captcha-button',
            captchaLogoImg: '',
            showErrorTip: false,
            timeout: 10000,
            delayBeforeSuccess: false,
            success: (param) => {{ window.__glmCaptcha = {{state: 'ok', param}}; }},
            fail: (err) => {{ window.__glmCaptcha = {{state: 'fail', error: JSON.stringify(err)}}; }},
            onError: (err) => {{ window.__glmCaptcha = {{state: 'error', error: JSON.stringify(err)}}; }},
            getInstance: (inst) => {{
                window.__glmCaptcha.instance = 'got';
                setTimeout(() => document.getElementById('captcha-button').click(), 300);
            }}
        }});
        'started'"""
        await tab.evaluate(start_js, await_promise=False)

        deadline = time.monotonic() + SOLVE_TIMEOUT_MS / 1000
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            state = await tab.evaluate(
                "JSON.stringify(window.__glmCaptcha || null)",
                await_promise=False,
            )
            if not state:
                continue
            try:
                result = json.loads(state) if isinstance(state, str) else state
            except (ValueError, TypeError):
                continue
            if not isinstance(result, dict):
                continue
            if result.get("state") == "ok":
                param = result.get("param")
                if not isinstance(param, str) or not param:
                    raise RuntimeError(f"Captcha solver returned an invalid token: {param!r}")
                debug.log("GLM captcha solved successfully")
                return param
            if result.get("state") in ("fail", "error"):
                raise RuntimeError(
                    f"Aliyun captcha {result['state']}: {result.get('error')}"
                )
        raise TimeoutError("Aliyun captcha solve timed out")


async def _solve_with_retry() -> str:
    """Solve the captcha with retry, matching SOLVE_RETRIES attempts."""
    last_err: Optional[Exception] = None
    for attempt in range(1, SOLVE_RETRIES + 1):
        try:
            debug.log(f"GLM captcha: solve attempt {attempt}/{SOLVE_RETRIES}")
            return await _solve_once()
        except Exception as err:
            last_err = err
            debug.log(f"GLM captcha: attempt {attempt} failed: {err}")
            if attempt < SOLVE_RETRIES:
                await asyncio.sleep(1)
    raise TimeoutError(
        f"GLM captcha solving failed after {SOLVE_RETRIES} attempts: {last_err}"
    ) from last_err


async def get_captcha_verify_param() -> str:
    """Return a fresh ``captcha_verify_param`` for the GLM API.

    A valid token is cached for ``TOKEN_TTL_S`` seconds (45s). Concurrent
    callers share a single solve to avoid spawning multiple browsers.
    """
    if _cached_token["verify_param"] and _cached_token["expires_at"] > time.time():
        return str(_cached_token["verify_param"])

    async with _get_solve_lock():
        # Re-check inside the lock — another coroutine may have just solved it.
        if _cached_token["verify_param"] and _cached_token["expires_at"] > time.time():
            return str(_cached_token["verify_param"])
        verify_param = await _solve_with_retry()
        _cached_token["verify_param"] = verify_param
        _cached_token["expires_at"] = time.time() + TOKEN_TTL_S
        return verify_param


def invalidate_captcha_token() -> None:
    """Force-invalidate the cached token.

    Call this after a 403 / FRONTEND_CAPTCHA error so the next request resolves
    a fresh token instead of reusing a rejected one.
    """
    _cached_token["verify_param"] = None
    _cached_token["expires_at"] = 0.0


def is_available() -> bool:
    """Whether the captcha solver can run (requires a real Chrome/Chromium).

    Lightpanda cannot run the Aliyun captcha, so a Chrome executable (or a
    configured CDP endpoint / browser-extension / WebView relay) is required.
    """
    import os

    if os.environ.get("G4F_BROWSER_PORT"):
        return True
    from ...cookies import BrowserConfig

    if getattr(BrowserConfig, "browser_mode", None) in ("extension", "webview"):
        return True
    try:
        from ...requests.cdp import find_chrome_path

        return find_chrome_path() is not None
    except Exception:
        return True
