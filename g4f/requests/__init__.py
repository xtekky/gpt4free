from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from http.cookies import Morsel
from typing import Any, AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Optional
from urllib.parse import urlparse

try:
    from curl_cffi.requests import Session, Response as Response
    from .curl_cffi import StreamResponse as StreamResponse, StreamSession as StreamSession, FormData as FormData

    has_curl_cffi = True
except ImportError:
    from .aiohttp import StreamResponse as StreamResponse, StreamSession as StreamSession, FormData as FormData  # type: ignore[assignment]  # backend fallback

    class Response:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        pass

    has_curl_cffi = False
try:
    import webview

    has_webview = True
except ImportError:
    has_webview = False
try:
    from platformdirs import user_config_dir

    has_platformdirs = True
except ImportError:
    has_platformdirs = False
try:
    from .cdp import CDPSession

    has_cdp = True
except ImportError:
    has_cdp = False

from .cdp_browser import (
    CDPBrowser,
    CDPTab as CDPTab,
    CDPElement,
    CookieParam,
    _CdpShim as _cdp,
    get_cookie_params_from_dict as _get_cookie_params_from_dict_cdp,
)

Browser = CDPBrowser

from .. import debug
from .raise_for_status import raise_for_status as raise_for_status
from ..errors import MissingRequirementsError
from ..typing import Cookies
from ..cookies import BrowserConfig as BrowserConfig, get_cookies_dir
from .defaults import DEFAULT_HEADERS as DEFAULT_HEADERS, WEBVIEW_HAEDERS
from .aiohttp import get_shared_connector, close_shared_connectors

if not has_curl_cffi:

    class Session:  # type: ignore[no-redef]  # fallback when curl_cffi is missing
        def __init__(self, **kwargs: Any) -> None:
            raise MissingRequirementsError(
                'Install "curl_cffi" package | pip install -U curl_cffi'
            )


async def get_args_from_webview(url: str) -> dict[str, Any]:
    if not has_webview:
        raise MissingRequirementsError('Install "webview" package')
    window = webview.create_window("", url, hidden=True)
    await asyncio.sleep(2)
    body = None
    while body is None:
        try:
            await asyncio.sleep(1)
            body = window.dom.get_element("body:not(.no-js)")
        except Exception:
            ...
    headers = {
        **WEBVIEW_HAEDERS,
        "User-Agent": window.evaluate_js("this.navigator.userAgent"),
        "Accept-Language": window.evaluate_js("this.navigator.language"),
        "Referer": window.real_url,
    }
    raw_cookies: list[Any] = [list(*cookie.items()) for cookie in window.get_cookies()]
    cookies: dict[str, Any] = {name: cookie.value for name, cookie in raw_cookies}
    window.destroy()
    return {"headers": headers, "cookies": cookies}


def get_cookie_params_from_dict(
    cookies: Cookies, url: Optional[str] = None, domain: Optional[str] = None
) -> list[CookieParam]:
    return [
        CookieParam.from_json(
            {"name": key, "value": value, "url": url, "domain": domain}
        )
        for key, value in cookies.items()
    ]


async def clear_cookies_for_url(
    browser: Any, url: str, ignore_cookies: Optional[list[str]] = None
) -> None:
    host = urlparse(url).hostname
    if not host:
        raise ValueError(f"Bad url: {url}")

    if ignore_cookies is None:
        ignore_cookies = []
    tab = browser.main_tab  # any open tab is fine
    if tab is None:
        tab = await browser.get("about:blank")
    cookies = await browser.cookies.get_all()
    for c in cookies:
        dom = (c.get("domain", "") or "").lstrip(".")
        if dom and (host == dom or host.endswith("." + dom)):
            if c.get("name") in ignore_cookies:
                continue
            await tab.send(
                _cdp.network.delete_cookies(
                    name=c.get("name"),
                    domain=dom,
                    path=c.get("path"),
                )
            )


async def get_args_from_nodriver(
    url: str,
    proxy: Optional[str] = None,
    timeout: int = 120,
    wait_for: Optional[str] = None,
    callback: Optional[Callable[[Any], Awaitable[Any]]] = None,
    cookies: Optional[Cookies] = None,
    browser: Optional[Browser] = None,
    user_data_dir: str = "nodriver",
    browser_args: Optional[list[Any]] = None,
    clear_cookies_except: Optional[list[str]] = None,
) -> dict[str, Any]:
    if clear_cookies_except is None:
        clear_cookies_except = []
    if browser is None:
        browser, stop_browser = await get_nodriver(
            proxy=proxy,
            timeout=timeout,
            user_data_dir=user_data_dir,
            browser_args=browser_args,
        )
    else:

        async def stop_browser() -> None:
            pass
    try:
        if clear_cookies_except:
            debug.log(f"Clear Cookies for url: {url}")
            await clear_cookies_for_url(browser, url)
        debug.log(f"Open CDP browser with url: {url}")
        if cookies is None:
            cookies = {}
        else:
            domain = urlparse(url).netloc
            await browser.cookies.set_all(
                get_cookie_params_from_dict(cookies, url=url, domain=domain)
            )
        page = await browser.get(url)
    except:
        await stop_browser()
        raise
    try:
        user_agent = await page.evaluate(
            "window.navigator.userAgent", return_by_value=True
        )
        while not await page.evaluate("!!document.querySelector('body:not(.no-js)')"):
            await asyncio.sleep(1)
        if wait_for is not None:
            await page.wait_for(wait_for, timeout=timeout)
        if callback is not None:
            await callback(page)
        result = await asyncio.wait_for(
            page.send(_cdp.network.get_cookies([url])), timeout=timeout
        )
        for c in result.get("cookies", []):
            cookies[c["name"]] = c["value"]
        return {
            "impersonate": "chrome",
            "cookies": cookies,
            "headers": {
                **DEFAULT_HEADERS,
                "user-agent": user_agent,
                "referer": f"{url.rstrip('/')}/",
            },
            "proxy": proxy,
        }
    finally:
        await page.close()
        await stop_browser()

async def get_args_from_cdp(
    url: str,
    proxy: Optional[str] = None,
    timeout: int = 120,
    user_data_dir: str = "cdp",
    headless: Optional[bool] = None,
) -> dict[str, Any]:
    """Use the lightweight CDP client to get auth cookies and user-agent."""
    if not has_cdp:
        raise MissingRequirementsError("Missing CDP requirements")

    debug.log(f"Open CDP session with url: {url}")
    session = CDPSession(user_data_dir=user_data_dir, headless=headless)
    await session.start()

    try:
        await session.navigate(url)

        # Wait for Cloudflare/protection to pass
        for _ in range(timeout):
            title = await session.evaluate_js("document.title") or ""
            content = await session.evaluate_js("document.body.innerText") or ""

            if (
                "Just a moment" not in title
                and "Attention Required" not in title
                and "cf-browser-verification" not in content
            ):
                break
            await asyncio.sleep(1)

        cookies = await session.get_cookies()
        user_agent = await session.get_user_agent()

        return {
            "impersonate": "chrome",
            "cookies": cookies,
            "headers": {
                **DEFAULT_HEADERS,
                "user-agent": user_agent,
                "referer": f"{url.rstrip('/')}/",
            },
            "proxy": proxy,
        }
    finally:
        await session.close()


def merge_cookies(cookies: Optional[Cookies], response: Any) -> Cookies:
    if cookies is None:
        cookies = {}
    if hasattr(response.cookies, "jar"):
        for cookie in response.cookies.jar:
            cookies[cookie.name] = cookie.value
    else:
        for key, value in response.cookies.items():
            cookies[key] = value
    return cookies



# CDP browser pool — each CDPBrowser opens tabs on the shared Chrome process.
# Multiple providers can open tabs in parallel without any lock.
_shared_cdp_browsers: dict[str, tuple[Any, ...]] = {}  # user_data_dir -> (CDPBrowser, refcount)
_shared_cdp_lock = asyncio.Lock()

def _make_cdp_on_stop(
    user_data_dir: str, browser: Any
) -> Callable[[], Coroutine[Any, Any, None]]:
    """Create an on_stop callback that releases one shared CDP browser ref.

    Each callback releases exactly once — a double stop must not steal
    another holder's reference. When the last holder stops, the wrapper's
    tabs are closed: several providers only call stop_browser() and never
    close their page, and an unclosed tab keeps the CDPSession refcount
    above zero so the idle timer (G4F_BROWSER_IDLE_TIMEOUT) never starts
    and the Chrome window stays open forever (#3604).
    """
    stopped = False

    async def on_stop() -> None:
        nonlocal stopped
        if stopped:
            return
        stopped = True
        last_browser = None
        async with _shared_cdp_lock:
            current = _shared_cdp_browsers.get(user_data_dir)
            if current is not None and current[0] is browser:
                refcount = current[1] - 1
                if refcount <= 0:
                    del _shared_cdp_browsers[user_data_dir]
                    last_browser = browser
                    debug.log(f"CDP: Released last browser ref for {user_data_dir}")
                else:
                    _shared_cdp_browsers[user_data_dir] = (browser, refcount)
                    debug.log(f"CDP: Released browser ref (#{refcount} remaining for {user_data_dir})")
        if last_browser is not None:
            # Outside the lock: closing tabs releases their CDPSession
            # references, which schedules the idle shutdown.
            await last_browser.stop()

    return on_stop

def set_browser_executable_path(browser_executable_path: str) -> None:
    BrowserConfig.executable_path = browser_executable_path

async def get_nodriver(
    proxy: Optional[str] = None,
    user_data_dir: str = "nodriver",
    browser_executable_path: Optional[str] = None,
    browser_args: Optional[list[Any]] = None,
    **kwargs: Any,
) -> tuple[Any, ...]:
    """Return a CDPBrowser wrapper that emulates the nodriver Browser API.

    Multiple callers share the same CDPBrowser per user_data_dir, but each
    ``browser.get(url)`` call opens an independent tab — so tabs run in
    parallel without serialising on a lock.
    """
    if not has_cdp:
        raise MissingRequirementsError(
            'Chrome/Chromium/Edge executable not found. Install Google Chrome.'
        )

    if browser_executable_path:
        set_browser_executable_path(browser_executable_path)

    ud_key = str(user_data_dir) if user_data_dir else "default"

    async with _shared_cdp_lock:
        if ud_key in _shared_cdp_browsers:
            browser, refcount = _shared_cdp_browsers[ud_key]
            # A login asks for a visible window (headless=False): tabs opened
            # from now on must not stay headless just because the shared
            # wrapper was first created for a headless request.
            if kwargs.get("headless") is False and browser.headless is not False:
                browser.headless = False
            refcount += 1
            _shared_cdp_browsers[ud_key] = (browser, refcount)
            debug.log(f"CDP: Acquired shared browser (#{refcount} active for {ud_key})")
            return browser, _make_cdp_on_stop(ud_key, browser)

        # No shared browser yet — create one under the lock so concurrent
        # first callers share it instead of overwriting each other's
        # wrapper (and refcount). Creation is cheap; tabs open later.
        headless = kwargs.get("headless", BrowserConfig.headless if BrowserConfig.headless is not None else True)
        browser = CDPBrowser(
            headless=headless, proxy=proxy, user_data_dir=user_data_dir,
            browser_args=browser_args,
        )
        _shared_cdp_browsers[ud_key] = (browser, 1)
    debug.log(f"CDP: Started shared browser for {ud_key} (#1 active)")

    on_stop = _make_cdp_on_stop(ud_key, browser)
    BrowserConfig.stop_browser = on_stop  # type: ignore[method-assign]  # per-browser cleanup hook
    return browser, on_stop

@asynccontextmanager
async def get_nodriver_session(**kwargs: Any) -> AsyncIterator[Any]:
    browser, stop_browser = await get_nodriver(**kwargs)
    try:
        yield browser
    finally:
        await stop_browser()



async def sse_stream(iter_lines: Any) -> AsyncIterator[dict[str, Any]]:
    if hasattr(iter_lines, "content"):
        iter_lines = iter_lines.content
    elif hasattr(iter_lines, "iter_lines"):
        iter_lines = iter_lines.iter_lines()
    async for line in iter_lines:
        if line.startswith(b"data:"):
            rest = line[5:].strip()
            if not rest:
                continue
            if rest.startswith(b"[DONE]"):
                break
            try:
                yield json.loads(rest)
            except json.JSONDecodeError:
                raise ValueError(f"Invalid JSON data: {rest!r}")


async def iter_lines(iter_response: AsyncIterator[bytes], delimiter: Optional[bytes] = None) -> AsyncIterator[Any]:
    """
    iterate streaming content line by line, separated by ``\\n``.

    Copied from: https://requests.readthedocs.io/en/latest/_modules/requests/models/
    which is under the License: Apache 2.0
    """
    pending = None

    async for chunk in iter_response:
        if pending is not None:
            chunk = pending + chunk
        lines = chunk.split(delimiter) if delimiter else chunk.splitlines()
        pending = (
            lines.pop()
            if lines and lines[-1] and chunk and lines[-1][-1] == chunk[-1]
            else None
        )

        for line in lines:
            yield line

    if pending is not None:
        yield pending
