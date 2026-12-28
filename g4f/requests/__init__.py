"""HTTP/browser request helpers.

The heavy backends (curl_cffi, the CDP browser stack and everything it
pulls in, webview, platformdirs) are loaded lazily on first attribute
access (PEP 562). Importing this package -- which every provider does
transitively, e.g. via ``g4f.requests.raise_for_status`` -- must stay
cheap: it used to drag in curl_cffi, the MCP server, pydantic and
``requests`` before user code ran. Public names and the
missing-dependency fallbacks are unchanged; they resolve on demand and
are cached in the module namespace, so ``mock.patch`` on them behaves
as before.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from importlib import import_module
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Optional
from urllib.parse import urlparse

from .. import debug
from ..errors import MissingRequirementsError
from .cleanup import await_cleanup
# Eager, unlike the names below: this leaf module is cheap, and the
# package attribute must be the function -- if it were lazy, importing
# the ``raise_for_status`` submodule (which base_provider does) would
# leave the module itself bound to this name and
# ``from g4f.requests import raise_for_status`` would get the module.
from .raise_for_status import raise_for_status as raise_for_status
from ..typing import Cookies

if TYPE_CHECKING:
    import webview as webview
    from curl_cffi.requests import Response as Response
    from curl_cffi.requests import Session as Session
    from platformdirs import user_config_dir as user_config_dir

    from ..cookies import BrowserConfig as BrowserConfig
    from ..cookies import get_cookies_dir as get_cookies_dir
    from .aiohttp import close_shared_connectors as close_shared_connectors
    from .aiohttp import get_shared_connector as get_shared_connector
    from .cdp import CDPSession as CDPSession
    from .cdp_browser import CDPBrowser as CDPBrowser
    from .cdp_browser import CDPElement as CDPElement
    from .cdp_browser import CDPTab as CDPTab
    from .cdp_browser import CookieParam as CookieParam
    from .cdp_browser import _CdpShim as _cdp
    from .cdp_browser import get_cookie_params_from_dict as _get_cookie_params_from_dict_cdp
    from .curl_cffi import FormData as FormData
    from .curl_cffi import StreamResponse as StreamResponse
    from .curl_cffi import StreamSession as StreamSession
    from .defaults import DEFAULT_HEADERS as DEFAULT_HEADERS
    from .defaults import WEBVIEW_HAEDERS as WEBVIEW_HAEDERS

    Browser = CDPBrowser
    has_cdp: bool
    has_curl_cffi: bool
    has_platformdirs: bool
    has_webview: bool

__all__ = [
    "Browser",
    "BrowserConfig",
    "CDPBrowser",
    "CDPElement",
    "CDPSession",
    "CDPTab",
    "CookieParam",
    "DEFAULT_HEADERS",
    "FormData",
    "Response",
    "Session",
    "StreamResponse",
    "StreamSession",
    "WEBVIEW_HAEDERS",
    "clear_cookies_for_url",
    "close_shared_connectors",
    "get_args_from_cdp",
    "get_args_from_nodriver",
    "get_args_from_webview",
    "get_cookie_params_from_dict",
    "get_cookies_dir",
    "get_nodriver",
    "get_nodriver_session",
    "get_shared_connector",
    "has_cdp",
    "has_curl_cffi",
    "has_platformdirs",
    "has_webview",
    "iter_lines",
    "merge_cookies",
    "raise_for_status",
    "set_browser_executable_path",
    "sse_stream",
    "user_config_dir",
    "webview",
]

# name -> (module, attribute) resolved with import_module on first access.
_SIMPLE_LAZY: dict[str, tuple[str, str]] = {
    "Browser": (".cdp_browser", "CDPBrowser"),
    "BrowserConfig": ("..cookies", "BrowserConfig"),
    "CDPBrowser": (".cdp_browser", "CDPBrowser"),
    "CDPElement": (".cdp_browser", "CDPElement"),
    "CDPTab": (".cdp_browser", "CDPTab"),
    "CookieParam": (".cdp_browser", "CookieParam"),
    "DEFAULT_HEADERS": (".defaults", "DEFAULT_HEADERS"),
    "WEBVIEW_HAEDERS": (".defaults", "WEBVIEW_HAEDERS"),
    "_cdp": (".cdp_browser", "_CdpShim"),
    "_get_cookie_params_from_dict_cdp": (".cdp_browser", "get_cookie_params_from_dict"),
    "close_shared_connectors": (".aiohttp", "close_shared_connectors"),
    "get_cookies_dir": ("..cookies", "get_cookies_dir"),
    "get_shared_connector": (".aiohttp", "get_shared_connector"),
}

# Names provided by the curl_cffi backend, or by the aiohttp fallback
# when curl_cffi is not installed.
_BACKEND_LAZY = frozenset(
    {"FormData", "Response", "Session", "StreamResponse", "StreamSession", "has_curl_cffi"}
)

# name -> (module, attribute or None for the module itself, has_* flag).
# A missing optional dependency makes the flag False and the value name
# raise AttributeError, exactly as the old eager try/except imports did.
_OPTIONAL_LAZY: dict[str, tuple[str, Optional[str], str]] = {
    "CDPSession": (".cdp", "CDPSession", "has_cdp"),
    "has_cdp": (".cdp", "CDPSession", "has_cdp"),
    "has_platformdirs": ("platformdirs", "user_config_dir", "has_platformdirs"),
    "has_webview": ("webview", None, "has_webview"),
    "user_config_dir": ("platformdirs", "user_config_dir", "has_platformdirs"),
    "webview": ("webview", None, "has_webview"),
}


def _load_backend() -> dict[str, Any]:
    try:
        curl_requests = import_module("curl_cffi.requests")
        curl_backend = import_module(".curl_cffi", __package__)
    except ImportError:
        aiohttp_backend = import_module(".aiohttp", __package__)

        class Response:  # fallback when curl_cffi is missing
            pass

        class Session:  # fallback when curl_cffi is missing
            def __init__(self, **kwargs: Any) -> None:
                raise MissingRequirementsError(
                    'Install "curl_cffi" package | pip install -U curl_cffi'
                )

        return {
            "FormData": aiohttp_backend.FormData,
            "Response": Response,
            "Session": Session,
            "StreamResponse": aiohttp_backend.StreamResponse,
            "StreamSession": aiohttp_backend.StreamSession,
            "has_curl_cffi": False,
        }
    return {
        "FormData": curl_backend.FormData,
        "Response": curl_requests.Response,
        "Session": curl_requests.Session,
        "StreamResponse": curl_backend.StreamResponse,
        "StreamSession": curl_backend.StreamSession,
        "has_curl_cffi": True,
    }


def _load_optional(name: str) -> Any:
    module_name, attribute, flag = _OPTIONAL_LAZY[name]
    try:
        module = import_module(module_name, __package__)
        value = module if attribute is None else getattr(module, attribute)
    except ImportError:
        globals()[flag] = False
        if name == flag:
            return False
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    globals()[flag] = True
    if attribute is not None:
        globals()[attribute] = value
    else:
        globals()[name] = value
    return True if name == flag else value


def __getattr__(name: str) -> Any:
    if name in _SIMPLE_LAZY:
        module_name, attribute = _SIMPLE_LAZY[name]
        value = getattr(import_module(module_name, __package__), attribute)
    elif name in _BACKEND_LAZY:
        loaded = _load_backend()
        globals().update(loaded)
        return loaded[name]
    elif name in _OPTIONAL_LAZY:
        return _load_optional(name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(
        set(globals()) | set(_SIMPLE_LAZY) | set(_BACKEND_LAZY) | set(_OPTIONAL_LAZY)
    )


def _resolve(name: str) -> Any:
    """Resolve a lazy name from inside this module.

    A value already in the module namespace wins, so a ``mock.patch``
    replacement is honoured instead of triggering the real load.
    """
    if name in globals():
        return globals()[name]
    return __getattr__(name)


async def get_args_from_webview(url: str) -> dict[str, Any]:
    if not _resolve("has_webview"):
        raise MissingRequirementsError('Install "webview" package')
    window = _resolve("webview").create_window("", url, hidden=True)
    await asyncio.sleep(2)
    body = None
    deadline = time.monotonic() + 120
    while body is None:
        if time.monotonic() > deadline:
            window.destroy()
            raise TimeoutError(f"{url} was not ready after 120 seconds")
        try:
            await asyncio.sleep(1)
            body = window.dom.get_element("body:not(.no-js)")
        except Exception:
            ...
    headers = {
        **_resolve("WEBVIEW_HAEDERS"),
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
        _resolve("CookieParam").from_json(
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
                _resolve("_cdp").network.delete_cookies(
                    name=c.get("name"),
                    # With its leading dot, or cookies of a whole domain stay.
                    domain=c.get("domain"),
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
            await clear_cookies_for_url(browser, url, clear_cookies_except)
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
        # Shielded: cancelling the caller (client disconnect) must not
        # interrupt releasing the shared-browser reference (#3604).
        await await_cleanup(stop_browser())
        raise
    try:
        user_agent = await page.evaluate(
            "window.navigator.userAgent", return_by_value=True
        )
        deadline = time.monotonic() + timeout
        while not await page.evaluate("!!document.querySelector('body:not(.no-js)')"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{url} was not ready after {timeout} seconds")
            await asyncio.sleep(1)
        if wait_for is not None:
            await page.wait_for(wait_for, timeout=timeout)
        if callback is not None:
            await callback(page)
        result = await asyncio.wait_for(
            page.send(_resolve("_cdp").network.get_cookies([url])), timeout=timeout
        )
        for c in result.get("cookies", []):
            cookies[c["name"]] = c["value"]
        return {
            "impersonate": "chrome",
            "cookies": cookies,
            "headers": {
                **_resolve("DEFAULT_HEADERS"),
                "user-agent": user_agent,
                "referer": f"{url.rstrip('/')}/",
            },
            "proxy": proxy,
        }
    finally:
        # Shielded, and stop_browser runs even if closing the page fails
        # or the caller is cancelled mid-close: otherwise the shared
        # refcount leaks and the idle timer never starts (#3604).
        try:
            await await_cleanup(page.close())
        finally:
            await await_cleanup(stop_browser())

async def get_args_from_cdp(
    url: str,
    proxy: Optional[str] = None,
    timeout: int = 120,
    user_data_dir: str = "cdp",
    headless: Optional[bool] = None,
) -> dict[str, Any]:
    """Use the lightweight CDP client to get auth cookies and user-agent."""
    if not _resolve("has_cdp"):
        raise MissingRequirementsError("Missing CDP requirements")

    debug.log(f"Open CDP session with url: {url}")
    session = _resolve("CDPSession")(user_data_dir=user_data_dir, headless=headless)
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
                **_resolve("DEFAULT_HEADERS"),
                "user-agent": user_agent,
                "referer": f"{url.rstrip('/')}/",
            },
            "proxy": proxy,
        }
    finally:
        await await_cleanup(session.close())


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

    The cleanup is shielded from cancellation and ``stopped`` is only set
    after it succeeds: previously ``stopped`` was set before awaiting, so
    a cancellation while waiting for the lock or closing tabs (client
    disconnect during a login wait) leaked the reference and every retry
    was a no-op — the intermittent form of #3604.
    """
    stopped = False
    released = False
    last_browser = None
    cleanup_task: Optional[asyncio.Task[None]] = None

    async def _release() -> None:
        nonlocal stopped, released, last_browser
        if not released:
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
            # The reference is released exactly once; a retry after a
            # failed browser.stop() resumes closing tabs below without
            # decrementing again (and stealing another holder's ref).
            released = True
        if last_browser is not None:
            # Outside the lock: closing tabs releases their CDPSession
            # references, which schedules the idle shutdown.
            await last_browser.stop()
            last_browser = None
        stopped = True

    async def on_stop() -> None:
        nonlocal cleanup_task
        if stopped:
            return
        if cleanup_task is None or cleanup_task.done():
            # Fresh attempt, or retry after a failed cleanup. A cleanup
            # still in flight is joined, not duplicated.
            cleanup_task = asyncio.ensure_future(_release())
        await await_cleanup(cleanup_task)

    return on_stop

def set_browser_executable_path(browser_executable_path: str) -> None:
    _resolve("BrowserConfig").executable_path = browser_executable_path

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
    if not _resolve("has_cdp"):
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
            if kwargs.get("window") in ("normal", "offscreen"):
                browser.window = kwargs["window"]
            refcount += 1
            _shared_cdp_browsers[ud_key] = (browser, refcount)
            debug.log(f"CDP: Acquired shared browser (#{refcount} active for {ud_key})")
            return browser, _make_cdp_on_stop(ud_key, browser)

        # No shared browser yet — create one under the lock so concurrent
        # first callers share it instead of overwriting each other's
        # wrapper (and refcount). Creation is cheap; tabs open later.
        browser_config = _resolve("BrowserConfig")
        headless = kwargs.get("headless", browser_config.headless if browser_config.headless is not None else True)
        browser = _resolve("CDPBrowser")(
            headless=headless, proxy=proxy, user_data_dir=user_data_dir,
            browser_args=browser_args,
            window=kwargs.get("window") if kwargs.get("window") in ("normal", "offscreen") else None,
        )
        _shared_cdp_browsers[ud_key] = (browser, 1)
    debug.log(f"CDP: Started shared browser for {ud_key} (#1 active)")

    on_stop = _make_cdp_on_stop(ud_key, browser)
    browser_config.stop_browser = on_stop  # per-browser cleanup hook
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
