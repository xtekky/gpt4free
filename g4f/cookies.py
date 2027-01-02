from __future__ import annotations

import datetime
import os
import time
import json
from typing import Any, Optional, List, Union
from urllib.parse import urlparse

# ``platformdirs`` and ``browser_cookie3`` are only needed when cookies
# are actually loaded from a browser, and both drag in ``tempfile`` /
# ``shutil`` on import. They are therefore loaded lazily on first access
# to ``BROWSERS`` / ``has_browser_cookie3`` / ``has_platformdirs`` /
# ``BrowserCookieError`` (PEP 562, cached in the module namespace), so
# ``import g4f`` -- which imports this module -- stays light even with
# the full optional dependencies installed. Public names and the
# missing-dependency fallbacks are unchanged.
BROWSERS: List[Any]
has_browser_cookie3: bool
has_platformdirs: bool
BrowserCookieError: type[Exception]
user_config_dir: Any

_LAZY_BROWSER_NAMES = frozenset(
    {"BROWSERS", "has_browser_cookie3", "has_platformdirs", "BrowserCookieError"}
)
_browsers_loaded = False


def _load_browsers() -> None:
    global _browsers_loaded
    if _browsers_loaded:
        return
    _browsers_loaded = True
    # ``Any`` (matching the module-level ``user_config_dir``): the
    # fallback is ``None``, and in the mypy-only CI environment
    # ``platformdirs`` is not installed, so the import is ``Any``
    # there and a ``type: ignore`` on the fallback would be unused.
    _user_config_dir: Any
    try:
        from platformdirs import user_config_dir as _platformdirs_user_config_dir

        _user_config_dir = _platformdirs_user_config_dir
        has_platformdirs = True
    except ImportError:
        _user_config_dir = None
        has_platformdirs = False
    globals()["user_config_dir"] = _user_config_dir
    globals()["has_platformdirs"] = has_platformdirs
    try:
        from browser_cookie3 import (
            chrome,
            chromium,
            opera,
            opera_gx,
            brave,
            edge,
            vivaldi,
            firefox,
            _LinuxPasswordManager,
            BrowserCookieError,
        )
    except ImportError:
        globals()["has_browser_cookie3"] = False
        # A BROWSERS list assigned before first access (cli/gui filter
        # it in place) is kept, not overwritten.
        globals().setdefault("BROWSERS", [])
        return

    def g4f(domain_name: str) -> list[Any]:
        """
        Load cookies from the 'g4f' browser (if exists).
        """
        if not has_platformdirs or user_config_dir is None:
            return []
        user_data_dir = user_config_dir("g4f")
        cookie_file = os.path.join(user_data_dir, "Default", "Cookies")
        return (
            [] if not os.path.exists(cookie_file) else chrome(cookie_file, domain_name)
        )

    globals().setdefault(
        "BROWSERS",
        [g4f, firefox, chrome, chromium, opera, opera_gx, brave, edge, vivaldi],
    )
    globals()["has_browser_cookie3"] = True
    globals()["BrowserCookieError"] = BrowserCookieError
    if os.environ.get("DBUS_SESSION_BUS_ADDRESS", "/dev/null") == "/dev/null":
        _LinuxPasswordManager.get_password = lambda a, b: b"secret"


def __getattr__(name: str) -> Any:
    if name in _LAZY_BROWSER_NAMES:
        _load_browsers()
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(
                f"module {__name__!r} has no attribute {name!r}"
            ) from None
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_BROWSER_NAMES)

from .typing import Dict, Cookies as Cookies
from .errors import MissingRequirementsError
from .config import AppConfig, COOKIES_DIR, CUSTOM_COOKIES_DIR
from .har import load_har
from . import debug


class HeadersConfig:
    headers: Dict[str, Dict[str, str]] = {}


class CookiesConfig:
    cookies: Dict[str, Cookies] = {}
    cookies_dir: str = (
        CUSTOM_COOKIES_DIR if os.path.exists(CUSTOM_COOKIES_DIR) else str(COOKIES_DIR)
    )


class BrowserConfig:
    port: Optional[int] = None
    host: str = "127.0.0.1"
    impersonate: str = "chrome"
    executable_path: Optional[str] = None
    connection_timeout: float = 0.25
    headless: bool = True
    # Where a visible (non-headless) browser window goes: "normal", or
    # "offscreen" to open it outside the screen. The page still runs as a
    # real window (no headless fingerprint for Cloudflare/Turnstile), it just
    # isn't in the way. Logins that need the user should use "normal".
    window: str = "normal"
    disable_web_security: bool = False
    # "extension": route CDP through the g4f browser extension relay
    # (see g4f/api/cdp_relay.py) instead of a local Chrome CDP port.
    # "webview": attach to the Android app's WebView via its DevTools socket
    # (auto-detected on Android when no CDP port is configured).
    browser_mode: Optional[str] = None

    @staticmethod
    async def stop_browser() -> None:
        return None

    @classmethod
    def load_from_env(cls) -> None:
        env_port = os.environ.get("G4F_BROWSER_PORT", "").strip()
        if env_port.isdigit():
            cls.port = int(env_port)
        cls.host = os.environ.get("G4F_BROWSER_HOST", cls.host)
        cls.headless = os.environ.get("G4F_BROWSER_HEADLESS", str(cls.headless)).lower() in ("1", "true", "yes")
        window = os.environ.get("G4F_BROWSER_WINDOW", cls.window).strip().lower()
        if window in ("normal", "offscreen"):
            cls.window = window
        elif window:
            debug.log(f"G4F_BROWSER_WINDOW={window!r} is not 'normal' or 'offscreen': keeping {cls.window!r}")
        cls.disable_web_security = os.environ.get("G4F_BROWSER_DISABLE_WEB_SECURITY", str(cls.disable_web_security)).lower() in ("1", "true", "yes")
        cls.executable_path = os.environ.get(
            "G4F_BROWSER_EXECUTABLE_PATH", cls.executable_path
        )
        # Empty (example.env) / invalid / non-positive values keep the
        # default: 0 or nan would make every browser probe fail instantly.
        raw_timeout = os.environ.get("G4F_BROWSER_CONNECTION_TIMEOUT")
        if raw_timeout is not None and raw_timeout.strip():
            try:
                timeout = float(raw_timeout)
            except ValueError:
                timeout = cls.connection_timeout
            if timeout > 0 and timeout != float("inf"):
                cls.connection_timeout = timeout
        if cls.port:
            cls.port = int(cls.port)
            debug.log(f"Using browser: {cls.host}:{cls.port}")
        cls.impersonate = os.environ.get("G4F_BROWSER_IMPERSONATE", cls.impersonate)
        cls.browser_mode = os.environ.get("G4F_BROWSER_MODE", cls.browser_mode)


COOKIE_DOMAINS = (
    ".bing.com",
    ".meta.ai",
    ".google.com",
    "www.whiterabbitneo.com",
    "huggingface.co",
    ".huggingface.co",
    "chat.reka.ai",
    "chatgpt.com",
    ".cerebras.ai",
    "github.com",
    "yupp.ai",
    "chat.deepseek.com",
    ".perplexity.ai",
    "ollama.com",
)



def get_headers(domain_name: str) -> Dict[str, str]:
    """Get cached headers for a domain."""
    return HeadersConfig.headers.get(domain_name, {})


def get_cookies(
    domain_name: str,
    raise_requirements_error: bool = True,
    single_browser: Union[bool, str, None] = None,
    cache_result: bool = True,
) -> Dict[str, Any]:
    """Load cookies for a given domain from all supported browsers.

    With single_browser="all" the result maps each browser to its cookies.
    """
    if single_browser != "all" and domain_name in CookiesConfig.cookies:
        return CookiesConfig.cookies[domain_name]

    cookies = load_cookies_from_browsers(
        domain_name, raise_requirements_error, single_browser
    )
    if single_browser != "all" and cache_result:
        CookiesConfig.cookies[domain_name] = cookies
        return CookiesConfig.cookies.get(domain_name, {})
    return cookies


async def get_cookies_async(
    domain_name: str,
    raise_requirements_error: bool = True,
    single_browser: Union[bool, str, None] = None,
    cache_result: bool = True,
) -> Dict[str, str]:
    """Async helper to load cookies without blocking the event loop."""
    if single_browser != "all" and domain_name in CookiesConfig.cookies:
        return CookiesConfig.cookies[domain_name]
    from .providers.asyncio import to_thread
    return await to_thread(
        get_cookies, domain_name, raise_requirements_error, single_browser, cache_result
    )


def set_cookies(domain_name: str, cookies: Optional[Cookies] = None) -> None:
    """Set or remove cookies for a given domain in the cache."""
    if cookies:
        CookiesConfig.cookies[domain_name] = cookies
    else:
        CookiesConfig.cookies.pop(domain_name, None)


def load_cookies_from_browsers(
    domain_name: str,
    raise_requirements_error: bool = True,
    single_browser: Union[bool, str, None] = None,
) -> Dict[str, Any]:
    """Helper to load cookies from all supported browsers."""
    _load_browsers()
    if not has_browser_cookie3:
        if raise_requirements_error:
            raise MissingRequirementsError('Install "browser_cookie3" package')
        return {}

    cookies: Dict[str, str] = {}
    all_cookies: Dict[str, Dict[str, Any]] = {}
    for cookie_fn in BROWSERS:
        if domain_name in CookiesConfig.cookies:
            all_cookies[cookie_fn.__name__] = {
                "config": CookiesConfig.cookies.get(domain_name, {})
            }
        else:
            all_cookies[cookie_fn.__name__] = {}
        try:
            cookie_jar = cookie_fn(domain_name=domain_name)
            for cookie in cookie_jar:
                if cookie.name not in cookies and (
                    not cookie.expires or cookie.expires > time.time()
                ):
                    cookies[cookie.name] = cookie.value
                    all_cookies[cookie_fn.__name__][cookie.name] = cookie.value
            if len(all_cookies[cookie_fn.__name__]) > 0:
                debug.log(
                    f"Total cookies loaded for {domain_name} from {cookie_fn.__name__}: {len(all_cookies[cookie_fn.__name__])}"
                )
            if single_browser is True and cookie_jar:
                break
        except BrowserCookieError:
            pass
        except KeyboardInterrupt:
            debug.error("Cookie loading interrupted by user.")
            break
        except Exception as e:
            debug.error(
                f"Error reading cookies from {cookie_fn.__name__} for {domain_name}: {type(e).__name__}: {e}"
            )
    if single_browser == "all":
        return all_cookies
    return cookies


def set_cookies_dir(dir_path: str) -> None:
    CookiesConfig.cookies_dir = dir_path


def get_cookies_dir() -> str:
    path = CookiesConfig.cookies_dir
    try:
        if not os.path.exists(path):
            os.makedirs(path, mode=0o700, exist_ok=True)
        elif hasattr(os, "chmod") and os.name != "nt":
            try:
                os.chmod(path, 0o700)
            except OSError:
                pass
    except OSError:
        pass
    return path


def get_cache_path(name: str) -> str:
    """Path of the cache/log entry ``name`` in the cache dir (G4F_CACHE_DIR,
    default ~/.g4f/cache). These used to live in the cookies dir; an entry
    still there is moved over on first use so usage history and logs carry
    over."""
    from .config import get_cache_dir

    path = os.path.join(get_cache_dir(), name)
    if not os.path.exists(path):
        legacy = os.path.join(CookiesConfig.cookies_dir, name)
        if os.path.exists(legacy):
            try:
                os.replace(legacy, path)
            except OSError:
                # another filesystem: copy the tree/file, then drop the old one
                try:
                    import shutil

                    shutil.move(legacy, path)
                except OSError:
                    return legacy
    return path


def _get_domain(entry: dict[str, Any]) -> Optional[str]:
    headers = entry["request"].get("headers", [])
    host_values = [
        h["value"] for h in headers if h["name"].lower() in ("host", ":authority")
    ]
    if not host_values:
        return None
    host = host_values.pop()
    return next((d for d in COOKIE_DOMAINS if d in host), None)


def _get_headers(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        h["name"].lower(): h["value"]
        for h in entry["request"]["headers"]
        if h["name"].lower() not in ["content-length", "cookie"]
        and not h["name"].startswith(":")
    }


def _parse_har_file(path: str) -> Dict[str, Dict[str, str]]:
    """Parse a HAR file and return cookies by domain."""
    cookies_by_domain: Dict[str, Dict[str, str]] = {}
    try:
        har_file = load_har(path)
        debug.log(f"Read .har file: {path}")

        for entry in har_file.get("log", {}).get("entries", []):
            domain = _get_domain(entry)
            if domain:
                HeadersConfig.headers[domain] = {
                    **HeadersConfig.headers.get(domain, {}),
                    **_get_headers(entry),
                }
                v_cookies = {
                    c["name"]: c["value"] for c in entry["request"].get("cookies", [])
                }
                if v_cookies:
                    cookies_by_domain[domain] = v_cookies
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        # One damaged file must not keep the others from loading.
        debug.error(f"Cannot read .har file {path}:", e)
    return cookies_by_domain


def _parse_expires(value: Any) -> Optional[float]:
    """Convert a HAR cookie expiry into seconds since epoch, or None for session cookies."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if value < 0 else float(value)
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        return None if seconds < 0 else seconds
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed.timestamp()

def _parse_cookie_header(value: str) -> Dict[str, str]:
    """Parse a `Cookie` request header into a name/value mapping."""
    cookies = {}
    for part in value.split(";"):
        name, sep, cookie_value = part.partition("=")
        name = name.strip()
        if sep and name:
            cookies[name] = cookie_value.strip()
    return cookies

def _har_cookie(
    name: Optional[str],
    value: Optional[str],
    domain: Optional[str] = None,
    path: Optional[str] = None,
    secure: Optional[bool] = None,
    http_only: Optional[bool] = None,
    same_site: Optional[str] = None,
    expires: Any = None,
) -> Optional[dict[str, Any]]:
    """Build a CDP ready cookie object, dropping cookies that are already expired."""
    if not name or value is None:
        return None
    expires_seconds = _parse_expires(expires)
    if expires_seconds is not None and expires_seconds < time.time():
        return None
    cookie: dict[str, Any] = {"name": name, "value": value}
    if domain:
        cookie["domain"] = domain
    cookie["path"] = path or "/"
    if secure is not None:
        cookie["secure"] = bool(secure)
    if http_only is not None:
        cookie["httpOnly"] = bool(http_only)
    if same_site in ("Strict", "Lax", "None"):
        cookie["sameSite"] = same_site
    if expires_seconds is not None:
        cookie["expires"] = expires_seconds
    return cookie

def _get_har_domain(entry: dict[str, Any]) -> Optional[str]:
    """Return the domain of a HAR entry, falling back to the request URL host."""
    domain = _get_domain(entry)
    if domain:
        return domain
    host = urlparse(entry.get("request", {}).get("url", "")).hostname
    return host or None

def _parse_har_cookies(path: str) -> List[dict[str, Any]]:
    """Parse a HAR file and return all cookies as CDP ready cookie objects."""
    cookies: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        har_file = load_har(path)
    except (json.JSONDecodeError, FileNotFoundError, OSError):
        return []
    for entry in har_file.get("log", {}).get("entries", []):
        request = entry.get("request", {})
        domain = _get_har_domain(entry)
        for c in request.get("cookies", []):
            if not isinstance(c, dict):
                continue
            cookie = _har_cookie(
                c.get("name"),
                c.get("value"),
                domain=c.get("domain") or domain,
                path=c.get("path"),
                secure=c.get("secure"),
                http_only=c.get("httpOnly"),
                same_site=c.get("sameSite"),
                expires=c.get("expires"),
            )
            if cookie:
                cookies[(cookie["name"], cookie.get("domain"), cookie["path"])] = cookie
        if request.get("cookies"):
            continue
        for header in request.get("headers", []):
            if header.get("name", "").lower() != "cookie":
                continue
            for name, value in _parse_cookie_header(header.get("value", "")).items():
                cookie = _har_cookie(name, value, domain=domain)
                if cookie:
                    cookies[(cookie["name"], cookie.get("domain"), cookie["path"])] = cookie
    return list(cookies.values())

_SAME_SITE_MAP = {
    "strict": "Strict",
    "lax": "Lax",
    "none": "None",
    "no_restriction": "None",
}

def _parse_netscape_cookies(path: str) -> List[dict[str, Any]]:
    """Parse a Netscape cookies.txt file into CDP ready cookie objects."""
    cookies: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as file:
            for raw_line in file:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                http_only = False
                if line.startswith("#HttpOnly_"):
                    http_only = True
                    line = line[len("#HttpOnly_"):]
                elif line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 7:
                    continue
                domain, _, cookie_path, secure, expires, name, value = parts[:7]
                expires_val: Optional[float] = None
                try:
                    parsed_exp = float(expires)
                    if parsed_exp > 0:
                        expires_val = parsed_exp
                except ValueError:
                    pass
                cookie = _har_cookie(
                    name,
                    value,
                    domain=domain or None,
                    path=cookie_path or "/",
                    secure=secure.strip().upper() == "TRUE",
                    http_only=http_only,
                    expires=expires_val,
                )
                if cookie:
                    cookies[(cookie["name"], cookie.get("domain"), cookie["path"])] = cookie
    except OSError as e:
        debug.error(f"Cannot read Netscape cookie file {path}:", e)
    return list(cookies.values())

def _parse_json_cdp_cookies(path: str) -> List[dict[str, Any]]:
    """Parse a Cookie-Editor style JSON array into CDP ready cookie objects."""
    cookies: dict[tuple[Any, ...], dict[str, Any]] = {}
    try:
        with open(path, "rb") as file:
            data = json.load(file)
        if not isinstance(data, list):
            return []
        for c in data:
            if not isinstance(c, dict):
                continue
            same_site_raw = c.get("sameSite")
            same_site = (
                _SAME_SITE_MAP.get(same_site_raw.lower())
                if isinstance(same_site_raw, str)
                else None
            )
            cookie = _har_cookie(
                c.get("name"),
                c.get("value"),
                domain=c.get("domain"),
                path=c.get("path"),
                secure=c.get("secure"),
                http_only=c.get("httpOnly"),
                same_site=same_site,
                expires=c.get("expirationDate", c.get("expires")),
            )
            if cookie:
                cookies[(cookie["name"], cookie.get("domain"), cookie["path"])] = cookie
    except (ValueError, OSError) as e:
        debug.error(f"Cannot read cookie file {path}:", e)
    return list(cookies.values())

def read_har_cookies(dir_path: Optional[str] = None) -> List[dict[str, Any]]:
    """
    Read all cookies from .har, .json, and Netscape .txt files in a directory
    as CDP ready cookie objects.
    """
    dir_path = dir_path or CookiesConfig.cookies_dir
    if not os.access(dir_path, os.R_OK):
        debug.log(f"Read cookies: {dir_path} dir is not readable")
        return []
    cookies = {}
    for root, _, files in os.walk(dir_path):
        for file in sorted(files):
            path = os.path.join(root, file)
            if file.endswith(".har"):
                parsed = _parse_har_cookies(path)
            elif file.endswith(".json"):
                parsed = _parse_json_cdp_cookies(path)
            elif file.endswith(".txt"):
                parsed = _parse_netscape_cookies(path)
            else:
                continue
            debug.info(f"Read {len(parsed)} cookies from {path}")
            for cookie in parsed:
                cookies[(cookie["name"], cookie.get("domain"), cookie["path"])] = cookie
        break  # Do not recurse into subdirectories
    return list(cookies.values())

def _parse_json_cookie_file(path: str) -> Dict[str, Dict[str, str]]:
    """Parse a JSON cookie export file."""
    cookies_by_domain: Dict[str, Dict[str, str]] = {}
    try:
        with open(path, "rb") as file:
            cookie_file = json.load(file)
        if not isinstance(cookie_file, list):
            return {}
        debug.log(f"Read cookie file: {path}")
        for c in cookie_file:
            if isinstance(c, dict) and c.get("domain") and c.get("name") and "value" in c:
                cookies_by_domain.setdefault(c["domain"], {})[c["name"]] = c["value"]
    except (ValueError, OSError) as e:
        # One damaged file must not keep the others from loading.
        debug.error(f"Cannot read cookie file {path}:", e)
    return cookies_by_domain


def read_cookie_files(
    dir_path: Optional[str] = None, domains_filter: Optional[List[str]] = None
) -> None:
    """
    Load cookies from .har and .json files in a directory.
    """
    dir_path = dir_path or CookiesConfig.cookies_dir

    # Environment variables (notably G4F_API_KEY) must also be applied when
    # the cookie directory is unreadable, for example an unreadable Docker
    # bind mount. Do not return before loading them.
    try:
        from dotenv import load_dotenv

        env_path = os.path.join(dir_path, ".env")
        load_dotenv(env_path, override=False)
        debug.log(f"Loaded env vars from {env_path}: {os.path.exists(env_path)}")
    except ImportError:
        debug.error("Warning: 'python-dotenv' is not installed. Env vars not loaded.")

    AppConfig.load_from_env()
    BrowserConfig.load_from_env()

    if not os.access(dir_path, os.R_OK):
        debug.log(f"Read cookies: {dir_path} dir is not readable")
        return

    har_files, json_files = [], []
    for root, _, files in os.walk(dir_path):
        for file in files:
            if file.endswith(".har"):
                har_files.append(os.path.join(root, file))
            elif file.endswith(".json"):
                json_files.append(os.path.join(root, file))
        break  # Do not recurse

    CookiesConfig.cookies.clear()

    # Load cookies from files
    for path in sorted(
        [f for f in har_files],
        key=lambda f: os.path.getmtime(f)
    ):
        for domain, cookies in _parse_har_file(path).items():
            if not domains_filter or domain in domains_filter:
                CookiesConfig.cookies[domain] = cookies
                debug.log(f"Cookies added: {len(cookies)} from {domain}")

    for path in sorted(
        [f for f in json_files],
        key=lambda f: os.path.getmtime(f)
    ):
        for domain, cookies in _parse_json_cookie_file(path).items():
            if not domains_filter or domain in domains_filter:
                CookiesConfig.cookies[domain] = cookies
                debug.log(f"Cookies added: {len(cookies)} from {domain}")

    # Load custom model routing config (config.yaml)
    try:
        from .providers.config_provider import RouterConfig

        config_path = os.path.join(dir_path, "config.yaml")
        RouterConfig.load(config_path)
    except Exception as e:
        config_path = os.path.join(dir_path, "config.yaml")
        debug.error(
            f"config.yaml: Failed to load routing config from {config_path}:", e
        )
