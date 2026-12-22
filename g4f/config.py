from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path
from typing import Any, Mapping, Optional


def get_config_dir() -> Path:
    """Get platform-appropriate config directory."""

    env_dir = os.environ.get("G4F_CONFIG_DIR")
    if env_dir:
        return Path(env_dir)

    def get_fallback_config_dir() -> Path:
        if sys.platform == "win32":
            return (
                Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
                / "g4f"
            )
        elif sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "g4f"
        return Path.home() / ".config" / "g4f"

    config_dir = Path.home() / ".g4f"
    if not config_dir.exists():
        config_dir = get_fallback_config_dir()
        if not config_dir.exists():
            config_dir = Path.home() / ".g4f"
    return config_dir


DEFAULT_PORT = 1337
DEFAULT_TIMEOUT = 600
DEFAULT_STREAM_TIMEOUT = 600

PACKAGE_NAME = "g4f"
CONFIG_DIR = get_config_dir()
COOKIES_DIR = CONFIG_DIR / "cookies"
CUSTOM_COOKIES_DIR = "./har_and_cookies"
CACHE_DIR = CONFIG_DIR / "cache"

def get_cache_dir() -> str:
    """
    Returns the central cache directory used for all caches
    (model lists, scrape caches, usage logs, etc.).
    Can be overridden with the `G4F_CACHE_DIR` environment variable.
    """
    env_dir = os.environ.get("G4F_CACHE_DIR")
    cache_dir = Path(env_dir) if env_dir else CACHE_DIR
    if not cache_dir.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            cache_dir.chmod(0o700)
        except OSError:
            pass
    return str(cache_dir)

ORGANIZATION = "gpt4free"
GITHUB_REPOSITORY = "xtekky/gpt4free"
STATIC_DOMAIN = "g4f.dev"
STATIC_URL = f"https://{STATIC_DOMAIN}/"
REFFERER_URL = f"https://{STATIC_DOMAIN}/"
SPACE_URL = "https://g4f.space/"
DIST_DIR = f"./{STATIC_DOMAIN}/dist"
DEFAULT_MODEL = "openai/gpt-oss-120b"
JSDELIVR_URL = "https://cdn.jsdelivr.net/"
DOWNLOAD_URL = f"{JSDELIVR_URL}gh/{ORGANIZATION}/{STATIC_DOMAIN}/"
GITHUB_URL = (
    f"https://raw.githubusercontent.com/{ORGANIZATION}/{STATIC_DOMAIN}/refs/heads/main/"
)


# Requests the API dispatches to itself in-process (the backend WebSocket,
# see g4f/api/backend_ws.py) carry this header with a per-process random
# token. It marks the request as already checked (e.g. its x-secret at the
# WebSocket handshake); outside requests cannot know the token.
INTERNAL_TRUST_HEADER = "x-g4f-internal-trust"
INTERNAL_TRUST_TOKEN = secrets.token_urlsafe(32)


def is_internal_trusted(headers: Optional[Mapping[str, str]]) -> bool:
    """True for a request dispatched in-process by the API itself."""
    value = headers.get(INTERNAL_TRUST_HEADER) if headers is not None else None
    return bool(value) and secrets.compare_digest(str(value), INTERNAL_TRUST_TOKEN)


# The authorization middleware strips the Authorization header after
# validating G4F_API_KEY, so downstream handlers cannot re-check the key.
# It stamps this header with a per-process random token instead; any
# incoming value is removed first, so outside requests cannot forge it.
AUTHENTICATED_HEADER = "x-g4f-authenticated"
AUTHENTICATED_TOKEN = secrets.token_urlsafe(32)


def is_authenticated(headers: Optional[Mapping[str, str]]) -> bool:
    """True when the authorization middleware validated the API key."""
    value = headers.get(AUTHENTICATED_HEADER) if headers is not None else None
    return bool(value) and secrets.compare_digest(str(value), AUTHENTICATED_TOKEN)


class AppConfig:
    ignored_providers: Optional[list[str]] = None
    g4f_api_key: Optional[str] = None
    ignore_cookie_files: bool = False
    model: Optional[str] = None
    provider: Optional[str] = None
    media_provider: Optional[str] = None
    proxy: Optional[str] = None
    ca_bundle: Optional[str] = None
    gui: bool = False
    demo: bool = False
    dev: bool = False
    timeout: int = DEFAULT_TIMEOUT
    stream_timeout: int = DEFAULT_STREAM_TIMEOUT
    disable_custom_api_key: bool = False
    g4f_space_api_key: Optional[str] = None
    # MCP server safe mode for the /mcp route: True forces it on, False
    # disables it, None keeps the default (on; G4F_MCP_SAFE_MODE=0 opts
    # out). Container detection never disables it.
    mcp_safe_mode: Optional[bool] = None

    @classmethod
    def set_config(cls, **data: Any) -> None:
        for key, value in data.items():
            if value is not None:
                setattr(cls, key, value)

    @classmethod
    def load_from_env(cls) -> None:
        cls.g4f_api_key = os.environ.get("G4F_API_KEY", cls.g4f_api_key)
        # Empty values in example.env mean "use the default"; invalid or
        # negative timeouts keep the current value instead of crashing.
        for name, attr in (("G4F_TIMEOUT", "timeout"),
                           ("G4F_STREAM_TIMEOUT", "stream_timeout")):
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                continue
            try:
                value = int(raw)
            except ValueError:
                continue
            if value >= 0:
                setattr(cls, attr, value)
        cls.proxy = os.environ.get("G4F_PROXY", cls.proxy)
        cls.ca_bundle = os.environ.get("G4F_CA_BUNDLE", cls.ca_bundle)
        cls.model = os.environ.get("G4F_MODEL", cls.model)
        cls.provider = os.environ.get("G4F_PROVIDER", cls.provider)
        cls.disable_custom_api_key = os.environ.get(
            "G4F_DISABLE_CUSTOM_API_KEY", str(cls.disable_custom_api_key)
        ).lower() in ("true", "1", "yes")
        cls.g4f_space_api_key = os.environ.get(
            "G4F_SPACE_API_KEY", cls.g4f_space_api_key
        )
