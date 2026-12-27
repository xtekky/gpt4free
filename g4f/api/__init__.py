from __future__ import annotations

import logging
import json
import asyncio
import inspect
import uvicorn
import secrets
import os
import re
import shutil
import time
from collections import deque
from email.utils import formatdate
import os.path
import hashlib
import base64
from contextlib import asynccontextmanager
from urllib.parse import parse_qsl, quote_plus, unquote_plus, urlencode, urlsplit
from fastapi import FastAPI, Response, Request, UploadFile, Form, Depends, Header, WebSocket, WebSocketDisconnect
from fastapi.responses import (
    StreamingResponse,
    RedirectResponse,
    HTMLResponse,
    JSONResponse,
    FileResponse,
)
from fastapi.exceptions import RequestValidationError
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException
from starlette.status import (
    HTTP_200_OK,
    HTTP_400_BAD_REQUEST,
    HTTP_404_NOT_FOUND,
    HTTP_401_UNAUTHORIZED,
    HTTP_403_FORBIDDEN,
    HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_500_INTERNAL_SERVER_ERROR,
    HTTP_501_NOT_IMPLEMENTED,
    HTTP_502_BAD_GATEWAY,
)

try:
    from starlette.status import HTTP_422_UNPROCESSABLE_CONTENT
except ImportError:
    HTTP_422_UNPROCESSABLE_CONTENT = 422
try:
    from starlette.status import HTTP_413_CONTENT_TOO_LARGE
except ImportError:
    HTTP_413_CONTENT_TOO_LARGE = 413

from starlette.staticfiles import NotModifiedResponse
from fastapi.encoders import jsonable_encoder
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials, HTTPBasic
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
from starlette.background import BackgroundTask

try:
    from a2wsgi import WSGIMiddleware

    has_a2wsgi = True
except ImportError:
    has_a2wsgi = False
try:
    from PIL import Image

    has_pillow = True
except ImportError:
    has_pillow = False
from types import SimpleNamespace
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, AsyncIterator, Awaitable, Callable, Union, Optional, List, cast

if TYPE_CHECKING:
    from g4f.mcp.server import MCPRequest, MCPServer

    # Route handlers return either a Response or plain JSON data.
    RouteResult = Any
else:
    # FastAPI reads a route's return annotation as its response_model unless it
    # is a Response subclass. Annotating with Response keeps the routes' old
    # behaviour (no response_model) while mypy sees Any.
    RouteResult = Response


from g4f.requests import has_cdp
from g4f.requests.tracking import MAX_REQUEST_BODY_BYTES, add_request_sink
from g4f.requests.pass_hop import PASS_HOP_HEADER, reset_pass_hop, set_pass_hop

import g4f
import g4f.debug
from g4f.client import AsyncClient
from g4f.client.stubs import ChatCompletion, ImagesResponse
from g4f.providers.response import BaseConversation, JsonConversation
from g4f.client.helper import filter_none
from g4f.config import (
    AUTHENTICATED_HEADER,
    AUTHENTICATED_TOKEN,
    DEFAULT_PORT,
    DEFAULT_TIMEOUT,
    is_internal_trusted,
)
from g4f.image import EXTENSIONS_MAP, is_data_an_media, process_image, is_safe_url
from g4f.image.copy_images import get_media_dir, copy_media, get_source_url, secure_filename
from g4f.providers.retry_after import retry_after_header
from g4f.providers.upstream_headers import upstream_headers
from g4f.errors import (
    ProviderNotFoundError,
    ModelNotFoundError,
    MissingAuthError,
    NoValidHarFileError,
    MissingRequirementsError,
    RateLimitError,
    BadRequestError,
    CloudflareError,
    ModelNotAllowedError,
    PaymentRequiredError,
    ProviderNotWorkingError,
    RetryNoProviderError,
)
from g4f.errors import TimeoutError as G4FTimeoutError
from g4f.cookies import read_cookie_files, get_cookies_dir, get_cache_path
from g4f.providers.types import ProviderType
from g4f.providers.response import AudioResponse
from g4f.providers.any_provider import AnyProvider, clean_name
from g4f.providers.base_provider import MODEL_CAPABILITY_TAGS, get_model_tags
from g4f.providers.any_model_map import (
    model_map,
    vision_models,
    image_models,
    audio_models,
    video_models,
)
from g4f.config import AppConfig as AppConfig
from .model_routing import resolve_model
from .color_probe import answer_color_probe, probe_completion, probe_stream_chunks
from g4f.client.factory import AbstractClientFactory
from g4f import Provider
from g4f.Provider import ProviderLoader

from g4f.gui import get_gui_app
from .stubs import (
    ChatCompletionsConfig,
    ImageGenerationConfig,
    ResponsesConfig,
    MessagesConfig,
    ProviderResponseModel,
    ModelResponseModel,
    ErrorResponseModel,
    ProviderResponseDetailModel,
    FileResponseModel,
    TranscriptionResponseModel,
    AudioSpeechConfig,
    HoerspielConfig,
)
from g4f import debug
from g4f import tracing

try:
    from g4f.gui.server.crypto import create_or_read_keys, decrypt_data, get_session_key

    has_crypto = True
except ImportError:
    has_crypto = False

logger = logging.getLogger(__name__)


def _log_exception(exception: Exception) -> None:
    """Log an exception, keeping rate limits out of the logging output.

    RateLimitError is an expected provider outcome (HTTP 429), not a
    server fault, so it goes to debug.error instead of logger.exception
    with its traceback.
    """
    if isinstance(exception, RateLimitError):
        debug.error(exception)
    else:
        logger.exception(exception)


def exception_status_code(exception: BaseException) -> int:
    """HTTP status for a provider/client exception on the OpenAI routes.

    One mapping for every route (chat, images, transcriptions, speech):
    previously only chat mapped RateLimitError to 429, so the same
    upstream rate limit surfaced as a 500 from the other routes and
    OpenAI clients raised InternalServerError instead of backing off.
    """
    if isinstance(exception, (ModelNotFoundError, ProviderNotFoundError)):
        return int(HTTP_404_NOT_FOUND)
    if isinstance(exception, (MissingAuthError, NoValidHarFileError)):
        return int(HTTP_401_UNAUTHORIZED)
    if isinstance(exception, RateLimitError):
        return int(HTTP_429_TOO_MANY_REQUESTS)
    if isinstance(exception, PaymentRequiredError):
        return 402
    if isinstance(exception, BadRequestError):
        return int(HTTP_400_BAD_REQUEST)
    if isinstance(exception, ModelNotAllowedError):
        return int(HTTP_403_FORBIDDEN)
    if isinstance(exception, G4FTimeoutError):
        return 504
    if isinstance(
        exception, (ProviderNotWorkingError, RetryNoProviderError, CloudflareError)
    ):
        return 503
    return int(HTTP_500_INTERNAL_SERVER_ERROR)


def error_type_and_code(
    exception: Union[BaseException, str, None], status_code: int
) -> tuple[str, str]:
    """OpenAI-style ``error.type``/``error.code`` for an error response.

    Mirrors the harness routes (harness_routes._protocol_error), which
    already emit type/code/param; the main /v1 routes only sent a
    message, so SDKs could not distinguish e.g. a rate limit or a
    missing model from a generic server error by body alone.
    """
    if isinstance(exception, ModelNotFoundError):
        return "invalid_request_error", "model_not_found"
    if isinstance(exception, ProviderNotFoundError):
        return "invalid_request_error", "provider_not_found"
    if isinstance(exception, RateLimitError):
        return "rate_limit_error", "rate_limit_exceeded"
    if isinstance(exception, (MissingAuthError, NoValidHarFileError)):
        return "authentication_error", "authentication_error"
    if status_code == 402:
        return "payment_required", "payment_required"
    if status_code == HTTP_429_TOO_MANY_REQUESTS:
        return "rate_limit_error", "rate_limit_exceeded"
    if status_code == HTTP_401_UNAUTHORIZED:
        return "authentication_error", "authentication_error"
    if status_code < 500:
        return "invalid_request_error", "invalid_request_error"
    return "server_error", "server_error"


V1_LANDING_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#101411"><title>g4f /v1 API</title>
<style>
:root{--bg:#101411;--panel:#171d18;--ink:#f5f4ed;--muted:#a7afa4;--line:#344138;--lime:#c4f06c;--coral:#ff816d;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:16px/1.55 Georgia,serif}body:before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.2;background-image:linear-gradient(#344138 1px,transparent 1px),linear-gradient(90deg,#344138 1px,transparent 1px);background-size:42px 42px;mask-image:linear-gradient(#000,transparent 72%)}a{color:var(--lime)}.wrap{width:min(1120px,calc(100% - 40px));margin:auto;position:relative}
header{display:flex;justify-content:space-between;align-items:center;padding:28px 0;border-bottom:1px solid var(--line)}.brand{color:var(--ink);text-decoration:none;font:700 18px/1 var(--mono);letter-spacing:-.04em}.brand b{color:var(--lime)}nav{display:flex;gap:22px;font:13px var(--mono)}nav a{color:var(--muted);text-decoration:none}nav a:hover{color:var(--lime)}
.hero{padding:96px 0 88px;display:grid;grid-template-columns:1.2fr .8fr;gap:70px;align-items:end}.eyebrow{color:var(--coral);font:12px var(--mono);letter-spacing:.12em;text-transform:uppercase}h1{max-width:720px;margin:20px 0;font-size:clamp(48px,8vw,94px);line-height:.94;letter-spacing:-.065em;font-weight:400}.lede{max-width:590px;color:var(--muted);font-size:20px}.hero-aside{border-left:2px solid var(--lime);padding-left:22px;color:var(--muted)}.hero-aside strong{display:block;color:var(--ink);font:700 14px var(--mono);margin-bottom:12px}.actions{display:flex;flex-wrap:wrap;gap:12px;margin-top:30px}.button{display:inline-block;padding:11px 16px;border:1px solid var(--lime);color:var(--bg);background:var(--lime);font:700 13px var(--mono);text-decoration:none}.button.alt{color:var(--lime);background:transparent}
section{padding:28px 0 92px}.section-head{display:flex;justify-content:space-between;align-items:baseline;gap:20px;margin-bottom:24px;border-bottom:1px solid var(--line);padding-bottom:14px}h2{margin:0;font-size:28px;font-weight:400;letter-spacing:-.04em}.section-head span{color:var(--muted);font:12px var(--mono)}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card{display:block;padding:23px;border:1px solid var(--line);background:rgba(23,29,24,.88);min-height:174px;text-decoration:none}.card:hover{border-color:var(--lime)}.card h3{margin:0 0 8px;color:var(--ink);font-size:21px;font-weight:400}.card p{margin:0 0 18px;color:var(--muted)}code,pre{font-family:var(--mono)}.endpoint{color:var(--lime);font-size:12px}
.code-box{position:relative;border:1px solid var(--line);background:#0b0e0c;padding:24px;overflow:auto}pre{margin:0;color:#d9e5d2;font-size:13px;line-height:1.7}.token{color:var(--coral)}.copy{position:absolute;top:12px;right:12px;border:1px solid var(--line);color:var(--lime);background:transparent;padding:7px 10px;cursor:pointer;font:11px var(--mono)}footer{padding:22px 0 42px;color:var(--muted);border-top:1px solid var(--line);font:12px var(--mono)}
@media(max-width:720px){.wrap{width:min(100% - 28px,560px)}header{align-items:flex-start;gap:18px}nav{gap:10px;flex-wrap:wrap;justify-content:flex-end}.hero{padding:68px 0 58px;display:block}h1{font-size:clamp(50px,16vw,78px)}.hero-aside{margin-top:42px}.grid{grid-template-columns:1fr}section{padding-bottom:60px}}
</style></head>
<body><div class="wrap">
<header><a class="brand" href="/"><b>g4f</b> / api</a><nav><a href="/v1/models">models</a><a href="/docs">swagger</a><a href="/redoc">redoc</a></nav></header>
<main><div class="hero"><div><div class="eyebrow">Unified inference gateway · v1</div><h1>One endpoint.<br>Many minds.</h1><p class="lede">Build with chat, reasoning, vision, image, audio, and Anthropic-compatible interfaces through a single g4f API.</p><div class="actions"><a class="button" href="/docs">Open API reference</a><a class="button alt" href="/v1/models">Browse models</a></div></div><aside class="hero-aside"><strong>BASE URL</strong><code>/v1</code><p>Drop it into an OpenAI client, keep your existing request shape, and switch models without rewriting your application.</p></aside></div>
<section><div class="section-head"><h2>Interfaces</h2><span>three ways in</span></div><div class="grid">
<a class="card" href="/docs"><h3>Chat completions</h3><p>OpenAI-compatible messages with streaming, tools, vision, and model selection.</p><span class="endpoint">POST /v1/chat/completions</span></a>
<a class="card" href="/docs"><h3>Responses</h3><p>A modern response interface for multi-turn reasoning and richer output types.</p><span class="endpoint">POST /v1/responses</span></a>
<a class="card" href="/docs"><h3>Messages</h3><p>Anthropic-style requests for teams moving between compatible providers.</p><span class="endpoint">POST /v1/messages</span></a>
<a class="card" href="/docs"><h3>Media generation</h3><p>Generate images and other supported media from the same API surface.</p><span class="endpoint">POST /v1/media/generate</span></a>
<a class="card" href="/docs"><h3>Web search</h3><p>Search keyless providers such as Exa, Parallel, Tavily, Firecrawl, TinyFish, Wikipedia and Hacker News.</p><span class="endpoint">GET/POST /v1/search</span></a>
<a class="card" href="/v1/models"><h3>Model catalog</h3><p>Inspect the models and provider options available on this server right now.</p><span class="endpoint">GET /v1/models</span></a>
<a class="card" href="/docs"><h3>Live schema</h3><p>Try requests in your browser and inspect the generated OpenAPI contract.</p><span class="endpoint">GET /docs</span></a>
</div></section><section><div class="section-head"><h2>Start here</h2><span>curl · JSON · streamable</span></div><div class="code-box"><button class="copy" onclick="copyExample(this)">copy</button><pre id="example">curl -X POST /v1/chat/completions \\
    -H 'Content-Type: application/json' \\
    -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'</pre></div></section></main>
<footer>g4f API · <a href="/openapi.json">openapi.json</a> · Compatible clients welcome.</footer></div>
<script>function copyExample(button){navigator.clipboard?.writeText(document.getElementById("example").textContent).then(()=>{button.textContent="copied";setTimeout(()=>button.textContent="copy",1400)})}</script></body></html>"""

# ---------------------------------------------------------------------------
# Request / response log store
# ---------------------------------------------------------------------------

_MAX_LOG_ENTRIES = 250
_MAX_BODY_LOG_SIZE = 1024 * 1024  # 1 MB
_SENSITIVE_HEADERS = {
    "authorization",
    "g4f-api-key",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-goog-api-key",
    "x-secret",
    "x-workspace-secret",
}
# Exact-name lists miss custom secret-bearing headers (x-workspace-secret,
# x-secret, x-goog-api-key, provider-specific tokens, ...), so any header
# whose name contains one of these fragments is redacted as well.
_SENSITIVE_HEADER_FRAGMENTS = (
    "secret",
    "token",
    "api-key",
    "apikey",
    "authorization",
    "auth",
    "cookie",
    "credential",
    "password",
    "passwd",
    "session",
)
_SENSITIVE_BODY_KEY_FRAGMENTS = (
    "secret",
    "token",
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "credential",
    "password",
    "passwd",
)
_SENSITIVE_QUERY_PARAMS = {"key", "api_key", "apikey", "api-key", "token",
                           "secret", "access_token", "auth"}


def _is_sensitive_header(name: str) -> bool:
    lowered = name.lower()
    return lowered in _SENSITIVE_HEADERS or any(
        fragment in lowered for fragment in _SENSITIVE_HEADER_FRAGMENTS
    )


def _redact_sensitive_body(body: Any) -> Any:
    """Copy a parsed JSON body with secret-bearing fields redacted."""
    if isinstance(body, dict):
        return {
            key: (
                "***"
                if any(
                    fragment in str(key).lower()
                    for fragment in _SENSITIVE_BODY_KEY_FRAGMENTS
                )
                else _redact_sensitive_body(value)
            )
            for key, value in body.items()
        }
    if isinstance(body, list):
        return [_redact_sensitive_body(item) for item in body]
    return body


def _redact_query_string(query: str) -> str:
    """Redact secret-bearing query parameters (e.g. Gemini's ?key=)."""
    if not query:
        return query
    parts = []
    for part in query.split("&"):
        name, sep, _value = part.partition("=")
        if sep and (
            name.lower() in _SENSITIVE_QUERY_PARAMS
            or any(
                fragment in name.lower()
                for fragment in ("secret", "token", "credential", "password")
            )
        ):
            parts.append(f"{name}=***")
        else:
            parts.append(part)
    return "&".join(parts)


def _redact_url_query(url: str) -> str:
    if "?" not in url:
        return url
    base, _, query = url.partition("?")
    fragment = ""
    if "#" in query:
        query, _, fragment = query.partition("#")
        fragment = "#" + fragment
    return f"{base}?{_redact_query_string(query)}{fragment}"


_request_log: deque[dict[str, Any]] = deque(maxlen=_MAX_LOG_ENTRIES)
_log_id_counter: int = 0


def _request_credits(request: Request) -> Optional[dict[str, Any]]:
    """Credits the API worker reported for the caller, for /logs.

    ``current`` is the balance (cake cents) or the tokens left (signed-in
    tier), ``used`` what this request is charged (cents) or what the tier
    window has used (tokens). ``None`` when the worker sent nothing.
    """
    current = request.headers.get("x-credits")
    if current is None:
        return None

    def number(value: Optional[str]) -> Optional[float]:
        try:
            return float(value) if value is not None else None
        except ValueError:
            return None

    return {
        "current": number(current),
        "used": number(request.headers.get("x-credits-used")),
        "unit": request.headers.get("x-credits-unit") or None,
    }


def _sanitize_headers(headers: dict[str, Any]) -> dict[str, Any]:
    return {
        k: ("***" if _is_sensitive_header(k) else v) for k, v in headers.items()
    }


def _record_outgoing_request(entry: dict[str, Any]) -> None:
    """Add an outgoing provider request to the /api/logs store."""
    global _log_id_counter
    url = str(entry.get("url") or "")
    parsed = urlsplit(url)
    body = entry.get("request_body")
    if isinstance(body, str):
        body_bytes = body.encode("utf-8")
        if len(body_bytes) > MAX_REQUEST_BODY_BYTES:
            body = f"<request body exceeds {MAX_REQUEST_BODY_BYTES} bytes>"
        else:
            headers = entry.get("request_headers") or {}
            content_type = next((str(v).lower() for k, v in headers.items()
                                 if k.lower() == "content-type"), "")
            if "application/x-www-form-urlencoded" in content_type:
                body = urlencode([
                    (key, _redact_sensitive_body({key: value})[key])
                    for key, value in parse_qsl(body, keep_blank_values=True)
                ])
            else:
                try:
                    body = json.loads(body)
                except json.JSONDecodeError:
                    if "application/json" in content_type and body not in (
                        f"<request body exceeds {MAX_REQUEST_BODY_BYTES} bytes>",
                        "<binary request body not captured>",
                    ):
                        body = "<unparseable JSON request body>"
    body = _redact_sensitive_body(body)
    _log_id_counter += 1
    log_entry: dict[str, Any] = {
        "id": _log_id_counter,
        "timestamp": entry.get("timestamp")
        or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": str(entry.get("method") or "GET").upper(),
        "path": parsed.path or "/",
        "url": _redact_url_query(url) or None,
        "host": parsed.netloc or None,
        "query": _redact_query_string(parsed.query) or None,
        "status": entry.get("status") if entry.get("status") is not None else 0,
        "duration_ms": entry.get("duration_ms", 0),
        "user": None,
        "direction": "outgoing",
        "streaming": False,
        "request_headers": _sanitize_headers(entry.get("request_headers") or {}),
        "request_body": body,
        "response_headers": _sanitize_headers(entry.get("response_headers") or {}),
        "response_body": None,
    }
    if entry.get("error"):
        log_entry["error"] = entry["error"]
    if g4f.debug.logging and (
        log_entry["status"] >= _har_log_min_status() or log_entry["status"] == 0
    ):
        _save_har_entry(
            log_entry,
            url,
            request_body=body,
            response_body=None,
        )
    _request_log.append(log_entry)


def _decode_content_encoding(body_bytes: bytes, content_encoding: str) -> bytes:
    """Undo Content-Encoding (gzip, deflate, br, zstd; also chained) so the
    log shows the body as text. Unknown or failing encodings keep the bytes."""
    if not body_bytes or not content_encoding:
        return body_bytes
    data = body_bytes
    # Encodings are listed in the order they were applied: undo in reverse.
    for coding in reversed([c.strip().lower() for c in content_encoding.split(",") if c.strip()]):
        try:
            if coding in ("gzip", "x-gzip"):
                import gzip
                data = gzip.decompress(data)
            elif coding == "deflate":
                import zlib
                try:
                    data = zlib.decompress(data)
                except zlib.error:
                    data = zlib.decompress(data, -zlib.MAX_WBITS)  # raw deflate
            elif coding == "br":
                try:
                    import brotli
                except ImportError:
                    import brotlicffi as brotli
                data = brotli.decompress(data)
            elif coding == "zstd":
                try:
                    from compression import zstd  # Python 3.14+
                    data = zstd.decompress(data)
                except ImportError:
                    import zstandard
                    data = zstandard.ZstdDecompressor().decompressobj().decompress(data)
            elif coding != "identity":
                return body_bytes
        except Exception:
            return body_bytes
    return data


def _try_parse_body(body_bytes: bytes, content_type: str, content_encoding: str = "") -> Any:
    if not body_bytes:
        return None
    body_bytes = _decode_content_encoding(body_bytes, content_encoding)
    if len(body_bytes) > _MAX_BODY_LOG_SIZE:
        return f"<{len(body_bytes)} bytes – truncated>"
    if "application/json" in content_type:
        try:
            return json.loads(body_bytes)
        except Exception:
            pass
    try:
        return body_bytes.decode("utf-8", errors="replace")
    except Exception:
        return f"<binary {len(body_bytes)} bytes>"


def _har_log_min_status() -> int:
    """Minimum response status saved as HAR.

    Defaults to failed requests only (>= 400). When debug logging is
    enabled, all requests are logged instead. An explicit
    ``G4F_HAR_LOG_MIN_STATUS`` always takes precedence.
    """
    env_value = os.environ.get("G4F_HAR_LOG_MIN_STATUS", "").strip()
    if env_value:
        try:
            return int(env_value)
        except (TypeError, ValueError):
            pass
    return 0 if g4f.debug.logging else 400

def _get_har_log_root() -> str:
    """Root directory that holds the date-keyed HAR request logs."""
    return os.environ.get("G4F_HAR_LOG_DIR", "").strip() or get_cache_path(
        "request_logs"
    )

def _get_har_log_dir() -> str:
    """Get (and create) the date-keyed directory for HAR request logs."""
    path = os.path.join(
        _get_har_log_root(), time.strftime("%Y-%m-%d", time.gmtime())
    )
    os.makedirs(path, exist_ok=True)
    return path

def _headers_to_har(headers: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"name": name, "value": value} for name, value in headers.items()]

def _body_to_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, (dict, list)):
        try:
            return json.dumps(body, ensure_ascii=False)
        except Exception:
            return str(body)
    return str(body)

def _sse_body_has_error(raw: bytes) -> bool:
    """Detect error payloads in an SSE body.

    Streaming endpoints always answer HTTP 200; failures are delivered as
    ``data: {"error": ...}`` chunks inside the stream (see format_exception).
    """
    try:
        text = raw.decode("utf-8", errors="replace")
    except Exception:
        return False
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            data = json.loads(payload)
        except Exception:
            continue
        if isinstance(data, dict) and "error" in data:
            return True
    return False

def _save_har_entry(
    entry: dict[str, Any],
    url: str,
    request_body: Any = None,
    response_body: Any = None,
) -> Optional[str]:
    """Save a request/response pair as a HAR file.

    Files are named by timestamp and stored in date-keyed directories below
    the cookies dir (``request_logs/<YYYY-MM-DD>/``) or ``G4F_HAR_LOG_DIR``.
    The path is remembered on the entry so the /logs UI can load the request
    body back from disk without keeping every body in memory.
    """
    try:
        method = str(entry.get('method', 'GET')).lower()
        if method != "post":
            return None
        now = time.time()
        day_dir = _get_har_log_dir()
        ts = time.strftime("%H-%M-%S", time.gmtime(now)) + f"-{int((now % 1) * 1000):03d}"
        base = f"{ts}_{method}_{entry.get('status')}"
        path = os.path.join(day_dir, f"{base}.har")
        suffix = 1
        while os.path.exists(path):
            path = os.path.join(day_dir, f"{base}_{suffix}.har")
            suffix += 1

        req_headers = _sanitize_headers(entry.get("request_headers") or {})
        resp_headers = _sanitize_headers(entry.get("response_headers") or {})
        req_text = _body_to_text(_redact_sensitive_body(request_body))
        resp_text = _body_to_text(_redact_sensitive_body(response_body))
        try:
            version = g4f.version.utils.current_version
        except Exception:
            version = ""
        request_entry = {
            "method": entry.get("method"),
            "url": _redact_url_query(url),
            "headers": _headers_to_har(req_headers),
            "cookies": [],
        }
        if request_body is not None:
            request_entry["postData"] = {
                "mimeType": req_headers.get("content-type", ""),
                "text": req_text,
            }
        har = {
            "log": {
                "version": "1.2",
                "creator": {"name": "g4f", "version": version or "0"},
                "entries": [
                    {
                        "startedDateTime": entry.get("timestamp"),
                        "time": entry.get("duration_ms", 0),
                        "request": request_entry,
                        "response": {
                            "status": entry.get("status"),
                            "headers": _headers_to_har(resp_headers),
                            "content": {
                                "size": len(resp_text),
                                "mimeType": resp_headers.get("content-type", ""),
                                "text": resp_text,
                            },
                        },
                    }
                ],
            }
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(har, f, ensure_ascii=False, indent=2)
        entry["_har_path"] = path
        debug.log("Saved HAR request log:", path)
        return path
    except Exception as e:
        debug.log("Failed to save HAR request log:", e)
        return None

def _save_request_har(
    request: Request,
    entry: dict[str, Any],
    request_body: Any = None,
    response_body: Any = None,
) -> Optional[str]:
    """Save an incoming API request/response pair as a HAR file."""
    return _save_har_entry(
        entry,
        str(request.url),
        entry.get("request_body") if request_body is None else request_body,
        entry.get("response_body") if response_body is None else response_body,
    )

def _read_har_request_body(path: str) -> Any:
    """Read the first request body from a HAR file inside the log root."""
    if not path:
        return None
    try:
        root = os.path.abspath(_get_har_log_root())
        target = os.path.abspath(path)
        if os.path.commonpath([root, target]) != root:
            return None
        with open(target, "r", encoding="utf-8") as f:
            har = json.load(f)
        entries = har.get("log", {}).get("entries") or []
        if not entries:
            return None
        post_data = entries[0].get("request", {}).get("postData") or {}
        text = post_data.get("text")
        if text is None:
            return None
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return text
    except Exception:
        return None

_LOGS_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>g4f – Request Log</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,-apple-system,sans-serif;background:#0d1117;color:#c9d1d9;min-height:100vh;font-size:14px}
a{color:#58a6ff}
.header{padding:14px 20px;border-bottom:1px solid #21262d;display:flex;align-items:center;gap:14px}
.header h1{font-size:15px;font-weight:600;color:#f0f6fc}
.header .sub{font-size:12px;color:#8b949e}
.toolbar{padding:10px 20px;border-bottom:1px solid #21262d;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.toolbar input[type=text]{flex:1;min-width:180px;background:#161b22;border:1px solid #30363d;color:#c9d1d9;padding:5px 10px;border-radius:6px;font-size:13px;outline:none}
.toolbar input[type=text]:focus{border-color:#58a6ff}
.toolbar label{display:flex;align-items:center;gap:5px;font-size:13px;color:#8b949e;cursor:pointer;user-select:none}
.btn{padding:5px 14px;border-radius:6px;border:1px solid #30363d;cursor:pointer;font-size:13px;background:#21262d;color:#c9d1d9}
.btn:hover{background:#30363d}
.btn-danger{border-color:#6e3435;background:#1c1214;color:#ffa198}
.btn-danger:hover{background:#6e3435}
.meta{margin-left:auto;font-size:12px;color:#6e7681}
.table-wrap{overflow-x:auto;padding:0 20px 40px}
table{width:100%;border-collapse:collapse;margin-top:14px;font-size:13px}
th{padding:6px 8px;text-align:left;color:#8b949e;font-weight:500;border-bottom:1px solid #21262d;white-space:nowrap}
td{padding:6px 8px;border-bottom:1px solid #161b22;white-space:nowrap;max-width:320px;overflow:hidden;text-overflow:ellipsis;vertical-align:middle}
tbody tr{cursor:pointer}
tbody tr:hover td{background:#161b22}
.GET{color:#3fb950}.POST{color:#58a6ff}.PUT{color:#e3b341}.DELETE{color:#f85149}.PATCH{color:#d2a8ff}
.s2{color:#3fb950}.s3{color:#58a6ff}.s4{color:#e3b341}.s5{color:#f85149}
.tag{display:inline-block;font-size:10px;padding:1px 6px;border-radius:10px;font-weight:500}
.tag-sse{background:#0d2044;color:#79c0ff}
.tag-body{background:#0d2820;color:#56d364}
.tag-empty{background:#1c2128;color:#6e7681}
.tag-in{background:#0d2820;color:#56d364}
.tag-out{background:#3d1d0f;color:#ffa657}
.overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.65);z-index:200;padding:24px;align-items:flex-start;justify-content:center;overflow-y:auto}
.overlay.active{display:flex}
.modal{background:#161b22;border:1px solid #30363d;border-radius:10px;width:100%;max-width:1040px;display:flex;flex-direction:column}
.modal-head{padding:14px 18px;border-bottom:1px solid #21262d;display:flex;justify-content:space-between;align-items:center;gap:10px}
.modal-head h2{font-size:13px;font-weight:600;color:#f0f6fc;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:ui-monospace,monospace}
.modal-close{background:none;border:none;color:#6e7681;font-size:18px;cursor:pointer;line-height:1;padding:2px 6px;flex-shrink:0}
.modal-close:hover{color:#c9d1d9}
.modal-grid{display:grid;grid-template-columns:1fr 1fr 1fr}
.panel{padding:16px 18px;display:flex;flex-direction:column;gap:8px}
.panel:first-child{border-right:1px solid #21262d}
.panel:not(:last-child){border-right:1px solid #21262d}
.panel-title{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:#6e7681}
.panel pre{background:#0d1117;border:1px solid #21262d;border-radius:6px;padding:12px;font-size:12px;line-height:1.5;overflow:auto;max-height:440px;white-space:pre-wrap;word-break:break-all;color:#c9d1d9;margin:0;font-family:ui-monospace,monospace}
@media(max-width:640px){.modal-grid{grid-template-columns:1fr}.panel:first-child{border-right:none;border-bottom:1px solid #21262d}.panel:not(:last-child){border-right:none;border-bottom:1px solid #21262d}}
</style>
</head>
<body>
<div class="header">
  <h1>g4f Request Log</h1>
  <span class="sub">last 500 entries &middot; <a href="/v1">/v1 API</a></span>
</div>
<div class="toolbar">
  <input type="text" id="q" placeholder="Filter by path, URL, method, status, user&hellip;" oninput="render()">
  <label><input type="checkbox" id="auto" checked onchange="toggleAuto()"> Auto&#8209;refresh&nbsp;(3s)</label>
  <button class="btn btn-danger" onclick="clearLogs()">Clear</button>
  <span class="meta" id="meta"></span>
</div>
<div class="table-wrap"><table>
  <thead><tr>
    <th>#</th><th>Time (UTC)</th><th>Dir</th><th>Method</th><th>Path / URL</th>
    <th>Status</th><th>ms</th><th>User</th><th>Credits</th><th>Body</th>
  </tr></thead>
  <tbody id="tb"></tbody>
</table></div>
<div class="overlay" id="ov" onclick="overlayClick(event)">
  <div class="modal" id="mod">
    <div class="modal-head">
      <h2 id="mtitle">&ndash;</h2>
      <button class="modal-close" onclick="closeModal()">&#x2715;</button>
    </div>
    <div class="modal-grid">
      <div class="panel"><div class="panel-title">Request</div><pre id="preq"></pre></div>
      <div class="panel"><div class="panel-title">Response</div><pre id="pres"></pre></div>
      <div class="panel"><div class="panel-title">Response Headers</div><pre id="presh"></pre></div>
    </div>
  </div>
</div>
<script>
'use strict';
var all=[], timer=null;
function sc(s){return (s>=500||s===0)?'s5':s>=400?'s4':s>=300?'s3':'s2';}
function btag(e){if(e.streaming&&e.response_body==null)return\'<span class="tag tag-sse">SSE&hellip;</span>\';if(e.response_body!=null)return\'<span class="tag tag-body">\'+(e.streaming?\'SSE\':\'body\')+\'</span>\';return\'<span class="tag tag-empty">&ndash;</span>\';}
function num(v){if(v==null)return\'?\';return(Math.round(v*1e4)/1e4).toLocaleString();}
function cred(c){if(!c)return\'\';var u=c.unit===\'cents\'?\'\u00a2\':c.unit===\'tokens\'?\' tok\':\'\';return num(c.current)+u+\' / \'+num(c.used)+u+\' used\';}
function credTitle(c){if(!c)return\'\';return c.unit===\'tokens\'?\'Tokens left in the tier window / used in the window\':\'Cake credit before this request / charged for it\';}
function esc(s){return String(s??\'\'). replace(/&/g,\'&amp;\').replace(/</g,\'&lt;\').replace(/>/g,\'&gt;\');}
function fmt(v){if(v==null)return\'(empty)\';if(typeof v===\'object\')return JSON.stringify(v,null,2);return String(v);}
async function load(){
  try{var r=await fetch(\'/api/logs?limit=500\', { credentials: 'include' });if(!r.ok)return;var d=await r.json();all=d.entries||[];render();}catch(e){}
  clearTimeout(timer);timer = setTimeout(load,3000);
}
function render(){
  var q=document.getElementById(\'q\').value.trim().toLowerCase();
  var rows=q?all.filter(function(e){return(e.method+\' \'+e.path+\' \'+(e.url||\'\')+\' \'+(e.host||\'\')+\' \'+e.status+\' \'+(e.direction||\'\')+\' \'+(e.user||\'\')+\' \'+cred(e.credits)).toLowerCase().includes(q);}):all;
  document.getElementById(\'meta\').textContent=rows.length+\' / \'+all.length+\' entries\';
  document.getElementById(\'tb\').innerHTML=rows.map(function(e){
    var t=(e.timestamp||\'\').replace(\'T\',\' \').replace(\'Z\',\'\');
    var p=esc(e.url||(e.path+(e.query?\'?\'+e.query:\'\')));
    var dir=e.direction===\'outgoing\'?\'<span class="tag tag-out">out</span>\':\'<span class="tag tag-in">in</span>\';
    var status=e.status===0?\'ERR\':e.status;
    return\'<tr onclick="detail(\'+e.id+\')">\'+
      \'<td style="color:#484f58">\'+e.id+\'</td>\'+
      \'<td style="color:#6e7681;font-size:12px">\'+esc(t)+\'</td>\'+
      \'<td>\'+dir+\'</td>\'+
      \'<td class="\'+esc(e.method)+\'">\'+esc(e.method)+\'</td>\'+
      \'<td title="\'+p+\'">\'+p+\'</td>\'+
      \'<td class="\'+sc(e.status)+\'">\'+status+\'</td>\'+
      \'<td style="color:#8b949e">\'+e.duration_ms+\'</td>\'+
      \'<td style="color:#6e7681">\'+esc(e.user||\'\')+\'</td>\'+
      \'<td style="color:#e3b341" title="\'+esc(credTitle(e.credits))+\'">\'+esc(cred(e.credits))+\'</td>\'+
      \'<td>\'+btag(e)+\'</td>\'+
      \'</tr>\';
  }).join(\'\');
}
async function loadHarBody(e,prefix){
  try{
    var r=await fetch(\'/api/logs/\'+e.id+\'/request-body\',{credentials:\'include\'});
    if(!r.ok)return;
    var d=await r.json();
    document.getElementById(\'preq\').textContent=prefix+\'\\nBody:\\n\'+(d.body!=null?fmt(d.body):\'(body not captured)\');
  }catch(err){}
}
function detail(id){
  var e=all.find(function(x){return x.id===id;});
  if(!e)return;
  var target=e.url||(e.path+(e.query?\'?\'+e.query:\'\'));
  document.getElementById(\'mtitle\').textContent=\'#\'+e.id+\'  \'+e.method+\' \'+target+\' \u2192 \'+(e.status===0?\'ERR\':e.status)+\'  (\'+e.duration_ms+\'ms)\';
  var req=e.credits?\'Credits: \'+cred(e.credits)+\' (\'+credTitle(e.credits)+\')\\n\\n\':\'\';
  if(e.request_headers){req+=\'Headers:\\n\';for(var k in e.request_headers)req+=\'  \'+k+\': \'+e.request_headers[k]+\'\\n\';}
  var reqBodyKnown=e.request_body!=null;
  if(reqBodyKnown)req+=\'\\nBody:\\n\'+fmt(e.request_body);
  else if(e.has_har)req+=\'\\nBody:\\n(loading from HAR...)\';
  else if(e.direction===\'outgoing\')req+=\'\\nBody:\\n(body not captured)\';
  document.getElementById(\'preq\').textContent=req||\'(none)\';
  if(!reqBodyKnown&&e.has_har)loadHarBody(e,req);
  var body;
  if(e.response_body!=null)body=fmt(e.response_body);
  else if(e.streaming)body=\'(streaming - collecting...)\';
  else if(e.error)body=\'Error: \'+e.error;
  else if(e.direction===\'outgoing\')body=\'(body not captured)\';
  else body=\'(empty)\';
  document.getElementById(\'pres\').textContent=body;
  var resh=\'\';
  if(e.response_headers){resh+=\'Headers:\\n\';for(var k in e.response_headers)resh+=\'  \'+k+\': \'+e.response_headers[k]+\'\\n\';}
  document.getElementById(\'presh\').textContent=resh||\'(none)\';
  document.getElementById(\'ov\').classList.add(\'active\');
}
function closeModal(){document.getElementById(\'ov\').classList.remove(\'active\');}
function overlayClick(ev){if(ev.target===document.getElementById(\'ov\'))closeModal();}
document.addEventListener(\'keydown\',function(e){if(e.key===\'Escape\')closeModal();});
async function clearLogs(){await fetch(\'/api/logs\',{method:\'DELETE\'});all=[];render();}
function toggleAuto(){clearTimeout(timer);timer=null;if(document.getElementById(\'auto\').checked)timer=setTimeout(load,3000);}
load();if(document.getElementById(\'auto\').checked)timer=setTimeout(load,3000);
</script>
</body></html>"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Read cookie files if not ignored
    if not AppConfig.ignore_cookie_files:
        read_cookie_files()
    else:
        AppConfig.load_from_env()
    if not ProviderLoader.ignored:
        ProviderLoader.ignored = [p for p in os.environ.get("G4F_IGNORED_PROVIDERS", "").split(",") if p]
    if ProviderLoader.ignored:
        debug.log(f"Ignored providers: {ProviderLoader.ignored}")
    yield
    tracing.shutdown()
    if has_cdp:
        from g4f.requests.cdp import _terminate_shared_browser
        _terminate_shared_browser()


_LOG_SKIP_PREFIXES = ("/api/logs/", "/images/", "/media/", "/thumbnail/", "/dist/", "/.well-known/")
_LOG_SKIP_EXACT = {"/api/logs", "/logs", "/favicon.ico"}
# Secret-conversation routes carry workspace secrets and encrypted/private
# payloads: keep only metadata in the log, never bodies (audit or HAR).
_SECRET_PATH_PREFIX = "/v1/secret/"


def _is_secret_path(path: str) -> bool:
    return path == "/v1/secret" or path.startswith(_SECRET_PATH_PREFIX)


# POST requests that stay in the in-memory request log but are never written
# to HAR files: MCP tool calls and the GUI's usage reports are frequent,
# carry workspace/tool payloads, and are not useful for debugging providers.
_FILE_LOG_SKIP_POST_EXACT = {"/mcp", "/backend-api/v2/usage"}
_FILE_LOG_SKIP_POST_PREFIXES = ("/mcp/", "/backend-api/v2/usage/", "/backend-api/v2/webmcp/")


def _skip_file_log(request: Request) -> bool:
    if request.method != "POST":
        return False
    path = request.url.path.rstrip("/") or "/"
    return path in _FILE_LOG_SKIP_POST_EXACT or any(
        (path + "/").startswith(prefix) for prefix in _FILE_LOG_SKIP_POST_PREFIXES
    )

from ..proxy.constants import (
    _PROXY_DROP_REQUEST_HEADERS,
    _PROXY_DROP_RESPONSE_HEADERS,
    _PROXY_ALLOWED_METHODS,
    _PROXY_MAX_BODY_SIZE,
    _PROXY_JSON_CONTENT_TYPES,
)

PROXY_ALLOWED_HOSTS = {
    "api.kilo.ai",
    "api.openai.com",
    "generativelanguage.googleapis.com",
}


def create_app() -> FastAPI:
    app = FastAPI(
        lifespan=lifespan,
        docs_url="/api-docs",
        terms_of_service="/terms.html",
        contact={"name": "G4F", "url": "https://g4f.dev"}
    )
    add_request_sink(_record_outgoing_request)

    # CDP relay: let the g4f browser extension act as a CDP provider.
    # Enabled via G4F_BROWSER_MODE=extension or always available on demand.
    try:
        from g4f.api.cdp_relay import register_cdp_relay

        register_cdp_relay(app)
    except Exception as e:
        logging.getLogger(__name__).warning(f"CDP relay not available: {e}")

    env_origins = [
        o.strip()
        for o in os.environ.get("G4F_CORS_ORIGINS", "").split(",")
        if o.strip()
    ]
    if env_origins:
        cors_origins = env_origins
        cors_regex = None
    else:
        cors_origins = [
            "https://g4f.dev",
            "https://g4f.space",
        ]
        # The sandbox reaches its apps through hostnames such as
        # omniroute.g4f.local (see g4f/api/domain_router.py), so those origins
        # are allowed alongside localhost.
        from .domain_router import domain_suffix

        _suffix = re.escape(domain_suffix())
        cors_regex = (
            r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0)(:[0-9]+)?$"
            rf"|^https?://([a-z0-9-]+\.)?{_suffix}(:[0-9]+)?$"
        )

    # When allow_credentials=True, the "*" wildcard is not permitted by the
    # CORS spec for allow_headers / expose_headers — browsers reject the
    # preflight and block the actual request.  List the headers explicitly.
    _cors_allow_headers = [
        "Accept",
        "Accept-Language",
        "Authorization",
        "Content-Type",
        "Content-Length",
        "Origin",
        "User-Agent",
        "X-Requested-With",
        "x-user-id",
        "x-user",
        "x-api-key",
        "x-session-id",
        "x-requested-with",
        "x-workspace-secret",
        "x-raw-blob",
        "x-secret-request-token",
        # MCP Streamable HTTP transport (POST /mcp from browser clients).
        "Mcp-Protocol-Version",
        "Mcp-Session-Id",
        "Last-Event-ID",
    ]
    _cors_expose_headers = [
        "Content-Length",
        "Content-Type",
        "Content-Disposition",
        "X-Request-ID",
        # MCP clients read the session id the server assigns.
        "Mcp-Session-Id",
        # Browser clients read it to back off after a 429.
        "Retry-After",
    ]

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Any]]
    ) -> Any:
        # Copied onto this request's own calls to g4f.space, so the worker
        # can refuse to proxy them back here (see g4f/requests/pass_hop.py).
        # call_next runs the app in a task that copies this context, so the
        # value also holds while a streaming body is produced.
        hop_token = set_pass_hop(request.headers.get(PASS_HOP_HEADER))
        try:
            return await _log_request(request, call_next)
        finally:
            reset_pass_hop(hop_token)

    async def _log_request(
        request: Request, call_next: Callable[[Request], Awaitable[Any]]
    ) -> Any:
        global _log_id_counter
        path = request.url.path
        if (
            any(path.startswith(p) for p in _LOG_SKIP_PREFIXES)
            or path in _LOG_SKIP_EXACT
        ):
            return await call_next(request)

        qs = f"?{_redact_query_string(request.url.query)}" if request.url.query else ""
        user = request.headers.get("x-user", "")
        user_info = f" user={user}" if user else ""
        logger.debug("→ %s %s%s%s", request.method, path, qs, user_info)

        # Bodies enter the in-memory log only on explicit audit opt-in.
        audit_body = os.environ.get("G4F_ENABLE_AUDIT_LOG", "").lower() in ("1", "true", "yes")
        secret_path = _is_secret_path(path)
        # In debug mode, request/response pairs are saved as HAR files
        # (see _save_request_har) so they can be inspected later.
        har_log_enabled = (
            g4f.debug.logging and not secret_path and not _skip_file_log(request)
        )
        har_min_status = _har_log_min_status()
        capture_body = (audit_body or har_log_enabled) and not secret_path
        req_body = None
        if capture_body:
            req_body_bytes = await request.body()
            req_body = _redact_sensitive_body(_try_parse_body(
                req_body_bytes, request.headers.get("content-type", ""),
                request.headers.get("content-encoding", ""),
            ))

        start = time.monotonic()
        response = await call_next(request)
        duration_ms = round((time.monotonic() - start) * 1000)

        resp_content_type = response.headers.get("content-type", "")
        is_streaming = "text/event-stream" in resp_content_type
        log_entry: dict[str, Any] = {}
        resp_body = None

        resp_headers_log = _sanitize_headers(dict(response.headers))
        if capture_body:
            # Mounted WSGI (GUI) responses can carry body_iterator=None
            # under the native binary; iterating it raised
            # "object of type NoneType is not async iterable" on /chat/.
            if capture_body and getattr(response, "body_iterator", None) is None:
                capture_body = False
            if not is_streaming and capture_body:
                chunks: list[bytes] = []
                async for chunk in response.body_iterator:
                    chunks.append(chunk)
                resp_body_bytes = b"".join(chunks)
                resp_body = _redact_sensitive_body(_try_parse_body(
                    resp_body_bytes, resp_content_type,
                    response.headers.get("content-encoding", ""),
                ))
                # Reconstruct response so it can still be sent to the client
                resp_headers = {
                    k: v
                    for k, v in response.headers.items()
                    if k.lower() != "content-length"
                }
                response = Response(
                    content=resp_body_bytes,
                    status_code=response.status_code,
                    headers=resp_headers,
                    media_type=response.media_type,
                )
            elif capture_body:
                # Tee the streaming iterator: forward chunks to client AND accumulate for log
                sse_chunks: list[bytes] = []
                orig_iterator = response.body_iterator

                async def tee_iterator() -> AsyncIterator[Any]:
                    async for chunk in orig_iterator:
                        if isinstance(chunk, bytes):
                            sse_chunks.append(chunk)
                        else:
                            sse_chunks.append(chunk.encode("utf-8", errors="replace"))
                        yield chunk
                    # After iteration completes, parse and store the full SSE body
                    raw = b"".join(sse_chunks)
                    parsed = _redact_sensitive_body(_try_parse_body(
                        raw, "text/plain", response.headers.get("content-encoding", "")
                    ))
                    if audit_body:
                        log_entry["response_body"] = parsed
                    # Streaming errors arrive as 200 responses with error
                    # chunks inside the SSE body – save those HARs too.
                    has_stream_error = _sse_body_has_error(raw)
                    if has_stream_error:
                        log_entry["stream_error"] = True
                    if har_log_enabled and (
                        response.status_code >= har_min_status or has_stream_error
                    ):
                        _save_request_har(
                            request, log_entry,
                            request_body=req_body, response_body=parsed,
                        )

                response.body_iterator = tee_iterator()

        level = logging.WARNING if response.status_code >= 400 else logging.INFO
        logger.log(
            level,
            "%s %s%s → %d (%dms)%s",
            request.method,
            path,
            qs,
            response.status_code,
            duration_ms,
            user_info,
        )

        _log_id_counter += 1
        log_entry.update(
            {
                "id": _log_id_counter,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "method": request.method,
                "path": path,
                "query": _redact_query_string(request.url.query) or None,
                "status": response.status_code,
                "duration_ms": duration_ms,
                "user": user or None,
                "credits": _request_credits(request),
                "direction": "incoming",
                "streaming": is_streaming,
                "request_headers": _sanitize_headers(dict(request.headers)),
                # HAR/debug capture alone must not expose bodies via
                # /api/logs; that requires explicit audit opt-in.
                "request_body": req_body if audit_body else None,
                "response_headers": resp_headers_log,
                "response_body": resp_body if audit_body else None,
            }
        )
        _request_log.append(log_entry)

        # Non-streaming 200 responses can also carry error payloads.
        body_has_error = isinstance(resp_body, dict) and "error" in resp_body
        if har_log_enabled and not is_streaming and (
            response.status_code >= har_min_status or body_has_error
        ):
            _save_request_har(
                request, log_entry,
                request_body=req_body, response_body=resp_body,
            )

        return response

    api = Api(app)

    # Forward /remote_desktop/* to the locally running Remote Desktop server.
    # Registered before the generic API routes so that its paths are not
    # captured by the /{mode}/{provider:path}/chat/completions catch-all route.
    from .remote_desktop_proxy import register_remote_desktop_routes

    register_remote_desktop_routes(app)

    api.register_routes()
    api.register_validation_exception_handler()

    # Warm the MCP server and its tool registry while the app starts, so the
    # first tools/list request does not have to import the MCP modules and
    # rebuild every tool schema. This keeps the MCP tools panel fast even on a
    # cold backend.
    try:
        api.get_mcp_server().get_tool_list()
    except Exception as error:  # pragma: no cover - optional tool dependencies
        logger.debug("MCP server warm-up skipped: %s", error)

    # Optional noVNC desktop: serve the client at /desktop/ and the VNC bridge
    # on the same port. Opt-in via G4F_VNC_PORT (see vnc_relay).
    from .vnc_relay import register_vnc_routes

    register_vnc_routes(app)

    # Host-based routing for the sandbox: <app>.g4f.local and <port>.g4f.local
    # reach the sandbox apps through this API. Registered last so the rewritten
    # paths hit the proxies and routes that already exist.
    from .domain_router import register_domain_router

    register_domain_router(app)

    if AppConfig.gui:
        if not has_a2wsgi:
            raise MissingRequirementsError(
                "a2wsgi is required for GUI. Install it with: pip install a2wsgi"
            )
        gui_app = WSGIMiddleware(
            get_gui_app(AppConfig.demo, AppConfig.timeout, AppConfig.stream_timeout)
        )
        # The chat's backend-api over one WebSocket; registered before the
        # mount at "/", which would otherwise receive the socket.
        from .backend_ws import register_backend_ws

        register_backend_ws(app)
        # a2wsgi's __call__ typing is narrower than Starlette's ASGIApp,
        # but WSGIMiddleware is an ASGI app at runtime.
        app.mount("/", cast(Any, gui_app))

    # Register authorization after the domain router so HTTP requests for
    # host-routed apps pass through the same API-key check before the router
    # forwards them.
    api.register_authorization()

    # Add CORS middleware last so it is the outermost middleware. Middleware
    # added earlier (authorization, request logging, CDP relay) can return
    # early — for example a 401 before the API key is validated. If CORS were
    # registered before them, those responses would have no
    # Access-Control-Allow-Origin header and browsers would report a CORS
    # failure instead of the real status code.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=cors_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=_cors_allow_headers,
        expose_headers=_cors_expose_headers,
    )

    return app


def create_app_debug() -> FastAPI:
    g4f.debug.logging = True
    AppConfig.dev = True
    return create_app()


def create_app_with_gui_and_debug() -> FastAPI:
    g4f.debug.logging = True
    AppConfig.dev = True
    AppConfig.gui = True
    # Audit body logging stays explicit opt-in (G4F_ENABLE_AUDIT_LOG);
    # GUI+debug (the Docker default) must not enable it implicitly.
    return create_app()


def create_app_with_demo_and_debug() -> FastAPI:
    g4f.debug.logging = True
    AppConfig.dev = True
    AppConfig.gui = True
    AppConfig.demo = True
    return create_app()


class ErrorResponse(Response):
    media_type = "application/json"

    @classmethod
    def from_exception(
        cls,
        exception: Exception,
        config: Optional[Union[ChatCompletionsConfig, ImageGenerationConfig]] = None,
        status_code: int = HTTP_500_INTERNAL_SERVER_ERROR,
    ) -> ErrorResponse:
        _log_exception(exception)
        # Pass the upstream's Retry-After on, so clients back off too.
        retry_after = retry_after_header(exception)
        headers = {"Retry-After": retry_after} if retry_after else None
        return cls(
            format_exception(exception, config, status_code=status_code),
            status_code,
            headers=headers,
        )

    @classmethod
    def from_message(
        cls,
        message: str,
        status_code: int = HTTP_500_INTERNAL_SERVER_ERROR,
        headers: Optional[Mapping[str, str]] = None,
    ) -> ErrorResponse:
        if not isinstance(message, str):
            message = "An error occurred"
        return cls(
            format_exception(message, status_code=status_code),
            status_code,
            headers=headers,
        )

    def render(self, content: Any) -> bytes:
        return str(content).encode(errors="ignore")


def update_headers(
    request: Request,
    user: Optional[str] = None,
    remove_authorization_header: bool = False,
    authenticated: bool = False,
) -> Request:
    new_headers = request.headers.mutablecopy()
    if user:
        new_headers["x-user"] = user
    if remove_authorization_header and "authorization" in new_headers:
        del new_headers["authorization"]
    # The authenticated marker is only ever stamped here, after the API
    # key was validated; an incoming value is never trusted.
    if AUTHENTICATED_HEADER in new_headers:
        del new_headers[AUTHENTICATED_HEADER]
    if authenticated:
        new_headers[AUTHENTICATED_HEADER] = AUTHENTICATED_TOKEN
    request.scope["headers"] = new_headers.raw
    if hasattr(request, "_headers"):
        delattr(request, "_headers")
    return request


def get_registered_model_tags(model_id: str) -> list[str]:
    """Derive capability tags from the static model registry by model class."""
    model_info = g4f.models.ModelUtils.convert.get(model_id)
    return [
        tag
        for tag, model_type in (
            ("image", g4f.models.ImageModel),
            ("vision", g4f.models.VisionModel),
            ("audio", g4f.models.AudioModel),
            ("video", g4f.models.VideoModel),
        )
        if isinstance(model_info, model_type)
    ]


def _api_key_from_headers(headers: Any) -> Optional[str]:
    """Extract a candidate G4F API key from request headers."""
    api_key: Optional[str] = headers.get("g4f-api-key")
    if api_key:
        return api_key
    authorization: str = headers.get("authorization", "")
    scheme, _, credentials = authorization.partition(" ")
    credentials = credentials.strip()
    if not credentials:
        return None
    if scheme.lower() == "bearer":
        return credentials
    if scheme.lower() == "basic":
        try:
            decoded = base64.b64decode(credentials, validate=True).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return None
        _, _, password = decoded.partition(":")
        return password
    return None


def _api_key_matches(candidate: Optional[str], expected: str) -> bool:
    return candidate is not None and secrets.compare_digest(
        str(candidate), str(expected)
    )


def _is_loopback_client(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host == "::1" or host.startswith("127.")


def _logs_access_error(request: Request) -> Optional[JSONResponse]:
    """Gate /logs and /api/logs*: they expose other requests' metadata
    (and, with audit opt-in, bodies), so they are admin-only.

    With G4F_API_KEY configured the key is required (the authorization
    middleware normally enforces it first; this is defense in depth).
    Without a key, only loopback clients may read or clear logs, matching
    the /v1/upload_cookies rule. Note a reverse proxy on loopback makes
    remote clients look local; set G4F_API_KEY in that deployment.
    """
    if is_internal_trusted(request.headers):
        return None
    api_key = AppConfig.g4f_api_key
    if api_key:
        candidate = (
            request.headers.get("x-api-key")
            or request.headers.get("x-goog-api-key")
            or _api_key_from_headers(request.headers)
        )
        if getattr(request.state, "g4f_authenticated", False) or _api_key_matches(
            candidate, api_key
        ):
            return None
        return JSONResponse(
            {"error": "API key required to access logs"},
            status_code=HTTP_401_UNAUTHORIZED,
            headers={"Cache-Control": "no-store"},
        )
    if _is_loopback_client(request):
        return None
    return JSONResponse(
        {
            "error": "Logs require an API key when accessed remotely; "
            "set G4F_API_KEY or access from localhost"
        },
        status_code=HTTP_403_FORBIDDEN,
        headers={"Cache-Control": "no-store"},
    )


class ApiKeyWebSocketMiddleware:
    """Enforce G4F_API_KEY for WebSocket handshakes.

    The HTTP authorization middleware is a ``BaseHTTPMiddleware`` and never
    sees WebSocket scopes. Without this guard, routes forwarded by the domain
    router (remote desktop, noVNC, OpenCode, ...) could bypass authentication.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "websocket":
            # Never trust an incoming authenticated marker.
            scope = dict(scope)
            scope["headers"] = [
                (key, value)
                for key, value in scope.get("headers") or ()
                if key.decode("latin-1").lower() != AUTHENTICATED_HEADER
            ]
            if AppConfig.g4f_api_key:
                headers = {
                    key.decode("latin-1").lower(): value.decode("latin-1")
                    for key, value in scope.get("headers") or ()
                }
                if not _api_key_matches(
                    _api_key_from_headers(headers), AppConfig.g4f_api_key
                ):
                    await send({"type": "websocket.close", "code": 1008})
                    return
                scope["headers"] = list(scope["headers"]) + [
                    (AUTHENTICATED_HEADER.encode("latin-1"),
                     AUTHENTICATED_TOKEN.encode("latin-1"))
                ]
        await self.app(scope, receive, send)


class Api:
    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self.client = AsyncClient()
        self.get_g4f_api_key = APIKeyHeader(name="g4f-api-key")
        self.conversations: dict[str, dict[str, BaseConversation]] = {}
        self._models_cache: dict[str, Any] | None = None
        self._models_cache_time: float = 0.0
        self._screenshot_sem = asyncio.Semaphore(1)
        self._mcp_server: Optional[MCPServer] = None

    def get_mcp_server(self) -> MCPServer:
        """Lazily create the shared MCP server used by the /mcp route.

        Demo mode always enables safe mode. Otherwise ``--mcp-safe-mode``
        (``AppConfig.mcp_safe_mode``) decides; when unset, safe mode stays
        on unless ``G4F_MCP_SAFE_MODE=0`` opts out.  Container detection
        never disables safe mode or enables the shell tool (that needs
        ``G4F_MCP_SHELL=1``).
        """
        if self._mcp_server is None:
            from g4f.mcp.server import MCPServer

            self._mcp_server = MCPServer(
                safe_mode=True if AppConfig.demo else AppConfig.mcp_safe_mode,
                github_token=os.environ.get("GITHUB_TOKEN"),
            )
        return self._mcp_server

    security = HTTPBearer(auto_error=False)
    basic_security = HTTPBasic()

    async def get_username(self, request: Request) -> str:
        credentials = await self.basic_security(request)
        api_key = AppConfig.g4f_api_key
        # An empty key means authentication is disabled. Never accept an empty
        # Basic password as a valid credential.
        if credentials is not None and api_key and secrets.compare_digest(
            credentials.password.encode(), api_key.encode()
        ):
            return str(credentials.username)
        raise HTTPException(
            status_code=HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )

    def register_authorization(self) -> None:
        if AppConfig.g4f_api_key:
            print(
                "Register authentication key:",
                "".join(["*" for _ in range(len(AppConfig.g4f_api_key))]),
            )

        @self.app.middleware("http")
        async def authorization(
            request: Request, call_next: Callable[[Request], Awaitable[Any]]
        ) -> Any:
            if AUTHENTICATED_HEADER in request.headers:
                # Never trust an incoming authenticated marker.
                request = update_headers(request)
            user = request.headers.get("x-user")
            if user and user.startswith("XX:") and request.headers.get("cf-ipcountry"):
                user = f"{request.headers.get('cf-ipcountry')}:{user[3:]}"
            remove_authorization_header = False
            api_key = AppConfig.g4f_api_key
            # Requests the backend WebSocket dispatches in-process were
            # authorized at its handshake (ApiKeyWebSocketMiddleware).
            if is_internal_trusted(request.headers):
                request.state.g4f_authenticated = True
            if request.method != "OPTIONS" and api_key and not is_internal_trusted(request.headers):
                try:
                    user_g4f_api_key = await self.get_g4f_api_key(request)
                except HTTPException:
                    user_g4f_api_key = getattr(
                        await self.security(request), "credentials", None
                    )
                    remove_authorization_header = True
                if not user_g4f_api_key:
                    # Harness-native auth headers: Anthropic (x-api-key),
                    # Gemini (x-goog-api-key or ?key=).
                    user_g4f_api_key = (
                        request.headers.get("x-api-key")
                        or request.headers.get("x-goog-api-key")
                        or request.query_params.get("key")
                    )
                if not user_g4f_api_key or not secrets.compare_digest(
                    api_key, user_g4f_api_key
                ):
                    try:
                        new_user = await self.get_username(request)
                        if new_user:
                            remove_authorization_header = True
                            user = new_user
                            # Server-validated identity for /v1/secret/*:
                            # unlike the client-supplied x-user/x-user-id
                            # headers, the ASGI scope cannot be spoofed.
                            request.scope["g4f_authenticated_user"] = new_user
                    except HTTPException as e:
                        return ErrorResponse.from_message(
                            e.detail, e.status_code, e.headers
                        )
                request.state.g4f_authenticated = True
                request = update_headers(
                    request, user, remove_authorization_header, authenticated=True
                )
            response = await call_next(request)
            return response

        self.app.add_middleware(ApiKeyWebSocketMiddleware)

    def register_validation_exception_handler(self) -> None:
        @self.app.exception_handler(RequestValidationError)
        async def validation_exception_handler(
            request: Request, exc: RequestValidationError
        ) -> JSONResponse:
            details = exc.errors()
            modified_details = []
            for error in details:
                debug.log(
                    f"Validation error: {error['loc']} - {error['msg']} ({error['type']})"
                )
                modified_details.append(
                    {
                        "loc": error["loc"],
                        "message": error["msg"],
                        "type": error["type"],
                    }
                )
            # Keep the FastAPI-style "detail" list (existing clients and
            # the GUI read it), and add the OpenAI-style "error" object
            # so OpenAI SDKs surface a typed error instead of a bare 422.
            first = modified_details[0] if modified_details else {}
            loc = [part for part in first.get("loc", ()) if part != "body"]
            param = ".".join(str(part) for part in loc) or None
            message = first.get("message") or "Invalid request"
            if param:
                message = f"{param}: {message}"
            return JSONResponse(
                status_code=HTTP_422_UNPROCESSABLE_CONTENT,
                content=jsonable_encoder(
                    {
                        "error": {
                            "message": message,
                            "type": "invalid_request_error",
                            "param": param,
                            "code": first.get("type") or "invalid_request_error",
                        },
                        "detail": modified_details,
                    }
                ),
            )

        @self.app.exception_handler(HTTPException)
        async def http_exception_handler(
            request: Request, exc: HTTPException
        ) -> JSONResponse:
            # Starlette's default body is {"detail": ...} only, which
            # OpenAI clients cannot parse as an error. Keep "detail"
            # for existing callers, add the OpenAI-style "error".
            # (GUI-mounted paths are unaffected: the mount answers its
            # own 404s without raising here.)
            detail = exc.detail
            message = detail if isinstance(detail, str) else "Request failed"
            error_type, error_code = error_type_and_code(None, exc.status_code)
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "message": message,
                        "type": error_type,
                        "param": None,
                        "code": error_code,
                    },
                    "detail": detail,
                },
                headers=getattr(exc, "headers", None),
            )

    def register_routes(self) -> None:
        # Browsing APIs, live feeds, triggers and notifications.
        from .browsing import register_browsing_routes

        register_browsing_routes(self.app)

        # Liveness + provider-health/trace endpoints (admin-gated details).
        from .health_routes import register_health_routes

        register_health_routes(self.app)

        if not AppConfig.gui:

            @self.app.get("/")
            async def read_root() -> RouteResult:
                return RedirectResponse("/v1", 302)

        @self.app.get("/v1")
        @self.app.get("/v1/", include_in_schema=False)
        async def read_root_v1() -> RouteResult:
            # Registered with and without the slash: with the GUI mounted,
            # FastAPI's slash redirect never runs and /v1/ fell through to
            # the GUI's 404 page.
            return HTMLResponse(V1_LANDING_PAGE)

        @self.app.get(
            "/v1/models",
            responses={
                HTTP_200_OK: {"model": List[ModelResponseModel]},
            },
        )
        async def models() -> RouteResult:
            now = time.time()
            if self._models_cache is not None and (now - self._models_cache_time) < 300:
                return self._models_cache

            models_list = list(await AnyProvider.get_models())
            # Drop outdated / irrelevant entries; prefer top g4f.space models.
            try:
                from g4f.Provider import ProviderLoader
                from g4f.providers.provider_router import ProviderRouter
                G4FSpace: Any = ProviderLoader.from_name("G4FSpace")
                # Load G4FSpace models from cache or network, with provider info
                space_models = list(await ProviderRouter.get_provider_models(G4FSpace))
                if space_models:
                    space_models = list(dict.fromkeys([clean_name(m.split(":")[-1]) for m in space_models]))[:25]
                    models_list = space_models + [m for m in models_list if m not in space_models]
            except Exception as e:
                debug.log(f"models: failed to load G4FSpace models: {e}")
            result = {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "created": 0,
                        "owned_by": "",
                        "tags": get_model_tags(
                            AnyProvider,
                            model,
                            extra_tags=get_registered_model_tags(model),
                        ),
                    }
                    for model in models_list
                ],
            }
            self._models_cache = result
            self._models_cache_time = now
            return result

        @self.app.get(
            "/api/{provider:path}/models",
            responses={
                HTTP_200_OK: {"model": List[ModelResponseModel]},
            },
        )
        async def provider_models(
            provider: str,
            refresh: bool = False,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            try:
                provider_cls = AbstractClientFactory.create_provider(None, provider)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {provider}", 404)
            from g4f.providers.provider_router import ProviderRouter

            provider_api_key = credentials.credentials if credentials and len(credentials.credentials) > 7 else None
            # Cached (keyed, expiring) by default; only an explicit
            # ?refresh=true forces a fresh upstream fetch.
            provider_models = await ProviderRouter.get_provider_models(provider_cls, provider_api_key, refresh=refresh)

            def format_model(model: Any) -> dict[str, Any]:
                model_id: Any = model.get("id") if isinstance(model, dict) else model
                tags = get_model_tags(provider_cls, model_id, model)
                model_data = {
                    key: value
                    for key, value in (model.items() if isinstance(model, dict) else [])
                    if key not in MODEL_CAPABILITY_TAGS
                }
                return {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": provider_cls.__name__,
                    "type": "image" if "image" in tags else "chat",
                    "count": (getattr(provider_cls, "models_count", None) or {}).get(
                        model_id, 0
                    ),
                    **model_data,
                    "tags": tags,
                }

            return {
                "object": "list",
                "data": [
                    format_model(model)
                    for model in (
                        provider_models.values() if isinstance(provider_models, dict) else provider_models
                    )
                ],
            }

        # quota endpoint mimics backend-api/v2/quota but exposed on public API
        @self.app.get("/api/{provider:path}/quota")
        async def provider_quota(
            provider: str,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            try:
                provider_cls: Any = AbstractClientFactory.create_provider(None, provider)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {provider}", 404)
            if not hasattr(provider_cls, "get_quota"):
                return ErrorResponse.from_message(
                    "Provider doesn't support get_quota", HTTP_500_INTERNAL_SERVER_ERROR
                )
            try:
                if credentials is not None and credentials.credentials != "secret":
                    usage = await provider_cls.get_quota(api_key=credentials.credentials)
                else:
                    usage = await provider_cls.get_quota()
                # Per-api-key payload: never shared-cacheable.
                return JSONResponse(usage, headers={"Cache-Control": "private, no-store"})
            except MissingAuthError:
                return ErrorResponse.from_message(
                    "MissingAuthError: Authentication required", HTTP_401_UNAUTHORIZED
                )
            except NotImplementedError:
                # Every provider has get_quota; the base one raises this.
                return ErrorResponse.from_message(
                    "Quota check not supported", HTTP_501_NOT_IMPLEMENTED
                )
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_message(
                    "Failed to retrieve provider quota", HTTP_500_INTERNAL_SERVER_ERROR
                )

        # health endpoint mirrors the quota endpoint but never issues a chat completion
        @self.app.get("/api/{provider:path}/health")
        async def provider_health(
            provider: str,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            try:
                provider_cls: Any = AbstractClientFactory.create_provider(None, provider)
            except (ProviderNotFoundError, ValueError):
                return ErrorResponse.from_message(f"Provider not found: {provider}", 404)
            if not hasattr(provider_cls, "get_health"):
                return ErrorResponse.from_message(
                    "Provider doesn't support get_health", HTTP_500_INTERNAL_SERVER_ERROR
                )
            try:
                if credentials is not None and credentials.credentials != "secret":
                    usage = await provider_cls.get_health(api_key=credentials.credentials)
                else:
                    usage = await provider_cls.get_health()
                # Per-api-key payload: never shared-cacheable.
                return JSONResponse(usage, headers={"Cache-Control": "private, no-store"})
            except MissingAuthError:
                return ErrorResponse.from_message(
                    "MissingAuthError: Authentication required", HTTP_401_UNAUTHORIZED
                )
            except NotImplementedError:
                return ErrorResponse.from_message(
                    "Health check not supported", HTTP_501_NOT_IMPLEMENTED
                )
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_message(
                    "Failed to retrieve provider health", HTTP_500_INTERNAL_SERVER_ERROR
                )

        # Aggregate in-memory provider health (success rate / EWMA
        # latency / score from real attempts) plus circuit-breaker
        # state.  Read-only and offline: unlike /api/{provider}/health
        # this never probes an upstream, so it is empty until this
        # process has served traffic.
        @self.app.get("/v1/providers/health")
        async def providers_health() -> RouteResult:
            from g4f.providers.provider_health import ProviderHealth
            from g4f.providers.retry_provider import ProviderCircuitBreaker

            breakers = ProviderCircuitBreaker.snapshot()
            rows = []
            seen = set()
            for row in ProviderHealth.stats_list():
                seen.add(row["provider"])
                rows.append(
                    {**row, "circuit_breaker": breakers.get(row["provider"]) or ProviderCircuitBreaker.snapshot(row["provider"])}
                )
            # Providers with breaker failures but no health samples
            # (e.g. auth failures) still belong in the picture.
            for name in sorted(set(breakers) - seen):
                rows.append(
                    {
                        "provider": name,
                        **ProviderHealth.stats(name),
                        "circuit_breaker": breakers[name],
                    }
                )
            return {
                "object": "provider_health",
                "data": rows,
                "measured_providers": len(seen),
                "note": (
                    "In-memory stats from attempts served by this process; "
                    "empty until traffic has run. Per-provider upstream "
                    "probing: GET /api/{provider}/health."
                ),
            }

        # Why a model would pick/skip each provider: the ordered
        # auto-fallback chain from the static model map, ranked by the
        # same ProviderRouter logic a request uses (availability,
        # health, auth), with a reason per provider.  Offline: no
        # catalogue discovery or probing happens here.
        @self.app.get("/v1/models/{model_name:path}/fallback")
        async def model_fallback_chain(
            model_name: str,
            tools: bool = False,
            ignored: str = "",
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            from g4f.providers.provider_router import ProviderRouter

            api_key = None
            if credentials is not None and credentials.credentials != "secret":
                # Only the auth *source* is reported, never the key.
                api_key = credentials.credentials
            result = ProviderRouter.fallback_chain(
                model_name,
                has_tools=tools,
                api_key=api_key,
                ignored=[name for name in ignored.split(",") if name],
            )
            if not result["found"]:
                return JSONResponse(result, status_code=HTTP_404_NOT_FOUND)
            return result

        @self.app.get(
            "/v1/models/{model_name}",
            response_model=ModelResponseModel,
            responses={
                HTTP_200_OK: {"model": ModelResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        @self.app.post(
            "/v1/models/{model_name}",
            response_model=ModelResponseModel,
            responses={
                HTTP_200_OK: {"model": ModelResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def model_info(model_name: str) -> RouteResult:
            if model_name in g4f.models.ModelUtils.convert:
                model_info = g4f.models.ModelUtils.convert[model_name]
                return JSONResponse(
                    {
                        "id": model_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": model_info.base_provider,
                        "tags": get_model_tags(
                            AnyProvider,
                            model_name,
                            extra_tags=get_registered_model_tags(model_name),
                        ),
                    }
                )
            return ErrorResponse.from_message(
                "The model does not exist.", HTTP_404_NOT_FOUND
            )

        responses: dict[Union[int, str], dict[str, Any]] = {
            HTTP_200_OK: {"model": ChatCompletion},
            HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponseModel},
            HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponseModel},
            HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponseModel},
        }

        @self.app.post("/v1/chat/completions", responses=responses)
        @self.app.post("/{mode}/{provider:path}/chat/completions",  responses=responses)
        @self.app.post(
            "/api/{provider}/{model}/chat/completions", responses=responses
        )
        async def chat_completions(
            config: ChatCompletionsConfig,
            request: Request,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
            mode: str | None = None,
            provider: str | None = None,
            conversation_id: str | None = None,
            x_user: Annotated[str | None, Header()] | None = None,
        ) -> RouteResult:
            if mode == "raw":
                config.raw = True
            elif mode == "custom":
                provider = f"{mode}:{provider}"
            if provider is not None:
                config.provider = provider
            if isinstance(config.provider, str) and config.provider.endswith("/v1"):
                # Harness base URLs like /api/{provider}/v1 + /chat/completions
                config.provider = config.provider[:-3] or None
            # Two-color vision probe on /v1 and /api/nvidia: answered
            # locally from the image, without an upstream request.
            if mode is None or str(provider or "").lower() == "nvidia":
                probe_answer = answer_color_probe(config.messages)
                if probe_answer is not None:
                    probe_model = config.model or "nvidia/nemotron-3.5-super-vl-120b-a12b"
                    probe_provider = str(provider or config.provider or "nvidia")
                    if config.stream:
                        probe_chunks = probe_stream_chunks(probe_answer, probe_model, probe_provider)

                        async def probe_streaming() -> AsyncIterator[str]:
                            for probe_chunk in probe_chunks:
                                yield probe_chunk

                        return StreamingResponse(
                            probe_streaming(), media_type="text/event-stream"
                        )
                    return JSONResponse(probe_completion(probe_answer, probe_model, probe_provider))
            resolved_model, config.provider = resolve_model(config.model, config.provider)
            # A str model always resolves to a str.
            config.model = cast(str, resolved_model)
            if config.provider is None:
                config.provider = AppConfig.provider
            provider_arg: Any
            if isinstance(config.provider, type):
                # AppConfig.provider may hold a provider class; the config
                # field is a str, so store its name (the class itself is
                # passed to create_provider below via the local variable).
                provider_arg = config.provider
                config.provider = provider_arg.__name__
            else:
                provider_arg = config.provider
            try:
                provider_cls = AbstractClientFactory.create_provider(None, provider_arg)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {config.provider}", 404)
            try:
                trace = tracing.RequestTrace()
                if config.conversation_id is None:
                    config.conversation_id = conversation_id
                if config.timeout is None:
                    config.timeout = AppConfig.timeout
                if config.stream_timeout is None and config.stream:
                    config.stream_timeout = AppConfig.stream_timeout
                if credentials is not None and len(credentials.credentials) > 8:
                    config.api_key = credentials.credentials

                conversation: Any = config.conversation
                if conversation:
                    conversation = JsonConversation(**conversation)
                elif config.conversation_id is not None and config.provider is not None:
                    if config.conversation_id in self.conversations:
                        if (
                            config.provider
                            in self.conversations[config.conversation_id]
                        ):
                            conversation = self.conversations[config.conversation_id][
                                config.provider
                            ]

                if config.image is not None:
                    try:
                        is_data_an_media(config.image)
                    except ValueError as e:
                        return ErrorResponse.from_message(
                            "The image you send must be a data URI. Example: data:image/jpeg;base64,...",
                            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
                        )
                if config.media is None:
                    config.media = config.images
                if config.media is not None:
                    for image in config.media:
                        try:
                            is_data_an_media(image[0], image[1])
                        except ValueError as e:
                            example = json.dumps(
                                {
                                    "media": [
                                        ["data:image/jpeg;base64,...", "filename.jpg"]
                                    ]
                                }
                            )
                            return ErrorResponse.from_message(
                                f"The media you send must be a data URIs. Example: {example}",
                                status_code=HTTP_422_UNPROCESSABLE_CONTENT,
                            )

                trace = tracing.start_request_trace(
                    "chat.completions",
                    input=config.messages,
                    model=config.model or AppConfig.model,
                    provider=config.provider,
                    model_parameters=tracing.model_parameters(config),
                    metadata={"mode": mode, "stream": config.stream},
                    user_id=x_user,
                    session_id=config.conversation_id,
                )

                # Create the completion response
                response: Any = self.client.chat.completions.create(
                    **filter_none(
                        **{
                            "model": AppConfig.model,
                            "provider": AppConfig.provider,
                            "proxy": AppConfig.proxy,
                            **(
                                config.model_dump(exclude_none=True)
                                if hasattr(config, "model_dump")
                                else config.dict(exclude_none=True)
                            ),
                            **{
                                "provider": provider_cls,
                                "conversation_id": None,
                                "conversation": conversation,
                                "user": x_user,
                            },
                        },
                        ignored=ProviderLoader.ignored,
                    ),
                )

                if not config.stream:
                    result = await response
                    try:
                        from g4f.providers.provider_router import ProviderRouter
                        ProviderRouter.record_used(config.model or AppConfig.model or "", getattr(provider_cls, "__name__", str(provider_cls)))
                    except Exception:
                        pass
                    trace.record_output(result)
                    trace.finish()
                    return Response(
                        content=result.model_dump_json()
                        if hasattr(result, "model_dump_json")
                        else result.json(),
                        media_type="application/json",
                        headers=upstream_headers(result) or None,
                    )

                first_chunk = await response.__anext__()
                trace.record_output(first_chunk)

                async def streaming() -> AsyncIterator[str]:
                    yield f"data: {first_chunk.model_dump_json() if hasattr(first_chunk, 'model_dump_json') else first_chunk.json()}\n\n"
                    try:
                        async for chunk in response:
                            if request is not None and await request.is_disconnected():
                                debug.log("Client disconnected, aborting streaming response.")
                                return
                            if isinstance(chunk, BaseConversation):
                                if (
                                    config.conversation_id is not None
                                    and config.provider is not None
                                ):
                                    if config.conversation_id not in self.conversations:
                                        self.conversations[config.conversation_id] = {}
                                    self.conversations[config.conversation_id][
                                        config.provider
                                    ] = chunk
                            else:
                                trace.record_output(chunk)
                                yield f"data: {chunk.model_dump_json() if hasattr(chunk, 'model_dump_json') else chunk.json()}\n\n"
                    except GeneratorExit:
                        pass
                    except RateLimitError as e:
                        debug.error(e)
                        trace.record_error(e)
                        yield f"data: {format_exception(e, config)}\n\n"
                        return
                    except Exception as e:
                        _log_exception(e)
                        trace.record_error(e)
                        yield f"data: {format_exception(e, config)}\n\n"
                        return
                    finally:
                        trace.finish()
                        if hasattr(response, "aclose"):
                            try:
                                await response.aclose()
                            except Exception:
                                pass
                    yield "data: [DONE]\n\n"

                headers = upstream_headers(first_chunk)
                return StreamingResponse(
                    streaming(), media_type="text/event-stream", headers=headers
                )
            except Exception as e:
                _log_exception(e)
                trace.record_error(e)
                trace.finish()
                return ErrorResponse.from_exception(
                    e, config, exception_status_code(e)
                )

        # ------------------------------------------------------------------ #
        # Native harness protocols: Anthropic Messages (/v1/messages),        #
        # OpenAI Responses (/v1/responses) and Gemini generateContent         #
        # (/v1beta/models/{model}:generateContent). See harness_routes.py.    #
        # ------------------------------------------------------------------ #
        from .harness_routes import register_protocol_routes

        register_protocol_routes(self)

        responses = {
            HTTP_200_OK: {"model": ImagesResponse},
            HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            HTTP_429_TOO_MANY_REQUESTS: {"model": ErrorResponseModel},
            HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponseModel},
        }

        @self.app.post("/v1/media/generate", responses=responses)
        @self.app.post("/v1/images/generate", responses=responses)
        @self.app.post("/v1/images/generations", responses=responses)
        @self.app.post("/api/{provider:path}/images/generations", responses=responses)
        async def generate_image(
            request: Request,
            config: ImageGenerationConfig,
            provider: str = None,  # type: ignore[assignment]  # FastAPI reads this default at runtime
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            provider_arg: Any = provider
            if provider_arg is None:
                provider_arg = config.provider
            if provider_arg is None:
                provider_arg = AppConfig.provider
            try:
                provider_cls = AbstractClientFactory.create_provider(None, provider_arg)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {provider_arg}", 404)
            if (
                config.api_key is None
                and credentials is not None
                and len(credentials.credentials) > 8
            ):
                config.api_key = credentials.credentials
            try:
                # `provider` from the body is already resolved to provider_cls;
                # passing both raised "multiple values for keyword argument".
                response = await self.client.images.generate(
                    **config.model_dump(exclude_none=True, exclude={"provider"})
                    if hasattr(config, "model_dump")
                    else config.dict(exclude_none=True, exclude={"provider"}),
                    provider=provider_cls,
                )
                for image in response.data:
                    if hasattr(image, "url") and image.url and image.url.startswith("/"):
                        image.url = f"{request.base_url}{image.url.lstrip('/')}"
                return response
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, config, exception_status_code(e)
                )
    
        @self.app.get("/screenshot", responses=responses)
        async def image_from_url(
            url: str,
        ) -> RouteResult:
            if not is_safe_url(url):
                return ErrorResponse.from_message(
                    f"Blocked unsafe or private URL: {url}",
                    HTTP_400_BAD_REQUEST,
                )
            if self._screenshot_sem.locked():
                return ErrorResponse.from_message(
                    "Screenshot service is busy, please try again later",
                    HTTP_429_TOO_MANY_REQUESTS,
                )
            async with self._screenshot_sem:
                try:
                    from g4f.requests.cdp import CDPSession
                    session = CDPSession()
                    await session.start()
                    try:
                        debug.log(f"Capturing screenshot for URL: {url}")
                        screenshot_path = await session.capture_screenshot(url, 1 if "q=" in url and "q=Hello" not in url else 3)
                        if screenshot_path is None:
                            # Handled below like any other capture failure.
                            raise RuntimeError("Screenshot capture failed")
                        return FileResponse(
                            screenshot_path,
                            media_type="image/webp",
                            headers={"Cache-Control": "max-age=604800"},
                        )
                    finally:
                        await session.close()
                except Exception as e:
                    _log_exception(e)
                    return ErrorResponse.from_exception(
                        e, None, HTTP_500_INTERNAL_SERVER_ERROR
                    )
        
        @self.app.get("/screenshot/{name:path}", responses=responses)
        async def image_from_screenshots(
            name: str,
        ) -> RouteResult:
            safe_name = secure_filename(name)
            screenshots_dir = os.path.join(get_media_dir(), "screenshots")
            for root, _, files in os.walk(screenshots_dir):
                for file in files:
                    if file != safe_name:
                        continue
                    if not os.path.isfile(os.path.join(root, file)):
                        continue
                    return FileResponse(
                        os.path.join(root, safe_name),
                        media_type="image/webp",
                        headers={"Cache-Control": "max-age=604800"},
                    )
            return ErrorResponse.from_message("File not found", 404)

        @self.app.get(
            "/v1/providers",
            responses={
                HTTP_200_OK: {"model": List[ProviderResponseModel]},
            },
        )
        async def providers() -> RouteResult:
            return [
                {
                    "id": provider.__name__,
                    "object": "provider",
                    "created": 0,
                    "url": provider.url,
                    "label": getattr(provider, "label", None),
                }
                for provider in Provider.__providers__
                if provider.working
            ]

        @self.app.get(
            "/v1/providers/{provider}",
            responses={
                HTTP_200_OK: {"model": ProviderResponseDetailModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def providers_info(provider: str) -> RouteResult:
            try:
                provider_cls: Any = AbstractClientFactory.create_provider(None, provider)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {provider}", 404)

            return {
                "id": provider_cls.__name__,
                "object": "provider",
                "created": 0,
                "url": provider_cls.url,
                "label": getattr(provider_cls, "label", None),
                "image_models": getattr(provider_cls, "image_models", []) or [],
                "vision_models": list(dict.fromkeys([
                    model
                    for model in [
                        getattr(provider_cls, "default_vision_model", None),
                        *(getattr(provider_cls, "vision_models", None) or []),
                    ]
                    if model
                ])),
                "params": [*provider_cls.get_parameters()]
                if hasattr(provider_cls, "get_parameters")
                else [],
            }

        # ------------------------------------------------------------------ #
        # PA Provider routes                                                   #
        # ------------------------------------------------------------------ #

        @self.app.get(
            "/pa/providers",
            responses={
                HTTP_200_OK: {},
            },
        )
        async def pa_providers_list() -> RouteResult:
            """List all PA providers loaded from the workspace.

            Filenames are never exposed; each provider is identified by a
            stable opaque ID (SHA-256 of the path, first 8 hex chars).
            """
            from g4f.mcp.pa_provider import get_pa_registry

            return get_pa_registry().list_providers()

        @self.app.get(
            "/pa/providers/{provider_id}",
            responses={
                HTTP_200_OK: {},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def pa_providers_detail(provider_id: str) -> RouteResult:
            """Get details for a single PA provider by its opaque ID."""
            from g4f.mcp.pa_provider import get_pa_registry

            info = get_pa_registry().get_provider_info(provider_id)
            if info is None:
                return ErrorResponse.from_message(
                    f"PA provider '{provider_id}' not found", HTTP_404_NOT_FOUND
                )
            return info

        # ------------------------------------------------------------------ #
        # PA workspace static file serving (HTML/CSS/JS/images for browser)   #
        # ------------------------------------------------------------------ #

        #: MIME types that are safe to serve for browser rendering.
        #: Only these extensions are allowed; all others are refused with 403.
        _WORKSPACE_SAFE_TYPES: dict[str, str] = {
            "html": "text/html; charset=utf-8",
            "htm": "text/html; charset=utf-8",
            "css": "text/css; charset=utf-8",
            "js": "application/javascript; charset=utf-8",
            "mjs": "application/javascript; charset=utf-8",
            "json": "application/json; charset=utf-8",
            "txt": "text/plain; charset=utf-8",
            "md": "text/markdown; charset=utf-8",
            "svg": "image/svg+xml",
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "gif": "image/gif",
            "webp": "image/webp",
            "ico": "image/x-icon",
            "woff": "font/woff",
            "woff2": "font/woff2",
            "ttf": "font/ttf",
            "otf": "font/otf",
        }

        @self.app.get(
            "/pa/files/{file_path:path}",
            responses={
                HTTP_200_OK: {},
                HTTP_403_FORBIDDEN: {"model": ErrorResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def pa_serve_workspace_file(file_path: str, request: Request) -> RouteResult:
            """Securely serve a workspace file for browser rendering.

            Only files within the workspace directory (``~/.g4f/workspace`` by
            default, overridable with ``G4F_DIR``) can be served.  Path
            traversal (``..``) is blocked.  Only the MIME types listed in
            ``_WORKSPACE_SAFE_TYPES`` are served; all other extensions are
            refused with **403 Forbidden** so that sensitive file types (e.g.
            ``.env``, ``.pa.py``, ``.py``) can never be read via this route.

            HTML files are served with a ``Content-Security-Policy: sandbox``
            directive (without ``allow-same-origin``), which forces the page
            into a unique *null* browser origin.  As a result the page cannot
            access ``localStorage``, ``sessionStorage``, ``IndexedDB``, or
            cookies belonging to the g4f server origin — the browser rejects
            all such calls with a ``SecurityError``.  The actual request
            origin (``scheme://host``) is used in every source directive (e.g.
            ``default-src``) instead of ``'self'``, so that co-located CSS,
            JS, images, and fonts still load correctly despite the document
            having a null origin.

            Non-HTML sub-resources (CSS, JS, images, fonts) are served without
            the ``sandbox`` directive; they are leaf resources and do not run
            in their own browsing context.
            """
            from g4f.mcp.pa_provider import resolve_workspace_path

            # A validated Basic-auth username wins over the claimed
            # x-user-id; the workspace secret keys the namespace either way.
            user_id = request.scope.get("g4f_authenticated_user") or request.headers.get(
                "x-user-id", ""
            )
            workspace_secret = request.headers.get("x-workspace-secret", "")

            # Normalise and check for traversal
            try:
                resolved, workspace = resolve_workspace_path(
                    file_path, user_id=user_id, workspace_secret=workspace_secret, for_write=False
                )
                resolved.relative_to(workspace)
            except (ValueError, Exception):
                return ErrorResponse.from_message(
                    "Path traversal is not allowed", HTTP_403_FORBIDDEN
                )

            if not resolved.exists() or not resolved.is_file():
                return ErrorResponse.from_message(
                    f"File not found: {file_path}", HTTP_404_NOT_FOUND
                )

            ext = resolved.suffix.lstrip(".").lower()
            mime_type = _WORKSPACE_SAFE_TYPES.get(ext)
            if mime_type is None:
                return ErrorResponse.from_message(
                    f"File type '.{ext}' is not allowed for browser rendering",
                    HTTP_403_FORBIDDEN,
                )

            # Derive the actual request origin (scheme + authority) from the
            # ASGI scope via request.url — this is set by the server
            # infrastructure and is not controllable by the client (unlike the
            # Host header, which can be spoofed to inject arbitrary values into
            # the CSP).  request.url.netloc includes the port when non-default.
            request_origin = f"{request.url.scheme}://{request.url.netloc}"

            is_html = ext in ("html", "htm")
            if is_html:
                # HTML documents are served with the CSP sandbox directive
                # (without allow-same-origin).  This forces the page into a
                # unique null browsing-context origin so that it cannot access
                # the g4f server's localStorage, sessionStorage, IndexedDB, or
                # cookies.  The page can still load sub-resources (CSS, JS,
                # images) because they are referenced by the explicit
                # request_origin in the source directives.
                csp = (
                    "sandbox allow-scripts allow-forms allow-downloads allow-popups; "
                    f"default-src {request_origin} https://g4f.space; "
                    f"script-src {request_origin} 'unsafe-inline'; "
                    f"style-src {request_origin} 'unsafe-inline'; "
                    f"img-src {request_origin} data:; "
                    f"font-src {request_origin} data:; "
                    "connect-src 'none'; "
                    "object-src 'none'; "
                    "base-uri 'none';"
                )
            else:
                # Non-HTML sub-resources (CSS, JS, images, fonts) don't need
                # sandboxing — they are leaf assets without their own browsing
                # context.  Use the request origin for source directives.
                csp = (
                    f"default-src {request_origin} https://g4f.space; "
                    f"script-src {request_origin} 'unsafe-inline'; "
                    f"style-src {request_origin} 'unsafe-inline'; "
                    f"img-src {request_origin} data:; "
                    f"font-src {request_origin} data:; "
                    "connect-src 'none'; "
                    "object-src 'none'; "
                    "base-uri 'none';"
                )

            headers = {
                # Prevent the browser from sniffing a different content-type
                "X-Content-Type-Options": "nosniff",
                # Prevent this page from being framed by untrusted origins
                "X-Frame-Options": "SAMEORIGIN",
                # Basic XSS filter (belt-and-suspenders; CSP is more important)
                "X-XSS-Protection": "1; mode=block",
                "Content-Security-Policy": csp,
                # Restrict powerful browser APIs that workspace pages don't need
                "Permissions-Policy": (
                    "geolocation=(), camera=(), microphone=(), "
                    "payment=(), usb=(), fullscreen=()"
                ),
                # Storable (back/forward cache, offline reloads) but checked
                # with the server before each use, so edited workspace files
                # still show at once.
                "Cache-Control": "must-revalidate, max-age=60",
            }

            return FileResponse(
                str(resolved),
                media_type=mime_type,
                headers=headers,
            )

        # ------------------------------------------------------------------ #
        # Secret conversation endpoints (per-user, stored in secret workspace) #
        # ------------------------------------------------------------------ #
        # Identity is derived from proof, never from the bare x-user-id
        # header alone (#3653): a validated Basic-auth username (set in the
        # ASGI scope by the authorization middleware) wins over x-user-id,
        # and storage is namespaced by hash(user_id, workspace_secret), so
        # listing, deleting or fetching the raw blob of a secret-protected
        # user requires the workspace secret too.  Without either proof the
        # request lands in the plaintext/local namespace for that user id,
        # which keeps single-user local installs working but is not access
        # control — see g4f.mcp.pa_provider._secret_namespace_dir.

        def _secret_identity(
            request: Request,
        ) -> tuple[str, Optional[str], Optional[str]]:
            authenticated_user = request.scope.get("g4f_authenticated_user") or None
            user_id = authenticated_user or request.headers.get("x-user-id", "")
            workspace_secret = request.headers.get("x-workspace-secret", "") or None
            return user_id, workspace_secret, authenticated_user

        def _secret_user_required() -> RouteResult:
            return ErrorResponse.from_message(
                "User ID is required (provide x-user-id header)",
                HTTP_401_UNAUTHORIZED,
            )

        @self.app.get(
            "/v1/secret/conversations",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            },
        )
        async def list_secret_conversations_endpoint(request: Request) -> RouteResult:
            """List all secret conversations for the proved identity."""
            from g4f.mcp.pa_provider import list_secret_conversations

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            return {
                "conversations": list_secret_conversations(
                    user_id, workspace_secret, authenticated_user
                )
            }

        @self.app.post(
            "/v1/secret/conversations",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            },
        )
        async def save_secret_conversation_endpoint(request: Request) -> RouteResult:
            """Save a conversation to the user's secret workspace."""
            from g4f.mcp.pa_provider import save_secret_conversation

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            try:
                body = await request.json()
            except Exception:
                return ErrorResponse.from_message(
                    "Invalid JSON body", HTTP_400_BAD_REQUEST
                )
            result = save_secret_conversation(
                user_id, body, workspace_secret, authenticated_user
            )
            return result

        @self.app.post(
            "/v1/secret/conversations/sync",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            },
        )
        async def sync_secret_conversations_endpoint(request: Request) -> RouteResult:
            """Sync (upload) multiple conversations to the user's secret workspace."""
            from g4f.mcp.pa_provider import save_secret_conversation

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            try:
                body = await request.json()
            except Exception:
                return ErrorResponse.from_message(
                    "Invalid JSON body", HTTP_400_BAD_REQUEST
                )
            conversations = body.get("conversations", []) if isinstance(body, dict) else body
            saved = 0
            errors = []
            for conv in conversations:
                res = save_secret_conversation(
                    user_id, conv, workspace_secret, authenticated_user
                )
                if res.get("saved"):
                    saved += 1
                else:
                    errors.append(res.get("error", "Unknown error"))
            return {"saved": saved, "errors": errors}

        @self.app.get(
            "/v1/secret/conversations/{conversation_id}",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def get_secret_conversation_endpoint(
            conversation_id: str, request: Request
        ) -> RouteResult:
            """Retrieve a single secret conversation by ID.

            End-to-end clients send ``x-raw-blob: true`` to receive the stored
            ciphertext untouched so they can decrypt it locally.  The raw
            blob is namespace-scoped like every other operation: without the
            workspace secret (or Basic auth) it is not found.
            """
            from g4f.mcp.pa_provider import (
                get_secret_conversation,
                get_secret_conversation_blob,
            )

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            if request.headers.get("x-raw-blob", "").lower() == "true":
                blob = get_secret_conversation_blob(
                    user_id, conversation_id, workspace_secret, authenticated_user
                )
                if blob is None:
                    return ErrorResponse.from_message(
                        f"Conversation '{conversation_id}' not found",
                        HTTP_404_NOT_FOUND,
                    )
                return Response(
                    content=blob,
                    media_type="application/octet-stream",
                    headers={"Cache-Control": "no-store"},
                )
            conv = get_secret_conversation(
                user_id, conversation_id, workspace_secret, authenticated_user
            )
            if conv is None:
                return ErrorResponse.from_message(
                    f"Conversation '{conversation_id}' not found",
                    HTTP_404_NOT_FOUND,
                )
            return conv

        @self.app.delete(
            "/v1/secret/conversations/{conversation_id}",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def delete_secret_conversation_endpoint(
            conversation_id: str, request: Request
        ) -> RouteResult:
            """Delete a secret conversation by ID (namespace-scoped)."""
            from g4f.mcp.pa_provider import delete_secret_conversation

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            deleted = delete_secret_conversation(
                user_id, conversation_id, workspace_secret, authenticated_user
            )
            if not deleted:
                return ErrorResponse.from_message(
                    f"Conversation '{conversation_id}' not found",
                    HTTP_404_NOT_FOUND,
                )
            return {"deleted": True, "id": conversation_id}

        # ── Cross-device workspace secret sharing ───────────────────────────
        # Creating a request needs no secret (the new device does not have
        # it yet) and returns a one-time creator token; polling/cancelling
        # requires that token (x-secret-request-token header), and listing
        # or confirming requires proof of the workspace secret.

        @self.app.post(
            "/v1/secret/request",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            },
        )
        async def create_secret_request_endpoint(request: Request) -> RouteResult:
            """Create a pending secret-sharing request from a new device."""
            from g4f.mcp.pa_provider import create_secret_request

            user_id, _, _ = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            body = {}
            try:
                body = await request.json()
            except Exception:
                pass
            device_name = body.get("device_name", "") if isinstance(body, dict) else ""
            return create_secret_request(user_id, device_name)

        @self.app.get(
            "/v1/secret/requests",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
                HTTP_403_FORBIDDEN: {"model": ErrorResponseModel},
            },
        )
        async def list_secret_requests_endpoint(request: Request) -> RouteResult:
            """List pending secret-sharing requests for the online device."""
            from g4f.mcp.pa_provider import list_secret_requests

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            try:
                requests = list_secret_requests(
                    user_id, workspace_secret, authenticated_user
                )
            except PermissionError as exc:
                return ErrorResponse.from_message(str(exc), HTTP_403_FORBIDDEN)
            return {"requests": requests}

        @self.app.post(
            "/v1/secret/request/confirm",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
                HTTP_403_FORBIDDEN: {"model": ErrorResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def confirm_secret_request_endpoint(request: Request) -> RouteResult:
            """Confirm a secret request by sending the workspace secret."""
            from g4f.mcp.pa_provider import confirm_secret_request

            user_id, _, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            try:
                body = await request.json()
            except Exception:
                return ErrorResponse.from_message("Invalid JSON body", HTTP_400_BAD_REQUEST)
            request_id = body.get("request_id", "")
            workspace_secret = body.get("workspace_secret", "")
            if not request_id or not workspace_secret:
                return ErrorResponse.from_message(
                    "request_id and workspace_secret are required",
                    HTTP_400_BAD_REQUEST,
                )
            try:
                result = confirm_secret_request(
                    user_id, request_id, workspace_secret, authenticated_user
                )
            except PermissionError as exc:
                return ErrorResponse.from_message(str(exc), HTTP_403_FORBIDDEN)
            if "error" in result:
                return ErrorResponse.from_message(result["error"], HTTP_404_NOT_FOUND)
            return result

        @self.app.get(
            "/v1/secret/request/{request_id}",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
                HTTP_403_FORBIDDEN: {"model": ErrorResponseModel},
            },
        )
        async def poll_secret_request_endpoint(
            request_id: str, request: Request
        ) -> RouteResult:
            """Poll a secret request; requires the creator token header."""
            from g4f.mcp.pa_provider import poll_secret_request

            user_id, _, _ = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            result = poll_secret_request(
                user_id,
                request_id,
                request.headers.get("x-secret-request-token") or None,
            )
            if result.get("status") == "forbidden":
                return ErrorResponse.from_message(
                    "Secret request token is required", HTTP_403_FORBIDDEN
                )
            return result

        @self.app.delete(
            "/v1/secret/request/{request_id}",
            responses={
                HTTP_200_OK: {},
                HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
                HTTP_403_FORBIDDEN: {"model": ErrorResponseModel},
                HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            },
        )
        async def delete_secret_request_endpoint(
            request_id: str, request: Request
        ) -> RouteResult:
            """Cancel a secret-sharing request (creator token or secret proof)."""
            from g4f.mcp.pa_provider import delete_secret_request

            user_id, workspace_secret, authenticated_user = _secret_identity(request)
            if not user_id:
                return _secret_user_required()
            try:
                deleted = delete_secret_request(
                    user_id,
                    request_id,
                    request.headers.get("x-secret-request-token") or None,
                    workspace_secret,
                    authenticated_user,
                )
            except PermissionError as exc:
                return ErrorResponse.from_message(str(exc), HTTP_403_FORBIDDEN)
            if not deleted:
                return ErrorResponse.from_message(
                    "Request not found", HTTP_404_NOT_FOUND
                )
            return {"deleted": True, "request_id": request_id}

        responses = {
            HTTP_200_OK: {"model": TranscriptionResponseModel},
            HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponseModel},
        }

        @self.app.post("/v1/audio/transcriptions", responses=responses)
        @self.app.post(
            "/api/{path_provider:path}/audio/transcriptions", responses=responses
        )
        @self.app.post("/api/markitdown", responses=responses)
        async def convert(
            file: UploadFile,
            path_provider: Optional[str] = None,
            model: Annotated[Optional[str], Form()] = None,
            provider: Annotated[Optional[str], Form()] = None,
            prompt: Annotated[Optional[str], Form()] = "Transcribe this audio",
        ) -> RouteResult:
            if path_provider is not None:
                provider = path_provider
            if provider is None:
                provider = "MarkItDown"
            try:
                provider_cls = AbstractClientFactory.create_provider(None, provider)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {provider}", 404)
            kwargs: dict[str, Any] = {"modalities": ["text"]}
            try:
                # A str prompt is sent as a single user message.
                response = await self.client.chat.completions.create(
                    messages=cast(Any, prompt),
                    model=cast(str, model),
                    provider=provider_cls,
                    media=[[file.file, file.filename]],
                    **kwargs,
                )
                return {
                    "text": response.choices[0].message.content,
                    "model": response.model,
                    "provider": response.provider,
                }
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, exception_status_code(e)
                )

        responses = {
            HTTP_200_OK: {"model": TranscriptionResponseModel},
            HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponseModel},
        }


        @self.app.get("/text/{url:path}", responses={
            HTTP_200_OK: {"content": {"text/plain": {}}},
            HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponseModel},
        })
        async def convert_url_to_text(
            request: Request,
            url: str
        ) -> RouteResult:
            """Convert a URL to Markdown using MarkItDown.

            The full URL (including scheme) is passed in the path, e.g.:
            GET /markitdown/https://example.com/page

            Query strings are preserved by reading them from the incoming
            request and re-appending them to the target URL, e.g.:
            GET /markitdown/https://example.com/page?foo=bar
            """
            # FastAPI strips the query string from the {url:path} parameter,
            # so re-attach it from the incoming request when present.
            query_string = request.url.query
            if query_string and "?" not in url:
                url = f"{url}?{query_string}"
            elif query_string:
                # url already contains a '?', append remaining params with '&'
                url = f"{url}&{query_string}"
            if not url.startswith(("http://", "https://")):
                return ErrorResponse.from_message(
                    f"Invalid URL: {url}. URL must start with http:// or https://",
                    HTTP_422_UNPROCESSABLE_CONTENT,
                )
            if not is_safe_url(url):
                return ErrorResponse.from_message(
                    f"Blocked unsafe or private URL: {url}",
                    HTTP_400_BAD_REQUEST,
                )
            try:
                from g4f.integration.markitdown import MarkItDown

                md = MarkItDown()
                result = md.convert_url(url)
                text = result.text_content
                if inspect.iscoroutine(text):
                    text = await text
                return Response(text, media_type="text/plain")
            except ImportError as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, HTTP_500_INTERNAL_SERVER_ERROR
                )
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, HTTP_500_INTERNAL_SERVER_ERROR
                )

        @self.app.get("/markitdown/{url:path}", responses=responses)
        async def convert_url(
            request: Request,
            url: str,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            """Convert a URL to Markdown using MarkItDown.

            The full URL (including scheme) is passed in the path, e.g.:
            GET /markitdown/https://example.com/page

            Query strings are preserved by reading them from the incoming
            request and re-appending them to the target URL, e.g.:
            GET /markitdown/https://example.com/page?foo=bar
            """
            # FastAPI strips the query string from the {url:path} parameter,
            # so re-attach it from the incoming request when present.
            query_string = request.url.query
            if query_string and "?" not in url:
                url = f"{url}?{query_string}"
            elif query_string:
                # url already contains a '?', append remaining params with '&'
                url = f"{url}&{query_string}"
            if not url.startswith(("http://", "https://")):
                return ErrorResponse.from_message(
                    f"Invalid URL: {url}. URL must start with http:// or https://",
                    HTTP_422_UNPROCESSABLE_CONTENT,
                )
            if not is_safe_url(url):
                return ErrorResponse.from_message(
                    f"Blocked unsafe or private URL: {url}",
                    HTTP_400_BAD_REQUEST,
                )
            try:
                from g4f.integration.markitdown import MarkItDown

                md = MarkItDown()
                result = md.convert_url(url)
                text = result.text_content
                if inspect.iscoroutine(text):
                    text = await text
                return JSONResponse(
                    {"text": text, "title": result.title, "url": url},
                )
            except ImportError as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, HTTP_500_INTERNAL_SERVER_ERROR
                )
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, HTTP_500_INTERNAL_SERVER_ERROR
                )

        responses = {
            HTTP_200_OK: {"content": {"audio/*": {}}},
            HTTP_401_UNAUTHORIZED: {"model": ErrorResponseModel},
            HTTP_404_NOT_FOUND: {"model": ErrorResponseModel},
            HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponseModel},
        }

        @self.app.post("/v1/audio/speech", responses=responses)
        @self.app.post("/api/{provider:path}/audio/speech", responses=responses)
        async def generate_speech(
            config: AudioSpeechConfig,
            provider: Optional[str] = None,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            api_key = None
            if credentials is not None and credentials.credentials != "secret":
                api_key = credentials.credentials
            provider_arg: Any = provider
            if provider_arg is None:
                provider_arg = config.provider
            if provider_arg is None:
                provider_arg = AppConfig.media_provider
            try:
                provider_cls = AbstractClientFactory.create_provider(None, provider_arg)
            except ProviderNotFoundError:
                return ErrorResponse.from_message(f"Provider not found: {provider_arg}", 404)
            try:
                audio = filter_none(
                    voice=config.voice,
                    format=config.response_format,
                    language=config.language,
                )
                response = await self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": f"{config.instrcutions} Text: {config.input}",
                        }
                    ],
                    model=cast(str, config.model),
                    provider=provider_cls,
                    prompt=config.input,
                    api_key=api_key,
                    download_media=config.download_media,
                    **filter_none(
                        audio=audio if audio else None,
                    ),
                )
                if response.choices[0].message.audio is not None:
                    audio_bytes = base64.b64decode(response.choices[0].message.audio.data)
                    return Response(
                        audio_bytes,
                        media_type=f"audio/{(config.response_format or '').replace('mp3', 'mpeg')}",
                    )
                elif isinstance(response.choices[0].message.content, AudioResponse):
                    audio_path = str(response.choices[0].message.content.data)
                    audio_path = audio_path.replace("/media", get_media_dir())

                    def delete_file() -> None:
                        try:
                            os.remove(audio_path)
                        except Exception as e:
                            _log_exception(e)

                    return FileResponse(
                        audio_path, background=BackgroundTask(delete_file)
                    )
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, exception_status_code(e)
                )

        @self.app.post("/v1/audio/hoerspiel")
        async def generate_hoerspiel_route(
            config: HoerspielConfig,
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            """Render a multi-voice Hörspiel script to per-role segments.

            Returns the manifest JSON; rendered segments carry their audio
            as ``audio_base64``. Only free TTS providers are used. When
            none is available the manifest is returned with HTTP 503 and
            ``status="no_tts_provider"`` instead of an opaque error.
            """
            from g4f.tools.hoerspiel import (
                HoerspielError,
                generate_hoerspiel,
            )

            try:
                manifest = await generate_hoerspiel(
                    config.script,
                    None,
                    provider=config.provider,
                    language=config.language,
                    audio_format=config.response_format or "mp3",
                    narrate_directions=config.narrate_directions,
                    dry_run=config.dry_run,
                )
            except HoerspielError as e:
                return ErrorResponse.from_message(str(e), 400)
            except Exception as e:
                _log_exception(e)
                return ErrorResponse.from_exception(
                    e, None, exception_status_code(e)
                )
            if manifest["status"] == "no_tts_provider":
                return JSONResponse(manifest, status_code=503)
            return JSONResponse(manifest)

        @self.app.post(
            "/v1/upload_cookies",
            responses={
                HTTP_200_OK: {"model": List[FileResponseModel]},
            },
        )
        def upload_cookies(
            request: Request,
            files: List[UploadFile],
            credentials: Annotated[
                Optional[HTTPAuthorizationCredentials], Depends(Api.security)
            ] = None,
        ) -> RouteResult:
            # Security: without an API key the middleware allows all origins,
            # so restrict cookie uploads to loopback clients to prevent
            # remote credential pollution of the shared cookie store.
            if not AppConfig.g4f_api_key:
                client_host = request.client.host if request.client else ""
                if client_host != "::1" and not client_host.startswith("127."):
                    return ErrorResponse.from_exception(
                        HTTPException(
                            status_code=HTTP_403_FORBIDDEN,
                            detail="Cookie uploads require an API key when accessed remotely",
                        ),
                        None,
                        HTTP_403_FORBIDDEN,
                    )
            response_data = []
            if not AppConfig.ignore_cookie_files:
                cookies_dir = os.path.realpath(get_cookies_dir())
                os.makedirs(cookies_dir, exist_ok=True)
                for file in files:
                    try:
                        filename = secure_filename(os.path.basename(file.filename or ""))
                        if not filename.endswith((".json", ".har")):
                            continue
                        target_path = os.path.realpath(os.path.join(cookies_dir, filename))
                        if not target_path.startswith(cookies_dir + os.sep):
                            continue
                        with open(target_path, "wb") as f:
                            shutil.copyfileobj(file.file, f)
                        if os.name != "nt":
                            try:
                                os.chmod(target_path, 0o600)
                            except OSError:
                                pass
                        response_data.append({"filename": filename})
                    finally:
                        file.file.close()
                read_cookie_files()
            return response_data

        @self.app.get(
            "/images/{filename}",
            responses={
                HTTP_200_OK: {"content": {"image/*": {}}},
                HTTP_404_NOT_FOUND: {},
            },
        )
        @self.app.get(
            "/media/{filename}",
            responses={
                HTTP_200_OK: {"content": {"image/*": {}, "audio/*": {}}, "video/*": {}},
                HTTP_404_NOT_FOUND: {},
            },
        )
        async def get_media(filename: str, request: Request, thumbnail: bool = False) -> RouteResult:
            def get_timestamp(str: str) -> int:
                m = re.match("^[0-9]+", str)
                if m:
                    return int(m.group(0))
                else:
                    return 0

            media_dir = os.path.realpath(get_media_dir())
            clean_filename = secure_filename(os.path.basename(filename))
            if not clean_filename:
                return ErrorResponse.from_message("Invalid file name", HTTP_400_BAD_REQUEST)

            target = os.path.realpath(os.path.join(media_dir, clean_filename))
            if not target.startswith(media_dir + os.sep):
                return ErrorResponse.from_message("Access denied", HTTP_403_FORBIDDEN)

            thumbnail_path = None
            if thumbnail and has_pillow:
                thumbnail_dir = os.path.realpath(os.path.join(media_dir, "thumbnails"))
                os.makedirs(thumbnail_dir, exist_ok=True)
                cand_thumb = os.path.realpath(os.path.join(thumbnail_dir, clean_filename))
                if cand_thumb.startswith(thumbnail_dir + os.sep):
                    thumbnail_path = cand_thumb

            if not os.path.isfile(target):
                decoded_name = secure_filename(os.path.basename(unquote_plus(filename)))
                if decoded_name:
                    cand_other = os.path.realpath(os.path.join(media_dir, decoded_name))
                    if cand_other.startswith(media_dir + os.sep) and os.path.isfile(cand_other):
                        target = cand_other

            ext = os.path.splitext(clean_filename)[1][1:]
            mime_type = EXTENSIONS_MAP.get(ext)
            stat_result = SimpleNamespace()
            stat_result.st_size = 0
            stat_result.st_mtime = get_timestamp(clean_filename)
            if thumbnail and has_pillow and thumbnail_path and os.path.isfile(thumbnail_path):
                stat_result.st_size = os.stat(thumbnail_path).st_size
            elif not thumbnail and os.path.isfile(target):
                stat_result.st_size = os.stat(target).st_size
            headers = {
                "cache-control": "public, max-age=31536000",
                "last-modified": formatdate(stat_result.st_mtime, usegmt=True),
                "etag": f'"{hashlib.md5(clean_filename.encode(), usedforsecurity=False).hexdigest()}"',
                **(
                    {
                        "content-length": str(stat_result.st_size),
                    }
                    if stat_result.st_size
                    else {}
                ),
                **(
                    {}
                    if thumbnail or mime_type is None
                    else {
                        "content-type": mime_type,
                    }
                ),
            }
            response = FileResponse(
                target,
                headers=headers,
                filename=clean_filename,
            )
            try:
                if_none_match = request.headers["if-none-match"]
                etag = response.headers["etag"]
                if etag in [tag.strip(" W/") for tag in if_none_match.split(",")]:
                    return NotModifiedResponse(response.headers)
            except KeyError:
                pass
            if not os.path.isfile(target) and mime_type is not None:
                source_url = get_source_url(str(request.query_params))
                ssl = None
                if source_url is None:
                    backend_url = os.environ.get("G4F_BACKEND_URL")
                    if backend_url:
                        source_url = f"{backend_url}/media/{clean_filename}"
                        ssl = False
                if source_url is not None:
                    if not is_safe_url(source_url):
                        return ErrorResponse.from_message("Invalid or unsafe source URL", HTTP_400_BAD_REQUEST)
                    try:
                        await copy_media([source_url], target=target, ssl=ssl)
                        debug.log(f"File copied from {source_url}")
                    except Exception as e:
                        debug.error(f"Download failed:  {source_url}")
                        debug.error(e)
                        return ErrorResponse.from_message("Failed to fetch remote media", HTTP_502_BAD_GATEWAY)
            if thumbnail and has_pillow and thumbnail_path:
                try:
                    if not os.path.isfile(thumbnail_path) and os.path.isfile(target):
                        image = Image.open(target)
                        process_image(image, save=thumbnail_path)
                        debug.log(f"Thumbnail created: {thumbnail_path}")
                except Exception as e:
                    _log_exception(e)
            if thumbnail and has_pillow and thumbnail_path and os.path.isfile(thumbnail_path):
                result = thumbnail_path
            else:
                result = target
            if not os.path.isfile(result) or not result.startswith(media_dir + os.sep):
                return ErrorResponse.from_message("File not found", HTTP_404_NOT_FOUND)

            async def stream() -> AsyncIterator[bytes]:
                with open(result, "rb") as file:
                    while True:
                        if request is not None and await request.is_disconnected():
                            break
                        chunk = file.read(65536)
                        if not chunk:
                            break
                        yield chunk

            return StreamingResponse(stream(), headers=headers)

        @self.app.get(
            "/thumbnail/{filename}",
            responses={
                HTTP_200_OK: {"content": {"image/*": {}, "audio/*": {}}, "video/*": {}},
                HTTP_404_NOT_FOUND: {},
            },
        )
        async def get_media_thumbnail(filename: str, request: Request) -> RouteResult:
            return await get_media(filename, request, True)

        @self.app.get("/logs", response_class=HTMLResponse)
        async def logs_inspector(request: Request) -> RouteResult:
            denied = _logs_access_error(request)
            if denied is not None:
                return denied
            return HTMLResponse(_LOGS_HTML)

        @self.app.get("/api/logs")
        async def get_logs(request: Request, limit: int = 500, offset: int = 0) -> RouteResult:
            denied = _logs_access_error(request)
            if denied is not None:
                return denied
            entries = list(_request_log)
            total = len(entries)
            start = max(0, total - limit - offset)
            end = total - offset if offset < total else total
            page = [
                {
                    **{k: v for k, v in entry.items() if not k.startswith("_")},
                    "has_har": bool(entry.get("_har_path")),
                }
                for entry in reversed(entries[start:end])
            ]
            return JSONResponse(
                {"total": total, "entries": page}, headers={"Cache-Control": "no-store"}
            )

        @self.app.get("/api/logs/{entry_id}/request-body")
        async def get_log_request_body(entry_id: int, request: Request) -> RouteResult:
            denied = _logs_access_error(request)
            if denied is not None:
                return denied
            entry = next(
                (e for e in reversed(_request_log) if e.get("id") == entry_id),
                None,
            )
            if entry is None:
                return JSONResponse(
                    {"error": "Log entry not found"}, status_code=404
                )
            body = entry.get("request_body")
            if body is None:
                body = _read_har_request_body(entry.get("_har_path"))
            return JSONResponse(
                {"body": body}, headers={"Cache-Control": "no-store"}
            )

        @self.app.delete("/api/logs")
        async def clear_logs(request: Request) -> RouteResult:
            denied = _logs_access_error(request)
            if denied is not None:
                return denied
            _request_log.clear()
            return JSONResponse({"status": "cleared"})

        # MCP (Model Context Protocol): expose the g4f MCP server on the API
        # itself. Point any MCP client at POST /mcp (JSON-RPC 2.0). Safe
        # mode is on by default and shell_execute needs the explicit
        # G4F_MCP_SHELL=1 opt-in; container detection never enables it.
        # Privileged exec/write tools additionally require an authorized
        # caller (valid G4F_API_KEY or loopback), so the default keyless
        # Docker deployment does not expose them to the network.
        def mcp_authorized(request: Request | WebSocket) -> bool:
            from g4f.mcp.server import caller_authorized

            peer = request.client.host if request.client else None
            headers = {key.lower(): value for key, value in request.headers.items()}
            return caller_authorized(peer, headers, AppConfig.g4f_api_key)

        @self.app.get("/mcp")
        async def mcp_info(request: Request) -> RouteResult:
            server = self.get_mcp_server()
            authorized = mcp_authorized(request)
            return JSONResponse(
                {
                    "protocol": "json-rpc-2.0",
                    "endpoint": "/mcp",
                    "websocket_endpoint": "/mcp",
                    "server": server.server_info,
                    "sandboxed": server.sandboxed,
                    "safe_mode": server.safe_mode,
                    # What this caller may actually use.
                    "shell_execute": server.shell_enabled and authorized,
                    "authorized": authorized,
                    "tools": server.get_tool_list(authorized=authorized),
                },
                headers={"Cache-Control": "no-store"},
            )

        def mcp_request_from_data(request: Request | WebSocket, data: dict[str, Any]) -> MCPRequest:
            from g4f.mcp.server import MCPRequest

            return MCPRequest(
                jsonrpc=data.get("jsonrpc", "2.0"),
                id=data.get("id"),
                method=data.get("method"),
                params=data.get("params"),
                # This server's own origin, not the caller's Origin header:
                # tools build absolute /media/ URLs from it.
                origin=_server_origin(request),
                user_id=request.headers.get("x-user-id"),
                workspace_secret=request.headers.get("x-workspace-secret"),
                authorized=mcp_authorized(request),
            )

        @self.app.post("/mcp")
        async def mcp_handle(request: Request) -> RouteResult:
            from g4f.mcp.server import parse_error_response, response_to_dict

            server = self.get_mcp_server()
            try:
                data = await request.json()
            except Exception:
                return JSONResponse(
                    parse_error_response("Parse error: invalid JSON body"),
                    status_code=HTTP_400_BAD_REQUEST,
                )
            if not isinstance(data, dict):
                return JSONResponse(
                    parse_error_response(
                        "Invalid Request: expected a JSON-RPC object", -32600
                    ),
                    status_code=HTTP_400_BAD_REQUEST,
                )
            mcp_request = mcp_request_from_data(request, data)
            response = await server.handle_request(mcp_request)
            if response is None:
                # JSON-RPC notification: no response body is expected.
                return Response(status_code=202)
            from g4f.mcp.server import UNAUTHORIZED_ERROR_CODE

            status_code = (
                HTTP_401_UNAUTHORIZED
                if response.error
                and response.error.get("code") == UNAUTHORIZED_ERROR_CODE
                else HTTP_200_OK
            )
            return JSONResponse(
                response_to_dict(response),
                status_code=status_code,
                headers={"access-control-allow-origin": "*"},
            )

        @self.app.websocket("/mcp")
        async def mcp_websocket(websocket: WebSocket) -> None:
            from g4f.mcp.server import parse_error_response, response_to_dict

            server = self.get_mcp_server()
            await websocket.accept()
            try:
                while True:
                    try:
                        text = await websocket.receive_text()
                    except WebSocketDisconnect:
                        break
                    try:
                        data = json.loads(text)
                    except ValueError:
                        await websocket.send_json(
                            parse_error_response(
                                "Parse error: invalid JSON frame"
                            )
                        )
                        continue
                    if not isinstance(data, dict):
                        await websocket.send_json(
                            parse_error_response(
                                "Invalid Request: expected a JSON-RPC object",
                                -32600,
                            )
                        )
                        continue
                    try:
                        response = await server.handle_request(
                            mcp_request_from_data(websocket, data)
                        )
                    except Exception as error:
                        await websocket.send_json(
                            {
                                "jsonrpc": "2.0",
                                "id": data.get("id"),
                                "error": {
                                    "code": -32603,
                                    "message": f"Internal error: {error}",
                                },
                            }
                        )
                        continue
                    if response is not None:
                        await websocket.send_json(response_to_dict(response))
            except (WebSocketDisconnect, RuntimeError):
                pass

        @self.app.websocket("/mcp/ws")
        async def mcp_websocket_alias(websocket: WebSocket) -> None:
            await mcp_websocket(websocket)

        # CORS proxy: forwards requests to /api/https://<target-url> through the
        # server. JSON-only, no cookies, no redirects. Registered last so it only
        # catches paths not matched above.
        @self.app.api_route(
            "/api/https://{path:path}",
            methods=sorted(_PROXY_ALLOWED_METHODS),
            include_in_schema=False,
        )
        async def cors_proxy(path: str, request: Request) -> RouteResult:
            import aiohttp

            path = f"https://{path}"
            if request.method not in _PROXY_ALLOWED_METHODS:
                return ErrorResponse.from_message(
                    "Method not allowed", HTTP_403_FORBIDDEN
                )
            content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if request.method in ("POST", "PUT", "PATCH") and content_type not in _PROXY_JSON_CONTENT_TYPES:
                return ErrorResponse.from_message(
                    "Only JSON requests are supported", HTTP_415_UNSUPPORTED_MEDIA_TYPE
                )
            body = await request.body()
            if len(body) > _PROXY_MAX_BODY_SIZE:
                return ErrorResponse.from_message(
                    "Request body too large", HTTP_413_CONTENT_TOO_LARGE
                )
            target_url = f"{path}?{request.url.query}" if request.url.query else path
            try:
                target_host = (urlsplit(target_url).hostname or "").lower()
            except ValueError:
                return ErrorResponse.from_message(
                    "Invalid or disallowed proxy URL", HTTP_400_BAD_REQUEST
                )
            allowed_hosts = PROXY_ALLOWED_HOSTS | {
                host.strip().lower()
                for host in os.environ.get("G4F_PROXY_ALLOWED_HOSTS", "").split(",")
                if host.strip()
            }
            if not target_host or target_host not in allowed_hosts or not is_safe_url(target_url):
                return ErrorResponse.from_message(
                    "Invalid or disallowed proxy URL", HTTP_400_BAD_REQUEST
                )

            headers = {
                key: value
                for key, value in request.headers.items()
                if key.lower() not in _PROXY_DROP_REQUEST_HEADERS
            }
            timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_read=DEFAULT_TIMEOUT)
            # Fresh per-request session: no cookie jar is shared, so cookies are
            # never stored or resent between requests.
            session = aiohttp.ClientSession(
                timeout=timeout, cookie_jar=aiohttp.CookieJar(quote_cookie=False), skip_auto_headers=["Cookie"]
            )
            try:
                response = await session.request(
                    request.method,
                    target_url,
                    headers=headers,
                    data=body if body else None,
                    allow_redirects=False,
                )
            except aiohttp.ClientError as e:
                await session.close()
                return ErrorResponse.from_message(
                    f"Proxy request failed: {e}", HTTP_502_BAD_GATEWAY
                )
            except Exception:
                await session.close()
                raise
            response_content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response_content_type and response_content_type not in _PROXY_JSON_CONTENT_TYPES:
                response.close()
                await session.close()
                return ErrorResponse.from_message(
                    "Only JSON responses are supported", HTTP_415_UNSUPPORTED_MEDIA_TYPE
                )
            response_headers = {
                key: value
                for key, value in response.headers.items()
                if key.lower() not in _PROXY_DROP_RESPONSE_HEADERS
            }

            async def stream_and_close() -> AsyncIterator[bytes]:
                try:
                    async for chunk in response.content.iter_any():
                        yield chunk
                finally:
                    response.close()
                    await session.close()

            return StreamingResponse(
                stream_and_close(),
                status_code=response.status,
                headers=response_headers,
            )

def get_exception_message(e: Union[BaseException, str]) -> str:
    if isinstance(e, str):
        # Explicit caller-crafted message (ErrorResponse.from_message):
        # safe to show as-is. Previously these were swallowed into
        # "Request execution failed" outside dev mode, so e.g. a 404
        # "Provider not found: X" never reached the client.
        return e
    if not AppConfig.dev:
        # Exception text can carry upstream URLs/credentials: keep the
        # generic per-class message outside dev mode.
        if isinstance(e, ModelNotFoundError):
            message = "ModelNotFoundError: Model not found"
        elif isinstance(e, ProviderNotFoundError):
            message = "ProviderNotFoundError: Provider not found"
        elif isinstance(e, MissingAuthError):
            message = "MissingAuthError: Authentication required"
        elif isinstance(e, RateLimitError):
            message = "RateLimitError: Rate limit exceeded"
        elif isinstance(e, PaymentRequiredError):
            message = "PaymentRequiredError: Payment required"
        elif isinstance(e, BadRequestError):
            message = "BadRequestError: Bad request"
        elif isinstance(e, ModelNotAllowedError):
            message = "ModelNotAllowedError: Model not allowed"
        elif isinstance(e, G4FTimeoutError):
            message = "TimeoutError: Request timed out"
        elif isinstance(e, (ProviderNotWorkingError, RetryNoProviderError)):
            message = f"{type(e).__name__}: Provider not available"
        else:
            message = "Request execution failed"
    else:
        message = f"{type(e).__name__}: {str(e)}"
    return message


def format_exception(
    e: Union[Exception, str],
    config: Optional[Union[ChatCompletionsConfig, ImageGenerationConfig]] = None,
    image: bool = False,
    status_code: Optional[int] = None,
) -> str:
    provider = AppConfig.media_provider if image else AppConfig.provider
    model = AppConfig.model
    if config is not None:
        if config.provider is not None:
            provider = config.provider
        if config.model is not None:
            model = config.model
    if status_code is None:
        # Streaming error chunks have no HTTP status of their own (the
        # response is already 200); derive it from the exception so
        # type/code still match the non-streaming shape.
        status_code = (
            exception_status_code(e)
            if isinstance(e, BaseException)
            else HTTP_500_INTERNAL_SERVER_ERROR
        )
    error_type, error_code = error_type_and_code(e, status_code)
    return json.dumps(
        {
            "error": {
                "message": get_exception_message(e),
                "type": error_type,
                "param": None,
                "code": error_code,
            },
            **filter_none(
                model=model, provider=getattr(provider, "__name__", provider)
            ),
        }
    )


def _server_origin(request: Request | WebSocket) -> str:
    """This server's public origin for a request: the Host it was reached
    by, https when served with --ssl-certfile or when a TLS-terminating
    proxy says so (X-Forwarded-Proto, Cloudflare tunnels' CF-Visitor)."""
    secure = bool(os.environ.get("G4F_API_SSL"))
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto == "https" or '"https"' in request.headers.get("cf-visitor", ""):
        secure = True
    host = (
        request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        or request.url.netloc
    )
    return f"{'https' if secure else 'http'}://{host}"


def run_api(
    host: str = "0.0.0.0",
    port: Optional[Union[int, str]] = None,
    bind: Optional[str] = None,
    debug: bool = False,
    use_colors: Optional[bool] = None,
    **kwargs: Any,
) -> None:
    # G4F_DEBUG=1 enables debug logging without the --debug flag
    # (the native binary is usually started with no arguments).
    debug = debug or g4f.debug.env_flag("G4F_DEBUG")
    if debug:
        g4f.debug.logging = True
    use_colors = g4f.debug.resolve_use_colors(use_colors)
    g4f.debug.configure_logging(debug, use_colors)
    print(
        f"Starting server... [g4f v-{g4f.version.utils.current_version or 'unknown'}]"
        + (" (debug)" if debug else "")
    )

    if bind is not None:
        host, port = bind.split(":")

    if port is None:
        port = DEFAULT_PORT

    # Record the actual bind address so in-process components (e.g. the CDP
    # extension relay client in g4f/requests/cdp.py) can find the server
    # without extra configuration.
    os.environ["G4F_API_HOST"] = host
    os.environ["G4F_API_PORT"] = str(port)
    # Served over TLS: the MCP route builds https:// origins from it.
    if kwargs.get("ssl_certfile"):
        os.environ["G4F_API_SSL"] = "1"
    else:
        os.environ.pop("G4F_API_SSL", None)

    if AppConfig.demo and debug:
        method = "create_app_with_demo_and_debug"
    elif AppConfig.gui and debug:
        method = "create_app_with_gui_and_debug"
    else:
        method = "create_app_debug" if debug else "create_app"

    uvicorn_options: dict[str, Any] = {
        "log_level": "debug" if debug else "info",
        "access_log": True,
        "timeout_keep_alive": 65,
        "backlog": 2048,
        # Avoid hanging forever on shutdown when a long-running request (e.g.
        # a browser-based provider login) is still in-flight.
        "timeout_graceful_shutdown": 600,
    }
    uvicorn_options.update(filter_none(**kwargs))

    uvicorn.run(
        f"g4f.api:{method}",
        host=host,
        port=int(port),
        factory=True,
        use_colors=use_colors,
        **uvicorn_options,
    )
