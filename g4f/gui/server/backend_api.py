from __future__ import annotations

import json
import flask
import os
import re
import time
import base64
import logging
import asyncio
import shutil
import random
import datetime
import requests
from hashlib import sha256
from functools import lru_cache
from flask import Flask, Response, redirect, request, jsonify, send_from_directory
from werkzeug.exceptions import NotFound
from typing import Any, Optional, Generator, Iterator
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl, urlencode, urlunsplit

from ...providers.retry_after import retry_after_header
from ...proxy.constants import (
    _PROXY_DROP_REQUEST_HEADERS,
    _PROXY_DROP_RESPONSE_HEADERS,
    _PROXY_ALLOWED_METHODS,
    _PROXY_MAX_BODY_SIZE,
    _PROXY_JSON_CONTENT_TYPES,
)

# Server-controlled upstream allowlist for the CORS proxy.
# Replace with the exact hosts your deployment is intended to proxy.
PROXY_ALLOWED_HOSTS = {
    "api.kilo.ai",
    "api.openai.com",
    "generativelanguage.googleapis.com",
}

try:
    from PIL import Image, UnidentifiedImageError

    has_pillow = True
except ImportError:
    has_pillow = False
try:
    from ...integration.markitdown import MarkItDown, StreamInfo

    has_markitdown = True
except ImportError as e:
    has_markitdown = False
try:
    from .crypto import (
        serialization,
        create_or_read_keys,
        decrypt_data,
        encrypt_data,
        get_session_key,
    )

    has_crypto = True
except ImportError:
    has_crypto = False

from ...client import Client
from ...providers.asyncio import run_async, to_sync_generator
from ...providers.response import (
    FinishReason,
    AudioResponse,
    MediaResponse,
    Reasoning,
    HiddenResponse,
    JsonResponse,
)
from ...providers.cache import FileStorage
from ...client.helper import filter_markdown
from ...tools.files import (
    supports_filename,
    get_streaming,
    get_bucket_dir,
    get_tempfile,
)
from ...tools.run_tools import iter_run_tools
from ...errors import (
    ModelNotFoundError,
    ProviderNotFoundError,
    MissingAuthError,
    RateLimitError,
)
from ...image import (
    is_allowed_extension,
    process_image,
    MEDIA_TYPE_MAP,
    is_safe_url as _is_safe_url,
)
from ... import debug
from ...config import DEFAULT_TIMEOUT, is_internal_trusted
from ...cookies import get_cache_path
from ...image.copy_images import (
    secure_filename,
    get_media_dir,
    copy_media,
)
from ...client.service import get_model_and_provider
from ...client.factory import AbstractClientFactory
from ...version import utils as version_utils
from .api import Api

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
storage = FileStorage()


@lru_cache(maxsize=1)
def _get_webmcp_server() -> Any:
    """Return the shared MCP server used by the WebMCP endpoint.

    Building a new ``MCPServer`` (and its full tool registry) for every
    request made listing tools unnecessarily expensive. The registry is
    immutable, so one instance can safely serve every request.
    """
    from ...mcp.server import MCPServer

    return MCPServer(github_token=os.environ.get("GITHUB_TOKEN"))


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def safe_iter_generator(generator: Iterator[Any]) -> Generator[Any, Any, Any]:
    start = next(generator)

    def iter_generator() -> Generator[Any, Any, Any]:
        yield start
        yield from generator

    return iter_generator()


# Set when crypto is available: validates an x-secret header value.
secret_validator = None


class Backend_Api(Api):
    """
    Handles various endpoints in a Flask application for backend operations.

    This class provides methods to interact with models, providers, and to handle
    various functionalities like conversations, error handling, and version management.

    Attributes:
        app (Flask): A Flask application instance.
        routes (dict): A dictionary mapping API endpoints to their respective handlers.
    """

    def __init__(self, app: Flask) -> None:
        """
        Initialize the backend API with the given Flask application.

        Args:
            app (Flask): Flask application instance to attach routes to.
        """
        self.app: Flask = app
        self.chat_cache: dict[str, Any] = {}
        self.client = Client()

        # Warm the shared MCP registry during startup so the first
        # /backend-api/v2/webmcp/tools request is served from cache instead of
        # paying the import and schema-building cost.
        try:
            _get_webmcp_server().get_tool_list()
        except Exception as error:  # pragma: no cover - optional dependencies
            logging.getLogger(__name__).debug("MCP warm-up skipped: %s", error)

        # Only demo mode checks the client's x-secret: create the RSA keys
        # (a fresh 4096-bit session key, plus the stored key pair) and serve
        # /backend-api/v2/public-key only there.
        if has_crypto and getattr(app, "demo", False):
            private_key_obj = get_session_key()
            public_key_obj = private_key_obj.public_key()
            public_key_pem = public_key_obj.public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            sub_private_key, sub_public_key = create_or_read_keys()

            def validate_secret(secret: str) -> bool:
                """
                Validates the provided secret against the stored public key.

                Args:
                    secret (str): The secret to validate.

                Returns:
                    bool: True if the secret is valid, False otherwise.
                """
                try:
                    decrypted_secret = decrypt_data(
                        sub_private_key, decrypt_data(private_key_obj, secret)
                    )
                    timediff = time.time() - int(decrypted_secret)
                    return timediff <= 10 and timediff >= 0
                except Exception as e:
                    logger.error(f"Secret validation failed: {e}")
                    return False

            # The backend WebSocket checks the client's x-secret once, at its
            # handshake (g4f/api/backend_ws.py).
            global secret_validator
            secret_validator = validate_secret

            @app.route("/backend-api/v2/public-key", methods=["GET"])
            def get_public_key() -> Any:
                if not has_crypto:
                    return (
                        jsonify(
                            {"error": {"message": "Crypto support is not available"}}
                        ),
                    )
                # try:
                #     diff = time.time() - int(base64.b64decode(request.cookies.get("fingerprint")).decode())
                # except Exception as e:
                #     return jsonify({"error": {"message": "Invalid fingerprint"}}), 403
                # if diff > 60 * 60 * 2:
                #     return jsonify({"error": {"message": "Please refresh the page"}}), 403
                # Send the public key to the client for encryption
                response = jsonify(
                    {
                        "public_key": public_key_pem.decode(),
                        "data": encrypt_data(sub_public_key, str(int(time.time()))),
                        "user": request.headers.get("x-user", "error"),
                    }
                )
                response.headers["cache-control"] = "no-store"
                return response

        @app.route("/pa/providers", methods=["GET"])
        def pa_providers() -> Any:
            return run_async(_pa_providers())

        async def _pa_providers() -> Any:
            cache_key = f"{version_utils.current_version}/{int(time.time()/8600)}/pa_providers"
            saved = storage.get(cache_key)
            if saved is not None:
                return jsonify(saved)
            try:
                from g4f.mcp.pa_provider import get_pa_registry

                # Executing .pa.py files is filesystem/CPU bound.  Run it in a
                # worker thread so the event loop (and concurrent /chat/
                # requests) stays responsive.
                listing = await asyncio.to_thread(
                    get_pa_registry().list_providers
                )
                storage.set(cache_key, listing)
                return jsonify(listing)
            except Exception as e:
                _log_exception(e)
                return jsonify({"error": {"message": "Failed to list providers"}}), 500

        @app.route("/backend-api/v2/webmcp/tools", methods=["GET", "POST"])
        def handle_webmcp_tools() -> Any:
            return run_async(_handle_webmcp_tools())

        async def _handle_webmcp_tools() -> Any:
            """WebMCP API endpoint for listing and executing backend tools."""
            try:
                from g4f.config import AppConfig
                from g4f.mcp.server import (
                    MCPRequest,
                    UNAUTHORIZED_ERROR_CODE,
                    caller_authorized,
                )

                # Same gate as POST /mcp: privileged exec/write tools need
                # a valid G4F_API_KEY or a loopback peer, so a keyless
                # network-exposed GUI does not hand them to remote callers.
                authorized = caller_authorized(
                    request.remote_addr,
                    {key.lower(): value for key, value in request.headers.items()},
                    AppConfig.g4f_api_key,
                )
                mcp_server = _get_webmcp_server()
                if request.method == "GET":
                    tool_list = mcp_server.get_tool_list(authorized=authorized)
                    return jsonify({
                        "protocol": "WebMCP/1.0",
                        "status": "ok",
                        "tools": tool_list
                    })

                body = request.get_json() or {}
                method = body.get("method", "tools/call")
                req_id = body.get("id", int(time.time()))
                params = body.get("params", {})

                mcp_req = MCPRequest(
                    jsonrpc="2.0",
                    id=req_id,
                    method=method,
                    params=params,
                    origin=request.headers.get("origin", ""),
                    legacy_result=True,
                    authorized=authorized,
                )
                resp = await mcp_server.handle_request(mcp_req)
                if resp is None:
                    return "", 202
                if resp.error:
                    status = (
                        401
                        if resp.error.get("code") == UNAUTHORIZED_ERROR_CODE
                        else 400
                    )
                    return jsonify({"jsonrpc": "2.0", "id": req_id, "error": resp.error}), status
                return jsonify({"jsonrpc": "2.0", "id": req_id, "result": resp.result})
            except Exception as e:
                _log_exception(e)
                return jsonify({"error": {"message": str(e)}}), 500

        @app.route("/backend-api/v2/models", methods=["GET"])
        @lru_cache(maxsize=1)
        def jsonify_models() -> Any:
            return jsonify(self.get_all_models())

        @app.route("/backend-api/v2/models/<provider>", methods=["GET"])
        def jsonify_provider_models(**kwargs: Any) -> Any:
            return run_async(_jsonify_provider_models(**kwargs))

        async def _jsonify_provider_models(**kwargs: Any) -> Any:
            try:
                response = await self.get_provider_models(**kwargs)
                if response is None:
                    return jsonify({"error": {"message": "Provider not found"}}), 404
            except MissingAuthError as e:
                return jsonify({"error": {"message": "Authentication required"}}), 401
            except Exception as e:
                _log_exception(e)
                return jsonify({"error": {"message": "Failed to get provider models"}}), 500
            return jsonify(response)

        @app.route("/backend-api/v2/providers", methods=["GET"])
        def jsonify_providers(**kwargs: Any) -> Any:
            response = self.get_providers(**kwargs)
            return jsonify(response)

        @app.route("/backend-api/v2/oauth/<provider>", methods=["GET", "POST"])
        def oauth_login(provider: str) -> Any:
            timeout = 300.0
            if request.method == "GET":
                timeout = float(request.args.get("timeout") or timeout)
            else:
                try:
                    data = request.get_json(silent=True) or {}
                    timeout = float(data.get("timeout") or timeout)
                except Exception:
                    pass

            # Resolve provider class
            try:
                provider_class = AbstractClientFactory.create_provider(None, provider)
            except ProviderNotFoundError as e:
                return jsonify({"error": {"message": "Provider not found"}}), 404

            if request.method == "GET":
                data = request.args.to_dict() or {}
            else:
                data = request.get_json(silent=True) or {}

            action = data.get("action", "start")

            # Github Copilot device flow: start/poll actions
            if hasattr(provider_class, "oauth_start") and action == "start":
                try:
                    result = run_async(provider_class.oauth_start())
                    return jsonify(result), 200
                except Exception as e:
                    _log_exception(e)
                    return jsonify({"error": {"message": "Authentication start failed"}}), 500

            if hasattr(provider_class, "oauth_poll") and action == "poll":
                device_code = data.get("device_code")
                if not device_code:
                    return (
                        jsonify(
                            {
                                "error": {
                                    "message": "device_code is required for poll action"
                                }
                            }
                        ),
                        400,
                    )
                try:
                    result = run_async(provider_class.oauth_poll(device_code))
                    return jsonify(result), 200
                except Exception as e:
                    _log_exception(e)
                    return jsonify({"error": {"message": "OAuth poll failed"}}), 500

            # Fallback: provider.login (blocking) for interactive login flows
            if hasattr(provider_class, "login"):
                try:
                    result = run_async(provider_class.login())
                    payload = {"status": "success"}
                    # A login may yield an API key (e.g. Ollama with a plan):
                    # hand it to the UI for the provider's api_key field.
                    if isinstance(result, dict) and isinstance(result.get("api_key"), str):
                        payload["api_key"] = result["api_key"]
                    return jsonify(payload), 200
                except Exception as e:
                    _log_exception(e)
                    return jsonify({"error": {"message": "Login failed"}}), 500

            return (
                jsonify(
                    {
                        "error": {
                            "message": f"Provider {provider} does not support OAuth login"
                        }
                    }
                ),
                404,
            )

        def handle_conversation() -> Any:
            """
            Handles conversation requests and streams responses back.

            Returns:
                Response: A Flask response object for streaming.
            """
            if "json" in request.form:
                json_data = request.form["json"]
            else:
                json_data = request.data
            try:
                json_data = json.loads(json_data)
            except json.JSONDecodeError as e:
                _log_exception(e)
                return jsonify({"error": {"message": "Invalid JSON data"}}), 400
            if "proxy" in json_data:
                del json_data["proxy"]
            if json_data.get("provider") != "Custom" and "base_url" in json_data:
                del json_data["base_url"]
            if app.demo and has_crypto:
                secret = request.headers.get(
                    "x-secret", request.headers.get("x_secret")
                )
                if not is_internal_trusted(request.headers) and (
                    not secret or not validate_secret(secret)
                ):
                    return (
                        jsonify({"error": {"message": "Invalid or missing secret"}}),
                        403,
                    )
            tempfiles = []
            media = []
            if "files" in request.files:
                for file in request.files.getlist("files"):
                    if file.filename != "" and is_allowed_extension(file.filename):
                        newfile = get_tempfile(file)
                        tempfiles.append(newfile)
                        media.append((Path(newfile), file.filename))
            if "media_url" in request.form:
                for url in request.form.getlist("media_url"):
                    if not _is_safe_url(url):
                        return (
                            jsonify(
                                {
                                    "error": {
                                        "message": f"Invalid or disallowed media_url: {url}"
                                    }
                                }
                            ),
                            400,
                        )
                    media.append((url, None))
            if media:
                json_data["media"] = media
            if app.timeout:
                json_data["timeout"] = app.timeout
            if app.stream_timeout:
                json_data["stream_timeout"] = app.stream_timeout
            if app.demo:
                json_data["user"] = request.headers.get("x-user", "error")
                json_data["referer"] = request.headers.get("referer", "")
                json_data["user-agent"] = request.headers.get("user-agent", "")
            if "api_key" not in json_data:
                json_data["api_key"] = request.headers.get("authorization")
                if json_data["api_key"] and json_data["api_key"].startswith(
                    "Bearer "
                ):
                    json_data["api_key"] = json_data["api_key"][7:]

            kwargs = self._prepare_conversation_kwargs(json_data)
            try:
                provider = AbstractClientFactory.create_provider(
                    None, kwargs.pop("provider", None)
                )
            except ProviderNotFoundError as e:
                return jsonify({"error": {"message": "Provider not found"}}), 404
            return self.app.response_class(
                safe_iter_generator(
                    self._create_response_stream(
                        kwargs,
                        provider,
                        json_data.get("download_media", True),
                        tempfiles,
                    )
                ),
                mimetype="text/event-stream",
            )

        @app.route("/backend-api/v2/conversation", methods=["POST"])
        def _handle_conversation() -> Any:
            return handle_conversation()

        @app.route("/backend-api/v2/usage", methods=["POST"])
        def add_usage() -> Any:
            cache_dir = Path(get_cache_path(".usage"))
            cache_file = cache_dir / f"{datetime.date.today()}.jsonl"
            cache_dir.mkdir(parents=True, exist_ok=True)
            data = {"user": request.headers.get("x-user", "unknown"), **request.json}
            with cache_file.open("a" if cache_file.exists() else "w") as f:
                f.write(f"{json.dumps(data)}\n")
            return {}

        @app.route("/backend-api/v2/usage/<date>", methods=["GET"])
        def get_usage(date: str) -> Any:
            if not _DATE_RE.match(date):
                return (jsonify({"error": {"message": "Invalid date format"}}), 400)
            try:
                safe_date = datetime.date.fromisoformat(date).isoformat()
            except ValueError:
                return (jsonify({"error": {"message": "Invalid date"}}), 400)
            real_dir = os.path.realpath(str(Path(get_cache_path(".usage"))))
            target = os.path.realpath(os.path.join(real_dir, f"{safe_date}.jsonl"))
            if not target.startswith(real_dir + os.sep):
                return (jsonify({"error": {"message": "Invalid date"}}), 400)
            target_path = Path(target)
            if target_path.exists():
                return Response(target_path.read_text(), mimetype="text/plain")
            else:
                return (
                    jsonify(
                        {"error": {"message": "No usage data found for this date"}}
                    ),
                    404,
                )

        @app.route("/backend-api/v2/stats", methods=["GET"])
        def get_stats() -> Any:
            """Aggregate usage data across all stored days.

            Query params:
              days  – how many recent days to include (default 30)
              user  – filter by user (optional)

            Returns JSON with per-day totals, per-model, per-provider, and
            overall summary statistics.
            """
            days = request.args.get("days", "30")
            try:
                days = int(days)
            except (TypeError, ValueError):
                days = 30
            days = max(1, min(days, 365))
            filter_user = request.args.get("user")

            cache_dir = Path(get_cache_path(".usage"))
            if not cache_dir.is_dir():
                return jsonify(
                    {
                        "days": [],
                        "models": {},
                        "providers": {},
                        "users": {},
                        "totals": {
                            "requests": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "saved_tokens": 0,
                            "total_tokens": 0,
                        },
                    }
                )

            today = datetime.date.today()
            date_list = [today - datetime.timedelta(days=i) for i in range(days)]

            per_day: list[Any] = []
            models: dict[str, Any] = {}
            providers: dict[str, Any] = {}
            users: dict[str, Any] = {}
            totals = {
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "saved_tokens": 0,
                "total_tokens": 0,
            }

            for date in reversed(date_list):
                cache_file = cache_dir / f"{date.isoformat()}.jsonl"
                if not cache_file.exists():
                    continue
                day_stats: dict[str, Any] = {
                    "date": date.isoformat(),
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "saved_tokens": 0,
                    "total_tokens": 0,
                }
                try:
                    for line in cache_file.read_text().splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if filter_user and entry.get("user", "unknown") != filter_user:
                            continue
                        prompt = int(entry.get("prompt_tokens", 0) or 0)
                        completion = int(entry.get("completion_tokens", 0) or 0)
                        saved = int(entry.get("saved_tokens", 0) or 0)
                        total = int(
                            entry.get("total_tokens", 0) or (prompt + completion)
                        )
                        model = entry.get("model", "unknown")
                        provider = entry.get("provider", "unknown")
                        user = entry.get("user", "unknown")

                        day_stats["requests"] += 1
                        day_stats["prompt_tokens"] += prompt
                        day_stats["completion_tokens"] += completion
                        day_stats["saved_tokens"] += saved
                        day_stats["total_tokens"] += total

                        m = models.setdefault(
                            model,
                            {
                                "requests": 0,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "saved_tokens": 0,
                                "total_tokens": 0,
                            },
                        )
                        m["requests"] += 1
                        m["prompt_tokens"] += prompt
                        m["completion_tokens"] += completion
                        m["saved_tokens"] += saved
                        m["total_tokens"] += total

                        p = providers.setdefault(
                            provider,
                            {
                                "requests": 0,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "saved_tokens": 0,
                                "total_tokens": 0,
                            },
                        )
                        p["requests"] += 1
                        p["prompt_tokens"] += prompt
                        p["completion_tokens"] += completion
                        p["saved_tokens"] += saved
                        p["total_tokens"] += total

                        u = users.setdefault(
                            user,
                            {
                                "requests": 0,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "saved_tokens": 0,
                                "total_tokens": 0,
                            },
                        )
                        u["requests"] += 1
                        u["prompt_tokens"] += prompt
                        u["completion_tokens"] += completion
                        u["saved_tokens"] += saved
                        u["total_tokens"] += total

                        totals["requests"] += 1
                        totals["prompt_tokens"] += prompt
                        totals["completion_tokens"] += completion
                        totals["saved_tokens"] += saved
                        totals["total_tokens"] += total
                except OSError:
                    pass
                if day_stats["requests"]:
                    per_day.append(day_stats)

            # Sort models / providers by total tokens descending.
            models = dict(
                sorted(
                    models.items(), key=lambda kv: kv[1]["total_tokens"], reverse=True
                )
            )
            providers = dict(
                sorted(
                    providers.items(),
                    key=lambda kv: kv[1]["total_tokens"],
                    reverse=True,
                )
            )
            users = dict(
                sorted(
                    users.items(), key=lambda kv: kv[1]["total_tokens"], reverse=True
                )
            )

            return jsonify(
                {
                    "days": per_day,
                    "models": models,
                    "providers": providers,
                    "users": users,
                    "totals": totals,
                }
            )

        @app.route("/backend-api/v2/quota/<provider>", methods=["GET"])
        def get_quota(provider: str) -> Any:
            return run_async(_get_quota(provider))

        async def _get_quota(provider: str) -> Any:
            try:
                provider_handler = AbstractClientFactory.create_provider(None, provider)
            except ProviderNotFoundError as e:
                return jsonify({"error": {"message": "Provider not found"}}), 404
            if not hasattr(provider_handler, "get_quota"):
                return (
                    jsonify(
                        {"error": {"message": "Provider doesn't support get_quota"}}
                    ),
                    500,
                )
            request_api_key = request.headers.get("x-api-key")
            try:
                result = await provider_handler.get_quota(api_key=request_api_key)
                if result is None:
                    return jsonify({"error": {"message": "Quota information not available"}}), 404
                response = jsonify(result)
                # Quota is per-api-key: a shared cache must never store or
                # replay one key's payload for another.
                response.headers["cache-control"] = "private, no-store"
                return response
            except MissingAuthError as e:
                return jsonify({"error": {"message": "Authentication required"}}), 401
            except NotImplementedError as e:
                return jsonify({"error": {"message": "Quota check not supported"}}), 501
            except Exception as e:
                _log_exception(e)
                return jsonify({"error": {"message": "Failed to retrieve quota"}}), 500

        @app.route("/backend-api/v2/health/<provider>", methods=["GET"])
        def get_health(provider: str) -> Any:
            return run_async(_get_health(provider))

        async def _get_health(provider: str) -> Any:
            try:
                provider_handler = AbstractClientFactory.create_provider(None, provider)
            except (ProviderNotFoundError, ValueError) as e:
                return jsonify({"error": {"message": "Provider not found"}}), 404
            if not hasattr(provider_handler, "get_health"):
                return (
                    jsonify(
                        {"error": {"message": "Provider doesn't support get_health"}}
                    ),
                    500,
                )
            request_api_key = request.headers.get("x-api-key")
            try:
                result = await provider_handler.get_health(api_key=request_api_key)
                if result is None:
                    return jsonify({"error": {"message": "Health information not available"}}), 404
                response = jsonify(result)
                # Health may carry per-api-key account state: not shared-cacheable.
                response.headers["cache-control"] = "private, no-store"
                return response
            except MissingAuthError as e:
                return jsonify({"error": {"message": "Authentication required"}}), 401
            except NotImplementedError as e:
                return jsonify({"error": {"message": "Health check not supported"}}), 501
            except Exception as e:
                _log_exception(e)
                return jsonify({"error": {"message": "Failed to retrieve health"}}), 500

        @app.route("/backend-api/v2/log", methods=["GET", "POST"])
        def handle_log() -> Any:
            cache_dir = Path(get_cache_path(".logging"))
            if request.method == "POST":
                cache_file = cache_dir / f"{datetime.date.today()}.jsonl"
                cache_dir.mkdir(parents=True, exist_ok=True)
                data = {"origin": request.headers.get("origin"), **(request.json or {})}
                with cache_file.open("a" if cache_file.exists() else "w") as f:
                    f.write(f"{json.dumps(data)}\n")
                return {}
            
            # GET: return recent logs
            limit = int(request.args.get("limit", 100))
            logs = []
            if cache_dir.is_dir():
                today = datetime.date.today()
                for days_back in range(7):
                    day_file = cache_dir / f"{today - datetime.timedelta(days=days_back)}.jsonl"
                    if day_file.exists():
                        lines = day_file.read_text().splitlines()
                        for line in reversed(lines):
                            if line.strip():
                                try:
                                    logs.append(json.loads(line))
                                except json.JSONDecodeError:
                                    pass
                                if len(logs) >= limit:
                                    break
                    if len(logs) >= limit:
                        break
            return jsonify({"logs": logs, "count": len(logs)})

        @app.route("/backend-api/v2/status", methods=["GET"])
        def get_system_status() -> Any:
            # Health check: never probe providers live here. The old
            # implementation called get_all_models(), spawning a thread
            # pool that called every provider's get_models() on a cold
            # cache -- in the pyaot native binary that raised
            # "expected str, got 'list'" and the following /chat/ load
            # segfaulted. Counts come from the static registry instead.
            try:
                from ...providers.any_model_map import model_map

                providers = [
                    p for p in self.get_providers() if isinstance(p, dict)
                ]
                # provider_info only lists working providers, plus the
                # synthetic AnyProvider entry.
                working = [
                    p
                    for p in providers
                    if p.get("name") != "AnyProvider"
                    and p.get("working", True)
                ]
                ver = self.get_version()
                return jsonify({
                    "status": "ok",
                    "uptime": "active",
                    "version": ver.get("version"),
                    "latest_version": ver.get("latest_version"),
                    "total_providers": len(providers),
                    "working_providers": len(working),
                    "total_models": len(model_map),
                    "timestamp": datetime.datetime.now().isoformat()
                })
            except Exception as e:
                _log_exception(e)
                return jsonify({"status": "error", "message": str(e)}), 500

        self.routes = {
            "/backend-api/v2/synthesize/<provider>": {
                "function": self.handle_synthesize,
                "methods": ["GET"],
            },
            "/images/<path:name>": {"function": self.serve_images, "methods": ["GET"]},
            "/media/<path:name>": {"function": self.serve_images, "methods": ["GET"]},
            "/thumbnail/<path:name>": {
                "function": self.serve_images,
                "methods": ["GET"],
            },
        }

        @app.route("/backend-api/v2/version", methods=["GET"])
        def version() -> Any:
            resp = jsonify(self.get_version())
            if not request.args.get("cache"):
                resp.set_cookie(
                    "fingerprint",
                    base64.b64encode(str(int(time.time())).encode()).decode(),
                    max_age=60 * 60 * 2,
                    httponly=True,
                    secure=True,
                )
            else:
                resp.headers["Cache-Control"] = "public, max-age=3600"
            return resp

        @app.route("/backend-api/v2/create", methods=["GET"])
        def create() -> Any:
            try:
                web_search = request.args.get("web_search")
                if web_search:
                    is_true_web_search = web_search.lower() in ["true", "1"]
                    web_search = True if is_true_web_search else web_search
                do_filter = request.args.get(
                    "filter_markdown", request.args.get("json")
                )
                cache_id = request.args.get("cache")
                model, provider_handler = get_model_and_provider(
                    request.args.get("model"),
                    request.args.get("provider", request.args.get("audio_provider")),
                    stream=request.args.get("stream")
                    and not do_filter
                    and not cache_id,
                    ignore_stream=not request.args.get("stream"),
                )
                parameters = {
                    "model": model,
                    "messages": [
                        {"role": "user", "content": request.args.get("prompt")}
                    ],
                    "stream": not do_filter and not cache_id,
                    "web_search": web_search,
                }
                if request.args.get("audio_provider") or request.args.get("audio"):
                    parameters["audio"] = {}

                def cast_str(response: Iterator[Any]) -> Any:
                    buffer = next(response)
                    while isinstance(buffer, (Reasoning, HiddenResponse, JsonResponse)):
                        buffer = next(response)
                    if isinstance(buffer, MediaResponse):
                        if len(buffer.get_list()) == 1:
                            if not cache_id:
                                return buffer.get_list()[0]
                        return "\n".join(
                            run_async(
                                copy_media(
                                    buffer.get_list(),
                                    buffer.get("cookies"),
                                    buffer.get("headers"),
                                    alt=buffer.alt,
                                )
                            )
                        )
                    elif isinstance(buffer, AudioResponse):
                        return buffer.data

                    def iter_response() -> Iterator[str]:
                        yield str(buffer)
                        for chunk in response:
                            if isinstance(chunk, FinishReason):
                                yield f"[{chunk.reason}]" if chunk.reason != "stop" else ""
                            elif not isinstance(chunk, (Exception, JsonResponse)):
                                chunk = str(chunk)
                                if chunk:
                                    yield chunk

                    return iter_response()

                if cache_id:
                    cache_id = sha256(
                        cache_id.encode()
                        + json.dumps(parameters, sort_keys=True).encode()
                    ).hexdigest()
                    cache_dir = Path(get_cache_path(".scrape_cache")) / "create"
                    cache_file = cache_dir / f"{cache_id}.txt"
                    response: Any = None
                    if cache_file.exists():
                        with cache_file.open("r") as f:
                            response = f.read()
                    if not response:
                        response = iter_run_tools(provider_handler, **parameters)
                        response = cast_str(response)
                        response = (
                            response if isinstance(response, str) else "".join(response)
                        )
                        if response:
                            cache_dir.mkdir(parents=True, exist_ok=True)
                            with cache_file.open("w") as f:
                                f.write(response)
                else:
                    response = cast_str(iter_run_tools(provider_handler, **parameters))
                if isinstance(response, str) and "\n" not in response:
                    if response.startswith("/media/"):
                        media_dir = os.path.realpath(get_media_dir())
                        filename = secure_filename(os.path.basename(response.split("?")[0]))
                        if not filename:
                            return jsonify({"error": {"message": "Invalid file"}}), 400
                        target_file = os.path.realpath(os.path.join(media_dir, filename))
                        if not target_file.startswith(media_dir + os.sep):
                            return jsonify({"error": {"message": "Invalid file"}}), 400
                        if not cache_id:
                            try:
                                return send_from_directory(
                                    media_dir, filename
                                )
                            finally:
                                if os.path.exists(target_file):
                                    os.remove(target_file)
                        else:
                            return send_from_directory(media_dir, filename)
                    elif response.startswith("https://") or response.startswith(
                        "http://"
                    ):
                        return Response(response, mimetype="text/plain")
                if do_filter:
                    is_true_filter = do_filter.lower() in ["true", "1"]
                    response = (
                        response if isinstance(response, str) else "".join(response)
                    )
                    return Response(
                        filter_markdown(
                            response,
                            None if is_true_filter else do_filter,
                            response if is_true_filter else "",
                        ),
                        mimetype="text/plain",
                    )
                return Response(response, mimetype="text/plain")
            except (ModelNotFoundError, ProviderNotFoundError) as e:
                return jsonify({"error": {"message": "Model or provider not found"}}), 404
            except MissingAuthError as e:
                return jsonify({"error": {"message": "Authentication required"}}), 401
            except RateLimitError as e:
                debug.error(e)
                retry_after = retry_after_header(e)
                headers = {"Retry-After": retry_after} if retry_after else {}
                return jsonify({"error": {"message": "Rate limit exceeded"}}), 429, headers
            except Exception as e:
                _log_exception(e)
                return jsonify({"error": {"message": "An error occurred during request generation"}}), 500

        @app.route("/backend-api/v2/files/<bucket_id>/stream", methods=["GET"])
        def stream_files(bucket_id: str, event_stream: bool = True) -> Any:
            return manage_files(bucket_id, event_stream)

        @app.route("/backend-api/v2/files/<bucket_id>", methods=["GET", "DELETE"])
        def manage_files(bucket_id: str, event_stream: bool = False) -> Any:
            bucket_id = secure_filename(bucket_id)
            bucket_dir = get_bucket_dir(bucket_id)

            if not os.path.isdir(bucket_dir):
                return (
                    jsonify({"error": {"message": "Bucket directory not found"}}),
                    404,
                )

            if request.method == "DELETE":
                try:
                    shutil.rmtree(bucket_dir)
                    return jsonify({"message": "Bucket deleted successfully"}), 200
                except OSError as e:
                    _log_exception(e)
                    return (
                        jsonify(
                            {"error": {"message": "Error deleting bucket"}}
                        ),
                        500,
                    )
                except Exception as e:
                    _log_exception(e)
                    return jsonify({"error": {"message": "Failed to delete bucket"}}), 500

            delete_files = request.args.get("delete_files", True)
            refine_chunks_with_spacy = request.args.get(
                "refine_chunks_with_spacy", False
            )
            event_stream = event_stream or "text/event-stream" in request.headers.get(
                "Accept", ""
            )
            mimetype = "text/event-stream" if event_stream else "text/plain"
            return Response(
                get_streaming(
                    bucket_dir, delete_files, refine_chunks_with_spacy, event_stream
                ),
                mimetype=mimetype,
            )

        @self.app.route("/backend-api/v2/files/<bucket_id>", methods=["POST"])
        def upload_files(bucket_id: str) -> Any:
            bucket_id = secure_filename(bucket_id)
            bucket_dir = get_bucket_dir(bucket_id)
            media_dir = os.path.join(bucket_dir, "media")
            os.makedirs(bucket_dir, exist_ok=True)
            filenames = []
            media = []
            for file in request.files.getlist("files"):
                filename = secure_filename(file.filename)
                mimetype = file.mimetype.split(";")[0]
                if (not filename or filename == "blob") and mimetype in MEDIA_TYPE_MAP:
                    filename = f"file.{MEDIA_TYPE_MAP[mimetype]}"
                suffix = os.path.splitext(filename)[1].lower()
                copyfile = get_tempfile(file, suffix)
                result = None
                if has_markitdown and not filename.endswith((".md", ".json", ".zip")):
                    try:
                        language = request.headers.get("x-recognition-language")
                        md = MarkItDown()
                        result = md.convert(
                            copyfile,
                            stream_info=StreamInfo(
                                extension=suffix,
                                mimetype=file.mimetype,
                            ),
                            recognition_language=language,
                        ).text_content
                    except Exception as e:
                        _log_exception(e)
                is_media = is_allowed_extension(filename)
                is_supported = result or supports_filename(filename)
                if not is_media and not is_supported:
                    os.remove(copyfile)
                    continue
                if not is_media and result:
                    with open(
                        os.path.join(bucket_dir, f"{filename}.md"),
                        "w",
                        encoding="utf-8",
                    ) as f:
                        f.write(f"{result}\n")
                    filenames.append(f"{filename}.md")
                if is_media:
                    os.makedirs(media_dir, exist_ok=True)
                    newfile = os.path.join(media_dir, filename)
                    image_size = {}
                    if has_pillow:
                        try:
                            image = Image.open(copyfile)
                            width, height = image.size
                            image_size = {"width": width, "height": height}
                            thumbnail_dir = os.path.join(bucket_dir, "thumbnail")
                            os.makedirs(thumbnail_dir, exist_ok=True)
                            width, height = process_image(
                                image, save=os.path.join(thumbnail_dir, filename)
                            )
                            image_size = {"width": width, "height": height}
                        except UnidentifiedImageError:
                            pass
                        except Exception as e:
                            _log_exception(e)
                    if result:
                        media.append({"name": filename, "text": result, **image_size})
                    else:
                        media.append({"name": filename, **image_size})
                elif is_supported and not result:
                    newfile = os.path.join(bucket_dir, filename)
                    filenames.append(filename)
                else:
                    os.remove(copyfile)
                    if not result:
                        raise ValueError(f"Unsupported file type: {filename}")
                    continue
                try:
                    os.rename(copyfile, newfile)
                except OSError:
                    shutil.copyfile(copyfile, newfile)
                    os.remove(copyfile)
            with open(
                os.path.join(bucket_dir, "files.txt"), "w", encoding="utf-8"
            ) as f:
                for filename in filenames:
                    f.write(f"{filename}\n")
            return jsonify({"bucket_id": bucket_id, "files": filenames, "media": media})

        @app.route("/files/<bucket_id>/<file_type>/<filename>", methods=["GET"])
        def get_media(bucket_id: str, file_type: str, filename: str, dirname: Optional[str] = None) -> Any:
            if file_type not in ["media", "thumbnail"]:
                return jsonify({"error": {"message": "Invalid file type"}}), 400
            safe_filename = secure_filename(os.path.basename(filename))
            if not safe_filename:
                return jsonify({"error": {"message": "Invalid file name"}}), 400
            if file_type == "thumbnail":
                media_dir = get_bucket_dir(dirname or "", bucket_id, "thumbnail")
                try:
                    return send_from_directory(os.path.abspath(media_dir), safe_filename)
                except NotFound:
                    pass
            media_dir = get_bucket_dir(dirname or "", bucket_id, "media")
            try:
                return send_from_directory(os.path.abspath(media_dir), safe_filename)
            except NotFound:
                raise

        self.match_files: dict[str, dict[str, int]] = {}

        @app.route("/search/<search>", methods=["GET"])
        def find_media(search: str) -> Any:
            safe_search = [
                secure_filename(chunk.lower()) for chunk in search.split("+")
            ]
            media_dir = get_media_dir()
            if not os.access(media_dir, os.R_OK):
                return jsonify({"error": {"message": "Not found"}}), 404
            if search not in self.match_files:
                self.match_files[search] = {}
                found_mime_type = False
                for root, _, files in os.walk(media_dir):
                    for file in files:
                        mime_type = is_allowed_extension(file)
                        if mime_type is not None:
                            mime_type = secure_filename(mime_type)
                            if safe_search[0] in mime_type:
                                found_mime_type = True
                                self.match_files[search][file] = (
                                    self.match_files[search].get(file, 0) + 1
                                )
                        for tag in safe_search[1:] if found_mime_type else safe_search:
                            if tag in file.lower():
                                self.match_files[search][file] = (
                                    self.match_files[search].get(file, 0) + 1
                                )
                    break
            match_files = [
                file
                for file, count in self.match_files[search].items()
                if count >= request.args.get("min", len(safe_search), type=int)
            ]
            if int(request.args.get("skip") or 0) >= len(match_files):
                return jsonify({"error": {"message": "Not found"}}), 404
            if request.args.get("random", False):
                seed = request.args.get("random")
                if seed not in ["true", "True", "1"]:
                    random.seed(seed)
                return redirect(f"/media/{random.choice(match_files)}"), 302
            return redirect(
                f"/media/{match_files[int(request.args.get('skip') or 0)]}", 302
            )

        @self.app.route("/backend-api/v2/chat/<share_id>", methods=["GET"])
        def get_chat(share_id: str) -> Any:
            share_id = secure_filename(share_id)
            if self.chat_cache.get(share_id, 0) == int(
                request.headers.get("if-none-match", -1)
            ):
                return jsonify({"error": {"message": "Not modified"}}), 304
            file = get_bucket_dir(share_id, "chat.json")
            if not os.path.isfile(file):
                return jsonify({"error": {"message": "Not found"}}), 404
            with open(file, "r") as f:
                chat_data = json.load(f)
                if chat_data.get("updated", 0) == int(
                    request.headers.get("if-none-match", -1)
                ):
                    return jsonify({"error": {"message": "Not modified"}}), 304
                self.chat_cache[share_id] = chat_data.get("updated", 0)
                return jsonify(chat_data), 200

        @self.app.route("/backend-api/v2/chat/<share_id>", methods=["POST"])
        def upload_chat(share_id: str) -> Any:
            chat_data = {**request.json}
            updated = chat_data.get("updated", 0)
            share_id = secure_filename(share_id)
            cache_value = self.chat_cache.get(share_id, 0)
            if updated == cache_value:
                return jsonify({"share_id": share_id})
            bucket_dir = get_bucket_dir(share_id)
            os.makedirs(bucket_dir, exist_ok=True)
            with open(
                os.path.join(bucket_dir, "chat.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(chat_data, f)
            self.chat_cache[share_id] = updated
            return jsonify({"share_id": share_id})

        # CORS proxy: forwards requests to /api/https://<target-url> through the
        # server. JSON-only, no cookies, no redirects.
        @app.route(
            "/api/https://<path:url>",
            methods=sorted(_PROXY_ALLOWED_METHODS),
        )
        def cors_proxy(url: str) -> Any:
            url = f"https://{url}"
            if request.method == "OPTIONS":
                response = app.response_class("", status=204)
                response.headers["Access-Control-Allow-Origin"] = "*"
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
                response.headers["Access-Control-Max-Age"] = "86400"
                return response
            if not url.startswith("https://"):
                return jsonify({"error": {"message": "CORS proxy expects a target URL: /api/https://<url>"}}), 404
            parsed = urlsplit(url)
            host = (parsed.hostname or "").lower()
            if not host:
                return jsonify({"error": {"message": "Invalid proxy URL host"}}), 400
            if not any(host == allowed or host.endswith(f".{allowed}") for allowed in PROXY_ALLOWED_HOSTS):
                return jsonify({"error": {"message": "Disallowed proxy host"}}), 400
            if not _is_safe_url(url):
                return jsonify({"error": {"message": "Invalid or disallowed proxy URL"}}), 400
            if request.method not in _PROXY_ALLOWED_METHODS or request.method == "OPTIONS":
                return jsonify({"error": {"message": "Method not allowed"}}), 405
            content_type = request.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if request.method in ("POST", "PUT", "PATCH") and content_type not in _PROXY_JSON_CONTENT_TYPES:
                return jsonify({"error": {"message": "Only JSON requests are supported"}}), 415
            body = request.get_data()
            if len(body) > _PROXY_MAX_BODY_SIZE:
                return jsonify({"error": {"message": "Request body too large"}}), 413
            path = parsed.path or "/"
            if not path.startswith("/"):
                path = f"/{path}"
            upstream_query = parse_qsl(parsed.query, keep_blank_values=True)
            request_query = parse_qsl(request.query_string.decode("latin1"), keep_blank_values=True)
            merged_query = urlencode(upstream_query + request_query, doseq=True)
            target_url = urlunsplit(("https", host, path, merged_query, ""))
            headers = {
                key: value
                for key, value in request.headers.items()
                if key.lower() not in _PROXY_DROP_REQUEST_HEADERS
            }
            try:
                # No cookie jar: never store or resend cookies between requests.
                response = requests.request(
                    request.method,
                    target_url,
                    headers=headers,
                    data=body if body else None,
                    stream=True,
                    allow_redirects=False,
                    timeout=(30, DEFAULT_TIMEOUT),
                )
            except requests.RequestException as e:
                return jsonify({"error": {"message": f"Proxy request failed: {e}"}}), 502
            response_content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if response_content_type and response_content_type not in _PROXY_JSON_CONTENT_TYPES:
                response.close()
                return jsonify({"error": {"message": "Only JSON responses are supported"}}), 415
            response_headers = {
                key: value
                for key, value in response.headers.items()
                if key.lower() not in _PROXY_DROP_RESPONSE_HEADERS
            }

            def stream_and_close() -> Iterator[bytes]:
                try:
                    yield from response.iter_content(chunk_size=64 * 1024)
                finally:
                    response.close()

            response_obj = app.response_class(
                stream_and_close(),
                status=response.status_code,
                headers=response_headers,
            )
            response_obj.headers["Access-Control-Allow-Origin"] = "*"
            return response_obj

    def handle_synthesize(self, provider: str) -> Any:
        try:
            provider_handler = AbstractClientFactory.create_provider(None, provider)
        except ProviderNotFoundError as e:
            return jsonify({"error": {"message": "Provider not found"}}), 404
        if not hasattr(provider_handler, "synthesize"):
            return (
                jsonify({"error": {"message": "Provider doesn't support synthesize"}}),
                500,
            )
        response_data = provider_handler.synthesize({**request.args})
        if asyncio.iscoroutinefunction(provider_handler.synthesize):
            response_data = run_async(response_data)
        else:
            if hasattr(response_data, "__aiter__"):
                response_data = to_sync_generator(response_data)
            response_data = safe_iter_generator(response_data)
        content_type = getattr(
            provider_handler, "synthesize_content_type", "application/octet-stream"
        )
        response = flask.Response(response_data, content_type=content_type)
        response.headers["Cache-Control"] = "max-age=604800"
        return response

    def get_provider_models(self, provider: str) -> Any:  # type: ignore[override]  # reads credentials from the Flask request
        api_key = request.headers.get("x-api-key")
        base_url = request.headers.get("x-api-base") if provider == "Custom" else None
        ignored = request.headers.get(
            "x-ignored", request.args.get("ignored", "")
        ).split()
        return super().get_provider_models(provider, api_key, base_url, ignored)

    def _format_json(self, response_type: str, content: Any = None, **kwargs: Any) -> str:
        """
        Formats and returns a SSE (Server-Sent Events) formatted JSON response.

        Args:
            response_type (str): The type of the response, used as the SSE event name.
            content: The content to be included in the response.

        Returns:
            str: A SSE formatted string with event type and JSON data.
        """
        data = json.dumps(super()._format_json(response_type, content, **kwargs))
        return f"event: {response_type}\ndata: {data}\n\n"
