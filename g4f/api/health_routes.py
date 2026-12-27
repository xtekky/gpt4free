"""Health + tracing endpoints, kept separate from the main API module.

- ``GET /health`` — public liveness: status, version, uptime, sandbox
  state and aggregate counts.  No provider names or request metadata.
- ``GET /v1/health/providers`` — per-provider EWMA health scores from
  :class:`g4f.providers.provider_health.ProviderHealth` (admin-gated,
  same rule as ``/api/logs``: API key when configured, else loopback).
- ``GET /v1/health/traces`` — recent trace events + aggregates from
  :mod:`g4f.observability` (admin-gated the same way).

Registering also installs a pure-ASGI middleware that records one
``http`` trace event per request (method + route path + status +
latency; health endpoints excluded so polling does not flood the
buffer).  It never reads request/response bodies, so streaming is
unaffected.
"""

from __future__ import annotations

import hmac
import time
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..observability import TraceBuffer, record_event

_STARTED = time.monotonic()
_NO_STORE = {"Cache-Control": "no-store"}
_HEALTH_PATHS = ("/health", "/v1/health")


def _version() -> Optional[str]:
    try:
        from g4f.version import utils

        return utils.current_version
    except Exception:
        return None


def _sandbox_state() -> dict[str, Any]:
    try:
        from ..mcp.sandbox import detect_sandbox, safe_mode_enabled, shell_tool_enabled

        return {
            "detected": detect_sandbox(),
            "safe_mode": safe_mode_enabled(),
            "shell_tool": shell_tool_enabled(),
        }
    except Exception:
        return {"detected": None, "safe_mode": None, "shell_tool": None}


def _provider_snapshot() -> dict[str, dict[str, Any]]:
    try:
        from ..providers.provider_health import ProviderHealth

        return ProviderHealth.snapshot()
    except Exception:
        return {}


def health_payload() -> dict[str, Any]:
    """Public liveness payload (aggregates only, no names/metadata)."""
    providers = _provider_snapshot()
    summary = TraceBuffer.summary()
    return {
        "status": "ok",
        "version": _version(),
        "uptime_seconds": round(time.monotonic() - _STARTED, 1),
        "sandbox": _sandbox_state(),
        "providers_measured": len(providers),
        "traces": {
            "series": len(summary),
            "events": sum(e["count"] for e in summary.values()),
            "errors": sum(e["errors"] for e in summary.values()),
        },
    }


def providers_payload() -> dict[str, Any]:
    """Provider health scores, best first (admin-gated endpoint)."""
    snapshot = _provider_snapshot()
    ordered = dict(sorted(snapshot.items(),
                            key=lambda item: item[1].get("score", 0),
                            reverse=True))
    return {"providers": ordered}


def traces_payload(limit: int = 100, kind: Optional[str] = None) -> dict[str, Any]:
    return {
        "events": TraceBuffer.snapshot(limit=limit, kind=kind),
        "summary": TraceBuffer.summary(),
    }


def _admin_error(request: Request) -> Optional[JSONResponse]:
    """Same gate as /api/logs: key when configured, else loopback only."""
    try:
        from g4f.config import AppConfig

        api_key = AppConfig.g4f_api_key
    except Exception:
        api_key = None
    if api_key:
        candidate = (
            request.headers.get("x-api-key")
            or request.headers.get("x-goog-api-key")
            or request.headers.get("g4f-api-key")
        )
        auth = request.headers.get("authorization", "")
        if not candidate and auth.lower().startswith("bearer "):
            candidate = auth[7:].strip()
        if getattr(request.state, "g4f_authenticated", False) or (
            candidate and hmac.compare_digest(candidate.encode(), api_key.encode())
        ):
            return None
        return JSONResponse({"error": "API key required"}, status_code=401,
                            headers=_NO_STORE)
    host = request.client.host if request.client else ""
    if host == "::1" or host.startswith("127."):
        return None
    return JSONResponse(
        {"error": "Health details require an API key when accessed "
                  "remotely; set G4F_API_KEY or access from localhost"},
        status_code=403, headers=_NO_STORE)


class TraceMiddleware:
    """Pure-ASGI request tracing: status + latency, bodies untouched."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path.startswith(_HEALTH_PATHS):
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        status: dict[str, int] = {}

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                status["code"] = message.get("status", 0)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except BaseException as exc:
            record_event("http", f"{scope.get('method', '')} {path}", ok=False,
                         latency=time.monotonic() - started,
                         error=type(exc).__name__)
            raise
        code = status.get("code", 0)
        record_event("http", f"{scope.get('method', '')} {path}",
                     ok=code < 500, latency=time.monotonic() - started,
                     attrs={"status": code})


def register_health_routes(app: FastAPI) -> None:
    """Register /health + /v1/health/* and the tracing middleware."""
    app.add_middleware(TraceMiddleware)

    @app.get("/health", tags=["health"])
    async def health() -> JSONResponse:
        return JSONResponse(health_payload(), headers=_NO_STORE)

    @app.get("/v1/health/providers", tags=["health"])
    async def health_providers(request: Request) -> JSONResponse:
        error = _admin_error(request)
        if error is not None:
            return error
        return JSONResponse(providers_payload(), headers=_NO_STORE)

    @app.get("/v1/health/traces", tags=["health"])
    async def health_traces(request: Request, limit: int = 100,
                            kind: Optional[str] = None) -> JSONResponse:
        error = _admin_error(request)
        if error is not None:
            return error
        return JSONResponse(
            traces_payload(limit=min(500, max(1, limit)), kind=kind),
            headers=_NO_STORE)
