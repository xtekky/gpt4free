"""Native protocol endpoints used by coding-agent harnesses.

Registers:

* POST /v1/messages, /v1/messages/count_tokens       (Anthropic Messages)
* POST /v1/responses, DELETE /v1/responses/{id}      (OpenAI Responses)
* POST /v1beta/models/{model}:generateContent        (Gemini)
* POST /v1beta/models/{model}:streamGenerateContent  (Gemini, SSE or JSON array)
* POST /v1beta/models/{model}:countTokens            (Gemini)
* GET  /v1beta/models                                (Gemini model list)
* GET  /v1/harness/routes                            (effective model routes)

Provider-scoped variants are available under /api/{provider}/..., so any
harness can be pinned to one provider by changing only its base URL.
All endpoints translate to g4f's internal chat-completions pipeline via
g4f.api.protocols and stream back in the caller's native format.
"""

from __future__ import annotations
from ..providers.upstream_headers import upstream_headers
from ..providers.retry_after import retry_after_header

import logging
from typing import Any, AsyncIterator, Callable, Optional, cast

from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..providers.response import BaseConversation
from . import protocols as P
from .disconnect import ClientDisconnect, TaskIterator, run_until_disconnect
from .model_routing import resolve_model, describe_routes

logger = logging.getLogger(__name__)

_FORWARD_KEYS = (
    "tool_emulation",
    "web_search",
    "agent_timeout",
    "conversation_id",
    "prompt_cache_key",
)


def _error_kind(exc: Exception) -> tuple[int, str, str, str]:
    """Map an exception to (http_status, anthropic_type, openai_type, gemini_status)."""
    from ..errors import (
        ProviderNotFoundError,
        ModelNotFoundError,
        MissingAuthError,
        NoValidHarFileError,
        RateLimitError,
    )

    if isinstance(exc, (ModelNotFoundError, ProviderNotFoundError)):
        return 404, "not_found_error", "invalid_request_error", "NOT_FOUND"
    if isinstance(exc, (MissingAuthError, NoValidHarFileError)):
        return 401, "authentication_error", "authentication_error", "UNAUTHENTICATED"
    if isinstance(exc, RateLimitError):
        return 429, "rate_limit_error", "rate_limit_error", "RESOURCE_EXHAUSTED"
    return 500, "api_error", "server_error", "INTERNAL"


def _message(exc: Exception) -> str:
    text = str(exc)
    name = exc.__class__.__name__
    return f"{name}: {text}" if text else name


def _protocol_error(protocol: str, status: int, message: str, exc: Optional[Exception] = None) -> JSONResponse:
    if exc is not None:
        status, a_type, o_type, g_status = _error_kind(exc)
    else:
        a_type = {400: "invalid_request_error", 404: "not_found_error"}.get(status, "api_error")
        o_type = "invalid_request_error" if status < 500 else "server_error"
        g_status = {400: "INVALID_ARGUMENT", 404: "NOT_FOUND"}.get(status, "INTERNAL")
    if protocol == "messages":
        body = P.anthropic_error(message, a_type)
    elif protocol == "gemini":
        body = P.gemini_error(message, status, g_status)
    else:
        body = {"error": {"message": message, "type": o_type, "code": o_type, "param": None}}
    retry_after = retry_after_header(exc) if exc is not None else None
    headers = {"Retry-After": retry_after} if retry_after else None
    return JSONResponse(body, status_code=status, headers=headers)


def _request_api_key(request: Request) -> Optional[str]:
    """Provider API key supplied by the harness (never the g4f server key)."""
    from ..config import AppConfig

    candidates: list[str] = []
    auth = request.headers.get("authorization", "")
    scheme, _, credentials = auth.partition(" ")
    if scheme.lower() == "bearer" and credentials.strip():
        candidates.append(credentials.strip())
    for header in ("x-api-key", "x-goog-api-key"):
        if request.headers.get(header):
            candidates.append(request.headers[header].strip())
    if request.query_params.get("key"):
        candidates.append(request.query_params["key"])
    for candidate in candidates:
        if len(candidate) <= 8:
            continue  # placeholder tokens such as "g4f" / "dummy"
        if AppConfig.g4f_api_key and candidate == AppConfig.g4f_api_key:
            continue
        return candidate
    return None


async def _read_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except (ValueError, UnicodeDecodeError):
        raise ValueError("Request body must be valid JSON")
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    return cast(dict[str, Any], body)


def _normalize_provider(provider: Optional[str]) -> Optional[str]:
    if not provider:
        return None
    provider = provider.strip("/")
    for suffix in ("/v1beta", "/v1"):
        if provider.endswith(suffix):
            provider = provider[: -len(suffix)]
    return provider or None


class ProtocolRunner:
    """Shared execution for every protocol endpoint."""

    def __init__(self, api: Any) -> None:
        self.api = api
        self.response_store = P.ResponseStore()

    def prepare(
        self,
        request: Request,
        body: dict[str, Any],
        model: Optional[str],
        provider: Optional[str],
    ) -> tuple[str, Optional[str]]:
        from ..config import AppConfig

        provider = _normalize_provider(provider) or body.get("provider") or request.headers.get("x-provider")
        model, provider = resolve_model(model or body.get("model"), provider)
        if provider is None:
            provider = AppConfig.provider
        return model or AppConfig.model or "", provider

    def create(
        self,
        request: Request,
        body: dict[str, Any],
        *,
        model: str,
        provider_name: Optional[str],
        chat_kwargs: dict[str, Any],
        stream: bool,
    ) -> tuple[Any, Any]:
        from ..config import AppConfig
        from ..client.helper import filter_none
        from ..client.factory import AbstractClientFactory
        from ..Provider import ProviderLoader

        provider = AbstractClientFactory.create_provider(None, provider_name)
        extra = {k: body[k] for k in _FORWARD_KEYS if body.get(k) is not None}
        kwargs = filter_none(
            **{
                "model": model,
                "proxy": AppConfig.proxy,
                "timeout": body.get("timeout") or AppConfig.timeout,
                "stream_timeout": (body.get("stream_timeout") or AppConfig.stream_timeout) if stream else None,
                **extra,
                **chat_kwargs,
                "provider": provider,
                "stream": stream,
                "api_key": body.get("api_key") or _request_api_key(request),
                "user": request.headers.get("x-user"),
            },
            ignored=ProviderLoader.ignored,
        )
        return provider, self.api.client.chat.completions.create(**kwargs)

    async def run(
        self,
        request: Request,
        protocol: str,
        body: dict[str, Any],
        *,
        model: str,
        provider_name: Optional[str],
        chat_kwargs: dict[str, Any],
        stream: bool,
        encoder_factory: Callable[[str, int], Any],
        convert: Callable[[Any, str, int], Any],
        on_complete: Optional[Callable[[Any], None]] = None,
        media_type: str = "text/event-stream",
    ) -> Any:
        from .. import tracing

        trace = tracing.RequestTrace()
        try:
            trace = tracing.start_request_trace(
                protocol,
                input=chat_kwargs.get("messages"),
                model=model,
                provider=provider_name,
                model_parameters={k: v for k, v in chat_kwargs.items() if k not in ("messages", "tools")},
                metadata={"stream": stream},
                user_id=request.headers.get("x-user"),
            )
            provider, response = self.create(
                request, body, model=model, provider_name=provider_name,
                chat_kwargs=chat_kwargs, stream=stream,
            )
            input_tokens = P.estimate_tokens(chat_kwargs.get("messages"))
            if not stream:
                result = await run_until_disconnect(request, response)
                self._record_used(model, provider)
                trace.record_output(result)
                trace.finish()
                data = convert(result, model, input_tokens)
                if on_complete is not None:
                    on_complete(data)
                return JSONResponse(data, headers=upstream_headers(result) or None)

            try:
                first_chunk = await run_until_disconnect(request, response.__anext__())
            except StopAsyncIteration:
                first_chunk = None
            encoder = encoder_factory(model, input_tokens)
        except ClientDisconnect:
            trace.finish()
            return Response(status_code=499)
        except Exception as exc:
            logger.exception(exc)
            trace.record_error(exc)
            trace.finish()
            return _protocol_error(protocol, 500, _message(exc), exc)

        chunks: TaskIterator[Any] = TaskIterator(response)

        async def generate() -> AsyncIterator[str]:
            try:
                if first_chunk is not None and not isinstance(first_chunk, BaseConversation):
                    trace.record_output(first_chunk)
                    for event in encoder.feed(first_chunk):
                        yield event
                if first_chunk is not None:
                    async for chunk in chunks:
                        if await request.is_disconnected():
                            return
                        if isinstance(chunk, BaseConversation):
                            continue
                        trace.record_output(chunk)
                        for event in encoder.feed(chunk):
                            yield event
                for event in encoder.finish():
                    yield event
                self._record_used(model, provider)
                if on_complete is not None:
                    on_complete(encoder)
            except Exception as exc:
                logger.exception(exc)
                trace.record_error(exc)
                for event in encoder.error(_message(exc)):
                    yield event
            finally:
                trace.finish()
                await chunks.aclose()

        headers = {**upstream_headers(first_chunk),
                   "Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(generate(), media_type=media_type, headers=headers)

    @staticmethod
    def _record_used(model: str, provider: Any) -> None:
        try:
            from ..providers.provider_router import ProviderRouter

            ProviderRouter.record_used(model, getattr(provider, "__name__", str(provider)))
        except Exception:
            pass


def _model_ids() -> list[str]:
    try:
        from ..providers.any_model_map import model_map

        return sorted(str(m) for m in model_map.keys())
    except Exception:
        return []


def register_protocol_routes(api: Any) -> ProtocolRunner:
    app = api.app
    runner = ProtocolRunner(api)
    api.protocol_runner = runner

    # ------------------------------------------------------------------ #
    # Anthropic Messages                                                  #
    # ------------------------------------------------------------------ #
    async def anthropic_messages(request: Request, provider: Optional[str] = None) -> Any:
        try:
            body = await _read_body(request)
        except ValueError as e:
            return _protocol_error("messages", 400, str(e))
        if not isinstance(body.get("messages"), list):
            return _protocol_error("messages", 400, "messages: field required (list)")
        requested = body.get("model") or ""
        model, provider_name = runner.prepare(request, body, requested, provider)
        chat_kwargs = P.anthropic_request_to_chat(body)
        stream = bool(body.get("stream"))
        display_model = requested or model
        return await runner.run(
            request, "messages", body, model=model, provider_name=provider_name,
            chat_kwargs=chat_kwargs, stream=stream,
            encoder_factory=lambda m, n: P.AnthropicStreamEncoder(display_model, n),
            convert=lambda r, m, n: P.chat_completion_to_anthropic(r, display_model, n),
        )

    async def anthropic_count_tokens(request: Request, provider: Optional[str] = None) -> Any:
        try:
            body = await _read_body(request)
        except ValueError as e:
            return _protocol_error("messages", 400, str(e))
        chat = P.anthropic_request_to_chat(body)
        tokens = P.estimate_tokens(chat.get("messages")) + P.estimate_tokens(chat.get("tools"))
        return JSONResponse({"input_tokens": tokens})

    # count_tokens first: "/api/{provider:path}/messages" must not swallow it.
    for path in ("/v1/messages/count_tokens", "/api/{provider:path}/v1/messages/count_tokens",
                 "/api/{provider:path}/messages/count_tokens"):
        app.add_api_route(path, anthropic_count_tokens, methods=["POST"], tags=["anthropic"],
                          summary="Anthropic token counting")
    for path in ("/v1/messages", "/api/{provider:path}/v1/messages", "/api/{provider:path}/messages"):
        app.add_api_route(path, anthropic_messages, methods=["POST"], tags=["anthropic"],
                          summary="Anthropic Messages API")

    # ------------------------------------------------------------------ #
    # OpenAI Responses                                                    #
    # ------------------------------------------------------------------ #
    async def openai_responses(request: Request, provider: Optional[str] = None) -> Any:
        try:
            body = await _read_body(request)
        except ValueError as e:
            return _protocol_error("responses", 400, str(e))
        if body.get("input") is None:
            return _protocol_error("responses", 400, "input: field required")
        history = None
        previous = body.get("previous_response_id")
        if previous:
            history = runner.response_store.get(previous)
            if history is None:
                return _protocol_error("responses", 404, f"Previous response with id '{previous}' not found.")
        requested = body.get("model") or ""
        model, provider_name = runner.prepare(request, body, requested, provider)
        chat_kwargs = P.responses_request_to_chat(body, history)
        stream = bool(body.get("stream"))
        display_model = requested or model
        store = body.get("store", True) is not False

        def remember(data: Any) -> None:
            if not store:
                return
            if isinstance(data, P.ResponsesStreamEncoder):
                response_id, output = data.response_id, data.output
            else:
                response_id, output = data["id"], data["output"]
            runner.response_store.put(
                response_id, chat_kwargs["messages"] + P.responses_output_to_messages(output)
            )

        return await runner.run(
            request, "responses", body, model=model, provider_name=provider_name,
            chat_kwargs=chat_kwargs, stream=stream,
            encoder_factory=lambda m, n: P.ResponsesStreamEncoder(display_model, body, n),
            convert=lambda r, m, n: P.chat_completion_to_responses(r, display_model, body, n),
            on_complete=remember,
        )

    for path in ("/v1/responses", "/api/{provider:path}/v1/responses", "/api/{provider:path}/responses"):
        app.add_api_route(path, openai_responses, methods=["POST"], tags=["responses"],
                          summary="OpenAI Responses API")

    async def delete_response(response_id: str) -> Any:
        if runner.response_store.pop(response_id) is None:
            return _protocol_error("responses", 404, f"Response with id '{response_id}' not found.")
        return JSONResponse({"id": response_id, "object": "response.deleted", "deleted": True})

    app.add_api_route("/v1/responses/{response_id}", delete_response, methods=["DELETE"], tags=["responses"])

    # ------------------------------------------------------------------ #
    # Gemini                                                              #
    # ------------------------------------------------------------------ #
    async def gemini_models(provider: Optional[str] = None) -> Any:
        models = [{
            "name": f"models/{model}",
            "baseModelId": model,
            "version": "001",
            "displayName": model,
            "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
        } for model in _model_ids()]
        return JSONResponse({"models": models})

    async def gemini_action(request: Request, model_action: str, provider: Optional[str] = None) -> Any:
        model_path, sep, action = model_action.rpartition(":")
        if not sep or request.method == "GET":
            name = model_action.split(":", 1)[0]
            if request.method == "GET":
                return JSONResponse({"name": f"models/{name}", "baseModelId": name, "displayName": name,
                                     "supportedGenerationMethods": ["generateContent", "streamGenerateContent",
                                                                    "countTokens"]})
            return _protocol_error("gemini", 404, f"Unknown method for {model_action}")
        if model_path.startswith("models/"):
            model_path = model_path[len("models/"):]
        if action not in ("generateContent", "streamGenerateContent", "countTokens"):
            return _protocol_error("gemini", 404, f"Method '{action}' is not supported")
        try:
            body = await _read_body(request)
        except ValueError as e:
            return _protocol_error("gemini", 400, str(e))
        if action == "countTokens":
            inner = body.get("generateContentRequest") or body
            chat = P.gemini_request_to_chat(inner)
            return JSONResponse({"totalTokens": P.estimate_tokens(chat.get("messages"))})
        model, provider_name = runner.prepare(request, body, model_path, provider)
        chat_kwargs = P.gemini_request_to_chat(body)
        stream = action == "streamGenerateContent"
        sse = request.query_params.get("alt") == "sse"
        return await runner.run(
            request, "gemini", body, model=model, provider_name=provider_name,
            chat_kwargs=chat_kwargs, stream=stream,
            encoder_factory=lambda m, n: P.GeminiStreamEncoder(model_path, n, sse=sse),
            convert=lambda r, m, n: P.chat_completion_to_gemini(r, model_path, n),
            media_type="text/event-stream" if sse else "application/json",
        )

    for prefix in ("/v1beta", "/api/{provider:path}/v1beta"):
        app.add_api_route(f"{prefix}/models", gemini_models, methods=["GET"], tags=["gemini"])
        app.add_api_route(f"{prefix}/models/{{model_action:path}}", gemini_action, methods=["POST", "GET"],
                          tags=["gemini"], summary="Gemini generateContent API")

    # ------------------------------------------------------------------ #
    # Diagnostics                                                         #
    # ------------------------------------------------------------------ #
    async def harness_routes() -> Any:
        from ..harness import HARNESSES

        return JSONResponse({
            "claude_code": describe_routes(),
            "harnesses": list(HARNESSES),
            "apis": {
                "anthropic": "/v1/messages",
                "openai_chat": "/v1/chat/completions",
                "openai_responses": "/v1/responses",
                "gemini": "/v1beta/models/{model}:generateContent",
            },
        })

    app.add_api_route("/v1/harness/routes", harness_routes, methods=["GET"], tags=["harness"])
    return runner
