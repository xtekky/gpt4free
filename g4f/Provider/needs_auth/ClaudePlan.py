"""Claude through your own Claude Pro/Max plan.

Runs the official Claude Code CLI (``claude``) in print mode, so requests use
the plan you are signed in to with ``claude`` (``claude auth login``) and count
against that plan's usage limits.  No tokens are read or reused here: the CLI
does the sign-in, and g4f only talks to it over stdin/stdout.

The CLI runs with no built-in tools, no MCP servers of its own and no
settings files, in an empty working directory, with the conversation's system
prompt (or a plain default) in place of Claude Code's coding prompt, so it
behaves like a chat model.

Client tools (OpenAI ``tools``) are offered to the CLI by a throwaway MCP
server on 127.0.0.1 that only lists them.  When Claude calls one, the CLI is
stopped before the tool runs and the call is returned as ``tool_calls``
(finish reason ``tool_calls``); the client runs it and sends the result back
as a ``tool`` message, like with any OpenAI-compatible API.

Environment:
    CLAUDE_CLI_PATH   path to the ``claude`` executable (default: from PATH)
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional, NoReturn, cast

from ...typing import AsyncResult, Messages, MediaListType
from ...errors import MissingAuthError, MissingRequirementsError, RateLimitError, ResponseError
from ...providers.response import FinishReason, Reasoning, Usage, ProviderInfo, ToolCalls
from ...image import to_bytes, is_data_an_media
from ... import debug
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import format_prompt, get_system_prompt, to_string

DEFAULT_SYSTEM_PROMPT = "You are Claude, a helpful AI assistant made by Anthropic."

STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
}


#: Name of the MCP server that carries the client's tools; the CLI exposes
#: its tools to Claude as ``mcp__<server>__<tool>``.
TOOL_SERVER = "g4f"
TOOL_PREFIX = f"mcp__{TOOL_SERVER}__"

#: Seconds to wait for the CLI's model list, and before asking again after a failure.
MODELS_TIMEOUT = 15
MODELS_RETRY_DELAY = 300


class ToolServer:
    """Minimal MCP server (streamable HTTP, JSON responses) on 127.0.0.1
    that lists the client's tools.  ``tools/call`` never answers: the CLI is
    stopped as soon as Claude has asked for a tool, so the call reaches the
    client instead."""

    def __init__(self, tools: list[Any]) -> None:
        self.tools = []
        for tool in tools or []:
            function = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(function, dict) or not function.get("name"):
                continue
            self.tools.append({
                "name": function["name"],
                "description": function.get("description") or "",
                "inputSchema": function.get("parameters") or {"type": "object", "properties": {}},
            })
        self.server: Optional[asyncio.Server] = None
        self.closed = asyncio.Event()

    async def __aenter__(self) -> "ToolServer":
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.closed.set()
        if self.server is not None:
            self.server.close()

    @property
    def url(self) -> str:
        if self.server is None:
            raise RuntimeError("ToolServer is not running")
        port = self.server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}/mcp"

    def mcp_config(self) -> str:
        return json.dumps({"mcpServers": {TOOL_SERVER: {"type": "http", "url": self.url}}})

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while not self.closed.is_set():
                request_line = await reader.readline()
                if not request_line:
                    break
                method = request_line.split(b" ", 1)[0]
                length = 0
                while True:
                    header = await reader.readline()
                    if header in (b"\r\n", b"\n", b""):
                        break
                    name, _, value = header.decode("latin-1").partition(":")
                    if name.strip().lower() == "content-length":
                        length = int(value.strip() or 0)
                body = await reader.readexactly(length) if length else b""
                if method != b"POST":
                    self._send(writer, 405, None)
                    continue
                try:
                    message = json.loads(body)
                except json.JSONDecodeError:
                    self._send(writer, 400, None)
                    continue
                if message.get("method") == "tools/call":
                    response = await self._call(message)
                    if response is None:
                        break
                else:
                    response = self._handle(message)
                self._send(writer, 202 if response is None else 200, response)
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            writer.close()

    async def _call(self, message: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Held open until the CLI is stopped."""
        await self.closed.wait()
        return None

    def _handle(self, message: dict[str, Any]) -> Optional[dict[str, Any]]:
        if "id" not in message:
            return None  # notification
        method = message.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": (message.get("params") or {}).get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": TOOL_SERVER, "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": self.tools}
        elif method == "ping":
            result = {}
        else:
            return {"jsonrpc": "2.0", "id": message["id"],
                    "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    @staticmethod
    def _send(writer: asyncio.StreamWriter, status: int, payload: Optional[dict[str, Any]]) -> None:
        body = json.dumps(payload).encode() if payload is not None else b""
        reason = {200: "OK", 202: "Accepted", 400: "Bad Request", 405: "Method Not Allowed"}[status]
        headers = [f"HTTP/1.1 {status} {reason}", f"Content-Length: {len(body)}"]
        if body:
            headers.append("Content-Type: application/json")
        writer.write(("\r\n".join(headers) + "\r\n\r\n").encode() + body)


def _tool_choice_prompt(tool_choice: Any) -> str:
    if tool_choice == "required":
        return "\n\nAnswer by calling one of the available tools."
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
        if name:
            return f"\n\nAnswer by calling the {name} tool."
    return ""


def _history(messages: Messages) -> Messages:
    """Chat messages with tool calls and tool results spelled out, so the
    transcript sent to the CLI shows what was called and what came back."""
    names: dict[Optional[str], Any] = {}
    history: Messages = []
    for message in messages:
        role = message.get("role")
        if role in ("system", "developer"):
            continue
        tool_calls = message.get("tool_calls")
        if role == "assistant" and tool_calls:
            parts = [to_string(message.get("content"))] if message.get("content") else []
            for call in tool_calls:
                function = call.get("function") or {}
                names[call.get("id")] = function.get("name")
                parts.append(
                    f"[called tool {function.get('name')} with {function.get('arguments') or '{}'}"
                    f" (call id {call.get('id')})]"
                )
            history.append({"role": "assistant", "content": "\n".join(parts)})
        elif role == "tool":
            call_id = message.get("tool_call_id")
            name = message.get("name") or names.get(call_id) or "tool"
            history.append({
                "role": "tool",
                "content": f"[result of {name} (call id {call_id})]\n{to_string(message.get('content'))}",
            })
        else:
            history.append(message)
    return history


def get_cli_path() -> Optional[str]:
    return os.environ.get("CLAUDE_CLI_PATH") or shutil.which("claude")


def _cli_env() -> dict[str, Any]:
    env = dict(os.environ)
    # An API key would make the CLI bill the API instead of the plan, and the
    # nesting markers make it refuse to start inside a Claude Code session.
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(key, None)
    return env


def _fetch_cli_models(cli: str) -> list[dict[str, Any]]:
    """Models the CLI offers for the signed-in plan.  The ``initialize``
    control request returns them without sending a prompt."""
    request = {"type": "control_request", "request_id": "models", "request": {"subtype": "initialize"}}
    with tempfile.TemporaryDirectory(prefix="g4f-claude-") as workdir:
        proc = subprocess.run(
            [
                cli, "-p",
                "--input-format", "stream-json",
                "--output-format", "stream-json",
                "--verbose",
                "--no-session-persistence",
                "--tools", "",
                "--strict-mcp-config",
                "--setting-sources", "",
            ],
            input=(json.dumps(request) + "\n").encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=workdir,
            env=_cli_env(),
            timeout=MODELS_TIMEOUT,
        )
    for line in proc.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "control_response":
            models = ((event.get("response") or {}).get("response") or {}).get("models") or []
            return [model for model in models if isinstance(model, dict)]
    return []


class ClaudePlan(AsyncGeneratorProvider, ProviderModelMixin):
    label = "Claude (Pro/Max plan via Claude Code)"
    url = "https://claude.ai"
    login_url = "https://code.claude.com/docs/en/setup"

    working = True
    needs_auth = True
    active_by_default = False
    supports_stream = True
    supports_system_message = True
    supports_message_history = True

    default_model = "claude-sonnet-5-6"
    default_vision_model = default_model
    models = [
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "claude-fable-5-2",
    ]
    vision_models = models
    model_aliases = {
        "opus": "claude-opus-5-6",
        "sonnet": "claude-sonnet-5-6",
        "haiku": "claude-haiku-5-5",
        "fable": "claude-fable-5-2",
    }

    #: Last rate-limit report from the CLI (plan usage windows), for get_quota.
    rate_limit_info: dict[str, Any] = {}

    _models_lock = threading.Lock()
    _models_retry_at: float = 0

    @classmethod
    def get_models(cls, **kwargs: Any) -> list[str]:
        """The CLI's own model list, read once per process.  The built-in
        list stays in place while the CLI can't provide one."""
        cli = get_cli_path()
        if not cli:
            return cls.models
        if not cls.live:
            cls.live += 1
        if not cls.models_loaded:
            with cls._models_lock:
                if not cls.models_loaded and time.monotonic() >= cls._models_retry_at:
                    cls._load_models(cli)
        return cls.models

    @classmethod
    def _load_models(cls, cli: str) -> None:
        models: list[str] = []
        aliases: dict[str, str] = {}
        try:
            for entry in _fetch_cli_models(cli):
                # Older models the CLI tucks away under "more models".
                if entry.get("overflow"):
                    continue
                value = entry.get("value")
                model = entry.get("resolvedModel") or value
                if not model or model == "default":
                    continue
                if model not in models:
                    models.append(model)
                if value and value not in ("default", model):
                    aliases[value] = model
        except (OSError, subprocess.SubprocessError) as e:
            debug.error(f"ClaudePlan: could not list models: {type(e).__name__}: {e}")
        if not models:
            cls._models_retry_at = time.monotonic() + MODELS_RETRY_DELAY
            debug.log("ClaudePlan: no model list from the CLI, using the built-in one")
            return
        cls.models = models
        cls.vision_models = models
        cls.model_aliases = {**cls.model_aliases, **aliases}
        cls.models_loaded = True
        debug.log(f"ClaudePlan: {len(models)} models from the CLI")

    @classmethod
    async def get_auth_status(cls) -> dict[str, Any]:
        cli = get_cli_path()
        if not cli:
            raise MissingRequirementsError(
                f"Claude Code CLI not found. Install it ({cls.login_url}) or set CLAUDE_CLI_PATH."
            )
        proc = await asyncio.create_subprocess_exec(
            cli, "auth", "status",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_cli_env(),
        )
        out, _ = await proc.communicate()
        try:
            return cast(dict[str, Any], json.loads(out))
        except json.JSONDecodeError:
            return {"loggedIn": False}

    @classmethod
    async def get_quota(cls, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        status = await cls.get_auth_status()
        return {
            "logged_in": status.get("loggedIn", False),
            "auth_method": status.get("authMethod"),
            "plan": status.get("subscriptionType") or status.get("planTier"),
            "rate_limit": cls.rate_limit_info
        }

    @staticmethod
    def _user_message(messages: Messages, media: MediaListType) -> dict[str, Any]:
        chat = _history(messages)
        text = format_prompt(chat) if chat else ""
        content = []
        for data, filename in media or []:
            if isinstance(data, str) and data.startswith(("http://", "https://")):
                content.append({"type": "image", "source": {"type": "url", "url": data}})
                continue
            data = to_bytes(data)
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": is_data_an_media(data, filename),
                    "data": base64.b64encode(data).decode(),
                },
            })
        content.append({"type": "text", "text": text})
        return {"type": "user", "message": {"role": "user", "content": content}}

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        media: Optional[MediaListType] = None,
        reasoning_effort: Optional[str] = None,
        tools: Optional[list[Any]] = None,
        tool_choice: Any = None,
        timeout: int = 600,
        **kwargs: Any,
    ) -> AsyncResult:
        cli = get_cli_path()
        if not cli:
            raise MissingRequirementsError(
                f"Claude Code CLI not found. Install it ({cls.login_url}) and run 'claude auth login', "
                "or set CLAUDE_CLI_PATH."
            )
        # The first call runs the CLI, so keep it off the event loop.
        await asyncio.to_thread(cls.get_models)
        model = cls.get_model(model) if model else cls.default_model
        system = get_system_prompt(messages) or DEFAULT_SYSTEM_PROMPT
        tool_server = ToolServer((tools or []) if tool_choice != "none" else [])
        if tool_server.tools:
            system += _tool_choice_prompt(tool_choice)
        args = [
            cli, "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--no-session-persistence",
            "--tools", "",
            "--strict-mcp-config",
            "--setting-sources", "",
            "--system-prompt", system,
            "--model", model,
        ]
        if reasoning_effort in ("low", "medium", "high", "xhigh", "max"):
            args += ["--effort", reasoning_effort]
        request = json.dumps(cls._user_message(messages, media or [])) + "\n"
        debug.log(
            f"ClaudePlan: starting Claude Code CLI (model={model}, "
            f"client tools={len(tool_server.tools)}, timeout={timeout}s)"
        )

        if not tool_server.tools:
            async for chunk in cls._run(args, request, timeout):
                yield chunk
            return
        async with tool_server:
            args += [
                "--mcp-config", tool_server.mcp_config(),
                "--allowedTools", f"mcp__{TOOL_SERVER}",
            ]
            async for chunk in cls._run(args, request, timeout):
                yield chunk

    @classmethod
    async def _run(cls, args: list[Any], request: str, timeout: int) -> AsyncResult:
        with tempfile.TemporaryDirectory(prefix="g4f-claude-") as workdir:
            debug.log(f"ClaudePlan: launching CLI at {args[0]}")
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env=_cli_env(),
                limit=64 * 1024 * 1024,
            )
            debug.log(f"ClaudePlan: CLI started (pid={proc.pid})")
            stdin = proc.stdin
            if stdin is None:
                raise RuntimeError("Claude Code CLI stdin is not available")
            try:
                stdin.write(request.encode())
                await stdin.drain()
                stdin.close()
                async for chunk in cls._read_events(proc, timeout):
                    yield chunk
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

    @classmethod
    async def _read_events(cls, proc: asyncio.subprocess.Process, timeout: int) -> AsyncResult:
        stdout = proc.stdout
        stderr_pipe = proc.stderr
        if stdout is None or stderr_pipe is None:
            raise RuntimeError("Claude Code CLI pipes are not available")
        streamed = False
        result: Optional[dict[str, Any]] = None
        tool_calls: list[tuple[Any, dict[str, Any]]] = []    # client tool calls of the current message
        tool_inputs: dict[Any, list[str]] = {}   # content block index -> streamed JSON input
        while True:
            line = await asyncio.wait_for(stdout.readline(), timeout)
            if not line:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                debug.log("ClaudePlan: ignored malformed CLI event")
                continue
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                debug.log(f"ClaudePlan: CLI initialized (model={event.get('model')})")
                yield ProviderInfo(**cls.get_dict(), model=event.get("model"))
            elif kind == "stream_event":
                inner = event.get("event", {})
                inner_type = inner.get("type")
                if inner_type == "message_start":
                    tool_calls, tool_inputs = [], {}
                elif inner_type == "content_block_start":
                    block = inner.get("content_block", {})
                    if block.get("type") == "tool_use" and block.get("name", "").startswith(TOOL_PREFIX):
                        tool_inputs[inner.get("index")] = []
                        tool_calls.append((inner.get("index"), block))
                elif inner_type == "content_block_delta":
                    delta = inner.get("delta", {})
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        streamed = True
                        yield delta["text"]
                    elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                        yield Reasoning(delta["thinking"])
                    elif delta.get("type") == "input_json_delta" and inner.get("index") in tool_inputs:
                        tool_inputs[inner["index"]].append(delta.get("partial_json", ""))
                elif inner_type == "message_delta" and tool_calls and \
                        inner.get("delta", {}).get("stop_reason") == "tool_use":
                    # Claude asked for client tools: hand them over before
                    # the CLI tries to run them.
                    debug.log(f"ClaudePlan: handing off {len(tool_calls)} client tool call(s)")
                    yield ToolCalls([
                        cls._tool_call(block, "".join(tool_inputs.get(index, [])))
                        for index, block in tool_calls
                    ])
                    yield FinishReason("tool_calls")
                    return
            elif kind == "assistant" and not streamed:
                # Fallback when partial messages are not streamed.
                blocks = event.get("message", {}).get("content", [])
                for block in blocks:
                    if block.get("type") == "text" and block.get("text"):
                        yield block["text"]
                calls = [
                    cls._tool_call(block, json.dumps(block.get("input") or {}))
                    for block in blocks
                    if block.get("type") == "tool_use" and block.get("name", "").startswith(TOOL_PREFIX)
                ]
                if calls:
                    debug.log(f"ClaudePlan: handing off {len(calls)} client tool call(s)")
                    yield ToolCalls(calls)
                    yield FinishReason("tool_calls")
                    return
            elif kind == "rate_limit_event":
                cls.rate_limit_info = event.get("rate_limit_info", {})
                debug.log(f"ClaudePlan: updated plan rate limits: {cls.rate_limit_info!r}")
            elif kind == "result" or "total_cost_usd" in event:
                result = event
            else:
                debug.log(f"ClaudePlan: unhandled CLI event {kind!r}")
        await proc.wait()
        debug.log(f"ClaudePlan: CLI exited with code {proc.returncode}")

        if result is None:
            stderr = (await stderr_pipe.read()).decode(errors="replace").strip()
            debug.error(
                f"ClaudePlan: CLI returned no result "
                f"(stderr available={bool(stderr)}, exit code={proc.returncode})"
            )
            cls._raise(stderr or f"Claude Code CLI exited with code {proc.returncode}")
        assert result is not None
        if result.get("is_error") or result.get("subtype", "success") != "success":
            debug.error(f"ClaudePlan: CLI reported an error (subtype={result.get('subtype', 'error')!r})")
            cls._raise(str(result.get("result") or result.get("errors") or result.get("subtype")))
        debug.log(f"ClaudePlan: completed (stop_reason={result.get('stop_reason')!r})")
        usage = result.get("usage")
        if isinstance(usage, dict):
            # The CLI's prompt is cached, so most input tokens are cache reads/writes.
            usage_data: dict[str, Any] = {
                k: v for k, v in usage.items()
                if k in ("input_tokens", "output_tokens", "output_tokens_details")
            }
            usage_data["input_tokens"] = sum(
                int(usage.get(k) or 0)
                for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            )
            debug.log(f"ClaudePlan: token usage: {usage_data!r}")
            yield Usage(**usage_data)
        yield FinishReason(STOP_REASONS.get(result.get("stop_reason") or "", "stop"))

    @staticmethod
    def _tool_call(block: dict[str, Any], arguments: str) -> dict[str, Any]:
        return {
            "id": block.get("id"),
            "type": "function",
            "function": {
                "name": block.get("name", "")[len(TOOL_PREFIX):],
                "arguments": arguments or "{}",
            },
        }

    @classmethod
    def _raise(cls, message: str) -> NoReturn:
        lowered = message.lower()
        if "login" in lowered or "log in" in lowered or "authenticat" in lowered or "oauth" in lowered:
            raise MissingAuthError(f"Claude Code is not signed in: run 'claude auth login'. ({message})")
        if "limit" in lowered or "rate" in lowered or "429" in lowered:
            raise RateLimitError(message)
        raise ResponseError(message)
