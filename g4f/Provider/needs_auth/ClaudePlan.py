"""Claude through your own Claude Pro/Max plan.

Runs the official Claude Code CLI (``claude``) in print mode, so requests use
the plan you are signed in to with ``claude`` (``claude auth login``) and count
against that plan's usage limits.  No tokens are read or reused here: the CLI
does the sign-in, and g4f only talks to it over stdin/stdout.

The CLI runs with no tools, no MCP servers and no settings files, in an empty
working directory, with the conversation's system prompt (or a plain default)
in place of Claude Code's coding prompt, so it behaves like a chat model.

Environment:
    CLAUDE_CLI_PATH   path to the ``claude`` executable (default: from PATH)
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import tempfile
from typing import Optional

from ...typing import AsyncResult, Messages, MediaListType
from ...errors import MissingAuthError, MissingRequirementsError, RateLimitError, ResponseError
from ...providers.response import FinishReason, Reasoning, Usage, ProviderInfo
from ...image import to_bytes, is_data_an_media
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import format_prompt, get_system_prompt

DEFAULT_SYSTEM_PROMPT = "You are Claude, a helpful AI assistant made by Anthropic."

STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
}


def get_cli_path() -> Optional[str]:
    return os.environ.get("CLAUDE_CLI_PATH") or shutil.which("claude")


def _cli_env() -> dict:
    env = dict(os.environ)
    # An API key would make the CLI bill the API instead of the plan, and the
    # nesting markers make it refuse to start inside a Claude Code session.
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(key, None)
    return env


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

    default_model = "claude-sonnet-5-5"
    default_vision_model = default_model
    models = [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5-2",
    ]
    vision_models = models
    model_aliases = {
        "opus": "claude-opus-5-5",
        "sonnet": "claude-sonnet-5-5",
        "haiku": "claude-haiku-5-5",
        "fable": "claude-fable-5-2",
    }

    #: Last rate-limit report from the CLI (plan usage windows), for get_quota.
    rate_limit_info: dict = {}

    @classmethod
    def get_models(cls, **kwargs) -> list[str]:
        if get_cli_path() and not cls.live:
            cls.live += 1
        return cls.models

    @classmethod
    async def get_auth_status(cls) -> dict:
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
            return json.loads(out)
        except json.JSONDecodeError:
            return {"loggedIn": False}

    @classmethod
    async def get_quota(cls, api_key: Optional[str] = None) -> dict:
        status = await cls.get_auth_status()
        return {
            "logged_in": status.get("loggedIn", False),
            "auth_method": status.get("authMethod"),
            "plan": status.get("subscriptionType") or status.get("planTier"),
            "rate_limit": cls.rate_limit_info,
        }

    @staticmethod
    def _user_message(messages: Messages, media: MediaListType) -> dict:
        chat = [m for m in messages if m.get("role") not in ("system", "developer")]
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
        media: MediaListType = None,
        reasoning_effort: Optional[str] = None,
        timeout: int = 600,
        **kwargs,
    ) -> AsyncResult:
        cli = get_cli_path()
        if not cli:
            raise MissingRequirementsError(
                f"Claude Code CLI not found. Install it ({cls.login_url}) and run 'claude auth login', "
                "or set CLAUDE_CLI_PATH."
            )
        model = cls.get_model(model) if model else cls.default_model
        system = get_system_prompt(messages) or DEFAULT_SYSTEM_PROMPT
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
        request = json.dumps(cls._user_message(messages, media)) + "\n"

        with tempfile.TemporaryDirectory(prefix="g4f-claude-") as workdir:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env=_cli_env(),
                limit=64 * 1024 * 1024,
            )
            try:
                proc.stdin.write(request.encode())
                await proc.stdin.drain()
                proc.stdin.close()
                async for chunk in cls._read_events(proc, timeout):
                    yield chunk
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

    @classmethod
    async def _read_events(cls, proc: asyncio.subprocess.Process, timeout: int) -> AsyncResult:
        streamed = False
        result = None
        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout)
            if not line:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                yield ProviderInfo(**cls.get_dict(), model=event.get("model"))
            elif kind == "stream_event":
                inner = event.get("event", {})
                if inner.get("type") == "content_block_delta":
                    delta = inner.get("delta", {})
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        streamed = True
                        yield delta["text"]
                    elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                        yield Reasoning(delta["thinking"])
            elif kind == "assistant" and not streamed:
                # Fallback when partial messages are not streamed.
                for block in event.get("message", {}).get("content", []):
                    if block.get("type") == "text" and block.get("text"):
                        yield block["text"]
            elif kind == "rate_limit_event":
                cls.rate_limit_info = event.get("rate_limit_info", {})
            elif kind == "result" or "total_cost_usd" in event:
                result = event
        await proc.wait()

        if result is None:
            stderr = (await proc.stderr.read()).decode(errors="replace").strip()
            cls._raise(stderr or f"Claude Code CLI exited with code {proc.returncode}")
        if result.get("is_error") or result.get("subtype", "success") != "success":
            cls._raise(str(result.get("result") or result.get("errors") or result.get("subtype")))
        usage = result.get("usage")
        if usage:
            # The CLI's prompt is cached, so most input tokens are cache reads/writes.
            usage = {k: v for k, v in usage.items() if k in ("input_tokens", "output_tokens", "output_tokens_details")}
            usage["input_tokens"] = sum(
                result["usage"].get(k) or 0
                for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
            )
            yield Usage(**usage)
        yield FinishReason(STOP_REASONS.get(result.get("stop_reason"), "stop"))

    @classmethod
    def _raise(cls, message: str):
        lowered = message.lower()
        if "login" in lowered or "log in" in lowered or "authenticat" in lowered or "oauth" in lowered:
            raise MissingAuthError(f"Claude Code is not signed in: run 'claude auth login'. ({message})")
        if "limit" in lowered or "rate" in lowered or "429" in lowered:
            raise RateLimitError(message)
        raise ResponseError(message)
