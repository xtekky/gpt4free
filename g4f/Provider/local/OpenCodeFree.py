"""OpenCode's free models through the official opencode CLI.

Runs ``opencode run`` (https://opencode.ai, installed separately), so the
requests come from OpenCode's own client and use its free tier the way
OpenCode offers it: no account and no key.  g4f only passes the conversation
on stdin and reads the CLI's JSON events.

OpenCode's free tier is tied to its coding agent, so the agent keeps its
tools.  Every tool runs under the ``ask`` permission, which a non-interactive
run rejects: the model can ask for a tool, but nothing runs.  The CLI works
in an empty temporary directory.

Environment:
    OPENCODE_CLI_PATH            path to the ``opencode`` executable
                                 (default: from PATH, then ~/.opencode/bin/opencode)
    OPENCODE_CONFIG_CONTENT      opencode config as JSON, merged over g4f's
                                 defaults below (e.g. ``{"provider": ...}``)
    OPENCODE_CONFIG,
    OPENCODE_CONFIG_DIR          passed to the CLI unchanged (opencode's own
                                 config file / directory)

Loosening ``permission`` in any of these lets the model run its tools (shell,
file edits, web fetches) on this machine for whoever sends the requests.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional, NoReturn

from ...typing import AsyncResult, Messages, MediaListType
from ...errors import MissingRequirementsError, RateLimitError, ResponseError
from ...providers.response import FinishReason, Reasoning, Usage, ProviderInfo
from ...image import to_bytes, is_data_an_media
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ..helper import format_prompt

#: Tools stay declared (the free tier requires OpenCode's agent as is) but
#: every use needs a permission that a non-interactive run cannot grant.
CLI_CONFIG = {
    "permission": {"*": "ask"},
    "autoupdate": False,
    "share": "disabled",
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged

FINISH_REASONS = {"stop": "stop", "length": "length", "tool-calls": "stop"}


def get_cli_path() -> Optional[str]:
    path = os.environ.get("OPENCODE_CLI_PATH") or shutil.which("opencode")
    if path:
        return path
    default = Path.home() / ".opencode" / "bin" / "opencode"
    return str(default) if default.is_file() else None


def _cli_env() -> dict[str, Any]:
    env = dict(os.environ)
    config = CLI_CONFIG
    custom = os.environ.get("OPENCODE_CONFIG_CONTENT", "").strip()
    if custom:
        try:
            custom = json.loads(custom)
        except json.JSONDecodeError as e:
            raise ValueError(f"OPENCODE_CONFIG_CONTENT is not valid JSON: {e}") from e
        if isinstance(custom, dict):
            config = _merge(config, custom)
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
    return env


def _is_free(model: str) -> bool:
    return model == "big-pickle" or model.endswith("-free")


class OpenCodeFree(AsyncGeneratorProvider, ProviderModelMixin):
    label = "OpenCode (free, via opencode CLI)"
    url = "https://opencode.ai"
    login_url = "https://opencode.ai/docs/#install"

    working = True
    needs_auth = False
    active_by_default = False
    supports_stream = True
    supports_system_message = True
    supports_message_history = True

    default_model = "big-pickle"
    fallback_models = [
        "big-pickle",
        "deepseek-v4.1-flash-free",
        "mimo-v2.6-flash-free",
    ]
    vision_models = ["deepseek-v4.1-flash-free", "mimo-v2.6-flash-free", "nemotron-3.5-super-vl-free"]

    @classmethod
    def get_models(cls, **kwargs: Any) -> list[str]:
        if cls.models:
            return cls.models
        cli = get_cli_path()
        if not cli:
            return cls.fallback_models
        try:
            out = subprocess.run(
                [cli, "models"], capture_output=True, text=True,
                timeout=60, env=_cli_env(), cwd=tempfile.gettempdir(),
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return cls.fallback_models
        models = [
            line.strip().split("/", 1)[1]
            for line in out.splitlines()
            if line.strip().startswith("opencode/") and _is_free(line.strip().split("/", 1)[1])
        ]
        if models:
            cls.models = models
            cls.model_aliases = {
                model.removesuffix("-free"): model
                for model in models if model.endswith("-free")
            }
            cls.live += 1
        return cls.models or cls.fallback_models

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        media: Optional[MediaListType] = None,
        timeout: int = 600,
        **kwargs: Any,
    ) -> AsyncResult:
        cli = get_cli_path()
        if not cli:
            raise MissingRequirementsError(
                f"opencode CLI not found. Install it ({cls.login_url}) or set OPENCODE_CLI_PATH."
            )
        model = cls.get_model(model) if model else cls.default_model
        if not _is_free(model):
            raise ResponseError(f"Model {model} is not one of OpenCode's free models.")
        prompt = format_prompt(messages, include_system=True)

        with tempfile.TemporaryDirectory(prefix="g4f-opencode-") as workdir:
            args = [
                cli, "run",
                "--format", "json",
                "--standalone",
                "--archived",
                "--thinking",
                "-m", f"opencode/{model}",
            ]
            for index, (data, filename) in enumerate(media or []):
                data = to_bytes(data)
                media_type = is_data_an_media(data, filename)
                extension = (media_type if isinstance(media_type, str) else "image/png").split("/")[-1]
                path = Path(workdir) / f"attachment-{index}.{extension}"
                path.write_bytes(data)
                args += ["--file", str(path)]
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=workdir,
                env=_cli_env(),
                limit=64 * 1024 * 1024,
            )
            assert proc.stdin is not None  # stdin=PIPE
            try:
                proc.stdin.write(prompt.encode())
                await proc.stdin.drain()
                proc.stdin.close()
                async for chunk in cls._read_events(proc, model, timeout):
                    yield chunk
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()

    @classmethod
    async def _read_events(cls, proc: asyncio.subprocess.Process, model: str, timeout: int) -> AsyncResult:
        yield ProviderInfo(**cls.get_dict(), model=model)
        usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        finish = None
        got_text = False
        assert proc.stdout is not None and proc.stderr is not None  # PIPE
        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout)
            if not line:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            part = event.get("part") or {}
            if kind == "text" and part.get("text"):
                got_text = True
                yield part["text"]
            elif kind == "reasoning" and part.get("text"):
                yield Reasoning(part["text"])
            elif kind == "step_finish":
                tokens = part.get("tokens") or {}
                cache = tokens.get("cache") or {}
                usage["input_tokens"] += (tokens.get("input") or 0) + (cache.get("read") or 0) + (cache.get("write") or 0)
                usage["output_tokens"] += tokens.get("output") or 0
                usage["reasoning_tokens"] += tokens.get("reasoning") or 0
                finish = part.get("reason") or finish
            elif kind == "error":
                cls._raise(event.get("error") or {})
        await proc.wait()
        if not got_text and proc.returncode:
            stderr = (await proc.stderr.read()).decode(errors="replace").strip()
            raise ResponseError(stderr or f"opencode exited with code {proc.returncode}")
        if usage["input_tokens"] or usage["output_tokens"]:
            yield Usage(
                prompt_tokens=usage["input_tokens"],
                completion_tokens=usage["output_tokens"] + usage["reasoning_tokens"],
                completion_tokens_details={"reasoning_tokens": usage["reasoning_tokens"]},
            )
        yield FinishReason(FINISH_REASONS.get(finish or "", "stop"))

    @staticmethod
    def _raise(error: dict[str, Any]) -> NoReturn:
        message = error.get("message") or json.dumps(error)
        if error.get("status") == 429 or "limit" in str(error.get("type", "")):
            retry_after = error.get("retryAfterMs")
            raise RateLimitError(
                message,
                retry_after=retry_after / 1000 if isinstance(retry_after, (int, float)) else None,
            )
        raise ResponseError(message)
