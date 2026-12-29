"""``g4f cmd``: describe the expected result, a local AI runs an executable.

Usage::

    g4f cmd "show directory"
    g4f cmd --yes "list the 5 largest files here"
    g4f cmd --provider Ollama --model llama3.2 "show free disk space"

The model is asked for exactly one shell command that produces the
described result on this machine. The command is shown and must be
confirmed before it runs (``--yes`` skips the prompt). Output is streamed
and the command's exit code is passed through. If the command fails, the
error is fed back to the model for one corrected attempt (confirmed
again).

Model selection, in order: ``--provider``/``--model`` flags,
``G4F_CMD_PROVIDER``/``G4F_CMD_MODEL`` environment variables, then
gpt4free's own local model stack (the ``Local`` provider, GPT4All GGUF
models via ``g4f[local]``) with Llama 3.2 3B as the default model
(1.92 GB download, 4 GB RAM) instead of the catalog's first entry.
Any provider name works, e.g. ``Ollama`` or ``LlamaCpp`` for other
local servers. There is no command allowlist: the confirmation prompt
is the guard.

``--agent`` switches to the multi-step coding agent (``g4f agent``,
see ``g4f/cli/agent.py``): a plan confirmed step by step, with
container/GPU/VNC status in the prompt and no ``--yes``.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
from typing import Any, Callable, Optional, TextIO

DEFAULT_PROVIDER = "Local"
# Default model for `g4f cmd` with the own local stack: Llama 3.2 3B
# (1.92 GB, 4 GB RAM) rather than the catalog's first entry
# (Qwen2.5-Coder-7B, 4.43 GB / 8 GB RAM). Full catalog name, i.e. the
# GGUF filename minus the extension. Scoped to `g4f cmd`; the Local
# provider's general default is unchanged.
DEFAULT_MODEL = "Llama-3.2-3B-Instruct-Q4_0"

AskModel = Callable[[list[dict[str, str]]], str]
Runner = Callable[[str], "tuple[int, str]"]


def get_cmd_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f cmd",
        description=(
            "Describe the expected result; a local AI proposes a command "
            "and runs it after confirmation. Example: g4f cmd \"show directory\""
        ),
        exit_on_error=exit_on_error,
    )
    parser.add_argument(
        "description",
        nargs="+",
        help="Expected result, e.g. \"show directory\" or \"free disk space\"",
    )
    parser.add_argument(
        "-p",
        "--provider",
        default=os.environ.get("G4F_CMD_PROVIDER", DEFAULT_PROVIDER),
        help=(
            "Provider for the local AI (default: %(default)s, gpt4free's own "
            "local GPT4All models; e.g. Ollama or LlamaCpp also work). "
            "Env: G4F_CMD_PROVIDER"
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=os.environ.get("G4F_CMD_MODEL"),
        help=(
            "Model name (default: Llama 3.2 3B for the Local provider, "
            "otherwise the provider default). Env: G4F_CMD_MODEL"
        ),
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Execute without asking for confirmation",
    )
    parser.add_argument(
        "--agent",
        action="store_true",
        help=(
            "Multi-step coding agent (same as g4f agent): propose a "
            "plan, confirm every command separately; --yes is refused"
        ),
    )
    parser.add_argument(
        "--no-retry",
        action="store_true",
        help="Do not ask the model for a corrected command on failure",
    )
    return parser


def build_messages(
    description: str,
    failed_command: Optional[str] = None,
    error_output: str = "",
) -> list[dict[str, str]]:
    shell = os.environ.get("SHELL") or os.environ.get("COMSPEC") or "sh"
    system = (
        "You translate a described expected result into exactly one shell "
        "command that produces it. Reply with the command only: no "
        "explanation, no markdown fences, one line. The command may use "
        "any executable available on the system.\n"
        f"OS: {platform.system()} {platform.release()} ({platform.machine()})\n"
        f"Shell: {shell}\n"
        f"Working directory: {os.getcwd()}"
    )
    user = f"Expected result: {description}"
    if failed_command:
        user += (
            f"\n\nThe previous command failed:\n{failed_command}\n"
            f"Output:\n{error_output[-2000:]}\n"
            "Reply with one corrected command only."
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def extract_command(text: str) -> str:
    """Pull the single command out of a model reply, robustly."""
    text = (text or "").strip()
    # Fenced code block: take its content.
    fence = re.search(r"```(?:\w+)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    text = re.sub(r"\\\r?\n\s*", "", text)  # One command on several lines.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    # Drop a leading prompt marker / explanation label if present.
    command = lines[0]
    command = re.sub(r"^\$\s+", "", command)
    command = re.sub(r"^(?:command|cmd)\s*:\s*", "", command, flags=re.IGNORECASE)
    if len(command) >= 2 and command[0] == command[-1] and command[0] in "`'\"":
        # Not for: "my program" "my file"
        if command[0] not in command[1:-1]:
            command = command[1:-1].strip()
    return command


def resolve_cmd_model(
    provider: str,
    model: Optional[str],
    catalog: Optional[Any] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Effective model for `g4f cmd`; returns ``(model, note)``.

    An explicit ``--model``/``G4F_CMD_MODEL`` always wins, and other
    providers keep their own default. For the own local stack without a
    model, default to Llama 3.2 3B, checked against the local catalog:
    if it is not in the catalog at runtime, fall back to the catalog's
    first entry with a note. If the catalog cannot be loaded, still use
    the default name (the provider reports the real error then).
    """
    if model or provider.lower() != DEFAULT_PROVIDER.lower():
        return model, None
    if catalog is None:
        try:
            from ..locals.models import get_models

            catalog = get_models()
        except Exception:
            return DEFAULT_MODEL, None
    names = list(catalog)
    if DEFAULT_MODEL in names:
        return DEFAULT_MODEL, None
    for name in names:
        if name.lower() == DEFAULT_MODEL.lower():
            return name, None
    if names:
        return names[0], (
            f"g4f cmd: {DEFAULT_MODEL} not in the local model catalog, "
            f"falling back to {names[0]}."
        )
    return DEFAULT_MODEL, None


def default_ask_model(
    provider: str, model: Optional[str], max_tokens: int = 64
) -> AskModel:
    def ask(messages: list[dict[str, str]]) -> str:
        from ..client import Client
        from ..client.service import convert_to_provider

        client = Client(provider=convert_to_provider(provider))
        response = client.chat.completions.create(
            messages=messages,  # type: ignore[arg-type]
            model=model or "",
            # One short command: near-greedy, capped output. Small
            # local models otherwise ramble to the token limit.
            temperature=0.1,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    return ask


def run_command(
    command: str, cwd: Optional[str] = None
) -> tuple[int, str]:
    """Run *command* in the shell, streaming output; return (exit, output)."""
    process = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    chunks: list[str] = []
    assert process.stdout is not None
    try:
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            chunks.append(line)
        return process.wait(), "".join(chunks)
    except KeyboardInterrupt:
        # Ctrl+C is for the command, which got it as well.
        try:
            process.wait(timeout=5)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            process.kill()
            process.wait()
        return 130, "".join(chunks)
    finally:
        process.stdout.close()


def run_cmd_args(
    args: argparse.Namespace,
    ask_model: Optional[AskModel] = None,
    input_fn: Callable[[str], str] = input,
    runner: Runner = run_command,
    out: Optional[TextIO] = None,
) -> int:
    out = out if out is not None else sys.stdout
    if getattr(args, "agent", False):
        if args.yes:
            print(
                "g4f cmd --agent: --yes is refused; every plan step is "
                "confirmed separately (use g4f agent --dry-run to only "
                "see the plan).",
                file=sys.stderr,
            )
            return 2
        from .agent import DEFAULT_MAX_STEPS, run_agent_args

        agent_args = argparse.Namespace(
            task=list(args.description),
            provider=args.provider,
            model=args.model,
            status=False,
            dry_run=False,
            max_steps=DEFAULT_MAX_STEPS,
            keep_going=False,
            cwd=None,
        )
        return run_agent_args(
            agent_args, ask_model=ask_model, input_fn=input_fn,
            runner=runner, out=out,
        )
    description = " ".join(args.description)
    if ask_model is None:
        model, note = resolve_cmd_model(args.provider, args.model)
        if note:
            print(note, file=sys.stderr)
        ask_model = default_ask_model(args.provider, model)

    failed_command: Optional[str] = None
    error_output = ""
    attempts = 1 if args.no_retry else 2
    for _ in range(attempts):
        try:
            reply = ask_model(build_messages(description, failed_command, error_output))
        except Exception as exc:  # provider/model unavailable etc.
            print(f"g4f cmd: could not ask {args.provider}: {exc}", file=sys.stderr)
            if args.provider == DEFAULT_PROVIDER:
                print(
                    "Hint: gpt4free's own local models need the gpt4all "
                    "package (pip install -U 'g4f[local]') and download a "
                    "GGUF model on first use. Or use another local "
                    "provider, e.g. --provider Ollama.",
                    file=sys.stderr,
                )
            return 1
        command = extract_command(reply)
        if not command:
            print("g4f cmd: model returned no command.", file=sys.stderr)
            return 1
        print(f"$ {command}", file=out)
        if not args.yes:
            try:
                answer = input_fn("Run this command? [y/N] ")
            except (EOFError, KeyboardInterrupt):
                print(file=out)
                return 130
            if answer.strip().lower() not in ("y", "yes"):
                print("Aborted.", file=out)
                return 130
        exit_code, error_output = runner(command)
        if exit_code in (0, 130):  # Done, or stopped with Ctrl+C.
            return exit_code
        failed_command = command
    return exit_code
