"""``g4f agent``: multi-step coding plan, confirmed step by step.

Usage::

    g4f agent "add a --verbose flag to the CLI and run the tests"
    g4f agent --dry-run "show what would change to fix the build"
    g4f agent --status
    g4f cmd --agent "same, via the cmd entry point"

Unlike ``g4f cmd`` (exactly one command, ``--yes`` allowed), the agent
asks the model for a short plan of shell commands and confirms *every*
step separately: Enter skips a step, ``q`` stops the rest. There is
deliberately no ``--yes`` here, so a plan can never run unattended by
accident. A failed step stops the plan (later steps usually depend on
it) unless ``--keep-going`` is given. Each step runs in its own shell
in the working directory, so ``cd`` does not carry over between steps.

Before asking the model, the environment is probed -- container
markers (``G4F_CONTAINER=1`` from the Android app, ``/.dockerenv``,
``/g4f-scripts``), the desktop stack from ``projects/android``
(``DISPLAY``, ``G4F_VNC_PORT``/``G4F_VNC_HOST``, ``G4F_NOVNC_DIR``,
Xvnc/XFCE tools) and GPU device nodes/tools -- and the result is both
shown to the user and put in the prompt, so the model does not propose
GUI commands without a display or GPU work without a device. Detection
only reports what is present; a detected GPU node is not proof that
the GPU is usable from inside the container (PRoot has no GPU
passthrough on Android, for example). ``--status`` prints the probe
and exits without asking a model.

Provider/model selection is shared with ``g4f cmd``: ``--provider`` /
``--model``, then ``G4F_CMD_PROVIDER`` / ``G4F_CMD_MODEL``, then
gpt4free's own local model stack.
"""

from __future__ import annotations

import argparse
import glob as glob_module
import json
import os
import platform
import re
import shutil
import socket
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, TextIO

from .cmd import (
    DEFAULT_PROVIDER,
    AskModel,
    Runner,
    default_ask_model,
    resolve_cmd_model,
    run_command,
)

DEFAULT_MAX_STEPS = 8
MAX_STEPS_LIMIT = 20

DESKTOP_TOOLS = ("Xvnc", "startxfce4", "g4f-desktop", "dbus-run-session")
GPU_TOOLS = ("nvidia-smi", "vulkaninfo")
GPU_DEVICE_GLOBS = ("/dev/dri/card*", "/dev/dri/renderD*", "/dev/nvidia[0-9]*")
GPU_DEVICE_PATHS = ("/dev/kgsl-3d0", "/dev/mali0")  # Adreno / Mali (Android)


@dataclass(frozen=True)
class PlanStep:
    description: str
    command: str


@dataclass(frozen=True)
class EnvironmentStatus:
    container: bool
    container_markers: tuple[str, ...]
    display: Optional[str]
    x_socket: Optional[bool]  # None: no local display to check
    vnc_host: str
    vnc_port: Optional[int]
    vnc_port_invalid: Optional[str]
    vnc_reachable: Optional[bool]  # None: no port configured
    novnc_dir: str
    novnc_present: bool
    desktop_tools: tuple[str, ...]
    gpu_devices: tuple[str, ...]
    gpu_tools: tuple[str, ...]

    @property
    def gpu_detected(self) -> bool:
        return bool(self.gpu_devices or self.gpu_tools)


def _tcp_reachable(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_environment(
    env: Optional[Mapping[str, str]] = None,
    path_exists: Callable[[str], bool] = os.path.exists,
    which: Callable[[str], Optional[str]] = shutil.which,
    glob_fn: Callable[[str], list[str]] = glob_module.glob,
    connect_fn: Callable[[str, int], bool] = _tcp_reachable,
) -> EnvironmentStatus:
    """Probe container / desktop / VNC / GPU presence. Read-only.

    The only network touch is one short TCP connect to the configured
    VNC host/port (``G4F_VNC_HOST``/``G4F_VNC_PORT``, the same variables
    the API's ``/desktop/`` noVNC relay uses; the Android container
    exports port 5901, the sandbox 5900).
    """
    env = os.environ if env is None else env

    markers: list[str] = []
    if env.get("G4F_CONTAINER") == "1":
        markers.append("G4F_CONTAINER=1")
    for path, label in (
        ("/.dockerenv", "/.dockerenv"),
        ("/run/.containerenv", "/run/.containerenv"),
        ("/g4f-scripts", "/g4f-scripts (Android container)"),
        ("/g4f-bin", "/g4f-bin (Android container)"),
    ):
        if path_exists(path):
            markers.append(label)

    display = env.get("DISPLAY") or None
    x_socket: Optional[bool] = None
    if display:
        match = re.match(r"^(?:[^:]*):(\d+)(?:\.\d+)?$", display)
        # Only a local display (":1", "unix:1") has a socket to check;
        # "host:0" is remote and stays unknown.
        if match and display.split(":")[0] in ("", "unix"):
            x_socket = path_exists(f"/tmp/.X11-unix/X{match.group(1)}")

    vnc_host = env.get("G4F_VNC_HOST") or "127.0.0.1"
    vnc_port: Optional[int] = None
    vnc_port_invalid: Optional[str] = None
    raw_port = (env.get("G4F_VNC_PORT") or "").strip()
    if raw_port:
        try:
            vnc_port = int(raw_port)
            if not 1 <= vnc_port <= 65535:
                raise ValueError
        except ValueError:
            vnc_port = None
            vnc_port_invalid = raw_port
    vnc_reachable = (
        connect_fn(vnc_host, vnc_port) if vnc_port is not None else None
    )

    novnc_dir = env.get("G4F_NOVNC_DIR") or "/usr/share/novnc"

    gpu_devices: list[str] = []
    for pattern in GPU_DEVICE_GLOBS:
        gpu_devices.extend(sorted(glob_fn(pattern)))
    gpu_devices.extend(path for path in GPU_DEVICE_PATHS if path_exists(path))

    return EnvironmentStatus(
        container=bool(markers),
        container_markers=tuple(markers),
        display=display,
        x_socket=x_socket,
        vnc_host=vnc_host,
        vnc_port=vnc_port,
        vnc_port_invalid=vnc_port_invalid,
        vnc_reachable=vnc_reachable,
        novnc_dir=novnc_dir,
        novnc_present=path_exists(novnc_dir),
        desktop_tools=tuple(tool for tool in DESKTOP_TOOLS if which(tool)),
        gpu_devices=tuple(dict.fromkeys(gpu_devices)),
        gpu_tools=tuple(tool for tool in GPU_TOOLS if which(tool)),
    )


def format_status(status: EnvironmentStatus) -> str:
    lines = []
    if status.container:
        lines.append(f"Container: yes ({', '.join(status.container_markers)})")
    else:
        lines.append("Container: not detected")
    if status.display:
        if status.x_socket is True:
            socket_note = "X socket present"
        elif status.x_socket is False:
            socket_note = "X socket missing"
        else:
            socket_note = "remote display"
        lines.append(f"Display: {status.display} ({socket_note})")
    else:
        lines.append("Display: not set (no GUI commands)")
    if status.vnc_port_invalid is not None:
        lines.append(f"VNC: invalid G4F_VNC_PORT={status.vnc_port_invalid!r}")
    elif status.vnc_port is not None:
        reach = "reachable" if status.vnc_reachable else "not reachable"
        lines.append(f"VNC: {status.vnc_host}:{status.vnc_port} ({reach})")
    else:
        lines.append("VNC: not configured (G4F_VNC_PORT unset)")
    lines.append(
        f"noVNC: {status.novnc_dir} "
        f"({'present' if status.novnc_present else 'missing'})"
    )
    lines.append(
        "Desktop tools: "
        + (", ".join(status.desktop_tools) if status.desktop_tools else "none found")
    )
    if status.gpu_detected:
        found = list(status.gpu_devices) + list(status.gpu_tools)
        lines.append(
            f"GPU: detected ({', '.join(found)}); detection is not proof "
            "the GPU is usable from here"
        )
    else:
        lines.append("GPU: none detected")
    return "\n".join(lines)


def _is_hidden(char: str) -> bool:
    """Control characters, and characters that change the order of a text."""
    return (unicodedata.category(char) == "Cc" and char != "\t") or (
        "\u202a" <= char <= "\u202e" or "\u2066" <= char <= "\u2069"
    )


def _clean_step(description: str, command: str) -> Optional[PlanStep]:
    command = command.strip()
    # `command`, but not: echo `date`
    quoted = re.fullmatch(r"(`+)([^`]+)\1", command)
    if quoted:
        command = quoted.group(2).strip()
    command = re.sub(r"^\$\s+", "", command)
    # One shell line per step: a multi-line command would run parts the
    # confirmation prompt did not show as one step. Control characters
    # (\r, escape sequences, ...) could hide parts of it on screen.
    if not command or any(map(_is_hidden, command)):
        return None
    description = "".join(" " if _is_hidden(char) else char for char in description)
    return PlanStep(description.strip() or command, command)


_COMMAND_LINE_RE = re.compile(
    r"^[ \t]*(?:[-*]|\d+[.)])?[ \t]*\$[ \t]+(.+)$", re.MULTILINE
)


def parse_plan(text: str, max_steps: int = DEFAULT_MAX_STEPS) -> list[PlanStep]:
    """Pull plan steps out of a model reply, robustly.

    Accepted shapes: a JSON array of ``{"step": ..., "command": ...}``
    (or plain command strings), ``STEP:``/``$ command`` pairs (the
    format the prompt asks for), ``description :: command`` lines, and
    bare ``$ command`` lines. Free-text explanation alone yields no
    steps, so prose is never executed as a command.
    """
    text = (text or "").strip()
    steps: list[PlanStep] = []
    if max_steps < 1:
        return steps

    # JSON plan: decode the first JSON array/object that yields steps.
    # raw_decode (not a greedy regex) so trailing prose containing
    # brackets, e.g. "[{...}] note [done]", cannot swallow the plan.
    # Not for a plan in the format of the prompt: its commands can have JSON.
    decoder = json.JSONDecoder()
    json_starts = [] if _COMMAND_LINE_RE.search(text) else re.finditer(r"[\[{]", text)
    for match in json_starts:
        try:
            items, _end = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(items, dict):
            items = items.get("steps") or items.get("plan")
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                step = _clean_step(
                    str(item.get("step") or item.get("description") or ""),
                    str(item.get("command") or item.get("cmd") or ""),
                )
            elif isinstance(item, str):
                step = _clean_step("", item)
            else:
                step = None
            if step:
                steps.append(step)
        if steps:
            return steps[:max_steps]

    fences = re.findall(r"```(?:\w+)?\s*\n?(.*?)```", text, re.DOTALL)
    if len(fences) == 1:
        text = fences[0]
    elif fences:
        # One block per step: the descriptions are between them.
        text = re.sub(r"^\s*```.*$", "", text, flags=re.MULTILINE)
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        step_match = re.match(r"^(?:\d+[.)]\s*)?STEP\s*:\s*(.+)$", line, re.I)
        if step_match:
            pending = step_match.group(1).strip()
            continue
        command_match = _COMMAND_LINE_RE.match(line)
        # With a "$" it is a command: $ pytest test_a.py::test_b
        if "::" in line and not command_match:
            description, _, command = line.partition("::")
            description = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", description.strip())
            step = _clean_step(description, command)
            if step:
                steps.append(step)
                pending = ""
            continue
        if command_match:
            step = _clean_step(pending, command_match.group(1))
            if step:
                steps.append(step)
            pending = ""
    return steps[:max_steps]


def build_agent_messages(
    task: str,
    status: EnvironmentStatus,
    max_steps: int = DEFAULT_MAX_STEPS,
    cwd: Optional[str] = None,
) -> list[dict[str, str]]:
    shell = os.environ.get("SHELL") or os.environ.get("COMSPEC") or "sh"
    system = (
        "You are a coding agent. Reply with a short plan of shell "
        f"commands (at most {max_steps} steps) that completes the task. "
        "Use exactly this format, nothing else:\n"
        "STEP: <what this step does>\n"
        "$ <one shell command>\n"
        "Rules: every command is confirmed by the user before it runs "
        "and runs in its own shell in the working directory, so `cd` "
        "does not carry over (combine it into the same step). Prefer "
        "non-interactive commands and tools already installed. Do not "
        "propose GUI commands unless a display is present, and do not "
        "assume a GPU unless one is detected. Name destructive effects "
        "(deleting, overwriting, installing) in the STEP line."
    )
    user = (
        f"Task: {task}\n\n"
        f"Environment:\n{format_status(status)}\n"
        f"OS: {platform.system()} {platform.release()} ({platform.machine()})\n"
        f"Shell: {shell}\n"
        f"Working directory: {cwd or os.getcwd()}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _max_steps(value: str) -> int:
    steps = int(value)
    if not 1 <= steps <= MAX_STEPS_LIMIT:
        raise argparse.ArgumentTypeError(
            f"--max-steps must be between 1 and {MAX_STEPS_LIMIT}"
        )
    return steps


def get_agent_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f agent",
        description=(
            "Describe a coding task; a local AI proposes a multi-step "
            "plan and every command is confirmed separately before it "
            "runs. There is no --yes: a plan never runs unattended. "
            "Example: g4f agent \"fix the failing test and rerun it\""
        ),
        exit_on_error=exit_on_error,
    )
    parser.add_argument(
        "task",
        nargs="*",
        help="Task to plan, e.g. \"add a --verbose flag and run the tests\"",
    )
    parser.add_argument(
        "-p",
        "--provider",
        default=os.environ.get("G4F_CMD_PROVIDER", DEFAULT_PROVIDER),
        help=(
            "Provider for the local AI (default: %(default)s, shared "
            "with g4f cmd). Env: G4F_CMD_PROVIDER"
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=os.environ.get("G4F_CMD_MODEL"),
        help="Model name (default: as g4f cmd). Env: G4F_CMD_MODEL",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print container/GPU/VNC status and exit (no model asked)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the plan only; execute nothing",
    )
    parser.add_argument(
        "--max-steps",
        type=_max_steps,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum plan steps (default: %(default)s, max {MAX_STEPS_LIMIT})",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue after a failed step (default: stop the plan)",
    )
    parser.add_argument(
        "--cwd",
        default=None,
        help="Working directory for the plan's commands (default: current)",
    )
    return parser


def run_agent_args(
    args: argparse.Namespace,
    ask_model: Optional[AskModel] = None,
    input_fn: Callable[[str], str] = input,
    runner: Optional[Runner] = None,
    out: Optional[TextIO] = None,
    status: Optional[EnvironmentStatus] = None,
) -> int:
    out = out if out is not None else sys.stdout
    if status is None:
        status = detect_environment()
    if getattr(args, "status", False):
        print(format_status(status), file=out)
        return 0

    task = " ".join(getattr(args, "task", []) or []).strip()
    if not task:
        print(
            "g4f agent: describe a task, or use --status. "
            "Example: g4f agent \"run the tests and fix failures\"",
            file=sys.stderr,
        )
        return 2
    cwd = getattr(args, "cwd", None)
    if cwd and not os.path.isdir(cwd):
        print(f"g4f agent: --cwd is not a directory: {cwd}", file=sys.stderr)
        return 2
    max_steps = getattr(args, "max_steps", DEFAULT_MAX_STEPS)

    if ask_model is None:
        model, note = resolve_cmd_model(args.provider, args.model)
        if note:
            print(note, file=sys.stderr)
        # A plan needs more room than g4f cmd's single command.
        ask_model = default_ask_model(args.provider, model, max_tokens=1024)
    try:
        reply = ask_model(build_agent_messages(task, status, max_steps, cwd))
    except Exception as exc:  # provider/model unavailable etc.
        print(f"g4f agent: could not ask {args.provider}: {exc}", file=sys.stderr)
        if args.provider == DEFAULT_PROVIDER:
            print(
                "Hint: gpt4free's own local models need the gpt4all "
                "package (pip install -U 'g4f[local]') and download a "
                "GGUF model on first use. Or use another local "
                "provider, e.g. --provider Ollama.",
                file=sys.stderr,
            )
        return 1

    steps = parse_plan(reply, max_steps)
    if not steps:
        print("g4f agent: model returned no usable plan.", file=sys.stderr)
        return 1

    print(format_status(status), file=out)
    print(f"\nPlan ({len(steps)} step{'s' if len(steps) != 1 else ''}):", file=out)
    for index, step in enumerate(steps, 1):
        print(f"  {index}. {step.description}\n     $ {step.command}", file=out)
    if getattr(args, "dry_run", False):
        print("\nDry run: nothing executed.", file=out)
        return 0

    if runner is None:
        runner = lambda command: run_command(command, cwd=cwd)  # noqa: E731

    executed = skipped = 0
    first_failure = 0
    for index, step in enumerate(steps, 1):
        try:
            answer = input_fn(f"Run step {index}/{len(steps)}? [y/N/q] ")
        except (EOFError, KeyboardInterrupt):
            print(file=out)
            return 130
        answer = answer.strip().lower()
        if answer in ("q", "quit"):
            print("Stopped.", file=out)
            return 130
        if answer not in ("y", "yes"):
            skipped += 1
            print(f"Skipped step {index}.", file=out)
            continue
        print(f"$ {step.command}", file=out)
        exit_code, _ = runner(step.command)
        executed += 1
        if exit_code != 0:
            first_failure = first_failure or exit_code
            print(f"Step {index} failed (exit {exit_code}).", file=out)
            if not getattr(args, "keep_going", False):
                print("Stopping the plan; later steps may depend on it.", file=out)
                return exit_code
    print(f"Done: {executed} executed, {skipped} skipped.", file=out)
    return first_failure
