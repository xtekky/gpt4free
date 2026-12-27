"""Launch and configure coding-agent harnesses against a g4f server.

Every harness speaks one of the four APIs served by g4f:

* anthropic  - Anthropic Messages      (/v1/messages)
* chat       - OpenAI Chat Completions (/v1/chat/completions)
* responses  - OpenAI Responses        (/v1/responses)
* gemini     - Gemini generateContent  (/v1beta/models/{model}:generateContent)

Models from any provider are addressed as "Provider:model" (for example
"Pollinations:openai" or "GeminiCLI:gemini-3-pro-preview"), or with a plain model
name that g4f routes automatically.

CLI usage::

    g4f harness list
    g4f harness claude --opus Pollinations:openai --haiku Ollama:qwen3 --run
    g4f harness codex --model GeminiCLI:gemini-3-pro-preview --print
    g4f harness aider --model Ollama:qwen3-coder --run -- --no-auto-commits
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import DEFAULT_PORT

DEFAULT_TOKEN = "g4f"

APIS = {
    "anthropic": "Anthropic Messages (/v1/messages)",
    "chat": "OpenAI Chat Completions (/v1/chat/completions)",
    "responses": "OpenAI Responses (/v1/responses)",
    "gemini": "Gemini generateContent (/v1beta/models/{model}:generateContent)",
}


@dataclass
class HarnessContext:
    server: str            # e.g. http://localhost:1337 (no trailing slash)
    provider: Optional[str]
    model: Optional[str]
    api_key: str
    tiers: Dict[str, str] = field(default_factory=dict)  # claude tier -> model
    # Where the agent's tools come from (harnesses that support it):
    # "g4f" the local g4f MCP server, "sandbox" the server's /mcp (tools run
    # where that server runs, e.g. the sandbox container), "native" the
    # harness's own tools.
    tools: str = "g4f"

    @property
    def root(self) -> str:
        """Server root, optionally pinned to one provider (/api/{provider})."""
        if self.provider:
            return f"{self.server}/api/{self.provider}"
        return self.server

    @property
    def openai_base(self) -> str:
        return f"{self.root}/v1"

    @property
    def model_or_default(self) -> str:
        return self.model or "auto"


@dataclass
class HarnessPlan:
    env: Dict[str, str] = field(default_factory=dict)
    args: List[str] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)   # path -> content (written only with --write-config)
    notes: List[str] = field(default_factory=list)


@dataclass
class Harness:
    id: str
    name: str
    api: str
    binary: Optional[str]
    build: Callable[[HarnessContext], HarnessPlan]
    aliases: Tuple[str, ...] = ()
    homepage: str = ""

    @property
    def launchable(self) -> bool:
        return self.binary is not None


def _openai_env(ctx: HarnessContext, *extra_prefixes: str) -> Dict[str, str]:
    env = {
        "OPENAI_BASE_URL": ctx.openai_base,
        "OPENAI_API_BASE": ctx.openai_base,
        "OPENAI_API_KEY": ctx.api_key,
    }
    for prefix in extra_prefixes:
        env[f"{prefix}_BASE_URL"] = ctx.openai_base
        env[f"{prefix}_API_KEY"] = ctx.api_key
    return env


# --------------------------------------------------------------------------- #
# Harness definitions                                                         #
# --------------------------------------------------------------------------- #

def _claude_code(ctx: HarnessContext) -> HarnessPlan:
    env = {
        "ANTHROPIC_BASE_URL": ctx.root,
        "ANTHROPIC_AUTH_TOKEN": ctx.api_key,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    if ctx.model:
        env["ANTHROPIC_MODEL"] = ctx.model
    for tier, model in ctx.tiers.items():
        env[f"ANTHROPIC_DEFAULT_{tier.upper()}_MODEL"] = model
    if "haiku" in ctx.tiers:
        env["ANTHROPIC_SMALL_FAST_MODEL"] = ctx.tiers["haiku"]
    notes = [
        "Claude Code tiers (Fable, Opus, Sonnet, Haiku) can also be routed on the "
        "server with G4F_CLAUDE_<TIER>_MODEL or the claude_code: section in config.yaml.",
    ]
    return HarnessPlan(env=env, notes=notes)


def _codex(ctx: HarnessContext) -> HarnessPlan:
    provider = (
        'model_providers.g4f={name="gpt4free",base_url="%s",wire_api="responses",env_key="G4F_API_KEY"}'
        % ctx.openai_base
    )
    args = ["-c", provider, "-c", "model_provider=g4f", "-m", ctx.model_or_default]
    toml = (
        "# ~/.codex/config.toml\n"
        'model_provider = "g4f"\n'
        f'model = "{ctx.model_or_default}"\n\n'
        "[model_providers.g4f]\n"
        'name = "gpt4free"\n'
        f'base_url = "{ctx.openai_base}"\n'
        'wire_api = "responses"\n'
        'env_key = "G4F_API_KEY"\n'
    )
    return HarnessPlan(env={"G4F_API_KEY": ctx.api_key}, args=args,
                       files={"~/.codex/config.toml": toml})


def _pi(ctx: HarnessContext) -> HarnessPlan:
    models = json.dumps({
        "providers": {
            "g4f": {
                "baseUrl": ctx.openai_base,
                "api": "openai-completions",
                "apiKey": "G4F_API_KEY",
                "models": [{"id": ctx.model_or_default, "name": ctx.model_or_default,
                            "reasoning": True, "input": ["text", "image"]}],
            }
        }
    }, indent=2)
    return HarnessPlan(
        env={"G4F_API_KEY": ctx.api_key},
        args=["--provider", "g4f", "--model", ctx.model_or_default],
        files={"~/.pi/agent/models.json": models + "\n"},
    )


TOOL_MODES = ("g4f", "sandbox", "native")

#: OpenCode built-in tools the g4f MCP server replaces (file_read, file_write,
#: replace_string_in_file, apply_patch, file_search_glob, grep_search,
#: file_list, fetch_webpage, web_search). The shell is replaced only where the
#: MCP server offers shell_execute: OpenCode 2 calls it "shell", OpenCode 1
#: "bash".
OPENCODE_REPLACED_TOOLS = ("read", "write", "edit", "patch", "glob", "grep", "list", "webfetch", "websearch")
OPENCODE_SHELL_TOOLS = ("shell", "bash")


def _opencode_major_version() -> Optional[int]:
    """Major version of the installed opencode, or None when unknown."""
    executable = shutil.which("opencode")
    if executable is None:
        return None
    try:
        output = subprocess.run([executable, "--version"], capture_output=True,
                                text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"(\d+)\.\d+", output or "")
    return int(match.group(1)) if match else None


def _g4f_mcp_command() -> List[str]:
    """Command that starts this g4f installation's MCP server (stdio)."""
    return [sys.executable, "-m", "g4f", "mcp"]


def _g4f_mcp_environment() -> Dict[str, str]:
    # The MCP file tools work inside G4F_DIR: make that the directory
    # OpenCode was opened in. OpenCode substitutes {env:PWD} itself.
    env = {"G4F_DIR": "{env:PWD}"}
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not any(part in package_root for part in ("site-packages", "dist-packages")):
        # A source checkout: the MCP process starts in the project directory,
        # where "-m g4f" would not find this checkout.
        env["PYTHONPATH"] = package_root
    return env


def _local_mcp_shell() -> bool:
    """Whether the local g4f MCP server should offer shell_execute.

    The server itself never enables the shell from container detection
    alone (issue #3652); it needs ``G4F_MCP_SHELL=1``.  A harness launched
    inside a sandbox is the deliberate opt-in case: the generated config
    writes that variable into the local stdio server's environment (see
    ``_opencode``), which is not network-exposed.  An explicit
    ``G4F_MCP_SAFE_MODE=1`` still wins.
    """
    from .mcp.sandbox import detect_sandbox, safe_mode_override, shell_override
    if safe_mode_override() is True:
        return False
    if shell_override() is not None:
        return shell_override() is True
    return detect_sandbox()


def _remote_mcp_shell(ctx: HarnessContext) -> bool:
    """Whether the server's /mcp offers shell_execute (GET /mcp reports it)."""
    import urllib.request
    request = urllib.request.Request(f"{ctx.server}/mcp", headers={"Authorization": f"Bearer {ctx.api_key}"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return bool(json.load(response).get("shell_execute"))
    except Exception:
        return False


def _opencode(ctx: HarnessContext) -> HarnessPlan:
    config: Dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "g4f": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "gpt4free",
                "options": {"baseURL": ctx.openai_base, "apiKey": ctx.api_key},
                "models": {ctx.model_or_default: {"name": ctx.model_or_default, "tool_call": True, "reasoning": True}},
            }
        },
        "model": f"g4f/{ctx.model_or_default}",
    }
    notes = []
    if ctx.tools in ("g4f", "sandbox"):
        legacy = (_opencode_major_version() or 2) < 2
        if ctx.tools == "sandbox":
            server: Dict[str, Any] = {"type": "remote", "url": f"{ctx.server}/mcp",
                      "headers": {"Authorization": f"Bearer {ctx.api_key}"}}
            if not legacy:
                server["oauth"] = False
            shell = _remote_mcp_shell(ctx)
            notes.append(f"Tools run on {ctx.server} (its /mcp), in that server's workspace.")
        else:
            shell = _local_mcp_shell()
            environment = _g4f_mcp_environment()
            if shell:
                # Explicit opt-in for this local stdio server only; the
                # network /mcp route stays shell-less without it.
                environment["G4F_MCP_SHELL"] = "1"
            server = {"type": "local", "command": _g4f_mcp_command(),
                      "environment": environment}
            notes.append("Tools come from the local g4f MCP server, working in the directory OpenCode is opened in.")
        replaced = list(OPENCODE_REPLACED_TOOLS) + (list(OPENCODE_SHELL_TOOLS) if shell else [])
        if legacy:
            # OpenCode 1: a flat mcp map and a tools on/off map.
            config["mcp"] = {"g4f": {**server, "enabled": True}}
            config["tools"] = {name: False for name in replaced}
        else:
            # OpenCode 2: call the MCP tools directly (not through Code Mode)
            # and deny the built-ins they replace.
            config["mcp"] = {"servers": {"g4f": {**server, "codemode": False}}}
            config["permissions"] = [{"action": name, "resource": "*", "effect": "deny"} for name in replaced]
        if shell:
            notes.append("Shell commands run through g4f shell_execute (explicit G4F_MCP_SHELL=1 opt-in for the local MCP server).")
        else:
            notes.append("OpenCode keeps its own shell: the g4f MCP server offers shell_execute only "
                         "with the G4F_MCP_SHELL=1 opt-in (set automatically in a sandbox, or use --tools sandbox).")
    content = json.dumps(config, indent=2)
    return HarnessPlan(env={"OPENCODE_CONFIG_CONTENT": json.dumps(config)},
                       files={"opencode.json": content + "\n"}, notes=notes)


def _cline(ctx: HarnessContext) -> HarnessPlan:
    notes = [
        "In Cline settings choose API Provider 'OpenAI Compatible' and set:",
        f"  Base URL: {ctx.openai_base}",
        f"  API Key:  {ctx.api_key}",
        f"  Model ID: {ctx.model_or_default}",
        "Enable 'Supports images' / 'Supports reasoning' as needed.",
    ]
    return HarnessPlan(env=_openai_env(ctx), notes=notes)


def _hermes(ctx: HarnessContext) -> HarnessPlan:
    yaml_cfg = (
        "# ~/.hermes/config.yaml\n"
        "model:\n"
        "  provider: custom\n"
        f"  base_url: {ctx.openai_base}\n"
        f"  default: {ctx.model_or_default}\n"
    )
    return HarnessPlan(env=_openai_env(ctx), files={"~/.hermes/config.yaml": yaml_cfg})


def _deepseek(ctx: HarnessContext) -> HarnessPlan:
    env = _openai_env(ctx, "DEEPSEEK")
    env["DEEPSEEK_MODEL"] = ctx.model_or_default
    return HarnessPlan(env=env, notes=["DeepSeek Harness uses the OpenAI-compatible Chat Completions API."])


def _grok(ctx: HarnessContext) -> HarnessPlan:
    env = _openai_env(ctx, "GROK", "XAI")
    env["GROK_MODEL"] = ctx.model_or_default
    return HarnessPlan(env=env, args=["--model", ctx.model_or_default])


def _muse(ctx: HarnessContext) -> HarnessPlan:
    env = _openai_env(ctx, "MUSE")
    env["MUSE_MODEL"] = ctx.model_or_default
    return HarnessPlan(env=env, notes=["Muse Code uses the OpenAI-compatible Chat Completions API."])


def _aider(ctx: HarnessContext) -> HarnessPlan:
    return HarnessPlan(
        env={"OPENAI_API_BASE": ctx.openai_base, "OPENAI_API_KEY": ctx.api_key},
        args=["--openai-api-base", ctx.openai_base, "--model", f"openai/{ctx.model_or_default}"],
        notes=["Aider sends the model as openai/<model>; g4f receives <model>."],
    )


def _antigravity(ctx: HarnessContext) -> HarnessPlan:
    env = {
        "GOOGLE_GEMINI_BASE_URL": ctx.root,
        "GEMINI_API_KEY": ctx.api_key,
        "GOOGLE_API_KEY": ctx.api_key,
    }
    if ctx.model:
        env["GEMINI_MODEL"] = ctx.model
    return HarnessPlan(env=env, args=["--model", ctx.model_or_default] if ctx.model else [])


def _vscode(ctx: HarnessContext) -> HarnessPlan:
    settings = {
        "github.copilot.chat.customOAIModels": {
            ctx.model_or_default: {
                "name": f"{ctx.model_or_default} (gpt4free)",
                "url": f"{ctx.openai_base}/chat/completions",
                "toolCalling": True,
                "vision": True,
                "thinking": True,
                "maxInputTokens": 128000,
                "maxOutputTokens": 16000,
                "requiresAPIKey": False,
            }
        }
    }
    return HarnessPlan(
        files={"settings.json (VS Code user settings)": json.dumps(settings, indent=2) + "\n"},
        notes=["Merge the snippet into your VS Code settings.json, then pick the model in the Chat model picker."],
    )


HARNESSES: Dict[str, Harness] = {h.id: h for h in [
    Harness("claude", "Claude Code", "anthropic", "claude", _claude_code, ("claude-code",)),
    Harness("codex", "Codex", "responses", "codex", _codex),
    Harness("pi", "Pi", "chat", "pi", _pi),
    Harness("opencode", "OpenCode", "chat", "opencode", _opencode),
    Harness("cline", "Cline", "chat", "cline", _cline),
    Harness("hermes", "Hermes", "chat", "hermes", _hermes),
    Harness("deepseek", "DeepSeek Harness", "chat", "deepseek", _deepseek, ("deepseek-harness",)),
    Harness("grok-build", "Grok Build", "chat", "grok", _grok, ("grok",)),
    Harness("muse-code", "Muse Code", "chat", "muse", _muse, ("muse",)),
    Harness("aider", "Aider", "chat", "aider", _aider),
    Harness("antigravity", "Antigravity CLI", "gemini", "antigravity", _antigravity, ("antigravity-cli", "agy")),
    Harness("vscode", "VS Code Chat", "chat", None, _vscode, ("vscode-chat", "code")),
]}


def get_harness(name: str) -> Harness:
    key = name.lower().replace("_", "-").replace(" ", "-")
    if key in HARNESSES:
        return HARNESSES[key]
    for harness in HARNESSES.values():
        if key in harness.aliases:
            return harness
    raise KeyError(f"Unknown harness '{name}'. Available: {', '.join(HARNESSES)}")


def build_plan(harness: Harness, server: str, provider: Optional[str] = None, model: Optional[str] = None,
               api_key: Optional[str] = None, tiers: Optional[Dict[str, Optional[str]]] = None,
               tools: Optional[str] = None) -> HarnessPlan:
    ctx = HarnessContext(
        server=server.rstrip("/"),
        provider=provider or None,
        model=model or None,
        api_key=api_key or DEFAULT_TOKEN,
        tiers={k: v for k, v in (tiers or {}).items() if v},
        tools=tools or "g4f",
    )
    return harness.build(ctx)


def format_plan(harness: Harness, plan: HarnessPlan, shell: str = "posix") -> str:
    lines = [f"# {harness.name}  ->  {APIS[harness.api]}"]
    for key, value in plan.env.items():
        if shell == "powershell":
            quoted = value.replace("'", "''")
            lines.append(f"$env:{key} = '{quoted}'")
        else:
            lines.append(f"export {key}={shlex.quote(value)}")
    if harness.binary:
        lines.append(" ".join([harness.binary] + [shlex.quote(a) for a in plan.args]))
    for path, content in plan.files.items():
        lines.append("")
        lines.append(f"# --- {path} ---")
        lines.append(content.rstrip("\n"))
    for note in plan.notes:
        lines.append(f"# {note}")
    return "\n".join(lines)


def write_files(plan: HarnessPlan) -> List[str]:
    written = []
    for path, content in plan.files.items():
        if " " in path:  # descriptive entries such as VS Code settings are not written
            continue
        target = os.path.expanduser(path)
        if os.path.exists(target):
            with open(target, "r", encoding="utf-8", errors="replace") as fh:
                if fh.read() == content:
                    continue
            # Keep older backups: the first one has the user's own settings.
            backup, number = target + ".bak", 1
            while os.path.exists(backup):
                backup, number = f"{target}.bak{number}", number + 1
            shutil.copy2(target, backup)
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        written.append(target)
    return written


def launch(harness: Harness, plan: HarnessPlan, extra_args: Optional[List[str]] = None) -> int:
    if not harness.binary:
        raise RuntimeError(f"{harness.name} is not a command-line program; use --print for setup instructions.")
    executable = shutil.which(harness.binary)
    if executable is None:
        raise FileNotFoundError(f"'{harness.binary}' was not found in PATH. Install {harness.name} first.")
    env = {**os.environ, **plan.env}
    process = subprocess.Popen([executable, *plan.args, *(extra_args or [])], env=env)
    while True:
        try:
            return process.wait()
        except KeyboardInterrupt:
            # Ctrl+C is for the agent, for example to stop an answer.
            continue


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def get_harness_parser(exit_on_error: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="g4f harness",
        description="Route a coding-agent harness to any g4f provider/model.",
        exit_on_error=exit_on_error,
    )
    parser.add_argument("harness", help="Harness id (or 'list'): " + ", ".join(HARNESSES))
    parser.add_argument("--server", default=os.environ.get("G4F_SERVER", f"http://localhost:{DEFAULT_PORT}"),
                        help="g4f server URL (default: %(default)s or $G4F_SERVER).")
    parser.add_argument("--provider", "-p", default=None, help="Pin all requests to one g4f provider.")
    parser.add_argument("--model", "-m", default=None, help="Model, optionally as Provider:model.")
    parser.add_argument("--api-key", default=os.environ.get("G4F_API_KEY"), help="g4f API key ($G4F_API_KEY).")
    for tier in ("fable", "opus", "sonnet", "haiku"):
        parser.add_argument(f"--{tier}", default=None, help=f"Claude Code: model for the {tier.title()} tier.")
    parser.add_argument("--tools", choices=TOOL_MODES, default=os.environ.get("G4F_HARNESS_TOOLS") or "g4f",
                        help="OpenCode: tools from the local g4f MCP server (g4f, default), from the "
                             "server's /mcp, e.g. a sandbox (sandbox), or its own (native).")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--print", dest="action", action="store_const", const="print",
                        help="Print environment/config (default).")
    action.add_argument("--json", dest="action", action="store_const", const="json", help="Print plan as JSON.")
    action.add_argument("--run", dest="action", action="store_const", const="run", help="Launch the harness.")
    parser.add_argument("--write-config", action="store_true", help="Write config files (existing ones are backed up).")
    parser.add_argument("--shell", choices=["posix", "powershell"], default="posix")
    return parser


def parse_harness_args(argv: List[str], exit_on_error: bool = True) -> argparse.Namespace:
    """Parse CLI args; everything after a bare "--" is passed to the harness."""
    argv = list(argv)
    extra: List[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1:]
    args = get_harness_parser(exit_on_error).parse_args(argv or ["list"])
    args.extra = extra
    return args


def list_harnesses() -> str:
    width = max(len(h.id) for h in HARNESSES.values())
    rows = [f"{h.id.ljust(width)}  {h.name:<18} {APIS[h.api]}" for h in HARNESSES.values()]
    return "\n".join(rows)


def run_harness_args(args: argparse.Namespace) -> int:
    if args.harness in ("list", "ls"):
        print(list_harnesses())
        return 0
    try:
        harness = get_harness(args.harness)
    except KeyError as e:
        print(str(e).strip("'\""), file=sys.stderr)
        return 2
    tiers = {t: getattr(args, t, None) for t in ("fable", "opus", "sonnet", "haiku")}
    plan = build_plan(harness, args.server, args.provider, args.model, args.api_key, tiers,
                      getattr(args, "tools", None))
    if args.write_config:
        for path in write_files(plan):
            print(f"Wrote {path}", file=sys.stderr)
    action = args.action or "print"
    if action == "json":
        print(json.dumps({"harness": harness.id, "api": harness.api, "binary": harness.binary,
                          "env": plan.env, "args": plan.args, "files": plan.files, "notes": plan.notes}, indent=2))
        return 0
    if action == "run":
        try:
            return launch(harness, plan, list(getattr(args, "extra", None) or []))
        except (RuntimeError, FileNotFoundError) as e:
            print(str(e), file=sys.stderr)
            return 1
    print(format_plan(harness, plan, args.shell))
    return 0
