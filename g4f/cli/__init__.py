from __future__ import annotations

"""
This module defines the command-line interface (CLI) entrypoint for g4f,
including:
- API server mode
- GUI mode
- Client mode
- MCP (Model Context Protocol) mode

It provides argument parsers for each mode and executes the appropriate
runtime function depending on the CLI arguments.
"""

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from typing import Any
from argparse import ArgumentParser

from ..config import DEFAULT_PORT, DEFAULT_TIMEOUT, DEFAULT_STREAM_TIMEOUT


# --------------------------------------------------------------
#  API PARSER
# --------------------------------------------------------------
def get_api_parser(exit_on_error: bool = True) -> ArgumentParser:
    """
    Creates and returns the argument parser used for:
        g4f api ...
    """
    api_parser = ArgumentParser(
        description="Run the API and GUI", exit_on_error=exit_on_error
    )

    api_parser.add_argument(
        "--bind",
        default=None,
        help=f"The bind address (default: 0.0.0.0:{DEFAULT_PORT}).",
    )
    api_parser.add_argument(
        "--port",
        "-p",
        default=None,
        help=f"Port for the API server (default: {DEFAULT_PORT}).",
    )
    api_parser.add_argument(
        "--debug", "-d", action="store_true", help="Enable verbose logging."
    )
    api_parser.add_argument(
        "--version", "-v", action="store_true", help="Show version and exit."
    )

    api_parser.add_argument(
        "--no-gui",
        "-ng",
        default=False,
        action="store_true",
        help="Run API without the GUI.",
    )

    api_parser.add_argument(
        "--model",
        default=None,
        help="Default model for chat completion (incompatible with reload/workers).",
    )

    # Providers for chat completion
    api_parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Default provider for chat completion.",
    )

    api_parser.add_argument(
        "--media-provider",
        type=str,
        default=None,
        help="Default provider for image generation.",
    )

    api_parser.add_argument("--proxy", default=None, help="Default HTTP proxy.")

    api_parser.add_argument(
        "--workers", type=int, default=None, help="Number of worker processes."
    )

    api_parser.add_argument(
        "--disable-colors", action="store_true", help="Disable colorized output."
    )

    api_parser.add_argument(
        "--ignore-cookie-files",
        action="store_true",
        help="Do not read .har or cookie files.",
    )

    api_parser.add_argument(
        "--cookies-dir",
        type=str,
        default=None,
        help="Custom directory for cookies/HAR files (overrides default).",
    )

    api_parser.add_argument(
        "--g4f-api-key", type=str, default=None, help="Authentication key for your API."
    )

    api_parser.add_argument(
        "--ignored-providers",
        nargs="+",
        default=[],
        help="Providers to ignore during request processing.",
    )

    api_parser.add_argument(
        "--cookie-browsers",
        nargs="+",
        default=[],
        help="Browsers to fetch cookies from.",
    )

    api_parser.add_argument("--reload", action="store_true", help="Enable hot reload.")
    api_parser.add_argument("--no-reload", action="store_true", help="Disable hot reload.")
    api_parser.add_argument("--demo", action="store_true", help="Enable demo mode.")
    api_parser.add_argument(
        "--mcp-safe-mode",
        choices=["auto", "on", "off"],
        default=None,
        help=(
            "Safe mode of the /mcp server: 'on' forces it (and disables "
            "shell_execute), 'off' disables it (module allowlist can be "
            "overridden, workspace root can be listed), 'auto' (default) "
            "keeps it on; container detection never disables it. "
            "shell_execute additionally needs the G4F_MCP_SHELL=1 opt-in. "
            "Demo mode always keeps safe mode on. "
            "Env: G4F_MCP_SAFE_MODE=1|0."
        ),
    )

    api_parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="Default request timeout in seconds.",
    )

    api_parser.add_argument(
        "--stream-timeout",
        type=int,
        default=DEFAULT_STREAM_TIMEOUT,
        help="Default streaming timeout in seconds.",
    )

    api_parser.add_argument(
        "--ssl-keyfile", type=str, default=None, help="SSL key file."
    )
    api_parser.add_argument(
        "--ssl-certfile", type=str, default=None, help="SSL cert file."
    )
    api_parser.add_argument(
        "--log-config", type=str, default=None, help="Path to log config."
    )
    api_parser.add_argument(
        "--access-log", action="store_true", default=True, help="Enable access logging."
    )
    api_parser.add_argument(
        "--no-access-log",
        dest="access_log",
        action="store_false",
        help="Disable access logging.",
    )

    api_parser.add_argument(
        "--browser-port", type=int, help="Port for browser automation tool."
    )

    api_parser.add_argument(
        "--browser-host",
        type=str,
        default="127.0.0.1",
        help="Host for browser automation tool.",
    )

    api_parser.add_argument(
        "--no-headless",
        action="store_true",
        default=False,
        help="Run the browser in visible (non-headless) mode.",
    )

    api_parser.add_argument(
        "--disable-pa-auto-download",
        action="store_true",
        default=False,
        help="Do not automatically download PA providers from gpt4free/pa-providers on startup.",
    )

    api_parser.add_argument(
        "--pa-repo",
        type=str,
        default="gpt4free/pa-providers",
        help="GitHub repository (owner/repo) to auto-download PA providers from.",
    )

    api_parser.add_argument(
        "--pa-branch",
        type=str,
        default="main",
        help="Branch/ref to auto-download PA providers from.",
    )

    return api_parser


# --------------------------------------------------------------
#  WINDOWS DEFAULTS (g4f started without arguments)
# --------------------------------------------------------------
# A double-clicked g4f.exe gets no arguments and has no shell to read --help
# in: show the help, start the API/GUI and open it in the browser.
WINDOWS_DEFAULT_PORT = 8080
WINDOWS_DEFAULT_ARGS = ["--port", str(WINDOWS_DEFAULT_PORT), "--debug"]


def _is_listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def open_browser_when_ready(port: int, timeout: float = 120) -> threading.Thread | None:
    """
    Opens the chat in the default browser as soon as the server on *port*
    accepts connections. Does nothing if another program already uses the port.
    """
    if _is_listening(port):
        return None

    def wait_and_open() -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _is_listening(port):
                webbrowser.open(f"http://127.0.0.1:{port}/chat/")
                return
            time.sleep(0.3)

    thread = threading.Thread(target=wait_and_open, name="g4f-open-browser", daemon=True)
    thread.start()
    return thread


def run_windows_default() -> None:
    parser = get_api_parser()
    parser.print_help()
    print(flush=True)
    args = parser.parse_args(WINDOWS_DEFAULT_ARGS)
    open_browser_when_ready(WINDOWS_DEFAULT_PORT)
    run_api_args(args)


# --------------------------------------------------------------
#  API RUNNER
# --------------------------------------------------------------
def run_api_args(args: argparse.Namespace) -> None:
    """
    Runs the API server using the parsed CLI arguments.
    """
    if getattr(args, "version", False):
        from ..version import utils
        version = utils.current_version or "unknown"
        print(f"g4f {version}")
        sys.exit(0)

    from g4f.api import AppConfig, run_api
    from ..requests import BrowserConfig
    from .. import cookies

    # Apply configuration
    AppConfig.set_config(
        ignore_cookie_files=args.ignore_cookie_files,
        g4f_api_key=args.g4f_api_key,
        provider=args.provider,
        media_provider=args.media_provider,
        proxy=args.proxy,
        model=args.model,
        gui=not args.no_gui or AppConfig.gui,
        demo=args.demo or AppConfig.demo,
        dev=args.debug or AppConfig.dev,
        timeout=args.timeout,
        stream_timeout=args.stream_timeout,
    )

    # uvicorn's reloader and multiple workers start fresh interpreter
    # processes. CLI-only values such as --g4f-api-key must be exported so
    # those child processes enable authentication too.
    if args.g4f_api_key:
        os.environ["G4F_API_KEY"] = args.g4f_api_key

    # MCP safe mode: exported as well, so reloader/worker processes and the
    # sandbox auto-detection (G4F_MCP_SAFE_MODE override) agree.
    mcp_safe_mode = getattr(args, "mcp_safe_mode", None)
    if mcp_safe_mode in ("on", "off"):
        AppConfig.mcp_safe_mode = mcp_safe_mode == "on"
        os.environ["G4F_MCP_SAFE_MODE"] = "1" if AppConfig.mcp_safe_mode else "0"
    elif mcp_safe_mode == "auto":
        AppConfig.mcp_safe_mode = None
        os.environ.pop("G4F_MCP_SAFE_MODE", None)

    if args.ignored_providers:
        from ..Provider import ProviderLoader
        ProviderLoader.ignored = args.ignored_providers

    # Browser automation config
    if args.browser_port:
        BrowserConfig.port = args.browser_port
        BrowserConfig.host = args.browser_host

    # Run browser in visible mode when requested.
    # Set the env var too, because BrowserConfig.load_from_env() is called
    # later during cookie loading (with dotenv override=True) and would
    # otherwise clobber the CLI value.
    if getattr(args, "no_headless", False):
        BrowserConfig.headless = False
        os.environ["G4F_BROWSER_HEADLESS"] = "false"

    # Custom cookie browsers
    if args.cookie_browsers:
        cookies.BROWSERS = [
            b for b in cookies.BROWSERS if b.__name__ in args.cookie_browsers
        ]

    # Allow overriding the cookies directory from CLI
    if getattr(args, "cookies_dir", None):
        # create dir if it doesn't exist and update config
        try:
            os.makedirs(args.cookies_dir, exist_ok=True)
        except Exception:
            pass
        cookies.set_cookies_dir(args.cookies_dir)

    # Auto-download PA providers from gpt4free/pa-providers on startup,
    # unless explicitly disabled with --disable-pa-auto-download.
    if not getattr(args, "disable_pa_auto_download", False):
        try:
            from ..mcp.pa_downloader import auto_download_pa_providers

            auto_download_pa_providers()
        except Exception as e:
            # Auto-download is best-effort; never block server startup.
            print(f"[pa] Auto-download skipped: {e}")

    # Launch server
    run_api(
        bind=args.bind,
        port=args.port,
        debug=args.debug,
        workers=args.workers,
        use_colors=False if args.disable_colors else None,
        reload=args.reload and not args.no_reload,
        ssl_keyfile=args.ssl_keyfile,
        ssl_certfile=args.ssl_certfile,
        log_config=args.log_config,
        access_log=args.access_log,
    )


# --------------------------------------------------------------
#  MCP PARSER
# --------------------------------------------------------------
def get_mcp_parser(exit_on_error: bool = True) -> ArgumentParser:
    """
    Parser for:
        g4f mcp ...
    """
    mcp_parser = ArgumentParser(
        description="Run the MCP (Model Context Protocol) server",
        exit_on_error=exit_on_error,
    )
    mcp_parser.add_argument(
        "--debug", "-d", action="store_true", help="Enable verbose logging."
    )
    mcp_parser.add_argument(
        "--http", action="store_true", help="Use HTTP instead of stdio."
    )
    mcp_parser.add_argument("--host", default="0.0.0.0", help="HTTP server host.")
    mcp_parser.add_argument("--port", type=int, default=8765, help="HTTP server port.")
    mcp_parser.add_argument("--origin", type=str, default=None, help="CORS origin.")
    mcp_parser.add_argument(
        "--safe",
        action="store_true",
        help=(
            "Force safe mode: module allowlist cannot be overridden, workspace "
            "root cannot be listed, and shell_execute stays disabled. Safe "
            "mode is on by default in every environment; the shell tool "
            "needs the explicit G4F_MCP_SHELL=1 opt-in."
        ),
    )
    return mcp_parser


def run_mcp_args(args: argparse.Namespace) -> None:
    """
    Runs the MCP server with the chosen transport method.
    """
    from ..mcp.server import main as mcp_main

    mcp_main(
        http=args.http,
        host=args.host,
        port=args.port,
        origin=args.origin,
        # None (auto-detect) unless --safe was passed
        safe=True if args.safe else None,
    )


def get_auth_parser(exit_on_error: bool = True) -> ArgumentParser:
    auth_parser = ArgumentParser(
        description="Manage authentication for providers", exit_on_error=exit_on_error
    )
    auth_parser.add_argument(
        "provider",
        choices=["gemini-cli", "antigravity", "qwencode", "github-copilot"],
        help="The provider to authenticate with",
    )
    auth_parser.add_argument(
        "action",
        nargs="?",
        choices=["status", "login", "logout"],
        default="login",
        help="Action to perform (default: login)",
    )
    return auth_parser


# --------------------------------------------------------------
#  SYSTRAY PARSER / RUNNER
# --------------------------------------------------------------
def get_tray_parser(exit_on_error: bool = True) -> ArgumentParser:
    """
    Parser for:
        g4f systray ...
    """
    tray_parser = ArgumentParser(
        description="Run g4f as a system tray application",
        exit_on_error=exit_on_error,
    )
    tray_parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port for the API server (default: {DEFAULT_PORT}).",
    )
    tray_parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host for the API server (default: 0.0.0.0).",
    )
    tray_parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="Enable verbose logging.",
    )
    tray_parser.add_argument(
        "--no-autostart",
        action="store_true",
        help="Do not start the API server automatically on launch.",
    )
    tray_parser.add_argument(
        "--api-key",
        default=None,
        help="Require this API key (G4F_API_KEY) for the server.",
    )
    return tray_parser


def run_tray_args(args: argparse.Namespace) -> None:
    """
    Launches the system tray icon using the parsed CLI arguments.
    Falls back to API server if system tray or display is unavailable (e.g. headless Docker).
    """
    try:
        from importlib import import_module
        run_tray = import_module("g4f.tray").run_tray

        run_tray(
            port=args.port,
            host=args.host,
            debug=args.debug,
            no_autostart=args.no_autostart,
            api_key=getattr(args, "api_key", None),
        )
    except Exception as e:
        print(f"Warning: System tray unavailable ({e}), falling back to API server...")
        parser = get_api_parser()
        bind_addr = f"{args.host}:{args.port}"
        fallback_args = parser.parse_args(["--port", str(args.port), "--bind", bind_addr])
        if getattr(args, "debug", False):
            fallback_args.debug = True
        run_api_args(fallback_args)


# --------------------------------------------------------------
#  PA PROVIDERS PARSER
# --------------------------------------------------------------
def get_pa_parser(exit_on_error: bool = True) -> ArgumentParser:
    """
    Parser for:
        g4f pa ...
    """
    pa_parser = ArgumentParser(
        description="Manage PA providers (download from gpt4free/pa-providers, list, remove).",
        exit_on_error=exit_on_error,
    )
    pa_parser.add_argument(
        "action",
        choices=["download", "list", "remove", "update"],
        help="download: fetch *.pa.py files from gpt4free/pa-providers into the workspace; "
        "list: show installed PA providers; "
        "remove: delete a PA provider by filename; "
        "update: re-download all installed PA providers.",
    )
    pa_parser.add_argument(
        "--repo",
        default="gpt4free/pa-providers",
        help="GitHub repository to download from (default: gpt4free/pa-providers).",
    )
    pa_parser.add_argument(
        "--branch",
        default="main",
        help="Branch to download from (default: main).",
    )
    pa_parser.add_argument(
        "--file",
        "-f",
        default=None,
        help="Download only this file (e.g. koala.pa.py). For 'remove', the filename to delete.",
    )
    pa_parser.add_argument(
        "--all",
        action="store_true",
        help="Download all *.pa.py files even if they already exist (overwrite).",
    )
    pa_parser.add_argument(
        "--dir",
        default=None,
        help="Target directory (default: ~/.g4f/workspace, or $G4F_DIR when set).",
    )
    pa_parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds for GitHub API calls (default: 30).",
    )
    return pa_parser


def run_pa_args(args: argparse.Namespace) -> None:
    """
    Runs the PA provider management action.
    """
    from ..mcp.pa_downloader import run_pa_download, run_pa_list, run_pa_remove

    if args.action == "download":
        run_pa_download(
            repo=args.repo,
            ref=args.branch,
            force=args.all,
            timeout=args.timeout,
        )
    elif args.action == "update":
        # 'update' is 'download' with overwrite enabled
        run_pa_download(
            repo=args.repo,
            ref=args.branch,
            force=True,
            timeout=args.timeout,
        )
    elif args.action == "list":
        run_pa_list()
    elif args.action == "remove":
        if not args.file:
            print("Error: --file is required for 'remove' action.")
            return
        run_pa_remove(args.file)


# --------------------------------------------------------------
#  MAIN ENTRYPOINT
# --------------------------------------------------------------
def main() -> None:
    """
    Main entry function exposed via CLI (e.g. g4f).
    Handles selecting: api / gui / client / mcp
    """
    if sys.platform == "win32" and not sys.argv[1:]:
        run_windows_default()
        return

    parser = argparse.ArgumentParser(
        prog="g4f", description="Run gpt4free", exit_on_error=False, add_help=False
    )
    parser.add_argument(
        "--version",
        "-v",
        "-V",
        action="store_true",
        help="Show version and exit.",
    )
    parser.add_argument(
        "--install-autocomplete",
        action="store_true",
        help="Install Bash autocompletion for g4f CLI.",
    )
    root_args, remaining = parser.parse_known_args()
    if getattr(root_args, "version", False):
        from ..version import utils
        version = utils.current_version or "unknown"
        print(f"g4f {version}")
        sys.exit(0)

    if root_args.install_autocomplete:
        generate_autocomplete()
        return

    mode_parser = ArgumentParser(
        description="Select mode to run g4f in.", exit_on_error=False, add_help=False
    )
    mode_parser.add_argument(
        "mode",
        nargs="?",
        choices=["api", "gui", "client", "mcp", "auth", "dev", "systray", "tray", "pa", "harness", "test", "version", "cmd", "agent", "prompt", "hoerspiel", "export", "stats", "doctor", "tool"],
        default="api",
        help="Mode to run g4f in (default: api).",
    )

    original_remaining = list(remaining)
    mode = "api"
    # If the first token looks like a port number (e.g. 8080 or :8080), treat it as API mode with that port
    if remaining and (remaining[0].isdigit() or (remaining[0].startswith(":") and remaining[0][1:].isdigit())):
        port_val = remaining[0].lstrip(":")
        remaining = ["--port", port_val] + remaining[1:]
    else:
        try:
            mode_args, remaining = mode_parser.parse_known_args(remaining)
            mode = mode_args.mode
        except (argparse.ArgumentError, SystemExit):
            # Fall back to API mode and restore remaining so the API parser can handle flags/ports
            remaining = original_remaining

    try:
        if mode == "auth":
            parser = get_auth_parser()
            auth_args, remaining = parser.parse_known_args(remaining)
            print(f"Handling auth for provider: {auth_args.provider}, action: {auth_args.action}")
            handle_auth(auth_args.provider, auth_args.action, remaining)
            return
        elif mode == "dev":
            parser = get_api_parser()
            api_args = parser.parse_args(remaining)
            api_args.debug = True
            api_args.reload = True
            if api_args.port is None:
                api_args.port = 8080
            run_api_args(api_args)
        elif mode == "api":
            parser = get_api_parser()
            api_args = parser.parse_args(remaining)
            run_api_args(api_args)
        elif mode == "gui":
            from ..gui.run import gui_parser, run_gui_args

            parser = gui_parser()
            gui_args = parser.parse_args(remaining)
            run_gui_args(gui_args)
        elif mode == "client":
            from .client import get_parser, run_client_args

            parser = get_parser()
            client_args = parser.parse_args(remaining)
            run_client_args(client_args)
        elif mode == "mcp":
            parser = get_mcp_parser()
            mcp_args = parser.parse_args(remaining)
            run_mcp_args(mcp_args)
        elif mode in ("systray", "tray"):
            parser = get_tray_parser()
            tray_args = parser.parse_args(remaining)
            run_tray_args(tray_args)
        elif mode == "pa":
            parser = get_pa_parser()
            parser.parse_args(remaining)
        elif mode == "cmd":
            from .cmd import get_cmd_parser, run_cmd_args

            sys.exit(run_cmd_args(get_cmd_parser().parse_args(remaining)))
        elif mode == "agent":
            from .agent import get_agent_parser, run_agent_args

            sys.exit(run_agent_args(get_agent_parser().parse_args(remaining)))
        elif mode == "export":
            from .export import get_export_parser, run_export_args

            sys.exit(run_export_args(get_export_parser().parse_args(remaining)))
        elif mode == "stats":
            from .export import get_stats_parser, run_stats_args

            sys.exit(run_stats_args(get_stats_parser().parse_args(remaining)))
        elif mode == "prompt":
            from .prompt import get_prompt_parser, run_prompt_args

            sys.exit(run_prompt_args(get_prompt_parser().parse_args(remaining)))
        elif mode == "doctor":
            from .doctor import get_doctor_parser, run_doctor_args

            sys.exit(run_doctor_args(get_doctor_parser().parse_args(remaining)))
        elif mode == "tool":
            from .tool import run_tool

            sys.exit(run_tool(remaining))
        elif mode == "hoerspiel":
            from .hoerspiel import get_hoerspiel_parser, run_hoerspiel_args

            sys.exit(run_hoerspiel_args(get_hoerspiel_parser().parse_args(remaining)))
        elif mode == "harness":
            from ..harness import parse_harness_args, run_harness_args

            sys.exit(run_harness_args(parse_harness_args(remaining)))
        elif mode == "test" and remaining:
            from .. import debug; debug.logging = True
            from ..cookies import read_cookie_files; read_cookie_files()
            from ..Provider import ProviderLoader
            async def run() -> None:
                provider: Any = ProviderLoader.from_name(remaining[0])
                async for chunk in provider.create_async_generator(
                    "", [{"role": "user", "content": "Hello"}]
                ):
                    print(repr(chunk))
            import asyncio
            asyncio.run(run())
        elif mode == "version":
            from ..version import utils
            version = utils.current_version or "unknown"
            print(f"g4f {version}")
            sys.exit(0)
        else:
            # No mode provided
            raise argparse.ArgumentError(
                None,
                "No valid mode specified. Use 'api', 'gui', 'client', 'mcp', or 'auth'.",
            )

    except argparse.ArgumentError:
        # Try client mode
        from .client import get_parser, run_client_args

        run_client_args(
            get_parser(exit_on_error=False).parse_args(), exit_on_error=False
        )


def generate_autocomplete() -> None:
    # Top-level commands and their subcommands/options
    commands = ["api", "gui", "client", "mcp", "auth", "pa", "harness", "version", "cmd", "agent", "prompt", "hoerspiel", "export", "stats", "doctor", "tool"]
    auth_providers = ["gemini-cli", "antigravity", "qwencode", "github-copilot"]
    auth_subcommands = ["status", "login"]
    # Options for each command
    api_args = [
        "--bind",
        "--port",
        "--debug",
        "--gui",
        "--no-gui",
        "--model",
        "--provider",
        "--media-provider",
        "--proxy",
        "--workers",
        "--disable-colors",
        "--ignore-cookie-files",
        "--cookies-dir",
        "--g4f-api-key",
        "--ignored-providers",
        "--cookie-browsers",
        "--reload",
        "--demo",
        "--timeout",
        "--stream-timeout",
        "--ssl-keyfile",
        "--ssl-certfile",
        "--log-config",
        "--access-log",
        "--no-access-log",
        "--browser-port",
        "--browser-host",
        "--version",
    ]
    gui_args = ["--debug"]
    client_args = ["--debug"]
    mcp_args = ["--debug", "--http", "--host", "--port", "--origin", "--safe"]
    global_args = ["--install-autocomplete", "--version"]
    bash_completion_script = f"""
_g4f_completions() {{
    local cur prev words cword
    _get_comp_words_by_ref -n : cur prev words cword
    if [[ $cword -eq 1 ]]; then
        COMPREPLY=($(compgen -W '{' '.join(commands + global_args)}' -- "$cur"))
    elif [[ $prev == auth && $cword -eq 2 ]]; then
        COMPREPLY=($(compgen -W '{' '.join(auth_providers)}' -- "$cur"))
    elif [[ $prev =~ ^(gemini-cli|antigravity|qwencode|github-copilot)$ && $cword -eq 3 ]]; then
        COMPREPLY=($(compgen -W '{' '.join(auth_subcommands)}' -- "$cur"))
    elif [[ $words[1] == api ]]; then
        local opts="{' '.join(api_args)}"
        COMPREPLY=($(compgen -W "$opts" -- "$cur"))
    elif [[ $words[1] == gui ]]; then
        local opts="{' '.join(gui_args)}"
        COMPREPLY=($(compgen -W "$opts" -- "$cur"))
    elif [[ $words[1] == client ]]; then
        local opts="{' '.join(client_args)}"
        COMPREPLY=($(compgen -W "$opts" -- "$cur"))
    elif [[ $words[1] == mcp ]]; then
        local opts="{' '.join(mcp_args)}"
        COMPREPLY=($(compgen -W "$opts" -- "$cur"))
    fi
}}
complete -F _g4f_completions g4f
"""
    completion_file = os.path.expanduser("~/.g4f_bash_completion")
    with open(completion_file, "w") as f:
        f.write(bash_completion_script)
    print(
        f"Bash completion script written to {completion_file}. Source it in your .bashrc or .bash_profile."
    )


def handle_auth(provider: str, action: str, remaining: list[str]) -> None:
    if provider == "gemini-cli":
        from ..Provider.needs_auth.GeminiCLI import cli_main as gemini_cli_main

        gemini_cli_main([action] + remaining)
        sys.exit(0)
    elif provider == "antigravity":
        from ..Provider.needs_auth.Antigravity import cli_main as antigravity_cli_main

        antigravity_cli_main([action] + remaining)
        sys.exit(0)
    elif provider == "qwencode":
        from ..Provider.qwen.QwenCode import cli_main as qwen_cli_main

        qwen_cli_main([action] + remaining)
        sys.exit(0)
    elif provider == "github-copilot":
        from ..Provider.github.GithubCopilot import cli_main as github_cli_main

        github_cli_main([action] + remaining)
        sys.exit(0)
    else:
        print(f"Provider {provider} not supported yet.")
